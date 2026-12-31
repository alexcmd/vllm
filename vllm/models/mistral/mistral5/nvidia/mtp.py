# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native sequential MTP drafter (`Mistral5MTP`) for Mistral 5.

Lab patch p3_mtp_hisparse adds, each behind its own environment toggle (see
`mtp_qlast`):

- `get_top_tokens`: exact TP4 top-1 for greedy draft proposals (`draft_top1`).
- The megatron input norms run only for the half of `[embeds | hidden]` this
  TP rank's shard of the eagle projection reads.
- KV-all / Q-last draft prefill: on a step with prefill tokens the last layer
  caches K and V of every token but computes the indexer top-k, attention,
  `o_proj`, MoE and final norm only for the rows the speculator samples.
"""

import copy
from collections.abc import Iterable
from typing import ClassVar

import regex as re
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModalEmbeddings,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.models.mistral.mistral5.nvidia import mtp_qlast
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral5.nvidia.model import (
    _map_mistral5_layer_subname,
    prepare_mistral5_weights,
)
from vllm.models.mistral.mistral5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.models.mistral.mistral5.nvidia.sparse_mqa_hisparse import (
    build_hisparse_index_group_builder,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder
from vllm.v1.hisparse import resident as hisparse_resident

logger = init_logger(__name__)

_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")

# The layout `draft_top1` reduces: Mistral 5 Flash's vocabulary over 4 TP ranks.
_TOP1_TP_SIZE = 4
_TOP1_VOCAB_SIZE = 262144
_TOP1_SHARD_VOCAB = 65536


def map_mistral5_mtp_weight_name(
    raw_name: str,
    layer_offset: int,
    *,
    latent_moe_shortcut: bool,
) -> str | None:
    """Map a consolidated `mtp_*` checkpoint weight to `Mistral5MTP`."""
    if not raw_name.startswith("mtp_"):
        return None
    if ".shortcut_moe_" in raw_name and not latent_moe_shortcut:
        raise ValueError(
            f"The MTP head has {raw_name}: it was trained with shortcut MoE, "
            "but params.json does not set mtp.shortcut_moe: true."
        )
    if raw_name.startswith("mtp_linear."):
        return "model.eagle_linear." + raw_name.removeprefix("mtp_linear.")
    if raw_name.startswith("mtp_norm."):
        return "model.norm." + raw_name.removeprefix("mtp_norm.")
    if raw_name.startswith("mtp_norm_e."):
        return "model.norm_e." + raw_name.removeprefix("mtp_norm_e.")
    if raw_name.startswith("mtp_norm_h."):
        return "model.norm_h." + raw_name.removeprefix("mtp_norm_h.")
    match = _MTP_LAYER_WEIGHT.match(raw_name)
    if match is None:
        return None
    layer_idx = layer_offset + int(match.group(1))
    subname = _map_mistral5_layer_subname(match.group(2))
    return f"model.layers.{layer_idx}.{subname}"


def _shard_eagle_inputs(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Slice `[inputs_embeds, hidden_states]` for this TP rank without a full cat."""
    hidden_size = inputs_embeds.shape[-1]
    total_size = 2 * hidden_size
    assert total_size % tp_size == 0, f"{total_size=} not divisible by {tp_size=}"
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    if end <= hidden_size:
        return inputs_embeds[..., start:end]
    if start >= hidden_size:
        return hidden_states[..., start - hidden_size : end - hidden_size]
    return torch.cat(
        (inputs_embeds[..., start:], hidden_states[..., : end - hidden_size]), dim=-1
    )


class Mistral5MTPInputProjection(RowParallelLinear):
    """Project `[inputs_embeds, hidden_states]` -> `hidden_size`."""

    def forward(  # ty: ignore[incompatible-method-override]
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.input_is_parallel:
            proj_in = _shard_eagle_inputs(
                inputs_embeds, hidden_states, self.tp_rank, self.tp_size
            )
        else:
            proj_in = torch.cat((inputs_embeds, hidden_states), dim=-1)
        out, _ = super().forward(proj_in)
        return out


class Mistral5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + MoE/dense decoder block for Mistral 5 MTP."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        is_moe: bool,
        topk_indices_buffer: torch.Tensor,
        index_group_builder: SparseMLAIndexGroupBuilder | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if getattr(config, "index_topk", None) is None:
            raise ValueError("Mistral5MTP requires mtp.dsa with index_topk configured")
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=True,
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
            prefix=f"{prefix}.self_attn",
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward
        if is_moe:
            self.mlp = MistralLatentMoE(
                vllm_config=vllm_config,
                config=config,
                prefix=f"{prefix}.mlp",
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        # The shortcut reads the pre-attention residual, which
        # post_attention_layernorm may update in place.
        shortcut_in = residual.clone() if self.has_shortcut else None
        attn_out = self.self_attn(normed_attn)
        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)

        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual

    def forward_rows(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        plan: mtp_qlast.QLastPlan,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`forward` for the tokens `plan.token_rows` only.

        Takes every token's `hidden_states` (and `residual`) and returns
        `[rows, hidden]` tensors. The attention caches K and V of all tokens;
        its output, the post-attention norm and the feed-forward are per-token
        functions, so each returned row is what `forward` computes for it.
        """
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        # A copy: the norms below may update the residual in place.
        residual = residual.index_select(0, plan.token_rows)
        shortcut_in = residual.clone() if self.has_shortcut else None
        attn_out = self.self_attn.forward_rows(normed_attn, plan)
        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)

        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "hidden_states": 0,
        "inputs_embeds": 0,
    }
)
class Mistral5MTPModel(nn.Module):
    """Inner model container for `Mistral5MTP` (shares target embeds/buffer)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        layer_offset: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_offset = layer_offset
        hidden_size = config.hidden_size

        # Placeholder replaced by `load_eagle_model` with the target's embeddings.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        norm_strategy = getattr(config, "mtp_norm_strategy", "eagle")
        self.norm_e: RMSNorm | None = None
        self.norm_h: RMSNorm | None = None
        if norm_strategy == "megatron":
            self.norm_e = RMSNorm(hidden_size, eps=config.rms_norm_eps)
            self.norm_h = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        elif norm_strategy != "eagle":
            raise ValueError(
                f"Unsupported Mistral 5 MTP norm_strategy={norm_strategy!r}"
            )

        self.eagle_linear = Mistral5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )
        # Which input norm outputs this rank's shard of the projection reads.
        self.uses_embeds_norm, self.uses_hidden_norm = True, True
        if mtp_qlast.MTP_RANK_NORM and self.eagle_linear.input_is_parallel:
            self.uses_embeds_norm, self.uses_hidden_norm = (
                mtp_qlast.eagle_input_usage(
                    hidden_size, self.eagle_linear.tp_rank, self.eagle_linear.tp_size
                )
            )
        # The speculator's per-request sampled rows, bound by
        # `MTPSpeculator.load_draft_model` and updated in place every step.
        self.prefill_rows: torch.Tensor | None = None

        topk = getattr(config, "index_topk", None)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.topk_indices_buffer = torch.empty(
            max_tokens,
            topk if topk is not None else 1,
            dtype=torch.int32,
            device=current_platform.device_type,
        )
        index_group_builder = build_hisparse_index_group_builder(
            vllm_config, self.topk_indices_buffer
        )

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): Mistral5MTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    index_group_builder=index_group_builder,
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def set_prefill_rows(self, rows: torch.Tensor) -> None:
        """Bind the speculator's `last_token_indices`: row i is the batch token
        whose output request i's first draft is sampled from."""
        self.prefill_rows = rows

    def project_inputs(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        """Embed, normalize and project `[inputs_embeds, hidden_states]`."""
        if inputs_embeds is None:
            # Every rank embeds, whichever half it reads: the vocab-parallel
            # embedding is a TP collective.
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.norm_e is not None:
            assert self.norm_h is not None
            # A rank's shard of the projection reads a slice of one normalized
            # half (or of both); the other half's norm is never read.
            if self.uses_embeds_norm:
                inputs_embeds = self.norm_e(inputs_embeds)
            if self.uses_hidden_norm:
                hidden_states = self.norm_h(hidden_states)
        return self.eagle_linear(inputs_embeds, hidden_states)

    def forward_qlast(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        plan: mtp_qlast.QLastPlan,
    ) -> torch.Tensor:
        """`forward` with the last layer's queries restricted to `plan`'s rows.

        Runs eagerly: it is called as a plain method, outside the compiled
        forward. Returns a tensor shaped like `forward`'s whose rows
        `plan.token_rows` hold `forward`'s values and whose other rows are 0.
        """
        del positions
        x = self.project_inputs(input_ids, hidden_states, inputs_embeds)
        num_layers = self.config.num_hidden_layers
        residual: torch.Tensor | None = None
        # Earlier layers feed the last layer's K and V of every token.
        for i in range(num_layers - 1):
            layer = self.layers[str(self.layer_offset + i)]
            x, residual = layer(x, residual)
        last_layer = self.layers[str(self.layer_offset + num_layers - 1)]
        rows, residual_rows = last_layer.forward_rows(x, residual, plan)
        rows, _ = self.norm(rows, residual_rows)
        out = rows.new_zeros((x.shape[0], rows.shape[-1]))
        out.index_copy_(0, plan.token_rows, rows)
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        x = self.project_inputs(input_ids, hidden_states, inputs_embeds)
        residual: torch.Tensor | None = None
        for i in range(self.config.num_hidden_layers):
            layer = self.layers[str(self.layer_offset + i)]
            x, residual = layer(x, residual)
        if residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        return x


class Mistral5MTP(nn.Module, SupportsMultiModalEmbeddings):
    """vLLM-native sequential MTP drafter for Mistral 5 Nano and Flash."""

    has_own_embed_tokens = False
    has_own_lm_head = False

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None, (
            "Mistral 5 MTP requires a speculative config"
        )
        assert speculative_config.draft_model_config is not None, (
            "Mistral 5 MTP requires a draft model config"
        )

        target_model_config = vllm_config.model_config
        target_quant_config = vllm_config.quant_config
        layer_offset = target_model_config.get_total_num_hidden_layers()

        draft_model_config = copy.copy(speculative_config.draft_model_config)
        draft_hf_config = draft_model_config.hf_config.get_text_config()
        draft_model_config.hf_config = draft_hf_config
        draft_model_config.hf_text_config = draft_hf_config
        # Draft prefill shares the target's SparseMQA metadata and indexer
        # prefill workspaces, so size them from the target's max_model_len.
        draft_model_config.max_model_len = target_model_config.max_model_len

        draft_quant_config = get_draft_quant_config(vllm_config)
        if draft_quant_config is not None:
            configure_quant_config(draft_quant_config, type(self))

        self.config = draft_hf_config
        self.quant_config = draft_quant_config
        self.layer_offset = layer_offset

        vllm_config.model_config = draft_model_config
        vllm_config.quant_config = draft_quant_config
        try:
            self.model = Mistral5MTPModel(
                vllm_config=vllm_config,
                config=draft_hf_config,
                layer_offset=layer_offset,
                prefix=maybe_prefix(prefix, "model"),
            )
        finally:
            vllm_config.model_config = target_model_config
            vllm_config.quant_config = target_quant_config

        # Unquantized placeholder replaced by `load_eagle_model` with target lm_head.
        self.lm_head = ParallelLMHead(
            draft_hf_config.vocab_size,
            draft_hf_config.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            draft_hf_config.vocab_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )

        # Lab paths (p3_mtp_hisparse). The head is replaced by the target's
        # after construction, so its layout is checked on first use.
        self._top1_layout_ok: bool | None = None
        last_layer = self.model.layers[
            str(layer_offset + draft_hf_config.num_hidden_layers - 1)
        ]
        self._qlast_attn = last_layer.self_attn
        parallel = vllm_config.parallel_config
        # Q-last runs TP collectives over its own row count, which every TP
        # rank derives alike; layouts that also split or pad the batch across
        # other ranks keep the full forward.
        self._qlast_enabled = (
            mtp_qlast.MTP_PREFILL_QLAST
            and parallel.data_parallel_size == 1
            and parallel.pipeline_parallel_size == 1
            and parallel.prefill_context_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and not getattr(parallel, "enable_eplb", False)
            and not getattr(parallel, "use_ubatching", False)
            and self._qlast_attn.supports_row_restricted_forward()
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
        handle_oov_mm_token: bool = False,
    ) -> torch.Tensor:
        inputs_embeds = self.model.embed_input_ids(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def _plan_qlast(
        self, hidden_states: torch.Tensor, positions: torch.Tensor | None = None
    ) -> mtp_qlast.QLastPlan | None:
        """Plan a Q-last pass for this forward, or None for the full one.

        Only for an eagerly executed step with prefill tokens: never while a
        CUDA graph is being captured, and never for a FULL graph, whose replay
        runs no Python. The decision reads the step's host-side metadata, which
        every TP rank builds from the same scheduler output.
        """
        if not self._qlast_enabled:
            return None
        # Warm-ups and captures must run the forward the graphs replay, and the
        # startup profile must measure the full forward.
        if not hisparse_resident.serving_started():
            return None
        rows = self.model.prefill_rows
        if rows is None or not is_forward_context_available():
            return None
        if hidden_states.is_cuda and torch.cuda.is_current_stream_capturing():
            return None
        context = get_forward_context()
        if context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
            return None
        # The MoE router masks padding by batch row; the compact rows are not
        # the batch's first rows. Microbatches split the batch per thread.
        if context.is_padding is not None or getattr(context, "ubatch_slices", None):
            return None
        attn = self._qlast_attn
        assert attn.indexer is not None
        plan = mtp_qlast.build_qlast_plan(
            attn_metadata=context.attn_metadata,
            attn_layer_name=attn.attn.layer_name,
            indexer_layer_name=attn.indexer.k_cache.prefix,
            last_token_indices=rows,
            positions=positions,
        )
        if plan is None or hidden_states.shape[0] < plan.num_tokens:
            return None
        if mtp_qlast.QLAST_VERIFY:
            sampled = rows[: plan.num_reqs].to(torch.int64)
            if not bool(torch.isin(sampled, plan.token_rows).all()):
                raise RuntimeError(
                    "Mistral5MTP Q-last: a sampled row is outside the planned rows."
                )
        return plan

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        plan = self._plan_qlast(hidden_states, positions)
        if plan is not None:
            try:
                out = self.model.forward_qlast(
                    input_ids, positions, hidden_states, inputs_embeds, plan
                )
            except (
                AssertionError,
                AttributeError,
                KeyError,
                NotImplementedError,
                TypeError,
            ):
                # A host-side mismatch with this vLLM build: the same on every
                # TP rank. The full forward rewrites the same K and V, so it
                # is safe to run after a partial Q-last pass.
                logger.exception(
                    "Mistral5MTP Q-last prefill failed; disabled for this process."
                )
                self._qlast_enabled = False
            else:
                if not mtp_qlast.stats()["qlast_passes"]:
                    logger.info(
                        "M5 P3: MTP prefill Q-last pass, %d of %d query rows.",
                        plan.num_rows,
                        plan.num_tokens,
                    )
                mtp_qlast.count_pass(plan)
                return out
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def _top1_layout_supported(self) -> bool:
        """Whether the head is Mistral 5 Flash's on 4 TP ranks: 262144 tokens
        in 4 contiguous shards of 65536, this rank's starting at
        65536 * tp_rank, with no padding."""
        if self._top1_layout_ok is None:
            head, processor = self.lm_head, self.logits_processor
            shards = head.shard_indices
            self._top1_layout_ok = bool(
                head.tp_size == _TOP1_TP_SIZE
                and processor.vocab_size == _TOP1_VOCAB_SIZE
                and processor.org_vocab_size == _TOP1_VOCAB_SIZE
                and shards.num_org_vocab_padding == 0
                and shards.org_vocab_start_index
                == _TOP1_SHARD_VOCAB * get_tensor_model_parallel_rank()
            )
            if not self._top1_layout_ok:
                message = (
                    "Mistral5MTP exact top-1 needs a 262144-token head on 4 TP "
                    "ranks; using vLLM's local argmax reduction instead."
                )
                if mtp_qlast.MTP_TOP1_STRICT:
                    raise RuntimeError(message)
                logger.warning(message)
            elif mtp_qlast.MTP_TOP1:
                logger.info("M5 P3: exact TP4 draft top-1 in use.")
        return self._top1_layout_ok

    def get_top_tokens(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor:
        """Greedy draft token ids `[rows]` (int64) without gathering logits.

        Only called for greedy draft proposals
        (`use_local_argmax_reduction`); target sampling never comes here. The
        logits are those `LogitsProcessor.get_top_tokens` reduces: the head,
        then the soft cap and scale, then the vocabulary mask, all in place.
        """
        del spec_step_idx
        if hidden_states.shape[0] == 0:
            # Every TP rank sees the same rows, so all skip the collective.
            return torch.empty(0, dtype=torch.int64, device=hidden_states.device)
        processor, head = self.logits_processor, self.lm_head
        if not (mtp_qlast.MTP_TOP1 and self._top1_layout_supported()):
            return processor.get_top_tokens(head, hidden_states)

        from vllm.distributed.communication_op import (
            tensor_model_parallel_all_gather,
        )
        from vllm.models.mistral.mistral5.nvidia.draft_top1 import (
            draft_top1,
            draft_top1_supported,
        )

        if processor.scale <= 0.0 and processor.scale != 1.0:
            raise ValueError(
                "The local argmax reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )
        logits = processor._apply_head(head, hidden_states, None)
        if processor.soft_cap is not None:
            logits.div_(processor.soft_cap).tanh_().mul_(processor.soft_cap)
        if processor.scale != 1.0:
            logits *= processor.scale
        processor._mask_outside_vocab(logits, head)
        logits = logits.reshape(-1, logits.shape[-1])
        offset = head.shard_indices.org_vocab_start_index
        if not draft_top1_supported(logits, offset):
            raise RuntimeError(
                "Mistral5MTP exact top-1 got unexpected local logits "
                f"{tuple(logits.shape)} {logits.dtype} at offset {offset}."
            )
        return draft_top1(logits, offset, tensor_model_parallel_all_gather)

    def is_checkpoint_tensor_used(self, name: str) -> bool:
        return name.startswith("mtp_")

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for i in range(self.config.num_hidden_layers):
            attn = f"model.layers.{self.layer_offset + i}.self_attn"
            stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
            stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
            stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
            stacked[f"{attn}.indexer.wk."] = (f"{attn}.indexer.wk_weights_proj.", 0)
            stacked[f"{attn}.indexer.weights_proj."] = (
                f"{attn}.indexer.wk_weights_proj.",
                1,
            )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mtp_weights = (
            (name, w) for name, w in weights if self.is_checkpoint_tensor_used(name)
        )
        latent_shortcut = bool(getattr(self.config, "latent_moe_shortcut", False))
        prepared = prepare_mistral5_weights(
            self,
            self.packed_modules_mapping,
            mtp_weights,
            lambda raw_name: map_mistral5_mtp_weight_name(
                raw_name, self.layer_offset, latent_moe_shortcut=latent_shortcut
            ),
        )
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(prepared, mapper=self._packed_weights_mapper())
        # embed_tokens and lm_head are shared from the target by `load_eagle_model`.
        return loaded | {"model.embed_tokens.weight", "lm_head.weight"}
