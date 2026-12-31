# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latent shortcut MoE with clamped squared-ReLU activation for Mistral 5.

Patch P4 (`p4_moe_wide_sampling`) additions — all strictly lossless, zero extra
weight VRAM, and independently gated by environment variables:

- `VLLM_M5_FUSED_MOE_AR=1`: Fuses the two separate TP all-reduces per MoE layer
  (`[M, latent_size]` after routed experts + `[M, hidden_size]` after
  `shared_experts`) into a single flat-contiguous `all_reduce([M, 7168])`
  (72 -> 36 collectives in target; 6 -> 3 in MTP3).
- `VLLM_M5_MOE_OVERLAP=1` (or `auto` / `moe`): Overlaps independent MoE compute
  on a dedicated auxiliary CUDA stream joined via CUDA events BEFORE any
  collective on the main stream (deterministic NCCL ordering, zero workspace
  aliasing, CUDA-Graph safe under both `PIECEWISE` and `FULL` modes).
  - In `auto`/`1` mode: runs shortcut `gate + down_proj + FusedMoE` on the aux
    stream in parallel with the block's mixer (`MistralGDPAttention`, or
    `MistralSparseMQAAttention` in `FULL` decode graphs) when not capturing a
    piecewise graph split; otherwise falls back to MoE-internal overlap
    (`shared_experts` on aux stream vs `gate + down_proj + FusedMoE` on main).
  - In `moe` mode: MoE-internal overlap only.
- `VLLM_M5_SHARDED_UP_PROJ=1`: For `M >= VLLM_M5_SHARDED_UP_PROJ_MIN_TOKENS`
  (default 512), column-slices the replicated `routed_expert_up_proj.weight`
  (`[hidden_size // tp, latent_size]` zero-copy view, 0 B extra weight VRAM)
  and all-gathers along `dim=-1` (4x fewer GEMM FLOPs, 100% bit-identical for
  arbitrary `M`).
"""

import os
import weakref
from collections.abc import Callable
from functools import partial
from typing import Literal, assert_never, cast

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.forward_context import (
    get_forward_context,
    in_piecewise_cudagraph,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral5.nvidia.sp_residual import local_router_logits
from vllm.models.mistral.mistral5.nvidia.wide_residual import WideResidualReadout
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    current_stream,
    direct_register_custom_op,
)

logger = init_logger(__name__)

RouterBiasSpace = Literal["logit", "score"]

_INT64_MIN = tl.constexpr(-(2**63))

# Per-device dedicated auxiliary CUDA stream for Mistral 5 MoE overlap.
# Never executes collectives; always synchronized via start/done events on
# the main compute stream before any collective or next-layer workspace reuse.
_MOE_AUX_STREAMS: dict[torch.device, torch.cuda.Stream] = {}

# Fallback registry for standalone unit tests without a vLLM ForwardContext.
_M5_MOE_FALLBACK_REGISTRY: weakref.WeakValueDictionary[str, "MistralLatentMoE"] = (
    weakref.WeakValueDictionary()
)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
        return default


def _moe_overlap_mode() -> Literal["off", "moe", "auto"]:
    raw = os.environ.get("VLLM_M5_MOE_OVERLAP", "0").strip().lower()
    if raw in ("0", "", "false", "no", "off"):
        return "off"
    if raw in ("moe", "internal", "shared"):
        return "moe"
    if raw in ("1", "true", "yes", "on", "auto", "cross"):
        return "auto"
    logger.warning(
        "Unknown VLLM_M5_MOE_OVERLAP=%r; expected 0/1/auto/moe. Disabling overlap.",
        raw,
    )
    return "off"


def _get_moe_aux_stream(device: torch.device) -> torch.cuda.Stream:
    stream = _MOE_AUX_STREAMS.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _MOE_AUX_STREAMS[device] = stream
    return stream


def _is_breakable_capture_active() -> bool:
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        return BreakableCUDAGraphCapture.is_active()
    except Exception:
        return False


def _is_full_cudagraph_mode() -> bool:
    if not is_forward_context_available():
        return False
    return get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL


def _unpack_activation(
    act: torch.Tensor | QuantizedActivation,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(act, QuantizedActivation):
        return act.data, act.scale
    return act, None


def _repack_activation(
    data: torch.Tensor,
    scale: torch.Tensor | None,
    orig_dtype: torch.dtype,
) -> torch.Tensor | QuantizedActivation:
    if scale is None:
        return data
    return QuantizedActivation(
        data=data,
        scale=scale,
        orig_dtype=orig_dtype,
        orig_shape=data.shape,
        quant_key=kMxfp8Dynamic,
    )


def _fused_tp_all_reduce_pair(
    routed_partial: torch.Tensor,
    shared_partial: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce `(routed_partial, shared_partial)` in ONE contiguous all-reduce.

    Concatenating flat along `dim=0` keeps both output views 100% contiguous
    (no strided gather for `RMSNorm` or `WideResidual`) and preserves 256-byte
    alignment on `shared_output` for Mistral 5 (`latent_size=1536` BF16 ->
    `3072 B/row`, divisible by 256). Every element is reduced identically across
    the same TP ranks -> 100% bit-identical to two separate all-reduces.
    """
    num_tokens = routed_partial.shape[0]
    routed_numel = routed_partial.numel()
    total_cols = routed_partial.shape[-1] + shared_partial.shape[-1]
    combined = torch.cat(
        (routed_partial.reshape(-1), shared_partial.reshape(-1)), dim=0
    ).view(num_tokens, total_cols)
    combined = tensor_model_parallel_all_reduce(combined)
    combined_flat = combined.reshape(-1)
    routed_reduced = combined_flat[:routed_numel].view_as(routed_partial)
    shared_reduced = combined_flat[routed_numel:].view_as(shared_partial)
    return routed_reduced, shared_reduced


def _sharded_up_proj_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    min_tokens: int,
) -> torch.Tensor:
    if x.shape[0] >= min_tokens and model_parallel_is_initialized():
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size > 1 and weight.shape[0] % tp_size == 0:
            tp_rank = get_tensor_model_parallel_rank()
            shard_size = weight.shape[0] // tp_size
            # Zero-copy view of existing replicated weight: 0 B extra VRAM.
            w_shard = weight.narrow(0, tp_rank * shard_size, shard_size)
            shard_out = F.linear(x, w_shard)
            out = tensor_model_parallel_all_gather(shard_out, dim=-1)
            return out if out.is_contiguous() else out.contiguous()
    return F.linear(x, weight)


def _sharded_up_proj_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    min_tokens: int,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="mistral5_sharded_up_proj",
    op_func=_sharded_up_proj_impl,
    fake_impl=_sharded_up_proj_fake,
)


def _resolve_m5_moe(layer_name: LayerNameType) -> "MistralLatentMoE":
    key = _resolve_layer_name(layer_name)
    if is_forward_context_available():
        layer = get_forward_context().no_compile_layers.get(key)
        if layer is not None:
            return cast("MistralLatentMoE", layer)
    layer = _M5_MOE_FALLBACK_REGISTRY.get(key)
    if layer is None:
        raise RuntimeError(f"Unknown MistralLatentMoE overlap layer: {key!r}")
    return layer


def _shortcut_moe_begin_impl(
    router_input: torch.Tensor,
    down_proj_data: torch.Tensor,
    down_proj_scale: torch.Tensor | None,
    allow_cross_mixer_sparse: bool,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return _resolve_m5_moe(layer_name)._begin_shortcut_impl(
        router_input, down_proj_data, down_proj_scale, allow_cross_mixer_sparse
    )


def _shortcut_moe_begin_fake(
    router_input: torch.Tensor,
    down_proj_data: torch.Tensor,
    down_proj_scale: torch.Tensor | None,
    allow_cross_mixer_sparse: bool,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return router_input.new_empty(0)


def _moe_run_and_join_impl(
    shortcut_dep: torch.Tensor | None,
    ffn_data: torch.Tensor,
    ffn_scale: torch.Tensor | None,
    router_input: torch.Tensor,
    down_proj_data: torch.Tensor,
    down_proj_scale: torch.Tensor | None,
    latent_size: int,
    hidden_size: int,
    layer_name: LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor]:
    del shortcut_dep, latent_size, hidden_size
    return _resolve_m5_moe(layer_name)._run_and_join_impl(
        ffn_data, ffn_scale, router_input, down_proj_data, down_proj_scale
    )


def _moe_run_and_join_fake(
    shortcut_dep: torch.Tensor | None,
    ffn_data: torch.Tensor,
    ffn_scale: torch.Tensor | None,
    router_input: torch.Tensor,
    down_proj_data: torch.Tensor,
    down_proj_scale: torch.Tensor | None,
    latent_size: int,
    hidden_size: int,
    layer_name: LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        router_input.new_empty((router_input.shape[0], latent_size)),
        router_input.new_empty((ffn_data.shape[0], hidden_size)),
    )


direct_register_custom_op(
    op_name="mistral5_shortcut_moe_begin",
    op_func=_shortcut_moe_begin_impl,
    fake_impl=_shortcut_moe_begin_fake,
)
direct_register_custom_op(
    op_name="mistral5_moe_run_and_join",
    op_func=_moe_run_and_join_impl,
    fake_impl=_moe_run_and_join_fake,
)


@triton.jit(do_not_specialize=["logits_stride", "routed_scale"])
def _sigmoid_bias_topk_kernel(
    logits_ptr: tl.tensor,
    bias_ptr: tl.tensor,
    topk_weights_ptr: tl.tensor,
    topk_ids_ptr: tl.tensor,
    is_padding_ptr: tl.tensor,
    logits_stride: tl.tensor,
    routed_scale: tl.tensor,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BIAS_ON_LOGITS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BITONIC: tl.constexpr,
    HAS_PADDING: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0)
    keys = logits + bias if BIAS_ON_LOGITS else tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    weights = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0)
    weights = tl.where(k_mask, tl.sigmoid(weights), 0.0)
    weights = weights / tl.sum(weights, axis=0) * routed_scale
    if HAS_PADDING:
        is_padding = tl.load(is_padding_ptr + row)
        topk_ids = tl.where(is_padding, -1, topk_ids)
        weights = tl.where(is_padding, 0.0, weights)
    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)


def sigmoid_bias_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid routing with load-balancing bias (logit or score space)."""
    num_tokens, num_experts = logits.shape
    assert bias.shape == (num_experts,), f"{bias.shape=} for {num_experts=}"
    assert logits.dtype == bias.dtype == torch.float32, (
        f"Expected float32 router logits and bias, got {logits.dtype=}, {bias.dtype=}"
    )
    assert 0 < topk <= num_experts, f"{topk=} for {num_experts=}"
    assert logits.stride(1) == 1 and bias.is_contiguous()
    topk_weights = torch.empty(
        num_tokens, topk, dtype=torch.float32, device=logits.device
    )
    topk_ids = torch.empty(num_tokens, topk, dtype=torch.int32, device=logits.device)
    match bias_space:
        case "logit":
            bias_on_logits = True
        case "score":
            bias_on_logits = False
        case _:
            assert_never(bias_space)
    if num_tokens > 0:
        bitonic, num_warps = (True, 4) if num_tokens <= 256 else (False, 1)
        _sigmoid_bias_topk_kernel[(num_tokens,)](
            logits,
            bias,
            topk_weights,
            topk_ids,
            is_padding,
            logits.stride(0),
            routed_scale,
            NUM_EXPERTS=num_experts,
            TOPK=topk,
            BIAS_ON_LOGITS=bias_on_logits,
            BLOCK_E=triton.next_power_of_2(num_experts),
            BLOCK_K=max(triton.next_power_of_2(topk), 2),
            BITONIC=bitonic,
            HAS_PADDING=is_padding is not None,
            num_warps=num_warps,
        )
    return topk_weights, topk_ids


def sigmoid_bias_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    router_biases: torch.Tensor | None,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Custom routing function for `FusedMoEFactory` matching Mistral 5 training."""
    del hidden_states
    assert renormalize, "Mistral 5 sigmoid routing always renormalizes top-k weights"
    if is_padding is None:
        is_padding = get_moe_padding_mask(gating_output.shape[0])
    if router_biases is not None and gating_output.is_cuda:
        return sigmoid_bias_topk(
            gating_output,
            router_biases,
            topk,
            routed_scale,
            bias_space,
            is_padding=is_padding,
        )
    logits = gating_output.float()
    scores = torch.sigmoid(logits)
    if router_biases is not None:
        bias = router_biases.float()
        keys = logits + bias if bias_space == "logit" else scores + bias
    else:
        keys = scores
    topk_ids = torch.topk(keys, k=topk, dim=-1).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * routed_scale
    if is_padding is not None:
        topk_ids = topk_ids.masked_fill(is_padding[:, None], -1)
        topk_weights = topk_weights.masked_fill(is_padding[:, None], 0.0)
    return topk_weights, topk_ids


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed & shared experts."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        prefix: str,
        reduce_results: bool = True,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        hidden_size = config.hidden_size
        latent_size = config.moe_latent_size
        num_experts = config.n_routed_experts
        num_shared = config.n_shared_experts
        clamp_scale = config.activation_tanh_clamp_scale

        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.prefix = prefix

        self.shortcut_wide_residual = (
            WideResidualReadout(config.num_residual_streams)
            if uses_wide_residual
            else None
        )
        self.shortcut_norm = (
            RMSNorm(hidden_size, eps=config.rms_norm_eps) if has_shortcut else None
        )

        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        self.router_biases: nn.Parameter | None = (
            nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
            if getattr(config, "use_load_balancing_bias", True)
            else None
        )
        self.routed_expert_down_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.routed_expert_up_proj",
        )

        scoring_func = getattr(config, "scoring_func", "sigmoid")
        routed_scale = getattr(config, "routed_scaling_factor", 1.0)
        bias_space: RouterBiasSpace = getattr(config, "router_bias_space", "logit")
        score_bias: torch.Tensor | None
        routing_function: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None
        if scoring_func == "sigmoid":
            score_bias = None
            routing_function = partial(
                sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )
        else:
            assert bias_space == "score", f"{bias_space=} needs sigmoid scores"
            score_bias, routing_function = self.router_biases, None

        tp_size = (
            get_tensor_model_parallel_world_size()
            if model_parallel_is_initialized()
            else 1
        )
        want_fused_ar = _env_flag("VLLM_M5_FUSED_MOE_AR", False)
        overlap_mode = _moe_overlap_mode()
        use_ubatching = bool(vllm_config.parallel_config.use_ubatching)
        want_overlap = (
            overlap_mode != "off"
            and current_platform.is_cuda()
            and not use_ubatching
        )
        attempt_defer_ar = reduce_results and tp_size > 1 and (
            want_fused_ar or want_overlap
        )

        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scale,
            e_score_correction_bias=score_bias,
            custom_routing_function=routing_function,
            activation=MoEActivation.CLAMPED_RELU2_NO_MUL.value,
            activation_clamped_relu2_limit=clamp_scale,
            ckpt_names=("w1", "w2", None),
            routed_scale_mode=RoutedScaleMode.ROUTER,
            router_logits_dtype=torch.float32,
            reduce_results=not attempt_defer_ar,
        )

        # Confirm FusedMoEFactory actually honored skip_final_all_reduce
        # (it declines for EP all2all kernels or sequence-parallel runners).
        experts_deferred = bool(self.experts.moe_config.skip_final_all_reduce)
        can_overlap_no_collective = (
            want_overlap
            and not self.experts.moe_config.is_sequence_parallel
            and not self.experts.moe_config.moe_parallel_config.use_all2all_kernels
            and (tp_size == 1 or experts_deferred)
        )

        self._defer_collectives_to_main = bool(attempt_defer_ar and experts_deferred)
        self.fused_moe_ar = bool(want_fused_ar and self._defer_collectives_to_main)
        self.moe_overlap_mode: Literal["off", "moe", "auto"] = (
            overlap_mode if can_overlap_no_collective else "off"
        )
        self.cross_mixer_overlap_enabled = (
            self.moe_overlap_mode == "auto" and has_shortcut
        )
        self._overlap_max_tokens = _env_int("VLLM_M5_MOE_OVERLAP_MAX_TOKENS", 1024)

        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size * num_shared,
            clamp_scale=clamp_scale,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_experts",
            reduce_results=(
                False if self._defer_collectives_to_main else reduce_results
            ),
        )

        self.sharded_up_proj_enabled = (
            _env_flag("VLLM_M5_SHARDED_UP_PROJ", False)
            and tp_size > 1
            and hidden_size % tp_size == 0
            and isinstance(
                self.routed_expert_up_proj.quant_method, UnquantizedLinearMethod
            )
            and self.routed_expert_up_proj.bias is None
        )
        self.sharded_up_proj_min_tokens = _env_int(
            "VLLM_M5_SHARDED_UP_PROJ_MIN_TOKENS", 512
        )

        # Aux-stream synchronization state (lazily created CUDA events).
        self._start_event: torch.cuda.Event | None = None
        self._done_event: torch.cuda.Event | None = None
        self._pending_routed: torch.Tensor | None = None

        self._overlap_layer_name = f"{prefix}.__m5_overlap__"
        if self.moe_overlap_mode != "off":
            static_ctx = vllm_config.compilation_config.static_forward_context
            if self._overlap_layer_name not in static_ctx:
                static_ctx[self._overlap_layer_name] = self
            _M5_MOE_FALLBACK_REGISTRY[self._overlap_layer_name] = self

        if self.fused_moe_ar:
            logger.info_once(
                "Mistral5 P4: fused MoE all-reduce enabled (single AR over %d dims).",
                latent_size + hidden_size,
            )
        if self.moe_overlap_mode != "off":
            logger.info_once(
                "Mistral5 P4: MoE aux-stream overlap enabled (mode=%s, max_tokens=%d).",
                self.moe_overlap_mode,
                self._overlap_max_tokens,
            )
        if self.sharded_up_proj_enabled:
            logger.info_once(
                "Mistral5 P4: column-sharded routed_expert_up_proj enabled "
                "(min_tokens=%d, shard_dim=%d).",
                self.sharded_up_proj_min_tokens,
                hidden_size // tp_size,
            )

    def _ensure_events(self) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        if self._start_event is None:
            self._start_event = torch.cuda.Event()
        if self._done_event is None:
            self._done_event = torch.cuda.Event()
        return self._start_event, self._done_event

    def _run_routed_partial(
        self,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        router_logits, _ = self.gate(router_input)
        routed_input, _ = self.routed_expert_down_proj(down_proj_input)
        return self.experts(routed_input, router_logits)

    def begin_shortcut_overlap(
        self,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        *,
        allow_cross_mixer_sparse: bool = True,
    ) -> torch.Tensor | None:
        """Optionally launch shortcut routed MoE on aux stream before the mixer."""
        if not self.cross_mixer_overlap_enabled:
            return None
        down_data, down_scale = _unpack_activation(down_proj_input)
        return torch.ops.vllm.mistral5_shortcut_moe_begin(
            router_input,
            down_data,
            down_scale,
            allow_cross_mixer_sparse,
            _encode_layer_name(self._overlap_layer_name),
        )

    def _begin_shortcut_impl(
        self,
        router_input: torch.Tensor,
        down_proj_data: torch.Tensor,
        down_proj_scale: torch.Tensor | None,
        allow_cross_mixer_sparse: bool,
    ) -> torch.Tensor:
        self._pending_routed = None
        num_tokens = router_input.shape[0]
        if (
            not self.cross_mixer_overlap_enabled
            or num_tokens == 0
            or num_tokens > self._overlap_max_tokens
            or not router_input.is_cuda
            or _is_breakable_capture_active()
            or self.experts._fused_output_is_reduced
        ):
            return router_input.new_empty(0)

        # Under PIECEWISE CUDA graph capture, the mixer attention/GDP op ends
        # the current graph piece; every forked stream must be joined before
        # a piece boundary. Fall back to MoE-internal overlap inside the
        # post-mixer piece instead.
        if torch.cuda.is_current_stream_capturing() and in_piecewise_cudagraph():
            return router_input.new_empty(0)

        # SparseMQA FP8 prefill borrows `current_workspace_manager()` scratch,
        # which would alias with FusedMoE's workspace if run concurrently.
        # Only cross-mixer overlap FP8 SparseMQA layers in FULL decode graphs
        # where `prefill is None` is guaranteed.
        if not allow_cross_mixer_sparse and not _is_full_cudagraph_mode():
            return router_input.new_empty(0)

        down_proj_input = _repack_activation(
            down_proj_data, down_proj_scale, router_input.dtype
        )
        start_ev, done_ev = self._ensure_events()
        main = current_stream()
        aux = _get_moe_aux_stream(router_input.device)
        start_ev.record(main)
        aux.wait_event(start_ev)
        with torch.cuda.stream(aux):
            routed_partial = self._run_routed_partial(router_input, down_proj_input)
            done_ev.record(aux)
        self._pending_routed = routed_partial
        return router_input.new_empty(0)

    def _run_and_join_impl(
        self,
        ffn_data: torch.Tensor,
        ffn_scale: torch.Tensor | None,
        router_input: torch.Tensor,
        down_proj_data: torch.Tensor,
        down_proj_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ffn_input = _repack_activation(ffn_data, ffn_scale, router_input.dtype)
        pending = self._pending_routed
        if pending is not None:
            self._pending_routed = None
            # Run shared_experts on main stream while aux finishes routed MoE.
            shared_partial = self.shared_experts(ffn_input)
            assert self._done_event is not None
            current_stream().wait_event(self._done_event)
            return pending, shared_partial

        down_proj_input = _repack_activation(
            down_proj_data, down_proj_scale, router_input.dtype
        )
        num_tokens = router_input.shape[0]
        use_internal_overlap = (
            self.moe_overlap_mode != "off"
            and num_tokens > 0
            and num_tokens <= self._overlap_max_tokens
            and router_input.is_cuda
            and not _is_breakable_capture_active()
            and not self.experts._fused_output_is_reduced
        )
        if use_internal_overlap:
            # MoE-internal overlap: shared_experts (no collective, no shared
            # workspace_manager usage) runs on aux stream concurrently with
            # gate + down_proj + FusedMoE (no collective) on main stream,
            # strictly inside a single graph piece.
            start_ev, done_ev = self._ensure_events()
            main = current_stream()
            aux = _get_moe_aux_stream(router_input.device)
            start_ev.record(main)
            aux.wait_event(start_ev)
            with torch.cuda.stream(aux):
                shared_partial = self.shared_experts(ffn_input)
                done_ev.record(aux)
            routed_partial = self._run_routed_partial(router_input, down_proj_input)
            main.wait_event(done_ev)
            if not torch.cuda.is_current_stream_capturing():
                shared_partial.record_stream(main)
            return routed_partial, shared_partial

        routed_partial = self._run_routed_partial(router_input, down_proj_input)
        shared_partial = self.shared_experts(ffn_input)
        return routed_partial, shared_partial

    def _apply_up_proj(self, routed_normed: torch.Tensor) -> torch.Tensor:
        if self.sharded_up_proj_enabled:
            return torch.ops.vllm.mistral5_sharded_up_proj(
                routed_normed,
                self.routed_expert_up_proj.weight,
                self.sharded_up_proj_min_tokens,
            )
        routed_output, _ = self.routed_expert_up_proj(routed_normed)
        return routed_output

    def forward(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        *,
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None,
        gather_routed: Callable[[torch.Tensor], torch.Tensor] | None = None,
        shortcut_dep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if gather_routed is not None or scatter is not None:
            # SP-residual path (SM100): preserve upstream behavior verbatim.
            if gather_routed is not None:
                router_logits = local_router_logits(self.gate, router_input)
                routed_input, _ = self.routed_expert_down_proj(down_proj_input)
                routed_input = gather_routed(routed_input)
            else:
                router_logits, _ = self.gate(router_input)
                routed_input, _ = self.routed_expert_down_proj(down_proj_input)
            routed_output = self.experts(routed_input, router_logits)
            if scatter is not None:
                routed_output = scatter(routed_output)
            routed_output = self.routed_expert_norm(routed_output)
            routed_output, _ = self.routed_expert_up_proj(routed_output)
            shared_output = self.shared_experts(ffn_input)
            return routed_output, shared_output

        if self.moe_overlap_mode != "off":
            ffn_data, ffn_scale = _unpack_activation(ffn_input)
            down_data, down_scale = _unpack_activation(down_proj_input)
            routed_partial, shared_partial = torch.ops.vllm.mistral5_moe_run_and_join(
                shortcut_dep,
                ffn_data,
                ffn_scale,
                router_input,
                down_data,
                down_scale,
                self.latent_size,
                self.hidden_size,
                _encode_layer_name(self._overlap_layer_name),
            )
        else:
            routed_partial = self._run_routed_partial(router_input, down_proj_input)
            shared_partial = self.shared_experts(ffn_input)

        # All collectives execute strictly on the main compute stream after any
        # aux-stream join, preserving deterministic NCCL ordering across ranks.
        if self._defer_collectives_to_main:
            if self.experts._fused_output_is_reduced:
                routed_reduced = routed_partial
                shared_output = tensor_model_parallel_all_reduce(shared_partial)
            elif self.fused_moe_ar and routed_partial.shape[0] <= 585:
                routed_reduced, shared_output = _fused_tp_all_reduce_pair(
                    routed_partial, shared_partial
                )
            else:
                routed_reduced = tensor_model_parallel_all_reduce(routed_partial)
                shared_output = tensor_model_parallel_all_reduce(shared_partial)
        else:
            routed_reduced = routed_partial
            shared_output = shared_partial

        routed_normed = self.routed_expert_norm(routed_reduced)
        routed_output = self._apply_up_proj(routed_normed)
        return routed_output, shared_output
