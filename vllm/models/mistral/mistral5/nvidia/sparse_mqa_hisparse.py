# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse support for sparse MQA.

HiSparse offloads the `[K | V]` rows to host memory and hands the sparse MQA
kernels the same inputs as without it. Prefills go through
`SparseMQAImpl.attend_paged` over the device pages or, once a context reads
from host, a staged copy of it. Decodes resolve their top-k to device, hot or
host rows and run the kernel on the resolved rows.

Lab patches p3_mtp_hisparse and p9_nvrtc_hisparse_resident add two read paths
that leave every write, mirror and invalidation hook as it is:

- A decode batch whose requests all read device pages addresses those pages
  directly (`_attend_resident_decode`), skipping the residency kernel, the swap
  staging and the copy-stream wait. `vllm.v1.hisparse.resident` decides when:
  per step for eager and piecewise forwards, per captured descriptor for FULL
  CUDA graphs (`BatchExecutionDescriptor.hisparse_resident`). `resident_nvrtc`
  maps the top-k to rows, into buffers that the index group already holds.
- `run_hisparse_sparse_mqa_rows` attends a subset of a batch's query rows, for
  the MTP drafter's prefill pass, which needs only each request's last row.
"""

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.models.mistral.mistral5.nvidia import resident_nvrtc
from vllm.models.mistral.mistral5.nvidia.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
)
from vllm.models.mistral.mistral5.nvidia.sparse_mqa_metadata import (
    SparseMQAMetadata,
    SparseMQAMetadataBuilder,
    SparseMQAPrefill,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)
from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.hisparse import resident as hisparse_resident
from vllm.v1.hisparse.runtime import (
    HiSparseCacheHandle,
    HiSparsePrefillStagingPlan,
    build_hisparse_prefill_staging_plan,
    hisparse_staging_block_capacity,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    SparseCacheRole,
)

if TYPE_CHECKING:
    from vllm.models.mistral.mistral5.nvidia.sparse_mqa import SparseMQAImpl

_STAGED = -1


def build_hisparse_index_group_builder(
    vllm_config: VllmConfig, topk_indices_buffer: torch.Tensor
) -> SparseMLAIndexGroupBuilder | None:
    if vllm_config.attention_config.hisparse_config is None:
        return None
    return SparseMLAIndexGroupBuilder(
        topk_indices_buffer, get_sparse_mla_index_group_max_rows(vllm_config)
    )


@dataclass
class SparseMQAHiSparsePrefill:
    host_staging_plan: HiSparsePrefillStagingPlan
    # FP8 cache only: the prefills to dequantize into the bf16 workspace.
    workspace: SparseMQAPrefill | None
    # `workspace` rebased onto the staged cache (`_STAGED`) or a device group's
    # pages, so that the layers reading one cache share its workspace rows.
    rebased: dict[int, SparseMQAPrefill] = field(default_factory=dict)


@dataclass(kw_only=True)
class SparseMQAHiSparseMetadata(SparseMQAMetadata):
    """Adds the batch fields `HiSparseMLAIndexGroup` reads."""

    num_reqs: int
    num_decodes: int
    num_decode_tokens: int
    max_query_len: int
    block_size: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    prefill: SparseMQAHiSparsePrefill | None = None  # ty: ignore[incompatible-attribute-override]
    topk_start: int = 0
    # Fewest tokens a prefill request has in this step, 0 without one. Every TP rank
    # knows it, unlike what ShardQ leaves of a request to each rank (`mtp_qlast`).
    min_prefill_query_len: int = 0


class SparseMQAHiSparseMetadataBuilder(SparseMQAMetadataBuilder):
    # The staging plan is built from the block table.
    supports_update_block_table = False

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SparseMQAHiSparseMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=self.reorder_batch_threshold or 1
        )
        block_size = self.kv_cache_spec.block_size
        prefill = None
        min_prefill_query_len = 0
        if num_prefills:
            starts = common_attn_metadata.query_start_loc_cpu.numpy()
            prefill_starts = starts[num_decodes : num_decodes + num_prefills + 1]
            min_prefill_query_len = int(np.diff(prefill_starts).min())
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            prefill = SparseMQAHiSparsePrefill(
                build_hisparse_prefill_staging_plan(
                    common_attn_metadata.block_table_tensor[num_decodes:],
                    common_attn_metadata.seq_lens[num_decodes:],
                    block_size,
                    hisparse_staging_block_capacity(
                        seq_lens_cpu[num_decodes:], block_size
                    ),
                    first_request=num_decodes,
                ),
                workspace=metadata.prefill,
            )
        fields: dict[str, Any] = vars(metadata) | {"prefill": prefill}
        return SparseMQAHiSparseMetadata(
            **fields,
            num_reqs=common_attn_metadata.num_reqs,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            max_query_len=common_attn_metadata.max_query_len,
            block_size=block_size,
            req_id_per_token=metadata.token_to_req,
            query_start_loc=common_attn_metadata.query_start_loc,
            min_prefill_query_len=min_prefill_query_len,
        )


class HiSparseMQAAttention(Attention):
    """Sparse MQA cache layer whose rows HiSparse offloads to host memory."""

    topk_indices_buffer: torch.Tensor
    index_group: HiSparseMLAIndexGroup
    index_group_index: int
    hisparse_cache: HiSparseCacheHandle

    def join_index_group(
        self,
        builder: SparseMLAIndexGroupBuilder,
        has_indexer: bool,
        vllm_config: VllmConfig,
    ) -> None:
        group, self.index_group_index = builder.register_layer(
            has_indexer,
            vllm_config,
            row_width=FP8_ROW_BYTES if self.impl.is_fp8 else 2 * self.head_size,
            kv_cache_dtype=self.kv_cache_dtype,
        )
        assert isinstance(group, HiSparseMLAIndexGroup)
        self.index_group = group
        self.hisparse_cache = group.cache(self.index_group_index)
        if hisparse_resident.RESIDENT_FASTPATH:
            # Now, as a CUDA graph capture cannot load modules.
            resident_nvrtc.prepare(group.logical_topk_indices.device)

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        layer_config = super().get_kv_cache_config(vllm_config)
        assert layer_config is not None
        assert isinstance(layer_config.spec, AttentionSpec)
        return replace(
            layer_config,
            spec=replace(
                layer_config.spec,
                max_tp_shards=1,
                cache_role=SparseCacheRole.SPARSE,
                topk_buffer_width=self.index_group.logical_topk_indices.shape[1],
                is_index_group_leader=self.index_group_index == 0,
            ),
        )

    def prepare_for_batch(self) -> None:
        attn_metadata, _, _, _ = get_attention_context(self.layer_name)
        self.index_group.prepare_for_batch(self.index_group_index, attn_metadata)

    def set_logical_topk_ready(self) -> None:
        self.index_group.set_logical_topk_ready(self.index_group_index)


def _workspace_prefill(
    impl: "SparseMQAImpl",
    prefill: SparseMQAHiSparsePrefill | None,
    cache_id: int,
    block_table: torch.Tensor,
    first_request: int = 0,
    first_token: int = 0,
) -> SparseMQAPrefill | None:
    # A bf16 draft layer can share its metadata with FP8 target layers.
    if prefill is None or prefill.workspace is None or not impl.is_fp8:
        return None
    if cache_id not in prefill.rebased:
        prefill.rebased[cache_id] = prefill.workspace.rebase(
            block_table, first_request, first_token
        )
    return prefill.rebased[cache_id]


def _attend_resident_decode(
    impl: "SparseMQAImpl",
    layer: HiSparseMQAAttention,
    query: torch.Tensor,
    topk_indices: torch.Tensor,
    metadata: SparseMQAHiSparseMetadata,
    output: torch.Tensor,
) -> None:
    """Attend decode rows whose contexts are entirely on device pages.

    The indexer's top-k holds request-relative token positions (-1 padded).
    Position `p` of the request in batch row `r` is row `p % page` of device
    block `residency[state_row(r), p // page]`: the persistent table
    `cache.block_table` that `HiSparseConnectorWorker.start_step` keeps
    current, indexed through `request_state_indices`. This is the read
    upstream's mixed-batch branch does through `attend_paged`; here the remap
    kernel takes the state-row indirection itself, so nothing is gathered per
    step and every operand is a persistent buffer a CUDA graph can replay.

    The rows go to the index group's `physical_topk_indices` and
    `valid_topk_counts`, which it allocates for every decode row of a step and
    which nothing else uses here: a pure decode batch that resolves takes the
    residency kernel's own buffers (`_SharedTopKState`), a mixed one
    `attend_paged`. Layers and graphs that share them run one after another on
    the compute stream, each consuming its rows before the next writes.
    """
    group, cache = layer.index_group, layer.hisparse_cache
    state_indices = cache.runtime.request_state_indices
    assert cache.view is not None and cache.block_table is not None
    assert state_indices is not None
    device_cache = cache.view.cache
    page_size = device_cache.shape[1]
    rows, block_stride_rows = flat_kv_row_view(device_cache, page_size)
    num_tokens = query.shape[0]
    # A microbatch writes its own rows of the step's buffers.
    start = cache.forward.token_offset
    buffers = slice(start, start + num_tokens)
    fits = buffers.stop <= group.physical_topk_indices.shape[0]
    indices, valid_counts = resident_nvrtc.remap_rows(
        metadata.token_to_req[:num_tokens],
        state_indices,
        cache.block_table,
        topk_indices,
        page_size=page_size,
        block_stride_rows=block_stride_rows,
        out=group.physical_topk_indices[buffers] if fits else None,
        valid_counts=group.valid_topk_counts[buffers] if fits else None,
    )
    # As `attend_paged` without a prefill workspace: the FP8 kernel for an FP8
    # cache, the bf16 one otherwise.
    impl.kernel(
        query,
        rows.unsqueeze(1),
        indices.unsqueeze(1),
        impl.scale,
        None,
        valid_counts,
        output,
    )


def _before_resolve(cache: HiSparseCacheHandle) -> None:
    """Called where a forward is about to run the residency kernel again.

    The kernel is the only writer of a group's hot-buffer map and LRU besides
    the invalidation hooks, which run on every step whichever path reads. A
    step that skips it therefore leaves a valid, merely older, map: upstream
    relies on that already, as a mixed batch on device pages reads its decode
    tokens without resolving. `RESET_HOT_ON_TRANSITION` still drops the map
    once after resident steps, as `reset_capture_state` does after capture.
    Never inside a capture: a replay calls it from `resolve_replay_desc`.
    """
    if (
        hisparse_resident.capture_mode() is None
        and not cache.runtime.backend.is_current_stream_capturing()
    ):
        hisparse_resident.reset_stale_hot_state(cache)


def _device_block_table(
    cache: HiSparseCacheHandle, metadata: SparseMQAHiSparseMetadata
) -> torch.Tensor:
    state_indices = cache.runtime.request_state_indices
    assert cache.view is not None and cache.block_table is not None
    assert state_indices is not None
    return cache.block_table[state_indices[: metadata.num_reqs]]


def run_hisparse_sparse_mqa_rows(
    impl: "SparseMQAImpl",
    layer: HiSparseMQAAttention,
    query: torch.Tensor,
    topk_indices: torch.Tensor,
    token_rows: torch.Tensor,
    metadata: SparseMQAHiSparseMetadata,
    output: torch.Tensor,
) -> None:
    """`run_hisparse_sparse_mqa` for a subset of the batch's query rows.

    `query`, `topk_indices` and `output` hold the selected rows in order and
    `token_rows` (int64) their token index in the batch. The first
    `metadata.num_decode_tokens` selected rows are the batch's decode tokens,
    all of them; the rest are prefill tokens. The KV rows of every token were
    written before this runs, as for the whole batch.

    Prefill rows take the kernel directly rather than the bf16 workspace an
    FP8 cache would dequantize whole contexts into: the route upstream's own
    cost model picks for a few queries of a long context.
    """
    group, index = layer.index_group, layer.index_group_index
    cache = layer.hisparse_cache
    runtime = cache.runtime
    cache.finish_kv_update()
    num_rows = query.shape[0]
    num_decode_tokens = metadata.num_decode_tokens
    assert num_decode_tokens < metadata.num_actual_tokens
    token_to_req = metadata.token_to_req.index_select(0, token_rows)
    if cache.all_context_pages_on_device:
        assert cache.view is not None
        impl.attend_paged(
            query,
            topk_indices,
            cache.view.cache,
            _device_block_table(cache, metadata),
            token_to_req,
            output,
            prefill=None,
            num_fp8_tokens=num_rows,
        )
        return
    if num_decode_tokens:
        _before_resolve(cache)
        rows, valid_counts = group.convert_logical_to_physical_topk(
            index,
            topk_indices[:num_decode_tokens],
            metadata,
            block_stride_rows=None,
            return_valid_counts=True,
        )
        hot_cache = group.physical_kv_cache(index)
        hot_rows, _ = flat_kv_row_view(hot_cache, hot_cache.shape[1])
        impl.kernel(
            query[:num_decode_tokens],
            hot_rows.unsqueeze(1),
            rows.unsqueeze(1),
            impl.scale,
            None,
            valid_counts,
            output[:num_decode_tokens],
        )
    if num_decode_tokens == num_rows:
        return
    assert metadata.prefill is not None
    staged_cache, block_table, req_ids = group.stage_prefill_rows(
        index,
        runtime.host_cache.view(-1, metadata.block_size, runtime.row_width),
        metadata,
    )
    # `req_ids` covers the batch's prefill tokens, from the first of them.
    prefill_rows = token_rows[num_decode_tokens:] - num_decode_tokens
    impl.attend_paged(
        query[num_decode_tokens:],
        topk_indices[num_decode_tokens:],
        staged_cache,
        block_table,
        req_ids.index_select(0, prefill_rows),
        output[num_decode_tokens:],
        prefill=None,
        num_fp8_tokens=num_rows - num_decode_tokens,
    )


def run_hisparse_sparse_mqa(
    impl: "SparseMQAImpl",
    layer: HiSparseMQAAttention,
    query: torch.Tensor,
    topk_indices: torch.Tensor,
    metadata: SparseMQAHiSparseMetadata,
    output: torch.Tensor,
) -> None:
    """Attend over HiSparse's caches with the kernels' usual inputs."""
    group, index = layer.index_group, layer.index_group_index
    cache = layer.hisparse_cache
    runtime = cache.runtime
    cache.finish_kv_update()
    num_tokens = query.shape[0]
    num_decode_tokens = metadata.num_decode_tokens
    # Under a manager's capture this is the descriptor's residency, at runtime
    # None: the forward then follows this step's flag.
    capture_mode = hisparse_resident.capture_mode()
    if (
        num_tokens
        and num_decode_tokens == num_tokens
        and hisparse_resident.use_resident_decode(
            cache.all_context_pages_on_device, num_reqs=metadata.num_reqs
        )
    ):
        # A pure decode batch reading only device pages. Never taken inside a
        # CUDA graph that is not keyed by `hisparse_resident`.
        _attend_resident_decode(impl, layer, query, topk_indices, metadata, output)
        if capture_mode is None:
            hisparse_resident.mark_resolve_skipped()
        return
    if cache.all_context_pages_on_device and num_decode_tokens < num_tokens:
        block_table = _device_block_table(cache, metadata)
        assert cache.view is not None
        impl.attend_paged(
            query,
            topk_indices,
            cache.view.cache,
            block_table,
            metadata.token_to_req[:num_tokens],
            output,
            prefill=_workspace_prefill(
                impl, metadata.prefill, runtime.device_group_index, block_table
            ),
            num_fp8_tokens=metadata.num_fp8_tokens,
        )
        return
    if num_decode_tokens:
        _before_resolve(cache)
        rows, valid_counts = group.convert_logical_to_physical_topk(
            index,
            topk_indices[:num_decode_tokens],
            metadata,
            block_stride_rows=None,
            return_valid_counts=True,
        )
        hot_cache = group.physical_kv_cache(index)
        hot_rows, _ = flat_kv_row_view(hot_cache, hot_cache.shape[1])
        impl.kernel(
            query[:num_decode_tokens],
            hot_rows.unsqueeze(1),
            rows.unsqueeze(1),
            impl.scale,
            None,
            valid_counts,
            output[:num_decode_tokens],
        )
    if num_decode_tokens == num_tokens:
        return
    prefill = metadata.prefill
    assert prefill is not None
    staged_cache, block_table, req_ids = group.stage_prefill_rows(
        index,
        runtime.host_cache.view(-1, metadata.block_size, runtime.row_width),
        metadata,
    )
    impl.attend_paged(
        query[num_decode_tokens:],
        topk_indices[num_decode_tokens:],
        staged_cache,
        block_table,
        req_ids,
        output[num_decode_tokens:],
        prefill=_workspace_prefill(
            impl,
            prefill,
            _STAGED,
            block_table,
            prefill.host_staging_plan.first_request,
            num_decode_tokens,
        ),
        num_fp8_tokens=metadata.num_fp8_tokens - num_decode_tokens,
    )
