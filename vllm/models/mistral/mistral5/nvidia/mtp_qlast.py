# SPDX-License-Identifier: Apache-2.0
"""KV-all / Q-last prefill for the Mistral 5 MTP drafter (lab patches p3_mtp_hisparse
and p9_nvrtc_hisparse_resident).

The drafter's first pass of a step runs over the target's batch. Of its output
the speculator reads one row per request (`last_token_indices`), yet a prefill
chunk pays the indexer logits and top-k, the sparse attention, `o_proj` and the
whole MoE for every token. The drafter's KV must still be written for every
token: later steps attend it.

So on a step with prefill tokens the drafter's last layer writes K, V and the
indexer K for all tokens and computes everything downstream of them only for

    the batch's decode tokens (all of them) + the last token of each prefill
    request

laid out compactly in that order. Decode tokens come first in the batch, so
they keep their rows and the decode paths of the indexer and of HiSparse see
them unchanged.

A step whose indexer splits its queries across TP ranks (ShardQ, lab patch
p2_shardq_prefill) is planned too, and the drafter's indexer then runs without
the split: a request has one query row left, which every rank scores.

This module holds the planning, which is plain Python over the step's
metadata, and the state the attention impl reads. It imports torch lazily so
the planning can be tested without it.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

_FALSE = frozenset({"", "0", "false", "no", "off"})


def env_flag(name: str, default: str = "1") -> bool:
    """Lab toggle: on unless set to 0/false/no/off (or empty)."""
    return os.environ.get(name, default).strip().lower() not in _FALSE


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except ValueError:
        return default


# Exact TP4 top-1 for draft proposals (`Mistral5MTP.get_top_tokens`).
MTP_TOP1 = env_flag("VLLM_M5_MTP_TOP1")
# Raise instead of using vLLM's generic local argmax on an unexpected layout.
MTP_TOP1_STRICT = env_flag("VLLM_M5_MTP_TOP1_STRICT", "0")
# KV-all / Q-last draft prefill.
MTP_PREFILL_QLAST = env_flag("VLLM_M5_MTP_PREFILL_QLAST")
# Skip the eagle input norm whose output this TP rank's shard never reads.
MTP_RANK_NORM = env_flag("VLLM_M5_MTP_RANK_NORM")
# Smallest batch worth leaving the compiled forward for.
QLAST_MIN_TOKENS = _env_int("VLLM_M5_MTP_PREFILL_QLAST_MIN_TOKENS", 256)
# Debug only: check on the host that every row the speculator samples was
# computed. Synchronizes with the GPU once per Q-last pass.
QLAST_VERIFY = env_flag("VLLM_M5_MTP_PREFILL_QLAST_VERIFY", "0")

_stats = {"qlast_passes": 0, "qlast_tokens": 0, "qlast_rows": 0, "qlast_declined": 0}


def stats() -> dict[str, int]:
    """Aggregate counters of this process (no request data)."""
    return dict(_stats)


def eagle_input_usage(hidden_size: int, tp_rank: int, tp_size: int) -> tuple[bool, bool]:
    """Which halves of `[inputs_embeds | hidden_states]` a TP rank's shard of
    the eagle projection reads: `(uses_embeds, uses_hidden)`.

    The projection's input is split evenly across ranks (see
    `_shard_eagle_inputs`), so under TP4 ranks 0 and 1 read only the embeddings
    and ranks 2 and 3 only the hidden states.
    """
    total_size = 2 * hidden_size
    assert total_size % tp_size == 0, f"{total_size=} not divisible by {tp_size=}"
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    return start < hidden_size, end > hidden_size


@dataclass(frozen=True)
class PrefillGroup:
    """Consecutive indexer prefill chunks that score the same requests."""

    req_start: int
    num_reqs: int
    token_start: int
    token_end: int
    chunks: tuple[int, ...]


def plan_prefill_groups(
    chunks: Sequence[Any],
    *,
    num_decodes: int,
    num_decode_tokens: int,
    num_prefills: int,
    num_tokens: int,
) -> list[PrefillGroup] | None:
    """Group the indexer's prefill chunks by the requests they score.

    The indexer packs prefill requests into chunks and splits a chunk's
    queries when its logits would not fit; such sub-chunks share one request
    range and one gathered context. Returns None unless the chunks tile the
    prefill tokens and requests exactly, in batch order: anything else (a
    request without context, PCP layouts) keeps the full forward. Under ShardQ
    the chunks and `num_tokens` cover this rank's query tokens.
    """
    groups: list[PrefillGroup] = []
    next_token = num_decode_tokens
    for position, chunk in enumerate(chunks):
        if getattr(chunk, "pcp_deinterleave_idx", None) is not None:
            return None
        token_start, token_end = int(chunk.token_start), int(chunk.token_end)
        req_start, num_reqs = int(chunk.req_start), int(chunk.num_reqs)
        if token_start != next_token or token_end <= token_start or num_reqs <= 0:
            return None
        next_token = token_end
        last = groups[-1] if groups else None
        if last is not None and (last.req_start, last.num_reqs) == (req_start, num_reqs):
            groups[-1] = replace(
                last, token_end=token_end, chunks=(*last.chunks, position)
            )
            continue
        expected_req = num_decodes if last is None else last.req_start + last.num_reqs
        if req_start != expected_req:
            return None
        groups.append(
            PrefillGroup(req_start, num_reqs, token_start, token_end, (position,))
        )
    if not groups or next_token != num_tokens:
        return None
    if groups[-1].req_start + groups[-1].num_reqs != num_decodes + num_prefills:
        return None
    return groups


def qlast_worthwhile(num_tokens: int, num_rows: int, min_tokens: int | None = None) -> bool:
    """Whether computing `num_rows` of `num_tokens` query rows is worth an
    eager pass: a real prefill batch, at least halved."""
    if min_tokens is None:
        min_tokens = QLAST_MIN_TOKENS
    return num_tokens >= min_tokens and 0 < num_rows and 2 * num_rows <= num_tokens


@dataclass
class QLastPlan:
    """One Q-last pass: the rows to compute and the indexer's view of them."""

    # int64 [num_rows]: batch token index of each compact row.
    token_rows: Any
    num_rows: int
    num_tokens: int
    num_reqs: int
    num_decode_tokens: int
    # The indexer layer's metadata with its prefill chunks cut to the rows.
    indexer_layer_name: str
    indexer_metadata: Any


@dataclass
class RowPlan:
    """Tells an attention impl to attend only `token_rows` of its batch."""

    layer: Any
    token_rows: Any


_active_rows: RowPlan | None = None


@contextmanager
def attend_rows(layer: Any, token_rows: Any) -> Iterator[None]:
    """Run `layer`'s forward with its attention restricted to `token_rows`.

    The layer still receives every token's query, key and value and updates
    its KV cache for all of them.
    """
    global _active_rows
    assert _active_rows is None, "nested row-restricted attention"
    _active_rows = RowPlan(layer, token_rows)
    try:
        yield
    finally:
        _active_rows = None


def active_rows(layer: Any) -> Any | None:
    """The token rows `layer` should attend, or None for all of them."""
    plan = _active_rows
    if plan is not None and plan.layer is layer:
        return plan.token_rows
    return None


@contextmanager
def swapped_metadata(attn_metadata: dict, layer_name: str, metadata: Any) -> Iterator[None]:
    """Show one layer a derived metadata for the duration of a call.

    The step's metadata objects are shared between layers (and with the
    target), so the entry is replaced, never mutated.
    """
    original = attn_metadata[layer_name]
    attn_metadata[layer_name] = metadata
    try:
        yield
    finally:
        attn_metadata[layer_name] = original


def derive_indexer_metadata(
    metadata: Any,
    groups: Sequence[PrefillGroup],
    last_rows: Any,
    *,
    num_decodes: int,
    num_decode_tokens: int,
    positions: Any = None,
) -> Any:
    """The indexer metadata for the compact rows.

    `last_rows` (int64, on device) holds the batch token index of the last
    token of each prefill request, in request order. Each group of chunks
    becomes one chunk over its requests' last tokens: the same block table and
    gathered context, with the per-row key ranges of those tokens. Decode
    metadata is untouched, as the decode tokens keep rows `[0, D)`.
    """
    import torch

    prefill = metadata.prefill
    chunks = prefill.chunks
    is_shardq = getattr(prefill, "shardq_gather_indices", None) is not None
    derived = []
    for group in groups:
        first = chunks[group.chunks[0]]
        first_request = group.req_start - num_decodes
        rows = last_rows[first_request : first_request + group.num_reqs]
        if is_shardq:
            assert positions is not None
            ks_sel = first.local_cu_seq_lens[:-1]
            ke_sel = ks_sel + positions.index_select(0, rows).to(torch.int32) + 1
        else:
            if len(group.chunks) == 1:
                ks, ke = first.cu_seqlen_ks, first.cu_seqlen_ke
            else:
                ks = torch.cat([chunks[i].cu_seqlen_ks for i in group.chunks])
                ke = torch.cat([chunks[i].cu_seqlen_ke for i in group.chunks])
            relative = (rows - group.token_start).clamp(
                0, group.token_end - group.token_start - 1
            )
            ks_sel = ks.index_select(0, relative)
            ke_sel = ke.index_select(0, relative)
        token_start = num_decode_tokens + first_request
        derived.append(
            replace(
                first,
                cu_seqlen_ks=ks_sel,
                cu_seqlen_ke=ke_sel,
                token_start=token_start,
                token_end=token_start + group.num_reqs,
                skip_kv_gather=False,
            )
        )
    num_prefill_rows = sum(group.num_reqs for group in groups)
    new_prefill = (
        replace(
            prefill,
            chunks=derived,
            shardq_gather_indices=None,
            shardq_split=None,
            shardq_query_start_loc_cpu=None,
            shardq_rows=None,
        )
        if is_shardq
        else replace(prefill, chunks=derived)
    )
    return replace(
        metadata,
        prefill=new_prefill,
        num_prefill_tokens=num_prefill_rows,
    )


def every_rank_holds_every_request(prefill: Any, attn: Any) -> bool:
    """Whether ShardQ gives each TP rank a query token of each prefill request.

    `zigzag_split` cuts a request's tokens into 2 * tp pieces and gives a rank
    two of them, so 2 * tp tokens are enough. With fewer a rank can go without:
    of 5 tokens under TP4 rank 2 gets none. If such a request does not share a
    chunk, that rank's chunks miss it and only that rank would decline the
    pass. The others would then enter its collectives with other shapes. The
    request lengths are the batch's, so this answer is the same on every rank.
    """
    split = getattr(prefill, "shardq_split", None)
    shortest = getattr(attn, "min_prefill_query_len", 0)
    return split is not None and shortest >= 2 * len(split.num_tokens_per_rank)


def build_qlast_plan(
    *,
    attn_metadata: Any,
    attn_layer_name: str,
    indexer_layer_name: str,
    last_token_indices: Any,
    positions: Any = None,
) -> QLastPlan | None:
    """Plan a Q-last pass for this step, or None to run the full forward.

    The ranks must agree on the decision and on the row count of each
    collective, so every check is on host-side metadata that they build alike.
    ShardQ's chunks are a rank's own; `every_rank_holds_every_request` makes
    them tile the batch's requests on all ranks or none.
    """
    import torch

    if not isinstance(attn_metadata, dict):
        return None
    attn = attn_metadata.get(attn_layer_name)
    indexer = attn_metadata.get(indexer_layer_name)
    if attn is None or indexer is None:
        return None
    prefill = getattr(indexer, "prefill", None)
    if prefill is None or not prefill.chunks:
        return None
    shardq_indices = getattr(prefill, "shardq_gather_indices", None)
    if shardq_indices is not None and (
        positions is None or not every_rank_holds_every_request(prefill, attn)
    ):
        return None
    if getattr(indexer, "pcp_partitioned", False):
        return None
    num_decodes = int(indexer.num_decodes)
    num_decode_tokens = int(indexer.num_decode_tokens)
    num_prefills = int(indexer.num_prefills)
    num_tokens = int(attn.num_actual_tokens)
    if shardq_indices is not None and positions.shape[0] < num_tokens:
        return None
    num_rows = num_decode_tokens + num_prefills
    if not qlast_worthwhile(num_tokens, num_rows):
        return None
    # HiSparse splits the batch into decodes and prefills for its own read
    # paths; both layers must agree on where the decode tokens end.
    attn_decode_tokens = getattr(attn, "num_decode_tokens", None)
    if attn_decode_tokens is not None and int(attn_decode_tokens) != num_decode_tokens:
        return None
    attn_decodes = getattr(attn, "num_decodes", None)
    if attn_decodes is not None and int(attn_decodes) != num_decodes:
        return None
    if last_token_indices.shape[0] < num_decodes + num_prefills:
        return None
    chunk_num_tokens = (
        int(shardq_indices.shape[0]) if shardq_indices is not None else num_tokens
    )
    groups = plan_prefill_groups(
        prefill.chunks,
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        num_prefills=num_prefills,
        num_tokens=chunk_num_tokens,
    )
    if groups is None:
        return None
    if shardq_indices is not None:
        for group in groups:
            cu = getattr(prefill.chunks[group.chunks[0]], "local_cu_seq_lens", None)
            if cu is None or cu.shape[0] != group.num_reqs + 1:
                return None

    device = last_token_indices.device
    # The speculator samples `last_token_indices[i]` of request i. Clamped so
    # that an unexpected value can only select a wrong row, never read out of
    # bounds.
    last_rows = (
        last_token_indices[num_decodes : num_decodes + num_prefills]
        .to(torch.int64)
        .clamp(num_decode_tokens, num_tokens - 1)
    )
    token_rows = torch.cat(
        (torch.arange(num_decode_tokens, dtype=torch.int64, device=device), last_rows)
    )
    return QLastPlan(
        token_rows=token_rows,
        num_rows=num_rows,
        num_tokens=num_tokens,
        num_reqs=num_decodes + num_prefills,
        num_decode_tokens=num_decode_tokens,
        indexer_layer_name=indexer_layer_name,
        indexer_metadata=derive_indexer_metadata(
            indexer,
            groups,
            last_rows,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            positions=positions,
        ),
    )


def count_pass(plan: QLastPlan | None) -> None:
    if plan is None:
        _stats["qlast_declined"] += 1
        return
    _stats["qlast_passes"] += 1
    _stats["qlast_tokens"] += plan.num_tokens
    _stats["qlast_rows"] += plan.num_rows
