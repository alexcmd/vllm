# SPDX-License-Identifier: Apache-2.0
"""Exact draft-only TP4 argmax for 4 contiguous equal Mistral vocabulary shards.

Each TP rank reduces its 65536 logits to one `(score, token id)` pair per row
and the ranks all-gather 2 floats per row instead of the vocabulary:

1. `_argmax_partial` (vLLM's greedy argmax kernel): the best of each 4096-wide
   block, NaN read as -inf, the lowest index on a tie.
2. `_pack`: the best block, the lowest on a tie, as an fp32 pair. Token ids
   stay below 2**24, so fp32 holds them exactly.
3. all-gather along dim 0: rank-major `[4 * rows, 2]`.
4. `_finish`: the best rank, the lowest on a tie.

Blocks and ranks are in token order, so every tie resolves to the lowest token
id, as `logits.argmax(-1)` over the gathered vocabulary does. A row with no
finite logit yields token 0 of rank 0.

The row count is a runtime scalar everywhere, so batches of different sizes
share one compiled kernel each.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.greedy_argmax import _argmax_partial

TP_RANKS = 4
SHARD_VOCAB = 65536
BLOCK = 4096
PARTS = SHARD_VOCAB // BLOCK
# Rows per `_finish` program. Fixed, so the kernel compiles once.
FINISH_BLOCK_ROWS = 64
OFFSETS = tuple(rank * SHARD_VOCAB for rank in range(TP_RANKS))


@triton.jit
def _pack(values, indices, pairs, offset: tl.constexpr, parts: tl.constexpr):
    row = tl.program_id(0)
    ix = tl.arange(0, parts)
    scores = tl.load(values + row * parts + ix)
    best = tl.argmax(scores, 0, tie_break_left=True)
    token = tl.load(indices + row * parts + best) + offset
    tl.store(pairs + row * 2, tl.max(scores, 0))
    tl.store(pairs + row * 2 + 1, token.to(tl.float32))


@triton.jit(do_not_specialize=["rows"])
def _finish(
    pairs,
    ids,
    rows,
    BLOCK_ROWS: tl.constexpr,
    RANKS: tl.constexpr,
):
    """`ids[row]` = the token of the best rank of rank-major `[RANKS * rows, 2]`
    pairs. `rows` is a runtime int32: it never specializes the kernel."""
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    mask = row < rows
    first = row.to(tl.int64) * 2
    best_score = tl.load(pairs + first, mask=mask, other=float("-inf"))
    best_score = tl.where(best_score != best_score, float("-inf"), best_score)
    best_token = tl.load(pairs + first + 1, mask=mask, other=0.0)
    for rank in tl.static_range(1, RANKS):
        at = (row.to(tl.int64) + rank * rows) * 2
        score = tl.load(pairs + at, mask=mask, other=float("-inf"))
        score = tl.where(score != score, float("-inf"), score)
        token = tl.load(pairs + at + 1, mask=mask, other=0.0)
        # Strictly greater: a tie keeps the lower rank, so the lower token id.
        take = score > best_score
        best_score = tl.where(take, score, best_score)
        best_token = tl.where(take, token, best_token)
    tl.store(ids + row, best_token.to(tl.int64), mask=mask)


def draft_top1_supported(logits: torch.Tensor, offset: int) -> bool:
    """Whether `draft_top1` takes this rank's local logits."""
    return (
        logits.ndim == 2
        and logits.shape[1] == SHARD_VOCAB
        and logits.stride(1) == 1
        and logits.is_cuda
        and logits.dtype in (torch.bfloat16, torch.float32)
        and offset in OFFSETS
    )


def local_pairs(logits: torch.Tensor, offset: int) -> torch.Tensor:
    """This rank's `[rows, 2]` fp32 `(best score, global token id)` pairs."""
    rows, cols = logits.shape
    if not logits.is_contiguous():
        logits = logits.contiguous()
    vals = torch.empty((rows, PARTS), dtype=torch.float32, device=logits.device)
    indices = torch.empty((rows, PARTS), dtype=torch.int32, device=logits.device)
    pairs = torch.empty((rows, 2), dtype=torch.float32, device=logits.device)
    _argmax_partial[(rows, PARTS)](
        logits, vals, indices, cols, logits.stride(0), PARTS, BLOCK, num_warps=4
    )
    _pack[(rows,)](vals, indices, pairs, offset, PARTS, num_warps=1)
    return pairs


def reduce_pairs(gathered: torch.Tensor, rows: int) -> torch.Tensor:
    """Token ids `[rows]` (int64) of rank-major `[TP_RANKS * rows, 2]` pairs."""
    if gathered.shape != (TP_RANKS * rows, 2):
        raise RuntimeError(
            f"Expected {TP_RANKS * rows} gathered (score, token) pairs, got "
            f"{tuple(gathered.shape)}"
        )
    if not gathered.is_contiguous():
        gathered = gathered.contiguous()
    ids = torch.empty(rows, dtype=torch.int64, device=gathered.device)
    _finish[(triton.cdiv(rows, FINISH_BLOCK_ROWS),)](
        gathered,
        ids,
        rows,
        BLOCK_ROWS=FINISH_BLOCK_ROWS,
        RANKS=TP_RANKS,
        num_warps=1,
    )
    return ids


def draft_top1(logits, offset, gather):
    """Global argmax token ids `[rows]` (int64) of TP4 vocabulary shards.

    `logits` is this rank's `[rows, 65536]` shard, `offset` its first token id
    and `gather` the TP all-gather. Every rank must pass the same row count;
    with no rows nothing is gathered, on every rank alike.
    """
    if not draft_top1_supported(logits, offset):
        raise ValueError("Expected contiguous TP4 vocabulary shards")
    rows = logits.shape[0]
    if not rows:
        return torch.empty(0, dtype=torch.int64, device=logits.device)
    gathered = gather(local_pairs(logits, offset), dim=0)
    return reduce_pairs(gathered, rows)
