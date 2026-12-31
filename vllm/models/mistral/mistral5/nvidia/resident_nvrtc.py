# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA index remap of HiSparse's GPU-resident decodes on SM90 (lab patch p9).

A decode batch whose requests keep every page on the device reads its KV rows there
directly (`sparse_mqa_hisparse._attend_resident_decode`). Before the attention kernel,
the top-k of each query row, token positions of its request and -1 where there is none,
has to become row numbers of the paged cache::

    pages = block_table[max(state_rows[token_to_req[row]], 0)]
    n = 0
    for tok in topk[row]:                                   # in order
        if tok >= 0 and tok // page_size < num_pages:
            out[row, n] = pages[tok // page_size] * block_stride_rows + tok % page_size
            n += 1
    out[row, n:] = -1
    valid_counts[row] = n

These are the bits of `sparse_mla_index_remap_kernel` (`sparse_utils.py`) with
`idx_mapping` and `COMPACT_TO_FRONT`, for every input. That kernel also gives a row of
2048 entries to one CTA, so neither of the two needs a fill kernel or an atomic. What
differs is how a row leaves: here in 16-byte stores to adjacent addresses, there through
two masked stores, entry by entry. `gpu_checks.py` of the patch measures what that saves.

One CTA of 256 threads takes one query row. A thread maps 8 neighbouring columns; a scan
over the lanes and one over the warps give the place of its first valid entry; the CTA
gathers the prefix in 8 KiB of shared memory and writes it with its padding.

Table entries are not checked. HiSparse's residency table starts at 0 and holds block
ids, 0 for a page that is read from the host (`update_hisparse_residency`), so it has no
negative entry, and on a resident step every page of a scheduled request is on the
device (`HiSparseCoordinator.all_context_pages_on_device`). Padding rows carry state row
-1, read row 0 of the table and select nothing: their top-k is all -1.
"""

# CUDA source: its lines keep the kernel's own layout.
# ruff: noqa: E501

import ctypes
import os
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia.gdp_recur import load_kernels
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
)

logger = init_logger(__name__)

KERNEL_NAME = "mistral5_resident_remap_sm90"
# The top-k width that the kernel is built for, Mistral 5 Flash's `index_topk`.
TOPK = 2048
# THREADS of the source below.
THREADS = 256

_CUDA_SRC = r"""
typedef unsigned int u32;
typedef long long i64;
#define THREADS 256
#define WARPS (THREADS / 32)
#define COLS (TOPK / THREADS)  // neighbouring columns per thread
static_assert(TOPK % (4 * THREADS) == 0, "a thread moves whole int4s");

// One CTA = one query row.
extern "C" __global__ void __launch_bounds__(THREADS) mistral5_resident_remap_sm90(
    const int* __restrict__ token_to_req, const int* __restrict__ state_rows,
    const int* __restrict__ block_table, const int* __restrict__ topk,
    int* __restrict__ out, int* __restrict__ valid_counts,
    i64 table_stride, i64 topk_stride, i64 out_stride,
    int num_pages, int page_size, int page_shift, int block_stride_rows) {
  __shared__ __align__(16) int s_rows[TOPK];
  __shared__ int s_count[WARPS];

  const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;

  // Not dependent on the request, so issued before its two lookups.
  int tok[COLS];
  const int* src = topk + row * topk_stride + tid * COLS;
#pragma unroll
  for (int c = 0; c < COLS; c += 4) {
    const int4 x = *reinterpret_cast<const int4*>(src + c);
    tok[c] = x.x, tok[c + 1] = x.y, tok[c + 2] = x.z, tok[c + 3] = x.w;
  }
  // Every lane reads the same words: one request per warp and lookup.
  const int state = state_rows[token_to_req[row]];
  const int* pages = block_table + (state > 0 ? state : 0) * table_stride;

  // Unsigned products and sums wrap as Triton's int32 ones do. page_shift is
  // log2(page_size), or -1 if that is not a power of two.
  int value[COLS];
  u32 valid = 0;
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    const u32 t = tok[c], page = page_shift >= 0 ? t >> page_shift : t / (u32)page_size;
    value[c] = -1;
    if (tok[c] >= 0 && page < (u32)num_pages) {
      value[c] = (u32)pages[page] * (u32)block_stride_rows + (t - page * (u32)page_size);
      valid |= 1u << c;
    }
  }

  // The entries of the row before this thread's, and all of them.
  const int count = __popc(valid);
  int upto = count;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int below = __shfl_up_sync(0xffffffffu, upto, off);
    if (lane >= off) upto += below;
  }
  if (lane == 31) s_count[warp] = upto;
  __syncthreads();
  int at = upto - count, total = 0;
#pragma unroll
  for (int w = 0; w < WARPS; ++w) {
    const int n = s_count[w];
    if (w < warp) at += n;
    total += n;
  }

#pragma unroll
  for (int c = 0; c < COLS; ++c)
    if (valid >> c & 1u) s_rows[at++] = value[c];
  __syncthreads();

  // A warp's store covers 512 neighbouring bytes. Entries of s_rows from `total` on were
  // not written; they are replaced here.
  int* dst = out + row * out_stride;
#pragma unroll
  for (int i = 0; i < COLS / 4; ++i) {
    const int c = 4 * (i * THREADS + tid);
    int4 x = *reinterpret_cast<const int4*>(s_rows + c);
    if (c + 0 >= total) x.x = -1;
    if (c + 1 >= total) x.y = -1;
    if (c + 2 >= total) x.z = -1;
    if (c + 3 >= total) x.w = -1;
    *reinterpret_cast<int4*>(dst + c) = x;
  }
  if (tid == 0) valid_counts[row] = total;
}
"""

_ARG_TYPES = (ctypes.c_void_p,) * 6 + (ctypes.c_longlong,) * 3 + (ctypes.c_int,) * 4
# Device index -> (function, module), or None where Triton's kernel serves.
_KERNELS: dict[int, tuple[Any, Any] | None] = {}


def kernel_mode() -> str:
    """`VLLM_M5_HISPARSE_RESIDENT_KERNEL`: `auto` (default) falls back to Triton's kernel
    if this one cannot be built, `nvrtc` makes that an error, `triton` keeps the stock
    kernel, to compare the two."""
    mode = os.environ.get("VLLM_M5_HISPARSE_RESIDENT_KERNEL", "auto").strip().lower()
    if mode not in ("auto", "nvrtc", "triton"):
        raise ValueError(
            "VLLM_M5_HISPARSE_RESIDENT_KERNEL must be auto, nvrtc or triton, got "
            f"{mode!r}"
        )
    return mode


def _load(device: torch.device) -> tuple[Any, Any] | None:
    mode = kernel_mode()
    if mode == "triton":
        logger.info("M5 P9: resident decodes use the stock Triton index remap.")
        return None
    try:
        if not (
            current_platform.is_cuda() and current_platform.is_device_capability((9, 0))
        ):
            raise RuntimeError(f"{KERNEL_NAME} is built for SM90 only")
        torch.empty(0, device=device)
        (kernel,) = load_kernels(
            device, _CUDA_SRC, f"{KERNEL_NAME}.cu", [f"-DTOPK={TOPK}"], (KERNEL_NAME,)
        )
    except Exception:
        if mode == "nvrtc":
            raise
        logger.exception(
            "M5 P9: %s is unavailable; resident decodes use Triton's index remap.",
            KERNEL_NAME,
        )
        return None
    logger.info("M5 P9: resident decodes use the SM90 index remap %s.", KERNEL_NAME)
    return kernel


def prepare(device: torch.device) -> bool:
    """Build and load the kernel for `device`. False leaves its rows to Triton's.

    Called while the model is built: CUDA loads no module while a graph is captured. The
    ranks may differ in the outcome, as the remap is local and both kernels agree.
    """
    index = torch.cuda.current_device() if device.index is None else device.index
    if index not in _KERNELS:
        _KERNELS[index] = _load(torch.device("cuda", index))
    return _KERNELS[index] is not None


def _int4_rows(x: torch.Tensor) -> bool:
    """Whether every row of `x` can be moved 16 bytes at a time."""
    return x.stride(1) == 1 and x.stride(0) % 4 == 0 and x.data_ptr() % 16 == 0


def _launch(function: Any, num_rows: int, values: tuple, device: torch.device) -> None:
    from cuda.bindings import driver as cu

    # The current stream, so a graph that is being captured records the launch.
    stream = cu.CUstream(torch.cuda.current_stream(device).cuda_stream)
    (err,) = cu.cuLaunchKernel(
        function, num_rows, 1, 1, THREADS, 1, 1, 0, stream, (values, _ARG_TYPES), 0
    )
    assert err == cu.CUresult.CUDA_SUCCESS, err


def remap_rows(
    token_to_req: torch.Tensor,
    state_rows: torch.Tensor,
    block_table: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    page_size: int,
    block_stride_rows: int,
    out: torch.Tensor | None = None,
    valid_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache rows of each query's top-k, valid ones first, and their number per query;
    see the module's docstring.

    Args:
        token_to_req: [rows] int32, the batch request of each query.
        state_rows: [requests] int32, the request's row of `block_table`; -1 is row 0.
        block_table: [state rows, pages] int32 device blocks.
        topk_indices: [rows, topk] int32 positions in the request, -1 for none.
        page_size: tokens per page.
        block_stride_rows: cache rows from one block to the next.
        out: [rows, topk] int32 to write; allocated if None.
        valid_counts: [rows] int32 to write; allocated if None.

    Returns:
        `out` and `valid_counts`.

    """
    num_rows, topk = topk_indices.shape
    device = topk_indices.device
    if out is None:
        out = torch.empty((num_rows, topk), dtype=torch.int32, device=device)
    if valid_counts is None:
        valid_counts = torch.empty(num_rows, dtype=torch.int32, device=device)
    if num_rows == 0:
        return out, valid_counts
    tensors = (token_to_req, state_rows, block_table, topk_indices, out, valid_counts)
    assert all(x.dtype == torch.int32 and x.device == device for x in tensors)
    assert token_to_req.shape == valid_counts.shape == (num_rows,)
    assert out.shape == topk_indices.shape and block_table.ndim == 2
    assert all(x.is_contiguous() for x in (token_to_req, state_rows, valid_counts))
    assert page_size > 0 and block_stride_rows >= page_size

    kernel = _KERNELS.get(device.index)
    if (
        kernel is None
        or topk != TOPK
        or block_table.stride(1) != 1
        or not (_int4_rows(topk_indices) and _int4_rows(out))
    ):
        triton_convert_req_index_to_global_index(
            token_to_req,
            block_table,
            topk_indices,
            BLOCK_SIZE=page_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk,
            return_valid_counts=True,
            out=out,
            valid_counts_out=valid_counts,
            idx_mapping=state_rows,
        )
        return out, valid_counts

    power_of_two = page_size & (page_size - 1) == 0
    values = (
        *(x.data_ptr() for x in tensors),
        block_table.stride(0),
        topk_indices.stride(0),
        out.stride(0),
        block_table.shape[1],
        page_size,
        page_size.bit_length() - 1 if power_of_two else -1,
        block_stride_rows,
    )
    _launch(kernel[0], num_rows, values, device)
    return out, valid_counts
