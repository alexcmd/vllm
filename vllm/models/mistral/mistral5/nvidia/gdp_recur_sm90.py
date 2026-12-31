# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA recurrence kernel for Mistral 5's Gated DeltaProduct decodes on SM90.

Released FlashInfer cannot clamp the log decay in its Cake kernel, so on SM90 every
decode and speculative verify of these layers ran FLA's recurrent kernel over tokens
expanded into Householder steps. This kernel runs the same recurrence in one launch,
from the raw projections. For token `t` of window `n`, at row `p = query_start_loc[n]
+ t` of the batch, and head `h`::

    g = max(-exp(A_log[h]) * softplus(decay[p, h] + dt_bias[h]), lower_bound)
    S = exp(g) * S                                  # the decay, once per token
    for j in range(3):                              # the Householder updates
        kj = k[p, h, j] / sqrt(sum(k[p, h, j] ** 2) + 1e-6)
        S += outer((v[p, h, j] - S @ kj) * sigmoid(beta[p, h, j]), kj)
    qn = q[p, h] / sqrt(sum(q[p, h] ** 2) + 1e-6) * 128 ** -0.5
    out[p, h] = S @ qn
    ssm_state[state_indices[n, t], h] = S

State slots, as in `gated_delta_net_decode`: `S` starts from column
`num_accepted_tokens[n] - 1` of the window's row of `state_indices`, the state after
the last token that the previous step accepted (column 0 without accepted counts), and
the state after token `t` goes to column `t`. Null, negative and out-of-pool slots are
never read or written. Offsets, slots and counts are read on the device, so a captured
graph replays any windows of up to `state_indices.shape[1]` tokens. Token rows without
a window or a state to start from (CUDA-graph padding) output zeros.

The kernel is Nemotron Shortcut's (`nemotron_shortcut/nvidia/gdp_recur.py`): a head's
64 state rows are split over `64 / rows` CTAs, and every global load of the prologue is
issued before the first use. It differs in the log-decay clamp, in taking FLA's inputs
(packed ragged windows, raw slots and counts, any strides, so `gdn_decode_prep`'s
update-major betas and the projection's head-major ones both need no copy), and in the
order of the sums: 4 neighbouring columns, then halves from the top column bit down. A
row's results thus depend neither on the batch nor on the tile.

All arithmetic is FP32 with denormals. The gates are computed as `_gates` does, op for
op, and exp, division and square root are libdevice's and IEEE's, where Triton's
`tl.exp` and `/` are approximate. States differ from FLA's in the last bits.
"""

# CUDA source: its lines keep the kernel's own layout.
# ruff: noqa: E501

import ctypes
import os
from collections.abc import Iterable
from typing import Any

import torch

from vllm.models.nemotron_shortcut.nvidia.gdp_recur import load_kernels
from vllm.platforms import current_platform

HEAD_K = 128
HEAD_V = 64
NUM_HOUSEHOLDER = 3
# Window widths served: one-token decodes and the verifies of 1 to 3 drafts.
WINDOWS = frozenset({1, 2, 3, 4})

# (most state heads of a launch, (state rows per CTA, rows per lane, lanes per row)):
# more CTAs per head for small batches. Nemotron Shortcut's table, except that the first
# tile serves up to 32 heads instead of 16: its 4 CTAs per head then still get an SM each
# (H200 has 132), and SM90 lacks the FP32x2 FMA that lets two warps share a scheduler.
# An estimate; `test_gdp_sm90.py --sweep` measures it. Results do not depend on the tile.
TILES: tuple[tuple[int, tuple[int, int, int]], ...] = (
    (32, (16, 1, 8)),
    (64, (32, 1, 8)),
    (640, (16, 2, 8)),
    (2**31, (64, 4, 8)),
)

KERNEL_NAME = "mistral5_gdp_recur_sm90"

_CUDA_SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;
#define NHH 3
#define DK 128
#define NK (WINDOW * NHH)
#define THREADS (ROWS / RPL * LANES)
#define NCH (DK / (4 * LANES))

__device__ __forceinline__ float bf_lo(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(u32 x) { return __uint_as_float(x & 0xffff0000u); }
// Round to nearest even.
__device__ __forceinline__ u16 to_bf16(float f) {
  u32 u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (u16)(u >> 16);
}

__device__ __forceinline__ float4 scaled(float4 x, float a) {
  return make_float4(__fmul_rn(x.x, a), __fmul_rn(x.y, a), __fmul_rn(x.z, a), __fmul_rn(x.w, a));
}
// a * x + y
__device__ __forceinline__ float4 axpy(float a, float4 x, float4 y) {
  return make_float4(__fmaf_rn(a, x.x, y.x), __fmaf_rn(a, x.y, y.y), __fmaf_rn(a, x.z, y.z), __fmaf_rn(a, x.w, y.w));
}
__device__ __forceinline__ float dot4(float4 x, float4 y) {
  float s = __fmaf_rn(x.x, y.x, __fmul_rn(x.y, y.y));
  s = __fmaf_rn(x.z, y.z, s);
  return __fmaf_rn(x.w, y.w, s);
}

// d[i] = S[i] . y over a row's lanes: sums of 4 neighbouring columns, then of halves
// from the top column bit down, first in the lane, then by shuffles.
__device__ __forceinline__ void row_dots(const float4 (&S)[RPL][NCH], const float4 (&y)[NCH], float (&d)[RPL]) {
#pragma unroll
  for (int i = 0; i < RPL; ++i) {
    float p[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) p[c] = dot4(S[i][c], y[c]);
#if NCH == 8
#pragma unroll
    for (int c = 0; c < 4; ++c) p[c] = __fadd_rn(p[c], p[c + 4]);
#endif
#if NCH >= 4
    p[0] = __fadd_rn(p[0], p[2]);
    p[1] = __fadd_rn(p[1], p[3]);
#endif
#if NCH >= 2
    p[0] = __fadd_rn(p[0], p[1]);
#endif
    d[i] = p[0];
  }
#pragma unroll
  for (int off = LANES / 2; off > 0; off >>= 1)
#pragma unroll
    for (int i = 0; i < RPL; ++i) d[i] = __fadd_rn(d[i], __shfl_xor_sync(0xffffffffu, d[i], off));
}

// One CTA = ROWS state rows of one (window, head). LANES lanes share a group of RPL
// rows: lane u holds columns 4 * u + 4 * LANES * c + {0..3} (c < NCH) of each.
extern "C" __global__ void __launch_bounds__(THREADS) mistral5_gdp_recur_sm90(
    const u16* __restrict__ q, const u16* __restrict__ k, const u16* __restrict__ v,
    const u16* __restrict__ decay, const u16* __restrict__ beta,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, const int* __restrict__ slots,
    const int* __restrict__ offsets, const int* __restrict__ accepted,
    u16* __restrict__ out,
    int heads, int num_windows, int num_tokens, int pool_size, int null_slot,
    float scale, float lower_bound,
    i64 q_t, i64 q_h, i64 k_t, i64 k_h, i64 k_j, i64 v_t, i64 v_h, i64 v_j,
    i64 d_t, i64 d_h, i64 b_t, i64 b_h, i64 b_j,
    i64 s_p, i64 s_h, i64 s_r, i64 i_n, i64 i_t, i64 o_t, i64 o_h) {
  __shared__ __align__(16) float s_k[NK][DK];
  __shared__ __align__(16) float s_q[WINDOW][DK];
  __shared__ float s_v[NK][ROWS];
  __shared__ float s_beta[NK];
  __shared__ float s_alpha[WINDOW];

  const int tid = threadIdx.x;
  const int n = blockIdx.x / heads, h = blockIdx.x - n * heads;
  const int row0 = blockIdx.y * ROWS;

  // The window: tokens [first, first + len), its slots and the one it starts from.
  const int first = offsets[n], len = offsets[n + 1] - first, num_real = offsets[num_windows];
  const int start_col = accepted ? accepted[n] - 1 : 0;
  int slot[WINDOW], source = -1;
#pragma unroll
  for (int t = 0; t < WINDOW; ++t) slot[t] = slots[n * i_n + t * i_t];
#pragma unroll
  for (int t = 0; t < WINDOW; ++t)
    if (t == start_col) source = slot[t];
  const bool live = len > 0 && source >= 0 && source != null_slot && source < pool_size;

  // Zeros for tokens without a state and for the token rows past the last window, which
  // pad a replayed graph: window n takes care of rows n * WINDOW + t.
  if (tid < ROWS) {
#pragma unroll
    for (int t = 0; t < WINDOW; ++t) {
      const i64 pad = (i64)n * WINDOW + t;
      if (!live && t < len) out[(first + t) * o_t + h * o_h + row0 + tid] = 0;
      if (pad >= num_real && pad < num_tokens) out[pad * o_t + h * o_h + row0 + tid] = 0;
    }
  }
  if (!live) return;

  const int group = tid / LANES, u = tid % LANES;
  const i64 lane_off = h * s_h + (row0 + group * RPL) * s_r + 4 * u;
  float4 S[RPL][NCH];
  {
    const float* src = state + source * s_p + lane_off;
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int c = 0; c < NCH; ++c) S[i][c] = *reinterpret_cast<const float4*>(src + i * s_r + c * 4 * LANES);
  }

  // Every global load of the prologue is issued before any of them is used.
  const int warp = tid >> 5, lane = tid & 31;
  constexpr int NWARPS = THREADS / 32;
  constexpr int NVEC = NK + WINDOW;  // the window's keys, then its queries
  constexpr int VECS = (NVEC + NWARPS - 1) / NWARPS;
  constexpr int VALS = (NK * ROWS + THREADS - 1) / THREADS;
  uint2 raw[VECS];
#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    const int vec = warp + i * NWARPS;
    raw[i] = make_uint2(0u, 0u);
    if (vec < NK) {
      const int t = vec / NHH, j = vec - t * NHH;
      if (t < len) raw[i] = *reinterpret_cast<const uint2*>(k + (first + t) * k_t + h * k_h + j * k_j + 4 * lane);
    } else if (vec < NVEC) {
      const int t = vec - NK;
      if (t < len) raw[i] = *reinterpret_cast<const uint2*>(q + (first + t) * q_t + h * q_h + 4 * lane);
    }
  }
  u16 raw_v[VALS];
#pragma unroll
  for (int i = 0; i < VALS; ++i) {
    const int at = tid + i * THREADS;
    raw_v[i] = 0;
    if (at < NK * ROWS) {
      const int vec = at / ROWS, t = vec / NHH, j = vec - t * NHH;
      if (t < len) raw_v[i] = v[(first + t) * v_t + h * v_h + j * v_j + row0 + at - vec * ROWS];
    }
  }
  u16 raw_beta = 0, raw_decay = 0;
  float bias = 0.0f, a = 0.0f;
  if (tid < NK) {
    const int t = tid / NHH, j = tid - t * NHH;
    if (t < len) raw_beta = beta[(first + t) * b_t + h * b_h + j * b_j];
  }
  if (tid < WINDOW && tid < len) {
    raw_decay = decay[(first + tid) * d_t + h * d_h];
    bias = dt_bias[h];
    a = a_log[h];
  }

#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    const int vec = warp + i * NWARPS;
    if (vec < NVEC) {
      float4 x = make_float4(bf_lo(raw[i].x), bf_hi(raw[i].x), bf_lo(raw[i].y), bf_hi(raw[i].y));
      float ss = dot4(x, x);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, off));
      x = scaled(x, 1.0f / sqrtf(__fadd_rn(ss, 1e-6f)));
      if (vec < NK) *reinterpret_cast<float4*>(&s_k[vec][4 * lane]) = x;
      else *reinterpret_cast<float4*>(&s_q[vec - NK][4 * lane]) = scaled(x, scale);
    }
  }
#pragma unroll
  for (int i = 0; i < VALS; ++i) {
    const int at = tid + i * THREADS;
    if (at < NK * ROWS) s_v[at / ROWS][at % ROWS] = bf_lo(raw_v[i]);
  }
  // The gates as PyTorch computes them for FLA (`_gates`), then exp of the clamped log
  // decay. A comparison and not fmaxf, which would turn a NaN into the bound.
  if (tid < NK) s_beta[tid] = 1.0f / (1.0f + expf(-bf_lo(raw_beta)));
  if (tid < WINDOW) {
    const float x = __fadd_rn(bf_lo(raw_decay), bias);
    const float softplus = x > 20.0f ? x : log1pf(expf(x));
    const float g = __fmul_rn(-expf(a), softplus);
    s_alpha[tid] = expf(g < lower_bound ? lower_bound : g);
  }
  __syncthreads();

#pragma unroll
  for (int t = 0; t < WINDOW; ++t) {
    if (t < len) {
      const float alpha = s_alpha[t];
#pragma unroll
      for (int i = 0; i < RPL; ++i)
#pragma unroll
        for (int c = 0; c < NCH; ++c) S[i][c] = scaled(S[i][c], alpha);
#pragma unroll
      for (int j = 0; j < NHH; ++j) {
        const int vec = t * NHH + j;
        float4 key[NCH];
#pragma unroll
        for (int c = 0; c < NCH; ++c) key[c] = *reinterpret_cast<const float4*>(&s_k[vec][4 * u + 4 * LANES * c]);
        const float strength = s_beta[vec];
        float read[RPL];
        row_dots(S, key, read);
#pragma unroll
        for (int i = 0; i < RPL; ++i) {
          const float coef = __fmul_rn(__fsub_rn(s_v[vec][group * RPL + i], read[i]), strength);
#pragma unroll
          for (int c = 0; c < NCH; ++c) S[i][c] = axpy(coef, key[c], S[i][c]);
        }
      }
      if (slot[t] >= 0 && slot[t] != null_slot && slot[t] < pool_size) {
        float* dst = state + slot[t] * s_p + lane_off;
#pragma unroll
        for (int i = 0; i < RPL; ++i)
#pragma unroll
          for (int c = 0; c < NCH; ++c) *reinterpret_cast<float4*>(dst + i * s_r + c * 4 * LANES) = S[i][c];
      }
      float4 query[NCH];
#pragma unroll
      for (int c = 0; c < NCH; ++c) query[c] = *reinterpret_cast<const float4*>(&s_q[t][4 * u + 4 * LANES * c]);
      float value[RPL];
      row_dots(S, query, value);
      if (u < RPL) {
        float mine = value[0];
#pragma unroll
        for (int i = 1; i < RPL; ++i) mine = u == i ? value[i] : mine;
        out[(first + t) * o_t + h * o_h + row0 + group * RPL + u] = to_bf16(mine);
      }
    }
  }
}
"""

_ARG_TYPES = (
    (ctypes.c_void_p,) * 12
    + (ctypes.c_int,) * 5
    + (ctypes.c_float,) * 2
    + (ctypes.c_longlong,) * 20
)
# (function, module) per (device, window, tile).
_KERNELS: dict[tuple, tuple[Any, Any]] = {}


def enabled() -> bool:
    """`VLLM_M5_DISABLE_SM90_GDP=1` keeps the stock decode path."""
    return not int(os.getenv("VLLM_M5_DISABLE_SM90_GDP") or 0)


def supported(
    num_householder: int,
    key_dim: int,
    value_dim: int,
    key_heads: int,
    value_heads: int,
    model_dtype: torch.dtype,
    state_dtype: torch.dtype,
) -> bool:
    """Whether this kernel serves a layer of these per-rank shapes and dtypes on the
    current device: SM90, BF16 activations and FP32 states."""
    return (
        num_householder == NUM_HOUSEHOLDER
        and (key_dim, value_dim) == (HEAD_K, HEAD_V)
        and key_heads == value_heads
        and (model_dtype, state_dtype) == (torch.bfloat16, torch.float32)
        and current_platform.is_cuda()
        and current_platform.is_device_capability((9, 0))
    )


def tile_config(state_heads: int) -> tuple[int, int, int]:
    """The tile of a launch over `state_heads` = windows x heads."""
    return next(tile for most, tile in TILES if state_heads <= most)


def _kernel(device: torch.device, window: int, tile: tuple[int, int, int]) -> Any:
    key = (device.index, window, tile)
    if key not in _KERNELS:
        rows, rpl, lanes = tile
        threads = rows // rpl * lanes
        assert (
            HEAD_V % rows == rows % rpl == HEAD_K % (4 * lanes) == threads % 32 == 0
            and rpl <= lanes <= 32
            and threads >= NUM_HOUSEHOLDER * window
        ), f"Invalid GDP tile {tile}"
        defines = [
            f"-DWINDOW={window}",
            f"-DROWS={rows}",
            f"-DRPL={rpl}",
            f"-DLANES={lanes}",
        ]
        _KERNELS[key] = load_kernels(
            device, _CUDA_SRC, f"{KERNEL_NAME}.cu", defines, (KERNEL_NAME,)
        )[0]
    return _KERNELS[key][0]


def precompile(
    windows: Iterable[int], heads: int, max_windows: int, device: torch.device
) -> None:
    """Load every program that batches of up to `max_windows` windows launch. Modules
    cannot be loaded while a CUDA graph is captured."""
    tiles = {tile_config(batch * heads) for batch in range(1, max_windows + 1)}
    for window in sorted(windows):
        for tile in sorted(tiles):
            _kernel(device, window, tile)


def _launch(
    function: Any,
    grid: tuple[int, int],
    threads: int,
    values: tuple,
    device: torch.device,
) -> None:
    from cuda.bindings import driver as cu

    stream = cu.CUstream(torch.cuda.current_stream(device).cuda_stream)
    (err,) = cu.cuLaunchKernel(
        function, *grid, 1, threads, 1, 1, 0, stream, (values, _ARG_TYPES), 0
    )
    assert err == cu.CUresult.CUDA_SUCCESS, err


def gdp_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    null_slot: int,
    output: torch.Tensor,
    tile: tuple[int, int, int] | None = None,
) -> None:
    """Run the recurrence over packed windows of convolved tokens; see the module's
    docstring. Updates `ssm_state` in place and writes `output`.

    Args:
        q: [tokens, heads, 128] BF16 queries. Any strides between rows, like every
            other tensor here.
        k: [tokens, heads, 3, 128] BF16 keys.
        v: [tokens, heads, 3, 64] BF16 values.
        decay: [tokens, heads] BF16 decay logits.
        beta_logits: [tokens, heads, 3] BF16 pre-sigmoid update strengths.
        a_log: [heads] FP32 log decay base parameter.
        dt_bias: [heads] FP32 decay bias parameter.
        lower_bound: optional minimum of the log decay.
        ssm_state: [slots, heads, 64, 128] FP32 recurrent states.
        state_indices: [windows, width] slots, width in `WINDOWS`.
        query_start_loc: [windows + 1] token offsets; a window holds up to width
            tokens.
        num_accepted_tokens: [windows] tokens accepted from the previous windows; None
            starts from column 0.
        null_slot: the slot that marks a missing state.
        output: [tokens, heads, 64] BF16.
        tile: overrides `tile_config`.

    """
    num_windows, window = state_indices.shape
    num_tokens, heads, _ = q.shape
    if not num_tokens:
        return
    assert q.shape == (num_tokens, heads, HEAD_K)
    assert k.shape == (num_tokens, heads, NUM_HOUSEHOLDER, HEAD_K)
    assert v.shape == (num_tokens, heads, NUM_HOUSEHOLDER, HEAD_V)
    assert decay.shape == (num_tokens, heads)
    assert beta_logits.shape == (num_tokens, heads, NUM_HOUSEHOLDER)
    assert output.shape == (num_tokens, heads, HEAD_V)
    assert ssm_state.shape[1:] == (heads, HEAD_V, HEAD_K)
    assert a_log.shape == dt_bias.shape == (heads,)
    assert num_tokens <= num_windows * window and window in WINDOWS
    assert all(x.dtype == torch.bfloat16 for x in (q, k, v, decay, beta_logits, output))
    assert all(x.dtype == torch.float32 for x in (a_log, dt_bias, ssm_state))
    assert all(x.stride(-1) == 1 for x in (q, k, v, a_log, dt_bias, ssm_state, output))
    # Keys and queries are read 8 bytes at a time, states 16.
    for x, unit in ((q, 8), (k, 8), (ssm_state, 16)):
        assert x.data_ptr() % unit == 0
        assert all(stride % 4 == 0 for stride in x.stride()[:-1])

    slots, offsets, accepted = (
        x if x is None or x.dtype == torch.int32 else x.to(torch.int32)
        for x in (state_indices, query_start_loc, num_accepted_tokens)
    )
    assert slots is not None and offsets is not None
    assert offsets.shape == (num_windows + 1,) and offsets.is_contiguous()
    assert accepted is None or (
        accepted.shape == (num_windows,) and accepted.is_contiguous()
    )

    if tile is None:
        tile = tile_config(num_windows * heads)
    rows, rpl, lanes = tile
    values = (
        *(x.data_ptr() for x in (q, k, v, decay, beta_logits, a_log, dt_bias)),
        ssm_state.data_ptr(),
        slots.data_ptr(),
        offsets.data_ptr(),
        0 if accepted is None else accepted.data_ptr(),
        output.data_ptr(),
        heads,
        num_windows,
        num_tokens,
        ssm_state.shape[0],
        null_slot,
        HEAD_K**-0.5,
        float("-inf") if lower_bound is None else lower_bound,
        *q.stride()[:2],
        *k.stride()[:3],
        *v.stride()[:3],
        *decay.stride(),
        *beta_logits.stride(),
        *ssm_state.stride()[:3],
        *slots.stride(),
        *output.stride()[:2],
    )
    _launch(
        _kernel(q.device, window, tile),
        (num_windows * heads, HEAD_V // rows),
        rows // rpl * lanes,
        values,
        q.device,
    )
