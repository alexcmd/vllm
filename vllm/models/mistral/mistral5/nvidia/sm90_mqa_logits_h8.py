# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill MQA logits of the Mistral 5 indexer over its 8 real heads, on SM90.

DeepGEMM's host code takes 32 or 64 indexer heads, so `Mistral5Indexer` appends 24
zero heads to its 8 and `fp8_fp4_mqa_logits` multiplies them like any others. The
kernel here reads the first 8 heads of the same padded tensors and returns the same
bits in the same layout. For query row `i` and key `ks[i] <= n < ke[i]`::

    logits[i, n - ks[i]] = k_scale[n] * sum(relu(q[i, h] @ k[n]) * weights[i, h])

It also cuts the work differently. DeepGEMM's prefill kernel hands out tiles of 4
query rows, each over all of its keys, so a call keeps at most `rows / 4` SMs busy: 32
of 132 for the 128 rows that the 512 MiB logits budget allows at 1M keys. (Its template
with 8 heads would tile 16 rows and keep 8 SMs busy.) A task here is a tile of 16 rows
times a run of keys, with as many runs as it takes to fill the SMs.

Bits. A logit is a rounded product per head, summed as ((0+1)+(2+3))+((4+5)+(6+7)) and
scaled by the key's power of two. DeepGEMM's 32-head sum is the same one: the zero heads
add +0 to each rounded product (which also turns a -0 into +0) before the products of
different heads meet. With 8 heads its template adds two products directly, and the
compiler may fuse one of them into an FMA, which rounds once instead of twice; so every
operation below is an intrinsic with explicit rounding, which is never fused. Equality
needs what the indexer's key cache guarantees, power-of-two key scales, and logits
outside the FP32 denormals.

Columns. A wgmma thread gets two adjacent columns out of every eight. The query heads
are loaded so that those are the 8 heads of 4 rows: a thread reduces its logits alone,
where DeepGEMM shuffles between 4 lanes and then stores each logit 4 times.

Decodes keep DeepGEMM's paged kernel on 32 heads. It reads the same quantized queries,
and even so its matmul takes less time than reading the keys from memory.

`VLLM_M5_INDEXER_H8`: 1 (default), 0 (DeepGEMM only) or `verify` (run both, compare
every bit, return DeepGEMM's; slow).
"""

# CUDA source: its lines keep the kernel's own layout.
# ruff: noqa: E501

import ctypes
import fcntl
import functools
import hashlib
import os
import tempfile
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils import deep_gemm
from vllm.utils.math_utils import cdiv, round_up

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

NUM_HEADS = 8
HEAD_DIM = 128
# Heads that `Mistral5Indexer` pads its queries to for DeepGEMM.
PADDED_HEADS = 32

# ROWS, KEYS, MATH_THREADS + 32 and sizeof(Smem) of the source below, which asserts the last.
ROW_TILE = 16
KEY_TILE = 128
THREADS = 288
SMEM_BYTES = 187392
# Start-up cost of a task, in key tiles. Only steers `key_runs`.
TASK_OVERHEAD = 2

KERNEL_NAME = "mistral5_sm90_mqa_logits_h8"

_CUDA_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

enum : u32 {
  ROWS = 16, HEADS = 8, DIM = 128,  // ROWS x HEADS are the 128 columns of a matmul
  KEYS = 128,                       // keys per tile, 64 per math warpgroup
  MATH_THREADS = 256,
  Q_STAGES = 3, K_STAGES = 8,
  Q_BOX = 1024,                     // bytes of 2 heads x 4 rows
};

struct __align__(64) TensorMap { u64 opaque[16]; };

struct __align__(1024) Smem {
  unsigned char q[Q_STAGES][ROWS * HEADS * DIM];
  unsigned char k[K_STAGES][KEYS * DIM];
  float k_scale[K_STAGES][KEYS];
  float weight[Q_STAGES][ROWS][HEADS];
  u32 begin[Q_STAGES][ROWS], count[Q_STAGES][ROWS];  // each row's keys
  u32 first[Q_STAGES], tiles[Q_STAGES];              // the task's run of key tiles
  u64 q_full[Q_STAGES], q_empty[Q_STAGES], k_full[K_STAGES], k_empty[K_STAGES];
};
static_assert(sizeof(Smem) == SMEM_BYTES, "the launch reserves SMEM_BYTES");

#ifndef HOST_EMULATION  // host_check/ supplies these to run the kernel on the CPU
__device__ __forceinline__ u32 smem_address(const void* p) { return (u32)__cvta_generic_to_shared(p); }

// Barriers and TMA loads, as in cutlass/arch/barrier.h and cute/arch/copy_sm90_tma.hpp.
__device__ __forceinline__ void barrier_init(u64* barrier, u32 arrivals) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_address(barrier)), "r"(arrivals) : "memory");
}
__device__ __forceinline__ void barrier_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void barrier_arrive(u64* barrier) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_address(barrier)) : "memory");
}
__device__ __forceinline__ void barrier_arrive_expect(u64* barrier, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_address(barrier)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barrier_wait(u64* barrier, u32 parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
      "@P1 bra DONE;\n"
      "bra LAB_WAIT;\n"
      "DONE:\n"
      "}"
      :: "r"(smem_address(barrier)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void tma_load_2d(const TensorMap* map, u64* barrier, void* dst, u32 x, u32 y) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%3, %4}], [%2], %5;"
      :: "r"(smem_address(dst)), "l"((u64)map), "r"(smem_address(barrier)), "r"(x), "r"(y), "l"(0x1000000000000000ull)
      : "memory");
}
__device__ __forceinline__ void tma_load_3d(const TensorMap* map, u64* barrier, void* dst, u32 x, u32 y, u32 z) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%3, %4, %5}], [%2], %6;"
      :: "r"(smem_address(dst)), "l"((u64)map), "r"(smem_address(barrier)), "r"(x), "r"(y), "r"(z), "l"(0x1000000000000000ull)
      : "memory");
}

// FP8 matmul, as in deep_gemm/mma/sm90.cuh, deep_gemm/ptx/wgmma.cuh and cute/arch/mma_sm90_gmma.hpp.
__device__ __forceinline__ u64 matrix(const void* p) {  // 128-byte rows, 128-byte swizzle
  return (u64)1 << 62 | (u64)(8 * DIM >> 4) << 32 | smem_address(p) >> 4;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void fence_register(float& x) { asm volatile("" : "+f"(x) :: "memory"); }
__device__ __forceinline__ void wgmma_64x128x32(u64 a, u64 b, float (&d)[64], u32 accumulate) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
      "%64, %65, p, 1, 1;\n"
      "}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(a), "l"(b), "r"(accumulate));
}
#endif

// relu(a) * u + relu(b) * v, each product rounded before the sum.
__device__ __forceinline__ float relu_pair(float a, float u, float b, float v) {
  return __fadd_rn(__fmul_rn(fmaxf(a, 0.f), u), __fmul_rn(fmaxf(b, 0.f), v));
}

// CTA `c` runs tasks c, c + CTAs, ...: task t is row tile t % row_tiles on key run
// t / row_tiles of `num_runs`, so SMs next to each other read the same keys.
// Threads 0-255 multiply; the warp after them feeds them rows and keys.
extern "C" __global__ void __launch_bounds__(MATH_THREADS + 32, 1) mistral5_sm90_mqa_logits_h8(
    const u32 num_rows, const u32 num_keys, const u32 num_runs, const u32 weight_stride, const u64 logit_stride,
    const u32* row_begin, const u32* row_end, const float* weights, float* logits,
    const __grid_constant__ TensorMap q_map, const __grid_constant__ TensorMap k_map,
    const __grid_constant__ TensorMap k_scale_map) {
  extern __shared__ __align__(1024) unsigned char smem[];
  Smem& s = *reinterpret_cast<Smem*>(smem);
  const u32 thread = threadIdx.x, lane = thread % 32;
  const u32 row_tiles = (num_rows + ROWS - 1) / ROWS, num_tasks = row_tiles * num_runs;

  if (thread == MATH_THREADS) {
#pragma unroll
    for (u32 i = 0; i < Q_STAGES; ++i) barrier_init(&s.q_full[i], 1), barrier_init(&s.q_empty[i], MATH_THREADS);
#pragma unroll
    for (u32 i = 0; i < K_STAGES; ++i) barrier_init(&s.k_full[i], 1), barrier_init(&s.k_empty[i], MATH_THREADS);
    barrier_init_fence();
  }
  __syncthreads();

  if (thread >= MATH_THREADS) {
    u32 issued = 0;  // key tiles of this CTA so far
    for (u32 n = 0, task = blockIdx.x; task < num_tasks; ++n, task += gridDim.x) {
      const u32 stage = n % Q_STAGES, row0 = task % row_tiles * ROWS, run = task / row_tiles;
      barrier_wait(&s.q_empty[stage], n / Q_STAGES % 2 ^ 1);

      // Lane l loads the keys' range of row l and 4 of the head weights of row l / 2.
      u32 lo = 0, hi = 0;
      if (lane < ROWS && row0 + lane < num_rows) lo = row_begin[row0 + lane], hi = row_end[row0 + lane];
      hi = hi < num_keys ? hi : num_keys;
      float4 w = make_float4(0.f, 0.f, 0.f, 0.f);
      if (row0 + lane / 2 < num_rows)
        w = *reinterpret_cast<const float4*>(weights + (u64)(row0 + lane / 2) * weight_stride + lane % 2 * 4);
      *reinterpret_cast<float4*>(&s.weight[stage][lane / 2][lane % 2 * 4]) = w;
      if (lane < ROWS) s.begin[stage][lane] = lo, s.count[stage][lane] = lo < hi ? hi - lo : 0;

      // The tiles from the rows' first key to their last, and this task's run of them.
      u32 first = lo < hi ? lo : 0xffffffffu, last = lo < hi ? hi : 0;
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        const u32 a = __shfl_xor_sync(0xffffffffu, first, offset), b = __shfl_xor_sync(0xffffffffu, last, offset);
        first = a < first ? a : first;
        last = b > last ? b : last;
      }
      u32 tiles = 0;
      if (first < last) {
        first = first / 4 * 4;  // TMA reads the key scales from a 16-byte boundary
        const u32 all = (last - first + KEYS - 1) / KEYS, from = run * all / num_runs;
        tiles = (run + 1) * all / num_runs - from;
        first += from * KEYS;
      }
      if (lane == 0) s.first[stage] = first, s.tiles[stage] = tiles;
      __syncwarp();

      if (lane == 0) {
        // Matmul column 8 * (4 * i + j) + 2 * r + h is head 2 * j + h of row 4 * i + r.
        u32 bytes = 0;
#pragma unroll
        for (u32 i = 0; i < ROWS / 4; ++i) {
          if (row0 + 4 * i >= num_rows) continue;
#pragma unroll
          for (u32 j = 0; j < HEADS / 2; ++j)
            tma_load_3d(&q_map, &s.q_full[stage], s.q[stage] + (4 * i + j) * Q_BOX, 0, 2 * j, row0 + 4 * i);
          bytes += HEADS / 2 * Q_BOX;
        }
        barrier_arrive_expect(&s.q_full[stage], bytes);

        for (u32 t = 0; t < tiles; ++t) {
          const u32 slot = (issued + t) % K_STAGES, key = first + t * KEYS;
          barrier_wait(&s.k_empty[slot], (issued + t) / K_STAGES % 2 ^ 1);
          tma_load_2d(&k_map, &s.k_full[slot], s.k[slot], 0, key);
          tma_load_2d(&k_scale_map, &s.k_full[slot], s.k_scale[slot], key, 0);
          barrier_arrive_expect(&s.k_full[slot], KEYS * DIM + KEYS * 4);
        }
      }
      issued += tiles;
    }
  } else {
    // A thread's 64 accumulators: rows 4 * i + lane % 4 on keys `key` and `key + 8` of a
    // tile, acc[16 * i + 4 * j + 2 * c + h] being head 2 * j + h on key `key + 8 * c`.
    const u32 key = thread / 32 * 16 + lane / 4, half = thread / 128;
    float acc[64];
    u32 seen = 0;  // key tiles of this CTA so far
    for (u32 n = 0, task = blockIdx.x; task < num_tasks; ++n, task += gridDim.x) {
      const u32 stage = n % Q_STAGES;
      barrier_wait(&s.q_full[stage], n / Q_STAGES % 2);
      float w[4][HEADS];
      u32 begin[4], count[4];
      float* out[4];
#pragma unroll
      for (u32 i = 0; i < 4; ++i) {
        const u32 row = 4 * i + lane % 4;
#pragma unroll
        for (u32 h = 0; h < HEADS; ++h) w[i][h] = s.weight[stage][row][h];
        begin[i] = s.begin[stage][row];
        count[i] = s.count[stage][row];
        out[i] = logits + (task % row_tiles * ROWS + row) * logit_stride;
      }
      const u32 first = s.first[stage], tiles = s.tiles[stage];

      for (u32 t = 0; t < tiles; ++t, ++seen) {
        const u32 slot = seen % K_STAGES;
        barrier_wait(&s.k_full[slot], seen / K_STAGES % 2);
        const float scale[2] = {s.k_scale[slot][key], s.k_scale[slot][key + 8]};
#pragma unroll
        for (u32 i = 0; i < 64; ++i) fence_register(acc[i]);
        wgmma_fence();
#pragma unroll
        for (u32 d = 0; d < DIM / 32; ++d)
          wgmma_64x128x32(matrix(s.k[slot] + half * 64 * DIM + 32 * d), matrix(s.q[stage] + 32 * d), acc, d > 0);
        wgmma_commit();
#pragma unroll
        for (u32 i = 0; i < 64; ++i) fence_register(acc[i]);
        wgmma_wait();
        barrier_arrive(&s.k_empty[slot]);

#pragma unroll
        for (u32 i = 0; i < 4; ++i) {
#pragma unroll
          for (u32 c = 0; c < 2; ++c) {
            float pair[4];
#pragma unroll
            for (u32 j = 0; j < 4; ++j)
              pair[j] = relu_pair(acc[16 * i + 4 * j + 2 * c], w[i][2 * j], acc[16 * i + 4 * j + 2 * c + 1], w[i][2 * j + 1]);
            const float sum = __fadd_rn(__fadd_rn(pair[0], pair[1]), __fadd_rn(pair[2], pair[3]));
            const u32 at = first + t * KEYS + key + 8 * c - begin[i];
            // The exact product; adding +0 turns a -0 into the zero heads' +0.
            if (at < count[i]) out[i][at] = __fmaf_rn(sum, scale[c], 0.f);
          }
        }
      }
      barrier_arrive(&s.q_empty[stage]);
    }
  }
}
"""

# (function, SMs, module) by device index.
_KERNELS: dict[int, tuple[Any, int, Any]] = {}


def _compile(source: str, options: list[str]) -> bytes:
    """The cubin of `source`. NVRTC's defaults apply: no fast math, denormals kept."""
    from cuda.bindings import nvrtc

    success = nvrtc.nvrtcResult.NVRTC_SUCCESS
    err, program = nvrtc.nvrtcCreateProgram(
        source.encode(), f"{KERNEL_NAME}.cu".encode(), 0, [], []
    )
    assert err == success, err
    (err,) = nvrtc.nvrtcCompileProgram(
        program, len(options), [option.encode() for option in options]
    )
    if err != success:
        _, size = nvrtc.nvrtcGetProgramLogSize(program)
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(program, log)
        raise RuntimeError(f"{KERNEL_NAME}: NVRTC failed ({options}):\n{log.decode()}")
    _, size = nvrtc.nvrtcGetCUBINSize(program)
    cubin = b" " * size
    (err,) = nvrtc.nvrtcGetCUBIN(program, cubin)
    assert err == success, err
    nvrtc.nvrtcDestroyProgram(program)
    return cubin


def cached_build(key: Iterable[str], build: Callable[[], bytes], root: str) -> bytes:
    """`build()`, or the bytes an earlier call with this `key` kept under `root`.

    Processes that start together (the TP ranks) build once: the rest wait on the
    entry's lock and read the file. It is renamed into place whole and starts with the
    digest of its content, so a partial or damaged one is rebuilt.
    """
    name = hashlib.sha256("\0".join(key).encode()).hexdigest()
    path = os.path.join(root, name)
    os.makedirs(root, mode=0o700, exist_ok=True)
    with open(f"{path}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with open(path, "rb") as file:
                digest, content = file.read(32), file.read()
            if hashlib.sha256(content).digest() == digest:
                return content
        except FileNotFoundError:
            pass
        content = build()
        partial = f"{path}.{os.getpid()}"
        with open(partial, "wb") as file:
            file.write(hashlib.sha256(content).digest() + content)
        os.replace(partial, path)
    return content


def _checked(result: tuple) -> Any:
    """The value of a CUDA driver call, raising unless it succeeded."""
    from cuda.bindings import driver as cu

    status, *values = result
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{KERNEL_NAME}: CUDA driver error {status}")
    return values[0] if values else None


def load_kernel(device: torch.device) -> tuple[Any, int]:
    """The kernel's CUDA function on `device` and the device's number of SMs. The first
    call builds or reads the kernel and loads its module, which CUDA does not allow while
    a graph is captured."""
    index = torch.cuda.current_device() if device.index is None else device.index
    if index not in _KERNELS:
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        major, minor = torch.cuda.get_device_capability(device)
        options = [
            f"--gpu-architecture=sm_{major}{minor}a",
            "-std=c++17",
            f"-DSMEM_BYTES={SMEM_BYTES}",
        ]
        key = [_CUDA_SRC, *options, str(nvrtc.nvrtcVersion()[1:])]
        build = functools.partial(_compile, _CUDA_SRC, options)
        try:
            root = os.path.join(envs.VLLM_CACHE_ROOT, KERNEL_NAME)
            cubin = cached_build(key, build, root)
        except OSError:  # e.g. a read-only home
            root = os.path.join(tempfile.gettempdir(), f"{KERNEL_NAME}-{os.getuid()}")
            cubin = cached_build(key, build, root)
        with torch.accelerator.device_index(index):
            torch.cuda.init()
            module = _checked(cu.cuModuleLoadData(cubin))
            function = _checked(cu.cuModuleGetFunction(module, KERNEL_NAME.encode()))
            smem = cu.CUfunction_attribute
            smem = smem.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            _checked(cu.cuFuncSetAttribute(function, smem, SMEM_BYTES))
        num_sms = torch.cuda.get_device_properties(index).multi_processor_count
        _KERNELS[index] = function, num_sms, module
    return _KERNELS[index][:2]


@functools.lru_cache(maxsize=4096)
def key_runs(row_tiles: int, key_tiles: int, num_sms: int) -> int:
    """Into how many runs to cut the keys of each row tile.

    The SMs take the `row_tiles * runs` tasks in turns, so the call lasts as long as
    the SM with the most tasks. Results do not depend on it.
    """

    def duration(runs: int) -> int:
        most_tasks = cdiv(row_tiles * runs, num_sms)
        return most_tasks * (cdiv(key_tiles, runs) + TASK_OVERHEAD)

    return min(range(1, min(key_tiles, num_sms) + 1), key=duration)


@functools.lru_cache(maxsize=256)
def _tensor_map(
    pointer: int,
    is_fp8: bool,
    dims: tuple[int, ...],
    strides: tuple[int, ...],
    box: tuple[int, ...],
) -> Any:
    """TMA descriptor of a tensor, innermost dimension first, strides in bytes. It only
    encodes the arguments, so a cached one stays valid."""
    from cuda.bindings import driver as cu

    types, swizzles = cu.CUtensorMapDataType, cu.CUtensorMapSwizzle
    return _checked(
        cu.cuTensorMapEncodeTiled(
            types.CU_TENSOR_MAP_DATA_TYPE_UINT8
            if is_fp8
            else types.CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
            len(dims),
            pointer,
            [cu.cuuint64_t(value) for value in dims],
            [cu.cuuint64_t(value) for value in strides],
            [cu.cuuint32_t(value) for value in box],
            [cu.cuuint32_t(1)] * len(dims),
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzles.CU_TENSOR_MAP_SWIZZLE_128B
            if is_fp8
            else swizzles.CU_TENSOR_MAP_SWIZZLE_NONE,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    )


def mqa_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
    runs: int | None = None,
) -> torch.Tensor:
    """`fp8_fp4_mqa_logits((q, None), (k, k_scale), weights, ...)` in FP32 for queries
    whose heads past the first 8 are zero, with zero weights.

    Args:
        q: [rows, 8 or more heads, 128] FP8 E4M3.
        k: [keys, 128] FP8 E4M3.
        k_scale: [keys] FP32 powers of two.
        weights: [rows, 8 or more heads] FP32.
        cu_seqlen_ks: [rows] int32, each row's first key.
        cu_seqlen_ke: [rows] int32, the key after its last.
        max_seqlen_k: at least the longest row's keys.
        runs: overrides `key_runs`.

    Returns:
        [rows, max_seqlen_k] FP32 with DeepGEMM's row stride. Row i holds its keys from
        column 0; the columns after them are not written.

    """
    from cuda.bindings import driver as cu

    device = q.device
    num_rows, num_keys = q.shape[0], k.shape[0]
    assert q.shape[1] >= NUM_HEADS and q.shape[2] == k.shape[1] == HEAD_DIM
    assert weights.shape == q.shape[:2] and k_scale.shape == (num_keys,)
    assert cu_seqlen_ks.shape == cu_seqlen_ke.shape == (num_rows,)
    assert q.dtype == k.dtype == torch.float8_e4m3fn
    assert k_scale.dtype == weights.dtype == torch.float32
    assert cu_seqlen_ks.dtype == cu_seqlen_ke.dtype == torch.int32
    assert k.is_contiguous() and k_scale.is_contiguous()
    assert cu_seqlen_ks.is_contiguous() and cu_seqlen_ke.is_contiguous()
    assert q.stride()[1:] == (HEAD_DIM, 1) and weights.stride(1) == 1
    # TMA and the 16-byte loads of the weights.
    assert all(x.data_ptr() % 16 == 0 for x in (q, k, k_scale, weights))
    assert weights.stride(0) % 4 == 0

    stride = round_up(max_seqlen_k, 256)
    logits = torch.empty((num_rows, stride), dtype=torch.float32, device=device)
    if num_rows and max_seqlen_k and num_keys:
        function, num_sms = load_kernel(device)
        row_tiles = cdiv(num_rows, ROW_TILE)
        if runs is None:
            runs = key_runs(row_tiles, cdiv(max_seqlen_k, KEY_TILE), num_sms)
        q_map = _tensor_map(
            q.data_ptr(),
            True,
            (HEAD_DIM, NUM_HEADS, num_rows),
            (HEAD_DIM, q.stride(0)),
            (HEAD_DIM, 2, 4),
        )
        k_map = _tensor_map(
            k.data_ptr(), True, (HEAD_DIM, num_keys), (HEAD_DIM,), (HEAD_DIM, KEY_TILE)
        )
        k_scale_map = _tensor_map(
            k_scale.data_ptr(),
            False,
            (num_keys, 1),
            (round_up(4 * num_keys, 16),),
            (KEY_TILE, 1),
        )
        scalars = (
            *(ctypes.c_uint32(x) for x in (num_rows, num_keys, runs)),
            ctypes.c_uint32(weights.stride(0)),
            ctypes.c_uint64(stride),
            *(
                ctypes.c_void_p(x.data_ptr())
                for x in (cu_seqlen_ks, cu_seqlen_ke, weights, logits)
            ),
        )
        addresses = (
            *(ctypes.addressof(x) for x in scalars),
            *(int(x.getPtr()) for x in (q_map, k_map, k_scale_map)),
        )
        arguments = (ctypes.c_void_p * len(addresses))(*addresses)
        _checked(
            cu.cuLaunchKernel(
                function,
                *(min(num_sms, row_tiles * runs), 1, 1),
                *(THREADS, 1, 1),
                SMEM_BYTES,
                cu.CUstream(torch.cuda.current_stream(device).cuda_stream),
                ctypes.addressof(arguments),
                0,
            )
        )
    return logits[:, :max_seqlen_k]


def count_mismatches(
    logits: torch.Tensor, reference: torch.Tensor, row_lens: torch.Tensor
) -> int:
    """Logits whose bits differ, over the first `row_lens[i]` columns of each row."""
    columns = torch.arange(logits.shape[1], device=logits.device)
    differ = torch.zeros((), dtype=torch.int64, device=logits.device)
    for i in range(0, logits.shape[0], 16):  # bounds the scratch memory
        rows = slice(i, i + 16)
        bits = logits[rows].view(torch.int32) != reference[rows].view(torch.int32)
        differ += (bits & (columns < row_lens[rows, None])).sum()
    return int(differ)


def _deep_gemm_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    *ranges: Any,
) -> torch.Tensor:
    kernel = deep_gemm._fp8_fp4_mqa_logits_impl
    assert kernel is not None
    return kernel((q, None), (k, k_scale), weights, *ranges, logits_dtype=torch.float32)


def _padded_mqa_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    *ranges: Any,
) -> torch.Tensor:
    """`mqa_logits`, after one look at the first call's padding heads."""
    global _padding_checked
    if not _padding_checked:
        if torch.cuda.is_current_stream_capturing():
            # A graph allows no readback. DeepGEMM's kernel needs no check.
            return _deep_gemm_logits(q, k, k_scale, weights, *ranges)
        # A head of zero weight adds nothing, whatever its query holds.
        if bool(weights[:, NUM_HEADS:].any()):
            logger.error("%s: padding heads carry weight, disabled.", KERNEL_NAME)
            deep_gemm.set_padded_mqa_logits((PADDED_HEADS, HEAD_DIM), None)
            return _deep_gemm_logits(q, k, k_scale, weights, *ranges)
        _padding_checked = True
        logger.info("%s: scoring prefills on %d heads.", KERNEL_NAME, NUM_HEADS)
    return mqa_logits(q, k, k_scale, weights, *ranges)


def _verified_mqa_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
) -> torch.Tensor:
    """DeepGEMM's logits, after comparing `mqa_logits` with them bit by bit."""
    arguments = (q, k, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k)
    reference = _deep_gemm_logits(*arguments)
    if not torch.cuda.is_current_stream_capturing():
        row_lens = cu_seqlen_ke - cu_seqlen_ks
        differ = count_mismatches(mqa_logits(*arguments), reference, row_lens)
        _verified["calls"] += 1
        _verified["logits"] += int(row_lens.sum())
        _verified["differ"] += differ
        report = logger.error if differ else logger.info
        if differ or _verified["calls"] % 256 == 1:
            report("%s verify: %s", KERNEL_NAME, _verified)
    return reference


_padding_checked = False
_verified = {"calls": 0, "logits": 0, "differ": 0}


def enable(
    vllm_config: "VllmConfig", layer_names: Iterable[str], device: torch.device
) -> bool:
    """Send the prefill MQA logits of this process to the 8-head kernel if the indexer
    layers `layer_names` are Mistral 5's, with 8 heads, on SM90.

    The indexers' metadata builder calls this at start-up: after the model is built and
    before a CUDA graph is captured. If the kernel cannot be built or loaded, DeepGEMM's
    stays in use.
    """
    mode = os.environ.get("VLLM_M5_INDEXER_H8", "1").strip().lower()
    if mode not in ("0", "1", "verify"):
        raise ValueError(f"VLLM_M5_INDEXER_H8 must be 0, 1 or verify, got {mode!r}")
    if mode == "0" or not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(90)
    ):
        return False

    from vllm.models.mistral.mistral5.nvidia.indexer import MistralIndexerCache

    layers = vllm_config.compilation_config.static_forward_context
    if not all(isinstance(layers.get(x), MistralIndexerCache) for x in layer_names):
        return False
    configs = [vllm_config.model_config.hf_text_config]
    speculative = vllm_config.speculative_config
    if speculative is not None and speculative.draft_model_config is not None:
        draft = speculative.draft_model_config.hf_config.get_text_config()
        if getattr(draft, "index_topk", None) is not None:
            configs.append(draft)
    heads = {
        (getattr(x, "index_n_heads", None), getattr(x, "index_head_dim", None))
        for x in configs
    }
    if heads != {(NUM_HEADS, HEAD_DIM)}:
        logger.warning("%s: off, the indexers' heads are %s.", KERNEL_NAME, heads)
        return False
    try:
        load_kernel(device)
    except Exception:
        logger.exception("%s is unavailable; DeepGEMM scores 32 heads.", KERNEL_NAME)
        return False
    deep_gemm.set_padded_mqa_logits(
        (PADDED_HEADS, HEAD_DIM),
        _verified_mqa_logits if mode == "verify" else _padded_mqa_logits,
    )
    return True
