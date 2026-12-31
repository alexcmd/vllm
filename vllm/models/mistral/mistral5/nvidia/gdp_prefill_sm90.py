# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated DeltaProduct prefill for SM90.

cuDNN's one-call prefill (`gated_delta_net_prefill_cudnn_in_pool`) runs on the SM100
family only: its Frost kernels use tcgen05. On SM90 a prefill takes FLA's chunked
kernels, and preparing their inputs costs more host time than launching them: gates,
Householder expansion, normalization and state copies are about 20 small PyTorch
operations per layer, on every layer of an eager step.

VLLM_M5_GDP_PREFILL_SM90 selects the path. Off by default.

`1`: the counterpart of the SM100 path. One launch of FlashInfer's Cake kernel, whose
SM90 programs apply a token's updates without expanding them into steps and read and
write the states in the pool. Two kernels prepare its inputs:

    _prepare_qkv_kernel   l2norm of q and k, token-major k and v
    _gate_steps_kernel    linear decay and sigmoid

Its results match FLA's within rounding, not bit for bit. Cake may also cut a long
sequence into pieces (from 5889 tokens in a step, with 10 heads on 132 SMs). A piece
starts from a zero state a warm-up before its cut, and the cut is taken only where the
decays of the warm-up, at most 128 chunks of 64 updates, multiply to 2^-14.43 or less.
Updates never grow the state, so what a piece misses is at most 4.5e-5 of the state's
norm at the start of its warm-up. Layers and pools that Cake does not serve take the
`fla` path.

`fla`: the same FLA kernels as without this module, with inputs prepared in three
kernels and one copy, and without the autograd function around them:

    _normalize_steps_kernel   l2norm and expansion of q and k
    _gate_steps_kernel        log decay, sigmoid and expansion of g and beta
    _load_states_kernel       gather of the initial states, zero for new sequences
    _store_states_kernel      scatter of the final states

The gates use libdevice's exp and log1p and IEEE division, as PyTorch's CUDA kernels
do.
"""

import functools
import os

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.chunk import (
    chunk_gated_delta_rule_fwd,
)
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.l2norm import USE_DEFAULT_FLA_NORM
from vllm.third_party.flash_linear_attention.ops.utils import (
    FLA_CHUNK_SIZE,
    tensor_cache,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d

try:
    from flashinfer.cake_gdp_backend import is_cake_gdp_prefill_supported
    from flashinfer.gdp_prefill import chunk_gated_delta_product
except ImportError:
    _HAS_CAKE_PREFILL = False
else:
    _HAS_CAKE_PREFILL = True

logger = init_logger(__name__)

# Triton JIT arguments and return values use Triton's JIT-time types.
# ruff: noqa: ANN001, ANN202

# As `l2norm_fwd_kernel2`: the same tile keeps the same order of the sums.
_NORM_BLOCK_TOKENS = 32
_GATE_BLOCK = 1024
_STATE_BLOCK = 1024

# The dimensions of Cake's prefill programs.
_CAKE_KEY_DIM = 128
_CAKE_VALUE_DIM = 64
# What Cake asks of a state pool, which it updates in place.
_CAKE_STATE_ALIGNMENT = 16
_CAKE_SLOT_STRIDE_MULTIPLE = 4


def _mode() -> str:
    return os.environ.get("VLLM_M5_GDP_PREFILL_SM90", "0")


@functools.cache
def enabled() -> bool:
    """Whether prefills take this module: opted in, on SM90, with FLA's default norm
    kernel, whose arithmetic the kernels here repeat."""
    return (
        _mode() in ("1", "fla")
        and current_platform.is_cuda()
        and current_platform.is_device_capability((9, 0))
        and not USE_DEFAULT_FLA_NORM
    )


@triton.jit(
    do_not_specialize=[
        "q_token_stride",
        "q_head_stride",
        "k_token_stride",
        "k_head_stride",
        "k_update_stride",
        "num_tokens",
    ],
    do_not_specialize_on_alignment=["q", "k", "q_steps", "k_steps"],
)
def _normalize_steps_kernel(
    q,
    k,
    q_steps,
    k_steps,
    q_token_stride,
    q_head_stride,
    k_token_stride,
    k_head_stride,
    k_update_stride,
    num_tokens,
    num_heads: tl.constexpr,
    num_updates: tl.constexpr,
    dim: tl.constexpr,
    block_dim: tl.constexpr,
    block_tokens: tl.constexpr,
):
    token = (tl.program_id(0) * block_tokens + tl.arange(0, block_tokens))[:, None]
    head = tl.program_id(1)
    col = tl.arange(0, block_dim)[None, :]
    mask = (token < num_tokens) & (col < dim)

    for update in tl.static_range(num_updates):
        out = ((token * num_updates + update) * num_heads + head) * dim + col

        p_k = k + token * k_token_stride + head * k_head_stride
        p_k = p_k + update * k_update_stride + col
        x = tl.load(p_k, mask=mask, other=0.0).to(tl.float32)
        norm = tl.rsqrt(tl.sum(x * x, axis=1)[:, None] + 1e-6)
        tl.store(k_steps + out, (x * norm).to(k_steps.dtype.element_ty), mask=mask)

        # Only the last update of a token reads the state.
        if update == num_updates - 1:
            p_q = q + token * q_token_stride + head * q_head_stride + col
            y = tl.load(p_q, mask=mask, other=0.0).to(tl.float32)
            norm = tl.rsqrt(tl.sum(y * y, axis=1)[:, None] + 1e-6)
            y = y * norm
        else:
            y = tl.zeros([block_tokens, block_dim], dtype=tl.float32)
        tl.store(q_steps + out, y.to(q_steps.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "decay_token_stride",
        "beta_token_stride",
        "beta_head_stride",
        "beta_update_stride",
        "numel",
        "lower_bound",
    ],
    do_not_specialize_on_alignment=[
        "decay",
        "beta_logits",
        "neg_exp_a",
        "dt_bias",
        "g_steps",
        "beta_steps",
    ],
)
def _gate_steps_kernel(
    decay,
    beta_logits,
    neg_exp_a,
    dt_bias,
    g_steps,
    beta_steps,
    decay_token_stride,
    beta_token_stride,
    beta_head_stride,
    beta_update_stride,
    numel,
    lower_bound,
    num_heads: tl.constexpr,
    num_updates: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
    LINEAR_DECAY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    token = offsets // num_heads
    head = offsets % num_heads

    # `compute_log_decay`, op for op.
    x = tl.load(decay + token * decay_token_stride + head, mask=mask, other=0.0)
    x = x.to(tl.float32) + tl.load(dt_bias + head, mask=mask, other=0.0).to(tl.float32)
    softplus = tl.extra.cuda.libdevice.log1p(tl.extra.cuda.libdevice.exp(x))
    softplus = tl.where(x > 20.0, x, softplus)
    g = tl.load(neg_exp_a + head, mask=mask, other=0.0).to(tl.float32) * softplus
    if HAS_LOWER_BOUND:
        g = tl.maximum(g, lower_bound)
    if LINEAR_DECAY:
        # One decay per token. Cake adds 1e-10 to it before its log2, so an
        # underflow to 0 is safe.
        alpha = tl.extra.cuda.libdevice.exp(g)
        tl.store(g_steps + token * num_heads + head, alpha, mask=mask)

    for update in tl.static_range(num_updates):
        out = (token * num_updates + update) * num_heads + head
        # A token decays the state once, at its first update.
        if not LINEAR_DECAY:
            if update == 0:
                tl.store(g_steps + out, g, mask=mask)
            else:
                tl.store(g_steps + out, tl.zeros([BLOCK], dtype=tl.float32), mask=mask)
        p_beta = beta_logits + token * beta_token_stride + head * beta_head_stride
        logit = tl.load(p_beta + update * beta_update_stride, mask=mask, other=0.0)
        exp = tl.extra.cuda.libdevice.exp(-logit.to(tl.float32))
        tl.store(beta_steps + out, tl.div_rn(1.0, 1.0 + exp), mask=mask)


@triton.jit(
    do_not_specialize=[
        "q_token_stride",
        "q_head_stride",
        "k_token_stride",
        "k_head_stride",
        "k_update_stride",
        "v_token_stride",
        "v_head_stride",
        "v_update_stride",
        "num_tokens",
    ],
    do_not_specialize_on_alignment=["q", "k", "v", "q_out", "k_out", "v_out"],
)
def _prepare_qkv_kernel(
    q,
    k,
    v,
    q_out,
    k_out,
    v_out,
    q_token_stride,
    q_head_stride,
    k_token_stride,
    k_head_stride,
    k_update_stride,
    v_token_stride,
    v_head_stride,
    v_update_stride,
    num_tokens,
    num_heads: tl.constexpr,
    num_updates: tl.constexpr,
    key_dim: tl.constexpr,
    value_dim: tl.constexpr,
    block_tokens: tl.constexpr,
):
    token = (tl.program_id(0) * block_tokens + tl.arange(0, block_tokens))[:, None]
    head = tl.program_id(1)
    key_col = tl.arange(0, key_dim)[None, :]
    value_col = tl.arange(0, value_dim)[None, :]
    mask = token < num_tokens

    p_q = q + token * q_token_stride + head * q_head_stride + key_col
    x = tl.load(p_q, mask=mask, other=0.0).to(tl.float32)
    norm = tl.rsqrt(tl.sum(x * x, axis=1)[:, None] + 1e-6)
    p_q_out = q_out + (token * num_heads + head) * key_dim + key_col
    tl.store(p_q_out, (x * norm).to(q_out.dtype.element_ty), mask=mask)

    for update in tl.static_range(num_updates):
        row = (token * num_updates + update) * num_heads + head

        p_k = k + token * k_token_stride + head * k_head_stride
        p_k = p_k + update * k_update_stride + key_col
        x = tl.load(p_k, mask=mask, other=0.0).to(tl.float32)
        norm = tl.rsqrt(tl.sum(x * x, axis=1)[:, None] + 1e-6)
        p_k_out = k_out + row * key_dim + key_col
        tl.store(p_k_out, (x * norm).to(k_out.dtype.element_ty), mask=mask)

        p_v = v + token * v_token_stride + head * v_head_stride
        p_v = p_v + update * v_update_stride + value_col
        value = tl.load(p_v, mask=mask, other=0.0)
        tl.store(v_out + row * value_dim + value_col, value, mask=mask)


@triton.jit(
    do_not_specialize=["pool_stride", "slot_stride"],
    do_not_specialize_on_alignment=["pool", "slots", "has_state", "states"],
)
def _load_states_kernel(
    pool,
    slots,
    has_state,
    states,
    pool_stride,
    slot_stride,
    row_numel: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < row_numel
    slot = tl.load(slots + row * slot_stride).to(tl.int64)
    cached = tl.load(has_state + row).to(tl.int1)
    state = tl.load(pool + slot * pool_stride + offsets, mask=mask & cached, other=0.0)
    tl.store(states + row.to(tl.int64) * row_numel + offsets, state, mask=mask)


@triton.jit(
    do_not_specialize=["pool_stride", "slot_stride"],
    do_not_specialize_on_alignment=["states", "slots", "pool"],
)
def _store_states_kernel(
    states,
    slots,
    pool,
    pool_stride,
    slot_stride,
    row_numel: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < row_numel
    slot = tl.load(slots + row * slot_stride).to(tl.int64)
    p_state = states + row.to(tl.int64) * row_numel + offsets
    state = tl.load(p_state, mask=mask, other=0.0)
    p_pool = pool + slot * pool_stride + offsets
    tl.store(p_pool, state.to(pool.dtype.element_ty), mask=mask)


@tensor_cache
def _step_metadata(
    cu_seqlens: torch.Tensor, cu_seqlens_cpu: torch.Tensor | None, num_updates: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Offsets, chunk indices and chunk offsets of the sequences in Householder
    steps, shared by the layers of a batch.

    From the host's offsets when the batch has them: `prepare_chunk_indices` reads
    device offsets back, which stalls the host until the GPU reaches them.
    """
    cu_steps = cu_seqlens * num_updates
    if cu_seqlens_cpu is None:
        return (
            cu_steps,
            prepare_chunk_indices(cu_steps, FLA_CHUNK_SIZE),
            prepare_chunk_offsets(cu_steps, FLA_CHUNK_SIZE),
        )
    cu_steps_cpu = cu_seqlens_cpu * num_updates
    device = cu_seqlens.device
    # The dtypes are part of the FLA kernels' autotuning keys: keep those of the
    # device path, where cumsum widens the chunk offsets to int64.
    return (
        cu_steps,
        async_tensor_h2d(
            prepare_chunk_indices(cu_steps_cpu, FLA_CHUNK_SIZE),
            device=device,
            dtype=cu_seqlens.dtype,
        ),
        async_tensor_h2d(
            prepare_chunk_offsets(cu_steps_cpu, FLA_CHUNK_SIZE),
            device=device,
            dtype=torch.int64,
        ),
    )


def _prepare_gates(
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    neg_exp_a: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    linear_decay: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The decays and the [steps, heads] update strengths. With `linear_decay`,
    [tokens, heads] decays in (0, 1]; else [steps, heads] log decays."""
    num_tokens, num_heads, num_updates = beta_logits.shape
    num_steps = num_tokens * num_updates
    g = decay.new_empty(
        num_tokens if linear_decay else num_steps, num_heads, dtype=torch.float32
    )
    beta = decay.new_empty(num_steps, num_heads, dtype=torch.float32)
    numel = num_tokens * num_heads
    _gate_steps_kernel[(cdiv(numel, _GATE_BLOCK),)](
        decay,
        beta_logits,
        neg_exp_a,
        dt_bias,
        g,
        beta,
        decay.stride(0),
        beta_logits.stride(0),
        beta_logits.stride(1),
        beta_logits.stride(2),
        numel,
        0.0 if lower_bound is None else float(lower_bound),
        num_heads=num_heads,
        num_updates=num_updates,
        HAS_LOWER_BOUND=lower_bound is not None,
        LINEAR_DECAY=linear_decay,
        BLOCK=_GATE_BLOCK,
    )
    return g, beta


def prepare_steps(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    neg_exp_a: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The FLA kernels' [1, steps, heads, ...] inputs: normalized q and k, v, log
    decays and update strengths, one step per Householder update."""
    num_tokens, num_key_heads, num_updates, key_dim = k.shape
    num_heads = v.shape[1]
    num_steps = num_tokens * num_updates
    assert q.stride(-1) == k.stride(-1) == decay.stride(-1) == 1, (
        f"Expected contiguous rows, got {q.stride()=} {k.stride()=} {decay.stride()=}"
    )

    q_steps = q.new_empty(1, num_steps, num_key_heads, key_dim)
    k_steps = k.new_empty(1, num_steps, num_key_heads, key_dim)
    _normalize_steps_kernel[(cdiv(num_tokens, _NORM_BLOCK_TOKENS), num_key_heads)](
        q,
        k,
        q_steps,
        k_steps,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        num_tokens,
        num_heads=num_key_heads,
        num_updates=num_updates,
        dim=key_dim,
        block_dim=triton.next_power_of_2(key_dim),
        block_tokens=_NORM_BLOCK_TOKENS,
    )

    g_steps, beta_steps = _prepare_gates(
        decay, beta_logits, neg_exp_a, dt_bias, lower_bound, linear_decay=False
    )
    g_steps, beta_steps = g_steps[None], beta_steps[None]

    v_steps = v.new_empty(1, num_steps, num_heads, v.shape[-1])
    v_steps.view(num_tokens, num_updates, num_heads, -1).copy_(v.transpose(1, 2))
    return q_steps, k_steps, v_steps, g_steps, beta_steps


def _row_numel(pool: torch.Tensor) -> int:
    assert pool[0].is_contiguous(), f"Expected contiguous states, got {pool.stride()=}"
    return pool[0].numel()


def load_states(
    pool: torch.Tensor, slots: torch.Tensor, has_state: torch.Tensor
) -> torch.Tensor:
    """The states in rows `slots` of `pool`, zeros where `has_state` is false."""
    row_numel = _row_numel(pool)
    states = pool.new_empty(slots.shape[0], *pool.shape[1:])
    _load_states_kernel[(cdiv(row_numel, _STATE_BLOCK), slots.shape[0])](
        pool,
        slots,
        has_state.contiguous(),
        states,
        pool.stride(0),
        slots.stride(0),
        row_numel=row_numel,
        BLOCK=_STATE_BLOCK,
    )
    return states


def store_states(
    states: torch.Tensor, slots: torch.Tensor, pool: torch.Tensor
) -> None:
    """Write `states` to rows `slots` of `pool`, in its dtype."""
    row_numel = _row_numel(pool)
    _store_states_kernel[(cdiv(row_numel, _STATE_BLOCK), slots.shape[0])](
        states,
        slots,
        pool,
        pool.stride(0),
        slots.stride(0),
        row_numel=row_numel,
        BLOCK=_STATE_BLOCK,
    )


@functools.cache
def _cake_serves_layer(
    num_updates: int,
    key_dim: int,
    value_dim: int,
    key_heads: int,
    value_heads: int,
    dtype: torch.dtype,
    state_dtype: torch.dtype,
) -> bool:
    if _mode() != "1":
        return False
    served = (
        _HAS_CAKE_PREFILL
        and (key_dim, value_dim) == (_CAKE_KEY_DIM, _CAKE_VALUE_DIM)
        and key_heads == value_heads
        and dtype == torch.bfloat16
        and state_dtype == torch.float32
        and is_cake_gdp_prefill_supported(
            torch.device("cuda", torch.accelerator.current_device_index()), num_updates
        )
    )
    if served:
        logger.info("GDP prefills run FlashInfer's SM90 Cake kernel")
    else:
        logger.warning("Cake does not serve this layer: GDP prefills run FLA's kernels")
    return served


def _cake_serves_pool(pool: torch.Tensor) -> bool:
    """Whether Cake can address `pool` in place: dense rows, aligned slots. It raises
    on any other pool; the padding between slots is free."""
    slot_stride, *strides = pool.stride()
    _, num_heads, value_dim, key_dim = pool.shape
    fits = (
        strides == [value_dim * key_dim, key_dim, 1]
        and slot_stride % _CAKE_SLOT_STRIDE_MULTIPLE == 0
        and slot_stride >= num_heads * value_dim * key_dim
        and pool.data_ptr() % _CAKE_STATE_ALIGNMENT == 0
    )
    if not fits:
        logger.warning_once(
            "Cake cannot address the GDP state pool (strides %s): prefills run FLA's "
            "kernels",
            tuple(pool.stride()),
        )
    return fits


def _cake_serves(k: torch.Tensor, v: torch.Tensor, pool: torch.Tensor) -> bool:
    _, key_heads, num_updates, key_dim = k.shape
    return _cake_serves_layer(
        num_updates, key_dim, v.shape[-1], key_heads, v.shape[1], k.dtype, pool.dtype
    ) and _cake_serves_pool(pool)


@tensor_cache
def _cake_slot_masks(
    has_initial_state: torch.Tensor, cu_seqlens: torch.Tensor
) -> torch.Tensor:
    """[2, sequences] int32 masks for `_cake_slots`: 0 keeps a sequence's row, -1
    drops it from the reads (first row) or the writes (second row). Batch-level, so
    every layer of a step shares one result."""
    stores = cu_seqlens[1:] > cu_seqlens[:-1]
    return torch.stack((has_initial_state, stores)).int() - 1


def _cake_slots(
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The int32 pool rows that Cake reads and writes. Row -1 reads a zero state, for
    new sequences, and stores nothing, for the zero-length rows that pad a batch:
    these all name the null block's row. Each layer's cache group has its own
    `state_indices`, so this runs per layer, in one launch for int32 indices."""
    masks = _cake_slot_masks(has_initial_state, cu_seqlens)
    # OR with -1 gives -1, and with 0 the row itself.
    read, write = (masks | state_indices.int()).unbind()
    return read, write


def prefill_in_pool(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    neg_exp_a: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """`gated_delta_net_prefill_sm90` in Cake's kernel, which updates the states in
    the pool. Arguments as there."""
    num_tokens, num_heads, num_updates, key_dim = k.shape
    value_dim = v.shape[-1]
    num_steps = num_tokens * num_updates
    assert q.stride(-1) == k.stride(-1) == v.stride(-1) == decay.stride(-1) == 1, (
        f"Expected contiguous rows, got {q.stride()=} {k.stride()=} {v.stride()=} "
        f"{decay.stride()=}"
    )
    q_out = q.new_empty(num_tokens, num_heads, key_dim)
    k_out = k.new_empty(num_steps, num_heads, key_dim)
    v_out = v.new_empty(num_steps, num_heads, value_dim)
    _prepare_qkv_kernel[(cdiv(num_tokens, _NORM_BLOCK_TOKENS), num_heads)](
        q,
        k,
        v,
        q_out,
        k_out,
        v_out,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        num_tokens,
        num_heads=num_heads,
        num_updates=num_updates,
        key_dim=key_dim,
        value_dim=value_dim,
        block_tokens=_NORM_BLOCK_TOKENS,
    )
    alpha, beta = _prepare_gates(
        decay, beta_logits, neg_exp_a, dt_bias, lower_bound, linear_decay=True
    )
    read_slots, write_slots = _cake_slots(state_indices, has_initial_state, cu_seqlens)
    chunk_gated_delta_product(
        q_out,
        k_out,
        v_out,
        g=alpha,
        beta=beta,
        num_householder=num_updates,
        initial_state=ssm_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        output=out,
        output_state=ssm_state,
        backend="cake",
        state_indices=read_slots,
        # Without the host's offsets, Cake reads the device's back.
        cu_seqlens_cpu=cu_seqlens_cpu,
        output_state_indices=write_slots,
    )


@functools.cache
def _compile_cake() -> None:
    """Build and load both programs that `prefill_in_pool` can pick, whole sequences
    and cut ones. nvcc compiles them on a cold cache, which must not wait for the
    first request. FlashInfer's file lock lets one rank build for all."""
    from flashinfer.cake_gdp_backend import cake_jit

    arch = cake_jit.arch_for_capability((9, 0))
    for split in (False, True):
        name = cake_jit.selected_prefill_module(
            arch,
            body=cake_jit.ROUTE_BODY_V6,
            use_initial_state=True,
            use_state_indices=True,
            store_final_state=True,
            state_dtype="f32",
            use_output_state_indices=True,
            **{cake_jit.PREFILL_SPLIT_FLAG: split},
        )
        cake_jit.load(name, arch)


def gated_delta_net_prefill_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    neg_exp_a: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """`gated_delta_net_prefill` from the raw projections and the state pool.

    Args:
        q: [tokens, key_heads, key_dim].
        k: [tokens, key_heads, num_householder, key_dim].
        v: [tokens, value_heads, num_householder, value_dim].
        decay: [tokens, value_heads] decay logits.
        beta_logits: [tokens, value_heads, num_householder] update logits.
        neg_exp_a: [value_heads] `-exp(A_log)`.
        dt_bias: [value_heads] decay bias.
        lower_bound: optional minimum log decay.
        ssm_state: [pool_rows, value_heads, value_dim, key_dim] state pool, updated
            in place.
        state_indices: [sequences] pool rows.
        has_initial_state: [sequences] whether a sequence starts from its row.
        cu_seqlens: [sequences + 1] token offsets.
        cu_seqlens_cpu: the same offsets on the host, if known.
        out: [tokens, value_heads, value_dim], written in place.

    """
    if _cake_serves(k, v, ssm_state):
        prefill_in_pool(
            q,
            k,
            v,
            decay,
            beta_logits,
            neg_exp_a,
            dt_bias,
            lower_bound,
            ssm_state,
            state_indices,
            has_initial_state,
            cu_seqlens,
            cu_seqlens_cpu,
            out,
        )
        return
    num_updates = k.shape[2]
    q, k, v, g, beta = prepare_steps(
        q, k, v, decay, beta_logits, neg_exp_a, dt_bias, lower_bound
    )
    cu_steps, chunk_indices, chunk_offsets = _step_metadata(
        cu_seqlens, cu_seqlens_cpu, num_updates
    )
    _, steps_out, _, final_state, *_ = chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=k.shape[-1] ** -0.5,
        initial_state=load_states(ssm_state, state_indices, has_initial_state),
        output_final_state=True,
        cu_seqlens=cu_steps,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    # A token's output is that of its last update.
    out.copy_(steps_out[0, num_updates - 1 :: num_updates])
    store_states(final_state, state_indices, ssm_state)


_WARMED_UP: set[tuple[object, ...]] = set()


def warm_up(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    neg_exp_a: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    state_dtype: torch.dtype,
) -> None:
    """Compile the kernels of a layer's path for its shapes, on one token and a
    scratch state, so that the first prefill does not. On the `fla` path, FLA's
    kernels keep compiling on first use, as before."""
    key = (*k.shape[1:], *v.shape[1:], q.dtype, state_dtype, lower_bound is None)
    if key in _WARMED_UP or not q.shape[0]:
        return
    pool = q.new_zeros(1, v.shape[1], v.shape[-1], k.shape[-1], dtype=state_dtype)
    slots = torch.zeros(1, dtype=torch.int32, device=q.device)
    if _cake_serves(k, v, pool):
        _compile_cake()
        starts = torch.tensor([0, 1], dtype=torch.int32)
        prefill_in_pool(
            q[:1],
            k[:1],
            v[:1],
            decay[:1],
            beta_logits[:1],
            neg_exp_a,
            dt_bias,
            lower_bound,
            pool,
            slots,
            slots.bool(),
            starts.to(q.device),
            starts,
            q.new_empty(1, v.shape[1], v.shape[-1]),
        )
        _WARMED_UP.add(key)
        return
    prepare_steps(
        q[:1], k[:1], v[:1], decay[:1], beta_logits[:1], neg_exp_a, dt_bias, lower_bound
    )
    states = load_states(pool, slots, slots.bool())
    store_states(states.float(), slots, pool)
    _WARMED_UP.add(key)
