# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`gdp_prefill_sm90` against the FLA prefill it replaces: the `fla` path bit for bit,
the Cake path within rounding, and against the recurrence itself in float64."""

import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from vllm.models.mistral.mistral5.nvidia import gdp, gdp_prefill_sm90

HEADS, UPDATES, KEY_DIM, VALUE_DIM = 4, 3, 128, 64
POOL_ROWS, SLOT_STRIDE = 12, 4
DEVICE = "cuda"
# Relative L2 errors. Not calibrated yet: chosen above BF16's rounding (2^-9).
FLA_TOLERANCE, EXACT_TOLERANCE = 2e-2, 1e-2


@pytest.fixture
def use_path(monkeypatch: pytest.MonkeyPatch):
    """Select the module's path; its choices are cached per process."""
    caches = (gdp_prefill_sm90.enabled, gdp_prefill_sm90._cake_serves_layer)

    def select(path: str) -> None:
        monkeypatch.setenv("VLLM_M5_GDP_PREFILL_SM90", path)
        for cached in caches:
            cached.cache_clear()
        assert gdp_prefill_sm90.enabled(), "needs an SM90 device"

    yield select
    for cached in caches:
        cached.cache_clear()


def _batch(
    lengths: list[int], seed: int = 0, heads: int = HEADS, slow_decay: bool = False
) -> dict:
    gen = torch.Generator(DEVICE).manual_seed(seed)
    tokens = sum(lengths)

    def randn(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.randn(*shape, device=DEVICE, generator=gen).to(dtype)

    # Views of wider projections, as in the layer.
    q_dim, k_dim = heads * KEY_DIM, heads * UPDATES * KEY_DIM
    v_dim = heads * UPDATES * VALUE_DIM
    q, k, v, _ = randn(tokens, q_dim + k_dim + v_dim + 96).split(
        [q_dim, k_dim, v_dim, 96], dim=-1
    )
    decay, beta = (randn(tokens, heads * (1 + UPDATES)) * 8).split(
        [heads, heads * UPDATES], dim=-1
    )
    if slow_decay:
        decay = decay / 8 - 12
    slots = torch.randperm(POOL_ROWS - 1, device=DEVICE, generator=gen)
    table = torch.zeros(len(lengths), SLOT_STRIDE, dtype=torch.int32, device=DEVICE)
    table[:, 0] = slots[: len(lengths)].int() + 1
    a_log = randn(heads, dtype=torch.float32)
    starts_cpu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0).int()
    return dict(
        q=q.view(tokens, heads, KEY_DIM),
        k=k.view(tokens, heads, UPDATES, KEY_DIM),
        v=v.view(tokens, heads, UPDATES, VALUE_DIM),
        decay=decay,
        beta_logits=beta.unflatten(-1, (heads, UPDATES)),
        a_log=a_log,
        neg_exp_a=-a_log.exp(),
        dt_bias=randn(heads, dtype=torch.float32),
        ssm_state=randn(POOL_ROWS, heads, VALUE_DIM, KEY_DIM, dtype=torch.float32),
        state_indices=table[:, 0],
        has_initial_state=torch.arange(len(lengths), device=DEVICE) % 2 == 0,
        cu_seqlens=starts_cpu.to(DEVICE),
        cu_seqlens_cpu=starts_cpu,
    )


def _gates(b: dict, lower_bound: float | None) -> tuple[torch.Tensor, torch.Tensor]:
    g = gdp.compute_log_decay(b["a_log"], b["decay"], b["dt_bias"], lower_bound)
    return g, b["beta_logits"].float().sigmoid()


def _reference(b: dict, lower_bound: float | None) -> tuple[torch.Tensor, torch.Tensor]:
    """The branch of `_forward_non_spec` that the new path replaces."""
    pool, slots = b["ssm_state"].clone(), b["state_indices"]
    initial_state = pool[slots]
    initial_state[~b["has_initial_state"]] = 0
    g, beta = _gates(b, lower_bound)
    out, final_state = gdp.gated_delta_net_prefill(
        b["q"], b["k"], b["v"], g, beta, initial_state, b["cu_seqlens"]
    )
    pool[slots] = final_state.to(pool.dtype)
    return out, pool


@pytest.mark.parametrize("lower_bound", [None, -2.0])
def test_steps_match_pytorch(lower_bound: float | None) -> None:
    b = _batch([33, 64, 7])
    q, k, v, g, beta = gdp_prefill_sm90.prepare_steps(
        b["q"], b["k"], b["v"], b["decay"], b["beta_logits"],
        b["neg_exp_a"], b["dt_bias"], lower_bound,
    )  # fmt: skip
    ref_g, ref_beta = _gates(b, lower_bound)
    ref = gdp._expand_householder_updates(b["q"], b["k"], b["v"], ref_g, ref_beta)
    assert torch.equal(q, gdp_l2norm(ref[0]))
    assert torch.equal(k, gdp_l2norm(ref[1]))
    assert torch.equal(v, ref[2])
    assert torch.equal(g, ref[3])
    assert torch.equal(beta, ref[4])


def gdp_l2norm(x: torch.Tensor) -> torch.Tensor:
    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

    return l2norm_fwd(x.contiguous())


def test_softplus_covers_both_branches() -> None:
    decay = torch.linspace(-40, 40, 4096, device=DEVICE)[:, None].bfloat16()
    zeros = torch.zeros(1, device=DEVICE)
    k = decay.new_ones(4096, 1, 1, 8)
    g = gdp_prefill_sm90.prepare_steps(
        k[:, :, 0], k, k, decay, decay[:, None], zeros - 1, zeros, None
    )[3]
    assert torch.equal(g[0], -F.softplus(decay.float()))


@pytest.mark.parametrize("host_offsets", [True, False])
@pytest.mark.parametrize("lower_bound", [None, -2.0])
@pytest.mark.parametrize(
    "lengths",
    # One token, chunk edges (64 steps are 21.3 tokens), padding rows, long mixes.
    [[1], [21, 22, 64], [100, 0, 0], [2048], [2048, 2048], [7, 1500, 1, 333, 64]],
)
def test_prefill_matches_fla(
    lengths: list[int], lower_bound: float | None, host_offsets: bool, use_path
) -> None:
    use_path("fla")
    b = _batch(lengths, seed=len(lengths))
    ref_out, ref_pool = _reference(b, lower_bound)
    pool = b["ssm_state"].clone()
    out = torch.full_like(ref_out, float("nan"))
    gdp_prefill_sm90.gated_delta_net_prefill_sm90(
        b["q"], b["k"], b["v"], b["decay"], b["beta_logits"],
        b["neg_exp_a"], b["dt_bias"], lower_bound, pool, b["state_indices"],
        b["has_initial_state"], b["cu_seqlens"],
        b["cu_seqlens_cpu"] if host_offsets else None, out,
    )  # fmt: skip
    assert torch.equal(out, ref_out)
    # Also checks that no other row of the pool was written.
    assert torch.equal(pool, ref_pool)


def test_host_offsets_give_the_device_metadata() -> None:
    b = _batch([21, 22, 64, 0, 700])
    args = (b["cu_seqlens"], None, UPDATES)
    device = gdp_prefill_sm90._step_metadata(*args)
    host = gdp_prefill_sm90._step_metadata(args[0], b["cu_seqlens_cpu"], UPDATES)
    for a, c in zip(device, host, strict=True):
        assert a.dtype == c.dtype and torch.equal(a, c)


def _run(b: dict, lower_bound: float | None) -> tuple[torch.Tensor, torch.Tensor]:
    pool = b["ssm_state"].clone()
    out = b["v"].new_full((*b["v"].shape[:2], VALUE_DIM), float("nan"))
    gdp_prefill_sm90.gated_delta_net_prefill_sm90(
        b["q"], b["k"], b["v"], b["decay"], b["beta_logits"],
        b["neg_exp_a"], b["dt_bias"], lower_bound, pool, b["state_indices"],
        b["has_initial_state"], b["cu_seqlens"], b["cu_seqlens_cpu"], out,
    )  # fmt: skip
    return out, pool


def _recurrence(
    b: dict, lower_bound: float | None, row: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequence `row` token by token, in float64 from the kernels' BF16 inputs."""
    start, end = b["cu_seqlens_cpu"][row : row + 2].tolist()
    q = gdp_l2norm(b["q"][None, start:end])[0].double()
    k = gdp_l2norm(b["k"][start:end].transpose(1, 2)).double()
    v = b["v"][start:end].transpose(1, 2).double()
    g, beta = _gates(b, lower_bound)
    alpha = g[start:end].double().exp()
    beta = beta[start:end].transpose(1, 2).double()
    state = b["ssm_state"][b["state_indices"][row]].double()
    if not b["has_initial_state"][row]:
        state = torch.zeros_like(state)
    outs = []
    for t in range(end - start):
        state = state * alpha[t, :, None, None]
        for j in range(UPDATES):
            error = v[t, j] - (state @ k[t, j, :, :, None])[..., 0]
            state = state + (beta[t, j, :, None] * error)[..., None] * k[t, j, :, None]
        outs.append((state @ q[t, :, :, None])[..., 0] * KEY_DIM**-0.5)
    return torch.stack(outs), state


def _error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.double(), expected.double()
    return ((actual - expected).norm() / expected.norm()).item()


def _check_cake(b: dict, lower_bound: float | None, use_path) -> None:
    use_path("1")
    assert gdp_prefill_sm90._cake_serves(b["k"], b["v"], b["ssm_state"])
    out, pool = _run(b, lower_bound)
    use_path("fla")
    ref_out, ref_pool = _run(b, lower_bound)

    starts = b["cu_seqlens_cpu"].tolist()
    written = set()
    for row, (start, end) in enumerate(zip(starts, starts[1:])):
        if start == end:
            continue
        slot = int(b["state_indices"][row])
        written.add(slot)
        assert _error(out[start:end], ref_out[start:end]) < FLA_TOLERANCE
        assert _error(pool[slot], ref_pool[slot]) < FLA_TOLERANCE
        exact_out, exact_state = _recurrence(b, lower_bound, row)
        assert _error(out[start:end], exact_out) < EXACT_TOLERANCE
        assert _error(pool[slot], exact_state) < EXACT_TOLERANCE
    others = [slot for slot in range(POOL_ROWS) if slot not in written]
    assert torch.equal(pool[others], b["ssm_state"][others])


# Odd sequences are new: the recurrence starts them from zero, whatever their rows hold.
@pytest.mark.parametrize("lower_bound", [None, -2.0])
@pytest.mark.parametrize("slow_decay", [False, True])
@pytest.mark.parametrize(
    "lengths", [[1], [21, 22, 64], [2048], [7, 1500, 1, 333, 64], [1] * 8]
)
def test_cake_matches_recurrence(
    lengths: list[int], slow_decay: bool, lower_bound: float | None, use_path
) -> None:
    b = _batch(lengths, seed=len(lengths), slow_decay=slow_decay)
    _check_cake(b, lower_bound, use_path)


def test_cake_leaves_the_rows_of_padding(use_path) -> None:
    b = _batch([100, 0, 0])
    # As in vLLM's batches, padding rows name the null block's row.
    b["state_indices"][1:] = 0
    _check_cake(b, None, use_path)


# With slow decays the kernel finds no cut that its warm-up saturates.
@pytest.mark.parametrize("slow_decay", [False, True])
def test_cake_cuts_a_long_sequence(slow_decay: bool, use_path) -> None:
    from flashinfer.cake_gdp_backend import cake_jit

    heads, lengths = 10, [7000, 50]
    b = _batch(lengths, heads=heads, slow_decay=slow_decay)
    plan = cake_jit.prefill_v6_sm90_plan(
        b["cu_seqlens_cpu"].tolist(),
        num_heads=heads,
        num_householder=UPDATES,
        sm_count=torch.cuda.get_device_properties(DEVICE).multi_processor_count,
    )
    assert plan.split
    _check_cake(b, -20.0, use_path)


def test_cake_pool_layouts() -> None:
    rows, row = 3, HEADS * VALUE_DIM * KEY_DIM
    data = torch.zeros(rows * (row + 8) + 1, device=DEVICE)
    shape, inner = (rows, HEADS, VALUE_DIM, KEY_DIM), (VALUE_DIM * KEY_DIM, KEY_DIM, 1)
    fits = gdp_prefill_sm90._cake_serves_pool
    assert fits(data.as_strided(shape, (row, *inner)))
    assert fits(data.as_strided(shape, (row + 8, *inner)))
    assert not fits(data.as_strided(shape, (row + 2, *inner)))
    assert not fits(data.as_strided(shape, (row, *inner), 1))
