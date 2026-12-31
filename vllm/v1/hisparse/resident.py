# SPDX-License-Identifier: Apache-2.0
"""GPU-resident decode fast path for HiSparse (lab patches p3_mtp_hisparse and
p9_nvrtc_hisparse_resident).

HiSparse decodes resolve every query's top-k through the residency kernel
(device, hot or host rows), stage the swaps and wait on the copy stream. When
the scheduler reports that every scheduled request reads only device pages
(`HiSparseConnectorMetadata.all_context_pages_on_device`, set on each cache
handle by `HiSparseConnectorWorker.start_step` before the forward), a decode
can address the device pages directly, as upstream's mixed prefill batches
already do.

A CUDA graph bakes that choice in, so it is never made inside a shared graph:
`BatchExecutionDescriptor.hisparse_resident` keys a second graph per decode
shape, and a replay takes it only for a step the scheduler reported resident.

This module holds what both sides need and imports nothing heavy: it is read by
`vllm.v1.worker.gpu.cudagraph_utils` and by the sparse MQA layers.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

_FALSE = frozenset({"", "0", "false", "no", "off"})


def env_flag(name: str, default: str = "1") -> bool:
    """Lab toggle: on unless set to 0/false/no/off (or empty)."""
    return os.environ.get(name, default).strip().lower() not in _FALSE


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except ValueError:
        return default


# Resident decode fast path and its CUDA graph twins.
RESIDENT_FASTPATH = env_flag("VLLM_M5_HISPARSE_RESIDENT_FASTPATH")
# Drop the hot-buffer bookkeeping when a group goes back to resolving after
# resident steps. The residency kernel is the only writer of that state
# besides the invalidation hooks, which run on either path, so skipping it
# leaves a valid (merely older) LRU; the reset is a guard for the part of that
# contract that lives in the CUDA kernel. Hits become misses, as after capture.
RESET_HOT_ON_TRANSITION = env_flag("VLLM_M5_HISPARSE_RESIDENT_RESET_HOT")
# Largest batch, in requests, that takes the fast path (0: any), eager or as a
# graph. It bounds the twins, which would otherwise double the FULL decode graphs
# to capture. Use a size that both the target's and the drafter's grids hold (1,
# 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, ...): between two of them one takes
# its twin and the other resolves, and every step is a transition.
RESIDENT_MAX_REQS = env_int("VLLM_M5_HISPARSE_RESIDENT_MAX_REQS", 16)
# While this file exists no step counts as resident. Set only to compare the two
# paths within one process, whose graphs both stay captured. TP ranks may see it
# a step apart: the paths differ in rank-local kernels alone.
RESIDENT_OFF_FILE = os.environ.get("VLLM_M5_HISPARSE_RESIDENT_OFF_FILE", "")

# None at runtime. While a CUDA graph manager warms up or captures a
# descriptor it is that descriptor's `hisparse_resident`, so the forward takes
# the path the graph is keyed by whatever the handles last saw.
_capture_mode: bool | None = None
# CUDA graph manager captures finished in this process.
_captures_finished = 0

_stats = {"resident_replays": 0, "resolved_replays": 0, "hot_resets": 0}


@contextmanager
def resident_capture(resident: bool) -> Iterator[None]:
    """Pin the decode path for the warm-up and capture of one descriptor."""
    global _capture_mode
    previous = _capture_mode
    _capture_mode = bool(resident)
    try:
        yield
    finally:
        _capture_mode = previous


def capture_mode() -> bool | None:
    return _capture_mode


def note_capture_finished() -> None:
    global _captures_finished
    _captures_finished += 1


def serving_started() -> bool:
    """Whether a forward can be a serving step rather than startup work: no
    manager is warming up or capturing, and at least one capture has finished
    (the memory profile runs before any)."""
    return _capture_mode is None and _captures_finished > 0


def _stream_is_capturing() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # no CUDA runtime in this process
        return False


def _switched_off() -> bool:
    return bool(RESIDENT_OFF_FILE) and os.path.exists(RESIDENT_OFF_FILE)


def use_resident_decode(
    all_context_pages_on_device: bool,
    *,
    num_reqs: int | None = None,
    capturing: bool | None = None,
) -> bool:
    """Whether a pure decode forward may read its top-k from device pages.

    Under a manager's capture the descriptor decides. Any other capture (a
    graph this module does not key) keeps the residency-resolving path, which
    is correct for every batch. Eager and piecewise forwards run this Python
    each step, so they follow the step's flag, up to RESIDENT_MAX_REQS: past
    it the FULL graphs resolve, and an odd eager step would only add
    transitions between the paths.
    """
    if not RESIDENT_FASTPATH:
        return False
    if _capture_mode is not None:
        return _capture_mode
    if capturing is None:
        capturing = _stream_is_capturing()
    if capturing or not all_context_pages_on_device:
        return False
    if RESIDENT_MAX_REQS > 0 and num_reqs is not None and num_reqs > RESIDENT_MAX_REQS:
        return False
    return not _switched_off()


def resident_twin_eligible(
    *,
    is_full_graph: bool,
    hisparse_resident: bool,
    num_ubatches: int,
    uniform_token_count: int | None,
    max_query_len: int | None,
    num_reqs: int | None,
    max_reqs: int | None = None,
) -> bool:
    """Whether a captured descriptor gets a resident twin.

    Only FULL decode graphs (uniform or varlen) change kernels with residency.
    Token-keyed mixed graphs keep upstream's behavior, and microbatched graphs
    prepare their HiSparse state per microbatch.
    """
    if max_reqs is None:
        max_reqs = RESIDENT_MAX_REQS
    if not is_full_graph or hisparse_resident or num_ubatches != 1:
        return False
    if uniform_token_count is None and max_query_len is None:
        return False
    return not (max_reqs > 0 and num_reqs is not None and num_reqs > max_reqs)


def choose_replay(
    *, eligible: bool, twin_captured: bool, all_on_device: bool
) -> bool:
    """True to replay the resident twin instead of the resolving graph.

    The resolving graph serves every batch, so it is the fallback whenever the
    twin is missing; the twin serves only steps reported resident.
    """
    return bool(RESIDENT_FASTPATH and eligible and twin_captured and all_on_device)


def hisparse_handles(static_forward_context: Mapping[str, Any]) -> list[Any]:
    """The HiSparse cache handles of the layers in a static forward context."""
    handles: list[Any] = []
    seen: set[int] = set()
    for layer in static_forward_context.values():
        handle = getattr(layer, "hisparse_cache", None)
        if handle is not None and id(handle) not in seen:
            seen.add(id(handle))
            handles.append(handle)
    return handles


def step_all_on_device(handles: Sequence[Any]) -> bool:
    """Whether the last `start_step` reported every scheduled page on device.

    `HiSparseConnectorWorker.start_step` writes the step's flag to every
    handle before the forward, so the handles agree; the first and the last
    are read, and a disagreement or an unbound cache counts as not resident.
    False without handles, and while RESIDENT_OFF_FILE exists.
    """
    if not handles or _switched_off():
        return False
    for handle in (handles[0], handles[-1]):
        if getattr(handle, "view", None) is None:
            return False
        if not getattr(handle, "all_context_pages_on_device", False):
            return False
    return True


# Hot-buffer validity across resident steps. `_skip_epoch` advances whenever a
# forward or replay skips the residency kernel; a group's leader runtime
# records the epoch its hot state was last known current at
# (`_m5_hot_epoch`), and `_swept_epoch` the epoch at which a whole process's
# groups were last brought current, so the common case is one comparison.
_skip_epoch = 0
_swept_epoch = 0


def _leader(handle: Any) -> Any | None:
    runtime = getattr(handle, "runtime", None)
    group = getattr(runtime, "index_group", None)
    return getattr(group, "leader", None)


def mark_resolve_skipped() -> None:
    """Record that a decode ran without the residency kernel."""
    global _skip_epoch
    _skip_epoch += 1


def _reset_leader_if_stale(leader: Any) -> bool:
    if getattr(leader, "_m5_hot_epoch", 0) == _skip_epoch:
        return False
    leader._m5_hot_epoch = _skip_epoch
    # Unbound runtimes have no hot state to reset.
    if getattr(leader, "request_state_indices", None) is None:
        return False
    leader.reset_hot_state()
    _stats["hot_resets"] += 1
    return True


def reset_stale_hot_state(handle: Any) -> bool:
    """Before one group resolves again, drop the hot state it carried across
    resident steps (see RESET_HOT_ON_TRANSITION). True if it was reset.

    Must not run while a CUDA graph is being captured.
    """
    if not RESET_HOT_ON_TRANSITION:
        return False
    leader = _leader(handle)
    return leader is not None and _reset_leader_if_stale(leader)


def reset_all_stale_hot_state(handles: Iterable[Any]) -> int:
    """`reset_stale_hot_state` for every group, before a resolving graph is
    replayed. Returns the number of groups reset."""
    global _swept_epoch
    if not RESET_HOT_ON_TRANSITION or _swept_epoch == _skip_epoch:
        return 0
    resets = 0
    seen: set[int] = set()
    for handle in handles:
        leader = _leader(handle)
        if leader is None or id(leader) in seen:
            continue
        seen.add(id(leader))
        resets += _reset_leader_if_stale(leader)
    _swept_epoch = _skip_epoch
    return resets


def count_replay(resident: bool) -> None:
    _stats["resident_replays" if resident else "resolved_replays"] += 1


def stats() -> dict[str, int]:
    """Aggregate counters of this process (no request data)."""
    return dict(_stats)
