# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    mamba_layer,
)
from tests.v1.kv_connector.unit.test_mooncake_store_scheduler import (
    _make_bare_scheduler,
    _make_connector_block_state,
    _make_worker_output,
    _pinned_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.block_pins import (
    pin_pages,
    unpin_pages,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    BoundaryPut,
    ReqMeta,
    RequestTracker,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.kv_cache_interface import AttentionSpec


def _attention_group(block_size=16):
    return make_kv_cache_group(
        ["attention"],
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
    )


def _mamba_group():
    return make_kv_cache_group(
        ["mamba"],
        mamba_layer(
            block_size=16,
            shapes=((1,),),
            dtypes=(torch.float32,),
            enable_prefix_caching=True,
        ),
    )


def _two_pool_scheduler(
    *,
    device_mamba=False,
    host_blocks=10,
    decoy_blocks=6,
    device_blocks=6,
    host_block_size=16,
):
    scheduler = _make_bare_scheduler(hash_block_size=4, enable_partial_hash_hits=True)
    host = BlockPool(num_gpu_blocks=host_blocks, enable_caching=True, hash_block_size=4)
    decoy = BlockPool(
        num_gpu_blocks=decoy_blocks, enable_caching=True, hash_block_size=4
    )
    device = BlockPool(
        num_gpu_blocks=device_blocks, enable_caching=True, hash_block_size=4
    )
    scheduler._gpu_block_pool = device
    scheduler._store_coord = MooncakeStoreCoordinator(
        [
            _attention_group(host_block_size),
            _mamba_group() if device_mamba else _attention_group(),
        ],
        16,
        4,
        enable_partial_hash_hits=True,
    )
    scheduler._store_group_ids = (0, 2)
    scheduler._store_group_id_by_kv_cache_group_id = {0: 0, 2: 1}
    scheduler._boundary_state_group_ids = (
        frozenset({1}) if device_mamba else frozenset()
    )
    managers = {
        0: SimpleNamespace(block_pool=host),
        1: SimpleNamespace(block_pool=decoy),
        2: SimpleNamespace(block_pool=device),
    }
    scheduler.bind_kv_cache_manager(
        SimpleNamespace(
            coordinator=SimpleNamespace(single_type_managers=managers),
            touch_block_ids=lambda ids: device.touch(
                [device.blocks[bid] for bid in ids]
            ),
            free_block_ids=lambda ids: device.free_blocks(
                device.blocks[bid] for bid in ids
            ),
        )
    )
    scheduler._num_workers = 2
    scheduler._next_store_job_id = 0
    scheduler._pinned_saves = {}
    scheduler.client = SimpleNamespace(discard=lambda *_: None)
    return scheduler, host, decoy, device


def _req_meta(token_len_chunk, block_ids, boundary_puts):
    return ReqMeta(
        req_id="req-0",
        token_len_chunk=token_len_chunk,
        block_ids=block_ids,
        block_hashes=[],
        can_save=True,
        boundary_puts=boundary_puts,
    )


def _finish_job(scheduler, store_job_id):
    scheduler.update_connector_output(_make_worker_output({store_job_id: 1}))
    assert scheduler.has_pending_push_work()
    scheduler.update_connector_output(_make_worker_output({store_job_id: 1}))
    assert not scheduler.has_pending_push_work()


def test_store_save_pins_each_physical_pool_once():
    scheduler, host, decoy, device = _two_pool_scheduler()
    host.touch([host.blocks[3], host.blocks[2]])
    device.touch([device.blocks[3], device.blocks[4]])
    req_meta = _req_meta(
        16,
        ([3, 2], [3, 4]),
        [BoundaryPut(1, 3, 16)],
    )

    scheduler._reference_save_blocks([req_meta])

    store_job_id = req_meta.store_job_id
    assert store_job_id is not None
    assert _pinned_ids(scheduler, store_job_id, host) == [3, 2]
    assert _pinned_ids(scheduler, store_job_id, device) == [3, 4]
    assert [host.blocks[i].ref_cnt for i in (3, 2)] == [2, 2]
    assert [device.blocks[i].ref_cnt for i in (3, 4)] == [2, 2]
    assert device.blocks[2].ref_cnt == 0
    assert all(block.ref_cnt == 0 for block in decoy.blocks)

    host.free_blocks([host.blocks[3], host.blocks[2]])
    device.free_blocks([device.blocks[3], device.blocks[4]])
    assert [host.blocks[i].ref_cnt for i in (3, 2)] == [1, 1]
    assert [device.blocks[i].ref_cnt for i in (3, 4)] == [1, 1]

    _finish_job(scheduler, store_job_id)

    assert [host.blocks[i].ref_cnt for i in (3, 2)] == [0, 0]
    assert [device.blocks[i].ref_cnt for i in (3, 4)] == [0, 0]
    assert store_job_id not in scheduler._pinned_saves


def test_offload_only_save_uses_host_pool_beyond_device_range():
    scheduler, host, _, device = _two_pool_scheduler()
    req_meta = _req_meta(
        0,
        ([], []),
        [BoundaryPut(0, 8, 16), BoundaryPut(1, 5, 16)],
    )

    scheduler._reference_save_blocks([req_meta])

    store_job_id = req_meta.store_job_id
    assert store_job_id is not None
    assert _pinned_ids(scheduler, store_job_id, host) == [8]
    assert _pinned_ids(scheduler, store_job_id, device) == [5]
    assert host.blocks[8].ref_cnt == 1
    assert device.blocks[5].ref_cnt == 1

    _finish_job(scheduler, store_job_id)

    assert host.blocks[8].ref_cnt == 0
    assert device.blocks[5].ref_cnt == 0


def test_pin_pages_accepts_last_host_block_and_releases_it():
    scheduler, host, _, _ = _two_pool_scheduler()
    refs = pin_pages(
        scheduler._kv_cache_manager,
        scheduler._store_group_ids,
        [(0, 9)],
    )
    assert host.blocks[9].ref_cnt == 1
    unpin_pages(refs)
    assert host.blocks[9].ref_cnt == 0


@pytest.mark.parametrize(
    "selected",
    [[(0, 10)], [(0, -1)], [(0, 0)], [(0, 8), (0, 10)]],
)
def test_pin_pages_rejects_invalid_selection_before_touching(selected):
    scheduler, host, decoy, device = _two_pool_scheduler()
    with pytest.raises(ValueError):
        pin_pages(
            scheduler._kv_cache_manager,
            scheduler._store_group_ids,
            selected,
        )
    assert all(
        block.ref_cnt == 0 for pool in (host, decoy, device) for block in pool.blocks
    )


@pytest.mark.parametrize("store_id", [-1, 2])
def test_pin_pages_rejects_invalid_store_id_before_touching(store_id):
    scheduler, host, decoy, device = _two_pool_scheduler()
    with pytest.raises(ValueError, match="Invalid store group"):
        pin_pages(
            scheduler._kv_cache_manager,
            scheduler._store_group_ids,
            [(store_id, 3)],
        )
    assert all(
        block.ref_cnt == 0 for pool in (host, decoy, device) for block in pool.blocks
    )


def test_finished_partial_tail_pins_colliding_host_and_device_blocks():
    scheduler, host, decoy, device = _two_pool_scheduler(
        device_mamba=True,
        host_blocks=16,
        decoy_blocks=10,
        device_blocks=10,
        host_block_size=4,
    )
    prompt_tokens = 45
    attention_ids = list(range(1, 13))
    block_ids = (attention_ids, [1], [9])
    request = SimpleNamespace(
        request_id="req-0",
        block_hashes=[bytes([i]) for i in range(prompt_tokens // 4)],
        num_computed_tokens=prompt_tokens,
        num_prompt_tokens=prompt_tokens,
    )
    scheduler._request_trackers["req-0"] = RequestTracker(
        req_id="req-0",
        token_len=prompt_tokens,
        allocated_block_ids=block_ids,
        token_ids=list(range(prompt_tokens)),
        prefill_end_tokens=prompt_tokens,
    )
    host.touch([host.blocks[i] for i in attention_ids])
    device.touch([device.blocks[9]])

    delay_free = scheduler.register_finished_partial_tail(
        request,
        block_ids,
        [(2, 9, 44)],
    )

    assert delay_free is False
    expected_host = attention_ids[8:11]
    host.free_blocks([host.blocks[i] for i in attention_ids])
    device.free_blocks([device.blocks[9]])
    assert all(
        host.blocks[i].ref_cnt == (1 if i in expected_host else 0)
        for i in attention_ids
    )
    assert device.blocks[9].ref_cnt == 1
    assert device.blocks[2].ref_cnt == 0
    assert decoy.blocks[9].ref_cnt == 0

    out = SimpleNamespace(
        finished_req_ids={"req-0"},
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={},
        scheduled_spec_decode_tokens={},
        kv_connector_block_state=_make_connector_block_state(),
    )
    meta = scheduler.build_connector_meta(out)

    assert len(meta.requests) == 1
    req_meta = meta.requests[0]
    assert req_meta.token_len_chunk == 0
    assert req_meta.block_ids == (attention_ids, [9])
    assert req_meta.block_hashes == request.block_hashes
    assert req_meta.boundary_puts == [
        (0, attention_ids[idx], min((idx + 1) * 4, 44)) for idx in range(8, 11)
    ] + [(1, 9, 44)]
    store_job_id = req_meta.store_job_id
    assert store_job_id is not None
    assert set(_pinned_ids(scheduler, store_job_id, host)) == set(expected_host)
    assert _pinned_ids(scheduler, store_job_id, device) == [9]
    assert all(host.blocks[i].ref_cnt == 1 for i in expected_host)
    assert device.blocks[9].ref_cnt == 1
    assert scheduler._finished_partial_tail_metas == {}

    _finish_job(scheduler, store_job_id)

    assert all(host.blocks[i].ref_cnt == 0 for i in attention_ids)
    assert device.blocks[9].ref_cnt == 0
