# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backend import MultipleOf
from vllm.v1.hisparse.binding import _largest_exact_kernel_block_size
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole
from vllm.v1.worker.utils import select_common_block_size


@pytest.mark.parametrize(
    ("block_size", "backend_sizes", "expected"),
    [
        (64, [], 64),
        (64, [[64]], 64),
        (64, [[32]], 32),
        (64, [[16, 32]], 32),
        (64, [[MultipleOf(16)], [32]], 32),
        (8, [[MultipleOf(6)], [MultipleOf(10)]], None),
        (64, [[0]], None),
        (64, [[-64]], None),
        (32, [[MultipleOf(64), 128], [64]], 64),
        (64, [[32], [64]], None),
        (64, [[48]], None),
        (64, [[], [64]], None),
        (64, [[MultipleOf(16)], [MultipleOf(32)]], 64),
        (64, [[MultipleOf(128)]], None),
        (64, [[MultipleOf(64), MultipleOf(48)]], 64),
        (64, [[64, MultipleOf(48)], [64, MultipleOf(80)]], 64),
        (32, [[MultipleOf(64)], [128]], 128),
        (64, [[MultipleOf(48)]], None),
        (64, [[MultipleOf(48)], [64]], None),
        (64, [[32, 64, 128], [64, 128]], 128),
    ],
)
def test_largest_exact_kernel_block_size_validation(
    block_size, backend_sizes, expected
):
    backends = [
        SimpleNamespace(
            get_name=lambda index=index: f"backend-{index}",
            get_supported_kernel_block_sizes=lambda _, sizes=sizes: sizes,
        )
        for index, sizes in enumerate(backend_sizes)
    ]
    specs = [
        MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.uint8,
            cache_role=SparseCacheRole.INDEXER,
        )
        for _ in backends
    ]
    if expected is None:
        with pytest.raises(
            ValueError, match="No compatible declared kernel block size"
        ):
            _largest_exact_kernel_block_size(block_size, backends, specs)
    else:
        assert _largest_exact_kernel_block_size(block_size, backends, specs) == expected


@pytest.mark.parametrize("block_size", [0, -1])
def test_largest_exact_kernel_block_size_rejects_nonpositive(block_size):
    with pytest.raises(ValueError, match="must be positive"):
        _largest_exact_kernel_block_size(block_size, [], [])


@pytest.mark.parametrize("base", [0, -2])
def test_largest_exact_kernel_block_size_rejects_nonpositive_multiple_base(base):
    backend = SimpleNamespace(
        get_name=lambda: "multiple-base",
        get_supported_kernel_block_sizes=lambda _: [MultipleOf(base)],
    )
    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    with pytest.raises(ValueError, match="MultipleOf base must be positive"):
        _largest_exact_kernel_block_size(64, [backend], [spec])


@pytest.mark.parametrize("base", [0, -2])
def test_largest_exact_kernel_block_size_checks_every_multiple_base(base):
    backends = [
        SimpleNamespace(
            get_name=lambda: "valid",
            get_supported_kernel_block_sizes=lambda _: [MultipleOf(16)],
        ),
        SimpleNamespace(
            get_name=lambda: "invalid",
            get_supported_kernel_block_sizes=lambda _: [MultipleOf(base)],
        ),
    ]
    specs = [
        MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.uint8,
            cache_role=SparseCacheRole.INDEXER,
        )
        for _ in backends
    ]
    with pytest.raises(ValueError, match="MultipleOf base must be positive"):
        _largest_exact_kernel_block_size(64, backends, specs)


def test_selected_block_is_validated_for_the_indexer_subset():
    backends = [
        SimpleNamespace(
            get_name=lambda: "main",
            get_supported_kernel_block_sizes=lambda _: [64, MultipleOf(48)],
        ),
        SimpleNamespace(
            get_name=lambda: "indexer",
            get_supported_kernel_block_sizes=lambda _: [64, MultipleOf(80)],
        ),
    ]
    specs = [
        MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.uint8,
            cache_role=SparseCacheRole.SPARSE,
        ),
        MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.uint8,
            cache_role=SparseCacheRole.INDEXER,
        ),
    ]

    selected = select_common_block_size(64, backends, specs)

    assert selected == 64
    assert _largest_exact_kernel_block_size(selected, backends[1:], specs[1:]) == 64
