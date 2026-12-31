# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep block IDs qualified by their physical pool until all TP saves finish."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

BlockPinRefs = list[tuple[Any, list[Any]]]


def pin_pages(
    kv: Any, group_ids: Sequence[int], selected: Iterable[tuple[int, int]]
) -> BlockPinRefs:
    managers = kv.coordinator.single_type_managers
    pages: dict[Any, dict[int, Any]] = defaultdict(dict)
    for store_id, number in selected:
        if not 0 <= store_id < len(group_ids):
            raise ValueError(
                f"Invalid store group {store_id} for projection {tuple(group_ids)}"
            )
        pool = managers[group_ids[store_id]].block_pool
        if number < 0 or number >= len(pool.blocks):
            raise ValueError("Invalid store block")
        block = pool.blocks[number]
        if block.is_null:
            raise ValueError("Cannot save a null block")
        pages[pool][number] = block
    refs = [(pool, list(blocks.values())) for pool, blocks in pages.items()]
    for pool, blocks in refs:
        pool.touch(blocks)
    return refs


def unpin_pages(refs: BlockPinRefs) -> None:
    for pool, blocks in refs:
        pool.free_blocks(reversed(blocks))
