"""Keep block IDs qualified by their physical pool until all TP saves finish."""
from collections import defaultdict


def pin_pages(kv, group_ids, selected):
    managers = kv.coordinator.single_type_managers
    pages = defaultdict(dict)
    for store_id, number in selected:
        pool = managers[group_ids[store_id]].block_pool
        if number < 0 or number >= len(pool.blocks):
            raise ValueError('Invalid store block')
        block = pool.blocks[number]
        if block.is_null:
            raise ValueError('Cannot save a null block')
        pages[pool][number] = block
    refs = [(pool, list(blocks.values())) for pool, blocks in pages.items()]
    for pool, blocks in refs:
        pool.touch(blocks)
    return refs


def unpin_pages(refs):
    for pool, blocks in refs:
        pool.free_blocks(reversed(blocks))
