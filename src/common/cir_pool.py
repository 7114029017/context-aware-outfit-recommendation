"""The candidate pools of the CIR evaluation, rebuilt from item IDs, for the steps that count or audit what
src/training/model/evaluate_cir.py evaluates (that script runs in a working copy of the model code and cannot import
this module, so its loop is the reference for the one here).

For each fine-grained category the evaluator keeps the first POOL_SIZE distinct items of the test split, then of the
training split, and evaluates a test question only when the category of its answer reaches POOL_SIZE. Its loop over
the training split stops (break) at the first category that the test split lacks.
"""
from __future__ import annotations

POOL_SIZE = 3000


def fill_pool(pool: list, items_by_outfit: dict) -> None:
    """Appends the new items of each outfit in turn until the pool holds POOL_SIZE, checked after each item and after
    each outfit (so a pool that is already full still gets the first item of the first outfit when it is new)."""
    seen = set(pool)
    for items in items_by_outfit.values():
        for item_id in items:
            if item_id not in seen:
                seen.add(item_id)
                pool.append(item_id)
            if len(pool) >= POOL_SIZE:
                return
        if len(pool) >= POOL_SIZE:
            return


def candidate_pools(test: dict, train: dict, *, stop_at_missing: bool) -> tuple[dict, object]:
    """The pool of each category (category -> outfit -> item IDs, for the test and the training split) as a list in
    the order the items were added, and the category where the loop over the training split stopped.

    stop_at_missing: the evaluator's loop, which stops at the first category the test split lacks; False skips such
    categories, and the second value is then None.
    """
    pools = {}
    for category, items_by_outfit in test.items():
        pools[category] = []
        fill_pool(pools[category], items_by_outfit)
    stopped = None
    for category, items_by_outfit in train.items():
        if category not in pools:
            if stop_at_missing:
                stopped = category
                break
            continue
        fill_pool(pools[category], items_by_outfit)
    return pools, stopped
