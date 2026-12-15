"""The order of tied values when scores are sorted, and how the pipeline makes it the same on every machine.

numpy's default sort (quicksort, which pandas' sort_values uses too) is not stable: values that compare equal may come
out in any order, and numpy 2 chooses the sort routine by the CPU's instruction set (AVX-512, AVX2 or generic code).
Judge scores take few distinct values, so every statistic that takes "the lowest k" or "the first n after sorting"
depends on the order of the ties, and with numpy's default sort on the CPU.

The pipeline therefore orders tied scores by outfit number (by_set_id), which gives the same result on every machine.
numpy_sort() reports the routine numpy uses here, for the run records.
"""
from __future__ import annotations

import platform


def numpy_sort() -> dict:
    """The numpy version, the machine and the sort routine numpy dispatches to on it."""
    import numpy as np
    features = {}
    for module in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):
        try:
            features = __import__(module, fromlist=["__cpu_features__"]).__cpu_features__
            break
        except (ImportError, AttributeError):
            continue
    if features.get("AVX512_SKX"):
        routine = "AVX-512"
    elif features.get("AVX2"):
        routine = "AVX2"
    else:
        routine = "generic"
    return {"numpy": np.__version__, "machine": platform.machine(), "sort": routine}


def by_set_id(scores, ids):
    """Positions ordered by score, ties by outfit number (ascending): the same order on every CPU."""
    import numpy as np
    return np.lexsort((np.array([int(i) for i in ids], dtype=np.int64), np.asarray(scores)))

