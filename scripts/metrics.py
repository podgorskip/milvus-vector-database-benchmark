"""Metric helpers for the benchmark"""

import math
from typing import Iterable, Sequence


def recall_at_k(returned: Sequence[int], truth: Sequence[int], k: int) -> float:
    """|returned[:k] ∩ truth[:k]| / k for one query."""
    return len(set(list(returned)[:k]) & set(list(truth)[:k])) / k


def mean_recall(all_returned: Sequence[Sequence[int]], all_truth: Sequence[Sequence[int]], k: int) -> float:
    """Recall@k averaged over queries."""
    if len(all_returned) != len(all_truth) or not all_returned:
        raise ValueError("need equal, non-zero number of result lists")
    return sum(recall_at_k(r, t, k) for r, t in zip(all_returned, all_truth)) / len(all_returned)


def percentile(samples: Iterable[float], p: float) -> float:
    """Linear-interpolation percentile (same as numpy default), p in [0, 100]."""
    s = sorted(samples)
    if not s:
        raise ValueError("no samples")
    pos = (len(s) - 1) * p / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def percentiles(samples: Iterable[float], ps=(50, 95, 99)) -> dict:
    s = sorted(samples)
    return {p: percentile(s, p) for p in ps}


def _selftest():
    assert recall_at_k([1, 2, 3], [3, 2, 9], 3) == 2 / 3
    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4], 2) == 1.0
    assert recall_at_k([7, 8], [1, 2], 2) == 0.0
    assert abs(mean_recall([[1, 2], [3, 4]], [[1, 2], [3, 9]], 2) - 0.75) < 1e-12
    data = list(range(1, 101))
    assert percentile(data, 50) == 50.5
    assert percentile(data, 0) == 1 and percentile(data, 100) == 100
    assert abs(percentile(data, 99) - 99.01) < 1e-9
    assert percentile([5.0], 99) == 5.0
    try:
        import numpy as np
        rng = np.random.default_rng(0)
        x = rng.random(1234)
        for p in (50, 95, 99):
            assert abs(percentile(x.tolist(), p) - np.percentile(x, p)) < 1e-12
    except ImportError:
        pass
    print("metrics selftest OK")


if __name__ == "__main__":
    _selftest()
