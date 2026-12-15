from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .distance import distances


def train(x: NDArray, n: int, seed: int = 42, iterations: int = 10) -> NDArray:
    """Seed by squared distance then alternate assignment and means."""
    rng = np.random.default_rng(seed)
    c = [x[rng.integers(len(x))]]
    best = np.full(len(x), np.inf)
    while len(c) < n:
        best = np.minimum(best, distances(x, c[-1], "l2"))
        c.append(x[rng.choice(len(x), p=best / best.sum() if best.sum() else None)])
    centers = np.array(c)
    for _ in range(iterations):
        labels = assign(x, centers)
        for j in range(n):
            rows = x[labels == j]
            if len(rows):
                centers[j] = rows.mean(0)
    return centers


def assign(x: NDArray, c: NDArray) -> NDArray:
    """Find nearest centroids in bounded batches."""
    return np.concatenate(
        [distances(c, x[i : i + 4096], "l2").argmin(1) for i in range(0, len(x), 4096)]
    )
