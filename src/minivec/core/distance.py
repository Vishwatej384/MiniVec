"""All scores are distances, so smaller always wins."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def prepare(x: ArrayLike, metric: str) -> NDArray:
    """Validate values and normalize cosine inputs."""
    a = np.asarray(x, dtype=np.float32)
    if metric not in ("cosine", "l2", "dot") or not np.isfinite(a).all():
        raise ValueError("invalid metric or nonfinite input")
    if metric == "cosine":
        n = np.linalg.norm(a, axis=-1, keepdims=True)
        if (n == 0).any():
            raise ValueError("zero cosine vector")
        return a / n
    return a


def distances(x: NDArray, q: NDArray, metric: str) -> NDArray:
    """One or many prepared queries against prepared rows."""
    if metric == "l2":
        if q.ndim == 1:
            d = x - q
            return np.einsum("ij,ij->i", d, d)
        return np.maximum(
            0, (x * x).sum(1)[None, :] + (q * q).sum(1)[:, None] - 2 * q @ x.T
        )
    return (1 if metric == "cosine" else 0) - q @ x.T
