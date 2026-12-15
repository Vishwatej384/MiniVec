from __future__ import annotations

from abc import ABC, abstractmethod

from numpy.typing import ArrayLike, NDArray

from .distance import distances, prepare
from .topk import topk


class Index(ABC):
    def __init__(self, x: ArrayLike, metric: str = "l2") -> None:
        self.metric = metric
        self.x = prepare(x, metric).copy()
        if self.x.ndim != 2 or not self.x.shape[1]:
            raise ValueError("expected a matrix with positive dimension")

    def _query(self, q: ArrayLike) -> NDArray:
        vector = prepare(q, self.metric)
        if vector.shape != (self.x.shape[1],):
            raise ValueError("query dimension mismatch")
        return vector

    def rank(
        self, q: NDArray, k: int, ids: NDArray | None = None
    ) -> tuple[NDArray, NDArray]:
        """Rerank candidate rows by exact distance."""
        a = self.x if ids is None else self.x[ids]
        d = distances(a, q, self.metric)
        i = topk(d, k)
        return (i if ids is None else ids[i]), d[i]

    @abstractmethod
    def search(
        self, q: ArrayLike, k: int, effort: int | None = None
    ) -> tuple[NDArray, NDArray]: ...
