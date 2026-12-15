from __future__ import annotations

from abc import ABC, abstractmethod

from numpy.typing import ArrayLike, NDArray

from .distance import distances, prepare
from .topk import topk


class Index(ABC):
    def __init__(self, x: ArrayLike, metric: str = "l2") -> None:
        self.metric = metric
        self.x = prepare(x, metric).copy()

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
