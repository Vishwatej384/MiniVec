from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base_index import Index
from .distance import distances
from .kmeans import assign, train
from .topk import topk


class IVF(Index):
    def __init__(
        self, x: ArrayLike, metric: str = "l2", nlist: int = 128, nprobe: int = 8
    ) -> None:
        super().__init__(x, metric)
        if min(nlist, nprobe, len(self.x)) < 1:
            raise ValueError("IVF needs positive list counts and nonempty data")
        self.nprobe = nprobe
        self.centers = train(self.x, min(nlist, len(self.x)))
        labels = assign(self.x, self.centers)
        self.lists = [np.flatnonzero(labels == j) for j in range(len(self.centers))]

    def search(
        self, q: ArrayLike, k: int, effort: int | None = None
    ) -> tuple[NDArray, NDArray]:
        """Return nearest rows in ascending distance order."""
        q = self._query(q)
        d = distances(self.centers, q, "dot" if self.metric == "dot" else "l2")
        ids = np.concatenate([self.lists[i] for i in topk(d, effort or self.nprobe)])
        return self.rank(q, k, ids)
