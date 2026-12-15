from __future__ import annotations

from numpy.typing import ArrayLike, NDArray

from .base_index import Index
from .distance import prepare


class Flat(Index):
    def search(
        self, q: ArrayLike, k: int, effort: int | None = None
    ) -> tuple[NDArray, NDArray]:
        """Return nearest rows in ascending distance order."""
        return self.rank(prepare(q, self.metric), k)
