"""Incremental hierarchical graph with bounded nearest-neighbor pruning."""

from __future__ import annotations

import heapq

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base_index import Index
from .distance import distances, prepare
from .topk import topk


class HNSW(Index):
    def __init__(
        self,
        x: ArrayLike,
        metric: str = "l2",
        M: int = 12,
        ef_construction: int = 48,
        ef_search: int = 48,
        seed: int = 42,
    ) -> None:
        super().__init__(x, metric)
        if min(ef_construction, ef_search, len(self.x)) < 1:
            raise ValueError("HNSW needs positive widths and nonempty data")
        if M < 2:
            raise ValueError("M must be at least 2")
        self.M = M
        self.ef = ef_search
        self.layers: list[dict[int, list[int]]] = []
        self.entry = 0
        self.rng = np.random.default_rng(seed)
        self.build_effort = max(M, ef_construction)
        for i in range(len(self.x)):
            self._link(i)

    def _walk(self, q, start, layer, ef):
        graph = self.layers[layer]
        seen = {start}
        first = float(distances(self.x[start : start + 1], q, self.metric)[0])
        todo = [(first, start)]
        found = [(-first, start)]
        while todo:
            cost, i = heapq.heappop(todo)
            if cost > -found[0][0] and len(found) >= ef:
                break
            ids = [j for j in graph[i] if j not in seen]
            if not ids:
                continue
            seen.update(ids)
            for j, v in zip(ids, distances(self.x[ids], q, self.metric).tolist()):
                if len(found) < ef or v < -found[0][0]:
                    heapq.heappush(todo, (v, j))
                    heapq.heappush(found, (-v, j))
                    if len(found) > ef:
                        heapq.heappop(found)
        return [i for _, i in sorted(found, reverse=True)]

    def _link(self, i):
        level = int(self.rng.exponential() / np.log(self.M))
        start = self.entry
        q = self.x[i]
        for layer_id in reversed(range(len(self.layers))):
            graph = self.layers[layer_id]
            if layer_id > level:
                start = self._walk(q, start, layer_id, 1)[0]
                continue
            neighbors = self._walk(q, start, layer_id, self.build_effort)[: self.M]
            graph[i] = neighbors
            start = neighbors[0]
            for j in neighbors:
                edges = graph[j]
                edges.append(i)
                limit = self.M if layer_id else 2 * self.M
                if len(edges) > limit:
                    d = distances(self.x[edges], self.x[j], self.metric)
                    graph[j] = [edges[t] for t in topk(d, limit)]
        if level >= len(self.layers):
            self.entry = i
            while len(self.layers) <= level:
                self.layers.append({i: []})

    def insert(self, x: ArrayLike) -> None:
        """Append a prepared row and update graph links."""
        self.x = np.vstack((self.x, prepare(x, self.metric)))
        self._link(len(self.x) - 1)

    def search(
        self, q: ArrayLike, k: int, effort: int | None = None
    ) -> tuple[NDArray, NDArray]:
        """Return nearest rows in ascending distance order."""
        q = self._query(q)
        start = self.entry
        for layer_id in range(len(self.layers) - 1, 0, -1):
            start = self._walk(q, start, layer_id, 1)[0]
        return self.rank(
            q, k, np.array(self._walk(q, start, 0, max(k, effort or self.ef)))
        )
