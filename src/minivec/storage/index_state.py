"""Snapshot only derived geometry. Row order is shared with the vector block."""

import numpy as np

from ..core.base_index import Index
from ..core.hnsw import HNSW
from ..core.ivf import IVF


def dump(index: Index) -> dict:
    """Return JSON-safe graph or partition state for the built index."""
    if isinstance(index, HNSW):
        return {"layers": index.layers, "entry": index.entry}
    if isinstance(index, IVF):
        return {
            "centers": index.centers.tolist(),
            "lists": [a.tolist() for a in index.lists],
        }
    return {}


def restore(state: dict, x: list, metric: str) -> Index:
    """Restore the default collection index without training or graph construction."""
    if "layers" in state:
        graph = HNSW.__new__(HNSW)
        Index.__init__(graph, x, metric)
        graph.M = 12
        graph.ef = graph.build_effort = 48
        graph.rng = np.random.default_rng(42)
        graph.layers = [
            {int(k): v for k, v in level.items()} for level in state["layers"]
        ]
        graph.entry = state["entry"]
        return graph
    ivf = IVF.__new__(IVF)
    Index.__init__(ivf, x, metric)
    ivf.centers = np.asarray(state["centers"], dtype="f")
    ivf.lists = [np.asarray(a, dtype=int) for a in state["lists"]]
    ivf.nprobe = 8
    return ivf
