"""Build a self-contained interactive explanation from actual MiniVec queries."""

import json
from pathlib import Path

import numpy as np

from minivec.core.flat import Flat
from minivec.core.hnsw import HNSW
from minivec.core.ivf import IVF


class Trace(dict):
    """Record adjacency lists opened during a graph query."""

    def __getitem__(self, i):
        steps.append([i, self.level])
        return super().__getitem__(i)


rng = np.random.default_rng(18)
x = np.clip(
    rng.normal(0, 40, (180, 2))
    + rng.uniform([85, 85], [635, 315], (9, 2)).repeat(20, axis=0),
    [14, 14],
    [706, 386],
).round(1)
flat = Flat(x)
ivf = IVF(x, nlist=9)
graph = HNSW(x, M=4)
steps: list[list[int]] = []
for level, layer in enumerate(graph.layers):
    trace = Trace(layer)
    trace.level = level
    graph.layers[level] = trace
queries = []
for q in [[313, 162], [154, 294], [521, 210], [415, 80], [277, 322], [625, 116]]:
    entries = []
    truth = flat.search(q, 5)[0].tolist()
    for model, effort in [(flat, 0), (ivf, 1), (ivf, 3), (graph, 5), (graph, 24)]:
        steps.clear()
        hits = model.search(q, 5, effort)[0].tolist()
        if model is graph:
            visited = sorted(
                {j for i, lvl in steps for j in [i, *graph.layers[lvl].get(i, [])]}
            )
        elif model is ivf:
            order = np.argsort(((model.centers - q) ** 2).sum(1))
            visited = np.concatenate([model.lists[i] for i in order[:effort]]).tolist()
        else:
            visited = list(range(len(x)))
        entries.append([hits, visited, steps.copy()])
    queries.append([q, truth, entries])
folder = Path(__file__).resolve().parents[1]
(folder / "docs/explorer.html").write_text(
    (folder / "examples/explorer.template.html")
    .read_text()
    .replace("/*DATA*/", json.dumps([x.tolist(), queries, ivf.centers.tolist()]))
)
