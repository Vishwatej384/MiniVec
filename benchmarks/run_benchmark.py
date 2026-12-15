"""Single index per process for independent process high water marks."""

import argparse
import csv
import resource
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from minivec.core.flat import Flat
from minivec.core.hnsw import HNSW
from minivec.core.ivf import IVF

from .datasets import load


def run(a):
    if a.n < 10 or a.queries < 1:
        raise ValueError("Recall@10 needs at least ten rows and one query")
    x, q, m = load(a.dataset, a.data, a.n, a.queries)
    exact = Flat(x, m)
    truth = [set(exact.search(v, 10)[0]) for v in q]
    del exact
    cls = {"Flat": Flat, "IVF": IVF, "HNSW": HNSW}.get(a.index)
    if cls is None:
        from .baselines import native
    t = clock()
    idx = cls(x, m) if cls else native(a.index, x, m)
    build = clock() - t
    efforts = {"Flat": [0], "IVF": [1, 4, 16, 64], "FAISS": [0]}.get(
        a.index, [16, 48, 128]
    )
    root = Path(a.output)
    root.mkdir(exist_ok=True)
    with (root / f"{a.dataset}-{a.index}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "dataset",
                "index",
                "n",
                "queries",
                "effort",
                "recall10",
                "qps",
                "p50_ms",
                "p95_ms",
                "build_s",
                "peak_rss_MiB",
            ]
        )
        for e in efforts:
            for v in q[:5]:
                idx.search(v, 10, e)
            times = []
            hits = []
            for v, g in zip(q, truth):
                t = clock()
                ids = idx.search(v, 10, e)[0]
                times.append((clock() - t) * 1000)
                hits.append(len(g.intersection(ids)) / 10)
            row = [
                a.dataset,
                a.index,
                len(x),
                len(q),
                e,
                round(float(np.mean(hits)), 4),
                round(1000 / float(np.mean(times)), 2),
                *np.percentile(times, [50, 95]).round(4),
                round(build, 3),
                round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            ]
            print(row, flush=True)
            w.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["sift", "glove", "synthetic"])
    p.add_argument("index", choices=["Flat", "IVF", "HNSW", "FAISS", "hnswlib"])
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--queries", type=int, default=200)
    p.add_argument("--data", default=".data")
    p.add_argument(
        "--output",
        default="benchmarks/results",
        help="Directory for this run’s CSV files",
    )
    run(p.parse_args())
