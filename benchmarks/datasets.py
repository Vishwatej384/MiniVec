from pathlib import Path
from urllib.request import urlretrieve

import h5py
import numpy as np


def load(name, root, n, count):
    if name == "synthetic":
        x = np.random.default_rng(42).normal(size=(n + count, 64)).astype("f")
        return x[:n], x[n:], "l2"
    file = {"glove": "glove-100-angular", "sift": "sift-128-euclidean"}[name] + ".hdf5"
    path = Path(root) / file
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urlretrieve("https://ann-benchmarks.com/" + file, str(path) + ".part")
        Path(str(path) + ".part").replace(path)
    with h5py.File(path) as f:
        if n > len(f["train"]) or count > len(f["test"]):
            raise ValueError("requested sample exceeds available dataset")
        return (
            f["train"][:n].astype("f"),
            f["test"][:count].astype("f"),
            "cosine" if name == "glove" else "l2",
        )
