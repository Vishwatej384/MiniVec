import numpy as np

from minivec.core.flat import Flat
from minivec.core.hnsw import HNSW


def test_recall_and_insert():
    rng = np.random.default_rng(80)
    x = rng.normal(size=(500, 10))
    f = Flat(x)
    idx = HNSW(x[:-1])
    idx.insert(x[-1])
    assert len(idx.layers) > 1
    assert idx.search(x[-1], 1)[0][0] == 499
    assert (
        sum(
            len(set(f.search(q, 10)[0]) & set(idx.search(q, 10)[0]))
            for q in rng.normal(size=(20, 10))
        )
        >= 180
    )
