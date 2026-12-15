import numpy as np

from minivec.core.flat import Flat
from minivec.core.ivf import IVF


def test_recall():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(600, 8))
    f = Flat(x)
    index = IVF(x, nlist=20)
    hits = []
    for q in rng.normal(size=(30, 8)):
        exact = f.search(q, 10)[0]
        assert list(exact) == list(index.search(q, 10, 20)[0])
        hits.append(len(set(exact) & set(index.search(q, 10)[0])))
    assert np.mean(hits) >= 9
