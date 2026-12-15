import numpy as np
import pytest

from minivec.core.flat import Flat
from minivec.core.hnsw import HNSW
from minivec.core.ivf import IVF


@pytest.mark.parametrize("rows", [[1, 2], [[], []], [[[1]]]])
def test_invalid_matrix(rows):
    with pytest.raises(ValueError):
        Flat(rows)


@pytest.mark.parametrize("cls", [Flat, IVF, HNSW])
def test_wrong_width(cls):
    with pytest.raises(ValueError, match="dimension"):
        cls([[1, 2]]).search([1], 1)


@pytest.mark.parametrize("options", [{"nlist": 0}, {"nprobe": -1}])
def test_invalid_lists(options):
    with pytest.raises(ValueError):
        IVF([[1, 2]], **options)


def test_invalid_graph():
    for options in ({"M": 1}, {"ef_search": 0}, {"ef_construction": 0}):
        with pytest.raises(ValueError):
            HNSW([[1, 2]], **options)


def test_insert_atomic():
    idx = HNSW([[1, 2]])
    with pytest.raises(ValueError):
        idx.insert([[3, 4], [4, 5]])
    assert len(idx.x) == 1


@pytest.mark.parametrize("metric", ["l2", "dot", "cosine"])
def test_all_lists(metric):
    x = np.random.default_rng(8).normal(size=(100, 6))
    q = x[5]
    exact = Flat(x, metric).search(q, 7)
    actual = IVF(x, metric, nlist=6).search(q, 7, 6)
    np.testing.assert_array_equal(exact[0], actual[0])
    np.testing.assert_allclose(exact[1], actual[1], atol=1e-6)


def test_seeded_layers():
    x = np.random.default_rng(7).normal(size=(64, 4))
    assert HNSW(x, seed=12).layers == HNSW(x, seed=12).layers


@pytest.mark.parametrize("cls", [Flat, IVF, HNSW])
def test_small_dataset(cls):
    ids, scores = cls([[1, 0], [2, 0]]).search([0, 0], 20)
    assert ids.tolist() == [0, 1]
    assert scores.tolist() == [1, 4]


@pytest.mark.parametrize("cls", [Flat, IVF, HNSW])
def test_ownership(cls):
    x = np.eye(3, dtype="f")
    idx = cls(x)
    x.fill(0)
    assert idx.search([0, 1, 0], 1)[0].tolist() == [1]


def test_identical():
    ids, scores = IVF(np.ones((20, 5)), nlist=4).search(np.ones(5), 8, 4)
    assert len(set(ids)) == 8
    assert not scores.any()
