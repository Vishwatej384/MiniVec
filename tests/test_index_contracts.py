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
