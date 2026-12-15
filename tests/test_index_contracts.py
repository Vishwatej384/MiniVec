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
