import pytest

from minivec.core.flat import Flat


@pytest.mark.parametrize("rows", [[1, 2], [[], []], [[[1]]]])
def test_invalid_matrix(rows):
    with pytest.raises(ValueError):
        Flat(rows)
