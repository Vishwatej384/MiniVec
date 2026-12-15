from hypothesis import given
from hypothesis import strategies as st

from minivec.core.flat import Flat


@given(st.lists(st.tuples(st.integers(-30, 30), st.integers(-30, 30)), min_size=1))
def test_naive(rows):
    _ids, d = Flat(rows).search([2, 3], 4)
    assert list(d) == sorted((a - 2) ** 2 + (b - 3) ** 2 for a, b in rows)[:4]
