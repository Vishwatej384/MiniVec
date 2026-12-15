import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from minivec.core.topk import topk


@given(st.lists(st.integers(-100, 100)), st.integers(1, 50))
def test_selection(values, k):
    d = np.array(values)
    assert list(d[topk(d, k)]) == sorted(values)[:k]
