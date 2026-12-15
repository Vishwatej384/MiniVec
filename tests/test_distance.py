import numpy as np
import pytest

from minivec.core.distance import distances, prepare


@pytest.mark.parametrize(
    "metric,want", [("cosine", [0, 1]), ("l2", [1, 5]), ("dot", [-2, 0])]
)
def test_batch(metric, want):
    x = prepare([[1, 0], [0, 1]], metric)
    q = prepare([[2, 0]], metric)
    np.testing.assert_allclose(distances(x, q, metric), [want])
    np.testing.assert_allclose(distances(x, q[0], metric), want)
