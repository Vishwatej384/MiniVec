import numpy as np

from minivec.core.kmeans import train


def test_centers():
    assert sorted(train(np.array([[0.0], [2.0], [98.0], [100.0]]), 2).ravel()) == [
        1,
        99,
    ]
    assert (train(np.ones((3, 2)), 3) == 1).all()
