import pytest

from minivec.engine import Engine
from minivec.errors import Conflict, Missing


def test_atomic(tmp_path):
    e = Engine(tmp_path)
    e.create("x", 1)
    r = {"id": "a", "vector": [1]}
    with pytest.raises(Conflict):
        e.call("x", "put", [r, r])
    assert e.call("x", "search", [1]) == []
    e.call("x", "put", [r])
    e.call("x", "delete", "a")
    e = Engine(tmp_path)
    with pytest.raises(Missing):
        e.call("x", "get", "a")
    assert e.call("x", "compact")["tombstones"] == 0
    e.call("x", "put", [r])
    with pytest.raises(ValueError):
        e.create("../a", 1)
