import pytest

from minivec.engine import Engine
from minivec.errors import Corruption


@pytest.mark.parametrize("index", ["flat", "ivf", "hnsw"])
def test_roundtrip(tmp_path, index):
    e = Engine(tmp_path)
    e.create("a", 2, index=index)
    for i in range(101):
        e.call("a", "put", [dict(id=str(i), vector=[i, 1])])
    e = Engine(tmp_path)
    assert e.call("a", "stats")["count"] == 101
    assert e.call("a", "search", [0, 1], 1)[0]["id"] == "0"
    with (tmp_path / "a" / "snapshot").open("ab") as f:
        f.write(b"!")
    with pytest.raises(Corruption):
        Engine(tmp_path)
