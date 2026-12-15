import pytest

from minivec.engine import Engine
from minivec.errors import Corruption


@pytest.mark.parametrize("index", ["flat", "ivf", "hnsw"])
def test_roundtrip(tmp_path, index):
    e = Engine(tmp_path)
    e.create("a", 2, index=index)
    for i in range(101):
        e.call("a", "put", [{"id": str(i), "vector": [i, 1]}])
    e = Engine(tmp_path)
    assert e.call("a", "stats")["count"] == 101
    assert e.call("a", "search", [0, 1], 1)[0]["id"] == "0"
    with (tmp_path / "a" / "snapshot").open("ab") as f:
        f.write(b"!")
    with pytest.raises(Corruption):
        Engine(tmp_path)


@pytest.mark.parametrize("index", ["ivf", "hnsw"])
def test_saved_geometry(tmp_path, index, monkeypatch):
    from minivec.core.hnsw import HNSW
    from minivec.core.ivf import IVF

    e = Engine(tmp_path)
    e.create("x", 2, index=index)
    e.call("x", "put", [{"id": str(i), "vector": [i, 1]} for i in range(20)])
    before = e.call("x", "search", [2, 1])
    e.call("x", "compact")

    def forbid(*args):
        raise AssertionError("unexpected rebuild")

    monkeypatch.setattr(IVF if index == "ivf" else HNSW, "__init__", forbid)
    assert Engine(tmp_path).call("x", "search", [2, 1]) == before
