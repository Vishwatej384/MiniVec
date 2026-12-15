import pytest

from minivec.engine import Engine
from minivec.errors import Corruption
from minivec.storage import wal
from minivec.storage.format import HEADER, decode, encode


@pytest.mark.parametrize(
    "data", [b"MV", HEADER.pack(b"MV01", 8, 0), HEADER.pack(b"MV02", 0, 0)]
)
def test_broken_header(tmp_path, data):
    file = tmp_path / "snapshot"
    file.write_bytes(data)
    with pytest.raises(Corruption, match="header"):
        decode(file)


def test_short_row(tmp_path):
    file = tmp_path / "snapshot"
    file.write_bytes(encode({"dim": 2}, 1, {"a": {"metadata": {}, "vector": [1]}}))
    with pytest.raises(Corruption, match="length"):
        decode(file)


def test_sequence_gap(tmp_path):
    Engine(tmp_path).create("x", 1)
    wal.append(tmp_path / "x" / "wal", {"seq": 2, "put": [], "delete": []})
    with pytest.raises(Corruption, match="gap"):
        Engine(tmp_path)


def test_disk_error(tmp_path, monkeypatch):
    db = Engine(tmp_path)
    db.create("x", 1)

    def fail(*args):
        raise OSError("disk full")

    row = {"id": "a", "vector": [1]}
    with monkeypatch.context() as patch:
        patch.setattr(wal, "append", fail)
        with pytest.raises(OSError, match="disk full"):
            db.call("x", "put", [row])
    with pytest.raises(OSError, match="restart"):
        db.call("x", "put", [row])
    assert Engine(tmp_path).call("x", "stats")["count"] == 0


def test_staging(tmp_path):
    folder = tmp_path / ".new-orphan"
    folder.mkdir()
    (folder / "snapshot").write_bytes(b"unfinished")
    assert Engine(tmp_path).names() == []


@pytest.mark.parametrize("index", ["ivf", "hnsw"])
def test_stale_graph(tmp_path, index):
    db = Engine(tmp_path)
    db.create("x", 1, "l2", index)
    db.call("x", "put", [{"id": "a", "vector": [1]}])
    db.call("x", "search", [1])
    db.call("x", "compact")
    db.call("x", "put", [{"id": "b", "vector": [9]}])
    assert Engine(tmp_path).call("x", "search", [9], 1)[0]["id"] == "b"


def test_empty_checkpoint(tmp_path):
    db = Engine(tmp_path)
    db.create("x", 1)
    db.call("x", "put", [{"id": "a", "vector": [1]}])
    db.call("x", "delete", "a")
    db.call("x", "compact")
    fresh = Engine(tmp_path)
    assert fresh.call("x", "search", [1]) == []
    assert fresh.call("x", "stats")["sequence"] == 2


def test_unicode(tmp_path):
    db = Engine(tmp_path)
    db.create("x", 1)
    row = {"id": "a", "vector": [1], "metadata": {"title": "తెలుగు\n日本語"}}
    db.call("x", "put", [row])
    assert Engine(tmp_path).call("x", "get", "a") == row
    db.call("x", "compact")
    assert Engine(tmp_path).call("x", "get", "a") == row
