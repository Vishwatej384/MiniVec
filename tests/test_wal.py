import pytest

from minivec.engine import Engine
from minivec.errors import Corruption


def test_old_log_and_damage(tmp_path):
    e = Engine(tmp_path)
    e.create("x", 1)
    e.call("x", "put", [{"id": "a", "vector": [1]}])
    p = tmp_path / "x" / "wal"
    raw = p.read_bytes()
    e.call("x", "compact")
    p.write_bytes(raw)
    assert Engine(tmp_path).call("x", "stats")["sequence"] == 1
    p.write_bytes(b"broken\n")
    with pytest.raises(Corruption):
        Engine(tmp_path)
