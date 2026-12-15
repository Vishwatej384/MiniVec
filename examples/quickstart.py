"""Run against a disposable directory."""

from pathlib import Path
from tempfile import TemporaryDirectory

from minivec.engine import Engine

with TemporaryDirectory() as folder:
    db = Engine(Path(folder))
    db.create("topics", 2, index="hnsw")
    db.call(
        "topics",
        "put",
        [{"id": "graphs", "vector": [1, 0]}, {"id": "storage", "vector": [0, 1]}],
    )
    print(db.call("topics", "search", [0.9, 0.1], k=1))
