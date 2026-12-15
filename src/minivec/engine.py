"""Single-process coordinator. All API operations go through this lock."""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .concurrency import RWLock
from .config import ROOT
from .errors import Conflict, Missing
from .storage.checkpoint import sync_dir
from .storage.collection import Collection


class Engine:
    def __init__(self, root: Path = ROOT) -> None:
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)
        self.lock = RWLock()
        self.collections = {
            p.name: Collection(p)
            for p in self.root.iterdir()
            if not p.name.startswith(".") and (p / "snapshot").is_file()
        }

    def create(
        self, name: str, dim: int, metric: str = "cosine", index: str = "flat"
    ) -> dict:
        """Create a durable named collection."""
        if (
            not re.fullmatch("[a-zA-Z0-9_-]{1,64}", name)
            or type(dim) is not int
            or not 1 <= dim <= 65536
            or metric not in ("cosine", "dot", "l2")
            or index not in ("flat", "ivf", "hnsw")
        ):
            raise ValueError("invalid collection configuration")
        with self.lock.write():
            path = self.root / name
            if path.exists():
                raise Conflict(name)
            tmp = Path(tempfile.mkdtemp(dir=self.root, prefix=".new-"))
            Collection(tmp, {"dim": dim, "metric": metric, "index": index})
            tmp.rename(path)
            sync_dir(self.root)
            self.collections[name] = Collection(path)
            return {"name": name}

    def names(self) -> list[str]:
        """List collection names in sorted order."""
        with self.lock.read():
            return sorted(self.collections)

    def call(self, name: str, op: str, *args: Any, **kwargs: Any) -> Any:
        """Dispatch one operation under the appropriate lock."""
        if op not in ("stats", "search", "get", "drop", "put", "delete", "compact"):
            raise ValueError("unknown operation")
        with (
            self.lock.read() if op in ("stats", "search", "get") else self.lock.write()
        ):
            if name not in self.collections:
                raise Missing(name)
            c = self.collections[name]
            if op == "drop":
                tmp = Path(tempfile.mkdtemp(dir=self.root, prefix=".drop-"))
                c.root.rename(tmp / "removed")
                del self.collections[name]
                sync_dir(self.root)
                shutil.rmtree(tmp)
                return {"deleted": name}
            return getattr(c, op)(*args, **kwargs)
