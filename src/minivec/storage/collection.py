"""A collection owns durable records and a disposable, lazily built index."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from threading import Lock

import numpy as np

from ..config import CHECKPOINT_EVERY
from ..core.base_index import Index
from ..core.distance import prepare
from ..core.flat import Flat
from ..core.hnsw import HNSW
from ..core.ivf import IVF
from ..errors import Conflict, Corruption, Missing
from ..filtering.metadata import matches
from . import checkpoint, index_state, tombstones, wal
from .format import decode


class Collection:
    def __init__(self, root: Path, config: dict | None = None) -> None:
        self.root = root
        self.log = root / "wal"
        self.deleted: set[str] = set()
        self.cache_lock = Lock()
        self.cache: tuple[list[str], Index] | None = None
        self.failed = False
        if config is not None:
            checkpoint.save(root, config, 0, {})
        self.config, self.seq, self.rows = decode(root / "snapshot")
        self.saved = self.config.pop("geometry", {})
        self.log.touch(exist_ok=True)
        for event in wal.replay(self.log):
            if event["seq"] > self.seq:
                self._apply(event)

    def _apply(self, event):
        if event["seq"] != self.seq + 1:
            raise Corruption("sequence gap")
        self.seq += 1
        self.saved = {}
        self.cache = None
        self.deleted.update(event["delete"])
        for row in event["put"]:
            self.rows[row["id"]] = row
            self.deleted.discard(row["id"])

    def _commit(self, put, delete):
        if self.failed:
            raise OSError("restart after storage error")
        event = {"seq": self.seq + 1, "put": put, "delete": delete}
        try:
            wal.append(self.log, event)
            self._apply(event)
            if self.seq % CHECKPOINT_EVERY == 0:
                self.compact()
        except OSError:
            self.failed = True
            raise

    def _vector(self, v):
        x = np.asarray(v, dtype="f")
        if (
            x.shape != (self.config["dim"],)
            or not np.isfinite(x).all()
            or np.max(np.abs(x)) > 1e15
        ):
            raise ValueError("invalid vector dimension or magnitude")
        prepare(x, self.config["metric"])
        return x.tolist()

    def put(self, records: list[dict], update: bool = False) -> dict:
        """Validate and commit a whole batch."""
        batch = []
        seen = set()
        for r in records:
            i = r["id"]
            if not isinstance(i, str) or not i:
                raise ValueError("expected nonempty string ID")
            exists = i in self.rows and i not in self.deleted
            if not i or i in seen or (exists and not update):
                raise Conflict(i)
            if update and not exists:
                raise Missing(i)
            if not isinstance(r.get("metadata", {}), dict):
                raise TypeError("metadata must be an object")
            seen.add(i)
            batch.append(
                {
                    "id": i,
                    "vector": self._vector(r["vector"]),
                    "metadata": deepcopy(r.get("metadata", {})),
                }
            )
        if not batch:
            raise ValueError("empty batch")
        self._commit(batch, [])
        return {"written": len(batch)}

    def get(self, i: str) -> dict:
        """Return a detached copy of one record."""
        if i not in self.rows or i in self.deleted:
            raise Missing(i)
        return deepcopy(self.rows[i])

    def delete(self, i: str) -> dict:
        """Log a soft deletion."""
        self.get(i)
        self._commit([], [i])
        return {"deleted": i}

    def compact(self) -> dict:
        """Remove tombstones and checkpoint live rows."""
        self.rows = tombstones.live(self.rows, self.deleted)
        self.deleted.clear()
        geometry = index_state.dump(self.cache[1]) if self.cache else self.saved
        checkpoint.save(
            self.root, dict(**self.config, geometry=geometry), self.seq, self.rows
        )
        return self.stats()

    def stats(self) -> dict:
        """Report configuration and logical record counts."""
        return dict(
            **self.config,
            count=len(self.rows) - len(self.deleted),
            tombstones=len(self.deleted),
            sequence=self.seq,
        )

    def _index(self):
        with self.cache_lock:
            if self.cache is None:
                ids = list(tombstones.live(self.rows, self.deleted))
                cls = {"flat": Flat, "ivf": IVF, "hnsw": HNSW}[self.config["index"]]
                vectors = [self.rows[i]["vector"] for i in ids]
                metric = self.config["metric"]
                idx = (
                    index_state.restore(self.saved, vectors, metric)
                    if self.saved
                    else cls(vectors, metric)
                )
                self.cache = (ids, idx)
                self.saved = {}
            return self.cache

    def search(
        self,
        vector: list[float],
        k: int = 10,
        where: dict | None = None,
        strategy: str = "pre",
        effort: int | None = None,
    ) -> list[dict]:
        """Return nearest rows in ascending distance order."""
        if where is not None and not isinstance(where, dict):
            raise TypeError("filter must be an object")
        q = self._vector(vector)
        if type(k) is not int or k < 1 or strategy not in ("pre", "post"):
            raise ValueError("invalid search")
        if effort is not None and (type(effort) is not int or effort < 1):
            raise ValueError("effort must be positive")
        if len(self.rows) == len(self.deleted):
            return []
        ids, idx = self._index()

        def allowed(i):
            return matches(self.rows[i]["metadata"], where or {})

        if where and strategy == "pre":
            candidates = np.array(
                [j for j, i in enumerate(ids) if allowed(i)], dtype=int
            )
            hits, d = idx.rank(prepare(q, self.config["metric"]), k, candidates)
        else:
            hits, d = idx.search(q, k * 4 if where else k, effort)
        return [
            {
                "id": ids[j],
                "distance": float(v),
                "metadata": deepcopy(self.rows[ids[j]]["metadata"]),
            }
            for j, v in zip(hits, d)
            if allowed(ids[j])
        ][:k]
