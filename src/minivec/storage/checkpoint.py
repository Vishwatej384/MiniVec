from __future__ import annotations

import os
from pathlib import Path

from .format import encode


def sync_dir(path: Path) -> None:
    """Persist directory entries on POSIX filesystems."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(root: Path, config: dict, seq: int, rows: dict) -> None:
    """Publish a new snapshot before resetting the log."""
    tmp = root / "snapshot.tmp"
    with tmp.open("wb") as f:
        f.write(encode(config, seq, rows))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(root / "snapshot")
    sync_dir(root)
    with (root / "wal").open("wb") as f:
        os.fsync(f.fileno())
    sync_dir(root)
