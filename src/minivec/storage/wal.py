"""One checksummed JSON line per transaction, including batches."""

from __future__ import annotations

import json
import os
import zlib
from collections.abc import Iterator
from pathlib import Path

from ..errors import Corruption


def append(path: Path, event: dict) -> None:
    """Write and sync one complete transaction."""
    raw = json.dumps(event, allow_nan=False, separators=(",", ":")).encode()
    line = b"%08x " % zlib.crc32(raw) + raw + b"\n"
    with path.open("ab", buffering=0) as f:
        if f.write(line) != len(line):
            raise OSError("short WAL write")
        os.fsync(f.fileno())


def replay(path: Path) -> Iterator[dict]:
    """Yield valid events and repair a torn final line."""
    with path.open("r+b") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                return
            if not line.endswith(b"\n"):
                f.truncate(offset)
                return
            raw = line[9:-1]
            if line[:9] != b"%08x " % zlib.crc32(raw):
                raise Corruption("bad WAL checksum")
            yield json.loads(raw)
