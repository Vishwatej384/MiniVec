"""Portable snapshot containing canonical records and index configuration."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np

from ..errors import Corruption

HEADER = struct.Struct("<4sQI")


def encode(config: dict, seq: int, rows: dict) -> bytes:
    """Pack configuration, identifiers and float32 vectors."""
    meta = json.dumps(
        [config, seq, [[i, r["metadata"]] for i, r in rows.items()]], allow_nan=False
    ).encode()
    body = np.asarray([r["vector"] for r in rows.values()], dtype="<f4").tobytes()
    return (
        HEADER.pack(b"MV01", len(meta), zlib.crc32(body, zlib.crc32(meta)))
        + meta
        + body
    )


def decode(path: Path) -> tuple[dict, int, dict]:
    """Verify and decode an MV01 snapshot."""
    with path.open("rb") as f:
        header = f.read(HEADER.size)
        if len(header) != HEADER.size:
            raise Corruption("short header")
        magic, n, crc = HEADER.unpack(header)
        if magic != b"MV01" or n > path.stat().st_size - HEADER.size:
            raise Corruption("bad header")
        meta = f.read(n)
        check = zlib.crc32(meta)
        while block := f.read(1048576):
            check = zlib.crc32(block, check)
        if check != crc:
            raise Corruption("bad snapshot checksum")
    config, seq, items = json.loads(meta)
    if path.stat().st_size != HEADER.size + n + 4 * len(items) * config["dim"]:
        raise Corruption("wrong vector block length")
    rows = {}
    if items:
        x = np.memmap(
            path,
            dtype="<f4",
            mode="r",
            offset=HEADER.size + n,
            shape=(len(items), config["dim"]),
        )
        for (i, m), v in zip(items, x):
            rows[i] = {"id": i, "metadata": m, "vector": v.tolist()}
    return config, seq, rows
