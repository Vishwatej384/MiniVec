from __future__ import annotations


def matches(meta: dict, where: dict) -> bool:
    """Equality on all supplied top-level fields. Missing differs from null."""
    return all(k in meta and meta[k] == v for k, v in where.items())
