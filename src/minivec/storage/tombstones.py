from __future__ import annotations


def live(rows: dict, deleted: set[str]) -> dict:
    """Retain insertion order while purging soft-deleted records."""
    return {i: r for i, r in rows.items() if i not in deleted}
