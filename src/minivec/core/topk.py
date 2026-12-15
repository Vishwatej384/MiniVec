from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def topk(d: NDArray, k: int) -> NDArray:
    """Partition before sorting only the winners."""
    if k < 1:
        raise ValueError("positive k required")
    ids = np.argpartition(d, k - 1)[:k] if k < len(d) else np.arange(len(d))
    return ids[np.argsort(d[ids])]
