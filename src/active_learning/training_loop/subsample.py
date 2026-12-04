"""A seeded uniform subsample of an ids list, for a run at reduced scale.

A pilot trains on a share of the base records and acquires from a share of the pool.
Both shares are drawn here, once per seed, and written as ids files that the loop
reads through ``base.ids_csv`` and ``pool.ids_csv``; the loop itself does not change.
The draw depends on the seed and on a ``stream`` name, so the base and the pool of one
seed are independent draws, and both arms of a seed read the same two files.
"""
from __future__ import annotations

import zlib
from typing import List, Sequence

import numpy as np


def subsample_ids(ids: Sequence[str], fraction: float, seed: int, stream: str) -> List[str]:
    """``round(fraction * len(ids))`` of ``ids``, drawn uniformly without replacement,
    in the order of ``ids``.

    Args:
        ids: The ids to draw from; must be unique.
        fraction: Share to keep, in ``(0, 1]``.
        seed: The run's seed.
        stream: What is being drawn (``"base"``, ``"pool"``); a different name gives an
            independent draw for the same seed.
    """
    ids = [str(i) for i in ids]
    if len(set(ids)) != len(ids):
        raise ValueError("the ids to subsample are not unique")
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    n = max(1, int(round(float(fraction) * len(ids)))) if ids else 0
    rng = np.random.default_rng([int(seed), zlib.crc32(stream.encode("utf-8"))])
    keep = np.sort(rng.choice(len(ids), size=n, replace=False)) if n else []
    return [ids[i] for i in keep]


__all__ = ["subsample_ids"]
