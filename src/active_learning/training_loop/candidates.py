"""Candidate sources: which records of the remaining pool a cycle may choose from.

Scoring is the expensive step of an acquisition (about a second per record for the
difficulty score, a forward pass per record for a model-based one), so a cycle
does not have to look at the whole pool. A candidate source narrows the remaining
pool to the records that get scored; the strategy then picks ``k`` among them.

- ``pool_subsample``: a uniform draw of a fixed share of the pool, fresh every
  cycle. With a share of 0.15 and a batch of 0.05 the strategy keeps the top third
  of what it sees, which bounds both the scoring cost and how extreme a top-k
  batch can get.
- ``whole_pool``: every remaining record, so plain top-k over everything is
  expressible in the same config.

A source that generates new candidates on CTs instead of drawing from a stored
pool is a further registered class; it only has to return a table with a unique
``sample_id`` column.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from src.active_learning.training_loop.interfaces import CANDIDATE_SOURCES, CycleContext

SIZE_REFERENCES = ("initial", "remaining")
"""What ``fraction`` is a share of: the pool at cycle 1, or the pool as it stands."""


def _check_pool(pool: pd.DataFrame) -> None:
    if "sample_id" not in pool.columns:
        raise ValueError("the pool table has no `sample_id` column")
    if not pool["sample_id"].is_unique:
        raise ValueError("the pool has duplicate sample ids")


@CANDIDATE_SOURCES.register("pool_subsample")
class PoolSubsample:
    """A uniform draw without replacement from the remaining pool.

    Args:
        fraction: Share of the reference pool to draw, in ``(0, 1]``.
        of: ``"initial"``: the share is of the pool at cycle 1, so every cycle
            scores the same number of candidates (until the pool runs short).
            ``"remaining"``: the share is of the pool as it stands, so the count
            shrinks as records are acquired.
        discard_unselected: What happens to candidates the strategy did not pick.
            ``False``: they return to the pool and can be drawn again. ``True``:
            they are spent; a later cycle never sees a record that was a candidate
            before, so every cycle scores a fresh, identically distributed subset
            of the pool, as it would when candidates are generated rather than
            stored. The pool then lasts about ``1 / fraction`` cycles.
    """

    name = "pool_subsample"

    def __init__(self, fraction: float = 0.15, of: str = "initial", discard_unselected: bool = False):
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
            raise ValueError(f"fraction must be a number in (0, 1], got {fraction!r}")
        if not 0.0 < float(fraction) <= 1.0:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")
        if of not in SIZE_REFERENCES:
            raise ValueError(f"`of` must be one of {SIZE_REFERENCES}, got {of!r}")
        self.fraction = float(fraction)
        self.of = of
        self.discard_unselected = bool(discard_unselected)

    def n_candidates(self, n_pool: int, n_pool_initial: int) -> int:
        """How many rows a draw returns for a pool of ``n_pool`` remaining records:
        the rounded share, at least one, never more than the pool holds."""
        reference = n_pool_initial if self.of == "initial" else n_pool
        return min(int(n_pool), max(1, int(round(self.fraction * reference))))

    def draw(self, pool: pd.DataFrame, context: CycleContext) -> pd.DataFrame:
        """``n_candidates`` rows of ``pool``, drawn with ``context.rng``, in pool
        order and with the pool's own index. An empty pool comes back empty."""
        _check_pool(pool)
        if self.discard_unselected and context.offered_ids:
            pool = pool[~pool["sample_id"].isin(set(context.offered_ids))]
        n = self.n_candidates(len(pool), context.n_pool_initial)
        if n == len(pool):
            return pool.copy()
        picked = context.rng.choice(len(pool), size=n, replace=False)
        return pool.iloc[np.sort(picked)].copy()

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "fraction": self.fraction, "of": self.of,
                "discard_unselected": self.discard_unselected}


@CANDIDATE_SOURCES.register("whole_pool")
class WholePool:
    """Every remaining record is a candidate."""

    name = "whole_pool"

    def draw(self, pool: pd.DataFrame, context: CycleContext) -> pd.DataFrame:
        _check_pool(pool)
        return pool

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name}
