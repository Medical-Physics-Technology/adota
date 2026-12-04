"""Label providers: how selected candidates become labelled training records.

For now the pool is already labelled: it is an HDF5 export whose records carry
their Monte Carlo dose, and "labelling" a candidate means revealing the label
that is stored. That is ``pool_reveal``, :class:`PoolRevealProvider`. It costs
nothing at run time, but the Monte Carlo seconds each record took when the pool
was generated are known, so the provider reports them and the ledger can plot
accuracy against simulation time as if the labels had been bought one batch at
a time.

**The seam for Monte Carlo inside the loop.** A provider that runs the engine is
a future class registered here with ``@LABEL_PROVIDERS.register("...")``; the
loop, the ledger and the data layer need no change for it. It is deliberately
not implemented yet. What it must do in ``label(selected, context)``:

- simulate the selected candidates (their geometry is in the ``selected`` table)
  and write each accepted one as a beamlet directory;
- return a :class:`LabelledBatch` whose ``records`` hold
  :class:`DirRecords` (``entries`` are the ``(directory, stem)`` pairs, ``ids``
  the sample ids they answer to, in the same order) instead of
  :class:`H5Records`;
- put in ``labelled_ids`` exactly the ids that came back, which may be fewer
  than requested when QA rejects a beamlet (the loop removes these and only
  these from the pool, and the ids of ``records`` must be the same set);
- report in ``costs`` one row per labelled id with the measured ``mc_seconds``
  and ``cost_source`` ``"recorded"``;
- keep ``n_requested`` at the number asked for and describe rejections in
  ``info``.

``tests/training_loop/test_ledger.py`` holds a fake provider of that shape and
runs it through the registry and the ledger, so the seam stays open.
"""
from __future__ import annotations

import glob
import logging
from typing import Any, Dict, List, Optional

import h5py
import numpy as np
import pandas as pd

from src.active_learning.training_loop.interfaces import LABEL_PROVIDERS, CycleContext, H5Records, LabelledBatch

logger = logging.getLogger(__name__)

COST_COLUMNS = ("sample_id", "mc_seconds", "cost_source")
RECORDED, ESTIMATED, NO_COST = "recorded", "estimated", "none"


def load_mc_seconds(index_glob: str) -> Dict[str, float]:
    """``candidate_id -> mc_seconds`` from the generation index of a pool
    (``index/batch_*.csv``). Rows without a recorded time (candidates the engine
    never produced) are left out. A candidate listed twice with a time is an error."""
    paths = sorted(glob.glob(index_glob))
    if not paths:
        raise FileNotFoundError(f"no Monte Carlo index files match {index_glob!r}")
    # The column order differs between index files, so select by name.
    frames = [pd.read_csv(path, usecols=["candidate_id", "mc_seconds"], dtype={"candidate_id": str})
              for path in paths]
    table = pd.concat(frames, ignore_index=True)
    table["mc_seconds"] = pd.to_numeric(table["mc_seconds"], errors="coerce")
    table = table[np.isfinite(table["mc_seconds"])]
    repeated = table.loc[table["candidate_id"].duplicated(), "candidate_id"]
    if len(repeated):
        raise ValueError(f"{repeated.nunique()} candidate ids have more than one recorded time in "
                         f"{index_glob!r}, e.g. {repeated.iloc[0]!r}")
    logger.info("Monte Carlo index: %d recorded times from %d files", len(table), len(paths))
    return dict(zip(table["candidate_id"], table["mc_seconds"].astype(float)))


@LABEL_PROVIDERS.register("pool_reveal")
class PoolRevealProvider:
    """Reveals the label a pool record already carries.

    Args:
        mc_index_glob: The generation index of the pool, CSVs with the columns
            ``candidate_id`` and ``mc_seconds`` (for example
            ``/scratch/mstryja/adota_pool/v1_apollo_1e6/index/batch_*.csv``). Read
            once at construction. ``None``: no recorded cost.
        default_mc_seconds: The cost booked for an id the index does not hold
            (or for every id without an index), marked ``"estimated"``. ``None``:
            such ids get NaN and ``"none"``.
    """

    name = "pool_reveal"

    def __init__(self, mc_index_glob: Optional[str] = None, default_mc_seconds: Optional[float] = None):
        if default_mc_seconds is not None and not (np.isfinite(default_mc_seconds) and default_mc_seconds >= 0):
            raise ValueError(f"default_mc_seconds must be a finite, non-negative number, got {default_mc_seconds}")
        self.mc_index_glob = mc_index_glob
        self.default_mc_seconds = float(default_mc_seconds) if default_mc_seconds is not None else None
        self._recorded: Dict[str, float] = load_mc_seconds(mc_index_glob) if mc_index_glob else {}

    def costs(self, ids: List[str]) -> pd.DataFrame:
        """One row per id: the recorded seconds, else the default, else NaN."""
        seconds, sources = [], []
        for sample_id in ids:
            if sample_id in self._recorded:
                seconds.append(self._recorded[sample_id])
                sources.append(RECORDED)
            elif self.default_mc_seconds is not None:
                seconds.append(self.default_mc_seconds)
                sources.append(ESTIMATED)
            else:
                seconds.append(np.nan)
                sources.append(NO_COST)
        return pd.DataFrame({"sample_id": pd.Series(ids, dtype=object),
                             "mc_seconds": pd.Series(seconds, dtype=float),
                             "cost_source": pd.Series(sources, dtype=object)}, columns=list(COST_COLUMNS))

    def label(self, selected: pd.DataFrame, context: CycleContext) -> LabelledBatch:
        ids = selected["sample_id"].astype(str).tolist()
        if len(set(ids)) != len(ids):
            raise ValueError("the selection has duplicate sample ids")
        with h5py.File(context.pool.h5_path, "r") as handle:
            absent = [sample_id for sample_id in ids if sample_id not in handle]
        if absent:
            raise ValueError(f"{len(absent)} selected ids are not records of {context.pool.h5_path}, "
                             f"e.g. {absent[:3]}")
        costs = self.costs(ids)
        counts = {source: int((costs["cost_source"] == source).sum())
                  for source in (RECORDED, ESTIMATED, NO_COST)}
        info = {"provider": self.name, "cost_sources": counts}
        records = [H5Records(source=context.pool.name, h5_path=context.pool.h5_path, ids=tuple(ids))] if ids else []
        return LabelledBatch(records=records, labelled_ids=list(ids), costs=costs,
                             n_requested=len(ids), info=info)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "mc_index_glob": self.mc_index_glob,
                "default_mc_seconds": self.default_mc_seconds, "n_recorded_costs": len(self._recorded)}
