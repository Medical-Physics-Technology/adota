"""The acquisition ledger: what was labelled in which cycle, why, and at what cost.

Two kinds of file under ``<run_dir>/ledger/``:

- ``acquisitions.csv``: one row per labelled record, with the cycle, the strategy,
  the score and its rank among that cycle's candidates, the Monte Carlo seconds
  the label cost, and the metadata of the record. It is the table the accuracy
  against cost curves and the "what did the strategy pick" figures are made from.
- ``cycle_XX_records.json``: where the records of that cycle can be read from
  (:class:`H5Records` or :class:`DirRecords`), plus the ids that were selected and
  the ids that were actually labelled.

**The ledger is the memory of a run.** It keeps no state in the object: every
question is answered from the files, so a new ``Ledger(run_dir)`` on the run
directory of a crashed process gives the same answers and the loop resumes from
them. The records JSON is written last and is the commit point of a cycle:
``has_cycle`` is true exactly when it exists. Rows that a crash left in the CSV
without their JSON are ignored by every query and replaced when the cycle is
recorded again. Both files are replaced atomically.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from src.active_learning.training_loop.interfaces import DirRecords, H5Records, LabelledBatch, TrainingRecords

BASE_COLUMNS = ("cycle", "sample_id", "source", "strategy", "score", "rank_in_candidates", "n_candidates",
                "mc_seconds", "cost_source")
METADATA_COLUMNS = ("energy_mev", "patient", "anatomy", "collection", "pool_anatomy", "pool_patient_id",
                    "gantry_deg", "peak_inside_crop")
"""Candidate columns copied into the ledger when the candidate table has them."""
STRING_COLUMNS = ("sample_id", "source", "strategy", "cost_source", "patient", "anatomy", "collection",
                  "pool_anatomy", "pool_patient_id")
"""Read back as text: ids are often hex or digit strings that would parse as numbers."""


# ── Records to and from JSON ────────────────────────────────────────────────


def records_to_json(records: Sequence[TrainingRecords]) -> List[dict]:
    """Plain dicts for :func:`json.dumps`, tagged ``kind`` ``"h5"`` or ``"dir"``."""
    out: List[dict] = []
    for record in records:
        if isinstance(record, H5Records):
            out.append({"kind": "h5", "source": record.source, "h5_path": str(record.h5_path),
                        "ids": [str(i) for i in record.ids]})
        elif isinstance(record, DirRecords):
            if len(record.entries) != len(record.ids):
                raise ValueError(f"DirRecords {record.source!r}: {len(record.entries)} entries "
                                 f"for {len(record.ids)} ids")
            out.append({"kind": "dir", "source": record.source,
                        "entries": [[str(directory), str(stem)] for directory, stem in record.entries],
                        "ids": [str(i) for i in record.ids]})
        else:
            raise TypeError(f"not a training record: {type(record).__name__}")
    return out


def records_from_json(raw: Sequence[dict]) -> List[TrainingRecords]:
    """The inverse of :func:`records_to_json`; tuples are restored, so the result
    compares equal to what was written."""
    out: List[TrainingRecords] = []
    for item in raw:
        kind = item.get("kind")
        if kind == "h5":
            out.append(H5Records(source=item["source"], h5_path=item["h5_path"],
                                 ids=tuple(str(i) for i in item["ids"])))
        elif kind == "dir":
            out.append(DirRecords(source=item["source"],
                                  entries=tuple((str(d), str(s)) for d, s in item["entries"]),
                                  ids=tuple(str(i) for i in item["ids"])))
        else:
            raise ValueError(f"unknown record kind {kind!r}; expected 'h5' or 'dir'")
    return out


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ── The ledger ──────────────────────────────────────────────────────────────


class Ledger:
    """The acquisitions of one run, kept under ``run_dir / "ledger"``.

    Cycles are numbered from 1 (cycle 0 is the initial model and acquires nothing).
    """

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.dir = self.run_dir / "ledger"
        self.csv_path = self.dir / "acquisitions.csv"

    def records_path(self, cycle: int) -> Path:
        return self.dir / f"cycle_{int(cycle):02d}_records.json"

    # ── Reading ─────────────────────────────────────────────────────────────

    def has_cycle(self, cycle: int) -> bool:
        """Whether the acquisition of ``cycle`` is committed."""
        return self.records_path(cycle).exists()

    def _cycle_entry(self, cycle: int) -> Dict[str, Any]:
        if not self.has_cycle(cycle):
            raise ValueError(f"cycle {cycle} is not in the ledger at {self.dir}")
        return json.loads(self.records_path(cycle).read_text(encoding="utf-8"))

    def _read_csv(self) -> pd.DataFrame:
        """Every row of the CSV, including rows of a cycle that was never committed."""
        if not self.csv_path.exists():
            return pd.DataFrame(columns=list(BASE_COLUMNS))
        return pd.read_csv(self.csv_path, dtype={column: str for column in STRING_COLUMNS})

    def acquisitions(self) -> pd.DataFrame:
        """One row per labelled record of every committed cycle, in the order recorded."""
        table = self._read_csv()
        committed = [cycle for cycle in table["cycle"].unique() if self.has_cycle(int(cycle))]
        return table[table["cycle"].isin(committed)].reset_index(drop=True)

    def acquired_records(self, through_cycle: int) -> List[TrainingRecords]:
        """Where everything labelled in cycles ``1 .. through_cycle`` can be read from,
        in cycle order. A cycle missing from the ledger is an error."""
        out: List[TrainingRecords] = []
        for cycle in range(1, int(through_cycle) + 1):
            out.extend(records_from_json(self._cycle_entry(cycle)["records"]))
        return out

    def acquired_ids(self, through_cycle: int) -> List[str]:
        """The labelled sample ids of cycles ``1 .. through_cycle``, in the order labelled."""
        out: List[str] = []
        for cycle in range(1, int(through_cycle) + 1):
            out.extend(str(i) for i in self._cycle_entry(cycle)["labelled_ids"])
        return out

    def cumulative_mc_seconds(self, through_cycle: int) -> float:
        """Monte Carlo seconds spent on labels through ``through_cycle``. Records
        without a known cost are left out of the sum, so this is a lower bound
        whenever ``cost_source`` is ``"none"`` for some of them."""
        table = self.acquisitions()
        if table.empty:
            return 0.0
        seconds = table.loc[table["cycle"].astype(int) <= int(through_cycle), "mc_seconds"]
        return float(np.nansum(seconds.to_numpy(dtype=float)))

    # ── Writing ─────────────────────────────────────────────────────────────

    def record_cycle(self, cycle: int, strategy: str, candidates: pd.DataFrame,
                     selected_ids: Sequence[str], batch: LabelledBatch) -> pd.DataFrame:
        """Commit the acquisition of one cycle and return its ledger rows.

        Args:
            cycle: The cycle number, from 1. Recording a committed cycle again is an error.
            strategy: The selection strategy, written to every row.
            candidates: The scored candidate table of the cycle (``sample_id``,
                usually ``score``, and the record metadata).
            selected_ids: What the strategy picked.
            batch: What the label provider returned. One row is written per
                ``batch.labelled_ids``, which may be fewer than ``selected_ids``.
        """
        cycle = int(cycle)
        if cycle < 1:
            raise ValueError(f"cycles are numbered from 1, got {cycle}")
        if self.has_cycle(cycle):
            raise ValueError(f"cycle {cycle} is already in the ledger at {self.dir}")
        selected = [str(i) for i in selected_ids]
        rows = _cycle_rows(cycle, strategy, candidates, selected, batch)

        self.dir.mkdir(parents=True, exist_ok=True)
        earlier = self.acquisitions()            # committed cycles only: stale rows drop out here
        again = sorted(set(earlier["sample_id"]) & set(rows["sample_id"]))
        if again:
            raise ValueError(f"{len(again)} ids of cycle {cycle} were already acquired, e.g. {again[:3]}")
        merged = earlier.to_dict("records") + rows.to_dict("records")
        columns = list(BASE_COLUMNS) + [c for c in METADATA_COLUMNS if c in earlier.columns or c in rows.columns]
        table = pd.DataFrame(merged, columns=columns)
        tmp = self.csv_path.with_name(self.csv_path.name + ".tmp")
        table.to_csv(tmp, index=False)
        os.replace(tmp, self.csv_path)

        entry = {"cycle": cycle, "strategy": strategy, "n_requested": int(batch.n_requested),
                 "n_labelled": len(rows), "records": records_to_json(batch.records),
                 "labelled_ids": rows["sample_id"].tolist(), "selected_ids": selected,
                 "info": batch.info}
        # Written last: this file is what makes the cycle exist.
        _atomic_write_text(self.records_path(cycle), json.dumps(entry, indent=2, default=str) + "\n")
        return rows


def _cycle_rows(cycle: int, strategy: str, candidates: pd.DataFrame, selected: List[str],
                batch: LabelledBatch) -> pd.DataFrame:
    """The ledger rows of one cycle, one per labelled id, after checking that the
    batch is consistent with what was selected and with its own records."""
    candidate_ids = candidates["sample_id"].astype(str)
    if not candidate_ids.is_unique:
        raise ValueError("the candidate table has duplicate sample ids")
    labelled = [str(i) for i in batch.labelled_ids]
    if len(set(labelled)) != len(labelled):
        raise ValueError("the labelled batch lists a sample id twice")
    stray = sorted(set(labelled) - set(selected))
    if stray:
        raise ValueError(f"{len(stray)} labelled ids were not selected, e.g. {stray[:3]}")
    unknown = sorted(set(labelled) - set(candidate_ids))
    if unknown:
        raise ValueError(f"{len(unknown)} labelled ids are not among the candidates, e.g. {unknown[:3]}")
    source_of: Dict[str, str] = {}
    for record in batch.records:
        for sample_id in record.ids:
            source_of[str(sample_id)] = record.source
    if set(source_of) != set(labelled):
        raise ValueError(f"the records of the batch hold {len(source_of)} ids but {len(labelled)} were "
                         f"reported as labelled; the two must be the same set")

    if "score" in candidates.columns:
        score = pd.to_numeric(candidates["score"], errors="coerce").astype(float)
    else:
        score = pd.Series(np.nan, index=candidates.index, dtype=float)
    # Rank 1 is the highest score among the cycle's candidates; a NaN score has no rank.
    rank = score.rank(ascending=False, method="min")
    position = pd.Series(np.arange(len(candidates)), index=candidate_ids.to_numpy()).loc[labelled].to_numpy()

    costs = batch.costs if batch.costs is not None else pd.DataFrame()
    if len(costs) and "sample_id" in costs.columns:
        costs = costs.assign(sample_id=costs["sample_id"].astype(str)).drop_duplicates("sample_id")
        costs = costs.set_index("sample_id").reindex(labelled)
    else:
        costs = pd.DataFrame(index=labelled)
    seconds = (pd.to_numeric(costs["mc_seconds"], errors="coerce").to_numpy(dtype=float)
               if "mc_seconds" in costs.columns else np.full(len(labelled), np.nan))
    cost_source = (costs["cost_source"].fillna("none").astype(str).tolist()
                   if "cost_source" in costs.columns else ["none"] * len(labelled))

    rows = pd.DataFrame({
        "cycle": cycle, "sample_id": pd.Series(labelled, dtype=object),
        "source": pd.Series([source_of[i] for i in labelled], dtype=object), "strategy": strategy,
        "score": score.to_numpy()[position], "rank_in_candidates": rank.to_numpy()[position],
        "n_candidates": int(len(candidates)), "mc_seconds": seconds,
        "cost_source": pd.Series(cost_source, dtype=object)}, columns=list(BASE_COLUMNS))
    for column in METADATA_COLUMNS:
        if column in candidates.columns:
            rows[column] = candidates[column].to_numpy()[position]
    return rows
