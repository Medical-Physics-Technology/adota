"""Which records of a source have the analytic Bragg peak inside the crop.

The difficulty score is fitted on, and only meaningful for, records whose analytic
Bragg peak lies inside the stored crop. A record with the peak outside has no score,
so a score strategy can never pick it while a random draw can: left in the pool,
such records make two arms draw from different populations. They are therefore
taken out of the pool before any arm sees it, by writing the ids of the eligible
records once and naming that file as the source's ``ids_csv`` in every arm's config.

The peak test is the scorer's own (:class:`CachedDifficultyScorer`, column
``peak_inside_crop``); nothing is re-derived here. The list is built from every
record of the source's file: the ``ids_csv`` of the config is ignored, since it is
the file this module writes.
"""
from __future__ import annotations

import json
import logging
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from src.active_learning.training_loop.config import ALTrainingLoopConfig
from src.active_learning.training_loop.interfaces import CycleContext
from src.active_learning.training_loop.scoring import CachedDifficultyScorer
from src.active_learning.training_loop.sources import assert_scale, assert_split, read_ids, source_metadata

logger = logging.getLogger(__name__)


def peak_inside_crop_table(cfg: ALTrainingLoopConfig, which: str = "pool", *, work_dir: Path,
                           cache_csv: Optional[str] = None) -> pd.DataFrame:
    """Every record of the source's file with the scorer's ``peak_inside_crop`` flag.

    Args:
        cfg: A loop config. Its ``scorer`` block supplies the scorer file, the worker
            count and (for the pool) the score cache when the scorer is ``difficulty``.
        which: ``pool``, ``validation_source`` or ``base``.
        work_dir: A directory the scorer may write to.
        cache_csv: Score cache to use instead of the config's. A cache belongs to one
            file, so for a source other than the pool the config's cache is not used.

    Raises:
        RuntimeError: if a record raised in the scoring path. Such a record is unscored
            for another reason than its peak, so the list would silently lose it.
    """
    spec = replace(cfg.source(which), ids_csv=None)
    train_cfg = cfg.training_config()
    assert_split(spec, allow_mismatch=False)
    assert_scale(spec, train_cfg.scale)
    frame = source_metadata(spec, read_ids(spec))
    params: Dict[str, Any] = dict(cfg.scorer.params) if cfg.scorer.name == "difficulty" else {}
    params.pop("require_peak_inside_crop", None)
    if cache_csv is not None:
        params["cache_csv"] = cache_csv
    elif which != "pool":
        params.pop("cache_csv", None)
    scorer = CachedDifficultyScorer(**params)
    work_dir = Path(work_dir)
    context = CycleContext(cycle=0, rng=np.random.default_rng(0), run_dir=work_dir, cycle_dir=work_dir,
                           pool=spec, n_pool_initial=int(len(frame)), train_config=train_cfg,
                           device=torch.device("cpu"))
    scored = scorer.score(frame, context)
    failed = int(scorer.last_call["n_failed"])
    if failed:
        raise RuntimeError(f"{failed} of {len(frame)} records of {spec.name!r} raised in the scoring path; "
                           "their peak position is unknown, so no list is written")
    return scored


def eligible_ids(scored: pd.DataFrame) -> List[str]:
    """The ids with the peak inside the crop, in the order of ``scored``.

    Raises:
        ValueError: if a record with the peak inside the crop has no finite score, which
            the scorer never produces and would mean the table is not what it claims.
    """
    inside = scored["peak_inside_crop"].fillna(False).astype(bool)
    unscored = int((inside & ~np.isfinite(scored["score"].to_numpy(dtype=float))).sum())
    if unscored:
        raise ValueError(f"{unscored} records have the peak inside the crop but no finite score")
    return scored.loc[inside, "sample_id"].astype(str).tolist()


def write_eligible_ids(scored: pd.DataFrame, out_csv: Path, *, source: str, h5_path: str,
                       extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write ``out_csv`` (one ``sample_id`` column) and ``<out_csv stem>.json`` beside it.

    The JSON says what the list was built from and how many records it drops, per
    anatomy when the table carries one. Returns that record.
    """
    out_csv = Path(out_csv)
    ids = eligible_ids(scored)
    inside = scored["sample_id"].astype(str).isin(set(ids))
    record: Dict[str, Any] = {
        "source": source, "h5_path": str(h5_path), "h5_size_bytes": int(Path(h5_path).stat().st_size),
        "rule": "analytic Bragg peak inside the crop (CachedDifficultyScorer.peak_inside_crop)",
        "n_records": int(len(scored)), "n_peak_inside_crop": int(len(ids)),
        "n_peak_outside_crop": int(len(scored) - len(ids)),
        "share_outside": float(1.0 - len(ids) / len(scored)) if len(scored) else float("nan"),
        "created": datetime.now().astimezone().isoformat(timespec="seconds"), **(extra or {})}
    for column in ("anatomy", "pool_anatomy"):
        if column in scored.columns:
            record["outside_by_anatomy"] = {str(k): int(v) for k, v in
                                            scored.loc[~inside, column].value_counts().items()}
            break
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": ids}).to_csv(out_csv, index=False)
    out_csv.with_suffix(".json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    logger.info("%s: %d of %d records have the peak inside the crop -> %s", source, len(ids), len(scored),
                out_csv)
    return record


__all__ = ["eligible_ids", "peak_inside_crop_table", "write_eligible_ids"]
