"""Candidate scorers: the input-only difficulty score with a cache, and no score.

- ``difficulty``: :class:`CachedDifficultyScorer` applies the frozen difficulty
  score of :class:`src.active_learning.retrospective.scoring.DifficultyPoolScorer`
  to the candidates of a cycle. The score reads the CT, the flux and the energy
  of a record and nothing else, so it does not depend on the model and a value
  computed once is valid for ever. The scorer therefore keeps every score it has
  computed and only pays (about a second per record per process) for candidates
  it has not seen. With ``cache_csv`` the cache survives the process, which is
  what makes a resumed run and a second arm on the same pool cheap.
- ``none``: :class:`NoScorer` returns the candidates with a NaN ``score``, which
  is all the ``random`` strategy needs.

**What a cached score is valid for.** The pool file, the scorer file (by its
sha256), the variant, the arm, and the normalisation scale the stored CT and
energy are decoded with. Those are written to a JSON sidecar next to the cache
CSV, and a cache whose sidecar disagrees is refused rather than silently reused.

A model-based scorer (true error, uncertainty) is a further registered class. It
reads ``context.model`` and must not cache across cycles, because its score
changes whenever the model does.
"""
from __future__ import annotations

import fcntl
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.acquisition.scorer import SCORER_V2, DifficultyScorer
from src.active_learning.retrospective.scoring import DifficultyPoolScorer
from src.active_learning.training_loop.interfaces import SCORERS, CycleContext

logger = logging.getLogger(__name__)

SCORE_COLUMNS = ("score", "peak_inside_crop", "scored")
"""The columns every scored candidate table carries, whatever else comes with them."""

IDENTITY_KEYS = ("pool_h5", "pool_size_bytes", "scorer_sha256", "variant", "arm", "scale")
"""The sidecar entries that must match for a cache to be reused."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _default_variant() -> str:
    """The variant :class:`DifficultyPoolScorer` uses when none is named."""
    return inspect.signature(DifficultyPoolScorer.__init__).parameters["variant"].default


def _atomic_write(path: Path, write) -> None:
    """Write through a temporary file in the same directory, so a crash leaves
    the previous version rather than a truncated one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")   # two processes may share a cache file
    write(tmp)
    os.replace(tmp, path)


def _read_cache_file(cache_csv: Path) -> pd.DataFrame:
    """The cache file as a frame indexed by ``sample_id``; empty when there is none."""
    if not cache_csv.exists():
        return pd.DataFrame()
    cache = pd.read_csv(cache_csv, dtype={"sample_id": str})
    if cache["sample_id"].duplicated().any():
        raise ValueError(f"score cache {cache_csv} lists a sample id twice")
    return cache.set_index("sample_id")


def sidecar_path(cache_csv: Path) -> Path:
    """Where the identity of a cache file is recorded: ``<stem>.identity.json``."""
    return cache_csv.with_suffix(".identity.json")


@SCORERS.register("difficulty")
class CachedDifficultyScorer:
    """The input-only difficulty score over the cycle's candidates, computed once
    per record.

    Args:
        scorer_path: The frozen scorer JSON; ``None`` is the deployed
            model-independent score (:data:`src.acquisition.scorer.SCORER_V2`).
        variant: ``"full (ridge)"`` or ``"sparse (Lasso)"``; ``None`` is the
            default of :class:`DifficultyPoolScorer`.
        arm: For an arms-keyed scorer file only.
        n_workers: Processes for the feature extraction.
        chunk_size: Records per worker task.
        cache_csv: Where the scores are kept between processes; ``None`` keeps
            them in memory only. A sidecar ``<stem>.identity.json`` is written
            next to it.

    The pool file and the scale come from the :class:`CycleContext` of the first
    ``score`` call, so the cache file is opened then, not at construction. One
    instance serves one pool: a later call with another pool file or scale raises.
    Records the scoring path failed on with an exception (the ``error`` column)
    are returned unscored but not cached, so they are tried again when they next
    come up as candidates.
    """

    name = "difficulty"

    def __init__(self, scorer_path: Optional[str] = None, variant: Optional[str] = None,
                 arm: Optional[str] = None, n_workers: int = 8, chunk_size: int = 128,
                 cache_csv: Optional[str] = None, require_peak_inside_crop: bool = True):
        self.scorer_path = str(scorer_path) if scorer_path is not None else str(SCORER_V2)
        self.variant = variant if variant is not None else _default_variant()
        self.arm = arm
        self.n_workers = max(1, int(n_workers))
        self.chunk_size = max(1, int(chunk_size))
        self.cache_csv = Path(cache_csv) if cache_csv else None
        self.require_peak_inside_crop = bool(require_peak_inside_crop)
        """The score is fitted on records whose analytic Bragg peak lies inside the
        crop and is not meaningful elsewhere. With this on (the default) such a
        record is returned with a NaN score, so a score strategy cannot pick it;
        ``peak_inside_crop`` still says why. The cache keeps the raw value."""
        # Fail at construction, not in the first cycle, if the scorer file is wrong.
        self._scorer = DifficultyScorer.load(self.scorer_path, variant=self.variant, arm=self.arm)
        self.scorer_sha256 = _sha256(Path(self.scorer_path))
        self._identity: Optional[Dict[str, Any]] = None
        self._pool_scorer: Optional[DifficultyPoolScorer] = None
        self._cache = pd.DataFrame()          # indexed by sample_id, one row per cached record
        self.last_call: Dict[str, int] = {}
        """Counts of the latest ``score`` call: candidates, cache hits, newly scored."""

    # ── The cache and what it is valid for ──────────────────────────────────

    def _identity_for(self, context: CycleContext) -> Dict[str, Any]:
        scale = {str(k): float(v) for k, v in dict(context.train_config.scale).items()}
        pool_h5 = Path(context.pool.h5_path).resolve()
        return {"pool_h5": str(pool_h5), "pool_size_bytes": int(pool_h5.stat().st_size),
                "scorer_sha256": self.scorer_sha256, "variant": self.variant, "arm": self.arm,
                "scale": dict(sorted(scale.items()))}

    def _bind(self, context: CycleContext) -> None:
        """First call: build the pool scorer and open the cache. Later calls:
        check that the pool and the scale are still the ones the cache is for."""
        identity = self._identity_for(context)
        if self._identity is not None:
            if identity != self._identity:
                changed = [k for k in IDENTITY_KEYS if identity[k] != self._identity[k]]
                raise ValueError(f"this scorer is bound to another {changed}; "
                                 f"one difficulty scorer serves one pool file and one scale")
            return
        if self.cache_csv is not None:
            self._cache = self._open_cache(identity)
        self._pool_scorer = DifficultyPoolScorer(
            context.pool.h5_path, scorer_path=self.scorer_path, variant=self.variant, arm=self.arm,
            n_workers=self.n_workers, chunk_size=self.chunk_size, scale=dict(context.train_config.scale))
        self._identity = identity

    def _open_cache(self, identity: Dict[str, Any]) -> pd.DataFrame:
        """The cached scores on disk, after checking they are for this identity.
        A new cache gets its sidecar here, before the first score is written."""
        sidecar = sidecar_path(self.cache_csv)
        if not sidecar.exists():
            if self.cache_csv.exists():
                raise ValueError(f"score cache {self.cache_csv} has no sidecar {sidecar.name}; "
                                 f"what it was computed for is unknown, so it is not reused")
            record = {**identity, "scorer_path": self.scorer_path, "scorer": "difficulty"}
            _atomic_write(sidecar, lambda tmp: tmp.write_text(json.dumps(record, indent=2) + "\n"))
            return pd.DataFrame()
        stored = json.loads(sidecar.read_text(encoding="utf-8"))
        wrong = [k for k in IDENTITY_KEYS if stored.get(k) != identity[k]]
        if wrong:
            detail = "; ".join(f"{k}: cache {stored.get(k)!r}, run {identity[k]!r}" for k in wrong)
            raise ValueError(f"score cache {self.cache_csv} was computed for something else ({detail}). "
                             f"Point cache_csv at a new file or delete the stale cache and its sidecar.")
        cache = _read_cache_file(self.cache_csv)
        logger.info("score cache %s: %d records", self.cache_csv, len(cache))
        return cache

    def _remember(self, fresh: pd.DataFrame) -> None:
        """Add newly scored records to the cache. With a cache file, the file is
        re-read and merged under an exclusive lock first, so two arms that share
        it at the same time keep each other's scores instead of the last writer
        winning."""
        if fresh.empty:
            return
        if self.cache_csv is None:
            self._cache = fresh if self._cache.empty else pd.concat([self._cache, fresh])
            return
        self.cache_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_csv.with_name(self.cache_csv.name + ".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            parts = [part for part in (_read_cache_file(self.cache_csv), self._cache, fresh) if not part.empty]
            merged = pd.concat(parts)
            self._cache = merged[~merged.index.duplicated(keep="first")]
            # Rewritten whole: the diagnostic columns differ from one call to the next.
            table = self._cache.rename_axis("sample_id").reset_index()
            _atomic_write(self.cache_csv, lambda tmp: table.to_csv(tmp, index=False))

    # ── The protocol ────────────────────────────────────────────────────────

    def score(self, candidates: pd.DataFrame, context: CycleContext) -> pd.DataFrame:
        """``candidates`` with the score columns, in the same row order and with
        the same index. Only ids missing from the cache are computed."""
        ids = candidates["sample_id"].astype(str)
        if not ids.is_unique:
            raise ValueError("the candidates have duplicate sample ids")
        self._bind(context)
        missing: List[str] = [i for i in ids if i not in self._cache.index]
        failed = pd.DataFrame()
        if missing:
            # A bare id frame: DifficultyPoolScorer merges its columns onto what it is
            # given, and would clash with a `score` column already on the candidates.
            fresh = self._pool_scorer.score(pd.DataFrame({"sample_id": missing})).set_index("sample_id")
            if "error" in fresh.columns:
                is_failed = fresh["error"].notna()
                failed = fresh[is_failed]
                empty = [c for c in failed.columns if c not in SCORE_COLUMNS and failed[c].isna().all()]
                failed = failed.drop(columns=empty)
                fresh = fresh[~is_failed].drop(columns="error")
                if len(failed):
                    logger.warning("%d candidates raised in the scoring path and stay unscored "
                                   "(not cached); first: %s", len(failed), failed["error"].iloc[0])
            self._remember(fresh)
        self.last_call = {"n_candidates": int(len(ids)), "n_from_cache": int(len(ids) - len(missing)),
                          "n_scored_now": int(len(missing)), "n_failed": int(len(failed))}
        logger.info("difficulty: %d candidates, %d from the cache, %d scored now",
                    len(ids), len(ids) - len(missing), len(missing))

        out = candidates.drop(columns=[c for c in candidates.columns
                                       if c in SCORE_COLUMNS or c in self._cache.columns or c == "error"])
        if len(ids) == 0:
            return out.assign(score=np.nan, peak_inside_crop=False, scored=False)
        parts = [part for part in (self._cache[self._cache.index.isin(set(ids))], failed) if len(part)]
        table = (parts[0] if len(parts) == 1 else pd.concat(parts)).loc[ids.to_numpy()]
        for column in table.columns:
            out[column] = table[column].to_numpy()
        if self.require_peak_inside_crop:
            inside = out["peak_inside_crop"].fillna(False).astype(bool)
            out.loc[~inside, "score"] = np.nan
        return out

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "scorer_path": self.scorer_path, "scorer_sha256": self.scorer_sha256,
                "variant": self.variant, "arm": self.arm, "source": self._scorer.source,
                "n_metrics": len(self._scorer.metrics), "n_workers": self.n_workers,
                "chunk_size": self.chunk_size,
                "require_peak_inside_crop": self.require_peak_inside_crop,
                "cache_csv": str(self.cache_csv) if self.cache_csv is not None else None,
                "n_cached": int(len(self._cache))}


@SCORERS.register("none")
class NoScorer:
    """No score at all: every candidate gets NaN. For the ``random`` strategy,
    which ignores the score, so an arm that never ranks does not pay for one."""

    name = "none"

    def score(self, candidates: pd.DataFrame, context: CycleContext) -> pd.DataFrame:
        return candidates.assign(score=np.nan)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name}
