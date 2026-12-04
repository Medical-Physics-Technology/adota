"""What a run directory remembers, and how a crashed run finds its way back.

Three things are written, each atomically (a temporary file renamed into place),
so a kill during a write leaves the previous version rather than half a file:

- ``cycles/cycle_XX/manifest.json`` is the **completion commit** of a cycle. A
  cycle is complete exactly when this file exists; a resumed run never trains a
  cycle that has one.
- ``manifest.json`` is the run manifest. Its ``cycles`` list is a view of the
  cycle commits, rebuilt from them on every update, so it can never hold fewer
  cycles than are on disk.
- ``config.yaml`` is the resolved configuration the run was started with. A
  resumed run must present the same one, apart from the keys in
  :data:`RESUMABLE_KEYS`.

One gap remains between "the last epoch of a cycle is trained" and "the cycle is
committed". :func:`finished_in_log` closes it: when ``metrics.jsonl`` already
holds the cycle's end-of-cycle evaluation and ``last.pth`` is the epoch that
evaluation belongs to, the cycle's result is rebuilt from the log instead of
being trained again.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

from src.active_learning.training_loop.config import ALTrainingLoopConfig
from src.schemas.configs import TrainingConfig
from src.training.run_dir import save_resolved_config, write_manifest
from src.utils.serialization import NumpyEncoder

logger = logging.getLogger(__name__)

RESUMABLE_KEYS = ("n_cycles", "device_index")
"""Config keys a resumed run may change: how far to go, and on which device."""


def write_json_atomic(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, cls=NumpyEncoder, default=str))
    os.replace(tmp, path)


# ── Cycle commits and the run manifest ──────────────────────────────────────


def cycle_dir(run_dir: Path, cycle: int) -> Path:
    path = Path(run_dir) / "cycles" / f"cycle_{cycle:02d}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def committed_cycles(run_dir: Path) -> Dict[int, Dict[str, Any]]:
    """Every completed cycle of the run, by cycle index (0 is the M0 measurement)."""
    done: Dict[int, Dict[str, Any]] = {}
    for path in sorted((Path(run_dir) / "cycles").glob("cycle_*/manifest.json")):
        record = json.loads(path.read_text())
        done[int(record["cycle"])] = record
    return done


def update_run_manifest(run_dir: Path, **updates: Any) -> None:
    """Refresh the run manifest's ``cycles`` from the commits on disk, plus ``updates``."""
    path = Path(run_dir) / "manifest.json"
    manifest = json.loads(path.read_text())
    done = committed_cycles(run_dir)
    manifest.update(updates, cycles=[done[c] for c in sorted(done)])
    write_json_atomic(path, manifest)


def commit_cycle(run_dir: Path, record: Dict[str, Any]) -> None:
    """Mark a cycle complete, then refresh the run manifest."""
    write_json_atomic(cycle_dir(run_dir, int(record["cycle"])) / "manifest.json", record)
    update_run_manifest(run_dir)


# ── Starting and resuming ───────────────────────────────────────────────────


def _resolved(cfg: ALTrainingLoopConfig) -> Dict[str, Any]:
    """The config as it reads back from ``config.yaml``."""
    return yaml.safe_load(yaml.safe_dump(asdict(cfg), sort_keys=False))


def read_run_config(run_dir: Path) -> Dict[str, Any]:
    """The resolved configuration a run directory was started with."""
    path = Path(run_dir) / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: {run_dir} is not a run of this loop")
    return yaml.safe_load(path.read_text())


def start_or_resume(cfg: ALTrainingLoopConfig, run_dir: Path, identity: Dict[str, Any],
                    parts: Dict[str, Any], train_cfg: TrainingConfig) -> bool:
    """Write the manifest of a new run, or check that a resumed one is the same
    run. Returns ``True`` when resuming.

    A resumed run must have the same resolved config apart from
    :data:`RESUMABLE_KEYS`, and the same ``identity``: the fingerprints of the
    record sources and of M0, which the config alone does not pin (a file can
    change under the same path).
    """
    run_dir = Path(run_dir)
    path = run_dir / "manifest.json"
    if not path.exists():
        write_manifest(run_dir, config=cfg, dataset_path=Path(cfg.source("base").h5_path),
                       extra={"experiment": cfg.experiment, "kind": "al_training_loop", **identity,
                              "parts": parts, "training_config": asdict(train_cfg),
                              "cycles": [], "status": "running"})
        save_resolved_config(cfg, run_dir / "config.yaml")
        return False
    stored, now = read_run_config(run_dir), _resolved(cfg)
    changed = sorted(k for k in set(stored) | set(now)
                     if k not in RESUMABLE_KEYS and stored.get(k) != now.get(k))
    if changed:
        raise RuntimeError(f"{run_dir} was started with a different config ({changed}); only "
                           f"{list(RESUMABLE_KEYS)} may change on resume")
    manifest = json.loads(path.read_text())
    for key, value in identity.items():
        if manifest.get(key) != json.loads(json.dumps(value, cls=NumpyEncoder)):
            raise RuntimeError(f"{run_dir} was started with a different `{key}` (a source file, "
                               "an id list or M0 changed); refusing to resume it")
    save_resolved_config(cfg, run_dir / "config.yaml")
    update_run_manifest(run_dir, status="running")
    return True


# ── A cycle that finished training but was not committed ────────────────────


def finished_in_log(run_dir: Path, cycle: int, checkpoint_dir: Path) -> Optional[Dict[str, Any]]:
    """The result of a cycle whose training ended but whose commit was lost.

    Returns ``None`` unless ``metrics.jsonl`` holds the cycle's end-of-cycle
    evaluation (a ``cycle_boundary`` row with the metrics of the whole validation
    set) and ``last.pth`` is the checkpoint of that same epoch. The dictionary
    has the keys of :func:`train_cycle`'s summary, rebuilt from the logged rows.
    """
    log, last = Path(run_dir) / "metrics.jsonl", Path(checkpoint_dir) / "last.pth"
    if not log.exists() or not last.exists():
        return None
    rows = [row for row in (json.loads(line) for line in log.read_text().splitlines() if line.strip())
            if row.get("cycle") == cycle]
    ends = [row for row in rows if row.get("cycle_boundary") and row.get("metrics_full")]
    if not ends:
        return None
    end = ends[-1]
    saved_epoch = int(torch.load(last, map_location="cpu", weights_only=False)["epoch"])
    if saved_epoch != int(end["epoch_in_cycle"]):
        return None
    trained = [row for row in rows if not row.get("evaluation_only")]
    train_seconds = float(sum(row.get("train_time_s", 0.0) for row in trained))
    wall_seconds = float(sum(row.get("epoch_time_s", 0.0) for row in trained))
    logger.info("cycle %d: training had finished (epoch %d) before the run stopped; "
                "its result is rebuilt from metrics.jsonl", cycle, saved_epoch)
    return {"checkpoint": str(last), "cumulative_epoch_end": int(end["cumulative_epoch"]) + 1,
            "epochs_trained": saved_epoch + 1, "stopped_early": bool(end.get("stopped_early", False)),
            "train_seconds": train_seconds, "validation_seconds": wall_seconds - train_seconds,
            "gpu_seconds": wall_seconds, "wall_seconds": wall_seconds,
            "metrics_full": end["metrics_full"], "metrics_subsample": end.get("metrics_subsample"),
            "recovered_from_log": True}
