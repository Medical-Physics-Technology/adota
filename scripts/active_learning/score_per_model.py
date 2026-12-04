"""How well does the difficulty score track each model's error, model by model?

    uv run python scripts/active_learning/score_per_model.py \\
        --config scripts/active_learning/config_score_per_model.yaml

The difficulty score equals the mean of five per-model ridge fits (C0, C1, X0, U0, T012).
For each of them the averaged ("ensemble") score and the model's "own" score are compared
with that model's errors on the scored test beamlets; the evaluated ADoTA model and the
pencil beam, which were not in the fit, get the ensemble score only.

Stages (``--stages``, comma-separated, run in this order), all writing to
``<run_dir>/analysis/score_per_model/``:

* ``tables``  ``correlations.csv`` (Spearman with patient-bootstrap intervals, per model,
              score, site and metric), ``deciles.csv`` (median GPR 2%/2mm and MAPE per pooled
              score decile), ``checks.csv`` (the acceptance checks against the existing
              EXP-0023 analysis), ``summary.md`` and ``provenance.json``. Exits non-zero,
              after writing the files, if a check fails.
* ``figures`` the two decile trends per model, drawn from ``deciles.csv`` on disk.

A hand-written ``reading.md`` in the output folder is copied into the summary's
``## Reading`` section; the script never writes or removes it.
Logic: :mod:`src.engine_drivers.score_per_model`. CPU only.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Annotated, Dict

import pandas as pd
import typer
from threadpoolctl import threadpool_limits

from src.acquisition.scorer import FULL, DifficultyScorer
from src.active_learning.ensemble.independence import inside_crop_features
from src.datasets.beamlet_h5 import sha256_of
from src.engine_drivers.score_per_model import (
    acceptance_checks,
    correlation_table,
    decile_table,
    model_frames,
    own_scores,
    summary_lines,
)
from src.evaluation.cli import load_yaml_config, merge_config, setup_logging
from src.training.run_dir import _git_info

logger = logging.getLogger("score_per_model")
STAGES = ("tables", "figures")
DEFAULTS = {"n_boot": 500, "seed": 20261125, "threads": 8, "formats": ["png", "pdf"],
            "expected_beamlets": 7449, "expected_patients": 130,
            "score_table": "analysis/score_table/beamlet_score_and_errors.csv",
            "reference_correlation": "analysis/score_correlation.csv",
            "reference_deciles": "analysis/score_deciles.csv"}
INPUT_KEYS = ("score_table", "reference_correlation", "reference_deciles", "member_fits", "features_csv", "scorer")


def _inputs(cfg: dict) -> Dict[str, Path]:
    """Every input file; the ones given relative to the run are resolved against it."""
    run = Path(cfg["run_dir"])
    paths = {k: Path(cfg[k]) for k in INPUT_KEYS}
    for key in ("score_table", "reference_correlation", "reference_deciles"):
        if not paths[key].is_absolute():
            paths[key] = run / paths[key]
    for model, label in cfg["members"].items():
        paths[f"errors_{model}"] = Path(cfg["members_dir"]) / f"{label}_errors.csv"
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise typer.BadParameter(f"missing inputs: {missing}")
    return paths


def stage_tables(cfg: dict, out: Path) -> bool:
    """Write the tables, the summary and the provenance; ``True`` if every check passed."""
    paths = _inputs(cfg)
    labels = {str(k): str(v) for k, v in cfg["members"].items()}
    n_boot, seed = int(cfg["n_boot"]), int(cfg["seed"])
    score_table = pd.read_csv(paths["score_table"], dtype={"sample_id": str})
    features = inside_crop_features(str(paths["features_csv"]))
    deployed = DifficultyScorer.load(paths["scorer"], FULL)
    own = own_scores(features, json.loads(paths["member_fits"].read_text(encoding="utf-8")), deployed, labels)
    errors = {m: pd.read_csv(paths[f"errors_{m}"], dtype={"sample_id": str}) for m in labels}
    frames = model_frames(score_table, errors, own)
    first = next(iter(frames.values()))
    n_patients = int(first["patient_id"].nunique())
    logger.info("population: %d beamlets, %d patients, models %s", len(first), n_patients, list(frames))
    with threadpool_limits(limits=int(cfg["threads"])):
        correlations = correlation_table(frames, n_boot, seed)
    deciles = decile_table(frames)
    checks = acceptance_checks(frames, correlations, deciles, pd.read_csv(paths["reference_correlation"]),
                               pd.read_csv(paths["reference_deciles"]), int(cfg["expected_beamlets"]),
                               int(cfg["expected_patients"]))
    reading_path = out / "reading.md"            # written by hand; read only
    reading = reading_path.read_text(encoding="utf-8") if reading_path.exists() else None
    correlations.to_csv(out / "correlations.csv", index=False)
    deciles.to_csv(out / "deciles.csv", index=False)
    checks.to_csv(out / "checks.csv", index=False)
    (out / "summary.md").write_text(
        "\n".join(summary_lines(correlations, checks, reading, n_patients=n_patients, n_boot=n_boot)) + "\n",
        encoding="utf-8")
    (out / "provenance.json").write_text(json.dumps(
        {"stage": "score_per_model", "created": datetime.now().astimezone().isoformat(timespec="seconds"),
         "git": _git_info(), "n_boot": n_boot, "seed": seed, "members": labels,
         "models": list(frames), "n_beamlets": int(len(first)), "n_patients": n_patients,
         "reading_md_used": reading is not None,
         "inputs": {k: {"path": str(p), "sha256": sha256_of(p)} for k, p in paths.items()}}, indent=1, default=str),
        encoding="utf-8")
    for row in checks.itertuples(index=False):
        logger.info("check %s: %s (value %.3g, tolerance %.3g)", "PASS" if row.passed else "FAIL", row.check,
                    row.value, row.tolerance)
    logger.info("tables: %d correlation rows, %d decile rows -> %s", len(correlations), len(deciles), out)
    return bool(checks["passed"].all())


def stage_figures(cfg: dict, out: Path) -> None:
    """The two decile trends per model, from ``deciles.csv`` on disk."""
    from src.figures.score_per_model import score_decile_trend_figure  # matplotlib only when drawing

    deciles = pd.read_csv(out / "deciles.csv")
    formats = tuple(cfg["formats"])
    n_beamlets = int(deciles.groupby("model")["n"].sum().iloc[0])
    population = (f"Median over the beamlets of each decile of the averaged difficulty score ({n_beamlets} test "
                  "beamlets, the same deciles for every model). C0, C1, X0, U0 and T012 are the five models the "
                  "score was fitted on; ADoTA (EXP-0019) and the pencil beam were not in the fit.")
    score_decile_trend_figure(deciles, "median_gpr_2_2", figure_path=str(out / "gpr_by_score_decile_per_model"),
                              ylabel="Median GPR 2%/2mm, 10% cutoff [%]",
                              title="Gamma pass rate per difficulty-score decile, per model",
                              caption=population + " Global gamma 2%/2mm with a 10% dose cutoff.", formats=formats)
    score_decile_trend_figure(deciles, "median_mape", figure_path=str(out / "mape_by_score_decile_per_model"),
                              ylabel="Median MAPE [%]",
                              title="MAPE per difficulty-score decile, per model", caption=population,
                              formats=formats)
    logger.info("figures -> %s", out)


def main(
    config: Annotated[Path, typer.Option(help="YAML config.")]
    = Path("scripts/active_learning/config_score_per_model.yaml"),
    stages: Annotated[str, typer.Option(help=f"Comma-separated, from {','.join(STAGES)}.")] = "tables,figures",
) -> None:
    chosen = [s.strip() for s in stages.split(",") if s.strip()]
    unknown = sorted(set(chosen) - set(STAGES))
    if unknown:
        raise typer.BadParameter(f"unknown stages {unknown}; known: {STAGES}")
    cfg = merge_config({}, load_yaml_config(config), DEFAULTS)
    out = Path(cfg["run_dir"]) / "analysis" / "score_per_model"
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out, log_filename="score_per_model.log")
    logger.info("score_per_model: config %s, stages %s, output %s", config, chosen, out)
    if "tables" in chosen and not stage_tables(cfg, out):
        logger.error("an acceptance check failed; see %s", out / "checks.csv")
        raise typer.Exit(code=1)
    if "figures" in chosen:
        stage_figures(cfg, out)
    logger.info("done: %s", out)


if __name__ == "__main__":
    typer.run(main)
