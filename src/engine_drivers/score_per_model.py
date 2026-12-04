"""How well does the difficulty score track each model's error, model by model?

The deployed difficulty score (score v2, EXP-0014) equals the mean of five per-model ridge
fits. This module compares, for each of those five models, the averaged ("ensemble") score
and the model's "own" score (its own ridge fit: same features, percentile grids and alpha)
against that model's errors, and the ensemble score against the errors of two engines the
fit never saw (the evaluated ADoTA model and the pencil beam).

Pure logic, no file access:

* :func:`own_scores`        each fit model's own score per beamlet.
* :func:`model_frames`      one validated frame per model on the scored population.
* :func:`correlation_table` Spearman with patient-bootstrap intervals (``univariate``).
* :func:`decile_table`      median GPR 2%/2mm and MAPE per pooled score decile.
* :func:`acceptance_checks` the numbers against the existing EXP-0023 analysis.
* :func:`summary_lines`     the markdown summary, built from the correlation table.

Errors are oriented so that larger is worse (gamma as ``100 - GPR``), which
:class:`src.engine_drivers.importance.Target` does itself.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.acquisition.scorer import FULL, DifficultyScorer
from src.engine_drivers.importance import TARGETS, univariate

FIT_MODELS: Sequence[str] = ("C0", "C1", "X0", "U0", "T012")
ENGINES: Sequence[str] = ("adota", "pba")            # evaluated, not in the score's fit
POOLED = "pooled"
SITES: Sequence[str] = ("thoracic", "abdominal", "pelvic")
ENSEMBLE, OWN = "ensemble", "own"
SCORE_COLUMNS: Mapping[str, str] = {ENSEMBLE: "difficulty_score", OWN: "own_score"}
# Target name in ``importance.TARGETS`` -> metric name in the output tables.
METRICS: Mapping[str, str] = {"fail_2_2": "gpr_2_2_failure", "mape": "mape", "rde": "rde"}
METRIC_LABELS: Mapping[str, str] = {"gpr_2_2_failure": "GPR 2%/2mm failure", "mape": "MAPE", "rde": "RDE"}
ERROR_COLUMNS: Sequence[str] = ("gpr_2pct_2mm_10pct", "mape_pct", "rde_pct")
CORRELATION_COLUMNS: Sequence[str] = ("model", "score", "site", "metric", "spearman", "ci_low", "ci_high",
                                      "n_beamlets")
DECILE_COLUMNS: Sequence[str] = ("model", "decile", "median_gpr_2_2", "median_mape", "n")
# Reference decile target -> column of :func:`decile_table` (the reference stores the median of
# the GPR column under the target ``fail_2_2``).
REFERENCE_DECILE_COLUMNS: Mapping[str, str] = {"fail_2_2": "median_gpr_2_2", "mape": "median_mape"}


def own_scores(features: pd.DataFrame, member_fits: Mapping[str, Mapping], deployed: DifficultyScorer,
               labels: Mapping[str, str]) -> pd.DataFrame:
    """Each fit model's own score per beamlet.

    Args:
        features: Analytic features indexed by ``sample_id``.
        member_fits: ``{label: {"intercept": float, "weights": {feature: weight}}}``.
        deployed: The deployed scorer; only its percentile grids are used.
        labels: ``{model: label}``, the short model name of each fit label.

    Returns:
        A frame indexed like ``features`` with one column per model.
    """
    out = {}
    for model, label in labels.items():
        if label not in member_fits:
            raise ValueError(f"no fit for {model} ({label}); fits: {sorted(member_fits)}")
        fit = member_fits[label]
        scorer = DifficultyScorer(variant=FULL, intercept=float(fit["intercept"]),
                                  weights={k: float(v) for k, v in fit["weights"].items()}, grids=deployed.grids)
        out[model] = scorer.score(features)
    return pd.DataFrame(out, index=features.index.astype(str))


def _aligned(frame: pd.DataFrame, ids: Sequence[str], name: str) -> pd.DataFrame:
    """Rows of ``frame`` (indexed by sample id) in the order of ``ids``; nothing lost, nothing missing."""
    if frame.index.has_duplicates:
        raise ValueError(f"{name}: {int(frame.index.duplicated().sum())} duplicated sample ids")
    missing = pd.Index(ids).difference(frame.index)
    if len(missing):
        raise ValueError(f"{name}: {len(missing)} of {len(ids)} scored beamlets missing, e.g. {list(missing[:3])}")
    out = frame.loc[list(ids)]
    bad = int(out.isna().any(axis=1).sum())
    if bad:
        raise ValueError(f"{name}: {bad} scored beamlets with a NaN value")
    return out


def model_frames(score_table: pd.DataFrame, member_errors: Mapping[str, pd.DataFrame],
                 own: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """One frame per model on the scored population (the beamlets with a difficulty score).

    Every frame holds ``sample_id, patient_id, site, difficulty_score, score_decile``, then
    ``own_score`` (fit models only) and the errors ``gpr_2pct_2mm_10pct, mape_pct, rde_pct``
    (GPR in percent). Joins are by sample id; a model that does not cover every scored
    beamlet, repeats one or has a NaN error raises ``ValueError``.

    Args:
        score_table: ``beamlet_score_and_errors.csv`` with ``sample_id`` read as ``str``.
        member_errors: ``{model: frame}`` with ``sample_id, gpr`` (a fraction), ``mape_pct, rde_pct``.
        own: :func:`own_scores`, indexed by sample id, one column per model of ``member_errors``.
    """
    scored = score_table[score_table["difficulty_score"].notna()]
    if scored["sample_id"].duplicated().any():
        raise ValueError("score table: duplicated sample ids in the scored population")
    base = scored[["sample_id", "patient_id", "site", "difficulty_score", "score_decile"]].set_index("sample_id")
    base = _aligned(base, list(base.index), "score table")
    base["score_decile"] = base["score_decile"].astype(int)
    ids = list(base.index)
    own_rows = _aligned(own, ids, "own scores")
    frames: Dict[str, pd.DataFrame] = {}
    for model, errors in member_errors.items():
        raw = errors.assign(sample_id=errors["sample_id"].astype(str)).set_index("sample_id")
        rows = _aligned(raw[["gpr", "mape_pct", "rde_pct"]], ids, model)
        if rows["gpr"].min() < 0.0 or rows["gpr"].max() > 1.0:
            raise ValueError(f"{model}: gpr is expected as a fraction in [0, 1], got "
                             f"[{rows['gpr'].min():g}, {rows['gpr'].max():g}]")
        frame = base.assign(own_score=own_rows[model], gpr_2pct_2mm_10pct=100.0 * rows["gpr"],
                            mape_pct=rows["mape_pct"], rde_pct=rows["rde_pct"])
        frames[model] = frame.reset_index()
    engine_rows = scored.set_index("sample_id")
    for engine in ENGINES:
        rows = _aligned(engine_rows[[f"{engine}_{c}" for c in ERROR_COLUMNS]], ids, engine)
        rows.columns = list(ERROR_COLUMNS)
        frames[engine] = base.join(rows).reset_index()
    return frames


def _site_panels(frame: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    out = {POOLED: frame}
    out.update({site: frame[frame["site"] == site] for site in SITES})
    return out


def correlation_table(frames: Mapping[str, pd.DataFrame], n_boot: int = 500, seed: int = 20261125) -> pd.DataFrame:
    """Spearman of each score with each error, per model and site, 95% interval from resampling patients.

    The statistics are :func:`src.engine_drivers.importance.univariate`, called per model, per
    site (all rows, then each site with its own patients) and per target, exactly as the
    EXP-0023 analysis called it. Columns: ``model, score, site, metric, spearman, ci_low,
    ci_high, n_beamlets``.
    """
    targets = [t for t in TARGETS if t.name in METRICS]
    rows: List[dict] = []
    for model, frame in frames.items():
        scores = [s for s in (ENSEMBLE, OWN) if SCORE_COLUMNS[s] in frame.columns]
        for site, sub in _site_panels(frame).items():
            patients = sub["patient_id"].to_numpy()
            for target in targets:
                # ``univariate`` sorts by |spearman|, so its rows are read by feature name.
                result = univariate(sub, [SCORE_COLUMNS[s] for s in scores], target, patients, n_boot,
                                    seed).set_index("feature")
                for score in scores:
                    r = result.loc[SCORE_COLUMNS[score]]
                    rows.append({"model": model, "score": score, "site": site, "metric": METRICS[target.name],
                                 "spearman": float(r["spearman"]), "ci_low": float(r["ci_low"]),
                                 "ci_high": float(r["ci_high"]), "n_beamlets": int(len(sub))})
    return pd.DataFrame(rows, columns=list(CORRELATION_COLUMNS))


def decile_table(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Median GPR 2%/2mm (the pass rate, in percent) and median MAPE per pooled score decile.

    The decile is the stored ``score_decile`` of the averaged score, so every model is
    binned on the same beamlets. Columns: ``model, decile, median_gpr_2_2, median_mape, n``.
    """
    parts = []
    for model, frame in frames.items():
        table = frame.groupby("score_decile").agg(median_gpr_2_2=("gpr_2pct_2mm_10pct", "median"),
                                                  median_mape=("mape_pct", "median"),
                                                  n=("sample_id", "size")).reset_index()
        parts.append(table.rename(columns={"score_decile": "decile"}).assign(model=model))
    return pd.concat(parts, ignore_index=True)[list(DECILE_COLUMNS)]


def _check(name: str, value: float, tolerance: float, passed: bool) -> dict:
    return {"check": name, "value": float(value), "tolerance": float(tolerance), "passed": bool(passed)}


def _max_difference(merged: pd.DataFrame, pairs: Sequence[tuple], expected_rows: int) -> tuple:
    """``(max |difference|, complete)`` over the column pairs; incomplete if a row or a value is missing."""
    diffs = np.concatenate([(merged[a] - merged[b]).abs().to_numpy(dtype=float) for a, b in pairs])
    complete = len(merged) == expected_rows and not np.isnan(diffs).any()
    return (float(np.nanmax(diffs)) if np.isfinite(diffs).any() else float("nan")), complete


def acceptance_checks(frames: Mapping[str, pd.DataFrame], correlations: pd.DataFrame, deciles: pd.DataFrame,
                      reference_correlation: pd.DataFrame, reference_deciles: pd.DataFrame,
                      expected_beamlets: int = 7449, expected_patients: int = 130,
                      tolerance: float = 1e-9) -> pd.DataFrame:
    """The checks a run must pass; one row each, columns ``check, value, tolerance, passed``.

    ``value`` is a deviation that must not exceed ``tolerance``, except for the two rounded
    correlations of check e, where it is the rounded value and must equal the expected one.

    Args:
        frames: :func:`model_frames`.
        correlations: :func:`correlation_table`.
        deciles: :func:`decile_table`.
        reference_correlation: The run's ``analysis/score_correlation.csv``.
        reference_deciles: The run's ``analysis/score_deciles.csv``.
    """
    checks: List[dict] = []
    # a. the population is the same for every model.
    first = next(iter(frames.values()))
    ids = set(first["sample_id"])
    worst_n = max(abs(len(f) - expected_beamlets) for f in frames.values())
    checks.append(_check(f"a. beamlets per model: max deviation from {expected_beamlets}", worst_n, 0, worst_n == 0))
    differing = sum(set(f["sample_id"]) != ids or f["sample_id"].duplicated().any() for f in frames.values())
    checks.append(_check("a. models whose beamlet ids differ from the scored population", differing, 0,
                         differing == 0))
    n_patients = int(first["patient_id"].nunique())
    checks.append(_check(f"a. patients in the population: deviation from {expected_patients}",
                         abs(n_patients - expected_patients), 0, n_patients == expected_patients))
    # b. the own scores average to the deployed score, joined by sample id.
    members = [m for m, f in frames.items() if "own_score" in f.columns]
    own = pd.concat([frames[m].set_index("sample_id")["own_score"].rename(m) for m in members], axis=1)
    gap = float((own.mean(axis=1) - first.set_index("sample_id")["difficulty_score"]).abs().max())
    checks.append(_check(f"b. max |mean of the {len(members)} own scores - difficulty_score|", gap, 1e-6,
                         len(members) == len(FIT_MODELS) and gap < 1e-6))
    # c. the existing correlations of the two evaluated engines are reproduced.
    ref = reference_correlation[(reference_correlation["feature"] == "difficulty_score")
                                & reference_correlation["target"].isin(list(METRICS))]
    ref = ref.assign(site=ref["panel"].replace({"all": POOLED}), metric=ref["target"].map(METRICS))
    ensemble = correlations[correlations["score"] == ENSEMBLE]
    for engine in ENGINES:
        merged = ref[ref["engine"] == engine].merge(ensemble[ensemble["model"] == engine], on=["site", "metric"],
                                                    how="left", suffixes=("_ref", ""), validate="one_to_one")
        n_rows = (1 + len(SITES)) * len(METRICS)
        worst, complete = _max_difference(merged, [(c, f"{c}_ref") for c in ("spearman", "ci_low", "ci_high")],
                                          n_rows)
        checks.append(_check(f"c. {engine}: max |difference| to score_correlation.csv over {n_rows} rows "
                             f"(spearman, ci_low, ci_high; {len(merged)} rows matched)", worst, tolerance,
                             complete and worst < tolerance))
    # d. the existing pooled decile medians of the two evaluated engines are reproduced.
    ref_dec = reference_deciles[(reference_deciles["panel"] == "all")
                                & reference_deciles["target"].isin(list(REFERENCE_DECILE_COLUMNS))]
    for engine in ENGINES:
        mine = deciles[deciles["model"] == engine].melt(id_vars=["decile", "n"],
                                                        value_vars=list(REFERENCE_DECILE_COLUMNS.values()),
                                                        var_name="column", value_name="median")
        theirs = ref_dec[ref_dec["engine"] == engine]
        theirs = theirs.assign(column=theirs["target"].map(REFERENCE_DECILE_COLUMNS))
        merged = theirs.merge(mine, on=["decile", "column"], how="left", suffixes=("_ref", ""),
                              validate="one_to_one")
        n_rows = 10 * len(REFERENCE_DECILE_COLUMNS)
        worst, complete = _max_difference(merged, [("median", "median_ref"), ("n", "n_ref")], n_rows)
        checks.append(_check(f"d. {engine}: max |difference| to score_deciles.csv over {n_rows} rows "
                             f"(median, n; {len(merged)} rows matched)", worst, tolerance,
                             complete and worst < tolerance))
    # e. the two headline numbers of the EXP-0023 record.
    pooled = ensemble[(ensemble["model"] == "adota") & (ensemble["site"] == POOLED)].set_index("metric")["spearman"]
    for metric, expected in (("gpr_2_2_failure", 0.36), ("rde", 0.90)):
        value = round(float(pooled.get(metric, np.nan)), 2)
        checks.append(_check(f"e. pooled adota ensemble Spearman, {metric}, rounded (expected {expected:.2f})",
                             value, 0, value == expected))
    return pd.DataFrame(checks, columns=["check", "value", "tolerance", "passed"])


def _cell(table: pd.DataFrame, model: str, score: str, metric: str) -> str:
    key = (model, score, metric)
    if key not in table.index:
        return "n/a"
    r = table.loc[key]
    return f"{r['spearman']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"


def _site_table(correlations: pd.DataFrame, site: str) -> List[str]:
    sub = correlations[correlations["site"] == site]
    table = sub.set_index(["model", "score", "metric"])
    metrics = [m for m in METRICS.values() if m in set(sub["metric"])]
    head = ["model"] + [f"{METRIC_LABELS[m]}: {s}" for m in metrics for s in (ENSEMBLE, OWN)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for model in sub["model"].drop_duplicates():
        cells = [_cell(table, model, s, m) for m in metrics for s in (ENSEMBLE, OWN)]
        lines.append("| " + " | ".join([model] + cells) + " |")
    return lines


def summary_lines(correlations: pd.DataFrame, checks: pd.DataFrame, reading: Optional[str] = None,
                  n_patients: Optional[int] = None, n_boot: Optional[int] = None) -> List[str]:
    """The markdown summary. Every correlation in it is read from ``correlations``.

    Args:
        correlations: :func:`correlation_table`.
        checks: :func:`acceptance_checks`.
        reading: Hand-written interpretation, added verbatim as ``## Reading`` when given.
        n_patients: Patients in the population, as measured by the caller, for the header.
        n_boot: Patient resamples behind the intervals, for the header.
    """
    pooled = correlations[correlations["site"] == POOLED]
    n = int(pooled["n_beamlets"].iloc[0])
    models = list(correlations["model"].drop_duplicates())
    with_own = [m for m in models if ((correlations["model"] == m) & (correlations["score"] == OWN)).any()]
    without = [m for m in models if m not in with_own]
    population = f"{n} beamlets" + (f", {n_patients} patients" if n_patients is not None else "")
    resamples = f"{n_boot} patient resamples" if n_boot is not None else "resampling patients"
    lines = ["# Difficulty score against each model's error (generated)", "",
             f"Population: {population} (the scored test beamlets, analytic peak inside the crop). "
             "Spearman correlation of the score with the error; positive means the score is higher where the "
             f"error is worse. 95% intervals from {resamples}. GPR enters as the failing share, 100 - GPR, at "
             "2%/2mm with a 10% dose cutoff.", "",
             f"Scores: `ensemble` is the deployed difficulty score, the mean of the {len(with_own)} per-model "
             f"ridge fits ({', '.join(with_own)}). `own` is that model's own ridge fit: same features, percentile "
             f"grids and alpha. {' and '.join(without)} have no own score because they were not in the fit."
             if without else
             f"Scores: `ensemble` is the deployed difficulty score; `own` is that model's own ridge fit "
             f"({', '.join(with_own)}): same features, percentile grids and alpha.", "",
             f"## Table 1. Pooled ({n} beamlets)", ""]
    lines += _site_table(correlations, POOLED)
    lines += ["", "## Table 2. Per site", ""]
    for site in [s for s in correlations["site"].drop_duplicates() if s != POOLED]:
        n_site = int(correlations.loc[correlations["site"] == site, "n_beamlets"].iloc[0])
        lines += [f"### {site} ({n_site} beamlets)", ""] + _site_table(correlations, site) + [""]
    if reading:
        lines += ["## Reading", "", reading.strip(), ""]
    lines += ["## Checks", ""]
    for row in checks.itertuples(index=False):
        lines.append(f"- {'PASS' if row.passed else 'FAIL'}: {row.check} (value {row.value:.3g}, "
                     f"tolerance {row.tolerance:.3g})")
    failed = int((~checks["passed"].astype(bool)).sum())
    verdict = " SOME CHECKS FAILED." if failed else ""
    lines += ["", f"{len(checks) - failed} of {len(checks)} checks passed.{verdict}"]
    return lines


__all__ = ["ENGINES", "FIT_MODELS", "acceptance_checks", "correlation_table", "decile_table", "model_frames",
           "own_scores", "summary_lines"]
