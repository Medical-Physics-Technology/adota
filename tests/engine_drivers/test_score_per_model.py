"""Synthetic, CPU-only tests for :mod:`src.engine_drivers.score_per_model`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.acquisition.scorer import FULL, DifficultyScorer, percentile_grids
from src.engine_drivers.score_per_model import (
    ENGINES,
    FIT_MODELS,
    acceptance_checks,
    correlation_table,
    decile_table,
    model_frames,
    own_scores,
    summary_lines,
)

LABELS = {m: f"{m}_label" for m in FIT_MODELS}
FEATURES = ["f1", "f2", "f3"]
N, N_UNSCORED, N_PATIENTS = 360, 12, 18


def _inputs(seed: int = 0):
    """A score table (some beamlets unscored), member errors, features and member fits whose
    mean is the deployed scorer, as the real inputs are."""
    rng = np.random.default_rng(seed)
    ids = [f"b{i:04d}" for i in range(N + N_UNSCORED)]
    features = pd.DataFrame(rng.normal(size=(N, len(FEATURES))), columns=FEATURES, index=ids[:N])
    weights = {m: dict(zip(FEATURES, rng.normal(size=len(FEATURES)))) for m in FIT_MODELS}
    intercepts = {m: float(rng.normal()) for m in FIT_MODELS}
    fits = {LABELS[m]: {"intercept": intercepts[m], "weights": weights[m]} for m in FIT_MODELS}
    deployed = DifficultyScorer(
        variant=FULL, intercept=float(np.mean(list(intercepts.values()))),
        weights={f: float(np.mean([weights[m][f] for m in FIT_MODELS])) for f in FEATURES},
        grids=percentile_grids(features, FEATURES))
    score = pd.Series(np.nan, index=ids)
    score.iloc[:N] = deployed.score(features)
    decile = pd.Series(np.nan, index=ids)
    decile.iloc[:N] = np.ceil(score.iloc[:N].rank(method="first") * 10 / N)
    table = pd.DataFrame({
        "sample_id": ids, "patient_id": [f"p{i % N_PATIENTS:02d}" for i in range(len(ids))],
        "site": [("thoracic", "abdominal", "pelvic")[i % 3] for i in range(len(ids))],
        "difficulty_score": score.to_numpy(), "score_decile": decile.to_numpy()})
    hard = score.fillna(0.0).to_numpy()
    for engine in ENGINES:
        table[f"{engine}_gpr_2pct_2mm_10pct"] = np.clip(97 - 2 * hard + rng.normal(0, 2, len(ids)), 0, 100)
        table[f"{engine}_mape_pct"] = np.abs(6 + hard + rng.normal(0, 1, len(ids)))
        table[f"{engine}_rde_pct"] = np.abs(0.2 + 0.1 * hard + rng.normal(0, 0.02, len(ids)))
    own = own_scores(features, fits, deployed, LABELS)
    errors = {}
    for m in FIT_MODELS:
        own_all = pd.Series(0.0, index=ids)
        own_all.iloc[:N] = own[m].to_numpy()
        errors[m] = pd.DataFrame({
            "sample_id": ids,
            "gpr": np.clip(0.95 - 0.02 * own_all.to_numpy() + rng.normal(0, 0.02, len(ids)), 0, 1),
            "mape_pct": np.abs(8 + own_all.to_numpy() + rng.normal(0, 1, len(ids))),
            "rde_pct": np.abs(0.3 + 0.1 * own_all.to_numpy() + rng.normal(0, 0.02, len(ids)))})
    return table, errors, features, fits, deployed, own


def test_own_scores_average_to_the_deployed_score():
    table, _, features, fits, deployed, own = _inputs()
    assert list(own.columns) == list(FIT_MODELS) and len(own) == N
    assert np.abs(own.mean(axis=1).to_numpy() - deployed.score(features)).max() < 1e-12
    with pytest.raises(ValueError, match="no fit for C0"):
        own_scores(features, {k: v for k, v in fits.items() if k != "C0_label"}, deployed, LABELS)


def test_model_frames_cover_exactly_the_scored_beamlets():
    table, errors, _, _, _, own = _inputs()
    frames = model_frames(table, errors, own)
    assert list(frames) == list(FIT_MODELS) + list(ENGINES)
    ids = table.loc[table["difficulty_score"].notna(), "sample_id"].tolist()
    for model, frame in frames.items():
        assert frame["sample_id"].tolist() == ids                   # nothing lost, nothing added
        assert ("own_score" in frame.columns) == (model in FIT_MODELS)
        assert frame[["gpr_2pct_2mm_10pct", "mape_pct", "rde_pct"]].notna().all().all()
    c0 = errors["C0"].set_index("sample_id").loc[ids, "gpr"].to_numpy()
    assert np.allclose(frames["C0"]["gpr_2pct_2mm_10pct"], 100.0 * c0)   # a fraction becomes percent


def test_model_frames_refuse_gaps_nans_and_a_gpr_in_percent():
    table, errors, _, _, _, own = _inputs()
    with pytest.raises(ValueError, match="C1: 1 of 360 scored beamlets missing"):
        model_frames(table, {**errors, "C1": errors["C1"].iloc[1:]}, own)
    broken = errors["X0"].copy()
    broken.loc[3, "rde_pct"] = np.nan
    with pytest.raises(ValueError, match="X0: 1 scored beamlets with a NaN value"):
        model_frames(table, {**errors, "X0": broken}, own)
    with pytest.raises(ValueError, match="U0: gpr is expected as a fraction"):
        model_frames(table, {**errors, "U0": errors["U0"].assign(gpr=errors["U0"]["gpr"] * 100)}, own)
    with pytest.raises(ValueError, match="duplicated sample ids"):
        model_frames(table, {**errors, "T012": pd.concat([errors["T012"], errors["T012"].iloc[:1]])}, own)


def test_tables_have_the_agreed_shape_and_the_right_numbers():
    table, errors, _, _, _, own = _inputs()
    frames = model_frames(table, errors, own)
    corr = correlation_table(frames, n_boot=20, seed=1)
    assert list(corr.columns) == ["model", "score", "site", "metric", "spearman", "ci_low", "ci_high",
                                  "n_beamlets"]
    assert len(corr) == 5 * 2 * 4 * 3 + 2 * 1 * 4 * 3               # fit models have two scores, engines one
    assert set(corr["site"]) == {"pooled", "thoracic", "abdominal", "pelvic"}
    assert set(corr["metric"]) == {"gpr_2_2_failure", "mape", "rde"}
    assert set(corr.loc[corr["model"].isin(ENGINES), "score"]) == {"ensemble"}
    assert (corr["ci_low"] <= corr["ci_high"]).all()
    # One cell against scipy, in the failure orientation (100 - GPR).
    frame = frames["C0"]
    expected = spearmanr(frame["own_score"], 100.0 - frame["gpr_2pct_2mm_10pct"]).statistic
    cell = corr[(corr["model"] == "C0") & (corr["score"] == "own") & (corr["site"] == "pooled")
                & (corr["metric"] == "gpr_2_2_failure")].iloc[0]
    assert cell["spearman"] == pytest.approx(expected, abs=1e-12) and cell["n_beamlets"] == N
    assert cell["spearman"] > 0.1                                    # the error was built from the own score

    deciles = decile_table(frames)
    assert list(deciles.columns) == ["model", "decile", "median_gpr_2_2", "median_mape", "n"]
    assert len(deciles) == 7 * 10 and deciles.groupby("model")["n"].sum().eq(N).all()
    first = frames["adota"][frames["adota"]["score_decile"] == 1]
    row = deciles[(deciles["model"] == "adota") & (deciles["decile"] == 1)].iloc[0]
    assert row["median_gpr_2_2"] == first["gpr_2pct_2mm_10pct"].median()     # the pass rate, not the failure


def _references(corr: pd.DataFrame, deciles: pd.DataFrame):
    """The existing analysis' two tables, rebuilt from our own numbers for the two engines."""
    back = {"gpr_2_2_failure": "fail_2_2", "mape": "mape", "rde": "rde"}
    ref = corr[corr["model"].isin(ENGINES)]
    ref_corr = pd.DataFrame({"engine": ref["model"], "panel": ref["site"].replace({"pooled": "all"}),
                             "feature": "difficulty_score", "spearman": ref["spearman"], "ci_low": ref["ci_low"],
                             "ci_high": ref["ci_high"], "target": ref["metric"].map(back)})
    dec = deciles[deciles["model"].isin(ENGINES)]
    ref_dec = pd.concat([
        pd.DataFrame({"decile": dec["decile"], "n": dec["n"], "median": dec[column], "target": target,
                      "engine": dec["model"], "panel": "all"})
        for target, column in (("fail_2_2", "median_gpr_2_2"), ("mape", "median_mape"))], ignore_index=True)
    return ref_corr, ref_dec


def test_acceptance_checks_pass_on_matching_references_and_catch_a_drift():
    table, errors, _, _, _, own = _inputs()
    frames = model_frames(table, errors, own)
    corr, deciles = correlation_table(frames, n_boot=20, seed=1), decile_table(frames)
    ref_corr, ref_dec = _references(corr, deciles)
    checks = acceptance_checks(frames, corr, deciles, ref_corr, ref_dec, expected_beamlets=N,
                               expected_patients=N_PATIENTS)
    assert list(checks.columns) == ["check", "value", "tolerance", "passed"]
    by_letter = checks.assign(letter=checks["check"].str[0]).groupby("letter")["passed"].all()
    assert by_letter[["a", "b", "c", "d"]].all()                    # e is specific to the real EXP-0023 values

    drifted = ref_corr.copy()
    drifted.iloc[0, drifted.columns.get_loc("spearman")] += 0.01
    again = acceptance_checks(frames, corr, deciles, drifted, ref_dec, expected_beamlets=N,
                              expected_patients=N_PATIENTS)
    assert not again[again["check"].str.startswith("c.")]["passed"].all()
    fewer = acceptance_checks(frames, corr, deciles, ref_corr.iloc[1:], ref_dec, expected_beamlets=N,
                              expected_patients=N_PATIENTS)
    assert not fewer[fewer["check"].str.startswith("c.")]["passed"].all()      # a missing reference row fails
    wrong_n = acceptance_checks(frames, corr, deciles, ref_corr, ref_dec, expected_beamlets=N + 1,
                                expected_patients=N_PATIENTS)
    assert not wrong_n[wrong_n["check"].str.startswith("a. beamlets")]["passed"].all()


def test_summary_is_built_from_the_correlation_table():
    table, errors, _, _, _, own = _inputs()
    frames = model_frames(table, errors, own)
    corr, deciles = correlation_table(frames, n_boot=20, seed=1), decile_table(frames)
    checks = acceptance_checks(frames, corr, deciles, *_references(corr, deciles), expected_beamlets=N,
                               expected_patients=N_PATIENTS)
    text = "\n".join(summary_lines(corr, checks, "A hand-written sentence.", n_patients=N_PATIENTS, n_boot=20))
    assert f"Population: {N} beamlets, {N_PATIENTS} patients" in text and "20 patient resamples" in text
    assert "## Reading\n\nA hand-written sentence." in text and "### pelvic (120 beamlets)" in text
    cell = corr[(corr["model"] == "pba") & (corr["site"] == "pooled") & (corr["metric"] == "rde")].iloc[0]
    row = next(line for line in text.splitlines() if line.startswith("| pba |"))
    assert f"{cell['spearman']:+.2f} [{cell['ci_low']:+.2f}, {cell['ci_high']:+.2f}]" in row and "n/a" in row
    assert "## Reading" not in "\n".join(summary_lines(corr, checks))
