"""The pool without the records whose analytic Bragg peak lies outside the crop."""
from __future__ import annotations

import json
from dataclasses import asdict

import pandas as pd
import pytest

from src.active_learning.retrospective.scoring import DifficultyPoolScorer
from src.active_learning.training_loop.eligibility import (
    eligible_ids,
    peak_inside_crop_table,
    write_eligible_ids,
)
from src.active_learning.training_loop.loop import load_run_inputs
from tests.training_loop.test_loop import POOL_IDS, make_config

OUTSIDE = {"pool03", "pool07"}


@pytest.fixture
def two_peaks_outside(monkeypatch):
    """The real scoring path, with two pool records reported as peak-outside-crop."""
    original = DifficultyPoolScorer.score

    def score(self, pool):
        out = original(self, pool)
        out.loc[out["sample_id"].isin(OUTSIDE), "peak_inside_crop"] = False
        return out

    monkeypatch.setattr(DifficultyPoolScorer, "score", score)


def test_the_list_drops_exactly_the_records_with_the_peak_outside(tmp_path, two_peaks_outside):
    cfg = make_config(tmp_path)
    scored = peak_inside_crop_table(cfg, "pool", work_dir=tmp_path)
    assert scored["sample_id"].tolist() == POOL_IDS                 # every record of the file, in file order
    kept = eligible_ids(scored)
    assert kept == [i for i in POOL_IDS if i not in OUTSIDE]

    out = tmp_path / "ids" / "pool_peak_inside_crop_ids.csv"
    record = write_eligible_ids(scored, out, source="pool", h5_path=str(tmp_path / "pool.h5"))
    assert pd.read_csv(out, dtype=str)["sample_id"].tolist() == kept
    assert (record["n_records"], record["n_peak_inside_crop"], record["n_peak_outside_crop"]) == (12, 10, 2)
    assert json.loads(out.with_suffix(".json").read_text())["n_peak_outside_crop"] == 2

    # With the list as the pool's ids_csv, no arm can see a dropped record, and the batch
    # is a share of the eligible pool. The list itself is built without needing the list.
    raw = asdict(cfg)
    raw["pool"] = {**raw["pool"], "ids_csv": str(out)}
    raw["strategy"] = {"name": "random", "batch_fraction": 0.5, "batch_size": None, "params": {}}
    limited = type(cfg).from_dict(raw)
    inputs = load_run_inputs(limited)
    assert inputs.pool["sample_id"].tolist() == kept and inputs.batch == 5
    again = peak_inside_crop_table(limited, "pool", work_dir=tmp_path)
    assert again["sample_id"].tolist() == POOL_IDS


def test_a_record_that_failed_in_the_scoring_path_stops_the_list(tmp_path, monkeypatch):
    original = DifficultyPoolScorer.score

    def score(self, pool):
        out = original(self, pool)
        out["error"] = None
        out.loc[out["sample_id"] == "pool05", "error"] = "boom"
        return out

    monkeypatch.setattr(DifficultyPoolScorer, "score", score)
    with pytest.raises(RuntimeError, match="1 of 12 records"):
        peak_inside_crop_table(make_config(tmp_path), "pool", work_dir=tmp_path)


def test_a_peak_inside_without_a_score_is_refused():
    scored = pd.DataFrame({"sample_id": ["a", "b"], "peak_inside_crop": [True, True],
                           "score": [0.3, float("nan")]})
    with pytest.raises(ValueError, match="1 records have the peak inside the crop but no finite score"):
        eligible_ids(scored)
