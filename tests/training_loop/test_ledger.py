"""The acquisition ledger: what it writes, that a new object on the same run
directory answers the same questions, and that the label-provider seam is open
for a provider that returns beamlet directories instead of HDF5 records."""
from __future__ import annotations

import json
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from src.active_learning.training_loop.interfaces import (
    LABEL_PROVIDERS,
    CycleContext,
    DirRecords,
    H5Records,
    LabelledBatch,
)
from src.active_learning.training_loop.ledger import Ledger, records_from_json, records_to_json

from .conftest import make_context

POOL_H5 = "/data/pool.h5"


def candidates_table(ids, scores) -> pd.DataFrame:
    n = len(ids)
    return pd.DataFrame({
        "sample_id": list(ids), "score": list(scores), "energy_mev": np.linspace(80.0, 200.0, n),
        "pool_patient_id": [f"P{i % 2:03d}" for i in range(n)], "pool_anatomy": ["thoracic"] * n,
        "gantry_deg": np.linspace(0.0, 270.0, n), "peak_inside_crop": [True] * n,
        "wepl_mean": np.arange(n, dtype=float)})          # a diagnostic the ledger does not copy


def h5_batch(ids, seconds=None, cost_source="recorded", n_requested=None, source="pool") -> LabelledBatch:
    ids = list(ids)
    seconds = [np.nan] * len(ids) if seconds is None else list(seconds)
    costs = pd.DataFrame({"sample_id": ids, "mc_seconds": seconds, "cost_source": [cost_source] * len(ids)})
    return LabelledBatch(records=[H5Records(source=source, h5_path=POOL_H5, ids=tuple(ids))],
                         labelled_ids=ids, costs=costs,
                         n_requested=len(ids) if n_requested is None else n_requested,
                         info={"provider": "test"})


# ── Records to and from JSON ────────────────────────────────────────────────


def test_records_round_trip_through_json():
    records = [H5Records(source="pool", h5_path=POOL_H5, ids=("0012", "a")),
               DirRecords(source="mc", entries=(("/scratch/run/b0", "beamlet_0"), ("/scratch/run/b1", "beamlet_1")),
                          ids=("x", "y")),
               H5Records(source="pool", h5_path=POOL_H5, ids=())]
    raw = records_to_json(records)
    assert [item["kind"] for item in raw] == ["h5", "dir", "h5"]
    restored = records_from_json(json.loads(json.dumps(raw)))
    assert restored == records
    assert isinstance(restored[1].entries[0], tuple) and isinstance(restored[0].ids, tuple)


def test_unknown_record_kinds_are_refused():
    with pytest.raises(TypeError, match="not a training record"):
        records_to_json([{"source": "pool"}])
    with pytest.raises(ValueError, match="unknown record kind"):
        records_from_json([{"kind": "zarr", "source": "pool", "ids": []}])
    with pytest.raises(ValueError, match="entries"):
        records_to_json([DirRecords(source="mc", entries=(("/d", "s"),), ids=("x", "y"))])


# ── Writing a cycle ─────────────────────────────────────────────────────────


def test_record_cycle_writes_one_row_per_labelled_id(tmp_path):
    ledger = Ledger(tmp_path)
    table = candidates_table(["a", "b", "c", "d", "e"], [0.2, 0.9, np.nan, 0.5, 0.9])
    rows = ledger.record_cycle(1, "score_topk", table, ["b", "e", "d"],
                               h5_batch(["b", "e", "d"], seconds=[9.0, 8.0, np.nan]))
    assert list(rows.columns) == ["cycle", "sample_id", "source", "strategy", "score", "rank_in_candidates",
                                  "n_candidates", "mc_seconds", "cost_source", "energy_mev", "pool_anatomy",
                                  "pool_patient_id", "gantry_deg", "peak_inside_crop"]
    assert rows["sample_id"].tolist() == ["b", "e", "d"]
    assert rows["cycle"].tolist() == [1, 1, 1] and rows["strategy"].tolist() == ["score_topk"] * 3
    assert rows["source"].tolist() == ["pool"] * 3 and rows["n_candidates"].tolist() == [5, 5, 5]
    assert rows["score"].tolist() == [0.9, 0.9, 0.5]
    assert rows["rank_in_candidates"].tolist() == [1.0, 1.0, 3.0]        # ties share the better rank
    assert rows["pool_patient_id"].tolist() == ["P001", "P000", "P001"]
    assert rows["energy_mev"].tolist() == [110.0, 200.0, 170.0]
    assert (tmp_path / "ledger" / "acquisitions.csv").exists()
    entry = json.loads((tmp_path / "ledger" / "cycle_01_records.json").read_text())
    assert entry["labelled_ids"] == ["b", "e", "d"] and entry["selected_ids"] == ["b", "e", "d"]
    assert entry["records"] == [{"kind": "h5", "source": "pool", "h5_path": POOL_H5, "ids": ["b", "e", "d"]}]
    pd.testing.assert_frame_equal(ledger.acquisitions(), rows, check_dtype=False)


def test_a_nan_score_has_no_rank(tmp_path):
    ledger = Ledger(tmp_path)
    table = candidates_table(["a", "b", "c"], [0.2, np.nan, 0.7])
    rows = ledger.record_cycle(1, "random", table, ["b", "a"], h5_batch(["b", "a"]))
    assert np.isnan(rows.loc[0, "score"]) and np.isnan(rows.loc[0, "rank_in_candidates"])
    assert rows.loc[1, "rank_in_candidates"] == 2.0
    unscored = ledger.record_cycle(2, "random", table.drop(columns="score"), ["c"], h5_batch(["c"]))
    assert unscored["score"].isna().all() and unscored["rank_in_candidates"].isna().all()


def test_recording_a_cycle_twice_is_an_error(tmp_path):
    ledger = Ledger(tmp_path)
    table = candidates_table(["a", "b", "c"], [0.1, 0.2, 0.3])
    ledger.record_cycle(1, "score_topk", table, ["c"], h5_batch(["c"]))
    with pytest.raises(ValueError, match="already in the ledger"):
        ledger.record_cycle(1, "score_topk", table, ["b"], h5_batch(["b"]))
    with pytest.raises(ValueError, match="already in the ledger"):
        Ledger(tmp_path).record_cycle(1, "score_topk", table, ["b"], h5_batch(["b"]))
    assert ledger.acquired_ids(1) == ["c"]


def test_acquiring_a_record_twice_is_an_error(tmp_path):
    ledger = Ledger(tmp_path)
    table = candidates_table(["a", "b", "c"], [0.1, 0.2, 0.3])
    ledger.record_cycle(1, "score_topk", table, ["c"], h5_batch(["c"]))
    with pytest.raises(ValueError, match="already acquired"):
        ledger.record_cycle(2, "score_topk", table, ["c", "b"], h5_batch(["c", "b"]))
    assert not ledger.has_cycle(2)


@pytest.mark.parametrize("selected, labelled, record_ids, message", [
    (["a"], ["a", "b"], ["a", "b"], "not selected"),
    (["a", "zz"], ["a", "zz"], ["a", "zz"], "not among the candidates"),
    (["a", "b"], ["a", "b"], ["a"], "same set"),
    (["a", "b"], ["a", "a"], ["a"], "twice"),
])
def test_an_inconsistent_batch_is_refused(tmp_path, selected, labelled, record_ids, message):
    batch = h5_batch(record_ids)
    batch.labelled_ids = labelled
    with pytest.raises(ValueError, match=message):
        Ledger(tmp_path).record_cycle(1, "score_topk", candidates_table(["a", "b", "c"], [0.1, 0.2, 0.3]),
                                      selected, batch)
    assert not Ledger(tmp_path).has_cycle(1)


def test_cycles_are_numbered_from_one(tmp_path):
    with pytest.raises(ValueError, match="numbered from 1"):
        Ledger(tmp_path).record_cycle(0, "random", candidates_table(["a"], [0.1]), ["a"], h5_batch(["a"]))


def test_fewer_labelled_than_selected_is_recorded_as_such(tmp_path):
    ledger = Ledger(tmp_path)
    table = candidates_table(["a", "b", "c"], [0.1, 0.2, 0.3])
    rows = ledger.record_cycle(1, "score_topk", table, ["c", "b"], h5_batch(["c"], n_requested=2))
    assert rows["sample_id"].tolist() == ["c"]
    entry = json.loads(ledger.records_path(1).read_text())
    assert entry["selected_ids"] == ["c", "b"] and entry["labelled_ids"] == ["c"]
    assert entry["n_requested"] == 2 and entry["n_labelled"] == 1
    assert ledger.acquired_ids(1) == ["c"]


def test_a_batch_without_cost_rows_books_no_cost(tmp_path):
    ledger = Ledger(tmp_path)
    batch = h5_batch(["a"])
    batch.costs = pd.DataFrame(columns=["sample_id", "mc_seconds", "cost_source"])
    rows = ledger.record_cycle(1, "random", candidates_table(["a", "b"], [0.1, 0.2]), ["a"], batch)
    assert np.isnan(rows.loc[0, "mc_seconds"]) and rows.loc[0, "cost_source"] == "none"
    assert ledger.cumulative_mc_seconds(1) == 0.0


# ── Reading it back ─────────────────────────────────────────────────────────


def three_cycles(run_dir) -> Ledger:
    ledger = Ledger(run_dir)
    ids = ["0012", "0013", "a", "b", "c", "d", "e", "f"]
    table = candidates_table(ids, np.linspace(0.1, 0.8, len(ids)))
    ledger.record_cycle(1, "score_topk", table, ["f", "e"], h5_batch(["f", "e"], seconds=[10.0, 11.0]))
    ledger.record_cycle(2, "score_topk", table.iloc[:6], ["d", "0012"],
                        h5_batch(["d", "0012"], seconds=[np.nan, 5.5]))
    ledger.record_cycle(3, "score_topk", table.iloc[1:5].drop(columns=["gantry_deg"]), ["c"],
                        h5_batch(["c"], seconds=[2.0], cost_source="estimated"))
    return ledger


def test_queries_by_cycle(tmp_path):
    ledger = three_cycles(tmp_path)
    assert [ledger.has_cycle(c) for c in (1, 2, 3, 4)] == [True, True, True, False]
    assert ledger.acquired_ids(0) == [] and ledger.acquired_records(0) == []
    assert ledger.acquired_ids(1) == ["f", "e"]
    assert ledger.acquired_ids(3) == ["f", "e", "d", "0012", "c"]
    assert ledger.acquired_records(2) == [H5Records("pool", POOL_H5, ("f", "e")),
                                          H5Records("pool", POOL_H5, ("d", "0012"))]
    assert ledger.cumulative_mc_seconds(0) == 0.0
    assert ledger.cumulative_mc_seconds(1) == 21.0
    assert ledger.cumulative_mc_seconds(2) == 26.5                # the NaN of "d" is left out
    assert ledger.cumulative_mc_seconds(3) == 28.5
    with pytest.raises(ValueError, match="cycle 4 is not in the ledger"):
        ledger.acquired_records(4)
    table = ledger.acquisitions()
    assert table["cycle"].tolist() == [1, 1, 2, 2, 3]
    assert table["n_candidates"].tolist() == [8, 8, 6, 6, 4]
    assert table["cost_source"].tolist() == ["recorded"] * 4 + ["estimated"]
    assert np.isnan(table.loc[4, "gantry_deg"])                   # cycle 3 had no such column
    assert table.loc[3, "rank_in_candidates"] == 6.0


def test_a_new_ledger_on_the_same_run_directory_answers_the_same(tmp_path):
    written = three_cycles(tmp_path)
    reloaded = Ledger(tmp_path)
    assert reloaded.acquired_ids(3) == written.acquired_ids(3) == ["f", "e", "d", "0012", "c"]
    assert reloaded.acquired_records(3) == written.acquired_records(3)
    assert reloaded.cumulative_mc_seconds(3) == 28.5
    assert [reloaded.has_cycle(c) for c in (1, 2, 3, 4)] == [True, True, True, False]
    table = reloaded.acquisitions()
    assert table["sample_id"].tolist() == ["f", "e", "d", "0012", "c"]     # "0012" is still text
    assert table["pool_patient_id"].tolist() == ["P001", "P000", "P001", "P000", "P000"]
    pd.testing.assert_frame_equal(table, written.acquisitions())
    # ... and carries on where the first one stopped.
    more = candidates_table(["a", "b"], [0.3, 0.4])
    reloaded.record_cycle(4, "score_topk", more, ["b"], h5_batch(["b"], seconds=[1.5]))
    assert written.acquired_ids(4)[-1] == "b" and written.cumulative_mc_seconds(4) == 30.0


def test_an_empty_ledger_answers_without_files(tmp_path):
    ledger = Ledger(tmp_path)
    assert not ledger.has_cycle(1)
    assert ledger.acquired_ids(0) == [] and ledger.cumulative_mc_seconds(5) == 0.0
    assert ledger.acquisitions().empty and "sample_id" in ledger.acquisitions().columns
    assert not (tmp_path / "ledger").exists()                     # reading creates nothing


def test_a_cycle_interrupted_before_its_commit_is_recorded_again(tmp_path):
    ledger = three_cycles(tmp_path)
    # A crash between the two writes of cycle 3: its rows are in the CSV, its JSON is not.
    ledger.records_path(3).unlink()
    reloaded = Ledger(tmp_path)
    assert not reloaded.has_cycle(3)
    assert reloaded.acquisitions()["cycle"].tolist() == [1, 1, 2, 2]
    assert reloaded.acquired_ids(2) == ["f", "e", "d", "0012"]
    assert reloaded.cumulative_mc_seconds(3) == 26.5
    table = candidates_table(["a", "b", "c"], [0.3, 0.9, 0.4])
    reloaded.record_cycle(3, "score_topk", table, ["b"], h5_batch(["b"], seconds=[4.0]))
    assert reloaded.acquisitions()["sample_id"].tolist() == ["f", "e", "d", "0012", "b"]
    assert reloaded.cumulative_mc_seconds(3) == 30.5


# ── The label-provider seam ─────────────────────────────────────────────────


@LABEL_PROVIDERS.register("test_ledger_fake_monte_carlo")
class FakeMonteCarloProvider:
    """Stands in for a provider that runs the engine inside the loop: it "simulates"
    the selection into beamlet directories, rejects one beamlet in QA, and reports
    what it measured. It is registered under a name of its own and built through
    the registry, exactly as a real one will be."""

    name = "test_ledger_fake_monte_carlo"

    def __init__(self, seconds_per_beamlet: float = 30.0, reject: str = ""):
        self.seconds_per_beamlet = float(seconds_per_beamlet)
        self.reject = reject

    def label(self, selected: pd.DataFrame, context: CycleContext) -> LabelledBatch:
        requested = selected["sample_id"].astype(str).tolist()
        accepted = [i for i in requested if i != self.reject]
        out_dir = context.cycle_dir / "mc"
        entries = tuple((str(out_dir / sample_id), "beamlet") for sample_id in accepted)
        costs = pd.DataFrame({"sample_id": accepted, "mc_seconds": self.seconds_per_beamlet,
                              "cost_source": "recorded"})
        return LabelledBatch(records=[DirRecords(source="mc_in_loop", entries=entries, ids=tuple(accepted))],
                             labelled_ids=accepted, costs=costs, n_requested=len(requested),
                             info={"n_rejected": len(requested) - len(accepted), "out_dir": out_dir})

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "seconds_per_beamlet": self.seconds_per_beamlet}


def test_a_provider_returning_directories_goes_through_the_ledger(tmp_path):
    provider = LABEL_PROVIDERS.build("test_ledger_fake_monte_carlo", seconds_per_beamlet=42.0, reject="b")
    context = make_context(tmp_path, cycle=1)
    table = candidates_table(["a", "b", "c", "d"], [0.4, 0.9, 0.8, 0.1])
    selected_ids = ["b", "c", "a"]
    batch = provider.label(table[table["sample_id"].isin(selected_ids)], context)
    assert batch.n_requested == 3 and batch.n_labelled == 2

    rows = Ledger(tmp_path).record_cycle(1, "score_topk", table, selected_ids, batch)
    assert rows["sample_id"].tolist() == ["a", "c"] and rows["source"].tolist() == ["mc_in_loop"] * 2
    assert rows["mc_seconds"].tolist() == [42.0, 42.0] and rows["cost_source"].tolist() == ["recorded"] * 2
    assert rows["rank_in_candidates"].tolist() == [3.0, 2.0]

    reloaded = Ledger(tmp_path)
    records = reloaded.acquired_records(1)
    mc_dir = tmp_path / "cycles" / "cycle_01" / "mc"
    assert records == [DirRecords(source="mc_in_loop",
                                  entries=((str(mc_dir / "a"), "beamlet"), (str(mc_dir / "c"), "beamlet")),
                                  ids=("a", "c"))]
    assert isinstance(records[0], DirRecords) and len(records[0]) == 2
    assert reloaded.acquired_ids(1) == ["a", "c"]                 # the rejected "b" stays in the pool
    assert reloaded.cumulative_mc_seconds(1) == 84.0
    entry = json.loads(reloaded.records_path(1).read_text())
    assert entry["selected_ids"] == ["b", "c", "a"] and entry["info"]["n_rejected"] == 1

    # A later cycle from the stored pool sits next to it: both kinds, in cycle order.
    reloaded.record_cycle(2, "score_topk", table, ["d"], h5_batch(["d"], seconds=[9.0]))
    kinds = [type(r).__name__ for r in Ledger(tmp_path).acquired_records(2)]
    assert kinds == ["DirRecords", "H5Records"]
    assert Ledger(tmp_path).acquisitions()["source"].tolist() == ["mc_in_loop", "mc_in_loop", "pool"]
