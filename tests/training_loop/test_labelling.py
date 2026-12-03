"""The label provider of an already labelled pool: which records it reveals and
what Monte Carlo cost it books for them."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.active_learning.training_loop.interfaces import LABEL_PROVIDERS, H5Records, LabelledBatch
from src.active_learning.training_loop.labelling import PoolRevealProvider, load_mc_seconds
from tests.retrospective.conftest import write_dataset

from .conftest import make_context

IDS = ["0012", "a", "b", "c", "d"]


@pytest.fixture
def pool_h5(tmp_path):
    return write_dataset(tmp_path / "pool.h5", IDS)


@pytest.fixture
def index_glob(tmp_path):
    """Two index files shaped like the pool's: different column orders, a row the
    engine never produced (no time), and an id that is not in the export."""
    index = tmp_path / "index"
    index.mkdir()
    pd.DataFrame({"candidate_id": ["0012", "a"], "batch": [0, 0], "mc_seconds": [9.25, 8.5],
                  "status": ["stored", "stored"]}).to_csv(index / "batch_0000.csv", index=False)
    pd.DataFrame({"candidate_id": ["b", "c", "zz"], "status": ["stored", "missing", "stored"],
                  "mc_seconds": [7.0, np.nan, 3.0], "batch": [1, 1, 1]}).to_csv(index / "batch_0001.csv",
                                                                               index=False)
    return str(index / "batch_*.csv")


def selection(ids) -> pd.DataFrame:
    return pd.DataFrame({"sample_id": list(ids), "score": np.linspace(1.0, 0.0, len(ids))})


def test_registry_builds_the_provider(index_glob):
    assert "pool_reveal" in LABEL_PROVIDERS.names()
    provider = LABEL_PROVIDERS.build("pool_reveal", mc_index_glob=index_glob, default_mc_seconds=10.0)
    assert isinstance(provider, PoolRevealProvider)
    assert provider.describe() == {"name": "pool_reveal", "mc_index_glob": index_glob,
                                   "default_mc_seconds": 10.0, "n_recorded_costs": 4}
    assert LABEL_PROVIDERS.build("pool_reveal").describe()["n_recorded_costs"] == 0
    with pytest.raises(TypeError):
        LABEL_PROVIDERS.build("pool_reveal", index="x")


def test_reveals_the_selected_records_of_the_pool_file(tmp_path, pool_h5):
    context = make_context(tmp_path, pool_h5, pool_name="apollo_pool")
    batch = PoolRevealProvider().label(selection(["c", "0012", "a"]), context)
    assert isinstance(batch, LabelledBatch)
    assert batch.records == [H5Records(source="apollo_pool", h5_path=str(pool_h5), ids=("c", "0012", "a"))]
    assert batch.labelled_ids == ["c", "0012", "a"]
    assert batch.n_requested == 3 and batch.n_labelled == 3
    assert list(batch.costs.columns) == ["sample_id", "mc_seconds", "cost_source"]
    assert batch.costs["sample_id"].tolist() == ["c", "0012", "a"]


def test_without_an_index_there_is_no_cost(tmp_path, pool_h5):
    batch = PoolRevealProvider().label(selection(["a", "b"]), make_context(tmp_path, pool_h5))
    assert batch.costs["mc_seconds"].isna().all()
    assert batch.costs["cost_source"].tolist() == ["none", "none"]
    assert batch.info["cost_sources"] == {"recorded": 0, "estimated": 0, "none": 2}


def test_without_an_index_the_default_is_an_estimate(tmp_path, pool_h5):
    batch = PoolRevealProvider(default_mc_seconds=12.0).label(selection(["a", "b"]),
                                                             make_context(tmp_path, pool_h5))
    assert batch.costs["mc_seconds"].tolist() == [12.0, 12.0]
    assert batch.costs["cost_source"].tolist() == ["estimated", "estimated"]
    assert batch.info["cost_sources"] == {"recorded": 0, "estimated": 2, "none": 0}


def test_recorded_costs_come_from_the_index(tmp_path, pool_h5, index_glob):
    provider = PoolRevealProvider(mc_index_glob=index_glob)
    # "c" is in the index without a time, "d" is not in the index at all.
    batch = provider.label(selection(["b", "0012", "c", "d", "a"]), make_context(tmp_path, pool_h5))
    costs = batch.costs.set_index("sample_id")
    assert costs.loc[["b", "0012", "a"], "mc_seconds"].tolist() == [7.0, 9.25, 8.5]
    assert costs.loc[["b", "0012", "a"], "cost_source"].tolist() == ["recorded"] * 3
    assert costs.loc[["c", "d"], "mc_seconds"].isna().all()
    assert costs.loc[["c", "d"], "cost_source"].tolist() == ["none", "none"]
    assert batch.info["cost_sources"] == {"recorded": 3, "estimated": 0, "none": 2}


def test_ids_missing_from_the_index_fall_back_to_the_default(tmp_path, pool_h5, index_glob):
    provider = PoolRevealProvider(mc_index_glob=index_glob, default_mc_seconds=5.0)
    batch = provider.label(selection(["a", "c", "d"]), make_context(tmp_path, pool_h5))
    assert batch.costs["mc_seconds"].tolist() == [8.5, 5.0, 5.0]
    assert batch.costs["cost_source"].tolist() == ["recorded", "estimated", "estimated"]
    assert batch.info["cost_sources"] == {"recorded": 1, "estimated": 2, "none": 0}


def test_the_index_is_read_once(tmp_path, pool_h5, index_glob, monkeypatch):
    provider = PoolRevealProvider(mc_index_glob=index_glob)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: pytest.fail("the index was read again"))
    context = make_context(tmp_path, pool_h5)
    assert provider.label(selection(["a"]), context).costs["mc_seconds"].tolist() == [8.5]
    assert provider.label(selection(["b"]), context).costs["mc_seconds"].tolist() == [7.0]


def test_index_ids_stay_text(index_glob):
    seconds = load_mc_seconds(index_glob)
    assert seconds == {"0012": 9.25, "a": 8.5, "b": 7.0, "zz": 3.0}


def test_a_glob_that_matches_nothing_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no Monte Carlo index"):
        PoolRevealProvider(mc_index_glob=str(tmp_path / "index" / "batch_*.csv"))


def test_a_candidate_with_two_recorded_times_is_an_error(tmp_path, index_glob):
    pd.DataFrame({"candidate_id": ["a"], "mc_seconds": [1.0]}).to_csv(tmp_path / "index" / "batch_0002.csv",
                                                                     index=False)
    with pytest.raises(ValueError, match="more than one recorded time"):
        PoolRevealProvider(mc_index_glob=index_glob)


@pytest.mark.parametrize("seconds", [-1.0, float("nan"), float("inf")])
def test_an_impossible_default_cost_is_refused(seconds):
    with pytest.raises(ValueError, match="default_mc_seconds"):
        PoolRevealProvider(default_mc_seconds=seconds)


def test_an_id_that_is_not_in_the_pool_file_is_an_error(tmp_path, pool_h5):
    with pytest.raises(ValueError, match="not records of"):
        PoolRevealProvider().label(selection(["a", "ghost"]), make_context(tmp_path, pool_h5))


def test_a_duplicate_selection_is_an_error(tmp_path, pool_h5):
    with pytest.raises(ValueError, match="duplicate"):
        PoolRevealProvider().label(selection(["a", "a"]), make_context(tmp_path, pool_h5))


def test_an_empty_selection_labels_nothing(tmp_path, pool_h5):
    batch = PoolRevealProvider(default_mc_seconds=5.0).label(selection([]), make_context(tmp_path, pool_h5))
    assert batch.records == [] and batch.labelled_ids == [] and batch.n_requested == 0
    assert list(batch.costs.columns) == ["sample_id", "mc_seconds", "cost_source"] and len(batch.costs) == 0
    assert float(np.nansum(batch.costs["mc_seconds"].to_numpy(dtype=float))) == 0.0
