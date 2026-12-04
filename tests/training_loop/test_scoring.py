"""The candidate scorers: the cached difficulty score and the absent one.

The difficulty score is input only, so a value computed once stays valid; these
tests pin that the cache is actually used (a second call computes nothing), that
it survives the process through the CSV, and that a cache computed for something
else (another pool file, scorer file, variant or scale) is refused.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src.acquisition.scorer import DEPLOYED_SCORER, FULL, SCORER_V2, SPARSE
from src.active_learning.retrospective.scoring import DifficultyPoolScorer
from src.active_learning.training_loop.interfaces import SCORERS
from src.active_learning.training_loop.scoring import CachedDifficultyScorer, NoScorer, sidecar_path
from tests.retrospective.conftest import write_dataset

from .conftest import make_context

IDS = ["0012", "a", "b", "c"]          # "0012" would lose its zeros if ids were parsed as numbers
ENERGIES = [100.0, 120.0, 140.0, 110.0]


@pytest.fixture
def pool_h5(tmp_path):
    return write_dataset(tmp_path / "pool.h5", IDS, seed=3, energies=ENERGIES)


@pytest.fixture
def scored_calls(monkeypatch):
    """Spy on ``DifficultyPoolScorer.score``: the ids of every call that reaches it."""
    calls = []
    original = DifficultyPoolScorer.score

    def spy(self, pool):
        calls.append(pool["sample_id"].tolist())
        return original(self, pool)

    monkeypatch.setattr(DifficultyPoolScorer, "score", spy)
    return calls


def candidates(ids=IDS) -> pd.DataFrame:
    return pd.DataFrame({"sample_id": list(ids), "energy_mev": [ENERGIES[IDS.index(i)] for i in ids]})


def test_registry_builds_the_scorers():
    assert {"difficulty", "none"} <= set(SCORERS.names())
    scorer = SCORERS.build("difficulty", n_workers=1)
    assert isinstance(scorer, CachedDifficultyScorer)
    described = scorer.describe()
    assert described["name"] == "difficulty" and described["scorer_path"] == str(SCORER_V2)
    assert described["variant"] == FULL and described["cache_csv"] is None
    assert isinstance(SCORERS.build("none"), NoScorer)
    with pytest.raises(TypeError):
        SCORERS.build("difficulty", workers=1)


def test_a_wrong_scorer_file_fails_at_construction(tmp_path):
    with pytest.raises(FileNotFoundError):
        CachedDifficultyScorer(scorer_path=str(tmp_path / "absent.json"))
    with pytest.raises(KeyError):
        CachedDifficultyScorer(variant="no such variant")


def test_scores_match_the_pool_scorer_and_keep_the_candidate_rows(tmp_path, pool_h5):
    table = candidates(["c", "0012", "a"])
    table.index = [7, 3, 5]
    scored = CachedDifficultyScorer(n_workers=1).score(table, make_context(tmp_path, pool_h5))
    assert scored["sample_id"].tolist() == ["c", "0012", "a"]
    assert scored.index.tolist() == [7, 3, 5]
    assert scored["energy_mev"].tolist() == [110.0, 100.0, 120.0]
    assert {"score", "peak_inside_crop", "scored", "bp_range_max_mm", "wepl_mean"} <= set(scored.columns)
    assert scored["scored"].all() and np.isfinite(scored["score"]).all()
    reference = DifficultyPoolScorer(pool_h5, scorer_path=SCORER_V2, n_workers=1).score(
        pd.DataFrame({"sample_id": ["c", "0012", "a"]}))
    np.testing.assert_array_equal(scored["score"].to_numpy(), reference["score"].to_numpy())
    assert len(table.columns) == 2            # the input frame is not written to


def test_second_call_scores_nothing_new(tmp_path, pool_h5, scored_calls):
    scorer = CachedDifficultyScorer(n_workers=1)
    context = make_context(tmp_path, pool_h5)
    first = scorer.score(candidates(["a", "b"]), context)
    assert scored_calls == [["a", "b"]]
    again = scorer.score(candidates(["b", "a"]), context)
    assert scored_calls == [["a", "b"]]                       # nothing reached the pool scorer
    assert scorer.last_call == {"n_candidates": 2, "n_from_cache": 2, "n_scored_now": 0, "n_failed": 0}
    assert again["score"].tolist() == first["score"].tolist()[::-1]
    # A later cycle with an overlap pays for the new ids only.
    mixed = scorer.score(candidates(["c", "a", "0012"]), context)
    assert scored_calls == [["a", "b"], ["c", "0012"]]
    assert mixed["sample_id"].tolist() == ["c", "a", "0012"] and mixed["scored"].all()
    assert scorer.describe()["n_cached"] == 4


def test_candidates_that_already_carry_score_columns_are_rescored_cleanly(tmp_path, pool_h5):
    scorer = CachedDifficultyScorer(n_workers=1)
    context = make_context(tmp_path, pool_h5)
    once = scorer.score(candidates(["a", "b"]), context)
    stale = once.assign(score=-1.0, scored=False)
    twice = scorer.score(stale, context)
    assert list(twice.columns) == list(once.columns)
    pd.testing.assert_frame_equal(twice, once)


def test_unscorable_records_get_a_nan_score_and_are_cached(tmp_path, scored_calls):
    path = write_dataset(tmp_path / "pool.h5", ["hi", "lo"], energies=[260.0, 110.0])
    scorer = CachedDifficultyScorer(n_workers=1)
    table, context = pd.DataFrame({"sample_id": ["hi", "lo"]}), make_context(tmp_path, path)
    scored = scorer.score(table, context)
    assert np.isnan(scored.loc[0, "score"]) and not scored.loc[0, "scored"]
    assert np.isfinite(scored.loc[1, "score"]) and scored.loc[1, "scored"]
    scorer.score(table, context)
    assert len(scored_calls) == 1


def test_a_record_that_raises_is_returned_unscored_but_not_cached(tmp_path, pool_h5, scored_calls):
    scorer = CachedDifficultyScorer(n_workers=1, cache_csv=str(tmp_path / "scores.csv"))
    table, context = pd.DataFrame({"sample_id": ["a", "not_in_the_file"]}), make_context(tmp_path, pool_h5)
    scored = scorer.score(table, context)
    assert scored["sample_id"].tolist() == ["a", "not_in_the_file"]
    assert scored["scored"].tolist() == [True, False] and np.isnan(scored.loc[1, "score"])
    assert isinstance(scored.loc[1, "error"], str)
    assert pd.read_csv(tmp_path / "scores.csv", dtype={"sample_id": str})["sample_id"].tolist() == ["a"]
    scorer.score(table, context)
    assert scored_calls == [["a", "not_in_the_file"], ["not_in_the_file"]]


def test_candidates_that_all_raise_still_carry_the_score_columns(tmp_path, pool_h5):
    scorer = CachedDifficultyScorer(n_workers=1)
    scored = scorer.score(pd.DataFrame({"sample_id": ["ghost_1", "ghost_2"]}), make_context(tmp_path, pool_h5))
    assert scored["sample_id"].tolist() == ["ghost_1", "ghost_2"]
    assert scored["score"].isna().all() and not scored["scored"].any()
    assert not scored["peak_inside_crop"].any() and scored["error"].notna().all()
    assert scorer.last_call["n_failed"] == 2 and scorer.describe()["n_cached"] == 0


def test_empty_candidates_come_back_with_the_score_columns(tmp_path, pool_h5, scored_calls):
    scored = CachedDifficultyScorer(n_workers=1).score(candidates([]), make_context(tmp_path, pool_h5))
    assert len(scored) == 0 and {"score", "peak_inside_crop", "scored"} <= set(scored.columns)
    assert scored_calls == []


def test_duplicate_candidate_ids_are_refused(tmp_path, pool_h5):
    with pytest.raises(ValueError, match="duplicate"):
        CachedDifficultyScorer(n_workers=1).score(pd.DataFrame({"sample_id": ["a", "a"]}),
                                                  make_context(tmp_path, pool_h5))


def test_cache_file_serves_a_new_process(tmp_path, pool_h5, scored_calls):
    cache = tmp_path / "cache" / "scores.csv"
    context = make_context(tmp_path, pool_h5)
    first = CachedDifficultyScorer(n_workers=1, cache_csv=str(cache)).score(candidates(), context)
    assert len(scored_calls) == 1 and cache.exists()
    sidecar = json.loads(sidecar_path(cache).read_text())
    assert sidecar["pool_h5"] == str(pool_h5.resolve()) and sidecar["variant"] == FULL
    assert sidecar["arm"] is None and len(sidecar["scorer_sha256"]) == 64
    assert pd.read_csv(cache, dtype={"sample_id": str})["sample_id"].tolist() == IDS

    reopened = CachedDifficultyScorer(n_workers=1, cache_csv=str(cache))
    again = reopened.score(candidates(), context)
    assert len(scored_calls) == 1                              # everything came from the file
    assert reopened.last_call["n_from_cache"] == len(IDS)
    pd.testing.assert_frame_equal(again, first)


def test_cache_file_grows_with_new_ids(tmp_path, pool_h5, scored_calls):
    cache = tmp_path / "scores.csv"
    context = make_context(tmp_path, pool_h5)
    CachedDifficultyScorer(n_workers=1, cache_csv=str(cache)).score(candidates(["a"]), context)
    CachedDifficultyScorer(n_workers=1, cache_csv=str(cache)).score(candidates(["a", "0012"]), context)
    assert scored_calls == [["a"], ["0012"]]
    assert pd.read_csv(cache, dtype={"sample_id": str})["sample_id"].tolist() == ["a", "0012"]


def _filled_cache(tmp_path, pool_h5):
    cache = tmp_path / "scores.csv"
    CachedDifficultyScorer(n_workers=1, cache_csv=str(cache)).score(candidates(["a"]),
                                                                    make_context(tmp_path, pool_h5))
    return cache


def test_cache_for_another_pool_file_is_refused(tmp_path, pool_h5, scored_calls):
    cache = _filled_cache(tmp_path, pool_h5)
    other = write_dataset(tmp_path / "other_pool.h5", IDS, seed=9, energies=ENERGIES)
    scorer = CachedDifficultyScorer(n_workers=1, cache_csv=str(cache))
    with pytest.raises(ValueError, match="pool_h5"):
        scorer.score(candidates(["a"]), make_context(tmp_path, other))
    assert len(scored_calls) == 1                              # refused before anything was scored


def test_cache_for_another_scorer_file_is_refused(tmp_path, pool_h5):
    cache = _filled_cache(tmp_path, pool_h5)
    scorer = CachedDifficultyScorer(scorer_path=str(DEPLOYED_SCORER), n_workers=1, cache_csv=str(cache))
    with pytest.raises(ValueError, match="scorer_sha256"):
        scorer.score(candidates(["a"]), make_context(tmp_path, pool_h5))


def test_the_scorer_file_is_identified_by_content_not_by_path(tmp_path, pool_h5, scored_calls):
    cache = _filled_cache(tmp_path, pool_h5)
    copy = shutil.copy(SCORER_V2, tmp_path / "same_scorer_elsewhere.json")
    CachedDifficultyScorer(scorer_path=str(copy), n_workers=1, cache_csv=str(cache)).score(
        candidates(["a"]), make_context(tmp_path, pool_h5))
    assert len(scored_calls) == 1


def test_cache_for_another_variant_is_refused(tmp_path, pool_h5):
    cache = _filled_cache(tmp_path, pool_h5)
    scorer = CachedDifficultyScorer(variant=SPARSE, n_workers=1, cache_csv=str(cache))
    with pytest.raises(ValueError, match="variant"):
        scorer.score(candidates(["a"]), make_context(tmp_path, pool_h5))


def test_cache_for_another_arm_is_refused(tmp_path, pool_h5):
    cache = _filled_cache(tmp_path, pool_h5)
    sidecar = sidecar_path(cache)
    sidecar.write_text(json.dumps({**json.loads(sidecar.read_text()), "arm": "analytic/both_inside_crop"}))
    with pytest.raises(ValueError, match="arm"):
        CachedDifficultyScorer(n_workers=1, cache_csv=str(cache)).score(candidates(["a"]),
                                                                        make_context(tmp_path, pool_h5))


def test_cache_for_another_scale_is_refused(tmp_path, pool_h5):
    cache = _filled_cache(tmp_path, pool_h5)
    context = make_context(tmp_path, pool_h5)
    context.train_config.scale["max_ct"] = 2000
    with pytest.raises(ValueError, match="scale"):
        CachedDifficultyScorer(n_workers=1, cache_csv=str(cache)).score(candidates(["a"]), context)


def test_cache_without_a_sidecar_is_refused(tmp_path, pool_h5):
    cache = _filled_cache(tmp_path, pool_h5)
    sidecar_path(cache).unlink()
    with pytest.raises(ValueError, match="no sidecar"):
        CachedDifficultyScorer(n_workers=1, cache_csv=str(cache)).score(candidates(["a"]),
                                                                        make_context(tmp_path, pool_h5))


def test_one_scorer_serves_one_pool(tmp_path, pool_h5):
    scorer = CachedDifficultyScorer(n_workers=1)
    scorer.score(candidates(["a"]), make_context(tmp_path, pool_h5))
    other = write_dataset(tmp_path / "other_pool.h5", IDS, seed=9, energies=ENERGIES)
    with pytest.raises(ValueError, match="pool_h5"):
        scorer.score(candidates(["a"]), make_context(tmp_path, other))


def test_no_scorer_gives_every_candidate_a_nan_score(tmp_path):
    table = pd.DataFrame({"sample_id": ["a", "b"], "score": [1.0, 2.0], "energy_mev": [100.0, 120.0]})
    scored = NoScorer().score(table, make_context(tmp_path))
    assert scored["score"].isna().all() and scored["sample_id"].tolist() == ["a", "b"]
    assert scored["energy_mev"].tolist() == [100.0, 120.0]
    assert table["score"].tolist() == [1.0, 2.0]               # the input frame is not written to
    assert NoScorer().describe() == {"name": "none"}


def test_no_scorer_feeds_the_random_strategy(tmp_path):
    from src.active_learning.retrospective.sampling import select

    scored = NoScorer().score(pd.DataFrame({"sample_id": [f"s{i}" for i in range(20)]}), make_context(tmp_path))
    picked = select(scored, 5, "random", np.random.default_rng(0))
    assert len(picked) == 5
    with pytest.raises(ValueError, match="scored records"):
        select(scored, 5, "score_topk", np.random.default_rng(0))


def test_two_arms_sharing_a_cache_keep_each_others_scores(tmp_path, pool_h5, scored_calls):
    """Two scorers open the same cache before either has written: the second
    writer merges with what is on disk instead of overwriting it."""
    cache = tmp_path / "cache" / "scores.csv"
    context = make_context(tmp_path, pool_h5)
    first = CachedDifficultyScorer(n_workers=1, cache_csv=str(cache))
    second = CachedDifficultyScorer(n_workers=1, cache_csv=str(cache))
    first.score(candidates(IDS[:1]), context)            # binds both to an empty cache file...
    second._bind(context)
    first.score(candidates(IDS[1:2]), context)           # ...then each scores records the other lacks
    second.score(candidates(IDS[2:]), context)
    on_disk = pd.read_csv(cache, dtype={"sample_id": str})
    assert sorted(on_disk["sample_id"]) == sorted(IDS) and on_disk["sample_id"].is_unique
    third = CachedDifficultyScorer(n_workers=1, cache_csv=str(cache))
    del scored_calls[:]
    third.score(candidates(), context)
    assert scored_calls == []


def test_a_peak_outside_the_crop_has_no_score_unless_asked(tmp_path, pool_h5, monkeypatch):
    """The score is only meaningful with the analytic peak inside the crop; such a
    record keeps its diagnostic flag but cannot be picked by a score strategy."""
    original = DifficultyPoolScorer.score

    def outside_for_one(self, pool):
        out = original(self, pool)
        out.loc[out["sample_id"] == "a", "peak_inside_crop"] = False
        return out

    monkeypatch.setattr(DifficultyPoolScorer, "score", outside_for_one)
    context = make_context(tmp_path, pool_h5)
    strict = CachedDifficultyScorer(n_workers=1).score(candidates(), context).set_index("sample_id")
    assert np.isnan(strict.loc["a", "score"]) and not strict.loc["a", "peak_inside_crop"]
    assert strict.drop(index="a")["score"].notna().all()
    assert CachedDifficultyScorer(n_workers=1).describe()["require_peak_inside_crop"]
    lenient = CachedDifficultyScorer(n_workers=1, require_peak_inside_crop=False).score(candidates(), context)
    assert lenient["score"].notna().all()
