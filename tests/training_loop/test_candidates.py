"""The candidate sources: how many records a cycle scores, and which."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.active_learning.training_loop.candidates import PoolSubsample, WholePool
from src.active_learning.training_loop.interfaces import CANDIDATE_SOURCES

from .conftest import make_context


def make_pool(n: int) -> pd.DataFrame:
    return pd.DataFrame({"sample_id": [f"s{i:04d}" for i in range(n)],
                         "energy_mev": np.linspace(70.0, 250.0, n)})


def test_registry_builds_both_draws():
    assert {"pool_subsample", "whole_pool"} <= set(CANDIDATE_SOURCES.names())
    source = CANDIDATE_SOURCES.build("pool_subsample", fraction=0.2, of="remaining")
    assert isinstance(source, PoolSubsample)
    assert source.describe() == {"name": "pool_subsample", "fraction": 0.2, "of": "remaining",
                                 "discard_unselected": False}
    assert CANDIDATE_SOURCES.build("whole_pool").describe() == {"name": "whole_pool"}
    with pytest.raises(TypeError):
        CANDIDATE_SOURCES.build("pool_subsample", share=0.2)


def test_default_is_fifteen_percent_of_the_initial_pool():
    source = PoolSubsample()
    assert (source.fraction, source.of) == (0.15, "initial")


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5, "0.2", True])
def test_fraction_outside_the_unit_interval_is_refused(fraction):
    with pytest.raises(ValueError, match="fraction"):
        PoolSubsample(fraction=fraction)


def test_unknown_size_reference_is_refused():
    with pytest.raises(ValueError, match="`of`"):
        PoolSubsample(of="pool")


def test_initial_keeps_the_count_while_the_pool_shrinks(tmp_path):
    source = PoolSubsample(fraction=0.15, of="initial")
    for n_remaining in (200, 120, 31):
        drawn = source.draw(make_pool(n_remaining), make_context(tmp_path, n_pool_initial=200))
        assert len(drawn) == 30


def test_remaining_scales_with_the_pool(tmp_path):
    source = PoolSubsample(fraction=0.25, of="remaining")
    assert len(source.draw(make_pool(200), make_context(tmp_path, n_pool_initial=200))) == 50
    assert len(source.draw(make_pool(80), make_context(tmp_path, n_pool_initial=200))) == 20


def test_draw_is_capped_at_the_pool_and_never_empty(tmp_path):
    source = PoolSubsample(fraction=0.15, of="initial")
    short = source.draw(make_pool(12), make_context(tmp_path, n_pool_initial=200))
    assert short["sample_id"].tolist() == make_pool(12)["sample_id"].tolist()
    tiny = PoolSubsample(fraction=0.001, of="remaining").draw(make_pool(10), make_context(tmp_path))
    assert len(tiny) == 1
    empty = source.draw(make_pool(0), make_context(tmp_path, n_pool_initial=200))
    assert len(empty) == 0 and "sample_id" in empty.columns


def test_draw_is_a_subset_in_pool_order_without_repeats(tmp_path):
    pool = make_pool(300)
    drawn = PoolSubsample(fraction=0.2).draw(pool, make_context(tmp_path, n_pool_initial=300))
    assert drawn["sample_id"].is_unique
    assert drawn.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(drawn, pool.loc[drawn.index])


def test_draw_follows_the_context_generator(tmp_path):
    pool, source = make_pool(300), PoolSubsample(fraction=0.2)
    first = source.draw(pool, make_context(tmp_path, n_pool_initial=300, seed=7))
    again = source.draw(pool, make_context(tmp_path, n_pool_initial=300, seed=7))
    other = source.draw(pool, make_context(tmp_path, n_pool_initial=300, seed=8))
    assert first["sample_id"].tolist() == again["sample_id"].tolist()
    assert first["sample_id"].tolist() != other["sample_id"].tolist()


def test_draw_is_uniform_over_the_pool(tmp_path):
    pool, source = make_pool(40), PoolSubsample(fraction=0.25, of="remaining")
    context = make_context(tmp_path, n_pool_initial=40)
    counts = pd.concat([source.draw(pool, context) for _ in range(2000)])["sample_id"].value_counts()
    assert len(counts) == 40
    # Each record is expected 500 times; 5 sigma of the binomial is about 97.
    assert counts.min() > 400 and counts.max() < 600


def test_duplicate_ids_are_refused(tmp_path):
    pool = pd.DataFrame({"sample_id": ["a", "a", "b"]})
    with pytest.raises(ValueError, match="duplicate"):
        PoolSubsample().draw(pool, make_context(tmp_path))
    with pytest.raises(ValueError, match="duplicate"):
        WholePool().draw(pool, make_context(tmp_path))


def test_whole_pool_returns_the_pool_unchanged(tmp_path):
    pool = make_pool(25)
    drawn = WholePool().draw(pool, make_context(tmp_path, n_pool_initial=100))
    pd.testing.assert_frame_equal(drawn, pool)


def test_spent_candidates_are_never_offered_again(tmp_path):
    """``discard_unselected``: a later cycle draws only from records that were
    never candidates, so successive subsets are disjoint and the pool runs out
    after about ``1 / fraction`` cycles."""
    import dataclasses

    pool = make_pool(100)
    source = PoolSubsample(fraction=0.3, of="initial", discard_unselected=True)
    offered: list = []
    sizes = []
    for cycle in range(1, 5):
        context = dataclasses.replace(make_context(tmp_path, n_pool_initial=100, cycle=cycle),
                                      offered_ids=tuple(offered))
        drawn = source.draw(pool, context)["sample_id"].tolist()
        assert not set(drawn) & set(offered)
        offered.extend(drawn)
        sizes.append(len(drawn))
    assert sizes == [30, 30, 30, 10] and sorted(offered) == sorted(pool["sample_id"])

    # The default returns unselected candidates to the pool: the same ids can come back.
    keep = PoolSubsample(fraction=0.3, of="initial")
    context = dataclasses.replace(make_context(tmp_path, n_pool_initial=100, cycle=2),
                                  offered_ids=tuple(pool["sample_id"]))
    assert len(keep.draw(pool, context)) == 30
