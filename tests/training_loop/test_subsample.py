"""The seeded subsample of an ids list that a reduced-scale run reads."""
from __future__ import annotations

import pytest

from src.active_learning.training_loop.subsample import subsample_ids

IDS = [f"r{i:04d}" for i in range(1000)]


def test_the_draw_is_a_fixed_share_in_input_order():
    kept = subsample_ids(IDS, 0.3, seed=1234, stream="pool")
    assert len(kept) == 300 and len(set(kept)) == 300 and set(kept) <= set(IDS)
    assert kept == sorted(kept)                                    # IDS is sorted, so order is kept
    assert kept == subsample_ids(IDS, 0.3, seed=1234, stream="pool")


def test_seed_and_stream_each_give_another_draw():
    pool = subsample_ids(IDS, 0.3, seed=1234, stream="pool")
    assert pool != subsample_ids(IDS, 0.3, seed=1235, stream="pool")
    assert pool != subsample_ids(IDS, 0.3, seed=1234, stream="base")
    # Uniform: two independent 30 percent draws share about 9 percent of the ids.
    shared = len(set(pool) & set(subsample_ids(IDS, 0.3, seed=1235, stream="pool")))
    assert 50 < shared < 135


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="not unique"):
        subsample_ids(["a", "a"], 0.5, 1, "pool")
    with pytest.raises(ValueError, match="fraction"):
        subsample_ids(IDS, 0.0, 1, "pool")
    assert subsample_ids(IDS, 1.0, 1, "pool") == IDS
