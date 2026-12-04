"""The stopping rules: a cycle runs its full length, or ends on a plateau."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pytest

from src.active_learning.training_loop.interfaces import STOPPING_RULES
from src.active_learning.training_loop.stopping import FixedEpochs, PatienceStopping, lookup


def record(val_loss: Optional[float], gpr: Optional[float] = None, with_metrics: bool = False) -> Dict[str, Any]:
    """An epoch record shaped like the trainer's: the validation loss every epoch,
    the metric subsample only on the epochs it is evaluated."""
    return {"cycle": 1, "val_loss": {"loss_combined_mean": val_loss},
            "metrics_subsample": {"gpr_mean": gpr} if with_metrics else None}


def run(rule, records: List[Dict[str, Any]], cycle: int = 1) -> Optional[int]:
    """Feed a cycle to the rule; the 0-based epoch it stops after, or ``None``."""
    rule.begin_cycle(cycle, len(records))
    for epoch, rec in enumerate(records):
        if rule.should_stop(epoch, rec):
            return epoch
    return None


def test_registry_builds_both_rules():
    assert {"fixed_epochs", "patience"} <= set(STOPPING_RULES.names())
    assert isinstance(STOPPING_RULES.build("fixed_epochs"), FixedEpochs)
    rule = STOPPING_RULES.build("patience", monitor="metrics_subsample.gpr_mean", mode="max", patience=2)
    assert rule.describe() == {"name": "patience", "monitor": "metrics_subsample.gpr_mean", "mode": "max",
                               "patience": 2, "min_delta": 0.0, "min_epochs": 1}
    with pytest.raises(TypeError):
        STOPPING_RULES.build("patience", tolerance=2)


def test_fixed_epochs_never_stops():
    rule = FixedEpochs()
    assert run(rule, [record(v) for v in (1.0, 2.0, 3.0, 4.0, float("nan"))]) is None
    assert rule.describe() == {"name": "fixed_epochs"}


def test_lookup_follows_a_dotted_path():
    rec = record(0.5, gpr=0.9, with_metrics=True)
    assert lookup(rec, "val_loss.loss_combined_mean") == 0.5
    assert lookup(rec, "metrics_subsample.gpr_mean") == 0.9
    assert lookup(rec, "cycle") == 1
    assert lookup(record(0.5), "metrics_subsample.gpr_mean") is None
    assert lookup(rec, "val_loss.missing") is None
    assert lookup(rec, "cycle.deeper") is None


@pytest.mark.parametrize("params", [{"mode": "lowest"}, {"patience": 0}, {"min_delta": -1.0},
                                    {"min_epochs": -1}, {"monitor": ""}])
def test_invalid_parameters_are_refused(params):
    with pytest.raises(ValueError):
        PatienceStopping(**params)


def test_stops_after_patience_epochs_without_improvement():
    rule = PatienceStopping(patience=2)
    losses = [1.0, 0.8, 0.9, 0.85, 0.7]
    assert run(rule, [record(v) for v in losses]) == 3
    assert rule.best == 0.8


def test_an_improvement_resets_the_count():
    rule = PatienceStopping(patience=2)
    assert run(rule, [record(v) for v in (1.0, 1.1, 0.9, 1.0, 0.8, 0.9, 0.7)]) is None
    assert run(rule, [record(v) for v in (1.0, 1.1, 0.9, 1.0, 1.0)]) == 4


def test_min_delta_sets_how_much_counts_as_an_improvement():
    losses = [record(v) for v in (1.0, 0.95, 0.91, 0.5)]
    assert run(PatienceStopping(patience=2), losses) is None
    assert run(PatienceStopping(patience=2, min_delta=0.1), losses) == 2
    # Exactly min_delta better is not "more than min_delta".
    assert run(PatienceStopping(patience=1, min_delta=0.5), [record(1.0), record(0.5)]) == 1


def test_mode_max_monitors_a_metric_that_should_rise():
    rule = PatienceStopping(monitor="metrics_subsample.gpr_mean", mode="max", patience=2)
    gprs = (0.90, 0.93, 0.92, 0.93, 0.99)
    assert run(rule, [record(1.0, gpr=g, with_metrics=True) for g in gprs]) == 3


def test_epochs_without_a_value_do_not_count_against_patience():
    rule = PatienceStopping(monitor="metrics_subsample.gpr_mean", mode="max", patience=2)
    evaluated = lambda g: record(1.0, gpr=g, with_metrics=True)  # noqa: E731
    skipped = record(1.0)
    # Two evaluated epochs without improvement, three skipped ones in between.
    cycle = [evaluated(0.95), skipped, evaluated(0.94), skipped, skipped, evaluated(0.93)]
    assert run(rule, cycle) == 5
    # A value of None at the end of the path is skipped the same way.
    assert run(PatienceStopping(patience=1), [record(1.0), record(None), record(None), record(2.0)]) == 3


def test_never_stops_before_min_epochs():
    losses = [record(v) for v in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5)]
    assert run(PatienceStopping(patience=1), losses) == 1
    assert run(PatienceStopping(patience=1, min_epochs=4), losses) == 3
    # The patience is already used up when min_epochs is reached, even on a skipped epoch.
    held = [record(1.0), record(1.1), record(None), record(None)]
    assert run(PatienceStopping(patience=1, min_epochs=3), held) == 2


def test_begin_cycle_resets_the_state():
    rule = PatienceStopping(patience=2)
    assert run(rule, [record(v) for v in (0.10, 0.20, 0.30)], cycle=1) == 2
    # A worse cycle than the last one is still judged against its own first epoch.
    assert run(rule, [record(v) for v in (5.0, 4.0, 3.0, 2.0)], cycle=2) is None
    assert rule.best == 2.0 and rule.epochs_without_improvement == 0


def test_a_non_finite_value_is_an_epoch_without_improvement():
    rule = PatienceStopping(patience=2)
    assert run(rule, [record(1.0), record(float("nan")), record(float("inf"))]) == 2
    # Diverged from the first epoch: there is no baseline, and the cycle still ends.
    assert run(rule, [record(float("nan")), record(float("nan")), record(0.5)]) == 1


def test_a_value_that_is_not_a_number_is_an_error():
    rule = PatienceStopping(monitor="val_loss")
    rule.begin_cycle(1, 5)
    with pytest.raises(ValueError, match="not a number"):
        rule.should_stop(0, record(1.0))


def test_a_monitor_that_names_no_key_warns_once_per_cycle(caplog):
    rule = PatienceStopping(monitor="val_loss.loss_combined", patience=1)
    with caplog.at_level(logging.WARNING, logger="src.active_learning.training_loop.stopping"):
        assert run(rule, [record(1.0), record(2.0), record(3.0)]) is None
    assert len([r for r in caplog.records if "check `monitor`" in r.getMessage()]) == 1
