"""Stopping rules: when the training of one cycle ends.

The loop trains at most ``epochs_per_cycle`` epochs per cycle; a stopping rule may
end the cycle sooner. After every epoch it is handed the record the trainer just
wrote to ``metrics.jsonl`` (:func:`src.active_learning.retrospective.trainer.train_cycle`),
so anything logged there can be monitored: ``val_loss.loss_combined_mean`` every
epoch, ``metrics_subsample.gpr_mean`` or ``metrics_subsample.gpr_frac_below_95``
on the epochs the full metric set is evaluated.

- ``fixed_epochs``: never stops early; every cycle runs its full length.
- ``patience``: stops once the monitored value has not improved for a number of
  consecutive evaluated epochs.

A rule holds per-cycle state and nothing else: ``begin_cycle`` resets it, so the
best value of one cycle is never compared with the next (the training set has
changed in between). A cycle resumed from a mid-cycle checkpoint also starts its
patience count afresh.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional, Tuple

from src.active_learning.training_loop.interfaces import STOPPING_RULES

logger = logging.getLogger(__name__)

MODES = ("min", "max")


def _walk(record: Dict[str, Any], path: str) -> Tuple[Any, bool]:
    """``(value, key_missing)`` at a dotted ``path``. The value is ``None`` when a
    step of the path is ``None`` or absent; ``key_missing`` tells the two apart."""
    value: Any = record
    for key in path.split("."):
        if value is None:
            return None, False
        if not isinstance(value, dict) or key not in value:
            return None, True
        value = value[key]
    return value, False


def lookup(record: Dict[str, Any], path: str) -> Any:
    """The value at a dotted ``path`` of ``record``, or ``None`` when any step of
    the path is missing or ``None`` (``metrics_subsample`` is ``None`` on the
    epochs the metric set is not evaluated)."""
    return _walk(record, path)[0]


@STOPPING_RULES.register("fixed_epochs")
class FixedEpochs:
    """Every cycle trains its full ``epochs_per_cycle``."""

    name = "fixed_epochs"

    def begin_cycle(self, cycle: int, max_epochs: int) -> None:
        pass

    def should_stop(self, epoch_in_cycle: int, record: Dict[str, Any]) -> bool:
        return False

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name}


@STOPPING_RULES.register("patience")
class PatienceStopping:
    """Stop a cycle when the monitored value stops improving.

    Args:
        monitor: Dotted path into the epoch record, for example
            ``"val_loss.loss_combined_mean"`` or ``"metrics_subsample.gpr_mean"``.
        mode: ``"min"`` when lower is better, ``"max"`` when higher is.
        patience: Consecutive evaluated epochs without improvement that end the cycle.
        min_delta: An epoch only counts as an improvement when it beats the best
            value of the cycle by more than this.
        min_epochs: The cycle never ends before this many of its epochs are done.

    An epoch whose record has no value at ``monitor`` (missing or ``None``) is not
    an evaluated epoch: it neither improves nor counts against the patience. A NaN
    or infinite value is an evaluated epoch without improvement, so a diverged
    cycle ends rather than running on. The first finite value of a cycle is its
    baseline. ``epoch_in_cycle`` is the trainer's 0-based epoch index, so
    ``epoch_in_cycle + 1`` epochs of the cycle are done when the rule is asked.
    """

    name = "patience"

    def __init__(self, monitor: str = "val_loss.loss_combined_mean", mode: str = "min",
                 patience: int = 3, min_delta: float = 0.0, min_epochs: int = 1):
        if not isinstance(monitor, str) or not monitor:
            raise ValueError("monitor must be a dotted path into the epoch record")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if int(patience) < 1:
            raise ValueError(f"patience must be at least 1, got {patience}")
        if float(min_delta) < 0.0:
            raise ValueError(f"min_delta must be non-negative, got {min_delta}")
        if int(min_epochs) < 0:
            raise ValueError(f"min_epochs must be non-negative, got {min_epochs}")
        self.monitor = monitor
        self.mode = mode
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.min_epochs = int(min_epochs)
        self.best: Optional[float] = None
        self.epochs_without_improvement = 0
        self._warned_missing = False

    def begin_cycle(self, cycle: int, max_epochs: int) -> None:
        self.best = None
        self.epochs_without_improvement = 0
        self._warned_missing = False

    def _improves(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta

    def should_stop(self, epoch_in_cycle: int, record: Dict[str, Any]) -> bool:
        raw, key_missing = _walk(record, self.monitor)
        if raw is None:
            if key_missing and not self._warned_missing:   # once per cycle: a typo never stops
                logger.warning("stopping rule: the epoch record has no %r; check `monitor`", self.monitor)
                self._warned_missing = True
        else:
            if isinstance(raw, (bool, dict, list, tuple, str)):
                raise ValueError(f"`{self.monitor}` of the epoch record is not a number: {raw!r}")
            value = float(raw)
            if math.isfinite(value) and self._improves(value):
                self.best = value
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
        return (self.epochs_without_improvement >= self.patience
                and int(epoch_in_cycle) + 1 >= self.min_epochs)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "monitor": self.monitor, "mode": self.mode, "patience": self.patience,
                "min_delta": self.min_delta, "min_epochs": self.min_epochs}
