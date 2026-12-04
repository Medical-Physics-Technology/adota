"""The run configuration of the active-learning training loop.

One dataclass per YAML block, each rejecting unknown keys, so a typo in the config
is an error at start-up instead of a silently ignored setting. Every field is
described in ``scripts/training/README.md``; the docstrings here are the short form.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar

from src.active_learning.retrospective.lr_schedule import FIXED_LR_SCHEDULES, validate_warmup
from src.active_learning.retrospective.validation import MetricSettings
from src.active_learning.training_loop.interfaces import SourceSpec
from src.adota.config import DEFAULT_GAMMA_PARAMS
from src.evaluation.cli import load_yaml_config
from src.schemas.configs import TrainingConfig

B = TypeVar("B")

RESERVED_TRAINING_KEYS = ("learning_rate", "dataset_path", "excluded_indexes_file", "seed", "runs_dir",
                          "device_index", "gamma_params", "checkpoint_every_n_epochs", "gpr_resolution_mm")
"""``TrainingConfig`` keys the loop derives from its own config. Naming one in
``training_overrides`` is an error, because the value would be silently replaced."""


def _block(cls: Type[B], raw: Optional[Dict[str, Any]], where: str) -> B:
    """Build one config block, refusing keys the dataclass does not have."""
    raw = dict(raw or {})
    unknown = sorted(set(raw) - {f.name for f in fields(cls)})
    if unknown:
        raise ValueError(f"unknown keys in `{where}`: {unknown}")
    return cls(**raw)


@dataclass
class InitConfig:
    """The trained model every cycle continues from (M0)."""

    checkpoint: str = ""
    """A training snapshot (``last.pth``) or a bare ``state_dict``."""
    training_config: str = ""
    """The YAML the model was trained with; its model and loss settings are reused."""
    restore_optimizer: bool = False
    """``False``: weights only, a fresh optimizer. ``True``: also the optimizer
    moments, the loss balancer and the RNG state of the snapshot."""


@dataclass
class PartConfig:
    """One pluggable part: the registered ``name`` and its constructor ``params``."""

    name: str = ""
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyConfig:
    """The selection strategy and the per-cycle batch ``k``."""

    name: str = "score_topk"
    batch_fraction: Optional[float] = 0.05
    """``k = round(batch_fraction * |pool at cycle 1|)``. Exclusive with ``batch_size``."""
    batch_size: Optional[int] = None
    """``k`` as an absolute count. Exclusive with ``batch_fraction``."""
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.batch_fraction is None) == (self.batch_size is None):
            raise ValueError("strategy: set exactly one of batch_fraction and batch_size")
        if self.batch_fraction is not None and not 0.0 < self.batch_fraction <= 1.0:
            raise ValueError(f"strategy.batch_fraction must be in (0, 1], got {self.batch_fraction}")
        if self.batch_size is not None and self.batch_size <= 0:
            raise ValueError(f"strategy.batch_size must be positive, got {self.batch_size}")

    def batch(self, n_pool_initial: int) -> int:
        if self.batch_size is not None:
            return int(self.batch_size)
        return max(1, int(round(self.batch_fraction * n_pool_initial)))


@dataclass
class SamplerConfig:
    """How a training batch is mixed from old and newly acquired records."""

    new_data_share: float = 0.25
    """Expected share of every batch drawn from the acquired records; ``0`` is a plain
    shuffle. A target in both directions: once the acquired records are a larger
    share of the union than this, they are drawn less often than a shuffle would."""
    max_new_repeats_per_epoch: Optional[float] = None
    """Cap on how often one acquired record is expected to be drawn per epoch."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.new_data_share < 1.0:
            raise ValueError(f"sampler.new_data_share must be in [0, 1), got {self.new_data_share}")
        if self.max_new_repeats_per_epoch is not None and self.max_new_repeats_per_epoch <= 0:
            raise ValueError("sampler.max_new_repeats_per_epoch must be positive or null")


@dataclass
class ValidationConfig:
    """How the validation source is used during training."""

    subsample_size: int = 2000
    """Records in the fixed subsample that gets the full metric set on the cadence."""
    subsample_seed: int = 20261127
    max_records: Optional[int] = None
    """Cap on the validation set (a seeded draw). Smoke tests only."""
    eval_every_n_epochs: int = 1
    """Metric set on the subsample every this many cumulative epochs."""
    gamma_on_cadence: bool = False
    """``False``: the cadence logs MAPE, RDE and dR80 only, and gamma is computed once
    per cycle, at its end, on the whole validation set. ``True``: gamma is part of
    the cadence as well (slow: about a quarter of a second per record)."""


@dataclass
class ALTrainingLoopConfig:
    """Everything one arm of the loop needs. One process is one arm."""

    experiment: str = "al_training_loop"
    runs_dir: str = "/scratch/mstryja/adota_runs/paper2/al_training_loop"
    seed: int = 1234
    device_index: Optional[int] = None
    n_cycles: int = 5
    epochs_per_cycle: int = 5
    checkpoint_every_n_epochs: int = 5
    evaluate_initial: bool = True
    """Measure M0 on the validation set before cycle 1: the zero point of every curve."""
    smoke: bool = False
    """Allow a pool or validation file whose ``split`` attribute is not the expected
    one. Smoke tests only; a real run must never set it."""

    init: InitConfig = field(default_factory=InitConfig)
    base: Dict[str, Any] = field(default_factory=dict)
    """:class:`SourceSpec` of the records M0 was trained on; replayed every cycle."""
    pool: Dict[str, Any] = field(default_factory=dict)
    """:class:`SourceSpec` of the unlabelled pool the strategy acquires from."""
    validation_source: Dict[str, Any] = field(default_factory=dict)
    """:class:`SourceSpec` of the validation set; never trained on."""
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    candidates: PartConfig = field(default_factory=lambda: PartConfig(
        name="pool_subsample", params={"fraction": 0.15, "of": "initial", "discard_unselected": True}))
    scorer: PartConfig = field(default_factory=lambda: PartConfig(name="difficulty"))
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    labels: PartConfig = field(default_factory=lambda: PartConfig(name="pool_reveal"))
    stopping: PartConfig = field(default_factory=lambda: PartConfig(name="fixed_epochs"))
    sampler: SamplerConfig = field(default_factory=SamplerConfig)

    learning_rate: float = 1.0e-4
    """The loop's learning rate. Its own key, never inherited from the model's
    training YAML: that one holds the peak rate of the schedule M0 was trained with."""
    lr_schedule: str = "constant"
    lr_min: float = 0.0
    warmup_epochs: int = 0
    training_overrides: Dict[str, Any] = field(default_factory=dict)
    """Keys of :class:`TrainingConfig` laid over the model's own training YAML,
    except those in :data:`RESERVED_TRAINING_KEYS`, which the loop sets itself."""

    gamma_params: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_GAMMA_PARAMS))
    gamma_resolution_mm: List[float] = field(default_factory=lambda: [2.0, 2.0, 2.0])
    gamma_cutoff_percent: float = 10.0
    gamma_backend: str = "torch"

    def __post_init__(self) -> None:
        if self.lr_schedule not in FIXED_LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {FIXED_LR_SCHEDULES}, got {self.lr_schedule!r}")
        validate_warmup(self.warmup_epochs, self.epochs_per_cycle)
        if self.n_cycles < 0 or self.epochs_per_cycle <= 0:
            raise ValueError("n_cycles must be >= 0 and epochs_per_cycle positive")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        monitor = str(getattr(self.stopping, "params", {}).get("monitor", ""))
        if monitor.startswith("metrics_subsample.gpr") and not self.validation.gamma_on_cadence:
            raise ValueError(f"stopping.params.monitor {monitor!r} needs gamma on the cadence; set "
                             "validation.gamma_on_cadence: true or monitor a value that does not")
        reserved = sorted(set(self.training_overrides) & set(RESERVED_TRAINING_KEYS))
        if reserved:
            raise ValueError(f"`training_overrides` may not set {reserved}: the loop derives them "
                             "from its own keys (learning_rate, seed, device_index, base, gamma_*)")

    # ── Construction ────────────────────────────────────────────────────────

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ALTrainingLoopConfig":
        raw = dict(raw)
        unknown = sorted(set(raw) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown config keys {unknown}")
        blocks = {"init": InitConfig, "validation": ValidationConfig, "candidates": PartConfig,
                  "scorer": PartConfig, "strategy": StrategyConfig, "labels": PartConfig,
                  "stopping": PartConfig, "sampler": SamplerConfig}
        for key, block_cls in blocks.items():
            if key in raw and not isinstance(raw[key], block_cls):
                raw[key] = _block(block_cls, raw[key], key)
        return cls(**raw)

    # ── Derived objects ─────────────────────────────────────────────────────

    def source(self, which: str) -> SourceSpec:
        """The :class:`SourceSpec` of ``base``, ``pool`` or ``validation_source``."""
        raw = dict(getattr(self, which))
        if not raw.get("h5_path"):
            raise ValueError(f"`{which}.h5_path` is not set")
        raw.setdefault("name", which)
        return _block(SourceSpec, raw, which)

    def training_config(self) -> TrainingConfig:
        """The model's own training settings with ``training_overrides`` on top,
        pointed at the base source. The exclusion list of the original run is
        dropped: the loop names its records explicitly through ``ids_csv``."""
        if not self.init.training_config:
            raise ValueError("`init.training_config` is not set")
        raw = load_yaml_config(Path(self.init.training_config))
        valid = {f.name for f in fields(TrainingConfig)}
        unknown = sorted(set(self.training_overrides) - valid)
        if unknown:
            raise ValueError(f"unknown keys in `training_overrides`: {unknown}")
        block = {k: v for k, v in raw.items() if k in valid}
        block.update(self.training_overrides)
        block.update(learning_rate=self.learning_rate,
                     dataset_path=self.source("base").h5_path, excluded_indexes_file="",
                     seed=self.seed, runs_dir=self.runs_dir,
                     device_index=self.device_index if self.device_index is not None else 0,
                     gamma_params=dict(self.gamma_params),
                     checkpoint_every_n_epochs=self.checkpoint_every_n_epochs,
                     gpr_resolution_mm=tuple(self.gamma_resolution_mm))
        if "input_shape" in block and block["input_shape"] is not None:
            block["input_shape"] = tuple(block["input_shape"])
        return TrainingConfig(**block)

    def metric_settings(self) -> MetricSettings:
        cfg = self.training_config()
        return MetricSettings(scale=dict(cfg.scale), gamma_params=dict(self.gamma_params),
                              resolution_mm=tuple(self.gamma_resolution_mm),
                              gamma_cutoff_percent=self.gamma_cutoff_percent,
                              gamma_backend=self.gamma_backend,
                              lps_dx_mm=cfg.lps_dx_mm, lps_dy_mm=cfg.lps_dy_mm)
