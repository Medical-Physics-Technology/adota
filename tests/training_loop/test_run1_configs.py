"""The two arm configs of the first active-learning experiment stay one design.

``config_al_run1_topk.yaml`` and ``config_al_run1_random.yaml`` are two full files, so
they can drift apart. These tests read both through the loop's own config class (no
dataset, no checkpoint) and pin what the experiment was agreed to be.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest

from src.active_learning.training_loop.config import ALTrainingLoopConfig
from src.evaluation.cli import load_yaml_config

CONFIG_DIR = Path(__file__).resolve().parents[2] / "scripts" / "training"
TOPK = CONFIG_DIR / "config_al_run1_topk.yaml"
RANDOM = CONFIG_DIR / "config_al_run1_random.yaml"


def _load(path: Path) -> ALTrainingLoopConfig:
    return ALTrainingLoopConfig.from_dict(load_yaml_config(path))


def test_the_arms_differ_only_in_scorer_and_strategy():
    topk, random = asdict(_load(TOPK)), asdict(_load(RANDOM))
    differing = sorted(key for key in topk if topk[key] != random[key])
    assert differing == ["scorer", "strategy"]
    assert topk["scorer"]["name"] == "difficulty" and random["scorer"] == {"name": "none", "params": {}}
    assert topk["strategy"].pop("name") == "score_topk" and random["strategy"].pop("name") == "random"
    assert topk["strategy"] == random["strategy"]


@pytest.mark.parametrize("path", [TOPK, RANDOM], ids=["topk", "random"])
def test_the_agreed_design(path):
    cfg = _load(path)
    assert cfg.n_cycles == 4 and cfg.epochs_per_cycle == 25
    assert cfg.stopping.name == "fixed_epochs"                     # no early stopping: equal budget per cycle
    assert cfg.candidates.name == "whole_pool"                     # the pool shrinks only by what was picked
    assert cfg.strategy.batch_fraction == 0.15 and cfg.strategy.batch_size is None
    assert cfg.strategy.batch(20000) == 3000                       # 15 percent of the pool at cycle 1
    assert cfg.validation.eval_every_n_epochs == 1                 # RDE every epoch
    assert cfg.validation.gamma_on_cadence is False                # gamma at the end of each cycle only
    # No beamlet with the analytic peak outside the crop, in the pool or in the validation set.
    assert cfg.source("pool").ids_csv.endswith("_train_peak_inside_crop_ids.csv")
    assert cfg.source("validation_source").ids_csv.endswith("_validation_peak_inside_crop_ids.csv")
    assert cfg.sampler.new_data_share == 0                         # plain shuffle of base plus acquired
    assert cfg.sampler.max_new_repeats_per_epoch is None
    assert cfg.training_overrides == {"batch_size": 56}
    assert cfg.learning_rate == pytest.approx(3.0e-5) and cfg.lr_schedule == "constant"
    assert not cfg.init.restore_optimizer and not cfg.smoke
    assert cfg.init.checkpoint.endswith("ADoTA_EXP0019_final_attndrop0/best_model.pth")
    assert cfg.source("pool").expected_split == "train"
    assert cfg.source("validation_source").expected_split == "validation"
