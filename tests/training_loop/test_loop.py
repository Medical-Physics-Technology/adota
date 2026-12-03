"""The active-learning training loop end to end, on CPU, with synthetic HDF5 files
and a tiny model: cycle 0, two acquisition cycles, the ledger, the manifests, the
resume (complete, uncommitted, extended, interrupted), an early stop and the dry
run; plus the fast checks of the configuration, the source guards and the run
directory's bookkeeping.

The end-to-end tests are marked ``slow``: the metric set runs gamma on CPU.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from scripts.training.al_training_loop import build_config, resume_config
from src.active_learning.training_loop.config import ALTrainingLoopConfig, StrategyConfig
from src.active_learning.training_loop.interfaces import SourceSpec
from src.active_learning.training_loop.loop import (
    _assert_disjoint,
    _assert_energy,
    _offered_ids,
    build_parts,
    dry_run,
    load_run_inputs,
    run_loop,
)
from src.active_learning.training_loop.run_state import (
    commit_cycle,
    committed_cycles,
    finished_in_log,
    start_or_resume,
    update_run_manifest,
)
from src.active_learning.training_loop.sources import assert_scale
from src.schemas.configs import TrainingConfig
from src.training.factory import build_adota_model
from tests.retrospective.conftest import write_dataset
from tests.retrospective.test_loop import TINY_TRAINING

BASE_IDS = [f"base{i:02d}" for i in range(8)]
POOL_IDS = [f"pool{i:02d}" for i in range(12)]
VAL_IDS = [f"val{i:02d}" for i in range(4)]


def _dataset(path: Path, ids, seed: int, split: str | None = None) -> Path:
    write_dataset(path, ids, seed=seed)
    if split is not None:
        with h5py.File(path, "a") as handle:
            handle.attrs["split"] = split
    return path


def make_config(tmp_path: Path, **overrides) -> ALTrainingLoopConfig:
    """A tiny M0 (random weights), three synthetic sources and the default parts."""
    training_yaml = tmp_path / "m0_config.yaml"
    training_yaml.write_text(yaml.safe_dump(dict(TINY_TRAINING)))
    checkpoint = tmp_path / "m0.pth"
    if not checkpoint.exists():
        tiny = dict(TINY_TRAINING, input_shape=tuple(TINY_TRAINING["input_shape"]))
        model = build_adota_model(TrainingConfig(**tiny), torch.device("cpu"))
        torch.save(model.state_dict(), checkpoint)
        _dataset(tmp_path / "base.h5", BASE_IDS, seed=1)
        _dataset(tmp_path / "pool.h5", POOL_IDS, seed=2, split="train")
        _dataset(tmp_path / "val.h5", VAL_IDS, seed=3, split="validation")
    raw = {
        "experiment": "test", "runs_dir": str(tmp_path / "runs"), "seed": 7, "device_index": -1,
        "n_cycles": 2, "epochs_per_cycle": 1, "checkpoint_every_n_epochs": 1, "learning_rate": 1e-4,
        "init": {"checkpoint": str(checkpoint), "training_config": str(training_yaml)},
        "base": {"name": "v3", "h5_path": str(tmp_path / "base.h5")},
        "pool": {"name": "pool", "h5_path": str(tmp_path / "pool.h5"), "expected_split": "train"},
        "validation_source": {"name": "pool_val", "h5_path": str(tmp_path / "val.h5"),
                              "expected_split": "validation"},
        "validation": {"subsample_size": 2, "eval_every_n_epochs": 1},
        "candidates": {"name": "pool_subsample", "params": {"fraction": 0.5, "of": "initial"}},
        "scorer": {"name": "difficulty", "params": {"n_workers": 1}},
        "strategy": {"name": "score_topk", "batch_size": 2, "batch_fraction": None},
        "labels": {"name": "pool_reveal", "params": {"default_mc_seconds": 3.0}},
        "sampler": {"new_data_share": 0.25},
    }
    raw.update(overrides)
    return ALTrainingLoopConfig.from_dict(raw)


# ── Configuration ───────────────────────────────────────────────────────────


def test_gamma_is_off_the_cadence_unless_asked_for():
    assert ALTrainingLoopConfig().validation.gamma_on_cadence is False
    gpr_rule = {"name": "patience", "params": {"monitor": "metrics_subsample.gpr_mean", "mode": "max"}}
    with pytest.raises(ValueError, match="needs gamma on the cadence"):
        ALTrainingLoopConfig.from_dict({"stopping": gpr_rule})
    cfg = ALTrainingLoopConfig.from_dict({"stopping": gpr_rule, "validation": {"gamma_on_cadence": True}})
    assert cfg.validation.gamma_on_cadence


def test_config_rejects_unknown_keys_and_ambiguous_batch():
    with pytest.raises(ValueError, match="unknown config keys"):
        ALTrainingLoopConfig.from_dict({"n_cycle": 3})
    with pytest.raises(ValueError, match="unknown keys in `sampler`"):
        ALTrainingLoopConfig.from_dict({"sampler": {"share": 0.2}})
    with pytest.raises(ValueError, match="exactly one"):
        StrategyConfig(batch_fraction=0.05, batch_size=10)
    with pytest.raises(ValueError, match="exactly one"):
        StrategyConfig(batch_fraction=None, batch_size=None)
    assert StrategyConfig(batch_fraction=0.05).batch(35519) == 1776
    assert StrategyConfig(batch_fraction=None, batch_size=7).batch(35519) == 7


def test_training_config_is_the_models_own_with_overrides(tmp_path):
    cfg = make_config(tmp_path, learning_rate=2e-4, training_overrides={"batch_size": 2})
    train_cfg = cfg.training_config()
    assert train_cfg.learning_rate == 2e-4 and train_cfg.batch_size == 2
    assert train_cfg.enc_features == TINY_TRAINING["enc_features"]
    assert train_cfg.excluded_indexes_file == "" and train_cfg.dataset_path.endswith("base.h5")
    with pytest.raises(ValueError, match="training_overrides"):
        make_config(tmp_path, training_overrides={"batch_siz": 2}).training_config()


def test_the_learning_rate_is_never_the_models_own(tmp_path):
    """M0's YAML holds the peak rate of its own schedule (1e-3 in the tiny one); the
    loop's rate is its own key, with or without a ``training_overrides`` block."""
    assert make_config(tmp_path).training_config().learning_rate == 1e-4
    assert make_config(tmp_path, training_overrides={"num_workers": 0}).training_config().learning_rate == 1e-4
    for reserved in ("learning_rate", "seed", "dataset_path"):
        with pytest.raises(ValueError, match="may not set"):
            make_config(tmp_path, training_overrides={reserved: 1})


def test_cli_precedence_and_resume_config(tmp_path):
    make_config(tmp_path)                                   # writes the tiny M0 and its YAML
    yaml_path = tmp_path / "loop.yaml"
    yaml_path.write_text(yaml.safe_dump({"seed": 5, "n_cycles": 3, "sampler": {"new_data_share": 0.1},
                                         "strategy": {"name": "random", "batch_size": 2,
                                                      "batch_fraction": None}}))
    cfg = build_config(yaml_path, ["sampler.new_data_share=0.4", "n_cycles=4"], strategy="score_topk",
                       n_cycles=None, seed=9)
    assert cfg.seed == 9 and cfg.n_cycles == 4            # option > --set > YAML
    assert cfg.sampler.new_data_share == 0.4 and cfg.strategy.name == "score_topk"
    assert cfg.strategy.batch_size == 2 and cfg.epochs_per_cycle == 5      # YAML, then the default

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"seed": 9, "n_cycles": 4,
                                                         "sampler": {"new_data_share": 0.4}}))
    resumed = resume_config(run_dir, n_cycles=6)
    assert resumed.seed == 9 and resumed.sampler.new_data_share == 0.4 and resumed.n_cycles == 6
    with pytest.raises(FileNotFoundError):
        resume_config(tmp_path / "nothing")


def test_inputs_refuse_a_wrong_split_and_unknown_parts(tmp_path):
    cfg = make_config(tmp_path)
    inputs = load_run_inputs(cfg)
    assert len(inputs.base) == 8 and len(inputs.pool) == 12 and inputs.batch == 2
    assert len(inputs.validation_ids) == 4 and len(inputs.subsample_ids) == 2

    swapped = make_config(tmp_path, pool={"h5_path": str(tmp_path / "val.h5"), "expected_split": "train"})
    with pytest.raises(ValueError, match="split"):
        load_run_inputs(swapped)
    unguarded = make_config(tmp_path, pool={"h5_path": str(tmp_path / "pool.h5")})
    with pytest.raises(ValueError, match="expected_split"):
        load_run_inputs(unguarded)
    same_file = make_config(tmp_path, smoke=True, validation_source={"h5_path": str(tmp_path / "pool.h5")})
    with pytest.raises(ValueError, match="records are in both"):
        load_run_inputs(same_file)
    with pytest.raises(ValueError, match="unknown strategy"):
        build_parts(make_config(tmp_path, strategy={"name": "nope", "batch_size": 2,
                                                    "batch_fraction": None}))
    with pytest.raises(ValueError, match="unknown label provider"):
        build_parts(make_config(tmp_path, labels={"name": "nope"}))


def test_source_guards(tmp_path):
    a, b = SourceSpec("pool", str(tmp_path / "a.h5")), SourceSpec("val", str(tmp_path / "b.h5"))
    pool = pd.DataFrame({"sample_id": ["p1", "p2"], "patient": ["A", "B"], "energy_mev": [100.0, 251.0]})
    val = pd.DataFrame({"sample_id": ["v1"], "patient": ["B"], "energy_mev": [120.0]})
    with pytest.raises(ValueError, match="1 patients are in both"):
        _assert_disjoint(a, pool, b, val, smoke=False)
    _assert_disjoint(a, pool, b, val, smoke=True)                     # a smoke run only warns
    _assert_disjoint(a, pool, b, val, smoke=False, patients=False)    # base against pool
    _assert_disjoint(a, pool, b, val.assign(patient="C"), smoke=False)
    with pytest.raises(ValueError, match="above 250"):
        _assert_energy(a, pool, 250.0)
    _assert_energy(a, pool, None)

    scale = {"min_ds": 0.0, "max_ds": 2.0, "min_ct": -1024, "max_ct": 3071}
    spec = SourceSpec("pool", str(tmp_path / "scaled.h5"))
    with h5py.File(spec.h5_path, "w") as handle:
        handle.attrs["scale_json"] = json.dumps(scale)
    assert assert_scale(spec, scale)
    with pytest.raises(ValueError, match="another scale"):
        assert_scale(spec, {**scale, "max_ds": 3.0})
    with h5py.File(spec.h5_path, "w"):
        pass
    assert not assert_scale(spec, scale)                              # nothing recorded, nothing checked


# ── The run directory ───────────────────────────────────────────────────────


def test_cycle_commits_never_shrink_the_manifest(tmp_path):
    cfg = make_config(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    identity = {"inputs": {"batch": 2}, "init_checkpoint_sha256": "abc"}
    assert not start_or_resume(cfg, run_dir, identity, {}, cfg.training_config())
    for cycle in (0, 1, 2):
        commit_cycle(run_dir, {"cycle": cycle, "checkpoint": f"c{cycle}.pth"})
    assert sorted(committed_cycles(run_dir)) == [0, 1, 2]

    # A resume refreshes the manifest from the commits; it cannot lose cycles 1 and 2.
    assert start_or_resume(make_config(tmp_path, n_cycles=7, device_index=0), run_dir, identity, {},
                           cfg.training_config())
    update_run_manifest(run_dir, status="running")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert [c["cycle"] for c in manifest["cycles"]] == [0, 1, 2] and manifest["status"] == "running"
    assert manifest["training_config"]["learning_rate"] == 1e-4

    with pytest.raises(RuntimeError, match="different config"):
        start_or_resume(make_config(tmp_path, seed=8), run_dir, identity, {}, cfg.training_config())
    with pytest.raises(RuntimeError, match="different `init_checkpoint_sha256`"):
        start_or_resume(cfg, run_dir, {**identity, "init_checkpoint_sha256": "other"}, {},
                        cfg.training_config())


def test_a_finished_cycle_is_recognised_in_the_log(tmp_path):
    run_dir, checkpoints = tmp_path / "run", tmp_path / "run" / "checkpoints" / "cycle_01"
    checkpoints.mkdir(parents=True)
    rows = [{"cycle": 1, "epoch_in_cycle": 0, "cumulative_epoch": 3, "cycle_boundary": False,
             "train_time_s": 10.0, "epoch_time_s": 12.0},
            {"cycle": 1, "epoch_in_cycle": 1, "cumulative_epoch": 4, "cycle_boundary": False,
             "train_time_s": 10.0, "epoch_time_s": 12.0},
            {"cycle": 1, "epoch_in_cycle": 1, "cumulative_epoch": 4, "cycle_boundary": True,
             "evaluation_only": True, "stopped_early": True, "metrics_full": {"gpr_mean": 0.9},
             "metrics_subsample": {"gpr_mean": 0.8}}]
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows[:2]) + "\n")
    torch.save({"epoch": 1}, checkpoints / "last.pth")
    assert finished_in_log(run_dir, 1, checkpoints) is None          # no end-of-cycle evaluation yet

    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    result = finished_in_log(run_dir, 1, checkpoints)
    assert result["cumulative_epoch_end"] == 5 and result["epochs_trained"] == 2
    assert result["stopped_early"] and result["recovered_from_log"]
    assert result["metrics_full"] == {"gpr_mean": 0.9} and result["train_seconds"] == 20.0

    torch.save({"epoch": 0}, checkpoints / "last.pth")              # the log is ahead of the checkpoint
    assert finished_in_log(run_dir, 1, checkpoints) is None
    assert finished_in_log(run_dir, 2, checkpoints) is None


# ── End to end ──────────────────────────────────────────────────────────────


def _rows(run_dir: Path):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.slow
def test_two_cycles_end_to_end_and_resume(tmp_path):
    cfg = make_config(tmp_path)
    run_dir = tmp_path / "runs" / "arm"
    run_dir.mkdir(parents=True)
    cycles = run_loop(cfg, run_dir)

    # Cycle 0 is M0 on the validation set; then two cycles of two records each.
    assert [c["cycle"] for c in cycles] == [0, 1, 2]
    assert cycles[0]["n_acquired"] == 0 and cycles[0]["metrics_full"]["n"] == 4.0
    assert [c["n_train"] for c in cycles] == [8, 10, 12]
    assert [c["n_acquired"] for c in cycles[1:]] == [2, 4]
    assert [c["cumulative_epochs"] for c in cycles] == [0, 1, 2]
    assert cycles[2]["mc_seconds_cumulative"] == pytest.approx(12.0)
    assert cycles[1]["batch_mix"]["mode"] == "weighted" and not cycles[1]["stopped_early"]

    # The ledger: four distinct pool records, none from the validation set, and
    # the second cycle never re-selects the first cycle's picks.
    ledger = pd.read_csv(run_dir / "ledger" / "acquisitions.csv")
    assert len(ledger) == 4 and ledger["sample_id"].is_unique
    assert set(ledger["sample_id"]) <= set(POOL_IDS)
    assert ledger.groupby("cycle").size().tolist() == [2, 2]
    for cycle in (1, 2):
        candidates = pd.read_csv(run_dir / "cycles" / f"cycle_{cycle:02d}" / "candidates.csv")
        assert len(candidates) == 6                                   # 0.5 of the initial 12
        picked = ledger[ledger["cycle"] == cycle]
        top = candidates.nlargest(2, "score")["sample_id"]
        assert set(picked["sample_id"]) == set(top)                   # score_topk of the candidates
    second = pd.read_csv(run_dir / "cycles" / "cycle_02" / "candidates.csv")
    assert not set(second["sample_id"]) & set(ledger[ledger["cycle"] == 1]["sample_id"])

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["kind"] == "al_training_loop"
    assert manifest["parts"]["labels"]["name"] == "pool_reveal"
    assert Path(cycles[2]["checkpoint"]).exists()
    rows = _rows(run_dir)
    assert [r["cycle"] for r in rows] == [0, 1, 2] and rows[0]["evaluation_only"]
    assert rows[2]["n_acquired"] == 4 and rows[2]["cycle_boundary"]

    # Resuming a complete run trains nothing and selects nothing.
    again = run_loop(cfg, run_dir)
    assert [c["checkpoint_sha256"] for c in again[1:]] == [c["checkpoint_sha256"] for c in cycles[1:]]
    assert len(_rows(run_dir)) == 3
    assert len(pd.read_csv(run_dir / "ledger" / "acquisitions.csv")) == 4

    # Cycle 2 trained, but the run died before committing it: the rerun rebuilds its
    # result from the log, trains nothing, and the manifest keeps cycles 0 and 1.
    (run_dir / "cycles" / "cycle_02" / "manifest.json").unlink()
    recovered = run_loop(cfg, run_dir)
    assert len(_rows(run_dir)) == 3 and recovered[2]["recovered_from_log"]
    # nan_ok: the tiny model may leave dR80 undefined, and NaN never equals NaN.
    assert recovered[2]["metrics_full"] == pytest.approx(cycles[2]["metrics_full"], nan_ok=True)
    assert recovered[2]["cumulative_epochs"] == 2 and recovered[2]["epochs_trained"] == 1
    assert recovered[2]["checkpoint_sha256"] == cycles[2]["checkpoint_sha256"]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert [c["cycle"] for c in manifest["cycles"]] == [0, 1, 2]

    # Extending the run adds a cycle on top of the restored cycle-2 state.
    extended = run_loop(make_config(tmp_path, n_cycles=3), run_dir)
    assert [c["cycle"] for c in extended] == [0, 1, 2, 3]
    assert extended[3]["n_acquired"] == 6 and extended[3]["cumulative_epochs"] == 3
    assert [r["cycle"] for r in _rows(run_dir)] == [0, 1, 2, 3]
    assert pd.read_csv(run_dir / "ledger" / "acquisitions.csv")["sample_id"].is_unique

    # A run directory is tied to the configuration it was started with.
    with pytest.raises(RuntimeError, match="different config"):
        run_loop(make_config(tmp_path, n_cycles=3, strategy={"name": "random", "batch_size": 2,
                                                             "batch_fraction": None}), run_dir)
    with pytest.raises(RuntimeError, match="different config"):
        run_loop(make_config(tmp_path, n_cycles=3, seed=8), run_dir)


@pytest.mark.slow
def test_an_interrupted_cycle_keeps_its_selection(tmp_path):
    """Cycle 1 is acquired, then the run dies before any checkpoint is written:
    the rerun must reuse the ledger's selection rather than draw a new one."""
    cfg = make_config(tmp_path, n_cycles=1)
    run_dir = tmp_path / "runs" / "arm"
    run_dir.mkdir(parents=True)
    run_loop(cfg, run_dir)
    before = pd.read_csv(run_dir / "ledger" / "acquisitions.csv")
    (run_dir / "cycles" / "cycle_01" / "manifest.json").unlink()
    for checkpoint in (run_dir / "checkpoints" / "cycle_01").glob("*.pth"):
        checkpoint.unlink()

    cycles = run_loop(cfg, run_dir)
    after = pd.read_csv(run_dir / "ledger" / "acquisitions.csv")
    assert after["sample_id"].tolist() == before["sample_id"].tolist()
    assert cycles[1]["n_acquired"] == 2 and Path(cycles[1]["checkpoint"]).exists()


@pytest.mark.slow
def test_a_stopping_rule_ends_the_cycle_early(tmp_path):
    """``min_delta`` so large that nothing counts as an improvement: the first
    epoch sets the reference, the second one exhausts a patience of one."""
    cfg = make_config(tmp_path, n_cycles=1, epochs_per_cycle=4, evaluate_initial=False,
                      stopping={"name": "patience", "params": {"patience": 1, "min_delta": 1e9}})
    run_dir = tmp_path / "runs" / "arm"
    run_dir.mkdir(parents=True)
    cycles = run_loop(cfg, run_dir)
    assert len(cycles) == 1 and cycles[0]["stopped_early"]
    assert cycles[0]["epochs_trained"] == 2 and cycles[0]["cumulative_epochs"] == 2
    assert cycles[0]["metrics_full"]["n"] == 4.0          # the whole validation set, at the stop
    rows = _rows(run_dir)
    assert [r.get("evaluation_only", False) for r in rows] == [False, False, True]
    # Gamma is not part of the per-epoch metrics: RDE is logged, gamma only at the cycle's end.
    for row in rows[:2]:
        assert row["metrics_subsample"]["n_gpr"] == 0.0 and row["metrics_subsample"]["n"] == 2.0
        assert np.isfinite(row["metrics_subsample"]["rde_pct_mean"]) and row["metrics_full"] is None
    names = sorted(p.name for p in (run_dir / "validation").iterdir())
    assert [n for n in names if "subsample" in n] == ["cycle_01_epoch_0000_subsample_no_gamma.csv",
                                                      "cycle_01_epoch_0001_subsample_no_gamma.csv"]
    assert [n for n in names if "full_gamma" in n] == [f"cycle_01_full_gamma_{rows[-1]['gamma_label']}.csv"]
    assert rows[-1]["stopped_early"] and rows[-1]["cycle_boundary"]
    assert rows[-1]["val_loss"] == pytest.approx(rows[-2]["val_loss"], nan_ok=True)
    assert rows[-1]["lr"] == rows[-2]["lr"]


def test_offered_candidates_are_read_back_from_earlier_cycles(tmp_path):
    for cycle, ids in ((1, ["a", "b"]), (2, ["c"]), (3, ["d"])):
        folder = tmp_path / "cycles" / f"cycle_{cycle:02d}"
        folder.mkdir(parents=True)
        pd.DataFrame({"sample_id": ids, "score": 0.0}).to_csv(folder / "candidates.csv", index=False)
    assert _offered_ids(tmp_path, 1) == []
    assert _offered_ids(tmp_path, 3) == ["a", "b", "c"]            # cycles before the third only


def test_dry_run_selects_and_trains_nothing(tmp_path):
    cfg = make_config(tmp_path)
    out = tmp_path / "dry"
    record = dry_run(cfg, out)
    assert record["n_candidates"] == 6 and record["n_selected"] == 2
    assert [row["n_new"] for row in record["batch_mix"]] == [2, 4]
    assert (out / "cycles" / "cycle_01" / "candidates.csv").exists()
    assert not (out / "ledger").exists() and not (out / "checkpoints").exists()
