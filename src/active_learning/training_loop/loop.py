"""The active-learning training loop: one arm, from a trained model.

A run is::

    load M0, measure it on the validation set                       (cycle 0)
    for cycle in 1..n_cycles:
        candidates = candidate_source.draw(remaining pool)          acquisition
        scored     = scorer.score(candidates)
        selected   = strategy(scored, k)
        batch      = label_provider.label(selected)   -> ledger
        train on base + everything acquired so far                  training
        until the stopping rule or epochs_per_cycle ends the cycle
        validate, write the cycle manifest

The loop names no implementation. The four acquisition parts and the stopping
rule are built by name from the registries of :mod:`.interfaces`; a new strategy
or a Monte Carlo label provider is a registered class plus a line of YAML.

Everything is resumable; :mod:`.run_state` holds the bookkeeping. The ledger
write is the commit point of an acquisition: a cycle whose ledger entry exists is
never re-selected, and its random draws are a function of ``(seed, cycle)``
alone, so a crash before that point repeats the same selection. The cycle
manifest is the commit point of a cycle: a cycle that has one is never trained
again; an interrupted one continues from its ``last.pth``.

The epoch itself is not reimplemented: :func:`train_cycle` of the retrospective
benchmark runs it, so the loss, the validation cadence, the metric set and the
checkpoints are the ones every earlier run used.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# Importing the implementation modules is what registers them.
from src.active_learning.retrospective.loop import _resume_epoch, _sha256, _timings
from src.active_learning.retrospective.sampling import available_strategies, select, selection_fingerprint
from src.active_learning.retrospective.scoring import score_distribution
from src.active_learning.retrospective.trainer import (
    CycleSpec,
    StopCycle,
    TrainState,
    ValidationBundle,
    build_train_state,
    restore_train_state,
    train_cycle,
    verify_state_matches_checkpoint,
)
from src.active_learning.retrospective.validation import (
    draw_eval_subsample,
    evaluate_loss,
    evaluate_metrics,
    summarise_metrics,
)
from src.active_learning.training_loop import candidates as _candidates  # noqa: F401
from src.active_learning.training_loop import labelling as _labelling  # noqa: F401
from src.active_learning.training_loop import scoring as _scoring  # noqa: F401
from src.active_learning.training_loop import stopping as _stopping  # noqa: F401
from src.active_learning.training_loop.config import ALTrainingLoopConfig
from src.active_learning.training_loop.interfaces import (
    CANDIDATE_SOURCES,
    LABEL_PROVIDERS,
    SCORERS,
    STOPPING_RULES,
    CandidateScorer,
    CandidateSource,
    CycleContext,
    H5Records,
    LabelProvider,
    SourceSpec,
    StoppingRule,
)
from src.active_learning.training_loop.ledger import Ledger
from src.active_learning.training_loop.run_state import (
    commit_cycle,
    committed_cycles,
    cycle_dir,
    finished_in_log,
    start_or_resume,
    update_run_manifest,
)
from src.active_learning.training_loop.sources import (
    assert_scale,
    assert_split,
    batch_mix,
    read_ids,
    source_metadata,
    training_loader,
    validation_loader,
)
from src.evaluation.cli import resolve_device
from src.training.checkpoints import CheckpointManager
from src.training.logging_utils import log_phase
from src.training.loop import resolve_weights
from src.training.run_dir import MetricsLog
from src.utils.serialization import NumpyEncoder

logger = logging.getLogger(__name__)


# ── Parts and inputs ────────────────────────────────────────────────────────


@dataclass
class Parts:
    """The pluggable parts of one arm, built by name from the config."""

    candidates: CandidateSource
    scorer: CandidateScorer
    labels: LabelProvider
    stopping: StoppingRule

    def describe(self) -> Dict[str, Any]:
        return {"candidates": self.candidates.describe(), "scorer": self.scorer.describe(),
                "labels": self.labels.describe(), "stopping": self.stopping.describe()}


def build_parts(cfg: ALTrainingLoopConfig) -> Parts:
    if cfg.strategy.name not in available_strategies():
        raise ValueError(f"unknown strategy {cfg.strategy.name!r}; registered: {available_strategies()}")
    return Parts(candidates=CANDIDATE_SOURCES.build(cfg.candidates.name, **cfg.candidates.params),
                 scorer=SCORERS.build(cfg.scorer.name, **cfg.scorer.params),
                 labels=LABEL_PROVIDERS.build(cfg.labels.name, **cfg.labels.params),
                 stopping=STOPPING_RULES.build(cfg.stopping.name, **cfg.stopping.params))


@dataclass
class RunInputs:
    """The three record sources of a run, read and checked once."""

    base: H5Records
    pool_spec: SourceSpec
    pool: pd.DataFrame
    """One row per pool record: ``sample_id`` plus the metadata the fingerprints use."""
    validation_spec: SourceSpec
    validation_ids: List[str]
    subsample_ids: List[str]
    batch: int
    """``k``: records acquired per cycle."""

    def fingerprint(self) -> Dict[str, Any]:
        def digest(ids: List[str]) -> str:
            return hashlib.sha256("\n".join(ids).encode()).hexdigest()

        return {"base": {"h5_path": self.base.h5_path, "n": len(self.base),
                         "ids_sha256": digest(list(self.base.ids))},
                "pool": {"h5_path": self.pool_spec.h5_path, "n": int(len(self.pool)),
                         "ids_sha256": digest(self.pool["sample_id"].tolist())},
                "validation": {"h5_path": self.validation_spec.h5_path, "n": len(self.validation_ids),
                               "ids_sha256": digest(self.validation_ids),
                               "subsample_n": len(self.subsample_ids),
                               "subsample_sha256": digest(self.subsample_ids)},
                "batch": self.batch}


def load_run_inputs(cfg: ALTrainingLoopConfig) -> RunInputs:
    """Read the three sources and refuse the run if they could leak into each other."""
    base_spec, pool_spec, val_spec = (cfg.source(w) for w in ("base", "pool", "validation_source"))
    train_cfg = cfg.training_config()
    for spec in (pool_spec, val_spec):
        if spec.expected_split is None and not cfg.smoke:
            raise ValueError(f"`{spec.name}`: set expected_split, so a file of the wrong split is refused")
    for spec in (base_spec, pool_spec, val_spec):
        found = assert_split(spec, allow_mismatch=cfg.smoke)
        assert_scale(spec, train_cfg.scale)
        logger.info("source %s: %s (split attribute: %s)", spec.name, spec.h5_path, found)
    base_ids, pool_ids, val_ids = read_ids(base_spec), read_ids(pool_spec), read_ids(val_spec)
    if cfg.validation.max_records is not None and cfg.validation.max_records < len(val_ids):
        keep = np.random.default_rng(cfg.validation.subsample_seed).choice(
            len(val_ids), size=cfg.validation.max_records, replace=False)
        val_ids = [val_ids[i] for i in sorted(keep)]
    frames = {spec.name: (spec, source_metadata(spec, ids))
              for spec, ids in ((base_spec, base_ids), (pool_spec, pool_ids), (val_spec, val_ids))}
    for spec, frame in frames.values():
        _assert_energy(spec, frame, train_cfg.max_energy_mev)
    _assert_disjoint(*frames[base_spec.name], *frames[pool_spec.name], smoke=cfg.smoke, patients=False)
    for name in (base_spec.name, pool_spec.name):
        _assert_disjoint(*frames[name], *frames[val_spec.name], smoke=cfg.smoke)
    size = min(cfg.validation.subsample_size, len(val_ids))
    pool = frames[pool_spec.name][1]
    return RunInputs(
        base=H5Records(source=base_spec.name, h5_path=base_spec.h5_path, ids=tuple(base_ids)),
        pool_spec=pool_spec, pool=pool, validation_spec=val_spec, validation_ids=val_ids,
        subsample_ids=draw_eval_subsample(val_ids, size, cfg.validation.subsample_seed),
        batch=cfg.strategy.batch(len(pool)))


def _assert_disjoint(spec_a: SourceSpec, a: pd.DataFrame, spec_b: SourceSpec, b: pd.DataFrame, *,
                     smoke: bool, patients: bool = True) -> None:
    """Two sources must share no record and, with ``patients``, no patient.

    Record ids are only comparable inside one file. Patients are compared by the
    ``patient`` column, which for a pool export is the pool's patient id; two
    sources that name patients differently (the v3 file hashes the image grid)
    cannot be compared, and that is logged rather than passed over in silence.
    """
    pair = f"{spec_a.name!r} and {spec_b.name!r}"
    if Path(spec_a.h5_path).resolve() == Path(spec_b.h5_path).resolve():
        shared_ids = set(a["sample_id"]) & set(b["sample_id"])
        if shared_ids:
            raise ValueError(f"{len(shared_ids)} records are in both {pair}")
    if not patients:
        return
    known_a, known_b = set(a["patient"]) - {"unknown"}, set(b["patient"]) - {"unknown"}
    if not known_a or not known_b:
        logger.warning("%s: no patient ids on one side; patient overlap is NOT checked", pair)
        return
    shared = known_a & known_b
    if shared and not smoke:
        raise ValueError(f"{len(shared)} patients are in both {pair}, e.g. {sorted(shared)[:3]}")
    if shared:
        logger.warning("SMOKE: %d patients are shared by %s", len(shared), pair)


def _assert_energy(spec: SourceSpec, frame: pd.DataFrame, max_energy_mev: Optional[float]) -> None:
    """No record above the energy the model was trained up to (the 250 MeV cut)."""
    if max_energy_mev is None:
        return
    above = int((frame["energy_mev"] > max_energy_mev).sum())
    if above:
        raise ValueError(f"source {spec.name!r}: {above} records above {max_energy_mev} MeV; "
                         "name the records to use with ids_csv")


# ── Model state ─────────────────────────────────────────────────────────────


def build_initial_state(cfg: ALTrainingLoopConfig) -> TrainState:
    """M0 on the device: its weights, and its optimizer state when asked for."""
    train_cfg = cfg.training_config()
    state = build_train_state(train_cfg, resolve_device(cfg.device_index), lr_schedule=cfg.lr_schedule,
                              lr_min=cfg.lr_min, warmup_epochs=cfg.warmup_epochs)
    checkpoint = Path(cfg.init.checkpoint)
    if cfg.init.restore_optimizer:
        try:
            restore_train_state(state, checkpoint)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"init.restore_optimizer needs a training snapshot; {checkpoint} "
                             "is a bare state_dict") from exc
        state.best_val_loss, state.patience_counter = float("inf"), 0
        n = verify_state_matches_checkpoint(state, checkpoint)
        log_phase("INIT", f"M0 {checkpoint}: weights, optimizer and RNG restored ({n} tensors verified)")
    else:
        CheckpointManager.load_weights_only(checkpoint, model=state.model, device=state.device)
        log_phase("INIT", f"M0 {checkpoint}: weights only, fresh optimizer")
    n_params = sum(p.numel() for p in state.base_model.parameters())
    log_phase("INIT", f"device {state.device} | {n_params / 1e6:.2f} M parameters | lr "
                      f"{train_cfg.learning_rate:.2e} ({cfg.lr_schedule}) | batch {train_cfg.batch_size}")
    return state


def build_validation(cfg: ALTrainingLoopConfig, inputs: RunInputs) -> ValidationBundle:
    train_cfg, path = cfg.training_config(), inputs.validation_spec.h5_path
    return ValidationBundle(
        full_ids=list(inputs.validation_ids),
        full_loader=validation_loader(train_cfg, path, inputs.validation_ids),
        subsample_ids=list(inputs.subsample_ids),
        subsample_loader=validation_loader(train_cfg, path, inputs.subsample_ids),
        settings=cfg.metric_settings())


def evaluate_baseline(state: TrainState, validation: ValidationBundle, run_dir: Path,
                      metrics_log: MetricsLog, n_base: int, strategy: str) -> Dict[str, Any]:
    """Cycle 0: M0 on the whole validation set, before anything is acquired."""
    started = perf_counter()
    w_mse, w_ps = resolve_weights(state.config, 0, state.balancer, state.prev_val, state.device)
    val_loss = evaluate_loss(state.model, validation.full_loader, device=state.device,
                             weight_mse=float(w_mse.item()), weight_ps=float(w_ps.item()),
                             settings=validation.settings)
    frame = evaluate_metrics(state.model, validation.full_loader, validation.full_ids,
                             device=state.device, settings=validation.settings, desc="cycle 0 full V")
    label = validation.settings.gamma_label
    (run_dir / "validation").mkdir(parents=True, exist_ok=True)
    frame.to_csv(run_dir / "validation" / f"cycle_00_full_gamma_{label}.csv", index=False)
    record = {"cycle": 0, "n_train": n_base, "n_acquired": 0, "cumulative_epochs": 0,
              "mc_seconds_cumulative": 0.0, "metrics_full": summarise_metrics(frame),
              "metrics_subsample": summarise_metrics(frame, validation.subsample_ids),
              "validation_seconds": perf_counter() - started}
    metrics_log.log({"cycle": 0, "epoch_in_cycle": -1, "cumulative_epoch": -1, "n_train": n_base,
                     "strategy": strategy, "cycle_boundary": True, "evaluation_only": True,
                     "val_loss": val_loss, "metrics_full": record["metrics_full"],
                     "metrics_subsample": record["metrics_subsample"], "gamma_label": label,
                     "n_acquired": 0, "mc_seconds_cumulative": 0.0})
    return record


# ── Acquisition ─────────────────────────────────────────────────────────────


def acquire(cfg: ALTrainingLoopConfig, parts: Parts, inputs: RunInputs, remaining: pd.DataFrame,
            context: CycleContext, ledger: Optional[Ledger]) -> Dict[str, Any]:
    """One acquisition: candidates, scores, selection, labels. With a ledger the
    result is committed to it, as the last step; without one (a dry run) nothing
    is labelled."""
    started = perf_counter()
    candidates = parts.candidates.draw(remaining, context)
    scored = parts.scorer.score(candidates, context)
    record = {"n_pool_remaining": int(len(remaining)), "n_candidates": int(len(scored)),
              "scoring_seconds": perf_counter() - started}
    selected_ids = select(scored, inputs.batch, cfg.strategy.name, context.rng, **cfg.strategy.params)
    record.update(n_selected=len(selected_ids),
                  score_distribution=score_distribution(scored) if scored["score"].notna().any() else None,
                  selection_fingerprint=selection_fingerprint(scored, selected_ids))
    scored.to_csv(context.cycle_dir / "candidates.csv", index=False)
    batch = None
    if ledger is not None:
        started = perf_counter()
        chosen = scored[scored["sample_id"].isin(set(selected_ids))].reset_index(drop=True)
        batch = parts.labels.label(chosen, context)
        record.update(n_labelled=batch.n_labelled, labelling=batch.info,
                      labelling_seconds=perf_counter() - started,
                      mc_seconds=float(np.nansum(batch.costs["mc_seconds"].to_numpy(dtype=float))))
    (context.cycle_dir / "selection.json").write_text(json.dumps(record, indent=2, cls=NumpyEncoder))
    if batch is not None:
        ledger.record_cycle(context.cycle, cfg.strategy.name, scored, selected_ids, batch)
    return record


def _offered_ids(run_dir: Path, cycle: int) -> List[str]:
    """Every record that was a candidate in a cycle before ``cycle``, read back
    from the ``candidates.csv`` each acquisition writes."""
    offered: List[str] = []
    for earlier in range(1, cycle):
        path = Path(run_dir) / "cycles" / f"cycle_{earlier:02d}" / "candidates.csv"
        if path.exists():
            offered.extend(pd.read_csv(path, usecols=["sample_id"], dtype=str)["sample_id"])
    return offered


def _context(cfg: ALTrainingLoopConfig, inputs: RunInputs, run_dir: Path, cycle: int,
             state: Optional[TrainState], acquired_ids: List[str]) -> CycleContext:
    return CycleContext(
        cycle=cycle, rng=np.random.default_rng([cfg.seed, cycle]), run_dir=run_dir,
        cycle_dir=cycle_dir(run_dir, cycle), pool=inputs.pool_spec, n_pool_initial=int(len(inputs.pool)),
        train_config=state.config if state is not None else cfg.training_config(),
        device=state.device if state is not None else resolve_device(-1),
        model=state.model if state is not None else None, acquired_ids=tuple(acquired_ids),
        offered_ids=tuple(_offered_ids(run_dir, cycle)))


def dry_run(cfg: ALTrainingLoopConfig, run_dir: Path) -> Dict[str, Any]:
    """What cycle 1 would select and how every cycle's batches would be mixed.
    Scores the cycle-1 candidates; loads no model, labels nothing, trains nothing."""
    inputs, parts = load_run_inputs(cfg), build_parts(cfg)
    record = acquire(cfg, parts, inputs, inputs.pool, _context(cfg, inputs, run_dir, 1, None, []), None)
    batch_size = cfg.training_config().batch_size
    record["batch_mix"] = [
        {"cycle": c, **batch_mix(len(inputs.base), c * inputs.batch, cfg.sampler.new_data_share,
                                 cfg.sampler.max_new_repeats_per_epoch, batch_size).as_dict()}
        for c in range(1, cfg.n_cycles + 1)]
    return record


# ── The run ─────────────────────────────────────────────────────────────────


def run_loop(cfg: ALTrainingLoopConfig, run_dir: Path) -> List[Dict[str, Any]]:
    """Run every cycle of one arm, resuming whatever ``run_dir`` already holds."""
    inputs, parts = load_run_inputs(cfg), build_parts(cfg)
    train_cfg = cfg.training_config()
    identity = {"inputs": inputs.fingerprint(), "init_checkpoint_sha256": _sha256(Path(cfg.init.checkpoint))}
    start_or_resume(cfg, run_dir, identity, parts.describe(), train_cfg)
    done = committed_cycles(run_dir)
    ledger, metrics_log = Ledger(run_dir), MetricsLog(run_dir / "metrics.jsonl")
    state = build_initial_state(cfg)
    validation = build_validation(cfg, inputs)
    n_base, strategy = len(inputs.base), cfg.strategy.name
    log_phase("INIT", f"base {n_base} records | pool {len(inputs.pool)} | validation "
                      f"{len(inputs.validation_ids)} (subsample {len(inputs.subsample_ids)}) | "
                      f"k = {inputs.batch} per cycle by {strategy}")

    if cfg.evaluate_initial:
        if 0 not in done:
            done[0] = evaluate_baseline(state, validation, run_dir, metrics_log, n_base, strategy)
            commit_cycle(run_dir, done[0])
        m = done[0]["metrics_full"]
        log_phase("CYCLE", f"cycle 0 (M0) | GPR {m['gpr_mean']:.4f} (p05 {m['gpr_p05']:.4f}) | "
                           f"below 95: {100 * m['gpr_frac_below_95']:.2f}%")

    cumulative = 0
    restore_from: Optional[Path] = None      # the checkpoint of the last completed cycle
    for cycle in range(1, cfg.n_cycles + 1):
        if cycle in done:
            restore_from = Path(done[cycle]["checkpoint"])
            cumulative = int(done[cycle]["cumulative_epochs"])
            log_phase("INIT", f"cycle {cycle} already complete ({restore_from})")
            continue
        if restore_from is not None:
            restore_train_state(state, restore_from)
            log_phase("INIT", f"restored {restore_from}")
            restore_from = None

        # ── Acquisition ───────────────────────────────────────────────────
        wall_started = perf_counter()
        context = _context(cfg, inputs, run_dir, cycle, state, ledger.acquired_ids(cycle - 1))
        selection_json = context.cycle_dir / "selection.json"
        if ledger.has_cycle(cycle):
            selection = json.loads(selection_json.read_text()) if selection_json.exists() else {}
            log_phase("INIT", f"cycle {cycle}: acquisition already in the ledger; reusing it")
        else:
            remaining = inputs.pool[~inputs.pool["sample_id"].isin(set(context.acquired_ids))]
            selection = acquire(cfg, parts, inputs, remaining.reset_index(drop=True), context, ledger)
        acquired = ledger.acquired_records(cycle)
        n_acquired = sum(len(r) for r in acquired)
        mc_seconds = ledger.cumulative_mc_seconds(cycle)

        # ── Training ──────────────────────────────────────────────────────
        checkpoint_dir = run_dir / "checkpoints" / f"cycle_{cycle:02d}"
        spec = CycleSpec(cycle=cycle, strategy=strategy, n_train=n_base + n_acquired,
                         epochs=cfg.epochs_per_cycle, cumulative_epoch_start=cumulative,
                         eval_every=cfg.validation.eval_every_n_epochs,
                         cadence_gamma=cfg.validation.gamma_on_cadence)
        result = finished_in_log(run_dir, cycle, checkpoint_dir)
        if result is not None:
            restore_train_state(state, Path(result["checkpoint"]))
            mix = batch_mix(n_base, n_acquired, cfg.sampler.new_data_share,
                            cfg.sampler.max_new_repeats_per_epoch, train_cfg.batch_size)
        else:
            # `best.pth` of a cycle is the best epoch of that cycle, not of the whole run;
            # a cycle resumed in the middle gets its own best back from `last.pth`.
            state.best_val_loss, state.patience_counter = float("inf"), 0
            spec.start_epoch = _resume_epoch(checkpoint_dir, state, spec)
            loader, mix = training_loader(
                state.config, inputs.base, acquired, new_data_share=cfg.sampler.new_data_share,
                max_new_repeats_per_epoch=cfg.sampler.max_new_repeats_per_epoch, cycle=cycle,
                start_epoch=spec.start_epoch)
            spec.extra = {"n_acquired": n_acquired, "mc_seconds_cumulative": mc_seconds,
                          "new_data_share": mix.effective_share}
            log_phase("INIT", f"cycle {cycle}: {n_acquired} acquired + {n_base} base | {mix.mode} batches, "
                              f"{100 * mix.effective_share:.1f}% new, an acquired record drawn "
                              f"{mix.expected_repeats_new:.2f}x per epoch | {mix.steps_per_epoch} steps")
            parts.stopping.begin_cycle(cycle, cfg.epochs_per_cycle)

            def on_epoch(epoch: int, record: Dict[str, Any]) -> None:
                if parts.stopping.should_stop(epoch, record):
                    raise StopCycle(f"stopping rule {parts.stopping.name!r}")

            result = train_cycle(state, loader, validation, spec, run_dir=run_dir, metrics_log=metrics_log,
                                 checkpoint_dir=checkpoint_dir,
                                 checkpoint_every=cfg.checkpoint_every_n_epochs, on_epoch=on_epoch)
            del loader

        # ── Commit ────────────────────────────────────────────────────────
        cumulative = int(result["cumulative_epoch_end"])
        done[cycle] = {
            "cycle": cycle, "strategy": strategy, "n_train": spec.n_train, "n_acquired": n_acquired,
            "n_pool_after": int(len(inputs.pool)) - n_acquired, "cumulative_epochs": cumulative,
            "epochs_trained": result["epochs_trained"], "stopped_early": result["stopped_early"],
            "recovered_from_log": bool(result.get("recovered_from_log", False)),
            "batch_mix": mix.as_dict(), "mc_seconds_cumulative": mc_seconds, "selection": selection,
            "checkpoint": result["checkpoint"], "checkpoint_sha256": _sha256(Path(result["checkpoint"])),
            **_timings(result), "cycle_wall_seconds": perf_counter() - wall_started,
            "metrics_full": result["metrics_full"], "metrics_subsample": result["metrics_subsample"]}
        commit_cycle(run_dir, done[cycle])
        m = result["metrics_full"] or {}
        log_phase("CYCLE", f"cycle {cycle} done | {n_acquired} acquired | cumulative epochs {cumulative} | "
                           f"GPR {m.get('gpr_mean', float('nan')):.4f} | below 95: "
                           f"{100 * m.get('gpr_frac_below_95', float('nan')):.2f}% | "
                           f"{done[cycle]['cycle_wall_seconds'] / 60:.1f} min")

    update_run_manifest(run_dir, status="complete")
    return [done[c] for c in sorted(done) if c <= cfg.n_cycles]
