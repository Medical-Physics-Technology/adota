"""Active-learning training loop: continue a trained model on what a strategy acquires.

    # what cycle 1 would select and how the batches would be mixed; trains nothing:
    uv run python scripts/training/al_training_loop.py --dry-run
    # one arm:
    uv run python scripts/training/al_training_loop.py --strategy score_topk --device-index 0
    # continue an interrupted arm, with the configuration it was started with:
    uv run python scripts/training/al_training_loop.py --resume-dir /scratch/.../train_<ts>_al_...

One process is one arm: one strategy, one seed. The run starts from the trained
model named in the config (``init``), measures it on the validation set, and then
repeats, ``n_cycles`` times: draw candidates from the remaining pool, score them,
let the strategy pick ``k``, obtain their labels, and train ``epochs_per_cycle``
epochs on the base records plus everything acquired so far.

The candidate source, the scorer, the strategy, the label provider and the
stopping rule are each chosen by name in the YAML, so a new strategy (or a label
provider that runs Monte Carlo from inside the loop) is a registered class and a
config line; this script and the loop do not change.

Precedence is per-field option > ``--set`` > YAML > built-in defaults. Any config
key, nested ones included, can be overridden with the repeatable ``--set
KEY=VALUE`` (``--set sampler.new_data_share=0.4``). Every parameter is described
in ``scripts/training/README.md``.

``--resume-dir`` reads the configuration from the run directory itself, not from
``--config``; only ``--n-cycles`` and ``--device-index`` may be given with it.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Annotated, List, Optional

import typer

from src.active_learning.retrospective.sampling import available_strategies
from src.active_learning.training_loop.config import ALTrainingLoopConfig
from src.active_learning.training_loop.loop import dry_run as plan_first_cycle
from src.active_learning.training_loop.loop import run_loop
from src.active_learning.training_loop.run_state import read_run_config
from src.evaluation.cli import SET_OVERRIDE_HELP, apply_set_overrides, load_yaml_config, merge_config
from src.training.logging_utils import log_banner, setup_training_logging, silence_pymedphys
from src.training.run_dir import setup_training_run_directory
from src.utils.serialization import NumpyEncoder

app = typer.Typer(help="Active-learning training loop: one arm from a trained model.")
logger = logging.getLogger("al_training_loop")

DEFAULT_CONFIG = Path("scripts/training/config_al_training_loop.yaml")


def build_config(config: Path, set_: Optional[List[str]] = None, strategy: Optional[str] = None,
                 **overrides) -> ALTrainingLoopConfig:
    """Per-field option > ``--set`` > YAML > :class:`ALTrainingLoopConfig` defaults."""
    raw = apply_set_overrides(load_yaml_config(config), set_ or [])
    merged = merge_config(overrides, raw)
    if strategy is not None:
        merged["strategy"] = {**dict(merged.get("strategy") or {}), "name": strategy}
    return ALTrainingLoopConfig.from_dict(merged)


def resume_config(run_dir: Path, n_cycles: Optional[int] = None,
                  device_index: Optional[int] = None) -> ALTrainingLoopConfig:
    """The configuration a run was started with, with the two keys a resumed run
    may change. Everything else comes from ``run_dir/config.yaml``, so a resume
    cannot silently continue under another seed, sampler or learning rate."""
    return ALTrainingLoopConfig.from_dict(merge_config(
        {"n_cycles": n_cycles, "device_index": device_index}, read_run_config(run_dir)))


def run_name(cfg: ALTrainingLoopConfig) -> str:
    return f"al_{cfg.experiment}_{cfg.strategy.name}_seed{cfg.seed}"


@app.command()
def main(
    config: Annotated[Path, typer.Option(help="Loop YAML config.")] = DEFAULT_CONFIG,
    strategy: Annotated[Optional[str], typer.Option(
        help=f"Selection strategy; one of {', '.join(available_strategies())}.")] = None,
    seed: Annotated[Optional[int], typer.Option(help="Seed of the selection and of training.")] = None,
    device_index: Annotated[Optional[int], typer.Option(help="CUDA device; -1 for CPU.")] = None,
    n_cycles: Annotated[Optional[int], typer.Option(help="Acquisition cycles.")] = None,
    epochs_per_cycle: Annotated[Optional[int], typer.Option(help="Epochs trained per cycle.")] = None,
    runs_dir: Annotated[Optional[Path], typer.Option(help="Base directory for the run.")] = None,
    resume_dir: Annotated[Optional[Path], typer.Option(
        help="An existing run directory of this script to continue.")] = None,
    dry_run: Annotated[bool, typer.Option(
        help="Select cycle 1 and print the batch mix of every cycle; label and train nothing.")] = False,
    set_: Annotated[Optional[List[str]], typer.Option("--set", help=SET_OVERRIDE_HELP)] = None,
) -> None:
    try:
        if resume_dir is not None:
            given = {"--strategy": strategy, "--seed": seed, "--epochs-per-cycle": epochs_per_cycle,
                     "--runs-dir": runs_dir, "--set": set_ or None, "--dry-run": dry_run or None}
            refused = [name for name, value in given.items() if value is not None]
            if refused:
                raise ValueError(f"--resume-dir continues the run's own configuration; {refused} cannot "
                                 "be combined with it (only --n-cycles and --device-index can)")
            cfg = resume_config(resume_dir, n_cycles=n_cycles, device_index=device_index)
        else:
            cfg = build_config(config, set_, strategy=strategy, seed=seed, device_index=device_index,
                               n_cycles=n_cycles, epochs_per_cycle=epochs_per_cycle,
                               runs_dir=str(runs_dir) if runs_dir else None)
    except (ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if dry_run:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
        out = Path(cfg.runs_dir) / f"dry_run_{run_name(cfg)}"
        out.mkdir(parents=True, exist_ok=True)
        record = plan_first_cycle(cfg, out)
        (out / "dry_run.json").write_text(json.dumps(record, indent=2, cls=NumpyEncoder))
        fingerprint = record["selection_fingerprint"]
        typer.echo(f"cycle 1 would select {record['n_selected']} of {record['n_candidates']} candidates "
                   f"({record['n_pool_remaining']} in the pool), from "
                   f"{fingerprint['n_selected_patients']} patients")
        typer.echo(f"anatomy of the selection: {fingerprint['selected'].get('anatomy')}")
        for row in record["batch_mix"]:
            typer.echo(f"cycle {row['cycle']}: {row['n_new']} acquired, {row['mode']} batches, "
                       f"{100 * row['effective_share']:.1f}% new per batch, an acquired record "
                       f"drawn {row['expected_repeats_new']:.2f}x per epoch")
        typer.echo(f"nothing labelled, nothing trained. Details: {out / 'dry_run.json'}")
        raise typer.Exit()

    run_dir = Path(resume_dir) if resume_dir else setup_training_run_directory(
        Path(cfg.runs_dir), run_name(cfg))
    setup_training_logging(run_dir, start_time=time.time())
    silence_pymedphys()
    log_banner(f"ADoTA ACTIVE-LEARNING TRAINING LOOP ({cfg.experiment}, {cfg.strategy.name})")
    logger.info("run dir: %s", run_dir)
    cycles = run_loop(cfg, run_dir)
    last = (cycles[-1].get("metrics_full") or {}) if cycles else {}
    typer.echo(f"{cfg.strategy.name}: {cfg.n_cycles} cycles -> {run_dir}\n"
               f"final GPR {last.get('gpr_mean', float('nan')):.4f}, "
               f"below 95: {100 * last.get('gpr_frac_below_95', float('nan')):.2f}%")


if __name__ == "__main__":
    app()
