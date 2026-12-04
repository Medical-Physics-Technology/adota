"""The records of a source whose analytic Bragg peak lies inside the crop, as an ids file.

    uv run python scripts/training/al_peak_inside_crop_ids.py \\
        --config scripts/training/config_al_run1_topk.yaml --source pool \\
        --out /scratch/mstryja/adota_pool/exports/v1_apollo_1e6_train_peak_inside_crop_ids.csv

A record with the peak outside the crop has no difficulty score: a score strategy can
never pick it, a random draw can. So such records are taken out of the pool before any
arm sees it: this script writes the eligible ids once, and every arm's config names the
file as ``pool.ids_csv``. The same works for the validation source
(``--source validation_source``).

It scores every record of the source's file (CPU only, about 25 ms per record on 12
workers; scores already in the cache are reused), so the ``ids_csv`` the config names
does not have to exist yet. Beside the CSV it writes ``<name>.json`` with the counts.
Logic: :mod:`src.active_learning.training_loop.eligibility`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Optional

import typer

from src.active_learning.training_loop.config import ALTrainingLoopConfig
from src.active_learning.training_loop.eligibility import peak_inside_crop_table, write_eligible_ids
from src.evaluation.cli import load_yaml_config
from src.training.run_dir import _git_info

SOURCES = ("pool", "validation_source", "base")


def main(
    out: Annotated[Path, typer.Option(help="The ids CSV to write (one `sample_id` column).")],
    config: Annotated[Path, typer.Option(help="A loop YAML config; its scorer block is used.")]
    = Path("scripts/training/config_al_run1_topk.yaml"),
    source: Annotated[str, typer.Option(help=f"Which source of the config; one of {', '.join(SOURCES)}.")]
    = "pool",
    cache_csv: Annotated[Optional[Path], typer.Option(
        help="Score cache to use instead of the config's (a cache belongs to one file).")] = None,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing ids file.")] = False,
) -> None:
    if source not in SOURCES:
        raise typer.BadParameter(f"--source must be one of {SOURCES}, got {source!r}")
    if out.exists() and not overwrite:
        raise typer.BadParameter(f"{out} exists; pass --overwrite to replace it")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    cfg = ALTrainingLoopConfig.from_dict(load_yaml_config(config))
    out.parent.mkdir(parents=True, exist_ok=True)
    scored = peak_inside_crop_table(cfg, source, work_dir=out.parent,
                                    cache_csv=str(cache_csv) if cache_csv else None)
    spec = cfg.source(source)
    record = write_eligible_ids(scored, out, source=spec.name, h5_path=spec.h5_path,
                                extra={"config": str(config), "git": _git_info()})
    typer.echo(f"{spec.name}: {record['n_peak_inside_crop']} of {record['n_records']} records have the peak "
               f"inside the crop ({record['n_peak_outside_crop']} dropped) -> {out}")


if __name__ == "__main__":
    typer.run(main)
