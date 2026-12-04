"""A seeded uniform share of an ids file, for a run at reduced scale.

    uv run python scripts/training/al_subsample_ids.py \\
        --ids-csv /scratch/.../v1_apollo_1e6_train_peak_inside_crop_ids.csv \\
        --fraction 0.3 --seed 1234 --stream pool --out /scratch/.../pilot30/ids/pool_seed1234.csv

Writes ``--out`` (one ``sample_id`` column, in the order of the input) and ``<out>.json``
with what it was drawn from. The loop reads the result through ``base.ids_csv`` or
``pool.ids_csv``. The draw depends on ``--seed`` and ``--stream``, so the base and the
pool of one seed are independent, and both arms of a seed use the same two files.
Logic: :mod:`src.active_learning.training_loop.subsample`.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from src.active_learning.training_loop.subsample import subsample_ids
from src.training.run_dir import _git_info


def main(
    ids_csv: Annotated[Path, typer.Option(help="The ids file to draw from (a `sample_id` column).")],
    out: Annotated[Path, typer.Option(help="The ids CSV to write.")],
    fraction: Annotated[float, typer.Option(help="Share to keep, in (0, 1].")],
    seed: Annotated[int, typer.Option(help="The run's seed.")],
    stream: Annotated[str, typer.Option(help="What is drawn: base or pool (an independent draw each).")],
    overwrite: Annotated[bool, typer.Option(help="Replace an existing ids file.")] = False,
) -> None:
    if out.exists() and not overwrite:
        raise typer.BadParameter(f"{out} exists; pass --overwrite to replace it")
    table = pd.read_csv(ids_csv, dtype=str, na_filter=False)
    if "sample_id" not in table.columns:
        raise typer.BadParameter(f"{ids_csv} has no `sample_id` column")
    try:
        kept = subsample_ids(table["sample_id"].tolist(), fraction, seed, stream)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": kept}).to_csv(out, index=False)
    out.with_suffix(".json").write_text(json.dumps(
        {"drawn_from": str(ids_csv), "n_in": int(len(table)), "n_out": int(len(kept)), "fraction": fraction,
         "seed": seed, "stream": stream, "created": datetime.now().astimezone().isoformat(timespec="seconds"),
         "git": _git_info()}, indent=1), encoding="utf-8")
    typer.echo(f"{stream} seed {seed}: {len(kept)} of {len(table)} ids -> {out}")


if __name__ == "__main__":
    typer.run(main)
