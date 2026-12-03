"""Shared helpers for the training-loop tests.

``make_context`` builds the :class:`CycleContext` a part receives during a cycle,
with a CPU device and the default training settings, so a test only names what it
cares about (the pool file, the pool size, the seed).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.active_learning.training_loop.interfaces import CycleContext, SourceSpec
from src.schemas.configs import TrainingConfig


def make_context(run_dir: Path, h5_path: Path | str = "no_pool.h5", *, n_pool_initial: int = 100,
                 cycle: int = 1, seed: int = 0, pool_name: str = "pool") -> CycleContext:
    run_dir = Path(run_dir)
    return CycleContext(
        cycle=cycle, rng=np.random.default_rng([seed, cycle]), run_dir=run_dir,
        cycle_dir=run_dir / "cycles" / f"cycle_{cycle:02d}",
        pool=SourceSpec(name=pool_name, h5_path=str(h5_path)), n_pool_initial=n_pool_initial,
        train_config=TrainingConfig(), device=torch.device("cpu"))
