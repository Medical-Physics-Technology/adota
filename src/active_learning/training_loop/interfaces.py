"""The connection points of the active-learning training loop.

The loop of :mod:`.loop` never names a concrete implementation. A cycle is::

    candidates = candidate_source.draw(remaining_pool, context)
    scored     = scorer.score(candidates, context)
    selected   = strategy(scored, k, rng)            # the registry of retrospective.sampling
    batch      = label_provider.label(selected, context)
    train on  base + everything labelled so far, until the stopping rule says stop

Each of the four parts (and the stopping rule) is a small protocol defined here,
registered under a name and picked from the YAML config, so a new part is one
decorated class and one line of config; the loop does not change.

What a later part needs is already in the signatures:

- A model-based scorer (true error, uncertainty) reads the current model from
  :class:`CycleContext`, and only ever sees the candidates of the cycle, so its
  inference cost is bounded by the candidate share, not by the pool.
- A label provider that runs Monte Carlo from inside the loop returns
  :class:`DirRecords` (beamlet directories) instead of :class:`H5Records`; the data
  layer of :mod:`.sources` reads both, and the cost it reports lands in the ledger.
- A candidate source that generates new candidates on CTs returns a table with the
  same ``sample_id`` column; it does not have to draw from a stored pool.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generic, List, Optional, Protocol, Tuple, TypeVar, Union

import numpy as np
import pandas as pd
import torch

from src.schemas.configs import TrainingConfig

# ── Records and sources ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class SourceSpec:
    """One HDF5 file of beamlets in the v3 training layout, and which of its
    records the loop may use.

    Args:
        name: Short label written to the ledger (``v3``, ``pool``, ``pool_val``).
        h5_path: The HDF5 file.
        ids_csv: A CSV with a ``sample_id`` column naming the records to use;
            ``None`` means every record in the file.
        expected_split: The value the file's root ``split`` attribute must have
            (``train``, ``validation``). ``None`` skips the check, which is right
            for a file that carries no such attribute (the v3 training set).
    """

    name: str
    h5_path: str
    ids_csv: Optional[str] = None
    expected_split: Optional[str] = None


@dataclass(frozen=True)
class H5Records:
    """Labelled records that live in an HDF5 file in the v3 training layout."""

    source: str
    h5_path: str
    ids: Tuple[str, ...]

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class DirRecords:
    """Labelled records that live as Monte Carlo beamlet directories, read through
    :class:`src.active_learning.dataset.DirBeamletDataset`. ``entries`` are
    ``(directory, stem)`` pairs and ``ids`` the sample ids they answer to."""

    source: str
    entries: Tuple[Tuple[str, str], ...]
    ids: Tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.entries) != len(self.ids):
            raise ValueError(f"DirRecords: {len(self.entries)} entries for {len(self.ids)} ids")

    def __len__(self) -> int:
        return len(self.entries)


TrainingRecords = Union[H5Records, DirRecords]
"""Anything the data layer can turn into a training dataset."""


@dataclass
class LabelledBatch:
    """What a label provider hands back for one cycle.

    Args:
        records: Where the newly labelled beamlets can be read from.
        labelled_ids: The sample ids that were actually labelled. A Monte Carlo
            provider may return fewer than requested (QA rejections); the loop
            removes exactly these from the pool and trains on exactly these.
        costs: One row per labelled id: ``sample_id``, ``mc_seconds`` (NaN when
            unknown) and ``cost_source`` (``recorded``, ``estimated`` or ``none``).
            The three columns are present even when no record was labelled.
        n_requested: How many the strategy asked for.
        info: Free-form provider details for the cycle manifest.
    """

    records: List[TrainingRecords]
    labelled_ids: List[str]
    costs: pd.DataFrame
    n_requested: int
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_labelled(self) -> int:
        return len(self.labelled_ids)


@dataclass
class CycleContext:
    """What a part may read during one cycle. Nothing here is writable state of
    the loop; a part that needs to remember something keeps it on itself."""

    cycle: int
    rng: np.random.Generator
    run_dir: Path
    cycle_dir: Path
    pool: SourceSpec
    n_pool_initial: int
    train_config: TrainingConfig
    device: torch.device
    model: Optional[torch.nn.Module] = None
    """The model as it stands before this cycle's training, for model-based scorers."""
    acquired_ids: Tuple[str, ...] = ()
    offered_ids: Tuple[str, ...] = ()
    """Every record that was a candidate in an earlier cycle, selected or not. A
    candidate source that consumes its candidates leaves these out of its draw."""


# ── The protocols ───────────────────────────────────────────────────────────


class CandidateSource(Protocol):
    """Which records a cycle is allowed to choose from."""

    name: str

    def draw(self, pool: pd.DataFrame, context: CycleContext) -> pd.DataFrame:
        """A subset of the remaining ``pool`` rows (``sample_id`` unique)."""
        ...

    def describe(self) -> Dict[str, Any]: ...


class CandidateScorer(Protocol):
    """Ranks candidates. Returns them with a ``score`` column (higher is picked
    first by the score strategies, NaN when a record cannot be scored) and any
    diagnostic columns worth recording."""

    name: str

    def score(self, candidates: pd.DataFrame, context: CycleContext) -> pd.DataFrame: ...

    def describe(self) -> Dict[str, Any]: ...


class LabelProvider(Protocol):
    """Turns selected candidates into labelled training records, at a cost."""

    name: str

    def label(self, selected: pd.DataFrame, context: CycleContext) -> LabelledBatch: ...

    def describe(self) -> Dict[str, Any]: ...


class StoppingRule(Protocol):
    """Decides when a cycle's training ends. ``max_epochs`` always bounds it."""

    name: str

    def begin_cycle(self, cycle: int, max_epochs: int) -> None: ...

    def should_stop(self, epoch_in_cycle: int, record: Dict[str, Any]) -> bool:
        """Called after every epoch with the row just written to ``metrics.jsonl``;
        ``epoch_in_cycle`` is 0-based. ``True`` ends the cycle after this epoch."""
        ...

    def describe(self) -> Dict[str, Any]: ...


# ── Registries ──────────────────────────────────────────────────────────────

T = TypeVar("T")


class Registry(Generic[T]):
    """Name to factory, for one kind of part. ``build`` forwards the YAML ``params``
    block as keyword arguments, so a wrong key fails with the constructor's own
    ``TypeError`` rather than being ignored."""

    def __init__(self, kind: str):
        self.kind = kind
        self._factories: Dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def wrap(factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._factories:
                raise ValueError(f"{self.kind} {name!r} is already registered")
            self._factories[name] = factory
            return factory

        return wrap

    def names(self) -> List[str]:
        return sorted(self._factories)

    def build(self, name: str, **params: Any) -> T:
        if name not in self._factories:
            raise ValueError(f"unknown {self.kind} {name!r}; registered: {self.names()}")
        return self._factories[name](**params)


CANDIDATE_SOURCES: Registry[CandidateSource] = Registry("candidate source")
SCORERS: Registry[CandidateScorer] = Registry("scorer")
LABEL_PROVIDERS: Registry[LabelProvider] = Registry("label provider")
STOPPING_RULES: Registry[StoppingRule] = Registry("stopping rule")
