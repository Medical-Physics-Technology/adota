"""The data layer of the active-learning training loop: several record sources,
one training loader.

Training so far read one HDF5 file. The loop trains on the records the starting
model was trained on (the base) plus everything acquired so far, and those live in
different files (the v3 training set, the pool export) or, for a label provider
that runs Monte Carlo itself, in beamlet directories. This module turns each of
them into a dataset, concatenates them, and decides how a batch is mixed between
old and newly acquired records.

- :func:`read_ids`, :func:`assert_split` and :func:`source_metadata` read what a
  :class:`~src.active_learning.training_loop.interfaces.SourceSpec` names: its
  record ids, its ``split`` attribute and the per-record table for the ledger.
- :func:`h5_dataset` and :func:`records_dataset` build the datasets, with the
  settings :func:`src.training.data.build_dataloaders` uses, for an explicit file
  and without an exclusion list (the loop names its records explicitly).
- :func:`batch_mix` is the one place the sampling math lives; :class:`BatchMix`
  is what it returns and what the cycle manifest records.
- :func:`training_loader` and :func:`validation_loader` are the loaders.

Two facts of :class:`src.loaders.generator.H5PYGenerator` this relies on:

- It holds no open file. The constructor opens the file once to list the keys and
  closes it; every ``__getitem__`` opens it again. A ``ConcatDataset`` of
  generators over different files therefore pickles into DataLoader workers
  without sharing an HDF5 handle.
- Records stored at exactly the training crop (the pool export, 30x30x160) pass
  through the moving-window augmentation and the validation crop unchanged, so
  they reach the model in the same ``(2, 160, 30, 30)`` frame as the v3 records
  (stored 40x40x200) and get the lateral rot90 only, like directory records.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from src.active_learning.dataset import DirBeamletDataset, union_sampler
from src.active_learning.retrospective.dataset import read_record_ids, record_metadata
from src.active_learning.training_loop.interfaces import DirRecords, H5Records, SourceSpec, TrainingRecords
from src.loaders.generator import H5PYGenerator
from src.schemas.configs import TrainingConfig
from src.training.data import collate_h5

logger = logging.getLogger(__name__)

_INDEX_COLUMNS = {"pool_dataset": "collection", "pool_anatomy": "pool_anatomy",
                 "pool_patient_id": "pool_patient_id", "num_primaries": "num_primaries"}
"""Column of ``<stem>_index.csv`` to the column :func:`source_metadata` adds."""

_TEXT_INDEX_COLUMNS = ("pool_dataset", "pool_anatomy", "pool_patient_id")


# ── What a source holds ─────────────────────────────────────────────────────


def read_ids(spec: SourceSpec) -> List[str]:
    """The record ids of a source.

    Without ``ids_csv``: every key of the HDF5 file, in file order. With it: the
    ``sample_id`` column as strings, in the order of the CSV. A duplicate id, or an
    id the file does not hold, is an error naming the first offender.
    """
    in_file = read_record_ids(Path(spec.h5_path))
    if not spec.ids_csv:
        return in_file
    # dtype=str and na_filter=False: an id made of digits must not come back as a
    # number, and one spelled like a missing value must not come back as NaN.
    table = pd.read_csv(spec.ids_csv, dtype=str, na_filter=False)
    if "sample_id" not in table.columns:
        raise ValueError(f"source {spec.name!r}: {spec.ids_csv} has no `sample_id` column "
                         f"(columns: {list(table.columns)})")
    ids = table["sample_id"].tolist()
    seen = set()
    for sample_id in ids:
        if sample_id in seen:
            raise ValueError(f"source {spec.name!r}: duplicate sample_id {sample_id!r} in {spec.ids_csv}")
        seen.add(sample_id)
    present = set(in_file)
    missing = [sample_id for sample_id in ids if sample_id not in present]
    if missing:
        raise ValueError(f"source {spec.name!r}: sample_id {missing[0]!r} of {spec.ids_csv} is not in "
                         f"{spec.h5_path} ({len(missing)} of {len(ids)} ids missing)")
    return ids


def assert_split(spec: SourceSpec, allow_mismatch: bool = False) -> Optional[str]:
    """Check the HDF5 root attribute ``split`` against ``spec.expected_split``.

    Returns the value found (``None`` when the file carries no such attribute).
    With ``expected_split`` unset nothing is checked. Otherwise a different value
    or a missing attribute raises ``ValueError``; ``allow_mismatch`` turns that
    into a warning, for smoke runs on a file of the wrong split.
    """
    with h5py.File(str(spec.h5_path), "r") as handle:
        found = handle.attrs.get("split")
    if found is not None:
        found = found.decode() if isinstance(found, bytes) else str(found)
    if spec.expected_split is None or found == spec.expected_split:
        return found
    message = (f"source {spec.name!r}: {spec.h5_path} must have split={spec.expected_split!r}, found "
               f"{'no `split` attribute' if found is None else repr(found)}")
    if not allow_mismatch:
        raise ValueError(message)
    logger.warning("%s; continuing because a mismatch is allowed (smoke runs only)", message)
    return found


def assert_scale(spec: SourceSpec, scale: Dict[str, float]) -> bool:
    """Refuse a file that was normalised with another scale than the model's.

    Records are read as stored (``normalize=False``), so a file written with a
    different ``scale_json`` would be trained on silently, in the wrong units.
    Returns ``False`` when the file records no scale (nothing to check).
    """
    with h5py.File(str(spec.h5_path), "r") as handle:
        raw = handle.attrs.get("scale_json")
    if raw is None:
        logger.warning("source %r: %s records no scale_json; its normalisation is not checked",
                       spec.name, spec.h5_path)
        return False
    stored = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
    different = {key: (stored.get(key), scale[key]) for key in scale
                 if key not in stored or float(stored[key]) != float(scale[key])}
    if different:
        raise ValueError(f"source {spec.name!r}: {spec.h5_path} was normalised with another scale "
                         f"than the model's (stored, model): {different}")
    return True


def source_metadata(spec: SourceSpec, ids: Sequence[str]) -> pd.DataFrame:
    """One row per id, in the order given: the columns of
    :func:`src.active_learning.retrospective.dataset.record_metadata`, a ``source``
    column holding ``spec.name`` and, for each column of ``_INDEX_COLUMNS`` the
    file's ``<stem>_index.csv`` carries, that column (``pool_dataset`` is renamed
    ``collection``). A column the index lacks is left out, not filled with NaN.
    When the index carries ``pool_anatomy`` and ``pool_patient_id``, ``anatomy``
    and ``patient`` are set to them.
    """
    ids = [str(sample_id) for sample_id in ids]
    h5_path = Path(spec.h5_path)
    frame = record_metadata(h5_path, ids)
    index_csv = h5_path.with_name(h5_path.stem + "_index.csv")
    if index_csv.exists():
        available = pd.read_csv(index_csv, nrows=0).columns
        wanted = [column for column in _INDEX_COLUMNS if column in available]
        if wanted:
            dtypes = {column: str for column in ("sample_id",) + _TEXT_INDEX_COLUMNS
                      if column == "sample_id" or column in wanted}
            extra = pd.read_csv(index_csv, usecols=["sample_id"] + wanted, dtype=dtypes)
            extra = extra.drop_duplicates("sample_id").set_index("sample_id").reindex(ids)
            for column in wanted:
                frame[_INDEX_COLUMNS[column]] = extra[column].to_numpy()
    # A pool export stores one ``source_dataset`` for every record ("beamlet_pool"),
    # which is what ``record_metadata`` reports as the anatomy. The pool's own
    # anatomy column is the one the selection fingerprint should be read against.
    if "pool_anatomy" in frame:
        frame["anatomy"] = frame["pool_anatomy"].astype(str)
    # ``patient_key`` hashes the image grid, which the pool rotates per gantry angle:
    # one patient has several. The pool's patient id is the one to group and guard by.
    if "pool_patient_id" in frame:
        frame["patient"] = frame["pool_patient_id"].astype(str)
    frame["source"] = spec.name
    return frame


# ── Datasets ────────────────────────────────────────────────────────────────


def h5_dataset(config: TrainingConfig, h5_path: str, ids: Sequence[str], *, train: bool) -> H5PYGenerator:
    """The train or validation dataset of ``build_dataloaders``, for an explicit
    file and exactly the records in ``ids``, with no exclusion list.

    ``train``: augmentation as configured (moving window and lateral rot90).
    Otherwise no augmentation and the crop around the Bragg peak.
    """
    ids = [str(sample_id) for sample_id in ids]
    if not ids:
        raise ValueError(f"no record ids given for {h5_path}")
    # Without augmentation a training record still has to reach the model's input
    # size, so it gets the fixed crop around the Bragg peak that validation uses.
    augment = train and config.augmentation
    role = dict(augmentation=True) if augment else dict(augmentation=False, cropp=True)
    dataset = H5PYGenerator(
        file_path=str(h5_path), indexes=ids, normalize=False,
        normalize_flux_only=config.normalize_flux_only, flux_mode=config.flux_mode,
        centerline_sidecar=config.centerline_sidecar,
        indexes_to_exclude_list=None,  # None or "" both mean "exclude nothing"
        **role)
    if len(dataset) != len(ids):
        # A centerline flux mode drops the records its sidecar does not cover. The
        # loop counts records by id, so a silent drop would falsify the ledger.
        raise ValueError(f"{h5_path}: {len(ids)} records requested but the dataset holds {len(dataset)} "
                         f"(flux_mode={config.flux_mode!r} drops records missing from its sidecar)")
    return dataset


def records_dataset(config: TrainingConfig, records: TrainingRecords, *, train: bool) -> Dataset:
    """A dataset over one :class:`H5Records` or :class:`DirRecords` entry.

    Directory records are decoded once into memory and get the per-crop flux
    normalisation the HDF5 side applies (``config.normalize_flux_only``), so both
    kinds reach the model in the same frame.
    """
    if isinstance(records, H5Records):
        return h5_dataset(config, records.h5_path, records.ids, train=train)
    if isinstance(records, DirRecords):
        if not records.entries:
            raise ValueError(f"source {records.source!r}: no beamlet directories given")
        if config.flux_mode != "analytical":
            raise ValueError(f"source {records.source!r}: directory records carry the analytical flux only, "
                             f"but flux_mode is {config.flux_mode!r}")
        return DirBeamletDataset(records.entries, scale=config.scale,
                                 augmentation=train and config.augmentation, preload=True,
                                 normalize_flux=config.normalize_flux_only)
    raise TypeError(f"cannot build a dataset from {type(records).__name__}")


# ── The batch mix ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BatchMix:
    """How one epoch draws from the base and the acquired records.

    ``mode`` is ``"uniform"`` (a shuffle without replacement over the union) or
    ``"weighted"`` (sampling with replacement at a fixed share of acquired
    records). ``effective_share`` is the expected share of a batch that is acquired
    records, ``natural_share`` what a plain shuffle would give, and the two
    ``expected_repeats`` say how often one record of each kind is drawn per epoch.
    """

    mode: str
    n_base: int
    n_new: int
    requested_share: float
    effective_share: float
    natural_share: float
    draws_per_epoch: int
    steps_per_epoch: int
    expected_repeats_new: float
    expected_repeats_base: float

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def batch_mix(n_base: int, n_new: int, new_data_share: float,
              max_new_repeats_per_epoch: Optional[float], batch_size: int) -> BatchMix:
    """The batch mix of one epoch. Pure: no data is touched.

    One epoch draws ``n = n_base + n_new`` samples, as many as one pass over the
    union, in ``ceil(n / batch_size)`` steps.

    - ``new_data_share == 0`` or ``n_new == 0``: ``"uniform"``, a shuffle without
      replacement. Every record is drawn exactly once and the share of acquired
      records is the natural one, ``n_new / n``.
    - Otherwise ``"weighted"``: sampling with replacement in which an acquired
      record has probability ``s / n_new`` per draw and a base record
      ``(1 - s) / n_base``, where ``s`` is ``new_data_share``, lowered to
      ``max_new_repeats_per_epoch * n_new / n`` when that cap is set and binds.
      One acquired record is then drawn ``s * n / n_new`` times per epoch in
      expectation, and one base record ``(1 - s) * n / n_base`` times.

    ``s`` is a target, not a floor: a requested share below the natural share
    draws acquired records less often than a plain shuffle would.
    """
    if n_base < 0 or n_new < 0 or n_base + n_new == 0:
        raise ValueError(f"need at least one record, got n_base={n_base}, n_new={n_new}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not 0.0 <= new_data_share < 1.0:
        raise ValueError(f"new_data_share must be in [0, 1), got {new_data_share}")
    if max_new_repeats_per_epoch is not None and max_new_repeats_per_epoch <= 0:
        raise ValueError(f"max_new_repeats_per_epoch must be positive or None, got {max_new_repeats_per_epoch}")
    n = n_base + n_new
    natural = n_new / n
    steps = math.ceil(n / batch_size)
    if new_data_share == 0 or n_new == 0:
        return BatchMix(mode="uniform", n_base=n_base, n_new=n_new, requested_share=float(new_data_share),
                        effective_share=natural, natural_share=natural, draws_per_epoch=n,
                        steps_per_epoch=steps, expected_repeats_new=1.0, expected_repeats_base=1.0)
    if n_base == 0:
        raise ValueError("a weighted batch mix needs base records; with none, set new_data_share to 0")
    share = float(new_data_share)
    if max_new_repeats_per_epoch is not None:
        share = min(share, max_new_repeats_per_epoch * n_new / n)
    return BatchMix(mode="weighted", n_base=n_base, n_new=n_new, requested_share=float(new_data_share),
                    effective_share=share, natural_share=natural, draws_per_epoch=n, steps_per_epoch=steps,
                    expected_repeats_new=share * n / n_new, expected_repeats_base=(1.0 - share) * n / n_base)


# ── Loaders ─────────────────────────────────────────────────────────────────


def _loader_settings(config: TrainingConfig) -> Dict[str, Any]:
    """The DataLoader settings ``build_dataloaders`` uses on both of its loaders."""
    return dict(batch_size=config.batch_size, num_workers=config.num_workers, pin_memory=True,
                persistent_workers=config.num_workers > 0, collate_fn=collate_h5)


def training_loader(config: TrainingConfig, base: H5Records, acquired: Sequence[TrainingRecords], *,
                    new_data_share: float, max_new_repeats_per_epoch: Optional[float],
                    cycle: int, start_epoch: int = 0) -> Tuple[DataLoader, BatchMix]:
    """The training loader of one cycle over the base records and everything
    acquired so far, and the batch mix it implements.

    The union is a ``ConcatDataset`` with the base records first, then one dataset
    per non-empty ``acquired`` entry in the order given. The loader seed is
    ``config.seed + cycle`` so successive cycles do not replay one shuffle, and it
    is offset by ``start_epoch`` so a cycle resumed in the middle does not replay
    the draws of the epochs it already trained. In
    ``"weighted"`` mode the sampler draws ``steps_per_epoch * batch_size`` samples,
    which rounds ``draws_per_epoch`` up to whole batches.
    """
    base_dataset = h5_dataset(config, base.h5_path, base.ids, train=True)
    new_datasets = [records_dataset(config, records, train=True) for records in acquired if len(records) > 0]
    union = ConcatDataset([base_dataset] + new_datasets)
    # Counted on the datasets, not on the id tuples: the sampler weights are positional.
    n_base = len(base_dataset)
    n_new = len(union) - n_base
    mix = batch_mix(n_base, n_new, new_data_share, max_new_repeats_per_epoch, config.batch_size)

    generator = torch.Generator()
    generator.manual_seed(config.seed + cycle + 100_003 * start_epoch)
    if mix.mode == "uniform":
        loader = DataLoader(union, shuffle=True, generator=generator, **_loader_settings(config))
    else:
        sampler = union_sampler(n_base, n_new, mix.effective_share, mix.steps_per_epoch,
                                config.batch_size, generator)
        loader = DataLoader(union, sampler=sampler, generator=generator, **_loader_settings(config))
    logger.info("cycle %d training set: %d base + %d acquired records in %d source(s) | %s, %d steps/epoch, "
                "%.1f%% acquired per batch (natural %.1f%%), repeats per epoch: acquired %.2f, base %.2f",
                cycle, n_base, n_new, 1 + len(new_datasets), mix.mode, mix.steps_per_epoch,
                100.0 * mix.effective_share, 100.0 * mix.natural_share,
                mix.expected_repeats_new, mix.expected_repeats_base)
    return loader, mix


def validation_loader(config: TrainingConfig, h5_path: str, ids: Sequence[str]) -> DataLoader:
    """A validation loader over ``ids`` of an explicit file, in the order given:
    no augmentation, cropped around the peak, never shuffled."""
    dataset = h5_dataset(config, h5_path, ids, train=False)
    return DataLoader(dataset, shuffle=False, **_loader_settings(config))
