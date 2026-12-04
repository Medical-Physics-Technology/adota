"""The data layer of the active-learning training loop: ids, split check, record
table, the batch-mix math and the multi-source loaders.

Records are told apart by their beam energy: every synthetic record gets its own
energy, the loaders return it untouched by augmentation, so a batch can be mapped
back to the records, and the sources, it was drawn from.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from src.active_learning.training_loop.interfaces import DirRecords, H5Records, SourceSpec
from src.active_learning.training_loop.sources import (
    BatchMix,
    assert_split,
    batch_mix,
    h5_dataset,
    read_ids,
    records_dataset,
    source_metadata,
    training_loader,
    validation_loader,
)
from src.adota.config import DEFAULT_SCALE
from src.schemas.configs import TrainingConfig
from tests.retrospective.conftest import write_dataset

BASE_IDS = [f"base{i:02d}" for i in range(12)]
NEW_IDS = [f"new{i:02d}" for i in range(6)]
BASE_ENERGIES = [90.0 + i for i in range(12)]   # 90 .. 101 MeV
NEW_ENERGIES = [130.0 + i for i in range(6)]    # 130 .. 135 MeV
ENERGY_OF = dict(zip(BASE_IDS + NEW_IDS, BASE_ENERGIES + NEW_ENERGIES))
ID_OF = {int(energy): sample_id for sample_id, energy in ENERGY_OF.items()}
SAMPLE_SHAPE = (2, 160, 30, 30)


def make_config(batch_size: int = 4, num_workers: int = 0, seed: int = 7) -> TrainingConfig:
    return TrainingConfig(batch_size=batch_size, num_workers=num_workers, seed=seed)


def ids_in(energies: torch.Tensor) -> List[str]:
    """The record ids behind a batch's ``E`` tensor (stored normalised)."""
    span = DEFAULT_SCALE["max_energy"] - DEFAULT_SCALE["min_energy"]
    mev = energies.flatten().double().numpy() * span + DEFAULT_SCALE["min_energy"]
    return [ID_OF[int(round(value))] for value in mev]


def bare_file(path: Path, ids: Sequence[str], split: Optional[str] = None) -> Path:
    """An HDF5 file with empty record groups: enough for the id and split readers."""
    with h5py.File(path, "w") as handle:
        for sample_id in ids:
            handle.create_group(sample_id)
        if split is not None:
            handle.attrs["split"] = split
    return path


def write_dir_records(directory: Path, stems: Sequence[str], energies: Sequence[float]) -> Path:
    """Beamlet directories as ``get_single_record`` reads them, on a tiny grid."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    for stem, energy in zip(stems, energies):
        np.save(directory / f"{stem}_ct.npy", rng.uniform(-200.0, 400.0, size=(12, 12, 40)).astype(np.float32))
        np.save(directory / f"{stem}_flux.npy", rng.random((12, 12, 40), dtype=np.float32))
        np.save(directory / f"{stem}_ds.npy", rng.random((12, 12, 40), dtype=np.float32) * 1.0e6)
        (directory / f"{stem}_sim_res.json").write_text(
            json.dumps({"initial_energy": energy, "simulation_log": {"energy": [energy]}}))
    return directory


@pytest.fixture(scope="module")
def two_files(tmp_path_factory):
    """A base file and a pool file, written once: 12 and 6 records."""
    root = tmp_path_factory.mktemp("sources")
    base = write_dataset(root / "base.h5", BASE_IDS, seed=1, energies=BASE_ENERGIES)
    pool = write_dataset(root / "pool.h5", NEW_IDS, seed=2, energies=NEW_ENERGIES)
    return (H5Records(source="base", h5_path=str(base), ids=tuple(BASE_IDS)),
            H5Records(source="pool", h5_path=str(pool), ids=tuple(NEW_IDS)))


# ── read_ids ────────────────────────────────────────────────────────────────


def test_read_ids_without_csv_is_every_key_in_file_order(tmp_path):
    path = bare_file(tmp_path / "f.h5", ["b", "a", "c"])
    with h5py.File(path, "r") as handle:
        file_order = list(handle.keys())
    assert read_ids(SourceSpec(name="s", h5_path=str(path))) == file_order
    assert sorted(file_order) == ["a", "b", "c"]


def test_read_ids_from_csv_keeps_order_and_strings(tmp_path):
    # Ids a number parser would mangle: leading zeros, an exponent, a missing-value word.
    stored = ["007", "12", "1e5", "nan", "c0014d090ac29"]
    path = bare_file(tmp_path / "f.h5", stored)
    wanted = ["1e5", "007", "nan", "12"]
    csv = tmp_path / "ids.csv"
    pd.DataFrame({"sample_id": wanted, "other": range(4)}).to_csv(csv, index=False)
    ids = read_ids(SourceSpec(name="s", h5_path=str(path), ids_csv=str(csv)))
    assert ids == wanted and all(isinstance(sample_id, str) for sample_id in ids)


def test_read_ids_names_the_first_missing_id(tmp_path):
    path = bare_file(tmp_path / "f.h5", ["a", "b"])
    csv = tmp_path / "ids.csv"
    pd.DataFrame({"sample_id": ["a", "ghost", "b", "phantom"]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="'ghost'"):
        read_ids(SourceSpec(name="s", h5_path=str(path), ids_csv=str(csv)))


def test_read_ids_rejects_a_duplicate(tmp_path):
    path = bare_file(tmp_path / "f.h5", ["a", "b"])
    csv = tmp_path / "ids.csv"
    pd.DataFrame({"sample_id": ["a", "b", "a"]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="duplicate sample_id 'a'"):
        read_ids(SourceSpec(name="s", h5_path=str(path), ids_csv=str(csv)))


def test_read_ids_needs_a_sample_id_column(tmp_path):
    path = bare_file(tmp_path / "f.h5", ["a"])
    csv = tmp_path / "ids.csv"
    pd.DataFrame({"uuid": ["a"]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="no `sample_id` column"):
        read_ids(SourceSpec(name="s", h5_path=str(path), ids_csv=str(csv)))


# ── assert_split ────────────────────────────────────────────────────────────


def test_assert_split_match_returns_the_value(tmp_path):
    path = bare_file(tmp_path / "f.h5", ["a"], split="train")
    assert assert_split(SourceSpec(name="pool", h5_path=str(path), expected_split="train")) == "train"


def test_assert_split_without_expectation_reports_what_is_there(tmp_path):
    with_attr = bare_file(tmp_path / "with.h5", ["a"], split="validation")
    without = bare_file(tmp_path / "without.h5", ["a"])
    assert assert_split(SourceSpec(name="s", h5_path=str(with_attr))) == "validation"
    assert assert_split(SourceSpec(name="s", h5_path=str(without))) is None


def test_assert_split_mismatch_names_file_expected_and_found(tmp_path):
    path = bare_file(tmp_path / "f.h5", ["a"], split="validation")
    with pytest.raises(ValueError) as raised:
        assert_split(SourceSpec(name="pool", h5_path=str(path), expected_split="train"))
    message = str(raised.value)
    assert str(path) in message and "'train'" in message and "'validation'" in message


def test_assert_split_missing_attribute_is_an_error(tmp_path):
    path = bare_file(tmp_path / "f.h5", ["a"])
    with pytest.raises(ValueError, match="no `split` attribute"):
        assert_split(SourceSpec(name="pool", h5_path=str(path), expected_split="train"))


@pytest.mark.parametrize("split", ["validation", None])
def test_assert_split_allow_mismatch_warns_and_returns_found(tmp_path, caplog, split):
    path = bare_file(tmp_path / "f.h5", ["a"], split=split)
    spec = SourceSpec(name="pool", h5_path=str(path), expected_split="train")
    with caplog.at_level(logging.WARNING, logger="src.active_learning.training_loop.sources"):
        assert assert_split(spec, allow_mismatch=True) == split
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1 and "'train'" in warnings[0].getMessage()


# ── source_metadata ─────────────────────────────────────────────────────────


def _index_frame(ids: Sequence[str]) -> pd.DataFrame:
    """The columns ``record_metadata`` reads from ``<stem>_index.csv``."""
    n = len(ids)
    return pd.DataFrame({
        "sample_id": list(ids), "energy_mev": [100.0 + i for i in range(n)],
        "gantry_angle": [10.0 * i for i in range(n)], "beamlet_angles_0": [0.1] * n,
        "beamlet_angles_1": [-0.1] * n, "source_dataset": ["beamlet_pool"] * n,
        "patient_key": [f"key{i}" for i in range(n)], "spot_key": [f"spot{i}" for i in range(n)],
        "isocenter_mm_0": [1.0] * n, "isocenter_mm_1": [2.0] * n, "isocenter_mm_2": [3.0] * n})


def test_source_metadata_from_attributes_adds_only_the_source(two_files):
    _, pool = two_files
    order = [NEW_IDS[3], NEW_IDS[0], NEW_IDS[5]]
    frame = source_metadata(SourceSpec(name="pool", h5_path=pool.h5_path), order)
    assert frame["sample_id"].tolist() == order and frame["source"].tolist() == ["pool"] * 3
    assert frame["energy_mev"].tolist() == pytest.approx([ENERGY_OF[sample_id] for sample_id in order])
    assert not {"collection", "pool_anatomy", "pool_patient_id", "num_primaries"} & set(frame.columns)


def test_source_metadata_reads_the_pool_columns_from_the_index(tmp_path):
    ids = ["a", "b", "c"]
    path = bare_file(tmp_path / "pool.h5", ids)
    index = _index_frame(ids).assign(
        pool_dataset=["NSCLC-Radiomics", "Lung-PET-CT-Dx", "Prostate-AEC"],
        pool_anatomy=["thoracic", "thoracic", "pelvic"], pool_patient_id=["001", "002", "003"],
        num_primaries=[1.0e6, 1.0e6, 1.0e7])
    index.to_csv(path.with_name("pool_index.csv"), index=False)
    frame = source_metadata(SourceSpec(name="pool", h5_path=str(path)), ["c", "a"])
    assert frame["sample_id"].tolist() == ["c", "a"] and len(frame) == 2
    assert frame["collection"].tolist() == ["Prostate-AEC", "NSCLC-Radiomics"]
    assert frame["pool_anatomy"].tolist() == ["pelvic", "thoracic"]
    assert frame["pool_patient_id"].tolist() == ["003", "001"]     # kept as text
    assert frame["num_primaries"].tolist() == [1.0e7, 1.0e6]
    assert frame["energy_mev"].tolist() == [102.0, 100.0] and frame["source"].tolist() == ["pool", "pool"]
    assert "pool_dataset" not in frame.columns


def test_source_metadata_leaves_out_columns_the_index_lacks(tmp_path):
    ids = ["a", "b"]
    path = bare_file(tmp_path / "base.h5", ids)
    _index_frame(ids).assign(num_primaries=[1.0e7, 1.0e7]).to_csv(path.with_name("base_index.csv"), index=False)
    frame = source_metadata(SourceSpec(name="v3", h5_path=str(path)), ids)
    assert frame["num_primaries"].tolist() == [1.0e7, 1.0e7] and frame["source"].tolist() == ["v3", "v3"]
    assert not {"collection", "pool_anatomy", "pool_patient_id"} & set(frame.columns)


# ── batch_mix ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("n_base, n_new, share", [(100, 20, 0.0), (100, 0, 0.25), (0, 30, 0.0)])
def test_batch_mix_uniform(n_base, n_new, share):
    mix = batch_mix(n_base, n_new, share, None, batch_size=8)
    n = n_base + n_new
    assert mix.mode == "uniform" and mix.draws_per_epoch == n and mix.steps_per_epoch == math.ceil(n / 8)
    assert mix.effective_share == mix.natural_share == pytest.approx(n_new / n)
    assert mix.expected_repeats_new == mix.expected_repeats_base == 1.0
    assert mix.requested_share == share and (mix.n_base, mix.n_new) == (n_base, n_new)


def test_batch_mix_weighted():
    mix = batch_mix(900, 100, 0.25, None, batch_size=56)
    assert mix.mode == "weighted" and mix.draws_per_epoch == 1000 and mix.steps_per_epoch == 18
    assert mix.requested_share == mix.effective_share == 0.25 and mix.natural_share == pytest.approx(0.1)
    assert mix.expected_repeats_new == pytest.approx(2.5)            # 0.25 * 1000 / 100
    assert mix.expected_repeats_base == pytest.approx(750.0 / 900.0)


def test_batch_mix_cap_lowers_the_share():
    mix = batch_mix(900, 100, 0.5, 2.0, batch_size=10)
    assert mix.mode == "weighted" and mix.requested_share == 0.5
    assert mix.effective_share == pytest.approx(0.2)                  # 2.0 * 100 / 1000
    assert mix.expected_repeats_new == pytest.approx(2.0)
    assert mix.expected_repeats_base == pytest.approx(800.0 / 900.0)


def test_batch_mix_cap_that_does_not_bind_changes_nothing():
    assert batch_mix(900, 100, 0.25, 10.0, batch_size=10) == batch_mix(900, 100, 0.25, None, batch_size=10)


@pytest.mark.parametrize("n_base, n_new, share, cap, batch_size", [
    (900, 100, 0.25, None, 56), (900, 100, 0.5, 2.0, 10), (61355, 2531, 0.25, 3.0, 56),
    (300, 200, 0.25, None, 8), (7, 5, 0.9, 0.5, 4), (100, 20, 0.0, None, 8), (100, 0, 0.3, 1.0, 8)])
def test_batch_mix_expected_draws_add_up_to_one_epoch(n_base, n_new, share, cap, batch_size):
    mix = batch_mix(n_base, n_new, share, cap, batch_size)
    drawn = mix.expected_repeats_new * mix.n_new + mix.expected_repeats_base * mix.n_base
    assert drawn == pytest.approx(mix.draws_per_epoch) and mix.draws_per_epoch == n_base + n_new
    assert 0.0 <= mix.effective_share <= max(mix.requested_share, mix.natural_share)
    if cap is not None and mix.mode == "weighted":
        assert mix.expected_repeats_new <= cap + 1e-12
    assert mix.steps_per_epoch * batch_size >= mix.draws_per_epoch > (mix.steps_per_epoch - 1) * batch_size


@pytest.mark.parametrize("arguments", [
    (0, 50, 0.25, None, 8),      # weighted without base records
    (0, 0, 0.0, None, 8),        # no records at all
    (10, 5, 1.0, None, 8),       # the share must leave room for base records
    (10, 5, -0.1, None, 8),
    (10, 5, 0.25, 0.0, 8),       # a cap of zero would draw no acquired record
    (10, 5, 0.25, None, 0)])
def test_batch_mix_rejects_what_it_cannot_mix(arguments):
    with pytest.raises(ValueError):
        batch_mix(*arguments)


def test_batch_mix_as_dict_is_plain_json():
    mix = batch_mix(900, 100, 0.25, 4.0, batch_size=56)
    assert isinstance(mix, BatchMix) and json.loads(json.dumps(mix.as_dict())) == mix.as_dict()
    assert set(mix.as_dict()) == {
        "mode", "n_base", "n_new", "requested_share", "effective_share", "natural_share",
        "draws_per_epoch", "steps_per_epoch", "expected_repeats_new", "expected_repeats_base"}


# ── Datasets ────────────────────────────────────────────────────────────────


def test_h5_dataset_serves_exactly_the_ids_given(two_files):
    base, _ = two_files
    wanted = [BASE_IDS[5], BASE_IDS[1]]
    train = h5_dataset(make_config(), base.h5_path, wanted, train=True)
    assert train.record_ids == wanted and train.augmentation and not train.cropp
    assert not train.indexes_to_exclude_list_path
    x, energy, y = train[0]
    assert tuple(x.shape) == SAMPLE_SHAPE and tuple(y.shape) == (1, 160, 30, 30) and tuple(energy.shape) == (1,)

    validation = h5_dataset(make_config(), base.h5_path, wanted, train=False)
    assert validation.cropp and not validation.augmentation
    with pytest.warns(UserWarning):
        first, second = validation[1], validation[1]
    assert torch.equal(first[0], second[0]) and torch.equal(first[2], second[2])


def test_h5_dataset_refuses_an_empty_id_list(two_files):
    base, _ = two_files
    with pytest.raises(ValueError, match="no record ids"):
        h5_dataset(make_config(), base.h5_path, [], train=True)


def test_records_dataset_reads_directory_records(tmp_path):
    directory = write_dir_records(tmp_path / "mc", ["s0", "s1"], [140.0, 141.0])
    records = DirRecords(source="mc", entries=((str(directory), "s0"), (str(directory), "s1")), ids=("s0", "s1"))
    dataset = records_dataset(make_config(), records, train=True)
    assert len(dataset) == 2 and dataset.augmentation and dataset.normalize_flux
    x, energy, y = dataset[1]
    assert tuple(x.shape) == SAMPLE_SHAPE and tuple(y.shape) == (1, 160, 30, 30) and tuple(energy.shape) == (1,)
    # The flux is min-max normalised per crop before the resample, so it stays inside [0, 1].
    assert x.dtype == torch.float32 and 0.0 <= float(x[1].min()) and float(x[1].max()) <= 1.0
    assert not records_dataset(make_config(), records, train=False).augmentation
    raw_flux = TrainingConfig(normalize_flux_only=False)
    assert not records_dataset(raw_flux, records, train=True).normalize_flux

    centerline = TrainingConfig(flux_mode="centerline_fixed")
    with pytest.raises(ValueError, match="analytical flux only"):
        records_dataset(centerline, records, train=True)
    with pytest.raises(TypeError):
        records_dataset(make_config(), "not records", train=True)


# ── Loaders ─────────────────────────────────────────────────────────────────


def _epoch(loader) -> List[str]:
    """One pass over ``loader``: the record id behind every sample, in draw order."""
    seen: List[str] = []
    for x, energy, y in loader:
        assert tuple(x.shape[1:]) == SAMPLE_SHAPE and tuple(y.shape[1:]) == (1, 160, 30, 30)
        assert energy.shape == (x.shape[0], 1) and x.dtype == y.dtype == torch.float32
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        seen.extend(ids_in(energy))
    return seen


def test_training_loader_uniform_sees_every_record_once(two_files):
    base, pool = two_files
    loader, mix = training_loader(make_config(batch_size=4), base, [pool], new_data_share=0.0,
                                  max_new_repeats_per_epoch=None, cycle=1)
    assert mix.mode == "uniform" and (mix.n_base, mix.n_new) == (12, 6)
    assert mix.steps_per_epoch == len(loader) == 5 and mix.effective_share == pytest.approx(6 / 18)
    first, second = _epoch(loader), _epoch(loader)
    assert sorted(first) == sorted(second) == sorted(BASE_IDS + NEW_IDS)
    assert first != BASE_IDS + NEW_IDS                 # shuffled, not the concat order


def test_training_loader_seed_follows_the_cycle(two_files):
    base, pool = two_files

    def order(cycle: int) -> List[int]:
        loader, _ = training_loader(make_config(seed=7), base, [pool], new_data_share=0.0,
                                    max_new_repeats_per_epoch=None, cycle=cycle)
        return list(iter(loader.sampler))

    assert order(1) == order(1) and order(1) != order(2)


def test_training_loader_without_acquired_records_is_the_base_set(two_files):
    base, pool = two_files
    empty = H5Records(source="pool", h5_path=pool.h5_path, ids=())
    loader, mix = training_loader(make_config(), base, [empty], new_data_share=0.25,
                                  max_new_repeats_per_epoch=None, cycle=0)
    assert mix.mode == "uniform" and mix.n_new == 0 and len(loader.dataset) == 12
    assert sorted(_epoch(loader)) == sorted(BASE_IDS)


def test_training_loader_weighted_share_of_new_records(two_files):
    base, pool = two_files
    loader, mix = training_loader(make_config(batch_size=4), base, [pool], new_data_share=0.5,
                                  max_new_repeats_per_epoch=None, cycle=1)
    assert mix.mode == "weighted" and mix.effective_share == 0.5 and mix.natural_share == pytest.approx(1 / 3)
    assert len(loader) == mix.steps_per_epoch == 5 and loader.sampler.num_samples == 20

    # The sampler alone, pooled over many epochs: 10,000 draws put the binomial sigma at 0.5%.
    drawn = np.array([index for _ in range(500) for index in loader.sampler])
    assert drawn.min() >= 0 and drawn.max() == 17
    assert np.mean(drawn >= mix.n_base) == pytest.approx(mix.effective_share, abs=0.02)
    per_record = np.bincount(drawn, minlength=18) / 500.0 * (mix.draws_per_epoch / 20.0)
    assert per_record[mix.n_base:].mean() == pytest.approx(mix.expected_repeats_new, rel=0.05)
    assert per_record[:mix.n_base].mean() == pytest.approx(mix.expected_repeats_base, rel=0.05)

    # Through the loader itself: 8 epochs of 20 samples, each mapped back to its source.
    seen = [sample_id for _ in range(8) for sample_id in _epoch(loader)]
    assert len(seen) == 160 and set(seen) <= set(BASE_IDS + NEW_IDS)
    share = sum(sample_id in NEW_IDS for sample_id in seen) / len(seen)
    assert share == pytest.approx(mix.effective_share, abs=4 * math.sqrt(0.25 / len(seen)))
    assert max(Counter(seen).values()) > 1             # with replacement


def test_training_loader_weighted_share_honours_the_cap(two_files):
    base, pool = two_files
    loader, mix = training_loader(make_config(batch_size=4), base, [pool], new_data_share=0.8,
                                  max_new_repeats_per_epoch=1.5, cycle=3)
    assert mix.mode == "weighted" and mix.requested_share == 0.8
    assert mix.effective_share == pytest.approx(0.5) and mix.expected_repeats_new == pytest.approx(1.5)
    drawn = np.array([index for _ in range(500) for index in loader.sampler])
    assert np.mean(drawn >= mix.n_base) == pytest.approx(0.5, abs=0.02)


def test_training_loader_mixes_h5_and_directory_records(two_files, tmp_path):
    base, pool = two_files
    directory = write_dir_records(tmp_path / "mc", ["s0", "s1"], [140.0, 141.0])
    bought = DirRecords(source="mc", entries=((str(directory), "s0"), (str(directory), "s1")), ids=("s0", "s1"))
    loader, mix = training_loader(make_config(batch_size=4), base, [pool, bought], new_data_share=0.0,
                                  max_new_repeats_per_epoch=None, cycle=1)
    assert (mix.n_base, mix.n_new) == (12, 8) and len(loader.dataset) == 20
    shapes = {tuple(dataset[0][0].shape) for dataset in loader.dataset.datasets}
    assert shapes == {SAMPLE_SHAPE}
    n_samples = sum(x.shape[0] for x, _, _ in loader)
    assert n_samples == 20


def test_training_loader_two_files_with_worker_processes(two_files):
    """Two generators over two files inside DataLoader workers: no shared handle."""
    base, pool = two_files
    loader, mix = training_loader(make_config(batch_size=4, num_workers=2), base, [pool],
                                  new_data_share=0.0, max_new_repeats_per_epoch=None, cycle=1)
    assert loader.num_workers == 2 and mix.mode == "uniform"
    assert sorted(_epoch(loader)) == sorted(BASE_IDS + NEW_IDS)


def test_validation_loader_keeps_the_order_given(two_files):
    _, pool = two_files
    order = [NEW_IDS[4], NEW_IDS[0], NEW_IDS[5], NEW_IDS[2], NEW_IDS[1]]
    loader = validation_loader(make_config(batch_size=2), pool.h5_path, order)
    assert len(loader) == 3 and not loader.dataset.augmentation and loader.dataset.cropp
    with pytest.warns(UserWarning):
        first, second = _epoch(loader), _epoch(loader)
    assert first == second == order


def test_training_without_augmentation_still_reaches_the_model_input_size(tmp_path):
    """The stored window is larger than the model input; with augmentation off the
    training dataset must fall back to the fixed crop, not hand over the raw window."""
    path = write_dataset(tmp_path / "base.h5", ["a", "b"], seed=1)
    config = dataclasses.replace(make_config(), augmentation=False)
    x, _, y = h5_dataset(config, str(path), ["a", "b"], train=True)[0]
    assert tuple(x.shape) == (2, 160, 30, 30) and tuple(y.shape) == (1, 160, 30, 30)
