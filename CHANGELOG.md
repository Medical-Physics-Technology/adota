# Changelog

All notable changes to this project are documented in this file. This project
adheres to [Semantic Versioning](https://semver.org).

## [Unreleased]

The difficulty score becomes computable for a beamlet that has not been
simulated. The score of `research/acquisition_function_final_summary.md` was
fitted on features that used the Monte Carlo dose to locate the Bragg peak (and,
for the dose-weighted edge metrics, as the quantity itself); `src/acquisition/`
supplies an analytic dose from the CT, the flux and the energy instead, and
exposes the score as one call on a full CT grid for the active-learning loop.
Model behaviour is **unchanged**; the reference study's numbers are unchanged.

### Changed (v3 is the training dataset)

- **The v2 training HDF5 and the `dota_pytorch` checkout are gone, so nothing points
  at them any more.** 34 configs, scripts and tests move to
  `/scratch/mstryja/DoTA_dataset_v3/trainset_pelvis_initial_test_one_ct_downsampled_v3_all_SingleGaussian.h5`.
  `scripts/docs/build_beamlet_h5.md` keeps its v2 references: it describes the
  v2-to-v3 build. A seeded `train_val_split` shuffles by position and v3 has three
  records more than v2 minus the list, so a new draw on v3 is a different split from
  a v2 run. Splits frozen on disk are untouched.
- **The exclusion list is optional.** `H5PYGenerator` no longer has a default list:
  no `indexes_to_exclude_list` (or an empty one) excludes nothing, and a path that
  does not exist still raises. v3 holds none of the 952 listed ids and no empty
  dose, so the list drops nothing there. `RetroConfig.exclude_indexes_path` now
  defaults to `None`, and the retrospective loop, `cross_fit_partition.py`,
  `model_hpo_training.py`, `ensemble_hpo.py` and `hpo_figures.py` accept it unset.
- **Removed `DEFAULT_EXCLUDE_PATH`** from `src.active_learning.retrospective.dataset`.
  New: `read_optional_exclusions` in the same module.
- **`data/excluded_indexes/` is tracked.** It was gitignored, so a fresh clone lacked
  it. `scripts/build_beamlet_h5.py` still requires the list to rebuild v3 from raw
  records; its sha256 `425047...` matches the `exclusion_list_sha256` stored in v3.

### Added

- **`training_curves_figure` in `src.figures.al_curves` takes `log_y` and `val_reference`.**
  `log_y=False` draws linear loss axes: a warm-started run moves within less than a decade,
  where the log axis showed no tick labels. `val_reference=(value, label)` draws a dashed
  line on the validation panel, e.g. the starting model's loss. Defaults keep the old figure.
- **`scripts/training/al_training_loop.py`**: the active-learning training loop. One arm
  starts from a trained model and, every cycle, draws candidates from a labelled pool,
  scores them, lets a strategy pick `k`, reveals their labels and trains on the base records
  plus everything acquired, with a fixed share of each batch drawn from acquired records.
  Config `scripts/training/config_al_training_loop.yaml`; guide, parameter reference and
  the sampling math in `scripts/training/README.md`. The first experiment's two arms are
  `config_al_run1_topk.yaml` and `config_al_run1_random.yaml` (15% of the pool per cycle,
  4 cycles of a fixed 25 epochs, plain shuffle of base plus acquired). Library:
  `src.active_learning.training_loop` (`interfaces`, `config`, `sources`, `candidates`,
  `scoring`, `labelling`, `stopping`, `ledger`, `run_state`, `loop`). The candidate source, scorer, label
  provider and stopping rule are registered by name (`CANDIDATE_SOURCES`, `SCORERS`,
  `LABEL_PROVIDERS`, `STOPPING_RULES`); strategies stay in
  `src.active_learning.retrospective.sampling`.
- **`scripts/training/al_peak_inside_crop_ids.py`** and
  `src.active_learning.training_loop.eligibility`: the ids of a source's records whose analytic
  Bragg peak lies inside the crop, written once and named as `pool.ids_csv`, so no arm can draw a
  beamlet that has no difficulty score.
- **`scripts/active_learning/score_per_model.py`** (EXP-0025): the difficulty score against
  each model's error, an add-on to a finished engine-drivers run. Per model (the five fit
  models, the evaluated ADoTA model and the pencil beam), the Spearman correlation of the
  averaged score and of the model's own score with GPR 2%/2mm failure, MAPE and RDE, pooled
  and per site; median GPR and MAPE per score decile; two figures. Config
  `config_score_per_model.yaml`, guide `scripts/docs/score_per_model.md`. Library:
  `src.engine_drivers.score_per_model`; figure `src.figures.score_per_model`.
- **`scripts/training/al_subsample_ids.py`** and
  `src.active_learning.training_loop.subsample`: a seeded uniform share of an ids file, for
  running the loop at reduced scale through `base.ids_csv` and `pool.ids_csv`.
- **Gamma is optional in the per-record metrics.** `record_metrics` and `evaluate_metrics` in
  `src.active_learning.retrospective.validation` take `with_gamma` (default `True`, unchanged);
  with `False` gamma is not computed and `gpr` is NaN, every other value identical. `CycleSpec`
  gains `cadence_gamma` (default `True`, unchanged). The training loop sets it from the new
  config key `validation.gamma_on_cadence`, default `false`: RDE, MAPE and dR80 on the cadence,
  gamma once per cycle at its end on the whole validation set. Those cadence files are named
  `..._subsample_no_gamma.csv`.
- **`StopCycle`** in `src.active_learning.retrospective.trainer`: raised from an `on_epoch`
  callback, it ends a cycle of `train_cycle` cleanly at that epoch (the whole validation set
  is evaluated and logged, the summary carries `stopped_early`). The summary of every
  `train_cycle` call gains the key `stopped_early`; callers that never raise it are unchanged.
- **`scripts/active_learning/engine_error_drivers.py`**: what drives the dose error of ADoTA
  and the pencil beam (EXP-0023). Stages `pba`, `adota`, `score`, `panels`, `analyse`,
  `ct_vs_error`, `dataset_overview`, `voxel_hu_error`, `voxel_decomposition`, `score_table`;
  config `config_engine_error_drivers.yaml`; guide `scripts/docs/engine_error_drivers.md`.
  New package `src.engine_drivers`: `pba` (pool fields, crop check, pencil-beam dose on the
  model grid), `adota`, `scoring` (errors against the export's Monte Carlo through
  `record_metrics`), `geometry` (`air_gap_mm`, `lowdensity_path_mm`), `importance`,
  `analysis`, `ct_vs_error`, `dataset_overview`, `hu_histogram`, `overview_stage`,
  `voxel_hu_error`, `voxel_decomposition`, `score_table`. New figure modules
  `src.figures.engine_drivers` (`engine_panel_figure`), `src.figures.ct_vs_error`
  (`correlation_overview`, `feature_shape_grid`, `feature_vs_error_grid`,
  `error_vs_feature_grid`), `src.figures.dataset_overview` (`site_hu_histograms_figure`,
  `energy_by_site_figure`, `spot_positions_figure`, `gantry_polar_figure`) and
  `src.figures.voxel_hu_error` (`hu_error_grid`).
- **`flux_weighted_hu`** is public in `src.acquisition.explain.profiles` (was
  `_flux_weighted_hu`).
- **`scripts/active_learning/difficulty_explain.py`**: why a beamlet gets its difficulty
  score. Exact additive contributions of the 30 features (the linear form makes them the
  SHAP values, no sampling), for the deployed score v2, for the five per-member ridges it
  averages (refitted on the frozen fit rows and accepted only if their mean reproduces the
  deployed weights to 1e-8) and for the sparse variant; feature groups by correlation;
  pair contrasts; member agreement; beam-path figures. New package `src.acquisition.explain`
  (`contributions`, `members`, `groups`, `placement`, `profiles`, `analysis`, `report`,
  `tables`) and `src.figures.difficulty_explain` (`contribution_figure`, `contrast_figure`,
  `beam_path_figure`, `group_colors`). Guide: `scripts/docs/difficulty_explain.md`.
  Across patients (`config_difficulty_explain_pool.yaml`): examples drawn per anatomy from
  the pool and decile profiles of every reference beamlet, `src.acquisition.explain.population`
  (`select_examples`, `population_groups`, `decile_profiles`, `variance_share`,
  `leading_group_share`, `profile_agreement`) and `decile_profile_figure`. The script writes
  PNG figures and CSV tables by default (`figure_formats`, `latex_tables`).
- `src.figures.beamlet_hardness.annotated_heatmap` takes `formats` (default unchanged).
- **`scripts/active_learning/difficulty_engine_grids.py`**: the input-only difficulty
  score against dose engines on saved beamlet grids, with
  `src.active_learning.ensemble.engine_grids` and
  `src.figures.difficulty_engine_grids` (`difficulty_story_figure`,
  `difficulty_trend_figure`).
- **`src.pencil_beam.saved_stages`**: `add_adota_predictions`, `score_blocks` and
  `load_adota_engine`, moved out of `scripts/pencil_beam/score_saved_beamlets.py`. An
  ADoTA engine can now name a training snapshot with `checkpoint` and `model_config`;
  `write_missing_predictions` takes a `scale`.

- **Scorer v2 in the active-learning loop**: `scripts/config_al.yaml` sets
  `candidates.scorer_path` to the vendored
  `src/acquisition/data/analytic_scorer_v2_exp0014.json` (`src.acquisition.scorer.SCORER_V2`).
  `CandidateConfig` gains `scorer_path`; without it the deployed v1 score stays the
  default. `scripts/config_al_retro_loop.yaml` keeps its own refit: 11 of its 12 V scans
  are among scorer v2's fit scans.
- **`scripts/active_learning/difficulty_noise_floor.py`** with its config and guide: the
  EXP-0014 noise-floor analysis on the paired 1e6 / 1e7 beamlets, with a fixed pass rule.
  New in `src.active_learning.ensemble.noise_floor`: `partial_pearson_with_interval`,
  `agreement_drop`, `peak_statistics`, `renormalised_errors`, `top_k_overlap`,
  `score_decile_table`, `NoiseFloorThresholds`, `noise_floor_checks`; `floor_ratio` takes `primaries_ratio`. New in
  `src.active_learning.ensemble.independence`: `read_ids`, `inside_crop_features`,
  `common_population`. New figure `src.figures.ensemble_agreement.noise_floor_figure`.
  `src.figures.hpo.finalist_beamlet_figure` takes `reference_label` and `plane_titles`.
- **`al_build_beamlet_pool.py noise-plan`** with
  `scripts/config_beamlet_pool_noise_1e6.yaml` and `_1e7.yaml`: new beamlets of a
  few test patients from the pool planner, planned into the stores of two Monte
  Carlo realisations (the noise floor of EXP-0014). New module
  `src.active_learning.beamlet_pool.noise` (`select_patients`, `patient_batches`,
  `pair_config_differences`). New output: `<store>/plan/noise_selection.csv`.
- **`scripts/active_learning/difficulty_independence.py`** with its config, its guide, a
  `manifest.json` in every run, `src.active_learning.ensemble.independence` and
  `src.active_learning.ensemble.noise_floor`: the EXP-0014 closing analysis
  (leave-one-member-out gap, scorer v2) and the noise-floor diagnostics.
- **`src/model_search/`**: hyperparameter optimisation and training of a single
  ADoTA model. `space` (`validate_space`, `suggest`, `build_candidate`,
  `rejection`, `Candidate`: a YAML search space over `TrainingConfig` fields to
  Optuna suggestions to a checked configuration), `runs` (`resolve_ids`,
  `prepare_ids`, `scan_overlap`, `RunSpec`, `train_run`, `select_winner`: record
  sets and one warmup-plus-cosine training run through `train_cycle`), `study`
  (`open_study`, `fail_stale_trials`, `make_objective`, `stop_at_budget`,
  `n_trained`, `top_trials`, `SearchContext`: the Optuna study on a journal file).
- **`scripts/model_hpo_training.py`** with `scripts/config_model_hpo_training.yaml`:
  commands `search`, `confirm`, `final`, `test`. New output format: a
  `model_hpo_<ts>/` run directory with `ids/`, `search/study.journal`,
  `search/trials.csv`, `confirm/results.csv`, `confirm/selection.json`,
  `final/checkpoints/last.pth`, `test/summary.json`. Guide:
  `scripts/docs/model_hpo_training.md`.
- `src.active_learning.retrospective.trainer.train_cycle` takes an optional
  `on_epoch(epoch, record)` callback, called after each epoch is logged and
  checkpointed; existing callers are unchanged.
- Dependency: `optuna>=4,<5`.
- **Gradient clipping**: `TrainingConfig.max_grad_norm` (default `None`, off; existing
  configs behave as before) and `train_one_epoch(..., max_grad_norm=None)`, passed
  through by `train_cycle` and `scripts/train_adota.py`. New output format: every
  epoch's training stats gain `grad_norm_median`, `grad_norm_max` (per-step norms
  before clipping), `max_grad_norm` and `n_clipped`.
- `model_hpo_training.py final` gains `--max-grad-norm`, `--warmup-epochs` (written
  into the run's config under `final:` as a recorded deviation; `stage_overrides`)
  and `--restart` (moves an existing `final/` to `final_aborted_<ts>/`).
- `model_hpo_training.py final` gains `--dropout-rate` (the attention dropout, a
  recorded deviation like the two above) and `--name final_<tag>`, which trains a
  variant in `<run>/final_<tag>/` beside `final/`, inheriting the `final:`
  overrides; `test` gains `--name` to evaluate the chosen one (the test set is
  still used once per run). New helpers `final_overrides`, `final_config`.
- `model_hpo_training.py export --run-dir <run> --name <final> --out models/<name>` writes a
  final model as a deployable `models/<name>/` folder (`best_model.pth` as a bare state dict of
  the weights `test` evaluated, `hyperparams.json` from `DoTA3D_v3.to_dict`, `provenance.json`,
  `comments.txt`); `src.adota.utils.load_model` reads it.
- **`scripts/pencil_beam/score_saved_beamlets.py` takes a list of engines** (`engines:`, each a
  `name`, a `kind` of `pencil_beam` or `adota`, a file `suffix` and its model), so any number of
  ADoTA models are scored beside the pencil beam on saved MC grids. New in
  `src.pencil_beam.saved_beamlets`: `Engine`, `engine_tag`, `engines_from_config`,
  `engines_to_score`, `load_doses`; `compute_field_pba` and `write_missing_predictions` gain
  `suffix` and `provenance_file`; `score_beamlet` takes the engines as an optional fifth task
  element. A config with `pencil_beam:` + `adota:` reads as before (`PBA`, `ADoTA`; same columns,
  same scores). New output format: `summary_table.csv`, per-patient and `summary_groups` groups in
  `summary.json`, per-engine provenance files (`adota_provenance<suffix>.json`), `<engine>_run.json`
  instead of `pba_run.json` for a renamed pencil-beam engine, figure names prefixed by the engine
  name, and `run_config.json` lists the engines and `pencil_beam_model_fingerprints` (was
  `pencil_beam_model_fingerprint`). `metrics.json` is now a per-engine cache: `score` only scores
  engines it does not hold.
- `src.active_learning.retrospective.lr_schedule.fixed_lr` gains the
  `"warmup_cosine"` schedule for runs that start from scratch: warmup epoch `e`
  of `W` at `lr0 * (e + 1) / (W + 1)` and a cosine that ends above `lr_min`, so
  no epoch trains at a learning rate of 0. `"cosine_per_cycle"` is unchanged.
  `model_hpo_training.py` reads `lr_schedule` from its config (per stage
  optionally) and defaults to `"cosine_per_cycle"` for runs frozen without it.
- **`src/active_learning/retrospective/experiment_compare.py`**: compare two
  retrospective experiments run by run. `strategy_runs`, `pair_runs` (pairs on
  strategy and seed), `selection_identity` (same records in the same order per
  pair and cycle), `cycle_table` (boundary metrics, the median of the last k
  subsample evaluations, snapshot noise, divergence), `paired_deltas`,
  `summarize_deltas`, `loss_curves`.
- **`src/figures/al_experiment_comparison.py`**: `schedule_and_loss_figure`,
  `paired_quality_figure`, `strategy_endpoint_figure`, `stability_figure`.
- **`scripts/al_compare_experiments.py`** with `config_al_compare_experiments.yaml`.
  New output format: `al_compare_experiments_<ts>/` with `selection_identity.csv`,
  `cycle_table.csv`, `paired_deltas.csv`, `paired_summary.csv`, `consistency.json`
  and figures G1 to G4 with their CSVs. Guide: `scripts/docs/al_compare_experiments.md`.
- **`src/metrics/gamma_beamlet_benchmark.py`, `src/metrics/gamma_beamlet_report.py`
  and `scripts/gamma_beamlet_benchmark.py`**: the four-rung gamma deviation
  ladder at *beamlet* scale (160 x 30 x 30), where the plan-level speed-ups of
  1.5.0 do not carry over: the GPU is a median 2-7x faster on a beamlet against
  18-33x on a plan, and float32 buys nothing over float64 because the kernels
  are no longer the bottleneck. Times both the NumPy entry point and the
  device-resident one, the latter being the training path. See
  `scripts/docs/gamma_beamlet_benchmark.md` and `docs/gamma_beamlet/`.
- **EXP-0008 evidence harnesses** (`src/metrics/gamma_pool_benchmark.py`,
  `gamma_scaling_benchmark.py`, `gamma_map_agreement.py`,
  `benchmark_provenance.py`; `scripts/gamma_pool_benchmark.py`,
  `gamma_scaling_benchmark.py`, `gamma_profile_beamlet.py`,
  `gamma_plan_map_agreement.py`) and their reductions
  (`src/metrics/gamma_evidence_summaries.py`, `gamma_evidence_latex.py`,
  `src/figures/gamma_scaling.py`, `scripts/analysis/audit_gamma_report.py`).
  `gamma_beamlet_report.paired_speedups` raises `MatchedSetError` on unmatched
  case sets; the ratio-of-medians `speedup` is now withheld there too.
  `gamma_beamlet_benchmark.sweep` retains every repetition, rotates the rung
  order per beamlet and records the resolved configuration. The rung and
  criterion specs moved to `src/metrics/gamma_beamlet_specs.py` and pair
  construction to `src/metrics/gamma_beamlet_pairs.py`; both are re-exported.
  See `scripts/docs/gamma_evidence.md`.
- **`src/figures/gamma_backend_performance.py`**:
  `gamma_backend_performance_figure`, the two-scale timing and speed-up panels.
- **`scripts/analysis/report_gamma_acceleration.py`**: assembles both gamma
  benchmarks into the LaTeX tables, figure and CSVs of the gamma-acceleration
  technical report under `reports/technical-reports/gamma-pass-rate/`.
- **DoseCUDA source and citation**: `docs/pencil_beam.md` gains a "Source, version,
  licence and citation" section (the repository, the pinned commit `0d4db1f4f736`,
  GPL-2.0, and the citation the DoseCUDA authors ask for, Bhattacharya et al., J Appl
  Clin Med Phys 2025, doi:10.1002/acm2.70093, with BibTeX); the three pencil-beam
  guides, both READMEs, `src/pencil_beam/__init__.py` and `provision_dosecuda.sh`
  link the repository and give the citation.
- **`src/pencil_beam/`**: the DoseCUDA proton pencil beam, commissioned against MCsquare.
  `kernels.load_dose_kernels` (the compiled extension, loaded by path);
  `rlsp.hu_to_rlsp_table` / `write_rlsp_csv` (HU -> RLSP from MCsquare's scanner and Geant4
  stopping powers); `beam_model.PencilBeamModel` (DoseCUDA lookup-table layout, `read` / `write`,
  `at_energy` range-scaled interpolation, `kernel_model`), `read_rlsp_curve`, `hu_to_rlsp`;
  `commissioning.CommissioningConfig`, `commissioning_phantom`, `run_commissioning_beamlets`,
  `depth_profile`, `kernel_halo`, `fit_primary_sigma`, `kernel_sigma_profile`, `distal_r80`,
  `physical_to_wet`, `fit_energy_node`, `fit_model`; `pipeline.fit_from_runs`, `validate_water`,
  `provenance`, `write_rows_csv`; `model_card.write_model_card` (the `README.md` of a commissioned
  model: beam, units, usage, measured accuracy); `engine.PencilBeamEngine`, `mc_frame_to_dosecuda`;
  `metrics.criteria_from_config`, `dose_bbox`, `gamma_pass_rates`, `dose_agreement`;
  `comparison.ComparisonSettings`, `compare_block`, `summarize`.
- **`src/figures/pencil_beam.py`**: `commissioning_run_figure`, `commissioning_summary_figure`,
  `engine_comparison_figure` (N engines over one CT crop, differences, IDD and lateral profiles).
- **`scripts/pencil_beam/commission_dosecuda.py`** (stages `rlsp,simulate,fit,validate`),
  **`scripts/pencil_beam/compare_engines.py`** (MC vs pencil beam vs ADoTA on one CT grid), and
  **`scripts/pencil_beam/provision_dosecuda.sh`** (builds the kernels for adota's Python into
  `/home/mstryja/tools/dosecuda`). New output formats: the commissioned model directory,
  `water_validation.csv`, `engine_comparison.csv`, and the per-beamlet `_engines.npz`
  (see `scripts/docs/compare_engines.md`).
- **`src/pencil_beam/saved_beamlets.py`** (`survey_dirs`, `SourceDir`, `mirror_inputs`,
  `field_windows`, `compute_field_pba`, `write_missing_predictions`, `save_new_file`, `save_new_npy`,
  `check_or_write_provenance`, `load_triplet`, `score_beamlet`, `rank_beamlets`) and
  **`scripts/pencil_beam/score_saved_beamlets.py`**: the pencil beam and ADoTA on saved MC beamlet
  grids, scored with the saved MC and ADoTA and ranked by gamma. New per-beamlet output
  `{id}_ds_pba.npy` (pencil-beam dose in the `_ds.npy` crop layout), added to the source
  directory by exclusive creation: existing files are never modified. Also added per directory:
  `pba_provenance.json` (model fingerprint, kernel build, commit; a different model is refused) and,
  only where predictions were missing, `{id}_ds_pred.npy` + `adota_provenance.json`.
  `src.pencil_beam.beam_model.model_fingerprint` identifies a model by its tables. `--dry-run`.
- **Pencil-beam model `dose_unit`** (`gy_mm2_per_mu` default, `mcsquare_per_weight_1000` for `_v1`):
  `CommissioningConfig.dose_unit`, `commissioning.idd_unit_factor`, `PencilBeamModel.protons_per_mu`
  (an extra `energies.csv` column; per-proton energy interpolation), `PencilBeamEngine.dose_unit` /
  `mcsquare_spot_weight(E)` (the default spot weight: MCsquare's scale for every model unit).
  `engine_comparison_figure(..., dose_scale, dose_unit)` replaces its internal unit conversion.
  Model `hptc_rsnone_mcsquare_v2` (Gy mm^2 per MU) is the new default; `_v1` is unchanged.
  `score_saved_beamlets.py` writes `run_config.json` once and appends every invocation to
  `invocations.jsonl`; validation `results_subdir`. `PencilBeamEngine.prepare_field`
  / `dose_in_window` / `PreparedField`: one ray trace per field, dose per beamlet window.
- **`src.mc_generation.mcsquare_runner.MCSQUARE_NUCLEAR_DATA_MAX_MEV`** (250 MeV, the end of
  MCsquare's ICRU nuclear tables): `MCSquareRunner.run_beamlet` / `run_beamlet_field` now log a
  warning above it, where MCsquare's nuclear physics reads past the tables (undefined, and a
  segmentation fault from ~259 MeV). `src.pencil_beam.commissioning.check_energies_simulable`
  refuses such energies in the commissioning and the engine comparison.
- **`src.mc_generation.robustness.process_beamlet`**: the per-beamlet crop / QA / save step is
  public, so the engine comparison writes ADoTA's input exactly as the dataset does. The old
  private name `_process_beamlet` remains as an alias.

- **`src/datasets/beamlet_record.py`**: the pinned per-record recipe for v3 builds.
  Exports `load_raw_record` (load and parse), `flux_inputs` and `flux_batch` (flux
  projection), `downsample_grid` (average, linear, or trilinear), `preprocess_ct_dose`
  (normalise and downsample), `preprocess_flux`, `finish_record` (compose to a
  `PreprocessedRecord`), `skip_reason` (zero_dose, bad_shape, short_depth),
  `spots_reason` (n_spots), plus the constants `RECORD_SUFFIXES`, `DOWNSAMPLE_METHODS`,
  `FLUX_SPACING_MM`, `EXPECTED_LATERAL`, `MIN_DEPTH`, `REQUIRED_METADATA_KEYS`.
- **`src/datasets/beamlet_h5.py`**: the v3 schema and writer. Exports `SCHEMA_VERSION`,
  `V2_ATTRS`, `V3_ATTRS`, `DATASET_NAMES`, `DATASET_KWARGS`, `SKIP_REASONS`, plus
  `RecordProvenance` (source, flux compute path, BDL file and hash, downsample method,
  flux model); `derive_keys` (patient and spot key hash), `v2_attrs` (the six v2
  attributes), `v3_attrs` (the v3-only attributes), `write_record` (create the HDF5
  group), `is_complete_group` (has datasets and schema version), `write_file_attrs`,
  `index_row` (CSV flattening), `write_index_csv`, `write_skip_csv`, `sha256_of`,
  `plan_candidates` (apply exclusion filter and scope to ids-file).
- **`scripts/build_beamlet_h5.py`**: rebuild the training HDF5 from raw Monte Carlo
  records to v3 schema with full provenance. Takes `--raw-root`, `--source` (repeatable),
  `--out`, `--bdl`, `--exclusion-list` (required, no default), `--device`, `--flux-batch`,
  `--downsample`, `--limit`, `--ids-file`, `--resume`, `--workers`. Writes
  `<out>.partial`, renames on success. Side outputs: index CSV, skip CSV, build log.
  Process pool for load/screen, main process for GPU flux and HDF5 writes. Resume on
  interrupt with `--resume`.
- **`scripts/check_beamlet_h5.py`**: verify a rebuilt v3 against its v2 source. Takes
  `--old` (v2), `--new` (v3), `--exclusion-list`, `--sample` (200), `--seed` (0),
  `--ids-file` (scopes to partial builds), `--allow-new` (ids the old build lost to
  read errors and the new one recovered), `--out`. Checks id-set arithmetic, dataset
  storage and array equality, v2 attribute types and values, v3-only attributes present,
  spot_key multiplicity (informational), H5PYGenerator equivalence on sampled records.
  Writes JSON report with six checks (a-f) plus verdict and flux_equivalence. Exit code
  1 on fail.
- **`tests/utils/beamlet_records.py`**: test fixture for synthetic records. Exports
  `make_metadata` (JSON structure with pinned defaults) and `write_synthetic_record`
  (write npy arrays and JSON to a directory).

- **`src/acquisition/`**: `bragg_curve` (Bortfeld 1997, straggled with the HPTC
  beam model's energy spread vendored under `data/hptc_energy_spread.csv`),
  `surrogate` (per-ray WEPL times the Bragg curve times the flux; the
  loader-equivalent peak index and crop; the `peak_inside_crop` validity gate),
  `features` (the thirty metrics behind `compute_features(ct, flux, energy, dose)`
  and `FeatureConfig`, whose defaults are the reference run's settings),
  `scorer` (`DifficultyScorer`, the frozen weighted-percentile score),
  `candidates` (`BeamletCandidate`, `score_candidates(ct_image, candidates, bdl,
  scorers)`), and `reference` (the study's record path without the model).
- **`scripts/analysis/acquisition_input_only_{features,compare,refit}.py`**: the
  validation of the above against the reference set (see
  `scripts/docs/acquisition_input_only.md`).
- `data/excluded_indexes/`: the training exclusion list, previously read from
  another repository's checkout.

### Changed

- **`record_metadata` in `src/active_learning/retrospective/dataset.py`** reads the
  v3 attributes when present and prefers the `<stem>_index.csv` next to the file when
  it exists. On v3 records the returned frame gains `source_dataset`, `patient_key`,
  `spot_key`, `isocenter_x_mm`, `isocenter_y_mm`, `isocenter_z_mm`, and `energy_mev`
  comes from the attribute rather than being denormalised; without a provenance CSV,
  `patient` is `patient_key` and `anatomy` is `source_dataset`. Unchanged on v2 files.
- **The smoke configs are gone**: `scripts/config_al_retro_smoke.yaml`,
  `scripts/config_al_smoke.yaml` and `scripts/config_al_train_smoke.yaml` are
  removed. A smoke test is the main config plus the new repeatable
  `--set KEY=VALUE` option (`src.evaluation.cli.apply_set_overrides`), which
  overrides any key, dotted for nested blocks, with the value parsed as YAML,
  before the config is validated; precedence is per-field option > `--set` >
  YAML > defaults. `al_retro_loop.py` (`splits`, `cycle0`, `run`), `al_loop.py`,
  `al_build_validation_set.py` and `al_build_pool.py` take it. The cycle
  training config of `al_loop.py` is overridden through the existing
  `loop.train_overrides` block (`--set loop.train_overrides.num_epochs=1`). The
  retrospective smoke test is now
  `al_retro_loop.py <stage> --config scripts/config_al_retro_loop.yaml --set
  data_fraction=1.0 --set max_records=400 --set
  splits_dir=/scratch/mstryja/adota_runs/al_retro_smoke/splits --set
  runs_dir=/scratch/mstryja/adota_runs/al_retro_smoke --set n_cycles=2 --set
  epochs_per_cycle=2 --set eval_every_n_epochs=1 --set eval_subsample_size=8
  --set checkpoint_every_n_epochs=1 --set scorer.n_workers=8 --set
  training.compile=false --set training.allow_tf32=false`; the full lists for
  both loops are in `scripts/docs/al_retro_loop.md` and `scripts/docs/al_loop.md`.
- **`analyse_density_regions` and `compute_advanced_metrics` moved** from
  `scripts/training_set_analysis_advanced_metrics.py` to
  `src.acquisition.features`, verbatim; the script imports them. Import from
  the new location.
- `src.mc_generation.robustness`: `_FieldGeometry` / `_field_geometry` are now
  public as `FieldGeometry` / `field_geometry`; the underscore names remain as
  aliases.
- **`generate_beamlets` is the generator's beamlet entry point.**
  `src.mc_generation.robustness._generate_energy_block` now delegates to it.
  It takes an explicit list of beamlets and optional output stems instead of a
  lattice, so the active-learning oracle labels an arbitrary selection through
  exactly the MC path and QA gates the reference datasets used. Lattice sweeps
  are unaffected: with no `stems`, filenames stay `a{ix}_{iy}`.
- `RobustnessConfig.beamlet_block_size` caps the spots per beamlet-mode MCsquare
  call. `None` (the default) keeps the previous behaviour of sending a whole
  block at once, which holds `len(spots) x grid` of dense dose on scratch -- over
  100 GB for a 324-spot thoracic field.
- `TrainingConfig` gains `al_dir_sources`, `al_oversample_fraction`,
  `al_steps_per_epoch`, `al_preload_dir_records` and `max_val_batches`. With
  `al_dir_sources` set, `build_dataloaders` returns the union loaders; unset,
  every existing run is byte-identical.
- `CheckpointManager.load_weights_only` and `src.adota.utils.load_model` now
  accept either checkpoint shape: a training snapshot (weights under `"model"`)
  or the bare `state_dict` the deployed checkpoints under `models/` are stored
  as. Warm-starting the loop from `DoTA_v3_grid_search_v11` needs the second.
- `src.loaders.dir_based` no longer pins its own logger to `DEBUG`. A library
  module inherits the level the application configures; pinning it leaked a
  per-record line into every caller's log. Set the level in your entry point to
  get the old verbosity back.

### Added (sequence mixer, EXP-0014)

- **`DoTA3D_v3(sequence_mixer=...)`** and the `TrainingConfig` fields
  `sequence_mixer` (`transformer` | `mlstm` | `none`), `mlstm_proj_factor` and
  `mlstm_conv_kernel`, passed through `build_adota_model`. `to_dict()` (and so
  `hyperparams.json`) gains the three keys; a file without them builds the
  transformer, and existing checkpoints load unchanged. `num_transformers`
  counts the blocks of whichever mixer runs.
- **`src/adota/layers/mlstm.py`**: `MLSTMBlockDoTA`, `mlstm_parallel`,
  `look_ahead`, a pure-PyTorch mLSTM read in the beam direction with the
  transformer's `num_forward` look-ahead.
- **`src/adota/layers/mixers.py`**: `build_sequence_mixer`, `SEQUENCE_MIXERS`;
  both re-exported from `src.adota.layers` with `MLSTMBlockDoTA`.
- Guide: `docs/sequence_mixers.md`.

### Changed (sequence mixer, EXP-0014)

- In eval mode `DoTA3D_v3` returns the zero attention placeholder whenever the
  mixer computes no attention (`mlstm` or `none`), not only when there are no
  transformer blocks; the transformer's output is unchanged.

### Added (active learning)

- **`src/active_learning/`**: `pool` (CT roles and the leakage rule, with the
  selection recorded in `registry/al_pool_selection.csv`), `candidates`
  (version-0 candidate generation and content-addressed ids; scoring a pool of
  CTs one worker per CT), `sampling` (`random`, `score`, `score_topk`,
  `stratified_score`, with per-patient and per-energy quotas), `oracle`
  (Monte Carlo labelling of a selected batch, and the group-cost estimate),
  `dataset` (`DirBeamletDataset` and the oversampled union with the HDF5 set),
  `validation` (the difficulty-balanced recipe, and GPR / MAPE / RDE / **dR80**
  on the frozen set), `training` (the retraining step) and `loop` (the cycle,
  its manifest and its resume).
- **`scripts/al_build_pool.py`, `scripts/al_build_validation_set.py`,
  `scripts/al_loop.py`** with `config_al.yaml`, `config_al_train.yaml` and the
  `config_al_smoke.yaml` / `config_al_train_smoke.yaml` pair that runs the whole
  pipeline in minutes. Guide: `scripts/docs/al_loop.md`.
- `src.evaluation.sources.MultiDirSource`: a `DirSource` spanning several
  directories, which is what any set assembled across patients looks like.

### Fixed

- **Beamlet dose unit.** MCsquare writes eV/g per simulated proton, and
  `src.utils.unit_conversions.to_gy` (x 1.60218e-10, documented as MeV/g) therefore
  returned the dose of exactly 1e6 protons, not Gy.
  - New: `mcsquare_to_gy_per_mu(dose, energy, bdl)` gives Gy per MU, with MCsquare's
    own protons per MU (`mcsquare_protons_per_mu`: linear, and extrapolated beyond the
    BDL nodes as MCsquare does). Also `mcsquare_to_gy_per_proton` and `EV_PER_G_TO_GY`.
  - The old factor is kept as `legacy_to_gy_per_1e6_protons`, which **every existing
    caller (14 files) now names explicitly**, so the RMSE values reported as `rmse_gy` and
    every earlier figure reproduce unchanged. `to_gy` remains a deprecated alias that
    warns.
  - The pencil-beam figures now show Gy per MU. See `docs/dose_units.md`.
- **No MCsquare data above 250 MeV.**
  - `MCSquareRunner` now *refuses* beamlets above
    `MCSQUARE_NUCLEAR_DATA_MAX_MEV` (it warned), and so do `RobustnessConfig` (every
    MC generator) and the active-learning `CandidateConfig`, via
    `src.mc_generation.mcsquare_runner.check_energies_simulable` (moved there from
    `src.pencil_beam.commissioning`, which re-exports it).
  - New `src.datasets.energy_cut` (`drop_above_energy`, `record_energies_mev`).
    Training (`load_record_ids(..., max_energy_mev)`, `TrainingConfig.max_energy_mev`
    = 250), retrospective active-learning split draws (`max_energy_mev` = 250) and
    `run_model_h5py` (`max_energy_mev` = 250) drop records above 250 MeV by id: 853 of
    the v3 file's 70,146.
  - Splits already frozen are not touched; `max_energy_mev: null` reproduces earlier
    runs.

### Fixed

- `CheckpointManager.load` restored the RNG state from the loaded snapshot as
  is, so a resume with `device=cuda:N` failed with "RNG state must be a
  torch.ByteTensor": `map_location` had moved the generator states to the
  device. They are moved back to the CPU before `set_rng_state`.
- `src.metrics.gamma_pass_rate`: the second entry of the pass-rate pair
  returned by `gamma_index` and `gamma_index_torch` (`gpr[1]`) counted every
  voxel the kernel had not evaluated as passing. The kernel marks those voxels
  NaN; `nan_to_num` turned them into 0, and 0 satisfies `gamma <= 1`, so the
  number rose with the fraction of low-dose voxels in the volume rather than with
  agreement (on 100 random beamlets of the `energy_gantry_full` sweeps it was
  inflated by 3.5 pp at 2%/2mm/10% and 10.2 pp at 1%/3mm/0.1%, up to 22 pp on a
  single beamlet). `gpr[1]` is now passing over evaluated voxels, the pymedphys
  definition. `gpr[0]`, which every consumer in this repository reads and which
  the published robustness grids were scored with, is **unchanged**; it agrees
  with the corrected `gpr[1]` to within 1e-4 pp except on voxels with gamma
  exactly 0.

### Added (labelled beamlet pool and the frozen AL validation set)

- **`src/provenance/series_geometry.py`**: a CT series assembled from its headers
  (`read_directory` groups the files of a directory by the series UID each file
  carries, CT image objects only, localizers set aside) and checked
  (`check_geometry`: one orientation and in-plane grid, no in-plane shear, no
  duplicate positions, no step above `max_gap_ratio` times the median). New opt-in
  QC gate `QCGates.max_slice_gap_ratio`: with it, `TCIADataset` reads every header,
  selects among the series that stack, uses the measured slice count and z extent,
  and its records carry the files to stack (`CTRecord.files`, new field, empty by
  default). Without it the selection is unchanged.
  `src.datasets.tcia`: `ct_series_candidates`, `best_candidate`, `candidate_record`,
  `series_dirs`; `_auto_collection` is now public as `auto_collection`.
- `PoolEntry.max_slice_gap_ratio` (new field, default None, not written to the pool
  CSV): when set, `RecordResolver` loads exactly `series_uid`, re-checked, and
  refuses a changed slice count; when None the lookup is unchanged.
- **`src/active_learning/beamlet_pool/`**: `registry` (`screen_collection`,
  `screen_patient`, `grid_from_geometry`, `match_training`, `assign_splits`, `Claim`, `CollectionSpec`),
  `planning` (`PlanSettings`, `gate`, `plan_patient`, `assign_batches`, `estimate`),
  `store` (`pack_batch`, `read_record`, `recompute_flux`, `post_mc_reason`,
  `move_file`), `batches` (`run_batches`, `BatchSettings`, `progress`), `mc_check`
  (`compare_mixed_energy`). New output format: per-batch HDF5 shards (`ct` int16,
  `dose` float32, `sim_res` attribute; no flux) plus index CSVs and markers.
- **`scripts/al_build_beamlet_pool.py`** (`screen`, `plan`, `check-energy-mixing`,
  `generate`, `status`), `config_beamlet_pool.yaml`, the DelftBlue template and
  `scripts/slurm/beamlet_pool_delftblue.sbatch`; guide `scripts/docs/beamlet_pool.md`.
- **`al_build_beamlet_pool.py stats`** with `src/active_learning/beamlet_pool/stats.py`
  (`load_pool_index`, `anatomy_tables`, `patient_tables`, `gantry_frame`,
  `gantry_tables`, `uniformity`, `gini`, `concentration`) and
  `src/figures/beamlet_pool.py` (`anatomy_figure`, `patient_figure`,
  `gantry_frame_figure`): reporting statistics of a finished pool from its index
  CSVs. New output format: `pool_stats_<ts>/` under `stats.output_dir` with
  per-anatomy, per-collection, per-patient, gantry-sector, spot-position and
  uniformity CSVs, `summary.json`, `manifest.json` and three figures.
- **`src/figures/single_beam_ground_truth.py`** (`ground_truth_figure`): the
  single-beamlet publication layout without the prediction rows (ground-truth
  dose, CT with flux, IDD, beam's-eye strips), for inspecting Monte Carlo ground
  truth as it is generated.
- **`scripts/al_validation_set_stats.py`**, `src/active_learning/validation_stats.py`,
  `src/figures/validation_set.py`: composition, validity, metrics and HU histograms
  inside the patient of the frozen validation set.
- `src.active_learning.validation.select_stratified`: the score-free stratified draw.
- `src.mc_generation.config_writer.build_multi_energy_plan_text`;
  `MCSquareRunner.run_beamlet_field(energy=[...])` takes one energy per spot;
  `generate_beamlets(..., energies=...)`; `label_batch(..., per_beamlet_energy=True)`.
- `src.acquisition.candidates.candidate_crops`: any array cut along a candidate's ray.

### Changed (labelled beamlet pool and the frozen AL validation set)

- `body_mask(..., largest_component=False)`: the new option keeps the largest
  connected component (drops a couch separated by air); the default is unchanged.
- `process_beamlet` records `peak_in_body` in `sim_res` (new field; nothing removed).
- `process_beamlet` also records `body_fraction_at_peak` in `sim_res` (new field;
  nothing removed), from the new `src.mc_generation.geometry.body_fraction_at_peak`:
  the dose share inside the patient in the depth slice of the Bragg peak. The
  beamlet pool's post-Monte-Carlo check uses it (`StoreChecks.min_body_fraction_at_peak`,
  0.5) instead of `peak_in_body`, the hottest voxel, which Monte Carlo noise in air
  voxels wins at high energy (11% of the trial beamlets wrongly rejected, 69% at
  190-220 MeV). The pool index CSV gains a `body_fraction_at_peak` column.
- `al_build_validation_set.py`: `validation_set.balance` (`stratified`, the new
  default, or `score_deciles`), `strata`, `tables_dir`, sizing overrides; the frozen
  manifest keeps only the loop's columns and gains `score_decile`.
- `pin_worker_threads` also limits the BLAS and OpenMP pools (`threadpoolctl`).

### Added (beamlet hardness per engine, EXP-0014)

- **`src/active_learning/hardness/`**: `cells` (`cell_ranks`, `cell_spearman`,
  `bootstrap_interval`, `cluster_metrics`, `cluster_composites`: within-cell
  statistics and clusters of near-duplicate metrics), `fit` (`fit_score`,
  `out_of_fold`, `coefficients`, `permutation_importance`, `transfer_summary`,
  `scorer_json`: the difficulty score refit per engine, leave one scan out),
  `engines` (`EngineSpec`, `parse_engines`, `score_blocks`, `score_blocks_sharded`,
  `predict_h5_records`: dose engines as config entries, scored on saved beamlet
  directories), `tables`, `analysis` and `report`.
- **`src/figures/beamlet_hardness.py`**: `annotated_heatmap`, `cluster_importance_figure`.
- **`scripts/active_learning/beamlet_hardness.py`** + `config_beamlet_hardness.yaml`;
  guide `scripts/docs/beamlet_hardness.md`. New output directory
  `beamlet_hardness_<ts>/` (tables, results, figures, examples, report).
- Shared helpers, factored out of existing code with unchanged behaviour:
  `src.active_learning.retrospective.validation.record_metrics` (one record's gamma,
  MAPE, RDE, dR80; `evaluate_metrics` calls it),
  `src.active_learning.ensemble.agreement.scan_resamples` (the scan bootstrap draws;
  `scan_bootstrap` uses it, same draws for the same seed),
  `src.acquisition.candidates.model_grid_inputs` and `analytic_features` (the
  candidate feature path, now usable on saved beamlets),
  `src.acquisition.scorer.percentile_grids` and `percentile_transform`.

### Changed (beamlet hardness per engine, EXP-0014)

- `src.acquisition.reference.record_features` takes `max_energy_mev` (default 250,
  the previous fixed cut; `None` keeps every energy).

### Added (ensemble agreement, EXP-0014)

- **`src/active_learning/ensemble/`**: `members` (`Member`, `EvaluationSettings`,
  `resolve_member`, `infer_errors`, `training_config_from_yaml`, `held_out_table`:
  a trained model's per-record errors, reused from a CSV or inferred from its
  checkpoint, and its training ids) and `agreement` (`ERROR_METRICS`,
  `error_matrix`, `assign_cells`, `pair_levels`, `cell_correlations`, `pair_table`,
  `scan_bootstrap`, `agreement_matrix`: within scan x 20 MeV cell rank agreement
  per pair, the pair level read from the training ids, a bootstrap over scans).
- **`scripts/active_learning/ensemble_agreement.py`** with
  `config_ensemble_agreement.yaml` (stage 0b: the nine cycle-5 models of
  EXP-0012). New output format: `pairs_<metric>.csv`, `levels_<metric>.csv`,
  `cells_<metric>.csv`, `members.csv`, `held_out.csv`, `summary.json`. Guide:
  `scripts/docs/ensemble_agreement.md`.
- **`src/figures/ensemble_agreement.py`**: `agreement_matrix_figure`.
- **`src/active_learning/ensemble/partition.py`**: `scans_from_frozen_ids`,
  `scans_from_patients`, `scan_table`, `assign_folds`, `hpo_split`,
  `record_table`, `check_partition`, `fold_ids`, `fold_summary`: the scan-level
  F / V / R partition, anatomy-stratified cross-fitting folds and the HPO split
  of R.
- **`scripts/active_learning/cross_fit_partition.py`** with
  `config_cross_fit_partition.yaml`. New output format: `partition.csv`,
  `records.csv`, `folds/fold_<k>_{train,eval}_ids.csv`,
  `hpo/hpo_{train,val}_ids.csv`, `fold_summary.csv`. Guide:
  `scripts/docs/cross_fit_partition.md`.
- **`src/hpo/`**: `space` (`decode`, `encode`, `unit_distance`, `Trial`,
  `draw_trials`: scrambled-Sobol trials under a parameter cap), `halving`
  (`rung_budgets`, `promote`, `rank`, `schedule`, `total_epochs`), `trial`
  (`trial_config`, `count_parameters`, `run_segment`, `evaluate_finalist`,
  `best_so_far`), `selection` (`results_table`, `member_roles`, `finalists`).
- **`scripts/active_learning/ensemble_hpo.py`** with `config_ensemble_hpo.yaml`.
  New output format: `trials.json`, `trials/<trial>/segment_<epochs>.json`,
  `results.csv`, `selection.json`. Guide: `scripts/docs/ensemble_hpo.md`.
- `src.training.run_dir.save_resolved_config` (and the manifest's `config`)
  now writes a mapping config as YAML; it used to write a plain dict as its
  `repr`, which affected the `config.yaml` of `ensemble_agreement.py`,
  `cross_fit_partition.py` and `ensemble_hpo.py`.
- `src.evaluation.cli.on_root_filesystem`: whether an output path would land on
  the root disk, for scripts that refuse it.
- **`src/figures/hpo.py`**: `hpo_learning_curves_figure` (loss per epoch of every
  HPO trial, one column per mixer, rungs and selected checkpoints marked),
  `finalist_beamlet_figure` (one beamlet through every finalist: axial and
  coronal planes, depth doses, lateral profiles), and the helpers `search_tier`,
  `beamlet_planes`, `depth_dose`, `lateral_profile`, `shown_depth`.
- **`scripts/active_learning/hpo_figures.py`** with `config_hpo_figures.yaml`.
  New output format: `hpo_figures_<ts>/learning_curves{,_trials}.csv`,
  `finalists_beamlet_<pick>_<id>_<gamma>{,_idd,_profile}.csv` and
  `finalists_beamlets_<gamma>.csv` beside the figures. Guide:
  `scripts/docs/hpo_figures.md`. The finalists' error agreement runs through
  `ensemble_agreement.py` with the new `config_ensemble_agreement_hpo.yaml`.
- `src.figures.al_curves.draw_cycle_rules` takes an optional `text` callable
  for boundaries that are not AL cycles; the default labels are unchanged.

### Added (retrospective active learning)

- **`src/active_learning/retrospective/`**: the retrospective benchmark on the
  training HDF5 (EXP-0009). `dataset` (the exclusion list, the frozen validation
  set and the cycle-0 set through `train_val_split`, the growth schedule),
  `scoring` (the `PoolScorer` interface and `DifficultyPoolScorer`, which reads
  the CT, the flux and the energy of a record and never its dose), `sampling`
  (a strategy registry with `random`, `score_topk` and `stratified_score`, and
  the selection fingerprint), `validation` (the fixed evaluation subsample; the
  per-sample gamma on the torch backend, MAPE, RDE and dR80 with the plateau
  guard), `trainer` (one cycle on top of `src.training`), `loop` (the splits
  stage, the cycle-0 baseline, the strategy runs, their manifests and resume)
  and `compare` (reading runs back, the boundary table, epochs to quality).
- `RetroConfig.data_fraction` (with `data_fraction_seed`): the share of the
  post-exclusion set the experiment uses, drawn once before any split, so the
  benchmark scales from a 30 percent pilot to the full set by one config key.
- **`scripts/al_retro_loop.py`** (`splits`, `cycle0`, `run`) and
  **`scripts/al_compare.py`** with `config_al_retro_loop.yaml`,
  `config_al_retro_smoke.yaml` and `config_al_compare.yaml`. Guide:
  `scripts/docs/al_retro_loop.md`.
- **`src/figures/al_curves.py`**: `training_curves_figure`,
  `quality_curves_figure` and `selection_fingerprint_figure`, the multi-run
  learning-curve and selection figures, saved through
  `save_figure_as_publication_formats`.

### Changed (retrospective active learning)

- `src.active_learning.retrospective.sampling.energy_bin` is public (was
  `_energy_bin`), so the ensemble cells use the selection fingerprint's 20 MeV bins.
- **`src/active_learning/retrospective/sampling.py`**: `stratified_score`
  (`stratified_score_strategy`) is removed from the retrospective registry.
  EXP-0009 found that equal counts per score decile, uniform inside a decile, is
  uniform sampling over the score distribution, i.e. a second `random` run
  rather than the intended exploitation-plus-coverage strategy. `score_topk_mixed`
  (`score_topk_mixed_strategy`) replaces it: a `top_fraction` share of the batch
  is the top-scoring prefix of `score_topk`, the rest drawn uniformly from
  everything else in the pool, scored or not. `select(pool, n, strategy, rng,
  **params)` now forwards keyword parameters to the strategy.
- **`RetroConfig` moved** from `src/active_learning/retrospective/loop.py` to
  `src/active_learning/retrospective/config.py`, still importable as `from
  src.active_learning.retrospective.loop import RetroConfig`. New fields:
  `lr_schedule` (`plateau`, `constant` or `cosine_per_cycle`; default `plateau`
  keeps old runs byte-for-byte reproducible), `lr_min` (the floor of
  `cosine_per_cycle`) and `strategy_params` (keyword parameters forwarded to
  the strategy, for example `{top_fraction: 0.5}` for `score_topk_mixed`).
- **New module `src/active_learning/retrospective/lr_schedule.py`**: `fixed_lr`,
  `FIXED_LR_SCHEDULES` and `ALL_LR_SCHEDULES`. `ReduceLROnPlateau` (`plateau`)
  couples the learning rate to the validation loss, which couples it to the
  active-learning strategy (EXP-0009: a run whose loss stalls gets its LR cut
  and trains slower thereafter, so the scheduler amplifies whatever difference
  the data made). `constant` and `cosine_per_cycle` are pure functions of the
  epoch within the cycle, so they carry no scheduler state and a mid-cycle
  resume is exact.
- Output format: `metrics.jsonl` rows gain `lr_schedule` beside the existing
  `lr`; run `manifest.json` files gain `lr_schedule` and `lr_min`.
- **`src/active_learning/retrospective/compare.py`** reads three things off the
  log that EXP-0010 had to read by hand: `divergence_table` (per run and cycle,
  the largest epoch-to-epoch rise of the training loss, flagged above a ratio;
  EXP-0009 and EXP-0010 each had one run diverge ten-fold mid-cycle),
  `trajectory_table` (the median of the last k subsample evaluations of a
  cycle, a boundary estimate independent of the boundary epoch) and
  `aggregate_over_seeds` (mean with min-max range across the runs of one
  strategy). `RunData` gains `seed`; `unique_labels` suffixes repeated labels
  with the seed. `quality_curves_figure` in `src/figures/al_curves.py` draws a
  band when a frame carries `<column>_min` / `<column>_max`.
- Output format of `scripts/al_compare.py`: new `divergences.csv`,
  `summary_trajectory_last<k>_gamma_<criteria>.csv`, and, when a strategy has
  several runs, the `*_by_strategy` boundary and trajectory summaries and the
  `F2`/`F3` `_by_strategy` figures; `consistency.json` gains `strategies`,
  `seeds` and `diverged`. Config keys `divergence_ratio` (2.0) and
  `trajectory_last_k` (3). `scripts/run_al_retro.sh` gains `SEEDS` and queues
  (seed, strategy) jobs seed-major; its logs are named `<strategy>_seed<seed>.log`.
- **Warmup for the fixed LR schedules (EXP-0012)**: new `RetroConfig` key
  `warmup_epochs` (default 0, no warmup, so EXP-0010 and EXP-0011 configs
  reproduce unchanged). With `warmup_epochs = W > 0` the learning rate rises
  linearly from `lr_min` at epoch 0 of every cycle to `training.learning_rate`
  at epoch W; `cosine_per_cycle` then decays to `lr_min` at the last epoch and
  `constant` stays flat. It must be smaller than `epochs_per_cycle` and is
  rejected under `plateau`. `fixed_lr` gains a `warmup_epochs` keyword,
  `build_train_state` and `TrainState` a `warmup_epochs` field, and
  `lr_schedule.py` exports `validate_warmup`. EXP-0011's warm restart (`lr_min`
  straight back to `lr0`) was itself a 40 to 67-fold jump of the training loss
  at cycle 2; the warmup removes the jump while staying a pure function of the
  epoch. `scripts/config_al_retro_loop.yaml` is now EXP-0012 (EXP-0011 plus
  `warmup_epochs: 5`, on v3 with a patient-held-out V; see below).
- Output format: run `manifest.json` files gain `warmup_epochs` beside
  `lr_schedule` and `lr_min`.
- **`divergence_table` semantics changed**: the epoch-to-epoch rise is now taken
  over the whole run, so the step from the last epoch of cycle c-1 (for cycle 1,
  the inherited cycle-0 rows) into epoch 0 of cycle c counts for cycle c, and a
  new column `at_restart` says whether the largest rise was that step. Grouping
  by cycle alone had missed the EXP-0011 warm-restart shock. Rerunning
  `al_compare.py` on EXP-0011 now flags cycle 2 of every run.
- **New `restart_table`** in `compare.py`: per run and cycle >= 1,
  `restart_ratio` (training loss at epoch 0 over the last epoch of the previous
  cycle), `restart_peak_ratio` and `restart_peak_epoch` (the peak over the first
  `restart_peak_epochs` epochs, since a warmup may delay the shock rather than
  remove it), and the same three with a `val_` prefix for the validation loss.
  Output format of `scripts/al_compare.py`: new `restart_ratios.csv`, plus
  `restart_ratios_by_strategy.csv` when a strategy has several seeds; new config
  key `restart_peak_epochs` (10). On the existing runs the cycle-2 mean
  `restart_ratio` is 40 / 67 / 50 (EXP-0011 random / score_topk /
  score_topk_mixed) and 0.92 to 1.01 (EXP-0010).
- **`prepare_splits` in `src/active_learning/retrospective/loop.py`** gains
  `overwrite: bool = False` and raises `FileExistsError` when `splits_dir`
  already holds a `splits.json`; the `splits` stage of
  `scripts/al_retro_loop.py` gains `--overwrite`. Frozen splits (the d30 splits
  of EXP-0009 to EXP-0011 and the patient-held-out splits of EXP-0012) can no
  longer be redrawn by a stray `splits` run or a launcher started without
  `SKIP_SPLITS=1`.
- **Patient-held-out validation split.** New module
  `src/active_learning/retrospective/patient_split.py` (`select_held_out_groups`,
  `build_patient_splits`, `assert_groups_disjoint`) and new `RetroConfig` keys
  `val_split` (`record`, the default and unchanged, or `patient`),
  `val_group_column` (`patient_key`), `val_stratify_column` (`source_dataset`)
  and `val_groups_per_stratum`. Under `patient`, V is every record of a fixed
  number of held-out groups per stratum, drawn with `split_seed`; `load_run_inputs`
  re-checks that no group is in both V and T. Output format: `splits.json`
  gains `val_split` and, under `patient`, `held_out_groups`,
  `n_groups_validation` and `n_groups_training`.
- **`scripts/run_al_retro.sh`** gains `CYCLE0_ARGS`, extra arguments for the
  cycle-0 stage only (EXP-0012 trains cycle 0 at a constant 5e-4 while the
  strategy runs use the warmed-up cosine).
- **`scripts/config_al_retro_loop.yaml`** is EXP-0012 on the v3 HDF5 with 12
  held-out CT scans (9 thorax, 3 pelvis) at d30, splits and runs under
  `/scratch/mstryja/adota_runs/al_retro_v3/d30_patient/`.
- **`scripts/analysis/acquisition_input_only_refit.py`** gains
  `--exclude-patients` (provenance-map `patient_key` values whose records are
  dropped from development and frozen test before fitting) and `--output-dir`
  (defaults to `--features-dir`, the old behaviour); `analytic_scorer.json`
  gains `excluded_patients`.
- **New vendored scorer
  `src/acquisition/data/analytic_scorer_exp0012_train_patients.json`**: the
  EXP-0006 protocol refitted without EXP-0012's 12 held-out scans (the deployed
  scorer was fitted on 11 of them). EXP-0012 loads it with `arm:
  analytic/both_inside_crop`, `variant: full (ridge)`; the deployed
  `analytic_scorer.json` is unchanged.

## [1.5.0] - 2026-09-03

A GPU gamma index. `pymedphys.gamma` dominated gamma pass rate evaluation --
it is why `src/training/gpr_pool.py` exists at all, computing GPR on a frozen
*subset* of the validation set. `src/metrics/gamma_torch/` replaces the kernel
with a torch implementation that keeps both dose grids on the device. **The
reported metric is unchanged**: the backend is opt-in and defaults to
pymedphys, and the `gamma_values -> gamma_pass_rate` arithmetic is shared
verbatim between the two paths, quirky denominator included.

### Changed

- **Python floor raised to 3.10** (`requires-python`, `.python-version`, ruff
  `target-version`), which moves `pymedphys` from 0.40 to 0.41 and its
  interpolation from the econforge `interpolation` package to an in-house numba
  kernel. `numba` is now an explicit dependency: pymedphys ships it only as an
  optional extra and `pymedphys.gamma` raises without it.
- **`torch` pinned `>=2.8.0,<2.9`.** The 3.10 resolution would otherwise take
  torch 2.11, whose CUDA build does not load on the 535.x driver these machines
  run.
- The pymedphys 0.40 -> 0.41 interpolator change **moves published gamma pass
  rates**, by up to 0.056 pp in absolute value across the eight-plan benchmark
  corpus, in both directions (mean 0.0075 pp over the 40 plan x criterion
  pairs). This affects previously reported numbers regardless of the GPU work.
  It also makes the CPU path about 4.9x faster on its own. See
  [`docs/gamma_gpu/`](docs/gamma_gpu/) for the full 40-row comparison.
- `gamma_index`, `gamma_index_torch` and `plan_gamma` take `backend`
  (`"pymedphys"` by default, or `"torch"`) and `backend_options`. Existing
  callers are unaffected. Under the torch backend `gamma_index_torch`
  de-normalises and thresholds on the tensors' own device instead of copying
  two full volumes to the host first.

### Added

- **`src/metrics/gamma_torch/`** -- the gamma shell method in torch, for 1D, 2D
  and 3D, supporting `local_gamma`, `max_gamma`, `skip_once_passed`,
  `lower_percent_dose_cutoff`, `global_normalisation`, `interp_fraction` and
  `random_subset`. Scalar thresholds only; the sequence form that
  `pymedphys.gamma` answers with a dict raises `NotImplementedError`.
  Apache-2.0 rather than the repository's MIT, and free of every `src.` import,
  because it is written for contribution back to PyMedPhys.
- **`scripts/gamma_benchmark.py`** plus `src/metrics/gamma_benchmark.py`,
  `gamma_rungs.py` and `gamma_report.py` -- the deviation ladder and the
  performance benchmark over the OpenTPS plan corpus at `$ADOTA_GAMMA_CORPUS`.
  Guide: [`scripts/docs/gamma_benchmark.md`](scripts/docs/gamma_benchmark.md).
- [`docs/gamma_gpu/`](docs/gamma_gpu/) -- the recorded results: the 40-row
  deviation ladder, the voxel-level parity table and the performance table,
  plus a `README.md` reading them.
- `tests/test_gamma_torch.py` (synthetic parity against `pymedphys.gamma`) and
  `tests/test_gamma_torch_corpus.py` (the same at plan scale; `integration`,
  `slow`, `gpu`, and skips when the corpus is absent).

### Measured

Across all 40 (plan x criterion) pairs of the benchmark corpus, on one A40:

| comparison | tolerance | max abs delta | verdict |
|---|---|---|---|
| rung 2 (torch-CPU float64) vs rung 1 (pymedphys) | 0.01 pp | 0.000000 pp | PASS |
| rung 3 (GPU float64) vs rung 2 | 0.001 pp | 0.000000 pp | PASS |
| rung 4 (GPU float32) vs rung 2 | 0.1 pp | 0.047677 pp | PASS |
| rung 1 vs rung 0 (recorded) | reported | 0.056401 pp | not gated |

The float64 backend reproduces the pymedphys pass rate exactly on every pair,
on CPU and GPU alike, with zero gamma = 1 boundary crossings over the 9.3 M
evaluated voxels whose maps were compared.

Wall time for the whole corpus, same machine, warm-up excluded: pymedphys
3016.0 s, torch-CPU 1767.9 s, **one A40 159.0 s in float64 (19.0x) and 111.3 s
in float32**. Peak device memory 2.1 to 2.8 GiB. The 4.13 h in the recorded
JSONs is provenance from another machine, not a controlled measurement, and no
speedup is quoted against it.

### Known gaps

- `gamma_torch` requires uniformly spaced axes on both grids, which it checks
  on entry.
- Sequence thresholds are not implemented.
- One deliberate numerical difference from pymedphys: it stores the per-shell
  minimum relative dose difference in an array shaped like the reference dose,
  so a float32 dose quantises that minimum. `gamma_torch` keeps it at the
  working dtype. On float64 input the two agree to 1e-14; on the float32 doses
  the plan pipeline uses, this accounts for a ~1e-7 difference in gamma, far
  below the 0.01 pp pass-rate gate. Reproducing it would defeat the float64
  mode.

## [1.4.0] - 2026-08-22

Repository alignment with the `an_instructions/` baselines. **No behaviour
changes**: this release moves code, adds tooling and adds tests. Every dose
number, metric and output format is unchanged. Planned and tracked in
[`docs/baseline_alignment_refactor_plan.md`](docs/baseline_alignment_refactor_plan.md).

### Changed

- **`src/training/run.py` is gone**, split into four role-named modules. The old
  name described runtime infrastructure, not an entry point (that is
  `scripts/train_adota.py`). Update imports:
  `CheckpointManager` -> `src.training.checkpoints`;
  `GracefulShutdown`, `dump_nan_context`, `compute_grad_norm`,
  `compute_param_norm` -> `src.training.diagnostics`;
  `setup_training_logging`, `log_phase`, `log_banner`, `log_section`,
  `format_duration`, `silence_pymedphys` -> `src.training.logging_utils`;
  `setup_training_run_directory`, `write_manifest`, `save_resolved_config`,
  `MetricsLog` -> `src.training.run_dir`.
- `src.figures.single_beam` kept `publication_figure`; its shared helpers moved
  to `src.figures.axes_utils` (`aligned_colorbar`, `identify_axes`,
  `save_figure_as_publication_formats`), with `compare_two_inputs` in
  `src.figures.input_comparison` and `beamlet_input_figure` in
  `src.figures.beamlet_input`.
- `plot_bp_estimation_diagnostic` moved to `src.figures.bp_diagnostic`.
- `save_attention_snapshot` moved to `src.training.attention`; the energy-binning
  and worst-K helpers to `src.training.binning`.
- `src/adota/layers.py` and `src/beamlets/extraction.py` became packages. Their
  import paths are unchanged -- every name is re-exported.
- Version in `pyproject.toml` corrected from a stale `1.0.0` to match this file.

### Added

- **`scripts/run-tests.py`** -- the repository test runner:
  `unit` / `integration` / `e2e` / `all`, with per-suite reporting and a
  non-zero exit on failure. Extra arguments pass through to pytest.
- **Registered pytest markers** (`integration`, `e2e`, `gpu`, `slow`). The
  golden characterization suite is `integration`; the performance suite `slow`.
- **`tests/utils/`** -- importable shared test helpers: `golden.py` (moved from
  `tests/golden/_goldenlib.py`), `bdl.py` (one synthetic beam-data-library
  builder replacing a fixture copied across eight modules), `deps.py`
  (optional-dependency probes).
- **Three data-free guard suites**: `test_import_smoke.py` (every module under
  `src/` imports), `test_public_api.py` (the split modules still expose every
  name they used to), `test_cli_smoke.py` (`--help` exits 0 on all 29 Typer
  scripts).
- **Committed ruff configuration** (`E`, `F`, `I`; py39; line length 120) and a
  hatchling build backend, so the project installs editable and `src.*` resolves
  from any directory.
- **`.env.example`** documenting the five environment variables the code reads.
- Module docstrings for the 21 modules and 11 packages that had none.

### Fixed

- Removed all 40 `sys.path` bootstraps, **including ten that hardcoded
  `/home/mstryja/projects/adota`**, which made those scripts unrunnable from any
  other checkout.
- `ruff check .`: 508 errors to 0. Beyond formatting, this fixed 13 unused
  variables and two ambiguous `l` identifiers.
- The 7 pre-existing test failures now skip with actionable reasons instead of
  failing: four need the external `datagenerator` package (set
  `ADOTA_DATAGENERATOR_ROOT`), three need pymedphys's optional econforge
  `interpolation` dependency.
- Deleted `src/processing/plan_pencil.py`, an empty placeholder nothing imported.

### Notes

- Every file under `src/` is now within the mandatory 500-line limit. Sixteen
  files under `scripts/` are not; the per-file proposal for those is Appendix A
  of [`docs/scripts_refactor_plan.md`](docs/scripts_refactor_plan.md) and is not
  yet executed.
- Unit suite: 571 passed, 29 skipped, 0 failed (was 346 passed, 7 failed).

## [1.3.0] - 2026-08-07

Two additions: a single unified physical model behind every heterogeneity metric,
and a complete input-only difficulty-score study for active-learning beamlet
selection (report plus reproducible analysis code). The per-beamlet dose model is
**unchanged**.

### New
- **`src/processing/mcsquare_calibration.py`** - self-contained HU to relative
  stopping power (RSP) using the MCsquare `default` scanner tables (the ones the
  DoTA data generation used): `RSP = rho(HU) * SP_material(HU,E) / SP_water(E)`.
  Validated against OpenTPS to six decimals (water SP at 100 MeV = 7.256284), no
  runtime OpenTPS dependency. Scanner and Geant4 material stopping-power tables
  live in `src/processing/data/mcsquare_default/`.
- **`src/processing/range_energy.py`** - Grevillot energy-to-R80 range fits, so the
  Bragg-peak depth is derivable from the beam energy alone (input-only).
- **[`research/acquisition_function_final_summary.md`](research/acquisition_function_final_summary.md)**
  (with rendered [PDF](research/acquisition_function_final_summary.pdf)) - the
  difficulty-score study. An input-only score (weighted sum of percentile-normalized
  physics metrics) predicts the relative dose error on unseen patients to Pearson
  0.85 / Spearman 0.86, with an interpretable 14-metric version at 0.79 / 0.82;
  frozen-test validated on 7 held-out patients. The gamma pass rate is predictable
  only to 0.71. Design and math framework in
  [`research/acquisition_function_design.md`](research/acquisition_function_design.md).
- **`scripts/analysis/`** - reproducible analysis behind the report:
  `acquisition_regression_study.py` and `acquisition_dev_analysis.py` (achievability),
  `acquisition_target_comparison.py` and `extract_mape.py` (target/transform),
  `acquisition_single_metric_corr.py` (single-metric floor), `acquisition_frozen_test.py`
  and `acquisition_rde_finalize.py` (final scorer plus frozen test),
  `acquisition_ranking_benchmark.py` (tail-lift), `build_beamlet_provenance.py`
  (per-beamlet anatomy/patient map), and the `plot_*` figure generators. Figures under
  `research/figures/acquisition/`.

### Changed
- **Unified physical model** - `src/processing/rsp.py`,
  `src/processing/tissue_decomposition.py`, `scripts/bragg_peak_estimation.py` and
  `src/processing/pflugfelder_hi.py` now delegate their density and RSP values to
  `mcsquare_calibration`, so WEPL, ISI, range and Bragg-peak estimation share one
  physically consistent model (verified bit-identical across the entry points).

### Fixed
- **WEPL used a density ratio instead of stopping power** - the previous `hu_to_rsp`
  defaulted to `rho/rho_water`, overestimating bone RSP by about 25 percent at
  HU 1500. `compute_wepl_map` and the Pflugfelder index now use the MCsquare
  stopping-power calibration.

### Added (metric, not wired into the pipeline)
- **`compute_parallel_beam_wepl_diff`** in `pflugfelder_hi.py` - a parallel-to-beam
  WEPL split ("half bone, half air"). Kept and smoke-tested, but found redundant
  with `wepl_std` (Spearman 0.92) and deliberately not wired into extraction.

### Tests
- `tests/test_pflugfelder_hi.py` updated for the stopping-power RSP (HU 0 now gives
  soft-tissue RSP about 1.017, not pure water; added water-SP and bone-correction
  checks). Golden-test baseline refreshed.

### Dependencies
- Added `scikit-learn>=1.6.1` (used by the acquisition analysis scripts).

### Docs
- `guides/` - the supervisor's publication guidelines that the report follows.

## [1.2.0] - 2026-06-16

Plan-level dose pipeline: a new `src/beamlets/` package and
`scripts/run_plan_opentps.py` take an OpenTPS plan directory all the way to an
accumulated ADoTA plan dose, validated against the MCsquare reference with
comparison figures, DVHs, and a gamma analysis. The per-beamlet model code is
**unchanged** — this is a wrapper around it — and every new speed/quality switch
is opt-in with defaults that preserve the reference behavior.

### New
- **`scripts/run_plan_opentps.py`** — end-to-end, config-driven plan pipeline with
  comma-separated stages `extract,infer,accumulate,gamma`. Writes `Dose_ADoTA.mhd`
  (on the original CT/dose grid), `dose_comparison.*`, `dvh_comparison.*` +
  `dvh_metrics.json`, `gamma_comparison.*` + `gamma_metrics.json`, and
  `pipeline_timing.json`, all next to the plan.
- **`src/beamlets/` package** — `extraction`, `rotation`, `isocenter`, `cropping`,
  `flux`, `inference`, `accumulation`, `dose_scaling`, `structures`, `dvh`,
  `plan_spots`, `bdl`, `geometry`; plus `src/loaders/plan_directory.py` for the
  OpenTPS plan loader/parser.
- **Geometry-correct extraction/accumulation** — the CT is rotated around the
  physical isocenter into a **grid-expanded** frame so the off-isocenter rotation
  clips no patient tissue, with the plan→CT isocenter x-flip handled in one place
  (`src/beamlets/isocenter.py`); accumulation de-rotates each field back onto the
  original grid, so the output matches `Dose.mhd` size exactly (required for DVH).
- **Plan gamma stage** — `src/metrics/plan_gamma.py` (gamma pass rate over several
  `[dose%, distance_mm, cutoff%]` criteria, reusing the per-beamlet `gamma_index`)
  and `src/figures/gamma_comparison.py` (3 views × N criteria gamma maps at the
  isocenter).
- **Plan dose metrics** — `src/metrics/plan_metrics.py`: MAPE and RMSE over a
  high-dose mask (voxels > 10% of the dose's 99th percentile) plus whole-grid
  relative dose error.

### Performance (opt-in; defaults unchanged)
- **GPU flux projection** — `flux_projection_gpu`, a Torch twin of the NumPy
  `flux_projection` (float64, numerically identical — proven bit-identical at the
  stored float32 precision by `tests/beamlets/test_flux_gpu.py`). Enabled via
  `flux_on_gpu`.
- **Parallel extraction** — `run_extraction_pooled`, a thread-pooled twin of
  `run_extraction` that overlaps the per-spot crop / flux / disk-write while
  sharing the rotated CT and CUDA context zero-copy. Output is **byte-identical**
  to the serial reference; selected via `extraction_parallel` / `extraction_workers`.
- **Inference down-sample on the GPU** — `get_single_record_no_gt` takes a
  `device` so the CT/flux resize to the `160x30x30` ADoTA grid runs on the GPU
  (the up-sample already did); default `device=None` keeps every other caller on CPU.
- **Honest timing report** — the inference breakdown splits the old combined
  "record load (trilinear)" into file-read / down-sample / up-sample / write; the
  extraction breakdown reports the **real wall-clock time** each step was active
  (union of concurrent intervals) instead of a thread-sum, so pooled runs are no
  longer misread.

### Quality (opt-in)
- **Dose calibration** — `AccumulationConfig.calibration_factor` multiplies the
  accumulated dose before writing (`dose_calibration_enabled` /
  `dose_calibration_factor`, default off / `1.0`), to correct the model's measured
  ~2.8% systematic per-beamlet under-prediction.

### Tests
- New beamlet/plan tests: flux CPU-vs-GPU equivalence, serial-vs-pooled extraction
  byte-identity (`_union_seconds` included), plan gamma, plan metrics, gamma figure,
  and accumulation calibration; plus the inference timing-split report tests.

### Docs
- Added a `run_plan_opentps.py` section to `scripts/README.md` (stages, config
  keys, outputs, performance notes) and linked the plan pipeline from the main
  `README.md` (overview, repo structure, a dedicated section).

## [1.1.0] - 2026-06-11

Scripts refactor (part 1): the duplicated inference-evaluation pipeline is moved
into a shared `src/evaluation/` package, the scripts become thin CLIs over it,
device handling is unified, and two latent metric bugs are corrected. Behavior
is pinned by new characterization (golden) tests on a fixed slice of the real
dataset; the two intentional changes below are the only differences in output.
This is correctness-only work — performance optimizations (batching, on-GPU
metrics, persistent H5 handle) are deferred to part 2.

### New
- **`src/evaluation/` package** shared by the inference scripts:
  - `cli.py` — `resolve_device` (prefers GPU, falls back to CPU on absent CUDA
    or an out-of-range index) and `merge_config` (generic CLI > YAML > default
    merge);
  - `sources.py` — `DirSource` / `H5Source`, a uniform per-sample iterator over
    the directory and HDF5 layouts;
  - `engine.py` — `evaluate(...)`, the shared per-sample loop (device move,
    `no_grad` inference, timing, skip protocol) with a per-script callback;
  - `outputs.py` — a shared results-CSV writer driven by explicit per-script
    column specs, so column order and float precision are preserved exactly.
- Characterization (golden) tests for `run_model.py`, `run_model_h5py.py`,
  `training_set_analysis.py`, and `training_set_analysis_advanced_metrics.py`
  (reference CSVs stored under `/scratch`, not the repo), plus unit tests for the
  new package.

### Changed (intentional behavior changes)
- **MAPE corrected** in `run_model_h5py.py` and `training_set_analysis.py` to the
  canonical `run_model.py` form (mask on the ground truth; arguments in
  `(prediction, reference)` order). This changes only the `mape_pct` column of
  those two scripts; all other columns are unchanged.
- **Removed the leftover `i == 169` debug skip** in `run_model.py`, which had
  silently dropped one sample.

### Internal (no output change)
- `run_model.py`, `run_model_h5py.py`, and `training_set_analysis.py` now run on
  the shared engine and shared CSV writer; their per-sample CSV output is
  byte-stable against the goldens (timing columns aside).
- Unified device handling via `resolve_device` across `run_model.py`,
  `run_model_h5py.py`, `training_set_analysis.py`,
  `training_set_analysis_advanced_metrics.py`, `beamlet_timing_comparison.py`,
  and `train_adota.py`.
- Renamed `scripts/rotatation_performance_analysis.py` →
  `scripts/rotation_performance_analysis.py` (typo fix); README and docs updated.

### Docs
- Added a `train_adota.py` section to `scripts/README.md` (usage, options,
  examples including a 1%-of-data / 3-epoch run, YAML, output layout).

## [1.0.0] - 2026-06-10

Model refactor of `DoTA3D_v3` and the layers, focused on new ablation options,
correctness fixes, performance, and cleanup. **All changes are backward
compatible**: every new option defaults to the original behavior, and existing
checkpoints and configs load unchanged. Verified by the full test suite (106
tests), including loading a real released checkpoint and a short end-to-end
training run on real data.

### New options (opt-in; defaults unchanged)
- **Residual ablations** — `transformer_residual` and `conv_residual` flags to
  turn off the transformer residual connections and the encoder–decoder skip
  connections independently.
- **Feed-forward width** — `dim_feedforward` is now a real, configurable
  hyperparameter for the transformer layers.
- **Convolution regularization** — `weight_standardization` (on/off),
  `norm_layer` (`batch` / `group` / `none`), and `weight_init`
  (`default` / `kaiming` / `xavier`).

All of the above are settable from the training config and saved with the model.

### Fixes
- Running with `zero_padding=False` no longer crashes during the forward pass.
- The attention output size is now derived from the input depth instead of a
  hardcoded value, so it is correct for any input size.
- Fixed a latent bug in `inference_worker.py` that passed the model's
  `(dose, attention)` output straight into prediction saving.

### Performance
- The causal attention mask and positional indices are now computed once and
  reused instead of rebuilt on every forward pass. Faster transformer step,
  with identical numerical results and no change to saved checkpoints.

### Cleanup
- The model now always returns a consistent `(dose, attention)` pair (previously
  the return shape differed between training and inference).
- Removed dead code, replaced a wildcard import with explicit imports, and
  corrected a few misleading type hints / comments.

### Tooling
- Moved `pytest` and `ruff` to a development dependency group so they are no
  longer installed for plain runtime use.
