# Scripts

Utility scripts for **training**, **running**, and **evaluating** ADoTA / `DoTA3D_v3`
models. Each script is **config-driven** (a YAML config; CLI flags override) and
shares the same precedence: **CLI arguments > YAML config > built-in defaults**. Run
everything through the synced environment with `uv run python scripts/<script>.py`.

Every script has a **dedicated guide in [`docs/`](docs/)** — start there for usage,
options, config reference, outputs, and requirements.

> **Reproducibility / portability.** The paths shown in the docs are example
> locations from the development environment — replace them with your own. Nothing is
> hard-coded to a specific machine: point each script at your data via the config or
> CLI, and keep large outputs in a directory of your choice (off your home if
> space-constrained). Begin with `uv sync` to create `.venv` from the pinned lockfile.

---

## Pipelines

| Script | Config | What it does | Guide |
|---|---|---|---|
| [`run_plan_opentps.py`](run_plan_opentps.py) | `config_run_plan_opentps.yaml` | **End-to-end plan-level dose pipeline**: plan directory → per-spot inputs → inference → accumulated plan dose → validation (DVH, gamma) vs Monte-Carlo. Staged or fused (`stream`), optional 2 mm field grid (`grid_factor`). | [docs/run_plan_opentps.md](docs/run_plan_opentps.md) |
| [`pencil_beam/commission_dosecuda.py`](pencil_beam/commission_dosecuda.py), [`pencil_beam/compare_engines.py`](pencil_beam/compare_engines.py) | `pencil_beam/config_commission_dosecuda.yaml`, `pencil_beam/config_compare_engines.yaml` | **Pencil-beam baseline**: commission the DoseCUDA pencil beam against MCsquare water beamlets (HU->RLSP, IDD, widths, in-air spread; validated at held-out SSDs and energies), then compare MC, pencil beam and ADoTA on the same CT grid (gamma, range, dose differences, timing). Kernels built by `pencil_beam/provision_dosecuda.sh`. Pencil beam: [DoseCUDA](https://github.com/jhu-som-radiation-oncology/DoseCUDA), Bhattacharya et al., J Appl Clin Med Phys 2025 ([doi:10.1002/acm2.70093](https://doi.org/10.1002/acm2.70093)). | [docs/commission_dosecuda.md](docs/commission_dosecuda.md), [docs/compare_engines.md](docs/compare_engines.md) |
| [`pencil_beam/score_saved_beamlets.py`](pencil_beam/score_saved_beamlets.py) | `pencil_beam/config_score_energy_gantry_full.yaml` | **Pencil beam and ADoTA on saved MC grids** (no new MC, no re-inference): rebuild each field's CT (checked bit for bit against the saved crops), add `{id}_ds_pba.npy` to the source (never replacing a file), score it and the saved ADoTA against the saved MC, render the best and worst beamlets per engine. Pencil beam: [DoseCUDA](https://github.com/jhu-som-radiation-oncology/DoseCUDA), Bhattacharya et al., J Appl Clin Med Phys 2025 ([doi:10.1002/acm2.70093](https://doi.org/10.1002/acm2.70093)). | [docs/score_saved_beamlets.md](docs/score_saved_beamlets.md) |
| [`train_adota.py`](train_adota.py) | `config_train_adota.yaml` | Train the per-beamlet `DoTA3D_v3` model on an HDF5 dataset (AdamW + `ReduceLROnPlateau`, deterministic resume, full reproducibility manifest). | [docs/train_adota.md](docs/train_adota.md) |
| [`model_hpo_training.py`](model_hpo_training.py) | `config_model_hpo_training.yaml` | **HPO and training of one ADoTA model** on patient-level record sets: Optuna TPE search with median pruning (one worker per GPU, parameter cap), top-k confirmation at full length with a fixed winner rule, final training, and one test evaluation. Every run: warmup plus cosine decay to zero, last checkpoint. Resumable. | [docs/model_hpo_training.md](docs/model_hpo_training.md) |
| [`run_model.py`](run_model.py) | `config_run_model.yaml` | Single-beamlet inference + gamma evaluation on a directory of numpy samples. | [docs/run_model.md](docs/run_model.md) |
| [`al_build_beamlet_pool.py`](al_build_beamlet_pool.py) | `config_beamlet_pool.yaml`, `config_beamlet_pool_delftblue.yaml`, `slurm/beamlet_pool_delftblue.sbatch` | **Labelled beamlet pool**: screen every CT of four collections against the training scans and split the new patients 70/15/15; plan beamlets with energies uniform in 70-250 MeV behind an analytic overshoot gate; batched Monte Carlo in mixed-energy beamlet mode, packed into compressed HDF5 shards (flux recomputed on load), moved to the storage drive. Resumable and shardable (two processes, or a DelftBlue array). | [docs/beamlet_pool.md](docs/beamlet_pool.md) |
| [`al_build_pool.py`](al_build_pool.py), [`al_build_validation_set.py`](al_build_validation_set.py), [`al_validation_set_stats.py`](al_validation_set_stats.py), [`al_loop.py`](al_loop.py) | `config_al.yaml`, `config_al_train.yaml` | **Active-learning loop**: split held-out CTs into pool and validation roles → generate the frozen validation set (score-free, stratified by anatomy, energy, CT and field) and describe it (composition, HU inside the patient) → run one arm per sampling strategy (score, label with Monte Carlo, retrain, validate) against a Monte Carlo budget. Smoke test: the same config plus `--set KEY=VALUE` overrides, listed in the guide. | [docs/al_loop.md](docs/al_loop.md) |
| [`al_retro_loop.py`](al_retro_loop.py), [`al_compare.py`](al_compare.py) | `config_al_retro_loop.yaml`, `config_al_compare.yaml` | **Retrospective active-learning benchmark** on the training HDF5: apply the exclusion list and freeze the splits → train the shared cycle-0 baseline → run one sampling strategy per process (score the pool input-only, select, grow, train, validate) → compare the runs. Smoke test: the same config plus `--set KEY=VALUE` overrides, listed in the guide. | [docs/al_retro_loop.md](docs/al_retro_loop.md) |
| [`al_compare_experiments.py`](al_compare_experiments.py) | `config_al_compare_experiments.yaml` | **Two retrospective AL experiments, run by run** (for example EXP-0012 against EXP-0013): checks they are comparable, pairs the runs on strategy and seed, confirms each pair selected the same records, and reports per cycle the paired differences in boundary and trajectory quality, snapshot noise and divergence, with figures G1 to G4. CPU only, reads existing runs. | [docs/al_compare_experiments.md](docs/al_compare_experiments.md) |
| [`training/al_training_loop.py`](training/al_training_loop.py), [`training/al_peak_inside_crop_ids.py`](training/al_peak_inside_crop_ids.py) | `training/config_al_training_loop.yaml`, `training/config_al_run1_topk.yaml`, `training/config_al_run1_random.yaml` | **Active-learning training loop** from a trained model: every cycle draw candidates from the labelled pool, score them, let a strategy pick `k`, reveal their labels and train on the base records plus everything acquired, with a fixed share of each batch from acquired records. One process is one arm. The candidate source, scorer, strategy, label provider and stopping rule are chosen by name in the YAML. `--dry-run` shows the first selection and the batch mix without training. | [training/README.md](training/README.md) |
| [`active_learning/ensemble_agreement.py`](active_learning/ensemble_agreement.py) | `active_learning/config_ensemble_agreement.yaml` | **Ensemble agreement (EXP-0014)**: how far independently trained models agree on which records are hard. Per pair, the Spearman of the per-record errors within scan x 20 MeV cells, with a scan bootstrap; the pair level (seed only or data) comes from the training ids. Members are retrospective runs, checkpoints or errors CSVs; errors are reused from existing CSVs or inferred. | [docs/ensemble_agreement.md](docs/ensemble_agreement.md) |
| [`active_learning/cross_fit_partition.py`](active_learning/cross_fit_partition.py) | `active_learning/config_cross_fit_partition.yaml` | **EXP-0014 scan partition**, written once: F / V / R from the frozen-test ids and the held-out patients, all scans in anatomy-stratified cross-fitting folds, and the HPO split of R. Writes per-fold and HPO id lists. | [docs/cross_fit_partition.md](docs/cross_fit_partition.md) |
| [`active_learning/ensemble_hpo.py`](active_learning/ensemble_hpo.py) | `active_learning/config_ensemble_hpo.yaml` | **EXP-0014 per-mixer HPO** on the R split: Sobol trials under a parameter cap, synchronous successive halving with one GPU worker per trial segment, gamma for the finalists, and the members C0, C1, X0, U0 chosen from the result. Resumable. | [docs/ensemble_hpo.md](docs/ensemble_hpo.md) |
| [`active_learning/beamlet_hardness.py`](active_learning/beamlet_hardness.py) | `active_learning/config_beamlet_hardness.yaml` | **What makes a beamlet hard, per dose engine (EXP-0014)**: the thirty input-only metrics of the difficulty score joined with every engine's errors (HPO finalists, pencil beam, published ADoTA); within-cell correlations, metric clusters, the score refit per engine out of fold with cluster importance, consensus against engine-specific residuals, cross transfer, strata, examples and a generated report. Engines are config entries. | [docs/beamlet_hardness.md](docs/beamlet_hardness.md) |
| [`active_learning/difficulty_independence.py`](active_learning/difficulty_independence.py) | `active_learning/config_difficulty_independence.yaml` | **Closing analysis of EXP-0014**: the leave-one-member-out gap of the input-only score over the HPO ladder, on the pool's test split and F, with the energy baseline, the comparison with the deployed score, and scorer v2. Trains nothing. | [docs/difficulty_independence.md](docs/difficulty_independence.md) |
| [`active_learning/difficulty_noise_floor.py`](active_learning/difficulty_noise_floor.py) | `active_learning/config_difficulty_noise_floor.yaml` | **Noise floor of the difficulty score (EXP-0014)**: on beamlets simulated at 1e6 and 1e7, the leave-one-member-out gap against the cleaner reference, the target and the agreement across references, the score against the noise, and the effect of the hottest voxel, with a fixed pass rule. | [docs/difficulty_noise_floor.md](docs/difficulty_noise_floor.md) |
| [`active_learning/difficulty_engine_grids.py`](active_learning/difficulty_engine_grids.py) | `active_learning/config_difficulty_engine_grids.yaml` | **Does the input-only difficulty score predict dose-engine error?** On saved beamlet grids: adds model predictions, scores gamma and MAPE against the saved MC, and writes within-field statistics and a one-slide story figure. [Guide](docs/difficulty_engine_grids.md) |
| [`active_learning/difficulty_explain.py`](active_learning/difficulty_explain.py) | `active_learning/config_difficulty_explain.yaml`, `config_difficulty_explain_pool.yaml` | **Why a beamlet gets its difficulty score**: exact feature contributions of score v2, of its five member ridges and of the sparse variant, summed over correlated feature groups, contrasted between pairs, with member agreement and beam-path figures. Any grid or pool beamlet; or examples drawn per anatomy from the pool plus decile profiles of the whole reference. Trains nothing. | [docs/difficulty_explain.md](docs/difficulty_explain.md) |
| [`active_learning/engine_error_drivers.py`](active_learning/engine_error_drivers.py) | `active_learning/config_engine_error_drivers.yaml` | **What drives the dose error of ADoTA and the pencil beam (EXP-0023)**: both engines' doses on every stored pool beamlet (the pencil beam on rebuilt fields, crops checked voxel for voxel), errors against the stored Monte Carlo, slide panels, feature drivers and importance, CT features against error, a dataset overview, the per-voxel error against HU with a beamlet-versus-material decomposition, and a per-beamlet score and error table. Stages resume and extend one run directory. | [docs/engine_error_drivers.md](docs/engine_error_drivers.md) |
| [`active_learning/score_per_model.py`](active_learning/score_per_model.py) | `active_learning/config_score_per_model.yaml` | **The difficulty score against each model's error (EXP-0025)**, an add-on to a finished engine-drivers run: per model, the Spearman correlation of the averaged score and of the model's own score with GPR 2%/2mm failure, MAPE and RDE, pooled and per site, with patient-bootstrap intervals; median GPR and MAPE per score decile; two figures. CPU only. Guide: [`docs/score_per_model.md`](docs/score_per_model.md). |
| [`active_learning/hpo_figures.py`](active_learning/hpo_figures.py) | `active_learning/config_hpo_figures.yaml`, `active_learning/config_ensemble_agreement_hpo.yaml` | **Figures of a finished HPO run (EXP-0014)**: loss per epoch of every trial, one column per mixer; and one validation beamlet through every finalist (ground truth and each model in axial and coronal planes, depth doses, lateral profiles), the beamlets named or picked from the finalists' pass rates. The finalists' error agreement is `ensemble_agreement.py` with the second config. | [docs/hpo_figures.md](docs/hpo_figures.md) |
| [`build_beamlet_h5.py`](build_beamlet_h5.py) | none | **Rebuild the training HDF5**: raw Monte Carlo records → v3 schema with full provenance. Applies the exclusion list, runs the pinned recipe (flux projection, normalisation, downsampling), writes three datasets and metadata attributes per record, plus side-output index and skip CSVs. Resume on interrupt with `--resume`. | [docs/build_beamlet_h5.md](docs/build_beamlet_h5.md) |
| [`check_beamlet_h5.py`](check_beamlet_h5.py) | none | **Verify a rebuilt HDF5** against its source: id-set arithmetic, dataset equality and storage parameters, attribute types and values, v3-only attributes present, spot_key distribution, H5PYGenerator equivalence on sampled records. Supports partial (smoke) builds with `--ids-file`. | [docs/build_beamlet_h5.md](docs/build_beamlet_h5.md) |

## Analysis & benchmarks

| Script | Config | What it does | Guide |
|---|---|---|---|
| [`analysis/acquisition_input_only_features.py`](analysis/acquisition_input_only_features.py), [`..._compare.py`](analysis/acquisition_input_only_compare.py), [`..._refit.py`](analysis/acquisition_input_only_refit.py) | CLI flags | Validate the input-only difficulty features against the reference study: compute the ground-truth and analytic arms, gate the reproduction, measure the agreement, refit the score. | [docs/acquisition_input_only.md](docs/acquisition_input_only.md) |
| [`analysis_texture_with_inference.py`](analysis_texture_with_inference.py) | `config_analysis_texture_with_inference.yaml` | Correlate model error (MAPE, GPR) with CT texture / heterogeneity metrics. | [docs/analysis_texture_with_inference.md](docs/analysis_texture_with_inference.md) |
| [`training_set_analysis.py`](training_set_analysis.py) | `config_training_set_analysis.yaml` | Tissue-interface prevalence at the Bragg peak + interface-vs-homogeneous performance split. | [docs/training_set_analysis.md](docs/training_set_analysis.md) |
| [`rotation_performance_analysis.py`](rotation_performance_analysis.py) | CLI flags | Benchmark 3-D rotation (SciPy / CuPy / PyTorch) around a plan pivot; correctness + timings. | [docs/rotation_performance_analysis.md](docs/rotation_performance_analysis.md) |
| [`beamlet_timing_comparison.py`](beamlet_timing_comparison.py) | CLI flags | Compare per-beamlet reinterpolation vs ADoTA projection timing on real samples. | [docs/beamlet_timing_comparison.md](docs/beamlet_timing_comparison.md) |
| [`gamma_benchmark.py`](gamma_benchmark.py) | CLI flags | Validate and benchmark the GPU gamma backend against `pymedphys.gamma` over the OpenTPS plan corpus: the deviation ladder, the performance table, and the voxel-level comparison. | [docs/gamma_benchmark.md](docs/gamma_benchmark.md) |
| [`gamma_beamlet_benchmark.py`](gamma_beamlet_benchmark.py) | CLI flags | The same four-rung ladder at beamlet scale (160 x 30 x 30): parity against `pymedphys.gamma`, time per beamlet, and the cost of one gamma pass over a validation pool. | [docs/gamma_beamlet_benchmark.md](docs/gamma_beamlet_benchmark.md) |
| [`gamma_pool_benchmark.py`](gamma_pool_benchmark.py), [`gamma_scaling_benchmark.py`](gamma_scaling_benchmark.py), [`gamma_profile_beamlet.py`](gamma_profile_beamlet.py), [`gamma_plan_map_agreement.py`](gamma_plan_map_agreement.py) | CLI flags | The EXP-0008 evidence: directly timed beamlet pools, controlled size scaling on nested plan crops, profiler attribution of a beamlet evaluation, and plan-scale map agreement in native precision. | [docs/gamma_evidence.md](docs/gamma_evidence.md) |
| [`analysis/report_gamma_acceleration.py`](analysis/report_gamma_acceleration.py), [`analysis/audit_gamma_report.py`](analysis/audit_gamma_report.py) | CLI flags | Assemble the gamma benchmarks into the technical report's tables, figures, CSVs and headline-number macros; audit the macros against the CSVs. | [docs/gamma_evidence.md](docs/gamma_evidence.md) |

## Development

| Script | What it does |
|---|---|
| [`run-tests.py`](run-tests.py) | The repository test runner: `unit` (fast, no data), `integration` (needs the HDF5 dataset and a checkpoint), `e2e`, `all`. Extra arguments pass through to pytest. |

```bash
uv run python scripts/run-tests.py unit
uv run python scripts/run-tests.py unit --fast   # skips the slow perf suite
```

## Batch runners

| Script | What it does |
|---|---|
| [`run_all_plans.sh`](run_all_plans.sh) | Run `stream,gamma` (2 mm field grid) over a list of plans sequentially; logs in `run_logs/`. |
| [`run_publication_plans.sh`](run_publication_plans.sh) | Timing run over the 8 publication plans (`stream`, 2 mm, fp16, batched host↔device staging); archives stale `pipeline_timing.json` first, then summarizes. |
| [`summarize_publication_timing.py`](summarize_publication_timing.py) | Collect those plans' `pipeline_timing.json` into per-plan and per-step tables + `run_logs/publication_timing_summary.json`. |
| [`run_grid_factor_ab.sh`](run_grid_factor_ab.sh) | A/B harness: `grid_factor` 1 vs 2 per plan, archived for a go/no-go comparison. |
| [`run_ablation.sh`](run_ablation.sh) | Launch the 2×2 training ablation study (see [`ablation/`](ablation/)). |
| [`run_al_retro.sh`](run_al_retro.sh) | Run the retrospective active-learning benchmark unattended: splits, cycle 0, the three strategies queued over the free GPUs, then the comparison. Knobs via `CONFIG`, `GPUS`, `STRATEGIES`, `CYCLE0_RUN`, `SKIP_SPLITS`. |

Both plan runners are documented in the [plan-pipeline guide](docs/run_plan_opentps.md#batch--reproducibility-helpers);
**edit their `PLANS=( ... )` array to your own plan directories before running.**

## Other scripts

Smaller / supporting utilities (run with `--help` for usage): `run_model_h5py.py`
(inference on an HDF5 dataset), `training_set_analysis_advanced_metrics.py`,
`ct_texture_analysis.py`, `bragg_peak_estimation.py`, `multi_radius_analysis.py`,
`threshold_sweep.py`, `compare_plan_dose.py`, `inference_worker.py`,
`plot_beamlets.py`, and the dataset helpers `add_excluded_index.py` /
`remove_h5_record.py`.

---

For the project overview and the per-beamlet model itself, see the
[repository README](../README.md).
