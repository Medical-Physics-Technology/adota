# `score_per_model.py`: the difficulty score against each model's error

Does the difficulty score rank every model's errors equally well, and is it worse than a score
fitted to that model alone? The deployed score (score v2, EXP-0014) is one ridge fitted to the
mean standardised `log(1 + RDE)` of five models (C0, C1, X0, U0, T012), which equals the mean
of five per-model ridge fits. This script compares, per model, the averaged ("ensemble") score
and the model's "own" score with that model's errors. The evaluated ADoTA model (EXP-0019) and
the pencil beam were not in the fit, so they get the ensemble score only. Record: EXP-0025.

It is an add-on to a finished `engine_error_drivers.py` run: CPU only, under a minute, and it
only adds the folder `analysis/score_per_model/` to that run.

## Run

```bash
uv run python scripts/active_learning/score_per_model.py \
    --config scripts/active_learning/config_score_per_model.yaml            # tables, then figures
uv run python scripts/active_learning/score_per_model.py --stages figures  # redraw from deciles.csv
```

## Inputs (config keys)

| Key | What |
|---|---|
| `run_dir` | The engine-drivers run. Its `analysis/score_table/beamlet_score_and_errors.csv` gives the population (the beamlets with a score), the score, its pooled decile, and the errors of ADoTA and the pencil beam. |
| `members_dir`, `members` | One `<label>_errors.csv` per fit model, from the EXP-0014 ensemble run on the same split (`gpr` as a fraction at 2%/2mm, `mape_pct`, `rde_pct`). |
| `member_fits` | The per-model ridge fits of EXP-0022 (`member_fits.json`). |
| `features_csv`, `scorer` | The analytic features the fits are applied to, and the deployed scorer, whose percentile grids every own score uses. |
| `n_boot`, `seed` | Patient resamples for the intervals. The defaults are those of the EXP-0023 analysis, so its numbers are reproduced exactly. |

## Outputs

| File | Content |
|---|---|
| `correlations.csv` | `model, score, site, metric, spearman, ci_low, ci_high, n_beamlets`. `score` is `ensemble` or `own`; `site` is `pooled` or an anatomy; `metric` is `gpr_2_2_failure` (100 - GPR at 2%/2mm, 10% cutoff), `mape` or `rde`. |
| `deciles.csv` | `model, decile, median_gpr_2_2, median_mape, n`, per pooled decile of the ensemble score (the same beamlets for every model). |
| `checks.csv` | The acceptance checks. The script exits non-zero, after writing the files, if one fails. |
| `summary.md` | Tables built from `correlations.csv` only, then `reading.md` verbatim if that hand-written file exists (the script never writes or removes it), then the checks. |
| `gpr_by_score_decile_per_model.{png,pdf}`, `mape_by_score_decile_per_model.{png,pdf}` | One line per model, the pencil beam in grey. |
| `provenance.json`, `score_per_model.log` | Inputs with their sha256, the commit, the seed. |

## Definitions worth knowing

- **Statistics** are `univariate` of `src/engine_drivers/importance.py`: Spearman, oriented so
  positive means a higher score where the error is worse, with a 95% interval from resampling
  patients.
- **Every fit, own or ensemble, targets `log(1 + RDE)`.** Gamma and MAPE are off-target for
  both scores, which is why the score ranks RDE far better than the other two.
- **The checks** require every model on exactly the same beamlets, the mean of the five own
  scores equal to the stored score, and every ADoTA and pencil-beam correlation and decile
  median of the existing EXP-0023 analysis reproduced to 1e-9.
- **GPR 3%/3mm is not included**: the five fit models' stored errors hold 2%/2mm only.
