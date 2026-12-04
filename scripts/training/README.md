# Active-learning training loop

`al_training_loop.py` continues a trained ADoTA model on beamlets chosen by a
sampling strategy. One process is one arm: one strategy and one seed. Its
configuration is [`config_al_training_loop.yaml`](config_al_training_loop.yaml);
the library code is in
[`src/active_learning/training_loop/`](../../src/active_learning/training_loop/).

Contents:

1. [What a run does](#1-what-a-run-does)
2. [Commands](#2-commands)
3. [Inputs](#3-inputs)
4. [Parameter reference](#4-parameter-reference)
5. [The selection rule](#5-the-selection-rule)
6. [The batch mix](#6-the-batch-mix)
7. [Outputs](#7-outputs)
8. [Resuming](#8-resuming)
9. [Adding a part](#9-adding-a-part)
10. [Smoke test](#10-smoke-test)

## 1. What a run does

```
load M0 and measure it on the validation set                      cycle 0
for cycle = 1 .. n_cycles:
    candidates = candidate source draws from the remaining pool   acquisition
    scored     = scorer ranks the candidates
    selected   = strategy picks k of them
    batch      = label provider returns their labels and cost     -> ledger
    train on base + everything acquired so far                    training
        for epochs_per_cycle epochs, or until the stopping rule ends the cycle
    validate, write the cycle manifest
```

Three sets of records take part:

| Set | Role | Default |
|---|---|---|
| base | What M0 was trained on. Replayed in every cycle so the model does not forget it. | 61,355 records of the v3 training file |
| pool | What the strategy acquires from. A label is used only once its record is selected. | the pool's train split, 35,519 beamlets of 433 patients |
| validation | Never trained on. Patients disjoint from the pool. | the pool's validation split, 7,552 beamlets of 98 patients |

The pool's test split is not read by this script.

## 2. Commands

```bash
# What cycle 1 would select, and how every cycle's batches would be mixed.
# Scores the cycle-1 candidates; loads no model, labels nothing, trains nothing.
uv run python scripts/training/al_training_loop.py --dry-run

# One arm.
uv run python scripts/training/al_training_loop.py --strategy score_topk --device-index 0

# The random control at the same budget (random needs no scores).
uv run python scripts/training/al_training_loop.py --strategy random --set scorer.name=none \
    --set scorer.params={} --device-index 1

# Continue an interrupted arm. The configuration is read from the run directory.
uv run python scripts/training/al_training_loop.py --resume-dir /scratch/.../train_<timestamp>_al_...
```

### The first experiment: top-k against random

Two configs hold the design agreed on 2026-12-03, one per arm. They are the same file
except `scorer` and `strategy.name`, which `tests/training_loop/test_run1_configs.py`
enforces.

| | `config_al_run1_topk.yaml` | `config_al_run1_random.yaml` |
|---|---|---|
| Starting model | `models/ADoTA_EXP0019_final_attndrop0/best_model.pth` | same |
| Pool | the beamlets of the pool's train split with the analytic Bragg peak inside the crop (`pool.ids_csv`, see below) | same |
| Validation set | the beamlets of the pool's validation split with the analytic Bragg peak inside the crop (`validation_source.ids_csv`) | same |
| Acquired per cycle | 15% of the pool: the highest difficulty scores left in it | 15% of the pool: drawn uniformly from what is left in it |
| Cycles | 4, so 60% of the pool by the end | same |
| Epochs per cycle | fixed 25, no early stopping | same |
| Training records | v3 (61,355) plus everything acquired, plain shuffle, batch 56 | same |
| Learning rate | 3e-5, constant, fresh optimizer | same |
| Metrics every epoch | validation loss on the whole validation set; RDE, MAPE and dR80 on a fixed 2,000-record subsample (no gamma) | same |
| Metrics at the end of each cycle | gamma 2%/2mm (10% cutoff), RDE, MAPE and dR80 on the whole validation set, one row per beamlet saved | same |

```bash
uv run python scripts/training/al_training_loop.py \
    --config scripts/training/config_al_run1_topk.yaml --seed 1234 --device-index 0
uv run python scripts/training/al_training_loop.py \
    --config scripts/training/config_al_run1_random.yaml --seed 1234 --device-index 1
```

**The pool leaves out beamlets without a score.** A beamlet whose analytic Bragg peak lies
outside the crop has no difficulty score, so top-k could never pick it while random could, and
the two arms would draw from different populations. Such beamlets are taken out of the pool
for both arms. The list of eligible ids is written once, from every record of the train split:

```bash
uv run python scripts/training/al_peak_inside_crop_ids.py \
    --config scripts/training/config_al_run1_topk.yaml --source pool \
    --out /scratch/mstryja/adota_pool/exports/v1_apollo_1e6_train_peak_inside_crop_ids.csv
```

It scores the whole split (CPU only; scores already in the cache are reused), refuses to write
a list if any record failed in the scoring path, and writes the counts to a `.json` beside the
CSV. Both configs name the file as `pool.ids_csv`, so a run cannot start before it exists. The
validation set follows the same rule, with its own list:

```bash
uv run python scripts/training/al_peak_inside_crop_ids.py \
    --config scripts/training/config_al_run1_topk.yaml --source validation_source \
    --out /scratch/mstryja/adota_pool/exports/v1_apollo_1e6_validation_peak_inside_crop_ids.csv
```

The v3 records the starting model was trained on are kept as they are.

**A pilot at reduced scale.** `al_subsample_ids.py` draws a seeded uniform share of an ids
file, so the same two configs can be run on, for example, 30% of the v3 records and 30% of the
pool by overriding `base.ids_csv` and `pool.ids_csv`. The draw depends on the seed and on what
is drawn (`--stream base` or `pool`); both arms of a seed read the same two files, so each
seed is a paired comparison on identical data, and top-k acquires different beamlets from
seed to seed.

```bash
uv run python scripts/training/al_subsample_ids.py --fraction 0.3 --seed 1234 --stream pool \
    --ids-csv /scratch/mstryja/adota_pool/exports/v1_apollo_1e6_train_peak_inside_crop_ids.csv \
    --out /scratch/mstryja/adota_runs/paper2/al_training_loop/pilot30/ids/pool_seed1234.csv
```

Several seeds per arm are run with `--seed`. The difficulty score is frozen, so every seed of
the top-k arm acquires the same beamlets and its seeds measure training noise only; a seed of
the random arm changes the selection as well. The values in
`config_al_training_loop.yaml` and in the parameter reference below are the script's
defaults, not this experiment's.

Precedence is per-field option > `--set KEY=VALUE` > YAML > built-in default.
`--set` reaches nested keys with dots and parses the value as YAML:
`--set sampler.new_data_share=0.4`, `--set candidates.params.fraction=0.2`.

| Option | Config key it overrides |
|---|---|
| `--config PATH` | which YAML to read |
| `--strategy NAME` | `strategy.name` |
| `--seed INT` | `seed` |
| `--device-index INT` | `device_index` |
| `--n-cycles INT` | `n_cycles` |
| `--epochs-per-cycle INT` | `epochs_per_cycle` |
| `--runs-dir PATH` | `runs_dir` |
| `--resume-dir PATH` | continue this run directory instead of creating one; only `--n-cycles` and `--device-index` may be combined with it (section 8) |
| `--dry-run` | see above |
| `--set KEY=VALUE` | any key, repeatable |

## 3. Inputs

- **M0**: a training snapshot and the YAML it was trained with (`init`).
- **Three HDF5 files** in the v3 training layout (`base`, `pool`,
  `validation_source`). The pool files are written by
  `scripts/al_build_beamlet_pool.py export --split train` and `--split validation`.
- **The difficulty scorer file** (`scorer.params.scorer_path`), vendored in the
  repository.

Checks made before anything is trained, each of which stops the run:

- **Split.** The pool file's root `split` attribute must be `train` and the
  validation file's must be `validation`. `expected_split` is mandatory for both.
- **Scale.** Every file's `scale_json` must equal the model's normalisation scale.
  Records are read as stored, so a file written with another scale would
  otherwise be trained on in the wrong units.
- **Energy.** No record of any source above the model's `max_energy_mev` (250 MeV).
- **Patients.** The pool and the validation set share no patient, compared by the
  pool's patient id. Base and validation are compared too, but the v3 file names
  patients by a hash of the image grid, so that comparison cannot find a shared
  scan; that the pool holds no v3 training scan was established when the pool
  registry was built (48 matching scans were excluded there).
- **Records.** Two sources reading the same file share no record id, and every id
  of an `ids_csv` exists in its file.
- **Resume.** A resumed run directory has the same configuration, the same record
  sources (file, record count and id list) and the same M0 (sha256).

## 4. Parameter reference

The "Default" column is the value in the shipped
[`config_al_training_loop.yaml`](config_al_training_loop.yaml). A key missing from
a YAML falls back to the dataclass default in
[`config.py`](../../src/active_learning/training_loop/config.py), which is the
same except where noted.

### 4.1 Run

| Key | Default | Meaning |
|---|---|---|
| `experiment` | `al_pool_warmstart` | Label in the run directory name and the manifest. (Dataclass default: `al_training_loop`.) |
| `runs_dir` | `/scratch/mstryja/adota_runs/paper2/al_training_loop` | Where run directories are created. Must be on `/scratch`. |
| `seed` | `1234` | Seeds training and every random draw of the acquisition. The draws of cycle `c` use a generator seeded with `(seed, c)`, so a cycle's selection does not depend on how often the run was resumed. |
| `device_index` | `0` | CUDA device; `-1` for CPU. Falls back to CPU with a warning when unavailable. (Dataclass default: the first CUDA device.) |
| `n_cycles` | `6` | Acquisition cycles after the cycle-0 measurement of M0. With spent candidates (4.5) the pool lasts 1 / 0.15 = 6.7 cycles. (Dataclass default: 5.) |
| `epochs_per_cycle` | `2` | N: epochs trained per cycle. (Dataclass default: 5.) With an early-stopping rule this is the upper bound. One epoch is as many samples as one pass over base plus acquired (section 6). |
| `checkpoint_every_n_epochs` | `2` | Periodic snapshots in addition to `last.pth` (every epoch) and `best.pth` (best validation loss of the cycle). |
| `evaluate_initial` | `true` | Measure M0 on the whole validation set before cycle 1. This is the zero point of every learning curve. |
| `smoke` | `false` | Tolerates a wrong or missing `split` attribute, a missing `expected_split`, and shared patients. For smoke tests only. |

### 4.2 `init`: the model the arm starts from

| Key | Default | Meaning |
|---|---|---|
| `init.checkpoint` | EXP-0019 `final_attndrop0/checkpoints/last.pth` | A training snapshot, or a bare `state_dict` (the second only with `restore_optimizer: false`). |
| `init.training_config` | the same run's `config.yaml` | The model's architecture, loss and loader settings are read from here, so the loop cannot drift from how M0 was trained. Its exclusion list is dropped (the loop names records through `ids_csv`). |
| `init.restore_optimizer` | `false` | `false`: weights only and a fresh optimizer. `true`: also the optimizer moments, the loss balancer and the RNG state of the snapshot; the snapshot's weight decay then replaces `training_overrides.weight_decay`, while the learning rate is still the loop's. M0 ended a cosine schedule, so its optimizer state belongs to a learning rate near zero; a fresh optimizer at the loop's constant rate is the cleaner start. |

### 4.3 `base`, `pool`, `validation_source`: record sources

Each block has the same four keys.

| Key | Meaning |
|---|---|
| `name` | Short label written to the ledger (`v3`, `pool`, `pool_val`). |
| `h5_path` | The HDF5 file. |
| `ids_csv` | A CSV with a `sample_id` column naming the records to use. Omitted: every record in the file. For `base` this is the list of records M0 was trained on. |
| `expected_split` | The value the file's root `split` attribute must have. Mandatory for `pool` and `validation_source`. Omitted for `base`: no check (the v3 file has no such attribute). |

### 4.4 `validation`: how the validation set is used

| Key | Default | Meaning |
|---|---|---|
| `validation.subsample_size` | `2000` | Size of the fixed subsample that gets the cadence metric set during a cycle (MAPE, RDE, dR80; the gamma pass rate too with `gamma_on_cadence: true`). The validation loss is computed on the whole set every epoch, and the full metric set on the whole set at the end of every cycle. |
| `validation.subsample_seed` | `20261127` | Seed of that draw; the same for every arm, so arms are compared on the same records. |
| `validation.eval_every_n_epochs` | `1` | The subsample metrics are computed every this many cumulative epochs. |
| `validation.gamma_on_cadence` | `false` | `false`: the subsample metrics are MAPE, RDE and dR80 only (`gpr` is NaN in those rows and in `cycle_XX_epoch_YYYY_subsample_no_gamma.csv`), and gamma is computed once per cycle, at its end, on the whole validation set. `true`: gamma is part of the subsample metrics too, at about a quarter of a second per record. A stopping rule that monitors `metrics_subsample.gpr_*` needs `true`; the config refuses the combination otherwise. |
| `validation.max_records` | `null` | Cap on the validation set. Smoke tests only. |

### 4.5 `candidates`: which records a cycle may choose from

| Key | Default | Meaning |
|---|---|---|
| `candidates.name` | `pool_subsample` | `pool_subsample`: a uniform random subset of the remaining pool. `whole_pool`: the whole remaining pool. |
| `candidates.params.fraction` | `0.15` | Share of the pool offered to the strategy each cycle (`pool_subsample` only). |
| `candidates.params.of` | `initial` | `initial`: the share is of the pool size at cycle 1, so every cycle sees the same number of candidates. `remaining`: of what is left, so the count shrinks. |
| `candidates.params.discard_unselected` | `true` | What happens to candidates the strategy did not pick. `true`: they are spent, and no later cycle sees a record that was a candidate before. Every cycle then scores a fresh, identically distributed subset of the pool, as it would if candidates were generated on demand, and two arms with the same seed are offered the same subsets. `false`: they return to the pool and can be drawn again. (Constructor default: `false`.) |

### 4.6 `scorer`: how candidates are ranked

| Key | Default | Meaning |
|---|---|---|
| `scorer.name` | `difficulty` | `difficulty`: the input-only difficulty score. `none`: no score (all NaN), which is what `random` needs. |
| `scorer.params.scorer_path` | score v2 (EXP-0014) | The frozen scorer file. |
| `scorer.params.variant`, `arm` | scorer default | Which fit inside the scorer file, for files that hold several. |
| `scorer.params.n_workers` | `12` | Processes for the feature extraction, about one second per record per process. Only the candidates of a cycle are scored, not the pool. (Constructor default: 8.) |
| `scorer.params.chunk_size` | `128` (not in the YAML) | Records per worker task. |
| `scorer.params.require_peak_inside_crop` | `true` (not in the YAML) | The score was fitted on records whose analytic Bragg peak lies inside the crop and means nothing elsewhere. With `true`, a record with the peak outside gets no score (NaN); `candidates.csv` still shows its `peak_inside_crop` flag. |
| `scorer.params.cache_csv` | a fixed file under `/scratch/.../al_training_loop/score_cache/` | Scores already computed. The score depends only on the inputs, so a cached value never goes stale. Arms may share the file, also at the same time: a writer locks it and merges with what is on disk. A sidecar JSON pins the pool file (path and size), the scorer file (sha256), the variant and the scale; a mismatch is an error. The path is absolute and does not follow `--runs-dir`. `null`: no cache on disk (the constructor default). |

A record without a score stays in the pool: `random` can draw it and `score_topk`
cannot. Two arms started together with the same seed draw the same cycle-1
candidates and would both score them; start the second arm after the first has
finished scoring, or run `--dry-run` once first, which fills the cache.

### 4.7 `strategy`: which candidates are acquired

| Key | Default | Meaning |
|---|---|---|
| `strategy.name` | `score_topk` | `score_topk`: the k highest scores among the candidates. `random`: k uniformly. `score_topk_mixed`: a share from the top, the rest uniformly. |
| `strategy.batch_fraction` | `0.05` | k as a share of the pool size at cycle 1. |
| `strategy.batch_size` | `null` | k as an absolute count. Set exactly one of the two. |
| `strategy.params` | `{}` | Keyword arguments of the strategy, e.g. `{top_fraction: 0.5}` for `score_topk_mixed`. |

### 4.8 `labels`: where a selected record's label comes from

| Key | Default | Meaning |
|---|---|---|
| `labels.name` | `pool_reveal` | The label is already stored in the pool file; selecting a record reveals it. |
| `labels.params.mc_index_glob` | the pool store's `index/batch_*.csv` | Where the Monte Carlo seconds each beamlet actually cost are recorded. They are charged to the ledger, so the cost axis of a learning curve is real even though nothing is simulated during the run. |
| `labels.params.default_mc_seconds` | `null` | Cost charged to a record missing from that index. `null`: unknown (NaN). |

### 4.9 `sampler`: how a batch is mixed (section 6)

| Key | Default | Meaning |
|---|---|---|
| `sampler.new_data_share` | `0.25` | Expected share of every batch that comes from acquired records. `0`: a plain shuffle of base plus acquired. |
| `sampler.max_new_repeats_per_epoch` | `4` | Upper bound on how often one acquired record is expected to be drawn per epoch. The share is lowered in the early cycles until this holds. 4 is the number of distinct views a pool record has (section 6). `null`: no cap (the dataclass default). |

### 4.10 `stopping`: when a cycle's training ends

| Key | Default | Meaning |
|---|---|---|
| `stopping.name` | `fixed_epochs` | `fixed_epochs`: always `epochs_per_cycle` epochs. `patience`: stop early when the monitored value stalls. |
| `stopping.params.monitor` | `val_loss.loss_combined_mean` | (`patience`) Dotted path into the epoch record of `metrics.jsonl`. |
| `stopping.params.mode` | `min` | (`patience`) `min` or `max`. |
| `stopping.params.patience` | `3` | (`patience`) Consecutive evaluated epochs without improvement before stopping. |
| `stopping.params.min_delta` | `0.0` | (`patience`) Smallest change that counts as an improvement. |
| `stopping.params.min_epochs` | `1` | (`patience`) Never stop before this many epochs of the cycle. |

When a rule stops a cycle early, the whole validation set is still evaluated at
that point, and the next cycle continues from the last epoch trained (not from
the best one).

### 4.11 Learning rate and training settings

| Key | Default | Meaning |
|---|---|---|
| `learning_rate` | `3.0e-5` | The loop's learning rate. Its own key and never inherited: M0's training YAML holds the peak rate of the schedule M0 was trained with (2.8e-4), which is not what a continuation should run at. See the note below for why not 1e-4. (Dataclass default: `1.0e-4`.) |
| `lr_schedule` | `constant` | `constant`: `learning_rate` at every epoch. `cosine_per_cycle`: decays from `learning_rate` to `lr_min` within each cycle and restarts. `warmup_cosine`: for runs from scratch. EXP-0013 found the constant rate the only one that does not confound the strategy with the schedule. |
| `lr_min` | `0.0` | Floor of the cosine schedule and start of a warmup. |
| `warmup_epochs` | `0` | Linear warmup at the start of every cycle, from `lr_min`; must be smaller than `epochs_per_cycle`. With `lr_min: 0.0` the first epoch of every cycle trains at rate 0, so set `lr_min` when using it. |
| `training_overrides` | `{}` | Any other `TrainingConfig` key, laid over the model's own YAML: `batch_size`, `num_workers`, `weight_decay`, `compile`, `max_grad_norm`, and so on. An unknown key is an error. So is a key the loop sets itself: `learning_rate`, `seed`, `device_index`, `runs_dir`, `dataset_path`, `excluded_indexes_file`, `gamma_params`, `gpr_resolution_mm`, `checkpoint_every_n_epochs`. |

**Why 3e-5.** M0 ended its training at a rate near zero. Continuing it with a
fresh optimizer makes the first steps large, and the size of that jump grows with
the rate. Measured on a small smoke set (410 training records, 8 steps per epoch,
100 validation records, one run each, so a guide and not a result), the validation
loss of M0 was 0.0078 and became:

| Rate | After 8 steps | After 16 steps | After 24 steps |
|---|---|---|---|
| 1e-5 | 0.0078 | 0.0084 | n/a |
| 2e-5 | 0.0092 | 0.0083 | 0.0082 |
| 3e-5 | 0.0103 | 0.0084 | 0.0083 |
| 5e-5 | 0.0102 | 0.0091 | 0.0096 |
| 1e-4 | 0.0135 to 0.0141 | 0.0106 to 0.0122 | n/a |
| 1e-4, optimizer restored | 0.0094 | 0.0114 | n/a |

At 2e-5 and 3e-5 the jump is over within a few tens of steps, out of more than a
thousand per epoch at full size; at 5e-5 and above it is not. 3e-5 is the highest
rate that settled.

From M0's training YAML the loop takes the architecture, the loss, the batch size,
the loader settings, the weight decay, the gradient clipping and the scale. It
does not take M0's learning rate, schedule, warmup, epoch count or patience.

### 4.12 Validation metrics

| Key | Default | Meaning |
|---|---|---|
| `gamma_params` | 2%/2 mm, 10% cutoff, global | Gamma criteria of the pass rate logged during training. 2%/2 mm is the training-time default of this repository; 3%/3 mm sits near 99% and barely moves. |
| `gamma_resolution_mm` | `[2.0, 2.0, 2.0]` | Voxel size of the dose grid. |
| `gamma_cutoff_percent` | `10.0` | Voxels below this share of the maximum dose are not evaluated. |
| `gamma_backend` | `torch` | `torch` (GPU) or `pymedphys`. |

## 5. The selection rule

Let $U_c$ be the pool at the start of cycle $c$, with $U_1$ the full pool. With
the defaults (`pool_subsample`, `of: initial`, `score_topk`):

1. Draw the candidate set $C_c \subset U_c$ uniformly without replacement, of
   size $n_C = \min(\mathrm{round}(f\,|U_1|),\ |U_c|)$ with $f$ =
   `candidates.params.fraction`.
2. Score every record of $C_c$.
3. Acquire $S_c$ = the $k$ records of $C_c$ with the highest scores, with
   $k = \mathrm{round}(b\,|U_1|)$ and $b$ = `strategy.batch_fraction`. Ties are
   broken by a seeded permutation.
4. With `discard_unselected: true` (the default here), the whole candidate set is
   spent: $U_{c+1} = U_c \setminus C_c$. The pool shrinks by $n_C$ per cycle, so
   it lasts $1/f$ cycles, and the candidate sets of different cycles are disjoint.
   With `false`, only the selection leaves, $U_{c+1} = U_c \setminus S_c$, and
   unselected candidates can be drawn again.

With $|U_1| = 35{,}519$, $f = 0.15$ and $b = 0.05$: $n_C = 5{,}328$ candidates
and $k = 1{,}776$ acquired per cycle. Six cycles offer $31{,}968$ records (90% of
the pool) and acquire $10{,}656$ (30%).

With spent candidates every cycle's selection has the same distribution: the top
$q$ of a fresh uniform sample. With returned candidates the pool is gradually
emptied of its highest scores, so later cycles select lower scores than early
ones. The candidate draw uses only `(seed, cycle)` and the spent records, never
the selection, so with spent candidates two arms that share a seed are offered
exactly the same candidate sets; they differ only in what they pick from them.

**What the two numbers control.** The ratio $q = k / n_C = b / f$ is how
selective a cycle is: the strategy keeps the top $q$ of what it is shown. Because
the candidates are a uniform sample, a cycle behaves roughly like a uniform draw
from the top $q$ score quantile of the remaining pool. $q \to 0$ approaches plain
top-k (most selective, least diverse); $q = 1$ is random sampling.

The table applies the rule, with returned candidates, to the scores of the pool's
test split (7,552 beamlets, which no model was trained on; selection mix only, no
errors used):

| Rule, cycle 1 | $q$ | Thoracic share of the selection | Lowest score percentile selected |
|---|---|---|---|
| random | 1 | 51% | 0 |
| `whole_pool` + top-k, $b$ = 0.05 | n/a | 96% | 95 |
| $f$ = 0.15, $b$ = 0.025 | 1/6 | 78% | 85 |
| $f$ = 0.15, $b$ = 0.05 (default) | 1/3 | 67% | 68 |
| $f$ = 0.15, $b$ = 0.075 | 1/2 | 62% | 51 |
| $f$ = 0.15, $b$ = 0.10 | 2/3 | 58% | 34 |

The pool is 52% thoracic. Plain top-k takes almost only thoracic beamlets; the
candidate subset softens that without quotas. A second reason for the subset: a
scorer that needs the model (true error, uncertainty) only has to run on
$n_C$ records per cycle.

## 6. The batch mix

After cycle $c$ the training set is the base set $B$ ($n_B = |B|$) plus every
record acquired so far, $A_c = S_1 \cup \dots \cup S_c$ ($n_A = |A_c|$). Acquired
records are a few percent of that union, so under a plain shuffle a short cycle
barely sees them. `sampler.new_data_share` fixes their share of every batch.

**Epoch length.** In both modes one epoch draws $n = n_B + n_A$ samples (as many
as one pass over the union), in $T = \lceil n / \beta \rceil$ steps of batch size
$\beta$. In the weighted mode the last batch is filled, so $T\beta$ samples are
drawn, at most $\beta - 1$ more than $n$.

**Plain shuffle** (`new_data_share: 0`, or nothing acquired yet). A random
permutation of $B \cup A_c$ without replacement: every record is seen exactly
once per epoch, and the expected share of acquired records in a batch is the
natural share $n_A / n$.

**Weighted** (`new_data_share` $= s > 0$). Every sample of the epoch is drawn
independently, with replacement, with probability

$$
P(\text{record } j) =
\begin{cases}
s_\text{eff} / n_A & j \in A_c \\
(1 - s_\text{eff}) / n_B & j \in B
\end{cases}
\qquad
s_\text{eff} =
\begin{cases}
s & \text{no cap} \\
\min\left(s,\ m\,n_A / n\right) & \text{cap } m = \texttt{max\_new\_repeats\_per\_epoch}
\end{cases}
$$

so that the probabilities sum to one whatever the two set sizes are. It follows:

- The number of acquired records in a batch is Binomial$(\beta, s_\text{eff})$:
  mean $\beta s_\text{eff}$, standard deviation
  $\sqrt{\beta s_\text{eff}(1 - s_\text{eff})}$. With $\beta = 56$ and
  $s_\text{eff} = 0.25$: 14 ± 3.2.
- Expected draws of one acquired record per epoch: $r_A = s_\text{eff}\,n / n_A$.
- Expected draws of one base record per epoch: $r_B = (1 - s_\text{eff})\,n / n_B$.
  The share of base records not drawn at all in an epoch is about $e^{-r_B}$.
- $r_A n_A + r_B n_B = n$: the epoch length is unchanged, the weight is only moved.
- Relative to a base record, an acquired record is drawn
  $r_A / r_B = \dfrac{s_\text{eff}}{1 - s_\text{eff}} \cdot \dfrac{n_B}{n_A}$ times as often.
- The cap $m$ bounds $r_A \le m$, because $r_A = s_\text{eff}\,n/n_A \le m$ is
  exactly the second branch of $s_\text{eff}$.

"Acquired" always means everything acquired so far, not only the records of the
current cycle. All acquired records are weighted equally.

With $n_B = 61{,}355$, $k = 1{,}776$, $\beta = 56$ and $s = 0.25$, without a cap:

| Cycle | $n_A$ | $n$ | Natural share | $s_\text{eff}$ | $r_A$ | $r_B$ | Base records unseen per epoch | Steps |
|---|---|---|---|---|---|---|---|---|
| 1 | 1,776 | 63,131 | 2.8% | 25% | 8.89 | 0.77 | 46% | 1,128 |
| 2 | 3,552 | 64,907 | 5.5% | 25% | 4.57 | 0.79 | 45% | 1,160 |
| 3 | 5,328 | 66,683 | 8.0% | 25% | 3.13 | 0.82 | 44% | 1,191 |
| 4 | 7,104 | 68,459 | 10.4% | 25% | 2.41 | 0.84 | 43% | 1,223 |
| 5 | 8,880 | 70,235 | 12.6% | 25% | 1.98 | 0.86 | 42% | 1,255 |

In cycle 1 an acquired record would be drawn about 9 times per epoch. That is
where memorising the new records is most likely. The default cap
`max_new_repeats_per_epoch: 4` lowers the share in the first two cycles
($s_\text{eff}$ = 11.3%, 21.9%, then 25%, with $r_A$ = 4.0, 4.0, 3.13) and
leaves the later ones unchanged.

The mix actually used is logged at the start of each cycle and stored under
`batch_mix` in the cycle manifest. `--dry-run` prints it for every cycle.

**Augmentation differs between the two sets.** Base records are stored as a
40 x 40 x 200 window and get a random 30 x 30 x 160 crop plus a lateral rotation
by a multiple of 90 degrees, as in the training of M0. Pool records are stored
at 30 x 30 x 160, exactly the model's input, so the crop has nothing to move and
they get the rotation only: four distinct views. At about 9 draws per epoch in
cycle 1, the model sees each view of an acquired record more than twice per
epoch. This is the stronger argument for `max_new_repeats_per_epoch`.

## 7. Outputs

A run directory `runs_dir/train_<timestamp>_al_<experiment>_<strategy>_seed<seed>/`:

| Path | Content |
|---|---|
| `manifest.json` | Git commit, GPU, resolved loop config, the resolved training config (M0's YAML with the loop's keys on top), source fingerprints, M0's sha256, the description of every part, and one entry per completed cycle (metrics, epochs, batch mix, cumulative MC seconds, checkpoint and its sha256). |
| `config.yaml` | The resolved configuration; what `--resume-dir` reads. |
| `metrics.jsonl` | One row per epoch (loss, validation loss, subsample metrics, `n_acquired`, `mc_seconds_cumulative`, `new_data_share`), plus one evaluation-only row for cycle 0 and one for a cycle that stopped early. |
| `training.log` | The run log. |
| `ledger/acquisitions.csv` | One row per acquired beamlet: cycle, id, source, strategy, score, rank among the cycle's candidates, MC seconds and where that number came from, patient, anatomy, collection, energy. |
| `ledger/cycle_XX_records.json` | Where the cycle's labelled records are read from. |
| `cycles/cycle_XX/candidates.csv` | The scored candidates of the cycle. |
| `cycles/cycle_XX/selection.json` | Selection fingerprint: the mix of the selection against the mix of the candidates, over energy, anatomy, patient and score decile. |
| `cycles/cycle_XX/manifest.json` | The cycle's record, and the marker that the cycle is complete (cycle 00 is the measurement of M0). |
| `checkpoints/cycle_XX/` | `last.pth`, `best.pth` and periodic snapshots, with full RNG state. |
| `validation/` | Per-record metrics: `cycle_XX_full_gamma_*.csv` at every cycle end (cycle 00 is M0), and the subsample files in between. |

## 8. Resuming

`--resume-dir` continues a run directory with the configuration stored in its
`config.yaml`. `--config` is ignored with it, and `--set`, `--strategy`, `--seed`,
`--epochs-per-cycle`, `--runs-dir` and `--dry-run` are refused; only `--n-cycles`
(to extend a run) and `--device-index` may be given. The loop
additionally refuses to continue if a record source or M0 changed on disk.

What happens to a cycle depends on what the run directory holds for it:

| On disk | On resume |
|---|---|
| `cycles/cycle_XX/manifest.json` | The cycle is complete and is never trained again. The model is restored from the checkpoint of the last complete cycle. |
| a ledger entry, the end-of-cycle evaluation in `metrics.jsonl`, and the matching `last.pth` | Training had finished but the run stopped before the cycle was marked complete. Its record is rebuilt from the log (`recovered_from_log: true`); nothing is trained. |
| a ledger entry and a `last.pth` from an earlier epoch | Training continues after that epoch, with the same selection. |
| a ledger entry only | Training starts, with the same selection. |
| nothing | The cycle is selected again. Its draws depend only on `(seed, cycle)` and the scores are cached, so the selection is the same. |

The cycle manifest, the run manifest and the ledger are written through a
temporary file and renamed, so a kill during a write leaves the previous version.

Limits of an exact resume:

- The stopping rule's memory is not saved: a `patience` cycle resumed in the
  middle starts counting again.
- A cycle resumed in the middle draws its remaining epochs with a different
  shuffle than an uninterrupted run would have.
- If the run dies between logging an epoch and saving its checkpoint, that epoch
  is trained again and appears twice in `metrics.jsonl`.

## 9. Adding a part

Every part is a class registered under a name in
[`interfaces.py`](../../src/active_learning/training_loop/interfaces.py). The
`params` block of the YAML is passed to its constructor.

| To add | Implement | Register with | Then set |
|---|---|---|---|
| a strategy | a function `(scored, n, rng, **params) -> ids` | `register_strategy` in `src/active_learning/retrospective/sampling.py` | `strategy.name` |
| a scorer | `score(candidates, context) -> candidates with a score column` | `SCORERS.register` | `scorer.name` |
| a candidate source | `draw(pool, context) -> candidates` | `CANDIDATE_SOURCES.register` | `candidates.name` |
| a label provider | `label(selected, context) -> LabelledBatch` | `LABEL_PROVIDERS.register` | `labels.name` |
| a stopping rule | `begin_cycle`, `should_stop(epoch, record)` | `STOPPING_RULES.register` | `stopping.name` |

`context` is a `CycleContext`: the cycle index, the cycle's random generator, the
run and cycle directories, the pool source, the training config, the device and
the current model.

**A model-based scorer** (true error, uncertainty) reads `context.model` and runs
inference on the candidates only.

**A Monte Carlo label provider** (labels requested from inside the loop) returns
a `LabelledBatch` whose `records` are `DirRecords`: the beamlet directories it
simulated. The data layer reads those through `DirBeamletDataset`, next to the
HDF5 records, and the seconds it reports are charged to the ledger. It may
return fewer records than requested (QA rejections); the loop trains on exactly
what `labelled_ids` names. The existing in-process labeller is
`label_batch` in `src/active_learning/oracle.py`; the provider would wrap it.
It is not implemented yet.

## 10. Smoke test

A few hundred records on small exports written with `export --limit`:

```bash
uv run python scripts/training/al_training_loop.py --device-index 0 \
    --set smoke=true --set experiment=smoke \
    --set runs_dir=/scratch/mstryja/adota_runs/paper2/al_training_loop/smoke \
    --set pool.h5_path=/scratch/mstryja/adota_pool/exports/v1_apollo_1e6_train_first200.h5 \
    --set validation_source.h5_path=/scratch/mstryja/adota_pool/exports/v1_apollo_1e6_validation_first100.h5 \
    --set validation.subsample_size=40 --set n_cycles=2 --set epochs_per_cycle=1 \
    --set scorer.params.cache_csv=null --set scorer.params.n_workers=4 \
    --set training_overrides.compile=false --set training_overrides.num_workers=2
```

Add `--set base.ids_csv=<a short id list>` to keep the epoch short.
