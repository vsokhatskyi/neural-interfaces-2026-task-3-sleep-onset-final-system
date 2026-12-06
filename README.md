# Track 3 (Muse sleep onset): S15, training and inference

Our solution to Track 3 of the [Neural Interfaces 2026 competition](https://neural-interfaces26.github.io/index.html).
On the leaderboard we are **tcs2012**. Our final entry S15 took **second place** (sealed W-bMAE 31.59).

## The problem

A person lies down wearing a Muse S-family EEG headband with four dry electrodes: TP9 and TP10 behind the ears,
AF7 and AF8 on the forehead, sampled at 128 Hz. Every 5 s the model receives the newest 5-s window of raw signal
(4 × 640 samples, µV, unfiltered). It must predict how many seconds remain until the first epoch of N2 sleep,
the usual marker of sleep onset. Answers are clipped to [0, 600] s.

- **Causal and streaming:** the model may keep state from earlier windows of the same recording. Nothing carries
  over between recordings, and no metadata is given.
- **Metric (W-bMAE, in seconds):** the absolute errors of a recording are averaged within four bins of the true
  time left (under 40 s, 40–90 s, 90–300 s, 300 s and more). The bin means are combined with weights 10, 5, 3
  and 1, so the last 40 s before onset carry 53 % of the score. Recording scores are averaged over subjects seen
  in training and over unseen subjects, and the final score is the mean of the two.
- **Sealed evaluation:** a hidden set of recordings. Since November 16, 2026 they are streamed without their
  opening minutes, so the model does not know how long the person has been lying down.

## This repository

This repository holds the code, configs and environment that produced our final sealed entry, **S15**
(sealed W-bMAE 31.59, uploaded on 2026-11-20). One command goes from the public data release to the upload
ZIP. On the GPU, driver and torch build that trained S15, it reproduces the uploaded weights bit for bit.

- **What S15 is:** a pool of 24 small causal sequence networks: 4 recipes × 6 seeds (12–17), each trained on
  all 540 public recordings. The pool averages the networks' log-probabilities over 17 time-to-onset classes
  and outputs the time that minimises the expected competition metric.
- **Data:** the public release only (NEMAR `nm000287` v1.0.0). No external data, no pretrained weights.
- **Package:** `submission.py` (one file: model code + `Solver`), `weights.pt` (torch state_dict, 11,767,124
  numbers), `config.json`. It costs 9.55 ms per `predict` call on an RTX 2080 SUPER. The sealed run took 18 min.

Contents:

| Path | What |
|---|---|
| `scripts/setup_env.sh`, `scripts/check_env.py` | create the venv pinned to the competition's worker image, and check it |
| `scripts/train.sh` | **the one command:** cache → 24 trainings → pool → package |
| `scripts/verify.sh` | inference checks of a package (streaming = batch, robustness, official evaluator, hashes) |
| `scripts/predict.py` | inference on one recording with a package, streamed as on the platform |
| `scripts/official_replay.sh` | the organisers' own evaluator (benchopt in the worker image) on the public test |
| `scripts/check_reference.py`, `reference/S15.sha256` | SHA-256 comparison with the uploaded S15 |
| `reference/S15/` | the uploaded `submission.py` and `config.json` (the weights are in the uploaded ZIP) |
| `configs/` | the four recipe configs of S15 (+ `E02_t1_mlp.yaml`, which they reference; S15 does not use it) |
| `src/task_3/` | data, features, model, trainer, pooling, packaging, streaming replay, gates |
| `tests/` | unit tests of the parts S15 uses (`.venv/bin/python -m pytest -q`, under a minute on a CPU) |
| `STUDY.md`, `figures/` | the study: what each model and component is worth on cut streams, what the networks read, and what a retrain of S15 on other hardware should score |
| `pyproject.toml`, `uv.lock`, `env/worker-image-v3.freeze.txt` | the exact environment |

## 1. Environment

Python 3.12 and [uv](https://docs.astral.sh/uv/). Every package version equals the competition's worker image
(`lionelyneuro/neural-compet:v3`, frozen in `env/worker-image-v3.freeze.txt`; torch 2.14.1). One lock file
serves three flavours of torch:

```bash
scripts/setup_env.sh gpu     # NVIDIA GPU: CUDA 13.0 wheels if the driver is >= 580 (what trained S15), else CUDA 12.6
scripts/setup_env.sh cpu     # no GPU: CPU wheels
.venv/bin/python scripts/check_env.py      # prints ENV OK when every pin matches the image
```

`setup_env.sh` installs uv if it is missing, runs `uv sync --frozen --extra <flavour> --group dev` into
`.venv`, then runs the check. Plain `uv sync --frozen --group dev` (no extra) installs torch 2.14.1 from PyPI,
which is also the CUDA 13.0 build.

> **Do not use plain `uv run`** with a flavour installed: it re-syncs `.venv` to the no-extra flavour and
> replaces torch. The scripts call `.venv/bin/python` directly. Set `PY=...` to use another interpreter.

## 2. Data

Download the public release **NEMAR `nm000287` v1.0.0** (BIDS; 540 recordings of 203 subjects). Put it at
`data/nm000287_v1.0.0`, or point `T3_BIDS_ROOT` at it:

```bash
export T3_BIDS_ROOT=/path/to/nm000287_v1.0.0
```

What is read from it:

- `sub-*/sub-*_sessions.tsv`: one row per recording. `session_id`, `split` (500 train / 40 test, used only to
  report the public-test score) and `n2_onset` (the label).
- `sub-*/ses-*/eeg/*_task-sleeponset_eeg.eeg`: BrainVision float32, 4 channels (TP9, AF7, AF8, TP10)
  interleaved, 128 Hz. The value × 0.1 is microvolts, identical to MNE.

The recording duration, the sample count, the events and the quality-control columns are never used.

## 3. Preprocessing

There is **no preprocessing outside the model.** The networks take the raw windows as the platform delivers
them, and every filter, derivation and normalisation is inside `submission.py`. Training only needs a window
cache of the release, which `scripts/train.sh` builds on its first run (about 5 s):

```bash
.venv/bin/python -m task_3.data        # -> cache/ (T3_CACHE overrides the location)
```

| File | Content |
|---|---|
| `cache/X.npy` | (80975, 4, 640) float32 µV: every evaluation window, unfiltered, unscaled, unclipped |
| `cache/windows.parquet` | one row per window: `rec_id`, `subject_id`, `k`, `elapsed_s`, target `y`, metric bin |
| `cache/recordings.parquet` | one row per recording: subject, session, split, `n2_onset`, `n_windows`, file path |

- **Windows:** window `k` covers samples `[640k, 640k + 640)`. The windows tile `[0, n2_onset)` and an
  incomplete last window is dropped, giving `floor(n2_onset / 5)` windows per recording.
- **Target:** `y = clip(n2_onset − 5(k + 1), 0, 600)` seconds. This mirrors the organisers' harness
  (NeuralBench 0.4.0 `Interaxon2026Muse`).
- **SHA-256:** `X.npy` must equal `c85796a4…` (`reference/S15.sha256`).

The trainer adds these files to `cache/` on first use (a few minutes on a CPU). They are deterministic
functions of the release:

| File | Content | Used for |
|---|---|---|
| `feat_t1v1.npy` | 137 hand-crafted features per window (band powers, Hjorth, spectral edge, DC, mains, correlations) | network inputs; at inference the model computes them itself |
| `X_post.npy`, `windows_post.parquet`, `feat_t1v1_post.npy` | the 60 windows (300 s) after N2 of every recording, target 0 | training only: extra examples of "onset reached" for the window encoders' auxiliary loss |
| `feat_phys_v1.npy`, `feat_phys_v1_post.npy` | 25 physiology features per window (the recipe uses the 6 EMG ones) | inputs of the EMG recipe; at inference the model computes them itself |

The window features are computed by the same torch code that `submission.py` runs at inference. The
post-N2 windows never reach the sequence model or its loss, and nothing after N2 is read at test time.

## 4. Training: one command

```bash
T3_BIDS_ROOT=/path/to/nm000287_v1.0.0 scripts/train.sh
```

The steps, in order:

1. `.venv/bin/python scripts/check_env.py` checks that the venv matches the worker image.
2. `.venv/bin/python -m task_3.data` builds the window cache (skipped if it exists).
3. 24 training runs, one per network, on all 540 recordings:
   `.venv/bin/python -m task_3.train_t2 --config <recipe config> --seed <seed> --fold all --device cuda`.
4. `.venv/bin/python -m task_3.ensemble_t2 --runs <24 run dirs> --pool log --mixed-prior --splits all --out runs/pool/S15_retrain`
   pools the networks.
5. `.venv/bin/python -m task_3.package runs/pool/S15_retrain/all S15_retrain` writes the package.
6. `scripts/check_reference.py` compares the SHA-256 of the cache, the 72 member files and `weights.pt`
   with the uploaded S15.

**The 24 networks.** They are trained in this order, which is also their order in `weights.pt`:

| Recipe | Config | Model | Epochs | Min / network (2080) |
|---|---|---|---|---|
| `post_aux` | `configs/U6_t2_post_aux_cwt_np_trim_0_5.yaml` | GRU | 41 | 3.0 |
| `post_aux_ctx` | `configs/U18_t2_post_aux_ctx30_cwt_np_trim_0_5.yaml` | GRU + 30-s context CNN | 41 | 6.6 |
| `tf_post_aux_ctx` | `configs/U18_t2_tf_post_aux_ctx30_cwt_np_trim_0_5.yaml` | causal transformer + 30-s context CNN | 60 | 9.6 |
| `tf_phys_emg_post_aux_ctx` | `configs/U20_t2_tf_phys_emg_post_aux_ctx30_cwt_np_trim_0_5.yaml` | the same + EMG inputs | 51 | 8.8 |

Each recipe runs with seeds 12, 13, 14, 15, 16 and 17. Every random draw (initialisation, cut draws,
augmentation, dropout) derives from the seed, and cuDNN runs in deterministic mode.

**Outputs.**

- `runs/<exp>/<tag>_s<seed>/`: one directory per network.
  - `all/weights_b.pt`: the served head-B network.
  - `all/weights_a.pt`: head A, not served.
  - `all/norm.pt`: feature standardisation and onset prior.
  - `config_all.yaml`: the config plus provenance (commit, command, seed, GPU, date).
  - `log_all.txt`, `metrics_all.json`: the in-sample public-test score.
- `runs/pool/S15_retrain/all/`: `weights.pt`, `config.json` and the batch predictions on the public test,
  in full and without its first 300 / 600 s (used by `verify.sh`).
- `submissions/S15_retrain/`: `submission.py`, `weights.pt` and `config.json`, plus
  **`submissions/S15_retrain.zip`, the uploadable entry** (byte-reproducible: fixed timestamps).

**Options** (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `T3_BIDS_ROOT` | `data/nm000287_v1.0.0` | the release |
| `T3_CACHE`, `T3_RUNS` | `cache`, `runs` | cache and run roots |
| `OUT` | `S15_retrain` | package name |
| `DEVICE` | `cuda` | `cpu` trains on the CPU (a `post_aux` network took 2 h 22 min; the context recipes take longer) |
| `SEEDS` | `12 13 14 15 16 17` | the seeds of every recipe |
| `MEMBERS` | all 24 | an explicit subset, e.g. `"post_aux:12 tf_post_aux_ctx:12"` |
| `SKIP_TRAIN=1` | | pool and package the runs already under `T3_RUNS` |
| `MAX_EPOCHS=n` | | smoke test: n epochs per network (does **not** reproduce S15) |
| `DRY=1` | | print the commands only |

**Compute.** One RTX 2080 SUPER (8 GB) takes 2 h 53 min for the whole command. The context recipes
recompute the context encoder's activations in the backward pass (`train.ctx_ckpt`) so that they fit in 8 GB.

**How a network is trained** (the configs hold every number):

- **Loss:** cross-entropy of the 17-class head B; an auxiliary 17-class cross-entropy on each window
  encoder's embedding (which also sees the post-N2 windows); a metric-weighted L1 on a regression head A,
  which is not served.
- **Cut streams:** each epoch, every training recording starts at a cut drawn uniformly from 0–5 min in 5-s
  steps. Elapsed time, the relative features' baseline, the metric weights and the onset prior are measured
  from the first kept window. This matters because the sealed evaluation cuts the opening minutes of every
  recording.
- **Optimiser:** AdamW, learning rate 0.002 (GRU) or 0.001 with warmup (transformer), weight decay 0.05,
  16 recordings per batch, fp16 autocast in the CNNs.
- **Schedule:** a fixed number of epochs with no validation split. The final weights are the mean of the
  end-of-epoch weights over the last 25% of the epochs, then batch-norm statistics are refitted.
- **Augmentation:** a left/right channel swap, a gain per channel (0.7–1.4), up to 1 µV of white noise, and
  dropping one channel for a whole recording.

## 5. Inference

The package is the whole inference path. `submission.py` is a single file that imports only torch, numpy,
the standard library and `benchmark_utils` (the competition's base class):

- `Solver(CompetSolver).load_model(meta)` reads `weights.pt` (with `weights_only=True`) and `config.json` from
  `meta["submission_dir"]`. It returns a streaming model on `meta["device"]`.
- `model.predict(X)` takes one window, a float32 tensor of shape `(1, 4, 640)` (TP9, AF7, AF8, TP10; 128 Hz;
  µV, unfiltered). It returns a tensor of shape `(1,)`: the predicted seconds until the first N2, in [0, 600].
- `model.reset_state()` starts a new recording. The platform also runs every recording on a `copy.deepcopy`
  of the model. The state within a recording is the sequence models' state, the relative features'
  baseline, a 30-s ring buffer of raw signal and the step count. Nothing carries over between recordings.

At each window the model does the following:

1. It computes the 137 window features, the relative features, the raw-window CNN, the Morlet-wavelet CNN
   and (in 18 of the 24 networks) the 30-s context CNN.
2. It steps each network's GRU or causal transformer by one window.
3. It averages the 24 networks' class log-probabilities.
4. It combines them with the onset prior and returns the time that minimises the expected W-bMAE (a weighted
   median with the metric's bin weights).

The `predict` calls must arrive in time order. Elapsed time is counted from the first window the model
receives.

**Run it.** All of these need the competition repo once, for `benchmark_utils`:

```bash
FETCH_ONLY=1 scripts/official_replay.sh                      # git clone at the pinned commit -> cache/official/repo

# one recording of the release (or --npy for a (4, n_samples) array in uV at 128 Hz)
.venv/bin/python scripts/predict.py submissions/S15_retrain --eeg $T3_BIDS_ROOT/sub-XXX/ses-YYY/eeg/sub-XXX_ses-YYY_task-sleeponset_eeg.eeg \
    --start-s 300 --out preds.csv --device cuda

# the 40 public-test recordings (or --split all), with the platform's streaming semantics; --cut 300 drops the first 5 min
.venv/bin/python -m task_3.stream submissions/S15_retrain --split test --device cuda --out public_pred.parquet

# the organisers' own evaluator: benchopt in the worker image, offline, on CPU (needs docker)
scripts/official_replay.sh submissions/S15_retrain
```

**Check a package:** `scripts/verify.sh` (`OUT=<name>` for another package) runs the same checks S15 passed
before upload:

- **Gate 1:** one file, allowed imports only, the weights load with `weights_only=True`.
- **Gate 2:** a streaming replay with the platform's semantics (deepcopy, `reset_state`, one window per call)
  equals the batch computation of the same weights. It is checked on the public test, and on it without its
  first 300 s and 600 s.
- **Gate 4:** robustness probes: a zeroed channel, a ±2000 µV offset, NaN/Inf input, a 1-window stream, and
  30- and 60-min streams.
- **Gate 5:** the time per call.
- **Official replay:** the organisers' evaluator. It reads the raw release, so set `T3_BIDS_ROOT` (or keep the
  release at `data/nm000287_v1.0.0`); `SKIP_DOCKER=1` skips this step.
- **Hashes:** the SHA-256 comparison with the uploaded S15. The member files are compared where they were
  trained (`T3_RUNS`).

Results go to `submissions/<name>/gates.json`, `gates.log` and `official_replay.log`.

## 6. Reproducibility

- **Same hardware, bit for bit.** On an RTX 2080 SUPER with NVIDIA driver 580.178.04 and torch 2.14.1+cu130
  (`setup_env.sh gpu`), `scripts/train.sh` reproduces the uploaded S15. All 72 member files and the pooled
  `weights.pt` (SHA-256 `0b073cd0…`) are identical. The package's `submission.py` and `config.json` differ
  from the uploaded ones only in provenance text (entry name, commit, dates). Check with:

  ```bash
  .venv/bin/python scripts/check_reference.py --package submissions/S15_retrain
  diff reference/S15/submission.py submissions/S15_retrain/submission.py    # 3 lines: name and commit
  ```

- **Other hardware: a new draw of the same model.** Floating-point differences (another GPU model, the CPU)
  act like a change of seed. A retrained network differs from the 2080's as much as a network of another
  seed does, and is not systematically better or worse. So a retrain of S15 on other hardware is a fresh draw
  of its composition (four recipes × six seeds) and should be expected at **31.65 ± 0.16** (two standard
  deviations; `STUDY.md`, section 9.4).
- **Known limitation on 8 GB cards:** for a few seeds outside S15, a transformer + context recipe
  failed on the 8 GB card with `cuFFT error: CUFFT_INTERNAL_ERROR`, the same way on every rerun. S15's seeds
  12–17 train without it.
- **Provenance:** this repository is a port of our development repository at commit `019e40d` (2026-11-22).
  - `src/task_3/`, `configs/`, `pyproject.toml`, `uv.lock` and the env files are byte-identical copies.
    `src/task_3/` equals the code that built the uploaded S15 (commit `0a2f1eff`) and that reproduced it from
    scratch on 2026-11-21 (commit `97f595e`).
  - The modules carry options of experiments that S15 does not use (external data, distillation, other
    losses). They are inert unless a config sets their keys, and S15's configs do not.
  - `scripts/train.sh` is the S15 part of the development `scripts/train.sh`, with the same commands and
    member order. Two tests were pointed at S15's configs.

### Checks run on this repository

Run on 2026-11-22, before the hand-over:

| Check | Result |
|---|---|
| Venv from this `uv.lock` against the development venvs: locally (no extra) and on the RTX 2080 SUPER box (`setup_env.sh gpu`, against the venv of the Nov 21 from-scratch retrain) | identical package lists (204 packages each); `ENV OK` |
| Window cache built from the raw release (`python -m task_3.data`), plus the feature caches built on first use | `X.npy` SHA-256 equal to the reference; `feat_t1v1.npy`, `feat_t1v1_post.npy`, `X_post.npy`, `windows_post.parquet` equal to the development caches |
| Unit tests (`.venv/bin/python -m pytest -q`, CPU) | 92 passed |
| `DRY=1 scripts/train.sh` | 24 training commands, in the member order of the uploaded pool (from its `config.json`) |
| **Full retrain:** `scripts/train.sh` in a fresh copy of this repository on the RTX 2080 SUPER (driver 580.178.04, torch 2.14.1+cu130) | rc 0 after 2 h 52 min: environment check, cache, 24 trainings, pooling and packaging. **74 of 74 reference files bit-identical:** `X.npy`, the 72 member files of the 24 networks, and the pooled `weights.pt` (SHA-256 `0b073cd0…`). `submission.py` differs from the uploaded one in 3 lines (entry name, commit stamp); `config.json` differs in provenance only. `scripts/verify.sh` on this package (CPU): gates 1, 2, 4, 5 pass; streaming = batch exactly (34.718 / 28.776 / 31.480 in full / without 300 s / without 600 s). **Official replay: 34.7180 = the uploaded S15's** |
| Re-pooling the uploaded S15's 24 member runs: `SKIP_TRAIN=1 DEVICE=cpu scripts/train.sh` | `weights.pt` SHA-256 `0b073cd0…` equal (74 of 74 reference files). `submission.py` differs from the uploaded one in 3 lines (entry name, commit stamp); `config.json` in provenance only |
| `scripts/verify.sh` on that package (CPU) | gates 1, 2, 4, 5 pass. Streaming = batch exactly (max difference 0.0 s) on the public test (5,869 windows; 34.718) and on it without its first 300 s (3,565; 28.776) and 600 s (1,813; 31.480). Its stream equals the uploaded S15's (max difference 0.0). **Official replay: 34.7180 = the uploaded S15's** |
| `scripts/predict.py` on two public-test recordings (full stream; stream from 300 s) | equal to the platform-semantics stream of the same package (max difference 0.0) |
| CPU smoke test: `DEVICE=cpu MAX_EPOCHS=1 MEMBERS="post_aux:12 tf_phys_emg_post_aux_ctx:12" scripts/train.sh` | trains, pools and packages end to end (rc 0; one epoch of the transformer + context + EMG network takes 13 min on a CPU) |

## License

The code, configs, scripts and documentation in this repository are released under the
[Apache License 2.0](LICENSE). Copyright 2026 Volodymyr Sokhatskyi.

- **Data:** the public release (NEMAR `nm000287`) is not part of this repository and is not covered by this
  license; see its NEMAR page for its terms.
- **Fonts:** `poster/poster.pdf` embeds subsets of the Inter and Space Grotesk fonts, which are under the
  SIL Open Font License 1.1.
