# S15: model description

S15 is our final sealed entry for Track 3 (sealed W-bMAE 31.59). It is a pool of **24 small causal sequence
networks**: four recipes × six seeds (12–17), all trained on the 540 public recordings. Every 5 s each network
reads the newest 5-s window of raw EEG, through hand-crafted features and learned encoders, and steps its GRU or
causal transformer by one window. It outputs a probability distribution over 17 classes of time left to the first
N2 epoch. The pool averages the 24 networks' log-probabilities and turns the averaged distribution into the single
number of seconds that minimises the expected competition metric.

This file describes what the model computes, input by input, and how it was trained. The commands that
retrain it and check the package are in `README.md`; what each component is worth is in `STUDY.md`. Code
references point to `src/task_3/` in this repository.

Contents: [1. Interface](#1-interface) · [2. One call, end to end](#2-one-call-end-to-end) ·
[3. The four recipes](#3-the-four-recipes) · [4. Inputs](#4-inputs) ·
[5. Sequence models and heads](#5-sequence-models-and-heads) ·
[6. From 24 networks to one answer](#6-from-24-networks-to-one-answer) · [7. Training](#7-training) ·
[8. Serving](#8-serving) · [9. The package](#9-the-package) · [10. Performance](#10-performance) ·
[11. Where it is in the code](#11-where-it-is-in-the-code)

## 1. Interface

- **Input of `predict(X)`:** one window, a float32 tensor of shape `(1, 4, 640)` on `meta["device"]`. The channels
  are TP9, AF7, AF8 and TP10, at 128 Hz, in microvolts, unfiltered. A window is 5 s.
- **Output:** a tensor of shape `(1,)`: the predicted seconds until the first N2 epoch, clipped to [0, 600].
- **Order and state:** windows of one recording arrive in time order. The platform runs each recording on a
  `copy.deepcopy` of the model and calls `reset_state()`. Within a recording the model keeps a state (section 8);
  nothing carries over between recordings.
- **What the model knows:** the windows of the current recording received so far and how many there were. Elapsed
  time is counted from the first window the model receives, which on the sealed set is somewhere inside the
  recording (the opening minutes are cut). No metadata, recording length or file information is used.
- **No preprocessing outside the model:** every filter, derivation and normalisation below runs inside
  `submission.py`.

## 2. One call, end to end

```
window x (4 × 640 µV)
  │  sanitise: NaN / ±Inf → 0, clamp to ±100,000 µV
  ├─► 137 hand-crafted window features ─► fixed transform, z-score, clamp ±6 ─┐
  │                                         └─► 23 relative features (each minus its first-3-min median)
  │   [EMG recipe only] 6 muscle-activity features, z-scored ─► 4 one-minute trends (minus their EMA)
  ├─► raw-window CNN (one per network) ─────────────────────────────────────► 32 numbers
  ├─► Morlet wavelet transform (shared) ─► Morlet CNN (one per network) ────► 32 numbers
  └─► 30-s ring buffer (last 6 windows) ─► context CNN (18 networks) ───────► 32 numbers

per network:  u = [ Linear(features → 48) | raw CNN 32 | context 32 | Morlet 32 | elapsed time 2 (+6) ]
              u ─► one step of a GRU (96 units) or a 2-layer causal transformer (width 64)
                ─► head B: 17 logits ─► log-probabilities

pool:         mean of the 24 log-probability vectors ─► renormalise
              ─► exact expected-W-bMAE decision with an onset prior ─► seconds in [0, 600]
```

## 3. The four recipes

All four share the input pipeline, the raw-window CNN, the Morlet encoder, the class head and the training method.
They differ in the sequence model, the 30-s context encoder and the muscle-activity inputs.

| Recipe (`scripts/train.sh` name; short name in `STUDY.md`) | Config | Sequence model | 30-s context CNN | EMG inputs | Parameters | Epochs | Learning rate |
|---|---|---|---|---|---|---|---|
| `post_aux` (`pa`) | `configs/U6_t2_post_aux_cwt_np_trim_0_5.yaml` | GRU, 96 units | – | – | 304,482 | 41 | 0.002 |
| `post_aux_ctx` (`pa+ctx`) | `configs/U18_t2_post_aux_ctx30_cwt_np_trim_0_5.yaml` | GRU, 96 units | yes | – | 521,602 | 41 | 0.002 |
| `tf_post_aux_ctx` (`tpa+ctx`) | `configs/U18_t2_tf_post_aux_ctx30_cwt_np_trim_0_5.yaml` | causal transformer, 2 layers, width 64 | yes | – | 525,890 | 60 | 0.001, warmup |
| `tf_phys_emg_post_aux_ctx` (`tpe+post+ctx`) | `configs/U20_t2_tf_phys_emg_post_aux_ctx30_cwt_np_trim_0_5.yaml` | causal transformer, 2 layers, width 64 | yes | 6 features + 4 trends | 526,370 | 51 | 0.001, warmup |

"post_aux" in every name refers to the post-onset windows used in the encoders' auxiliary loss (section 7.1).
Each recipe is trained with seeds 12, 13, 14, 15, 16 and 17: 24 networks with 11,270,064 trained parameters
in total.

Parameters per component (one network):

| Component | `post_aux` | `post_aux_ctx` | `tf_post_aux_ctx` | `tf_phys_emg_post_aux_ctx` |
|---|---|---|---|---|
| feature projection (Linear to 48) | 7,728 (160 in) | 7,728 (160 in) | 7,728 (160 in) | 8,208 (170 in) |
| raw-window CNN | 150,304 | 150,304 | 150,304 | 150,304 |
| Morlet encoder | 81,920 | 81,920 | 81,920 | 81,920 |
| 30-s context CNN | – | 207,904 | 207,904 | 207,904 |
| sequence model | 62,784 | 72,000 | 76,864 | 76,864 |
| head B (17 classes, served) | 1,649 | 1,649 | 1,105 | 1,105 |
| head A (regression, trained, not served) | 97 | 97 | 65 | 65 |
| **total** | **304,482** | **521,602** | **525,890** | **526,370** |

## 4. Inputs

### 4.1 The raw window

The window is cast to float64. NaN and ±Inf become 0, and values are clamped to ±100,000 µV, a safety bound that
real data stays far below (under 2,000 µV). Six derivations are used throughout: the four channels plus
AF7 − AF8 (horizontal eye movements) and TP9 − TP10.

### 4.2 Hand-crafted window features (137)

Computed in float64 from the window alone (`model_t1.WindowFeatures`). Each derivation is demeaned and multiplied
by a Hann window; its power spectrum is taken from a 640-point FFT, so the resolution is 0.2 Hz.

| Group | Per | Features | Count |
|---|---|---|---|
| Spectrum | each of the 6 derivations | log total power 0.3–45 Hz; for each of 7 bands (slow 0.3–1, delta 1–4, theta 4–8, alpha 8–12, sigma 12–15, beta 15–30, gamma 30–45 Hz) the log power and the power relative to the total | 6 × 15 |
| Time domain | each of the 6 derivations | standard deviation, maximum absolute value, Hjorth mobility and complexity, 90 % spectral edge frequency (0.3–45 Hz) | 6 × 5 |
| Offsets and mains | each of the 4 raw channels | mean (DC offset) of the raw window; log power within ±0.5 Hz of 50 Hz and of 60 Hz | 4 × 3 |
| Correlation | 4 channel pairs | Pearson correlation of TP9–TP10, AF7–AF8, TP9–AF7, AF8–TP10 | 4 |
| Frontal ratio | – | mean over AF7 and AF8 of log alpha − log theta | 1 |

Transform and standardisation (`T1Net.standardize`):

1. Fixed, monotone transforms: log of the standard deviation, maximum and complexity, and a signed log of the
   DC offset.
2. A z-score with means and standard deviations fitted on all pre-onset windows of the 540 training recordings
   (clean signal, before augmentation).
3. NaN → 0, then a clamp to ±6.

The result is `z`, 137 numbers per window.

### 4.3 Relative features (23)

These say how the sleeper has changed since their own stream started (`model_t2.RelFeatures`, kind `med`). The
inputs are 23 of the standardised features:

- log theta, alpha, sigma, beta and gamma power of each of the four channels (20);
- log slow and log delta power of AF7 − AF8 (2);
- the frontal alpha/theta ratio (1).

At window k each one becomes `z_k − median(z_0 … z_min(k, 35))`, where window 0 is the first window received.
The baseline is therefore the median of the first 3 minutes of the stream, frozen from then on. At the first
window all 23 are 0.

### 4.4 Muscle-activity features (6) and their trends (4): `tf_phys_emg_post_aux_ctx` only

- **Features** (`model_t2.PhysioFeatures`, group `emg`; float64; from the demeaned, Hann-windowed spectrum):
  - the log power at 45–55 Hz without 49.5–50.5 Hz (mains) for each of the four channels (4);
  - for TP9 and TP10, its log ratio to the 30–45 Hz power (2), which separates flat muscle activity from falling
    EEG.
  - Each is z-scored with statistics fitted on the training windows and clamped to ±6.
- **Trends** (`RelFeatures`, kind `ema`): for the 45–55 Hz power of TP9 and TP10 and the gamma power of TP9 and
  TP10, the value minus its exponential moving average. The half-life is 12 windows (1 min), and the average
  starts at the first window received.

### 4.5 Elapsed time (2)

With t = 5 (k + 1) seconds since the first window received:

- `min(t, 1800) / 1800`
- `log1p(t / 60) / log1p(30)`

Both reach 1 at 30 minutes. The input layer also has six columns for a 30-s phase indicator, a design that S15
does not use: their first-layer weights start at zero, the inputs are masked during training, and the weights are
exactly zero in the saved networks. So the phase plays no role. The columns remain only for the weight format.

### 4.6 Raw-window CNN (32 numbers; every network)

`model_t2.WindowCNN`, a 1-D CNN over the 640 samples of the window:

1. The window is demeaned and the 6 derivations are formed.
2. Companding `sign(x) · log1p(|x| / 10)` (10-µV scale) compresses large artifacts.
3. Stem: a convolution from 6 to 32 channels, kernel 33 (0.26 s), stride 2, then batch norm and GELU (320 steps).
4. Three residual blocks with kernel 7 and dilations 1, 2 and 4 (32 → 48 → 64 → 64 channels). Each block is two
   convolutions with batch norm and GELU plus a skip connection, followed by 2× average pooling
   (320 → 160 → 80 → 40 steps).
5. Per channel, the mean and the log-variance over time (128 numbers).
6. Dropout 0.1, Linear(128 → 32), layer norm.

### 4.7 Morlet wavelet encoder (32 numbers; every network)

`model_t2.TFEncoder` (kind `cwt`) looks at the window as a time-frequency image:

1. **Fixed transform** (no learned parameters; float32):
   - 24 complex Morlet wavelets at log-spaced frequencies from 1 to 45 Hz;
   - 3 cycles at 1 Hz rising to 7 at 45 Hz (log-linear in frequency);
   - kernels of ±3 envelope standard deviations of the lowest frequency (±184 samples), normalised so that a
     sinusoid of amplitude A gives power ≈ A².
2. Each of the 6 derivations of the demeaned window is convolved with them (zero-padded at the window's edges)
   at a stride of 8 samples. The power is averaged over 0.25 s.
3. The result is 20 time frames × 144 rows (6 derivations × 24 frequencies) of `log(power + 0.01 µV²)`.
4. **Learned encoder:**
   - batch norm over the 144 rows;
   - a kernel-3 convolution to 64 channels with batch norm and GELU;
   - two residual blocks (kernel 3, dilations 1 and 2, each followed by 2× pooling: 20 → 10 → 5 frames);
   - the mean and log-variance over time;
   - dropout 0.1, Linear(128 → 32), layer norm.

The transform is the same for all 24 networks and is computed once per call. Each network has its own encoder
after it.

### 4.8 30-s context encoder (32 numbers; 18 networks)

`model_t2.ContextCNN`. Every 5-s window above is demeaned on its own, which removes everything slower than
0.2 Hz. The context encoder instead sees the last 30 s as one continuous signal, down to 1/30 Hz:

1. **Input:** the last 6 windows including the current one (4 × 3,840 samples, oldest first).
2. **Stream start:** fewer than 6 windows exist there. The missing ones are zero and masked out of the demean and
   of the pooling.
3. Each channel is demeaned once over the real samples. Then come the 6 derivations and the same companding.
4. Stem: a convolution from 6 to 32 channels, kernel 33, stride 8 (480 steps), batch norm, GELU.
5. Four residual blocks with kernel 7 and dilations 1, 2, 4 and 8 (32 → 48 → 64 → 64 → 64 channels), each
   followed by 2× pooling: 480 → 240 → 120 → 60 → 30 steps of 1 s.
6. The mean and log-variance over the real steps only; dropout 0.1, Linear(128 → 32), layer norm.

### 4.9 The per-window input vector

The 137 features and the extra columns of the recipe are joined into one vector. Input dropout (0.1) is applied
to it, then one linear layer projects it to 48 numbers:

- the GRU recipes and `tf_post_aux_ctx`: 137 + 23 = 160 inputs;
- `tf_phys_emg_post_aux_ctx`: 137 + 6 + 23 + 4 = 170 inputs.

The vector that enters the sequence model is:

| Recipe | u = | Size |
|---|---|---|
| `post_aux` | [features 48, raw CNN 32, Morlet 32, elapsed 2, phase 6 (zero weight)] | 120 |
| the three context recipes | [features 48, raw CNN 32, context 32, Morlet 32, elapsed 2, phase 6 (zero weight)] | 152 |

## 5. Sequence models and heads

### 5.1 GRU (`post_aux`, `post_aux_ctx`)

One GRU layer with 96 units over the sequence of per-window vectors `u`. Its state carries the whole past of the
stream. The output is passed through dropout 0.3 and then to the heads.

### 5.2 Causal transformer (`tf_post_aux_ctx`, `tf_phys_emg_post_aux_ctx`)

- `Linear(152 → 64)`, then two pre-layer-norm blocks:
  - layer norm, causal multi-head self-attention, residual connection;
  - layer norm, feed-forward network (64 → 128 → 64, GELU), residual connection.
- The attention has 4 heads of width 16 and dropout 0.1 on its output projection and on the feed-forward
  output. A final layer norm and dropout 0.3 come before the heads.
- **Order in time comes only from ALiBi recency biases;** there is no positional embedding. A window d steps back
  gets the additive attention bias −slope · d, with slopes 0.5, 0.125, 0.03125 and 0 for the four heads. These are
  time scales of about 10 s, 40 s and 160 s, plus one head that weighs the whole past equally.
- Each window attends to every earlier window of the stream and to itself. In streaming, the keys and values of
  the past windows are cached.

### 5.3 Heads

- **Head B (served):** `Linear(96 or 64 → 17)`, logits over 17 classes of the remaining time
  y = min(time to N2, 600) s. The class edges are 0, 10, 20, 30, 40, 50, 60, 75, 90, 120, 150, 200, 250, 300, 400,
  500 and 600 s. The last class is "600 s or more", and the classes are finer near onset, where the metric weighs
  most.
- **Head A (trained, not served):** `600 · sigmoid(Linear(… → 1))`, a direct regression of the remaining time,
  trained with the metric's weighted L1 (section 7.4). It shapes the shared layers during training. Its weights
  are in the package, but the pool does not read it.

## 6. From 24 networks to one answer

### 6.1 Pool

Each network's head-B logits become log-probabilities (float64). The pool takes their mean over the 24 networks
with equal weights and renormalises it (`log_softmax`): a normalised geometric mean of the 24 distributions.

### 6.2 Onset prior

The decision needs a prior over the onset time T, measured from the **first delivered window**, on a grid of
0–2,400 s in 5-s steps (481 points). It is the distribution that training itself produces (section 7.2):

- every training recording is paired with every cut of 0, 5, …, 300 s that leaves at least one window before N2
  (cut 0 is always kept);
- each pair contributes onset − cut, and these values are smoothed with a Gaussian kernel of bandwidth 40 s;
- the result is normalised, a floor of 10⁻⁶ is added, and it is normalised again.

Its mean is 616 s and its median 570 s. All 24 networks store the same prior, and the pool uses it once.

### 6.3 The decision

The competition metric for one recording is a weighted mean absolute error. A window's weight depends on its
metric bin and on how many of the recording's windows fall in that bin, so it depends on the true onset. The
model therefore returns the value that minimises the **expected** metric under its own posterior
(`model_t2.decide_from_classes`). At window k, with t = 5 (k + 1) s since the first window received:

1. **Posterior over the onset.** For each grid point T ≥ t, let y(T) = T − t and c(T) be its class. The pooled
   probability of class c is spread over the grid points inside that class in proportion to the prior π:

   p(T) ∝ π(T) · q_c(T) / Z_c(T), where Z_c = Σ π(T′) over the T′ ≥ t of class c.

   Every class keeps its total probability; the prior only shapes the mass inside a class. Onsets earlier than t
   are impossible (the stream has not reached N2) and get no mass.
2. **The weight the current window would carry if T were the true onset:**

   w(T) = β_b / n_b(T) / Σ β_b′, where the sum runs over the bins b′ that are non-empty for T.

   Here β = (10, 5, 3, 1) are the bin weights of [0, 40), [40, 90), [90, 300) and [300, 600] s, b is the bin of
   min(y(T), 600), and n_b(T) is the number of windows a stream with onset T has in bin b.
3. **Answer:** the weighted median of min(y(T), 600) under the weights p(T) · w(T), clipped to [0, 600].

Nothing in this step is learned. The k-dependent tables (classes, normalisers, bin weights) are computed once per
k and cached.

### 6.4 Edge behaviour

- **First window:** all relative features are 0, the context encoder sees 5 s and the sequence models have one
  window to go on. On twelve public recordings streamed from cuts of 0, 3 and 5 minutes, the first answer was
  65–305 s.
- **Long streams:** the grid ends at 2,400 s, so after 40 minutes without N2 in one stream the answer is 0. No
  public recording comes near that: the latest onset is 1,500 s after the recording start.
- **Robustness:** the package was checked with a zeroed channel, a ±2,000 µV offset, NaN or Inf input, a 1-window
  stream, and 30- and 60-minute streams. The output stays finite and in range.

## 7. Training

Every network is trained by `python -m task_3.train_t2 --config <recipe config> --seed <seed> --fold all`. There is
no validation split: each network trains on all 540 recordings for a fixed number of epochs.

### 7.1 Data and targets

- **Recordings:** the 540 public recordings (NEMAR `nm000287` v1.0.0). Window k of a recording covers samples
  640k … 640k + 639. The windows tile [0, N2), giving 80,975 pre-onset windows.
- **Target:** the remaining time y = clip(N2 − 5 (k + 1), 0, 600) s, and its class (section 5.3).
- **Post-onset windows (training only):** each recording also contributes the 60 windows that continue its grid
  past N2 (300 s; every file ends 300 s after N2; the first of them straddles N2). They are labelled class 0
  ("onset reached").
  - They enter only the auxiliary losses of the three window encoders (raw CNN, Morlet, context), with weight 1
    per window like a pre-onset window. This gives the encoders examples of what sleep onset looks like.
  - They come after the last pre-onset window, so the causal sequence model cannot carry them into any pre-onset
    output. Heads A and B have zero weight on them.
  - Nothing after N2 is read at inference.
- **Standardisation:** the feature statistics are fitted once on the clean pre-onset windows of all 540
  recordings (section 4.2) and stay fixed during training. Augmented windows are standardised with them.

### 7.2 Cut streams

The sealed evaluation removes the opening minutes of every recording, so the model is trained on streams that
start at a random point. Each epoch, each recording draws a cut uniformly from {0, 5, …, 300 s} and is streamed
from the window at that cut. A recording whose cut would leave no window before N2 sits that epoch out.

Everything that counts from the stream start restarts at the first kept window:

- the elapsed-time inputs;
- the relative features' baselines and the EMG trends' moving averages;
- the context encoder's buffer;
- the metric weights of head A's loss.

The decision prior is the matching distribution of onset times from the first kept window (section 6.2). So the
serving code needs nothing special for a cut: it counts from the first window it receives.

### 7.3 Augmentation

Applied to the raw windows of every training batch. The parameters are drawn per recording and kept for all its
windows:

1. **Left/right swap** with probability 0.5: TP9 ↔ TP10 and AF7 ↔ AF8.
2. **Gain per channel,** log-uniform in [0.7, 1.4].
3. **White noise per channel:** its standard deviation is drawn uniformly from 0–1 µV, with fresh samples in every
   window.
4. **Channel drop:** each channel is zeroed for the whole recording with probability 0.15.

The hand-crafted features, relative features and EMG inputs are recomputed from the augmented windows, so every
input sees the same perturbed signal.

### 7.4 Loss

Each network is trained with four or five terms, normalised per batch:

- **Head B:** cross-entropy over the 17 classes on the pre-onset windows, weight 0.5.
- **Head A:** the metric-weighted L1 `Σ w · |a − y|` over the pre-onset windows, divided by the number of
  recordings and by 100. The weights w are the competition's window weights within each (cut) stream; they sum to
  1 per recording, so this term is the batch's mean W-bMAE of head A.
- **Auxiliary heads:** one per window encoder (raw CNN, Morlet and, where present, context), each a
  `Linear(32 → 17)` used only in training and not saved. Each adds a 17-class cross-entropy on its encoder's
  embedding, over the pre-onset and post-onset windows, divided by the number of pre-onset windows, with weight
  0.5. These terms make each encoder predict the remaining time from one window by itself.

### 7.5 Optimiser, schedule, weight averaging

- **Optimiser:** AdamW with weight decay 0.05 and gradient-norm clipping at 1.0.
  - GRU recipes: learning rate 0.002, constant.
  - Transformer recipes: learning rate 0.001, after a linear warmup over the first 100 optimiser steps (about
    3 epochs).
- **Batches:** 16 recordings each (34 batches per epoch), shuffled every epoch.
- **Precision:** the window encoders run under fp16 autocast with gradient scaling. The Morlet transform, the
  sequence model, the heads and the losses run in float32.
- **Fixed epochs:** 41 / 41 / 60 / 51 for the four recipes, in the order of section 3.
- **Weight averaging:** the final weights are the equal mean of the end-of-epoch weights over the last 25 % of the
  epochs (10 / 10 / 15 / 13 epochs).
- **Batch-norm refit:** the batch-norm statistics are then reset and recomputed for the averaged weights, as the
  mean over one pass of augmented cut-stream training batches.

### 7.6 Seeds, determinism, compute

- **Seeds:** the seed fixes the initialisation, the data order, the cuts, the augmentation draws and the dropout
  masks (separate generators derived from it). cuDNN runs in deterministic mode.
- **Reproducibility:** on the GPU, driver and torch build that trained S15 (an RTX 2080 SUPER, driver 580.178.04,
  torch 2.14.1+cu130), a retrain reproduces all 24 networks bit for bit (`README.md`, section 6).
- **Compute:** a network takes 3.0 / 6.6 / 9.6 / 8.8 minutes on that card, depending on the recipe. The whole
  command, including caching and packaging, takes 2 h 53 min. The context encoder recomputes its activations in
  the backward pass so that the transformer recipes fit in 8 GB.

## 8. Serving

`submission.py` builds a frozen `T2Ensemble` from `weights.pt` and `config.json` and returns a `T2EnsembleStream`
(`model_t2.py`).

- **One call** does, in order:
  1. sanitises the window;
  2. computes the 137 features and the 6 EMG features, and standardises them;
  3. updates the 23 relative features and the 4 EMG trends;
  4. appends the elapsed-time row;
  5. shifts the 30-s buffer by one window;
  6. runs the encoders and one step of every network;
  7. pools and decides.
- **Fused execution.** The 24 networks are not run one after another:
  - the raw-window CNNs are merged into one network (batch norm folded into the convolutions, the members as
    convolution groups);
  - the Morlet transform runs once, with the 24 Morlet encoders fused after it;
  - the 18 context CNNs are merged like the raw-window CNNs;
  - the sequence models run as two batched groups: 12 GRU networks (the 6 `post_aux` networks get zero weights on
    the context inputs they do not have) and 12 transformer networks.
  - The fused path equals the 24 separate networks up to float rounding. On the public test, the packaged stream
    reproduced the decisions of the unfused batch computation exactly (maximum difference 0.0 s), in full and
    with the first 300 s and 600 s cut.
- **State per recording:**
  - the window count;
  - the GRU hidden states;
  - the transformers' key/value caches, which grow by one entry per window;
  - the first-3-min feature buffer and its frozen median;
  - the EMG trends' moving averages;
  - the 30-s raw-signal buffer.

  `__deepcopy__` copies only this state and shares the frozen weights, so the platform's per-recording copy is
  cheap. `reset_state()` clears it.
- **Cost:** 9.55 ms per call on an RTX 2080 SUPER (p99 9.79 ms). The sealed evaluation of S15 took 1,072 s
  (about 18 minutes) of the 60 allowed.

## 9. The package

The upload ZIP holds three files:

- **`submission.py`:** one file containing `model_t1.py` and `model_t2.py` verbatim and a generated
  `Solver(CompetSolver)`. It imports only torch, numpy, the standard library and `benchmark_utils`.
- **`weights.pt`:** a torch state_dict loaded with `weights_only=True`, holding 11,767,124 numbers:

  | Content | Numbers |
  |---|---|
  | trained parameters of the 24 networks (heads B and A included) | 11,270,064 |
  | fixed Morlet kernels (24 networks × 48 kernels × 369 taps) | 425,088 |
  | batch-norm running statistics | 59,610 |
  | input pipeline and decision tables: feature extractor's band masks, feature and EMG standardisation, relative-feature columns, each network's input-column map, the onset grid, prior and metric-weight table, class and bin edges, a few unused placeholders | 12,362 |

- **`config.json`:** each network's input and architecture options, in pool order, and the provenance of every
  network (commit, command, seed, GPU, date).

## 10. Performance

| Measure | Value |
|---|---|
| Sealed W-bMAE macro (organisers' evaluation, opening minutes cut) | **31.59** |
| Cut-stream cross-validation of the same four recipes and seeds (five folds; mean of the fold scores with the first 3, 5, 7 and 10 minutes cut; fold models trained after the competition closed) | 33.22 |
| Single networks of each recipe, same cross-validation (mean ± sd over ten seeds) | `post_aux` 34.46 ± 0.18, `post_aux_ctx` 33.92 ± 0.13, `tf_post_aux_ctx` 34.12 ± 0.21, `tf_phys_emg_post_aux_ctx` 34.19 ± 0.15 |
| Pool against its average network | 0.97 s better |
| Decision rule (on the same pool, cross-validated) | the plain median of the pooled class distribution would be 20.3 s worse; the metric-weighted median taken only at the 17 class mid-points 1.3 s worse |
| Official evaluator on the 40 public-test recordings | 34.7180 (in-sample: these recordings are in the training set, so this is a reproducibility check, not a score) |

A constant answer of 35 s scores about 52 on cut streams of the public data. `STUDY.md` gives what each
component is worth (section 6), how the pool is built (section 8) and what a retrain on other hardware should
score (section 9.4: 31.65 ± 0.16).

## 11. Where it is in the code

| Part | Code |
|---|---|
| Window cache, targets, post-onset windows | `data.py` |
| 137 window features, standardisation, decision tables | `model_t1.py`: `WindowFeatures`, `T1Net` |
| Relative features, EMG features | `model_t2.py`: `RelFeatures`, `PhysioFeatures` |
| Raw-window CNN, Morlet encoder, context CNN | `model_t2.py`: `WindowCNN`, `TFEncoder`, `ContextCNN` |
| Network (projection, GRU or transformer, heads) | `model_t2.py`: `T2Net`, `AttnBlock`, `CausalAttention` |
| Pool, decision, fused serving, streaming state | `model_t2.py`: `T2Ensemble`, `decide_from_classes`, `FusedWindowCNN`, `FusedTFEncoder`, `T2EnsembleStream` |
| Training (cut streams, augmentation, losses, weight averaging, prior) | `train_t2.py`: `train_fold`, `TrimBatch`, `augment`, `trim_log_prior`, `refit_bn` |
| Pooling the 24 runs | `ensemble_t2.py` |
| Single-file package | `package.py` |
| Streaming replay with the platform's semantics | `stream.py` |
