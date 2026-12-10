# Predicting time to sleep onset from a 4-channel consumer EEG headband: what works, and why

## Summary

A causal model reads a 4-channel consumer EEG headband in 5-s windows and predicts the time left until the first
N2 epoch, under a metric that weighs the last 40 s before onset most.

- **Where the stream starts mattered more than any model.** When the organisers cut the opening minutes of every
  test recording, the best model trained on full streams went from 35.97 s (cross-validation) to 42.88 s on cut
  streams, although a constant guess does better on them (62 → 52 s), and to 52.31 s on the sealed set, the level
  of a constant guess. Over 30 recipes, the full-stream score does not predict the cut-stream score (rank
  correlation −0.25); models that attend over the whole stream lost the most on average. Training on streams cut
  at random points is worth 14 s to a single network (section 6.1). Every recipe retrained this way scores
  33.8–35.0 s, and four sequence-model families trained this way are within 0.6 s of one another (section 6.2).
- **What a single network needs** (one recipe, three seeds per change): learned encoders of the raw window, a
  convolutional network and a Morlet-wavelet encoder (5.3 s together); augmentation (6.1 s, most of it from
  zeroing a random channel for whole recordings: 3.8 s); an auxiliary loss on each window's embedding (1.3 s);
  weight averaging (1.8 s for one network, 0.4 s in a pool of three). More training subjects help at about 1.4 s
  per doubling, and the curve has not flattened at 203 subjects. A single network does not need the 160
  hand-crafted features it started from: removing them makes the two GRU recipes 0.24–0.56 s better over five
  seeds (not the transformer). A pool of featureless networks is no better than one of feature networks, but a
  pool that mixes both kinds beats a feature-only pool of the same size: by 0.08–0.16 s on the seeds that
  prompted the comparison, by about 0.06–0.07 s on independent seeds. It is the only gain found after the final
  composition was fixed (section 6.3).
- **What the networks read** (section 6.4). The two electrodes behind the ears carry the EEG: without them a
  network is barely better than a constant, while the forehead pair adds 0.8 s. The networks read the balance
  between frequency bands, not the amplitude. More slow power, or less fast power, moves predictions toward
  sleep onset. Doubling the 16–30 Hz band alone costs 31–41 s, doubling the whole signal 3.5 s. Noise up to the
  training level is harmless; 5 µV costs 13.5–16 s. Stronger augmentation costs 0.5 s on clean data and saves
  2–4 s under heavy noise, a gain error or lost electrodes (three seeds), and 13 s under a tilt of the spectrum
  (one seed).
- **The decision rule is worth more than any network change.** Turning the predicted distribution into the
  answer that minimises the expected metric (a metric-weighted median over onset times) beats a plain median by
  about 20 s, and the same weighted median taken only at the 17 class mid-points by 1.3 s. A model judged by its
  posterior's median would look worse than a constant (section 8.1). The same network trained as a plain
  regression is worse than a constant too (80 s with MSE, 68 s with MAE, against 52 s; 77 s and 67 s with twice
  the epochs); trained on the metric's weighted L1 it scores 36.2 s, 1.9 s behind the class head with the exact
  decision, about 1.6 s of it because the 17-class losses also train the shared layers.
- **Pooling.** The final 24-network pool is 0.97 s better than its average network. Mixing recipes beats more
  seeds of one recipe, and returns shrink fast: cut-stream CV = 33.17 + 0.18 / seeds for four recipes
  (section 8.1).
- **Single-network gains often vanish in the pool.** Three training settings that improved every network made
  the pool worse: they made the networks more alike, and the lost diversity cancelled 70–160 % of their gain. A
  narrower training-cut range did the opposite (no better alone, 0.30 s better pooled). Screen changes on pools,
  not on single networks (section 8.2).
- **Where the error remains.** Streams that start more than 5 minutes before onset (65 % of them) score 34–41 s
  per recording, those closer 15–27 s. How well the models tell "5 minutes or more" from "less" has stayed at an
  AUC of 0.85–0.87 since the wavelet encoder, whatever was added; a night's error is barely a property of the
  sleeper (r = 0.18 across nights of the same person).
- **The final entry** (24 networks, four recipes) scores 33.22 s on cut-stream cross-validation and 31.59 s on
  the sealed set. Across the entries trained on cut streams in section 9, the sealed score was 0.95–0.96 times the
  cut-stream cross-validation. Retrained from scratch on the same GPU model, the entry is bit-identical; on other
  hardware a retrain is a new draw of its seeds, expected at 31.65 ± 0.16 s (section 9.4). The five best entries
  of the final board lie within 0.11 s of one another, inside that noise (section 9.5).

## 1. The task

A person lies down wearing a Muse S-family headband (four dry electrodes: TP9 and TP10 behind the ears, AF7 and
AF8 on the forehead; 128 Hz). Every 5 s the model receives the latest 5-s window of raw signal (4 × 640 samples, in
microvolts, unfiltered) and must say how many seconds remain until the first epoch of stage N2 sleep, the
conventional marker of sleep onset. Predictions are clipped to [0, 600] s, so "10 minutes or more" is one answer.

The model runs causally: it may keep state from earlier windows of the same night (elapsed time, a recurrent
state, past windows), but nothing carries over between nights and no metadata is given. This is Track 3 of the
Neural Interfaces 2026 competition; the evaluation runs on a hidden ("sealed") set of recordings.

**Metric.** For each recording, the absolute errors are averaged within four bins of the true remaining time
(under 40 s, 40–90 s, 90–300 s, 300 s and more) and the bin means are combined with weights 10, 5, 3 and 1 (W-bMAE,
in seconds). Recording scores are averaged separately over subjects seen in training and unseen subjects, and the
final score is the mean of the two. The weights put 53 % of the score on the last 40 s before onset, so a model
must be precise near onset and may be rough far from it. A constant 35 s scores 62 on full streams of the 540
public recordings, and 52 on streams without their opening minutes (next paragraph, section 3).

**The protocol changed once, and that change shapes this report.** Until November 16, 2026, each sealed
recording was streamed from its start. On November 16 the organisers removed "the opening minutes" of every
sealed recording (the length is not published) and rescored all entries. Our network entries, which had learned
"the first minutes of a stream are far from onset", lost 11–17 s overnight (the feature-model entry 6 s), and all
of them fell to the level of a constant. Everything after that date was trained on streams that start at a random
point (section 4.1).

## 2. Data

- **Public release:** NEMAR `nm000287` v1.0.0: 540 at-home EEG recordings of 203 participants (1–5 each),
  157 h of signal, 80,975 evaluation windows (all windows before N2). One label per recording: the time of the
  first N2 epoch (60–1500 s after the recording start, median 690 s). No hypnogram.
- **Signal:** no filter, DC offsets and drifts present; the ear channels are about twice as noisy as the
  forehead ones; 3–5 % of windows exceed 500 µV.
- **Post-onset windows:** the 300 s after N2 exist in the training files. Some models use the first 60 of these
  windows as extra examples of "onset reached" for an auxiliary loss of the window encoders, never for the
  sequence model and never at test time.
- No external data and no pretrained weights are in any submitted model (two attempts are reported in section 7).

## 3. How models are evaluated here

- **Folds.** Five folds over subjects (fixed seed). Each fold's test set holds recordings of subjects unseen in
  its training set and held-out nights of seen subjects, so both halves of the metric are estimated.
- **CV (full streams).** Every test recording streamed from its start: the task as first published.
- **tCV (cut streams).** Every test recording streamed without its first 3, 5, 7 and 10 minutes (a recording
  with nothing left before N2 at a cut drops out at that cut); elapsed time, every baseline and the decision
  restart at the first delivered window. tCV is the mean of the fold scores over the four cuts. On the four
  entries trained on cut streams in section 9 the sealed score was 0.95–0.96 × tCV (section 9), so tCV is the main number of this report.
- **Uncertainty.** Every number for a model is a mean over training seeds with its seed standard deviation where
  three or more seeds exist. Differences are paired (same folds, same seeds where possible) and given with the
  number of folds that favour them and a 95 % interval from a bootstrap over subjects (all of a subject's nights
  resampled together, 2000 resamples), combined with the seed spread for single-network comparisons.
  With 540 recordings the subject sampling alone gives one network's tCV an interval of about ±1.4 s and a paired
  difference between two networks about ±0.6 s; seed noise adds 0.07–0.21 s per network.
- **Public test.** The organisers' 40-recording test split is reported as a sanity check only; it is a hard,
  small set (a 40-recording mean has a standard error of about 4 s).

## 4. Models

### 4.1 Two model lines

- **T1, a feature model with explicit evidence accumulation.** A small MLP maps each window's 137 hand-crafted
  features (band powers, Hjorth parameters, spectral edge, DC level, mains power and inter-channel correlations of
  the four channels and two derivations) to a distribution over 17 classes of remaining time. Successive windows
  are combined by Bayes' rule over the absolute onset time, with a tempered likelihood and a prior over onsets.
- **T2, a causal sequence network** (all later models). Per window it encodes:
  1. the 137 features, standardised (a linear projection);
  2. 23 *sleeper-relative* features: log band powers minus their median over the stream's first 3 minutes
     (causal: before 3 min, the median of the windows seen so far);
  3. a raw-window CNN (6 derivations, sign-log companding, a strided stem and three dilated residual blocks; 32-d);
  4. a Morlet-wavelet CNN (24 wavelets, 1–45 Hz, log power at 0.25-s steps, a 1-D CNN; 32-d);
  5. optionally a 30-s context CNN over the last six windows as one raw signal (masked before the first window);
  6. elapsed time since the first delivered window (two scalings);
  7. optionally muscle-activity features (45–55 Hz power without the mains line, and its ratio to 30–45 Hz).

  A sequence model integrates the windows: a one-layer GRU (96 units) or a two-layer causal transformer (64-d, four
  heads, relative position biases, a key-value cache for streaming). The head gives probabilities over 17 classes
  of remaining time (edges 0, 10, 20, 30, 40, 50, 60, 75, 90, 120, 150, 200, 250, 300, 400, 500, 600 s).
- **The decision.** The class distribution and a prior over the onset time give a posterior over the onset: each
  class's probability is spread over the onset times inside it in proportion to the prior (every class keeps its
  total, so the prior only shapes a class from the inside), and only onsets not yet reached count. The prediction
  is the value that minimises the expected W-bMAE under that posterior: the median of the remaining time with each
  onset time weighted by its probability and by the weight the current window would carry if that onset were the
  truth (section 8.1). It is exact, not learned, and the same for every network and pool.
- **Training.** Cross-entropy of the class head, an auxiliary cross-entropy on each window encoder's embedding,
  and a metric-weighted L1 on a second (regression) head that is not used at test time. AdamW, fixed epochs, the
  mean of the end-of-epoch weights over the last quarter of training, augmentation per recording (left/right
  swap, a gain per channel, white noise, dropping a channel for the whole recording).
- **Cut streams (from November 16).** In every epoch each training recording starts at a cut drawn uniformly from
  a declared range (0–5 or 0–15 min, 5-s steps); elapsed time, the relative features' baseline and the decision
  prior are measured from the first kept window.
- **Pools.** Networks are combined by averaging their log-probabilities (a geometric mean of the distributions),
  followed by one decision. A *recipe* is a set of inputs and a sequence model; a pool mixes recipes and seeds.

### 4.2 The final composition

Four recipes, all trained on cuts of 0–5 min, with the post-onset windows in the encoders' auxiliary loss:

| Short name | Sequence model | Inputs beyond items 1–4 and 6 |
|---|---|---|
| `pa` | GRU | none |
| `pa+ctx` | GRU | 30-s context CNN |
| `tpa+ctx` | transformer | 30-s context CNN |
| `tpe+post+ctx` | transformer | 30-s context CNN, muscle-activity features |

The final entry pools six seeds of each (24 networks, 11.8 million weights, 9.6 ms per call on an RTX 2080 SUPER).

**Names.** In the recipe names `pa` stands for the post-onset windows in the auxiliary loss (configuration name
`post_aux`), a leading `t` for the transformer in place of the GRU, `pe` for the muscle-activity features
(`phys_emg`) and `ctx` for the 30-s context encoder; `tpe+post+ctx` writes its post-onset windows out as `+post`.
`no_feat` (sections 6.1, 6.4) is `pa` without the hand-crafted features (items 1 and 2). S-numbers are our
competition entries (section 9 lists a selection). The E05 recipe is the GRU over the features with the raw CNN,
the relative features and augmentation, trained on full streams (section 5.2).

## 5. Individual models

### 5.1 Baselines

W-bMAE macro, seconds; CV = full streams:

| Baseline | CV | Cut of 3 / 5 / 7 / 10 min | tCV |
|---|---|---|---|
| constant 35 s | 61.94 | 55.21 / 51.84 / 50.27 / 50.05 | 51.85 |
| the onset prior alone (no EEG; the exact decision with the training cuts' prior) | 60.67 | 55.42 / 52.93 / 52.07 / 51.39 | 52.95 |
| T1 feature model (seed 0) | 47.01 | 50.82 / 50.09 / 52.85 / 51.71 | 51.37 |

The prior alone is no better than a constant: without evidence, the decision hedges towards "far from onset"
and scores 57 on streams that start less than a minute before N2, where the constant scores 19. Every number
below should be read against about 52 on cut streams.

### 5.2 Every model family on full and cut streams

The project made 465 cross-validated runs (38 experiments; 87 of them trained for this report after the
competition closed). Before November 16 every model was trained and evaluated on full streams. For this report
the fold networks of 78 of those runs (30 recipes) were rescored on cut streams, without retraining, after
checking that each run reproduces its stored CV exactly: all 78 do.

| Trained on full streams (seeds) | CV, full streams | tCV, cut streams | Change |
|---|---|---|---|
| *Reference:* constant 35 s | 61.94 | 51.85 | −10.09 |
| GRU over the 137 features (3) | 43.37 | 41.62 | −1.75 |
| + raw-window CNN (3) | 41.48 | 40.96 | −0.52 |
| temporal CNN in place of the GRU (1) | 39.82 | 39.45 | −0.36 |
| + relative features, augmentation (the E05 recipe; 3) | 39.24 | 42.30 | +3.06 |
| + post-onset windows in the auxiliary loss (3) | 39.43 | 46.50 | +7.07 |
| E05 recipe, fixed epochs + weight averaging (3) | 38.16 | 46.76 | +8.60 |
| the same without the 30-s phase input (3) | 39.19 | 45.89 | +6.70 |
| + Morlet encoder (the S6 family's best recipe; 3) | 36.84 | 42.93 | +6.09 |
| + Morlet encoder, post-onset windows (3) | 36.85 | 47.72 | +10.87 |
| Morlet encoder in place of the raw CNN (1) | 38.42 | 70.38 | +31.96 |
| transformer, E05 inputs (3) | 39.62 | 50.55 | +10.93 |
| transformer, weight averaging (3) | 38.25 | 53.31 | +15.06 |
| transformer + muscle features, weight averaging (3) | 38.97 | 67.99 | +29.03 |
| GRU + attention (1) | 40.05 | 66.37 | +26.32 |
| *For comparison, trained on cut streams of 0–5 min:* `pa` (3) | 38.53 | 34.31 | −4.22 |
| `pa+ctx` (3) | 38.13 | 33.85 | −4.28 |

- **The full-stream score does not predict the cut-stream score.** Over the 30 recipes the rank correlation between
  CV and tCV is −0.25 (p 0.19): if anything, the better a model was on full streams, the more it lost. The S6
  pool, the best full-stream entry (18 networks, CV 35.97), scores tCV 42.88 on cut streams, about as well as the
  plain GRU over the features (41.62).
- **It fails at the start of the stream and recovers later.** With 1–3 minutes left to N2 at the first window, the
  S6 pool scores 58–63 per recording, worse than a constant 35 s (24–32). With more than 10 minutes left it scores
  37.6–37.8, *better* than the pools retrained on cut streams (40.4–41.3; section 5.3). Its AUC for "N2 is 5
  minutes or more away" is 0.68 in the first minute after the cut and 0.86 after ten minutes, as high as the
  retrained pools. Its probabilities are poorly calibrated on cut streams (expected calibration error 0.144
  against 0.024–0.039 for the retrained networks).
- **What a model loses depends on how much it learned about the stream's start.** Cut streams are easier: a
  constant scores 10 s better on them, so a change near zero is already a loss against the constant. The early
  models (early stopping, no augmentation, features or a raw CNN) lose nothing in absolute terms and 8–10 s
  against the constant. The models trained longer, with augmentation, weight averaging and richer encoders, lose
  3–13 s (the Morlet encoder in place of the raw CNN 32 s, one seed). Models that attend over the whole stream
  (transformer, GRU + attention) lose 9–29 s. The temporal CNN, which only sees a fixed window of the past, loses
  nothing. This ordering fits one explanation: the more capacity a model has to learn "the first minutes of a
  stream are far from N2", the more it is hurt when the first minutes are cut. It is an interpretation, not a
  measured cause.
- **The 30-s phase input helps on full streams and hurts on cut ones.** Without it the recipe is 1.0 s worse on
  full streams (39.19 against 38.16) and 0.9 s better on cut streams (45.89 against 46.76): a cut moves the phase,
  so the input misleads.
- **On cut streams, which they never met in training, the seeds disagree.** The seed sd of a full-stream recipe
  on cut streams is 0.2–7.6 s, against 0.1–0.2 s for most recipes retrained on cut streams.
- **Retraining on cut streams is worth more than every architecture change combined.** Every retrained recipe scores
  33.8–35.0 tCV, at least 4.4 s better than the best full-stream model on cut streams (39.45, one seed). On full
  streams a retrained network is only 0.4 s worse than its twin trained there (section 6.1).

![Macro score by cut length](figures/fig1_cut_curves.png)

*Figure 1. Macro W-bMAE by the minutes removed from the start of every test recording (five folds; the grey band is the four cuts that tCV averages). The S6 family, trained on full streams, is the best model at cut 0 and loses its lead as soon as the stream is cut; a single network trained on cut streams is 6–16 s better from a 3-minute cut on.*

### 5.3 How the models trained on cut streams behave

The four recipes of the final composition (each the average of seeds 0–2), S11's pool of twelve and the final
24-network pool, next to models trained on full streams.

**Per cut.** Every model trained on cut streams is worst on full streams (37–39) and best at a 15-min cut (29–30):
the streams that start late are the ones where N2 is near, and those are easier. Between 3 and 10 minutes the
scores stay within about 2 s, for single networks and pools alike. Seen and unseen subjects differ by at most 0.7 s.

**By the time left to N2 at the first delivered window** (mean recording score at the tCV cuts):

| Time left (min) | ≤ 1 | 1–2 | 2–3 | 3–5 | 5–7.5 | 7.5–10 | 10–15 | > 15 |
|---|---|---|---|---|---|---|---|---|
| share of streams | 6 % | 7 % | 8 % | 14 % | 16 % | 13 % | 23 % | 13 % |
| constant 35 s | 19.3 | 24.3 | 32.3 | 39.6 | 57.4 | 61.5 | 65.6 | 67.9 |
| E05 recipe, trained on full streams | 23.5 | 46.6 | 53.9 | 42.8 | 40.5 | 42.7 | 43.0 | 43.8 |
| S6 pool (18), trained on full streams | 23.2 | 58.1 | 63.4 | 51.4 | 42.0 | 40.6 | 37.8 | 37.6 |
| `pa` (GRU) | 13.7 | 23.0 | 25.9 | 29.0 | 37.1 | 40.1 | 41.0 | 41.3 |
| `pa+ctx` (GRU) | 13.9 | 22.6 | 26.1 | 28.2 | 36.0 | 39.1 | 40.9 | 41.0 |
| `tpa+ctx` (transformer) | 17.6 | 26.5 | 28.2 | 28.0 | 33.0 | 37.7 | 41.3 | 42.4 |
| `tpe+post+ctx` (transformer) | 18.7 | 26.5 | 29.2 | 27.7 | 32.8 | 37.7 | 41.2 | 42.7 |
| final pool (24) | 14.8 | 23.1 | 25.9 | 27.1 | 33.6 | 37.8 | 40.7 | 41.3 |

- **The models trained on full streams fail exactly where the cut hurts:** with 1–3 minutes left they score
  47–63, worse than the constant, because they learned that the first minutes of a stream are far from N2. Far from
  onset the S6 pool is the best model in the table (section 5.2).
- **The GRU and the transformer err in different places.** The GRU recipes are 3.5–5 s better when N2 comes within
  two minutes of the first window; the transformer recipes are 3–4 s better with 5–7.5 minutes left. The pool
  stays close to the better family in each column, which is why mixing recipes beats more seeds of one (section 8.1).
- **Most of the remaining error is far from onset.** Streams with more than 5 minutes left (65 % of them) score
  34–41; those with less score 15–27.

![Score by time left to N2](figures/fig3_time_left.png)

*Figure 2. Mean recording score by the time from the first delivered window to N2 (tCV cuts). Full-stream training fails when N2 comes 1–5 minutes into the stream; far from onset it is slightly better.*

**Discrimination.** The area under the ROC curve for "N2 is 5 minutes or more away" is 0.853–0.855 for every
single recipe and 0.860–0.861 for the pools; for "less than 90 s away" 0.941–0.943 and 0.945. The models trained on
full streams reach only 0.81–0.82 and 0.90–0.93 on cut streams. The first minute after the stream starts is the
hardest (0.81 for "5 minutes or more"; the S6 pool 0.68); from five minutes on the networks reach 0.85.

**Calibration.** The expected calibration error of both probabilities is 0.012–0.039 (pools 0.012–0.027). The
pool's P(less than 90 s) is slightly overconfident in the middle (a predicted 0.55 comes true 49 % of the time,
0.65 57 %); its P(5 minutes or more) is slightly underconfident at the bottom (0.03 → 6 %).

**Nights of the same person.** Over 436 nights of 141 subjects with at least two nights, a night's score
correlates only weakly with the mean of the same person's other nights (Pearson 0.18, Spearman 0.23, 5-min cut).
The errors are mostly a property of the night, not of the sleeper.

## 6. What each component is worth

### 6.1 Component ablation of one recipe

The base is `pa` (GRU; items 1–4 and 6 of section 4.1; post-onset windows in the auxiliary loss; trained on cuts
of 0–5 min), the cheapest recipe of the final pool. Eleven cross-validated seeds (the ten of section 8.1 and one
more) put it at tCV 34.44 ± 0.17. Each arm changes one thing and is trained with seeds 0–2; d is the arm minus the
base on the same seeds (negative = the component hurts), with a 95 % interval that combines the subject bootstrap
and the seed spread. "Pool d" compares the arm's 3-seed pool with the base's (33.84): does the effect survive
averaging over seeds? Five arms come from earlier experiments on the same code path (the trainer reproduces a
network bit for bit across those dates).

| Component removed or replaced | d (single) | 95 % interval | Folds better | Pool d |
|---|---|---|---|---|
| **Training regime** | | | | |
| trained on full streams (no cuts) | +13.93 | [+10.6, +17.2] | 0/5 | +13.10 |
| no augmentation | +6.13 | [+4.7, +7.6] | 0/5 | +4.72 |
| no weight averaging (last epoch's weights) | +1.78 | [+1.0, +2.5] | 0/5 | +0.39 |
| no auxiliary cross-entropy on the window encoders | +1.35 | [+0.7, +2.0] | 0/5 | +1.10 |
| no post-onset windows in that loss | +0.24 | [−0.1, +0.6] | 1/5 | +0.32 |
| cuts of 0–15 min instead of 0–5 | −0.16 | [−0.6, +0.3] | 3/5 | −0.00 |
| **Window encoders** | | | | |
| features only (no raw CNN, no Morlet encoder) | +5.34 | [+4.2, +6.5] | 0/5 | +5.02 |
| no raw-window CNN | +2.04 | [+1.0, +3.1] | 0/5 | +1.89 |
| no Morlet encoder | +1.05 | [+0.5, +1.6] | 0/5 | +1.04 |
| band powers in place of the Morlet encoder | +0.50 | [+0.2, +0.8] | 0/5 | +0.44 |
| STFT in place of the Morlet encoder | +0.42 | [+0.1, +0.7] | 0/5 | +0.39 |
| no sleeper-relative features | −0.00 | [−0.3, +0.3] | 3/5 | +0.05 |
| **no hand-crafted features at all** (the 137 + the 23 relative ones) | **−0.49** | [−0.98, +0.00] | 4/5 | **−0.32** |
| **Context and time** | | | | |
| 30-s context encoder added | −0.46 | [−0.8, −0.2] | 5/5 | −0.38 |
| elapsed time masked | +0.20 | [−0.0, +0.4] | 2/5 | +0.19 |
| transformer in place of the GRU | +0.16 | [−0.4, +0.8] | 2/5 | +0.24 |

What the table says:

- **The regime matters more than any architecture choice.** Trained on full streams, the same network is 0.4 s
  *better* on full streams and 14 s worse on cut ones (20 s at a 15-min cut): it learns that a stream's first minutes
  are far from N2. Augmentation (a gain per channel, noise, swapping left and right, dropping a channel) is worth
  6 s; without it the network overfits and its errors move from far-from-onset windows (bin 3: −30 s) to the
  near-onset ones that the metric weights most (bins 0–2: +5 / +8 / +15 s).
- **The learned window encoders carry the model.** Without both, a GRU over the hand-crafted features loses 5.3 s.
  Removing either one alone costs less than half of that (raw CNN 2.0, Morlet 1.05): each can partly stand in for
  the other. Among time-frequency encoders the Morlet wavelets (log-spaced, 3 → 7 cycles) beat a short-time Fourier
  transform and band-power sequences by 0.4–0.5 s.
- **A single network does not need the hand-crafted features, and may be better without them.** Next to the two
  learned encoders, removing the 137 window features and the 23 sleeper-relative ones made `pa` 0.49 s better on
  all three seeds (d = −0.40, −0.44, −0.63) and at every cut. The relative features alone are worth nothing either
  way. This is the only removal that improves on the base, and the gain survives pooling over seeds. Section 6.3
  tests whether it holds for the other recipes, and finds that in a pool of recipes the feature networks are worth
  keeping next to featureless ones.
- **Weight averaging and pooling do much the same job.** Averaging the weights of the last quarter of the epochs is
  worth 1.8 s to a single network, but only 0.4 s to a pool of three seeds. Both average out one network's noise.
- **Small or not measurable on one recipe:** the post-onset windows in the auxiliary loss, elapsed time, the
  training-cut range and the choice of sequence model. Their intervals include zero. The cut range and the second
  sequence model matter in the pool of several recipes instead (sections 5.3, 8.1 and 8.2).

**A wider ablation** (three seeds per arm, as above): the four
augmentations one at a time, the amount of training data, and each learned encoder alone without the hand-crafted
features (against `no_feat`, `pa` without them).

| Change | Against | d (single) | 95 % interval | Folds better | Pool d |
|---|---|---|---|---|---|
| **Augmentation, one part removed** (the other three kept) | `pa` | | | | |
| no channel drop (each channel zeroed for a recording with p = 0.15) | | **+3.76** | [+2.5, +5.1] | 0/5 | +2.83 |
| no left/right swap | | +0.47 | [+0.2, +0.8] | 1/5 | +0.45 |
| no white noise (up to 1 µV) | | +0.28 | [−0.2, +0.7] | 2/5 | +0.14 |
| no per-channel gain (0.7–1.4) | | +0.22 | [−0.1, +0.6] | 1/5 | +0.16 |
| all four removed (from the table above) | | +6.13 | [+4.7, +7.6] | 0/5 | +4.72 |
| **Training subjects** (the recipe's passes over fewer subjects) | `pa` | | | | |
| 75 % | | +0.53 | [+0.2, +0.8] | 1/5 | +0.23 |
| 50 % | | +1.74 | [+0.9, +2.6] | 0/5 | +0.97 |
| 25 % | | +2.75 | [+1.8, +3.7] | 0/5 | +1.79 |
| **Without the hand-crafted features, one encoder only** | `no_feat` | | | | |
| raw-window CNN alone | | +1.44 | [+0.8, +2.1] | 0/5 | +1.48 |
| Morlet encoder alone | | +1.19 | [+0.6, +1.8] | 0/5 | +1.28 |

- **Channel drop is most of the augmentation's value.** Alone it is worth 3.8 of the 6.1 s; the swap adds 0.5 s,
  noise and gain 0.2–0.3 s each, and their intervals include zero. The four costs add up to 4.7 s, less than the
  6.1 s of removing all four: the parts partly stand in for one another. The release has no flat or missing
  channels, so channel drop does not prepare the network for a failure it will meet; it
  acts as a regulariser that stops it from leaning on one channel or one derivation. Why that is worth this much
  was not measured. (Section 6.4 shows the side effect: zeroing one channel at test time then costs a trained
  network only 0.5–1.2 s.)
- **More subjects keep helping, at about 1.4 s per doubling** (37.06 / 36.05 / 34.84 / 34.31 at 25 / 50 / 75 /
  100 %; 1.8 s per doubling over the upper three points). On full streams the same curve had been 2.6 s per doubling.
  The curve has not flattened at 203 subjects: more nights from more people is the most reliable lever left.
  Pooling three seeds recovers a third of the loss at 25 % (+1.79 against +2.75): with less data each network is
  noisier, and part of the loss is that noise.
- **Without the hand-crafted features both learned encoders are needed.** Either one alone loses 1.2–1.4 s against
  the pair, slightly more than removing the Morlet encoder costs the recipe with features (1.05 s); the features made
  up for a missing encoder only partly.

![Component ablation of one recipe](figures/fig2_ablation.png)

*Figure 3. Each component's worth to one network on cut streams: tCV change against the base recipe, three seeds, 95 % interval (subject bootstrap combined with the seed spread); right = worse.*

### 6.2 Sequence-model families under one regime

Four sequence models, each trained the same way (cut streams of 0–5 min,
post-onset windows in the auxiliary loss, raw CNN + Morlet encoder + hand-crafted features, 30-s context encoder),
three seeds each. d is against the GRU, with its 95 % interval; folds = folds on which the family is better.

| Family | tCV (3 seeds) | d against the GRU | 95 % interval | Folds | Full streams | As a fifth pool member |
|---|---|---|---|---|---|---|
| GRU (`pa+ctx`) | 33.85 ± 0.08 | – | – | – | 38.13 | (member) |
| causal transformer (`tpa+ctx`) | 34.12 ± 0.15 | +0.27 | [−0.27, +0.80] | 1/5 | 38.00 | (member) |
| temporal CNN | 34.32 ± 0.22 | +0.47 | [−0.13, +1.07] | 2/5 | 37.94 | −0.02 |
| GRU + attention over its past states | 34.41 ± 0.11 | +0.56 | [+0.18, +0.95] | 0/5 | 38.34 | +0.05 |

("As a fifth pool member": the one-seed quartet with the family's network of the same seed added, minus the
quartet, mean over the three seeds.)

- **Trained on cut streams, the families are within 0.6 s of each other.** The GRU is best; only GRU + attention is
  clearly worse. On full streams the order is different (the temporal CNN best, GRU + attention last, all within
  0.4 s). The families that lost 9–29 s when trained on full streams and scored on cut ones (section 5.2) are
  ordinary once trained for the cut: their collapse came from the training regime, not from the architecture.
- **A third family adds nothing to the pool** (−0.02 and +0.05 s as a fifth member). The transformer is in the
  final pool as a different error family next to the GRU (sections 5.3, 8.2), not as a better single network.
- Two other kinds of model were measured under their own protocols and are reported in section 7: a frozen EEG
  foundation model (REVE, a window-level probe) and external polysomnography data for the window encoder (BOAS,
  on full streams).

### 6.3 Without the hand-crafted features

Section 6.1 found that `pa` is better without its 160 hand-crafted inputs.
The same removal was trained on the two context recipes of the final pool, seeds 0–2. (`tpe+post+ctx` is
left out: without the input projection it also loses its muscle features and becomes `tpa+ctx`.)

| Recipe, without − with the hand-crafted inputs | Single networks (3 seeds) | 95 % interval | Folds | 3-seed pool |
|---|---|---|---|---|
| `pa` (GRU) | −0.49 | [−0.98, +0.00] | 4/5 | −0.32 |
| `pa+ctx` (GRU + context) | −0.24 | [−0.64, +0.17] | 3/5 | −0.10 |
| `tpa+ctx` (transformer + context) | +0.03 | [−0.27, +0.32] | 2/5 | +0.08 |

The GRU recipes gain, most of all on full streams and short cuts (−0.8 to −0.9 s at cut 0); the transformer does
not. Two more seeds (3 and 12, trained afterwards) agree: over five seeds `pa` −0.56 (better on 5 of 5 seeds),
`pa+ctx` −0.24 (5 of 5), `tpa+ctx` +0.03 (2 of 5). Pools of equal size tell two different stories depending on how
the featureless networks enter:

| Pool (networks) | d | 95 % interval | Folds |
|---|---|---|---|
| **Replace:** the three recipes without features instead of with (9 vs 9) | +0.02 | [−0.28, +0.32] | 2/5 |
| **Replace:** S11 with its three feature recipes swapped for their featureless twins (12 vs 12) | +0.01 | [−0.22, +0.23] | 2/5 |
| … only `pa` swapped (12 vs 12) | −0.07 | [−0.20, +0.04] | 3/5 |
| **Mix:** the three recipes with *and* without features (18) against the three with features, other seeds (18) | −0.16 / −0.11 | [−0.31, −0.00] / [−0.25, +0.04] | 4/5, 5/5 |
| **Mix:** S11 + the nine featureless networks (21) against S11 + nine more feature networks (21) | −0.14 / −0.08 | [−0.27, −0.01] / [−0.20, +0.05] | 4/5, 3/5 |

(The mixed pools are compared with two reference seed sets each; the pairs of numbers are the two.)

- **Replacing does nothing; mixing helps.** A pool of featureless networks is no better than a pool of feature
  networks, even though two of its three recipes are better one by one. A pool that holds both kinds is 0.08–0.16 s
  better than a feature-only pool of the same size, on every reference set and at every cut (−0.03 to −0.25 s).
  S11 plus the nine featureless networks scores 33.06 against S11's 33.15; the count alone would explain about
  0.03 s of that.
- **So the networks without hand-crafted inputs are a different error family,** as the transformer was to the GRU
  (section 5.3). They are the only addition since the final composition was fixed that moved a pool the same way
  in every comparison. The competition had closed when this was measured; at the sealed set's ratio of 0.95–0.96 it
  corresponds to about 0.1 s on these seeds and about 0.06 s on independent ones (next bullet).
- **On independent seeds the mixing gain is about half as large.** The rows above reuse the featureless networks
  whose result prompted the comparison. Seeds 3 and 12 of the three featureless recipes were then trained to check
  it on networks that played no part in it (hypothesis written before the runs: −0.05 to −0.10 s):

  | Pool (networks), featureless seeds 3 and 12 | d | 95 % interval | Folds |
  |---|---|---|---|
  | Quartets of seeds 3 and 12 + the six featureless networks (14) against + six feature networks of seeds 13–14 / 15–16 / 16–17 (14) | −0.10 / −0.05 / −0.08 (mean −0.07) | [−0.27, +0.06] / [−0.16, +0.07] / [−0.21, +0.05] | 4/5, 3/5, 3/5 |
  | S15's 24 + twelve featureless networks (seeds 0–3) against S15's 24 + twelve feature networks (seeds 0–3), 36 vs 36 | −0.06 | [−0.16, +0.04] | 3/5 |
  | S15's 24 + twelve featureless networks against S15's 24 alone | −0.10 | [−0.19, −0.00] | 4/5 |
  | S15's 24 + twelve feature networks against S15's 24 alone | −0.04 | [−0.09, +0.02] | 3/5 |

  (The second and third reference sets of the first row share seed 16, so the three are not independent.)

  Every one of the eight mixed-against-feature-only comparisons is negative (−0.05 to −0.16), but on independent
  seeds each interval includes zero. The best estimate of what mixing in featureless networks adds over the same
  number of feature networks is about −0.06 to −0.07 s on tCV; at the sealed set's ratio about 0.06 s. Next to the
  final 24-network composition, twelve featureless networks are worth 2.5 times as much as twelve more feature
  networks (−0.10 against −0.04).

### 6.4 Electrodes, and signals the networks were not trained on

The headband records TP9 and TP10 behind the ears and AF7 and AF8 on the forehead. Muse headbands use a reference
at Fpz, in the middle of the forehead (the release lists the reference as unconfirmed). Two questions: which
electrodes carry the information, and how a trained network copes with a lost electrode, another amplifier gain or
more noise than it saw in training. Nothing in this section was retrained except the electrode arms of the first
table; the rest scores trained networks on altered windows, with the hand-crafted features recomputed from them.

**Networks trained on one pair of electrodes** (`no_feat`'s recipe with the other pair zeroed in every training
and test window; three seeds), against `no_feat` with all four (33.82 on the same seeds):

| Electrodes | tCV | d | 95 % interval | Bins 0 / 1 / 2 / 3 (MAE, s) |
|---|---|---|---|---|
| ears only (TP9, TP10) | 34.58 | +0.76 | [+0.2, +1.4] | +0.5 / +0.5 / +0.9 / +6.9 |
| forehead only (AF7, AF8) | 41.55 | +7.72 | [+6.2, +9.2] | +4.8 / +3.6 / +14.9 / +68.1 |

- **Two ear electrodes do almost everything four do;** the forehead pair adds about 0.75 s (0/5 folds better
  without it). On the forehead electrodes alone a network still beats a constant prediction by 10 s (presumably on
  eye movements and frontal muscle, which dominate there; not measured), but loses 7.7 s against the full headband.
- **Retraining recovers most of a missing pair.** A network trained with the forehead pair only scores 41.5; the
  four-electrode network with the ears zeroed at test time scores 49.5 (next table). A device or study that can
  rely on two electrodes should train for them.

**Electrodes lost at test time** (`no_feat`'s networks, three seeds, the channel set to zero in every window; the
networks were trained with each channel zeroed for a whole recording with probability 0.15, drawn anew every
epoch):

| Lost | tCV change (s) | 95 % interval | Full streams | Bins 0 / 1 / 2 / 3 (MAE, s) |
|---|---|---|---|---|
| TP9 and TP10 (both ears) | **+15.7** | [+14.1, +17.4] | +18.7 | +0.3 / +4.1 / +66 / +176 |
| AF7 and AF8 (forehead) | +1.72 | [+1.16, +2.28] | +1.90 | +0.2 / +0.1 / +8.5 / +9.7 |
| TP9 | +1.24 | [+0.60, +1.88] | +1.30 | +0.2 / +0.8 / +3.6 / +12.6 |
| TP10 | +1.01 | [+0.43, +1.59] | +1.15 | −0.0 / +0.5 / +4.2 / +9.0 |
| AF8 | +0.64 | [+0.34, +0.93] | +0.63 | +0.5 / +0.3 / +2.0 / +0.1 |
| AF7 | +0.51 | [+0.18, +0.84] | +0.65 | +0.0 / +0.7 / +2.0 / −1.0 |

(The control, nothing zeroed, reproduces the stored scores exactly.)

- **The ear electrodes carry the EEG.** Without both of them a network is barely better than a constant prediction
  (49.5 against 51.8); with either one it loses about 1 s. If the reference is at Fpz, the forehead electrodes sit
  3–4 cm from it, so they record small potential differences, dominated by eye movements and frontal muscle;
  losing both costs 1.7 s, losing one about 0.5 s.
- **Without the ears the network believes sleep is near.** On full streams, windows more than 5 min before N2 are
  predicted at 85 s on average (78–89 s over the three seeds; 265 s with all four channels): a flat temporal
  signal with only the frontal channels left looks like a stream close to N2. The cost sits almost entirely far
  from onset (bins 2–3), where the metric weighs least, which is why the tCV change, though large, is not larger.
- One electrode lost is a mild failure; the channel drop in training was enough for that. Both ears at once were
  lost in 2 % of the training recordings per epoch (0.15²), too rarely for the networks to learn to do without
  them.

**Signals unlike the training data** (trained networks, three seeds each, scored on windows altered the same
way for every network; training drew a gain of 0.7–1.4 per channel and white noise of up to 1 µV). tCV change in
seconds with its 95 % interval; the last column is how far `pa`'s predicted time to N2 moves on average (negative:
N2 predicted nearer):

| Perturbation | `pa` (features) | `no_feat` | `pa+ctx` (features + context) | Prediction shift, `pa` |
|---|---|---|---|---|
| gain ×0.5 | +0.89 [+0.20, +1.57] | +1.22 [+0.68, +1.75] | +0.49 [−0.08, +1.06] | −4 s |
| gain ×2 | +3.43 [+2.16, +4.69] | +3.57 [+1.95, +5.19] | +3.41 [+2.16, +4.65] | −7 s |
| white noise 2 µV | +1.11 [+0.54, +1.69] | +0.90 [+0.28, +1.52] | +0.77 [+0.19, +1.35] | +8 s |
| white noise 5 µV | +15.9 [+13.5, +18.2] | +13.5 [+10.9, +16.2] | +14.7 [+12.0, +17.4] | +29 s |
| 50 Hz hum, 20 µV | +0.16 [−0.25, +0.56] | +0.11 [−0.11, +0.33] | +0.21 [−0.27, +0.69] | +3 s |
| TP9 lost | +1.26 [+0.20, +2.33] | +1.24 (table above) | +1.27 [+0.43, +2.11] | −5 s |
| both ears lost | +15.1 [+13.5, +16.6] | +15.7 (table above) | +14.3 [+12.8, +15.7] | −166 s |

Dose curves on seed 0 (the 2 and 5 µV, ×0.5 and ×2 points are the three-seed means above):

| | noise 1 µV | 2 µV | 3 µV | 5 µV | gain ×0.5 | ×0.7 | ×1.4 | ×2 |
|---|---|---|---|---|---|---|---|---|
| `pa` | +0.15 | +1.11 | +3.23 | +15.9 | +0.89 | +0.02 | +0.87 | +3.43 |
| `no_feat` | +0.07 | +0.90 | +2.89 | +13.5 | +1.22 | +0.36 | +0.71 | +3.57 |

- **The three networks react alike.** Neither the hand-crafted features nor the context encoder protect or expose
  a network; the features are recomputed from the altered windows and move with them.
- **Noise is harmless up to the training maximum and costly soon after it.** 1 µV costs nothing, 3 µV about 3 s,
  5 µV 13.5–16 s, as much as losing both ear electrodes. Noise of 5 µV makes every network predict N2 further away
  (+22 to +30 s on average, in every target bin; 2 µV +8 s for `pa`): broadband power at high frequencies reads
  as wakefulness, as the band results below also show.
- **Gain is tolerated inside the training range and asymmetric outside it.** Doubling the amplitude costs 3.4–3.6 s,
  halving it 0.5–1.2 s. ×1.4 on all four channels at once already costs 0.7–0.9 s, though each channel met ×1.4
  in training: the gains were drawn per channel, so all four high together was rare. A device with another
  amplifier calibration should rescale its signal to this release's level before using these networks.
- **Mains interference is ignored:** a 50 Hz hum of 20 µV costs at most 0.2 s.

**What augmentation strength buys** (two arms of `pa+ctx` with other augmentation, scored under the same perturbations: `aughi`
three seeds, `auglo` seed 0; "against standard" compares each with the standard recipe's same seeds under the
same perturbation, in absolute tCV):

| Perturbation | Standard: own cost (3 seeds) | `aughi`: own cost (3 seeds) | `aughi` against standard | `auglo`: own cost (seed 0) | `auglo` against standard |
|---|---|---|---|---|---|
| none (clean) | – | – | +0.50 [−0.05, +1.05] | – | +3.07 |
| gain ×0.5 | +0.49 | +0.02 | +0.04 [−0.70, +0.77] | +2.59 | +5.25 |
| gain ×2 | +3.41 | +0.73 | **−2.17 [−3.39, −0.96]** | +9.51 | +8.73 |
| white noise 2 µV | +0.77 | −0.25 | −0.52 [−1.13, +0.10] | +2.01 | +4.09 |
| white noise 5 µV | +14.7 | +10.1 | **−4.10 [−6.34, −1.86]** | +32.7 | +20.1 |
| TP9 lost | +1.27 | +0.85 | +0.08 [−0.56, +0.72] | **+33.8** | +35.8 |
| both ears lost | +14.3 | +11.2 | **−2.56 [−3.11, −2.01]** | +19.9 | +8.57 |

(`aughi`: gain 0.5–2.0, noise up to 2 µV, channel drop 0.3; `auglo`: no noise, no channel drop. Both keep the
left/right swap. In the `aughi` column, bold marks a difference that is better on all five folds with an interval
that excludes zero; the bold `auglo` cell is the failure discussed below.)

- **Stronger augmentation costs 0.50 s on clean data and buys robustness** (0.44–0.55 per seed), as expected before
  the runs: it loses less under every perturbation, and under gain ×2, noise of 5 µV or both ears lost it is
  2.2–4.1 s better than the standard recipe in absolute terms (1.7–5.8 s per seed, better on every seed, as the
  follow-up expected). Under a tilt of the spectrum it gains far more, 13 s on seed 0 (next tables). For data
  from the same device and release the standard recipe is the better choice; for uncalibrated hardware or noisier
  recordings, the stronger one.
- **Without noise and channel drop a network is fragile everywhere.** One ear electrode lost costs it 34 s (the
  standard recipe 1.3 s), more than losing both ears (20 s): a single dead channel next to a live one is a pattern
  it never met. Channel drop in training is what makes a lost electrode a mild failure.

**Frequency bands removed** (one band filtered out of every channel with a zero-phase Butterworth filter on
each recording's continuous signal; `pa` two to three seeds, `no_feat` seed 0). tCV change, and the prediction shift
near N2 (bins 0–1, the last 90 s) and far from it (bin 3, ≥ 5 min):

| Band removed | `pa` tCV change | `no_feat` | `pa` shift, bins 0 / 1 | bin 3 |
|---|---|---|---|---|
| < 1 Hz (drift, slow eye movements) | +3.3 | +2.4 | −6 / −8 s | +33 s |
| 1–4 Hz (delta) | **+112** | **+120** | **+162 / +135 s** | −68 s |
| 4–8 Hz (theta) | +20 | +38 | +20 / +31 s | −29 s |
| 8–12 Hz (alpha) | +4.6 | +3.9 | +11 / +7 s | −24 s |
| 12–16 Hz (sigma) | +9.8 | +5.1 | +17 / +25 s | +10 s |
| 16–30 Hz (beta) | +18 | +19 | −13 / −41 s | **−132 s** |
| > 30 Hz (muscle, mains) | +1.4 | +2.0 | −3 / −11 s | −43 s |

- **The sizes contradict the expectation written before the runs by an order of magnitude** (alpha and sigma
  were expected to cost most, ≥ 1 s, and the rest < 0.5 s). Removing a band entirely leaves a hole in the spectrum
  that no real recording has; the log-power inputs (the Morlet encoder's in both networks, the band powers among
  `pa`'s features) then fall far outside their training range, and a network without delta scores three times
  worse than a constant. These numbers measure robustness to a spectral hole, not how much each band is used.
  The test of use is the next table (bands scaled by ×0.5 and ×2), written after these rows and before its runs.
- **The directions are readable all the same, and fit sleep physiology:**
  - Delta is the networks' main sleep signal. Without it, windows in the last 90 s before N2 are predicted
    135–180 s further away.
  - Theta and sigma also push near-N2 predictions away when removed.
  - Beta and power above 30 Hz read as wakefulness. Removing them pulls predictions toward N2 in every bin
    (beta by up to 132 s far from onset).
  - Alpha is the mildest of the EEG bands here.
  (Far from N2, most removals pull predictions in: a network with odd inputs falls back towards its average.)

**Frequency bands scaled** (each band halved or doubled in amplitude, −6 / +6 dB, by adding its zero-phase
band-pass component times g − 1; `pa` three seeds, `no_feat` seed 0; written after the first rows of the previous table and before
these runs, seeds 1–2 of `pa` added afterwards). tCV change, and the `pa` prediction shift in the last 90 s before N2
(bins 0 / 1, mean of the three seeds; positive = N2 predicted further away). For scale: the whole signal ×0.5 / ×2
costs +0.9 / +3.4 (`pa`) and +1.2 / +3.6 (`no_feat`).

| Band | ×0.5 `pa` | ×0.5 `no_feat` | ×0.5 shift, bins 0 / 1 | ×2 `pa` | ×2 `no_feat` | ×2 shift, bins 0 / 1 |
|---|---|---|---|---|---|---|
| < 1 Hz (drift, slow eye movements) | +0.9 | +0.7 | −4 / −5 s | +3.1 | +2.0 | +10 / +13 s |
| 1–4 Hz (delta) | **+37.8** | **+34** | **+55 / +66 s** | +11.8 | +12 | −8 / −20 s |
| 4–8 Hz (theta) | +1.7 | +2.8 | +1 / +3 s | +3.0 | +3.7 | +12 / +11 s |
| 8–12 Hz (alpha) | +1.4 | +1.1 | +5 / +5 s | +1.5 | +1.5 | +2 / +1 s |
| 12–16 Hz (sigma) | +2.3 | +1.8 | +8 / +12 s | +3.1 | +4.2 | −6 / −14 s |
| 16–30 Hz (beta) | +9.7 | +9.8 | −12 / −29 s | **+40.6** | **+31** | **+56 / +69 s** |
| > 30 Hz (muscle, mains) | +0.2 | +0.5 | −3 / −6 s | +3.3 | +2.5 | +7 / +12 s |

The `pa` rows reproduce across seeds (expectation written before the seed runs): every arm costs on every
seed; the four large arms are within 0.93–1.11 of seed 0 (±30 % allowed; delta ×0.5 37.8 ± 2.1 s, beta ×2
40.6 ± 0.5 s); 13 of 14 arms keep the sign of their near-N2 shift on every seed. The fourteenth, alpha ×2, moves
near-N2 predictions by less than 2.5 s on each seed, and by −0.1 s in bin 1 on seed 1.

![Bands halved or doubled](figures/fig6_band_scaling.png)

*Figure 4. The whole signal and each band halved (blue) or doubled (orange): shift of the predicted time to N2 in the last 90 s (left) and tCV change (right, symmetric-log scale). Filled circles `pa` (three seeds), open diamonds `no_feat` (bands: seed 0).*

- **The networks read the balance between bands, not the amplitude.** Doubling beta alone costs 31–41 s; doubling
  the whole signal costs 3.4–3.6 s. Training drew a gain per channel (0.7–1.4) and part of the inputs are relative
  to each recording's own baseline, so overall scale is mostly absorbed. A change of ±6 dB in one band is not.
  The expectation written before the runs (≤ 2 s per arm) held for 5 of 14 arms in each network.
- **What moves the prediction is the spectral slope.** More slow power, or less fast power, reads as nearer N2,
  and the reverse as further away. This held in the last 90 s for all eight arms of delta, sigma, beta and > 30 Hz,
  in both networks, as the expectation said. Sigma (12–16 Hz) sits on the slow side here: more of it reads as
  nearer N2, which fits sleep spindles, a marker of N2. In `no_feat` the reading comes from the Morlet encoder and
  the raw CNN alone, so the networks learnt it from the signal, not from the hand-crafted features. A steepening of
  the EEG spectrum's slope from wake into sleep is a known marker of arousal level (Lendner et al., eLife 2020).
- **Alpha and theta did not behave as expected, and alpha matters little.** The waking alpha rhythm is the
  textbook marker of sleep onset, but halving or doubling it costs 1.1–1.5 s and moves near-N2 predictions by at
  most 5 s, in the expected direction only for ×2 in `pa` (in `no_feat` neither direction is). Doubling theta
  pushes near-N2 predictions away (+11–16 s), against the expectation. On this montage (ears against a forehead
  reference, if it is the usual Muse reference at Fpz) the alpha rhythm, which is strongest at the back of the
  head, is likely weak.
- **The costs are lopsided.** An arm that pushes near-N2 predictions away (beta ×2, delta ×0.5) costs 3–4 times
  more than its opposite, because the metric weighs the last 90 s 10 and 5 times as much as the far bin. Doubling
  beta costs more than removing it (+41 against +18): removal pulls predictions toward N2, where errors are cheaper.

**Dose of the two large bands** (expectation written before these runs: the ±3 dB arms were expected to cost 15–50 % of
the ±6 dB arms). `pa`; ×0.71 and ×1.41 on seed 0, ×0.5 and ×2 the three-seed means above. tCV change, and the
shift of near-N2 predictions (bins 0 / 1):

| Band | ×0.5 (−6 dB) | ×0.71 (−3 dB) | ×1.41 (+3 dB) | ×2 (+6 dB) |
|---|---|---|---|---|
| 16–30 Hz (beta) | +9.7 (−12 / −29 s) | +3.7 (−9 / −17 s) | +7.7 (+19 / +28 s) | +40.6 (+56 / +69 s) |
| 1–4 Hz (delta) | +37.8 (+55 / +66 s) | +8.8 (+21 / +29 s) | +5.1 (−8 / −17 s) | +11.8 (−8 / −20 s) |

- **As expected: each ±3 dB arm costs 19–44 % of its ±6 dB arm, and every shift keeps its direction.** The cost
  grows fastest on the side that pushes predictions away from N2 (+3 dB of beta 19 % of +6 dB, −3 dB of delta
  23 %); on the other side it is nearer to proportional (39 %, 44 %).
- **A 3 dB tilt in one band costs more than doubling the whole signal:** beta +3 dB 7.7 s, delta −3 dB 8.8 s,
  against 3.4 s for the whole signal at +6 dB.

**Does stronger augmentation protect against a band tilt?** (`aughi` against its twin, the standard `pa+ctx`
recipe, seed 0, both scored under the two costliest tilts.)

| Tilt | Twin: own cost | `aughi`: own cost | `aughi` against the twin | Near-N2 shift, bins 0 / 1: twin, `aughi` |
|---|---|---|---|---|
| beta ×2 | +39.3 | +25.9 | **−12.9 [−14.5, −11.3]**, 5/5 folds | +54 / +68 s, +44 / +57 s |
| delta ×0.5 | +37.7 | +23.8 | **−13.3 [−14.7, −11.9]**, 5/5 folds | +53 / +65 s, +44 / +54 s |

- **Yes, by a third; the expectation written before the runs said no.** It expected `aughi` within ±25 % of the
  twin, since a gain on a whole channel does not change the balance between bands. `aughi` loses 26 and 24 s where
  the twin loses 39 and 38 s.
- A likely reason, not tested: `aughi` also trains with twice the white noise (up to 2 µV). White noise adds the
  most power, relative to the EEG, at high frequencies, which flattens the spectrum. Beta ×2 and delta ×0.5 both
  flatten it too, so `aughi` met tilts of this kind in training. The arm changes gain, noise and channel drop
  together, and this is seed 0 only, so the run cannot say which part does it.
- **For other hardware:** a device or amplifier whose frequency response tilts one band by a few dB against the
  Muse would move these networks' predictions far more than a gain error would. Stronger broadband augmentation
  recovers a third of that cost here, for 0.5 s on clean data. Random gains per band in training, which were not
  tried, would address it directly.

## 7. What did not work

About fifty levers were tried that did not improve the final entry. They fall into four groups, and each group
teaches something different.

| Group | Tried | Best single network | Best pool | Lesson |
|---|---|---|---|---|
| New inputs of the same 5-s windows (after the Morlet encoder) | physiology groups (spindles, slow waves, eye movements, muscle), slow-band features, coherence, higher frequencies, a 60-s context, a two-window transform | −0.14 (coherence, 3 seeds, 2 of 5 folds) | −0.02 | the front end is saturated (below) |
| Other data or pretrained encoders | 121 polysomnography nights (BOAS) to train the window encoder; a frozen EEG foundation model (REVE) | −0.14 (BOAS initialisation, 1 seed) | – | calibration does not transfer; the foundation model's window embedding is worse than the hand-crafted features (51–53 against 46 at window level) |
| Training settings | optimiser, batch size, weight decay, dropout, averaging window, epoch count, loss weights, ordinal loss, distillation, artifact bursts, polarity flips, augmentation strength | −0.16 / −0.35 (learning rate 0.001, 3 seeds, GRU recipes) | +0.04 to +0.07 for the ones that helped single networks | they make the networks more alike (section 8.2) |
| Decision side | temperature and vector calibration, smoothing over windows, a prior that knows the cut, a stacker over the pooled posterior, the regression head (+0.40 pooled, section 8.1), other pooling rules | – | −0.13 (calibration, 3 of 5 folds); everything else ≥ −0.02 | the exact decision already uses the posterior well |

- **The front end hit a ceiling at the Morlet encoder.** How well the pool tells "N2 is more than 5 min away" from
  "less" stayed at an AUC of 0.85–0.87 in every measurement after it. What did help after that point was not about
  what the encoders see in a 5-s window: the 30-s context encoder (a longer span), training on cut streams (the
  regime), and featureless networks next to feature networks in a pool (a second error family, section 6.3).
- **Augmentation is the one training setting in this group that matters a lot:** without it `pa` loses 6.1 s,
  3.8 s of that from channel drop alone (section 6.1), and stronger augmentation costs 0.50 s on clean data (and
  buys robustness, section 6.4). Every other setting in the group moved a single network by at most about 0.35 s,
  except polarity flips (+0.69 s, one seed) and the overfitting check of the epoch count (half the subjects at
  twice the passes, +3.6 s, one seed).
- **A leak to watch for.** A stacker fitted on the other four folds' out-of-fold outputs scored −0.58 s; fitted
  without the current fold's test recordings it scored +0.04 to +0.76 s. With folds over subjects, a held-out night
  of a *seen* subject in fold f is an *unseen* recording of its subject's own fold, so "the other folds' out-of-fold
  outputs" contain fold f's test recordings. Any second stage with enough capacity to memorise a recording must
  exclude them explicitly.
- **Screens on one seed mislead in both directions.** Differences below about 0.25 s on seed 0 reversed on more
  seeds several times; a network's tCV has a seed sd of 0.07–0.21 s.

## 8. Blending

### 8.1 How the pool is built

Decode-only on the fold models of the final four recipes, ten seeds each:

- **Single networks** (tCV, mean ± sd over 10 seeds): `pa` 34.46 ± 0.18, `pa+ctx` 33.92 ± 0.13, `tpa+ctx`
  34.12 ± 0.21, `tpe+post+ctx` 34.19 ± 0.15.
- **The 24-network pool** of the final entry's seeds scores 33.22 (95 % interval over subjects 31.7–34.7). It is
  **0.97 s better than its average network** (interval 0.83–1.10) and 0.73 s better than the best recipe's
  average network (0.45–0.98).
- **Mixing recipes beats more seeds of one recipe** at the same number of networks: with 4 networks, one seed of
  each recipe scores 33.35 against 33.44 for the best recipe with four seeds (33.72–33.92 for the others); with 8
  networks, 33.25 against 33.37.
- **Size:** tCV = 33.172 + 0.183 / seeds over subsets of the ten seeds (four networks per seed): one seed 33.36,
  three 33.24, six 33.20. Doubling from 12 to 24 networks gains about 0.03 s; the cost per call grows from 7.8 to
  9.5 ms on an RTX 2080 SUPER.
- **Pooling rule:** the geometric mean (averaged log-probabilities), the arithmetic mean and the power mean with
  exponent 0.5 are equal within ±0.08 s (every interval contains 0).
- **The decision rule matters more than anything else in this report.** On the same pooled posteriors:

| Decision from the pooled class probabilities | S11's 12 networks | S15's 24 networks |
|---|---|---|
| exact expected-metric decision (served) | 33.15 | 33.22 |
| metric-weighted median of the class mid-points (no prior inside a class) | +1.36 [0.71, 2.10] | +1.31 [0.64, 2.06] |
| median of the class mid-points | +20.9 [17.7, 24.3] | +20.3 [17.0, 23.6] |
| most probable class's mid-point | +33.9 [29.8, 38.1] | +33.5 [29.3, 37.7] |
| mean of the class mid-points | +34.5 [30.8, 38.3] | +33.3 [29.6, 37.2] |

  The metric weighs a window in the last 40 s about 75 times a window more than 5 min out, so the right answer
  under uncertainty is far below the posterior's median. Reading the metric's weights into the decision is worth
  about 19 s; spreading each class's probability over onset times by the prior adds 1.3 s. A model judged by a
  plain point estimate would look worse than a constant 35 s (52 on cut streams) however good its posterior is.
- **Against a regression.** A regression trained with MSE or an unweighted L1 aims at the posterior's mean or
  median, the last and third rows above. The organisers' published warm-up baselines, other networks on full
  streams of the 40 public-test recordings, point the same way: with their default regression losses EEGNet (MSE)
  scored 60.6 and CTNet 60.1 against 60.7 for a constant 35 s; with W-bMAE-aware training CTNet 57.2 and REVE
  55.9. A regression trained on the metric's own weighted L1 aims at the same weighted median as the exact
  decision. Every network here has such a head, trained next to the class head on the same layers and not
  served. On S9's 18 networks (six recipes × three seeds, cuts of 0–5 min):

| | Class head + exact decision | Weighted-L1 regression head |
|---|---|---|
| single networks, mean tCV | 34.61 | 34.85 (+0.24) |
| 18-network pool (geometric pool and one decision; mean of the regression outputs) | 33.55 | 33.95 (+0.40, worse on 4 of 5 folds) |
| one-seed pools of the six recipes | 33.59–33.67 | +0.38 / +0.41 / +0.43 |
| pooled MAE per bin 0 / 1 / 2 / 3 (s) | 12.7 / 30.4 / 79.9 / 251.5 | 12.9 / 32.8 / 78.3 / 245.9 |

  Blending the two answers never helps (regression weight 0.1 ±0.000, 0.5 +0.08; the weight chosen on the other
  four folds +0.02). The regression is better far from N2 and worse in bin 1, which the metric weighs more. Its
  pool gains 0.90 s over its average network, the class head's 1.07 s. So most of the 20 s comes from aiming at
  the right target, which a metric-trained regression also does; the class head with the exact decision adds
  0.24 s per network and 0.40 s in the pool, 0.17 s of it through pooling.
- **Trained as a regression alone (added after the study).** The `pa` recipe of the final entry, with no 17-class
  head and no auxiliary class loss on the encoders: the network's only output is the regression (0–600 s), trained
  with one of three losses. Everything else is `pa`'s (inputs, encoders, GRU, augmentation, cuts of 0–5 min,
  epochs, weight averaging). Same folds, cuts and seeds as `pa`; tCV of the average network over seeds 0–2
  (seed sd 0.04–0.97):

| `pa` network | tCV | vs class head + decision [95 % CI] | folds better | pool of three |
|---|---|---|---|---|
| class head + exact decision (as served) | 34.31 | | | 33.84 |
| its regression head, trained next to the class head (metric-weighted L1) | 34.56 | +0.25 [−0.10, 0.58] | 1/5 | 34.13 |
| regression alone, metric-weighted L1 | 36.20 | +1.89 [1.08, 2.67] | 0/5 | 35.68 |
| regression alone, MAE (windows weighted equally) | 67.95 | +33.6 [28.5, 39.2] | 0/5 | 67.06 |
| regression alone, MSE (windows weighted equally) | 79.92 | +45.6 [40.3, 51.1] | 0/5 | 79.31 |
| constant 35 s | 51.85 | +17.5 [16.0, 19.0] | 0/5 | |

  - **Plain MSE and MAE are worse than a constant 35 s.** They aim at the mean and the median of the remaining
    time, which the metric does not reward: in bins 0–2 the MSE pool predicts 62–76 s too late and the MAE pool
    41–73 s (MAE per bin 62 / 76 / 118 / 128 s and 42 / 67 / 128 / 127 s, against 13 / 31 / 81 / 250 s for the
    class head). They win far from N2, where the metric weighs a window least, and lose near it, where it weighs
    a window most.
  - **The metric's own loss closes most of the gap, not all of it.** Trained alone it is 1.9 s behind the class
    head with the decision, and 1.64 s [1.00, 2.29] behind the same loss on the same layers trained next to the
    class heads (0/5 folds; per seed +1.65 / +1.75 / +1.53; 1.55 s [0.91, 2.22] in pools of three). It is worse
    in every target bin (pooled MAE 13.5 / 34.2 / 80.5 / 267 s against 13.1 / 33.4 / 78.1 / 243 s). The two
    differ only in the class losses, so the 17-class training is worth about 1.6 s to the regression through the
    shared layers, close to what removing the encoders' auxiliary class loss costs the class head (1.3 s,
    section 6.1).
  - So of the ≈ 46 s between plain MSE and the served network, the loss's target (MSE → metric-weighted L1)
    accounts for about 44 s, the class losses as a training signal for 1.6 s, and the class head with the exact
    decision for 0.25 s per network (0.29 s in a pool of three).
  - **Not a matter of epochs.** The regressions above trained `pa`'s epochs (44–51 per fold), which were set where
    the class head stopped improving. Seed 0 of each loss at 2/3, 1 and 2 times those epochs (tCV; 2× against 1×
    with its 95 % CI and the folds better), and the ceiling: what the loss's target scores when it is read off the
    class head's own predicted distribution (seed 0; the mean for MSE, the median for MAE, the metric-weighted
    median of the class mid-points for the weighted L1), so what a regression that learned as much as the class
    head would score at any number of epochs:

| loss of the regression alone | 2/3 of the epochs | as `pa` | 2× | 2× against 1× | ceiling |
|---|---|---|---|---|---|
| MSE (windows weighted equally) | 79.09 | 78.81 | 76.77 | −2.04 [−3.93, −0.10], 2/5 | 66.02 |
| MAE (windows weighted equally) | 69.02 | 68.08 | 67.16 | −0.92 [−2.58, 0.90], 3/5 | 54.97 |
| metric-weighted L1 | 36.26 | 36.17 | 37.31 | +1.14 [0.50, 1.81], 0/5 | 36.11 |

  - MSE and MAE gain a little from twice the epochs (their training losses were still falling), near N2 (bins 0–1)
    while the far bin gets worse, and stay 11–12 s above their ceilings; the ceilings themselves are worse than
    the constant (51.85), so no number of epochs brings them below it. MSE's −2.0 s is one seed against a seed sd
    of 0.97. The metric-weighted L1 is already at its ceiling (+0.06) and overfits with twice the epochs (+1.1 s,
    0/5 folds, while its training loss falls from 35.1 to 31.4). The comparison above stands at each loss's best
    epoch count.

![Pool tCV by number of networks](figures/fig4_count_curve.png)

*Figure 5. Pool tCV by the number of networks (the four recipes × 1–10 seeds; mean and sd over seed subsets) with the fit 33.172 + 0.183 / seeds.*

### 8.2 Why gains on single networks did not carry into the pool

Three training settings made every single network better and the pool worse: artifact bursts added to training
windows, a learning rate of 0.001 instead of 0.002 for the GRU recipes, and a lower weight on the class head's
cross-entropy. One setting did the opposite: networks trained on cuts of 0–5 min were no better alone than those
trained on 0–15 min, yet their pool was 0.30 s better. The decomposition below measures what changed.

For a geometric pool q of networks p_m, at every window with true class y, exactly:
pool cross-entropy = members' mean cross-entropy − D, where D = mean_m KL(q ‖ p_m) ≥ 0 is the members' diversity
(how far they sit from their consensus). Both terms are averaged with the metric's window weights over the tCV
cuts. The table also gives the members' decisions' disagreement: the metric-weighted mean |d_i − d_j| over pairs.

| Change (twin → arm), seeds | Single networks, tCV | Pool, tCV | Members' CE | Diversity D | Disagreement (s) |
|---|---|---|---|---|---|
| artifact bursts, 1 | −0.054 | **+0.064** | −0.0043 | −0.0031 | −0.74 |
| head-B CE weight 0.25, 1 | −0.103 | **+0.043** | −0.0031 | −0.0031 | −0.94 |
| learning rate 0.001, 3 | −0.127 | **+0.056** | −0.0037 | −0.0061 | −1.23 |
| 30-s context encoder, 3 | −0.178 | −0.192 | −0.0110 | +0.0022 | +0.00 |
| training cuts 0–5 min, 3 | +0.025 | **−0.298** | +0.0035 | +0.0076 | +2.11 |
| no hand-crafted features, replacing (`pa`, `pa+ctx`, `tpa+ctx`), 3 | −0.175 | +0.007 | +0.0183 | −0.0062 | −1.12 |
| no hand-crafted features, mixed in (+3 featureless vs +3 feature networks), 3 | −0.169 | **−0.107** | +0.0150 | −0.0013 | −0.20 |

(Pools: the one-seed quartet for the first three rows and the sixth, with the arm's networks in place of their twins;
the pair `pa` + transformer for the context encoder; the six recipes of one seed for the cut range; in the last row
the quartet of seed s plus its three featureless networks against the same quartet plus the three feature networks
of seed 12 + s, seven networks each. "Single networks" is the mean over the pool's members, so a row in which three
of four networks change shows three quarters of their own gain.)

- **The three settings that failed in the pool all made the networks more alike.** The diversity term fell by 72 %,
  101 % and 164 % of the members' gain in cross-entropy, and the decisions moved 0.7–1.2 s closer together.
  With the learning rate this held on every one of three seeds.
- **The cut range is the mirror image:** the networks were slightly worse in cross-entropy, but their diversity rose
  by a third and their decisions moved 2.1 s further apart, again on every seed. The context encoder improved the
  networks without making them more alike, so its gain survived pooling intact.
- **The metric follows disagreement more closely than cross-entropy.** The pool's cross-entropy changed by less
  than 0.005 nats in four of the first five rows; its tCV moved by 0.04–0.30 s, in the direction the disagreement
  predicts. (Cross-entropy scores the probability of the true class; the decision is a metric-weighted median of the
  whole posterior, so it responds to the spread of the members' distributions, which disagreement measures more
  directly.)
- **The featureless networks gain in a third way, and only next to feature networks.** Their cross-entropy is
  *worse* than their twins' (+0.015 to +0.018 nats) while their tCV is better: the gain is in where the decision
  lands, near onset (bin 1, −2.2 s for `pa`) at the expense of windows more than 5 minutes out (bin 3, +10 s), which
  the metric weighs least. *Replacing* the three feature recipes by their featureless twins behaves like the failed
  training settings: the networks become more alike (diversity −0.006, decisions 1.1 s closer together) and the
  pool's tCV does not move (+0.007). *Adding* them next to the feature networks keeps the pool's diversity
  (−0.001, decisions 0.2 s closer) and keeps 63 % of the members' gain (−0.107 of −0.169), on each of three seeds
  (−0.10, −0.16, −0.07). The pool's cross-entropy gets worse in both cases (+0.016 to +0.024 nats): this is the one
  pool gain here that cross-entropy does not see at all. (Section 6.3 has the same comparison on larger pools.)
- **Practical rule.** A training setting that lowers each network's own error mostly removes the noise that
  pooling already averages away. Screen settings on a pool of one seed per recipe, not on single networks; and
  read the metric, not only the cross-entropy.

![Members' cross-entropy and diversity](figures/fig5_diversity.png)

*Figure 6. For each training change, the change of the members' mean cross-entropy and of their diversity (sign flipped, so right is worse for the pool), with the pool's tCV change. The settings that helped single networks made them more alike.*

## 9. Selected entries

This section lists a selection of our entries: those that mark a step in the method. Sealed scores are the
organisers' W-bMAE macro.

### 9.1 Before and after the protocol change

Two entries trained on full streams, scored on both evaluations (CV = full streams):

| Entry | Model | CV | Sealed, streams from the start (Nov 13) | Sealed, opening minutes cut (Nov 16) | tCV of its fold models |
|---|---|---|---|---|---|
| S3 | 9 GRU networks, 3 recipes | 38.01 | 37.25 | 48.82 | 39.95 |
| S6 | 18 networks with the Morlet encoder | 35.97 | 35.20 | 52.31 | 42.88 |

On the first evaluation both scored 0.98 × CV, and the order followed CV. After the cut the order reversed: the
better full-stream model lost more, and fell to the level of a constant 35 s (50–52 on cut streams).
The cut-stream simulation (tCV) reproduces the reversal but not its full size; the sealed set behaves like the
harder public test split under a cut.

### 9.2 Entries trained on cut streams

| Entry | Networks | Training cuts | tCV | Sealed | Sealed / tCV | ms per call (RTX 2080 SUPER) | Sealed run time |
|---|---|---|---|---|---|---|---|
| S7 | 6 recipes × 3 seeds = 18 | 0–15 min | 33.84 | 32.38 | 0.957 | 6.52 | 670 s |
| S9 | 6 recipes × 3 seeds = 18 | 0–5 min | 33.55 | 32.16 | 0.959 | 6.41 | 776 s |
| S11 | 4 recipes × 3 seeds = 12 | 0–5 min | 33.15 | 31.77 | 0.958 | 7.82 | 790 s |
| **S15 (final)** | 4 recipes × 6 seeds (12–17) = 24 | 0–5 min | 33.22 (its seeds' fold models) | **31.59** | 0.951 | 9.55 | 1072 s |

- **tCV predicted the sealed score.** Sealed = 0.958 × tCV fits S7, S9 and S11 within 0.04 s, and the steps
  between them arrived almost in full: S7 → S9 −0.29 s on tCV, −0.22 s sealed; S9 → S11 −0.40 s and −0.39 s.
- **S7 → S9 is the training-cut range alone** (the same six recipes and seeds, cuts of 0–5 min instead of
  0–15): single networks gained nothing, the pool 0.2 s sealed (section 8.2). **S9 → S11** is the final
  composition: four recipes that all use the post-onset windows, three of them with the 30-s context encoder
  (section 4.2), in place of six.
- **S15 pools six seeds of S11's four recipes.** A seed's fold models share nothing with its network trained on
  all 540 recordings except the seed (section 9.3), so S15 was packaged from the networks trained on all
  recordings without cross-validating its seeds first. Its fold models were trained after the competition closed,
  for this report: tCV 33.22, against 33.20 expected for the composition at 24 networks (section 8.1). Its sealed /
  tCV ratio, 0.951, is the lowest of the four.

### 9.3 Selection and seed draws

- **Selection is optimistic.** The best of 62 recipe subsets gained 0.13–0.15 s on three seeds and 0.07 s or
  less in the pools of single seeds; choosing a subset on four folds and scoring the fifth gained nothing
  (+0.022). A pool picked as the best of many candidates on tCV is therefore optimistic by about 0.05 s.
- **A seed's quality does not persist.** Across 15 recipes with 3–5 seeds, the variance between seeds is no larger
  than the seed × fold noise (F = 0.64, p = 0.94). S15's seeds rank in the worse quarter of six-seed subsets on
  CV, yet their networks trained on all recordings make our best sealed entry.
- **Cross-validation understates the seed noise of a sealed score.** Overlapping seed subsets on tCV suggest an
  sd of 0.04 s for a 24-network pool, but tCV averages four cuts of the same recordings and the subsets share
  seeds. Per recording and cut, two one-seed pools differ with an sd of 3–4 s, which over a few hundred
  recordings at one cut gives 0.07–0.14 s between two pools of independent seeds, about 0.05–0.10 s for one pool
  against the composition's average.

### 9.4 What a retrain on other hardware should score

- **On the hardware that trained S15** (an RTX 2080 SUPER with NVIDIA driver 580.178.04 and torch 2.14.1+cu130),
  a retrain from scratch reproduces the uploaded entry bit for bit: the window cache, all 72 member files and the
  pooled weights (this repository's README, section 6).
- **On other hardware it is a new draw of the same model.** Floating-point differences act like a change of seed.
  A network retrained on the CPU differed from its GPU twin as much as two seeds differ (its decisions by 25 s per
  window on average, against 26.5 s between seeds). On three folds it scored 0.2–1.2 s above the mean of five GPU
  seeds, each time moved by one or two unstable recordings; per recording it was better than that mean on about
  half of the recordings. Precision is not the cause: the same recipe trained in float32 on the GPU stayed
  closer to its mixed-precision twin than another seed does. Another GPU model was not tested.
- **Expected sealed score of such a retrain: 31.65 ± 0.16 s** (two standard deviations, about 31.49–31.81). The
  centre is our estimate of the average of S15's composition (four recipes × six seeds), about 0.06 s above S15's
  own 31.59: S15 is a somewhat favourable draw. The spread is the seed draw of a 24-network pool on the sealed
  set, about 0.08 s (one sd), in line with the per-recording estimate of section 9.3.

### 9.5 The top of the final board

The five best entries of the final board scored 31.59, 31.59, 31.60, 31.68 and 31.70; S15 is one of the two at
31.59.

- **The first three entries are 0.01 s apart, the first five 0.11 s.** A change of seeds alone moves our own
  entry by about 0.08 s (one sd, section 9.4), so a second draw of the same model could land anywhere between
  about 31.49 and 31.81. On these numbers the board does not separate the first three entries, and the first five
  are within about one seed draw of each other: reruns with other seeds, or on other hardware, could reorder them.
- **The sealed set's own sampling noise is larger still** as a statement about new recordings: one recording's
  score has an sd of about 25 s, so the mean over the sealed recordings is uncertain by well over 1 s. It matters
  less for the ranking, because every entry is scored on the same recordings.

## 10. Limitations

- **One device, one release.** All recordings come from one headband model and one public release; the sealed set
  was drawn from the same collection. Nothing here says how the models transfer to other headbands, other
  populations or nights recorded differently.
- **One label per night.** The release gives the time of the first N2 epoch and no hypnogram, so errors cannot be
  split into model error and scorer disagreement, and no model could be trained on sleep stages.
- **The sealed cut is unknown.** tCV weights cuts of 3, 5, 7 and 10 minutes equally. The sealed scores fit that
  well for models trained on cut streams (0.95–0.96 × tCV) but did not for models trained on full streams (5–7 s
  worse sealed than their worst simulated cut), so section 5's numbers for full-stream models understate how badly
  they did on the sealed set.
- **Full-stream models are scored on a task they were not trained for.** Section 5 rescores them on cut streams
  without retraining. That measures how they transfer, not how good each design could have been when trained on
  cut streams; section 6 retrains the components that matter on cut streams.
- **Many comparisons on the same folds.** About 400 cross-validated runs were made on five fixed folds over ten
  days, and the final composition was chosen on them. Its tCV is therefore optimistic (by about 0.05 s for a pool
  chosen among many, section 9.3); the sealed scores are the unbiased check.
- **What the intervals cover.** The subject bootstrap treats the trained networks and the fold assignment as fixed;
  seed noise is added separately for single networks, and the variation from another fold split is not measured.
  Most component comparisons rest on three seeds; several screens in section 7 on one.
- **The perturbation tests are synthetic.** Section 6.4 alters the recorded windows (gains, white noise, zeroed
  channels, zero-phase band filters). Real differences between devices (electrode contact, filter responses,
  movement) were not available, so those results say what the networks read and how far they tolerate a change,
  not how they would fare on a particular other headband.
- **Compute.** One 8 GB GPU bounded the model sizes (the transformer recipes with the context encoder fill it); on
  that card a few seeds of those recipes fail in the FFT library (none of S15's).
- **Reproduction is exact only on the same hardware.** On the same GPU model, driver and torch build a retrain is
  bit-identical; elsewhere it is a new draw of the seed distribution (section 9.4).

## 11. Reproducing the final entry

This repository holds the code, configs and environment of the final entry, S15. Its README describes the one
command that goes from the public data release to the uploaded file, the checks the package passed, and the
hardware on which a retrain is bit-identical (section 9.4). The analyses behind sections 5–8 (the cross-validated
runs, their rescoring on cut streams and the perturbation tests) were run in our development repository and are
not part of this one; this report gives their results.
