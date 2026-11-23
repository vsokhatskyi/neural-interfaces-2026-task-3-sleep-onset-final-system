"""E03: train and evaluate T2 (``task_3.model_t2``) on the frozen folds (GPU box, lane G).

    python -m task_3.train_t2 --config configs/E03_t2.yaml --seed 0 --fold cv --device cuda
    python -m task_3.train_t2 --config configs/E03_t2.yaml --seed 0 --fold record   # results.csv row (local)

Per fold:

1. T1 stacking inputs (cached in ``cache/t2/``): T1 (``t1_config``, seed 0) is fitted on the fold's
   training recordings. Training windows get T1's causal posterior summary from the inner-OOF
   evidence, evaluation windows from the final T1 model; T1's prior is the decision engine of head B.
2. A fixed 15% subject-held-out split of the training recordings for early stopping.
3. T2 on the other 85%: AdamW, metric-weighted L1 on head A / 100 + beta * CE on head B, gradient
   clipping; early stopping on the held-out W-bMAE (recording mean) of each head, best state per head.
4. Evaluation recordings: head A, head B (exact Bayes decode) and their mean, scored with the sealed
   macro. Nothing about the evaluation recordings influences a choice.

E04: ``model.cnn`` adds the raw-window encoder ``WindowCNN`` (all raw windows live on the device; the CNN
runs on the valid windows only, fp16 autocast in training if ``train.amp``, float32 in evaluation);
``model.proj: 0`` drops the hand-crafted features; ``train.beta_aux`` adds a per-window 17-class CE on
the CNN embedding (training only).

E09: ``train.aug`` (see ``augment``) perturbs each training batch's raw windows per recording and
recomputes the 137 window features from them on the device (``T1Net.features`` + ``standardize``
with the training fold's fixed statistics), so the features and the CNN see the same augmented
signal. Early-stopping and evaluation windows stay clean. Without ``train.aug`` nothing changes (the
augmentation draws use their own generator).

E05: ``model.rel`` (``RelFeatures`` kwargs) appends sleeper-relative columns (feature minus a causal
per-recording baseline) to the standardized features of every sequence; on augmented batches they are
recomputed from the augmented features.

E15: ``train.post`` appends each T2 training recording's first ``n`` (of 60) post-N2 windows
(``data.build_post_cache``) after its last evaluation window, as class-0 training examples: weight
``aux`` per window in the CNN aux CE and ``ce_b`` in head B's CE, never in head A's metric loss.
Early-stopping and evaluation recordings stay pre-N2 only. Without ``train.post`` nothing changes.

E07: ``model.phys`` (``PhysioFeatures`` kwargs: ``groups``) appends standardized physiology features
(spindles, slow waves / K-complexes, EOG, EMG; cached by ``phys_features``, recomputed from augmented raw
windows) to the 137 window features, and ``model.rel2`` (``RelFeatures`` kwargs over those names, e.g.
the EMG features' deviation from their 1-min EMA) adds relative columns. The input pipeline of every
split is a ``T2Bundle`` without networks, i.e. exactly the code that serves the packaged model.

E10: ``model.seq`` (``T2Net`` ``seq``) replaces the GRU by a causal transformer (``kind: tf``) or adds
causal attention blocks over the GRU's outputs (``kind: gru_attn``); ``train.warmup`` warms the learning
rate up linearly over that many optimizer steps. Without them nothing changes.

E21: ``train.es_frac: 0`` trains on all of the split's training recordings for a fixed number of epochs
(``fixed_epochs``: ``train.epochs``, an int or one per CV fold, times ``train.epochs_mult``, default 1;
no early-stopping split, no patience) and saves the last epoch's state for both heads.
``train.subject_frac`` trains on that share of the split's training subjects only (drawn with the seed
from the subjects outside the early-stopping split; the standardization and the prior still use the
whole split, as without it). Without them nothing changes.

E19 quick screen: ``model.slow: true`` appends the 26 clean slow-band inputs (``task_3.slowfeat``, cached;
standardized on the training windows, ``slow_mean`` / ``slow_std`` in ``norm.pt``) to every window's inputs,
also to augmented training windows (not recomputed from them). No serving path yet.

E12: ``train.epochs_public`` / ``train.epochs_all`` give the fixed epoch counts of the ``public`` / ``all``
splits (``analysis/e21_epochs.py --public`` / ``--all``), so a config with per-fold ``epochs`` also trains
the final models.

E23 (fixed epochs only): ``train.lr_sched: cos`` decays the learning rate from ``lr`` to 0 over the
optimizer steps after the warmup (``lr_factor``); ``train.swa_frac`` saves the mean of the weights at the
end of the last ``swa_frac`` share of the epochs and then refits the CNN's batch-norm statistics with one
pass of augmented training batches in train mode (``refit_bn``). Both draw no random numbers before the
last epoch ends, so a seed keeps E21's data order. Without them nothing changes.

E19 (b): ``model.ctx`` (``ContextCNN`` kwargs) adds the 30-s raw context encoder next to the window CNN.
Each window's context = the raw signal of windows k - 5 .. k of its recording (zeros, masked, before the
start), gathered per batch from the batch's own (augmented) windows (``embed_ctx``), so augmentation stays
per recording and the contexts never cross recordings. Its own per-window 17-class aux head (weight
``train.beta_aux_ctx``, default ``beta_aux``) trains it like the window CNN; fp16 autocast as the CNN.
Without ``model.ctx`` nothing changes.

E22: ``train.ext`` (``task_3.ext_boas.ext_cfg``) adds BOAS headband windows (external corpus, CC0,
declared) as training data for the CNN encoder only: ``mode: mix`` adds their per-window aux CE to every
step (own generators, a separate CNN pass), ``mode: init`` starts the CNN and aux head from a BOAS
pretraining (``task_3.ext_boas.pretrain``). The GRU, heads, prior and batch-norm refit see Muse only.
Without ``train.ext`` nothing changes.

N1: ``train.shift`` (``secs``, e.g. [1, 2, 3, 4]) adds grid-shifted copies of every T2 training recording: the
copy at shift s is the stream that starts s seconds after the recording start (windows on the grid
128 s + 640 k samples, targets clip(n2 - s - 5 (k + 1), 0, 600), elapsed time from the copy's start; see
``shift_copies``). Their raw windows are gathered on the fly from the cached rows (``ShiftedX``), their
standardized inputs computed once per split by the bundle's pipeline. Each epoch draws one copy per recording
(shift 0 included, uniform, own generator), so steps per epoch, data order and the epoch rule are unchanged;
the batch-norm refit (E23) draws the same way. Early-stopping and evaluation recordings stay unshifted.
Without ``train.shift`` nothing changes.

N2: ``model.tfe`` (``TFEncoder`` kwargs: ``kind`` stft | cwt | bands) adds a time-frequency window encoder,
next to the raw-window CNN or instead of it (no ``model.cnn``), with its own per-window aux CE (weight
``train.beta_aux_tfe``, default ``beta_aux``); fp16 autocast as the CNN, the fixed transform in float32.
Without ``model.tfe`` nothing changes.

N3: the ``cwt`` encoder's options ``coh`` (wavelet coherency of the 4 raw channels' 6 pairs), ``ctx`` (the
transform over the previous + current window, from the batch's own windows as E19 (b)'s contexts) and
``f_max`` (frequencies above 45 Hz); see ``TFEncoder``. Without them N2 runs unchanged.

N4: ``train.fc`` (``h``: horizons in windows, default [6, 12, 24]; ``block``, default 6; ``beta``) adds a
forecasting auxiliary loss: a linear head on the sequence model's output (the one heads A and B read)
predicts, at every evaluation window k of a training recording, the mean of the 23 standardized
``REL_FEATS`` over windows k + h .. k + h + block - 1, for each horizon h (``forecast_targets``). The
targets are the clean cached inputs (never augmented), continued past the last evaluation window by the
recording's post-N2 windows (``post_features``; post-N2 EEG is a training target only). Loss: ``beta`` x MSE
over the batch's evaluation windows, horizons and features. The head draws its initialisation from its own
seed (the global RNG, i.e. dropout, stays the twin's), is trained with the network and never saved, so
serving, the weights format and the bundles are unchanged. Without ``train.fc`` (or with ``beta`` 0) nothing
changes.

N5: ``train.ce_w`` (``model_t2.ce_w_cfg``: ``kind`` rec | met, ``gamma``) weights head B's per-window CE (evaluation
windows; E15's post-N2 term keeps its weight relative to a mean window): ``rec`` = 1 / the recording's number of
windows (every recording weighs the same, as in the metric), ``met`` = the metric window weight ** gamma. The
weights are normalised to mean 1 over the batch's evaluation windows (a weighted mean CE). Both are functions
of the onset given k, so head B's decision adds the exact class log-offset ``model_t2.ce_w_correction`` per
window index (``predict_heads(ce_w=...)``; the fold-output cache stores the corrected log-probabilities). Head A,
the data order and every random draw are unchanged. Without ``train.ce_w`` nothing changes.

U2 (Nov 16 sealed update: the opening minutes of every sealed recording are cut, so a stream's first window
is somewhere inside the recording): ``train.trim`` (``trim_cfg``: ``min_s``, ``max_s``, ``step_s``, ``keep_s``,
``p_full``, ``eval_s``) trains on trimmed streams. Each epoch every training recording draws a cut c uniformly
from min_s..max_s (steps of step_s; with probability ``p_full`` no cut) and is streamed from its window c / 5:
elapsed time, the phase, the relative inputs' baselines and the metric weights restart at that window
(``TrimBatch``; the inputs are recomputed from the batch's windows, so ``train.aug`` is required). A recording
that would keep less than ``keep_s`` before N2 sits that epoch out. The decision prior becomes the prior of the
onset time measured from the first delivered window under the same draws (``trim_log_prior``), so serving is
unchanged: the bundle's prior, elapsed inputs and baselines already count from the first window received. The
batch-norm refit (E23) draws the same way. ``eval_s``: the evaluation recordings are also streamed from each of
these cuts; head B's macro per cut goes to the metrics and its log-probabilities to ``<split>/trim_logp.pt``
(pools are decided from them, ``analysis/u2_trim_pool.py``). Without ``train.trim`` nothing changes.

Outputs ``runs/<exp>/<tag>_s<seed>/``: ``config.yaml``, ``metrics.json``, ``oof.parquet``
(pred_a, pred_b, pred_ab), ``log_cv.txt`` and ``fold<f>/`` (best states of both heads).
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.model_selection import GroupShuffleSplit

from task_3.cv import make_folds
from task_3.data import (
    BIN_EDGES,
    BIN_WEIGHTS,
    CACHE_DIR,
    CAP_S,
    N_POST,
    SFREQ,
    WIN,
    WIN_S,
    load_cache,
)
from task_3.ext_boas import ExtWindows, ext_cfg
from task_3.ext_boas import pretrain as ext_pretrain
from task_3.metric import score, window_weights
from task_3.model_t1 import CLASS_EDGES, N_CLASSES, N_FEAT, T1Net, summarize_padded
from task_3.model_t2 import (
    N_PHASE,
    N_SUMMARY,
    PHYS_GROUPS,
    REL_FEATS,
    PhysioFeatures,
    T2Bundle,
    T2Net,
    ce_w_cfg,
    ce_w_correction,
    context_index,
    decide_from_classes,
    extra_inputs,
    gather_context,
    in_norm_scale,
    physio_names,
    window_mad,
)
from task_3.train_t1 import (
    RUNS,
    Standardizer,
    append_result,
    fit_t1,
    git_sha,
    log_prior,
    pad_by_recording,
    t1_features,
    to_class,
)


def _segments(rid: np.ndarray) -> list[np.ndarray]:
    starts = np.r_[0, np.flatnonzero(np.diff(rid) != 0) + 1, len(rid)]
    return [np.arange(a, b) for a, b in itertools.pairwise(starts)]


def unpad_rows(x: torch.Tensor, pos: list[np.ndarray], n: int) -> np.ndarray:
    """(R, N, D) -> (n, D) in the original row order."""
    out = np.empty((n, x.shape[-1]))
    for r, p in enumerate(pos):
        out[p] = x[r, :len(p)].numpy()
    return out


# ---------------------------------------------------------------- T1 stacking inputs
def t1_stack(f: int, idx_tr: np.ndarray, idx_te: np.ndarray, Fe, win, recs, cfg: dict, log) -> dict:
    """T1 posterior summaries (OOF for training windows) and T1's log prior, cached per fold."""
    cfg1 = yaml.safe_load(Path(cfg["t1_config"]).read_text())
    path = Path(CACHE_DIR) / "t2" / f"fold{f}_{Path(cfg['t1_config']).stem}_s0.pt"
    if path.exists():
        st = torch.load(path, weights_only=True)
        assert torch.equal(st["idx_tr"], torch.from_numpy(idx_tr)) and torch.equal(st["idx_te"], torch.from_numpy(idx_te))
        return st
    rid = win.rec_id.to_numpy()
    net1, info = fit_t1(idx_tr, Fe, win, recs, cfg1, 0, log)
    with torch.no_grad():
        lp, pos = pad_by_recording(net1.oof_logp, rid[idx_tr])
        s_tr = unpad_rows(summarize_padded(net1, lp), pos, len(idx_tr))
        lp_te = net1.evidence_from_z(net1.standardize(torch.from_numpy(Fe[idx_te])))
        lp, pos = pad_by_recording(lp_te, rid[idx_te])
        s_te = unpad_rows(summarize_padded(net1, lp), pos, len(idx_te))
    out = dict(idx_tr=torch.from_numpy(idx_tr), idx_te=torch.from_numpy(idx_te),
               summ_tr=torch.from_numpy(s_tr).float(), summ_te=torch.from_numpy(s_te).float(),
               log_prior=net1.log_prior.clone(), alpha=net1.alpha.clone(), lam=net1.lam.clone())
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    log(f"    T1 inputs cached: alpha {info['alpha']} lam {info['lam']} -> {path.name}")
    return out


# ---------------------------------------------------------------- tensors
class Seqs:
    """Padded per-recording tensors on ``device``. ``X``: all raw windows (N_all, 4, 640) on ``device``
    (CNN models only); ``G`` holds each padded slot's row in ``X``. ``M`` marks the evaluation windows.

    E15: ``post`` (training sequences only) = dict(rid, z, g): post-N2 windows in stream order, with their
    standardized features ``z`` and rows ``g`` of ``X``. Each recording's post windows are appended after
    its evaluation windows with target 0, class 0 and zero metric weight. ``V`` marks every valid slot
    (``M`` plus the post windows; ``V`` = ``M`` without ``post``) and ``P = V & ~M`` the post ones.

    N1: ``g`` gives the rows of ``X`` of the windows ``idx`` when they differ from ``idx`` (the virtual rows of
    a ``ShiftedX``); ``n_copy`` > 1 says the sequences are ``n_copy`` copies of ``R0`` recordings, copy-major
    (sequence r + c R0 is copy c of recording r; ``train_fold`` draws one copy per recording and epoch)."""

    def __init__(self, idx, z_all, summ, win, device, X: torch.Tensor | None = None, post: dict | None = None,
                 g: np.ndarray | None = None, n_copy: int = 1):
        rid, y = win.rec_id.to_numpy()[idx], win.y.to_numpy()[idx]
        g = idx if g is None else np.asarray(g)
        assert len(g) == len(idx)
        self.pos = _segments(rid)
        self.idx, self.rid = idx, rid
        assert post is None or summ is None, "post-N2 windows have no T1 summary"
        prid = None if post is None else np.asarray(post["rid"])
        pp = [np.zeros(0, dtype=np.int64) if prid is None else np.flatnonzero(prid == rid[p[0]]) for p in self.pos]
        R, N = len(self.pos), max(len(p) + len(q) for p, q in zip(self.pos, pp, strict=True))
        n_extra = 2 + N_PHASE + (N_SUMMARY if summ is not None else 0)
        w = window_weights(y, rid)
        Z = torch.zeros(R, N, z_all.shape[1])
        E = torch.zeros(R, N, n_extra)
        Y, W = torch.zeros(R, N), torch.zeros(R, N)
        C = torch.zeros(R, N, dtype=torch.long)
        M = torch.zeros(R, N, dtype=torch.bool)
        V = torch.zeros(R, N, dtype=torch.bool)
        G = torch.zeros(R, N, dtype=torch.long)
        for r, p in enumerate(self.pos):
            n = len(p)
            n2 = n + len(pp[r])
            Z[r, :n] = z_all[idx[p]]
            E[r, :n2] = extra_inputs(n2, None if summ is None else summ[p])
            Y[r, :n] = torch.from_numpy(y[p]).float()
            W[r, :n] = torch.from_numpy(w[p]).float()
            C[r, :n] = torch.from_numpy(to_class(y[p]))
            M[r, :n] = True
            V[r, :n2] = True
            G[r, :n] = torch.from_numpy(g[p])
            if n2 > n:          # E15: Y, W and C stay 0 on the post-N2 slots
                Z[r, n:n2] = post["z"][pp[r]]
                G[r, n:n2] = torch.from_numpy(np.asarray(post["g"])[pp[r]])
        self.Z, self.E, self.Y, self.W, self.C, self.M, self.V, self.G = (
            t.to(device) for t in (Z, E, Y, W, C, M, V, G))
        self.P = self.V & ~self.M
        self.n_post = int(self.P.sum())
        self.X = X
        self.Q = None       # U27: teacher class probabilities (R, N, 17) of the evaluation slots (``distill_targets``)
        self.R, self.N, self.n_extra = R, N, n_extra
        assert n_copy >= 1 and R % n_copy == 0, (R, n_copy)
        self.n_copy, self.R0 = n_copy, R // n_copy

    def flat(self, P: torch.Tensor) -> np.ndarray:
        """(R, N) -> (n,) in the order of ``idx``."""
        P = P.detach().cpu().numpy()
        out = np.empty(len(self.idx))
        for r, p in enumerate(self.pos):
            out[p] = P[r, :len(p)]
        return out


def wbmae(P: torch.Tensor, s: Seqs) -> float:
    return float((s.W * (P - s.Y).abs()).sum() / s.R)


def embed(model: T2Net, s: Seqs, b: torch.Tensor | None = None, chunk: int | None = None,
          x: torch.Tensor | None = None):
    """CNN embeddings of the valid windows (``s.V``) of recordings ``b`` (all if None): padded
    (len(b), N, emb) with zeros on padding, and flat (n_valid, emb). (None, None) without a CNN.
    ``chunk`` bounds the windows per CNN call (inference only: in training, batch norm needs the whole
    batch). ``x``: the valid windows' raw signal (n_valid, 4, 640) to use instead of ``s.X`` (E09)."""
    if model.cnn is None:
        return None, None
    m = s.V if b is None else s.V[b]
    if x is None:
        g = (s.G if b is None else s.G[b])[m]
        n, get = len(g), lambda i, j: s.X[g[i:j]]
    else:
        n, get = len(x), lambda i, j: x[i:j]
    sc = None
    if model.cnn.in_norm:   # E18 (b): factors from each recording's causal amplitude baseline (its first 36 windows)
        sc = in_norm_scale(torch.cat([window_mad(get(i, i + 4096)) for i in range(0, n, 4096)]), m)

    def cut(i: int, j: int) -> torch.Tensor | None:
        return None if sc is None else sc[i:j]

    if chunk:
        e = torch.cat([model.cnn(get(i, i + chunk), cut(i, i + chunk)) for i in range(0, n, chunk)])
    else:
        e = model.cnn(get(0, n), cut(0, n))
    E = torch.zeros(*m.shape, e.shape[-1], device=e.device, dtype=e.dtype)
    E[m] = e
    return E, e


def embed_ctx(model: T2Net, s: Seqs, b: torch.Tensor | None = None, chunk: int | None = None,
              x: torch.Tensor | None = None):
    """E19 (b): context embeddings of the valid windows (``s.V``) of recordings ``b`` (all if None), as
    ``embed``: padded (len(b), N, d_ctx) and flat (n_valid, d_ctx); (None, None) without ``model.ctx``.
    The contexts come from the same windows (``x``, e.g. augmented, or ``s.X``), so each recording's
    windows must all be in ``b`` (whole recordings per batch, as everywhere here)."""
    if model.ctx is None:
        return None, None
    m = s.V if b is None else s.V[b]
    xv = s.X[(s.G if b is None else s.G[b])[m]] if x is None else x
    idx, fill = context_index(m, model.ctx.n_win)
    if chunk:
        e = torch.cat([model.ctx(gather_context(xv, idx[i:i + chunk]), fill[i:i + chunk])
                       for i in range(0, len(idx), chunk)])
    else:
        e = model.ctx(gather_context(xv, idx), fill)
    E = torch.zeros(*m.shape, e.shape[-1], device=e.device, dtype=e.dtype)
    E[m] = e
    return E, e


def embed_tfe(model: T2Net, s: Seqs, b: torch.Tensor | None = None, chunk: int | None = None,
              x: torch.Tensor | None = None):
    """N2: time-frequency embeddings of the valid windows (``s.V``) of recordings ``b`` (all if None), as
    ``embed``: padded (len(b), N, d_tfe) and flat (n_valid, d_tfe); (None, None) without ``model.tfe``.
    N3 ``tfe.ctx``: each window's input is its recording's previous + current window, taken from the same
    windows (``x``, e.g. augmented, or ``s.X``) as ``embed_ctx`` does (whole recordings per batch)."""
    if model.tfe is None:
        return None, None
    m = s.V if b is None else s.V[b]
    g = (s.G if b is None else s.G[b])[m]
    if model.tfe.ctx:
        idx, fill = context_index(m, model.tfe.n_win)
        src, rows = (s.X, torch.where(idx >= 0, g[idx.clamp_min(0)], -1)) if x is None else (x, idx)
        n = len(idx)

        def get(i, j):
            return gather_context(src, rows[i:j]), fill[i:j]
    else:
        n = len(g) if x is None else len(x)

        def get(i, j):
            return (s.X[g[i:j]] if x is None else x[i:j]), None
    e = torch.cat([model.tfe(*get(i, i + chunk)) for i in range(0, n, chunk)]) if chunk else model.tfe(*get(0, n))
    E = torch.zeros(*m.shape, e.shape[-1], device=e.device, dtype=e.dtype)
    E[m] = e
    return E, e


# ---------------------------------------------------------------- N1 grid-shifted training copies
SHIFT_REC = 10_000      # N1: the virtual rec_id of recording r's c-th shifted copy (c = 1..) is r + SHIFT_REC * c


class ShiftedX:
    """N1: raw windows ``X`` (n, 4, 640) on the device (rows < n: the cached 5-s grid, then E15's post-N2
    windows or N1's tail rows) plus virtual rows n + i: the 640 samples that start ``o[i]`` samples into row
    ``a[i]`` and run on into row ``b[i]`` (the next 5 s of the same recording). ``self[g]`` for a row tensor
    ``g`` returns those windows, as ``X[g]`` does for real rows."""

    def __init__(self, X: torch.Tensor, a, b, o):
        self.X, self.n = X, len(X)
        dev = X.device
        self.a, self.b, self.o = (torch.as_tensor(np.asarray(v), dtype=torch.long, device=dev) for v in (a, b, o))
        assert len(self.a) == len(self.b) == len(self.o)
        assert len(self.o) == 0 or (int(self.o.min()) >= 0 and int(self.o.max()) < X.shape[-1])
        self.shape = (self.n + len(self.a), *X.shape[1:])
        self.ar = torch.arange(X.shape[-1], device=dev)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, g) -> torch.Tensor:
        g = torch.as_tensor(g, device=self.X.device)
        virt = g >= self.n
        if not bool(virt.any()):
            return self.X[g]
        out = self.X[g.clamp_max(self.n - 1)]             # real rows; the virtual ones are overwritten below
        v = g[virt] - self.n
        x2 = torch.cat([self.X[self.a[v]], self.X[self.b[v]]], -1)                     # (m, 4, 1280)
        out[virt] = torch.gather(x2, 2, (self.o[v][:, None, None] + self.ar).expand(-1, x2.shape[1], -1))
        return out


def shift_copies(rids, secs, recs: pd.DataFrame, n_win: int, n_tail: int, post_n: int = 0):
    """N1: grid-shifted copies of the recordings ``rids`` (in that order), copy-major (every recording at
    ``secs[0]``, then at ``secs[1]``, ...). The copy at shift s is the stream that starts s seconds after the
    recording start: its window k covers samples [128 s + 640 k, 128 s + 640 k + 640) and its target is
    clip(n2 - s - 5 (k + 1), 0, 600). ``Seqs`` restarts elapsed time (and the masked phase) at the copy's
    first window, so the copy is exactly a stream that started s seconds late; nothing else changes. It has
    floor((n2 - s) / 5) windows, the last ending at or before N2, so no post-N2 sample is an input.

    Raw-row layout (``ShiftedX``): recording r's cached windows are the window table's rows (recordings in
    rec_id order, ``n_windows`` each), and its ``n_tail`` continuation windows are rows n_win + r n_tail + j
    (E15's 60 post-N2 windows, or only the first, which holds the samples between the last cached window
    and N2). ``post_n`` (E15): each copy's first ``post_n`` post-N2 windows, continuing the copy's grid
    (target 0), as far as the continuation rows reach.

    Returns ``win_v`` (rec_id = r + SHIFT_REC c for the c-th shift, c = 1.., subject_id, k, y, src_rec, shift),
    the rows ``(a, b, o)`` of
    its windows, and ``post_v`` = dict(rid, a, b, o) of the copies' post-N2 windows (empty without post_n)."""
    rs = recs.set_index("rec_id")
    assert (recs.rec_id.to_numpy() == np.arange(len(recs))).all()
    first = np.r_[0, np.cumsum(recs.n_windows.to_numpy())][:-1]
    assert first[-1] + recs.n_windows.iloc[-1] == n_win
    parts, A, B, O = [], [], [], []
    pr, pa, pb, po = [], [], [], []
    for c, s in enumerate(secs, 1):
        o = round(float(s) * SFREQ)
        assert 0 < o < WIN, f"N1 shift {s} s: must lie inside one window"
        assert float(s) * SFREQ == o, f"N1 shift {s} s is not a whole number of samples"
        for r in rids:
            n2, nw = float(rs.n2_onset[r]), int(rs.n_windows[r])
            seq = np.r_[first[r] + np.arange(nw), n_win + r * n_tail + np.arange(n_tail)]
            m = int(np.floor((n2 - float(s)) / WIN_S + 1e-9))
            assert 1 <= m <= nw, (r, s, m, nw)
            k = np.arange(m)
            parts.append(pd.DataFrame(dict(rec_id=r + SHIFT_REC * c, subject_id=int(rs.subject_id[r]), k=k,
                                           y=np.clip(n2 - float(s) - WIN_S * (k + 1), 0.0, CAP_S),
                                           src_rec=r, shift=float(s))))
            A.append(seq[k])
            B.append(seq[k + 1])
            O.append(np.full(m, o))
            if post_n:
                j = np.arange(min(post_n, len(seq) - 1 - m))
                pr.append(np.full(len(j), r + SHIFT_REC * c))
                pa.append(seq[m + j])
                pb.append(seq[m + j + 1])
                po.append(np.full(len(j), o))
    win_v = pd.concat(parts, ignore_index=True)
    win_v["bin"] = np.digitize(win_v.y.to_numpy(), BIN_EDGES[1:-1], right=False)

    def cat(v: list) -> np.ndarray:
        return np.concatenate(v).astype(np.int64) if v else np.zeros(0, np.int64)

    post_v = dict(rid=cat(pr), a=cat(pa), b=cat(pb), o=cat(po))
    return win_v, cat(A), cat(B), cat(O), post_v


# ---------------------------------------------------------------- U2 trimmed-start training
TRIM_KEYS = dict(min_s=0.0, max_s=900.0, step_s=WIN_S, keep_s=30.0, p_full=0.0, eval_s=(), draw="cut")
TRIM_DRAWS = ("cut", "rec")


def trim_cfg(tr: dict | None) -> dict | None:
    """U2: ``train.trim`` normalised (None when absent). Seconds become windows; every time is a multiple of
    5 s. ``cuts``: the equally likely cuts (windows) min_s, min_s + step_s, ... <= max_s; ``keep_w``: the
    windows a trimmed stream must keep before N2; ``p_full``: the extra probability of the untrimmed stream;
    ``eval_w``: the cuts the evaluation recordings are streamed from (reporting only). ``draw`` (U8): ``cut``
    (default) = every recording draws from all cuts and sits out when its cut leaves too little; ``rec`` = every
    recording draws from its own valid cuts (those that keep ``keep_w`` windows), so no recording sits out
    and each of its stream lengths is equally likely."""
    if not tr:
        return None
    unknown = set(tr) - set(TRIM_KEYS)
    assert not unknown, f"train.trim: unknown keys {sorted(unknown)}"
    c = {**TRIM_KEYS, **tr}

    def windows(v, name) -> int:
        w = float(v) / WIN_S
        assert w == int(w) and w >= 0, f"train.trim.{name} = {v}: must be a non-negative multiple of {WIN_S:g} s"
        return int(w)

    lo, hi, step, keep = (windows(c[k], k) for k in ("min_s", "max_s", "step_s", "keep_s"))
    assert step >= 1 and keep >= 1 and lo <= hi, (lo, hi, step, keep)
    p_full = float(c["p_full"])
    assert 0.0 <= p_full < 1.0, p_full
    assert c["draw"] in TRIM_DRAWS, c["draw"]
    return dict(cuts=np.arange(lo, hi + 1, step), keep_w=keep, p_full=p_full, draw=c["draw"],
                eval_w=[windows(v, "eval_s") for v in c["eval_s"]])


def trim_log_prior(onsets: np.ndarray, tm: dict, grid: np.ndarray, bw: float = 40.0,
                   floor: float = 1e-6) -> np.ndarray:
    """U2: log prior over the onset time measured from a trimmed stream's first window, on ``grid``.

    The training draw (``trim_draw``): every recording takes each cut of ``tm["cuts"]`` with the same
    probability (and no cut with probability ``p_full``); a cut that leaves less than ``keep_w`` windows before
    N2 removes the recording from that epoch. So the stream population is the valid (recording, cut) pairs, each
    cut-draw weighing the same, and the prior is the Gaussian KDE of onset - cut over them (bandwidth and floor
    as ``train_t1.log_prior``, which this equals for the single cut 0).

    U8 ``draw: rec``: every recording takes each of its own valid cuts with the same probability, so each
    recording weighs the same and a (recording, cut) pair weighs 1 / the recording's valid cuts."""
    onsets = np.asarray(onsets, dtype=np.float64)
    n = np.floor(onsets / WIN_S + 1e-9).astype(np.int64)
    cuts, pf = tm["cuts"], tm["p_full"]
    per_rec = tm.get("draw", "cut") == "rec"
    n_valid = np.maximum(1, np.searchsorted(cuts, n - tm["keep_w"], side="right"))    # (recordings,)
    h = np.zeros(len(grid))
    for i, c in enumerate(cuts):
        ok = (n - c >= tm["keep_w"]) | (c == 0)
        if per_rec:
            ok &= i < n_valid                       # a recording without a valid cut falls back to cuts[0]
        t = onsets[ok] - WIN_S * c
        k = np.exp(-0.5 * ((grid[:, None] - t[None]) / bw) ** 2)
        if per_rec:
            h += (1.0 - pf) * (k / n_valid[ok][None]).sum(1)
        else:       # the U2 expression, in its order: the default draw's prior must not change by a bit
            h += (1.0 - pf) / len(cuts) * k.sum(1)
    if pf:
        h += pf * np.exp(-0.5 * ((grid[:, None] - onsets[None]) / bw) ** 2).sum(1)
    h = h / h.sum() + floor
    return np.log(h / h.sum())


def trim_draw(n_eval: torch.Tensor, tm: dict, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """U2: the cut (windows) of each recording of a batch and whether it sits this epoch out. ``n_eval`` (R,):
    the recordings' evaluation windows (CPU). A recording sits out when its cut leaves less than ``keep_w``
    windows before N2 (never at cut 0)."""
    R = len(n_eval)
    cuts = torch.as_tensor(tm["cuts"], dtype=torch.long)
    if tm.get("draw", "cut") == "rec":      # U8: uniform over the recording's own valid cuts (a prefix of ``cuts``)
        n_valid = torch.searchsorted(cuts, n_eval.long() - tm["keep_w"], right=True).clamp_min(1)
        c = cuts[(torch.rand(R, generator=gen, dtype=torch.float64) * n_valid).long().minimum(n_valid - 1)]
    else:
        c = cuts[torch.randint(len(cuts), (R,), generator=gen)]
    if tm["p_full"]:
        c = torch.where(torch.rand(R, generator=gen) < tm["p_full"], torch.zeros_like(c), c)
    return c, (c > 0) & (n_eval.long() - c < tm["keep_w"])


def trim_weights(Y: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """U2: the metric weight of every evaluation window of padded streams (targets ``Y``, evaluation mask ``M``,
    both (R, N)), as ``metric.window_weights``: bin weight / windows of that bin in the stream / the weights of
    the stream's non-empty bins. 0 outside ``M``."""
    edges = torch.tensor(BIN_EDGES[1:-1], device=Y.device, dtype=Y.dtype)
    bw = torch.tensor(BIN_WEIGHTS, device=Y.device, dtype=torch.float32)
    bi = torch.bucketize(Y, edges, right=True)
    cnt = torch.zeros(Y.shape[0], len(bw), device=Y.device).scatter_add_(1, bi, M.float())
    wsum = (bw[None] * (cnt > 0)).sum(1, keepdim=True)
    return torch.where(M, bw[bi] / cnt.gather(1, bi).clamp_min(1.0) / wsum.clamp_min(1e-9), 0.0)


class TrimBatch:
    """U2: the recordings ``b`` of the training sequences ``s`` as streams that start at window ``o[r]`` (their
    first ``o[r]`` windows removed; ``drop[r]``: the recording sits out, no valid slot). The ``Seqs`` fields
    the training step reads, already restricted to the batch (index them with ``slice(None)``) and cut to
    the batch's longest stream: ``V``, ``M``, ``P``, ``G``, ``Y``, ``C``, ``E`` and ``W``.

    * Slot j of recording r is its window ``o[r] + j``: targets, classes and raw rows move with it; E15's
      post-N2 slots follow the last evaluation window as before.
    * ``E`` (elapsed time, phase) is a function of the slot, so it restarts at the first delivered window.
    * ``W``: the metric weights of the trimmed stream (``trim_weights``).
    * There is no ``Z``: the relative inputs' baselines depend on the stream start, so the step recomputes
      the inputs from the batch's windows (the ``train.aug`` path)."""

    def __init__(self, s: Seqs, b: torch.Tensor, o: torch.Tensor, drop: torch.Tensor):
        dev = s.V.device
        o, drop = o.to(dev), drop.to(dev)
        j = torch.arange(s.N, device=dev)[None] + o[:, None]
        ok = (j < s.N) & ~drop[:, None]
        j = j.clamp_max(s.N - 1)
        V = s.V[b].gather(1, j) & ok
        n = max(1, int(V.sum(1).max()))                 # valid slots are a prefix of every row
        V, j = V[:, :n], j[:, :n]
        M = s.M[b].gather(1, j) & V
        self.V, self.M, self.P = V, M, V & ~M
        self.G = s.G[b].gather(1, j)
        self.Y = torch.where(M, s.Y[b].gather(1, j), torch.zeros((), device=dev))
        self.C = torch.where(V, s.C[b].gather(1, j), torch.zeros((), dtype=torch.long, device=dev))
        self.E = s.E[b][:, :n] * V[..., None]
        self.W = trim_weights(self.Y, M)
        # U27: a window keeps its teacher target wherever the stream starts
        self.Q = None if s.Q is None else s.Q[b].gather(1, j[..., None].expand(-1, -1, s.Q.shape[-1])) * M[..., None]
        self.X, self.R, self.N = s.X, len(b), n
        self.kept = int((~drop).sum())


@torch.no_grad()
def head_b_logp(model: T2Net, s: Seqs) -> torch.Tensor:
    """Head B's class log-probabilities (R, N, 17) float64 of the padded sequences ``s`` (evaluation mode)."""
    model.eval()
    logits = model(s.Z, s.E, e=embed(model, s, chunk=4096)[0], ectx=embed_ctx(model, s, chunk=2048)[0],
                   etfe=embed_tfe(model, s, chunk=4096)[0])[1]
    return torch.log_softmax(logits.double(), -1)


@torch.no_grad()
def rows_z(inp: T2Bundle, X, g: np.ndarray, chunk: int = 4096) -> torch.Tensor:
    """Standardized window inputs (CPU float32) of the raw rows ``g`` of ``X`` (a tensor or ``ShiftedX``),
    computed on ``X``'s device by the bundle's own pipeline (``T2Bundle.window_z``, as for augmented windows)."""
    g = np.asarray(g)
    return torch.cat([inp.window_z(X[torch.from_numpy(g[i:i + chunk])]).float().cpu()
                      for i in range(0, len(g), chunk)]) if len(g) else torch.zeros(0, len(inp.names))


# ---------------------------------------------------------------- E09 augmentation
class BurstBank:
    """U26 (``train.aug.burst``): brief single-channel artifact bursts, drawn from the training recordings' own
    windows and added to training windows independently of their time to onset.

    Bank: of all (evaluation window, channel) pairs of the training sequences, those whose demeaned peak-to-peak
    amplitude is in the top ``q`` share; ``bank`` of them are kept (own generator), each as the ``L`` samples
    around its largest absolute value (``L`` = the longest burst, ``len_s[1]``).
    ``add``: every window receives a burst with probability ``p`` (a Bernoulli draw per window, whatever its
    target): one channel, one bank segment, a Hann taper of ``len_s[0]``..``len_s[1]`` seconds around the
    segment's peak, an amplitude factor U(``amp``) with a random sign, at a uniform position in the window.
    Every draw comes from the bank's own generators, so the other augmentation draws, the data order and the
    cuts stay those of the run without bursts."""

    def __init__(self, tr: Seqs, bc: dict, seed: int, chunk: int = 8192):
        self.p, q, n_bank = float(bc.get("p", 0.05)), float(bc.get("q", 0.02)), int(bc.get("bank", 4096))
        lo, hi = bc.get("len_s", [0.25, 2.0])
        self.l_lo, self.L = round(lo * SFREQ), round(hi * SFREQ)
        self.amp = tuple(float(v) for v in bc.get("amp", [0.5, 1.5]))
        assert 0 < self.p < 1 and 0 < q < 1 and 2 <= self.l_lo <= self.L <= WIN, bc
        rows = tr.G[tr.M]                                   # the training recordings' evaluation windows
        ptp = torch.cat([self._demean(tr.X[rows[i:i + chunk]]).abs().amax(-1) for i in range(0, len(rows), chunk)])
        k = max(1, round(q * ptp.numel()))
        self.thr = float(torch.topk(ptp.flatten(), k).values[-1])
        cand = (ptp >= self.thr).nonzero()                  # (pairs, 2): window, channel
        take = cand[torch.randperm(len(cand), generator=torch.Generator().manual_seed(seed + 86028121))[:n_bank]
                    .to(cand.device)]
        seg = self._demean(tr.X[rows[take[:, 0]]])[torch.arange(len(take), device=take.device), take[:, 1]]
        s0 = (seg.abs().argmax(-1) - self.L // 2).clamp(0, WIN - self.L)
        self.bank = seg.gather(1, s0[:, None] + torch.arange(self.L, device=seg.device)[None])     # (B, L)
        self.n_pairs, self.gen = len(cand), torch.Generator().manual_seed(seed + 86028157)

    @staticmethod
    def _demean(x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return x - x.mean(-1, keepdim=True)

    def add(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` (n, 4, 640) -> a new tensor with the bursts added (``x`` itself is not modified)."""
        n, g, dev = x.shape[0], self.gen, x.device
        sel = (torch.rand(n, generator=g) < self.p).nonzero()[:, 0]
        k = len(sel)
        if k == 0:
            return x
        ch = torch.randint(4, (k,), generator=g)
        bi = torch.randint(len(self.bank), (k,), generator=g)
        ln = torch.randint(self.l_lo, self.L + 1, (k,), generator=g)
        d0 = torch.randint(WIN - self.L + 1, (k,), generator=g)
        amp = torch.empty(k).uniform_(*self.amp, generator=g) * (torch.randint(2, (k,), generator=g) * 2 - 1)
        t = torch.arange(self.L)[None] - (self.L - ln[:, None]) / 2          # position inside each burst's taper
        w = torch.where((t >= 0) & (t < ln[:, None]), 0.5 - 0.5 * torch.cos(2 * math.pi * (t + 0.5) / ln[:, None]), 0.0)
        vals = self.bank[bi.to(dev)] * (w * amp[:, None]).to(dev)
        pos = ((sel * 4 + ch) * WIN + d0)[:, None] + torch.arange(self.L)[None]
        return x.reshape(-1).index_add(0, pos.reshape(-1).to(dev), vals.reshape(-1).to(x.dtype)).reshape(x.shape)


SWAP = [3, 2, 1, 0]     # TP9 <-> TP10 and AF7 <-> AF8; the derived AF7-AF8 and TP9-TP10 flip sign


def augment(x: torch.Tensor, rw: torch.Tensor, n_rec: int, aug: dict, agen: torch.Generator,
            dgen: torch.Generator | None = None, burst: BurstBank | None = None,
            fgen: torch.Generator | None = None) -> torch.Tensor:
    """Recording-level augmentation of raw windows ``x`` (n, 4, 640) µV from ``n_rec`` recordings;
    ``rw`` (n,) gives each window's recording. Every parameter is drawn per recording (constant over
    its windows) from ``agen``, the noise samples from ``dgen`` (on the device). ``aug`` keys, all
    optional (absent or 0 = off), applied in this order:

    * ``p_swap``: probability of the left/right swap (channel order TP9, AF7, AF8, TP10);
    * ``gain``: ``[lo, hi]``, a log-uniform gain per channel;
    * ``noise``: white noise with an sd ~ U(0, ``noise``) µV per channel;
    * ``p_drop``: probability per channel of zeroing it for the whole recording (applied last, so a
      dropped channel is exactly zero, as in the gate-4 probe).

    U26: ``burst`` (a ``BurstBank``, built by the trainer from ``aug["burst"]``) adds brief single-channel artifact
    segments per window after the noise and before the channel drop, from its own generator.
    U29: ``p_flip``: probability per recording of reversing the polarity of all four channels (after the swap; drawn
    from ``fgen``, its own generator, so the other draws stay those of the run without it).
    """
    dev = x.device
    if aug.get("p_swap"):
        sw = (torch.rand(n_rec, generator=agen) < aug["p_swap"]).to(dev)[rw]
        x = torch.where(sw[:, None, None], x[:, SWAP], x)
    if aug.get("p_flip"):
        fl = (torch.rand(n_rec, generator=fgen) < aug["p_flip"]).to(dev)[rw]
        x = torch.where(fl[:, None, None], -x, x)
    if aug.get("gain"):
        lo, hi = (math.log(v) for v in aug["gain"])
        g = torch.empty(n_rec, 4).uniform_(lo, hi, generator=agen).exp().to(dev)
        x = x * g[rw][:, :, None]
    if aug.get("noise"):
        sd = (torch.rand(n_rec, 4, generator=agen) * aug["noise"]).to(dev)
        x = x + torch.randn(x.shape, generator=dgen, device=dev) * sd[rw][:, :, None]
    if burst is not None:
        x = burst.add(x)
    if aug.get("p_drop"):
        keep = (torch.rand(n_rec, 4, generator=agen) >= aug["p_drop"]).to(dev)
        x = x * keep[rw][:, :, None]
    return x


@torch.no_grad()
def predict_heads(model: T2Net, s: Seqs, engine: T1Net, heads=("a", "b"), ce_w: dict | None = None) -> dict:
    """Head A's predictions and head B's exact decisions (R, N); N5: ``ce_w`` (``ce_w_cfg``) adds head B's
    class log-offset per window index before the decision."""
    model.eval()
    a, logits, _ = model(s.Z, s.E, e=embed(model, s, chunk=4096)[0], ectx=embed_ctx(model, s, chunk=2048)[0],
                         etfe=embed_tfe(model, s, chunk=4096)[0])
    out = {}
    if "a" in heads:
        out["a"] = a
    if "b" in heads:
        lp = torch.log_softmax(logits.double(), -1)
        if ce_w is not None:        # N5: the trained posterior's weighting removed (exact under the class prior)
            lp = lp + torch.stack([ce_w_correction(engine, k, ce_w, lp.device) for k in range(s.N)])
        out["b"] = torch.stack([decide_from_classes(engine, lp[:, k], k) for k in range(s.N)], 1).float()
    return out


def distill_targets(s: Seqs, path: Path) -> torch.Tensor:
    """U27: the teacher's class probabilities (R, N, 17) of the evaluation slots of ``s`` from a file of
    ``task_3.distill_t2`` (dict(idx, logp)); zero on every other slot. Every evaluation window needs a target."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    order = np.argsort(d["idx"].numpy())
    at = np.searchsorted(d["idx"].numpy()[order], s.idx)
    assert (at < len(order)).all() and (d["idx"].numpy()[order][at] == s.idx).all(), f"{path}: windows without a target"
    q = torch.softmax(d["logp"].double(), -1).float()[order][at]            # in the order of ``s.idx``
    Q = torch.zeros(s.R, s.N, q.shape[-1])
    for r, p in enumerate(s.pos):
        Q[r, :len(p)] = q[p]
    return Q.to(s.M.device)


def soft_ce(logits: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Cross-entropy per row against the class probabilities ``q`` (with a one-hot ``q``: the usual CE)."""
    return -(q * torch.log_softmax(logits.float(), -1)).sum(-1)


def ordinal_bce(logits: torch.Tensor, c: torch.Tensor, idx: list[int]) -> torch.Tensor:
    """U26: for each class index i in ``idx`` (a threshold at that class's lower edge), the mean binary
    cross-entropy of "class >= i" under the class distribution of ``logits`` (n, 17): the class probabilities on
    either side of the threshold are summed. Returns the sum over the thresholds."""
    lp = torch.log_softmax(logits.float(), -1)
    return sum(-torch.where(c >= i, torch.logsumexp(lp[:, i:], -1), torch.logsumexp(lp[:, :i], -1)).mean() for i in idx)


def ce_weights(s: Seqs, cw: dict) -> torch.Tensor:
    """N5: (R, N) float32 head-B CE weights of ``s``'s evaluation windows (0 elsewhere) for ``cw`` (``ce_w_cfg``):
    ``rec`` (1 / the recording's number of windows) ** gamma, ``met`` the metric window weight ``s.W`` ** gamma."""
    n = s.M.sum(1, keepdim=True).clamp_min(1).double()
    base = (1.0 / n).expand(s.R, s.N) if cw["kind"] == "rec" else s.W.double()
    return torch.where(s.M, base.clamp_min(0.0) ** cw["gamma"], 0.0).float()


# ---------------------------------------------------------------- training
def fixed_epochs(tc: dict, fold: int | None, split: str | None = None) -> int | None:
    """E21: the fixed epoch count of a split trained without early stopping (``es_frac: 0``), None with
    early stopping. ``tc["epochs"]``: an int, or a list with one count per CV fold (``fold`` None, i.e.
    public / all, then needs an int); times ``epochs_mult`` (default 1), rounded half up.
    E12: ``tc["epochs_public"]`` / ``tc["epochs_all"]`` (ints), when present, replace ``epochs`` for
    ``split`` "public" / "all", so one config holds the CV, public and all-540 counts of a recipe."""
    if tc["es_frac"] > 0:
        return None
    ep = tc.get(f"epochs_{split}", tc["epochs"]) if split in ("public", "all") else tc["epochs"]
    if isinstance(ep, list):
        if fold is None:
            raise ValueError("train.epochs is per CV fold; give an int for the public / all splits")
        ep = ep[fold]
    return max(1, math.floor(ep * float(tc.get("epochs_mult", 1.0)) + 0.5))


def lr_factor(step: int, warmup: int, total: int, sched: str | None) -> float:
    """Learning-rate multiplier of optimizer step ``step`` (1-based): a linear warmup over ``warmup`` steps
    (E10), then with ``sched`` "cos" (E23) a cosine from 1 down to 0 over the other ``total - warmup``
    steps (the first step after the warmup has 1, the last one just above 0)."""
    if sched not in (None, "cos"):
        raise ValueError(f"train.lr_sched {sched!r}: only 'cos'")
    f = min(1.0, step / warmup) if warmup else 1.0
    if sched == "cos" and step > warmup:
        f = 0.5 * (1.0 + math.cos(math.pi * (step - warmup - 1) / max(1, total - warmup)))
    return f


def swa_epochs(tc: dict, n_epochs: int | None) -> int:
    """E23: how many final epochs ``train.swa_frac`` averages (0 = off), rounded half up, at least 1."""
    frac = float(tc.get("swa_frac", 0.0))
    if not frac:
        return 0
    if n_epochs is None:
        raise ValueError("train.swa_frac needs fixed epochs (train.es_frac: 0)")
    return min(n_epochs, max(1, math.floor(frac * n_epochs + 0.5)))


@torch.no_grad()
def refit_bn(model: torch.nn.Module, batches) -> int:
    """E23: reset the batch-norm running statistics of ``model`` and refit them as the equal-weight mean
    over ``batches`` (as ``torch.optim.swa_utils.update_bn``). ``batches`` yields callables that each run
    one training batch's CNN forward; the model is in train mode meanwhile. Returns the number of batches."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return 0
    mom = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None           # cumulative mean over the batches
    model.train()
    n = 0
    for run in batches:
        run()
        n += 1
    for m, mo in zip(bns, mom, strict=True):
        m.momentum = mo
    return n


def train_fold(tr: Seqs, es: Seqs | None, inp: T2Bundle, cfg: dict, seed: int, device, log,
               n_epochs: int | None = None) -> tuple[dict, dict]:
    """``inp``: the input pipeline (``T2Bundle`` without networks: the fold's standardization and prior,
    E05 ``rel``, E07 ``phys`` / ``rel2``); ``tr.Z`` / ``es.Z`` already hold its full ``z`` input.
    E21: ``es`` None trains exactly ``n_epochs`` epochs and returns the last state for both heads."""
    assert (es is None) == (n_epochs is not None)
    mc, tc = cfg["model"], cfg["train"]
    engine = inp.engine
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = T2Net(tr.n_extra, mc["proj"], mc["hidden"], mc["dropout"], mc["in_drop"], mc.get("cnn"),
                  n_rel=tr.Z.shape[-1] - N_FEAT, seq=mc.get("seq"), phase=mc.get("phase", True),
                  ctx=mc.get("ctx"), tfe=mc.get("tfe"), elapsed=mc.get("elapsed", True)).to(device)
    params = list(model.parameters())
    # E04: optional per-window 17-class head on the CNN embedding (training only, not saved)
    beta_aux = tc.get("beta_aux", 0.0) if model.cnn is not None else 0.0
    aux = torch.nn.Linear(model.cnn.emb, N_CLASSES).to(device) if beta_aux > 0 else None
    if aux is not None:
        params += list(aux.parameters())
    # E19 (b): the same kind of head on the context embedding (built after ``aux``: runs without ctx unchanged)
    beta_ctx = float(tc.get("beta_aux_ctx", tc.get("beta_aux", 0.0))) if model.ctx is not None else 0.0
    aux_ctx = torch.nn.Linear(model.ctx.emb, N_CLASSES).to(device) if beta_ctx > 0 else None
    if aux_ctx is not None:
        params += list(aux_ctx.parameters())
    # N2: the same kind of head on the time-frequency embedding (built last: runs without tfe unchanged)
    beta_tfe = float(tc.get("beta_aux_tfe", tc.get("beta_aux", 0.0))) if model.tfe is not None else 0.0
    aux_tfe = torch.nn.Linear(model.tfe.emb, N_CLASSES).to(device) if beta_tfe > 0 else None
    if aux_tfe is not None:
        params += list(aux_tfe.parameters())
    # N4: the forecasting head on the sequence output (training only, never saved); its initialisation comes
    # from its own seed, so the global RNG (dropout) and every other draw stay the twin's
    fc, head_fc = fc_cfg(tc), None
    if fc is not None:
        if getattr(tr, "FC", None) is None:
            raise ValueError("train.fc: the training sequences need their targets (run_split: forecast_targets)")
        with torch.random.fork_rng(devices=[]):        # CPU state only: torch.manual_seed would reseed CUDA too
            torch.default_generator.manual_seed(seed + 49979687)
            head_fc = torch.nn.Linear(model.head_b.in_features, tr.FC.shape[-1])
        head_fc = head_fc.to(device)
        params += list(head_fc.parameters())
        mse0 = float(tr.FC[tr.M].var(0, correction=0).mean())
        log(f"      N4: forecast head {model.head_b.in_features} -> {tr.FC.shape[-1]} (horizons {fc['h']} x "
            f"{fc['block']} windows), beta {fc['beta']}; MSE of the per-target mean {mse0:.3f}")
    # N5: head B's per-window CE weights on the evaluation windows (functions of the recording's onset; decoded
    # with ``ce_w_correction``); no random draws, so the data order and dropout stay the twin's
    cw, CW = ce_w_cfg(tc.get("ce_w")), None
    if cw is not None:
        CW = ce_weights(tr, cw)
        near, short = tr.M & (tr.Y < 90), tr.M & (tr.M.sum(1, keepdim=True) <= 60)
        log(f"      N5: head-B CE weights {cw['kind']} (gamma {cw['gamma']:g}): share of bins 0-1 "
            f"{float(CW[near].sum() / CW[tr.M].sum()):.3f} (uniform {float(near.sum() / tr.M.sum()):.3f}), "
            f"early-onset recordings (<= 60 windows) {float(CW[short].sum() / CW[tr.M].sum()):.3f} "
            f"(uniform {float(short.sum() / tr.M.sum()):.3f})")
    if model.ctx is not None:   # E19 (b): activation checkpointing of the context encoder (memory; same values)
        model.ctx.ckpt = bool(tc.get("ctx_ckpt", False))
    # U25: the context encoder over a training batch in chunks of ``ctx_chunk`` windows (memory: a 60-s context does not
    # fit the 8 GB card in one piece). Its batch norm then takes its training statistics per chunk. None = one piece.
    ctx_chunk = int(tc["ctx_chunk"]) if tc.get("ctx_chunk") else None
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    # E10: optional linear learning-rate warmup over the first ``warmup`` optimizer steps (0 = none)
    warmup, n_step = int(tc.get("warmup", 0)), 0
    # E23: cosine learning-rate decay over the fixed epochs' steps; mean of the last ``n_swa`` epochs' weights
    sched = tc.get("lr_sched")
    if sched and n_epochs is None:
        raise ValueError("train.lr_sched needs fixed epochs (train.es_frac: 0)")
    # N1: ``tr`` holds ``n_copy`` grid-shifted copies of its ``R0`` recordings; an epoch is one pass over the R0
    # recordings, each drawn as one copy (uniform, own generator), so the steps per epoch, the data order
    # (``gen``) and the epoch rule are those of the unshifted run (n_copy 1 draws nothing)
    R0, n_copy = tr.R0, tr.n_copy
    sgen = torch.Generator().manual_seed(seed + 15485863) if n_copy > 1 else None

    def batches():
        perm = torch.randperm(R0, generator=gen)
        cp = torch.randint(n_copy, (R0,), generator=sgen) if n_copy > 1 else None
        for i in range(0, R0, tc["batch_size"]):
            b = perm[i:i + tc["batch_size"]]
            yield (b if cp is None else b + R0 * cp[b]).to(device)

    total = (n_epochs or 0) * math.ceil(R0 / tc["batch_size"])
    lr_factor(1, warmup, total, sched)          # validates ``sched``
    n_swa, swa, n_avg = swa_epochs(tc, n_epochs), {}, 0
    # mixed precision for the CNN only (the GRU, heads and losses stay float32); evaluation is float32
    amp = bool(tc.get("amp", False)) and (model.cnn is not None or model.ctx is not None or model.tfe is not None) \
        and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    # E09: augmentation draws come from their own generators (runs without ``aug`` are unchanged);
    # the features of augmented windows use ``engine``'s standardization (the training fold's)
    aug = {k: v for k, v in (tc.get("aug") or {}).items() if v}
    agen = torch.Generator().manual_seed(seed + 7919)
    dgen = torch.Generator(device=device).manual_seed(seed + 7919) if aug.get("noise") else None
    fgen = torch.Generator().manual_seed(seed + 9001511) if aug.get("p_flip") else None     # U29: polarity flips
    if fgen is not None:
        log(f"      U29 polarity flip: all four channels of a training recording with probability {aug['p_flip']:g}")
    # U26: brief single-channel artifact bursts from the training recordings' own windows (own generators)
    burst = BurstBank(tr, aug["burst"], seed) if aug.get("burst") else None
    if burst is not None:
        log(f"      U26 bursts: bank of {len(burst.bank)} of {burst.n_pairs} (window, channel) pairs with |x - mean| >= "
            f"{burst.thr:.0f} uV, {burst.l_lo / SFREQ:g}-{burst.L / SFREQ:g} s, one per window with probability {burst.p:g}")
    # U2: every recording of a batch is streamed from a random cut (``TrimBatch``); own generator, so the data
    # order, the augmentation draws and the epoch rule stay those of the untrimmed twin (dropout masks do not:
    # a trimmed batch is shorter)
    tm = trim_cfg(tc.get("trim"))
    tgen, n_eval = None, None
    if tm is not None:
        if not aug:
            raise ValueError("train.trim (U2) needs train.aug: the inputs are recomputed from the trimmed stream")
        # U18: ``model.ctx`` needs nothing more. ``embed_ctx`` builds each slot's context from the valid slots of
        # the trimmed batch, which are a prefix of every row, so it is masked at the first delivered window
        if n_copy > 1 or cw is not None or head_fc is not None or tc.get("ext"):
            raise ValueError("train.trim (U2) with train.shift / ce_w / fc / ext is not implemented")
        if getattr(inp, "slow_z_all", None) is not None or (model.tfe is not None and model.tfe.ctx):
            raise ValueError("train.trim (U2) with model.slow or tfe.ctx is not implemented")
        tgen = torch.Generator().manual_seed(seed + 32452843)
        n_eval = tr.M.sum(1).cpu()
        log(f"      U2: streams trimmed at {len(tm['cuts'])} cuts {WIN_S * tm['cuts'][0]:g}..{WIN_S * tm['cuts'][-1]:g} s"
            f" (p_full {tm['p_full']:g}), keep >= {WIN_S * tm['keep_w']:g} s: "
            + ("every recording draws from its own valid cuts (draw: rec)" if tm["draw"] == "rec" else
               "a recording sits out in "
               f"{float(np.mean([(c > 0) & (n_eval.numpy() - c < tm['keep_w']) for c in tm['cuts']])) * (1 - tm['p_full']):.3f}"
               " of its draws"))

    def trimmed(b: torch.Tensor):
        """The batch's sequences, their index and the recordings that count: (tr, b, len(b)) without U2."""
        if tm is None:
            return tr, b, len(b)
        s = TrimBatch(tr, b, *trim_draw(n_eval[b.cpu()], tm, tgen))
        return s, slice(None), max(1, s.kept)

    # E15: post-N2 slots (tr.P) are extra class-0 examples, weighted per window relative to an evaluation
    # window and normalised by the batch's evaluation windows: ``ce_b`` in head B's CE, ``aux`` in the
    # CNN aux CE (head A never sees them: zero metric weight)
    pc = tc.get("post") or {}
    w_post_b = float(pc.get("ce_b", 0.0)) if tr.n_post else 0.0
    w_post_aux = float(pc.get("aux", 0.0)) if tr.n_post else 0.0
    # U26 (``post.first: {n, share}``): the first ``n`` post-N2 windows carry ``share`` of the post-onset aux
    # weight and the later ones the rest; a recording's ``post.n`` windows keep the total ``aux * post.n``
    pf = (pc.get("first") or None) if tr.n_post else None
    if pf is not None:
        n_all, n_first, share = int(pc.get("n", N_POST)), int(pf["n"]), float(pf["share"])
        assert 0 < n_first < n_all and 0.0 < share < 1.0, pf
        w_post_first = w_post_aux * n_all * share / n_first
        w_post_rest = w_post_aux * n_all * (1.0 - share) / (n_all - n_first)
        log(f"      U26 post-onset aux weights: {w_post_first:g} on the first {n_first} windows, {w_post_rest:g} on the "
            f"other {n_all - n_first} (total {w_post_aux * n_all:g} per recording, as {w_post_aux:g} on each)")

    def post_w(s, b, v: torch.Tensor) -> torch.Tensor:
        """Aux-loss weight of every valid slot: 1 on evaluation windows, the post-onset weight on post-N2 ones."""
        p = s.P[b]
        if pf is None:
            return torch.where(p[v], w_post_aux, 1.0)
        j = p.long().cumsum(1) - 1                  # a post slot's position after the last evaluation window
        return torch.where(p, torch.where(j < n_first, w_post_first, w_post_rest), 1.0)[v]

    # U26 (``ord: {thr, beta}``): binary cross-entropies of head B at the metric's bin edges. The class
    # probabilities on either side of each threshold are summed; training only, the decoder is unchanged
    oc, ord_idx = tc.get("ord") or None, []
    if oc is not None:
        ord_idx = [CLASS_EDGES.index(int(t)) for t in oc["thr"]]        # thresholds are class edges
        beta_ord = float(oc.get("beta", 0.3))
        assert all(0 < i < N_CLASSES for i in ord_idx) and beta_ord > 0, oc
        log(f"      U26 ordinal loss: y >= {', '.join(str(t) for t in oc['thr'])} s (classes >= "
            f"{', '.join(map(str, ord_idx))}), weight {beta_ord:g} x beta_ce each")
    # U27 (``distill: {dir, alpha[, aux]}``): on the evaluation windows head B's CE becomes
    # (1 - alpha) x CE(label) + alpha x CE(teacher's class probabilities, ``tr.Q``); with ``aux`` the window
    # encoders' aux CEs too. Post-N2 windows keep their label. Training only, no random draws
    dc = tc.get("distill") or None
    kd_alpha, kd_aux = (float(dc.get("alpha", 0.5)), bool(dc.get("aux", False))) if dc is not None else (0.0, False)
    if dc is not None:
        if tr.Q is None:
            raise ValueError("train.distill: the training sequences need their targets (run_split: distill_targets)")
        assert 0.0 <= kd_alpha <= 1.0 and CW is None and n_copy == 1, dc
        qm = tr.Q[tr.M]
        log(f"      U27 distillation: alpha {kd_alpha:g} on head B" + (" and the aux heads" if kd_aux else "")
            + f"; teacher's mean max probability {float(qm.max(-1).values.mean()):.3f}, its argmax is the label on "
            f"{float((qm.argmax(-1) == tr.C[tr.M]).float().mean()):.3f} of the windows")

    def aux_ce(lg: torch.Tensor, s, b, v: torch.Tensor) -> torch.Tensor:
        """Per-slot CE of an aux head over the valid slots ``v`` (U27 ``aux``: mixed with the teacher's on evaluation slots)."""
        ce = F.cross_entropy(lg, s.C[b][v], reduction="none")
        if not kd_aux:
            return ce
        return torch.where(s.M[b][v], (1.0 - kd_alpha) * ce + kd_alpha * soft_ce(lg, s.Q[b][v]), ce)
    # E22: BOAS headband windows (task_3.ext_boas, pseudo-Muse) train the CNN encoder only: ``mix`` adds
    # their aux CE (weight ``beta`` x ``beta_aux``) to every step from their own generators; ``init`` starts
    # the CNN and the aux head from a BOAS-pretrained state (pretrained once per seed if missing, with the
    # global RNG restored afterwards, so a fold trains the same either way). GRU, heads: Muse only.
    ec, ext = ext_cfg(tc), None
    if ec is not None:
        if n_copy > 1 or model.tfe is not None:
            raise ValueError("train.ext (E22) with train.shift (N1) or model.tfe (N2) is not implemented")
        if model.ctx is not None:
            raise ValueError("train.ext (E22) with model.ctx (E19 b) is not implemented")
        if aux is None or model.cnn.in_norm:
            raise ValueError("train.ext needs the CNN aux head (train.beta_aux > 0) and no cnn.in_norm")
        if ec["mode"] == "init":
            path = Path(ec["init"].format(seed=seed))
            if not path.exists():
                cuda = str(device).startswith("cuda")
                rng, crng = torch.get_rng_state(), torch.cuda.get_rng_state() if cuda else None
                ext_pretrain(cfg, seed, device, log)
                torch.set_rng_state(rng)
                if cuda:
                    torch.cuda.set_rng_state(crng)
            st = torch.load(path, weights_only=True, map_location=device)
            model.cnn.load_state_dict(st["cnn"])
            aux.load_state_dict(st["aux"])
            log(f"      E22 init: CNN + aux head from {path} ({st['epochs']} BOAS epochs, alpha {st['alpha']})")
        else:
            ext = ExtWindows(device, ec["alpha"])
            ext.match_onsets(tr.M.sum(1).cpu().numpy() * 5.0)     # the fold's training onsets (floor to 5 s)
            egen = torch.Generator().manual_seed(seed + 104729)
            eagen = torch.Generator().manual_seed(seed + 130363)
            edgen = torch.Generator(device=device).manual_seed(seed + 130363) if aug.get("noise") else None
            log(f"      E22 mix: {ext.n} BOAS windows ({ext.manifest['n_nights']} nights), {ec['batch']} per step, "
                f"beta {ec['beta']}, alpha {ec['alpha']}")
    best = {h: dict(score=np.inf, state=None, epoch=-1) for h in ("a", "b")}
    since = 0

    def aug_x(s, b, v: torch.Tensor) -> torch.Tensor:
        rw = torch.arange(v.shape[0], device=device)[:, None].expand_as(v)[v]
        return augment(s.X[s.G[b][v]], rw, v.shape[0], aug, agen, dgen, burst, fgen)

    for epoch in range(tc["max_epochs"] if es is not None else n_epochs):
        model.train()
        tot, tot_ext, n_ext, tot_fc, n_fc = 0.0, 0.0, 0, 0.0, 0
        for b in batches():
            s, b, nb = trimmed(b)       # U2: the batch as trimmed streams (s = tr, nb = len(b) without it)
            Z, x = (None if tm is not None else s.Z[b]), None
            v = s.V[b]
            if tm is not None and not bool(s.M.any()):      # every recording of the batch sits out
                continue
            if aug:
                x = aug_x(s, b, v)
                with torch.no_grad():
                    zv = inp.window_z(x)
                    if getattr(inp, "slow_z_all", None) is not None:     # E19 quick screen: clean slow inputs
                        zv = torch.cat([zv, inp.slow_z_all[s.G[b][v]]], -1)
                    Z = torch.zeros(*v.shape, zv.shape[-1], device=tr.Z.device, dtype=tr.Z.dtype)
                    Z[v] = zv
                    Z = inp.with_rel(Z)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                E, e_flat = embed(model, s, b, x=x)
                Ec, ec_flat = embed_ctx(model, s, b, chunk=ctx_chunk, x=x)
                Et, et_flat = embed_tfe(model, s, b, x=x)
            a, logits, _, *out = model(Z, s.E[b], e=None if E is None else E.float(),
                                       ectx=None if Ec is None else Ec.float(),
                                       etfe=None if Et is None else Et.float(), return_out=head_fc is not None)
            la = (s.W[b] * (a - s.Y[b]).abs()).sum() / nb
            m = s.M[b]
            if CW is None:
                lb = F.cross_entropy(logits[m], s.C[b][m])
            else:                       # N5: weighted mean over the batch's evaluation windows (mean weight 1)
                w_ce = CW[b][m]
                lb = (w_ce * F.cross_entropy(logits[m], s.C[b][m], reduction="none")).sum() / w_ce.sum()
            if dc is not None:          # U27: the teacher's posterior next to the label
                lb = (1.0 - kd_alpha) * lb + kd_alpha * soft_ce(logits[m], s.Q[b][m]).mean()
            loss = la / 100.0 + tc["beta_ce"] * lb
            if ord_idx:                 # U26: -log P(the true side) at each threshold, evaluation windows
                loss = loss + tc["beta_ce"] * beta_ord * ordinal_bce(logits[m], s.C[b][m], ord_idx)
            if head_fc is not None:     # N4: forecast the clean inputs 30 / 60 / 120 s ahead (evaluation windows)
                l_fc = F.mse_loss(head_fc(out[0][m]), tr.FC[b][m])
                loss = loss + fc["beta"] * l_fc
                tot_fc += float(l_fc.detach())
                n_fc += 1
            if w_post_b:
                p = s.P[b]
                loss = loss + tc["beta_ce"] * w_post_b * F.cross_entropy(
                    logits[p], s.C[b][p], reduction="sum") / m.sum()
            if aux is not None and tr.n_post:
                ce = aux_ce(aux(e_flat.float()), s, b, v)
                wv = post_w(s, b, v)
                loss = loss + beta_aux * (wv * ce).sum() / m.sum()
            elif aux is not None:       # without post windows V = M: the E04 loss, unchanged
                loss = loss + beta_aux * F.cross_entropy(aux(e_flat.float()), s.C[b][v])
            if aux_ctx is not None:     # E19 (b): the context encoder's per-window aux CE (post windows as aux)
                ce = aux_ce(aux_ctx(ec_flat.float()), s, b, v)
                wv = post_w(s, b, v) if tr.n_post else torch.ones_like(ce)
                loss = loss + beta_ctx * (wv * ce).sum() / m.sum()
            if aux_tfe is not None:     # N2: the time-frequency encoder's per-window aux CE (post windows as aux)
                ce = aux_ce(aux_tfe(et_flat.float()), s, b, v)
                wv = post_w(s, b, v) if tr.n_post else torch.ones_like(ce)
                loss = loss + beta_tfe * (wv * ce).sum() / m.sum()
            if ext is not None:         # E22 mix: a separate CNN pass, so batch norm normalises per domain
                xe, ce_ext = ext.batch(ec["batch"], egen, aug, eagen, edgen)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    ee = model.cnn(xe)
                l_ext = F.cross_entropy(aux(ee.float()), ce_ext)
                loss = loss + beta_aux * ec["beta"] * l_ext
                tot_ext += float(l_ext.detach())
                n_ext += 1
            opt.zero_grad(set_to_none=True)
            if warmup or sched:
                n_step += 1
                for g in opt.param_groups:
                    g["lr"] = tc["lr"] * lr_factor(n_step, warmup, total, sched)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(la.detach()) * nb
        if es is None:          # E21: fixed epochs, the last state counts
            if n_swa and epoch >= n_epochs - n_swa:      # E23: running mean of the end-of-epoch weights
                n_avg += 1
                with torch.no_grad():
                    for k, p in model.named_parameters():
                        if n_avg == 1:
                            swa[k] = p.detach().clone()
                        else:
                            swa[k] += (p.detach() - swa[k]) / n_avg
            if epoch % 5 == 0 or epoch == n_epochs - 1:
                log(f"      epoch {epoch:3d}: train L1 {tot / R0:7.2f}"
                    + (f" | BOAS aux CE {tot_ext / n_ext:.4f}" if n_ext else "")
                    + (f" | forecast MSE {tot_fc / n_fc:.4f}" if n_fc else "")
                    + (f" | lr {opt.param_groups[0]['lr']:.2e}" if sched else "")
                    + (f" | averaging {n_avg}/{n_swa}" if n_avg else ""))
            continue
        pr = predict_heads(model, es, engine, ce_w=cw)
        sc = {h: wbmae(pr[h], es) for h in ("a", "b")}
        improved = False
        for h in ("a", "b"):
            if sc[h] < best[h]["score"] - 1e-4:
                best[h] = dict(score=sc[h], state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                               epoch=epoch)
                improved = True
        since = 0 if improved else since + 1
        if epoch % 5 == 0 or improved:
            log(f"      epoch {epoch:3d}: train L1 {tot / R0:7.2f} | held-out A {sc['a']:.2f} B {sc['b']:.2f}"
                + (f" | forecast MSE {tot_fc / n_fc:.4f}" if n_fc else "") + f"{'  *' if improved else ''}")
        if since >= tc["patience"]:
            break
    if es is None:
        if n_swa:       # E23: the averaged weights, then batch-norm statistics refitted for them
            assert n_avg == n_swa
            with torch.no_grad():
                for k, p in model.named_parameters():
                    p.copy_(swa[k])

            def bn_batches():
                for b in batches():
                    s, b, _ = trimmed(b)        # U2: the statistics of the trimmed streams' windows
                    if tm is not None and not bool(s.V.any()):
                        continue
                    x = aug_x(s, b, s.V[b]) if aug else None

                    def run(s=s, b=b, x=x):
                        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                            embed(model, s, b, x=x)
                            embed_ctx(model, s, b, chunk=ctx_chunk, x=x)
                            embed_tfe(model, s, b, x=x)
                    yield run

            nb = refit_bn(model, bn_batches())
            log(f"      E23: weights averaged over the last {n_swa} of {n_epochs} epochs, "
                f"batch-norm statistics refitted on {nb} training batches")
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best = {h: dict(score=np.nan, state=state, epoch=n_epochs - 1) for h in ("a", "b")}
    return model, best


def phys_features(post: bool = False, device="cpu", cache_dir: Path = CACHE_DIR) -> np.ndarray:
    """E07: (N, 25) ``PhysioFeatures`` (all groups, float64) of every cached window, or of the E15
    post-N2 windows (``post``); computed once on ``device`` and cached."""
    path = Path(cache_dir) / f"feat_phys_v1{'_post' if post else ''}.npy"
    if path.exists():
        return np.load(path)
    if post:
        from task_3.data import load_post_cache
        X = load_post_cache(cache_dir)[0]
    else:
        X = load_cache(cache_dir)[0]
    pf = PhysioFeatures().to(device)
    out = np.empty((len(X), pf.n_out))
    with torch.no_grad():
        for s in range(0, len(X), 2048):
            out[s:s + 2048] = pf(torch.from_numpy(np.array(X[s:s + 2048])).to(device)).cpu().numpy()
    np.save(path, out)
    return out


def post_windows(recs: pd.DataFrame, X_np, pc: dict) -> tuple[dict, np.ndarray]:
    """E15: the post-N2 training windows (``data.build_post_cache``) as a dict(rid, j, Fe, g, n), and the
    raw windows with the post ones appended (rows ``g`` = len(X_np) + post row). ``j`` = 0..59 is the
    window's position after the recording's last evaluation window; ``pc["n"]`` (default 60) of them are
    used per training recording."""
    from task_3.data import load_post_cache
    from task_3.train_t1 import t1_features_post
    Xp, wp = load_post_cache()
    rid = wp.rec_id.to_numpy()
    n_win = recs.set_index("rec_id").n_windows.loc[rid].to_numpy()
    post = dict(rid=rid, j=wp.k.to_numpy() - n_win, Fe=t1_features_post(), g=len(X_np) + np.arange(len(wp)),
                n=int(pc.get("n", 60)))
    assert post["j"].min() == 0 and len(post["Fe"]) == len(wp)
    return post, np.concatenate([np.asarray(X_np, dtype=np.float32), np.asarray(Xp, dtype=np.float32)])


def post_features(recs: pd.DataFrame) -> dict:
    """N4: the post-N2 windows' rec_id, position ``j`` (0..59) after the recording's last evaluation window and
    137 window features (``t1_features_post``), as ``post_windows`` without their raw signal."""
    from task_3.data import load_post_cache
    from task_3.train_t1 import t1_features_post
    wp = load_post_cache()[1]
    rid = wp.rec_id.to_numpy()
    n_win = recs.set_index("rec_id").n_windows.loc[rid].to_numpy()
    out = dict(rid=rid, j=wp.k.to_numpy() - n_win, Fe=t1_features_post())
    assert out["j"].min() == 0 and out["j"].max() == N_POST - 1 and len(out["Fe"]) == len(wp)
    return out


def fc_cfg(tc: dict) -> dict | None:
    """N4: ``train.fc`` with its defaults, or None when it is off (absent, or ``beta`` 0)."""
    fc = tc.get("fc") or {}
    beta = float(fc.get("beta", 0.0))
    if not beta:
        return None
    h = [int(v) for v in fc.get("h", (6, 12, 24))]
    block = int(fc.get("block", 6))
    assert min(h) >= 1 and block >= 1 and max(h) + block <= N_POST + 1, (h, block)
    return dict(h=h, block=block, beta=beta)


def forecast_targets(s: Seqs, z_ev: torch.Tensor, post_z: dict, fc: dict) -> torch.Tensor:
    """N4: (R, N, len(h) x d) forecasting targets of the evaluation windows of sequences ``s`` (zeros elsewhere,
    on ``s``'s device). ``z_ev``: (N_all, d) the clean standardized target features of the cached windows (rows
    ``s.idx``); ``post_z``: rec_id -> (60, d) those of its post-N2 windows in stream order. Target h of window
    k = the mean of the recording's stream (evaluation, then post-N2 windows) over windows k + h .. k + h +
    block - 1, horizon-major."""
    H, B = fc["h"], fc["block"]
    d = z_ev.shape[1]
    T = torch.zeros(s.R, s.N, len(H) * d)
    for r, p in enumerate(s.pos):
        n = len(p)
        q = torch.as_tensor(post_z[s.rid[p[0]]])
        assert len(q) >= max(H) + B - 1, (len(q), H, B)
        seq = torch.cat([torch.as_tensor(z_ev[s.idx[p]]).double(), q.double()])
        cs = torch.cat([seq.new_zeros(1, d), seq.cumsum(0)])
        k = torch.arange(n)
        T[r, :n] = torch.cat([(cs[k + h + B] - cs[k + h]) / B for h in H], -1).float()
    return T.to(s.M.device)


def seq_forecast_targets(s: Seqs, z_all: torch.Tensor, stz: Standardizer, names: list, pf: dict,
                         fc: dict) -> torch.Tensor:
    """N4: ``forecast_targets`` of ``s`` from ``z_all`` (the clean standardized inputs of the cached windows, in
    ``names`` order) and the post-N2 windows ``pf`` (``post_features`` / ``post_windows``: rid, j, Fe),
    standardized by the split's ``stz``; the targets are the ``REL_FEATS`` columns."""
    cols = [names.index(c) for c in REL_FEATS]
    keep = np.flatnonzero(np.isin(pf["rid"], s.rid))
    zp, prid, pj = stz(pf["Fe"][keep])[:, cols], pf["rid"][keep], pf["j"][keep]
    post_z = {}
    for r in np.unique(prid):
        q = np.flatnonzero(prid == r)
        post_z[r] = zp[q[np.argsort(pj[q], kind="stable")]]
    return forecast_targets(s, z_all[:, cols], post_z, fc)


def run_fold(f, Fe, win, recs, folds, cfg, seed, device, out, log, X=None, post=None,
             phys=None, slow=None) -> tuple[dict, pd.DataFrame]:
    role = win.rec_id.map(folds.set_index("rec_id")[f"fold{f}"]).to_numpy()
    idx_tr, idx_te = np.flatnonzero(role == "train"), np.flatnonzero(role != "train")
    row, pred = run_split(f"fold{f}", idx_tr, idx_te, role[idx_te], 2026 + f, Fe, win, recs, cfg, seed,
                          device, out, log, t1_fold=f, X=X, post=post, phys=phys, slow=slow)
    return dict(fold=f, **row), pred.assign(fold=f)


def run_split(name, idx_tr, idx_te, role_te, es_seed, Fe, win, recs, cfg, seed, device, out, log,
              t1_fold=None, X=None, post=None, phys=None, slow=None) -> tuple[dict, pd.DataFrame]:
    """Train T2 on windows ``idx_tr`` (early stopping on a subject-held-out share of them) and predict
    ``idx_te``. ``role_te`` (seen/unseen per window) gives the sealed macro; None = one group.
    ``post`` (E15, see ``post_windows``): post-N2 windows, appended to the T2 training recordings only.
    ``phys`` (E07): dict(F, cols[, F_post]) cached physiology features (``phys_features``) and the
    columns of the configured groups."""
    rid, subj = win.rec_id.to_numpy(), win.subject_id.to_numpy()
    tr_recs = np.unique(rid[idx_tr])
    if cfg["t1_summary"]:
        if cfg["train"].get("trim"):
            raise NotImplementedError("train.trim (U2) with T1-summary inputs")
        if t1_fold is None:
            raise NotImplementedError("T1-summary inputs are only cached for the CV folds")
        st1 = t1_stack(t1_fold, idx_tr, idx_te, Fe, win, recs, cfg, log)
        summ_tr, summ_te, lprior = st1["summ_tr"], st1["summ_te"], st1["log_prior"]
    else:
        summ_tr = summ_te = None
        grid = T1Net().grid.numpy()
        n2 = recs.set_index("rec_id").n2_onset.loc[tr_recs].to_numpy()
        tm = trim_cfg(cfg["train"].get("trim"))
        # U2: the prior of the onset time measured from the first delivered window of a trimmed stream
        lprior = torch.from_numpy(log_prior(n2, grid, 40.0, 1e-6) if tm is None else trim_log_prior(n2, tm, grid))
    # the input pipeline is the bundle's (``T2Bundle`` without networks): standardization fitted on the
    # training windows (also applied to E09's augmented windows), E05 / E07 relative columns, E07 physiology
    mc = cfg["model"]
    inp = T2Bundle(0, rel=mc.get("rel"), phys=mc.get("phys"), rel2=mc.get("rel2"))
    engine = inp.engine
    engine.log_prior.copy_(lprior)
    stz = Standardizer(Fe[idx_tr], T1Net())
    stz.load_into(engine)
    if inp.phys is not None:
        fp = torch.from_numpy(phys["F"][idx_tr][:, phys["cols"]])
        inp.phys.mean.copy_(fp.mean(0))
        inp.phys.std.copy_(fp.std(0, correction=0).clamp_min(1e-6))

    slow_z = None
    if slow is not None:            # E19 quick screen: the clean slow inputs, standardized on the training windows
        assert post is None, "E19 slow inputs: no post-N2 windows (their 60-s context crosses N2)"
        s_mean, s_std = slow[idx_tr].mean(0), slow[idx_tr].std(0) + 1e-6
        slow_z = torch.from_numpy(np.clip((slow - s_mean) / s_std, -6.0, 6.0)).float()
        inp.slow_z_all = slow_z.to(device)          # train_fold: appended to the augmented windows' inputs

    def window_z(rows: np.ndarray, post_rows: bool = False) -> torch.Tensor:
        """Standardized window inputs (137 [+ n_phys] [+ 26 slow]) of cached windows ``rows``."""
        z = stz((post["Fe"] if post_rows else Fe)[rows])
        if inp.phys is not None:
            fp = torch.from_numpy((phys["F_post"] if post_rows else phys["F"])[rows][:, phys["cols"]])
            z = torch.cat([z, inp.phys.standardize(fp.to(inp.phys.mean.device)).cpu()], -1)
        if slow_z is not None:
            z = torch.cat([z, slow_z[rows]], -1)
        return z

    z_all = torch.zeros(len(Fe), len(inp.names) + (0 if slow_z is None else slow_z.shape[1]))
    used = np.unique(np.r_[idx_tr, idx_te])
    z_all[used] = window_z(used)
    inp = inp.to(device)
    # early-stopping split: a share of the training subjects (fixed per split); E21: none with es_frac 0
    tc = cfg["train"]
    rec_subj = recs.set_index("rec_id").subject_id.loc[tr_recs].to_numpy()
    n_epochs = fixed_epochs(tc, t1_fold, None if t1_fold is not None else name)
    if n_epochs is None:
        gss = GroupShuffleSplit(n_splits=1, test_size=tc["es_frac"], random_state=es_seed)
        _, b_r = next(gss.split(tr_recs.reshape(-1, 1), groups=rec_subj))
        es_recs = tr_recs[b_r]
    else:
        es_recs = tr_recs[:0]
    m_es = np.isin(rid[idx_tr], es_recs)
    m_tr = ~m_es
    if tc.get("subject_frac"):      # E21 (b): train on a share of the split's training subjects
        n_keep = math.floor(tc["subject_frac"] * len(np.unique(rec_subj)) + 0.5)
        pool_s = np.unique(rec_subj[~np.isin(tr_recs, es_recs)])
        assert n_keep <= len(pool_s), f"subject_frac {tc['subject_frac']}: {n_keep} > {len(pool_s)} subjects"
        keep = np.random.default_rng([seed, es_seed]).choice(pool_s, n_keep, replace=False)
        m_tr &= np.isin(subj[idx_tr], keep)
    pos_tr = np.flatnonzero(m_tr)
    pos_es = np.flatnonzero(m_es)
    post_tr = None
    if post is not None:    # E15: the first ``n`` post-N2 windows of the T2 training recordings
        keep = np.isin(post["rid"], rid[idx_tr[pos_tr]]) & (post["j"] < post["n"])
        post_tr = dict(rid=post["rid"][keep], z=window_z(np.flatnonzero(keep), post_rows=True), g=post["g"][keep])
    secs = list((tc.get("shift") or {}).get("secs") or [])
    n_shift = 0
    if secs:            # N1: grid-shifted copies of the T2 training recordings (training only; see shift_copies)
        assert X is not None and summ_tr is None and slow is None, "N1: needs raw windows, no T1 summary, no E19 slow"
        rids0 = pd.unique(rid[idx_tr[pos_tr]])
        n_tail = (len(X) - len(win)) // len(recs)
        assert n_tail in (1, N_POST) and len(win) + n_tail * len(recs) == len(X), (len(X), len(win), n_tail)
        win_v, a, b, o, pv = shift_copies(rids0, secs, recs, len(win), n_tail,
                                          post_n=post["n"] if post_tr is not None else 0)
        Xs = ShiftedX(X, np.r_[a, pv["a"]], np.r_[b, pv["b"]], np.r_[o, pv["o"]])
        n_shift = nv = len(win_v)
        g_v = len(X) + np.arange(nv + len(pv["rid"]))
        z_v = rows_z(inp, Xs, g_v)          # the fold's standardization, by the serving pipeline (as E09)
        cols = ["rec_id", "subject_id", "k", "y"]
        win_c = pd.concat([win[cols], win_v[cols]], ignore_index=True)
        if post_tr is not None:
            post_tr = dict(rid=np.r_[post_tr["rid"], pv["rid"]], z=torch.cat([post_tr["z"], z_v[nv:]]),
                           g=np.r_[post_tr["g"], g_v[nv:]])
        tr = Seqs(np.r_[idx_tr[pos_tr], len(win) + np.arange(nv)], torch.cat([z_all, z_v[:nv]]), None, win_c,
                  device, Xs, post=post_tr, g=np.r_[idx_tr[pos_tr], g_v[:nv]], n_copy=1 + len(secs))
        first = tr.rid[[p[0] for p in tr.pos]]
        assert (first == np.concatenate([rids0 + SHIFT_REC * c for c in range(tr.n_copy)])).all()
    else:
        tr = Seqs(idx_tr[pos_tr], z_all, None if summ_tr is None else summ_tr[pos_tr], win, device, X, post=post_tr)
    if tc.get("distill"):   # U27: the teacher's posterior of this split's training windows (task_3.distill_t2)
        if secs:
            raise ValueError("train.distill (U27) with train.shift (N1) is not implemented")
        dpath = Path(tc["distill"]["dir"])
        tr.Q = distill_targets(tr, (dpath if dpath.is_absolute() else CACHE_DIR / dpath) / f"{name}.pt")      # dir: under cache/
    fc = fc_cfg(tc)
    if fc is not None:      # N4: forecasting targets (clean standardized REL_FEATS, continued by the post-N2 windows)
        if secs:
            raise ValueError("train.fc (N4) with train.shift (N1) is not implemented")
        tr.FC = seq_forecast_targets(tr, z_all, stz, inp.names, post if post is not None else post_features(recs), fc)
    es = None if n_epochs is not None else Seqs(
        idx_tr[pos_es], z_all, None if summ_tr is None else summ_tr[pos_es], win, device, X)
    te = Seqs(idx_te, z_all, summ_te, win, device, X)
    for s in (tr, es, te):          # E05 / E07: relative columns after the window inputs
        if s is not None:
            s.Z = inp.with_rel(s.Z)
    n_rel = sum(m.n_out for m in (inp.rel, inp.rel2) if m is not None)
    log(f"{name}: T2 train {tr.R0} recs ({len(set(subj[idx_tr[pos_tr]]))} subjects), "
        + (f"{n_epochs} fixed epochs, " if es is None else
           f"early-stop {es.R} recs ({len(set(subj[idx_tr[pos_es]]))} subjects), ")
        + f"predict {te.R} recs" + (f", {inp.phys.n_out} physiology inputs" if inp.phys is not None else "")
        + (f", {n_rel} relative inputs" if n_rel else "")
        + (f", {tr.n_post} post-N2 training windows" if tr.n_post else "")
        + (f", N1: {tr.n_copy} grid copies per recording (late starts 0, {', '.join(f'{v:g}' for v in secs)} s; "
           f"{n_shift} shifted windows), one drawn per epoch" if secs else ""))
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    model, best = train_fold(tr, es, inp, cfg, seed, device, log, n_epochs=n_epochs)
    if str(device).startswith("cuda"):
        log(f"{name}: peak GPU memory in training {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
    preds = {}
    for h in ("a", "b"):
        model.load_state_dict(best[h]["state"])
        if not model.phase:          # E16: the saved weights must ignore the epoch phase exactly
            assert model.phase_weight_absmax() == 0.0, f"head {h}: phase weights {model.phase_weight_absmax()}"
        if not model.elapsed:        # U8: the same for the elapsed-time inputs
            assert model.elapsed_weight_absmax() == 0.0, f"head {h}: elapsed weights {model.elapsed_weight_absmax()}"
        preds[h] = te.flat(predict_heads(model, te, engine, heads=(h,), ce_w=ce_w_cfg(tc.get("ce_w")))[h])
    preds["ab"] = 0.5 * (preds["a"] + preds["b"])
    y, r = win.y.to_numpy()[idx_te], rid[idx_te]
    seen = None if role_te is None else role_te == "seen"
    row = dict(epoch_a=best["a"]["epoch"], epoch_b=best["b"]["epoch"],
               es_a=best["a"]["score"], es_b=best["b"]["score"])
    for h, p in preds.items():
        s = score(y, p, r, seen=seen)
        row.update({f"{h}_macro": s["macro"] if seen is not None else s["wbmae_rec_mean"],
                    f"{h}_seen": s.get("seen", np.nan), f"{h}_unseen": s.get("unseen", np.nan),
                    **{f"{h}_bin{b}": s[f"mae_bin{b}"] for b in range(4)}})
    fd = out / name
    fd.mkdir(parents=True, exist_ok=True)
    tm = trim_cfg(tc.get("trim"))
    if tm is not None and tm["eval_w"]:
        # U2: the evaluation recordings streamed from each cut of ``eval_s`` (clean inputs; elapsed time, the
        # baselines and the decision clock restart at the first kept window; recordings without a window left
        # are dropped at that cut). Head B: macro per cut -> metrics, log-probabilities -> trim_logp.pt
        model.load_state_dict(best["b"]["state"])
        k_te, tl, msg = win.k.to_numpy()[idx_te], {}, []
        for o in tm["eval_w"]:
            keep = k_te >= o
            ts = Seqs(idx_te[keep], z_all, None, win, device, X)
            ts.Z = inp.with_rel(ts.Z)
            lp = head_b_logp(model, ts)
            dec = ts.flat(torch.stack([decide_from_classes(engine, lp[:, k], k) for k in range(ts.N)], 1))
            sc = score(y[keep], dec, r[keep], seen=None if seen is None else seen[keep])
            row[f"trim{o}_b_macro"] = sc["macro"] if seen is not None else sc["wbmae_rec_mean"]
            row.update({f"trim{o}_b_bin{b}": sc[f"mae_bin{b}"] for b in range(4)})
            flat = torch.empty(int(keep.sum()), lp.shape[-1])
            for i, p in enumerate(ts.pos):
                flat[p] = lp[i, :len(p)].float().cpu()
            tl[o] = flat
            msg.append(f"{WIN_S * o:g} s {row[f'trim{o}_b_macro']:.3f} ({sc['n_rec']} recs)")
        row["trim_b_macro"] = float(np.mean([row[f"trim{o}_b_macro"] for o in tm["eval_w"]]))
        torch.save(dict(idx=torch.from_numpy(idx_te), cuts=torch.tensor(tm["eval_w"]), logp=tl), fd / "trim_logp.pt")
        log(f"{name}: head B on trimmed streams, cut -> macro: " + ", ".join(msg)
            + f" | mean {row['trim_b_macro']:.3f}")
    for h in ("a", "b"):
        torch.save(best[h]["state"], fd / f"weights_{h}.pt")
    norm = dict(feat_mean=stz.mean, feat_std=stz.std, log_prior=lprior.cpu())
    if inp.phys is not None:        # E07: the physiology standardization
        norm.update(phys_mean=inp.phys.mean.cpu(), phys_std=inp.phys.std.cpu())
    if slow_z is not None:          # E19: the slow inputs' standardization
        norm.update(slow_mean=torch.from_numpy(s_mean), slow_std=torch.from_numpy(s_std))
    torch.save(norm, fd / "norm.pt")
    log(f"{name}: W-bMAE A {row['a_macro']:.3f} (ep {row['epoch_a']}), B {row['b_macro']:.3f} "
        f"(ep {row['epoch_b']}), AB {row['ab_macro']:.3f} | bins A "
        f"{[round(row[f'a_bin{b}'], 1) for b in range(4)]} B {[round(row[f'b_bin{b}'], 1) for b in range(4)]}")
    pred = pd.DataFrame(dict(rec_id=r, k=win.k.to_numpy()[idx_te], y=y, pred_a=preds["a"], pred_b=preds["b"],
                             pred_ab=preds["ab"], role=role_te if role_te is not None else "test"))
    return row, pred


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", default="cv", help="cv | 0..4 | public (500 -> 40) | all (540) | record")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-epochs", type=int, default=None, help="override (smoke tests)")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.max_epochs is not None:
        cfg["train"]["max_epochs"] = args.max_epochs
        if cfg["train"]["es_frac"] == 0:        # E21 fixed epochs
            cfg["train"].update(epochs=args.max_epochs, epochs_mult=1.0)
            for k in ("epochs_public", "epochs_all"):
                cfg["train"].pop(k, None)
    tag = f"{cfg['tag']}_s{args.seed}"
    out = RUNS / cfg["exp"] / tag
    out.mkdir(parents=True, exist_ok=True)

    if args.fold == "record":
        m = json.loads((out / "metrics.json").read_text())
        for h in ("a", "b", "ab"):
            append_result(dict(date=dt.date.today().isoformat(), exp=cfg["exp"], tag=f"{tag}_{h}",
                               model=f"{cfg.get('model_name', 'T2 GRU')} head {h.upper()}", seeds=str(args.seed),
                               cv_macro=round(m[f"{h}_cv_macro"], 3), cv_sd=round(m[f"{h}_cv_sd"], 3),
                               seen=round(m[f"{h}_seen"], 3), unseen=round(m[f"{h}_unseen"], 3),
                               **{f"mae_bin{b}": round(m[f"{h}_bin{b}"], 2) for b in range(4)},
                               fold_macros=" ".join(f"{v:.2f}" for v in m[f"{h}_fold_macro"]),
                               git_sha=m["git_sha"][:12], notes=args.notes))
        print(f"appended {tag} heads a/b/ab to results.csv")
        return

    torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    logpath = out / f"log_{args.fold}.txt"
    logpath.write_text("")

    def log(msg):
        print(msg, flush=True)
        with open(logpath, "a") as fh:
            fh.write(msg + "\n")

    sha = git_sha()
    prov = dict(git_sha=sha, command="python -m task_3.train_t2 " + " ".join(sys.argv[1:]),
                config=str(args.config), seed=args.seed, device=args.device,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                date=dt.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname())
    if args.fold == "cv":
        (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "provenance": prov}, sort_keys=False))
    log(f"{tag} fold={args.fold} sha={sha} device={args.device}")
    X_np, win, recs = load_cache()
    Fe = t1_features()
    X, post, phys = None, None, None
    if cfg["train"].get("post"):    # E15: post-N2 training windows, rows len(X_np).. of the raw tensor
        post, X_np = post_windows(recs, X_np, cfg["train"]["post"])
        log(f"E15: {len(post['rid'])} post-N2 windows available, first {post['n']} per training recording")
    if cfg["model"].get("phys"):    # E07: cached physiology features (all groups) + the configured columns
        allnames = physio_names(PHYS_GROUPS)
        phys = dict(F=phys_features(device=args.device),
                    cols=[allnames.index(n) for n in physio_names(cfg["model"]["phys"]["groups"])])
        if post is not None:
            phys["F_post"] = phys_features(post=True, device=args.device)
        log(f"E07: physiology groups {cfg['model']['phys']['groups']}: {len(phys['cols'])} inputs")
    slow = None
    if cfg["model"].get("slow"):    # E19 quick screen: cached clean slow-band inputs (task_3.slowfeat)
        from task_3.slowfeat import SLOW_NAMES, cached_slow_features
        slow = cached_slow_features()
        log(f"E19: {len(SLOW_NAMES)} slow-band inputs (clean, not recomputed under augmentation)")
    if cfg["train"].get("shift") and post is None:
        # N1: each recording's first post-N2 window (it holds the samples up to N2) as its tail row
        # len(win) + rec_id (shift_copies)
        from task_3.data import load_post_cache
        tails = np.asarray(load_post_cache()[0][::N_POST], dtype=np.float32)
        X_np = np.concatenate([np.asarray(X_np, dtype=np.float32), tails])
        log(f"N1: {len(recs)} tail rows appended to the raw windows")
    if any(cfg["model"].get(k) for k in ("cnn", "ctx", "tfe")) or any(cfg["train"].get(k) for k in ("aug", "shift")):
        # (80,975 x 4 x 640 float32, 0.83 GB; + 32,400 post-N2 windows, 0.33 GB, with E15)
        X = torch.from_numpy(np.array(X_np, dtype=np.float32)).to(args.device)
        log(f"raw windows on {args.device}: {tuple(X.shape)}")
    folds = make_folds(recs)
    t0 = time.time()
    if args.fold in ("public", "all"):     # 500 public-train (held-out public test) or all 540 recordings
        rid = win.rec_id.to_numpy()
        tr_recs = recs.rec_id[recs.split == "train"] if args.fold == "public" else recs.rec_id
        idx_tr = np.flatnonzero(np.isin(rid, tr_recs.to_numpy()))
        idx_te = np.flatnonzero(np.isin(rid, recs.rec_id[recs.split == "test"].to_numpy()))
        row, pred = run_split(args.fold, idx_tr, idx_te, None, 2026 + (10 if args.fold == "public" else 20),
                              Fe, win, recs, cfg, args.seed, args.device, out, log, X=X, post=post, phys=phys,
                              slow=slow)
        pred.to_parquet(out / args.fold / "public_pred.parquet")
        (out / f"config_{args.fold}.yaml").write_text(yaml.safe_dump({**cfg, "provenance": prov}, sort_keys=False))
        m = dict(row, git_sha=sha, in_sample=args.fold == "all", n_train_recs=len(np.unique(rid[idx_tr])),
                 public_test=row["ab_macro"], wall_s=time.time() - t0)
        (out / f"metrics_{args.fold}.json").write_text(json.dumps(m, indent=1, default=float))
        log(f"public test ({'in-sample' if args.fold == 'all' else 'held out'}): A {row['a_macro']:.3f} "
            f"B {row['b_macro']:.3f} AB {row['ab_macro']:.3f}  [{time.time() - t0:.0f}s]")
        return
    rows, oofs = [], []
    for f in (range(5) if args.fold == "cv" else [int(args.fold)]):
        row, oof = run_fold(f, Fe, win, recs, folds, cfg, args.seed, args.device, out, log, X=X, post=post,
                            phys=phys, slow=slow)
        rows.append(row)
        oofs.append(oof)
        log(f"  [{time.time() - t0:.0f}s]")
    d = pd.DataFrame(rows)
    pd.concat(oofs, ignore_index=True).to_parquet(out / ("oof.parquet" if args.fold == "cv" else f"oof_fold{args.fold}.parquet"))
    if args.fold != "cv":
        return
    metrics = dict(git_sha=sha, wall_s=time.time() - t0, epoch_a=d.epoch_a.tolist(), epoch_b=d.epoch_b.tolist())
    for h in ("a", "b", "ab"):
        metrics.update({f"{h}_cv_macro": float(d[f"{h}_macro"].mean()), f"{h}_cv_sd": float(d[f"{h}_macro"].std()),
                        f"{h}_seen": float(d[f"{h}_seen"].mean()), f"{h}_unseen": float(d[f"{h}_unseen"].mean()),
                        f"{h}_fold_macro": d[f"{h}_macro"].round(4).tolist(),
                        **{f"{h}_bin{b}": float(d[f"{h}_bin{b}"].mean()) for b in range(4)}})
    tcols = [c for c in d.columns if c.startswith("trim")]      # U2: head B on trimmed evaluation streams
    for c in tcols:
        metrics[f"{c}_cv"] = float(d[c].mean())
        if c.endswith("_macro"):
            metrics[f"{c}_fold"] = d[c].round(4).tolist()
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    if "trim_b_macro" in d:
        log("CV head  B on trimmed streams: " + ", ".join(
            f"{WIN_S * int(c[4:-8]):g} s {d[c].mean():.3f}" for c in tcols if c.endswith("_b_macro") and c != "trim_b_macro")
            + f" | mean {d.trim_b_macro.mean():.3f} (sd {d.trim_b_macro.std():.2f})")
    for h in ("a", "b", "ab"):
        log(f"CV head {h.upper():>2}: macro {metrics[f'{h}_cv_macro']:.3f} (sd {metrics[f'{h}_cv_sd']:.2f}) seen "
            f"{metrics[f'{h}_seen']:.2f} unseen {metrics[f'{h}_unseen']:.2f} bins "
            f"{[round(metrics[f'{h}_bin{b}'], 1) for b in range(4)]}")


if __name__ == "__main__":
    main()
