"""T1 streaming model: per-window evidence, Bayesian accumulation over the onset time, exact decision.

Self-contained (torch, numpy and the standard library only). ``task_3.package``
inlines this file verbatim into ``submission.py``, and training
(``task_3.train_t1``) runs the very same code, so features, evidence and the
decision have no train/serve skew.

Per call (one 5-s window, ``B = 1``):

1. **Window features** (``WindowFeatures``): the 137 hand-crafted features of
   ``task_3.features`` (band powers, Hjorth, SEF90, DC, mains, inter-channel
   correlations), computed in float64 torch.
2. **Evidence** (``T1Net.evidence``): fixed transform (log of positive
   heavy-tailed features, signed log of DC), z-score with training statistics,
   clamp, then M stacked MLPs (137 -> H -> 17), temperature-scaled; their mean
   log-probability over 17 time-to-onset classes.
3. **Accumulation** over the absolute onset time T (grid 0..T_max s, step 5):
   ``S_k(T) = lam * S_{k-1}(T) + log p_k(c(T - t_k)) - log pi(c(T - t_k))``,
   ``log post_k(T) = log prior(T) + alpha * S_k(T)`` for ``T >= t_k``.
4. **Exact Bayes decision** for the per-recording W-bMAE: the weighted median
   of ``min(T - t_k, 600)`` under ``post_k(T) * w_bin / n_bin(T) / W(T)``.

The streaming state is the vector ``S`` and the step count. ``T1Stream``
shares the frozen ``T1Net`` between copies (``__deepcopy__`` copies only the
state), so the per-recording ``copy.deepcopy`` of the evaluator is cheap.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

SFREQ = 128
WIN = 640
STEP = 5.0                      # seconds per window
CAP = 600.0                     # target cap
CLAMP_UV = 1e5                  # input safety clamp (real data stays below 2,000 uV)
CH_NAMES = ("TP9", "AF7", "AF8", "TP10")
DERIV_NAMES = (*CH_NAMES, "AF7-AF8", "TP9-TP10")
BANDS = (("so", 0.3, 1.0), ("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 12.0),
         ("sigma", 12.0, 15.0), ("beta", 15.0, 30.0), ("gamma", 30.0, 45.0))
CORR_PAIRS = ((0, 3), (1, 2), (0, 1), (2, 3))
# 16 classes [e_i, e_i+1) of the time to onset, finer near onset, plus "capped" (>= 600 s)
CLASS_EDGES = (0, 10, 20, 30, 40, 50, 60, 75, 90, 120, 150, 200, 250, 300, 400, 500, 600)
N_CLASSES = len(CLASS_EDGES)
METRIC_EDGES = (40.0, 90.0, 300.0)
METRIC_WEIGHTS = (10.0, 5.0, 3.0, 1.0)


def feature_names() -> list[str]:
    """Column order, identical to ``task_3.features.window_features``."""
    names = []
    for cn in DERIV_NAMES:
        names.append(f"{cn}_logtot")
        for b, _, _ in BANDS:
            names += [f"{cn}_log_{b}", f"{cn}_rel_{b}"]
        names += [f"{cn}_std", f"{cn}_maxabs", f"{cn}_mob", f"{cn}_cplx", f"{cn}_sef90"]
    for cn in CH_NAMES:
        names += [f"{cn}_dc", f"{cn}_line60", f"{cn}_line50"]
    names += [f"corr_{CH_NAMES[a]}_{CH_NAMES[b]}" for a, b in CORR_PAIRS]
    names.append("alpha_theta_front")
    return names


N_FEAT = len(feature_names())   # 137


class WindowFeatures(nn.Module):
    """(B, 4, 640) microvolts -> (B, 137) float64 features."""

    def __init__(self):
        super().__init__()
        freqs = np.fft.rfftfreq(WIN, 1.0 / SFREQ)
        tot = (freqs >= 0.3) & (freqs < 45.0)
        cols = [(freqs >= lo) & (freqs < hi) for _, lo, hi in BANDS]
        cols += [tot, np.abs(freqs - 60) < 0.5, np.abs(freqs - 50) < 0.5]
        self.register_buffer("hann", torch.tensor(np.hanning(WIN), dtype=torch.float64))
        self.register_buffer("sum_mat", torch.tensor(np.stack(cols, 1), dtype=torch.float64))
        self.register_buffer("tot_idx", torch.tensor(np.flatnonzero(tot)))
        self.register_buffer("tot_freqs", torch.tensor(freqs[tot], dtype=torch.float64))
        # channel pairs of the correlation features, vectorised (non-persistent: old state dicts still load)
        self.register_buffer("corr_a", torch.tensor([a for a, _ in CORR_PAIRS]), persistent=False)
        self.register_buffer("corr_b", torch.tensor([b for _, b in CORR_PAIRS]), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float64)
        d = torch.cat([x, (x[:, 1] - x[:, 2])[:, None], (x[:, 0] - x[:, 3])[:, None]], 1)
        dc = d.mean(-1)
        d = d - dc[..., None]
        p = torch.fft.rfft(d * self.hann, dim=-1).abs() ** 2               # (B, 6, 321)
        sums = p @ self.sum_mat                                              # (B, 6, 10)
        tot = sums[..., 7] + 1e-6
        band = sums[..., :7] + 1e-6
        logb = torch.log(band)
        lr = torch.stack([logb, band / tot[..., None]], -1).flatten(-2)     # log_b, rel_b interleaved
        std = d.std(-1, correction=0)
        d1 = torch.diff(d, dim=-1)
        d2 = torch.diff(d1, dim=-1)
        v0 = d.var(-1, correction=0) + 1e-6
        v1 = d1.var(-1, correction=0) + 1e-6
        v2 = d2.var(-1, correction=0) + 1e-6
        mob = torch.sqrt(v1 / v0)
        cplx = torch.sqrt(v2 / v1) / mob
        cs = torch.cumsum(p[..., self.tot_idx], -1)
        sef = self.tot_freqs[(cs >= 0.9 * cs[..., -1:]).to(torch.float32).argmax(-1)]
        per = torch.cat([torch.log(tot)[..., None], lr, std[..., None], d.abs().amax(-1)[..., None],
                         mob[..., None], cplx[..., None], sef[..., None]], -1)   # (B, 6, 20)
        raw = torch.cat([dc[:, :4, None], torch.log(sums[:, :4, 8:10] + 1e-6)], -1)   # (B, 4, 3): dc, 60, 50 Hz
        z = d[:, :4] / (std[:, :4, None] + 1e-6)
        corr = (z[:, self.corr_a] * z[:, self.corr_b]).mean(-1)                     # (B, 6) CORR_PAIRS
        atf = (logb[:, 1, 3] + logb[:, 2, 3] - logb[:, 1, 2] - logb[:, 2, 2]) / 2
        return torch.cat([per.flatten(1), raw.flatten(1), corr, atf[:, None]], 1)


def _transform_masks() -> tuple[np.ndarray, np.ndarray]:
    names = feature_names()
    log_mask = np.array([n.endswith(("_std", "_maxabs", "_cplx")) for n in names])
    slog_mask = np.array([n.endswith("_dc") for n in names])
    return log_mask, slog_mask


def transform_features(f: torch.Tensor, log_mask: torch.Tensor, slog_mask: torch.Tensor) -> torch.Tensor:
    """Fixed, monotone per-feature transform applied before the z-score."""
    f = torch.where(log_mask, torch.log(f.clamp_min(1e-3)), f)
    return torch.where(slog_mask, torch.sign(f) * torch.log1p(f.abs()), f)


def bin_counts(T: float) -> np.ndarray:
    """Windows per metric bin of a recording whose first N2 is at T seconds."""
    k = np.arange(int(np.floor(T / STEP + 1e-9)))
    y = np.clip(T - STEP * (k + 1), 0, CAP)
    return np.bincount(np.digitize(y, METRIC_EDGES), minlength=4)


class T1Net(nn.Module):
    """Frozen weights and buffers of the T1 model (no streaming state)."""

    def __init__(self, n_members: int = 1, hidden: int = 128, t_max: float = 2400.0,
                 zclip: float = 6.0):
        super().__init__()
        self.zclip = float(zclip)
        self.features = WindowFeatures()
        log_mask, slog_mask = _transform_masks()
        self.register_buffer("log_mask", torch.tensor(log_mask))
        self.register_buffer("slog_mask", torch.tensor(slog_mask))
        self.register_buffer("feat_mean", torch.zeros(N_FEAT, dtype=torch.float64))
        self.register_buffer("feat_std", torch.ones(N_FEAT, dtype=torch.float64))
        m, h, c = n_members, hidden, N_CLASSES
        self.register_buffer("w1", torch.zeros(m, N_FEAT, h))
        self.register_buffer("b1", torch.zeros(m, 1, h))
        self.register_buffer("w2", torch.zeros(m, h, c))
        self.register_buffer("b2", torch.zeros(m, 1, c))
        self.register_buffer("inv_temp", torch.ones(m, 1, 1))
        # decision buffers (float64)
        grid = np.arange(0.0, t_max + STEP / 2, STEP)
        nb = np.array([bin_counts(T) for T in grid], dtype=np.float64)              # (G, 4)
        bw = np.asarray(METRIC_WEIGHTS)
        wsum = np.array([bw[n > 0].sum() if n.sum() else 1.0 for n in nb])
        w_tab = bw[None] / np.maximum(nb, 1.0) / wsum[:, None]
        self.register_buffer("grid", torch.tensor(grid, dtype=torch.float64))
        self.register_buffer("w_flat", torch.tensor(w_tab.reshape(-1), dtype=torch.float64))
        self.register_buffer("g4", torch.arange(len(grid)) * 4)
        self.register_buffer("class_edges", torch.tensor(CLASS_EDGES, dtype=torch.float64))
        self.register_buffer("metric_edges", torch.tensor(METRIC_EDGES, dtype=torch.float64))
        self.register_buffer("log_prior", torch.full((len(grid),), -np.log(len(grid)), dtype=torch.float64))
        self.register_buffer("log_pi", torch.full((c,), -np.log(c), dtype=torch.float64))
        self.register_buffer("alpha", torch.tensor(0.1, dtype=torch.float64))
        self.register_buffer("lam", torch.tensor(0.9, dtype=torch.float64))

    # ---- evidence -------------------------------------------------------
    def standardize(self, f: torch.Tensor) -> torch.Tensor:
        z = (transform_features(f.to(torch.float64), self.log_mask, self.slog_mask)
             - self.feat_mean) / self.feat_std
        return torch.nan_to_num(z, nan=0.0).clamp(-self.zclip, self.zclip).to(torch.float32)

    def evidence_from_z(self, z: torch.Tensor) -> torch.Tensor:
        """(B, 137) standardized float32 -> (B, C) float64 mean member log-probability."""
        h = torch.relu(torch.matmul(z[None], self.w1) + self.b1)                  # (M, B, H)
        logits = (torch.matmul(h, self.w2) + self.b2) * self.inv_temp           # (M, B, C)
        return torch.log_softmax(logits.to(torch.float64), -1).mean(0)

    def evidence(self, x: torch.Tensor) -> torch.Tensor:
        return self.evidence_from_z(self.standardize(self.features(x)))

    # ---- accumulation and decision ----------------------------------------
    def accumulate(self, S: torch.Tensor, logp: torch.Tensor, t: torch.Tensor,
                   lam: torch.Tensor | None = None) -> torch.Tensor:
        """S: (..., G); logp: (..., C); t: (...) seconds at the end of the current window."""
        lam = self.lam if lam is None else lam
        y = self.grid - t[..., None]
        c = (torch.bucketize(y.clamp_min(0.0), self.class_edges, right=True) - 1).clamp(0, N_CLASSES - 1)
        L = torch.gather(torch.nan_to_num(logp, nan=0.0) - self.log_pi, -1, c)
        return lam * S + torch.where(y >= 0, L, torch.zeros((), dtype=L.dtype, device=L.device))

    def decide(self, S: torch.Tensor, t: torch.Tensor, alpha: torch.Tensor | None = None) -> torch.Tensor:
        """Exact Bayes point for the per-recording W-bMAE; returns shape S.shape[:-1]."""
        alpha = self.alpha if alpha is None else alpha
        y = self.grid - t[..., None]
        # T >= t (onset not reached yet); past the grid end keep its last point
        valid = y >= torch.minimum(y.amax(-1, keepdim=True), torch.zeros((), dtype=y.dtype, device=y.device))
        yc = y.clamp(0.0, CAP)
        lp = torch.where(valid, self.log_prior + alpha * S, torch.full((), -torch.inf, dtype=S.dtype,
                                                                         device=S.device))
        post = torch.softmax(lp, -1)
        b = torch.bucketize(yc, self.metric_edges, right=True)
        wt = post * self.w_flat[self.g4 + b]
        cw = torch.cumsum(wt, -1)
        idx = torch.searchsorted(cw, cw[..., -1:] * 0.5).clamp_max(cw.shape[-1] - 1)
        yc = yc.expand(wt.shape)
        return torch.nan_to_num(torch.gather(yc, -1, idx).squeeze(-1), nan=0.0).clamp(0.0, CAP)

    def summary(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Posterior summary of the remaining time y = min(T - t, 600) -> (..., 6):
        P(y < 40), P(y < 90), P(y < 300) and the 10/50/90% quantiles of y / 600 (T2 inputs)."""
        y = self.grid - t[..., None]
        valid = y >= torch.minimum(y.amax(-1, keepdim=True), torch.zeros((), dtype=y.dtype, device=y.device))
        yc = y.clamp(0.0, CAP)
        lp = torch.where(valid, self.log_prior + self.alpha * S, torch.full((), -torch.inf, dtype=S.dtype,
                                                                              device=S.device))
        post = torch.softmax(lp, -1)
        probs = [(post * (yc < v)).sum(-1) for v in (40.0, 90.0, 300.0)]
        cw = torch.cumsum(post, -1)
        yq = yc.expand(post.shape)
        qs = [torch.gather(yq, -1, torch.searchsorted(cw, torch.full_like(cw[..., :1], q))
                           .clamp_max(cw.shape[-1] - 1)).squeeze(-1) / CAP for q in (0.1, 0.5, 0.9)]
        return torch.nan_to_num(torch.stack(probs + qs, -1), nan=0.0)

    def config(self) -> dict:
        return dict(module="task_3.model_t1", version="t1v1", n_members=self.w1.shape[0],
                    hidden=self.w1.shape[2], t_max=float(self.grid[-1]), zclip=self.zclip)


class T1Stream:
    """What ``load_model`` returns: ``reset_state`` / ``predict`` over a shared ``T1Net``."""

    def __init__(self, net: T1Net):
        self.net = net
        self.reset_state()

    def reset_state(self):
        self.k = 0
        self.S = torch.zeros_like(self.net.grid)

    def __deepcopy__(self, memo):
        new = copy.copy(self)            # shares the frozen net
        new.S = self.S.clone()
        return new

    @torch.inference_mode()
    def predict(self, X: torch.Tensor) -> torch.Tensor:
        net = self.net
        x = torch.nan_to_num(X.to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
        logp = net.evidence(x.clamp(-CLAMP_UV, CLAMP_UV))                 # (B, C)
        out = []
        for i in range(x.shape[0]):     # B = 1 in streamed evaluation; rows are consecutive windows
            self.k += 1
            t = torch.tensor(STEP * self.k, dtype=torch.float64, device=x.device)
            self.S = net.accumulate(self.S, logp[i], t)
            out.append(net.decide(self.S, t))
        return torch.stack(out).to(torch.float32)


def decode_padded(net: T1Net, logp: torch.Tensor, alphas: torch.Tensor,
                  lam: torch.Tensor | None = None) -> torch.Tensor:
    """Batch twin of ``T1Stream``: (R, N, C) evidence of R recordings padded to N windows ->
    (A, R, N) predictions for each alpha in ``alphas`` (same accumulate/decide code)."""
    R, N, _ = logp.shape
    S = torch.zeros(R, len(net.grid), dtype=torch.float64, device=logp.device)
    out = torch.empty(len(alphas), R, N, dtype=torch.float64, device=logp.device)
    a = alphas.to(torch.float64).reshape(-1, 1, 1)
    for k in range(N):
        t = torch.full((R,), STEP * (k + 1), dtype=torch.float64, device=logp.device)
        S = net.accumulate(S, logp[:, k], t, lam)
        out[:, :, k] = net.decide(S[None], t, a)
    return out


def summarize_padded(net: T1Net, logp: torch.Tensor) -> torch.Tensor:
    """(R, N, C) evidence -> (R, N, 6) causal posterior summaries (``T1Net.summary`` at every step)."""
    R, N, _ = logp.shape
    S = torch.zeros(R, len(net.grid), dtype=torch.float64, device=logp.device)
    out = torch.empty(R, N, 6, dtype=torch.float64, device=logp.device)
    for k in range(N):
        t = torch.full((R,), STEP * (k + 1), dtype=torch.float64, device=logp.device)
        S = net.accumulate(S, logp[:, k], t)
        out[:, k] = net.summary(S, t)
    return out


def load_model_dir(path, device="cpu"):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    net = T1Net(n_members=cfg["n_members"], hidden=cfg["hidden"], t_max=cfg["t_max"],
                zclip=cfg["zclip"])
    net.load_state_dict(torch.load(path / "weights.pt", map_location="cpu", weights_only=True))
    return T1Stream(net.to(device).eval())
