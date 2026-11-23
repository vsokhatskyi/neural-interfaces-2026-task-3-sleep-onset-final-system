"""T2: regularised causal GRU over per-window inputs, with a regression and a distributional head.

Per window k (t = 5 (k + 1) s elapsed):

* ``z``: the 137 standardized T1 window features (``T1Net.standardize``), input dropout, then a
  linear projection to ``proj`` dimensions;
* ``extra``: capped elapsed time (``min(t, 1800) / 1800``, ``log1p(t / 60) / log1p(30)``), the 30-s
  epoch phase one-hot of ``(k + 1) mod 6`` and, optionally, T1's causal posterior summary
  (``T1Net.summary``: P(y < 40 / 90 / 300), 10/50/90% quantiles of y / 600).

A one-layer GRU integrates the whole past of the recording. Head A outputs ``600 * sigmoid`` and is
trained with the metric-weighted L1; head B outputs logits over the 17 time-to-onset classes of T1 and
is decoded with the exact W-bMAE Bayes rule over the onset time T (``decide_from_classes``).

Streaming (``T2Stream`` over a frozen ``T2Bundle``): one GRU step per window and recording state =
the GRU hidden states and the step count. The bundle averages S seeds; per seed it holds the head-A and
the head-B snapshot of the same training run (early stopping keeps the best state per head), and the
output is the mean over seeds of (A + B) / 2, exactly the CV recipe (``bundle_predict`` is its batch twin).

Builds on ``task_3.model_t1`` (features, standardization, decision tables); ``task_3.package`` inlines
both modules into one ``submission.py``.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from task_3.model_t1 import (
    CAP,
    CH_NAMES,
    CLAMP_UV,
    CLASS_EDGES,
    N_CLASSES,
    N_FEAT,
    SFREQ,
    STEP,
    WIN,
    T1Net,
    feature_names,
)

N_PHASE = 6
N_SUMMARY = 6
# E05: features whose sleeper-relative versions T2 may see (log band powers of the 4 channels,
# HEOG slow power, frontal alpha/theta); TP9/TP10 gamma doubles as temporal EMG
REL_FEATS = tuple(f"{c}_log_{b}" for c in CH_NAMES for b in ("theta", "alpha", "sigma", "beta", "gamma")) \
    + ("AF7-AF8_log_so", "AF7-AF8_log_delta", "alpha_theta_front")
REL_KINDS = ("med", "ema", "max", "min")


PHYS_GROUPS = ("spindle", "sw", "eog", "emg")


def physio_names(groups=PHYS_GROUPS) -> list[str]:
    """Column names of ``PhysioFeatures(groups)``, in output order (groups in ``PHYS_GROUPS`` order)."""
    cols = dict(spindle=[f"sp_rmax_{c}" for c in CH_NAMES] + [f"sp_burst_{c}" for c in CH_NAMES],
                sw=[f"sw_ptp_{c}" for c in CH_NAMES] + ["sw_ptp_front", "sw_neg_front"],
                eog=["eog_sem_ptp", "eog_vel99", "eog_n_fast", "eog_n_blink", "eog_blink_amp"],
                emg=[f"emg_hi_{c}" for c in CH_NAMES] + ["emg_ratio_TP9", "emg_ratio_TP10"])
    return [n for g in PHYS_GROUPS if g in groups for n in cols[g]]


class PhysioFeatures(nn.Module):
    """E07 physiology features of each 5-s window (stateless, float64): (B, 4, 640) uV -> (B, n_out).

    Per-window demean; derivations TP9, AF7, AF8, TP10, HEOG = AF7 - AF8, VEOG = (AF7 + AF8) / 2.
    Band-passed signals come from an FFT mask on the window reflect-padded by 2.5 s on each side
    (no wrap-around edge transients). Groups (``PHYS_GROUPS``; ``physio_names`` gives the columns):

    * ``spindle``: per channel, the 0.5-s moving power of 11-16 Hz over that of 4-30 Hz: log of its max
      over the window, and log of max / median of the 11-16 Hz moving power (burstiness);
    * ``sw`` (slow waves, K-complexes): log1p peak-to-peak of the 0.5-2 Hz signal of the 4 channels and
      of the frontal mean (VEOG), and log1p of the frontal mean's largest negative 0.5-2 Hz deflection;
    * ``eog``: log1p peak-to-peak of the 0.2-0.6 Hz HEOG (slow eye movements); of the 99th percentile
      of the 0.2-8 Hz HEOG velocity (uV/s); of the number of fast HEOG deflections (velocity rising
      above 1000 uV/s); of the number of blinks (0.5-8 Hz VEOG peaks above 50 uV, 0.4 s apart); of the
      largest 0.5-8 Hz VEOG value;
    * ``emg``: log power at 45-55 Hz without 49.5-50.5 Hz mains (Hann window, as the T1 features) of the
      4 channels, and for TP9 / TP10 its log ratio to the 30-45 Hz power (flat EMG vs falling EEG).

    ``standardized`` z-scores with the buffers ``mean`` / ``std`` (fitted on training windows, kept in
    the weights) and clamps to +-``zclip``, like ``T1Net.standardize``.
    """

    PAD = 320

    def __init__(self, groups=PHYS_GROUPS, zclip: float = 6.0):
        super().__init__()
        groups = [groups] if isinstance(groups, str) else list(groups)
        assert groups and set(groups) <= set(PHYS_GROUPS), groups
        self.groups = tuple(g for g in PHYS_GROUPS if g in groups)
        self.n_out = len(physio_names(self.groups))
        self.zclip = float(zclip)
        fp = np.fft.rfftfreq(WIN + 2 * self.PAD, 1.0 / SFREQ)
        for k, (lo, hi) in dict(sigma=(11.0, 16.0), broad=(4.0, 30.0), sw=(0.5, 2.0), sem=(0.2, 0.6),
                                eog=(0.2, 8.0), veog=(0.5, 8.0)).items():
            self.register_buffer(f"m_{k}", torch.tensor((fp >= lo) & (fp < hi), dtype=torch.float64),
                                 persistent=False)
        f = np.fft.rfftfreq(WIN, 1.0 / SFREQ)
        hi = ((f >= 45.0) & (f < 49.5)) | ((f >= 50.5) & (f < 55.0))
        self.register_buffer("m_emg", torch.tensor(hi, dtype=torch.float64), persistent=False)
        self.register_buffer("m_gamma", torch.tensor((f >= 30.0) & (f < 45.0), dtype=torch.float64),
                             persistent=False)
        self.register_buffer("hann", torch.tensor(np.hanning(WIN), dtype=torch.float64), persistent=False)
        self.register_buffer("mean", torch.zeros(self.n_out, dtype=torch.float64))
        self.register_buffer("std", torch.ones(self.n_out, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float64)
        x = x - x.mean(-1, keepdim=True)
        d = torch.cat([x, (x[:, 1] - x[:, 2])[:, None], (0.5 * (x[:, 1] + x[:, 2]))[:, None]], 1)
        out = []
        if {"spindle", "sw", "eog"} & set(self.groups):
            P, n = self.PAD, WIN + 2 * self.PAD
            spec = torch.fft.rfft(nn.functional.pad(d, (P, P), mode="reflect"), dim=-1)    # (B, 6, 641)

            def band(mask, ch):
                return torch.fft.irfft(spec[:, ch] * mask, n=n, dim=-1)[..., P:P + WIN]

            def lg(v):
                return torch.log1p(v.clamp_min(0.0))
        if "spindle" in self.groups:
            es = nn.functional.avg_pool1d(band(self.m_sigma, slice(0, 4)) ** 2, 64, 8)     # (B, 4, 73)
            eb = nn.functional.avg_pool1d(band(self.m_broad, slice(0, 4)) ** 2, 64, 8)
            med = es.sort(-1).values[..., es.shape[-1] // 2]
            out += [torch.log((es / (eb + 1e-3)).amax(-1) + 1e-3), torch.log((es.amax(-1) + 1e-3) / (med + 1e-3))]
        if "sw" in self.groups:
            sw = band(self.m_sw, [0, 1, 2, 3, 5])                                           # (B, 5, 640)
            out += [lg(sw.amax(-1) - sw.amin(-1)), lg(-sw[:, 4].amin(-1))[:, None]]
        if "eog" in self.groups:
            sem = band(self.m_sem, 4)
            he = band(self.m_eog, 4)
            vel = (he[:, 1:] - he[:, :-1]).abs() * SFREQ                                    # (B, 639) uV/s
            fast = vel > 1000.0
            ve = band(self.m_veog, 5)
            peak = (ve == nn.functional.max_pool1d(ve[:, None], 51, 1, 25)[:, 0]) & (ve > 50.0)
            out.append(torch.stack([lg(sem.amax(-1) - sem.amin(-1)),
                                    lg(vel.sort(-1).values[:, int(0.99 * (WIN - 1))]),
                                    lg((fast[:, 1:] & ~fast[:, :-1]).sum(-1).to(torch.float64)),
                                    lg(peak.sum(-1).to(torch.float64)), lg(ve.amax(-1))], -1))
        if "emg" in self.groups:
            p = torch.fft.rfft(x * self.hann, dim=-1).abs() ** 2                            # (B, 4, 321)
            emg = (p * self.m_emg).sum(-1) + 1e-6
            gam = (p * self.m_gamma).sum(-1) + 1e-6
            out += [torch.log(emg), torch.log(emg / gam)[:, [0, 3]]]
        return torch.cat(out, -1)

    def standardize(self, f: torch.Tensor) -> torch.Tensor:
        """Features (B, n_out) -> z-scores clamped to +-zclip, float32."""
        z = (f.to(torch.float64) - self.mean) / self.std
        return torch.nan_to_num(z, nan=0.0).clamp(-self.zclip, self.zclip).to(torch.float32)

    def standardized(self, x: torch.Tensor) -> torch.Tensor:
        return self.standardize(self(x))


class RelFeatures(nn.Module):
    """E05 sleeper-relative inputs: causal within a recording, on the standardized features ``z``.

    For the selected columns x (``feats``, names from ``names``: default the 137 T1 features; ``"all"`` =
    every name) at window k, each kind gives ``x_k - baseline_k``:

    * ``med``: the median of x over windows 0..min(k, n_med - 1) (first 3 min, then frozen);
    * ``ema``: an EMA with a half-life of ``h_ema`` windows (8 min), started at x_0;
    * ``max`` / ``min``: ``s_k`` minus the running max / min of s, an EMA with a half-life of
      ``h_smooth`` windows (30 s), so that single artifact windows do not set the extremes.

    ``batch`` runs on padded sequences (R, N, 137) (padding comes after the valid windows, so it never
    reaches them); ``step`` is its streaming twin with O(1) state (same float32 operations).
    """

    def __init__(self, feats=REL_FEATS, kinds=REL_KINDS, n_med: int = 36, h_ema: float = 96.0,
                 h_smooth: float = 6.0, names=None):
        super().__init__()
        names = feature_names() if names is None else list(names)
        feats = names if feats == "all" else list(feats)
        self.register_buffer("idx", torch.tensor([names.index(f) for f in feats]))
        assert set(kinds) <= set(REL_KINDS) and len(kinds), kinds
        self.kinds = tuple(kinds)
        self.n_med = int(n_med)
        self.a_ema = 1.0 - 0.5 ** (1.0 / h_ema)
        self.a_sm = 1.0 - 0.5 ** (1.0 / h_smooth)
        self.n_out = len(feats) * len(self.kinds)

    @staticmethod
    def _ema(x: torch.Tensor, a: float) -> torch.Tensor:
        out = torch.empty_like(x)
        cur = out[:, 0] = x[:, 0]
        for k in range(1, x.shape[1]):
            cur = (1 - a) * cur + a * x[:, k]
            out[:, k] = cur
        return out

    def batch(self, z: torch.Tensor) -> torch.Tensor:
        """(R, N, 137) -> (R, N, n_out) float32."""
        x = z[..., self.idx].to(torch.float32)
        s = self._ema(x, self.a_sm) if {"max", "min"} & set(self.kinds) else None
        parts = []
        for kind in self.kinds:
            if kind == "med":
                m = min(self.n_med, x.shape[1])
                med = torch.stack([x[:, :k + 1].median(1).values for k in range(m)], 1)
                parts.append(x - torch.cat([med, med[:, -1:].expand(-1, x.shape[1] - m, -1)], 1))
            elif kind == "ema":
                parts.append(x - self._ema(x, self.a_ema))
            elif kind == "max":
                parts.append(s - torch.cummax(s, 1).values)
            else:
                parts.append(s - torch.cummin(s, 1).values)
        return torch.cat(parts, -1)

    def step(self, z: torch.Tensor, st: dict) -> torch.Tensor:
        """z (137,) of the next window of the recording whose state is ``st`` ({} after a reset)
        -> (n_out,); updates ``st`` in place."""
        x = z[self.idx].to(torch.float32)
        n = st.get("n", 0)
        if n == 0:
            st.update(buf=x.new_zeros(self.n_med, len(x)), ema=x, sm=x, mx=x, mn=x)
        else:
            st["ema"] = (1 - self.a_ema) * st["ema"] + self.a_ema * x
            st["sm"] = (1 - self.a_sm) * st["sm"] + self.a_sm * x
            st["mx"] = torch.maximum(st["mx"], st["sm"])
            st["mn"] = torch.minimum(st["mn"], st["sm"])
        if n < self.n_med:
            st["buf"][n] = x
        st["n"] = n + 1
        if "med" in self.kinds and n + 1 >= self.n_med and "med_val" not in st:   # frozen from here on
            st["med_val"] = st["buf"].median(0).values
        out = {"med": lambda: x - (st["med_val"] if "med_val" in st else st["buf"][:n + 1].median(0).values),
               "ema": lambda: x - st["ema"], "max": lambda: st["sm"] - st["mx"],
               "min": lambda: st["sm"] - st["mn"]}
        return torch.cat([out[kind]() for kind in self.kinds])


_EXTRA_CACHE: dict = {}


def extra_input_row(k: int, device) -> torch.Tensor:
    """``extra_inputs(1, start=k)[0]``, cached per (k, device) (streaming: a pure function of k)."""
    key = (k, str(device))
    row = _EXTRA_CACHE.get(key)
    if row is None:
        row = _EXTRA_CACHE[key] = extra_inputs(1, device=device, start=k)[0]
    return row


def extra_inputs(n: int, summary: torch.Tensor | None = None, device="cpu", start: int = 0) -> torch.Tensor:
    """(n, 2 + 6 [+ 6]) elapsed + phase (+ T1 summary) inputs of windows k = start..start+n-1."""
    k = torch.arange(start, start + n, device=device, dtype=torch.float32)
    t = STEP * (k + 1)
    el = torch.stack([t.clamp(max=1800.0) / 1800.0, torch.log1p(t / 60.0) / math.log1p(30.0)], -1)
    phase = torch.nn.functional.one_hot(((k + 1) % N_PHASE).long(), N_PHASE).float()
    parts = [el, phase] + ([summary.to(device=device, dtype=torch.float32)] if summary is not None else [])
    return torch.cat(parts, -1)


class ResBlock(nn.Module):
    """Two dilated convolutions with a residual connection, then 2x average pooling."""

    def __init__(self, ci: int, co: int, k: int, dil: int):
        super().__init__()
        pad = dil * (k // 2)
        self.c1 = nn.Conv1d(ci, co, k, padding=pad, dilation=dil, bias=False)
        self.b1 = nn.BatchNorm1d(co)
        self.c2 = nn.Conv1d(co, co, k, padding=pad, dilation=dil, bias=False)
        self.b2 = nn.BatchNorm1d(co)
        self.skip = nn.Conv1d(ci, co, 1, bias=False) if ci != co else nn.Identity()
        self.act = nn.GELU()
        self.pool = nn.AvgPool1d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return self.pool(self.act(h + self.skip(x)))


# ---------------------------------------------------------------- E18: sleeper-relative window encoder
N_MED_CNN = 36                  # E18 baselines: windows 0..35 (3 min), frozen afterwards (as E05 ``med``)
# ``in_norm`` reference amplitudes (uV) of the 6 derivations: the median over the 540 recordings of their
# first-3-min median window MAD (9.7 / 5.4 / 5.1 / 9.8 / 6.9 / 9.5), rounded and left/right symmetric, so
# that a typical recording keeps the companding's 10-uV operating point
IN_NORM_REF = (10.0, 5.0, 5.0, 10.0, 7.0, 10.0)
IN_NORM_FLOOR = 0.5             # uV (no real window is below it; a dead, zeroed derivation stays 0)
IN_NORM_RANGE = (1.0 / 64.0, 16.0)


def expanding_median(x: torch.Tensor, n_med: int = N_MED_CNN) -> torch.Tensor:
    """(R, N, D) sequences starting at window 0 -> (R, N, D) causal baseline: the (lower) median of x over
    windows 0..min(k, n_med - 1), frozen afterwards (``RelFeatures`` ``med``; differentiable)."""
    m = min(n_med, x.shape[1])
    med = torch.stack([x[:, :k + 1].median(1).values for k in range(m)], 1)
    return torch.cat([med, med[:, -1:].expand(-1, x.shape[1] - m, -1)], 1)


def derivations(x: torch.Tensor) -> torch.Tensor:
    """(n, 4, L) -> (n, 6, L): TP9, AF7, AF8, TP10, AF7 - AF8, TP9 - TP10 (``WindowCNN``'s input)."""
    return torch.cat([x, x[:, 1:2] - x[:, 2:3], x[:, 0:1] - x[:, 3:4]], 1)


def window_mad(x: torch.Tensor) -> torch.Tensor:
    """E18: raw windows (n, 4, 640) uV -> (n, 6) float32 median absolute deviation of each derivation."""
    x = x.to(torch.float32)
    d = derivations(x - x.mean(-1, keepdim=True))
    return (d - d.median(-1, keepdim=True).values).abs().median(-1).values


def in_norm_factor(base: torch.Tensor) -> torch.Tensor:
    """E18: a recording's amplitude baseline (..., 6) uV -> the factors of the CNN's 6 derivations."""
    ref = torch.tensor(IN_NORM_REF, dtype=base.dtype, device=base.device)
    return (ref / base.clamp_min(IN_NORM_FLOOR)).clamp(*IN_NORM_RANGE)


def in_norm_scale(mad: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """E18 (batch): ``window_mad`` of the valid windows (n_valid, 6), in the row order of ``valid`` (R, N)
    (sequences from window 0) -> (n_valid, 6) factors from each recording's causal baseline."""
    P = mad.new_zeros(*valid.shape, mad.shape[-1])
    P[valid] = mad
    return in_norm_factor(expanding_median(P))[valid]


class InNormState:
    """E18 (streaming): the ``in_norm`` factors of a recording's next window from its first ``N_MED_CNN``
    windows' MADs (the batch twin is ``in_norm_scale``)."""

    def __init__(self):
        self.n, self.buf, self.base = 0, None, None

    def step(self, x: torch.Tensor) -> torch.Tensor:
        """x (1, 4, 640) -> factors (1, 6)."""
        if self.base is None:
            mad = window_mad(x)[0]
            if self.buf is None:
                self.buf = mad.new_zeros(N_MED_CNN, mad.shape[-1])
            self.buf[self.n] = mad
            self.n += 1
            med = self.buf[:self.n].median(0).values
            if self.n == N_MED_CNN:
                self.base = med
        else:
            med = self.base
        return in_norm_factor(med)[None]


def cnn_embed(cnn: WindowCNN, x: torch.Tensor, valid: torch.Tensor | None = None, chunk: int = 4096) -> torch.Tensor:
    """Embeddings (n_valid, emb) of the valid windows x (n_valid, 4, 640), in the row order of ``valid``
    (R, N) (sequences from window 0; ``in_norm`` needs it), ``chunk`` windows per CNN call (inference)."""
    s = None
    if cnn.in_norm:
        assert valid is not None, "in_norm needs the recordings' layout"
        s = in_norm_scale(torch.cat([window_mad(c) for c in x.split(chunk)]), valid)
    return torch.cat([cnn(x[i:i + chunk], None if s is None else s[i:i + chunk]) for i in range(0, len(x), chunk)])


class WindowCNN(nn.Module):
    """E04 window encoder (v2): (n, 4, 640) microvolts -> (n, emb).

    Per-window demean; 6 derivations (TP9, AF7, AF8, TP10, AF7-AF8, TP9-TP10); companding
    ``sign(x) log1p(|x| / 10)``; a stride-2 stem convolution (k = 33, 0.26 s); residual blocks with
    dilation 1, 2, 4, each followed by 2x pooling (320 -> 40 steps); per-channel mean and
    log-variance over time; dropout, linear, layer norm.

    E18 (both off by default): ``in_norm`` multiplies each derivation by a per-recording factor ``s``
    (``in_norm_factor`` of its causal amplitude baseline; the caller passes it) before the companding;
    ``rel_emb`` is read by ``T2Net`` (the embedding minus its first-3-min median as extra inputs).
    """

    def __init__(self, width: int = 32, width2: int = 64, emb: int = 32, k: int = 7,
                 dropout: float = 0.1, in_norm: bool = False, rel_emb: bool = False):
        super().__init__()
        self.emb = emb
        self.in_norm, self.rel_emb = bool(in_norm), bool(rel_emb)
        mid = (width + width2) // 2
        self.stem = nn.Sequential(nn.Conv1d(6, width, 33, stride=2, padding=16, bias=False),
                                  nn.BatchNorm1d(width), nn.GELU())
        self.blocks = nn.Sequential(ResBlock(width, mid, k, 1), ResBlock(mid, width2, k, 2),
                                    ResBlock(width2, width2, k, 4))
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width2, emb), nn.LayerNorm(emb))

    def forward(self, x: torch.Tensor, s: torch.Tensor | None = None) -> torch.Tensor:
        """x (n, 4, 640) uV; ``s`` (n, 6) the E18 ``in_norm`` factors (required with ``in_norm`` only)."""
        x = x.to(torch.float32)
        x = x - x.mean(-1, keepdim=True)
        d = derivations(x)
        if self.in_norm:
            if s is None:
                raise ValueError("in_norm: pass the per-recording factors (cnn_embed / in_norm_scale)")
            d = d * s.to(d.dtype)[:, :, None]
        d = torch.sign(d) * torch.log1p(d.abs() / 10.0)
        h = self.blocks(self.stem(d)).float()
        pooled = torch.cat([h.mean(-1), torch.log(h.var(-1, correction=0) + 1e-4)], -1)
        return self.out(pooled)


# ---------------------------------------------------------------- E19 (b): long raw context encoder
def context_masks(L: int, fill: torch.Tensor, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Masks of a context of ``L`` samples whose last ``fill`` (n,) windows are real: samples (n, 1, L) and
    output steps (n, 1, L // step), float32 (1 = real)."""
    f = fill.to(torch.long)[:, None]
    ms = (torch.arange(L, device=fill.device) >= L - WIN * f).float()[:, None]
    mt = (torch.arange(L // step, device=fill.device) >= (L - WIN * f) // step).float()[:, None]
    return ms, mt


def masked_mean_logvar(h: torch.Tensor, mt: torch.Tensor | None) -> torch.Tensor:
    """(n, C, T) -> (n, 2C): mean and log-variance over time, over the steps where ``mt`` (n, 1, T) is 1."""
    if mt is None:
        return torch.cat([h.mean(-1), torch.log(h.var(-1, correction=0) + 1e-4)], -1)
    cnt = mt.sum(-1)
    mu = (h * mt).sum(-1) / cnt
    var = (((h - mu[..., None]) ** 2) * mt).sum(-1) / cnt
    return torch.cat([mu, torch.log(var + 1e-4)], -1)


class ContextCNN(nn.Module):
    """E19 (b) ``ctx30``: the last ``n_win`` windows (6 = 30 s) of raw signal at 128 Hz -> (n, emb).

    Input (n, 4, n_win * 640) uV, oldest window first, and ``fill`` (n,) = the number of real windows at
    its end (1..n_win; at the start of a recording the missing windows are zero and masked out). Unlike
    ``WindowCNN`` (each 5-s window demeaned on its own) it keeps the continuity across window boundaries and
    the content down to 1/30 Hz: one demean per channel over the real samples (padding stays 0), the 6
    derivations, the same companding, a stride-``stride`` stem (k = 33), residual blocks with dilations
    ``dils``, each followed by 2x pooling (E19 configs: stride 8, 4 blocks, 3840 samples -> 480 -> 30 steps of
    1 s), mean and log-variance over the real steps only, dropout, linear, layer norm. ``fill`` None = every
    window real.
    The batch twin builds the contexts with ``context_index`` / ``gather_context``; serving keeps the last
    ``n_win`` windows in the stream state (``T2EnsembleStream``)."""

    in_norm = False             # the E18 options of ``WindowCNN`` (read by shared code) do not exist here
    rel_emb = False
    # training only (set by the trainer, ``train.ctx_ckpt``): recompute the stem and each block in the backward
    # pass instead of storing their activations (``torch.utils.checkpoint``). The recomputation updates the
    # batch-norm running statistics a second time per step; E23's batch-norm refit (no gradients, so no
    # recomputation) replaces them before they are ever used.
    ckpt = False

    def __init__(self, n_win: int = 6, width: int = 32, width2: int = 64, emb: int = 32, k: int = 7,
                 stride: int = 4, dils=(1, 2, 4, 8, 16), dropout: float = 0.1):
        super().__init__()
        self.n_win, self.emb = int(n_win), int(emb)
        self.step = int(stride) * 2 ** len(dils)                    # input samples per output step
        assert WIN % self.step == 0, f"a window ({WIN} samples) must hold whole output steps ({self.step})"
        mid = (width + width2) // 2
        self.stem = nn.Sequential(nn.Conv1d(6, width, 33, stride=stride, padding=16, bias=False),
                                  nn.BatchNorm1d(width), nn.GELU())
        ch = [width, mid] + [width2] * (len(dils) - 1)
        self.blocks = nn.Sequential(*(ResBlock(ch[i], ch[i + 1], k, d) for i, d in enumerate(dils)))
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width2, emb), nn.LayerNorm(emb))

    def forward(self, x: torch.Tensor, fill: torch.Tensor | None = None) -> torch.Tensor:
        x = x.to(torch.float32)
        ms = mt = None
        if fill is None:
            x = x - x.mean(-1, keepdim=True)
        else:
            ms, mt = context_masks(x.shape[-1], fill.to(x.device), self.step)
            x = (x - (x * ms).sum(-1, keepdim=True) / ms.sum(-1, keepdim=True)) * ms
        d = derivations(x)
        d = torch.sign(d) * torch.log1p(d.abs() / 10.0)
        if self.ckpt and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            h = checkpoint(self.stem, d, use_reentrant=False)
            for blk in self.blocks:
                h = checkpoint(blk, h, use_reentrant=False)
            h = h.float()
        else:
            h = self.blocks(self.stem(d)).float()
        assert h.shape[-1] == x.shape[-1] // self.step, (h.shape, x.shape, self.step)
        return self.out(masked_mean_logvar(h, mt))


def context_index(valid: torch.Tensor, n_win: int) -> tuple[torch.Tensor, torch.Tensor]:
    """E19 (b) batch contexts. ``valid`` (R, N): the valid slots of padded sequences that start at window 0
    (padding last). Returns, for each valid slot in ``valid`` order, the positions (n_valid, n_win) of its
    context windows k - n_win + 1 .. k among the valid windows (-1 before the recording start), and the
    number of real windows (n_valid,)."""
    R, N = valid.shape
    pos = torch.full((R, N), -1, dtype=torch.long, device=valid.device)
    pos[valid] = torch.arange(int(valid.sum()), device=valid.device)
    kk = torch.arange(N, device=valid.device)[:, None] - (n_win - 1) + torch.arange(n_win, device=valid.device)
    src = torch.where(kk >= 0, pos[:, kk.clamp_min(0)], -1)                 # (R, N, n_win)
    idx = src[valid]
    return idx, (idx >= 0).sum(-1)


def gather_context(xv: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Windows ``xv`` (n_valid, 4, 640) and context positions ``idx`` (n, n_win) -> (n, 4, n_win * 640),
    zeros where ``idx`` is -1."""
    c = xv[idx.clamp_min(0)] * (idx >= 0).to(xv.dtype)[:, :, None, None]   # (n, n_win, 4, 640)
    return c.permute(0, 2, 1, 3).reshape(len(idx), xv.shape[1], -1)


def ctx_embed(ctx: ContextCNN, xv: torch.Tensor, valid: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Context embeddings (n_valid, emb) of the valid windows ``xv`` (n_valid, 4, 640) in ``valid`` (R, N)
    order (sequences from window 0), ``chunk`` contexts per call (inference)."""
    idx, fill = context_index(valid.to(xv.device), ctx.n_win)
    return torch.cat([ctx(gather_context(xv, idx[i:i + chunk]), fill[i:i + chunk])
                      for i in range(0, len(idx), chunk)])


# ---------------------------------------------------------------- N2: time-frequency window encoders
TFE_KINDS = ("stft", "cwt", "bands")
TFE_BANDS = ((0.3, 1.0), (1.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 15.0), (15.0, 30.0), (30.0, 45.0))  # model_t1.BANDS
TFE_EPS = 1e-2          # uV^2 floor of the log power (a sinusoid of amplitude A has power ~ A^2)
COH_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))    # N3 coh: the 6 pairs of the 4 raw channels


def cwt_freqs(n_freq: int = 24, f_max: float = 45.0, n_hf: int = 4) -> np.ndarray:
    """The Morlet frequencies (Hz): ``n_freq`` log-spaced 1 .. 45 Hz (N2), and with ``f_max`` > 45 (N3 ``hf``)
    ``n_hf`` more log-spaced in (45, ``f_max``]."""
    f = np.geomspace(1.0, 45.0, n_freq)
    if f_max > 45.0:
        f = np.concatenate([f, np.geomspace(45.0, f_max, n_hf + 1)[1:]])
    return f


class TFEncoder(nn.Module):
    """N2 window encoder over a time-frequency view: (n, 4, 640) uV -> (n, emb).

    Per-window demean and the 6 derivations, then a fixed transform (no learned parameters; float32 outside
    autocast, since microvolt powers overflow fp16), normalised so that a sinusoid of amplitude A has power
    about A^2:

    * ``stft``: Hann frames of ``nfft`` = 256 samples (2 s) every ``hop`` = 32 (0.25 s), 13 frames; the
      0.5-Hz bins 0.5 .. 45 Hz summed in pairs -> 45 bins of 1 Hz; 6 x 45 = 270 channels;
    * ``cwt``: complex Morlet wavelets at ``n_freq`` = 24 log-spaced frequencies 1 .. 45 Hz with 3 -> 7
      cycles (log-linear in f), a zero-padded convolution with stride 8 (16 Hz), power averaged over 0.25 s:
      20 frames; 6 x 24 = 144 channels;
    * ``bands``: the STFT frames' power summed in the 7 feature bands ``TFE_BANDS``: 6 x 7 = 42 channels.

    log(power + ``TFE_EPS``), batch norm over the channels, then a 1-D CNN over time with the frequencies as
    its channels: a k = 3 stem to ``width``, 2 residual blocks (dilation 1, 2; each with 2x pooling), per-
    channel mean and log-variance over time, dropout, linear, layer norm (the ``WindowCNN`` head).

    N3 options of ``cwt`` (all off by default, so N2 configs build and run unchanged):

    * ``coh`` (int, embedding size): the coherency of the 6 pairs of the 4 raw channels (``COH_PAIRS``) at
      every frequency from the complex wavelet outputs at 16 Hz over the window, S_ab = mean_t(y_a conj y_b),
      coh = S_ab / sqrt((S_aa + eps)(S_bb + eps)); |coh| and Im coh (6 x F x 2 values), batch norm, a linear
      map to ``coh`` dims, concatenated to the pooled features before the output layer;
    * ``ctx``: the transform runs on the previous + current window (input (n, 4, 1280), the previous window
      first, with ``fill`` (n,) = the number of real windows: 1 at window 0, whose zero previous window is
      masked out of the demean, so window 0 is transformed exactly as without ``ctx``), demeaned together,
      and keeps the 20 frames of the current window: the 1-4-Hz rows no longer see a zero-padding edge at
      the window start (the end stays zero-padded: causal);
    * ``f_max`` > 45 (``hf``): ``n_hf`` = 4 more log-spaced frequencies in (45, ``f_max``] (``cwt_freqs``),
      with the same cycles formula (7.3 cycles at 62 Hz)."""

    def __init__(self, kind: str = "stft", emb: int = 32, width: int = 64, dropout: float = 0.1,
                 nfft: int = 256, hop: int = 32, n_freq: int = 24, coh: int = 0, ctx: bool = False,
                 f_max: float = 45.0, n_hf: int = 4):
        super().__init__()
        assert kind in TFE_KINDS, kind
        assert kind == "cwt" or not (coh or ctx or f_max > 45.0), "N3 options (coh, ctx, f_max) need kind cwt"
        self.kind, self.emb = kind, emb
        self.coh, self.ctx = int(coh), bool(ctx)
        self.n_win = 2 if self.ctx else 1                               # windows per input (N3 ctx)
        if kind == "cwt":
            f = cwt_freqs(n_freq, f_max, n_hf)
            cyc = 3.0 + 4.0 * np.log(f) / np.log(45.0)
            sd = cyc / (2 * np.pi * f)                                    # seconds
            half = int(np.ceil(3 * sd.max() * SFREQ))
            assert half < WIN
            t = np.arange(-half, half + 1) / SFREQ
            g = np.exp(-0.5 * (t[None] / sd[:, None]) ** 2)
            g = 2.0 * g / g.sum(1, keepdims=True)                         # |response| to A cos(2 pi f t) ~ A
            ker = np.concatenate([g * np.cos(2 * np.pi * f[:, None] * t), g * np.sin(2 * np.pi * f[:, None] * t)])
            self.register_buffer("kern", torch.tensor(ker[:, None], dtype=torch.float32))   # (2F, 1, L)
            self.n_out, self.stride, self.pool_t, self.half = len(f), 8, 4, half
        else:
            nb = round(45.0 * nfft / SFREQ)                               # bins 1 .. nb (0.5 .. 45 Hz)
            k = np.arange(1, nb + 1)
            tt = np.arange(nfft)
            hann = 0.5 - 0.5 * np.cos(2 * np.pi * tt / nfft)
            ph = 2 * np.pi * tt[:, None] * k[None] / nfft
            basis = np.concatenate([np.cos(ph), np.sin(ph)], 1) * (2.0 * hann / hann.sum())[:, None]
            self.register_buffer("basis", torch.tensor(basis, dtype=torch.float32))         # (nfft, 2 nb)
            fb = k * SFREQ / nfft
            if kind == "stft":
                pool = np.zeros((nb, nb // 2))
                pool[np.arange(nb), np.arange(nb) // 2] = 1.0
            else:
                pool = np.stack([(fb >= lo) & (fb < hi) for lo, hi in TFE_BANDS], 1).astype(float)
                assert (pool.sum(0) > 0).all()
            self.register_buffer("pool", torch.tensor(pool, dtype=torch.float32))           # (nb, n_out)
            self.n_out, self.nb, self.nfft, self.hop = pool.shape[1], nb, nfft, hop
        c_in = 6 * self.n_out
        self.norm = nn.BatchNorm1d(c_in)
        self.stem = nn.Sequential(nn.Conv1d(c_in, width, 3, padding=1, bias=False), nn.BatchNorm1d(width), nn.GELU())
        self.blocks = nn.Sequential(ResBlock(width, width, 3, 1), ResBlock(width, width, 3, 2))
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width + self.coh, emb), nn.LayerNorm(emb))
        if self.coh:            # N3 (built last: the modules above initialise as in N2)
            self.n_coh = 2 * len(COH_PAIRS) * self.n_out
            self.coh_norm = nn.BatchNorm1d(self.n_coh)
            self.coh_lin = nn.Linear(self.n_coh, self.coh)

    def transform(self, x: torch.Tensor, fill: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(n, 4, 640 ``n_win``) uV -> (n, 6 n_out, T) float32 log power (the fixed transform) and, with ``coh``,
        the (n, n_coh) coherency values (|coh| then Im coh, pair-major then frequency), else None. ``fill``
        (N3 ``ctx``; (n,) or None = all real): the number of real windows at the end of each input."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.to(torch.float32)
            assert x.shape[-1] == WIN * self.n_win, (x.shape, self.n_win)
            if fill is None:
                x = x - x.mean(-1, keepdim=True)
            else:               # N3 ctx: demean over the real samples, the missing previous window stays 0
                ms = (torch.arange(x.shape[-1], device=x.device) >= x.shape[-1] - WIN
                      * fill.to(device=x.device, dtype=torch.long)[:, None]).to(x.dtype)[:, None]
                x = (x - (x * ms).sum(-1, keepdim=True) / ms.sum(-1, keepdim=True)) * ms
            d = derivations(x)
            n = d.shape[0]
            c = None
            if self.kind == "cwt":
                dd = d.reshape(n * 6, 1, -1)
                if self.ctx:    # frames centred on the current window's samples 0, 8, ..; the end zero-padded
                    dd = nn.functional.pad(dd[..., WIN - self.half:], (0, self.half))
                    y = nn.functional.conv1d(dd, self.kern, stride=self.stride)
                else:
                    y = nn.functional.conv1d(dd, self.kern, stride=self.stride, padding=self.half)
                re, im = y[:, :self.n_out], y[:, self.n_out:]
                p = nn.functional.avg_pool1d(re ** 2 + im ** 2, self.pool_t)
                p = p.reshape(n, 6 * self.n_out, -1)
                if self.coh:
                    c = self._coherency(re.reshape(n, 6, self.n_out, -1)[:, :4], im.reshape(n, 6, self.n_out, -1)[:, :4])
            else:
                y = torch.matmul(d.unfold(-1, self.nfft, self.hop), self.basis)            # (n, 6, T, 2 nb)
                p = torch.matmul(y[..., :self.nb] ** 2 + y[..., self.nb:] ** 2, self.pool)  # (n, 6, T, n_out)
                p = p.transpose(-1, -2).reshape(n, 6 * self.n_out, -1)
            return torch.log(p + TFE_EPS), c

    @staticmethod
    def _coherency(re: torch.Tensor, im: torch.Tensor) -> torch.Tensor:
        """N3: wavelet outputs (n, 4, F, T) (real, imaginary) -> (n, 2 x 6 x F): |coh| and Im coh of
        ``COH_PAIRS`` (S_ab = mean_t y_a conj(y_b))."""
        re, im = re.transpose(1, 2), im.transpose(1, 2)                  # (n, F, 4, T)
        T = re.shape[-1]
        s_re = (re @ re.transpose(-1, -2) + im @ im.transpose(-1, -2)) / T          # (n, F, 4, 4)
        s_im = (im @ re.transpose(-1, -2) - re @ im.transpose(-1, -2)) / T
        a, b = (torch.tensor(v, device=re.device) for v in zip(*COH_PAIRS, strict=True))
        pw = torch.diagonal(s_re, dim1=-2, dim2=-1) + TFE_EPS                       # (n, F, 4)
        den = torch.sqrt(pw[..., a] * pw[..., b])                                   # (n, F, 6)
        cr, ci = s_re[..., a, b] / den, s_im[..., a, b] / den
        mag = torch.sqrt(cr ** 2 + ci ** 2 + 1e-12)
        return torch.cat([mag.transpose(1, 2).flatten(1), ci.transpose(1, 2).flatten(1)], 1)

    def spectrum(self, x: torch.Tensor, fill: torch.Tensor | None = None) -> torch.Tensor:
        """(n, 4, 640 ``n_win``) uV -> (n, 6 n_out, T) float32 log power (``transform`` without coherency)."""
        return self.transform(x, fill)[0]

    def forward(self, x: torch.Tensor, fill: torch.Tensor | None = None) -> torch.Tensor:
        sp, c = self.transform(x, fill)
        h = self.blocks(self.stem(self.norm(sp))).float()
        pooled = torch.cat([h.mean(-1), torch.log(h.var(-1, correction=0) + 1e-4)], -1)
        if self.coh:
            pooled = torch.cat([pooled, self.coh_lin(self.coh_norm(c)).float()], -1)
        return self.out(pooled)


def tfe_embed(tfe: TFEncoder, x: torch.Tensor, valid: torch.Tensor | None = None, chunk: int = 4096) -> torch.Tensor:
    """N2: embeddings (n, emb) of the windows x (n, 4, 640), ``chunk`` windows per call (inference). N3 ``ctx``:
    x are the valid windows of ``valid`` (R, N) in ``valid`` order (sequences from window 0), and each window's
    input is its recording's previous + current window (``context_index``)."""
    if not tfe.ctx:
        return torch.cat([tfe(x[i:i + chunk]) for i in range(0, len(x), chunk)])
    assert valid is not None, "N3 ctx: pass the valid mask (the windows' order within their recordings)"
    idx, fill = context_index(valid.to(x.device), tfe.n_win)
    return torch.cat([tfe(gather_context(x, idx[i:i + chunk]), fill[i:i + chunk]) for i in range(0, len(idx), chunk)])


# ---------------------------------------------------------------- E10: causal attention over the past
SEQ_KINDS = ("gru", "tf", "gru_attn", "tcn")
# ALiBi recency slopes per head, per window (5 s): attention to a window d steps back is scaled by
# exp(-slope d), i.e. time scales of 2, 8 and 32 windows (10 s, 40 s, 160 s) plus one global head
ALIBI_SLOPES = (0.5, 0.125, 0.03125, 0.0)
ALIBI_LMAX = 4096          # fused serving: precomputed ALiBi bias table (windows; longer recordings compute it)


def alibi_bias(slopes: torch.Tensor, n_new: int, n_tot: int) -> torch.Tensor:
    """Additive attention bias (H, n_new, n_tot) of the last ``n_new`` of ``n_tot`` positions:
    ``-slope (i - j)`` for j <= i and -inf for j > i (causal)."""
    i = torch.arange(n_tot - n_new, n_tot, device=slopes.device)
    j = torch.arange(n_tot, device=slopes.device)
    dist = (i[:, None] - j[None, :]).to(slopes.dtype)
    return (-slopes[:, None, None] * dist.clamp_min(0.0)).masked_fill(dist < 0, float("-inf"))


class CausalAttention(nn.Module):
    """Multi-head causal self-attention with ALiBi recency biases (E10).

    ``forward(x, cache)``: x (B, n, d) are the next n windows of the sequences; ``cache`` is None at
    the start of a recording or the (k, v) tensors (B, H, n_past, dh) of the windows before them. The
    new windows attend to the cached ones and to each other (causally), so one call over a whole
    sequence equals n one-window calls (streaming). ``zero_init`` zeroes the output projection."""

    def __init__(self, d: int, heads: int, slopes, drop: float = 0.0, zero_init: bool = False):
        super().__init__()
        assert d % heads == 0 and len(slopes) == heads, (d, heads, slopes)
        self.heads, self.dh = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        self.register_buffer("slopes", torch.tensor([float(s) for s in slopes]), persistent=False)
        if zero_init:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, cache: tuple | None = None):
        B, n, d = x.shape
        q, k, v = self.qkv(x).view(B, n, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)    # (B, H, n, dh)
        if cache is not None:
            k = torch.cat([cache[0], k], 2)
            v = torch.cat([cache[1], v], 2)
        att = q @ k.transpose(-1, -2) / math.sqrt(self.dh) + alibi_bias(self.slopes, n, k.shape[2])
        y = (torch.softmax(att, -1) @ v).transpose(1, 2).reshape(B, n, d)
        return self.drop(self.out(y)), (k, v)


class AttnBlock(nn.Module):
    """Pre-LN residual block: ``x + attn(LN x)``, then ``x + FFN(LN x)`` (``ff`` = 0: no FFN).
    ``zero_init`` zeroes both output projections, so the block starts as the identity."""

    def __init__(self, d: int, heads: int, slopes, ff: int = 0, drop: float = 0.1, zero_init: bool = False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.att = CausalAttention(d, heads, slopes, drop, zero_init)
        self.ff = None
        if ff:
            self.ln2 = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d), nn.Dropout(drop))
            if zero_init:
                nn.init.zeros_(self.ff[2].weight)
                nn.init.zeros_(self.ff[2].bias)

    def forward(self, x: torch.Tensor, cache: tuple | None = None):
        a, cache = self.att(self.ln1(x), cache)
        x = x + a
        if self.ff is not None:
            x = x + self.ff(self.ln2(x))
        return x, cache


class TCNBlock(nn.Module):
    """Pre-LN residual causal dilated convolution over the window sequence (E10 ``tcn``):
    ``x + drop(W GELU(conv_{k, dil}(LN x)))``, zero padding on the left only."""

    def __init__(self, d: int, k: int, dil: int, drop: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, k, dilation=dil)
        self.pw = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        self.pad = (k - 1) * dil

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, n, d) -> (B, n, d)."""
        y = nn.functional.pad(self.ln(x).transpose(1, 2), (self.pad, 0))
        return x + self.drop(self.pw(nn.functional.gelu(self.conv(y).transpose(1, 2))))


def clone_state(h):
    """Deep copy of a streaming state (tensors inside nested tuples / lists / dicts)."""
    if torch.is_tensor(h):
        return h.clone()
    if isinstance(h, (list, tuple)):
        return type(h)(clone_state(v) for v in h)
    if isinstance(h, dict):
        return {k: clone_state(v) for k, v in h.items()}
    return h


class T2Net(nn.Module):
    """``proj`` = 0 drops the hand-crafted features; ``cnn`` (``WindowCNN`` kwargs) adds the raw-window
    encoder (E04), whose embedding ``e`` the caller computes with ``self.cnn`` on the valid windows.
    ``n_rel`` > 0 (E05): ``z`` carries ``RelFeatures`` columns after the 137, projected together.

    ``seq`` (E10) picks the sequence model over the per-window inputs ``u`` (absent: the GRU):

    * ``kind: tf``: a causal transformer, ``Linear(u -> d)``, ``layers`` pre-LN ``AttnBlock``s
      (``heads``, ALiBi ``slopes``, FFN width ``ff``, dropout ``drop``), a final layer norm;
    * ``kind: gru_attn``: the GRU, then ``layers`` zero-initialised ``AttnBlock``s over its outputs
      (d = ``hidden``), so the model starts as the GRU and attends to its own past states;
    * ``kind: tcn``: ``Linear(u -> d)``, ``layers`` ``TCNBlock``s (kernel ``k``, dilations 1, 2, 4, ...),
      a final layer norm: a causal temporal CNN with a receptive field of ``rf`` windows, re-run per
      step over the last ``rf`` windows (multi-minute context, no recurrence).

    The streaming state ``h`` is the GRU hidden state, or for E10 ``(GRU hidden or None, [(k, v)
    per block])``, or for ``tcn`` ``(None, the last rf - 1 projected inputs (B, <= rf - 1, d))``.

    E19 (b) ``ctx`` (``ContextCNN`` kwargs): a second raw encoder over the last 30 s, whose embedding
    ``ectx`` (computed by the caller with ``self.ctx``) enters the per-window input just before ``extra``:
    u = [proj(z), e (, e_rel), ectx, extra].

    N2 ``tfe`` (``TFEncoder`` kwargs): a time-frequency window encoder, with or without ``cnn``; its embedding
    ``etfe`` (computed by the caller with ``self.tfe``) enters after ``ectx``: u = [proj(z), e, ectx, etfe, extra].
    Training and decode-only reads only (no fused serving path yet)."""

    def __init__(self, n_extra: int, proj: int = 48, hidden: int = 96, dropout: float = 0.3,
                 in_drop: float = 0.1, cnn: dict | None = None, n_rel: int = 0, seq: dict | None = None,
                 phase: bool = True, ctx: dict | None = None, tfe: dict | None = None, elapsed: bool = True):
        super().__init__()
        assert proj or not n_rel, "relative features need the feature projection"
        seq = dict(seq) if seq else {}
        self.kind = seq.get("kind", "gru")
        assert self.kind in SEQ_KINDS, self.kind
        self.hidden = hidden
        self.in_drop = nn.Dropout(in_drop)
        self.proj = nn.Linear(N_FEAT + n_rel, proj) if proj else None
        # E18 ``cnn.rel_emb``: the embedding and its deviation from the first-3-min median (2 x emb inputs)
        self.rel_emb = bool(cnn.get("rel_emb")) if cnn else False
        self.d_ctx = int(ctx["emb"]) if ctx else 0         # E19 (b): the context embedding's inputs
        self.d_tfe = int(tfe.get("emb", 32)) if tfe else 0  # N2: the time-frequency embedding's inputs
        self.d_in = (proj + n_extra + (cnn["emb"] * (2 if self.rel_emb else 1) if cnn else 0) + self.d_ctx
                     + self.d_tfe)
        d_out = int(seq.get("d", 64)) if self.kind in ("tf", "tcn") else hidden
        self.gru = nn.GRU(self.d_in, hidden, batch_first=True) if self.kind in ("gru", "gru_attn") else None
        self.drop = nn.Dropout(dropout)
        self.head_a = nn.Linear(d_out, 1)
        self.head_b = nn.Linear(d_out, N_CLASSES)
        # built last, so a model without it initialises exactly as in E03
        self.cnn = WindowCNN(**cnn) if cnn else None
        # E10, built after everything else: a gru_attn model initialises its GRU, heads and CNN as E05
        self.tf_in = self.blocks = self.ln_f = None
        self.rf = 0
        if self.kind in ("tf", "tcn"):
            self.tf_in = nn.Linear(self.d_in, d_out)
        if self.kind in ("tf", "gru_attn"):
            self.blocks = nn.ModuleList(
                AttnBlock(d_out, int(seq.get("heads", 4)), seq.get("slopes", ALIBI_SLOPES), int(seq.get("ff", 0)),
                          float(seq.get("drop", 0.1)), zero_init=self.kind == "gru_attn")
                for _ in range(int(seq.get("layers", 1))))
        elif self.kind == "tcn":
            k = int(seq.get("k", 3))
            self.blocks = nn.ModuleList(TCNBlock(d_out, k, 2 ** i, float(seq.get("drop", 0.1)))
                                        for i in range(int(seq.get("layers", 6))))
            self.rf = 1 + sum(b.pad for b in self.blocks)
        if self.kind in ("tf", "tcn"):
            self.ln_f = nn.LayerNorm(d_out)
        # E16 ``phase: false``: the model ignores the epoch-phase one-hot (columns 2..7 of ``extra``, the
        # 30-s annotation grid). Those inputs are masked in ``forward`` and their first-layer weights start
        # at zero and stay exactly zero (zero gradient; AdamW's decoupled decay keeps 0 at 0), so the saved
        # weights ignore the phase in every serving path: a default ``T2Net`` (or the fused ``T2Ensemble``)
        # loading them computes the same outputs. Zeroing draws no random numbers, so the rest of the
        # initialisation equals the phase model's for the same seed. The mask is not saved (non-persistent).
        # U8 ``elapsed: false``: the same for the two elapsed-time inputs (columns 0..1 of ``extra``): the model
        # is not told how long the stream has run (the sequence model can still count; the decision keeps its
        # clock). Default true: nothing changes.
        self.phase, self.elapsed = bool(phase), bool(elapsed)
        off = self.d_in - n_extra + 2                     # u = [proj(z), e, extra]; extra = [elapsed (2), phase]
        self.phase_cols = slice(off, off + N_PHASE)
        self.elapsed_cols = slice(off - 2, off)
        if self.phase and self.elapsed:
            self.extra_mask = None
        else:
            mask = torch.ones(n_extra)
            with torch.no_grad():
                if not self.phase:
                    mask[2:2 + N_PHASE] = 0.0
                    self.first_weight()[:, self.phase_cols] = 0.0
                if not self.elapsed:
                    mask[:2] = 0.0
                    self.first_weight()[:, self.elapsed_cols] = 0.0
            self.register_buffer("extra_mask", mask, persistent=False)
        # E19 (b), built last: a model without it initialises exactly as before
        self.ctx = ContextCNN(**ctx) if ctx else None
        # N2, built last (the wider first layer already changes the GRU's, heads' and CNN's random draws)
        self.tfe = TFEncoder(**tfe) if tfe else None

    def first_weight(self) -> torch.Tensor:
        """The weight of the first (linear) layer applied to the per-window input ``u``."""
        return self.gru.weight_ih_l0 if self.gru is not None else self.tf_in.weight

    def first_weight_padded(self, d_ctx: int, d_tfe: int = 0) -> torch.Tensor:
        """Fused serving: the first-layer weight over u = [proj(z), e, ectx (``d_ctx``), etfe (``d_tfe``), extra],
        with zero columns for the E19 (b) context or N2 time-frequency inputs this model does not have
        (members with and without them share one batched step)."""
        w = self.first_weight()
        if self.d_ctx == d_ctx and self.d_tfe == d_tfe:
            return w
        assert self.d_ctx in (0, d_ctx) and self.d_tfe in (0, d_tfe), (self.d_ctx, d_ctx, self.d_tfe, d_tfe)
        c = self.phase_cols.start - 2                           # where ``extra`` starts
        a = c - self.d_tfe - self.d_ctx                         # where ``ectx`` starts
        z = w.new_zeros
        return torch.cat([w[:, :a], w[:, a:a + self.d_ctx] if self.d_ctx else z(w.shape[0], d_ctx),
                          w[:, a + self.d_ctx:c] if self.d_tfe else z(w.shape[0], d_tfe), w[:, c:]], 1)

    def phase_weight_absmax(self) -> float:
        """max |first-layer weight| on the epoch-phase inputs (exactly 0 for a ``phase: false`` model)."""
        return float(self.first_weight()[:, self.phase_cols].detach().abs().max())

    def elapsed_weight_absmax(self) -> float:
        """max |first-layer weight| on the two elapsed-time inputs (exactly 0 for an ``elapsed: false`` model)."""
        return float(self.first_weight()[:, self.elapsed_cols].detach().abs().max())

    def forward(self, z: torch.Tensor, extra: torch.Tensor, h0=None, e: torch.Tensor | None = None,
                e_rel: torch.Tensor | None = None, ectx: torch.Tensor | None = None,
                etfe: torch.Tensor | None = None, return_out: bool = False):
        """z: (B, N, 137 [+ n_rel]), extra: (B, N, n_extra), e: (B, N, emb) CNN embeddings (if ``cnn``)
        -> (a (B, N) seconds, logits (B, N, 17), h). E18 ``rel_emb``: ``e_rel`` = e minus its causal
        first-3-min median; a batch call from window 0 computes it (streaming passes it).
        E19 (b): ``ectx`` (B, N, d_ctx) the context embeddings (required with ``ctx``).
        N4 (training only): ``return_out`` also returns the sequence output the heads read, (B, N, d_out)."""
        parts = [] if self.proj is None else [self.proj(self.in_drop(z))]
        if self.cnn is not None:
            parts.append(e)
            if self.rel_emb:
                if e_rel is None:
                    assert h0 is None, "rel_emb: a batch call must start at window 0 (streaming passes e_rel)"
                    e_rel = e - expanding_median(e)
                parts.append(e_rel)
        if self.ctx is not None:
            if ectx is None:
                raise ValueError("ctx: pass the context embeddings (ctx_embed)")
            parts.append(ectx)
        if self.tfe is not None:
            if etfe is None:
                raise ValueError("tfe: pass the time-frequency embeddings (tfe_embed)")
            parts.append(etfe)
        if self.extra_mask is not None:
            extra = extra * self.extra_mask
        u = torch.cat(parts + [extra], -1)
        if self.blocks is None:
            out, h = self.gru(u, h0)
        elif self.kind == "tcn":       # re-run over the buffered inputs: exact within the receptive field
            x = self.tf_in(u)
            n_new = x.shape[1]
            if h0 is not None:
                x = torch.cat([h0[1], x], 1)
            buf = x[:, max(0, x.shape[1] - (self.rf - 1)):]
            for blk in self.blocks:
                x = blk(x)
            out = self.ln_f(x[:, -n_new:])
            h = (None, buf)
        else:
            hg, caches = (None, None) if h0 is None else h0
            if self.gru is not None:
                out, hg = self.gru(u, hg)
            else:
                out = self.tf_in(u)
            new = []
            for i, blk in enumerate(self.blocks):
                out, c = blk(out, None if caches is None else caches[i])
                new.append(c)
            if self.ln_f is not None:
                out = self.ln_f(out)
            h = (hg, new)
        out = self.drop(out)
        if return_out:
            return CAP * torch.sigmoid(self.head_a(out)).squeeze(-1), self.head_b(out), h, out
        return CAP * torch.sigmoid(self.head_a(out)).squeeze(-1), self.head_b(out), h


def decide_from_classes(engine: T1Net, logp_c: torch.Tensor, k: int) -> torch.Tensor:
    """Exact W-bMAE decision at window k from class log-probabilities (..., 17) of its remaining time.

    The class mass is spread over the onset times T >= t of that class in proportion to the prior:
    ``p(T) = prior(T) p(c(T - t)) / Z_c(t)``, then ``engine.decide`` (alpha = 1) applies the metric
    weights. ``engine`` supplies the grid, prior and weight tables (a ``T1Net``).
    """
    c, log_zc, valid, lp_valid, yc, wb = _decision_tables(engine, k, logp_c.device)
    S = torch.where(valid, logp_c.to(torch.float64)[..., c] - log_zc, 0.0)
    # = engine.decide(S, t, alpha = 1) with its k-only parts precomputed (same values, same order)
    wt = torch.softmax(lp_valid + S, -1) * wb
    cw = torch.cumsum(wt, -1)
    idx = torch.searchsorted(cw, cw[..., -1:] * 0.5).clamp_max(cw.shape[-1] - 1)
    return torch.nan_to_num(torch.gather(yc.expand(wt.shape), -1, idx).squeeze(-1), nan=0.0).clamp(0.0, CAP)


def _decision_tables(engine: T1Net, k: int, device) -> tuple:
    """The parts of ``decide_from_classes`` that depend on the window index k only (not on the data),
    computed once per (engine, k, device) and cached on the engine: the class of every grid point, the
    log class normaliser ``log Z_c(t)``, the ``T >= t`` masks, ``log prior`` restricted to the valid
    onsets (``engine.decide``'s mask), the clipped remaining times and the metric weight per grid point.
    The cache is a pure function of frozen buffers, so it is shared by deep copies (streaming)."""
    cache = engine.__dict__.setdefault("_decision_cache", {})
    key = (k, str(device))
    tb = cache.get(key)
    if tb is None:
        t = torch.tensor(STEP * (k + 1), dtype=torch.float64, device=device)
        y = engine.grid - t
        valid = y >= 0
        edges = torch.tensor(CLASS_EDGES, dtype=torch.float64, device=device)
        c = (torch.bucketize(y.clamp_min(0.0), edges, right=True) - 1).clamp(0, N_CLASSES - 1)
        prior = torch.exp(engine.log_prior) * valid
        Z = torch.zeros(N_CLASSES, dtype=torch.float64, device=device).scatter_add_(0, c, prior)
        # engine.decide: T >= t, and past the grid end keep its last point
        valid_d = y >= torch.minimum(y.amax(-1, keepdim=True), torch.zeros((), dtype=y.dtype, device=device))
        yc = y.clamp(0.0, CAP)
        lp_valid = torch.where(valid_d, engine.log_prior, torch.full((), -torch.inf, dtype=y.dtype, device=device))
        wb = engine.w_flat[engine.g4 + torch.bucketize(yc, engine.metric_edges, right=True)]
        tb = cache[key] = (c, torch.log(Z[c] + 1e-300), valid, lp_valid, yc, wb)
    return tb


CE_W_KINDS = ("rec", "met")


def ce_w_cfg(cw: dict | None) -> dict | None:
    """N5: a member's ``train.ce_w`` (head B's window CE weights) normalised: None (off, uniform) or
    dict(kind, gamma): ``rec`` = (1 / the recording's number of windows) ** gamma (default 1), ``met`` = the
    metric window weight (``metric.window_weights``) ** gamma (default 0.5)."""
    if not cw:
        return None
    kind = cw["kind"]
    assert kind in CE_W_KINDS, kind
    return dict(kind=kind, gamma=float(cw.get("gamma", 1.0 if kind == "rec" else 0.5)))


def ce_w_correction(engine: T1Net, k: int, cw: dict | None, device) -> torch.Tensor:
    """N5: (17,) float64 offset to add to the class log-probabilities at window k of a head B trained with
    window CE weights ``cw`` (``ce_w_cfg``), before pooling and ``decide_from_classes``; zeros for None.

    Both weightings are functions w_k(T) of the onset T at a given k (``rec``: 1 / floor(T / 5); ``met``: the
    engine's metric weight ``wb`` of window k), so the weighted CE's optimum is q(c) ∝ Σ_{T ∈ c} p(T) w_k(T).
    Under ``decide_from_classes``' assumption (p(T) follows the prior within a class) the class posterior is
    recovered exactly by ``log Σ_{T ∈ c, T >= t} prior(T) - log Σ_{T ∈ c, T >= t} prior(T) w_k(T)`` (0 for a
    class without valid onsets). Cached on the engine per (k, kind, gamma, device), as ``_decision_tables``."""
    if cw is None:
        return torch.zeros(N_CLASSES, dtype=torch.float64, device=device)
    cache = engine.__dict__.setdefault("_ce_w_cache", {})
    key = (k, cw["kind"], cw["gamma"], str(device))
    corr = cache.get(key)
    if corr is None:
        c, _, valid, _, _, wb = _decision_tables(engine, k, device)
        prior = torch.exp(engine.log_prior.to(device)) * valid
        if cw["kind"] == "rec":
            w = torch.floor(engine.grid.to(device) / STEP + 1e-9).clamp_min(1.0).reciprocal() ** cw["gamma"]
        else:
            w = wb ** cw["gamma"]
        z = torch.zeros(N_CLASSES, dtype=torch.float64, device=device)
        Z, Zw = z.scatter_add(0, c, prior), z.scatter_add(0, c, prior * w)
        corr = cache[key] = torch.where(Z > 0, torch.log(Z.clamp_min(1e-300)) - torch.log(Zw.clamp_min(1e-300)), 0.0)
    return corr


class T2Bundle(nn.Module):
    """Frozen T2 ensemble: shared features, standardization and decision engine (a T1Net whose MLP is
    unused) plus, per seed, the head-A and the head-B snapshot of one training run.

    Window inputs ``z`` = the 137 standardized T1 features, then (E07 ``phys``) the standardized
    ``PhysioFeatures``; ``with_rel`` appends the E05 ``rel`` columns and (E07 ``rel2``) a second
    ``RelFeatures`` over the names of ``z`` (e.g. the 1-min trend of the EMG features).
    With ``n_seeds`` = 0 it is the input pipeline alone (the trainer uses it that way)."""

    def __init__(self, n_seeds: int, n_extra: int = 2 + N_PHASE, proj: int = 48, hidden: int = 96,
                 t_max: float = 2400.0, zclip: float = 6.0, cnn: dict | None = None, rel: dict | None = None,
                 phys: dict | None = None, rel2: dict | None = None, seq: dict | None = None,
                 ctx: dict | None = None, tfe: dict | None = None):
        super().__init__()
        self.cnn_cfg = dict(cnn) if cnn else None
        self.ctx_cfg = dict(ctx) if ctx else None
        self.tfe_cfg = dict(tfe) if tfe else None
        self.rel_cfg = dict(rel) if rel else None
        self.phys_cfg = dict(phys) if phys else None
        self.rel2_cfg = dict(rel2) if rel2 else None
        self.seq_cfg = dict(seq) if seq else None
        self.engine = T1Net(n_members=1, hidden=1, t_max=t_max, zclip=zclip)
        self.rel = RelFeatures(**rel) if rel else None
        self.phys = PhysioFeatures(**phys, zclip=zclip) if phys else None
        self.names = feature_names() + (physio_names(self.phys.groups) if phys else [])
        self.rel2 = RelFeatures(**rel2, names=self.names) if rel2 else None
        n_rel = sum(m.n_out for m in (self.phys, self.rel, self.rel2) if m is not None)
        self.net_a = nn.ModuleList(T2Net(n_extra, proj, hidden, cnn=cnn, n_rel=n_rel, seq=seq, ctx=ctx, tfe=tfe)
                                   for _ in range(n_seeds))
        self.net_b = nn.ModuleList(T2Net(n_extra, proj, hidden, cnn=cnn, n_rel=n_rel, seq=seq, ctx=ctx, tfe=tfe)
                                   for _ in range(n_seeds))

    def config(self) -> dict:
        n = self.net_a[0]
        proj = 0 if n.proj is None else n.proj.out_features
        n_cnn = 0 if n.cnn is None else n.cnn.emb * (2 if n.rel_emb else 1)
        out = dict(module=["task_3.model_t1", "task_3.model_t2"], version="t2v1" if n.cnn is None else "t2v2",
                   n_seeds=len(self.net_a), n_extra=n.d_in - proj - n_cnn - n.d_ctx - n.d_tfe, proj=proj,
                   hidden=n.hidden, t_max=float(self.engine.grid[-1]), zclip=self.engine.zclip)
        if self.cnn_cfg:
            out["cnn"] = self.cnn_cfg
        if self.rel_cfg:
            out["rel"] = self.rel_cfg
        if self.phys_cfg:
            out["phys"] = self.phys_cfg
        if self.rel2_cfg:
            out["rel2"] = self.rel2_cfg
        if self.seq_cfg:
            out["seq"] = self.seq_cfg
        if self.ctx_cfg:
            out["ctx"] = self.ctx_cfg
        if self.tfe_cfg:
            out["tfe"] = self.tfe_cfg
        return out

    def window_z(self, x: torch.Tensor) -> torch.Tensor:
        """Raw windows (B, 4, 640) uV -> standardized window inputs (B, 137 [+ n_phys]) float32."""
        z = self.engine.standardize(self.engine.features(x))
        return z if self.phys is None else torch.cat([z, self.phys.standardized(x)], -1)

    def with_rel(self, z: torch.Tensor) -> torch.Tensor:
        """Padded window inputs (R, N, 137 [+ n_phys]) -> the networks' ``z`` input."""
        return torch.cat([z] + [m.batch(z) for m in (self.rel, self.rel2) if m is not None], -1)


def _embed_padded(net: T2Net, x: torch.Tensor | None, chunk: int = 4096) -> torch.Tensor | None:
    """CNN embeddings of padded raw windows x (R, N, 4, 640) -> (R, N, emb) (None without a CNN)."""
    if net.cnn is None:
        return None
    flat = x.reshape(-1, *x.shape[2:])
    valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)    # padding comes last: causal stats unaffected
    return cnn_embed(net.cnn, flat, valid, chunk).reshape(*x.shape[:2], -1)


@torch.no_grad()
def bundle_predict(bundle: T2Bundle, z: torch.Tensor, extra: torch.Tensor,
                   x: torch.Tensor | None = None) -> torch.Tensor:
    """Batch twin of ``T2Stream``: z (R, N, 137) standardized T1 features, extra (R, N, n_extra),
    x (R, N, 4, 640) raw windows (CNN or physiology bundles only) -> (R, N) predictions."""
    if bundle.ctx_cfg:
        raise NotImplementedError("E19 (b) ctx members: T2Ensemble only (ensemble_predict / T2EnsembleStream)")
    if bundle.phys is not None:
        zp = torch.cat([bundle.phys.standardized(c) for c in x.reshape(-1, *x.shape[2:]).split(4096)])
        z = torch.cat([z, zp.reshape(*x.shape[:2], -1)], -1)
    z = bundle.with_rel(z)
    a = torch.stack([net(z, extra, e=_embed_padded(net, x))[0] for net in bundle.net_a]).double().mean(0)
    bs = []
    for net in bundle.net_b:
        lp = torch.log_softmax(net(z, extra, e=_embed_padded(net, x))[1].double(), -1)
        bs.append(torch.stack([decide_from_classes(bundle.engine, lp[:, k], k) for k in range(z.shape[1])], 1))
    return (0.5 * (a + torch.stack(bs).mean(0))).clamp(0.0, CAP)


class T2Stream:
    """What ``load_model`` returns: ``reset_state`` / ``predict`` over a shared, frozen ``T2Bundle``."""

    def __init__(self, bundle: T2Bundle):
        if any(n.cnn is not None and (n.cnn.in_norm or n.rel_emb) for n in [*bundle.net_a, *bundle.net_b]):
            raise NotImplementedError("E18 in_norm / rel_emb stream through T2EnsembleStream only")
        if bundle.ctx_cfg:
            raise NotImplementedError("E19 (b) ctx members stream through T2EnsembleStream only")
        self.bundle = bundle
        self.reset_state()

    def reset_state(self):
        self.k = 0
        self.h = [None] * (2 * len(self.bundle.net_a))
        self.rel_st = {}
        self.rel2_st = {}

    def __deepcopy__(self, memo):
        new = copy.copy(self)            # shares the frozen bundle
        new.h = [clone_state(h) for h in self.h]
        new.rel_st = {k: v.clone() if torch.is_tensor(v) else v for k, v in self.rel_st.items()}
        new.rel2_st = {k: v.clone() if torch.is_tensor(v) else v for k, v in self.rel2_st.items()}
        return new

    @torch.inference_mode()
    def predict(self, X: torch.Tensor) -> torch.Tensor:
        bd, n_seeds = self.bundle, len(self.bundle.net_a)
        eng = bd.engine
        x = torch.nan_to_num(X.to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0).clamp(-CLAMP_UV, CLAMP_UV)
        z = bd.window_z(x)                          # (B, 137 [+ n_phys]) float32
        out = []
        for i in range(x.shape[0]):     # B = 1 in streamed evaluation; rows are consecutive windows
            zi = torch.cat([z[i]] + [m.step(z[i], st) for m, st in ((bd.rel, self.rel_st), (bd.rel2, self.rel2_st))
                                     if m is not None])
            zi = zi.view(1, 1, -1)
            ei = extra_inputs(1, device=x.device, start=self.k).view(1, 1, -1)
            xi = x[i:i + 1]
            a_vals, b_vals = [], []
            for s, net in enumerate(bd.net_a):
                e = None if net.cnn is None else net.cnn(xi).view(1, 1, -1)
                a, _, self.h[s] = net(zi, ei, self.h[s], e=e)
                a_vals.append(a.reshape(()).double())
            for s, net in enumerate(bd.net_b):
                e = None if net.cnn is None else net.cnn(xi).view(1, 1, -1)
                _, logits, self.h[n_seeds + s] = net(zi, ei, self.h[n_seeds + s], e=e)
                b_vals.append(decide_from_classes(eng, torch.log_softmax(logits.reshape(-1).double(), -1), self.k))
            self.k += 1
            out.append(0.5 * (torch.stack(a_vals).mean() + torch.stack(b_vals).mean()))
        return torch.stack(out).clamp(0.0, CAP).to(torch.float32)


# ---------------------------------------------------------------- E11: multi-recipe head-B ensemble
POOLS = ("log", "dec")


class T2Ensemble(nn.Module):
    """Frozen E11 ensemble: the head-B snapshots of T2 runs of one or more recipes, decoded once on a pool.

    ``members``: one dict per network with its recipe's input config (``proj``, ``hidden``, ``n_extra``,
    ``cnn`` and the optional ``rel``, ``phys``, ``rel2``). The members share one input pipeline
    (``inp``: a ``T2Bundle`` without networks): the engine (T1 features, standardization, prior,
    decision tables), ``rel`` and ``rel2`` (identical in every member that has them) and the union of
    the ``phys`` groups. The full window input is ``z_full = [137 | phys | rel | rel2]``; member m reads
    the columns ``cols_<m>`` (its own training-time order).

    ``pool``: ``"log"`` (E11) = one exact W-bMAE decision on the normalised mean of the members'
    class log-probabilities (geometric pool); ``"dec"`` = the mean of the members' decisions.

    ``fuse()`` (called by ``load_model_dir``) builds the serving path: batch norm folded into the
    convolutions, the members' CNNs as conv groups of one network, one batched GRU step, so a call
    costs about one member's kernel launches. ``ensemble_predict`` is the unfused batch twin.
    E10: members may use another sequence model (``seq``: causal transformer, GRU + attention); each
    group of members sharing one is stepped as a batch, with its KV caches in the stream state.
    E19 (b): members may add the 30-s ``ctx`` encoder (one shared config); the fused path runs the ctx
    members' encoders as one ``FusedWindowCNN`` on the last ``n_win`` windows (kept in the stream state),
    and members without it get zero weights on those inputs. N2: members may add the ``tfe`` encoder (one
    shared config), fused as ``FusedTFEncoder`` (one shared transform per call), zero weights likewise.
    """

    def __init__(self, members: list[dict], t_max: float = 2400.0, zclip: float = 6.0, pool: str = "log"):
        super().__init__()
        assert pool in POOLS and members, (pool, len(members))
        self.members = [dict(m) for m in members]
        self.pool = pool
        rel = [m["rel"] for m in members if m.get("rel")]
        rel2 = [m["rel2"] for m in members if m.get("rel2")]
        assert all(r == rel[0] for r in rel) and all(r == rel2[0] for r in rel2), "rel / rel2 must agree"
        groups = sorted({g for m in members if m.get("phys") for g in m["phys"]["groups"]}, key=PHYS_GROUPS.index)
        self.inp = T2Bundle(0, t_max=t_max, zclip=zclip, rel=rel[0] if rel else None,
                            phys=dict(groups=groups) if groups else None, rel2=rel2[0] if rel2 else None)
        names = self.inp.names                                          # 137 + phys union
        n_rel = self.inp.rel.n_out if self.inp.rel is not None else 0
        n_rel2 = self.inp.rel2.n_out if self.inp.rel2 is not None else 0
        self.n_full = len(names) + n_rel + n_rel2
        self.nets = nn.ModuleList()
        for i, m in enumerate(members):
            mnames = feature_names() + (physio_names(m["phys"]["groups"]) if m.get("phys") else [])
            cols = [names.index(n) for n in mnames]
            if m.get("rel"):
                cols += list(range(len(names), len(names) + n_rel))
            if m.get("rel2"):     # rel2 over the member's names = the same columns, by name
                assert RelFeatures(**m["rel2"], names=mnames).n_out == n_rel2
                cols += list(range(len(names) + n_rel, self.n_full))
            self.register_buffer(f"cols_{i}", torch.tensor(cols))
            n_rel_m = len(cols) - N_FEAT
            self.nets.append(T2Net(m["n_extra"], m["proj"], m["hidden"], cnn=m.get("cnn"), n_rel=n_rel_m,
                                   seq=m.get("seq"), ctx=m.get("ctx"), tfe=m.get("tfe")))
        ctx = [m["ctx"] for m in members if m.get("ctx")]
        assert all(c == ctx[0] for c in ctx), "E19 (b): the ctx members must share one ctx config"
        self.ctx_idx = [i for i, m in enumerate(members) if m.get("ctx")]
        tfe = [m["tfe"] for m in members if m.get("tfe")]
        assert all(t == tfe[0] for t in tfe), "N2: the tfe members must share one tfe config"
        self.tfe_idx = [i for i, m in enumerate(members) if m.get("tfe")]
        # windows of raw signal kept in the stream state (0: none): E19 (b) ctx members need their last n_win,
        # N3 tfe ctx members the previous one; each reads the end of the shared buffer
        self.ctx_win = self.nets[self.ctx_idx[0]].ctx.n_win if ctx else 0
        self.tfe_win = self.nets[self.tfe_idx[0]].tfe.n_win if tfe and self.nets[self.tfe_idx[0]].tfe.ctx else 0
        self.n_win = max(self.ctx_win, self.tfe_win)
        self.fused = None

    @property
    def engine(self) -> T1Net:
        return self.inp.engine

    def cols(self, i: int) -> torch.Tensor:
        return getattr(self, f"cols_{i}")

    def config(self) -> dict:
        return dict(module=["task_3.model_t1", "task_3.model_t2"], version="t2ens", pool=self.pool,
                    t_max=float(self.engine.grid[-1]), zclip=self.engine.zclip, members=self.members)

    # ---- serving path
    @torch.no_grad()
    def fuse(self) -> T2Ensemble:
        """Stack the members' frozen weights for ``step``: one CNN pass and one input projection for all
        members, then one batched step per group of members with the same sequence model (E10: GRU,
        transformer, GRU + attention; a GRU-only ensemble is one group, exactly the E11 path)."""
        nets = list(self.nets)
        n0 = nets[0]
        assert all(n.cnn is not None and n.proj is not None for n in nets), "fused path needs CNN + features"
        if any(n.cnn.in_norm or n.rel_emb for n in nets):
            raise NotImplementedError("E18 in_norm / rel_emb: no fused serving path yet (batch twin only)")
        P = n0.proj.out_features
        assert all(n.proj.out_features == P and n.d_in - n.d_ctx - n.d_tfe == n0.d_in - n0.d_ctx - n0.d_tfe
                   for n in nets), "members differ in shape"
        d_ctx = max(n.d_ctx for n in nets)
        d_tfe = max(n.d_tfe for n in nets)
        dev = n0.head_b.weight.device
        Wp = torch.zeros(len(nets), P, self.n_full, device=dev)
        for i, n in enumerate(nets):
            Wp[i][:, self.cols(i)] = n.proj.weight
        groups: dict[str, list[int]] = {}
        for i, (n, m) in enumerate(zip(nets, self.members, strict=True)):
            groups.setdefault(json.dumps([n.kind, n.hidden, m.get("seq")], sort_keys=True), []).append(i)
        order = [i for idx in groups.values() for i in idx]
        ci, ti = self.ctx_idx, self.tfe_idx
        self.fused = dict(proj_w=Wp, proj_b=torch.stack([n.proj.bias for n in nets]),
                          cnn=FusedWindowCNN([n.cnn for n in nets]).to(dev),
                          ctx=FusedWindowCNN([nets[i].ctx for i in ci]).to(dev) if ci else None,
                          ctx_idx=None if len(ci) == len(nets) else torch.tensor(ci, device=dev), d_ctx=d_ctx,
                          tfe=FusedTFEncoder([nets[i].tfe for i in ti]).to(dev) if ti else None,
                          tfe_idx=None if len(ti) == len(nets) else torch.tensor(ti, device=dev), d_tfe=d_tfe,
                          groups=[_fuse_group([nets[i] for i in idx], idx, dev, d_ctx, d_tfe)
                                  for idx in groups.values()],
                          inv=None if order == list(range(len(nets))) else
                          torch.argsort(torch.tensor(order, device=dev)))
        return self

    def step(self, z: torch.Tensor, extra: torch.Tensor, x: torch.Tensor, h: list | None,
             xc: torch.Tensor | None = None, fill: int = 0):
        """One window for all members: z (n_full,), extra (n_extra,), x (1, 4, 640) uV, h None (start of a
        recording) or the per-group states -> (head-B log-probabilities (M, 17) float64, new h).
        E19 (b): ``xc`` (1, 4, n_win * 640) the last ``n_win`` windows (this one last) and ``fill`` the number
        of real ones (ctx members and N3 tfe ctx members only)."""
        f = self.fused
        e = f["cnn"](x)[0]                                                  # (M, emb)
        zp = torch.einsum("mpd,d->mp", f["proj_w"], z) + f["proj_b"]
        parts = [zp, e]
        if f["ctx"] is not None:
            w = self.ctx_win
            ec = f["ctx"](xc if w == self.n_win else xc[..., -w * WIN:], min(fill, w))[0]   # (M_ctx, d_ctx)
            if f["ctx_idx"] is not None:
                ec = ec.new_zeros(len(zp), f["d_ctx"]).index_copy_(0, f["ctx_idx"], ec)
            parts.append(ec)
        if f["tfe"] is not None:            # N2: the shared transform once, the members' encoders fused
            w = self.tfe_win                # N3 ctx: the previous + current window
            et = (f["tfe"](xc[..., -w * WIN:], min(fill, w)) if w else f["tfe"](x))[0]  # (M_tfe, d_tfe)
            if f["tfe_idx"] is not None:
                et = et.new_zeros(len(zp), f["d_tfe"]).index_copy_(0, f["tfe_idx"], et)
            parts.append(et)
        u = torch.cat(parts + [extra.expand(len(zp), -1)], -1)
        groups = f["groups"]
        if h is None:
            h = [None] * len(groups)
        logits, new = [], []
        for g, hg in zip(groups, h, strict=True):
            out, hg = _group_step(g, u if len(groups) == 1 else u[g["idx"]], hg)
            logits.append(torch.baddbmm(g["b_b"][:, :, None], g["w_b"], out[:, :, None])[..., 0])
            new.append(hg)
        lg = logits[0] if len(logits) == 1 else torch.cat(logits)
        if f["inv"] is not None:
            lg = lg[f["inv"]]
        return torch.log_softmax(lg.double(), -1), new

    def decide(self, lp: torch.Tensor, k: int) -> torch.Tensor:
        """Members' log-probabilities (..., M, 17) at window k -> decisions (...)."""
        if self.pool == "log":
            return decide_from_classes(self.engine, torch.log_softmax(lp.mean(-2), -1), k)
        return decide_from_classes(self.engine, lp, k).mean(-1)


def _fuse_group(nets: list[T2Net], idx: list[int], dev, d_ctx: int = 0, d_tfe: int = 0) -> dict:
    """Stacked frozen weights of members ``idx`` that share one sequence model (``T2Ensemble.fuse``);
    ``d_ctx``: the ensemble's E19 (b) context inputs (zero weights for members without them)."""
    def st(get):
        return torch.stack([get(n) for n in nets])

    n0 = nets[0]
    g = dict(idx=torch.tensor(idx, device=dev), w_b=st(lambda n: n.head_b.weight), b_b=st(lambda n: n.head_b.bias))
    if n0.gru is not None:
        g.update(w_ih=st(lambda n: n.first_weight_padded(d_ctx, d_tfe)), b_ih=st(lambda n: n.gru.bias_ih_l0),
                 w_hh=st(lambda n: n.gru.weight_hh_l0), b_hh=st(lambda n: n.gru.bias_hh_l0))
    else:
        g.update(in_w=st(lambda n: n.first_weight_padded(d_ctx, d_tfe)), in_b=st(lambda n: n.tf_in.bias))
    if n0.ln_f is not None:
        g.update(lnf_w=st(lambda n: n.ln_f.weight), lnf_b=st(lambda n: n.ln_f.bias), lnf_eps=n0.ln_f.eps)
    g["blocks"], g["tcn"] = [], []
    if n0.kind == "tcn":                # the members' convolutions as conv groups (weights stacked on out-channels)
        g["rf"] = n0.rf
        for j, b0 in enumerate(n0.blocks):
            bs = [n.blocks[j] for n in nets]
            g["tcn"].append(dict(ln_w=torch.stack([b.ln.weight for b in bs])[:, None],
                                 ln_b=torch.stack([b.ln.bias for b in bs])[:, None], ln_eps=b0.ln.eps,
                                 conv_w=torch.cat([b.conv.weight for b in bs]), conv_b=torch.cat([b.conv.bias for b in bs]),
                                 dil=b0.conv.dilation[0], pad=b0.pad,
                                 pw_w=torch.stack([b.pw.weight for b in bs]), pw_b=torch.stack([b.pw.bias for b in bs])[:, None]))
        return g
    if n0.ln_f is not None and not g["tcn"]:      # attention groups: fold the final LN affine into head B
        g["w_b"], g["b_b"] = g["w_b"] * g["lnf_w"][:, None, :], g["b_b"] + torch.einsum("mcd,md->mc", g["w_b"], g["lnf_b"])
        g["lnf_folded"] = True
    for j, b0 in enumerate(n0.blocks or []):
        bs = [n.blocks[j] for n in nets]
        H, dh = b0.att.heads, b0.att.dh
        d = H * dh
        # LN1's affine and the 1/sqrt(dh) query scale folded into the qkv projection
        W, bias = torch.stack([b.att.qkv.weight for b in bs]), torch.stack([b.att.qkv.bias for b in bs])
        ga, be = torch.stack([b.ln1.weight for b in bs]), torch.stack([b.ln1.bias for b in bs])
        bias = bias + torch.einsum("mod,md->mo", W, be)
        W = W * ga[:, None, :]
        scale = torch.ones(3 * d, device=dev)
        scale[:d] = 1.0 / math.sqrt(dh)
        dist = torch.arange(ALIBI_LMAX - 1, -1, -1, device=dev, dtype=torch.float32)
        b = dict(heads=H, dh=dh, ln1_eps=b0.ln1.eps, slopes=b0.att.slopes.to(dev),
                 alibi=(-b0.att.slopes.to(dev)[:, None] * dist)[None, :, None, :],        # (1, H, 1, LMAX)
                 qkv_w=W * scale[None, :, None], qkv_b=(bias * scale[None])[:, :, None],
                 out_w=torch.stack([b.att.out.weight for b in bs]),
                 out_b=torch.stack([b.att.out.bias for b in bs])[:, :, None])
        if b0.ff is not None:       # LN2's affine folded into the first FFN layer
            W1, b1 = torch.stack([b.ff[0].weight for b in bs]), torch.stack([b.ff[0].bias for b in bs])
            ga, be = torch.stack([b.ln2.weight for b in bs]), torch.stack([b.ln2.bias for b in bs])
            b.update(ln2_eps=b0.ln2.eps, ff1_w=W1 * ga[:, None, :],
                     ff1_b=(b1 + torch.einsum("mfd,md->mf", W1, be))[:, :, None],
                     ff2_w=torch.stack([b.ff[2].weight for b in bs]),
                     ff2_b=torch.stack([b.ff[2].bias for b in bs])[:, :, None])
        g["blocks"].append(b)
    return g


def _ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    return nn.functional.layer_norm(x, x.shape[-1:], eps=eps) * w + b


def _block_step(b: dict, x: torch.Tensor, cache: tuple | None):
    """One window through stacked ``AttnBlock``s of M members (weights folded by ``_fuse_group``):
    x (M, d), cache None or (k, v) (M, H, n, dh)."""
    M, d = x.shape
    H, dh = b["heads"], b["dh"]
    F = nn.functional
    y = F.layer_norm(x, (d,), eps=b["ln1_eps"])
    q, k, v = torch.baddbmm(b["qkv_b"], b["qkv_w"], y[:, :, None]).view(M, 3, H, 1, dh).unbind(1)  # (M, H, 1, dh)
    if cache is None:
        K, V = k, v
    else:
        K, V = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
    n = K.shape[2]
    mask = b["alibi"][..., ALIBI_LMAX - n:] if n <= ALIBI_LMAX else \
        -b["slopes"][None, :, None, None] * torch.arange(n - 1, -1, -1, device=x.device, dtype=x.dtype)
    # plain matmul / softmax: F.scaled_dot_product_attention's fused CUDA kernels need an aligned mask
    # (a sliced ALiBi table crashed on the 2080 with "misaligned address") and differ by device
    o = torch.matmul(torch.softmax(torch.matmul(q, K.transpose(-1, -2)) + mask, -1), V)  # (M, H, 1, dh)
    x = torch.baddbmm(x[:, :, None] + b["out_b"], b["out_w"], o.reshape(M, d, 1))
    if "ff1_w" in b:
        y = F.gelu(torch.baddbmm(b["ff1_b"], b["ff1_w"], F.layer_norm(x[..., 0], (d,), eps=b["ln2_eps"])[:, :, None]))
        x = torch.baddbmm(x + b["ff2_b"], b["ff2_w"], y)
    return x[..., 0], (K, V)


def _group_step(g: dict, u: torch.Tensor, h: tuple | None):
    """One window for a fused group: u (M, d_in) inputs, h None or (GRU hidden or None, [(k, v) per block])
    -> (sequence output (M, d) for head B, new h)."""
    hg, caches = (None, None) if h is None else h
    if g["tcn"]:                        # E10 tcn: re-run over the buffered projected inputs
        x = (torch.einsum("mod,md->mo", g["in_w"], u) + g["in_b"])[:, None]          # (M, 1, d)
        if caches is not None:
            x = torch.cat([caches, x], 1)
        buf = x[:, max(0, x.shape[1] - (g["rf"] - 1)):]
        M, n, d = x.shape
        for b in g["tcn"]:
            y = _ln(x, b["ln_w"], b["ln_b"], b["ln_eps"]).transpose(1, 2).reshape(1, M * d, n)
            y = nn.functional.conv1d(nn.functional.pad(y, (b["pad"], 0)), b["conv_w"], b["conv_b"],
                                     dilation=b["dil"], groups=M)
            y = nn.functional.gelu(y.view(M, d, n).transpose(1, 2))
            x = x + torch.einsum("mod,mnd->mno", b["pw_w"], y) + b["pw_b"]
        return _ln(x[:, -1], g["lnf_w"], g["lnf_b"], g["lnf_eps"]), (None, buf)
    if "w_ih" in g:
        if hg is None:
            hg = u.new_zeros(len(u), g["w_hh"].shape[-1])
        H = hg.shape[-1]
        gi = torch.baddbmm(g["b_ih"][:, :, None], g["w_ih"], u[:, :, None])[..., 0]
        gh = torch.baddbmm(g["b_hh"][:, :, None], g["w_hh"], hg[:, :, None])[..., 0]
        r, zg = torch.sigmoid(gi[:, :2 * H] + gh[:, :2 * H]).chunk(2, -1)
        hg = (1 - zg) * torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:]) + zg * hg
        out = hg
    else:
        out = torch.baddbmm(g["in_b"][:, :, None], g["in_w"], u[:, :, None])[..., 0]
    new = []
    for j, b in enumerate(g["blocks"]):
        out, c = _block_step(b, out, None if caches is None else caches[j])
        new.append(c)
    if g.get("lnf_folded"):         # the final LN's affine lives in head B (``_fuse_group``)
        out = nn.functional.layer_norm(out, out.shape[-1:], eps=g["lnf_eps"])
    elif "lnf_w" in g:
        out = _ln(out, g["lnf_w"], g["lnf_b"], g["lnf_eps"])
    return out, (hg, new)


class FusedWindowCNN(nn.Module):
    """M frozen ``WindowCNN``s as one network: eval-mode batch norm folded into each convolution, the
    stem dense over the shared derivations (members stacked on the output channels), the residual
    blocks as M conv groups, per-member output linear and layer norm. Equal to the members up to float
    rounding (``tests/test_ensemble.py``). E19 (b): M ``ContextCNN``s (one shared architecture) the same
    way, with their masked demean and pooling (``forward(xc, fill)``)."""

    def __init__(self, cnns: list[WindowCNN] | list[ContextCNN]):
        super().__init__()
        self.M = len(cnns)
        self.ctx = isinstance(cnns[0], ContextCNN)
        assert all(isinstance(c, ContextCNN) == self.ctx for c in cnns), "WindowCNN and ContextCNN mixed"
        if self.ctx:
            assert len({(c.n_win, c.step) for c in cnns}) == 1, "ContextCNNs differ"
            self.step = cnns[0].step
            self._masks: dict = {}

        def fold(conv, bn):
            s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            return conv.weight * s[:, None, None], bn.bias - bn.running_mean * s

        def cat(pairs):
            w, b = zip(*pairs)
            return torch.cat(w), torch.cat(b)

        def buf(name, t):
            self.register_buffer(name, t.detach().clone(), persistent=False)

        c0 = cnns[0]
        w, b = cat(fold(c.stem[0], c.stem[1]) for c in cnns)
        buf("stem_w", w)
        buf("stem_b", b)
        self.stem_stride, self.stem_pad = c0.stem[0].stride[0], c0.stem[0].padding[0]
        self.block_cfg = []                                                 # (dilation, padding, has skip conv)
        for j, blk in enumerate(c0.blocks):
            for i, (conv, bn) in enumerate(((blk.c1, blk.b1), (blk.c2, blk.b2)), 1):
                w, b = cat(fold(getattr(c.blocks[j], f"c{i}"), getattr(c.blocks[j], f"b{i}")) for c in cnns)
                buf(f"blk{j}_w{i}", w)
                buf(f"blk{j}_b{i}", b)
            skip = not isinstance(blk.skip, nn.Identity)
            if skip:
                buf(f"blk{j}_ws", torch.cat([c.blocks[j].skip.weight for c in cnns]))
            self.block_cfg.append((blk.c1.dilation[0], blk.c1.padding[0], skip))
        lin = [c.out[1] for c in cnns]
        ln = [c.out[2] for c in cnns]
        buf("out_w", torch.stack([m.weight for m in lin]))                  # (M, emb, 2 w2)
        buf("out_b", torch.stack([m.bias for m in lin]))
        buf("ln_w", torch.stack([m.weight for m in ln]))
        buf("ln_b", torch.stack([m.bias for m in ln]))
        self.ln_eps = ln[0].eps

    def masks(self, L: int, fill: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """E19 (b): ``context_masks`` of one context with ``fill`` real windows, cached per (L, fill, device)."""
        key = (L, int(fill), str(device))
        m = self._masks.get(key)
        if m is None:
            ms, mt = context_masks(L, torch.tensor([int(fill)], device=device), self.step)
            m = self._masks[key] = (ms, mt[:, None])                     # mt (1, 1, 1, T) for (B, M, C, T)
        return m

    def forward(self, x: torch.Tensor, fill: int | None = None) -> torch.Tensor:
        """(B, 4, 640) uV -> (B, M, emb). E19 (b) ``ContextCNN``s: x (1, 4, n_win * 640), ``fill`` real windows."""
        F = nn.functional
        x = x.to(torch.float32)
        mt = None
        if self.ctx:
            ms, mt = self.masks(x.shape[-1], fill, x.device)
            x = (x - (x * ms).sum(-1, keepdim=True) / ms.sum(-1, keepdim=True)) * ms
        else:
            x = x - x.mean(-1, keepdim=True)
        d = torch.cat([x, x[:, 1:2] - x[:, 2:3], x[:, 0:1] - x[:, 3:4]], 1)
        d = torch.sign(d) * torch.log1p(d.abs() / 10.0)
        h = F.gelu(F.conv1d(d, self.stem_w, self.stem_b, stride=self.stem_stride, padding=self.stem_pad))
        for j, (dil, pad, skip) in enumerate(self.block_cfg):
            y = F.gelu(F.conv1d(h, getattr(self, f"blk{j}_w1"), getattr(self, f"blk{j}_b1"), padding=pad,
                                dilation=dil, groups=self.M))
            y = F.conv1d(y, getattr(self, f"blk{j}_w2"), getattr(self, f"blk{j}_b2"), padding=pad, dilation=dil,
                         groups=self.M)
            sk = F.conv1d(h, getattr(self, f"blk{j}_ws"), groups=self.M) if skip else h
            h = F.avg_pool1d(F.gelu(y + sk), 2)
        h = h.view(h.shape[0], self.M, -1, h.shape[-1])
        pooled = masked_mean_logvar(h, mt)
        e = torch.einsum("bmi,moi->bmo", pooled, self.out_w) + self.out_b
        mu = e.mean(-1, keepdim=True)
        var = e.var(-1, correction=0, keepdim=True)
        return (e - mu) / torch.sqrt(var + self.ln_eps) * self.ln_w + self.ln_b


class FusedTFEncoder(nn.Module):
    """N2: M frozen ``TFEncoder``s of one transform (same ``kind`` and settings) as one network. The fixed
    transform runs once per call and is shared; each member's input batch norm is an explicit per-member
    affine (folding it into the zero-padded stem convolution would change the border values); the stem
    and residual convolutions run as M conv groups with their batch norm folded; per-member output linear
    and layer norm. Equal to the members up to float rounding (``tests/test_n2_tfe.py``).
    N3: the transform's options (``coh``, ``ctx``, ``f_max``) are shared too; each member's coherency batch norm
    and linear map are folded into its output linear (``out_wc``: (M, emb, n_coh), exact up to rounding, since
    dropout is the identity in eval mode). ``ctx``: ``forward(x, fill)`` with x the last 2 windows."""

    def __init__(self, tfes: list[TFEncoder]):
        super().__init__()
        t0 = tfes[0]
        fixed = "kern" if t0.kind == "cwt" else "basis"
        assert all(t.kind == t0.kind and t.n_out == t0.n_out and t.coh == t0.coh and t.ctx == t0.ctx
                   and torch.equal(getattr(t, fixed), getattr(t0, fixed)) for t in tfes), "TFEncoders differ in transform"
        self.M, self.spec = len(tfes), copy.deepcopy(t0).eval()          # the shared fixed transform
        self.coh, self.ctx, self.n_win = t0.coh, t0.ctx, t0.n_win

        def fold(conv, bn):
            s_ = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            return conv.weight * s_[:, None, None], bn.bias - bn.running_mean * s_

        def buf(name, t):
            self.register_buffer(name, t.detach().clone(), persistent=False)

        s_in = [t.norm.weight / torch.sqrt(t.norm.running_var + t.norm.eps) for t in tfes]
        buf("in_s", torch.stack(s_in))                                                     # (M, C)
        buf("in_b", torch.stack([t.norm.bias - t.norm.running_mean * si for t, si in zip(tfes, s_in, strict=True)]))
        w, b = zip(*(fold(t.stem[0], t.stem[1]) for t in tfes))
        buf("stem_w", torch.cat(w))
        buf("stem_b", torch.cat(b))
        self.block_cfg = []
        for j, blk in enumerate(t0.blocks):
            for i in (1, 2):
                w, b = zip(*(fold(getattr(t.blocks[j], f"c{i}"), getattr(t.blocks[j], f"b{i}")) for t in tfes))
                buf(f"blk{j}_w{i}", torch.cat(w))
                buf(f"blk{j}_b{i}", torch.cat(b))
            skip = not isinstance(blk.skip, nn.Identity)
            if skip:
                buf(f"blk{j}_ws", torch.cat([t.blocks[j].skip.weight for t in tfes]))
            self.block_cfg.append((blk.c1.dilation[0], blk.c1.padding[0], skip))
        w2 = 2 * t0.blocks[-1].c2.out_channels                          # pooled features (mean, log-variance)
        buf("out_w", torch.stack([t.out[1].weight[:, :w2] for t in tfes]))
        if self.coh:            # N3: out(.., W_c (s c + b_bn) + b_c) = out_wc c + (W_o2 (W_c b_bn + b_c) + b_o)
            wc, bc = [], []
            for t in tfes:
                bn, lin, wo2 = t.coh_norm, t.coh_lin, t.out[1].weight[:, w2:].double()
                sc = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).double()
                bb = bn.bias.double() - bn.running_mean.double() * sc
                wc.append((wo2 @ (lin.weight.double() * sc[None])).float())
                bc.append((wo2 @ (lin.weight.double() @ bb + lin.bias.double()) + t.out[1].bias.double()).float())
            buf("out_wc", torch.stack(wc))                                                 # (M, emb, n_coh)
            buf("out_b", torch.stack(bc))
        else:
            buf("out_b", torch.stack([t.out[1].bias for t in tfes]))
        buf("ln_w", torch.stack([t.out[2].weight for t in tfes]))
        buf("ln_b", torch.stack([t.out[2].bias for t in tfes]))
        self.ln_eps = t0.out[2].eps

    def forward(self, x: torch.Tensor, fill: int | None = None) -> torch.Tensor:
        """(B, 4, 640) uV -> (B, M, emb). N3 ``ctx``: x (B, 4, 1280), the previous window first, and ``fill``
        the number of real windows (1 at window 0; None or 2: both)."""
        F = nn.functional
        fl = None if fill is None or fill >= self.n_win else torch.full((x.shape[0],), int(fill), device=x.device)
        sp, c = self.spec.transform(x, fl)                                                 # (B, C, T)
        h = (sp[:, None] * self.in_s[None, :, :, None] + self.in_b[None, :, :, None]).flatten(1, 2)
        h = F.gelu(F.conv1d(h, self.stem_w, self.stem_b, padding=1, groups=self.M))
        for j, (dil, pad, skip) in enumerate(self.block_cfg):
            y = F.gelu(F.conv1d(h, getattr(self, f"blk{j}_w1"), getattr(self, f"blk{j}_b1"), padding=pad,
                                dilation=dil, groups=self.M))
            y = F.conv1d(y, getattr(self, f"blk{j}_w2"), getattr(self, f"blk{j}_b2"), padding=pad, dilation=dil,
                         groups=self.M)
            sk = F.conv1d(h, getattr(self, f"blk{j}_ws"), groups=self.M) if skip else h
            h = F.avg_pool1d(F.gelu(y + sk), 2)
        h = h.view(h.shape[0], self.M, -1, h.shape[-1])
        pooled = torch.cat([h.mean(-1), torch.log(h.var(-1, correction=0) + 1e-4)], -1)
        e = torch.einsum("bmi,moi->bmo", pooled, self.out_w) + self.out_b
        if self.coh:
            e = e + torch.einsum("bi,moi->bmo", c, self.out_wc)
        mu = e.mean(-1, keepdim=True)
        var = e.var(-1, correction=0, keepdim=True)
        return (e - mu) / torch.sqrt(var + self.ln_eps) * self.ln_w + self.ln_b


@torch.no_grad()
def ensemble_predict(ens: T2Ensemble, z: torch.Tensor, extra: torch.Tensor, x: torch.Tensor,
                     valid: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Unfused batch twin of ``T2EnsembleStream``: z (R, N, 137) standardized T1 features, extra
    (R, N, n_extra), x (n_valid, 4, 640) the valid windows' raw signal in ``valid`` (R, N) order
    -> (R, N) decisions."""
    lp = ensemble_logp(ens, z, extra, x, valid, chunk)
    return torch.stack([ens.decide(lp[:, k], k) for k in range(z.shape[1])], 1).clamp(0.0, CAP)


@torch.no_grad()
def ensemble_logp(ens: T2Ensemble, z: torch.Tensor, extra: torch.Tensor, x: torch.Tensor,
                  valid: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Members' head-B log-probabilities (R, N, M, 17) float64, unfused (see ``ensemble_predict``)."""
    if ens.inp.phys is not None:
        zp = torch.cat([ens.inp.phys.standardized(c) for c in x.split(chunk)])
        Zp = torch.zeros(*valid.shape, zp.shape[-1], dtype=z.dtype)
        Zp[valid] = zp.to(z.dtype)
        z = torch.cat([z, Zp], -1)
    z = ens.inp.with_rel(z)
    lps = []
    for i, net in enumerate(ens.nets):
        e = cnn_embed(net.cnn, x, valid, chunk)
        E = torch.zeros(*valid.shape, e.shape[-1])
        E[valid] = e
        Ec = None
        if net.ctx is not None:     # E19 (b): the 30-s contexts of the valid windows
            Ec = torch.zeros(*valid.shape, net.d_ctx)
            Ec[valid] = ctx_embed(net.ctx, x, valid, min(chunk, 2048))
        Et = None
        if net.tfe is not None:     # N2: the time-frequency embeddings of the valid windows
            Et = torch.zeros(*valid.shape, net.d_tfe)
            Et[valid] = tfe_embed(net.tfe, x, valid, chunk)
        lps.append(torch.log_softmax(net(z[..., ens.cols(i)], extra, e=E, ectx=Ec, etfe=Et)[1].double(), -1))
    return torch.stack(lps, -2)                                            # (R, N, M, 17)


class T2EnsembleStream:
    """What ``load_model`` returns for a ``T2Ensemble``: ``reset_state`` / ``predict`` (fused path)."""

    def __init__(self, ens: T2Ensemble):
        self.ens = ens
        self.reset_state()

    def reset_state(self):
        self.k = 0
        self.h = None
        self.rel_st = {}
        self.rel2_st = {}
        self.cbuf = None                # E19 (b): the last n_win windows (1, 4, n_win * 640), this one last

    def __deepcopy__(self, memo):
        new = copy.copy(self)            # shares the frozen ensemble
        new.h = clone_state(self.h)
        new.rel_st = {k: v.clone() if torch.is_tensor(v) else v for k, v in self.rel_st.items()}
        new.rel2_st = {k: v.clone() if torch.is_tensor(v) else v for k, v in self.rel2_st.items()}
        new.cbuf = None if self.cbuf is None else self.cbuf.clone()
        return new

    @torch.inference_mode()
    def predict(self, X: torch.Tensor) -> torch.Tensor:
        ens, inp = self.ens, self.ens.inp
        x = torch.nan_to_num(X.to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0).clamp(-CLAMP_UV, CLAMP_UV)
        z = inp.window_z(x)                         # (B, 137 [+ n_phys]) float32
        out = []
        for i in range(x.shape[0]):     # B = 1 in streamed evaluation; rows are consecutive windows
            zi = torch.cat([z[i]] + [m.step(z[i], st) for m, st in ((inp.rel, self.rel_st), (inp.rel2, self.rel2_st))
                                     if m is not None])
            ei = extra_input_row(self.k, x.device)
            xc, fill = None, 0
            if ens.n_win:               # E19 (b): shift the context buffer by one window
                if self.cbuf is None:
                    self.cbuf = x.new_zeros(1, x.shape[1], ens.n_win * x.shape[2])
                self.cbuf = xc = torch.cat([self.cbuf[..., x.shape[2]:], x[i:i + 1]], -1)
                fill = min(self.k + 1, ens.n_win)
            lp, self.h = ens.step(zi, ei, x[i:i + 1], self.h, xc, fill)
            out.append(ens.decide(lp, self.k))
            self.k += 1
        return torch.stack(out).clamp(0.0, CAP).to(torch.float32)


def load_model_dir(path, device="cpu"):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    state = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
    if cfg.get("version") == "t2ens":
        ens = T2Ensemble(cfg["members"], cfg["t_max"], cfg["zclip"], cfg["pool"])
        ens.load_state_dict(state)
        return T2EnsembleStream(ens.to(device).eval().fuse())
    bundle = T2Bundle(cfg["n_seeds"], cfg["n_extra"], cfg["proj"], cfg["hidden"], cfg["t_max"], cfg["zclip"],
                      cfg.get("cnn"), cfg.get("rel"), cfg.get("phys"), cfg.get("rel2"), cfg.get("seq"), cfg.get("ctx"))
    bundle.load_state_dict(state)
    return T2Stream(bundle.to(device).eval())
