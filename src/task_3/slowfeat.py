"""E19 (a) slow-band inputs: eye movements and drift below 0.5 Hz over the last 30-60 s (numpy, causal).

The T2 members see 5-s windows, each demeaned, so nothing below 0.2 Hz and nothing that crosses a window
boundary reaches them. Per window k of a recording, from windows k-11..k only (fewer at the start):

* the raw signal decimated to 8 Hz (means of 16 samples) and joined across windows;
* derivations HEOG = AF7 - AF8 (slow rolling eye movements of drowsiness are 0.1-0.5 Hz),
  VEOG' = AF7 + AF8 - TP9 - TP10 (vertical eye movements, blinks), EAR = TP9 - TP10;
* over the last 60 s and the last 30 s: linear detrend, Hann window, log mean power per Hz in 0.05-0.2 and
  0.2-0.5 Hz (12 inputs), and the correlation of AF7 and AF8 band-passed to 0.2-0.5 Hz (2 inputs; 0 for
  less than 10 s);
* the 12 log powers minus their median over windows 0..min(k, 35), frozen afterwards (as E05's ``med``).

26 inputs in all (``SLOW_NAMES``). ``slow_features`` is the reference used by ``analysis/e19_slow_screen.py``
(the CPU pre-screen) and, cached (``cached_slow_features``), by the E19 quick GPU screen (``model.slow`` in
``task_3.train_t2``: the clean features as extra T2 inputs, not recomputed under augmentation). There is no
streaming twin yet: a serving path needs a ring buffer of the last 60 s.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np

from task_3.data import CACHE_DIR, load_cache

FS, DEC = 128, 16                  # 128 Hz -> 8 Hz
FD = FS // DEC
SPW = 640 // DEC                   # 8-Hz samples per 5-s window
N_CTX = 12                         # windows: 60 s
N_MED = 36                         # baseline windows (3 min)
BANDS = ((0.05, 0.2), (0.2, 0.5))
SLOW_NAMES = ([f"{d}_{lo}-{hi}Hz_{L}s" for L in (60, 30) for d in ("HEOG", "VEOG", "EAR") for lo, hi in BANDS]
              + ["AF7AF8_corr_60s", "AF7AF8_corr_30s"])
SLOW_NAMES = SLOW_NAMES + [f"{n}_rel" for n in SLOW_NAMES[:12]]


def band_power(seg: np.ndarray, n_pad: int) -> np.ndarray:
    """seg (n, L) detrended 8-Hz signals -> (n, len(BANDS)) log power per Hz (Hann, zero-padded to n_pad)."""
    w = np.hanning(seg.shape[-1])
    spec = np.abs(np.fft.rfft(seg * w, n=n_pad, axis=-1)) ** 2 / (FD * (w ** 2).sum())
    f = np.fft.rfftfreq(n_pad, 1.0 / FD)
    return np.stack([np.log(spec[..., (f >= lo) & (f < hi)].mean(-1) + 1e-6) for lo, hi in BANDS], -1)


def detrend(x: np.ndarray) -> np.ndarray:
    t = np.arange(x.shape[-1], dtype=np.float64)
    t -= t.mean()
    xm = x - x.mean(-1, keepdims=True)
    slope = (xm * t).sum(-1, keepdims=True) / max((t ** 2).sum(), 1e-9)
    return xm - slope * t


def bandpass(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """FFT-mask band-pass of 8-Hz signals (n, L)."""
    f = np.fft.rfftfreq(x.shape[-1], 1.0 / FD)
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * ((f >= lo) & (f < hi)), n=x.shape[-1], axis=-1)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / math.sqrt((a ** 2).sum() * (b ** 2).sum() + 1e-12))


def baseline(x: np.ndarray) -> np.ndarray:
    """(n, c) values of one recording -> (n, c) causal baseline: median of rows 0..min(k, N_MED - 1)."""
    out = np.empty_like(x)
    m = min(N_MED, len(x))
    for k in range(m):
        out[k] = np.median(x[:k + 1], 0)
    out[m:] = out[m - 1]
    return out


def recording_slow(x: np.ndarray) -> np.ndarray:
    """One recording's raw windows (n, 4, 640) uV in stream order -> (n, 26) slow inputs."""
    n = len(x)
    d = np.asarray(x, dtype=np.float64).reshape(n, 4, SPW, DEC).mean(-1)          # (n, 4, 40) at 8 Hz
    sig = np.concatenate(list(d), -1)                                              # (4, 40 n) continuous
    der = np.stack([sig[1] - sig[2], sig[1] + sig[2] - sig[0] - sig[3], sig[0] - sig[3]])
    out = np.empty((n, 14))
    for j in range(n):
        e = (j + 1) * SPW
        row = []
        for n_win in (N_CTX, N_CTX // 2):                                          # 60 s, 30 s
            s = max(0, e - n_win * SPW)
            row.append(band_power(detrend(der[:, s:e]), n_win * SPW).ravel())
        for n_win in (N_CTX, N_CTX // 2):
            s = max(0, e - n_win * SPW)
            if e - s >= 80:                                                        # >= 10 s
                af7, af8 = (bandpass(detrend(sig[c, s:e][None]), 0.2, 0.5)[0] for c in (1, 2))
                row.append([corr(af7, af8)])
            else:
                row.append([0.0])
        out[j] = np.concatenate(row)
    return np.concatenate([out, out[:, :12] - baseline(out[:, :12])], 1)


def slow_features(X, win) -> np.ndarray:
    """(N, 26) slow inputs of every cached window (rows in stream order per recording)."""
    rid, k = win.rec_id.to_numpy(), win.k.to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(rid) != 0) + 1, len(rid)]
    out = np.empty((len(rid), len(SLOW_NAMES)))
    for a, b in itertools.pairwise(starts):
        assert k[a] == 0 and (np.diff(k[a:b]) == 1).all(), "rows must be in stream order"
        out[a:b] = recording_slow(X[a:b])
    return out


def cached_slow_features(cache_dir: Path = CACHE_DIR) -> np.ndarray:
    """``slow_features`` of the cached windows, computed once (≈ 40 s) and cached."""
    path = Path(cache_dir) / "feat_slow_v1.npy"
    if path.exists():
        return np.load(path)
    X, win, _ = load_cache(cache_dir)
    out = slow_features(X, win)
    assert np.isfinite(out).all()
    np.save(path, out)
    return out
