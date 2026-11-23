"""Hand-crafted per-window features + causal context features.

Per-window features use only the current 5-s window. Context features use
only the current and previous windows of the same recording (exponential
moving averages updated window by window), so they can be computed inside
``predict`` with O(1) state, exactly as in streamed evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from task_3.data import CH_NAMES, SFREQ, WIN

BANDS = {"so": (0.3, 1.0), "delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 12.0),
         "sigma": (12.0, 15.0), "beta": (15.0, 30.0), "gamma": (30.0, 45.0)}
FREQS = np.fft.rfftfreq(WIN, 1.0 / SFREQ)  # 0.2 Hz resolution


def _derivations(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """4 raw channels + horizontal-EOG proxy (AF7-AF8) + ear difference (TP9-TP10)."""
    heog = X[:, 1] - X[:, 2]
    ear = X[:, 0] - X[:, 3]
    return np.concatenate([X, heog[:, None], ear[:, None]], axis=1), [*CH_NAMES, "AF7-AF8", "TP9-TP10"]


def window_features(X: np.ndarray, chunk: int = 8192) -> pd.DataFrame:
    """(N, 4, 640) microvolts -> DataFrame of per-window features."""
    out = []
    win = np.hanning(WIN).astype(np.float32)
    band_masks = {b: (FREQS >= lo) & (FREQS < hi) for b, (lo, hi) in BANDS.items()}
    tot_mask = (FREQS >= 0.3) & (FREQS < 45.0)
    for s in range(0, len(X), chunk):
        x = np.asarray(X[s:s + chunk], dtype=np.float32)
        d, names = _derivations(x)
        dc = d.mean(-1)
        d = d - dc[..., None]
        feats = {}
        p = np.abs(np.fft.rfft(d * win, axis=-1)) ** 2  # (n, 6, 321)
        tot = p[..., tot_mask].sum(-1) + 1e-6
        for ci, cn in enumerate(names):
            feats[f"{cn}_logtot"] = np.log(tot[:, ci])
            for b, m in band_masks.items():
                bp = p[:, ci, m].sum(-1) + 1e-6
                feats[f"{cn}_log_{b}"] = np.log(bp)
                feats[f"{cn}_rel_{b}"] = bp / tot[:, ci]
            feats[f"{cn}_std"] = d[:, ci].std(-1)
            feats[f"{cn}_maxabs"] = np.abs(d[:, ci]).max(-1)
            # Hjorth mobility / complexity
            d1 = np.diff(d[:, ci], axis=-1)
            d2 = np.diff(d1, axis=-1)
            v0, v1, v2 = d[:, ci].var(-1) + 1e-6, d1.var(-1) + 1e-6, d2.var(-1) + 1e-6
            feats[f"{cn}_mob"] = np.sqrt(v1 / v0)
            feats[f"{cn}_cplx"] = np.sqrt(v2 / v1) / np.sqrt(v1 / v0)
            # spectral edge 90 % (0.3-45 Hz)
            cs = np.cumsum(p[:, ci, tot_mask], -1)
            feats[f"{cn}_sef90"] = FREQS[tot_mask][np.argmax(cs >= 0.9 * cs[:, -1:], -1)]
        for ci, cn in enumerate(CH_NAMES):
            feats[f"{cn}_dc"] = dc[:, ci]
            feats[f"{cn}_line60"] = np.log(p[:, ci, np.abs(FREQS - 60) < 0.5].sum(-1) + 1e-6)
            feats[f"{cn}_line50"] = np.log(p[:, ci, np.abs(FREQS - 50) < 0.5].sum(-1) + 1e-6)
        # inter-channel correlations
        z = d[:, :4] / (d[:, :4].std(-1, keepdims=True) + 1e-6)
        for a, b in [(0, 3), (1, 2), (0, 1), (2, 3)]:
            feats[f"corr_{CH_NAMES[a]}_{CH_NAMES[b]}"] = (z[:, a] * z[:, b]).mean(-1)
        feats["alpha_theta_front"] = (feats["AF7_log_alpha"] + feats["AF8_log_alpha"]
                                      - feats["AF7_log_theta"] - feats["AF8_log_theta"]) / 2
        out.append(pd.DataFrame(feats))
    return pd.concat(out, ignore_index=True).astype(np.float32)


def context_features(F: pd.DataFrame, rec_id: np.ndarray, cols: list[str],
                     halflives_win=(6, 24, 96)) -> pd.DataFrame:
    """Causal EMAs of ``cols`` within each recording + deviations from them.

    Half-lives in windows (6 = 30 s, 24 = 2 min, 96 = 8 min). The first window
    of a recording initialises every EMA with its own value (as reset_state
    would). Rows must be in stream order.
    """
    vals = F[cols].to_numpy(np.float64)
    rec_id = np.asarray(rec_id)
    out = {}
    starts = np.r_[True, rec_id[1:] != rec_id[:-1]]
    for h in halflives_win:
        a = 1.0 - 0.5 ** (1.0 / h)
        ema = np.empty_like(vals)
        cur = vals[0].copy()
        for i in range(len(vals)):
            cur = vals[i].copy() if starts[i] else (1 - a) * cur + a * vals[i]
            ema[i] = cur
        for j, c in enumerate(cols):
            out[f"{c}_ema{h}"] = ema[:, j]
        if h == max(halflives_win):
            for j, c in enumerate(cols):
                out[f"{c}_dev{h}"] = vals[:, j] - ema[:, j]
    return pd.DataFrame(out).astype(np.float32)
