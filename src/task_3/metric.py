"""Sealed-phase metric: W-bMAE per recording, seen/unseen macro-average.

Matches benchmark_utils/metrics.py of the competition repo (binned_mae with
bin_weights) + the sealed aggregation described in the Track 3 FAQ:

* per recording: MAE inside true-target bins [0,40) [40,90) [90,300) [300,600],
  combined over the NON-EMPTY bins as sum(w * mae) / sum(w), w = 10, 5, 3, 1;
* mean over recordings inside the seen group and inside the unseen group;
* final = (seen_mean + unseen_mean) / 2.

Because the score is linear in |error|, it equals a weighted L1 with one
weight per window (``window_weights``): training with these weights (and
grouping by recording) optimises the leaderboard metric directly.
"""

from __future__ import annotations

import numpy as np

from task_3.data import BIN_EDGES, BIN_WEIGHTS


def bin_index(y: np.ndarray) -> np.ndarray:
    return np.digitize(np.asarray(y, dtype=np.float64), BIN_EDGES[1:-1], right=False)


def binned_mae(y_true, y_pred, weights=BIN_WEIGHTS) -> float:
    """Official binned MAE of one set of windows (W-bMAE with BIN_WEIGHTS)."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    err = np.abs(np.asarray(y_pred, dtype=np.float64).ravel() - y_true)
    idx = bin_index(y_true)
    w = np.asarray(weights, dtype=np.float64)
    num = den = 0.0
    for b in range(len(w)):
        m = idx == b
        if m.any():
            num += w[b] * err[m].mean()
            den += w[b]
    return num / den if den else float("nan")


def per_recording(y_true, y_pred, rec_id) -> tuple[np.ndarray, np.ndarray]:
    """(unique rec ids, W-bMAE of each recording)."""
    rec_id = np.asarray(rec_id)
    ids = np.unique(rec_id)
    return ids, np.array([binned_mae(y_true[rec_id == r], y_pred[rec_id == r]) for r in ids])


def window_weights(y_true, rec_id) -> np.ndarray:
    """Weight of each window so that mean_rec(W-bMAE) == sum(w * |err|) / n_rec.

    Normalised to sum to 1 inside every recording.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    rec_id = np.asarray(rec_id)
    idx = bin_index(y_true)
    bw = np.asarray(BIN_WEIGHTS)
    out = np.zeros(len(y_true))
    for r in np.unique(rec_id):
        m = rec_id == r
        b = idx[m]
        counts = np.bincount(b, minlength=4)
        present = counts > 0
        out[m] = bw[b] / counts[b] / bw[present].sum()
    return out


def score(y_true, y_pred, rec_id, seen=None) -> dict:
    """Leaderboard-style scores. ``seen``: bool per window (None = one group)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rec_id = np.asarray(rec_id)
    ids, rec_scores = per_recording(y_true, y_pred, rec_id)
    out = dict(wbmae_rec_mean=float(rec_scores.mean()), n_rec=len(ids))
    if seen is not None:
        seen = np.asarray(seen, dtype=bool)
        rec_seen = np.array([seen[rec_id == r][0] for r in ids])
        s, u = rec_scores[rec_seen], rec_scores[~rec_seen]
        out.update(seen=float(s.mean()) if len(s) else float("nan"),
                   unseen=float(u.mean()) if len(u) else float("nan"),
                   n_seen=len(s), n_unseen=len(u))
        out["macro"] = float(np.nanmean([out["seen"], out["unseen"]]))
    err = np.abs(y_pred - y_true)
    idx = bin_index(y_true)
    for b in range(4):  # pooled per-bin MAE (diagnostic)
        out[f"mae_bin{b}"] = float(err[idx == b].mean()) if (idx == b).any() else float("nan")
    out["mae"] = float(err.mean())
    return out
