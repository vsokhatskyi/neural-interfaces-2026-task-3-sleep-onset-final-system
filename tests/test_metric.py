"""Our metric must equal the organisers' (benchmark_utils/metrics.py) exactly."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from task_3.data import CACHE_DIR, load_cache
from task_3.metric import binned_mae, score, window_weights

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "cache" / "official" / "repo" / "benchmark_utils" / "metrics.py"


def _official():
    if not OFFICIAL.exists():
        pytest.skip("run scripts/official_replay.sh once to fetch the competition repo")
    spec = importlib.util.spec_from_file_location("official_metrics", OFFICIAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cache():
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    return load_cache()


def test_binned_mae_matches_official():
    off = _official()
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(1, 300))
        y = np.clip(rng.uniform(-10, 700, n), 0, 600)
        p = rng.uniform(0, 600, n)
        ref = off.binned_mae(y, p, bin_edges=(0.0, 40.0, 90.0, 300.0, 600.0),
                             bin_weights=(10.0, 5.0, 3.0, 1.0))
        assert abs(binned_mae(y, p) - ref) < 1e-9


def test_window_weights_reproduce_recording_mean():
    _, win, _ = _cache()
    rng = np.random.default_rng(1)
    pred = rng.uniform(0, 600, len(win))
    w = window_weights(win.y.values, win.rec_id.values)
    via_weights = (w * np.abs(pred - win.y.values)).sum() / win.rec_id.nunique()
    assert abs(via_weights - score(win.y.values, pred, win.rec_id.values)["wbmae_rec_mean"]) < 1e-6


def test_constant_35_on_public_test_is_organisers_60_7():
    _, win, recs = _cache()
    test = win.rec_id.isin(recs.rec_id[recs.split == "test"]).to_numpy()
    s = score(win.y.values[test], np.full(test.sum(), 35.0), win.rec_id.values[test])
    assert round(s["wbmae_rec_mean"], 2) == 60.74
