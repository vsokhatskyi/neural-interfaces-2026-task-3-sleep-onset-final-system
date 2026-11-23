"""E07: physiology window features (``model_t2.PhysioFeatures``) and T2 bundles that use them."""

import copy

import numpy as np
import pytest
import torch

from task_3.data import CACHE_DIR, load_cache
from task_3.model_t2 import (
    PHYS_GROUPS,
    PhysioFeatures,
    T2Bundle,
    T2Stream,
    bundle_predict,
    extra_inputs,
    physio_names,
)

EMG_TREND = dict(feats=["emg_hi_TP9", "emg_hi_TP10", "TP9_log_gamma", "TP10_log_gamma"], kinds=["ema"], h_ema=12.0)


def _windows(n=64):
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    X, win, recs = load_cache()
    pos = np.linspace(0, len(X) - 1, n).astype(int)
    return torch.from_numpy(np.array(X[pos])), X, win, recs


def test_physio_features_are_finite_on_probes():
    x, *_ = _windows()
    pf = PhysioFeatures()
    assert pf.n_out == len(physio_names()) == 25 and pf.groups == PHYS_GROUPS
    probes = [x, torch.zeros(3, 4, 640), x[:3] + 2000.0, x[:3] - 2000.0, x[:3] * 1e3]
    dead = x[:3].clone()
    dead[:, 1] = 0.0                       # zeroed AF7: HEOG and VEOG still defined
    probes.append(dead)
    for p in probes:
        f = pf(p)
        assert f.shape == (len(p), 25) and torch.isfinite(f).all()
    # a DC offset changes nothing (per-window demean) beyond the float32 rounding of the shifted input
    assert torch.allclose(pf(x[:3] + 2000.0), pf(x[:3]), rtol=0, atol=1e-3)


def test_group_subsets_are_the_columns_of_all_groups():
    x, *_ = _windows(16)
    full = PhysioFeatures()(x)
    names = physio_names()
    for g in PHYS_GROUPS:
        cols = [names.index(n) for n in physio_names([g])]
        assert torch.allclose(PhysioFeatures([g])(x), full[:, cols], rtol=0, atol=1e-12), g
    assert PhysioFeatures("eog").groups == ("eog",)


def test_batch_equals_single_window():
    """The trainer caches features in chunks; the stream computes them one window at a time."""
    x, *_ = _windows(12)
    pf = PhysioFeatures()
    batch = pf(x)
    single = torch.cat([pf(x[i:i + 1]) for i in range(len(x))])
    assert torch.allclose(batch, single, rtol=0, atol=1e-9)


def test_physio_bundle_stream_equals_batch_twin():
    """A bundle with the CNN, E05 relative inputs, physiology features and the EMG trend streams = batch;
    deepcopy isolates both relative states."""
    _, X, win, recs = _windows()
    torch.manual_seed(5)
    bd = T2Bundle(n_seeds=2, proj=8, hidden=12, cnn=dict(width=8, width2=16, emb=6, k=5, dropout=0.1),
                  rel=dict(kinds=["med"]), phys=dict(groups=list(PHYS_GROUPS)), rel2=EMG_TREND)
    bd.engine.feat_std.fill_(5.0)
    bd.phys.mean.normal_(0, 1)
    bd.phys.std.uniform_(0.5, 2.0)
    bd.eval()
    cfg = bd.config()
    assert cfg["phys"] == dict(groups=list(PHYS_GROUPS)) and cfg["rel2"] == EMG_TREND
    assert bd.net_a[0].proj.in_features == 137 + 25 + 23 + 4
    r = recs.rec_id[recs.split == "test"].to_numpy()[2]
    xs = torch.from_numpy(np.array(X[np.flatnonzero(win.rec_id.to_numpy() == r)][:50]))
    base = T2Stream(bd)
    base.predict(xs[:4])                 # dirty state: the copy must neither inherit nor share it
    m = copy.deepcopy(base)
    m.reset_state()
    s_pred = torch.cat([m.predict(xs[i:i + 1]) for i in range(len(xs))]).double()
    assert base.rel2_st["n"] == 4 and m.rel2_st["n"] == len(xs)
    with torch.no_grad():
        z = bd.engine.standardize(bd.engine.features(xs.double()))[None]
    b_pred = bundle_predict(bd, z, extra_inputs(len(xs))[None], xs[None])[0]
    assert (s_pred - b_pred).abs().max() < 1e-3, (s_pred - b_pred).abs().max()
    # the input pipeline alone (n_seeds = 0) is what the trainer uses
    inp = T2Bundle(0, rel=dict(kinds=["med"]), phys=dict(groups=["emg"]), rel2=EMG_TREND)
    assert len(inp.net_a) == 0 and inp.window_z(xs[:3]).shape == (3, 137 + 6)
