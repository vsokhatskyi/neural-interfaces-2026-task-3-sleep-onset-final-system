"""T2 ensemble: the stream equals the batch twin; the two-module package loads through the Solver."""

import copy
import json
import zipfile

import numpy as np
import pytest
import torch

from task_3.data import CACHE_DIR, load_cache
from task_3.model_t1 import N_FEAT
from task_3.model_t2 import T2Bundle, T2Stream, bundle_predict, extra_inputs


def _cache():
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    return load_cache()


def _bundle(seed=0):
    torch.manual_seed(seed)
    bd = T2Bundle(n_seeds=2, proj=8, hidden=12)       # random weights, small
    bd.engine.feat_std.fill_(5.0)
    return bd.eval()


def test_stream_equals_batch_twin_and_isolates_state():
    X, win, recs = _cache()
    bd = _bundle()
    stream = T2Stream(bd)
    for r in recs.rec_id[recs.split == "test"].to_numpy()[:2]:
        xs = torch.from_numpy(np.array(X[np.flatnonzero(win.rec_id.to_numpy() == r)][:80]))
        m = copy.deepcopy(stream)
        m.reset_state()
        s_pred = torch.cat([m.predict(xs[i:i + 1]) for i in range(len(xs))]).double()
        with torch.no_grad():
            z = bd.engine.standardize(bd.engine.features(xs.double()))[None]
        b_pred = bundle_predict(bd, z, extra_inputs(len(xs))[None])[0]
        assert (s_pred - b_pred).abs().max() < 1e-3, (r, (s_pred - b_pred).abs().max())
        assert m.bundle is bd and stream.k == 0 and all(h is None for h in stream.h)
    one = T2Stream(bd)
    out = one.predict(torch.full((1, 4, 640), float("nan")))
    assert torch.isfinite(out).all() and 0 <= out.item() <= 600


def test_two_module_package_loads_through_solver(tmp_path):
    X, _, _ = _cache()
    from task_3.package import package
    from task_3.stream import OFFICIAL_REPO, load_submission
    if not (OFFICIAL_REPO / "benchmark_utils").exists():
        pytest.skip("run scripts/official_replay.sh once to fetch the competition repo")
    bd = _bundle(1)
    d = tmp_path / "model"
    d.mkdir()
    torch.save(bd.state_dict(), d / "weights.pt")
    (d / "config.json").write_text(json.dumps(bd.config()))
    zpath = package(d, "T2TEST", root=tmp_path / "subs")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(tmp_path / "unz")
    src = (tmp_path / "unz" / "submission.py").read_text()
    assert "from task_3" not in src and "class T2Stream" in src and "class T1Net" in src
    model = load_submission(tmp_path / "unz")
    ref = T2Stream(bd)
    xs = torch.from_numpy(np.array(X[:5]))
    a = torch.cat([model.predict(xs[i:i + 1]) for i in range(5)])
    b = torch.cat([ref.predict(xs[i:i + 1]) for i in range(5)])
    assert torch.equal(a, b) and N_FEAT == 137


def test_cnn_bundle_stream_equals_batch_twin():
    """E04: a bundle with the raw-window CNN encoder (and a CNN-only variant) streams = batch."""
    X, win, recs = _cache()
    cnn = dict(width=8, width2=16, emb=6, k=5, dropout=0.1)
    for proj in (8, 0):
        torch.manual_seed(2)
        bd = T2Bundle(n_seeds=2, proj=proj, hidden=12, cnn=cnn)
        bd.engine.feat_std.fill_(5.0)
        for mod in bd.modules():        # non-trivial batch-norm statistics
            if isinstance(mod, torch.nn.BatchNorm1d):
                mod.running_mean.normal_(0, 0.1)
                mod.running_var.uniform_(0.5, 2.0)
        bd.eval()
        assert bd.config()["version"] == "t2v2" and bd.config()["n_extra"] == 8
        r = recs.rec_id[recs.split == "test"].to_numpy()[0]
        xs = torch.from_numpy(np.array(X[np.flatnonzero(win.rec_id.to_numpy() == r)][:40]))
        m = T2Stream(bd)
        s_pred = torch.cat([m.predict(xs[i:i + 1]) for i in range(len(xs))]).double()
        with torch.no_grad():
            z = bd.engine.standardize(bd.engine.features(xs.double()))[None]
        b_pred = bundle_predict(bd, z, extra_inputs(len(xs))[None], xs[None])[0]
        assert (s_pred - b_pred).abs().max() < 1e-3, (proj, (s_pred - b_pred).abs().max())


def test_rel_features_stream_equals_batch():
    """E05: ``RelFeatures.step`` reproduces ``batch`` window by window, past the frozen-median point,
    on padded sequences of unequal length."""
    from task_3.model_t2 import REL_KINDS, RelFeatures
    torch.manual_seed(0)
    rel = RelFeatures(n_med=5, h_ema=4.0, h_smooth=2.0)
    assert rel.kinds == REL_KINDS and rel.n_out == 4 * 23
    z = torch.randn(3, 12, N_FEAT)
    lens = (12, 7, 3)
    zp = z.clone()
    for r, n in enumerate(lens):
        zp[r, n:] = 0.0                  # padding after the valid windows must not reach them
    b = rel.batch(zp)
    for r, n in enumerate(lens):
        st = {}
        s = torch.stack([rel.step(z[r, k], st) for k in range(n)])
        assert torch.allclose(s, b[r, :n], atol=1e-6), (r, (s - b[r, :n]).abs().max())
    assert torch.equal(b[:, 0], torch.zeros_like(b[:, 0]))
    assert RelFeatures(feats="all", kinds=["med"]).n_out == N_FEAT


def test_rel_bundle_stream_equals_batch_twin():
    """E05: a bundle with relative inputs (and the CNN) streams = batch; deepcopy isolates the state."""
    X, win, recs = _cache()
    torch.manual_seed(3)
    bd = T2Bundle(n_seeds=2, proj=8, hidden=12, cnn=dict(width=8, width2=16, emb=6, k=5, dropout=0.1),
                  rel=dict(kinds=["med", "ema", "max", "min"]))
    bd.engine.feat_std.fill_(5.0)
    bd.eval()
    assert bd.config()["rel"] == dict(kinds=["med", "ema", "max", "min"]) and bd.config()["n_extra"] == 8
    r = recs.rec_id[recs.split == "test"].to_numpy()[1]
    xs = torch.from_numpy(np.array(X[np.flatnonzero(win.rec_id.to_numpy() == r)][:60]))
    base = T2Stream(bd)
    base.predict(xs[:3])                 # dirty state: the copy below must not inherit or share it
    m = copy.deepcopy(base)
    m.reset_state()
    s_pred = torch.cat([m.predict(xs[i:i + 1]) for i in range(len(xs))]).double()
    assert base.rel_st["n"] == 3
    with torch.no_grad():
        z = bd.engine.standardize(bd.engine.features(xs.double()))[None]
    b_pred = bundle_predict(bd, z, extra_inputs(len(xs))[None], xs[None])[0]
    assert (s_pred - b_pred).abs().max() < 1e-3, (s_pred - b_pred).abs().max()
