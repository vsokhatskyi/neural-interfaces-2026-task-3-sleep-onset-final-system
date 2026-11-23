"""T1 model: torch features equal task_3.features; the stream equals the batch decoder."""

import copy

import numpy as np
import pytest
import torch

from task_3.data import CACHE_DIR, load_cache
from task_3.features import window_features
from task_3.model_t1 import T1Net, T1Stream, WindowFeatures, decode_padded, feature_names


def _cache():
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    return load_cache()


def test_torch_features_match_numpy_reference():
    X, _, _ = _cache()
    idx = np.sort(np.random.default_rng(0).choice(len(X), 1000, replace=False))
    xs = np.array(X[idx])
    ref = window_features(xs)
    assert list(ref.columns) == feature_names()
    with torch.no_grad():
        f = WindowFeatures()(torch.from_numpy(xs)).numpy()
        f1 = np.concatenate([WindowFeatures()(torch.from_numpy(xs[i:i + 1])).numpy() for i in range(20)])
    assert np.abs(f - ref.to_numpy(np.float64)).max() < 1e-3
    assert np.array_equal(f1, f[:20])           # B = 1 gives the batch values exactly


def _random_net(seed=0):
    g = torch.Generator().manual_seed(seed)
    net = T1Net(n_members=2, hidden=16)
    for name in ("w1", "b1", "w2", "b2"):
        getattr(net, name).copy_(torch.randn(getattr(net, name).shape, generator=g) * 0.3)
    net.alpha.fill_(0.4)
    net.lam.fill_(0.7)
    return net.eval()


def test_stream_equals_batch_decoder_and_deepcopy_isolates_state():
    X, win, recs = _cache()
    net = _random_net()
    rid = recs.rec_id[recs.split == "test"].to_numpy()[:3]
    stream = T1Stream(net)
    for r in rid:
        xs = torch.from_numpy(np.array(X[np.flatnonzero(win.rec_id.to_numpy() == r)]))
        m = copy.deepcopy(stream)
        m.reset_state()
        s_pred = torch.cat([m.predict(xs[i:i + 1]) for i in range(len(xs))]).double()
        with torch.no_grad():
            logp = net.evidence(xs)
        b_pred = decode_padded(net, logp[None], net.alpha.reshape(1))[0, 0]
        assert torch.allclose(s_pred, b_pred, atol=1e-4), (r, (s_pred - b_pred).abs().max())
        assert m.net is net and stream.k == 0 and stream.S.abs().sum() == 0   # shared weights, no leak
    one = T1Stream(net)
    nan = one.predict(torch.full((1, 4, 640), float("nan")))
    assert torch.isfinite(nan).all() and 0 <= nan.item() <= 600
