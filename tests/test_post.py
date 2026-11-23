"""E15: post-N2 training windows extend the T2 training sequences (``train_t2.Seqs(post=...)``)."""

import numpy as np
import pytest
import torch

from task_3.data import CACHE_DIR, load_cache, load_post_cache
from task_3.model_t1 import N_FEAT
from task_3.model_t2 import extra_inputs
from task_3.train_t2 import Seqs, post_windows


def test_post_cache_continues_the_stream():
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    X, _, recs = load_cache()
    Xp, wp = load_post_cache()
    assert len(wp) == 60 * len(recs) and (wp.y == 0).all()
    first = wp.groupby("rec_id").k.min()
    assert (first.to_numpy() == recs.set_index("rec_id").n_windows.loc[first.index].to_numpy()).all()
    post, X_ext = post_windows(recs, X, {"n": 12})
    assert X_ext.shape[0] == len(X) + len(wp) and np.array_equal(X_ext[post["g"][:3]], Xp[:3])
    assert post["n"] == 12 and set(np.unique(post["j"])) == set(range(60))


def test_seqs_with_post_windows():
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    _, win, recs = load_cache()
    rid = win.rec_id.to_numpy()
    rs = recs.rec_id.to_numpy()[[3, 0, 7]]
    idx = np.concatenate([np.flatnonzero(rid == r) for r in rs])
    z_all = torch.randn(len(win), N_FEAT)
    base = Seqs(idx, z_all, None, win, "cpu")
    assert torch.equal(base.V, base.M) and base.n_post == 0 and not base.P.any()
    n_post = (5, 0, 3)                     # post windows per recording (none for the second one)
    prid = np.repeat(rs, n_post)
    post = dict(rid=prid, z=torch.randn(len(prid), N_FEAT), g=100_000 + np.arange(len(prid)))
    s = Seqs(idx, z_all, None, win, "cpu", post=post)
    assert s.n_post == sum(n_post) and s.R == base.R
    off = 0
    for r, p in enumerate(s.pos):
        n, q = len(p), n_post[r]
        # the evaluation part is exactly the plain sequence
        for a in ("Z", "Y", "W", "C", "M", "G"):
            assert torch.equal(getattr(s, a)[r, :n], getattr(base, a)[r, :n]), a
        assert s.V[r, :n + q].all() and not s.V[r, n + q:].any() and s.P[r, n:n + q].all()
        assert torch.equal(s.Z[r, n:n + q], post["z"][off:off + q])
        assert torch.equal(s.G[r, n:n + q], torch.from_numpy(post["g"][off:off + q]))
        assert (s.Y[r, n:] == 0).all() and (s.W[r, n:] == 0).all() and (s.C[r, n:] == 0).all()
        assert torch.equal(s.E[r, :n + q], extra_inputs(n + q))      # elapsed time continues
        off += q
    assert np.allclose(s.flat(s.Y), win.y.to_numpy()[idx])
