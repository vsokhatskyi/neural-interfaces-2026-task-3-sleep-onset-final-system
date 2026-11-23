"""E09: raw-window augmentation of the T2 trainer (``task_3.train_t2.augment``)."""

import numpy as np
import pytest
import torch

from task_3.data import CACHE_DIR, load_cache
from task_3.model_t1 import CH_NAMES, T1Net, feature_names
from task_3.train_t2 import SWAP, augment


def _windows(n_rec=3, per=7):
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    X, win, recs = load_cache()
    rid = win.rec_id.to_numpy()
    pos = np.concatenate([np.flatnonzero(rid == r)[:per] for r in recs.rec_id.to_numpy()[:n_rec]])
    rw = torch.arange(n_rec).repeat_interleave(per)
    return torch.from_numpy(np.array(X[pos])), rw, pos


def _swap_perm() -> np.ndarray:
    """Feature column order after the left/right swap (an exact permutation)."""
    names = feature_names()
    lr = {"TP9": "TP10", "TP10": "TP9", "AF7": "AF8", "AF8": "AF7"}
    pairs = {"corr_TP9_AF7": "corr_AF8_TP10", "corr_AF8_TP10": "corr_TP9_AF7"}

    def swapped(n):
        if n in pairs:
            return pairs[n]
        head, _, rest = n.partition("_")
        return f"{lr.get(head, head)}_{rest}" if head in lr else n   # derived channels and the rest stay

    return np.array([names.index(swapped(n)) for n in names])


def test_no_aug_is_identity():
    x, rw, _ = _windows()
    assert torch.equal(augment(x, rw, 3, {}, torch.Generator().manual_seed(0)), x)


def test_swap_permutes_the_features_exactly():
    x, rw, _ = _windows()
    xs = augment(x, rw, 3, dict(p_swap=1.0), torch.Generator().manual_seed(0))
    assert torch.equal(xs, x[:, SWAP])
    wf = T1Net().features
    f, fs = wf(x.double()), wf(xs.double())
    assert torch.allclose(fs, f[:, _swap_perm()], rtol=1e-9, atol=1e-9)
    assert CH_NAMES == ("TP9", "AF7", "AF8", "TP10")


def test_gain_and_drop_are_constant_per_recording():
    x, rw, _ = _windows()
    g = torch.Generator().manual_seed(3)
    xa = augment(x, rw, 3, dict(gain=[0.7, 1.4]), g)
    ratio = (xa / x)[..., :50]           # (n, 4, 50): one value per recording and channel
    for r in range(3):
        rr = ratio[rw == r]
        assert torch.allclose(rr, rr[0, :, :1].expand_as(rr), rtol=1e-5)
        assert ((rr > 0.7 - 1e-6) & (rr < 1.4 + 1e-6)).all()
    xd = augment(x, rw, 3, dict(p_drop=0.5), torch.Generator().manual_seed(1))
    zero = (xd == 0).all(-1)             # (n, 4) dropped channels
    for r in range(3):
        zr = zero[rw == r]
        assert (zr == zr[0]).all()
    assert zero.any() and not zero.all()
    xn = augment(x, rw, 3, dict(noise=1.0), torch.Generator().manual_seed(2), torch.Generator().manual_seed(2))
    assert 0 < (xn - x).std() < 1.0


def test_on_the_fly_features_match_the_cache():
    """The trainer recomputes standardized features from (augmented) raw windows with ``T1Net``;
    on clean windows they equal the cached path (``t1_features`` + ``Standardizer``)."""
    from task_3.train_t1 import Standardizer, t1_features
    if not (CACHE_DIR / "feat_t1v1.npy").exists():
        pytest.skip("feature cache missing")
    x, _, pos = _windows(5, 30)
    Fe = t1_features()
    stz = Standardizer(Fe[::50], T1Net())
    eng = T1Net()
    stz.load_into(eng)
    z_fly = eng.standardize(eng.features(x))
    z_cache = stz(Fe[pos])
    assert (z_fly - z_cache).abs().max() < 1e-4
