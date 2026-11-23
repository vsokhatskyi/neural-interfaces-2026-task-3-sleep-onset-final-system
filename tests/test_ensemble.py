"""E11 ensemble: fused serving path = unfused members; stream = batch twin; package loads via the Solver."""

import copy
import json
import zipfile

import numpy as np
import pytest
import torch

from task_3.data import CACHE_DIR, load_cache
from task_3.model_t2 import (
    FusedWindowCNN,
    T2Ensemble,
    T2EnsembleStream,
    ensemble_logp,
    ensemble_predict,
    extra_inputs,
    load_model_dir,
)

CNN = dict(width=8, width2=16, emb=6, k=5, dropout=0.1)
BASE = dict(proj=8, hidden=12, n_extra=8, cnn=CNN, rel=dict(kinds=["med"]))
EMG = dict(BASE, phys=dict(groups=["emg"]),
           rel2=dict(feats=["emg_hi_TP9", "emg_hi_TP10", "TP9_log_gamma", "TP10_log_gamma"], kinds=["ema"], h_ema=12.0))


def _cache():
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    return load_cache()


def _ensemble(pool="log", seed=0):
    torch.manual_seed(seed)
    ens = T2Ensemble([BASE, BASE, EMG], pool=pool)
    ens.engine.feat_std.fill_(5.0)
    ens.inp.phys.std.fill_(3.0)
    for mod in ens.modules():           # non-trivial batch-norm statistics, so the folding is tested
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.running_mean.normal_(0, 0.1)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.normal_(0, 0.1)
    return ens.eval()


def _windows(n=50, which=0):
    X, win, recs = _cache()
    r = recs.rec_id[recs.split == "test"].to_numpy()[which]
    return torch.from_numpy(np.array(X[np.flatnonzero(win.rec_id.to_numpy() == r)][:n]))


def test_columns_and_config():
    ens = _ensemble()
    assert ens.n_full == 137 + 6 + 23 + 4
    assert ens.cols(0).tolist() == list(range(137)) + list(range(143, 166))
    assert ens.cols(2).tolist() == list(range(170))
    cfg = ens.config()
    assert cfg["version"] == "t2ens" and cfg["pool"] == "log" and len(cfg["members"]) == 3


def test_fused_cnn_equals_members():
    ens = _ensemble()
    x = _windows(16).double()
    fused = FusedWindowCNN([n.cnn for n in ens.nets])
    with torch.no_grad():
        ref = torch.stack([n.cnn(x) for n in ens.nets], 1)
        out = fused(x)
    assert out.shape == ref.shape == (16, 3, 6)
    assert torch.allclose(out, ref, atol=1e-4), (out - ref).abs().max()


@pytest.mark.parametrize("pool", ["log", "dec"])
def test_stream_equals_batch_twin_and_isolates_state(pool):
    ens = _ensemble(pool).fuse()
    xs = _windows(50, 1)
    with torch.no_grad():
        z = ens.engine.standardize(ens.engine.features(xs.double()))[None]
    valid = torch.ones(1, len(xs), dtype=torch.bool)
    lp_b = ensemble_logp(ens, z, extra_inputs(len(xs))[None], xs, valid)[0]          # (N, M, 17)
    b_pred = ensemble_predict(ens, z, extra_inputs(len(xs))[None], xs, valid)[0]
    base = T2EnsembleStream(ens)
    base.predict(xs[:3])                 # dirty state: the copy below must not inherit or share it
    m = copy.deepcopy(base)
    m.reset_state()
    inp = ens.inp
    with torch.inference_mode():         # the fused step's log-probabilities = the unfused members'
        zz = inp.window_z(xs.double())
        h, st, st2 = None, {}, {}
        for k in range(len(xs)):
            zi = torch.cat([zz[k], inp.rel.step(zz[k], st), inp.rel2.step(zz[k], st2)])
            lp, h = ens.step(zi, extra_inputs(1, start=k)[0], xs[k:k + 1].double(), h)
            assert (lp - lp_b[k]).abs().max() < 1e-4, (k, (lp - lp_b[k]).abs().max())
    s_pred = torch.cat([m.predict(xs[i:i + 1]) for i in range(len(xs))]).double()
    assert (s_pred - b_pred).abs().max() < 1e-3 or ((s_pred - b_pred).abs() > 1e-3).sum() <= 1
    assert base.k == 3 and base.rel_st["n"] == 3 and m.ens is ens
    out = T2EnsembleStream(ens).predict(torch.full((1, 4, 640), float("nan")))
    assert torch.isfinite(out).all() and 0 <= out.item() <= 600


def test_package_loads_through_solver(tmp_path):
    from task_3.package import package
    from task_3.stream import OFFICIAL_REPO, load_submission
    if not (OFFICIAL_REPO / "benchmark_utils").exists():
        pytest.skip("run scripts/official_replay.sh once to fetch the competition repo")
    ens = _ensemble(seed=1)
    d = tmp_path / "model"
    d.mkdir()
    torch.save(ens.state_dict(), d / "weights.pt")
    (d / "config.json").write_text(json.dumps(ens.config()))
    ref = load_model_dir(d)
    zpath = package(d, "T2ENS", root=tmp_path / "subs")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(tmp_path / "unz")
    src = (tmp_path / "unz" / "submission.py").read_text()
    assert "from task_3" not in src and "class T2EnsembleStream" in src
    model = load_submission(tmp_path / "unz")
    xs = _windows(6)
    a = torch.cat([model.predict(xs[i:i + 1]) for i in range(6)])
    b = torch.cat([ref.predict(xs[i:i + 1]) for i in range(6)])
    assert torch.equal(a, b)


def test_shared_norm_takes_the_first_prior_only_when_asked():
    """U11: members trained on different cut ranges store different decision priors. The bundler refuses them
    unless told (``--mixed-prior``), then serves the first run's; a different standardization is always refused."""
    from task_3.ensemble_t2 import shared_norm

    g = torch.Generator().manual_seed(0)
    a = dict(feat_mean=torch.randn(5, generator=g), feat_std=torch.rand(5, generator=g) + 0.5,
             log_prior=torch.randn(7, generator=g, dtype=torch.float64))
    same = {k: v.clone() for k, v in a.items()}
    other_prior = {**same, "log_prior": a["log_prior"] + 1e-15}       # the last bit counts (cf. af2a953)
    other_feat = {**same, "feat_mean": a["feat_mean"] + 1e-3}
    assert shared_norm([a, same]) is a
    with pytest.raises(AssertionError):
        shared_norm([a, other_prior])
    assert shared_norm([a, other_prior], mixed_prior=True) is a
    with pytest.raises(AssertionError):
        shared_norm([a, other_feat], mixed_prior=True)
    with pytest.raises(AssertionError):                                # another grid is not a prior of this engine
        shared_norm([a, {**same, "log_prior": torch.zeros(8, dtype=torch.float64)}], mixed_prior=True)


def test_member_cfg_reads_the_split_config_of_a_run_without_cv(tmp_path):
    """scripts/train.sh retrains ``--fold all`` only: such a run has config_all.yaml and no config.yaml."""
    from pathlib import Path

    import yaml

    from task_3.ensemble_t2 import member_cfg
    cfg = yaml.safe_load(Path("configs/U6_t2_post_aux_cwt_np_trim_0_5.yaml").read_text())
    (tmp_path / "config_all.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(FileNotFoundError):
        member_cfg(tmp_path, "public")
    only_all = member_cfg(tmp_path, "all")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    assert member_cfg(tmp_path, "all") == only_all == member_cfg(tmp_path)
