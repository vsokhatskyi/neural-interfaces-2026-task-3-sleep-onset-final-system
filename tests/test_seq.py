"""E10 sequence models (causal transformer, GRU + causal attention): incremental = full forward,
stream = batch twin, deepcopy isolates the KV caches, a zero-initialised gru_attn starts as the GRU."""

import copy

import numpy as np
import pytest
import torch

from task_3.data import CACHE_DIR, load_cache
from task_3.model_t1 import N_FEAT
from task_3.model_t2 import T2Bundle, T2Net, T2Stream, alibi_bias, bundle_predict, extra_inputs

CNN = dict(width=8, width2=16, emb=6, k=5, dropout=0.1)
TF = dict(kind="tf", d=16, layers=2, heads=4, ff=24, slopes=[0.5, 0.125, 0.03125, 0.0], drop=0.1)
GA = dict(kind="gru_attn", layers=1, heads=4, ff=24, slopes=[0.5, 0.125, 0.03125, 0.0], drop=0.1)
TCN = dict(kind="tcn", d=16, layers=3, k=3, drop=0.1)          # receptive field 15 windows


def _cache():
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    return load_cache()


def test_alibi_bias_is_causal_with_recency():
    b = alibi_bias(torch.tensor([0.5, 0.0]), 3, 5)          # queries at positions 2, 3, 4
    assert b.shape == (2, 3, 5)
    assert torch.isinf(b[:, 0, 3:]).all() and torch.isinf(b[:, 1, 4:]).all() and not torch.isinf(b[:, 2]).any()
    assert b[0, 2].tolist() == [-2.0, -1.5, -1.0, -0.5, 0.0] and (b[1, 2] == 0).all()


@pytest.mark.parametrize("seq", [TF, GA, TCN])
def test_incremental_forward_equals_full_forward(seq):
    torch.manual_seed(0)
    net = T2Net(8, proj=8, hidden=12, seq=seq).eval()
    for p in net.parameters():           # zero-initialised projections would hide the attention path
        if p.dim() == 2 and float(p.detach().abs().sum()) == 0.0:
            p.data.normal_(0, 0.3)
    z, ex = torch.randn(2, 30, N_FEAT), torch.randn(2, 30, 8)
    with torch.no_grad():
        a, lg, _ = net(z, ex)
        h, outs = None, []
        for k in range(30):              # one window at a time, as in streaming
            _, lk, h = net(z[:, k:k + 1], ex[:, k:k + 1], h)
            outs.append(lk)
        a2, lg2, h2 = net(z[:, :17], ex[:, :17])         # then a chunk continued from a cache
        a3, lg3, _ = net(z[:, 17:], ex[:, 17:], h2)
    assert torch.allclose(torch.cat(outs, 1), lg, atol=1e-5), (torch.cat(outs, 1) - lg).abs().max()
    assert torch.allclose(torch.cat([lg2, lg3], 1), lg, atol=1e-5)
    assert torch.allclose(torch.cat([a2, a3], 1), a, atol=1e-4)
    # causal: the future never changes the past
    z2 = z.clone()
    z2[:, 20:] += 5.0
    with torch.no_grad():
        assert torch.allclose(net(z2, ex)[1][:, :20], lg[:, :20], atol=1e-6)


def test_gru_attn_starts_as_the_gru():
    torch.manual_seed(5)
    gru = T2Net(8, proj=8, hidden=12, cnn=CNN).eval()
    torch.manual_seed(5)
    ga = T2Net(8, proj=8, hidden=12, cnn=CNN, seq=GA).eval()
    for name, p in gru.state_dict().items():           # same initialisation of the shared modules
        assert torch.equal(p, ga.state_dict()[name]), name
    z, ex, e = torch.randn(2, 25, N_FEAT), torch.randn(2, 25, 8), torch.randn(2, 25, 6)
    with torch.no_grad():
        assert torch.allclose(gru(z, ex, e=e)[1], ga(z, ex, e=e)[1], atol=1e-6)


def test_gru_config_unchanged():
    """Without ``seq`` a T2Net builds the same modules (and parameter count) as before E10."""
    torch.manual_seed(1)
    net = T2Net(8, proj=48, hidden=96, cnn=dict(width=32, width2=64, emb=32, k=7, dropout=0.1), n_rel=23)
    assert net.kind == "gru" and net.blocks is None and net.d_in == 48 + 8 + 32
    names = [n for n, _ in net.named_parameters()]
    assert names[:2] == ["proj.weight", "proj.bias"] and names[2].startswith("gru.")
    assert not any(n.startswith(("blocks", "tf_in", "ln_f")) for n in names)


@pytest.mark.parametrize("seq", [TF, GA, TCN])
def test_bundle_stream_equals_batch_twin_and_isolates_state(seq):
    X, win, recs = _cache()
    torch.manual_seed(3)
    bd = T2Bundle(n_seeds=2, proj=8, hidden=12, cnn=CNN, rel=dict(kinds=["med"]), seq=seq)
    bd.engine.feat_std.fill_(5.0)
    for p in bd.parameters():            # wake the zero-initialised attention outputs
        if p.dim() == 2 and float(p.detach().abs().sum()) == 0.0:
            p.data.normal_(0, 0.3)
    bd.eval()
    assert bd.config()["seq"] == seq and bd.config()["n_extra"] == 8 and bd.config()["hidden"] == 12
    r = recs.rec_id[recs.split == "test"].to_numpy()[1]
    xs = torch.from_numpy(np.array(X[np.flatnonzero(win.rec_id.to_numpy() == r)][:60]))
    base = T2Stream(bd)
    base.predict(xs[:3])                 # dirty state: the copy below must not inherit or share it
    m = copy.deepcopy(base)
    m.reset_state()
    s_pred = torch.cat([m.predict(xs[i:i + 1]) for i in range(len(xs))]).double()
    if seq["kind"] == "tcn":
        assert base.k == 3 and base.h[0][1].shape[1] == 3          # base's input buffer still holds 3 windows
    else:
        assert base.k == 3 and base.h[0][1][0][0].shape[2] == 3  # base's caches still hold 3 windows
    with torch.no_grad():
        z = bd.engine.standardize(bd.engine.features(xs.double()))[None]
    b_pred = bundle_predict(bd, z, extra_inputs(len(xs))[None], xs[None])[0]
    assert (s_pred - b_pred).abs().max() < 1e-3 or ((s_pred - b_pred).abs() > 1e-3).sum() <= 1, \
        (s_pred - b_pred).abs().max()
    out = T2Stream(bd).predict(torch.full((1, 4, 640), float("nan")))
    assert torch.isfinite(out).all() and 0 <= out.item() <= 600


def test_mixed_ensemble_fused_step_equals_unfused_members():
    """E10 members in a ``T2Ensemble``: the fused step (one CNN pass, one batched step per sequence-model
    group, KV caches in the state) equals the unfused members; the stream equals the batch twin."""
    from task_3.model_t2 import T2Ensemble, T2EnsembleStream, ensemble_logp, ensemble_predict
    X, win, recs = _cache()
    base = dict(proj=8, hidden=12, n_extra=8, cnn=CNN, rel=dict(kinds=["med"]))
    emg = dict(base, phys=dict(groups=["emg"]),
               rel2=dict(feats=["emg_hi_TP9", "emg_hi_TP10", "TP9_log_gamma", "TP10_log_gamma"], kinds=["ema"],
                         h_ema=12.0))
    members = [dict(base, seq=TF), base, dict(base, seq=GA), emg, dict(base, seq=TCN), dict(base, seq=TF),
               dict(base, seq=TCN)]                                                  # interleaved groups
    torch.manual_seed(7)
    ens = T2Ensemble(members, pool="log")
    ens.engine.feat_std.fill_(5.0)
    ens.inp.phys.std.fill_(3.0)
    for p in ens.parameters():           # wake the zero-initialised attention outputs
        if p.dim() == 2 and float(p.detach().abs().sum()) == 0.0:
            p.data.normal_(0, 0.3)
    for mod in ens.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.running_mean.normal_(0, 0.1)
            mod.running_var.uniform_(0.5, 2.0)
    ens.eval().fuse()
    assert len(ens.fused["groups"]) == 4 and ens.fused["inv"] is not None
    r = recs.rec_id[recs.split == "test"].to_numpy()[0]
    xs = torch.from_numpy(np.array(X[np.flatnonzero(win.rec_id.to_numpy() == r)][:45]))   # > tcn rf (15)
    with torch.no_grad():
        z = ens.engine.standardize(ens.engine.features(xs.double()))[None]
    valid = torch.ones(1, len(xs), dtype=torch.bool)
    lp_b = ensemble_logp(ens, z, extra_inputs(len(xs))[None], xs, valid)[0]          # (N, M, 17)
    b_pred = ensemble_predict(ens, z, extra_inputs(len(xs))[None], xs, valid)[0]
    inp = ens.inp
    with torch.inference_mode():
        zz = inp.window_z(xs.double())
        h, st, st2 = None, {}, {}
        for k in range(len(xs)):
            zi = torch.cat([zz[k], inp.rel.step(zz[k], st), inp.rel2.step(zz[k], st2)])
            lp, h = ens.step(zi, extra_inputs(1, start=k)[0], xs[k:k + 1].double(), h)
            assert (lp - lp_b[k]).abs().max() < 1e-4, (k, (lp - lp_b[k]).abs().max())
    stream = T2EnsembleStream(ens)
    stream.predict(xs[:4])               # dirty state: the copy must not inherit or share it
    m = copy.deepcopy(stream)
    m.reset_state()
    s_pred = torch.cat([m.predict(xs[i:i + 1]) for i in range(len(xs))]).double()
    assert (s_pred - b_pred).abs().max() < 1e-3 or ((s_pred - b_pred).abs() > 1e-3).sum() <= 1
    assert stream.k == 4 and stream.h[0][1][0][0].shape[2] == 4     # the tf group's caches hold 4 windows
    out = T2EnsembleStream(ens).predict(torch.full((1, 4, 640), float("nan")))
    assert torch.isfinite(out).all() and 0 <= out.item() <= 600
