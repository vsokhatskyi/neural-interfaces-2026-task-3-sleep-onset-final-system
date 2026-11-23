"""N2 time-frequency encoders: transforms, shapes, the T2Net wiring and the batch-norm / aux paths."""

import numpy as np
import pytest
import torch

from task_3.model_t2 import TFE_KINDS, T2Net, TFEncoder, extra_inputs

CNN = dict(width=8, width2=16, emb=6, k=5, dropout=0.1)


@pytest.mark.parametrize("kind,c,t", [("stft", 270, 13), ("cwt", 144, 20), ("bands", 42, 13)])
def test_spectrum_shapes(kind, c, t):
    enc = TFEncoder(kind=kind, emb=8, width=16).eval()
    x = torch.randn(5, 4, 640) * 20 + 300.0             # DC offsets must not matter (per-window demean)
    s = enc.spectrum(x)
    assert s.shape == (5, c, t) and s.dtype == torch.float32 and torch.isfinite(s).all()
    assert torch.allclose(s, enc.spectrum(x - 300.0), atol=1e-3)     # float32 rounding of the offset
    assert enc(x).shape == (5, 8)


@pytest.mark.parametrize("kind", TFE_KINDS)
def test_sinusoid_power_peaks_at_its_frequency(kind):
    enc = TFEncoder(kind=kind)
    t = torch.arange(640) / 128.0
    f0 = 10.0
    x = torch.zeros(1, 4, 640)
    x[0, 1] = 20.0 * torch.cos(2 * np.pi * f0 * t)        # AF7 only
    s = enc.spectrum(x).reshape(6, enc.n_out, -1).mean(-1)   # (derivation, frequency)
    af7 = s[1]
    if kind == "stft":
        assert int(af7.argmax()) == 9                      # bins of 1 Hz: (9.5, 10.0) Hz is bin 9
    elif kind == "cwt":
        f = np.geomspace(1.0, 45.0, enc.n_out)
        assert abs(f[int(af7.argmax())] - f0) / f0 < 0.1
    else:
        assert int(af7.argmax()) == 3                      # alpha 8-12 Hz
    # amplitude 20 uV -> power ~ 400 uV^2 (log ~ 6.0), up to the window / band leakage
    assert 5.0 < float(af7.max()) < 6.6
    assert float(s[0].max()) < -4.0                        # TP9 is silent: the floor log(1e-2)
    assert float(s[4].max()) > 5.0                         # AF7 - AF8 carries it too


def test_zero_channels_and_fp16_autocast_stay_finite():
    enc = TFEncoder(kind="cwt").train()
    x = torch.randn(16, 4, 640) * 2000.0                   # gate-4 scale offsets / amplitudes
    x[:, 2] = 0.0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        e = enc(x)
    assert torch.isfinite(e).all()


@pytest.mark.parametrize("with_cnn", [True, False])
def test_t2net_wiring_and_init_pairing(with_cnn):
    tfe = dict(kind="bands", emb=5, width=8)
    torch.manual_seed(0)
    a = T2Net(8, proj=8, hidden=12, cnn=CNN if with_cnn else None, n_rel=3, tfe=tfe)
    torch.manual_seed(0)
    b = T2Net(8, proj=8, hidden=12, cnn=CNN if with_cnn else None, n_rel=3)
    assert a.d_in == b.d_in + 5
    # the projection is built before the (wider) GRU, so it initialises as without tfe
    assert torch.equal(a.proj.weight, b.proj.weight)
    assert a.state_dict().keys() - b.state_dict().keys() == {k for k in a.state_dict() if k.startswith("tfe.")}
    R, N = 2, 7
    z = torch.randn(R, N, 137 + 3)
    ex = extra_inputs(N)[None].expand(R, -1, -1)
    x = torch.randn(R * N, 4, 640) * 10
    et = a.tfe(x).reshape(R, N, -1)
    e = a.cnn(x).reshape(R, N, -1) if with_cnn else None
    out, logits, _ = a(z, ex, e=e, etfe=et)
    assert out.shape == (R, N) and logits.shape == (R, N, 17)
    with pytest.raises(ValueError):
        a(z, ex, e=e)


# ---------------------------------------------------------------- serving (fused ensemble)
CTX = dict(n_win=6, width=8, width2=12, emb=5, k=5, stride=8, dils=[1, 2, 4, 8], dropout=0.1)
TF = dict(kind="tf", d=16, layers=2, heads=4, ff=24, slopes=[0.5, 0.125, 0.03125, 0.0], drop=0.1)
TFE = dict(kind="cwt", emb=4, width=8)
BASE = dict(proj=8, hidden=12, n_extra=8, cnn=CNN, rel=dict(kinds=["med"]))


def _perturb_bn(module):
    for mod in module.modules():        # non-trivial batch-norm statistics, so the folding is tested
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.running_mean.normal_(0, 0.3)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.normal_(0, 0.1)


@pytest.mark.parametrize("kind", TFE_KINDS)
def test_fused_tf_encoder_equals_members(kind):
    from task_3.model_t2 import FusedTFEncoder
    torch.manual_seed(4)
    tfes = [TFEncoder(kind=kind, emb=4, width=8).eval() for _ in range(3)]
    for t in tfes:
        _perturb_bn(t)
    fused = FusedTFEncoder(tfes)
    x = torch.randn(2, 4, 640) * 30 + 500.0
    with torch.no_grad():
        ref = torch.stack([t(x) for t in tfes], 1)
        out = fused(x.double())
    assert out.shape == ref.shape == (2, 3, 4)
    assert torch.allclose(out, ref, atol=1e-4), (out - ref).abs().max()


def test_padded_first_weight_with_ctx_and_tfe():
    torch.manual_seed(5)
    plain = T2Net(8, proj=8, hidden=12, cnn=CNN)
    both = T2Net(8, proj=8, hidden=12, cnn=CNN, ctx=CTX, tfe=TFE)
    only_tfe = T2Net(8, proj=8, hidden=12, cnn=CNN, tfe=TFE)
    assert both.d_in == plain.d_in + 5 + 4
    w = plain.first_weight_padded(5, 4)          # u = [proj 8, e 6, ctx 5, tfe 4, extra 8]
    assert w.shape == (36, both.d_in) and (w[:, 14:23] == 0).all()
    assert torch.equal(w[:, :14], plain.first_weight()[:, :14]) and torch.equal(w[:, 23:], plain.first_weight()[:, 14:])
    w = only_tfe.first_weight_padded(5, 4)
    f = only_tfe.first_weight()
    assert (w[:, 14:19] == 0).all() and torch.equal(w[:, 19:23], f[:, 14:18]) and torch.equal(w[:, 23:], f[:, 18:])
    assert torch.equal(both.first_weight_padded(5, 4), both.first_weight())


def _windows(n=30):
    from task_3.data import CACHE_DIR, load_cache
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    X, win, recs = load_cache()
    r = recs.rec_id[recs.split == "test"].to_numpy()[2]
    return torch.from_numpy(np.array(X[np.flatnonzero(win.rec_id.to_numpy() == r)][:n]))


def test_mixed_ensemble_with_tfe_members_streams_like_its_batch_twin():
    from task_3.model_t2 import T2Ensemble, T2EnsembleStream, ensemble_logp, ensemble_predict
    torch.manual_seed(6)
    ens = T2Ensemble([BASE, dict(BASE, tfe=TFE), dict(BASE, seq=TF, tfe=TFE), dict(BASE, seq=TF),
                      dict(BASE, ctx=CTX, tfe=TFE)], pool="log")
    ens.engine.feat_std.fill_(5.0)
    _perturb_bn(ens)
    ens = ens.eval().fuse()
    assert ens.tfe_idx == [1, 2, 4] and ens.fused["d_tfe"] == 4 and ens.fused["d_ctx"] == 5
    xs = _windows()
    with torch.no_grad():
        z = ens.engine.standardize(ens.engine.features(xs.double()))[None]
    valid = torch.ones(1, len(xs), dtype=torch.bool)
    lp_b = ensemble_logp(ens, z, extra_inputs(len(xs))[None], xs, valid)[0]          # (N, M, 17)
    b_pred = ensemble_predict(ens, z, extra_inputs(len(xs))[None], xs, valid)[0]
    s_lp = []
    with torch.inference_mode():
        inp = ens.inp
        zz = inp.window_z(xs.double())
        h, st, buf = None, {}, torch.zeros(1, 4, 3840, dtype=torch.float64)
        for k in range(len(xs)):
            zi = torch.cat([zz[k], inp.rel.step(zz[k], st)])
            buf = torch.cat([buf[..., 640:], xs[k:k + 1].double()], -1)
            lp, h = ens.step(zi, extra_inputs(1, start=k)[0], xs[k:k + 1].double(), h, buf, min(k + 1, 6))
            s_lp.append(lp)
    s_lp = torch.stack(s_lp)
    assert (s_lp - lp_b).abs().max() < 1e-4, (s_lp - lp_b).abs().amax((0, 2))
    m = T2EnsembleStream(ens)
    s_pred = torch.cat([m.predict(xs[i:i + 1]) for i in range(len(xs))]).double()
    assert (s_pred - b_pred).abs().max() < 1e-3 or ((s_pred - b_pred).abs() > 1e-3).sum() <= 1
    out = T2EnsembleStream(ens).predict(torch.full((1, 4, 640), float("nan")))
    assert torch.isfinite(out).all() and 0 <= out.item() <= 600
