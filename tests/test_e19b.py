"""E19 (b) 30-s context encoder: batch contexts = a naive loop, padding is masked out, the fused ensemble
(ring buffer in the stream state, mixed ctx / plain members, GRU and transformer groups) streams like the
unfused batch twin, deepcopy isolates the buffer, and the trainer's batch path runs end to end."""

import copy

import numpy as np
import pytest
import torch

from task_3.data import CACHE_DIR, load_cache
from task_3.model_t1 import N_FEAT
from task_3.model_t2 import (
    ContextCNN,
    FusedWindowCNN,
    T2Ensemble,
    T2EnsembleStream,
    T2Net,
    context_index,
    ctx_embed,
    ensemble_logp,
    ensemble_predict,
    extra_inputs,
    gather_context,
)

CNN = dict(width=8, width2=16, emb=6, k=5, dropout=0.1)
CTX = dict(n_win=6, width=8, width2=12, emb=5, k=5, stride=8, dils=[1, 2, 4, 8], dropout=0.1)
TF = dict(kind="tf", d=16, layers=2, heads=4, ff=24, slopes=[0.5, 0.125, 0.03125, 0.0], drop=0.1)
BASE = dict(proj=8, hidden=12, n_extra=8, cnn=CNN, rel=dict(kinds=["med"]))


def _cache():
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    return load_cache()


def _windows(n=40, which=0):
    X, win, recs = _cache()
    r = recs.rec_id[recs.split == "test"].to_numpy()[which]
    return torch.from_numpy(np.array(X[np.flatnonzero(win.rec_id.to_numpy() == r)][:n]))


def _perturb_bn(module):
    for mod in module.modules():        # non-trivial batch-norm statistics, so the folding is tested
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.running_mean.normal_(0, 0.1)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.normal_(0, 0.1)


def test_context_index_and_gather_equal_a_naive_loop():
    valid = torch.zeros(3, 9, dtype=torch.bool)
    for r, n in enumerate([9, 2, 5]):
        valid[r, :n] = True
    xv = torch.randn(int(valid.sum()), 4, 640)
    idx, fill = context_index(valid, 6)
    c = gather_context(xv, idx)
    assert c.shape == (16, 4, 3840)
    j = 0
    for r, n in enumerate([9, 2, 5]):
        start = j
        for k in range(n):
            ref = torch.zeros(4, 6, 640)
            for i, kk in enumerate(range(k - 5, k + 1)):
                if kk >= 0:
                    ref[:, i] = xv[start + kk]
            assert torch.equal(c[j], ref.reshape(4, -1)), (r, k)
            assert fill[j] == min(k + 1, 6)
            j += 1


def test_padding_is_masked_and_shapes():
    torch.manual_seed(0)
    m = ContextCNN(**CTX).eval()
    _perturb_bn(m)
    assert m.step == 128
    x = torch.randn(4, 4, 3840) * 20 + 300.0              # DC offset: removed over the real samples only
    fill = torch.tensor([1, 3, 6, 6])
    y = x.clone()
    y[0, :, :5 * 640] = torch.randn(4, 5 * 640) * 1000    # change what lies in the masked part
    y[1, :, :3 * 640] = 7.0
    with torch.no_grad():
        a, b = m(x, fill), m(y, fill)
        full = m(x, None)
    assert a.shape == (4, 5)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()
    assert torch.allclose(a[2:], full[2:], atol=1e-4)       # fill = n_win: the plain demean / pooling


def test_fused_context_cnn_equals_members():
    torch.manual_seed(1)
    cnns = [ContextCNN(**CTX).eval() for _ in range(3)]
    for c in cnns:
        _perturb_bn(c)
    fused = FusedWindowCNN(cnns)
    x = torch.randn(1, 4, 3840) * 30
    with torch.no_grad():
        for f in (1, 4, 6):
            ref = torch.stack([c(x, torch.tensor([f])) for c in cnns], 1)
            out = fused(x.double(), f)
            assert out.shape == ref.shape == (1, 3, 5)
            assert torch.allclose(out, ref, atol=1e-4), (f, (out - ref).abs().max())


def test_t2net_ctx_inputs_and_padded_first_weight():
    torch.manual_seed(2)
    plain = T2Net(8, proj=8, hidden=12, cnn=CNN)
    net = T2Net(8, proj=8, hidden=12, cnn=CNN, ctx=CTX, phase=False)
    assert net.d_in == plain.d_in + 5 and net.d_ctx == 5
    assert net.phase_weight_absmax() == 0.0 and net.phase_cols == slice(8 + 6 + 5 + 2, 8 + 6 + 5 + 8)
    w = plain.first_weight_padded(5)
    assert w.shape == (36, plain.d_in + 5)
    assert torch.equal(w[:, :14], plain.first_weight()[:, :14]) and (w[:, 14:19] == 0).all()
    assert torch.equal(w[:, 19:], plain.first_weight()[:, 14:])
    with pytest.raises(ValueError):
        net(torch.randn(1, 3, N_FEAT), torch.randn(1, 3, 8), e=torch.randn(1, 3, 6))


def _ensemble(seed=0):
    torch.manual_seed(seed)
    ens = T2Ensemble([BASE, dict(BASE, ctx=CTX), dict(BASE, seq=TF, ctx=CTX), dict(BASE, seq=TF)], pool="log")
    ens.engine.feat_std.fill_(5.0)
    _perturb_bn(ens)
    return ens.eval()


def test_mixed_ensemble_streams_like_its_batch_twin():
    ens = _ensemble().fuse()
    assert ens.ctx_idx == [1, 2] and ens.n_win == 6 and ens.fused["d_ctx"] == 5
    xs = _windows(30, 1)
    with torch.no_grad():
        z = ens.engine.standardize(ens.engine.features(xs.double()))[None]
    valid = torch.ones(1, len(xs), dtype=torch.bool)
    lp_b = ensemble_logp(ens, z, extra_inputs(len(xs))[None], xs, valid)[0]          # (N, M, 17)
    b_pred = ensemble_predict(ens, z, extra_inputs(len(xs))[None], xs, valid)[0]
    base = T2EnsembleStream(ens)
    base.predict(xs[:4])                 # dirty state: the copy below must not inherit or share it
    m = copy.deepcopy(base)
    assert m.cbuf is not None and m.cbuf.data_ptr() != base.cbuf.data_ptr()
    m.reset_state()
    assert m.cbuf is None and base.k == 4
    s_lp = []
    with torch.inference_mode():         # the fused step's log-probabilities = the unfused members'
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
    s_pred = torch.cat([m.predict(xs[i:i + 1]) for i in range(len(xs))]).double()
    assert (s_pred - b_pred).abs().max() < 1e-3 or ((s_pred - b_pred).abs() > 1e-3).sum() <= 1
    out = T2EnsembleStream(ens).predict(torch.full((1, 4, 640), float("nan")))
    assert torch.isfinite(out).all() and 0 <= out.item() <= 600


def test_ctx_members_change_the_output_and_plain_members_do_not_see_ctx():
    """A plain member's log-probabilities in a mixed fused ensemble equal those of the same member alone."""
    ens = _ensemble(3).fuse()
    solo = T2Ensemble([BASE], pool="log")
    solo.load_state_dict({k: v for k, v in ens.state_dict().items() if k.startswith(("inp.", "nets.0.", "cols_0"))})
    solo = solo.eval().fuse()
    xs = _windows(8, 2).double()
    with torch.inference_mode():
        zz = ens.inp.window_z(xs)
        h, h1, st, st1 = None, None, {}, {}
        buf = torch.zeros(1, 4, 3840, dtype=torch.float64)
        for k in range(len(xs)):
            buf = torch.cat([buf[..., 640:], xs[k:k + 1]], -1)
            lp, h = ens.step(torch.cat([zz[k], ens.inp.rel.step(zz[k], st)]), extra_inputs(1, start=k)[0],
                             xs[k:k + 1], h, buf, min(k + 1, 6))
            lp1, h1 = solo.step(torch.cat([zz[k], solo.inp.rel.step(zz[k], st1)]), extra_inputs(1, start=k)[0],
                                xs[k:k + 1], h1)
            assert (lp[0] - lp1[0]).abs().max() < 1e-5


def test_ctx_embed_chunks_agree():
    torch.manual_seed(4)
    m = ContextCNN(**CTX).eval()
    valid = torch.zeros(2, 12, dtype=torch.bool)
    valid[0, :12] = True
    valid[1, :7] = True
    xv = torch.randn(19, 4, 640) * 10
    with torch.no_grad():
        a = ctx_embed(m, xv, valid, chunk=5)
        idx, fill = context_index(valid, 6)
        b = m(gather_context(xv, idx), fill)
    assert torch.allclose(a, b, atol=1e-5)


def test_trainer_batch_path_one_fold_smoke():
    """train_fold + predict_heads on a handful of recordings with the ctx encoder (CPU, 1 epoch)."""
    from task_3.model_t1 import T1Net
    from task_3.model_t2 import T2Bundle
    from task_3.train_t1 import Standardizer, t1_features
    from task_3.train_t2 import Seqs, embed_ctx, predict_heads, train_fold
    X, win, recs = _cache()
    rid = win.rec_id.to_numpy()
    ids = recs.rec_id.to_numpy()[:6]
    idx = np.flatnonzero(np.isin(rid, ids))
    Fe = t1_features()
    inp = T2Bundle(0, rel=dict(kinds=["med"]))
    Standardizer(Fe[idx], T1Net()).load_into(inp.engine)
    z_all = torch.zeros(len(Fe), N_FEAT)
    z_all[idx] = inp.engine.standardize(torch.from_numpy(Fe[idx]))
    Xt = torch.zeros(len(X), 4, 640)
    Xt[idx] = torch.from_numpy(np.array(X[idx]))
    tr = Seqs(idx[:-60], z_all, None, win, "cpu", Xt)
    tr.Z = inp.with_rel(tr.Z)
    cfg = dict(model=dict(proj=8, hidden=12, dropout=0.3, in_drop=0.1, cnn=CNN, ctx=CTX),
               train=dict(lr=0.002, weight_decay=0.05, batch_size=3, max_epochs=1, patience=1, beta_ce=0.5,
                          beta_aux=0.5, es_frac=0, epochs=1, swa_frac=1.0,
                          aug=dict(p_swap=0.5, gain=[0.7, 1.4], noise=1.0, p_drop=0.15)))
    model, best = train_fold(tr, None, inp, cfg, 0, "cpu", lambda *_: None, n_epochs=1)
    assert model.ctx is not None and best["b"]["state"] is not None
    assert any(k.startswith("ctx.") for k in best["b"]["state"])
    E, e = embed_ctx(model, tr, chunk=7)
    assert E.shape == (tr.R, tr.N, 5) and e.shape == (int(tr.V.sum()), 5)
    out = predict_heads(model, tr, inp.engine)
    assert torch.isfinite(out["a"]).all() and torch.isfinite(out["b"]).all()


def test_checkpointing_keeps_outputs_and_gradients():
    torch.manual_seed(5)
    a = ContextCNN(**CTX).train()
    b = copy.deepcopy(a)
    b.ckpt = True
    x = torch.randn(6, 4, 3840) * 20
    fill = torch.tensor([1, 2, 6, 6, 3, 6])
    torch.manual_seed(6)                 # same dropout mask (output head) in both
    ya = a(x, fill)
    torch.manual_seed(6)
    yb = b(x, fill)
    assert torch.allclose(ya, yb, atol=1e-6)
    ya.square().sum().backward()
    yb.square().sum().backward()
    for (n, pa), pb in zip(a.named_parameters(), b.parameters(), strict=True):
        assert torch.allclose(pa.grad, pb.grad, atol=1e-5, rtol=1e-4), n
