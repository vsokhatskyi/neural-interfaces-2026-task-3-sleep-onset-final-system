"""U2 trimmed-start training (``train.trim``): the cut draws, the trimmed batch view, the metric weights and
the prior of the onset time measured from the first delivered window."""

import numpy as np
import pandas as pd
import pytest
import torch

from task_3.data import CACHE_DIR, CAP_S, load_cache
from task_3.metric import window_weights
from task_3.model_t1 import N_FEAT, T1Net
from task_3.model_t2 import ContextCNN, T2Bundle, T2Net
from task_3.train_t1 import Standardizer, log_prior, t1_features
from task_3.train_t2 import (
    Seqs,
    TrimBatch,
    embed_ctx,
    head_b_logp,
    predict_heads,
    train_fold,
    trim_cfg,
    trim_draw,
    trim_log_prior,
    trim_weights,
)

CNN = dict(width=8, width2=16, emb=6, k=5, dropout=0.1)
TFE = dict(kind="cwt", emb=4, width=8)
CTX = dict(n_win=6, width=8, width2=12, emb=5, k=5, stride=8, dils=[1, 2, 4, 8], dropout=0.1)


def _win(onsets) -> pd.DataFrame:
    """A window table of synthetic recordings with the given onsets (s)."""
    parts = []
    for r, n2 in enumerate(onsets):
        k = np.arange(int(np.floor(n2 / 5 + 1e-9)))
        parts.append(pd.DataFrame(dict(rec_id=r, k=k, y=np.clip(n2 - 5.0 * (k + 1), 0.0, CAP_S))))
    return pd.concat(parts, ignore_index=True)


def test_trim_cfg():
    assert trim_cfg(None) is None and trim_cfg({}) is None
    tm = trim_cfg(dict(max_s=600))
    assert tm["cuts"].tolist() == list(range(121)) and tm["keep_w"] == 6 and tm["p_full"] == 0.0
    assert tm["eval_w"] == []
    tm = trim_cfg(dict(min_s=60, max_s=300, step_s=30, keep_s=5, p_full=0.2, eval_s=[0, 180, 300]))
    assert tm["cuts"].tolist() == [12, 18, 24, 30, 36, 42, 48, 54, 60]
    assert tm["keep_w"] == 1 and tm["p_full"] == 0.2 and tm["eval_w"] == [0, 36, 60]
    for bad in (dict(max_s=62), dict(step_s=0), dict(keep_s=0), dict(min_s=300, max_s=60), dict(p_full=1.0),
                dict(maxs=10)):
        with pytest.raises(AssertionError):
            trim_cfg(bad)


def test_prior_of_the_single_cut_0_is_the_served_prior():
    rng = np.random.default_rng(0)
    onsets = rng.uniform(60, 1500, 80).round() // 5 * 5
    grid = T1Net().grid.numpy()
    got = trim_log_prior(onsets, trim_cfg(dict(min_s=0, max_s=0)), grid)
    assert np.allclose(got, log_prior(onsets, grid, 40.0, 1e-6), atol=1e-12)


def test_prior_is_the_kde_of_the_valid_recording_cut_pairs():
    onsets = np.array([100.0, 240.0, 700.0, 1300.0])
    tm = trim_cfg(dict(min_s=0, max_s=600, step_s=60, keep_s=30, p_full=0.25))
    grid = T1Net().grid.numpy()
    t, w = [], []
    for n2 in onsets:
        for c in range(0, 601, 60):                      # 11 equally likely cuts, 0.75 of the mass
            if c == 0 or n2 - c >= 30:
                t.append(n2 - c)
                w.append(0.75 / 11)
        t.append(n2)                                    # the untrimmed stream, 0.25 of the mass
        w.append(0.25)
    h = (np.array(w)[None] * np.exp(-0.5 * ((grid[:, None] - np.array(t)[None]) / 40.0) ** 2)).sum(1)
    h = h / h.sum() + 1e-6
    assert np.allclose(trim_log_prior(onsets, tm, grid), np.log(h / h.sum()), atol=1e-12)
    # for recordings that outlast the cuts, trimming moves prior mass towards onsets soon after the first window
    late = np.array([700.0, 900.0, 1300.0])
    p0 = np.exp(log_prior(late, grid, 40.0, 1e-6))
    p1 = np.exp(trim_log_prior(late, trim_cfg(dict(min_s=0, max_s=600, step_s=60)), grid))
    assert p0[grid < 300].sum() < 0.01 and p1[grid < 300].sum() > 0.1


def test_draws_cover_the_cuts_and_sit_out_only_when_too_short():
    tm = trim_cfg(dict(min_s=0, max_s=300, step_s=30, keep_s=30))
    n = torch.tensor([3, 20, 40, 200, 7])
    g = torch.Generator().manual_seed(1)
    seen = set()
    for _ in range(300):
        c, drop = trim_draw(n, tm, g)
        assert set(c.tolist()) <= set(tm["cuts"].tolist())
        assert drop.tolist() == [bool(ci > 0 and ni - ci < 6) for ci, ni in zip(c.tolist(), n.tolist(), strict=True)]
        seen |= set(c.tolist())
    assert seen == set(tm["cuts"].tolist())
    # cut 0 never drops, even a recording shorter than keep_s
    c, drop = trim_draw(n, trim_cfg(dict(min_s=0, max_s=0)), g)
    assert (c == 0).all() and not drop.any()
    # p_full puts extra mass on the untrimmed stream
    tm = trim_cfg(dict(min_s=60, max_s=300, step_s=30, p_full=0.5))
    c = torch.cat([trim_draw(torch.full((64,), 500), tm, g)[0] for _ in range(50)])
    assert 0.4 < float((c == 0).float().mean()) < 0.6 and int(c[c > 0].min()) == 12


def test_trim_weights_equal_the_metric_weights():
    win = _win([35.0, 85.0, 200.0, 460.0, 1200.0])
    s = Seqs(np.arange(len(win)), torch.zeros(len(win), 3), None, win, "cpu")
    W = trim_weights(s.Y, s.M)
    assert torch.allclose(W, s.W, atol=1e-7)
    assert torch.allclose(W.sum(1), torch.ones(s.R), atol=1e-5) and (W[~s.M] == 0).all()


@pytest.mark.parametrize("post", [False, True])
def test_trim_batch_is_the_stream_from_the_cut(post):
    onsets = [35.0, 300.0, 460.0, 1200.0, 90.0]
    win = _win(onsets)
    g0 = torch.Generator().manual_seed(0)
    z_all = torch.randn(len(win), 3, generator=g0)
    pd_ = None
    if post:        # E15: 4 post-N2 windows per recording, rows after the evaluation windows
        rid = np.repeat(np.arange(len(onsets)), 4)
        pd_ = dict(rid=rid, z=torch.randn(len(rid), 3, generator=g0), g=len(win) + np.arange(len(rid)))
    s = Seqs(np.arange(len(win)), z_all, None, win, "cpu", post=pd_)
    b = torch.tensor([3, 0, 2, 4, 1])
    o = torch.tensor([100, 0, 30, 12, 59])
    drop = torch.tensor([False, False, False, False, True])
    t = TrimBatch(s, b, o, drop)
    assert t.R == 5 and t.kept == 4
    rid, k, y = win.rec_id.to_numpy(), win.k.to_numpy(), win.y.to_numpy()
    n_post = 4 if post else 0
    longest = 0
    for i, (r, oi, d) in enumerate(zip(b.tolist(), o.tolist(), drop.tolist(), strict=True)):
        m = (rid == r) & (k >= oi)
        n = 0 if d else int(m.sum())
        nv = 0 if d else n + n_post
        longest = max(longest, nv)
        assert int(t.M[i].sum()) == n and int(t.V[i].sum()) == nv and bool(t.V[i, :nv].all())
        if d:
            assert not t.V[i].any() and (t.W[i] == 0).all() and (t.E[i] == 0).all()
            continue
        rows = np.flatnonzero(m)
        assert t.G[i, :n].tolist() == rows.tolist()                                  # the raw rows move with the slot
        assert np.allclose(t.Y[i, :n].numpy(), y[rows]) and (t.Y[i, n:] == 0).all()
        assert torch.equal(t.C[i, :n], s.C[r, oi:oi + n]) and (t.C[i, n:] == 0).all()
        if post:
            assert t.G[i, n:nv].tolist() == (len(win) + 4 * r + np.arange(4)).tolist()
            assert bool(t.P[i, n:nv].all()) and int(t.P[i].sum()) == 4
        # elapsed time and phase restart at the first delivered window
        assert torch.equal(t.E[i, :nv], s.E[r, :nv]) and (t.E[i, nv:] == 0).all()
        # the metric weights are those of the trimmed stream
        assert np.allclose(t.W[i, :n].numpy(), window_weights(y[rows], rid[rows]), atol=1e-7)
    assert t.N == longest
    # no cut: the batch is the untrimmed one
    t0 = TrimBatch(s, b, torch.zeros(5, dtype=torch.long), torch.zeros(5, dtype=torch.bool))
    for f in ("V", "M", "P", "G", "Y", "C", "E"):
        assert torch.equal(getattr(t0, f), getattr(s, f)[b]), f
    assert torch.allclose(t0.W, s.W[b], atol=1e-7)


def _train(trim: dict | None, n_rec: int = 6, seed: int = 0, dropout: bool = True, ctx: dict | None = None):
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    X, win, recs = load_cache()
    rid = win.rec_id.to_numpy()
    ids = recs.rec_id.to_numpy()[:n_rec]
    idx = np.flatnonzero(np.isin(rid, ids))
    Fe = t1_features()
    inp = T2Bundle(0, rel=dict(kinds=["med"]))
    stz = Standardizer(Fe[idx], T1Net())
    stz.load_into(inp.engine)
    z_all = torch.zeros(len(Fe), N_FEAT)
    z_all[idx] = stz(Fe[idx]).float()
    Xt = torch.zeros(len(X), 4, 640)
    Xt[idx] = torch.from_numpy(np.array(X[idx]))
    tr = Seqs(idx, z_all, None, win, "cpu", Xt)
    tc = dict(lr=0.002, weight_decay=0.05, batch_size=3, max_epochs=1, patience=1, beta_ce=0.5,
              beta_aux=0.5, es_frac=0, epochs=2, swa_frac=0.5,
              aug=dict(p_swap=0.5, gain=[0.7, 1.4], noise=1.0, p_drop=0.15))
    if trim is not None:
        tc["trim"] = trim
    tr.Z = inp.with_rel(tr.Z)
    d = 1.0 if dropout else 0.0
    cfg = dict(model=dict(proj=8, hidden=12, dropout=0.3 * d, in_drop=0.1 * d, cnn=dict(CNN, dropout=0.1 * d),
                          tfe=dict(TFE, dropout=0.1 * d), phase=False,
                          **({} if ctx is None else dict(ctx=ctx))), train=tc)
    logs = []
    model, best = train_fold(tr, None, inp, cfg, seed, "cpu", logs.append, n_epochs=2)
    return model, best, tr, inp, logs


def test_trainer_with_the_single_cut_0_is_the_untrimmed_twin():
    # without dropout (its masks depend on the padded length, which a trimmed batch shortens) the trimmed path
    # at cut 0 is the untrimmed trainer: same data order, augmentation draws, inputs, targets and weights
    _, base, _, _, _ = _train(None, dropout=False)
    _, zero, _, _, logs = _train(dict(min_s=0, max_s=0), dropout=False)
    assert any("U2: streams trimmed" in m for m in logs)
    sb, sz = base["b"]["state"], zero["b"]["state"]
    assert sb.keys() == sz.keys()
    for k in sb:
        assert torch.allclose(sb[k].float(), sz[k].float(), atol=1e-4, rtol=1e-3), k


def test_trimmed_training_runs_and_differs():
    _, base, tr, inp, _ = _train(None)
    _, trm, _, _, logs = _train(dict(min_s=60, max_s=600, step_s=5, keep_s=30))
    assert any("sits out" in m for m in logs)
    sb, st = base["b"]["state"], trm["b"]["state"]
    assert max(float((sb[k].float() - st[k].float()).abs().max()) for k in sb) > 1e-3
    assert all(torch.isfinite(v.float()).all() for v in st.values())
    model = T2Net(tr.n_extra, 8, 12, 0.3, 0.1, CNN, n_rel=tr.Z.shape[-1] - N_FEAT, tfe=TFE, phase=False)
    model.load_state_dict(st)
    out = predict_heads(model, tr, inp.engine)
    assert torch.isfinite(out["a"]).all() and torch.isfinite(out["b"]).all()
    lp = head_b_logp(model, tr)
    assert lp.shape == (tr.R, tr.N, 17) and torch.allclose(lp.exp().sum(-1), torch.ones(tr.R, tr.N, dtype=lp.dtype))


def test_trim_needs_augmentation():
    with pytest.raises(ValueError, match="train.trim"):
        win = _win([300.0, 400.0])
        tr = Seqs(np.arange(len(win)), torch.zeros(len(win), N_FEAT), None, win, "cpu")
        cfg = dict(model=dict(proj=8, hidden=12, dropout=0.3, in_drop=0.1),
                   train=dict(lr=0.002, weight_decay=0.05, batch_size=2, max_epochs=1, patience=1, beta_ce=0.5,
                              es_frac=0, epochs=1, trim=dict(max_s=60)))
        train_fold(tr, None, T2Bundle(0), cfg, 0, "cpu", lambda *_: None, n_epochs=1)


# ---------------------------------------------------------------- U8 ``draw: rec``
def test_draw_rec_is_uniform_over_each_recordings_valid_cuts_and_nobody_sits_out():
    with pytest.raises(AssertionError):
        trim_cfg(dict(draw="stream"))
    assert trim_cfg(dict(max_s=600))["draw"] == "cut"
    tm = trim_cfg(dict(min_s=0, max_s=300, step_s=30, keep_s=30, draw="rec"))
    n = torch.tensor([3, 20, 40, 200, 7])                  # valid cuts (windows): {0}, 0..12, 0..30, 0..60, {0}
    g = torch.Generator().manual_seed(1)
    seen = [set() for _ in n]
    for _ in range(400):
        c, drop = trim_draw(n, tm, g)
        assert not drop.any()
        for s, ci in zip(seen, c.tolist(), strict=True):
            s.add(ci)
    assert seen == [{0}, {0, 6, 12}, {0, 6, 12, 18, 24, 30}, set(tm["cuts"].tolist()), {0}]
    c = torch.stack([trim_draw(torch.full((1,), 20), tm, g)[0] for _ in range(3000)]).flatten()
    assert all(0.28 < float((c == v).float().mean()) < 0.39 for v in (0, 6, 12))
    # a range that starts after the recording's last valid cut: the recording falls back to its first cut and sits out
    c, drop = trim_draw(torch.tensor([5, 100]), trim_cfg(dict(min_s=60, max_s=300, keep_s=5, draw="rec")), g)
    assert int(c[0]) == 12 and drop.tolist() == [True, False]


def test_prior_of_draw_rec_weighs_every_recording_the_same():
    onsets = np.array([100.0, 240.0, 700.0, 1300.0])
    tm = trim_cfg(dict(min_s=0, max_s=600, step_s=60, keep_s=30, p_full=0.25, draw="rec"))
    grid = T1Net().grid.numpy()
    t, w = [], []
    for n2 in onsets:
        valid = [c for c in range(0, 601, 60) if n2 - c >= 30]
        t += [n2 - c for c in valid] + [n2]
        w += [0.75 / len(valid)] * len(valid) + [0.25]
    h = (np.array(w)[None] * np.exp(-0.5 * ((grid[:, None] - np.array(t)[None]) / 40.0) ** 2)).sum(1)
    h = h / h.sum() + 1e-6
    assert np.allclose(trim_log_prior(onsets, tm, grid), np.log(h / h.sum()), atol=1e-12)
    # more mass on short streams than the default draw, where an early-onset recording sits out most epochs
    p_cut = np.exp(trim_log_prior(onsets, trim_cfg(dict(min_s=0, max_s=600, step_s=60, keep_s=30)), grid))
    p_rec = np.exp(trim_log_prior(onsets, trim_cfg(dict(min_s=0, max_s=600, step_s=60, keep_s=30, draw="rec")), grid))
    assert p_rec[grid < 200].sum() > p_cut[grid < 200].sum()


def test_prior_of_the_default_draw_keeps_the_u2_arithmetic_bit_for_bit():
    """S7's stored priors come from this expression in this order; a refactor must not move them by an ulp."""
    rng = np.random.default_rng(3)
    onsets = rng.uniform(60, 1500, 371).round() // 5 * 5
    grid = T1Net().grid.numpy()
    for kw in (dict(min_s=0, max_s=900, step_s=5, keep_s=5), dict(min_s=0, max_s=600, step_s=30, keep_s=30, p_full=0.2)):
        tm = trim_cfg(kw)
        n = np.floor(onsets / 5.0 + 1e-9).astype(np.int64)
        cuts, pf = tm["cuts"], tm["p_full"]
        h = np.zeros(len(grid))
        for c in cuts:
            ok = (n - c >= tm["keep_w"]) | (c == 0)
            t = onsets[ok] - 5.0 * c
            h += (1.0 - pf) / len(cuts) * np.exp(-0.5 * ((grid[:, None] - t[None]) / 40.0) ** 2).sum(1)
        if pf:
            h += pf * np.exp(-0.5 * ((grid[:, None] - onsets[None]) / 40.0) ** 2).sum(1)
        h = h / h.sum() + 1e-6
        assert np.array_equal(trim_log_prior(onsets, tm, grid), np.log(h / h.sum()))


@pytest.mark.parametrize("post", [False, True])
def test_context_of_a_trimmed_batch_starts_at_the_first_delivered_window(post):
    """U18: the E19 (b) context encoder in a trimmed batch sees the last 6 windows of the trimmed stream, zeros
    before its first delivered window, exactly as a stream that starts at the cut."""
    onsets = [35.0, 300.0, 460.0, 1200.0, 90.0]
    win = _win(onsets)
    g0 = torch.Generator().manual_seed(1)
    n_post = 4 if post else 0
    pd_ = None
    if post:
        rid = np.repeat(np.arange(len(onsets)), n_post)
        pd_ = dict(rid=rid, z=torch.randn(len(rid), 3, generator=g0), g=len(win) + np.arange(len(rid)))
    X = torch.randn(len(win) + n_post * len(onsets), 4, 640, generator=g0)
    s = Seqs(np.arange(len(win)), torch.randn(len(win), 3, generator=g0), None, win, "cpu", X, post=pd_)
    b, o = torch.tensor([3, 0, 2, 4, 1]), torch.tensor([100, 0, 30, 12, 59])
    t = TrimBatch(s, b, o, torch.tensor([False, False, False, False, True]))

    class M:        # the two attributes ``embed_ctx`` reads
        ctx = ContextCNN(**CTX).eval()

    xv = X[t.G[t.V]]                                  # the batch's windows, as the training step passes them
    with torch.no_grad():
        E, e = embed_ctx(M, t, slice(None), x=xv)
        assert E.shape == (5, t.N, CTX["emb"]) and len(e) == int(t.V.sum()) and (E[~t.V] == 0).all()
        for i in range(4):                            # every kept recording, slot by slot
            rows = t.G[i, :int(t.V[i].sum())]
            for j in (0, 1, 4, 5, 6, len(rows) - 1):
                if j >= len(rows):
                    continue
                c = torch.zeros(1, 4, 6 * 640)
                for q in range(6):                    # context slot q holds the window j - 5 + q of the trimmed stream
                    if j - 5 + q >= 0:
                        c[0, :, q * 640:(q + 1) * 640] = X[rows[j - 5 + q]]
                want = M.ctx(c, torch.tensor([min(j + 1, 6)]))[0]
                assert torch.allclose(E[i, j], want, atol=1e-5), (i, j)


def test_trimmed_training_with_the_context_encoder_runs():
    _, best, tr, inp, logs = _train(dict(min_s=0, max_s=300, step_s=5, keep_s=5), ctx=CTX)
    assert any("U2: streams trimmed" in m for m in logs)
    st = best["b"]["state"]
    assert any(k.startswith("ctx.") for k in st) and all(torch.isfinite(v.float()).all() for v in st.values())
    model = T2Net(tr.n_extra, 8, 12, 0.3, 0.1, CNN, n_rel=tr.Z.shape[-1] - N_FEAT, tfe=TFE, phase=False, ctx=CTX)
    model.load_state_dict(st)
    lp = head_b_logp(model, tr)
    assert torch.isfinite(lp).all()
