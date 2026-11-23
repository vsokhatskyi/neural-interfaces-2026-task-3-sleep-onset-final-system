"""E16 ``phase: false``: the T2 model ignores the epoch-phase inputs (the 30-s annotation grid) exactly,
in training and in every serving path that loads its weights."""

import numpy as np
import pytest
import torch

from task_3.data import CACHE_DIR, load_cache
from task_3.model_t1 import N_FEAT
from task_3.model_t2 import N_PHASE, T2Ensemble, T2Net, extra_inputs

CNN = dict(width=8, width2=16, emb=6, k=5, dropout=0.1)
TF = dict(kind="tf", d=16, layers=2, heads=4, ff=24, slopes=[0.5, 0.125, 0.03125, 0.0], drop=0.1)
GA = dict(kind="gru_attn", layers=1, heads=4, ff=24, slopes=[0.5, 0.125, 0.03125, 0.0], drop=0.1)
TCN = dict(kind="tcn", d=16, layers=3, k=3, drop=0.1)
SEQS = [None, TF, GA, TCN]


def _net(seq, phase, seed=0):
    torch.manual_seed(seed)
    return T2Net(8, proj=8, hidden=12, cnn=CNN, n_rel=3, seq=seq, phase=phase)


def _shift_phase(ex: torch.Tensor, s: int) -> torch.Tensor:
    out = ex.clone()
    out[..., 2:2 + N_PHASE] = torch.roll(ex[..., 2:2 + N_PHASE], s, -1)
    return out


@pytest.mark.parametrize("seq", SEQS)
def test_init_equals_phase_model_except_the_zeroed_columns(seq):
    a, b = _net(seq, True), _net(seq, False)
    assert a.phase and not b.phase and b.phase_weight_absmax() == 0.0 and a.phase_weight_absmax() > 0
    assert a.state_dict().keys() == b.state_dict().keys()          # the mask is not saved
    wa, wb = a.first_weight().detach().clone(), b.first_weight().detach()
    wa[:, a.phase_cols] = 0.0
    assert torch.equal(wa, wb)
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        if pa is not a.first_weight():
            assert na == nb and torch.equal(pa, pb), na


@pytest.mark.parametrize("seq", SEQS)
def test_training_keeps_phase_weights_zero_and_outputs_ignore_phase(seq):
    net = _net(seq, False)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=0.05)
    z, ex = torch.randn(3, 20, N_FEAT + 3), extra_inputs(20)[None].expand(3, -1, -1)
    e = torch.randn(3, 20, CNN["emb"])
    for _ in range(5):
        a, logits, _ = net(z, ex, e=e)
        loss = a.mean() / 600 + torch.nn.functional.cross_entropy(logits.reshape(-1, 17), torch.randint(0, 17, (60,)))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    assert net.phase_weight_absmax() == 0.0
    net.eval()
    with torch.no_grad():
        ref = net(z, ex, e=e)
        for s in (1, 3):
            out = net(z, _shift_phase(ex, s), e=e)
            assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])
        # serving builds a default (phase) T2Net and loads the saved weights: same outputs, any phase input
        plain = T2Net(8, proj=8, hidden=12, cnn=CNN, n_rel=3, seq=seq).eval()
        plain.load_state_dict(net.state_dict())
        for s in (0, 2):
            out = plain(z, _shift_phase(ex, s), e=e)
            assert (out[1] - ref[1]).abs().max() < 1e-5 and (out[0] - ref[0]).abs().max() < 1e-4


def test_fused_ensemble_ignores_phase_with_phase_free_weights():
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    X, win, recs = load_cache()
    r = recs.rec_id[recs.split == "test"].to_numpy()[0]
    xs = torch.from_numpy(np.array(X[np.flatnonzero(win.rec_id.to_numpy() == r)][:20]))
    base = dict(proj=8, hidden=12, n_extra=8, cnn=CNN, rel=dict(kinds=["med"]))
    torch.manual_seed(0)
    ens = T2Ensemble([base, dict(base, seq=TF)])
    ens.engine.feat_std.fill_(5.0)
    with torch.no_grad():
        for net in ens.nets:                   # as loaded from phase-free training runs
            net.first_weight()[:, net.phase_cols] = 0.0
    ens = ens.eval().fuse()
    inp = ens.inp
    with torch.inference_mode():
        zz = inp.window_z(xs.double())
        out = {}
        for s in (0, 1, 4):
            h, st, lps = None, {}, []
            for k in range(len(xs)):
                zi = torch.cat([zz[k], inp.rel.step(zz[k], st)])
                lp, h = ens.step(zi, _shift_phase(extra_inputs(1, start=k)[0], s), xs[k:k + 1].double(), h)
                lps.append(lp)
            out[s] = torch.stack(lps)
    assert torch.equal(out[1], out[0]) and torch.equal(out[4], out[0])
