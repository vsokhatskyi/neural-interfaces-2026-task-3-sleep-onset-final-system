"""E23: cosine learning-rate decay and weight averaging for fixed-epoch T2 training (``task_3.train_t2``)."""

import itertools
import math
from pathlib import Path

import pytest
import torch

from task_3.model_t2 import WindowCNN
from task_3.train_t2 import fixed_epochs, lr_factor, refit_bn, swa_epochs


def test_lr_factor_without_schedule_is_the_e10_warmup():
    # E21 / E10 runs must keep their learning rates exactly: min(1, step / warmup), 1 without warmup
    for step in (1, 50, 100, 101, 5000):
        assert lr_factor(step, 100, 7000, None) == min(1.0, step / 100)
        assert lr_factor(step, 0, 7000, None) == 1.0


def test_lr_factor_cosine():
    total = 24 * 24
    f = [lr_factor(s, 0, total, "cos") for s in range(1, total + 1)]
    assert f[0] == 1.0 and 0 < f[-1] < 1e-4
    assert all(a > b for a, b in itertools.pairwise(f))
    assert math.isclose(f[total // 2], 0.5, abs_tol=1e-12)
    # after a warmup the cosine starts at 1 on the first step past it
    g = [lr_factor(s, 100, 1000, "cos") for s in range(1, 1001)]
    assert g[49] == 0.5 and g[99] == 1.0 and g[100] == 1.0 and g[101] < 1.0 and 0 < g[-1] < 1e-4
    with pytest.raises(ValueError):
        lr_factor(1, 0, 10, "step")


def test_swa_epochs():
    assert swa_epochs({}, 27) == 0 and swa_epochs({"swa_frac": 0}, None) == 0
    assert swa_epochs({"swa_frac": 0.25}, 27) == 7            # 6.75 -> 7
    assert swa_epochs({"swa_frac": 0.25}, 24) == 6
    assert swa_epochs({"swa_frac": 0.25}, 1) == 1
    assert swa_epochs({"swa_frac": 1.0}, 5) == 5
    with pytest.raises(ValueError):
        swa_epochs({"swa_frac": 0.25}, None)


def test_fixed_epochs_per_split():
    # E12: one config holds the per-fold CV counts and the public / all-540 counts
    tc = {"es_frac": 0, "epochs": [27, 24, 27, 26, 24], "epochs_public": 25, "epochs_all": 27}
    assert [fixed_epochs(tc, f) for f in range(5)] == [27, 24, 27, 26, 24]
    assert fixed_epochs(tc, None, "public") == 25 and fixed_epochs(tc, None, "all") == 27
    assert fixed_epochs({**tc, "epochs_mult": 1.25}, None, "all") == 34      # 33.75 -> 34
    # without the split keys: an int serves every split, a per-fold list refuses public / all
    assert fixed_epochs({"es_frac": 0, "epochs": 30}, None, "all") == 30
    with pytest.raises(ValueError):
        fixed_epochs({"es_frac": 0, "epochs": [27, 24, 27, 26, 24]}, None, "public")
    assert fixed_epochs({**tc, "es_frac": 0.15}, None, "all") is None       # early stopping
    # every S15 recipe config trains its final (all-540) models for a fixed number of epochs
    import yaml
    for c in sorted(Path("configs").glob("U*_t2_*.yaml")):
        t = yaml.safe_load(c.read_text())["train"]
        assert isinstance(fixed_epochs(t, None, "all"), int) and isinstance(fixed_epochs(t, None, "public"), int)


def test_refit_bn_is_the_mean_over_batches():
    torch.manual_seed(0)
    cnn = WindowCNN()
    stem_bn = cnn.stem[1]
    stem_bn.running_mean.fill_(123.0)
    xs = [torch.randn(6, 4, 640) * 20 for _ in range(3)]
    seen = []
    stem_bn.register_forward_hook(lambda m, i, o: seen.append(i[0].detach().mean((0, 2))))
    cnn.eval()
    n = refit_bn(cnn, [lambda x=x: cnn(x) for x in xs])
    assert n == 3 and cnn.training
    # equal-weight mean of the per-batch means (momentum None), momentum restored afterwards
    assert torch.allclose(stem_bn.running_mean, torch.stack(seen).mean(0), atol=1e-5)
    assert stem_bn.momentum == 0.1 and int(stem_bn.num_batches_tracked) == 3
    assert refit_bn(torch.nn.Linear(2, 2), [lambda: None]) == 0       # no batch norm: nothing to do
