"""Harness test model: a constant prediction loaded from weights.pt.

Self-contained (torch + stdlib only), like every ``model_*`` module, so that
``task_3.package`` can inline it into ``submission.py``. Packaging it with
value 35 must replay to the organisers' 60.74 (E01 acceptance test).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch import nn


class ConstNet(nn.Module):
    def __init__(self, value: float = 35.0):
        super().__init__()
        self.register_buffer("value", torch.tensor([float(value)]))


class ConstStream:
    """Streaming wrapper: shares the frozen net, keeps only a step counter."""

    def __init__(self, net: ConstNet):
        self.net = net
        self.reset_state()

    def reset_state(self):
        self.k = 0

    def __deepcopy__(self, memo):
        new = copy.copy(self)
        new.k = self.k
        return new

    @torch.inference_mode()
    def predict(self, X):
        self.k += 1
        return self.net.value.to(X.device).expand(X.shape[0]).clone()


def load_model_dir(path, device="cpu"):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    net = ConstNet(cfg.get("value", 35.0))
    net.load_state_dict(torch.load(path / "weights.pt", map_location="cpu", weights_only=True))
    return ConstStream(net.to(device).eval())


def save_model_dir(path, value: float = 35.0):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(ConstNet(value).state_dict(), path / "weights.pt")
    (path / "config.json").write_text(json.dumps(dict(module="task_3.model_const", value=value)))
