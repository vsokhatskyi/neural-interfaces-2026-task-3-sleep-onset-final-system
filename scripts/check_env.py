"""Check that the active venv matches the Codabench worker image.

    uv run python scripts/check_env.py

Compares installed versions with env/worker-image-v3.freeze.txt (only the
packages a submission or the training code may import), reports the torch
build and, on a GPU box, runs a small fp16/fp32 smoke test.
"""

from __future__ import annotations

import importlib.metadata as md
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY = ["torch", "numpy", "scipy", "scikit-learn", "pandas", "mne", "mne-bids", "braindecode",
       "benchopt", "neuralset", "neuralbench", "neuralfetch", "neuraltrain", "exca", "lightning",
       "einops", "safetensors", "pyriemann", "torchmetrics", "joblib", "pyarrow", "h5py"]


def image_pins() -> dict[str, str]:
    pins = {}
    for line in (ROOT / "env" / "worker-image-v3.freeze.txt").read_text().splitlines():
        if line and line[0] not in "#=" and "==" in line:
            name, ver = line.split("==", 1)
            pins[name.lower().replace("_", "-")] = ver
    return pins


def main() -> int:
    pins = image_pins()
    bad = 0
    print(f"python {sys.version.split()[0]} (image: 3.12.15)")
    for name in KEY:
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            have = "MISSING"
        want = pins.get(name, "?")
        ok = have.split("+")[0] == want.split("+")[0]
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'} {name:<14} {have:<16} image {want}")
    import torch

    print(f"torch build: {torch.__version__}, cuda {torch.version.cuda}, "
          f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        x = torch.randn(1024, 1024, device=dev)
        y = (x.half() @ x.half()).float()
        print(f"  GPU {name} sm_{cap[0]}{cap[1]}, fp16 matmul ok: {bool(torch.isfinite(y).all())}, "
              f"bf16 supported: {torch.cuda.is_bf16_supported()}")
    print("ENV OK" if not bad else f"ENV MISMATCH: {bad} package(s) differ from the worker image")
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
