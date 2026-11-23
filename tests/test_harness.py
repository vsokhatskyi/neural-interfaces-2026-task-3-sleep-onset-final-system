"""E01 harness: packager, streaming replay and gates on a weights-loading constant model."""

import zipfile

import numpy as np
import pytest

from task_3.data import CACHE_DIR, load_cache
from task_3.package import check_source, package, sha256
from task_3.stream import OFFICIAL_REPO, load_submission, replay, summarize


def _need():
    if not (CACHE_DIR / "X.npy").exists():
        pytest.skip("build the cache first: python -m task_3.data")
    if not (OFFICIAL_REPO / "benchmark_utils").exists():
        pytest.skip("run scripts/official_replay.sh once to fetch the competition repo")


def test_check_source_flags_forbidden_code():
    assert check_source("import torch\nimport numpy as np\nfrom pathlib import Path\n") == []
    bad = check_source("import pickle\nfrom sklearn.linear_model import Ridge\nfrom . import x\n"
                       "import torch\nsd = torch.load('w.pt')\n")
    assert len(bad) == 4, bad


def test_packaged_constant_replays_to_60_74(tmp_path):
    _need()
    from task_3.model_const import save_model_dir

    save_model_dir(tmp_path / "model", 35.0)
    z1 = package(tmp_path / "model", "T0", root=tmp_path / "subs")
    z2 = package(tmp_path / "model", "T0", root=tmp_path / "subs")
    assert sha256(z1) == sha256(z2)                       # byte-reproducible ZIP
    unz = tmp_path / "unz"
    with zipfile.ZipFile(z1) as z:
        assert sorted(z.namelist()) == ["config.json", "submission.py", "weights.pt"]
        z.extractall(unz)
    X, win, recs = load_cache()
    model = load_submission(unz)
    df = replay(model, X, win, recs.rec_id[recs.split == "test"].to_numpy())
    s = summarize(df)
    assert round(s["wbmae_rec_mean"], 2) == 60.74
    assert s["finite"] and s["in_range"] and s["n_windows"] == 5869
    assert np.all(df.groupby("rec_id").k.apply(lambda k: (np.diff(k) == 1).all()))
