"""Streaming replay on our cache, with the semantics of the official evaluator.

Mirrors ``benchmark_utils/streaming.py`` (competition repo, pinned commit):

* every recording runs on ``copy.deepcopy(model)``, whose optional
  ``reset_state()`` is called first;
* windows reach ``predict`` one at a time (``B = 1``), in time order, as
  float32 torch tensors already on the evaluation device;
* ``predict`` must return one value per window (shape ``(1,)``), converted
  with ``.detach().cpu().numpy()``.

It also loads a packaged submission folder exactly as the platform does
(``Solver().load_model(meta)`` with ``meta["submission_dir"]``) and times
every call. Gate 2 compares these predictions with the batch OOF of the same
weights.

    python -m task_3.stream submissions/S1 --split test     # 40 public-test recs
    python -m task_3.stream submissions/S1 --split all --device cuda
    python -m task_3.stream submissions/S7 --split test --cut 300   # streams without their first 300 s

``--cut`` (U2): since the Nov 16 sealed update a stream no longer starts at the recording start ("the opening
minutes of each sealed recording ... are no longer part of the sealed evaluation"). With ``--cut S`` every
recording is streamed from its window S / 5 (targets unchanged; a recording with no window left is skipped), so
the model's first window is the first one delivered, as on the platform.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import itertools
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from task_3.data import CH_NAMES, ROOT, SFREQ, WIN, load_cache
from task_3.metric import score

OFFICIAL_REPO = ROOT / "cache" / "official" / "repo"


def fresh_model(model):
    """``copy.deepcopy`` + optional ``reset_state()``, as the official evaluator."""
    clone = copy.deepcopy(model)
    reset_state = getattr(clone, "reset_state", None)
    if callable(reset_state):
        reset_state()
    return clone


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def make_meta(submission_dir: str | Path, device: str = "cpu") -> dict:
    """The ``meta`` dict the platform hands to ``load_model`` on Track 3."""
    return dict(sfreq=float(SFREQ), ch_names=list(CH_NAMES),
                chs_info=[{"ch_name": c} for c in CH_NAMES], n_chans=len(CH_NAMES),
                n_times=WIN, n_outputs=1, device=device,
                submission_dir=Path(submission_dir))


def load_submission(submission_dir: str | Path, device: str = "cpu"):
    """Import ``<dir>/submission.py`` in isolation and return ``Solver().load_model(meta)``.

    ``benchmark_utils`` comes from the pinned competition repo (fetched by
    ``scripts/official_replay.sh``), so the import path is the platform's.
    """
    submission_dir = Path(submission_dir).resolve()
    if not (OFFICIAL_REPO / "benchmark_utils").exists():
        raise FileNotFoundError("run scripts/official_replay.sh once to fetch the competition repo")
    if str(OFFICIAL_REPO) not in sys.path:
        sys.path.insert(0, str(OFFICIAL_REPO))
    name = f"submission_{uuid.uuid4().hex[:8]}"
    spec = importlib.util.spec_from_file_location(name, submission_dir / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # dataclasses/pickle-free code may look itself up
    spec.loader.exec_module(mod)
    solver = mod.Solver()
    meta = make_meta(submission_dir, device)
    return solver.load_model(meta)


def replay(model, X: np.ndarray, win: pd.DataFrame, rec_ids=None, device: str = "cpu",
           max_windows: int | None = None, cut: int = 0) -> pd.DataFrame:
    """Stream recordings through ``model``; one row per window.

    ``win`` is the cache window table (row i <-> ``X[i]``), already in stream
    order. Returns rec_id, k, y, pred and ms (wall time of ``predict`` plus
    the host copy of its output, the part the official loop pays per call).
    ``cut`` (U2, windows): each stream starts at its window ``cut``; recordings
    with no window left are skipped. ``k`` stays the window's index in the recording.
    """
    pos = np.arange(len(win))
    rid = win.rec_id.to_numpy()
    if rec_ids is not None:
        keep = np.isin(rid, np.asarray(rec_ids))
        pos = pos[keep]
    cuda = str(device).startswith("cuda")
    out_rec, out_k, out_y, out_pred, out_ms = [], [], [], [], []
    starts = np.r_[0, np.flatnonzero(np.diff(rid[pos]) != 0) + 1, len(pos)]
    for a, b in itertools.pairwise(starts):
        p = pos[a:b]
        k = win.k.to_numpy()[p]
        if not (k == np.arange(len(k))).all():
            raise ValueError(f"recording {rid[p[0]]}: windows are not contiguous from k=0")
        p = p[cut:]
        if len(p) == 0:
            continue
        if max_windows is not None:
            p = p[:max_windows]
        current = fresh_model(model)
        for i in p:
            x = torch.from_numpy(np.array(X[i:i + 1], dtype=np.float32)).to(device)
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = np.asarray(_to_numpy(current.predict(x)))
            dt = (time.perf_counter() - t0) * 1e3
            if pred.ndim == 0 or pred.shape[0] != 1:
                raise ValueError(f"predict must return shape (1,), got {pred.shape}")
            out_pred.append(float(pred.reshape(-1)[0]))
            out_ms.append(dt)
        out_rec.append(rid[p])
        out_k.append(win.k.to_numpy()[p])
        out_y.append(win.y.to_numpy()[p])
    return pd.DataFrame(dict(rec_id=np.concatenate(out_rec), k=np.concatenate(out_k),
                             y=np.concatenate(out_y), pred=np.asarray(out_pred),
                             ms=np.asarray(out_ms)))


def summarize(df: pd.DataFrame, seen: np.ndarray | None = None) -> dict:
    s = score(df.y.to_numpy(), df.pred.to_numpy(), df.rec_id.to_numpy(), seen=seen)
    s.update(ms_mean=float(df.ms.mean()), ms_p50=float(df.ms.median()),
             ms_p99=float(df.ms.quantile(0.99)), n_windows=len(df),
             finite=bool(np.isfinite(df.pred).all()),
             in_range=bool(((df.pred >= 0) & (df.pred <= 600)).all()))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission_dir")
    ap.add_argument("--split", default="test", help="test | train | all")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="optional parquet path for the predictions")
    ap.add_argument("--cut", type=float, default=0.0, help="U2: start every stream at this time (s, multiple of 5)")
    args = ap.parse_args()
    cut = round(args.cut / 5.0)
    assert cut * 5.0 == args.cut and cut >= 0, "--cut must be a non-negative multiple of 5 s"
    X, win, recs = load_cache()
    ids = recs.rec_id if args.split == "all" else recs.rec_id[recs.split == args.split]
    model = load_submission(args.submission_dir, args.device)
    t0 = time.time()
    df = replay(model, X, win, ids.to_numpy(), device=args.device, cut=cut)
    s = summarize(df)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    print(f"replay wall time {time.time() - t0:.1f} s")
    if args.out:
        df.to_parquet(args.out)


if __name__ == "__main__":
    main()
