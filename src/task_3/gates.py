"""Submission gates 1, 2, 4 and 5 (CLAUDE.md "Submission gates").

Gate 3 is ``scripts/official_replay.sh`` (organisers' benchopt in the worker
image) and gate 5's GPU half is ``scripts/gpu_timing.sh``; both write logs
that ``REPORT.md`` quotes. Gate 6 is the provenance (git sha + command) in
the model's ``config.json``.

    python -m task_3.gates submissions/S1 [--batch runs/E02/<tag>/all/public_pred.parquet]
                                          [--cv-run runs/E02/<tag>]

Gate 2c (since the Nov 16 sealed update): ``--batch-cut 300=<parquet> 600=<parquet>`` streams the public
test without its first 300 / 600 s (``task_3.stream.replay(cut=...)``) and compares with the batch twin on the
same cut streams.

Everything runs on the *extracted ZIP* (``submissions/<SID>.zip``), not on
the folder it was built from, so the gates test exactly what gets uploaded.
Results go to ``submissions/<SID>/gates.json``.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from task_3.data import WIN, load_cache
from task_3.metric import binned_mae, score
from task_3.package import FILES, check_source, package, sha256
from task_3.stream import fresh_model, load_submission, replay, summarize

N_EXTRAPOLATE = 100_000          # windows (reported)
MS_BUDGET = 10.0                 # ms per call on the GPU (human decision 2026-11-15 for E19 b; was 5 ms)
SEALED_S_PER_MS = 953.77 / 6.216  # sealed seconds per ms/call (2080): S6 took 954 s at 6.216 ms/call, 16% above S3 (554 s at ~4.2)
BUDGET_MIN = 30.0                # sealed estimate limit (the platform's is 60 min); 10 ms/call ~ 22 min


# ---------------------------------------------------------------- gate 1
def gate1_static(zpath: Path, unz: Path) -> dict:
    out = dict(zip=str(zpath), zip_sha256=sha256(zpath))
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
    out["zip_members"] = names
    out["flat"] = all("/" not in n for n in names)
    out["exact_members"] = sorted(names) == sorted(FILES)
    src = (unz / "submission.py").read_text()
    out["import_problems"] = check_source(src)
    sd = torch.load(unz / "weights.pt", map_location="cpu", weights_only=True)
    out["weights_only_load"] = True
    out["state_dict_tensors"] = all(isinstance(v, torch.Tensor) for v in sd.values())
    out["n_params_and_buffers"] = int(sum(v.numel() for v in sd.values()))
    out["config"] = json.loads((unz / "config.json").read_text())
    out["pass"] = bool(out["flat"] and out["exact_members"] and not out["import_problems"]
                       and out["state_dict_tensors"])
    return out


# ---------------------------------------------------------------- gate 2
def gate2_parity(stream_df: pd.DataFrame, batch_df: pd.DataFrame, tol: float = 0.05) -> dict:
    m = stream_df.merge(batch_df[["rec_id", "k", "pred"]], on=["rec_id", "k"],
                        suffixes=("", "_batch"), validate="one_to_one")
    if len(m) != len(stream_df) or len(m) != len(batch_df):
        raise ValueError(f"window sets differ: stream {len(stream_df)}, batch {len(batch_df)}, merged {len(m)}")
    d = np.abs(m.pred - m.pred_batch)
    s_stream = score(m.y.to_numpy(), m.pred.to_numpy(), m.rec_id.to_numpy())["wbmae_rec_mean"]
    s_batch = score(m.y.to_numpy(), m.pred_batch.to_numpy(), m.rec_id.to_numpy())["wbmae_rec_mean"]
    return dict(n_windows=len(m), max_abs_diff=float(d.max()), n_diff_gt_1e3=int((d > 1e-3).sum()),
                score_stream=float(s_stream), score_batch=float(s_batch),
                abs_score_diff=float(abs(s_stream - s_batch)), tol=tol,
                **{"pass": bool(abs(s_stream - s_batch) <= tol)})


def _stream_fold(run_dir: Path, f: int, rec_ids: np.ndarray, device: str, threads: int | None) -> pd.DataFrame:
    """Package fold ``f``'s model of ``run_dir`` and stream ``rec_ids`` through its ``submission.py``."""
    if threads:
        torch.set_num_threads(threads)
    X, win, _ = load_cache()
    with tempfile.TemporaryDirectory() as tmp:
        zpath = package(run_dir / f"fold{f}", f"fold{f}", root=tmp)
        unz = Path(tmp) / f"unz{f}"
        with zipfile.ZipFile(zpath) as z:
            z.extractall(unz)
        return replay(load_submission(unz, device), X, win, rec_ids, device=device).assign(fold=f)


def gate2_cv(run_dir: Path, device: str = "cpu", tol: float = 0.05, jobs: int = 1) -> dict:
    """Package every fold model of a cv run, stream its evaluation recordings through the
    generated ``submission.py`` and compare the CV macro with the batch OOF (``oof.parquet``).
    ``jobs`` > 1 streams the folds in parallel processes (CPU; latency numbers are then contended)."""
    run_dir = Path(run_dir)
    oof = pd.read_parquet(run_dir / "oof.parquet")
    folds = sorted(oof.fold.unique())
    args = [(run_dir, int(f), oof[oof.fold == f].rec_id.unique(), device) for f in folds]
    if jobs > 1:
        import concurrent.futures as cf
        import multiprocessing as mp
        threads = max(1, (torch.get_num_threads() or 1) // jobs)
        with cf.ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as ex:
            parts = list(ex.map(_stream_fold, *zip(*args, strict=True), [threads] * len(args)))
    else:
        parts = [_stream_fold(*a, None) for a in args]
    st = pd.concat(parts, ignore_index=True)
    m = st.merge(oof, on=["rec_id", "k", "fold"], suffixes=("", "_batch"), validate="one_to_one")
    if len(m) != len(oof):
        raise ValueError(f"stream covers {len(m)} of {len(oof)} OOF windows")
    per_fold = []
    for f, g in m.groupby("fold"):
        seen = (g.role == "seen").to_numpy()
        a = score(g.y.to_numpy(), g.pred.to_numpy(), g.rec_id.to_numpy(), seen=seen)["macro"]
        b = score(g.y.to_numpy(), g.pred_batch.to_numpy(), g.rec_id.to_numpy(), seen=seen)["macro"]
        per_fold.append((float(a), float(b)))
    cs, cb = np.mean([a for a, _ in per_fold]), np.mean([b for _, b in per_fold])
    d = np.abs(m.pred - m.pred_batch)
    return dict(run=str(run_dir), n_windows=len(m), cv_macro_stream=float(cs), cv_macro_batch=float(cb),
                abs_diff=float(abs(cs - cb)), fold_macros=per_fold, max_abs_pred_diff=float(d.max()),
                n_pred_diff_gt_1e3=int((d > 1e-3).sum()), ms_mean=float(st.ms.mean()), tol=tol,
                **{"pass": bool(abs(cs - cb) <= tol)})


# ---------------------------------------------------------------- gate 4
def _stream_arr(model, xs: np.ndarray, device: str) -> np.ndarray:
    m = fresh_model(model)
    out = []
    for x in xs:
        p = m.predict(torch.from_numpy(np.array(x[None], dtype=np.float32)).to(device))
        out.append(float(np.asarray(p.detach().cpu().numpy() if isinstance(p, torch.Tensor) else p)
                         .reshape(-1)[0]))
    return np.asarray(out)


def gate4_probes(model, X, win, recs, device: str = "cpu") -> dict:
    test = recs[recs.split == "test"]
    r = int(test.loc[test.n_windows.idxmax(), "rec_id"])
    pos = np.flatnonzero(win.rec_id.to_numpy() == r)
    xs = np.array(X[pos], dtype=np.float32)
    y = win.y.to_numpy()[pos]
    base = _stream_arr(model, xs, device)
    res = {"_base": dict(rec_id=r, n_windows=len(xs), wbmae=binned_mae(y, base))}

    def probe(name, arr, yy=None, ref=None):
        p = _stream_arr(model, arr, device)
        row = dict(n=len(p), finite=bool(np.isfinite(p).all()),
                   in_range=bool(((p >= 0) & (p <= 600)).all()) if np.isfinite(p).all() else False,
                   min=float(np.nanmin(p)) if len(p) else None, max=float(np.nanmax(p)) if len(p) else None)
        if yy is not None and row["finite"]:
            row["wbmae"] = float(binned_mae(yy, p))
        if ref is not None and row["finite"]:
            row["max_abs_change"] = float(np.abs(p - ref[:len(p)]).max())
        row["pass"] = row["finite"] and row["in_range"]
        res[name] = row
        return p

    for c, cn in enumerate(("TP9", "AF7", "AF8", "TP10")):
        z = xs.copy(); z[:, c] = 0.0
        probe(f"zero_{cn}", z, y, base)
    for dc in (2000.0, -2000.0):
        probe(f"dc_{dc:+.0f}_all", xs + dc, y, base)
        z = xs.copy(); z[:, 1] += dc
        probe(f"dc_{dc:+.0f}_AF7", z, y, base)
    z = xs.copy(); z[10] = np.nan
    pn = probe("nan_window_10", z, y)
    if np.isfinite(pn).all():   # how fast the state forgets the corrupted window
        res["nan_window_10"]["max_abs_change_from_k20"] = float(np.abs(pn[20:] - base[20:]).max())
    z = xs.copy(); z[10:12, 1, : WIN // 2] = np.nan
    probe("nan_partial", z, y)
    z = xs.copy(); z[15, 2] = np.inf; z[16, 3] = -np.inf
    probe("inf_samples", z, y)
    z = np.full((5, 4, WIN), np.nan, dtype=np.float32)
    probe("all_nan_5win", z)
    probe("flat_zero", np.zeros_like(xs))
    probe("amplitude_x50", xs * 50.0, y, base)
    probe("one_window", xs[:1])
    # 30-min recording: this one, then windows of other test recordings, 360 in all
    others = np.flatnonzero(win.rec_id.isin(test.rec_id[test.rec_id != r]).to_numpy())
    long = np.concatenate([xs, np.array(X[others[: 360 - len(xs)]], dtype=np.float32)])[:360]
    probe("thirty_min_360win", long)
    probe("one_hour_720win", np.concatenate([long, long]))
    # isolation: a copy that already streamed another recording must not affect the next one
    m0 = fresh_model(model)
    for x in long[:50]:
        m0.predict(torch.from_numpy(np.array(x[None], dtype=np.float32)).to(device))
    again = _stream_arr(model, xs, device)
    res["state_isolation"] = dict(max_abs_diff=float(np.abs(again - base).max()),
                                  **{"pass": bool(np.abs(again - base).max() == 0.0)})
    res["pass"] = all(v.get("pass", True) for k, v in res.items() if not k.startswith("_"))
    return res


# ---------------------------------------------------------------- gate 5
def gate5_timing(stream_df: pd.DataFrame, device: str) -> dict:
    """Judged on a GPU (the sealed run is on an A100; ``scripts/gpu_timing.sh`` streams on the 2080):
    mean ms/call <= ``MS_BUDGET`` and the sealed estimate (scaled from S6) <= ``BUDGET_MIN``. A CPU run is
    reported for information (the E19 b context encoder is FLOP-bound on CPU, launch-bound on a GPU)."""
    ms = stream_df.ms.to_numpy()
    total_min = ms.mean() * N_EXTRAPOLATE / 1e3 / 60
    sealed_min = ms.mean() * SEALED_S_PER_MS / 60
    gpu = str(device).startswith("cuda")
    ok = bool(ms.mean() <= MS_BUDGET and sealed_min <= BUDGET_MIN) if gpu else True
    return dict(device=device, n_calls=len(ms), ms_mean=float(ms.mean()), ms_p50=float(np.median(ms)),
                ms_p99=float(np.quantile(ms, 0.99)), ms_max=float(ms.max()),
                extrapolated_min_100k=float(total_min), sealed_estimate_min=float(sealed_min),
                ms_budget=MS_BUDGET, budget_min=BUDGET_MIN, informational=not gpu, **{"pass": ok})


def run_all(sub_dir: Path, batch: Path | None, device: str = "cpu", batch_cut: dict | None = None) -> dict:
    sub_dir = Path(sub_dir)
    zpath = sub_dir.parent / f"{sub_dir.name}.zip"
    X, win, recs = load_cache()
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        unz = Path(tmp)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(unz)
        out["gate1"] = gate1_static(zpath, unz)
        model = load_submission(unz, device)
        t0 = time.time()
        test_ids = recs.rec_id[recs.split == "test"].to_numpy()
        df = replay(model, X, win, test_ids, device=device)
        out["public_test_stream"] = {k: v for k, v in summarize(df).items()}
        out["public_test_stream"]["wall_s"] = time.time() - t0
        df.to_parquet(sub_dir / f"stream_public_{device}.parquet")
        if batch is not None:
            out["gate2_public"] = gate2_parity(df, pd.read_parquet(batch))
        for cut, path in (batch_cut or {}).items():     # gate 2c: streams without their first ``cut`` seconds
            dc = replay(model, X, win, test_ids, device=device, cut=cut // 5)
            dc.to_parquet(sub_dir / f"stream_public_cut{cut}_{device}.parquet")
            out[f"gate2_public_cut{cut}"] = dict(gate2_parity(dc, pd.read_parquet(path)), cut_s=cut,
                                                 n_rec=int(dc.rec_id.nunique()))
        out["gate4"] = gate4_probes(model, X, win, recs, device)
        out[f"gate5_{device}"] = gate5_timing(df, device)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sub_dir")
    ap.add_argument("--batch", default=None, help="parquet of batch predictions on the public test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cv-run", default=None, help="run dir whose fold models are stream-checked (gate 2)")
    ap.add_argument("--only-cv", action="store_true", help="run only the cv parity check")
    ap.add_argument("--jobs", type=int, default=1, help="gate 2 cv: folds streamed in parallel processes")
    ap.add_argument("--batch-cut", nargs="*", default=[], metavar="S=PARQUET",
                    help="gate 2c: batch predictions on the public test without its first S seconds "
                         "(ensemble_t2: all/public_pred_cut<S>.parquet)")
    args = ap.parse_args()
    batch_cut = {int(v.split("=", 1)[0]): Path(v.split("=", 1)[1]) for v in args.batch_cut}
    out = {} if args.only_cv else run_all(Path(args.sub_dir), Path(args.batch) if args.batch else None,
                                          args.device, batch_cut)
    if args.cv_run:
        out["gate2_cv"] = gate2_cv(Path(args.cv_run), args.device, jobs=args.jobs)
    path = Path(args.sub_dir) / "gates.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(out)
    path.write_text(json.dumps(old, indent=1, default=str))
    for k, v in out.items():
        if isinstance(v, dict) and "pass" in v:
            print(f"{k:<22} {'PASS' if v['pass'] else 'FAIL'}")
    print(json.dumps({k: v for k, v in out.items() if k != "gate4"}, indent=1, default=str)[:3000])
    if "gate4" in out:
        print("gate4:", {k: (v.get("pass"), v.get("wbmae")) for k, v in out["gate4"].items()
                         if isinstance(v, dict)})


if __name__ == "__main__":
    main()
