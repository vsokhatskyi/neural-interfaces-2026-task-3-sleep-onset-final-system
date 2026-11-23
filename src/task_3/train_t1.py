"""Train and evaluate the T1 model (``task_3.model_t1``) on the frozen folds.

    python -m task_3.train_t1 --config configs/E02_t1_mlp.yaml --seed 0 --fold cv      # 5 folds
    python -m task_3.train_t1 --config configs/E02_t1_mlp.yaml --seed 0 --fold public  # 500 -> 40
    python -m task_3.train_t1 --config configs/E02_t1_mlp.yaml --seed 0 --fold all     # 540, to package

For every training set (the train role of a fold, the 500 public-train
recordings, or all 540):

1. inner ``GroupKFold`` by subject over the training recordings -> out-of-fold
   (OOF) class logits of the evidence model;
2. temperature per member: minimises the OOF negative log-likelihood;
3. ``alpha`` and ``lam``: grid search of the OOF W-bMAE (recording mean),
   decoded with the same ``accumulate``/``decide`` code as the stream;
4. final evidence model(s) on all training windows, packed with the prior
   (KDE of the training onsets), the class prior, the temperature, alpha and
   lam into a ``T1Net``.

Evaluation recordings never influence any choice. Outputs go to
``runs/<exp>/<tag>_s<seed>/``: ``config.yaml``, ``metrics.json``,
``oof.parquet`` (cv), ``log.txt`` and one model dir per training set
(``fold<f>/``, ``public/``, ``all/``: ``weights.pt`` + ``config.json``,
ready for ``task_3.package``), plus one row of ``runs/results.csv`` per
completed cv or public run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.model_selection import GroupKFold
from torch import nn

from task_3.cv import make_folds
from task_3.data import CACHE_DIR, ROOT, load_cache
from task_3.metric import score, window_weights
from task_3.model_t1 import (
    N_CLASSES,
    N_FEAT,
    T1Net,
    WindowFeatures,
    decode_padded,
    transform_features,
)

RUNS = Path(os.environ.get("T3_RUNS", ROOT / "runs"))     # T3_RUNS: another runs root (scripts/train.sh retrains)
RESULTS = RUNS / "results.csv"
RESULT_COLS = ["date", "exp", "tag", "model", "seeds", "cv_macro", "cv_sd", "seen", "unseen",
               "mae_bin0", "mae_bin1", "mae_bin2", "mae_bin3", "public_test", "fold_macros",
               "git_sha", "notes"]


# ---------------------------------------------------------------- data
def _window_features(X) -> np.ndarray:
    wf = WindowFeatures()
    out = np.empty((len(X), N_FEAT))
    with torch.no_grad():
        for s in range(0, len(X), 4096):
            out[s:s + 4096] = wf(torch.from_numpy(np.array(X[s:s + 4096]))).numpy()
    return out


def t1_features(cache_dir: Path = CACHE_DIR) -> np.ndarray:
    """(N, 137) float64 window features from ``model_t1.WindowFeatures`` (cached)."""
    path = Path(cache_dir) / "feat_t1v1.npy"
    if path.exists():
        return np.load(path)
    X, _, _ = load_cache(cache_dir)
    out = _window_features(X)
    np.save(path, out)
    return out


def t1_features_post(cache_dir: Path = CACHE_DIR) -> np.ndarray:
    """E15: (N_post, 137) features of the post-N2 training windows (``data.build_post_cache``), cached."""
    from task_3.data import load_post_cache
    path = Path(cache_dir) / "feat_t1v1_post.npy"
    if path.exists():
        return np.load(path)
    out = _window_features(load_post_cache(cache_dir)[0])
    np.save(path, out)
    return out


def to_class(y: np.ndarray) -> np.ndarray:
    from task_3.model_t1 import CLASS_EDGES
    return np.clip(np.searchsorted(np.asarray(CLASS_EDGES), y, side="right") - 1, 0, N_CLASSES - 1)


def log_prior(onsets: np.ndarray, grid: np.ndarray, bw: float, floor: float, kind: str = "kde",
              gamma: float = 1.0) -> np.ndarray:
    """Log prior over the onset grid: a Gaussian KDE of the training onsets.

    ``kind="epoch"`` (E06) puts the share of training onsets that lie on the 30-s grid
    (86% in the public data) on multiples of 30 s, with the KDE shape, and keeps the rest
    on the 5-s grid. ``gamma`` < 1 tempers (flattens) the prior (E06).
    """
    onsets = np.asarray(onsets, dtype=np.float64)
    h = np.exp(-0.5 * ((grid[:, None] - onsets[None]) / bw) ** 2).sum(1)
    if kind == "epoch":
        h = h / h.sum()
        p30 = float(np.mean(np.abs(onsets / 30 - np.round(onsets / 30)) < 1e-6))
        lattice = np.where((np.abs(grid / 30 - np.round(grid / 30)) < 1e-9) & (grid > 0), h, 0.0)
        h = p30 * lattice / lattice.sum() + (1 - p30) * h
    elif kind != "kde":
        raise ValueError(f"unknown prior kind {kind!r}")
    h = h / h.sum() + floor
    lp = np.log(h / h.sum())
    if gamma != 1.0:
        lp = gamma * lp
        lp = lp - np.logaddexp.reduce(lp)
    return lp


# ---------------------------------------------------------------- evidence models
class Standardizer:
    """Transform + z-score fitted on training windows (mirrors ``T1Net.standardize``)."""

    def __init__(self, f_train: np.ndarray, net: T1Net):
        self.net = net
        t = transform_features(torch.from_numpy(f_train), net.log_mask, net.slog_mask)
        self.mean = t.mean(0)
        self.std = t.std(0, correction=0).clamp_min(1e-6)

    def load_into(self, net: T1Net):
        net.feat_mean.copy_(self.mean)
        net.feat_std.copy_(self.std)

    def __call__(self, f: np.ndarray) -> torch.Tensor:
        self.load_into(self.net)
        return self.net.standardize(torch.from_numpy(f))


def train_mlp(Z: torch.Tensor, c: np.ndarray, seed: int, cfg: dict) -> nn.Sequential:
    mc, tc = cfg["model"], cfg["train"]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = nn.Sequential(nn.Linear(N_FEAT, mc["hidden"]), nn.ReLU(), nn.Dropout(mc["dropout"]),
                          nn.Linear(mc["hidden"], N_CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    n, bs = len(Z), tc["batch_size"]
    total = tc["epochs"] * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=total,
                                                pct_start=0.1)
    ct = torch.from_numpy(c).long()
    model.train()
    for _ in range(tc["epochs"]):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(model(Z[b]), ct[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()


def mlp_logits(model: nn.Sequential, Z: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(Z).double()


def fit_inv_temp(logits: torch.Tensor, c: np.ndarray) -> float:
    """1 / temperature minimising the NLL (log-spaced grid, then a finer one)."""
    ct = torch.from_numpy(c).long()

    def nll(it):
        return F.cross_entropy(logits * it, ct).item()

    grid = np.exp(np.linspace(np.log(0.2), np.log(5.0), 81))
    best = grid[int(np.argmin([nll(g) for g in grid]))]
    fine = best * np.exp(np.linspace(-0.05, 0.05, 41))
    return float(fine[int(np.argmin([nll(g) for g in fine]))])


def train_gbdt(f: np.ndarray, c: np.ndarray, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(learning_rate=0.1, max_iter=150, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0,
                                          random_state=seed).fit(f, c)


def gbdt_logits(m, f: np.ndarray) -> torch.Tensor:
    p = np.full((len(f), N_CLASSES), 1e-4)
    p[:, m.classes_] = m.predict_proba(f)
    return torch.from_numpy(np.log(p / p.sum(1, keepdims=True)))


# ---------------------------------------------------------------- decoding helpers
def pad_by_recording(values: torch.Tensor, rid: np.ndarray) -> tuple[torch.Tensor, list[np.ndarray]]:
    """Stack per-recording rows (stream order) into (R, N_max, ...) + row positions per recording."""
    starts = np.r_[0, np.flatnonzero(np.diff(rid) != 0) + 1, len(rid)]
    pos = [np.arange(a, b) for a, b in itertools.pairwise(starts)]
    n_max = max(len(p) for p in pos)
    out = torch.zeros(len(pos), n_max, *values.shape[1:], dtype=values.dtype)
    for r, p in enumerate(pos):
        out[r, :len(p)] = values[p]
    return out, pos


def unpad(pred: torch.Tensor, pos: list[np.ndarray], n: int) -> np.ndarray:
    """(..., R, N_max) -> (..., n) in the original row order."""
    out = np.empty((*pred.shape[:-2], n))
    for r, p in enumerate(pos):
        out[..., p] = pred[..., r, :len(p)].numpy()
    return out


def tune_alpha_lam(net: T1Net, logp: torch.Tensor, y: np.ndarray, rid: np.ndarray, cfg: dict,
                   priors: dict[float, np.ndarray], log=print) -> tuple[float, float, float, float, pd.DataFrame]:
    """Grid search of (gamma, lam, alpha) on the OOF W-bMAE; ``priors`` maps gamma -> log prior."""
    lp_pad, pos = pad_by_recording(logp, rid)
    w = window_weights(y, rid)
    n_rec = len(pos)
    alphas = torch.tensor(cfg["tune"]["alphas"], dtype=torch.float64)
    rows = []
    for gamma, lprior in priors.items():
        net.log_prior.copy_(torch.from_numpy(lprior))
        for lam in cfg["tune"]["lams"]:
            pred = unpad(decode_padded(net, lp_pad, alphas, torch.tensor(lam, dtype=torch.float64)),
                         pos, len(y))                                       # (A, n)
            s = (np.abs(pred - y[None]) * w[None]).sum(1) / n_rec
            rows += [dict(gamma=gamma, alpha=float(a), lam=lam, wbmae=float(v))
                     for a, v in zip(alphas, s, strict=True)]
    grid = pd.DataFrame(rows)
    best = grid.loc[grid.wbmae.idxmin()]
    piv = grid[grid.gamma == best.gamma].pivot(index="lam", columns="alpha", values="wbmae")
    per_gamma = grid.groupby("gamma").wbmae.min().round(3).to_dict()
    log(f"    tune: best gamma={best.gamma} alpha={best.alpha} lam={best.lam} inner OOF {best.wbmae:.3f} "
        f"(best per gamma {per_gamma})\n" + "\n".join("      " + ln for ln in piv.round(2).to_string().splitlines()))
    net.log_prior.copy_(torch.from_numpy(priors[float(best.gamma)]))
    return float(best.alpha), float(best.lam), float(best.gamma), float(best.wbmae), grid


# ---------------------------------------------------------------- one training set
def fit_t1(idx_tr: np.ndarray, Fe: np.ndarray, win: pd.DataFrame, recs: pd.DataFrame, cfg: dict,
           seed: int, log=print) -> tuple[T1Net, dict]:
    """Fit a T1 model on windows ``idx_tr`` (whole recordings, stream order)."""
    mc = cfg["model"]
    M = mc["n_members"] if cfg["evidence"] == "mlp" else 1
    y = win.y.to_numpy()[idx_tr]
    rid = win.rec_id.to_numpy()[idx_tr]
    subj = win.subject_id.to_numpy()[idx_tr]
    c = to_class(y)
    f = Fe[idx_tr]
    net = T1Net(n_members=M, hidden=mc["hidden"], t_max=mc["t_max"], zclip=mc["zclip"])
    grid = net.grid.numpy()

    # 1. inner OOF logits
    oof = torch.zeros(M, len(idx_tr), N_CLASSES, dtype=torch.float64)
    for j, (itr, iva) in enumerate(GroupKFold(n_splits=cfg["inner_folds"]).split(f, groups=subj)):
        if cfg["evidence"] == "mlp":
            st = Standardizer(f[itr], net)
            Ztr, Zva = st(f[itr]), st(f[iva])
            for m in range(M):
                mdl = train_mlp(Ztr, c[itr], seed * 1000 + 100 * j + m, cfg)
                oof[m, iva] = mlp_logits(mdl, Zva)
        else:
            oof[0, iva] = gbdt_logits(train_gbdt(f[itr], c[itr], seed), f[iva])
        log(f"    inner split {j}: {len(iva)} OOF windows")

    # 2. temperature per member, 3. alpha / lam on the OOF mean log-probability
    inv_t = [fit_inv_temp(oof[m], c) for m in range(M)]
    logp = torch.stack([torch.log_softmax(oof[m] * inv_t[m], -1) for m in range(M)]).mean(0)
    n2 = recs.set_index("rec_id").n2_onset.loc[np.unique(rid)].to_numpy()
    pc = cfg["prior"]
    priors = {float(g): log_prior(n2, grid, pc["bandwidth"], pc["floor"], pc.get("kind", "kde"), float(g))
              for g in cfg["tune"].get("gammas", [1.0])}
    pi = np.bincount(c, minlength=N_CLASSES) / len(c)
    net.log_pi.copy_(torch.from_numpy(np.log(pi + 1e-6)))
    nll_raw = float(np.mean([F.cross_entropy(oof[m], torch.from_numpy(c)).item() for m in range(M)]))
    nll_cal = float(np.mean([F.cross_entropy(oof[m] * inv_t[m], torch.from_numpy(c)).item()
                             for m in range(M)]))
    log(f"    temperature: 1/T = {np.round(inv_t, 3).tolist()}, OOF NLL {nll_raw:.4f} -> {nll_cal:.4f}")
    alpha, lam, gamma, inner, tune_grid = tune_alpha_lam(net, logp, y, rid, cfg, priors, log)
    net.alpha.fill_(alpha)
    net.lam.fill_(lam)
    net.inv_temp.copy_(torch.tensor(inv_t, dtype=torch.float32).reshape(M, 1, 1))

    # 4. final evidence model(s) on all training windows
    if cfg["evidence"] == "mlp":
        st = Standardizer(f, net)
        st.load_into(net)
        Z = net.standardize(torch.from_numpy(f))
        for m in range(M):
            mdl = train_mlp(Z, c, seed * 1000 + 900 + m, cfg)
            net.w1[m] = mdl[0].weight.detach().T
            net.b1[m, 0] = mdl[0].bias.detach()
            net.w2[m] = mdl[3].weight.detach().T
            net.b2[m, 0] = mdl[3].bias.detach()
        net.gbdt = None
    else:
        net.gbdt = train_gbdt(f, c, seed)
    info = dict(alpha=alpha, lam=lam, gamma=gamma, inner_oof_wbmae=inner, inv_temp=inv_t, oof_nll_raw=nll_raw,
                oof_nll_cal=nll_cal, n_train_recs=len(np.unique(rid)), n_train_windows=len(y),
                tune_grid=tune_grid.to_dict(orient="list"))
    net.oof_logp = logp      # inner-OOF evidence of the training windows (T2 stacking inputs)
    return net.eval(), info


def predict_t1(net: T1Net, idx: np.ndarray, Fe: np.ndarray, win: pd.DataFrame) -> np.ndarray:
    """Batch predictions for windows ``idx`` (whole recordings, stream order)."""
    rid = win.rec_id.to_numpy()[idx]
    with torch.no_grad():
        if getattr(net, "gbdt", None) is not None:
            logits = gbdt_logits(net.gbdt, Fe[idx]) * net.inv_temp[0, 0, 0].double()
            logp = torch.log_softmax(logits, -1)
        else:
            logp = net.evidence_from_z(net.standardize(torch.from_numpy(Fe[idx])))
        lp_pad, pos = pad_by_recording(logp, rid)
        pred = decode_padded(net, lp_pad, net.alpha.reshape(1))
    return unpad(pred, pos, len(idx))[0]


# ---------------------------------------------------------------- provenance / io
def git_sha() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "src", "configs"], cwd=ROOT) != 0
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):   # e.g. the GPU box copy has no .git
        return os.environ.get("T3_GIT_SHA", "unknown")


def save_model(net: T1Net, path: Path, prov: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if getattr(net, "gbdt", None) is not None:
        (path / "NOT_PACKAGEABLE").write_text("gbdt evidence: training-only comparison\n")
        return
    torch.save(net.state_dict(), path / "weights.pt")
    (path / "config.json").write_text(json.dumps({**net.config(), "provenance": prov}, indent=1))


def append_result(row: dict) -> None:
    RUNS.mkdir(exist_ok=True)
    new = not RESULTS.exists()
    df = pd.DataFrame([{k: row.get(k, "") for k in RESULT_COLS}])
    df.to_csv(RESULTS, mode="a", header=new, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", default="cv", help="cv | 0..4 | public | all | record")
    ap.add_argument("--notes", default="", help="record: free-text notes for runs/results.csv")
    ap.add_argument("--threads", type=int, default=4, help="torch threads (fixed for reproducibility)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    cfg = yaml.safe_load(Path(args.config).read_text())
    tag = f"{cfg['tag']}_s{args.seed}"
    out = RUNS / cfg["exp"] / tag
    out.mkdir(parents=True, exist_ok=True)
    logpath = out / f"log_{args.fold}.txt"
    logpath.write_text("")

    def log(msg):
        print(msg, flush=True)
        with open(logpath, "a") as fh:
            fh.write(msg + "\n")

    sha = git_sha()
    command = "uv run python -m task_3.train_t1 " + " ".join(sys.argv[1:])
    prov = dict(git_sha=sha, command=command, config=str(args.config), seed=args.seed, threads=args.threads,
                date=dt.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname())
    if args.fold != "record":   # cv owns config.yaml; other modes keep their own copy
        name = "config.yaml" if args.fold == "cv" else f"config_{args.fold}.yaml"
        (out / name).write_text(yaml.safe_dump({**cfg, "provenance": prov}, sort_keys=False))
    log(f"{tag} fold={args.fold} sha={sha}")

    if args.fold == "record":   # one results.csv row from metrics.json (+ metrics_public.json)
        m = json.loads((out / "metrics.json").read_text())
        mp = out / "metrics_public.json"
        pub = json.loads(mp.read_text())["public_test"] if mp.exists() else ""
        append_result(dict(date=dt.date.today().isoformat(), exp=cfg["exp"], tag=tag,
                           model=f"T1 {cfg['evidence']} evidence", seeds=str(args.seed),
                           cv_macro=round(m["cv_macro"], 3), cv_sd=round(m["cv_sd"], 3),
                           seen=round(m["seen"], 3), unseen=round(m["unseen"], 3),
                           **{f"mae_bin{b}": round(m[f"mae_bin{b}"], 2) for b in range(4)},
                           public_test=round(pub, 3) if pub != "" else "",
                           fold_macros=" ".join(f"{v:.2f}" for v in m["fold_macro"]),
                           git_sha=m["git_sha"][:12], notes=args.notes))
        log(f"appended {tag} to {RESULTS}")
        return

    _, win, recs = load_cache()
    Fe = t1_features()
    folds = make_folds(recs)
    rid_all = win.rec_id.to_numpy()
    t0 = time.time()

    if args.fold in ("public", "all"):
        if args.fold == "public":
            tr_recs = recs.rec_id[recs.split == "train"].to_numpy()
        else:
            tr_recs = recs.rec_id.to_numpy()
        idx_tr = np.flatnonzero(np.isin(rid_all, tr_recs))
        net, info = fit_t1(idx_tr, Fe, win, recs, cfg, args.seed, log)
        save_model(net, out / args.fold, {**prov, "train": args.fold, "n_train_recs": info["n_train_recs"]})
        test_recs = recs.rec_id[recs.split == "test"].to_numpy()
        idx_te = np.flatnonzero(np.isin(rid_all, test_recs))
        pred = predict_t1(net, idx_te, Fe, win)
        pdf = pd.DataFrame(dict(rec_id=rid_all[idx_te], k=win.k.to_numpy()[idx_te],
                                y=win.y.to_numpy()[idx_te], pred=pred))
        pdf.to_parquet(out / args.fold / "public_pred.parquet")
        s = score(pdf.y.to_numpy(), pdf.pred.to_numpy(), pdf.rec_id.to_numpy())
        info.pop("tune_grid")
        metrics = dict(info, public_test=s["wbmae_rec_mean"], public_bins=[s[f"mae_bin{b}"] for b in range(4)],
                       in_sample=args.fold == "all", wall_s=time.time() - t0)
        (out / f"metrics_{args.fold}.json").write_text(json.dumps(metrics, indent=1))
        log(f"public test ({'in-sample' if args.fold == 'all' else 'held out'}): W-bMAE {s['wbmae_rec_mean']:.3f} "
            f"bins {[round(s[f'mae_bin{b}'], 1) for b in range(4)]}  [{time.time() - t0:.0f}s]")
        return

    fold_list = range(5) if args.fold == "cv" else [int(args.fold)]
    rows, oofs = [], []
    for f in fold_list:
        role = win.rec_id.map(folds.set_index("rec_id")[f"fold{f}"]).to_numpy()
        idx_tr, idx_te = np.flatnonzero(role == "train"), np.flatnonzero(role != "train")
        log(f"fold {f}: {len(np.unique(rid_all[idx_tr]))} train recs, {len(np.unique(rid_all[idx_te]))} eval recs")
        net, info = fit_t1(idx_tr, Fe, win, recs, cfg, args.seed, log)
        save_model(net, out / f"fold{f}", {**prov, "train": f"fold{f}", "n_train_recs": info["n_train_recs"]})
        pred = predict_t1(net, idx_te, Fe, win)
        y = win.y.to_numpy()[idx_te]
        s = score(y, pred, rid_all[idx_te], seen=role[idx_te] == "seen")
        info.pop("tune_grid")
        rows.append(dict(fold=f, **info, **s))
        oofs.append(pd.DataFrame(dict(rec_id=rid_all[idx_te], k=win.k.to_numpy()[idx_te], y=y, pred=pred,
                                      fold=f, role=role[idx_te])))
        log(f"fold {f}: macro {s['macro']:.3f} (seen {s['seen']:.2f}, unseen {s['unseen']:.2f}) bins "
            f"{[round(s[f'mae_bin{b}'], 1) for b in range(4)]}  [{time.time() - t0:.0f}s]")
    d = pd.DataFrame(rows)
    oof = pd.concat(oofs, ignore_index=True)
    oof.to_parquet(out / ("oof.parquet" if args.fold == "cv" else f"oof_fold{args.fold}.parquet"))
    if args.fold != "cv":
        return
    metrics = dict(cv_macro=float(d.macro.mean()), cv_sd=float(d.macro.std()), seen=float(d.seen.mean()),
                   unseen=float(d.unseen.mean()), **{f"mae_bin{b}": float(d[f"mae_bin{b}"].mean()) for b in range(4)},
                   fold_macro=d.macro.round(4).tolist(), alpha=d.alpha.tolist(), lam=d.lam.tolist(),
                   gamma=d.gamma.tolist(),
                   inv_temp=d.inv_temp.tolist(), inner_oof_wbmae=d.inner_oof_wbmae.tolist(),
                   wall_s=time.time() - t0, git_sha=sha)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log(f"CV macro {metrics['cv_macro']:.3f} (sd {metrics['cv_sd']:.2f}) seen {metrics['seen']:.2f} "
        f"unseen {metrics['unseen']:.2f} bins {[round(metrics[f'mae_bin{b}'], 1) for b in range(4)]}")


if __name__ == "__main__":
    main()
