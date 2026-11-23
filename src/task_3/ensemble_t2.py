"""E11: assemble T2 runs (any mix of recipes) into a head-B ensemble decoded on a pool (``T2Ensemble``).

    python -m task_3.ensemble_t2 --runs runs/E05/t2_rel_med_s{0,1,2} runs/E15/t2_post_aux_s{0,1,2} \\
        runs/E07/t2_phys_emg_s{0,1,2} --pool log --out runs/E11/t2_ens9_log

For every training set present in all runs (``fold0``..``fold4``, ``public``, ``all``), the runs' head-B
snapshots (``weights_b.pt``) go into one ``T2Ensemble`` with that split's shared standardization and
prior (``norm.pt``; asserted identical across the runs) and the union of the E07 physiology
standardizations: ``<out>/<split>/weights.pt`` + ``config.json`` (input of ``task_3.package``).

``--mixed-prior`` (U11, the range-mixed pool): the runs may store different decision priors, which members
trained on different ranges of cuts (``train.trim``) do, since the prior is the onset time from the first
delivered window under the member's own draw. The pool then decides with the **first** run's prior; the
standardization must still be identical. The prior only spreads a class's mass over the onset times inside
the class, and on cut streams the priors of the cut ranges 0-5 ... 0-20 min decide within +-0.011 of each
other (U7).
The batch twin (``ensemble_predict``: unfused members, the reference for the fused stream) writes

* ``oof.parquet`` + ``metrics.json``: the fold ensembles' CV out-of-fold predictions (gate 2a);
* ``metrics_public.json`` + ``public/public_pred.parquet``: the ``public`` ensemble on the 40
  public-test recordings (held out);
* ``all/public_pred.parquet`` + ``metrics_all.json``: the ``all`` ensemble on the public test (gate 2b,
  in-sample);
* ``<public|all>/public_pred_cut<S>.parquet`` (S in ``CUTS_S``): the same on the public test with the first
  S seconds of every recording removed (the Nov 16 sealed evaluation cuts the opening minutes): the stream
  restarts at the first kept window. Gate 2c compares the packaged stream with it (``task_3.gates --batch-cut``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from task_3.cv import make_folds
from task_3.data import load_cache
from task_3.metric import score
from task_3.model_t1 import N_FEAT
from task_3.model_t2 import N_PHASE, T2Ensemble, ensemble_predict, physio_names
from task_3.train_t1 import git_sha, t1_features
from task_3.train_t2 import Seqs

SPLITS = ("fold0", "fold1", "fold2", "fold3", "fold4", "public", "all")
CUTS_S = (300, 600)     # U4 gate 2c: the public test streamed without its first 5 / 10 min (batch twin)


def member_cfg(run: Path, split: str = "fold0") -> dict:
    """The member's model config. A run that trained only ``public`` / ``all`` (``scripts/train.sh``: the audit's
    retrain from scratch) has no ``config.yaml``, which the ``cv`` run writes: read that split's config then."""
    path = run / "config.yaml"
    if not path.exists():
        path = run / f"config_{split}.yaml"
    cfg = yaml.safe_load(path.read_text())
    assert not cfg.get("t1_summary"), f"{run}: T1-summary inputs are not supported in an ensemble"
    if cfg["train"].get("ce_w"):        # N5: its decode needs ce_w_correction, which T2Ensemble does not apply yet
        raise NotImplementedError(f"{run}: train.ce_w (N5) members need the serving correction (not built)")
    mc = cfg["model"]
    return {k: v for k, v in dict(proj=mc["proj"], hidden=mc["hidden"], n_extra=2 + N_PHASE, cnn=mc.get("cnn"),
                                  rel=mc.get("rel"), phys=mc.get("phys"), rel2=mc.get("rel2"),
                                  seq=mc.get("seq"), ctx=mc.get("ctx"), tfe=mc.get("tfe")).items()
            if v is not None}


def members_label(run_dirs: list[Path]) -> str:
    """E.g. ``E05 t2_rel_med x3, E15 t2_post_aux x3``."""
    groups: dict[str, int] = {}
    for r in run_dirs:
        key = f"{r.parent.name} {r.name.rsplit('_s', 1)[0]}"
        groups[key] = groups.get(key, 0) + 1
    return ", ".join(f"{k} x{n}" for k, n in groups.items())


def shared_norm(norms: list[dict], mixed_prior: bool = False) -> dict:
    """The standardization and decision prior the pool serves with: the first run's, after asserting that
    every run stores the same ones (they depend on the training split only). With ``mixed_prior`` the priors
    may differ (members trained on different cut ranges) and the first run's decides."""
    keys = ("feat_mean", "feat_std") if mixed_prior else ("feat_mean", "feat_std", "log_prior")
    for n in norms[1:]:
        assert all(torch.equal(n[k], norms[0][k]) for k in keys), "norm differs"
        assert n["log_prior"].shape == norms[0]["log_prior"].shape, "prior grid differs"
    return norms[0]


def build(run_dirs: list[Path], split: str, pool: str, mixed_prior: bool = False) -> T2Ensemble:
    members = [member_cfg(r, split) for r in run_dirs]
    ens = T2Ensemble(members, pool=pool)
    norms = [torch.load(r / split / "norm.pt", map_location="cpu", weights_only=True) for r in run_dirs]
    shared_norm(norms, mixed_prior)
    ens.engine.feat_mean.copy_(norms[0]["feat_mean"])
    ens.engine.feat_std.copy_(norms[0]["feat_std"])
    ens.engine.log_prior.copy_(norms[0]["log_prior"])
    if ens.inp.phys is not None:    # E07: union of the members' physiology columns, by name
        names = physio_names(ens.inp.phys.groups)
        mean = torch.full((len(names),), float("nan"), dtype=torch.float64)
        std = mean.clone()
        for m, n in zip(members, norms, strict=True):
            if not m.get("phys"):
                continue
            for j, nm in enumerate(physio_names(m["phys"]["groups"])):
                i = names.index(nm)
                assert torch.isnan(mean[i]) or torch.isclose(mean[i], n["phys_mean"][j].double()), nm
                mean[i], std[i] = n["phys_mean"][j], n["phys_std"][j]
        assert not torch.isnan(mean).any()
        ens.inp.phys.mean.copy_(mean)
        ens.inp.phys.std.copy_(std)
    for net, r in zip(ens.nets, run_dirs, strict=True):
        net.load_state_dict(torch.load(r / split / "weights_b.pt", map_location="cpu", weights_only=True))
    return ens.eval()


def batch_predict(ens: T2Ensemble, idx: np.ndarray, Fe: np.ndarray, win: pd.DataFrame, X) -> np.ndarray:
    """Batch-twin predictions for windows ``idx`` (whole recordings, stream order)."""
    z_all = torch.zeros(len(Fe), N_FEAT)
    z_all[idx] = ens.engine.standardize(torch.from_numpy(Fe[idx]))
    sq = Seqs(idx, z_all, None, win, "cpu")
    xs = torch.from_numpy(np.array(X[idx], dtype=np.float32))
    return sq.flat(ensemble_predict(ens, sq.Z, sq.E, xs, sq.M))


def seed_provenance(run_dirs: list[Path], split: str) -> list[dict]:
    name = "config.yaml" if split.startswith("fold") else f"config_{split}.yaml"
    out = []
    for r in run_dirs:
        p = yaml.safe_load((r / name).read_text())["provenance"]
        out.append({"run": str(r), **{k: p[k] for k in ("git_sha", "command", "seed", "gpu", "date") if k in p}})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pool", default="log", choices=("log", "dec"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--splits", nargs="*", default=None, help="subset of fold0..fold4 public all (default: every split present)")
    ap.add_argument("--mixed-prior", action="store_true",
                    help="the runs may store different decision priors (cut ranges); the first run's decides")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    run_dirs = [Path(r) for r in args.runs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sha = git_sha()
    command = "uv run python -m task_3.ensemble_t2 " + " ".join(sys.argv[1:])
    X, win, recs = load_cache()
    Fe = t1_features()
    rid = win.rec_id.to_numpy()
    folds = make_folds(recs)
    test_idx = np.flatnonzero(np.isin(rid, recs.rec_id[recs.split == "test"].to_numpy()))
    splits = [s for s in SPLITS if all((r / s / "weights_b.pt").exists() for r in run_dirs)
              and (args.splits is None or s in args.splits)]
    oofs = []
    for split in splits:
        ens = build(run_dirs, split, args.pool, args.mixed_prior)
        d = out / split
        d.mkdir(exist_ok=True)
        torch.save(ens.state_dict(), d / "weights.pt")
        prov = dict(git_sha=sha, command=command, date=dt.datetime.now().isoformat(timespec="seconds"),
                    train=split, members=seed_provenance(run_dirs, split))
        if args.mixed_prior:
            prov["prior_run"] = str(run_dirs[0])
        (d / "config.json").write_text(json.dumps({**ens.config(), "provenance": prov}, indent=1))
        if split.startswith("fold"):
            f = int(split[-1])
            role = win.rec_id.map(folds.set_index("rec_id")[f"fold{f}"]).to_numpy()
            idx = np.flatnonzero(role != "train")
            pred = batch_predict(ens, idx, Fe, win, X)
            oofs.append(pd.DataFrame(dict(rec_id=rid[idx], k=win.k.to_numpy()[idx], y=win.y.to_numpy()[idx],
                                          fold=f, role=role[idx], pred=pred)))
            g = oofs[-1]
            s = score(g.y.values, g.pred.values, g.rec_id.values, seen=(g.role == "seen").values)
            print(f"{split}: ensemble of {len(run_dirs)} members, macro {s['macro']:.3f}", flush=True)
        else:
            pred = batch_predict(ens, test_idx, Fe, win, X)
            pdf = pd.DataFrame(dict(rec_id=rid[test_idx], k=win.k.to_numpy()[test_idx],
                                    y=win.y.to_numpy()[test_idx], pred=pred))
            pdf.to_parquet(d / "public_pred.parquet")
            s = score(pdf.y.values, pdf.pred.values, pdf.rec_id.values)
            m = dict(public_test=s["wbmae_rec_mean"], public_bins=[s[f"mae_bin{b}"] for b in range(4)],
                     in_sample=split == "all", git_sha=sha)
            for c in CUTS_S:        # gate 2c: the batch twin on cut streams
                ci = test_idx[win.k.to_numpy()[test_idx] >= c // 5]
                cdf = pd.DataFrame(dict(rec_id=rid[ci], k=win.k.to_numpy()[ci], y=win.y.to_numpy()[ci],
                                        pred=batch_predict(ens, ci, Fe, win, X)))
                cdf.to_parquet(d / f"public_pred_cut{c}.parquet")
                cs = score(cdf.y.values, cdf.pred.values, cdf.rec_id.values)
                m[f"public_test_cut{c}"] = cs["wbmae_rec_mean"]
                m[f"public_test_cut{c}_n_rec"] = cs["n_rec"]
            (out / f"metrics_{split}.json").write_text(json.dumps(m, indent=1))
            print(f"{split}: public test ({'in-sample' if split == 'all' else 'held out'}) {s['wbmae_rec_mean']:.3f}"
                  + "".join(f", cut {c} s {m[f'public_test_cut{c}']:.3f}" for c in CUTS_S), flush=True)
    if len(oofs) == 5:
        ens_oof = pd.concat(oofs, ignore_index=True)
        ens_oof.to_parquet(out / "oof.parquet")
        rows = []
        for f, g in ens_oof.groupby("fold"):
            s = score(g.y.values, g.pred.values, g.rec_id.values, seen=(g.role == "seen").values)
            rows.append(dict(fold=f, **s))
        d = pd.DataFrame(rows)
        metrics = dict(cv_macro=float(d.macro.mean()), cv_sd=float(d.macro.std()), seen=float(d.seen.mean()),
                       unseen=float(d.unseen.mean()), **{f"mae_bin{b}": float(d[f"mae_bin{b}"].mean()) for b in range(4)},
                       fold_macro=d.macro.round(4).tolist(), n_members=len(run_dirs), pool=args.pool, git_sha=sha,
                       seeds_label=f"{len(run_dirs)}-member head-B ensemble ({members_label(run_dirs)}; "
                                   f"{'geometric pool' if args.pool == 'log' else 'mean of decisions'})")
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
        print(f"ensemble CV macro {metrics['cv_macro']:.3f} (sd {metrics['cv_sd']:.2f}) seen {metrics['seen']:.2f} "
              f"unseen {metrics['unseen']:.2f} bins {[round(metrics[f'mae_bin{b}'], 1) for b in range(4)]}")
    (out / "config.yaml").write_text(yaml.safe_dump(dict(
        recipe=f"head-B snapshots of {len(run_dirs)} runs, one exact decision on the "
               + ("geometric pool (mean log-probability)" if args.pool == "log" else "mean of the members' decisions"),
        runs=[str(r) for r in run_dirs], splits=[s for s in SPLITS if (out / s / "weights.pt").exists()],
        **(dict(prior_run=str(run_dirs[0])) if args.mixed_prior else {}),
        provenance=dict(git_sha=sha, command=command)), sort_keys=False))


if __name__ == "__main__":
    main()
