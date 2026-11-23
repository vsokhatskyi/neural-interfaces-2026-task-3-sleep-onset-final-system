"""E22: BOAS headband nights as extra *window-encoder* training data (external corpus, declared).

BOAS = The Bitbrain Open Access Sleep dataset, OpenNeuro ds005555 v1.1.3, licence CC0
(doi:10.18112/openneuro.ds005555.v1.1.3). 128 nights from 100 healthy adults, recorded at the same time
with a Micromed PSG and the Bitbrain IKON Sleep headband: HB_1 / HB_2 at about AF7 / AF8, both referenced
to M1 (left mastoid), 256 Hz. Stages: consensus of 3 human scorers on the PSG, 30-s epochs
(``stage_hum`` in ``*_psg_events.tsv``; the AI labels ``stage_ai`` are never used).

Only the headband's HB_1 / HB_2 before each night's first N2 epoch are used, and only to train the CNN
window encoder (``train_t2`` ``train.ext``): the sequence model, both heads and the decision prior see
Muse recordings only (E22 feasibility: the Muse models' evidence partly transfers to BOAS, their
calibration does not; ``analysis/e22_boas_zeroshot.py``).

Pseudo-Muse montage (Muse channels are X - Fpz): with s = (HB_1 + HB_2) / 2 and d = (HB_1 - HB_2) / 2,

    TP9 = TP10 = -alpha s,   AF7 = d + (1 - alpha) s,   AF8 = -d + (1 - alpha) s

so AF7 - AF8 = HB_1 - HB_2 exactly; alpha (Fpz - M1 = alpha s) = 1.4 matches Muse's median AF7 / AF8
window correlation (+0.10). The ear difference TP9 - TP10 does not exist in BOAS (0 here).

    python -m task_3.ext_boas build                    # cache/ext_boas_train (range reads, < 2 min)
    python -m task_3.ext_boas pretrain --config configs/E22_t2_rel_med_swa_init.yaml --seed 0 --device cuda

``build`` reads only the needed EDF records from OpenNeuro's public S3 mirror (HTTP range requests; a
local copy in ``$T3_BOAS_ROOT/hb`` is used when present) and writes ``hb.npy`` (N, 2, 640) float32 µV at
128 Hz, ``windows.parquet`` (night, y) and ``nights.parquet``; ``manifest.json`` records the SHA-256 of
``hb.npy`` for the audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from task_3.data import CACHE_DIR, CAP_S, WIN, WIN_S

BOAS_ROOT = Path(os.environ.get("T3_BOAS_ROOT", Path.home() / "data" / "external" / "boas_ds005555"))
S3 = "https://s3.amazonaws.com/openneuro.org/ds005555"
VERSION = "ds005555 v1.1.3 (CC0)"
TRAIN_DIR = Path(CACHE_DIR) / "ext_boas_train"
SR_IN, SR = 256, 128
PAD_S = 10.0                # resampling margin before each segment (dropped)
MAX_PRE_S = 1500.0          # longest pre-N2 stretch kept per night (the longest Muse n2_onset)
ALPHA = 1.4


# ---------------------------------------------------------------- data access
def _fetch(rel: str, dst: Path) -> Path:
    if not dst.exists() or dst.stat().st_size == 0:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(f"{S3}/{rel}", tmp)
        tmp.rename(dst)
    return dst


def _get(src: str | Path, a: int, b: int) -> bytes:
    """Bytes [a, b) of a local file or (HTTP range request) of an S3 object."""
    if isinstance(src, Path):
        with open(src, "rb") as f:
            f.seek(a)
            return f.read(b - a)
    req = urllib.request.Request(src, headers={"Range": f"bytes={a}-{b - 1}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            assert len(data) == b - a, (len(data), b - a)
            return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def read_edf_segment(src: str | Path, t0: float, t1: float, labels: tuple[str, ...]) -> tuple[np.ndarray, float]:
    """Physical values (len(labels), n) of the EDF data records covering [t0, t1) s, read without the rest of
    the file; returns (x, time of x[:, 0]). All requested signals must share one sampling rate."""
    h = _get(src, 0, 256)
    hdr_bytes, n_rec, rec_dur, ns = int(h[184:192]), int(h[236:244]), float(h[244:252]), int(h[252:256])
    H = _get(src, 256, hdr_bytes)

    def field(off: int, width: int) -> list[str]:
        return [H[off + i * width: off + (i + 1) * width].decode("ascii").strip() for i in range(ns)]
    o = 0
    lab = field(o, 16)
    o += ns * (16 + 80 + 8)
    pmin = np.array(field(o, 8), float)
    o += ns * 8
    pmax = np.array(field(o, 8), float)
    o += ns * 8
    dmin = np.array(field(o, 8), float)
    o += ns * 8
    dmax = np.array(field(o, 8), float)
    o += ns * (8 + 80)
    nsamp = np.array(field(o, 8), int)
    rec_len = int(nsamp.sum())                                      # int16 samples per record
    r0 = max(0, int(np.floor(t0 / rec_dur)))
    r1 = min(n_rec, int(np.ceil(t1 / rec_dur)))
    raw = np.frombuffer(_get(src, hdr_bytes + 2 * r0 * rec_len, hdr_bytes + 2 * r1 * rec_len), "<i2")
    raw = raw.reshape(r1 - r0, rec_len)
    offs = np.r_[0, np.cumsum(nsamp)]
    assert len({nsamp[lab.index(n)] for n in labels}) == 1
    out = []
    for name in labels:
        i = lab.index(name)
        d = raw[:, offs[i]:offs[i + 1]].reshape(-1).astype(np.float64)
        out.append((d - dmin[i]) * (pmax[i] - pmin[i]) / (dmax[i] - dmin[i]) + pmin[i])
    return np.stack(out), r0 * rec_dur


def segment(sub: str, t0: float, t1: float) -> np.ndarray:
    """HB_1, HB_2 (µV, 256 Hz) over [t0, t1) of one night: the local EDF if downloaded, else range reads."""
    local = BOAS_ROOT / "hb" / f"{sub}_task-Sleep_acq-headband_eeg.edf"
    src = local if local.exists() else f"{S3}/{sub}/eeg/{sub}_task-Sleep_acq-headband_eeg.edf"
    x, tx = read_edf_segment(src, t0, t1, ("HB_1", "HB_2"))
    a = int(round((t0 - tx) * SR_IN))
    n = int(round((t1 - t0) * SR_IN))
    x = x[:, a:a + n]
    assert x.shape[1] == n, (sub, x.shape)
    return x


def onsets() -> pd.DataFrame:
    """One row per BOAS night with an N2 epoch: first N2 (human consensus) and whether the pre-N2 part is
    clean (starts in W, only W / N1 before the first N2)."""
    parts = pd.read_csv(_fetch("participants.tsv", BOAS_ROOT / "participants.tsv"), sep="\t")
    rows = []
    for sub, pid in zip(parts.participant_id, parts.pid, strict=True):
        ev = pd.read_csv(_fetch(f"{sub}/eeg/{sub}_task-Sleep_acq-psg_events.tsv",
                                BOAS_ROOT / "events" / f"{sub}_psg_events.tsv"), sep="\t")
        st, on = ev.stage_hum.to_numpy(), ev.onset.to_numpy(float)
        n2 = np.flatnonzero(st == 2)
        if not len(n2):
            continue
        pre = st[:n2[0]]
        rows.append(dict(sub=sub, pid=int(pid), t_n2=float(on[n2[0]]),
                         clean=bool(np.isin(pre, [0, 1]).all() and st[0] == 0)))
    return pd.DataFrame(rows)


def build(out: Path = TRAIN_DIR, max_pre_s: float = MAX_PRE_S) -> None:
    """Every clean night's last ``max_pre_s`` seconds before its first N2 (all of it if shorter), tiled
    backwards from N2 in 5-s windows: the window ending ``5 j`` s before N2 has y = min(5 j, 600)."""
    on = onsets()
    on = on[on.clean].reset_index(drop=True)
    L = np.minimum(on.t_n2.to_numpy(), max_pre_s)
    n_win = np.floor(L / WIN_S + 1e-9).astype(int)
    t0 = on.t_n2.to_numpy() - n_win * WIN_S                       # first window's start
    pad = np.minimum(PAD_S, t0)
    jobs = list(zip(on["sub"], t0 - pad, on.t_n2, strict=True))
    with ThreadPoolExecutor(8) as ex:
        segs = list(ex.map(lambda j: segment(*j), jobs))
    hb, rows = [], []
    for i, (x, n, p) in enumerate(zip(segs, n_win, pad, strict=True)):
        x = resample_poly(x, 1, 2, axis=-1)[:, int(round(p * SR)):]
        x = x[:, :n * WIN].reshape(2, n, WIN).transpose(1, 0, 2)
        hb.append(x.astype(np.float32))
        k = np.arange(n)
        tau = WIN_S * (n - 1 - k)                                       # s from the window's end to N2
        rows.append(pd.DataFrame(dict(night=i, k=k, tau=tau, y=np.minimum(tau, CAP_S))))
    out.mkdir(parents=True, exist_ok=True)
    H = np.concatenate(hb)
    np.save(out / "hb.npy", H)
    win = pd.concat(rows, ignore_index=True)
    win.to_parquet(out / "windows.parquet")
    on.assign(n_windows=n_win, first_window_s=t0).to_parquet(out / "nights.parquet")
    sha = hashlib.sha256((out / "hb.npy").read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(dict(
        source=VERSION, channels=["HB_1", "HB_2"], stages="stage_hum", n_nights=len(on),
        n_people=int(on.pid.nunique()), n_windows=len(win), max_pre_s=max_pre_s, hb_sha256=sha), indent=1))
    print(f"{len(on)} nights ({on.pid.nunique()} people), {len(win)} windows -> {out}; hb.npy sha256 {sha[:16]}")


# ---------------------------------------------------------------- training data on the device
def pseudo_muse(hb: torch.Tensor, alpha: float = ALPHA) -> torch.Tensor:
    """(n, 2, L) HB_1, HB_2 -> (n, 4, L) TP9, AF7, AF8, TP10 (module docstring)."""
    s = (hb[:, 0] + hb[:, 1]) / 2
    d = (hb[:, 0] - hb[:, 1]) / 2
    return torch.stack([-alpha * s, d + (1 - alpha) * s, -d + (1 - alpha) * s, -alpha * s], 1)


class ExtWindows:
    """BOAS training windows on ``device``: raw HB (n, 2, 640), 17-class targets and night ids."""

    def __init__(self, device, alpha: float = ALPHA, cache: Path | None = None):
        from task_3.train_t1 import to_class
        cache = Path(cache) if cache is not None else TRAIN_DIR
        if not (cache / "hb.npy").exists():
            raise FileNotFoundError(f"{cache}/hb.npy missing: run python -m task_3.ext_boas build")
        win = pd.read_parquet(cache / "windows.parquet")
        self.hb = torch.from_numpy(np.load(cache / "hb.npy")).to(device)
        self.C = torch.from_numpy(to_class(win.y.to_numpy())).to(device)
        self.night = torch.from_numpy(win.night.to_numpy().copy()).to(device)
        self.tau = win.tau.to_numpy()
        self.n, self.alpha, self.device = len(win), float(alpha), device
        self.manifest = json.loads((cache / "manifest.json").read_text())
        self.w = None                   # sampling weights (None = uniform)

    def match_onsets(self, n2: np.ndarray) -> None:
        """Sample each window with the probability that a Muse-like crop contains it: P(onset >= tau + 5)
        over the given Muse onsets (the fold's training recordings), i.e. crop lengths drawn from their
        onset distribution, so the class mix follows Muse's instead of BOAS's later sleep onsets."""
        n2 = np.sort(np.asarray(n2, dtype=np.float64))
        surv = 1.0 - np.searchsorted(n2, self.tau + WIN_S - 1e-6, side="left") / len(n2)
        self.w = torch.from_numpy(surv)

    def batch(self, n: int, gen: torch.Generator, aug: dict, agen: torch.Generator,
              dgen: torch.Generator | None) -> tuple[torch.Tensor, torch.Tensor]:
        """``n`` random windows as pseudo-Muse (n, 4, 640) µV, augmented per night (``train_t2.augment``),
        and their classes."""
        from task_3.train_t2 import augment
        if self.w is None:
            idx = torch.randint(self.n, (n,), generator=gen)
        else:
            idx = torch.multinomial(self.w, n, replacement=True, generator=gen)
        idx = idx.to(self.device)
        x = pseudo_muse(self.hb[idx], self.alpha)
        if aug:
            _, rw = torch.unique(self.night[idx], return_inverse=True)
            x = augment(x, rw, int(rw.max()) + 1, aug, agen, dgen)
        return x, self.C[idx]


def ext_cfg(tc: dict) -> dict | None:
    """``train.ext`` with defaults, or None. Keys: ``mode`` mix | init, ``alpha``, ``batch`` (windows per
    step), ``beta`` (mix: weight of the BOAS aux CE relative to the Muse aux CE), ``init`` (path template,
    ``{seed}``), ``pretrain_epochs`` (init)."""
    ec = tc.get("ext")
    if not ec:
        return None
    ec = dict(alpha=ALPHA, batch=1024, beta=1.0, pretrain_epochs=30) | dict(ec)
    if ec["mode"] not in ("mix", "init"):
        raise ValueError(f"train.ext.mode {ec['mode']!r}: mix | init")
    if ec["mode"] == "init" and not ec.get("init"):
        raise ValueError("train.ext.mode init needs train.ext.init (a path template with {seed})")
    return ec


def pretrain(cfg: dict, seed: int, device, log=print) -> Path:
    """E22 (b): train ``WindowCNN`` (the config's ``model.cnn``) + a linear 17-class head on BOAS windows
    only, for ``train.ext.pretrain_epochs`` passes, with the config's augmentation, AdamW and fp16 autocast
    on CUDA; save {cnn, aux} state dicts to ``train.ext.init`` (``{seed}`` filled in). Fold-independent:
    BOAS holds no Muse recording."""
    from task_3.model_t1 import N_CLASSES
    from task_3.model_t2 import WindowCNN
    tc, ec = cfg["train"], ext_cfg(cfg["train"])
    path = Path(ec["init"].format(seed=seed))
    torch.manual_seed(seed)
    ext = ExtWindows(device, ec["alpha"])
    cnn = WindowCNN(**cfg["model"]["cnn"]).to(device)
    aux = torch.nn.Linear(cnn.emb, N_CLASSES).to(device)
    params = list(cnn.parameters()) + list(aux.parameters())
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    amp = bool(tc.get("amp", False)) and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    aug = {k: v for k, v in (tc.get("aug") or {}).items() if v}
    gen = torch.Generator().manual_seed(seed + 104729)
    agen = torch.Generator().manual_seed(seed + 130363)
    dgen = torch.Generator(device=device).manual_seed(seed + 130363) if aug.get("noise") else None
    steps = math.ceil(ext.n / ec["batch"])
    t0 = time.time()
    for epoch in range(int(ec["pretrain_epochs"])):
        cnn.train()
        tot = 0.0
        for _ in range(steps):
            x, c = ext.batch(ec["batch"], gen, aug, agen, dgen)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                e = cnn(x)
            loss = F.cross_entropy(aux(e.float()), c)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach())
        if epoch % 5 == 0 or epoch == ec["pretrain_epochs"] - 1:
            log(f"    E22 pretrain epoch {epoch:3d}: BOAS aux CE {tot / steps:.4f} ({time.time() - t0:.0f} s)")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(cnn=cnn.state_dict(), aux=aux.state_dict(), manifest=json.dumps(ext.manifest),
                    epochs=int(ec["pretrain_epochs"]), alpha=float(ec["alpha"])), path)
    log(f"    E22 pretrained CNN saved -> {path}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "pretrain"])
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    else:
        import yaml
        pretrain(yaml.safe_load(Path(a.config).read_text()), a.seed, a.device)


if __name__ == "__main__":
    main()
