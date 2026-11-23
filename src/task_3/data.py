"""Muse sleep-onset data: BIDS index, exact harness windows, on-disk cache.

Mirrors the sealed/warm-up evaluation input exactly (NeuralBench 0.4.0
``eeg/_sleep_onset_stream`` + ``Interaxon2026Muse``):

* native 128 Hz, channels TP9, AF7, AF8, TP10, **no filtering, no scaling,
  no clipping**, microvolts (= BrainVision float32 value x 0.1);
* windows of 5 s (640 samples) tiling ``[0, n2_onset)`` with stride 5 s,
  incomplete last window dropped -> ``floor(n2_onset / 5)`` windows;
* target of window k = ``clip(n2_onset - 5 (k + 1), 0, 600)``.

Only pre-N2 samples are cached: everything after N2 (always exactly 300 s in
the public release) is never a model input. Recording duration, n2_onset and
the QC columns are labels/leaks and must never become features. The one
exception is E15's separate post-N2 cache (``build_post_cache``): extra
*training* windows labelled "at or after onset", never evaluated and never
seen at inference (the stream stops at the first N2).

    python -m task_3.data            # build cache/ (about 1 min, 830 MB)
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BIDS_ROOT = Path(os.environ.get("T3_BIDS_ROOT", "/home/tcs/data/phases/3/nm000287_v1.0.0"))
CACHE_DIR = Path(os.environ.get("T3_CACHE", ROOT / "cache"))

SFREQ = 128
WIN_S = 5.0
WIN = int(SFREQ * WIN_S)  # 640 samples
CAP_S = 600.0
CH_NAMES = ("TP9", "AF7", "AF8", "TP10")
BIN_EDGES = (0.0, 40.0, 90.0, 300.0, 600.0)
BIN_WEIGHTS = (10.0, 5.0, 3.0, 1.0)


def recordings(bids_root: Path = BIDS_ROOT) -> pd.DataFrame:
    """One row per recording, in a fixed order (rec_id = row index)."""
    rows = []
    for tsv in sorted(Path(bids_root).glob("sub-*/sub-*_sessions.tsv")):
        sub = tsv.parent.name
        sessions = pd.read_csv(tsv, sep="\t", encoding="utf-8-sig")
        for r in sessions.itertuples(index=False):
            ses = r.session_id
            stem = f"{sub}_{ses}_task-sleeponset_eeg"
            rows.append(dict(
                subject=sub, session=ses, split=r.split,
                n2_onset=float(r.n2_onset),
                n_windows=int(np.floor(float(r.n2_onset) / WIN_S + 1e-9)),
                qc_50hz=int(r.qc_50hz_peak_channels),
                qc_60hz=int(r.qc_60hz_peak_channels),
                qc_large_amp=int(r.qc_large_amplitude_channels),
                eeg_path=str(tsv.parent / ses / "eeg" / f"{stem}.eeg"),
            ))
    df = pd.DataFrame(rows)
    df.insert(0, "rec_id", np.arange(len(df)))
    subj = {s: i for i, s in enumerate(sorted(df.subject.unique()))}
    df.insert(2, "subject_id", df.subject.map(subj).astype(int))
    return df


def read_signal_uv(eeg_path: str | Path, n_samples: int | None = None) -> np.ndarray:
    """(4, n) float32 microvolts, identical to MNE/neuralset (float32 x 0.1)."""
    raw = np.fromfile(eeg_path, dtype="<f4").reshape(-1, len(CH_NAMES)).T
    if n_samples is not None:
        raw = raw[:, :n_samples]
    return (raw.astype(np.float64) * 0.1).astype(np.float32)


def window_table(recs: pd.DataFrame) -> pd.DataFrame:
    """One row per evaluation window, in stream order."""
    parts = []
    for r in recs.itertuples(index=False):
        k = np.arange(r.n_windows)
        stop = WIN_S * (k + 1)
        y = np.clip(r.n2_onset - stop, 0.0, CAP_S)
        parts.append(pd.DataFrame(dict(
            rec_id=r.rec_id, subject_id=r.subject_id, k=k,
            elapsed_s=stop,            # causal: seconds of signal seen so far
            y=y,
        )))
    win = pd.concat(parts, ignore_index=True)
    win["bin"] = np.digitize(win.y.to_numpy(), BIN_EDGES[1:-1], right=False)
    return win


def build_cache(bids_root: Path = BIDS_ROOT, cache_dir: Path = CACHE_DIR) -> None:
    """Write recordings.parquet, windows.parquet and X.npy ((N, 4, 640) float32)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    recs = recordings(bids_root)
    win = window_table(recs)
    X = np.lib.format.open_memmap(
        cache_dir / "X.npy", mode="w+", dtype=np.float32, shape=(len(win), len(CH_NAMES), WIN))
    i = 0
    for r in recs.itertuples(index=False):
        n = r.n_windows
        sig = read_signal_uv(r.eeg_path, n * WIN)
        X[i:i + n] = sig.reshape(len(CH_NAMES), n, WIN).transpose(1, 0, 2)
        i += n
    X.flush()
    recs.to_parquet(cache_dir / "recordings.parquet")
    win.to_parquet(cache_dir / "windows.parquet")
    print(f"cache: {len(recs)} recordings, {len(win)} windows -> {cache_dir}")


def load_cache(cache_dir: Path = CACHE_DIR, mmap: bool = True):
    """(X, windows, recordings); X is (N, 4, 640) float32 in microvolts."""
    cache_dir = Path(cache_dir)
    X = np.load(cache_dir / "X.npy", mmap_mode="r" if mmap else None)
    return X, pd.read_parquet(cache_dir / "windows.parquet"), pd.read_parquet(
        cache_dir / "recordings.parquet")


N_POST = 60     # windows after the last evaluation window: every file ends exactly 300 s after N2


def build_post_cache(cache_dir: Path = CACHE_DIR, n_post: int = N_POST) -> None:
    """E15 (training labels only): the ``n_post`` windows that continue each recording's window grid
    past its last evaluation window (k = n_windows .. n_windows + n_post - 1; the first one straddles
    N2 when it is off the 5-s grid). Their target is 0 ("at or after onset"). They are never a model
    input at inference and never evaluated. Writes ``X_post.npy`` ((540 n_post, 4, 640) float32 uV)
    and ``windows_post.parquet`` (rec_id, subject_id, k, y), in stream order."""
    cache_dir = Path(cache_dir)
    recs = pd.read_parquet(cache_dir / "recordings.parquet")
    X = np.lib.format.open_memmap(cache_dir / "X_post.npy", mode="w+", dtype=np.float32,
                                  shape=(len(recs) * n_post, len(CH_NAMES), WIN))
    for i, r in enumerate(recs.itertuples(index=False)):
        a = r.n_windows * WIN
        sig = read_signal_uv(r.eeg_path, a + n_post * WIN)[:, a:]
        assert sig.shape[1] == n_post * WIN, (r.rec_id, sig.shape)
        X[i * n_post:(i + 1) * n_post] = sig.reshape(len(CH_NAMES), n_post, WIN).transpose(1, 0, 2)
    X.flush()
    win = pd.DataFrame(dict(rec_id=np.repeat(recs.rec_id.to_numpy(), n_post),
                            subject_id=np.repeat(recs.subject_id.to_numpy(), n_post),
                            k=(recs.n_windows.to_numpy()[:, None] + np.arange(n_post)).ravel(),
                            y=0.0))
    win.to_parquet(cache_dir / "windows_post.parquet")
    print(f"post-N2 cache: {len(recs)} recordings x {n_post} windows -> {cache_dir}")


def load_post_cache(cache_dir: Path = CACHE_DIR):
    """(X_post, windows_post), built on first use (E15: training labels only)."""
    cache_dir = Path(cache_dir)
    if not (cache_dir / "windows_post.parquet").exists():
        build_post_cache(cache_dir)
    return np.load(cache_dir / "X_post.npy", mmap_mode="r"), pd.read_parquet(cache_dir / "windows_post.parquet")


if __name__ == "__main__":
    build_cache()
