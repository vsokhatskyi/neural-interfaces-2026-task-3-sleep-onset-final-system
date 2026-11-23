"""Inference on one recording with a packaged entry, exactly as the platform streams it.

    .venv/bin/python scripts/predict.py submissions/S15_retrain --eeg <release>/sub-.../eeg/sub-..._task-sleeponset_eeg.eeg
    .venv/bin/python scripts/predict.py submissions/S15_retrain --npy signal.npy --out preds.csv --device cuda

Input: ``--eeg``, a BrainVision ``.eeg`` file of the release (float32, channels TP9, AF7, AF8, TP10 interleaved;
value x 0.1 = microvolts), or ``--npy``, an array of shape (4, n_samples) in microvolts at 128 Hz in that channel
order. No filtering, scaling or clipping: the model takes the raw signal, as the platform delivers it.
``--start-s`` starts the stream later in the recording (the sealed evaluation cuts the opening minutes);
``--stop-s`` ends it (the platform stops at the first N2; without it every complete 5-s window is streamed).

The package is loaded through its own ``Solver().load_model(meta)`` (``task_3.stream.load_submission``), the
recording runs on a ``copy.deepcopy`` of the model with ``reset_state()`` called, and every 5-s window
(1, 4, 640) goes through one ``predict`` call. Output: one row per window: k, the window's end in seconds since
the first delivered window, and the predicted seconds until the first N2 (in [0, 600]).
Needs the competition repo once: ``FETCH_ONLY=1 scripts/official_replay.sh``.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch

from task_3.data import CH_NAMES, SFREQ, WIN, read_signal_uv
from task_3.stream import fresh_model, load_submission


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission_dir", help="directory with submission.py, weights.pt, config.json (or the extracted ZIP)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--eeg", help="BrainVision .eeg file of the release")
    src.add_argument("--npy", help=f"array (4, n_samples), microvolts, {SFREQ} Hz, channels {', '.join(CH_NAMES)}")
    ap.add_argument("--start-s", type=float, default=0.0, help="first delivered sample, seconds (multiple of 5)")
    ap.add_argument("--stop-s", type=float, default=None, help="end of the stream, seconds (default: end of the signal)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="CSV path (default: print)")
    args = ap.parse_args()

    sig = read_signal_uv(args.eeg) if args.eeg else np.load(args.npy).astype(np.float32)
    if sig.ndim != 2 or sig.shape[0] != len(CH_NAMES):
        sys.exit(f"expected a (4, n_samples) signal, got {sig.shape}")
    a = round(args.start_s * SFREQ)
    b = sig.shape[1] if args.stop_s is None else round(args.stop_s * SFREQ)
    n_win = max(0, (b - a) // WIN)
    if n_win == 0:
        sys.exit("no complete 5-s window between --start-s and --stop-s")

    model = fresh_model(load_submission(args.submission_dir, args.device))   # deepcopy + reset_state, as the platform
    preds, ms = np.empty(n_win), np.empty(n_win)
    with torch.no_grad():
        for k in range(n_win):
            x = torch.from_numpy(np.ascontiguousarray(sig[None, :, a + k * WIN: a + (k + 1) * WIN])).to(args.device)
            t0 = time.perf_counter()
            y = model.predict(x)
            ms[k] = (time.perf_counter() - t0) * 1e3
            preds[k] = float(y.detach().cpu().numpy().reshape(-1)[0])
    df = pd.DataFrame(dict(k=np.arange(n_win), elapsed_s=5.0 * (np.arange(n_win) + 1), pred_s=preds))
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"{n_win} windows -> {args.out} ({ms.mean():.2f} ms per predict call on {args.device})")
    else:
        print(df.to_string(index=False))
        print(f"# {n_win} windows, {ms.mean():.2f} ms per predict call on {args.device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
