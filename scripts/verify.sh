#!/usr/bin/env bash
# Inference checks of a package built by scripts/train.sh (the checks S15 passed before upload).
#
#   scripts/verify.sh                 # package submissions/S15_retrain, pool runs/pool/S15_retrain
#   OUT=<name> scripts/verify.sh      # another package name (the OUT given to scripts/train.sh)
#
#   1. fetch the competition repo (benchmark_utils, imported by submission.py) into cache/official/repo;
#   2. python -m task_3.gates on the extracted ZIP:
#        gate 1  single file, allowed imports only, weights load with torch.load(weights_only=True);
#        gate 2  streaming replay with the platform's semantics (copy.deepcopy per recording, reset_state, one
#                window per predict call) equals the batch computation of the same weights on the 40 public-test
#                recordings, and on them without their first 300 s and 600 s (the sealed set cuts the opening minutes);
#        gate 4  robustness probes (zeroed channel, +-2000 uV offset, NaN / Inf input, 1-window, 30- and 60-min streams);
#        gate 5  ms per predict call (on CPU for information; S15 took 9.55 ms per call on an RTX 2080 SUPER);
#   3. the organisers' benchopt evaluator in the worker image (needs docker; skipped without it);
#   4. SHA-256 against the uploaded S15 (reference/S15.sha256).
#
# Environment: OUT, T3_RUNS (default runs/), T3_BIDS_ROOT (the release, for step 3; default data/nm000287_v1.0.0),
# DEVICE (cpu, default | cuda), SKIP_DOCKER=1, PY.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-S15_retrain}
RUNS_ROOT=${T3_RUNS:-runs}
DEVICE=${DEVICE:-cpu}
PY=${PY:-.venv/bin/python}
export PY
SUB=submissions/$OUT
ENS=$RUNS_ROOT/pool/$OUT/all
[[ -f $SUB.zip && -f $ENS/public_pred.parquet ]] || { echo "run scripts/train.sh first ($SUB.zip, $ENS/public_pred.parquet)" >&2; exit 1; }
BIDS=${T3_BIDS_ROOT:-$PWD/data/nm000287_v1.0.0}
if [[ -z ${SKIP_DOCKER:-} ]] && command -v docker > /dev/null && [[ ! -d $BIDS ]]; then
    echo "the official replay (step 3) reads the release: not found at $BIDS (set T3_BIDS_ROOT, or SKIP_DOCKER=1)" >&2
    exit 1
fi

echo "== 1. competition repo"
FETCH_ONLY=1 scripts/official_replay.sh

echo "== 2. gates 1, 2, 4, 5 ($DEVICE)"
"$PY" -m task_3.gates "$SUB" --device "$DEVICE" --batch "$ENS/public_pred.parquet" \
    --batch-cut 300="$ENS/public_pred_cut300.parquet" 600="$ENS/public_pred_cut600.parquet" | tee "$SUB/gates.log"

echo "== 3. official replay (organisers' benchopt in the worker image)"
if [[ -z ${SKIP_DOCKER:-} ]] && command -v docker > /dev/null; then
    scripts/official_replay.sh "$SUB" 2>&1 | tee "$SUB/official_replay.log"
else
    echo "skipped (no docker, or SKIP_DOCKER set)"
fi

echo "== 4. SHA-256 against the uploaded S15"
"$PY" scripts/check_reference.py --cache "${T3_CACHE:-cache}" --runs "$RUNS_ROOT" --package "$SUB" || true
grep -E "^gate|public_test_stream" "$SUB/gates.log" | head -20 || true
