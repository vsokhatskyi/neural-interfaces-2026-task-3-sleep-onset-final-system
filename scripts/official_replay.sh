#!/usr/bin/env bash
# Inference with the organisers' own harness: run the competition repo's benchopt benchmark (pinned commit)
# inside the public worker image, offline and on CPU, on the public Muse data. It loads submission.py exactly
# as the platform does and scores the 40 public-test recordings with the official streaming evaluator and metric.
#
#   scripts/official_replay.sh submissions/S15_retrain     # a directory holding submission.py + weights.pt + config.json
#   FETCH_ONLY=1 scripts/official_replay.sh                 # only clone the competition repo into cache/official/repo
#                                                           # (task_3.stream and task_3.gates import benchmark_utils from it)
#
# Needs git and docker (image lionelyneuro/neural-compet:v3, the public replica of the worker image).
# For the uploaded S15 the result is objective_wbmae_recording_mean = 34.7180 (in-sample: S15 trained on all 540).
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=${IMAGE:-lionelyneuro/neural-compet:v3}
REPO_URL=https://github.com/neural-interfaces26/2026-competition.git
REPO_SHA=${REPO_SHA:-bddaff3dc6bd4b7300d531797685279a22c7bbf9}
BIDS=${T3_BIDS_ROOT:-$PWD/data/nm000287_v1.0.0}
WORK=$PWD/cache/official

mkdir -p "$WORK/data/neural_compet/Interaxon2026Muse"
if [[ ! -d $WORK/repo/.git ]]; then
    git clone -q "$REPO_URL" "$WORK/repo"
fi
git -C "$WORK/repo" checkout -q "$REPO_SHA" 2>/dev/null || {
    git -C "$WORK/repo" fetch -q origin && git -C "$WORK/repo" checkout -q "$REPO_SHA"; }
if [[ -n ${FETCH_ONLY:-} ]]; then
    echo "competition repo at $(git -C "$WORK/repo" rev-parse HEAD) in $WORK/repo"
    exit 0
fi
SUB=$(realpath "${1:?usage: scripts/official_replay.sh <submission dir>}")
[[ -d $BIDS ]] || { echo "BIDS release not found at $BIDS (set T3_BIDS_ROOT)" >&2; exit 1; }
rm -rf "$WORK/repo/tracks/sleep_onset/outputs"

start=$(date +%s)
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$WORK/data:/app/data" \
    -v "$(realpath "$BIDS"):/app/data/neural_compet/Interaxon2026Muse:ro" \
    -v "$WORK/repo:/repo" \
    -v "$SUB:/sub:ro" \
    -e COMPET_SUBMISSION_DIR=/sub -e COMPET_DEVICE=cpu -e BENCHOPT_DEBUG=true \
    "$IMAGE" bash -c "cd /repo && benchopt run tracks/sleep_onset -d Interaxon2026Muse \
        -s /sub/submission.py -r 1 --no-cache --no-plot --no-html --no-display --output replay"
echo "replay wall time: $(( $(date +%s) - start )) s"

${PY:-.venv/bin/python} - "$WORK/repo/tracks/sleep_onset/outputs" <<'EOF'
import glob, sys
import pandas as pd
f = sorted(glob.glob(f"{sys.argv[1]}/replay*.parquet"))[-1]
df = pd.read_parquet(f)
print({c.removeprefix("objective_"): df[c].iloc[0] for c in df.columns
       if c.startswith("objective_") and c not in ("objective_name",)})
EOF
