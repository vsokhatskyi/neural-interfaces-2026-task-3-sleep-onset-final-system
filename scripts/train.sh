#!/usr/bin/env bash
# S15 in one command: raw BIDS release -> window cache -> 24 networks trained on all 540 recordings ->
# geometric head-B pool -> submissions/<OUT>/ (submission.py, weights.pt, config.json) + submissions/<OUT>.zip
#
#   T3_BIDS_ROOT=/path/to/nm000287_v1.0.0 scripts/train.sh
#
# S15 = 4 recipes x 6 seeds (12..17), in this order (the order of the networks in the pooled weights.pt):
#   post_aux                   configs/U6_t2_post_aux_cwt_np_trim_0_5.yaml                 GRU
#   post_aux_ctx               configs/U18_t2_post_aux_ctx30_cwt_np_trim_0_5.yaml          GRU + 30-s context CNN
#   tf_post_aux_ctx            configs/U18_t2_tf_post_aux_ctx30_cwt_np_trim_0_5.yaml       transformer + 30-s context CNN
#   tf_phys_emg_post_aux_ctx   configs/U20_t2_tf_phys_emg_post_aux_ctx30_cwt_np_trim_0_5.yaml   the same + EMG inputs
#
# Steps: environment check (scripts/check_env.py) -> cache/ from the BIDS release (python -m task_3.data; the
# window features are computed and cached on first use by the trainer) -> one all-540 training run per network
# (python -m task_3.train_t2 --fold all; fixed epochs, fixed seeds, deterministic algorithms) -> pool
# (python -m task_3.ensemble_t2) -> package (python -m task_3.package) -> SHA-256 against reference/S15.sha256.
#
# Environment (all optional):
#   T3_BIDS_ROOT   the NEMAR nm000287 v1.0.0 BIDS release (default: data/nm000287_v1.0.0 inside this repo)
#   T3_CACHE       window cache directory (default: cache/)
#   T3_RUNS        root of the training runs (default: runs/)
#   OUT            package name (default: S15_retrain)
#   DEVICE         cuda (default) | cpu
#   SEEDS          seeds of every recipe (default: S15's "12 13 14 15 16 17")
#   MEMBERS        explicit subset "<recipe>:<seed> ...", e.g. "post_aux:12" (default: every recipe x SEEDS)
#   MAX_EPOCHS     smoke test only: train each network for this many epochs. Does NOT reproduce S15.
#   SKIP_TRAIN=1   pool and package the runs already under T3_RUNS (no training)
#   DRY=1          print the commands only
#   PY             python of the project venv (default: .venv/bin/python)
#
# Measured on one RTX 2080 SUPER (8 GB): 2 h 53 min for the whole command (24 networks: 3.0 / 6.6 / 9.6 / 8.8 min
# per network of the four recipes). The same GPU model, driver and torch build reproduce S15 bit for bit; other
# hardware gives a new draw of the same model (README.md, "Reproducibility").
set -euo pipefail
cd "$(dirname "$0")/.."
export T3_BIDS_ROOT=${T3_BIDS_ROOT:-$PWD/data/nm000287_v1.0.0}
CACHE=${T3_CACHE:-cache}
RUNS_ROOT=${T3_RUNS:-runs}
OUT=${OUT:-S15_retrain}
DEVICE=${DEVICE:-cuda}
SEEDS=${SEEDS:-12 13 14 15 16 17}
PY=${PY:-.venv/bin/python}

RECIPES=(post_aux post_aux_ctx tf_post_aux_ctx tf_phys_emg_post_aux_ctx)   # pool order = S15's
declare -A CFG=(
    [post_aux]=configs/U6_t2_post_aux_cwt_np_trim_0_5.yaml
    [post_aux_ctx]=configs/U18_t2_post_aux_ctx30_cwt_np_trim_0_5.yaml
    [tf_post_aux_ctx]=configs/U18_t2_tf_post_aux_ctx30_cwt_np_trim_0_5.yaml
    [tf_phys_emg_post_aux_ctx]=configs/U20_t2_tf_phys_emg_post_aux_ctx30_cwt_np_trim_0_5.yaml
)

run() { echo "+ $*"; [[ -n ${DRY:-} ]] || "$@"; }
die() { echo "error: $*" >&2; exit 1; }
rundir() {   # config, seed -> the trainer's run directory <runs>/<exp>/<tag>_s<seed> (exp, tag: keys of the config)
    local exp tag
    exp=$(sed -n 's/^exp: *//p' "$1"); tag=$(sed -n 's/^tag: *//p' "$1")
    echo "$RUNS_ROOT/$exp/${tag}_s$2"
}

S15_SET=""   # set when the members are exactly S15's 24 (the default)
[[ -z ${MEMBERS:-} && $SEEDS == "12 13 14 15 16 17" && -z ${MAX_EPOCHS:-} ]] && S15_SET=1
if [[ -z ${MEMBERS:-} ]]; then
    MEMBERS=""
    for r in "${RECIPES[@]}"; do for s in $SEEDS; do MEMBERS+=" $r:$s"; done; done
fi
CONFIGS=(); DIRS=(); SEEDLIST=()
for m in $MEMBERS; do
    IFS=: read -r r s <<< "$m"
    [[ -n ${CFG[$r]:-} && -n $s ]] || die "bad member '$m' (recipes: ${RECIPES[*]}; form <recipe>:<seed>)"
    CONFIGS+=("${CFG[$r]}"); SEEDLIST+=("$s"); DIRS+=("$(rundir "${CFG[$r]}" "$s")")
done

[[ -x $PY ]] || die "$PY not found: create the venv first (scripts/setup_env.sh gpu | cpu)"
run "$PY" scripts/check_env.py
if [[ ! -f $CACHE/X.npy || ! -f $CACHE/windows.parquet || ! -f $CACHE/recordings.parquet ]]; then
    [[ -d $T3_BIDS_ROOT ]] || die "BIDS release not found at $T3_BIDS_ROOT (set T3_BIDS_ROOT)"
    run "$PY" -m task_3.data
fi

if [[ -z ${SKIP_TRAIN:-} ]]; then
    for i in "${!CONFIGS[@]}"; do
        run "$PY" -m task_3.train_t2 --config "${CONFIGS[$i]}" --seed "${SEEDLIST[$i]}" --fold all \
            --device "$DEVICE" ${MAX_EPOCHS:+--max-epochs "$MAX_EPOCHS"}
    done
fi

# S15 was pooled with --mixed-prior; its 24 networks store the same prior, so the flag changes nothing here
ENS=$RUNS_ROOT/pool/$OUT
run "$PY" -m task_3.ensemble_t2 --runs "${DIRS[@]}" --pool log --mixed-prior --splits all --out "$ENS"
run "$PY" -m task_3.package "$ENS/all" "$OUT"
[[ -n ${DRY:-} ]] && exit 0
sha256sum "submissions/$OUT/weights.pt" "submissions/$OUT.zip"

# bit-exact check against the uploaded S15 (meaningful for the default members only; informative, never fatal)
if [[ -n $S15_SET ]]; then
    "$PY" scripts/check_reference.py --cache "$CACHE" --runs "$RUNS_ROOT" --package "submissions/$OUT" || true
fi
