#!/usr/bin/env bash
# Reproduction level 2: retrain one main unit from the frozen data, evaluate it and compare its two checkpoints and
# eight metrics with the published unit (src/training/retrain_one_unit.py). Needs a CUDA GPU; context seed 1 takes
# about 2.8 hours on an NVIDIA RTX PRO 6000 Blackwell.
set -Eeuo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../src/common/common.sh"
RUN="$PUBLISHED_RUN"

usage() {
  cat <<HELP
Usage:
  [TORS_DATA_DIR=DATA] bash scripts/level2_retrain_one_unit.sh [--variant original|context] [--seed 1-5]
                                                              [--out-dir DIR] [--run-root RUN] [--full-data]
                                                              [--polyvore-root PATH] [--eval-device auto|cuda|cpu]
                                                              [--check-only]

Retrains <variant> seed <seed> (default context seed 1) of the published run $RUN on its frozen data (the data folder
TORS_DATA_DIR, else $FORMAL_DATA; a relative path is taken from the repository root), with the run's training
behaviour, and writes the comparison to <out-dir>/retrain_check.md (default runs/level2_<UTC>/). --check-only runs
every check and trains nothing. --full-data: the data folder is a complete one from the data preparation, with the
collage images, the MET list and the CLO tables, so the data check includes them. Exit 0 when the checkpoints and
metrics are identical.
HELP
}

ARGS=()
FULL_DATA=0
OUT_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root) RUN="${2:?--run-root needs a folder}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?--out-dir needs a folder}"; shift 2 ;;
    --full-data) FULL_DATA=1; shift ;;
    --variant|--seed|--polyvore-root|--eval-device) ARGS+=("$1" "${2:?$1 needs a value}"); shift 2 ;;
    --check-only) ARGS+=("$1"); shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done
[[ -n "$OUT_DIR" ]] || OUT_DIR="$(new_run_name level2)"
[[ "$FULL_DATA" -eq 1 ]] || ARGS+=(--published-data)
D="$(data_dir_from_env "$FORMAL_DATA")" || exit 2
export TORS_DATA_DIR="$D"

cd "$REPO_ROOT"
exec "$PYTHON" "$SRC/training/retrain_one_unit.py" --run-root "$RUN" --out-dir "$OUT_DIR" ${ARGS[@]+"${ARGS[@]}"}
