#!/usr/bin/env bash
# Main experiment of a run: ten main units, Original and Context titles x seeds 1-5, each trained (CP then CIR) and
# evaluated, then collected and summarised. docs/results.md maps the outputs to the manuscript.
#
# A unit folder that already holds a verified training is kept (check_main_unit_reuse.py), so an interrupted
# run can be started again; an incomplete unit folder stops the stage. Writes <run-root>/main/<variant>_seed<seed>/,
# <run-root>/main/collected/ and <run-root>/main/summary/ (the programs find these places from the run folder). Called
# by scripts/level3_full_rebuild.sh; TORS_DATA_DIR and TORS_TRAINING_BEHAVIOR must be set (level3 sets them).
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/common.sh"
POLYVORE_ROOT="${POLYVORE_ROOT:-}"  # --polyvore-root, else the environment, else the record
RUN_ROOT=""
SEEDS="1 2 3 4 5"

usage() {
  cat <<'EOF'
Usage:
  bash src/training/main.sh --run-root PATH [--polyvore-root PATH] [--seeds "1 2 3 4 5"]

Trains and evaluates the ten main units (original and context x seeds 1-5) into <run-root>/main/, then collects the
results (main/collected/) and summarises them (main/summary/). Needs TORS_DATA_DIR and TORS_TRAINING_BEHAVIOR.
--polyvore-root defaults to $POLYVORE_ROOT, else the folder recorded in .local/polyvore_root.txt (scripts/download.sh).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --polyvore-root) POLYVORE_ROOT="$2"; shift 2 ;;
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

[[ -n "$RUN_ROOT" ]] || { usage; exit 2; }
POLYVORE_ROOT="$(polyvore_root_from_arg "$POLYVORE_ROOT")" || exit 3

for seed in $SEEDS; do
  for variant in original context; do
    unit=(--run-root "$RUN_ROOT" --variant "$variant" --seed "$seed")
    # exit 0: a verified unit is kept; 4: no unit folder yet, train it; otherwise the unit folder cannot be kept
    if "$PYTHON" "$SRC/training/check_main_unit_reuse.py" "${unit[@]}"; then
      echo "[SKIP VERIFIED TRAIN] $variant seed$seed: full-data identity and both checkpoint SHA-256 verified"
    elif [[ $? -eq 4 ]]; then
      "$PYTHON" "$SRC/training/train_main_unit.py" --polyvore-root "$POLYVORE_ROOT" "${unit[@]}"
    else
      exit 3
    fi
    "$PYTHON" "$SRC/training/evaluate_main_unit.py" --polyvore-root "$POLYVORE_ROOT" "${unit[@]}"
  done
done

"$PYTHON" "$SRC/reporting/collect_main_results.py" --run-root "$RUN_ROOT"
"$PYTHON" "$SRC/reporting/summarize_main_results.py" --run-root "$RUN_ROOT" --mode retrain

echo "[DONE] main experiment -> $RUN_ROOT/$RUN_MAIN"
