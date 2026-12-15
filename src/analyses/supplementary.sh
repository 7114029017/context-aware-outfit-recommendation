#!/usr/bin/env bash
# The supplementary analyses of one PASSED full run: CPU only, about a minute; only the checklist coverage loads a
# model (a text embedding model, on the CPU). They read the run's outputs and its data folder (TORS_DATA_DIR, set
# from the run's data_source.txt by analysis_stages of src/analyses/stages.sh) and change none of the run's results.
# Usage: bash src/analyses/supplementary.sh --run-root RUN [--polyvore-root PATH] [--analyses-dir DIR]
# Output: DIR/supplementary/ (default RUN/supplementary/), a folder per program, named after it: run_level_analyses/,
# input_data_audit/, paper_value_checks/, judge_audit_analyses/, met_reference_check/ and checklist_coverage/; the
# last two are SKIPPED when their download is missing (scripts/download.sh --with-compendium, --with-nomic).
set -Eeuo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/common.sh"
where=()  # --run-root RUN, and --analyses-dir DIR when it is given: each program finds its folder from them
POLYVORE_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root|--analyses-dir) where+=("$1" "${2:?$1 needs a path}"); shift 2 ;;
    --polyvore-root) POLYVORE_ARGS=("$1" "${2:?--polyvore-root needs a path}"); shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ " ${where[*]-} " == *" --run-root "* ]] || { echo "[ERROR] --run-root is required" >&2; exit 2; }
run_py() {  # program, other arguments
  local script="$1"
  shift
  "$PYTHON" "$SRC/analyses/supplementary/$script.py" "${where[@]}" "$@"
}
# The run analyses go first: they stop this script if the run has not PASSED.
run_py run_level_analyses ${POLYVORE_ARGS[@]+"${POLYVORE_ARGS[@]}"}
# the first two read Polyvore
for script in input_data_audit paper_value_checks; do
  run_py "$script" ${POLYVORE_ARGS[@]+"${POLYVORE_ARGS[@]}"}
done
for script in judge_audit_analyses met_reference_check checklist_coverage; do
  run_py "$script"
done
