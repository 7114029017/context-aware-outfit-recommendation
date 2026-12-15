#!/usr/bin/env bash
# Reproduction level 1: recompute the result tables of the published runs from their unit outputs and compare them
# with the published tables (src/reporting/recompute_tables.py). CPU only, a few minutes.
set -Eeuo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../src/common/common.sh"

usage() {
  cat <<HELP
Usage:
  [TORS_DATA_DIR=DATA] bash scripts/level1_recompute_tables.sh [--run-root RUN ...] [--no-data-check] [--out-dir DIR]
                                                              [--sums SHA256SUMS] [--keep-copies]

Recomputes the main results, the fair-subset ablation tables and the statistics of each run from its unit outputs
and compares every recomputed file with the published one. Exit 0 when all are equal.

Defaults: the corrected run $PUBLISHED_RUN and the legacy run $LEGACY_RUN, and the data freeze of the data folder
TORS_DATA_DIR, else $FORMAL_DATA (checked as the published data folder, without the collage images, the MET list and
the CLO tables; a relative path is taken from the repository root). --run-root replaces the default runs (repeatable); --no-data-check skips the data check. The report is written
to --out-dir (default runs/recompute_<UTC>/recompute_report.md).
HELP
}

RUNS=()
CHECK_DATA=1
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root) RUNS+=("${2:?--run-root needs a folder}"); shift 2 ;;
    --no-data-check) CHECK_DATA=0; shift ;;
    --out-dir|--sums) EXTRA+=("$1" "${2:?$1 needs a value}"); shift 2 ;;
    --keep-copies) EXTRA+=("$1"); shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done
[[ ${#RUNS[@]} -gt 0 ]] || RUNS=("$PUBLISHED_RUN" "$LEGACY_RUN")

cmd=("$PYTHON" "$SRC/reporting/recompute_tables.py")
for run in "${RUNS[@]}"; do cmd+=(--run-root "$run"); done
if [[ "$CHECK_DATA" -eq 1 ]]; then
  D="$(data_dir_from_env "$FORMAL_DATA")" || exit 2
  export TORS_DATA_DIR="$D"
  cmd+=(--published-data)
else
  unset TORS_DATA_DIR
fi
cd "$REPO_ROOT"
exec "${cmd[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
