#!/usr/bin/env bash
# The reports at the end of the analyses of one PASSED full run: the comparison with the published run
# (published_run_comparison.{txt,json}), the item report (ITEMS_STATUS.{md,json}) and the final summary
# (FINAL_SUMMARY.txt, shown here); the end time of the analyses goes to logs/analyses_finished_utc.txt.
# Usage: bash src/reporting/final_report.sh --run-root RUN [--analyses-dir DIR]
# DIR (default RUN) is the folder of the analyses; the reports and their logs (comparison, items, final_summary) go
# there. Exit status 1 if an item is MISSING or FAIL or the comparison is NOT CONSISTENT.
set -Eeuo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/common.sh"
RUN_ROOT=""
DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root) RUN_ROOT="${2:?--run-root needs a path}"; shift 2 ;;
    --analyses-dir) DIR="${2:?--analyses-dir needs a path}"; shift 2 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$RUN_ROOT" ]] || { echo "[ERROR] --run-root is required" >&2; exit 2; }
DIR="${DIR:-$RUN_ROOT}"
log() { "$PYTHON" "$SRC/training/run_folder.py" log --run-root "$DIR" "$1"; }
LOG="$(log comparison)"
echo "[ANALYSES] comparison with the published run (log: $LOG)"
"$PYTHON" "$SRC/reporting/compare_with_published_run.py" --run-root "$RUN_ROOT" --out-dir "$DIR" > "$LOG" 2>&1 ||
  echo "[WARN] comparison with the published run failed or reported a problem; see $LOG" >&2
grep -m1 "^判定" "$LOG" | sed 's/^/[ANALYSES]   /' || true
LOG="$(log items)"
echo "[ANALYSES] item report (log: $LOG) and final summary"
set +e
"$PYTHON" "$SRC/reporting/build_items_status.py" --run-root "$RUN_ROOT" --out-dir "$DIR" > "$LOG" 2>&1
items_code=$?
"$PYTHON" "$SRC/training/run_folder.py" stamp --run-root "$DIR" analyses_finished
echo
"$PYTHON" "$SRC/reporting/build_final_summary.py" --run-root "$RUN_ROOT" --out-dir "$DIR" 2>&1 \
  | tee "$(log final_summary)"
summary_code="${PIPESTATUS[0]}"
set -e
[[ "$items_code" -eq 0 && "$summary_code" -eq 0 ]] || exit 1
