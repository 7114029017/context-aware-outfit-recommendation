#!/usr/bin/env bash
# For one completed (PASSED) run, redo every output that reads the LLM-judge outputs or the human audit, in the
# order of the full pipeline:
#   1. secondary analyses (src/analyses/secondary.sh -> RUN/secondary/)
#   2. results report (src/reporting/build_results_report.py -> RUN/results_report/; an existing report is moved
#      to RUN/_superseded/results_report_<UTC>/ first) and its validation (src/reporting/check_results_report.py)
#   3. the analyses after the training except the extension analyses (analysis_stages of src/analyses/stages.sh with
#      --extension-steps none): supplementary analyses, comparison with the published run, ITEMS_STATUS and
#      FINAL_SUMMARY; the extension analyses read neither the judge outputs nor the human audit and are kept as they
#      are
# Run it after the LLM judging and again after the human audit, for the main run and the legacy run; then the
# acceptance (scripts/tools/acceptance_report.py).
# Usage: bash scripts/refresh_after_judging.sh --run-root RUN [--polyvore-root PATH]
# The data folder and training behaviour are the run's own (RUN/data_source.txt, RUN/training_behavior.txt).
# Logs: RUN/logs/refresh_<UTC>_*.log. Stops at the first failing step of 1 and 2; in 3 a failing supplementary
# analysis or comparison is reported with [WARN] and the later steps still run.
set -Eeuo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../src/common/common.sh"
source "$SRC/analyses/stages.sh"
RUN_ROOT=""
POLYVORE_ROOT="${POLYVORE_ROOT:-}"  # --polyvore-root, else the environment, else the record
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root) RUN_ROOT="${2:?--run-root needs a path}"; shift 2 ;;
    --polyvore-root) POLYVORE_ROOT="${2:?--polyvore-root needs a path}"; shift 2 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$RUN_ROOT" && -d "$RUN_ROOT" ]] || { echo "[ERROR] --run-root must be a run folder" >&2; exit 2; }
RUN_ROOT="$(cd "$RUN_ROOT" && pwd)"
use_run_settings "$RUN_ROOT" REFRESH
[[ -n "$POLYVORE_ROOT" ]] || POLYVORE_ROOT="$(local_record polyvore_root.txt)"
[[ -n "$POLYVORE_ROOT" && -d "$POLYVORE_ROOT" ]] ||
  { echo "[ERROR] Polyvore root not found; pass --polyvore-root or run bash scripts/download.sh" >&2; exit 2; }

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
log() { "$PYTHON" "$SRC/training/run_folder.py" log --run-root "$RUN_ROOT" "refresh_${STAMP}_$1"; }
CURRENT_LOG=""
refresh_failed() {
  echo "[REFRESH FAILED] the last lines of ${CURRENT_LOG:-the output above} (is .venv-repro activated?):" >&2
  [[ -n "$CURRENT_LOG" ]] && tail -5 "$CURRENT_LOG" >&2
}
trap refresh_failed ERR
echo "[REFRESH] $RUN_ROOT (data: $TORS_DATA_DIR)"

echo "[REFRESH] 1/3 secondary analyses (log: $(log secondary))"
CURRENT_LOG="$(log secondary)"
bash "$SRC/analyses/secondary.sh" --polyvore-root "$POLYVORE_ROOT" --run-root "$RUN_ROOT" > "$CURRENT_LOG" 2>&1

echo "[REFRESH] 2/3 results report (log: $(log "$RUN_RESULTS_REPORT"))"
"$PYTHON" "$SRC/training/run_folder.py" supersede --run-root "$RUN_ROOT" --stamp "$STAMP" "$RUN_RESULTS_REPORT" |
  sed 's/^/[REFRESH]     /'
CURRENT_LOG="$(log "$RUN_RESULTS_REPORT")"
{
  "$PYTHON" "$SRC/reporting/build_results_report.py" --run-root "$RUN_ROOT"
  "$PYTHON" "$SRC/reporting/check_results_report.py" --run-root "$RUN_ROOT"
} > "$CURRENT_LOG" 2>&1
tail -1 "$CURRENT_LOG" | sed 's/^/[REFRESH]     /'

echo "[REFRESH] 3/3 supplementary analyses, comparison, ITEMS_STATUS, FINAL_SUMMARY (log: $(log analyses))"
CURRENT_LOG="$(log analyses)"
analysis_stages "$RUN_ROOT" --polyvore-root "$POLYVORE_ROOT" --extension-steps none > "$CURRENT_LOG" 2>&1
echo "[REFRESH] done: $RUN_ROOT"
