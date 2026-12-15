#!/usr/bin/env bash
# Sourced by scripts/level3_full_rebuild.sh and scripts/refresh_after_judging.sh (after src/common/common.sh): the
# order of the analyses after the training. The training stages do not source it.

# analysis_stages RUN [--analyses-dir DIR] [--polyvore-root PATH] [--skip-gpu] [--extension-steps LIST|none]: every
# analysis after the training of the PASSED run RUN, in order: the supplementary analyses (src/analyses/
# supplementary.sh), the extension analyses (src/analyses/extensions.sh --steps LIST; none keeps their outputs as
# they are), then the comparison with the published run, the item report and the final summary (src/reporting/
# final_report.sh). The run's own data folder and training behaviour are used (use_run_settings). DIR (default RUN)
# receives supplementary/, extensions/, the reports and logs/ (a log per stage, the start and end times); the
# figures with Polyvore photos go to DIR/extensions/case_figures, so DIR must not be a tracked folder of the
# repository. Nothing here changes RUN_STATUS.txt. Returns 1 if an item is MISSING or FAIL or the comparison is NOT
# CONSISTENT.
analysis_stages() {
  local run="$1" dir="" poly=() gpu=() steps=() skip_extensions=0 where log ext
  shift
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --analyses-dir) dir="${2:?$1 needs a path}"; shift 2 ;;
      --polyvore-root) poly=("$1" "$(cd "${2:?$1 needs a path}" && pwd)"); shift 2 ;;
      --skip-gpu) gpu=("$1"); shift ;;
      --extension-steps)
        if [[ "${2:?$1 needs a list}" == none ]]; then skip_extensions=1; else steps=(--steps "$2"); fi; shift 2 ;;
      *) echo "[ERROR] unknown argument: $1" >&2; return 2 ;;
    esac
  done
  [[ -d "$run" ]] || { echo "[ERROR] run folder not found: $run" >&2; return 2; }
  run="$(cd "$run" && pwd)"
  use_run_settings "$run" ANALYSES
  echo "[ANALYSES] data: $TORS_DATA_DIR"
  echo "[ANALYSES] training behavior: $TORS_TRAINING_BEHAVIOR"
  mkdir -p "${dir:=$run}"
  dir="$(cd "$dir" && pwd)"
  where=(--run-root "$run")
  ext=("$PYTHON" "$SRC/analyses/extensions/steps.py")  # the folder and status of the extensions
  [[ "$dir" == "$run" ]] || where+=(--analyses-dir "$dir")
  "$PYTHON" "$SRC/training/run_folder.py" stamp --run-root "$dir" analyses_started
  log="$("$PYTHON" "$SRC/training/run_folder.py" log --run-root "$dir" supplementary)"
  echo "[ANALYSES] supplementary analyses (log: $log)"
  bash "$SRC/analyses/supplementary.sh" "${where[@]}" ${poly[@]+"${poly[@]}"} > "$log" 2>&1 ||
    echo "[WARN] supplementary analyses failed or reported a problem; see $log" >&2
  if [[ "$skip_extensions" -eq 1 ]]; then
    echo "[ANALYSES] extension analyses kept as they are (--extension-steps none)"
  else
    echo "[ANALYSES] extension analyses (step logs in $("${ext[@]}" where logs "${where[@]}")/)"
    log="$("$PYTHON" "$SRC/training/run_folder.py" log --run-root "$dir" extensions)"
    bash "$SRC/analyses/extensions.sh" "${where[@]}" ${steps[@]+"${steps[@]}"} ${poly[@]+"${poly[@]}"} \
      ${gpu[@]+"${gpu[@]}"} > "$log" 2>&1 ||
      echo "[WARN] an extension step FAILED; see $("${ext[@]}" where status "${where[@]}")" >&2
  fi
  "${ext[@]}" show --prefix "[ANALYSES]   " "${where[@]}"
  bash "$SRC/reporting/final_report.sh" "${where[@]}"
}
