#!/usr/bin/env bash
# Extension analyses after a PASSED full run. They regenerate manuscript analyses that the 35 training units do not
# produce, from the run's own models, and never change the run's results or RUN_STATUS.txt.
# Usage: bash src/analyses/extensions.sh --run-root RUN [--analyses-dir DIR | --out-dir DIR]
#            [--polyvore-root PATH] [--steps LIST] [--skip-gpu]
# Steps, in this order (default: all of them):
#   text_length     GPU, about 20 min: per-query CIR results of the 10 main units, then the length analysis
#   temperature     CPU, seconds: CIR results without the outfits outside the temperature formula's range
#                   (main units need text_length's per-query files, fair subset always)
#   counterfactual  about 2 min (CUDA with a GPU, else the CPU): Tables 4 and 9 with the run's Context models
#                   (needs FashionCLIP and text_length's seed-1 per-query file, from which the pairs are drawn)
#   two_tower       GPU, about 75 min: train the Two-Tower model, Table 8 (a completed training in DIR is kept, so the
#                   analyses of a run can be re-run in place)
#   color           CPU, seconds: color-shift analysis (needs the Polyvore images)
#   figures         CPU, seconds: Figures A1-A3, thesis Figure 4-14 and the counterfactual figures F34a/F34b (needs
#                   the images; the PNG files stay local, in DIR/case_figures)
#   reliability     GPU, about 3 min: reliability analysis of the seed-1 CIR models (F12-F16)
#   text_swap       GPU, about 1 hour: the main models evaluated with the other outfit text
#   outfit_generation CPU, under a minute: step-by-step outfit generation with the seed-1 Context model (needs the
#                   images and FashionCLIP; the item grid stays local, in DIR/case_figures)
# The data folder is TORS_DATA_DIR (analysis_stages of src/analyses/stages.sh sets it from the run's data_source.txt).
# A step whose GPU or download is missing is SKIPPED; a failing step does not stop the others.
# The folder of the extensions (--out-dir, default DIR/extensions with DIR the run or --analyses-dir) receives the
# outputs, logs/<step>.log and EXTENSIONS_STATUS.txt (a step run again replaces its line; the lines of the other steps
# are kept). src/analyses/extensions/steps.py decides, runs and records each step.
# Exit status 1 if a step FAILED.
set -Eeuo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/common.sh"
where=()  # --run-root RUN and --analyses-dir or --out-dir: steps.py finds the folder of the extensions from them
STEP_ARGS=()
STEPS=""  # --steps: a comma-separated choice; every step when empty
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root|--analyses-dir|--out-dir) where+=("$1" "${2:?$1 needs a path}"); shift 2 ;;
    --polyvore-root) STEP_ARGS+=("$1" "${2:?$1 needs a path}"); shift 2 ;;
    --steps) STEPS="${2:?--steps needs a list}"; shift 2 ;;
    --skip-gpu) STEP_ARGS+=("$1"); shift ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ " ${where[*]-} " == *" --run-root "* ]] || { echo "[ERROR] --run-root is required" >&2; exit 2; }
steps() { "$PYTHON" "$SRC/analyses/extensions/steps.py" "$@"; }
steps start "${where[@]}"
FAILED=0
for step in $(steps list); do
  [[ -z "$STEPS" || ",$STEPS," == *",$step,"* ]] || continue
  steps run "$step" "${where[@]}" ${STEP_ARGS[@]+"${STEP_ARGS[@]}"} || FAILED=1
done
echo "[EXTENSIONS] status: $(steps where status "${where[@]}")"
exit "$FAILED"
