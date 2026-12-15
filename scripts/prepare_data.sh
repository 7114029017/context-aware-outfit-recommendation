#!/usr/bin/env bash
# The data preparation, every step in order, on all 35,140 outfits (or on the outfits of --ids-dir): the MET candidate
# list, the CLO tables, CLO, the CLO check and outlier correction, MET, the comfort temperatures, the context-aware
# descriptions (Gemma 3 4B IT), the QA and the freeze, the factor split (Qwen3-VL-32B-Instruct) and the context
# features (FashionCLIP). Models from scripts/download.sh; about 4 days on an NVIDIA RTX PRO 6000 Blackwell, so run it
# in tmux. The defaults are the settings of the formal data. The CLO tables are built from five tables of three
# publications that are not distributed: transcribe them into data/references/clo_sources/ first (docs/data.md).
#
# Usage:
#   bash scripts/prepare_data.sh --out-dir DATA [--ids-dir DIR] [--clo-reference-dir DIR] [--legacy-data-dir DIR]
#   bash scripts/prepare_data.sh --out-dir DATA --clo-only [--clo-reference-dir DIR]
#   bash scripts/prepare_data.sh --pilot [--check] [--out-dir DATA]
#
# --out-dir: the data folder (a relative path is taken from the repository root). --ids-dir DIR: a test on the outfits
#   of DIR/{train,valid,test}.txt. --clo-reference-dir: CLO tables to use instead of building DATA/clo_reference (the
#   legacy comparison uses the thesis's tables, data/references/clo, which are not distributed). --legacy-data-dir: a
#   data folder made with the thesis's tables, compared in the freeze. --clo-only stops after the CLO and CLO-outlier
#   steps.
# --pilot: a fixed sample of 200 outfits (97 train, 17 valid, 86 test, seed 42) through the steps before the freeze,
#   in runs/dataprep_v1_pilot by default; its CLO outlier bounds come from 200 outfits and only test the procedure.
#   --check: no model, inputs and prompts only (DATA/check/).
# Started again with the same command, it skips every finished step (DATA/.done/<step>, or the step's manifest) and
# continues an unfinished one from its own output (src/dataprep/steps.py). A failing step, or a QA that does not pass,
# stops it before the freeze; after the fix the same command continues. Durations go to DATA/timings.tsv.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../src/common/common.sh"
cd "$REPO_ROOT"

OUT=""
PILOT=0
CHECK=0
CLO_ONLY=0
LIST_ARGS=()  # the choice of steps (steps.py list)
STEP_ARGS=()  # the options of every step (steps.py run)
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT="${2:?--out-dir needs a folder}"; shift 2 ;;
    --ids-dir|--legacy-data-dir) STEP_ARGS+=("$1" "${2:?$1 needs a folder}"); shift 2 ;;
    --clo-reference-dir) STEP_ARGS+=("$1" "${2:?$1 needs a folder}"); LIST_ARGS+=("$1" "$2"); shift 2 ;;
    --clo-only) CLO_ONLY=1; LIST_ARGS+=("$1"); shift ;;
    --pilot) PILOT=1; LIST_ARGS+=("$1"); shift ;;
    --check) CHECK=1; LIST_ARGS+=("$1"); shift ;;
    -h|--help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ "$PILOT" -eq 1 ]]; then
  OUT="${OUT:-runs/dataprep_v1_pilot}"
  [[ " ${STEP_ARGS[*]-} " != *" --ids-dir "* && "$CLO_ONLY" -eq 0 ]] ||
    { echo "[ERROR] --pilot has its own sample; --ids-dir and --clo-only do not apply" >&2; exit 2; }
  STEP_ARGS+=(--ids-dir "$OUT/ids")
else
  [[ -n "$OUT" ]] || { echo "[ERROR] --out-dir is required (the formal data: $FORMAL_DATA)" >&2; exit 2; }
  [[ "$CHECK" -eq 0 ]] || { echo "[ERROR] --check belongs to --pilot" >&2; exit 2; }
fi

export TORS_DATA_DIR="$OUT"  # the data folder of every step (src/dataprep/steps.py)
steps() { "$PYTHON" src/dataprep/steps.py "$@"; }
START_ARGS=()
[[ "$PILOT" -eq 0 ]] || START_ARGS+=(--pilot)
steps start ${START_ARGS[@]+"${START_ARGS[@]}"}
STEPS="$(steps list ${LIST_ARGS[@]+"${LIST_ARGS[@]}"})"
for step in $STEPS; do
  steps run "$step" ${STEP_ARGS[@]+"${STEP_ARGS[@]}"}
done
if [[ "$CHECK" -eq 1 ]]; then
  echo "[PILOT] check done (no model was loaded); prompts and collages under $OUT/check/"
elif [[ "$CLO_ONLY" -eq 1 ]]; then
  echo "[DATAPREP] CLO steps done: $OUT"
elif [[ "$PILOT" -eq 1 ]]; then
  echo "[PILOT] done; durations in $OUT/timings.tsv"
else
  echo "[DATAPREP] done: $OUT (durations in $OUT/timings.tsv)"
fi
