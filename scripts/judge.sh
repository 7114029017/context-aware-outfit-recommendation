#!/usr/bin/env bash
# The whole LLM judging of one frozen data folder, in order:
#   1. checklists C (phase 1) and C* (phase 2) of both judges, from the folder's descriptions
#   2. judge_score.py: every outfit scored by Qwen3-VL-32B-Instruct, then by Gemma-3-27B-it (7 to 8 days of model time
#      each on an NVIDIA RTX PRO 6000 Blackwell)
#   3. judge_robustness.py: the 150-outfit sample, then prompts P0 (repeat), P1 and P2 for both judges, each followed
#      by its comparison (about 45 minutes per judge and prompt)
# Usage: TORS_DATA_DIR=DIR bash scripts/judge.sh [--allow-unfrozen]   (a relative DIR is taken from the repository root)
# Every step resumes or is skipped when its output exists, so the script can be started again after an
# interruption; the first failing step stops it. The data folder must be frozen (src/dataprep/data_freeze.py), as the
# programs check; --allow-unfrozen is for tests on stand-in folders only.
set -Eeuo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../src/common/common.sh"
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --allow-unfrozen) EXTRA=(--allow-unfrozen); shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; exit 2 ;;
  esac
done
D="$(data_dir_from_env)" || exit 2
export TORS_DATA_DIR="$D"
cd "$REPO_ROOT"
for j in qwen gemma; do
  for phase in 1 2; do
    "$PYTHON" "$JUDGE_CODE/judge_checklist.py" --judge "$j" --phase "$phase" --if-missing ${EXTRA[@]+"${EXTRA[@]}"}
  done
done
for j in qwen gemma; do
  "$PYTHON" "$JUDGE_CODE/judge_score.py" --judge "$j" ${EXTRA[@]+"${EXTRA[@]}"}
done
"$PYTHON" "$JUDGE_CODE/judge_robustness.py" sample --if-missing
for j in qwen gemma; do
  for p in P0 P1 P2; do
    "$PYTHON" "$JUDGE_CODE/judge_robustness.py" run --judge "$j" --prompt "$p" ${EXTRA[@]+"${EXTRA[@]}"}
    "$PYTHON" "$JUDGE_CODE/judge_robustness.py" compare --judge "$j" --prompt "$p"
  done
done
echo "[JUDGING DONE] $(date)"
