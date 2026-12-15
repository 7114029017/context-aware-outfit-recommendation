#!/usr/bin/env bash
# The human audit of the LLM judges (src/human_audit/): before the audit the criteria template, the practice forms and
# the 30-case sample with the reviewers' web form; after it the analysis of the reviewers' answers.
set -Eeuo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../src/common/common.sh"

usage() {
  cat <<'HELP'
Usage:
  TORS_DATA_DIR=DATA bash scripts/human_audit.sh criteria-template
  TORS_DATA_DIR=DATA bash scripts/human_audit.sh practice [--round N --seed SEED --exclude-manifest MANIFEST ...]
  TORS_DATA_DIR=DATA bash scripts/human_audit.sh sample --criteria CRITERIA --translations TEXTS --copy-images
  TORS_DATA_DIR=DATA bash scripts/human_audit.sh analyze --manual ANSWERS_A.csv ANSWERS_B.csv

criteria-template: the questions of both checklists, to be given their judging guidance (src/human_audit/sample.py).
practice: a practice form of 5 cases that are not among the 30 (src/human_audit/practice_form.py).
sample: the 30 cases, the answer template and the web form for the reviewers (src/human_audit/sample.py).
analyze: the reviewers' answers against the judges' scores (src/human_audit/analyze.py).
DATA is the data folder (a relative path is taken from the repository root). The options go to the program
unchanged; "<command> --help" lists them.
HELP
}

[[ $# -gt 0 ]] || { usage >&2; exit 2; }
step="$1"
shift
case "$step" in
  criteria-template|sample) exec "$PYTHON" "$HUMAN_AUDIT_CODE/sample.py" "$step" "$@" ;;
  practice) exec "$PYTHON" "$HUMAN_AUDIT_CODE/practice_form.py" "$@" ;;
  analyze) exec "$PYTHON" "$HUMAN_AUDIT_CODE/analyze.py" "$@" ;;
  -h|--help) usage ;;
  *) echo "[ERROR] unknown command: $step" >&2; usage >&2; exit 2 ;;
esac
