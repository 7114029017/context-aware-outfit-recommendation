#!/usr/bin/env bash
# The checks every run starts with, in its run folder: the stage scripts parse, the code revision (git records), the
# environment, the eight feature files, and the split and task IDs regenerated from Polyvore and compared byte for byte
# with data/splits/. scripts/check.sh, scripts/smoke_test.sh and scripts/level3_full_rebuild.sh run it.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/common.sh"
POLYVORE_ROOT="${POLYVORE_ROOT:-}"  # --polyvore-root, else the environment, else the record
RUN_ROOT=""

usage() {
  cat <<'HELP'
Usage:
  TORS_DATA_DIR=DATA bash src/training/checks.sh --run-root PATH [--polyvore-root PATH]

--run-root: the run folder (an absolute path, as the user scripts give it). --polyvore-root defaults to
$POLYVORE_ROOT, else the folder recorded in .local/polyvore_root.txt (scripts/download.sh). Writes the run's git
records, environment/ and frozen_splits/; stops when a regenerated ID list differs from data/splits/.
HELP
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --polyvore-root) POLYVORE_ROOT="${2:?$1 needs a value}"; shift 2 ;;
    --run-root) RUN_ROOT="${2:?$1 needs a value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done
[[ -n "$RUN_ROOT" ]] || { usage; exit 2; }
[[ -n "${TORS_DATA_DIR:-}" ]] || { echo "[ERROR] set TORS_DATA_DIR to the data folder" >&2; exit 2; }
POLYVORE_ROOT="$(polyvore_root_from_arg "$POLYVORE_ROOT")" || exit 3

# Find a broken stage script now, not hours into the training.
for shell_script in "$SRC/training/main.sh" "$SRC/training/ablation.sh" "$SRC/analyses/secondary.sh"; do
  if ! bash -n "$shell_script"; then
    echo "[ERROR] shell syntax check failed: $shell_script" >&2
    exit 2
  fi
done
echo "[OK] the stage scripts parse"

echo "[RUN] repository=$REPO_ROOT"
echo "[RUN] polyvore=$POLYVORE_ROOT"
echo "[RUN] run_root=$RUN_ROOT"
"$PYTHON" "$SRC/training/run_folder.py" records --run-root "$RUN_ROOT"
"$PYTHON" "$SRC/setup/check_env.py" --run-root "$RUN_ROOT"
"$PYTHON" "$SRC/training/check_features.py" --run-root "$RUN_ROOT"
"$PYTHON" "$SRC/dataprep/freeze_splits.py" --polyvore-root "$POLYVORE_ROOT" --run-root "$RUN_ROOT"
