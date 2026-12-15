#!/usr/bin/env bash
# Checks the setup without training: the environment, the eight feature files and the frozen split and task IDs
# (src/training/checks.sh).
set -Eeuo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../src/common/common.sh"

usage() {
  cat <<'HELP'
Usage:
  [TORS_DATA_DIR=DATA] bash scripts/check.sh [--polyvore-root PATH] [--run-root PATH]

DATA: the data folder (TORS_DATA_DIR, else runs/dataprep_v1_clofix; a relative path is taken from the repository
root). --polyvore-root defaults to the folder recorded by scripts/download.sh; --run-root defaults to runs/check_<UTC>.
HELP
}

case "${1:-}" in -h|--help) usage; exit 0 ;; esac
setup_entry check "$@"
echo "[DONE] checks only -> $RUN_ROOT"
