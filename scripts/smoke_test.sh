#!/usr/bin/env bash
# Smoke test: the checks of a run (src/training/checks.sh), then one short CP -> CIR unit on 200 + 100 outfits for
# one epoch, about a minute on a GPU.
set -Eeuo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../src/common/common.sh"

usage() {
  cat <<'HELP'
Usage:
  [TORS_DATA_DIR=DATA] bash scripts/smoke_test.sh [--polyvore-root PATH] [--run-root PATH]

DATA: the data folder (TORS_DATA_DIR, else runs/dataprep_v1_clofix; a relative path is taken from the repository
root). --polyvore-root defaults to the folder recorded by scripts/download.sh; --run-root defaults to runs/smoke_<UTC>.
HELP
}

case "${1:-}" in -h|--help) usage; exit 0 ;; esac
setup_entry smoke "$@"
"$PYTHON" "$SRC/training/train_smoke_unit.py" --polyvore-root "$POLYVORE_ROOT" --variant context --seed 1 \
  --train-outfits 200 --valid-outfits 100 --epochs 1 --num-workers 0 --run-root "$RUN_ROOT"
echo "[DONE] smoke unit -> $RUN_ROOT"
