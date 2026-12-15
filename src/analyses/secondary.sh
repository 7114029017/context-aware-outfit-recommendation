#!/usr/bin/env bash
# The secondary analyses of one run (src/analyses/secondary/): the preflight inventory, thesis Table 4-3 from the data
# folder's temperature records, and the target-clue audit, the judges' agreement and prompt robustness, the human audit
# and the fair-subset row-level details with their status table (matrix.py), checked by check_matrix.py.
# Usage: bash src/analyses/secondary.sh --run-root RUN [--polyvore-root PATH] [--out-dir DIR]
# The data folder is TORS_DATA_DIR (the caller sets it from the run's data_source.txt); --polyvore-root defaults to
# $POLYVORE_ROOT, else the folder recorded in .local/polyvore_root.txt. Output: DIR (default RUN/secondary/) with
# preflight/, a folder per analysis and the status table secondary_matrix.json (the programs find these places from
# the run folder or DIR).
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/common.sh"
POLYVORE_ROOT="${POLYVORE_ROOT:-}"  # --polyvore-root, else the environment, else the record
RUN_ROOT=""
OUT=""

usage() { sed -n '2,9p' "$0"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --polyvore-root) POLYVORE_ROOT="${2:?$1 needs a value}"; shift 2 ;;
    --run-root) RUN_ROOT="${2:?$1 needs a value}"; shift 2 ;;
    --out-dir) OUT="$(realpath -m "${2:?$1 needs a value}")"; shift 2 ;;  # absolute: every program reads it alike
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

[[ -n "$RUN_ROOT" ]] || { usage; exit 2; }
POLYVORE_ROOT="$(polyvore_root_from_arg "$POLYVORE_ROOT")" || exit 3
run=(--polyvore-root "$POLYVORE_ROOT" --run-root "$RUN_ROOT")
where=()  # the folder of the secondary analyses, when --out-dir names one
[[ -z "$OUT" ]] || where=(--secondary-dir "$OUT")

"$PYTHON" "$SRC/analyses/secondary/preflight.py" "${run[@]}" ${where[@]+"${where[@]}"}
# Table 4-3: the distributions of the data folder's CLO, MET and temperature records (nothing is regenerated).
"$PYTHON" "$SRC/analyses/secondary/environment_proxy.py" --run-root "$RUN_ROOT" ${where[@]+"${where[@]}"}
"$PYTHON" "$SRC/analyses/secondary/matrix.py" "${run[@]}" ${where[@]+"${where[@]}"}
# matrix.py catches the error of one module and goes on; a failed or missing module fails the step here.
"$PYTHON" "$SRC/analyses/secondary/check_matrix.py" --run-root "$RUN_ROOT" ${where[@]+"${where[@]}"}

echo "[DONE] secondary analyses of $RUN_ROOT"
