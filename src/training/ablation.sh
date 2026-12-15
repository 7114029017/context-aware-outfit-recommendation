#!/usr/bin/env bash
# Fair-subset ablation of a run: rebuild the fair subset, count its CIR queries, train and evaluate the 25 units (five
# conditions x seeds 1-5), verify them and summarise them. docs/results.md maps the outputs to the manuscript.
#
# Writes <run-root>/ablation/: fair_subset_reconstruction/, fair_subset_cir_scope_audit.json,
# fair_subset_or_query_ids.csv, runs/<condition>_seed<seed>/, fair_subset_batch_status.json and summary/. An existing
# reconstruction is kept; completed units are recognised and kept by train_fair_subset_unit.py. The programs find
# these places from the run folder. Called by scripts/level3_full_rebuild.sh; TORS_DATA_DIR and TORS_TRAINING_BEHAVIOR
# must be set (level3 sets them).
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/common.sh"
POLYVORE_ROOT="${POLYVORE_ROOT:-}"  # --polyvore-root, else the environment, else the record
RUN_ROOT=""

usage() {
  cat <<'EOF'
Usage:
  bash src/training/ablation.sh --run-root PATH [--polyvore-root PATH]

Rebuilds the fair subset from the W/O/S factor split of the data folder, counts its evaluable CIR queries, then trains
and evaluates the 25 fair-subset units (original, context, no_weather, no_occasion, no_style x seeds 1-5) into
<run-root>/ablation/, verifies them and writes the ablation tables. Needs TORS_DATA_DIR and TORS_TRAINING_BEHAVIOR.
--polyvore-root defaults to $POLYVORE_ROOT, else the folder recorded in .local/polyvore_root.txt (scripts/download.sh).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --polyvore-root) POLYVORE_ROOT="$2"; shift 2 ;;
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

[[ -n "$RUN_ROOT" ]] || { usage; exit 2; }
POLYVORE_ROOT="$(polyvore_root_from_arg "$POLYVORE_ROOT")" || exit 3
run=(--polyvore-root "$POLYVORE_ROOT" --run-root "$RUN_ROOT")

# both are kept when the stage starts again: every unit checks that the scope report belongs to the subset file
"$PYTHON" "$SRC/training/rebuild_fair_subset.py" "${run[@]}"
"$PYTHON" "$SRC/training/fair_subset_cir_scope.py" "${run[@]}"

for seed in 1 2 3 4 5; do
  for variant in original context no_weather no_occasion no_style; do
    "$PYTHON" "$SRC/training/train_fair_subset_unit.py" "${run[@]}" --variant "$variant" --seed "$seed" --execute
  done
done

"$PYTHON" "$SRC/reporting/check_fair_subset_units.py" --run-root "$RUN_ROOT"
"$PYTHON" "$SRC/reporting/summarize_fair_subset.py" --run-root "$RUN_ROOT"

echo "[DONE] fair-subset ablation -> $RUN_ROOT/$RUN_ABLATION"
