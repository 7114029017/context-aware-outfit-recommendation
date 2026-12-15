#!/usr/bin/env bash
# Reproduction level 3: a new full run from frozen data in a run folder of its own, the 35 training units and every
# analysis after them; --resume continues a run that stopped; --analyses-only redoes every analysis of a completed run.
#
# The run folder records its data folder (data_source.txt) and training behaviour (training_behavior.txt); the
# analyses read them, and units of another data folder or behaviour are never reused. RUN_STATUS.txt says RUNNING,
# PASSED or FAILED; the analyses never change it (src/training/run_folder.py writes these records).
#
# Before a run starts, the optional inputs of the analyses (Polyvore images, FashionCLIP, Nomic, the Compendium) are
# downloaded when they are missing, unless --no-optional-downloads; without them the analyses that need them are
# skipped. The data preparation itself (scripts/prepare_data.sh) is a separate step that produces the frozen data
# folder named here by TORS_DATA_DIR.
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../src/common/common.sh"
source "$SRC/analyses/stages.sh"
ANALYSES_RUN=""
RESUME_RUN=""
NO_DOWNLOADS=0
ANALYSES_ARGS=()
TRAINING_ONLY=()
POLYVORE_ROOT="${POLYVORE_ROOT:-}"  # --polyvore-root, else the environment, else the record
OUT_DIR=""
RUN_ID=""
TRAINING_BEHAVIOR="${TORS_TRAINING_BEHAVIOR:-corrected}"

usage() {
  cat <<'HELP'
Usage:
  TORS_DATA_DIR=DATA bash scripts/level3_full_rebuild.sh [--training-behavior corrected|archived] [--run-id NAME]
                                                         [--out-dir PATH] [--polyvore-root PATH]
                                                         [--no-optional-downloads]
  TORS_DATA_DIR=DATA bash scripts/level3_full_rebuild.sh --resume RUN [--training-behavior corrected|archived]
                                                         [--polyvore-root PATH] [--no-optional-downloads]
  bash scripts/level3_full_rebuild.sh --analyses-only RUN [--out-dir DIR] [--skip-gpu]
                                      [--polyvore-root PATH] [--no-optional-downloads]

The first form starts a new run: 10 main units and 25 fair-subset units in series (about 80 hours on one NVIDIA RTX
PRO 6000 Blackwell), then the analyses (a few hours, most of them on the GPU), and shows the final summary
(<run-id>/FINAL_SUMMARY.txt). Use bash scripts/check.sh to check the setup first.

TORS_DATA_DIR: the frozen data folder the run trains and analyses on (a relative path is taken from the repository
  root); saved in <run-id>/data_source.txt.
--training-behavior (or TORS_TRAINING_BEHAVIOR): corrected (default; the main results: the CIR hard negatives are the
  sampled fine-grained ones, src/common/training_behavior.py) or archived (the published model code unchanged; the
  supplementary legacy comparison). Saved in <run-id>/training_behavior.txt.
--run-id NAME: the run folder's name (default full_<UTC>); --out-dir PATH: its parent (default runs/; an absolute
  path outside the repository also works, for example a large external disk). The run folder must not exist.

--resume RUN continues the run folder RUN that a first form started and that did not pass (RUNNING or FAILED), with
the same data folder and training behaviour: complete and verified units are kept, the rest is trained.

--analyses-only RUN redoes every analysis of the completed (PASSED) run RUN; --out-dir is then the folder of the
analyses (default: RUN itself), and --skip-gpu leaves out the analyses that need the GPU.
HELP
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --analyses-only) ANALYSES_RUN="${2:?--analyses-only needs a run folder}"; shift 2 ;;
    --resume) RESUME_RUN="${2:?--resume needs a run folder}"; shift 2 ;;
    --no-optional-downloads) NO_DOWNLOADS=1; shift ;;
    --out-dir) OUT_DIR="${2:?--out-dir needs a path}"; shift 2 ;;
    --skip-gpu) ANALYSES_ARGS+=("$1"); shift ;;
    --polyvore-root) POLYVORE_ROOT="${2:?--polyvore-root needs a path}"; shift 2 ;;
    --run-id) RUN_ID="${2:?--run-id needs a name}"; TRAINING_ONLY+=("$1"); shift 2 ;;
    --training-behavior) TRAINING_BEHAVIOR="${2:?$1 needs a value}"; TRAINING_ONLY+=("$1"); shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -n "$ANALYSES_RUN" && ( ${#TRAINING_ONLY[@]} -gt 0 || -n "$RESUME_RUN" ) ]]; then
  echo "[ERROR] --analyses-only trains nothing; these options do not apply:" \
    "${TRAINING_ONLY[*]} ${RESUME_RUN:+--resume}" >&2
  exit 2
elif [[ -z "$ANALYSES_RUN" && ${#ANALYSES_ARGS[@]} -gt 0 ]]; then
  echo "[ERROR] --skip-gpu belongs to --analyses-only" >&2
  exit 2
elif [[ -n "$RESUME_RUN" && ( -n "$RUN_ID" || -n "$OUT_DIR" ) ]]; then
  echo "[ERROR] --resume continues an existing run folder; --run-id and --out-dir do not apply" >&2
  exit 2
fi
POLYVORE_ARGS=()
[[ -z "$POLYVORE_ROOT" ]] || POLYVORE_ARGS=(--polyvore-root "$POLYVORE_ROOT")

# the optional inputs of the analyses after the training
ensure_optional_downloads() {
  local poly fclip nomic_model nomic_code compendium
  poly="${POLYVORE_ROOT:-$(local_record polyvore_root.txt)}"
  fclip="$(local_record fashionclip_root.txt)"
  nomic_model="$(local_record nomic_model_root.txt)"
  nomic_code="$(local_record nomic_code_root.txt)"
  compendium="$(local_record compendium_pdf.txt)"
  local flags=()
  [[ -n "$poly" && -f "$poly/$POLYVORE_IMAGES_COMPLETE" ]] || flags+=(--with-images)
  [[ -n "$fclip" && -f "$fclip/model.safetensors" ]] || flags+=(--with-fashionclip)
  [[ -n "$nomic_model" && -d "$nomic_model" && -n "$nomic_code" && -d "$nomic_code" ]] || flags+=(--with-nomic)
  [[ -n "$compendium" && -f "$compendium" ]] || flags+=(--with-compendium)
  command -v pdftotext >/dev/null 2>&1 ||
    echo "[DOWNLOADS] pdftotext (poppler-utils) is not installed: the MET reference check will be skipped" >&2
  if [[ ${#flags[@]} -eq 0 ]]; then
    echo "[DOWNLOADS] the optional inputs of the analyses are present (images, FashionCLIP, Nomic, Compendium)"
    return 0
  fi
  if [[ "$NO_DOWNLOADS" -eq 1 ]]; then
    echo "[DOWNLOADS] missing: ${flags[*]}; with --no-optional-downloads the analyses that need them are skipped" >&2
    return 0
  fi
  echo "[DOWNLOADS] fetching the optional inputs of the analyses: ${flags[*]}"
  if ! bash "$HERE/download.sh" ${poly:+"$poly"} "${flags[@]}"; then
    echo "[DOWNLOADS] the download failed; nothing was started. Fix the cause and run the same command again," >&2
    echo "[DOWNLOADS] or add --no-optional-downloads (the analyses that need these inputs are then skipped)." >&2
    exit 5
  fi
}

# analyses RUN: every analysis after the training of the PASSED run RUN (analysis_stages of src/analyses/stages.sh)
analyses() {
  analysis_stages "$1" ${POLYVORE_ARGS[@]+"${POLYVORE_ARGS[@]}"} ${ANALYSES_ARGS[@]+"${ANALYSES_ARGS[@]}"}
}

if [[ -n "$ANALYSES_RUN" ]]; then
  use_run_settings "$ANALYSES_RUN" ANALYSES  # a PASSED run, its own data folder and behaviour, before any download
  ensure_optional_downloads
  [[ -z "$OUT_DIR" ]] || ANALYSES_ARGS+=(--analyses-dir "$OUT_DIR")
  analyses "$ANALYSES_RUN"
  exit
fi

ensure_optional_downloads

[[ -n "$RUN_ID" ]] || RUN_ID="full_$(date -u +%Y%m%dT%H%M%SZ)"
if [[ ! "$RUN_ID" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  echo "[ERROR] --run-id may contain only ASCII letters, digits, underscores and hyphens" >&2
  exit 2
fi

DATA_DIR="$(data_dir_from_env)" || exit 2
# the training reads frozen data only (src/dataprep/data_freeze.py)
TORS_DATA_DIR="$DATA_DIR" "$PYTHON" "$SRC/dataprep/data_freeze.py" require \
  --what "full training (level3_full_rebuild.sh)" || exit 3
export TORS_DATA_DIR="$DATA_DIR"

case "$TRAINING_BEHAVIOR" in
  archived|corrected) export TORS_TRAINING_BEHAVIOR="$TRAINING_BEHAVIOR" ;;
  *) echo "[ERROR] --training-behavior must be corrected or archived" >&2; exit 2 ;;
esac

OUT_DIR="$(run_folder_path "${OUT_DIR:-runs}" parent)" || exit 2

# A run of several days starts only from a clone of the main branch or of a release tag, with the upstream model code
# unchanged, so that git_commit.txt names the code that made the results.
BRANCH="$(git -C "$REPO_ROOT" branch --show-current 2>/dev/null || true)"
RELEASE_TAG="$(git -C "$REPO_ROOT" describe --tags --exact-match --match 'v*' HEAD 2>/dev/null || true)"
if [[ "$BRANCH" != "main" && -z "$RELEASE_TAG" ]]; then
  echo "[ERROR] run from a git clone of the main branch or of a release tag" >&2
  exit 3
fi
if ! "$PYTHON" "$SRC/training/check_model_code.py"; then
  echo "[ERROR] the upstream model code in third_party/ differs from third_party/SHA256SUMS; nothing was trained" >&2
  exit 3
fi

if [[ -n "$RESUME_RUN" ]]; then
  RUN_ROOT="$(realpath -m "$RESUME_RUN")"
  "$PYTHON" "$SRC/training/run_folder.py" resume --run-root "$RUN_ROOT" || exit 3
else
  RUN_ROOT="$OUT_DIR/$RUN_ID"
  "$PYTHON" "$SRC/training/run_folder.py" start --run-root "$RUN_ROOT" || exit 3
fi
LOG="$("$PYTHON" "$SRC/training/run_folder.py" log --run-root "$RUN_ROOT" full_console)"

echo "[RUN ROOT] $RUN_ROOT"
echo "[DATA] $DATA_DIR"
echo "[TRAINING BEHAVIOR] $TRAINING_BEHAVIOR"
echo "[LIVE LOG] $LOG"
echo "[START] 10 main units and 25 fair-subset units, in series"

# The training stages of the run: the checks, the main experiment, the fair-subset ablation, the secondary analyses,
# the evidence table of the run (results_report/, checked for consistency, labels, arithmetic and input hashes), the
# run summary, and the paired tests, Benjamini-Hochberg and effect sizes from the seed-level results.
training_stages() {
  set -e
  local poly
  poly="$(polyvore_root_from_arg "$POLYVORE_ROOT")"
  local run=(--run-root "$RUN_ROOT") stage=(--run-root "$RUN_ROOT" --polyvore-root "$poly")
  bash "$SRC/training/checks.sh" "${stage[@]}"
  bash "$SRC/training/main.sh" "${stage[@]}"
  bash "$SRC/training/ablation.sh" "${stage[@]}"
  bash "$SRC/analyses/secondary.sh" "${stage[@]}"
  "$PYTHON" "$SRC/reporting/build_results_report.py" "${run[@]}"
  "$PYTHON" "$SRC/reporting/check_results_report.py" "${run[@]}"
  "$PYTHON" "$SRC/reporting/build_run_summary.py" "${run[@]}"
  "$PYTHON" "$SRC/reporting/compute_statistics.py" "${run[@]}"
  echo "[DONE] training stages complete -> $RUN_ROOT"
}

# PIPESTATUS[0] is the training stages' exit code, PIPESTATUS[1] tee's.
set +e
training_stages 2>&1 | tee "$LOG"
codes=("${PIPESTATUS[@]}")
set -e

"$PYTHON" "$SRC/training/run_folder.py" finish --run-root "$RUN_ROOT" --exit-codes "${codes[0]}" "${codes[1]}" || exit 1
# Every analysis after the training: supplementary and extension analyses, the comparison with the published run,
# the item report and the final summary. They read the run's outputs and never change RUN_STATUS.txt.
echo "[ANALYSES] the analyses follow (a few hours); the final summary comes at the end"
ANALYSES_LOG="$("$PYTHON" "$SRC/training/run_folder.py" log --run-root "$RUN_ROOT" analyses)"
if ! analyses "$RUN_ROOT" 2>&1 | tee "$ANALYSES_LOG"; then
  echo "[WARN] the training PASSED, but the acceptance of the analyses did not pass;" \
    "see $RUN_ROOT/$RUN_FINAL_SUMMARY" >&2
  echo "[WARN] after fixing the cause, run again: bash scripts/level3_full_rebuild.sh --analyses-only $RUN_ROOT" >&2
fi
