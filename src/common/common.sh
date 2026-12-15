#!/usr/bin/env bash
# Sourced first by every shell script of the pipeline: stops on native Windows and sets the repository paths.
#
# Native Windows shells (Git Bash, MSYS2, Cygwin) cannot run the pipeline: the model code cannot start its DataLoader
# workers there, the scripts call python3, and Python writes CRLF line endings, so the SHA-256 checks of the outputs
# fail. WSL2 reports Linux and is supported.
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    cat >&2 <<'MSG'
[PLATFORM BLOCKED] native Windows (Git Bash, MSYS2 or Cygwin) is not supported.
Run the scripts inside WSL2 (Ubuntu 24.04), from a clone in the Linux file system (for example ~/),
as described in docs/reproduce.md.
MSG
    exit 2 ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$REPO_ROOT/src"
PYTHON="${PYTHON:-python3}"  # the Python of the prepared environment; every script runs its programs with it
# the code of the LLM judging (JUDGE_CODE in src/common/paths.py; a data folder's judge/ holds the scores)
JUDGE_CODE="$SRC/judge"
# the code of the human audit (HUMAN_AUDIT_CODE in src/common/paths.py; a data folder's human_audit/ holds the audit)
HUMAN_AUDIT_CODE="$SRC/human_audit"
# the published runs and the formal data folder, relative to the repository root (the same names in
# src/common/paths.py): the run with the corrected training behaviour, the one with the published code unchanged
PUBLISHED_RUN="runs/full_20261025T021859Z"
LEGACY_RUN="runs/full_20261018T110611Z"
FORMAL_DATA="runs/dataprep_v1_clofix"
# names of a run folder (src/common/run_layout.py MAIN, ABLATION, RESULTS_REPORT, FINAL_SUMMARY), of Polyvore Outfits
# (src/common/paths.py IMAGES, IMAGES_COMPLETE) and of a downloaded model folder (paths.MODEL_REVISION_FILE)
RUN_MAIN="main"
RUN_ABLATION="ablation"
RUN_RESULTS_REPORT="results_report"
RUN_FINAL_SUMMARY="FINAL_SUMMARY.txt"
POLYVORE_IMAGES="images"
POLYVORE_IMAGES_COMPLETE="$POLYVORE_IMAGES/.complete"
MODEL_REVISION_FILE="REVISION.txt"

export SRC REPO_ROOT

# data_dir_from_env [DEFAULT]: prints the data folder, TORS_DATA_DIR or else DEFAULT, as an absolute path (a relative
# path is taken from the repository root, as data_dir() of src/common/paths.py does); returns 2 with a message when
# there is none or it is not a folder. Use: D="$(data_dir_from_env)" || exit 2
data_dir_from_env() {
  local dir="${TORS_DATA_DIR:-${1:-}}"
  [[ -n "$dir" ]] || { echo "[ERROR] set TORS_DATA_DIR to the data folder" >&2; return 2; }
  [[ "$dir" == /* ]] || dir="$REPO_ROOT/$dir"
  [[ -d "$dir" ]] || { echo "[ERROR] TORS_DATA_DIR is not a folder: $dir" >&2; return 2; }
  (cd "$dir" && pwd)
}

# local_record NAME: prints the location recorded in .local/NAME by scripts/download.sh (a relative one is taken from
# the repository root), or nothing when there is no record (paths.recorded_folder in src/common/paths.py).
local_record() {
  local value
  value="$(cat "$REPO_ROOT/.local/$1" 2>/dev/null || true)"
  [[ -z "$value" || "$value" == /* ]] || value="$REPO_ROOT/$value"
  printf '%s' "$value"
}

# polyvore_root_from_arg [PATH]: prints the Polyvore Outfits folder, PATH (--polyvore-root, else $POLYVORE_ROOT, which
# the scripts start from) or else the one scripts/download.sh recorded in .local/polyvore_root.txt, as an absolute
# path (paths.known_polyvore_root); returns 3 with a message when there is none.
# Use: POLYVORE_ROOT="$(polyvore_root_from_arg "$POLYVORE_ROOT")" || exit 3
polyvore_root_from_arg() {
  local dir="${1:-}"
  [[ -n "$dir" ]] || dir="$(local_record polyvore_root.txt)"
  if [[ -z "$dir" ]]; then
    echo "[ERROR] no --polyvore-root and no .local/polyvore_root.txt; run: bash scripts/download.sh" >&2
    return 3
  fi
  (cd "$dir" && pwd)
}

# run_folder_path PATH [parent]: prints PATH as an absolute folder for the outputs (a relative path is taken from the
# repository root), resolved before anything is written, so that a link cannot lead the outputs into the code or data
# folders; inside the repository it must be under runs/ (with "parent", the folder that holds run folders: runs/
# itself or a folder under it), and it may not be a file-system parent. Returns 3 otherwise.
run_folder_path() {
  local dir="$1" parent="${2:-}"
  local inside="a run folder inside the repository must be under runs/<run-id>/" own="give a run folder of its own"
  if [[ -n "$parent" ]]; then
    inside="inside the repository --out-dir must be runs/ (or a folder under it)"
    own="give --out-dir a folder of its own"
  fi
  [[ "$dir" == /* ]] || dir="$REPO_ROOT/$dir"
  dir="$(realpath -m "$dir")"
  case "$dir" in
    "$REPO_ROOT/runs/"*) ;;
    "$REPO_ROOT/runs") [[ -n "$parent" ]] || { echo "[ERROR] $inside" >&2; return 3; } ;;
    "$REPO_ROOT" | "$REPO_ROOT/"*) echo "[ERROR] $inside" >&2; return 3 ;;
    / | /tmp | /home | /mnt | /media) echo "[ERROR] $own, not a file-system parent" >&2; return 3 ;;
  esac
  printf '%s\n' "$dir"
}

# new_run_name NAME: prints runs/NAME_<UTC time>, the default folder of a new run.
new_run_name() { printf 'runs/%s_%s\n' "$1" "$(date -u +%Y%m%dT%H%M%SZ)"; }

# setup_entry NAME ARGS...: the part scripts/check.sh and scripts/smoke_test.sh share. Reads --polyvore-root and
# --run-root (and -h, which calls the caller's usage), sets TORS_DATA_DIR (default runs/dataprep_v1_clofix) and
# TORS_TRAINING_BEHAVIOR (default corrected), POLYVORE_ROOT and RUN_ROOT (default runs/NAME_<UTC>), then runs the
# checks of a run (src/training/checks.sh) in RUN_ROOT.
setup_entry() {
  local name="$1" polyvore="" run_root=""
  shift
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --polyvore-root) polyvore="${2:?$1 needs a value}"; shift 2 ;;
      --run-root) run_root="${2:?$1 needs a value}"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) echo "[ERROR] unknown argument: $1" >&2; usage; exit 2 ;;
    esac
  done
  TORS_DATA_DIR="$(data_dir_from_env "$FORMAL_DATA")" || exit 2
  export TORS_DATA_DIR TORS_TRAINING_BEHAVIOR="${TORS_TRAINING_BEHAVIOR:-corrected}"
  POLYVORE_ROOT="$(polyvore_root_from_arg "${polyvore:-${POLYVORE_ROOT:-}}")" || exit 3
  RUN_ROOT="$(run_folder_path "${run_root:-$(new_run_name "$name")}")" || exit 3
  bash "$SRC/training/checks.sh" --polyvore-root "$POLYVORE_ROOT" --run-root "$RUN_ROOT"
}

# use_run_settings RUN TAG: exports TORS_DATA_DIR and TORS_TRAINING_BEHAVIOR as the PASSED run RUN recorded them (the
# analyses of a run use its own data folder and training behaviour); exits 2 with a "[TAG BLOCKED]" message when the
# run has not passed, a record is missing, or either variable is set to another one (src/training/run_folder.py).
use_run_settings() {
  local settings
  settings="$("$PYTHON" "$SRC/training/run_folder.py" settings --run-root "$1" --tag "$2")" || exit 2
  export TORS_DATA_DIR="${settings%%$'\n'*}" TORS_TRAINING_BEHAVIOR="${settings##*$'\n'}"
}
