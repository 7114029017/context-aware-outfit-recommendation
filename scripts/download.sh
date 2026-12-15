#!/usr/bin/env bash
# Download the Polyvore Outfits annotations, and optionally the upstream feature files, the item images, FashionCLIP,
# the Nomic text model, the Adult Compendium and the three language models, at the versions pinned in
# configs/models.tsv, with SHA-256 checks; record their folders in .local/.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../src/common/common.sh"

usage() {
  cat <<'HELP'
Usage: bash scripts/download.sh [DEST] [--with-upstream-features] [--with-images]
                                [--with-fashionclip] [--with-nomic] [--with-compendium]
       bash scripts/download.sh [--gemma4b] [--qwen] [--gemma27b] [--all-models] [--check]

Downloads the Polyvore Outfits annotations and metadata (no images) from the
Hugging Face dataset Stylique/Polyvore into DEST (default
_external/uiuc-polyvore-hf) and records DEST in .local/polyvore_root.txt.
The versions of everything below are pinned in configs/models.tsv.

Needed by the training (scripts/check.sh, smoke_test.sh and reproduction
levels 2 and 3):
  --with-upstream-features
                     the four feature files published with the upstream model
                     code (item images, item text, item categories, original
                     outfit titles; 1.7 GB) from the Google Drive folder its
                     README links, with gdown from _external/tools-venv
                     (TOOLS_PYTHON), into _external/upstream_features/; each
                     file checked against its SHA-256.

Optional downloads for the analyses after the training and for the data
preparation (all four are needed there), at pinned revisions:
  --with-images      the Polyvore item images (images.zip, 2.5 GB, from the
                     same dataset), extracted to DEST/images/. Used by the
                     collages of the data preparation and the judges, the
                     color analysis and the case figures; never committed or
                     redistributed.
  --with-fashionclip the FashionCLIP model (patrickjohncyh/fashion-clip, about
                     610 MB) into _external/fashion-clip/. Used to encode the
                     context features (src/dataprep/encode_context.py)
                     and by the counterfactual analysis.
  --with-nomic       the text embedding model nomic-ai/nomic-embed-text-v2-moe
                     (about 1.9 GB) and its model code (nomic-ai/nomic-bert-2048)
                     into _external/. Used by the checklist coverage check.
  --with-compendium  the 2024 Adult Compendium of Physical Activities (PDF,
                     0.6 MB, pacompendium.com) into _external/compendium/. Used
                     by data-preparation step 0 (src/dataprep/met_list.py, the MET
                     candidate list) and the MET reference check; both read it
                     with pdftotext (poppler-utils).

The language models of the data preparation and the judges, each compared file
by file with the hashes Hugging Face publishes (src/setup/check_model_files.py):
  --gemma4b          Gemma 3 4B IT, Kaggle version 1 (about 9 GB): CLO, MET and
                     the descriptions of the data preparation. Needs
                     _external/tools-venv (kagglehub), a Kaggle token and the
                     Gemma consent on Kaggle.
  --qwen             Qwen3-VL-32B-Instruct (about 67 GB): the W/O/S factor split
                     and judge A.
  --gemma27b         Gemma-3-27B-it (about 55 GB): judge B. Needs a Hugging Face
                     login (hf auth login) and access to google/gemma-3-27b-it.
  --all-models       the three models.
  --check            only check the access to the three models and what is
                     already there; downloads nothing.
With only model options the Polyvore download is left out. Run the same command
again after an interruption: finished files are skipped.
HELP
}

download() { "$PYTHON" "$SRC/setup/download.py" "$@"; }  # the fetching and the SHA-256 checks

pinned() {  # NAME COLUMN: a field of configs/models.tsv
  awk -F'\t' -v name="$1" -v column="$2" 'NR == 1 { for (i = 1; i <= NF; i++) at[$i] = i; next }
    $1 == name { print $at[column]; found = 1 } END { exit !found }' "$REPO_ROOT/configs/models.tsv"
}

DEST=""
WITH_IMAGES=0
WITH_FASHIONCLIP=0
WITH_NOMIC=0
WITH_COMPENDIUM=0
WITH_UPSTREAM=0
POLYVORE=0  # 1 when a Polyvore option or DEST is given
DO_GEMMA4=0
DO_QWEN=0
DO_GEMMA27=0
CHECK_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-images) WITH_IMAGES=1; POLYVORE=1; shift ;;
    --with-fashionclip) WITH_FASHIONCLIP=1; POLYVORE=1; shift ;;
    --with-nomic) WITH_NOMIC=1; POLYVORE=1; shift ;;
    --with-compendium) WITH_COMPENDIUM=1; POLYVORE=1; shift ;;
    --with-upstream-features) WITH_UPSTREAM=1; POLYVORE=1; shift ;;
    --gemma4b) DO_GEMMA4=1; shift ;;
    --qwen) DO_QWEN=1; shift ;;
    --gemma27b) DO_GEMMA27=1; shift ;;
    --all-models) DO_GEMMA4=1; DO_QWEN=1; DO_GEMMA27=1; shift ;;
    --check) CHECK_ONLY=1; DO_GEMMA4=1; DO_QWEN=1; DO_GEMMA27=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "[ERROR] unknown option: $1" >&2; usage; exit 2 ;;
    *) [[ -z "$DEST" ]] || { echo "[ERROR] only one DEST may be given" >&2; exit 2; }; DEST="$1"; POLYVORE=1; shift ;;
  esac
done
MODELS=$((DO_GEMMA4 + DO_QWEN + DO_GEMMA27))
[[ "$MODELS" -gt 0 ]] || POLYVORE=1
[[ "$CHECK_ONLY" -eq 0 || "$POLYVORE" -eq 0 ]] ||
  { echo "[ERROR] --check downloads nothing; give it without DEST and the --with options" >&2; exit 2; }

polyvore_downloads() {
DEST="${DEST:-$REPO_ROOT/$(pinned polyvore folder)}"
REPO_ID="${POLYVORE_HF_REPO:-$(pinned polyvore repository)}"
# Fixed revisions, so that every download gets the same files.
REVISION="${POLYVORE_HF_REVISION:-$(pinned polyvore revision)}"
IMAGES_ZIP_SHA256="$(pinned polyvore_images sha256)"
FASHIONCLIP_REPO="$(pinned fashionclip repository)"
FASHIONCLIP_REVISION="$(pinned fashionclip revision)"
FASHIONCLIP_DEST="$REPO_ROOT/$(pinned fashionclip folder)"
NOMIC_REPO="$(pinned nomic repository)"
NOMIC_REVISION="$(pinned nomic revision)"
NOMIC_CODE_REPO="$(pinned nomic_code repository)"
NOMIC_CODE_REVISION="$(pinned nomic_code revision)"
NOMIC_DEST="$REPO_ROOT/$(pinned nomic folder)"
NOMIC_CODE_DEST="$REPO_ROOT/$(pinned nomic_code folder)"
COMPENDIUM_URL="$(pinned compendium repository)"
COMPENDIUM_SHA256="$(pinned compendium sha256)"
COMPENDIUM_DEST="$REPO_ROOT/$(pinned compendium folder)"
UPSTREAM_ROWS="upstream_image_features upstream_text_features upstream_category_features upstream_outfit_title_features"
UPSTREAM_URL="$(pinned upstream_image_features repository)"
UPSTREAM_DEST="$REPO_ROOT/$(dirname "$(pinned upstream_image_features folder)")"

echo "[1/4] Checking Python environment"
download env python

echo "[2/4] Checking huggingface_hub from the prepared environment"
download env huggingface_hub

echo "[3/4] Downloading the Polyvore annotations and metadata"
echo "[HF DATASET] $REPO_ID @ $REVISION"
echo "[DEST]       $DEST"

download snapshot "$REPO_ID" "$REVISION" "$DEST" --files polyvore --dataset

echo "[4/4] Verifying expected layout"
download layout "$DEST"  # exits 4 (set -e) when a file is missing

mkdir -p "$REPO_ROOT/.local"
ABS_DEST="$(cd "$DEST" && pwd)"
printf '%s\n' "$ABS_DEST" > "$REPO_ROOT/.local/$(pinned polyvore local_file)"
printf '%s\n' "$REPO_ID" > "$REPO_ROOT/.local/polyvore_source.txt"

if [[ "$WITH_UPSTREAM" -eq 1 ]]; then
  echo
  echo "[UPSTREAM FEATURES] $UPSTREAM_URL -> $UPSTREAM_DEST"
  # shellcheck disable=SC2086  # UPSTREAM_ROWS is a list of row names
  if download checksums $UPSTREAM_ROWS --quiet; then
    echo "[UPSTREAM FEATURES] already downloaded"
  else
    TOOLS_PY="${TOOLS_PYTHON:-$REPO_ROOT/_external/tools-venv/bin/python}"
    "$TOOLS_PY" -m gdown --folder "$UPSTREAM_URL" -O "$UPSTREAM_DEST"
  fi
  # shellcheck disable=SC2086
  download checksums $UPSTREAM_ROWS  # exits 1 (set -e) when a file is missing or different
  printf '%s\n' "$UPSTREAM_DEST" > "$REPO_ROOT/.local/$(pinned upstream_image_features local_file)"
fi

if [[ "$WITH_IMAGES" -eq 1 ]]; then
  echo
  echo "[IMAGES] $REPO_ID images.zip -> $ABS_DEST/$POLYVORE_IMAGES/"
  download images "$REPO_ID" "$REVISION" "$ABS_DEST" "$IMAGES_ZIP_SHA256"
fi

if [[ "$WITH_FASHIONCLIP" -eq 1 ]]; then
  echo
  echo "[FASHIONCLIP] $FASHIONCLIP_REPO @ $FASHIONCLIP_REVISION -> $FASHIONCLIP_DEST"
  download snapshot "$FASHIONCLIP_REPO" "$FASHIONCLIP_REVISION" "$FASHIONCLIP_DEST" --files fashionclip
  printf '%s\n' "$FASHIONCLIP_DEST" > "$REPO_ROOT/.local/$(pinned fashionclip local_file)"
fi

if [[ "$WITH_NOMIC" -eq 1 ]]; then
  echo
  echo "[NOMIC] $NOMIC_REPO @ $NOMIC_REVISION -> $NOMIC_DEST"
  echo "[NOMIC] $NOMIC_CODE_REPO @ $NOMIC_CODE_REVISION -> $NOMIC_CODE_DEST"
  download snapshot "$NOMIC_REPO" "$NOMIC_REVISION" "$NOMIC_DEST" --files nomic
  download snapshot "$NOMIC_CODE_REPO" "$NOMIC_CODE_REVISION" "$NOMIC_CODE_DEST" --files nomic_code
  printf '%s\n' "$NOMIC_DEST" > "$REPO_ROOT/.local/$(pinned nomic local_file)"
  printf '%s\n' "$NOMIC_CODE_DEST" > "$REPO_ROOT/.local/$(pinned nomic_code local_file)"
fi

if [[ "$WITH_COMPENDIUM" -eq 1 ]]; then
  echo
  echo "[COMPENDIUM] $COMPENDIUM_URL -> $COMPENDIUM_DEST"
  download compendium "$COMPENDIUM_URL" "$COMPENDIUM_DEST" "$COMPENDIUM_SHA256"
  printf '%s\n' "$COMPENDIUM_DEST" > "$REPO_ROOT/.local/$(pinned compendium local_file)"
  command -v pdftotext >/dev/null || echo "[WARN] pdftotext not found; install poppler-utils" \
    "(sudo apt install poppler-utils) for data-preparation step 0 and the MET reference check"
fi

echo
echo "[READY] POLYVORE_ROOT=$ABS_DEST"
echo "[SOURCE] $REPO_ID"
echo
if [[ "$WITH_IMAGES" -eq 1 ]]; then
  echo "The Polyvore images in $ABS_DEST/$POLYVORE_IMAGES/ are for local use only; do not commit or redistribute them."
else
  echo "Only the annotations and metadata were downloaded, not the Polyvore images (--with-images)."
fi
echo "Next: bash scripts/check.sh"
}

free_gb() { df -BG --output=avail "$1" | tail -n 1 | tr -dc '0-9'; }

weights_identical() {  # RECORD: the record of check_model_files.py ends with its success line
  [[ -f "$1" && "$(tail -n 1 "$1")" == "all weight files identical" ]]
}

check_files() {  # RECORD FOLDER REPO [--revision REV]: compare with the published hashes, keep the record
  local record="$1" status=0
  shift
  "$PYTHON" "$SRC/setup/check_model_files.py" "$@" > "$record" || status=$?
  tail -n 2 "$record"
  [[ "$status" -eq 0 ]] || echo "[ERROR] a weight file differs or is missing; see $record" >&2
  return "$status"
}

hf_access() {  # REPO REVISION -> prints OK / GATED / PENDING / reason (src/setup/download.py access)
  download access "$1" "$2"
}

hf_model() {  # NAME: a Hugging Face row of configs/models.tsv
  local name="$1" repo rev dir record access
  repo="$(pinned "$name" repository)"
  rev="$(pinned "$name" revision)"
  dir="$REPO_ROOT/$(pinned "$name" folder)"
  record="$(pinned "$name" local_file)"
  echo "=== $name  ($repo @ ${rev:0:8})"
  access="$(hf_access "$repo" "$rev")"
  case "$access" in
    OK) ;;
    GATED) echo "[STOP] this account has not asked for access to $repo: ask on its Hugging Face page, then run again"
           return 1 ;;
    PENDING) echo "[STOP] the access request for $repo is still under review" \
                  "(https://huggingface.co/settings/gated-repos); run again once it is approved"
             return 1 ;;
    *) echo "[STOP] cannot read $repo: $access (log in first: hf auth login)"; return 1 ;;
  esac
  if [[ -f "$dir/$MODEL_REVISION_FILE" && "$(cat "$dir/$MODEL_REVISION_FILE")" == "$rev" ]] \
     && weights_identical "$dir/VERIFY.txt"; then
    echo "[SKIP] already downloaded and checked: $dir"
  elif [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "[CHECK] access granted; not downloaded yet ($dir)"
    return 0
  else
    echo "[INFO] downloading into $dir ($(free_gb "$REPO_ROOT/_external") GB free)"
    if ! download snapshot "$repo" "$rev" "$dir"; then
      echo "[ERROR] the download was interrupted or failed; run the same command again to continue" >&2
      return 1
    fi
    echo "$rev" > "$dir/$MODEL_REVISION_FILE"
    echo "[INFO] comparing every file with the hashes Hugging Face publishes"
    check_files "$dir/VERIFY.txt" "$dir" "$repo" --revision "$rev" || return 1
  fi
  echo "$dir" > "$LOCAL/$record"
  echo "[OK] folder recorded in .local/$record"
}

kaggle_gemma4b() {
  local handle record hashes who dir
  handle="$(pinned gemma4b repository)/$(pinned gemma4b revision)"
  record="$(pinned gemma4b local_file)"
  hashes="$(pinned gemma4b_hashes local_file)"
  echo "=== gemma4b  (Kaggle $handle)"
  [[ -x "$TOOLS_PY" ]] || { echo "[STOP] _external/tools-venv not found (it holds kagglehub)"; return 1; }
  if [[ -f "$LOCAL/$record" && -d "$(cat "$LOCAL/$record")" ]] && weights_identical "$LOCAL/$hashes"; then
    echo "[SKIP] already downloaded: $(cat "$LOCAL/$record")"
    return 0
  fi
  who="$("$TOOLS_PY" -c "import kagglehub; print(kagglehub.whoami())" 2>&1 | tail -n 1)" || true
  if [[ "$who" != *username* && "$who" != *"'"* ]]; then
    echo "[STOP] not logged in to Kaggle: create a Kaggle API token ($who)"
    return 1
  fi
  echo "[INFO] Kaggle account: $who"
  [[ "$CHECK_ONLY" -eq 0 ]] || { echo "[CHECK] logged in; not downloaded yet"; return 0; }
  dir="$(KAGGLEHUB_CACHE="$REPO_ROOT/$(pinned gemma4b folder)" "$TOOLS_PY" -c \
        "import kagglehub; print(kagglehub.model_download('$handle'))" | tail -n 1)" || {
    echo "[STOP] the download failed; a 403 means this account has not accepted the Gemma licence on Kaggle"
    return 1; }
  [[ -d "$dir" ]] || { echo "[ERROR] the download failed: $dir" >&2; return 1; }
  echo "$dir" > "$LOCAL/$record"
  # Kaggle version 1 predates four configuration files on Hugging Face; the weights must be identical.
  check_files "$LOCAL/$hashes" "$dir" "$(pinned gemma4b_hashes repository)" || return 1
  echo "[OK] folder recorded in .local/$record"
}

model_downloads() {
  LOCAL="$REPO_ROOT/.local"
  # the tools environment (kagglehub, PyPDF2); src/dataprep/steps.py names the same default for the MET list
  TOOLS_PY="${TOOLS_PYTHON:-$REPO_ROOT/_external/tools-venv/bin/python}"
  # hf_xet's high-performance mode roughly doubled the download speed (measured on the thesis machine: 335 -> 713
  # MB/min)
  export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
  mkdir -p "$LOCAL" "$REPO_ROOT/_external"
  local status=0
  [[ "$DO_GEMMA4" -eq 0 ]] || kaggle_gemma4b || status=1
  [[ "$DO_QWEN" -eq 0 ]] || hf_model qwen || status=1
  [[ "$DO_GEMMA27" -eq 0 ]] || hf_model gemma27b || status=1
  return "$status"
}

[[ "$POLYVORE" -eq 0 ]] || polyvore_downloads
[[ "$MODELS" -eq 0 ]] || model_downloads
