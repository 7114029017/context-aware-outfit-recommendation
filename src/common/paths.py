"""Locations used by the pipeline: the repository folders, the data folder and the upstream feature files.

Every folder of the repository is defined here, relative to the repository root, so that no other module needs to
know the layout.

Data folder (TORS_DATA_DIR)
    The generated data that the training and the analyses read. Each step writes one sub-folder named after it
    (the *_FOLDER names below; scripts/prepare_data.sh runs them in order); the frozen record, the scores of the
    two judges and the human audit are sub-folders as well. A relative path is taken from the repository root. The
    variable is read when a location in the data folder is asked for (data_dir() and the functions after it), not
    when this module is imported, so a program may set it after its imports. A step that reads the data calls
    require_data_dir(), which stops when the variable is not set. A program that reads a second data folder
    (data_freeze.py --legacy-data-dir, a test copy) joins the same names to it.

Polyvore Outfits
    The dataset folder: --polyvore-root, else $POLYVORE_ROOT, else the folder that scripts/download.sh records in
    .local/polyvore_root.txt (polyvore_root()). The names of its files are defined below.

Upstream feature files
    The four feature files published with the upstream model code: item images, item text, item categories and the
    original outfit titles. Their folder is TORS_UPSTREAM_FEATURES when that is set, else the folder that
    scripts/download.sh records in .local/upstream_features_root.txt, else data/upstream_features/.

Feature folder of the training
    The model code reads all eight feature files from one folder. features_dir() (<data folder>/fashionclip_data)
    holds links to the four upstream files and to the four context feature files of the data folder;
    prepare_features() creates them, or replaces links that point elsewhere.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from common import cli
from common import training_behavior
from common.io import sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
JUDGE_CODE = SRC / "judge"
HUMAN_AUDIT_CODE = SRC / "human_audit"
SCRIPTS = REPO_ROOT / "scripts"
CONFIGS = REPO_ROOT / "configs"
PROMPTS = CONFIGS / "prompts"
JUDGE_PROMPTS = PROMPTS / "judge"
MODELS = CONFIGS / "models.tsv"  # the downloaded models and data, at their pinned versions (scripts/download.sh)
DATA = REPO_ROOT / "data"
SPLIT_IDS = DATA / "splits"
REFERENCES = DATA / "references"  # tables that are not distributed: each user obtains them (docs/data.md)
CLO_SOURCES = REFERENCES / "clo_sources"  # the five CLO transcriptions of src/dataprep/clo_reference.py
THESIS_CLO_TABLES = REFERENCES / "clo"  # the garment and ensemble CLO tables of the thesis
THESIS_MET_LIST = REFERENCES / "met" / "adult_activity_compendium_sorted_2024.json"  # the MET list of the thesis
RESTORE_MAP = DATA / "restore_map.json"  # the map of the third-party text left out (scripts/tools/restore_text.py)
RESULTS = REPO_ROOT / "results"
FROZEN = RESULTS / "frozen"
ENVIRONMENT = REPO_ROOT / "environment"
RUNS = REPO_ROOT / "runs"
# the published runs and the formal data folder (the same names in src/common/common.sh): the run with the corrected
# training behaviour, the one with the published code unchanged
PUBLISHED_RUN = RUNS / "full_20261025T021859Z"
LEGACY_RUN = RUNS / "full_20261018T110611Z"
FORMAL_DATA = RUNS / "dataprep_v1_clofix"
LOCAL = REPO_ROOT / ".local"  # locations on this machine, written by scripts/download.sh (not in git)
WORK = REPO_ROOT / ".work"  # temporary working copies of the model code (not in git; common/model_copy.py)
THIRD_PARTY_MODEL = REPO_ROOT / "third_party" / "outfit_transformer"  # the upstream model code
MODEL_SCRIPTS = SRC / "training" / "model"  # the training and evaluation scripts that run next to it

# Feature files: the item images, item text and item categories of the upstream code, and the context feature file
# of the data folder (with the full description)
IMAGE_FEATURES = "img_feats_fashionClip.pkl"
TEXT_FEATURES = "encoded_title_description_distiluse-base-multilingual-cased-v2.pkl"
CATEGORY_FEATURES = "encoded_category_distiluse-base-multilingual-cased-v2.pkl"
CONTEXT_FEATURES = "encoded_NewoutfitUrlTitle_en_fashionClip.pkl"
UPSTREAM_FEATURE_FILES = (
    IMAGE_FEATURES,
    TEXT_FEATURES,
    CATEGORY_FEATURES,
    "encoded_outfitUrlTitle_en_fashionClip.pkl",
)
CONTEXT_FEATURE_FILES = (
    CONTEXT_FEATURES,
    "encoded_no_weather_outfitUrlTitle_en_fashionClip.pkl",
    "encoded_no_occasion_outfitUrlTitle_en_fashionClip.pkl",
    "encoded_no_style_outfitUrlTitle_en_fashionClip.pkl",
)


# Sub-folders of a data folder. The first eight are written by the data preparation, one per step and named after it
# (the step's marker in .done/ has the same name); the frozen record by src/dataprep/data_freeze.py.
MET_LIST_FOLDER = "met_list"
CLO_REFERENCE_FOLDER = "clo_reference"
CLO_FOLDER = "clo"
MET_FOLDER = "met"
TEMPERATURE_FOLDER = "temperature"
DESCRIBE_FOLDER = "describe"
WOS_FOLDER = "wos"
CONTEXT_FEATURES_FOLDER = "features"
FREEZE_FOLDER = "freeze"
JUDGE_FOLDER = "judge"  # the scores of the two judges, written by the programs in JUDGE_CODE
HUMAN_AUDIT_FOLDER = "human_audit"  # the human audit (src/human_audit/)
PRACTICE_FOLDER = "human_audit_practice"  # the practice forms of the human audit; round n > 1 adds n
AUDIT_IMAGES = "images"  # the pictures copied next to a human-audit form
GENERATED_FILE = "new_polyvore_outfit_titles.json"  # the merged descriptions, in DESCRIBE_FOLDER
ABLATION_FILE = "new_polyvore_outfit_titles_with_ablation.json"  # the descriptions without one factor, in WOS_FOLDER
# Files of the data-preparation steps and of the freeze
MET_CANDIDATES_FILE = "met_candidates_full.json"
WOS_FILE = "wos_split_results.jsonl"
RAW_SUFFIX = "_raw.jsonl"  # <step>_<split><suffix>: the raw model answers
CLO_RESULTS_SUFFIX = "_clo_results.jsonl"  # in CLO_FOLDER
MET_SUFFIX = "_met.json"  # in MET_FOLDER
TEMPERATURE_SUFFIX = "_temperature.json"  # in TEMPERATURE_FOLDER
TEST_TEMPERATURE = "test_temperature.json"
ENSEMBLE_CLO = "ensemble_clo.json"
SINGLE_ITEMS_CLO = "single_items_clo.json"
MET_REUSE_MANIFEST = "manifest_reuse_met.json"
LEGACY_COMPARISON = "legacy_comparison.csv"
FREEZE_SUMMARY = "data_freeze_summary.md"
ACTIVITY_DISTRIBUTION = "activity_distribution.csv"
REVOKED = "REVOKED.txt"
# Files of the human audit, in HUMAN_AUDIT_FOLDER (the A35-A43 names are kept: the frozen record names them)
AUDIT_SAMPLING_FRAME = "A35_human_audit_30_sampling_frame.csv"
AUDIT_SELECTED_CASES = "A36_human_audit_30_selected_cases.csv"
AUDIT_MANUAL_TEMPLATE = "A38_human_audit_30_manual_results_template.csv"
AUDIT_MANUAL_RESULTS = "A38_human_audit_30_manual_results.csv"
AUDIT_MODEL_HUMAN_METRICS = "A39_human_audit_30_model_human_score_metrics.csv"
AUDIT_ITEM_DISAGREEMENT = "A40_human_audit_30_item_disagreement.csv"
AUDIT_SAMPLE_SCORES = "A41_human_audit_30_sample_score_summary.csv"
AUDIT_COVERAGE_SUMMARY = "A42_human_audit_30_coverage_summary.csv"
AUDIT_INTERPRETATION = "A43_human_audit_30_interpretation.txt"
AUDIT_REVIEWER_AGREEMENT = "human_audit_30_reviewer_agreement.csv"
THESIS_AUDIT_SCORE_METRICS = "T30_human_audit30_model_human_score_metrics.csv"
THESIS_AUDIT_ITEM_DISAGREEMENT = "T31_human_audit30_item_disagreement.csv"
AUDIT_FORM = "form.html"  # the frozen form template (src/human_audit/templates/)
THESIS_TABLES = "圖表_figures_tables"  # the folder of the thesis's figures and tables in the human-audit folder

# Polyvore Outfits
POLYVORE_RECORD = "polyvore_root.txt"  # in .local/
FASHIONCLIP_RECORD = "fashionclip_root.txt"  # in .local/
NOMIC_MODEL_RECORD = "nomic_model_root.txt"  # in .local/
NOMIC_CODE_RECORD = "nomic_code_root.txt"  # in .local/
COMPENDIUM_RECORD = "compendium_pdf.txt"  # in .local/
MODEL_REVISION_FILE = "REVISION.txt"  # in a downloaded model folder: the revision scripts/download.sh fetched
POLYVORE_ENV = "POLYVORE_ROOT"
DISJOINT = "disjoint"  # the split: <split>.json, fill_in_blank_<split>.json, compatibility_<split>.txt
IMAGES = "images"  # <item id>.jpg
IMAGES_COMPLETE = ".complete"  # in IMAGES, written by scripts/download.sh --with-images: "<SHA-256> <count> images"
ITEM_METADATA = "polyvore_item_metadata.json"
OUTFIT_TITLES = "polyvore_outfit_titles.json"
CATEGORIES = "categories.csv"
# Files of a split folder (DISJOINT)
TRAIN_SPLIT = "train.json"
VALID_SPLIT = "valid.json"
TEST_SPLIT = "test.json"
FITB_TEST = "fill_in_blank_test.json"
COMPATIBILITY_TEST = "compatibility_test.txt"
COMPATIBILITY_VALID = "compatibility_valid.txt"


def git(*args: str) -> str:
    """The output of a git command in the repository, as git prints it ("" when it fails)."""
    try:
        done = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True)
    except OSError:
        return ""
    return done.stdout if done.returncode == 0 else ""


def downloaded_revision(model_dir: str | Path) -> str | None:
    """The revision scripts/download.sh recorded in a model folder (None when it did not download it)."""
    record = Path(model_dir) / MODEL_REVISION_FILE
    return record.read_text(encoding="utf-8").strip() if record.is_file() else None


def resolve(value: str | Path) -> Path:
    """An absolute path; a relative one is taken from the repository root."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def model(name: str) -> dict[str, str]:
    """The row of configs/models.tsv named name: source, repository, revision, folder, local_file, sha256, used_by."""
    lines = MODELS.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    for line in lines[1:]:
        row = dict(zip(header, line.split("\t")))
        if row["name"] == name:
            return row
    raise KeyError(f"{name} is not a row of {MODELS}")


def model_pin(name: str) -> str:
    """repository@revision of a row of configs/models.tsv, as the manifests record it."""
    row = model(name)
    return f"{row['repository']}@{row['revision']}"


def local_record(name: str) -> str:
    """The text of .local/<name> (a location on this machine, written by scripts/download.sh), or ""."""
    record = LOCAL / name
    return record.read_text(encoding="utf-8").strip() if record.is_file() else ""


def local_location(name: str, default: Path) -> Path:
    """The folder recorded in .local/<name>, or default when there is no record.

    The recorded path is used as written (not resolved), because the feature links compare link targets as text."""
    value = local_record(name)
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def recorded_folder(record: str, value: str | Path | None = None, env: str | None = None) -> Path | None:
    """A location on this machine, as every program finds it: the given value (a command-line option, relative to the
    working folder), else the environment variable env, else the one recorded in .local/<record> by
    scripts/download.sh (relative to the repository root); resolved; None when none is set."""
    value = value or (os.environ.get(env, "").strip() if env else "")
    if value:
        return Path(value).expanduser().resolve()
    record_text = local_record(record)
    return resolve(record_text) if record_text else None


def known_polyvore_root(value: str | Path | None = None) -> Path | None:
    """The Polyvore Outfits folder: the given one (--polyvore-root), else $POLYVORE_ROOT, else the one recorded in
    .local/polyvore_root.txt; None when none is set."""
    return recorded_folder(POLYVORE_RECORD, value, POLYVORE_ENV)


def polyvore_root(value: str | Path | None = None) -> Path:
    """known_polyvore_root(value); stops when no folder is set."""
    root = known_polyvore_root(value)
    if root is None:
        cli.stop(None, "Polyvore data not found: pass --polyvore-root or run scripts/download.sh")
    return root


def require_polyvore(root: Path, names) -> None:
    """Stop when one of the named files, relative to the Polyvore folder, is missing."""
    for name in names:
        if not (root / name).is_file():
            cli.stop(None, f"missing Polyvore file: {root / name}")


UPSTREAM_FEATURES = (Path(os.environ["TORS_UPSTREAM_FEATURES"]).expanduser()
                     if os.environ.get("TORS_UPSTREAM_FEATURES", "").strip()
                     else local_location("upstream_features_root.txt", DATA / "upstream_features"))


def data_dir() -> Path | None:
    """The data folder: TORS_DATA_DIR as it is set now (a relative path is taken from the repository root), or None
    when it is not set; stops when it is set to something that is not a folder."""
    value = os.environ.get("TORS_DATA_DIR", "").strip()
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    if not path.is_dir():
        cli.stop(None, f"TORS_DATA_DIR is not a folder: {path}")
    return path


def in_data(*parts: str) -> Path:
    """A location in the data folder. Without a data folder it is in a folder that does not exist, so that a step
    that only reports missing inputs reports it; require_data_dir() stops a step that needs the data."""
    return (data_dir() or REPO_ROOT / ".data_dir_not_set").joinpath(*parts)


def clo_results() -> Path:
    """The CLO results of the data folder (one file per split)."""
    return in_data(CLO_FOLDER)


def met_results() -> Path:
    """The MET results of the data folder (one file per split)."""
    return in_data(MET_FOLDER)


def temperature_dir() -> Path:
    """The temperature references of the data folder (one file per split)."""
    return in_data(TEMPERATURE_FOLDER)


def met_candidates() -> Path:
    """The MET candidate list of the data folder (data-preparation step 0)."""
    return in_data(MET_LIST_FOLDER, MET_CANDIDATES_FILE)


def generated_titles() -> Path:
    """The merged descriptions of the data folder."""
    return in_data(DESCRIBE_FOLDER, GENERATED_FILE)


def ablation_titles() -> Path:
    """The descriptions without one factor (no_weather, no_occasion, no_style), of the data folder."""
    return in_data(WOS_FOLDER, ABLATION_FILE)


def wos_split_results() -> Path:
    """Each description split into its weather, occasion and style fragments (data-preparation step 6), of the
    data folder."""
    return in_data(WOS_FOLDER, WOS_FILE)


def features_dir() -> Path:
    """The feature folder of the training in the data folder: links to the eight feature files (prepare_features()
    makes them)."""
    return in_data("fashionclip_data")


def clo_collages(data: Path, split: str) -> Path:
    """The collages the CLO step looks at: <data folder>/clo/collages_<split>_demo."""
    return Path(data) / CLO_FOLDER / f"collages_{split}_demo"


def describe_collages(data: Path, split: str) -> Path:
    """The collages the description step looks at: <data folder>/describe/collages_<split>."""
    return Path(data) / DESCRIBE_FOLDER / f"collages_{split}"


def audit_collage(name: str) -> str:
    """Where a human-audit form shows a collage, relative to the form: images/collage_<name>."""
    return f"{AUDIT_IMAGES}/collage_{name}"


def thesis_table(human_audit: Path, name: str) -> Path:
    """A table of the thesis, as the human-audit folder keeps it (THESIS_TABLES/tables/<name>)."""
    return Path(human_audit) / THESIS_TABLES / "tables" / name


def require_data_dir(purpose: str = "this step") -> Path:
    """The data folder; stops with a message when TORS_DATA_DIR is not set."""
    path = data_dir()
    if path is None:
        cli.stop(None, f"{purpose} reads the generated data: set TORS_DATA_DIR to the data folder")
    return path


def prepare_features() -> Path:
    """features_dir(), after creating its links to the eight feature files (or replacing links that point
    elsewhere)."""
    data = require_data_dir("the training")
    sources = [UPSTREAM_FEATURES / n for n in UPSTREAM_FEATURE_FILES]
    sources += [data / CONTEXT_FEATURES_FOLDER / n for n in CONTEXT_FEATURE_FILES]
    missing = [str(src) for src in sources if not src.is_file()]
    if missing:
        cli.stop(None, "missing feature file(s): " + ", ".join(missing)
                 + " (the four upstream files come with the download option --with-upstream-features; the four of the "
                   "data folder's features/ are rebuilt by src/dataprep/encode_context.py, docs/reproduce.md)")
    features = features_dir()
    features.mkdir(exist_ok=True)
    for src in sources:
        link = features / src.name
        if link.is_symlink() and Path(os.readlink(link)) == src:
            continue
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink(src, link)
    return features


def data_source(feature_names=CONTEXT_FEATURE_FILES) -> dict:
    """The record of the data a unit is trained or evaluated with: the data folder, the SHA-256 of the given
    feature files and the training behaviour (TORS_TRAINING_BEHAVIOR)."""
    data = require_data_dir("the training and the evaluation")
    features = prepare_features()
    return {"data_dir": str(data),
            "feature_sha256": {n: sha256(features / n) for n in feature_names},
            "training_behavior": training_behavior.current()}


def data_source_mismatch(manifest: dict, features: bool = True) -> str | None:
    """Why a unit's manifest records other data or another training behaviour than the current setting, or None
    when it matches. Units of different data or behaviour are never evaluated, reused or combined together.
    features=False checks the training behaviour only (retrain_one_unit.py lists another feature file as a
    difference of its comparison)."""
    recorded = manifest.get("data_source")
    if not isinstance(recorded, dict):
        return "the unit's manifest records no data source"
    behavior = recorded.get("training_behavior")
    if behavior != training_behavior.current():
        return (f"the unit was trained with the {behavior} training behaviour, but "
                f"{training_behavior.ENV} is {training_behavior.current()}")
    if not features:
        return None
    current = data_source(tuple(recorded.get("feature_sha256", {})))
    if recorded.get("feature_sha256") != current["feature_sha256"]:
        return (f"the unit used the feature files of {recorded.get('data_dir')}; those of the current data folder "
                f"{current['data_dir']} have a different SHA-256")
    return None
