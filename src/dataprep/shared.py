"""Shared parts of the data-preparation and judge steps: the Polyvore and model locations, the split files, the
per-outfit seeds, reading a JSON object out of a model answer, the run records and the check of the data freeze (the
file helpers are in common/io.py).

Every model step seeds the random generators before each generation with outfit_seed(seed, step, set_id, attempt),
which depends only on the outfit and the attempt, not on the order or on an interruption, so every answer can be
generated again. Every step writes manifest_<step>.json: its arguments, the code revision, the software versions and
the Polyvore location. The steps after the freeze stop before they load a model unless the data folder is frozen and
unchanged (require_frozen; data_freeze.py writes the freeze).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # src/
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_json, sha256, utc_now, write_json  # noqa: E402

LOCAL = paths.LOCAL
PROMPTS = paths.PROMPTS
SPLITS = ("train", "valid", "test")


# ---------------------------------------------------------------- Polyvore files (the folder: paths.polyvore_root())
def images_dir() -> Path:
    return paths.polyvore_root() / paths.IMAGES


def split_file(split: str) -> Path:
    return paths.polyvore_root() / paths.DISJOINT / f"{split}.json"


def item_metadata_file() -> Path:
    return paths.polyvore_root() / paths.ITEM_METADATA


def model_dir(local_name: str, env: str, cli_value: str | None = None) -> Path:
    """Model folder from --model-dir, an environment variable or .local/<local_name> (scripts/download.sh)."""
    value = cli_value or os.environ.get(env) or paths.local_record(local_name)
    if not value:
        stop(None, f"model folder unknown: pass --model-dir, set {env} or write .local/{local_name}")
    return Path(value)


# The folder options of the data-preparation programs have no default: the formal data and the legacy
# comparison are different folders, and a default could silently point at the wrong one.
DATA_FOLDER_HINT = ("give the data folder explicitly, e.g. runs/dataprep_v1_clofix (the formal data; "
                    "docs/reproduce.md)")


def require_options(parser, args, *names: str) -> None:
    """Stop with a hint when one of the folder or file options *names* (argparse dest names) was not given."""
    missing = ["--" + n.replace("_", "-") for n in names if getattr(args, n, None) is None]
    if missing:
        parser.error(f"{' and '.join(missing)} must be given: {DATA_FOLDER_HINT}")


def with_data_dir(args: argparse.Namespace, before: str, purpose: str) -> argparse.Namespace:
    """args with data_dir, the data folder (TORS_DATA_DIR; paths.require_data_dir(purpose) stops without it), put
    before the argument `before` with the other folder arguments, where the manifests that record the arguments
    (the judges, the human audit) list it."""
    items = list(vars(args).items())
    at = [name for name, _ in items].index(before)
    return argparse.Namespace(**dict(items[:at] + [("data_dir", paths.require_data_dir(purpose))] + items[at:]))


# ---------------------------------------------------------------- data
def load_split(split: str) -> list[dict]:
    with open(split_file(split), encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        stop(None, f"unexpected structure in {split_file(split)}")
    return data


def select_records(records: list[dict], limit: int | None = None, ids_file: str | None = None,
                   seed: int = 42) -> list[dict]:
    """All records, the set_ids listed in ids_file, or a fixed random sample of `limit` records.

    The order of the split file is kept, so a pilot processes outfits in the same order as a full run.
    """
    if ids_file:
        with open(ids_file, encoding="utf-8") as f:
            wanted = {line.strip() for line in f if line.strip()}
        return [r for r in records if str(r.get("set_id")) in wanted]
    if limit:
        keep = set(random.Random(seed).sample(range(len(records)), min(limit, len(records))))
        return [r for i, r in enumerate(records) if i in keep]
    return records


# ---------------------------------------------------------------- seeds
def outfit_seed(base_seed: int, *keys: object) -> int:
    """Seed derived from the base seed and the outfit (and step, attempt...), independent of order and resume."""
    digest = hashlib.sha256(":".join([str(base_seed), *map(str, keys)]).encode()).hexdigest()
    return int(digest[:8], 16)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2 ** 32))
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- model answers
def first_json_object(text: str) -> str | None:
    """The text of the answer's first {...}, from its first "{" to the "}" that closes it (braces are counted,
    quotes are not); None when the answer has no "{" or the first one is never closed."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


# ---------------------------------------------------------------- run records
def software_versions() -> dict:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("torch", "transformers", "numpy", "pandas", "PIL"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "?")
        except ImportError:
            versions[name] = None
    try:
        import torch
        versions["cuda"] = torch.version.cuda
        versions["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    return versions


def clo_backup(results: Path) -> Path:
    """The copy of a CLO results file that clo_outliers.py makes before it corrects anything."""
    return Path(f"{results}.bak")


def clo_outlier_raw(clo_dir: Path, split: str) -> Path:
    """The raw model output of the CLO outlier correction of a split."""
    return Path(clo_dir) / f"clo_{split}_outlier_raw.jsonl"


def manifest_name(step: str) -> str:
    """The file in which write_manifest records a step."""
    return f"manifest_{step}.json"


def write_manifest(out_dir: str | Path, step: str, args: dict, extra: dict | None = None) -> Path:
    """Record what produced the outputs of one step: arguments, code version, software and inputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "step": step,
        "written_utc": utc_now(),
        "argv": sys.argv,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in args.items()},
        "git_commit": paths.git("rev-parse", "HEAD").strip(),
        "git_dirty_files": paths.git("status", "--short").strip().splitlines(),
        "software": software_versions(),
        "polyvore_root": str(paths.polyvore_root()),
    }
    if extra:
        manifest.update(extra)
    path = out_dir / manifest_name(step)
    write_json(path, manifest, indent=2, end="")
    return path


# ---------------------------------------------------------------- the data freeze (data_freeze.py writes it)
# The later steps check it before they load a model (require_frozen): the factor split, the context features, the
# judges and the human-audit sample; data_freeze.py check and require run the same check.
FREEZE_DIR = "freeze"
FREEZE_MANIFEST = "data_freeze_manifest.json"
SUMS = "SHA256SUMS"
FROZEN_DIRS = (paths.MET_LIST_FOLDER, paths.CLO_REFERENCE_FOLDER, paths.CLO_FOLDER,
               paths.MET_FOLDER, paths.TEMPERATURE_FOLDER, paths.DESCRIBE_FOLDER, ".done")
FROZEN_FILES = (paths.MET_REUSE_MANIFEST,)
ALLOW_ENV = "TORS_ALLOW_UNFROZEN"
PUBLISHED_DATA_ENV = "TORS_PUBLISHED_DATA"  # =1: the published data folder (not_published)


def repo_rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(paths.REPO_ROOT).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def frozen_files(data_dir: Path) -> list[str]:
    """Paths (relative, posix) of every file of steps 0-5 in the data folder."""
    names = []
    for folder in FROZEN_DIRS:
        root = data_dir / folder
        if root.is_dir():
            names += [p.relative_to(data_dir).as_posix() for p in root.rglob("*") if p.is_file()]
    names += [n for n in FROZEN_FILES if (data_dir / n).is_file()]
    return sorted(names)


def hash_all(data_dir: Path, names: list[str]) -> dict[str, str]:
    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
        return dict(zip(names, pool.map(lambda n: sha256(data_dir / n), names)))


# the frozen folders that the published data folder leaves out: their tables come from sources that may not be
# distributed (docs/data.md)
NOT_PUBLISHED_FOLDERS = (paths.MET_LIST_FOLDER, paths.CLO_REFERENCE_FOLDER)


def is_image(name: str) -> bool:
    """A collage image of the freeze (clo/collages_<split>_demo/, describe/collages_<split>/)."""
    parts = name.split("/")
    return parts[-1].lower().endswith((".jpg", ".jpeg", ".png")) and any(p.startswith("collages_") for p in parts[:-1])


def not_published(name: str) -> bool:
    """A frozen file that the published data folder leaves out: a collage image (Polyvore photos), or a file of the
    MET list or of the CLO tables."""
    return is_image(name) or name.split("/", 1)[0] in NOT_PUBLISHED_FOLDERS


def unchanged_text(data_dir: Path, manifest: dict, published_data: bool) -> str:
    if not published_data:
        return f"{manifest.get('files', 0):,} files unchanged"
    names = [line.split("  ", 1)[1] for line in (data_dir / FREEZE_DIR / SUMS).read_text(encoding="utf-8").splitlines()
             if line.strip()]
    left_out = [n for n in names if not_published(n)]
    n_images = sum(map(is_image, left_out))
    return (f"{len(names) - len(left_out):,} files unchanged ({n_images:,} collage images and "
            f"{len(left_out) - n_images} files of the MET list and the CLO tables not checked: --published-data)")


def verify(data_dir: Path, published_data: bool = False) -> tuple[str, list[str], dict]:
    """('ok' | 'changed' | 'unfrozen', problems, freeze manifest). published_data: leave out the files that the
    published data folder does not have (not_published)."""
    out = data_dir / FREEZE_DIR
    if not (out / FREEZE_MANIFEST).is_file() or not (out / SUMS).is_file():
        return "unfrozen", [f"{repo_rel(data_dir)} has no data freeze ({FREEZE_DIR}/{FREEZE_MANIFEST})"], {}
    manifest = read_json(out / FREEZE_MANIFEST)
    problems = []
    if manifest.get("qa_passed") is not True:
        problems.append("the freeze manifest does not record a passed QA")
    if sha256(out / SUMS) != manifest.get("sha256sums_sha256"):
        problems.append(f"{FREEZE_DIR}/{SUMS} differs from the one recorded in the manifest")
    listed = {}
    for line in (out / SUMS).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            listed[name] = digest
    current = set(frozen_files(data_dir))
    if published_data:
        listed = {n: h for n, h in listed.items() if not not_published(n)}
        current = {n for n in current if not not_published(n)}
    removed = sorted(set(listed) - current)
    added = sorted(current - set(listed))
    hashes = hash_all(data_dir, sorted(set(listed) & current))
    changed = sorted(n for n, h in hashes.items() if h != listed[n])
    for label, names in (("changed", changed), ("removed", removed), ("added", added)):
        if names:
            problems.append(f"{len(names)} frozen files {label} (e.g. {names[:3]})")
    return ("changed" if problems else "ok"), problems, manifest


def require_frozen(data_dir: Path | str, what: str, allow_unfrozen: bool = False,
                   published_data: bool = False) -> dict | None:
    """For a later step: stop unless the data folder is frozen and unchanged."""
    data_dir = Path(data_dir).resolve()
    status, problems, manifest = verify(data_dir, published_data)
    if status == "ok":
        print(f"[FREEZE] {what}: {repo_rel(data_dir)} frozen {manifest.get('frozen_utc')}, "
              f"{unchanged_text(data_dir, manifest, published_data)}")
        return manifest
    message = f"{what}: " + "; ".join(problems[:4])
    if allow_unfrozen or os.environ.get(ALLOW_ENV) == "1":
        print(f"[WARN] {message} -- going on (--allow-unfrozen or {ALLOW_ENV}=1; not for the formal runs)")
        return None
    stop(None, f"{message}. The formal runs need the frozen data folder (src/dataprep/data_freeze.py freeze); "
               f"pilots use --limit / --ids / --dry-run, tests --allow-unfrozen or {ALLOW_ENV}=1.")
