"""Shared paths and helpers of the supplementary and extension analyses.

The supplementary analyses (supplementary/) only read files that are in the repository, in the data folder
(TORS_DATA_DIR) or downloaded by scripts/download.sh. They use no GPU and do not modify a run's results; only
checklist_coverage.py loads a model (a text embedding model, on the CPU).

The extensions (extensions/) regenerate manuscript analyses that the 35 training units do not produce. They run after
a full run has PASSED, read its saved checkpoints and outputs, and never write into the run's training, evaluation or
statistics results; the code used by the 35 units is not changed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_json  # noqa: E402
from common.units import MAIN_VARIANTS, SEEDS, VARIANTS  # noqa: E402


SPLIT_NAMES = ("train", "valid", "test")
# main/<unit>: (evaluator variant, outfit feature file)
MAIN_UNITS = {run_layout.unit_name(c, s): VARIANTS[c] for c in MAIN_VARIANTS for s in SEEDS}


def prepared_features() -> Path:
    """The feature folder of the training (common.paths.features_dir): with a data folder its links are made first
    (common.paths.prepare_features); without one, the location, in a folder that does not exist."""
    return paths.prepare_features() if paths.data_dir() is not None else paths.features_dir()


def load_temperatures() -> dict[str, tuple[str, dict]]:
    """set_id -> (split, record) from the temperature files; duplicated records are identical."""
    out: dict[str, tuple[str, dict]] = {}
    for split in SPLIT_NAMES:
        for record in read_json(paths.temperature_dir() / f"{split}{paths.TEMPERATURE_SUFFIX}"):
            out.setdefault(str(record["set_id"]), (split, record))
    return out


def data_and_polyvore(polyvore_arg: str | None, what: str) -> Path:
    """Stops unless the data folder is set and the Polyvore root (--polyvore-root, else common.paths) has the
    categories; returns the Polyvore root. `what` names the analysis in the message."""
    paths.require_data_dir(what)
    poly = paths.polyvore_root(polyvore_arg)
    paths.require_polyvore(poly, (paths.CATEGORIES,))
    return poly


def same_data_source(manifest: dict, unit: Path) -> None:
    """Stop when a run unit was trained on other data than the current source (common.paths)."""
    mismatch = paths.data_source_mismatch(manifest)
    if mismatch:
        stop(None, f"{unit}: {mismatch}")


def passed_run(run_root: Path) -> Path:
    """A completed full run folder; stops unless its RUN_STATUS is PASSED."""
    run_root = run_root.expanduser().resolve()
    state = run_layout.run_status(run_root) or "missing"
    if state != run_layout.PASSED:
        stop(None, f"{run_root}: RUN_STATUS is {state}, not PASSED")
    return run_root


def output_dir(path: Path, run_root: Path | None = None) -> Path:
    """Resolved output folder; never inside the run's own results (only under <run>/extensions/)."""
    out = path.expanduser().resolve()
    inside = run_root is not None and out.is_relative_to(run_root)
    if inside and not out.is_relative_to(run_root / run_layout.EXTENSIONS):
        stop(None, f"output {out} would be inside the run's results; use <run>/extensions/")
    out.mkdir(parents=True, exist_ok=True)
    return out


def safe_out_dir(path: Path) -> Path:
    """Resolved folder for figures with Polyvore photos: outside the repository, under runs/ or under _external/."""
    out = path.expanduser().resolve()
    allowed = (paths.RUNS, paths.REPO_ROOT / "_external")
    if out.is_relative_to(paths.REPO_ROOT) and not any(out.is_relative_to(a) for a in allowed):
        stop(None, f"{out} is inside the repository; the figures contain Polyvore photos. "
                   "Use a folder outside the repository, under runs/ or under _external/.")
    out.mkdir(parents=True, exist_ok=True)
    return out


def font(size: int, bold: bool = False):
    """DejaVu Sans (bold) of the given size, else Pillow's default font."""
    from PIL import ImageFont
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for folder in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/Library/Fonts"):
        path = Path(folder) / name
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def run_location(path: Path, run_root: Path | None) -> str:
    """A file as a manifest names it: <run>/... inside the run, relative inside the repository, else its name."""
    if run_root and path.is_relative_to(run_root):
        return f"<run>/{path.relative_to(run_root)}"
    return str(path.relative_to(paths.REPO_ROOT)) if path.is_relative_to(paths.REPO_ROOT) else path.name


def checked_polyvore(arg: str | None, needed: str | None = paths.TEST_SPLIT) -> Path:
    """The Polyvore root (paths.known_polyvore_root: --polyvore-root, $POLYVORE_ROOT or the recorded one); stops when
    there is none or its disjoint split lacks the file `needed`."""
    polyvore = paths.known_polyvore_root(arg)
    if polyvore is None or (needed and not (polyvore / paths.DISJOINT / needed).is_file()):
        stop(None, "Polyvore root not found; pass --polyvore-root or run bash scripts/download.sh")
    return polyvore


def start_reevaluation(folder: str, eval_device: str, run_root: Path, out_dir: Path | None,
                       polyvore_arg: str | None):
    """The start of the steps that evaluate the run's models again (main_cir_per_query, text_swap): the GPU unless
    eval_device is "cpu", the PASSED run, the output folder (default <run>/extensions/<folder>) and the Polyvore root.
    Returns torch, the run folder, the output folder and the Polyvore root."""
    import torch
    if eval_device == "cuda" and not torch.cuda.is_available():
        stop(None, "CUDA is not available; this step needs the GPU (or --eval-device cpu)")
    run_root = passed_run(run_root)
    out = output_dir(out_dir or run_root / run_layout.EXTENSIONS / folder, run_root)
    return torch, run_root, out, checked_polyvore(polyvore_arg)
