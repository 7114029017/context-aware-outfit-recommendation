#!/usr/bin/env python3
"""Reuse the MET candidate list and the MET results of one data-preparation run in another.

The MET step does not read the CLO values (src/dataprep/met_select.py picks the activity from the collage and the
candidate list), so a run that differs only in its CLO reference tables can take the MET of a finished run instead of
computing the same thing again (about two days). The formal data were made this way: the run with the corrected CLO
tables took the MET of the run with the thesis's tables.

The script copies met_list/ and met/ (without the collages_<split>_demo folders) and the .done markers met_list and
met_<split>, after checking that the source run finished them and that the target holds no different MET files, and
records every copied file with its SHA-256 in manifest_reuse_met.json. scripts/prepare_data.sh then skips the
finished steps and runs the temperatures, the descriptions (about half a day) and the steps after them.

Usage (only when neither run is being written; see their .done/ folders):
    python scripts/tools/reuse_met.py --from RUN_WITH_MET --to TARGET_RUN
    bash scripts/prepare_data.sh --out-dir TARGET_RUN --clo-reference-dir TARGET_RUN/clo_reference
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dataprep import shared as dp  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

MARKERS = (paths.MET_LIST_FOLDER, *(f"met_{s}" for s in dp.SPLITS))
NEEDED = (f"{paths.MET_LIST_FOLDER}/{paths.MET_CANDIDATES_FILE}",
          *(f"{paths.MET_FOLDER}/{s}{paths.MET_SUFFIX}" for s in dp.SPLITS))


def files_to_copy(src: Path) -> list[Path]:
    """met_list/ and met/ of the source, relative paths, without the MET collages."""
    out = []
    for folder in (paths.MET_LIST_FOLDER, paths.MET_FOLDER):
        for path in sorted((src / folder).rglob("*")):
            rel = path.relative_to(src)
            if path.is_file() and not any(part.startswith("collages_") for part in rel.parts):
                out.append(rel)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", type=Path, required=True, help="finished data-preparation run (MET done)")
    ap.add_argument("--to", dest="dst", type=Path, required=True,
                    help="run that takes its MET (e.g. the corrected-CLO run)")
    args = ap.parse_args()
    src, dst = args.src.resolve(), args.dst.resolve()
    if src == dst:
        stop(STEP, "--from and --to are the same folder")
    unfinished = [m for m in MARKERS if not (src / ".done" / m).is_file()]
    missing = [n for n in NEEDED if not (src / n).is_file()]
    if unfinished or missing:
        stop(STEP, f"{src} has not finished MET: missing markers {unfinished}, files {missing}")
    if not dst.is_dir():
        stop(STEP, f"target run not found: {dst}")
    files = files_to_copy(src)
    clash = [str(r) for r in files if (dst / r).exists() and sha256(dst / r) != sha256(src / r)]
    clash += [m for m in MARKERS if (dst / ".done" / m).exists() and not (dst / paths.MET_FOLDER).is_dir()]
    if clash:
        stop(STEP, f"{dst} already has different MET files or markers ({clash[:5]}); not overwriting")
    copied = {}
    for rel in files:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dst / rel)
        copied[str(rel)] = sha256(dst / rel)
    (dst / ".done").mkdir(exist_ok=True)
    for m in MARKERS:
        shutil.copy2(src / ".done" / m, dst / ".done" / m)
    dp.write_manifest(dst, "reuse_met", vars(args), {
        "source_run": str(src), "markers_copied": list(MARKERS), "files_sha256": copied,
        "reason": "MET does not use CLO; the target run takes the MET of the source run",
    })
    print(f"[REUSE] {len(copied)} MET files and markers {', '.join(MARKERS)} copied from {src} to {dst}")
    print(f"[NEXT] bash scripts/prepare_data.sh --out-dir {dst} "
          f"--clo-reference-dir {dst / paths.CLO_REFERENCE_FOLDER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
