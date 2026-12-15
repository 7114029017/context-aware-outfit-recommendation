#!/usr/bin/env python3
"""Rebuild the collage images of a data-preparation run (the data folder TORS_DATA_DIR) from the Polyvore item images
and check every one against the run's freeze/SHA256SUMS.

A published data folder has no collages: they are made of Polyvore photos, which are not redistributed. The full
freeze check, the LLM judges and the human-audit forms need them. The collages are made with the steps' own code
(src/dataprep/vision_steps.py: item_images, make_collage), for the outfits listed in freeze/SHA256SUMS:
  clo/collages_<split>_demo/<set_id>.jpg   the collage given to the CLO step
  describe/collages_<split>/<set_id>.jpg   the collage given to the description step
make_collage has no randomness and Pillow is pinned, so the rebuilt files are byte-identical to the frozen ones.

Usage:
    TORS_DATA_DIR=DATA python scripts/tools/rebuild_collages.py
    ... --out-dir DIR       write the collages under DIR instead of the data folder (a test)
    ... --check-only        build nothing; check the collages that are present
    ... --splits test --limit 50

A collage that already exists is never rewritten, only checked. Exit 0 if every listed collage is present and
identical, 1 if one differs or is missing, 2 if blocked.
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.cli import stop  # noqa: E402
from common import paths  # noqa: E402
from common.io import sha256  # noqa: E402
from dataprep import shared as dp  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages


def collage_folder(step: str, split: str) -> str:
    """The folder of the collages of one step (clo, describe) and split, relative to the data folder."""
    folder = paths.clo_collages if step == "clo" else paths.describe_collages
    return folder(Path(), split).as_posix()


COLLAGE_FOLDERS = {collage_folder(step, split): (step, split) for step in ("clo", "describe") for split in dp.SPLITS}


def listed_collage(name: str) -> tuple[str, str, str] | None:
    """(step, split, set id) of a collage as freeze/SHA256SUMS lists it, or None for another file."""
    folder, _, file = name.rpartition("/")
    if folder in COLLAGE_FOLDERS and file.endswith(".jpg") and len(file) > len(".jpg"):
        return (*COLLAGE_FOLDERS[folder], file[: -len(".jpg")])
    return None


def listed_collages(data_dir: Path) -> dict[str, str]:
    """relative path -> SHA-256, for the collages in freeze/SHA256SUMS."""
    sums = data_dir / paths.FREEZE_FOLDER / "SHA256SUMS"
    if not sums.is_file():
        stop(STEP, f"{sums} not found: the data folder is not frozen")
    out = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            name = name.lstrip("*")
            if listed_collage(name):
                out[name] = digest
    return out


# --------------------------------------------------------------------- workers (forked after the globals are set)
_JOB: dict = {}


def _build(set_id: str) -> None:
    from dataprep import vision_steps as vs
    vs.make_collage(vs.item_images(_JOB["images_dir"], _JOB["items"][set_id]),
                    str(_JOB["collage_dir"] / f"{set_id}.jpg"))


def build_split(step: str, split: str, ids: list[str], out_root: Path, workers: int) -> None:
    from dataprep import vision_steps as vs
    collage_dir = out_root / collage_folder(step, split)
    collage_dir.mkdir(parents=True, exist_ok=True)
    items = {sid: iids for sid, iids in (vs.outfit_items(rec) for rec in dp.load_split(split)) if sid}
    _JOB.update(images_dir=str(dp.images_dir()), items=items, collage_dir=collage_dir)
    missing = [i for i in ids if items.get(i) is None]
    if missing:
        stop(STEP, f"{step} {split}: {len(missing)} listed outfits are not in the Polyvore split (first {missing[:3]})")
    if workers > 1 and len(ids) > 1:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            for _ in pool.imap_unordered(_build, ids, chunksize=64):
                pass
    else:
        for i in ids:
            _build(i)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, help="write the collages here instead of the data folder")
    ap.add_argument("--polyvore-root", type=Path, help="default: .local/polyvore_root.txt or $POLYVORE_ROOT")
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"], choices=["train", "valid", "test"])
    ap.add_argument("--limit", type=int, help="test: only the first N listed outfits of each step and split")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    data_dir = paths.require_data_dir("the collage rebuild (rebuild_collages.py)")
    out_root = (a.out_dir.expanduser().resolve() if a.out_dir else data_dir)
    if a.polyvore_root:
        os.environ["POLYVORE_ROOT"] = str(a.polyvore_root.expanduser().resolve())
    if not a.check_only and not dp.images_dir().is_dir():
        stop(STEP, f"Polyvore images not found under {dp.images_dir()} (bash scripts/download.sh --with-images)")
    listed = listed_collages(data_dir)
    plan: dict[tuple[str, str], list[str]] = {}
    for name in listed:
        step, split, set_id = listed_collage(name)
        if split in a.splits:
            plan.setdefault((step, split), []).append(set_id)
    total = {"identical": 0, "different": 0, "missing": 0, "built": 0}
    for (step, split), ids in sorted(plan.items()):
        ids = sorted(ids)[: a.limit] if a.limit else sorted(ids)
        folder = collage_folder(step, split)
        rel = lambda i: f"{folder}/{i}.jpg"
        todo = [i for i in ids if not (out_root / rel(i)).is_file()]
        if todo and not a.check_only:
            print(f"[REBUILD] {step} {split}: building {len(todo)} of {len(ids)} collages", flush=True)
            build_split(step, split, todo, out_root, a.workers)
            total["built"] += len(todo)
        bad = []
        for i in ids:
            p = out_root / rel(i)
            if not p.is_file():
                total["missing"] += 1
                bad.append(f"missing {rel(i)}")
            elif sha256(p) == listed[rel(i)]:
                total["identical"] += 1
            else:
                total["different"] += 1
                bad.append(f"different {rel(i)}")
        print(f"[CHECK] {step} {split}: {len(ids) - len(bad)} of {len(ids)} identical to freeze/SHA256SUMS"
              + (f"; first problems: {bad[:3]}" if bad else ""), flush=True)
    n = sum(total[k] for k in ("identical", "different", "missing"))
    print(f"[REBUILD] {total['identical']} of {n} collages identical to the freeze ({total['built']} built, "
          f"{total['different']} different, {total['missing']} missing) under {out_root}")
    if total["different"]:
        print("[REBUILD] a differing collage is never rewritten: delete it and run the command again")
    return 0 if total["identical"] == n else 1


if __name__ == "__main__":
    sys.exit(main())
