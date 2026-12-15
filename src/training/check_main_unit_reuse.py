#!/usr/bin/env python3
"""Decide whether a trained main unit in a run folder can be kept instead of being trained again.

src/training/main.sh calls it with --run-root for every main unit before the unit is trained, so that a run can be
started again after an interruption. A passed status alone is not enough: the manifest must describe a full main
unit of the requested condition and seed, the unit must have been trained with the current data folder and training
behaviour, and both checkpoints must still have their recorded SHA-256. No model is loaded.

Usage:
    TORS_DATA_DIR=DATA python src/training/check_main_unit_reuse.py --unit-dir UNIT --variant context --seed 1
    TORS_DATA_DIR=DATA python src/training/check_main_unit_reuse.py --run-root RUN --variant context --seed 1

Exit 0 when the unit can be kept; otherwise the reason is printed and the exit code is 1. With --run-root, a unit
whose folder does not exist yet gives exit 4 (train it), and a unit folder that cannot be kept gives exit 3.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common import units  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--unit-dir", help="the unit folder")
    where.add_argument("--run-root", help="the run folder: the unit is its main/<variant>_seed<seed>/")
    ap.add_argument("--variant", required=True, choices=units.MAIN_VARIANTS)
    ap.add_argument("--seed", type=int, required=True, choices=units.SEEDS)
    args = ap.parse_args()
    if args.unit_dir:
        check_unit(Path(args.unit_dir).expanduser().resolve(), args.variant, args.seed, code=1)
        return
    unit_dir = run_layout.unit_dir(Path(args.run_root).expanduser().resolve(), args.variant, args.seed)
    if not unit_dir.exists():
        sys.exit(4)
    check_unit(unit_dir, args.variant, args.seed, code=3)


INCOMPLETE = "Use a new --run-root, or inspect and remove only that unit folder."


def check_unit(unit_dir: Path, variant_label: str, seed: int, code: int) -> None:
    """Stop with `code` unless the unit in unit_dir can be kept."""
    hint = f"\nincomplete unit folder: {unit_dir}\n{INCOMPLETE}" if code == 3 else ""
    path = unit_dir / run_layout.FULL_TRAIN_MANIFEST
    if not path.is_file():
        stop(STEP, f"missing training manifest: {path}{hint}", code=code)
    obj = json.loads(path.read_text(encoding="utf-8"))
    variant, feature = units.VARIANTS[variant_label]
    expected = {
        "status": "passed", "variant_label": variant_label, "variant": variant, "outfit_feat_name": feature,
        "seed": seed, "epochs": 100, "full_train_split": True, "full_valid_split": True,
        "source_modified_in_repository": False,
    }
    for k, expected_value in expected.items():
        if obj.get(k) != expected_value:
            stop(STEP, f"{path}: {k} expected {expected_value!r}, got {obj.get(k)!r}{hint}", code=code)
    mismatch = paths.data_source_mismatch(obj)
    if mismatch:
        stop(STEP, f"{path}: {mismatch}{hint}", code=code)
    for ckpt, key in ((run_layout.CP_BEST_CKPT, "cp_checkpoint_sha256"),
                      (run_layout.CIR_BEST_CKPT, "cir_checkpoint_sha256")):
        p = unit_dir / ckpt
        expected_sha = obj.get(key)
        if not p.is_file() or p.stat().st_size == 0:
            stop(STEP, f"missing or empty checkpoint: {p}{hint}", code=code)
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            stop(STEP, f"the manifest records no SHA-256 for {p}{hint}", code=code)
        if sha256(p) != expected_sha:
            stop(STEP, f"the checkpoint no longer matches the SHA-256 in the manifest: {p}{hint}", code=code)
    print(f"[REUSE VERIFIED] {variant_label} seed{seed}: full data, 100 epochs; both checkpoint SHA-256 match")


if __name__ == "__main__":
    main()
