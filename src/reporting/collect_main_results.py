#!/usr/bin/env python3
"""Collect the evaluation results of the ten main units of a run into one CP and one CIR table.

For each condition (original, context) and seed 1-5, the unit folder <run-root>/main/<condition>_seed<seed> must hold a
passed training and evaluation of exactly that unit: the manifests must agree on the condition, the feature file, the
seed, 100 epochs and the full splits, and the training manifest, both checkpoints and both result files must still
have the SHA-256 the evaluation recorded.

Writes to --out-dir: results_cp.csv and results_cir.csv (the units' result rows, seed by seed, original before
context) and run_index.csv (the manifests of every unit, relative to the repository when they are inside it).
src/training/main.sh runs it after the ten units; reproduction level 1 (src/reporting/recompute_tables.py) runs it
again on a published run.

Usage:
    python src/reporting/collect_main_results.py --run-root runs/<run> --out-dir runs/<run>/main/collected
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.cli import stop  # noqa: E402
from common.io import read_csv, sha256, write_rows  # noqa: E402
from common import run_layout  # noqa: E402
from common.units import MAIN_VARIANTS, SEEDS, VARIANTS  # noqa: E402
from common import paths  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages



def verify_input(path: Path, expected: str, name: str) -> None:
    if not path.is_file() or not isinstance(expected, str) or len(expected) != 64:
        stop(STEP, f"missing {name} or its recorded SHA-256: {path}")
    if sha256(path) != expected:
        stop(STEP, f"{name} differs from its recorded SHA-256: {path}")


def portable_run_path(path: Path) -> str:
    """The path relative to the repository when the run is inside it, otherwise absolute."""
    resolved = path.expanduser().resolve()
    try:
        return str(resolved.relative_to(paths.REPO_ROOT))
    except ValueError:
        return str(resolved)


def checked_unit_manifests(run: Path, label: str, seed: int) -> None:
    """Stops unless the evaluation and training manifests of unit <label>_seed<seed> (folder run) describe exactly this
    unit and the training manifest, both checkpoints and both result files still have the SHA-256 the evaluation
    recorded."""
    source_variant, feature = VARIANTS[label]
    ev = run / run_layout.EVALUATION
    mf = ev / run_layout.EVALUATION_MANIFEST
    if not mf.is_file():
        stop(STEP, f"missing evaluation manifest: {mf}")
    obj = json.loads(mf.read_text(encoding="utf-8"))
    if obj.get("status") != "passed" or obj.get("variant_label") != label or int(obj.get("seed", -1)) != seed:
        stop(STEP, f"the evaluation manifest is not this unit's: {mf}")
    train_path = run / run_layout.FULL_TRAIN_MANIFEST
    if not train_path.is_file():
        stop(STEP, f"missing training manifest: {train_path}")
    training = json.loads(train_path.read_text(encoding="utf-8"))
    if not (training.get("status") == "passed" and training.get("variant_label") == label
            and training.get("variant") == source_variant and training.get("outfit_feat_name") == feature
            and int(training.get("seed", -1)) == seed and training.get("epochs") == 100
            and training.get("full_train_split") is True and training.get("full_valid_split") is True
            and obj.get("source_variant") == source_variant and obj.get("outfit_feat_name") == feature):
        stop(STEP, f"the training and evaluation manifests do not describe this unit: {run}")
    verify_input(train_path, obj.get("training_manifest_sha256"), "training manifest")
    for ckpt, field in ((run_layout.CP_BEST_CKPT, "cp_checkpoint_sha256"),
                        (run_layout.CIR_BEST_CKPT, "cir_checkpoint_sha256")):
        if obj.get(field) != training.get(field):
            stop(STEP, f"the two manifests record different checkpoints: {run / ckpt}")
        verify_input(run / ckpt, obj.get(field), ckpt)
    verify_input(ev / run_layout.RESULTS_CP, obj.get("results_cp_sha256"), "CP results")
    verify_input(ev / run_layout.RESULTS_CIR, obj.get("results_cir_sha256"), "CIR results")


def unit_result_rows(run: Path, label: str, seed: int) -> tuple[dict, dict]:
    """The one CP and the one CIR result row of unit <label>_seed<seed> (folder run) over all queries."""
    source_variant, _ = VARIANTS[label]
    ev = run / run_layout.EVALUATION
    cp_rows = [r for r in read_csv(ev / run_layout.RESULTS_CP)
               if r.get("variant") == source_variant and r.get("subset_tag") == "all"
               and int(r.get("seed", -1)) == seed]
    cir_rows = [r for r in read_csv(ev / run_layout.RESULTS_CIR)
                if r.get("variant") == source_variant and r.get("subset_tag") == "all"
                and int(r.get("seed", -1)) == seed and r.get("run_tag") == "full_retrain"]
    if len(cp_rows) != 1 or len(cir_rows) != 1:
        stop(STEP, f"expected one CP and one CIR row: {run}")
    return cp_rows[0], cir_rows[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", required=True, help="the run folder (its ten main units are in main/)")
    ap.add_argument("--out-dir", help="default: <run-root>/main/collected")
    args = ap.parse_args()
    args.out_dir = args.out_dir or run_layout.main_collected(args.run_root)

    base = Path(args.run_root).expanduser() / run_layout.MAIN
    base = (base if base.is_absolute() else paths.REPO_ROOT / base).resolve()
    out = Path(args.out_dir).expanduser()
    out = (out if out.is_absolute() else paths.REPO_ROOT / out).resolve()

    cp, cir, index = [], [], []
    for seed in SEEDS:
        for label in MAIN_VARIANTS:
            run = base / run_layout.unit_name(label, seed)
            checked_unit_manifests(run, label, seed)
            cp_row, cir_row = unit_result_rows(run, label, seed)
            cp.append(cp_row)
            cir.append(cir_row)
            index.append({"variant": label, "seed": seed,
                          "training_manifest": portable_run_path(run / run_layout.FULL_TRAIN_MANIFEST),
                          "evaluation_manifest": portable_run_path(run / run_layout.EVALUATION
                                                                   / run_layout.EVALUATION_MANIFEST)})

    write_rows(out / run_layout.RESULTS_CP, cp)
    write_rows(out / run_layout.RESULTS_CIR, cir)
    write_rows(out / "run_index.csv", index)
    print(f"[OK] collected {len(cp)} CP rows and {len(cir)} CIR rows -> {out}")


if __name__ == "__main__":
    main()
