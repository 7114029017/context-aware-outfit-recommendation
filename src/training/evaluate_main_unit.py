#!/usr/bin/env python3
"""Evaluate one main unit on the Polyvore Outfits test split from its two checkpoints: CP AUC and FITB accuracy,
CIR Recall@1/3/5/10/30/50 (the main experiment; docs/results.md maps the outputs to the manuscript).

Checks first that the unit passed training, that its manifest is a full main unit (variant, feature file, seed 1-5,
100 epochs, full splits), that it was trained with the current data folder and training behaviour, and that both
checkpoints still have their recorded SHA-256. Then runs evaluate_cp.py and evaluate_cir.py (run tag full_retrain)
in a working copy of the model code. An existing evaluation is kept when its manifest and result files still match
the unit (the run is skipped).

Reads --unit-dir (full_train_manifest.json, cp_best_ckpt.pt, cir_best_ckpt.pt), the feature files of the data folder
(TORS_DATA_DIR) and the Polyvore test split. Writes to --out-dir (default <unit-dir>/evaluation): results_cp.csv,
results_cir.csv, cp_evaluate.log, cir_evaluate.log and evaluation_manifest.json (metrics and the SHA-256 of the
inputs and results). About 5 minutes on a GPU.

Usage:
    TORS_DATA_DIR=DATA TORS_TRAINING_BEHAVIOR=corrected python src/training/evaluate_main_unit.py \\
        --polyvore-root PATH --unit-dir runs/<run>/main/context_seed1 [--out-dir DIR] [--eval-device auto|cuda|cpu]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import model_copy  # noqa: E402
from common import run_layout  # noqa: E402
from common import paths  # noqa: E402
from common import standard_decoder  # noqa: E402
from common import units  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_csv, sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages


def select_one(rows: list[dict], variant: str, seed: int, *, cir: bool) -> dict:
    """The one result row of this unit (CIR: the run tag full_retrain); ValueError when there is not exactly one."""
    candidates = [row for row in rows if row.get("variant") == variant and int(row.get("seed", -1)) == seed
                  and row.get("subset_tag") == "all"]
    if cir:
        tagged = [r for r in candidates if r.get("run_tag") == "full_retrain"]
        if tagged:
            candidates = tagged
    if len(candidates) != 1:
        raise ValueError(f"expected exactly one evaluation row for variant={variant}, seed={seed}, "
                         f"cir={cir}; got {len(candidates)}")
    return candidates[0]


def existing_is_current(out_dir: Path, training: dict, manifest_path: Path, eval_device: str) -> bool:
    """True when out_dir holds a passed evaluation of exactly this unit whose result files are unchanged."""
    done = out_dir / run_layout.EVALUATION_MANIFEST
    if not done.is_file():
        return False
    old = json.loads(done.read_text(encoding="utf-8"))

    def unchanged(name: str, key: str) -> bool:
        p, expected = out_dir / name, old.get(key)
        return (p.is_file() and p.stat().st_size > 0 and isinstance(expected, str) and len(expected) == 64
                and sha256(p) == expected)

    variant, outfit_feat = units.VARIANTS[training["variant_label"]]
    seed = int(training["seed"])
    if not (old.get("status") == "passed" and old.get("variant_label") == training["variant_label"]
            and old.get("source_variant") == variant and old.get("outfit_feat_name") == outfit_feat
            and int(old.get("seed", -1)) == seed
            and old.get("training_manifest_sha256") == sha256(manifest_path)
            and old.get("cp_checkpoint_sha256") == training["cp_checkpoint_sha256"]
            and old.get("cir_checkpoint_sha256") == training["cir_checkpoint_sha256"]
            and (eval_device == "auto" or old.get("eval_device") == eval_device)
            and unchanged(run_layout.RESULTS_CP, "results_cp_sha256")
            and unchanged(run_layout.RESULTS_CIR, "results_cir_sha256")):
        return False
    try:  # the hashed files must also hold this unit's rows
        select_one(read_csv(out_dir / run_layout.RESULTS_CP), variant, seed, cir=False)
        select_one(read_csv(out_dir / run_layout.RESULTS_CIR), variant, seed, cir=True)
    except (ValueError, KeyError):
        return False
    return True


def unit_folder(ap: argparse.ArgumentParser, args: argparse.Namespace) -> Path:
    """The unit folder: --unit-dir, or the unit of --variant and --seed in --run-root."""
    if args.unit_dir:
        return paths.resolve(args.unit_dir)
    if args.variant is None or args.seed is None:
        ap.error("--run-root needs --variant and --seed")
    return paths.resolve(run_layout.unit_dir(args.run_root, args.variant, args.seed))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--polyvore-root", help="Polyvore Outfits folder (default: .local/polyvore_root.txt)")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--unit-dir", help="the unit folder, e.g. runs/<run>/main/context_seed1")
    where.add_argument("--run-root", help="the run folder: the unit is its main/<variant>_seed<seed>/ (with "
                       "--variant and --seed)")
    ap.add_argument("--variant", choices=units.MAIN_VARIANTS, help="with --run-root: the unit's variant")
    ap.add_argument("--seed", type=int, choices=units.SEEDS, help="with --run-root: the unit's seed")
    ap.add_argument("--out-dir", help="default: <unit-dir>/evaluation")
    ap.add_argument("--eval-device", choices=["auto", "cuda", "cpu"], default="auto")
    args = ap.parse_args()
    unit_dir = unit_folder(ap, args)

    paths.require_data_dir("the evaluation")
    manifest_path = unit_dir / run_layout.FULL_TRAIN_MANIFEST
    if not manifest_path.is_file():
        stop(STEP, f"missing training manifest: {manifest_path}")
    training = json.loads(manifest_path.read_text(encoding="utf-8"))
    if training.get("status") != "passed":
        stop(STEP, "the unit did not pass training (status is not 'passed')")
    variant_label = str(training.get("variant_label"))
    if variant_label not in units.MAIN_VARIANTS:
        stop(STEP, f"unknown variant_label: {variant_label}")
    variant, outfit_feat = units.VARIANTS[variant_label]
    seed = int(training["seed"])
    if not (training.get("variant") == variant and training.get("outfit_feat_name") == outfit_feat
            and seed in units.SEEDS and training.get("epochs") == 100
            and training.get("full_train_split") is True and training.get("full_valid_split") is True):
        stop(STEP, "the training manifest is not a full main unit (variant, feature, seed, epochs, splits)")
    mismatch = paths.data_source_mismatch(training)
    if mismatch:
        stop(STEP, mismatch)
    cp_ckpt, cir_ckpt = unit_dir / run_layout.CP_BEST_CKPT, unit_dir / run_layout.CIR_BEST_CKPT
    for p, field in ((cp_ckpt, "cp_checkpoint_sha256"), (cir_ckpt, "cir_checkpoint_sha256")):
        if not p.is_file():
            stop(STEP, f"missing checkpoint: {p}")
        expected = training.get(field)
        if not isinstance(expected, str) or len(expected) != 64 or sha256(p) != expected:
            stop(STEP, f"checkpoint is not the one the training manifest records: {p}")

    polyvore = paths.polyvore_root(args.polyvore_root)
    paths.require_polyvore(polyvore, (f"{paths.DISJOINT}/{paths.TRAIN_SPLIT}", f"{paths.DISJOINT}/{paths.TEST_SPLIT}",
                                     f"{paths.DISJOINT}/{paths.FITB_TEST}",
                                      paths.ITEM_METADATA))
    out_dir = paths.resolve(args.out_dir or unit_dir / run_layout.EVALUATION)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / run_layout.EVALUATION_MANIFEST
    if existing_is_current(out_dir, training, manifest_path, args.eval_device):
        print(f"[SKIP VERIFIED] existing evaluation matches the unit's manifest, checkpoints and result files: {done}")
        return
    if done.is_file():
        print(f"[RE-EVALUATE] existing evaluation is stale or incomplete: {done}", flush=True)

    device = model_copy.evaluation_device(args.eval_device)
    result = {
        "status": "started",
        "variant_label": variant_label,
        "source_variant": variant,
        "outfit_feat_name": outfit_feat,
        "seed": seed,
        "training_manifest": str(manifest_path),
        "training_manifest_sha256": sha256(manifest_path),
        "cp_checkpoint_sha256": sha256(cp_ckpt),
        "cir_checkpoint_sha256": sha256(cir_ckpt),
        "eval_device": device,
        "model_code": "third_party/outfit_transformer + src/training/model",
        "source_modified_in_repository": False,
        "data_source": paths.data_source((outfit_feat,)),
        "cp_decoder": standard_decoder.MANIFEST,
    }
    with model_copy.temporary_copy("main_eval_", polyvore, training=False, cpu=device == "cpu") as work:
        model_copy.link_checkpoints(work.exp, variant, seed, {"cp": cp_ckpt, "cir": cir_ckpt}, subset=False)
        feature_args = ["--seed", seed, "--exp-root", work.exp, "--variant", variant, "--outfit-feat-name", outfit_feat]
        model_copy.stream([sys.executable, "evaluate_cp.py", *feature_args], work.src,
                          out_dir / run_layout.CP_EVALUATE_LOG)
        model_copy.stream([sys.executable, "evaluate_cir.py", *feature_args, "--run-tag", "full_retrain"], work.src,
                          out_dir / run_layout.CIR_EVALUATE_LOG)
        cp_src, cir_src = model_copy.results_file(work.exp, "cp"), model_copy.results_file(work.exp, "cir")
        if not cp_src.is_file() or not cir_src.is_file():
            stop(STEP, "the evaluation scripts wrote no results file", 1)
        try:
            cp_row = select_one(read_csv(cp_src), variant, seed, cir=False)
            cir_row = select_one(read_csv(cir_src), variant, seed, cir=True)
        except ValueError as exc:
            stop(STEP, str(exc), 1)
        shutil.copy2(cp_src, out_dir / run_layout.RESULTS_CP)
        shutil.copy2(cir_src, out_dir / run_layout.RESULTS_CIR)
        result.update({
            "status": "passed",
            "cp": {key: float(cp_row[key]) for key in units.CP_METRICS},
            "cir": {key: float(cir_row[key]) for key in units.CIR_METRICS},
            "results_cp_sha256": sha256(out_dir / run_layout.RESULTS_CP),
            "results_cir_sha256": sha256(out_dir / run_layout.RESULTS_CIR),
        })
        write_json(done, result, indent=2)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
