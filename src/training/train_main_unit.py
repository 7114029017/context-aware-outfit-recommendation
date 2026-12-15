#!/usr/bin/env python3
"""Train one main unit: CP for 100 epochs, then CIR for 100 epochs initialised from it, for one text condition and
one seed, on the full Polyvore Outfits training and validation splits (the main experiment).

Reads the feature files of the data folder (TORS_DATA_DIR) and the four upstream feature files, the Polyvore data,
and the training behaviour (TORS_TRAINING_BEHAVIOR, default corrected). Writes to --out-dir: cp_best_ckpt.pt and
cir_best_ckpt.pt (the epochs with the best validation FITB accuracy), cp_full_train.log, cir_full_train.log and
full_train_manifest.json (settings, environment, data source, the changes made to the working copy, best epochs and
accuracies, checkpoint SHA-256). A CUDA GPU is required; context seed 1 takes about 2.8 hours on an NVIDIA RTX PRO 6000
Blackwell. src/training/main.sh runs the ten main units; scripts/level2_retrain_one_unit.sh retrains one of them.

Usage:
    TORS_DATA_DIR=DATA python src/training/train_main_unit.py --polyvore-root PATH --variant context --seed 1 \\
        --out-dir runs/<run>/main/context_seed1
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
from common import units  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256, utc_stamp, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--polyvore-root", help="Polyvore Outfits folder (default: .local/polyvore_root.txt)")
    ap.add_argument("--variant", choices=units.MAIN_VARIANTS, default="context")
    ap.add_argument("--seed", type=int, choices=units.SEEDS, default=1)
    ap.add_argument("--out-dir", help="output folder (default: runs/full_train_<variant>_seed<seed>_<UTC>)")
    ap.add_argument("--run-root", help="the run folder: the unit goes to its main/<variant>_seed<seed>/")
    args = ap.parse_args()
    if args.run_root:
        args.out_dir = args.out_dir or run_layout.unit_dir(args.run_root, args.variant, args.seed)

    paths.require_data_dir("the training")
    import torch
    if not torch.cuda.is_available():
        stop(STEP, "the training needs a CUDA GPU; torch.cuda.is_available() is False")
    polyvore = paths.polyvore_root(args.polyvore_root)
    paths.require_polyvore(polyvore, (f"{paths.DISJOINT}/{paths.TRAIN_SPLIT}", f"{paths.DISJOINT}/{paths.VALID_SPLIT}",
                                     paths.ITEM_METADATA))

    variant, outfit_feat = units.VARIANTS[args.variant]
    stamp = utc_stamp()
    out_dir = paths.resolve(args.out_dir or paths.RUNS / f"full_train_{args.variant}_seed{args.seed}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "classification": "main training unit: CP then CIR, full training and validation splits",
        "variant_label": args.variant,
        "variant": variant,
        "outfit_feat_name": outfit_feat,
        "seed": args.seed,
        "full_train_split": True,
        "full_valid_split": True,
        "epochs": 100,
        "cuda_available": bool(torch.cuda.is_available()),
        **model_copy.training_environment(outfit_feat),
    }
    try:
        with model_copy.temporary_copy("full_train_", polyvore, training=True) as work:
            manifest.update(work.records)
            feature_args = ["--seed", args.seed, "--variant", variant, "--outfit-feat-name", outfit_feat,
                            "--exp-root", work.exp]
            stage = {"variant": variant, "seed": args.seed, "subset": False}
            cp_log = out_dir / run_layout.CP_FULL_TRAIN_LOG
            cp_best = model_copy.train_stage(work, "cp", feature_args, **stage, log=cp_log)
            cp_saved = out_dir / run_layout.CP_BEST_CKPT
            shutil.copy2(cp_best, cp_saved)
            cir_log = out_dir / run_layout.CIR_FULL_TRAIN_LOG
            cir_best = model_copy.train_stage(work, "cir", [*feature_args, "--pretrained-cp-ckpt", cp_best], **stage,
                                              log=cir_log)
            cir_saved = out_dir / run_layout.CIR_BEST_CKPT
            shutil.copy2(cir_best, cir_saved)

        cp_obj = torch.load(cp_saved, map_location="cpu", weights_only=False)
        cir_obj = torch.load(cir_saved, map_location="cpu", weights_only=False)
        manifest.update({
            "status": "passed",
            "cp_best_epoch": cp_obj.get("epoch"),
            "cp_best_acc": cp_obj.get("best_acc"),
            "cir_best_epoch": cir_obj.get("epoch"),
            "cir_best_acc": cir_obj.get("best_acc"),
            "cp_checkpoint_sha256": sha256(cp_saved),
            "cir_checkpoint_sha256": sha256(cir_saved),
            "cp_checkpoint": str(cp_saved),
            "cir_checkpoint": str(cir_saved),
            "cp_stdout_log": str(cp_log),
            "cir_stdout_log": str(cir_log),
        })
        print(json.dumps({k: manifest[k] for k in ("status", "variant_label", "seed", "cp_best_epoch", "cp_best_acc",
                                                   "cir_best_epoch", "cir_best_acc", "gpu")}
                         | {"output": str(out_dir)}, ensure_ascii=False, indent=2))
    finally:
        write_json(out_dir / run_layout.FULL_TRAIN_MANIFEST, manifest, indent=2)


if __name__ == "__main__":
    main()
