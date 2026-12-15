#!/usr/bin/env python3
"""Smoke training: the CP -> CIR chain of a main unit on a few outfits for one epoch, to check on the GPU that the
code, the data and the features work together. Its numbers are not comparable with a full unit.

Uses the first --train-outfits outfits of the training split and the first --valid-outfits of the validation split,
--epochs epochs and --num-workers data-loader workers (the working copy's config is changed for these settings).
Reads the same inputs as src/training/train_main_unit.py. Writes to --out-dir: cp_smoke_ckpt.pt, cir_smoke_ckpt.pt,
cp_smoke.log, cir_smoke.log, smoke_subset_ids.txt and smoke_manifest.json. scripts/smoke_test.sh runs it with the
defaults (context, seed 1, 200 + 100 outfits, 1 epoch), which takes about a minute.

Usage:
    TORS_DATA_DIR=DATA python src/training/train_smoke_unit.py --polyvore-root PATH [--variant context] [--seed 1] \\
        [--train-outfits 200] [--valid-outfits 100] [--epochs 1] [--num-workers 0] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import model_copy  # noqa: E402
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common import units  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256, utc_stamp, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages


def first_set_ids(polyvore: Path, split: str, n: int) -> list[str]:
    data = json.loads((polyvore / paths.DISJOINT / f"{split}.json").read_text(encoding="utf-8"))
    return [str(x["set_id"]) for x in data[:n]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--polyvore-root", help="Polyvore Outfits folder (default: .local/polyvore_root.txt)")
    ap.add_argument("--variant", choices=units.MAIN_VARIANTS, default="context")
    ap.add_argument("--seed", type=int, choices=units.SEEDS, default=1)
    ap.add_argument("--train-outfits", type=int, default=200)
    ap.add_argument("--valid-outfits", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out-dir", help="output folder (default: runs/smoke_<variant>_seed<seed>_<UTC>)")
    ap.add_argument("--run-root", help="the run folder: the unit goes to its smoke_<variant>_seed<seed>/")
    args = ap.parse_args()
    if args.run_root:
        args.out_dir = args.out_dir or run_layout.smoke_unit_dir(args.run_root, args.variant, args.seed)
    if args.epochs < 1:
        stop(STEP, "--epochs must be at least 1")

    paths.require_data_dir("the smoke training")
    import torch
    if not torch.cuda.is_available():
        stop(STEP, "the smoke training needs a CUDA GPU; torch.cuda.is_available() is False")
    polyvore = paths.polyvore_root(args.polyvore_root)
    paths.require_polyvore(polyvore, (f"{paths.DISJOINT}/{paths.TRAIN_SPLIT}", f"{paths.DISJOINT}/{paths.VALID_SPLIT}",
                                     f"{paths.DISJOINT}/{paths.COMPATIBILITY_VALID}",
                                      f"{paths.DISJOINT}/fill_in_blank_valid.json", paths.ITEM_METADATA))

    variant, outfit_feat = units.VARIANTS[args.variant]
    stamp = utc_stamp()
    out_dir = paths.resolve(args.out_dir or paths.RUNS / f"smoke_{args.variant}_seed{args.seed}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "classification": "smoke training (not comparable with a full unit)",
        "git_head": paths.git("rev-parse", "HEAD").strip(),
        "variant_label": args.variant,
        "variant": variant,
        "outfit_feat_name": outfit_feat,
        "seed": args.seed,
        "train_outfits": args.train_outfits,
        "valid_outfits": args.valid_outfits,
        "epochs": args.epochs,
        "num_workers": args.num_workers,
        **model_copy.training_environment(outfit_feat),
    }
    try:
        with model_copy.temporary_copy("smoke_train_", polyvore, training=True) as work:
            manifest.update(work.records)
            # the smoke settings, in the working copy's config only
            model_copy.edit_config(work.src, {"epochs = 100": f"epochs = {args.epochs}",
                                              "num_workers = multiprocessing.cpu_count()":
                                                  f"num_workers = {args.num_workers}"},
                                   "set the smoke settings in the working copy's config")

            subset = work.folder / "smoke_subset_ids.txt"
            ids = (first_set_ids(polyvore, "train", args.train_outfits)
                   + first_set_ids(polyvore, "valid", args.valid_outfits))
            subset.write_text("\n".join(ids) + "\n", encoding="utf-8")
            shutil.copy2(subset, out_dir / "smoke_subset_ids.txt")

            feature_args = ["--seed", args.seed, "--subset-ids-path", subset, "--variant", variant,
                            "--outfit-feat-name", outfit_feat, "--exp-root", work.exp]
            stage = {"variant": variant, "seed": args.seed, "subset": True, "what": "smoke training"}
            cp_log = out_dir / "cp_smoke.log"
            cp_ckpt = model_copy.train_stage(work, "cp", feature_args, **stage, log=cp_log)
            cir_log = out_dir / "cir_smoke.log"
            cir_ckpt = model_copy.train_stage(work, "cir", [*feature_args, "--pretrained-cp-ckpt", cp_ckpt], **stage,
                                              log=cir_log)

            cp_out, cir_out = out_dir / "cp_smoke_ckpt.pt", out_dir / "cir_smoke_ckpt.pt"
            shutil.copy2(cp_ckpt, cp_out)
            shutil.copy2(cir_ckpt, cir_out)
        manifest.update({"status": "passed",
                         "cp_checkpoint_sha256": sha256(cp_out), "cir_checkpoint_sha256": sha256(cir_out),
                         "cp_log": str(cp_log), "cir_log": str(cir_log),
                         "cp_checkpoint": str(cp_out), "cir_checkpoint": str(cir_out)})
        print(json.dumps({k: manifest[k] for k in ("status", "variant_label", "seed", "epochs", "train_outfits",
                                                   "valid_outfits", "gpu")}
                         | {"output": str(out_dir)}, ensure_ascii=False, indent=2))
    finally:
        write_json(out_dir / "smoke_manifest.json", manifest, indent=2)


if __name__ == "__main__":
    main()
