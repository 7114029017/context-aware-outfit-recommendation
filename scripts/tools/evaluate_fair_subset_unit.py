#!/usr/bin/env python3
"""Evaluate one completed fair-subset unit again from its saved checkpoints, without training, and compare the three
result files with the ones the unit recorded.

Checks the unit's record first: its status, the SHA-256 of both checkpoints, the subset ID file (default
RUN/ablation/fair_subset_reconstruction/fair_subset_ids.txt), the feature file of the data folder (TORS_DATA_DIR)
and the training behaviour (TORS_TRAINING_BEHAVIOR); it stops (exit 2) when one differs. Then runs evaluate_cp.py and
evaluate_cir.py in a working copy of the model code, as src/training/train_fair_subset_unit.py does after training.
Nothing in the run folder is written.

Writes to --out-dir (empty or new, outside the unit folder): results_cp_subset.csv,
results_cir_subset.csv, detail_cir_subset.csv, cp_evaluate.log, cir_evaluate.log and
evaluation_check.json.

Usage:
    TORS_DATA_DIR=<RUN/data_source.txt> TORS_TRAINING_BEHAVIOR=<RUN/training_behavior.txt> \\
    python scripts/tools/evaluate_fair_subset_unit.py --polyvore-root PATH --unit-dir RUN/ablation/runs/context_seed1 \\
        --out-dir DIR [--subset-ids FILE] [--eval-device auto|cuda|cpu]

Exit 0 when the three files are identical to the unit's (expected with the same GPU type and software); 1 when one
differs, with the largest metric difference in the check (for example on the CPU).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import model_copy  # noqa: E402
from common import run_layout  # noqa: E402
from common import paths  # noqa: E402
from common import training_behavior  # noqa: E402
from common import units  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import relative_path, sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

RESULT_FILES = (run_layout.RESULTS_CP_SUBSET, run_layout.RESULTS_CIR_SUBSET, run_layout.DETAIL_CIR_SUBSET)


def one_row(path: Path, columns: tuple[str, ...], variant: str, feat: str, seed: int) -> dict[str, float]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1 or (rows[0].get("variant"), rows[0].get("outfit_feat_name"), rows[0].get("subset_tag"),
                          int(rows[0].get("seed", -1))) != (variant, feat, "subset", seed):
        stop(STEP, f"unexpected evaluation rows in {path}")
    return {c: float(rows[0][c]) for c in columns}


@dataclass
class RecordedUnit:
    """A completed fair-subset unit as its manifest records it: the manifest and its identity, the condition (label,
    source variant, feature file), the seed and the SHA-256 of its three result files."""
    manifest: dict
    identity: dict
    label: str
    seed: int
    variant: str
    feat: str
    recorded: dict[str, str]


def recorded_unit(unit_dir: Path) -> RecordedUnit:
    """The unit's record; stops unless the unit is complete, its condition and feature file agree, both checkpoints
    have the recorded SHA-256 and it records the evaluation of the three result files."""
    mpath = unit_dir / run_layout.FAIR_SUBSET_RUN_MANIFEST
    if not mpath.is_file():
        stop(STEP, f"no fair_subset_run_manifest.json in {unit_dir}")
    m = json.loads(mpath.read_text(encoding="utf-8"))
    ident = m.get("identity") or {}
    if m.get("status") != "passed_candidate_source":
        stop(STEP, f"the unit is not complete (status {m.get('status')!r})")
    label, seed = ident.get("variant"), ident.get("seed")
    if label not in units.VARIANTS or not isinstance(seed, int):
        stop(STEP, f"unknown condition or seed in the record: {label!r}, {seed!r}")
    variant, feat = units.VARIANTS[label]
    if (ident.get("source_variant"), ident.get("feature_file")) != (variant, feat):
        stop(STEP, "the record's condition and feature file do not match")
    for name, key in ((run_layout.CP_BEST_CKPT, "cp"), (run_layout.CIR_BEST_CKPT, "cir")):
        p = unit_dir / name
        if not p.is_file() or sha256(p) != (m.get(key) or {}).get("sha256"):
            stop(STEP, f"checkpoint missing or not the recorded one: {p}")
    recorded = (m.get("evaluation") or {}).get("sha256") or {}
    if set(recorded) != set(RESULT_FILES):
        stop(STEP, "the unit records no evaluation of the three result files")
    return RecordedUnit(m, ident, label, seed, variant, feat, recorded)


def checked_unit_inputs(unit: RecordedUnit, unit_dir: Path, subset_ids: str | None,
                        polyvore_root: str | None) -> tuple[Path, Path]:
    """The subset ID file and the Polyvore folder; stops unless the subset file, the training behaviour and the feature
    file are the ones the unit used and the Polyvore files are there."""
    ident, feat = unit.identity, unit.feat
    subset = (paths.resolve(subset_ids) if subset_ids
              else unit_dir.parents[1] / run_layout.FAIR_SUBSET_RECONSTRUCTION / run_layout.FAIR_SUBSET_IDS)
    if not subset.is_file() or sha256(subset) != ident.get("candidate_id_sha256"):
        stop(STEP, f"subset ID file missing or not the one the unit used: {subset}")
    # units of the archived behaviour record no behaviour
    behavior = (ident.get("training_behavior") or {}).get("behavior", training_behavior.ARCHIVED)
    if behavior != training_behavior.current():
        stop(STEP,
             f"the unit was trained with the {behavior} training behaviour; set {training_behavior.ENV}={behavior}")
    features = paths.prepare_features()
    want = {Path(k).name: v for k, v in (ident.get("feature_sha256") or {}).items()}.get(feat)
    if not (features / feat).is_file() or sha256(features / feat) != want:
        stop(STEP, f"{feat} of the data folder {paths.data_dir()} is not the one the unit used; "
                   "set TORS_DATA_DIR to the run's data folder (RUN/data_source.txt)")
    polyvore = paths.polyvore_root(polyvore_root)
    for name in (f"{paths.DISJOINT}/{paths.TRAIN_SPLIT}", f"{paths.DISJOINT}/{paths.TEST_SPLIT}", paths.ITEM_METADATA):
        if not (polyvore / name).is_file():
            stop(STEP, f"Polyvore file missing: {polyvore / name}")
    return subset, polyvore


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--polyvore-root", help="Polyvore Outfits folder (default: .local/polyvore_root.txt)")
    ap.add_argument("--unit-dir", required=True,
                    help=f"RUN/{run_layout.ablation_unit_dir(Path(), '<variant>', '<seed>').as_posix()}")
    ap.add_argument("--out-dir", required=True, help="empty or new folder outside the unit folder")
    ap.add_argument("--subset-ids", help="default: RUN/ablation/fair_subset_reconstruction/fair_subset_ids.txt")
    ap.add_argument("--eval-device", choices=["auto", "cuda", "cpu"], default="auto")
    args = ap.parse_args()

    paths.require_data_dir("the evaluation")
    unit_dir = paths.resolve(args.unit_dir)
    unit = recorded_unit(unit_dir)
    label, seed, variant, feat, recorded = unit.label, unit.seed, unit.variant, unit.feat, unit.recorded
    subset, polyvore = checked_unit_inputs(unit, unit_dir, args.subset_ids, args.polyvore_root)
    out = paths.resolve(args.out_dir)
    if out == unit_dir or unit_dir in out.parents:
        stop(STEP, "--out-dir must be outside the unit folder (nothing in the run is written)")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        stop(STEP, f"--out-dir is not empty: {out}")

    import torch
    device = model_copy.evaluation_device(args.eval_device)
    with model_copy.temporary_copy("fair_eval_", polyvore, training=False, cpu=device == "cpu") as work:
        checkpoints = {"cp": unit_dir / run_layout.CP_BEST_CKPT, "cir": unit_dir / run_layout.CIR_BEST_CKPT}
        model_copy.link_checkpoints(work.exp, variant, seed, checkpoints, subset=True)
        unit_args = model_copy.subset_unit_args(seed, variant, feat, subset, work.exp)
        model_copy.evaluate_subset_unit(work.src, unit_args, out, echo=False)
        shutil.copy2(model_copy.results_file(work.exp, "cp"), out / RESULT_FILES[0])
        shutil.copy2(model_copy.results_file(work.exp, "cir"), out / RESULT_FILES[1])

    same = {n: sha256(out / n) == recorded[n] for n in RESULT_FILES}
    ev = unit.manifest["evaluation"]
    cp = one_row(out / RESULT_FILES[0], units.CP_METRICS, variant, feat, seed)
    cir = one_row(out / RESULT_FILES[1], units.CIR_METRICS, variant, feat, seed)
    diffs = {k: abs(cp[k] - float(ev["cp"][k])) for k in units.CP_METRICS}
    diffs.update({k: abs(cir[k] - float(ev["cir"][k])) for k in units.CIR_METRICS})
    unit_rel = relative_path(unit_dir, paths.REPO_ROOT, resolve=True)
    check = {"unit": unit_rel, "variant": label, "seed": seed, "eval_device": device, "torch": torch.__version__,
             "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
             "identical_to_recorded": same, "all_identical": all(same.values()),
             "max_abs_metric_difference": max(diffs.values()), "metric_differences": diffs, "metrics": {**cp, **cir}}
    write_json(out / "evaluation_check.json", check, indent=2)
    if check["all_identical"]:
        print(f"[EVALUATE] {unit_rel} on {device}: the three result files are identical to the recorded ones")
        return 0
    differing = ", ".join(n for n, ok in same.items() if not ok)
    print(f"[EVALUATE] {unit_rel} on {device}: differs from the recorded results ({differing}); "
          f"largest metric difference {check['max_abs_metric_difference']:.3g}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
