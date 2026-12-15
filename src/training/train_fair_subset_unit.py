#!/usr/bin/env python3
"""Train and evaluate one fair-subset unit of the ablation: CP for 100 epochs, CIR for 100 epochs initialised from
it, and the evaluation of both on the fair subset, for one text condition and one seed.

The fair subset holds the outfits whose descriptions mention all three factors (weather, occasion, style), so that the
four conditions (context, no_weather, no_occasion, no_style) and the original titles are compared on the same outfits.
The training reads only these outfits; negatives are still sampled from the whole split (src/training/model/
subset_filter.py).

Before training, the unit's inputs are checked: the run's fair subset and its reconstruction manifest
(RUN/ablation/fair_subset_reconstruction/, src/training/rebuild_fair_subset.py), its CIR scope report
(RUN/ablation/fair_subset_cir_scope_audit.json, src/training/fair_subset_cir_scope.py), the factor split of the data
folder they were built from, the Polyvore data and the feature file. The unit's identity (these hashes, the model
code, the decoder, the training behaviour, the condition and the seed) is written to fair_subset_run_manifest.json.

Without --execute it only prints the plan (read-only). With --execute it trains on a CUDA GPU. Started again on the same
unit folder, a completed CP stage whose checkpoint is unchanged is kept, and an interrupted stage starts again from
epoch 0; an existing unit is recognised by the machine-independent part of its identity (portable_identity), and any
other change of an input, the code or the Python version stops the run.

Writes to the unit folder (RUN/ablation/runs/<variant>_seed<seed>/, or --out-dir): cp_best_ckpt.pt,
cir_best_ckpt.pt, cp_train.log, cir_train.log, cp_evaluate.log, cir_evaluate.log, results_cp_subset.csv,
results_cir_subset.csv, detail_cir_subset.csv (one row per CIR query) and fair_subset_run_manifest.json.
src/training/ablation.sh runs the 25 units.

Usage:
    TORS_DATA_DIR=DATA python src/training/train_fair_subset_unit.py --run-root RUN --variant no_style --seed 1 \\
        [--polyvore-root PATH] [--out-dir DIR] [--execute]
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import checkpoint_writer  # noqa: E402
from common import run_layout  # noqa: E402
from common import model_copy  # noqa: E402
from common import paths  # noqa: E402
from common import standard_decoder  # noqa: E402
from common import training_behavior  # noqa: E402
from common import units  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_json, sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

RESULT_FILES = (run_layout.RESULTS_CP_SUBSET, run_layout.RESULTS_CIR_SUBSET, run_layout.DETAIL_CIR_SUBSET)


def portable_identity(identity):
    """The parts of a unit identity that do not depend on the machine or the folder.

    Only the comparison with an existing unit uses this form; the manifest keeps every field. Polyvore files are
    compared by their path inside the Polyvore folder, feature files by name, the Python version without the build
    string, and the subset ID file by its content (candidate_id_sha256), not its path. Every hash, the model code,
    the decoder, the training behaviour, the condition and the seed are still compared."""
    out = dict(identity)
    out.pop("subset_id_file", None)
    if isinstance(out.get("input_paths"), dict):
        out["input_paths"] = {(f"{paths.DISJOINT}/" if Path(k).parent.name == paths.DISJOINT else "") + Path(k).name: v
                              for k, v in out["input_paths"].items()}
    if isinstance(out.get("feature_sha256"), dict):
        out["feature_sha256"] = {Path(k).name: v for k, v in out["feature_sha256"].items()}
    if isinstance(out.get("python"), str) and out["python"].split():
        out["python"] = out["python"].split()[0]
    return out


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + ".writing")
    write_json(draft, value, indent=2, allow_nan=False)
    os.replace(draft, path)


def assert_sha_entries(records):
    if not isinstance(records, list) or not records:
        stop(STEP, "an input manifest lists no source files with their SHA-256")
    for item in records:
        p = Path(item["path"])
        if not p.is_file() or sha256(p) != item["sha256"]:
            stop(STEP, f"input source missing or changed: {p}")


def verify_gate(polyvore, subset_path, recon_path, scope_path):
    """Check the fair subset, its reconstruction and its CIR scope; return their hashes and the number of CIR
    queries every unit must evaluate."""
    recon = read_json(recon_path, step=STEP)
    scope = read_json(scope_path, step=STEP)
    semantics = scope.get("observed_preserved_evaluator_semantics", {})
    expected_queries = semantics.get("evaluable_questions")
    n_candidates = len(set(subset_path.read_text(encoding="utf-8").split()))
    if not (recon.get("gates_passed") is True and recon.get("candidate_unique_ids") == n_candidates
            and scope.get("gates_passed") is True and scope.get("candidate_sha256") == sha256(subset_path)
            and isinstance(expected_queries, int) and semantics.get("question_parse_anomaly_count") == 0):
        stop(STEP, "the fair subset, its reconstruction manifest or its CIR scope report does not pass")
    assert_sha_entries(recon.get("source_files"))
    if sha256(paths.wos_split_results()) not in {x.get("sha256") for x in recon.get("source_files") or []}:
        stop(STEP, "the fair subset was not rebuilt from the factor split of the data folder "
                   f"({paths.wos_split_results()}); rebuild it with src/training/rebuild_fair_subset.py")
    assert_sha_entries(scope.get("inputs"))
    if scope.get("subset_coverage") != recon.get("candidate_overlap_by_split"):
        stop(STEP, "the train/valid/test counts of the scope report differ from the reconstruction manifest")
    required = [polyvore / paths.DISJOINT / (n + ".json") for n in ("train", "valid", "test")]
    required += [polyvore / paths.ITEM_METADATA]
    if not all(p.is_file() for p in required):
        stop(STEP, "Polyvore split files or metadata missing")
    hashes = {
        "candidate_id_sha256": sha256(subset_path),
        "candidate_reconstruction_manifest_sha256": sha256(recon_path),
        "cir_scope_report_sha256": sha256(scope_path),
        "input_paths": {str(p): sha256(p) for p in required},
    }
    return hashes, expected_queries


def checked_checkpoint(path):
    """The SHA-256, best epoch and accuracy of a saved checkpoint; None when there is none. A malformed file stops."""
    if not path.is_file():
        return None
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model"), dict):
        stop(STEP, f"malformed checkpoint: {path}")
    epoch = ckpt.get("epoch")
    if not isinstance(epoch, int) or not 1 <= epoch <= 100:  # the training scripts save epochs 1-100
        stop(STEP, f"unexpected best epoch in {path}: {epoch}")
    return {"sha256": sha256(path), "best_epoch": epoch, "best_acc": float(ckpt.get("best_acc"))}


def verify_checkpoint(path, recorded):
    if not isinstance(recorded, dict) or not path.is_file():
        return False
    if sha256(path) != recorded.get("sha256"):
        stop(STEP, f"a completed checkpoint was changed: {path}")
    info = checked_checkpoint(path)
    return info is not None and info["best_epoch"] == recorded.get("best_epoch")


def read_one_result(path, cols, *, variant, feat, seed, cir=False):
    if not path.is_file():
        stop(STEP, f"missing evaluation result: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        stop(STEP, f"expected exactly one evaluation row in {path}; got {len(rows)}")
    row = rows[0]
    if (row.get("variant"), row.get("outfit_feat_name"), row.get("subset_tag")) != (variant, feat, "subset"):
        stop(STEP, f"the evaluation row is not this unit's: {path}")
    if int(row["seed"]) != seed or (cir and row.get("run_tag") != "none_subset"):
        stop(STEP, f"evaluation seed or run tag mismatch: {path}")
    values = {key: float(row[key]) for key in cols}
    if any(not (0 <= val <= 1) for val in values.values()):
        stop(STEP, f"metrics out of range: {path}")
    return values


def count_queries(detail):
    """The number of rows and of distinct outfits of a CIR detail file."""
    with detail.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return len(rows), len({str(r["set_id"]) for r in rows})


def verify_eval(out, state, variant, feat, seed, expected_queries):
    """True when the unit's recorded evaluation exists and its three files are unchanged."""
    eval_record = state.get("evaluation")
    if not isinstance(eval_record, dict):
        return False
    for name in RESULT_FILES:
        p = out / name
        if not p.is_file() or sha256(p) != eval_record.get("sha256", {}).get(name):
            stop(STEP, f"a completed evaluation file is missing or changed: {p}")
    read_one_result(out / RESULT_FILES[0], units.CP_METRICS, variant=variant, feat=feat, seed=seed)
    read_one_result(out / RESULT_FILES[1], units.CIR_METRICS, variant=variant, feat=feat, seed=seed, cir=True)
    if count_queries(out / RESULT_FILES[2]) != (expected_queries, expected_queries):
        stop(STEP, "the CIR detail file does not hold each evaluable query exactly once")
    return True


def stage(state, stage_key, checkpoint_path, func, state_path):
    """Run one training stage unless its recorded checkpoint is still there; record its checkpoint afterwards."""
    record = state.get(stage_key)
    if record and verify_checkpoint(checkpoint_path, record):
        print(f"[SKIP VERIFIED] {stage_key} {checkpoint_path}", flush=True)
        return
    if record:
        stop(STEP, f"{stage_key} is recorded as completed, but its checkpoint does not verify")
    state["active_stage"] = stage_key
    atomic(state_path, state)
    try:
        func()
        info = checked_checkpoint(checkpoint_path)
        if info is None:
            stop(STEP, f"{stage_key} saved no best checkpoint")
        state[stage_key] = info
        state["active_stage"] = None
        atomic(state_path, state)
        print(f"[DONE] {stage_key} best_epoch={info['best_epoch']}, sha256={info['sha256']}", flush=True)
    except BaseException:
        state["active_stage"] = stage_key + "_interrupted_stage_must_restart_from_epoch_0"
        atomic(state_path, state)
        raise


@dataclass(frozen=True)
class SubsetUnit:
    """One fair-subset unit: the source variant and feature file of its condition, its seed, the fair subset and the
    unit folder."""
    variant: str
    feat: str
    seed: int
    subset_path: Path
    out: Path


def subset_unit_identity(args: argparse.Namespace, polyvore: Path, gate_paths: tuple[Path, Path, Path],
                  features: Path) -> tuple[dict, int]:
    """The unit's identity (the gate's inputs, the model code, the feature file, the Python version, the decoder, the
    training behaviour and the unit's arguments) and the number of CIR queries the scope report expects.
    gate_paths: the scope report, the fair subset and its reconstruction manifest; features: the feature folder."""
    scope_path, subset_path, recon_path = gate_paths
    variant, feat = units.VARIANTS[args.variant]
    inputs, expected_queries = verify_gate(polyvore, subset_path, recon_path, scope_path)
    inputs["source_py_sha256"] = {k: sha256(p) for k, p in model_copy.model_code_files().items() if k.endswith(".py")}
    inputs["feature_sha256"] = {str(features / feat): sha256(features / feat)}
    inputs["python"] = sys.version
    inputs["candidate_source_label"] = "fair subset rebuilt by rule from the W/O/S factor split"
    inputs["decoder_label"] = standard_decoder.LABEL
    if training_behavior.current() != training_behavior.ARCHIVED:
        # units of the archived behaviour record no behaviour, as in the published legacy run
        inputs["training_behavior"] = training_behavior.record()
    inputs["training_semantics"] = ("100 epochs CP -> pretrained CP best initializes same-seed CIR; full original "
                                    "split indexes retained for negative sampling; fair subset filtered in "
                                    "dat.data/questions")
    inputs["subset_id_file"] = str(subset_path)
    inputs["variant"] = args.variant
    inputs["source_variant"] = variant
    inputs["feature_file"] = feat
    inputs["seed"] = args.seed
    return inputs, expected_queries


def unit_state(out: Path, state_file: Path, inputs: dict) -> dict:
    """The unit's state: from its manifest when the unit was started before (stops when its identity differs), else a
    new plan (stops when --out-dir holds other files)."""
    if state_file.is_file():
        state = read_json(state_file, step=STEP)
        old, new = portable_identity(state.get("identity") or {}), portable_identity(inputs)
        if old != new:
            changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
            stop(STEP, "the existing unit has another identity (" + ", ".join(changed) + "); choose a new --out-dir")
    elif out.exists() and any(out.iterdir()):
        stop(STEP, f"--out-dir is not empty and holds no unit manifest; nothing is overwritten: {out}")
    else:
        state = {"identity": inputs, "status": "planned", "cp": None, "cir": None,
                 "evaluation": None, "active_stage": None, "checkpoint_writer": checkpoint_writer.MANIFEST}
    return state


def check_training_setup() -> None:
    """Stops when the repository's model code has uncommitted changes or no CUDA GPU is available; prints the
    versions and the GPU."""
    # the model code of the repository must be the committed one; runs only change their working copies
    proc = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--",
                           "third_party/outfit_transformer", "src/training/model"],
                          cwd=paths.REPO_ROOT, text=True, capture_output=True, check=True)
    if proc.stdout.strip():
        stop(STEP,
             "the model code has uncommitted changes; restore it before training: " + repr(proc.stdout.splitlines()))
    import torch
    if not torch.cuda.is_available():
        stop(STEP, "the training needs a CUDA GPU")
    print("[ENV]", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), flush=True)


def link_saved_checkpoints(stage_checkpoints: tuple[tuple[Path, Path], ...]) -> None:
    """Links each saved best checkpoint into its stage folder of the working copy, where the evaluation scripts read
    it; a checkpoint already there must equal the saved one. stage_checkpoints: (stage folder, saved checkpoint)."""
    for stage_dir, saved_ckpt in stage_checkpoints:
        stage_dir.mkdir(parents=True, exist_ok=True)
        current = stage_dir / model_copy.CHECKPOINT
        if current.is_file():
            if sha256(current) != sha256(saved_ckpt):
                stop(STEP, f"the checkpoint in the working copy differs from the saved best: {current}")
        elif current.exists() or current.is_symlink():
            stop(STEP, f"unexpected broken checkpoint link: {current}")
        else:
            os.symlink(saved_ckpt, current)


def evaluate_and_record(work: model_copy.TemporaryCopy, unit: SubsetUnit, state: dict, state_file: Path,
                        expected_queries: int) -> None:
    """Evaluates CP and CIR on the fair subset in the working copy, checks that every query of the scope report was
    evaluated once and records the results; an interruption is recorded and the whole evaluation runs again."""
    src, exp, out = work.src, work.exp, unit.out
    variant, feat, seed = unit.variant, unit.feat, unit.seed
    unit_args = model_copy.subset_unit_args(seed, variant, feat, unit.subset_path, exp)
    state["active_stage"] = "evaluation"
    atomic(state_file, state)
    try:
        model_copy.evaluate_subset_unit(src, unit_args, out)
        cp_csv, cir_csv = model_copy.results_file(exp, "cp"), model_copy.results_file(exp, "cir")
        cp_metrics = read_one_result(cp_csv, units.CP_METRICS, variant=variant, feat=feat, seed=seed)
        cir_metrics = read_one_result(cir_csv, units.CIR_METRICS, variant=variant, feat=feat, seed=seed, cir=True)
        detail = out / RESULT_FILES[2]
        n_rows, n_ids = count_queries(detail)
        if (n_rows, n_ids) != (expected_queries, expected_queries):
            stop(STEP, "the CIR evaluation did not evaluate each query of the scope report exactly once")
        shutil.copy2(cp_csv, out / RESULT_FILES[0])
        shutil.copy2(cir_csv, out / RESULT_FILES[1])
        state["evaluation"] = {"cp": cp_metrics, "cir": cir_metrics, "cir_evaluable": n_rows,
                               "sha256": {name: sha256(out / name) for name in RESULT_FILES}}
        state["active_stage"] = None
        state["status"] = "passed_candidate_source"
        atomic(state_file, state)
    except BaseException:
        state["active_stage"] = "evaluation_interrupted_rerun_entire_evaluation"
        atomic(state_file, state)
        raise


def train_unit(work: model_copy.TemporaryCopy, unit: SubsetUnit, state: dict, state_file: Path,
               expected_queries: int) -> None:
    """Trains CP, then CIR from the saved CP checkpoint (a stage whose recorded checkpoint is still there is kept),
    and evaluates both unless the recorded evaluation still verifies."""
    src, exp, out = work.src, work.exp, unit.out
    cpdir = model_copy.stage_folder(exp, "cp", unit.variant, unit.seed, subset=True)
    cirdir = model_copy.stage_folder(exp, "cir", unit.variant, unit.seed, subset=True)
    cp_saved = out / run_layout.CP_BEST_CKPT
    cir_saved = out / run_layout.CIR_BEST_CKPT
    unit_args = model_copy.subset_unit_args(unit.seed, unit.variant, unit.feat, unit.subset_path, exp)

    def train_cp():
        model_copy.stream([sys.executable, "train_cp.py", *unit_args], src, out / run_layout.CP_TRAIN_LOG)
        best = cpdir / model_copy.CHECKPOINT
        if not best.is_file():
            stop(STEP, f"the CP training saved no best checkpoint: {best}")
        shutil.copy2(best, cp_saved)

    def train_cir():
        model_copy.stream([sys.executable, "train_cir.py", *unit_args, "--pretrained-cp-ckpt", str(cp_saved)],
                          src, out / run_layout.CIR_TRAIN_LOG)
        best = cirdir / model_copy.CHECKPOINT
        if not best.is_file():
            stop(STEP, f"the CIR training saved no best checkpoint: {best}")
        shutil.copy2(best, cir_saved)

    stage(state, "cp", cp_saved, train_cp, state_file)
    stage(state, "cir", cir_saved, train_cir, state_file)
    if not (verify_checkpoint(cp_saved, state["cp"]) and verify_checkpoint(cir_saved, state["cir"])):
        stop(STEP, "a checkpoint did not verify before the evaluation")
    if verify_eval(out, state, unit.variant, unit.feat, unit.seed, expected_queries):
        state["status"] = "passed_candidate_source"
        atomic(state_file, state)
    else:
        link_saved_checkpoints(((cpdir, cp_saved), (cirdir, cir_saved)))
        evaluate_and_record(work, unit, state, state_file, expected_queries)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--polyvore-root", help="Polyvore Outfits folder (default: .local/polyvore_root.txt)")
    ap.add_argument("--variant", choices=sorted(units.VARIANTS), required=True)
    ap.add_argument("--seed", type=int, choices=units.SEEDS, required=True)
    ap.add_argument("--run-root", required=True, help="the run folder: the fair subset and its scope report are read "
                    "from its ablation/, and the unit is its ablation/runs/<variant>_seed<seed>/")
    ap.add_argument("--out-dir", help="another folder for the unit")
    ap.add_argument("--execute", action="store_true", help="train and evaluate (default: print the plan only)")
    args = ap.parse_args()
    subset = run_layout.fair_subset_dir(args.run_root)
    args.out_dir = args.out_dir or run_layout.ablation_unit_dir(args.run_root, args.variant, args.seed)

    paths.require_data_dir("the fair-subset training")
    polyvore = paths.polyvore_root(args.polyvore_root)
    out = paths.resolve(args.out_dir)
    if (out == paths.REPO_ROOT or paths.REPO_ROOT in out.parents) and paths.RUNS not in out.parents:
        stop(STEP, "an --out-dir inside the repository must be under runs/")
    if out == Path(out.anchor) or out == paths.REPO_ROOT.parent:
        stop(STEP, "--out-dir must be a folder of its own")
    scope_path, subset_path, recon_path = (paths.resolve(v) for v in (
        run_layout.ablation_dir(args.run_root) / run_layout.FAIR_SUBSET_CIR_SCOPE_AUDIT,
        subset / run_layout.FAIR_SUBSET_IDS, subset / run_layout.FAIR_SUBSET_RECONSTRUCTION_MANIFEST))
    for p in (scope_path, subset_path, recon_path):
        if not p.is_file():
            stop(STEP, f"missing: {p}")
    variant, feat = units.VARIANTS[args.variant]
    features = paths.prepare_features()
    if not (features / feat).is_file():
        stop(STEP, f"missing feature file: {features / feat}")
    inputs, expected_queries = subset_unit_identity(args, polyvore, (scope_path, subset_path, recon_path), features)

    state_file = out / run_layout.FAIR_SUBSET_RUN_MANIFEST
    state = unit_state(out, state_file, inputs)
    print(json.dumps({"variant": args.variant, "seed": args.seed, "out_dir": str(out), "status": state["status"],
                      "cp_done": isinstance(state["cp"], dict), "cir_done": isinstance(state["cir"], dict),
                      "eval_done": isinstance(state["evaluation"], dict), "scope": expected_queries,
                      "identity_ok": True}, ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        return

    check_training_setup()
    out.mkdir(parents=True, exist_ok=True)
    atomic(state_file, state)
    unit = SubsetUnit(variant, feat, args.seed, subset_path, out)
    with (out / run_layout.EXCLUSIVE_RUN_LOCK).open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stop(STEP, "the same unit is already running")
        with model_copy.temporary_copy("fair_subset_unit_", polyvore, training=True) as work:
            train_unit(work, unit, state, state_file, expected_queries)
    print("[PASSED] fair-subset unit", args.variant, args.seed, f"CP/CIR/{run_layout.EVALUATION}", out, flush=True)


if __name__ == "__main__":
    main()
