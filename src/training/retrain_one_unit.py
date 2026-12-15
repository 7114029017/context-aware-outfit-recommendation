#!/usr/bin/env python3
"""Reproduction level 2: retrain one main unit from the frozen data and compare it with the published run.

Steps:
1. Checks; nothing is trained when one fails, and --check-only stops after them:
   - the published unit RUN/main/<variant>_seed<seed> passed training and has an evaluation record;
   - DATA, the data folder TORS_DATA_DIR, is the frozen data, unchanged (src/dataprep/data_freeze.py require;
     --published-data for the published data folder, without the collage images, the MET list and the CLO tables,
     which the training does not read);
   - the training behaviour of RUN (RUN/training_behavior.txt) is the unit's, and the feature file of DATA is
     compared with the unit's: another one (context features rebuilt on other hardware, or another data folder)
     is named before the training and listed as a difference;
   - the upstream model code in third_party/ is unchanged (src/training/check_model_code.py) and a CUDA GPU is
     available.
2. Training with src/training/train_main_unit.py into OUT/train_<variant>_seed<seed> (100 + 100 epochs; context
   seed 1 takes about 2.8 hours on an NVIDIA RTX PRO 6000 Blackwell).
3. Evaluation with src/training/evaluate_main_unit.py into OUT/train_<variant>_seed<seed>/evaluation.
4. Comparison with the published unit: the SHA-256 of the feature file, of both checkpoints (hashed again) and of
   both result files, the best epochs and accuracies, and the eight metrics. Written to OUT/retrain_check.json and
   OUT/retrain_check.md.

With the same GPU type and software the retrained unit is identical; other hardware gives small differences.
--compare-only repeats step 4 for a unit that was already retrained (its parent folder receives the report).
scripts/level2_retrain_one_unit.sh is the entry point with the published run and data as defaults.

Usage:
    TORS_DATA_DIR=DATA python src/training/retrain_one_unit.py --run-root RUN --out-dir OUT [--variant context] \\
        [--seed 1] [--polyvore-root PATH] [--published-data] [--eval-device auto] [--check-only]
    python src/training/retrain_one_unit.py --run-root RUN --compare-only OUT/train_<variant>_seed<seed>

Exit 0: identical; 1: different, every difference listed; 2: a check failed.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.cli import stop  # noqa: E402
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.io import read_json, relative_path, sha256, write_json  # noqa: E402
from common.units import CIR_METRICS, CP_METRICS, MAIN_VARIANTS, SEEDS  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

SRC = paths.REPO_ROOT / "src"
TRAINING_FIELDS = ("cp_checkpoint_sha256", "cir_checkpoint_sha256", "cp_best_epoch", "cir_best_epoch", "cp_best_acc",
                   "cir_best_acc")


def run_logged(cmd: list[str], log: Path, env: dict) -> None:
    print("+", " ".join(cmd), flush=True)
    with log.open("w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, cwd=paths.REPO_ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, text=True).returncode
    if rc:
        stop(STEP, f"{Path(cmd[1]).name} failed (exit {rc}); see {log}")


def compare_units(unit: Path, ref: Path) -> dict:
    """Step 4: the retrained unit against the published one."""
    new_t = read_json(unit / run_layout.FULL_TRAIN_MANIFEST, step=STEP)
    ref_t = read_json(ref / run_layout.FULL_TRAIN_MANIFEST, step=STEP)
    new_e = read_json(run_layout.evaluation_dir(unit) / run_layout.EVALUATION_MANIFEST, step=STEP)
    ref_e = read_json(run_layout.evaluation_dir(ref) / run_layout.EVALUATION_MANIFEST, step=STEP)
    problems = []
    for name, field in ((run_layout.CP_BEST_CKPT, "cp_checkpoint_sha256"),
                        (run_layout.CIR_BEST_CKPT, "cir_checkpoint_sha256")):
        p = unit / name
        if not p.is_file() or sha256(p) != new_t.get(field):
            problems.append(f"{name} is missing or differs from its own training manifest")
    for name, field in ((run_layout.RESULTS_CP, "results_cp_sha256"), (run_layout.RESULTS_CIR, "results_cir_sha256")):
        p = run_layout.evaluation_dir(unit) / name
        if not p.is_file() or sha256(p) != new_e.get(field):
            problems.append(f"{run_layout.EVALUATION}/{name} is missing or differs from its evaluation manifest")
    features = {side: (m.get("data_source") or {}).get("feature_sha256") for side, m in (("published", ref_t),
                                                                                       ("retrained", new_t))}
    features["same"] = features["published"] == features["retrained"]
    training = {f: {"published": ref_t.get(f), "retrained": new_t.get(f), "same": ref_t.get(f) == new_t.get(f)}
                for f in TRAINING_FIELDS}
    results = {f: {"same": ref_e.get(f) == new_e.get(f)} for f in ("results_cp_sha256", "results_cir_sha256")}
    metrics = {}
    for group, keys in (("cp", CP_METRICS), ("cir", CIR_METRICS)):
        for k in keys:
            a, b = float(ref_e[group][k]), float(new_e[group][k])
            metrics[k] = {"published": a, "retrained": b, "difference": b - a}
    identical = (not problems and features["same"] and all(v["same"] for v in training.values())
                 and all(v["same"] for v in results.values()) and all(v["difference"] == 0 for v in metrics.values()))
    return {"verdict": "IDENTICAL" if identical else "DIFFERENT", "problems": problems,
            "published_unit": relative_path(ref, paths.REPO_ROOT, resolve=True),
            "retrained_unit": relative_path(unit, paths.REPO_ROOT, resolve=True),
            "environment": {side: {k: m.get(k) for k in ("torch", "torch_cuda_version", "gpu")}
                            for side, m in (("published", ref_t), ("retrained", new_t))},
            "feature_file": features, "training": training, "result_files": results, "metrics": metrics,
            "max_abs_metric_difference": max(abs(v["difference"]) for v in metrics.values())}


def retrain_report_md(c: dict) -> str:
    lines = [f"# Retraining one unit: {c['verdict']}", "",
             f"Published unit `{c['published_unit']}`; retrained unit `{c['retrained_unit']}`.", "",
             "| Item | Published | Retrained | Same |", "|---|---|---|---|"]
    feats = c["feature_file"]
    shown = {side: ", ".join(f"{name} {digest[:12]}" for name, digest in (feats[side] or {}).items())
             for side in ("published", "retrained")}
    lines += [f"| feature file SHA-256 | {shown['published']} | {shown['retrained']} | "
              f"{'yes' if feats['same'] else 'NO'} |"]
    lines += [f"| {f} | {v['published']} | {v['retrained']} | {'yes' if v['same'] else 'NO'} |"
              for f, v in c["training"].items()]
    lines += [f"| {f} | | | {'yes' if v['same'] else 'NO'} |" for f, v in c["result_files"].items()]
    lines += ["", "| Metric | Published | Retrained | Difference |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['published']:.6f} | {v['retrained']:.6f} | {v['difference']:+.6f} |"
              for k, v in c["metrics"].items()]
    env = c["environment"]
    lines += ["", f"Environment: published {env['published']['gpu']}, PyTorch {env['published']['torch']}; "
                  f"retrained {env['retrained']['gpu']}, PyTorch {env['retrained']['torch']}."]
    if not feats["same"]:
        lines += ["", "The feature file is not the one the published unit was trained with (context features rebuilt "
                      "on other hardware, or another data folder), so the unit cannot be identical."]
    if c["problems"]:
        lines += ["", "Problems: " + "; ".join(c["problems"])]
    lines += ["", "With the same GPU type and software the unit is identical; other hardware gives small differences."]
    return "\n".join(lines) + "\n"


def write_report(c: dict, folder: Path) -> int:
    write_json(folder / "retrain_check.json", c, indent=2)
    (folder / "retrain_check.md").write_text(retrain_report_md(c), encoding="utf-8")
    print(f"[RETRAIN] {c['verdict']}: checkpoints and results of {c['retrained_unit']} against {c['published_unit']}; "
          f"largest metric difference {c['max_abs_metric_difference']:.3g}; "
          f"report {relative_path(folder / 'retrain_check.md', paths.REPO_ROOT, resolve=True)}")
    return 0 if c["verdict"] == "IDENTICAL" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", required=True, help="the published run folder")
    ap.add_argument("--out-dir", help="empty or new folder for the retrained unit and the report")
    ap.add_argument("--variant", choices=MAIN_VARIANTS, default="context")
    ap.add_argument("--seed", type=int, choices=SEEDS, default=1)
    ap.add_argument("--polyvore-root", help="default: .local/polyvore_root.txt (scripts/download.sh)")
    ap.add_argument("--published-data", action="store_true",
                    help="the data folder is the published one (no collage images, MET list or CLO tables)")
    ap.add_argument("--eval-device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--check-only", action="store_true", help="run the checks of step 1 and stop")
    ap.add_argument("--compare-only", help="an already retrained unit folder: only step 4")
    a = ap.parse_args()
    run = paths.resolve(a.run_root)
    ref = run_layout.unit_dir(run, a.variant, a.seed)
    if a.compare_only:
        unit = paths.resolve(a.compare_only)
        return write_report(compare_units(unit, ref), unit.parent)
    # the data folder as written: one that is not a folder fails data_freeze.py's check below (exit 2, a check)
    data_value = os.environ.get("TORS_DATA_DIR", "").strip()
    if not data_value or not a.out_dir:
        stop(STEP, "TORS_DATA_DIR and --out-dir are needed (or --compare-only)")
    data, out = paths.resolve(data_value), paths.resolve(a.out_dir)

    ref_train = read_json(ref / run_layout.FULL_TRAIN_MANIFEST, step=STEP)
    read_json(run_layout.evaluation_dir(ref) / run_layout.EVALUATION_MANIFEST, step=STEP)
    if ref_train.get("status") != "passed":
        stop(STEP, f"the published unit did not pass training: {relative_path(ref, paths.REPO_ROOT, resolve=True)}")
    behavior_file = run / run_layout.TRAINING_BEHAVIOR
    if not behavior_file.is_file():
        stop(STEP, f"missing: {behavior_file}")
    behavior = behavior_file.read_text(encoding="utf-8").strip()
    if os.environ.get("TORS_TRAINING_BEHAVIOR", behavior) != behavior:
        stop(STEP, f"TORS_TRAINING_BEHAVIOR is {os.environ['TORS_TRAINING_BEHAVIOR']}, the run used {behavior}")
    os.environ["TORS_DATA_DIR"], os.environ["TORS_TRAINING_BEHAVIOR"] = str(data), behavior
    env = dict(os.environ)
    polyvore = paths.polyvore_root(a.polyvore_root)
    paths.require_polyvore(polyvore, (f"{paths.DISJOINT}/{paths.TRAIN_SPLIT}",))

    freeze = [sys.executable, str(SRC / "dataprep" / "data_freeze.py"), "require",  # env holds TORS_DATA_DIR
              "--what", "retrain one unit (retrain_one_unit.py)"] + (["--published-data"] if a.published_data else [])
    p = subprocess.run(freeze, capture_output=True, text=True, env=env)
    print((p.stdout + p.stderr).strip())
    if p.returncode:
        stop(STEP, "the data folder is not the frozen data")
    mismatch = paths.data_source_mismatch(ref_train, features=False)
    if mismatch:
        stop(STEP, f"the published unit was trained with another behaviour: {mismatch}")
    recorded = ref_train["data_source"].get("feature_sha256", {})
    data_shown, ref_shown = (relative_path(p, paths.REPO_ROOT, resolve=True) for p in (data, ref))
    if paths.data_source(tuple(recorded))["feature_sha256"] == recorded:
        print(f"[CHECK] training behaviour {behavior}; the feature file of {data_shown} is the one of {ref_shown}")
    else:
        print(f"[CHECK] training behaviour {behavior}\n[NOTE] the feature file of {data_shown} is not the one of "
              f"{ref_shown} (context features rebuilt on other hardware, or another data folder): the retrained unit "
              "cannot be identical, and the report lists the difference")
    p = subprocess.run([sys.executable, str(SRC / "training" / "check_model_code.py")], capture_output=True, text=True,
                       env=env)
    lines = (p.stdout + p.stderr).strip().splitlines()
    if p.returncode:
        print("\n".join(lines))
        stop(STEP, "the upstream model code in third_party/ differs from third_party/SHA256SUMS")
    print(lines[-1] if lines else "")
    import torch
    if not torch.cuda.is_available():
        stop(STEP, "the training needs a CUDA GPU")
    print(f"[CHECK] GPU {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}")
    unit = out / f"train_{run_layout.unit_name(a.variant, a.seed)}"
    if out.exists() and any(out.iterdir()):
        stop(STEP, f"--out-dir is not empty: {out}")
    print(f"[PLAN] train {a.variant} seed {a.seed} into {relative_path(unit, paths.REPO_ROOT, resolve=True)} "
          "(context seed 1: about 2.8 hours on an RTX PRO 6000), "
          f"evaluate, compare with {relative_path(ref, paths.REPO_ROOT, resolve=True)}")
    if a.check_only:
        print("[CHECK ONLY] every check passed; nothing was trained")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    run_logged([sys.executable, str(SRC / "training" / "train_main_unit.py"), "--polyvore-root", str(polyvore),
                "--variant", a.variant, "--seed", str(a.seed), "--out-dir", str(unit)], out / "train.log", env)
    run_logged([sys.executable, str(SRC / "training" / "evaluate_main_unit.py"), "--polyvore-root", str(polyvore),
                "--unit-dir", str(unit), "--out-dir", str(unit / run_layout.EVALUATION),
                "--eval-device", a.eval_device], out / "evaluate.log", env)
    return write_report(compare_units(unit, ref), out)


if __name__ == "__main__":
    sys.exit(main())
