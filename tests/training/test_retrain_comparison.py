#!/usr/bin/env python3
"""Checks of the comparison of src/training/retrain_one_unit.py (level 2) on synthetic units (CPU, no model).

A synthetic published run holds one main unit with its training and evaluation records; a synthetic retrained unit
holds its checkpoints and result files. retrain_one_unit.py --compare-only compares them:
1. the same feature file, checkpoints, results and metrics: IDENTICAL, exit 0, the feature row says yes;
2. another feature file (context features rebuilt on other hardware) and otherwise the same: DIFFERENT, exit 1, the
   feature row says NO and the report says why the unit cannot be identical;
3. another metric: DIFFERENT, exit 1, the difference in the table.

Usage:
    python tests/training/test_retrain_comparison.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from common import run_layout  # noqa: E402
from common.units import CIR_METRICS, CP_METRICS  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import check, finish, run  # noqa: E402

TOOL = REPO / "src" / "training" / "retrain_one_unit.py"
FEATURE = "encoded_NewoutfitUrlTitle_en_fashionClip.pkl"


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_unit(unit: Path, feature_sha256: str, metric_shift: float = 0.0, with_files: bool = True) -> None:
    """A main unit: its training manifest, its evaluation manifest and (with_files) the four files they record."""
    files = {run_layout.CP_BEST_CKPT: b"cp", run_layout.CIR_BEST_CKPT: b"cir"}
    results = {run_layout.RESULTS_CP: b"set_id,score\n1,0.5\n", run_layout.RESULTS_CIR: b"query,rank\n1,3\n"}
    evaluation = run_layout.evaluation_dir(unit)
    evaluation.mkdir(parents=True)
    if with_files:
        for name, data in files.items():
            (unit / name).write_bytes(data)
        for name, data in results.items():
            (evaluation / name).write_bytes(data)
    training = {"status": "passed", "torch": "2.9.1+cu130", "torch_cuda_version": "13.0", "gpu": "a GPU",
                "cp_checkpoint_sha256": sha256_of(b"cp"), "cir_checkpoint_sha256": sha256_of(b"cir"),
                "cp_best_epoch": 40, "cir_best_epoch": 60, "cp_best_acc": 0.6, "cir_best_acc": 0.2,
                "data_source": {"data_dir": "DATA", "feature_sha256": {FEATURE: feature_sha256},
                                "training_behavior": "corrected"}}
    (unit / run_layout.FULL_TRAIN_MANIFEST).write_text(json.dumps(training), encoding="utf-8")
    metrics = {"cp": {k: 0.5 for k in CP_METRICS}, "cir": {k: 0.1 for k in CIR_METRICS}}
    metrics["cp"][CP_METRICS[0]] += metric_shift
    (evaluation / run_layout.EVALUATION_MANIFEST).write_text(json.dumps({
        "results_cp_sha256": sha256_of(results[run_layout.RESULTS_CP]),
        "results_cir_sha256": sha256_of(results[run_layout.RESULTS_CIR]), **metrics}), encoding="utf-8")


def compare(tmp: Path, name: str, feature_sha256: str, metric_shift: float = 0.0) -> tuple[int, dict, str]:
    """retrain_one_unit.py --compare-only on a retrained unit in tmp/<name>/ against the published run tmp/run."""
    unit = tmp / name / f"train_{run_layout.unit_name('context', 1)}"
    write_unit(unit, feature_sha256, metric_shift)
    proc = run(TOOL, "--run-root", tmp / "run", "--compare-only", unit)
    report = unit.parent / "retrain_check.json"
    data = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
    md = unit.parent / "retrain_check.md"
    return proc.returncode, data, md.read_text(encoding="utf-8") if md.is_file() else proc.stderr[-300:]


def main() -> int:
    published = "a" * 64
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        write_unit(run_layout.unit_dir(tmp / "run", "context", 1), published, with_files=False)
        code, data, md = compare(tmp, "same", published)
        check("the same feature file, files and metrics: IDENTICAL, exit 0, the feature row says yes",
              code == 0 and data.get("verdict") == "IDENTICAL" and data["feature_file"]["same"] is True
              and f"| feature file SHA-256 | {FEATURE} {published[:12]} | {FEATURE} {published[:12]} | yes |" in md,
              md[-300:])
        code, data, md = compare(tmp, "rebuilt", "b" * 64)
        check("another feature file: DIFFERENT, exit 1, the feature row says NO and the report says why",
              code == 1 and data.get("verdict") == "DIFFERENT" and data["feature_file"]["same"] is False
              and "| NO |" in md.split("\n| cp_checkpoint_sha256")[0] and "cannot be identical" in md
              and all(v["same"] for v in data["training"].values()), md[-300:])
        code, data, md = compare(tmp, "metric", published, metric_shift=0.001)
        check("another metric: DIFFERENT, exit 1, the difference in the table",
              code == 1 and data.get("verdict") == "DIFFERENT" and data["feature_file"]["same"] is True
              and f"| {CP_METRICS[0]} | 0.500000 | 0.501000 | +0.001000 |" in md, md[-300:])
    return finish()


if __name__ == "__main__":
    sys.exit(main())
