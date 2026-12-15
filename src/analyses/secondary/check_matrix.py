#!/usr/bin/env python3
"""Check that the secondary analyses of a run finished: the status table (secondary matrix) written by the program of
this folder that runs the four analyses.

That program catches the error of one module, writes status=failed into the matrix and still exits 0; this check fails
on a failed, missing, duplicate or unknown module and on an overall status that does not follow from the modules.
status=partial is allowed. The four judge and human-audit modules may be status=skipped: the LLM judges and the human
audit run separately from the 35 units and may not have finished yet. Skipped counts as partial for the overall
status.

The reports of a run import validate, so this file is among the files the 35 training units execute. It names no other
program of this folder by its file name: the judge-output scan of the supplementary analyses follows every program a
file names, and the analyses here read the judge outputs.

Usage:
    python src/analyses/secondary/check_matrix.py --matrix RUN/secondary/secondary_matrix.json
    python src/analyses/secondary/check_matrix.py --run-root RUN [--secondary-dir DIR]
        (secondary_matrix.json in the folder of the secondary analyses, DIR or RUN/secondary)
    python src/analyses/secondary/check_matrix.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from common import run_layout  # noqa: E402
from common.cli import stop  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

EXPECTED = (
    "target_clue",
    "judge_outputs",
    run_layout.SECONDARY_HUMAN_AUDIT,
    "case_analysis",
    "judge_robustness_sampling_provenance",
    "judge_exact_generation",
    "case_visuals",
)
SKIPPABLE = (
    "judge_outputs",
    run_layout.SECONDARY_HUMAN_AUDIT,
    "judge_robustness_sampling_provenance",
    "judge_exact_generation",
)


def validate(report: dict) -> tuple[int, int]:
    """Returns the number of modules and the number that are partial or skipped."""
    rows = report.get("modules")
    if not isinstance(rows, list):
        raise ValueError("Secondary analysis matrix has no module list")
    keyed = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("module"), str):
            raise ValueError("Malformed module entry")
        name = row["module"]
        if name in keyed:
            raise ValueError(f"Duplicate secondary module entry: {name}")
        keyed[name] = row.get("status")
    if set(keyed) != set(EXPECTED):
        raise ValueError(
            f"Secondary modules missing={sorted(set(EXPECTED) - set(keyed))} "
            f"unexpected={sorted(set(keyed) - set(EXPECTED))}"
        )
    failed = {name: status for name, status in keyed.items()
              if status not in ("exact", "partial") and not (status == "skipped" and name in SKIPPABLE)}
    if failed:
        raise ValueError(f"Secondary module failure/incomplete: {failed}")
    partial = sum(status in ("partial", "skipped") for status in keyed.values())
    overall = "partial" if partial else "exact"
    if report.get("overall") != overall:
        raise ValueError(
            f"Secondary overall status inconsistent: {report.get('overall')!r} "
            f"(expected {overall!r})"
        )
    return len(keyed), partial


def self_test_matrix_check() -> None:
    valid = {
        "modules": [
            {"module": name, "status": "partial" if name == "case_analysis" else "exact"}
            for name in EXPECTED
        ],
        "overall": "partial",
    }
    assert validate(valid) == (7, 1)
    for label, changed in (
        ("failed module", {**valid, "modules": [
            {**r, "status": "failed"} if r["module"] == "target_clue" else r
            for r in valid["modules"]]}),
        ("missing module", {**valid, "modules": valid["modules"][:-1]}),
        ("wrong overall", {**valid, "overall": "exact"}),
        ("duplicate module", {**valid, "modules": valid["modules"] + valid["modules"][:1]}),
        ("skipped module that must run", {**valid, "modules": [
            {**r, "status": "skipped"} if r["module"] == "case_analysis" else r
            for r in valid["modules"]]}),
    ):
        try:
            validate(changed)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{label} should have been blocked")
    skipped = {**valid, "modules": [
        {**r, "status": "skipped"} if r["module"] in SKIPPABLE else r
        for r in valid["modules"]]}
    assert validate(skipped) == (7, 5)
    print("[PASS] synthetic valid 7-module matrix with a partial module")
    print("[PASS] the judge and human-audit modules may be skipped")
    print("[PASS] failed, missing, duplicate and inconsistent matrices rejected, and skipped modules that must run")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matrix", type=Path)
    ap.add_argument("--run-root", type=Path, help="the run folder: check the status table of its secondary analyses")
    ap.add_argument("--secondary-dir", type=Path,
                    help="the folder of the secondary analyses (default: <run-root>/secondary)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if (args.run_root or args.secondary_dir) and args.matrix is None:
        args.matrix = run_layout.secondary_dir(args.run_root, args.secondary_dir) / run_layout.SECONDARY_MATRIX_JSON
    if args.self_test:
        self_test_matrix_check()
        if args.matrix is None:
            return
    if args.matrix is None:
        ap.error("Pass --matrix PATH, --run-root RUN or --self-test")
    if not args.matrix.is_file():
        stop(STEP, f"missing secondary matrix: {args.matrix}")
    report = json.loads(args.matrix.read_text(encoding="utf-8"))
    try:
        count, partial = validate(report)
    except ValueError as error:
        stop(STEP, f"secondary analysis validation failed: {error}", 1)
    print(f"[PASS] secondary analysis matrix: {count}/{len(EXPECTED)} modules "
          f"completed, {partial} partial or skipped; "
          f"overall={report['overall']}")


if __name__ == "__main__":
    main()
