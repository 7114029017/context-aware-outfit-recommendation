#!/usr/bin/env python3
"""Checks for the Chapter 4 evidence table of a run (build_results_report.py, check_results_report.py,
build_run_summary.py; CPU, no model; needs a run).

The run is TORS_TEST_RUN, else the newest runs/full_* folder that has PASSED and whose secondary-analysis matrix passes
src/analyses/secondary/check_matrix.py. A stand-in run links its main/summary, ablation/summary and
secondary/; the secondary outputs are edited as for a run whose judges have not finished:
1. complete outputs: 81 numeric rows (Tables 4-3: 24, 4-7: 3, 4-8: 30, 4-11: 6, 4-12: 18), 20 overview rows, the
   validation passes and the run summary is written;
2. no judge outputs (the judge module skipped, no judge/ folder): 48 rows, Tables 4-7 and 4-8 reported as skipped, the
   validation passes and the run summary says so;
3. judge outputs without the robustness runs (no Table 4-8 comparison file): 51 rows, Table 4-8 skipped;
4. a robustness group with 149 scored repeats is reported as such, not blocked;
5. an output folder that is not empty is refused.
Without such a run every check is skipped.

Run: python tests/reporting/test_results_report.py
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from analyses.secondary.check_matrix import validate as validate_secondary  # noqa: E402
from common import run_layout  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import helpers  # noqa: E402
from helpers import check, find_run, finish, run, skip, stand_in  # noqa: E402

helpers.DETAIL_ON_PASS = False  # the details are command output, shown for a failed check only

BUILD_REPORT = REPO / "src" / "reporting" / "build_results_report.py"
CHECK_REPORT = REPO / "src" / "reporting" / "check_results_report.py"
BUILD_SUMMARY = REPO / "src" / "reporting" / "build_run_summary.py"
JUDGE_MODULES = ("judge_outputs", "judge_robustness_sampling_provenance", "judge_exact_generation")
SCORED = "n_scored"  # column of judge/table_4_8_paper_field_comparison.csv: scored repeats per group


def usable(run: Path) -> bool:
    matrix = run / "secondary" / "secondary_matrix.json"
    if not (run_layout.passed(run) and matrix.is_file()):
        return False
    try:
        validate_secondary(json.loads(matrix.read_text(encoding="utf-8")))
    except ValueError:
        return False
    return True


def edited_run(source: Path, root: Path, judge: str = "complete", scored: int | None = None) -> Path:
    """A stand-in run: links to the summaries of source, its secondary results copied and edited. judge: complete,
    none (judge module skipped, no judge_agreement/ folder) or no_robustness (no Table 4-8 file)."""
    stand_in(source, root, ["main/summary", "ablation/summary"])
    sec = root / "secondary"
    shutil.copytree(source / "secondary", sec)
    matrix_path = sec / "secondary_matrix.json"
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    if judge == "none":
        for m in matrix["modules"]:
            if m["module"] in JUDGE_MODULES or m["module"] == "human_audit":
                m["status"], m["details"] = "skipped", {}
        shutil.rmtree(sec / "judge_agreement")
    elif judge == "no_robustness":
        (sec / "judge_agreement" / "table_4_8_paper_field_comparison.csv").unlink()
    if scored is not None:
        path = sec / "judge_agreement" / "table_4_8_paper_field_comparison.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            table = list(csv.DictReader(f))
        for r in table:
            if (r["judge"], r["variant"]) == ("Qwen3-VL", "P1"):
                r[SCORED] = str(scored)
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    matrix_path.write_text(json.dumps(matrix), encoding="utf-8")
    return root


def report(root: Path) -> tuple[subprocess.CompletedProcess, dict, list[dict]]:
    """Builds the evidence table, validates it and writes the run summary; returns the last process, the report JSON and
    the overview rows."""
    proc = run(BUILD_REPORT, "--run-root", root)
    for step in ([CHECK_REPORT, "--run-root", root], [BUILD_SUMMARY, "--run-root", root]):
        if proc.returncode == 0:
            previous = proc.stdout
            proc = run(*step)
            proc.stdout = previous + proc.stdout
    out = root / "results_report"
    report_json = out / "results_report.json"
    data = json.loads(report_json.read_text(encoding="utf-8")) if report_json.is_file() else {}
    overview = list(csv.DictReader((out / "table_overview.csv").open(encoding="utf-8"))) if data else []
    return proc, data, overview


def main() -> int:
    source = find_run(usable)
    if source is None:
        skip("every check: needs a PASSED run whose secondary matrix passes check_matrix.py "
              "(runs/full_* or TORS_TEST_RUN; regenerate older outputs with src/analyses/secondary.sh)")
        return 0
    tmp = Path(tempfile.mkdtemp(prefix="results_report_"))
    try:
        proc, data, overview = report(edited_run(source, tmp / "complete"))
        check(f"complete outputs ({source.name}): 81 rows by table, 20 overview rows, validated, run summary written",
              proc.returncode == 0 and data.get("numeric_comparison_rows") == 81
              and data.get("numeric_rows_by_table") == {"4-11": 6, "4-12": 18, "4-3": 24, "4-7": 3, "4-8": 30}
              and len(overview) == 20 and (tmp / "complete" / "reproduction_summary.md").is_file(),
              (proc.stdout + proc.stderr)[-300:])

        proc, data, overview = report(edited_run(source, tmp / "none", judge="none"))
        result = {r["table"]: r["result"] for r in overview}
        summary = (tmp / "none" / "reproduction_summary.md").read_text(encoding="utf-8") if proc.returncode == 0 else ""
        check("no judge outputs: 48 rows, Tables 4-7 and 4-8 skipped, validated, the run summary says so",
              proc.returncode == 0 and data.get("numeric_comparison_rows") == 48
              and result.get("4-7") == result.get("4-8") == "skipped_judge_outputs_not_available"
              and result.get("4-10") == "human_audit_skipped" and "Tables 4-7, 4-8: skipped" in summary,
              (proc.stdout + proc.stderr)[-300:])

        proc, data, overview = report(edited_run(source, tmp / "no_robustness", judge="no_robustness"))
        result = {r["table"]: r["result"] for r in overview}
        check("judge outputs without the robustness runs: 51 rows, Table 4-8 skipped, validated",
              proc.returncode == 0 and data.get("numeric_comparison_rows") == 51
              and result.get("4-8") == "skipped_judge_outputs_not_available" and result.get("4-7") != result.get("4-8"),
              (proc.stdout + proc.stderr)[-300:])

        proc, data, overview = report(edited_run(source, tmp / "scored", scored=149))
        numeric = tmp / "scored" / "results_report" / "numeric_comparison.csv"
        rows = list(csv.DictReader(numeric.open(encoding="utf-8"))) if proc.returncode == 0 else []
        check("a robustness group with 149 scored repeats is reported, not blocked",
              proc.returncode == 0
              and any("149 scored of the 150 sampled" in r["condition"] for r in rows if r["table"] == "4-8"),
              (proc.stdout + proc.stderr)[-300:])

        proc = run(BUILD_REPORT, "--run-root", tmp / "complete")
        check("an output folder that is not empty is refused",
              proc.returncode != 0 and "new/empty" in (proc.stdout + proc.stderr))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
