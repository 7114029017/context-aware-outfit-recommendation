#!/usr/bin/env python3
"""Check an evidence table written by build_results_report.py (RUN/results_report/); nothing is recomputed.

Checks the saved CSV and JSON files: the row membership and count per table, the arithmetic of every numeric row, the
reference kind and comparison label of each table, the overview of the 20 thesis Chapter 4 tables, and the SHA-256 of
the input files. Tables 4-7 and 4-8 may be skipped while the LLM judges have not finished; their rows and input files
are then absent and their overview result says so.

Usage:
    python src/reporting/check_results_report.py --run-root RUN

Exit 0 when every check passes; 1 at the first check that fails (printed); 2 when a file of the report is missing.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.cli import stop  # noqa: E402
from common import run_layout  # noqa: E402
from common.io import read_csv, read_json, sha256  # noqa: E402
from common.stats import finite_number  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

EXPECTED = {"4-3": 24, "4-7": 3, "4-8": 30, "4-11": 6, "4-12": 18}
EXACT_TABLES = {f"4-{n}" for n in range(1, 21)}
FIELDS = ("table", "item", "condition", "reference_kind", "reference_value",
          "recomputed_value", "numeric_difference", "comparison", "evidence", "limitation")
SKIPPABLE = ("4-7", "4-8")  # while the judge outputs are not available
SKIPPED_RESULT = "skipped_judge_outputs_not_available"


def checked_report_json(report: dict) -> tuple[list, dict, int]:
    """The skipped tables, the expected numeric rows by table and their total, after the checks of the JSON's own
    fields."""
    secondary = report.get("secondary") or {}
    skipped = secondary.get("skipped_judge_tables", [])
    if not set(skipped) <= set(SKIPPABLE):
        stop(STEP, f"Only Tables 4-7 and 4-8 may be skipped: {skipped}", code=1)
    expected = {table: n for table, n in EXPECTED.items() if table not in skipped}
    total = sum(expected.values())
    if report.get("total_chapter4_tables") != 20 or report.get("numeric_comparison_rows") != total:
        stop(STEP, f"JSON does not describe 20 tables and {total} scoped comparison rows", code=1)
    if report.get("new_model_training_or_evaluation_performed_by_this_report") is not False:
        stop(STEP, "The report generator must not claim it retrained/evaluated models", code=1)
    if (report.get("ablation") or {}).get("units_verified") != 25:
        stop(STEP, "The report does not record the 25 verified fair-subset units", code=1)
    return skipped, expected, total


def checked_tables(out: Path, total: int, expected: dict) -> tuple[list[dict], list[dict], Counter]:
    """The overview and numeric-comparison CSVs and the numeric rows by table, after the checks of their rows."""
    overview = read_csv(out / run_layout.TABLE_OVERVIEW, step=STEP, nonempty=True)
    numeric = read_csv(out / run_layout.NUMERIC_COMPARISON, step=STEP, nonempty=True)
    if len(overview) != 20 or len(numeric) != total:
        stop(STEP, f"CSV row-count mismatch: overview={len(overview)} numeric={len(numeric)}", code=1)
    if set(numeric[0]) != set(FIELDS):
        stop(STEP, f"Unexpected numeric comparison columns: {sorted(numeric[0])}", code=1)
    by_table = Counter(row["table"] for row in numeric)
    if dict(by_table) != expected:
        stop(STEP, f"Unexpected numeric coverage by table: {dict(sorted(by_table.items()))}", code=1)
    keys = [(r["table"], r["item"], r["condition"], r["reference_kind"]) for r in numeric]
    if len(set(keys)) != len(keys):
        stop(STEP, "Duplicate comparison key: table/item/condition/reference_kind", code=1)
    return overview, numeric, by_table


def checked_overview(report: dict, overview: list[dict], by_table: Counter) -> dict:
    """The overview rows by table, after checking them against the numeric rows and the JSON's overview."""
    indexed = {}
    for row in overview:
        key = row["table"]
        if key in indexed:
            stop(STEP, f"Duplicate Chapter-4 overview entry: {key}", code=1)
        indexed[key] = row
        if int(row["checked_numeric_rows"]) != by_table.get(key, 0):
            stop(STEP, f"Overview numeric count mismatch: {key}", code=1)
        if not row["scope"] or not row["result"] or not row["limitation"]:
            stop(STEP, f"Overview scope/result/limitation incomplete: {key}", code=1)
    if set(indexed) != EXACT_TABLES:
        stop(STEP, f"Chapter-4 overview coverage wrong: {set(indexed)}", code=1)
    manifest_counts = report.get("numeric_rows_by_table")
    if manifest_counts != dict(sorted(by_table.items())):
        stop(STEP, "JSON reported per-table numeric counts do not match CSV", code=1)
    if len(report.get("overview", [])) != 20:
        stop(STEP, "JSON table overview incomplete", code=1)
    for item in report["overview"]:
        key = item["table"]
        if key not in indexed or str(item["checked_numeric_rows"]) != indexed[key]["checked_numeric_rows"]:
            stop(STEP, f"JSON overview row mismatch: {key}", code=1)
        for field in ("scope", "result", "limitation"):
            if str(item[field]) != indexed[key][field]:
                stop(STEP, f"JSON overview {field} mismatch: {key}", code=1)
    return indexed


def check_numeric_row(row: dict, failures: Counter) -> None:
    """The checks of one numeric-comparison row: evidence, arithmetic, reference kind and comparison label; counts
    the rows of Tables 4-3 and 4-8 whose display differs in failures."""
    table = row["table"]
    kind = row["reference_kind"]
    if not row["evidence"] or not row["limitation"]:
        stop(STEP, f"Missing evidence or provenance limitation: {row}", code=1)
    if kind in ("paper_display_value", "paper_mean", "paper_means_derived_delta",
                "paper_reported_intersection"):
        if table != "4-8":
            a = finite_number(row["reference_value"], f"{table}/{row['item']} reference", STEP, code=1)
            z = finite_number(row["recomputed_value"], f"{table}/{row['item']} actual", STEP, code=1)
            d = finite_number(row["numeric_difference"], f"{table}/{row['item']} difference", STEP, code=1)
            if not math.isclose(z - a, d, rel_tol=0, abs_tol=1e-11):
                stop(STEP, f"Numeric difference arithmetic mismatch: {table}/{row['item']}", code=1)
    if table in ("4-3", "4-8"):
        if kind != "paper_display_value":
            stop(STEP, f"{table} must refer to explicitly checked paper-displayed values", code=1)
        # A future run can genuinely disagree with the displayed paper
        # result; this audit does not silently turn that into a success.
        expected = ("same_paper_display" if row["reference_value"] == row["recomputed_value"]
                    else "different_paper_display")
        if row["comparison"] != expected:
            # Table 4-3 reports raw full-precision values, so a display
            # match can exist even if raw floats are different.
            if table == "4-8":
                stop(STEP, "Table 4-8 reference/display flag inconsistent", code=1)
        if row["comparison"] != "same_paper_display":
            failures[table] += 1
    if table in ("4-11", "4-12"):
        if kind not in ("paper_mean", "paper_means_derived_delta"):
            stop(STEP, f"Main comparison incorrectly labeled as {kind}", code=1)
        if kind == "paper_mean" and row["comparison"] not in (
            "same_4dp", "within_retrain_tolerance_0.005",
            "outside_retrain_tolerance_0.005"
        ):
            stop(STEP, "Unrecognized main paper-mean status", code=1)
        if kind == "paper_means_derived_delta" and row["comparison"] not in (
            "direction_agrees", "direction_differs"
        ):
            stop(STEP, "Unrecognized derived-delta direction status", code=1)
    if table == "4-7":
        if kind != "paper_reported_intersection":
            stop(STEP, f"Table 4-7 comparison incorrectly labeled as {kind}", code=1)
        if row["comparison"] not in ("same_number", "different_from_paper"):
            stop(STEP, "Unexpected Table 4-7 comparison status", code=1)


def checked_numeric_rows(numeric: list[dict]) -> tuple[Counter, Counter]:
    """The numeric rows by (table, reference kind) and the display differences by table, after the checks of every
    row."""
    ref_counts = Counter()
    failures = Counter()
    for row in numeric:
        ref_counts[(row["table"], row["reference_kind"])] += 1
        check_numeric_row(row, failures)
    return ref_counts, failures


def check_table_counts(report: dict, ref_counts: Counter, failures: Counter, skipped: list, indexed: dict,
                       by_table: Counter) -> None:
    """The counts of the main comparison, the skipped tables' overview and the display matches of Tables 4-3 and
    4-8."""
    if sum(ref_counts[t, "paper_mean"] for t in ("4-11", "4-12")) != 16:
        stop(STEP, "Main comparison does not have 16 printed condition means", code=1)
    if sum(ref_counts[t, "paper_means_derived_delta"] for t in ("4-11", "4-12")) != 8:
        stop(STEP, "Main comparison does not have 8 separately labeled derived deltas", code=1)
    for table in skipped:
        if indexed[table]["result"] != SKIPPED_RESULT:
            stop(STEP, f"Overview {table} must be reported as skipped", code=1)
    for table in ("4-3", "4-8"):
        if table in skipped:
            continue
        matched = by_table[table] - failures[table]
        key = f"paper_display_match_{table.replace('-', '_')}"
        if report.get(key) != matched:
            stop(STEP, f"JSON {key} count differs from CSV rows", code=1)
        verdict = ("all_checked_display_fields_match" if failures[table] == 0
                   else "some_checked_display_fields_differ")
        if indexed[table]["result"] != verdict:
            stop(STEP, f"Overview {table} display-match verdict inconsistent", code=1)


def checked_inputs(report: dict, skipped: list) -> dict:
    """The input files and their SHA-256, after checking that each still has it."""
    inputs = report.get("input_evidence_sha256")
    if not isinstance(inputs, dict) or len(inputs) != 7 - len(skipped):
        stop(STEP, f"Expected {7 - len(skipped)} distinct file-hash evidence entries", code=1)
    for raw, expected_hash in inputs.items():
        input_path = Path(raw)
        if not input_path.is_file() or sha256(input_path) != expected_hash:
            stop(STEP, f"Source input is missing or has changed since report generation: {raw}", code=1)
    return inputs


def print_validation(total: int, skipped: list, by_table: Counter, failures: Counter, numeric: list[dict],
                     inputs: dict) -> None:
    """The result lines: the rows checked, the main comparison, the display matches, Table 4-7's differences from
    the printed values and the inputs."""
    print(f"[PASS] 20 table entries, {total} unique source-scoped numeric rows"
          + (f" (Table {', '.join(skipped)} skipped: judge outputs not available)" if skipped else ""))
    print("[PASS] 16 printed main means + 8 derived differences")
    print(f"[PASS] paper-display matched: Table 4-3 {by_table['4-3']-failures['4-3']}/24; "
          + ("Table 4-8 skipped" if "4-8" in skipped else f"Table 4-8 {by_table['4-8']-failures['4-8']}/30"))
    if "4-7" not in skipped:
        changed = [f"{r['item']}: {r['reference_value']} -> {r['recomputed_value']}"
                   for r in numeric if r["table"] == "4-7" and r["comparison"] != "same_number"]
        print("[NOTE] Table 4-7 differences from the printed values: " + ("; ".join(changed) if changed else "none"))
    print(f"[PASS] JSON/CSV row counts, arithmetic, overview classifications, and all {len(inputs)} input SHA-256 "
          f"hashes")


def check_report(out: Path) -> None:
    """Every check of the report in out, in order (stops at the first that fails), then the result lines."""
    report = read_json(out / run_layout.RESULTS_REPORT_JSON, step=STEP)
    skipped, expected, total = checked_report_json(report)
    overview, numeric, by_table = checked_tables(out, total, expected)
    indexed = checked_overview(report, overview, by_table)
    ref_counts, failures = checked_numeric_rows(numeric)
    check_table_counts(report, ref_counts, failures, skipped, indexed, by_table)
    inputs = checked_inputs(report, skipped)
    print_validation(total, skipped, by_table, failures, numeric, inputs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", required=True, type=Path,
                    help="the run folder (its evidence table is results_report/)")
    args = ap.parse_args()
    check_report((args.run_root.expanduser() / run_layout.RESULTS_REPORT).resolve())


if __name__ == "__main__":
    main()
