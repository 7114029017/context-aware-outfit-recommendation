#!/usr/bin/env python3
"""Evidence table of a run's thesis Chapter 4 results (RUN/results_report/), assembled from the run's outputs.

Every thesis Chapter 4 table (4-1 to 4-20) gets one overview row: what the run computes for it, where, and how it
compares. Numeric rows compare the run's values with the values printed in the thesis where the repository has them:
Table 4-3 (24 display fields of the CLO, MET and temperature distributions), Table 4-7 (the bottom-p intersections of
the two judges), Table 4-8 (30 display fields of the prompt robustness) and Tables 4-11 and 4-12 (the 16 five-seed
condition means and the 8 Context minus Original differences). The LLM judges run separately from the 35 training
units; while their outputs are missing, Tables 4-7 and 4-8 have no numeric rows and are reported as skipped. Nothing
is trained, evaluated or recomputed here.

Usage:
    python src/reporting/build_results_report.py --run-root RUN [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from analyses.secondary.check_matrix import validate as validate_secondary  # noqa: E402
from common.cli import stop  # noqa: E402
from common import run_layout  # noqa: E402
from common import paths  # noqa: E402
from common.io import read_csv, read_json, sha256, write_csv, write_json  # noqa: E402
from common.stats import finite_number  # noqa: E402
from common.units import MAIN_METRICS, MAIN_VARIANTS  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

METRIC_LABELS = ("CP AUC", "CP FITB Acc", "OR R@1", "OR R@3",
                 "OR R@5", "OR R@10", "OR R@30", "OR R@50")
CONDITIONS = (*MAIN_VARIANTS, "context_minus_original")
FIELDS = ("table", "item", "condition", "reference_kind", "reference_value",
          "recomputed_value", "numeric_difference", "comparison", "evidence", "limitation")
TABLE_NOTES = {  # table: (scope, note)
    "4-1": ("environment",
            "The run records its own software and hardware (environment/); the thesis environment is not reproduced."),
    "4-2": ("method", "The model code runs with the standardized decoder (torch.nn.TransformerDecoderLayer)."),
    "4-3": ("numeric",
            "24 display fields of the CLO, MET and temperature distributions of the data folder against the thesis's "
            "printed values."),
    "4-4": ("extension", "Length correlations: extension step text_length (extensions/text_length/)."),
    "4-5": ("extension",
            "Matched-subset and bucket tables of the description length: extension step text_length "
            "(extensions/text_length/)."),
    "4-6": ("run_values", "Target-clue counts over the run's CIR queries (secondary/target_clue/); no printed value is "
                          "compared."),
    "4-7": ("numeric", "Bottom-p intersections of the two judges' scores against the thesis's printed values; tied "
                       "scores at the cut-offs are ordered by outfit number, and supplementary/judge_audit_analyses "
                       "gives the range over all orders of the ties."),
    "4-8": ("numeric",
            "30 display fields of the six prompt-robustness compare files (150 descriptions sampled from the formal "
            "scores; a description whose repeat never parsed is left out, so a group can have fewer) against the "
            "thesis's printed values."),
    "4-9": ("run_values", "30-case coverage of the human audit (secondary/human_audit_recompute/)."),
    "4-10": ("run_values", "The human judgments against the judge scores (secondary/human_audit_recompute/)."),
    "4-11": ("numeric",
             "Five-seed CP condition means against the thesis's printed means; SD, CI, p and effect sizes are not "
             "compared."),
    "4-12": ("numeric",
             "Five-seed CIR condition means against the thesis's printed means; SD, CI, p and significance marks are "
             "not compared."),
    "4-13": ("run_values", "Fair-subset CP means of Original and Context (ablation/summary/condition_means.csv); "
                          "no printed value is compared."),
    "4-14": ("run_values", "Fair-subset CIR means of Original and Context (ablation/summary/condition_means.csv); "
                          "no printed value is compared."),
    "4-15": ("run_values", "Fair-subset CP means without each factor (ablation/summary/condition_means.csv); "
                          "no printed value is compared."),
    "4-16": ("run_values", "Fair-subset CIR means without each factor (ablation/summary/condition_means.csv); "
                          "no printed value is compared."),
    "4-17": ("run_values", "Ranks of case 1 in the run (supplementary/run_level_analyses/case_ranks.csv); the printed "
                          "ranks are not compared."),
    "4-18": ("run_values", "Ranks of case 2 in the run (supplementary/run_level_analyses/case_ranks.csv); the printed "
                          "ranks are not compared."),
    "4-19": ("extension", "Color-shift analysis of the run: extension step color (extensions/color_analysis/)."),
    "4-20": ("run_values", "Ranks of the failure case in the run "
                          "(supplementary/run_level_analyses/qualitative_failure_cases.csv); the printed ranks are not "
                          "compared."),
}
SKIPPABLE_JUDGE_ROWS = {"4-7": 3, "4-8": 30}  # while the judge outputs are not available
NUMERIC_ROWS = 81  # 4-3: 24, 4-7: 3, 4-8: 30, 4-11: 6, 4-12: 18
SKIPPED_RESULT = "skipped_judge_outputs_not_available"


def json_object(path: Path) -> dict:
    obj = read_json(path, step=STEP)
    if not isinstance(obj, dict):
        stop(STEP, f"Expected JSON object: {path}")
    return obj


def require_keys(rows: list[dict], keys: tuple[str, ...], expected: set[tuple]) -> dict:
    found = {}
    for row in rows:
        try:
            key = tuple(row[name] for name in keys)
        except KeyError as e:
            stop(STEP, f"Required CSV key missing: {e}")
        if key in found:
            stop(STEP, f"Duplicate input row {key}")
        found[key] = row
    if set(found) != expected:
        stop(STEP, f"Input keys wrong: missing={sorted(expected - set(found))}; "
                   f"unexpected={sorted(set(found) - expected)}")
    return found


def add_row(rows: list[dict], table: str, item: str, condition: str,
        ref_kind: str, reference: object, observed: object, verdict: str,
        evidence: Path, limitation: str = "", difference: object = "") -> None:
    rows.append({
        "table": table, "item": item, "condition": condition,
        "reference_kind": ref_kind,
        "reference_value": "" if reference is None else str(reference),
        "recomputed_value": "" if observed is None else str(observed),
        "numeric_difference": "" if difference == "" else str(difference),
        "comparison": verdict, "evidence": str(evidence),
        "limitation": limitation or TABLE_NOTES[table][1],
    })


def check_main(path: Path, rows: list[dict]) -> None:
    comparison = read_csv(path, step=STEP, nonempty=True)
    expected = {(metric, cond) for metric in MAIN_METRICS for cond in CONDITIONS}
    indexed = require_keys(comparison, ("metric", "condition"), expected)
    for metric, label in zip(MAIN_METRICS, METRIC_LABELS):
        table = "4-11" if metric.startswith("cp_") else "4-12"
        for condition in CONDITIONS:
            src = indexed[metric, condition]
            got = finite_number(src.get("reproduced_mean"), f"{metric}/{condition}/reproduced", STEP)
            paper = finite_number(src.get("paper_mean"), f"{metric}/{condition}/paper", STEP)
            difference = got - paper
            if condition == "context_minus_original":
                # This thesis value is derived from the two printed means (summarize_main_results.py);
                # it is not a separately printed difference or a significance-test result.
                kind = "paper_means_derived_delta"
                verdict = "direction_agrees" if got > 0 and paper > 0 else "direction_differs"
            else:
                kind = "paper_mean"
                if round(got, 4) == round(paper, 4):
                    verdict = "same_4dp"
                elif abs(difference) <= 0.005:
                    verdict = "within_retrain_tolerance_0.005"
                else:
                    verdict = "outside_retrain_tolerance_0.005"
                expected_verdict = {
                    "same_4dp": "exact",
                    "within_retrain_tolerance_0.005": "numerically_close",
                    "outside_retrain_tolerance_0.005": "outside_numeric_tolerance",
                }[verdict]
                if src.get("status") != expected_verdict:
                    stop(STEP, f"Paper comparison status inconsistent: {metric}/{condition}")
                if int(src.get("n_seeds", 0)) != 5:
                    stop(STEP, f"Not a five-seed paper comparison: {metric}/{condition}")
                finite_number(src.get("reproduced_sd"), f"{metric}/{condition}/std", STEP)
            add_row(rows, table, label, condition, kind, paper, got, verdict,
                path, difference=difference)


def check_ablation(directory: Path) -> dict:
    """The fair-subset ablation: 25 verified units on one query set (no printed value is compared)."""
    summary = json_object(directory / run_layout.FAIR_SUBSET_SUMMARY)
    queries = summary.get("cir_evaluable_per_unit")
    if not (summary.get("units_verified") == 25
            and isinstance(queries, int) and queries > 0
            and summary.get("batch_status") == "PASSED_CANDIDATE_SOURCE"
            and summary.get("evaluation_query_membership_sha256")):
        stop(STEP, "Ablation summary has no verified 25-unit fair-subset identity with one query count in all units")
    if not (directory / run_layout.CONDITION_MEANS).is_file():
        stop(STEP, f"Missing the ablation means: {directory / run_layout.CONDITION_MEANS}")
    return {"units_verified": 25, "cir_evaluable_per_unit": queries}


def check_secondary(directory: Path, proxy_dir: Path, rows: list[dict]) -> dict:
    matrix_path = directory / run_layout.SECONDARY_MATRIX_JSON
    matrix = json_object(matrix_path)
    try:
        validate_secondary(matrix)
    except ValueError as e:
        stop(STEP, f"Secondary matrix invalid: {e}")
    modules = {m["module"]: m for m in matrix["modules"]}
    if modules[run_layout.SECONDARY_HUMAN_AUDIT]["status"] == "failed":
        stop(STEP, "Human audit module failed")
    judge = modules["judge_outputs"]
    proxy_path = proxy_dir / run_layout.TABLE_4_3_MANIFEST
    proxy = json_object(proxy_path)
    proxy_rows = read_csv(proxy_dir / "table_4_3_paper_field_comparison.csv", step=STEP, nonempty=True)
    expected_proxy = {(str(x["proxy"]), str(x["field"]))
                      for x in proxy.get("paper_field_comparison", [])}
    if len(expected_proxy) != 24:
        stop(STEP, "Table 4-3 manifest does not contain exactly 24 distinct paper fields")
    proxy_index = require_keys(proxy_rows, ("proxy", "field"), expected_proxy)
    for key, src in sorted(proxy_index.items()):
        ref = finite_number(src.get("paper"), f"Table 4-3 {key} paper", STEP)
        recomputed = finite_number(src.get("recomputed"), f"Table 4-3 {key} value", STEP)
        matched = str(src.get("paper_display_match", "")).lower() == "true"
        if str(src.get("paper_display_match", "")).lower() not in ("true", "false"):
            stop(STEP, f"Invalid Table 4-3 comparison flag: {key}")
        add_row(rows, "4-3", "/".join(key), "unique_outfit_proxy",
            "paper_display_value", ref, recomputed,
            "same_paper_display" if matched else "different_paper_display",
            proxy_dir / "table_4_3_paper_field_comparison.csv",
            difference=recomputed - ref)
    if bool(proxy.get("all_listed_paper_fields_match_display_precision")) != all(
            r["comparison"] == "same_paper_display" for r in rows if r["table"] == "4-3"):
        stop(STEP, "Table 4-3 manifest overall result differs from CSV")

    if modules["target_clue"]["status"] == "failed":
        stop(STEP, "Target-clue module failed")

    skipped = []
    if judge["status"] == "skipped":
        skipped.append("4-7")
    if not (directory / run_layout.SECONDARY_JUDGE / run_layout.TABLE_4_8_PAPER_FIELD_COMPARISON).is_file():
        skipped.append("4-8")
    if "4-7" not in skipped:
        check_table_4_7(directory, matrix_path, judge, rows)
    if "4-8" not in skipped:
        check_table_4_8(directory, judge, rows)
    return {"secondary_overall": matrix["overall"],
            "secondary_module_statuses": {name: obj["status"] for name, obj in modules.items()},
            "proxy_primary_unique_outfits": proxy.get("n_unique_primary_rows"),
            "data_source": matrix.get("data_source"), "skipped_judge_tables": skipped}


def check_table_4_7(directory: Path, matrix_path: Path, judge: dict, rows: list[dict]) -> None:
    judge_details = judge.get("details") or {}
    intersections = judge_details.get("table_4_7_paper_intersections")
    if not isinstance(intersections, list) or len(intersections) != 3:
        stop(STEP, "Table 4-7 paper intersection source not present in Judge report")
    bottom_path = directory / run_layout.SECONDARY_JUDGE / run_layout.BOTTOM_P_OVERLAP
    bottom = read_csv(bottom_path, step=STEP, nonempty=True)
    indexed_bottom = {}
    for src in bottom:
        p = finite_number(src.get("p(bottom)"), "bottom p", STEP)
        if p in indexed_bottom:
            stop(STEP, "Duplicate Judge bottom-p row")
        indexed_bottom[p] = src
    if set(indexed_bottom) != {.05, .10, .20}:
        stop(STEP, "Judge bottom-p percentages are missing/unexpected")
    observed_intersections = []
    for p, paper in zip((.05, .10, .20), intersections):
        val = int(finite_number(indexed_bottom[p].get("intersection"), "bottom intersection", STEP))
        paper = int(finite_number(paper, "paper bottom intersection", STEP))
        observed_intersections.append(val)
        add_row(rows, "4-7", f"bottom {p:.0%} intersection", "scores_of_both_judges",
            "paper_reported_intersection", paper, val,
            "same_number" if paper == val else "different_from_paper",
            bottom_path, difference=val - paper)
    if observed_intersections != judge_details.get("table_4_7_recomputed_intersections"):
        stop(STEP, "Judge Table 4-7 rows disagree with matrix detail")


def check_table_4_8(directory: Path, judge: dict, rows: list[dict]) -> None:
    judge_details = judge.get("details") or {}
    robustness_path = directory / run_layout.SECONDARY_JUDGE / run_layout.TABLE_4_8_PAPER_FIELD_COMPARISON
    robustness = read_csv(robustness_path, step=STEP, nonempty=True)
    judges = ("Gemma-3", "Qwen3-VL")
    variants = ("P0-R2", "P1", "P2")
    metrics = ("mean_abs_diff", "median_abs_diff", "max_abs_diff",
               "within_0_05_rate", "within_0_10_rate")
    expected_robustness = {(j, v, metric) for j in judges for v in variants for metric in metrics}
    idx = require_keys(robustness, ("judge", "variant", "field"), expected_robustness)
    for key, src in sorted(idx.items()):
        n = int(src.get("n_scored") or 0)
        # the descriptions of the 150 sampled whose repeat was parsed (judge_robustness.py tries an unparsed answer
        # again; one that never parses is left out, n < 150)
        if not 0 < n <= 150:
            stop(STEP, f"Judge robustness group must use 1 to 150 scored cases: {key}")
        paper = src["paper_display"]
        recomputed = src["recomputed_display"]
        matched = paper == recomputed
        if str(src.get("paper_display_match", "")).lower() != ("true" if matched else "false"):
            stop(STEP, f"Judge table 4-8 display comparison flag inconsistent: {key}")
        add_row(rows, "4-8", key[2], f"{key[0]}/{key[1]} {n} scored of the 150 sampled IDs",
            "paper_display_value", paper, recomputed,
            "same_paper_display" if matched else "different_paper_display", robustness_path)
    if bool(judge_details.get("table_4_8_paper_display_match")) != all(
            r["comparison"] == "same_paper_display" for r in rows if r["table"] == "4-8"):
        stop(STEP, "Table 4-8 matrix overall flag inconsistent with CSV")


def build_overview(rows: list[dict], secondary: dict) -> list[dict]:
    grouped = {k: [r for r in rows if r["table"] == k] for k in TABLE_NOTES}
    module = secondary["secondary_module_statuses"]
    skipped = secondary.get("skipped_judge_tables", [])
    overview = []
    for table, (kind, note) in TABLE_NOTES.items():
        rs = grouped[table]
        if table in skipped:
            result = SKIPPED_RESULT
        elif table in ("4-3", "4-8"):
            result = "all_checked_display_fields_match" if (
                rs and all(r["comparison"] == "same_paper_display" for r in rs)
            ) else "some_checked_display_fields_differ"
        elif table in ("4-11", "4-12"):
            conditions = [r for r in rs if r["reference_kind"] == "paper_mean"]
            result = ("main_condition_means_within_retrain_tolerance" if
                      conditions and all(r["comparison"] in (
                          "same_4dp", "within_retrain_tolerance_0.005") for r in conditions)
                      else "some_main_condition_means_outside_retrain_tolerance")
        elif table == "4-7":
            result = "all_checked_counts_match" if rs and all(
                r["comparison"] == "same_number" for r in rs
            ) else "checked_counts_differ"
        elif table in ("4-13", "4-14", "4-15", "4-16"):
            result = "ablation_25_units_verified_not_compared"
        elif table == "4-6":
            result = "target_clue_" + module["target_clue"]
        elif table in ("4-9", "4-10"):
            result = "human_audit_" + module[run_layout.SECONDARY_HUMAN_AUDIT]
        elif table in ("4-4", "4-5", "4-19"):
            result = "extension_step"
        else:
            result = "not_compared"
        overview.append({
            "table": table, "scope": kind, "checked_numeric_rows": len(rs),
            "result": result, "limitation": note,
        })
    return overview


def save_csv(path: Path, records: list[dict], fieldnames: tuple[str, ...]) -> None:
    if not records:
        stop(STEP, f"No rows to write: {path}")
    write_csv(path, fieldnames, records)


def results_report_lines(run: Path, rows: list[dict], skipped: list, overview: list[dict], report: dict,
                         secondary_status: dict) -> list[str]:
    """The lines of the Markdown report: the run, the rows compared, the overview of the 20 tables and the limits."""
    lines = [
        "# Chapter 4 evidence table",
        "",
        f"- Run: `{run.name}`; data folder: {secondary_status['data_source']}",
        f"- Numeric comparison rows: **{len(rows)}**, across the explicitly enumerated sources below.",
        *([f"- Skipped: Table {', '.join(skipped)} (the LLM judges of this data folder have not finished)"]
          if skipped else []),
        "- The overview covers **4-1 through 4-20**, including the tables without a printed reference.",
        "",
        "| Thesis table | Scope | Checked rows | Comparison result |",
        "|---|---|---:|---|",
    ]
    for row in overview:
        lines.append(
            f"| {row['table']} | {row['scope']} | {row['checked_numeric_rows']} "
            f"| {row['result']} |"
        )
    lines += [
        "",
        "## Interpretive boundaries",
        "",
    ] + ["- " + item for item in report["limitations"]]
    lines += [
        "",
        f"See `{run_layout.NUMERIC_COMPARISON}` for the references, recomputed values, differences and notes, and "
        f"`{run_layout.RESULTS_REPORT_JSON}` for the SHA-256 of the inputs.",
        "",
    ]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", required=True, help="a run folder with main/, ablation/ and secondary/")
    parser.add_argument("--out-dir", default=None, help="default: RUN/results_report (a new or empty folder)")
    args = parser.parse_args()

    run = paths.resolve(args.run_root)
    main_path = run_layout.main_summary(run) / run_layout.MAIN_REPRODUCTION_SUMMARY
    ablation = run_layout.ablation_summary(run)
    secondary = run_layout.secondary_dir(run)
    proxy = secondary / "environment_proxy"
    out = paths.resolve(args.out_dir) if args.out_dir else run / run_layout.RESULTS_REPORT
    inputs = (
        main_path, ablation / run_layout.FAIR_SUBSET_SUMMARY,
        secondary / run_layout.SECONDARY_MATRIX_JSON,
        secondary / run_layout.SECONDARY_JUDGE / run_layout.BOTTOM_P_OVERLAP,
        secondary / run_layout.SECONDARY_JUDGE / run_layout.TABLE_4_8_PAPER_FIELD_COMPARISON,
        proxy / run_layout.TABLE_4_3_MANIFEST,
        proxy / "table_4_3_paper_field_comparison.csv",
    )
    if any(out == p or out in p.parents for p in inputs):
        stop(STEP, "Output directory overlaps an evidence input")
    if out.exists() and any(out.iterdir()):
        stop(STEP, f"Use a new/empty report output directory: {out}")

    rows = []
    check_main(main_path, rows)
    ablation_status = check_ablation(ablation)
    secondary_status = check_secondary(secondary, proxy, rows)
    skipped = secondary_status["skipped_judge_tables"]
    expected_rows = NUMERIC_ROWS - sum(SKIPPABLE_JUDGE_ROWS[t] for t in skipped)
    if len(rows) != expected_rows:
        stop(STEP, f"Expected {expected_rows} numeric comparisons; got {len(rows)}")
    judge_inputs = {"4-7": secondary / run_layout.SECONDARY_JUDGE / run_layout.BOTTOM_P_OVERLAP,
                    "4-8": secondary / run_layout.SECONDARY_JUDGE / run_layout.TABLE_4_8_PAPER_FIELD_COMPARISON}
    inputs = tuple(p for p in inputs if p not in [judge_inputs[t] for t in skipped])
    overview = build_overview(rows, secondary_status)
    if len(overview) != 20:
        stop(STEP, "Not all twenty Chapter-4 table IDs represented")
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / run_layout.NUMERIC_COMPARISON, rows, FIELDS)
    save_csv(out / run_layout.TABLE_OVERVIEW, overview,
             ("table", "scope", "checked_numeric_rows", "result", "limitation"))
    report = {
        "classification": "evidence table of one run",
        "new_model_training_or_evaluation_performed_by_this_report": False,
        "total_chapter4_tables": 20,
        "numeric_comparison_rows": len(rows),
        "numeric_rows_by_table": dict(sorted(Counter(r["table"] for r in rows).items())),
        "paper_display_match_4_3": sum(r["comparison"] == "same_paper_display"
                                       for r in rows if r["table"] == "4-3"),
        "paper_display_match_4_8": sum(r["comparison"] == "same_paper_display"
                                       for r in rows if r["table"] == "4-8"),
        "main_mean_status": {
            "within_retrain_tolerance": sum(r["comparison"] in
                ("same_4dp", "within_retrain_tolerance_0.005")
                for r in rows if r["reference_kind"] == "paper_mean"),
            "total_condition_means": 16,
        },
        "ablation": ablation_status,
        "secondary": secondary_status,
        "input_evidence_sha256": {str(p): sha256(p) for p in inputs},
        "overview": overview,
        "limitations": [
            "Numeric rows exist only where the repository has the thesis's printed values (Tables 4-3, 4-7, 4-8, "
            "4-11 and 4-12); the other tables point to the run's own outputs.",
            "Tables 4-11 and 4-12: SD, CI, p, effect sizes and significance marks are not compared.",
            "The Context minus Original difference of Tables 4-11 and 4-12 is derived from the two printed means.",
            "The fair subset is rebuilt by rule from the data folder's factor split.",
            "Judge robustness uses the compare files of the run's data folder (src/judge/).",
        ],
    }
    write_json(out / run_layout.RESULTS_REPORT_JSON, report, indent=2, allow_nan=False)
    lines = results_report_lines(run, rows, skipped, overview, report, secondary_status)
    (out / run_layout.RESULTS_REPORT_MD).write_text("\n".join(lines), encoding="utf-8")
    print("[PASS] 20/20 Chapter 4 table IDs represented")
    print(f"[PASS] {len(rows)} explicitly sourced numeric comparison rows"
          + (f" (Table {', '.join(skipped)} skipped: judge outputs not available)" if skipped else ""))
    print("[OK]", out / run_layout.RESULTS_REPORT_MD)
    print("[OK]", out / run_layout.NUMERIC_COMPARISON)


if __name__ == "__main__":
    main()
