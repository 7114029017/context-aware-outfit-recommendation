#!/usr/bin/env python3
"""Run-level summary of a full run (RUN/reproduction_summary.json and .md), from the run's summaries.

Reads the main-experiment acceptance, the fair-subset summary, the secondary-analysis matrix, the Table 4-3 manifest
and the Chapter 4 evidence table (build_results_report.py); stops when the evidence table is missing or incomplete.

Usage:
    python src/reporting/build_run_summary.py --run-root RUN
"""
from __future__ import annotations

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.cli import stop  # noqa: E402
from common import run_layout  # noqa: E402
from common.io import read_json, write_json  # noqa: E402
from common import paths  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

# Tables 4-7 and 4-8 have no rows while the LLM judges have not finished (build_results_report.py records them as
# skipped).
SKIPPABLE_JUDGE_ROWS = {"4-7": 3, "4-8": 30}
NUMERIC_ROWS = 81


def run_summary_evidence(run: Path) -> tuple[dict, dict, dict, Path, dict, dict, list]:
    """The main-experiment acceptance, the fair-subset summary, the secondary matrix, the Table 4-3 manifest (its path
    inside the run, and its content), the evidence table and the tables it skipped; stops when the evidence table is
    missing or incomplete."""
    main_acc = read_json(run_layout.main_summary(run) / run_layout.MAIN_REPRODUCTION_ACCEPTANCE, step=STEP)
    fair = read_json(run_layout.ablation_summary(run) / run_layout.FAIR_SUBSET_SUMMARY, step=STEP)
    secondary = read_json(run_layout.secondary_dir(run) / run_layout.SECONDARY_MATRIX_JSON, step=STEP)
    proxy_report = (run_layout.analysis_dir(Path(), run_layout.SECONDARY, "environment_proxy")
                    / run_layout.TABLE_4_3_MANIFEST)
    proxy = read_json(run / proxy_report, step=STEP)
    results_report = read_json(run_layout.results_report_dir(run) / run_layout.RESULTS_REPORT_JSON, step=STEP)
    skipped = (results_report.get("secondary") or {}).get("skipped_judge_tables", [])
    if (
        results_report.get("total_chapter4_tables") != 20
        or not set(skipped) <= set(SKIPPABLE_JUDGE_ROWS)
        or results_report.get("numeric_comparison_rows") != NUMERIC_ROWS - sum(SKIPPABLE_JUDGE_ROWS[t] for t in skipped)
    ):
        stop(STEP, "Missing/incomplete Chapter 4 evidence table (build_results_report.py); cannot declare the "
                   "run complete")
    return main_acc, fair, secondary, proxy_report, proxy, results_report, skipped


def run_summary_lines(payload: dict, modules: list[dict], skipped: list) -> list[str]:
    """The lines of reproduction_summary.md."""
    lines = [
        "# Run summary",
        "",
        f"- Main reproduction: **{payload['main']['overall']}**",
        f"- All 8 main Context−Original directions positive: "
        f"**{payload['main']['all_primary_context_deltas_positive']}**",
        f"- All 16 main condition means within retraining tolerance: "
        f"**{payload['main']['all_condition_means_within_numeric_threshold']}**",
        f"- Fair-subset units verified: **{payload['ablation']['units_verified']}/25**",
        "- Fair subset: **rebuilt by rule from the data folder's factor split**",
        f"- Secondary-analysis overall: **{payload['secondary']['overall']}**",
        f"- Table 4-3 distributions, thesis display fields matched: "
        f"**{payload['table_4_3']['all_listed_paper_fields_match_display_precision']}**",
        f"- Chapter 4 evidence table: **{payload['chapter4']['total_chapter4_tables']}/20** tables, "
        f"**{payload['chapter4']['numeric_comparison_rows']}** numeric rows against the thesis's printed values.",
        *([f"- Chapter 4 Tables {', '.join(skipped)}: skipped, the LLM judges of this data folder have not finished "
           "(run scripts/refresh_after_judging.sh when they have)."] if skipped else []),
        "",
        "## Outputs",
        "",
        "- Main: `main/summary/main_reproduction_summary.csv`",
        "- Ablation: `ablation/summary/`",
        "- Secondary: `secondary/secondary_matrix.md`",
        "- Table 4-3: `secondary/environment_proxy/table_4_3_manifest.json`",
        "- Chapter 4 table-by-table overview: `results_report/results_report.md`",
        "- Chapter 4 numeric comparisons: `results_report/numeric_comparison.csv`",
        "",
        "## Secondary modules",
        "",
        "| Module | Status |",
        "|---|---|",
    ]
    for row in modules:
        lines.append(f"| {row['module']} | **{row['status']}** |")
    lines += [
        "",
        "## Interpretation",
        "",
        "The model code (third_party/outfit_transformer and src/training/model) runs through the pipeline of "
        "src/training: it prepares paths, seeds, the standardized decoder, output folders, aggregation and the "
        "comparison with the thesis's printed means; it does not replace the model implementation.",
        "",
    ]
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", required=True)
    args = ap.parse_args()

    run = Path(args.run_root).expanduser()
    run = (run if run.is_absolute() else paths.REPO_ROOT / run).resolve()

    main_acc, fair, secondary, proxy_report, proxy, results_report, skipped = run_summary_evidence(run)

    modules = []
    for row in secondary.get("modules", []):
        modules.append({
            "module": row.get("module"),
            "status": row.get("status"),
            "evidence": row.get("evidence"),
        })

    payload = {
        "classification": "run summary",
        "run_root": str(run.relative_to(paths.REPO_ROOT)) if paths.REPO_ROOT in run.parents else run.name,
        "main": {
            "overall": main_acc.get("overall"),
            "all_primary_context_deltas_positive": main_acc.get("all_primary_context_deltas_positive"),
            "all_condition_means_within_numeric_threshold":
                main_acc.get("all_condition_means_within_numeric_threshold"),
            "summary_csv": (run_layout.main_summary(Path()) / run_layout.MAIN_REPRODUCTION_SUMMARY).as_posix(),
        },
        "ablation": {
            "classification": fair.get("classification"),
            "units_verified": fair.get("units_verified"),
            "batch_status": fair.get("batch_status"),
            "subset": "rebuilt by rule from the data folder's factor split",
            "summary_dir": run_layout.ablation_summary(Path()).as_posix(),
        },
        "secondary": {
            "overall": secondary.get("overall"),
            "modules": modules,
            "summary_md": (run_layout.secondary_dir(Path()) / run_layout.SECONDARY_MATRIX_MD).as_posix(),
        },
        "chapter4": {
            "classification": results_report["classification"],
            "total_chapter4_tables": results_report["total_chapter4_tables"],
            "numeric_comparison_rows": results_report["numeric_comparison_rows"],
            "paper_display_match_4_3": results_report.get("paper_display_match_4_3"),
            "paper_display_match_4_8": results_report.get("paper_display_match_4_8"),
            "main_condition_means_within_retrain_tolerance": results_report.get("main_mean_status"),
            "report_md": f"{run_layout.RESULTS_REPORT}/{run_layout.RESULTS_REPORT_MD}",
            "numeric_comparison_csv": f"{run_layout.RESULTS_REPORT}/{run_layout.NUMERIC_COMPARISON}",
            "overview_csv": f"{run_layout.RESULTS_REPORT}/{run_layout.TABLE_OVERVIEW}",
            "evidence_json": f"{run_layout.RESULTS_REPORT}/{run_layout.RESULTS_REPORT_JSON}",
            **({"skipped_tables_judge_outputs_not_available": skipped} if skipped else {}),
        },
        "table_4_3": {
            "source": "the train/valid/test temperature records of the data folder",
            "n_unique_primary_rows": proxy.get("n_unique_primary_rows"),
            "all_listed_paper_fields_match_display_precision":
                proxy.get("all_listed_paper_fields_match_display_precision"),
            "standalone_source_values_consistent_on_overlap":
                proxy.get("standalone_source_values_consistent_on_overlap"),
            "report": proxy_report.as_posix(),
        },
        "interpretation": [
            "The main experiment trains and evaluates five seeds of each model on the run's data folder.",
            "The fair-subset ablation uses the subset rebuilt by rule from the data folder's factor split.",
            "The secondary analyses keep their own exact/partial labels (secondary/secondary_matrix.md).",
        ],
    }

    out_json = run / run_layout.REPRODUCTION_SUMMARY_JSON
    out_md = run / run_layout.REPRODUCTION_SUMMARY_MD
    write_json(out_json, payload, indent=2)
    out_md.write_text("\n".join(run_summary_lines(payload, modules, skipped)), encoding="utf-8")
    print(f"[OK] wrote {out_json}")
    print(f"[OK] wrote {out_md}")


if __name__ == "__main__":
    main()
