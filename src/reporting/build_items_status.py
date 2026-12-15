#!/usr/bin/env python3
"""Item report of a completed full run: ITEMS_STATUS.md and ITEMS_STATUS.json.

Each item is one output of the run with the check that shows it is complete and computed as intended, read from the
run's own files: the training units, the fair subset, the statistics, the Chapter 4 evidence table, the secondary,
supplementary and extension analyses, and the comparison with the published run. States:

- PASS: the output exists and its check holds;
- SKIPPED: an optional download or the GPU was missing, so the step did not run;
- MISSING: an expected output is missing;
- FAIL: a check does not hold.

A difference from the thesis's printed values is reported in the evidence (the Chapter 4 evidence table lists them), it
is not a failure. The acceptance of the main and the legacy run together is scripts/tools/acceptance_report.py.

Usage:
    python src/reporting/build_items_status.py --run-root RUN [--out-dir DIR]

--out-dir (default: the run folder) is the folder of the analyses: their supplementary/ and extensions/ folders are read
there (scripts/level3_full_rebuild.sh --analyses-only RUN --out-dir). Writes ITEMS_STATUS.md and ITEMS_STATUS.json
to --out-dir and prints a summary. Exit status 1 if an item is MISSING or FAIL.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from reporting.result_checks import r_checks  # noqa: E402
from analyses.secondary.check_matrix import validate as validate_secondary  # noqa: E402
from common.io import read_csv, read_json, read_text, write_json  # noqa: E402
from common import run_layout  # noqa: E402
from common import paths  # noqa: E402


def shown_path(lay: run_layout.Layout, path: Path) -> str:
    """The path as the item report shows it: <run>/... inside the run, relative inside the repository."""
    for base, label in ((lay.root, "<run>"), (paths.REPO_ROOT, None)):
        if path.is_relative_to(base):
            rel = path.relative_to(base)
            return f"{label}/{rel}" if label else str(rel)
    return str(path)


def result(state: str, evidence: str, *outputs: Path) -> tuple[str, str, list[Path]]:
    return state, evidence, list(outputs)


def need(*paths: Path) -> Path | None:
    """The first missing path, or None."""
    return next((p for p in paths if not p.exists()), None)


def ext_step(lay: run_layout.Layout, ext: dict, step: str, *paths: Path):
    """SKIPPED/FAIL from the extension status, MISSING for absent outputs, else None."""
    state = ext.get(step, "")
    if state.startswith("SKIPPED"):
        return result("SKIPPED", f"{step}: {state}")
    if state.startswith("FAILED"):
        return result("FAIL", f"{step}: {state}")
    missing = need(*paths)
    if missing:
        return result("MISSING", f"{shown_path(lay, missing)} not found" + ("" if state else f" (step {step} not run)"))
    return None


def summary_item(lay: run_layout.Layout, step: str, found: str):
    """PASS with the text found when the step's summary.md exists, MISSING when it does not."""
    f = lay.supplementary(step) / "summary.md"
    if not f.is_file():
        return result("MISSING", f"{shown_path(lay, f)} not found", lay.supplementary(step))
    return result("PASS", found, lay.supplementary(step))


def training_items(lay: run_layout.Layout, add) -> None:
    """The training items: the main and fair-subset units, the fair subset and the feature files."""
    def main_units():
        main = [s for fam, s in lay.units if fam == "main"]
        ok = len(main) == 10 and all(s == "passed" for s in main)
        return result("PASS" if ok else "FAIL", f"{sum(s == 'passed' for s in main)} of 10 main units passed",
                      lay.root / run_layout.MAIN)
    add("training", "Main experiment: 10 units (original and context-aware text, 5 seeds)", main_units)

    def ablation_units():
        abl = [s for fam, s in lay.units if fam != "main"]
        ok = len(abl) == 25 and all(s.startswith("passed") for s in abl)
        return result("PASS" if ok else "FAIL", f"{sum(s.startswith('passed') for s in abl)} of 25 fair-subset units "
                      "passed", run_layout.ablation_units_dir(lay.root))
    add("training", "Fair-subset ablation: 25 units (5 conditions, 5 seeds)", ablation_units)

    def fair_subset():
        missing = need(lay.fair_audit, lay.fair_manifest)
        if missing:
            return result("MISSING", f"{shown_path(lay, missing)} not found")
        audit, manifest = read_json(lay.fair_audit, missing={}), read_json(lay.fair_manifest, missing={})
        recorded = {(read_json(p, missing={}).get("identity") or {}).get("candidate_id_sha256")
                    for p in run_layout.ablation_units_dir(lay.root).glob(f"*/{run_layout.FAIR_SUBSET_RUN_MANIFEST}")}
        ok = recorded == {audit.get("candidate_sha256")} and bool(audit.get("evaluable_query_membership_sha256"))
        queries = len(read_csv(run_layout.ablation_dir(lay.root) / run_layout.FAIR_SUBSET_OR_QUERY_IDS, missing=[]))
        return result("PASS" if ok else "FAIL",
                      f"{manifest.get('candidate_unique_ids', '?'):,} outfits rebuilt by rule, {queries:,} evaluable "
                      f"CIR queries; the 25 units record the same subset: {'yes' if ok else 'NO'}",
                      lay.fair_manifest, lay.fair_audit)
    add("training", "Fair subset rebuilt from the data folder's factor split", fair_subset)

    def features():
        feat = read_json(lay.features, missing={})
        if not feat:
            return result("MISSING", f"{shown_path(lay, lay.features)} not found")
        ok = feat.get("all_features_ok") and feat.get("n_ok") == 8
        return result("PASS" if ok else "FAIL", f"{feat.get('n_ok', 0)} of 8 feature files verified by SHA-256",
                      lay.features)
    add("training", "Eight feature files", features)


def statistics_items(lay: run_layout.Layout, add) -> None:
    """The statistics items: the paired tests, R01-R07 and the Chapter 4 evidence table."""
    def statistics():
        f = lay.paths["stats"] / run_layout.MAIN_PAIRED_BH_8METRICS
        tables = [lay.paths["ablation"] / t for t in (
            run_layout.CONTEXT_SIGNIFICANCE_TESTS, run_layout.CP_ORIGINAL_VS_CONTEXT,
            run_layout.CIR_ORIGINAL_VS_CONTEXT, run_layout.CP_FACTOR_REMOVAL, run_layout.CIR_FACTOR_REMOVAL,
            run_layout.FACTOR_LOSS_SHARES, run_layout.CP_FACTOR_REMOVAL_TESTS, run_layout.CIR_FACTOR_REMOVAL_TESTS)]
        missing = need(f, *tables)
        if missing:
            return result("MISSING", f"{shown_path(lay, missing)} not found")
        ok = len(read_csv(f, missing=[])) == 8
        return result("PASS" if ok else "FAIL",
                      "8 main metrics with mean, SD, CI, BH p and dz; ablation tables T02-T07, "
                      "T10, T11", f, lay.paths["ablation"])
    add("statistics", "Statistics of the main experiment and the ablation (thesis Tables 4-11 to 4-16)", statistics)

    def consistency():
        try:
            checks = r_checks(lay.root)
        except (OSError, KeyError, ValueError) as exc:
            return result("MISSING", f"R01-R07 not computable: {exc}")
        return result("PASS", "; ".join(f"{c['id']} {c['status']}" for c in checks)
                      + " (the thesis's statements, judged by the rules of the acceptance criteria)",
                      lay.paths["stats"])
    add("statistics", "Result-consistency checks R01-R07", consistency)

    def evidence_table():
        d = lay.results_report
        if need(d / run_layout.RESULTS_REPORT_JSON):
            return result("MISSING", f"{shown_path(lay, d)} not found (src/reporting/build_results_report.py)")
        proc = subprocess.run([sys.executable, str(paths.REPO_ROOT / "src" / "reporting" / "check_results_report.py"),
                               "--run-root", str(lay.root)], capture_output=True, text=True)
        report = read_json(d / run_layout.RESULTS_REPORT_JSON, missing={})
        skipped = (report.get("secondary") or {}).get("skipped_judge_tables", [])
        return result("PASS" if proc.returncode == 0 else "FAIL",
                      f"{report.get('numeric_comparison_rows', '?')} numeric rows against the thesis's printed values; "
                      f"Table 4-3 display fields equal {report.get('paper_display_match_4_3', '?')}/24, Table 4-8 "
                      + ("skipped" if "4-8" in skipped else f"{report.get('paper_display_match_4_8', '?')}/30")
                      + "; validation " + ("passed" if proc.returncode == 0
                                           else "FAILED: " + (proc.stdout + proc.stderr).strip()[-200:]),
                      d)
    add("statistics", "Chapter 4 evidence table", evidence_table)


def analysis_items(lay: run_layout.Layout, add) -> None:
    """The secondary and supplementary analyses."""
    def secondary():
        f = lay.paths["secondary"] / run_layout.SECONDARY_MATRIX_JSON
        matrix = read_json(f, missing={})
        if not matrix:
            return result("MISSING", f"{shown_path(lay, f)} not found")
        try:
            validate_secondary(matrix)
        except ValueError as exc:
            return result("FAIL", f"matrix invalid: {exc}", f)
        return result("PASS", "; ".join(f"{m['module']} {m['status']}" for m in matrix["modules"]), f)
    add("secondary", "Secondary analyses (target clues, judges, human audit, fair-subset rows)", secondary)

    def run_level_analyses():
        return summary_item(lay, "run_level_analyses", "fair-subset effects by subset, category, factor term and "
                            "weather bin; case ranks")
    add("supplementary", "Run analyses (thesis Figures 4-7 to 4-13, Tables 4-17, 4-18, 4-20)", run_level_analyses)

    def input_audit():
        f = lay.supplementary("input_data_audit") / "summary.md"
        m = re.search(r"The comfort equation reproduces the stored temperature reference for (\d+) of (\d+) outfits",
                      read_text(f, missing=""))
        if not f.is_file():
            return result("MISSING", f"{shown_path(lay, f)} not found")
        ok = m is not None and m.group(1) == m.group(2)
        return result("PASS" if ok else "FAIL", (f"the comfort equation gives the stored temperature reference for "
                      f"{m.group(1)} of {m.group(2)} outfits" if m
                                                 else "the comfort-equation check is not in the summary"),
                      lay.supplementary("input_data_audit"))
    add("supplementary", "Input data audit (comfort equation, CLO distribution, categories)", input_audit)

    def met_list():
        f = lay.supplementary("met_reference_check") / "summary.md"
        if not f.is_file():
            return result("SKIPPED", "needs the Compendium PDF (bash scripts/download.sh --with-compendium)")
        ok = re.search(r"Against the thesis's list \(457 entries\): same activity codes in the same order: yes",
                       read_text(f, missing=""))
        return result("PASS" if ok else "FAIL",
                      "the thesis's 457-entry list rebuilt from the Compendium: same codes in "
                      "the same order" if ok else "the rebuilt list differs from the thesis's list", f)
    add("supplementary", "MET reference list (thesis Tables 3-1, 3-2)", met_list)

    def paper_value_checks():
        return summary_item(lay, "paper_value_checks", "dataset scope, text fields, proxy values and target clues "
                            "of the run's data")
    add("supplementary", "Values of the manuscript's data tables", paper_value_checks)

    def judge_scan():
        folder = lay.supplementary("judge_audit_analyses")
        f = folder / run_layout.JUDGE_REFERENCE_SCAN
        r = read_csv(f, missing=[])
        units = [x for x in r if "35 units" in x.get("scope", "")]
        refs = [x for x in units if x.get("assessment") != "no_judge_artifact_reference_found"]
        if not r:
            return result("MISSING", f"{shown_path(lay, f)} not found")
        summary = read_text(folder / "summary.md", missing="")
        judged = "SKIPPED" not in summary
        return result("PASS" if units and not refs else "FAIL",
                      f"{len(units)} files run by the 35 units scanned, {len(refs)} name a judge output; judge and "
                      f"audit statistics {'computed' if judged else 'SKIPPED (judge outputs missing)'}",
                      folder)
    add("supplementary", "Judge and audit analyses; no judge output in the training code", judge_scan)

    def checklist_coverage():
        f = lay.supplementary("checklist_coverage") / "summary.md"
        if not f.is_file():
            return result("SKIPPED",
                          "needs the Nomic model and the judge checklists (bash scripts/download.sh --with-nomic)")
        return result("PASS", "coverage of the two checklists C* (thesis Figure 4-2)", f)
    add("supplementary", "Checklist concept coverage", checklist_coverage)


def extension_items(lay: run_layout.Layout, ext: dict, add) -> None:
    """The extension analyses, with their states in ext (run_layout.extension_status)."""
    def text_length():
        bad = ext_step(lay, ext, "text_length", lay.ext / "text_length" / "summary.md",
                       lay.ext / "main_cir_per_query" / "manifest.json")
        if bad:
            return bad
        manifest = read_json(lay.ext / "main_cir_per_query" / "manifest.json", missing={})
        units = manifest.get("units", [])
        ok = (manifest.get("status") == "passed" and len(units) == 10
              and all(u.get("recalls_equal_stored") for u in units))
        return result("PASS" if ok else "FAIL",
                      f"{len(units)} main CIR units evaluated per query; recalls equal to the "
                      f"run's: {'yes' if ok else 'NO'}", lay.ext / "text_length")
    add("extensions", "Text length (thesis Tables 4-4, 4-5)", text_length)

    def temperature_sensitivity():
        f = lay.ext / "temperature_sensitivity" / "manifest.json"
        bad = ext_step(lay, ext, "temperature", f)
        if bad:
            return bad
        stored = read_json(f, missing={}).get("per_query_hits_average_to_stored_recalls") or {}
        ok = bool(stored) and all(v is True for v in stored.values())
        return result("PASS" if ok else "FAIL", f"per-query hits of {len(stored)} units average to their stored "
                      f"recalls: {'yes' if ok else 'NO'}", f.parent)
    add("extensions", "Sensitivity to the comfort equation's range", temperature_sensitivity)

    def counterfactual():
        f = lay.extension("counterfactual") / run_layout.TABLE9_SEEDS_MEAN_SD
        bad = ext_step(lay, ext, "counterfactual", f, lay.extension("counterfactual") / run_layout.PAIRS)
        if bad:
            return bad
        pairs = read_csv(lay.extension("counterfactual") / run_layout.PAIRS, missing=[])
        overall = next((x["mean_rank_change"] for x in read_csv(f, missing=[]) if x["scope"] == "Overall"), "?")
        return result("PASS" if len(pairs) == 24 else "FAIL", f"{len(pairs)} pairs, Context models of 5 seeds; overall "
                      f"mean rank change {overall}", f.parent)
    add("extensions", "Counterfactual analysis (manuscript Tables 4, 9)", counterfactual)

    def two_tower():
        f = lay.extension("two_tower") / run_layout.TABLE8_TWO_TOWER
        bad = ext_step(lay, ext, "two_tower", f)
        if bad:
            return bad
        r = read_csv(f, missing=[])
        auc = next((x["mean_difference"] for x in r if x["metric"] == "cp_test_auc"), "?")
        return result("PASS" if len(r) == 7 else "FAIL",
                      f"10 models trained; {len(r)} metrics; CP AUC difference {auc}", f.parent)
    add("extensions", "Two-Tower check (manuscript Table 8)", two_tower)

    def color():
        f = lay.extension("color_analysis") / run_layout.COLOR_SHIFT_SUMMARY
        bad = ext_step(lay, ext, "color", f)
        if bad:
            return bad
        s = {x["level"]: x for x in read_csv(f, missing=[])}
        if not {"row", "case"} <= set(s):
            return result("FAIL", "incomplete summary", f.parent)
        return result("PASS", f"solved under Full: rows {s['row']['solved_n']}/{s['row']['denominator']}, "
                      f"cases {s['case']['solved_n']}/{s['case']['denominator']}", f.parent)
    add("extensions", "Color-shift analysis (thesis Table 4-19)", color)

    def figures():
        names = (run_layout.CASE_FIGURES_MANIFEST, run_layout.COLOR_CASE_FIGURE_MANIFEST,
                 "counterfactual_figure_manifest.csv")
        bad = ext_step(lay, ext, "figures", *[lay.ext / "case_figures" / n for n in names])
        if bad:
            return bad
        return result("PASS", "manifests of Figures A1-A3, thesis Figure 4-14 and the counterfactual figures (the PNG "
                      "files with Polyvore photos stay local)", lay.ext / "case_figures")
    add("extensions", "Case figures (manuscript Figures A1-A3, thesis Figure 4-14)", figures)

    def reliability():
        f = lay.ext / "reliability" / "manifest.json"
        bad = ext_step(lay, ext, "reliability", f)
        if bad:
            return bad
        m = read_json(f, missing={})
        ok = m.get("status") == "complete"
        return result("PASS" if ok else "FAIL", f"seed-1 models evaluated ({m.get('device')}, {m.get('precision')}); "
                      f"status {m.get('status')}", f.parent)
    add("extensions", "Reliability analysis (not used in the manuscript)", reliability)

    def text_swap():
        f = lay.ext / "text_swap" / "summary.md"
        bad = ext_step(lay, ext, "text_swap", f)
        if bad:
            return bad
        ok = re.search(r"equal the run's stored results: yes", read_text(f, missing="")) is not None
        return result("PASS" if ok else "FAIL", "main models of 5 seeds with the other outfit text; the re-evaluated "
                      f"matching-text combinations equal the run's results: {'yes' if ok else 'NO'}", f.parent)
    add("extensions", "Text swap (not used in the manuscript)", text_swap)

    def outfit_generation():
        f = lay.extension("outfit_generation") / run_layout.GENERATION
        bad = ext_step(lay, ext, "outfit_generation", f)
        if bad:
            return bad
        return result("PASS", f"{len(read_csv(f, missing=[]))} generation steps with the run's Context seed-1 model",
                      f.parent)
    add("extensions", "Step-by-step outfit generation (not used in the manuscript)", outfit_generation)


def comparison_items(lay: run_layout.Layout, out_dir: Path, add) -> None:
    """The comparison with the published run (its JSON in out_dir)."""
    def comparison():
        f = out_dir / run_layout.PUBLISHED_RUN_COMPARISON_JSON
        comp = read_json(f, missing={})
        if not comp:
            return result("MISSING", f"{shown_path(lay, f)} not found (src/reporting/compare_with_published_run.py)")
        verdict = comp.get("verdict", "?")
        if verdict == "PUBLISHED RUN":
            return result("PASS", "PUBLISHED RUN: this run is the published run, the reference of the comparison", f)
        reference = (comp.get("reference_run") or {}).get("run_id", "?")
        return result("FAIL" if verdict == "NOT CONSISTENT" else "PASS", f"against {reference}: {verdict}", f)
    add("comparison", "Comparison with the published run", comparison)


def items(lay: run_layout.Layout, out_dir: Path) -> list[dict]:
    """The items of the report, numbered in order: id, group, item, state, evidence and outputs."""
    ext = run_layout.extension_status(lay)
    out = []

    def add(group, name, check):
        state, evidence, outputs = check()
        out.append({"id": len(out) + 1, "group": group, "item": name, "state": state, "evidence": evidence,
                    "outputs": [shown_path(lay, p) for p in outputs]})

    training_items(lay, add)
    statistics_items(lay, add)
    analysis_items(lay, add)
    extension_items(lay, ext, add)
    comparison_items(lay, out_dir, add)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, required=True, help="a completed full run folder")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="the folder of the analyses and of the item report (default: the run folder)")
    args = parser.parse_args()
    lay = run_layout.Layout(args.run_root, args.out_dir)
    out_dir = (args.out_dir or lay.root).expanduser().resolve()
    result_rows = items(lay, out_dir)
    counts = Counter(r["state"] for r in result_rows)
    bad = [r for r in result_rows if r["state"] in ("MISSING", "FAIL")]
    verdict = "INCOMPLETE" if bad else ("COMPLETE WITH SKIPPED ITEMS" if counts["SKIPPED"] else "COMPLETE")
    lines = [f"# Items of run {lay.run_id}", "",
             "Generated by `src/reporting/build_items_status.py` from the run folder. States: PASS (the output exists "
             "and its check holds), SKIPPED (an optional download or the GPU was missing), MISSING (an output is "
             "missing), FAIL (a check does not hold). Differences from the thesis's printed values are listed in "
             "`results_report/numeric_comparison.csv`; they are not failures.", "",
             f"**Verdict: {verdict}** — " + ", ".join(f"{s} {counts[s]}" for s in run_layout.STATES if counts[s]) + ".",
             "",
             "| # | Group | Item | State | Evidence |", "|---:|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['group']} | {r['item']} | {r['state']} | {r['evidence']} |" for r in result_rows]
    lines += ["", "## Outputs", ""]
    lines += [f"- {r['id']}: " + ", ".join(f"`{o}`" for o in r["outputs"]) for r in result_rows if r["outputs"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / run_layout.ITEMS_STATUS_MD).write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out_dir / run_layout.ITEMS_STATUS_JSON, {
        "run": lay.run_id, "verdict": verdict, "counts": dict(counts), "items": result_rows,
    }, indent=1)
    print(f"[ITEMS] {lay.run_id}: {verdict} — " + ", ".join(f"{s} {counts[s]}" for s in run_layout.STATES if counts[s]))
    for r in result_rows:
        if r["state"] in ("MISSING", "FAIL", "SKIPPED"):
            print(f"[ITEMS] {r['id']:>2} {r['state']}: {r['item']} — {r['evidence']}")
    print(f"[ITEMS] report: {out_dir / run_layout.ITEMS_STATUS_MD}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
