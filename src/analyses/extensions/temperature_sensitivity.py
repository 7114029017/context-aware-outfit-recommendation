#!/usr/bin/env python3
"""Sensitivity of the main conclusions to the outfits outside the temperature formula's range (CPU).

The comfort temperature (thesis eq. 2, McIntyre 1978 simplified form) is accurate only for
M = 58.2 x MET < 150 W/m^2 and Icl < 1.5 clo (McIntyre 1978, p. 6). The data keep every outfit, also those
outside that range, some with temperatures far below zero; this check recomputes the CIR results on the test
queries whose outfit lies inside the range, with the same statistics as the manuscript (two-sided paired t-test
over the five seeds, 95% CI, Cohen's dz; Benjamini-Hochberg over the CIR metrics of a comparison), and compares
them with all queries. No model is run and the models are not retrained: the excluded outfits stay in the
training data, so this measures how much the evaluation depends on them.

Comparisons (Recall@1/3/5/10/30/50 of complementary item retrieval):
  main        original vs context-aware, 9,311 queries (needs the per-query files of the extension step
              main_cir_per_query next to --out-dir: <extensions folder>/main_cir_per_query/<unit>/detail_cir_main.csv)
  stage1      fair subset: original vs full context-aware description
  stage2_*    fair subset: context-aware vs without weather / occasion / style (factor contribution)
CP AUC and FITB have no per-question output in the run, so they are not part of this check.

The flag of an outfit uses the rule of the data-preparation step (src/dataprep/temperature.py, flags_for) on the
test temperatures of the data folder (TORS_DATA_DIR).

Outputs in --out-dir: per_unit_recalls.csv, comparisons.csv, summary.md, manifest.json.

Usage:
    python src/analyses/extensions/temperature_sensitivity.py --run-root RUN [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from common import paths
from common import run_layout
from common.cli import stop  # noqa: E402
from common.stats import bh_adjust, paired_stats  # noqa: E402
from dataprep.temperature import flags_for  # noqa: E402
from common.io import sha256, write_json  # noqa: E402
from common.units import ABLATION_VARIANTS, CIR_KS, CIR_METRICS, MAIN_VARIANTS, SEEDS  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

MAIN_DETAIL = run_layout.DETAIL_CIR_MAIN
ABLATION_DETAIL = run_layout.DETAIL_CIR_SUBSET
VARIANT_COMPARISONS = (  # name, kind, baseline variant, compared variant; delta = compared - baseline
    ("main", "main", "original", "context"),
    ("stage1", "ablation", "original", "context"),
    ("stage2_weather", "ablation", "no_weather", "context"),
    ("stage2_occasion", "ablation", "no_occasion", "context"),
    ("stage2_style", "ablation", "no_style", "context"),
)


def test_flags() -> dict[str, dict]:
    path = paths.temperature_dir() / paths.TEST_TEMPERATURE
    if not path.is_file():
        stop(STEP, f"test temperatures not found: {path}")
    rows = json.loads(path.read_text(encoding="utf-8"))
    flags = {}
    for r in rows:
        f = flags_for(r)
        flags.setdefault(str(r["set_id"]), f)
    return flags


def read_detail(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def recalls(rows: list[dict]) -> dict[str, float]:
    n = len(rows)
    return {m: (sum(int(r[f"hit@{k}"]) for r in rows) / n if n else float("nan")) for m, k in zip(CIR_METRICS, CIR_KS)}


def unit_files(kind: str, main_dir: Path, ablation_dir: Path) -> dict[tuple[str, int], Path]:
    files = {}
    variants = MAIN_VARIANTS if kind == "main" else ABLATION_VARIANTS
    base, name = (main_dir, MAIN_DETAIL) if kind == "main" else (ablation_dir, ABLATION_DETAIL)
    for v in variants:
        for s in SEEDS:
            p = base / run_layout.unit_name(v, s) / name
            if p.is_file():
                files[(v, s)] = p
    return files


def check_stored(kind: str, path: Path, all_recalls: dict) -> bool | None:
    """The per-query hits must average to the unit's stored recalls."""
    stored = path.parent / (run_layout.RESULTS_CIR if kind == "main" else run_layout.RESULTS_CIR_SUBSET)
    if not stored.is_file():
        return None
    with stored.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if kind == "main":
        rows = [r for r in rows if r.get("subset_tag") == "all" and r.get("run_tag") == "full_retrain"]
    if len(rows) != 1:
        return None
    return all(math.isclose(float(rows[0][m]), all_recalls[m], rel_tol=0, abs_tol=1e-12) for m in CIR_METRICS)


def paired_rows(name: str, base: str, comp: str, unit_recalls: dict, scope: str) -> list[dict]:
    out = []
    for m in CIR_METRICS:
        a = [unit_recalls[(base, s)][scope][m] for s in SEEDS]
        b = [unit_recalls[(comp, s)][scope][m] for s in SEEDS]
        st = paired_stats(a, b)
        out.append({"comparison": name, "scope": scope, "metric": m, "baseline": base, "compared": comp,
                    "baseline_mean": sum(a) / 5, "compared_mean": sum(b) / 5, **st})
    for row, q in zip(out, bh_adjust([r["p_value"] for r in out], step=STEP)):
        row["bh_p"] = q
        row["significant_bh_0_05"] = q < 0.05
    return out


def unit_results(flags: dict, main_dir: Path, ablation_dir: Path) -> tuple[dict, list[dict], dict, dict]:
    """The recalls of every unit over all queries and over the queries inside the formula's range: the recalls by
    (kind, variant, seed), the rows of per_unit_recalls.csv, whether each unit's per-query hits average to its
    stored recalls, and whether each comparison has all its per-query files."""
    unit_recalls, unit_rows, stored_ok = {}, [], {}
    available = {}
    for name, kind, base, comp in VARIANT_COMPARISONS:
        files = unit_files(kind, main_dir, ablation_dir)
        available[name] = all((v, s) in files for v in (base, comp) for s in SEEDS)
    for kind in ("main", "ablation"):
        for (v, s), path in unit_files(kind, main_dir, ablation_dir).items():
            rows = read_detail(path)
            missing = sorted({r["set_id"] for r in rows if r["set_id"] not in flags})
            if missing:
                stop(STEP, f"{path}: {len(missing)} set IDs without a test temperature, e.g. {missing[:3]}")
            inside = [r for r in rows if not flags[r["set_id"]]["outside_mcintyre"]]
            rec = {"all": recalls(rows), "in_range": recalls(inside)}
            unit_recalls[(kind, v, s)] = rec
            ok = check_stored(kind, path, rec["all"])
            stored_ok[f"{kind}/{run_layout.unit_name(v, s)}"] = ok
            for scope, n in (("all", len(rows)), ("in_range", len(inside))):
                unit_rows.append({"kind": kind, "unit": run_layout.unit_name(v, s), "scope": scope, "queries": n,
                                  **{m: rec[scope][m] for m in CIR_METRICS}})
    return unit_recalls, unit_rows, stored_ok, available


def temperature_comparisons(available: dict, unit_recalls: dict) -> tuple[list[dict], dict]:
    """The tests of every comparison over both scopes, and each comparison's status (computed or skipped)."""
    comparisons, status = [], {}
    for name, kind, base, comp in VARIANT_COMPARISONS:
        if not available[name]:
            status[name] = "SKIPPED (per-query files missing)"
            continue
        ur = {(v, s): unit_recalls[(kind, v, s)] for v in (base, comp) for s in SEEDS}
        for scope in ("all", "in_range"):
            comparisons += paired_rows(name, base, comp, ur, scope)
        status[name] = "computed"
    return comparisons, status


def scope_agreement(status: dict, comparisons: list[dict]) -> dict:
    """For each computed comparison, on how many metrics all queries and the in-range queries agree in the
    direction and in the BH significance of the delta."""
    agreement = {}
    for name in status:
        if status[name] != "computed":
            continue
        rows_all = {r["metric"]: r for r in comparisons if r["comparison"] == name and r["scope"] == "all"}
        rows_in = {r["metric"]: r for r in comparisons if r["comparison"] == name and r["scope"] == "in_range"}
        same_sign = sum((rows_all[m]["delta_mean"] > 0) == (rows_in[m]["delta_mean"] > 0) for m in CIR_METRICS)
        same_sig = sum(rows_all[m]["significant_bh_0_05"] == rows_in[m]["significant_bh_0_05"] for m in CIR_METRICS)
        agreement[name] = {"same_sign": same_sign, "same_significance": same_sig, "metrics": len(CIR_METRICS)}
    return agreement


def write_unit_tables(out: Path, unit_rows: list[dict], comparisons: list[dict]) -> None:
    """per_unit_recalls.csv and comparisons.csv."""
    with (out / run_layout.PER_UNIT_RECALLS).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "unit", "scope", "queries", *CIR_METRICS])
        w.writeheader()
        w.writerows(unit_rows)
    fields = ["comparison", "scope", "metric", "baseline", "compared", "baseline_mean", "compared_mean", "delta_mean",
              "delta_sd", "ci95_low", "ci95_high", "t_statistic", "p_value", "bh_p", "significant_bh_0_05", "cohen_dz",
              "paired_differences_by_seed"]
    with (out / run_layout.COMPARISONS).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(comparisons)


def range_summary_lines(n_test: int, n_out: int, unit_rows: list[dict], status: dict, agreement: dict) -> list[str]:
    """The lines of summary.md: the n_out of n_test test outfits outside the range, the queries of each scope and the
    agreement of each comparison."""
    queries_main = next((r["queries"] for r in unit_rows if r["kind"] == "main" and r["scope"] == "in_range"), None)
    queries_abl = {sc: next((r["queries"] for r in unit_rows if r["kind"] == "ablation" and r["scope"] == sc), None)
                   for sc in ("all", "in_range")}
    lines = ["# Temperature-range sensitivity", "",
             f"Data: {paths.data_dir()}. Test outfits outside the formula's range "
             f"(58.2 x MET >= 150 W/m^2 or Icl >= 1.5 clo): {n_out:,} of {n_test:,} ({n_out / n_test:.1%}).",
             f"Fair-subset CIR queries: {queries_abl['all']} all, {queries_abl['in_range']} inside the range."
             if queries_abl["all"] else "Fair-subset CIR queries: not available.",
             f"Main CIR queries inside the range: {queries_main}." if queries_main
             else "Main CIR queries: per-query files not available.",
             "", "| Comparison | Status | Same direction (all vs in range) | Same BH significance |",
             "|---|---|---|---|"]
    for name in status:
        a = agreement.get(name)
        sign = f"{a['same_sign']}/{a['metrics']}" if a else "-"
        sig = f"{a['same_significance']}/{a['metrics']}" if a else "-"
        lines.append(f"| {name} | {status[name]} | {sign} | {sig} |")
    lines += ["", "Deltas and tests per metric: comparisons.csv (scope all / in_range). Per-unit recalls: "
                  "per_unit_recalls.csv.",
              "The excluded outfits remain in the training data; only the evaluation queries are restricted."]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-root", type=Path, required=True, help="completed full run (its fair-subset units)")
    ap.add_argument("--out-dir", type=Path,
                    help="default <run>/extensions/temperature_sensitivity; the per-query files of the main units "
                         "are read from main_cir_per_query/ next to it")
    args = ap.parse_args()
    paths.require_data_dir("the temperature-range sensitivity")
    run = args.run_root.expanduser().resolve()
    out = args.out_dir or run_layout.analysis_dir(run, run_layout.EXTENSIONS, "temperature_sensitivity")
    main_dir = run_layout.sibling_analysis_dir(out, run_layout.EXTENSIONS, "main_cir_per_query")
    ablation_dir = run_layout.ablation_units_dir(run)
    out.mkdir(parents=True, exist_ok=True)

    flags = test_flags()
    unit_recalls, unit_rows, stored_ok, available = unit_results(flags, main_dir, ablation_dir)
    comparisons, status = temperature_comparisons(available, unit_recalls)
    agreement = scope_agreement(status, comparisons)
    write_unit_tables(out, unit_rows, comparisons)

    n_test = len(flags)
    n_out = sum(f["outside_mcintyre"] for f in flags.values())
    lines = range_summary_lines(n_test, n_out, unit_rows, status, agreement)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "manifest.json", {
        "data_source": str(paths.data_dir()), "training_behavior": paths.training_behavior.current(),
        "rule": "outside_mcintyre = 58.2*MET >= 150 W/m^2 or Icl >= 1.5 clo (dataprep/temperature.py flags_for)",
        "test_outfits": n_test, "test_outfits_outside": n_out,
        "temperature_file": str(paths.temperature_dir() / paths.TEST_TEMPERATURE),
        "temperature_sha256": sha256(paths.temperature_dir() / paths.TEST_TEMPERATURE),
        "main_detail_dir": str(main_dir), "ablation_dir": str(ablation_dir),
        "per_query_hits_average_to_stored_recalls": stored_ok, "status": status, "agreement": agreement,
        "statistics": "two-sided paired t-test over seeds 1-5 (df 4), 95% CI, Cohen's dz; BH over the six CIR metrics "
                      "of each comparison and scope",
    }, indent=1)
    print("\n".join(lines))
    bad = [k for k, v in stored_ok.items() if v is False]
    if bad:
        stop(STEP, f"per-query hits do not average to the stored recalls: {bad}", 1)


if __name__ == "__main__":
    main()
