#!/usr/bin/env python3
"""Statistics of the main experiment of a run: paired tests of context against original over the five seeds, with
Benjamini-Hochberg correction across the eight main metrics, and the factor directions of the fair-subset ablation.

Uses the five seed-paired values of each main metric (CP AUC, FITB accuracy, Recall@1/3/5/10/30/50) from
main/summary/main_reproduction_summary.csv: two-sided paired t tests (df = 4), 95% t intervals of the mean paired
difference, Cohen's dz, and BH-adjusted p values over the eight metrics (alpha .05). No model is loaded.

Reads <run-root>/main/summary/main_reproduction_summary.csv and ablation/summary/condition_means.csv.
Writes to --out-dir: main_paired_bh_8metrics.csv; table_4_11_cp_main.csv and table_4_12_or_main.csv (the main results
in the column layout of the fair-subset tables cp_original_vs_context.csv and cir_original_vs_context.csv; the file
names follow the thesis tables); statistical_evidence.json and statistical_evidence.md (methods, input hashes and the
results, with the 24 factor directions of the ablation).
scripts/level3_full_rebuild.sh runs it at the end of the training stages; reproduction level 1 runs it again.

Usage:
    python src/reporting/compute_statistics.py --run-root runs/<run> --out-dir runs/<run>/statistics
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.cli import stop  # noqa: E402
from common import run_layout  # noqa: E402
from common.io import read_csv, sha256, write_csv, write_json, write_rows  # noqa: E402
from common.stats import bh_adjust, finite_number, p_display, paired_stats  # noqa: E402
from common.units import MAIN_METRICS, MAIN_VARIANTS, SEEDS, SEEDS_TEXT  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

FACTORS = {"weather": "no_weather", "occasion": "no_occasion", "style": "no_style"}
FAIR_METRICS = (
    ("CP", "AUC", "auc"), ("CP", "FITB Acc", "fitb_acc"),
    ("CIR", "Recall@1", "recall_at_1"), ("CIR", "Recall@3", "recall_at_3"),
    ("CIR", "Recall@5", "recall_at_5"), ("CIR", "Recall@10", "recall_at_10"),
    ("CIR", "Recall@30", "recall_at_30"), ("CIR", "Recall@50", "recall_at_50"),
)
MAIN_TABLE_LABELS = {
    "cp_auc": ("CP", "AUC"), "cp_fitb": ("CP", "FITB Acc"),
    "or_r1": ("OR", "Recall@1"), "or_r3": ("OR", "Recall@3"), "or_r5": ("OR", "Recall@5"),
    "or_r10": ("OR", "Recall@10"), "or_r30": ("OR", "Recall@30"), "or_r50": ("OR", "Recall@50"),
}
# Same columns as the fair-subset tables cp_original_vs_context.csv and cir_original_vs_context.csv (thesis Tables
# 4-13/4-14).
THESIS_TABLE_FIELDS = ("Task", "Metric", "Original (mean±std)", "Context-aware (mean±std)",
                       "Δ", "95% CI of Δ", "BH-adjusted p", "Sig. (BH)", "Cohen’s dz", "n", "Raw p")
# Thesis Table -> output file, relative to the run root.
THESIS_TABLE_FILES = {
    "4-11": f"{run_layout.STATISTICS}/{run_layout.TABLE_4_11_CP_MAIN}",
    "4-12": f"{run_layout.STATISTICS}/{run_layout.TABLE_4_12_OR_MAIN}",
    "4-13": (run_layout.ablation_summary(Path()) / run_layout.CP_ORIGINAL_VS_CONTEXT).as_posix(),
    "4-14": (run_layout.ablation_summary(Path()) / run_layout.CIR_ORIGINAL_VS_CONTEXT).as_posix(),
    "4-15": (run_layout.ablation_summary(Path()) / run_layout.CP_FACTOR_REMOVAL).as_posix(),
    "4-16": (run_layout.ablation_summary(Path()) / run_layout.CIR_FACTOR_REMOVAL).as_posix(),
}


def parse_seed_values(row: dict) -> list[float]:
    metric, condition = row["metric"], row["condition"]
    if int(row["n_seeds"]) != len(SEEDS) or row["seeds"] != SEEDS_TEXT:
        stop(STEP, f"Expected seeds 1..5 for {metric}/{condition}")
    values = json.loads(row["seed_values"])
    if not isinstance(values, list) or len(values) != len(SEEDS):
        stop(STEP, f"Expected exactly five seed values for {metric}/{condition}")
    result = [finite_number(x, f"{metric}/{condition}/seed{i}", STEP) for i, x in zip(SEEDS, values)]
    if not math.isclose(statistics.mean(result), finite_number(row["reproduced_mean"], "reported mean", STEP),
                        abs_tol=1e-10):
        stop(STEP, f"Seed values do not match reported mean for {metric}/{condition}")
    return result


def sign(value: float) -> str:
    # a difference of at most 1e-12 is floating-point roundoff, not a direction
    if abs(value) <= 1e-12:
        return "zero"
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return "zero"


def make_main(path: Path) -> list[dict]:
    source = read_csv(path, step=STEP, nonempty=True)
    keyed = {}
    for row in source:
        key = (row["metric"], row["condition"])
        if key in keyed:
            stop(STEP, f"Duplicate main row {key}")
        keyed[key] = row
    expected = {(m, c) for m in MAIN_METRICS for c in (*MAIN_VARIANTS, "context_minus_original")}
    if set(keyed) != expected:
        stop(STEP, f"Main rows missing={sorted(expected - set(keyed))} unexpected={sorted(set(keyed) - expected)}")
    result = []
    for metric in MAIN_METRICS:
        original = parse_seed_values(keyed[metric, "original"])
        context = parse_seed_values(keyed[metric, "context"])
        derived = parse_seed_values(keyed[metric, "context_minus_original"])
        for seed, (o, c, d) in enumerate(zip(original, context, derived), 1):
            if not math.isclose(c - o, d, abs_tol=1e-10):
                stop(STEP, f"Main paired delta mismatch: {metric} seed {seed}")
        stats = paired_stats(original, context)
        result.append({"metric": metric, "task": "CP" if metric.startswith("cp_") else "OR/CIR",
                       "n_seeds": len(SEEDS), "seeds": SEEDS_TEXT,
                       "original_mean": statistics.mean(original),
                       "context_mean": statistics.mean(context), **stats})
    adjusted = bh_adjust([row["p_value"] for row in result], step=STEP)
    for row, q in zip(result, adjusted):
        row["bh_adjusted_p_8_main"] = q
        row["significant_bh_0_05"] = q < 0.05
    return result


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def make_thesis_main_tables(path: Path, main_rows: list[dict]) -> list[dict]:
    """The main results in the column layout and number formats of the fair-subset tables cp_original_vs_context.csv
    and cir_original_vs_context.csv (thesis Tables 4-11 and 4-12)."""
    keyed = {(row["metric"], row["condition"]): row for row in read_csv(path, step=STEP, nonempty=True)}
    result = []
    for row in main_rows:
        metric = row["metric"]
        original_sd = statistics.stdev(parse_seed_values(keyed[metric, "original"]))
        context_sd = statistics.stdev(parse_seed_values(keyed[metric, "context"]))
        task, label = MAIN_TABLE_LABELS[metric]
        dz = row["cohen_dz"]
        result.append({
            "Task": task, "Metric": label,
            "Original (mean±std)": f"{row['original_mean']:.4f} ± {original_sd:.4f}",
            "Context-aware (mean±std)": f"{row['context_mean']:.4f} ± {context_sd:.4f}",
            "Δ": f"{row['delta_mean']:+.4f}",
            "95% CI of Δ": f"[{row['ci95_low']:+.5f}, {row['ci95_high']:+.5f}]",
            "BH-adjusted p": p_display(row["bh_adjusted_p_8_main"]),
            "Sig. (BH)": stars(row["bh_adjusted_p_8_main"]),
            "Cohen’s dz": f"{dz:.3f}" if dz is not None else "n/a",
            "n": row["n_seeds"],
            "Raw p": p_display(row["p_value"]),
        })
    return result


def make_factors(means_path: Path) -> list[dict]:
    """The direction of each factor on each fair-subset metric: full context minus the condition without it."""
    means = {}
    for row in read_csv(means_path, step=STEP, nonempty=True):
        key = (row["variant"], row["metric_key"])
        if key in means:
            stop(STEP, f"Duplicate ablation row: {key}")
        if int(row["n_seeds"]) != len(SEEDS) or row["paired_seeds"] != SEEDS_TEXT:
            stop(STEP, f"Missing 5-seed ablation row: {key}")
        means[key] = finite_number(row["mean"], str(key), STEP)
    expected_keys = {(v, m) for v in ("original", "context", *FACTORS.values())
                     for _task, _label, m in FAIR_METRICS}
    if set(means) != expected_keys:
        stop(STEP, f"Ablation rows missing={sorted(expected_keys - set(means))} "
                   f"unexpected={sorted(set(means) - expected_keys)}")
    result = []
    for factor, excluded in FACTORS.items():
        for task, metric_label, metric_key in FAIR_METRICS:
            full = means["context", metric_key]
            without = means[excluded, metric_key]
            delta = full - without
            result.append({"factor": factor, "task": task, "metric": metric_label,
                           "delta_definition": "full_context_minus_without_factor",
                           "full_fresh_mean": full, "without_factor_fresh_mean": without,
                           "fresh_delta": delta, "fresh_sign": sign(delta)})
    return result


def write_thesis_table(path: Path, data: list[dict]) -> None:
    """A table in the thesis's format: UTF-8 with a byte-order mark, one LF per line."""
    write_csv(path, THESIS_TABLE_FIELDS, data, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, help="default: <run-root>/statistics")
    args = parser.parse_args()
    args.out_dir = args.out_dir or args.run_root / run_layout.STATISTICS
    run = args.run_root.expanduser().resolve()
    out = args.out_dir.expanduser().resolve()
    main_csv = run_layout.main_summary(run) / run_layout.MAIN_REPRODUCTION_SUMMARY
    means_csv = run_layout.ablation_summary(run) / run_layout.CONDITION_MEANS
    if out == run or out in (main_csv.parent, means_csv.parent):
        parser.error("choose an --out-dir of its own, not the run folder or a summary folder")
    main_rows = make_main(main_csv)
    thesis_rows = make_thesis_main_tables(main_csv, main_rows)
    factor_rows = make_factors(means_csv)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / run_layout.MAIN_PAIRED_BH_8METRICS, main_rows, lineterminator="\r\n", make_parent=False)
    write_thesis_table(out / run_layout.TABLE_4_11_CP_MAIN, [r for r in thesis_rows if r["Task"] == "CP"])
    write_thesis_table(out / run_layout.TABLE_4_12_OR_MAIN, [r for r in thesis_rows if r["Task"] == "OR"])
    evidence = {"classification": "post-training statistical analysis; no models trained",
                "main_scope": "full-data main CP/OR Original vs Context seeds 1..5",
                "test": "two-sided paired t-test on context-original per seed, df=4",
                "confidence_interval": "95% two-sided t confidence interval on mean paired difference",
                "bh_family": list(MAIN_METRICS), "alpha": 0.05,
                "ablation_scope": "five-seed fair subset",
                "ablation_delta_definition": "full_context_minus_without_factor",
                "thesis_tables": THESIS_TABLE_FILES,
                "thesis_tables_note": "Paths are relative to the run root. Tables 4-13/4-14 BH-adjust the five "
                                      "reported fair-subset metrics as one family, as in the thesis; "
                                      "src/reporting/summarize_fair_subset.py computes them.",
                "input_sha256": {str(p.relative_to(run)): sha256(p) for p in (main_csv, means_csv)},
                "source_run_git_commit": (run / run_layout.GIT_COMMIT).read_text(encoding="utf-8").strip()
                if (run / run_layout.GIT_COMMIT).is_file() else None,
                "analysis_script_sha256": sha256(Path(__file__).resolve()),
                "full_main_R1_R3": {r["metric"]: {"delta_mean": r["delta_mean"],
                    "p_value": r["p_value"], "bh_adjusted_p_8_main": r["bh_adjusted_p_8_main"],
                    "significant_bh_0_05": r["significant_bh_0_05"]}
                    for r in main_rows if r["metric"] in ("or_r1", "or_r3")},
                "note": "Mean-positive is not synonymous with statistically significant."}
    write_json(out / run_layout.STATISTICAL_EVIDENCE, evidence, indent=2, allow_nan=False)
    markdown = ["# Post-training statistical evidence", "",
                "Main: original vs context, full-data five paired seeds, two-sided paired t-test;",
                "BH adjusted over the eight prespecified main metrics (2 CP + 6 OR).",
                "95% CI covers the paired mean difference.", "",
                "| Main metric | Mean context−original | raw p | BH p (8 tests) | BH significance at .05 |",
                "|---|---:|---:|---:|---|",]
    for row in main_rows:
        markdown.append(f"| {row['metric']} | {row['delta_mean']:+.8f} | {row['p_value']:.6g} | "
                        f"{row['bh_adjusted_p_8_main']:.6g} | {row['significant_bh_0_05']} |")
    markdown += ["", "## Fair-subset ablation factors", "",
                 "Definition: full context − without factor. Negative means removing the factor had a higher mean for "
                 "that metric.",
                 "Signs treat absolute mean differences <= 1e-12 as zero (floating point roundoff only).", "",
                 "| Factor | Metric | Delta | Sign |",
                 "|---|---|---:|---|",]
    for row in factor_rows:
        markdown.append(f"| {row['factor']} | {row['metric']} | {row['fresh_delta']:+.8f} | {row['fresh_sign']} |")
    (out / "statistical_evidence.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(f"[PASS] eight full-data main paired tests; 24 fair-subset factor directions; Tables 4-11/4-12 -> {out}")
    for metric in ("or_r1", "or_r3"):
        row = next(r for r in main_rows if r["metric"] == metric)
        print(f"[MAIN] {metric}: delta={row['delta_mean']:+.8f}, p={row['p_value']:.8g}, "
              f"BH(8)={row['bh_adjusted_p_8_main']:.8g}, significant={row['significant_bh_0_05']}")


if __name__ == "__main__":
    main()
