#!/usr/bin/env python3
"""Five-seed means of the main experiment (CP AUC and FITB accuracy, CIR Recall@1/3/5/10/30/50) and their comparison
with the means the thesis reports (its Tables 4-11 and 4-12).

For every metric and condition (original, context) the table gives the five-seed mean and SD, the thesis mean, the
absolute difference and a label: exact (equal at four decimals), numerically_close (within 0.005 for a retrained run,
0.0005 for a re-evaluation of checkpoints) or outside_numeric_tolerance; and for the difference context minus original,
whether it is positive. The labels describe the difference only; the acceptance does not use 0.005 as a threshold.

Reads --cp and --cir (main/collected/results_cp.csv and results_cir.csv, src/reporting/collect_main_results.py).
Writes to --out-dir: main_reproduction_summary.csv and main_reproduction_acceptance.json (the overall label).
src/training/main.sh runs it after the collection; reproduction level 1 runs it again.

Usage:
    python src/reporting/summarize_main_results.py --cp runs/<run>/main/collected/results_cp.csv \\
        --cir runs/<run>/main/collected/results_cir.csv --out-dir runs/<run>/main/summary --mode retrain
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.cli import stop  # noqa: E402
from common.io import read_csv, write_csv, write_json  # noqa: E402
from common import run_layout  # noqa: E402
from common.units import CP_METRICS, MAIN_METRICS, MAIN_VARIANTS, SEEDS, SEEDS_TEXT, ALL_METRICS, VARIANTS  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

THESIS_MEANS = {  # five-seed means published in the thesis, Tables 4-11 (CP) and 4-12 (OR = CIR)
    "cp_auc_original": 0.9292,
    "cp_auc_context": 0.9454,
    "cp_fitb_original": 0.6374,
    "cp_fitb_context": 0.6478,
    "or_r1_original": 0.0139,
    "or_r1_context": 0.0151,
    "or_r3_original": 0.0333,
    "or_r3_context": 0.0369,
    "or_r5_original": 0.0476,
    "or_r5_context": 0.0557,
    "or_r10_original": 0.0780,
    "or_r10_context": 0.0921,
    "or_r30_original": 0.1677,
    "or_r30_context": 0.1874,
    "or_r50_original": 0.2303,
    "or_r50_context": 0.2518,
}
VARIANT_TO_CONDITION = {VARIANTS[c][0]: c for c in MAIN_VARIANTS}  # variant name of the model scripts -> condition
# (metric, results column, which table)
SPECS = [(m, column, "cp" if column in CP_METRICS else "cir") for m, column in zip(MAIN_METRICS, ALL_METRICS)]


def unique_exact(rows):
    """The rows without exact duplicates, in order."""
    seen = set()
    out = []
    for row in rows:
        key = tuple(sorted(row.items()))
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def sd_or_nan(values):
    """Sample standard deviation of the seed values; NaN for fewer than two."""
    return statistics.stdev(values) if len(values) >= 2 else float("nan")


def status(value, target, mode):
    if round(value, 4) == round(target, 4):
        return "exact"
    tol = 0.0005 if mode == "checkpoint" else 0.005
    return "numerically_close" if abs(value - target) <= tol else "outside_numeric_tolerance"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", help="the run folder: --cp and --cir default to its main/collected/, --out-dir "
                    "to its main/summary/")
    ap.add_argument("--cp", help="results_cp.csv of the ten main units")
    ap.add_argument("--cir", help="results_cir.csv of the ten main units")
    ap.add_argument("--out-dir")
    ap.add_argument("--mode", choices=["checkpoint", "retrain"], default="checkpoint",
                    help="retrain: retrained units (tolerance 0.005); checkpoint: re-evaluated checkpoints (0.0005)")
    args = ap.parse_args()
    if args.run_root:
        collected = run_layout.main_collected(args.run_root)
        args.cp = args.cp or collected / run_layout.RESULTS_CP
        args.cir = args.cir or collected / run_layout.RESULTS_CIR
        args.out_dir = args.out_dir or run_layout.main_summary(args.run_root)
    if not (args.cp and args.cir and args.out_dir):
        ap.error("give --run-root, or --cp, --cir and --out-dir")

    tables = {}
    for name, path in (("cp", args.cp), ("cir", args.cir)):
        rows = [r for r in unique_exact(read_csv(Path(path)))
                if r.get("variant") in VARIANT_TO_CONDITION and r.get("subset_tag") == "all"
                and int(r["seed"]) in SEEDS]
        tables[name] = (rows, {(VARIANT_TO_CONDITION[r["variant"]], int(r["seed"])): r for r in rows})
    expected_keys = {(c, s) for c in MAIN_VARIANTS for s in SEEDS}
    missing = {name: sorted(expected_keys - set(by_key)) for name, (_, by_key) in tables.items()}
    if any(missing.values()):
        stop(STEP, f"missing condition and seed rows\n  CP: {missing['cp']}\n  CIR: {missing['cir']}")

    summary_rows = []
    all_positive = True
    all_close = True
    for metric, column, table in SPECS:
        by_key = tables[table][1]
        seed_values = {c: [float(by_key[(c, seed)][column]) for seed in SEEDS] for c in MAIN_VARIANTS}
        means = {c: statistics.fmean(v) for c, v in seed_values.items()}
        delta = means["context"] - means["original"]
        all_positive = all_positive and delta > 0
        for condition in MAIN_VARIANTS:
            target = THESIS_MEANS[f"{metric}_{condition}"]
            st = status(means[condition], target, args.mode)
            all_close = all_close and st in ("exact", "numerically_close")
            summary_rows.append({
                "metric": metric,
                "condition": condition,
                "n_seeds": len(SEEDS),
                "seeds": SEEDS_TEXT,
                "reproduced_mean": means[condition],
                "reproduced_sd": sd_or_nan(seed_values[condition]),
                "paper_mean": target,
                "absolute_difference": abs(means[condition] - target),
                "status": st,
                "seed_values": json.dumps(seed_values[condition]),
            })
        thesis_delta = THESIS_MEANS[f"{metric}_context"] - THESIS_MEANS[f"{metric}_original"]
        summary_rows.append({
            "metric": metric,
            "condition": "context_minus_original",
            "n_seeds": len(SEEDS),
            "seeds": SEEDS_TEXT,
            "reproduced_mean": delta,
            "reproduced_sd": "",
            "paper_mean": thesis_delta,
            "absolute_difference": abs(delta - thesis_delta),
            "status": "positive_direction" if delta > 0 else "direction_not_reproduced",
            "seed_values": json.dumps([seed_values["context"][i] - seed_values["original"][i] for i in range(5)]),
        })

    if all_close:
        overall = "numerically_close_or_exact"
    elif args.mode == "retrain" and all_positive:
        overall = "conclusion_level_reproduced"
    else:
        overall = "partial_or_failed_review_required"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / run_layout.MAIN_REPRODUCTION_SUMMARY
    write_csv(out_csv, list(summary_rows[0].keys()), summary_rows, lineterminator="\r\n")
    result = {
        "mode": args.mode,
        "overall": overall,
        "all_primary_context_deltas_positive": all_positive,
        "all_condition_means_within_numeric_threshold": all_close,
        "cp_input_rows_after_exact_dedup": len(tables["cp"][0]),
        "cir_input_rows_after_exact_dedup": len(tables["cir"][0]),
    }
    write_json(out_dir / run_layout.MAIN_REPRODUCTION_ACCEPTANCE, result, indent=2, end="")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("[OK] wrote", out_csv)


if __name__ == "__main__":
    main()
