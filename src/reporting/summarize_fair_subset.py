#!/usr/bin/env python3
"""Five-seed statistics and tables of the fair-subset ablation from its 25 units. The tables follow the layout of the
thesis tables 4-13 to 4-16; docs/results.md maps them to the manuscript.

Checks first that the batch report (src/reporting/check_fair_subset_units.py) says 25 of 25 units passed with one
common set of CIR queries, and that every unit's manifest, result files and query list agree with it; no model is
loaded. Then computes, from the seed-level metrics: means and sample SDs (ddof=1); two-sided paired t tests over the
five seeds; Benjamini-Hochberg correction across the five core metrics (CP AUC, FITB, Recall@10/30/50) for the
original-versus-context comparison; unadjusted 95% paired Student-t intervals; Cohen's dz; and the factor loss ratios.

Reads the 25 unit folders of --run-root (ablation/runs/) and --batch-report. Writes to --out-dir:
  unit_metrics.csv, condition_means.csv        the metrics of every unit and their summary
  condition_comparison.csv                     the five conditions with differences to original and to context
  context_significance_tests.csv               context against each other condition
  cp_original_vs_context.csv, cir_original_vs_context.csv     Tables 4-13 and 4-14
  cp_factor_removal.csv, cir_factor_removal.csv               Tables 4-15 and 4-16
  factor_loss_shares.csv                       each factor's share of the loss
  cp_factor_removal_tests.csv, cir_factor_removal_tests.csv   factor removal: tests and intervals
  fair_subset_summary.json                     the checks, the inputs and the statistical methods
src/training/ablation.sh runs it after the batch report; reproduction level 1 runs it again.

Usage:
    python src/reporting/summarize_fair_subset.py --run-root runs/<run> \\
        --batch-report runs/<run>/ablation/fair_subset_batch_status.json --out-dir runs/<run>/ablation/summary
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy import stats
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.cli import stop  # noqa: E402
from common import run_layout  # noqa: E402
from common.io import read_json, sha256, write_csv, write_json  # noqa: E402
from common.stats import bh_adjust, p_display, format_signed  # noqa: E402
from common.units import ABLATION_VARIANTS, SEEDS, SEEDS_TEXT  # noqa: E402
from common import paths  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

CORE_METRICS = (
    ("CP", "AUC", "auc"),
    ("CP", "FITB Acc", "fitb_acc"),
    ("CIR", "Recall@10", "recall_at_10"),
    ("CIR", "Recall@30", "recall_at_30"),
    ("CIR", "Recall@50", "recall_at_50"),
)
ALL_METRICS = (
    ("CP", "AUC", "auc"),
    ("CP", "FITB Acc", "fitb_acc"),
    ("CIR", "Recall@1", "recall_at_1"),
    ("CIR", "Recall@3", "recall_at_3"),
    ("CIR", "Recall@5", "recall_at_5"),
    ("CIR", "Recall@10", "recall_at_10"),
    ("CIR", "Recall@30", "recall_at_30"),
    ("CIR", "Recall@50", "recall_at_50"),
)
# The rows of T01 (method, type, condition design, purpose of the comparison), in the wording of the thesis table.
METHOD_ROWS = {
    "original": (
        "Original description",
        "Original baseline",
        "使用原始 Polyvore title，未加入天氣、場合與風格條件。",
        "作為未建構環境語意的原始基準。",
    ),
    "context": (
        "Full contextual rewrite",
        "Proposed full method",
        "同時加入天氣、場合與風格條件，形成完整環境語意描述。",
        "檢驗完整環境語意建構後的整體提升。",
    ),
    "no_weather": (
        "Simplified w/o weather",
        "Simplified condition baseline",
        "保留場合與風格，但移除天氣條件。",
        "排除只有 prompt 變長造成提升；檢查天氣語意是否必要。",
    ),
    "no_occasion": (
        "Simplified w/o occasion",
        "Simplified condition baseline",
        "保留天氣與風格，但移除場合條件。",
        "檢查場合語意是否對推薦任務有額外貢獻。",
    ),
    "no_style": (
        "Simplified w/o style",
        "Simplified condition baseline",
        "保留天氣與場合，但移除風格條件。",
        "檢查風格語意是否對推薦任務有額外貢獻。",
    ),
}
FACTOR_TO_VARIANT = {
    "weather": "no_weather",
    "occasion": "no_occasion",
    "style": "no_style",
}


def portable_path(path: Path) -> str:
    """The path relative to the repository; only the name when it is outside."""
    q = path.expanduser().resolve()
    try:
        return str(q.relative_to(paths.REPO_ROOT))
    except ValueError:
        return q.name


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing")
    write_json(tmp, obj, indent=2, allow_nan=False)
    tmp.replace(path)


def one_csv(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        stop(STEP, f"Expected exactly one metric row: {path}; found {len(rows)}")
    return rows[0]


def sample_stats(values) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    if len(a) != 5 or not np.all(np.isfinite(a)):
        stop(STEP, f"Need five finite seed values, got {a}")
    return float(a.mean()), float(a.std(ddof=1))


def paired_test(a, b) -> tuple[float, float, float]:
    """Return mean(a-b), two-sided paired t p, Cohen's dz for a-b."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    d = x - y
    if len(d) != 5 or not np.all(np.isfinite(d)):
        stop(STEP, "Paired test requires five finite paired values")
    mean_d = float(d.mean())
    sd_d = float(d.std(ddof=1))
    if sd_d == 0:
        dz = math.inf if mean_d > 0 else (-math.inf if mean_d < 0 else 0.0)
    else:
        dz = mean_d / sd_d
    p = float(stats.ttest_rel(x, y).pvalue)
    return mean_d, p, float(dz)


def signif(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def paired_ci95(target, baseline) -> tuple[float, float]:
    """Unadjusted 95% Student-t CI for target-baseline paired seed differences."""
    x = np.asarray(target, dtype=float)
    y = np.asarray(baseline, dtype=float)
    d = x - y
    if len(d) != 5 or not np.all(np.isfinite(d)):
        stop(STEP, "CI requires five finite paired values")
    mean_d = float(d.mean())
    sem = float(stats.sem(d))
    half = float(stats.t.ppf(0.975, df=len(d)-1) * sem)
    return mean_d - half, mean_d + half


def pm(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def query_membership_sha(detail_path: Path) -> tuple[int, str]:
    """The number of distinct CIR queries of a detail file and the SHA-256 of their sorted list."""
    seen = set()
    with detail_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (str(row["set_id"]), str(row["target_item_id"]), str(row["target_item_fg"]))
            if key in seen:
                stop(STEP, f"Duplicate CIR evaluation question in {detail_path}: {key}")
            seen.add(key)
    canonical = "\n".join("\t".join(v) for v in sorted(seen))
    return len(seen), hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def metric_values(data, variant: str, key: str) -> list[float]:
    return [float(data[(variant, seed)][key]) for seed in SEEDS]


def checked_batch(batch_path: Path) -> tuple[dict, str]:
    """The 25-unit batch report and the SHA-256 of its common CIR query membership; stops unless it is a verified 25/25
    result with that membership."""
    if not batch_path.is_file():
        stop(STEP, f"Missing 25-unit batch report: {batch_path}")
    batch = read_json(batch_path)
    comp = batch.get("comparability") or {}
    if not (
        batch.get("status") == "PASSED_CANDIDATE_SOURCE"
        and batch.get("completed_units") == 25
        and batch.get("total_units") == 25
        and comp.get("verified_complete") == 25
        and comp.get("all_completed_shared_membership") is True
        and comp.get("evaluation_query_membership_sha256")
    ):
        stop(STEP, "Batch report is not a verified 25/25 common-membership result")
    expected_query_sha = comp["evaluation_query_membership_sha256"]
    return batch, expected_query_sha


def checked_unit(input_dir: Path, variant: str, seed: int, expected_scope: int | None, provenance: dict | None,
                 expected_query_sha: str) -> tuple[dict, int | None, dict]:
    """The eight metrics of unit <variant>_seed<seed>, after checking its manifest (identity, status, number of CIR
    queries, provenance shared with the other units), the SHA-256 of its result files, its CIR queries and its result
    rows; also returns the number of CIR queries and the provenance every unit must share (from the first unit)."""
    d = input_dir / run_layout.unit_name(variant, seed)
    mf_path = d / run_layout.FAIR_SUBSET_RUN_MANIFEST
    cp_path = d / run_layout.RESULTS_CP_SUBSET
    cir_path = d / run_layout.RESULTS_CIR_SUBSET
    detail_path = d / run_layout.DETAIL_CIR_SUBSET
    for p in (mf_path, cp_path, cir_path, detail_path):
        if not p.is_file():
            stop(STEP, f"Missing unit output: {p}")
    mf = read_json(mf_path)
    ident = mf.get("identity") or {}
    ev = mf.get("evaluation") or {}
    if expected_scope is None and isinstance(ev.get("cir_evaluable"), int):
        expected_scope = ev["cir_evaluable"]
    if (
        mf.get("status") != "passed_candidate_source"
        or ident.get("variant") != variant
        or ident.get("seed") != seed
        or ev.get("cir_evaluable") != expected_scope
    ):
        stop(STEP, f"Manifest identity/status/scope mismatch: {mf_path}")
    current_prov = {
        "candidate_id_sha256": ident.get("candidate_id_sha256"),
        "candidate_reconstruction_manifest_sha256": ident.get("candidate_reconstruction_manifest_sha256"),
        # the published runs record the scope report under the key cir_3432_scope_report_sha256
        "cir_scope_report_sha256": (ident.get("cir_scope_report_sha256")
                                    or ident.get("cir_3432_scope_report_sha256")),
        "source_py_sha256": ident.get("source_py_sha256"),
        "candidate_source_label": ident.get("candidate_source_label"),
        "decoder_label": ident.get("decoder_label"),
        "training_semantics": ident.get("training_semantics"),
    }
    if provenance is None:
        provenance = current_prov
    elif current_prov != provenance:
        stop(STEP, f"Cross-run provenance differs: {variant}/seed{seed}")

    for p in (cp_path, cir_path, detail_path):
        expected = ev.get("sha256", {}).get(p.name)
        if not expected or sha256(p) != expected:
            stop(STEP, f"Evaluation file hash differs from manifest: {p}")
    n_questions, qsha = query_membership_sha(detail_path)
    if n_questions != expected_scope or qsha != expected_query_sha:
        stop(STEP, f"CIR question membership differs: {variant}/seed{seed}")

    cp = one_csv(cp_path)
    cir = one_csv(cir_path)
    if int(cp["seed"]) != seed or int(cir["seed"]) != seed:
        stop(STEP, f"Seed mismatch in result CSV: {variant}/seed{seed}")
    if cp.get("subset_tag") != "subset" or cir.get("subset_tag") != "subset":
        stop(STEP, f"Result not labeled subset: {variant}/seed{seed}")
    row = {
        "auc": float(cp["auc"]),
        "fitb_acc": float(cp["fitb_acc"]),
        "recall_at_1": float(cir["recall_at_1"]),
        "recall_at_3": float(cir["recall_at_3"]),
        "recall_at_5": float(cir["recall_at_5"]),
        "recall_at_10": float(cir["recall_at_10"]),
        "recall_at_30": float(cir["recall_at_30"]),
        "recall_at_50": float(cir["recall_at_50"]),
    }
    for task, _label, key in ALL_METRICS:
        recorded = float(ev["cp" if task == "CP" else "cir"][key])
        if abs(row[key] - recorded) > 1e-12:
            stop(STEP, f"CSV vs manifest metric mismatch: {variant}/seed{seed}/{key}")
    return row, expected_scope, provenance


def verified_units(input_dir: Path, expected_query_sha: str) -> tuple[dict, dict, list[dict], int | None]:
    """The metrics of the 25 units by (variant, seed), their shared provenance, the rows of the unit table and the
    common number of CIR queries."""
    expected_scope = None  # the first unit's number of CIR queries; every unit must have the same

    data = {}
    provenance = None
    combined_rows = []
    for seed in SEEDS:
        for variant in ABLATION_VARIANTS:
            row, expected_scope, provenance = checked_unit(input_dir, variant, seed, expected_scope, provenance,
                                                           expected_query_sha)
            data[(variant, seed)] = row
            combined_rows.append({"variant": variant, "seed": seed, **row})

    if len(data) != 25:
        stop(STEP, f"Expected 25 units, got {len(data)}")
    return data, provenance, combined_rows, expected_scope


def condition_summary(out_dir: Path, data: dict) -> dict:
    """Mean and SD over the seeds of every metric and condition (CONDITION_MEANS); returns them by condition and
    metric."""
    metric_summary = {}
    all_summary_rows = []
    for variant in ABLATION_VARIANTS:
        metric_summary[variant] = {}
        for task, label, key in ALL_METRICS:
            mean, std = sample_stats(metric_values(data, variant, key))
            metric_summary[variant][key] = {"task": task, "metric": label, "mean": mean, "std": std}
            all_summary_rows.append({
                "variant": variant, "task": task, "metric": label, "metric_key": key,
                "mean": mean, "std": std, "n_seeds": len(SEEDS), "paired_seeds": SEEDS_TEXT,
            })
    write_csv(
        out_dir / run_layout.CONDITION_MEANS,
        ["variant", "task", "metric", "metric_key", "mean", "std", "n_seeds", "paired_seeds"],
        all_summary_rows, encoding="utf-8-sig"
    )
    return metric_summary


def overall_table(out_dir: Path, metric_summary: dict) -> None:
    """The five conditions with their differences from the Original and the Full condition."""
    # T01
    overall_fields = [
        "Method", "Type", "Condition design", "Controlled comparison purpose",
        "AUC", "FITB Acc", "Recall@10", "Recall@30", "Recall@50",
        "Δ AUC vs Original", "Δ FITB Acc vs Original", "Δ Recall@10 vs Original",
        "Δ Recall@30 vs Original", "Δ Recall@50 vs Original",
        "Δ AUC vs Full", "Δ FITB Acc vs Full", "Δ Recall@10 vs Full",
        "Δ Recall@30 vs Full", "Δ Recall@50 vs Full",
    ]
    overall_rows = []
    key_order = ["auc", "fitb_acc", "recall_at_10", "recall_at_30", "recall_at_50"]
    display_order = ["AUC", "FITB Acc", "Recall@10", "Recall@30", "Recall@50"]
    for variant in ABLATION_VARIANTS:
        method, type_, design, purpose = METHOD_ROWS[variant]
        r = {
            "Method": method, "Type": type_, "Condition design": design,
            "Controlled comparison purpose": purpose,
        }
        for disp, key in zip(display_order, key_order):
            s = metric_summary[variant][key]
            r[disp] = pm(s["mean"], s["std"])
            r[f"Δ {disp} vs Original"] = format_signed(s["mean"] - metric_summary["original"][key]["mean"])
            r[f"Δ {disp} vs Full"] = format_signed(s["mean"] - metric_summary["context"][key]["mean"])
        overall_rows.append(r)
    write_csv(out_dir / run_layout.CONDITION_COMPARISON, overall_fields, overall_rows, encoding="utf-8-sig")


def context_tests_table(out_dir: Path, data: dict) -> None:
    """The paired tests of the full rewrite against the Original and each factor-removed condition
    (CONTEXT_SIGNIFICANCE_TESTS)."""
    # T02: full vs original + each factor-removed version.
    test_rows = []
    comparison_targets = [
        ("original", "Original description"),
        ("no_weather", "Simplified w/o weather"),
        ("no_occasion", "Simplified w/o occasion"),
        ("no_style", "Simplified w/o style"),
    ]
    for baseline_variant, baseline_name in comparison_targets:
        for task, label, key in CORE_METRICS:
            full = metric_values(data, "context", key)
            base = metric_values(data, baseline_variant, key)
            mean_diff, p, _dz = paired_test(full, base)
            test_rows.append({
                "Comparison": f"Full contextual rewrite vs {baseline_name}",
                "Task": task, "Metric": label, "Mean difference": format_signed(mean_diff),
                "p-value": p_display(p), "Paired seeds": SEEDS_TEXT,
            })
    write_csv(
        out_dir / run_layout.CONTEXT_SIGNIFICANCE_TESTS,
        ["Comparison", "Task", "Metric", "Mean difference", "p-value", "Paired seeds"],
        test_rows, encoding="utf-8-sig"
    )


def original_vs_context_tables(out_dir: Path, data: dict) -> None:
    """Original against Context-aware on the five core metrics (CP_ORIGINAL_VS_CONTEXT, CIR_ORIGINAL_VS_CONTEXT)."""
    # Thesis Tables 4-13 and 4-14: two-sided paired t tests over five seeds, BH correction across the five core
    # metrics, unadjusted 95% paired intervals.
    stage1_specs = [
        ("CP", "AUC", "auc"),
        ("CP", "FITB Acc", "fitb_acc"),
        ("CIR", "Recall@10", "recall_at_10"),
        ("CIR", "Recall@30", "recall_at_30"),
        ("CIR", "Recall@50", "recall_at_50"),
    ]
    stage1_rows = []
    stage1_raw_p = []
    for task, label, key in stage1_specs:
        original_values = metric_values(data, "original", key)
        context_values = metric_values(data, "context", key)
        original_mean, original_std = sample_stats(original_values)
        context_mean, context_std = sample_stats(context_values)
        delta, p_raw, dz = paired_test(context_values, original_values)
        ci_low, ci_high = paired_ci95(context_values, original_values)
        stage1_rows.append({
            "Task": task,
            "Metric": label,
            "Original (mean±std)": pm(original_mean, original_std),
            "Context-aware (mean±std)": pm(context_mean, context_std),
            "Δ": format_signed(delta),
            "95% CI of Δ": f"[{ci_low:+.5f}, {ci_high:+.5f}]",
            "BH-adjusted p": None,
            "Sig. (BH)": None,
            "Cohen’s dz": f"{dz:.3f}",
            "n": 5,
            "Raw p": p_display(p_raw),
        })
        stage1_raw_p.append(p_raw)
    for row, p_bh in zip(stage1_rows, bh_adjust(stage1_raw_p)):
        row["BH-adjusted p"] = p_display(float(p_bh))
        row["Sig. (BH)"] = signif(float(p_bh))

    stage1_fields = [
        "Task", "Metric", "Original (mean±std)", "Context-aware (mean±std)",
        "Δ", "95% CI of Δ", "BH-adjusted p", "Sig. (BH)", "Cohen’s dz", "n", "Raw p",
    ]
    write_csv(
        out_dir / run_layout.CP_ORIGINAL_VS_CONTEXT,
        stage1_fields,
        [r for r in stage1_rows if r["Task"] == "CP"], encoding="utf-8-sig"
    )
    write_csv(
        out_dir / run_layout.CIR_ORIGINAL_VS_CONTEXT,
        stage1_fields,
        [r for r in stage1_rows if r["Task"] == "CIR"], encoding="utf-8-sig"
    )


def factor_removal_table(out_dir: Path, metric_summary: dict, metrics, filename: str) -> None:
    """The Proposed condition and each factor-removed condition with the differences, for the metrics (label, key)."""
    rows = []
    for label, key in metrics:
        full = metric_summary["context"][key]
        nw = metric_summary["no_weather"][key]
        no = metric_summary["no_occasion"][key]
        ns = metric_summary["no_style"][key]
        rows.append({
            "Metric": label,
            "Proposed (mean±std)": pm(full["mean"], full["std"]),
            "No-weather (mean±std)": pm(nw["mean"], nw["std"]),
            "Δ_weather": format_signed(nw["mean"] - full["mean"]),
            "No-occasion (mean±std)": pm(no["mean"], no["std"]),
            "Δ_occasion": format_signed(no["mean"] - full["mean"]),
            "No-style (mean±std)": pm(ns["mean"], ns["std"]),
            "Δ_style": format_signed(ns["mean"] - full["mean"]),
        })
    write_csv(
        out_dir / filename,
        ["Metric", "Proposed (mean±std)", "No-weather (mean±std)", "Δ_weather",
         "No-occasion (mean±std)", "Δ_occasion", "No-style (mean±std)", "Δ_style"],
        rows, encoding="utf-8-sig"
    )


def factor_loss_table(out_dir: Path, metric_summary: dict) -> None:
    """The loss of each factor's removal and its share of the three losses (FACTOR_LOSS_SHARES)."""
    # T07
    loss_rows = []
    for task, label, key in CORE_METRICS:
        full_mean = metric_summary["context"][key]["mean"]
        losses = {
            factor: full_mean - metric_summary[variant][key]["mean"]
            for factor, variant in FACTOR_TO_VARIANT.items()
        }
        denom = sum(losses.values())
        ratio_defined = all(v >= 0 for v in losses.values()) and denom > 0
        loss_rows.append({
            "Task": task, "Metric": label,
            "weather_loss": losses["weather"],
            "weather_ratio": losses["weather"] / denom if ratio_defined else "",
            "occasion_loss": losses["occasion"],
            "occasion_ratio": losses["occasion"] / denom if ratio_defined else "",
            "style_loss": losses["style"],
            "style_ratio": losses["style"] / denom if ratio_defined else "",
        })
    write_csv(
        out_dir / run_layout.FACTOR_LOSS_SHARES,
        ["Task", "Metric", "weather_loss", "weather_ratio", "occasion_loss", "occasion_ratio",
         "style_loss", "style_ratio"],
        loss_rows, encoding="utf-8-sig"
    )


def seed_detail_rows(data: dict, task: str, metrics) -> list[dict]:
    """Each factor-removed condition against the Proposed one over the paired seeds, for the metrics (label, key)."""
    rows = []
    for label, key in metrics:
        full_values = metric_values(data, "context", key)
        full_mean, full_std = sample_stats(full_values)
        for factor, variant in FACTOR_TO_VARIANT.items():
            no_values = metric_values(data, variant, key)
            no_mean, no_std = sample_stats(no_values)
            delta, p, dz = paired_test(no_values, full_values)  # sign of the thesis tables: NoFactor - Proposed
            ci_low, ci_high = paired_ci95(no_values, full_values)
            rows.append({
                "Task": task, "Metric": label, "Factor": factor,
                "Proposed_mean": full_mean, "Proposed_std": full_std,
                "NoFactor_mean": no_mean, "NoFactor_std": no_std,
                "Delta_mean_NoFactor_minus_Proposed": delta,
                "ci95_low": ci_low, "ci95_high": ci_high,
                "p_raw": p, "signif": signif(p), "cohens_dz": dz,
                "paired_seeds": SEEDS_TEXT,
            })
    return rows


def seed_detail_tables(out_dir: Path, data: dict) -> None:
    """The seed-paired details of the CP and the CIR metrics."""
    cp_detail = seed_detail_rows(data, "CP", [("AUC", "auc"), ("FITB Acc", "fitb_acc")])
    cir_detail = seed_detail_rows(
        data, "CIR",
        [("Recall@10", "recall_at_10"), ("Recall@30", "recall_at_30"), ("Recall@50", "recall_at_50")],
    )
    detail_fields = [
        "Task", "Metric", "Factor", "Proposed_mean", "Proposed_std",
        "NoFactor_mean", "NoFactor_std", "Delta_mean_NoFactor_minus_Proposed",
        "ci95_low", "ci95_high", "p_raw", "signif", "cohens_dz", "paired_seeds",
    ]
    write_csv(out_dir / run_layout.CP_FACTOR_REMOVAL_TESTS, detail_fields, cp_detail, encoding="utf-8-sig")
    write_csv(out_dir / run_layout.CIR_FACTOR_REMOVAL_TESTS, detail_fields, cir_detail, encoding="utf-8-sig")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", required=True, help="the run folder (its 25 units are in ablation/runs/)")
    ap.add_argument("--batch-report", help=f"default: <run-root>/ablation/{run_layout.FAIR_SUBSET_BATCH_STATUS}")
    ap.add_argument("--out-dir", help="default: <run-root>/ablation/summary")
    args = ap.parse_args()
    ablation = run_layout.ablation_dir(args.run_root)
    args.batch_report = args.batch_report or ablation / run_layout.FAIR_SUBSET_BATCH_STATUS
    args.out_dir = args.out_dir or run_layout.ablation_summary(args.run_root)

    input_dir = run_layout.ablation_units_dir(Path(args.run_root))
    input_dir = (paths.REPO_ROOT / input_dir).resolve() if not input_dir.is_absolute() else input_dir
    batch_path = (paths.REPO_ROOT / args.batch_report).resolve() if not Path(args.batch_report).is_absolute() \
        else Path(args.batch_report)
    out_dir = (paths.REPO_ROOT / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)

    batch, expected_query_sha = checked_batch(batch_path)
    data, provenance, combined_rows, expected_scope = verified_units(input_dir, expected_query_sha)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        out_dir / run_layout.UNIT_METRICS,
        ["variant", "seed"] + [m[2] for m in ALL_METRICS],
        combined_rows, encoding="utf-8-sig"
    )

    metric_summary = condition_summary(out_dir, data)
    overall_table(out_dir, metric_summary)
    context_tests_table(out_dir, data)
    original_vs_context_tables(out_dir, data)
    factor_removal_table(out_dir, metric_summary, [("AUC", "auc"), ("FITB Acc", "fitb_acc")],
                         run_layout.CP_FACTOR_REMOVAL)
    factor_removal_table(
        out_dir, metric_summary,
        [("Recall@10", "recall_at_10"), ("Recall@30", "recall_at_30"), ("Recall@50", "recall_at_50")],
        run_layout.CIR_FACTOR_REMOVAL,
    )
    factor_loss_table(out_dir, metric_summary)
    seed_detail_tables(out_dir, data)

    summary = {
        "classification": "five-seed ablation on the fair subset, recomputed from the 25 verified units",
        "source_input_dir": portable_path(input_dir),
        "batch_report": portable_path(batch_path),
        "batch_report_sha256": sha256(batch_path),
        "batch_status": batch["status"],
        "units_verified": 25,
        "seeds": list(SEEDS),
        "variants": list(ABLATION_VARIANTS),
        "cir_evaluable_per_unit": expected_scope,
        "evaluation_query_membership_sha256": expected_query_sha,
        "provenance": provenance,
        "metrics": metric_summary,
        "outputs": [
            run_layout.UNIT_METRICS,
            run_layout.CONDITION_MEANS,
            run_layout.CONDITION_COMPARISON,
            run_layout.CONTEXT_SIGNIFICANCE_TESTS,
            run_layout.CP_ORIGINAL_VS_CONTEXT,
            run_layout.CIR_ORIGINAL_VS_CONTEXT,
            run_layout.CP_FACTOR_REMOVAL,
            run_layout.CIR_FACTOR_REMOVAL,
            run_layout.FACTOR_LOSS_SHARES,
            run_layout.CP_FACTOR_REMOVAL_TESTS,
            run_layout.CIR_FACTOR_REMOVAL_TESTS,
        ],
        "statistical_method": {
            "mean_std": "five seeds; sample standard deviation ddof=1",
            "paired_test": "two-sided scipy.stats.ttest_rel on seed-paired values",
            "T03_T04_multiple_testing": "Benjamini-Hochberg correction across the five CP+OR core metrics, as in the "
                                        "thesis tables",
            "T03_T04_ci": "unadjusted two-sided 95% Student-t CI on paired seed differences",
            "effect_size": "Cohen's dz = mean(paired differences) / sample SD(paired differences)",
            "T10_T11_difference_sign": "NoFactor - Proposed, as in the thesis tables",
            "T10_T11_ci": "unadjusted two-sided 95% Student-t CI on paired NoFactor - Proposed differences; p_raw and "
                          "signif are not multiplicity-adjusted, as in the thesis tables",
            "T02_difference_sign": "Full - comparison baseline",
            "significance_stars": "*** p<.001; ** p<.01; * p<.05; otherwise n.s.",
        },
        "limits": [
            "The fair subset is rebuilt by rule from the W/O/S factor split (src/training/rebuild_fair_subset.py).",
            "CP decoder: torch.nn.TransformerDecoderLayer (src/common/standard_decoder.py).",
        ],
    }
    atomic_json(out_dir / run_layout.FAIR_SUBSET_SUMMARY, summary)

    print("[PASSED] five-seed fair-subset ablation statistics recomputed")
    print("  25/25 units; common CIR queries:", expected_scope, expected_query_sha)
    print("  output:", out_dir)

if __name__ == "__main__":
    main()
