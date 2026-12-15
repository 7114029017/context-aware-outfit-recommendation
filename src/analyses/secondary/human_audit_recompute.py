"""The human audit of the secondary analyses, recomputed from its records: the seed-42 selection of the 30 cases from
the sampling frame (A35) against the audit's own selection (A36), the judges' scores against the human answers
(thesis T30) and the coverage of the selected cases (thesis Table 4-9, A42). They read the human audit and the judge
outputs of the data folder (common/judge_paths.py) and report skipped when they are missing.

Writes under <out>/human_audit_recompute/: model_human_score_metrics.csv and audit_coverage.csv. matrix.py runs it.
"""
from __future__ import annotations

import math
import statistics

from scipy import stats

from analyses.secondary.shared import matrix_row
from common import judge_paths
from common import run_layout
from common import paths
from common.io import read_csv, read_json, relative_path, write_rows
from common.audit_scores import human_case_scores, human_item_means, load_scores, select_by_stratum

def compare_tables(a, b, atol=1e-9):
    if len(a) != len(b):
        return {"same": False, "rows_a": len(a), "rows_b": len(b)}
    bad = 0
    maxdiff = 0.0
    for ra, rb in zip(a, b):
        for key in set(ra) | set(rb):
            va, vb = ra.get(key, ""), rb.get(key, "")
            if str(va) == str(vb):
                continue
            try:
                d = abs(float(va) - float(vb))
                maxdiff = max(maxdiff, d)
                if d > atol:
                    bad += 1
            except Exception:
                bad += 1
    return {"same": bad == 0, "mismatched_cells": bad, "max_numeric_abs_diff": maxdiff}


def reselect_cases(frame: list[dict]) -> list[dict]:
    """The seed-42 selection of the 30 cases from the sampling frame (A35; common.audit_scores.select_by_stratum),
    sorted by stratum and outfit and numbered as the audit numbers them."""
    rows = []
    for r in frame:
        z = dict(r)
        for key in ["combined_rank", "rank_gap", "score_gap"]:
            z[key] = float(z[key])
        rows.append(z)
    selected = []
    for stratum, part in select_by_stratum(rows, 10)[1].items():
        for r in part:
            z = dict(r)
            z["audit_stratum"] = stratum
            selected.append(z)
    selected = sorted(selected, key=lambda r: (r["audit_stratum"], r["set_id"]))
    for i, r in enumerate(selected, 1):
        r["sample_order"] = str(i)
    return selected


def model_human_metrics(selected_ids: list[str], manual: list[dict], scores: dict, checklists: dict) -> list[dict]:
    """Thesis T30 recomputed: the judges' scores against the weighted human scores of the selected cases, per
    checklist."""
    human = human_case_scores(human_item_means(manual, selected_ids), selected_ids, checklists)
    metrics = []
    for checklist in ["qwen", "gemma"]:
        hs, ms = [], []
        for sid in selected_ids:
            h = human[(sid, checklist)]
            if h is not None:
                hs.append(h)
                ms.append(scores[checklist][sid]["score"])
        diff = [m-h for h, m in zip(hs, ms)]
        metrics.append({
            "scope": "30_case_human_audit", "checklist": checklist, "n": len(hs),
            "bias_model_minus_human": f"{statistics.mean(diff):.4f}",
            "mae": f"{statistics.mean(abs(x) for x in diff):.4f}",
            "rmse": f"{math.sqrt(statistics.mean(x*x for x in diff)):.4f}",
            "pearson": f"{float(stats.pearsonr(hs, ms).statistic):.4f}",
            "spearman": f"{float(stats.spearmanr(hs, ms).statistic):.4f}",
            "human_mean": f"{statistics.mean(hs):.4f}",
            "model_mean": f"{statistics.mean(ms):.4f}",
            "human_sd": f"{statistics.stdev(hs):.4f}",
            "model_sd": f"{statistics.stdev(ms):.4f}",
        })
    return metrics


def coverage_against_audit(selected: list[dict], hdir, sample_exact: bool, out) -> tuple[dict | None, bool | None]:
    """Thesis Table 4-9 recomputed from the selected cases and written to out; with the audit's coverage table (A42)
    also the comparison with it and whether the selection and the coverage match it exactly (else None, None)."""
    # Recompute Table 4-9 coverage *from the selected sample*, rather than
    # treating matching sample IDs as proof of every stratum/category count.
    coverage_dims = ("audit_stratum", "temp_bin", "met_bin", "occasion_bin", "style_bin")
    coverage_table = hdir / paths.AUDIT_COVERAGE_SUMMARY
    if not coverage_table.is_file():  # no coverage table in the audit: the categories of the selection
        audit_coverage = [{"dimension": dim, "value": value}
                          for dim in coverage_dims for value in sorted({r[dim] for r in selected})]
    else:
        audit_coverage = read_csv(coverage_table)
    coverage_rows = []
    all_categories_accounted_for = len(selected) == 30
    for dim in coverage_dims:
        observed = {r[dim] for r in selected}
        historical = {r["value"] for r in audit_coverage if r["dimension"] == dim}
        if observed != historical:
            all_categories_accounted_for = False
    for r in audit_coverage:
        dim, value = r["dimension"], r["value"]
        if dim not in coverage_dims:
            all_categories_accounted_for = False
            continue
        count = sum(row[dim] == value for row in selected)
        coverage_rows.append({
            "dimension": dim,
            "value": value,
            "n_samples": count,
            "ratio": f"{count / len(selected):.4f}" if selected else "",
        })
    write_rows(out / run_layout.AUDIT_COVERAGE, coverage_rows)
    if not coverage_table.is_file():
        return None, None
    coverage_comparison = compare_tables(coverage_rows, audit_coverage, 5e-5)
    return coverage_comparison, sample_exact and all_categories_accounted_for and coverage_comparison["same"]


def run_human(out_root):
    out = out_root / run_layout.SECONDARY_HUMAN_AUDIT_RECOMPUTE
    missing = judge_paths.missing(
        (*judge_paths.judge_outputs(), judge_paths.audit_frame(), judge_paths.audit_selected(),
         judge_paths.audit_manual()))
    if missing:
        return matrix_row(run_layout.SECONDARY_HUMAN_AUDIT, "skipped",
                          "No human audit for this data source (missing " + ", ".join(missing) + ").")
    out.mkdir(parents=True, exist_ok=True)
    hdir = judge_paths.human_audit_dir()
    frame = read_csv(judge_paths.audit_frame())
    audit_cases = read_csv(judge_paths.audit_selected())  # the audit's own selection (A36)
    manual = read_csv(judge_paths.audit_manual())
    scores = {"qwen": load_scores(judge_paths.score_files()["qwen"]),
              "gemma": load_scores(judge_paths.score_files()["gemma"])}
    checklists = {"qwen": read_json(judge_paths.checklist_files()["qwen"])["checklist"],
                  "gemma": read_json(judge_paths.checklist_files()["gemma"])["checklist"]}
    qc, gc = checklists["qwen"], checklists["gemma"]

    selected = reselect_cases(frame)
    sample_exact = [
        (r["set_id"], r["audit_stratum"], str(r["sample_order"])) for r in selected
    ] == [
        (r["set_id"], r["audit_stratum"], str(r["sample_order"])) for r in audit_cases
    ]
    metrics = model_human_metrics([r["set_id"] for r in selected], manual, scores, checklists)
    write_rows(out / run_layout.MODEL_HUMAN_SCORE_METRICS, metrics)
    coverage_comparison, coverage_exact = coverage_against_audit(selected, hdir, sample_exact, out)

    metrics_table = paths.thesis_table(hdir, paths.THESIS_AUDIT_SCORE_METRICS)
    cmp = compare_tables(metrics, read_csv(metrics_table), 5e-5) if metrics_table.is_file() else None
    qn = sum(str(r["checklist"]).lower() == "qwen" for r in manual)
    gn = sum(str(r["checklist"]).lower() == "gemma" for r in manual)
    # 30 cases x the items of each checklist per reviewer (the audit program averages the reviewers per question)
    n_reviewers = max(1, len({str(r.get("reviewer", "")).strip() for r in manual}))
    exact = (sample_exact and len(manual) == n_reviewers * 30 * (len(qc) + len(gc))
             and qn == n_reviewers * 30 * len(qc) and gn == n_reviewers * 30 * len(gc)
             and (cmp is None or cmp["same"]))
    evidence = (f"Seed-42 30-case selection from this run's sampling frame (A35) equals its selected cases (A36): "
                f"{sample_exact}; manual judgments={len(manual)} ({qn} Qwen + {gn} Gemma from {n_reviewers} "
                f"reviewer(s); expected {n_reviewers * 30 * len(qc)} + {n_reviewers * 30 * len(gc)})"
                + (f"; T30 of the audit program equals the recomputation: {cmp['same']}" if cmp else "") + ".")
    return matrix_row(
        run_layout.SECONDARY_HUMAN_AUDIT,
        "exact" if exact else "partial",
        evidence,
        [relative_path(out / run_layout.MODEL_HUMAN_SCORE_METRICS, paths.REPO_ROOT, resolve=True, outside="name"),
         relative_path(out / run_layout.AUDIT_COVERAGE, paths.REPO_ROOT, resolve=True, outside="name")],
        {
            "sample_selection_exact": sample_exact,
            "T30_comparison": cmp,
            "table_4_9_coverage_recomputed_from_selected_cases": True,
            "table_4_9_coverage_exact_against_audit_A42": coverage_exact,
            "table_4_9_coverage_comparison": coverage_comparison,
        },
    )
