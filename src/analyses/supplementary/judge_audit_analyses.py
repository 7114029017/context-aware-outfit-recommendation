#!/usr/bin/env python3
"""Analyses of the LLM-judge scores and the human audit of a data folder (TORS_DATA_DIR; judge_paths.py).

The data folder holds the judges' outputs (judge/, src/judge/) and the human audit (human_audit/, src/human_audit/).
Writes under --out-dir:

- judge_score_diagnostics.csv, judge_score_histogram.csv and figures/figure_4_1_judge_score_histogram.svg: the score
  distribution of the two judges (thesis Figure 4-1; both judges binned on [0, 1], 50 bins);
- bottom_p_sensitivity_band.csv, figures/figure_4_3_bottom_p_overlap_band.svg and figures/bottom_p_lift_band.svg: the
  overlap of the two judges' lowest-scored p% for p = 1% to 30% with 95% bootstrap bands (B = 500, seed 123; thesis
  Figure 4-3); tied scores are ordered by outfit number, the same on every CPU;
- bottom_p_tie_orders.csv and bottom_p_curve_tie_range.csv: for the three cut-offs of thesis Table 4-7, the smallest
  and largest intersection over every order of the scores tied at the cut-off and the intersections of 2,000 random
  orders of the ties (seed 123), and for the F1 curve of Figure 4-3 the same range at each p;
- judge_quantile_confusion.csv and figures/judge_quantile_confusion.svg: the 10 x 10 confusion matrix of the two
  judges' score deciles behind their quadratic weighted kappa;
- figures/prompt_robustness.svg: the mean absolute score difference of the three prompt variants;
- item_disagreement.csv and figures/figure_4_4_item_disagreement.svg: for each checklist item, how often the judge's
  yes/no differs from the human answer over the 30 audited descriptions (thesis Figure 4-4);
- audit_score_metrics.csv and audit_sample_scores.csv: the weighted human score against the judge's score, per
  checklist and per description, with figures F30, F31 and F32 (sampling coverage, error metrics, score scatter);
- judge_reference_scan.csv and judge_input_roles.csv: a static search of the code that the 35 training units execute
  for references to judge outputs, and the role of each input (the judge scores are post-hoc outputs, not inputs of
  the models);
- summary.md.

Sections whose inputs are missing are reported as SKIPPED. The code scan does not depend on the data and always runs.

Usage:
    python src/analyses/supplementary/judge_audit_analyses.py --run-root RUN [--analyses-dir DIR | --out-dir DIR]
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from analyses.shared import prepared_features
from common import judge_paths
from common import run_layout
from common import model_copy
from common import paths
from common import tie_order
from analyses.svg import (PALETTE, VIRIDIS, grouped_vbar_chart, hbar_chart, heatmap_chart, histogram_chart, line_chart,
                  scatter_chart, small_multiple_bars)
from common.io import read_csv, read_json, relative_path, write_csv, write_lines
from common.audit_scores import human_case_scores, human_item_means, load_scores, safe_float, yes_no_decisions
from common.stats import (confusion_matrix, format_decimal, pearson, quadratic_weighted_kappa, quantile_bins,
                          sample_sd, spearman)

SRC = paths.SRC
MODEL_DIRS = (paths.THIRD_PARTY_MODEL, paths.MODEL_SCRIPTS)  # the assembled model code

# bottom-p sensitivity and bootstrap bands
P_GRID = np.arange(0.01, 0.301, 0.01)
N_BOOT, SEED_BAND, CI_LO, CI_HI = 500, 123, 0.025, 0.975
TABLE_4_7 = {0.05: (668, 0.2347, 0.3802), 0.10: (1323, 0.2319, 0.3765), 0.20: (2833, 0.2524, 0.4031)}
TIE_DRAWS, TIE_SEED = 2000, 123  # random orders of the tied scores
THESIS_MEANS = {"A(Qwen)": (0.828, 0.142), "B(Gemma)": (0.960, 0.089)}  # thesis Section 4.2.4
# audit figures
QWEN_COLOR, GEMMA_COLOR = "#2f77b4", "#f28e2b"
ITEM_DISAGREEMENT_COLUMNS = ["checklist", "item_id", "category", "weight", "n", "item_disagreement_rate_0_1",
                             "weighted_item_disagreement_0_1", "mean_signed_model_minus_human", "question_en",
                             "short_label", "rank"]
# the names of judge outputs searched for in the code
JUDGE_TERMS = ["phase3_scores", "Qwen3VL32B", "phase3_scores_Qwen3VL32B", "phase3_scores_Gemma3", "checklist_C",
               "LLM-as-a-Judge", "judge_score", "rewrite_qwen", "rewrite_gemma"]
TRAINING_ENTRY_POINTS = (  # the steps that produce the 35 units and their statistics
    SRC / "dataprep" / "freeze_splits.py", SRC / "training" / "main.sh", SRC / "training" / "ablation.sh",
    SRC / "reporting" / "compute_statistics.py")
TRAINING_SCOPE = "reproduction: 35 units (training, evaluation, statistics)"


# ---------------------------------------------------------------- score diagnostics and bottom-p sensitivity
def discrimination_diag(x, name):
    q1, q3 = np.quantile(x, [0.25, 0.75])
    iqr = q3 - q1
    lt08 = (x < 0.8).mean()
    lt09 = (x < 0.9).mean()
    xr3 = np.round(x, 3)
    xr4 = np.round(x, 4)
    ur3 = len(np.unique(xr3)) / len(xr3)
    ur4 = len(np.unique(xr4)) / len(xr4)
    _, counts = np.unique(xr3, return_counts=True)
    ties_proxy = counts.max() / len(x)
    return {
        "judge": name,
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)),
        "iqr": float(iqr),
        "P(score<0.8)": float(lt08),
        "P(score<0.9)": float(lt09),
        "unique_ratio@3dp": float(ur3),
        "unique_ratio@4dp": float(ur4),
        "ties_proxy@3dp(maxfreq/N)": float(ties_proxy),
    }


def sensitivity_point_estimate(xa, xb, p_grid, ids=None):
    """Tied scores ordered by outfit number when ids are given, else by numpy's sort."""
    N = len(xa)
    order_a = np.argsort(xa) if ids is None else tie_order.by_set_id(xa, ids)
    order_b = np.argsort(xb) if ids is None else tie_order.by_set_id(xb, ids)
    mask_a = np.zeros(N, dtype=bool)
    mask_b = np.zeros(N, dtype=bool)
    inter = 0
    prev_k = 0
    jacc = np.zeros(len(p_grid), dtype=np.float64)
    f1 = np.zeros(len(p_grid), dtype=np.float64)
    lift = np.zeros(len(p_grid), dtype=np.float64)
    for t, p in enumerate(p_grid):
        k = int(np.ceil(N * p))
        if k <= prev_k:
            k = prev_k + 1
        newA = order_a[prev_k:k]
        inter += np.count_nonzero(mask_b[newA])
        mask_a[newA] = True
        newB = order_b[prev_k:k]
        inter += np.count_nonzero(mask_a[newB] & (~mask_b[newB]))
        mask_b[newB] = True
        union = 2 * k - inter
        jacc[t] = inter / union if union > 0 else np.nan
        f1[t] = inter / k if k > 0 else np.nan
        exp_inter = (p * p) * N
        lift[t] = inter / exp_inter if exp_inter > 0 else np.nan
        prev_k = k
    return jacc, f1, lift


def bootstrap_bands(xa, xb, p_grid, n_boot=500, seed=123, qlo=0.025, qhi=0.975, ids=None):
    rng = np.random.default_rng(seed)
    N = len(xa)
    P = len(p_grid)
    jacc_mat = np.zeros((n_boot, P), dtype=np.float64)
    f1_mat = np.zeros((n_boot, P), dtype=np.float64)
    lift_mat = np.zeros((n_boot, P), dtype=np.float64)
    idx_all = np.arange(N)
    for b in range(n_boot):
        samp = rng.choice(idx_all, size=N, replace=True)
        j, f, l = sensitivity_point_estimate(xa[samp], xb[samp], p_grid, None if ids is None else ids[samp])
        jacc_mat[b] = j
        f1_mat[b] = f
        lift_mat[b] = l
    return ((np.quantile(jacc_mat, qlo, axis=0), np.quantile(jacc_mat, qhi, axis=0)),
            (np.quantile(f1_mat, qlo, axis=0), np.quantile(f1_mat, qhi, axis=0)),
            (np.quantile(lift_mat, qlo, axis=0), np.quantile(lift_mat, qhi, axis=0)))


# ---------------------------------------------------------------- ties at the Table 4-7 cut-offs (added)
def tie_range(xa, xb, k):
    """Smallest and largest intersection of the two judges' lowest-k sets over every order of the scores
    tied at each judge's cut-off. A tied description that one judge must pick can fall where the other judge
    surely picks it, surely leaves it out, or is tied too; the extremes fill these cells greedily."""
    def split(x):
        cut = np.sort(x)[k - 1]
        return np.where(x < cut, 0, np.where(x == cut, 1, 2)), k - int(np.count_nonzero(x < cut))
    (ca, need_a), (cb, need_b) = split(xa), split(xb)
    n = np.zeros((3, 3), dtype=int)  # rows: judge A below / at / above its cut-off; columns: judge B
    np.add.at(n, (ca, cb), 1)
    a_s, b_s = min(need_a, n[1, 0]), min(need_b, n[0, 1])
    largest = n[0, 0] + a_s + b_s + min(need_a - a_s, need_b - b_s, n[1, 1])
    a_rest, b_rest = need_a - min(need_a, n[1, 2]), need_b - min(need_b, n[2, 1])
    a_t, b_t = min(a_rest, n[1, 1]), min(b_rest, n[1, 1])
    smallest = n[0, 0] + (a_rest - a_t) + (b_rest - b_t) + max(0, a_t + b_t - n[1, 1])
    return int(smallest), int(largest)


def random_tie_orders(xa, xb, k, draws, seed):
    """Intersections of the lowest-k sets when the tied scores are put in a random order."""
    rng = np.random.default_rng(seed)
    out = np.empty(draws, dtype=int)
    for d in range(draws):
        pa, pb = rng.permutation(len(xa)), rng.permutation(len(xb))
        low_a = pa[np.argsort(xa[pa], kind="stable")[:k]]
        low_b = pb[np.argsort(xb[pb], kind="stable")[:k]]
        out[d] = np.intersect1d(low_a, low_b).size
    return out


# ---------------------------------------------------------------- human audit scores


def audit_scores(scores: dict, checklists: dict, selected: list[dict], manual_rows: list[dict]):
    """Weighted human scores against the judges' scores, per checklist and per description."""
    selected_ids = [row["set_id"] for row in selected]
    human_score = human_case_scores(human_item_means(manual_rows, selected_ids), selected_ids, checklists)
    metric_rows = []
    for name in ["qwen", "gemma"]:
        xs, ys = [], []
        for set_id in selected_ids:
            h = human_score.get((set_id, name))
            if h is None:
                continue
            xs.append(float(h))
            ys.append(float(scores[name][set_id]["score"]))
        diffs = [m - h for h, m in zip(xs, ys)]
        metric_rows.append({
            "scope": "30_case_human_audit", "checklist": name, "n": len(xs),
            "bias_model_minus_human": format_decimal(mean(diffs) if diffs else None, missing="NA"),
            "mae": format_decimal(mean([abs(d) for d in diffs]) if diffs else None, missing="NA"),
            "rmse": format_decimal(mean([d * d for d in diffs]) ** 0.5 if diffs else None, missing="NA"),
            "pearson": format_decimal(pearson(xs, ys), missing="NA"),
            "spearman": format_decimal(spearman(xs, ys), missing="NA"),
            "human_mean": format_decimal(mean(xs) if xs else None, missing="NA"),
            "model_mean": format_decimal(mean(ys) if ys else None, missing="NA"),
            "human_sd": format_decimal(sample_sd(xs), missing="NA"),
            "model_sd": format_decimal(sample_sd(ys), missing="NA"),
        })
    sample_rows = []
    for case in selected:
        set_id = case["set_id"]
        out = {k: case[k] for k in ("set_id", "sample_order", "audit_stratum", "temperature_c", "temp_bin", "met_value",
                                    "met_bin", "occasion_bin", "style_bin", "generated_title")}
        for name in ["qwen", "gemma"]:
            h = human_score.get((set_id, name))
            m = float(scores[name][set_id]["score"])
            out[f"human_{name}_score"] = format_decimal(h, missing="NA")
            out[f"model_{name}_score"] = format_decimal(m, missing="NA")
            out[f"error_{name}_model_minus_human"] = format_decimal(m - h if h is not None else None, missing="NA")
        sample_rows.append(out)
    return human_score, metric_rows, sample_rows


def item_disagreement(scores: dict, checklists: dict, selected_ids: list[str], manual_rows: list[dict]) -> list[dict]:
    human_mean = human_item_means(manual_rows, selected_ids)

    rows = []
    for name, checklist in checklists.items():
        total_weight = sum(float(item.get("weight", 1)) for item in checklist)
        for item in checklist:
            item_id = str(item["id"])
            w = float(item.get("weight", 1))
            values, signed_values = [], []
            for set_id in selected_ids:
                h = human_mean.get((set_id, name, item_id))
                m = yes_no_decisions(scores[name][set_id]["decisions"]).get(item_id)
                if h is None or m is None:
                    continue
                values.append(abs(m - h))
                signed_values.append(m - h)
            disagreement = mean(values) if values else None
            rows.append({
                "checklist": name, "item_id": item_id, "category": item.get("category", ""), "weight": w,
                "n": len(values), "item_disagreement_rate_0_1": format_decimal(disagreement, missing="NA"),
                "weighted_item_disagreement_0_1": format_decimal(disagreement * (w / total_weight)
                                                       if disagreement is not None else None, missing="NA"),
                "mean_signed_model_minus_human": format_decimal(mean(signed_values) if signed_values else None,
                                                                missing="NA"),
                "question_en": item.get("text", ""), "short_label": f"{name.capitalize()} {item_id}",
            })
    rows = sorted(rows, key=lambda r: safe_float(r["weighted_item_disagreement_0_1"], -1), reverse=True)
    for i, row in enumerate(rows, start=1):
        row["rank"] = i
    return rows


# ---------------------------------------------------------------- A05 / A06
def search(path: Path, extra: tuple[str, ...] = ()) -> tuple[str, list[str]]:
    """The file's text contains a judge term (or extra terms, e.g. the import of judge_paths.py, through which the
    analyses find the judge outputs)."""
    if not path.is_file():
        return "missing_file", []
    text = path.read_text(encoding="utf-8", errors="ignore")
    return "searched", [term for term in (*JUDGE_TERMS, *extra) if term in text]


def referenced_files(path: Path) -> set[Path]:
    """Scripts named in a file (paths ending in .py or .sh) and the local modules it imports."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    bases = (path.parent, SRC / "common", SRC / "training", SRC / "reporting", paths.THIRD_PARTY_MODEL,
             paths.THIRD_PARTY_MODEL / model_copy.CONFIG_FOLDER, paths.MODEL_SCRIPTS)
    names = {token.rsplit("/", 1)[-1] for token in re.findall(r"[\w$./{}-]+\.(?:py|sh)\b", text)}
    imported = set()
    if path.suffix == ".py":
        names |= {f"{m}.py" for m in re.findall(r"^\s*(?:from|import)\s+([A-Za-z_]\w*)", text, re.MULTILINE)}
        # from <package>[.<package>...] import <module>, and from <package>[.<package>...].<module> import <name>
        for pkg, mods in re.findall(r"^\s*from\s+(\w+(?:\.\w+)*)\s+import\s+([\w, ]*)", text, re.MULTILINE):
            folder = SRC.joinpath(*pkg.split("."))
            imported.add(folder.with_suffix(".py"))
            imported |= {folder / f"{m.split(' as ')[0].strip()}.py" for m in mods.split(",") if m.strip()}
    return ({base / name for name in names for base in bases if (base / name).is_file()}
            | {p for p in imported if p.is_file()})


def training_closure() -> set[Path]:
    """The files executed for the 35 units: the model code and the split, main, ablation and statistics steps,
    with every script they name or import, followed recursively."""
    todo = list(TRAINING_ENTRY_POINTS) + sorted(p for d in MODEL_DIRS for p in d.rglob("*.py"))
    seen: set[Path] = set()
    while todo:
        path = todo.pop().resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        todo.extend(referenced_files(path) - seen)
    return seen


def thesis_columns_dropped(header: list[str], rows: list[list]) -> tuple[list[str], list[list]]:
    """The columns that compare with the thesis values (which come from the thesis's own data) are left out."""
    keep = [i for i, column in enumerate(header) if "thesis" not in column]
    return [header[i] for i in keep], [[row[i] for i in keep] for row in rows]


def score_histogram_section(out: Path, figures: Path, xa: np.ndarray, xb: np.ndarray) -> list[str]:
    """Thesis Figure 4-1: the score diagnostics and histogram of the two judges; the section of the summary."""
    n_ids = len(xa)
    diag = [discrimination_diag(xa, "A(Qwen)"), discrimination_diag(xb, "B(Gemma)")]
    keys = list(diag[0])
    write_csv(out / "judge_score_diagnostics.csv", keys, [[d[k] if k == "judge" else repr(d[k]) for k in keys]
                                                          for d in diag])
    binned = histogram_chart(figures / "figure_4_1_judge_score_histogram.svg",
                             "Score distribution of the two judges (thesis Figure 4-1)",
                             [("Judge A (Qwen)", xa, PALETTE[0]), ("Judge B (Gemma)", xb, PALETTE[1])], 50,
                             "Judge score", lo=0.0, hi=1.0, ylabel="Number of descriptions",
                             subtitle=f"{n_ids} descriptions scored by both judges; 50 bins on [0, 1]")
    hist_rows = []
    for judge, (counts, edges) in zip(("A(Qwen)", "B(Gemma)"), binned):
        hist_rows += [[judge, i + 1, repr(edges[i]), repr(edges[i + 1]), n] for i, n in enumerate(counts)]
    write_csv(out / "judge_score_histogram.csv", ["judge", "bin", "left_edge", "right_edge", "count"], hist_rows)
    thesis = "Thesis"
    return [
        "## Score distribution (thesis Figure 4-1)",
        "",
        f"{n_ids:,} descriptions scored by both judges. `figures/figure_4_1_judge_score_histogram.svg`.",
        "",
        f"| Judge | Mean | SD | IQR | P(score < 0.8) | P(score < 0.9) | {thesis} |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[f"| {d['judge']} | {d['mean']:.4f} | {d['std']:.4f} | {d['iqr']:.4f} | {d['P(score<0.8)']:.4f} | "
          f"{d['P(score<0.9)']:.4f} | {THESIS_MEANS[d['judge']][0]:.3f} ± {THESIS_MEANS[d['judge']][1]:.3f} |"
          for d in diag],
        "",
    ]


def sensitivity_section(out: Path, figures: Path, xa: np.ndarray, xb: np.ndarray,
                        ids: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Thesis Figure 4-3 and Table 4-7: the overlap of the two judges' lowest-scored p% with its bootstrap band; the
    section of the summary and the F1 curve."""
    n_ids = len(xa)
    order_ids = ids  # tied scores ordered by outfit number
    j_point, f_point, l_point = sensitivity_point_estimate(xa, xb, P_GRID, order_ids)
    (j_lo, j_hi), (f_lo, f_hi), (l_lo, l_hi) = bootstrap_bands(xa, xb, P_GRID, N_BOOT, SEED_BAND, CI_LO, CI_HI,
                                                               order_ids)
    band_columns = ["p", "jaccard", "jacc_lo", "jacc_hi", "f1", "f1_lo", "f1_hi", "lift", "lift_lo", "lift_hi"]
    band = np.column_stack([P_GRID, j_point, j_lo, j_hi, f_point, f_lo, f_hi, l_point, l_lo, l_hi])
    write_csv(out / "bottom_p_sensitivity_band.csv", band_columns, [[repr(float(v)) for v in row] for row in band])
    line_chart(figures / "figure_4_3_bottom_p_overlap_band.svg",
               f"Sensitivity curve (bottom-p%) with 95% bootstrap band (B={N_BOOT}) (thesis Figure 4-3)", list(P_GRID),
               [{"name": "Jaccard (bottom-p%)", "y": list(j_point), "lo": list(j_lo), "hi": list(j_hi),
                 "color": PALETTE[0]},
                {"name": "F1 (bottom-p%)", "y": list(f_point), "lo": list(f_lo), "hi": list(f_hi),
                 "color": PALETTE[1]}],
               "p (bottom proportion)", "overlap score",
               subtitle="Lowest-scored p% of each judge; bootstrap over descriptions, seed 123",
               legend_at="lower right")
    line_chart(figures / "bottom_p_lift_band.svg",
               f"Lift over random baseline with 95% bootstrap band (B={N_BOOT})", list(P_GRID),
               [{"name": "Lift over random", "y": list(l_point), "lo": list(l_lo), "hi": list(l_hi),
                 "color": PALETTE[0]}], "p (bottom proportion)", "lift over random", hline=1.0,
               subtitle="Intersection of the two bottom-p% sets divided by p² N")
    table_4_7 = []
    for p, (paper_inter, paper_j, paper_f1) in TABLE_4_7.items():
        t = int(round(p * 100)) - 1
        k = int(np.ceil(n_ids * P_GRID[t]))  # as in sensitivity_point_estimate
        table_4_7.append((p, round(f_point[t] * k), paper_inter, j_point[t], paper_j, f_point[t], paper_f1))
    return [
        "## Bottom-p% sensitivity (thesis Figure 4-3)",
        "",
        f"p = 1% to 30%, bootstrap B = {N_BOOT}, seed {SEED_BAND}. `bottom_p_sensitivity_band.csv`,",
        "`figures/figure_4_3_bottom_p_overlap_band.svg`, `figures/bottom_p_lift_band.svg`.",
        "",
        "| p | Intersection | Thesis Table 4-7 | Jaccard | "
        "Thesis | F1 | Thesis |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        *[f"| {p:.2f} | {inter} | {paper_inter} | {j:.4f} | {pj:.4f} | {f:.4f} | {pf:.4f} |"
          for p, inter, paper_inter, j, pj, f, pf in table_4_7],
        "",
        "Many descriptions share a score, so which ones fall in the lowest p% depends on how ties are ordered.",
        "Tied scores are ordered by outfit number (the same on every CPU); the curve, the band and Table 4-7 use",
        "this order, and the range over all orders of the ties is given below.",
        "",
    ], f_point


def tie_section(out: Path, xa: np.ndarray, xb: np.ndarray, ids: np.ndarray, f_point: np.ndarray) -> list[str]:
    """The ties at the cut-offs of Table 4-7 and the range of the F1 curve over the orders of the ties; the section
    of the summary."""
    n_ids = len(xa)
    tie_columns = ["p", "k", "tied_at_cutoff_A", "tied_at_cutoff_B",
                   "intersection_set_id_order", "thesis_table_4_7",
                   "smallest_over_tie_orders", "largest_over_tie_orders", "random_orders_median",
                   "random_orders_2.5%", "random_orders_97.5%", "random_orders_min", "random_orders_max",
                   "thesis_within_tie_range"]
    tie_rows = []
    for p, (paper_inter, *_) in TABLE_4_7.items():
        k = int(np.ceil(n_ids * p))  # as in the pipeline's recomputation of Table 4-7
        tied = [int(np.count_nonzero(x == np.sort(x)[k - 1])) for x in (xa, xb)]
        smallest, largest = tie_range(xa, xb, k)
        draws = random_tie_orders(xa, xb, k, TIE_DRAWS, TIE_SEED)
        lo, med, hi = (int(round(v)) for v in np.percentile(draws, [2.5, 50, 97.5]))
        low_a, low_b = tie_order.by_set_id(xa, ids)[:k], tie_order.by_set_id(xb, ids)[:k]
        tie_rows.append([p, k, *tied, np.intersect1d(low_a, low_b).size, paper_inter,
                         smallest, largest, med, lo, hi, int(draws.min()), int(draws.max()),
                         "yes" if smallest <= paper_inter <= largest else "no"])
    write_csv(out / run_layout.BOTTOM_P_TIE_ORDERS, *thesis_columns_dropped(tie_columns, tie_rows))
    curve_rows = []  # the range of the F1 curve over the orders of the ties
    for t, p in enumerate(P_GRID):
        k = int(np.ceil(n_ids * p))
        smallest, largest = tie_range(xa, xb, k)
        thesis_f1 = None  # the thesis's curve belongs to its own data; the column is left out
        curve_rows.append([repr(float(p)), k, repr(float(f_point[t])), repr(thesis_f1), repr(smallest / k),
                           repr(largest / k), "yes" if thesis_f1 is not None
                           and smallest / k - 0.001 <= thesis_f1 <= largest / k + 0.001 else "no"])
    write_csv(out / run_layout.BOTTOM_P_CURVE_TIE_RANGE,
              *thesis_columns_dropped(["p", "k", "f1", "f1_thesis_figure", "f1_smallest_over_tie_orders",
                                       "f1_largest_over_tie_orders", "thesis_within_tie_range"], curve_rows))
    return [
        "### Ties at the cut-offs of Table 4-7",
        "",
        "`bottom_p_tie_orders.csv`: how many scores are tied at each judge's cut-off, the smallest and largest",
        "intersection over every order of those ties, and the intersections of "
        f"{TIE_DRAWS:,} random orders of the ties (seed {TIE_SEED}).",
        "",
        "| p | Lowest k | Tied at the cut-off (A, B) | Ties by outfit number | Any order of the ties | "
        "Random orders: median [2.5%, 97.5%] |",
        "|---:|---:|---:|---:|---:|---:|",
        *[f"| {r[0]:.2f} | {r[1]:,} | {r[2]:,}, {r[3]:,} | {r[4]:,} | {r[6]:,} to {r[7]:,} | "
          f"{r[8]:,} [{r[9]:,}, {r[10]:,}] |" for r in tie_rows],
        "",
        "`bottom_p_curve_tie_range.csv`: the same range for the F1 curve at each p.",
        "",
    ]


def score_sections(out: Path, figures: Path, xa: np.ndarray, xb: np.ndarray, ids: np.ndarray) -> list[str]:
    """Thesis Figures 4-1 and 4-3 and the ties at the cut-offs of Table 4-7."""
    lines = score_histogram_section(out, figures, xa, xb)
    sensitivity_lines, f_point = sensitivity_section(out, figures, xa, xb, ids)
    return lines + sensitivity_lines + tie_section(out, xa, xb, ids, f_point)


def audit_sections(out: Path, figures: Path, qwen: dict, gemma: dict) -> list[str]:
    """Thesis Figure 4-4 (item disagreement), the human audit scores and figures F30-F32."""
    if not judge_paths.human_audit_available():
        return [
            "## Item disagreement between judge and human audit (thesis Figure 4-4)",
            "",
            (f"SKIPPED: no human audit in `{relative_path(judge_paths.human_audit_dir(), paths.REPO_ROOT)}` "
             "(A36_human_audit_30_selected_cases.csv and"),
            "A38_human_audit_30_manual_results.csv). The human audit scores and figures F30-F32 are skipped too.",
            "",
        ]
    # ---------------------------------------------------------------- Figure 4-4
    checklists = {j: read_json(path)["checklist"] for j, path in judge_paths.checklist_files().items()}
    selected = read_csv(judge_paths.audit_selected())
    selected_ids = [row["set_id"] for row in selected]
    manual = read_csv(judge_paths.audit_manual())
    items = item_disagreement({"qwen": qwen, "gemma": gemma}, checklists, selected_ids, manual)
    write_csv(out / "item_disagreement.csv", ITEM_DISAGREEMENT_COLUMNS,
              [[r[c] for c in ITEM_DISAGREEMENT_COLUMNS] for r in items])
    top = items[:12]  # the twelve items with the largest weighted disagreement
    hbar_chart(figures / "figure_4_4_item_disagreement.svg",
               "Weighted item disagreement, judge vs human audit (thesis Figure 4-4)",
               [r["short_label"] for r in top], [float(r["weighted_item_disagreement_0_1"]) for r in top],
               "Weighted item disagreement rate (0-1)", value_fmt="{:.3f}",
               subtitle=f"{len(selected_ids)} audited descriptions; the 12 of {len(items)} checklist items "
                        "with the largest disagreement",
               colors=[GEMMA_COLOR if r["checklist"] == "gemma" else QWEN_COLOR for r in top],
               legend=[("Qwen", QWEN_COLOR, "box"), ("Gemma", GEMMA_COLOR, "box")])

    # ---------------------------------------------------------------- audit scores and figures F30-F32
    human_score, metric_rows, sample_rows = audit_scores({"qwen": qwen, "gemma": gemma}, checklists, selected, manual)
    metric_cols, sample_cols = list(metric_rows[0]), list(sample_rows[0])
    write_csv(out / run_layout.AUDIT_SCORE_METRICS, metric_cols, [[r[c] for c in metric_cols] for r in metric_rows])
    write_csv(out / "audit_sample_scores.csv", sample_cols, [[r[c] for c in sample_cols] for r in sample_rows])
    panels = []
    for dim, xlabel in (("temp_bin", "Temperature (degC)"), ("met_bin", "Activity level (MET)"),
                        ("occasion_bin", "Occasion type"), ("style_bin", "Style type")):
        counts = Counter(row[dim] for row in selected)  # in the order of first appearance
        panels.append((xlabel, [label.replace(" (", "\n(").replace("/", "/\n") if len(label) > 12 else label
                                for label in counts], list(counts.values())))
    small_multiple_bars(figures / "audit_sampling_coverage.svg",
                        "Sampling coverage of the 30 audited descriptions", panels)
    grouped_vbar_chart(figures / "audit_error_metrics.svg",
                       "Judge score minus weighted human score", ["Bias", "MAE", "RMSE"],
                       [(label, [float(r[k]) for k in ("bias_model_minus_human", "mae", "rmse")], color)
                        for r, label, color in zip(metric_rows, ("Qwen", "Gemma"), (QWEN_COLOR, GEMMA_COLOR))],
                       "Score difference / error (0-1)", subtitle=f"{len(selected)} audited descriptions")
    scatter_chart(figures / "audit_score_scatter.svg",
                  "Weighted human score and judge score",
                  [(label,
                    [(human_score[(row['set_id'], name)], (qwen if name == 'qwen' else gemma)[row['set_id']]['score'])
                            for row in selected if human_score.get((row['set_id'], name)) is not None], color)
                   for name, label, color in (("qwen", "Qwen", QWEN_COLOR), ("gemma", "Gemma", GEMMA_COLOR))],
                  "Human weighted score (0-1)", "Model score (0-1)")

    # ---------------------------------------------------------------- summary
    lines = [
        "## Item disagreement between judge and human audit (thesis Figure 4-4)",
        "",
        f"{len(selected_ids)} audited descriptions (A36), {len(manual)} human answers (A38). `item_disagreement.csv`,",
        "`figures/figure_4_4_item_disagreement.svg`.",
        "",
        "| Rank | Item | Weight | Disagreement | Weighted | Model − human |",
        "|---:|---|---:|---:|---:|---:|",
        *[f"| {r['rank']} | {r['short_label']} ({r['category']}) | {r['weight']:g} | {r['item_disagreement_rate_0_1']} "
          f"| {r['weighted_item_disagreement_0_1']} | {r['mean_signed_model_minus_human']} |" for r in items[:12]],
        "",
    ]
    lines += [
        "## Human audit scores (figures F30-F32)",
        "",
        "Weighted human score per description and checklist against the judge's score: `audit_score_metrics.csv`",
        "and `audit_sample_scores.csv`. Figures: `figures/audit_sampling_coverage.svg`,",
        "`audit_error_metrics.svg`, `audit_score_scatter.svg`.",
        "",
        "| Checklist | n | Model − human | MAE | RMSE | Pearson | Spearman |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[f"| {r['checklist']} | {r['n']} | {r['bias_model_minus_human']} | {r['mae']} | {r['rmse']} | "
          f"{r['pearson']} | {r['spearman']} |" for r in metric_rows],
        "",
    ]
    return lines


def other_judge_figures(out: Path, figures: Path, xa: np.ndarray, xb: np.ndarray) -> list[str]:
    """Figures F18 (decile confusion matrix of the two judges) and F20 (prompt robustness)."""
    ba, bb = quantile_bins(xa), quantile_bins(xb)
    cm = confusion_matrix(ba, bb)
    write_csv(out / "judge_quantile_confusion.csv", ["judge_A_decile", *[f"judge_B_decile_{j}" for j in range(10)]],
              [[i, *cm[i].tolist()] for i in range(10)])
    kappa = quadratic_weighted_kappa(cm)
    heatmap_chart(figures / "judge_quantile_confusion.svg",
                  "Confusion matrix of quantile bins, A rows, B columns",
                  [f"A bin {i}" for i in range(10)], [f"B bin {j}" for j in range(10)], cm.tolist(), 0,
                  float(cm.max()), value_fmt="{:.0f}", cmap=VIRIDIS, colorbar_label="descriptions", cell_w=58,
                  cell_h=30, subtitle="Score deciles of Judge A (Qwen) and Judge B (Gemma); "
                                      f"QWK = {kappa:.6f}")
    compare = judge_paths.robustness_compare_files()
    missing = judge_paths.missing(compare.values())
    scored = {key: [float(r["abs_diff"]) for r in read_csv(path)  # outfits never parsed have an empty abs_diff
                    if str(r.get("abs_diff", "")).strip() not in ("", "None")]
              for key, path in compare.items() if not missing}
    missing += [f"{relative_path(compare[key], paths.REPO_ROOT)} (no scored outfit)"
                for key, values in scored.items() if not values]
    robustness = {key: mean(values) for key, values in scored.items()} if not missing else {}
    if robustness:
        grouped_vbar_chart(figures / "prompt_robustness.svg",
                           "Prompt robustness: mean absolute difference", ["P0-R2", "P1", "P2"],
                           [(judge, [robustness[(judge, v)] for v in ("P0-R2", "P1", "P2")], color)
                            for judge, color in (("Qwen3-VL", PALETTE[0]), ("Gemma-3", PALETTE[1]))],
                           "Mean absolute difference (abs_diff)",
                           subtitle="150 descriptions; P0-R2 repeats the formal prompt")
    robustness_values = ", ".join(f"{j} {v}: {robustness[(j, v)]:.4f}" for j in ("Qwen3-VL", "Gemma-3")
                                  for v in ("P0-R2", "P1", "P2")) if robustness else ""
    lines = [
        "## Other judge figures (F18, F20)",
        "",
        "- `figures/judge_quantile_confusion.svg` and `judge_quantile_confusion.csv`: the decile confusion",
        f"  matrix of the two judges; its quadratic weighted kappa (QWK_bins of T19) is {kappa:.6f}.",
    ]
    if robustness:
        lines += [
            "- `figures/prompt_robustness.svg`: mean absolute difference of P0-R2, P1 and P2 for each judge",
            "  (" + robustness_values + "). P0-R2 repeats the formal prompt for both judges.",
        ]
    else:
        lines.append("- Prompt robustness (F20) SKIPPED: missing " + ", ".join(f"`{m}`" for m in missing)
                     + " (src/judge/judge_robustness.py run and compare).")
    return lines + [""]


def code_scan(out: Path) -> list[str]:
    """References to judge outputs in the code that the 35 training units execute, and in the other scripts."""
    scan_rows = []
    closure = training_closure()
    code = sorted({p.resolve() for p in list(SRC.rglob("*.py")) + list(SRC.rglob("*.sh"))
                   + list(paths.SCRIPTS.rglob("*.py")) + list(paths.SCRIPTS.rglob("*.sh"))
                   + list(paths.THIRD_PARTY_MODEL.rglob("*.py"))
                   if "__pycache__" not in p.parts} | closure)
    for path in code:
        status, hits = search(path, ("import judge_paths",))
        in_training = path in closure
        scan_rows.append([TRAINING_SCOPE if in_training else "reproduction: other scripts",
                          relative_path(path, paths.REPO_ROOT), status, "|".join(hits),
                          ("review_needed" if in_training else "reads judge outputs; not run by the 35 units")
                          if hits else "no_judge_artifact_reference_found"])
    write_csv(out / run_layout.JUDGE_REFERENCE_SCAN,
              ["scope", "searched_file", "status", "judge_artifact_terms_found", "assessment"], scan_rows)
    fashionclip = prepared_features()
    scores = judge_paths.score_files()
    inputs = [paths.generated_titles(), paths.ablation_titles(),
              fashionclip / paths.CONTEXT_FEATURES,
              fashionclip / "encoded_no_weather_outfitUrlTitle_en_fashionClip.pkl",
              fashionclip / "encoded_no_occasion_outfitUrlTitle_en_fashionClip.pkl",
              fashionclip / "encoded_no_style_outfitUrlTitle_en_fashionClip.pkl", scores["qwen"],
              scores["gemma"]]
    write_csv(out / "judge_input_roles.csv", ["artifact", "exists", "role"],
              [[relative_path(p, paths.REPO_ROOT), str(p.is_file()),
                "downstream_description_or_feature_input" if "phase3_scores" not in p.name
                else "post_hoc_judge_output_not_downstream_input"] for p in inputs])
    training_hits = [r for r in scan_rows if r[0] == TRAINING_SCOPE and r[3]]
    other_hits = [r for r in scan_rows if r[0] == "reproduction: other scripts" and r[3]]
    return [
        "## Judge outputs in the training and evaluation code",
        "",
        f"Search terms: {', '.join(JUDGE_TERMS)}, and `import judge_paths`. `judge_reference_scan.csv`,",
        "`judge_input_roles.csv`.",
        "",
        f"- Files executed for the 35 units ({len(closure)}: the model code, and the scripts named or imported by the "
        "split freezing, the main and ablation stages and the statistics, followed recursively): "
        + ("none references a judge output." if not training_hits else
           "REVIEW " + "; ".join(f"{r[1]} ({r[3]})" for r in training_hits)),
        "- Other reproduction scripts that read judge outputs (post-hoc analyses, not run by the 35 units): "
        + (", ".join(f"`{r[1].split('/')[-1]}`" for r in other_hits) or "none") + ".",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run_layout.add_analysis_options(parser)
    args = parser.parse_args()
    paths.require_data_dir("the judge and audit analyses")
    out = run_layout.analysis_out_dir(args, run_layout.SUPPLEMENTARY, Path(__file__).stem)
    figures = out / "figures"

    lines = [
        "# Judge and audit checks",
        "",
        "Computed by `src/analyses/supplementary/judge_audit_analyses.py` from the judge outputs and the human audit "
        "of the data",
        (f"folder `{relative_path(paths.data_dir(), paths.REPO_ROOT)}` (`judge/`, `human_audit/`). "
         "Thesis values (from the thesis's own data)"),
        "are shown for reference only.",
        "",
    ]
    if judge_paths.judge_outputs_available():
        scores = judge_paths.score_files()
        qwen, gemma = load_scores(scores["qwen"]), load_scores(scores["gemma"])
        ids = sorted(set(qwen) & set(gemma))
        xa = np.array([qwen[i]["score"] for i in ids], dtype=np.float64)
        xb = np.array([gemma[i]["score"] for i in ids], dtype=np.float64)
        lines += score_sections(out, figures, xa, xb, np.array(ids))
        lines += audit_sections(out, figures, qwen, gemma)
        lines += other_judge_figures(out, figures, xa, xb)
    else:
        missing = judge_paths.missing(judge_paths.judge_outputs())
        lines += [
            "## Judge scores and human audit",
            "",
            "SKIPPED: the judge outputs are missing (" + ", ".join(f"`{m}`" for m in missing) + "); run src/judge/",
            "first.",
            "",
        ]
    lines += code_scan(out)
    write_lines(out / "summary.md", lines)
    print(f"[SUPPLEMENTARY] judge and audit checks written to {out}")


if __name__ == "__main__":
    main()
