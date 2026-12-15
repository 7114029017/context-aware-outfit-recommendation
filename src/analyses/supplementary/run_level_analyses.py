#!/usr/bin/env python3
"""Analyses computed from the saved outputs of a completed full run (CPU; no model is loaded, nothing is re-run).

Reads the run's fair-subset results (query-level rows and per-seed metrics written when the run evaluated its
retrained models) and the main experiment's per-unit results. The run (--run-root) must have RUN_STATUS PASSED.
The outputs go to <run>/supplementary/run_level_analyses/ (or --out-dir):

- category_hit10_delta.csv: Hit@10 of Full minus Original by fine-grained target category, overall and per seed;
- context_subset_hit10.csv: Hit@10 by weather, occasion, style-richness and target-type subset;
- case_ranks.csv: five-seed mean target ranks of the three cases of the manuscript appendix under all five
  conditions (a case missing from the run's fair subset is marked);
- fair_subset_factor_effects.csv: Full minus each other condition for the eight metrics, with two-sided paired
  t-test p-values over the five seeds;
- fair_subset_bh_family_sensitivity.csv: retrospective sensitivity analysis of the Benjamini-Hochberg family for
  Full vs Original (the five reported metrics vs all eight metrics);
- stage1_cp_seed_detail.csv and stage1_cir_seed_detail.csv: Full vs Original on the fair subset at full precision
  (means, SDs, paired t-test p, dz), checked against the run's tables T03 and T04;
- main_statistical_rigor.csv: the main experiment, Full vs Original over the five seeds: 95% CI, paired t-test and
  Wilcoxon signed-rank p-values with BH over the five metrics, Cohen's dz (checked against the run's statistics);
- subset_robustness_summary.csv: Hit@10 and median rank of Full vs Original, and Hit@10 of Full vs each simplified
  description, by subset, with the union of each dimension and all queries; subset_delta_hit10_pivot.csv: Hit@10
  of Full minus Original by subset and dimension, with figures/subset_delta_heatmap.svg and
  figures/factor_contribution_by_subset.svg;
- factor_category_effects.csv: Hit@10 and median rank by target category for Full vs Original and Full vs each
  simplified description; factor_term_effects.csv: the same by weather, occasion and style term (terms with at
  least 20 observations);
- weather_bin_effects.csv: Hit@10 and median rank by temperature band: the leading temperature of the generated
  description with the cut-offs 15, 22 and 28 °C (the occasion label is left empty);
- qualitative_failure_cases.csv and qualitative_user_cases.csv: for each comparison (Original, No-Weather,
  No-Occasion or No-Style against Full), the 12 queries with the largest rank loss under Full, and the 12 with the
  largest rank gain among those Full ranks in the top 10; ties keep the order of the query rows;
- figures/figure_4_7_factor_contribution.svg from the run's table T07, and figures/: thesis Figures 4-8 to 4-13
  redrawn from this run (SVG);
- summary.md: the main numbers and the cross-checks with the run's own tables.

The subset rules: formal and casual keywords in the occasion fragment and the title, the median temperature split,
at least two style terms for a rich style, and the target's main category for clothing-led and accessory-led
queries. The category and term summaries are sorted by ΔHit@10 and then by the number of observations.

Usage:
    python src/analyses/supplementary/run_level_analyses.py --run-root RUN [--analyses-dir DIR | --out-dir DIR]
        [--polyvore-root PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from common.cli import stop
from common.stats import bh_adjust, format_decimal, format_signed
from common import run_layout
from analyses.svg import (GREY, POSITIVE, category_line_chart, grouped_vbar_chart, hbar_chart, heatmap_chart,
                  stacked_share_chart, vbar_chart)
from common import paths
from common.io import read_csv, read_json, write_csv, write_lines
from common.units import (CIR_METRICS, CP_METRICS, MAIN_METRICS, MAIN_VARIANTS, REPORTED_CIR_METRICS,
                          REPORTED_METRICS, SEEDS, SEEDS_TEXT, ALL_METRICS)

STEP = Path(__file__).stem  # the program's name in its stop messages

CONDITION_NAMES = {  # run directory prefix -> condition name in the manuscript
    "original": "Original",
    "context": "Full",
    "no_weather": "No-Weather",
    "no_occasion": "No-Occasion",
    "no_style": "No-Style",
}
CASES = (  # the cases of the manuscript appendix
    ("purse", "224499261", "Figure A1"),
    ("dress", "94771580", "Figure A2"),
    ("sunglasses", "200099867", "Figure A3"),
)
FORMAL_KEYWORDS = re.compile(r"\b(formal|office|business|work|professional|interview|meeting|wedding|party|"
                             r"cocktail|elegant|tailored|blazer|suit)\b")
CASUAL_KEYWORDS = re.compile(r"\b(casual|weekend|streetwear|street|relaxed|everyday|daily|chill|laid-back|"
                             r"lounge|vacation|travel)\b")
TEMP_PATTERN = re.compile(r"(-?\d+(?:\.\d+)?)\s*°?\s*([CFcf])")
CLOTHING = {"all body", "bottoms", "tops", "outerwear"}
ACCESSORY = {"bags", "shoes", "accessories", "hats", "jewellery", "scarves", "sunglasses"}
DIMENSIONS = (  # subset dimensions, in the order of the subset table
    ("Weather: Cold vs Warm", ("Cold", "Warm")),
    ("Occasion: Formal vs Casual", ("Formal", "Casual")),
    ("Style Richness: High vs Low", ("High style", "Low style")),
    ("Category: Clothing vs Accessory", ("Clothing-led", "Accessory-led")),
)
SUBSET_DISPLAY_LABELS = {"High style": "High style (≥2 terms)", "Low style": "Low style (≤1 term)"}
METRIC_PAIRS = (  # left, right, column of the subset table; ranks by the median, Hit@10 by the mean
    ("original", "context", "Hit@10"),
    ("original", "context", "Median Rank"),
    ("no_weather", "context", "Hit@10 (no_weather→full)"),
    ("no_occasion", "context", "Hit@10 (no_occasion→full)"),
    ("no_style", "context", "Hit@10 (no_style→full)"),
)
FACTORS = ("weather", "occasion", "style")
CASE_TYPES = (("orig_to_full", "original"), ("weather", "no_weather"), ("occasion", "no_occasion"),
              ("style", "no_style"))  # case types and the left condition; the right one is Full
TERM_MIN_N = 20  # terms with at least this many observations
ROBUSTNESS_COLUMNS = ["n", "label", "Hit@10_left", "Hit@10_right", "ΔHit@10", "Median Rank_left", "Median Rank_right",
                      "ΔMedian Rank", "Hit@10 (no_weather→full)_left", "Hit@10 (no_weather→full)_right",
                      "ΔHit@10 (no_weather→full)", "Hit@10 (no_occasion→full)_left", "Hit@10 (no_occasion→full)_right",
                      "ΔHit@10 (no_occasion→full)", "Hit@10 (no_style→full)_left", "Hit@10 (no_style→full)_right",
                      "ΔHit@10 (no_style→full)", "dimension"]  # subset_robustness_summary.csv
THESIS_FIGURE = {"weather": "4-11", "occasion": "4-12", "style": "4-13"}
WEATHER_BANDS = (("cold", 15.0), ("mild", 22.0), ("warm", 28.0))  # upper bounds (inclusive); above: hot
TEMPERATURE_PREFIX = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*°")
WEATHER_BIN_CASES = (("orig_to_full_weather", "original"), ("weather_factor", "no_weather"),
                     ("style_factor_weather", "no_style"))
FACTOR_COLORS = {"weather": "#C43C2B", "occasion": "#E67E22", "style": "#4E9A3D"}
CASE_LIST_SIZE = 12  # rows per comparison in the case lists
STAGE1_LABELS = {"auc": "AUC", "fitb_acc": "FITB Acc", "recall_at_10": "Recall@10",
                 "recall_at_30": "Recall@30", "recall_at_50": "Recall@50"}
CASE_COMPARISONS = {"orig_to_full": "Original -> Proposed", "weather": "No-weather -> Proposed",
                    "occasion": "No-occasion -> Proposed", "style": "No-style -> Proposed"}  # case-list labels
CASE_COLUMN = {"original": "orig", "context": "full", "no_weather": "no_weather", "no_occasion": "no_occasion",
               "no_style": "no_style"}  # case-list column suffix of each condition


def norm_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " | ".join(str(v).strip() for v in value if str(v).strip())
    return str(value).strip()


def norm_category(value: str) -> str:
    value = re.sub(r"[_/|,-]+", " ", str(value).strip().lower())
    return re.sub(r"\s+", " ", value).strip()


def celsius_in_text(text: str) -> float | None:
    match = TEMP_PATTERN.search(text or "")
    if not match:
        return None
    value = float(match.group(1))
    return (value - 32) * 5 / 9 if match.group(2).upper() == "F" else value


def load_rows(ablation: Path) -> dict[str, list[dict]]:
    rows = {}
    for prefix in CONDITION_NAMES:
        rows[prefix] = []
        for seed in SEEDS:
            path = ablation / run_layout.unit_name(prefix, seed) / run_layout.DETAIL_CIR_SUBSET
            for row in read_csv(path):
                row["seed"] = int(row["seed"])
                row["rank"] = int(row["rank"])
                row["hit@10"] = int(row["hit@10"])
                rows[prefix].append(row)
    return rows


def load_metrics(ablation: Path) -> dict[str, dict[str, list[float]]]:
    out = {}
    for prefix in CONDITION_NAMES:
        out[prefix] = {m: [] for m in ALL_METRICS}
        for seed in SEEDS:
            cp = read_csv(ablation / run_layout.unit_name(prefix, seed) / run_layout.RESULTS_CP_SUBSET)[0]
            cir = read_csv(ablation / run_layout.unit_name(prefix, seed) / run_layout.RESULTS_CIR_SUBSET)[0]
            for m in CP_METRICS:
                out[prefix][m].append(float(cp[m]))
            for m in CIR_METRICS:
                out[prefix][m].append(float(cir[m]))
    return out


def run_folder_source(run_root: Path) -> dict:
    run_root = run_root.resolve()
    if not run_root.is_dir():
        stop(STEP, f"run folder not found: {run_root}")
    state = run_layout.run_status(run_root) or "missing"
    if state != run_layout.PASSED:
        stop(STEP, f"{run_root}: RUN_STATUS is {state}, not PASSED. "
                   "Pass --run-root PATH for a completed run.")
    return {"run_id": run_root.name, "units": run_layout.ablation_units_dir(run_root),
            "tables": run_layout.ablation_summary(run_root),
            "main": run_root / run_layout.MAIN,
            "statistics": run_root / run_layout.STATISTICS,
            "label": f"the run folder `{run_root}`"}


def evaluate_subset(members: list, label: str, dimension: str, by_key: dict) -> dict:
    """The subset row of the five METRIC_PAIRS."""
    row = {"n": len(members), "label": label}
    for left, right, name in METRIC_PAIRS:
        if name == "Median Rank":
            lv = float(statistics.median(by_key[k][left][0] for k in members))
            rv = float(statistics.median(by_key[k][right][0] for k in members))
        else:
            lv = mean(by_key[k][left][1] for k in members)
            rv = mean(by_key[k][right][1] for k in members)
        row[f"{name}_left"], row[f"{name}_right"], row[f"Δ{name}"] = lv, rv, rv - lv
    row["dimension"] = dimension
    return row


def summarize_groups(groups: dict, by_key: dict, left: str, min_n: int = 1) -> list[dict]:
    """Per group: Full (right) vs `left`, sorted by ΔHit@10 and n, descending."""
    rows = []
    for name, members in groups.items():
        if len(members) < min_n:
            continue
        lh = mean(by_key[k][left][1] for k in members)
        rh = mean(by_key[k]["context"][1] for k in members)
        lr = float(statistics.median(by_key[k][left][0] for k in members))
        rr = float(statistics.median(by_key[k]["context"][0] for k in members))
        rows.append({"group": name, "n": len(members), "left_hit10": lh, "right_hit10": rh, "left_rank": lr,
                     "right_rank": rr, "delta_hit10": rh - lh, "delta_rank": rr - lr})
    # pandas sort_values is stable and groupby returns the groups sorted by key
    rows.sort(key=lambda r: str(r["group"]))
    rows.sort(key=lambda r: (-r["delta_hit10"], -r["n"]))
    return rows


# ---------------------------------------------------------------- main experiment statistics
# (main_statistical_rigor.csv)
RIGOR_METRICS = (("CP", "auc", "cp"), ("CP", "fitb_acc", "cp"), ("CIR", "recall_at_10", "cir"),
                 ("CIR", "recall_at_30", "cir"), ("CIR", "recall_at_50", "cir"))
RIGOR_COLUMNS = ["comparison", "task", "metric", "baseline_mean", "baseline_std", "proposed_mean", "proposed_std",
                 "mean_difference", "ci95_low", "ci95_high", "paired_t_p", "wilcoxon_p", "cohens_dz", "paired_seeds",
                 "n_seeds", "source_scope", "paired_t_p_bh", "wilcoxon_p_bh"]
STATISTICS_METRIC_NAMES = {column: m for m, column in zip(MAIN_METRICS, ALL_METRICS) if column in REPORTED_METRICS}


def fmt6(x) -> str:
    """Six decimals."""
    try:
        if x is None or math.isnan(float(x)):
            return ""
        return f"{float(x):.6f}"
    except Exception:
        return ""


def paired_seed_row(task: str, metric: str, baseline: dict, proposed: dict) -> dict:
    seeds = sorted(set(baseline) & set(proposed))
    b = [baseline[s] for s in seeds]
    p = [proposed[s] for s in seeds]
    diffs = [pp - bb for bb, pp in zip(b, p)]
    n = len(diffs)
    dmean = statistics.mean(diffs)
    dsd = statistics.stdev(diffs) if n >= 2 else 0.0
    dz = dmean / dsd if dsd else float("nan")
    pt = float(stats.ttest_rel(p, b).pvalue)
    try:
        pw = float(stats.wilcoxon(diffs, zero_method="wilcox").pvalue)
    except Exception:
        pw = float("nan")
    tcrit = float(stats.t.ppf(0.975, n - 1))
    se = dsd / (n ** 0.5) if n and dsd else 0.0
    return {
        "comparison": "Full contextual rewrite vs original description", "task": task, "metric": metric,
        "baseline_mean": fmt6(statistics.mean(b)), "baseline_std": fmt6(statistics.stdev(b)) if len(b) >= 2 else "",
        "proposed_mean": fmt6(statistics.mean(p)), "proposed_std": fmt6(statistics.stdev(p)) if len(p) >= 2 else "",
        "mean_difference": fmt6(dmean), "ci95_low": fmt6(dmean - tcrit * se), "ci95_high": fmt6(dmean + tcrit * se),
        "paired_t_p": fmt6(pt), "wilcoxon_p": fmt6(pw), "cohens_dz": fmt6(dz),
        "paired_seeds": ",".join(str(s) for s in seeds), "n_seeds": str(n),
        "source_scope": "this run's main per-seed results",
    }


def add_bh_column(rows: list[dict], pcol: str, outcol: str) -> None:
    """The Benjamini-Hochberg adjusted p-values of column pcol in column outcol (six decimals); an empty or NaN
    p-value is left out of the correction and gets ""."""
    vals = [(i, float(r[pcol]) if r[pcol] else float("nan")) for i, r in enumerate(rows)]
    vals = [(i, p) for i, p in vals if not math.isnan(p)]
    for r in rows:
        r[outcol] = ""
    for (i, _), adjusted in zip(vals, bh_adjust([p for _, p in vals])):
        rows[i][outcol] = fmt6(adjusted)


def pfmt(p: float | None) -> str:
    if p is None:
        return ""
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


@dataclass
class RunInputs:
    """What the analyses read: the run's query rows and per-seed metrics, the Polyvore categories and outfit titles,
    and the fragments and simplified descriptions of the data folder's W/O/S annotation."""
    source: dict  # run_folder_source()
    out: Path  # output folder
    rows: dict  # condition -> query rows of the five seeds
    metrics: dict  # condition -> metric -> the five per-seed values
    original: dict  # query (seed, set id, target) -> Original row
    full: dict  # query -> Full row
    keys: list  # the queries, sorted
    by_key: dict  # query -> condition -> (rank, hit@10)
    categories: dict  # category ID -> (fine, main category), normalized
    labels: dict  # category ID -> "name (group)", first occurrence of an ID
    fragments: dict  # set id -> title, weather, occasion, number of style terms, terms of each factor
    ablation_titles: dict  # set id -> simplified descriptions
    titles: dict  # Polyvore outfit titles


def read_category_labels(poly: Path) -> tuple[dict, dict]:
    """categories.csv: category ID -> (fine, main category), normalized, and category ID -> "name (group)"; the
    first occurrence of an ID."""
    categories = {}
    labels = {}  # "name (group)", first occurrence of an ID
    for record in (poly / paths.CATEGORIES).read_text(encoding="utf-8-sig").splitlines():
        parts = record.split(",")
        if len(parts) >= 3 and parts[0].strip():
            categories.setdefault(parts[0].strip(), (norm_category(parts[1]), norm_category(parts[2])))
            name, group = parts[1].strip(), parts[2].strip()
            labels.setdefault(parts[0].strip(), f"{name} ({group})" if group else name)
    return categories, labels


def read_fragments() -> tuple[dict, dict]:
    """The W/O/S annotation of the data folder: the fragments of each valid record, and the simplified descriptions
    of every record."""
    fragments = {}
    ablation_titles = {}
    for line in paths.wos_split_results().read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        ablation_titles[str(record.get("id", ""))] = record.get("title_ablation") or {}
        if record.get("valid") is not True:
            continue
        frag = record.get("fragments") or {}
        style = frag.get("style") or []
        fragments[str(record.get("id", ""))] = {
            "title": norm_text(record.get("title")),
            "weather": norm_text(frag.get("weather")),
            "occasion": norm_text(frag.get("occasion")),
            "style_terms": len([t for t in style if str(t).strip()]) if isinstance(style, list) else 0,
            "terms": {f: frag.get(f) if isinstance(frag.get(f), list) else [] for f in FACTORS},
        }
    return fragments, ablation_titles


def load_run_inputs(args: argparse.Namespace) -> RunInputs:
    """The inputs of a run that has PASSED and whose five conditions cover the same queries."""
    paths.require_data_dir("the run analyses")

    source = run_folder_source(args.run_root)
    ablation = source["units"]
    if not ablation.is_dir():
        stop(STEP, f"run results not found: {ablation}")
    out = run_layout.analysis_out_dir(args, run_layout.SUPPLEMENTARY, Path(__file__).stem)
    print(f"[SUPPLEMENTARY] analyzing {source['label'].replace('`', '')}")
    poly = paths.polyvore_root(args.polyvore_root)
    paths.require_polyvore(poly, (paths.CATEGORIES,))

    rows = load_rows(ablation)
    metrics = load_metrics(ablation)
    original = {(r["seed"], r["set_id"], r["target_item_id"]): r for r in rows["original"]}
    full = {(r["seed"], r["set_id"], r["target_item_id"]): r for r in rows["context"]}
    if set(original) != set(full):
        stop(STEP, "Original and Full rows cover different queries")
    keys = sorted(original)

    by_key = defaultdict(dict)  # query -> condition -> (rank, hit@10)
    for prefix in CONDITION_NAMES:
        for r in rows[prefix]:
            by_key[(r["seed"], r["set_id"], r["target_item_id"])][prefix] = (r["rank"], r["hit@10"])
    if set(by_key) != set(keys) or any(len(v) != len(CONDITION_NAMES) for v in by_key.values()):
        stop(STEP, "the five conditions cover different queries")

    categories, labels = read_category_labels(poly)
    fragments, ablation_titles = read_fragments()
    titles = read_json(poly / paths.OUTFIT_TITLES)
    return RunInputs(source, out, rows, metrics, original, full, keys, by_key, categories, labels, fragments,
                     ablation_titles, titles)


def original_title_text(titles: dict, set_id: str) -> str:
    """The Polyvore title of an outfit: its URL name and title."""
    value = titles.get(set_id, "")
    if isinstance(value, dict):
        parts = [norm_text(value.get("url_name", value.get("url", ""))), norm_text(value.get("title", ""))]
        return " ".join(p for p in parts if p).strip()
    return norm_text(value)


# ---------------------------------------------------------------- category deltas
def write_category_deltas(inputs: RunInputs) -> list[list]:
    """category_hit10_delta.csv; its rows, the largest delta first."""
    keys, original, full, categories, out = inputs.keys, inputs.original, inputs.full, inputs.categories, inputs.out
    by_category = defaultdict(lambda: {"o": [], "f": [], "seed": defaultdict(lambda: [[], []])})
    for key in keys:
        fg = original[key]["target_item_fg"]
        entry = by_category[fg]
        entry["o"].append(original[key]["hit@10"])
        entry["f"].append(full[key]["hit@10"])
        entry["seed"][key[0]][0].append(original[key]["hit@10"])
        entry["seed"][key[0]][1].append(full[key]["hit@10"])
    category_rows = []
    for fg, entry in by_category.items():
        delta = mean(entry["f"]) - mean(entry["o"])
        per_seed = [mean(entry["seed"][s][1]) - mean(entry["seed"][s][0]) for s in SEEDS]
        fine, major = categories.get(fg, ("", ""))
        category_rows.append([fg, fine, major, len(entry["o"]),
                              format_decimal(mean(entry["o"])), format_decimal(mean(entry["f"])),
                              format_signed(delta), *[format_signed(x) for x in per_seed]])
    category_rows.sort(key=lambda r: -float(r[6]))
    write_csv(out / "category_hit10_delta.csv",
              ["target_item_fg", "fine_category", "main_category", "observations", "original_hit10", "full_hit10",
               "delta_hit10", *[f"delta_seed{s}" for s in SEEDS]], category_rows)
    return category_rows


# ---------------------------------------------------------------- context subsets
def query_subsets(inputs: RunInputs) -> tuple[dict, float, list]:
    """The context of each query (temperature, formal or casual occasion, style terms, main category of the target),
    the median temperature, and the subsets as (name, rule, test of a query's context)."""
    keys, original, fragments, categories = inputs.keys, inputs.original, inputs.fragments, inputs.categories
    info = {}
    for key in keys:
        set_id = key[1]
        frag = fragments.get(set_id, {})
        temp = None
        for text in (frag.get("weather", ""), frag.get("title", ""), original_title_text(inputs.titles, set_id)):
            temp = celsius_in_text(text)
            if temp is not None:
                break
        occasion_text = (frag.get("occasion", "") + " " + frag.get("title", "")).lower()
        info[key] = {
            "temp": temp,
            "formal": bool(FORMAL_KEYWORDS.search(occasion_text)),
            "casual": bool(CASUAL_KEYWORDS.search(occasion_text)),
            "style_terms": frag.get("style_terms", 0),
            "major": categories.get(original[key]["target_item_fg"], ("", ""))[1],
        }
    temps = [v["temp"] for v in info.values() if v["temp"] is not None]
    threshold = statistics.median(temps)
    subsets = [
        ("Cold", f"temperature <= {threshold:.2f} °C", lambda v: v["temp"] is not None and v["temp"] <= threshold),
        ("Warm", f"temperature > {threshold:.2f} °C", lambda v: v["temp"] is not None and v["temp"] > threshold),
        ("Formal", "formal keyword in occasion or title", lambda v: v["formal"]),
        ("Casual", "casual keyword in occasion or title", lambda v: v["casual"]),
        ("High style", ">= 2 style terms", lambda v: v["style_terms"] >= 2),
        ("Low style", "<= 1 style term", lambda v: v["style_terms"] <= 1),
        ("Clothing-led", "target in all body, bottoms, tops or outerwear", lambda v: v["major"] in CLOTHING),
        ("Accessory-led", "target in bags, shoes, accessories, hats, jewellery, scarves or sunglasses",
         lambda v: v["major"] in ACCESSORY),
        ("All", "all fair-subset queries", lambda v: True),
    ]
    return info, threshold, subsets


def write_context_subsets(inputs: RunInputs, info: dict, subsets: list) -> list[list]:
    """context_subset_hit10.csv; its rows."""
    keys, original, full, out = inputs.keys, inputs.original, inputs.full, inputs.out
    subset_rows = []
    for name, rule, test in subsets:
        members = [k for k in keys if test(info[k])]
        o = mean(original[k]["hit@10"] for k in members)
        f = mean(full[k]["hit@10"] for k in members)
        subset_rows.append([name, rule, len(members), format_decimal(o), format_decimal(f), format_signed(f - o)])
    write_csv(out / "context_subset_hit10.csv",
              ["subset", "rule", "observations", "original_hit10", "full_hit10", "delta_hit10"], subset_rows)
    return subset_rows


# ---------------------------------------------------------------- subset table and Figures 4-9, 4-10
def write_subset_table(inputs: RunInputs, info: dict, subsets: list) -> tuple[list[dict], list[dict], list[str]]:
    """subset_robustness_summary.csv and thesis Figures 4-9 and 4-10; the table rows, the plotted rows and their
    tick labels."""
    keys, by_key, out, source = inputs.keys, inputs.by_key, inputs.out, inputs.source
    tests = {name: test for name, _, test in subsets}
    robustness_rows = []
    for dimension, names in DIMENSIONS:
        union = set()
        for name in names:
            members = [k for k in keys if tests[name](info[k])]
            union.update(members)
            robustness_rows.append(evaluate_subset(members, SUBSET_DISPLAY_LABELS.get(name, name), dimension, by_key))
        robustness_rows.append(evaluate_subset([k for k in keys if k in union], "All (union)", dimension, by_key))
    robustness_rows.append(evaluate_subset(keys, "Full dataset", "Overall", by_key))
    write_csv(out / "subset_robustness_summary.csv", ROBUSTNESS_COLUMNS,
              [[r[c] if isinstance(r[c], (int, str)) else repr(r[c]) for c in ROBUSTNESS_COLUMNS]
               for r in robustness_rows])
    plotted = [r for r in robustness_rows if r["dimension"] != "Overall" and r["label"] != "All (union)"]
    tick_labels = [f"{r['label'].split(' (')[0]}\n(n={r['n']})" for r in plotted]
    grouped_vbar_chart(out / "figures" / "figure_4_9_subset_hit10.svg",
                       "Hit@10 by context subset: Original vs Full (thesis Figure 4-9)", tick_labels,
                       [("Original", [r["Hit@10_left"] for r in plotted], GREY),
                        ("Full (context-aware)", [r["Hit@10_right"] for r in plotted], POSITIVE)],
                       "Hit@10", breaks=(2, 4, 6), subtitle=f"Run {source['run_id']}, fair subset, five seeds pooled")
    vbar_chart(out / "figures" / "figure_4_10_median_rank_improvement.svg",
               "Median rank improvement, Original to Full, by subset (thesis Figure 4-10)", tick_labels,
               [0.0 - r["ΔMedian Rank"] for r in plotted], "Rank improvement (rank positions)", breaks=(2, 4, 6),
               subtitle=f"Run {source['run_id']}; improvement = median rank of Original minus median rank of Full")
    return robustness_rows, plotted, tick_labels


# ---------------------------------------------------------------- subset pivot and figures F03, F04
def write_subset_pivot(inputs: RunInputs, robustness_rows: list[dict], plotted: list[dict],
                       tick_labels: list[str]) -> None:
    """subset_delta_hit10_pivot.csv, with the heatmap F03 and the chart F04 of the factor contributions."""
    out, source = inputs.out, inputs.source
    pivot_labels = sorted({r["label"] for r in robustness_rows if r["label"] != "All (union)"})
    pivot_dims = sorted({r["dimension"] for r in robustness_rows})
    pivot = {(r["dimension"], r["label"]): r["ΔHit@10"] for r in robustness_rows if r["label"] != "All (union)"}
    write_csv(out / "subset_delta_hit10_pivot.csv", ["dimension", *pivot_labels],
              [[d, *[repr(pivot[(d, l)]) if (d, l) in pivot else "" for l in pivot_labels]] for d in pivot_dims])
    heat_dims = [d for d, _ in DIMENSIONS]
    heat_labels = [SUBSET_DISPLAY_LABELS.get(n, n) for _, names in DIMENSIONS for n in names]
    heatmap_chart(out / "figures" / "subset_delta_heatmap.svg",
                  "ΔHit@10 across subsets and dimensions", heat_dims, heat_labels,
                  [[pivot.get((d, l)) for l in heat_labels] for d in heat_dims], -0.05, 0.05,
                  colorbar_label="ΔHit@10 (Full − Original)",
                  subtitle=f"Run {source['run_id']}; colour scale -0.05 to +0.05")
    category_line_chart(out / "figures" / "factor_contribution_by_subset.svg",
                        "Factor contribution by subset", tick_labels,
                        [("Weather removed", [r["ΔHit@10 (no_weather→full)"] for r in plotted], "#C0392B"),
                         ("Occasion removed", [r["ΔHit@10 (no_occasion→full)"] for r in plotted], "#E67E22"),
                         ("Style removed", [r["ΔHit@10 (no_style→full)"] for r in plotted], "#8E44AD")],
                        "ΔHit@10 (Full − without the factor)", breaks=(2, 4, 6),
                        subtitle=f"Run {source['run_id']}; positive: removing the factor hurts in this subset")


# ---------------------------------------------------------------- temperature bands
def leading_temperature(generated: dict, set_id: str) -> float | None:
    """The leading temperature (°C) of an outfit's generated description."""
    value = generated.get(set_id, "")
    match = TEMPERATURE_PREFIX.match(value.get("title", "") if isinstance(value, dict) else str(value))
    return float(match.group(1)) if match else None


def temperature_band(generated: dict, set_id: str) -> str:
    """The band of WEATHER_BANDS of the leading temperature; "hot" above them, "unknown" without a temperature."""
    t = leading_temperature(generated, set_id)
    if t is None:
        return "unknown"
    return next((name for name, upper in WEATHER_BANDS if t <= upper), "hot")


def write_weather_bands(inputs: RunInputs, generated: dict) -> list[list]:
    """weather_bin_effects.csv; its rows."""
    keys, by_key, out = inputs.keys, inputs.by_key, inputs.out
    band_members = defaultdict(list)
    for key in keys:
        band_members[temperature_band(generated, key[1])].append(key)
    band_rows = []
    for case_type, left in WEATHER_BIN_CASES:
        for r in summarize_groups(band_members, by_key, left):
            band_rows.append([r["group"], r["n"], repr(r["left_hit10"]), repr(r["right_hit10"]), repr(r["left_rank"]),
                              repr(r["right_rank"]), repr(r["delta_hit10"]), repr(r["delta_rank"]), case_type, ""])
    write_csv(out / "weather_bin_effects.csv",
              ["weather_bin", "n", "left_hit10", "right_hit10", "left_rank", "right_rank", "delta_hit10", "delta_rank",
               "case_type", "occasion_label"], band_rows)
    return band_rows


# ---------------------------------------------------------------- case lists
def case_list_header() -> list[str]:
    """The columns of the case lists (RANK_CHANGE takes the name of the list)."""
    case_header = ["query_key", "seed", "set_id", "target_item_id", "target_item_fg"]
    for prefix in MAIN_VARIANTS:
        c = CASE_COLUMN[prefix]
        case_header += [f"rank_{c}", f"hit@10_{c}", f"top10_ids_{c}", f"top10_ids_list_{c}"]
    case_header += ["title_full_text", "title_no_weather_text", "title_no_occasion_text", "title_no_style_text",
                    "temp_c", "weather_bin", "occasion_label", "RANK_CHANGE", "comparison", "case_type"]
    for prefix in ("no_weather", "no_occasion", "no_style"):
        c = CASE_COLUMN[prefix]
        case_header += [f"rank_{c}", f"hit@10_{c}", f"top10_ids_{c}", f"top10_ids_list_{c}"]
    return case_header


def case_list(inputs: RunInputs, generated: dict, case_header: list[str], change_name: str) -> list[list]:
    """rank_loss, or rank_gain with Full in the top 10: 12 queries per comparison."""
    rows, fragments, ablation_titles = inputs.rows, inputs.fragments, inputs.ablation_titles
    detail = {prefix: {(r["seed"], r["set_id"], r["target_item_id"]): r for r in rows[prefix]}
              for prefix in CONDITION_NAMES}
    order = [(r["seed"], r["set_id"], r["target_item_id"]) for r in rows["context"]]
    out_rows = []
    for case_type, left in CASE_TYPES:
        candidates = []
        for key in order:
            lr, fr = detail[left][key]["rank"], detail["context"][key]["rank"]
            if change_name == "rank_gain" and fr > 10:
                continue
            candidates.append((fr - lr if change_name == "rank_loss" else lr - fr, key))
        for change, key in sorted(candidates, key=lambda c: -c[0])[:CASE_LIST_SIZE]:
            seed, set_id, target = key
            cells = {"query_key": f"{seed}||{set_id}||{target}", "seed": seed, "set_id": set_id,
                     "target_item_id": target, "target_item_fg": detail["context"][key]["target_item_fg"],
                     "title_full_text": fragments.get(set_id, {}).get("title", ""),
                     **{f"title_{a}_text": ablation_titles.get(set_id, {}).get(a, "")
                        for a in ("no_weather", "no_occasion", "no_style")},
                     "temp_c": leading_temperature(generated, set_id),
                     "weather_bin": temperature_band(generated, set_id), "occasion_label": "",
                     "RANK_CHANGE": change, "comparison": CASE_COMPARISONS[case_type], "case_type": case_type}
            for prefix in (left, "context"):
                r, c = detail[prefix][key], CASE_COLUMN[prefix]
                cells.update({f"rank_{c}": r["rank"], f"hit@10_{c}": r["hit@10"], f"top10_ids_{c}": r["top10_ids"],
                              f"top10_ids_list_{c}": str(json.loads(r["top10_ids"]))})
            out_rows.append([cells.get(h, "") for h in case_header])
    return out_rows


def write_case_lists(inputs: RunInputs, generated: dict) -> tuple[dict, int]:
    """qualitative_failure_cases.csv and qualitative_user_cases.csv; the lists and the column of the rank change."""
    out = inputs.out
    case_header = case_list_header()
    case_lists = {}
    for name, change_name in (("qualitative_failure_cases.csv", "rank_loss"),
                              ("qualitative_user_cases.csv", "rank_gain")):
        case_lists[change_name] = case_list(inputs, generated, case_header, change_name)
        write_csv(out / name, [change_name if h == "RANK_CHANGE" else h for h in case_header], case_lists[change_name])
    return case_lists, case_header.index("RANK_CHANGE")


# ---------------------------------------------------------------- thesis Figure 4-7 from the run's table T07
def factor_share(r: dict, factor: str) -> float | None:
    return float(r[f"{factor}_ratio"]) if r[f"{factor}_ratio"] else None


def draw_factor_shares(inputs: RunInputs) -> None:
    """Thesis Figure 4-7, if the run has its table of the factors' shares of the performance drop."""
    source, out = inputs.source, inputs.out
    shares_path = source["tables"] / run_layout.FACTOR_LOSS_SHARES
    shares = read_csv(shares_path) if shares_path.is_file() else []
    if shares:
        stacked_share_chart(out / "figures" / "figure_4_7_factor_contribution.svg",
                            "Relative contribution of each factor (thesis Figure 4-7)",
                            [f"[{r['Task']}] {r['Metric']}" for r in shares],
                            [(f.capitalize(), [factor_share(r, f) for r in shares], FACTOR_COLORS[f]) for f in FACTORS],
                            subtitle=f"Run {source['run_id']}; share of the total performance drop after removing a "
                                     f"factor",
                            note="Not defined where removing weather or occasion does not lower the metric "
                                 "(table T07).")


# ---------------------------------------------------------------- category and term effects
def write_category_effects(inputs: RunInputs) -> dict:
    """factor_category_effects.csv; case type -> the category rows of Full vs the case type's other condition."""
    keys, original, by_key, labels, out = inputs.keys, inputs.original, inputs.by_key, inputs.labels, inputs.out
    category_members = defaultdict(list)
    for key in keys:
        category_members[original[key]["target_item_fg"]].append(key)
    category_effects = {}
    effect_csv = []
    for case_type, left in CASE_TYPES:
        summary_rows = summarize_groups(category_members, by_key, left)
        category_effects[case_type] = summary_rows
        for r in summary_rows:
            effect_csv.append([case_type, f"Full - {CONDITION_NAMES[left]}", r["group"],
                               labels.get(r["group"], r["group"]),
                               r["n"], format_decimal(r["left_hit10"], 6), format_decimal(r["right_hit10"], 6),
                               format_signed(r["delta_hit10"], 6),
                               format_decimal(r["left_rank"], 1), format_decimal(r["right_rank"], 1),
                               format_signed(r["delta_rank"], 1)])
    write_csv(out / "factor_category_effects.csv",
              ["case_type", "comparison", "target_item_fg", "category", "observations", "left_hit10", "full_hit10",
               "delta_hit10", "left_median_rank", "full_median_rank", "delta_median_rank"], effect_csv)
    return category_effects


def write_term_effects(inputs: RunInputs) -> dict:
    """factor_term_effects.csv; (factor, other condition) -> (rows of the terms with at least TERM_MIN_N
    observations, number of distinct terms)."""
    keys, fragments, by_key, out = inputs.keys, inputs.fragments, inputs.by_key, inputs.out
    term_effects = {}
    term_csv = []
    for factor in FACTORS:
        groups = defaultdict(list)  # one entry per listed term, empty terms dropped
        for key in keys:
            for term in fragments.get(key[1], {}).get("terms", {}).get(factor, []):
                if term is not None and str(term).strip():
                    groups[term].append(key)
        for left in ("original", f"no_{factor}"):
            summary_rows = summarize_groups(groups, by_key, left, TERM_MIN_N)
            term_effects[(factor, left)] = (summary_rows, len(groups))
            for position, r in enumerate(summary_rows, 1):
                term_csv.append([factor, f"Full - {CONDITION_NAMES[left]}", position, r["group"], r["n"],
                                 format_decimal(r["left_hit10"], 6), format_decimal(r["right_hit10"], 6),
                                 format_signed(r["delta_hit10"], 6),
                                 format_decimal(r["left_rank"], 1), format_decimal(r["right_rank"], 1),
                                 format_signed(r["delta_rank"], 1)])
    write_csv(out / "factor_term_effects.csv",
              ["factor", "comparison", "position", "term", "observations", "left_hit10", "full_hit10", "delta_hit10",
               "left_median_rank", "full_median_rank", "delta_median_rank"], term_csv)
    return term_effects


def draw_category_chart(inputs: RunInputs, category_effects: dict, name: str, case_type: str, title: str,
                        xlabel: str) -> None:
    """The eight categories of the largest ΔHit@10 of a case type."""
    out, labels, source = inputs.out, inputs.labels, inputs.source
    shown = category_effects[case_type][:8]  # the top 8 categories
    hbar_chart(out / "figures" / name, title, [labels.get(r["group"], r["group"]) for r in shown],
               [r["delta_hit10"] for r in shown], xlabel,
               subtitle=f"Run {source['run_id']}, fair subset, five seeds pooled; target categories")


def draw_effect_figures(inputs: RunInputs, category_effects: dict, term_effects: dict) -> None:
    """Thesis Figures 4-8 and 4-11 to 4-13 (a: categories; b, c: terms)."""
    out, source = inputs.out, inputs.source
    draw_category_chart(inputs, category_effects, "figure_4_8_category_original_to_full.svg", "orig_to_full",
                        "Hit@10 change by target category (thesis Figure 4-8)", "ΔHit@10 (Full − Original)")
    for factor in FACTORS:
        no = f"No-{factor.capitalize()}"
        figure = THESIS_FIGURE[factor]
        draw_category_chart(inputs, category_effects, f"figure_{figure.replace('-', '_')}a_{factor}_categories.svg",
                            factor, f"Categories most sensitive to {factor} information (thesis Figure {figure} (a))",
                            f"ΔHit@10 (Full − {no})")
        for left, part, title in (("original", "b",
                                   f"{factor.capitalize()} terms improved by the context-aware description"),
                                  (f"no_{factor}", "c", f"{factor.capitalize()} term contribution")):
            summary_rows, total = term_effects[(factor, left)]
            shown = summary_rows[:8]
            hbar_chart(out / "figures" / f"figure_{figure.replace('-', '_')}{part}_{factor}_terms_"
                       f"{'original' if left == 'original' else 'no_' + factor}_to_full.svg",
                       f"{title} (thesis Figure {figure} ({part}))", [str(r["group"]) for r in shown],
                       [r["delta_hit10"] for r in shown], f"ΔHit@10 (Full − {CONDITION_NAMES[left]})",
                       subtitle=f"Run {source['run_id']}; top 8 of {len(summary_rows)} terms with at least "
                                f"{TERM_MIN_N} observations ({total} distinct terms)")


# ---------------------------------------------------------------- cases
def write_case_ranks(inputs: RunInputs) -> tuple[list[list], list[str]]:
    """case_ranks.csv; its rows and the cases missing from the run's fair subset."""
    rows, categories, out = inputs.rows, inputs.categories, inputs.out
    case_rows = []
    absent_cases = []
    for name, set_id, figure in CASES:
        for prefix, label in CONDITION_NAMES.items():
            picked = sorted((r for r in rows[prefix] if r["set_id"] == set_id), key=lambda r: r["seed"])
            if not picked:
                # the fair subset is rebuilt from the data's own factor split, so a manuscript case can drop out
                if name not in absent_cases:
                    absent_cases.append(name)
                case_rows.append([name, figure, set_id, "", "", label, "not in this run's fair subset",
                                  *[""] * len(SEEDS)])
                continue
            if len(picked) != len(SEEDS):
                stop(STEP, f"case {name} ({set_id}) has {len(picked)} rows for {label}")
            fg = picked[0]["target_item_fg"]
            case_rows.append([name, figure, set_id, picked[0]["target_item_id"], categories.get(fg, ("", ""))[0],
                              label, format_decimal(mean(r["rank"] for r in picked), 1), *[r["rank"] for r in picked]])
    write_csv(out / "case_ranks.csv",
              ["case", "manuscript_figure", "set_id", "target_item_id", "fine_category", "condition", "mean_rank",
               *[f"rank_seed{s}" for s in SEEDS]], case_rows)
    return case_rows, absent_cases


# ---------------------------------------------------------------- factor effects and BH family
def write_factor_effects(inputs: RunInputs) -> tuple[dict, dict, dict, dict]:
    """fair_subset_factor_effects.csv and fair_subset_bh_family_sensitivity.csv; (condition, metric) -> (signed mean
    difference, p), the raw p of Full vs Original, and its BH over the five reported and over all eight metrics."""
    metrics, out = inputs.metrics, inputs.out
    effect_rows = []
    effects = {}
    raw_p = {}
    for prefix in ("original", "no_weather", "no_occasion", "no_style"):
        for m in ALL_METRICS:
            diff = [a - b for a, b in zip(metrics["context"][m], metrics[prefix][m])]
            p = float(stats.ttest_rel(metrics["context"][m], metrics[prefix][m]).pvalue)
            effects[(prefix, m)] = (format_signed(mean(diff)), p)
            if prefix == "original":
                raw_p[m] = p
            effect_rows.append([f"Full - {CONDITION_NAMES[prefix]}", m, format_signed(mean(diff)),
                                sum(1 for d in diff if d > 0), f"{p:.6g}"])
    write_csv(out / "fair_subset_factor_effects.csv",
              ["comparison", "metric", "mean_difference", "seeds_positive", "paired_t_p_two_sided"], effect_rows)

    bh5 = dict(zip(REPORTED_METRICS, bh_adjust([raw_p[m] for m in REPORTED_METRICS])))
    bh8 = dict(zip(ALL_METRICS, bh_adjust([raw_p[m] for m in ALL_METRICS])))
    write_csv(out / "fair_subset_bh_family_sensitivity.csv",
              ["metric", "raw_p", "bh_p_reported_5_metrics", "bh_p_all_8_metrics"],
              [[m, f"{raw_p[m]:.6g}", f"{bh5[m]:.6g}" if m in bh5 else "", f"{bh8[m]:.6g}"] for m in ALL_METRICS])
    return effects, raw_p, bh5, bh8


# ---------------------------------------------------------------- fair subset, Full vs Original at full precision
def write_stage1_detail(inputs: RunInputs) -> dict:
    """stage1_cp_seed_detail.csv and stage1_cir_seed_detail.csv; metric -> (Original mean, SD, Full mean, SD, mean
    difference, p, dz)."""
    metrics, out = inputs.metrics, inputs.out
    stage1 = {}
    for task, names_, file_name in (("CP", CP_METRICS, "stage1_cp_seed_detail.csv"),
                                    ("CIR", REPORTED_CIR_METRICS, "stage1_cir_seed_detail.csv")):
        detail_rows = []
        for m in names_:
            x, y = np.array(metrics["original"][m], dtype=float), np.array(metrics["context"][m], dtype=float)
            diff = y - x
            p = float(stats.ttest_rel(y, x).pvalue)
            sd = diff.std(ddof=1)
            dz = float(diff.mean() / sd) if sd != 0 else float("nan")
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            stage1[m] = (float(x.mean()), float(x.std(ddof=1)), float(y.mean()), float(y.std(ddof=1)),
                         float(diff.mean()), p, dz)
            detail_rows.append([task, STAGE1_LABELS[m], *[repr(v) for v in stage1[m][:6]], star, repr(dz),
                                SEEDS_TEXT])
        write_csv(out / file_name, ["Task", "Metric", "Baseline_mean", "Baseline_std", "Proposed_mean",
                                    "Proposed_std", "Delta_mean", "p_raw", "signif", "cohens_dz", "paired_seeds"],
                  detail_rows)
    return stage1


# ---------------------------------------------------------------- main experiment: CI, t-test, Wilcoxon, dz
def write_main_statistics(inputs: RunInputs) -> tuple[list[dict], dict, bool]:
    """main_statistical_rigor.csv; its rows, the run's statistics table (empty if it is missing), and whether the
    two agree."""
    source, out = inputs.source, inputs.out
    main_results = {}
    for variant in MAIN_VARIANTS:
        for seed in SEEDS:
            for task in ("cp", "cir"):
                evaluation = source["main"] / run_layout.unit_name(variant, seed) / run_layout.EVALUATION
                row = read_csv(evaluation / (run_layout.RESULTS_CP if task == "cp" else run_layout.RESULTS_CIR))[0]
                main_results.setdefault(variant, {}).setdefault(seed, {}).update(
                    {k: float(v) for k, v in row.items() if k in ALL_METRICS})
    rigor_rows = [paired_seed_row(task, metric, {s: main_results["original"][s][metric] for s in SEEDS},
                                  {s: main_results["context"][s][metric] for s in SEEDS})
                  for task, metric, _ in RIGOR_METRICS]
    add_bh_column(rigor_rows, "paired_t_p", "paired_t_p_bh")
    add_bh_column(rigor_rows, "wilcoxon_p", "wilcoxon_p_bh")
    write_csv(out / "main_statistical_rigor.csv", RIGOR_COLUMNS, [[r[c] for c in RIGOR_COLUMNS] for r in rigor_rows])
    run_stats = {r["metric"]: r for r in read_csv(source["statistics"] / run_layout.MAIN_PAIRED_BH_8METRICS)} \
        if (source["statistics"] / run_layout.MAIN_PAIRED_BH_8METRICS).is_file() else {}
    rigor_same = bool(run_stats) and all(
        fmt6(float(run_stats[STATISTICS_METRIC_NAMES[r["metric"]]][key])) == r[col]
        for r in rigor_rows for key, col in (("original_mean", "baseline_mean"), ("context_mean", "proposed_mean"),
                                             ("delta_mean", "mean_difference"), ("ci95_low", "ci95_low"),
                                             ("ci95_high", "ci95_high"), ("p_value", "paired_t_p"),
                                             ("cohen_dz", "cohens_dz")))
    return rigor_rows, run_stats, rigor_same


# ---------------------------------------------------------------- cross-checks and summary
def same_p(value: str, computed: float) -> bool:
    return (value == "< .001" and computed < 0.001) or (value != "< .001" and f"{computed:.4f}" == value)


def cross_checks(inputs: RunInputs, bh5: dict, stage1: dict, effects: dict) -> tuple:
    """The run's tables T02 (CONTEXT_SIGNIFICANCE_TESTS), T03 and T04 (CP_ORIGINAL_VS_CONTEXT, CIR_ORIGINAL_VS_CONTEXT)
    against the values computed here: (label, table value, BH p) of the BH p-values of T03 and T04 and whether they
    agree, whether each row of T03 and T04 agrees with the full-precision detail, whether each row of T02 agrees, and
    whether T02 has rows and all agree."""
    summary_dir = inputs.source["tables"]
    table_bh = {}
    for table in (run_layout.CP_ORIGINAL_VS_CONTEXT, run_layout.CIR_ORIGINAL_VS_CONTEXT):
        path = summary_dir / table
        if path.is_file():
            for r in read_csv(path):
                table_bh[r["Metric"]] = r["BH-adjusted p"]
    names = {"AUC": "auc", "FITB Acc": "fitb_acc", "Recall@10": "recall_at_10", "Recall@30": "recall_at_30",
             "Recall@50": "recall_at_50"}

    bh_matches = [(label, value, bh5[names[label]]) for label, value in table_bh.items() if label in names]
    stage1_same = []
    for table in (run_layout.CP_ORIGINAL_VS_CONTEXT, run_layout.CIR_ORIGINAL_VS_CONTEXT):
        path = summary_dir / table
        for r in (read_csv(path) if path.is_file() else []):
            if r["Metric"] in names:
                bm, bs, pm, ps, d, p, dz = stage1[names[r["Metric"]]]
                stage1_same.append(r["Original (mean±std)"] == f"{bm:.4f} ± {bs:.4f}"
                                   and r["Context-aware (mean±std)"] == f"{pm:.4f} ± {ps:.4f}"
                                   and r["Δ"] == f"{d:+.4f}" and r["Cohen’s dz"] == f"{dz:.3f}"
                                   and same_p(r["Raw p"], p))
    bh_ok = all(same_p(value, computed) for _, value, computed in bh_matches)
    comparisons = {"Original description": "original", "Simplified w/o weather": "no_weather",
                   "Simplified w/o occasion": "no_occasion", "Simplified w/o style": "no_style"}
    significance_same = []
    significance_path = summary_dir / run_layout.CONTEXT_SIGNIFICANCE_TESTS
    if significance_path.is_file():
        for r in read_csv(significance_path):
            prefix = comparisons.get(r["Comparison"].split(" vs ", 1)[-1])
            if prefix is not None and r["Metric"] in names:
                difference, p = effects[(prefix, names[r["Metric"]])]
                significance_same.append(difference == r["Mean difference"] and same_p(r["p-value"], p))
    significance_ok = bool(significance_same) and all(significance_same)
    return bh_matches, bh_ok, stage1_same, significance_same, significance_ok


def summary_subset_sections(inputs: RunInputs, category_rows: list[list], subset_rows: list[list],
                            robustness_rows: list[dict], band_rows: list[list]) -> list[str]:
    """summary.md from its title to the temperature bands."""
    source = inputs.source
    best = category_rows[0]
    subset_lines = []
    for r in robustness_rows:
        subset_lines.append(
            f"| {r['label']}{' (' + r['dimension'].split(':')[0] + ')' if r['label'] == 'All (union)' else ''} "
            f"| {r['n']} | {r['Median Rank_left']:.1f} → {r['Median Rank_right']:.1f} "
            f"| {format_signed(0.0 - r['ΔMedian Rank'], 1)} "
            f"| {format_signed(r['ΔHit@10 (no_weather→full)'])} | {format_signed(r['ΔHit@10 (no_occasion→full)'])} "
            f"| {format_signed(r['ΔHit@10 (no_style→full)'])} |")
    return [
        f"# Analyses of run `{source['run_id']}`",
        "",
        f"Source: {source['label']}.",
        "",
        "Computed by `src/analyses/supplementary/run_level_analyses.py` from the run's saved fair-subset outputs "
        "(query-level rows",
        "and per-seed metrics) and the main experiment's results. No model was loaded and nothing was re-run.",
        "These analyses come after the 35 training units and change none of the run's results.",
        "",
        "## Hit@10 by target category",
        "",
        "| Category | Observations | Full − Original |",
        "|---|---:|---:|",
        *[f"| {r[1]} ({r[2]}) | {r[3]} | {r[6]} |" for r in category_rows],
        "",
        f"Largest gain: {best[1]} ({best[6]}). Categories with a decline: "
        + (", ".join(f"{r[1]} ({r[6]})" for r in category_rows if float(r[6]) < 0) or "none") + ".",
        "",
        "## Hit@10 by context subset",
        "",
        "| Subset | Rule | Observations | Full − Original |",
        "|---|---|---:|---:|",
        *[f"| {r[0]} | {r[1]} | {r[2]} | {r[5]} |" for r in subset_rows],
        "",
        "## Subsets: median rank and factor contributions (thesis Figures 4-9 and 4-10)",
        "",
        "Median rank improvement = median rank of Original minus median rank of Full (positive: the target",
        "moves up). The last three columns are Hit@10 of Full minus Hit@10 of the simplified description.",
        "Full table: `subset_robustness_summary.csv`.",
        "",
        "| Subset | Observations | Median rank, Original → Full | Improvement | No-Weather → Full | "
        "No-Occasion → Full | No-Style → Full |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *subset_lines,
        "",
        "The pivot of ΔHit@10 by subset and dimension (`subset_delta_hit10_pivot.csv`) and the figures F03 and F04 are",
        "in `figures/`.",
        "",
        "## Temperature bands",
        "",
        "Bands of the leading temperature of the generated description: cold ≤ 15 °C < mild ≤ 22 °C < warm ≤ 28 °C",
        "< hot (`weather_bin_effects.csv`).",
        "",
        "| Band | Observations | Full − Original | Full − No-Weather | Full − No-Style |",
        "|---|---:|---:|---:|---:|",
        *[f"| {b} | {next(r[1] for r in band_rows if r[0] == b)} | "
          + " | ".join(format_signed(float(next(r[6] for r in band_rows if r[0] == b and r[8] == ct)), 4)
                       for ct, _ in WEATHER_BIN_CASES) + " |"
          for b in ("cold", "mild", "warm", "hot") if any(r[0] == b for r in band_rows)],
    ]


def summary_effect_sections(inputs: RunInputs, case_lists: dict, change_at: int, category_effects: dict,
                            term_effects: dict, case_rows: list[list], absent_cases: list[str]) -> list[str]:
    """summary.md from the rank losses and gains to the case ranks."""
    labels = inputs.labels
    effect_by = {(ct, r["group"]): r for ct, rs in category_effects.items() for r in rs}
    category_lines = []
    for r in category_effects["orig_to_full"]:
        cells = [format_signed(effect_by[(case_type, r["group"])]["delta_hit10"], 3) for case_type, _ in CASE_TYPES]
        category_lines.append(f"| {labels.get(r['group'], r['group'])} | {r['n']} | " + " | ".join(cells) + " |")
    term_lines = []
    for factor in FACTORS:
        for left in ("original", f"no_{factor}"):
            summary_rows, total = term_effects[(factor, left)]
            part = "b" if left == "original" else "c"
            term_lines += [
                "",
                f"**{factor.capitalize()} terms, Full − {CONDITION_NAMES[left]} "
                f"(thesis Figure {THESIS_FIGURE[factor]} ({part}))**: "
                f"{len(summary_rows)} of {total} distinct terms have at least {TERM_MIN_N} observations.",
                "",
                "| Rank | Term | ΔHit@10 | Observations |",
                "|---:|---|---:|---:|",
                *[f"| {i} | {r['group']} | {format_signed(r['delta_hit10'], 3)} | {r['n']} |"
                  for i, r in enumerate(summary_rows[:8], 1)],
            ]
    lines = [
        "",
        "## Largest rank losses and gains",
        "",
        "`qualitative_failure_cases.csv` and `qualitative_user_cases.csv`: for each comparison the 12 queries with the",
        "largest rank loss under Full, and the 12 with the largest rank gain among those Full ranks in the top 10.",
        "",
        "| Comparison | Losses: largest, 12th | Gains: largest, 12th |",
        "|---|---|---|",
        *[f"| {CASE_COMPARISONS[ct]} | "
          + " | ".join(
              f"{[r[change_at] for r in case_lists[ch] if r[change_at + 2] == ct][0]}, "
              f"{[r[change_at] for r in case_lists[ch] if r[change_at + 2] == ct][-1]}"
              for ch in ("rank_loss", "rank_gain")) + " |"
          for ct, _ in CASE_TYPES],
        "",
        "## Category effects of each factor (thesis Figures 4-8 and 4-11 (a) to 4-13 (a))",
        "",
        "ΔHit@10 of Full minus the other condition.",
        "",
        "| Category | Observations | Full − Original | Full − No-Weather | Full − No-Occasion | Full − No-Style |",
        "|---|---:|---:|---:|---:|---:|",
        *category_lines,
        "",
        "## Term effects of each factor (thesis Figures 4-11 (b, c) to 4-13 (b, c))",
        "",
        "Terms are the weather, occasion and style fragments of each outfit; terms with fewer than 20",
        "observations are left out. The eight largest effects; all terms: `factor_term_effects.csv`.",
        *term_lines,
        "",
        "## Case ranks (five-seed mean)",
        "",
        "| Case | Original | Full | No-Weather | No-Occasion | No-Style |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, set_id, figure in CASES:
        by_label = {r[5]: r[6] for r in case_rows if r[0] == name}
        lines.append(f"| {name} ({figure}, set {set_id}) | {by_label['Original']} | {by_label['Full']} | "
                     f"{by_label['No-Weather']} | {by_label['No-Occasion']} | {by_label['No-Style']} |")
    if absent_cases:
        lines += ["", "Not in this run's fair subset (the subset is rebuilt from the run's own factor split): "
                      f"{', '.join(absent_cases)}."]
    return lines


def summary_test_sections(rigor_rows: list[dict], raw_p: dict, bh5: dict, bh8: dict) -> list[str]:
    """summary.md: the main experiment with Wilcoxon tests and the BH family."""
    return [
        "",
        "## Main experiment with Wilcoxon tests",
        "",
        "Full vs Original over the five seeds of the main experiment (`main_statistical_rigor.csv`). BH is applied",
        "over these five tests.",
        "",
        "| Metric | Original | Full | Difference (95% CI) | Paired t p | Wilcoxon p | dz |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[f"| {r['task']} {r['metric']} | {r['baseline_mean']} | {r['proposed_mean']} | {r['mean_difference']} "
          f"[{r['ci95_low']}, {r['ci95_high']}] | {r['paired_t_p']} | {r['wilcoxon_p']} | {r['cohens_dz']} |"
          for r in rigor_rows],
        "",
        "With five seeds the exact two-sided Wilcoxon signed-rank test cannot go below 0.0625 (all five",
        "differences of the same sign), so it never reaches 0.05.",
        "",
        "## Benjamini-Hochberg family (retrospective sensitivity analysis)",
        "",
        "Full vs Original on the fair subset. The manuscript corrects over the five reported metrics.",
        "",
        "| Metric | Raw p | BH, 5 reported metrics | BH, all 8 metrics |",
        "|---|---:|---:|---:|",
        *[f"| {m} | {pfmt(raw_p[m])} | {pfmt(bh5.get(m))} | {pfmt(bh8[m])} |" for m in ALL_METRICS],
    ]


def summary_cross_checks(inputs: RunInputs, checks: tuple, threshold: float, run_stats: dict,
                         rigor_same: bool) -> list[str]:
    """summary.md: the cross-checks (checks: what cross_checks returns)."""
    bh_matches, bh_ok, stage1_same, significance_same, significance_ok = checks
    rows, metrics = inputs.rows, inputs.metrics
    overall_o = mean(r["hit@10"] for r in rows["original"])
    overall_f = mean(r["hit@10"] for r in rows["context"])
    recall_o = mean(metrics["original"]["recall_at_10"])
    recall_f = mean(metrics["context"]["recall_at_10"])
    return [
        "",
        "## Cross-checks",
        "",
        f"- Overall Hit@10 from the query-level rows equals the mean per-seed Recall@10: "
        f"Original {overall_o:.6f} vs {recall_o:.6f}; Full {overall_f:.6f} vs {recall_f:.6f} "
        f"({'match' if abs(overall_o - recall_o) < 1e-9 and abs(overall_f - recall_f) < 1e-9 else 'MISMATCH'}).",
        f"- BH over the five reported metrics equals the run's tables T03/T04: "
        f"{'yes' if bh_ok and bh_matches else 'NO'}.",
        f"- `stage1_cp_seed_detail.csv` and `stage1_cir_seed_detail.csv` agree with the run's T03/T04 at their printed "
        f"precision: {'yes' if stage1_same and all(stage1_same) else 'NO'} ({sum(stage1_same)} of {len(stage1_same)} "
        f"metrics).",
        f"- Mean differences and p-values of the four comparisons equal the run's table T02 "
        f"({len(significance_same)} rows): {'yes' if significance_ok else 'NO'}.",
        f"- Median temperature threshold: {threshold:.2f} °C.",
        f"- The means, differences, CIs, paired t p-values and dz of `main_statistical_rigor.csv` equal the run's "
        f"statistics table main_paired_bh_8metrics.csv: "
        f"{'yes' if rigor_same else 'NO' if run_stats else 'not checked (table missing)'}.",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run_layout.add_analysis_options(parser, run_required=True)
    parser.add_argument("--polyvore-root", default=None)
    args = parser.parse_args()
    inputs = load_run_inputs(args)

    category_rows = write_category_deltas(inputs)
    info, threshold, subsets = query_subsets(inputs)
    subset_rows = write_context_subsets(inputs, info, subsets)
    robustness_rows, plotted, tick_labels = write_subset_table(inputs, info, subsets)
    write_subset_pivot(inputs, robustness_rows, plotted, tick_labels)
    generated = read_json(paths.generated_titles())
    band_rows = write_weather_bands(inputs, generated)
    case_lists, change_at = write_case_lists(inputs, generated)
    draw_factor_shares(inputs)
    category_effects = write_category_effects(inputs)
    term_effects = write_term_effects(inputs)
    draw_effect_figures(inputs, category_effects, term_effects)
    case_rows, absent_cases = write_case_ranks(inputs)
    effects, raw_p, bh5, bh8 = write_factor_effects(inputs)
    stage1 = write_stage1_detail(inputs)
    rigor_rows, run_stats, rigor_same = write_main_statistics(inputs)

    lines = (summary_subset_sections(inputs, category_rows, subset_rows, robustness_rows, band_rows)
             + summary_effect_sections(inputs, case_lists, change_at, category_effects, term_effects, case_rows,
                                       absent_cases)
             + summary_test_sections(rigor_rows, raw_p, bh5, bh8)
             + summary_cross_checks(inputs, cross_checks(inputs, bh5, stage1, effects), threshold, run_stats,
                                    rigor_same))
    write_lines(inputs.out / "summary.md", lines)
    print(f"[SUPPLEMENTARY] run analyses written to {inputs.out}")


if __name__ == "__main__":
    main()
