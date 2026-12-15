#!/usr/bin/env python3
"""Manuscript values that come from the input data of a run (its data folder, TORS_DATA_DIR) rather than from the
35 training units.

Writes, under --out-dir:

- table1_dataset_scope.csv: split sizes, CP / FITB / CIR evaluation scope;
- table2_text_fields.csv: missing values and lengths of the original text (url_name + title) and of the generated
  descriptions;
- table5_proxy_values.csv: distribution of the CLO, MET and temperature reference values;
- table5_target_clues.csv: the target-clue audit of the CIR query-target pairs (category words and target-item tokens
  in the descriptions), with the fine-category label of a category ID listed twice in categories.csv taken from its
  first occurrence and from its last occurrence;
- summary.md.

Tables 8 and 9 come from the extension analyses of a run (src/analyses/extensions/two_tower.py, counterfactual.py).

Usage:
    python src/analyses/supplementary/paper_value_checks.py --run-root RUN [--analyses-dir DIR | --out-dir DIR]
        [--polyvore-root PATH]
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from statistics import mean, median

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from analyses.shared import data_and_polyvore, load_temperatures
from analyses.secondary import target_clue as clue_rule  # the target-clue rule
from common.stats import format_decimal
from common import run_layout
from common import paths  # noqa: E402
from common.io import read_csv, read_json, write_csv, write_lines  # noqa: E402

WORD = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)?")
TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?")
# Target-clue audit: the six counts (the rule is the one of secondary/target_clue.py, imported as clue_rule).
CLUE_METRICS = (
    ("audited_unique_main_cir_queries", "CIR query-target pairs"),
    ("generated_fine_category_lexical_match", "fine-category match in the generated description"),
    ("generated_any_category_lexical_match", "fine- or main-category match in the generated description"),
    ("generated_target_item_distinctive_token_overlap", "target-item token overlap, generated description"),
    ("generated_target_item_distinctive_bigram_overlap", "target-item bigram overlap, generated description"),
    ("original_target_item_distinctive_token_overlap", "target-item token overlap, original text"),
)


def text_stats(texts: list[str]) -> list:
    words = [len(WORD.findall(t)) for t in texts]
    tokens = [len(TOKEN.findall(t)) for t in texts]
    n = len(texts)
    empty = sum(1 for w in words if w == 0)
    short = sum(1 for w in words if w <= 3)
    return [n, empty, f"{100 * empty / n:.2f}", format_decimal(mean(words), 2),
            format_decimal(float(median(words)), 2), max(words),
            format_decimal(mean(tokens), 2), f"{100 * short / n:.2f}"]


def generated_description(generated: dict, set_id: str) -> str:
    """The generated description of an outfit (the title of its record); a set id without one raises KeyError."""
    value = generated[set_id]
    return str(value.get("title", "") if isinstance(value, dict) else value).strip()


def target_clue_counts(pairs: list[tuple[str, str, str]], labels: dict, generated: dict, titles: dict,
                       item_meta: dict) -> list[int]:
    """The six target-clue counts, with the given fine-category label of each category ID."""
    counts = [0] * len(CLUE_METRICS)
    for set_id, item_id, fg in pairs:
        fine, major = labels.get(fg, ("", ""))
        gen, orig = generated_description(generated, set_id), clue_rule.original_text(titles, set_id)
        meta = item_meta.get(item_id, {})
        toks = clue_rule.distinctive_tokens(meta, fine, major)
        bigrams = clue_rule.distinctive_bigrams(meta, fine, major)
        gen_words, orig_words = set(clue_rule.words(gen)), set(clue_rule.words(orig))
        gen_phrase = " ".join(clue_rule.words(gen))
        gf, gm = clue_rule.category_match(gen, fine, major)
        hits = (True, gf, gf or gm, any(t in gen_words for t in toks), any(b in gen_phrase for b in bigrams),
                any(t in orig_words for t in toks))
        counts = [c + int(h) for c, h in zip(counts, hits)]
    return counts


def write_dataset_scope(disjoint: Path, or_rows: list[dict], generated: dict, titles: dict, out: Path) -> list[list]:
    """table1_dataset_scope.csv (Table 1): split sizes and the CP, FITB and CIR evaluation scope."""
    sizes = {s: len(read_json(disjoint / f"{s}.json")) for s in ("train", "valid", "test")}
    compat = [line.split() for line in (disjoint / paths.COMPATIBILITY_TEST).read_text(encoding="utf-8").splitlines()
              if line.strip()]
    fitb = read_json(disjoint / paths.FITB_TEST)
    scope = [
        ["train outfits", sizes["train"]], ["validation outfits", sizes["valid"]], ["test outfits", sizes["test"]],
        ["all outfits", sum(sizes.values())],
        ["generated descriptions", len(generated)],
        ["CP test pairs", len(compat)],
        ["CP positive pairs", sum(1 for c in compat if c[0] == "1")],
        ["CP negative pairs", sum(1 for c in compat if c[0] == "0")],
        ["FITB questions", len(fitb)],
        ["CIR evaluable queries", len(or_rows)],
        ["CIR excluded queries (no 3,000-item pool)", len(fitb) - len(or_rows)],
        ["CIR target fine-grained categories", len({r["target_item_fg"] for r in or_rows})],
        ["original text records", len(titles)],
    ]
    write_csv(out / "table1_dataset_scope.csv", ["quantity", "value"], scope)
    return scope


def write_text_fields(generated: dict, titles: dict, out: Path) -> None:
    """table2_text_fields.csv (Table 2): missing values and lengths of the original text (url_name + title) and of the
    generated descriptions."""
    ids = sorted(generated, key=lambda x: int(x) if x.isdigit() else x)
    header = ["text", "n", "missing", "missing_percent", "mean_words", "median_words", "max_words", "mean_tokens",
              "at_most_3_words_percent"]
    write_csv(out / "table2_text_fields.csv", header, [
        ["original (url_name + title)", *text_stats([clue_rule.original_text(titles, s) for s in ids])],
        ["generated description", *text_stats([generated_description(generated, s) for s in ids])],
    ])


def distribution_row(name: str, values: np.ndarray, digits: int) -> list:
    """A row of table5_proxy_values.csv: n, median, quartiles, 5th and 95th percentiles and maximum."""
    q = np.percentile(values, [5, 25, 50, 75, 95])
    return [name, len(values), format_decimal(q[2], digits), format_decimal(q[1], digits),
            format_decimal(q[3], digits), format_decimal(q[0], digits),
            format_decimal(q[4], digits), format_decimal(float(values.max()), digits)]


def write_proxy_values(out: Path) -> dict:
    """table5_proxy_values.csv (Table 5): the distribution of the CLO, MET and temperature reference values; the
    counts of their extreme values."""
    records = [r for _, r in load_temperatures().values()]
    clo = np.array([float(r["total_clo"]) for r in records])
    met = np.array([float(r["met_value"]) for r in records])
    tsub = np.array([float(r["TSUB_target_C"]) for r in records])
    write_csv(out / run_layout.TABLE5_PROXY_VALUES,
              ["variable", "n", "median", "q1", "q3", "p5", "p95", "max"],
              [distribution_row("CLO", clo, 2), distribution_row("MET", met, 2),
               distribution_row("temperature reference (°C)", tsub, 1)])
    return {
        "CLO > 4": int((clo > 4).sum()),
        "MET = 1.0": int((met == 1.0).sum()),
        "MET > 10": int((met > 10).sum()),
        "temperature < 0 °C": int((tsub < 0).sum()),
        "temperature < -20 °C": int((tsub < -20).sum()),
    }


def category_labels_by_occurrence(poly: Path) -> tuple[dict, dict, set]:
    """category ID -> (fine label, main label) of its first and of its last line in categories.csv, and the IDs listed
    more than once."""
    first_labels, last_labels, seen_ids = {}, {}, []
    with (poly / paths.CATEGORIES).open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if row and row[0].strip():
                label = (row[1].strip().lower() if len(row) > 1 else "", row[2].strip().lower() if len(row) > 2 else "")
                first_labels.setdefault(row[0].strip(), label)
                last_labels[row[0].strip()] = label
                seen_ids.append(row[0].strip())
    return first_labels, last_labels, {i for i in seen_ids if seen_ids.count(i) > 1}


def write_target_clues(poly: Path, or_rows: list[dict], generated: dict, titles: dict,
                       out: Path) -> tuple[set, set, list[list]]:
    """table5_target_clues.csv (Table 5): the target-clue counts of the CIR query-target pairs; the category IDs listed
    more than once, those of them with different labels, and the rows of the file."""
    # categories.csv lists some category IDs more than once with different labels: the counts are given with the
    # first occurrence and with the last one (the secondary analyses' target-clue step keeps the last one).
    first_labels, last_labels, duplicated = category_labels_by_occurrence(poly)
    relabelled = {i for i in duplicated if first_labels[i] != last_labels[i]}
    pairs = list({(r["set_id"], r["target_item_id"]): (r["set_id"], r["target_item_id"], r["target_item_fg"])
                  for r in or_rows}.values())
    item_meta = read_json(poly / paths.ITEM_METADATA)
    first_counts = target_clue_counts(pairs, first_labels, generated, titles, item_meta)
    last_counts = target_clue_counts(pairs, last_labels, generated, titles, item_meta)
    n_pairs = first_counts[0]
    clue_rows = []
    for (metric, label), first, last in zip(CLUE_METRICS, first_counts, last_counts):
        clue_rows.append([metric, label, first, f"{100 * first / n_pairs:.2f}", last, f"{100 * last / n_pairs:.2f}"])
    write_csv(out / run_layout.TABLE5_TARGET_CLUES,
              ["metric", "description", "count_first_occurrence", "percent_first_occurrence", "count_last_occurrence",
               "percent_last_occurrence"], clue_rows)
    return duplicated, relabelled, clue_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--polyvore-root", default=None)
    run_layout.add_analysis_options(parser)
    args = parser.parse_args()
    out = run_layout.analysis_out_dir(args, run_layout.SUPPLEMENTARY, Path(__file__).stem)
    poly = data_and_polyvore(args.polyvore_root, "the manuscript value checks")

    or_rows = read_csv(paths.SPLIT_IDS / run_layout.OR_IDS)
    generated = read_json(paths.generated_titles())
    titles = read_json(poly / paths.OUTFIT_TITLES)
    scope = write_dataset_scope(poly / paths.DISJOINT, or_rows, generated, titles, out)
    write_text_fields(generated, titles, out)
    counts = write_proxy_values(out)
    duplicated, relabelled, clue_rows = write_target_clues(poly, or_rows, generated, titles, out)

    lines = [
        "# Manuscript values recomputed from the input data",
        "",
        "Computed by `src/analyses/supplementary/paper_value_checks.py` from the data folder of the run and the "
        "Polyvore files; these",
        "values do not come from the 35 training units. Tables 6 and 7 come from the run's tables, Tables 8 and 9",
        "from its extension analyses (`extensions/two_tower/`, `extensions/counterfactual/`).",
        "",
        "## Table 1",
        "",
        *[f"- {q}: {v}" for q, v in scope],
        "",
        "## Table 2",
        "",
        "See `table2_text_fields.csv` (missing values, mean / median / max words, mean tokens).",
        "",
        "## Table 5, target clues",
        "",
        f"`categories.csv` lists {len(duplicated)} category IDs more than once, {len(relabelled)} of them with "
        f"different",
        "labels; the counts are given with the label of the first occurrence and with that of the last one (the",
        "secondary analyses' target-clue step, `secondary/target_clue/`, keeps the last one).",
        "",
        "| Metric | First occurrence | Last occurrence |",
        "|---|---:|---:|",
        *[f"| {r[1]} | {r[2]} ({r[3]}%) | {r[4]} ({r[5]}%) |" for r in clue_rows[1:]],
        "",
        "## Table 5, proxy values",
        "",
        "See `table5_proxy_values.csv`. Counts: " + "; ".join(f"{k}: {v}" for k, v in counts.items()) + ".",
    ]
    write_lines(out / "summary.md", lines)
    print(f"[SUPPLEMENTARY] manuscript value checks written to {out}")


if __name__ == "__main__":
    main()
