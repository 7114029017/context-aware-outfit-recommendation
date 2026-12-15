#!/usr/bin/env python3
"""Case figures of the manuscript appendix (Figures A1-A3) drawn from a run's fair-subset results.

The figures show, for one (set, target) case, the target item and the top-5 items retrieved under Original,
No-Weather, No-Occasion, No-Style and Full, with the target's rank and a green box on a hit; the seed shown is the one
whose Full rank is closest to the five-seed mean Full rank (the lowest seed on ties). A top row shows the query outfit
with the target boxed. The panels are drawn with Pillow.

The script also draws the color-shift case of thesis Figure 4-14 (set 174710752, query color gray): the query outfit,
then the top-5 items under Original and under Full, each labeled with its dominant image color; green boxes the query
color, red the case's most frequent wrong color, gold the target. The seed shown is the representative row (the
largest color problem under Original, then the best Original rank); the colors come from color_analysis.py.

It also draws two counterfactual examples (figures F34a and F34b): from the seed-1 results of the counterfactual
analysis (counterfactual.py, in counterfactual/ next to --out-dir) the review sheet is rebuilt, and the pair with the
largest rank change and the pair with the smallest one are shown (query outfit, then the top 5 for the context-aware
and the counterfactual description).

The figures contain Polyvore product photos: they are written only outside the repository or into a Git-ignored
folder (runs/, _external/), never committed or redistributed. The panel contents (item IDs, ranks and colors) are also
written to case_figures_manifest.csv, color_case_figure_manifest.csv and counterfactual_figure_manifest.csv, which
contain no images.

Usage:
    python src/analyses/extensions/case_figures.py --run-root RUN --out-dir RUN/extensions/case_figures
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from analyses.extensions import color_analysis as color  # noqa: E402
from analyses.shared import font, passed_run, safe_out_dir  # noqa: E402
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_csv, write_csv  # noqa: E402
from common.units import SEEDS  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

CASES = (  # manuscript Figures A1-A3
    ("A1", "purse", "224499261"),
    ("A2", "dress", "94771580"),
    ("A3", "sunglasses", "200099867"),
)
CONDITIONS = (  # run directory prefix, label, header color
    ("original", "Original (Baseline)", (85, 85, 85)),
    ("no_weather", "No-Weather (ablation)", (192, 57, 43)),
    ("no_occasion", "No-Occasion (ablation)", (230, 126, 34)),
    ("no_style", "No-Style (ablation)", (142, 68, 173)),
    ("context", "Full (Proposed)", (33, 102, 172)),
)
COLOR_CASE = ("4-14", "gray", "174710752")  # thesis Figure 4-14
TOPK = 5
TILE = 150
GAP = 8
HEADER = 30
GREEN, BLACK, GREY = (39, 174, 96), (17, 17, 17), (204, 204, 204)
QUERY_COLOR, WRONG_COLOR, TARGET = (46, 139, 87), (192, 57, 43), (212, 172, 13)  # borders of the color case
CF_SEED = 1  # the counterfactual results of the seed-1 model
CF_BLUE, CF_ORANGE, CF_RED = (31, 119, 180), (242, 142, 43), (214, 39, 40)  # colors of the counterfactual figures
REVIEW_COLUMNS = ["pair_id", "set_id", "factor", "direction", "target_group", "target_main_category",
                  "target_fine_category", "baseline_factor_level", "counterfactual_factor_level",
                  "context_aware_description", "counterfactual_description", "counterfactual_replacement_terms",
                  "preserved_non_target_factor_core", "rewrite_basis", "target_item_id", "target_item_title",
                  "partial_item_titles", "context_aware_rank", "counterfactual_rank",
                  "rank_delta_counterfactual_minus_context", "context_aware_hit10", "counterfactual_hit10",
                  "top1_changed", "top5_jaccard_overlap", "context_aware_top5_ids", "counterfactual_top5_ids",
                  "target_factor_reasonable_change", "non_target_factors_preserved", "visual_content_stable",
                  "retrieval_change_explainable", "drift_level", "review_note"]  # the review sheet


def tile(image_root: Path, item_id: str, border: tuple, width: int) -> Image.Image:
    canvas = Image.new("RGB", (TILE, TILE), "white")
    path = image_root / f"{item_id}.jpg"
    if path.is_file():
        img = Image.open(path).convert("RGB")
        img.thumbnail((TILE - 12, TILE - 12), Image.Resampling.LANCZOS)
        canvas.paste(img, ((TILE - img.width) // 2, (TILE - img.height) // 2))
    else:
        ImageDraw.Draw(canvas).text((TILE // 2 - 12, TILE // 2 - 6), "N/A", fill=(153, 153, 153), font=font(12))
    ImageDraw.Draw(canvas).rectangle([0, 0, TILE - 1, TILE - 1], outline=border, width=width)
    return canvas


def draw_case(fig_id: str, name: str, set_id: str, target: str, category: str, outfit: list[str], seed: int,
              rows: dict, means: dict, image_root: Path) -> Image.Image:
    cols = max(TOPK, len(outfit))
    width = GAP + cols * (TILE + GAP)
    bands = 2 + 1 + len(CONDITIONS)  # title, outfit, target, results
    height = HEADER + bands * (HEADER + TILE + GAP) - TILE + 20
    fig = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(fig)
    y = 6
    draw.text((GAP, y), f"Figure {fig_id} ({name})  |  set {set_id}  |  {category}  |  seed {seed}", fill=BLACK,
              font=font(15, True))
    y += HEADER

    def header(text: str, color: tuple) -> None:
        nonlocal y
        draw.text((GAP, y + 6), text, fill=color, font=font(13, True))
        y += HEADER

    header("Query outfit (target boxed)", (51, 51, 51))
    for i, item in enumerate(outfit):
        fig.paste(tile(image_root, item, BLACK if item == target else GREY, 4 if item == target else 1),
                  (GAP + i * (TILE + GAP), y))
    y += TILE + GAP
    header(f"Query target  —  {category}", (51, 51, 51))
    fig.paste(tile(image_root, target, BLACK, 4), (GAP + (TOPK // 2) * (TILE + GAP), y))
    y += TILE + GAP
    for prefix, label, color in CONDITIONS:
        row = rows[prefix]
        header(f"{label}   (rank = {row['rank']}; five-seed mean {means[prefix]:.1f})", color)
        for i, item in enumerate(json.loads(row["top10_ids"])[:TOPK]):
            hit = str(item) == target
            t = tile(image_root, str(item), GREEN if hit else GREY, 6 if hit else 1)
            d = ImageDraw.Draw(t)
            d.rectangle([4, 4, 30, 20], fill="white")
            d.text((6, 5), f"#{i + 1}", fill=(68, 68, 68), font=font(11))
            if hit:
                d.text((TILE - 46, TILE - 22), "✓ Hit", fill=GREEN, font=font(12, True))
            fig.paste(t, (GAP + i * (TILE + GAP), y))
        y += TILE + GAP
    return fig


def color_case_rows(case_rows: dict, set_id: str, original_text: str, full_text: str) -> dict:
    """For one case: per-seed color analysis, representative seed and wrong-color modes."""
    colors_o, colors_f = color.extract_query_colors(original_text), color.extract_query_colors(full_text)
    if len(colors_o) != 1 or colors_o != colors_f:
        stop(STEP, f"set {set_id}: query colors {colors_o} / {colors_f} are not one shared color")
    per_seed = []
    for seed in SEEDS:
        o, f = case_rows[(set_id, "original", seed)], case_rows[(set_id, "context", seed)]
        row = {"query_color_original": colors_o[0], "query_color_full": colors_o[0],
               "target_item_id": o["target_item_id"],
               "top10_ids_list_original": color.parse_top_ids(o["top10_ids"]),
               "top10_ids_list_full": color.parse_top_ids(f["top10_ids"])}
        result = {"seed": seed, "rank_original": int(o["rank"]), "rank_full": int(f["rank"]), **row}
        for variant in ("original", "full"):
            result.update(color.analyze_variant_row(row, variant).to_dict())
        per_seed.append(result)
    # sort by alt_advantage_original (descending) and rank_original; the first row of the case is shown
    rep = sorted(per_seed, key=lambda r: (-r["alt_advantage_original"], r["rank_original"]))[0]
    return {"query_color": colors_o[0], "rows": per_seed, "rep": rep,
            "wrong_original": color.safe_mode_non_none([r["wrong_color_original"] for r in per_seed]),
            "wrong_full": color.safe_mode_non_none([r["wrong_color_full"] for r in per_seed])}


def draw_color_case(fig_id: str, set_id: str, target: str, category: str, outfit: list[str], case: dict,
                    original_text: str, full_text: str, image_root: Path) -> Image.Image:
    rep = case["rep"]
    cols = max(TOPK, len(outfit), 3)
    label_h = 18
    title = (f"Figure {fig_id} (color shift)  |  set {set_id}  |  target {target}  |  {category}  |  "
             f"query color {case['query_color']}  |  seed {rep['seed']}")
    width = max(GAP + cols * (TILE + GAP), int(font(14, True).getlength(title)) + 2 * GAP)
    wrapped = [textwrap.wrap(f"{name} query: {text}", width=max(60, width // 8)) for name, text in
               (("Original", original_text), ("Full", full_text))]
    text_h = 18 * sum(len(w) for w in wrapped) + 8
    height = HEADER + text_h + 3 * (HEADER + TILE + label_h + GAP) + 12
    fig = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(fig)
    draw.text((GAP, 6), title, fill=BLACK, font=font(14, True))
    y = HEADER
    for lines in wrapped:
        for line in lines:
            draw.text((GAP, y), line, fill=(51, 51, 51), font=font(12))
            y += 18
    y += 8

    def band(title: str, color_rgb: tuple, items: list, labels: list, borders: list) -> None:
        nonlocal y
        draw.text((GAP, y + 6), title, fill=color_rgb, font=font(13, True))
        y += HEADER
        for i, (item, label, border) in enumerate(zip(items, labels, borders)):
            x = GAP + i * (TILE + GAP)
            fig.paste(tile(image_root, item, border, 1 if border == GREY else 5), (x, y))
            draw.text((x + 4, y + TILE + 2), label, fill=(68, 68, 68), font=font(11))
        y += TILE + label_h + GAP

    band("Full outfit (gold: target slot)", (51, 51, 51), outfit,
         ["TARGET SLOT" if item == target else f"Item {i + 1}" for i, item in enumerate(outfit)],
         [TARGET if item == target else GREY for item in outfit])
    for variant, title, rgb, rank in (("original", "Original retrieval", (68, 68, 68), rep["rank_original"]),
                                      ("full", "Full retrieval", (33, 102, 172), rep["rank_full"])):
        items = [str(i) for i in rep[f"top10_ids_list_{variant}"][:TOPK]]
        colors = list(rep[f"topk_colors_{variant}"])[:TOPK]
        wrong = case[f"wrong_{variant}"]
        borders = [TARGET if item == target else QUERY_COLOR if c == case["query_color"] else
                   WRONG_COLOR if c == wrong else GREY for item, c in zip(items, colors)]
        band(f"{title}   (correct answer rank #{rank}; green: {case['query_color']}, red: {wrong})", rgb, items,
             [f"#{i + 1}  {c}" for i, c in enumerate(colors)], borders)
    return fig


def split_ids(value: str) -> list[str]:
    return [x.strip() for x in str(value).split("|") if x.strip()]


def counterfactual_review(pairs: list[dict], cases: list[dict]) -> list[dict]:
    """The review sheet of the counterfactual pairs (the manual columns stay empty)."""
    by = {(c["pair_id"], c["condition"]): c for c in cases}
    rows = []
    for pair in pairs:
        pid = pair["pair_id"]
        b, c = by[(pid, "context_aware")], by[(pid, "counterfactual")]
        b_top5, c_top5 = split_ids(b["top5_ids"]), split_ids(c["top5_ids"])
        overlap = len(set(b_top5) & set(c_top5)) / max(1, len(set(b_top5) | set(c_top5)))
        row = {k: pair.get(k, "") for k in REVIEW_COLUMNS}
        row.update({
            "context_aware_rank": int(b["rank"]), "counterfactual_rank": int(c["rank"]),
            "rank_delta_counterfactual_minus_context": int(c["rank"]) - int(b["rank"]),
            "context_aware_hit10": int(b["hit@10"]), "counterfactual_hit10": int(c["hit@10"]),
            "top1_changed": int(str(b["top1_id"]) != str(c["top1_id"])), "top5_jaccard_overlap": round(overlap, 4),
            "context_aware_top5_ids": b["top5_ids"], "counterfactual_top5_ids": c["top5_ids"],
            "target_factor_reasonable_change": "", "non_target_factors_preserved": "", "visual_content_stable": "",
            "retrieval_change_explainable": "", "drift_level": "", "review_note": "",
        })
        rows.append(row)
    return rows


def select_figure_pairs(review: list[dict]) -> tuple[dict, dict]:
    """The pair with the largest absolute rank change (then top-1 changed), and the smallest one (then the largest
    top-5 overlap), each in a stable sort as pandas does."""
    def rank_delta(r):
        return abs(int(r["rank_delta_counterfactual_minus_context"]))
    large = sorted(review, key=lambda r: (-rank_delta(r), -int(r["top1_changed"])))[0]
    small = [r for r in sorted(review, key=lambda r: (rank_delta(r), -float(r["top5_jaccard_overlap"])))
             if r["pair_id"] != large["pair_id"]][0]
    return large, small


def draw_counterfactual(fig_id: str, panel: str, row: dict, pair: dict, image_root: Path) -> Image.Image:
    """One counterfactual figure, drawn with Pillow."""
    partial = split_ids(pair["partial_item_ids"])
    response = "larger retrieval response" if panel == "A" else "limited retrieval response"
    lines = [
        (f"Figure {fig_id}  |  Example {panel}: {pair['factor']} / {pair['direction']} ({response})  |  seed {CF_SEED}",
         font(15, True), BLACK),
        (f"{pair['target_group']}; target={pair['target_main_category']} / {pair['target_fine_category']}", font(12),
         BLACK),
        (f"context-aware rank #{row['context_aware_rank']}; counterfactual rank #{row['counterfactual_rank']}; "
         f"top-5 overlap {float(row['top5_jaccard_overlap']):.2f}", font(12), BLACK),
    ]
    width = max(GAP + 6 * (TILE + GAP) + 40, max(int(f.getlength(t)) for t, f, _ in lines) + 2 * GAP)
    descriptions = {name: textwrap.wrap(pair[key], width=max(60, width // 8))[:2]
                    for name, key in (("context", "context_aware_description"),
                                      ("counterfactual", "counterfactual_description"))}
    height = 3 * 20 + 16 + 3 * (HEADER + TILE + 20 + GAP) + sum(18 * len(v) for v in descriptions.values()) + 20
    fig = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(fig)
    y = 6
    for text, f, color_rgb in lines:
        draw.text((GAP, y), text, fill=color_rgb, font=f)
        y += 20
    y += 16

    def band(title, title_rgb, items, labels, border, desc=()):
        nonlocal y
        draw.text((GAP, y + 6), title, fill=title_rgb, font=font(13, True))
        y += HEADER
        for line in desc:
            draw.text((GAP, y), line, fill=title_rgb, font=font(12))
            y += 18
        for i, (item, label) in enumerate(zip(items, labels)):
            x = GAP + i * (TILE + GAP)
            b = border[i] if isinstance(border, list) else border
            fig.paste(tile(image_root, item, b, 4), (x, y))
            draw.text((x + 4, y + TILE + 2), label, fill=(68, 68, 68), font=font(11))
        y += TILE + 20 + GAP

    band("Query outfit", BLACK, partial + [pair["target_item_id"]],
         [f"Item {i + 1}" for i in range(len(partial))] + ["Target"], [CF_BLUE] * len(partial) + [CF_RED])
    band("Context-aware", CF_BLUE, split_ids(row["context_aware_top5_ids"])[:5], [f"Top-{i + 1}" for i in range(5)],
         CF_BLUE, descriptions["context"])
    band("Counterfactual", CF_ORANGE, split_ids(row["counterfactual_top5_ids"])[:5], [f"Top-{i + 1}" for i in range(5)],
         CF_ORANGE, descriptions["counterfactual"])
    return fig


def outfit_items_and_labels(polyvore: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    """The item IDs of every test outfit, and the label "fine (main)" of every category ID (its first occurrence in
    categories.csv)."""
    test = {str(o["set_id"]): [str(i["item_id"]) for i in o["items"]]
            for o in json.loads((polyvore / paths.DISJOINT / paths.TEST_SPLIT).read_text(encoding="utf-8"))}
    labels = {}
    with (polyvore / paths.CATEGORIES).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.reader(f):
            if len(r) >= 3:
                labels.setdefault(r[0].strip(), f"{r[1].strip()} ({r[2].strip()})")  # first occurrence
    return test, labels


def fair_subset_case_rows(detail_root: Path) -> dict[tuple[str, str, int], dict]:
    """The fair-subset rows of the figure cases, by (set ID, condition, seed)."""
    case_rows = {}
    for prefix, _, _ in CONDITIONS:
        for seed in SEEDS:
            detail = detail_root / run_layout.unit_name(prefix, seed) / run_layout.DETAIL_CIR_SUBSET
            with detail.open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["set_id"] in {c[2] for c in CASES} | {COLOR_CASE[2]}:
                        case_rows[(r["set_id"], prefix, seed)] = r
    return case_rows


def case_in_fair_subset(case_rows: dict, set_id: str) -> bool:
    """Every condition and seed has the case. The fair subset is rebuilt from the run's own factor split, so a
    manuscript case can be absent."""
    return all((set_id, p, s) in case_rows for p, _, _ in CONDITIONS for s in SEEDS)


def manuscript_case_figures(case_rows: dict, test: dict, labels: dict, images: Path, out: Path) -> None:
    """Manuscript Figures A1-A3: one figure per case in the fair subset (the seed closest to the five-seed mean rank
    of the Context model) and their manifest."""
    manifest = []
    for fig_id, name, set_id in CASES:
        if not case_in_fair_subset(case_rows, set_id):
            print(f"[FIGURES] {fig_id} {name} SKIPPED: set {set_id} is not in this run's fair subset")
            continue
        full = {s: int(case_rows[(set_id, "context", s)]["rank"]) for s in SEEDS}
        mean_full = mean(full.values())
        seed = min(SEEDS, key=lambda s: (abs(full[s] - mean_full), s))
        rows = {p: case_rows[(set_id, p, seed)] for p, _, _ in CONDITIONS}
        means = {p: mean(int(case_rows[(set_id, p, s)]["rank"]) for s in SEEDS) for p, _, _ in CONDITIONS}
        target = rows["context"]["target_item_id"]
        category = labels.get(rows["context"]["target_item_fg"], rows["context"]["target_item_fg"])
        image = draw_case(fig_id, name, set_id, target, category, test.get(set_id, [target]), seed, rows, means,
                          images)
        image.save(out / f"figure_{fig_id}_{name}_set{set_id}_seed{seed}.png")
        for p, label, _ in CONDITIONS:
            manifest.append([fig_id, name, set_id, target, seed, label, rows[p]["rank"], f"{means[p]:.1f}",
                             " | ".join(json.loads(rows[p]["top10_ids"])[:TOPK])])
        print(f"[FIGURES] {fig_id} {name}: seed {seed}; ranks " +
              ", ".join(f"{label.split(' ')[0]} {rows[p]['rank']}" for p, label, _ in CONDITIONS))
    write_csv(out / run_layout.CASE_FIGURES_MANIFEST,
              ["figure", "case", "set_id", "target_item_id", "seed", "condition", "rank", "five_seed_mean_rank",
               "top5_item_ids"], manifest)


def color_case_texts(polyvore: Path, set_id: str) -> tuple[str, str]:
    """The original Polyvore text (url_name and title) and the valid W/O/S description of an outfit, normalized as
    color_analysis normalizes them."""
    titles = json.loads((polyvore / paths.OUTFIT_TITLES).read_text(encoding="utf-8"))
    value = titles.get(set_id, "")
    original_text = (" ".join(p for p in (color.json_text(value.get("url_name", value.get("url", ""))),
                                         color.json_text(value.get("title", ""))) if p).strip()
                     if isinstance(value, dict) else color.json_text(value))
    full_text = ""
    for line in paths.wos_split_results().read_text(encoding="utf-8").splitlines():
        record = json.loads(line) if line.strip() else {}
        if record.get("valid") is True and str(record.get("id", "")) == set_id:
            full_text = color.json_text(record.get("title", ""))
    return original_text, full_text


def color_case_figure(case_rows: dict, test: dict, labels: dict, polyvore: Path, out: Path) -> None:
    """Thesis Figure 4-14, the color-shift case, and its manifest; skipped when the case is not in the fair subset."""
    fig_id, name, set_id = COLOR_CASE
    if not case_in_fair_subset(case_rows, set_id):
        print(f"[FIGURES] {fig_id} {name} SKIPPED: set {set_id} is not in this run's fair subset")
        return
    color.IMAGE_ROOTS.append(str(polyvore / paths.IMAGES))
    original_text, full_text = color_case_texts(polyvore, set_id)
    case = color_case_rows(case_rows, set_id, original_text, full_text)
    rep = case["rep"]
    target = rep["target_item_id"]
    target_fg = case_rows[(set_id, "context", rep["seed"])]["target_item_fg"]
    category = labels.get(target_fg, target_fg)
    image = draw_color_case(fig_id, set_id, target, category, test.get(set_id, [target]), case, original_text,
                            full_text, polyvore / paths.IMAGES)
    image.save(out / f"figure_{fig_id.replace('-', '_')}_{name}_set{set_id}_seed{rep['seed']}.png")
    color_manifest = []
    for r in case["rows"]:
        for variant, label in (("original", "Original"), ("full", "Full")):
            color_manifest.append([fig_id, set_id, target, category, case["query_color"], r["seed"],
                                   "yes" if r is rep else "", label, r[f"rank_{variant}"],
                                   f"{mean(x[f'rank_{variant}'] for x in case['rows']):.1f}", r[f"issue_{variant}"],
                                   r[f"alt_advantage_{variant}"], case[f"wrong_{variant}"],
                                   " | ".join(str(i) for i in r[f"top10_ids_list_{variant}"][:TOPK]),
                                   " | ".join(r[f"topk_colors_{variant}"][:TOPK])])
    write_csv(out / run_layout.COLOR_CASE_FIGURE_MANIFEST,
              ["figure", "set_id", "target_item_id", "category", "query_color", "seed", "shown_seed", "condition",
               "rank", "five_seed_mean_rank", "color_problem", "alt_advantage", "case_wrong_color_mode",
               "top5_item_ids", "top5_dominant_colors"], color_manifest)
    print(f"[FIGURES] {fig_id} {name}: seed {rep['seed']}; rank Original {rep['rank_original']}, Full "
          f"{rep['rank_full']}; top-5 colors Original {', '.join(rep['topk_colors_original'][:TOPK])}; "
          f"Full {', '.join(rep['topk_colors_full'][:TOPK])}")


def counterfactual_figures(cf_dir: Path, images: Path, out: Path) -> None:
    """Figures F34a and F34b, two counterfactual examples of the seed-1 model, with the review of every pair and the
    manifest; skipped without the counterfactual step's outputs."""
    cases_path = cf_dir / f"cases_seed{CF_SEED}.csv"
    if not cases_path.is_file():
        print(f"[FIGURES] F34a/F34b SKIPPED: {cases_path} not found (run the counterfactual step first)")
        return
    pairs = {r["pair_id"]: r for r in read_csv(cf_dir / run_layout.PAIRS)}  # the pairs the counterfactual step used
    review = counterfactual_review(list(pairs.values()), read_csv(cases_path))
    write_csv(out / f"counterfactual_review_seed{CF_SEED}.csv", REVIEW_COLUMNS,
              [[r[c] for c in REVIEW_COLUMNS] for r in review])
    cf_manifest = []
    for (fig_id, panel), row in zip((("F34a", "A"), ("F34b", "B")), select_figure_pairs(review)):
        image = draw_counterfactual(fig_id, panel, row, pairs[row["pair_id"]], images)
        image.save(out / f"counterfactual_{row['pair_id']}_seed{CF_SEED}.png")
        cf_manifest.append([fig_id, row["pair_id"], row["factor"], row["direction"], row["target_item_id"],
                            row["context_aware_rank"], row["counterfactual_rank"], row["top5_jaccard_overlap"],
                            row["context_aware_top5_ids"], row["counterfactual_top5_ids"]])
        print(f"[FIGURES] {fig_id}: {row['pair_id']} {row['factor']}/{row['direction']}, rank "
              f"{row['context_aware_rank']} -> {row['counterfactual_rank']}, top-5 overlap "
              f"{row['top5_jaccard_overlap']}")
    write_csv(out / "counterfactual_figure_manifest.csv",
              ["figure", "pair_id", "factor", "direction", "target_item_id", "context_aware_rank",
               "counterfactual_rank", "top5_jaccard_overlap", "context_aware_top5_ids", "counterfactual_top5_ids"],
              cf_manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, required=True, help="completed full run folder")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="for the PNG files and their manifests (case_figures/ of the extensions folder); never a "
                             "tracked folder")
    parser.add_argument("--polyvore-root", default=None)
    args = parser.parse_args()
    paths.require_data_dir("the case figures")

    run_root = passed_run(args.run_root)
    run_id, detail_root = run_root.name, run_layout.ablation_units_dir(run_root)
    cf_dir = run_layout.sibling_analysis_dir(args.out_dir.expanduser(), run_layout.EXTENSIONS, "counterfactual")
    out = safe_out_dir(args.out_dir)
    polyvore = paths.known_polyvore_root(args.polyvore_root)
    if polyvore is None or not (polyvore / paths.IMAGES).is_dir():
        stop(STEP, "Polyvore images not found; run bash scripts/download.sh --with-images")
    test, labels = outfit_items_and_labels(polyvore)
    case_rows = fair_subset_case_rows(detail_root)
    manuscript_case_figures(case_rows, test, labels, polyvore / paths.IMAGES, out)
    color_case_figure(case_rows, test, labels, polyvore, out)
    counterfactual_figures(cf_dir, polyvore / paths.IMAGES, out)
    print(f"[FIGURES] run {run_id}: figures in {out} (local only; they contain Polyvore photos)")


if __name__ == "__main__":
    main()
