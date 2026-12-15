#!/usr/bin/env python3
"""The 24 counterfactual pairs of manuscript Table 4: the sampling rule, used by
src/analyses/extensions/counterfactual.py.

From the main CIR queries of a seed-1 per-query file of the context-aware model (the file main_cir_per_query.py
writes), four queries are drawn for each of six directions (warm to cold, cold to warm, formal to casual, casual to
formal, high to low style, low to high style) with numpy's default_rng(42), balanced over clothing-led and
accessory-led targets; the counterfactual description is the description without the factor (the ablation sentence
of the W/O/S annotation) joined with a fixed phrase. build_pairs() returns all 32 columns of the pairs table; image
paths are written relative to the Polyvore root (images/<item>.jpg).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from common.io import read_json  # noqa: E402
from common import paths  # noqa: E402
RANDOM_SEED, N_PER_DIRECTION = 42, 4
TEMP_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:°\s*)?[cC]\b")
FORMAL_RE = re.compile(r"\b(formal|office|business|work|professional|interview|meeting|wedding|party|cocktail|"
                       r"elegant|tailored|blazer|suit)\b", re.I)
CASUAL_RE = re.compile(r"\b(casual|weekend|streetwear|street|relaxed|everyday|daily|chill|laid-back|lounge|vacation|"
                       r"travel)\b", re.I)


def clean_text(v) -> str:
    if isinstance(v, list):
        v = " ".join(str(x) for x in v if str(x).strip())
    return re.sub(r"\s+", " ", str(v or "")).strip()


def parse_temperature(t) -> float:
    m = TEMP_RE.search(str(t))
    return float(m.group(1)) if m else np.nan


def read_categories(path: Path) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 3:
                out[str(row[0])] = {"fine_category": row[1].strip(), "main_category": row[2].strip()}
    return out


def normalize_main_category(t) -> str:
    return str(t or "").strip().lower().replace("-", " ")


def target_group(m) -> str:
    m = normalize_main_category(m)
    if m in {"all body", "bottoms", "tops", "outerwear"}:
        return "clothing-led"
    if m in {"bags", "shoes", "accessories", "hats", "jewellery", "scarves", "sunglasses"}:
        return "accessory-led"
    return "other"


def item_category(meta: dict, cat_map: dict, i) -> tuple[str, str, str]:
    info = meta.get(str(i), {})
    cid = str(info.get("category_id", ""))
    mapped = cat_map.get(cid, {})
    return cid, mapped.get("fine_category", ""), mapped.get("main_category", info.get("semantic_category", ""))


def item_title(meta: dict, item_id: str) -> str:
    info = meta.get(str(item_id), {})
    return clean_text(info.get("title") or info.get("url_name") or str(item_id))


def item_image_path(item_id: str) -> str:
    return f"{paths.IMAGES}/{item_id}.jpg"  # relative to the Polyvore root


def fragment_rows(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("valid") is not True:
                continue
            frags = obj.get("fragments", {})
            ablation = obj.get("title_ablation", {})
            weather_terms = frags.get("weather", [])
            occasion_terms = frags.get("occasion", [])
            style_terms = frags.get("style", [])
            title_full = clean_text(obj.get("title", ""))
            weather_text = clean_text(weather_terms)
            temp = parse_temperature(weather_text)
            if pd.isna(temp):
                temp = parse_temperature(title_full)
            rows.append({
                "set_id": str(obj.get("id", "")),
                "title_full_text": title_full,
                "weather_terms": weather_terms if isinstance(weather_terms, list) else [],
                "occasion_terms": occasion_terms if isinstance(occasion_terms, list) else [],
                "style_terms": style_terms if isinstance(style_terms, list) else [],
                "weather_text": weather_text,
                "occasion_text": clean_text(occasion_terms),
                "style_text": clean_text(style_terms),
                "style_richness": len([x for x in style_terms if str(x).strip()]) if isinstance(style_terms, list)
                else 0,
                "title_no_weather_text": clean_text(ablation.get("no_weather", "")),
                "title_no_occasion_text": clean_text(ablation.get("no_occasion", "")),
                "title_no_style_text": clean_text(ablation.get("no_style", "")),
                "temperature_c": temp,
            })
    return pd.DataFrame(rows)


def controlled_counterfactual_text(row, factor: str, direction: str) -> tuple:
    if factor == "weather":
        core = clean_text(row.get("title_no_weather_text", ""))
        replacement = "10°C, cool layered weather" if direction == "warm_to_cold" else "30°C, warm breathable weather"
        return clean_text(f"{replacement}, {core}"), replacement, core
    if factor == "occasion":
        core = clean_text(row.get("title_no_occasion_text", ""))
        replacement = "for a casual daily outing" if direction == "formal_to_casual" else "for a formal work meeting"
        return clean_text(f"{core}, {replacement}"), replacement, core
    if factor == "style":
        core = clean_text(row.get("title_no_style_text", ""))
        replacement = ("simple minimal look" if direction == "high_to_low_style"
                       else "polished layered elegant style with coordinated details")
        return clean_text(f"{core}, {replacement}"), replacement, core
    raise ValueError(f"Unknown factor/direction: {factor}/{direction}")


def fitb_targets(poly: Path, evaluated_set_ids: set[str]) -> pd.DataFrame:
    """One row per FITB test question of an outfit in evaluated_set_ids whose answer is the outfit's own item: the
    partial outfit, the answer choices and the target item with its category, title and image paths."""
    test_data = read_json(poly / paths.DISJOINT / paths.TEST_SPLIT)
    fitb_data = read_json(poly / paths.DISJOINT / paths.FITB_TEST)
    meta = read_json(poly / paths.ITEM_METADATA)
    cat_map = read_categories(poly / paths.CATEGORIES)

    ref_to_item = {}
    full_items_by_set = {}
    for outfit in test_data:
        sid = str(outfit["set_id"])
        items = []
        for item in outfit["items"]:
            item_id = str(item["item_id"])
            ref_to_item[f"{sid}_{int(item['index'])}"] = item_id
            items.append(item_id)
        full_items_by_set[sid] = items

    fitb_rows = []
    for q in fitb_data:
        if not q.get("question"):
            continue
        sid = str(q["question"][0]).split("_")[0]
        if sid not in evaluated_set_ids:
            continue
        partial_ids = [ref_to_item[x] for x in q["question"] if x in ref_to_item]
        answer_ids = [ref_to_item[x] for x in q["answers"] if x in ref_to_item]
        correct_refs = [x for x in q["answers"] if str(x).split("_")[0] == sid]
        if not correct_refs:
            continue
        target_item_id = ref_to_item[correct_refs[0]]
        cid, fine, main = item_category(meta, cat_map, target_item_id)
        fitb_rows.append({
            "set_id": sid,
            "blank_position": q.get("blank_position", ""),
            "partial_item_ids": " | ".join(partial_ids),
            "partial_item_titles": " | ".join(item_title(meta, x) for x in partial_ids),
            "fitb_answer_item_ids": " | ".join(answer_ids),
            "target_item_id_from_fitb": target_item_id,
            "target_category_id": cid,
            "target_fine_category": fine,
            "target_main_category": main,
            "target_group": target_group(main),
            "target_item_title": item_title(meta, target_item_id),
            "target_image_path": item_image_path(target_item_id),
            "partial_image_paths": " | ".join(item_image_path(x) for x in partial_ids),
            "full_outfit_item_ids": " | ".join(full_items_by_set.get(sid, [])),
        })
    return pd.DataFrame(fitb_rows)


def pair_frame(fragments: pd.DataFrame, detail: pd.DataFrame, fitb_df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """The annotated queries whose FITB target is the CIR target, with the occasion and style flags; and the median
    temperature that splits warm from cold."""
    work = (
        fragments.merge(
            detail[["set_id", "target_item_id", "target_item_fg",
                    "official_context_aware_rank_seed1", "official_context_aware_hit10_seed1"]],
            on="set_id", how="inner")
        .merge(fitb_df, on="set_id", how="inner")
    )
    work = work[work["target_item_id"] == work["target_item_id_from_fitb"]].copy()

    temperature_threshold = float(work["temperature_c"].dropna().median())
    source_for_occasion = (work["occasion_text"].fillna("") + " " + work["title_full_text"].fillna(""))
    work["is_formal"] = source_for_occasion.map(lambda x: bool(FORMAL_RE.search(str(x))))
    work["is_casual"] = source_for_occasion.map(lambda x: bool(CASUAL_RE.search(str(x))))
    work["is_high_style"] = work["style_richness"].astype(int) >= 2
    work["is_low_style"] = work["style_richness"].astype(int) <= 1
    return work, temperature_threshold


def direction_specs(temperature_threshold: float) -> list[tuple]:
    """(factor, direction, baseline level, counterfactual level, filter of the candidate rows) of the six
    directions."""
    return [
        ("weather", "warm_to_cold", "Weather: Warm", "Weather: Cold",
         lambda d: d["temperature_c"] > temperature_threshold + 2),
        ("weather", "cold_to_warm", "Weather: Cold", "Weather: Warm",
         lambda d: d["temperature_c"] <= temperature_threshold - 2),
        ("occasion", "formal_to_casual", "Occasion: Formal", "Occasion: Casual",
         lambda d: d["is_formal"] & ~d["is_casual"]),
        ("occasion", "casual_to_formal", "Occasion: Casual", "Occasion: Formal",
         lambda d: d["is_casual"] & ~d["is_formal"]),
        ("style", "high_to_low_style", "Style richness: High", "Style richness: Low", lambda d: d["is_high_style"]),
        ("style", "low_to_high_style", "Style richness: Low", "Style richness: High", lambda d: d["is_low_style"]),
    ]


def pick_balanced(pool: pd.DataFrame, n: int, used: set, rng: np.random.Generator) -> pd.DataFrame:
    """n rows of a pool not in used, in random order (rng): two clothing-led and two accessory-led targets of
    different main categories where possible, then any; sorted by group, main category and outfit."""
    pool = pool[~pool["set_id"].isin(used)].copy()
    pool["_rand"] = rng.random(len(pool))
    pool = pool.sort_values("_rand")
    picked_indices = []
    used_main = set()
    for group_name, quota in [("clothing-led", 2), ("accessory-led", 2)]:
        sub = pool[pool["target_group"] == group_name]
        for _, r in sub.iterrows():
            if len([i for i in picked_indices if pool.loc[i, "target_group"] == group_name]) >= quota:
                break
            if r["target_main_category"] in used_main:
                continue
            picked_indices.append(r.name)
            used_main.add(r["target_main_category"])
        if len([i for i in picked_indices if pool.loc[i, "target_group"] == group_name]) < quota:
            for _, r in sub.iterrows():
                if r.name in picked_indices:
                    continue
                picked_indices.append(r.name)
                if len([i for i in picked_indices if pool.loc[i, "target_group"] == group_name]) >= quota:
                    break
    if len(picked_indices) < n:
        for _, r in pool.iterrows():
            if r.name not in picked_indices:
                picked_indices.append(r.name)
            if len(picked_indices) >= n:
                break
    if len(picked_indices) < n:
        raise RuntimeError(f"Not enough samples after balanced sampling: {len(picked_indices)} < {n}")
    return pool.loc[picked_indices[:n]].drop(columns=["_rand"]).sort_values(
        ["target_group", "target_main_category", "set_id"])


# The query of a pair, copied from the row: the target item, the partial outfit and the images.
QUERY_FIELDS = ("target_item_id", "target_item_title", "target_item_fg", "target_category_id", "target_fine_category",
                "target_main_category", "target_group", "partial_item_ids", "partial_item_titles",
                "fitb_answer_item_ids", "full_outfit_item_ids", "partial_image_paths", "target_image_path")


def pair_record(number: int, row, spec: tuple, temperature_threshold: float) -> dict:
    """The row of pair CF<number> for a selected query and its direction spec: both descriptions, the rewrite and
    the query's labels, items and seed-1 rank."""
    factor, direction, base_label, cf_label, _ = spec
    cf_text, replacement, non_target_core = controlled_counterfactual_text(row, factor, direction)
    return {
        "pair_id": f"CF{number:02d}",
        "set_id": row["set_id"],
        "factor": factor,
        "direction": direction,
        "baseline_factor_level": base_label,
        "counterfactual_factor_level": cf_label,
        "context_aware_description": clean_text(row["title_full_text"]),
        "counterfactual_description": cf_text,
        "counterfactual_replacement_terms": replacement,
        "preserved_non_target_factor_core": non_target_core,
        "rewrite_basis": f"title_ablation.no_{factor}",
        "weather_text": row["weather_text"],
        "occasion_text": row["occasion_text"],
        "style_text": row["style_text"],
        "style_richness": int(row["style_richness"]),
        "temperature_c": row["temperature_c"],
        "temperature_threshold_for_subset": temperature_threshold,
        **{name: row[name] for name in QUERY_FIELDS},
        "official_context_aware_rank_seed1": int(row["official_context_aware_rank_seed1"]),
        "official_context_aware_hit10_seed1": int(row["official_context_aware_hit10_seed1"]),
    }


def build_pairs(frag_path: Path, detail: pd.DataFrame, poly: Path) -> tuple[pd.DataFrame, dict]:
    """The 24 pairs from a W/O/S annotation and a seed-1 per-query file of the context-aware model."""
    fragments = fragment_rows(frag_path)
    detail = detail.astype({"set_id": str, "target_item_id": str, "target_item_fg": str}).copy()
    detail["official_context_aware_rank_seed1"] = detail["rank"].astype(int)
    detail["official_context_aware_hit10_seed1"] = detail["hit@10"].astype(int)
    work, temperature_threshold = pair_frame(fragments, detail, fitb_targets(poly, set(detail["set_id"])))

    rng = np.random.default_rng(RANDOM_SEED)
    used_set_ids = set()
    selected_rows = []
    for spec in direction_specs(temperature_threshold):
        factor, direction, _, _, filt = spec
        pool = work[filt(work)].copy()
        if len(pool) < N_PER_DIRECTION:
            raise RuntimeError(f"Not enough rows for {factor}/{direction}: {len(pool)}")
        for _, row in pick_balanced(pool, N_PER_DIRECTION, used_set_ids, rng).iterrows():
            used_set_ids.add(row["set_id"])
            selected_rows.append(pair_record(len(selected_rows) + 1, row, spec, temperature_threshold))
    info = {"frame": len(detail), "joined": len(work), "temperature_threshold": temperature_threshold,
            "annotation": str(frag_path)}
    return pd.DataFrame(selected_rows), info


def save_pairs(path: Path, pairs: pd.DataFrame) -> None:
    """The pairs table (pandas, utf-8-sig)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(path, index=False, encoding="utf-8-sig")
