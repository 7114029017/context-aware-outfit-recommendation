#!/usr/bin/env python3
"""Human audit of the LLM judges, the preparation: the criteria template, the 30-case sample and the web form for the
reviewers.

  criteria-template  a JSON file with every question of the two checklists C* and an empty guidance text, to be
           filled in before the audit and passed to sample --criteria
  sample   the sampling frame A35 (every description scored by both judges, with its temperature, MET, occasion and
           style bins), the 30 audited cases A36/A37 (ten low, ten high and ten conflict cases, chosen greedily to
           cover the bins, random.seed(42)), the coverage table A42, the answer template A38 and the web form
           human_audit_30_form.html

The form: every question has a YES, a NO and an NA button ("cannot be determined from the images") and nothing is
preselected; the reviewer's name is required; export needs every question answered and names the file after the
reviewer; an optional note per case. It shows the collage the judges scored and the item images, the English
description (the text judged) with an optional Chinese reading aid below it (--translations, a file keyed by the
English text) and the judging guidance under each question (--criteria). It is blind: the stratum (low / high /
conflict, which tells how the judges scored the case) is hidden and the cases come in a random order (seed 42);
--show-stratum shows the stratum and keeps the selection order. --copy-images copies the images of the 30 cases next to
the form, so that the folder can be given to a reviewer on another computer.

Outputs go to <data folder>/human_audit/, with a manifest. The sample manifest also records the random seed, the case
ids with their stratum and the SHA-256 of the criteria, the code, the form template and the written A36/A37/form, so
that the sample, the criteria and the form are frozen together before the audit. sample reads only a frozen data folder
(--allow-unfrozen for tests). analyze.py analyses the reviewers' answers; practice_form.py draws its practice cases
from the same sampling frame.

Usage (bash scripts/human_audit.sh criteria-template | sample runs these):
    TORS_DATA_DIR=DATA python src/human_audit/sample.py criteria-template
    TORS_DATA_DIR=DATA python src/human_audit/sample.py sample --criteria CRITERIA --translations TEXTS --copy-images
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_json, sha256, write_json  # noqa: E402
from common.audit_scores import (AUDIT_SEED, MAX_RANK_GAP_FOR_CONSENSUS, MIN_RANK_GAP_FOR_CONFLICT,  # noqa: E402
                                 MIN_SCORE_GAP_FOR_CONFLICT, safe_float, select_by_stratum)
from human_audit.shared import (N_PER_STRATUM, SELECTED_CASES_CSV, input_paths, load_inputs,  # noqa: E402
                                case_labels, collage_path, coverage_rows, judge_files, load_text_map, write_table,
                                manifest_args)

STEP = Path(__file__).stem  # the program's name in its stop messages

TEMPLATES = HERE / "templates"
FORM_TEMPLATE = TEMPLATES / paths.AUDIT_FORM

# the files it writes
SAMPLING_FRAME = paths.AUDIT_SAMPLING_FRAME
SELECTED_CASES_JSON = "A37_human_audit_30_selected_cases.json"
MANUAL_TEMPLATE_CSV = paths.AUDIT_MANUAL_TEMPLATE
FORM_HTML = "human_audit_30_form.html"


# ------------------------------------------------------------ the sampling frame
def pct_rank(values_by_id: Dict[str, float]) -> Dict[str, float]:
    """The percentile rank of every score: the lowest score is near 0, the highest near 1 (ties share the mean rank)."""
    items = sorted(values_by_id.items(), key=lambda kv: kv[1])
    n = len(items)
    if n <= 1:
        return {items[0][0]: 1.0} if items else {}

    ranks = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and items[j + 1][1] == items[i][1]:
            j += 1
        avg_rank_1_based = (i + 1 + j + 1) / 2
        pct = (avg_rank_1_based - 1) / (n - 1)
        for k in range(i, j + 1):
            ranks[items[k][0]] = pct
        i = j + 1
    return ranks


TEMP_PATTERN = re.compile(r"(-?\d+(?:\.\d+)?)\s*°?\s*C", flags=re.IGNORECASE)


def parse_temperature_from_text(text: str) -> Optional[float]:
    m = TEMP_PATTERN.search(text or "")
    return float(m.group(1)) if m else None


def temperature_bin(temp_c: Optional[float]) -> str:
    if temp_c is None:
        return "unknown"
    if temp_c < 12:
        return "cold (<12 degC)"
    if temp_c < 18:
        return "cool (12-18 degC)"
    if temp_c < 24:
        return "mild (18-24 degC)"
    return "warm/hot (>=24 degC)"


def met_bin(met: Optional[float]) -> str:
    if met is None:
        return "unknown"
    if met < 1.3:
        return "low activity (<1.3 MET)"
    if met < 1.6:
        return "moderate activity (1.3-1.6 MET)"
    return "higher activity (>=1.6 MET)"


OCCASION_KEYWORDS = {
    "formal/work": ["office", "work", "meeting", "business", "formal", "conference", "interview", "professional"],
    "evening/event": ["evening", "night", "dinner", "date", "party", "wedding", "cocktail", "concert", "gala",
                      "romantic"],
    "casual/daily": ["casual", "daily", "day out", "coffee", "brunch", "weekend", "errand", "school", "relaxed"],
    "outdoor/travel": ["beach", "vacation", "travel", "picnic", "park", "outdoor", "festival", "walk", "walking",
                       "spring day"],
}
STYLE_KEYWORDS = {
    "elegant/romantic": ["elegant", "romantic", "glam", "glamorous", "chic", "sophisticated", "velvet", "lace"],
    "casual/street": ["casual", "street", "cool-girl", "denim", "sneaker", "effortless"],
    "boho/beach": ["boho", "bohemian", "beach", "island", "breezy", "summer"],
    "sporty/active": ["sporty", "active", "athletic", "hike", "running", "workout"],
    "dark/edgy": ["goth", "dark", "edgy", "black", "leather", "rock"],
    "minimal/classic": ["minimal", "classic", "preppy", "clean", "simple", "tailored"],
}


def infer_label(text: str, keyword_map: Dict[str, List[str]], default: str = "other/unclear") -> str:
    lower = (text or "").lower()
    scores = []
    for label, keywords in keyword_map.items():
        count = sum(1 for keyword in keywords if keyword in lower)
        if count:
            scores.append((count, label))
    if not scores:
        return default
    scores.sort(reverse=True)
    return scores[0][1]


def item_summary_for_set(ctx: dict, set_id: str) -> List[dict]:
    outfit = ctx["split_outfits"].get(str(set_id), {})
    items = []
    for item in outfit.get("items", []):
        item_id = str(item["item_id"])
        meta = ctx["metadata"].get(item_id, {})
        image_rel = f"{ctx['image_base']}/{item_id}.jpg"
        items.append({
            "item_id": item_id,
            "index": item.get("index"),
            "semantic_category": meta.get("semantic_category", ""),
            "category_id": meta.get("category_id", ""),
            "title": meta.get("title") or meta.get("url_name") or "",
            "image_src": image_rel,
        })
    return items


def original_text_for_set(ctx: dict, set_id: str) -> str:
    obj = ctx["original_titles"].get(str(set_id), {})
    title = obj.get("title", "")
    url_name = obj.get("url_name", "")
    return " ".join(part for part in [url_name, title] if part).strip()


def build_sampling_frame(ctx: dict) -> List[dict]:
    qwen_scores, gemma_scores, common_ids = ctx["qwen_scores"], ctx["gemma_scores"], ctx["common_ids"]
    generated_titles, generated_ablation = ctx["generated_titles"], ctx["generated_ablation"]
    thermal_rows = ctx["thermal_rows"]
    rank_qwen = pct_rank({sid: qwen_scores[sid]["score"] for sid in common_ids})
    rank_gemma = pct_rank({sid: gemma_scores[sid]["score"] for sid in common_ids})

    sampling_frame = []
    for set_id in common_ids:
        q = qwen_scores[set_id]
        g = gemma_scores[set_id]
        title = generated_titles.get(set_id, {}).get("title") or q.get("text", "")
        thermal = thermal_rows.get(set_id, {})
        temp = safe_float(thermal.get("TSUB_target_C"))
        if temp is None:
            temp = parse_temperature_from_text(title)
        met = safe_float(thermal.get("met_value"))
        activity = thermal.get("activity", "")
        rq = rank_qwen[set_id]
        rg = rank_gemma[set_id]
        combined_rank = (rq + rg) / 2
        row = {
            "set_id": set_id,
            "score_qwen": q["score"],
            "score_gemma": g["score"],
            "rank_qwen": rq,
            "rank_gemma": rg,
            "combined_rank": combined_rank,
            "rank_gap": abs(rq - rg),
            "score_gap": abs(q["score"] - g["score"]),
            "temperature_c": temp,
            "temp_bin": temperature_bin(temp),
            "met_value": met,
            "met_bin": met_bin(met),
            "activity": activity,
            "occasion_bin": infer_label(title, OCCASION_KEYWORDS),
            "style_bin": infer_label(title, STYLE_KEYWORDS),
            "generated_title": title,
            "generated_no_weather": generated_ablation.get(set_id, {}).get("no_weather", ""),
            "generated_no_occasion": generated_ablation.get(set_id, {}).get("no_occasion", ""),
            "generated_no_style": generated_ablation.get(set_id, {}).get("no_style", ""),
            "original_text": original_text_for_set(ctx, set_id),
        }
        sampling_frame.append(row)

    print("sampling frame:", len(sampling_frame))
    print("temperature bins:", Counter(row["temp_bin"] for row in sampling_frame))
    print("occasion bins:", Counter(row["occasion_bin"] for row in sampling_frame).most_common())
    print("MET bins:", Counter(row["met_bin"] for row in sampling_frame))
    print("style bins:", Counter(row["style_bin"] for row in sampling_frame).most_common())
    return sampling_frame


# ------------------------------------------------------------ the 30 cases
def select_cases(sampling_frame: List[dict]) -> List[dict]:
    """The 30 cases (common.audit_scores.select_by_stratum), with their stratum, the rule of the stratum and the
    order; a stratum that cannot fill N_PER_STRATUM cases raises ValueError."""
    pools, chosen = select_by_stratum(sampling_frame, N_PER_STRATUM)
    print(f"low pool：{len(pools['low']):,}")
    print(f"high pool：{len(pools['high']):,}")
    print(f"conflict pool：{len(pools['conflict']):,}")

    selected_cases = []
    for stratum, rows in chosen.items():
        if len(rows) < N_PER_STRATUM:
            raise ValueError(f"{stratum}: fewer than {N_PER_STRATUM} cases could be selected ({len(rows)}).")
        for row in rows:
            out = dict(row)
            out["audit_stratum"] = stratum
            out["sample_rule"] = {
                "low": f"bottom 25% by combined_rank and rank_gap <= {MAX_RANK_GAP_FOR_CONSENSUS}",
                "high": f"top 25% by combined_rank and rank_gap <= {MAX_RANK_GAP_FOR_CONSENSUS}",
                "conflict": f"rank_gap >= {MIN_RANK_GAP_FOR_CONFLICT} or score_gap >= {MIN_SCORE_GAP_FOR_CONFLICT}",
            }[stratum]
            selected_cases.append(out)

    selected_cases = sorted(selected_cases, key=lambda row: (row["audit_stratum"], row["set_id"]))
    for i, row in enumerate(selected_cases, start=1):
        row["sample_order"] = i
    return selected_cases


# ------------------------------------------------------------ the answer template and the form
def to_js(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def build_template_and_form(ctx: dict, selected_cases: List[dict], out_dir: Path,
                            translations: Dict[str, str], criteria: Dict[str, str], blind: bool,
                            collages: Dict[str, str]) -> dict:
    checklists = {
        "qwen": ctx["qwen_checklist"],
        "gemma": ctx["gemma_checklist"],
    }

    def translated_checklist(checklist: list) -> list:
        rows = []
        for item in checklist:
            row = dict(item)
            row["text_zh"] = translations.get(item["text"], "")  # keyed by the English text
            if criteria.get(item["text"]):
                row["criteria"] = criteria[item["text"]]
            rows.append(row)
        return rows

    translated_checklists = {
        "qwen": translated_checklist(ctx["qwen_checklist"]),
        "gemma": translated_checklist(ctx["gemma_checklist"]),
    }

    template_rows = []
    for case in selected_cases:
        for checklist_name, checklist in checklists.items():
            for item in checklist:
                template_rows.append({
                    "reviewer": "",
                    "set_id": case["set_id"],
                    "sample_order": case["sample_order"],
                    "audit_stratum": case["audit_stratum"],
                    "checklist": checklist_name,
                    "item_id": item["id"],
                    "question_zh": translations.get(item["text"], ""),
                    "question_en": item["text"],
                    "weight": item.get("weight", 1),
                    "human_answer": "",
                    "human_answer_yes": "",
                    "note": "",
                })

    write_table(out_dir / MANUAL_TEMPLATE_CSV, template_rows)

    def generated_description_zh(case: dict) -> str:
        return translations.get(case["generated_title"], "")

    # the item images are evidence for the reviewers; below each only "Item <n>", not the item title or description
    case_payload = []
    for case in selected_cases:
        image_items = []
        for idx, item in enumerate(item_summary_for_set(ctx, case["set_id"]), start=1):
            image_items.append({
                "item_id": item["item_id"],
                "index": item.get("index"),
                "image_src": item["image_src"],
                "display_label": f"Item {idx}",
            })
        case_payload.append({
            **case_labels(case),
            "generated_title_zh": generated_description_zh(case),
            "items": image_items,
        })

    shown = [dict(case, collage_src=collages.get(case["set_id"], "")) for case in case_payload]
    if blind:
        random.Random(AUDIT_SEED).shuffle(shown)
        # the page data must not reveal the stratum either: it is left out, and sample_order (assigned after sorting
        # by stratum) is replaced by the shuffled position; analyze reads both from A36/A37
        shown = [dict(c, audit_stratum="", sample_order=i) for i, c in enumerate(shown, start=1)]
    key = hashlib.sha256(json.dumps([c["set_id"] for c in case_payload] + [translated_checklists],
                                    sort_keys=True).encode("utf-8")).hexdigest()[:16]
    html_text = (
        FORM_TEMPLATE.read_text(encoding="utf-8")
        .replace("__CASES_JSON__", to_js(shown))
        .replace("__CHECKLISTS_JSON__", to_js(translated_checklists))
        .replace("__STORAGE_KEY_JSON__", json.dumps(f"human_audit_30_{key}"))
        .replace("__SHOW_STRATUM_JSON__", "false" if blind else "true")
    )
    (out_dir / FORM_HTML).write_text(html_text, encoding="utf-8")
    print("[write]", out_dir / FORM_HTML)
    images = [item for case in case_payload for item in case["items"]]
    return {"items_shown": len(images), "cases_without_items": [c["set_id"] for c in case_payload if not c["items"]]}


def missing_images(ctx: dict, selected_cases: List[dict], images_dir: Path) -> List[str]:
    return [item["item_id"] for case in selected_cases for item in item_summary_for_set(ctx, case["set_id"])
            if not (images_dir / f"{item['item_id']}.jpg").is_file()]


# ------------------------------------------------------------ the commands
def sample(args) -> int:
    data_dir, polyvore_root = args.data_dir, args.polyvore_root.resolve()
    out_dir = (args.out_dir or data_dir / paths.HUMAN_AUDIT_FOLDER).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.copy_images:
        image_base = "images"
    else:
        image_base = args.image_base or Path(os.path.relpath(polyvore_root / paths.IMAGES, out_dir)).as_posix()
    input_files = input_paths(data_dir, polyvore_root)
    ctx = load_inputs(input_files, image_base)

    sampling_frame = build_sampling_frame(ctx)
    write_table(out_dir / SAMPLING_FRAME, sampling_frame)
    selected_cases = select_cases(sampling_frame)
    write_table(out_dir / SELECTED_CASES_CSV, selected_cases)
    write_json(out_dir / SELECTED_CASES_JSON, selected_cases, indent=2, end="")
    print("[write]", out_dir / SELECTED_CASES_JSON)
    print("cases selected:", len(selected_cases))
    print("cases per stratum:", Counter(row["audit_stratum"] for row in selected_cases))
    write_table(out_dir / paths.AUDIT_COVERAGE_SUMMARY, coverage_rows(selected_cases))

    absent = missing_images(ctx, selected_cases, polyvore_root / paths.IMAGES)
    collages, no_collage = {}, []
    for case in selected_cases:
        path = collage_path(data_dir, case["set_id"])
        if path is None:
            no_collage.append(case["set_id"])
        elif args.copy_images:
            (out_dir / paths.AUDIT_IMAGES).mkdir(exist_ok=True)
            shutil.copy2(path, out_dir / paths.audit_collage(path.name))
            collages[case["set_id"]] = paths.audit_collage(path.name)
        else:
            collages[case["set_id"]] = Path(os.path.relpath(path, out_dir)).as_posix()
    if no_collage:
        print(f"[WARN] {len(no_collage)} of the 30 cases have no collage under {data_dir / paths.CLO_FOLDER}; "
              "the form shows their item images only")
    if absent and not args.allow_missing_images:
        stop(STEP, f"{len(absent)} item image(s) of the 30 cases are missing under "
                   f"{polyvore_root / paths.IMAGES} (bash scripts/download.sh --with-images): "
                   + ", ".join(absent[:10]))
    if args.copy_images:
        (out_dir / paths.AUDIT_IMAGES).mkdir(exist_ok=True)
        for case in selected_cases:
            for item in item_summary_for_set(ctx, case["set_id"]):
                src = polyvore_root / paths.IMAGES / f"{item['item_id']}.jpg"
                if src.is_file():
                    shutil.copy2(src, out_dir / paths.AUDIT_IMAGES / src.name)
    form_info = build_template_and_form(ctx, selected_cases, out_dir, load_text_map(args.translations),
                                        load_text_map(args.criteria), not args.show_stratum, collages)
    dp.write_manifest(out_dir, "human_audit_sample", manifest_args(args), {
        "inputs_sha256": {name: sha256(p) for name, p in sorted(input_files.items())},
        "translations_sha256": sha256(args.translations) if args.translations else None,
        "criteria_sha256": sha256(args.criteria) if args.criteria else None,
        "blind": not args.show_stratum, "image_base": image_base,
        "missing_images": absent, "cases_without_collage": no_collage,
        "selected_set_ids": [row["set_id"] for row in selected_cases], **form_info,
        # what is frozen together before the audit
        "random_seed": AUDIT_SEED,
        "selected_cases": [{"set_id": row["set_id"], "audit_stratum": row["audit_stratum"]} for row in selected_cases],
        "code_sha256": {"sample.py": sha256(Path(__file__)), "shared.py": sha256(HERE / "shared.py"),
                        FORM_TEMPLATE.relative_to(HERE).as_posix(): sha256(FORM_TEMPLATE)},
        "outputs_sha256": {name: sha256(out_dir / name)
                           for name in (SELECTED_CASES_CSV, SELECTED_CASES_JSON, FORM_HTML)
                           if (out_dir / name).is_file()},
    })
    print(f"\nform: {out_dir / FORM_HTML}\nEvery reviewer presses Export when done; the exported CSV files go to "
          f"analyze.")
    return 0


def criteria_template(args) -> int:
    """{"text": {English question: ""}} for both checklists C*, in checklist order."""
    data_dir = args.data_dir
    out_dir = (args.out_dir or data_dir / paths.HUMAN_AUDIT_FOLDER).resolve()
    text, sources = {}, {}
    for j in ("qwen", "gemma"):
        path = judge_files(data_dir)[f"{j}_cstar"]
        if not path.is_file():
            stop(STEP, f"missing {path} (run judge_checklist.py --phase 2 first)")
        sources[j] = sha256(path)
        for item in read_json(path)["checklist"]:
            text.setdefault(item["text"], "")
    out = out_dir / "criteria_template.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, {"_note": "Write the judging guidance of each question (shown under it in the form); "
                                        "keep the English keys unchanged. Checklists C*: " + json.dumps(sources),
                               "text": text}, indent=1)
    print(f"[write] {out} ({len(text)} questions)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("criteria-template", "sample"):
        p = sub.add_parser(name)
        p.add_argument("--out-dir", type=Path, default=None, help="default <data folder>/human_audit")
        p.add_argument("--translations", type=Path, default=None,
                       help="Chinese reading aids: a JSON file keyed by the English text")
    s = sub.choices["sample"]
    s.add_argument("--polyvore-root", type=Path,
                   default=paths.known_polyvore_root())
    s.add_argument("--criteria", type=Path, default=None, help="judging guidance keyed by the English question")
    s.add_argument("--show-stratum", action="store_true",
                   help="show the stratum and keep the selection order (default: blind, random order)")
    s.add_argument("--image-base", default=None, help="image folder as written in the form (default: relative to it)")
    s.add_argument("--copy-images", action="store_true", help="copy the case images into <out-dir>/images/")
    s.add_argument("--allow-missing-images", action="store_true")
    s.add_argument("--allow-unfrozen", action="store_true",
                   help="sample from a data folder without a data freeze (tests; not the formal audit)")
    args = parser.parse_args()
    args = dp.with_data_dir(args, "out_dir", f"the human audit (sample.py {args.cmd})")
    if args.cmd == "criteria-template":
        return criteria_template(args)
    if args.polyvore_root is None:
        parser.error("--polyvore-root is required (or run bash scripts/download.sh)")
    if args.copy_images and args.image_base:
        parser.error("--copy-images sets the image folder itself; leave out --image-base")
    dp.require_frozen(args.data_dir, "human-audit sample (sample.py)", args.allow_unfrozen)  # frozen data only
    return sample(args)


if __name__ == "__main__":
    sys.exit(main())
