#!/usr/bin/env python3
"""MET activity selection for one split (data-preparation step 3): Gemma 3 4B IT picks, for each outfit, the one
activity of the MET candidate list that the outfit is most likely worn for.

For each outfit the model receives the collage of its item images, the outfit title and one line per item (id,
category, description; no CLO), and the candidate activities (met_candidates_full.json of src/dataprep/met_list.py).
The answer's activity is looked up exactly in the list, then with difflib's closest match (cutoff 0.6); an answer that
matches nothing is fed back in the next prompt ("(無法解析)", "cannot be parsed", when no JSON could be read), up to
five attempts per outfit. The model runs through transformers' pipeline("image-text-to-text") in bfloat16 with TF32
allowed and max_new_tokens=1000, with its default generation settings; before every generation the random generators are
seeded with outfit_seed(seed, "met", set_id, attempt) of src/dataprep/shared.py. Outfits that fail all five attempts are
tried again in further passes (--passes).

Results are appended to met_<split>_progress.jsonl. <split>_met.json (a list of set_id, activity, met_value in split
order) is written only when every selected outfit has exactly one result and every activity and MET value is the
list's; otherwise the rows go to <split>_met.partial.json and the exit status is 3. Every attempt's raw answer and
match type is kept in met_<split>_raw.jsonl; the collages in collages_<split>_demo/.

Usage:
    python src/dataprep/met_select.py --split valid --out-dir DATA/met --candidates DATA/met_list/met_candidates_full.json --dry-run --limit 5
    python src/dataprep/met_select.py --split train --out-dir DATA/met --candidates DATA/met_list/met_candidates_full.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
from difflib import get_close_matches
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from dataprep import vision_steps as vs  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import append_jsonl, read_jsonl, sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

# ---------------------------------------------------------------- settings
FEEDBACK_ON_FAIL = True
ALLOW_FUZZY = True
FUZZY_CUTOFF = 0.6
MAX_RETRY = 5

# Module state read by the helper functions; set by setup_met().
meta_df = None
IMAGES_DIR = ""
TITLES_BY_ID: Dict[str, str] = {}
activity2met: Dict[str, float] = {}
activities_text = ""
pipe = None
COLLAGE_DIR = "collages_valid_demo"


# ---------------------------------------------------------------- reading the model's answer
def extract_json_block(text: str) -> Optional[dict]:
    """The answer's JSON as a dict: {"activity": ...} from the first "activity" field of the text, else the first
    {...} without nested braces parsed as JSON; None when neither works."""
    match = re.search(r'"activity"\s*:\s*"([^"]+)"', text)
    if match:
        return {"activity": match.group(1).strip()}
    json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except:
            pass
    return None


# ---------------------------------------------------------------- prompts (their whitespace is part of the input)
SYSTEM_PROMPT = """
You are a fashion-domain outfit and activity matching expert.

Think like a person planning their day: infer mobility, environment, and occasion from what’s worn, then pick exactly one activity from the provided list.

Core reasoning (no examples):
- Mobility intuition: Use footwear properties (sole/heel/stability/coverage/traction/contact area) to estimate safe movement and standing duration.
- Environment fit: From fabric weight/breqthability, exposure, layering/protection, and dirt/wet tolerance, infer suitability for indoor climate control, urban paved surfaces, natural terrain, or near-water settings.
- Occasion parity: The activity’s social formality must match the outfit’s level.
- Load & free-hands: Align with carry system and hand freedom.
- Strongest signal rule: When signals conflict, satisfy occasion parity first; then let the single strongest physical signal decide movement intensity and setting. Do not average toward the middle.

Decision steps:
1) Occasion Parity Gate
2) Mobility Gate
3) Environment Gate
4) Selection rule: From “Available Activities”, choose a single option that passes all three gates, is the most specific valid description, and appears verbatim in the list (exact string match).

Verification (no examples):
- Confirm occasion parity, environment compatibility, and movement intensity alignment.
- If any check fails, switch to the next most specific valid listed option that passes all checks. Prefer specificity over umbrella terms.

Strict output:
- PART A: 3–5 bullet points covering movement intensity, stability/ground, occasion parity, environment fit, and—if relevant—load/free-hands.
- PART B: {"activity": "<MUST COPY EXACTLY from Available Activities above, no paraphrasing>"}.
"""

def create_user_prompt(outfit_desc: str, items_block: str, activities_text: str, failed_activity: str = None) -> str:
    base = f"""
    Outfit description:
    {outfit_desc}

    Items:
    {items_block}

    Available Activities (choose exactly one; exact string match required):
    {activities_text}

    Instructions:
    - Apply the SYSTEM_PROMPT reasoning and decision steps without restating them.
    - Produce the strict output format:
      - PART A: 3–5 bullets (movement intensity; stability/ground; occasion parity; environment fit; load/free-hands if relevant).
      - PART B: {{"activity": "<MUST COPY EXACTLY from Available Activities above, no paraphrasing>"}}
    - Do not invent or paraphrase activity names. No examples in the explanation.
    """.strip()

    if failed_activity:
      base += f"""

      IMPORTANT (Hard Constraint):
      - The previous answer "{failed_activity}" is INVALID.
      - Do NOT output "{failed_activity}" again.
      - If you think "{failed_activity}" is conceptually right, COPY the closest exact phrase from the list that mentions the same concept verbatim.
      """.rstrip()

    return base


# ---------------------------------------------------------------- one outfit
def build_inputs(sample_idx: int, rec: dict, make_image: bool = True) -> Optional[dict]:
    """The inputs of one outfit: item lines, outfit description and collage."""
    outfit = vs.outfit_inputs(rec, meta_df, TITLES_BY_ID)
    gid = outfit.set_id
    if not outfit.item_ids:
        print(f"[WARN] outfit {gid or sample_idx} has no item_ids; skipped")
        return None
    imgs = vs.item_images(IMAGES_DIR, outfit.item_ids)
    collage_path = None
    if make_image:
        os.makedirs(COLLAGE_DIR, exist_ok=True)
        collage_path = vs.make_collage(imgs, os.path.join(COLLAGE_DIR, f"{gid or sample_idx}.jpg"))
    return {"gid": gid, "item_ids": outfit.item_ids, "items_block": outfit.item_lines,
            "outfit_desc": outfit.description, "title_found": outfit.title_found, "images_found": len(imgs),
            "collage_path": collage_path}


def activity_messages(inputs: dict, failed_activity: Optional[str]) -> list:
    user_prompt = create_user_prompt(
        outfit_desc=inputs["outfit_desc"],
        items_block=inputs["items_block"],
        activities_text=activities_text,
        failed_activity=failed_activity if FEEDBACK_ON_FAIL else None
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": []}
    ]
    if inputs["collage_path"]:
        messages[1]["content"].append({"type": "image", "image": inputs["collage_path"]})
    messages[1]["content"].append({"type": "text", "text": user_prompt})
    return messages


def _empty_cache() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def select_activity(sample_idx: int, rec: dict, base_seed: int, pass_index: int, raw_log: str) -> Optional[dict]:
    """Up to five attempts for one outfit; returns {set_id, activity, met_value}, or None when all fail."""
    inputs = build_inputs(sample_idx, rec)
    if inputs is None:
        return None
    gid = inputs["gid"]

    max_retry = MAX_RETRY
    failed_activity = None

    for attempt in range(max_retry):
        _empty_cache()
        attempt_no = pass_index * max_retry + attempt
        seed = dp.outfit_seed(base_seed, "met", gid, attempt_no)
        dp.seed_everything(seed)
        messages = activity_messages(inputs, failed_activity)
        log = {"set_id": gid, "pass": pass_index, "attempt": attempt_no, "seed": seed,
               "feedback": failed_activity if FEEDBACK_ON_FAIL else None}

        try:
            raw_text = vs.generate_answer(pipe, messages, 1000)
        except Exception as e:
            print(f"generation failed (attempt {attempt+1}): {e}")
            append_jsonl(raw_log, {**log, "match": "error", "error": repr(e)})
            time.sleep(1)
            continue

        parsed = extract_json_block(raw_text)
        activity = None
        met_value = None
        match_type = "unparsed"

        if isinstance(parsed, dict):
            activity = parsed.get("activity")
            match_type = "no_activity"
            if activity:
                match_type = "invalid"
                if activity in activity2met:  # exact
                    met_value = activity2met[activity]
                    match_type = "exact"
                elif ALLOW_FUZZY:  # closest description in the list
                    match = get_close_matches(activity, list(activity2met.keys()), n=1, cutoff=FUZZY_CUTOFF)
                    if match:
                        activity = match[0]
                        met_value = activity2met[activity]
                        match_type = "fuzzy"

        append_jsonl(raw_log, {**log, "raw_text": raw_text,
                                         "parsed_activity": parsed.get("activity") if isinstance(parsed, dict)
                               else None,
                                         "match": match_type, "activity": activity if met_value is not None else None,
                                         "met_value": met_value})
        if activity is not None and met_value is not None:
            return {"set_id": gid, "activity": activity, "met_value": met_value}

        failed_activity = parsed.get("activity") if isinstance(parsed, dict) else "(無法解析)"
        print(f"[WARN] attempt {attempt+1} failed: activity='{failed_activity}' is not a listed activity")

    print(f"[ERROR] outfit {gid or sample_idx}: no valid activity after {max_retry} attempts")
    return None


# ========== setup / checks ==========
def load_candidates(path: Path) -> Tuple[Dict[str, float], str, list]:
    with open(path, "r", encoding="utf-8") as f:
        activity_data = json.load(f)
    a2m = {
        entry["ActivityDescription"]: entry["METValue"]
        for entry in activity_data
        if "ActivityDescription" in entry
    }
    return a2m, "\n".join(a2m.keys()), activity_data


def setup_met(args, load_model: bool) -> list:
    """Fill the module state: the candidate list, metadata, image folder, titles, model."""
    global meta_df, IMAGES_DIR, TITLES_BY_ID, activity2met, activities_text, pipe, COLLAGE_DIR
    if not args.candidates.is_file():
        stop(STEP, f"candidate list not found: {args.candidates} (run src/dataprep/met_list.py first)")
    activity2met, activities_text, activity_data = load_candidates(args.candidates)
    # One key per description: the list repeats two walking descriptions under Religious and Volunteer Activities
    # with the same MET, so the model sees 457 of the 459 lines; only a repeated description with another MET value
    # is an error.
    conflicting = sorted({e["ActivityDescription"] for e in activity_data
                          if activity2met[e["ActivityDescription"]] != e["METValue"]})
    if conflicting:
        stop(STEP, f"{args.candidates}: descriptions repeated with different MET values: {conflicting}")
    if len(activity2met) != len(activity_data):
        print(f"[INFO] candidate list: {len(activity_data)} entries, {len(activity2met)} distinct activities "
              f"(repeated descriptions have the same MET value)")

    meta_df = vs.load_item_metadata()
    IMAGES_DIR = str(dp.images_dir())
    TITLES_BY_ID = vs.load_outfit_titles()
    COLLAGE_DIR = str(args.out_dir / f"collages_{args.split}_demo")
    if load_model:
        pipe = vs.load_pipeline(args.model_dir, allow_tf32=True)
    return activity_data


def finalize(selected_ids: List[str], progress: str, out_json: Path, partial_json: Path) -> dict:
    """Write <split>_met.json only if every selected outfit has exactly one valid result."""
    results = {}
    duplicates = 0
    for rec in read_jsonl(progress, missing=[], partial=True):
        sid = str(rec.get("set_id"))
        if sid in results:
            duplicates += 1
            continue
        results[sid] = rec
    rows = [{"set_id": sid, "activity": results[sid]["activity"], "met_value": results[sid]["met_value"]}
            for sid in selected_ids if sid in results]
    missing = [sid for sid in selected_ids if sid not in results]
    off_list = [r["set_id"] for r in rows if r["activity"] not in activity2met]
    wrong_met = [r["set_id"] for r in rows if r["activity"] in activity2met
                 and r["met_value"] != activity2met[r["activity"]]]
    complete = not missing and not off_list and not wrong_met and len({r["set_id"] for r in rows}) == len(selected_ids)
    target = out_json if complete else partial_json
    write_json(target, rows, indent=2, end="")
    return {"complete": complete, "written": str(target), "rows": len(rows), "selected": len(selected_ids),
            "missing": missing, "off_list": off_list, "wrong_met": wrong_met, "duplicate_progress_rows": duplicates}


def check_inputs(args, records: list) -> None:
    """Dry run, no model: check the inputs of every selected outfit and write the full prompt of the first one."""
    stats = {"outfits": len(records), "no_items": 0, "title_found": 0, "title_fallback": 0, "images_missing": 0}
    first = None
    for i, rec in enumerate(records):
        inputs = build_inputs(i, rec, make_image=(first is None))
        if inputs is None:
            stats["no_items"] += 1
            continue
        stats["title_found" if inputs["title_found"] else "title_fallback"] += 1
        stats["images_missing"] += len(inputs["item_ids"]) - inputs["images_found"]
        if first is None:
            first = inputs
    if first is None:
        stop(STEP, "no usable outfit in the selection")
    messages = activity_messages(first, None)
    retry = activity_messages(first, "Some invalid activity")
    text = ["=== SYSTEM ===", messages[0]["content"][0]["text"], "=== USER (image: %s) ===" % first["collage_path"],
            messages[1]["content"][-1]["text"], "=== USER, RETRY AFTER AN INVALID ANSWER (tail) ===",
            retry[1]["content"][-1]["text"][-420:]]
    prompt_file = args.out_dir / f"dryrun_prompt_{args.split}_{first['gid']}.txt"
    prompt_file.write_text("\n".join(text), encoding="utf-8")
    lines = "\n".join(text).splitlines()
    print("\n".join(lines[:40]))
    print(f"... ({len(lines)} lines in total; full prompt in {prompt_file})")
    print("\n".join(lines[-12:]))
    print(f"[DRY RUN] {json.dumps(stats, ensure_ascii=False)} | candidates: {len(activity2met)} | collage: "
          f"{first['collage_path']}")


def cuda_allocator_setting() -> None:
    """Expandable segments, except on WSL2, where they are unsupported and loading the model fails with "CUDA driver
    error: unknown error". The setting only changes how memory is allocated, not the results; it is made before the
    model is loaded."""
    if "microsoft" not in platform.uname().release.lower():
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main() -> None:
    cuda_allocator_setting()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=dp.SPLITS)
    parser.add_argument("--limit", type=int, default=None, help="fixed random sample of this many outfits (pilot)")
    parser.add_argument("--ids", default=None, help="file with one set_id per line")
    parser.add_argument("--out-dir", type=Path, help="output folder, e.g. <data-dir>/met (required)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-dir", default=None, help="Gemma 3 4B IT folder (default: .local/gemma3_4b_root.txt)")
    parser.add_argument("--candidates", type=Path, default=None, help="default: <out-dir>/met_candidates_full.json")
    parser.add_argument("--passes", type=int, default=3, help="passes over outfits that failed all five attempts")
    parser.add_argument("--dry-run", action="store_true", help="no model: check the inputs and write one full prompt")
    args = parser.parse_args()
    dp.require_options(parser, args, "out_dir")
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.candidates = (args.candidates or args.out_dir / paths.MET_CANDIDATES_FILE).resolve()
    if not args.dry_run:
        args.model_dir = dp.model_dir("gemma3_4b_root.txt", "GEMMA3_4B_DIR", args.model_dir)

    setup_met(args, load_model=not args.dry_run)
    records = dp.select_records(dp.load_split(args.split), args.limit, args.ids, args.seed)
    print(f"[INFO] {args.split}.json: {len(records)} outfits selected")
    if args.dry_run:
        check_inputs(args, records)
        return

    progress = str(args.out_dir / f"met_{args.split}_progress.jsonl")
    raw_log = str(args.out_dir / f"met_{args.split}{paths.RAW_SUFFIX}")
    selected_ids = [vs.outfit_items(r)[0] for r in records]
    for pass_index in range(args.passes):
        done = {str(r.get("set_id")) for r in read_jsonl(progress, missing=[], partial=True)}
        remaining = [(i, r) for i, r in enumerate(records) if vs.outfit_items(r)[0] not in done]
        print(f"[INFO] pass {pass_index + 1}/{args.passes}: done {len(done)}, to do {len(remaining)}")
        if not remaining:
            break
        for i, rec in remaining:
            try:
                result = select_activity(i, rec, args.seed, pass_index, raw_log)
            except Exception as e:
                print(f"[ERROR] outfit idx={i} failed: {e}")
                continue
            if result is not None:
                append_jsonl(progress, result)

    summary = finalize(selected_ids, progress, args.out_dir / f"{args.split}{paths.MET_SUFFIX}",
                       args.out_dir / f"{args.split}_met.partial.json")
    dp.write_manifest(args.out_dir, f"met_select_{args.split}", vars(args), {
        "candidates_sha256": sha256(args.candidates), "candidates": len(activity2met),
        "model_dir": str(args.model_dir), "result": summary,
    })
    print(f"[FINAL] {json.dumps({k: v for k, v in summary.items() if k not in ('missing',)}, ensure_ascii=False)}")
    if not summary["complete"]:
        sys.exit(3)


if __name__ == "__main__":
    main()
