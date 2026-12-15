#!/usr/bin/env python3
"""CLO estimation for one split (data-preparation step 1): Gemma 3 4B IT estimates the total clothing insulation of
each outfit from its collage, its item list and two CLO reference tables.

For each outfit the model receives a collage of the item images (4 columns of 224x224 tiles), the outfit title, one
line per item (id, category, title), the reference tables ensemble_clo.json and single_items_clo.json (from
--clo-reference-dir, by default the data folder's clo_reference/ next to --out-dir: the output of
src/dataprep/clo_reference.py), and asks for a short reasoning block and <json>{"total_clo": number}</json>. The model runs
through transformers' pipeline("image-text-to-text") in bfloat16 with max_new_tokens=500 and its default generation
settings. Before every generation the random generators are seeded with outfit_seed(seed, "clo", set_id, attempt)
of src/dataprep/shared.py, so every answer can be generated again.

The value is read from the last JSON object; when it is missing or outside 0-3, from a text pattern ("total CLO
value: 1.15"); when neither gives a number at all, from a wider pattern that allows up to three words between
"total" and "CLO" ("Total estimated CLO value: 0.93"). A finite JSON value outside 0-3 is still written when no
pattern gives a value in range (src/dataprep/clo_outliers.py corrects such values later). Outfits without a value are
tried again in up to --max-rounds rounds, each attempt with a new attempt number and so a new seed; a run started
again continues from its own results file.

Writes to --out-dir (e.g. <data-dir>/clo):
  <split>_clo_results.jsonl   one {"set_id", "total_clo"} per outfit
  clo_<split>_raw.jsonl       every attempt: set_id, attempt, seed, parse branch, total_clo, in_range_0_3, the raw
                              model output, error
  collages_<split>_demo/      the collages given to the model
  manifest_clo_<split>.json   arguments, code version, software, inputs and counts

Usage:
    python src/dataprep/clo_estimate.py --split valid --out-dir DATA/clo --dry-run       # prompts only, no model
    python src/dataprep/clo_estimate.py --split train --out-dir DATA/clo --clo-reference-dir DATA/clo_reference
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from dataprep import vision_steps as vs  # noqa: E402
from common import paths  # noqa: E402

import pandas as pd  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import append_jsonl, read_json, read_jsonl, sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

# ---------------------------------------------------------------- module state
# The prompt functions read these module globals, which setup_clo() fills for one split.
pipe = None
meta_df: pd.DataFrame | None = None
IMAGES_DIR = ""
TITLES_BY_ID: Dict[str, str] = {}
ensemble_clo_text = ""
single_items_clo_text = ""
COLLAGE_DIR = ""

ENSEMBLE_CLO_JSON: Path | None = None  # the two CLO reference tables, set by use_reference_dir
SINGLE_CLO_JSON: Path | None = None


def reference_dir(args: argparse.Namespace) -> Path:
    """--clo-reference-dir, by default the data folder's own tables (<data-dir>/clo -> <data-dir>/clo_reference);
    the default is written into args, so the manifest records the folder used."""
    if args.clo_reference_dir is None:
        args.clo_reference_dir = args.out_dir.parent / paths.CLO_REFERENCE_FOLDER
    return args.clo_reference_dir


def use_reference_dir(ref_dir: Path) -> None:
    """Read the two CLO reference tables from ref_dir (the output of clo_reference.py)."""
    global ENSEMBLE_CLO_JSON, SINGLE_CLO_JSON
    ENSEMBLE_CLO_JSON, SINGLE_CLO_JSON = ref_dir / paths.ENSEMBLE_CLO, ref_dir / paths.SINGLE_ITEMS_CLO
    for p in (ENSEMBLE_CLO_JSON, SINGLE_CLO_JSON):
        if not p.is_file():
            stop(STEP, f"CLO reference table not found: {p} (src/dataprep/clo_reference.py builds the tables from "
                       "the CLO sources, docs/data.md)")


# ---------------------------------------------------------------- reading the model's answer
def last_json_object(s: str):
    """The last JSON object of the answer: inside <json>...</json>, else the last balanced {...}."""
    if not isinstance(s, str) or not s.strip():
        return None
    m = re.findall(r"<json>\s*(\{.*?\})\s*</json>", s, flags=re.DOTALL)
    candidates = m if m else []

    if not candidates:
        spans, stack = [], []
        for i, ch in enumerate(s):
            if ch == '{':
                stack.append(i)
            elif ch == '}' and stack:
                start = stack.pop()
                if not stack:
                    spans.append((start, i+1))
        candidates = [s[a:b] for (a,b) in spans]

    for raw in reversed(candidates):
        try:
            clean_raw = raw.strip().replace("“", '"').replace("”", '"')

            obj = json.loads(clean_raw)
            if isinstance(obj, dict):
                return obj
        except:  # noqa: E722  (any parse error: try the previous candidate)
            pass
    return None

def extract_reasoning(s: str) -> str:
    if not isinstance(s, str): return ""
    m = re.search(r"\[REASONING\](.*?)(?:<json>|\Z)", s, flags=re.DOTALL|re.IGNORECASE)
    if not m: return ""
    txt = re.sub(r"\s+", " ", m.group(1)).strip()
    return txt[:300]

def fallback_total_from_text(s: str) -> Optional[float]:
    if not isinstance(s, str): return None
    # "Estimated total CLO value: 1.15"
    m = re.search(r"(?i)total\s*clo(?:\s*value)?[^0-9]*([0-9]+(?:\.[0-9]+)?)", s)
    if m:
        try:
            val = float(m.group(1))
            return val
        except:  # noqa: E722
            return None
    return None

def fallback_total_from_text_wide(s: str) -> Optional[float]:
    """Like fallback_total_from_text, but allowing up to three words between "total" and "CLO"; used only when no
    other rule gives a number (an answer such as "Total estimated CLO value: 0.93")."""
    if not isinstance(s, str):
        return None
    m = re.search(r"(?i)total\s+(?:[a-z]+\s+){0,3}clo(?:\s*value)?[^0-9]*([0-9]+(?:\.[0-9]+)?)", s)
    return float(m.group(1)) if m else None


def _is_reasonable_total(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x) and 0.0 <= float(x) <= 3.0


# ---------------------------------------------------------------- prompt (its whitespace is part of the input)
SYSTEM_PROMPT = """You are a clothing thermal comfort expert.
    Your task is to estimate the total CLO insulation value of an outfit.

    Return exactly two blocks:
    [REASONING]
    - <=4 bullets, <=280 chars, no tables, no lists from data.
    - Briefly note included layers and ignored accessories.

    <json>{"total_clo": number}</json>
    Only one JSON object. Do not echo inputs.
    """


# ---------------------------------------------------------------- setup
def setup_clo(split: str, out_dir: Path, model_dir: Path | None = None, load_model: bool = True) -> None:
    """Fill the module state for one split: reference tables, metadata, image folder, titles, model."""
    global pipe, meta_df, IMAGES_DIR, TITLES_BY_ID, ensemble_clo_text, single_items_clo_text, COLLAGE_DIR
    ensemble_clo_text = json.dumps(read_json(ENSEMBLE_CLO_JSON), ensure_ascii=False)
    single_items_clo_text = json.dumps(read_json(SINGLE_CLO_JSON), ensure_ascii=False)
    meta_df = vs.load_item_metadata()
    IMAGES_DIR = str(dp.images_dir())
    TITLES_BY_ID = vs.load_outfit_titles()
    COLLAGE_DIR = str(Path(out_dir) / f"collages_{split}_demo")
    if load_model:
        pipe = vs.load_pipeline(model_dir, allow_tf32=False)


def clo_messages(sample_idx: int, rec: dict):
    """The model input of one outfit: item lines, outfit description, collage and prompt (the whitespace of the
    prompt is part of the input and is kept exactly)."""
    outfit = vs.outfit_inputs(rec, meta_df, TITLES_BY_ID)
    gid, item_ids = outfit.set_id, outfit.item_ids
    if not item_ids:
        print(f"[WARN] outfit {gid or sample_idx} has no item_ids; skipped")
        return gid, None, None, {}
    outfit_desc, items_block = outfit.description, outfit.item_lines
    imgs = vs.item_images(IMAGES_DIR, item_ids)
    ALL = None
    if imgs:
        os.makedirs(COLLAGE_DIR, exist_ok=True)
        ALL = vs.make_collage(imgs, os.path.join(COLLAGE_DIR, f"{gid or sample_idx}.jpg"))


    # ---- Prompt ----
    USER_PROMPT = (
    f"""
    Outfit description: {outfit_desc}

    Items:
    {items_block}

    Reference CLO knowledge:
    Ensemble CLO values:
    {ensemble_clo_text}

    Single item CLO values:
    {single_items_clo_text}

    Now, estimate the total CLO value of this outfit.
    Return two blocks exactly:
    [REASONING] <=4 bullets, <=280 chars.
    <json>"""
        + '{"total_clo": number}'
        + """</json>
    """
    )


    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": []}
    ]
    if ALL:
        messages[1]["content"].append({"type": "image","image": ALL})
    messages[1]["content"].append({"type": "text", "text": USER_PROMPT})
    info = {"n_items": len(item_ids), "n_images": len(imgs), "collage": ALL,
            "title_found": outfit.title_found, "outfit_desc": outfit_desc,
            "missing_metadata": sum(it["title"] == "(missing)" for it in outfit.items)}
    return gid, messages, USER_PROMPT, info


def parse_clo(raw_text: str) -> Tuple[Optional[float], str]:
    """The value read from an answer and the rule that produced it: json, fallback, fallback_wide,
    json_out_of_range (a finite value outside 0-3) or fail."""
    parsed = last_json_object(raw_text)
    total_clo = parsed.get("total_clo") if isinstance(parsed, dict) else None
    method = "json" if _is_reasonable_total(total_clo) else None

    if not _is_reasonable_total(total_clo):
        cand = fallback_total_from_text(raw_text)
        if _is_reasonable_total(cand):
            total_clo = cand
            method = "fallback"
    if method is None and not (isinstance(total_clo, (int, float)) and math.isfinite(total_clo)):
        cand = fallback_total_from_text_wide(raw_text)
        if _is_reasonable_total(cand):
            total_clo = cand
            method = "fallback_wide"
    if method is None:
        # a finite value outside 0-3 is still written when no fallback gives one in range
        method = "json_out_of_range" if isinstance(total_clo, (int, float)) and math.isfinite(total_clo) else "fail"
    return total_clo, method


def estimate_outfit(sample_idx: int, rec: dict, *, seed: int, attempt, stage: str = "clo") -> dict:
    """Generate and read the answer of one outfit; return the attempt record (the caller writes the files)."""
    gid, messages, _, info = clo_messages(sample_idx, rec)
    result = {"set_id": gid, "attempt": attempt, "seed": None, "parse": "fail", "total_clo": None,
              "in_range_0_3": False, "raw_output": "", "error": None, "collage": info.get("collage")}
    if messages is None:
        result["error"] = "no item_ids"
        return result

    seed_value = dp.outfit_seed(seed, stage, gid, attempt)
    dp.seed_everything(seed_value)
    result["seed"] = seed_value

    raw_text = ""
    try:
        raw_text = vs.generate_answer(pipe, messages, 500)
    except Exception as e:
        print(f"[ERROR] generation failed: {e}")
        result["error"] = f"{type(e).__name__}: {e}"
        return result

    total_clo, method = parse_clo(raw_text)
    result.update(raw_output=raw_text, parse=method, total_clo=total_clo,
                  in_range_0_3=_is_reasonable_total(total_clo), reasoning=extract_reasoning(raw_text))
    if not (isinstance(total_clo, (int, float)) and math.isfinite(total_clo)):
        result["total_clo"] = None
    return result


# ---------------------------------------------------------------- main loop
def is_finite_num(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def completed_set_ids(results_path: Path) -> set:
    """The outfits done already: a line with a finite total_clo, or with status "failed"."""
    completed = set()
    for data in read_jsonl(results_path, missing=[], partial=True):
        if isinstance(data, dict) and "set_id" in data:
            if is_finite_num(data.get("total_clo")):
                completed.add(str(data["set_id"]))
            elif data.get("status") == "failed":
                completed.add(str(data["set_id"]))
    return completed


def attempts_so_far(raw_path: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for r in read_jsonl(raw_path, missing=[], partial=True):
        counts[str(r.get("set_id"))] = counts.get(str(r.get("set_id")), 0) + 1
    return counts


def write_prompts(records: list[dict], split: str, out_dir: Path, n: int) -> None:
    """Dry run: build collages and full prompts for the first n outfits without loading the model."""
    dry = out_dir / "dry_run"
    dry.mkdir(parents=True, exist_ok=True)
    summary = []
    for idx, rec in enumerate(records[:n]):
        gid, messages, user_prompt, info = clo_messages(idx, rec)
        if messages is None:
            summary.append({"set_id": gid, "error": "no item_ids"})
            continue
        prompt_file = dry / f"prompt_{gid}.txt"
        prompt_file.write_text("[SYSTEM]\n" + SYSTEM_PROMPT + "\n[USER]\n" + user_prompt
                               + ("\n[IMAGE] " + str(info["collage"]) if info["collage"] else "\n[IMAGE] none"),
                               encoding="utf-8")
        summary.append({"set_id": gid, **{k: v for k, v in info.items() if k != "outfit_desc"},
                        "outfit_desc": info["outfit_desc"], "prompt_file": str(prompt_file)})
    write_json(dry / f"dry_run_{split}.json", summary, indent=2, end="")
    ok = [s for s in summary if "error" not in s]
    print(f"[DRY-RUN] {len(ok)}/{len(summary)} outfits built; images {sum(s['n_images'] for s in ok)}/"
          f"{sum(s['n_items'] for s in ok)} items; titles found {sum(s['title_found'] for s in ok)}/{len(ok)}; "
          f"missing metadata {sum(s['missing_metadata'] for s in ok)}")
    if ok:
        first = ok[0]
        print(f"[DRY-RUN] example set_id={first['set_id']} collage={first['collage']}")
        print(Path(first["prompt_file"]).read_text(encoding="utf-8")[:1500])
    print(f"[DRY-RUN] summary -> {dry / f'dry_run_{split}.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=dp.SPLITS)
    ap.add_argument("--limit", type=int, help="pilot: fixed random sample of this many outfits (seed --seed)")
    ap.add_argument("--ids", help="file with one set_id per line (overrides --limit)")
    ap.add_argument("--out-dir", type=Path, help="output folder, e.g. <data-dir>/clo (required)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-dir", help="Gemma 3 4B IT folder (default: .local/gemma3_4b_root.txt or $GEMMA3_4B_DIR)")
    ap.add_argument("--max-rounds", type=int, default=3, help="rounds over the outfits still without a value")
    ap.add_argument("--dry-run", action="store_true", help="build collages and prompts only; no model")
    ap.add_argument("--clo-reference-dir", type=Path, default=None,
                    help="folder with ensemble_clo.json and single_items_clo.json (default: clo_reference/ next to "
                         "--out-dir, written by src/dataprep/clo_reference.py)")
    ap.add_argument("--dry-run-n", type=int, default=5, help="outfits shown by --dry-run (first n of the selection)")
    args = ap.parse_args()
    dp.require_options(ap, args, "out_dir")
    use_reference_dir(reference_dir(args))

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    records = dp.select_records(dp.load_split(args.split), args.limit, args.ids, args.seed)
    print(f"[INFO] disjoint {args.split}: {len(records)} outfits selected")

    if args.dry_run:
        setup_clo(args.split, out_dir / "dry_run", load_model=False)
        write_prompts(records, args.split, out_dir, args.dry_run_n)
        return

    model_dir = dp.model_dir("gemma3_4b_root.txt", "GEMMA3_4B_DIR", args.model_dir)
    setup_clo(args.split, out_dir, model_dir, load_model=True)

    results_path = out_dir / f"{args.split}{paths.CLO_RESULTS_SUFFIX}"
    raw_path = out_dir / f"clo_{args.split}{paths.RAW_SUFFIX}"
    # a new results file, or the one of an interrupted run of this step (never results from elsewhere)
    if not results_path.exists():
        results_path.write_text("", encoding="utf-8")
        print(f"[INFO] new file: {results_path}")

    completed = completed_set_ids(results_path)
    already_done = len([r for r in records if str(r.get("set_id")) in completed])
    remaining = [r for r in records if str(r.get("set_id")) not in completed]
    tries = attempts_so_far(raw_path)
    print(f"[INFO] done: {already_done}, to do now: {len(remaining)}, selected: {len(records)}")

    from tqdm import tqdm
    written = 0
    index_of = {str(r.get("set_id")): i for i, r in enumerate(records)}
    for round_no in range(1, args.max_rounds + 1):
        if not remaining:
            break
        failed = []
        with tqdm(total=len(remaining), desc=f"CLO {args.split} round {round_no}") as pbar:
            for rec in remaining:
                gid = str(rec.get("set_id"))
                attempt = tries.get(gid, 0)
                tries[gid] = attempt + 1
                try:
                    res = estimate_outfit(index_of[gid], rec, seed=args.seed, attempt=attempt)
                except Exception as e:  # an outfit that fails is retried in the next round
                    print(f"[WARN] outfit {gid} failed: {e}")
                    res = {"set_id": gid, "attempt": attempt, "parse": "fail", "total_clo": None,
                           "in_range_0_3": False, "raw_output": "", "error": f"{type(e).__name__}: {e}"}
                append_jsonl(raw_path, res)                      # every attempt, failed ones included
                if is_finite_num(res.get("total_clo")):
                    append_jsonl(results_path, {"set_id": res["set_id"], "total_clo": res["total_clo"]})
                    written += 1
                else:
                    failed.append(rec)
                pbar.update(1)
        remaining = failed
        print(f"[INFO] round {round_no}: still without a value {len(remaining)}")

    print(f"\n[FINAL] written now {written}, done {already_done + written}/{len(records)}; still without a value "
          f"{len(remaining)}")
    dp.write_manifest(out_dir, f"clo_{args.split}", vars(args), extra={
        "model_dir": str(model_dir),
        "model_sha256_list": (dp.LOCAL / "gemma3_4b_sha256.txt").read_text(encoding="utf-8")
        if (dp.LOCAL / "gemma3_4b_sha256.txt").is_file() else None,
        "inputs": {"clo_reference_dir": str(args.clo_reference_dir),
                   paths.ENSEMBLE_CLO: sha256(ENSEMBLE_CLO_JSON),
                   paths.SINGLE_ITEMS_CLO: sha256(SINGLE_CLO_JSON),
                   "split_file": sha256(dp.split_file(args.split))},
        "generation": {"task": "image-text-to-text", "dtype": "bfloat16", "max_new_tokens": 500,
                       "sampling": "model default (not set)", "seed_rule": "outfit_seed(seed, 'clo', set_id, attempt)"},
        "counts": {"selected": len(records), "done_before": already_done, "written_now": written,
                   "still_failed": len(remaining)},
        "still_failed_set_ids": [str(r.get("set_id")) for r in remaining],
        "outputs": {"results": str(results_path), "raw": str(raw_path), "collages": COLLAGE_DIR},
    })


if __name__ == "__main__":
    main()
