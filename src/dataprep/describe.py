#!/usr/bin/env python3
"""Context-aware outfit descriptions (data-preparation step 5): Gemma 3 4B IT writes, for each outfit, a short title
that starts with its comfort temperature and combines the weather with the outfit's style or scene.

For each outfit the model receives the collage of its item images (4 columns of 224x224 tiles) and a prompt with the
comfort temperature, the CLO value and the original Polyvore title (title, else url_name, else the literal "None").
It runs through transformers' pipeline("image-text-to-text") in bfloat16 with TF32 allowed and max_new_tokens=100,
with its default generation settings; before every generation the random generators are seeded with
outfit_seed(seed, "describe", set_id, attempt) of src/dataprep/shared.py.

The first non-empty line of the answer is kept from its first "° C" on (degree spellings are normalised first), and
rebuilt with the outfit's own temperature as "<TSUB>° C, <description>", where <TSUB> has one decimal (19.0, 24.4,
-0.7). A description that cannot be read this way, or that does not start with its temperature, counts as a failed
attempt; --passes gives each outfit that many attempts, each with its own seed. Descriptions use only the final
temperature file (--temperature-dir), and --merge checks every prefix again.

Writes to --out-dir (e.g. <data-dir>/describe): descriptions_<split>.json (set_id -> {"title": ...}, saved every
--checkpoint-every outfits), describe_<split>_raw.jsonl (every model call), collages_<split>/ and
manifest_describe_<split>.json; with --merge, new_polyvore_outfit_titles.json with every split.

Usage:
    python src/dataprep/describe.py --split valid --temperature-dir DATA/temperature --out-dir DATA/describe --dry-run
    python src/dataprep/describe.py --split valid --temperature-dir DATA/temperature --out-dir DATA/describe
    python src/dataprep/describe.py --merge --temperature-dir DATA/temperature --out-dir DATA/describe
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from dataprep import vision_steps as vs  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import append_jsonl, read_json, read_jsonl, sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

IMAGES_DIR = None  # set in main(); read by build_collage
DELIMITER = "° C"


# ============================================================================== prompt and answer
def create_generation_prompt(temp: float, clo: float, desc: str) -> str:
    """The prompt of one outfit (its whitespace is part of the model input)."""
    prompt = f"""
    You are a fashion expert who writes creative, natural, and search-friendly outfit titles.

    Analyze the provided outfit image and the following contextual data to generate a new title.
    The title should sound like a phrase a user might type when searching for this kind of outfit online.

    **Outfit Data:**
    - **Recommended Temperature:** {temp:.1f}°C
    - **Clothing Insulation:** {clo:.2f} CLO
    - **Original Title:** {desc}

    **Guidelines:**
    1. Begin the title with the temperature, like "{int(round(temp, 0))}°C, ".
    2. Combine weather feeling and the outfit’s vibe or implied scene based on its visual cues (style, material, layering, color, accessories) into one concise, fluent sentence.
    3. Reflect practical logic between temperature, CLO value, and the outfit — as if you understand why these clothes match the weather and activity.
    4. The tone should be aspirational yet realistic, suitable for fashion recommendation platforms.
    5. Avoid listing exact items (e.g., "shirt", "pants"); focus on the style or scene instead .
    6. Output **only** the final title string, without any explanations or extra text.

    **Your Thought Process (implicit, do not include in output):**
    - Think about the thermal comfort logic: since the temperature is {temp:.1f}°C, imagine what it would actually feel like.
    - Consider how the {clo:.2f} CLO value supports comfort in that condition.
    - Infer a plausible scene primarily from visual cues in the outfit.
    - Your goal is to make the title sound like something users would actually search for when dressing for similar weather and activities.

    **Output:** A single English title that follows the above rules.
    """
    return prompt.strip()


def clean_model_output(raw_text: str, temp_text: str, delimiter: str = "° C") -> str | None:
    """The description of an answer, rebuilt as "<temp_text>° C, <description>", or None.

    1) every degree spelling ('℃', '°C', '°  C') becomes '° C';
    2) the text after the first '° C' is the description;
    3) without '° C', a leading temperature such as "-7°C" (and a comma) is removed instead.
    """
    if not raw_text:
        return None

    line = next((l.strip() for l in str(raw_text).splitlines() if l.strip()), "")
    if not line:
        return None

    norm = (line
            .replace("℃", "° C")
            .replace("°C", "° C")
            .replace("°  C", "° C")
           )

    idx = norm.find(delimiter)
    if idx >= 0:
        desc = norm[idx + len(delimiter):].lstrip(" ,，")
        return f"{temp_text}{delimiter}, {desc}" if desc else None

    m = re.match(r'^\s*[+-]?\d+(?:\.\d+)?\s*°\s*C\s*[,，]?\s*(.*)$', line)
    if m:
        desc = m.group(1).strip()
        return f"{temp_text}{delimiter}, {desc}" if desc else None

    return None


# ============================================================================== temperature prefix
def format_temp_text(tsub: float) -> str:
    """The temperature with one decimal. The temperatures are read with the json module: pandas' fast float parser
    would turn a stored -0.7 into -0.7000000000000001."""
    return f"{float(tsub):.1f}"


def prefix_ok(title: str, tsub: float) -> bool:
    """A kept description must start with the final temperature of its outfit."""
    return isinstance(title, str) and title.startswith(f"{format_temp_text(tsub)}{DELIMITER}, ")


def load_temperature_rows(temperature_dir: Path, split: str) -> list[dict]:
    path = temperature_dir / f"{split}{paths.TEMPERATURE_SUFFIX}"
    if not path.is_file():
        stop(STEP, f"{path} not found: run temperature.py first (descriptions use the final temperatures)")
    rows = read_json(path)
    ids = [str(r["set_id"]) for r in rows]
    if len(ids) != len(set(ids)):
        stop(STEP, f"{path} repeats set_ids; recompute it with temperature.py")
    return rows


def atomic_write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    write_json(tmp, obj, indent=2, end="")
    os.replace(tmp, path)


def load_results(out_json: Path, raw_log: Path) -> dict:
    """Resume: the last checkpoint plus every kept description logged after it."""
    results = {}
    if out_json.exists():
        try:
            results = read_json(out_json)
            print(f"loaded {len(results)} descriptions done before")
        except json.JSONDecodeError:
            print(f"[WARN] {out_json} cannot be read; the descriptions are taken from the call log")
            results = {}
    for rec in read_jsonl(raw_log, missing=[], partial=True):
        if rec.get("status") == "ok" and rec.get("set_id") not in results:
            results[rec["set_id"]] = {"title": rec["title"]}
    return results


def build_collage(set_id: str, set_id_to_items: dict, collage_dir: Path, existing_dir: Path | None) -> str | None:
    """An existing collage first (--existing-collage-dir), otherwise a new one in the collage folder."""
    if existing_dir is not None:
        existing_path = existing_dir / f"{set_id}.jpg"
        if existing_path.exists():
            return str(existing_path)
    item_ids = set_id_to_items.get(set_id)
    if not item_ids:
        return None
    return vs.make_collage(vs.item_images(IMAGES_DIR, item_ids), str(collage_dir / f"{set_id}.jpg"))


# ============================================================================== modes
def run_dry(args, rows, titles, set_id_to_items, collage_dir) -> int:
    report = []
    for i, row in enumerate(rows[: args.dry_run_n]):
        set_id = str(row["set_id"])
        collage = build_collage(set_id, set_id_to_items, collage_dir, args.existing_collage_dir)
        simple_desc = titles.get(set_id, "None")
        prompt = create_generation_prompt(row["TSUB_target_C"], row["total_clo"], simple_desc)
        size = Image.open(collage).size if collage else None
        n_items = len(set_id_to_items.get(set_id, []))
        report.append({"set_id": set_id, "items": n_items, "collage": collage, "collage_size": size,
                       "original_title": simple_desc, "TSUB_target_C": row["TSUB_target_C"],
                       "total_clo": row["total_clo"],
                       "prefix": f"{format_temp_text(row['TSUB_target_C'])}{DELIMITER}, ",
                       "complete": bool(collage) and simple_desc != "None" and row.get("TSUB_target_C") is not None})
        if i == 0:
            print("=" * 30, f"full prompt (set_id {set_id})", "=" * 30)
            print(prompt)
            print("=" * 80)
    for r in report:
        print(f"[DRY] {r['set_id']}: items {r['items']}, collage {r['collage_size']}, original title "
              f"{r['original_title'][:40]!r}, TSUB {r['TSUB_target_C']} -> prefix {r['prefix']!r}, complete "
              f"{r['complete']}")
    out = Path(args.out_dir) / f"dry_run_{args.split}.json"
    atomic_write_json(out, report)
    print(f"[DRY] {sum(r['complete'] for r in report)}/{len(report)} complete; report {out}")
    return 0 if all(r["complete"] for r in report) else 1


def run_generate(args, rows, titles, set_id_to_items, collage_dir) -> int:
    import torch
    out_dir = Path(args.out_dir)
    out_json = out_dir / f"descriptions_{args.split}.json"
    raw_log = out_dir / f"describe_{args.split}{paths.RAW_SUFFIX}"
    model_dir = dp.model_dir("gemma3_4b_root.txt", "GEMMA3_4B_DIR", args.model_dir)
    results = load_results(out_json, raw_log)
    pipe = vs.load_pipeline(model_dir, allow_tf32=True)
    counts = {"ok": 0, "no_title": 0, "prefix_mismatch": 0, "exception": 0, "no_items_or_collage": 0}
    since_checkpoint = 0

    for attempt in range(1, args.passes + 1):
        remaining = [r for r in rows if str(r["set_id"]) not in results]
        if not remaining:
            break
        print(f"\n--- pass {attempt}/{args.passes}: {len(remaining)} outfits to do ---")
        for row in remaining:
            set_id = str(row["set_id"])
            collage_path = build_collage(set_id, set_id_to_items, collage_dir, args.existing_collage_dir)
            if not collage_path:
                counts["no_items_or_collage"] += 1
                continue
            tsub, total_clo = row["TSUB_target_C"], row["total_clo"]
            simple_desc = titles.get(set_id, "None")  # the literal "None" when the outfit has no title
            user_prompt = create_generation_prompt(tsub, total_clo, simple_desc)
            messages = [{"role": "user", "content": [
                {"type": "image", "image": collage_path},
                {"type": "text", "text": user_prompt}
            ]}]
            seed = dp.outfit_seed(args.seed, "describe", set_id, attempt)
            dp.seed_everything(seed)
            started = time.time()
            raw_text, title, status, error = None, None, None, None
            try:
                raw_text = vs.generate_answer(pipe, messages, 100)
                title = clean_model_output(raw_text, format_temp_text(tsub))
                if not title:
                    status = "no_title"
                elif not prefix_ok(title, tsub):
                    status, title = "prefix_mismatch", None
                else:
                    status = "ok"
            except Exception as e:  # a failed attempt
                status, error = "exception", f"{type(e).__name__}: {e}"
                torch.cuda.empty_cache()
            counts[status] += 1
            append_jsonl(raw_log, {
                "set_id": set_id, "split": args.split, "attempt": attempt, "seed": seed,
                "TSUB_target_C": tsub, "total_clo": total_clo, "activity": row.get("activity"),
                "original_title": simple_desc, "collage": collage_path, "raw_text": raw_text,
                "title": title, "status": status, "error": error,
                "elapsed_sec": round(time.time() - started, 3),
            })
            if status == "ok":
                results[set_id] = {"title": title}
                since_checkpoint += 1
                if since_checkpoint >= args.checkpoint_every:
                    atomic_write_json(out_json, results)
                    since_checkpoint = 0
            else:
                print(f"[SKIP] set_id {set_id}: no valid title in pass {attempt} ({status})")

    atomic_write_json(out_json, results)
    wanted = {str(r["set_id"]) for r in rows}
    done = wanted & set(results)
    dp.write_manifest(out_dir, f"describe_{args.split}", vars(args), {
        "model_dir": str(model_dir),
        "generation": {"task": "image-text-to-text", "dtype": "bfloat16", "max_new_tokens": 100,
                       "sampling_arguments": "none (model defaults)",
                       "allow_tf32": True, "seed_rule": "outfit_seed(seed, 'describe', set_id, attempt)"},
        "temperature_file": str(args.temperature_dir / f"{args.split}{paths.TEMPERATURE_SUFFIX}"),
        "temperature_sha256": sha256(args.temperature_dir / f"{args.split}{paths.TEMPERATURE_SUFFIX}"),
        "counts": counts, "outfits_requested": len(wanted), "outfits_described": len(done),
        "outfits_without_description": sorted(wanted - done)[:50],
    })
    print(f"\n[DONE] {args.split}: {len(done)}/{len(wanted)} outfits; {out_json}")
    return 0 if len(done) == len(wanted) else 1


def run_merge(args) -> int:
    out_dir = Path(args.out_dir)
    merged, problems = {}, []
    for split in args.merge_splits:
        rows = load_temperature_rows(args.temperature_dir, split)
        path = out_dir / f"descriptions_{split}.json"
        desc = read_json(path) if path.exists() else {}
        temps = {str(r["set_id"]): r["TSUB_target_C"] for r in rows}
        missing = [s for s in temps if s not in desc]
        extra = [s for s in desc if s not in temps]
        mismatched = [s for s in temps if s in desc and not prefix_ok(desc[s]["title"], temps[s])]
        if missing and not args.partial:
            problems.append(f"{split}: {len(missing)} outfits without a description, e.g. {missing[:3]}")
        if extra:
            problems.append(f"{split}: {len(extra)} descriptions not in the temperature file, e.g. {extra[:3]}")
        if mismatched:
            problems.append(f"{split}: {len(mismatched)} descriptions do not start with their TSUB, e.g. "
                            f"{mismatched[:3]}")
        for s in temps:  # temperature-file order, split by split
            if s in desc:
                merged[s] = {"title": desc[s]["title"]}
        print(f"[MERGE] {split}: {sum(s in desc for s in temps)}/{len(temps)} descriptions")
    if problems:
        for p in problems:
            print("[ERROR]", p)
        return 1
    out = out_dir / paths.GENERATED_FILE
    atomic_write_json(out, merged)
    dp.write_manifest(out_dir, "describe_merge", vars(args), {"output": str(out), "output_sha256": sha256(out),
                                                                "descriptions": len(merged)})
    print(f"[OK] merged {len(merged)} descriptions -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    global IMAGES_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=dp.SPLITS)
    ap.add_argument("--temperature-dir", type=Path, required=True,
                    help="folder with {split}_temperature.json from temperature.py")
    ap.add_argument("--out-dir", type=Path, help="output folder, e.g. <data-dir>/describe (required)")
    ap.add_argument("--model-dir", help="Gemma 3 4B IT folder (default: .local/gemma3_4b_root.txt)")
    ap.add_argument("--limit", type=int, help="pilot: a fixed random sample of this many outfits of the split")
    ap.add_argument("--ids", help="file with one set_id per line")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--passes", type=int, default=3, help="attempts per outfit")
    ap.add_argument("--checkpoint-every", type=int, default=50)
    ap.add_argument("--existing-collage-dir", type=Path, help="use collages already made here when present")
    ap.add_argument("--dry-run", action="store_true", help="no model: build collages and prompts and check inputs")
    ap.add_argument("--dry-run-n", type=int, default=5)
    ap.add_argument("--merge", action="store_true",
                    help="combine descriptions_<split>.json into new_polyvore_outfit_titles.json")
    ap.add_argument("--merge-splits", nargs="+", default=list(dp.SPLITS), choices=dp.SPLITS)
    ap.add_argument("--partial", action="store_true", help="--merge: allow splits that are not complete (pilots)")
    args = ap.parse_args(argv)
    dp.require_options(ap, args, "out_dir")

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.merge:
        return run_merge(args)
    if not args.split:
        ap.error("--split is required unless --merge is given")

    IMAGES_DIR = str(dp.images_dir())
    records = dp.load_split(args.split)
    selected = {str(r.get("set_id")) for r in dp.select_records(records, args.limit, args.ids, args.seed)}
    rows = [r for r in load_temperature_rows(args.temperature_dir, args.split) if str(r["set_id"]) in selected]
    titles = vs.load_outfit_titles()
    set_id_to_items = {sid: iids for sid, iids in (vs.outfit_items(rec) for rec in records) if sid}
    collage_dir = Path(args.out_dir) / f"collages_{args.split}"
    collage_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.split}: {len(rows)} outfits (temperatures from {args.temperature_dir})")
    if args.dry_run:
        return run_dry(args, rows, titles, set_id_to_items, collage_dir)
    return run_generate(args, rows, titles, set_id_to_items, collage_dir)


if __name__ == "__main__":
    sys.exit(main())
