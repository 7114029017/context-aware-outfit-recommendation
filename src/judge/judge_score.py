#!/usr/bin/env python3
"""LLM judge phase 3: score every description with the weighted checklist C* (the manuscript's Algorithm 1).

The judge gets the formal system prompt P0 with C* (configs/prompts/judge/phase3_system_P0.txt; each item as
"- [<id>] (weight=<w>, category=<c>) <text>") and a user turn with the collage and the description (phase3_user.txt),
and answers YES or NO for every item, with feedback and a rewrite. Every floating-point input tensor is cast to
float16; decoding is greedy (max_new_tokens=15000, min_new_tokens=130, top_p=1.0, top_k=0, repetition_penalty=1.05),
one outfit at a time, with TF32 on. The answer's JSON object is found by a ```json block, else brace counting from the
first '{', else the last '}'. The score is the weighted share of YES over the whole C* (a missing answer counts as
NO). Outfits are scored in the order of the descriptions file; the collages are looked up in
collages_{test,valid,train}_demo.

Every model call, parsed or not, is appended to phase3_scores_<tag>_raw.jsonl with the raw answer. An outfit whose
answer cannot be parsed gets no record in the scores file and is tried again after the pass (--max-rounds); greedy
decoding gives the same answer again unless the environment changed, so the raw log explains a remaining failure. A
run started again continues after the ids already in the scores file, but only with the C* and the descriptions it was
started with (phase3_scores_<tag>_inputs.json). A full run stops when a description has no collage and reads only a
frozen data folder; pilots (--limit, --ids, --max-examples, --dry-run) and --allow-unfrozen skip the freeze check.

Writes to <data folder>/judge/<Gemma3|Qwen3_Instruct>/ (or --out-dir): phase3_scores_<tag>.jsonl (one
{"id", "text", "score", "decisions", "feedback", "rewrite"} per outfit), phase3_scores_<tag>_raw.jsonl,
phase3_scores_<tag>_inputs.json and manifest_judge_<judge>_phase3.json.

Usage:
    TORS_DATA_DIR=DATA python src/judge/judge_score.py --judge qwen
    TORS_DATA_DIR=DATA python src/judge/judge_score.py --judge gemma --limit 20 --out-dir PILOT
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from judge import shared  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import append_jsonl, read_jsonl, sha256, write_json  # noqa: E402
from common import judge_paths  # noqa: E402
from common import paths  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

dp = shared.dp


# ---------------------------------------------------------------- model call
def call_scoring_model(img_path: str, desc: str):
    """The judge's answer for one outfit: (parsed object, raw output); {"raw_output": ...} when it cannot be parsed."""
    raw_output = shared.model_answer(img_path, desc)
    try:
        js_block = shared.code_block_or_object(raw_output)
        obj = json.loads(js_block)
        return obj, raw_output
    except Exception as e:
        debug_output = raw_output[-500:] if len(raw_output) > 500 else raw_output
        print(f"[WARN] the JSON cannot be parsed: {e}")
        print(f"[DEBUG] end of the raw output: ...{debug_output}")
        return {"raw_output": raw_output}, raw_output


# ---------------------------------------------------------------- setup
def make_pairs(id2text_raw: dict) -> tuple[list, list]:
    pairs, missing_img_ids = [], []
    for k, raw in id2text_raw.items():
        desc = shared.extract_desc(raw)
        img_path = shared.find_image_path_fast(k)
        if img_path is None:
            missing_img_ids.append(k)
            continue
        pairs.append({"id": str(k), "image_path": img_path, "text": desc})
    return pairs, missing_img_ids


def completed(path: Path) -> set:
    return {str(o["id"]) for o in read_jsonl(path, missing=[], partial=True) if "id" in o}


def score_one(ex: dict, out_path: Path, raw_path: Path, attempt: int) -> bool:
    gid = ex["id"]
    step_start = time.time()
    try:
        result, raw_output = call_scoring_model(ex["image_path"], ex["text"])
        error = None
    except Exception as e:
        result, raw_output, error = {}, None, repr(e)
        print(f"[ERROR] id={gid} the model call failed: {e}")
    step_elapsed = time.time() - step_start
    decisions = result.get("decisions", [])
    s_n = (shared.checklist_score(decisions, shared.weight_map, shared.TOTAL_WEIGHT)
           if isinstance(decisions, list) and decisions else None)
    append_jsonl(raw_path, {"id": gid, "attempt": attempt, "score": s_n, "elapsed_sec": round(step_elapsed, 2),
                               "raw_output": raw_output, "error": error})
    if s_n is None:
        print(f"\n[WARN] ID: {gid} finished without a score (s_n is None); not saved.")
        return False
    out_obj = {"id": gid, "text": ex["text"], "score": s_n, "decisions": decisions if decisions else None,
               "feedback": result.get("feedback"), "rewrite": result.get("rewrite")}
    append_jsonl(out_path, out_obj)
    print(f"[RESULT] ID: {gid} Score: {s_n:.4f} Time: {step_elapsed:.2f}s")
    return True


def outfits_to_score(args: argparse.Namespace) -> tuple[list[dict], list[str]]:
    """The outfits to score (id, collage, description) and the descriptions without a collage, of the subset of --ids
    or --limit when one is given; stops when a description has no collage (except in a dry run)."""
    id2text_raw = shared.load_descriptions(args.data_dir)
    shared.build_collage_index(args.data_dir)
    pairs, missing = make_pairs(id2text_raw)
    print(f"[INFO] ids in the collage index = {len(shared.collage_index)}; descriptions with a collage = {len(pairs)}; "
          f"without = {len(missing)}")
    if missing:
        print("  e.g. missing ids:", missing[:10])
    if args.ids or args.limit:
        keep = {str(r["set_id"])
                for r in dp.select_records([{"set_id": k} for k in id2text_raw], args.limit, args.ids, args.seed)}
        missing = [k for k in missing if k in keep]
        pairs = [p for p in pairs if p["id"] in keep]
        print(f"[INFO] subset: {len(pairs)} outfits")
    if missing and not args.dry_run:
        stop(STEP, f"{len(missing)} descriptions have no collage (first {missing[:5]}); "
                   "the CLO step writes clo/collages_<split>_demo for every outfit")
    return pairs, missing


def scoring_rounds(todo: list[dict], out_path: Path, raw_path: Path, max_rounds: int,
                   max_examples: int | None) -> tuple[list[dict], int, int]:
    """Scores the outfits of todo, then again those still without a score, for at most max_rounds passes and at most
    max_examples outfits; returns the outfits still without a score and the numbers processed and written."""
    import torch
    processed = written = 0
    for round_no in range(1, max_rounds + 1):
        failed = []
        for ex in todo:
            if max_examples is not None and processed >= max_examples:
                print(f"[INFO] --max-examples {max_examples} reached; this pass stops.")
                break
            ok = score_one(ex, out_path, raw_path, attempt=round_no)
            written += ok
            if not ok:
                failed.append(ex)
            processed += 1
            gc.collect()
            torch.cuda.empty_cache()
        todo = failed
        print(f"[INFO] round {round_no}: still without a score {len(todo)}")
        if not todo or (max_examples is not None and processed >= max_examples):
            break
    return todo, processed, written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--judge", required=True, choices=sorted(shared.JUDGES))
    ap.add_argument("--out-dir", type=Path, help="default <data folder>/judge/<judge folder>")
    ap.add_argument("--checklist", type=Path, help="C* (default <out-dir>/checklist_C_star_<tag>.json)")
    ap.add_argument("--limit", type=int, help="pilot: fixed random sample of this many outfits (seed --seed)")
    ap.add_argument("--ids", help="file with one set_id per line")
    ap.add_argument("--seed", type=int, default=42, help="only for --limit")
    ap.add_argument("--max-examples", type=int, help="stop after this many outfits")
    ap.add_argument("--max-rounds", type=int, default=2, help="passes over outfits without a score")
    ap.add_argument("--model-dir",
                    help="judge model folder (default .local/<judge root file> or the environment variable)")
    ap.add_argument("--dry-run", action="store_true", help="write the full prompt of the first outfit; no model")
    ap.add_argument("--allow-unfrozen", action="store_true",
                    help="run without a data freeze (tests; not the formal run)")
    args = dp.with_data_dir(ap.parse_args(), "out_dir", "the judge scoring (judge_score.py)")
    if not (args.dry_run or args.limit or args.ids or args.max_examples):
        dp.require_frozen(args.data_dir, "judge scoring (judge_score.py)", args.allow_unfrozen)

    out_dir = args.out_dir or shared.judge_dir(args.data_dir, args.judge)
    out_dir.mkdir(parents=True, exist_ok=True)
    checklist = args.checklist or out_dir / judge_paths.checklist_name(args.judge)
    if not checklist.is_file():
        stop(STEP, f"C* not found: {checklist} (judge_checklist.py --phase 2)")
    C_star = shared.load_checklist(checklist)
    shared.SYSTEM_PROMPT_TEMPLATE = shared.phase3_system_prompt("P0", shared.format_checklist_for_prompt(C_star))
    print(f"[INFO] C* items = {len(C_star)}, total weight = {shared.TOTAL_WEIGHT}")

    pairs, missing = outfits_to_score(args)

    out_path = out_dir / f"{judge_paths.scores_stem(args.judge)}.jsonl"
    raw_path = out_dir / f"{judge_paths.scores_stem(args.judge)}{paths.RAW_SUFFIX}"
    if args.dry_run:
        ex = pairs[0]
        msgs = shared.scoring_messages(f"<image {ex['image_path']}>", ex["text"])
        write_json(out_dir / "phase3_dry_run_messages.json", msgs, indent=2, end="")
        print(f"[DRY RUN] {out_dir / 'phase3_dry_run_messages.json'}")
        return 0

    shared.guard_inputs(out_path, {"checklist_sha256": sha256(checklist),
                                   "descriptions_sha256": sha256(shared.descriptions_file(args.data_dir))})
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    path = shared.judge_model_dir(args.judge, args.model_dir)
    shared.M_score, shared.processor = shared.load_model(args.judge, path)
    print("[INFO] M_score & processor loaded:", path)

    done_before = completed(out_path)
    print("[INFO] outfits scored before =", len(done_before))
    t0 = time.time()
    todo = [p for p in pairs if p["id"] not in done_before]
    todo, processed, written = scoring_rounds(todo, out_path, raw_path, args.max_rounds, args.max_examples)
    elapsed = time.time() - t0
    done = completed(out_path)
    print(f"\n[DONE] processed {processed}, written {written}; in total {len(done)}/{len(pairs)}; "
          f"still without a score {len(todo)}")
    shared.write_judge_manifest(out_dir, f"judge_{args.judge}_phase3", vars(args), {
        "model": shared.model_record(args.judge, path),
        "prompt": "P0",
        "inputs": {"descriptions": sha256(shared.descriptions_file(args.data_dir)),
                   "checklist": str(checklist), "checklist_sha256": sha256(checklist),
                   "checklist_items": len(C_star), "total_weight": shared.TOTAL_WEIGHT},
        "generation": {"max_new_tokens": 15000, "min_new_tokens": 130, "do_sample": False, "top_p": 1.0,
                       "top_k": 0, "repetition_penalty": 1.05, "input_float_dtype": "float16", "tf32": True,
                       "batch_size": 1},
        "counts": {"pairs": len(pairs), "missing_collage": len(missing), "done_before": len(done_before),
                   "processed_now": processed, "written_now": written, "done_total": len(done),
                   "still_without_score": len(todo)},
        "still_without_score_ids": [p["id"] for p in todo],
        "elapsed_sec": round(elapsed, 1),
        "outputs": {"scores": str(out_path), "raw": str(raw_path)},
    })
    return 0 if not todo else 1


if __name__ == "__main__":
    sys.exit(main())
