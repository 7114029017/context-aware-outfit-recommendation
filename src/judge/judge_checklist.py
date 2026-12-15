#!/usr/bin/env python3
"""LLM judge phases 1 and 2: the general checklist C and the weighted checklist C* (the manuscript's Algorithm 1).

Phase 1 gives the judge six example descriptions with their collages and asks for a general checklist C; phase 2
gives six examples and C and asks for the weighted checklist C*. The messages: the system prompt
(configs/prompts/judge/phase1_system.txt, phase2_system.txt); the user turn holds the task brief (phase1_task_brief.txt,
phase2_intro.txt), then the image and "Example {idx} description: {desc}" of each example, and in phase 2
"General checklist C from Phase 1:\n" + json.dumps(C, ensure_ascii=False, indent=2). Decoding is greedy (top_p=1.0;
phase 2 also min_new_tokens=100, top_k=0), with max_new_tokens 1000 / 1200 (Gemma) and 10000 / 30000 (Qwen); the
inputs are not cast. The checklist is the first JSON object of the answer (Qwen phase 2: after the thinking block,
preferring a ```json block); an answer that cannot be parsed stops the step (exit 1) and stays in the _raw.txt file.

Few-shot examples: --examples thesis (default) uses the six ids the thesis's runs used for each judge and phase
(JUDGES in shared.py), with the descriptions of the data folder; --examples seed:<n> shuffles all ids with
random.Random(n). The first six ids in that order that have a collage are used.

Writes to <data folder>/judge/<Gemma3|Qwen3_Instruct>/ (or --out-dir): checklist_C_<tag>.json or
checklist_C_star_<tag>.json, the raw answer (<name>_raw.txt) and manifest_judge_<judge>_phase<n>.json.

Usage:
    TORS_DATA_DIR=DATA python src/judge/judge_checklist.py --judge qwen --phase 1
    TORS_DATA_DIR=DATA python src/judge/judge_checklist.py --judge qwen --phase 2
    TORS_DATA_DIR=DATA python src/judge/judge_checklist.py --judge gemma --phase 1 --dry-run   # prompt only
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from judge import shared  # noqa: E402
from common import judge_paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

dp = shared.dp

# filled by main
IMAGE_DIRS: list[str] = []
NUM_EXAMPLES = 6


# ---------------------------------------------------------------- helpers


def find_image_path(img_id: str):
    key = str(img_id)
    # first "<id>.<ext>"
    for d in IMAGE_DIRS:
        for ext in shared.POSSIBLE_EXTS:
            p = os.path.join(d, key + ext)
            if os.path.exists(p):
                return p
    # then any file name that contains the id
    for d in IMAGE_DIRS:
        if not os.path.isdir(d):
            continue
        for fname in os.listdir(d):
            if key in fname:
                ext = os.path.splitext(fname)[1].lower()
                if ext in shared.POSSIBLE_EXTS:
                    return os.path.join(d, fname)
    return None


# ---------------------------------------------------------------- examples
def example_order(id2text: dict, judge: str, phase: int, spec: str) -> list[str]:
    """The order in which ids are tried; the first NUM_EXAMPLES with a collage are used."""
    if spec == "thesis":
        ids = shared.JUDGES[judge][f"phase{phase}_examples"]
        missing = [k for k in ids if k not in id2text]
        if missing:
            stop(STEP, f"example ids without a description in this data folder: {missing}")
        return list(ids)
    if spec.startswith("seed:"):
        all_ids = list(id2text.keys())
        random.Random(int(spec.split(":", 1)[1])).shuffle(all_ids)
        return all_ids
    stop(STEP, f"--examples must be thesis or seed:<n>, got {spec!r}")


def select_prompt_examples(id2text: dict, order: list[str]) -> tuple[list[dict], int]:
    """The first NUM_EXAMPLES ids (in order) whose collage exists."""
    example_batch = []
    miss_cnt = 0
    for k in order:
        if len(example_batch) >= NUM_EXAMPLES:
            break
        img_path = find_image_path(k)
        if img_path is None:
            miss_cnt += 1
            continue
        raw_entry = id2text[k]
        desc_text = shared.extract_desc(raw_entry)
        example_batch.append({"id": str(k), "image_path": img_path, "text": desc_text})
    return example_batch, miss_cnt


def build_messages(phase: int, example_batch: list[dict], C_obj: dict | None = None, load_images: bool = True):
    """The system message and the user turn of phase 1 or 2 (images as files, or as text for a dry run)."""
    from PIL import Image
    if phase == 1:
        system_prompt = shared.prompt_text("phase1_system.txt")
        user_content = [{"type": "text", "text": shared.prompt_text("phase1_task_brief.txt")}]
    else:
        system_prompt = shared.prompt_text("phase2_system.txt")
        user_content = [{"type": "text", "text": shared.prompt_text("phase2_intro.txt")}]
    for idx, ex in enumerate(example_batch, start=1):
        img = Image.open(ex["image_path"]).convert("RGB") if load_images else f"<image {ex['image_path']}>"
        desc = ex["text"]
        user_content.append({"type": "image", "image": img})
        user_content.append({"type": "text", "text": f"Example {idx} description: {desc}"})
    if phase == 2:
        CHECKLIST_JSON = json.dumps(C_obj, ensure_ascii=False, indent=2)
        user_content.append({"type": "text", "text": "General checklist C from Phase 1:\n" + CHECKLIST_JSON})
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": user_content},
    ]


def generate(model, processor, messages: list, judge: str, phase: int) -> str:
    """The answer of the judge (greedy decoding; phase 2 also min_new_tokens=100, top_k=0)."""
    import torch
    max_new = shared.JUDGES[judge][f"phase{phase}_max_new_tokens"]
    if phase == 1:
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, top_p=1.0)
    else:
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new, min_new_tokens=100, do_sample=False,
                                 top_p=1.0, top_k=0)
    return processor.decode(out[0][input_len:], skip_special_tokens=True)


def parse(raw_output: str, judge: str, phase: int) -> dict:
    """The checklist object of the answer; raises when it cannot be parsed."""
    if judge == "qwen" and phase == 2:
        return shared.thinking_answer_json(raw_output)
    return json.loads(shared.outer_braces(raw_output))


def main() -> int:
    global IMAGE_DIRS
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--judge", required=True, choices=sorted(shared.JUDGES))
    ap.add_argument("--phase", required=True, type=int, choices=[1, 2])
    ap.add_argument("--out-dir", type=Path, help="default <data folder>/judge/<judge folder>")
    ap.add_argument("--examples", default="thesis", help="thesis (the ids the thesis's runs used) or seed:<n>")
    ap.add_argument("--checklist-c", type=Path, help="phase 2 input (default <out-dir>/checklist_C_<tag>.json)")
    ap.add_argument("--model-dir",
                    help="judge model folder (default .local/<judge root file> or the environment variable)")
    ap.add_argument("--dry-run", action="store_true", help="write the prompt text only; no model")
    ap.add_argument("--allow-unfrozen", action="store_true",
                    help="run without a data freeze (tests; not the formal run)")
    ap.add_argument("--if-missing", action="store_true", help="do nothing when the checklist exists")
    args = dp.with_data_dir(ap.parse_args(), "out_dir", "the judge checklists (judge_checklist.py)")
    out_dir = args.out_dir or shared.judge_dir(args.data_dir, args.judge)
    done = out_dir / judge_paths.checklist_name(args.judge, args.phase)
    if args.if_missing and done.is_file() and done.stat().st_size > 0:
        return 0
    if not args.dry_run:
        dp.require_frozen(args.data_dir, f"judge checklist phase {args.phase} (judge_checklist.py)",
                          args.allow_unfrozen)

    j = shared.JUDGES[args.judge]
    out_dir.mkdir(parents=True, exist_ok=True)
    name = done.stem
    IMAGE_DIRS = shared.image_dirs(args.data_dir, ("train", "valid", "test"))   # phases 1-2 order

    id2text = shared.load_descriptions(args.data_dir)
    print("[INFO] ids in the descriptions file =", len(id2text))
    order = example_order(id2text, args.judge, args.phase, args.examples)
    example_batch, miss_cnt = select_prompt_examples(id2text, order)
    if len(example_batch) < NUM_EXAMPLES:
        stop(STEP, f"only {len(example_batch)} examples with a collage (missing {miss_cnt}); "
                   "the CLO step makes the collages (clo/collages_<split>_demo)")
    for ex in example_batch:
        print(f"- id={ex['id']}  image_path={ex['image_path']}")

    C_obj = None
    c_path = None
    if args.phase == 2:
        c_path = args.checklist_c or out_dir / judge_paths.checklist_name(args.judge, 1)
        if not c_path.is_file():
            stop(STEP, f"checklist C not found: {c_path} (run --phase 1 first)")
        with open(c_path, "r", encoding="utf-8") as f:
            C_obj = json.load(f)

    if args.dry_run:
        messages = build_messages(args.phase, example_batch, C_obj, load_images=False)
        text = json.dumps(messages, ensure_ascii=False, indent=2)
        (out_dir / f"{name}{shared.DRY_RUN_SUFFIX}").write_text(text, encoding="utf-8")
        print(f"[DRY RUN] messages written to {out_dir / f'{name}{shared.DRY_RUN_SUFFIX}'}")
        return 0

    path = shared.judge_model_dir(args.judge, args.model_dir)
    print("[INFO] loading the model:", j["model_id"], path)
    model, processor = shared.load_model(args.judge, path)
    messages = build_messages(args.phase, example_batch, C_obj)
    t0 = time.time()
    raw_output = generate(model, processor, messages, args.judge, args.phase)
    elapsed = time.time() - t0
    (out_dir / f"{name}_raw.txt").write_text(raw_output, encoding="utf-8")
    print("\n=== [DEBUG] raw model output ===")
    print(raw_output)
    try:
        obj = parse(raw_output, args.judge, args.phase)
    except Exception as e:
        print(f"\n[ERROR] the JSON cannot be parsed: {e}; raw output kept in {out_dir / f'{name}_raw.txt'}")
        return 1
    if not isinstance(obj, dict) or not obj.get("checklist"):
        print("[ERROR] the answer has no 'checklist' key")
        return 1
    out_path = done
    write_json(out_path, obj, indent=2, end="")
    print(f"\n[INFO] saved: {out_path} ({len(obj['checklist'])} items)")
    for item in obj["checklist"]:
        print("-", item.get("id", "?"), "| w =", item.get("weight", "-"), "|", item.get("text", ""))
    shared.write_judge_manifest(out_dir, f"judge_{args.judge}_phase{args.phase}", vars(args), {
        "model": shared.model_record(args.judge, path),
        "examples": [{"id": ex["id"], "image_path": ex["image_path"]} for ex in example_batch],
        "inputs": {"descriptions": sha256(shared.descriptions_file(args.data_dir)),
                   "checklist_C": sha256(c_path) if c_path else None},
        "generation": {"max_new_tokens": j[f"phase{args.phase}_max_new_tokens"], "do_sample": False, "top_p": 1.0,
                       **({"min_new_tokens": 100, "top_k": 0} if args.phase == 2 else {})},
        "elapsed_sec": round(elapsed, 2),
        "outputs": {"checklist": str(out_path), "sha256": sha256(out_path),
                    "items": len(obj["checklist"]),
                    "total_weight": sum(float(i.get("weight", 1)) for i in obj["checklist"]) if args.phase == 2
                    else None},
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
