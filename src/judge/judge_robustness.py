#!/usr/bin/env python3
"""Prompt robustness of the LLM judges: the 150-outfit sample, the re-scoring runs and their comparison.

  sample   from the two formal score files: the percentile rank of each judge's score, combined_rank (their mean)
           and rank_gap (their difference); 75 outfits from the bottom 20 % and 75 from the top 20 % of combined_rank
           with rank_gap <= 0.35 (pandas .sample(random_state=42)), shuffled -> prompt_robustness_sample_ids.csv
           (utf-8-sig). Ties in combined_rank are ordered by outfit number, so the sample is the same on every CPU.
  run      re-score the 150 outfits with one judge and one system prompt:
             P0   the formal prompt again (the repeat P0-R2)
             P1   the "change" prompt (sections reordered)
             P2   the "conservative" prompt (P0 plus conservative clauses)
           with the generation settings of the formal run. A record is written for every answer, also for one that
           cannot be parsed (with raw_output and parse_error), but only a parsed one counts as done: up to
           --max-rounds passes (default 2). A run started again continues, but only with the C*, descriptions and
           sample it was started with; it reads only a frozen data folder (--dry-run and --allow-unfrozen skip that).
  compare  |repeat - formal| per outfit (each outfit's last record) -> ..._compare<suffix>.csv, and the mean, median,
           maximum and SD of the differences and how many are within 0.05 and 0.10. --formal-scores names the formal
           scores when --out-dir holds only a re-scoring; a missing input stops the command.

The re-scoring finds the answer's JSON object by brace counting from the first '{' (else up to the last '}') and also
accepts the key "access" for "answer"; the checklist lines, the collage index, the messages and the model call
are those of the formal scoring (judge_score.py), from src/judge/shared.py.

Usage:
    TORS_DATA_DIR=DATA python src/judge/judge_robustness.py sample
    TORS_DATA_DIR=DATA python src/judge/judge_robustness.py run --judge gemma --prompt P0
    TORS_DATA_DIR=DATA python src/judge/judge_robustness.py compare --judge gemma --prompt P0
    TORS_DATA_DIR=DATA python src/judge/judge_robustness.py compare --judge gemma --prompt P0 --out-dir NEW \\
        --formal-scores FILE
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Dict, List

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from judge import shared  # noqa: E402
from common import judge_paths  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import append_jsonl, read_jsonl, sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

dp = shared.dp

RANDOM_SEED = 42
N_PER_GROUP = 75
MAX_RANK_GAP = 0.35


# ---------------------------------------------------------------- sample
def load_score_jsonl(path: Path, name: str):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)

            if obj.get("score") is None:
                continue

            rows.append({
                "id": str(obj["id"]),
                f"score_{name}": float(obj["score"]),
                f"text_{name}": obj.get("text", ""),
                f"feedback_{name}": obj.get("feedback", ""),
                f"rewrite_{name}": obj.get("rewrite", "")
            })

    df = pd.DataFrame(rows)
    print(f"{name}: rows={len(df)}, unique_id={df['id'].nunique()}")
    print(df[f"score_{name}"].describe())
    return df


def draw_group(base: pd.DataFrame, group: str, end: str):
    """One group of the sample: the outfits of `base` (one end of the combined ranking) whose two judges' ranks are at
    most MAX_RANK_GAP apart, and N_PER_GROUP of them drawn with RANDOM_SEED."""
    pool = base[base["rank_gap"] <= MAX_RANK_GAP].copy()
    print(f"\n{group.capitalize()} base:", len(base))
    print(f"{group.capitalize()} pool after rank_gap filter:", len(pool))
    if len(pool) < N_PER_GROUP:
        raise ValueError(
            f"fewer than {N_PER_GROUP} outfits in the {group} group: {len(pool)}. "
            f"Relax MAX_RANK_GAP (now {MAX_RANK_GAP}), e.g. to 0.40."
        )
    sample = pool.sample(n=N_PER_GROUP, random_state=RANDOM_SEED).assign(
        group=group,
        sample_rule=f"{end} 20% by combined_rank with rank_gap <= {MAX_RANK_GAP}"
    )
    return pool, sample


def make_sample(QWEN_SCORE_PATH: Path, GEMMA_SCORE_PATH: Path, OUT_SAMPLE_PATH: Path):
    """The 150-outfit sample; tied combined ranks are ordered by outfit number (a stable sort)."""
    qwen_df = load_score_jsonl(QWEN_SCORE_PATH, "qwen")
    gemma_df = load_score_jsonl(GEMMA_SCORE_PATH, "gemma")

    df = qwen_df.merge(gemma_df, on="id", how="inner")
    print("\nids scored by both Qwen and Gemma:", len(df))

    df["rank_qwen"] = df["score_qwen"].rank(pct=True, method="average")
    df["rank_gemma"] = df["score_gemma"].rank(pct=True, method="average")
    df["combined_rank"] = (df["rank_qwen"] + df["rank_gemma"]) / 2
    df["rank_gap"] = (df["rank_qwen"] - df["rank_gemma"]).abs()

    df = df.assign(_id_number=df["id"].astype("int64"))
    df_sorted = df.sort_values(["combined_rank", "_id_number"], kind="mergesort").drop(
        columns="_id_number").reset_index(drop=True)

    n = len(df_sorted)
    bottom_n = int(n * 0.20)
    top_n = int(n * 0.20)

    low_pool, sample_low = draw_group(df_sorted.iloc[:bottom_n].copy(), "low", "bottom")
    high_pool, sample_high = draw_group(df_sorted.iloc[-top_n:].copy(), "high", "top")

    sample_df = pd.concat([sample_low, sample_high], ignore_index=True)
    sample_df = sample_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    assert sample_df["id"].nunique() == len(sample_df), "repeated ids in the sample"

    keep_cols = ["id", "group", "sample_rule", "score_qwen", "score_gemma", "rank_qwen", "rank_gemma",
                 "combined_rank", "rank_gap", "text_qwen"]
    sample_df[keep_cols].to_csv(OUT_SAMPLE_PATH, index=False, encoding="utf-8-sig")
    print("\nsample done:", len(sample_df), "->", OUT_SAMPLE_PATH)
    print(sample_df.groupby("group")[["score_qwen", "score_gemma"]].mean())
    return {"common_ids": len(df), "low_pool": len(low_pool), "high_pool": len(high_pool), "sampled": len(sample_df)}


# ---------------------------------------------------------------- run
def robustness_answer(img_path, desc: str) -> Dict[str, Any]:
    """The judge's parsed answer for one outfit under the robustness prompt (the model call of the formal scoring);
    an answer that cannot be parsed is kept with its error. The GPU memory cache is emptied after every call."""
    import torch
    try:
        raw_output = shared.model_answer(img_path, desc)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    try:
        return json.loads(shared.first_object_or_rest(raw_output))
    except Exception as e:
        return {"decisions": None, "feedback": None, "rewrite": None, "raw_output": raw_output, "parse_error": str(e)}


def sample_ids(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [str(row["id"]) for row in csv.DictReader(f)]


def rescore(args) -> int:
    if not args.dry_run:  # the formal re-scoring reads a frozen data folder (src/dataprep/data_freeze.py)
        dp.require_frozen(args.data_dir, f"prompt robustness {args.prompt} (judge_robustness.py run)",
                          args.allow_unfrozen)
    out_dir = args.out_dir or shared.judge_dir(args.data_dir, args.judge)
    out_dir.mkdir(parents=True, exist_ok=True)
    checklist = args.checklist or out_dir / judge_paths.checklist_name(args.judge)
    sample_path = args.sample or args.data_dir / paths.JUDGE_FOLDER / judge_paths.ROBUSTNESS_SAMPLE
    for p in (checklist, sample_path):
        if not p.is_file():
            stop(STEP, f"not found: {p}")
    C_star = shared.load_checklist(checklist)
    shared.SYSTEM_PROMPT_TEMPLATE = shared.phase3_system_prompt(args.prompt, shared.format_checklist_for_prompt(C_star))

    ids = sample_ids(sample_path)
    id2text_raw = shared.load_descriptions(args.data_dir)
    shared.build_collage_index(args.data_dir)
    pairs, missing_text, missing_img = [], [], []
    for sid in ids:
        raw = id2text_raw.get(sid)
        if raw is None:
            missing_text.append(sid)
            continue
        img_path = shared.find_image_path_fast(sid)
        if img_path is None:
            missing_img.append(sid)
            continue
        pairs.append({"id": sid, "image_path": img_path, "text": shared.extract_desc(raw)})
    print(f"[INFO] sampled pairs to score = {len(pairs)} / {len(ids)}")
    if missing_text or missing_img:
        stop(STEP, f"missing text {missing_text[:10]} / image {missing_img[:10]}")

    suffix = judge_paths.ROBUSTNESS_SUFFIX[args.prompt]
    out_path = out_dir / judge_paths.robustness_name(args.judge, suffix)
    if args.dry_run:
        msgs = shared.scoring_messages(f"<image {pairs[0]['image_path']}>", pairs[0]["text"])
        p = out_dir / f"robustness_{args.prompt}{shared.DRY_RUN_SUFFIX}"
        write_json(p, msgs, indent=2, end="")
        print(f"[DRY RUN] {p}")
        return 0

    shared.guard_inputs(out_path, {"checklist_sha256": sha256(checklist),
                                   "descriptions_sha256": sha256(shared.descriptions_file(args.data_dir)),
                                   "sample_sha256": sha256(sample_path)})
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    path = shared.judge_model_dir(args.judge, args.model_dir)
    shared.M_score, shared.processor = shared.load_model(args.judge, path)
    t0 = time.time()
    processed, unparsed = score_rounds(pairs, out_path, args.max_rounds)
    if unparsed:
        print(f"[WARN] {len(unparsed)} outfits still without a parsed score after {args.max_rounds} rounds "
              f"(first {unparsed[:5]}); run the same command again to retry them")
    shared.write_judge_manifest(out_dir, f"judge_{args.judge}_robustness_{args.prompt}", vars(args), {
        "model": shared.model_record(args.judge, path), "prompt": args.prompt,
        "system_prompt_file": shared.PHASE3_PROMPTS[args.prompt],
        "inputs": {"sample": str(sample_path), "sample_sha256": sha256(sample_path),
                   "checklist": str(checklist), "checklist_sha256": sha256(checklist),
                   "descriptions": sha256(shared.descriptions_file(args.data_dir))},
        "processed_now": processed, "unparsed": unparsed, "elapsed_sec": round(time.time() - t0, 1),
        "output": str(out_path),
    })
    return 0


def score_rounds(pairs: List[dict], out_path: Path, max_rounds: int) -> tuple[int, list]:
    """Up to max_rounds passes over the outfits without a parsed score (only parsed records count as done).
    Returns the number of model calls and the outfits still unparsed."""
    completed_ids = {str(o["id"]) for o in read_jsonl(out_path, missing=[], partial=True) if "id" in o
                     and o.get("score") is not None}
    print("[INFO] already completed robustness ids =", len(completed_ids))
    processed = 0
    for round_no in range(1, max_rounds + 1):
        todo = [ex for ex in pairs if ex["id"] not in completed_ids]
        if not todo:
            break
        print(f"[INFO] round {round_no}: {len(todo)} outfits to score")
        processed += score_round(todo, out_path, completed_ids)
    return processed, [ex["id"] for ex in pairs if ex["id"] not in completed_ids]


def score_round(todo: List[dict], out_path: Path, completed_ids: set) -> int:
    """One pass over the outfits not yet scored."""
    processed = 0
    for ex in todo:
        gid = ex["id"]
        step_start = time.time()
        result = robustness_answer(ex["image_path"], ex["text"])
        step_elapsed = time.time() - step_start
        decisions = result.get("decisions", [])
        s_n = (shared.checklist_score(decisions, shared.weight_map, shared.TOTAL_WEIGHT)
               if isinstance(decisions, list) and decisions else None)
        out_obj = {"id": gid, "run_tag": judge_paths.ROBUSTNESS_RUN, "text": ex["text"],
                   "image_path": str(ex["image_path"]),
                   "score": s_n, "decisions": decisions if decisions else None,
                   "feedback": result.get("feedback"), "rewrite": result.get("rewrite"), "elapsed_sec": step_elapsed}
        if "raw_output" in result:
            out_obj["raw_output"] = result["raw_output"]
            out_obj["parse_error"] = result.get("parse_error")
        append_jsonl(out_path, out_obj)
        if s_n is not None:
            completed_ids.add(gid)
        processed += 1
        print(f"[RESULT] id={gid} score={s_n} time={step_elapsed:.2f}s")
    return processed


# ---------------------------------------------------------------- compare
def read_jsonl_by_id(path: Path):
    records = read_jsonl(path, missing=None)
    if records is None:
        print("[WARN] file not found:", path)
        return {}
    return {str(obj["id"]): obj for obj in records if "id" in obj}


def compare_with_formal(args) -> int:
    out_dir = args.out_dir or shared.judge_dir(args.data_dir, args.judge)
    suffix = judge_paths.ROBUSTNESS_SUFFIX[args.prompt]
    sample_path = args.sample or args.data_dir / paths.JUDGE_FOLDER / judge_paths.ROBUSTNESS_SAMPLE
    ORIGINAL_JSONL = args.formal_scores or out_dir / f"{judge_paths.scores_stem(args.judge)}.jsonl"
    OUT_JSONL = out_dir / judge_paths.robustness_name(args.judge, suffix)
    COMPARE_CSV = out_dir / judge_paths.robustness_name(args.judge, suffix, compare=True)
    if not ORIGINAL_JSONL.is_file():
        stop(STEP, f"formal scores not found: {ORIGINAL_JSONL}; after a re-scoring in another --out-dir, "
                   "name them with --formal-scores. Nothing written.")
    if not OUT_JSONL.is_file():
        stop(STEP, f"re-scoring output not found: {OUT_JSONL} (run with the same --judge, --prompt and "
                   "--out-dir first). Nothing written.")
    ids = sample_ids(sample_path)
    orig = read_jsonl_by_id(ORIGINAL_JSONL)
    repeat = read_jsonl_by_id(OUT_JSONL)
    comparison_rows = []
    diffs = []
    for sid in ids:
        o = orig.get(sid)
        r = repeat.get(sid)
        o_score = o.get("score") if o else None
        r_score = r.get("score") if r else None
        diff = abs(float(r_score) - float(o_score)) if o_score is not None and r_score is not None else None
        if diff is not None:
            diffs.append(diff)
        comparison_rows.append({
            "id": sid,
            "original_score": o_score,
            "repeat_score": r_score,
            "abs_diff": diff,
            "within_0_05": (diff <= 0.05) if diff is not None else None,
            "within_0_10": (diff <= 0.10) if diff is not None else None,
        })
    with COMPARE_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f,
                                fieldnames=["id", "original_score", "repeat_score", "abs_diff", "within_0_05",
                                            "within_0_10"])
        writer.writeheader()
        writer.writerows(comparison_rows)
    print("[INFO] wrote compare csv:", COMPARE_CSV)
    print("[INFO] original matched:", sum(1 for sid in ids if sid in orig), "/", len(ids))
    print("[INFO] repeat matched:", sum(1 for sid in ids if sid in repeat), "/", len(ids))
    if diffs:
        print(f"mean abs diff   = {mean(diffs):.4f}")
        print(f"median abs diff = {median(diffs):.4f}")
        print(f"max abs diff    = {max(diffs):.4f}")
        print(f"std abs diff    = {pstdev(diffs):.4f}" if len(diffs) > 1 else "std abs diff    = 0.0000")
        print(f"within 0.05     = {sum(d <= 0.05 for d in diffs)} / {len(diffs)}")
        print(f"within 0.10     = {sum(d <= 0.10 for d in diffs)} / {len(diffs)}")
    else:
        print("[WARN] no comparable scores yet. Run the scoring step first.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sample", "run", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--sample", type=Path,
                       help=f"sample CSV (default <data folder>/judge/{judge_paths.ROBUSTNESS_SAMPLE})")
        if name == "sample":
            p.add_argument("--if-missing", action="store_true", help="do nothing when the sample CSV exists")
        else:
            p.add_argument("--judge", required=True, choices=sorted(shared.JUDGES))
            p.add_argument("--prompt", required=True, choices=list(shared.PHASE3_PROMPTS))
            p.add_argument("--out-dir", type=Path, help="default <data folder>/judge/<judge folder>")
        if name == "compare":
            p.add_argument("--formal-scores", type=Path,
                           help="the formal phase-3 scores (default <out-dir>/phase3_scores_<tag>.jsonl); needed when "
                                "--out-dir holds only a re-scoring")
        if name == "run":
            p.add_argument("--checklist", type=Path, help="C* (default <out-dir>/checklist_C_star_<tag>.json)")
            p.add_argument("--model-dir")
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--max-rounds", type=int, default=2, help="passes over outfits without a parsed score")
            p.add_argument("--allow-unfrozen", action="store_true", help="run without a data freeze (tests)")
    args = ap.parse_args()
    args = dp.with_data_dir(args, "sample", f"the prompt robustness (judge_robustness.py {args.cmd})")
    if args.cmd == "sample":
        out = args.sample or args.data_dir / paths.JUDGE_FOLDER / judge_paths.ROBUSTNESS_SAMPLE
        if args.if_missing and out.is_file() and out.stat().st_size > 0:
            return 0
        out.parent.mkdir(parents=True, exist_ok=True)
        q, g = (shared.judge_dir(args.data_dir, j) / f"{judge_paths.scores_stem(j)}.jsonl" for j in ("qwen", "gemma"))
        info = make_sample(q, g, out)
        shared.write_judge_manifest(out.parent, "judge_robustness_sample", vars(args), {
            "inputs": {"qwen": sha256(q), "gemma": sha256(g)}, "counts": info,
            "output": str(out), "output_sha256": sha256(out)})
        return 0
    return rescore(args) if args.cmd == "run" else compare_with_formal(args)


if __name__ == "__main__":
    sys.exit(main())
