"""Shared parts of the LLM-judge steps: the two judges, the model loading, the prompts, the paths, the run records
and the parsing of the answers.

The judges score every context-aware description with a weighted checklist in three phases (the manuscript's
Algorithm 1): phase 1 drafts a general checklist C from six example descriptions and their collages, phase 2 weighs it
into C*, phase 3 scores every description against C* (src/judge/judge_checklist.py, judge_score.py). The prompt
robustness re-scores a fixed sample of 150 descriptions with other system prompts (judge_robustness.py). The prompts
are in configs/prompts/judge/; prompts, message layouts and generation settings are those of the thesis's judge runs.
Every step keeps the raw model output and writes a manifest (arguments, model files, inputs, software).

Inputs (from the data folder, TORS_DATA_DIR):
  describe/new_polyvore_outfit_titles.json        the descriptions to judge ({set_id: {"title": ...}})
  clo/collages_{test,valid,train}_demo/<id>.jpg   the outfit collages (made by the CLO step)
Outputs: <data folder>/judge/<Gemma3|Qwen3_Instruct>/.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from common import judge_paths  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256, write_json  # noqa: E402

JUDGE_PROMPTS = paths.JUDGE_PROMPTS

# The two judges. Pinned revisions (configs/models.tsv): the model snapshots found with the thesis's judge runs.
# phase<n>_examples: the six few-shot examples of phases 1 and 2, the ids the thesis's runs used (they shuffled the
# ids without a seed and printed the ones they used); judge_checklist.py --examples seed:<n> draws others.
def judge_settings(model: str, model_class: str, env: str, max_new_tokens: tuple[int, int],
                   examples: tuple[list[str], list[str]]) -> dict:
    """A judge: its model (the row `model` of configs/models.tsv), the transformers class, the environment variable
    of its folder, and per phase the token limit and the few-shot examples."""
    row = paths.model(model)
    return {"model_id": row["repository"], "revision": row["revision"], "model_class": model_class,
            "local_file": row["local_file"], "env": env,
            "phase1_max_new_tokens": max_new_tokens[0], "phase2_max_new_tokens": max_new_tokens[1],
            "phase1_examples": examples[0], "phase2_examples": examples[1]}


JUDGES = {
    "gemma": judge_settings("gemma27b", "Gemma3ForConditionalGeneration", "GEMMA3_27B_JUDGE_DIR", (1000, 1200), (
        ["201448106", "217528465", "220792957", "224537665", "129489923", "224929699"],
        ["158534978", "28890480", "215180532", "143118861", "223584741", "225334785"])),
    "qwen": judge_settings("qwen", "Qwen3VLForConditionalGeneration", "QWEN3_VL_32B_DIR", (10000, 30000), (
        ["206157336", "130093555", "223243618", "223365598", "209723756", "225102267"],
        ["187943855", "200892458", "206660564", "182644406", "224657449", "180584157"])),
}

# Phase 3 system prompts (configs/prompts/judge/phase3_system_<name>.txt). P0 is the formal prompt; P1 and P2 are the
# variants of the prompt-robustness analysis.
PHASE3_PROMPTS = {
    "P0": "phase3_system_P0.txt",  # the formal prompt (re-scoring with it is the repeat P0-R2)
    "P1": "phase3_system_P1.txt",  # the "change" prompt (sections reordered)
    "P2": "phase3_system_P2.txt",  # the "conservative" prompt (P0 plus conservative clauses)
}
# Output names of the robustness runs: common/judge_paths.robustness_name with judge_paths.ROBUSTNESS_SUFFIX.
DRY_RUN_SUFFIX = "_dry_run_messages.json"  # <name><suffix>: the messages a dry run would send


def prompt_text(name: str) -> str:
    return (JUDGE_PROMPTS / name).read_text(encoding="utf-8")


def phase3_system_prompt(prompt: str, checklist_block: str) -> str:
    """The phase-3 system prompt with C*; the prompt file holds {checklist_block} as its only placeholder."""
    return prompt_text(PHASE3_PROMPTS[prompt]).replace("{checklist_block}", checklist_block)


def phase3_user_text(desc: str) -> str:
    return prompt_text("phase3_user.txt").replace("{desc}", desc)


# ---------------------------------------------------------------- paths
def judge_dir(data_dir: Path, judge: str) -> Path:
    return Path(data_dir) / paths.JUDGE_FOLDER / judge_paths.FOLDERS[judge]


def descriptions_file(data_dir: Path) -> Path:
    return Path(data_dir) / paths.DESCRIBE_FOLDER / paths.GENERATED_FILE


def image_dirs(data_dir: Path, order: tuple[str, ...]) -> list[str]:
    """The collage folders of the CLO step (clo/collages_<split>_demo), in the given order."""
    return [str(paths.clo_collages(data_dir, split)) for split in order]


def judge_model_dir(judge: str, cli_value: str | None) -> Path:
    j = JUDGES[judge]
    return dp.model_dir(j["local_file"], j["env"], cli_value)


def load_model(judge: str, path: Path):
    """The model with from_pretrained(dtype="auto", device_map="auto").eval() and its processor, from local files only
    (the pinned revision, downloaded by scripts/download.sh)."""
    import torch
    import transformers
    import importlib.util
    if importlib.util.find_spec("accelerate") is None:  # transformers needs it for device_map
        stop(None, "the package accelerate is not installed; loading the model with device_map needs it: "
                   "pip install accelerate==1.11.0 (environment/requirements.txt)")
    from transformers import AutoProcessor
    cls = getattr(transformers, JUDGES[judge]["model_class"])
    use_cuda = torch.cuda.is_available()
    model = cls.from_pretrained(str(path), device_map="auto" if use_cuda else "cpu", dtype="auto",
                                local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
    return model, processor


def model_record(judge: str, path: Path) -> dict:
    """Which weights were used: the folder, its config, and the revision file written at download time."""
    rec = {"model_id": JUDGES[judge]["model_id"], "expected_revision": JUDGES[judge]["revision"],
           "model_dir": str(path)}
    for name in ("config.json", "generation_config.json", "chat_template.json", "chat_template.jinja",
                 "tokenizer_config.json", "preprocessor_config.json"):
        p = Path(path) / name
        if p.is_file():
            rec[f"sha256:{name}"] = sha256(p)
    rec["downloaded_revision"] = paths.downloaded_revision(path)
    return rec


def load_descriptions(data_dir: Path) -> dict:
    path = descriptions_file(data_dir)
    if not path.is_file():
        stop(None, f"descriptions not found: {path} (data preparation step 5)")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def guard_inputs(out_path: Path, inputs: dict) -> None:
    """Resume an output file only with the inputs it was started with.

    Scoring resumes from the ids already in the output, so a later session with another C*, other descriptions
    or another sample would add its scores to the same file. The first session records the inputs next to the
    file (<name>_inputs.json); a later session with different inputs stops. A run with other inputs needs its own
    --out-dir."""
    side = out_path.with_name(out_path.stem + "_inputs.json")
    has_records = out_path.is_file() and out_path.stat().st_size > 0
    if side.is_file() and has_records:
        old = json.loads(side.read_text(encoding="utf-8"))
        changed = sorted(k for k in inputs if old.get(k) != inputs[k])
        if changed:
            stop(None, f"{out_path} was started with other inputs ({', '.join(changed)}, recorded in {side.name}); "
                       "use another --out-dir for a run with other inputs, or move the old outputs away")
        return
    if has_records:
        print(f"[WARN] {out_path.name} has records from before the inputs were recorded; recording the current inputs")
    # no records yet (or the old output was moved away): nothing can be mixed, record this session's inputs
    side.parent.mkdir(parents=True, exist_ok=True)
    write_json(side, inputs, indent=2, ensure_ascii=True)


def write_judge_manifest(out_dir: Path, step: str, args: dict, extra: dict | None = None) -> Path:
    """The manifest of a judge step. --if-missing (whether the entry script runs the step at all) is not an argument
    of its outputs and is not recorded."""
    args = {k: v for k, v in args.items() if k != "if_missing"}
    extra = dict(extra or {})
    extra.setdefault("prompts_sha256", {p.name: sha256(p) for p in sorted(JUDGE_PROMPTS.glob("*.txt"))})
    extra.setdefault("written_local", _dt.datetime.now().isoformat(timespec="seconds"))
    return dp.write_manifest(out_dir, step, args, extra)


# ---------------------------------------------------------------- phase-3 scoring
# The checklist lines of the prompt, the collage index and the model call of the formal scoring, also used by the
# re-scoring of the prompt robustness (POSSIBLE_EXTS also by the checklist phases). The scoring step fills the state
# below: load_checklist (the weights), build_collage_index, then SYSTEM_PROMPT_TEMPLATE, M_score and processor.
M_score = None
processor = None
weight_map: Dict[str, float] = {}
TOTAL_WEIGHT = 0.0
SYSTEM_PROMPT_TEMPLATE = ""
collage_index: Dict[str, str] = {}
IMAGE_DIRS: List[str] = []
POSSIBLE_EXTS = [".jpg", ".jpeg", ".png", ".webp"]


def format_checklist_for_prompt(items: List[Dict[str, Any]]) -> str:
    lines = []
    for it in items:
        cid = it.get("id", "?")
        w = it.get("weight", 1)
        cat = it.get("category", "")
        text = it.get("text", "")
        line = f"- [{cid}] (weight={w}, category={cat}) {text}"
        lines.append(line)
    return "\n".join(lines)


def find_image_path_fast(img_id: str):
    key = str(img_id)
    if key in collage_index:
        return collage_index[key]
    for stem, path in collage_index.items():
        if key in stem:
            return path
    return None


def scoring_messages(image, desc: str) -> list:
    """The messages: system = SYSTEM_PROMPT_TEMPLATE; user = [image, user_text]."""
    user_text = phase3_user_text(desc)
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_TEMPLATE}]},
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": user_text}]},
    ]


def model_answer(img_path, desc: str) -> str:
    """The judge's raw answer for one outfit: its collage and description under SYSTEM_PROMPT_TEMPLATE, greedy
    decoding with the generation settings of the thesis's runs (also used by judge_robustness.py)."""
    import torch
    from PIL import Image
    image = Image.open(img_path).convert("RGB")
    messages = scoring_messages(image, desc)
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(M_score.device)
    inputs = {k: (v.to(M_score.device, dtype=torch.float16) if v.is_floating_point() else v.to(M_score.device))
              for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        out = M_score.generate(
            **inputs,
            max_new_tokens=15000,
            min_new_tokens=130,
            do_sample=False,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.05
        )
    raw_output = processor.decode(out[0][input_len:], skip_special_tokens=True)
    del inputs, out, image
    return raw_output


def load_checklist(path: Path) -> list:
    global weight_map, TOTAL_WEIGHT, SYSTEM_PROMPT_TEMPLATE
    with open(path, "r", encoding="utf-8") as f:
        C_star = json.load(f)["checklist"]
    weight_map = {item["id"]: float(item.get("weight", 1)) for item in C_star}
    TOTAL_WEIGHT = sum(weight_map.values())
    return C_star


def build_collage_index(data_dir: Path) -> None:
    global IMAGE_DIRS, collage_index
    IMAGE_DIRS = image_dirs(data_dir, ("test", "valid", "train"))   # phase 3 order
    collage_index = {}
    for d in IMAGE_DIRS:
        if not os.path.isdir(d):
            continue
        for fname in os.listdir(d):
            stem, ext = os.path.splitext(fname)
            if ext.lower() not in POSSIBLE_EXTS:
                continue
            if stem not in collage_index:
                collage_index[stem] = os.path.join(d, fname)


# ---------------------------------------------------------------- descriptions and checklist scores
TEXT_FIELD = "title"  # the field of a descriptions-file record that holds the description


def extract_desc(raw) -> str:
    """The description text of a value of the descriptions file: a string as is, a dict's TEXT_FIELD (else its first
    field), anything else as a string."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        if TEXT_FIELD in raw:
            return str(raw[TEXT_FIELD])
        if len(raw) > 0:
            first_key = next(iter(raw.keys()))
            return str(raw[first_key])
    return str(raw)


def checklist_score(decisions: list, weights: dict, total_weight: float, quiet: bool = False) -> float:
    """A judge's score: the summed weights of the checklist items answered YES over the checklist's total weight.

    decisions: the parsed answer's list of {"id", "answer"}; a record without an answer falls back to "access" (a key
    some answers use instead). Items without an id are skipped; ids are compared without surrounding spaces.
    A missing total weight gives 0.0. Unless quiet, prints the checklist items the answer leaves out.
    """
    if not total_weight:
        print("[ERROR] the checklist's total weight is missing or 0; no score can be computed.")
        return 0.0
    num = 0.0
    answered_ids = set()
    for d in decisions:
        cid = d.get("id")
        if cid is None:
            continue
        cid = str(cid).strip()
        ans = str(d.get("answer") or d.get("access") or "").strip().lower()
        answered_ids.add(cid)
        if cid in weights and ans in ("yes", "y", "1", "true"):
            num += weights[cid]
    missing_ids = set(weights) - answered_ids
    if missing_ids and not quiet:
        print(f"[WARN] the decisions miss {len(missing_ids)} C* ids: {sorted(missing_ids)}")
    return num / total_weight

# ---------------------------------------------------------------- the JSON object of an answer
# Each step keeps the parser its stored results came from; the parsers differ only on unusual answers (text
# around the object, braces inside strings, an object that is never closed).
def outer_braces(s: str) -> str:
    """The text from the first '{' to the last '}' (judge_checklist)."""
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON block found")
    return s[start:end+1]


def thinking_answer_json(raw_text: str) -> dict:
    """The JSON object of an answer that may hold a thinking block (Qwen phase 2):
    1. drop everything up to </think>;
    2. prefer a Markdown ```json ... ``` block;
    3. else the text from the first '{' to the last '}'.
    """
    # 1. keep only the final answer after </think>
    if "</think>" in raw_text:
        content = raw_text.split("</think>")[-1].strip()
    else:
        content = raw_text.strip()

    # 2. a Markdown code block (```json ... ```), which avoids braces in the surrounding text
    code_block_pattern = r"```json\s*(\{.*?\})\s*```"
    match = re.search(code_block_pattern, content, re.DOTALL)

    if match:
        json_str = match.group(1)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass # an invalid JSON in the code block: try the next way

    # 3. no code block, or it could not be parsed: the first '{' to the last '}'
    start_idx = content.find('{')
    end_idx = content.rfind('}')

    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        json_str = content[start_idx : end_idx + 1]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"braces found but the JSON cannot be parsed: {e}")

    raise ValueError("no valid JSON object in the answer")


def first_object_or_rest(text: str) -> str:
    """The answer's first {...} (first_json_object of dataprep/shared.py: braces counted, quotes not), else, for an
    object that is never closed, the text from the first '{' to the last '}' (judge_robustness)."""
    block = dp.first_json_object(text)
    if block is not None:
        return block
    start_idx = text.find("{")
    if start_idx == -1:
        raise ValueError("no JSON block found")
    end_idx = text.rfind("}")
    if end_idx > start_idx:
        return text[start_idx:end_idx + 1]
    raise ValueError("no valid JSON block found")


def code_block_or_object(text: str) -> str:
    """
    The JSON block of the answer (judge_score): a Markdown code block, else brace counting, which leaves out text
    after the object.
    """
    # Strategy 1: a Markdown code block (```json ... ```), where the models usually put a clean JSON
    pattern = r"```(?:json)?\s*(\{.*?\})\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1)

    # Strategy 2: brace counting from the first '{' to its closing '}'
    start_idx = text.find("{")
    if start_idx == -1:
        raise ValueError("no JSON start '{' found")

    brace_count = 0
    in_string = False
    escape = False

    # scan from the first '{'
    for i, char in enumerate(text[start_idx:], start=start_idx):
        # a simple string state, so that braces inside strings do not count (e.g. "key": "value { w/ braces }")
        if char == '"' and not escape:
            in_string = not in_string

        if char == '\\' and in_string:
            escape = not escape
        else:
            escape = False

        if not in_string:
            if char == "{":
                brace_count += 1
            elif char == "}":
                brace_count -= 1
                # back to zero: the end of the outermost JSON object
                if brace_count == 0:
                    return text[start_idx : i + 1]

    # Strategy 3: counting failed (e.g. a truncated answer): up to the last '}', which may still give an
    # "Extra data" error but is a last chance
    end_idx = text.rfind("}")
    if end_idx > start_idx:
        return text[start_idx : end_idx + 1]

    raise ValueError("no valid JSON block found")
