#!/usr/bin/env python3
"""Checks for the judge steps that need neither the judge models nor a GPU.

1. The prompt files: the placeholders of the scoring prompts and the user prompt.
2. The model calls of phases 1, 2 and 3 and of the robustness runs (fake processor and model): the messages, the
   input tensors (float inputs cast to float16 in phase 3 and the robustness runs only) and the generation arguments;
   the few-shot examples of the thesis's runs.
3. Robustness retries: an answer that cannot be parsed is written but tried again in the next round, and the
   comparison uses the outfit's last record; an outfit never parsed leaves an empty abs_diff.
4. Resume guard: an output file is resumed only with the inputs it was started with (shared.guard_inputs).
5. The robustness run makes its --out-dir when the folder does not exist yet (dry run on a synthetic data folder).
With a data folder that holds the judge outputs (TORS_DATA_DIR), otherwise skipped:
6. compute_score with the folder's C* gives every stored score from its stored decisions (both judges, the formal
   scores and the three robustness runs).
7. The 150-outfit sample from the folder's formal scores is its prompt_robustness_sample_ids.csv byte for byte, also
   from score files in reverse order; the comparison gives the six compare CSVs byte for byte.
8. The comparison in another --out-dir: without the formal scores it stops and writes nothing; with --formal-scores
   it writes the folder's compare CSV byte for byte; without the re-scoring output it stops.

Run: python tests/judge/test_judge.py
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from judge import judge_checklist as jcl  # noqa: E402
from judge import shared  # noqa: E402
from common import judge_paths  # noqa: E402
from common import paths  # noqa: E402
from judge import judge_robustness as jr  # noqa: E402
from judge import judge_score as js  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import catch_stop, check, finish, skip  # noqa: E402
from common.io import read_jsonl  # noqa: E402

DATA_DIR = paths.data_dir()
GEN3 = {"max_new_tokens": 15000, "min_new_tokens": 130, "do_sample": False, "top_p": 1.0, "top_k": 0,
        "repetition_penalty": 1.05}
TEMPLATE_KW = {"add_generation_prompt": True, "tokenize": True, "return_dict": True, "return_tensors": "pt"}


def data_folder_ready() -> bool:
    ready = DATA_DIR is not None and all(
        (shared.judge_dir(DATA_DIR, j) / f"checklist_C_star_{judge_paths.TAGS[j]}.json").is_file()
        for j in shared.JUDGES)
    if not ready:
        skip("checks 6-8: set TORS_DATA_DIR to a data folder with its judge outputs (judge/)")
    return ready


# ---------------------------------------------------------------- 1
def test_prompts() -> None:
    for name in ("P0", "P1", "P2"):
        text = shared.prompt_text(shared.PHASE3_PROMPTS[name])
        check(f"prompt {name}: one {{checklist_block}} placeholder", text.count("{checklist_block}") == 1)
    check("user prompt: one {desc} placeholder", shared.prompt_text("phase3_user.txt").count("{desc}") == 1)
    items = [{"id": "c1", "text": "Q?", "weight": 3, "category": "grounding"}]
    block = shared.format_checklist_for_prompt(items)
    check("checklist line in the prompt", block == "- [c1] (weight=3, category=grounding) Q?"
          and block in shared.phase3_system_prompt("P0", block)
          and "{checklist_block}" not in shared.phase3_system_prompt("P0", block))


# ---------------------------------------------------------------- fake processor and model
class FakeTensor:
    def __init__(self, name, floating, dtype="float32"):
        self.name, self.floating, self.dtype, self.shape = name, floating, dtype, (1, 7)

    def is_floating_point(self):
        return self.floating

    def to(self, device=None, dtype=None):
        return FakeTensor(self.name, self.floating, str(dtype) if dtype is not None else self.dtype)


class FakeBatch(dict):
    def to(self, device):
        return FakeBatch(self)


class FakeProcessor:
    def __init__(self, reply):
        self.reply, self.messages = reply, None

    def apply_chat_template(self, messages, **kw):
        self.messages, self.template_kw = _norm_messages(messages), kw
        return FakeBatch(input_ids=FakeTensor("input_ids", False, "int64"),
                         pixel_values=FakeTensor("pixel_values", True))

    def decode(self, ids, skip_special_tokens):
        return self.reply


class FakeModel:
    device = "cuda:0"

    def generate(self, **kw):
        self.kw = kw
        return [[0] * 20]


def _norm_messages(messages):
    out = []
    for m in messages:
        parts = []
        for p in m["content"]:
            if p["type"] == "image":
                img = p["image"]
                parts.append(("image", img.size, img.mode, img.tobytes()[:64]))
            else:
                parts.append(("text", p["text"]))
        out.append((m["role"], parts))
    return out


def dtypes(kw: dict) -> dict:
    return {k: (v.dtype if isinstance(v, FakeTensor) else v) for k, v in kw.items()}


def test_model_calls() -> None:
    from PIL import Image
    tmp = Path(tempfile.mkdtemp())
    img = tmp / "123.jpg"
    Image.new("RGB", (896, 448), (200, 30, 30)).save(img)
    image = ("image", (896, 448), "RGB", Image.open(img).convert("RGB").tobytes()[:64])
    answer = {"decisions": [{"id": "c1", "answer": "yes"}], "feedback": "", "rewrite": ""}
    reply = "```json\n" + json.dumps(answer) + "\n```"
    items = [{"id": "c1", "text": "Q?", "weight": 3, "category": "grounding"},
             {"id": "c2", "text": "R?", "weight": 1, "category": "x"}]
    desc = "Cold 5.0° C, cozy look"

    shared.processor, shared.M_score = FakeProcessor(reply), FakeModel()
    shared.SYSTEM_PROMPT_TEMPLATE = shared.phase3_system_prompt("P0", shared.format_checklist_for_prompt(items))
    obj, raw = js.call_scoring_model(str(img), desc)
    check("phase 3: system prompt P0 with C*, user turn = collage then the user prompt",
          shared.processor.messages == [("system", [("text", shared.SYSTEM_PROMPT_TEMPLATE)]),
                                        ("user", [image, ("text", shared.phase3_user_text(desc))])])
    check("phase 3: chat template tokenized", shared.processor.template_kw == TEMPLATE_KW,
          str(shared.processor.template_kw))
    check("phase 3: float inputs cast to float16, greedy decoding",
          dtypes(shared.M_score.kw) == {"input_ids": "int64", "pixel_values": "torch.float16", **GEN3},
          str(dtypes(shared.M_score.kw)))
    check("phase 3: the JSON of a code block parsed, the raw answer returned", obj == answer and raw == reply)

    shared.processor, shared.M_score = FakeProcessor(reply), FakeModel()
    shared.SYSTEM_PROMPT_TEMPLATE = shared.phase3_system_prompt("P2", shared.format_checklist_for_prompt(items))
    r_obj = jr.robustness_answer(img, desc)
    check("robustness P2: system prompt P2 with C*, same user turn",
          shared.processor.messages == [("system", [("text", shared.SYSTEM_PROMPT_TEMPLATE)]),
                                        ("user", [image, ("text", shared.phase3_user_text(desc))])])
    check("robustness P2: the generation of the formal run",
          dtypes(shared.M_score.kw) == {"input_ids": "int64", "pixel_values": "torch.float16", **GEN3},
          str(dtypes(shared.M_score.kw)))
    check("robustness P2: parsed result", r_obj == answer)
    shared.processor, shared.M_score = FakeProcessor("no json here"), FakeModel()
    r_bad = jr.robustness_answer(img, desc)
    check("robustness: an answer that cannot be parsed is kept with its error",
          r_bad["decisions"] is None and r_bad["raw_output"] == "no json here"
          and r_bad["parse_error"] == "no JSON block found")

    examples = [{"id": "123", "image_path": str(img), "text": f"desc {i}"} for i in range(6)]
    c_obj = {"checklist": items}
    for judge in ("gemma", "qwen"):
        for phase in (1, 2):
            messages = jcl.build_messages(phase, examples, c_obj)
            user = [("text", shared.prompt_text("phase1_task_brief.txt" if phase == 1 else "phase2_intro.txt"))]
            for i, ex in enumerate(examples, start=1):
                user += [image, ("text", f"Example {i} description: {ex['text']}")]
            if phase == 2:
                user.append(("text",
                             "General checklist C from Phase 1:\n" + json.dumps(c_obj, ensure_ascii=False, indent=2)))
            system = shared.prompt_text("phase1_system.txt" if phase == 1 else "phase2_system.txt")
            check(f"{judge} phase {phase}: system prompt, brief, six examples" + (" and C" if phase == 2 else ""),
                  _norm_messages(messages) == [("system", [("text", system)]), ("user", user)])
            proc, model = FakeProcessor("{}"), FakeModel()
            jcl.generate(model, proc, messages, judge, phase)
            expected = {"input_ids": "int64", "pixel_values": "float32",
                        "max_new_tokens": shared.JUDGES[judge][f"phase{phase}_max_new_tokens"], "do_sample": False,
                        "top_p": 1.0,
                        **({"min_new_tokens": 100, "top_k": 0} if phase == 2 else {})}
            check(f"{judge} phase {phase}: inputs not cast, greedy decoding", dtypes(model.kw) == expected,
                  str(dtypes(model.kw)))
            ids = {k: {"title": "x"} for k in shared.JUDGES[judge][f"phase{phase}_examples"]}
            check(f"{judge} phase {phase}: --examples thesis gives the six ids of the thesis's run",
                  jcl.example_order(ids, judge, phase, "thesis") == shared.JUDGES[judge][f"phase{phase}_examples"])
    shutil.rmtree(tmp)


# ---------------------------------------------------------------- synthetic
def test_robustness_retries() -> None:
    tmp = Path(tempfile.mkdtemp())
    out = tmp / "repeat.jsonl"
    calls = {}
    good = {"decisions": [{"id": "c1", "answer": "yes"}], "feedback": "", "rewrite": ""}

    def fake_call(image_path, text):  # "a": unparsed once, then parsed; "b": parsed; "c": never parsed
        gid = Path(image_path).stem
        calls[gid] = calls.get(gid, 0) + 1
        if gid == "c" or (gid == "a" and calls[gid] == 1):
            return {"raw_output": "not json", "parse_error": "no JSON object"}
        return good
    saved = jr.robustness_answer, shared.weight_map, shared.TOTAL_WEIGHT
    jr.robustness_answer, shared.weight_map, shared.TOTAL_WEIGHT = fake_call, {"c1": 1.0}, 1.0
    try:
        pairs = [{"id": i, "image_path": f"/x/{i}.jpg", "text": "t"} for i in ("a", "b", "c")]
        with contextlib.redirect_stdout(io.StringIO()):
            processed, unparsed = jr.score_rounds(pairs, out, max_rounds=2)
            again, unparsed_again = jr.score_rounds(pairs, out, max_rounds=1)  # a later resume
    finally:
        jr.robustness_answer, shared.weight_map, shared.TOTAL_WEIGHT = saved
    check("robustness retries: unparsed answer tried again in the next round, parsed ones not",
          calls == {"a": 2, "b": 1, "c": 3} and processed == 5 and again == 1, f"{calls}, {processed}, {again}")
    check("robustness retries: never-parsed outfit reported", unparsed == ["c"] and unparsed_again == ["c"])
    last = jr.read_jsonl_by_id(out)
    check("robustness retries: compare reads each outfit's last record", last["a"]["score"] == 1.0
          and last["b"]["score"] == 1.0 and last["c"]["score"] is None)
    shutil.rmtree(tmp)


def test_guard_inputs() -> None:
    tmp = Path(tempfile.mkdtemp())
    out = tmp / "phase3_scores_Qwen3VL32B.jsonl"
    first = {"checklist_sha256": "a" * 64, "descriptions_sha256": "b" * 64}
    shared.guard_inputs(out, first)
    side = tmp / "phase3_scores_Qwen3VL32B_inputs.json"
    check("resume guard: first session records its inputs", json.loads(side.read_text(encoding="utf-8")) == first)
    out.write_text('{"id": "1", "score": 0.5}\n', encoding="utf-8")
    try:
        shared.guard_inputs(out, dict(first))
        same = True
    except SystemExit:
        same = False
    check("resume guard: same inputs resume", same)
    stopped = catch_stop(lambda: shared.guard_inputs(out, {**first, "checklist_sha256": "c" * 64}))[1] or ""
    check("resume guard: another C* stops with a hint to use another --out-dir",
          "checklist_sha256" in stopped and "--out-dir" in stopped, stopped[:200])
    out.unlink()  # the old output moved away, its input record left behind
    try:
        shared.guard_inputs(out, {**first, "checklist_sha256": "c" * 64})
        restarted = json.loads(side.read_text(encoding="utf-8"))["checklist_sha256"] == "c" * 64
    except SystemExit:
        restarted = False
    check("resume guard: without the old output a new start records the new inputs", restarted)
    shutil.rmtree(tmp)


def test_robustness_new_out_dir() -> None:
    with tempfile.TemporaryDirectory(prefix="judge_robustness_") as tmp:
        tmp = Path(tmp)
        data = tmp / "data"
        (data / "describe").mkdir(parents=True)
        (data / "describe" / "new_polyvore_outfit_titles.json").write_text(
            json.dumps({"101": {"title": "Cold 5.0° C, cozy look"}}), encoding="utf-8")
        (data / "clo" / "collages_test_demo").mkdir(parents=True)
        (data / "clo" / "collages_test_demo" / "101.jpg").write_bytes(b"")
        sample = tmp / "sample.csv"
        sample.write_text("id\n101\n", encoding="utf-8")
        checklist = tmp / "checklist_C_star.json"
        checklist.write_text(json.dumps({"checklist": [{"id": "c1", "text": "Q?", "weight": 1, "category": "x"}]}),
                             encoding="utf-8")
        out = tmp / "new" / "robustness"
        args = types.SimpleNamespace(cmd="run", judge="qwen", prompt="P1", data_dir=data, out_dir=out,
                                     checklist=checklist, sample=sample, dry_run=True, allow_unfrozen=False,
                                     model_dir=None, max_rounds=2)
        try:
            rc = jr.rescore(args)
        except OSError as exc:
            rc = f"{type(exc).__name__}: {exc}"
        check("robustness run into a new --out-dir: the folder is made and the dry-run prompt written",
              rc == 0 and (out / "robustness_P1_dry_run_messages.json").is_file(), "" if rc == 0 else str(rc)[:200])


# ---------------------------------------------------------------- data folder
def test_scores() -> None:
    for judge in ("gemma", "qwen"):
        folder, tag = shared.judge_dir(DATA_DIR, judge), judge_paths.TAGS[judge]
        shared.load_checklist(folder / f"checklist_C_star_{tag}.json")
        rows = read_jsonl(folder / f"phase3_scores_{tag}.jsonl", missing=[], partial=True)
        with contextlib.redirect_stdout(io.StringIO()):
            bad = sum(abs(shared.checklist_score(r["decisions"], shared.weight_map, shared.TOTAL_WEIGHT) - r["score"])
                      > 1e-12 for r in rows)
        check(f"{judge}: compute_score gives the stored scores", bad == 0 and len(rows) > 0,
              f"{len(rows)} rows, {bad} differ")
        for suffix in ("", "_change", "_conservative"):
            rr = read_jsonl(folder / f"phase3_scores_{tag}_robustness_run1{suffix}.jsonl", missing=[], partial=True)
            with contextlib.redirect_stdout(io.StringIO()):
                bad = sum(abs(shared.checklist_score(r["decisions"], shared.weight_map, shared.TOTAL_WEIGHT)
                              - r["score"]) > 1e-12 for r in rr)
            check(f"{judge}: robustness compute_score gives the stored scores of run1{suffix}",
                  bad == 0 and len(rr) == 150)


def test_sample_and_compare() -> None:
    tmp = Path(tempfile.mkdtemp())
    q_in = shared.judge_dir(DATA_DIR, "qwen") / "phase3_scores_Qwen3VL32B.jsonl"
    g_in = shared.judge_dir(DATA_DIR, "gemma") / "phase3_scores_Gemma3.jsonl"
    reversed_dir = tmp / "reversed"
    reversed_dir.mkdir()
    for src in (q_in, g_in):
        lines = [x for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
        (reversed_dir / src.name).write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        jr.make_sample(q_in, g_in, tmp / "a.csv")
        jr.make_sample(reversed_dir / q_in.name, reversed_dir / g_in.name, tmp / "b.csv")
    recorded = (DATA_DIR / "judge" / "prompt_robustness_sample_ids.csv").read_bytes()
    check("150 sample: byte-identical to the data folder's", (tmp / "a.csv").read_bytes() == recorded)
    check("150 sample: the same from score files in reverse order", (tmp / "b.csv").read_bytes() == recorded)
    data = tmp / "data"
    for judge in ("gemma", "qwen"):
        src = shared.judge_dir(DATA_DIR, judge)
        folder = shared.judge_dir(data, judge)
        shutil.copytree(src, folder)
        for prompt in ("P0", "P1", "P2"):
            suffix = judge_paths.ROBUSTNESS_SUFFIX[prompt]
            name = f"phase3_scores_{judge_paths.TAGS[judge]}_robustness_run1_compare{suffix}.csv"
            (folder / name).unlink()
            args = types.SimpleNamespace(judge=judge, prompt=prompt, data_dir=data, out_dir=None,
                                         sample=DATA_DIR / "judge" / "prompt_robustness_sample_ids.csv",
                                         formal_scores=None)
            with contextlib.redirect_stdout(io.StringIO()):
                jr.compare_with_formal(args)
            check(f"{judge} {prompt}: compare CSV byte-identical to the data folder's",
                  (folder / name).read_bytes() == (src / name).read_bytes())
    shutil.rmtree(tmp)


def test_compare_formal_scores() -> None:
    src = shared.judge_dir(DATA_DIR, "gemma")
    tag = judge_paths.TAGS["gemma"]
    repeat = f"phase3_scores_{tag}_robustness_run1.jsonl"
    name = f"phase3_scores_{tag}_robustness_run1_compare.csv"
    with tempfile.TemporaryDirectory(prefix="judge_compare_") as tmp:
        out = Path(tmp) / "rerun"  # holds only the re-scoring, as a rerun in another --out-dir does
        out.mkdir()
        shutil.copy(src / repeat, out / repeat)

        def stop_message(formal_scores) -> str:
            args = types.SimpleNamespace(judge="gemma", prompt="P0", data_dir=Path(tmp) / "data", out_dir=out,
                                         sample=DATA_DIR / "judge" / "prompt_robustness_sample_ids.csv",
                                         formal_scores=formal_scores)
            with contextlib.redirect_stdout(io.StringIO()):
                return catch_stop(lambda: jr.compare_with_formal(args))[1] or ""
        msg = stop_message(None)
        check("robustness compare in another --out-dir without the formal scores: stops, names --formal-scores, "
              "writes nothing", "--formal-scores" in msg and not (out / name).exists(), msg[:200])
        msg = stop_message(src / f"phase3_scores_{tag}.jsonl")
        check("robustness compare --formal-scores: compare CSV byte-identical to the data folder's",
              msg == "" and (out / name).is_file() and (out / name).read_bytes() == (src / name).read_bytes(),
              msg[:200])
        (out / name).unlink()
        (out / repeat).unlink()
        msg = stop_message(src / f"phase3_scores_{tag}.jsonl")
        check("robustness compare without the re-scoring output: stops, writes nothing",
              "re-scoring output not found" in msg and not (out / name).exists(), msg[:200])


def main() -> int:
    test_prompts()
    test_model_calls()
    test_robustness_retries()
    test_guard_inputs()
    test_robustness_new_out_dir()
    if data_folder_ready():
        test_scores()
        test_sample_and_compare()
        test_compare_formal_scores()
    return finish()


if __name__ == "__main__":
    sys.exit(main())
