#!/usr/bin/env python3
"""Checks for wos_split.py that need no model.

1. The model call with a fake processor and model: the system prompt and the user message 'Title: "<description>"';
   after a failed attempt the problems found and the hints that match them; the chat template applied as text, no
   images, greedy decoding with at most 256 new tokens; the answer stripped.
2. The repair and the validation on synthetic answers: letter case and style phrases repaired into exact
   substrings, substrings and order checked, a too generic occasion removed, a season named in the description added
   to the weather.
3. The ablation: the spans removed, the punctuation and connectors left behind cleaned up, the minus sign of a
   negative leading temperature kept; dangling connectors detected.
4. With a data folder (TORS_DATA_DIR): every valid record of wos/wos_split_results.jsonl passes the validation
   unchanged and its three ablation sentences are rebuilt from its fragments, and
   new_polyvore_outfit_titles_with_ablation.json is rebuilt byte for byte.

Run: python tests/dataprep/test_wos.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dataprep import wos_split as ws  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import helpers  # noqa: E402
from helpers import check, run_checks, skip  # noqa: E402

helpers.DETAIL_ON_PASS = False  # the details explain a failure only

TITLE = "19°C, Spring Style: Floral & Warm Day"
HINTS = {"Hint: If no standalone occasion": "occasion",
         "Hint: Every span must be an EXACT": "substring",
         "Hint: Phrases like": "phrases",
         "Hint: To avoid dangling": "dangling"}
FEEDBACKS = [  # (feedback of the failed attempt, the hints it must bring)
    (None, None),
    ("occasion too generic: 'Day'", ["occasion"]),
    ("season not covered by weather: 'Spring' ; occasion contained in weather", ["occasion"]),
    ("not a substring of title in style: 'relaxed vibe'", ["substring", "phrases"]),
    ("order/overlap violated in style: 'Look'", ["substring", "phrases"]),
    ('no_style broken: "19°C, Spring Style: & Warm Day" | Adjust spans (you may include nearby spaces/punctuation) '
     "to avoid dangling artifacts.", ["dangling"]),
    ("not a substring of title in style: 'x' ; no_style broken: \"a:\"", ["substring", "phrases", "dangling"]),
    ("No JSON object found. Output ONLY the JSON object.", []),
]


class FakeTensor:
    shape = (1, 9)

    def __getitem__(self, item):
        return self

    def to(self, device):
        return self


class FakeProcessor:
    def apply_chat_template(self, messages, **kw):
        self.messages, self.kw = messages, kw
        return "PROMPT:" + json.dumps(messages, ensure_ascii=False)

    def __call__(self, text, images, return_tensors):
        self.text, self.images = text, images
        return {"input_ids": FakeTensor(), "attention_mask": FakeTensor()}

    def batch_decode(self, ids, skip_special_tokens):
        return ['  {"weather": [], "occasion": [], "style": []}  ']


class FakeParam:
    device = "cuda:0"


class FakeModel:
    def parameters(self):
        return iter([FakeParam()])

    def generate(self, **kw):
        self.kw = {k: v for k, v in kw.items() if k not in ("input_ids", "attention_mask")}
        return FakeTensor()


def test_model_call() -> None:
    for feedback, hints in FEEDBACKS:
        p, m = FakeProcessor(), FakeModel()
        out = ws.llm_extract(m, p, TITLE, feedback=feedback)
        label = "first attempt" if feedback is None else feedback.split(":")[0].split(".")[0]
        system, user = p.messages
        text = user["content"][0]["text"]
        if feedback is None:
            message_ok = text == f'Title: "{TITLE}"'
        else:
            found = [HINTS[k] for line in text.splitlines() for k in HINTS if line.startswith(k)]
            message_ok = (text.startswith(f'Title: "{TITLE}"\n\nIssues:\n{feedback}')
                          and text.endswith("\nReturn corrected JSON only.") and found == hints)
        check(f"model call ({label}): the user message", message_ok, text)
        check(f"model call ({label}): system prompt, chat template as text, no images, greedy decoding",
              system == {"role": "system", "content": [{"type": "text", "text": ws.SYSTEM_PROMPT}]}
              and user["role"] == "user" and p.kw == {"tokenize": False, "add_generation_prompt": True}
              and p.images is None and p.text == ["PROMPT:" + json.dumps(p.messages, ensure_ascii=False)]
              and m.kw == {"max_new_tokens": 256, "do_sample": False, "temperature": 0.0}
              and out == '{"weather": [], "occasion": [], "style": []}', str(m.kw))


def test_validation() -> None:
    t = "19.4° C, Spring Picnic Day in Floral Layers"
    repaired = ws.auto_repair_model_output({"weather": ["19.4° c"], "occasion": ["picnic"],
                                            "style": ["spring floral layers"]}, t)
    check("repair: letter case of the title, a style phrase split into exact substrings",
          repaired == {"weather": ["19.4° C"], "occasion": ["Picnic"], "style": ["Spring", "Floral Layers"]},
          str(repaired))
    ok, cleaned, errors = ws.validate_repair_and_finalize({"weather": ["19.4° C"], "occasion": ["Day"],
                                                           "style": ["Floral Layers"]}, t)
    check("validation: a too generic occasion removed, the season of the description added to the weather",
          ok and cleaned == {"weather": ["19.4° C", "Spring"], "occasion": [], "style": ["Floral Layers"]},
          str(cleaned))
    ok, cleaned, errors = ws.validate_repair_and_finalize({"weather": ["19.4° C"], "occasion": ["Picnic Day"],
                                                           "style": ["Floral Layers"]}, t)
    check("validation: a specific occasion kept", ok and cleaned["occasion"] == ["Picnic Day"], str(cleaned))
    ok, cleaned, errors = ws.validate_repair_and_finalize({"weather": ["19.4° C"], "occasion": ["Picnic"],
                                                           "style": ["Floral Coats"]}, t)
    check("validation: a fragment that is not a substring rejected",
          not ok and errors == ["not a substring of title in style: 'Floral Coats'"], str(errors))
    ok, cleaned, errors = ws.validate_repair_and_finalize({"weather": ["19.4° C"], "occasion": ["Picnic"],
                                                           "style": ["Floral Layers", "Spring"]}, t)
    check("validation: fragments out of order rejected",
          not ok and errors == ["order/overlap violated in style: 'Spring'"], str(errors))


def test_ablation() -> None:
    negative = "-6.7° C, Cozy Cat Café Vibes: A Snowy Winter Evening"
    got = ws.ablate(negative, ["Cozy Cat Café Vibes"])
    check("ablation: the colon left behind removed, the minus sign kept", got == "-6.7° C, A Snowy Winter Evening", got)
    check("ablation: the sign is put back after the cleanup",
          ws.cleanup_ablation_v5("-6.7° C, Evening") == "6.7° C, Evening"
          and ws.cleanup_ablation("-6.7° C, Evening") == "-6.7° C, Evening")
    got = ws.ablate("25.9° C, Effortless Evening Glam – Black Dress & Sparkling Accessories",
                    ["Effortless Evening Glam", "Black Dress & Sparkling Accessories"])
    check("ablation: the dash and comma left behind removed", got == "25.9° C", got)
    check("ablation: a fragment not in the title removes nothing",
          ws.ablate(negative, ["not there"]) == ws.cleanup_ablation(negative))
    cases = {"19°C, Spring:": True, "Warm Day &": True, "Picnic in the": True, "A: & B": True, "Floral Day": False,
             "": False}
    check("dangling connectors detected", {s: ws.ablation_is_broken(s) for s in cases} == cases)


def test_data_folder() -> None:
    data_dir = os.environ.get("TORS_DATA_DIR")
    results = Path(data_dir) / "wos" / "wos_split_results.jsonl" if data_dir else None
    if results is None or not results.is_file():
        skip("the factor split of a data folder: set TORS_DATA_DIR to a data folder with its wos/ step")
        return
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid = [r for r in rows if r.get("valid") is True]
    unchanged = sum(ws.validate_repair_and_finalize(r["fragments"], r["title"]) == (True, r["fragments"], [])
                    for r in valid)
    check(f"data folder: the validation accepts all {len(valid):,} valid records unchanged", unchanged == len(valid),
          f"{unchanged:,} of {len(valid):,}")
    rebuilt = sum(r["title_ablation"] == {f"no_{k}": ws.ablate(r["title"], r["fragments"][k])
                                          for k in ("weather", "occasion", "style")}
                  for r in valid)
    check("data folder: every ablation sentence rebuilt from the fragments", rebuilt == len(valid),
          f"{rebuilt:,} of {len(valid):,}")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "with_ablation.json"
        ws.write_with_ablation(results, out)
        check("data folder: new_polyvore_outfit_titles_with_ablation.json rebuilt byte for byte",
              out.read_bytes() == (results.parent / "new_polyvore_outfit_titles_with_ablation.json").read_bytes())


if __name__ == "__main__":
    sys.exit(run_checks(test_model_call, test_validation, test_ablation, test_data_folder))
