#!/usr/bin/env python3
"""Checks for met_list.py and met_select.py that need neither the model nor a GPU.

1. extract_json_block on synthetic model outputs.
2. The selection loop with a fake model and seven synthetic entries in the format of the candidate list: exact
   match, fuzzy match (typo, other case), an activity outside the list, unparsable answers, the feedback of the failed
   answer, five attempts, per-attempt seeds.
3. finalize(): the final file is written only when every outfit has exactly one in-list result.
4. met_list.py (needs pdftotext and the Compendium PDF): 459 entries, --rows writes the 1,111 rows with every
   candidate among them, and with the thesis's list (not distributed:
   data/references/met/) the differences from it; with PyPDF2 3.0.1 (run with $TOOLS_PYTHON when set) the 14 rows
   whose description wraps around the code, and with a data folder (TORS_DATA_DIR) a list byte-identical to its
   met_list/met_candidates_full.json.
5. The fingerprint that met_reference_check.py compares with when the thesis's list is not here: a changed MET value
   changes only the SHA-256 of the values; with the thesis's list, the recorded fingerprint is the list's.

Run: python tests/dataprep/test_met.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dataprep import shared as dp  # noqa: E402
from dataprep import met_select as ms  # noqa: E402
from analyses.supplementary import met_reference_check as mrc  # noqa: E402
from common import paths  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import helpers  # noqa: E402
from helpers import check, run_checks, skip  # noqa: E402
from common.io import append_jsonl, read_jsonl  # noqa: E402

helpers.DETAIL_ON_PASS = False  # the details explain a failure only

CANDIDATES = [  # seven synthetic entries in the format of the candidate list (the Compendium's text is not
    # distributed), with close neighbours
    {"MajorHeading": "Leisure", "ActivityCode": "90000", "METValue": 1.0,
     "ActivityDescription": "Sitting in a planetarium, in a show, watching the dome, sitting quietly"},
    {"MajorHeading": "Leisure", "ActivityCode": "90005", "METValue": 1.8,
     "ActivityDescription": "Sitting in a planetarium, talking or asking, watching the dome, sitting, active "
                            "participation"},
    {"MajorHeading": "Leisure", "ActivityCode": "90015", "METValue": 1.3,
     "ActivityDescription": "Standing quietly in a planetarium, watching the dome"},
    {"MajorHeading": "Travel", "ActivityCode": "90160", "METValue": 1.0,
     "ActivityDescription": "Sitting in a hot-air balloon basket, passenger"},
    {"MajorHeading": "Rest", "ActivityCode": "90022", "METValue": 1.5,
     "ActivityDescription": "Sitting quietly, folding paper, general, folding hands"},
    {"MajorHeading": "Travel", "ActivityCode": "90150", "METValue": 1.3,
     "ActivityDescription": "Riding in a cable car or gondola"},
    {"MajorHeading": "Club", "ActivityCode": "90210", "METValue": 1.3,
     "ActivityDescription": "Sitting, book club, general, and/or with talking involved"},
]
SHOW = CANDIDATES[0]["ActivityDescription"]
NOT_IN_LIST = "Sitting quietly, stargazing, general"  # close to the list, not in it


def test_extract_json_block() -> None:
    cases = [
        ('PART A:\n- low intensity\nPART B: {"activity": "Sitting in a hot-air balloon basket, passenger"}',
         "Sitting in a hot-air balloon basket, passenger"),
        ('```json\n{\n  "activity" : "Riding in a cable car or gondola"\n}\n```', "Riding in a cable car or gondola"),
        ('PART B: {"activity": "  Strolling, general  "}', "Strolling, general"),
        ("I cannot decide.", None),
        ("{'activity': 'single quotes'}", None),
    ]
    for text, want in cases:
        got = ms.extract_json_block(text)
        got = got.get("activity") if isinstance(got, dict) else None
        check(f"extract_json_block -> {want!r}", got == want, f"got {got!r}")


class FakePipe:
    """Returns the queued answers in order, in the shape of the transformers pipeline output."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, text, max_new_tokens):
        self.calls.append(text)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return [{"generated_text": [*text, {"role": "assistant", "content": answer}]}]


def setup_fake_state(tmp: Path) -> None:
    import pandas as pd
    from PIL import Image
    images = tmp / "images"
    images.mkdir()
    for item in ("1001", "1002"):
        Image.new("RGB", (40, 60), (200, 10, 10)).save(images / f"{item}.jpg")
    ms.IMAGES_DIR = str(images)
    ms.meta_df = pd.DataFrame({"title": ["red dress", "black heels"], "semantic_category": ["all-body", "shoes"]},
                              index=pd.Index(["1001", "1002"], name="item_id"))
    ms.TITLES_BY_ID = {"900": "Evening party look"}
    ms.COLLAGE_DIR = str(tmp / "collages")
    path = tmp / "candidates.json"
    path.write_text(json.dumps(CANDIDATES, ensure_ascii=False), encoding="utf-8")
    ms.activity2met, ms.activities_text, _ = ms.load_candidates(path)


def run_outfit(tmp: Path, answers, tag: str):
    ms.pipe = FakePipe(answers)
    raw = tmp / f"raw_{tag}.jsonl"
    rec = {"set_id": "900", "items": [{"item_id": "1001", "index": 1}, {"item_id": "1002", "index": 2}]}
    result = ms.select_activity(0, rec, 42, 0, str(raw))
    return result, read_jsonl(raw, missing=[], partial=True), ms.pipe


def test_selection_loop() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        setup_fake_state(tmp)
        check("the planetarium activity is in the list", SHOW in ms.activity2met)

        result, log, fake = run_outfit(tmp, [f'PART B: {{"activity": "{SHOW}"}}'], "exact")
        check("exact match on the first attempt", result == {"set_id": "900", "activity": SHOW, "met_value": 1.0}
              and [r["match"] for r in log] == ["exact"], f"{result} {log}")
        user = fake.calls[0][1]["content"]
        check("collage image passed before the text", user[0]["type"] == "image" and os.path.isfile(user[0]["image"])
              and user[1]["type"] == "text")
        check("prompt holds the outfit title and item lines", "Evening party look" in user[1]["text"]
              and "- id=1001 | category=all-body | desc=red dress" in user[1]["text"])

        typo = SHOW.replace("planetarium", "planetarim")
        result, log, _ = run_outfit(tmp, [f'{{"activity": "{typo}"}}'], "typo")
        check("typo -> fuzzy match to the list string", result and result["activity"] == SHOW
              and log[0]["match"] == "fuzzy", f"{result} {log}")

        lower_first = "s" + SHOW[1:]
        result, log, _ = run_outfit(tmp, [f'{{"activity": "{lower_first}"}}'], "lower_first")
        check("lower-case first letter -> fuzzy match", result and result["activity"] == SHOW
              and log[0]["match"] == "fuzzy", f"{result} {log}")

        upper = SHOW.upper()
        result, log, _ = run_outfit(tmp, [f'{{"activity": "{upper}"}}', f'{{"activity": "{SHOW}"}}'], "case")
        check("other case: no exact match (difflib is case sensitive), retried",
              [r["match"] for r in log] == ["invalid", "exact"] and result["activity"] == SHOW, f"{log}")

        answers = ['{"activity": "Skydiving from an airplane over the ocean at night"}', f'{{"activity": "{SHOW}"}}']
        result, log, fake = run_outfit(tmp, answers, "offlist")
        second_prompt = fake.calls[1][1]["content"][-1]["text"]
        check("activity outside the list rejected, then accepted from the list",
              [r["match"] for r in log] == ["invalid", "exact"] and result["activity"] in ms.activity2met, f"{log}")
        check("failed answer fed back in the next prompt",
              'The previous answer "Skydiving from an airplane over the ocean at night" is INVALID.' in second_prompt
              and log[1]["feedback"] == "Skydiving from an airplane over the ocean at night")

        result, log, _ = run_outfit(tmp, [f'{{"activity": "{NOT_IN_LIST}"}}'] * 5, "close_not_in_list")
        check("an activity close to the list but missing from it is never stored as such",
              (result is None or result["activity"] in ms.activity2met) and NOT_IN_LIST not in ms.activity2met,
              f"{result}")

        result, log, fake = run_outfit(tmp, ["no json here"] * 5, "unparsed")
        check("five unparsable answers -> no result", result is None and len(log) == 5
              and all(r["match"] == "unparsed" for r in log))
        check("'(無法解析)' fed back after an unparsable answer",
              '"(無法解析)" is INVALID' in fake.calls[1][1]["content"][-1]["text"])
        check("per-attempt seeds differ, and are reproducible",
              len({r["seed"] for r in log}) == 5
              and log[0]["seed"] == dp.outfit_seed(42, "met", "900", 0))

        result, log, _ = run_outfit(tmp, [RuntimeError("CUDA OOM"), f'{{"activity": "{SHOW}"}}'], "error")
        check("pipeline exception counts as an attempt", [r["match"] for r in log] == ["error", "exact"] and result)


def test_finalize() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        setup_fake_state(tmp)
        prog = tmp / "progress.jsonl"
        for sid in ("1", "2", "2"):
            append_jsonl(prog, {"set_id": sid, "activity": SHOW, "met_value": 1.0})
        s = ms.finalize(["1", "2", "3"], str(prog), tmp / "valid_met.json", tmp / "valid_met.partial.json")
        check("missing outfit -> partial file only", not s["complete"] and s["missing"] == ["3"]
              and (tmp / "valid_met.partial.json").exists() and not (tmp / "valid_met.json").exists())
        check("duplicate progress rows counted, not written", s["duplicate_progress_rows"] == 1 and s["rows"] == 2)
        append_jsonl(prog, {"set_id": "3", "activity": SHOW, "met_value": 1.0})
        s = ms.finalize(["1", "2", "3"], str(prog), tmp / "valid_met.json", tmp / "valid_met.partial.json")
        rows = json.loads((tmp / "valid_met.json").read_text(encoding="utf-8")) if s["complete"] else []
        check("complete -> final file in split order with set_id, activity, met_value",
              s["complete"] and [r["set_id"] for r in rows] == ["1", "2", "3"]
              and all(set(r) == {"set_id", "activity", "met_value"} for r in rows))
        prog2 = tmp / "progress2.jsonl"
        append_jsonl(prog2, {"set_id": "1", "activity": NOT_IN_LIST, "met_value": 1.0})
        append_jsonl(prog2, {"set_id": "2", "activity": SHOW, "met_value": 2.0})
        s = ms.finalize(["1", "2"], str(prog2), tmp / "x.json", tmp / "x.partial.json")
        check("activity outside the list or a wrong MET blocks the final file",
              not s["complete"] and s["off_list"] == ["1"] and s["wrong_met"] == ["2"])


def test_met_list() -> None:
    pdf = None
    recorded = dp.LOCAL / "compendium_pdf.txt"
    if recorded.is_file():
        pdf = Path(recorded.read_text(encoding="utf-8").strip())
    if pdf is None or not pdf.is_file() or shutil.which("pdftotext") is None:
        skip("met_list.py: Compendium PDF or pdftotext missing (bash scripts/download.sh --with-compendium)")
        return
    script = HERE.parents[1] / "src" / "dataprep" / "met_list.py"
    python = os.environ.get("TOOLS_PYTHON") or sys.executable
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([python, str(script), "--out-dir", d], check=True, capture_output=True, text=True)
        man = json.loads((Path(d) / "manifest_met_list_full.json").read_text(encoding="utf-8"))
        entries = json.loads((Path(d) / "met_candidates_full.json").read_text(encoding="utf-8"))
        check("459 entries", len(entries) == 459, str(len(entries)))
        rows_file = Path(d) / "rows.json"
        subprocess.run([python, str(script), "--rows", str(rows_file)], check=True, capture_output=True, text=True)
        rows = {e["ActivityCode"]: e for e in json.loads(rows_file.read_text(encoding="utf-8"))}
        check("--rows: 1,111 rows with distinct codes, every candidate among them",
              len(rows) == 1111 and all(rows.get(e["ActivityCode"]) == e for e in entries), str(len(rows)))
        cmp = man["comparison_with_thesis_list"]
        if not cmp:
            skip("differences from the thesis's list: data/references/met/ is not here (the list is not distributed)")
        else:
            check("the thesis's list has 457 entries", cmp["entries"] == 459 and cmp["thesis_entries"] == 457)
            check("groups added 03039, 03060, none removed",
                  sorted(x.split(" -> ")[1] for x in cmp["groups_added"]) == ["03039", "03060"]
                  and not cmp["groups_removed"])
            check("representatives changed 11195->11126, 11383->11192, 11493->11266",
                  sorted(cmp["representative_changed"]) == ["Occupation 3.8: 11195 -> 11126",
                                                             "Occupation 4.5: 11383 -> 11192",
                                                             "Occupation 8.5: 11493 -> 11266"])
        if not man["description_source"].startswith("PyPDF2 3.0.1"):
            skip("wrapped rows and the byte-identical list need PyPDF2==3.0.1 (set TOOLS_PYTHON to a Python "
                  "with it; without it the descriptions differ only in spacing)")
            return
        check("14 rows whose description wraps around the code", len(man["rows_with_wrapped_description"]) == 14,
              str(len(man["rows_with_wrapped_description"])))
        data_dir = os.environ.get("TORS_DATA_DIR")
        formal = Path(data_dir) / "met_list" / "met_candidates_full.json" if data_dir else None
        if formal is None or not formal.is_file():
            skip("byte-identical list: set TORS_DATA_DIR to a data folder with its MET list")
            return
        check("list byte-identical to the data folder's",
              (Path(d) / "met_candidates_full.json").read_bytes() == formal.read_bytes())


def test_thesis_list_record() -> None:
    a = mrc.fingerprint([("01000", "Bicycling", 1.0), ("01010", "Bicycling", 2.0)])
    b = mrc.fingerprint([("01000", "Bicycling", 1.0), ("01010", "Bicycling", 2.5)])
    check("fingerprint: a changed MET value changes only the SHA-256 of the values",
          a["codes_sha256"] == b["codes_sha256"] and a["values_sha256"] != b["values_sha256"])
    if not paths.THESIS_MET_LIST.is_file():
        skip("recorded fingerprint of the thesis's list: data/references/met/ is not here (not distributed)")
        return
    thesis = json.loads(paths.THESIS_MET_LIST.read_text(encoding="utf-8"))
    mine = mrc.fingerprint([(str(e["ActivityCode"]), e["MajorHeading"], float(e["METValue"])) for e in thesis])
    check("met_reference_check.THESIS_LIST_RECORD is the fingerprint of the thesis's list",
          mine == mrc.THESIS_LIST_RECORD, str(mine))


if __name__ == "__main__":
    sys.exit(run_checks(test_extract_json_block, test_selection_loop, test_finalize, test_met_list,
                        test_thesis_list_record))
