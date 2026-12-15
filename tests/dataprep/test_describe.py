#!/usr/bin/env python3
"""Checks of temperature.py and describe.py (no GPU, no model).

1. The prompt file configs/prompts/semantic_rewrite.txt has the wording of create_generation_prompt.
2. Cleaning of the model output and the temperature prefix (one decimal of the computed TSUB).
3. The comfort equation and the flags; with a data folder (TORS_DATA_DIR), the equation gives every stored TSUB.
4. The merge refuses descriptions whose prefix is not the outfit's temperature (without the Polyvore download, an
   empty stand-in for the Polyvore folder that the manifest records).
5. The generation loop with a stand-in for the model: retries, raw log, resume (needs the Polyvore download).

Run: python tests/dataprep/test_describe.py -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from dataprep import describe  # noqa: E402
from dataprep import shared as dp  # noqa: E402
from common import paths  # noqa: E402
from dataprep import temperature  # noqa: E402
from common.io import read_json, read_jsonl  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import catch_stop, polyvore_settings  # noqa: E402

DATA_DIR = paths.data_dir()


def save(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


class PromptFile(unittest.TestCase):
    def test_prompt_file_has_the_wording_of_the_code(self):
        # The prompt file drops the 4-space indentation of lines 2+; the wording is the same.
        text = (dp.PROMPTS / "semantic_rewrite.txt").read_text(encoding="utf-8").split("[INFERENCE]")[0]
        lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
        rendered = describe.create_generation_prompt(19.4, 1.67, "X").splitlines()
        rendered = [l.strip() for l in rendered if l.strip()]
        template = [l.replace("{temp:.1f}", "19.4").replace("{clo:.2f}", "1.67").replace("{desc}", "X")
                    .replace("{int(round(temp, 0))}", "19").strip() for l in lines]
        self.assertEqual(template, rendered)


class CleanModelOutput(unittest.TestCase):
    def test_cases(self):
        t = describe.format_temp_text(19.4)
        cases = {
            "19°C, Cozy Autumn Layers for a Weekend Stroll": "19.4° C, Cozy Autumn Layers for a Weekend Stroll",
            "21℃, Breezy Linen Day": "19.4° C, Breezy Linen Day",
            "-7°C Cozy Cabin Knits": "19.4° C, Cozy Cabin Knits",
            "18 °C, Rainy Day Chic": "19.4° C, Rainy Day Chic",
            "17°  C, Soft Neutral Layers": "19.4° C, Soft Neutral Layers",
            "\n\n  23.5°C, City Night Out\nThis title reflects...": "19.4° C, City Night Out",
            "Effortless Summer Brunch Vibes": None,
            "20°C, ": None,
            "": None,
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(describe.clean_model_output(raw, t), expected)

    def test_prefix_is_one_decimal_of_tsub(self):
        self.assertEqual(describe.format_temp_text(-0.7000000000000001), "-0.7")
        self.assertEqual(describe.format_temp_text(0.6000000000000001), "0.6")
        self.assertEqual(describe.format_temp_text(19.0), "19.0")
        self.assertEqual(describe.format_temp_text(-0.0), "-0.0")
        self.assertEqual(describe.clean_model_output("0°C, Frosty Festival Layers",
                                                     describe.format_temp_text(-0.7000000000000001)),
                         "-0.7° C, Frosty Festival Layers")

    def test_prefix_ok(self):
        self.assertTrue(describe.prefix_ok("-0.7° C, Frosty", -0.7000000000000001))
        self.assertFalse(describe.prefix_ok("14.5° C, Frosty", 22.6))
        self.assertFalse(describe.prefix_ok("5°C, Noir Evening", 14.5))


class Temperature(unittest.TestCase):
    def test_formula_reproduces_stored_values(self):
        if DATA_DIR is None or not (DATA_DIR / "temperature" / "valid_temperature.json").is_file():
            self.skipTest("set TORS_DATA_DIR to a data folder with its temperature step")
        for split in dp.SPLITS:
            rows = read_json(DATA_DIR / "temperature" / f"{split}_temperature.json")
            with self.subTest(split=split):
                bad = [r["set_id"] for r in rows
                       if temperature.calc_tsub(r["total_clo"], r["met_value"]) != r["TSUB_target_C"]]
                self.assertEqual(bad, [])

    def test_conflicting_duplicates_stop(self):
        import pandas as pd
        same = pd.DataFrame({"set_id": ["1", "1", "2"], "total_clo": [1.0, 1.0, 2.0]})
        df, dropped = temperature.drop_identical_duplicates(same, "same")
        self.assertEqual((len(df), dropped), (2, 1))
        conflict = pd.DataFrame({"set_id": ["1", "1"], "total_clo": [1.0, 1.2]})
        self.assertIsNotNone(catch_stop(lambda: temperature.drop_identical_duplicates(conflict, "conflict"))[1])

    def test_flags(self):
        f = temperature.flags_for({"set_id": "103432716", "total_clo": 2.72, "met_value": 15.0,
                                   "TSUB_target_C": -163.2})
        self.assertTrue(f["outside_mcintyre"] and f["tsub_outside_a16"])
        self.assertEqual(f["mcintyre_reason"], "MET+CLO")
        self.assertFalse(f["clo_outside_0_3"])
        g = temperature.flags_for({"set_id": "x", "total_clo": 1.0, "met_value": 2.5, "TSUB_target_C": 20.0})
        self.assertFalse(g["outside_mcintyre"] or g["tsub_outside_a16"] or g["clo_outside_0_3"])


class Merge(unittest.TestCase):
    def test_merge_rejects_stale_descriptions(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, polyvore_settings(Path(d))):
            d = Path(d)
            temp_dir = d / "temperature"
            temp_dir.mkdir()
            rows = [{"set_id": "1", "total_clo": 1.0, "activity": "a", "met_value": 1.0, "TSUB_target_C": 22.6},
                    {"set_id": "2", "total_clo": 1.0, "activity": "a", "met_value": 1.0, "TSUB_target_C": 19.0}]
            for split in dp.SPLITS:
                save(temp_dir / f"{split}_temperature.json", rows if split == "test" else [])
                save(d / f"descriptions_{split}.json",
                     {} if split != "test" else {"1": {"title": "14.5° C, Stale"}, "2": {"title": "19.0° C, Fine"}})
            self.assertEqual(describe.main(["--merge", "--temperature-dir", str(temp_dir), "--out-dir", str(d)]), 1)
            save(d / "descriptions_test.json", {"1": {"title": "22.6° C, Fresh"}, "2": {"title": "19.0° C, Fine"}})
            self.assertEqual(describe.main(["--merge", "--temperature-dir", str(temp_dir), "--out-dir", str(d)]), 0)
            merged = read_json(d / "new_polyvore_outfit_titles.json")
            self.assertEqual(list(merged), ["1", "2"])


class GenerationLoop(unittest.TestCase):
    """The generation loop with a stand-in for the model: retries, raw log, checkpoint and resume."""

    def test_loop_with_fake_pipeline(self):
        split, message = catch_stop(lambda: dp.load_split("valid"))
        if message is not None:
            self.skipTest(f"needs the Polyvore download ({message})")
        ids = [str(r["set_id"]) for r in split[:3]]
        calls = []

        def fake_pipe(text, max_new_tokens):
            set_id = Path(text[0]["content"][0]["image"]).stem
            calls.append(set_id)
            first_try_fails = set_id == ids[1] and calls.count(set_id) == 1
            content = "Cozy look without a temperature" if first_try_fails else "21°C, Breezy City Layers"
            return [{"generated_text": [text[0], {"role": "assistant", "content": content}]}]

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "temperature").mkdir()
            rows = [{"set_id": s, "total_clo": 1.0, "activity": "a", "met_value": 1.0, "TSUB_target_C": t}
                    for s, t in zip(ids, (-0.7000000000000001, 19.0, 24.4))]
            save(d / "temperature" / "valid_temperature.json", rows)
            (d / "ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
            original_load = describe.vs.load_pipeline
            describe.vs.load_pipeline = lambda model_dir, allow_tf32: fake_pipe
            os.environ["GEMMA3_4B_DIR"] = str(d)
            try:
                argv = ["--split", "valid", "--ids", str(d / "ids.txt"),
                        "--temperature-dir", str(d / "temperature"),
                        "--out-dir", str(d / "out"), "--passes", "2"]
                self.assertEqual(describe.main(argv), 0)
                out = read_json(d / "out" / "descriptions_valid.json")
                self.assertEqual(out, {ids[0]: {"title": "-0.7° C, Breezy City Layers"},
                                       ids[1]: {"title": "19.0° C, Breezy City Layers"},
                                       ids[2]: {"title": "24.4° C, Breezy City Layers"}})
                log = read_jsonl(d / "out" / "describe_valid_raw.jsonl", missing=[], partial=True)
                self.assertEqual([(r["set_id"], r["attempt"], r["status"]) for r in log],
                                 [(ids[0], 1, "ok"), (ids[1], 1, "no_title"), (ids[2], 1, "ok"), (ids[1], 2, "ok")])
                self.assertNotEqual(log[1]["seed"], log[3]["seed"])
                n_calls = len(calls)
                self.assertEqual(describe.main(argv), 0)  # resume: nothing left to generate
                self.assertEqual(len(calls), n_calls)
            finally:
                describe.vs.load_pipeline = original_load
                os.environ.pop("GEMMA3_4B_DIR", None)


if __name__ == "__main__":
    unittest.main()
