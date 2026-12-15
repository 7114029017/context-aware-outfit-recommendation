#!/usr/bin/env python3
"""Checks for clo_estimate.py and clo_outliers.py that need neither the model nor a GPU.

1. The parsing rules on synthetic model outputs, and the wider text pattern only for answers without any number.
2. The outlier bounds (quartiles, 1.5 IQR, lower bound not below 0) on synthetic values; with a data folder
   (TORS_DATA_DIR), on the values before the correction (<split>_clo_results.jsonl.bak): the bounds and the number of
   outliers recorded in manifest_clo_outliers_<split>.json.
3. The outlier correction on synthetic values of the first 300 Polyvore valid outfits (it reads their items) with a
   fake re-inference (no model): backup, one line per set_id in the original order, adopted and rejected values, the
   outlier, flag and raw files. Needs the Polyvore download.
4. --clo-reference-dir defaults to the data folder's own tables (<data-dir>/clo_reference).

Run: python tests/dataprep/test_clo.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dataprep import shared as dp  # noqa: E402
from dataprep import clo_estimate as ce  # noqa: E402
from dataprep import clo_outliers as co  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import catch_stop, check, run_checks, skip  # noqa: E402
from common import paths  # noqa: E402
from common.io import append_jsonl, read_jsonl  # noqa: E402

N_OUTFITS = 300
HIGH = {i for i in range(N_OUTFITS) if i % 25 == 7}  # 12 outfits far above the others


def test_parsing() -> None:
    cases = [
        ("json block", '[REASONING]\n- coat\n<json>{"total_clo": 1.2}</json>', 1.2, "json"),
        ("braces without tags", 'blah {"total_clo": 0.85} end', 0.85, "json"),
        ("smart quotes", '<json>{“total_clo”: 2.0}</json>', 2.0, "json"),
        ("last block wins", '<json>{"total_clo": 0.5}</json> <json>{"total_clo": 0.7}</json>', 0.7, "json"),
        ("out of range, fallback in range", '<json>{"total_clo": 4.2}</json> Estimated total CLO value: 1.15', 1.15,
         "fallback"),
        ("out of range kept", '<json>{"total_clo": 4.2}</json>', 4.2, "json_out_of_range"),
        ("text only", "The total CLO is 1.3 for this outfit", 1.3, "fallback"),
        ("nothing parsable", "I cannot estimate this.", None, "fail"),
        ("string value", '<json>{"total_clo": "1.1"}</json>', None, "fail"),
    ]
    for name, raw, value, method in cases:
        got_value, got_method = ce.parse_clo(raw)
        if got_value is not None and not (isinstance(got_value, (int, float)) and math.isfinite(got_value)):
            got_value = None
        check(f"parse: {name}", got_value == value and got_method == method, f"got {got_value!r} {got_method}")
    check("_is_reasonable_total bounds",
          [ce._is_reasonable_total(x) for x in (0, 3.0, 3.01, -0.1, float("nan"), "1.2")] ==
          [True, True, False, False, False, False])


def synthetic_results(ids: list[str] | None = None) -> list[dict]:
    """N_OUTFITS outfits with values 0.40-0.76, and HIGH with values 2.0-2.4."""
    ids = ids or [str(910000000 + i) for i in range(N_OUTFITS)]
    return [{"set_id": ids[i], "total_clo": round(2.0 + (i % 5) * 0.1 if i in HIGH else 0.40 + (i % 37) * 0.01, 2)}
            for i in range(N_OUTFITS)]


def test_outlier_bounds() -> None:
    rows = synthetic_results()
    st = co.iqr_bounds(rows)
    values = sorted(r["total_clo"] for r in rows)
    expected_upper = st["q3"] + 1.5 * (st["q3"] - st["q1"])
    check("bounds: every row used", st["n_rows"] == st["n_valid"] == N_OUTFITS, str(st["n_valid"]))
    check("bounds: upper = Q3 + 1.5 IQR", abs(st["upper"] - expected_upper) < 1e-12, f"{st['upper']:.4f}")
    check("bounds: lower bound not below 0", st["lower"] == max(0.0, st["q1"] - 1.5 * (st["q3"] - st["q1"])))
    check("bounds: quartiles of the values (linear interpolation)",
          abs(st["q1"] - (values[74] + 0.25 * (values[75] - values[74]))) < 1e-12
          and abs(st["q3"] - (values[224] + 0.75 * (values[225] - values[224]))) < 1e-12)
    outliers = {str(s) for s in st["outliers"]["set_id"]}
    check("bounds: exactly the high outfits are outliers", outliers == {str(910000000 + i) for i in HIGH},
          str(len(outliers)))

    data_dir = os.environ.get("TORS_DATA_DIR")
    if not data_dir or not (Path(data_dir) / "clo" / "valid_clo_results.jsonl.bak").is_file():
        skip("outlier bounds of a data folder: set TORS_DATA_DIR to a data folder with its CLO step")
        return
    for split in ("train", "valid", "test"):
        folder = Path(data_dir) / "clo"
        m = json.loads((folder / f"manifest_clo_outliers_{split}.json").read_text(encoding="utf-8"))
        st = co.iqr_bounds(read_jsonl(folder / f"{split}_clo_results.jsonl.bak", missing=[], partial=True))
        got = {k: st[k] for k in ("n_rows", "n_valid", "q1", "q3", "iqr", "lower", "upper")}
        n = len(dict.fromkeys(str(s) for s in st["outliers"]["set_id"]))
        check(f"data folder {split}: bounds and outliers as recorded in its manifest",
              got == m["bounds"] and n == m["counts"]["outliers"],
              f"upper {st['upper']:.4f}, {n} outliers")


def test_outlier_flow() -> None:
    """Run clo_outliers.main() on a synthetic results file with a fake re-inference (no model)."""
    split, message = catch_stop(lambda: dp.load_split("valid"))
    if message is not None:
        skip(f"outlier correction flow: needs the Polyvore download ({message})")
        return
    ids = [str(r["set_id"]) for r in split[:N_OUTFITS]]
    tmp = Path(tempfile.mkdtemp(prefix="test_clo_"))
    results = tmp / "valid_clo_results.jsonl"
    rows = synthetic_results(ids)
    for r in rows:
        append_jsonl(results, r)
    original_text = results.read_text(encoding="utf-8")
    append_jsonl(results, rows[0])                     # a repeated line (a run interrupted after a write)
    dup_text = results.read_text(encoding="utf-8")

    bounds = co.iqr_bounds(read_jsonl(results, missing=[], partial=True))
    outliers = list(dict.fromkeys(str(s) for s in bounds["outliers"]["set_id"]))
    fake = {sid: (1.0 if i % 3 == 0 else 3.5 if i % 3 == 1 else None) for i, sid in enumerate(outliers)}

    def fake_process(sample_idx, rec, *, seed, attempt, stage="clo"):
        sid = str(rec["set_id"])
        return {"set_id": sid, "attempt": attempt, "seed": dp.outfit_seed(seed, stage, sid, attempt),
                "parse": "fake", "total_clo": fake[sid], "raw_output": "", "error": None}

    saved = (ce.setup_clo, ce.estimate_outfit, dp.model_dir, sys.argv)
    ce.setup_clo = lambda *a, **k: None
    ce.estimate_outfit = fake_process
    dp.model_dir = lambda *a, **k: Path("/nonexistent-model")
    tables = tmp / "tables"  # stand-ins: the re-inference is faked, so only their presence is checked
    tables.mkdir()
    for name in (paths.ENSEMBLE_CLO, paths.SINGLE_ITEMS_CLO):
        (tables / name).write_text("[]", encoding="utf-8")
    sys.argv = ["clo_outliers.py", "--split", "valid", "--results-file", str(results), "--out-dir", str(tmp),
                "--clo-reference-dir", str(tables)]
    try:
        co.main()
    finally:
        ce.setup_clo, ce.estimate_outfit, dp.model_dir, sys.argv = saved

    final = read_jsonl(results, missing=[], partial=True)
    ids = [str(r["set_id"]) for r in final]
    adopted = [s for s in outliers if fake[s] is not None and 0 <= fake[s] <= 3]
    check("flow: 12 outliers re-inferred", len(outliers) == len(HIGH), str(len(outliers)))
    check("flow: backup equals the file before correction",
          Path(str(results) + ".bak").read_text(encoding="utf-8") == dup_text)
    check("flow: one line per set_id after rewrite", len(ids) == len(set(ids)) == N_OUTFITS, f"{len(ids)} lines")
    check("flow: order kept",
          ids == list(dict.fromkeys(str(r["set_id"])
                                    for r in (json.loads(l) for l in original_text.splitlines() if l.strip()))))
    by_id = {str(r["set_id"]): r["total_clo"] for r in final}
    check("flow: adopted values written", all(by_id[s] == 1.0 for s in adopted), f"{len(adopted)} adopted")
    check("flow: rejected values unchanged",
          all(by_id[s] != 3.5 and by_id[s] is not None for s in outliers if s not in adopted))
    with open(tmp / "clo_outliers_valid.csv", encoding="utf-8") as f:
        out_rows = list(csv.DictReader(f))
    check("flow: outlier csv has every outlier", len(out_rows) == len(outliers), str(len(out_rows)))
    reasons = {r["reason"] for r in out_rows}
    check("flow: reasons recorded", reasons == {"corrected", "new_value_outside_0_3", "reinference_failed"},
          str(reasons))
    with open(tmp / "clo_flags_valid.csv", encoding="utf-8") as f:
        flags = list(csv.DictReader(f))
    check("flow: uncorrected outliers flagged",
          sum("outlier_not_corrected" in f["flags"] for f in flags) == len(outliers) - len(adopted))
    check("flow: values above 3 flagged", sum("outside_0_3" in f["flags"] for f in flags) ==
          sum(1 for v in by_id.values() if v is not None and not 0 <= v <= 3))
    check("flow: raw log of every re-inference",
          len(read_jsonl(tmp / "clo_valid_outlier_raw.jsonl", missing=[], partial=True)) == len(outliers))
    shutil.rmtree(tmp)


def test_wide_fallback() -> None:
    """Only answers without any number get the wider text pattern."""
    t = ("[REASONING]\n- Outfit includes a multi-layered dress (0.91 CLO).\n- Pumps add 0.02 CLO.\n"
         "- Total estimated CLO value: 0.93.\n- Accessories (bag, shoes) are excluded.")
    check("wide fallback: the answer of test outfit 207664199 gives 0.93", ce.parse_clo(t) == (0.93, "fallback_wide"),
          str(ce.parse_clo(t)))
    out = '```json\n{"total_clo": 3.28}\n```\nTotal estimated CLO value: 0.85'
    check("wide fallback: a JSON value above 3 is still kept", ce.parse_clo(out) == (3.28, "json_out_of_range"),
          str(ce.parse_clo(out)))
    check("wide fallback: no number at all is still a failure", ce.parse_clo("no estimate")[1] == "fail")


def test_reference_dir() -> None:
    args = argparse.Namespace(clo_reference_dir=None, out_dir=Path("DATA") / paths.CLO_FOLDER)
    check("--clo-reference-dir defaults to <data-dir>/clo_reference and is recorded in the arguments",
          ce.reference_dir(args) == Path("DATA") / paths.CLO_REFERENCE_FOLDER == args.clo_reference_dir,
          str(args.clo_reference_dir))
    given = argparse.Namespace(clo_reference_dir=Path("tables"), out_dir=Path("DATA") / paths.CLO_FOLDER)
    check("a given --clo-reference-dir is kept", ce.reference_dir(given) == Path("tables"))


if __name__ == "__main__":
    sys.exit(run_checks(test_parsing, test_outlier_bounds, test_outlier_flow, test_wide_fallback,
                        test_reference_dir))
