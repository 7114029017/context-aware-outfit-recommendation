#!/usr/bin/env python3
"""Checks for clo_reference.py (no model, no GPU).

The CLO sources and the thesis's tables are not distributed (docs/data.md): checks 2-4 need the five transcriptions
in data/references/clo_sources/, check 3 also the thesis's tables in data/references/clo/; without them they are
skipped.

1. Without the sources the script stops and names all five files and docs/data.md.
2. The five sources equal the transcriptions of the published data; the built ensemble table: every source ensemble
   once (17 ASHRAE, 70 RP-1760, 16 Zhao), sorted by clo, ASHRAE references written out.
3. With the thesis's conventions (the defaults), the built tables against the thesis's tables (data/references/clo/):
   single_items_clo.json byte-identical; ensemble_clo.json differs only in 18 ensemble names and one RP-1760 ensemble
   that the thesis's table holds twice, so every value of the thesis's table comes from the sources.
4. The value options change only the values they name.

Run: python tests/dataprep/test_clo_reference.py
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dataprep import clo_reference as cr  # noqa: E402
from common import paths  # noqa: E402
from common.io import read_csv, sha256  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import catch_stop, check, run_checks, skip  # noqa: E402

NO_SOURCES = "the CLO sources are not in data/references/clo_sources/ (not distributed: docs/data.md)"
HAVE_SOURCES = not cr.missing_sources()
HAVE_THESIS_TABLES = all((cr.THESIS_TABLES / n).is_file() for n in (paths.ENSEMBLE_CLO, paths.SINGLE_ITEMS_CLO))


def build(rp: str = "IT", zhao: str = "est_avg", disambiguate: bool = False):
    args = argparse.Namespace(rp_value=rp, zhao_garment_value=zhao, disambiguate=disambiguate)
    return cr.build_ensembles(args), cr.build_single_items(args)


def test_missing_sources() -> None:
    saved = cr.SOURCES
    with tempfile.TemporaryDirectory() as d:
        cr.SOURCES = Path(d)
        try:
            _, message = catch_stop(cr.require_sources)
        finally:
            cr.SOURCES = saved
    check("without the sources: stops, naming the five files and docs/data.md",
          message is not None and all(name in message for name in cr.SOURCE_FILES) and "docs/data.md" in message,
          message or "did not stop")


def test_built() -> None:
    if not HAVE_SOURCES:
        skip(f"built tables: {NO_SOURCES}")
        return
    differing = [n for n, (_, digest) in cr.SOURCE_FILES.items() if sha256(cr.SOURCES / n) != digest]
    check("the five sources equal the transcriptions of the published data", not differing, str(differing))
    ens, _ = build()
    counts = {s: sum(e["source"] == s for e in ens) for s in cr.SOURCE_ORDER}
    check("built: 17 ASHRAE + 70 RP-1760 + 16 Zhao ensembles", counts == {"ASHRAE": 17, "RP-1760": 70, "Zhao": 16},
          str(counts))
    keys = [(e["source"], e["ref"]) for e in ens]
    check("built: every source ensemble once", len(keys) == len(set(keys)) == 103)
    check("built: sorted by clo", all(a["clo"] <= b["clo"] for a, b in zip(ens, ens[1:])))
    check("built: ASHRAE references written out", not any("#" in e["description"] for e in ens))


def test_thesis_tables() -> None:
    if not (HAVE_SOURCES and HAVE_THESIS_TABLES):
        missing = (NO_SOURCES if not HAVE_SOURCES
                   else "the thesis's tables are not in data/references/clo/ (not distributed)")
        skip(f"against the thesis's tables: {missing}")
        return
    ens, singles = build()
    s = cr.compare_with_thesis_table("single_items_clo.json", cr.dumps_single_items(singles))
    check("thesis conventions: single_items_clo.json byte-identical to the thesis's table",
          s["present"] and s["byte_identical_file"])
    e = cr.compare_with_thesis_table("ensemble_clo.json", cr.dumps_ensembles(ens))
    check("thesis conventions: 104 entries in the thesis's ensemble table, 103 built",
          e["counts"] == {"thesis_table": 104, "built_table": 103}, str(e["counts"]))
    check("thesis conventions: 18 ensemble names differ, plus the repeated entry",
          (len(e["only_in_built_table"]), len(e["only_in_thesis_table"])) == (18, 19),
          f"{len(e['only_in_built_table'])} / {len(e['only_in_thesis_table'])}")
    thesis_values = sorted(x["clo"] for x in json.loads((cr.THESIS_TABLES / paths.ENSEMBLE_CLO).read_bytes()))
    check("thesis conventions: every value of the thesis's table comes from the sources (1.22 twice)",
          thesis_values == sorted([x["clo"] for x in ens] + [1.22]))
    value = lambda row: float(row.split(" | ")[0])  # noqa: E731
    differing = sorted(map(value, e["only_in_thesis_table"]))
    differing.remove(1.22)
    check("thesis conventions: the 18 differing names keep their values",
          differing == sorted(map(value, e["only_in_built_table"])))


def test_options() -> None:
    if not HAVE_SOURCES:
        skip(f"value options: {NO_SOURCES}")
        return
    base_e, base_s = build()
    ens, singles = build(rp="Icl", zhao="measured", disambiguate=True)
    rp_rows = {r["ref"]: r for r in read_csv(cr.SOURCES / cr.RP_ENSEMBLES)}
    got = {e["ref"]: e["clo"] for e in ens if e["source"] == "RP-1760"}
    check("--rp-value Icl: RP-1760 values are Icl", got == {k: float(r["Icl_clo"]) for k, r in rp_rows.items()})
    other = lambda es: sorted((e["source"], e["ref"], e["clo"]) for e in es if e["source"] != "RP-1760")  # noqa: E731
    check("--rp-value Icl: ASHRAE and Zhao unchanged", other(ens) == other(base_e))
    zhao = {r["name"]: float(r["measured_clo"]) for r in read_csv(cr.SOURCES / cr.ZHAO_GARMENTS)}
    upper_lower = [i for g in ("上衣", "下著") for i in singles[g] if i["name"] in zhao and i["name"] != "Coveralls"]
    check("--zhao-garment-value measured", all(i["clo"] == zhao[i["name"]] for i in upper_lower),
          f"{len(upper_lower)} items")
    names = [i["name"] for g in singles.values() for i in g]
    check("--disambiguate: no vest name repeats", sum("Sleeveless vest" in n for n in names) == 0
          and len([n for n in names if "vest (" in n]) == 4)
    check("group sizes 9/45/28/7", [len(v) for v in base_s.values()] == [9, 45, 28, 7])


if __name__ == "__main__":
    sys.exit(run_checks(test_missing_sources, test_built, test_thesis_tables, test_options))
