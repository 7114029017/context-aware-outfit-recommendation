#!/usr/bin/env python3
"""Build the CLO reference tables of the CLO step from the published sources (data-preparation step 0b).

The CLO step (src/dataprep/clo_estimate.py) puts two tables into its prompt: ensemble_clo.json (clothing ensembles
with a clo value) and single_items_clo.json (garments in four groups). This script builds both from values
transcribed from three publications into the five files of data/references/clo_sources/ (SOURCE_FILES). The terms of
the publications do not allow, or do not clearly allow, redistributing these transcriptions, so the files are not in
the repository: each user transcribes them as docs/data.md (The CLO sources) describes, and the script compares every
file with the SHA-256 of the transcription that the published data were built from:

  ASHRAE   ANSI/ASHRAE Addendum h to ANSI/ASHRAE Standard 55-2010, Table 5.2.2.2A "Clothing Insulation Values for
           Typical Ensembles" (17 ensembles, Icl) and Table 5.2.2.2B "Garment Insulation" (55 garments, Iclu).
  RP-1760  Smallcombe, Hodder, Kuklane, Młynarczyk, Loveday, Petersson, Halder, Havenith, "Updated Database of
           Clothing Thermal Insulation and Vapor Permeability Values of Western Ensembles for Use in ASHRAE Standard
           55, ISO 7730, and ISO 9920; Results of ASHRAE RP-1760", ASHRAE Transactions 127(1), 2021: Tables 1 and 2,
           standing posture, 70 ensembles with IT (total insulation) and Icl (clothing insulation), and the garments
           of each ensemble from the appendix.
  Zhao     Zhao et al., clothing insulation estimation vs. thermal-manikin measurement, SSRN preprint 5357611:
           Tables 1 and 2 (20 upper and 14 lower garments), Table 3 and Appendix B (16 ensembles); estimated
           min/max/average/SD and the measured value.

ensemble_clo.json holds the ASHRAE, RP-1760 and Zhao ensembles sorted by clo (ties keep that order); ASHRAE "#2 plus
..." references are written out, RP-1760 garments joined with " + ", Zhao ensembles named "<upper> + <lower>".
single_items_clo.json holds the 55 ASHRAE garments and the 34 Zhao garments, grouped into 內搭 / 上衣 / 下著 / 鞋子
(underwear, tops, bottoms, footwear: the groups of the thesis's table).

Value conventions:
  --rp-value IT|Icl          RP-1760 ensembles: IT or Icl. ASHRAE and Zhao give clothing insulation (Icl type);
                             RP-1760 IT is about 0.55 clo higher for the same clothing.
  --zhao-garment-value est_avg|measured
                             Zhao single garments: estimated average or measured value.
  --disambiguate             rename the ASHRAE garments whose name repeats with another value ("Sleeveless vest" is
                             both a sweater and a suit vest).
The formal data use --rp-value Icl --zhao-garment-value measured --disambiguate. The defaults are the conventions of the
thesis's tables (data/references/clo/, not distributed either), which also differ from the sources in 18 ensemble names
and hold one RP-1760 ensemble twice; where those tables are present, the manifest lists every difference between them
and the built tables.

Usage:
    python src/dataprep/clo_reference.py --rp-value Icl --zhao-garment-value measured --disambiguate \\
        --out-dir DATA/clo_reference

Writes to --out-dir: ensemble_clo.json and single_items_clo.json in the format of the thesis's tables, and
manifest_clo_reference.json (the SHA-256 of the sources and whether each equals the published data's, counts, the
comparison with the thesis's tables).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_csv, sha256  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

SOURCES = paths.CLO_SOURCES
THESIS_TABLES = paths.THESIS_CLO_TABLES
ASHRAE_ENSEMBLES = "ashrae55_2010h_ensembles.csv"
ASHRAE_GARMENTS = "ashrae55_2010h_garments.csv"
RP_ENSEMBLES = "rp1760_ensembles.csv"
ZHAO_ENSEMBLES = "zhao2025_ensembles.csv"
ZHAO_GARMENTS = "zhao2025_garments.csv"
# the five transcriptions (docs/data.md, The CLO sources): file -> (where in the publication, the SHA-256 of the
# transcription that the published data were built from)
SOURCE_FILES = {
    ASHRAE_ENSEMBLES: ("ANSI/ASHRAE Standard 55-2010 Addendum h, Table 5.2.2.2A",
                       "404315715662c2b981c63934a7e3dcb4fa61fb8c1320beb4e570fd0ce462a230"),
    ASHRAE_GARMENTS: ("ANSI/ASHRAE Standard 55-2010 Addendum h, Table 5.2.2.2B",
                      "21ce14a0d881721db773abf3ace9ce9a1f99a5aca39de6af138b7713eb651fb2"),
    RP_ENSEMBLES: ("Smallcombe et al. 2021 (ASHRAE RP-1760), Tables 1 and 2, standing posture",
                   "af24ca171b46bcab339f805f4abd8a9763ed1a977d2b9da34aaf105770a447a4"),
    ZHAO_ENSEMBLES: ("Zhao et al., SSRN 5357611, Table 3 and Appendix B",
                     "6a3c8ce017409cb80608a102cfb312f9ab82d4fda512dbc0d5818e2de7121251"),
    ZHAO_GARMENTS: ("Zhao et al., SSRN 5357611, Tables 1 and 2",
                    "457994fa8d2a256d7902c6d6536426b968b579cbcfb515403c4630d0010ba00f"),
}
SOURCE_ORDER = {"ASHRAE": 0, "RP-1760": 1, "Zhao": 2}

# ASHRAE Table 5.2.2.2B sections and the Zhao garments -> the four groups of single_items_clo.json, in the order of the
# thesis's table. The standard lists panty hose/stockings under footwear; the thesis's table puts it last in 內搭
# (underwear).
GROUPS = [
    ("內搭", [("ASHRAE", "Underwear"), ("ASHRAE:item", "Panty hose/stockings")]),
    ("上衣", [("ASHRAE", "Shirts and Blouses"), ("ASHRAE", "Sweaters"), ("ASHRAE", "Suit Jackets and Vests"),
             ("Zhao", "U"), ("ASHRAE", "Sleepwear and Robes")]),
    ("下著", [("ASHRAE", "Trousers and Coveralls"), ("ASHRAE", "Dress and Skirts"), ("Zhao", "L")]),
    ("鞋子", [("ASHRAE", "Footwear")]),
]
# garment names completed with the standard's section heading
SECTION_NAMES = {
    ("Sweaters", "Long-sleeve (thin)"): "Long-sleeve sweater (thin)",
    ("Sweaters", "Long-sleeve (thick)"): "Long-sleeve sweater (thick)",
    ("Suit Jackets and Vests", "Single-breasted (thin)"): "Single-breasted jacket (thin)",
    ("Suit Jackets and Vests", "Single-breasted (thick)"): "Single-breasted jacket (thick)",
    ("Suit Jackets and Vests", "Double-breasted (thin)"): "Double-breasted jacket (thin)",
    ("Suit Jackets and Vests", "Double-breasted (thick)"): "Double-breasted jacket (thick)",
}
# --disambiguate: names that Table 5.2.2.2B gives twice, with different values
DISAMBIGUATED = {
    ("Sweaters", "Sleeveless vest (thin)"): "Sleeveless sweater vest (thin)",
    ("Sweaters", "Sleeveless vest (thick)"): "Sleeveless sweater vest (thick)",
    ("Suit Jackets and Vests", "Sleeveless vest (thin)"): "Sleeveless suit vest (thin)",
    ("Suit Jackets and Vests", "Sleeveless vest (thick)"): "Sleeveless suit vest (thick)",
}


def missing_sources() -> list[str]:
    """The transcriptions that are not in SOURCES, each with its place in the publication."""
    return [f"{name} ({part})" for name, (part, _) in SOURCE_FILES.items() if not (SOURCES / name).is_file()]


def require_sources() -> None:
    """Stop, naming every missing transcription, unless all five are in SOURCES."""
    missing = missing_sources()
    if missing:
        stop(STEP, f"{len(missing)} of the {len(SOURCE_FILES)} CLO sources are not in {dp.repo_rel(SOURCES)}: "
                   f"{'; '.join(missing)}. The publications' tables are not distributed: transcribe them as "
                   "docs/data.md (The CLO sources) describes")


def plain(text: str) -> str:
    """ASCII quotes and no space after '/' ("Trainers/sneakers"), the spelling of the thesis's tables."""
    for a, b in (("“", '"'), ("”", '"'), ("‘", "'"), ("’", "'"), ("/ ", "/")):
        text = text.replace(a, b)
    return text


# ---------------------------------------------------------------- ensembles
def ashrae_ensembles() -> list[dict]:
    rows = {r["no"]: r for r in read_csv(SOURCES / ASHRAE_ENSEMBLES)}

    def written_out(no: str) -> str:  # "#2 plus suit jacket" -> "Trousers, long-sleeve shirt plus suit jacket"
        text = rows[no]["garments_included"]
        if text.startswith("#"):
            ref, rest = text[1:].split(" ", 1)
            text = written_out(ref) + " " + rest
        return text

    return [{"source": "ASHRAE", "ref": no, "description": written_out(no), "clo": float(r["Icl_clo"])}
            for no, r in rows.items()]


def rp_ensembles(value: str) -> list[dict]:
    return [{"source": "RP-1760", "ref": r["ref"],
             "description": " + ".join(plain(g.strip()) for g in r["garments"].split("|")),
             "clo": float(r[f"{value}_clo"])} for r in read_csv(SOURCES / RP_ENSEMBLES)]


def zhao_ensembles() -> list[dict]:
    names = {r["code"]: r["name"] for r in read_csv(SOURCES / ZHAO_GARMENTS)}
    return [{"source": "Zhao", "ref": r["code"],
             "description": " + ".join(names[c] for c in r["components"].split("+")),
             "clo": float(r["measured_clo"])} for r in read_csv(SOURCES / ZHAO_ENSEMBLES)]


def build_ensembles(args) -> list[dict]:
    entries = ashrae_ensembles() + rp_ensembles(args.rp_value) + zhao_ensembles()
    # stable sort: ties keep ASHRAE, RP-1760, Zhao and the order inside each source
    return sorted(entries, key=lambda e: (e["clo"], SOURCE_ORDER[e["source"]]))


# ---------------------------------------------------------------- single garments
def build_single_items(args) -> dict:
    ashrae = read_csv(SOURCES / ASHRAE_GARMENTS)
    zhao = read_csv(SOURCES / ZHAO_GARMENTS)
    groups = {}
    for group, parts in GROUPS:
        items = []
        for kind, which in parts:
            if kind == "ASHRAE":
                rows = [r for r in ashrae if r["section"] == which and r["garment"] != "Panty hose/stockings"]
                for r in rows:
                    key = (r["section"], r["garment"])
                    name = ((DISAMBIGUATED.get(key) if args.disambiguate else None)
                            or SECTION_NAMES.get(key, r["garment"]))
                    items.append({"name": name, "clo": float(r["Iclu_clo"])})
            elif kind == "ASHRAE:item":
                r = next(r for r in ashrae if r["garment"] == which)
                items.append({"name": r["garment"], "clo": float(r["Iclu_clo"])})
            else:
                items += [{"name": r["name"], "clo": float(r[f"{args.zhao_garment_value}_clo"])}
                          for r in zhao if r["code"].startswith(which)]
        groups[group] = items
    return groups


# ---------------------------------------------------------------- file format of the thesis's tables
def dumps_ensembles(entries: list[dict]) -> bytes:
    return json.dumps([{"description": e["description"], "clo": e["clo"]} for e in entries],
                      ensure_ascii=False, indent=2).encode("utf-8")


def dumps_single_items(groups: dict) -> bytes:
    """One garment per line, two decimals."""
    blocks = []
    for group, items in groups.items():
        lines = ",\n".join(f'    {{"name": {json.dumps(i["name"], ensure_ascii=False)}, "clo": {i["clo"]:.2f}}}'
                           for i in items)
        blocks.append(f'  {json.dumps(group, ensure_ascii=False)}: [\n{lines}\n  ]')
    return ("{\n" + ",\n".join(blocks) + "\n}").encode("utf-8")


def compare_with_thesis_table(name: str, built: bytes) -> dict:
    """The built table against the thesis's table of the same name: same content, same bytes, entries on one side."""
    path = THESIS_TABLES / name
    if not path.is_file():
        return {"thesis_table": str(path), "present": False}
    old_raw = path.read_bytes()
    old, new = json.loads(old_raw), json.loads(built)
    result = {"thesis_table": str(path.relative_to(paths.REPO_ROOT)), "present": True,
              "thesis_table_sha256": sha256(path),
              "same_content": old == new, "byte_identical_file": old_raw == built}
    if name == paths.ENSEMBLE_CLO:
        o = [(e["description"], e["clo"]) for e in old]
        n = [(e["description"], e["clo"]) for e in new]
        result["only_in_thesis_table"] = [f"{c} | {d}" for d, c in o if (d, c) not in n]
        result["only_in_built_table"] = [f"{c} | {d}" for d, c in n if (d, c) not in o]
    else:
        o = [(g, i["name"], i["clo"]) for g, items in old.items() for i in items]
        n = [(g, i["name"], i["clo"]) for g, items in new.items() for i in items]
        result["only_in_thesis_table"] = [f"{g} | {c} | {d}" for g, d, c in o if (g, d, c) not in n]
        result["only_in_built_table"] = [f"{g} | {c} | {d}" for g, d, c in n if (g, d, c) not in o]
    result["counts"] = {"thesis_table": len(o), "built_table": len(n)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rp-value", choices=["IT", "Icl"], default="IT")
    parser.add_argument("--zhao-garment-value", choices=["est_avg", "measured"], default="est_avg")
    parser.add_argument("--disambiguate", action="store_true")
    parser.add_argument("--out-dir", type=Path, help="output folder, e.g. <data-dir>/clo_reference (required)")
    args = parser.parse_args()
    dp.require_options(parser, args, "out_dir")
    out_dir = args.out_dir
    require_sources()

    ensembles = build_ensembles(args)
    singles = build_single_items(args)
    files = {paths.ENSEMBLE_CLO: dumps_ensembles(ensembles), paths.SINGLE_ITEMS_CLO: dumps_single_items(singles)}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out_dir / name).write_bytes(data)
    comparison = {name: compare_with_thesis_table(name, data) for name, data in files.items()}
    per_source = {s: sum(e["source"] == s for e in ensembles) for s in SOURCE_ORDER}
    sources = {name: sha256(SOURCES / name) for name in SOURCE_FILES}
    differing = [name for name, digest in sources.items() if digest != SOURCE_FILES[name][1]]
    dp.write_manifest(out_dir, paths.CLO_REFERENCE_FOLDER, vars(args), {
        "sources": sources,
        "sources_differing_from_published_data": differing,
        "ensembles_per_source": per_source,
        "single_items_per_group": {g: len(v) for g, v in singles.items()},
        "outputs": {name: sha256(out_dir / name) for name in files},
        "comparison_with_thesis_tables": comparison,
    })
    print(f"[CLO REFERENCE] rp-value={args.rp_value} zhao-garment-value={args.zhao_garment_value}"
          f"{' disambiguate' if args.disambiguate else ''} -> {out_dir}")
    print(f"  ensembles {len(ensembles)} {per_source}; single items {sum(len(v) for v in singles.values())} "
          f"{ {g: len(v) for g, v in singles.items()} }")
    for name in differing:
        print(f"  [WARN] {name} differs from the transcription of the published data (SHA-256 "
              f"{SOURCE_FILES[name][1][:16]}...): the tables and every later step differ from the published data")
    if not differing:
        print(f"  the {len(SOURCE_FILES)} sources equal the transcriptions of the published data")
    for name, r in comparison.items():
        if not r["present"]:
            print(f"  {name}: the thesis's table is not in data/references/clo/ (not distributed); not compared")
            continue
        print(f"  {name} vs the thesis's table: same content {r['same_content']}, "
              f"byte-identical {r['byte_identical_file']}, counts {r['counts']}")
        for key in ("only_in_thesis_table", "only_in_built_table"):
            for line in r[key]:
                print(f"    {key}: {line}")


if __name__ == "__main__":
    main()
