#!/usr/bin/env python3
"""MET candidate list from the 2024 Adult Compendium of Physical Activities (data-preparation step 0).

Rule: sort the Compendium activities by MET value (ties keep the Compendium order) and keep the first activity of every
(MET value, Major Heading) pair. Applied to all 1,111 activities this gives 459 entries.

The table rows and their order come from `pdftotext -bbox` word positions (a row's description is every word nearest
to its code). When PyPDF2 is installed, a row that PyPDF2 also extracts as a complete line keeps PyPDF2's description
string, with its spacing; the rows whose description wraps around the code take the word-position text. The formal
data were made with PyPDF2 3.0.1, so it must be installed for a byte-identical list
(python -m pip install PyPDF2==3.0.1).

Usage:
    python src/dataprep/met_list.py --out-dir DATA/met_list [--pdf PDF] [--allow-other-pdf]
    python src/dataprep/met_list.py --rows FILE [--pdf PDF]

--rows writes every one of the 1,111 rows, in Compendium order and in the format of the list: the published data
folder has the Compendium's activity descriptions as markers, and scripts/tools/restore_text.py fills them back from
this file.

The thesis's list (data/references/met/adult_activity_compendium_sorted_2024.json, 457 entries) lacks 14 of the 1,111
rows. Its descriptions are the Compendium's text, so it is not distributed; where it is present, the comparison with
it is printed and kept in the manifest.

Writes to --out-dir: met_candidates_full.json (a list of MajorHeading, ActivityCode, METValue, ActivityDescription;
indent 2, CRLF line ends, no final newline, the format of the thesis's list) and manifest_met_list_full.json. Needs
pdftotext (poppler-utils) and the pinned Compendium PDF (scripts/download.sh --with-compendium).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256  # noqa: E402
from common import paths  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

PDF_SHA256 = paths.model("compendium")["sha256"]  # the pinned Compendium file (configs/models.tsv)
PDF_URL = paths.model("compendium")["repository"]
THESIS_LIST = paths.THESIS_MET_LIST
HEADINGS = ["Bicycling", "Conditioning Exercise", "Dancing", "Fishing & Hunting", "Home Activities", "Home Repair",
            "Inactivity", "Lawn & Garden", "Miscellaneous", "Music Playing", "Occupation", "Running", "Self Care",
            "Sexual Activity", "Sports", "Transportation", "Walking", "Water Activities", "Winter Activities",
            "Religious Activities", "Volunteer Activities", "Video Games"]
WORD = re.compile(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>')
TEXT_ROW = re.compile(r"^\s*(?P<head>" + "|".join(map(re.escape, HEADINGS)) +
                      r")\s+(?P<code>\d{5})\s+(?P<met>\d+(?:\.\d+)?)(?:\s+(?P<desc>\S.*?))?\s*$")


def default_pdf() -> Path:
    recorded = paths.local_record(paths.COMPENDIUM_RECORD)
    if recorded:
        return Path(recorded)
    return paths.REPO_ROOT / paths.model("compendium")["folder"]


def compendium_rows(pdf: Path) -> list[dict]:
    """Table rows in Compendium order from `pdftotext -bbox` word positions
    (src/analyses/supplementary/met_reference_check.py uses them too): codes at x 120-195 pt, heading left of 125 pt,
    MET between the code and the description column; each word joins the nearest code line. desc_on_code_line: the
    row has description words on its code's line (a long description that wraps above and below its code has none)."""
    xhtml = subprocess.run(["pdftotext", "-bbox", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    rows = []
    for page, chunk in enumerate(xhtml.split("<page ")[1:], 1):
        words = [(float(a), float(b), float(c), float(d), html.unescape(w)) for a, b, c, d, w in WORD.findall(chunk)]
        header = [w[0] for w in words if w[4] == "Activity" and w[0] > 240]
        desc_x = min(header) if header else 240.0
        codes = sorted((w for w in words if re.fullmatch(r"\d{5}", w[4]) and 120 < w[0] < 195), key=lambda w: w[1])
        cells = [{"page": page, "y": (c[1] + c[3]) / 2, "code": c[4], "head": [], "met": [], "desc": []} for c in codes]
        for w in words:
            if w in codes or not cells:
                continue
            yc = (w[1] + w[3]) / 2
            if yc < cells[0]["y"] - 12 or yc > cells[-1]["y"] + 25:
                continue  # page title, column header, footer
            cell = min(cells, key=lambda c: abs(c["y"] - yc))
            column = "head" if w[0] < 125 else "met" if w[0] < desc_x - 5 else "desc"
            cell[column].append((round(yc, 1), w[0], w[4]))
        for c in cells:
            rows.append({"page": c["page"], "code": c["code"],
                         "head": " ".join(t for _, _, t in sorted(c["head"])),
                         "met": float(" ".join(t for _, _, t in sorted(c["met"]))),
                         "desc": " ".join(t for _, _, t in sorted(c["desc"])),
                         "desc_on_code_line": any(abs(y - c["y"]) < 2.0 for y, _, _ in c["desc"])})
    return rows


def pypdf2_descriptions(pdf: Path) -> tuple[dict, str] | tuple[None, None]:
    """{code: (heading, MET, description)} for every line PyPDF2 extracts as a complete table row, or None."""
    try:
        import PyPDF2
    except ImportError:
        return None, None
    found = {}
    for page in PyPDF2.PdfReader(str(pdf)).pages:
        for line in (page.extract_text() or "").split("\n"):
            m = TEXT_ROW.match(line)
            if m and m.group("desc"):
                found[m.group("code")] = (m.group("head"), float(m.group("met")), m.group("desc").strip())
    return found, PyPDF2.__version__


def thesis_rule(rows: list[dict]) -> list[dict]:
    """The thesis rule: sort by MET value (stable, so ties keep the Compendium order); keep the first
    activity per (MET value, Major Heading)."""
    seen, kept = set(), []
    for r in sorted(rows, key=lambda r: r["met"]):
        if (r["met"], r["head"]) not in seen:
            seen.add((r["met"], r["head"]))
            kept.append(r)
    return kept


def to_entries(rows: list[dict]) -> list[dict]:
    return [{"MajorHeading": r["head"], "ActivityCode": r["code"], "METValue": r["met"],
             "ActivityDescription": r["desc"]} for r in rows]


def dumps_list(entries: list[dict]) -> bytes:
    """The file format of the thesis's list: indent 2, UTF-8 without escapes, CRLF line ends, no final newline."""
    return json.dumps(entries, ensure_ascii=False, indent=2).replace("\n", "\r\n").encode("utf-8")


def compare_with_thesis_list(entries: list[dict], thesis: list[dict]) -> dict:
    """Entry-by-entry comparison with the thesis's list."""
    thesis_by = {str(e["ActivityCode"]): e for e in thesis}
    new_by = {e["ActivityCode"]: e for e in entries}
    thesis_groups = {(float(e["METValue"]), e["MajorHeading"]): str(e["ActivityCode"]) for e in thesis}
    new_groups = {(e["METValue"], e["MajorHeading"]): e["ActivityCode"] for e in entries}
    same_fields = sum(1 for c, e in new_by.items() if c in thesis_by and e == {
        "MajorHeading": thesis_by[c]["MajorHeading"], "ActivityCode": str(thesis_by[c]["ActivityCode"]),
        "METValue": float(thesis_by[c]["METValue"]), "ActivityDescription": thesis_by[c]["ActivityDescription"]})
    return {
        "entries": len(entries), "thesis_entries": len(thesis),
        "identical_in_all_fields": same_fields,
        "same_codes_same_order": [e["ActivityCode"] for e in entries] == [str(e["ActivityCode"]) for e in thesis],
        "groups_added": sorted(f"{h} {m} -> {c}" for (m, h), c in new_groups.items() if (m, h) not in thesis_groups),
        "groups_removed": sorted(f"{h} {m} -> {c}" for (m, h), c in thesis_groups.items() if (m, h) not in new_groups),
        "representative_changed": sorted(f"{h} {m}: {thesis_groups[(m, h)]} -> {c}" for (m, h), c in new_groups.items()
                                         if (m, h) in thesis_groups and thesis_groups[(m, h)] != c),
        "byte_identical_file": dumps_list(entries) == THESIS_LIST.read_bytes() if THESIS_LIST.is_file() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", type=Path, default=None, help="default: .local/compendium_pdf.txt")
    parser.add_argument("--out-dir", type=Path,
                        help="output folder, e.g. <data-dir>/met_list (required without --rows)")
    parser.add_argument("--rows", type=Path, help="write every Compendium row to this file (for the restore of the "
                                                  "activity descriptions; also without --out-dir)")
    parser.add_argument("--allow-other-pdf", action="store_true",
                        help="accept a PDF whose SHA-256 differs from the pinned one")
    args = parser.parse_args()
    if args.rows is None:
        dp.require_options(parser, args, "out_dir")

    pdf = (args.pdf or default_pdf()).expanduser().resolve()
    if not pdf.is_file():
        stop(STEP, f"Compendium PDF not found: {pdf} (bash scripts/download.sh --with-compendium)")
    if shutil.which("pdftotext") is None:
        stop(STEP, "pdftotext not found (sudo apt install poppler-utils)")
    pdf_sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if pdf_sha != PDF_SHA256 and not args.allow_other_pdf:
        stop(STEP, f"{pdf} is not the pinned Compendium ({PDF_URL}, SHA-256 {PDF_SHA256[:16]}...)")

    rows = compendium_rows(pdf)
    texts, pypdf2_version = pypdf2_descriptions(pdf)
    if texts is None:
        print("[WARN] PyPDF2 not installed: descriptions come from word positions (single spaces), so the list "
              "differs from the formal data in spacing (pip install PyPDF2==3.0.1)")
    else:
        for r in rows:
            if r["code"] in texts:
                head, met, desc = texts[r["code"]]
                if (head, met) != (r["head"], r["met"]):
                    stop(STEP, f"PyPDF2 and word positions disagree for {r['code']}: {(head, met)} vs "
                               f"{(r['head'], r['met'])}", 1)
                r["desc"] = desc
    if args.rows is not None:
        args.rows.parent.mkdir(parents=True, exist_ok=True)
        args.rows.write_bytes(dumps_list(to_entries(rows)))
        print(f"[MET LIST] {len(rows)} Compendium rows -> {args.rows}")
        if args.out_dir is None:
            return
    entries = to_entries(thesis_rule(rows))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / paths.MET_CANDIDATES_FILE
    out.write_bytes(dumps_list(entries))
    thesis = json.loads(THESIS_LIST.read_text(encoding="utf-8")) if THESIS_LIST.is_file() else []
    result = compare_with_thesis_list(entries, thesis) if thesis else {}
    wrapped = [r["code"] for r in rows if texts is not None and r["code"] not in texts]
    dp.write_manifest(args.out_dir, "met_list_full", vars(args), {
        "pdf": str(pdf), "pdf_sha256": pdf_sha, "pdf_pinned": pdf_sha == PDF_SHA256,
        "compendium_rows": len(rows), "rows_used": len(rows),
        "rows_with_wrapped_description": wrapped,
        "description_source": f"PyPDF2 {pypdf2_version} text (word positions for rows PyPDF2 does not extract)"
                              if texts is not None else "pdftotext -bbox word positions",
        "output": str(out), "output_sha256": sha256(out),
        "comparison_with_thesis_list": result,
    })
    print(f"[MET LIST] {len(rows)} Compendium rows -> {len(entries)} entries -> {out}")
    if result:
        print(f"[MET LIST] vs the thesis's list ({len(thesis)}): identical in all fields "
              f"{result['identical_in_all_fields']}, same codes and order {result['same_codes_same_order']}, "
              f"byte-identical file {result['byte_identical_file']}")
        for key in ("groups_added", "groups_removed", "representative_changed"):
            for line in result[key]:
                print(f"  {key}: {line}")


if __name__ == "__main__":
    main()
