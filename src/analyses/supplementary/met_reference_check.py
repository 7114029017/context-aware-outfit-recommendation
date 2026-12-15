#!/usr/bin/env python3
"""The MET candidate lists rebuilt from the official 2024 Adult Compendium (thesis Section 3.3.2, Tables 3-1, 3-2).

The thesis's rule: sort the activities by MET value, and among activities with the same MET value keep one
representative per Major Heading. This script applies the rule to the Compendium file and compares the result, entry
by entry, with two lists: the thesis's list (data/references/met/adult_activity_compendium_sorted_2024.json, 457
entries) and the list of the data folder (met_list/met_candidates_full.json, 459 entries, made by
src/dataprep/met_list.py). The thesis's list is not distributed (its descriptions are the Compendium's text); without
it, the rebuilt list is compared with THESIS_LIST_RECORD, the SHA-256 of the list's activity codes and of its codes
with their Major Heading and MET value, and the descriptions are not compared. The published data folder has no MET
list either; without it the comparison with the data folder's list is left out.

Input: the Compendium PDF published at pacompendium.com (downloaded by `bash scripts/download.sh --with-compendium`;
its SHA-256 is pinned), read with poppler's `pdftotext -bbox` (word positions). The table rows are rebuilt from the
positions of the activity codes, with the layout rules of src/dataprep/met_list.py (compendium_rows), and the thesis
rule is met_list's thesis_rule. A row whose long description wraps above and below its code has no description text
on the code's own line; such rows are flagged, because a line-by-line text extraction drops them. The rule applied
to the rows a line-by-line extraction keeps is compared with the thesis's list, the rule applied to all rows with the
data folder's list. Without the PDF or `pdftotext` the script reports SKIPPED and writes nothing.

Writes under --out-dir: met_reference_by_heading.csv (Table 3-1 counts against the Compendium and the lists),
met_reference_differences.csv (the rows that explain every difference) and summary.md. The Compendium itself is not
copied; only activity codes, headings, MET values and counts are written.

Usage:
    python src/analyses/supplementary/met_reference_check.py --run-root RUN [--analyses-dir DIR | --out-dir DIR]
        [--pdf PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_json, write_csv, write_lines  # noqa: E402
from dataprep.met_list import PDF_SHA256, PDF_URL, compendium_rows, thesis_rule  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

THESIS_LIST = paths.THESIS_MET_LIST
# fingerprint() of the thesis's list, for a machine without the file
THESIS_LIST_RECORD = {"entries": 457,
                      "codes_sha256": "12eaf692061079f5c0336e806321eb729c714dfe5e765b6362b91f0d9d6151b9",
                      "values_sha256": "9fde89594ef3767d964d0b316831c8bbebc490654d889c6c8a8a228cf4ef63df"}

TABLE_3_1 = {  # thesis Table 3-1: Major Heading -> (activities, after processing)
    "Bicycling": (42, 25), "Conditioning Exercise": (89, 38), "Dancing": (35, 18), "Fishing & Hunting": (38, 18),
    "Home Activities": (71, 21), "Home Repair": (37, 10), "Inactivity": (14, 4), "Lawn & Garden": (53, 24),
    "Miscellaneous": (41, 9), "Music Playing": (27, 10), "Occupation": (143, 34), "Running": (82, 41),
    "Self Care": (11, 6), "Sexual Activity": (3, 3), "Sports": (157, 44), "Transportation": (14, 10),
    "Walking": (77, 34), "Water Activities": (102, 41), "Winter Activities": (78, 34),
    "Religious Activities": (20, 12), "Volunteer Activities": (22, 13), "Video Games": (8, 8),
}
TEXT_ORIGINAL_COUNT = 1114  # the thesis: the original table holds 1,114 activity types
PAGE_TITLE = "2024 Adult Compendium of Physical Activities"  # a text extraction joins it at a page break


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).replace("\xa0", " ")).strip()


@dataclass
class MetLists:
    """The Compendium rows, the thesis rule applied to them and the two lists they are compared with."""
    rows: list[dict]  # every activity row of the Compendium table
    line_rows: list[dict]  # the rows a line-by-line text extraction keeps (description on the code's own line)
    from_lines: list[dict]  # the thesis rule applied to line_rows
    from_all: list[dict]  # the thesis rule applied to all rows
    by_code: dict  # activity code -> row
    thesis_list: list[dict] | None  # the thesis's list (THESIS_LIST); None without the file
    data_list: list[dict] | None  # the list of the data folder (met_list/met_candidates_full.json); None without it


def compendium_pdf(args: argparse.Namespace) -> Path | None:
    """The pinned Compendium PDF; None, with the reason printed, if it or pdftotext is missing."""
    recorded = paths.local_record(paths.COMPENDIUM_RECORD)
    pdf = Path(args.pdf).expanduser().resolve() if args.pdf else (Path(recorded) if recorded else None)
    if pdf is None or not pdf.is_file():
        print("[SUPPLEMENTARY] MET reference check SKIPPED: the Compendium PDF is not downloaded "
              "(bash scripts/download.sh --with-compendium)")
        return None
    if shutil.which("pdftotext") is None:
        print("[SUPPLEMENTARY] MET reference check SKIPPED: pdftotext (poppler-utils) is not installed")
        return None
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        stop(STEP, f"{pdf} is not the pinned Compendium file ({PDF_URL})")
    return pdf


def rebuild_met_lists(pdf: Path) -> MetLists:
    """The Compendium rows read from the PDF, the thesis rule applied to them, and the two lists."""
    rows = compendium_rows(pdf)
    line_rows = [r for r in rows if r["desc_on_code_line"]]
    return MetLists(rows, line_rows, thesis_rule(line_rows), thesis_rule(rows), {r["code"]: r for r in rows},
                    read_json(THESIS_LIST) if THESIS_LIST.is_file() else None,
                    read_json(paths.met_candidates()) if paths.met_candidates().is_file() else None)


def fingerprint(entries: list[tuple[str, str, float]]) -> dict:
    """A list of (activity code, Major Heading, MET value): its size, the SHA-256 of its codes and the SHA-256 of its
    codes with heading and value, one entry per line."""
    def digest(lines) -> str:
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return {"entries": len(entries), "codes_sha256": digest(c for c, _, _ in entries),
            "values_sha256": digest(f"{c}\t{h}\t{m!r}" for c, h, m in entries)}


def thesis_list_comparison(lists: MetLists) -> dict:
    """The rule applied to the line rows against the thesis's list: the file, or without it THESIS_LIST_RECORD."""
    if lists.thesis_list is not None:
        return compare_with_met_list(lists.from_lines, lists.thesis_list, lists.by_code)
    mine, record = fingerprint([(r["code"], r["head"], r["met"]) for r in lists.from_lines]), THESIS_LIST_RECORD
    return {"entries": record["entries"], "record_only": True,
            "same_codes": (mine["entries"], mine["codes_sha256"]) == (record["entries"], record["codes_sha256"]),
            "same_values": (mine["entries"], mine["values_sha256"]) == (record["entries"], record["values_sha256"])}


def compare_with_met_list(rebuilt: list[dict], listed: list[dict], by_code: dict) -> dict:
    """The rebuilt entries against a list: codes and order, headings and MET values, descriptions."""
    pairs = [(e["ActivityDescription"], by_code[str(e["ActivityCode"])]["desc"]) for e in listed]
    return {"entries": len(listed),
            "same_codes": [r["code"] for r in rebuilt] == [str(e["ActivityCode"]) for e in listed],
            "same_values": len(rebuilt) == len(listed) and all(
                r["head"] == e["MajorHeading"] and r["met"] == float(e["METValue"]) for r, e in zip(rebuilt, listed)),
            "desc_exact": sum(1 for a, b in pairs if a == b),
            "desc_spacing": sum(1 for a, b in pairs if a != b and norm(a) == norm(b)),
            "desc_title": sum(1 for a, b in pairs
                              if norm(a) != norm(b) and norm(a.replace(PAGE_TITLE, "")) == norm(b))}


def against(name: str, c: dict | None) -> str:
    """The sentence of the summary on one list (c from thesis_list_comparison or compare_with_met_list; None for a
    data folder without its list)."""
    if c is None:
        return (f"The {name} is not here (the published data leaves out {paths.MET_LIST_FOLDER}/; "
                "`python src/dataprep/met_list.py --out-dir DATA/met_list` rebuilds it), so it is not compared.")
    return (f"Against the {name} ({c['entries']} entries): same activity codes in the same order: "
            f"{'yes' if c['same_codes'] else 'NO'}; same Major Heading and MET value: "
            f"{'yes' if c['same_values'] else 'NO'}; {description_note(c)}.")


def description_note(c: dict) -> str:
    """How the descriptions of a list compare with the Compendium's (c from compare_with_met_list)."""
    if c.get("record_only"):
        return ("descriptions not compared: the list is not distributed, so it is compared through the SHA-256 of its "
                "codes, headings and MET values")
    return (f"descriptions: {c['desc_exact']} identical, {c['desc_spacing']} differ only in spacing (double or "
            "non-breaking spaces of a text extraction)"
            + (f", and in {c['desc_title']} the listed description ends with the page title, which a text "
               "extraction joins at a page break" if c["desc_title"] else ""))


def per_heading(listed: list[dict] | None):
    """The entries of a list under a Major Heading (None: all of them); empty cells for a list that is not here."""
    counts = Counter(e["MajorHeading"] for e in listed or [])
    return lambda h: "" if listed is None else len(listed) if h is None else counts[h]


def write_heading_counts(lists: MetLists, out: Path) -> list[list]:
    """met_reference_by_heading.csv: the Table 3-1 counts per Major Heading against the Compendium and the lists;
    the last row holds the totals."""
    rows, line_rows, from_lines, from_all = lists.rows, lists.line_rows, lists.from_lines, lists.from_all
    thesis_list, data_list = lists.thesis_list, lists.data_list
    count_all, count_lines = Counter(r["head"] for r in rows), Counter(r["head"] for r in line_rows)
    kept_lines, kept_all = Counter(r["head"] for r in from_lines), Counter(r["head"] for r in from_all)
    in_thesis, in_data = per_heading(thesis_list), per_heading(data_list)
    heading_rows = [[h, t[0], count_all[h], count_lines[h], t[1], kept_lines[h], in_thesis(h), kept_all[h],
                     in_data(h)]
                    for h, t in TABLE_3_1.items()]
    heading_rows.append(["Total", sum(t[0] for t in TABLE_3_1.values()), len(rows), len(line_rows),
                         sum(t[1] for t in TABLE_3_1.values()), len(from_lines), in_thesis(None), len(from_all),
                         in_data(None)])
    write_csv(out / "met_reference_by_heading.csv",
              ["major_heading", "table_3_1_activities", "compendium_activities", "with_description_on_code_line",
               "table_3_1_after_processing", "rebuilt_from_line_rows", "thesis_list", "rebuilt_from_all_rows",
               "data_list"], heading_rows)
    return heading_rows


def write_differences(lists: MetLists, out: Path) -> tuple[list[dict], set, set]:
    """met_reference_differences.csv: the rows that explain every difference between the two rebuilt lists; the rows
    a line-by-line extraction drops, and the codes kept from the line rows and from all rows."""
    rows, by_code = lists.rows, lists.by_code
    lost = [r for r in rows if not r["desc_on_code_line"]]
    lines_codes, all_codes = {r["code"] for r in lists.from_lines}, {r["code"] for r in lists.from_all}
    diff_rows = [["description wraps around the code (dropped by a line-based extraction)", r["code"], r["head"],
                  r["met"], "yes" if r["code"] in all_codes else ""] for r in lost]
    diff_rows += [["kept from all rows, not from line rows", c, by_code[c]["head"], by_code[c]["met"], ""]
                  for c in sorted(all_codes - lines_codes)]
    diff_rows += [["kept from line rows, not from all rows", c, by_code[c]["head"], by_code[c]["met"], ""]
                  for c in sorted(lines_codes - all_codes)]
    write_csv(out / "met_reference_differences.csv",
              ["row_type", "activity_code", "major_heading", "met_value", "kept_when_all_rows_are_used"], diff_rows)
    return lost, lines_codes, all_codes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run_layout.add_analysis_options(parser)
    parser.add_argument("--pdf", default=None,
                        help="default: the path recorded by scripts/download.sh --with-compendium")
    args = parser.parse_args()
    paths.require_data_dir("the MET reference check")
    pdf = compendium_pdf(args)
    if pdf is None:
        return
    out = run_layout.analysis_out_dir(args, run_layout.SUPPLEMENTARY, Path(__file__).stem)

    lists = rebuild_met_lists(pdf)
    rows, line_rows, from_lines, from_all = lists.rows, lists.line_rows, lists.from_lines, lists.from_all
    vs_thesis = thesis_list_comparison(lists)
    vs_data = compare_with_met_list(from_all, lists.data_list, lists.by_code) if lists.data_list is not None else None
    heading_rows = write_heading_counts(lists, out)
    lost, lines_codes, all_codes = write_differences(lists, out)
    table_mismatch = [r[0] for r in heading_rows[:-1] if r[1] != r[2]]
    headings = {r["head"] for r in rows}

    lines = [
        "# MET reference lists (thesis Section 3.3.2, Tables 3-1 and 3-2)",
        "",
        "Computed by `src/analyses/supplementary/met_reference_check.py` from the official 2024 Adult Compendium PDF",
        f"({PDF_URL}; SHA-256 {PDF_SHA256[:16]}...).",
        "",
        f"- The Compendium table has {len(rows):,} activities in {len(headings)} Major Headings (the thesis text gives "
        f"{TEXT_ORIGINAL_COUNT:,}, the figure of the Compendium's publication; Table 3-1 sums to "
        f"{sum(t[0] for t in TABLE_3_1.values()):,}).",
        f"- {len(lost)} rows have a description long enough to wrap above and below the activity code; a line-by-line",
        f"  text extraction of the PDF drops them and keeps {len(line_rows):,} rows.",
        f"- The thesis rule (sort by MET value; keep the first activity per MET value and Major Heading) applied to "
        f"those {len(line_rows):,} rows gives {len(from_lines)} entries. " + against("thesis's list", vs_thesis),
        f"- Applied to all {len(rows):,} rows, the rule gives {len(from_all)} entries: "
        f"{len(from_all) - len(from_lines)} more (MET value, Major Heading) groups, and {len(lines_codes - all_codes)} "
        "groups represented by another activity (`met_reference_differences.csv`). "
        + against("data folder's list", vs_data),
        f"- After processing, the per-heading counts of Table 3-1 equal the list rebuilt from the line rows: "
        f"{'yes' if all(r[4] == r[5] for r in heading_rows) else 'NO'}. The 'activities' column of Table 3-1 does "
        f"not match the Compendium in {len(table_mismatch)} of {len(TABLE_3_1)} headings "
        f"(`met_reference_by_heading.csv`).",
    ]
    write_lines(out / "summary.md", lines)
    print(f"[SUPPLEMENTARY] MET reference check written to {out}")


if __name__ == "__main__":
    main()
