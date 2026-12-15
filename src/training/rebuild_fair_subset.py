#!/usr/bin/env python3
"""Rebuild the fair subset of the ablation by rule from the W/O/S factor split.

An outfit belongs to the fair subset when the factor split of its context-aware description found all three factors:
the weather, occasion and style fragment lists are all non-empty. The four ablation conditions then differ on every
outfit of the subset.

Reads the factor split and the ablation descriptions of the data folder (TORS_DATA_DIR: wos/wos_split_results.jsonl,
wos/new_polyvore_outfit_titles_with_ablation.json) and the Polyvore split files. Checks that the factor split covers
exactly the 35,140 outfits of the three splits, that every record is valid and well formed, and that its ablation
sentences equal the ablation file. Writes to --out-dir (which must not exist): fair_subset_reconstruction_manifest.json
(counts, checks and the SHA-256 of every input), and, when every check passes, fair_subset_ids.txt (in the order of
the factor split), train_ids.txt, valid_ids.txt, test_ids.txt and SHA256SUMS.txt. src/training/ablation.sh runs it
before the CIR scope report (src/training/fair_subset_cir_scope.py) and the 25 units.

Usage:
    TORS_DATA_DIR=DATA python src/training/rebuild_fair_subset.py --polyvore-root PATH --out-dir DIR

Exit 0 when every check passes; 3 when a count or identity check fails (no ID file is written); 2 when an input is
missing or malformed or the output folder exists (nothing is written).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

FACTORS = ("weather", "occasion", "style")
ABLATION_KEYS = ("no_weather", "no_occasion", "no_style")
EXPECTED_SPLITS = {"train": 16995, "valid": 3000, "test": 15145}
EXPECTED_WOS = 35140


@dataclass
class FactorScan:
    """What the factor split holds: its outfit IDs, the fair-subset candidates in its order and the counts of rows that
    are invalid, of malformed fragment lists, of factor-presence patterns and of differences from the ablation file."""
    seen: set[str] = field(default_factory=set)
    candidates: list[str] = field(default_factory=list)
    patterns: Counter[str] = field(default_factory=Counter)
    invalid: int = 0
    malformed_fragments: int = 0
    ablation_mismatch: Counter[str] = field(default_factory=Counter)


def split_outfit_ids(polyvore: Path) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    """The outfit IDs of each Polyvore split, as a set and in file order; stops unless every split has its expected
    size and the three together hold 35,140 distinct outfits."""
    split_ids: dict[str, set[str]] = {}
    split_in_order: dict[str, list[str]] = {}
    for name, expected in EXPECTED_SPLITS.items():
        p = polyvore / paths.DISJOINT / f"{name}.json"
        items = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            stop(STEP, f"unexpected split file layout: {p}")
        ids = [str(item["set_id"]) for item in items]
        if len(ids) != expected or len(set(ids)) != expected:
            stop(STEP,
                 f"unexpected size of the {name} split: n={len(ids)}, unique={len(set(ids))}, expected={expected}")
        split_ids[name] = set(ids)
        split_in_order[name] = ids

    all_split_ids = set().union(*split_ids.values())
    if len(all_split_ids) != EXPECTED_WOS or sum(map(len, split_ids.values())) != EXPECTED_WOS:
        stop(STEP, "the Polyvore splits overlap or do not cover 35,140 distinct outfits")
    return split_ids, split_in_order


def factor_presence(sid: str, row: dict, scan: FactorScan) -> list[bool]:
    """For each factor of one factor-split row, whether its fragment list is non-empty; a list that is not a list of
    strings counts as absent and as malformed."""
    fragments = row.get("fragments")
    if not isinstance(fragments, dict):
        stop(STEP, f"no fragments for outfit {sid}")
    present = []
    for factor in FACTORS:
        values = fragments.get(factor)
        if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
            scan.malformed_fragments += 1
            present.append(False)
        else:
            present.append(len(values) > 0)
    return present


def check_ablation_row(sid: str, row: dict, ablation: dict, scan: FactorScan) -> None:
    """Counts the fields in which one factor-split row's title and ablation sentences differ from the ablation file;
    stops when either lacks the descriptions or one is empty."""
    a = ablation.get(sid)
    if not isinstance(a, dict):
        stop(STEP, f"no ablation descriptions for outfit {sid}")
    if row.get("title") != a.get("title"):
        scan.ablation_mismatch["title"] += 1
    a_from_wos = row.get("title_ablation")
    if not isinstance(a_from_wos, dict):
        stop(STEP, f"no title_ablation for outfit {sid} in the factor split")
    for label in ABLATION_KEYS:
        if a_from_wos.get(label) != a.get(label):
            scan.ablation_mismatch[label] += 1
        if not isinstance(a.get(label), str) or not a[label].strip():
            stop(STEP, f"empty or non-string ablation description: {sid}/{label}")


def scan_factor_split(wos: Path, ablation: dict) -> FactorScan:
    """Reads the factor split line by line; stops at an empty line or an outfit that appears twice."""
    scan = FactorScan()
    with wos.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                stop(STEP, f"empty line {line_number} in the factor split")
            row = json.loads(line)
            sid = str(row["id"])
            if sid in scan.seen:
                stop(STEP, f"outfit {sid} appears twice in the factor split (line {line_number})")
            scan.seen.add(sid)
            if row.get("valid") is not True:
                scan.invalid += 1

            present = factor_presence(sid, row, scan)
            scan.patterns["".join("1" if p else "0" for p in present)] += 1
            check_ablation_row(sid, row, ablation, scan)

            if all(present):
                scan.candidates.append(sid)
    return scan


def reconstruction_report(scan: FactorScan, split_ids: dict[str, set[str]], ablation: dict, inputs: list[Path],
                          ids_text: str) -> dict:
    """The reconstruction manifest: the counts, the checks and the SHA-256 of every input."""
    candidate_ids = set(scan.candidates)
    coverage = {name: len(candidate_ids & ids) for name, ids in split_ids.items()}
    matches_split = scan.seen == set().union(*split_ids.values())
    matches_ablation = set(ablation) == scan.seen
    gates_passed = (len(scan.seen) == EXPECTED_WOS and len(candidate_ids) > 0
                    and matches_split and matches_ablation and not scan.invalid
                    and not scan.malformed_fragments and not scan.ablation_mismatch)
    return {
        "classification": "fair-subset membership rebuilt by rule from the W/O/S factor split",
        "candidate_rule": "Select the factor-split rows whose weather, occasion and style fragment lists are all "
                          "non-empty.",
        "ids_sha256": hashlib.sha256(ids_text.encode("utf-8")).hexdigest(),
        "wos_records_unique": len(scan.seen),
        "wos_all_rows_valid": scan.invalid == 0,
        "wos_invalid_rows": scan.invalid,
        "wos_malformed_fragment_rows": scan.malformed_fragments,
        "wos_factor_presence_patterns": dict(sorted(scan.patterns.items())),
        "ablation_description_count": len(ablation),
        "ablation_mismatch_by_field": dict(scan.ablation_mismatch),
        "wos_id_membership_equals_split_union": matches_split,
        "ablation_id_membership_equals_wos": matches_ablation,
        "candidate_unique_ids": len(candidate_ids),
        "candidate_overlap_by_split": coverage,
        "cir_evaluable_pairs": "not measured here; fair_subset_cir_scope.py counts them "
                               "(fair_subset_cir_scope_audit.json)",
        "gates_passed": gates_passed,
        "source_files": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in inputs],
        "id_file_order": "WOS JSONL source order",
        "training_warning": (
            "The ID file fixes the membership only; the CIR evaluation scope is checked by "
            "fair_subset_cir_scope.py before the ablation units are trained."
        ),
        "data_dir": str(paths.data_dir()),
    }


def store_id_files(out: Path, ids_text: str, split_ids: dict[str, set[str]], split_in_order: dict[str, list[str]],
                   candidate_ids: set[str]) -> Path:
    """Writes the fair subset, its part of each split (in the split file's order) and SHA256SUMS.txt; returns the path
    of the fair subset."""
    ids_path = out / run_layout.FAIR_SUBSET_IDS
    ids_path.write_text(ids_text, encoding="utf-8")
    id_files = [ids_path]
    for split_name in split_ids:
        p = out / f"{split_name}_ids.txt"
        p.write_text("".join(sid + "\n" for sid in split_in_order[split_name] if sid in candidate_ids),
                     encoding="utf-8")
        id_files.append(p)
    sums = [f"{sha256(p)}  {p.name}" for p in sorted(id_files)]
    (out / run_layout.SHA256SUMS).write_text("\n".join(sums) + "\n", encoding="utf-8")
    return ids_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--polyvore-root", required=True, help="folder with disjoint/{train,valid,test}.json")
    ap.add_argument("--out-dir", default=paths.RUNS / "fair_subset_wos_reconstruction", help="new output folder")
    ap.add_argument("--run-root", help="the run folder: write to its ablation/fair_subset_reconstruction/, "
                    "or keep a reconstruction that is there already")
    args = ap.parse_args()
    if args.run_root:
        args.out_dir = run_layout.fair_subset_dir(args.run_root)
        if (args.out_dir / run_layout.FAIR_SUBSET_RECONSTRUCTION_MANIFEST).is_file():
            print(f"[SKIP] the fair subset is already rebuilt: {args.out_dir}")
            return

    paths.require_data_dir("the fair-subset reconstruction")
    wos, ablation_path = paths.wos_split_results(), paths.ablation_titles()
    polyvore = Path(args.polyvore_root).expanduser().resolve()
    out = Path(args.out_dir).expanduser()
    out = (out if out.is_absolute() else paths.REPO_ROOT / out).resolve()
    if out.exists():
        stop(STEP, f"the output folder exists already: {out}; choose a new --out-dir")

    inputs = [wos, ablation_path] + [polyvore / paths.DISJOINT / f"{split}.json" for split in EXPECTED_SPLITS]
    for source in inputs:
        if not source.is_file():
            stop(STEP, f"missing input: {source}")

    ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
    if not isinstance(ablation, dict):
        stop(STEP, "the ablation file must map outfit IDs to descriptions")

    split_ids, split_in_order = split_outfit_ids(polyvore)
    scan = scan_factor_split(wos, ablation)
    ids_text = "".join(sid + "\n" for sid in scan.candidates)
    report = reconstruction_report(scan, split_ids, ablation, inputs, ids_text)
    coverage = report["candidate_overlap_by_split"]
    print(json.dumps({
        "classification": report["classification"],
        "candidate_rule": report["candidate_rule"],
        "patterns": report["wos_factor_presence_patterns"],
        "candidate_total": report["candidate_unique_ids"],
        "train_valid_test": coverage,
        "wos_equals_split_union": report["wos_id_membership_equals_split_union"],
        "ablation_matches_wos": report["ablation_id_membership_equals_wos"] and not scan.ablation_mismatch,
        "gates_passed": report["gates_passed"],
        "output_dir": str(out),
    }, ensure_ascii=False, indent=2), flush=True)

    out.mkdir(parents=True)
    write_json(out / run_layout.FAIR_SUBSET_RECONSTRUCTION_MANIFEST, report, indent=2)
    if not report["gates_passed"]:
        stop(STEP, "a count, coverage or description check failed; no ID file was written", code=3)

    ids_path = store_id_files(out, ids_text, split_ids, split_in_order, set(scan.candidates))
    print(f"[PASSED] fair subset: {report['candidate_unique_ids']} outfits ({coverage}); {ids_path}")


if __name__ == "__main__":
    main()
