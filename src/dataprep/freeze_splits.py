#!/usr/bin/env python3
"""The fixed split and task IDs (train, valid, test, CP, FITB, OR) from the Polyvore annotations.

Reads the Polyvore Outfits disjoint split files, compatibility_test.txt, fill_in_blank_test.json and the item metadata.
The OR (CIR) queries are the test FITB questions whose answer belongs to a fine-grained category with 3,000
distractors, built as evaluate_cir.py builds them (the first 3,000 distinct items of the test split, then of the
training split, with the evaluator's early break). Checks the counts against EXPECTED and writes to --out-dir:
train_ids.csv, validation_ids.csv, test_ids.csv, cp_ids.csv, fitb_ids.csv, or_ids.csv (in source order),
SHA256SUMS.txt and source_dataset_manifest.json (the SHA-256 of every source file). src/training/checks.sh runs it
with --run-root at the start of every run, which also stops when a regenerated file differs from data/splits/.

Usage:
    python src/dataprep/freeze_splits.py --polyvore-root PATH --out-dir DIR
    python src/dataprep/freeze_splits.py --polyvore-root PATH --run-root RUN

Exit 0 when every count is as expected, 3 otherwise, 2 when a source file is missing; with --run-root also 4 when
the regenerated ID lists differ from data/splits/.
"""
from __future__ import annotations

from pathlib import Path
from collections import OrderedDict
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.cli import stop  # noqa: E402
from common.io import read_json, sha256, write_csv, write_json  # noqa: E402
from common import run_layout  # noqa: E402
from common import paths  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

EXPECTED = {
    "train": 16995,
    "valid": 3000,
    "test": 15145,
    "compatibility_test": 30290,
    "fitb_test": 15145,
    "or_test": 9311,
}

def split_rows(records):
    return [{"source_index": i, "set_id": str(rec["set_id"])} for i, rec in enumerate(records)]

def build_id2im(outfits):
    out = {}
    for outfit in outfits:
        sid = str(outfit["set_id"])
        for item in outfit["items"]:
            out[f"{sid}_{item['index']}"] = str(item["item_id"])
    return out

def split_fg2ims(outfits, metadata):
    fg2ims = OrderedDict()
    im2fg = {}
    for outfit in outfits:
        sid = str(outfit["set_id"])
        for item in outfit["items"]:
            iid = str(item["item_id"])
            fg = str(metadata[iid]["category_id"])
            im2fg[iid] = fg
            fg2ims.setdefault(fg, OrderedDict()).setdefault(sid, []).append(iid)
    return fg2ims, im2fg

def build_candidate_pools(test_fg2ims, train_fg2ims):
    """The candidate pool of every fine-grained category with 3,000 items, with the insertion order and the loop of
    evaluate_cir.py."""
    pools = OrderedDict()
    pool_sets = {}

    def add_items(fg, sid2items):
        """Add the category's items, outfit by outfit, until the pool holds 3,000; the count is checked after each
        item, as in the evaluator, so a pool that is full already still takes the first item when it is new."""
        for items in sid2items.values():
            for iid in items:
                if iid not in pool_sets[fg]:
                    pool_sets[fg].add(iid)
                    pools[fg].append(iid)
                if len(pools[fg]) >= 3000:
                    return

    for fg, sid2items in test_fg2ims.items():
        pools[fg] = []
        pool_sets[fg] = set()
        add_items(fg, sid2items)
    for fg, sid2items in train_fg2ims.items():
        if fg not in pools:  # the evaluator stops at the first category the test split lacks
            break
        add_items(fg, sid2items)
    return OrderedDict((fg, ids) for fg, ids in pools.items() if len(ids) >= 3000)

def parse_compatibility(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            parts = line.strip().split()
            if not parts:
                continue
            label = int(parts[0])
            refs = parts[1:]
            gt = refs[0].split("_")[0] if refs else ""
            rows.append({"source_index": i, "label": label, "set_id": gt, "item_refs": " ".join(refs)})
    return rows

def parse_fitb(path: Path, id2im):
    data = read_json(path)
    rows = []
    for i, item in enumerate(data):
        q = [str(x) for x in item["question"]]
        a = [str(x) for x in item["answers"]]
        gt = q[0].split("_")[0] if q else ""
        correct_positions = [j for j, ref in enumerate(a) if ref.split("_")[0] == gt]
        correct_pos = correct_positions[0] if len(correct_positions) == 1 else ""
        target_ref = a[correct_pos] if correct_pos != "" else ""
        target_item_id = id2im.get(target_ref, "") if target_ref else ""
        rows.append({
            "source_index": i, "set_id": gt, "question_refs": " ".join(q),
            "answer_refs": " ".join(a), "correct_answer_position_zero_based": correct_pos,
            "target_ref": target_ref, "target_item_id": target_item_id,
        })
    return rows

ID_FILES = ["train_ids.csv", "validation_ids.csv", "test_ids.csv", "cp_ids.csv", "fitb_ids.csv", run_layout.OR_IDS]


def require_published_ids(out_dir: Path) -> None:
    """Equal counts do not make equal data: the regenerated, ordered ID lists must be byte-identical to
    data/splits/; stops with exit 4 otherwise."""
    for name in ID_FILES:
        expected, actual = paths.SPLIT_IDS / name, out_dir / name
        if not expected.is_file() or expected.read_bytes() != actual.read_bytes():
            print(f"[ERROR] the regenerated {name} differs from data/splits/{name}\n  expected={expected}\n"
                  f"  regenerated={actual}\nStop: the training and evaluation IDs would differ from the "
                  "published ones.", file=sys.stderr)
            sys.exit(4)
        print(f"[SPLIT MATCH] {name}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--polyvore-root", required=True,
                    help="the Polyvore Outfits folder (with disjoint/ and the metadata)")
    ap.add_argument("--out-dir", default="splits", help="default: splits/ in the repository; a relative folder is "
                    "taken from the repository root")
    ap.add_argument("--run-root", type=Path, help="the run folder: write to its frozen_splits/, then require "
                    "the ID lists to be byte-identical to data/splits/ (exit 4 otherwise)")
    args = ap.parse_args()

    root = Path(args.polyvore_root).expanduser().resolve()
    disjoint = root / paths.DISJOINT
    out_dir = (args.run_root / run_layout.FROZEN_SPLITS).expanduser().resolve() if args.run_root \
        else paths.resolve(args.out_dir)
    metadata_path = root / paths.ITEM_METADATA
    required = [
        disjoint / paths.TRAIN_SPLIT, disjoint / paths.VALID_SPLIT, disjoint / paths.TEST_SPLIT,
        disjoint / paths.COMPATIBILITY_TEST, disjoint / paths.FITB_TEST, metadata_path,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        stop(STEP, "missing input file(s): " + ", ".join(missing))

    train = read_json(disjoint / paths.TRAIN_SPLIT)
    valid = read_json(disjoint / paths.VALID_SPLIT)
    test = read_json(disjoint / paths.TEST_SPLIT)
    metadata = read_json(metadata_path)

    write_csv(out_dir / "train_ids.csv", ["source_index", "set_id"], split_rows(train))
    write_csv(out_dir / "validation_ids.csv", ["source_index", "set_id"], split_rows(valid))
    write_csv(out_dir / "test_ids.csv", ["source_index", "set_id"], split_rows(test))

    compat = parse_compatibility(disjoint / paths.COMPATIBILITY_TEST)
    write_csv(out_dir / "cp_ids.csv", ["source_index", "label", "set_id", "item_refs"], compat)

    test_id2im = build_id2im(test)
    fitb = parse_fitb(disjoint / paths.FITB_TEST, test_id2im)
    write_csv(out_dir / "fitb_ids.csv",
              ["source_index", "set_id", "question_refs", "answer_refs", "correct_answer_position_zero_based",
               "target_ref", "target_item_id"], fitb)

    train_fg2ims, _ = split_fg2ims(train, metadata)
    test_fg2ims, test_im2fg = split_fg2ims(test, metadata)
    pools = build_candidate_pools(test_fg2ims, train_fg2ims)
    or_rows = []
    for row in fitb:
        iid = row["target_item_id"]
        fg = test_im2fg.get(iid, "")
        if fg not in pools:
            continue
        or_rows.append({"source_index": row["source_index"], "set_id": row["set_id"], "target_item_id": iid,
                        "target_item_fg": fg, "candidate_pool_size": len(pools[fg])})
    write_csv(out_dir / run_layout.OR_IDS,
              ["source_index", "set_id", "target_item_id", "target_item_fg", "candidate_pool_size"], or_rows)

    counts = {"train": len(train), "valid": len(valid), "test": len(test), "compatibility_test": len(compat),
              "fitb_test": len(fitb), "or_test": len(or_rows)}
    ok = True
    for key, expected in EXPECTED.items():
        got = counts[key]
        status = "OK" if got == expected else "MISMATCH"
        print(f"[{status}] {key}: got={got} expected={expected}")
        if got != expected:
            ok = False

    sums = [f"{sha256(out_dir / name)}  {name}" for name in ID_FILES]
    (out_dir / run_layout.SHA256SUMS).write_text("\n".join(sums) + "\n", encoding="utf-8")

    source_hashes = []
    for p in required:
        source_hashes.append({
            "path": str(p.relative_to(root)),
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
        })
    write_json(out_dir / "source_dataset_manifest.json", {
        "polyvore_root": root.name,
        "polyvore_root_note": "Runtime absolute path intentionally omitted; source identity is established by relative "
                              "paths, byte sizes, SHA-256 digests, and counts.",
        "counts": counts,
        "source_files": source_hashes,
        "notes": [
            "Manifest order preserves source file order.",
            "OR eligibility follows the candidate pools of evaluate_cir.py, including its early break.",
            "The fair subset of the ablation is built separately (src/training/rebuild_fair_subset.py).",
        ],
    }, indent=2, end="")
    print("[OK] wrote manifests to", out_dir)
    if not ok:
        sys.exit(3)
    if args.run_root:
        require_published_ids(out_dir)
    sys.exit(0)

if __name__ == "__main__":
    main()
