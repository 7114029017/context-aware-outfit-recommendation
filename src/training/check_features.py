#!/usr/bin/env python3
"""Check the eight feature files the training reads, before any unit is trained.

- The four upstream feature files (item images, item text, item categories, original outfit titles) must have their
  published size and SHA-256.
- The four context feature files of the data folder (TORS_DATA_DIR/features/) must match the SHA256SUMS that
  src/dataprep/encode_context.py wrote next to them, and each must hold a vector for every one of the 35,140 outfits
  of the frozen splits (data/splits/). An incomplete factor split or a partial encoding would otherwise stop the
  training with a KeyError hours into the first context unit.

src/training/checks.sh runs it with --run-root at the start of every run; the report and a copy of the printed
lines go to <run>/environment/.

Usage:
    TORS_DATA_DIR=DATA python src/training/check_features.py [--out-dir DIR]   (writes DIR/feature_verification.json)
    TORS_DATA_DIR=DATA python src/training/check_features.py --run-root RUN    (writes RUN/environment/)

Exit 0 when every file is present and correct, 1 otherwise; 2 when the SHA256SUMS of the feature folder is missing or
does not list a feature file.
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

UPSTREAM = {  # name: (bytes, SHA-256)
    paths.CATEGORY_FEATURES: (525651371, "03cb9b3d81c09f54867b00ea7c4c7bd1ccbc842555e19f757288a29f9f0537b8"),
    "encoded_outfitUrlTitle_en_fashionClip.pkl": (143049389,
                                                  "fb74f2c5638c175f897d07dcde5e825359127b42b330fe28783b8f50b21494a6"),
    paths.TEXT_FEATURES: (525651371, "9e425f7e62aed5828d39cf64d4647b973d278f4579c39fccc8011c8660b201c4"),
    paths.IMAGE_FEATURES: (525651371, "aa4859f4440e6c96b11314da30435907cf029460352318ba639a8ab41699efce"),
}


def expected_files(data_dir: Path) -> dict[str, tuple[int | None, str]]:
    """Every feature file with its expected size (None: not fixed) and SHA-256, in name order."""
    sums = data_dir / paths.CONTEXT_FEATURES_FOLDER / "SHA256SUMS"
    if not sums.is_file():
        stop(STEP, f"missing {sums}")
    recorded = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            recorded[name.strip().lstrip("*")] = digest
    expected = dict(UPSTREAM)
    for name in paths.CONTEXT_FEATURE_FILES:
        if name not in recorded:
            stop(STEP, f"missing {name} in {sums}")
        expected[name] = (None, recorded[name])
    return dict(sorted(expected.items()))


def coverage_problems(feature_dir: Path) -> list[str]:
    """The context feature files that lack a vector for an outfit of the frozen splits, or hold extra ones."""
    ids = set()
    for name in ("train_ids.csv", "validation_ids.csv", "test_ids.csv"):
        with (paths.SPLIT_IDS / name).open(encoding="utf-8", newline="") as f:
            ids |= {row["set_id"] for row in csv.DictReader(f)}
    problems = []
    for name in paths.CONTEXT_FEATURE_FILES:
        with (feature_dir / name).open("rb") as f:
            keys = {str(k) for k in pickle.load(f)}
        missing, extra = sorted(ids - keys), sorted(keys - ids)
        if missing or extra:
            problems.append(f"{name}: {len(missing)} of {len(ids)} outfits without a vector (first {missing[:3]}), "
                            f"{len(extra)} not in the splits")
    return problems


def check_file(path: Path, expected_size: int | None, expected_hash: str) -> tuple[str, dict]:
    rec = {}
    if not path.exists():
        return "missing", rec
    rec["observed_bytes"] = size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(128)
    if b"git-lfs.github.com/spec/v1" in head:
        return "lfs_pointer", rec
    if expected_size is not None and size != expected_size:
        return "size_mismatch", rec
    rec["observed_sha256"] = sha256(path)
    return ("ok" if rec["observed_sha256"] == expected_hash else "hash_mismatch"), rec


class Tee:
    """Standard output that is also written to a file (the copy of the printed lines in a run folder)."""

    def __init__(self, stream, path: Path):
        self.stream, self.copy = stream, path.open("w", encoding="utf-8")

    def write(self, text: str) -> int:
        self.copy.write(text)
        self.copy.flush()
        return self.stream.write(text)

    def flush(self) -> None:
        self.stream.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None, help=f"folder for the JSON report, {run_layout.FEATURE_VERIFICATION}")
    ap.add_argument("--run-root", type=Path, help="the run folder: the report goes to its environment/, with "
                    f"a copy of the printed lines in {run_layout.FEATURE_VERIFICATION_STDOUT}")
    args = ap.parse_args()
    if args.run_root:
        args.out_dir = args.out_dir or args.run_root / run_layout.ENVIRONMENT
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        sys.stdout = Tee(sys.stdout, Path(args.out_dir) / run_layout.FEATURE_VERIFICATION_STDOUT)

    data_dir = paths.require_data_dir("the feature check")
    feature_dir = paths.prepare_features()
    expected = expected_files(data_dir)
    failed = False
    records = []
    messages = {"missing": "[MISSING] {name}",
                "lfs_pointer": "[LFS POINTER] {name}: the file is a Git LFS pointer; download the file itself",
                "size_mismatch": "[SIZE MISMATCH] {name}: got={bytes} expected={want_bytes}",
                "hash_mismatch": "[HASH MISMATCH] {name}: got={sha} expected={want_sha}",
                "ok": "[OK] {name}  bytes={bytes}  sha256={sha}"}
    for name, (expected_size, expected_hash) in expected.items():
        status, observed = check_file(feature_dir / name, expected_size, expected_hash)
        records.append({"file": name, "expected_bytes": expected_size, "expected_sha256": expected_hash,
                        **observed, "status": status})
        failed |= status != "ok"
        print(messages[status].format(name=name, bytes=observed.get("observed_bytes"), want_bytes=expected_size,
                                      sha=observed.get("observed_sha256"), want_sha=expected_hash))

    coverage = []
    if not failed:
        coverage = coverage_problems(feature_dir)
        for problem in coverage:
            print(f"[INCOMPLETE] {problem}")
        if coverage:
            print("[INCOMPLETE] finish the factor split (no invalid description left) and encode all descriptions "
                  "again")
            failed = True
        else:
            print("[OK] the four context feature files cover all outfits of the three splits")

    report = {
        "all_features_ok": not failed,
        "context_feature_coverage_problems": coverage,
        "n_expected": len(expected),
        "n_ok": sum(r["status"] == "ok" for r in records),
        "files": records,
    }
    if args.out_dir:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        write_json(Path(args.out_dir) / run_layout.FEATURE_VERIFICATION, report, indent=2)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
