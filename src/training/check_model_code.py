#!/usr/bin/env python3
"""Check that the upstream model code in third_party/ is unchanged, before any training.

The training copies third_party/outfit_transformer/ (the files of WangXin93/text-conditioned-outfit-recommendation,
commit 91ed4fa) together with src/training/model/ into a working folder and changes only that copy. This check
compares every upstream file with its SHA-256 in third_party/SHA256SUMS. scripts/level3_full_rebuild.sh
and src/training/retrain_one_unit.py run it before training.

Usage:
    python src/training/check_model_code.py

Exit 0 when every listed file is present and unchanged and no other file is in the folder; 1 when a file differs, is
missing or is not listed. The last line of the output is a one-line summary.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.io import sha256  # noqa: E402

THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party"
SUMS = THIRD_PARTY / "SHA256SUMS"


def main() -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    listed = {}
    for line in SUMS.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        listed[name] = digest
    present = {p.relative_to(THIRD_PARTY).as_posix() for p in THIRD_PARTY.rglob("*")
               if p.is_file() and p != SUMS and "__pycache__" not in p.parts}
    problems = [f"missing: {n}" for n in sorted(set(listed) - present)]
    problems += [f"not listed: {n}" for n in sorted(present - set(listed))]
    problems += [f"changed: {n}" for n in sorted(set(listed) & present) if sha256(THIRD_PARTY / n) != listed[n]]
    for p in problems:
        print(f"[MODEL CODE] {p}")
    if problems:
        print(f"[MODEL CODE] FAILED: {len(problems)} problem(s) in third_party/")
        return 1
    print(f"[MODEL CODE] OK: {len(listed)} upstream files in third_party/ unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
