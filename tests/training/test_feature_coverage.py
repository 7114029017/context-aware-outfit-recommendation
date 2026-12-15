#!/usr/bin/env python3
"""Checks of the context-feature coverage check of src/training/check_features.py (CPU, no model).

The four context feature files of the data folder must hold a vector for every outfit of the frozen splits (35,140);
otherwise the training would stop with a KeyError hours into the first context unit. The data folders here are
synthetic: one vector per outfit of data/splits/, and SHA256SUMS written to match.
1. Complete context features: [OK], exit 0.
2. One file without ten outfits: [INCOMPLETE], exit 1.
The upstream feature files are checked by their published SHA-256, so the check needs them; without them it is
skipped, with the reason.

Usage:
    python tests/training/test_feature_coverage.py
"""
from __future__ import annotations

import csv
import hashlib
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from common import paths  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import check, finish, run, skip  # noqa: E402

TOOL = REPO / "src" / "training" / "check_features.py"


def frozen_split_ids() -> list[str]:
    ids = []
    for name in ("train_ids.csv", "validation_ids.csv", "test_ids.csv"):
        with (paths.SPLIT_IDS / name).open(encoding="utf-8", newline="") as f:
            ids += [row["set_id"] for row in csv.DictReader(f)]
    return ids


def synthetic_features(root: Path, ids: list[str], drop: int = 0) -> Path:
    """A data folder at root with the four context feature files: one vector per outfit of ids (the first file
    without the first drop outfits) and their SHA256SUMS."""
    features = root / "features"
    features.mkdir(parents=True)
    sums = []
    for i, name in enumerate(paths.CONTEXT_FEATURE_FILES):
        kept = ids[drop:] if (drop and i == 0) else ids
        with (features / name).open("wb") as f:
            pickle.dump({sid: [float(i)] for sid in kept}, f)
        sums.append(f"{hashlib.sha256((features / name).read_bytes()).hexdigest()}  {name}")
    (features / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return root


def main() -> int:
    missing = [n for n in paths.UPSTREAM_FEATURE_FILES if not (paths.UPSTREAM_FEATURES / n).is_file()]
    if missing:
        skip(f"context-feature coverage: the upstream feature files are not in {paths.UPSTREAM_FEATURES} "
              "(bash scripts/download.sh --with-upstream-features)")
        return 0
    ids = frozen_split_ids()
    tmp = Path(tempfile.mkdtemp(prefix="feature_coverage_"))
    try:
        proc = run(TOOL, env={"TORS_DATA_DIR": str(synthetic_features(tmp / "complete", ids))})
        check("complete context features: coverage OK, exit 0",
              proc.returncode == 0 and "cover all outfits of the three splits" in proc.stdout, proc.stdout[-300:])
        proc = run(TOOL, env={"TORS_DATA_DIR": str(synthetic_features(tmp / "partial", ids, drop=10))})
        check("ten outfits missing: [INCOMPLETE], exit 1",
              proc.returncode == 1 and "[INCOMPLETE]" in proc.stdout
              and "10 of 35140 outfits without a vector" in proc.stdout, proc.stdout[-400:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
