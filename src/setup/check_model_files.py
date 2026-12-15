#!/usr/bin/env python3
"""Compare a downloaded model folder with the files Hugging Face publishes for a repository and revision.

Large files (Git LFS) are compared by SHA-256 and small files by git blob id; files of the revision that are missing
from the folder are listed. Hugging Face publishes the hashes even for gated repositories, so the check works before
access is granted, and also for a copy downloaded elsewhere (for example from Kaggle).

Usage:
    python src/setup/check_model_files.py FOLDER REPO [--revision REV]

scripts/download.sh runs it after each model download. Exit 0 when every weight file (*.safetensors) is identical,
1 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.io import sha256  # noqa: E402


def git_blob(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="the downloaded model folder")
    ap.add_argument("repo", help="the Hugging Face repository, e.g. google/gemma-3-27b-it")
    ap.add_argument("--revision", default=None, help="commit of the repository (default: the latest revision)")
    args = ap.parse_args()
    from huggingface_hub import HfApi  # imported here so that --help works without the package
    info = HfApi().model_info(args.repo, revision=args.revision, files_metadata=True)
    same = diff = missing = 0
    weights_ok = True
    for s in sorted(info.siblings, key=lambda s: s.rfilename):
        p = os.path.join(args.folder, s.rfilename)
        is_weight = s.rfilename.endswith(".safetensors")
        if not os.path.exists(p):
            missing += 1
            print("missing   " + s.rfilename)
            weights_ok &= not is_weight
            continue
        ok = sha256(p) == s.lfs.sha256 if s.lfs else git_blob(p) == s.blob_id
        same += ok
        diff += not ok
        weights_ok &= ok or not is_weight
        print(("identical " if ok else "DIFFERENT ") + s.rfilename)
    print(f"{same} file(s) identical, {diff} different, {missing} missing "
          f"(against {args.repo} revision {info.sha[:12]})")
    print("all weight files identical" if weights_ok else "[ERROR] a weight file differs or is missing")
    return 0 if weights_ok else 1


if __name__ == "__main__":
    sys.exit(main())
