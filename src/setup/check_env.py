#!/usr/bin/env python3
"""Installed package versions and CUDA against the versions of the official run; writes environment_validation.json.

Prints the report (JSON): every package of PACKAGES with its installed and expected version and whether it imports,
CUDA as torch sees it, and a summary. With --out-dir the report is also written to environment_validation.json in
that folder; with --run-root in RUN/environment/ (src/training/checks.sh). A version other than the expected one is
recorded, not an error.

Usage:
    python src/setup/check_env.py [--out-dir DIR | --run-root RUN]

Exit 0, or 2 when a package is missing or does not import, or torch cannot report CUDA.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import run_layout  # noqa: E402

PACKAGES = {  # distribution: (version in the official run, import name)
    "numpy": ("2.0.2", "numpy"),
    "torch": ("2.9.1", "torch"),
    "torchvision": ("0.24.1", "torchvision"),
    "transformers": ("4.57.1", "transformers"),
    "scikit-learn": ("1.6.1", "sklearn"),
    "einops": ("0.8.1", "einops"),
    "Pillow": ("11.3.0", "PIL"),
    "tqdm": ("4.67.1", "tqdm"),
    "ipdb": ("0.13.13", "ipdb"),
}

def package_checks() -> tuple[dict, bool]:
    """Every package of PACKAGES: its installed version against the expected one and whether it imports; and whether
    a package is missing or does not import."""
    packages: dict = {}
    hard_fail = False
    for dist, (expected, import_name) in PACKAGES.items():
        item = {"expected_archived_version": expected}
        try:
            installed = md.version(dist)
            item["installed_version"] = installed
            item["exact_version_match"] = installed == expected
        except Exception as e:
            item["installed_version"] = None
            item["exact_version_match"] = False
            item["metadata_error"] = repr(e)
            hard_fail = True
        try:
            importlib.import_module(import_name)
            item["import_ok"] = True
        except Exception as e:
            item["import_ok"] = False
            item["import_error"] = repr(e)
            hard_fail = True
        packages[dist] = item
    return packages, hard_fail


def torch_runtime() -> dict:
    """CUDA as torch sees it: whether it is available, the CUDA and cuDNN versions torch was built with, and the
    devices; raises when torch cannot be imported or does not answer."""
    import torch
    return {
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "devices": [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "capability": list(torch.cuda.get_device_capability(i)),
            }
            for i in range(torch.cuda.device_count())
        ] if torch.cuda.is_available() else [],
        "float16_autocast_available": bool(torch.cuda.is_available()),
    }


def environment_summary(report: dict) -> dict:
    """The summary of the report: whether every package imports and has the expected version, and whether CUDA is
    there."""
    exact = all(x.get("exact_version_match") for x in report["packages"].values())
    imports = all(x.get("import_ok") for x in report["packages"].values())
    cuda_ok = bool(report.get("torch_runtime", {}).get("cuda_available"))
    torch_cuda_build = report.get("torch_runtime", {}).get("torch_cuda_version")
    return {
        "all_required_imports_ok": imports,
        "all_versions_exactly_match_archived_freeze": exact,
        "checkpoint_eval_environment_status": (
            "exact_archived_package_versions_with_cuda_runtime" if exact and imports and cuda_ok
            else "exact_archived_package_versions_but_no_cuda_runtime" if exact and imports
            else "imports_ok_but_version_drift" if imports
            else "missing_or_broken_dependencies"
        ),
        "cuda_runtime_available": cuda_ok,
        "torch_is_cuda_build": torch_cuda_build is not None,
        "note": (
            "The archived requirements.txt is a later/full workspace freeze and is not yet proven "
            "to be the exact 2025 training environment. Version mismatch is therefore recorded, "
            "not silently corrected."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None,
                    help=f"also write the report to {run_layout.ENVIRONMENT_VALIDATION} in this folder")
    ap.add_argument("--run-root", type=Path, help="the run folder: the report goes to its environment/")
    args = ap.parse_args()
    if args.run_root and not args.out_dir:
        args.out_dir = args.run_root / run_layout.ENVIRONMENT

    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {},
        "torch_runtime": {},
    }
    report["packages"], hard_fail = package_checks()
    try:
        report["torch_runtime"] = torch_runtime()
    except Exception as e:
        report["torch_runtime_error"] = repr(e)
        hard_fail = True
    report["summary"] = environment_summary(report)

    payload = json.dumps(report, ensure_ascii=False, indent=2)
    print(payload)
    if args.out_dir:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.out_dir) / run_layout.ENVIRONMENT_VALIDATION).write_text(payload + "\n", encoding="utf-8")
    return 2 if hard_fail else 0


if __name__ == "__main__":
    sys.exit(main())
