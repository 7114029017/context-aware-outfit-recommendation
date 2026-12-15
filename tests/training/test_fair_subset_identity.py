#!/usr/bin/env python3
"""Checks of the comparison of fair-subset unit identities (src/training/train_fair_subset_unit.portable_identity).

No GPU, no download, a fraction of a second.

1. The same unit written on two machines (other folders for the repository, the Polyvore data and the run, another
   build of the same Python version) is recognised.
2. A change of the seed, the condition, a feature file, a Polyvore file, the subset IDs, the model code, the
   training behaviour or the Python version is still refused, and the changed field is named.
3. The written identity itself is not changed by the comparison.

Usage:
    python tests/training/test_fair_subset_identity.py
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import paths  # noqa: E402
from training import train_fair_subset_unit as fs  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import helpers  # noqa: E402
from helpers import check, finish  # noqa: E402

helpers.DETAIL_ON_PASS = False  # the details explain a failure only

FEAT = "encoded_NewoutfitUrlTitle_en_fashionClip.pkl"


def unit_identity(repo: str, polyvore: str, python: str) -> dict:
    return {
        "candidate_id_sha256": "a" * 64,
        "candidate_reconstruction_manifest_sha256": "b" * 64,
        "cir_scope_report_sha256": "c" * 64,
        "input_paths": {f"{polyvore}/disjoint/train.json": "d1" * 32, f"{polyvore}/disjoint/valid.json": "d2" * 32,
                        f"{polyvore}/disjoint/test.json": "d3" * 32,
                        f"{polyvore}/polyvore_item_metadata.json": "d4" * 32},
        "source_py_sha256": {"train_cp.py": "e" * 64, "dataset.py": "f" * 64},
        "feature_sha256": {f"{repo}/runs/dataprep_v1_clofix/{paths.features_dir().name}/{FEAT}": "1" * 64},
        "python": python,
        "candidate_source_label": "fair subset rebuilt by rule from the W/O/S factor split",
        "decoder_label": "standard decoder layer (torch.nn.TransformerDecoderLayer)",
        "training_behavior": {"behavior": "corrected", "repository_files_modified": False},
        "training_semantics": "100 epochs CP -> pretrained CP best initializes same-seed CIR",
        "subset_id_file": f"{repo}/runs/full_x/ablation/fair_subset_reconstruction/fair_subset_ids.txt",
        "variant": "context", "source_variant": "NewoutfitUrlTitle", "feature_file": FEAT, "seed": 1,
    }


def changed(a: dict, b: dict) -> list[str]:
    pa, pb = fs.portable_identity(a), fs.portable_identity(b)
    return sorted(k for k in pa.keys() | pb.keys() if pa.get(k) != pb.get(k))


def main() -> int:
    here = unit_identity("/work/repo", "/work/repo/_external/uiuc-polyvore-hf",
                    "3.12.3 (main, Aug 31 2026, 10:18:26) [GCC 13.3.0]")
    there = unit_identity("/data/other/clone", "/mnt/polyvore", "3.12.3 (main, Jan 1 2027, 00:00:00) [Clang 17.0.0]")
    written = copy.deepcopy(here)
    check("the same unit on another machine and in other folders is recognised",
          changed(here, there) == [] and here == written,  # portable_identity must not change what it compares
          f"changed: {changed(here, there)}, identity unchanged: {here == written}")

    cases = {
        "seed": lambda d: d.update(seed=2),
        "variant": lambda d: d.update(variant="no_style"),
        "feature_sha256": lambda d: d["feature_sha256"].update({next(iter(d["feature_sha256"])): "2" * 64}),
        "input_paths": lambda d: d["input_paths"].update({next(iter(d["input_paths"])): "9" * 64}),
        "candidate_id_sha256": lambda d: d.update(candidate_id_sha256="0" * 64),
        "source_py_sha256": lambda d: d["source_py_sha256"].update({"dataset.py": "0" * 64}),
        "training_behavior": lambda d: d["training_behavior"].update(behavior="archived"),
        "python": lambda d: d.update(python="3.11.9 (main, Apr 2 2024, 08:00:00) [GCC 13.2.0]"),
    }
    wrong = {}
    for field, change in cases.items():
        other = copy.deepcopy(there)
        change(other)
        if changed(here, other) != [field]:
            wrong[field] = changed(here, other)
    check(f"a change of any of {len(cases)} fields is refused and named: " + ", ".join(cases), not wrong, str(wrong))

    missing = copy.deepcopy(there)
    missing.pop("training_behavior")  # units of the archived behaviour record no behaviour
    check("a missing field counts as a change", changed(here, missing) == ["training_behavior"],
          str(changed(here, missing)))
    return finish()


if __name__ == "__main__":
    sys.exit(main())
