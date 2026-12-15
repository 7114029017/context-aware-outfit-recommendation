#!/usr/bin/env python3
"""Checks of the training behaviours (src/common/training_behavior.py, applied to a working copy by
src/common/model_copy.py) and of the guard that keeps behaviours apart (no GPU, no download).

1. archived leaves the working copy of dataset.py as it is; corrected changes exactly line 581; the CP dataset class
   is the same in both behaviours; the repository file is untouched.
2. On a small synthetic retrieval dataset, the archived __getitem__ returns the random negatives as "hard negatives"
   and the corrected one returns items of the positive's fine-grained category.
3. common.paths.data_source_mismatch: a unit of another behaviour, a manifest without a behaviour or without a data
   source are refused; a unit of the same behaviour and feature file is accepted, one with another feature file is
   refused, and accepted when only the behaviour is checked (retrain_one_unit.py; on a synthetic data folder). An
   unknown TORS_TRAINING_BEHAVIOR stops; unset means corrected.
4. scripts/level3_full_rebuild.sh stops before creating a run folder without TORS_DATA_DIR and with an unknown
   behaviour.

Usage:
    python tests/common/test_training_behavior.py
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import pickle
import random
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from common import model_copy  # noqa: E402
from common import paths  # noqa: E402
from common import training_behavior as tb  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import catch_stop, check, run, run_checks  # noqa: E402


def behavior_copy(behavior: str) -> Path:
    """A copy of the model code with only the given training behaviour applied."""
    os.environ[tb.ENV] = behavior
    work = Path(tempfile.mkdtemp(prefix="tb_test_"))
    model_copy.copy_model_code(work / "src")
    model_copy.apply_training_behavior(work / "src")
    return work / "src"


def load_dataset_module(src: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, src / "dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def class_dump(path: Path, cls: str) -> str:
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(n, ast.ClassDef) and n.name == cls)
    return ast.dump(node)


def synthetic_retrieval(mod):
    """Positive items x1, x2 (category tops, fine-grained F); random negatives r* (tops, fine-grained G); hard
    candidates h* (fine-grained F). The text feature identifies the item: x 0-9, h 100-199, r 200-299."""
    import numpy as np
    ds = mod.UIUCPolyvoreRetrievalDataset.__new__(mod.UIUCPolyvoreRetrievalDataset)
    feats = {"x1": 1, "x2": 2}
    feats.update({f"h{i}": 100 + i for i in range(5)})
    feats.update({f"r{i}": 200 + i for i in range(20)})
    ds.data = [{"set_id": "s1", "items": [{"item_id": "x1", "index": 1}, {"item_id": "x2", "index": 2}]}]
    ds.im2type = {k: "tops" for k in feats}
    ds.im2fg = {k: ("F" if k[0] in "xh" else "G") for k in feats}
    ds.category2ims = {"tops": {"s2": [f"r{i}" for i in range(20)]}}
    ds.fg2ims = {"F": {"s3": [f"h{i}" for i in range(5)]}, "G": {"s2": [f"r{i}" for i in range(20)]}}
    ds.txt_feats = {k: np.full(4, v, dtype=np.float32) for k, v in feats.items()}
    ds.img_feats = {k: np.full(3, v, dtype=np.float32) for k, v in feats.items()}
    ds.category_feats = None
    ds.outfit_feats = None
    ds.transform = lambda x: x  # the training scripts pass a transform, so the features are stacked
    ds.max_item_len = 16
    ds.num_negative = 10
    ds.sample_hard_negative = True
    return ds


def test_behavior_patch() -> None:
    archived = behavior_copy(tb.ARCHIVED)
    corrected = behavior_copy(tb.CORRECTED)
    original = (paths.THIRD_PARTY_MODEL / "dataset.py").read_text(encoding="utf-8")
    a = (archived / "dataset.py").read_text(encoding="utf-8")
    c = (corrected / "dataset.py").read_text(encoding="utf-8")
    check("archived: working copy identical to the repository file", a == original)
    diff = [(i + 1, x, y) for i, (x, y) in enumerate(zip(original.splitlines(), c.splitlines())) if x != y]
    check("corrected: exactly one line changes, line 581", len(diff) == 1 and diff[0][0] == 581,
          str([d[0] for d in diff]))
    check("corrected: negatives -> hard_negatives", bool(diff) and "load_outfit(hard_negatives)" in diff[0][2])
    check("CP dataset class identical in both behaviours",
          class_dump(archived / "dataset.py", "UIUCPolyvorePredictionDataset")
          == class_dump(corrected / "dataset.py", "UIUCPolyvorePredictionDataset"))
    check("repository file untouched", (paths.THIRD_PARTY_MODEL / "dataset.py").read_text(encoding="utf-8") == original)
    for p in (archived, corrected):
        shutil.rmtree(p.parent)


def test_behavior_on_data() -> None:
    import torch
    results = {}
    for behavior in (tb.ARCHIVED, tb.CORRECTED):
        src = behavior_copy(behavior)
        ds = synthetic_retrieval(load_dataset_module(src, f"dataset_{behavior}"))
        random.seed(0)
        out = ds[0]
        results[behavior] = (out[7], out[9])  # negative_txts, hard_negative_txts
        shutil.rmtree(src.parent)
    neg, hard = results[tb.ARCHIVED]
    check("archived: 'hard negatives' are the same ten random negatives",
          torch.equal(neg, hard) and bool((neg[:, 0] >= 200).all()))
    neg, hard = results[tb.CORRECTED]
    check("corrected: ten hard negatives from the positive's fine-grained category",
          hard.shape[0] == 10 and bool(((hard[:, 0] >= 100) & (hard[:, 0] < 200)).all()), str(hard[:, 0].tolist()))
    check("corrected: easy negatives unchanged (random, same high-level category)", bool((neg[:, 0] >= 200).all()))


GUARD = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
from common import paths
name = "encoded_NewoutfitUrlTitle_en_fashionClip.pkl"
own = paths.data_source((name,))
other = dict(own, feature_sha256={name: "0" * 64})
print(json.dumps({"same": paths.data_source_mismatch({"data_source": own}),
                  "other_features": paths.data_source_mismatch({"data_source": other}),
                  "behaviour_only": paths.data_source_mismatch({"data_source": other}, features=False),
                  "links": sorted(p.name for p in paths.features_dir().iterdir())}))
"""


def test_guard() -> None:
    os.environ[tb.ENV] = tb.CORRECTED
    archived_unit = {"data_source": {"data_dir": "/data", "feature_sha256": {}, "training_behavior": tb.ARCHIVED}}
    msg = paths.data_source_mismatch(archived_unit)
    check("guard: archived unit, corrected setting -> refused", bool(msg) and "archived" in msg, str(msg))
    check("guard: manifest without a behaviour -> refused",
          bool(paths.data_source_mismatch({"data_source": {"data_dir": "/data", "feature_sha256": {}}})))
    check("guard: manifest without a data source -> refused", bool(paths.data_source_mismatch({})))
    check("record: corrected lists the patch", tb.record()["patch"]["to"] == tb.CORRECTED_LINE)
    with tempfile.TemporaryDirectory() as tmp:  # a synthetic data folder with the eight feature files
        data, upstream = Path(tmp) / "data", Path(tmp) / "upstream"
        (data / "features").mkdir(parents=True)
        upstream.mkdir()
        for i, n in enumerate(paths.CONTEXT_FEATURE_FILES):
            (data / "features" / n).write_bytes(pickle.dumps({"1": i}))
        for i, n in enumerate(paths.UPSTREAM_FEATURE_FILES):
            (upstream / n).write_bytes(pickle.dumps({"1": 10 + i}))
        proc = run("-c", GUARD, REPO / "src", env={"TORS_DATA_DIR": str(data), "TORS_UPSTREAM_FEATURES": str(upstream),
                                                   "TORS_TRAINING_BEHAVIOR": tb.CORRECTED})
        result = json.loads(proc.stdout) if proc.returncode == 0 else {}
        check("guard: same behaviour and feature file -> accepted", proc.returncode == 0 and result.get("same") is None,
              proc.stderr[-300:])
        check("guard: another feature file -> refused", bool(result.get("other_features")))
        check("guard: another feature file, behaviour only (retrain_one_unit.py) -> accepted",
              "behaviour_only" in result and result["behaviour_only"] is None)
        check("feature folder: links to all eight files",
              result.get("links") == sorted(paths.CONTEXT_FEATURE_FILES + paths.UPSTREAM_FEATURE_FILES))
    os.environ[tb.ENV] = "fixed"
    check("unknown TORS_TRAINING_BEHAVIOR stops", catch_stop(tb.current)[1] is not None)
    os.environ.pop(tb.ENV, None)
    check("unset -> corrected", tb.current() == tb.CORRECTED)


def test_launcher() -> None:
    launcher = REPO / "scripts" / "level3_full_rebuild.sh"
    with tempfile.TemporaryDirectory() as tmp:
        data, out = Path(tmp) / "data", Path(tmp) / "runs"
        data.mkdir()
        # without the shell's behaviour; past the freeze check, to reach the behaviour check
        env = {"TORS_TRAINING_BEHAVIOR": None, "TORS_ALLOW_UNFROZEN": "1"}
        # (check name, TORS_DATA_DIR, options, expected message)
        cases = (("(no --data-dir)", None, [], "set TORS_DATA_DIR to the data folder"),
                 ("--data-dir --training-behavior fixed", str(data), ["--training-behavior", "fixed"],
                  "must be corrected or archived"))
        for name, folder, extra, expect in cases:
            proc = run("bash", launcher, "--no-optional-downloads", "--out-dir", out, *extra,
                       env={**env, "TORS_DATA_DIR": folder}, timeout=120)
            check(f"level3_full_rebuild.sh {name} stops before a run folder",
                  proc.returncode == 2 and expect in proc.stderr and not out.exists(), proc.stderr[-300:])


if __name__ == "__main__":
    sys.exit(run_checks(test_behavior_patch, test_behavior_on_data, test_guard, test_launcher))
