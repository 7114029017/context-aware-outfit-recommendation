#!/usr/bin/env python3
"""Checks of the checkpoint writer (src/common/checkpoint_writer.py, applied by src/common/model_copy.py) and of the
working copy the training units build (no download; the last check uses the GPU and the published run when they are
present).

1. The working copies of train_cp.py and train_cir.py change in exactly the two save lines, still compile, and the
   repository files stay as they are; applying it to a changed copy stops.
2. The changed save lines, run in an ASCII folder and in a folder with Chinese characters, write the same bytes, and
   these equal torch.save to a path with Chinese characters, which is how the published checkpoints were written
   (zip folder "archive"). torch.save to an ASCII path is shown for comparison.
3. src/common/model_copy.py builds a training copy with the standard decoder, the training behaviour and the
   checkpoint writer (on a synthetic data folder), an evaluation copy with the decoder only; the three training
   runners use the training copy; every torch.save of src/analyses/extensions/two_tower.py writes to an open file.
4. With a GPU and the published main run: two published checkpoints, loaded and saved again through an open file
   into an ASCII folder, are byte-identical to the published files.

Usage:
    python tests/common/test_checkpoint_writer.py
"""
from __future__ import annotations

import ast
import json
import os
import pickle
import re
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import checkpoint_writer as cw  # noqa: E402
from common import model_copy  # noqa: E402
from common import paths  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import check, run, run_checks, skip  # noqa: E402

SOURCE = paths.MODEL_SCRIPTS  # train_cp.py and train_cir.py
MAIN_RUN = paths.RUNS / "full_20261025T021859Z"


def top_folder(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        return z.infolist()[0].filename.split("/", 1)[0]


def test_writer_patch() -> None:
    with tempfile.TemporaryDirectory(prefix="cw_test_") as tmp:
        src = Path(tmp) / "src"
        model_copy.copy_model_code(src)
        rec = model_copy.apply_checkpoint_writer(src)
        for name in cw.FILES:
            before = (SOURCE / name).read_text(encoding="utf-8").splitlines()
            after = (src / name).read_text(encoding="utf-8").splitlines()
            diff = [(i + 1, a, b) for i, (a, b) in enumerate(zip(before, after)) if a != b]
            expected = [(old, new) for old, new in cw.LINES]
            ok = len(before) == len(after) and len(diff) == 2 and all(
                a.strip() == old and b.strip() == new and a[: len(a) - len(a.lstrip())] == b[: len(b) - len(b.lstrip())]
                for (_, a, b), (old, new) in zip(diff, expected))
            check(f"{name}: exactly the two save lines change, indentation kept", ok, str([d[0] for d in diff]))
            try:
                compile((src / name).read_text(encoding="utf-8"), str(src / name), "exec")
                compiled = True
            except SyntaxError as e:
                compiled = False
                print("   ", e)
            check(f"{name}: the changed copy compiles", compiled)
            check(f"{name}: repository file untouched",
                  (SOURCE / name).read_text(encoding="utf-8").splitlines() == before)
        check("record lists both files and both lines", rec["files"] == list(cw.FILES) and len(rec["patch"]) == 2
              and rec["repository_files_modified"] is False)
        try:
            model_copy.apply_checkpoint_writer(src)
            stopped = False
        except SystemExit:
            stopped = True
        check("applying it to an already changed copy stops", stopped)


def checkpoint_like():
    """A small checkpoint with the keys the training scripts save."""
    import torch
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.randn(3, 8)).sum().backward()
    optimizer.step()
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": {"scale": 65536.0},
            "best_acc": 0.5, "epoch": 7}


def test_bytes() -> None:
    import torch
    obj = checkpoint_like()
    with tempfile.TemporaryDirectory(prefix="cw_bytes_") as tmp:
        ascii_dir, other_dir = Path(tmp) / "ascii", Path(tmp) / "中文路徑"
        ascii_dir.mkdir()
        other_dir.mkdir()
        assert str(ascii_dir).isascii(), "the temporary folder must be ASCII for this check"
        written = {}
        for label, d in (("ascii", ascii_dir), ("chinese", other_dir)):
            for old, new in cw.LINES:
                exec(new, {"torch": torch, "os": os, "out_dir": str(d), "checkpoint": obj, "epoch": 7})
            written[label] = {n: (d / n).read_bytes() for n in ("ckpt.pt", "ckpt_7.pt")}
        check("changed lines write ckpt.pt and ckpt_7.pt", all(len(v) == 2 for v in written.values()))
        check("changed lines: same bytes in an ASCII folder and in a folder with Chinese characters",
              written["ascii"] == written["chinese"])
        published_way = other_dir / "published_way" / "ckpt.pt"
        published_way.parent.mkdir()
        torch.save(obj, published_way)
        check("changed lines: same bytes as torch.save to a path with Chinese characters (the published files)",
              written["ascii"]["ckpt.pt"] == published_way.read_bytes())
        check("zip folder is 'archive'", top_folder(ascii_dir / "ckpt.pt") == "archive",
              top_folder(ascii_dir / "ckpt.pt"))
        plain = ascii_dir / "plain" / "ckpt.pt"
        plain.parent.mkdir()
        torch.save(obj, plain)
        print(f"[INFO] for comparison, torch.save to an ASCII path names the folder {top_folder(plain)!r} "
              f"({'other bytes' if plain.read_bytes() != published_way.read_bytes() else 'same bytes'}); torch "
              f"{torch.__version__}")


WORKING_COPY = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from common import model_copy
work = Path(sys.argv[2])
out = {}
for kind, training in (("train", True), ("eval", False)):
    (work / kind).mkdir()
    src, records = model_copy.working_copy(work / kind, Path(sys.argv[3]), training=training)
    out[kind] = {"records": sorted(records),
                 "decoder": ("decoder_layer = nn.TransformerDecoderLayer("
                             in (src / "outfit_transformer.py").read_text()),
                 "behaviour": "load_outfit(hard_negatives)" in (src / "dataset.py").read_text(),
                 "writer": "_ckpt_file" in (src / "train_cp.py").read_text(),
                 "links": sorted(p.name for p in (work / kind).iterdir())}
print(json.dumps(out))
"""


def working_copy_checks() -> None:
    """The training and evaluation copies made by model_copy.working_copy in a synthetic data folder."""
    with tempfile.TemporaryDirectory(prefix="cw_units_") as tmp:  # a synthetic data folder with the eight feature files
        data, upstream, work, polyvore = (Path(tmp) / n for n in ("data", "upstream", "work", "polyvore"))
        (data / "features").mkdir(parents=True)
        for d in (upstream, work, polyvore):
            d.mkdir()
        for n in paths.CONTEXT_FEATURE_FILES:
            (data / "features" / n).write_bytes(pickle.dumps({}))
        for n in paths.UPSTREAM_FEATURE_FILES:
            (upstream / n).write_bytes(pickle.dumps({}))
        proc = run("-c", WORKING_COPY, SRC, work, polyvore,
                   env={"TORS_DATA_DIR": str(data), "TORS_UPSTREAM_FEATURES": str(upstream),
                        "TORS_TRAINING_BEHAVIOR": "corrected"})
        out = json.loads(proc.stdout) if proc.returncode == 0 else {}
        train, evaluation = out.get("train", {}), out.get("eval", {})
        check("training copy: standard decoder, corrected behaviour, checkpoint writer",
              train.get("decoder") is True and train.get("behaviour") is True and train.get("writer") is True,
              proc.stderr[-300:])
        check("training copy: the three changes recorded",
              train.get("records") == ["checkpoint_writer", "cp_decoder", "training_behavior"])
        check("evaluation copy: standard decoder only",
              evaluation.get("decoder") is True and evaluation.get("behaviour") is False
              and evaluation.get("writer") is False and evaluation.get("records") == ["cp_decoder"])
        check("both copies: model code next to the feature and Polyvore links",
              train.get("links") == evaluation.get("links")
              == sorted(["fashionclip_data", "model_code", "polyvore_data"]))


def training_copy_callers() -> None:
    """The three training programs train in a training copy."""
    for name in ("train_main_unit.py", "train_fair_subset_unit.py", "train_smoke_unit.py"):
        text = (SRC / "training" / name).read_text(encoding="utf-8")
        check(f"{name}: trains in a training copy",
              re.search(r"model_copy\.(?:working_copy\(work|temporary_copy\(\"\w+\"), polyvore, training=True\)", text)
              is not None)


def two_tower_saves() -> None:
    """Every torch.save in two_tower.py writes to a file it opened for writing."""
    tree = ast.parse((SRC / "analyses" / "extensions" / "two_tower.py").read_text(encoding="utf-8"))
    saves, good = 0, 0
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            item = node.items[0]
            call = item.context_expr
            opened = (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "open"
                      and len(call.args) == 2 and isinstance(call.args[1], ast.Constant) and call.args[1].value == "wb"
                      and isinstance(item.optional_vars, ast.Name))
            for sub in ast.walk(node):
                if (opened and isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "save"
                        and isinstance(sub.args[1], ast.Name) and sub.args[1].id == item.optional_vars.id):
                    good += 1
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "save"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"):
            saves += 1
    check("two_tower.py: every torch.save writes to an open file", saves == 2 and good == 2, f"{good} of {saves}")


def test_callers() -> None:
    working_copy_checks()
    training_copy_callers()
    two_tower_saves()


def test_published() -> None:
    import torch
    units = sorted(MAIN_RUN.glob("**/cp_best_ckpt.pt"))
    if not torch.cuda.is_available() or not units:
        skip("published checkpoints re-saved through an open file (needs a GPU and the published main run)")
        return
    unit = units[0].parent
    with tempfile.TemporaryDirectory(prefix="cw_published_") as tmp:
        for name in ("cp_best_ckpt.pt", "cir_best_ckpt.pt"):
            obj = torch.load(unit / name, map_location=None, weights_only=False)
            out = Path(tmp) / name
            with open(out, "wb") as f:
                torch.save(obj, f)
            check(f"published {unit.name}/{name}: re-saved through an open file in an ASCII folder, byte-identical",
                  out.read_bytes() == (unit / name).read_bytes())


if __name__ == "__main__":
    sys.exit(run_checks(test_writer_patch, test_bytes, test_callers, test_published))
