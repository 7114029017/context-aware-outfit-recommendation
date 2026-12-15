#!/usr/bin/env python3
"""Checks for reuse_met.py on small stand-in run folders (no model, no GPU, no Polyvore download).

1. A source run whose MET is unfinished is refused.
2. A finished source: met_list/ and met/ are copied without the MET collages, the four .done markers are
   copied, the manifest lists every copied file with its SHA-256, and the next command is printed.
3. A second call is harmless (same files); a target that already has different MET files is refused.
4. scripts/prepare_data.sh would then skip met_list and met_<split> (their markers exist) and keep the target's CLO.

Run: python tests/dataprep/test_reuse_met.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE.parents[1] / "scripts" / "tools" / "reuse_met.py"
SPLITS = ("train", "valid", "test")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import check, finish, polyvore_settings, run  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def make_source(root: Path, finished: bool) -> Path:
    src = root / "dataprep_src"
    (src / "met_list").mkdir(parents=True)
    (src / "met_list" / "met_candidates_full.json").write_text(
        '[{"activity": "Sitting quietly", "met": 1.0}]')
    (src / "met").mkdir()
    (src / ".done").mkdir()
    (src / ".done" / "met_list").write_text("2000-01-01T00:00:01Z\n")
    for s in SPLITS:
        if finished or s != "test":
            (src / "met" / f"{s}_met.json").write_text(
                json.dumps([{"set_id": "1", "activity": "x", "met_value": 1.0}]))
            (src / ".done" / f"met_{s}").write_text("2000-01-01T00:00:02Z\n")
        (src / "met" / f"met_{s}_raw.jsonl").write_text("{}\n")
        (src / "met" / f"collages_{s}_demo").mkdir()
        (src / "met" / f"collages_{s}_demo" / "1.jpg").write_bytes(b"jpg")
    return src


def make_target(root: Path) -> Path:
    dst = root / "dataprep_clofix"
    (dst / "clo").mkdir(parents=True)
    (dst / ".done").mkdir()
    for s in SPLITS:
        (dst / "clo" / f"{s}_clo_results.jsonl").write_text('{"set_id": "1", "total_clo": 0.6}\n')
        for step in (f"clo_{s}", f"clo_check_{s}", f"clo_outliers_{s}"):
            (dst / ".done" / step).write_text("2000-01-01T00:00:03Z\n")
    return dst


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="reuse_met_"))
    env = polyvore_settings(tmp)
    src, dst = make_source(tmp / "a", finished=False), make_target(tmp / "a")
    proc = run(TOOL, "--from", src, "--to", dst, env=env)
    check("unfinished source MET refused", proc.returncode != 0 and "has not finished MET" in proc.stderr,
          proc.stderr[-200:])

    src, dst = make_source(tmp / "b", finished=True), make_target(tmp / "b")
    proc = run(TOOL, "--from", src, "--to", dst, env=env)
    check("finished source: runs", proc.returncode == 0, proc.stderr[-300:])
    copied = sorted(str(p.relative_to(dst)) for p in dst.rglob("*")
                    if p.is_file() and p.relative_to(dst).parts[0] in ("met", "met_list"))
    check("met_list/ and met/ copied without the MET collages",
          copied == sorted(["met_list/met_candidates_full.json",
                            *[f"met/{s}_met.json" for s in SPLITS],
                            *[f"met/met_{s}_raw.jsonl" for s in SPLITS]]), str(copied))
    check("the four markers copied with their source time",
          all((dst / ".done" / m).read_text() == (src / ".done" / m).read_text()
              for m in ("met_list", *[f"met_{s}" for s in SPLITS])))
    manifest = json.loads((dst / "manifest_reuse_met.json").read_text(encoding="utf-8"))
    check("manifest lists the source and every copied file", manifest["source_run"] == str(src.resolve())
          and len(manifest["files_sha256"]) == 7, str(manifest.get("files_sha256", {}))[:200])
    check("next command printed", "prepare_data.sh --out-dir" in proc.stdout and "--clo-reference-dir" in proc.stdout)
    check("target's CLO untouched",
          (dst / "clo" / "train_clo_results.jsonl").read_text() == '{"set_id": "1", "total_clo": 0.6}\n')
    proc = run(TOOL, "--from", src, "--to", dst, env=env)
    check("second call harmless", proc.returncode == 0, proc.stderr[-200:])
    (dst / "met" / "train_met.json").write_text("[]")
    proc = run(TOOL, "--from", src, "--to", dst, env=env)
    check("different MET in the target refused", proc.returncode != 0 and "not overwriting" in proc.stderr,
          proc.stderr[-200:])
    steps = ["met_list", *[f"met_{s}" for s in SPLITS], *[f"clo_{s}" for s in SPLITS]]
    check("prepare_data.sh would skip MET and CLO (markers present)", all((dst / ".done" / s).is_file() for s in steps))
    return finish()


if __name__ == "__main__":
    sys.exit(main())
