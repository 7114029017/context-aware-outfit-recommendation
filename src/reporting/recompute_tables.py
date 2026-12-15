#!/usr/bin/env python3
"""Reproduction level 1: recompute the result tables of published runs from their unit outputs and compare every
recomputed file with the published one.

Steps:
1. Hash check: with --sums, every file listed in SHA256SUMS ("<sha256>  <path relative to the repository>"); with
   TORS_DATA_DIR set, the data freeze of that data folder (src/dataprep/data_freeze.py check; --published-data for
   the published data folder, which leaves out the collage images, the MET list and the CLO tables).
2. For each --run-root, a copy in DIR/runs/<run id> (checkpoints are linked, not copied; nothing in the run is written),
   in which the steps that turned the units' outputs into the tables run again, as in the training stages:
     collect_main_results.py      main/collected/          (checks the checkpoints' SHA-256)
     summarize_main_results.py      main/summary/
     check_fair_subset_units.py  ablation/fair_subset_batch_status.json   (checks the checkpoints' SHA-256)
     summarize_fair_subset.py     ablation/summary/
     compute_statistics.py       statistics/
   A run published without checkpoints skips the two steps that check them and keeps its published collected
   results and batch report; the report says so.
3. Comparison of every recomputed file with the published one. The run folder in paths is written as <RUN> first;
   in JSON and Markdown records the SHA-256 of the batch report is masked too, because that report holds the absolute
   unit folders. Numbers are compared byte for byte.

The data folder of each run (RUN/data_source.txt, absolute or relative to the repository) and its training behaviour
(RUN/training_behavior.txt) are used, as the analyses do. DIR receives recompute_report.json and recompute_report.md
(every file, every step, the environment); the copies are deleted afterwards unless --keep-copies. Inside the
repository the steps write the same path forms as in the published run; outside it they shorten some paths.
scripts/level1_recompute_tables.sh is the entry point with the published runs as defaults.

Usage:
    [TORS_DATA_DIR=DATA] python src/reporting/recompute_tables.py --run-root RUN [--run-root RUN2 ...] \\
        [--out-dir DIR] [--published-data] [--sums SHA256SUMS] [--keep-copies]

Exit 0: every recomputed file equals the published one; 1: a file differs; 2: a check or a step failed.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import relative_path, sha256, utc_stamp, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

SRC = paths.REPO_ROOT / "src"
NEEDS_CHECKPOINTS = {f"{run_layout.MAIN}/{run_layout.COLLECTED}",
                     f"{run_layout.ABLATION}/{run_layout.FAIR_SUBSET_BATCH_STATUS}"}
MASKS = (re.compile(rb'"batch_report_sha256": "[0-9a-f]{64}"'),)
SAME_PATHS = "identical apart from the run folder in paths"
SAME_PATHS_HASH = "identical apart from the run folder and the batch-report hash"
COPIES = paths.RUNS.name  # <work dir>/runs/<run id>: the copies of the runs, named as in the repository


def steps(c: Path) -> list[tuple[str, list[str]]]:
    """(output, command) of every step, for the run copy c; the output is relative to the copy."""
    py, rep = sys.executable, SRC / "reporting"
    collected = run_layout.main_collected(c)
    batch_status = run_layout.ablation_dir(c) / run_layout.FAIR_SUBSET_BATCH_STATUS
    return [
        (f"{run_layout.MAIN}/{run_layout.COLLECTED}",
         [py, str(rep / "collect_main_results.py"), "--run-root", str(c), "--out-dir", str(collected)]),
        (run_layout.main_summary(Path()).as_posix(),
         [py, str(rep / "summarize_main_results.py"), "--cp", str(collected / run_layout.RESULTS_CP),
          "--cir", str(collected / run_layout.RESULTS_CIR), "--out-dir", str(run_layout.main_summary(c)),
          "--mode", "retrain"]),
        (f"{run_layout.ABLATION}/{run_layout.FAIR_SUBSET_BATCH_STATUS}",
         [py, str(rep / "check_fair_subset_units.py"), "--run-root", str(c),
          "--out-dir", str(c / run_layout.ABLATION)]),
        (run_layout.ablation_summary(Path()).as_posix(),
         [py, str(rep / "summarize_fair_subset.py"), "--run-root", str(c),
          "--batch-report", str(batch_status), "--out-dir", str(run_layout.ablation_summary(c))]),
        (run_layout.STATISTICS,
         [py, str(rep / "compute_statistics.py"), "--run-root", str(c), "--out-dir", str(c / run_layout.STATISTICS)]),
    ]


def files_under(base: Path, output: str) -> list[str]:
    p = base / output
    if p.is_file():
        return [output]
    return sorted(str(x.relative_to(base)) for x in p.rglob("*") if x.is_file()) if p.is_dir() else []


def check_sums(sums: Path) -> list[str]:
    problems, n = [], 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        p = paths.REPO_ROOT / name
        n += 1
        if not p.is_file():
            problems.append(f"missing: {name}")
        elif sha256(p) != digest:
            problems.append(f"changed: {name}")
    listed = relative_path(sums, paths.REPO_ROOT, resolve=True)
    print(f"[HASH] {n - len(problems)} of {n} files listed in {listed} match")
    return problems


def read_setting(run: Path, name: str) -> str:
    p = run / name
    if not p.is_file():
        stop(STEP, f"missing {p}")
    return p.read_text(encoding="utf-8").strip()


def recompute(run: Path, work: Path, log_dir: Path) -> dict:
    if read_setting(run, run_layout.RUN_STATUS) != "PASSED":
        stop(STEP, f"the run is not PASSED: {relative_path(run, paths.REPO_ROOT, resolve=True)}")
    c = work / COPIES / run.name
    skipped = shutil.ignore_patterns("*.pt", run_layout.SUPERSEDED, run_layout.LOGS)
    shutil.copytree(run, c, symlinks=True, ignore=skipped)
    checkpoints = sorted(run.rglob("*.pt"))
    for p in checkpoints:  # read only: the two checking steps hash them
        os.symlink(p, c / p.relative_to(run))
    source = read_setting(run, run_layout.DATA_SOURCE)
    behavior = read_setting(run, run_layout.TRAINING_BEHAVIOR)
    env = dict(os.environ, TORS_DATA_DIR=str(paths.resolve(source)), TORS_TRAINING_BEHAVIOR=behavior)
    done, skipped = [], []
    for output, cmd in steps(c):
        if output in NEEDS_CHECKPOINTS and not checkpoints:
            skipped.append(output)
            continue
        target = c / output
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
        log = log_dir / f"{run.name}_{output.replace('/', '_')}.log"
        with log.open("w", encoding="utf-8") as f:
            p = subprocess.run(cmd, cwd=paths.REPO_ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, text=True)
        if p.returncode:
            stop(STEP, f"{Path(cmd[1]).name} failed for {relative_path(run, paths.REPO_ROOT, resolve=True)} "
                       f"(exit {p.returncode}); see {log}")
        done.append(output)
        print(f"[STEP] {run.name}: {Path(cmd[1]).name} -> {output}")
    # The records hold the folder the run was made in: the official runs were made under reproduction/runs/ of the
    # working repository; a run made with this repository is under runs/. Both forms, absolute or relative to the
    # repository, are written as <RUN>, like the copy's folder.
    made_in = (paths.REPO_ROOT / "reproduction" / paths.RUNS.name / run.name, paths.RUNS / run.name)
    roots = sorted({str(run), str(c), relative_path(run, paths.REPO_ROOT, resolve=True),
                    relative_path(c, paths.REPO_ROOT, resolve=True)}
                   | {str(p) for p in made_in} | {relative_path(p, paths.REPO_ROOT, resolve=True) for p in made_in},
                   key=len, reverse=True)

    def clean(data: bytes, records: bool) -> bytes:
        for r in roots:
            data = data.replace(r.encode("utf-8"), b"<RUN>")
        for m in MASKS if records else ():
            data = m.sub(b"<MASKED>", data)
        return data

    files = {}
    for output in done:
        published, recomputed = set(files_under(run, output)), set(files_under(c, output))
        for name in sorted(published | recomputed):
            if name not in recomputed or name not in published:
                files[name] = "missing in the recomputation" if name not in recomputed else "not in the published run"
                continue
            a, b = (run / name).read_bytes(), (c / name).read_bytes()
            if a == b:
                files[name] = "identical"
            elif clean(a, False) == clean(b, False):
                files[name] = SAME_PATHS
            elif not name.endswith(".csv") and clean(a, True) == clean(b, True):
                files[name] = SAME_PATHS_HASH
            else:
                files[name] = "DIFFERENT"
    same = ("identical", SAME_PATHS, SAME_PATHS_HASH)
    return {"run": relative_path(run, paths.REPO_ROOT, resolve=True), "data_source": source,
            "training_behavior": behavior,
            "checkpoints_linked": len(checkpoints), "steps_run": done,
            "steps_skipped": {s: "the run has no checkpoints in this package; its published file is used"
                              for s in skipped},
            "files": files, "different": sorted(n for n, v in files.items() if v not in same)}


def environment() -> dict:
    import numpy
    cpu = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    out = {"python": platform.python_version(), "numpy": numpy.__version__, "machine": platform.machine(), "cpu": cpu,
           "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES", "")}
    for mod in ("pandas", "scipy"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def recompute_report_md(r: dict) -> str:
    lines = [f"# Result tables recomputed from the unit outputs: {r['verdict']}", "",
             f"Environment: {json.dumps(r['environment'], ensure_ascii=False)}", ""]
    if r["hash_check"]:
        lines += [f"Hash check: {r['hash_check']}", ""]
    for x in r["runs"]:
        n_same = sum(v.startswith("identical") for v in x["files"].values())
        skipped = (f"; skipped: {', '.join(x['steps_skipped'])} (the run has no checkpoints here; its published files "
                   "are used)" if x["steps_skipped"] else "")
        different = f"; different: {', '.join(x['different'])}" if x["different"] else ""
        lines += [f"## {x['run']}", "", f"Steps run: {', '.join(x['steps_run'])}{skipped}",
                  f"{len(x['files'])} files compared: {n_same} identical{different}", "",
                  "| File | Result |", "|---|---|"]
        lines += [f"| {n} | {v} |" for n, v in x["files"].items()] + [""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", action="append", required=True, help="a published run folder (repeatable)")
    ap.add_argument("--out-dir",
                    help="empty or new folder for the copies and the report (default runs/recompute_<UTC>)")
    ap.add_argument("--keep-copies", action="store_true", help="keep the recomputed copies of the runs")
    ap.add_argument("--published-data", action="store_true",
                    help="the data folder is the published one (no collage images, MET list or CLO tables)")
    ap.add_argument("--sums", help="SHA256SUMS of the published files, paths relative to the repository")
    a = ap.parse_args()
    stamp = utc_stamp()
    work = paths.resolve(a.out_dir) if a.out_dir else paths.RUNS / f"recompute_{stamp}"
    if paths.REPO_ROOT not in work.parents:
        print("[NOTE] --out-dir is outside the repository: some recomputed records will show shortened paths")
    if work.exists() and any(work.iterdir()):
        stop(STEP, f"--out-dir is not empty: {work}")
    (work / run_layout.LOGS).mkdir(parents=True, exist_ok=True)
    hash_check = []
    if a.sums:
        problems = check_sums(paths.resolve(a.sums))
        if problems:
            stop(STEP, "published files missing or changed: " + "; ".join(problems[:5]))
        hash_check.append(f"{relative_path(paths.resolve(a.sums), paths.REPO_ROOT, resolve=True)}: all files match")
    if os.environ.get("TORS_DATA_DIR", "").strip():  # the data folder; data_freeze.py reads it and checks it
        cmd = [sys.executable, str(SRC / "dataprep" / "data_freeze.py"), "check"]
        p = subprocess.run(cmd + (["--published-data"] if a.published_data else []), capture_output=True, text=True)
        print(p.stdout.strip() or p.stderr.strip())
        if p.returncode:
            stop(STEP, "the data folder is not the frozen data")
        hash_check.append(p.stdout.strip())
    runs = [recompute(paths.resolve(r), work, work / run_layout.LOGS) for r in a.run_root]
    verdict = "SAME" if not any(x["different"] for x in runs) else "DIFFERENT"
    report = {"verdict": verdict, "environment": environment(), "hash_check": "; ".join(hash_check), "runs": runs}
    write_json(work / "recompute_report.json", report, indent=2)
    (work / "recompute_report.md").write_text(recompute_report_md(report), encoding="utf-8")
    for x in runs:
        n_same = sum(v.startswith("identical") for v in x["files"].values())
        print(f"[RECOMPUTE] {x['run']}: {n_same} of {len(x['files'])} files equal the published ones"
              + (f"; DIFFERENT: {', '.join(x['different'])}" if x["different"] else "")
              + (f"; skipped (no checkpoints): {', '.join(x['steps_skipped'])}" if x["steps_skipped"] else ""))
    if not a.keep_copies:
        shutil.rmtree(work / COPIES, ignore_errors=True)
    print(f"[RECOMPUTE] {verdict}; report {relative_path(work / 'recompute_report.md', paths.REPO_ROOT, resolve=True)}")
    return 0 if verdict == "SAME" else 1


if __name__ == "__main__":
    sys.exit(main())
