#!/usr/bin/env python3
"""The steps of the data preparation (scripts/prepare_data.sh runs them in order): the command of each step, the
folders of the data folder it reads and writes, its marker DATA/.done/<step> (for clo_reference, freeze, wos and
features their manifest instead) and its duration in DATA/timings.tsv,
so the entry script spells none of them. DATA is TORS_DATA_DIR, used as written, from the repository root, as the
programs record it in their manifests.

  list   prints the steps in order: every step; with --clo-only the CLO steps; with --pilot the steps before the
         freeze; with --pilot --check the inputs and prompts only; without clo_reference when --clo-reference-dir
         gives the tables
  start  creates DATA/.done/ and DATA/timings.tsv; for a pilot, also the fixed sample of 200 outfits in DATA/ids/
         (97 train, 17 valid, 86 test, seed 42), written once so that every step uses the same outfits
  run    one step, skipped when its marker (or manifest) exists (a step started again continues from its own output).
         The steps:
           met_list           the MET candidate list (PyPDF2 in the tools environment, TOOLS_PYTHON)
           clo_reference      the CLO tables of the formal data (clo_reference.py --rp-value Icl
                              --zhao-garment-value measured --disambiguate)
           clo_<split>        CLO; clo_check_<split>: every selected outfit has a CLO value
           clo_outliers_<split> the CLO outlier correction; an interrupted one starts again from its backup (.bak),
                              so the correction is never applied twice
           met_<split>, temperature, describe_<split>, describe_merge
           freeze             the QA and the freeze (data_freeze.py freeze); stops when the QA fails
           wos                the factor split (Qwen3-VL-32B-Instruct); features: the context features (FashionCLIP)
           check_clo_<split>, check_met_<split>   a pilot without a model: inputs and prompts only (not marked)
         Exit status: the step's.

--ids-dir DIR: the outfits of DIR/{train,valid,test}.txt (a sample: --partial for the temperatures and the
merge); --clo-reference-dir: CLO tables given instead of DATA/clo_reference.

Usage:
    python src/dataprep/steps.py list [--pilot [--check] | --clo-only] [--clo-reference-dir DIR]
    TORS_DATA_DIR=DATA python src/dataprep/steps.py start [--pilot]
    TORS_DATA_DIR=DATA python src/dataprep/steps.py run STEP [--ids-dir DIR] [--clo-reference-dir DIR]
        [--legacy-data-dir DIR]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_jsonl, read_text, utc_now, utc_stamp  # noqa: E402
from dataprep import shared as dp  # noqa: E402

DONE = ".done"  # the markers of the finished steps, in the data folder
TIMINGS = "timings.tsv"
TIMINGS_HEADER = "step\tseconds\tfinished_utc\n"
IDS = "ids"  # the pilot's sample, in the data folder
PILOT_SIZES = {"train": 97, "valid": 17, "test": 86}
SPLITS = dp.SPLITS
DATAPREP = "src/dataprep"  # the programs, as the manifests record them (run from the repository root)
CHECK = "check"  # the inputs and prompts of a pilot without a model, in the data folder
STEP = Path(__file__).stem  # the program's name in its stop messages
# the steps without a marker: their manifest shows that they finished. A marker of the freeze or a later step would be
# a file the frozen .done/ does not list, and data folders made before have no marker of the CLO reference table
FINISHED_BY_MANIFEST = {
    paths.CLO_REFERENCE_FOLDER: (paths.CLO_REFERENCE_FOLDER, dp.manifest_name(paths.CLO_REFERENCE_FOLDER)),  # same name
    "freeze": (dp.FREEZE_DIR, dp.FREEZE_MANIFEST),
    "wos": (paths.WOS_FOLDER, dp.manifest_name("wos_split")),
    "features": (paths.CONTEXT_FEATURES_FOLDER, dp.manifest_name("encode_context")),
}


class Prep:
    """The data folder and the options of one invocation."""

    def __init__(self, args: argparse.Namespace):
        self.data = os.environ.get("TORS_DATA_DIR", "").strip()  # as written: the manifests record it
        if not self.data:
            stop(STEP, "set TORS_DATA_DIR to the data folder")
        self.root = paths.REPO_ROOT / self.data
        self.ids = getattr(args, "ids_dir", None)
        self.reference = getattr(args, "clo_reference_dir", None) or self.folder(paths.CLO_REFERENCE_FOLDER)
        self.legacy = getattr(args, "legacy_data_dir", None)

    def folder(self, name: str) -> str:
        return f"{self.data}/{name}"

    def ids_args(self, split: str) -> list[str]:
        return ["--ids", f"{self.ids}/{split}.txt"] if self.ids else []

    def sample_flag(self) -> list[str]:
        return ["--partial"] if self.ids else []  # a sample is not a complete split


def program(name: str, *args: str) -> list[str]:
    return [sys.executable, f"{DATAPREP}/{name}.py", *args]


def clo_complete(prep: Prep, split: str) -> int:
    """Every selected outfit has a CLO value before the outliers are computed."""
    ids_file = f"{prep.ids}/{split}.txt" if prep.ids else None
    records = dp.select_records(dp.load_split(split), None, ids_file, 42)
    results = paths.REPO_ROOT / prep.folder(paths.CLO_FOLDER) / f"{split}{paths.CLO_RESULTS_SUFFIX}"
    done = {str(r.get("set_id")) for r in read_jsonl(results, missing=[], partial=True)}
    missing = [str(r["set_id"]) for r in records if str(r["set_id"]) not in done]
    if missing:
        print(f"[STOP] CLO {split}: {len(missing)} outfits still without a value after all rounds "
              f"(first: {missing[:5]}); check the raw log clo_{split}_raw.jsonl before continuing", file=sys.stderr)
        return 1
    print(f"[CHECK] CLO {split}: all {len(records)} outfits have a value")
    return 0


def restore_clo_backup(prep: Prep, split: str) -> None:
    """Before the outlier correction: an interrupted one starts again from the backup made before it."""
    clo = paths.REPO_ROOT / prep.folder(paths.CLO_FOLDER)
    results = clo / f"{split}{paths.CLO_RESULTS_SUFFIX}"
    backup = dp.clo_backup(results)
    if backup.is_file():
        shown = f"{prep.folder(paths.CLO_FOLDER)}/{results.name}"
        print(f"[RESUME] clo_outliers_{split} was interrupted; restoring {shown} from its backup")
        shutil.copy2(backup, results)
        raw = dp.clo_outlier_raw(clo, split)
        if raw.is_file():
            raw.rename(raw.with_name(f"{raw.name}.interrupted_{utc_stamp()}"))


def step_command(step: str, prep: Prep) -> list[str] | None:
    """The command of a step (None for the CLO check, done here); the freeze reads TORS_DATA_DIR."""
    head, _, tail = step.rpartition("_")
    kind, split = (head, tail) if tail in SPLITS else (step, "")
    reference = ["--clo-reference-dir", prep.reference]
    candidates = f"{prep.folder(paths.MET_LIST_FOLDER)}/{paths.MET_CANDIDATES_FILE}"
    temperature = ["--temperature-dir", prep.folder(paths.TEMPERATURE_FOLDER)]
    # PyPDF2 3.0.1 for the MET list, in the tools environment that scripts/download.sh also uses (same default)
    tools = os.environ.get("TOOLS_PYTHON") or "_external/tools-venv/bin/python"
    table = {
        paths.MET_LIST_FOLDER: [tools, f"{DATAPREP}/met_list.py", "--out-dir", prep.folder(paths.MET_LIST_FOLDER)],
        # clo_reference.py writes the folder of its name
        paths.CLO_REFERENCE_FOLDER: program(paths.CLO_REFERENCE_FOLDER, "--rp-value", "Icl", "--zhao-garment-value",
                                            "measured", "--disambiguate", "--out-dir",
                                            prep.folder(paths.CLO_REFERENCE_FOLDER)),
        "clo": program("clo_estimate", "--split", split, *prep.ids_args(split), "--out-dir",
                       prep.folder(paths.CLO_FOLDER), *reference),
        "clo_check": None,
        "clo_outliers": program("clo_outliers", "--split", split, "--out-dir", prep.folder(paths.CLO_FOLDER),
                                *reference),
        "met": program("met_select", "--split", split, *prep.ids_args(split), "--out-dir",
                       prep.folder(paths.MET_FOLDER), "--candidates", candidates),
        "temperature": program("temperature", "--clo-dir", prep.folder(paths.CLO_FOLDER), "--met-dir",
                               prep.folder(paths.MET_FOLDER), "--out-dir", prep.folder(paths.TEMPERATURE_FOLDER),
                               *prep.sample_flag()),
        "describe": program("describe", "--split", split, *prep.ids_args(split), *temperature, "--out-dir",
                            prep.folder(paths.DESCRIBE_FOLDER)),
        "describe_merge": program("describe", "--merge", *temperature, "--out-dir", prep.folder(paths.DESCRIBE_FOLDER),
                                  *prep.sample_flag()),
        "freeze": program("data_freeze", "freeze", *(["--ids-dir", prep.ids] if prep.ids else []),
                          *(["--legacy-data-dir", prep.legacy] if prep.legacy else [])),
        "wos": program("wos_split", "--descriptions", f"{prep.folder(paths.DESCRIBE_FOLDER)}/{paths.GENERATED_FILE}",
                       "--out-dir", prep.folder(paths.WOS_FOLDER)),
        "features": program("encode_context", "--ablation-json",
                            f"{prep.folder(paths.WOS_FOLDER)}/{paths.ABLATION_FILE}", "--device", "cuda", "--out-dir",
                            prep.folder(paths.CONTEXT_FEATURES_FOLDER)),
        "check_clo": program("clo_estimate", "--split", split, *prep.ids_args(split), "--out-dir",
                             f"{prep.folder(CHECK)}/{paths.CLO_FOLDER}", *reference, "--dry-run", "--dry-run-n", "2"),
        "check_met": program("met_select", "--split", split, *prep.ids_args(split), "--out-dir",
                             f"{prep.folder(CHECK)}/{paths.MET_FOLDER}", "--candidates", candidates, "--dry-run"),
    }
    if kind not in table:
        stop(STEP, f"unknown step: {step}")
    return table[kind]


def step_list(args: argparse.Namespace) -> list[str]:
    """The steps in order (see the module docstring)."""
    first = [] if args.clo_only else [paths.MET_LIST_FOLDER]
    first += [] if args.clo_reference_dir else [paths.CLO_REFERENCE_FOLDER]
    if args.check:
        return first + [f"check_{kind}_{s}" for s in SPLITS for kind in ("clo", "met")]
    per_split = ("clo", "clo_check", "clo_outliers") + (() if args.clo_only else ("met",))
    steps = first + [f"{kind}_{s}" for s in SPLITS for kind in per_split]
    if args.clo_only:
        return steps
    steps += ["temperature", *(f"describe_{s}" for s in SPLITS), "describe_merge"]
    return steps if args.pilot else steps + ["freeze", "wos", "features"]


def prepare_step(step: str, prep: Prep) -> int:
    marker = prep.root / DONE / step
    timed = not step.startswith("check_")
    marked = timed and step not in FINISHED_BY_MANIFEST
    if marked and marker.is_file():
        print(f"[SKIP] {step} (done {read_text(marker).strip()})")
        return 0
    if step in FINISHED_BY_MANIFEST and prep.root.joinpath(*FINISHED_BY_MANIFEST[step]).is_file():
        print(f"[SKIP] {step} (done: {'/'.join(FINISHED_BY_MANIFEST[step])})")
        return 0
    cmd = step_command(step, prep)
    start = time.time()
    print(f"[{utc_now()}] START {step}")
    if step.startswith("clo_outliers_"):
        restore_clo_backup(prep, step.rpartition("_")[2])
    if cmd is None:
        code = clo_complete(prep, step.rpartition("_")[2])
    else:
        code = subprocess.run(cmd, cwd=paths.REPO_ROOT, check=False).returncode
    if code:
        return code
    seconds = int(time.time() - start)
    if timed:
        with open(prep.root / TIMINGS, "a", encoding="utf-8") as f:
            f.write(f"{step}\t{seconds}\t{utc_now()}\n")
    if marked:
        marker.write_text(utc_now() + "\n", encoding="utf-8")
    print(f"[{utc_now()}] DONE  {step} ({seconds} s)")
    return 0


def start_folder(prep: Prep, pilot: bool) -> int:
    (prep.root / DONE).mkdir(parents=True, exist_ok=True)
    timings = prep.root / TIMINGS
    if not timings.is_file():
        timings.write_text(TIMINGS_HEADER, encoding="utf-8")
    if pilot:
        (prep.root / IDS).mkdir(exist_ok=True)
        for split, n in PILOT_SIZES.items():
            path = prep.root / IDS / f"{split}.txt"
            if path.exists():
                continue
            records = dp.select_records(dp.load_split(split), limit=n, seed=42)
            path.write_text("\n".join(str(r["set_id"]) for r in records) + "\n", encoding="utf-8")
            print(f"[PILOT] {split}: {len(records)} outfits -> {prep.folder(IDS)}/{split}.txt")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "start", "run"):
        p = sub.add_parser(name)
        if name == "run":
            p.add_argument("step")
        if name in ("list", "start"):
            p.add_argument("--pilot", action="store_true", help="the 200-outfit sample in DATA/ids/")
        if name == "list":
            p.add_argument("--check", action="store_true", help="a pilot without a model")
            p.add_argument("--clo-only", action="store_true", help="the CLO steps only")
        if name in ("list", "run"):
            p.add_argument("--clo-reference-dir", default=None,
                           help="CLO tables (default: the ones built in the data folder)")
        if name == "run":
            p.add_argument("--ids-dir", default=None, help="the outfits of DIR/{train,valid,test}.txt")
            p.add_argument("--legacy-data-dir", default=None,
                           help="for the freeze: a data folder made with the thesis's CLO tables (legacy comparison)")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # the lines come before the output of the step's program
    if args.command == "list":
        print("\n".join(step_list(args)))
        return 0
    prep = Prep(args)
    return start_folder(prep, args.pilot) if args.command == "start" else prepare_step(args.step, prep)


if __name__ == "__main__":
    sys.exit(main())
