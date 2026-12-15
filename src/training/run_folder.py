#!/usr/bin/env python3
"""The records of a run folder, which the shell scripts write and read through this program instead of spelling the
run's file names: the level 3 script, the refresh after judging, the training checks, the analysis stages, the final
report and the shared shell library.

  start    a new run folder: it must not exist yet; writes logs/, started_utc.txt, RUN_STATUS.txt (RUNNING),
           data_source.txt, training_behavior.txt and INDEX.md (what every file of the folder holds)
  resume   a run folder that start made and that did not pass (RUN_STATUS.txt RUNNING or FAILED), to continue it:
           its data folder and training behaviour must be the selected ones; RUN_STATUS.txt becomes RUNNING again (the
           training stages keep every unit that is complete and verified)
  log      prints the path of the log logs/<NAME>.log of the run folder, or of the folder of its analyses (creating
           logs/)
  stamp    writes the UTC time to logs/analyses_started_utc.txt or logs/analyses_finished_utc.txt of the run folder or
           of the folder of its analyses (the final summary reports the duration of the analyses)
  settings for the analyses of a PASSED run: prints its data folder (the physical path of data_source.txt, a relative
           one taken from the repository) and its training behaviour on two lines; stops with exit 2 when the run has
           not passed, a record is missing, or TORS_DATA_DIR or TORS_TRAINING_BEHAVIOR is set to another one
  supersede moves an output folder of the run to _superseded/<NAME>_<STAMP>/, before a refresh writes it again
  records  the code revision at the start of the training stages: git_commit.txt, git_status_start.txt and
           git_remote.txt (the repository URL without credentials), each also printed; creates environment/
  finish   finished_utc.txt, then RUN_STATUS.txt: PASSED when the training stages and their log both ended with exit
           code 0 and the run summary and the results report exist (then also README.txt, where the results are),
           else "FAILED entrypoint_exit=<code> tee_exit=<code>"

Usage:
    TORS_DATA_DIR=DATA TORS_TRAINING_BEHAVIOR=corrected python src/training/run_folder.py start --run-root RUN
    TORS_DATA_DIR=DATA TORS_TRAINING_BEHAVIOR=corrected python src/training/run_folder.py resume --run-root RUN
    python src/training/run_folder.py log --run-root RUN NAME
    python src/training/run_folder.py stamp --run-root RUN analyses_started|analyses_finished
    python src/training/run_folder.py settings --run-root RUN --tag ANALYSES
    python src/training/run_folder.py supersede --run-root RUN --stamp UTC NAME
    python src/training/run_folder.py records --run-root RUN
    python src/training/run_folder.py finish --run-root RUN --exit-codes STAGES TEE

start and resume record TORS_DATA_DIR as it is given (an absolute path, as level3 gives it) and the training
behaviour of TORS_TRAINING_BEHAVIOR (src/common/training_behavior.py).

Exit 0; finish: 1 when the run FAILED; start: 3 when the run folder exists already; resume: 3 when the folder is not
a run that can be continued (nothing is written).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import paths, run_layout, training_behavior  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_text, utc_now, write_lines  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

INDEX_TEXT = """# Run folder

All paths are relative to this folder. RUN_STATUS.txt is RUNNING until the 35 training units finish; use the results
only when it says PASSED.

| Folder or file | Contents |
|---|---|
| RUN_STATUS.txt | RUNNING, PASSED or FAILED |
| data_source.txt | the data folder of the run |
| training_behavior.txt | corrected (the main results) or archived (the published model code, the legacy comparison) |
| started_utc.txt, finished_utc.txt | start and end of the training stages (UTC) |
| logs/full_console.log | the complete console output of the training stages |
| logs/analyses.log and the other logs/ files | the output of the analyses after the training |
| environment/ | Python, CUDA, GPU and the check of the eight feature files |
| frozen_splits/ | the regenerated split and task IDs, identical to data/splits/ |
| git_commit.txt, git_status_start.txt, git_remote.txt | the code revision, the working tree at the start, \
the repository URL |
| main/<variant>_seed<seed>/ | the ten main units: checkpoints, training logs, manifests, evaluation |
| main/collected/, main/summary/ | the main results of all units and their summary |
| ablation/fair_subset_reconstruction/, ablation/fair_subset_cir_scope_audit.json | the rebuilt fair subset and \
its CIR queries |
| ablation/runs/<condition>_seed<seed>/ | the 25 fair-subset units |
| ablation/summary/ | the ablation tables |
| statistics/ | paired tests, Benjamini-Hochberg, confidence intervals, Cohen's dz; the main result tables |
| secondary/ | the secondary analyses of the judge outputs and the data |
| results_report/ | the evidence table of the run |
| reproduction_summary.md, reproduction_summary.json | the summary of the training stages |
| supplementary/, extensions/ | the supplementary and extension analyses, run after PASSED |
| published_run_comparison.txt, published_run_comparison.json | the comparison with the published run |
| ITEMS_STATUS.md, ITEMS_STATUS.json | the status of every reproduction item, with its evidence |
| FINAL_SUMMARY.txt | the final summary shown at the end |
"""

README_TEXT = """The training stages of this run are complete.

Main experiment:
  {run}/main/summary/main_reproduction_summary.csv
  {run}/statistics/table_4_11_cp_main.csv
  {run}/statistics/table_4_12_or_main.csv

Fair-subset ablation:
  {run}/ablation/summary/

Paired tests, Benjamini-Hochberg and effect sizes:
  {run}/statistics/statistical_evidence.md
  {run}/statistics/main_paired_bh_8metrics.csv

Secondary analyses:
  {run}/secondary/secondary_matrix.md

Evidence table of the run:
  {run}/results_report/results_report.md
  {run}/results_report/numeric_comparison.csv
  {run}/results_report/results_report.json
"""


def start_run(run: Path, data_dir: str, behavior: str) -> int:
    if run.exists() or run.is_symlink():
        stop(STEP, f"the run folder exists already; nothing is overwritten: {run}", 3)
    (run / run_layout.LOGS).mkdir(parents=True)
    write_lines(run / run_layout.STARTED_UTC, [utc_now()])
    write_lines(run / run_layout.RUN_STATUS, ["RUNNING"])
    write_lines(run / run_layout.DATA_SOURCE, [data_dir])
    write_lines(run / run_layout.TRAINING_BEHAVIOR, [behavior])
    (run / run_layout.INDEX).write_text(INDEX_TEXT, encoding="utf-8")
    return 0


def resume_run(run: Path, data_dir: str, behavior: str) -> int:
    status = run_layout.run_status(run)
    problems = []
    if not (status == "RUNNING" or status.startswith("FAILED")):
        problems.append(f"RUN_STATUS.txt is {status or 'missing'!r}, not RUNNING or FAILED")
    for name, wanted in ((run_layout.DATA_SOURCE, data_dir), (run_layout.TRAINING_BEHAVIOR, behavior)):
        recorded = read_text(run / name, missing="").strip()
        if recorded != wanted:
            problems.append(f"{name} records {recorded!r}, not {wanted!r}")
    if problems:
        stop(STEP, f"{run} cannot be continued: " + "; ".join(problems), 3)
    write_lines(run / run_layout.RUN_STATUS, ["RUNNING"])
    print(f"[RESUME] {run}: the complete and verified units are kept")
    return 0


def log_path(run: Path, name: str) -> int:
    (run / run_layout.LOGS).mkdir(parents=True, exist_ok=True)
    print(run_layout.logs_dir(run) / f"{name}.log")
    return 0


def write_analyses_time(folder: Path, which: str) -> int:
    name = run_layout.ANALYSES_STARTED_UTC if which == "analyses_started" else run_layout.ANALYSES_FINISHED_UTC
    write_lines(run_layout.logs_dir(folder) / name, [utc_now()])
    return 0


def settings(run: Path, tag: str) -> int:
    """The data folder and training behaviour the analyses of the run use (see the module docstring)."""
    def blocked(message: str) -> int:
        print(f"[{tag} BLOCKED] {message}", file=sys.stderr)
        return 2
    if not run_layout.passed(run):
        return blocked(f"{run}: RUN_STATUS is not PASSED")
    recorded = read_text(run / run_layout.DATA_SOURCE, missing="").strip()
    if not recorded:
        return blocked(f"{run} has no {run_layout.DATA_SOURCE}")
    # a run started here holds an absolute path; a published run holds a path relative to the repository
    repo = Path(os.environ.get("REPO_ROOT") or paths.REPO_ROOT)  # the shell's repository root, as common.sh sets it
    data = Path(recorded) if recorded.startswith("/") else repo / recorded
    if not data.is_dir():
        return blocked(f"the data folder of {run} is missing: {data}")
    data = data.resolve()  # physical paths, so a linked data folder compares equal
    given = os.environ.get("TORS_DATA_DIR", "")
    if given and Path(given).resolve() != data:
        return blocked(f"{run} used {data}, but TORS_DATA_DIR={given}")
    behavior = read_text(run / run_layout.TRAINING_BEHAVIOR, missing="").strip()
    if not behavior:
        return blocked(f"{run} has no {run_layout.TRAINING_BEHAVIOR}")
    given = os.environ.get(training_behavior.ENV, "")
    if given and given != behavior:
        return blocked(f"{run} was trained with {behavior}, but {training_behavior.ENV}={given}")
    print(data)
    print(behavior)
    return 0


def supersede(run: Path, utc: str, name: str) -> int:
    source = run / name
    if source.exists():
        (run / run_layout.SUPERSEDED).mkdir(exist_ok=True)
        source.rename(run / run_layout.SUPERSEDED / f"{name}_{utc}")
        print(f"previous report moved to {run_layout.SUPERSEDED}/{name}_{utc}")
    return 0


def git_records(run: Path) -> int:
    (run / run_layout.ENVIRONMENT).mkdir(parents=True, exist_ok=True)
    remote = paths.git("remote", "get-url", "origin") or "not_available\n"
    for name, text in ((run_layout.GIT_COMMIT, paths.git("rev-parse", "HEAD")),
                       (run_layout.GIT_STATUS_START, paths.git("status", "--short", "--branch")),
                       (run_layout.GIT_REMOTE, re.sub(r"://[^/@]*@", "://", remote))):
        (run / name).write_text(text, encoding="utf-8")
        print(text, end="", flush=True)
    return 0


def finish_run(run: Path, stages: int, tee: int) -> int:
    write_lines(run / run_layout.FINISHED_UTC, [utc_now()])
    complete = ((run / run_layout.REPRODUCTION_SUMMARY_JSON).is_file()
                and (run_layout.results_report_dir(run) / run_layout.RESULTS_REPORT_JSON).is_file())
    if stages == 0 and tee == 0 and complete:
        write_lines(run / run_layout.RUN_STATUS, ["PASSED"])
        (run / run_layout.README).write_text(README_TEXT.format(run=run), encoding="utf-8")
        print(f"[PASSED] the 35 training units are complete: {run}")
        return 0
    write_lines(run / run_layout.RUN_STATUS, [f"FAILED entrypoint_exit={stages} tee_exit={tee}"])
    log = run_layout.logs_dir(run) / "full_console.log"
    print(f"[FAILED] the run did not complete; keep this folder and inspect {log}", file=sys.stderr)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("start", "resume", "log", "stamp", "settings", "supersede", "records", "finish"):
        p = sub.add_parser(name)
        p.add_argument("--run-root", type=Path, required=True, help="the run folder (an absolute path)")
        if name == "log":
            p.add_argument("name", help="the log's name, without .log")
        if name == "stamp":
            p.add_argument("which", choices=["analyses_started", "analyses_finished"])
        if name == "settings":
            p.add_argument("--tag", required=True, help="the word of the BLOCKED messages, e.g. ANALYSES")
        if name == "supersede":
            p.add_argument("--stamp", required=True, help="the UTC time that names the moved folder")
            p.add_argument("name", help="the output folder of the run, e.g. results_report")
        if name == "finish":
            p.add_argument("--exit-codes", type=int, nargs=2, required=True, metavar=("STAGES", "TEE"),
                           help="the exit codes of the training stages and of the tee that logged them")
    args = ap.parse_args()
    if args.command in ("start", "resume"):
        data_dir = os.environ.get("TORS_DATA_DIR", "").strip()
        if not data_dir:
            stop(STEP, "set TORS_DATA_DIR to the data folder", 2)
        command = start_run if args.command == "start" else resume_run
        return command(args.run_root, data_dir, training_behavior.current())
    if args.command == "log":
        return log_path(args.run_root, args.name)
    if args.command == "stamp":
        return write_analyses_time(args.run_root, args.which)
    if args.command == "settings":
        return settings(args.run_root, args.tag)
    if args.command == "supersede":
        return supersede(args.run_root, args.stamp, args.name)
    if args.command == "records":
        return git_records(args.run_root)
    return finish_run(args.run_root, *args.exit_codes)


if __name__ == "__main__":
    sys.exit(main())
