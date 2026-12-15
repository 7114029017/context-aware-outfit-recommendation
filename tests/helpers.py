"""Helpers shared by the test scripts: reporting the checks, running commands, finding the run to read and building
stand-in folders.

A test script under tests/<area>/ imports them with

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from helpers import check, finish

calls check() once per checked property, skip() for checks that need something this machine lacks, and ends with
sys.exit(finish()): exit status 0 when every check passed, else 1.
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
FAILURES: list[str] = []
# Whether a passed check prints its detail. A test script whose details are command output, there to explain a
# failure, sets it to False.
DETAIL_ON_PASS = True
# The settings of the calling shell that point a command at a data folder or past its freeze guard; the freeze tests
# remove them (run(..., env=NO_DATA_SETTINGS)).
NO_DATA_SETTINGS = {"TORS_DATA_DIR": None, "TORS_ALLOW_UNFROZEN": None, "TORS_PUBLISHED_DATA": None}
# The 200-outfit pilot data folder (scripts/prepare_data.sh --pilot; not published) and the .done markers that
# scripts/prepare_data.sh writes for its steps before the freeze; pilot_copy() writes them into a copy without .done/.
PILOT = REPO / "runs" / "dataprep_v1_pilot"
PILOT_MARKERS = ["met_list",
                 *(f"{p}_{s}" for s in ("train", "valid", "test") for p in ("clo", "clo_check", "clo_outliers", "met")),
                 "temperature", "describe_train", "describe_valid", "describe_test", "describe_merge"]


def check(name: str, ok: bool, detail: str = "") -> bool:
    """Print "[PASS] name" or "[FAIL] name", followed by "  (detail)" when there is a detail (after a passed check only
    while DETAIL_ON_PASS is true), and remember a failure."""
    shown = f"  ({detail})" if detail and (DETAIL_ON_PASS or not ok) else ""
    print(("[PASS] " if ok else "[FAIL] ") + name + shown)
    if not ok:
        FAILURES.append(name)
    return bool(ok)


def skip(reason: str) -> None:
    """Print "[SKIP] reason" for checks that cannot run here."""
    print("[SKIP] " + reason)


def catch_stop(call: Callable[[], object]) -> tuple[object, str | None]:
    """Call call() with stderr captured: (its result, None), or (None, the message) when it stops (common.cli.stop
    prints the message to stderr, then raises SystemExit)."""
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            return call(), None
    except SystemExit:
        return None, err.getvalue().strip()


def finish() -> int:
    """Print the result line and return the exit status: 0 when every check passed, else 1."""
    print("\nALL PASSED" if not FAILURES else f"\n{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
    return 1 if FAILURES else 0


def run_checks(*tests: Callable[[], object]) -> int:
    """Call each test function in order, then finish(): the main of a test script without other steps."""
    for test in tests:
        test()
    return finish()


def run(*args, env: dict[str, str | None] | None = None, timeout: float | None = None) -> subprocess.CompletedProcess:
    """Run a command in the repository folder and capture its output as text. The arguments may be paths; unless the
    first one is "bash", this Python runs them (a script, or -c with code). env changes the inherited environment: a
    value sets the variable, None removes it."""
    command = [str(a) for a in args]
    if command[0] != "bash":
        command.insert(0, sys.executable)
    environment = dict(os.environ)
    for key, value in (env or {}).items():
        if value is None:
            environment.pop(key, None)
        else:
            environment[key] = value
    return subprocess.run(command, capture_output=True, text=True, env=environment, cwd=REPO, timeout=timeout)


def find_run(accept: Callable[[Path], bool]) -> Path | None:
    """The run a test reads: TORS_TEST_RUN when it is set (None when accept() refuses it), else the newest runs/full_*
    folder that accept() takes (None when there is none)."""
    if os.environ.get("TORS_TEST_RUN"):
        run_root = Path(os.environ["TORS_TEST_RUN"]).resolve()
        return run_root if accept(run_root) else None
    runs = sorted(p for p in (REPO / "runs").glob("full_*") if accept(p))
    return runs[-1].resolve() if runs else None


def stand_in(source: Path, root: Path, names: Iterable[str]) -> Path:
    """A stand-in folder: root with links to those of the files and folders names (paths relative to source) that
    exist in source. Returns root."""
    for name in names:
        if (source / name).exists():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).symlink_to(source / name)
    return root


def polyvore_settings(tmp: Path) -> dict[str, str]:
    """The setting that gives a data-preparation step a Polyvore folder on a machine without the Polyvore download:
    every manifest records that folder (dataprep/shared.py, write_manifest), so even a step that reads nothing from it
    stops without one. {POLYVORE_ROOT: an empty folder in tmp} when no folder is set (paths.known_polyvore_root), else
    {}; for run(..., env=...) or os.environ."""
    from common import paths
    if paths.known_polyvore_root() is not None:
        return {}
    folder = tmp / "polyvore_stand_in"
    folder.mkdir(exist_ok=True)
    return {paths.POLYVORE_ENV: str(folder)}


def pilot_unusable() -> str | None:
    """Why the pilot cannot be the stand-in on this machine, or None. It is not published (scripts/prepare_data.sh
    --pilot makes it), and a pilot made with the thesis's CLO tables (without its own clo_reference/) is checked
    against those tables, which are not distributed."""
    from common import paths
    if not PILOT.is_dir():
        return f"the pilot folder is not here: {PILOT} (scripts/prepare_data.sh --pilot)"
    own_tables = (PILOT / paths.CLO_REFERENCE_FOLDER).is_dir()
    if not own_tables and not (paths.THESIS_CLO_TABLES / paths.ENSEMBLE_CLO).is_file():
        return (f"the pilot folder {PILOT} was made with the thesis's CLO tables, which are not in "
                "data/references/clo/ (not distributed)")
    return None


def pilot_copy(dest: Path) -> Path:
    """A copy of the pilot data folder at dest without its freeze, with the .done markers of steps 0-5. Returns dest."""
    shutil.copytree(PILOT, dest, ignore=shutil.ignore_patterns(".done", "freeze*"))
    (dest / ".done").mkdir()
    for marker in PILOT_MARKERS:
        (dest / ".done" / marker).write_text("2000-01-01T00:00:00Z\n", encoding="utf-8")
    return dest
