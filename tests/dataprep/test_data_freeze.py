#!/usr/bin/env python3
"""Checks for data_freeze.py and the freeze guards of the later steps (CPU, no model).

The stand-in data folder is a copy of the 200-outfit pilot (runs/dataprep_v1_pilot, steps 0-5 complete) with the
.done markers of scripts/prepare_data.sh; --ids-dir limits the QA to its 200 outfits.

1. qa passes on the complete copy; it fails on copies with a missing description, a TSUB that is not the comfort
   equation (and so a description that does not start with it), a repeated MET record, a missing collage or a CLO
   value changed after the temperatures were computed.
2. freeze writes SHA256SUMS, the manifest, the summary, the activity distribution and the legacy comparison, and
   makes the frozen files read-only; a second freeze is refused; check passes.
3. The guards: judge_score.py, judge_checklist.py, judge_robustness.py run, wos_split.py, encode_context.py and
   level3_full_rebuild.sh refuse a folder without a freeze before loading anything; a frozen folder passes
   judge_score.py's guard; --dry-run and TORS_ALLOW_UNFROZEN=1 go on.
4. A changed or an added file is found by check and stops require; unfreeze restores write permission and
   keeps the old freeze with its reason.
5. The published data (without the collages, the MET list and the CLO tables): not_published names exactly these
   files; check and require pass with --published-data or TORS_PUBLISHED_DATA=1 and name what they left out; the
   default still finds those files removed; the judges' guard ignores the option; a changed or added file of the other
   folders is still found.

The pilot run is not published (scripts/prepare_data.sh --pilot makes it); without it every check is skipped (exit 0,
[SKIP]).

Run: python tests/dataprep/test_data_freeze.py
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "src"
DP = SRC / "dataprep"
sys.path.insert(0, str(SRC))
from common import paths  # noqa: E402
from dataprep import shared as dp  # noqa: E402
TOOL = DP / "data_freeze.py"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import helpers  # noqa: E402
from helpers import NO_DATA_SETTINGS, PILOT, check, finish, pilot_copy, pilot_unusable, run, skip  # noqa: E402

helpers.DETAIL_ON_PASS = False  # the details are command output, shown for a failed check only

def freeze_step(*args, allow: bool = False, published_env: bool = False,
                data: Path | None = None) -> subprocess.CompletedProcess:
    """A command without the calling shell's data-folder and freeze settings; allow sets TORS_ALLOW_UNFROZEN=1,
    published_env TORS_PUBLISHED_DATA=1, data TORS_DATA_DIR (the data folder of data_freeze.py)."""
    env = dict(NO_DATA_SETTINGS)
    if data is not None:
        env["TORS_DATA_DIR"] = str(data)
    if allow:
        env["TORS_ALLOW_UNFROZEN"] = "1"
    if published_env:
        env["TORS_PUBLISHED_DATA"] = "1"
    return run(*args, env=env)


def qa(d: Path) -> subprocess.CompletedProcess:
    return freeze_step(TOOL, "qa", "--ids-dir", d / "ids", data=d)


def edit_json(path: Path, change) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def failed_checks(proc: subprocess.CompletedProcess) -> list[str]:
    return [line[7:].split(":", 1)[0] for line in proc.stdout.splitlines() if line.startswith("[FAIL] ")]


def test_qa(tmp: Path) -> None:
    proc = qa(pilot_copy(tmp / "complete"))
    check("qa: the complete pilot copy passes (19 checks)",
          proc.returncode == 0 and "[QA] PASSED: 19 of 19" in proc.stdout,
          proc.stdout[-600:])

    d = pilot_copy(tmp / "no_description")
    edit_json(d / "describe" / "new_polyvore_outfit_titles.json", lambda x: x.pop(next(iter(x))))
    proc = qa(d)
    check("qa: a missing description fails", proc.returncode == 1 and "descriptions" in failed_checks(proc),
          str(failed_checks(proc)))

    d = pilot_copy(tmp / "wrong_tsub")
    edit_json(d / "temperature" / "valid_temperature.json",
              lambda x: x[0].update(TSUB_target_C=x[0]["TSUB_target_C"] + 1.0))
    failed = failed_checks(qa(d))
    check("qa: a TSUB that is not the comfort equation fails, and the description no longer starts with it",
          "temperature valid" in failed and "description temperature = computed temperature" in failed
          and "step inputs consistent" in failed, str(failed))

    d = pilot_copy(tmp / "repeated_met")
    edit_json(d / "met" / "test_met.json", lambda x: x.append(dict(x[0])))
    failed = failed_checks(qa(d))
    check("qa: a repeated MET record fails", "MET test" in failed, str(failed))

    d = pilot_copy(tmp / "no_collage")
    next((d / "clo" / "collages_train_demo").glob("*.jpg")).unlink()
    failed = failed_checks(qa(d))
    check("qa: a missing collage fails", failed == ["collages"], str(failed))

    d = pilot_copy(tmp / "clo_changed")
    path = d / "clo" / "valid_clo_results.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows[0]["total_clo"] = round(rows[0]["total_clo"] + 0.1, 2)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    failed = failed_checks(qa(d))
    check("qa: a CLO value changed after the temperatures fails",
          "temperature valid" in failed and "step inputs consistent" in failed,
          str(failed))


def freeze_and_check(d: Path, unfrozen: Path) -> None:
    """freeze on a copy of the pilot: its outputs, a second freeze, check on the frozen and on an unfrozen copy."""
    proc = freeze_step(TOOL, "freeze", "--ids-dir", d / "ids", "--legacy-data-dir", PILOT, data=d)
    out = d / "freeze"
    check("freeze: runs", proc.returncode == 0, (proc.stdout + proc.stderr)[-600:])
    manifest = (json.loads((out / "data_freeze_manifest.json").read_text(encoding="utf-8"))
                if proc.returncode == 0 else {})
    listed = [line.split("  ", 1)[1]
              for line in (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines()] if manifest else []
    check("freeze: SHA256SUMS lists the step files with the collages, not the freeze folder",
          manifest.get("files") == len(listed) > 600 and any("/collages_" in n for n in listed)
          and not any(n.startswith("freeze/") for n in listed) and ".done/describe_merge" in listed)
    summary = (out / "data_freeze_summary.md").read_text(encoding="utf-8") if manifest else ""
    check("freeze: the summary has the QA (19 checks passed), the distributions and the top activities",
          "# Data freeze summary" in summary and summary.count("| passed |") == 19
          and "The ten most frequent activities" in summary)
    activities = list(csv.DictReader((out / "activity_distribution.csv").open(encoding="utf-8"))) if manifest else []
    check("freeze: the activity distribution covers the 200 outfits",
          sum(int(r["outfits"]) for r in activities) == 200
          and all(int(r["outfits"]) == sum(int(r[s]) for s in ("train", "valid", "test")) for r in activities))
    legacy = list(csv.DictReader((out / "legacy_comparison.csv").open(encoding="utf-8"))) if manifest else []
    check("freeze: the legacy comparison has every outfit (the pilot against itself: same CLO and TSUB)",
          len(legacy) == 200 and manifest["legacy"]["clo_equal"] == 200
          and manifest["legacy"]["tsub_mean_difference"] == 0.0)
    check("freeze: the frozen files and the freeze outputs are read-only",
          manifest and not os.access(d / "describe" / "new_polyvore_outfit_titles.json", os.W_OK)
          and not os.access(out / "data_freeze_summary.md", os.W_OK))
    proc = freeze_step(TOOL, "freeze", "--ids-dir", d / "ids", data=d)
    check("freeze: a second freeze is refused", proc.returncode == 2)
    proc = freeze_step(TOOL, "check", data=d)
    check("check: the frozen folder is unchanged", proc.returncode == 0 and "unchanged" in proc.stdout,
          proc.stdout[-300:])
    proc = freeze_step(TOOL, "check", data=unfrozen)
    check("check: a folder without a freeze gives exit 2", proc.returncode == 2)


def freeze_guards(tmp: Path, d: Path, unfrozen: Path) -> None:
    """The guards of the later steps, before any model is loaded."""
    judge = paths.JUDGE_CODE / "judge_score.py"
    proc = freeze_step(judge, "--judge", "qwen", data=unfrozen)
    check("judge_score.py refuses a folder without a data freeze",
          proc.returncode != 0 and "data freeze" in proc.stderr,
          proc.stderr[-300:])
    proc = freeze_step(judge, "--judge", "qwen", data=d)
    check("judge_score.py: a frozen folder passes the guard (then stops: no C* in the stand-in)",
          "[FREEZE] judge scoring" in proc.stdout and "C* not found" in proc.stdout + proc.stderr,
          (proc.stdout + proc.stderr)[-300:])
    proc = freeze_step(judge, "--judge", "qwen", "--dry-run", data=unfrozen)
    check("judge_score.py --dry-run skips the guard", "data freeze" not in proc.stdout + proc.stderr,
          proc.stderr[-300:])
    proc = freeze_step(judge, "--judge", "qwen", allow=True, data=unfrozen)
    check("TORS_ALLOW_UNFROZEN=1 goes on with a warning",
          "[WARN]" in proc.stdout and "C* not found" in proc.stdout + proc.stderr,
          (proc.stdout + proc.stderr)[-300:])
    for script, args in (("judge_checklist.py", ("--judge", "qwen", "--phase", "1")),
                         ("judge_robustness.py", ("run", "--judge", "gemma", "--prompt", "P0"))):
        proc = freeze_step(paths.JUDGE_CODE / script, *args, data=unfrozen)
        check(f"{script} refuses a folder without a data freeze", proc.returncode != 0 and "data freeze" in proc.stderr,
              proc.stderr[-300:])
    proc = freeze_step(DP / "wos_split.py", "--descriptions", unfrozen / "describe" / "new_polyvore_outfit_titles.json",
               "--out-dir", tmp / "wos_out")
    check("wos_split.py refuses a folder without a data freeze", proc.returncode != 0 and "data freeze" in proc.stderr
          and not (tmp / "wos_out").exists(), proc.stderr[-300:])
    proc = freeze_step(DP / "encode_context.py", "--ablation-json",
                       unfrozen / "wos" / "new_polyvore_outfit_titles_with_ablation.json",
                       "--out-dir", tmp / "features_out")
    check("encode_context.py refuses a folder without a data freeze",
          proc.returncode != 0 and "data freeze" in proc.stderr
          and not (tmp / "features_out").exists(), proc.stderr[-300:])
    proc = freeze_step("bash", REPO / "scripts" / "level3_full_rebuild.sh", "--no-optional-downloads",
                       "--out-dir", tmp / "runs_out", data=unfrozen)
    check("level3_full_rebuild.sh --data-dir refuses a folder without a data freeze (exit 3, no run folder)",
          proc.returncode == 3 and "data freeze" in proc.stderr and not (tmp / "runs_out").exists(),
          (proc.stdout + proc.stderr)[-300:])


def changes_after_freeze(d: Path) -> None:
    """A frozen file changed or a file added after the freeze, then unfreeze."""
    target = d / "describe" / "new_polyvore_outfit_titles.json"
    target.chmod(0o644)
    edit_json(target, lambda x: x.update({next(iter(x)): {"title": "changed"}}))
    proc = freeze_step(TOOL, "check", data=d)
    check("check: a changed frozen file is found", proc.returncode == 1 and "changed" in proc.stdout,
          proc.stdout[-300:])
    proc = freeze_step(TOOL, "require", "--what", "test", data=d)
    check("require: a changed frozen file stops the later step (exit 3)", proc.returncode == 3,
          (proc.stdout + proc.stderr)[-300:])
    (d / "describe" / "extra.json").write_text("{}", encoding="utf-8")
    proc = freeze_step(TOOL, "check", data=d)
    check("check: an added file is found", proc.returncode == 1 and "added" in proc.stdout, proc.stdout[-300:])
    proc = freeze_step(TOOL, "unfreeze", "--reason", "test", data=d)
    revoked = sorted(d.glob("freeze_revoked_*"))
    check("unfreeze: write permission back, the old freeze kept with its reason",
          proc.returncode == 0 and not (d / "freeze").exists() and len(revoked) == 1
          and (revoked[0] / "REVOKED.txt").read_text(encoding="utf-8").strip().endswith("test")
          and os.access(d / "describe" / "descriptions_valid.json", os.W_OK))
    proc = freeze_step(TOOL, "check", data=d)
    check("check after unfreeze: not frozen (exit 2)", proc.returncode == 2)


def test_freeze_and_guards(tmp: Path) -> None:
    d = pilot_copy(tmp / "frozen")
    unfrozen = pilot_copy(tmp / "unfrozen")
    freeze_and_check(d, unfrozen)
    freeze_guards(tmp, d, unfrozen)
    changes_after_freeze(d)


def test_published_data(tmp: Path) -> None:
    """The published data has no collages, MET list or CLO tables: --published-data (or TORS_PUBLISHED_DATA=1)
    checks every other file."""
    names = {"clo/collages_valid_demo/1.jpg": True, "describe/collages_test/2.jpg": True,
             "met_list/met_candidates_full.json": True, "clo_reference/ensemble_clo.json": True,
             "clo/valid_clo_results.jsonl": False, "met/valid_met.json": False,
             "describe/new_polyvore_outfit_titles.json": False}
    check("published data: not_published names the collage images, met_list/ and clo_reference/, nothing else",
          {n: dp.not_published(n) for n in names} == names)
    d = pilot_copy(tmp / "frozen_public")
    proc = freeze_step(TOOL, "freeze", "--ids-dir", d / "ids", "--legacy-data-dir", PILOT, data=d)
    check("published data: the stand-in is frozen", proc.returncode == 0, (proc.stdout + proc.stderr)[-300:])
    names = [line.split("  ", 1)[1]
             for line in (d / "freeze" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()]
    left_out = [n for n in names if dp.not_published(n)]
    images = [n for n in left_out if n.endswith(".jpg") and "/collages_" in n]
    check("published data: the stand-in has collage images and a MET list to leave out",
          images and any(n.startswith("met_list/") for n in left_out), f"{len(images)} images, {len(left_out)} files")
    proc = freeze_step(TOOL, "check", "--published-data", data=d)
    check("published data: with every file still there, it passes and names what it left out",
          proc.returncode == 0
          and f"{len(names) - len(left_out):,} files unchanged ({len(images):,} collage images and "
              f"{len(left_out) - len(images)} files of the MET list and the CLO tables not checked" in proc.stdout,
          proc.stdout[-300:])
    for n in left_out:
        (d / n).unlink()
    proc = freeze_step(TOOL, "check", data=d)
    check("published data: the default check finds the removed files (exit 1)",
          proc.returncode == 1 and f"{len(left_out)} frozen files removed" in proc.stdout, proc.stdout[-300:])
    proc = freeze_step(TOOL, "check", "--published-data", data=d)
    check("published data: --published-data passes on the folder without them", proc.returncode == 0,
          proc.stdout[-300:])
    proc = freeze_step(TOOL, "require", "--what", "test", published_env=True, data=d)
    check("published data: require passes with TORS_PUBLISHED_DATA=1 (level3_full_rebuild.sh)",
          proc.returncode == 0, (proc.stdout + proc.stderr)[-300:])
    proc = freeze_step(TOOL, "require", "--what", "test", data=d)
    check("published data: require without the option stops (exit 3)", proc.returncode == 3,
          (proc.stdout + proc.stderr)[-300:])
    judge = paths.JUDGE_CODE / "judge_score.py"
    proc = freeze_step(judge, "--judge", "qwen", published_env=True, data=d)
    check("published data: the judges still need every file (their guard ignores the option)",
          proc.returncode != 0 and "frozen files removed" in proc.stderr, (proc.stdout + proc.stderr)[-300:])
    target = d / "describe" / "new_polyvore_outfit_titles.json"
    target.chmod(0o644)
    edit_json(target, lambda x: x.update({next(iter(x)): {"title": "changed"}}))
    (d / "describe" / "extra.json").write_text("{}", encoding="utf-8")
    proc = freeze_step(TOOL, "check", "--published-data", data=d)
    check("published data: a changed and an added text file are still found (exit 1)",
          proc.returncode == 1 and "changed" in proc.stdout and "added" in proc.stdout, proc.stdout[-300:])


def main() -> int:
    reason = pilot_unusable()
    if reason:
        skip(f"every check: the stand-in is the 200-outfit pilot run, and {reason}")
        return 0
    tmp = Path(tempfile.mkdtemp(prefix="data_freeze_"))
    try:
        test_qa(tmp)
        test_freeze_and_guards(tmp)
        test_published_data(tmp)
    finally:
        for p in tmp.rglob("*"):  # the frozen copies are read-only
            if p.is_file():
                p.chmod(0o644)
        shutil.rmtree(tmp, ignore_errors=True)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
