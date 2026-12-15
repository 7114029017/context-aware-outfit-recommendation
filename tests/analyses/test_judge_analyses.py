#!/usr/bin/env python3
"""Checks that the analyses of the LLM-judge outputs and the human audit read the data folder (CPU).

The analyses: src/analyses/supplementary/judge_audit_analyses.py, secondary/judge_agreement.py (the judge and
provenance modules), secondary/human_audit_recompute.py, secondary/preflight.py and supplementary/checklist_coverage.py.
Their paths come from
src/common/judge_paths.py. Stand-in data folders in a temporary folder link to the judge outputs and the human audit of
the data folder TORS_DATA_DIR: complete, without the robustness runs and the audit, and empty. The run whose outputs are
compared is TORS_TEST_RUN, else the newest runs/full_* folder trained on that data folder; without one those comparisons
are skipped.

1. judge_paths: <data-dir>/judge and <data-dir>/human_audit; without a data folder nothing is available. paths.py
   (imported by the training scripts) names no judge output.
2. judge_audit_analyses.py: on the complete stand-in the statistics equal the run's
   (supplementary/judge_audit_analyses), and the Table 4-7 intersections order tied scores by outfit number, equal a
   direct computation and lie inside the range over all tie orders; the code scan finds no judge term in the files run
   by the 35 units; on the empty stand-in it reports SKIPPED and writes only the code scan.
3. judge_agreement.py and human_audit_recompute.py: complete -> judge, sampling, generation and human audit exact,
   T21, bottom-p and T30 equal
   the run's (secondary/), bottom-p equal to the direct computation, thesis Table 4-7 compared; without the
   robustness runs and the audit -> judge partial, sampling and human audit skipped; empty -> all four skipped.
4. Robustness summary: outfits whose repeat was never parsed (empty abs_diff) are left out; with none parsed the
   statistics are empty and the Table 4-8 rows are still written.
5. secondary/preflight.py: complete -> judge and human audit ready, read from the stand-in, judgments expected from
   the checklists; empty -> not ready.
6. checklist_coverage.py (only when the Nomic model is downloaded, scripts/download.sh --with-nomic): the complete
   stand-in gives the run's coverage tables; empty -> SKIPPED, nothing written.
7. src/analyses/secondary/check_matrix.py --self-test.
Without TORS_DATA_DIR, or when its judge outputs, robustness runs or human audit are missing, every check is skipped.

Run: python tests/analyses/test_judge_analyses.py
"""
from __future__ import annotations

import csv
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))
from common import judge_paths  # noqa: E402
from common import run_layout  # noqa: E402
from common import paths  # noqa: E402
from common import tie_order  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, str(REPO / "tests"))
import helpers  # noqa: E402
from helpers import check, find_run, finish, run, skip, stand_in  # noqa: E402

helpers.DETAIL_ON_PASS = False  # the details are command output, shown for a failed check only

SOURCE = paths.data_dir()
CHECKS = SRC / "analyses" / "supplementary" / "judge_audit_analyses.py"
COVERAGE = SRC / "analyses" / "supplementary" / "checklist_coverage.py"
PREFLIGHT = SRC / "analyses" / "secondary" / "preflight.py"
CHECK_MATRIX = SRC / "analyses" / "secondary" / "check_matrix.py"
SAME_STATISTICS = ("judge_score_diagnostics.csv", "judge_score_histogram.csv", "judge_quantile_confusion.csv",
                   "item_disagreement.csv", "audit_score_metrics.csv", "audit_sample_scores.csv",
                   "bottom_p_tie_orders.csv", "bottom_p_curve_tie_range.csv", "bottom_p_sensitivity_band.csv")
SAME_SECONDARY = ("judge_agreement/threshold_agreement.csv",
                  "judge_agreement/bottom_p_overlap.csv",
                  "human_audit_recompute/model_human_score_metrics.csv",
                  "human_audit_recompute/audit_coverage.csv")
SAME_COVERAGE = ("coverage_vs_tau.csv", "best_matches.csv", "category_distribution.csv")
TABLE_4_7_THESIS = [668, 1323, 2833]
TMP = Path(tempfile.mkdtemp(prefix="judge_analyses_"))


def run_on(data: Path | None, *args) -> subprocess.CompletedProcess:
    """A command with TORS_DATA_DIR set to the folder data, or without TORS_DATA_DIR (data None)."""
    return run(*args, env={"TORS_DATA_DIR": None if data is None else str(data)})


def trained_on_source(run_root: Path) -> bool:
    """A run folder (with RUN_STATUS.txt) whose data_source.txt names SOURCE."""
    recorded = run_root / "data_source.txt"
    if not (run_root / "RUN_STATUS.txt").is_file() or not recorded.is_file():
        return False
    path = Path(recorded.read_text(encoding="utf-8").strip())
    path = path if path.is_absolute() else REPO / path
    return path.is_dir() and path.resolve() == SOURCE.resolve()


RUN = None


def data_stand_in(name: str, judge: bool = True, robustness: bool = True, audit: bool = True) -> Path:
    """A stand-in data folder TMP/name: links to the four context feature files of SOURCE (needed by the analyses'
    shared module) and, as asked, to its judge outputs and its human audit."""
    names = [f"features/{n}" for n in paths.CONTEXT_FEATURE_FILES]
    if judge:
        names += [f.relative_to(SOURCE).as_posix() for folder in judge_paths.judge_folders().values()
                  for f in sorted(folder.iterdir()) if robustness or "robustness" not in f.name]
    if audit:
        names += [f.relative_to(SOURCE).as_posix() for f in sorted(judge_paths.human_audit_dir().iterdir())]
    root = stand_in(SOURCE, TMP / name, names)
    if judge and robustness:
        shutil.copyfile(judge_paths.robustness_sample(), root / judge_paths.robustness_sample().relative_to(SOURCE))
    return root


def bottom_set_id() -> list[int]:
    """Table 4-7 intersections of the formal scores with tied scores ordered by outfit number."""
    scores = {j: {str(r["id"]): float(r["score"]) for r in map(json.loads, filter(str.strip,
              judge_paths.score_files()[j].read_text(encoding="utf-8").splitlines())) if r.get("score") is not None}
              for j in ("qwen", "gemma")}
    ids = sorted(set(scores["qwen"]) & set(scores["gemma"]))
    xa, xb = (np.array([scores[j][i] for i in ids]) for j in ("qwen", "gemma"))
    out = []
    for p in (0.05, 0.10, 0.20):
        k = int(np.ceil(len(ids) * p))
        out.append(int(np.intersect1d(tie_order.by_set_id(xa, ids)[:k], tie_order.by_set_id(xb, ids)[:k]).size))
    return out


def secondary_modules(out: Path, data: Path) -> dict:
    """The judge (200 bootstrap draws), human-audit and provenance modules of the secondary analyses."""
    code = (
        "import json, sys; from pathlib import Path; sys.path.insert(0, sys.argv[2]);"
        "from analyses.secondary import human_audit_recompute as hr, judge_agreement as ja;"
        "out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True);"
        "j = ja.run_judge(out, 200); h = hr.run_human(out); p = ja.judge_provenance_rows(j);"
        "print(json.dumps({'judge': j, 'human': h, 'provenance': p}, default=str))")
    proc = run_on(data, "-c", code, out, SRC)
    if proc.returncode:
        return {"error": proc.stderr[-500:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def same_files(a: Path, b: Path, names) -> list[str]:
    """The names whose files differ between the folders a and b (or are missing)."""
    return [n for n in names
            if not ((a / n).is_file() and (b / n).is_file() and (a / n).read_bytes() == (b / n).read_bytes())]


def test_paths() -> None:
    d = data_stand_in("paths", judge=False, audit=False)
    proc = run_on(d, "-c", "import sys; sys.path.insert(0, sys.argv[1]); from common import judge_paths as j;"
                  "print(j.judge_folders()['qwen'].parent, j.human_audit_dir(), j.robustness_sample().parent,"
                  " j.judge_outputs_available(),"
                  " j.human_audit_available())", SRC)
    check("empty data folder: <data-dir>/judge and <data-dir>/human_audit, nothing available",
          proc.stdout.split() == [str(d / "judge"), str(d / "human_audit"),
                                  str(d / "judge"), "False", "False"],
          proc.stdout.strip() or proc.stderr[-300:])
    proc = run_on(None, "-c", "import sys; sys.path.insert(0, sys.argv[1]); from common import judge_paths as j;"
                  "print(j.judge_outputs_available(), j.human_audit_available())", SRC)
    check("no data folder: nothing available", proc.stdout.split() == ["False", "False"],
          proc.stdout.strip() or proc.stderr[-300:])
    terms = ("phase3_scores", "Qwen3VL32B", "checklist_C", "judge/")
    text = (SRC / "common" / "paths.py").read_text(encoding="utf-8")
    check("paths.py names no judge output", not any(t in text for t in terms), str([t for t in terms if t in text]))


def test_judge_audit_analyses() -> None:
    full, empty = TMP / "jac_full", TMP / "jac_empty"
    proc = run_on(data_stand_in("full_jac"), CHECKS, "--out-dir", full)
    check("judge_audit_analyses, complete data: runs", proc.returncode == 0, proc.stderr[-300:])
    if proc.returncode:
        return
    if RUN is not None:
        different = same_files(run_layout.analysis_dir(RUN, "supplementary", "judge_audit_analyses"), full,
                               SAME_STATISTICS)
        check(f"judge_audit_analyses: {len(SAME_STATISTICS)} statistics files equal the run's ({RUN.name})",
              not different, str(different))
    expect = bottom_set_id()
    ties = list(csv.DictReader((full / "bottom_p_tie_orders.csv").open(encoding="utf-8")))
    check("judge_audit_analyses: Table 4-7 intersections order ties by outfit number, inside the tie-order range",
          [int(r["intersection_set_id_order"]) for r in ties] == expect
          and all(int(r["smallest_over_tie_orders"]) <= int(r["intersection_set_id_order"])
                  <= int(r["largest_over_tie_orders"]) for r in ties), f"{expect}")
    header = next(csv.reader((full / "bottom_p_tie_orders.csv").open(encoding="utf-8")))
    curve = next(csv.reader((full / "bottom_p_curve_tie_range.csv").open(encoding="utf-8")))
    check("judge_audit_analyses: the tie tables have no thesis columns",
          not any("thesis" in c for c in header + curve) and "smallest_over_tie_orders" in header)
    summary = (full / "summary.md").read_text(encoding="utf-8")
    check("judge_audit_analyses: nothing skipped", "SKIPPED" not in summary)
    rows = list(csv.DictReader((full / "judge_reference_scan.csv").open(encoding="utf-8")))
    run_by_units = [r for r in rows if r["scope"].startswith("reproduction: 35 units")]
    scope = {r["searched_file"]: r for r in rows}
    check("code scan: no judge term in the files run by the 35 units; judge_paths.py is not run by them",
          run_by_units and all(r["judge_artifact_terms_found"] == "" for r in run_by_units)
          and "src/common/paths.py" in {r["searched_file"] for r in run_by_units}
          and scope.get("src/common/judge_paths.py", {}).get("scope") == "reproduction: other scripts",
          f"{len(run_by_units)} files run by the units")

    proc = run_on(data_stand_in("empty_jac", judge=False, audit=False), CHECKS, "--out-dir", empty)
    summary = (empty / "summary.md").read_text(encoding="utf-8") if proc.returncode == 0 else ""
    check("judge_audit_analyses, empty data: SKIPPED, only the code scan is written",
          "SKIPPED: the judge outputs are missing" in summary
          and sorted(p.name for p in empty.iterdir()) == ["judge_input_roles.csv", "judge_reference_scan.csv",
                                                          "summary.md"],
          proc.stderr[-300:] or summary[:300])


def test_secondary() -> None:
    full = secondary_modules(TMP / "sa_full", data_stand_in("full_sa"))
    if "error" in full:
        check("secondary_analyses, complete data: runs", False, full["error"][-300:])
        return
    statuses = [full["judge"]["status"], *[p["status"] for p in full["provenance"]], full["human"]["status"]]
    check("secondary_analyses, complete data: judge, sampling, generation and human audit exact",
          statuses == ["exact"] * 4, str(statuses))
    details = full["judge"]["details"]
    overlap = TMP / "sa_full" / "judge_agreement" / "bottom_p_overlap.csv"
    bottom = [int(r["intersection"]) for r in csv.DictReader(overlap.open(encoding="utf-8"))]
    check("secondary_analyses: bottom-p orders ties by outfit number; thesis Table 4-7 compared",
          bottom == bottom_set_id() and details.get("table_4_7_paper_intersections") == TABLE_4_7_THESIS
          and details.get("table_4_7_recomputed_intersections") == bottom, f"{bottom}")
    check("secondary_analyses: Table 4-8 compared, the run's sample equals the regenerated one",
          (TMP / "sa_full" / "judge_agreement" / "table_4_8_paper_field_comparison.csv").is_file()
          and details.get("robustness_sample_file_equals_regenerated") is True
          and details.get("robustness_ids_equal_regenerated_sample") is True)
    if RUN is not None:
        different = same_files(RUN / "secondary", TMP / "sa_full", SAME_SECONDARY)
        check(f"secondary_analyses: T21, bottom-p, T30 and the coverage equal the run's ({RUN.name})",
              not different, str(different))

    partial = secondary_modules(TMP / "sa_partial", data_stand_in("partial_sa", robustness=False, audit=False))
    check("judge outputs without robustness runs and audit: judge partial, sampling and human audit skipped",
          "error" not in partial and partial["judge"]["status"] == "partial"
          and partial["provenance"][0]["status"] == "skipped" and partial["human"]["status"] == "skipped",
          str(partial)[:300])
    empty = secondary_modules(TMP / "sa_empty", data_stand_in("empty_sa", judge=False, audit=False))
    check("empty data: all four judge and audit modules skipped",
          "error" not in empty and [empty["judge"]["status"], empty["human"]["status"],
                                    *[p["status"] for p in empty["provenance"]]] == ["skipped"] * 4,
          str(empty)[:300])


def test_robustness_blank() -> None:
    from analyses.secondary import judge_agreement as r  # robustness_summary reads only the given files
    src = judge_paths.robustness_compare_files()[("Qwen3-VL", "P1")]
    with src.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {str(x["id"]) for x in rows}

    def summary(name: str, blank: int) -> dict:
        path = TMP / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({**x, "abs_diff": ""} if i < blank else x for i, x in enumerate(rows))
        (TMP / name).mkdir()
        stats, _ = r.robustness_summary(TMP / name, {("Qwen3-VL", "P1"): path}, ids)
        return stats[0]
    two = summary("blank_two", 2)
    check("robustness summary: two outfits without a parsed repeat are left out (n and mean of the others)",
          two["n"] == len(rows) - 2
          and abs(two["mean_abs_diff"] - statistics.mean(float(x["abs_diff"]) for x in rows[2:])) < 1e-12, str(two))
    none = summary("blank_all", len(rows))
    checks = r.table_4_8_comparison(TMP / "blank_all", [none]) if none["n"] == 0 else None
    check("robustness summary: no parsed repeat at all gives n 0 and empty statistics, Table 4-8 rows still written",
          none["n"] == 0 and none["mean_abs_diff"] is None and checks is not None, str(none))


def test_preflight() -> None:
    root = paths.local_record("polyvore_root.txt") or str(TMP)
    reports = {}
    for name, d in (("full", data_stand_in("full_pf")), ("empty", data_stand_in("empty_pf", judge=False, audit=False))):
        proc = run_on(d, PREFLIGHT, "--polyvore-root", root, "--out-dir", TMP / f"pf_{name}")
        reports[name] = (json.loads((TMP / f"pf_{name}" / "preflight_inventory.json").read_text(encoding="utf-8"))
                         if proc.returncode == 0 else {"error": proc.stderr[-300:]})
    full, empty = reports["full"], reports["empty"]
    check("preflight: runs", "error" not in full and "error" not in empty, str(full.get("error") or empty.get("error")))
    if "error" in full or "error" in empty:
        return
    check("preflight, complete data: judge ready, read from the data folder",
          full["readiness"]["judge_outputs"]["ready"]
          and full["modules"]["judge"]["data_source"] == str(TMP / "full_pf")
          and full["modules"]["judge"]["files"]["robustness_sample"]["path"].startswith(str(TMP)))
    checks = {c["check"]: c["ok"] for c in full["modules"]["human_audit"]["checks"]}
    check("preflight, complete data: human audit ready, judgments expected from the checklists",
          full["readiness"]["human_audit"]["ready"] and checks.get("manual_results_all_judgments")
          and checks.get("manual_qwen_all_judgments") and checks.get("manual_gemma_all_judgments"), str(checks))
    check("preflight, empty data: judge and human audit not ready",
          not empty["readiness"]["judge_outputs"]["ready"] and not empty["readiness"]["human_audit"]["ready"])


def test_checklist_coverage() -> None:
    if not (paths.LOCAL / "nomic_model_root.txt").is_file():
        skip("checklist_coverage: the Nomic model is not downloaded (scripts/download.sh --with-nomic)")
        return
    full, empty = TMP / "cc_full", TMP / "cc_empty"
    procs = [run_on(data_stand_in("full_cc", audit=False), COVERAGE, "--out-dir", full),
             run_on(data_stand_in("empty_cc", judge=False, audit=False), COVERAGE, "--out-dir", empty)]
    check("checklist_coverage: runs", all(p.returncode == 0 for p in procs), " | ".join(p.stderr[-200:] for p in procs))
    if any(p.returncode for p in procs):
        return
    if RUN is not None:
        different = same_files(RUN / "supplementary" / "checklist_coverage", full, SAME_COVERAGE)
        check(f"checklist_coverage, complete data: the coverage tables equal the run's ({RUN.name})",
              not different, str(different))
    else:
        check("checklist_coverage, complete data: coverage tables written", not same_files(full, full, SAME_COVERAGE))
    check("checklist_coverage, empty data: SKIPPED, nothing written",
          "SKIPPED" in procs[1].stdout and not empty.exists())


def test_secondary_gate() -> None:
    proc = run_on(None, CHECK_MATRIX, "--self-test")
    check("secondary gate: self-test", proc.returncode == 0, (proc.stdout + proc.stderr)[-300:])


def main() -> int:
    global RUN
    if SOURCE is None:
        skip("every check: set TORS_DATA_DIR to a data folder with judge outputs and a human audit")
        return 0
    if not (judge_paths.judge_outputs_available() and judge_paths.human_audit_available()
            and not judge_paths.missing(judge_paths.robustness_compare_files().values())):
        skip(f"every check: {SOURCE} lacks judge outputs, robustness runs or a human audit")
        return 0
    RUN = find_run(trained_on_source)
    if RUN is None:
        skip("the comparisons with a run: no runs/full_* folder trained on this data folder (TORS_TEST_RUN)")
    try:
        test_paths()
        test_judge_audit_analyses()
        test_secondary()
        test_robustness_blank()
        test_preflight()
        test_checklist_coverage()
        test_secondary_gate()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
