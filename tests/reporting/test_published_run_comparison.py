#!/usr/bin/env python3
"""Checks for compare_with_published_run.py, build_items_status.py and build_final_summary.py (CPU, no model; needs a
run).

The run is TORS_TEST_RUN, else the newest runs/full_* folder that has PASSED. Two stand-in folders link to the files of
that run that the comparison reads, so the comparison sees the run's own numbers on both sides:
1. the same outputs: IDENTICAL, exit 0; the seven checks R01-R07 agree;
2. another CIR query set in the run: NOT CONSISTENT, exit 1;
3. one seed-level result file differs: CONSISTENT, exit 0, the file is named;
4. other context features in the run's manifests: alone (rebuilt on other hardware) CONSISTENT, exit 0, and the
   report says so; with another CIR query set too (another data folder) OTHER DATA, exit 0;
5. another training behaviour in the reference: blocked, exit 2;
6. the item report and the final summary on the run with the comparison of check 1 (their folder of the analyses
   links to the run's supplementary and extension analyses): 24 items, the comparison item PASS, and the final
   summary shows the training units, Table 7 and the comparison;
7. the run's own folder given as the reference: blocked, exit 2;
8. without a reference, a stand-in in the place of the published run of its training behaviour (runs/ of a copy of
   src/): PUBLISHED RUN, exit 0, nothing compared; on that comparison the comparison item is PASS and the final
   summary says PUBLISHED RUN.
Without such a run every check is skipped.

Run: python tests/reporting/test_published_run_comparison.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import helpers  # noqa: E402
sys.path.insert(0, str(REPO / "src"))
from common.units import ABLATION_VARIANTS, MAIN_VARIANTS, SEEDS  # noqa: E402
from common import paths, run_layout  # noqa: E402
from helpers import check, find_run, finish, run, skip, stand_in  # noqa: E402

helpers.DETAIL_ON_PASS = False  # the details are command output, shown for a failed check only
TOOL = REPO / "src" / "reporting" / "compare_with_published_run.py"
ITEMS = REPO / "src" / "reporting" / "build_items_status.py"
FINAL = REPO / "src" / "reporting" / "build_final_summary.py"
MAIN_UNITS = [f"{v}_seed{s}" for v in MAIN_VARIANTS for s in SEEDS]
ABLATION_UNITS = [f"{v}_seed{s}" for v in ABLATION_VARIANTS for s in SEEDS]
# the files of a run that the comparison reads
COMPARED = (["RUN_STATUS.txt", "git_commit.txt", "environment/environment_validation.json",
             "statistics/main_paired_bh_8metrics.csv", "ablation/summary/condition_means.csv",
             "ablation/summary/unit_metrics.csv", "ablation/fair_subset_cir_scope_audit.json"]
            + [f"main/{u}/{n}" for u in MAIN_UNITS for n in ("full_train_manifest.json", "evaluation/results_cp.csv",
                                                             "evaluation/results_cir.csv")]
            + [f"ablation/runs/{u}/{n}" for u in ABLATION_UNITS for n in (
                "fair_subset_run_manifest.json", "results_cp_subset.csv", "results_cir_subset.csv",
                "detail_cir_subset.csv")])


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src)


def replace(path: Path, change) -> None:
    """Replaces a linked file by a changed copy."""
    data = path.read_text(encoding="utf-8")
    path.unlink()
    path.write_text(change(data), encoding="utf-8")


def run_comparison(run_root: Path, ref: Path, out: Path) -> tuple[subprocess.CompletedProcess, dict]:
    proc = run(TOOL, "--run-root", run_root, "--reference-run-root", ref, "--out-dir", out)
    path = out / "published_run_comparison.json"
    return proc, (json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {})


def comparison_verdict_checks(source: Path, run_copy: Path, ref: Path, tmp: Path) -> None:
    """compare_with_published_run.py on a stand-in of the run against a stand-in reference: the same outputs, another
    CIR query set, one differing result file, other context features, another training behaviour in the reference."""
    proc, data = run_comparison(run_copy, ref, tmp / "out1")
    check(f"same outputs ({source.name}): IDENTICAL, exit 0, R01-R07 agree",
          proc.returncode == 0 and data.get("verdict") == "IDENTICAL"
          and all(c["consistent"] for c in data.get("conclusions", [])) and len(data.get("conclusions", [])) == 7,
          (proc.stderr or proc.stdout)[-300:])

    audit = run_copy / "ablation" / "fair_subset_cir_scope_audit.json"
    original_audit = audit.read_text(encoding="utf-8")
    replace(audit, lambda s: json.dumps({**json.loads(s), "evaluable_query_membership_sha256": "0" * 64}))
    proc, data = run_comparison(run_copy, ref, tmp / "out2")
    check("another CIR query set: NOT CONSISTENT, exit 1",
          proc.returncode == 1 and data.get("verdict") == "NOT CONSISTENT", (proc.stderr or proc.stdout)[-300:])
    audit.unlink()
    audit.write_text(original_audit, encoding="utf-8")

    result = run_copy / "main" / MAIN_UNITS[0] / "evaluation" / "results_cp.csv"
    replace(result, lambda s: s + "\n")
    proc, data = run_comparison(run_copy, ref, tmp / "out3")
    differing = (data.get("identity") or {}).get("results", {}).get("differing", [])
    check("one seed-level result file differs: CONSISTENT, exit 0, the file named",
          proc.returncode == 0 and data.get("verdict") == "CONSISTENT" and len(differing) == 1
          and differing[0].endswith(f"{MAIN_UNITS[0]}/evaluation/results_cp.csv"),
          (proc.stderr or proc.stdout)[-300:])
    result.unlink()
    link(source / "main" / MAIN_UNITS[0] / "evaluation" / "results_cp.csv", result)

    manifest = run_copy / "main" / MAIN_UNITS[0] / "full_train_manifest.json"
    def other_features(s: str) -> str:
        m = json.loads(s)
        m["data_source"]["feature_sha256"] = {k: "0" * 64 for k in m["data_source"]["feature_sha256"]}
        return json.dumps(m)
    replace(manifest, other_features)
    proc, data = run_comparison(run_copy, ref, tmp / "out4")
    text = (tmp / "out4" / "published_run_comparison.txt").read_text(encoding="utf-8") if data else ""
    check("other context features alone (rebuilt on other hardware): CONSISTENT, exit 0, said in the report",
          proc.returncode == 0 and data.get("verdict") == "CONSISTENT" and data.get("context_features_differ") is True
          and data.get("other_data") is False and "在別的硬體上重建" in text, (proc.stderr or proc.stdout)[-300:])
    replace(audit, lambda s: json.dumps({**json.loads(s), "evaluable_query_membership_sha256": "0" * 64}))
    proc, data = run_comparison(run_copy, ref, tmp / "out4b")
    check("other context features and another CIR query set (another data folder): OTHER DATA, exit 0",
          proc.returncode == 0 and data.get("verdict") == "OTHER DATA" and data.get("other_data") is True,
          (proc.stderr or proc.stdout)[-300:])
    audit.unlink()
    audit.write_text(original_audit, encoding="utf-8")
    manifest.unlink()
    link(source / "main" / MAIN_UNITS[0] / "full_train_manifest.json", manifest)

    source_manifest = source / "main" / MAIN_UNITS[0] / "full_train_manifest.json"
    recorded = json.loads(source_manifest.read_text(encoding="utf-8"))["data_source"]["training_behavior"]
    behavior = "archived" if recorded == "corrected" else "corrected"
    for u in MAIN_UNITS:
        replace(ref / "main" / u / "full_train_manifest.json",
                lambda s: json.dumps({**json.loads(s), "data_source": {**json.loads(s)["data_source"],
                                                                       "training_behavior": behavior}}))
    proc, data = run_comparison(run_copy, ref, tmp / "out5")
    check("another training behaviour in the reference: blocked, exit 2",
          proc.returncode == 2 and "behaviour" in proc.stderr and not data, (proc.stderr or proc.stdout)[-300:])


def reports(source: Path, out: Path) -> tuple[list[dict], dict, str, subprocess.CompletedProcess]:
    """The item report and the final summary of the run in out, the folder of the analyses (it links to the run's
    analyses and holds the comparison): the items, the comparison item, the summary and the summary's process."""
    for group in ("supplementary", "extensions"):
        link(source / group, out / group)
    run(ITEMS, "--run-root", source, "--out-dir", out)
    items_file = out / "ITEMS_STATUS.json"
    rows = (json.loads(items_file.read_text(encoding="utf-8")) if items_file.is_file() else {}).get("items", [])
    proc = run(FINAL, "--run-root", source, "--out-dir", out)
    summary_file = out / "FINAL_SUMMARY.txt"
    final = summary_file.read_text(encoding="utf-8") if summary_file.is_file() else ""
    return rows, next((r for r in rows if r["group"] == "comparison"), {}), final, proc


def item_report_checks(source: Path, tmp: Path) -> None:
    """The item report and the final summary of the run with the comparison of check 1 (out1)."""
    rows, comparison, final, proc = reports(source, tmp / "out1")
    states = {r["state"] for r in rows}
    check("item report: 24 items in the four states, the comparison item PASS (IDENTICAL)",
          len(rows) == 24 and states <= {"PASS", "SKIPPED", "MISSING", "FAIL"} and comparison.get("state") == "PASS"
          and "IDENTICAL" in comparison.get("evidence", ""), str(comparison))
    check("final summary: training units, Table 7, the comparison and the item report",
          "35/35 組訓練完成" in final and "表 7" in final and "與已發布的 run" in final and "IDENTICAL" in final
          and "ITEMS_STATUS.md" in final, (proc.stderr or proc.stdout)[-400:])


def published_run_checks(source: Path, run_copy: Path, tmp: Path) -> None:
    """The run's own folder as the reference; without a reference, a stand-in in the place of the published run of
    its training behaviour, in runs/ of a copy of src/ (the default reference is found from the code's folder)."""
    proc, data = run_comparison(run_copy, run_copy, tmp / "out6")
    check("the run's own folder as the reference: blocked, exit 2",
          proc.returncode == 2 and "same folder" in proc.stderr and not data, (proc.stderr or proc.stdout)[-300:])
    repo = tmp / "repo"
    shutil.copytree(REPO / "src", repo / "src", ignore=shutil.ignore_patterns("__pycache__"))
    manifest = json.loads((source / "main" / MAIN_UNITS[0] / "full_train_manifest.json").read_text(encoding="utf-8"))
    published = paths.PUBLISHED_RUN if manifest["data_source"]["training_behavior"] == "corrected" else paths.LEGACY_RUN
    stand_in(source, repo / "runs" / published.name, COMPARED)
    out = tmp / "out7"
    proc = run(repo / TOOL.relative_to(REPO), "--run-root", repo / "runs" / published.name, "--out-dir", out)
    path, text_path = out / "published_run_comparison.json", out / "published_run_comparison.txt"
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    text = text_path.read_text(encoding="utf-8") if text_path.is_file() else ""
    check("without a reference, the published run itself: PUBLISHED RUN, exit 0, nothing compared",
          proc.returncode == 0 and data.get("verdict") == "PUBLISHED RUN" and data.get("reference_run") is None
          and "identity" not in data and "判定：PUBLISHED RUN" in text, (proc.stderr or proc.stdout)[-300:])
    rows, comparison, final, proc = reports(source, out)
    check("item report and final summary of the published run: the comparison item PASS, the summary says so",
          len(rows) == 24 and comparison.get("state") == "PASS" and "PUBLISHED RUN" in comparison.get("evidence", "")
          and "與已發布的 run 比對：PUBLISHED RUN" in final, (proc.stderr or proc.stdout)[-400:] + str(comparison))


def main() -> int:
    source = find_run(run_layout.passed)
    if source is None:
        skip("every check: needs a PASSED run (runs/full_* or TORS_TEST_RUN)")
        return 0
    tmp = Path(tempfile.mkdtemp(prefix="published_run_comparison_"))
    try:
        run_copy, ref = stand_in(source, tmp / "run", COMPARED), stand_in(source, tmp / "reference", COMPARED)
        comparison_verdict_checks(source, run_copy, ref, tmp)
        item_report_checks(source, tmp)
        published_run_checks(source, run_copy, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
