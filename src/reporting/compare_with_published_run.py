#!/usr/bin/env python3
"""Compare one completed full run with the published run of the same training behaviour.

The reference (--reference-run-root) is a run folder in the same layout: by default runs/full_20261025T021859Z for a
run with the corrected training behaviour and runs/full_20261018T110611Z for one with the published code unchanged
(the folders of the Release assets tors_main_outputs and tors_legacy_outputs). For the run given by --run-root the
script reports:

1. identity: whether the fair-subset IDs recorded by the 25 ablation units, the evaluable CIR queries and the 95
   seed-level result files (with --checkpoints also the 70 checkpoints) are byte-identical to the reference; the
   published runs come without their checkpoints, so a checkpoint the reference lacks is compared with the SHA-256
   that its unit records keep;
2. the five-seed means of the main experiment (Tables 4-11, 4-12) and of the fair-subset ablation (Tables 4-13 to
   4-16), side by side;
3. the seven result-consistency checks R01-R07 (src/reporting/result_checks.py) for both runs.

The verdict is IDENTICAL (the context features, the seed-level results byte-identical and all seven checks agree),
CONSISTENT (numbers differ, all seven checks agree), NOT CONSISTENT (a check differs, or the run used another fair
subset or CIR query set) or OTHER DATA (the run's context features and its fair subset or CIR query set differ from
the reference's: another data folder, so the comparison is for reference only). Context features that differ while
the fair subset and the CIR query set are the reference's come from the same data, rebuilt on other hardware
(docs/reproduce.md, "The context features"): the report says so, and the verdict is CONSISTENT or NOT CONSISTENT.
Without --reference-run-root, the published run itself (its analyses done again in its own folder) is the reference
of every other run and is not compared with itself: the verdict is PUBLISHED RUN. The report is printed and saved as
published_run_comparison.txt and published_run_comparison.json in --out-dir (default: the run folder). Nothing is
trained, evaluated or recomputed.
Exit status: 0 for IDENTICAL, CONSISTENT, OTHER DATA or PUBLISHED RUN, 1 for NOT CONSISTENT, 2 when a run cannot be
read.

Usage:
    python src/reporting/compare_with_published_run.py --run-root RUN [--reference-run-root REF] [--checkpoints] \\
        [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from reporting.result_checks import FAIR_METRIC_LABELS, METRIC_LABELS, r_checks  # noqa: E402
from common.cli import display_width, pad, stop  # noqa: E402
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.io import read_csv, read_json, read_text, relative_path, sha256, write_json  # noqa: E402
from common.stats import format_signed  # noqa: E402
from common.units import ABLATION_VARIANTS, MAIN_METRICS, MAIN_VARIANTS, REPORTED_METRICS, SEEDS  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

REFERENCE_RUNS = {"corrected": paths.PUBLISHED_RUN, "archived": paths.LEGACY_RUN}  # by training behaviour
MEAN_TOLERANCE = 0.005  # retraining tolerance of summarize_main_results.py
VARIANT_LABEL = {"original": "Original", "context": "Context", "no_weather": "No-weather",
                 "no_occasion": "No-occasion", "no_style": "No-style"}
MAIN_UNITS = [run_layout.unit_name(v, s) for v in MAIN_VARIANTS for s in SEEDS]
ABLATION_UNITS = [run_layout.unit_name(v, s) for v in ABLATION_VARIANTS for s in SEEDS]
MAIN_RESULTS = (f"{run_layout.EVALUATION}/{run_layout.RESULTS_CP}", f"{run_layout.EVALUATION}/{run_layout.RESULTS_CIR}")
ABLATION_RESULTS = (run_layout.RESULTS_CP_SUBSET, run_layout.RESULTS_CIR_SUBSET, run_layout.DETAIL_CIR_SUBSET)
CHECKPOINTS = (run_layout.CP_BEST_CKPT, run_layout.CIR_BEST_CKPT)
RULE = "=" * 96
PUBLISHED = "PUBLISHED RUN"  # the verdict of the published run itself


class Report:
    """Prints lines and keeps them for published_run_comparison.txt."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def line(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def table(self, headers: list[str], rows: list[list[str]]) -> None:
        widths = [max(display_width(str(r[i])) for r in [headers, *rows]) for i in range(len(headers))]
        for row in [headers, ["-" * w for w in widths], *rows]:
            self.line("  ".join(pad(str(c), w) for c, w in zip(row, widths)).rstrip())


class Run:
    """The outputs of one run folder that the comparison reads."""

    def __init__(self, root: Path):
        self.root = root
        status = read_text(root / run_layout.RUN_STATUS, missing="not_available").strip()
        if status != "PASSED":
            stop(STEP, f"run is not PASSED (RUN_STATUS: {status}): {root}")
        stats = run_layout.statistics_dir(root) / run_layout.MAIN_PAIRED_BH_8METRICS
        self.stats = {r["metric"]: r for r in read_csv(stats, step=STEP)}
        self.fair = {(r["variant"], r["metric_key"]): float(r["mean"])
                     for r in read_csv(run_layout.ablation_summary(root) / run_layout.CONDITION_MEANS, step=STEP)}
        manifests = {u: read_json(run_layout.main_dir(root) / u / run_layout.FULL_TRAIN_MANIFEST, step=STEP)
                     for u in MAIN_UNITS}
        behaviors = {(m.get("data_source") or {}).get("training_behavior") for m in manifests.values()}
        if len(behaviors) != 1:
            stop(STEP, f"the main units of {root} record different training behaviours: {sorted(map(str, behaviors))}")
        self.behavior = behaviors.pop()
        self.features = {u: (m.get("data_source") or {}).get("feature_sha256") for u, m in manifests.items()}
        env = read_json(run_layout.environment_dir(root) / run_layout.ENVIRONMENT_VALIDATION, step=STEP)
        runtime = env.get("torch_runtime") or {}
        devices = runtime.get("devices") or [{}]
        torch = (env.get("packages") or {}).get("torch") or {}
        self.side = {"run_id": root.name,
                     "commit": read_text(root / run_layout.GIT_COMMIT, missing="not_available").strip(),
                     "status": read_text(root / run_layout.RUN_STATUS, missing="not_available").strip(),
                     "training_behavior": self.behavior,
                     "gpu": str(devices[0].get("name", "not_available")),
                     "torch": str(torch.get("installed_version", "not_available")),
                     "cuda": str(runtime.get("torch_cuda_version", "not_available"))}

    def stat(self, metric: str, field: str) -> float:
        return float(self.stats[metric][field])

    def unit_files(self, kind: str) -> list[Path]:
        """The 95 result files (kind "results") or the 70 checkpoints, in a fixed order."""
        main_names = MAIN_RESULTS if kind == "results" else CHECKPOINTS
        ablation_names = ABLATION_RESULTS if kind == "results" else CHECKPOINTS
        return ([run_layout.main_dir(self.root) / u / n for u in MAIN_UNITS for n in main_names]
                + [run_layout.ablation_units_dir(self.root) / u / n for u in ABLATION_UNITS for n in ablation_names])

    def subset_ids(self) -> dict[str, str | None]:
        """The fair-subset ID SHA-256 recorded by each of the 25 ablation units."""
        out = {}
        for u in ABLATION_UNITS:
            path = run_layout.ablation_units_dir(self.root) / u / run_layout.FAIR_SUBSET_RUN_MANIFEST
            out[u] = ((read_json(path, step=STEP).get("identity") or {}).get("candidate_id_sha256")
                      if path.is_file() else None)
        return out

    def query_sha(self) -> str | None:
        path = run_layout.ablation_dir(self.root) / run_layout.FAIR_SUBSET_CIR_SCOPE_AUDIT
        return read_json(path, step=STEP).get("evaluable_query_membership_sha256") if path.is_file() else None


def recorded_checkpoint_sha(checkpoint: Path) -> str | None:
    """The SHA-256 that the unit records of a run keep for one of its checkpoints, for a run published without them:
    cp_checkpoint_sha256 / cir_checkpoint_sha256 of a main unit's training manifest, cp / cir of a fair-subset unit's
    run manifest."""
    unit, stage = checkpoint.parent, "cp" if checkpoint.name == run_layout.CP_BEST_CKPT else "cir"
    if (unit / run_layout.FULL_TRAIN_MANIFEST).is_file():
        return read_json(unit / run_layout.FULL_TRAIN_MANIFEST, step=STEP).get(f"{stage}_checkpoint_sha256")
    if (unit / run_layout.FAIR_SUBSET_RUN_MANIFEST).is_file():
        return (read_json(unit / run_layout.FAIR_SUBSET_RUN_MANIFEST, step=STEP).get(stage) or {}).get("sha256")
    return None


def compare_files(run: Run, ref: Run, kind: str) -> dict:
    pairs = list(zip(run.unit_files(kind), ref.unit_files(kind)))
    differing = []
    for index, (mine, theirs) in enumerate(pairs, 1):
        if theirs.is_file():
            expected = sha256(theirs)
        else:
            expected = recorded_checkpoint_sha(theirs) if kind == "checkpoints" else None
        if not mine.is_file() or expected is None or sha256(mine) != expected:
            differing.append(relative_path(mine, paths.REPO_ROOT) + ("" if mine.is_file() else " (missing)")
                             + ("" if expected is not None else " (missing in the reference)"))
        if kind == "checkpoints" and (index % 10 == 0 or index == len(pairs)):
            print(f"[CHECKPOINT HASH] {index}/{len(pairs)}", file=sys.stderr, flush=True)
    return {"identical": len(pairs) - len(differing), "total": len(pairs), "differing": differing}


def compare_subset(run: Run, ref: Run) -> dict:
    mine, theirs = run.subset_ids(), ref.subset_ids()
    differing = [u for u in ABLATION_UNITS if mine[u] is None or mine[u] != theirs[u]]
    return {"identical": len(ABLATION_UNITS) - len(differing), "total": len(ABLATION_UNITS), "differing": differing}


def same_text(value: bool | None) -> str:
    return "未記錄" if value is None else "相同" if value else "不同"


def count_text(check: dict | None) -> str:
    if check is None:
        return "未檢查（加 --checkpoints）"
    return f"{check['identical']}/{check['total']} 相同"


def compared_runs(run_arg: Path, reference_arg: Path | None) -> tuple[Path, Run, Path, Run | None]:
    """The run and the reference (folder and Run). The reference's Run is None for the published run itself: no
    --reference-run-root, and the run folder is the default reference. Stops when a folder is missing, the reference
    given is the run's own folder or the training behaviours differ."""
    run_root = run_arg.expanduser().resolve()
    if not run_root.is_dir():
        stop(STEP, f"run directory missing: {run_root}")
    run = Run(run_root)
    ref_root = (reference_arg.expanduser().resolve() if reference_arg
                else REFERENCE_RUNS.get(run.behavior, REFERENCE_RUNS["corrected"]).resolve())
    if ref_root == run_root:
        if reference_arg is None:
            return run_root, run, ref_root, None
        stop(STEP, "the run and the reference are the same folder")
    if not ref_root.is_dir():
        stop(STEP, f"reference run missing: {ref_root} (unpack the Release asset into runs/, or pass "
                   "--reference-run-root)")
    ref = Run(ref_root)
    if ref.behavior != run.behavior:
        stop(STEP, f"the run was trained with the {run.behavior} behaviour, the reference with {ref.behavior}; "
                   "pass the reference of the same behaviour (--reference-run-root)")
    return run_root, run, ref_root, ref


def identity_checks(run: Run, ref: Run, checkpoints: bool) -> dict:
    """The byte-for-byte comparisons: fair-subset IDs, CIR queries, result files and (with checkpoints) checkpoints."""
    query_sha = run.query_sha()
    return {
        "fair_subset_ids": compare_subset(run, ref),
        "or_queries": None if query_sha is None or ref.query_sha() is None else query_sha == ref.query_sha(),
        "results": compare_files(run, ref, "results"),
        "checkpoints": compare_files(run, ref, "checkpoints") if checkpoints else None,
    }


def report_header(report: Report, columns: list[tuple[str, Run]]) -> None:
    """The title and the table of the runs (column label, Run)."""
    report.line(RULE)
    report.line("與已發布的 run 比對 — COMPARISON WITH THE PUBLISHED RUN")
    report.line(RULE)
    sides = [r.side for _, r in columns]
    report.table(["", *(label for label, _ in columns)], [
        ["Run ID", *(s["run_id"] for s in sides)],
        ["Commit", *(s["commit"][:12] for s in sides)],
        ["RUN_STATUS", *(s["status"] for s in sides)],
        ["Training behaviour", *(s["training_behavior"] for s in sides)],
        ["GPU", *(s["gpu"] for s in sides)],
        ["PyTorch / CUDA", *(f"{s['torch']} / {s['cuda']}" for s in sides)],
    ])
    report.line()


def report_identity(report: Report, ref: Run, run: Run, identity: dict, features_differ: bool) -> None:
    """The header and section 1 (byte-for-byte comparison) of the report."""
    report_header(report, [("已發布的 run", ref), ("本次 run", run)])
    report.line("一、逐位元比對")
    report.table(["項目", "結果"], [
        ["消融各組記錄的公平子集 ID", count_text(identity["fair_subset_ids"])],
        ["CIR 可評估題目", same_text(identity["or_queries"])],
        ["逐 seed 結果檔（CP、CIR、CIR 逐題明細）", count_text(identity["results"])],
        ["Checkpoint（CP、CIR）", count_text(identity["checkpoints"])],
    ])
    for kind in ("fair_subset_ids", "results", "checkpoints"):
        check = identity[kind]
        if check and check["differing"]:
            shown = check["differing"][:5]
            more = len(check["differing"]) - len(shown)
            report.line(f"不同的檔案（前 {len(shown)} 個）：" + "、".join(shown) + (f" 等 {more} 個" if more else ""))
    report.line("同一台 GPU、同一 runtime 時應逐位元相同；不同 GPU、CUDA 或 PyTorch build 時不預期相同，請看第四節。")
    if features_differ and subset_or_queries_differ(identity):
        report.line("本次 run 的情境特徵、公平子集或 CIR 題目都與已發布的 run 不同（用了另一個資料夾）：數值本來就不同，"
                    "以上比對只供參考，不列入判定。")
    elif features_differ:
        report.line("本次 run 的情境特徵與已發布的 run 不同，公平子集與 CIR 題目相同：是同一份資料、在別的硬體上重建的"
                    "情境特徵，數值不預期逐位元相同，請看第四節。")
    report.line()


def main_mean_section(report: Report, ref: Run, run: Run) -> tuple[list[dict], int]:
    """Section 2: the 16 five-seed means of the main experiment; returns them and how many are within the
    tolerance."""
    main_means, main_rows = [], []
    for m in MAIN_METRICS:
        cells = []
        for field, condition in (("original_mean", "original"), ("context_mean", "context")):
            a, b = ref.stat(m, field), run.stat(m, field)
            main_means.append({"metric": m, "condition": condition, "reference": a, "run": b, "abs_diff": abs(a - b)})
            cells.append(f"{a:.4f} / {b:.4f}")
        cells.append(f"{format_signed(ref.stat(m, 'delta_mean'))} / {format_signed(run.stat(m, 'delta_mean'))}")
        cells.append(f"{ref.stat(m, 'bh_adjusted_p_8_main'):.4f} / {run.stat(m, 'bh_adjusted_p_8_main'):.4f}")
        main_rows.append([METRIC_LABELS[m], *cells])
    within = sum(r["abs_diff"] <= MEAN_TOLERANCE for r in main_means)
    largest = max(r["abs_diff"] for r in main_means)
    report.line("二、主實驗五 seed 平均（表 4-11、4-12）：已發布的 run / 本次 run")
    report.table(["指標", "Original", "Context", "Δ（Context − Original）", "BH 校正後 p"], main_rows)
    report.line(f"16 個平均值與已發布的 run 的差距 ≤ {MEAN_TOLERANCE}：{within}/16（最大差距 {largest:.4f}）")
    report.line()
    return main_means, within


def fair_mean_section(report: Report, ref: Run, run: Run) -> tuple[list[dict], float]:
    """Section 3: the 25 five-seed means of the fair-subset ablation; returns them and the largest difference."""
    fair_means, fair_rows = [], []
    for k in REPORTED_METRICS:
        cells = []
        for v in ABLATION_VARIANTS:
            a, b = ref.fair[(v, k)], run.fair[(v, k)]
            fair_means.append({"metric": k, "variant": v, "reference": a, "run": b, "abs_diff": abs(a - b)})
            cells.append(f"{a:.4f} / {b:.4f}")
        fair_rows.append([FAIR_METRIC_LABELS[k], *cells])
    fair_largest = max(r["abs_diff"] for r in fair_means)
    report.line("三、公平子集消融五 seed 平均（表 4-13～4-16）：已發布的 run / 本次 run")
    report.table(["指標", *(VARIANT_LABEL[v] for v in ABLATION_VARIANTS)], fair_rows)
    report.line(f"25 個平均值與已發布的 run 的最大差距：{fair_largest:.4f}")
    report.line()
    return fair_means, fair_largest


def conclusion_section(report: Report, run_root: Path, ref_root: Path) -> list[dict]:
    """Section 4: R01-R07 for both runs."""
    conclusions = []
    for mine, theirs in zip(r_checks(run_root), r_checks(ref_root)):
        conclusions.append({"id": mine["id"], "statement": mine["claim"],
                            "reference": {"status": theirs["status"], "detail": theirs["detail"]},
                            "run": {"status": mine["status"], "detail": mine["detail"]},
                            "consistent": mine["status"] == theirs["status"]})
    report.line("四、結果一致性檢查 R01～R07（驗收標準第三節的規則）")
    report.table(["", "前版論文的敘述", "已發布的 run", "本次 run", "比對"], [
        [c["id"], c["statement"], c["reference"]["status"], c["run"]["status"], "一致" if c["consistent"] else "不一致"]
        for c in conclusions])
    report.line("本次 run 的依據：")
    for c in conclusions:
        report.line(f"  {c['id']} {c['run']['detail']}")
        if not c["consistent"]:
            report.line(f"      已發布的 run：{c['reference']['detail']}")
    report.line()
    return conclusions


def subset_or_queries_differ(identity: dict) -> bool:
    """Whether the run used another fair subset or another CIR query set than the reference."""
    return bool(identity["fair_subset_ids"]["differing"]) or identity["or_queries"] is False


def comparison_verdict(conclusions: list[dict], identity: dict, features_differ: bool,
                       within: int) -> tuple[str, str]:
    """The verdict (OTHER DATA, NOT CONSISTENT, IDENTICAL or CONSISTENT) and its explanation."""
    disagree = [c["id"] for c in conclusions if not c["consistent"]]
    data_differs = subset_or_queries_differ(identity)
    identical = (not features_differ and not identity["results"]["differing"] and not data_differs
                 and not (identity["checkpoints"] or {}).get("differing"))
    if features_differ and data_differs:
        verdict = "OTHER DATA"
        message = (f"本次 run 用了另一個資料夾，數值不預期與已發布的 run 相同；七項結果一致性檢查 {7 - len(disagree)}/7 一致"
                   + (f"（不同：{'、'.join(disagree)}）" if disagree else "") + "，僅供參考。")
    elif disagree or data_differs:
        verdict = "NOT CONSISTENT"
        reasons = []
        if data_differs:
            reasons.append("公平子集或 CIR 題目與已發布的 run 不同（與硬體無關，應完全相同）")
        if disagree:
            reasons.append(f"{len(disagree)} 項結論與已發布的 run 不同（{'、'.join(disagree)}）")
        message = "；".join(reasons) + "。請保留整個 run 目錄與 logs/full_console.log。"
    elif identical:
        verdict = "IDENTICAL"
        message = f"{identity['results']['total']} 個逐 seed 結果檔與已發布的 run 逐位元相同，七項結果一致性檢查都一致。"
    else:
        verdict = "CONSISTENT"
        message = "數值與已發布的 run 不完全相同，但七項結果一致性檢查都一致。"
        if within < 16:
            message += f"有 {16 - within} 個主實驗平均值差距超過 {MEAN_TOLERANCE}，請記錄硬體與套件差異。"
    return verdict, message


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", required=True, type=Path,
                        help="completed full run, e.g. runs/full_<UTC timestamp>")
    parser.add_argument("--reference-run-root", type=Path, default=None,
                        help="the published run folder (default: by the run's training behaviour, see above)")
    parser.add_argument("--checkpoints", action="store_true",
                        help="also hash the 70 CP/CIR checkpoints and compare them with the reference's checkpoints "
                             "or, where the reference has none, with the SHA-256 its unit records keep")
    parser.add_argument("--out-dir", type=Path,
                        help="where to save published_run_comparison.txt/.json (default: the run folder)")
    args = parser.parse_args()

    run_root, run, ref_root, ref = compared_runs(args.run_root, args.reference_run_root)
    run_side = {**run.side, "run_root": relative_path(run_root, paths.REPO_ROOT)}
    report = Report()
    if ref is None:
        report_header(report, [("本次 run", run)])
        verdict, message = PUBLISHED, "這個 run 就是已發布的 run，是其他 run 的比對基準，不跟自己比對。"
        data = {"reference_run": None, "run": run_side}
    else:
        features_differ = run.features != ref.features
        identity = identity_checks(run, ref, args.checkpoints)
        report_identity(report, ref, run, identity, features_differ)
        main_means, within = main_mean_section(report, ref, run)
        fair_means, fair_largest = fair_mean_section(report, ref, run)
        conclusions = conclusion_section(report, run_root, ref_root)
        verdict, message = comparison_verdict(conclusions, identity, features_differ, within)
        data = {
            "reference_run": {**ref.side, "run_root": relative_path(ref_root, paths.REPO_ROOT)},
            "run": run_side,
            "identity": identity,
            "main_means": main_means,
            "main_means_within_tolerance": within,
            "tolerance": MEAN_TOLERANCE,
            "fair_subset_means": fair_means,
            "fair_subset_max_abs_diff": fair_largest,
            "conclusions": conclusions,
            "conclusion_checks": "R01-R07 by the rules of results/frozen/acceptance_criteria.md, section 3 "
                                 "(src/reporting/result_checks.py)",
            "context_features_differ": features_differ,
            "other_data": verdict == "OTHER DATA",
        }
    report.line(RULE)
    report.line(f"判定：{verdict} — {message}")
    report.line(RULE)
    data["verdict"] = verdict
    out_dir = (args.out_dir or run_root).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / run_layout.PUBLISHED_RUN_COMPARISON_TXT).write_text("\n".join(report.lines) + "\n", encoding="utf-8")
    write_json(out_dir / run_layout.PUBLISHED_RUN_COMPARISON_JSON, data, indent=2)
    print(f"saved: {relative_path(out_dir / run_layout.PUBLISHED_RUN_COMPARISON_TXT, paths.REPO_ROOT)}, "
          f"{run_layout.PUBLISHED_RUN_COMPARISON_JSON}")
    raise SystemExit(1 if verdict == "NOT CONSISTENT" else 0)


if __name__ == "__main__":
    main()
