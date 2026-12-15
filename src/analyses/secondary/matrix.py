#!/usr/bin/env python3
"""Secondary analyses of a run: the target-clue audit, the judges' agreement and prompt robustness, the human audit
recomputed from its records, the presence of the fair-subset row-level details, and the provenance of the judge
outputs. They read the run's data folder (TORS_DATA_DIR) and its outputs.

Runs the four analyses in this order, each in its own module of secondary/ writing into the folder of its name, and
writes the status table:
  target_clue.py            target_clue/            the target-clue audit (A03, A04)
  judge_agreement.py        judge_agreement/        the judges' agreement (T19, T21, bottom-p, Table 4-7), prompt
                                                    robustness (Table 4-8) and the provenance of the judge outputs
  human_audit_recompute.py  human_audit_recompute/  T30 and the coverage A42, recomputed from the human audit
  case_analysis.py          case_analysis/          the fair-subset row-level details
  secondary_matrix.json and .md: one row per module with its status (exact, partial, skipped, failed) and
  evidence; check_matrix.py checks it.
An analysis that raises is recorded as failed and the others still run.

Usage:
    python src/analyses/secondary/matrix.py --polyvore-root PATH --run-root RUN [--secondary-dir DIR]

--secondary-dir (the folder of the secondary analyses, as for preflight.py) defaults to RUN/secondary.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from analyses.secondary import case_analysis, human_audit_recompute, judge_agreement, target_clue  # noqa: E402
from analyses.secondary.shared import git_output, matrix_row  # noqa: E402
from common import run_layout  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import relative_path, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages


def require_inputs(polyvore: Path) -> None:
    """Stops (exit 2) when a file that the analyses need is missing."""
    required = [
        polyvore / paths.ITEM_METADATA,
        polyvore / paths.OUTFIT_TITLES,
        polyvore / paths.CATEGORIES,
        paths.SPLIT_IDS / run_layout.OR_IDS,
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        stop(STEP, "missing input file(s): " + ", ".join(missing))


def run_secondary_analyses(out: Path, polyvore: Path, args: argparse.Namespace) -> list[dict]:
    """The rows of the four analyses (one that raises is recorded as failed), of the provenance of the judge outputs
    and of the case visuals."""
    modules = []
    runners = [
        ("target_clue", lambda: target_clue.run_target_clue(out, polyvore)),
        ("judge_outputs", lambda: judge_agreement.run_judge(out, args.judge_bootstrap)),
        (run_layout.SECONDARY_HUMAN_AUDIT, lambda: human_audit_recompute.run_human(out)),
        ("case_analysis", lambda: case_analysis.run_case(
            out, polyvore, run_layout.ablation_units_dir(args.run_root) if args.run_root else None)),
    ]
    for name, fn in runners:
        print(f"\n[{name}]")
        try:
            r = fn()
        except Exception as e:
            r = matrix_row(name, "failed", repr(e))
        modules.append(r)
        print(r["status"], "-", r["evidence"])

    judge_row = next((r for r in modules if r["module"] == "judge_outputs"), None)
    modules += judge_agreement.judge_provenance_rows(judge_row)
    modules.append(matrix_row(
        "case_visuals",
        "exact" if (polyvore / paths.IMAGES).is_dir() else "partial",
        "Image-dependent qualitative figure regeneration requires Polyvore images/.",
    ))
    return modules


def matrix_markdown(payload: dict) -> list[str]:
    """The lines of the markdown version of the matrix: the status of each module with its evidence."""
    overall, modules = payload["overall"], payload["modules"]
    md = [
        "# Secondary analyses of the run",
        "",
        f"- Git commit: {payload['git_commit']}",
        f"- Dataset root identity: {payload['dataset_root_name']}",
        f"- Data source (TORS_DATA_DIR): {payload['data_source']}",
        f"- Overall status: **{overall}**",
        "",
        "| Module | Status | Evidence |",
        "|---|---|---|",
    ]
    for r in modules:
        ev = r["evidence"].replace("|", "\\|").replace("\n", " ")
        md.append(f"| {r['module']} | **{r['status']}** | {ev} |")
    md += [
        "",
        "The overall status is conservative: a module that checks presence only (case_analysis) stays partial even "
        "when every value is recomputed elsewhere.",
        "",
    ]
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--polyvore-root", required=True)
    ap.add_argument("--secondary-dir", help="the folder of the secondary analyses (default: <run-root>/secondary)")
    ap.add_argument("--judge-bootstrap", type=int, default=5000)
    ap.add_argument("--run-root", default=None, help="the run whose 25 fair-subset units (ablation/runs/) are read")
    args = ap.parse_args()
    if not (args.secondary_dir or args.run_root):
        ap.error("give --secondary-dir or --run-root")

    polyvore = Path(args.polyvore_root).expanduser().resolve()
    out = run_layout.secondary_dir(args.run_root, args.secondary_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    require_inputs(polyvore)

    paths.require_data_dir("the secondary analyses")
    print("=" * 88)
    print("SECONDARY ANALYSES")
    print("=" * 88)
    modules = run_secondary_analyses(out, polyvore, args)

    overall = "failed" if any(r["status"] == "failed" for r in modules) else (
        "partial" if any(r["status"] in ("partial", "skipped") for r in modules) else "exact"
    )

    payload = {
        "classification": "secondary analyses of a run",
        "git_branch": git_output("branch", "--show-current"),
        "git_commit": git_output("rev-parse", "HEAD"),
        "dataset_root_name": polyvore.name,
        "data_source": str(paths.data_dir()),
        "overall": overall,
        "modules": modules,
        "important": [
            "The run's outputs and its data folder are only read.",
            "Recomputing statistics from the saved judge outputs is distinct from generating the outputs again.",
            "Human/Judge sampling seed 42 is distinct from model-training seeds 1-5.",
            "The case and subgroup evidence uses the run's fair subset, rebuilt by rule from its own factor split.",
        ],
    }
    jp = out / run_layout.SECONDARY_MATRIX_JSON
    write_json(jp, payload, indent=2)
    mp = out / run_layout.SECONDARY_MATRIX_MD
    mp.write_text("\n".join(matrix_markdown(payload)), encoding="utf-8")

    print("\n" + "=" * 88)
    print("SUMMARY")
    print("=" * 88)
    for r in modules:
        print(f"{r['module']:28s} {r['status']}")
    print("overall:", overall)
    print("[OK]", relative_path(jp, paths.REPO_ROOT, resolve=True, outside="name"))
    print("[OK]", relative_path(mp, paths.REPO_ROOT, resolve=True, outside="name"))


if __name__ == "__main__":
    main()
