#!/usr/bin/env python3
"""Inventory of the inputs of the secondary analyses of a run (src/analyses/secondary/matrix.py), before they run.

For every module the files it reads, with their size, row counts and SHA-256 (files up to 50 MB), and the checks that
decide whether the module can run: the target-clue audit (the CIR query IDs, the Polyvore metadata, the W/O/S
annotation of the data folder), the judges' outputs and prompts, the human audit, and the run's fair-subset row-level
details and the Polyvore images. Writes preflight_inventory.json and preflight_summary.md to --out-dir; nothing is
trained or recomputed.

Usage:
    python src/analyses/secondary/preflight.py --polyvore-root PATH --run-root RUN [--out-dir DIR]

--out-dir defaults to preflight/ in the folder of the secondary analyses, --secondary-dir or RUN/secondary.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from common import judge_paths
from common import run_layout
from common import paths
from common.io import relative_path, sha256, write_json
from analyses.secondary.shared import git_output


MAX_HASH_BYTES = 50 * 1024 * 1024


def is_tracked(path: Path) -> bool:
    if not path.exists():
        return False
    p = subprocess.run(
        ["git", "ls-files", "--error-unmatch", relative_path(path, paths.REPO_ROOT, resolve=True)],
        cwd=paths.REPO_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return p.returncode == 0


def is_lfs_pointer(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("rb") as f:
            head = f.read(256)
        return b"git-lfs.github.com/spec/v1" in head
    except Exception:
        return False


def csv_info(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            n = sum(1 for _ in reader)
        return {
            "rows": n,
            "columns": header,
            "n_columns": len(header),
        }
    except Exception as e:
        return {"parse_error": repr(e)}


def json_info(path: Path) -> dict:
    try:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(obj, dict):
            return {
                "root_type": "dict",
                "n_top_level": len(obj),
                "top_level_keys": list(obj.keys())[:50],
            }
        if isinstance(obj, list):
            keys = []
            if obj and isinstance(obj[0], dict):
                keys = list(obj[0].keys())
            return {
                "root_type": "list",
                "n_top_level": len(obj),
                "first_row_keys": keys,
            }
        return {"root_type": type(obj).__name__}
    except Exception as e:
        return {"parse_error": repr(e)}


def jsonl_info(path: Path) -> dict:
    try:
        n = 0
        first = None
        ids = set()
        with path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                n += 1
                if first is None:
                    first = obj
                if isinstance(obj, dict):
                    value = obj.get("id", obj.get("set_id"))
                    if value is not None:
                        ids.add(str(value))
        return {
            "rows": n,
            "unique_id_or_set_id": len(ids),
            "first_row_keys": list(first.keys()) if isinstance(first, dict) else [],
        }
    except Exception as e:
        return {"parse_error": repr(e)}


def inspect(path: Path) -> dict:
    rec = {
        "path": relative_path(path, paths.REPO_ROOT, resolve=True),
        "exists": path.is_file(),
        "tracked": is_tracked(path),
    }

    if not path.is_file():
        return rec

    rec["bytes"] = path.stat().st_size
    rec["lfs_pointer"] = is_lfs_pointer(path)

    if not rec["lfs_pointer"] and path.stat().st_size <= MAX_HASH_BYTES:
        rec["sha256"] = sha256(path)

    if rec["lfs_pointer"]:
        return rec

    suffix = path.suffix.lower()
    if suffix == ".csv":
        rec["content"] = csv_info(path)
    elif suffix == ".json":
        rec["content"] = json_info(path)
    elif suffix == ".jsonl":
        rec["content"] = jsonl_info(path)

    return rec


def csv_rows(path: Path):
    if not path.is_file() or is_lfs_pointer(path):
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def check_record(name: str, ok: bool, detail: str) -> dict:
    return {"check": name, "ok": bool(ok), "detail": detail}


def judge_module() -> dict:
    """The judges' outputs in the data folder (src/judge/) and the judge prompts."""
    files = {}
    for j in ("qwen", "gemma"):
        folder = judge_paths.judge_folders()[j]
        files[f"{j}_checklist_c"] = folder / judge_paths.checklist_name(j, 1)
        files[f"{j}_checklist_cstar"] = judge_paths.checklist_files()[j]
        files[f"{j}_formal"] = judge_paths.score_files()[j]
        for variant, suffix in judge_paths.ROBUSTNESS_VARIANTS.items():
            key = variant.lower().replace("-", "")
            files[f"{j}_{key}"] = folder / judge_paths.robustness_name(j, suffix)
            files[f"{j}_{key}_compare"] = folder / judge_paths.robustness_name(j, suffix, compare=True)
    files["robustness_sample"] = judge_paths.robustness_sample()
    q = jsonl_info(files["qwen_formal"]) if files["qwen_formal"].is_file() else {}
    g = jsonl_info(files["gemma_formal"]) if files["gemma_formal"].is_file() else {}
    prompts = {p.stem: p for p in judge_paths.PROMPT_FILES}
    return {
        "scope": "thesis tables 4-7, 4-8; figures 4-1 to 4-3; appendix G (the judge outputs of the data folder)",
        "data_source": str(paths.data_dir()),
        "files": {k: inspect(v) for k, v in files.items()},
        "generation_prompt_files": {k: inspect(v) for k, v in prompts.items()},
        "checks": [
            *[check_record(f"{name}_formal_scores",
                           bool(info.get("rows")) and info.get("rows") == info.get("unique_id_or_set_id"),
                           f"rows={info.get('rows')}, unique ids={info.get('unique_id_or_set_id')}")
              for name, info in (("qwen", q), ("gemma", g))],
            check_record("formal_same_number_of_descriptions", bool(q.get("rows")) and q.get("rows") == g.get("rows"),
                         f"qwen={q.get('rows')}, gemma={g.get('rows')}"),
            check_record("generation_prompts_in_repository", all(p.is_file() for p in prompts.values()),
                         "the prompts of src/judge/ in configs/prompts/judge/"),
        ],
        "interpretation": "Computed from the judge outputs of the data folder.",
    }


def common_inputs(polyvore: Path | None) -> dict:
    """The inputs shared by the modules: the generated descriptions, the W/O/S annotation and the Polyvore
    files."""
    common = {"generated_titles": paths.generated_titles(), "generated_ablation": paths.ablation_titles(),
              "wos": paths.wos_split_results()}
    if polyvore:
        common.update({"polyvore_titles": polyvore / paths.OUTFIT_TITLES,
                       "polyvore_metadata": polyvore / paths.ITEM_METADATA,
                       "polyvore_categories": polyvore / paths.CATEGORIES,
                       "polyvore_test": polyvore / paths.DISJOINT / paths.TEST_SPLIT,
                       "polyvore_images_dir": polyvore / paths.IMAGES})
    return {k: ({"path": str(v), "exists": v.is_dir()} if k == "polyvore_images_dir" else inspect(v))
            for k, v in common.items()}


def target_clue_module(polyvore: Path | None) -> dict:
    """The target-clue audit: the CIR query IDs, the Polyvore categories and the W/O/S annotation."""
    or_ids = paths.SPLIT_IDS / run_layout.OR_IDS
    return {
        "scope": "thesis table 4-6",
        "files": {"or_ids": inspect(or_ids)},
        "checks": [
            check_record("cir_queries_9311", len(csv_rows(or_ids)) == 9311, f"rows={len(csv_rows(or_ids))}"),
            check_record("polyvore_root_available", bool(polyvore and (polyvore / paths.CATEGORIES).is_file()),
                         str(polyvore) if polyvore else "not supplied"),
            check_record("wos_annotation_available", paths.wos_split_results().is_file(),
                         relative_path(paths.wos_split_results(), paths.REPO_ROOT, resolve=True)),
        ],
    }


def human_audit_module() -> dict:
    """The human audit of the data folder: its files, the reviewers' answers and the 30 selected cases."""
    human_dir = judge_paths.human_audit_dir()
    human_paths = {
        "sampling_frame": human_dir / paths.AUDIT_SAMPLING_FRAME,
        "selected_cases": human_dir / paths.AUDIT_SELECTED_CASES,
        "selected_cases_json": human_dir / "A37_human_audit_30_selected_cases.json",
        "manual_results": human_dir / paths.AUDIT_MANUAL_RESULTS,
        "manual_template": human_dir / paths.AUDIT_MANUAL_TEMPLATE,
        "sample_score_summary": human_dir / paths.AUDIT_SAMPLE_SCORES,
        "coverage": human_dir / paths.AUDIT_COVERAGE_SUMMARY,
        "interpretation": human_dir / paths.AUDIT_INTERPRETATION,
        "metrics": paths.thesis_table(human_dir, paths.THESIS_AUDIT_SCORE_METRICS),
        "item_disagreement": paths.thesis_table(human_dir, paths.THESIS_AUDIT_ITEM_DISAGREEMENT),
    }
    selected_rows = csv_rows(human_paths["selected_cases"])
    manual_rows = csv_rows(human_paths["manual_results"])
    metric_rows = csv_rows(human_paths["metrics"])
    # every reviewer answers every question of the 30 cases once: 30 cases x the items of each checklist C*
    n_items = {j: len(json.loads(p.read_text(encoding="utf-8"))["checklist"]) if p.is_file() else None
               for j, p in judge_paths.checklist_files().items()}
    n_reviewers = max(1, len({str(r.get("reviewer", "")).strip() for r in manual_rows}))
    expected = ({j: 30 * n * n_reviewers for j, n in n_items.items()} if None not in n_items.values()
                else {"qwen": None, "gemma": None})
    expected_all = None if None in expected.values() else expected["qwen"] + expected["gemma"]
    answered = {j: sum(str(r.get("checklist", "")).lower() == j for r in manual_rows) for j in ("qwen", "gemma")}
    cases = len({str(r.get("set_id")) for r in manual_rows if r.get("set_id")})
    strata = {}
    for row in selected_rows:
        key = row.get("audit_stratum") or row.get("stratum") or row.get("group") or ""
        if key:
            strata[key] = strata.get(key, 0) + 1
    return {
        "scope": "thesis tables 4-9 and 4-10; figure 4-4",
        "data_source": str(paths.data_dir()),
        "files": {k: inspect(v) for k, v in human_paths.items()},
        "checks": [
            check_record("selected_cases_30", len(selected_rows) == 30, f"rows={len(selected_rows)}"),
            check_record("manual_results_all_judgments", expected_all is not None and len(manual_rows) == expected_all,
                         f"rows={len(manual_rows)}; expected={n_reviewers} reviewer(s)*30*"
                         f"({n_items['qwen']}+{n_items['gemma']})={expected_all}"),
            check_record("manual_results_30_unique_cases", cases == 30, f"unique set_id={cases}"),
            check_record("manual_qwen_all_judgments",
                         expected["qwen"] is not None and answered["qwen"] == expected["qwen"],
                         f"Qwen judgments={answered['qwen']}"),
            check_record("manual_gemma_all_judgments",
                         expected["gemma"] is not None and answered["gemma"] == expected["gemma"],
                         f"Gemma judgments={answered['gemma']}"),
            check_record("metrics_two_judges", len(metric_rows) == 2, f"rows={len(metric_rows)}"),
        ],
        "observed_strata_from_selected_cases": strata,
    }


def case_analysis_module(run: Path | None, polyvore: Path | None) -> dict:
    """The run's fair-subset row-level details and the Polyvore images."""
    pattern = f"{run_layout.UNIT_PATTERN}/{run_layout.DETAIL_CIR_SUBSET}"
    fair_detail = sorted(run_layout.ablation_units_dir(run).glob(pattern)) if run else []
    return {
        "scope": "thesis figures 4-8 to 4-14; tables 4-17 to 4-20",
        "fresh_fair_subset_detail_files": [relative_path(p, paths.REPO_ROOT, resolve=True) for p in fair_detail],
        "checks": [
            check_record("fresh_fair_subset_detail_25", len(fair_detail) == 25, f"files={len(fair_detail)}"),
            check_record("polyvore_images_available", bool(polyvore and (polyvore / paths.IMAGES).is_dir()),
                         relative_path(polyvore / paths.IMAGES, paths.REPO_ROOT, resolve=True) if polyvore
                         else "Polyvore root not supplied"),
        ],
    }


def module_ready(report: dict, module: str) -> bool:
    """Whether the module has checks and all of them pass."""
    checks = report["modules"][module].get("checks", [])
    return bool(checks) and all(x["ok"] for x in checks)


def module_readiness(report: dict) -> dict:
    """Whether each analysis of matrix.py can run, and how."""
    judge_map = {x["check"]: x["ok"] for x in report["modules"]["judge"]["checks"]}
    case_checks = {x["check"]: x["ok"] for x in report["modules"]["case_analysis"]["checks"]}
    return {
        "target_clue": {"ready": module_ready(report, "target_clue"), "mode": "deterministic source recomputation"},
        "judge_outputs": {
            "ready": (judge_map.get("qwen_formal_scores", False) and judge_map.get("gemma_formal_scores", False)
                      and judge_map.get("formal_same_number_of_descriptions", False)),
            "mode": "compute from the judge outputs of the data folder"},
        "judge_exact_generation": {"ready": judge_map.get("generation_prompts_in_repository", False),
                                   "mode": "LLM judge generation (src/judge/)"},
        run_layout.SECONDARY_HUMAN_AUDIT: {"ready": module_ready(report, run_layout.SECONDARY_HUMAN_AUDIT),
                                           "mode": "seed-42 sample reconstruction + the reviewers' answers"},
        "case_analysis": {"ready": case_checks.get("fresh_fair_subset_detail_25", False),
                          "mode": "the run's fair-subset row-level details"},
        "case_visuals": {"ready": case_checks.get("polyvore_images_available", False),
                         "mode": "image-dependent qualitative figure regeneration"},
    }


def unresolved_checks(report: dict) -> list[str]:
    """One markdown line per check that fails, with its module and detail."""
    return [f"- **{module} / {item['check']}**: {item['detail']}" for module, payload in report["modules"].items()
            for item in payload.get("checks", []) if not item["ok"]]


def preflight_markdown(report: dict, unresolved: list[str], polyvore: Path | None) -> list[str]:
    """The lines of the summary: the commit and inputs, the readiness of each module, the checks that fail and the
    scope."""
    branch, head, readiness = report["git_branch"], report["git_commit"], report["readiness"]
    return [
        "# Secondary analyses preflight",
        "",
        f"- Branch: `{branch}`",
        f"- Commit: `{head}`",
        f"- Data folder: `{paths.data_dir()}`",
        f"- Polyvore root supplied: `{bool(polyvore)}`",
        f"- Polyvore root exists: `{bool(polyvore and polyvore.is_dir())}`",
        "",
        "## Readiness",
        "",
        "| Module | Ready | Mode |",
        "|---|---:|---|",
        *[f"| {name} | {'YES' if item['ready'] else 'NO'} | {item['mode']} |" for name, item in readiness.items()],
        "",
        "## Failed / unresolved checks",
        "",
        *(unresolved or ["- None."]),
        "",
        "## Scope",
        "",
        "- This preflight does not train or recompute anything.",
        "- Recomputing statistics from the saved judge outputs is distinct from generating the outputs again.",
        "- Human/Judge sampling seed 42 is distinct from model-training seeds 1–5.",
        "",
    ]


def print_readiness(readiness: dict, unresolved: list[str], json_path: Path, md_path: Path) -> None:
    """The readiness of each module and the checks that fail, on the terminal."""
    print("=" * 88)
    print("SECONDARY ANALYSES PREFLIGHT")
    print("=" * 88)
    for name, item in readiness.items():
        print(f"{name:28s}", "READY" if item["ready"] else "BLOCKED/PARTIAL", "-", item["mode"])
    print("Unresolved checks:", len(unresolved))
    for line in unresolved:
        print(line)
    print("[OK]", relative_path(json_path, paths.REPO_ROOT, resolve=True))
    print("[OK]", relative_path(md_path, paths.REPO_ROOT, resolve=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--polyvore-root", default=os.environ.get("POLYVORE_ROOT", ""),
                    help="the Polyvore Outfits folder (needed by the target-clue audit and the case figures)")
    ap.add_argument("--out-dir", help="default: <secondary-dir>/preflight")
    ap.add_argument("--secondary-dir", help="the folder of the secondary analyses (default: <run-root>/secondary)")
    ap.add_argument("--run-root", default=None, help="the run whose fair-subset row-level details are inventoried")
    args = ap.parse_args()
    if not (args.out_dir or args.secondary_dir or args.run_root):
        ap.error("give --out-dir, --secondary-dir or --run-root")
    args.out_dir = args.out_dir or run_layout.secondary_dir(args.run_root, args.secondary_dir, Path(__file__).stem)
    paths.require_data_dir("the secondary preflight")

    run = Path(args.run_root).expanduser().resolve() if args.run_root else None
    polyvore = Path(args.polyvore_root).expanduser().resolve() if args.polyvore_root else None
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = paths.REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    head = git_output("rev-parse", "HEAD")
    branch = git_output("branch", "--show-current")
    report = {
        "classification": "secondary analyses preflight",
        "repo_root": ".",
        "git_branch": branch,
        "git_commit": head,
        "run_root": str(run) if run else None,
        "data_source": str(paths.data_dir()),
        "polyvore_root_supplied": bool(polyvore),
        "polyvore_root_exists": bool(polyvore and polyvore.is_dir()),
        "policy": {"run_training": False, "purpose": "inventory the inputs of the secondary analyses in one pass"},
        "modules": {},
    }

    report["common_inputs"] = common_inputs(polyvore)
    report["modules"]["target_clue"] = target_clue_module(polyvore)
    report["modules"]["judge"] = judge_module()
    report["modules"][run_layout.SECONDARY_HUMAN_AUDIT] = human_audit_module()
    report["modules"]["case_analysis"] = case_analysis_module(run, polyvore)
    report["readiness"] = module_readiness(report)
    json_path = out / run_layout.PREFLIGHT_INVENTORY
    write_json(json_path, report, indent=2, allow_nan=False)
    unresolved = unresolved_checks(report)
    md_path = out / "preflight_summary.md"
    md_path.write_text("\n".join(preflight_markdown(report, unresolved, polyvore)), encoding="utf-8")
    print_readiness(report["readiness"], unresolved, json_path, md_path)


if __name__ == "__main__":
    main()
