#!/usr/bin/env python3
"""Verify the 25 fair-subset units of a run and write the batch report.

For every condition (original, context, no_weather, no_occasion, no_style) and seed 1-5, the unit folder
<run-root>/ablation/runs/<condition>_seed<seed> must hold a passed fair_subset_run_manifest.json whose checkpoints and
three result files still have their recorded SHA-256 and whose metric files agree with the recorded metrics. Across the
units, the fair subset, the model code and the CIR scope report must be the same, and every unit must have evaluated
the same CIR queries (the SHA-256 of the sorted set_id, target_item_id, target_item_fg list).

Reads the unit folders. Writes fair_subset_batch_status.json to --out-dir: the status of every unit with its metrics and
hashes, and the comparability checks. src/training/ablation.sh runs it after the 25 units; reproduction level 1
(src/reporting/recompute_tables.py) runs it again on a published run.

Usage:
    python src/reporting/check_fair_subset_units.py --run-root runs/<run> --out-dir runs/<run>/ablation

Exit 0 when all 25 units pass; otherwise the first problem is printed and the exit code is 1.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.cli import stop  # noqa: E402
from common import run_layout  # noqa: E402
from common.io import sha256, write_json  # noqa: E402
from common.units import ABLATION_VARIANTS, CIR_METRICS, CP_METRICS, SEEDS  # noqa: E402
from common import paths  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

RESULT_FILES = (run_layout.RESULTS_CP_SUBSET, run_layout.RESULTS_CIR_SUBSET, run_layout.DETAIL_CIR_SUBSET)


def record_summary(base: Path, variant: str, seed: int) -> dict:
    """The verified record of one unit (state PASSED_CANDIDATE, INCOMPLETE or PENDING)."""
    directory = base / run_layout.unit_name(variant, seed)
    mf = directory / run_layout.FAIR_SUBSET_RUN_MANIFEST
    if not mf.is_file():
        return {"variant": variant, "seed": seed, "state": "PENDING", "directory": str(directory)}
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    ident = manifest.get("identity") or {}
    if ident.get("variant") != variant or ident.get("seed") != seed:
        stop(STEP, f"wrong condition or seed in the manifest: {mf}", code=1)
    data_sha = ident.get("candidate_id_sha256")
    source_sha = ident.get("source_py_sha256")
    # the published runs record the scope report under the key cir_3432_scope_report_sha256
    scope_sha = ident.get("cir_scope_report_sha256") or ident.get("cir_3432_scope_report_sha256")
    if not all((data_sha, source_sha, scope_sha)):
        stop(STEP, f"the manifest lacks the subset, model-code or scope-report hash: {mf}", code=1)
    if manifest.get("status") != "passed_candidate_source":
        return {"variant": variant, "seed": seed, "state": "INCOMPLETE",
                "directory": str(directory), "active_stage": manifest.get("active_stage"),
                "candidate_id_sha256": data_sha, "source_py_sha256": source_sha,
                "scope_report_sha256": scope_sha}
    if not all(isinstance(manifest.get(key), dict) for key in ("cp", "cir", "evaluation")):
        stop(STEP, f"a passed manifest lacks CP, CIR or the evaluation: {mf}", code=1)
    ev = manifest["evaluation"]
    if not isinstance(ev.get("cir_evaluable"), int):
        stop(STEP, f"no CIR denominator in a passed manifest: {mf}", code=1)
    record = {"variant": variant, "seed": seed, "state": "PASSED_CANDIDATE",
              "directory": str(directory), "candidate_id_sha256": data_sha,
              "source_py_sha256": source_sha, "scope_report_sha256": scope_sha,
              "cp_checkpoint_sha256": manifest["cp"]["sha256"],
              "cir_checkpoint_sha256": manifest["cir"]["sha256"],
              "cir_evaluable": ev["cir_evaluable"], "cp": ev["cp"], "cir": ev["cir"]}

    for name, key in ((run_layout.CP_BEST_CKPT, "cp"), (run_layout.CIR_BEST_CKPT, "cir")):
        path = directory / name
        if not path.is_file() or sha256(path) != manifest[key]["sha256"]:
            stop(STEP, f"a passed checkpoint is missing or changed: {path}", code=1)
    for name in RESULT_FILES:
        path = directory / name
        if not path.is_file() or sha256(path) != ev.get("sha256", {}).get(name):
            stop(STEP, f"a passed evaluation file is missing or changed: {path}", code=1)
    for name, columns, recorded in ((run_layout.RESULTS_CP_SUBSET, CP_METRICS, ev["cp"]),
                                    (run_layout.RESULTS_CIR_SUBSET, CIR_METRICS, ev["cir"])):
        path = directory / name
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 1 or int(rows[0]["seed"]) != seed or rows[0]["subset_tag"] != "subset":
            stop(STEP, f"the metric file does not hold this unit's one row: {path}", code=1)
        for column in columns:
            if not (0 <= float(rows[0][column]) <= 1) or abs(float(rows[0][column]) - float(recorded[column])) > 1e-12:
                stop(STEP, f"the metric file differs from the recorded result: {path}, {column}", code=1)

    detail_path = directory / run_layout.DETAIL_CIR_SUBSET
    pair_ids = set()
    with detail_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["seed"]) != seed or row["run_tag"] != "none_subset":
                stop(STEP, f"a detail row is not this unit's: {detail_path}", code=1)
            key = (str(row["set_id"]), str(row["target_item_id"]), str(row["target_item_fg"]))
            if key in pair_ids:
                stop(STEP, f"a CIR query appears twice: {detail_path}, {key}", code=1)
            pair_ids.add(key)
    if len(pair_ids) != ev["cir_evaluable"]:
        stop(STEP, f"the CIR detail file has {len(pair_ids)} distinct queries, the manifest {ev['cir_evaluable']}: "
                   f"{detail_path}", code=1)
    canonical = "\n".join("\t".join(v) for v in sorted(pair_ids))
    record["evaluation_query_membership_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    record["evaluation_verified_files"] = True
    return record


def assert_comparable(records: list[dict]) -> dict:
    """The completed units must share the subset, the model code, the scope report and the evaluated queries."""
    complete = [r for r in records if r["state"] == "PASSED_CANDIDATE"]
    if not complete:
        return {"complete": 0, "all_completed_shared_membership": False}
    for key in ("candidate_id_sha256", "source_py_sha256", "scope_report_sha256"):
        uniq = {r[key] if key != "source_py_sha256" else json.dumps(r[key], sort_keys=True) for r in complete}
        if len(uniq) != 1:
            stop(STEP, f"the completed units differ in {key}; the conditions cannot be compared", code=1)
    tested = [r for r in complete if "evaluation_query_membership_sha256" in r]
    if tested and len({r["evaluation_query_membership_sha256"] for r in tested}) != 1:
        stop(STEP, "the completed units evaluated different CIR queries", code=1)
    return {"complete": len(complete),
            "verified_complete": len(tested),
            "all_completed_shared_membership": len(tested) == len(complete),
            "evaluation_query_membership_sha256": tested[0]["evaluation_query_membership_sha256"] if tested else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", required=True, help="the run folder (its 25 units are in ablation/runs/)")
    ap.add_argument("--out-dir", help=f"the folder for the batch report, {run_layout.FAIR_SUBSET_BATCH_STATUS} "
                    "(default: <run-root>/ablation)")
    args = ap.parse_args()
    args.out_dir = args.out_dir or run_layout.ablation_dir(args.run_root)

    base = run_layout.ablation_units_dir(Path(args.run_root).expanduser())
    base = (base if base.is_absolute() else paths.REPO_ROOT / base).resolve()
    out = Path(args.out_dir).expanduser()
    out = (out if out.is_absolute() else paths.REPO_ROOT / out).resolve() / run_layout.FAIR_SUBSET_BATCH_STATUS

    records = [record_summary(base, v, s) for s in SEEDS for v in ABLATION_VARIANTS]
    comp = assert_comparable(records)
    complete = sum(r.get("state") == "PASSED_CANDIDATE" for r in records)
    if complete != 25 or comp.get("verified_complete") != 25 or not comp.get("all_completed_shared_membership"):
        stop(STEP, "the 25 fair-subset units did not all pass", code=1)

    report = {
        "classification": "fair-subset ablation: 5 conditions x 5 seeds, CP and CIR units verified",
        "status": "PASSED_CANDIDATE_SOURCE",
        "total_units": 25,
        "completed_units": 25,
        "comparability": comp,
        "tasks": records,
        "limits": [
            "The fair subset is rebuilt by rule from the W/O/S factor split (src/training/rebuild_fair_subset.py).",
            "CP decoder: torch.nn.TransformerDecoderLayer (src/common/standard_decoder.py).",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report, indent=2)
    print(f"[OK] wrote {out}")


if __name__ == "__main__":
    main()
