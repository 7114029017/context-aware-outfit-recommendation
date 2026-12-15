#!/usr/bin/env python3
"""Checks for src/analyses/extensions/temperature_sensitivity.py (CPU; needs a data folder and a run).

1. Fair subset of a run (TORS_TEST_RUN, else the newest runs/full_* folder): the per-query hits of all 25 units
   average to their stored recalls, and the all-query stage-1 deltas and raw p-values equal the run's Table T04
   (Recall@10/30/50).
2. Main comparison on synthetic per-query files: a planted effect that exists only inside the formula's range is
   found inside the range and diluted on all queries; queries outside the range are excluded.
Without TORS_DATA_DIR every check is skipped; without a run, check 1 is skipped.

Run: python tests/analyses/test_temperature_sensitivity.py
"""
from __future__ import annotations

import csv
import json
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402

from common.units import MAIN_VARIANTS, SEEDS  # noqa: E402
from dataprep.temperature import flags_for  # noqa: E402
sys.path.insert(0, str(REPO / "tests"))
from helpers import check, find_run, finish, run, skip  # noqa: E402

TOOL = REPO / "src" / "analyses" / "extensions" / "temperature_sensitivity.py"
STAGE1_TABLE = Path("ablation") / "summary" / "cir_original_vs_context.csv"


def test_run_fair_subset() -> None:
    run_root = find_run(lambda p: (p / STAGE1_TABLE).is_file())
    if run_root is None:
        skip("fair subset: no run with ablation/summary/cir_original_vs_context.csv (TORS_TEST_RUN)")
        return
    out = Path(tempfile.mkdtemp(prefix="ts_run_")) / "temperature_sensitivity"  # no main_cir_per_query/ next to it
    proc = run(TOOL, "--run-root", run_root, "--out-dir", out)
    check(f"fair subset of {run_root.name}: runs", proc.returncode == 0, proc.stderr[-300:])
    if proc.returncode:
        return
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    stored = manifest["per_query_hits_average_to_stored_recalls"]
    check("fair subset: 25 units, hits average to the stored recalls",
          len(stored) == 25 and all(v is True for v in stored.values()))
    mine = {r["metric"]: r for r in csv.DictReader((out / "comparisons.csv").open(encoding="utf-8"))
            if r["comparison"] == "stage1" and r["scope"] == "all"}
    cir_table = run_root / "ablation" / "summary" / "cir_original_vs_context.csv"
    same = True
    for r in csv.DictReader(cir_table.open(encoding="utf-8-sig")):
        m = mine["recall_at_" + r["Metric"].split("@")[1]]
        same &= f"{float(m['delta_mean']):+.4f}" == r["Δ"]
        if r["Raw p"].startswith("<"):
            same &= float(m["p_value"]) < 0.001
        else:
            same &= f"{float(m['p_value']):.4f}" == r["Raw p"]
    check("fair subset: stage-1 deltas and raw p equal the run's Table T04", same)


def test_synthetic_main() -> None:
    temps = json.loads((paths.temperature_dir() / "test_temperature.json").read_text(encoding="utf-8"))
    seen, inside, outside = set(), [], []
    for r in temps:
        sid = str(r["set_id"])
        if sid in seen:
            continue
        seen.add(sid)
        (outside if flags_for(r)["outside_mcintyre"] else inside).append(sid)
    rng = random.Random(0)
    q_in, q_out = rng.sample(inside, 400), rng.sample(outside, 400)
    root = Path(tempfile.mkdtemp(prefix="ts_main_"))  # a run without fair-subset units
    details = run_layout.analysis_dir(root, "extensions", "main_cir_per_query")
    for variant in MAIN_VARIANTS:
        for seed in SEEDS:
            d = details / f"{variant}_seed{seed}"
            d.mkdir(parents=True)
            with (d / "detail_cir_main.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["run_tag", "seed", "set_id", "target_item_id", "target_item_fg", "rank",
                            "hit@1", "hit@3", "hit@5", "hit@10", "hit@30", "hit@50", "top10_ids"])
                for sid in q_in + q_out:
                    # context gains only inside the range: rank 5 instead of 40 for a quarter of the queries
                    good = variant == "context" and sid in q_in and (hash((sid, seed)) % 4 == 0)
                    rank = 5 if good else 40
                    w.writerow(["full_retrain", seed, sid, 1, "x", rank,
                                *(int(rank <= k) for k in (1, 3, 5, 10, 30, 50)), "[]"])
    out = run_layout.analysis_dir(root, "extensions", "temperature_sensitivity")
    proc = run(TOOL, "--run-root", root, "--out-dir", out)
    check("synthetic main: runs", proc.returncode == 0, proc.stderr[-300:])
    if proc.returncode:
        return
    rows = {(r["scope"], r["metric"]): r for r in csv.DictReader((out / "comparisons.csv").open(encoding="utf-8"))
            if r["comparison"] == "main"}
    d_all = float(rows[("all", "recall_at_5")]["delta_mean"])
    d_in = float(rows[("in_range", "recall_at_5")]["delta_mean"])
    check("synthetic main: effect inside the range about twice the all-query effect", abs(d_in - 2 * d_all) < 1e-9,
          f"{d_in:.4f} vs {d_all:.4f}")
    units = [r for r in csv.DictReader((out / "per_unit_recalls.csv").open(encoding="utf-8")) if r["kind"] == "main"]
    check("synthetic main: 800 queries, 400 inside the range",
          {r["queries"] for r in units if r["scope"] == "all"} == {"800"} and
          {r["queries"] for r in units if r["scope"] == "in_range"} == {"400"})


def main() -> int:
    if paths.data_dir() is None:
        skip("every check: set TORS_DATA_DIR to the data folder")
        return 0
    test_run_fair_subset()
    test_synthetic_main()
    return finish()


if __name__ == "__main__":
    sys.exit(main())
