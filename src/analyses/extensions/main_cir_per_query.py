#!/usr/bin/env python3
"""Per-query CIR results of the 10 main units of a completed full run (GPU).

The full run's main evaluation (src/training/evaluate_main_unit.py) saved only
Recall@k for each unit. This step evaluates the 10 main CIR checkpoints again
with the same evaluator (src/training/model/evaluate_cir.py), the same
working-copy setup (standard decoder layer, feature and data links) and the
same arguments, and adds --save-detail, which writes the rank, hits and top-10
items of each of the 9,311 queries. Each unit must reproduce the run's stored
results_cir.csv exactly, and its per-query hits must average to those recalls.
The run folder is only read.

The runs evaluated on CUDA with float16 autocast. A CPU evaluation runs in
float32 and is not expected to match; it is accepted only with --eval-device
cpu and is then marked as a check run. --subset-ids FILE restricts the queries
(and the candidate pools, as the evaluator does) for a quick plumbing test;
such a run is never compared with the stored results.

Usage:
    python src/analyses/extensions/main_cir_per_query.py --run-root RUN [--out-dir DIR] [--units original_seed1,...]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from analyses.shared import same_data_source, MAIN_UNITS, start_reevaluation

from common import model_copy  # noqa: E402
from common import run_layout  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256, write_json  # noqa: E402
from common.units import CIR_METRICS  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

HITS = ("hit@1", "hit@3", "hit@5", "hit@10", "hit@30", "hit@50")


def stored_recalls(path: Path, variant: str, seed: int) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["variant"] == variant and int(r["seed"]) == seed
                and r["subset_tag"] == "all" and r.get("run_tag") == "full_retrain"]
    if len(rows) != 1:
        stop(STEP, f"expected one full_retrain row in {path}, found {len(rows)}")
    return {k: rows[0][k] for k in CIR_METRICS}


def evaluate_unit(run_root: Path, unit: str, polyvore: Path, out: Path, device: str, subset_ids: Path | None) -> dict:
    variant, outfit_feat = MAIN_UNITS[unit]
    seed = int(unit.rsplit("seed", 1)[1])
    unit_dir = run_layout.main_dir(run_root) / unit
    training = json.loads((unit_dir / run_layout.FULL_TRAIN_MANIFEST).read_text(encoding="utf-8"))
    ckpt = unit_dir / run_layout.CIR_BEST_CKPT
    if training.get("status") != "passed" or int(training.get("seed", -1)) != seed:
        stop(STEP, f"{unit}: training manifest is not a passed seed-{seed} unit")
    same_data_source(training, unit_dir)
    if sha256(ckpt) != training.get("cir_checkpoint_sha256"):
        stop(STEP, f"{unit}: CIR checkpoint SHA-256 differs from its training manifest")
    target = out / unit
    target.mkdir(parents=True, exist_ok=True)
    detail = target / run_layout.DETAIL_CIR_MAIN
    # The same working copy as src/training/evaluate_main_unit.py.
    with model_copy.temporary_copy("main_cir_per_query_", polyvore, training=False, cpu=device == "cpu") as work:
        exp = work.exp
        model_copy.link_checkpoints(exp, variant, seed, {"cir": ckpt}, subset=bool(subset_ids))
        cmd = [sys.executable, "evaluate_cir.py", "--seed", str(seed), "--exp-root", str(exp), "--variant", variant,
               "--outfit-feat-name", outfit_feat, "--run-tag", "full_retrain", "--save-detail",
               "--detail-file", str(detail)]
        if subset_ids:
            cmd += ["--subset-ids-path", str(subset_ids)]
        print(f"[MAIN CIR PER QUERY] {unit} on {device}", flush=True)
        model_copy.stream(cmd, work.src, target / run_layout.CIR_EVALUATE_LOG, echo=False)
        shutil.copy2(model_copy.results_file(exp, "cir"), target / run_layout.RESULTS_CIR)

    recalls = stored_recalls(target / run_layout.RESULTS_CIR, variant, seed) if not subset_ids else None
    with detail.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    hits_match = bool(recalls) and all(sum(int(r[h]) for r in rows) / n == float(recalls[k])
                                       for h, k in zip(HITS, CIR_METRICS))
    rank_ok = all((int(r["rank"]) <= int(h[4:])) == bool(int(r[h])) for r in rows for h in HITS)
    record = {"unit": unit, "seed": seed, "variant": variant, "device": device, "queries": n,
              "cir_checkpoint_sha256": training["cir_checkpoint_sha256"], "detail_sha256": sha256(detail),
              "hits_equal_ranks": rank_ok, "subset_ids": str(subset_ids) if subset_ids else None}
    if recalls is not None:
        stored = stored_recalls(run_layout.evaluation_dir(unit_dir) / run_layout.RESULTS_CIR, variant, seed)
        record.update({"recalls": recalls, "recalls_equal_stored": recalls == stored,
                       "hits_average_to_recalls": hits_match})
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, required=True, help="completed full run folder with the checkpoints")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <run>/extensions/main_cir_per_query")
    parser.add_argument("--polyvore-root", default=None)
    parser.add_argument("--units", default=",".join(MAIN_UNITS), help="comma-separated, e.g. original_seed1")
    parser.add_argument("--eval-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--subset-ids", type=Path, default=None, help="plumbing test only: a file of set IDs")
    args = parser.parse_args()
    paths.require_data_dir("the per-query CIR evaluation")

    torch, run_root, out, polyvore = start_reevaluation("main_cir_per_query", args.eval_device, args.run_root,
                                                        args.out_dir, args.polyvore_root)
    units = [u.strip() for u in args.units.split(",") if u.strip()]
    unknown = [u for u in units if u not in MAIN_UNITS]
    if unknown:
        stop(STEP, f"unknown units: {unknown}")

    records = [evaluate_unit(run_root, u, polyvore, out, args.eval_device, args.subset_ids) for u in units]
    exact = all(r.get("recalls_equal_stored") and r.get("hits_average_to_recalls") and r["hits_equal_ranks"]
                for r in records)
    status = ("check_only" if args.subset_ids or args.eval_device == "cpu" else "passed" if exact else "failed")
    write_json(out / "manifest.json", {"run": run_root.name, "status": status, "units": records,
                                       "torch": torch.__version__, "cuda_device": (torch.cuda.get_device_name(0)
                                       if args.eval_device == "cuda" else None)}, indent=1)
    for r in records:
        print(f"[MAIN CIR PER QUERY] {r['unit']}: {r['queries']} queries; recalls equal stored: "
              f"{r.get('recalls_equal_stored')}; hits average to recalls: {r.get('hits_average_to_recalls')}")
    print(f"[MAIN CIR PER QUERY] {status}: {out}")
    if status == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
