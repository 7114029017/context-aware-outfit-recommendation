"""The fair-subset row-level details of the secondary analyses: whether the run's 25 fair-subset units have their
per-query CIR results, with the row count, Hit@10 and ranks of each. The subgroup and case values are recomputed by
the supplementary run analyses (supplementary/run_level_analyses.py).

Writes fair_subset_rank_summary.csv under <out>/case_analysis/. matrix.py runs it.
"""
from __future__ import annotations

import statistics
from pathlib import Path

from analyses.secondary.shared import integer, matrix_row
from common import run_layout
from common import paths
from common.io import read_csv, relative_path, write_rows

def run_case(out_root, polyvore_root, fair_subset_dir=None):
    """The row-level details of the run's 25 fair-subset units (presence and row counts)."""
    out = out_root / "case_analysis"
    out.mkdir(parents=True, exist_ok=True)
    fair_root = Path(fair_subset_dir).expanduser().resolve() if fair_subset_dir else None
    fair = sorted(fair_root.glob(f"{run_layout.UNIT_PATTERN}/{run_layout.DETAIL_CIR_SUBSET}")) if fair_root else []
    summary = []
    for p in fair:
        variant, seed = p.parent.name.rsplit("_seed", 1)
        rows = read_csv(p)
        ranks = [integer(r["rank"]) for r in rows]
        hits = [integer(r["hit@10"]) for r in rows]
        summary.append({
            "variant": variant, "seed": int(seed), "n": len(rows),
            "hit10": statistics.mean(hits),
            "mean_rank": statistics.mean(ranks),
            "median_rank": statistics.median(ranks),
        })
    if summary:
        write_rows(out / run_layout.FAIR_SUBSET_RANK_SUMMARY, summary)
    run_ids = (fair_root.parent / run_layout.FAIR_SUBSET_RECONSTRUCTION / run_layout.FAIR_SUBSET_IDS
               if fair_root else None)
    details = {
        "fresh_fair_subset_detail_files": len(fair),
        "images_available": (polyvore_root / paths.IMAGES).is_dir(),
        "fair_subset_ids_file_checked": (relative_path(run_ids, paths.REPO_ROOT, resolve=True, outside="name")
                                         if run_ids and run_ids.is_file() else None),
    }
    return matrix_row(
        "case_analysis",
        "partial",
        f"Row-level details of this run's fair subset (rebuilt from its own factor split): {len(fair)}/25. "
        "This step checks presence and row counts only; the subgroup and case values are recomputed by the "
        "supplementary run analyses (run_level_analyses.py).",
        [relative_path(out / run_layout.FAIR_SUBSET_RANK_SUMMARY, paths.REPO_ROOT,
                       resolve=True, outside="name")] if summary else [],
        details,
    )
