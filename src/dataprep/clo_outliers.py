#!/usr/bin/env python3
"""CLO outlier correction for one split (data-preparation step 2).

Rule: on the split's results, Q1 and Q3 of the valid values (present and >= 0) give the bounds
[max(0, Q1 - 1.5 IQR), Q3 + 1.5 IQR] (pandas quantiles, linear interpolation). Every outfit outside them is estimated
again with the CLO step (src/dataprep/clo_estimate.py, seed outfit_seed(seed, "clo", set_id, "outlier")), and
its value is replaced only when the new value lies in 0-3; otherwise the original value stays.

The results file is copied to <results>.bak before anything changes, and is rewritten with one line per set_id in its
original order. The original values and the anomalies are kept as records; the flags never change a value.

Writes to --out-dir (e.g. <data-dir>/clo):
  <split>_clo_results.jsonl       the corrected values (rewritten)
  <split>_clo_results.jsonl.bak   the values before the correction
  clo_outliers_<split>.csv        set_id, original value, new value, adopted, reason
  clo_flags_<split>.csv           final values outside 0-3, outliers that could not be corrected, outfits without a
                                  value
  clo_<split>_outlier_raw.jsonl   the raw model output of every new estimate
  manifest_clo_outliers_<split>.json

Usage:
    python src/dataprep/clo_outliers.py --split valid --out-dir DATA/clo --dry-run    # bounds and outliers only
    python src/dataprep/clo_outliers.py --split valid --out-dir DATA/clo --clo-reference-dir DATA/clo_reference
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from dataprep import clo_estimate as ce  # noqa: E402

import pandas as pd  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import append_jsonl, read_jsonl, write_csv  # noqa: E402
from common import paths  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages


def iqr_bounds(all_results: list[dict]) -> dict:
    """The bounds and the outliers of the results (pandas quantile, linear interpolation)."""
    df = pd.DataFrame(all_results)
    df["total_clo"] = pd.to_numeric(df["total_clo"], errors='coerce')
    cleaned_df = df.dropna(subset=['total_clo'])
    cleaned_df = cleaned_df[cleaned_df['total_clo'] >= 0]
    clo_values = cleaned_df["total_clo"]

    q1, q3 = clo_values.quantile(0.25), clo_values.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - (1.5 * iqr)
    upper_bound = q3 + (1.5 * iqr)
    lower_bound = max(0, lower_bound)  # a CLO value is never negative

    outliers_df = df[(df["total_clo"] < lower_bound) | (df["total_clo"] > upper_bound)]
    return {"df": df, "n_rows": len(df), "n_valid": len(cleaned_df), "q1": float(q1), "q3": float(q3),
            "iqr": float(iqr), "lower": float(lower_bound), "upper": float(upper_bound), "outliers": outliers_df}


def flag_rows(final: dict, outlier_rows: list[list], attempted_without_value: set) -> list[list]:
    """Anomaly flags of the final values; the values themselves are not changed."""
    not_corrected = {r[0] for r in outlier_rows if not r[3]}
    rows = []
    for sid, value in final.items():
        flags = []
        if value is None or not ce.is_finite_num(value):
            flags.append("no_value")
        elif not (0.0 <= float(value) <= 3.0):
            flags.append("outside_0_3")
        if sid in not_corrected:
            flags.append("outlier_not_corrected")
        if flags:
            rows.append([sid, value, ";".join(flags)])
    for sid in sorted(attempted_without_value - set(final)):
        rows.append([sid, "", "parse_failed_no_value"])
    return rows


def reestimate_outliers(outlier_ids: list[str], results_map: dict[str, dict], records_map: dict[str, dict], split: str,
                        seed: int, raw_path: Path) -> tuple[list[list], int, int]:
    """Estimates every outlier again (attempt "outlier", each answer appended to raw_path) and adopts a new value
    within 0-3 into results_map; returns the rows of clo_outliers_<split>.csv and the numbers corrected and not
    corrected."""
    from tqdm import tqdm
    corrected_count = failed_count = 0
    rows = []
    print("--- estimating the outliers again ---")
    for sid in tqdm(outlier_ids, desc="outliers"):
        original_clo = results_map[sid].get("total_clo")
        original_record = records_map.get(sid)
        if not original_record:
            tqdm.write(f"[WARN] set_id {sid} is not in {split}.json; skipped")
            rows.append([sid, original_clo, "", False, "missing_record"])
            continue
        res = ce.estimate_outfit(-1, original_record, seed=seed, attempt="outlier")
        append_jsonl(raw_path, res)
        new_clo = res.get("total_clo")
        if new_clo is not None and 0.0 <= new_clo <= 3.0:
            results_map[sid]["total_clo"] = new_clo
            corrected_count += 1
            rows.append([sid, original_clo, new_clo, True, "corrected"])
            tqdm.write(f"corrected: {sid} ({original_clo:.2f} -> {new_clo:.2f})")
        else:
            failed_count += 1
            reason = "reinference_failed" if new_clo is None else "new_value_outside_0_3"
            rows.append([sid, original_clo, "" if new_clo is None else new_clo, False, reason])
            tqdm.write(f"not corrected: {sid} ({original_clo:.2f}, new: {new_clo or 'none'})")
    return rows, corrected_count, failed_count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=dp.SPLITS)
    ap.add_argument("--out-dir", type=Path, help="folder of the CLO results, e.g. <data-dir>/clo (required)")
    # dest "results": the manifest records the arguments by these names (manifest_clo_outliers_<split>.json)
    ap.add_argument("--results-file", dest="results", metavar="RESULTS_FILE", type=Path,
                    help="results file (default <out-dir>/<split>_clo_results.jsonl)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-dir", help="Gemma 3 4B IT folder (default: .local/gemma3_4b_root.txt or $GEMMA3_4B_DIR)")
    ap.add_argument("--dry-run", action="store_true", help="bounds and outlier list only; no model, no changes")
    ap.add_argument("--clo-reference-dir", type=Path, default=None,
                    help="CLO reference tables, as given to clo_estimate.py (default: clo_reference/ next to "
                         "--out-dir)")
    args = ap.parse_args()
    dp.require_options(ap, args, "out_dir")
    ce.reference_dir(args)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path: Path = (args.results or out_dir / f"{args.split}{paths.CLO_RESULTS_SUFFIX}").resolve()
    print(f"--- outliers of {results_path} ---")
    all_results = read_jsonl(results_path, missing=[], partial=True)
    if not all_results:
        stop(STEP, "the results file is missing or empty")
    if "total_clo" not in all_results[0]:
        stop(STEP, "the results file has no 'total_clo' field")

    st = iqr_bounds(all_results)
    outliers_df = st["outliers"]
    print(f"rows: {st['n_rows']}")
    print(f"valid values used for the bounds: {st['n_valid']}")
    print(f"outliers: {len(outliers_df)} (bounds {st['lower']:.2f} ~ {st['upper']:.2f})")

    # one entry per set_id; when a set_id has several lines, the last one counts
    results_map = {str(res["set_id"]): res for res in all_results}
    order = list(dict.fromkeys(str(res["set_id"]) for res in all_results))
    outlier_ids = list(dict.fromkeys(str(s) for s in outliers_df["set_id"]))
    raw_attempts = read_jsonl(out_dir / f"clo_{args.split}{paths.RAW_SUFFIX}", missing=[], partial=True)
    attempted_without_value = {str(r.get("set_id")) for r in raw_attempts} - set(results_map)

    if args.dry_run:
        rows = [[sid, results_map[sid].get("total_clo"), "", False, "dry_run"] for sid in outlier_ids]
        write_csv(out_dir / f"clo_outliers_{args.split}.csv",
                  ["set_id", "original_clo", "new_clo", "adopted", "reason"], rows, lineterminator="\r\n",
                  make_parent=False)
        print(f"[DRY-RUN] {len(outlier_ids)} outliers (bounds {st['lower']:.4f} ~ {st['upper']:.4f}, "
              f"Q1 {st['q1']:.4f}, Q3 {st['q3']:.4f}) -> {out_dir / f'clo_outliers_{args.split}.csv'}")
        return

    # backup before any change, so an interrupted correction can start again from the original values
    backup = dp.clo_backup(results_path)
    shutil.copy(results_path, backup)
    print(f"backup: {backup}")

    model_dir = dp.model_dir("gemma3_4b_root.txt", "GEMMA3_4B_DIR", args.model_dir)
    ce.use_reference_dir(args.clo_reference_dir)
    ce.setup_clo(args.split, out_dir, model_dir, load_model=True)
    records_map = {str(rec["set_id"]): rec for rec in dp.load_split(args.split)}
    raw_path = dp.clo_outlier_raw(out_dir, args.split)

    rows, corrected_count, failed_count = reestimate_outliers(outlier_ids, results_map, records_map, args.split,
                                                              args.seed, raw_path)

    # the corrected values, one line per set_id in the original order
    with open(results_path, "w", encoding="utf-8") as f:
        for sid in order:
            f.write(json.dumps(results_map[sid], ensure_ascii=False) + "\n")
    print("results file rewritten")

    write_csv(out_dir / f"clo_outliers_{args.split}.csv",
              ["set_id", "original_clo", "new_clo", "adopted", "reason"], rows, lineterminator="\r\n",
              make_parent=False)
    final = {sid: results_map[sid].get("total_clo") for sid in order}
    flags = flag_rows(final, rows, attempted_without_value)
    write_csv(out_dir / f"clo_flags_{args.split}.csv", ["set_id", "total_clo", "flags"], flags, lineterminator="\r\n",
              make_parent=False)

    print("\n--- summary ---")
    print(f"corrected: {corrected_count}")
    print(f"not corrected: {failed_count}")
    dp.write_manifest(out_dir, f"clo_outliers_{args.split}", vars(args), extra={
        "model_dir": str(model_dir),
        "bounds": {k: st[k] for k in ("n_rows", "n_valid", "q1", "q3", "iqr", "lower", "upper")},
        "counts": {"outliers": len(outlier_ids), "corrected": corrected_count, "not_corrected": failed_count,
                   "flagged": len(flags)},
        "seed_rule": "outfit_seed(seed, 'clo', set_id, 'outlier')",
        "outputs": {"results": str(results_path), "backup": str(backup), "raw": str(raw_path)},
    })


if __name__ == "__main__":
    main()
