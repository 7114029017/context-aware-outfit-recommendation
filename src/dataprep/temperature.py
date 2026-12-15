#!/usr/bin/env python3
"""Subjective comfort temperature of every outfit (data-preparation step 4).

    H    = MET * 58.2                                   (W/m^2)
    TSUB = round(33.5 - 3.0*Icl - (0.08 + 0.05*Icl) * H, 1)

The CLO results (src/dataprep/clo_estimate.py and clo_outliers.py) and the MET results (src/dataprep/met_select.py) are
joined on set_id (inner join). A set_id repeated with identical content is kept once; repeated with different content,
it stops the step. Every outfit of the split must appear exactly once (--partial allows a sample).

No value is clipped or removed: extreme temperatures are kept, and each outfit gets flags instead
(temperature_flags_<split>.csv):
  outside_mcintyre   M = 58.2*MET >= 150 W/m^2 or Icl >= 1.5 clo: outside the range in which McIntyre (1978, p. 6)
                     states the simplified equation is accurate (MET 2.6 and above for Compendium values)
  tsub_outside_a16   TSUB below -30 or above 50 degrees C (a sanity range)
  clo_outside_0_3    CLO outside 0-3 clo (the acceptance range of the CLO outlier correction)
The sensitivity analyses repeat the results without the outfits outside McIntyre's range.

Writes to --out-dir (e.g. <data-dir>/temperature): <split>_temperature.json (a list of set_id, total_clo, activity,
met_value, TSUB_target_C; json.dump with indent 2), temperature_flags_<split>.csv and manifest_temperature.json.

Usage:
    python src/dataprep/temperature.py --clo-dir DATA/clo --met-dir DATA/met --out-dir DATA/temperature [--partial]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_jsonl, sha256, write_json  # noqa: E402
from common import paths  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

MCINTYRE_MAX_M = 150.0      # W/m^2 (McIntyre 1978, p. 6)
MCINTYRE_MAX_ICLO = 1.5     # clo
TSUB_MIN_C, TSUB_MAX_C = -30.0, 50.0
CLO_MIN, CLO_MAX = 0.0, 3.0


# ---------------------------------------------------------------- inputs and formula
def load_clo_df(jsonl_path: str) -> pd.DataFrame:
    df = pd.DataFrame(read_jsonl(jsonl_path))
    for k in ["total_clo", "clo", "CLO"]:
        if k in df.columns:
            df = df.rename(columns={k: "total_clo"})
            break
    if "set_id" not in df.columns or "total_clo" not in df.columns:
        raise ValueError(f"{jsonl_path} needs set_id and a CLO field (total_clo / clo / CLO)")
    df["set_id"] = df["set_id"].astype(str)
    df["total_clo"] = df["total_clo"].astype(float)
    return df[["set_id", "total_clo"]]


def load_met_df(json_path: str) -> pd.DataFrame:
    df = pd.read_json(json_path)
    need = {"set_id", "activity", "met_value"}
    if not need.issubset(df.columns):
        raise ValueError(f"{json_path} needs the fields set_id / activity / met_value")
    df["set_id"] = df["set_id"].astype(str)
    df["met_value"] = df["met_value"].astype(float)
    return df[["set_id", "activity", "met_value"]]


def calc_tsub(iclo: float, met: float) -> float:
    H = met * 58.2  # W/m^2
    tsub = 33.5 - 3.0 * iclo - (0.08 + 0.05 * iclo) * H
    return round(tsub, 1)


# ---------------------------------------------------------------- repeated set_ids
def drop_identical_duplicates(df: pd.DataFrame, what: str) -> tuple[pd.DataFrame, int]:
    """Keep the first row of each set_id; stop if a repeated set_id carries different values."""
    dup_mask = df.duplicated("set_id", keep=False)
    if dup_mask.any():
        conflicting = [sid for sid, g in df[dup_mask].groupby("set_id")
                       if len(g.drop_duplicates()) > 1]
        if conflicting:
            stop(STEP, f"{what}: {len(conflicting)} set_id(s) repeated with different values, "
                       f"e.g. {conflicting[:5]}; inspect the file before computing temperatures")
    before = len(df)
    df = df.drop_duplicates("set_id", keep="first").reset_index(drop=True)
    return df, before - len(df)


def flags_for(rec: dict) -> dict:
    iclo, met, tsub = rec["total_clo"], rec["met_value"], rec["TSUB_target_C"]
    m_high = met * 58.2 >= MCINTYRE_MAX_M
    icl_high = iclo >= MCINTYRE_MAX_ICLO
    return {
        "set_id": rec["set_id"],
        "total_clo": iclo,
        "met_value": met,
        "TSUB_target_C": tsub,
        "outside_mcintyre": m_high or icl_high,
        "mcintyre_reason": "+".join(r for r, on in (("MET", m_high), ("CLO", icl_high)) if on),
        "tsub_outside_a16": tsub < TSUB_MIN_C or tsub > TSUB_MAX_C,
        "clo_outside_0_3": not (CLO_MIN <= iclo <= CLO_MAX),
    }


def run_split(split: str, clo_dir: Path, met_dir: Path, out_dir: Path, partial: bool) -> dict:
    clo_path = clo_dir / f"{split}{paths.CLO_RESULTS_SUFFIX}"
    met_path = met_dir / f"{split}{paths.MET_SUFFIX}"
    clo_df, clo_dups = drop_identical_duplicates(load_clo_df(str(clo_path)), f"{clo_path.name}")
    met_df, met_dups = drop_identical_duplicates(load_met_df(str(met_path)), f"{met_path.name}")

    df = clo_df.merge(met_df, on="set_id", how="inner")
    df["TSUB_target_C"] = df.apply(lambda r: calc_tsub(r["total_clo"], r["met_value"]), axis=1)
    records = df[["set_id", "total_clo", "activity", "met_value", "TSUB_target_C"]].to_dict(orient="records")

    split_ids = {str(r["set_id"]) for r in dp.load_split(split)}
    out_ids = [r["set_id"] for r in records]
    foreign = sorted(set(out_ids) - split_ids)
    missing = split_ids - set(out_ids)
    if foreign:
        stop(STEP, f"{split}: {len(foreign)} set_id(s) not in disjoint/{split}.json, e.g. {foreign[:5]}")
    if len(out_ids) != len(set(out_ids)):
        stop(STEP, f"{split}: duplicated set_ids after the join")
    if missing and not partial:
        unmatched_clo = len(set(clo_df["set_id"]) - set(met_df["set_id"]))
        unmatched_met = len(set(met_df["set_id"]) - set(clo_df["set_id"]))
        stop(STEP, f"{split}: {len(missing)} of {len(split_ids)} outfits have no temperature "
                   f"(CLO without MET {unmatched_clo}, MET without CLO {unmatched_met}); "
                   "complete the CLO and MET steps, or pass --partial for a pilot subset")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split}{paths.TEMPERATURE_SUFFIX}"
    write_json(out_path, records, indent=2, end="")

    flags = [flags_for(r) for r in records]
    flag_path = out_dir / f"temperature_flags_{split}.csv"
    with open(flag_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flags[0]) if flags else ["set_id"])
        w.writeheader()
        w.writerows(flags)

    summary = {
        "split": split,
        "outfits_in_split": len(split_ids),
        "records_written": len(records),
        "missing_outfits": len(missing),
        "clo_duplicates_dropped": clo_dups,
        "met_duplicates_dropped": met_dups,
        "outside_mcintyre": sum(f["outside_mcintyre"] for f in flags),
        "tsub_outside_a16": sum(f["tsub_outside_a16"] for f in flags),
        "clo_outside_0_3": sum(f["clo_outside_0_3"] for f in flags),
        "tsub_min": min((r["TSUB_target_C"] for r in records), default=None),
        "tsub_max": max((r["TSUB_target_C"] for r in records), default=None),
        "inputs": {"clo": str(clo_path), "clo_sha256": sha256(clo_path),
                   "met": str(met_path), "met_sha256": sha256(met_path)},
        "output": str(out_path),
        "output_sha256": sha256(out_path),
    }
    print(f"[OK] {split}: {len(records)} outfits -> {out_path} (repeated CLO {clo_dups}, MET {met_dups}; "
          f"outside McIntyre's range {summary['outside_mcintyre']}, TSUB outside -30..50 "
          f"{summary['tsub_outside_a16']}, CLO outside 0-3 {summary['clo_outside_0_3']})")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clo-dir", required=True, type=Path, help="folder with {split}_clo_results.jsonl")
    ap.add_argument("--met-dir", required=True, type=Path, help="folder with {split}_met.json")
    ap.add_argument("--split", nargs="+", default=list(dp.SPLITS), choices=dp.SPLITS)
    ap.add_argument("--out-dir", type=Path, help="output folder, e.g. <data-dir>/temperature (required)")
    ap.add_argument("--partial", action="store_true",
                    help="allow outputs that do not cover the whole split (pilot subsets)")
    args = ap.parse_args(argv)
    dp.require_options(ap, args, "out_dir")

    summaries = [run_split(s, args.clo_dir, args.met_dir, args.out_dir, args.partial) for s in args.split]
    dp.write_manifest(args.out_dir, "temperature", vars(args), {
        "formula": "TSUB = round(33.5 - 3.0*Icl - (0.08 + 0.05*Icl) * (58.2*MET), 1)",
        "flag_rules": {"outside_mcintyre": "58.2*MET >= 150 W/m^2 or Icl >= 1.5",
                       "tsub_outside_a16": "TSUB < -30 or TSUB > 50", "clo_outside_0_3": "CLO < 0 or CLO > 3"},
        "splits": summaries,
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
