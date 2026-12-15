#!/usr/bin/env python3
"""QA and freeze of a data-preparation run (the data folder TORS_DATA_DIR), before the factor split, the training
and the LLM judges.

The data preparation (steps 0-5) is checked and frozen before anything downstream starts: the 35,140 outfits complete
and without duplicates, the temperature at the start of every description equal to the computed one, then the data
version, the file hashes and the settings fixed. The later steps read only a frozen, unchanged data folder.

  qa        the checks below; writes nothing. Exit 0 when every check passes, 1 otherwise.
  freeze    qa, and only when it passes writes freeze/ in the data folder:
              SHA256SUMS                  every file of steps 0-5: met_list/, clo_reference/, clo/ (with the
                                          collages), met/, temperature/, describe/, .done/, manifest_reuse_met.json
              data_freeze_manifest.json   QA results, settings and versions, distributions, file count
              data_freeze_summary.md      the summary
              activity_distribution.csv   the activities chosen by the MET step, overall and per split
              legacy_comparison.csv       with --legacy-data-dir: CLO and temperature of every outfit against a run made
                                          with the thesis's CLO tables (the legacy comparison)
            and makes the frozen files and its own outputs read-only. Exit 0 frozen, 1 QA failed, 2 already frozen.
  check     the frozen files are unchanged and no file was added to the frozen folders.
            Exit 0 unchanged, 1 changed, 2 not frozen.
  require   the same check for a later step (--what NAME): exit 3 unless the folder is frozen and unchanged;
            TORS_ALLOW_UNFROZEN=1 lets it go on with a warning (tests only).
            check and require take --published-data (or TORS_PUBLISHED_DATA=1): the published data folder leaves
            out the collages (Polyvore photos), the MET list and the CLO tables (their sources may not be
            distributed), so these files are not checked and may be missing; every other frozen file is checked as
            usual. The judges and the human audit read the collages and check every file.
  unfreeze  only before the formal runs start: restores write permission and moves freeze/ to
            freeze_revoked_<UTC>/ with the reason (--reason).

QA (every outfit of the three Polyvore disjoint splits, or of --ids-dir for a test subset):
  - all steps 0-5 finished (.done markers);
  - the MET candidate list has the 459 entries of the rule and no activity with two MET values;
  - CLO, MET, temperature, the temperature flags and the descriptions: every outfit exactly once, nothing else;
    every CLO a number; every activity in the list with the list's MET value; every temperature record has the
    outfit's CLO and MET and the comfort equation gives its TSUB; the flags follow the rules of temperature.py;
  - every description is non-empty, equals the one in its split file and starts with "<TSUB>° C, " of its outfit;
  - every outfit has its collage (clo/collages_<split>_demo, read by the judges and the human audit);
  - the step manifests agree with the files: one CLO table for all CLO and outlier steps (the run's own clo_reference/
    when there is one, else the thesis's tables), the MET step used this list, the temperatures were computed from
    these CLO and MET files, the descriptions from these temperature files, and copied MET files (reuse_met.py) are
    unchanged.

The later steps run the check of require before they load a model (require_frozen in src/dataprep/shared.py):
src/dataprep/wos_split.py and encode_context.py, the judge steps, the human-audit sampling, and
scripts/level3_full_rebuild.sh (through require). Pilots (--limit, --ids, --dry-run) are exempt, and --allow-unfrozen
exempts one test run.

Usage:
    TORS_DATA_DIR=DATA python src/dataprep/data_freeze.py qa
    TORS_DATA_DIR=DATA python src/dataprep/data_freeze.py freeze [--legacy-data-dir LEGACY_DATA]
    TORS_DATA_DIR=DATA python src/dataprep/data_freeze.py check [--published-data]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import stat
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from dataprep.shared import (FREEZE_DIR, FREEZE_MANIFEST, PUBLISHED_DATA_ENV, SUMS, frozen_files,  # noqa: E402
                             hash_all, repo_rel, require_frozen, unchanged_text, verify)
from common import paths  # noqa: E402
from common.io import read_json, read_jsonl, sha256, utc_now, utc_stamp, write_json  # noqa: E402
from common.stats import pearson  # noqa: E402

SPLITS = dp.SPLITS
MARKERS = (paths.MET_LIST_FOLDER,
           *(f"{step}_{s}" for s in SPLITS for step in ("clo", "clo_check", "clo_outliers", "met")),
           "temperature", *(f"describe_{s}" for s in SPLITS), "describe_merge")
SPLIT_SIZES = {"train": 16995, "valid": 3000, "test": 15145}
FULL_LIST_ENTRIES = 459  # the rule applied to all 1,111 Compendium activities
FLAG_NAMES = ("outside_mcintyre", "tsub_outside_a16", "clo_outside_0_3")
# ---------------------------------------------------------------- small helpers
def read_json_object(path: Path) -> tuple[dict, list[str]]:
    """A JSON object and the keys it repeats (json.load would keep only the last value of a repeated key)."""
    repeated: list[str] = []

    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                repeated.append(k)
            out[k] = v
        return out
    with open(path, encoding="utf-8") as f:
        data = json.load(f, object_pairs_hook=pairs)
    return data, repeated


def finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def keyed(rows: list[dict]) -> tuple[dict, list[str]]:
    """{set_id: first record} and the set_ids that appear more than once."""
    out, repeated = {}, []
    for r in rows:
        k = str(r.get("set_id"))
        if k in out:
            repeated.append(k)
        else:
            out[k] = r
    return out, repeated


def add_problem(problem: str | None, text: str) -> str:
    """The problems found so far (None: none) with text added, "; " between them."""
    return (problem + "; " if problem else "") + text


def coverage_problem(have: dict, repeated: list[str], expected: list[str]) -> str | None:
    """None when every expected outfit appears exactly once and nothing else does."""
    wanted = set(expected)
    missing = [k for k in expected if k not in have]
    extra = [k for k in have if k not in wanted]
    problems = []
    if missing:
        problems.append(f"{len(missing)} missing (e.g. {missing[:3]})")
    if repeated:
        problems.append(f"{len(repeated)} repeated (e.g. {repeated[:3]})")
    if extra:
        problems.append(f"{len(extra)} not in the split (e.g. {extra[:3]})")
    return "; ".join(problems) or None


def numbers(values: list[float]) -> dict:
    """n, mean, SD and nearest-rank percentiles."""
    v = sorted(values)
    n = len(v)
    if not n:
        return {"n": 0}
    q = lambda p: v[min(n - 1, max(0, int(round(p * (n - 1)))))]  # noqa: E731
    return {"n": n, "mean": round(statistics.fmean(v), 4), "sd": round(statistics.pstdev(v), 4) if n > 1 else 0.0,
            "min": v[0], "p05": q(.05), "p25": q(.25), "median": q(.5), "p75": q(.75), "p95": q(.95), "max": v[-1]}


def pearson_4dp(x: list[float], y: list[float]) -> float | None:
    """The Pearson correlation rounded to four decimals, as the summary writes it; None when undefined."""
    r = pearson(x, y)
    return None if r is None else round(r, 4)


def set_writable(path: Path, writable: bool) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IWUSR if writable else mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, check: str, ok: bool, detail: str) -> None:
        self.checks.append({"check": check, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {check}: {detail}")

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c["ok"] for c in self.checks)


# ---------------------------------------------------------------- QA
def expected_ids(ids_dir: Path | None) -> dict[str, list[str]]:
    out = {}
    for s in SPLITS:
        ids = [str(r["set_id"]) for r in dp.load_split(s)]
        if ids_dir is not None:
            wanted = {line.strip() for line in (ids_dir / f"{s}.txt").read_text(encoding="utf-8").splitlines()
                      if line.strip()}
            ids = [i for i in ids if i in wanted]
        out[s] = ids
    return out


def qa_outfits(rep: Report, exp: dict[str, list[str]], ids_dir: Path | None) -> list[str]:
    """Check "outfits": no outfit in two splits and, without --ids-dir, the sizes of the three splits; returns every
    outfit ID, split by split."""
    all_ids = [k for s in SPLITS for k in exp[s]]
    in_two = len(all_ids) - len(set(all_ids))
    sizes_ok = ids_dir is not None or all(len(exp[s]) == SPLIT_SIZES[s] for s in SPLITS)
    rep.add("outfits", in_two == 0 and sizes_ok,
            f"{len(all_ids):,} (train {len(exp['train']):,}, valid {len(exp['valid']):,}, test {len(exp['test']):,})"
            + (" of --ids-dir" if ids_dir is not None else "") + (f"; {in_two} in two splits" if in_two else ""))
    return all_ids


def qa_met_candidates(rep: Report, data_dir: Path) -> dict:
    """Check "MET candidate list": its entries and no activity with two MET values; returns activity -> MET value."""
    list_path = data_dir / paths.MET_LIST_FOLDER / paths.MET_CANDIDATES_FILE
    entries = read_json(list_path) if list_path.is_file() else []
    a2m = {e["ActivityDescription"]: e["METValue"] for e in entries if "ActivityDescription" in e}
    conflicting = sorted({e["ActivityDescription"] for e in entries
                          if a2m.get(e["ActivityDescription"]) != e["METValue"]})
    rep.add("MET candidate list", len(entries) == FULL_LIST_ENTRIES and not conflicting,
            f"{len(entries)} entries ({len(a2m)} distinct activities; expected {FULL_LIST_ENTRIES} entries)"
            + (f"; activities with two MET values: {conflicting[:3]}" if conflicting else ""))
    return a2m


def qa_clo(rep: Report, data_dir: Path, exp: dict[str, list[str]]) -> dict[str, float]:
    """Check "CLO <split>": every outfit once, each with a numeric CLO; returns outfit ID -> CLO."""
    clo: dict[str, float] = {}
    for s in SPLITS:
        path = data_dir / paths.CLO_FOLDER / f"{s}{paths.CLO_RESULTS_SUFFIX}"
        have, repeated = keyed(read_jsonl(path, missing=[], partial=True)) if path.is_file() else ({}, [])
        problem = coverage_problem(have, repeated, exp[s]) if path.is_file() else f"{path.name} not found"
        not_number = [k for k, r in have.items() if not finite(r.get("total_clo"))]
        if not_number:
            problem = add_problem(problem, f"{len(not_number)} without a numeric CLO (e.g. {not_number[:3]})")
        rep.add(f"CLO {s}", problem is None, problem or f"{len(have):,} outfits, each once, each with a value")
        clo.update({k: float(r["total_clo"]) for k, r in have.items() if finite(r.get("total_clo"))})
    return clo


def qa_met(rep: Report, data_dir: Path, exp: dict[str, list[str]], a2m: dict) -> dict[str, dict]:
    """Check "MET <split>": every outfit once, its activity and MET value from the list; returns outfit ID -> record."""
    met: dict[str, dict] = {}
    for s in SPLITS:
        path = data_dir / paths.MET_FOLDER / f"{s}{paths.MET_SUFFIX}"
        have, repeated = keyed(read_json(path)) if path.is_file() else ({}, [])
        problem = coverage_problem(have, repeated, exp[s]) if path.is_file() else f"{path.name} not found"
        off = [k for k, r in have.items() if r.get("activity") not in a2m]
        wrong = [k for k, r in have.items() if r.get("activity") in a2m and r.get("met_value") != a2m[r["activity"]]]
        for label, ids in (("activity not in the list", off), ("MET value not the list's", wrong)):
            if ids:
                problem = add_problem(problem, f"{len(ids)} {label} (e.g. {ids[:3]})")
        rep.add(f"MET {s}", problem is None,
                problem or f"{len(have):,} outfits, each once, activities and MET values from the list")
        met.update(have)
    return met


def qa_temperatures(rep: Report, data_dir: Path, exp: dict[str, list[str]], clo: dict[str, float],
                    met: dict[str, dict]) -> dict[str, dict]:
    """Check "temperature <split>": every outfit once, with the CLO and MET of the step outputs and the TSUB of the
    comfort equation; returns outfit ID -> record."""
    from dataprep import temperature as tp  # noqa: E402  (equation (2))
    temps: dict[str, dict] = {}
    for s in SPLITS:
        path = data_dir / paths.TEMPERATURE_FOLDER / f"{s}{paths.TEMPERATURE_SUFFIX}"
        have, repeated = keyed(read_json(path)) if path.is_file() else ({}, [])
        problem = coverage_problem(have, repeated, exp[s]) if path.is_file() else f"{path.name} not found"
        inputs, formula = [], []
        for k, r in have.items():
            m = met.get(k)
            if (clo.get(k) != r.get("total_clo") or m is None
                    or (m.get("activity"), m.get("met_value")) != (r.get("activity"), r.get("met_value"))):
                inputs.append(k)
            elif (not finite(r.get("TSUB_target_C"))
                  or r["TSUB_target_C"] != tp.calc_tsub(r["total_clo"], r["met_value"])):
                formula.append(k)
        for label, ids in (("with a CLO or MET other than the step outputs", inputs),
                           ("whose TSUB is not the comfort equation", formula)):
            if ids:
                problem = add_problem(problem, f"{len(ids)} {label} (e.g. {ids[:3]})")
        rep.add(f"temperature {s}", problem is None,
                problem
                or f"{len(have):,} outfits, each once, CLO and MET of the step outputs, TSUB = the comfort equation")
        temps.update(have)
    return temps


def qa_temperature_flags(rep: Report, data_dir: Path, exp: dict[str, list[str]],
                         temps: dict[str, dict]) -> dict[str, dict]:
    """Check "temperature flags <split>": every outfit once, its flags as temperature.py computes them; returns outfit
    ID -> row."""
    from dataprep import temperature as tp  # noqa: E402  (the flag rules)
    flags: dict[str, dict] = {}
    for s in SPLITS:
        path = data_dir / paths.TEMPERATURE_FOLDER / f"temperature_flags_{s}.csv"
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as f:
                have, repeated = keyed(list(csv.DictReader(f)))
        else:
            have, repeated = {}, []
        problem = coverage_problem(have, repeated, exp[s]) if path.is_file() else f"{path.name} not found"
        wrong = [k for k, r in have.items() if k in temps
                 and any(str(tp.flags_for(temps[k])[name]) != r.get(name) for name in FLAG_NAMES)]
        if wrong:
            problem = add_problem(problem, f"{len(wrong)} flags not those of temperature.py (e.g. {wrong[:3]})")
        rep.add(f"temperature flags {s}", problem is None,
                problem or f"{len(have):,} outfits, flags as temperature.py computes them")
        flags.update(have)
    return flags


def qa_descriptions(rep: Report, data_dir: Path, exp: dict[str, list[str]], all_ids: list[str],
                    temps: dict[str, dict]) -> dict[str, str | None]:
    """Checks "descriptions" (every outfit once, none empty, the same as in the split files) and "description
    temperature = computed temperature"; returns outfit ID -> description."""
    from dataprep import describe as ds  # noqa: E402  (prefix rule of the description step)
    merged_path = data_dir / paths.DESCRIBE_FOLDER / paths.GENERATED_FILE
    merged, repeated = read_json_object(merged_path) if merged_path.is_file() else ({}, [])
    problem = coverage_problem(merged, repeated, all_ids) if merged_path.is_file() else f"{merged_path.name} not found"
    title = lambda k: (merged.get(k) or {}).get("title") if isinstance(merged.get(k), dict) else None  # noqa: E731
    empty = [k for k in merged if not (isinstance(title(k), str) and title(k).strip())]
    split_differs = []
    for s in SPLITS:
        path = data_dir / paths.DESCRIBE_FOLDER / f"descriptions_{s}.json"
        own = read_json(path) if path.is_file() else {}
        split_differs += [k for k in exp[s] if k in merged and (own.get(k) or {}).get("title") != title(k)]
    for label, ids in (("empty", empty), ("different from its split file", split_differs)):
        if ids:
            problem = add_problem(problem, f"{len(ids)} descriptions {label} (e.g. {ids[:3]})")
    rep.add("descriptions", problem is None,
            problem or f"{len(merged):,} descriptions, each once, none empty, same as the split files")
    prefix_ok = [k for k in merged if k in temps and ds.prefix_ok(title(k), temps[k]["TSUB_target_C"])]
    wrong_prefix = [k for k in merged if k in temps and k not in set(prefix_ok)]
    rep.add("description temperature = computed temperature", bool(merged) and not wrong_prefix,
            f"{len(prefix_ok):,} of {len(merged):,} start with '<TSUB>{ds.DELIMITER}, ' of their outfit"
            + (f"; not: {wrong_prefix[:3]}" if wrong_prefix else ""))
    return {k: title(k) for k in merged}


def qa_collages(rep: Report, data_dir: Path, exp: dict[str, list[str]], all_ids: list[str]) -> None:
    """Check "collages": every outfit has its collage."""
    no_collage = [k for s in SPLITS for k in exp[s]
                  if not (paths.clo_collages(data_dir, s) / f"{k}.jpg").is_file()]
    collage_folder = paths.clo_collages(Path(), "<split>").as_posix()
    rep.add("collages", not no_collage, f"{len(all_ids) - len(no_collage):,} of {len(all_ids):,} outfits have "
                                        f"{collage_folder}/<id>.jpg"
            + (f"; missing e.g. {no_collage[:3]}" if no_collage else ""))


def run_qa(data_dir: Path, ids_dir: Path | None) -> tuple[Report, dict]:
    """The QA checks; returns the report and the loaded records (for the distributions)."""
    rep = Report()
    exp = expected_ids(ids_dir)
    split_of = {k: s for s in SPLITS for k in exp[s]}
    all_ids = qa_outfits(rep, exp, ids_dir)

    missing_markers = [m for m in MARKERS if not (data_dir / ".done" / m).is_file()]
    rep.add("steps 0-5 finished", not missing_markers,
            "every step has its .done marker" if not missing_markers else f"no .done marker for {missing_markers}")

    a2m = qa_met_candidates(rep, data_dir)
    clo = qa_clo(rep, data_dir, exp)
    met = qa_met(rep, data_dir, exp, a2m)
    temps = qa_temperatures(rep, data_dir, exp, clo, met)
    flags = qa_temperature_flags(rep, data_dir, exp, temps)
    descriptions = qa_descriptions(rep, data_dir, exp, all_ids, temps)
    qa_collages(rep, data_dir, exp, all_ids)

    settings, problems = step_provenance(data_dir)
    rep.add("step inputs consistent", not problems,
            "; ".join(problems[:6]) if problems else
            f"one CLO table ({settings['clo_table']['version']}), this MET list, temperatures from these CLO/MET "
            "files, descriptions from these temperature files")
    return rep, {"expected": exp, "split_of": split_of, "clo": clo, "met": met, "temps": temps, "flags": flags,
                 "descriptions": descriptions, "settings": settings}


def file_sha256(path: Path) -> str | None:
    """The SHA-256 of a file, or None when there is no such file."""
    return sha256(path) if path.is_file() else None


def step_manifests(data_dir: Path) -> dict[str, dict]:
    """Every step manifest (manifest_*.json) of met_list/, clo/, met/, temperature/ and describe/, by its path in the
    data folder."""
    folders = (paths.MET_LIST_FOLDER, paths.CLO_FOLDER, paths.MET_FOLDER,
               paths.TEMPERATURE_FOLDER, paths.DESCRIBE_FOLDER)
    return {p.relative_to(data_dir).as_posix(): read_json(p) for folder in folders
            if (data_dir / folder).is_dir() for p in sorted((data_dir / folder).glob(dp.manifest_name("*")))}


def step_key(folder: str, step: str) -> str:
    """The key of a step's manifest in step_manifests(): its path in the data folder."""
    return f"{folder}/{dp.manifest_name(step)}"


def clo_step_problems(data_dir: Path, manifests: dict[str, dict], own_table: bool, table_dir: Path,
                      table: tuple) -> list[str]:
    """The CLO and outlier steps against the run's CLO table (table_dir; table: the SHA-256 of its two files)."""
    problems: list[str] = []
    used = set()
    for s in SPLITS:
        m = manifests.get(step_key(paths.CLO_FOLDER, f"clo_{s}"))
        if m is None:
            problems.append(f"{step_key(paths.CLO_FOLDER, f'clo_{s}')} missing")
            continue
        inputs = m.get("inputs") or {}
        used.add((inputs.get(paths.ENSEMBLE_CLO), inputs.get(paths.SINGLE_ITEMS_CLO)))
        o = manifests.get(step_key(paths.CLO_FOLDER, f"clo_outliers_{s}"))
        if o is None:
            problems.append(f"{step_key(paths.CLO_FOLDER, f'clo_outliers_{s}')} missing")
            continue
        arg = (o.get("args") or {}).get("clo_reference_dir")
        o_dir = (Path(arg) if Path(arg).is_absolute() else paths.REPO_ROOT / arg).resolve() if arg \
            else paths.THESIS_CLO_TABLES.resolve()
        # A data folder's own tables are recorded where the folder was when the step ran (absolute, or relative to
        # that repository). A moved or copied data folder is recognised by its name and the name of its table folder,
        # or, under another name, by the step having used the table folder next to the folder it wrote to (out_dir).
        out_arg = (o.get("args") or {}).get("out_dir")
        own_table_used = (own_table and arg is not None
                          and (Path(arg).parts[-2:] == (data_dir.name, paths.CLO_REFERENCE_FOLDER)
                               or (out_arg is not None and Path(arg).name == paths.CLO_REFERENCE_FOLDER
                                   and Path(arg).parent == Path(out_arg).parent)))
        if o_dir != table_dir.resolve() and not own_table_used:
            problems.append(f"the outlier step of {s} used {repo_rel(o_dir)}, the CLO step {repo_rel(table_dir)}")
    if used and used != {table}:
        problems.append(f"CLO steps used the tables {sorted(used)}, expected {table} ({repo_rel(table_dir)})")
    return problems


def met_step_problems(manifests: dict[str, dict], list_sha: str | None) -> list[str]:
    """The MET steps against the MET candidate list (list_sha: its SHA-256)."""
    problems: list[str] = []
    for s in SPLITS:
        m = manifests.get(step_key(paths.MET_FOLDER, f"met_select_{s}"))
        if m is None:
            problems.append(f"{step_key(paths.MET_FOLDER, f'met_select_{s}')} missing")
        elif m.get("candidates_sha256") != list_sha or not (m.get("result") or {}).get("complete"):
            problems.append(f"the MET step of {s} used another list or did not finish")
    return problems


def temperature_step_problems(data_dir: Path, t: dict | None, temperature_manifest: str) -> list[str]:
    """The temperature step (t: its manifest) against the CLO, MET and temperature files."""
    problems: list[str] = []
    if t is None:
        problems.append(f"{temperature_manifest} missing")
    else:
        by_split = {e.get("split"): e for e in t.get("splits", [])}
        for s in SPLITS:
            e = by_split.get(s) or {}
            inputs = e.get("inputs") or {}
            clo_file = data_dir / paths.CLO_FOLDER / f"{s}{paths.CLO_RESULTS_SUFFIX}"
            met_file = data_dir / paths.MET_FOLDER / f"{s}{paths.MET_SUFFIX}"
            if inputs.get("clo_sha256") != file_sha256(clo_file) or inputs.get("met_sha256") != file_sha256(met_file):
                problems.append(f"the temperatures of {s} were computed from other CLO or MET files")
            temperature_file = data_dir / paths.TEMPERATURE_FOLDER / f"{s}{paths.TEMPERATURE_SUFFIX}"
            if e.get("output_sha256") != file_sha256(temperature_file):
                problems.append(f"{paths.TEMPERATURE_FOLDER}/{s}_temperature.json changed after the temperature step")
    return problems


def describe_step_problems(data_dir: Path, manifests: dict[str, dict]) -> list[str]:
    """The description steps against the temperature files, and the merge step against the merged descriptions."""
    problems: list[str] = []
    for s in SPLITS:
        m = manifests.get(step_key(paths.DESCRIBE_FOLDER, f"describe_{s}"))
        if m is None:
            problems.append(f"{step_key(paths.DESCRIBE_FOLDER, f'describe_{s}')} missing")
            continue
        temperature_file = data_dir / paths.TEMPERATURE_FOLDER / f"{s}{paths.TEMPERATURE_SUFFIX}"
        if m.get("temperature_sha256") != file_sha256(temperature_file):
            problems.append(f"the descriptions of {s} were generated from another temperature file")
        if (m.get("counts") or {}).get("prefix_mismatch") or m.get("outfits_without_description"):
            problems.append(f"the description step of {s} left outfits without a valid description")
    merge = manifests.get(step_key(paths.DESCRIBE_FOLDER, "describe_merge"))
    merged_file = data_dir / paths.DESCRIBE_FOLDER / paths.GENERATED_FILE
    if merge is None or merge.get("output_sha256") != file_sha256(merged_file):
        problems.append("describe/new_polyvore_outfit_titles.json is not the output of the merge step")
    return problems


def reuse_met_problems(data_dir: Path, reuse: Path) -> list[str]:
    """The MET files copied by reuse_met.py (reuse: its manifest) that changed since."""
    problems: list[str] = []
    if reuse.is_file():
        copied = read_json(reuse).get("files_sha256") or {}
        changed = [n for n, h in copied.items() if file_sha256(data_dir / n) != h]
        if changed:
            problems.append(f"MET files copied by reuse_met.py changed: {changed[:3]}")
    return problems


def step_provenance(data_dir: Path) -> tuple[dict, list[str]]:
    """What the step manifests say about their inputs, against the files; and the settings of the steps."""
    manifests = step_manifests(data_dir)
    ref_dir = data_dir / paths.CLO_REFERENCE_FOLDER
    own_table = ref_dir.is_dir()
    table_dir = ref_dir if own_table else paths.THESIS_CLO_TABLES
    table = (file_sha256(table_dir / paths.ENSEMBLE_CLO), file_sha256(table_dir / paths.SINGLE_ITEMS_CLO))
    list_sha = file_sha256(data_dir / paths.MET_LIST_FOLDER / paths.MET_CANDIDATES_FILE)
    temperature_manifest = step_key(paths.TEMPERATURE_FOLDER, "temperature")
    t = manifests.get(temperature_manifest)
    reuse = data_dir / paths.MET_REUSE_MANIFEST
    problems = (clo_step_problems(data_dir, manifests, own_table, table_dir, table)
                + met_step_problems(manifests, list_sha)
                + temperature_step_problems(data_dir, t, temperature_manifest)
                + describe_step_problems(data_dir, manifests)
                + reuse_met_problems(data_dir, reuse))
    if not own_table and None in table:  # a data folder made with the thesis's tables, on a machine without them
        problems.insert(0, f"the data folder has no {paths.CLO_REFERENCE_FOLDER}/ and the thesis's CLO tables are not "
                           f"in {repo_rel(table_dir)} (they are not distributed): its CLO steps cannot be checked")

    steps = []
    for name, m in sorted(manifests.items()):
        software = m.get("software") or {}
        steps.append({"manifest": name, "written_utc": m.get("written_utc"), "git_commit": m.get("git_commit"),
                      "uncommitted_files": len(m.get("git_dirty_files") or []),
                      "model": "/".join(Path(m["model_dir"]).parts[-2:]) if m.get("model_dir") else None,
                      "python": software.get("python"), "torch": software.get("torch"),
                      "transformers": software.get("transformers"), "gpu": software.get("gpu"),
                      "generation": m.get("generation")})
    settings = {
        "clo_table": {"version": "this run's clo_reference/" if own_table else "the thesis's tables",
                      "folder": repo_rel(table_dir), paths.ENSEMBLE_CLO: table[0], paths.SINGLE_ITEMS_CLO: table[1],
                      "options": None},
        paths.MET_LIST_FOLDER: {"file": f"{paths.MET_LIST_FOLDER}/{paths.MET_CANDIDATES_FILE}", "sha256": list_sha},
        "temperature": {k: t.get(k) for k in ("formula", "flag_rules")} if t else None,
        "reuse_met": read_json(reuse) if reuse.is_file() else None,
        "steps": steps,
        "git_commits": sorted({s["git_commit"] for s in steps if s["git_commit"]}),
        "steps_with_uncommitted_code": [s["manifest"] for s in steps if s["uncommitted_files"]],
    }
    # the options of clo_reference.py (the published data were made when its manifest was named ..._full.json)
    for name in (dp.manifest_name(paths.CLO_REFERENCE_FOLDER), dp.manifest_name(f"{paths.CLO_REFERENCE_FOLDER}_full")):
        if own_table and (ref_dir / name).is_file():
            settings["clo_table"]["options"] = read_json(ref_dir / name).get("args")
            break
    return settings, problems


# ---------------------------------------------------------------- distributions and comparisons
def distributions(data: dict) -> dict:
    """CLO, temperature, flags, activities and description lengths of the data, overall and per split."""
    from dataprep import temperature as tp  # noqa: E402
    ids = [k for s in SPLITS for k in data["expected"][s]]

    def group_distributions(records: dict, descriptions: dict) -> dict:
        keys = [k for k in ids if k in records]
        clo_values = [float(records[k]["total_clo"]) for k in keys]
        tsub = [float(records[k]["TSUB_target_C"]) for k in keys]
        activities = Counter(records[k]["activity"] for k in keys)
        flag_rows = [tp.flags_for(records[k]) for k in keys]
        words = [len(t.split()) for k in ids if isinstance(t := descriptions.get(k), str)]
        top = activities.most_common(1)[0] if activities else ("", 0)
        return {"outfits": len(keys), "clo": numbers(clo_values), "tsub": numbers(tsub),
                "flags": {name: sum(bool(f[name]) for f in flag_rows) for name in FLAG_NAMES},
                "flags_mcintyre_reason": dict(Counter(f["mcintyre_reason"] for f in flag_rows
                                                      if f["outside_mcintyre"])),
                "clo_above_3": sum(v > 3 for v in clo_values), "distinct_activities": len(activities),
                "top_activity": top[0], "top_activity_share": round(top[1] / len(keys), 4) if keys else None,
                "met_values": {str(k): v for k,
                               v in sorted(Counter(float(records[k]["met_value"]) for k in keys).items())},
                "description_words": numbers(words)}
    this = group_distributions(data["temps"], data["descriptions"])
    by_split = {s: group_distributions({k: data["temps"][k] for k in data["expected"][s] if k in data["temps"]},
                                       data["descriptions"])
                for s in SPLITS}
    return {"this_run": this, "by_split": by_split}


def activity_table(data: dict) -> list[dict]:
    """Every chosen activity with its MET value and its number of outfits, overall and per split."""
    rows: dict[str, dict] = {}
    total = len(data["temps"])
    for k, r in data["temps"].items():
        row = rows.setdefault(r["activity"], {"activity": r["activity"], "met_value": r["met_value"], "outfits": 0,
                                              **{s: 0 for s in SPLITS}})
        row["outfits"] += 1
        row[data["split_of"][k]] += 1
    out = sorted(rows.values(), key=lambda r: (-r["outfits"], r["activity"]))
    for r in out:
        r["share"] = round(r["outfits"] / total, 6) if total else None
    return out


def legacy_records(legacy_dir: Path) -> tuple[dict, dict[str, dict], dict[str, dict]]:
    """The legacy run's CLO values, temperature records and MET records, by outfit ID (a file that is not there gives
    nothing)."""
    clo_old: dict[str, float] = {}
    temps_old: dict[str, dict] = {}
    met_old: dict[str, dict] = {}
    for s in SPLITS:
        p = legacy_dir / paths.CLO_FOLDER / f"{s}{paths.CLO_RESULTS_SUFFIX}"
        if p.is_file():
            clo_old.update({str(r["set_id"]): r.get("total_clo") for r in read_jsonl(p, missing=[], partial=True)})
        p = legacy_dir / paths.TEMPERATURE_FOLDER / f"{s}{paths.TEMPERATURE_SUFFIX}"
        if p.is_file():
            temps_old.update({str(r["set_id"]): r for r in read_json(p)})
        p = legacy_dir / paths.MET_FOLDER / f"{s}{paths.MET_SUFFIX}"
        if p.is_file():
            met_old.update({str(r["set_id"]): r for r in read_json(p)})
    return clo_old, temps_old, met_old


def legacy_rows(data: dict, clo_old: dict, temps_old: dict[str, dict], met_old: dict[str, dict]) -> list[dict]:
    """Every outfit's CLO, TSUB and flags in this run and in the legacy run."""
    from dataprep import temperature as tp  # noqa: E402
    rows = []
    for s in SPLITS:
        for k in data["expected"][s]:
            new = data["temps"].get(k) or {}
            old_t = temps_old.get(k)
            old_clo = clo_old.get(k)
            # legacy temperatures not computed (e.g. a --clo-only run): the comfort equation on its CLO and the MET,
            # which does not depend on the CLO (the legacy run's own MET when it has one, else this run's)
            source_met = met_old.get(k) or (new if new.get("met_value") is not None else None)
            if old_t is None and finite(old_clo) and source_met:
                old_t = {"set_id": k, "total_clo": old_clo, "activity": source_met["activity"],
                         "met_value": source_met["met_value"],
                         "TSUB_target_C": tp.calc_tsub(old_clo, source_met["met_value"])}
            row = {"set_id": k, "split": s, "clo": new.get("total_clo"), "clo_legacy": old_clo,
                   "tsub": new.get("TSUB_target_C"), "tsub_legacy": (old_t or {}).get("TSUB_target_C"),
                   "same_met": (met_old.get(k) or {}).get("activity") == new.get("activity") if k in met_old else None}
            for name in FLAG_NAMES:
                row[name] = tp.flags_for(new)[name] if new else None
                row[f"{name}_legacy"] = tp.flags_for(old_t)[name] if old_t else None
            rows.append(row)
    return rows


def legacy_summary(rows: list[dict], legacy_dir: Path, temps_old: dict[str, dict], met_old: dict[str, dict]) -> dict:
    """The summary of the legacy comparison: the CLO and TSUB of both runs (means, equal values, correlations), the
    same activities and the flags."""
    pairs = [(r["clo"], r["clo_legacy"]) for r in rows if finite(r["clo"]) and finite(r["clo_legacy"])]
    tpairs = [(r["tsub"], r["tsub_legacy"]) for r in rows if finite(r["tsub"]) and finite(r["tsub_legacy"])]
    summary = {
        "legacy_dir": repo_rel(legacy_dir),
        "legacy_temperatures": f"{paths.TEMPERATURE_FOLDER}/ of the legacy run" if temps_old else
                               ("the comfort equation on its CLO and its MET" if met_old
                                else "the comfort equation on its CLO and this run's MET"),
        "outfits_compared": len(pairs),
        "clo_mean": round(statistics.fmean(a for a, _ in pairs), 4) if pairs else None,
        "clo_mean_legacy": round(statistics.fmean(b for _, b in pairs), 4) if pairs else None,
        "clo_mean_difference": round(statistics.fmean(a - b for a, b in pairs), 4) if pairs else None,
        "clo_equal": sum(a == b for a, b in pairs),
        "clo_pearson": pearson_4dp([a for a, _ in pairs], [b for _, b in pairs]),
        "tsub_mean_difference": round(statistics.fmean(a - b for a, b in tpairs), 4) if tpairs else None,
        "tsub_pearson": pearson_4dp([a for a, _ in tpairs], [b for _, b in tpairs]),
        "same_activity": sum(r["same_met"] is True for r in rows),
        "flags": {name: [sum(bool(r[name]) for r in rows), sum(bool(r[f"{name}_legacy"]) for r in rows)]
                  for name in FLAG_NAMES},
    }
    return summary


def legacy_comparison(data: dict, legacy_dir: Path) -> tuple[list[dict], dict]:
    """Every outfit's CLO and temperature against a run made with the thesis's CLO tables."""
    clo_old, temps_old, met_old = legacy_records(legacy_dir)
    rows = legacy_rows(data, clo_old, temps_old, met_old)
    return rows, legacy_summary(rows, legacy_dir, temps_old, met_old)


# ---------------------------------------------------------------- summary
def cell_text(value, digits: int = 2) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def summary_md(m: dict) -> str:
    d = m["distributions"]["this_run"]
    s = m["settings"]
    clo_t = s["clo_table"]
    lines = [
        "# Data freeze summary", "",
        f"- Data: `{m['data_dir']}`" + (f"; legacy comparison (the thesis's CLO tables): `{m['legacy']['legacy_dir']}`"
                                         if m.get("legacy") else ""),
        f"- Frozen (UTC): {m['frozen_utc']}; repository commit `{m['git_commit'][:12]}`"
        + (" (with uncommitted changes)" if m["git_uncommitted_files"] else ""),
        f"- Frozen files: {m['files']:,} (with the collages), {m['bytes'] / 1e6:,.1f} MB; list `{FREEZE_DIR}/{SUMS}` "
        f"(SHA-256 `{m['sha256sums_sha256'][:16]}...`)",
        f"- Outfits: {m['outfits']:,} (train {m['split_sizes']['train']:,}, valid {m['split_sizes']['valid']:,}, "
        f"test {m['split_sizes']['test']:,})",
        "", "## Settings", "",
        f"- CLO reference tables: {clo_t['version']} (`{clo_t['folder']}`; ensemble_clo.json "
        f"`{(clo_t[paths.ENSEMBLE_CLO] or '')[:16]}...`, "
        f"single_items_clo.json `{(clo_t[paths.SINGLE_ITEMS_CLO] or '')[:16]}...`"
        + (f"; options {json.dumps(clo_t['options'], ensure_ascii=False)}" if clo_t.get("options") else "")
        + "), used by the CLO and the outlier steps.",
        (f"- MET candidate list: `met_list/met_candidates_full.json` "
         f"(SHA-256 `{(s[paths.MET_LIST_FOLDER]['sha256'] or '')[:16]}...`)."),
        "- Temperatures: not clipped; three flags per outfit (`temperature/temperature_flags_<split>.csv`); the "
        "sensitivity analyses without the outfits outside McIntyre's range run after the training.",
        "- Descriptions: from the temperature, the CLO value, the original title and the collage; the activity and its "
        "MET value are not given to the model (MET acts only through the temperature).",
        "", "## QA (every check passed)", "", "| Check | Result | Detail |", "|---|---|---|",
    ]
    lines += [f"| {c['check']} | {'passed' if c['ok'] else 'FAILED'} | {c['detail']} |" for c in m["qa"]]
    lines += ["", "## Distributions", "", "| Item | Value |", "|---|---:|"]
    rows = [
        ("Outfits", d["outfits"]),
        ("CLO mean (SD)", f"{cell_text(d['clo'].get('mean'))} ({cell_text(d['clo'].get('sd'))})"),
        ("CLO median [P5-P95]",
         f"{cell_text(d['clo'].get('median'))} [{cell_text(d['clo'].get('p05'))}-{cell_text(d['clo'].get('p95'))}]"),
        ("CLO > 3", d["clo_above_3"]),
        ("Temperature mean (SD), °C", f"{cell_text(d['tsub'].get('mean'), 1)} ({cell_text(d['tsub'].get('sd'), 1)})"),
        ("Temperature range, °C", f"{cell_text(d['tsub'].get('min'), 1)} to {cell_text(d['tsub'].get('max'), 1)}"),
        ("Outside McIntyre's range", d["flags"]["outside_mcintyre"]),
        ("Temperature outside -30 to 50 °C", d["flags"]["tsub_outside_a16"]),
        ("CLO outside 0-3", d["flags"]["clo_outside_0_3"]),
        ("Distinct activities", d["distinct_activities"]),
        ("Most frequent activity (share)",
         f"{d['top_activity'][:40]} ({cell_text((d['top_activity_share'] or 0) * 100, 1)}%)"),
        ("Description words, median [P5-P95]", f"{cell_text(d['description_words'].get('median'))} "
         f"[{cell_text(d['description_words'].get('p05'))}-{cell_text(d['description_words'].get('p95'))}]"),
    ]
    lines += [f"| {a} | {cell_text(b)} |" for a, b in rows]
    lines += ["", "The ten most frequent activities (all in `activity_distribution.csv`):", "",
              "| Activity | MET | Outfits |", "|---|---:|---:|"]
    lines += [f"| {r['activity'][:60]} | {r['met_value']} | {r['outfits']:,} "
              f"({cell_text(float(r['share'] or 0) * 100, 1)}%) |"
              for r in m["activities_top10"]]
    if m.get("legacy"):
        g = m["legacy"]
        lines += ["", "## Legacy comparison (the thesis's CLO tables)", "",
                  f"- Legacy data: `{g['legacy_dir']}` (temperatures: {g['legacy_temperatures']}); "
                  f"{g['outfits_compared']:,} "
                  "outfits compared.",
                  f"- CLO mean: {cell_text(g['clo_mean'])} with these tables, {cell_text(g['clo_mean_legacy'])} with "
                  f"the thesis's (difference {cell_text(g['clo_mean_difference'])}); equal values {g['clo_equal']:,}; "
                  f"correlation {cell_text(g['clo_pearson'])}.",
                  f"- Mean temperature difference (these tables - the thesis's): "
                  f"{cell_text(g['tsub_mean_difference'])} °C; correlation {cell_text(g['tsub_pearson'])}.",
                  f"- Same activity (reused MET): {g['same_activity']:,} outfits.",
                  "- Flags (these tables / the thesis's): "
                  + ", ".join(f"{n} {a:,} / {b:,}" for n, (a, b) in g["flags"].items()) + ".",
                  "- Every outfit's values: `legacy_comparison.csv`."]
    lines += ["", "## Code and models", "",
              f"- Code revision of the steps: {', '.join(c[:12] for c in s['git_commits']) or '-'}"
              + (f"; {len(s['steps_with_uncommitted_code'])} step(s) ran with uncommitted changes. The parts that do "
                 "not depend on a model were recomputed by this QA with the current code: the comfort equation, the "
                 "flags, the temperature prefixes, the MET values" if s["steps_with_uncommitted_code"] else ""),
              "- Models and packages (from the step manifests):"]
    seen = set()
    for st in s["steps"]:
        sig = (st["model"], st["python"], st["torch"], st["transformers"], st["gpu"])
        if st["model"] and sig not in seen:
            seen.add(sig)
            lines.append(f"  - {st['model']}; Python {st['python']}, torch {st['torch']}, "
                         f"transformers {st['transformers']}, GPU {st['gpu']}")
    lines += ["- Generation: the models' default settings with a fixed seed per outfit and attempt; details in the "
              "step manifests.",
              "", "## After the freeze", "",
              "- The files and this summary are read-only. The factor split, the context features, the training, the "
              "LLM judges and the human audit check this list first (`data_freeze.py check`) and stop if the data "
              "changed.",
              "- A change before the formal runs needs `data_freeze.py unfreeze --reason ...` (which keeps a record), "
              "a new QA and a new freeze."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- commands
def cmd_qa(args) -> int:
    rep, _ = run_qa(args.data_dir, args.ids_dir)
    print(f"\n[QA] {'PASSED' if rep.passed else 'FAILED'}: {sum(c['ok'] for c in rep.checks)} of {len(rep.checks)} "
          f"checks")
    return 0 if rep.passed else 1


def cmd_freeze(args) -> int:
    data_dir = args.data_dir
    out = data_dir / FREEZE_DIR
    if (out / FREEZE_MANIFEST).exists():
        print(f"[FREEZE] already frozen: {out / FREEZE_MANIFEST} (data_freeze.py unfreeze --reason ... first)",
              file=sys.stderr)
        return 2
    rep, data = run_qa(data_dir, args.ids_dir)
    if not rep.passed:
        print(f"\n[FREEZE] not frozen: {sum(not c['ok'] for c in rep.checks)} QA checks failed", file=sys.stderr)
        return 1
    print("[FREEZE] QA passed; computing the distributions and the hashes ...")
    dist = distributions(data)
    out.mkdir(exist_ok=True)
    activities = activity_table(data)
    with (out / paths.ACTIVITY_DISTRIBUTION).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["activity", "met_value", "outfits", "share", *SPLITS])
        w.writeheader()
        w.writerows(activities)
    legacy = None
    if args.legacy_data_dir is not None:
        rows, legacy = legacy_comparison(data, args.legacy_data_dir)
        with (out / paths.LEGACY_COMPARISON).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["set_id"])
            w.writeheader()
            w.writerows(rows)
    names = frozen_files(data_dir)
    hashes = hash_all(data_dir, names)
    (out / SUMS).write_text("".join(f"{hashes[n]}  {n}\n" for n in names), encoding="utf-8")
    manifest = {
        "freeze_format": 1, "frozen_utc": utc_now(), "data_dir": repo_rel(data_dir),
        "git_commit": paths.git("rev-parse", "HEAD").strip(),
        "git_uncommitted_files": paths.git("status", "--short").strip().splitlines(),
        "outfits": sum(len(v) for v in data["expected"].values()),
        "split_sizes": {s: len(data["expected"][s]) for s in SPLITS},
        "ids_dir": repo_rel(args.ids_dir) if args.ids_dir else None,
        "qa_passed": True, "qa": rep.checks,
        "files": len(names), "bytes": sum((data_dir / n).stat().st_size for n in names),
        "sha256sums_sha256": sha256(out / SUMS),
        "settings": data["settings"], "distributions": dist,
        "activities_top10": activities[:10], "legacy": legacy,
        "outputs": sorted(p.relative_to(data_dir).as_posix() for p in out.rglob("*") if p.is_file())
                   + [f"{FREEZE_DIR}/{FREEZE_MANIFEST}", f"{FREEZE_DIR}/{paths.FREEZE_SUMMARY}"],
    }
    write_json(out / FREEZE_MANIFEST, manifest, indent=2)
    (out / paths.FREEZE_SUMMARY).write_text(summary_md(manifest), encoding="utf-8")
    for n in names:
        set_writable(data_dir / n, False)
    for p in out.rglob("*"):
        if p.is_file():
            set_writable(p, False)
    print(f"[FREEZE] {len(names):,} files frozen (read-only); summary: {repo_rel(out / paths.FREEZE_SUMMARY)}")
    return 0


def cmd_check(args) -> int:
    status, problems, manifest = verify(args.data_dir, args.published_data)
    if status == "ok":
        print(f"[CHECK] {repo_rel(args.data_dir)}: frozen {manifest.get('frozen_utc')}, "
              f"{unchanged_text(args.data_dir, manifest, args.published_data)}")
        return 0
    for p in problems:
        print(f"[CHECK] {p}")
    return 2 if status == "unfrozen" else 1


def cmd_require(args) -> int:
    try:
        require_frozen(args.data_dir, args.what, args.allow_unfrozen, args.published_data)
    except SystemExit:  # require_frozen printed why (common.cli.stop); this command's exit code for it is 3
        return 3
    return 0


def cmd_unfreeze(args) -> int:
    data_dir = args.data_dir
    out = data_dir / FREEZE_DIR
    if not (out / FREEZE_MANIFEST).is_file():
        print(f"[UNFREEZE] {repo_rel(data_dir)} is not frozen", file=sys.stderr)
        return 2
    listed = [line.split("  ", 1)[1] for line in (out / SUMS).read_text(encoding="utf-8").splitlines() if line.strip()]
    for n in listed:
        if (data_dir / n).is_file():
            set_writable(data_dir / n, True)
    for p in out.rglob("*"):
        if p.is_file():
            set_writable(p, True)
    stamp = utc_stamp()
    target = data_dir / f"freeze_revoked_{stamp}"
    out.rename(target)
    (target / paths.REVOKED).write_text(f"{utc_now()}\t{args.reason}\n", encoding="utf-8")
    print(f"[UNFREEZE] write permission restored; the old freeze is in {repo_rel(target)} with the reason")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("qa", "freeze", "check", "require", "unfreeze"):
        p = sub.add_parser(name)
        if name in ("qa", "freeze"):
            p.add_argument("--ids-dir", type=Path, help="test: only the outfits of DIR/{train,valid,test}.txt")
        if name == "freeze":
            p.add_argument("--legacy-data-dir", type=Path,
                           help="run made with the thesis's CLO tables (legacy comparison)")
        if name == "require":
            p.add_argument("--what", default="this step", help="name of the step, for the message")
            p.add_argument("--allow-unfrozen", action="store_true")
        if name in ("check", "require"):
            p.add_argument("--published-data", action="store_true", default=os.environ.get(PUBLISHED_DATA_ENV) == "1",
                           help="the published data folder: do not check what it leaves out (the collage images, the "
                                f"MET list and the CLO tables); also {PUBLISHED_DATA_ENV}=1")
        if name == "unfreeze":
            p.add_argument("--reason", required=True)
    args = ap.parse_args()
    args.data_dir = paths.require_data_dir(f"data_freeze.py {args.cmd}")
    if getattr(args, "legacy_data_dir", None) is not None:
        args.legacy_data_dir = args.legacy_data_dir.expanduser().resolve()
    return {"qa": cmd_qa, "freeze": cmd_freeze, "check": cmd_check, "require": cmd_require,
            "unfreeze": cmd_unfreeze}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
