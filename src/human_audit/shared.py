"""Shared parts of the human audit: the judge files it reads, the input paths and their loading, the collage of an
outfit, the coverage table (A42), the text maps and how the tables and the manifest arguments are written. Used by
sample.py, analyze.py and practice_form.py."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import judge_paths  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_json, write_csv, write_rows  # noqa: E402
from common.audit_scores import load_scores  # noqa: E402

N_PER_STRATUM = 10  # cases per stratum (low, high, conflict)
SELECTED_CASES_CSV = paths.AUDIT_SELECTED_CASES
COLLAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def judge_files(data_dir: Path) -> dict:
    """The judges' formal scores and checklists C* in the data folder: {"qwen_scores", "qwen_cstar", "gemma_scores",
    "gemma_cstar"}."""
    names = {j: (("scores", f"{judge_paths.scores_stem(j)}.jsonl"), ("cstar", judge_paths.checklist_name(j)))
             for j in ("qwen", "gemma")}
    return {f"{j}_{kind}": data_dir / paths.JUDGE_FOLDER / judge_paths.FOLDERS[j] / name
            for j in names for kind, name in names[j]}


def input_paths(data_dir: Path, polyvore_root: Path) -> dict:
    input_files = judge_files(data_dir)
    input_files.update({
        "generated_titles": data_dir / paths.DESCRIBE_FOLDER / paths.GENERATED_FILE,
        "generated_ablation": data_dir / paths.WOS_FOLDER / paths.ABLATION_FILE,
        **{f"temperature_{s}": data_dir / paths.TEMPERATURE_FOLDER / f"{s}{paths.TEMPERATURE_SUFFIX}"
           for s in ("train", "valid", "test")},
        "original_titles": polyvore_root / paths.OUTFIT_TITLES,
        "metadata": polyvore_root / paths.ITEM_METADATA,
        **{f"split_{s}": polyvore_root / paths.DISJOINT / f"{s}.json" for s in ("train", "valid", "test")},
    })
    return input_files


def load_inputs(input_files: dict, image_base: str) -> dict:
    missing = [str(p) for p in input_files.values() if not p.is_file()]
    if missing:
        stop(None, "missing input(s): " + ", ".join(missing))
    ctx = {"image_base": image_base}
    ctx["qwen_scores"] = load_scores(input_files["qwen_scores"])
    ctx["gemma_scores"] = load_scores(input_files["gemma_scores"])
    ctx["qwen_checklist"] = read_json(input_files["qwen_cstar"])["checklist"]
    ctx["gemma_checklist"] = read_json(input_files["gemma_cstar"])["checklist"]
    ctx["original_titles"] = read_json(input_files["original_titles"])
    ctx["generated_titles"] = read_json(input_files["generated_titles"])
    ctx["generated_ablation"] = read_json(input_files["generated_ablation"])
    ctx["metadata"] = read_json(input_files["metadata"])

    split_outfits = {}
    for split in ["train", "valid", "test"]:
        for outfit in read_json(input_files[f"split_{split}"]):
            split_outfits[str(outfit["set_id"])] = outfit
    ctx["split_outfits"] = split_outfits

    thermal_rows = {}
    for split in ["train", "valid", "test"]:
        for row in read_json(input_files[f"temperature_{split}"]):
            thermal_rows[str(row["set_id"])] = row
    ctx["thermal_rows"] = thermal_rows

    ctx["common_ids"] = sorted(set(ctx["qwen_scores"]) & set(ctx["gemma_scores"]) & set(ctx["generated_titles"]))

    print(f"Qwen scores：{len(ctx['qwen_scores']):,}")
    print(f"Gemma scores：{len(ctx['gemma_scores']):,}")
    print(f"set_ids scored by both judges: {len(ctx['common_ids']):,}")
    print(f"Qwen C* items：{len(ctx['qwen_checklist'])}")
    print(f"Gemma C* items：{len(ctx['gemma_checklist'])}")
    return ctx


def collage_path(data_dir: Path, set_id: str) -> Optional[Path]:
    """The collage of an outfit, searched in the judges' order (test, valid, train)."""
    for split in ("test", "valid", "train"):
        for ext in COLLAGE_EXTS:
            path = paths.clo_collages(data_dir, split) / f"{set_id}{ext}"
            if path.is_file():
                return path
    return None


def case_labels(case: dict, with_values: bool = False) -> dict:
    """The labels of a selected case (A36), in their order; with_values adds the temperature and the MET value
    before their bins."""
    names = ["set_id", "sample_order", "audit_stratum", "temp_bin", "met_bin", "occasion_bin", "style_bin",
             "generated_title"]
    if with_values:
        names[3:5] = ["temperature_c", "temp_bin", "met_value", "met_bin"]
    return {name: case[name] for name in names}


def coverage_rows(selected_cases: List[dict]) -> List[dict]:
    """The coverage of the bins by the selected cases (the table behind figure F30)."""
    rows = []
    for dim in ["audit_stratum", "temp_bin", "met_bin", "occasion_bin", "style_bin"]:
        counts = Counter(row[dim] for row in selected_cases)
        for value, count in sorted(counts.items()):
            rows.append({
                "dimension": dim,
                "value": value,
                "n_samples": count,
                "ratio": f"{count / len(selected_cases):.4f}",
            })
    return rows


def load_text_map(path: Optional[Path]) -> Dict[str, str]:
    """{English text: text} from a JSON file ({"text": {...}} or a flat object)."""
    if path is None:
        return {}
    data = read_json(path)
    return dict(data.get("text", data)) if isinstance(data, dict) else {}


def write_table(path: Path, rows: List[dict], fieldnames: Optional[List[str]] = None) -> None:
    """An audit table for spreadsheet programs (UTF-8 with a byte-order mark, CRLF line ends); without
    `fieldnames` the columns are the row keys in order of first appearance."""
    excel = {"encoding": "utf-8-sig", "lineterminator": "\r\n"}
    if fieldnames:
        write_csv(path, fieldnames, rows, **excel)
    else:
        write_rows(path, rows, allow_empty=True, **excel)
    print("[write]", path)


def manifest_args(args) -> dict:
    return {k: [str(x) for x in v] if isinstance(v, list) else v for k, v in vars(args).items()}
