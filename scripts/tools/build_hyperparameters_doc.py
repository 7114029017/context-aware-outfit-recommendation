#!/usr/bin/env python3
"""Writes docs/hyperparameters.md: every setting of the training and of the language-model steps, with where it is set.

The values are read from the code itself, so the document cannot drift from it: the settings of the upstream model
configuration (third_party/outfit_transformer/config/base_config.py, read as text, because importing it creates a
folder), the lines of the training scripts that set the optimizer and the learning-rate schedule, the module constants
of the Two-Tower check, the conditions and seeds of src/common/units.py, the pinned models of configs/models.tsv and
the decoding calls of the data-preparation and judge programs. tests/repo/test_docs.py runs --check.

Usage:
    python scripts/tools/build_hyperparameters_doc.py           write docs/hyperparameters.md
    python scripts/tools/build_hyperparameters_doc.py --check   exit 1 when the file differs from what would be written
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import markdown, model_copy, paths, units  # noqa: E402
from judge import shared as judge_shared  # noqa: E402

DOC = paths.REPO_ROOT / "docs" / "hyperparameters.md"
BASE_CONFIG = paths.THIRD_PARTY_MODEL / model_copy.CONFIG_FILE
MODEL_CODE = paths.MODEL_SCRIPTS


def module_file(module: str) -> Path:
    """The file of a module under src/, found without importing it."""
    return Path(importlib.util.find_spec(module).origin)


TWO_TOWER = module_file("analyses.extensions.two_tower")
# the settings of the upstream configuration that the training uses (the paths and the commented ones are not used:
# the working copy passes the input files)
TRAINING_SETTINGS = ("img_inp_size", "img_emb_size", "txt_inp_size", "txt_emb_size", "outfit_txt_inp_size", "nhead",
                     "num_layers", "dropout", "use_outfit_txt", "polyvore_split", "max_item_len", "img_size", "dtype",
                     "batch_size", "epochs", "learning_rate", "margin", "hard_negatives_start_epoch",
                     "eval_interval_epochs", "init_from", "compile_model")
# lines of the training code that complete the configuration: (file, text the line contains, what it sets)
TRAINING_LINES = (
    ("shared.py", "optim.Adam(", "optimizer"),
    ("shared.py", "lr_scheduler.StepLR(", "learning-rate schedule"),
    ("train_cp.py", "if epoch % 10 == 0:", "schedule step (CP)"),
    ("train_cir.py", "if epoch % 10 == 0:", "schedule step (CIR)"),
)
# the language-model steps: module, what it does, the configs/models.tsv rows of its models
LANGUAGE_MODEL_STEPS = (
    ("dataprep.clo_estimate", "CLO of each outfit (data preparation)", ("gemma4b",)),
    ("dataprep.met_select", "activity and MET of each outfit", ("gemma4b",)),
    ("dataprep.describe", "context-aware descriptions", ("gemma4b",)),
    ("dataprep.wos_split", "weather / occasion / style split of each description", ("qwen",)),
    ("judge.judge_checklist", "judge checklists C and C* (phases 1 and 2)", ("qwen", "gemma27b")),
    ("judge.shared", "judge scores (phase 3, also the robustness prompts)", ("qwen", "gemma27b")),
)


def relative(path: Path) -> str:
    return path.relative_to(paths.REPO_ROOT).as_posix()


def config_settings() -> list[tuple[str, str, int]]:
    """(name, value, line) of TRAINING_SETTINGS in the upstream configuration; a conditional value is evaluated with
    the values above it."""
    tree = ast.parse(BASE_CONFIG.read_text(encoding="utf-8"))
    values, lines = {}, {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            try:
                values[name] = eval(compile(ast.Expression(node.value), str(BASE_CONFIG), "eval"),  # noqa: S307
                                    {"__builtins__": {}}, dict(values))
            except Exception:  # calls (torch.device, cpu_count, Path): not settings of this table
                continue
            lines[name] = node.lineno
    return [(name, repr(values[name]), lines[name]) for name in TRAINING_SETTINGS]


def training_lines() -> list[tuple[str, str, str]]:
    """(what, code, file:line) of TRAINING_LINES."""
    rows = []
    for file, text, what in TRAINING_LINES:
        path = MODEL_CODE / file
        found = [(i, line.strip()) for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
                 if text in line]
        if len(found) != 1:
            raise SystemExit(f"[ERROR] {relative(path)}: {len(found)} lines contain {text!r}, expected one")
        rows.append((what, found[0][1], f"{relative(path)}:{found[0][0]}"))
    return rows


def run_time_names(tree: ast.Module) -> set[str]:
    """The module constants that a function replaces (its global statements), for example from the options."""
    return {name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names}


def module_constants(path: Path) -> list[tuple[str, str, str]]:
    """(name, value as written, note) of the upper-case module constants with a literal value; the note is the
    trailing comment, and says when the program replaces the value at run time."""
    text = path.read_text(encoding="utf-8")
    source = text.splitlines()
    tree = ast.parse(text)
    replaced = run_time_names(tree)
    rows = []
    for node in tree.body:
        target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
        if not (isinstance(target, ast.Name) and target.id.isupper()):
            continue
        try:
            ast.literal_eval(node.value)
        except ValueError:
            continue
        line = source[node.lineno - 1]
        comment = line.split("#", 1)[1].strip() if "#" in line[node.value.end_col_offset:] else ""
        if target.id in replaced:
            comment = "; ".join(filter(None, [comment, "the default; replaced at run time from the options"]))
        rows.append((target.id, ast.get_source_segment(text, node.value), comment))
    return rows


def decoding_calls(path: Path) -> list[tuple[int, str]]:
    """(line, source) of the model calls that pass decoding settings: a model's generate() with keywords, and
    generate_answer() (src/dataprep/vision_steps.py); module constants they name follow as "NAME = value"."""
    text = path.read_text(encoding="utf-8")
    constants = {name: value for name, value, _ in module_constants(path)}
    calls = []
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.Call):
            continue
        method = isinstance(node.func, ast.Attribute) and node.func.attr == "generate" and node.keywords
        helper = getattr(node.func, "attr", getattr(node.func, "id", "")) == "generate_answer"
        if method or helper:
            named = sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in constants})
            code = " ".join(ast.get_source_segment(text, node).split())
            code = code.replace("( ", "(").replace(", )", ")").replace(" )", ")")
            calls.append((node.lineno, "\n".join([code] + [f"{n} = {constants[n]}" for n in named])))
    return sorted(calls)


def revision(row: dict[str, str]) -> str:
    """The pinned version of a model as the document shows it: a Kaggle version number, or the commit."""
    return f"Kaggle version {row['revision']}" if row["source"] == "kaggle" else row["revision"]


def document() -> str:
    n_main, n_ablation = len(units.MAIN_VARIANTS) * len(units.SEEDS), len(units.ABLATION_VARIANTS) * len(units.SEEDS)
    out = ["# Hyperparameters", "",
           "Every setting of the training and of the language-model steps, read from the code that applies it. "
           "This file is written by `python scripts/tools/build_hyperparameters_doc.py`; do not edit it by hand "
           "(`tests/repo/test_docs.py` checks that it matches the code).", "",
           "## Training units", "",
           f"A unit is one text condition and one seed (`src/common/units.py`). Seeds: {units.SEEDS_TEXT}. The main "
           f"experiment trains {', '.join(units.MAIN_VARIANTS)} with every seed ({n_main} units); the fair-subset "
           f"ablation trains all five conditions with every seed ({n_ablation} units).", "",
           "| Condition | Variant name in the model code | Outfit text feature file |", "|---|---|---|"]
    out += [f"| {label} | `{variant}` | `{feature}` |" for label, (variant, feature) in units.VARIANTS.items()]
    out += ["", "## Outfit transformer (CP and CIR training)", "",
            f"Upstream configuration, `{relative(BASE_CONFIG)}` (the CP and CIR configurations import it unchanged):",
            "", "| Setting | Value | Line |", "|---|---|---:|"]
    out += [f"| `{name}` | `{value}` | {line} |" for name, value, line in config_settings()]
    out += ["", "Set in the training code:", "", "| What | Code | Where |", "|---|---|---|"]
    out += [f"| {what} | `{code}` | `{where}` |" for what, code, where in training_lines()]
    out += ["", "The CIR model starts from the CP model of the same unit. The training behaviour (corrected CIR hard "
            "negatives, or the model code as published) is described in `src/common/training_behavior.py`.", "",
            "## Two-Tower check", "",
            f"Module constants of `{relative(TWO_TOWER)}`:", "", "| Constant | Value | Note |", "|---|---|---|"]
    out += [f"| `{name}` | `{value}` | {comment} |" for name, value, comment in module_constants(TWO_TOWER)]
    out += ["", "## Language models", "",
            "Models at the revisions pinned in `configs/models.tsv` (`scripts/download.sh` fetches them):", "",
            "| Step | Program | Models |", "|---|---|---|"]
    for module, what, rows in LANGUAGE_MODEL_STEPS:
        models = ", ".join(f"`{paths.model(r)['repository']}` ({revision(paths.model(r))})" for r in rows)
        out.append(f"| {what} | `{relative(module_file(module))}` | {models} |")
    out += ["", "Token limits of the judge checklists (`src/judge/shared.py`, `JUDGES`):", "",
            "| Judge | Phase 1 (checklist C) | Phase 2 (checklist C*) |", "|---|---:|---:|"]
    out += [f"| {judge} (`{s['model_id']}`) | {s['phase1_max_new_tokens']} | {s['phase2_max_new_tokens']} |"
            for judge, s in judge_shared.JUDGES.items()]
    out += ["", "Decoding settings, as the programs call the models. `generate_answer()` "
            "(`src/dataprep/vision_steps.py`) passes only the token limit; the other settings are the model's own "
            "generation configuration.", ""]
    for module, _, _ in LANGUAGE_MODEL_STEPS:
        out += [f"`{relative(module_file(module))}`:", "", "```python"]
        out += [f"# line {line}\n{code}" for line, code in decoding_calls(module_file(module))]
        out += ["```", ""]
    return markdown.wrap_paragraphs("\n".join(out).rstrip("\n")) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with docs/hyperparameters.md, write nothing")
    args = parser.parse_args()
    text = document()
    if args.check:
        same = DOC.is_file() and DOC.read_text(encoding="utf-8") == text
        state = "matches the code" if same else "differs from the code: run scripts/tools/build_hyperparameters_doc.py"
        print(f"[{'CHECK' if same else 'ERROR'}] {relative(DOC)} {state}")
        return 0 if same else 1
    DOC.parent.mkdir(exist_ok=True)
    DOC.write_text(text, encoding="utf-8")
    print(f"[DOC] {relative(DOC)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
