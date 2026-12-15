#!/usr/bin/env python3
"""Code-quality rules of the repository (CPU only; no data folder, no network).

  1 functions  A function name is defined in one module only ("main" excepted).
  2 copies     No block of 8 or more code lines appears twice: in two files, or twice in one file without the two
               places overlapping; compared as written and, for Python, with every name, string and number replaced
               by ID, STR and NUM. No two Python functions of 6 or more statements are 90% alike after that
               replacement (difflib ratio over at least 60 tokens, lengths within 25%). Comments, docstrings,
               imports and blank lines are left out; a block with less than 120 characters of text, or one that
               occurs more than 50 times (boilerplate), is not compared. With the replacement, a block in which 6 or
               more lines hold only literal values (strings, f-strings and numbers with their brackets and commas,
               perhaps after "name = ", "name += " or "key: ") is not compared either: report text and tables of
               values, which a program writes as they are; their copies written word for word are still found.
  3 dead code  Every module and shell script is used by another file; every function, class and module-level name
               is used somewhere; no module has an unused import, a local variable that is never read or a
               command-line option that is never read; every file under configs/ (prompts/ and README.md aside) is
               named by a program.
  4 layouts    The names inside a run folder are written only in src/common/run_layout.py; those of the data folder
               and of Polyvore Outfits only in src/common/paths.py; those of the working copy of the model code
               only in src/common/model_copy.py. A file name is spelled in one module only. A path does not join
               a constant of these modules with a folder name written as text (run / run_layout.MAIN / "summary"):
               the module gives the folder by a function.
  5 names      Output names, folder names and identifiers carry no old table numbering (A07, T12, figure_F12, P02)
               and no retired words (fresh, preserved, official, chapter4, new_data, archived; remaining in file
               names). Every analysis writes into a folder named after its module.
  6 options    Command-line options are lowercase words joined by hyphens and each meaning has one name: --run-root
               for a run, --out-dir for the output folder, --polyvore-root for Polyvore Outfits, and the
               TORS_DATA_DIR environment variable for the data folder.
  7 size       A function has at most 100 lines and a cyclomatic complexity (computed as radon does) of at most 30;
               a module holds no script code outside functions. A line has at most 120 characters, except the lines
               inside a multi-line string (prompts, usage texts and other text a program writes, which must not
               change) and inside a shell here-document.
  8 text       No names of people, local paths, dates, decision numbers, old workspace names or old repository
               paths in the files; comments and docstrings are in English (no Chinese characters; the text a program
               writes into its outputs is not a comment); every entry point has a docstring (a header comment for
               shell scripts) with a Usage section and a working --help.
  9 docs       In the documents (README.md, the folder READMEs and docs/): every link leads to a file and heading
               that exist; every path written as code exists (runs/, .local/, _external/ and placeholders aside);
               every command "bash scripts/..." or "python <file>.py" names an existing program, and each of its
               --options appears in that program; no paragraph of prose appears twice. Every entry point of
               scripts/ and scripts/tools/ is named by a document, and so is every file of data/, results/frozen/,
               environment/ and configs/.

Every place that breaks a rule is listed. EXCEPTIONS below holds what a rule does not apply to, each with its reason;
an exception that matches nothing fails as well, so the list stays current. UNTIL_DOCS holds the findings that only
the documentation can resolve (an entry point that only a user runs, so only a document names it); they do not fail
a check while they are listed, and the list is empty once the documentation names them. NOT_SCANNED holds the
folders no rule looks at.

Usage:
    python tests/repo/test_code_quality.py                  # every check
    python tests/repo/test_code_quality.py --only 1,2,7     # some checks (8 runs every entry point with --help)
    python tests/repo/test_code_quality.py --tsv FILE       # also write every finding to FILE
"""
from __future__ import annotations

import argparse
import ast
import collections
import concurrent.futures
import difflib
import fnmatch
import hashlib
import io
import itertools
import keyword
import os
import re
import subprocess
import sys
import tempfile
import tokenize
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "src"))
from helpers import check, finish  # noqa: E402

NOT_SCANNED = {
    "third_party/": "the upstream model code, byte-identical to its release (third_party/SHA256SUMS)",
    "results/frozen/": "frozen records; their content and SHA-256 are evidence",
    "data/": "data files; their content and SHA-256 are evidence",
}
CHECKS = {1: "functions", 2: "copies", 3: "dead code", 4: "layouts", 5: "names", 6: "options", 7: "size", 8: "text",
          9: "docs"}

# What a rule does not apply to: check -> {pattern: reason}. A pattern is matched (fnmatch, case-sensitive) against
# the key of a finding, which the docstring of the check that reports it describes.
THIS_FILE = "tests/repo/test_code_quality.py"
MODEL_LINES_FIXED = ("program lines unchanged: the order in which the layers are built sets the initial weights, so "
                     "only its comments change")
HUMAN_AUDIT_NAMES = "file names of the human audit, which the frozen records name"
THESIS_METHOD_TABLES = ("the human audit writes the thesis author's computation (T30 next to A39, T31 next to A40) "
                        "into this folder of the data folder; acceptance_criteria.md names T30/A39 as the historical "
                        "computation, so the names stay with the other human-audit outputs")
SCOPE_AUDIT_KEYS = ("a key of the CIR scope report of the published runs "
                    "(RUN/ablation/fair_subset_cir_scope_audit.json), which the fair-subset steps read")
BEHAVIOR_VALUE = ("'archived' is the TORS_TRAINING_BEHAVIOR value for the published code unchanged, which the "
                  "published runs record")
LOOPS_UNCHANGED = ("the order of the statements in the training and evaluation loops decides the random numbers and "
                   "the floating-point results, so the loop bodies are not changed (the code around them is shared: "
                   "src/training/model/shared.py)")
SCRIPT_ORDER = ("the model scripts run as scripts inside the working copy, and the order of their statements is the "
                "training procedure")
RETRIEVAL_IN_LOOP = ("retrieval_top_k() is defined inside train_cir.py's training loop, so it is part of the loop "
                     "body; evaluate_cir.py defines the same function next to its evaluation, which repeats that "
                     "validation")
OUTPUT_TEXT = ("a column, key or value that a program writes into an output file (also where comments and tests name "
               "it); the text of the outputs stays as the published runs, the data folder and the result sets have it")
CRITERIA_FOLDER = ("item 1-4 of the frozen acceptance criteria (results/frozen/acceptance_criteria.md) names the "
                   "results report folder by its earlier name chapter4/")
EXCEPTIONS: dict[str, dict[str, str]] = {
    "functions": {
        "retrieval_top_k": RETRIEVAL_IN_LOOP + ": " + LOOPS_UNCHANGED,
    },
    "copies": {
        "src/training/model/outfit_transformer.py:* = src/training/model/outfit_transformer.py:*": MODEL_LINES_FIXED,
        "src/training/model/train_cir.py:<module> = src/training/model/train_cp.py:main": (
            "the CP and CIR training loops (the timer, the hard-negative switch, the optimizer step and its log, the "
            "checkpoints): " + LOOPS_UNCHANGED),
        "src/training/model/train_cp.py:main = src/training/model/train_cp.py:main": (
            "the two checkpoint saves of the training loop (best epoch, last epoch): " + LOOPS_UNCHANGED),
        "src/training/model/train_cir.py:<module> = src/training/model/train_cir.py:<module>": (
            "the two distractor loops of the validation and the two checkpoint saves, in the training loop: "
            + LOOPS_UNCHANGED),
        "src/training/model/evaluate_cp.py:main = src/training/model/train_cp.py:main": (
            "the CP evaluation (AUC, FITB accuracy) is the validation in train_cp.py's training loop: "
            + LOOPS_UNCHANGED),
        "src/training/model/evaluate_cir.py:distractor_pools = src/training/model/train_cir.py:<module>": (
            "the distractor pools of the CIR evaluation are those of the validation in train_cir.py's training loop: "
            + LOOPS_UNCHANGED),
        "src/training/model/evaluate_cir.py:count_retrieval_hits = src/training/model/train_cir.py:<module>": (
            "the Recall@K ranking of the CIR evaluation is the one of the validation in train_cir.py's training loop: "
            + LOOPS_UNCHANGED),
        "src/training/model/evaluate_cir.py:retrieval_top_k = src/training/model/train_cir.py:retrieval_top_k": (
            RETRIEVAL_IN_LOOP + ": " + LOOPS_UNCHANGED),
        "src/training/model/evaluate_cir.py:distractor_pools = src/training/model/evaluate_cir.py:distractor_pools": (
            "the two distractor loops (test split, then training split), as in train_cir.py's validation: "
            + LOOPS_UNCHANGED),
        "src/analyses/extensions/two_tower.py:train_cp_one_seed = "
        "src/analyses/extensions/two_tower.py:train_or_one_seed": (
            "the training loops of the CP and OR stages of the Two-Tower model: the order of their statements decides "
            "the random numbers and the floating-point results, so the loop bodies are not changed (the code around "
            "them is shared: start_stage, train_valid_loaders, optimizer_and_scheduler, restore_best)"),
    },
    "dead code": {
        "src/training/model/outfit_transformer.py:*": MODEL_LINES_FIXED,
    },
    "layouts": {
        THIS_FILE + ":*": "this file lists the names the rule looks for",
        "tests/*:*": ("the tests write the expected file and folder names as text, not with the constants of the code, "
                      "so that a name changed by accident fails a test (12/08 decision E)"),
        "config.json": ("two different files: two_tower.py writes config.json into each model folder (an output name, "
                        "unchanged), download.py names the Hugging Face file of that name among the files it fetches"),
        "src/training/evaluate_main_unit.py:model_code": ("a field name of evaluation_manifest.json, not a path of the "
                                                         "working copy; renaming it would change the output"),
        "src/training/model/*.py:*": ("the model scripts run inside the working copy, where src/common cannot be "
                                      "imported; ../fashionclip_data and ../polyvore_data/polyvore_outfits are the "
                                      "interface of the upstream code they extend"),
    },
    "names": {
        THIS_FILE + ":*": "this file lists the names the rule looks for",
        "*:A3[5-9]_human_audit_30_*": HUMAN_AUDIT_NAMES, "*:A4[0-3]_human_audit_30_*": HUMAN_AUDIT_NAMES,
        "*:A38_manual_archive*": HUMAN_AUDIT_NAMES, "*:A38_*reviewer*": HUMAN_AUDIT_NAMES,
        "*:A39_na_matched*": HUMAN_AUDIT_NAMES, "*:A39_same_questions_by_reviewer_*": HUMAN_AUDIT_NAMES,
        "*:A41_same_questions_by_reviewer_*": HUMAN_AUDIT_NAMES, "*:A3[67]/A3[67]*": HUMAN_AUDIT_NAMES,
        "*:T30_human_audit30_*": THESIS_METHOD_TABLES, "*:T31_human_audit30_*": THESIS_METHOD_TABLES,
        "*:T30/A39": THESIS_METHOD_TABLES, "*:T31/A40": THESIS_METHOD_TABLES,
        "*:observed_preserved_evaluator_semantics": SCOPE_AUDIT_KEYS,
        "*:preserved_pool_categories_selected": SCOPE_AUDIT_KEYS, "*:preserved_pool_category_sizes": SCOPE_AUDIT_KEYS,
        "*:preserved_train_loop_first_missing_test_fg_break": SCOPE_AUDIT_KEYS,
        "*:preserved_unfiltered_pool_sizes": SCOPE_AUDIT_KEYS, "*:not_the_preserved_evaluator": SCOPE_AUDIT_KEYS,
        "src/common/training_behavior.py:ARCHIVED*": BEHAVIOR_VALUE,
        "src/common/training_behavior.py:archived": BEHAVIOR_VALUE,
        "src/reporting/compare_with_published_run.py:archived": BEHAVIOR_VALUE,
        "tests/common/test_training_behavior.py:archived*": BEHAVIOR_VALUE,
        "tests/reporting/test_published_run_comparison.py:archived": BEHAVIOR_VALUE,
        "tests/training/test_fair_subset_identity.py:archived": BEHAVIOR_VALUE,
        "*:F34[ab]": OUTPUT_TEXT, "*:F34a/F34b": OUTPUT_TEXT, "*:T02_difference_sign": OUTPUT_TEXT,
        "*:T03_T04_ci": OUTPUT_TEXT, "*:T03_T04_multiple_testing": OUTPUT_TEXT, "*:T10_T11_ci": OUTPUT_TEXT,
        "*:T10_T11_difference_sign": OUTPUT_TEXT, "*:T30_comparison": OUTPUT_TEXT,
        "*:table_4_9_coverage_exact_against_audit_A42": OUTPUT_TEXT, "*:archived_sha256": OUTPUT_TEXT,
        "*:expected_archived_version": OUTPUT_TEXT, "*:all_versions_exactly_match_archived_freeze": OUTPUT_TEXT,
        "*:exact_archived_package_versions_*_cuda_runtime": OUTPUT_TEXT,
        "src/reporting/build_run_summary.py:chapter4": OUTPUT_TEXT, "*:total_chapter4_tables": OUTPUT_TEXT,
        "scripts/tools/acceptance_report.py:chapter4": CRITERIA_FOLDER,
        "*:evaluable_preserved_semantics": OUTPUT_TEXT, "*:fresh_fair_subset_detail_*": OUTPUT_TEXT,
        "*:fresh_delta": OUTPUT_TEXT, "*:fresh_sign": OUTPUT_TEXT, "*:full_fresh_mean": OUTPUT_TEXT,
        "*:without_factor_fresh_mean": OUTPUT_TEXT, "*:non_target_factors_preserved": OUTPUT_TEXT,
        "*:preserved_non_target_factor_core": OUTPUT_TEXT, "*:official_context_aware_*_seed1": OUTPUT_TEXT,
        "*:official_run_id": OUTPUT_TEXT, "*:raw_record_sensitivity_not_official": OUTPUT_TEXT,
        "*:tsub_outside_a16": OUTPUT_TEXT,
    },
    "options": {},
    "size": {
        "src/training/model/outfit_transformer.py:*": MODEL_LINES_FIXED,
        "src/training/model/train_cp.py:main": (
            "the script code of train_cp.py in its original order (" + SCRIPT_ORDER + "); its training loop alone has "
            "126 lines: " + LOOPS_UNCHANGED),
        "src/training/model/train_cir.py:<module>": (
            SCRIPT_ORDER + ": the config import, which seeds the random generators again, comes after set_seed(), and "
            "a star import can only stand at module level, so this code cannot move into a function without changing "
            "that order"),
        "src/training/model/train_cir.py:332": "a line of the CIR validation loop: " + LOOPS_UNCHANGED,
    },
    "text": {
        THIS_FILE + ":*": "this file holds the patterns the rule looks for",
        "LICENSE:person:*": "the copyright notice names the authors",
        "LICENSE-DATA.md:person:*": "the copyright notice names the authors",
        "CITATION.cff:person:*": "the citation names the authors",
        "src/training/model/outfit_transformer.py:entry:help": MODEL_LINES_FIXED,
        "scripts/tools/acceptance_report.py:old workspace:reproduction/docs": (
            "the key under which results/frozen/human_audit_freeze_20261118.json records the acceptance criteria"),
        "src/reporting/recompute_tables.py:old workspace:reproduction/runs": (
            "the folder the published runs' records name (the runs were made under reproduction/runs/)"),
        "src/human_audit/templates/form.html:*": ("the frozen form, which the audit writes byte for byte (its SHA-256 "
                                                  "is in results/frozen/human_audit_freeze_20261118.json)"),
        "*:old workspace:圖表_figures_tables": THESIS_METHOD_TABLES,
        "src/human_audit/analyze.py:chinese:圖表": THESIS_METHOD_TABLES,
        "src/setup/check_env.py:year of the earlier experiment:*": OUTPUT_TEXT,
        "scripts/tools/acceptance_report.py:year of the earlier experiment:*": (
            "the report's text names the thesis's results by their year, as the frozen report "
            "results/frozen/acceptance_report_20261123.md does"),
        "*pip_freeze_*.txt:date:*": "the day the package list was recorded; a record keeps its date",
        "src/human_audit/practice_form.py:date:*": (
            "the days of the two practice rounds: their seeds (random.Random(seed) draws the cases) and the names of "
            "their translation files in the data folder"),
        "src/dataprep/clo_reference.py:chinese:內搭": ("the four groups of single_items_clo.json, keys that the program "
                                                     "writes under the names of the thesis's table"),
        "src/dataprep/met_select.py:chinese:無法解析": (
            "the text that the selection puts into the next prompt after an answer without JSON (and records as its "
            "feedback): part of the prompt that the data folder was made with"),
    },
    "docs": {},
}
# Findings that only the documentation resolves: check -> {pattern: reason}. Matched like EXCEPTIONS.
UNTIL_DOCS: dict[str, dict[str, str]] = {}  # empty since docs/reproduce.md names every entry point

# ---------------------------------------------------------------------------------------------------------------
# Rule data
# ---------------------------------------------------------------------------------------------------------------
WINDOW = 8  # copies: lines per compared block
MIN_BLOCK_CHARS = 120  # copies: a block with less text than this is not compared
MAX_BLOCK_REPEATS = 50  # copies: a block that occurs more often than this is boilerplate
# copies, after the replacement: a line of literal values only (OPEN_QUESTIONS Q69), and how many such lines in a
# block keep it from being compared
VALUE_LINE = re.compile(r"^(ID (\+?=|:) |ID = \( )?((STR|NUM|[,:()\[\]{}*-]) ?)*$")
MIN_VALUE_LINES = 6
SIMILAR_STATEMENTS = 6  # copies: functions with at least this many statements are compared as a whole
SIMILAR_TOKENS = 60  # ... and at least this many tokens
SIMILAR_RATIO = 0.90  # ... and reported from this difflib ratio on
SIMILAR_SPREAD = 0.25  # ... when their token counts differ by at most this share
MAX_LINES = 100
MAX_COMPLEXITY = 30
MAX_LINE_CHARS = 120

RUN_LAYOUT = {
    "FINAL_SUMMARY.txt", "INDEX.md", "ITEMS_STATUS.json", "ITEMS_STATUS.md", "README.txt", "RUN_STATUS.txt",
    "ablation", "results_report", "data_source.txt", "environment", "extensions", "finished_utc.txt", "frozen_splits",
    "git_commit.txt", "git_remote.txt", "git_status_start.txt", "logs", "main", "published_run_comparison.json",
    "published_run_comparison.txt", "reproduction_summary.json", "reproduction_summary.md", "secondary",
    "started_utc.txt",
    "statistics", "supplementary", "training_behavior.txt", "full_train_manifest.json", "summary", "runs",
    "fair_subset_run_manifest.json", "cp_best_ckpt.pt", "cir_best_ckpt.pt", "cp_full_train.log",
    "cir_full_train.log", "evaluation", "exclusive_run.lock", "fair_subset_batch_status.json",
    "fair_subset_reconstruction", "fair_subset_or_query_ids.csv", "collected", "preflight", "EXTENSIONS_STATUS.txt",
}
DATA_LAYOUT = {
    "clo", "clo_reference", "describe", "features", "freeze", "human_audit", "human_audit_practice", "judge", "met",
    "met_list", "temperature", "wos",
}
POLYVORE_LAYOUT = {
    "disjoint", "nondisjoint", "images", "polyvore_item_metadata.json", "polyvore_outfit_titles.json",
    "categories.csv",
}
COPY_LAYOUT = {"model_code", "fashionclip_data", "polyvore_data", "polyvore_outfits", "experiments", "config"}
REPOSITORY_LAYOUT = {"runs", "results"}  # the folders of the repository (runs is also a folder of a run)
LAYOUTS = (
    ("run folder", "src/common/run_layout.py", RUN_LAYOUT),
    ("data folder", "src/common/paths.py", DATA_LAYOUT),
    ("Polyvore Outfits", "src/common/paths.py", POLYVORE_LAYOUT),
    ("working copy of the model code", "src/common/model_copy.py", COPY_LAYOUT),
    ("repository folder", "src/common/paths.py", REPOSITORY_LAYOUT),
)
LAYOUT_OWNERS = {owner for _, owner, _ in LAYOUTS}
DATA_FILE = re.compile(r"[\w.{}*-]+\.(?:json|jsonl|csv|tsv|txt|md|pt|log|svg|png|pkl|lock|html)$")
PER_FOLDER_NAMES = {"summary.md", "manifest.json"}  # names every analysis uses inside its own folder

OLD_NUMBER = re.compile(r"^(?:[ATFatf]\d{2}[a-z]?|P\d{2})$")
RETIRED_WORDS = {"fresh", "preserved", "official", "chapter4", "archived"}
RETIRED_IN_FILE_NAMES = {"remaining"}

OPTION_FORMAT = re.compile(r"^(?:--[a-z0-9]+(?:-[a-z0-9]+)*|-[A-Za-z])$")
RUN_INTERNAL = "--run-root (the folder follows from src/common/run_layout.py)"
OPTION_NAMES = {
    "--run": "--run-root", "--run-dir": "--run-root", "--input-dir": RUN_INTERNAL, "--ablation-dir": RUN_INTERNAL,
    "--counterfactual-dir": RUN_INTERNAL, "--detail-dir": RUN_INTERNAL,
    "--main-detail-dir": RUN_INTERNAL, "--manifest-dir": RUN_INTERNAL, "--extensions-dir": RUN_INTERNAL,
    "--supplementary-dir": RUN_INTERNAL, "--fair-subset-dir": RUN_INTERNAL, "--report-dir": RUN_INTERNAL,
    "--environment-dir": RUN_INTERNAL,
    "--out": "--out-dir", "--out-root": "--out-dir", "--output": "--out-dir", "--output-dir": "--out-dir",
    "--output-base": "--out-dir", "--work-dir": "--out-dir", "--figures-dir": "--out-dir",
    "--data-dir": "the TORS_DATA_DIR environment variable",
    "--polyvore": "--polyvore-root", "--polyvore-dir": "--polyvore-root",
    "--results": "--results-dir", "--legacy": "--legacy-run-root", "--legacy-dir": "--legacy-data-dir",
    "--reference": "--reference-run-root",
}

# Names of people and the words for them, as the first 16 hex digits of the SHA-256 of the lowercased word, so that
# this file does not contain them.
PEOPLE = {
    "a03a56db9eacb424", "23d8a3e18c7316e4", "e0e25aa84e35ea85", "97840220f6132c7f", "9ce9c487d12d8d75",
    "aa7088ae52e506cd", "e1aa7de16ed22c20", "92f4a046cae23e0e", "5aa26fc696f4a0eb", "669c32d7517994ee",
    "9310974bef060fdc", "1f45d96b1723384c", "1e28b0f96e44fb2f", "2161403032b8314a", "1057a9604e04b274",
    "3ec7e6111cd62b68", "0834c2d60725ac59", "c857d09db23e6822", "c70eca6b0f88f44d", "bcac134f9ebfd754",
    "b05f1c1404a2fbbb", "6ae9456659ce9da2", "456e01f9206141b9",
}
TEXT_PATTERNS = (
    ("local path", re.compile(r"/home/[A-Za-z0-9._-]+/|/mnt/[a-z]/|[A-Za-z]:\\\\?Users|\\\\wsl(?:\.localhost|\$)")),
    ("date", re.compile(r"(?<![\w-])20\d\d[-_][01]\d[-_][0-3]\d(?![\w-])|(?<!\d)20[2-3]\d[01]\d[0-3]\d(?!\d)")),
    ("year of the earlier experiment", re.compile(r"(?<![\w/.-])2025(?![\w/.-])")),
    ("decision number", re.compile(r"\bD\d{1,2}\b|決定\s*\d|\b[Dd]ecision\s+\d")),
    ("old workspace", re.compile(r"0[123]_(?:資料建構|模型訓練和驗證|實驗與結果)|valid_description|圖表_figures_tables"
                                 r"|\breproduction/(?:scripts|docs|results|prompts|runs)\b"
                                 r"|\b(?:handoff|handover|notebooks?|ipynb)\b", re.IGNORECASE)),
)
RUN_ID = re.compile(r"\bfull_\d{8}T\d{6}Z\b")  # the published runs' folder names
URL = re.compile(r"https?://\S+")


# ---------------------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Finding:
    check: str
    key: str  # what EXCEPTIONS patterns are matched against
    where: str  # path:line
    message: str


@dataclass
class Module:
    path: str
    text: str
    tree: ast.Module

    @property
    def lines(self) -> list[str]:
        return self.text.splitlines()


def repo_files() -> list[str]:
    """The files of the repository (tracked, or new and not ignored) outside NOT_SCANNED, relative to its root."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=REPO,
                             capture_output=True, check=True).stdout.decode("utf-8")
        files = [f for f in out.split("\0") if f]
    except (OSError, subprocess.CalledProcessError):  # an unpacked archive without git
        skipped = {".git", "runs", ".local", ".work", ".repro_work", "__pycache__", "_external"}
        files = [p.relative_to(REPO).as_posix() for p in REPO.rglob("*")
                 if p.is_file() and not skipped & set(p.relative_to(REPO).parts) and not p.name.startswith(".venv")]
    return sorted(f for f in files if (REPO / f).is_file() and not f.startswith(tuple(NOT_SCANNED)))


def file_text(path: str) -> str | None:
    """The file's text, or None for a binary file."""
    try:
        return (REPO / path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def docstrings(tree: ast.AST) -> list[ast.Constant]:
    """The docstring nodes of a module and of its classes and functions."""
    nodes = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                    and isinstance(first.value.value, str):
                nodes.append(first.value)
    return nodes


def strings(mod: Module) -> list[ast.Constant]:
    """The string constants of a module that are not docstrings."""
    skip = {id(n) for n in docstrings(mod.tree)}
    return [n for n in ast.walk(mod.tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip]


def function_spans(tree: ast.AST) -> list[tuple[int, int, str]]:
    """(first line, last line, qualified name) of every function and method."""
    spans = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not isinstance(child, ast.ClassDef):
                    spans.append((child.lineno, child.end_lineno, prefix + child.name))
                visit(child, prefix + child.name + ".")
            else:
                visit(child, prefix)
    visit(tree, "")
    return spans


def enclosing(spans: list[tuple[int, int, str]], line: int) -> str:
    """The innermost function that holds the line, or <module>."""
    inside = [s for s in spans if s[0] <= line <= s[1]]
    return max(inside)[2] if inside else "<module>"


def is_shell_library(path: str, shells: dict[str, str]) -> bool:
    """A shell file that other shell scripts source instead of running it (a source or . command, not a sentence
    of a comment that ends before the file's name)."""
    name = re.escape(Path(path).name)
    return any(re.search(rf"^[^#\n]*\bsource\s+\S*{name}|^\s*\.\s+\S*{name}", text, re.MULTILINE)
               for p, text in shells.items() if p != path)


def name_words(name: str) -> list[str]:
    """The words of an identifier or a file name: split at non-alphanumeric characters and at camelCase steps."""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [w for w in re.split(r"[^A-Za-z0-9]+", name) if w]


# ---------------------------------------------------------------------------------------------------------------
# 1 functions
# ---------------------------------------------------------------------------------------------------------------
def module_functions(tree: ast.AST) -> list[tuple[str, int]]:
    """(name, line) of the module-level and nested functions; methods are left out."""
    found = []

    def visit(node: ast.AST, in_class: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not in_class:
                    found.append((child.name, child.lineno))
                visit(child, False)
            else:
                visit(child, isinstance(child, ast.ClassDef) or in_class)
    visit(tree, False)
    return found


def check_functions(mods: list[Module]) -> list[Finding]:
    """Key: the function name."""
    places = collections.defaultdict(list)
    for mod in mods:
        for name, line in module_functions(mod.tree):
            if name != "main":
                places[name].append(f"{mod.path}:{line}")
    findings = []
    for name, where in sorted(places.items()):
        modules = {w.rsplit(":", 1)[0] for w in where}
        if len(modules) > 1:
            findings.append(Finding("functions", name, where[0],
                                    f"'{name}' is defined in {len(modules)} modules: {', '.join(where)}"))
    return findings


# ---------------------------------------------------------------------------------------------------------------
# 2 copies
# ---------------------------------------------------------------------------------------------------------------
def python_code_lines(mod: Module) -> list[tuple[int, str]]:
    """(line, stripped text) of the code lines: comments, docstrings, imports and blank lines left out."""
    skip: set[int] = set()
    for node in docstrings(mod.tree):
        skip.update(range(node.lineno, node.end_lineno + 1))
    for node in ast.walk(mod.tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            skip.update(range(node.lineno, node.end_lineno + 1))
    comment_at = {tok.start[0]: tok.start[1] for tok in tokenize.generate_tokens(io.StringIO(mod.text).readline)
                  if tok.type == tokenize.COMMENT}
    out = []
    for no, line in enumerate(mod.lines, 1):
        if no not in skip:
            text = line[:comment_at[no]] if no in comment_at else line
            if text.strip():
                out.append((no, text.strip()))
    return out


def shell_code_lines(text: str) -> list[tuple[int, str]]:
    """(line, stripped text) of the commands of a shell script: comments, blank lines and here-documents (usage
    texts, files the script writes) left out."""
    out, end = [], None
    for no, line in enumerate(text.splitlines(), 1):
        if end is not None:
            end = None if line.strip() == end else end
            continue
        if line.strip() and not line.strip().startswith("#"):
            out.append((no, line.strip()))
            heredoc = re.search(r"<<-?\s*['\"]?(\w+)['\"]?", line)
            end = heredoc.group(1) if heredoc else None
    return out


FSTRING_START = getattr(tokenize, "FSTRING_START", None)
FSTRING_END = getattr(tokenize, "FSTRING_END", None)


def line_tokens(mod: Module) -> dict[int, list[str]]:
    """The tokens of every line, with every name (keywords aside) replaced by ID, every string by STR and every
    number by NUM; the parts of an f-string count as one STR."""
    by_line: dict[int, list[str]] = collections.defaultdict(list)
    depth = 0
    for tok in tokenize.generate_tokens(io.StringIO(mod.text).readline):
        if FSTRING_START is not None and tok.type == FSTRING_START:
            if depth == 0:
                by_line[tok.start[0]].append("STR")
            depth += 1
        elif FSTRING_END is not None and tok.type == FSTRING_END:
            depth -= 1
        elif depth:
            continue
        elif tok.type == tokenize.NAME:
            by_line[tok.start[0]].append(tok.string if keyword.iskeyword(tok.string) else "ID")
        elif tok.type == tokenize.STRING:
            by_line[tok.start[0]].append("STR")
        elif tok.type == tokenize.NUMBER:
            by_line[tok.start[0]].append("NUM")
        elif tok.type == tokenize.OP:
            by_line[tok.start[0]].append(tok.string)
    return by_line


def renamed_lines(lines: list[tuple[int, str]], tokens: dict[int, list[str]]) -> list[tuple[int, str]]:
    """The code lines as their placeholder tokens (a line with no token of its own, inside a string, is left out)."""
    return [(no, " ".join(tokens[no])) for no, _ in lines if tokens.get(no)]


def block_pairs(units: dict[str, list[tuple[int, str]]], texts: dict[str, dict[int, str]],
                values_skipped: bool = False) -> dict:
    """{(file a, file b): {(start a, start b)}} of the WINDOW-line blocks that are equal; files sorted, and in one
    file the second place starts at least WINDOW lines after the first. values_skipped: a block with MIN_VALUE_LINES
    lines of literal values (VALUE_LINE; renamed lines) is not compared."""
    index = collections.defaultdict(list)
    for path, lines in units.items():
        for i in range(len(lines) - WINDOW + 1):
            window = lines[i:i + WINDOW]
            if values_skipped and sum(bool(VALUE_LINE.match(text)) for _, text in window) >= MIN_VALUE_LINES:
                continue
            if sum(len(texts[path][no]) for no, _ in window) >= MIN_BLOCK_CHARS:
                index[tuple(text for _, text in window)].append((path, i))
    starts = collections.defaultdict(set)
    for places in index.values():
        if len(places) > MAX_BLOCK_REPEATS:
            continue
        for (pa, ia), (pb, ib) in itertools.combinations(sorted(places), 2):
            if pa != pb or ib - ia >= WINDOW:
                starts[(pa, pb)].add((ia, ib))
    return starts


def blocks(starts: dict) -> list[tuple[str, str, int, int, int]]:
    """(file a, file b, start a, start b, length) of the longest runs of equal blocks; in one file a run ends
    before it reaches the second place."""
    found = []
    for (pa, pb), pairs in sorted(starts.items()):
        for ia, ib in sorted(pairs):
            if (ia - 1, ib - 1) in pairs:
                continue  # inside a block that started earlier
            n = 1
            while (ia + n, ib + n) in pairs:
                n += 1
            length = n + WINDOW - 1
            if pa == pb:
                length = min(length, ib - ia)
            found.append((pa, pb, ia, ib, length))
    return found


def function_token_lists(mod: Module, tokens: dict[int, list[str]], lines: list[tuple[int, str]]):
    """(qualified name, first line, last line, tokens) of the functions with at least SIMILAR_STATEMENTS statements
    and SIMILAR_TOKENS tokens of code (comments, docstrings and imports left out)."""
    code = [no for no, _ in lines]
    spans = {(s[0], s[1]): s[2] for s in function_spans(mod.tree)}
    found = []
    for node in ast.walk(mod.tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            statements = sum(isinstance(n, ast.stmt) for n in body_nodes(node))
            toks = [t for no in code if node.lineno <= no <= node.end_lineno for t in tokens.get(no, [])]
            if statements >= SIMILAR_STATEMENTS and len(toks) >= SIMILAR_TOKENS:
                found.append((spans[(node.lineno, node.end_lineno)], node.lineno, node.end_lineno, toks))
    return found


def similar_functions(funcs: list[tuple[str, str, int, int, list[str]]]) -> list[Finding]:
    """Pairs of functions that are SIMILAR_RATIO alike after renaming. Key as for the blocks."""
    alphabet: dict[str, str] = {}
    items = []
    for path, name, first, last, toks in funcs:
        seq = "".join(alphabet.setdefault(t, chr(0x4E00 + len(alphabet))) for t in toks)
        items.append((len(seq), path, name, first, last, seq, collections.Counter(seq)))
    items.sort()
    findings = []
    for i, (la, pa, na, fa, ea, sa, ca) in enumerate(items):
        for lb, pb, nb, fb, eb, sb, cb in items[i + 1:]:
            if la < (1 - SIMILAR_SPREAD) * lb:
                break
            if pa == pb and (fa <= fb <= eb <= ea or fb <= fa <= ea <= eb):
                continue  # one function inside the other
            if 2 * sum((ca & cb).values()) < SIMILAR_RATIO * (la + lb):
                continue  # the upper bound of the ratio is already too low
            ratio = difflib.SequenceMatcher(None, sa, sb, autojunk=False).ratio()
            if ratio >= SIMILAR_RATIO:
                (p1, n1, f1), (p2, n2, f2) = sorted([(pa, na, fa), (pb, nb, fb)])
                findings.append(Finding("copies", f"{p1}:{n1} = {p2}:{n2}", f"{p1}:{f1}",
                                        f"{n1}() and {n2}() are {ratio:.0%} alike after renaming: {p1}:{f1} and "
                                        f"{p2}:{f2}"))
    return findings


def check_copies(mods: list[Module], shells: dict[str, str]) -> list[Finding]:
    """Key: "<file>:<function> = <file>:<function>", the functions where the copy starts (files sorted; the same
    file twice for a copy inside one file)."""
    spans = {m.path: function_spans(m.tree) for m in mods}
    exact = {m.path: python_code_lines(m) for m in mods}
    exact.update({p: shell_code_lines(t) for p, t in shells.items()})
    texts = {p: dict(lines) for p, lines in exact.items()}
    tokens = {m.path: line_tokens(m) for m in mods}
    renamed = {m.path: renamed_lines(exact[m.path], tokens[m.path]) for m in mods}
    exact_starts = block_pairs(exact, texts)
    findings = []

    exact_lines = {(pa, pb, exact[pa][ia + k][0], exact[pb][ib + k][0])
                   for (pa, pb), pairs in exact_starts.items() for ia, ib in pairs for k in range(WINDOW)}
    found = []  # (length, file a, file b, first line a, last line a, first line b, last line b, how)
    for units, starts in ((exact, exact_starts), (renamed, block_pairs(renamed, texts, values_skipped=True))):
        for pa, pb, ia, ib, length in blocks(starts):
            a, b = units[pa], units[pb]
            lines = [(a[ia + k][0], b[ib + k][0]) for k in range(length)]
            how = "identical" if all((pa, pb, x, y) in exact_lines for x, y in lines) else "renamed"
            found.append((length, pa, pb, lines[0][0], lines[-1][0], lines[0][1], lines[-1][1], how))
    kept = []
    for length, pa, pb, a0, a1, b0, b1, how in sorted(found, key=lambda f: (-f[0], f[1:])):
        if any(pa == k[1] and pb == k[2] and a0 <= k[4] and k[3] <= a1 and b0 <= k[6] and k[5] <= b1 for k in kept):
            continue  # another alignment of a region reported already
        kept.append((length, pa, pb, a0, a1, b0, b1, how))
        key = f"{pa}:{enclosing(spans.get(pa, []), a0)} = {pb}:{enclosing(spans.get(pb, []), b0)}"
        findings.append(Finding("copies", key, f"{pa}:{a0}", f"{length} {how} code lines: {pa}:{a0}-{a1} and "
                                                             f"{pb}:{b0}-{b1}"))
    funcs = [(m.path, *f) for m in mods for f in function_token_lists(m, tokens[m.path], exact[m.path])]
    copied = {f.key for f in findings}  # a pair of functions with a copied block is reported once
    return findings + [f for f in similar_functions(funcs) if f.key not in copied]


# ---------------------------------------------------------------------------------------------------------------
# 3 dead code
# ---------------------------------------------------------------------------------------------------------------
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
DOTTED = re.compile(r"[A-Za-z_][\w.]*")


def references(mods: list[Module], other_texts: dict[str, str]) -> collections.Counter:
    """How often each name is used: names read, attributes read, imported names, strings that are a (dotted) name,
    and the words of the shell scripts and configs."""
    refs: collections.Counter = collections.Counter()
    for mod in mods:
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Store):
                refs[node.id] += 1
            elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Store):
                refs[node.attr] += 1
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    refs[alias.name] += 1
        for node in strings(mod):
            if DOTTED.fullmatch(node.value):
                refs.update(node.value.split("."))
    for text in other_texts.values():
        refs.update(IDENTIFIER.findall(text))
    return refs


def unused_definitions(mod: Module, refs: collections.Counter) -> list[Finding]:
    """Functions, classes and module-level names that nothing uses. Key: "<file>:<name>"."""
    found = []
    test_cases = [n for n in ast.walk(mod.tree) if isinstance(n, ast.ClassDef)
                  and any(ast.unparse(b).endswith("TestCase") for b in n.bases)]
    run_by_unittest = {id(c) for c in test_cases} | {id(f) for c in test_cases for f in c.body
                                                     if isinstance(f, ast.FunctionDef) and f.name.startswith("test")}
    for node in ast.walk(mod.tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and id(node) not in run_by_unittest:
            if not (node.name.startswith("__") and node.name.endswith("__")) and node.name != "forward" \
                    and not refs[node.name]:
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                found.append((node.lineno, node.name, f"{kind} '{node.name}' is never used"))
    for stmt in mod.tree.body:
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] \
            if isinstance(stmt, ast.AnnAssign) else []
        for target in targets:
            for node in ast.walk(target):
                if isinstance(node, ast.Name) and not node.id.startswith("__") and not refs[node.id]:
                    found.append((node.lineno, node.id, f"module-level name '{node.id}' is never used"))
    return [Finding("dead code", f"{mod.path}:{name}", f"{mod.path}:{line}", msg) for line, name, msg in found]


def unused_imports(mod: Module) -> list[Finding]:
    """Imported names the module never reads. Key: "<file>:<name>"."""
    if mod.path.endswith("__init__.py"):
        return []
    read = {n.id for n in ast.walk(mod.tree) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Store)}
    read |= {n.value for n in strings(mod) if IDENTIFIER.fullmatch(n.value)}  # __all__
    found = []
    for node in ast.walk(mod.tree):
        if isinstance(node, ast.Import):
            bound = [(a.asname or a.name.split(".")[0], a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            bound = [(a.asname or a.name, a.name) for a in node.names if a.name != "*"]
        else:
            continue
        found += [Finding("dead code", f"{mod.path}:{name}", f"{mod.path}:{node.lineno}",
                          f"import '{full}' is never used") for name, full in bound if name not in read]
    return found


def body_nodes(func: ast.AST, into_lambdas: bool = False):
    """The nodes of a function's own body, without descending into nested functions and classes (nor lambdas,
    unless into_lambdas)."""
    nested = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef) + (() if into_lambdas else (ast.Lambda,))
    stack = list(ast.iter_child_nodes(func))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, nested):
            stack.extend(ast.iter_child_nodes(node))


def unused_locals(mod: Module) -> list[Finding]:
    """Local variables that are assigned and never read. Key: "<file>:<function>.<name>"."""
    found = []
    for func in ast.walk(mod.tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        read, declared = set(), set()
        for node in ast.walk(func):
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                declared.update(node.names)
            elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Store):
                read.add(node.id)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                read.add(node.target.id)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("locals", "vars"):
                read.add("*")
        assigned: dict[str, int] = {}
        for node in body_nodes(func):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] \
                if isinstance(node, ast.AnnAssign) and node.value is not None else [node.optional_vars] \
                if isinstance(node, ast.withitem) else []
            for t in targets:
                if isinstance(t, ast.Name):
                    assigned.setdefault(t.id, t.lineno)
        if "*" in read:
            continue
        found += [Finding("dead code", f"{mod.path}:{func.name}.{name}", f"{mod.path}:{line}",
                          f"local variable '{name}' of {func.name}() is never read")
                  for name, line in assigned.items() if name not in read | declared and not name.startswith("_")]
    return found


def option_dest(call: ast.Call) -> tuple[str, str] | None:
    """(option, dest) of an add_argument call, or None for help/version actions."""
    names = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    keywords = {k.arg: k.value for k in call.keywords}
    action = keywords.get("action")
    if not names or (isinstance(action, ast.Constant) and action.value in ("help", "version")):
        return None
    if isinstance(keywords.get("dest"), ast.Constant):
        return names[0], keywords["dest"].value
    longs = [n for n in names if n.startswith("--")]
    return names[0], (longs[0] if longs else names[0]).lstrip("-").replace("-", "_")


def add_argument_calls(mod: Module) -> list[ast.Call]:
    return [n for n in ast.walk(mod.tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "add_argument"]


def unused_python_options(mod: Module) -> list[Finding]:
    """Command-line options whose value the module never reads. Key: "<file>:<option>"."""
    calls = add_argument_calls(mod)
    if not calls or any(isinstance(n, ast.Attribute) and n.attr == "__dict__" for n in ast.walk(mod.tree)) \
            or any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "vars"
                   for n in ast.walk(mod.tree)):
        return []
    read = {n.attr for n in ast.walk(mod.tree) if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Store)}
    read |= {n.value for n in strings(mod)}
    found = []
    for call in calls:
        option = option_dest(call)
        if option and option[1] not in read:
            found.append(Finding("dead code", f"{mod.path}:{option[0]}", f"{mod.path}:{call.lineno}",
                                 f"option {option[0]} is never read (args.{option[1]})"))
    return found


SHELL_CASE = re.compile(r"^\s*((?:-[A-Za-z]\|)?--[\w-]+(?:\|--?[\w-]+)*)\)\s*(.*)$")


def shell_options(text: str) -> list[tuple[int, list[str], str]]:
    """(line, options, rest of the line) of every option branch of the shell script's case statements."""
    out = []
    for no, line in enumerate(text.splitlines(), 1):
        m = SHELL_CASE.match(line)
        if m:
            out.append((no, m.group(1).split("|"), m.group(2)))
    return out


def unused_shell_options(path: str, text: str) -> list[Finding]:
    """Option branches that set a variable the script never reads. Key: "<file>:<option>"."""
    lines = text.splitlines()
    found = []
    for no, options, rest in shell_options(text):
        for var in re.findall(r"\b([A-Z_][A-Z0-9_]*)=", rest):
            uses = sum(len(re.findall(r"\$\{?" + var + r"\b", line)) for i, line in enumerate(lines, 1) if i != no)
            if not uses:
                found.append(Finding("dead code", f"{path}:{options[-1]}", f"{path}:{no}",
                                     f"option {options[-1]} sets {var}, which the script never reads"))
    return found


def unused_files(mods: list[Module], shells: dict[str, str], texts: dict[str, str]) -> list[Finding]:
    """Modules and shell scripts that no other file imports, runs or names. Key: the file."""
    imported = set()
    for mod in mods:
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                imported.update(f"{node.module}.{a.name}" for a in node.names)
    candidates = [m.path for m in mods if m.path.startswith(("src/", "scripts/"))
                  and not m.path.endswith("__init__.py")]
    candidates += [p for p in shells if p.startswith(("src/", "scripts/")) and not is_shell_library(p, shells)]
    found = []
    for path in candidates:
        dotted = Path(path).relative_to("src").with_suffix("").as_posix().replace("/", ".") \
            if path.startswith("src/") else ""
        names = {dotted, dotted.rsplit(".", 1)[-1]} if path.startswith("src/training/model/") else {dotted}
        name = re.compile(rf"(?<![\w.-]){re.escape(Path(path).name)}(?![\w-])")
        stem = re.compile(rf"(?<![\w.-]){re.escape(Path(path).stem)}(?![\w-])")
        # a module may be named by its stem, as a step list of a shell script names it; a shell script is run by its
        # file name (a stem such as "judge" is also an ordinary word)
        by_stem = path.endswith(".py") and any(stem.search(text) for p, text in shells.items() if p != path)
        if names & imported or any(name.search(text) for p, text in texts.items() if p not in (path, THIS_FILE)) \
                or by_stem:
            continue
        found.append(Finding("dead code", path, f"{path}:1", "no other file imports, runs or names this file"))
    return found


def unread_configs(files: list[str], mods: list[Module], shells: dict[str, str]) -> list[Finding]:
    """Files under configs/ (prompts/ and the folder's README.md aside) whose name no program under src/ or scripts/
    writes in its code (a string of a Python module, a command of a shell script). Key: the file."""
    code = [n.value for m in mods if m.path.startswith(("src/", "scripts/")) for n in strings(m)]
    code += [line for p, t in shells.items() if p.startswith(("src/", "scripts/")) for _, line in shell_code_lines(t)]
    found = []
    for path in files:
        if path.startswith("configs/") and not path.startswith("configs/prompts/") and path != "configs/README.md":
            name = re.compile(rf"(?<![\w.-]){re.escape(Path(path).name)}(?![\w-])")
            if not any(name.search(text) for text in code):
                found.append(Finding("dead code", path, f"{path}:1", "no program reads this configuration file"))
    return found


# ---------------------------------------------------------------------------------------------------------------
# 4 layouts
# ---------------------------------------------------------------------------------------------------------------
def string_values(node: ast.AST) -> list[str]:
    """The literal text of a string constant, or the literal parts of an f-string."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        return [v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
    return []


# The analyses' code folders src/analyses/supplementary|secondary|extensions/ have the names of the run folders their
# programs write (TARGET_STRUCTURE.md section 5): the name right after "analyses" in a path is the code folder.
CODE_FOLDER_PARENT = "analyses"


def named_parts(pieces: list[tuple[int, str | None]]) -> list[tuple[int, str]]:
    """(line, name) of the folder and file names of one path, given as its pieces in order, (line, text) or (line,
    None) for a piece that is not literal text; without the code folder that follows "analyses"."""
    out, previous = [], None
    for line, value in pieces:
        if value is None:
            previous = None
            continue
        for part in value.split("/"):
            if part:
                if previous != CODE_FOLDER_PARENT:
                    out.append((line, part))
                previous = part
    return out


def division_operands(node: ast.AST) -> list[ast.AST]:
    """The operands of a chain of "/" (a / b / c), left to right."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return division_operands(node.left) + division_operands(node.right)
    return [node]


PATH_CALLS = ("Path", "PurePath", "join", "joinpath", "in_data")  # calls whose arguments are the parts of a path


def path_parts(mod: Module) -> list[tuple[int, str]]:
    """(line, name) of the folder and file names a module writes into paths: the operands of "/", the arguments
    of Path(), os.path.join(), joinpath() and paths.in_data(), and every string that holds a "/" and no space
    (named_parts)."""
    found = []

    def add_parts(node: ast.AST) -> None:
        for value in string_values(node):
            found.extend(named_parts([(node.lineno, value)]))
    for node in ast.walk(mod.tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            pieces = []
            for operand in division_operands(node):
                if isinstance(operand, ast.Constant) and isinstance(operand.value, str):
                    pieces.append((operand.lineno, operand.value))
                else:
                    pieces.append((operand.lineno, None))
                    add_parts(operand)
            found.extend(named_parts(pieces))
        elif isinstance(node, ast.Call):
            func = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if func in PATH_CALLS:
                for arg in node.args:
                    add_parts(arg)
    for node in strings(mod):
        if "/" in node.value and not re.search(r"\s", node.value):
            add_parts(node)
        elif node.value in ALL_LAYOUT_NAMES and re.search(r"[._A-Z]", node.value):
            found.append((node.lineno, node.value))
    return sorted(set(found))


ALL_LAYOUT_NAMES = set().union(*(names for _, _, names in LAYOUTS))


def shell_path_parts(text: str) -> list[tuple[int, str]]:
    found = []
    for no, line in shell_code_lines(text):
        for token in re.findall(r"[\w.${}*/-]+", line):
            if "/" in token:
                found.extend(named_parts([(no, token)]))
            elif token in ALL_LAYOUT_NAMES and re.search(r"[._A-Z]", token):
                found.append((no, token))
    return found


def excepted_file(check_name: str, path: str) -> bool:
    """Whether an exception of the check covers every finding of the file ("<file>:*")."""
    return any(fnmatch.fnmatchcase(f"{path}:\0", pattern) for pattern in EXCEPTIONS[check_name])


# The names under which modules import the location modules, and the module each stands for
LAYOUT_MODULES = {"run_layout": "src/common/run_layout.py", "paths": "src/common/paths.py",
                  "judge_paths": "src/common/judge_paths.py", "model_copy": "src/common/model_copy.py"}
LAYOUT_ROOTS = {"REPO_ROOT", "RUNS"}  # they start a path as a run folder does: what follows them is not a layout name
FILE_NAME = re.compile(r"\.[A-Za-z0-9]{1,5}$|SUFFIX\}$")  # an extension, or a constant suffix (paths.RAW_SUFFIX)


def layout_constant(node: ast.AST) -> str | None:
    """"run_layout.MAIN" for a constant of a location module (an upper-case attribute of its import name), the
    roots aside."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in LAYOUT_MODULES \
            and node.attr.isupper() and node.attr not in LAYOUT_ROOTS:
        return f"{node.value.id}.{node.attr}"
    return None


def folder_texts(node: ast.AST) -> tuple[list[str], list[str]]:
    """(constants, folder names written as text) of one piece of a path: a string, an f-string (its values may be
    constants) or a constant. A part of the text between "/" is a folder name when it holds a letter outside its
    placeholders ({}, <...>) and is not a file name (it has no extension), an upper-case placeholder (RUN) or ".."."""
    constant = layout_constant(node)
    if constant:
        return [constant], []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        constants, text = [], re.sub(r"\{\w*\}", "{}", node.value)
    elif isinstance(node, ast.JoinedStr):
        constants = [c for v in node.values if isinstance(v, ast.FormattedValue) for c in [layout_constant(v.value)]
                     if c]
        text = "".join(v.value if isinstance(v, ast.Constant) else
                       "{%s}" % (getattr(v.value, "attr", "") if layout_constant(v.value) else "") for v in node.values)
    else:
        return [], []
    folders = []
    for part in text.split("/"):
        bare = re.sub(r"<[^>]*>|\{\w*\}", "", part)
        if re.search(r"[a-z]", bare) and not FILE_NAME.search(part) and "<" not in part:
            folders.append(part)
    return constants, folders


def mixed_paths(mod: Module) -> list[tuple[int, list[str], list[str]]]:
    """(line, constants, folder names written as text) of every path of the module that holds both: a chain of "/",
    the arguments of a path call (PATH_CALLS), or an f-string outside them with a "/" and no space."""
    found, inside = [], set()
    for node in ast.walk(mod.tree):
        pieces = []
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and id(node) not in inside:
            pieces = division_operands(node)
            inside.update(id(n) for n in ast.walk(node))
        elif isinstance(node, ast.Call):
            func = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            pieces = list(node.args) if func in PATH_CALLS else []
            inside.update(id(n) for a in pieces for n in ast.walk(a) if isinstance(n, ast.JoinedStr))
        elif isinstance(node, ast.JoinedStr) and id(node) not in inside:
            text = "".join(string_values(node))
            pieces = [node] if "/" in text and not re.search(r"\s", text) else []
        constants, folders = [], []
        for piece in pieces:
            c, f = folder_texts(piece)
            constants += c
            folders += f
        if constants and folders:
            found.append((node.lineno, constants, folders))
    return found


def check_layouts(mods: list[Module], shells: dict[str, str]) -> list[Finding]:
    """Key: "<file>:<name>"; for a file name spelled in several modules: the file name; for a path that joins a
    constant with a folder name written as text: "<file>:<constant> + <folder name>"."""
    parts = {m.path: path_parts(m) for m in mods}
    parts.update({p: shell_path_parts(t) for p, t in shells.items() if not is_shell_library(p, shells)})
    findings = []
    for path, found in sorted(parts.items()):
        if path in LAYOUT_OWNERS:
            continue
        for line, part in found:
            owners = [(layout, owner) for layout, owner, names in LAYOUTS if part in names]
            if owners:
                where = "; ".join(f"a {layout} name (take it from {owner})" for layout, owner in owners)
                findings.append(Finding("layouts", f"{path}:{part}", f"{path}:{line}", f"'{part}' is {where}"))
    spelled = collections.defaultdict(set)
    for path, found in parts.items():
        if path not in LAYOUT_OWNERS and not excepted_file("layouts", path):
            for line, part in found:
                if DATA_FILE.fullmatch(part) and not re.search(r"[{}*]", part) and part not in PER_FOLDER_NAMES:
                    spelled[part].add(f"{path}:{line}")
    for name, where in sorted(spelled.items()):
        modules = sorted({w.rsplit(":", 1)[0] for w in where})
        if len(modules) > 1:
            findings.append(Finding("layouts", name, sorted(where)[0],
                                    f"file name '{name}' is spelled in {len(modules)} modules: {', '.join(modules)}"))
    for mod in mods:
        if mod.path in LAYOUT_OWNERS:
            continue
        for line, constants, folders in mixed_paths(mod):
            owners = sorted({LAYOUT_MODULES[c.split(".")[0]] for c in constants})
            findings.append(Finding("layouts", f"{mod.path}:{constants[0]} + {folders[0]}", f"{mod.path}:{line}",
                                    f"a path joins {', '.join(constants)} with the folder name(s) "
                                    f"{', '.join(repr(f) for f in folders)} written as text (take the folder from a "
                                    f"function of {', '.join(owners)})"))
    return findings


# ---------------------------------------------------------------------------------------------------------------
# 5 names
# ---------------------------------------------------------------------------------------------------------------
def identifiers(mod: Module) -> list[tuple[int, str]]:
    """(line, name) of every name the module defines: functions, classes, variables, arguments, attributes."""
    found = []
    for node in ast.walk(mod.tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.append((node.lineno, node.name))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            found.append((node.lineno, node.id))
        elif isinstance(node, ast.arg):
            found.append((node.lineno, node.arg))
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            found.append((node.lineno, node.attr))
        elif isinstance(node, ast.alias) and node.asname:
            found.append((node.lineno, node.asname))
    return found


NAME_LIKE = re.compile(r"^[\w./{}*-]{3,}$")
TEXT_NAME = re.compile(r"[A-Za-z0-9_][\w.{}*/-]*")


def text_names(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Names inside prose (comments, docstrings, shell scripts): tokens with an underscore, a slash or an extension."""
    return [(no, tok.strip(".-/")) for no, line in lines for tok in TEXT_NAME.findall(line)
            if re.search(r"_|/|\.[A-Za-z]{2,5}\b", tok)]


def name_problem(name: str) -> str | None:
    """Why a name breaks the naming rule, or None."""
    ws = name_words(name)
    old = [w for w in ws if OLD_NUMBER.match(w)]
    if old:
        return f"old numbering {', '.join(old)}"
    lower = [w.lower() for w in ws]
    retired = [w for w in lower if w in RETIRED_WORDS]
    if any(a == "new" and b == "data" for a, b in zip(lower, lower[1:])):
        retired.append("new_data")
    if ("/" in name or DATA_FILE.fullmatch(name)) and RETIRED_IN_FILE_NAMES & set(lower):
        retired += sorted(RETIRED_IN_FILE_NAMES & set(lower))
    return f"retired word {', '.join(retired)}" if retired else None


def prose_lines(mod: Module) -> list[tuple[int, str]]:
    """(line, text) of the comments and docstrings of a module."""
    lines = [(tok.start[0], tok.string) for tok in tokenize.generate_tokens(io.StringIO(mod.text).readline)
             if tok.type == tokenize.COMMENT]
    for node in docstrings(mod.tree):
        lines += [(node.lineno + i, text) for i, text in enumerate(node.value.splitlines())]
    return lines


def analysis_folders() -> list[Finding]:
    """Every analysis output folder named in src/common/run_layout.py is the name of the module that writes it."""
    layout = REPO / "src" / "common" / "run_layout.py"
    if not layout.is_file():
        return [Finding("names", "analysis folders", "src/common/run_layout.py:1",
                        "src/common/run_layout.py does not exist, so the analysis output folders cannot be compared "
                        "with the module names")]
    from common import run_layout  # noqa: E402
    found = []
    for group, steps in getattr(run_layout, "ANALYSIS_GROUPS", {}).items():
        for step in steps:
            if not (REPO / "src" / "analyses" / group / f"{step}.py").is_file():
                found.append(Finding("names", f"analysis folders:{group}/{step}", "src/common/run_layout.py:1",
                                     f"output folder {group}/{step}/ has no module src/analyses/{group}/{step}.py"))
    return found


def check_names(mods: list[Module], shells: dict[str, str], files: list[str]) -> list[Finding]:
    """Key: "<file>:<name>"; for the name of a file itself: "<file>:<file>"."""
    candidates = collections.defaultdict(set)
    for path in files:
        candidates[(path, path)].add(1)
    for mod in mods:
        for line, name in identifiers(mod):
            candidates[(mod.path, name)].add(line)
        for node in strings(mod):
            if NAME_LIKE.match(node.value):
                candidates[(mod.path, node.value)].add(node.lineno)
        for line, name in text_names(prose_lines(mod)):
            candidates[(mod.path, name)].add(line)
    for path, text in shells.items():
        for line, name in text_names(list(enumerate(text.splitlines(), 1))):
            candidates[(path, name)].add(line)
    findings = []
    for (path, name), lines in sorted(candidates.items()):
        problem = name_problem(name)
        if problem:
            findings.append(Finding("names", f"{path}:{name}", f"{path}:{min(lines)}", f"'{name}': {problem}"))
    return findings + analysis_folders()


# ---------------------------------------------------------------------------------------------------------------
# 6 options
# ---------------------------------------------------------------------------------------------------------------
def all_options(mods: list[Module], shells: dict[str, str]) -> list[tuple[str, int, str]]:
    """(file, line, option) of every command-line option of the Python modules and shell scripts."""
    found = []
    for mod in mods:
        for call in add_argument_calls(mod):
            found += [(mod.path, call.lineno, a.value) for a in call.args
                      if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("-")]
    for path, text in shells.items():
        found += [(path, no, option) for no, options, _ in shell_options(text) for option in options]
    return found


def check_options(mods: list[Module], shells: dict[str, str]) -> list[Finding]:
    """Key: "<file>:<option>"."""
    findings = []
    for path, line, option in all_options(mods, shells):
        if not OPTION_FORMAT.match(option):
            findings.append(Finding("options", f"{path}:{option}", f"{path}:{line}",
                                    f"{option}: not lowercase words joined by hyphens"))
        elif option in OPTION_NAMES:
            findings.append(Finding("options", f"{path}:{option}", f"{path}:{line}",
                                    f"{option}: the agreed name is {OPTION_NAMES[option]}"))
    return findings


# ---------------------------------------------------------------------------------------------------------------
# 7 size
# ---------------------------------------------------------------------------------------------------------------
def complexity(func: ast.AST) -> int:
    """Cyclomatic complexity as radon computes it: 1 plus the branches of the function's own body (nested
    functions and classes are counted on their own)."""
    total = 1
    for node in body_nodes(func, into_lambdas=True):
        if isinstance(node, (ast.If, ast.IfExp)):
            total += 1
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            total += 1 + bool(node.orelse)
        elif isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            total += len(node.handlers) + bool(node.orelse)
        elif isinstance(node, ast.BoolOp):
            total += len(node.values) - 1
        elif isinstance(node, ast.comprehension):
            total += 1 + len(node.ifs)
        elif isinstance(node, ast.Assert):
            total += 1
        elif isinstance(node, ast.Match):
            total += len([c for c in node.cases if not (isinstance(c.pattern, ast.MatchAs) and c.pattern.pattern
                                                        is None)])
    return total


def is_main_guard(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.If) and "__name__" in ast.unparse(stmt.test) and "__main__" in ast.unparse(stmt.test)


def is_definition(stmt: ast.stmt, index: int) -> bool:
    """A module-level statement that only defines: imports, functions, classes, assignments, the docstring, the
    sys.path bootstrap, optional imports and a main guard of at most three statements."""
    if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                         ast.Assign, ast.AnnAssign)):
        return True
    if isinstance(stmt, ast.Expr):
        return (index == 0 and isinstance(stmt.value, ast.Constant)) or ast.unparse(stmt).startswith("sys.path.")
    if isinstance(stmt, ast.Try):
        return all(isinstance(s, (ast.Import, ast.ImportFrom)) for s in stmt.body)
    if is_main_guard(stmt):
        return len(stmt.body) <= 3
    return isinstance(stmt, ast.If) and "TYPE_CHECKING" in ast.unparse(stmt.test)


def multiline_string_lines(mod: Module) -> set[int]:
    """The lines inside a multi-line string literal (every line after its first)."""
    inside, depth, start = set(), 0, 0
    for tok in tokenize.generate_tokens(io.StringIO(mod.text).readline):
        if FSTRING_START is not None and tok.type == FSTRING_START:
            start = tok.start[0] if depth == 0 else start
            depth += 1
        elif FSTRING_END is not None and tok.type == FSTRING_END:
            depth -= 1
            if depth == 0:
                inside.update(range(start + 1, tok.end[0] + 1))
        elif tok.type == tokenize.STRING and depth == 0:
            inside.update(range(tok.start[0] + 1, tok.end[0] + 1))
    return inside


def heredoc_lines(text: str) -> set[int]:
    """The lines of a shell script inside a here-document (its end marker included)."""
    inside, end = set(), None
    for no, line in enumerate(text.splitlines(), 1):
        if end is not None:
            inside.add(no)
            end = None if line.strip() == end else end
        elif not line.strip().startswith("#"):
            heredoc = re.search(r"<<-?\s*['\"]?(\w+)['\"]?", line)
            end = heredoc.group(1) if heredoc else None
    return inside


def long_lines(mods: list[Module], shells: dict[str, str]) -> list[Finding]:
    """Key: "<file>:<line number>"."""
    texts = [(mod.path, mod.text, multiline_string_lines(mod)) for mod in mods]
    texts += [(path, text, heredoc_lines(text)) for path, text in shells.items()]
    return [Finding("size", f"{path}:{no}", f"{path}:{no}", f"{len(line)} characters (at most {MAX_LINE_CHARS})")
            for path, text, skip in texts for no, line in enumerate(text.splitlines(), 1)
            if len(line) > MAX_LINE_CHARS and no not in skip]


def check_size(mods: list[Module]) -> list[Finding]:
    """Key: "<file>:<function>"; for script code: "<file>:<module>"."""
    findings = []
    for mod in mods:
        spans = {(s[0], s[1]): s[2] for s in function_spans(mod.tree)}
        for node in ast.walk(mod.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = spans[(node.lineno, node.end_lineno)]
                length, cc = node.end_lineno - node.lineno + 1, complexity(node)
                if length > MAX_LINES:
                    findings.append(Finding("size", f"{mod.path}:{name}", f"{mod.path}:{node.lineno}",
                                            f"{name}() has {length} lines (at most {MAX_LINES})"))
                if cc > MAX_COMPLEXITY:
                    findings.append(Finding("size", f"{mod.path}:{name}", f"{mod.path}:{node.lineno}",
                                            f"{name}() has complexity {cc} (at most {MAX_COMPLEXITY})"))
        script = [s for i, s in enumerate(mod.tree.body) if not is_definition(s, i)]
        if script:
            lines = sum(s.end_lineno - s.lineno + 1 for s in script)
            findings.append(Finding("size", f"{mod.path}:<module>", f"{mod.path}:{script[0].lineno}",
                                    f"{len(script)} statements ({lines} lines) of script code outside functions"))
    return findings


# ---------------------------------------------------------------------------------------------------------------
# 8 text
# ---------------------------------------------------------------------------------------------------------------
def word_hash(word: str) -> str:
    return hashlib.sha256(word.lower().encode("utf-8")).hexdigest()[:16]


def people_in(line: str) -> list[str]:
    """The names of people (and the words for them) in a line."""
    found = [w for w in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", line.lower()) if word_hash(w) in PEOPLE]
    for run in re.findall(r"[一-鿿]+", line):
        found += [run[i:j] for i in range(len(run)) for j in range(i + 2, min(i + 5, len(run) + 1))
                  if word_hash(run[i:j]) in PEOPLE]
    return found


def frozen_names() -> list[str]:
    """The file names of the frozen records, which code may name although they hold dates."""
    folder = REPO / "results" / "frozen"
    return sorted((p.name for p in folder.iterdir()), key=len, reverse=True) if folder.is_dir() else []


def check_text(texts: dict[str, str]) -> list[Finding]:
    """Key: "<file>:<category>:<text found>"."""
    frozen = frozen_names()
    findings = []
    for path, text in sorted(texts.items()):
        for no, line in enumerate(text.splitlines(), 1):
            for word in people_in(line):
                findings.append(Finding("text", f"{path}:person:{word}", f"{path}:{no}", f"name of a person: {word}"))
            clean = URL.sub(" ", RUN_ID.sub(" ", line))
            for name in frozen:
                clean = clean.replace(name, " ")
            for category, pattern in TEXT_PATTERNS:
                for m in pattern.finditer(clean):
                    findings.append(Finding("text", f"{path}:{category}:{m.group(0)}", f"{path}:{no}",
                                            f"{category}: {m.group(0)}"))
    return findings


CHINESE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


def shell_comments(text: str) -> list[tuple[int, str]]:
    """(line, comment) of a shell script: whole-line comments and comments after a command."""
    found = []
    for no, line in enumerate(text.splitlines(), 1):
        m = re.search(r"(?:^|\s)(#.*)$", line)
        if m and not line.startswith("#!"):
            found.append((no, m.group(1)))
    return found


def chinese_prose(mods: list[Module], shells: dict[str, str]) -> list[Finding]:
    """Comments and docstrings with Chinese characters (one finding per line). Key: "<file>:chinese:<first run of
    Chinese characters>"."""
    found = []
    lines = [(m.path, no, text) for m in mods for no, text in prose_lines(m)]
    lines += [(p, no, text) for p, t in shells.items() for no, text in shell_comments(t)]
    for path, no, text in sorted(set(lines)):
        m = CHINESE.search(text)
        if m:
            found.append(Finding("text", f"{path}:chinese:{m.group(0)}", f"{path}:{no}",
                                 f"Chinese in a comment or docstring: {text.strip()[:80]}"))
    return found


def parses_arguments(mod: Module) -> bool:
    """Whether the module reads a command line (calls parse_args())."""
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "parse_args"
               for n in ast.walk(mod.tree))


def entry_points(mods: list[Module], shells: dict[str, str]) -> list[tuple[str, str]]:
    """(file, kind) of the entry points: Python modules with a main guard or a command line (kind "python", or
    "model" for the model scripts, which run in a working copy) and shell scripts that are not sourced."""
    found = []
    for mod in mods:
        if not mod.path.startswith(("src/", "scripts/")):
            continue
        guard = any(is_main_guard(s) for s in mod.tree.body)
        if mod.path.startswith("src/training/model/") and parses_arguments(mod):
            found.append((mod.path, "model"))
        elif guard:
            found.append((mod.path, "python"))
    found += [(p, "shell") for p in shells if p.startswith(("src/", "scripts/")) and not is_shell_library(p, shells)]
    return sorted(found)


def header_comment(text: str) -> str:
    lines = text.splitlines()[1:]
    return "\n".join(itertools.takewhile(lambda line: line.startswith("#"), lines))


def run_help(path: str, kind: str, copy: Path | None) -> str | None:
    """Run the entry point with --help; None when it prints a usage text and exits 0, else why not."""
    env = {k: v for k, v in os.environ.items() if k not in ("TORS_DATA_DIR", "PYTHONPATH")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if kind == "shell":
        cmd, cwd = ["bash", str(REPO / path), "--help"], REPO
    elif kind == "model":
        cmd, cwd = [sys.executable, str(copy / Path(path).name), "--help"], copy
    else:
        cmd, cwd = [sys.executable, str(REPO / path), "--help"], tempfile.gettempdir()
    try:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return "--help did not finish within 300 s"
    if proc.returncode != 0:
        last = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
        return f"--help exits {proc.returncode}: {last[0][:150]}"
    if "usage" not in (proc.stdout + proc.stderr).lower():
        return "--help prints no usage text"
    return None


def entry_problems(path: str, kind: str, mods: dict[str, Module], shells: dict[str, str]) -> dict[str, str]:
    """The documentation problems of an entry point: {"docstring" | "usage" | "help": message}."""
    problems = {}
    if kind == "shell":
        doc, text = header_comment(shells[path]), shells[path]
        has_help = bool(re.search(r"(?:^|\|)\s*--help\)", text, re.MULTILINE) or "-h|--help)" in text)
    else:
        doc, text = ast.get_docstring(mods[path].tree) or "", mods[path].text
        # a model script may take its parser from shared.py; running it with --help (below) checks the usage text
        has_help = kind == "model" or "ArgumentParser" in text
    if not doc:
        problems["docstring"] = "no header comment" if kind == "shell" else "no docstring"
    elif "usage" not in doc.lower() and "usage:" not in text.lower():
        problems["usage"] = "no Usage section"
    if not has_help:
        problems["help"] = "no --help (no argparse command line / no -h|--help branch)"
    return problems


# ---------------------------------------------------------------------------------------------------------------
# 9 docs
# ---------------------------------------------------------------------------------------------------------------
DOC_FOLDERS_EVERY_FILE = ("data/", "results/frozen/", "environment/", "configs/")  # each file is named by a document
# outside git (data/references/: tables each user makes, docs/data.md) or examples
NOT_REPO_PATHS = ("runs/", ".local/", "_external/", ".work/", "data/references/", "http", "RUN/", "DATA/")
PLACEHOLDER = re.compile(r"[<>{}*]|\bRUN\b|\bDATA\b|\bDIR\b|\bASSET\b|\bNAME\b|\bUTC\b|\.\.\.")
TOP_FOLDERS = ("scripts/", "src/", "docs/", "configs/", "data/", "results/", "environment/", "tests/", "third_party/")
FILE_SUFFIX = re.compile(r"\.(?:py|sh|md|tsv|txt|json|csv|html)$")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
INLINE_CODE = re.compile(r"`([^`\n]+)`")
COMMAND = re.compile(r"(?:^|[\s(;&|])(?:bash|python3?)\s+((?:scripts|src|tests)/[\w./-]+\.(?:sh|py))"
                     r"((?:\s+[^\s;&|`#)]+)*)")
OPTION = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")


def document_files(files: list[str]) -> list[str]:
    """The documents: README.md, the folder READMEs and docs/*.md (data/README.md too, which NOT_SCANNED leaves
    out of the other checks)."""
    tracked = set(files) | set(git_files())
    return sorted(f for f in tracked if f.endswith(".md") and (REPO / f).is_file()
                  and (f.startswith("docs/") or Path(f).name == "README.md") and not f.startswith("third_party/"))


def git_files() -> list[str]:
    """Tracked and new, not ignored files of the repository."""
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=REPO,
                         capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if (REPO / f).is_file()]


def heading_anchors(text: str) -> set[str]:
    """The anchors GitHub gives the headings of a Markdown text."""
    return {re.sub(r"[^\w\- ]", "", m.group(1).strip().lower()).replace(" ", "-")
            for m in re.finditer(r"^#+\s+(.+)$", text, re.M)}


def prose_paragraphs(text: str) -> list[tuple[int, str]]:
    """(first line, text) of the paragraphs of prose, each list item one paragraph; tables, headings and code are
    left out."""
    found, block, start, in_code = [], [], 0, False
    for no, line in enumerate(text.splitlines() + [""], 1):
        if line.startswith("```"):
            in_code = not in_code
        skip = in_code or line.startswith(("```", "|", "#", "<!--")) or not line.strip()
        if block and (skip or line.startswith("- ")):
            found.append((start, " ".join(block)))
            block = []
        if skip:
            continue
        if not block:
            start = no
        block.append(line.removeprefix("- ").strip())
    return found


def doc_path_exists(doc: str, path: str, tracked: set[str]) -> bool:
    """Whether a path written in a document is a file or folder of the repository: relative to the document's
    folder or to the root; a bare file name may also be the name of a tracked file below the document's folder."""
    path = path.rstrip("/").split("#")[0]
    for base in (REPO / Path(doc).parent, REPO):
        if (base / path).exists():
            return True
    folder = Path(doc).parent.as_posix() + "/"
    return "/" not in path and any(Path(f).name == path and f.startswith(folder) for f in tracked)


def doc_commands(doc: str, text: str) -> list[Finding]:
    """The commands of a document whose program or option does not exist."""
    found = []
    for no, line in enumerate(text.splitlines(), 1):
        for m in COMMAND.finditer(line):
            program = REPO / m.group(1)
            if not program.is_file():
                found.append(Finding("docs", f"{doc}:command:{m.group(1)}", f"{doc}:{no}",
                                     f"the command names a program that does not exist: {m.group(1)}"))
                continue
            code = program.read_text(encoding="utf-8")
            for option in OPTION.findall(m.group(2)):
                if option not in code:
                    found.append(Finding("docs", f"{doc}:option:{m.group(1)} {option}", f"{doc}:{no}",
                                         f"{m.group(1)} has no option {option}"))
    return found


def doc_links_and_paths(doc: str, text: str, tracked: set[str]) -> list[Finding]:
    """The links and paths of a document that lead nowhere. A bare file name is checked in a folder README only (it
    names a file of the folder); elsewhere it names a file of a run or data folder."""
    folder_readme = Path(doc).name == "README.md" and "/" in doc
    found = []
    for no, line in enumerate(text.splitlines(), 1):
        for target in LINK.findall(line):
            if target.startswith(("http://", "https://")):
                continue
            file, _, anchor = target.partition("#")
            path = (REPO / Path(doc).parent / file) if file else REPO / doc
            if not path.exists():
                found.append(Finding("docs", f"{doc}:link:{target}", f"{doc}:{no}",
                                     f"link to a missing file: {target}"))
            elif anchor and path.suffix == ".md" and anchor not in heading_anchors(path.read_text(encoding="utf-8")):
                found.append(Finding("docs", f"{doc}:link:{target}", f"{doc}:{no}",
                                     f"link to a missing heading: {target}"))
        for code in INLINE_CODE.findall(line):
            for token in code.split():
                token = re.sub(r":\d+$", "", token.strip(",;:()"))  # path:line
                bare = folder_readme and "/" not in token and FILE_SUFFIX.search(token)
                if (token.startswith(NOT_REPO_PATHS) or PLACEHOLDER.search(token) or "=" in token
                        or not (token.startswith(TOP_FOLDERS) or bare)):
                    continue
                if not doc_path_exists(doc, token, tracked):
                    found.append(Finding("docs", f"{doc}:path:{token}", f"{doc}:{no}", f"missing path: {token}"))
    return found


def check_docs(files: list[str]) -> list[Finding]:
    """Key: "<document>:<kind>:<text>", or "<file>" for an entry point or a file no document names."""
    tracked = set(git_files())
    docs = document_files(files)
    texts = {d: (REPO / d).read_text(encoding="utf-8") for d in docs}
    found, seen = [], {}
    for doc, text in texts.items():
        found += doc_links_and_paths(doc, text, tracked) + doc_commands(doc, text)
        for no, paragraph in prose_paragraphs(text):
            if len(paragraph) < 120:
                continue
            if paragraph in seen:
                found.append(Finding("docs", f"{doc}:paragraph:{no}", f"{doc}:{no}",
                                     f"the paragraph appears again (first at {seen[paragraph]})"))
            else:
                seen[paragraph] = f"{doc}:{no}"
    everything = "\n".join(texts.values())
    named = [f for f in tracked if f.startswith(("scripts/",)) and f.endswith((".sh", ".py")) and f.count("/") <= 2]
    named += [f for f in tracked if f.startswith(DOC_FOLDERS_EVERY_FILE) and Path(f).name != "README.md"]
    for f in sorted(named):
        if f not in everything and not re.search(rf"(?<![\w.-]){re.escape(Path(f).name)}(?![\w-])", everything):
            found.append(Finding("docs", f, f"{f}:1", "no document names this file"))
    return found


def check_entries(mods: list[Module], shells: dict[str, str]) -> list[Finding]:
    """Key: "<file>:entry:<docstring|usage|help>"."""
    by_path = {m.path: m for m in mods}
    findings, to_run = [], []
    for path, kind in entry_points(mods, shells):
        problems = entry_problems(path, kind, by_path, shells)
        findings += [Finding("text", f"{path}:entry:{k}", f"{path}:1", f"entry point: {p}") for k,
                     p in problems.items()]
        if "help" not in problems:
            to_run.append((path, kind))
    with tempfile.TemporaryDirectory(prefix="quality_help_") as tmp:
        from common import model_copy  # noqa: E402
        copy = model_copy.copy_model_code(Path(tmp) / model_copy.CODE_FOLDER)
        workers = min(8, os.cpu_count() or 2)
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            results = pool.map(lambda e: (e[0], run_help(e[0], e[1], copy)), to_run)
            findings += [Finding("text", f"{path}:entry:help", f"{path}:1", f"entry point: {problem}")
                         for path, problem in results if problem]
    return findings


# ---------------------------------------------------------------------------------------------------------------
# Running the checks
# ---------------------------------------------------------------------------------------------------------------
def load_repository() -> tuple[list[Module], dict[str, str], dict[str, str]]:
    """The Python modules, the shell scripts and the text of every scanned file."""
    texts = {f: t for f in repo_files() if (t := file_text(f)) is not None}
    mods = [Module(f, t, ast.parse(t, filename=f)) for f, t in texts.items() if f.endswith(".py")]
    shells = {f: t for f, t in texts.items() if f.endswith(".sh")}
    return mods, shells, texts


def run_check(number: int, mods: list[Module], shells: dict[str, str], texts: dict[str, str]) -> list[Finding]:
    other = {p: t for p, t in texts.items() if p.endswith((".sh", ".yaml", ".yml"))}
    if number == 1:
        return check_functions(mods)
    if number == 2:
        return check_copies(mods, shells)
    if number == 3:
        refs = references(mods, other)
        found = unused_files(mods, shells, texts)
        for mod in mods:
            found += unused_definitions(mod, refs) + unused_imports(mod) + unused_locals(mod)
            found += unused_python_options(mod)
        found += unread_configs(sorted(texts), mods, shells)
        return found + [f for p, t in shells.items() for f in unused_shell_options(p, t)]
    if number == 4:
        return check_layouts(mods, shells)
    if number == 5:
        return check_names(mods, shells, sorted(texts))
    if number == 6:
        return check_options(mods, shells)
    if number == 7:
        return check_size(mods) + long_lines(mods, shells)
    if number == 8:
        return check_text(texts) + chinese_prose(mods, shells) + check_entries(mods, shells)
    return check_docs(sorted(texts))


def apply_exceptions(name: str, findings: list[Finding]):
    """(open findings, excepted findings, findings waiting for the documentation, patterns of EXCEPTIONS and
    UNTIL_DOCS that matched nothing)."""
    patterns, waiting = EXCEPTIONS[name], UNTIL_DOCS.get(name, {})
    used, open_, excepted, until = set(), [], [], []
    for f in findings:
        hits = [p for p in patterns if fnmatch.fnmatchcase(f.key, p)]
        later = [p for p in waiting if fnmatch.fnmatchcase(f.key, p)]
        used.update(hits + later)
        (excepted if hits else until if later else open_).append(f)
    return open_, excepted, until, sorted((set(patterns) | set(waiting)) - used)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated check numbers (default: all)")
    ap.add_argument("--tsv", type=Path, help="write every finding to this file")
    args = ap.parse_args()
    numbers = [int(n) for n in args.only.split(",")] if args.only else list(CHECKS)
    mods, shells, texts = load_repository()
    rows = []
    for number in numbers:
        name = CHECKS[number]
        open_, excepted, until, stale = apply_exceptions(name, run_check(number, mods, shells, texts))
        check(f"{number} {name}: {len(open_)} finding(s), {len(excepted)} excepted, {len(until)} until the "
              f"documentation, {len(stale)} stale exception(s)", not open_ and not stale)
        for f in sorted(open_, key=lambda f: (f.where.rsplit(":", 1)[0], int(f.where.rsplit(":", 1)[1]))):
            print(f"    {f.where}: {f.message}")
        for pattern in stale:
            print(f"    exception matches nothing: {pattern!r}")
        for f in until:
            print(f"    {f.where}: {f.message} (until the documentation names it)")
        rows += [(number, name, "open", f) for f in open_] + [(number, name, "excepted", f) for f in excepted]
        rows += [(number, name, "until_docs", f) for f in until]
    if args.tsv:
        with args.tsv.open("w", encoding="utf-8") as out:
            out.write("check\tname\tstatus\tkey\twhere\tmessage\n")
            for number, name, status, f in rows:
                out.write(f"{number}\t{name}\t{status}\t{f.key}\t{f.where}\t{f.message}\n")
    return finish()


if __name__ == "__main__":
    sys.exit(main())
