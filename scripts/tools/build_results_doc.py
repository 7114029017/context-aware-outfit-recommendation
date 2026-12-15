#!/usr/bin/env python3
"""Writes docs/results.md from the result tables of the published run, so that every number in it is the run's.

The tables are read from RUN (default the published run runs/full_20261025T021859Z, the Release asset
tors_main_outputs):
  statistics/table_4_11_cp_main.csv, table_4_12_or_main.csv     the main experiment (original vs context-aware)
  ablation/summary/condition_means.csv                          the five conditions of the fair-subset ablation
  ablation/summary/cp_factor_removal_tests.csv, cir_...          removing one factor from the description
tests/repo/test_docs.py runs --check when the run is there.

Usage:
    python scripts/tools/build_results_doc.py [--run-root RUN]           write docs/results.md
    python scripts/tools/build_results_doc.py [--run-root RUN] --check   exit 1 when the file differs
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import markdown, paths, run_layout, units  # noqa: E402
from common.cli import stop  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages
DOC = paths.REPO_ROOT / "docs" / "results.md"
# PUBLISHED_RUN of src/common/common.sh, as the document names it
PUBLISHED_RUN = (paths.RUNS / "full_20261025T021859Z").relative_to(paths.REPO_ROOT).as_posix()
MAIN_COLUMNS = ("Metric", "Original (mean±std)", "Context-aware (mean±std)", "Δ", "95% CI of Δ", "BH-adjusted p",
                "Sig. (BH)", "Cohen’s dz")
CONDITION_TITLES = {"original": "Original titles", "context": "Context-aware description",
                    "no_weather": "without weather", "no_occasion": "without occasion", "no_style": "without style"}
def analysis(group: str, name: str) -> str:
    """The folder of an analysis, relative to the run."""
    return run_layout.analysis_dir(Path(), group, name).as_posix() + "/"


SUP, EXT = run_layout.SUPPLEMENTARY, run_layout.EXTENSIONS
# the manuscript's tables: (table, folder of the run, program that writes it)
SOURCES = (
    ("Tables 1 and 2 (dataset scope, text fields)", analysis(SUP, "paper_value_checks"),
     "src/analyses/supplementary/paper_value_checks.py"),
    ("Table 4 (counterfactual pairs)", analysis(EXT, "counterfactual"),
     "src/analyses/extensions/counterfactual_pairs.py"),
    ("Table 5 (data quality checks)", analysis(SUP, "paper_value_checks"),
     "src/analyses/supplementary/paper_value_checks.py"),
    ("Table 5 (text length)", analysis(EXT, "text_length"), "src/analyses/extensions/text_length.py"),
    ("Table 6 (main experiment)", run_layout.STATISTICS + "/", "src/reporting/compute_statistics.py"),
    ("Table 7 (fair-subset ablation)", f"{run_layout.ABLATION}/{run_layout.SUMMARY}/",
     "src/reporting/summarize_fair_subset.py"),
    ("Table 8 (Two-Tower check)", analysis(EXT, "two_tower"), "src/analyses/extensions/two_tower.py"),
    ("Table 9 (counterfactual context sensitivity)", analysis(EXT, "counterfactual"),
     "src/analyses/extensions/counterfactual.py"),
)
ABLATION_METRICS = (("CP", "AUC"), ("CP", "FITB Acc"), ("CIR", "Recall@10"), ("CIR", "Recall@30"),
                    ("CIR", "Recall@50"))


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        stop(STEP, f"missing result table: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(r) + " |" for r in rows])


def main_table(run: Path) -> list[str]:
    stats = run_layout.statistics_dir(run)
    rows = [[r["Task"]] + [r[c] for c in MAIN_COLUMNS] for name in (run_layout.TABLE_4_11_CP_MAIN,
                                                                     run_layout.TABLE_4_12_OR_MAIN)
            for r in read_rows(stats / name)]
    return md_table(["Task", *MAIN_COLUMNS], rows)


def ablation_table(run: Path) -> list[str]:
    means = {(r["variant"], r["task"], r["metric"]): r
             for r in read_rows(run_layout.ablation_summary(run) / run_layout.CONDITION_MEANS)}
    rows = []
    for variant in units.ABLATION_VARIANTS:
        cells = []
        for task, metric in ABLATION_METRICS:
            r = means[(variant, task, metric)]
            cells.append(f"{float(r['mean']):.4f} ± {float(r['std']):.4f}")
        rows.append([CONDITION_TITLES[variant]] + cells)
    return md_table(["Condition"] + [f"{task} {metric}" for task, metric in ABLATION_METRICS], rows)


def removal_table(run: Path) -> list[str]:
    summary = run_layout.ablation_summary(run)
    tests = read_rows(summary / run_layout.CP_FACTOR_REMOVAL_TESTS) + read_rows(
        summary / run_layout.CIR_FACTOR_REMOVAL_TESTS)
    factors = ("weather", "occasion", "style")
    cell = {(r["Task"], r["Metric"], r["Factor"]): f"{float(r['Delta_mean_NoFactor_minus_Proposed']):+.4f} "
            f"({r['signif']})" for r in tests}
    rows = [[f"{task} {metric}"] + [cell[(task, metric, f)] for f in factors] for task, metric in ABLATION_METRICS]
    return md_table(["Metric"] + [f"without {f}" for f in factors], rows)


def results_document(run: Path) -> str:
    n_main = len(units.MAIN_VARIANTS) * len(units.SEEDS)
    n_ablation = len(units.ABLATION_VARIANTS) * len(units.SEEDS)
    out = ["# Results", "",
           f"The results of the published run `{PUBLISHED_RUN}` (the corrected training behaviour; Release "
           f"asset `tors_main_outputs.tar`). Every number below is read from the run's own tables by "
           f"`python scripts/tools/build_results_doc.py`; do not edit this file by hand. Each value is the mean "
           f"over the seeds {units.SEEDS_TEXT} with its standard deviation.", "",
           "CP is compatibility prediction (whether a set of items goes together; AUC, and FITB accuracy: choosing "
           "the missing item of an outfit among four). CIR is conditional item retrieval (ranking the missing item "
           "among a pool of 3,000 candidates of its fine-grained category; Recall@k). The run's tables call CIR "
           "\"OR\" and name their files after the thesis's tables (`table_4_11_cp_main.csv`, "
           "`table_4_12_or_main.csv`: manuscript Table 6).", "",
           "## Main experiment", "",
           f"The original outfit titles against the context-aware descriptions, {n_main} training units. Δ is "
           "context-aware minus original; the 95% confidence interval, the p value (paired t test over the seeds, "
           "Benjamini-Hochberg adjusted over the eight metrics) and Cohen's dz are over the paired seeds.", ""]
    out += main_table(run)
    out += ["", "Sig.: *** p < .001, ** p < .01, * p < .05, n.s. not significant. Recall@1 is not significant: "
            "with about 1.5% of the queries answered at rank 1, five seeds leave its confidence interval across "
            "zero.", "",
            "## Fair-subset ablation", "",
            f"The outfits whose description has a weather, an occasion and a style part, {n_ablation} training "
            "units: the original titles, the full context-aware description, and the description without one of "
            "its three parts.", ""]
    out += ablation_table(run)
    out += ["", "Removing one part from the context-aware description (without minus full, with the significance of "
            "the paired t test over the seeds):", ""]
    out += removal_table(run)
    out += ["", "## Where the manuscript's tables come from", "",
            "Folders of the run; `RUN/FINAL_SUMMARY.txt` shows Tables 6 to 9 and the checks of Table 5 on one "
            "screen.", ""]
    out += md_table(["Manuscript", "Folder of the run", "Program"], [[t, f"`{f}`", f"`{s}`"] for t, f, s in SOURCES])
    out += ["", "## Paths and names in the published files", "",
            "The data folder and the training units of both runs were made by the programs as they were then, in the "
            "repository's former layout under `reproduction/`. Their records keep it: the commands and the git status "
            "in the manifests, the documentation a unit names and the training logs name programs and documents by "
            "their former paths, and [data/former_paths.tsv](../data/former_paths.tsv) gives today's file for each. "
            "What follows the training (the evaluation of the main units, the summaries, statistics, analyses and "
            "reports) was written again by the programs of this repository, under today's names.", "",
            "The release changes these files only as far as publishing needs. In every state the local paths are made "
            "relative, the runs' former folder is written `runs/`, the outputs a record names have today's names, and "
            "the names and accounts of people and the words that refer to them are replaced; published, the "
            "third-party text is left out as well ([reproduce.md](reproduce.md#third-party-text-and-images)). "
            "[data/release_fingerprints.tsv](../data/release_fingerprints.tsv) lists every file of the data folder, "
            "the runs and the repository that differs from the file it was made from, with the reasons and its SHA-256 "
            "before the release, restored and published."]
    out += ["", "## More", "",
            f"- `{PUBLISHED_RUN}/statistics/statistical_evidence.md`: the statistics of the main experiment;",
            f"- `{PUBLISHED_RUN}/ablation/summary/`: every table of the ablation;",
            "- `results/frozen/acceptance_report_20261123.md`: the acceptance of the run against criteria frozen "
            "before the results were seen;",
            "- [limitations.md](limitations.md): what the results do and do not show."]
    return markdown.wrap_paragraphs("\n".join(out)) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, default=Path(PUBLISHED_RUN),
                        help="where the published run is (default: %(default)s)")
    parser.add_argument("--check", action="store_true", help="compare with docs/results.md, write nothing")
    args = parser.parse_args()
    run = args.run_root if args.run_root.is_absolute() else paths.REPO_ROOT / args.run_root
    text = results_document(run)
    rel = DOC.relative_to(paths.REPO_ROOT).as_posix()
    if args.check:
        same = DOC.is_file() and DOC.read_text(encoding="utf-8") == text
        state = "matches the run" if same else "differs from the run: run scripts/tools/build_results_doc.py"
        print(f"[{'CHECK' if same else 'ERROR'}] {rel} {state}")
        return 0 if same else 1
    DOC.write_text(text, encoding="utf-8")
    print(f"[DOC] {rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
