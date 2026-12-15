"""The layout of a run folder: the names of its parts and records, the checks that several steps share, and where
the outputs of a completed run are (Layout).

A run folder (--run-root) holds one complete reproduction: the environment check, the main experiment, the
ablation with its fair subset, the statistics, the results report, the supplementary, secondary and extension
analyses, and the records of the run itself. Every other module takes these names from here. Some constants are
named after what the file holds rather than after its current file name.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common.cli import stop
from common.io import read_json, read_text


# Folders of a run: the stages, and the folders inside them
MAIN = "main"
ABLATION = "ablation"
STATISTICS = "statistics"
SECONDARY = "secondary"
SUPPLEMENTARY = "supplementary"
EXTENSIONS = "extensions"
RESULTS_REPORT = "results_report"  # the results report
ENVIRONMENT = "environment"
LOGS = "logs"
EVALUATION = "evaluation"
COLLECTED = "collected"
FROZEN_SPLITS = "frozen_splits"
FAIR_SUBSET_RECONSTRUCTION = "fair_subset_reconstruction"
SECONDARY_JUDGE = "judge_agreement"  # secondary/judge_agreement/: the judge analyses
SECONDARY_HUMAN_AUDIT_RECOMPUTE = "human_audit_recompute"  # secondary/human_audit_recompute/: the human audit
SECONDARY_HUMAN_AUDIT = "human_audit"  # the module of the human audit in the secondary matrix
SUMMARY = "summary"  # main/summary/ and ablation/summary/: the tables of the stage
UNIT_RUNS = "runs"  # ablation/runs/: the units of the fair-subset ablation

# Records of the run itself
RUN_STATUS = "RUN_STATUS.txt"  # PASSED once every stage has finished
FINAL_SUMMARY = "FINAL_SUMMARY.txt"
INDEX = "INDEX.md"
README = "README.txt"
ITEMS_STATUS_JSON = "ITEMS_STATUS.json"
ITEMS_STATUS_MD = "ITEMS_STATUS.md"
EXTENSIONS_STATUS = "EXTENSIONS_STATUS.txt"
DATA_SOURCE = "data_source.txt"
STARTED_UTC = "started_utc.txt"
FINISHED_UTC = "finished_utc.txt"
ANALYSES_STARTED_UTC = "analyses_started_utc.txt"  # logs/: start and end of the analyses after the training
ANALYSES_FINISHED_UTC = "analyses_finished_utc.txt"
SUPERSEDED = "_superseded"  # earlier outputs that a refresh replaced, <name>_<UTC>
GIT_COMMIT = "git_commit.txt"
GIT_REMOTE = "git_remote.txt"
GIT_STATUS_START = "git_status_start.txt"
TRAINING_BEHAVIOR = "training_behavior.txt"
ENVIRONMENT_VALIDATION = "environment_validation.json"
FEATURE_VERIFICATION = "feature_verification.json"
FEATURE_VERIFICATION_STDOUT = "feature_verification_stdout.txt"  # what the feature check printed
EXCLUSIVE_RUN_LOCK = "exclusive_run.lock"
PUBLISHED_RUN_COMPARISON_JSON = "published_run_comparison.json"
PUBLISHED_RUN_COMPARISON_TXT = "published_run_comparison.txt"
REPRODUCTION_SUMMARY_JSON = "reproduction_summary.json"
REPRODUCTION_SUMMARY_MD = "reproduction_summary.md"
SHA256SUMS = "SHA256SUMS.txt"

# Inside each trained unit (main/<unit>/, ablation/runs/<unit>/)
FULL_TRAIN_MANIFEST = "full_train_manifest.json"
FAIR_SUBSET_RUN_MANIFEST = "fair_subset_run_manifest.json"
CP_BEST_CKPT = "cp_best_ckpt.pt"
CIR_BEST_CKPT = "cir_best_ckpt.pt"
CP_FULL_TRAIN_LOG = "cp_full_train.log"
CIR_FULL_TRAIN_LOG = "cir_full_train.log"
CP_TRAIN_LOG = "cp_train.log"
CIR_TRAIN_LOG = "cir_train.log"
CP_EVALUATE_LOG = "cp_evaluate.log"
CIR_EVALUATE_LOG = "cir_evaluate.log"
EVALUATION_MANIFEST = "evaluation_manifest.json"
RESULTS_CP = "results_cp.csv"
RESULTS_CIR = "results_cir.csv"
DETAIL_CIR_MAIN = "detail_cir_main.csv"
RESULTS_CP_SUBSET = "results_cp_subset.csv"
RESULTS_CIR_SUBSET = "results_cir_subset.csv"
DETAIL_CIR_SUBSET = "detail_cir_subset.csv"

# The fair subset of the ablation
FAIR_SUBSET_IDS = "fair_subset_ids.txt"
FAIR_SUBSET_CIR_SCOPE_AUDIT = "fair_subset_cir_scope_audit.json"
FAIR_SUBSET_RECONSTRUCTION_MANIFEST = "fair_subset_reconstruction_manifest.json"
FAIR_SUBSET_OR_QUERY_IDS = "fair_subset_or_query_ids.csv"
OR_QUERY_IDS = "or_query_ids.csv"
FAIR_SUBSET_BATCH_STATUS = "fair_subset_batch_status.json"
OR_IDS = "or_ids.csv"

# Statistics and reports
MAIN_PAIRED_BH_8METRICS = "main_paired_bh_8metrics.csv"
STATISTICAL_EVIDENCE = "statistical_evidence.json"
UNIT_METRICS = "unit_metrics.csv"
CONDITION_MEANS = "condition_means.csv"
CONDITION_COMPARISON = "condition_comparison.csv"
FAIR_SUBSET_SUMMARY = "fair_subset_summary.json"
CONTEXT_SIGNIFICANCE_TESTS = "context_significance_tests.csv"
CP_ORIGINAL_VS_CONTEXT = "cp_original_vs_context.csv"
CIR_ORIGINAL_VS_CONTEXT = "cir_original_vs_context.csv"
CP_FACTOR_REMOVAL = "cp_factor_removal.csv"
CIR_FACTOR_REMOVAL = "cir_factor_removal.csv"
FACTOR_LOSS_SHARES = "factor_loss_shares.csv"
CP_FACTOR_REMOVAL_TESTS = "cp_factor_removal_tests.csv"
CIR_FACTOR_REMOVAL_TESTS = "cir_factor_removal_tests.csv"
TABLE_4_11_CP_MAIN = "table_4_11_cp_main.csv"
TABLE_4_12_OR_MAIN = "table_4_12_or_main.csv"
MAIN_REPRODUCTION_SUMMARY = "main_reproduction_summary.csv"
MAIN_REPRODUCTION_ACCEPTANCE = "main_reproduction_acceptance.json"
RESULTS_REPORT_JSON = "results_report.json"
RESULTS_REPORT_MD = "results_report.md"
NUMERIC_COMPARISON = "numeric_comparison.csv"
TABLE_OVERVIEW = "table_overview.csv"

# Outputs of the analyses that other steps read
SECONDARY_MATRIX_JSON = "secondary_matrix.json"
SECONDARY_MATRIX_MD = "secondary_matrix.md"
TABLE_4_8_PAPER_FIELD_COMPARISON = "table_4_8_paper_field_comparison.csv"
JUDGE_AGREEMENT = "judge_agreement.csv"
THRESHOLD_AGREEMENT = "threshold_agreement.csv"
BOTTOM_P_OVERLAP = "bottom_p_overlap.csv"
MODEL_HUMAN_SCORE_METRICS = "model_human_score_metrics.csv"
AUDIT_COVERAGE = "audit_coverage.csv"
PROMPT_ROBUSTNESS_SUMMARY = "prompt_robustness_summary.csv"
PROMPT_ROBUSTNESS_SAMPLE_REGENERATED = "prompt_robustness_sample_regenerated.csv"
TARGET_CLUE_COUNTS = "target_clue_counts.csv"
TARGET_CLUE_EXAMPLES = "target_clue_examples.csv"
TARGET_CLUE_ROWS = "target_clue_rows.csv"
FAIR_SUBSET_RANK_SUMMARY = "fair_subset_rank_summary.csv"
PREFLIGHT_INVENTORY = "preflight_inventory.json"
TABLE_4_3_MANIFEST = "table_4_3_manifest.json"
TABLE5_TARGET_CLUES = "table5_target_clues.csv"
TABLE5_PROXY_VALUES = "table5_proxy_values.csv"
JUDGE_REFERENCE_SCAN = "judge_reference_scan.csv"
BOTTOM_P_TIE_ORDERS = "bottom_p_tie_orders.csv"
BOTTOM_P_CURVE_TIE_RANGE = "bottom_p_curve_tie_range.csv"
AUDIT_SCORE_METRICS = "audit_score_metrics.csv"
PAIRS = "pairs.csv"
TABLE8_TWO_TOWER = "table8_two_tower.csv"
TWO_TOWER_MODELS = "models"  # the trained Two-Tower models in its output folder
TABLE9_SEEDS_MEAN_SD = "table9_seeds_mean_sd.csv"
GENERATION = "generation.csv"
COLOR_SHIFT_SUMMARY = "color_shift_summary.csv"
COLOR_CASE_FIGURE_MANIFEST = "color_case_figure_manifest.csv"
CASE_FIGURES_MANIFEST = "case_figures_manifest.csv"
COMPARISONS = "comparisons.csv"
PER_UNIT_RECALLS = "per_unit_recalls.csv"
PASSED = "PASSED"  # the text of RUN_STATUS.txt for a finished run

# The output folders of the analyses in each group folder of a run: <run>/<group>/<name>/, named after the program
ANALYSIS_GROUPS = {
    SUPPLEMENTARY: ("checklist_coverage", "input_data_audit", "judge_audit_analyses", "met_reference_check",
                    "paper_value_checks", "run_level_analyses"),
    SECONDARY: ("preflight", "target_clue", "environment_proxy", SECONDARY_JUDGE, SECONDARY_HUMAN_AUDIT_RECOMPUTE,
                "case_analysis"),
    EXTENSIONS: ("case_figures", "color_analysis", "counterfactual", "main_cir_per_query", "outfit_generation",
                 "reliability", "temperature_sensitivity", "text_length", "text_swap", "two_tower"),
}


def run_status(run: Path) -> str:
    """The text of the run's RUN_STATUS.txt, or "" when it has none."""
    path = Path(run) / RUN_STATUS
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def passed(run: Path) -> bool:
    """Whether every stage of the run has finished (RUN_STATUS.txt says PASSED)."""
    return run_status(run) == PASSED


# Folders inside a run. Each function takes the run folder; given Path(), it returns the path relative to the run, as
# the records write it.
def unit_name(variant: str, seed: int | str) -> str:
    """The folder name of a unit (one variant trained with one seed): <variant>_seed<seed>."""
    return f"{variant}_seed{seed}"


UNIT_PATTERN = unit_name("*", "*")  # every unit folder, as a glob pattern


def main_dir(run: Path) -> Path:
    """The main experiment: <run>/main (its units, collected/ and summary/)."""
    return Path(run) / MAIN


def unit_dir(run: Path, variant: str, seed: int | str) -> Path:
    """A unit of the main experiment: <run>/main/<variant>_seed<seed>."""
    return main_dir(run) / unit_name(variant, seed)


def evaluation_dir(unit: Path) -> Path:
    """The evaluation outputs of a main unit: <unit>/evaluation."""
    return Path(unit) / EVALUATION


def smoke_unit_dir(run: Path, variant: str, seed: int | str) -> Path:
    """The smoke unit of a run: <run>/smoke_<variant>_seed<seed>."""
    return Path(run) / f"smoke_{unit_name(variant, seed)}"


def main_collected(run: Path) -> Path:
    """The collected results of the ten main units: <run>/main/collected."""
    return main_dir(run) / COLLECTED


def main_summary(run: Path) -> Path:
    """The tables of the main experiment: <run>/main/summary."""
    return main_dir(run) / SUMMARY


def statistics_dir(run: Path) -> Path:
    """The statistics of the main experiment: <run>/statistics."""
    return Path(run) / STATISTICS


def ablation_dir(run: Path) -> Path:
    """The fair-subset ablation: <run>/ablation."""
    return Path(run) / ABLATION


def fair_subset_dir(run: Path) -> Path:
    """The rebuilt fair subset of the ablation: <run>/ablation/fair_subset_reconstruction."""
    return ablation_dir(run) / FAIR_SUBSET_RECONSTRUCTION


def ablation_units_dir(run: Path) -> Path:
    """The folder of the fair-subset units: <run>/ablation/runs."""
    return ablation_dir(run) / UNIT_RUNS


def ablation_unit_dir(run: Path, variant: str, seed: int | str) -> Path:
    """A unit of the fair-subset ablation: <run>/ablation/runs/<variant>_seed<seed>."""
    return ablation_units_dir(run) / unit_name(variant, seed)


def ablation_summary(run: Path) -> Path:
    """The tables of the fair-subset ablation: <run>/ablation/summary."""
    return ablation_dir(run) / SUMMARY


def secondary_dir(run: Path | None, secondary: Path | str | None = None, name: str | None = None) -> Path:
    """The folder of the secondary analyses: `secondary` when it is given (src/analyses/secondary.sh --out-dir, which
    passes it on as --secondary-dir), else <run>/secondary; with `name`, the output folder of that analysis of
    ANALYSIS_GROUPS in it."""
    folder = Path(secondary) if secondary else Path(run) / SECONDARY
    if name is None:
        return folder
    if name not in ANALYSIS_GROUPS[SECONDARY]:
        raise ValueError(f"the {SECONDARY} folder has no analysis {name!r}")
    return folder / name


def analysis_dir(run: Path, group: str, name: str) -> Path:
    """The output folder of an analysis of ANALYSIS_GROUPS: <run>/<group>/<name>."""
    if name not in ANALYSIS_GROUPS[group]:
        raise ValueError(f"the {group} folder has no analysis {name!r}")
    return Path(run) / group / name


def environment_dir(run: Path) -> Path:
    """The environment records of the run's checks: <run>/environment."""
    return Path(run) / ENVIRONMENT


def results_report_dir(run: Path) -> Path:
    """The results report (the Chapter 4 evidence tables): <run>/results_report."""
    return Path(run) / RESULTS_REPORT


def logs_dir(run: Path) -> Path:
    """The logs of every stage: <run>/logs (or the logs/ of a separate analyses folder)."""
    return Path(run) / LOGS


def add_analysis_options(parser: argparse.ArgumentParser, run_required: bool = False) -> None:
    """--run-root, --analyses-dir and --out-dir of an analysis after the training (see analysis_out_dir)."""
    parser.add_argument("--run-root", type=Path, required=run_required, default=None,
                        help="completed full run folder, e.g. runs/full_<UTC timestamp>")
    parser.add_argument("--analyses-dir", type=Path, default=None,
                        help="the folder of the analyses of the run (default: the run folder)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="this analysis's output folder (default: <analyses dir>/<group>/<program name>)")


def analysis_out_dir(args: argparse.Namespace, group: str, name: str) -> Path:
    """The output folder of the analysis `name` of `group` from the options of add_analysis_options: --out-dir when it
    is given, else <analyses dir or run>/<group>/<name>; stops when none of them is given."""
    if args.out_dir:
        return args.out_dir
    base = args.analyses_dir or args.run_root
    if base is None:
        stop(None, "give --run-root or --analyses-dir (or --out-dir)")
    return analysis_dir(base, group, name)


def sibling_analysis_dir(out: Path, group: str, name: str) -> Path:
    """The output folder of the analysis `name` of `group` next to `out`, the output folder of another analysis of
    that group: an analysis that reads another one's outputs finds them in its own group folder (<run>/<group>/, or
    the folder given to the script that runs the group, src/analyses/extensions.sh --out-dir)."""
    if name not in ANALYSIS_GROUPS[group]:
        raise ValueError(f"the {group} folder has no analysis {name!r}")
    return Path(out).parent / name


# The outputs of a completed run, as the item report and the final summary read them
STATES = ("PASS", "SKIPPED", "MISSING", "FAIL")  # the states of an item of the item report


class Layout:
    """Where the outputs of a completed run are (the item report and the final summary read them); stops when the
    run has not passed. The analyses after the training (SUPPLEMENTARY, EXTENSIONS) are read from analyses_dir, a
    folder of the same layout (scripts/level3_full_rebuild.sh --analyses-only RUN --out-dir), by default the run
    folder."""

    def __init__(self, run_root: Path, analyses_dir: Path | None = None):
        run = run_root.expanduser().resolve()
        if not passed(run):
            stop(None, f"{run}: RUN_STATUS is not PASSED")
        self.root, self.run_id = run, run.name
        self.paths = {"main": main_summary(run), "stats": statistics_dir(run), "ablation": ablation_summary(run),
                      "secondary": secondary_dir(run),
                      "environment": environment_dir(run) / ENVIRONMENT_VALIDATION}
        self.results_report = results_report_dir(run)
        analyses = analyses_dir.expanduser() if analyses_dir else run
        self.supp = (analyses / SUPPLEMENTARY).resolve()
        self.ext = (analyses / EXTENSIONS).resolve()
        self.fair_audit = ablation_dir(run) / FAIR_SUBSET_CIR_SCOPE_AUDIT
        self.fair_manifest = fair_subset_dir(run) / FAIR_SUBSET_RECONSTRUCTION_MANIFEST
        self.features = environment_dir(run) / FEATURE_VERIFICATION
        self.units = []
        for manifest in sorted(main_dir(run).glob(f"*/{FULL_TRAIN_MANIFEST}")):
            self.units.append(("main", read_json(manifest, missing={}).get("status", "")))
        for manifest in sorted(ablation_units_dir(run).glob(f"*/{FAIR_SUBSET_RUN_MANIFEST}")):
            self.units.append(("ablation", read_json(manifest, missing={}).get("status", "")))

    def supplementary(self, name: str) -> Path:
        """The output folder of a supplementary analysis."""
        return self.supp / name

    def extension(self, name: str) -> Path:
        """The output folder of an extension analysis."""
        return self.ext / name


def extension_status(lay: Layout) -> dict[str, str]:
    """The state of each extension step, from the status file of the extensions (one "step: state" per line)."""
    out = {}
    for line in read_text(lay.ext / EXTENSIONS_STATUS, missing="").splitlines():
        if ":" in line:
            step, state = line.split(":", 1)
            out[step.strip()] = state.strip()
    return out
