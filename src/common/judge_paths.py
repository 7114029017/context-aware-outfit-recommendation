"""Where the LLM-judge outputs and the human audit of a data folder are read from, for the analyses of them.

The data folder is TORS_DATA_DIR: <data-dir>/judge/<Gemma3|Qwen3_Instruct>/ (written by src/judge/) and
<data-dir>/human_audit/ (src/human_audit/). Analyses that need them report SKIPPED when they are missing.

Kept apart from common/paths.py on purpose: paths.py is imported by the training and evaluation code, and the check
that no judge output reaches the 35 training units (src/analyses/supplementary/judge_audit_analyses.py) searches every
file they execute for the judge file names.
"""
from __future__ import annotations

from pathlib import Path

from common import paths

# The judge prompts (phases 1-3 and the scoring prompts P0, P1, P2), read by src/judge/.
PROMPT_FILES = [paths.JUDGE_PROMPTS / f"{name}.txt" for name in (
    "phase1_system", "phase1_task_brief", "phase2_intro", "phase2_system", "phase3_system_P0", "phase3_system_P1",
    "phase3_system_P2", "phase3_user")]
JUDGE_LABELS = {"qwen": "Qwen3-VL", "gemma": "Gemma-3"}
# The names of each judge's outputs, here only: its folder in <data-dir>/judge/ and the tag in its file names.
FOLDERS = {"qwen": "Qwen3_Instruct", "gemma": "Gemma3"}
TAGS = {"qwen": "Qwen3VL32B", "gemma": "Gemma3"}
ROBUSTNESS_SUFFIX = {"P0": "", "P1": "_change", "P2": "_conservative"}  # by prompt (judge_robustness --prompt)
# by variant: P0 is the original prompt, whose run R2 the robustness check repeats
ROBUSTNESS_VARIANTS = {("P0-R2" if prompt == "P0" else prompt): s for prompt, s in ROBUSTNESS_SUFFIX.items()}
ROBUSTNESS_RUN = "run1"  # the run tag of the prompt-robustness outputs
ROBUSTNESS_SAMPLE = "prompt_robustness_sample_ids.csv"  # in <data-dir>/judge/: the 150 outfits of those runs


def checklist_name(judge: str, phase: int = 2) -> str:
    """The checklist file of a judge: C from phase 1, C* from phase 2."""
    return f"checklist_C_{TAGS[judge]}.json" if phase == 1 else f"checklist_C_star_{TAGS[judge]}.json"


def scores_stem(judge: str) -> str:
    """The start of a judge's phase-3 score file names; the formal scores are <stem>.jsonl."""
    return f"phase3_scores_{TAGS[judge]}"


def robustness_name(judge: str, suffix: str, compare: bool = False) -> str:
    """A judge's prompt-robustness scores (JSONL), or with `compare` their comparison with the formal scores (CSV)."""
    stem = f"{scores_stem(judge)}_robustness_{ROBUSTNESS_RUN}"
    return f"{stem}_compare{suffix}.csv" if compare else f"{stem}{suffix}.jsonl"


# The locations in the data folder are read when they are asked for (common.paths.in_data). Without a data folder
# they are in a folder that does not exist, so the analyses report the inputs missing.
def human_audit_dir() -> Path:
    """<data-dir>/human_audit."""
    return paths.in_data(paths.HUMAN_AUDIT_FOLDER)


def robustness_sample() -> Path:
    """The 150-description prompt-robustness sample (judge_robustness.py sample)."""
    return paths.in_data(paths.JUDGE_FOLDER) / ROBUSTNESS_SAMPLE


def judge_folders() -> dict[str, Path]:
    """The folder of each judge in <data-dir>/judge."""
    judges = paths.in_data(paths.JUDGE_FOLDER)
    return {j: judges / folder for j, folder in FOLDERS.items()}


def score_files() -> dict[str, Path]:
    """Both judges' formal scores."""
    return {j: folder / f"{scores_stem(j)}.jsonl" for j, folder in judge_folders().items()}


def checklist_files() -> dict[str, Path]:
    """Both judges' checklists C*."""
    return {j: folder / checklist_name(j) for j, folder in judge_folders().items()}


def judge_outputs() -> tuple[Path, ...]:
    """Both judges' formal scores and checklists C*."""
    return (*score_files().values(), *checklist_files().values())


def audit_frame() -> Path:
    return human_audit_dir() / paths.AUDIT_SAMPLING_FRAME


def audit_selected() -> Path:
    return human_audit_dir() / paths.AUDIT_SELECTED_CASES


def audit_manual() -> Path:
    return human_audit_dir() / paths.AUDIT_MANUAL_RESULTS


def robustness_compare_files() -> dict:
    """{(judge label, variant): compare CSV} for P0-R2, P1 and P2 of both judges (Qwen first)."""
    folders = judge_folders()
    return {(JUDGE_LABELS[j], variant): folders[j] / robustness_name(j, suffix, compare=True)
            for j in ("qwen", "gemma") for variant, suffix in ROBUSTNESS_VARIANTS.items()}


def judge_outputs_available() -> bool:
    """Both judges' formal scores and checklists C* exist for the current data source."""
    return all(p.is_file() for p in judge_outputs())


def human_audit_available() -> bool:
    """The 30 selected cases and the human answers exist for the current data source."""
    return audit_selected().is_file() and audit_manual().is_file()


def missing(files) -> list[str]:
    """The given paths that do not exist, relative to the repository when they are inside it."""
    root = paths.REPO_ROOT
    return [str(p.relative_to(root)) if p.is_relative_to(root) else str(p) for p in files if not p.is_file()]
