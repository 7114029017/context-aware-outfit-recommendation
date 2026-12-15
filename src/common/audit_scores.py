"""Scores of the human audit and of the judges on the same checklist items, and the selection of the audit's 30
cases from its sampling frame.

Shared by the human audit (src/human_audit/) and the analyses that recompute its numbers
(src/analyses/supplementary/judge_audit_analyses.py, src/analyses/secondary/judge_agreement.py and
human_audit_recompute.py).
"""
from __future__ import annotations

import random
from collections import defaultdict
from statistics import mean

from common.io import read_jsonl


def load_scores(path) -> dict[str, dict]:
    """A judge's phase-3 scores by outfit id; records without a score are skipped. Each record holds set_id, score,
    text, feedback, rewrite and decisions (item id -> answer in lower case)."""
    rows = {}
    for obj in read_jsonl(path):
        if obj.get("score") is None:
            continue
        set_id = str(obj["id"])
        decisions = {str(item.get("id")): str(item.get("answer", "")).strip().lower()
                     for item in obj.get("decisions", [])}
        rows[set_id] = {"set_id": set_id, "score": float(obj["score"]), "text": obj.get("text", ""),
                        "feedback": obj.get("feedback", ""), "rewrite": obj.get("rewrite", ""), "decisions": decisions}
    return rows


def answer_to_float(value) -> float | None:
    """A reviewer's answer as 1.0 (yes) or 0.0 (no); None for anything else."""
    s = str(value).strip().lower()
    if s in {"yes", "y", "1", "true", "是"}:
        return 1.0
    if s in {"no", "n", "0", "false", "否"}:
        return 0.0
    return None


def human_item_means(manual_rows: list[dict], selected) -> dict[tuple[str, str, str], float]:
    """The mean of the reviewers' answers per (set_id, checklist, item id), over the rows of the outfits in `selected`
    (several reviewers can answer the same item); rows of another checklist than qwen or gemma, without an item id or
    without a yes/no answer are skipped."""
    values = defaultdict(list)
    for row in manual_rows:
        set_id = str(row.get("set_id", ""))
        if set_id not in selected:
            continue
        name = str(row.get("checklist", "")).strip().lower()
        item_id = str(row.get("item_id", "")).strip()
        ans = answer_to_float(row.get("human_answer_yes", row.get("human_answer", "")))
        if ans is None:
            ans = answer_to_float(row.get("human_answer", ""))
        if name in {"qwen", "gemma"} and item_id and ans is not None:
            values[(set_id, name, item_id)].append(ans)
    return {key: mean(answers) for key, answers in values.items() if answers}


def human_case_scores(item_means: dict, set_ids: list[str],
                      checklists: dict[str, list[dict]]) -> dict[tuple[str, str], float | None]:
    """The weighted human score of every (set_id, checklist name) from the reviewers' item means (human_item_means);
    None when no item of the checklist is answered."""
    scores = {}
    for set_id in set_ids:
        for name, checklist in checklists.items():
            decisions = {str(i["id"]): item_means[(set_id, name, str(i["id"]))] for i in checklist
                         if (set_id, name, str(i["id"])) in item_means}
            scores[(set_id, name)] = weighted_score(decisions, checklist)
    return scores


def safe_float(value, default=None):
    """float(value); default for None, an empty string or a value that is not a number."""
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def yes_no_decisions(decisions: dict) -> dict[str, float]:
    """A judge's decisions (item id -> answer) as 1.0 for yes and 0.0 for no; other answers are left out."""
    return {item_id: 1.0 if ans == "yes" else 0.0 for item_id, ans in decisions.items() if ans in {"yes", "no"}}


def weighted_score(decisions: dict, checklist: list[dict]) -> float | None:
    """The weighted share of YES (1.0) over the checklist items that decisions answers; None when it answers none."""
    total_w = 0.0
    total = 0.0
    for item in checklist:
        item_id = str(item["id"])
        if item_id not in decisions:
            continue
        w = float(item.get("weight", 1))
        total += w * float(decisions[item_id])
        total_w += w
    if total_w == 0:
        return None
    return total / total_w


# ---------------------------------------------------------------- the 30 cases
AUDIT_SEED = 42  # random.seed before the selection; also the order of the cases in the form
MAX_RANK_GAP_FOR_CONSENSUS = 0.35
MIN_RANK_GAP_FOR_CONFLICT = 0.50
MIN_SCORE_GAP_FOR_CONFLICT = 0.25
SELECTION_BINS = ["temp_bin", "occasion_bin", "met_bin", "style_bin"]  # the bins the selection tries to cover


def stratum_pools(frame: list[dict]) -> dict[str, list[dict]]:
    """The candidates of each stratum in sampling-frame rows: low and high (the bottom and top quarter of the combined
    rank, with the judges agreeing) and conflict (the judges disagreeing)."""
    return {
        "low": [row for row in frame
                if row["combined_rank"] <= 0.25 and row["rank_gap"] <= MAX_RANK_GAP_FOR_CONSENSUS],
        "high": [row for row in frame
                 if row["combined_rank"] >= 0.75 and row["rank_gap"] <= MAX_RANK_GAP_FOR_CONSENSUS],
        "conflict": [row for row in frame
                     if row["rank_gap"] >= MIN_RANK_GAP_FOR_CONFLICT or row["score_gap"] >= MIN_SCORE_GAP_FOR_CONFLICT],
    }


def extremeness(row: dict, stratum: str) -> float:
    """How strongly a sampling-frame row belongs to its stratum: low or high combined rank, else judge disagreement."""
    if stratum == "low":
        return 1.0 - row["combined_rank"]
    if stratum == "high":
        return row["combined_rank"]
    return row["rank_gap"] + row["score_gap"]


def pick_diverse_cases(pool: list[dict], stratum: str, n: int, used_ids: set,
                       global_covered: dict[str, set]) -> list[dict]:
    """Up to n cases of a pool, one at a time: the case with the most bins not yet covered (over all strata, counted
    three times, plus within this stratum), then the most extreme one, then the global random module decides. Adds
    the chosen cases to used_ids and their bins to global_covered."""
    selected = []
    local_covered = defaultdict(set)
    remaining = [row for row in pool if row["set_id"] not in used_ids]
    while len(selected) < n and remaining:
        best = None
        best_key = None
        for row in remaining:
            new_global = sum(1 for dim in SELECTION_BINS if row[dim] not in global_covered[dim])
            new_local = sum(1 for dim in SELECTION_BINS if row[dim] not in local_covered[dim])
            key = (new_global * 3 + new_local, extremeness(row, stratum), -random.random())
            if best_key is None or key > best_key:
                best_key = key
                best = row
        selected.append(best)
        used_ids.add(best["set_id"])
        for dim in SELECTION_BINS:
            global_covered[dim].add(best[dim])
            local_covered[dim].add(best[dim])
        remaining = [row for row in remaining if row["set_id"] not in used_ids]
    return selected


def select_by_stratum(frame: list[dict], n: int) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """The pools of the strata and up to n cases of each, chosen in the order low, high, conflict after
    random.seed(AUDIT_SEED); like the audit program, it seeds and draws from the global random module."""
    random.seed(AUDIT_SEED)
    pools = stratum_pools(frame)
    used_ids = set()
    global_covered = defaultdict(set)
    chosen = {stratum: pick_diverse_cases(pools[stratum], stratum, n, used_ids, global_covered)
              for stratum in ("low", "high", "conflict")}
    return pools, chosen
