#!/usr/bin/env python3
"""Human audit of the LLM judges, the analysis of the reviewers' answers A38: T30/A39 (weighted human score against the
judge's score), T31/A40 (disagreement per checklist item), A41 (per case), A42, A43, the comparison on the same
questions per reviewer, the NA answers and, with two or more reviewers, their agreement (the figures F30-F33 are
drawn by src/analyses/supplementary/judge_audit_analyses.py from the same files).

The analysis: every reviewer must answer every question of every case exactly once (YES, NO or NA). An NA answer is
left out of that question's human score, like an unanswered question; A39_na_matched recomputes each judge's score on
the questions that have a human answer. The main comparison (A39_same_questions_by_reviewer_..., per case in
A41_same_questions_by_reviewer_...) compares every reviewer with each judge separately, with the questions that reviewer
answered NA removed from both sides together with their weights; a case without a comparable question is marked not
comparable. With two or more reviewers, for every pair: per question and per checklist the share of equal answers,
Cohen's kappa, Gwet's AC1 and each reviewer's YES rate, with the questions either of them answered NA left out (their
number is reported), and the median and range of the per-question kappa (human_audit_30_reviewer_agreement_items.csv,
human_audit_30_reviewer_agreement.csv). Every reviewer's file is copied unchanged to A38_manual_archive/ (read-only,
with SHA256SUMS); an archived file of the same name with other content stops the analysis.

Outputs go to <data folder>/human_audit/ (T30 and T31 in 圖表_figures_tables/tables/), next to the 30 cases of sample.py
(A36), which it reads; it writes a manifest.

Usage (bash scripts/human_audit.sh analyze runs it):
    TORS_DATA_DIR=DATA python src/human_audit/analyze.py --manual A38_..._reviewerA.csv A38_..._reviewerB.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_csv, read_json, sha256  # noqa: E402
from common.audit_scores import (answer_to_float, human_case_scores, human_item_means, load_scores,  # noqa: E402
                                 safe_float, weighted_score, yes_no_decisions)
from common.stats import format_decimal, pearson, sample_sd, spearman  # noqa: E402
from human_audit.shared import (N_PER_STRATUM, SELECTED_CASES_CSV, case_labels, coverage_rows,  # noqa: E402
                                load_text_map, write_table, manifest_args, judge_files)

STEP = Path(__file__).stem  # the program's name in its stop messages

# the files it writes
MANUAL_RESULTS_CSV = paths.AUDIT_MANUAL_RESULTS
TABLES = Path("圖表_figures_tables") / "tables"
AGREEMENT_CSV = paths.AUDIT_REVIEWER_AGREEMENT
AGREEMENT_ITEMS_CSV = "human_audit_30_reviewer_agreement_items.csv"
NA_SUMMARY_CSV = "human_audit_30_na_summary.csv"
NA_MATCHED_CSV = "A39_na_matched_human_audit_30_model_human_score_metrics.csv"
SAME_Q_CSV = "A39_same_questions_by_reviewer_human_audit_30_model_human_score_metrics.csv"
SAME_Q_CASES_CSV = "A41_same_questions_by_reviewer_human_audit_30_sample_scores.csv"
ARCHIVE_DIR = "A38_manual_archive"
NA_ANSWERS = {"na", "n/a", "cannot determine", "無法判斷"}  # NA as the form exports it (English or Chinese)


# ------------------------------------------------------------ the answers and the agreement of the reviewers
def checklist_weight_sum(checklist: List[dict]) -> float:
    return sum(float(item.get("weight", 1)) for item in checklist)


def is_na(row: dict) -> bool:
    """The reviewer answered NA (cannot be determined from the images)."""
    return str(row.get("human_answer", "")).strip().lower() in NA_ANSWERS


def answer_problems(manual_rows: List[dict], selected_ids: List[str], checklists: Dict[str, list]) -> List[str]:
    """Every reviewer answers every question of every case exactly once, with YES, NO or NA."""
    expected = {(sid, name, str(item["id"])) for sid in selected_ids for name, checklist in checklists.items()
                for item in checklist}
    by_reviewer = defaultdict(Counter)
    problems = []
    for row in manual_rows:
        key = (str(row.get("set_id", "")), str(row.get("checklist", "")).strip().lower(),
               str(row.get("item_id", "")).strip())
        reviewer = str(row.get("reviewer", "")).strip()
        if not reviewer:
            problems.append(f"row without a reviewer name: {key}")
        if key not in expected:
            problems.append(f"{reviewer}: question not in the audit: {key}")
            continue
        ans = answer_to_float(row.get("human_answer_yes", row.get("human_answer", "")))
        if ans is None:
            ans = answer_to_float(row.get("human_answer", ""))
        if ans is None and not is_na(row):
            problems.append(f"{reviewer}: no YES/NO/NA answer for {key}")
        by_reviewer[reviewer][key] += 1
    for reviewer, counts in sorted(by_reviewer.items()):
        missing = expected - set(counts)
        repeated = [k for k, n in counts.items() if n > 1]
        if missing:
            problems.append(f"{reviewer}: {len(missing)} of {len(expected)} questions unanswered, e.g. "
                            f"{sorted(missing)[:3]}")
        if repeated:
            problems.append(f"{reviewer}: {len(repeated)} questions answered more than once, e.g. {repeated[:3]}")
    return problems


def chance_corrected_agreement(a: List[float], b: List[float], chance) -> Optional[float]:
    """(po - pe) / (1 - pe) for two raters' answers (1.0 yes, 0.0 no): po is the observed agreement, pe = chance(pa, pb)
    the agreement expected by chance from the two YES rates; None without answers or when pe is 1."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = chance(sum(a) / n, sum(b) / n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def cohen_kappa(a: List[float], b: List[float]) -> Optional[float]:
    return chance_corrected_agreement(a, b, lambda pa, pb: pa * pb + (1 - pa) * (1 - pb))


def gwet_ac1(a: List[float], b: List[float]) -> Optional[float]:
    """Gwet's AC1 for two raters and two categories (less affected than kappa by a skewed YES rate)."""
    def chance(pa: float, pb: float) -> float:
        q = (pa + pb) / 2
        return 2 * q * (1 - q)
    return chance_corrected_agreement(a, b, chance)


def reviewer_answers(manual_rows: List[dict]):
    """reviewer -> {(set_id, checklist, item_id): 1.0/0.0}, and reviewer -> set of keys answered NA."""
    answers, na = defaultdict(dict), defaultdict(set)
    for row in manual_rows:
        key = (str(row["set_id"]), str(row["checklist"]).strip().lower(), str(row["item_id"]).strip())
        reviewer = str(row.get("reviewer", "")).strip()
        ans = answer_to_float(row.get("human_answer_yes", row.get("human_answer", "")))
        if ans is None:
            ans = answer_to_float(row.get("human_answer", ""))
        if ans is not None:
            answers[reviewer][key] = ans
        elif is_na(row):
            na[reviewer].add(key)
    return answers, na


def pair_stats(answers, na, ra, rb, keys) -> dict:
    """Agreement of two reviewers on the given questions; a question either of them answered NA is left out."""
    both = [k for k in keys if k in answers[ra] and k in answers[rb]]
    a, b = [answers[ra][k] for k in both], [answers[rb][k] for k in both]
    return {"n": len(both), "n_na_excluded": sum(1 for k in keys if k in na[ra] or k in na[rb]),
            "n_na_one_reviewer": sum(1 for k in keys if (k in na[ra]) != (k in na[rb])),
            "n_na_both": sum(1 for k in keys if k in na[ra] and k in na[rb]),
            "agreement_rate": format_decimal(sum(x == y for x, y in zip(a, b)) / len(both) if both else None,
                                             missing="NA"),
            "cohen_kappa": format_decimal(cohen_kappa(a, b), missing="NA"),
            "gwet_ac1": format_decimal(gwet_ac1(a, b), missing="NA"),
            "yes_rate_a": format_decimal(mean(a) if a else None, missing="NA"),
            "yes_rate_b": format_decimal(mean(b) if b else None, missing="NA")}


def reviewer_agreement(manual_rows: List[dict], selected_ids: List[str], checklists: Dict[str, list]):
    """For every pair of reviewers, per question (items) and per checklist and over all
    questions (summary, with the median and range of the per-question kappa)."""
    answers, na = reviewer_answers(manual_rows)
    reviewers = sorted(set(answers) | set(na))
    rows, item_rows = [], []
    for i, ra in enumerate(reviewers):
        for rb in reviewers[i + 1:]:
            kappas = defaultdict(list)
            for name, checklist in checklists.items():
                for item in checklist:
                    keys = [(sid, name, str(item["id"])) for sid in selected_ids]
                    st = pair_stats(answers, na, ra, rb, keys)
                    item_rows.append({"reviewer_a": ra, "reviewer_b": rb, "checklist": name, "item_id": str(item["id"]),
                                      "question_en": item.get("text", ""), **st,
                                      "note": "" if st["cohen_kappa"] != "NA" else
                                      "kappa undefined: both reviewers gave the same single answer to every case"})
                    if st["cohen_kappa"] != "NA":  # format_decimal() writes None as "NA" here
                        kappas[name].append(float(st["cohen_kappa"]))
                        kappas["all"].append(float(st["cohen_kappa"]))
            scopes = [(name, [(sid, name, str(it["id"])) for sid in selected_ids for it in cl])
                      for name, cl in checklists.items()]
            scopes.append(("all", [k for _, ks in scopes for k in ks]))
            for name, keys in scopes:
                ks = sorted(kappas[name])
                rows.append({"reviewer_a": ra, "reviewer_b": rb, "checklist": name,
                             **pair_stats(answers, na, ra, rb, keys),
                             "item_kappa_n": len(ks),
                             "item_kappa_median": format_decimal(ks[len(ks) // 2] if len(ks) % 2
                                                                 else (ks[len(ks) // 2 - 1] + ks[len(ks) // 2]) / 2,
                                                                 missing="NA") if ks else None,
                             "item_kappa_min": format_decimal(ks[0], missing="NA") if ks else None,
                             "item_kappa_max": format_decimal(ks[-1], missing="NA") if ks else None,
                             "role": "supplement (all questions pooled)" if name == "all" else "per checklist"})
    return rows, item_rows


def archive_manual_files(manual_files: List[Path], out_dir: Path) -> Dict[str, str]:
    """Keep every reviewer's file unchanged and read-only; refuse a changed file of the same name."""
    archive = out_dir / ARCHIVE_DIR
    archive.mkdir(exist_ok=True)
    sums = {}
    for path in manual_files:
        digest, dest = sha256(path), archive / path.name
        if dest.is_file():
            if sha256(dest) != digest:
                stop(STEP, f"{dest} is archived with different content; a reviewer's file must not change "
                           "after it was handed in (give the new file another name if this is intended)")
        else:
            shutil.copy2(path, dest)
            dest.chmod(0o444)
        sums[path.name] = digest
    lines = sorted(f"{sha256(p)}  {p.name}" for p in archive.iterdir() if p.name != "SHA256SUMS")
    (archive / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums


# ------------------------------------------------------------ the analysis
def selected_audit_cases(out_dir: Path) -> List[dict]:
    """The selected cases (A36) as sample wrote them, their numbers back to numbers."""
    selected_cases = read_csv(out_dir / SELECTED_CASES_CSV)
    for row in selected_cases:
        for key in ("temperature_c", "met_value"):
            row[key] = safe_float(row[key])
        row["sample_order"] = int(row["sample_order"])
    return selected_cases


def merged_manual_rows(args, out_dir: Path) -> tuple:
    """The reviewers' answer files, their rows and the SHA-256 of the archived copies (with --manual); several
    reviewers' exports are merged into A38."""
    manual_files = args.manual or [out_dir / MANUAL_RESULTS_CSV]
    manual_rows = [row for path in manual_files for row in read_csv(path)]
    archive_sha256 = archive_manual_files(manual_files, out_dir) if args.manual else {}
    merged = out_dir / MANUAL_RESULTS_CSV
    if [p.resolve() for p in manual_files] != [merged]:  # several reviewers' exports -> A38
        header = list(read_csv(manual_files[0])[0].keys()) if manual_rows else []
        with merged.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
            writer.writeheader()
            writer.writerows(manual_rows)
        print("[write]", merged)
    return manual_files, manual_rows, archive_sha256


@dataclass
class AuditData:
    """What every part of the analysis reads: the judges' scores, the checklists C*, the selected cases, the reviewers'
    answers, the mean of the reviewers per case, checklist and item, and the weighted human score per case and
    checklist."""
    qwen_scores: dict
    gemma_scores: dict
    checklists: Dict[str, list]
    selected_cases: List[dict]
    selected_ids: List[str]
    manual_rows: List[dict]
    human_item_mean: dict
    human_score_by_case: dict

    def model_decisions(self, set_id: str, checklist_name: str) -> Dict[str, float]:
        source = self.qwen_scores if checklist_name == "qwen" else self.gemma_scores
        return yes_no_decisions(source[set_id]["decisions"])

    def model_score(self, set_id: str, checklist_name: str) -> float:
        source = self.qwen_scores if checklist_name == "qwen" else self.gemma_scores
        return float(source[set_id]["score"])


def score_metric_rows(audit: AuditData) -> List[dict]:
    """9-1: each judge's score against the weighted human score (T30/A39)."""
    selected_ids, human_score_by_case, model_score = audit.selected_ids, audit.human_score_by_case, audit.model_score
    metric_rows = []
    for checklist_name in ["qwen", "gemma"]:
        xs_human = []
        ys_model = []
        for set_id in selected_ids:
            h = human_score_by_case.get((set_id, checklist_name))
            if h is None:
                continue
            xs_human.append(float(h))
            ys_model.append(model_score(set_id, checklist_name))

        diffs = [m - h for h, m in zip(xs_human, ys_model)]
        abs_diffs = [abs(d) for d in diffs]
        sq_diffs = [d * d for d in diffs]
        metric_rows.append({
            "scope": "30_case_human_audit",
            "checklist": checklist_name,
            "n": len(xs_human),
            "bias_model_minus_human": format_decimal(mean(diffs) if diffs else None, missing="NA"),
            "mae": format_decimal(mean(abs_diffs) if abs_diffs else None, missing="NA"),
            "rmse": format_decimal(math.sqrt(mean(sq_diffs)) if sq_diffs else None, missing="NA"),
            "pearson": format_decimal(pearson(xs_human, ys_model), missing="NA"),
            "spearman": format_decimal(spearman(xs_human, ys_model), missing="NA"),
            "human_mean": format_decimal(mean(xs_human) if xs_human else None, missing="NA"),
            "model_mean": format_decimal(mean(ys_model) if ys_model else None, missing="NA"),
            "human_sd": format_decimal(sample_sd(xs_human), missing="NA"),
            "model_sd": format_decimal(sample_sd(ys_model), missing="NA"),
        })
    return metric_rows


def na_matched_rows(audit: AuditData) -> List[dict]:
    """The same comparison with the judge's score recomputed on the questions that have a human answer."""
    checklists, selected_ids, human_item_mean = audit.checklists, audit.selected_ids, audit.human_item_mean
    human_score_by_case, model_decisions = audit.human_score_by_case, audit.model_decisions
    na_rows = []
    for checklist_name, checklist in checklists.items():
        xs_human, ys_model, n_dropped = [], [], 0
        for set_id in selected_ids:
            h = human_score_by_case.get((set_id, checklist_name))
            if h is None:
                continue
            answered = [it for it in checklist if (set_id, checklist_name, str(it["id"])) in human_item_mean]
            n_dropped += len(checklist) - len(answered)
            m = weighted_score(model_decisions(set_id, checklist_name), answered)
            if m is None:
                continue
            xs_human.append(float(h))
            ys_model.append(m)
        diffs = [m - h for h, m in zip(xs_human, ys_model)]
        na_rows.append({
            "scope": "30_case_human_audit_na_matched", "checklist": checklist_name, "n": len(xs_human),
            "questions_without_human_answer": n_dropped,
            "bias_model_minus_human": format_decimal(mean(diffs) if diffs else None, missing="NA"),
            "mae": format_decimal(mean(abs(d) for d in diffs) if diffs else None, missing="NA"),
            "rmse": format_decimal(math.sqrt(mean(d * d for d in diffs)) if diffs else None, missing="NA"),
            "pearson": format_decimal(pearson(xs_human, ys_model), missing="NA"),
            "spearman": format_decimal(spearman(xs_human, ys_model), missing="NA"),
            "human_mean": format_decimal(mean(xs_human) if xs_human else None, missing="NA"),
            "model_mean": format_decimal(mean(ys_model) if ys_model else None, missing="NA"),
            "note": "judge score recomputed from its decisions on the questions with a human answer (not NA)",
        })
    return na_rows


def same_question_rows(audit: AuditData) -> tuple:
    """Every reviewer against each judge on the same questions (the reviewer's NA removed from both sides): the rows
    per reviewer and checklist, and per case."""
    manual_rows, checklists, selected_ids = audit.manual_rows, audit.checklists, audit.selected_ids
    model_decisions = audit.model_decisions
    answers_by_reviewer, _ = reviewer_answers(manual_rows)
    same_rows, same_cases = [], []
    for reviewer in sorted(answers_by_reviewer):
        given = answers_by_reviewer[reviewer]
        for checklist_name, checklist in checklists.items():
            xs_human, ys_model, not_comparable, dropped = [], [], 0, 0
            for set_id in selected_ids:
                model_dec = model_decisions(set_id, checklist_name)
                answered = [it for it in checklist  # answered by this reviewer (not NA) and by the judge
                            if (set_id, checklist_name, str(it["id"])) in given and str(it["id"]) in model_dec]
                dropped += len(checklist) - len(answered)
                h = weighted_score({str(it["id"]): given[(set_id, checklist_name, str(it["id"]))] for it in answered},
                                   answered)
                m = weighted_score(model_dec, answered)
                comparable = h is not None and m is not None
                same_cases.append({"reviewer": reviewer, "set_id": set_id, "checklist": checklist_name,
                                   "questions_compared": len(answered),
                                   "questions_removed_na": len(checklist) - len(answered),
                                   "human_score": format_decimal(h, missing="NA"),
                                   "model_score_same_questions": format_decimal(m, missing="NA"),
                                   "error_model_minus_human": (format_decimal(m - h, missing="NA")
                                                               if comparable else "NA"),
                                   "status": "comparable" if comparable else "not comparable"})
                if not comparable:
                    not_comparable += 1
                    continue
                xs_human.append(h)
                ys_model.append(m)
            diffs = [m - h for h, m in zip(xs_human, ys_model)]
            same_rows.append({
                "scope": "30_case_human_audit_same_questions", "reviewer": reviewer, "checklist": checklist_name,
                "n": len(xs_human), "not_comparable": not_comparable, "questions_removed_na": dropped,
                "bias_model_minus_human": format_decimal(mean(diffs) if diffs else None, missing="NA"),
                "mae": format_decimal(mean(abs(d) for d in diffs) if diffs else None, missing="NA"),
                "rmse": format_decimal(math.sqrt(mean(d * d for d in diffs)) if diffs else None, missing="NA"),
                "pearson": format_decimal(pearson(xs_human, ys_model), missing="NA"),
                "spearman": format_decimal(spearman(xs_human, ys_model), missing="NA"),
                "human_mean": format_decimal(mean(xs_human) if xs_human else None, missing="NA"),
                "model_mean": format_decimal(mean(ys_model) if ys_model else None, missing="NA"),
                "human_sd": format_decimal(sample_sd(xs_human), missing="NA"),
                "model_sd": format_decimal(sample_sd(ys_model), missing="NA"),
                "role": "main comparison (the reviewer's NA questions removed from both scores); T30/A39 remove "
                        "NA and unanswered questions from the human score only",
            })
    return same_rows, same_cases


def item_disagreement_rows(audit: AuditData, translations: dict) -> List[dict]:
    """9-2: the disagreement per checklist item, ranked by the weighted disagreement (T31/A40)."""
    checklists, selected_ids, human_item_mean = audit.checklists, audit.selected_ids, audit.human_item_mean
    model_decisions = audit.model_decisions
    item_rows = []
    for checklist_name, checklist in checklists.items():
        total_weight = checklist_weight_sum(checklist)
        for item in checklist:
            item_id = str(item["id"])
            w = float(item.get("weight", 1))
            values = []
            signed_values = []
            for set_id in selected_ids:
                h = human_item_mean.get((set_id, checklist_name, item_id))
                m = model_decisions(set_id, checklist_name).get(item_id)
                if h is None or m is None:
                    continue
                values.append(abs(m - h))
                signed_values.append(m - h)
            item_disagreement = mean(values) if values else None
            item_rows.append({
                "checklist": checklist_name,
                "item_id": item_id,
                "category": item.get("category", ""),
                "weight": w,
                "n": len(values),
                "item_disagreement_rate_0_1": format_decimal(item_disagreement, missing="NA"),
                "weighted_item_disagreement_0_1": format_decimal(item_disagreement * (w / total_weight)
                                                                 if item_disagreement is not None else None,
                                                                 missing="NA"),
                "mean_signed_model_minus_human": format_decimal(mean(signed_values) if signed_values else None,
                                                                missing="NA"),
                "question_zh": translations.get(item["text"], ""),
                "question_en": item.get("text", ""),
                "short_label": f"{checklist_name.capitalize()} {item_id}",
            })

    item_rows_sorted = sorted(
        item_rows,
        key=lambda row: safe_float(row["weighted_item_disagreement_0_1"], -1),
        reverse=True,
    )
    for idx, row in enumerate(item_rows_sorted, start=1):
        row["rank"] = idx
    return item_rows_sorted


def sample_score_rows(audit: AuditData) -> List[dict]:
    """9-3: every case with its human and judge scores (A41)."""
    selected_cases, human_score_by_case = audit.selected_cases, audit.human_score_by_case
    model_score = audit.model_score
    sample_rows = []
    for case in selected_cases:
        set_id = case["set_id"]
        out = case_labels(case, with_values=True)
        for checklist_name in ["qwen", "gemma"]:
            h = human_score_by_case.get((set_id, checklist_name))
            m = model_score(set_id, checklist_name)
            out[f"human_{checklist_name}_score"] = format_decimal(h, missing="NA")
            out[f"model_{checklist_name}_score"] = format_decimal(m, missing="NA")
            out[f"error_{checklist_name}_model_minus_human"] = format_decimal(m - h if h is not None else None,
                                                                              missing="NA")
        sample_rows.append(out)
    return sample_rows


def audit_interpretation(selected_cases: List[dict]) -> List[str]:
    """The lines of A43, the interpretation of the audit."""
    interpretation = [
        "A43 Human audit of 30 cases",
        "",
        f"The audit covers {len(selected_cases)} cases in three strata (low, high, conflict), {N_PER_STRATUM} each.",
        "The sample is also labelled and checked by temperature range, MET range, occasion type and style type, so "
        "that it covers different context conditions.",
        "The reviewers answer the questions of the Qwen and Gemma checklists C* (YES, NO or NA) for every case; no "
        "other checklist is used.",
        "",
        "Figure axes:",
        "F30: x = sampling / context category; y = number of audited cases n.",
        "F31: x = error measure; y = difference or error between the judge's score and the weighted human score "
        "(0-1 score scale).",
        "F32: x = weighted human score; y = judge's score (both 0-1).",
        "F33: x = weighted item-level disagreement rate (0-1); y = C* checklist item.",
    ]
    return interpretation


def na_answer_rows(manual_rows: List[dict]) -> List[dict]:
    """Every NA answer, with its reviewer, case, question and note."""
    na_list = [{"reviewer": str(r.get("reviewer", "")).strip(), "set_id": r.get("set_id", ""),
                "checklist": str(r.get("checklist", "")).strip().lower(), "item_id": str(r.get("item_id", "")).strip(),
                "question_en": r.get("question_en", ""), "note": r.get("note", "")}
               for r in manual_rows if is_na(r)]
    return na_list


def analyze(args) -> int:
    data_dir = args.data_dir
    out_dir = (args.out_dir or data_dir / paths.HUMAN_AUDIT_FOLDER).resolve()
    judge = judge_files(data_dir)
    needed = [*judge.values(), out_dir / SELECTED_CASES_CSV]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        stop(STEP, "missing input(s): " + ", ".join(missing) + " (run the judges and `sample` first)")
    qwen_scores, gemma_scores = load_scores(judge["qwen_scores"]), load_scores(judge["gemma_scores"])
    checklists = {"qwen": read_json(judge["qwen_cstar"])["checklist"],
                  "gemma": read_json(judge["gemma_cstar"])["checklist"]}
    translations = load_text_map(args.translations)

    selected_cases = selected_audit_cases(out_dir)
    manual_files, manual_rows, archive_sha256 = merged_manual_rows(args, out_dir)

    selected_by_id = {row["set_id"]: row for row in selected_cases}
    selected_ids = [row["set_id"] for row in selected_cases]
    problems = answer_problems(manual_rows, selected_ids, checklists)
    if problems:
        stop(STEP, "the answers are incomplete:\n  " + "\n  ".join(problems[:20]))

    # several reviewers: first the mean of the reviewers for every set_id / checklist / item
    human_item_mean = human_item_means(manual_rows, selected_by_id)
    missing_count = sum((set_id, checklist_name, str(item["id"])) not in human_item_mean for set_id in selected_ids
                        for checklist_name, checklist in checklists.items() for item in checklist)
    human_score_by_case = human_case_scores(human_item_mean, selected_ids, checklists)

    print(f"rows of human answers: {len(manual_rows):,}")
    print(f"set / checklist / item answers missing: {missing_count:,}")
    audit = AuditData(qwen_scores, gemma_scores, checklists, selected_cases, selected_ids, manual_rows, human_item_mean,
                      human_score_by_case)

    # 9-1. judge score against the weighted human score
    metric_rows = score_metric_rows(audit)
    write_table(out_dir / TABLES / paths.THESIS_AUDIT_SCORE_METRICS, metric_rows)
    write_table(out_dir / paths.AUDIT_MODEL_HUMAN_METRICS, metric_rows)

    write_table(out_dir / NA_MATCHED_CSV, na_matched_rows(audit))

    same_rows, same_cases = same_question_rows(audit)
    write_table(out_dir / SAME_Q_CSV, same_rows)
    write_table(out_dir / SAME_Q_CASES_CSV, same_cases)

    # 9-2. item-level disagreement
    item_rows_sorted = item_disagreement_rows(audit, translations)
    write_table(out_dir / TABLES / paths.THESIS_AUDIT_ITEM_DISAGREEMENT, item_rows_sorted)
    write_table(out_dir / paths.AUDIT_ITEM_DISAGREEMENT, item_rows_sorted)

    # 9-3. sample-level summary
    write_table(out_dir / paths.AUDIT_SAMPLE_SCORES, sample_score_rows(audit))

    # 9-4. coverage summary
    write_table(out_dir / paths.AUDIT_COVERAGE_SUMMARY, coverage_rows(selected_cases))

    interpretation = audit_interpretation(selected_cases)
    interp_path = out_dir / paths.AUDIT_INTERPRETATION
    interp_path.write_text("\n".join(interpretation), encoding="utf-8")
    print("[write]", interp_path)

    reviewers = sorted({str(r.get("reviewer", "")).strip() for r in manual_rows})
    agreement, agreement_items = (reviewer_agreement(manual_rows, selected_ids, checklists)
                                  if len(reviewers) >= 2 else ([], []))
    if agreement:
        write_table(out_dir / AGREEMENT_CSV, agreement)
        write_table(out_dir / AGREEMENT_ITEMS_CSV, agreement_items)
    # every NA answer
    na_list = na_answer_rows(manual_rows)
    write_table(out_dir / NA_SUMMARY_CSV, na_list,
              ["reviewer", "set_id", "checklist", "item_id", "question_en", "note"])
    print(f"NA answers: {len(na_list)}")
    dp.write_manifest(out_dir, "human_audit_analyze", manifest_args(args), {
        "manual_files_sha256": {str(p): sha256(p) for p in manual_files},
        "archived_sha256": archive_sha256, "na_answers": len(na_list),
        "judge_sha256": {name: sha256(p) for name, p in sorted(judge.items())},
        "reviewers": reviewers, "answer_problems": problems, "missing_answers": missing_count,
    })
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=None, help="default <data folder>/human_audit")
    parser.add_argument("--translations", type=Path, default=None,
                        help="Chinese reading aids: a JSON file keyed by the English text")
    parser.add_argument("--manual", type=Path, nargs="+", default=None,
                        help="exported answer files, one per reviewer (default "
                             "<out-dir>/A38_human_audit_30_manual_results.csv)")
    parser.set_defaults(cmd="analyze")  # the manifest's arguments name the step's command, like those of sample.py
    return analyze(dp.with_data_dir(parser.parse_args(), "out_dir", "the human-audit analysis (analyze.py)"))


if __name__ == "__main__":
    sys.exit(main())
