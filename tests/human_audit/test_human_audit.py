#!/usr/bin/env python3
"""Checks for the human audit, src/human_audit/sample.py and analyze.py (CPU, no browser), on a data folder with its
judge outputs and its human audit.

Needs TORS_DATA_DIR (a data folder with judge/ and human_audit/) and the Polyvore download; without them every check is
skipped. A temporary stand-in folder links to the data folder's judge outputs, descriptions, ablation sentences,
temperatures and the collages of the 30 audited cases. Then:

1. sample with the arguments of the data folder's audit (its translations and criteria, --copy-images) writes A35,
   A36, A37, the A38 template, A42, the form and images/ byte-identical to the data folder's human_audit/.
2. analyze with the reviewers' files kept in A38_manual_archive/ (in the recorded order) writes A38, A39, A40, A41,
   A42, T30, T31, the NA-matched and same-question tables, the agreement tables and the NA summary byte-identical to
   the data folder's (the same-question table apart from its role text); A39 = T30 and A40 = T31.
3. The form: no answer preselected (radio buttons only, every one rendered unchecked unless saved), YES / NO / NA,
   empty reviewer name, export refused until every question is answered, every image and the judges' collage found;
   blind by default (stratum hidden, also from the page data; cases shuffled), --show-stratum keeps the selection
   order; --copy-images makes the folder self-contained; the sample manifest records what is frozen.
4. analyze on synthetic answers: unanswered or blank questions are refused; two reviewers are averaged per question
   and their agreement reported (share of equal answers, Cohen's kappa, Gwet's AC1, per question and per checklist);
   NA answers are listed, left out of the agreement and of the human score, and removed from both sides in the
   same-question comparison; the reviewers' files are archived read-only and a changed file is refused.
5. The analyses of the data folder (src/analyses/secondary/human_audit_recompute.py) find the same selection, T30 and
   coverage.
6. The stand-in folder has no data freeze: the formal sample refuses it; the other checks pass --allow-unfrozen.
7. Optional, with a Chrome or Edge binary in TORS_TEST_BROWSER (under WSL the Windows chrome.exe works): the form runs
   headless with a simulated reviewer (nothing selected at first, export refused without a name and while a question
   is open, then one row per question with the note escaped). Skipped otherwise.

Run: python tests/human_audit/test_human_audit.py
     TORS_TEST_BROWSER=/path/to/chrome python tests/human_audit/test_human_audit.py
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import paths  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import check, finish, run, skip, stand_in  # noqa: E402
from common.io import read_csv, write_rows  # noqa: E402

SOURCE = paths.data_dir()

REPO = paths.REPO_ROOT
SAMPLE = paths.HUMAN_AUDIT_CODE / "sample.py"
ANALYZE = paths.HUMAN_AUDIT_CODE / "analyze.py"
AUDIT = SOURCE / "human_audit" if SOURCE else None
# The published data write a file on the machine of the experiments as this marker and its name.
LOCAL_FILE = "本機檔："
POLYVORE = paths.known_polyvore_root()
JUDGE_FILES = {"Qwen3_Instruct": ("phase3_scores_Qwen3VL32B.jsonl", "checklist_C_star_Qwen3VL32B.json"),
               "Gemma3": ("phase3_scores_Gemma3.jsonl", "checklist_C_star_Gemma3.json")}
SAMPLE_FILES = ("A35_human_audit_30_sampling_frame.csv", "A36_human_audit_30_selected_cases.csv",
                "A37_human_audit_30_selected_cases.json", "A38_human_audit_30_manual_results_template.csv",
                "A42_human_audit_30_coverage_summary.csv", "human_audit_30_form.html")
TABLES = "圖表_figures_tables/tables/"
ANALYSIS_FILES = ("A38_human_audit_30_manual_results.csv", "A39_human_audit_30_model_human_score_metrics.csv",
                  "A39_na_matched_human_audit_30_model_human_score_metrics.csv",
                  "A40_human_audit_30_item_disagreement.csv", "A41_human_audit_30_sample_score_summary.csv",
                  "A41_same_questions_by_reviewer_human_audit_30_sample_scores.csv",
                  "A42_human_audit_30_coverage_summary.csv", "human_audit_30_na_summary.csv",
                  "human_audit_30_reviewer_agreement.csv", "human_audit_30_reviewer_agreement_items.csv",
                  TABLES + "T30_human_audit30_model_human_score_metrics.csv",
                  TABLES + "T31_human_audit30_item_disagreement.csv")
SAME_Q = "A39_same_questions_by_reviewer_human_audit_30_model_human_score_metrics.csv"
TMP = Path(tempfile.mkdtemp(prefix="human_audit_"))


def audit_step(*args, data: Path | None = None) -> subprocess.CompletedProcess:
    """A command without TORS_ALLOW_UNFROZEN, with TORS_DATA_DIR set to data or removed (data None)."""
    return run(*args, env={"TORS_DATA_DIR": None if data is None else str(data), "TORS_ALLOW_UNFROZEN": None})


def answers_csv(path: Path, data: list[dict]) -> Path:
    """A reviewer answer file as a spreadsheet program saves it (UTF-8 with a byte-order mark, CRLF)."""
    write_rows(path, data, encoding="utf-8-sig", lineterminator="\r\n", make_parent=False)
    return path


def js_value(html: str, name: str):
    start = html.index(f"const {name} = ") + len(f"const {name} = ")
    return json.JSONDecoder().raw_decode(html, start)[0]


def n_questions() -> int:
    """Questions per reviewer: the 30 cases times the questions of both checklists C*."""
    return 30 * sum(len(json.loads((SOURCE / "judge" / folder / names[1])
                                   .read_text(encoding="utf-8"))["checklist"])
                    for folder, names in JUDGE_FILES.items())


def recorded_args(step: str) -> dict:
    return json.loads((AUDIT / f"manifest_human_audit_{step}.json").read_text(encoding="utf-8"))["args"]


def audit_inputs() -> Path:
    """The stand-in folder: links to the data folder's inputs of the audit (not frozen)."""
    names = [f"judge/{folder}/{name}" for folder, files in JUDGE_FILES.items() for name in files]
    names += ["describe/new_polyvore_outfit_titles.json",
              "wos/new_polyvore_outfit_titles_with_ablation.json"]
    names += [f"temperature/{split}_temperature.json" for split in ("train", "valid", "test")]
    for r in read_csv(AUDIT / "A36_human_audit_30_selected_cases.csv"):
        collages = [f"clo/collages_{split}_demo/{r['set_id']}.jpg"
                    for split in ("test", "valid", "train")]
        names += [c for c in collages if (SOURCE / c).is_file()][:1]
    return stand_in(SOURCE, TMP / "data", names)


def test_freeze_guard(d: Path) -> None:
    proc = audit_step(SAMPLE, "sample", "--out-dir", TMP / "unfrozen", data=d)
    check("a data folder without a data freeze: the formal sample refuses it",
          proc.returncode != 0 and "data freeze" in proc.stderr and not (TMP / "unfrozen").exists(), proc.stderr[-300:])


def stored_name(recorded: str) -> str:
    """The name in A38_manual_archive/ of a reviewer file the analyze manifest records: its file name, which the
    published data write after LOCAL_FILE."""
    return Path(recorded).name.removeprefix(LOCAL_FILE)


def renamed_reviewers() -> bool:
    """True for the published data, which name the two reviewers reviewer_A and reviewer_B (their analyze manifest
    records the reviewer files after LOCAL_FILE). The new names sort the other way round from the reviewers' own,
    so the published reviewer-pair tables list the pair as (reviewer_B, reviewer_A) and a recomputation as
    (reviewer_A, reviewer_B), with the same numbers."""
    return any(str(name).startswith(LOCAL_FILE) for name in recorded_args("analyze")["manual"])


def pair_order_free(rows: list[dict]) -> list[tuple]:
    """The rows of a reviewer table with each pair in name order (its *_a and *_b columns swapped with it), sorted."""
    canonical = []
    for row in rows:
        row = dict(row)
        if row.get("reviewer_a", "") > row.get("reviewer_b", ""):
            for key in [k for k in row if k.endswith("_a") and k[:-2] + "_b" in row]:
                row[key], row[key[:-2] + "_b"] = row[key[:-2] + "_b"], row[key]
        canonical.append(tuple(sorted(row.items())))
    return sorted(canonical)


def same_as_data_folder(label: str, files: tuple[str, ...], out: Path, what: str) -> None:
    """The files written to out against the data folder's. A file the data folder lacks is skipped with its name: the
    published data leave out the audit form, which shows Polyvore photos. With the published data's reviewer names
    (renamed_reviewers), a table that differs only in the order of the reviewers is equal."""
    held = [f for f in files if (AUDIT / f).is_file()]
    if len(held) < len(files):
        skip(f"{label}: not in the data folder, so not compared: {[f for f in files if f not in held]} "
             "(the published data leave out the form with the Polyvore photos)")
    different = [f for f in held if not (out / f).is_file() or (out / f).read_bytes() != (AUDIT / f).read_bytes()]
    reordered = [f for f in different if renamed_reviewers() and (out / f).is_file()
                 and pair_order_free(read_csv(out / f)) == pair_order_free(read_csv(AUDIT / f))]
    note = (f"; {len(reordered)} equal apart from the order of the renamed reviewers: {reordered}" if reordered
            else "")
    check(f"{label}: {len(held)} of {len(files)} files byte-identical to the data folder's ({what}){note}",
          not set(different) - set(reordered), str(sorted(set(different) - set(reordered))))


def test_formal(d: Path) -> Path:
    out = d / "human_audit"
    args = recorded_args("sample")
    extra = [*(["--translations", AUDIT / Path(args["translations"]).name] if args.get("translations") else []),
             *(["--criteria", AUDIT / Path(args["criteria"]).name] if args.get("criteria") else []),
             *(["--copy-images"] if args.get("copy_images") else []),
             *(["--show-stratum"] if args.get("show_stratum") else [])]
    proc = audit_step(SAMPLE, "sample", "--polyvore-root", POLYVORE, *extra, "--allow-unfrozen", data=d)
    check("formal sample: runs with the recorded arguments", proc.returncode == 0, proc.stderr[-300:])
    same_as_data_folder("formal sample", SAMPLE_FILES, out, "A35-A38 template, A42, form")
    if args.get("copy_images") and not (AUDIT / "images").is_dir():
        skip("formal sample: images/ is not in the data folder (the published data leave out the Polyvore photos)")
    elif args.get("copy_images"):
        mine = ({p.name: p.read_bytes() for p in (out / "images").iterdir()}
                if (out / "images").is_dir() else {})
        theirs = {p.name: p.read_bytes() for p in (AUDIT / "images").iterdir()}
        check(f"formal sample: images/ identical to the data folder's ({len(theirs)} files)", mine == theirs)
    archive = AUDIT / "A38_manual_archive"
    manual = [archive / stored_name(name) for name in recorded_args("analyze")["manual"]]
    proc = audit_step(ANALYZE, *(["--translations", AUDIT / Path(args["translations"]).name]
                                 if args.get("translations") else []), "--manual", *manual, data=d)
    check(f"formal answers: analyze runs on the {len(manual)} archived reviewer files", proc.returncode == 0,
          proc.stderr[-300:])
    same_as_data_folder("formal answers", ANALYSIS_FILES, out, "tables")
    strip = lambda rs: [{k: v for k, v in r.items() if k != "role"} for r in rs]  # noqa: E731
    order = pair_order_free if renamed_reviewers() else (lambda rs: rs)
    check("formal answers: the same-question table equal apart from its role text"
          + (" and the order of the renamed reviewers" if renamed_reviewers() else ""),
          (out / SAME_Q).is_file() and order(strip(read_csv(out / SAME_Q))) == order(strip(read_csv(AUDIT / SAME_Q))))
    tables = out / TABLES
    check("A39 = T30 and A40 = T31",
          (out / "A39_human_audit_30_model_human_score_metrics.csv").read_bytes()
          == (tables / "T30_human_audit30_model_human_score_metrics.csv").read_bytes()
          and (out / "A40_human_audit_30_item_disagreement.csv").read_bytes()
          == (tables / "T31_human_audit30_item_disagreement.csv").read_bytes())
    return out


def form_page_checks(out: Path, html: str, cases: list[dict], selection: list[str]) -> None:
    """The corrected form: YES, NO and NA, the 30 cases, the controls, the export, blinding and the images."""
    check("form: YES, NO and NA for every question",
          '${choice(key, "YES", answer)}${choice(key, "NO", answer)}${choice(key, "NA", answer)}' in html)
    check(f"form: the 30 cases of the data folder's sample, {n_questions()} template rows",
          sorted(c["set_id"] for c in cases) == sorted(selection)
          and (out / "A38_human_audit_30_manual_results_template.csv").read_bytes().replace(b"\r\n", b"\n").count(b"\n")
          == n_questions() + 1)
    check("form: radio buttons, nothing preselected, no checkbox",
          'type="radio"' in html and 'type="checkbox"' not in html
          and re.search(r"\schecked[\s>]", html.split("<script>")[0]) is None
          and 'answer === value ? "checked" : ""' in html)
    check("form: reviewer name empty and required",
          'id="reviewer" type="text" value=""' in html and "Enter the reviewer name before exporting." in html)
    export = html[html.index("function exportCsv()"):]
    check("form: export refused until every question is answered",
          export.index("firstIncomplete()") < export.index("const headers") and "if (first >= 0)" in export)
    check("form: no placeholder left; storage key tied to the sample",
          not re.findall(r"__[A-Z_]+__", html) and js_value(html, "storageKey").startswith("human_audit_30_"))
    check("form: blind by default (stratum hidden, not even in the page data; cases shuffled and numbered by their "
          "shown position)",
          js_value(html, "showStratum") is False and all(c["audit_stratum"] == "" for c in cases)
          and [c["sample_order"] for c in cases] == list(range(1, len(cases) + 1))
          and [c["set_id"] for c in cases] != selection)
    images = [i["image_src"] for c in cases for i in c["items"]]
    check("form: every item image and the judges' collage found from the form's folder",
          bool(images) and all((out / p).resolve().is_file() for p in images)
          and all(c["collage_src"] and (out / c["collage_src"]).resolve().is_file() for c in cases),
          f"{len(images)} images")


def shown_stratum_checks(d: Path, selection: list[str]) -> None:
    """sample with --show-stratum and --copy-images: the stratum shown, the images next to the form."""
    shown = TMP / "shown"
    proc = audit_step(SAMPLE, "sample", "--polyvore-root", POLYVORE, "--out-dir", shown, "--show-stratum",
                      "--copy-images", "--allow-unfrozen", data=d)
    html_s = (shown / "human_audit_30_form.html").read_text(encoding="utf-8") if proc.returncode == 0 else ""
    cases_s = js_value(html_s, "cases") if html_s else []
    check("--show-stratum: stratum shown, selection order",
          bool(html_s) and js_value(html_s, "showStratum") is True and [c["set_id"] for c in cases_s] == selection,
          proc.stderr[-300:])
    check("--copy-images: item images and collages next to the form",
          bool(cases_s) and all(i["image_src"].startswith("images/")
                                and (shown / i["image_src"]).is_file()
                                for c in cases_s for i in c["items"])
          and all((shown / c["collage_src"]).is_file() for c in cases_s))


def test_corrected_form(d: Path) -> None:
    out = TMP / "corrected"
    proc = audit_step(SAMPLE, "sample", "--polyvore-root", POLYVORE, "--out-dir", out, "--allow-unfrozen", data=d)
    check("form: sample runs", proc.returncode == 0, proc.stderr[-300:])
    if proc.returncode:
        return
    html = (out / "human_audit_30_form.html").read_text(encoding="utf-8")
    cases = js_value(html, "cases")
    man = json.loads((out / "manifest_human_audit_sample.json").read_text(encoding="utf-8"))
    check("sample manifest: seed, 30 IDs with their stratum, SHA-256 of code, form template and outputs",
          man.get("random_seed") == 42 and len(man.get("selected_cases", [])) == 30
          and {c["audit_stratum"] for c in man["selected_cases"]} == {"low", "high", "conflict"}
          and set(man.get("code_sha256", {})) == {"sample.py", "shared.py", "templates/form.html"}
          and set(man.get("outputs_sha256", {})) == {"A36_human_audit_30_selected_cases.csv",
                                                     "A37_human_audit_30_selected_cases.json",
                                                     "human_audit_30_form.html"})
    selection = [r["set_id"] for r in read_csv(AUDIT / "A36_human_audit_30_selected_cases.csv")]
    form_page_checks(out, html, cases, selection)
    shown_stratum_checks(d, selection)


def synthetic_answers(out: Path, reviewer: str) -> list[dict]:
    """Every question of the template answered: YES for two of three questions, NO for the third."""
    answers = []
    for i, r in enumerate(read_csv(out / "A38_human_audit_30_manual_results_template.csv")):
        yes = i % 3 != 0
        answers.append(dict(r, reviewer=reviewer, human_answer="YES" if yes else "NO",
                            human_answer_yes="1" if yes else "0"))
    return answers


def refused_answer_checks(d: Path, answers: list[dict], n: int) -> None:
    """analyze refuses answers with a question left out or left blank."""
    incomplete = answers_csv(TMP / "incomplete.csv", answers[:-1])
    proc = audit_step(ANALYZE, "--out-dir", TMP / "incomplete_out", "--manual", incomplete, data=d)
    blank = [dict(r) for r in answers]
    blank[5]["human_answer"], blank[5]["human_answer_yes"] = "", ""
    proc_blank = audit_step(ANALYZE, "--out-dir", TMP / "blank_out", "--manual",
                            answers_csv(TMP / "blank.csv", blank), data=d)
    check("analyze refuses an unanswered and a blank question",
          proc.returncode != 0 and f"1 of {n} questions unanswered" in proc.stderr
          and proc_blank.returncode != 0 and "no YES/NO/NA answer" in proc_blank.stderr,
          (proc.stderr + proc_blank.stderr)[-300:])


def second_reviewer(answers: list[dict]) -> list[dict]:
    """A second reviewer: the first reviewer's answers with about one in ten turned (random.Random(0))."""
    rng = random.Random(0)
    second = []
    for r in answers:
        r = dict(r, reviewer="reviewerB")
        if rng.random() < 0.1:
            r["human_answer"], r["human_answer_yes"] = ("NO", "0") if r["human_answer_yes"] == "1" else ("YES", "1")
        second.append(r)
    return second


def two_reviewer_checks(two: Path, answers: list[dict], second: list[dict], one_scores: list[dict]) -> None:
    """Two reviewers: the agreement rate and Cohen's kappa per checklist; the human score is their mean."""
    agreement = {r["checklist"]: r for r in read_csv(two / "human_audit_30_reviewer_agreement.csv")}
    ok = True
    for name in ("qwen", "gemma"):
        a = [float(r["human_answer_yes"]) for r in answers if r["checklist"] == name]
        b = [float(r["human_answer_yes"]) for r in second if r["checklist"] == name]
        po = sum(x == y for x, y in zip(a, b)) / len(a)
        pa, pb = sum(a) / len(a), sum(b) / len(b)
        pe = pa * pb + (1 - pa) * (1 - pb)
        ok &= (agreement[name]["agreement_rate"] == f"{po:.4f}"
               and agreement[name]["cohen_kappa"] == f"{(po - pe) / (1 - pe):.4f}")
    check("two reviewers: agreement rate and Cohen's kappa per checklist", ok, str(agreement)[:300])
    scores = {r["checklist"]: r for r in read_csv(two / TABLES / "T30_human_audit30_model_human_score_metrics.csv")}
    one = {r["checklist"]: r for r in one_scores}
    check("two reviewers: the human score averages the reviewers per question (model mean unchanged)",
          bool(one) and all(scores[n]["model_mean"] == one[n]["model_mean"]
                            and scores[n]["human_mean"] != one[n]["human_mean"] for n in ("qwen", "gemma")))


def question_agreement_checks(two: Path, answers: list[dict], second: list[dict], n: int) -> None:
    """Two reviewers per question: the agreement, kappa and Gwet's AC1; the median and range of the kappas."""
    items = read_csv(two / "human_audit_30_reviewer_agreement_items.csv")
    n_items = len({(r["checklist"], r["item_id"]) for r in answers})
    q = [r for r in items if r["checklist"] == "qwen"]
    ok = len(items) == n_items and all(r["n"] == "30" for r in items)
    for r in q[:3]:
        a = [float(x["human_answer_yes"]) for x in answers if x["checklist"] == "qwen" and x["item_id"] == r["item_id"]]
        b = [float(x["human_answer_yes"]) for x in second if x["checklist"] == "qwen" and x["item_id"] == r["item_id"]]
        po = sum(x == y for x, y in zip(a, b)) / len(a)
        qq = (sum(a) / len(a) + sum(b) / len(b)) / 2
        pe = 2 * qq * (1 - qq)
        ok &= r["agreement_rate"] == f"{po:.4f}" and (pe == 1 or r["gwet_ac1"] == f"{(po - pe) / (1 - pe):.4f}")
    kap = sorted(float(r["cohen_kappa"]) for r in q if r["cohen_kappa"] not in ("", "NA"))
    summary = {r["checklist"]: r for r in read_csv(two / "human_audit_30_reviewer_agreement.csv")}
    med = kap[len(kap) // 2] if len(kap) % 2 else (kap[len(kap) // 2 - 1] + kap[len(kap) // 2]) / 2
    ok &= (summary["qwen"]["item_kappa_min"] == f"{kap[0]:.4f}"
           and summary["qwen"]["item_kappa_max"] == f"{kap[-1]:.4f}"
           and summary["qwen"]["item_kappa_median"] == f"{med:.4f}" and summary["all"]["n"] == str(n)
           and summary["all"]["role"].startswith("supplement"))
    check("two reviewers: per-question agreement, kappa and Gwet's AC1; kappa median and range; pooled only as a "
          "supplement",
          ok, str(summary)[:300])


def undefined_kappa_check(answers: list[dict]) -> None:
    """A question both reviewers answered YES for every case: kappa undefined, noted, left out of the median."""
    from human_audit.analyze import reviewer_agreement
    ids = sorted({r["set_id"] for r in answers})
    cl = {"qwen": [{"id": "c1", "text": "q1", "weight": 1}, {"id": "c2", "text": "q2", "weight": 1}]}
    fake = [{"reviewer": rv, "set_id": sid, "checklist": "qwen", "item_id": it, "human_answer": ans,
             "human_answer_yes": "1" if ans == "YES" else "0"}
            for rv in ("A", "B") for k, sid in enumerate(ids) for it, ans in
            (("c1", "YES"), ("c2", "YES" if (k % 3 or rv == "A") else "NO"))]
    summ, its = reviewer_agreement(fake, ids, cl)
    c1 = [r for r in its if r["item_id"] == "c1"][0]
    check("a question answered YES by both reviewers for every case: kappa undefined and noted, left out of the median",
          c1["cohen_kappa"] == "NA" and c1["note"].startswith("kappa undefined")
          and [r for r in summ if r["checklist"] == "qwen"][0]["item_kappa_n"] == 1)


def answer_archive_checks(d: Path, two: Path, first: Path, second: list[dict]) -> None:
    """The reviewers' files archived read-only; a changed file of the same name is refused."""
    arch = two / "A38_manual_archive" / "reviewerB.csv"
    changed = [dict(r) for r in second]
    flipped = ("NO", "0") if changed[0]["human_answer_yes"] == "1" else ("YES", "1")
    changed[0]["human_answer"], changed[0]["human_answer_yes"] = flipped
    proc = audit_step(ANALYZE, "--out-dir", two, "--manual", first, answers_csv(TMP / "reviewerB.csv", changed), data=d)
    check("reviewers' files archived read-only; a changed file of the same name is refused",
          arch.is_file() and not os.access(arch, os.W_OK) and (two / "A38_manual_archive" / "SHA256SUMS").is_file()
          and proc.returncode != 0 and "different content" in proc.stderr, proc.stderr[-300:])


def na_two_reviewer_checks(d: Path, answers: list[dict], first: Path, one_scores: list[dict], n: int) -> None:
    """NA answers of a third reviewer beside the first: left out of the agreement, and of both sides of the
    same-question comparison."""
    na_keys = {(r["set_id"], r["checklist"], r["item_id"]) for r in answers[:n:n // 5]}  # 5 questions
    third = []
    for r in answers:
        r = dict(r, reviewer="reviewerC")
        if (r["set_id"], r["checklist"], r["item_id"]) in na_keys:
            r["human_answer"], r["human_answer_yes"] = "NA", ""
        third.append(r)
    na_out = TMP / "na_out"
    proc = audit_step(ANALYZE, "--out-dir", na_out, "--manual", first, answers_csv(TMP / "reviewerC.csv", third),
                      data=d)
    ok = proc.returncode == 0
    summ = {}
    if ok:
        na_rows = read_csv(na_out / "human_audit_30_na_summary.csv")
        summ = {r["checklist"]: r for r in read_csv(na_out / "human_audit_30_reviewer_agreement.csv")}
        na_scores = read_csv(na_out / TABLES / "T30_human_audit30_model_human_score_metrics.csv")
        matched = {r["checklist"]: r
                   for r in read_csv(na_out / "A39_na_matched_human_audit_30_model_human_score_metrics.csv")}
        ok = (len(na_rows) == 5 and summ["all"]["n_na_excluded"] == "5" and summ["all"]["n"] == str(n - 5)
              and summ["all"]["agreement_rate"] == "1.0000" and na_scores == one_scores
              and all(r["questions_without_human_answer"] == "0" for r in matched.values()))
    check("NA with two reviewers: accepted, listed, left out of the agreement; the other reviewer's answer is the "
          "human value (T30 as with one reviewer)", ok, proc.stderr[-300:])
    if proc.returncode == 0:
        same = {(r["reviewer"], r["checklist"]): r for r in read_csv(na_out / SAME_Q)}
        cases_c = read_csv(na_out / "A41_same_questions_by_reviewer_human_audit_30_sample_scores.csv")
        removed = sum(int(r["questions_removed_na"]) for r in cases_c if r["reviewer"] == "reviewerC")
        ok = (set(same) == {(rv, c) for rv in ("reviewerA", "reviewerC") for c in ("qwen", "gemma")}
              and all(r["not_comparable"] == "0" and r["n"] == "30" for r in same.values())
              and removed == 5
              and all(int(r["questions_removed_na"]) == 0 for r in cases_c if r["reviewer"] == "reviewerA")
              and summ["all"]["n_na_one_reviewer"] == "5" and summ["all"]["n_na_both"] == "0")
        check("same-question comparison per reviewer: NA removed from both sides; one-sided and two-sided NA counted",
              ok, str(list(same.values())[:1])[:300])


def na_one_reviewer_check(d: Path) -> None:
    """NA answers of one reviewer alone: the question leaves the human score and the NA-matched judge's score."""
    alone = TMP / "na_alone"
    proc = audit_step(ANALYZE, "--out-dir", alone, "--manual", TMP / "reviewerC.csv", data=d)
    matched = {r["checklist"]: r
               for r in read_csv(alone / "A39_na_matched_human_audit_30_model_human_score_metrics.csv")} \
        if proc.returncode == 0 else {}
    check("NA with one reviewer: the question leaves the human score, and the NA-matched table drops it from the "
          "judge's score too", bool(matched)
          and sum(int(r["questions_without_human_answer"]) for r in matched.values()) == 5
          and all(r["n"] == "30" for r in matched.values()), proc.stderr[-300:])


def test_answers(d: Path) -> None:
    out = TMP / "sample_out"
    proc = audit_step(SAMPLE, "sample", "--polyvore-root", POLYVORE, "--out-dir", out, "--allow-unfrozen", data=d)
    if proc.returncode:
        check("answers: sample for the synthetic answers runs", False, proc.stderr[-300:])
        return
    answers = synthetic_answers(out, "reviewerA")
    first = answers_csv(TMP / "reviewerA.csv", answers)
    for folder in ("incomplete_out", "blank_out", "one_out", "two_out", "na_out", "na_alone"):  # analyze reads A36
        shutil.copytree(out, TMP / folder)
    n = n_questions()
    refused_answer_checks(d, answers, n)
    proc = audit_step(ANALYZE, "--out-dir", TMP / "one_out", "--manual", first, data=d)
    check("one reviewer: analyze runs", proc.returncode == 0, proc.stderr[-300:])
    one_scores = (read_csv(TMP / "one_out" / TABLES / "T30_human_audit30_model_human_score_metrics.csv")
                  if proc.returncode == 0 else [])

    second = second_reviewer(answers)
    two = TMP / "two_out"
    proc = audit_step(ANALYZE, "--out-dir", two, "--manual", first, answers_csv(TMP / "reviewerB.csv", second), data=d)
    check(f"two reviewers: analyze runs and merges {2 * n:,} answers into A38",
          proc.returncode == 0 and len(read_csv(two / "A38_human_audit_30_manual_results.csv")) == 2 * n,
          proc.stderr[-300:])
    if proc.returncode:
        return
    two_reviewer_checks(two, answers, second, one_scores)
    question_agreement_checks(two, answers, second, n)
    undefined_kappa_check(answers)
    answer_archive_checks(d, two, first, second)
    na_two_reviewer_checks(d, answers, first, one_scores, n)
    na_one_reviewer_check(d)


BROWSER_SCRIPT = r"""<script>
(function () {
  const alerts = [];
  window.alert = (m) => alerts.push(String(m));
  window.confirm = () => true;
  let blobText = null, downloadName = null;
  const OrigBlob = window.Blob;
  window.Blob = function (parts, opts) { blobText = parts.join(""); return new OrigBlob(parts, opts); };
  URL.createObjectURL = () => "blob:test";
  URL.revokeObjectURL = () => {};
  HTMLAnchorElement.prototype.click = function () { downloadName = this.download; };
  const r = {};
  try {
    r.radios = document.querySelectorAll("input[type=radio]").length;
    r.checked = document.querySelectorAll("input[type=radio]:checked").length;
    r.reviewer = document.getElementById("reviewer").value;
    exportCsv(); r.noName = blobText;
    const rv = document.getElementById("reviewer"); rv.value = "tester A"; rv.dispatchEvent(new Event("input"));
    for (let i = 0; i < cases.length; i++) {
      currentIndex = i; renderCase();
      const yes = Array.from(document.querySelectorAll("input[type=radio][value=YES]"));
      yes.forEach((b, k) => { if (!(i === cases.length - 1 && k === yes.length - 1)) b.click(); });
    }
    currentIndex = 0; renderCase();
    exportCsv(); r.open = blobText; r.page = document.getElementById("pageIndex").textContent;
    const no = document.querySelectorAll("input[type=radio][value=NO]"); no[no.length - 1].click();
    const note = document.getElementById("caseNote"); note.value = 'note, with "quotes"'; note.dispatchEvent(new Event("input"));
    currentIndex = 0; renderCase();
    document.querySelectorAll("input[type=radio][value=NA]")[0].click();
    exportCsv();
    r.file = downloadName; r.rows = blobText ? blobText.split("\n").length : 0;
    r.no = blobText ? blobText.split("\n").filter(x => x.includes(",NO,0,")) : null; r.alerts = alerts;
    r.na = blobText ? blobText.split("\n").filter(x => x.includes(",NA,,")).length : null;
  } catch (err) { r.error = String(err && err.stack || err); }
  console.log("TEST-RESULT " + JSON.stringify(r));
})();
</script>
</body>"""


def test_form_in_browser() -> None:
    browser = os.environ.get("TORS_TEST_BROWSER", "")
    if not browser or not Path(browser).is_file():
        skip("corrected form in a browser: set TORS_TEST_BROWSER to a Chrome or Edge binary")
        return
    windows = browser.lower().endswith(".exe")
    if windows:  # WSL: the Windows browser needs a folder it can read and Windows paths
        temp = subprocess.run(["cmd.exe", "/c", "echo %TEMP%"], capture_output=True, text=True,
                              cwd="/mnt/c").stdout.strip()
        base = Path(subprocess.run(["wslpath", "-u", temp], capture_output=True, text=True).stdout.strip())
    else:
        base = TMP
    work = Path(tempfile.mkdtemp(prefix="tors_form_", dir=base))
    try:
        html = (TMP / "corrected" / "human_audit_30_form.html").read_text(encoding="utf-8")
        page = work / "form_test.html"
        page.write_text(html.replace("</body>", BROWSER_SCRIPT, 1), encoding="utf-8")

        def native(p: Path) -> str:
            if not windows:
                return str(p)
            return subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True).stdout.strip()
        url = "file:///" + native(page).replace("\\", "/").lstrip("/")
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-first-run", "--enable-logging", "--v=0",
                        f"--user-data-dir={native(work / 'profile')}", f"--print-to-pdf={native(work / 'out.pdf')}",
                        url],
                       capture_output=True, timeout=180, cwd=str(work))
        log = (work / "profile" / "chrome_debug.log").read_text(encoding="utf-8", errors="replace") \
            if (work / "profile" / "chrome_debug.log").is_file() else ""
        line = next((x for x in log.splitlines() if "TEST-RESULT " in x), "")
        try:  # Chrome logs the console text as it is: "TEST-RESULT {...}", source: ...
            r = json.loads(line.split("TEST-RESULT ", 1)[1].rsplit('", source:', 1)[0]) if line else {}
        except ValueError:
            r = {"unreadable": line[-300:]}
        check("browser: nothing selected at first, export refused without a name and with a question open",
              r.get("radios") == 3 * n_questions() // 30 and r.get("checked") == 0 and r.get("reviewer") == ""
              and r.get("noName") is None
              and r.get("open") is None and r.get("page") == "Page 30 / 30", str(r)[:300] or log[-300:])
        check("browser: complete answers exported (every question, file named after the reviewer, note escaped, NA "
              "with an empty 0/1 column)",
              r.get("rows") == n_questions() + 1 and r.get("file") == "A38_human_audit_30_manual_results_tester_A.csv"
              and len(r.get("no") or []) == 1 and r["no"][0].endswith(',NO,0,"note, with ""quotes"""')
              and r.get("na") == 1, str(r)[:300])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_data_source_analyses(d: Path) -> None:
    code = ("import json, sys; from pathlib import Path; sys.path.insert(0, sys.argv[2]);"
            "from analyses.secondary import human_audit_recompute as r; out = Path(sys.argv[1]);"
            "out.mkdir(parents=True, exist_ok=True);"
            "print(json.dumps(r.run_human(out), default=str))")
    proc = audit_step("-c", code, TMP / "rrt", SRC, data=d)
    result = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 else {}
    details = result.get("details", {})
    check("the analyses of this data folder: same selection, T30 and coverage as human_audit.py",
          result.get("status") == "exact" and details.get("sample_selection_exact") is True
          and (details.get("T30_comparison") or {}).get("same") is True
          and details.get("table_4_9_coverage_exact_against_audit_A42") is True, (proc.stderr or str(result))[-300:])


def main() -> int:
    os.environ.pop("TORS_DATA_DIR", None)  # the commands get the data folder from audit_step(..., data=...)
    ready = SOURCE is not None and (AUDIT / "manifest_human_audit_analyze.json").is_file() and POLYVORE is not None
    if not ready:
        skip("every check: set TORS_DATA_DIR to a data folder with judge/ and human_audit/, and record the "
              "Polyvore download (bash scripts/download.sh)")
    else:
        try:
            d = audit_inputs()
            test_freeze_guard(d)
            test_formal(d)
            test_corrected_form(d)
            test_answers(d)
            test_form_in_browser()
            test_data_source_analyses(d)
        finally:
            shutil.rmtree(TMP, ignore_errors=True)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
