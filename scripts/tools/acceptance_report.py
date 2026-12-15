#!/usr/bin/env python3
"""Two-layer acceptance of the main run and the legacy run, following the frozen criteria
(results/frozen/acceptance_criteria.md; its SHA-256 is recorded in results/frozen/human_audit_freeze_20261118.json).

Layer 1 (execution and data integrity) is pass/fail. Layer 2 (result consistency) reports every item; a difference
from the thesis is reported, it is not a failure of the reproduction. R01-R07 use the rules of section 3 of the
criteria (src/reporting/result_checks.py). Every number is read from the runs' output files. Two parts of the criteria
compare with the thesis author's data and results, which are not part of this repository (item 1-5: the pipeline on
the thesis author's data; item 2-4: the fair-subset means); they are listed as private-archive checks and not counted.

Usage:
    python scripts/tools/acceptance_report.py --run-root runs/full_20261025T021859Z \\
        --legacy-run-root runs/full_20261018T110611Z \\
        --reviewer-labels NAME_A=reviewer_A,NAME_B=reviewer_B --out-dir results
The data folder (items 1-1, 1-2 and the human audit) is TORS_DATA_DIR, else runs/dataprep_v1_clofix.
Run it after scripts/refresh_after_judging.sh has refreshed both runs (their Chapter 4 evidence table is
RUN/results_report; item 1-4 of the frozen criteria names its earlier folder name chapter4/, and the report says
so). Paths in the report are relative to the repository; with --reviewer-labels the reviewers' names (as typed in the
form, also in the file names of the answer archive) are replaced.
Writes acceptance_report.json and acceptance_report.md to --out-dir. Exit 1 if layer 1 does not pass or a layer-2
item has no result.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import judge_paths  # noqa: E402
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from reporting.result_checks import FACTORS, FAIR_METRIC_LABELS, METRIC_LABELS, fair, r_checks, stats  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_csv, relative_path, sha256, write_json  # noqa: E402
from common.units import MAIN_METRICS, MAIN_VARIANTS, REPORTED_METRICS  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

CRITERIA = paths.FROZEN / "acceptance_criteria.md"
RUNS_PART = f"{paths.RUNS.name}/"  # a data folder recorded on another machine is compared from runs/ on
FREEZE = paths.FROZEN / "human_audit_freeze_20261118.json"
CRITERIA_KEY = "reproduction/docs/acceptance_criteria.md"  # the criteria's entry in the freeze record
PRIVATE = "private_archive"  # a check that needs the thesis author's data and results; listed, not counted
REPORT = "acceptance_report"  # the report in --out-dir: REPORT.json and REPORT.md


# ------------------------------------------------------------------ layer 1
def data_folder(value: str) -> Path:
    """The folder named in RUN/data_source.txt: absolute (level3_full_rebuild.sh) or relative to the repository (a
    published run)."""
    p = Path(value)
    return p if p.is_absolute() else paths.REPO_ROOT / p


def place(path: Path) -> str:
    """Where a data folder lies without the machine-specific part: from runs/ on, else its name."""
    s = path.as_posix()
    i = s.rfind(RUNS_PART)
    return s[i:] if i >= 0 else path.name


def same_data(value: str, data: Path) -> bool:
    p = data_folder(value)
    if p.exists():  # the folder is on this machine: it must be the same folder
        return p.resolve() == data.resolve()
    a, b = place(p), place(data.resolve())  # recorded on another machine: the same place, or the same folder name
    return a == b if a.startswith(RUNS_PART) and b.startswith(RUNS_PART) else p.name == data.resolve().name


def frozen_data_check(data: Path, published_data: bool) -> tuple[bool, str]:
    """Item 1-2: the data freeze is unchanged, and the descriptions, temperatures, judge scores and factor split hold
    each of the 35,140 outfits once; the verdict and the evidence."""
    # --published-data: the published data has no collages, MET list or CLO tables; the check names what it left out
    proc = subprocess.run([sys.executable, str(paths.REPO_ROOT / "src" / "dataprep" / "data_freeze.py"), "check"]
                          + (["--published-data"] if published_data else []), capture_output=True, text=True,
                          env={**os.environ, "TORS_DATA_DIR": str(data.resolve())})
    counts, dup = {}, []
    for split in ("train", "valid", "test"):
        d = json.loads((data / paths.DESCRIBE_FOLDER / f"descriptions_{split}.json").read_text(encoding="utf-8"))
        ids = list(d.keys()) if isinstance(d, dict) else [str(x.get("set_id")) for x in d]
        t = json.loads((data / paths.TEMPERATURE_FOLDER / f"{split}{paths.TEMPERATURE_SUFFIX}")
                       .read_text(encoding="utf-8"))
        tids = [str(x["set_id"]) for x in (t if isinstance(t, list) else t.values())]
        counts[split] = (len(ids), len(set(ids)), len(tids), set(ids) == set(tids))
        dup += [split] if len(ids) != len(set(ids)) else []
    total = sum(c[1] for c in counts.values())
    judge = {}
    for j, folder in judge_paths.FOLDERS.items():
        f = data / paths.JUDGE_FOLDER / folder / f"{judge_paths.scores_stem(j)}.jsonl"
        jid = [str(json.loads(l)["id"]) for l in open(f, encoding="utf-8") if l.strip()]
        judge[j] = (len(jid), len(set(jid)))
    wos = [json.loads(l) for l in open(data / paths.WOS_FOLDER / paths.WOS_FILE, encoding="utf-8") if l.strip()]
    wid = {str(w.get("set_id") or w.get("id")) for w in wos}
    ok2 = (proc.returncode == 0 and "unchanged" in proc.stdout and total == 35140 and not dup
           and all(c[3] for c in counts.values()) and all(v == (35140, 35140) for v in judge.values())
           and len(wid) == 35140)
    evidence = (proc.stdout.strip().splitlines()[-1] + "; "
                + "; ".join(f"{k} {c[1]} 套（溫度檔一致 {c[3]}）" for k, c in counts.items())
                + f"; 合計 {total}；評分 Qwen {judge['qwen'][1]}、Gemma {judge['gemma'][1]}；三因子拆分 {len(wid)}")
    return ok2, evidence


def training_units_check(run: Path, legacy: Path) -> tuple[bool, str]:
    """Item 1-3: both runs PASSED with their 35 training units; the verdict and the evidence."""
    st_ok = []
    for r in (run, legacy):
        status = (r / run_layout.RUN_STATUS).read_text(encoding="utf-8").strip()
        units = re.search(r"(\d+)/(\d+) 組訓練完成", (r / run_layout.FINAL_SUMMARY).read_text(encoding="utf-8"))
        st_ok.append((r.name, status, units.group(0) if units else "?"))
    passed = all(s == "PASSED" and u.startswith("35/35") for _, s, u in st_ok)
    return passed, "; ".join(f"{n}: {s}（{u}）" for n, s, u in st_ok)


def rebuilt_tables_check(run: Path, legacy: Path) -> tuple[bool, str]:
    """Item 1-4: the evidence table of each run validates (rows, arithmetic, input SHA-256) and its human audit is
    recomputed exactly; the verdict and the evidence."""
    val = []
    for r in (run, legacy):
        check = paths.REPO_ROOT / "src" / "reporting" / "check_results_report.py"
        p = subprocess.run([sys.executable, str(check), "--run-root", str(r)], capture_output=True, text=True)
        mtx = json.loads((run_layout.secondary_dir(r) / run_layout.SECONDARY_MATRIX_JSON)
                         .read_text(encoding="utf-8"))
        mods = mtx.get("modules") or mtx.get("results") or []
        mods = mods if isinstance(mods, list) else [dict(module=k, **v) for k, v in mods.items()]
        ha = next((m.get("status") for m in mods if m.get("module") == run_layout.SECONDARY_HUMAN_AUDIT), None)
        val.append((r.name, p.returncode == 0, (p.stdout.strip().splitlines() or ["?"])[-1][:80], ha))
    passed = all(v[1] and v[3] == "exact" for v in val)
    return passed, ("; ".join(f"{n}: 驗證 {'通過' if ok else '未通過'}，人工稽核 {ha}" for n, ok, _, ha in val)
                    + f"（凍結標準 1-4 寫的 chapter4/ 現在是 {run_layout.RESULTS_REPORT}/）")


def layer1(run: Path, legacy: Path, data: Path, published_data: bool = False) -> list[dict]:
    out = []

    def item(no, what, ok, evidence):
        out.append({"no": no, "check": what, "pass": ok if ok == PRIVATE else bool(ok), "evidence": evidence})

    srcs = {r.name: (r / run_layout.DATA_SOURCE).read_text(encoding="utf-8").strip() for r in (run, legacy)}
    item("1-1", "資料版本：兩組 run 都用凍結的正式資料", all(same_data(v, data) for v in srcs.values()),
         "; ".join(f"{k}: {place(data_folder(v))}" for k, v in srcs.items()))

    item("1-2", "雜湊與 ID：凍結檔案未改動；35,140 套的 ID、split 與數量一致，沒有重複或缺漏",
         *frozen_data_check(data, published_data))
    item("1-3", "訓練單元：兩組各 35 個訓練單元完成", *training_units_check(run, legacy))
    item("1-4", "表格可由程式重建：第四章報告驗證通過（列數、計算、輸入檔 SHA-256），人工稽核的第二層重算一致",
         *rebuilt_tables_check(run, legacy))
    item("1-5", "流程可執行：用碩論作者的資料執行時與當時的正式 run 逐位元相同", PRIVATE,
         "需要碩論 2025 年的資料與結果，不在本 repository；只在私人封存核對，不計入")
    return out


# ------------------------------------------------------------------ layer 2
def main_effect_rows(r: Path) -> list[dict]:
    """Item 2-1 of one run: the Context-Original difference of each main metric, its p-values and direction."""
    s = stats(r)
    return [{"metric": METRIC_LABELS[m], "delta": float(s[m]["delta_mean"]),
             "p": float(s[m]["p_value"]), "bh_p": float(s[m]["bh_adjusted_p_8_main"]),
             "direction": "改善" if float(s[m]["delta_mean"]) > 0 else "未改善",
             "significant_bh": float(s[m]["bh_adjusted_p_8_main"]) < 0.05} for m in MAIN_METRICS]


def factor_removal_rows(r: Path) -> list[dict]:
    """Item 2-3 of one run: for each factor, the change of every reported fair-subset metric when it is removed."""
    summ, _ = fair(r)
    return [{"factor": FACTORS[f],
             **{FAIR_METRIC_LABELS[k]: summ[(f, k)] - summ[("context", k)] for k in REPORTED_METRICS}}
            for f in FACTORS]


def thesis_mean_rows(r: Path) -> dict:
    """Item 2-4 of one run: each main condition mean against the thesis's printed mean (the fair subset needs the
    private archive)."""
    main_means = [{"metric": x["metric"], "condition": x["condition"], "thesis": float(x["paper_mean"]),
                   "run": float(x["reproduced_mean"]),
                   "abs_diff": abs(float(x["reproduced_mean"]) - float(x["paper_mean"]))}
                  for x in read_csv(run_layout.main_summary(r) / run_layout.MAIN_REPRODUCTION_SUMMARY)
                  if x["condition"] in MAIN_VARIANTS]
    return {"main_means": main_means,
            "main_max_abs_diff": max(x["abs_diff"] for x in main_means),
            "fair_subset_means": PRIVATE}


def temperature_scope_rows(r: Path) -> list[dict]:
    """Item 2-5 of one run: each temperature-sensitivity comparison on all outfits and on those in range."""
    comp = read_csv(run_layout.analysis_dir(r, run_layout.EXTENSIONS, "temperature_sensitivity")
                    / run_layout.COMPARISONS)
    sens = []
    for c in sorted({x["comparison"] for x in comp}):
        for m in sorted({x["metric"] for x in comp if x["comparison"] == c}):
            a = next(x for x in comp if x["comparison"] == c and x["metric"] == m and x["scope"] == "all")
            b = next(x for x in comp if x["comparison"] == c and x["metric"] == m and x["scope"] == "in_range")
            sens.append({"comparison": c, "metric": m, "delta_all": float(a["delta_mean"]),
                         "delta_in_range": float(b["delta_mean"]),
                         "same_direction": (float(a["delta_mean"]) > 0) == (float(b["delta_mean"]) > 0),
                         "sig_all": a["significant_bh_0_05"] == "True",
                         "sig_in_range": b["significant_bh_0_05"] == "True"})
    return sens


def human_audit_section(data: Path, labels: dict) -> dict:
    """Item 2-6: the reviewers' agreement, the same questions by reviewer and the manual archive's SHA-256, with the
    reviewers' names replaced by labels."""
    H = data / paths.HUMAN_AUDIT_FOLDER
    ag = {x["checklist"]: x for x in read_csv(H / paths.AUDIT_REVIEWER_AGREEMENT)}
    same = read_csv(H / "A39_same_questions_by_reviewer_human_audit_30_model_human_score_metrics.csv")

    def lab(text: str) -> str:
        for name, label in labels.items():
            text = text.replace(name, label)
        return text
    same = [{**x, "reviewer": lab(x["reviewer"])} for x in same]
    agree = {k: {kk: (lab(vv) if kk in ("reviewer_a", "reviewer_b") else vv) for kk, vv in ag[c].items()}
             for k, c in (("agreement_all", "all"), ("agreement_qwen", "qwen"), ("agreement_gemma", "gemma"))}
    archive = (H / "A38_manual_archive" / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    return {**agree, "same_questions": same,
            "archive_sha256": [lab(x) for x in archive],
            "outputs": relative_path(H, paths.REPO_ROOT, resolve=True)}


def manuscript_case_rows(cm: list[dict], fair_ids: set[str]) -> list[dict]:
    """The three cases of the manuscript's figures A1-A3: whether each is in the fair subset and whether the
    direction its caption states holds in the five-seed mean ranks (cm: the case-figure manifest)."""
    cases = []
    for fig, case, sid, thesis in (("A1", "purse", "224499261", "Full 明顯優於 Original（前版：21 → 1）"),
                                   ("A2", "dress", "94771580",
                                    "Full 優於 Original，拿掉 Style 大幅變差（前版：12、No-Style 55、Full 5）"),
                                   ("A3", "sunglasses", "200099867", "失敗案例：Full 比 Original 差（前版：47 → 500）")):
        rk = {x["condition"].split(" ")[0]: float(x["five_seed_mean_rank"]) for x in cm if x["figure"] == fig}
        if sid not in fair_ids or not rk:
            cases.append({"figure": fig, "case": case, "in_fair_subset": False, "decision": "不在新版公平子集：可放補充資料並標明是歷史個案",
                          "thesis": thesis})
            continue
        if fig == "A1":
            holds = rk["Full"] < rk["Original"]
        elif fig == "A2":
            holds = rk["Full"] < rk["Original"] and rk["No-Style"] > rk["Full"]
        else:
            holds = rk["Full"] > rk["Original"]
        cases.append({"figure": fig, "case": case, "in_fair_subset": True, "five_seed_mean_rank": rk, "thesis": thesis,
                      "direction_holds": holds, "decision": "留在正文，圖說的數字改成新結果" if holds else "結果與原圖說相反：不沿用原來的圖說"})
    return cases


def color_case_row(col: list[dict], fair_ids: set[str]) -> dict:
    """The gray-dress case of Figure 4-14 (col: the color-case manifest): whether the color shift its caption describes
    still shows in the shown seed."""
    shown = [x for x in col if x["shown_seed"] == "yes"]
    o = next(x for x in shown if x["condition"] == "Original")
    f_ = next(x for x in shown if x["condition"] == "Full")
    gray_o, gray_f = o["top5_dominant_colors"].count("gray"), f_["top5_dominant_colors"].count("gray")
    return {"figure": "4-14", "case": "gray dress (color shift)", "in_fair_subset": "174710752" in fair_ids,
            "thesis": "Original 前五名全黑；Full 時灰色單品排到前面；目標排名 27 → 36",
            "shown_seed": {"original_rank": o["rank"], "full_rank": f_["rank"], "gray_in_top5_original": gray_o,
                           "gray_in_top5_full": gray_f},
            "direction_holds": (holds := gray_o == 0 and gray_f > gray_o and int(f_["rank"]) > int(o["rank"])),
            "decision": (f"現象仍在（Original 前五名沒有灰色，Full 有 {gray_f} 件；目標排名變差），但灰色單品比前版少，圖說的數字需依新結果改寫"
                         if holds else "新結果與原圖說的現象不同：不沿用原來的圖說")}


def layer2(run: Path, legacy: Path, data: Path, labels: dict) -> dict:
    res = {}
    for r in (run, legacy):
        res.setdefault("2-1", {})[r.name] = main_effect_rows(r)
        res.setdefault("2-2", {})[r.name] = r_checks(r)
        res.setdefault("2-3", {})[r.name] = factor_removal_rows(r)
        res.setdefault("2-4", {})[r.name] = thesis_mean_rows(r)
        res.setdefault("2-5", {})[r.name] = temperature_scope_rows(r)
    res["2-6"] = human_audit_section(data, labels)
    fair_ids = {x["set_id"] for x in read_csv(run_layout.ablation_dir(run) / run_layout.FAIR_SUBSET_OR_QUERY_IDS)}
    figures_dir = run_layout.analysis_dir(run, run_layout.EXTENSIONS, "case_figures")
    cases = manuscript_case_rows(read_csv(figures_dir / run_layout.CASE_FIGURES_MANIFEST), fair_ids)
    cases.append(color_case_row(read_csv(figures_dir / run_layout.COLOR_CASE_FIGURE_MANIFEST), fair_ids))
    res["2-7"] = cases
    return res


def to_md(l1, l2, run, legacy, verdict) -> str:
    L = [f"# 驗收報告（{verdict['date']}）", "",
         f"依凍結的 `results/frozen/acceptance_criteria.md`（SHA-256 `{verdict['criteria_sha256'][:16]}…`）產生；程式 "
         "`scripts/tools/acceptance_report.py`，數字都由 run 的輸出檔讀取。第二層是報告用的判定規則：和前版論文不同，不等於流程沒有重現。"
         "需要碩論 2025 年資料與結果的部分（1-5、2-4 的公平子集）不在本 repository，只在私人封存核對，不計入。", "",
         f"**最終結果：{verdict['final']}**（第一層 {verdict['layer1']}；第二層 {verdict['layer2']}）", "",
         f"正文主要結果：`{run.name}`（修正困難負例）；對照：`{legacy.name}`（照原樣）。", "",
         "## 第一層：執行與資料完整性", "", "| # | 檢查 | 結果 | 依據 |", "|---|---|---|---|"]
    L += [f"| {x['no']} | {x['check']} | {'只在私人封存（不計入）' if x['pass'] == PRIVATE else 'PASS' if x['pass'] else 'FAIL'} "
          f"| {x['evidence']} |" for x in l1]
    L += ["", "## 第二層：結果一致性", "", "### 2-1 八項主要指標（正文：修正版）", "", "| 指標 | Δ | p | BH p | 方向 | BH 顯著 |",
          "|---|---|---|---|---|---|"]
    L += [f"| {x['metric']} | {x['delta']:+.4f} | {x['p']:.3g} | {x['bh_p']:.3g} | {x['direction']} | "
          f"{'是' if x['significant_bh'] else '否'} |"
          for x in l2["2-1"][run.name]]
    L += ["", "### 2-2 七項結果一致性檢查", "", f"| 檢查 | 前版論文的敘述 | 修正版（主要） | 照原樣（對照） |", "|---|---|---|---|"]
    for a, b in zip(l2["2-2"][run.name], l2["2-2"][legacy.name]):
        L.append(f"| {a['id']} | {a['claim']} | **{a['status']}**：{a['detail']} | {b['status']}：{b['detail']} |")
    L += ["", "### 2-3 三個因素的效果（拿掉該因素減去完整描述；負值＝該因素有幫助；修正版）", "",
          "| 因素 | " + " | ".join(FAIR_METRIC_LABELS[k] for k in REPORTED_METRICS) + " |", "|---" * 6 + "|"]
    L += [f"| {x['factor']} | " + " | ".join(f"{x[FAIR_METRIC_LABELS[k]]:+.4f}" for k in REPORTED_METRICS) + " |"
          for x in l2["2-3"][run.name]]
    d4 = l2["2-4"][run.name]
    L += ["", "### 2-4 與 2025 年結果的差異（0.005 只作差異描述）", "",
          f"主實驗 16 個平均值與碩論表 4-11、4-12 印出的平均值最大差 {d4['main_max_abs_diff']:.4f}。公平子集的 25 個平均值："
          "碩論的數值不在本 repository，只在私人封存比對，不計入。", "",
          "| 指標 | 條件 | 碩論 | 這次 | 差 |", "|---|---|---|---|---|"]
    L += [f"| {x['metric']} | {x['condition']} | {x['thesis']:.4f} | {x['run']:.4f} | {x['abs_diff']:.4f} |"
          for x in d4["main_means"]]
    sens = l2["2-5"][run.name]
    L += ["", "### 2-5 敏感度：全部資料與排除公式適用範圍外資料", "",
          f"{sum(x['same_direction'] for x in sens)}/{len(sens)} 個比較方向相同；顯著性改變的："
          + ("、".join(f"{x['comparison']} {x['metric']}" for x in sens if x['sig_all'] != x['sig_in_range']) or "無")
          + "。", "",
          "| 比較 | 指標 | Δ（全部） | Δ（排除範圍外） | 方向相同 |", "|---|---|---|---|---|"]
    L += [f"| {x['comparison']} | {x['metric']} | {x['delta_all']:+.4f} | {x['delta_in_range']:+.4f} | "
          f"{'是' if x['same_direction'] else '否'} |" for x in sens]
    h = l2["2-6"]
    L += ["", "### 2-6 人工稽核", "",
          f"兩人一致率 {float(h['agreement_all']['agreement_rate']):.1%}、kappa "
          f"{float(h['agreement_all']['cohen_kappa']):.2f}、AC1 {float(h['agreement_all']['gwet_ac1']):.2f}（Qwen kappa "
          f"{float(h['agreement_qwen']['cohen_kappa']):.2f}、Gemma "
          f"{float(h['agreement_gemma']['cohen_kappa']):.2f}）。正文的同題比較：", "",
          "| 判斷者 | 檢核表 | 人的平均 | 模型平均 | Pearson |", "|---|---|---|---|---|"]
    L += [f"| {x['reviewer']} | {x['checklist']} | {float(x['human_mean']):.2f} | {float(x['model_mean']):.2f} | "
          f"{float(x['pearson']):.2f} |" for x in h["same_questions"]]
    L += ["", "原始答案封存（SHA-256）：" + "；".join(h["archive_sha256"]) + f"。人工稽核的全部輸出在 `{h['outputs']}/`。", "",
          "### 2-7 個案範例（驗收標準第五節）", "", "| 圖 | 個案 | 在新版公平子集 | 前版的敘述 | 新結果 | 依第五節的處理 |", "|---|---|---|---|---|---|"]
    for c in l2["2-7"]:
        if "five_seed_mean_rank" in c:
            new = "；".join(f"{k} {v:.1f}" for k, v in c["five_seed_mean_rank"].items()) + "（五個 seed 平均排名）"
        elif "shown_seed" in c:
            s = c["shown_seed"]
            new = (f"Original 前五名灰色 {s['gray_in_top5_original']} 件、Full {s['gray_in_top5_full']} 件；"
                   f"目標排名 {s['original_rank']} → {s['full_rank']}")
        else:
            new = "—"
        L.append(f"| {c['figure']} | {c['case']} | {'是' if c['in_fair_subset'] else '否'} | {c['thesis']} | {new} | "
                 f"{c['decision']} |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--legacy-run-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True, help=f"the folder for {REPORT}.json and {REPORT}.md")
    ap.add_argument("--reviewer-labels", default="",
                    help="e.g. NAME_A=reviewer_A,NAME_B=reviewer_B (NAME as typed in the form)")
    ap.add_argument("--published-data", action="store_true",
                    help="item 1-2 on the published data folder: data_freeze.py check --published-data (it has no "
                         "collage images, MET list or CLO tables)")
    a = ap.parse_args()
    labels = dict(x.split("=", 1) for x in a.reviewer_labels.split(",") if "=" in x)
    frozen_sha = json.loads(FREEZE.read_text(encoding="utf-8"))["sha256"][CRITERIA_KEY]["sha256"]
    if sha256(CRITERIA) != frozen_sha:
        stop(STEP, "acceptance_criteria.md differs from the frozen version")
    data = paths.data_dir() or paths.FORMAL_DATA
    l1 = layer1(a.run_root, a.legacy_run_root, data, a.published_data)
    l2 = layer2(a.run_root, a.legacy_run_root, data, labels)
    reported = all(l2.get(k) for k in ("2-1", "2-2", "2-3", "2-4", "2-5", "2-6", "2-7"))
    import datetime
    verdict = {"date": datetime.date.today().isoformat(), "criteria_sha256": frozen_sha,
               "layer1": "PASS" if all(x["pass"] for x in l1 if x["pass"] != PRIVATE) else "FAIL",
               "private_archive_checks": [x["no"] for x in l1 if x["pass"] == PRIVATE] + ["2-4 (fair subset)"],
               "layer2": "全部項目已報告" if reported else "有項目沒有結果"}
    verdict["final"] = "PASS" if verdict["layer1"] == "PASS" and reported else "FAIL"
    out = a.out_dir / REPORT
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), {"verdict": verdict, "layer1": l1, "layer2": l2}, indent=1, default=str)
    out.with_suffix(".md").write_text(to_md(l1, l2, a.run_root, a.legacy_run_root, verdict), encoding="utf-8")
    print(f"[ACCEPTANCE] {verdict['final']} (layer 1 {verdict['layer1']}; layer 2 {verdict['layer2']}) -> "
          f"{relative_path(out, paths.REPO_ROOT, resolve=True)}.md")
    return 0 if verdict["final"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
