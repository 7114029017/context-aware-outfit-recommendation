#!/usr/bin/env python3
"""Final summary of a completed full run, printed at the end of src/reporting/final_report.sh.

One screen in the order of the manuscript: the run (version, time, environment), the manuscript's tables computed by
the run (Tables 6 to 9 and the checks of Table 5), the seven result-consistency checks, the comparison with the
published run and the item report (ITEMS_STATUS.md). Every number is read from the run's outputs; nothing is
recomputed here. The text is also written to FINAL_SUMMARY.txt.

Usage:
    python src/reporting/build_final_summary.py --run-root RUN [--out-dir DIR]

--out-dir (default: the run folder) is the folder of the analyses: their supplementary/ and extensions/ folders,
ITEMS_STATUS.json and published_run_comparison.json are read there and FINAL_SUMMARY.txt is written there.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from reporting.result_checks import r_checks  # noqa: E402
from common.io import read_csv, read_json, read_text  # noqa: E402
from common import run_layout  # noqa: E402
from common.cli import display_width, pad  # noqa: E402
from common.stats import format_signed  # noqa: E402
from common import paths  # noqa: E402

WIDTH = 96
TWO_TOWER_ROWS = (("cp_test_auc", "CP Test AUC"), ("cp_test_fitb_acc", "CP FITB Accuracy"), ("recall@10", "Recall@10"),
                  ("recall@30", "Recall@30"), ("recall@50", "Recall@50"), ("mean_rank", "Mean rank (lower)"),
                  ("median_rank", "Median rank (lower)"))


# ---------------------------------------------------------------- text layout


def grid(headers: list[str], body: list[list[str]], right_from: int = 1) -> list[str]:
    """A plain table; columns from right_from on are right-aligned."""
    cols = [max(display_width(str(r[i])) for r in [headers, *body]) for i in range(len(headers))]
    # noqa: E731
    line = lambda r: "  " + "  ".join(pad(str(c), cols[i], i >= right_from) for i, c in enumerate(r)).rstrip()
    return [line(headers), "  " + "  ".join("-" * c for c in cols), *[line(r) for r in body]]


def section(title: str) -> list[str]:
    return ["", "-" * WIDTH, " " + title, "-" * WIDTH]


# ---------------------------------------------------------------- run identity
def identity(lay: run_layout.Layout, out_dir: Path) -> dict:
    info = {"run": lay.run_id}
    run = lay.root
    info.update(status=run_layout.run_status(run),
                start=read_text(run / run_layout.STARTED_UTC, missing="").strip(),
                finish=read_text(run / run_layout.FINISHED_UTC, missing="").strip(),
                commit=read_text(run / run_layout.GIT_COMMIT, missing="").strip(),
                source=read_text(run / run_layout.GIT_REMOTE, missing="").strip())
    tag = paths.git("describe", "--tags", "--exact-match", info["commit"]).strip() if info["commit"] else ""
    info["tag"] = tag
    stamp = lambda s: datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)  # noqa: E731
    hms = lambda sec: f"{int(sec // 3600)}:{int(sec % 3600 // 60):02d}:{int(sec % 60):02d}"  # noqa: E731
    try:
        start, finish = stamp(info["start"]), stamp(info["finish"])
        info["train"] = hms((finish - start).total_seconds())
        a0 = read_text(run_layout.logs_dir(out_dir) / run_layout.ANALYSES_STARTED_UTC, missing="").strip()
        a1 = read_text(run_layout.logs_dir(out_dir) / run_layout.ANALYSES_FINISHED_UTC, missing="").strip()
        if a0 and a1:
            a0, a1 = stamp(a0), stamp(a1)
            info["analyses"] = hms((a1 - a0).total_seconds())
            if (a0 - finish).total_seconds() < 3600:  # the analyses followed the training (level3_full_rebuild.sh)
                info["total"] = hms((a1 - start).total_seconds())
    except ValueError:
        pass
    env = read_json(run_layout.environment_dir(run) / run_layout.ENVIRONMENT_VALIDATION, missing={})
    rt, pk = env.get("torch_runtime", {}), env.get("packages", {})
    torch_v = (pk["torch"].get("installed_version", "?") if isinstance(pk.get("torch"), dict)
               else pk.get("torch", "?"))
    gpu = ", ".join(d.get("name", "?") for d in rt.get("devices", [])) or "?"
    cudnn = rt.get("cudnn_version")
    cudnn = f"{cudnn // 10000}.{cudnn % 10000 // 100}.{cudnn % 100}" if isinstance(cudnn, int) else "?"
    info["env"] = (f"{gpu} | Python {str(env.get('python', '?')).split()[0]} | PyTorch {torch_v} | "
                   f"CUDA {rt.get('torch_cuda_version', '?')} | cuDNN {cudnn}")
    return info


# ---------------------------------------------------------------- the manuscript's tables
def table6_section(lay: run_layout.Layout) -> list[str]:
    stats = {r["metric"]: r for r in read_csv(lay.paths["stats"] / run_layout.MAIN_PAIRED_BH_8METRICS, missing=[])}
    keys = {"AUC": "cp_auc", "FITB Acc": "cp_fitb", "Recall@1": "or_r1", "Recall@3": "or_r3", "Recall@5": "or_r5",
            "Recall@10": "or_r10", "Recall@30": "or_r30", "Recall@50": "or_r50"}
    body, sig = [], 0
    for r in [r for name in (run_layout.TABLE_4_11_CP_MAIN, run_layout.TABLE_4_12_OR_MAIN)
              for r in read_csv(lay.paths["stats"] / name, missing=[])]:
        s = stats[keys[r["Metric"]]]
        sig += s["significant_bh_0_05"] == "True"
        body.append([("CP" if r["Task"] == "CP" else "CIR"), r["Metric"].replace("FITB Acc", "FITB Accuracy"),
                     r["Original (mean±std)"], r["Context-aware (mean±std)"], r["Δ"],
                     r["95% CI of Δ"].replace("+", ""), f"{float(s['bh_adjusted_p_8_main']):.6f}", r["Cohen’s dz"]])
    up = sum(1 for b in body if not b[4].startswith("-"))
    return [*section("表 6  主實驗：Hybrid Attention，原始文字 vs 情境描述（5 個 seed；BH 校正 8 項）"),
            *grid(["Task", "Metric", "Original text", "Context-aware", "Diff", "95% CI", "BH p", "dz"], body, 2),
            f"  → {up}/8 項平均改善；{sig}/8 項 BH 校正後顯著"
            + ("" if sig == 8 else "（未顯著：" + "、".join(b[1] for b, k in zip(body, keys.values())
                                                           if stats[k]["significant_bh_0_05"] != "True") + "）")]


def table7_section(lay: run_layout.Layout) -> list[str]:
    a = {r["Metric"]: r for r in read_csv(lay.paths["ablation"] / run_layout.CP_ORIGINAL_VS_CONTEXT, missing=[])
         + read_csv(lay.paths["ablation"] / run_layout.CIR_ORIGINAL_VS_CONTEXT, missing=[])}
    b = {r["Metric"]: r for r in read_csv(lay.paths["ablation"] / run_layout.CP_FACTOR_REMOVAL, missing=[])
         + read_csv(lay.paths["ablation"] / run_layout.CIR_FACTOR_REMOVAL, missing=[])}
    order = ["AUC", "FITB Acc", "Recall@10", "Recall@30", "Recall@50"]
    neg = lambda d: format_signed(-float(d))  # noqa: E731  (the factor-removal tables store No-X minus Full)
    main = [[m.replace("FITB Acc", "FITB"), a[m]["Original (mean±std)"], a[m]["Context-aware (mean±std)"],
             b[m]["No-style (mean±std)"], a[m]["Δ"], neg(b[m]["Δ_style"])] for m in order]
    drop = [[m.replace("FITB Acc", "FITB"), neg(b[m]["Δ_weather"]), neg(b[m]["Δ_occasion"]), neg(b[m]["Δ_style"])]
            for m in order]
    # the run's own counts of the fair subset
    manifest = read_json(lay.fair_manifest, missing={})
    audit = read_json(lay.fair_audit, missing={})
    outfits = manifest.get("candidate_unique_ids")
    queries = (audit.get("observed_preserved_evaluator_semantics") or {}).get("evaluable_questions")
    scope = "、".join([f"{outfits:,} 套" if isinstance(outfits, int) else "套數未記錄",
                      f"{queries:,} 題" if isinstance(queries, int) else "題數未記錄"])
    return [*section(f"表 7  公平子集與 Style 消融（{scope}，5 個 seed）"),
            *grid(["Metric", "Original", "Full", "No-S", "Full-Original", "Full-No-S"], main),
            "", "  拿掉各因素後的下降（Full 減去拿掉該因素；正值代表這個因素有幫助）",
            *grid(["Metric", "Weather", "Occasion", "Style"], drop)]


def table8_section(lay: run_layout.Layout, ext: dict) -> list[str]:
    head = section("表 8  Two-Tower：10 個模型（原始文字、情境描述各 5 個 seed）")
    f = lay.extension("two_tower") / run_layout.TABLE8_TWO_TOWER
    if not f.is_file():
        return [*head, f"  沒有結果（two_tower：{ext.get('two_tower', 'not run')}）"]
    r = {x["metric"]: x for x in read_csv(f, missing=[])}
    body = [[label, r[k]["original_mean_sd"], r[k]["context_aware_mean_sd"], r[k]["mean_difference"],
             r[k]["paired_95_ci"]] for k, label in TWO_TOWER_ROWS if k in r]
    return [*head, *grid(["Metric", "Original text", "Context-aware", "Diff", "95% CI"], body)]


def table9_section(lay: run_layout.Layout, ext: dict) -> list[str]:
    head = section("表 9  反事實情境敏感度：24 組，本 run 的 5 個 Context 模型")
    f = lay.extension("counterfactual") / run_layout.TABLE9_SEEDS_MEAN_SD
    if not f.is_file():
        return [*head, f"  沒有結果（counterfactual：{ext.get('counterfactual', 'not run')}）"]
    def mean_sd_text(v: str, sign: bool = False) -> str:
        m, sd = (float(x) for x in v.split(" ± "))
        return f"{m:+.1f} ± {sd:.1f}" if sign else f"{m:.1f} ± {sd:.1f}"
    body = [[r["scope"], r["n"], mean_sd_text(r["mean_rank_before"]), mean_sd_text(r["mean_rank_after"]),
             mean_sd_text(r["mean_rank_change"], True),
             r["top1_changed_share"], r["top5_jaccard"]] for r in read_csv(f, missing=[])]
    return [*head, *grid(["Scope", "n", "Mean rank before", "after", "Mean ΔRank", "Top-1 changed", "Top-5 Jaccard"],
                         body)]


def table5_section(lay: run_layout.Layout) -> list[str]:
    out = section("表 5  資料品質檢查（重點數字）")
    proxy = {r["variable"]: r
             for r in read_csv(lay.supplementary("paper_value_checks") / run_layout.TABLE5_PROXY_VALUES, missing=[])}
    if proxy:
        c, m, t = proxy.get("CLO", {}), proxy.get("MET", {}), proxy.get("temperature reference (°C)", {})
        out.append(f"  {pad('代理值', 14)}CLO 中位數 {c.get('median')}（Q1-Q3 {c.get('q1')}-{c.get('q3')}）；MET 中位數 "
                   f"{m.get('median')}；溫度參考值中位數 {t.get('median')} °C")
    s = read_text(lay.ext / "text_length" / "summary.md", missing="")
    r1 = re.search(r"vs ΔHit@10 \(pair means over seeds\) \| ([0-9.]+)", s)
    r2 = re.search(r"vs rank improvement \| ([0-9.]+)", s)
    n = re.search(r"within five tokens \(abs difference <= 5\) \| (\d+)", s)
    d = re.search(r"ΔHit@10 within five tokens \(Full − Original\) \| ([-+0-9.]+)", s)
    if r1 and r2 and n and d:
        out.append(f"  {pad('文字長度', 14)}r = {float(r1.group(1)):.3f}（ΔHit@10）、{float(r2.group(1)):.3f}（名次）；長度相近 "
                   f"{int(n.group(1)):,} 對 ΔHit@10 {format_signed(float(d.group(1)))}")
    clue = {r["metric"]: r["percent_first_occurrence"]
            for r in read_csv(lay.supplementary("paper_value_checks") / run_layout.TABLE5_TARGET_CLUES, missing=[])}
    if clue:
        out.append(f"  {pad('目標線索', 14)}細類別 {clue.get('generated_fine_category_lexical_match')}%、任一類別 "
                   f"{clue.get('generated_any_category_lexical_match')}%、詞組 "
                   f"{clue.get('generated_target_item_distinctive_bigram_overlap')}%；用詞重疊 "
                   f"{clue.get('generated_target_item_distinctive_token_overlap')}%（原始文字 "
                   f"{clue.get('original_target_item_distinctive_token_overlap')}%）")
    judge_audit = lay.supplementary("judge_audit_analyses")
    ties = read_csv(judge_audit / run_layout.BOTTOM_P_TIE_ORDERS, missing=[])
    if ties:
        t = ties[0]
        out.append(f"  {pad('Judge 一致性', 14)}最低 5% 重疊 {t['intersection_set_id_order']} 筆（同分依套裝編號排序；"
                   f"同分可能的範圍 {t['smallest_over_tie_orders']}-{t['largest_over_tie_orders']}）")
    pr = {r["judge"]: r
          for r in read_csv(lay.paths["secondary"] / run_layout.SECONDARY_JUDGE / run_layout.PROMPT_ROBUSTNESS_SUMMARY,
                            missing=[])
          if r["variant"] == "P0-R2"}
    if pr:
        def mad(judge: str) -> str:  # empty when no repeat of the judge was parsed (judge_robustness.py)
            value = (pr.get(judge) or {}).get("mean_abs_diff", "")
            return f"{float(value):.4f}" if str(value).strip() not in ("", "None") else "無"
        out.append(f"  {pad('Prompt 穩健性', 14)}P0-R2 平均絕對差 Judge A {mad('Qwen3-VL')}、Judge B {mad('Gemma-3')}")
    audit = {r["checklist"]: r
             for r in read_csv(judge_audit / run_layout.AUDIT_SCORE_METRICS, missing=[])}
    if audit:
        out.append(f"  {pad('人工稽核', 14)}30 筆；MAE Judge A {audit['qwen']['mae']}、Judge B {audit['gemma']['mae']}")
    return out


# ---------------------------------------------------------------- conclusions, comparison, items
def conclusions(lay: run_layout.Layout, out_dir: Path) -> tuple[list[str], str]:
    out = section("結論與比對")
    for c in r_checks(lay.root):
        out.append(f"  {c['id']}  {c['status']}  {c['claim']}")
    comp = read_json(out_dir / run_layout.PUBLISHED_RUN_COMPARISON_JSON, missing={})
    verdict = comp.get("verdict", "NOT FOUND")
    line = re.search(r"^判定：.*$", read_text(out_dir / run_layout.PUBLISHED_RUN_COMPARISON_TXT, missing=""), re.M)
    reference = (comp.get("reference_run") or {}).get("run_id", "")  # none for the published run itself
    out.append(f"  與已發布的 run{' ' + reference if reference else ''} 比對：{line.group(0)[3:] if line else verdict}")
    diffs = [(f"{m.get('metric', '?')}（{m.get('condition', '?')}）", float(m["abs_diff"]))
             for m in comp.get("main_means", []) if isinstance(m, dict) and "abs_diff" in m]
    if verdict not in ("IDENTICAL", "NOT FOUND") and diffs:
        name, d = max(diffs, key=lambda x: x[1])
        out.append(f"  主實驗平均值與已發布的 run 的最大差異：{name} {d:.4f}（容許 {comp.get('tolerance', 0.005)}）")
    return out, verdict


def items_section(out_dir: Path) -> tuple[list[str], dict]:
    data = read_json(out_dir / run_layout.ITEMS_STATUS_JSON, missing={})
    counts = data.get("counts", {})
    out = section(f"各項輸出的檢查（依據見 ITEMS_STATUS.md）：{data.get('verdict', 'NOT FOUND')}")
    out.append("  " + "、".join(f"{s} {counts[s]}" for s in run_layout.STATES if counts.get(s)))
    out += [f"    ！{it['item']}（{it['state']}）：{it['evidence']}" for it in data.get("items", [])
            if it["state"] in ("SKIPPED", "MISSING", "FAIL")]
    return out, data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, required=True, help="a completed full run folder")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    lay = run_layout.Layout(args.run_root, args.out_dir)
    out_dir = (args.out_dir or lay.root).resolve()
    info = identity(lay, out_dir)
    ext = run_layout.extension_status(lay)

    version = info.get("tag") or ""
    version = (version + "，" if version else "") + f"commit {info.get('commit', '?')[:12]}"
    timing = f"訓練 {info.get('start')} → {info.get('finish')}（{info.get('train', '?')}）"
    if info.get("analyses"):
        timing += f"；之後的分析 {info['analyses']}" + (f"；合計 {info['total']}" if info.get("total") else "")
    lines = ["=" * WIDTH, f" TORS 論文重現 — 最終結果　{info['run']}", "=" * WIDTH,
             f"  狀態    {info.get('status')}（{sum(1 for _, s in lay.units if s.startswith('passed'))}/35 組訓練完成）",
             f"  版本    {version}", f"  來源    {info.get('source')}", f"  時間    {timing}", f"  環境    {info.get('env')}"]
    lines += (table6_section(lay) + table7_section(lay) + table8_section(lay, ext) + table9_section(lay, ext)
              + table5_section(lay))
    concl, verdict = conclusions(lay, out_dir)
    item_lines, data = items_section(out_dir)
    lines += concl + item_lines
    files = [(run_layout.ITEMS_STATUS_MD, "各項輸出的檢查"), (run_layout.PUBLISHED_RUN_COMPARISON_TXT, "與已發布的 run 的逐項比對"),
             (f"{run_layout.RESULTS_REPORT}/", "第四章各表的證據與比較"), (run_layout.INDEX, "所有輸出的索引"),
             (f"{run_layout.LOGS}/", "每個步驟的完整紀錄"),
             (run_layout.FINAL_SUMMARY, "本摘要")]
    lines += [*section("詳細資料（run 資料夾）"), *[f"  {pad(a, 31)}{b}" for a, b in files]]
    bad = [s for s in ("MISSING", "FAIL") if data.get("counts", {}).get(s)]
    ok = info.get("status") == "PASSED" and bool(data) and not bad and verdict != "NOT CONSISTENT"
    detail = (f"{info.get('status')}；各項輸出 {data.get('verdict', '?')}；與已發布的 run 比對 {verdict}；"
              "主結果與 legacy 兩組 run 的驗收見 scripts/tools/acceptance_report.py")
    lines += ["", "=" * WIDTH, f" 結果：{'完整' if ok else '不完整'}（{detail}）", "=" * WIDTH]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / run_layout.FINAL_SUMMARY).write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines.append(f" summary saved to {out_dir / run_layout.FINAL_SUMMARY}")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
