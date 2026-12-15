"""The seven result-consistency checks R01-R07 of a run, by the rules of the acceptance criteria.

The rules are section 3 of results/frozen/acceptance_criteria.md: each check restates a conclusion of the thesis and is
judged from the run's own statistics (statistics/main_paired_bh_8metrics.csv) and fair-subset ablation
(ablation/summary/condition_means.csv, unit_metrics.csv). Used by
scripts/tools/acceptance_report.py, compare_with_published_run.py, build_items_status.py and build_final_summary.py.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common.io import read_csv  # noqa: E402
from common import run_layout  # noqa: E402
from common.units import MAIN_METRICS, REPORTED_CIR_METRICS, REPORTED_METRICS  # noqa: E402

METRIC_LABELS = {"cp_auc": "CP AUC", "cp_fitb": "CP FITB", "or_r1": "CIR Recall@1",
                 "or_r3": "CIR Recall@3", "or_r5": "CIR Recall@5",
                 "or_r10": "CIR Recall@10", "or_r30": "CIR Recall@30", "or_r50": "CIR Recall@50"}
FAIR_METRIC_LABELS = {"auc": "AUC", "fitb_acc": "FITB", "recall_at_10": "R@10",
                      "recall_at_30": "R@30", "recall_at_50": "R@50"}
FACTORS = {"no_weather": "Weather", "no_occasion": "Occasion", "no_style": "Style"}


def stats(run: Path) -> dict:
    """The paired tests of the eight main metrics, by metric."""
    return {r["metric"]: r for r in read_csv(run_layout.statistics_dir(run) / run_layout.MAIN_PAIRED_BH_8METRICS)}


def fair(run: Path):
    """The fair-subset means {(variant, metric key): mean} and the per-seed values {(variant, seed): {key: value}}."""
    summary = run_layout.ablation_summary(run)
    summ = {(r["variant"], r["metric_key"]): float(r["mean"]) for r in read_csv(summary / run_layout.CONDITION_MEANS)}
    seeds = {}
    for r in read_csv(summary / run_layout.UNIT_METRICS):
        seeds[(r["variant"], int(r["seed"]))] = {k: float(v) for k, v in r.items() if k not in ("variant", "seed")}
    return summ, seeds


def main_checks(d: dict, bh: dict) -> list[dict]:
    """R01-R04, from the Context minus Original difference d and its BH-adjusted p-value bh of each main metric."""
    out = []
    n_pos = sum(d[m] > 0 for m in MAIN_METRICS)
    out.append({"id": "R01", "claim": "八項主要指標的平均值全部改善",
                "status": "成立" if n_pos == 8 else "部分成立" if n_pos >= 5 else "不成立",
                "detail": f"{n_pos}/8 項改善"})
    n_sig = sum(d[m] > 0 and bh[m] < 0.05 for m in MAIN_METRICS)
    out.append({"id": "R02", "claim": "八項中七項經 BH 校正後顯著",
                "status": "成立" if n_sig >= 7 else "部分成立" if n_sig >= 5 else "不成立",
                "detail": f"{n_sig}/8 項顯著改善" + ("（比前版多一項）" if n_sig == 8 else "") + "；未顯著："
                + ("、".join(METRIC_LABELS[m] for m in MAIN_METRICS if not (d[m] > 0 and bh[m] < 0.05)) or "無")})
    r1 = ("符合前版" if d["or_r1"] > 0 and bh["or_r1"] >= 0.05 else "方向一致，顯著性不同" if d["or_r1"] > 0 else "未改善")
    out.append({"id": "R03", "claim": "Recall@1 有平均改善但未達校正後顯著", "status": r1,
                "detail": f"Δ {d['or_r1']:+.4f}，BH p = {bh['or_r1']:.3g}"})
    out.append({"id": "R04", "claim": "Recall@3 仍達校正後顯著",
                "status": "成立" if d["or_r3"] > 0 and bh["or_r3"] < 0.05 else "部分成立" if d["or_r3"] > 0 else "不成立",
                "detail": f"Δ {d['or_r3']:+.4f}，BH p = {bh['or_r3']:.3g}"})
    return out


def style_check(delta, seeds: dict, seed_ids: list) -> dict:
    """R05, from delta(factor, metric) (removal minus full condition, means over the seeds) and the values of each
    seed."""
    tops, per_seed = [], []
    for k in REPORTED_METRICS:
        dw, do, ds = delta("no_weather", k), delta("no_occasion", k), delta("no_style", k)
        tops.append(ds < 0 and abs(ds) > max(abs(dw), abs(do)))
        n_seed_top = 0
        for sd in seed_ids:
            sd_d = {f: seeds[(f, sd)][k] - seeds[("context", sd)][k] for f in FACTORS}
            n_seed_top += (sd_d["no_style"] < 0
                           and abs(sd_d["no_style"]) > max(abs(sd_d["no_weather"]), abs(sd_d["no_occasion"])))
        per_seed.append(f"{FAIR_METRIC_LABELS[k]} {n_seed_top}/{len(seed_ids)}")
    nt = sum(tops)
    return {"id": "R05", "claim": "Style 是 CP 與 OR 中最大且最穩定的貢獻因素",
            "status": "成立" if nt == 5 else "部分成立" if nt >= 3 else "不成立",
            "detail": f"5 個指標中 Style 居首 {nt} 個；各 seed 中 Style 居首的次數：" + "、".join(per_seed)}


def factor_checks(delta, seeds: dict, seed_ids: list) -> list[dict]:
    """R06 and R07, from delta(factor, metric) and the values of each seed."""
    out = []
    smaller = all(max(abs(delta("no_weather", k)), abs(delta("no_occasion", k))) < abs(delta("no_style", k))
                  for k in REPORTED_CIR_METRICS)
    mixed = []
    for f in ("no_weather", "no_occasion"):
        for k in REPORTED_CIR_METRICS:
            diffs = [seeds[(f, sd)][k] - seeds[("context", sd)][k] for sd in seed_ids]
            if any(x > 0 for x in diffs) and any(x < 0 for x in diffs):
                mixed.append(f"{FACTORS[f]} {FAIR_METRIC_LABELS[k]}")
    n_ok = int(smaller) + int(bool(mixed))
    out.append({"id": "R06", "claim": "Weather 與 Occasion 的 OR 效果較小，且對 seed 敏感",
                "status": "成立" if n_ok == 2 else "部分成立" if n_ok == 1 else "不成立",
                "detail": f"(a) 效果小於 Style：{'是' if smaller else '否'}；(b) 各 seed "
                          f"方向有變化：{'、'.join(mixed) if mixed else '無'}"})
    exc = []
    for f in ("no_weather", "no_occasion"):
        for k in REPORTED_CIR_METRICS:
            eff = [seeds[("context", sd)][k] - seeds[(f, sd)][k] for sd in seed_ids]  # positive = the factor helps
            if not all(e > 0 for e in eff):
                exc.append(f"{FACTORS[f]} {FAIR_METRIC_LABELS[k]}（{sum(e > 0 for e in eff)}/{len(eff)} seed 正向）")
    out.append({"id": "R07", "claim": "不得寫成 Weather 與 Occasion 在所有 OR 指標皆有穩定正貢獻",
                "status": "成立" if exc else "不成立", "detail": "例外：" + ("；".join(exc) if exc else "無（全部指標、全部 seed 都正向）")})
    return out


def r_checks(run: Path) -> list[dict]:
    """R01-R07: id, the thesis's statement (claim), status and detail."""
    s = stats(run)
    d = {m: float(s[m]["delta_mean"]) for m in MAIN_METRICS}
    bh = {m: float(s[m]["bh_adjusted_p_8_main"]) for m in MAIN_METRICS}
    summ, seeds = fair(run)
    seed_ids = sorted({k[1] for k in seeds})
    # noqa: E731  (removal minus full: negative = the factor helps)
    delta = lambda f, k: summ[(f, k)] - summ[("context", k)]
    return [*main_checks(d, bh), style_check(delta, seeds, seed_ids), *factor_checks(delta, seeds, seed_ids)]
