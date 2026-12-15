#!/usr/bin/env python3
"""Text-swap evaluation of a run's main models (GPU).

Each seed's Original and Context models are evaluated with both outfit texts, the original titles
(encoded_outfitUrlTitle_en_fashionClip.pkl) and the context-aware descriptions
(encoded_NewoutfitUrlTitle_en_fashionClip.pkl): four combinations per seed. The step runs the evaluators of the main
evaluation, evaluate_cp.py and evaluate_cir.py, in the same working copy as src/training/evaluate_main_unit.py
(standardized decoder, feature and data links), with --outfit-feat-name set to either text. A matching-text
combination reproduces the main evaluation; a swapped one gives the model's results with the other text.

--run-root RUN evaluates RUN/main/{original,context}_seed<k>: the two swapped combinations of every seed and, as a
check of the setup, the matching-text combinations of --check-seeds (default 1), which must equal the run's stored
results_cp.csv and results_cir.csv. --subset-ids FILE restricts the evaluation to a set of outfits (plumbing test on
the CPU); such a run is never compared with stored results.

Usage:
    python src/analyses/extensions/text_swap.py --run-root RUN [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from analyses.shared import same_data_source, run_location, start_reevaluation

from common import model_copy  # noqa: E402
from common import run_layout  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_csv, sha256, write_csv, write_json, write_lines  # noqa: E402
from common.units import CIR_METRICS, CP_METRICS, MAIN_VARIANTS, SEEDS_TEXT, ALL_METRICS, VARIANTS  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

TEXTS = {"original": "encoded_outfitUrlTitle_en_fashionClip.pkl",
         "context": paths.CONTEXT_FEATURES}
HEADER = ["seed", "model", "text", "matching_text", *ALL_METRICS, "equal_to_stored"]
COMBINATIONS = [(m, t) for m in MAIN_VARIANTS for t in MAIN_VARIANTS]  # (model, text)


def evaluate(src: Path, work: Path, logs: Path, seed: int, model: str, text: str, cp_ckpt: Path,
             cir_ckpt: Path, subset_ids: Path | None = None) -> dict:
    """evaluate_cp.py and evaluate_cir.py for one model with one text; returns the eight metrics."""
    variant = VARIANTS[model][0]
    exp = work / f"experiments_{model}_seed{seed}_{text}_text"
    model_copy.link_checkpoints(exp, variant, seed, {"cp": cp_ckpt, "cir": cir_ckpt}, subset=bool(subset_ids))
    common = ["--seed", str(seed), "--exp-root", str(exp), "--variant", variant, "--outfit-feat-name", TEXTS[text]]
    if subset_ids:
        common += ["--subset-ids-path", str(subset_ids)]
    name = f"{model}_model_seed{seed}_{text}_text"
    print(f"[TEXT SWAP] {name}", flush=True)
    model_copy.stream([sys.executable, "evaluate_cp.py", *common], src, logs / f"{name}_cp.log", echo=False)
    model_copy.stream([sys.executable, "evaluate_cir.py", *common, "--run-tag", "text_swap"], src,
                      logs / f"{name}_cir.log", echo=False)
    cp = read_csv(model_copy.results_file(exp, "cp"))
    cir = read_csv(model_copy.results_file(exp, "cir"))
    if len(cp) != 1 or len(cir) != 1:
        stop(STEP, f"{name}: expected one result row per task", 1)
    return {**{k: cp[0][k] for k in CP_METRICS}, **{k: cir[0][k] for k in CIR_METRICS}}


def stored(run_root: Path, model: str, seed: int) -> dict:
    folder = run_layout.unit_dir(run_root, model, seed) / run_layout.EVALUATION
    cp, cir = read_csv(folder / run_layout.RESULTS_CP), read_csv(folder / run_layout.RESULTS_CIR)
    return {**{k: cp[0][k] for k in CP_METRICS}, **{k: cir[0][k] for k in CIR_METRICS}}


def run_checkpoints(run_root: Path, model: str, seed: int) -> tuple[Path, Path]:
    unit = run_layout.unit_dir(run_root, model, seed)
    manifest = json.loads((unit / run_layout.FULL_TRAIN_MANIFEST).read_text(encoding="utf-8"))
    cp, cir = unit / run_layout.CP_BEST_CKPT, unit / run_layout.CIR_BEST_CKPT
    same_data_source(manifest, unit)
    if (manifest.get("status") != "passed" or sha256(cp) != manifest.get("cp_checkpoint_sha256")
            or sha256(cir) != manifest.get("cir_checkpoint_sha256")):
        stop(STEP, f"{unit.name}: not a passed unit or a checkpoint SHA-256 differs")
    return cp, cir


def evaluation_plan(seeds: list[int], check_seeds: set[int]) -> list[tuple[int, str, str]]:
    """(seed, model, text) of every combination to evaluate: the swapped texts of every seed, and the matching texts
    of the check seeds."""
    plan = []
    for seed in seeds:
        for model in MAIN_VARIANTS:
            for text in MAIN_VARIANTS:
                if text != model or seed in check_seeds:
                    plan.append((seed, model, text))
    return plan


def evaluate_plan(run_root: Path, polyvore: Path, plan: list[tuple[int, str, str]], out: Path, eval_device: str,
                  subset_ids: Path | None) -> tuple[list[list], dict]:
    """Every combination of the plan in one temporary working copy, with text_swap_results.csv written after each;
    returns the rows and the checkpoints of each unit."""
    logs = out / run_layout.LOGS
    logs.mkdir(parents=True, exist_ok=True)
    rows, models = [], {}
    with model_copy.temporary_copy("text_swap_", polyvore, training=False, cpu=eval_device == "cpu") as work:
        for seed, model, text in plan:
            cp, cir = run_checkpoints(run_root, model, seed)
            models[run_layout.unit_name(model, seed)] = {"cp": cp, "cir": cir}
            values = evaluate(work.src, work.folder, logs, seed, model, text, cp, cir, subset_ids)
            same = ""
            if text == model and not subset_ids:
                same = "yes" if values == stored(run_root, model, seed) else "NO"
            rows.append([seed, model, text, "yes" if text == model else "no", *[values[k] for k in ALL_METRICS], same])
            write_csv(out / "text_swap_results.csv", HEADER, rows)  # written after every combination
    return rows, models


def swap_values(rows: list[list], model: str, text: str, metric: str) -> list[float]:
    """The values of a metric over the seeds for one model and text."""
    return [float(r[HEADER.index(metric)]) for r in rows if r[1] == model and r[2] == text]


def add_stored_rows(rows: list[list], run_root: Path, seeds: list[int]) -> None:
    """Adds the run's stored results as the matching-text rows that were not evaluated again, and sorts the rows."""
    for seed in seeds:
        for model in MAIN_VARIANTS:
            if not any(r[0] == seed and r[1] == model and r[2] == model for r in rows):
                s = stored(run_root, model, seed)
                rows.append([seed, model, model, "yes", *[s[k] for k in ALL_METRICS], "stored"])
    rows.sort(key=lambda r: (r[0], r[1] != "original", r[2] != "original"))


def swap_summary(rows: list[list]) -> list[list]:
    """The rows of text_swap_summary.csv: mean and SD over the seeds per model, text and metric."""
    summary = []
    for m, t in COMBINATIONS:
        for metric in ALL_METRICS:
            v = swap_values(rows, m, t, metric)
            if v:
                summary.append([m, t, metric, len(v), f"{mean(v):.6f}", f"{stdev(v):.6f}" if len(v) > 1 else ""])
    return summary


def swap_lines(rows: list[list], run_root: Path, seeds: list[int], eval_device: str, subset_ids: Path | None
               ) -> list[str]:
    """The lines of summary.md: the setup check, the results of every model and text, and the effect of the text."""
    label = f"run `{run_root.name}`"
    lines = ["# Text-swap evaluation", "",
             f"Models of {label}, seeds {', '.join(map(str, seeds))}; device {eval_device}. Each model is "
             "evaluated with the original titles and with the context-aware descriptions; the evaluators and the "
             "working copy are those of the full run's main evaluation.", ""]
    if subset_ids:
        lines += [f"Plumbing test on the outfits listed in `{subset_ids.name}`; not comparable with stored results.",
                  ""]
    else:
        checks = [r for r in rows if r[-1] in ("yes", "NO")]
        lines += [f"Setup check: the matching-text combinations evaluated again ({len(checks)}) equal the run's "
                  f"stored results: {'yes' if checks and all(r[-1] == 'yes' for r in checks) else 'NO'}. The other "
                  "matching-text rows are the stored results.", ""]
    lines += ["| Model | Text | AUC | FITB | R@1 | R@10 | R@30 | R@50 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m, t in COMBINATIONS:
        cells = []
        for metric in ("auc", "fitb_acc", "recall_at_1", "recall_at_10", "recall_at_30", "recall_at_50"):
            v = swap_values(rows, m, t, metric)
            cells.append(f"{mean(v):.4f} ± {stdev(v):.4f}" if len(v) > 1 else (f"{v[0]:.4f}" if v else ""))
        lines.append(f"| {m.capitalize()} | {t} | " + " | ".join(cells) + " |")
    lines += ["", "Mean over the seeds ± SD. Effect of the text for each model (context-aware minus original text, "
                  "mean over seeds; seeds with a positive difference):", "",
              "| Model | AUC | FITB | R@10 | R@30 | R@50 |", "|---|---:|---:|---:|---:|---:|"]
    for m in MAIN_VARIANTS:
        cells = []
        for metric in ("auc", "fitb_acc", "recall_at_10", "recall_at_30", "recall_at_50"):
            a, b = swap_values(rows, m, "original", metric), swap_values(rows, m, "context", metric)
            if len(a) == len(b) and a:
                d = [y - x for x, y in zip(a, b)]
                cells.append(f"{mean(d):+.4f} ({sum(1 for x in d if x > 0)}/{len(d)})")
            else:
                cells.append("")
        lines.append(f"| {m.capitalize()} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += ["Files: `text_swap_results.csv` (one row per seed, model and text), `text_swap_summary.csv`, "
              "`logs/` (evaluator logs, not committed).", ""]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, required=True, help="completed full run folder with the checkpoints")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <run>/extensions/text_swap")
    parser.add_argument("--polyvore-root", default=None)
    parser.add_argument("--seeds", default=SEEDS_TEXT)
    parser.add_argument("--check-seeds", default="1",
                        help="seeds whose matching-text combinations are evaluated again")
    parser.add_argument("--eval-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--subset-ids", type=Path, default=None, help="plumbing test only: a file of set IDs")
    args = parser.parse_args()
    paths.require_data_dir("the text-swap evaluation")

    torch, run_root, out, polyvore = start_reevaluation("text_swap", args.eval_device, args.run_root, args.out_dir,
                                                        args.polyvore_root)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    check_seeds = {int(s) for s in args.check_seeds.split(",") if s.strip()}
    plan = evaluation_plan(seeds, check_seeds)
    started = time.time()
    rows, models = evaluate_plan(run_root, polyvore, plan, out, args.eval_device, args.subset_ids)
    if not args.subset_ids:  # the matching-text values of every seed are the run's stored results
        add_stored_rows(rows, run_root, seeds)
        write_csv(out / "text_swap_results.csv", HEADER, rows)
    write_csv(out / "text_swap_summary.csv", ["model", "text", "metric", "n_seeds", "mean", "std"], swap_summary(rows))
    lines = swap_lines(rows, run_root, seeds, args.eval_device, args.subset_ids)
    write_lines(out / "summary.md", lines)
    write_json(out / "manifest.json", {
        "run": run_root.name, "device": args.eval_device, "seeds": seeds,
        "status": "check_only" if args.subset_ids or args.eval_device == "cpu" else "complete",
        "subset_ids": str(args.subset_ids) if args.subset_ids else None,
        "evaluated": [{"seed": s, "model": m, "text": t} for s, m, t in plan], "seconds": round(time.time() - started),
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if args.eval_device == "cuda" else None,
        "texts": TEXTS, "checkpoints": {k: {t: {"path": run_location(p, run_root), "sha256": sha256(p)}
                                            for t, p in v.items()} for k, v in models.items()}}, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
