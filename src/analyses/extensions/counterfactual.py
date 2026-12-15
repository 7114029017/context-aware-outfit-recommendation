#!/usr/bin/env python3
"""Counterfactual context sensitivity (manuscript Tables 4 and 9) with a run's own models.

The 24 counterfactual pairs are drawn by the sampling rule of src/analyses/extensions/counterfactual_pairs.py
(build_pairs) from the W/O/S annotation of the data folder (TORS_DATA_DIR) and the run's seed-1 per-query file of the
context-aware model (extension step text_length: main_cir_per_query/ next to --out-dir), and written to
<out>/pairs.csv; --pairs uses a given file. For each pair the Context CIR model ranks the target item among 3,000
candidates of its fine-grained category (the evaluator's pool rule) under three conditions:

- context_aware: the stored context-aware text feature, as in the manuscript;
- counterfactual: the counterfactual description encoded with FashionCLIP (patrickjohncyh/fashion-clip at a pinned
  revision);
- context_aware_live: the context-aware description encoded with the same encoder, a symmetric control.

Table 9 is the mean rank change (counterfactual minus context_aware), the share of pairs whose top-1 item changes and
the mean top-5 Jaccard, overall and by factor; it is also given against context_aware_live.

Models: --run-root RUN uses RUN/main/context_seed<k>/cir_best_ckpt.pt for --seeds (default 1-5). The model code is a
working copy of src/training/model/ with the same standard decoder layer as the run's evaluation. CPU (float32) by
default.

Usage:
    python src/analyses/extensions/counterfactual.py --run-root RUN [--out-dir DIR] [--device cpu|cuda]
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from analyses.extensions.models import FashionClipText  # noqa: E402
from analyses.shared import (checked_polyvore, output_dir, passed_run, prepared_features,  # noqa: E402
                             run_location, same_data_source)
from common import model_copy  # noqa: E402
from common import run_layout  # noqa: E402
from common import paths  # noqa: E402  (put on sys.path by _common)
from common.cli import stop  # noqa: E402
from common.io import read_csv, sha256, write_csv, write_json, write_lines  # noqa: E402
from common.units import SEEDS_TEXT  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

POOL_SIZE = 3000
FACTORS = ("weather", "occasion", "style")


class Retrieval:
    """Datasets, candidate pools and ranking, for one model at a time."""

    def __init__(self, work: model_copy.TemporaryCopy, device: str):
        """work: the evaluation working copy, model_copy.temporary_copy(..., training=False, cpu=device == "cpu")."""
        with model_copy.importing_from(work.src, work.folder):
            import torch
            from dataset import UIUCPolyvoreRetrievalDataset
            from outfit_transformer import LinearImageEncoder, LinearTextEncoder, OutfitTransformerRetrieval
            from config.cir_cond_hardneg import (img_emb_size, img_inp_size, margin, max_item_len, nhead, num_layers,
                                                outfit_txt_inp_size, txt_emb_size, txt_inp_size, use_outfit_txt)
        self.torch, self.device = torch, device
        self.ctx = nullcontext() if device == "cpu" else torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        features = prepared_features()
        common = dict(datadir=str(work.folder / model_copy.POLYVORE_DATA),
                      txt_feat_path=str(features / paths.TEXT_FEATURES),
                      img_feat_path=str(features / paths.IMAGE_FEATURES),
                      category_feat_path=str(features / paths.CATEGORY_FEATURES),
                      polyvore_split="disjoint", max_item_len=max_item_len, transform=None, sample_hard_negative=False)
        outfit_feat = str(features / paths.CONTEXT_FEATURES)
        self.train_dat = UIUCPolyvoreRetrievalDataset(split="train", outfit_feat_path=outfit_feat, **common)
        self.test_dat = UIUCPolyvoreRetrievalDataset(split="test", outfit_feat_path=outfit_feat, **common)
        self.make_model = lambda: OutfitTransformerRetrieval(
            img_encoder=LinearImageEncoder(img_inp_size, img_emb_size),
            text_encoder=LinearTextEncoder(txt_inp_size, txt_emb_size),
            outfit_txt_encoder=LinearTextEncoder(outfit_txt_inp_size, txt_emb_size + img_emb_size),
            nhead=nhead, num_layers=num_layers, margin=margin, target_item_info="category",
            use_outfit_txt=use_outfit_txt)
        self.model = None
        self.pool_ids = {}

    def stored_vector(self, set_id: str) -> np.ndarray:
        return np.asarray(self.test_dat.outfit_feats[str(set_id)], dtype=np.float32)

    def build_pool_for_fg(self, fg: str) -> list[str]:
        ids, seen = [], set()
        for dat in (self.test_dat, self.train_dat):
            for _, item_list in dat.fg2ims.get(str(fg), {}).items():
                for item_id in item_list:
                    item_id = str(item_id)
                    if item_id not in seen:
                        seen.add(item_id)
                        ids.append(item_id)
                    if len(ids) >= POOL_SIZE:
                        return ids[:POOL_SIZE]
        return ids

    def load(self, checkpoint: Path, fgs: list[str]) -> None:
        torch = self.torch
        model = self.make_model()
        model.load_state_dict(torch.load(str(checkpoint), map_location=self.device)["model"])
        self.model = model.to(self.device).eval()
        self.cache = {}
        self.pool_feats = {}
        for fg in fgs:
            if fg not in self.pool_ids:
                ids = self.build_pool_for_fg(fg)
                if len(ids) < POOL_SIZE:
                    stop(STEP, f"category {fg} has {len(ids)} candidates, not {POOL_SIZE}")
                self.pool_ids[fg] = np.array(ids, dtype=str)
            self.pool_feats[fg] = torch.from_numpy(
                np.concatenate([self.item_emb(x) for x in self.pool_ids[fg]], axis=0)).float()

    def item_emb(self, item_id: str) -> np.ndarray:
        if item_id not in self.cache:
            emb = self.test_dat.extract_emb({"item_id": item_id}, self.model, self.device, self.ctx, to_numpy=True)
            self.cache[item_id] = np.asarray(emb, dtype=np.float32)
        return self.cache[item_id]

    def rank(self, partial_ids: list[str], target_item_id: str, fg: str, outfit_vec: np.ndarray):
        torch, dat = self.torch, self.test_dat
        stack = (lambda x: torch.stack(x) if isinstance(x, list) else x)
        imgs, txts, _ = dat.load_outfit({"items": [{"item_id": str(x)} for x in partial_ids]})
        imgs, txts, mask = dat.pad_imgs_and_txts(stack(imgs), stack(txts))
        category = torch.tensor(dat.category_feats[str(target_item_id)]).to(self.device)
        outfit_txt = torch.tensor(np.asarray(outfit_vec, dtype=np.float32)).to(self.device)
        with torch.no_grad(), self.ctx:
            out = self.model(imgs.to(self.device).unsqueeze(0), txts.to(self.device).unsqueeze(0),
                             mask.to(self.device).unsqueeze(0), positive_category=category.unsqueeze(0),
                             outfit_txt=outfit_txt.unsqueeze(0))
        logits = out["logits"].detach().cpu().float()
        cur_ids = deepcopy(self.pool_ids[fg])
        cur_feats = self.pool_feats[fg].clone()
        if target_item_id not in set(cur_ids.tolist()):
            cur_ids = np.concatenate([cur_ids[:-1], np.array([target_item_id], dtype=str)])
            cur_feats = torch.cat([cur_feats[:-1, :], torch.from_numpy(self.item_emb(target_item_id)).float()], dim=0)
        scores = torch.cosine_similarity(logits, cur_feats)
        values, indices = torch.sort(scores, descending=True)
        sorted_ids = cur_ids[indices.numpy()].astype(str)
        rank = int(np.where(sorted_ids == target_item_id)[0][0]) + 1
        return rank, sorted_ids, values.numpy().astype(float)


def score_model(retrieval: Retrieval, label: str, checkpoint: Path, pairs: list[dict], vectors: dict) -> list[dict]:
    retrieval.load(checkpoint, sorted({p["target_item_fg"] for p in pairs}))
    rows = []
    for p in pairs:
        partial = [x.strip() for x in p["partial_item_ids"].split("|") if x.strip()]
        for condition, text, vec in (
                ("context_aware", p["context_aware_description"], retrieval.stored_vector(p["set_id"])),
                ("counterfactual", p["counterfactual_description"], vectors["counterfactual"][p["pair_id"]]),
                ("context_aware_live", p["context_aware_description"], vectors["context_aware_live"][p["pair_id"]])):
            rank, ids, scores = retrieval.rank(partial, p["target_item_id"], p["target_item_fg"], vec)
            rows.append({"model": label, "pair_id": p["pair_id"], "condition": condition, "set_id": p["set_id"],
                         "factor": p["factor"], "direction": p["direction"], "query_text": text,
                         "target_item_id": p["target_item_id"], "target_item_fg": p["target_item_fg"], "rank": rank,
                         "hit@1": int(rank <= 1), "hit@5": int(rank <= 5), "hit@10": int(rank <= 10),
                         "top1_id": ids[0], "top5_ids": " | ".join(ids[:5]), "top10_ids": " | ".join(ids[:10]),
                         "top10_scores": " | ".join(f"{x:.6f}" for x in scores[:10])})
    return rows


def table9(rows: list[dict], baseline: str) -> list[list]:
    """Manuscript Table 9: counterfactual against the given baseline condition."""
    base = {r["pair_id"]: r for r in rows if r["condition"] == baseline}
    cf = {r["pair_id"]: r for r in rows if r["condition"] == "counterfactual"}
    cases = []
    for pid, b in base.items():
        c = cf[pid]
        tb, tc = set(b["top5_ids"].split(" | ")), set(c["top5_ids"].split(" | "))
        cases.append({"factor": b["factor"], "r0": int(b["rank"]), "r1": int(c["rank"]),
                      "top1": int(str(b["top1_id"]) != str(c["top1_id"])), "jaccard": len(tb & tc) / len(tb | tc)})
    out = []
    for label, group in [("Overall", cases)] + [(f.capitalize(), [c for c in cases if c["factor"] == f])
                                                for f in FACTORS]:
        out.append([label, len(group), mean(g["r0"] for g in group), mean(g["r1"] for g in group),
                    mean(g["r1"] - g["r0"] for g in group), mean(g["top1"] for g in group),
                    mean(g["jaccard"] for g in group)])
    return out


TABLE9_HEADER = ["scope", "n", "mean_rank_before", "mean_rank_after", "mean_rank_change", "top1_changed_share",
                 "top5_jaccard"]


def table9_text(t: list[list]) -> list[list]:
    return [[r[0], r[1], f"{r[2]:.1f}", f"{r[3]:.1f}", f"{r[4]:+.1f}", f"{r[5]:.3f}", f"{r[6]:.3f}"] for r in t]


def pairs_file(pairs: Path | None, out: Path, polyvore: Path) -> Path:
    """--pairs, else the 24 pairs drawn by the sampling rule from the run's seed-1 per-query file into
    <out>/pairs.csv."""
    if pairs is not None:
        return pairs
    detail = (run_layout.sibling_analysis_dir(out, run_layout.EXTENSIONS, "main_cir_per_query")
              / run_layout.unit_name("context", 1) / run_layout.DETAIL_CIR_MAIN)
    if not detail.is_file():
        stop(STEP, f"{detail} not found; the pairs are drawn from the run's seed-1 "
                   "per-query file (extension step text_length, main_cir_per_query)")
    import pandas as pd
    from analyses.extensions.counterfactual_pairs import build_pairs, save_pairs
    drawn, info = build_pairs(paths.wos_split_results(), pd.read_csv(detail, dtype=str), polyvore)
    pairs_path = out / run_layout.PAIRS
    save_pairs(pairs_path, drawn)
    print(f"[COUNTERFACTUAL] 24 pairs drawn by the sampling rule from {info['frame']:,} queries "
          f"({info['joined']:,} joined, temperature median {info['temperature_threshold']:.2f} °C) -> {pairs_path}")
    return pairs_path


def checked_models(run_root: Path, seeds: str) -> list[tuple[str, Path]]:
    """(seed<k>, CIR checkpoint) of the run's Context models; stops when a checkpoint's SHA-256 differs from its
    training manifest or the data source differs."""
    models = []
    for seed in [int(s) for s in seeds.split(",")]:
        unit = run_layout.unit_dir(run_root, "context", seed)
        manifest = json.loads((unit / run_layout.FULL_TRAIN_MANIFEST).read_text(encoding="utf-8"))
        ckpt = unit / run_layout.CIR_BEST_CKPT
        same_data_source(manifest, unit)
        if sha256(ckpt) != manifest.get("cir_checkpoint_sha256"):
            stop(STEP, f"{ckpt}: SHA-256 differs from its training manifest")
        models.append((f"seed{seed}", ckpt))
    return models


def score_pairs(polyvore: Path, device: str, pairs: list[dict], vectors: dict, models: list[tuple[str, Path]],
                out: Path) -> tuple[list[list], dict[str, list[dict]]]:
    """The encoder check (encoder_check.csv) and every model's ranks of the pairs (cases_<seed>.csv and its Table 9
    against both baselines); returns the encoder rows and the rows of each model."""
    with model_copy.temporary_copy("counterfactual_", polyvore, training=False, cpu=device == "cpu") as work:
        retrieval = Retrieval(work, device)
        encoder_rows = []
        for p in pairs:
            stored = retrieval.stored_vector(p["set_id"])
            live = vectors["context_aware_live"][p["pair_id"]]
            cos = float(np.dot(stored, live) / (np.linalg.norm(stored) * np.linalg.norm(live)))
            encoder_rows.append([p["pair_id"], p["set_id"], f"{cos:.6f}", f"{float(np.abs(stored - live).max()):.6f}"])
        write_csv(out / "encoder_check.csv", ["pair_id", "set_id", "cosine_stored_vs_live", "max_abs_difference"],
                  encoder_rows)
        results = {}
        for label, ckpt in models:
            print(f"[COUNTERFACTUAL] scoring {label}: {ckpt}", flush=True)
            rows = score_model(retrieval, label, ckpt, pairs, vectors)
            results[label] = rows
            write_csv(out / f"cases_{label}.csv", list(rows[0]), [list(r.values()) for r in rows])
            write_csv(out / f"table9_{label}.csv", TABLE9_HEADER, table9_text(table9(rows, "context_aware")))
            write_csv(out / f"table9_live_baseline_{label}.csv", TABLE9_HEADER,
                      table9_text(table9(rows, "context_aware_live")))
    return encoder_rows, results


def counterfactual_summary(run_root: Path, device: str, pairs_path: Path, drawn: bool, encoder_rows: list[list],
                           results: dict, out: Path) -> list[str]:
    """The lines of summary.md; writes the mean and SD of Table 9 over the seeds."""
    source = f"`{pairs_path.name}` (24 pairs, sha256 {sha256(pairs_path)[:12]})"
    lines = ["# Counterfactual context sensitivity (manuscript Tables 4 and 9)", "",
             f"Pairs: {source}. Baseline condition as in the manuscript: the stored context-aware feature.",
             f"Device: {device}.", ""]
    if drawn:
        lines += ["The pairs were drawn by the sampling rule (seed 42, 4 per direction) from the data folder's W/O/S",
                  "annotation and the run's seed-1 per-query file.", ""]
    cos = [float(r[2]) for r in encoder_rows]
    lines += [f"Encoder check (24 context-aware descriptions): cosine between the stored feature and the live "
              f"FashionCLIP encoding, min {min(cos):.6f}, mean {mean(cos):.6f}.", ""]
    seeds = [k for k in results if k.startswith("seed")]
    if seeds:
        tables = {k: table9(results[k], "context_aware") for k in seeds}
        summary = []
        for i, scope in enumerate(t[0] for t in tables[seeds[0]]):
            cells = [[tables[k][i][j] for k in seeds] for j in range(2, 7)]
            summary.append([scope, tables[seeds[0]][i][1]] +
                           [f"{mean(c):.3f} ± {stdev(c):.3f}" if len(c) > 1 else f"{c[0]:.3f}" for c in cells])
        write_csv(out / run_layout.TABLE9_SEEDS_MEAN_SD, TABLE9_HEADER, summary)
        lines += [f"## Run `{run_root.name}`, Context models of seeds {', '.join(s[4:] for s in seeds)}", "",
                  "| Scope | Seed | Mean rank before → after | Mean rank change | Top-1 changed | Top-5 Jaccard |",
                  "|---|---|---|---:|---:|---:|"]
        for k in seeds:
            lines += [f"| {r[0]} | {k[4:]} | {r[2]} → {r[3]} | {r[4]} | {r[5]} | {r[6]} |"
                      for r in table9_text(tables[k])]
        lines += ["", "Mean ± SD over the seeds: `table9_seeds_mean_sd.csv`. Against the live-encoded baseline: "
                      "`table9_live_baseline_<seed>.csv`.", ""]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, required=True, help="completed full run folder with the checkpoints")
    parser.add_argument("--seeds", default=SEEDS_TEXT)
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <run>/extensions/counterfactual")
    parser.add_argument("--polyvore-root", default=None)
    parser.add_argument("--pairs", type=Path, default=None,
                        help="a pairs CSV of build_pairs (default: drawn into <out>/pairs.csv)")
    parser.add_argument("--fashionclip", default=None,
                        help="FashionCLIP folder (scripts/download.sh --with-fashionclip)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    paths.require_data_dir("the counterfactual analysis")

    import torch
    torch.set_num_threads(args.threads)
    run_root = passed_run(args.run_root)
    out = output_dir(args.out_dir or run_layout.analysis_dir(run_root, run_layout.EXTENSIONS, "counterfactual"),
                     run_root)
    polyvore = checked_polyvore(args.polyvore_root)
    fclip_dir = paths.recorded_folder(paths.FASHIONCLIP_RECORD, args.fashionclip)
    if fclip_dir is None or not (fclip_dir / "model.safetensors").is_file():
        stop(STEP, "FashionCLIP not found; run bash scripts/download.sh --with-fashionclip")

    pairs_path = pairs_file(args.pairs, out, polyvore)
    pairs = read_csv(pairs_path)
    encoder = FashionClipText(fclip_dir)
    vectors = {"counterfactual": dict(zip([p["pair_id"] for p in pairs],
                                          encoder.encode([p["counterfactual_description"] for p in pairs]))),
               "context_aware_live": dict(zip([p["pair_id"] for p in pairs],
                                              encoder.encode([p["context_aware_description"] for p in pairs])))}
    models = checked_models(run_root, args.seeds)
    encoder_rows, results = score_pairs(polyvore, args.device, pairs, vectors, models, out)

    lines = counterfactual_summary(run_root, args.device, pairs_path, args.pairs is None, encoder_rows, results, out)
    write_lines(out / "summary.md", lines)
    write_json(out / "manifest.json", {
        "device": args.device, "threads": args.threads, "run": run_root.name if run_root else None,
        "pairs": run_location(pairs_path, run_root), "pairs_sha256": sha256(pairs_path),
        "fashionclip": paths.model_pin("fashionclip"),
        "fashionclip_weights_sha256": sha256(fclip_dir / "model.safetensors"),
        "models": {k: {"checkpoint": run_location(v, run_root), "sha256": sha256(v)} for k, v in models}}, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
