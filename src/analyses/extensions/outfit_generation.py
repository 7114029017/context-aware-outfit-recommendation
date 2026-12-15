#!/usr/bin/env python3
"""Step-by-step outfit generation for one test outfit with a run's seed-1 Context CIR model (not in the manuscript).

For test outfit 224188768 the seed-1 Context CIR model fills the outfit's slots (upper, lower, overall, shoe, bag;
this outfit has overall, shoe and bag) one at a time from the context-aware description, which is encoded live with
FashionCLIP: Keep0 generates every slot from an empty outfit, Keep1 keeps the original item of the first slot, Keep2
those of the first two. Each step conditions the model on the mean category feature of the slot's first 512
candidates, ranks the candidate bank (the test items with an image whose major category maps to the slot) by cosine
similarity and takes the top item that is not already in the outfit.

It writes the generated items and scores (generation.csv) and summary.md to --out-dir, and an item grid (Polyvore
photos, never committed) to case_figures/ next to it, with the case figures. A virtual try-on of the generated
outfits is not part of this repository.

--run-root RUN uses RUN/main/context_seed1. The default device is the CPU (float32); --device cuda runs with float16
autocast, which changes the scores slightly.

Usage:
    python src/analyses/extensions/outfit_generation.py --run-root RUN [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from analyses.extensions.models import Evaluator, FashionClipText  # noqa: E402
from analyses.shared import font, output_dir, passed_run, safe_out_dir, same_data_source  # noqa: E402
from common import model_copy  # noqa: E402
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_json, sha256, write_csv, write_json, write_lines  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

CASE_SET_ID = "224188768"
DISPLAY_ORDER = ("upper", "lower", "overall", "shoe", "bag")
MAJOR_TO_SLOT = {"tops": "upper", "outerwear": "upper", "bottoms": "lower", "all-body": "overall", "shoes": "shoe",
                 "bags": "bag"}
TOPK_PER_STEP = 20
CONDITION_ITEMS = 512
TILE, GAP = 150, 10


def normalize_text_value(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, list):
        return " | ".join(str(x).strip() for x in v if str(x).strip())
    if isinstance(v, dict):
        return " ".join(str(v[k]).strip() for k in ("url_name", "url", "title") if k in v and str(v[k]).strip())
    return str(v).strip()


def canon_category_id(x) -> str | None:
    s = str(x).strip() if x is not None else ""
    if s == "" or s.lower() == "nan":
        return None
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else s
    except ValueError:
        return s


def category_slots(path: Path) -> dict[str, str | None]:
    """Category ID (first row) -> the slot of its major category."""
    import csv
    out = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            cid = canon_category_id(row[0]) if row else None
            if cid is None or cid in out:
                continue
            major = row[2].strip().lower() if len(row) > 2 else ""
            out[cid] = MAJOR_TO_SLOT.get(major)
    return out


class Generator:
    """Candidate banks, slot conditions and the generation loop for one checkpoint."""

    def __init__(self, evaluator: Evaluator, checkpoint: Path, polyvore: Path, encoder: FashionClipText):
        torch = evaluator.torch
        self.torch, self.ev, self.encoder = torch, evaluator, encoder
        (self.dat,) = evaluator.datasets(paths.CONTEXT_FEATURES, ("test",))
        model = evaluator.make_model()
        model.load_state_dict(torch.load(str(checkpoint), map_location=evaluator.device)["model"], strict=True)
        self.model = model.to(evaluator.device).eval()
        slots = category_slots(polyvore / paths.CATEGORIES)
        images = polyvore / paths.IMAGES
        self.slot, self.image = {}, {}
        for item_id in self.dat.category_feats.keys():  # slot and image of every test item
            item_id = str(item_id)
            self.slot[item_id] = slots.get(canon_category_id(self.dat.im2fg.get(item_id)))
            path = next((images / f"{item_id}{ext}" for ext in (".jpg", ".jpeg", ".png", ".webp")
                         if (images / f"{item_id}{ext}").exists()), None)
            self.image[item_id] = path
        ids = defaultdict(list)  # the candidate bank of each slot
        for item_id, slot in self.slot.items():
            if slot is not None and self.image[item_id] is not None:
                ids[slot].append(item_id)
        self.bank = {}
        for slot, slot_ids in ids.items():
            embs = []
            for item_id in slot_ids:
                with torch.no_grad(), evaluator.ctx:
                    emb = self.dat.extract_emb({"item_id": item_id}, self.model, evaluator.device, evaluator.ctx,
                                               to_numpy=False)
                embs.append(emb.detach().cpu().float())
            self.bank[slot] = {"ids": slot_ids, "embs": torch.cat(embs, dim=0)}
        self.condition = {slot: torch.stack([torch.tensor(self.dat.category_feats[i], dtype=torch.float32)
                                             for i in pack["ids"][:CONDITION_ITEMS]]).mean(dim=0).to(evaluator.device)
                          for slot, pack in self.bank.items()}
        any_id = next(iter(self.dat.category_feats.keys()))
        imgs, txts, _ = self.dat.load_outfit({"items": [{"item_id": str(any_id)}]})
        imgs, txts, _ = self.dat.pad_imgs_and_txts(imgs, txts)
        self.img_dim, self.txt_dim = imgs.shape[-1], txts.shape[-1]

    def partial(self, item_ids: list[str]):
        torch, device, n = self.torch, self.ev.device, self.ev.cfg.max_item_len
        if not item_ids:
            return (torch.zeros((n, self.img_dim), dtype=torch.float32, device=device),
                    torch.zeros((n, self.txt_dim), dtype=torch.float32, device=device),
                    torch.ones((n,), dtype=torch.bool, device=device))
        imgs, txts, _ = self.dat.load_outfit({"items": [{"item_id": i} for i in item_ids]})
        imgs, txts, mask = self.dat.pad_imgs_and_txts(imgs, txts)
        return imgs.to(device), txts.to(device), mask.to(device)

    def generate(self, text: str, schema: list[str], kept: list[str]) -> list[dict]:
        """Fills the slots of schema in order after the kept items, taking the top item each step."""
        torch = self.torch
        outfit_txt = torch.tensor(self.encoder.encode([text])[0], dtype=torch.float32, device=self.ev.device)
        partial_ids, steps = list(kept), []
        for step, slot in enumerate(schema, start=1):
            imgs, txts, mask = self.partial(partial_ids)
            with torch.no_grad(), self.ev.ctx:
                out = self.model(imgs.unsqueeze(0), txts.unsqueeze(0), mask.unsqueeze(0),
                                 positive_category=self.condition[slot].unsqueeze(0),
                                 outfit_txt=outfit_txt.unsqueeze(0))
                logits = out["logits"].detach().cpu().float()
            pack = self.bank[slot]
            sims = torch.nn.functional.cosine_similarity(logits.cpu(), pack["embs"], dim=1)
            ranked = [(pack["ids"][i], float(sims[i].item())) for i in torch.argsort(sims, descending=True).tolist()
                      if pack["ids"][i] not in set(partial_ids)][:TOPK_PER_STEP]
            item_id, score = ranked[0]
            partial_ids.append(item_id)
            steps.append({"step": step, "slot": slot, "item_id": item_id, "score": score,
                          "runner_up": ranked[1][0], "runner_up_score": ranked[1][1]})
        return steps


def case_setup(outfit: dict, slot_of: dict) -> tuple[dict, list[str]]:
    """The outfit's item per slot and the generation order (overall is dropped when upper or lower is present)."""
    gt = {s: None for s in DISPLAY_ORDER}
    for item in outfit["items"]:
        slot = slot_of.get(str(item["item_id"]))
        if slot in gt and gt[slot] is None:
            gt[slot] = str(item["item_id"])
    schema = [s for s in DISPLAY_ORDER if gt[s] is not None]
    if "overall" in schema and ("upper" in schema or "lower" in schema):
        schema = [s for s in schema if s != "overall"]
    return gt, schema


def item_grid(path: Path, title: str, subtitle: str, rows: list[tuple[str, dict, set, set]], images: dict) -> None:
    """Item grid Original / Keep2 / Keep1 / Keep0; kept items solid, generated dashed."""
    label_w, top = 110, 76
    width = label_w + len(DISPLAY_ORDER) * (TILE + GAP) + 20
    height = top + 24 + len(rows) * (TILE + GAP) + 16
    canvas = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(canvas)
    d.text((width // 2, 18), title, fill=(17, 17, 17), font=font(18, True), anchor="mm")
    d.text((width // 2, 44), subtitle, fill=(85, 85, 85), font=font(13), anchor="mm")
    for c, slot in enumerate(DISPLAY_ORDER):
        d.text((label_w + c * (TILE + GAP) + TILE // 2, top + 6), slot, fill=(17, 17, 17), font=font(13), anchor="mm")
    for r, (name, refs, kept, generated) in enumerate(rows):
        y = top + 24 + r * (TILE + GAP)
        d.text((label_w - 12, y + TILE // 2), name, fill=(17, 17, 17), font=font(15, True), anchor="rm")
        for c, slot in enumerate(DISPLAY_ORDER):
            x = label_w + c * (TILE + GAP)
            item_id = refs.get(slot)
            path_img = images.get(item_id) if item_id else None
            if path_img:
                img = Image.open(path_img).convert("RGB")
                img.thumbnail((TILE - 12, TILE - 12), Image.Resampling.LANCZOS)
                canvas.paste(img, (x + (TILE - img.width) // 2, y + (TILE - img.height) // 2))
            else:
                d.rectangle([x, y, x + TILE - 1, y + TILE - 1], fill=(238, 238, 238))
                d.text((x + TILE // 2, y + TILE // 2), "N/A", fill=(120, 120, 120), font=font(12), anchor="mm")
            if name == "Original":
                d.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=(17, 17, 17), width=2)
            elif slot in kept or slot in generated:
                if slot in kept:
                    d.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=(17, 17, 17), width=3)
                else:
                    for k in range(0, TILE, 12):  # dashed border
                        for a, b in (((x + k, y), (x + min(k + 6, TILE - 1), y)),
                                     ((x + k, y + TILE - 1), (x + min(k + 6, TILE - 1), y + TILE - 1)),
                                     ((x, y + k), (x, y + min(k + 6, TILE - 1))),
                                     ((x + TILE - 1, y + k), (x + TILE - 1, y + min(k + 6, TILE - 1)))):
                            d.line([a, b], fill=(17, 17, 17), width=3)
                tag = "keep" if slot in kept else "gen"
                d.rectangle([x + 4, y + TILE - 22, x + 44, y + TILE - 5], fill="white", outline=(17, 17, 17))
                d.text((x + 24, y + TILE - 13), tag, fill=(17, 17, 17), font=font(11), anchor="mm")
            else:
                d.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=(187, 187, 187), width=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, required=True, help="completed full run folder with the checkpoints")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <run>/extensions/outfit_generation")
    parser.add_argument("--polyvore-root", default=None)
    parser.add_argument("--fashionclip", default=None,
                        help="FashionCLIP folder (scripts/download.sh --with-fashionclip)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    paths.require_data_dir("the outfit generation")

    import torch
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        stop(STEP, "CUDA is not available")
    run_root = passed_run(args.run_root)
    out = output_dir(args.out_dir or run_layout.analysis_dir(run_root, run_layout.EXTENSIONS, "outfit_generation"),
                     run_root)
    fig_dir = safe_out_dir(run_layout.sibling_analysis_dir(out, run_layout.EXTENSIONS, "case_figures"))
    polyvore = paths.known_polyvore_root(args.polyvore_root)
    fclip_dir = paths.recorded_folder(paths.FASHIONCLIP_RECORD, args.fashionclip)
    if polyvore is None or not (polyvore / paths.IMAGES).is_dir():
        stop(STEP, "Polyvore images not found; run bash scripts/download.sh --with-images")
    if fclip_dir is None or not (fclip_dir / "model.safetensors").is_file():
        stop(STEP, "FashionCLIP not found; run bash scripts/download.sh --with-fashionclip")
    unit = run_layout.unit_dir(run_root, "context", 1)
    manifest = json.loads((unit / run_layout.FULL_TRAIN_MANIFEST).read_text(encoding="utf-8"))
    checkpoint = unit / run_layout.CIR_BEST_CKPT
    same_data_source(manifest, unit)
    if sha256(checkpoint) != manifest.get("cir_checkpoint_sha256"):
        stop(STEP, "context_seed1: CIR checkpoint SHA-256 differs")
    label = f"run {run_root.name}, main/context_seed1"

    text = normalize_text_value(read_json(paths.generated_titles())[CASE_SET_ID])
    outfit = next(o for o in read_json(polyvore / paths.DISJOINT / paths.TEST_SPLIT) if str(o["set_id"]) == CASE_SET_ID)
    encoder = FashionClipText(fclip_dir)
    with model_copy.temporary_copy("outfit_generation_", polyvore, training=False, cpu=args.device == "cpu") as work:
        evaluator = Evaluator(work, args.device)
        gen = Generator(evaluator, checkpoint, polyvore, encoder)
        gt, schema = case_setup(outfit, gen.slot)
        results = {}
        for keep_n in (0, 1, 2):
            kept_slots = schema[:keep_n]  # the first keep_n slots of the generation order
            results[f"keep{keep_n}"] = {"kept": kept_slots,
                                        "steps": gen.generate(text, [s for s in schema if s not in kept_slots],
                                                              [gt[s] for s in kept_slots])}
        bank_sizes = {slot: len(pack["ids"]) for slot, pack in gen.bank.items()}
        images = gen.image

    rows = []
    for keep, r in results.items():
        for s in r["steps"]:
            rows.append([keep, " ".join(r["kept"]), s["step"], s["slot"], s["item_id"], f"{s['score']:.6f}",
                         s["runner_up"], f"{s['runner_up_score']:.6f}"])
    write_csv(out / run_layout.GENERATION, ["setting", "kept_slots", "step", "slot", "item_id", "score", "runner_up_id",
                                       "runner_up_score"], rows)
    lines = ["# Step-by-step outfit generation", "",
             f"Case {CASE_SET_ID}: \"{text}\". Model: {label}; device {args.device}.", "",
             f"Original outfit by slot: " + ", ".join(f"{s} {gt[s]}" for s in DISPLAY_ORDER if gt[s]) +
             f"; generation order {' → '.join(schema)}. Candidate bank: " +
             ", ".join(f"{s} {n:,}" for s, n in sorted(bank_sizes.items())) + " test items.", "",
             "| Setting | Kept | Step | Slot | Item | Score | Runner-up (score) |", "|---|---|---:|---|---|---:|---|"]
    lines += [f"| {r[0]} | {r[1] or '—'} | {r[2]} | {r[3]} | {r[4]} | {float(r[5]):.4f} | {r[6]} ({float(r[7]):.4f}) |"
              for r in rows]
    lines.append("")
    record = {"case_set_id": CASE_SET_ID, "query_text": text, "device": args.device, "model": label,
              "checkpoint_sha256": sha256(checkpoint), "fashionclip": paths.model_pin("fashionclip"),
              "bank_sizes": bank_sizes, "gt_by_slot": gt, "schema": schema,
              "results": {k: v for k, v in results.items()}}
    name = f"outfit_generation_{CASE_SET_ID}_seed1.png"
    grid_rows = [("Original", gt, set(), set())]
    for keep in ("keep2", "keep1", "keep0"):
        refs = {s: gt[s] for s in results[keep]["kept"]}
        refs.update({s["slot"]: s["item_id"] for s in results[keep]["steps"]})
        grid_rows.append((keep.capitalize(), refs, set(results[keep]["kept"]),
                          {s["slot"] for s in results[keep]["steps"]}))
    item_grid(fig_dir / name, f"Case {CASE_SET_ID} | Original / Keep2 / Keep1 / Keep0", text, grid_rows, images)
    lines += [f"Item grid (Polyvore photos, not committed): `{name}` in the figures folder.", ""]
    record["figure"] = name
    lines += ["A virtual try-on of the generated outfits is not part of this repository.", ""]
    write_lines(out / "summary.md", lines)
    write_json(out / "manifest.json", record, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
