#!/usr/bin/env python3
"""FashionCLIP text features of the context-aware descriptions and of their three ablation versions
(data-preparation step 7).

Each text is encoded on its own with FashionCLIP (patrickjohncyh/fashion-clip at the pinned revision, from
scripts/download.sh --with-fashionclip): AutoProcessor with use_fast=False and padding=True, the token ids and the
attention mask cut to 77 tokens, get_text_features, no normalisation, float32. A text that is empty after strip() is
skipped, so that outfit has no vector in that file; the counts are printed and recorded, and
src/training/check_features.py stops before the training when a vector is missing. The step stops when no_weather,
no_occasion and no_style are all empty (a wrong input file).

Reads new_polyvore_outfit_titles_with_ablation.json of the factor split ({set_id: {title, no_weather, no_occasion,
no_style}}). Writes to --out-dir, in the format of the upstream feature files (dict {set_id: float32[512]}, pickle
protocol 4, in the order of the input file):

  encoded_NewoutfitUrlTitle_en_fashionClip.pkl       the context-aware description
  encoded_no_weather_outfitUrlTitle_en_fashionClip.pkl
  encoded_no_occasion_outfitUrlTitle_en_fashionClip.pkl
  encoded_no_style_outfitUrlTitle_en_fashionClip.pkl

plus SHA256SUMS and manifest_encode_context.json. The other four feature files (item images, item text, categories,
original titles) are the upstream files and are not computed here.

Usage (the formal run reads a frozen data folder; --limit, --ids or --allow-unfrozen for tests):
    python src/dataprep/encode_context.py --ablation-json DATA/wos/new_polyvore_outfit_titles_with_ablation.json \\
        --device cuda --out-dir DATA/features

The published data folder (Release asset tors_data.tar) has no features/. Once its Polyvore text is restored
(scripts/tools/restore_text.py), the same command with --published-data (or TORS_PUBLISHED_DATA=1) rebuilds the four
files byte for byte on a GPU (docs/reproduce.md, "The context features"). A text with a marker of the published files
stops the step.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256  # noqa: E402
from common import paths  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

OUTPUTS = {
    "title": paths.CONTEXT_FEATURES,
    "no_weather": "encoded_no_weather_outfitUrlTitle_en_fashionClip.pkl",
    "no_occasion": "encoded_no_occasion_outfitUrlTitle_en_fashionClip.pkl",
    "no_style": "encoded_no_style_outfitUrlTitle_en_fashionClip.pkl",
}
PICKLE_PROTOCOL = 4   # the protocol of the upstream feature files (they start with b"\x80\x04")
MAX_LEN = 77          # CLIP's text length


def safe_text(x):
    """The value as a stripped string (None -> '')."""
    if x is None:
        return ""
    return str(x).strip()


def encode_one_text(model, processor, text, device):
    """The FashionCLIP text features of one text: processor(..., padding=True), cut to 77 tokens, get_text_features."""
    import torch
    inputs = processor(text=text, return_tensors="pt", padding=True)
    inputs = inputs.to(device)

    if inputs["input_ids"].shape[1] > MAX_LEN:
        inputs["input_ids"] = inputs["input_ids"][:, :MAX_LEN]
        inputs["attention_mask"] = inputs["attention_mask"][:, :MAX_LEN]

    with torch.no_grad():
        text_feat = model.get_text_features(**inputs)[0]
        text_feat = text_feat.detach().cpu().numpy()

    return text_feat


def load_fashionclip(model_dir: Path, device: str):
    """FashionCLIP from the local folder: AutoProcessor(use_fast=False), AutoModel, eval()."""
    from transformers import AutoModel, AutoProcessor
    processor = AutoProcessor.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device)
    model.eval()
    return model, processor


def fashionclip_dir(cli_value: str | None) -> Path:
    path = dp.model_dir("fashionclip_root.txt", "FASHIONCLIP_DIR", cli_value)
    if not (path / "model.safetensors").is_file():
        stop(STEP, f"FashionCLIP not found in {path}: run bash scripts/download.sh --with-fashionclip")
    return path


def fashionclip_revision(model_dir: Path) -> str | None:
    """The commit huggingface_hub recorded when scripts/download.sh downloaded the model (7e3ba62... expected)."""
    meta = model_dir / ".cache" / "huggingface" / "download" / "model.safetensors.metadata"
    return meta.read_text(encoding="utf-8").splitlines()[0].strip() if meta.is_file() else None


def encode_all(data: dict, model_dir: Path, device: str) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, int]]:
    """Every non-empty text encoded on its own, field by field; empty texts skipped (returned as counts)."""
    if all(not safe_text(v.get(k)) for v in data.values() for k in ("no_weather", "no_occasion", "no_style")):
        stop(STEP, "no_weather / no_occasion / no_style are all empty: wrong input file?")
    model, processor = load_fashionclip(model_dir, device)
    features, skipped_empty = {}, {}
    for field in OUTPUTS:
        t0 = time.time()
        features[field], skipped_empty[field] = {}, 0
        for outfit_id, content_dict in data.items():
            content = safe_text(content_dict.get(field, ""))
            if not content:
                skipped_empty[field] += 1
                continue
            features[field][str(outfit_id)] = np.asarray(encode_one_text(model, processor, content, device),
                                                         dtype=np.float32)
        print(f"[ENCODE] {field}: {len(features[field])} texts in {time.time() - t0:.1f} s; empty, skipped: "
              f"{skipped_empty[field]}", flush=True)
    return features, skipped_empty


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ablation-json", required=True, help="new_polyvore_outfit_titles_with_ablation.json")
    ap.add_argument("--fashionclip", help="FashionCLIP folder (default .local/fashionclip_root.txt)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (float32 either way; the formal data used cuda)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", help="output folder, e.g. <data-dir>/features (required)")
    ap.add_argument("--allow-unfrozen", action="store_true",
                    help="run without a data freeze (tests; not the formal run)")
    ap.add_argument("--published-data", action="store_true", default=os.environ.get(dp.PUBLISHED_DATA_ENV) == "1",
                    help="the published data folder: its freeze check leaves out what that folder does not have; "
                         f"also {dp.PUBLISHED_DATA_ENV}=1")
    args = ap.parse_args()
    dp.require_options(ap, args, "out_dir")
    if not (args.limit or args.ids):  # the formal features come from a frozen data folder (<data-dir>/wos/...)
        dp.require_frozen(Path(args.ablation_json).resolve().parent.parent, "context features (encode_context.py)",
                          args.allow_unfrozen, args.published_data)

    text = Path(args.ablation_json).read_text(encoding="utf-8")
    if "{{pv:" in text or "{{met:" in text:
        stop(STEP, f"{args.ablation_json} holds markers of the published files: restore the text first "
                   "(scripts/tools/restore_text.py)")
    data = json.loads(text)
    if args.limit or args.ids:
        keep = {r["set_id"] for r in dp.select_records([{"set_id": k} for k in data], args.limit, args.ids, args.seed)}
        data = {k: v for k, v in data.items() if k in keep}
    model_dir = fashionclip_dir(args.fashionclip)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    features, skipped_empty = encode_all(data, model_dir, args.device)
    sums = []
    for field, name in OUTPUTS.items():
        path = out_dir / name
        with open(path, "wb") as f:
            pickle.dump(features[field], f, protocol=PICKLE_PROTOCOL)
        sums.append(f"{sha256(path)}  {name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    dp.write_manifest(out_dir, "encode_context", vars(args), extra={
        "fashionclip_dir": str(model_dir),
        "fashionclip_revision": fashionclip_revision(model_dir),
        "fashionclip_model_sha256": sha256(model_dir / "model.safetensors"),
        "encoding": {"processor": "AutoProcessor(use_fast=False), one text at a time, padding=True, cut to 77 tokens",
                     "features": "AutoModel.get_text_features, float32", "device": args.device,
                     "skipped_empty": skipped_empty},
        "outputs": OUTPUTS, "descriptions": len(data)})
    print(f"[ENCODE] {len(data)} descriptions x 4 -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
