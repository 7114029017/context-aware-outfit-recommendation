"""Shared by the three vision steps of data preparation (clo_estimate.py, met_select.py, describe.py): the Polyvore
inputs of an outfit and the Gemma 3 4B IT pipeline. rebuild_collages.py rebuilds the collages with the same functions.

The Polyvore inputs (the layout of common/paths.py, under paths.polyvore_root()):
  - an outfit's items: its record in disjoint/<split>.json (set_id, items[].item_id), outfit_items;
  - an item's line in the CLO and MET prompts: id, category and title from polyvore_item_metadata.json, item_info;
  - an outfit's title: polyvore_outfit_titles.json, the title, else the url_name, load_outfit_titles;
  - the collage: the item images images/<item_id>.jpg as 224x224 tiles, 4 per row, on a white canvas, in item order;
    an item without an image, or with an image that cannot be read, is left out (item_images, make_collage).
The model runs through transformers' pipeline("image-text-to-text") on CUDA in bfloat16 with its default generation
settings (load_pipeline, generate_answer).
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_json  # noqa: E402

TILE = (224, 224)  # width, height of a collage tile
COLUMNS = 4  # collage tiles per row


# ---------------------------------------------------------------- an outfit's items and collage
def outfit_items(rec: dict) -> tuple[str, list[str]]:
    """(set_id, item_ids) of a split record; an item without an item_id is left out."""
    item_ids = [str(it.get("item_id", "")) for it in rec.get("items", [])]
    return str(rec.get("set_id", "")), [i for i in item_ids if i]


def item_images(images_dir: str, item_ids: list[str]) -> list[str]:
    """The image files <images_dir>/<item_id>.jpg that exist, in item order."""
    candidates = (os.path.join(images_dir, f"{i}.jpg") for i in item_ids)
    return [p for p in candidates if os.path.exists(p)]


def make_collage(images: list[str], out_path: str) -> str | None:
    """Write the collage of the images to out_path and return out_path; None when there is no image."""
    if not images:
        return None
    w, h = TILE
    canvas = Image.new("RGB", (COLUMNS * w, math.ceil(len(images) / COLUMNS) * h), (255, 255, 255))
    r = c = 0
    for p in images:
        try:
            with Image.open(p) as im:
                canvas.paste(im.convert("RGB").resize(TILE, Image.LANCZOS), (c * w, r * h))
            c += 1
            if c == COLUMNS:
                c = 0
                r += 1
        except Exception as e:  # an image that cannot be read is left out
            print("[WARN] could not read image:", p, e)
    canvas.save(out_path)
    return out_path


# ---------------------------------------------------------------- titles and item lines
def load_outfit_titles() -> dict[str, str]:
    """set_id -> the outfit's Polyvore title (else its url_name), without surrounding spaces."""
    path = paths.polyvore_root() / paths.OUTFIT_TITLES
    if not path.is_file():
        stop(None, f"outfit titles not found: {path} (bash scripts/download.sh)")
    titles = {}
    for set_id, entry in read_json(path).items():
        title = entry.get("title") or entry.get("url_name")
        if title:
            titles[str(set_id)] = title.strip()
    print(f"[INFO] outfit titles loaded: {len(titles)}")
    return titles


def load_item_metadata() -> pd.DataFrame:
    """polyvore_item_metadata.json, one row per item, indexed by item_id (str)."""
    print("loading the item metadata ...")
    meta = pd.read_json(dp.item_metadata_file(), orient="index")
    meta.index = meta.index.astype(str)
    meta.index.name = "item_id"
    return meta


def _infer_from_text(row: pd.Series) -> str:
    """A category guessed from the item's categories and title, for an item without a semantic_category."""
    tokens = []
    cats = row.get("categories", None)
    if isinstance(cats, list): tokens += [str(x).lower() for x in cats]
    elif isinstance(cats, str): tokens.append(cats.lower())
    title = ""
    if isinstance(row, pd.Series) and "title" in row and isinstance(row["title"], str):
        title = row["title"].lower()
    text = " ".join(tokens + [title])
    rules = [
        ("all-body", ["dress", "jumpsuit", "gown", "romper"]),
        ("outerwear", ["jacket", "coat", "trench", "parka", "cardigan", "blazer", "windbreaker", "down"]),
        ("bottoms", ["pants", "trouser", "jeans", "shorts", "skirt", "culotte", "leggings"]),
        ("tops", ["top", "t-shirt", "tee", "shirt", "blouse", "sweater", "pullover", "hoodie", "tank", "camisole"]),
        ("shoes", ["shoe", "sandal", "sneaker", "boot", "heel", "pump", "loafer", "flat", "oxford"]),
        ("bags", ["bag", "handbag", "backpack", "tote", "clutch", "purse", "satchel", "duffel"]),
        ("jewellery", ["necklace", "earring", "bracelet", "ring", "jewelry", "jewellery"]),
        ("hats", ["hat", "cap", "beanie", "beret", "fedora"]),
        ("accessories", ["belt", "scarf", "glove", "sunglass", "sunglasses", "watch", "wallet", "shawl", "tie"])
    ]
    for cat, kws in rules:
        if any(k in text for k in kws):
            return cat
    return "unknown"


def item_info(meta: pd.DataFrame, item_id: str) -> dict:
    """{"id", "title", "category"} of an item: its title (else description, url_name, name; "(no title)"), its
    semantic_category (else a category guessed from its text); an item missing from the metadata is "(missing)"."""
    if item_id not in meta.index:
        return {"id": item_id, "title": "(missing)", "category": "unknown"}
    row = meta.loc[item_id]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    for key in ["title", "description", "url_name", "name"]:
        val = row.get(key, None)
        if isinstance(val, str) and val.strip():
            title = val.strip()
            break
    else:
        title = "(no title)"
    cat = row.get("semantic_category", None)
    if not isinstance(cat, str) or not cat.strip():
        cat = _infer_from_text(row)
    return {"id": item_id, "title": title, "category": cat}


@dataclass
class Outfit:
    """The text inputs of one outfit in the CLO and MET prompts."""
    set_id: str
    item_ids: list[str]
    items: list[dict]  # item_info of every item, in outfit order
    item_lines: str  # one "- id=<id> | category=<category> | desc=<title>" line per item
    description: str  # the outfit's title, else "Outfit with: <its categories, sorted>"
    title_found: bool


def outfit_inputs(rec: dict, meta: pd.DataFrame, titles: dict[str, str]) -> Outfit:
    """The text inputs of the outfit of a split record."""
    set_id, item_ids = outfit_items(rec)
    items = [item_info(meta, i) for i in item_ids]
    lines = "\n".join(f"- id={it['id']} | category={it['category']} | desc={it['title']}" for it in items)
    title = titles.get(set_id, "").strip()
    description = title or "Outfit with: " + ", ".join(sorted(set(it["category"] for it in items)))
    return Outfit(set_id, item_ids, items, lines, description, bool(title))


# ---------------------------------------------------------------- the model
def load_pipeline(model_dir, allow_tf32: bool):
    """Gemma 3 4B IT on CUDA in bfloat16; allow_tf32 also allows TF32 matrix products (the MET and description
    steps; the CLO step does not)."""
    import torch
    from transformers import pipeline
    print(f"loading the model from {model_dir} ...")
    if allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return pipeline(task="image-text-to-text", model=str(model_dir), device="cuda", dtype=torch.bfloat16)


def generate_answer(pipe, messages: list[dict], max_new_tokens: int) -> str:
    """The model's answer to the chat messages."""
    output = pipe(text=messages, max_new_tokens=max_new_tokens)
    return output[0]["generated_text"][-1]["content"]
