#!/usr/bin/env python3
"""The downloads of scripts/download.sh: the shell script decides what to fetch and records the folders in .local/;
this program fetches the files at the versions configs/models.tsv pins and checks their SHA-256.

  env         prints the Python version (python) or the huggingface_hub version (huggingface_hub)
  layout      checks that a Polyvore folder holds the files the pipeline reads ([OK] or [MISSING] each; exit 4 when
              one is missing)
  snapshot    a Hugging Face repository at a revision into a folder; --files names a file list of FILES (all files
              of the revision without it); --dataset for a dataset repository
  images      the Polyvore images.zip of a dataset repository, checked against its SHA-256 and extracted to
              <dest>/images/ (images/.complete records the hash and the count; an extracted copy is kept)
  compendium  the Adult Compendium PDF from its URL, checked against its SHA-256 (a checked copy is kept)
  checksums   checks the files of rows of configs/models.tsv (their folder column is the file) against their
              SHA-256; exit 1 when one is missing or different (the upstream feature files after their download)
  access      prints whether this Hugging Face account may download a repository: OK, GATED, PENDING (the access
              request awaits review), NOT_FOUND or ERROR <reason>

Usage:
    python src/setup/download.py env python|huggingface_hub
    python src/setup/download.py layout DEST
    python src/setup/download.py snapshot REPO REVISION DEST [--files NAME] [--dataset]
    python src/setup/download.py images REPO REVISION DEST SHA256
    python src/setup/download.py compendium URL DEST SHA256
    python src/setup/download.py checksums NAME [NAME ...] [--quiet]
    python src/setup/download.py access REPO REVISION
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import paths  # noqa: E402
from common.io import sha256  # noqa: E402

SPLITS = ("train", "valid", "test")


def disjoint_file(kind: str, split: str) -> str:
    """A file of the disjoint split: <split>.json (outfits), compatibility_<split>.txt or fill_in_blank_<split>.json."""
    return f"{paths.DISJOINT}/" + {"outfits": f"{split}.json", "compatibility": f"compatibility_{split}.txt",
                                    "fitb": f"fill_in_blank_{split}.json"}[kind]


# The Polyvore files the pipeline reads, in the order the layout check prints them.
POLYVORE_REQUIRED = [paths.ITEM_METADATA, *(disjoint_file("outfits", s) for s in SPLITS),
                     *(disjoint_file(kind, s) for kind in ("compatibility", "fitb") for s in ("train", "test"))]
# The files each download takes from its repository (--files); the others take every file of the revision.
FILES = {
    "polyvore": [*(disjoint_file(kind, s) for kind in ("outfits", "compatibility", "fitb") for s in SPLITS),
                 paths.CATEGORIES, paths.ITEM_METADATA, paths.OUTFIT_TITLES],
    "fashionclip": ["config.json", "preprocessor_config.json", "special_tokens_map.json", "tokenizer.json",
                    "tokenizer_config.json", "vocab.json", "merges.txt", "model.safetensors"],
    "nomic": ["config.json", "config_sentence_transformers.json", "modules.json", "sentence_bert_config.json",
              "1_Pooling/config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json", "sentencepiece.bpe.model"],
    "nomic_code": ["configuration_hf_nomic_bert.py", "modeling_hf_nomic_bert.py", "config.json"],
}


def versions(which: str) -> None:
    import importlib.metadata as md
    if which == "python":
        print(sys.version)
    else:
        print("huggingface_hub:", md.version("huggingface_hub"))


def snapshot(repo: str, revision: str, dest: str, files: str | None, dataset: bool) -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, repo_type="dataset" if dataset else None, revision=revision, local_dir=dest,
                      allow_patterns=FILES[files] if files else None)


def images(repo: str, revision: str, dest: Path, expected: str) -> None:
    """images.zip -> <dest>/images/<item id>.jpg; the archive is removed afterwards."""
    from huggingface_hub import hf_hub_download
    folder = dest / paths.IMAGES
    marker = folder / paths.IMAGES_COMPLETE
    if marker.is_file() and marker.read_text(encoding="utf-8").split()[0] == expected:
        print(f"[IMAGES] already extracted: {marker.read_text(encoding='utf-8').strip()}")
        return
    archive = Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename="images.zip", revision=revision,
                                   local_dir=dest))
    digest = sha256(archive)
    if digest != expected:
        raise SystemExit(f"[ERROR] images.zip SHA-256 {digest} differs from the expected {expected}")
    count = 0
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            # Only images/<item id>.jpg; the archive also holds macOS __MACOSX/ entries.
            parts = info.filename.split("/")
            if info.is_dir() or len(parts) != 2 or parts[0] != "images" or not parts[1].endswith(".jpg"):
                continue
            if not parts[1][:-4].isdigit():
                continue
            (folder / parts[1]).write_bytes(z.read(info))
            count += 1
    marker.write_text(f"{expected} {count} images\n", encoding="utf-8")
    archive.unlink()
    print(f"[IMAGES] extracted {count} images; removed the archive")


def layout(dest: Path) -> int:
    """[OK] or [MISSING] for each file of POLYVORE_REQUIRED; 4 when one is missing."""
    missing = 0
    for name in POLYVORE_REQUIRED:
        print(f"[OK] {name}" if (dest / name).is_file() else f"[MISSING] {name}")
        missing += not (dest / name).is_file()
    if missing:
        print("[ERROR] the downloaded files do not have the expected Polyvore Outfits layout.")
        return 4
    return 0


def compendium(url: str, dest: Path, expected: str) -> None:
    if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
        print("[COMPENDIUM] already downloaded")
        return
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (download script)"})
    data = urllib.request.urlopen(request, timeout=120).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise SystemExit(f"[ERROR] the Compendium file has SHA-256 {digest}, not the pinned {expected}; the site may "
                         "have published a new version")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"[COMPENDIUM] {len(data)} bytes")


def checksums(names: list[str], quiet: bool) -> int:
    bad = 0
    for name in names:
        row = paths.model(name)
        path = paths.REPO_ROOT / row["folder"]
        state = "missing" if not path.is_file() else ("OK" if sha256(path) == row["sha256"] else "different")
        bad += state != "OK"
        if not quiet:
            print(f"[{'CHECK' if state == 'OK' else 'ERROR'}] {row['folder']}: {state}"
                  + ("" if state == "OK" else f" (pinned SHA-256 {row['sha256']})"))
    return 1 if bad else 0


def access(repo: str, revision: str) -> None:
    """auth_check asks whether this account may download the files; model_info alone also succeeds while a Gemma
    access request is still awaiting review."""
    from huggingface_hub import HfApi
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
    try:
        HfApi().model_info(repo, revision=revision)
        HfApi().auth_check(repo)
        print("OK")
    except GatedRepoError as e:
        print("PENDING" if "awaiting a review" in str(e) else "GATED")
    except RepositoryNotFoundError:
        print("NOT_FOUND")
    except Exception as e:  # network, token
        print(f"ERROR {type(e).__name__}: {e}"[:200])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env").add_argument("which", choices=["python", "huggingface_hub"])
    sub.add_parser("layout").add_argument("dest")
    p = sub.add_parser("snapshot")
    for name in ("repo", "revision", "dest"):
        p.add_argument(name)
    p.add_argument("--files", choices=sorted(FILES), help="take only these files of the repository")
    p.add_argument("--dataset", action="store_true", help="a dataset repository")
    p = sub.add_parser("images")
    for name in ("repo", "revision", "dest", "sha256"):
        p.add_argument(name)
    p = sub.add_parser("compendium")
    for name in ("url", "dest", "sha256"):
        p.add_argument(name)
    p = sub.add_parser("checksums")
    p.add_argument("names", nargs="+")
    p.add_argument("--quiet", action="store_true", help="print nothing; only the exit code")
    p = sub.add_parser("access")
    for name in ("repo", "revision"):
        p.add_argument(name)
    args = parser.parse_args()
    if args.cmd == "env":
        versions(args.which)
    elif args.cmd == "layout":
        return layout(Path(args.dest))
    elif args.cmd == "snapshot":
        snapshot(args.repo, args.revision, args.dest, args.files, args.dataset)
    elif args.cmd == "images":
        images(args.repo, args.revision, Path(args.dest), args.sha256)
    elif args.cmd == "compendium":
        compendium(args.url, Path(args.dest), args.sha256)
    elif args.cmd == "checksums":
        return checksums(args.names, args.quiet)
    else:
        access(args.repo, args.revision)
    return 0


if __name__ == "__main__":
    sys.exit(main())
