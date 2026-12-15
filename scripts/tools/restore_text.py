#!/usr/bin/env python3
"""Fill the third-party text back into the published files from your own copies of its sources, and check every file.

The public version is published without two kinds of third-party text. The map (data/restore_map.json) lists the
files of each kind as a layer:
  - polyvore: the Polyvore text. The columns that copy it are empty, and the Polyvore titles quoted in model outputs
    are markers (src/dataprep/polyvore_text.py lists the rules and the markers). Filled back from your Polyvore
    download (--polyvore-root), which must be the one the experiment used (the SHA-256 of its five metadata files).
  - compendium: the activity descriptions of the 2024 Adult Compendium of Physical Activities, markers named by the
    activity code (src/dataprep/compendium_text.py). Filled back from the Compendium rows that
    `src/dataprep/met_list.py --rows FILE` extracts from the Compendium PDF (--compendium-rows); every description
    used must have the SHA-256 that the map keeps. A CSV file is filled cell by cell and written with the writer
    setting the map records, which quotes a description that holds a comma.
The release masked the Compendium descriptions first and the Polyvore text second, so the command undoes the polyvore
layer first. With --polyvore-root alone the Polyvore text is back, the Compendium descriptions stay markers, and every
recorded SHA-256 matches its file (the check of the frozen data passes); with --compendium-rows as well, every file is
restored.

In each layer the command fills the text back into the listed files and puts the layer's restored SHA-256 back into the
files that record the digests of those files (manifests, freeze/SHA256SUMS, ...), with the size where a record keeps the
size beside the digest; every file is checked against the map before it is written. Afterwards every listed file has its
restored SHA-256: the experiment's file, apart from the paths and names that the release replaces in every state
(data/release_fingerprints.tsv). A file is taken on from the state it is in (published, halfway or restored); a file in
no state of the map is reported and left as it is (exit 1).

The listed files come with separate downloads: the repository and each folder of runs/. Every listed file must be
there. With --downloaded-only, a download that is not there is named and skipped and the others are restored; run the
command again once it is there. A download that is only partly there stops the command (an incomplete download or
extraction).

Usage:
    python scripts/tools/restore_text.py --polyvore-root PATH [--compendium-rows FILE]
    ... --map FILE           the map (default data/restore_map.json)
    ... --check-only         change nothing; report the state of every file
    ... --downloaded-only    restore only the downloads that are there
    ... --root DIR           the folder the map's paths are relative to (default: the repository)

Exit 0 if every listed file (with --downloaded-only: of the downloads that are there) ends restored, or without
--compendium-rows with only its Compendium descriptions left as markers; with --check-only, 0 only if every file is
restored. 1 if a file does not get there, 2 if blocked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dataprep import compendium_text as ct  # noqa: E402
from dataprep import polyvore_text as pt  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

DEFAULT_MAP = paths.RESTORE_MAP
MAP_FORMAT = "tors-restore-map/1"
LAYERS = ("polyvore", "compendium")  # in the order the command undoes them
STATES = ("restored now", "already restored", "with Compendium markers", "still published", "different")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_atomic(path: Path, data: bytes) -> None:
    """Replace the file in one step, keeping its permission bits."""
    mode = path.stat().st_mode & 0o7777
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def download_of(path: str) -> str:
    """The download a listed file comes with: its folder of runs/ (release data), else the repository."""
    parts = path.split("/")
    return "/".join(parts[:2]) if len(parts) > 2 and parts[0] == "runs" else "repository"


def files(n: int) -> str:
    return f"{n} file" if n == 1 else f"{n} files"


@dataclass
class Layer:
    """A layer of the map: its entries by path (each with its step: fields, digests or text), the restored digest
    and the published and restored size of every published digest, and its source once given (the Polyvore
    download, or the Compendium descriptions by code)."""
    name: str
    record: dict
    entries: dict[str, dict] = field(default_factory=dict)
    pairs: dict[str, str] = field(default_factory=dict)
    sizes: dict[str, tuple[int, int]] = field(default_factory=dict)
    source: object = None

    def __post_init__(self) -> None:
        if self.name == "polyvore":
            listed = [dict(e, step="fields") for e in self.record["fields"]] + \
                [dict(e, step="digests") for e in sorted(self.record["digests"], key=lambda e: e["level"])]
        else:
            listed = [dict(e, step="text") for e in sorted(self.record["files"], key=lambda e: e["level"])]
        for e in listed:
            self.entries[e["path"]] = e
            self.pairs[e["published_sha256"]] = e["restored_sha256"]
            self.sizes[e["published_sha256"]] = (e["published_bytes"], e["restored_bytes"])


def map_layers(map_path: Path) -> tuple[dict, list[Layer]]:
    """The map and its layers, in the order the command undoes them."""
    if not map_path.is_file():
        stop(STEP, f"map not found: {map_path}")
    m = json.loads(map_path.read_text(encoding="utf-8"))
    if m.get("format") != MAP_FORMAT:
        stop(STEP, f"{map_path} is not a {MAP_FORMAT} file")
    names = [x["name"] for x in m["layers"]]
    if names != [n for n in LAYERS if n in names]:
        stop(STEP, f"{map_path}: layers {names}, not in the order {list(LAYERS)}")
    return m, [Layer(x["name"], x) for x in m["layers"]]


def file_steps(layers: list[Layer]) -> dict[str, list[tuple[Layer, dict]]]:
    """Every listed file with the steps that restore it, in order; stops when the states of the map do not chain."""
    steps: dict[str, list[tuple[Layer, dict]]] = {}
    for layer in layers:
        for path, e in layer.entries.items():
            steps.setdefault(path, []).append((layer, e))
    for path, s in steps.items():
        for (_, e1), (layer, e2) in zip(s, s[1:]):
            if e1["restored_sha256"] != e2["published_sha256"]:
                stop(STEP, f"the map does not chain the states of {path} (layer {layer.name})")
    return steps


def absent_downloads(paths_listed: list[str], root: Path, downloaded_only: bool) -> tuple[dict[str, int], str]:
    """The downloads none of whose listed files is under root (name -> number of files), and the text that names
    them; stops when a download is only partly there, when none is there, or when one is missing without
    --downloaded-only."""
    downloads: dict[str, list[str]] = {}
    for p in paths_listed:
        downloads.setdefault(download_of(p), []).append(p)
    absent = {}
    for name, entry_paths in downloads.items():
        missing = [p for p in entry_paths if not (root / p).is_file()]
        if len(missing) == len(entry_paths):
            absent[name] = len(entry_paths)
        elif missing:
            stop(STEP, f"{name}: {len(missing)} of its {files(len(entry_paths))} missing under {root}, "
                       f"e.g. {missing[0]} (an incomplete download or extraction?)")
    if len(absent) == len(downloads):
        stop(STEP, f"none of the {files(len(paths_listed))} of the map is under {root}")
    skipped = ", ".join(f"{name} ({files(n)})" for name, n in absent.items())
    if absent and not downloaded_only:
        stop(STEP, f"not under {root}: {skipped}. Download what is missing, or restore the other downloads now with "
                   "--downloaded-only")
    return absent, skipped


def checked_polyvore_download(polyvore_root: Path, polyvore_sha256: dict[str, str]) -> pt.Polyvore:
    """The Polyvore download; stops when it is not the one the experiment used (the SHA-256 of its metadata files)."""
    pv = polyvore_root.expanduser().resolve()
    wrong = [f for f, d in polyvore_sha256.items() if not (pv / f).is_file() or sha256(pv / f) != d]
    if wrong:
        stop(STEP, f"the Polyvore download under {pv} is not the one the experiment used: {', '.join(wrong)} "
                   "missing or different")
    return pt.Polyvore(pv)


def checked_compendium_rows(rows: Path, description_sha256: dict[str, str]) -> dict[str, str]:
    """The descriptions by code of the Compendium rows; stops when a description the markers use is missing or is
    not the experiment's (its SHA-256)."""
    if not rows.is_file():
        stop(STEP, f"Compendium rows not found: {rows} (python src/dataprep/met_list.py --rows FILE)")
    found = ct.read_descriptions(rows)
    wrong = sorted(c for c, d in description_sha256.items() if c not in found or ct.description_sha256(found[c]) != d)
    if wrong:
        stop(STEP, f"{rows}: {len(wrong)} of the {len(description_sha256)} activity descriptions the markers use are "
                   f"missing or not the experiment's, e.g. code {wrong[0]}. Extract the rows from the pinned "
                   "Compendium PDF with PyPDF2 3.0.1 and pdftotext (docs/reproduce.md)")
    return found


def restored_bytes(layer: Layer, e: dict, raw: bytes, lengths: tuple[int, ...]) -> bytes:
    """The content of an entry's file after its layer's step: the Polyvore columns and quotes filled, or the layer's
    restored digests and sizes put back (and the Compendium descriptions filled; in a CSV file cell by cell)."""
    if e["step"] == "fields":
        return pt.fill(raw, e["format"], e["columns"], layer.source)
    text = pt.substitute(pt.substitute_sizes(raw.decode("utf-8"), layer.sizes), layer.pairs, lengths)
    if e["step"] != "text":
        return text.encode("utf-8")
    if "format" in e:
        rows = pt.read_content(text.encode("utf-8"), e["format"])
        return pt.write_content([[ct.fill_descriptions(c, layer.source) for c in row] for row in rows], e["format"])
    return ct.fill_descriptions(text, layer.source).encode("utf-8")


@dataclass
class Restoration:
    """What the restoration uses: the folder the map's paths are relative to, whether only to check, and the lengths
    of short digests."""
    root: Path
    check_only: bool
    lengths: tuple[int, ...]


def start_of(path: str, steps: list[tuple[Layer, dict]], how: Restoration) -> int | None:
    """The number of steps already done on a file (len(steps): restored), or None for a file in no state of the map."""
    state = sha256_file(how.root / path)
    if state == steps[-1][1]["restored_sha256"]:
        return len(steps)
    starts = [e["published_sha256"] for _, e in steps]
    return starts.index(state) if state in starts else None


def restore_file(path: str, steps: list[tuple[Layer, dict]], k: int, how: Restoration) -> str:
    """Takes a file from step k through the steps whose layer has its source; its state at the end (STATES)."""
    if k == len(steps):
        return "already restored"
    raw, done = (how.root / path).read_bytes(), k
    for layer, e in steps[k:]:
        if how.check_only or layer.source is None:
            break
        new = restored_bytes(layer, e, raw, how.lengths)
        if sha256_bytes(new) != e["restored_sha256"]:
            print(f"[DIFFERENT] {path}: the file filled in layer {layer.name} does not match the map; not changed "
                  "from there")
            if done > k:
                write_atomic(how.root / path, raw)
            return "different"
        raw, done = new, done + 1
    if done > k:
        write_atomic(how.root / path, raw)
    if done == len(steps):
        return "restored now"
    return "with Compendium markers" if {layer.name for layer, _ in steps[done:]} == {"compendium"} \
        else "still published"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--polyvore-root", type=Path, help="the Polyvore download (needed while Polyvore text is out)")
    ap.add_argument("--compendium-rows", type=Path,
                    help="the Compendium rows of src/dataprep/met_list.py --rows (fills the activity descriptions)")
    ap.add_argument("--map", type=Path, default=DEFAULT_MAP)
    ap.add_argument("--root", type=Path, default=paths.REPO_ROOT)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--downloaded-only", action="store_true",
                    help="restore only the downloads that are there (the repository, each folder of runs/)")
    a = ap.parse_args()

    m, layers = map_layers(a.map)
    steps = file_steps(layers)
    root = a.root.resolve()
    absent, skipped = absent_downloads(sorted(steps), root, a.downloaded_only)
    how = Restoration(root, a.check_only, tuple(m.get("short_digest_lengths", (16, 12))))
    todo = {p: s for p, s in steps.items() if download_of(p) not in absent}
    start = {p: start_of(p, s, how) for p, s in todo.items()}
    pending = {layer.name for p, s in todo.items() if start[p] is not None for layer, _ in s[start[p]:]}
    by_name = {layer.name: layer for layer in layers}
    if not a.check_only:
        if "polyvore" in pending:
            if a.polyvore_root is None:
                stop(STEP, "--polyvore-root is required: files still lack their Polyvore text (or use --check-only)")
            by_name["polyvore"].source = checked_polyvore_download(a.polyvore_root,
                                                                   by_name["polyvore"].record["polyvore_sha256"])
        if a.compendium_rows is not None and "compendium" in by_name:
            by_name["compendium"].source = checked_compendium_rows(
                a.compendium_rows, by_name["compendium"].record["description_sha256"])
    if absent:
        print(f"[SKIPPED] not downloaded: {skipped}")

    count = dict.fromkeys(STATES, 0)
    for p, s in todo.items():
        if start[p] is None:
            print(f"[DIFFERENT] {p}: in no state of the map; not changed")
            count["different"] += 1
        else:
            count[restore_file(p, s, start[p], how)] += 1

    done = count["restored now"] + count["already restored"]
    states = ", ".join(f"{count[s]} {s}" for s in STATES)
    print(f"[RESTORE] {done} of {len(todo)} files in the restored state ({states}) under {root}"
          + (f"; not downloaded, skipped: {skipped}" if absent else ""))
    if count["with Compendium markers"] and not a.check_only:
        print(f"[NOTE] {files(count['with Compendium markers'])} keep the Compendium activity descriptions as markers: "
              "run again with --compendium-rows (docs/reproduce.md)")
    if a.check_only or a.compendium_rows is not None:
        return 0 if done == len(todo) else 1
    return 0 if done + count["with Compendium markers"] == len(todo) else 1


if __name__ == "__main__":
    sys.exit(main())
