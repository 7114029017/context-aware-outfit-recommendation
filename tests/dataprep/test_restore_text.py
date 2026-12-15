#!/usr/bin/env python3
"""Checks for polyvore_text.py, compendium_text.py and restore_text.py on a small synthetic Polyvore download and
Compendium rows (no data download).

Files in every writer setting the public version uses (CSV with and without byte order mark, CRLF and LF; JSON Lines;
JSON lists and objects with indent 2), all five rules, and files that record their digests on two levels (full
digests and 12- and 16-digit prefixes; a manifest whose records keep each file's size beside its digest) are made
published as the release does it (blank + digests and recorded sizes replaced), then:
 1. detect_format finds each file's writer setting; blank and fill give the original bytes back; substitute_sizes
    changes only the size of a flat record with that one digest and the old size; the published manifest records
    the published size and digest of each field file and leaves the record of an unchanged file alone;
 2. the command restores every file byte for byte (exit 0), keeps the permission bits, and a second run only checks;
 3. --check-only changes nothing and reports the published files (exit 1);
 4. another Polyvore download (one title changed) is refused before anything changes (exit 2);
 5. a published file changed by hand is reported and left alone (exit 1), the other files are restored;
 6. a half-restored folder is completed; a missing map, or a download with one of its listed files missing, blocks
    (exit 2); without --polyvore-root the command blocks while Polyvore text is out and only checks a restored
    folder;
 7. files in three downloads (the repository and two folders of runs/), one of them not there: the
    command blocks and names it (exit 2); with --downloaded-only it restores the others byte for byte (also a file
    that records the digest of a file of the missing download) and names the skipped one (exit 0); once that
    download is there, a second run restores it; a download only partly there blocks even with --downloaded-only,
    and so does a folder without any listed file;
 8. quotes of Polyvore names inside model text: marker_for makes a marker for an exact copy and for copies with the
    case, the accents, a plural or singular ending or the characters between the words changed, and none for a word
    that is not a copy; a marker holds no word of the name; files with markers (JSON Lines, a JSON object keyed by
    the quoted text and written with ensure_ascii, a CSV field with quotes, Chinese text around a Latin name, a file
    with markers and an empty column) are published and restored byte for byte by fill and by the command;
 9. Compendium descriptions: the Masker makes a marker for a whole copy, a copy with its first letter's case changed,
    a copy cut after 30 or more characters (also one a model went on with other words), and none for a shorter cut;
    fill_descriptions gives the text back, and a code without a description is an error. Files published in two
    layers (the descriptions first, then the Polyvore text; a file with both, a CSV file masked cell by cell whose
    writer setting still reproduces it, a file that holds a description and records a digest): --check-only tells
    the files with only the descriptions left apart; --compendium-rows alone is blocked while Polyvore text is out;
    --polyvore-root alone gives the state between the layers, whose recorded digests match the files, and names the
    files left (exit 0); rows with a changed or a missing description are refused before anything changes (exit 2);
    --compendium-rows then restores every file byte for byte.

Run: python tests/dataprep/test_restore_text.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dataprep import compendium_text as ct  # noqa: E402
from dataprep import polyvore_text as pt  # noqa: E402
from common import paths  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import check, finish, run  # noqa: E402

COMMAND = HERE.parents[1] / "scripts" / "tools" / "restore_text.py"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------------------------------ synthetic data
OUTFITS = {"101": {"title": "Café, night out", "url_name": "cafe night out"},
           "102": {"title": "", "url_name": "rainy \"day\" look"},
           "103": {"title": "24.7° C summer", "url_name": ""}}
ITEMS = {"1": {"title": "Black boots", "url_name": "black boots"}, "2": {"title": "", "url_name": "red, wool scarf"},
         "3": {"title": "Jeans", "url_name": "jeans"}, "4": {"title": "Linen shirt", "url_name": "linen shirt"},
         "5": {"title": "Sandals", "url_name": "sandals"}, "6": {"title": "Tote “bag”", "url_name": "tote bag"}}
SPLITS = {"train": [{"set_id": "101", "items": [{"item_id": "1", "index": 1}, {"item_id": "2", "index": 2},
                                                {"item_id": "3", "index": 3}]}],
          "valid": [{"set_id": "102", "items": [{"item_id": "4", "index": 1}, {"item_id": "5", "index": 2}]}],
          "test": [{"set_id": "103", "items": [{"item_id": "6", "index": 1}, {"item_id": "1", "index": 2}]}]}


def make_polyvore(root: Path) -> Path:
    (root / "disjoint").mkdir(parents=True)
    (root / "polyvore_outfit_titles.json").write_text(json.dumps(OUTFITS), encoding="utf-8")
    (root / "polyvore_item_metadata.json").write_text(json.dumps(ITEMS), encoding="utf-8")
    for split, outfits in SPLITS.items():
        (root / "disjoint" / f"{split}.json").write_text(json.dumps(outfits), encoding="utf-8")
    return root


def csv_fixture(path: Path, rows: list[list[str]], bom: bool, term: str) -> None:
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator=term).writerows(rows)
    path.write_bytes((("﻿" if bom else "") + buf.getvalue()).encode("utf-8"))


def make_originals(root: Path, pv: pt.Polyvore) -> tuple[list, list]:
    """The experiment's files (restored state); returns the field specs and the digest files with their level."""
    v = pv.value
    rows = [["set_id", "target_item_id", "original_text", "target_item_title", "partial_item_titles", "score"]]
    for sid, iid in (("101", "2"), ("102", "4"), ("103", "6")):
        r = {"set_id": sid, "target_item_id": iid}
        rows.append([sid, iid, v("outfit_text", r), v("item_text", r), v("other_items", r), "0.5"])
    (root / "a").mkdir()
    csv_fixture(root / "a" / "pairs.csv", rows, bom=True, term="\r\n")
    csv_fixture(root / "a" / "titles.csv", [["set_id", "original_title", "n"]] +
              [[s, v("outfit_title", {"set_id": s}), "3"] for s in OUTFITS], bom=False, term="\n")
    lines = [json.dumps({"set_id": s, "original_title": v("outfit_title", {"set_id": s}), "note": "24.7° C"},
                        ensure_ascii=False) for s in OUTFITS]
    (root / "a" / "describe_raw.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cases = [{"set_id": s, "query_color": v("outfit_url", {"set_id": s}), "rank": i} for i, s in enumerate(OUTFITS)]
    (root / "a" / "cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    keyed = {s: {"set_id": s, "current_original_text": v("outfit_text", {"set_id": s})} for s in OUTFITS}
    (root / "a" / "keyed.json").write_text(json.dumps(keyed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fields = [("a/pairs.csv", {"original_text": "outfit_text", "target_item_title": "item_text",
                               "partial_item_titles": "other_items"}),
              ("a/titles.csv", {"original_title": "outfit_title"}),
              ("a/describe_raw.jsonl", {"original_title": "outfit_title"}),
              ("a/cases.json", {"query_color": "outfit_url"}),
              ("a/keyed.json", {"current_original_text": "outfit_text"})]
    d = {rel: sha((root / rel).read_bytes()) for rel, _ in fields}
    (root / "b").mkdir()
    (root / "b" / "SHA256SUMS").write_text("".join(f"{d[rel]}  {rel}\n" for rel, _ in fields), encoding="utf-8")
    records = [{"path": rel, "bytes": (root / rel).stat().st_size, "sha256": d[rel]} for rel in ("a/pairs.csv",
                                                                                                  "a/keyed.json")]
    records.append({"path": "x/unchanged.txt", "bytes": len(d["a/pairs.csv"]), "sha256": "1" * 64})
    (root / "b" / "manifest.json").write_text(json.dumps({"pairs_sha256": d["a/pairs.csv"], "other": "0" * 64,
                                                          "files": records}, indent=1) + "\n", encoding="utf-8")
    (root / "b" / "summary.md").write_text(f"pairs `{d['a/pairs.csv'][:12]}…`, cases {d['a/cases.json'][:16]}, "
                                           f"not a digest {d['a/cases.json'][:12]}ab\n", encoding="utf-8")
    sums = sha((root / "b" / "SHA256SUMS").read_bytes())
    man = sha((root / "b" / "manifest.json").read_bytes())
    (root / "c").mkdir()
    (root / "c" / "freeze_manifest.json").write_text(json.dumps({"sha256sums": sums}) + "\n", encoding="utf-8")
    (root / "c" / "report.json").write_text(json.dumps({"manifest": man[:12], "pairs": d["a/pairs.csv"]}) + "\n",
                                            encoding="utf-8")
    digests = [("b/SHA256SUMS", 1), ("b/manifest.json", 1), ("b/summary.md", 1),
               ("c/freeze_manifest.json", 2), ("c/report.json", 2)]
    return fields, digests


def make_downloads(root: Path, pv: pt.Polyvore) -> tuple[list, list]:
    """Files of three downloads (restored state): the repository, runs/r1 and runs/r2. The
    repository's SHA256SUMS also records the file of r1."""
    v = pv.value
    runs = root / "runs"
    for folder in (root / "a", runs / "r1", runs / "r2"):
        folder.mkdir(parents=True)
    csv_fixture(root / "a" / "titles.csv", [["set_id", "original_title"]] +
              [[s, v("outfit_title", {"set_id": s})] for s in OUTFITS], bom=False, term="\n")
    csv_fixture(runs / "r1" / "pairs.csv", [["set_id", "target_item_id", "target_item_title"]] +
              [[s, i, v("item_text", {"set_id": s, "target_item_id": i})] for s, i in (("101", "2"), ("102", "4"))],
              bom=True, term="\r\n")
    csv_fixture(runs / "r2" / "texts.csv", [["set_id", "original_text"]] +
              [[s, v("outfit_text", {"set_id": s})] for s in OUTFITS], bom=False, term="\n")
    fields = [("a/titles.csv", {"original_title": "outfit_title"}),
              ("runs/r1/pairs.csv", {"target_item_title": "item_text"}),
              ("runs/r2/texts.csv", {"original_text": "outfit_text"})]
    d = {rel: sha((root / rel).read_bytes()) for rel, _ in fields}
    (root / "a" / "SHA256SUMS").write_text("".join(f"{d[rel]}  {rel}\n" for rel, _ in fields[:2]), encoding="utf-8")
    (runs / "r2" / "manifest.json").write_text(json.dumps({"texts": d["runs/r2/texts.csv"]}) + "\n",
                                               encoding="utf-8")
    return fields, [("a/SHA256SUMS", 1), ("runs/r2/manifest.json", 1)]


def marked(raw: bytes, fmt: dict, quotes: list, pv: pt.Polyvore) -> bytes:
    """raw with every quote (written text, ref, first word, last word) replaced by its marker in every string."""
    marks = {}
    for written, ref, first, last in quotes:
        kind, ident, field = ref[0], ref[1:ref.index(".")], ref[-1]
        marks[written] = pt.marker_for(written, ref, pv.name(kind, ident, field), first, last)
        assert marks[written] is not None, (written, ref)

    def change(text: str) -> str:
        for written, marker in marks.items():
            text = text.replace(written, marker)
        return text
    return pt.write_content(pt.map_strings(pt.read_content(raw, fmt), change), fmt)


def restore_map(*layers: dict) -> dict:
    """The map of the given layers, in the order the restore undoes them."""
    return {"format": "tors-restore-map/1", "short_digest_lengths": [16, 12], "layers": list(layers)}


def publish(root: Path, polyvore_root: Path, fields: list, digests: list) -> dict:
    """What the release does for the Polyvore text: blank the fields, replace the quotes by markers, put the published
    digests into the files that record them; the map's polyvore layer. A field entry is (path, columns) or (path,
    columns, quotes)."""
    out = {"name": "polyvore", "polyvore_sha256": {f: sha((polyvore_root / f).read_bytes()) for f in pt.POLYVORE_FILES},
           "fields": [], "digests": []}
    pv = pt.Polyvore(polyvore_root)
    pairs, size = {}, {}
    for rel, columns, *quotes in fields:
        p = root / rel
        raw = p.read_bytes()
        fmt = pt.detect_format(p)
        pub = pt.blank(raw, fmt, columns) if columns else raw
        if quotes:
            pub = marked(pub, fmt, quotes[0], pv)
        out["fields"].append({"path": rel, "format": fmt, "columns": columns, "restored_sha256": sha(raw),
                              "published_sha256": sha(pub), "restored_bytes": len(raw), "published_bytes": len(pub)})
        pairs[sha(raw)] = sha(pub)
        size.update({sha(raw): len(raw), sha(pub): len(pub)})
        p.write_bytes(pub)
    for rel, level in sorted(digests, key=lambda x: x[1]):
        p = root / rel
        raw = p.read_bytes()
        sizes = {old: (size[old], size[new]) for old, new in pairs.items()}
        pub = pt.substitute(pt.substitute_sizes(raw.decode("utf-8"), sizes), pairs).encode("utf-8")
        out["digests"].append({"path": rel, "level": level, "restored_sha256": sha(raw), "published_sha256": sha(pub),
                               "restored_bytes": len(raw), "published_bytes": len(pub)})
        pairs[sha(raw)] = sha(pub)
        size.update({sha(raw): len(raw), sha(pub): len(pub)})
        p.write_bytes(pub)
    return out


def tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def made_and_published(tmp: Path, name: str, make, pv: pt.Polyvore, pv_root: Path) -> tuple:
    """The files make() writes (restored state) under tmp/<name>_original, their published copy under
    tmp/<name>_published and its map tmp/<name>_map.json; returns the field specs, the original bytes, the copy, the
    map file and the copy's bytes."""
    original = tmp / f"{name}_original"
    fields, digests = make(original, pv)
    before = tree(original)
    published = tmp / f"{name}_published"
    shutil.copytree(original, published)
    map_file = tmp / f"{name}_map.json"
    map_file.write_text(json.dumps(restore_map(publish(published, pv_root, fields, digests)), indent=1),
                        encoding="utf-8")
    return fields, before, published, map_file, tree(published)


def round_trip_checks(original: Path, fields: list, before: dict, pv: pt.Polyvore) -> dict:
    """detect_format on the five kinds of file, blank then fill byte for byte, all five rules; returns the formats."""
    expected = {"a/pairs.csv": {"kind": "csv", "bom": True, "lineterminator": "\r\n"},
                "a/titles.csv": {"kind": "csv", "bom": False, "lineterminator": "\n"},
                "a/describe_raw.jsonl": {"kind": "jsonl", "ensure_ascii": False},
                "a/cases.json": {"kind": "json", "indent": 2, "ensure_ascii": False, "trail": ""},
                "a/keyed.json": {"kind": "json", "indent": 2, "ensure_ascii": False, "trail": "\n"}}
    found = {rel: pt.detect_format(original / rel) for rel, _ in fields}
    check("detect_format: CSV with/without BOM, CRLF/LF; JSON Lines; JSON list and object", found == expected,
          str(found))
    round_trip = all(pt.fill(pt.blank(before[rel], found[rel], cols), found[rel], cols, pv) == before[rel]
                     for rel, cols in fields)
    check("blank then fill gives every original byte for byte", round_trip)
    rules_used = {r for _, cols in fields for r in cols.values()}
    check("all five rules are exercised", rules_used == set(pt.RULES), str(sorted(rules_used)))
    return found


def published_copy(tmp: Path, original: Path, pv_root: Path, fields: list, digests: list, before: dict,
                   found: dict) -> tuple[Path, Path, dict]:
    """The published copy of the originals and its map; returns the copy, the map file and the copy's bytes."""
    published = tmp / "published"
    shutil.copytree(original, published)
    mp = restore_map(publish(published, pv_root, fields, digests))
    map_file = tmp / paths.RESTORE_MAP.name
    map_file.write_text(json.dumps(mp, indent=1, ensure_ascii=False), encoding="utf-8")
    pub_tree = tree(published)
    check("published files differ from the originals (fields empty, digests replaced)",
          all(pub_tree[rel] != before[rel] for rel, _ in fields + digests))
    check("published fields are empty", all(
        all(x == "" for x in pt._csv_read(pub_tree["a/titles.csv"].decode(), found["a/titles.csv"])[1:][i][1:2])
        for i in range(3)))
    return published, map_file, pub_tree


def size_substitution_checks() -> None:
    """substitute_sizes on small JSON texts: which sizes beside a digest change."""
    d1, d3 = "a" * 64, "c" * 64
    unit = {
        "a record of a file (path, bytes, sha256) with the old size: size changed":
            (f'{{"path":"x","bytes":5,"sha256":"{d1}"}}', {d1: (5, 17)}, f'{{"path":"x","bytes":17,"sha256":"{d1}"}}'),
        "a record whose size is not the old size: left alone":
            (f'{{"path":"x","bytes":6,"sha256":"{d1}"}}', {d1: (5, 17)}, f'{{"path":"x","bytes":6,"sha256":"{d1}"}}'),
        "a size beside a digest under another name (data_freeze_manifest.json: total bytes, sha256sums_sha256): "
        "left alone":
            (f'{{"files":3,"bytes":5,"sha256sums_sha256":"{d1}"}}', {d1: (5, 17)},
             f'{{"files":3,"bytes":5,"sha256sums_sha256":"{d1}"}}'),
        "a record without a path: left alone":
            (f'{{"bytes":5,"sha256":"{d1}"}}', {d1: (5, 17)}, f'{{"bytes":5,"sha256":"{d1}"}}'),
        "records in a list: only the record of that digest changes, not the object around the list":
            (f'{{"path":"o","bytes":5,"r":[{{"path":"x","bytes":5,"sha256":"{d1}"}},{{"path":"y","bytes":5,'
             f'"sha256":"{d3}"}}]}}', {d1: (5, 17)},
             f'{{"path":"o","bytes":5,"r":[{{"path":"x","bytes":17,"sha256":"{d1}"}},{{"path":"y","bytes":5,'
             f'"sha256":"{d3}"}}]}}'),
        "a record with nested members (the preflight inventories): its own size changes, the nested one not":
            (f'{{"path":"x","bytes":5,"sha256":"{d1}","content":{{"rows":2,"columns":["a"],"bytes":5}}}}',
             {d1: (5, 17)},
             f'{{"path":"x","bytes":17,"sha256":"{d1}","content":{{"rows":2,"columns":["a"],"bytes":5}}}}'),
        "braces and an escaped quote inside a string do not count":
            ('{"path":"x \\" } {","bytes":5,"sha256":"%s"}' % d1, {d1: (5, 17)},
             '{"path":"x \\" } {","bytes":17,"sha256":"%s"}' % d1),
        "a 64-digit run inside a longer hex run is not a digest: left alone":
            (f'{{"path":"x","bytes":5,"sha256":"{d1}f"}}', {d1: (5, 17)}, f'{{"path":"x","bytes":5,"sha256":"{d1}f"}}'),
        "two records of the same digest: both change":
            (f'[{{"path":"x","bytes":5,"sha256":"{d1}"}},{{"path":"z","bytes":5,"sha256":"{d1}"}}]', {d1: (5, 17)},
             f'[{{"path":"x","bytes":17,"sha256":"{d1}"}},{{"path":"z","bytes":17,"sha256":"{d1}"}}]'),
    }
    for name, (text, sizes, want) in unit.items():
        got = pt.substitute_sizes(text, sizes)
        check("substitute_sizes: " + name, got == want, got)


def published_manifest_checks(pub_tree: dict, before: dict) -> None:
    """The published manifest holds the published sizes and digests; what the release does not change stays."""
    man_pub = json.loads(pub_tree["b/manifest.json"])
    rec = {r["path"]: r for r in man_pub["files"]}
    field_files = ("a/pairs.csv", "a/keyed.json")
    check("published manifest: each field file's record holds its published size and digest",
          all(rec[k]["bytes"] == len(pub_tree[k]) and rec[k]["sha256"] == sha(pub_tree[k])
              and len(pub_tree[k]) != len(before[k]) for k in field_files),
          str({k: (rec[k]["bytes"], len(pub_tree[k]), len(before[k])) for k in field_files}))
    check("published manifest: the record of a file the release does not change is left alone (its size equals "
          "the old size of a/pairs.csv)", rec["x/unchanged.txt"] == json.loads(before["b/manifest.json"])["files"][2])
    check("the 12-digit run that is longer than a digest prefix is left alone",
          "ab\n" in pub_tree["b/summary.md"].decode() and before["b/summary.md"].decode().split()[-1]
          == pub_tree["b/summary.md"].decode().split()[-1])


def restore_command_checks(tmp: Path, original: Path, published: Path, map_file: Path, pub_tree: dict, before: dict,
                           pv_root: Path) -> None:
    """restore_text.py on the published copy: check only, another download, the restore, a half-restored folder, a
    file changed by hand and the cases it refuses."""
    # 3. check only
    p = run(COMMAND, "--map", str(map_file), "--root", str(published), "--check-only")
    check("--check-only: exit 1, published files reported, nothing changed",
          p.returncode == 1 and "0 of 10 files in the restored state" in p.stdout and "10 still published" in p.stdout
          and tree(published) == pub_tree, p.stdout + p.stderr)

    # 4. another Polyvore download
    other_pv = tmp / "polyvore_other"
    shutil.copytree(pv_root, other_pv)
    titles = json.loads((other_pv / "polyvore_outfit_titles.json").read_text(encoding="utf-8"))
    titles["101"]["title"] = "Cafe, night out"
    (other_pv / "polyvore_outfit_titles.json").write_text(json.dumps(titles), encoding="utf-8")
    p = run(COMMAND, "--map", str(map_file), "--root", str(published), "--polyvore-root", str(other_pv))
    check("another Polyvore download: blocked (exit 2), nothing changed",
          p.returncode == 2 and "polyvore_outfit_titles.json" in p.stderr and tree(published) == pub_tree, p.stderr)

    # 2. restore
    half = tmp / "half"
    shutil.copytree(published, half)
    p = run(COMMAND, "--map", str(map_file), "--root", str(published), "--polyvore-root", str(pv_root))
    check("restore: exit 0, 10 of 10 files restored", p.returncode == 0 and "10 of 10 files in the restored state"
          in p.stdout and "10 restored now" in p.stdout, p.stdout + p.stderr)
    check("restore: every file byte-identical to the experiment's file", tree(published) == before)
    check("restore: permission bits kept", (published / "a" / "pairs.csv").stat().st_mode & 0o777 == 0o640,
          oct((published / "a" / "pairs.csv").stat().st_mode & 0o777))
    p = run(COMMAND, "--map", str(map_file), "--root", str(published), "--polyvore-root", str(pv_root))
    check("second run: only checks (10 already restored), exit 0",
          p.returncode == 0 and "10 already restored" in p.stdout and tree(published) == before, p.stdout)

    # 6. half-restored folder: two fields and one digest file already restored
    for rel in ("a/pairs.csv", "a/cases.json", "b/manifest.json"):
        (half / rel).write_bytes(before[rel])
    p = run(COMMAND, "--map", str(map_file), "--root", str(half), "--polyvore-root", str(pv_root))
    check("half-restored folder: completed (7 restored now, 3 already), identical",
          p.returncode == 0 and "7 restored now, 3 already restored" in p.stdout and tree(half) == before, p.stdout)

    # 5. a published file changed by hand
    changed = tmp / "changed"
    shutil.copytree(original, changed)
    for rel, data in pub_tree.items():
        (changed / rel).write_bytes(data)
    edited = pub_tree["a/titles.csv"].replace(b"3", b"4", 1)
    (changed / "a" / "titles.csv").write_bytes(edited)
    p = run(COMMAND, "--map", str(map_file), "--root", str(changed), "--polyvore-root", str(pv_root))
    after = tree(changed)
    check("a file changed by hand: reported, left alone, exit 1; the other 9 files restored",
          p.returncode == 1 and "[DIFFERENT] a/titles.csv" in p.stdout and after["a/titles.csv"] == edited
          and all(after[k] == before[k] for k in before if k != "a/titles.csv"), p.stdout)

    # 6. blocked
    p = run(COMMAND, "--map", str(tmp / "nothing.json"), "--root", str(published), "--polyvore-root", str(pv_root))
    check("missing map: blocked (exit 2)", p.returncode == 2 and "map not found" in p.stderr, p.stderr)
    (half / "c" / "report.json").unlink()
    p = run(COMMAND, "--map", str(map_file), "--root", str(half), "--polyvore-root", str(pv_root))
    check("a download with one listed file missing: blocked (exit 2), the file named",
          p.returncode == 2 and "repository: 1 of its 10 files missing" in p.stderr and "c/report.json" in p.stderr,
          p.stderr)
    nopv = tmp / "no_polyvore_root"
    shutil.copytree(original, nopv)
    for rel, data in pub_tree.items():
        (nopv / rel).write_bytes(data)
    p = run(COMMAND, "--map", str(map_file), "--root", str(nopv))
    check("no --polyvore-root while Polyvore text is out: blocked (exit 2), nothing changed",
          p.returncode == 2 and "--polyvore-root is required" in p.stderr and tree(nopv) == pub_tree, p.stderr)
    p = run(COMMAND, "--map", str(map_file), "--root", str(published))
    check("no --polyvore-root on a restored folder: only checks (exit 0)",
          p.returncode == 0 and "10 already restored" in p.stdout, p.stdout + p.stderr)


def partial_download_checks(tmp: Path, pv: pt.Polyvore, pv_root: Path) -> None:
    """A release downloaded in parts: the repository with some of its downloads (--downloaded-only)."""
    # 7. downloads
    _, dl_before, dl_published, dl_map, dl_pub = made_and_published(tmp, "dl", make_downloads, pv, pv_root)
    r1 = "runs/r1/pairs.csv"
    check("downloads: the repository's SHA256SUMS records the file of r1 (published digest)",
          sha(dl_pub[r1]) in dl_pub["a/SHA256SUMS"].decode()
          and sha(dl_before[r1]) not in dl_pub["a/SHA256SUMS"].decode())
    partial = tmp / "dl_without_r1"
    shutil.copytree(dl_published, partial)
    shutil.rmtree(partial / "runs" / "r1")
    without_r1 = tree(partial)
    p = run(COMMAND, "--map", str(dl_map), "--root", str(partial), "--polyvore-root", str(pv_root))
    check("a download not there: blocked (exit 2), named with --downloaded-only as the way on, nothing changed",
          p.returncode == 2 and "runs/r1 (1 file)" in p.stderr and "--downloaded-only" in p.stderr
          and tree(partial) == without_r1, p.stderr)
    p = run(COMMAND, "--map", str(dl_map), "--root", str(partial), "--check-only", "--downloaded-only")
    check("--check-only --downloaded-only: the 4 files there reported as published (exit 1), nothing changed",
          p.returncode == 1 and "0 of 4 files in the restored state" in p.stdout and "4 still published" in p.stdout
          and tree(partial) == without_r1, p.stdout + p.stderr)
    p = run(COMMAND, "--map", str(dl_map), "--root", str(partial), "--polyvore-root", str(pv_root), "--downloaded-only")
    after = tree(partial)
    check("--downloaded-only: the other downloads restored byte for byte (exit 0), the skipped one named",
          p.returncode == 0 and "4 of 4 files in the restored state" in p.stdout
          and "skipped: runs/r1 (1 file)" in p.stdout
          and after == {k: b for k, b in dl_before.items() if k != r1}, p.stdout + p.stderr)
    check("--downloaded-only: the repository's SHA256SUMS records the restored digest of the skipped r1 file",
          after["a/SHA256SUMS"] == dl_before["a/SHA256SUMS"] and sha(dl_before[r1]) in after["a/SHA256SUMS"].decode())
    (partial / "runs" / "r1").mkdir()
    (partial / r1).write_bytes(dl_pub[r1])
    p = run(COMMAND, "--map", str(dl_map), "--root", str(partial), "--polyvore-root", str(pv_root))
    check("the download added later: restored by a second run (1 restored now, 4 already), all identical",
          p.returncode == 0 and "1 restored now, 4 already restored" in p.stdout and tree(partial) == dl_before,
          p.stdout + p.stderr)
    half_dl = tmp / "dl_half_r2"
    shutil.copytree(dl_published, half_dl)
    (half_dl / "runs" / "r2" / "manifest.json").unlink()
    p = run(COMMAND, "--map", str(dl_map), "--root", str(half_dl), "--polyvore-root", str(pv_root), "--downloaded-only")
    check("a download only partly there: blocked even with --downloaded-only (exit 2), nothing changed",
          p.returncode == 2 and "runs/r2: 1 of its 2 files missing" in p.stderr
          and tree(half_dl) == {k: b for k, b in dl_pub.items() if k != "runs/r2/manifest.json"},
          p.stderr)
    empty = tmp / "dl_empty"
    empty.mkdir()
    p = run(COMMAND, "--map", str(dl_map), "--root", str(empty), "--polyvore-root", str(pv_root), "--downloaded-only")
    check("a folder without any listed file: blocked (exit 2)",
          p.returncode == 2 and "none of the 5 files of the map" in p.stderr, p.stderr)


MARKER_UNITS = [  # written, name, first, last, the marker's recorded changes ("" = an exact copy), None = no marker
    ("Café, night out", "Café, night out", 1, 3, ""),
    ("CAFÉ, NIGHT OUT", "Café, night out", 1, 3, ";w=u,u,u"),
    ("Cafe night-out", "Café, night out", 1, 3, ";w==A,=,=;s=%20.%2D"),
    ("night outs", "Café, night out", 2, 3, ";w==,=~0+s"),
    ("black boot", "Black boots", 1, 2, ";w=l,=~1"),
    ("berries", "Berry tart", 1, 1, ";w=l~1+ies"),
    ("bLACK", "Black boots", 1, 1, ";w=x01111"),
    ("Zara", "Ｚａｒａ coat", 1, 1, ";w==A"),
    ("rainy \"day\" look", "rainy \"day\" look", 1, 3, ""),
    ("knives", "Knife", 1, 1, ";w=l~2+ves"),
    ("derbies", "suede derbys", 2, 2, ";w==~2+ies"),
    ("boats", "Black boots", 2, 2, None),
    ("blue boots", "Black boots", 1, 2, None),
    ("Black", "Black boots", 0, 1, None),
    ("Black boots", "Black boots", 1, 3, None),
    (" Black", "Black boots", 1, 1, None),
]


def marker_unit_checks() -> None:
    """marker_for and quote_of on single quotes."""
    for written, name, first, last, want in MARKER_UNITS:
        got = pt.marker_for(written, "o9.t", name, first, last)
        expected = None if want is None else f"{{{{pv:o9.t:{first}-{last}{want}}}}}"
        back = pt.quote_of(pt.MARKER.fullmatch(got), name) if got else None
        check(f"marker_for({written!r} from words {first}-{last} of {name!r})", got == expected
              and (got is None or back == written), f"{got} -> {back!r}")
    m = pt.marker_for("black boot", "i1.t", "Black boots", 1, 2)
    check("a marker holds no word of the name", not any(w.lower() in m.lower() for w in ("black", "boot")), m)
    check("WORD: letters of any script and digits; Chinese characters and the degree sign separate words",
          pt.WORD.findall("我喜歡Black boots的感覺 café naïve e\u0301t 21.5° C")
          == ["Black", "boots", "café", "naïve", "e\u0301t", "21", "5", "C"])


def make_marker_files(root: Path, pv: pt.Polyvore) -> tuple[list, list]:
    """Model text that quotes Polyvore names (restored state), in the writer settings of the data folder."""
    (root / "m").mkdir(parents=True)
    raw = [{"set_id": "101", "raw_text": "A CAFÉ, NIGHT OUT look with black boot accents.", "title": "Cafe night-out",
            "original_title": pv.value("outfit_title", {"set_id": "101"})},
           {"set_id": "102", "raw_text": "Rainy \"day\" look: linen shirts and sandals.", "title": "",
            "original_title": pv.value("outfit_title", {"set_id": "102"})}]
    (root / "m" / "describe_raw.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in raw) + "\n", encoding="utf-8")
    scores = [{"id": "103", "feedback": "The tote “bag” suits a 24.7° C summer day, 25° C at noon.", "score": 4}]
    (root / "m" / "scores.json").write_text(json.dumps(scores, indent=2, ensure_ascii=True), encoding="utf-8")
    csv_fixture(root / "m" / "frame.csv", [["set_id", "generated_title", "original_text"],
                                          ["102", "Wet weather: rainy \"day\" look, 12° C",
                                           pv.value("outfit_text", {"set_id": "102"})]], bom=True, term="\r\n")
    translations = {"text": {"A CAFÉ, NIGHT OUT look with black boot accents.": "我喜歡Black boots的感覺"}}
    (root / "m" / "translations.json").write_text(json.dumps(translations, indent=1, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    cafe = [("CAFÉ, NIGHT OUT", "o101.t", 1, 3), ("black boot", "i1.t", 1, 2)]
    fields = [("m/describe_raw.jsonl", {"original_title": "outfit_title"},
               cafe + [("Cafe night-out", "o101.t", 1, 3), ("Rainy \"day\" look", "o102.u", 1, 3),
                       ("linen shirts", "i4.t", 1, 2)]),
              ("m/scores.json", {}, [("tote “bag", "i6.t", 1, 2), ("24.7° C summer", "o103.t", 1, 4)]),
              ("m/frame.csv", {"original_text": "outfit_text"}, [("rainy \"day\" look", "o102.u", 1, 3)]),
              ("m/translations.json", {}, cafe + [("Black boots", "i1.t", 1, 2)])]
    d = {rel: sha((root / rel).read_bytes()) for rel, *_ in fields}
    (root / "m" / "SHA256SUMS").write_text("".join(f"{d[rel]}  {rel}\n" for rel, *_ in fields), encoding="utf-8")
    return fields, [("m/SHA256SUMS", 1)]


def marker_checks(tmp: Path, pv: pt.Polyvore, pv_root: Path) -> None:
    """Quotes of Polyvore names in model text: published as markers, restored byte for byte."""
    marker_unit_checks()
    fields, before, published, map_file, pub = made_and_published(tmp, "mk", make_marker_files, pv, pv_root)
    names = ("café", "cafe", "night", "boot", "rainy", "linen", "tote", "summer")
    left = {rel: [w for w in names if w in pub[rel].decode("utf-8").lower()] for rel, *_ in fields}
    check("markers: no quoted word is left in the published files", not any(left.values()), str(left))
    check("markers: the JSON written with ensure_ascii keeps its escapes and the markers are plain ASCII",
          pub["m/scores.json"].isascii() and b"{{pv:i6.t:1-2;w=l,=}}\\u201d" in pub["m/scores.json"]
          and b"25\\u00b0 C" in pub["m/scores.json"], pub["m/scores.json"].decode())
    check("markers: the Chinese text around a Latin name is kept",
          "我喜歡{{pv:i1.t:1-2}}的感覺" in pub["m/translations.json"].decode("utf-8"))
    filled = {rel: pt.fill(pub[rel], pt.detect_format(published / rel), columns, pv) for rel, columns, *_ in fields}
    check("markers: fill gives every original byte for byte (with and without an empty column)",
          all(filled[rel] == before[rel] for rel in filled), str([r for r in filled if filled[r] != before[r]]))
    p = run(COMMAND, "--map", str(map_file), "--root", str(published), "--polyvore-root", str(pv_root))
    check("markers: the command restores every file byte for byte (5 of 5, exit 0)",
          p.returncode == 0 and "5 of 5 files in the restored state" in p.stdout and tree(published) == before,
          p.stdout + p.stderr)


# ------------------------------------------------------------------------------------------ Compendium descriptions
ROWS = {  # synthetic Compendium rows (code: description), not the Compendium's text
    "90010": "Lantern parade, walking slowly, holding a paper lantern",
    "90020": "Sitting at an open-air concert, listening, clapping now and then",
    "90030": "kite repair, general",
    "90040": "Rowing, leisure",
    "90050": "Lantern parade, walking slowly, holding a paper lamp",
}
CHOSEN = {ROWS[c]: c for c in ("90010", "90020", "90030", "90040")}  # 90050 was chosen by no MET step
LANTERN, CONCERT, KITE, ROWING = (ROWS[c] for c in ("90010", "90020", "90030", "90040"))


def rows_file(path: Path, rows: dict[str, str]) -> Path:
    """Compendium rows in the format of src/dataprep/met_list.py --rows."""
    entries = [{"MajorHeading": "Test", "ActivityCode": c, "METValue": 1.0, "ActivityDescription": d}
               for c, d in rows.items()]
    path.write_bytes(json.dumps(entries, ensure_ascii=False, indent=2).replace("\n", "\r\n").encode("utf-8"))
    return path


def masker_unit_checks() -> None:
    """Masker.mask and fill_descriptions on single texts."""
    m = ct.Masker(CHOSEN)
    lamp = len(os.path.commonprefix([LANTERN, ROWS["90050"]]))
    units = {  # written -> published
        LANTERN: "{{met:90010}}",
        "l" + LANTERN[1:]: "{{met:90010;c=l}}",
        KITE: "{{met:90030}}",
        "K" + KITE[1:]: "{{met:90030;c=u}}",
        CONCERT[:60]: "{{met:90020;n=60}}",
        "C" + KITE[1:] + "!": "C" + KITE[1:] + "!",
        ROWS["90050"]: "{{met:90010;n=%d}}%s" % (lamp, ROWS["90050"][lamp:]),
        LANTERN[:29]: LANTERN[:29],
        LANTERN[:30] + "x": "{{met:90010;n=30}}x",
        f'PART B: {{"activity": "{ROWING}"}}, then {ROWING[:14]}': 'PART B: {"activity": "{{met:90040}}"}, then '
                                                                  + ROWING[:14],
    }
    for written, want in units.items():
        got, n = m.mask(written)
        check(f"Masker.mask({written[:40]!r})", got == want and ct.fill_descriptions(got, ROWS) == written, f"{got!r}")
    check("a marker holds no word of the description", not any(w in m.mask(LANTERN)[0].lower()
                                                                for w in ("lantern", "parade")))
    try:
        m.mask("{{met:90010}} and " + LANTERN)
        check("a text that already holds a marker is refused", False)
    except ValueError:
        check("a text that already holds a marker is refused", True)
    try:
        ct.fill_descriptions("{{met:90099}}", ROWS)
        check("fill_descriptions: a code without a description is an error", False)
    except KeyError:
        check("fill_descriptions: a code without a description is an error", True)


def make_compendium_files(root: Path, pv: pt.Polyvore) -> tuple[list, list, list]:
    """Files with Compendium descriptions (restored state): MET records, descriptions with Polyvore titles too, model
    answers, a report that cuts long descriptions, SHA256SUMS of them, and a manifest that holds a description and
    the digest of SHA256SUMS. Returns the Compendium layer's files (path, level), the Polyvore fields and digests."""
    (root / "c").mkdir(parents=True)
    acts = {"101": LANTERN, "102": KITE, "103": CONCERT}
    (root / "c" / "met_progress.jsonl").write_text("".join(json.dumps({"set_id": s, "activity": a, "met_value": 2.0})
                                                           + "\n" for s, a in acts.items()), encoding="utf-8")
    (root / "c" / "describe_raw.jsonl").write_text("".join(json.dumps(
        {"set_id": s, "activity": a, "original_title": pv.value("outfit_title", {"set_id": s})}, ensure_ascii=False)
        + "\n" for s, a in acts.items()), encoding="utf-8")
    answers = [{"set_id": "101", "raw_text": 'PART B: {"activity": "%s"}' % ("l" + LANTERN[1:]),
                "parsed_activity": ROWS["90050"]},
               {"set_id": "102", "raw_text": 'PART B: {"activity": "%s"}' % ("K" + KITE[1:]), "parsed_activity": KITE}]
    (root / "c" / "raw.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers), encoding="utf-8")
    (root / "c" / "summary.md").write_text(f"| {CONCERT[:60]} | 1.3 |\n| {ROWING} | 2.0 |\ntop: {LANTERN[:40]}\n",
                                           encoding="utf-8")
    csv_fixture(root / "c" / "frame.csv", [["set_id", "activity", "original_title"]] + [
        [s, a, pv.value("outfit_title", {"set_id": s})] for s, a in (("101", ROWING), ("103", CONCERT))], True, "\r\n")
    texts = ["c/met_progress.jsonl", "c/describe_raw.jsonl", "c/raw.jsonl", "c/summary.md", "c/frame.csv"]
    (root / "c" / "SHA256SUMS").write_text("".join(f"{sha((root / r).read_bytes())}  {r}\n" for r in texts),
                                           encoding="utf-8")
    (root / "c" / "freeze_manifest.json").write_text(json.dumps(
        {"top_activity": LANTERN, "sha256sums": sha((root / "c" / "SHA256SUMS").read_bytes())}) + "\n",
        encoding="utf-8")
    listed = [(r, 0) for r in texts] + [("c/SHA256SUMS", 1), ("c/freeze_manifest.json", 2)]
    return (listed, [("c/describe_raw.jsonl", {"original_title": "outfit_title"}),
                     ("c/frame.csv", {"original_title": "outfit_title"})],
            [("c/SHA256SUMS", 1), ("c/freeze_manifest.json", 2)])


def publish_compendium(root: Path, listed: list) -> dict:
    """What the release does first: the chosen descriptions become markers (in a CSV file cell by cell, written with
    its writer setting) and the files that record the digests of changed files get the published digests, level by
    level (a file may have both); the map's compendium layer."""
    masker = ct.Masker(CHOSEN)
    pairs, size, entries, used = {}, {}, [], set()
    for rel, level in sorted(listed, key=lambda x: x[1]):
        p = root / rel
        raw = p.read_bytes()
        fmt = pt.detect_format(p) if p.suffix == ".csv" else None
        if fmt:
            rows = [[masker.mask(c)[0] for c in row] for row in pt.read_content(raw, fmt)]
            text = pt.write_content(rows, fmt).decode("utf-8")
            n = sum(c.count("{{met:") for row in rows for c in row)
        else:
            text, n = masker.mask(raw.decode("utf-8"))
        sizes = {old: (size[old], size[new]) for old, new in pairs.items()}
        pub = pt.substitute(pt.substitute_sizes(text, sizes), pairs).encode("utf-8")
        used |= {mk.group(1) for mk in ct.MARKER.finditer(text)}
        entries.append({"path": rel, "markers": n, "level": level, "restored_sha256": sha(raw),
                        "published_sha256": sha(pub), "restored_bytes": len(raw), "published_bytes": len(pub),
                        **({"format": fmt} if fmt else {})})
        pairs[sha(raw)] = sha(pub)
        size.update({sha(raw): len(raw), sha(pub): len(pub)})
        p.write_bytes(pub)
    return {"name": "compendium", "description_sha256": {c: ct.description_sha256(ROWS[c]) for c in sorted(used)},
            "files": entries}


def sums_match(root: Path) -> bool:
    """Every digest of c/SHA256SUMS is that of its file, and the manifest's that of c/SHA256SUMS."""
    lines = [x.split("  ", 1) for x in (root / "c" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((root / "c" / "freeze_manifest.json").read_text(encoding="utf-8"))
    return all(sha((root / r).read_bytes()) == d for d, r in lines) and \
        manifest["sha256sums"] == sha((root / "c" / "SHA256SUMS").read_bytes())


def compendium_checks(tmp: Path, pv: pt.Polyvore, pv_root: Path) -> None:
    """Compendium descriptions: the markers, then files published in two layers and restored by the command."""
    masker_unit_checks()
    published = tmp / "cm_published"
    listed, fields, digests = make_compendium_files(published, pv)
    before = tree(published)
    compendium_layer = publish_compendium(published, listed)
    between = tree(published)
    polyvore_layer = publish(published, pv_root, fields, digests)
    pub = tree(published)
    map_file = tmp / "cm_map.json"
    map_file.write_text(json.dumps(restore_map(polyvore_layer, compendium_layer), indent=1), encoding="utf-8")
    forms = [LANTERN, "l" + LANTERN[1:], KITE, "K" + KITE[1:], CONCERT[:30], ROWING, LANTERN[:30]]
    left = {k: [f for f in forms if f in v.decode("utf-8")] for k, v in pub.items()}
    check("compendium: no description, cut or case-changed copy is left in the published files",
          not any(left.values()), str(left))
    frame = published / "c" / "frame.csv"
    check("compendium: a CSV file masked cell by cell keeps a writer setting that reproduces it, its marker unquoted",
          pt.detect_format(frame) == {"kind": "csv", "bom": True, "lineterminator": "\r\n"}
          and "101,{{met:90040}}," in between["c/frame.csv"].decode("utf-8-sig"), between["c/frame.csv"][:80])
    check("compendium: the published SHA256SUMS and manifest match the published files", sums_match(published))
    rows = rows_file(tmp / "cm_rows.json", ROWS)
    run_ = [str(COMMAND), "--map", str(map_file), "--root", str(published)]

    p = run(*run_, "--check-only")
    check("compendium --check-only: files with only the descriptions left are told apart (exit 1)",
          p.returncode == 1 and "0 of 7 files in the restored state" in p.stdout
          and "3 with Compendium markers, 4 still published" in p.stdout and tree(published) == pub, p.stdout)
    p = run(*run_, "--compendium-rows", str(rows))
    check("compendium: --compendium-rows alone while Polyvore text is out: blocked (exit 2)",
          p.returncode == 2 and "--polyvore-root is required" in p.stderr and tree(published) == pub, p.stderr)
    p = run(*run_, "--polyvore-root", str(pv_root))
    check("compendium: --polyvore-root alone gives the state between the layers and names the files left (exit 0)",
          p.returncode == 0 and "7 with Compendium markers" in p.stdout and "--compendium-rows" in p.stdout
          and tree(published) == between, p.stdout + p.stderr)
    check("compendium: between the layers every recorded digest matches its file", sums_match(published))
    changed = dict(ROWS, **{"90010": LANTERN.replace("paper", "papers")})
    for name, bad in (("a changed description", changed), ("a missing description",
                                                            {c: d for c, d in ROWS.items() if c != "90020"})):
        p = run(*run_, "--polyvore-root", str(pv_root), "--compendium-rows", str(rows_file(tmp / "cm_bad.json", bad)))
        check(f"compendium: rows with {name}: refused before anything changes (exit 2)",
              p.returncode == 2 and "not the experiment's" in p.stderr and tree(published) == between, p.stderr)
    p = run(*run_, "--polyvore-root", str(pv_root), "--compendium-rows", str(rows))
    check("compendium: --compendium-rows restores every file byte for byte (7 of 7, exit 0)",
          p.returncode == 0 and "7 of 7 files in the restored state (7 restored now" in p.stdout
          and tree(published) == before, p.stdout + p.stderr)
    p = run(*run_, "--polyvore-root", str(pv_root), "--compendium-rows", str(rows))
    check("compendium: a second run only checks (7 already restored)",
          p.returncode == 0 and "7 already restored" in p.stdout and tree(published) == before, p.stdout)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="restore_text_") as tmp:
        tmp = Path(tmp)
        pv_root = make_polyvore(tmp / "polyvore")
        pv = pt.Polyvore(pv_root)
        original = tmp / "original"
        original.mkdir()
        fields, digests = make_originals(original, pv)
        (original / "a" / "pairs.csv").chmod(0o640)
        before = tree(original)

        found = round_trip_checks(original, fields, before, pv)
        published, map_file, pub_tree = published_copy(tmp, original, pv_root, fields, digests, before, found)
        size_substitution_checks()
        published_manifest_checks(pub_tree, before)
        restore_command_checks(tmp, original, published, map_file, pub_tree, before, pv_root)
        partial_download_checks(tmp, pv, pv_root)
        marker_checks(tmp, pv, pv_root)
        compendium_checks(tmp, pv, pv_root)

    return finish()


if __name__ == "__main__":
    sys.exit(main())
