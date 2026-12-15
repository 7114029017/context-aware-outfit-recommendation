"""Polyvore text in the published files: the rules that rebuild it from a Polyvore download, and the exact file formats.

The public version does not redistribute Polyvore text. Every column that copies it (in the data folder and in the
outputs of both runs) is published empty and filled back from the user's own Polyvore download with one of five
rules, computed from the row's set_id and target_item_id:

    outfit_text    (url_name + " " + title).strip() of the outfit
    outfit_title   (title or url_name).strip() of the outfit
    outfit_url     url_name of the outfit
    item_text      title or url_name of the target item
    other_items    " | ".join(title or url_name of the outfit's other items, in the order of disjoint/<split>.json)

Where a model output (a description, a reasoning, a judge's feedback, ...) quotes a Polyvore title or url name, the
quoted words are published as a marker that says where they come from, without the words themselves:

    {{pv:o<set id>.t:<first>-<last>}}     words first..last (counted from 1) of the outfit's title
    {{pv:o<set id>.u:...}}  {{pv:i<item id>.t:...}}  {{pv:i<item id>.u:...}}
                                          ... of the outfit's url name, the item's title, the item's url name

A word is a run of letters and digits of any script (WORD; Chinese, Japanese and Korean characters count as
characters between words). When the quote is not written exactly as in Polyvore, the marker records the change:
";w=" one change per word (= as written; l lower, u upper, c capitalized, x<0/1 per character> upper or lower case;
then A without accents or K the compatibility form, as in "Cafe" for "Café"; then a plural or singular ending, ~<n>
the last n characters left out and +<letters> added, as in "boot" for "boots" (~1) or "berries" for "berry"
(~1+ies); ENDINGS lists the twelve endings), and ";s=" the characters between the words,
each byte as %XX, separated by dots. The recorded changes are not Polyvore text. marker_for() makes a marker and
checks that it gives the quote back; Polyvore.fill_markers() puts the quotes back.

Each file is written back with the writer settings it was made with (CSV: byte order mark and line end; JSON Lines:
ensure_ascii; JSON: indent, ensure_ascii, final newline), so a filled file is byte-identical to the original. blank()
is the exact inverse of the columns rule used to make the published files; the markers are made by the release
tools, which decide what to mask. Nothing here depends on the repository; scripts/tools/restore_text.py is
the command.
"""
from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
from pathlib import Path

from common import paths  # src/ is on sys.path of every importer

BOM = "﻿"
POLYVORE_FILES = (paths.OUTFIT_TITLES, paths.ITEM_METADATA,
                  f"{paths.DISJOINT}/{paths.TRAIN_SPLIT}", f"{paths.DISJOINT}/{paths.VALID_SPLIT}",
                  f"{paths.DISJOINT}/{paths.TEST_SPLIT}")


class Polyvore:
    """The Polyvore strings the rules use (outfit titles, item metadata, the items of every outfit)."""

    def __init__(self, root: Path):
        root = Path(root)
        self.outfits = json.loads((root / paths.OUTFIT_TITLES).read_text(encoding="utf-8"))
        self.items = json.loads((root / paths.ITEM_METADATA).read_text(encoding="utf-8"))
        self.members: dict[str, list[str]] = {}
        for split in ("train", "valid", "test"):
            for outfit in json.loads((root / paths.DISJOINT / f"{split}.json").read_text(encoding="utf-8")):
                self.members[str(outfit["set_id"])] = [str(i["item_id"]) for i in outfit["items"]]

    def _outfit(self, rec: dict) -> dict:
        return self.outfits.get(str(rec["set_id"]), {})

    def item_text(self, item_id) -> str:
        v = self.items.get(str(item_id), {})
        return v.get("title") or v.get("url_name") or ""

    def name(self, kind: str, ident: str, field: str) -> str:
        """The title ("t") or url name ("u") of outfit ("o") or item ("i") ident (KeyError if it is not there)."""
        table = self.outfits if kind == "o" else self.items
        return table[ident].get("title" if field == "t" else "url_name") or ""

    def fill_markers(self, text: str) -> str:
        """text with every marker replaced by the words it stands for."""
        if "{{pv:" not in text:
            return text
        return MARKER.sub(lambda m: quote_of(m, self.name(m.group(1), m.group(2), m.group(3))), text)

    def value(self, rule: str, rec: dict) -> str:
        if rule == "outfit_text":
            o = self._outfit(rec)
            return f"{o.get('url_name', '')} {o.get('title', '')}".strip()
        if rule == "outfit_title":
            o = self._outfit(rec)
            return (o.get("title") or o.get("url_name") or "").strip()
        if rule == "outfit_url":
            return self._outfit(rec).get("url_name", "")
        if rule == "item_text":
            return self.item_text(rec["target_item_id"])
        if rule == "other_items":
            target = str(rec["target_item_id"])
            return " | ".join(self.item_text(i) for i in self.members.get(str(rec["set_id"]), []) if i != target)
        raise KeyError(f"unknown rule {rule!r}")


RULES = ("outfit_text", "outfit_title", "outfit_url", "item_text", "other_items")


# ---------------------------------------------------------------------------------- quotes in model outputs
WORD = re.compile(r"(?:[^\W_\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f]"
                  r"|[\u0300-\u036f])+")
MARKER = re.compile(r"\{\{pv:([oi])(\d+)\.([tu]):(\d+)-(\d+)((?:;[ws]=[^;{}]*)*)\}\}")
ENDINGS = ("~0+s", "~0+es", "~1", "~2", "~1+ies", "~3+y", "~2+ies", "~3+ys", "~1+ves", "~2+ves", "~3+f", "~3+fe")
WORD_CHANGE = re.compile(r"(=|l|u|c|x[01]+)([AK]?)(" + "|".join(re.escape(e) for e in ENDINGS) + ")?")
CASES = ("=", "l", "u", "c")


def without_accents(word: str) -> str:
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFKD", word)
                                                 if not unicodedata.combining(c)))


def changed_word(word: str, change: str) -> str:
    """A word of a Polyvore name with a recorded change applied: the ending first, then accents, then case."""
    m = WORD_CHANGE.fullmatch(change)
    if m is None:
        raise ValueError(f"not a word change: {change!r}")
    case, form, ending = m.groups()
    if ending:
        drop, _, add = ending[1:].partition("+")
        if int(drop) >= len(word):
            raise ValueError(f"cannot leave out {drop} characters of a word of {len(word)}")
        word = word[:len(word) - int(drop)] + add
    if form == "A":
        word = without_accents(word)
    elif form == "K":
        word = unicodedata.normalize("NFKC", word)
    if case == "l":
        return word.lower()
    if case == "u":
        return word.upper()
    if case == "c":
        return word[:1].upper() + word[1:].lower()
    if case.startswith("x"):
        if len(case) - 1 != len(word):
            raise ValueError(f"case pattern {case!r} does not fit a word of {len(word)} characters")
        return "".join(ch.upper() if bit == "1" else ch.lower() for ch, bit in zip(word, case[1:]))
    return word


def quote_of(marker: re.Match, name: str) -> str:
    """The words a marker (a match of MARKER) stands for, taken from the Polyvore name."""
    first, last = int(marker.group(4)), int(marker.group(5))
    words = list(WORD.finditer(name))[first - 1:last] if first >= 1 else []
    if len(words) != last - first + 1:
        raise KeyError(f"{marker.group(0)}: the name has no words {first}-{last}")
    changes = ["="] * len(words)
    between = [name[a.end():b.start()] for a, b in zip(words, words[1:])]
    for part in marker.group(6).split(";")[1:]:
        key, _, value = part.partition("=")
        if key == "w":
            changes = value.split(",")
        else:
            between = [_unescape(x) for x in value.split(".")] if value else []
    if len(changes) != len(words) or len(between) != len(words) - 1:
        raise ValueError(f"{marker.group(0)}: the recorded changes do not fit words {first}-{last}")
    out = [changed_word(w.group(0), c) for w, c in zip(words, changes)]
    return "".join(x for pair in zip(out, between + [""]) for x in pair)


def _escape(chars: str) -> str:
    return "".join(f"%{b:02X}" for b in chars.encode("utf-8"))


def _unescape(value: str) -> str:
    return bytes.fromhex(value.replace("%", "")).decode("utf-8")


def _word_change(source: str, written: str) -> str | None:
    """The shortest recorded change that turns a word of a Polyvore name into the written word; None if none does."""
    for ending in ("",) + ENDINGS:
        drop, _, add = ending[1:].partition("+")
        if ending and int(drop) >= len(source):
            continue
        base = source[:len(source) - int(drop)] + add if ending else source
        for form in ("", "A", "K"):
            word = without_accents(base) if form == "A" else unicodedata.normalize("NFKC", base) if form else base
            cases = list(CASES)
            if len(word) == len(written) and word.lower() == written.lower():
                cases.append("x" + "".join("1" if ch.isupper() else "0" for ch in written))
            for case in cases:
                if changed_word(source, case + form + ending) == written:
                    return case + form + ending
    return None


def marker_for(written: str, ref: str, name: str, first: int, last: int) -> str | None:
    """The marker for `written`, a copy of words first..last (counted from 1) of the Polyvore name `name`; ref is
    "o<set id>.t", "o<set id>.u", "i<item id>.t" or "i<item id>.u". None when the copy differs from those words in
    more than the recorded changes, or when it does not begin and end with a word."""
    source = list(WORD.finditer(name))[first - 1:last] if first >= 1 else []
    copy = list(WORD.finditer(written))
    if (not source or len(source) != last - first + 1 or len(copy) != len(source) or copy[0].start() != 0
            or copy[-1].end() != len(written)):
        return None
    changes = [_word_change(s.group(0), c.group(0)) for s, c in zip(source, copy)]
    if None in changes:
        return None
    between = [written[a.end():b.start()] for a, b in zip(copy, copy[1:])]
    marker = f"{{{{pv:{ref}:{first}-{last}"
    if any(c != "=" for c in changes):
        marker += ";w=" + ",".join(changes)
    if between != [name[a.end():b.start()] for a, b in zip(source, source[1:])]:
        marker += ";s=" + ".".join(_escape(x) for x in between)
    marker += "}}"
    m = MARKER.fullmatch(marker)
    return marker if m is not None and quote_of(m, name) == written else None


# ----------------------------------------------------------------------------------------------- file formats
def _csv_read(text: str, fmt: dict) -> list[list[str]]:
    csv.field_size_limit(1 << 30)  # a field of the listed files may be longer than the csv module's default limit
    body = text[len(BOM):] if fmt["bom"] and text.startswith(BOM) else text
    return list(csv.reader(io.StringIO(body, newline="")))


def _csv_write(rows: list[list[str]], fmt: dict) -> str:
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator=fmt["lineterminator"]).writerows(rows)
    return (BOM if fmt["bom"] else "") + buf.getvalue()


def _jsonl_read(text: str) -> list:
    return [json.loads(line) if line.strip() else None for line in text.split("\n")]


def _jsonl_write(objs: list, fmt: dict) -> str:
    return "\n".join("" if o is None else json.dumps(o, ensure_ascii=fmt["ensure_ascii"]) for o in objs)


def _json_write(data, fmt: dict) -> str:
    return json.dumps(data, indent=fmt["indent"], ensure_ascii=fmt["ensure_ascii"]) + fmt["trail"]


def detect_format(path: Path) -> dict:
    """The writer settings that reproduce the file byte for byte (KeyError if none does)."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8")
    kind = Path(path).suffix.lower().lstrip(".")
    if kind == "csv":
        for bom in (True, False):
            for term in ("\r\n", "\n"):
                fmt = {"kind": "csv", "bom": bom, "lineterminator": term}
                if _csv_write(_csv_read(text, fmt), fmt).encode("utf-8") == raw:
                    return fmt
    elif kind == "jsonl":
        objs = _jsonl_read(text)
        for ensure_ascii in (False, True):
            fmt = {"kind": "jsonl", "ensure_ascii": ensure_ascii}
            if _jsonl_write(objs, fmt).encode("utf-8") == raw:
                return fmt
    elif kind == "json":
        data = json.loads(text)
        for indent in (None, 1, 2, 4):
            for ensure_ascii in (False, True):
                for trail in ("", "\n"):
                    fmt = {"kind": "json", "indent": indent, "ensure_ascii": ensure_ascii, "trail": trail}
                    if _json_write(data, fmt).encode("utf-8") == raw:
                        return fmt
    raise KeyError(f"no writer setting reproduces {path} byte for byte")


def read_content(raw: bytes, fmt: dict):
    """The content of a file: the rows of a CSV file (lists of strings, the header first), the objects of a JSON Lines
    file (None for an empty line), or the data of a JSON file."""
    text = raw.decode("utf-8")
    if fmt["kind"] == "csv":
        return _csv_read(text, fmt)
    if fmt["kind"] == "jsonl":
        return _jsonl_read(text)
    if fmt["kind"] == "json":
        return json.loads(text)
    raise KeyError(fmt["kind"])


def write_content(data, fmt: dict) -> bytes:
    """The bytes of a file with the writer settings fmt (the inverse of read_content)."""
    if fmt["kind"] == "csv":
        return _csv_write(data, fmt).encode("utf-8")
    if fmt["kind"] == "jsonl":
        return _jsonl_write(data, fmt).encode("utf-8")
    if fmt["kind"] == "json":
        return _json_write(data, fmt).encode("utf-8")
    raise KeyError(fmt["kind"])


def records(data, fmt: dict) -> list[dict]:
    """The records of loaded content: CSV rows as header -> value (a copy), the objects of JSON Lines, the
    objects of a JSON list or the values of a JSON object."""
    if fmt["kind"] == "csv":
        return [dict(zip(data[0], row)) for row in data[1:]]
    if fmt["kind"] == "jsonl":
        return [o for o in data if o is not None]
    return data if isinstance(data, list) else list(data.values())


def map_strings(data, change):
    """Loaded content with every string, member names included, replaced by change(string), at any depth."""
    if isinstance(data, str):
        return change(data)
    if isinstance(data, list):
        return [map_strings(x, change) for x in data]
    if isinstance(data, dict):
        out = {change(k): map_strings(v, change) for k, v in data.items()}
        if len(out) != len(data):
            raise ValueError("two member names became the same")
        return out
    return data


def _apply(raw: bytes, fmt: dict, columns: dict[str, str], value) -> bytes:
    """Set every listed column of every record to value(rule, record); serialize with fmt."""
    data = read_content(raw, fmt)
    if fmt["kind"] == "csv":
        header = data[0]
        index = {c: header.index(c) for c in columns}
        for row in data[1:]:
            rec = dict(zip(header, row))
            for c, j in index.items():
                row[j] = value(columns[c], rec)
    else:
        for o in records(data, fmt):
            for c, rule in columns.items():
                o[c] = value(rule, o)
    return write_content(data, fmt)


def blank(raw: bytes, fmt: dict, columns: dict[str, str]) -> bytes:
    """The published form of the columns: the listed columns empty, everything else byte for byte as it was."""
    return _apply(raw, fmt, columns, lambda rule, rec: "")


def fill(raw: bytes, fmt: dict, columns: dict[str, str], polyvore: Polyvore) -> bytes:
    """The restored form: the listed columns computed from the user's Polyvore download, and every marker in the
    file's strings replaced by the words it stands for."""
    filled = _apply(raw, fmt, columns, polyvore.value) if columns else raw
    if b"{{pv:" not in filled:
        return filled
    return write_content(map_strings(read_content(filled, fmt), polyvore.fill_markers), fmt)


# ------------------------------------------------------------------------------------- recorded digests
def substitute(text: str, pairs: dict[str, str], lengths=(16, 12)) -> str:
    """Replace every digest of pairs (old -> new): in full, and its first N hex digits for each N in lengths, only
    where they stand as a whole run of hex digits. restore_text.py uses published -> restored; making the
    published files uses the inverse."""
    for old, new in pairs.items():
        text = text.replace(old, new)
    for n in sorted(lengths, reverse=True):
        short = {old[:n]: new[:n] for old, new in pairs.items()}
        if short:
            rx = re.compile(r"(?<![0-9a-f])(" + "|".join(map(re.escape, short)) + r")(?![0-9a-f])")
            text = rx.sub(lambda m: short[m.group(1)], text)
    return text


# Records that keep a file's size beside its digest -----------------------------------------------------------------
HEX64 = re.compile(r"[0-9a-f]{64}")


def json_string_token(text: str, i: int, stack: list[dict]) -> int:
    """The JSON string that starts at text[i] (read with its escapes): a member name sets the key of the object it is
    in; a value of "sha256" that is a whole digest is noted, and so is a "path". Returns the index after it."""
    n = len(text)
    j = i + 1
    while j < n and text[j] != '"':
        j += 2 if text[j] == "\\" else 1
    value = text[i + 1:j]
    k = j + 1
    while k < n and text[k] in " \t\r\n":
        k += 1
    top = stack[-1] if stack else None
    if top is not None and top["kind"] == "{":
        if k < n and text[k] == ":":
            top["key"] = value
            return k + 1
        if top["key"] == "sha256" and HEX64.fullmatch(value):
            top["digests"].append(value)
        elif top["key"] == "path":
            top["path"] = True
        top["key"] = None
    return j + 1


def closed_container_records(stack: list[dict]):
    """Closes the innermost object or list: an object with a "path" and exactly one digest yields its sizes as
    (digest, start, end, size)."""
    if stack:
        top = stack.pop()
        if top["kind"] == "{" and len(top["digests"]) == 1 and top["path"]:
            for a, b, size in top["sizes"]:
                yield top["digests"][0], a, b, size
        if stack and stack[-1]["kind"] == "{":
            stack[-1]["key"] = None


def json_size_token(text: str, i: int, top: dict) -> int:
    """The number that starts at text[i] as the value of "bytes" of the object top: noted when it is an integer.
    Returns the index after its digits."""
    n = len(text)
    j = i
    while j < n and text[j].isdigit():
        j += 1
    if j >= n or text[j] not in ".eE":
        top["sizes"].append((i, j, int(text[i:j])))
    top["key"] = None
    return j


def size_records(text: str):
    """Every record of a file in the JSON text: an object whose own members (not those of objects or lists inside it)
    are a string "path", an integer "bytes" and a "sha256" that is a whole 64-digit digest, as written by the
    fair-subset steps, the split freezing and the secondary preflight. Yields (digest, start, end, size),
    start:end being the digits of the size. Other sizes beside a digest are not records of that file (the total
    "bytes" of data_freeze_manifest.json sits beside "sha256sums_sha256") and are not yielded. Strings are read with
    their escapes, so braces inside them do not count."""
    stack: list[dict] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            i = json_string_token(text, i, stack)
            continue
        if c in "{[":
            stack.append({"kind": c, "digests": [], "sizes": [], "key": None, "path": False})
        elif c in "}]":
            yield from closed_container_records(stack)
        elif c.isdigit() and stack and stack[-1]["kind"] == "{" and stack[-1]["key"] == "bytes":
            i = json_size_token(text, i, stack[-1])
            continue
        i += 1


def substitute_sizes(text: str, sizes: dict[str, tuple[int, int]]) -> str:
    """Change the file size that a record keeps beside a digest, before substitute() changes the digest itself.

    sizes maps a digest to (the size of that file, the size of the file that replaces it). In every record of
    size_records() whose digest is a key of sizes and whose size is the first size, the size becomes the second
    (the preflight inventories, whose records hold nested members too, the fair-subset manifests and scope audits);
    a record whose size is something else is left alone. restore_text.py uses
    published digest -> (published size, restored size); making the published files uses the inverse."""
    sizes = {d: (old, new) for d, (old, new) in sizes.items() if old != new}
    if not sizes or '"bytes"' not in text:
        return text
    edits = [(a, b, str(sizes[d][1])) for d, a, b, size in size_records(text) if d in sizes and size == sizes[d][0]]
    for a, b, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[b:]
    return text
