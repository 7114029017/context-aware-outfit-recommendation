"""File helpers shared by the pipeline: SHA-256 fingerprints, text, JSON, JSON Lines, CSV, path display and the UTC
times that records hold.

The caller chooses the format of every written file (JSON: indent, final newline, ASCII escaping; CSV: encoding with
or without a byte-order mark, line end, column order, whether the parent folder is created), so that each output keeps
exactly the bytes of its published version.

Readers decode UTF-8 with or without a byte-order mark ("utf-8-sig") unless the caller gives another encoding, and
raise the usual error for a missing file, unless the caller gives one of:
  missing  the value to return when the file does not exist (read_json also returns it for an empty file);
  step     the name of the program that requires the file: a missing file stops it (common.cli.stop, exit 2).
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

from common.cli import stop

_RAISE = object()  # no `missing` value given: an absent file raises FileNotFoundError


def utc_now() -> str:
    """The current UTC time as records write it: YYYY-MM-DDTHH:MM:SSZ."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp() -> str:
    """The current UTC time as folder and file names carry it: YYYYMMDDTHHMMSSZ."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256(path) -> str:
    """The SHA-256 of a file, read in blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _absent(path: Path, missing, step) -> bool:
    """True when `path` is not a file and the caller gave a `missing` value; an absent file stops `step`."""
    if path.is_file():
        return False
    if step is not None:
        stop(step, f"missing file: {path}")
    return missing is not _RAISE


def read_text(path, *, encoding: str = "utf-8-sig", missing=_RAISE, step=None) -> str:
    path = Path(path)
    if _absent(path, missing, step):
        return missing
    return path.read_text(encoding=encoding)


def write_lines(path, lines: list[str]) -> None:
    """The lines, each ended by a newline; creates the parent folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_json(path, *, encoding: str = "utf-8-sig", missing=_RAISE, step=None):
    """The parsed JSON file."""
    path = Path(path)
    if _absent(path, missing, step):
        return missing
    text = path.read_text(encoding=encoding)
    if not text and missing is not _RAISE:
        return missing
    return json.loads(text)


def write_json(path, data, *, indent: int, end: str = "\n", ensure_ascii: bool = False, **options) -> None:
    """data as JSON with the given indent, followed by `end`; non-ASCII characters are kept unless ensure_ascii.
    options: further keyword arguments of json.dumps (allow_nan, default). Creates the parent folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=ensure_ascii, indent=indent, **options) + end, encoding="utf-8")


def read_jsonl(path, *, encoding: str = "utf-8-sig", missing=_RAISE, step=None, partial: bool = False) -> list:
    """The records of a JSON Lines file; blank lines are skipped.

    partial: the file is a step's own output that an interruption can leave unfinished, so a line that cannot be
    parsed is skipped.
    """
    path = Path(path)
    if _absent(path, missing, step):
        return missing
    records = []
    with open(path, "r", encoding=encoding) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                if not partial:
                    raise
    return records


def append_jsonl(path, record: dict) -> None:
    """Append one record and flush it to disk (fsync), so an interrupted step loses nothing written."""
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def read_csv(path, *, encoding: str = "utf-8-sig", missing=_RAISE, step=None, nonempty: bool = False) -> list[dict]:
    """The rows of a CSV file as dicts keyed by the header.

    nonempty: a file without data rows is an error (stops `step`, else ValueError).
    """
    path = Path(path)
    if _absent(path, missing, step):
        return missing
    with path.open("r", encoding=encoding, newline="") as f:
        rows = list(csv.DictReader(f))
    if nonempty and not rows:
        if step is None:
            raise ValueError(f"no rows in {path}")
        stop(step, f"no rows in {path}")
    return rows


def write_csv(path, header, rows, *, encoding: str = "utf-8", lineterminator: str = "\n",
              make_parent: bool = True) -> None:
    """The header row, then the rows: lists, or dicts whose keys are among the header's names.

    encoding "utf-8-sig" writes a byte-order mark; lineterminator "\\r\\n" is the csv module's default line end.
    """
    path = Path(path)
    rows = list(rows)
    if make_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding=encoding, newline="") as f:
        if rows and isinstance(rows[0], dict):
            writer = csv.DictWriter(f, fieldnames=header, lineterminator=lineterminator)
            writer.writeheader()
        else:
            writer = csv.writer(f, lineterminator=lineterminator)
            writer.writerow(header)
        writer.writerows(rows)


def write_rows(path, rows, *, sort_header: bool = False, allow_empty: bool = False, **csv_format) -> None:
    """Dict rows as CSV under a header of their keys, in order of first appearance or sorted (sort_header).

    No rows is an error (ValueError) unless allow_empty, which writes an empty header line. csv_format: the
    keyword arguments of write_csv.
    """
    rows = list(rows)
    if not rows and not allow_empty:
        raise ValueError(f"no rows to write: {path}")
    keys = dict.fromkeys(key for row in rows for key in row)
    write_csv(path, sorted(keys) if sort_header else list(keys), rows, **csv_format)


def relative_path(path, root, *, resolve: bool = False, outside: str = "as_given") -> str:
    """`path` relative to `root`, so that a record or message shows no machine-specific prefix.

    resolve: compare the real location (symbolic links followed) instead of the path as written.
    outside: what a path outside `root` gives: "as_given" (the path as passed), "name" (its file name) or
    "resolved" (the absolute real path).
    """
    given = path
    path = Path(path)
    shown = path.resolve() if resolve else path
    if shown.is_relative_to(root):
        return str(shown.relative_to(root))
    if outside == "name":
        return path.name
    if outside == "resolved":
        return str(path.resolve())
    return str(given)
