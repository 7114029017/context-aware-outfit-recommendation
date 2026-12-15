#!/usr/bin/env python3
"""The activity descriptions of the 2024 Adult Compendium of Physical Activities in the published files: the markers
that stand for them, and how they are filled back.

The published data folder holds none of the Compendium's activity descriptions. Each description that a MET step
chose (the activities that freeze/activity_distribution.csv lists) is a marker wherever a file copies it, named by the
Compendium's activity code:

    {{met:CODE}}          the description
    {{met:CODE;c=u}}      the description with its first letter upper-cased ({{met:CODE;c=l}}: lower-cased), as a
                          model wrote it
    {{met:CODE;n=N}}      its first N characters: a copy cut short (a report shortens long descriptions), or the start
                          of a description that a model went on with other words; only from MIN_PREFIX characters on
    {{met:CODE;c=u;n=N}}  both

fill_descriptions() puts the descriptions back from the Compendium rows that `src/dataprep/met_list.py --rows FILE`
extracts from the Compendium PDF; scripts/tools/restore_text.py first checks every description it needs against the
SHA-256 that the map keeps. Masker.mask() is how the release made the markers: on the text of a file, and in a CSV
file on each cell, the file then written with its writer setting (a description with a comma is quoted, its marker
is not), so a CSV file is filled cell by cell.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

MARKER = re.compile(r"\{\{met:(\d{5})(?:;c=([ul]))?(?:;n=(\d+))?\}\}")
MIN_PREFIX = 30  # a copy cut short, or followed by other words, is masked from this many characters on
CASES = {"u": str.upper, "l": str.lower}


def read_descriptions(path: Path) -> dict[str, str]:
    """Activity code -> description of a list in the format of met_list.py (the rows of --rows, or the candidates)."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(e["ActivityCode"]): e["ActivityDescription"] for e in entries}


def description_sha256(description: str) -> str:
    return hashlib.sha256(description.encode("utf-8")).hexdigest()


def written(description: str, case: str | None = None, n: int | None = None) -> str:
    """The text a marker stands for."""
    if case:
        description = CASES[case](description[:1]) + description[1:]
    return description if n is None else description[:n]


def marker(code: str, case: str | None = None, n: int | None = None) -> str:
    return "{{met:" + code + (f";c={case}" if case else "") + (f";n={n}" if n is not None else "") + "}}"


def fill_descriptions(text: str, descriptions: dict[str, str]) -> str:
    """text with every marker replaced by what it stands for (KeyError: a code without a description)."""
    return MARKER.sub(lambda m: written(descriptions[m.group(1)], m.group(2),
                                        int(m.group(3)) if m.group(3) else None), text)


class Masker:
    """Markers for the given descriptions (description -> activity code): every copy of a description in full, with
    its first letter's case changed, or its first MIN_PREFIX or more characters."""

    def __init__(self, codes: dict[str, str]):
        self.forms: dict[str, list[tuple[str, str, str | None]]] = {}  # first characters -> [(form, code, case)]
        for description, code in sorted(codes.items()):
            first, other = description[:1], "u" if description[:1].islower() else "l"
            variants = [(description, None)]
            if CASES[other](first) != first:  # a letter: also the copy with its case changed
                variants.append((written(description, other), other))
            for form, case in variants:
                self.forms.setdefault(form[:MIN_PREFIX], []).append((form, code, case))
        heads = sorted(self.forms, key=len, reverse=True)
        self.lengths = sorted({len(h) for h in heads}, reverse=True)
        self.head = re.compile("|".join(map(re.escape, heads)))

    def longest(self, text: str, at: int) -> tuple[int, str]:
        """(length, marker) of the longest copy that starts at `at`: a whole form before a cut one, the form as
        written before the one with its case changed, then the lower code."""
        found = []
        for k in self.lengths:
            for form, code, case in self.forms.get(text[at:at + k], ()):
                if text.startswith(form, at):
                    found.append((-len(form), 0, case is not None, code, marker(code, case)))
                else:
                    n = len(os.path.commonprefix([form, text[at:at + len(form)]]))
                    if n >= MIN_PREFIX:
                        found.append((-n, 1, case is not None, code, marker(code, case, n)))
        best = min(found)
        return -best[0], best[4]

    def mask(self, text: str) -> tuple[str, int]:
        """text with every copy replaced by its marker, and the number of markers. Stops (ValueError) when text
        already holds a marker, which fill_descriptions() could not tell apart."""
        if "{{met:" in text:
            raise ValueError("the text already holds a {{met: marker")
        out, i, n = [], 0, 0
        while (m := self.head.search(text, i)) is not None:
            length, mark = self.longest(text, m.start())
            out += [text[i:m.start()], mark]
            i = m.start() + length
            n += 1
        out.append(text[i:])
        return "".join(out), n
