"""Markdown text of the documents that programs write (scripts/tools/build_*_doc.py)."""
from __future__ import annotations

import textwrap

WIDTH = 120  # the longest line of a paragraph


def wrap_paragraphs(text: str, width: int = WIDTH) -> str:
    """text with every line of prose wrapped at width; tables, headings and code blocks are kept as they are. A list
    item continues with two spaces."""
    out, in_code = [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            in_code = not in_code
        if in_code or line.startswith(("```", "|", "#")) or len(line) <= width:
            out.append(line)
        elif line.startswith("- "):
            out += textwrap.wrap(line, width, subsequent_indent="  ", break_long_words=False, break_on_hyphens=False)
        else:
            out += textwrap.wrap(line, width, break_long_words=False, break_on_hyphens=False)
    return "\n".join(out)
