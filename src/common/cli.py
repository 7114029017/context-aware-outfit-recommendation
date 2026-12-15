"""How a command-line program of the pipeline stops (one message format, one set of exit codes) and lines up its
terminal tables.

Exit codes:
  0  the program did its work, and every comparison or check it makes passed;
  1  the work failed, or the program's own check of its results found a difference (for example a recomputed table
     that differs from the published one, or a unit that cannot be kept);
  2  a check stopped the program before it did its work: an input is missing or not the expected one, or an option
     or output folder is refused.
Some programs also document 3: a later step stopped because an earlier step's output is not in the expected state.
Codes of their own: freeze_splits.py 4 (the regenerated ID lists differ from data/splits/), check_main_unit_reuse.py 4
(the unit has no folder yet: train it), scripts/level3_full_rebuild.sh 5 (an optional download failed).
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path
from typing import NoReturn


def stop(step: str | None, message: str, code: int = 2) -> NoReturn:
    """Print "[<step>] <message>" to stderr and end the program with `code` (see above). A program passes its name
    (STEP); a shared function passes None, which names the running program (the file name of sys.argv[0] without
    .py)."""
    print(f"[{step or Path(sys.argv[0]).stem}] {message}", file=sys.stderr)
    raise SystemExit(code)


def display_width(text: str) -> int:
    """Columns that text takes in a terminal: East Asian wide and full-width characters take two."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def pad(text: str, size: int, right: bool = False) -> str:
    """text filled with spaces to size columns (display_width): after it, or before it with right=True."""
    fill = " " * max(0, size - display_width(text))
    return fill + text if right else text + fill
