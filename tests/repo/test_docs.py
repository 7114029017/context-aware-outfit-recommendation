#!/usr/bin/env python3
"""Checks of the documentation that need no data (CPU, seconds).

1. docs/hyperparameters.md is what scripts/tools/build_hyperparameters_doc.py writes from the code now.
2. Every source of configs/reproduce_inputs.tsv exists (src/setup/check_inputs.py validate), and docs/reproduce.md
   holds its tables as they are now (table --check-doc).
3. check_inputs.py check names a missing required input and exits 4 (a data folder that does not exist).
4. docs/results.md is what scripts/tools/build_results_doc.py writes from the published run (skipped, with the
   reason, when the run's tables are not here: the run is a Release asset).
5. Every number of README.md written with four decimals appears in docs/results.md (the README quotes it).
6. The copyright lines of LICENSE and LICENSE-DATA.md name the authors of CITATION.cff, spelled the same and in the
   same order.
7. Every file of today that data/former_paths.tsv gives for a former path exists, and a former path without one says
   why.

Usage:
    python tests/repo/test_docs.py
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import REPO, check, finish, run, skip  # noqa: E402


def test_hyperparameters() -> None:
    proc = run(REPO / "scripts" / "tools" / "build_hyperparameters_doc.py", "--check")
    check("docs/hyperparameters.md matches the code (build_hyperparameters_doc.py --check)", proc.returncode == 0,
          (proc.stdout + proc.stderr).strip())


def test_inputs() -> None:
    for command in (("validate",), ("table", "--check-doc")):
        proc = run(REPO / "src" / "setup" / "check_inputs.py", *command)
        check(f"check_inputs.py {' '.join(command)}", proc.returncode == 0, (proc.stdout + proc.stderr).strip())
    proc = run(REPO / "src" / "setup" / "check_inputs.py", "check", "level2",
               env={"TORS_DATA_DIR": str(REPO / ".no_such_data_folder")})
    check("check_inputs.py check level2 without the data folder: [MISSING], exit 4",
          proc.returncode == 4 and "[MISSING] the frozen data" in proc.stdout, f"exit {proc.returncode}")


def test_results() -> None:
    proc = run(REPO / "scripts" / "tools" / "build_results_doc.py", "--check")
    output = (proc.stdout + proc.stderr).strip()
    if proc.returncode == 2 and "missing result table" in output:
        skip(f"docs/results.md not checked: {output}")
        return
    check("docs/results.md matches the published run (build_results_doc.py --check)", proc.returncode == 0, output)


def test_readme_numbers() -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    results = (REPO / "docs" / "results.md").read_text(encoding="utf-8")
    numbers = set(re.findall(r"\b\d\.\d{4}\b", readme))
    missing = sorted(n for n in numbers if n not in results)
    check(f"the {len(numbers)} numbers of README.md appear in docs/results.md", bool(numbers) and not missing,
          f"missing: {', '.join(missing)}" if missing else "")


def test_authors() -> None:
    cff = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    cited = [f"{given.strip(chr(34))} {family.strip(chr(34))}"
             for family, given in re.findall(r"- family-names: (.+)\n\s+given-names: (.+)", cff)]
    for name in ("LICENSE", "LICENSE-DATA.md"):
        lines = (REPO / name).read_text(encoding="utf-8").splitlines()
        line = next((x for x in lines if x.startswith("Copyright (c) ")), "")
        listed = re.split(r",\s*(?:and\s+)?|\s+and\s+", re.sub(r"^Copyright \(c\) \d{4}\s+", "", line).strip())
        check(f"{name} names the {len(cited)} authors of CITATION.cff, spelled the same, in the same order",
              bool(cited) and listed == cited, f"{name}: {listed}; CITATION.cff: {cited}" if listed != cited else "")


def test_former_paths() -> None:
    with (REPO / "data" / "former_paths.tsv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    missing = [p for r in rows for p in filter(None, r["today"].split(", ")) if not (REPO / p).exists()]
    unexplained = [r["former_path"] for r in rows if not r["today"] and not r["note"]]
    check(f"the {len(rows)} former paths of data/former_paths.tsv lead to files of today or say why not",
          bool(rows) and not missing and not unexplained, f"missing: {missing}; no file and no note: {unexplained}")


def main() -> int:
    test_hyperparameters()
    test_inputs()
    test_results()
    test_readme_numbers()
    test_authors()
    test_former_paths()
    return finish()


if __name__ == "__main__":
    sys.exit(main())
