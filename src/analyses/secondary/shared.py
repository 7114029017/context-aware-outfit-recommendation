"""Shared names of the secondary analyses (secondary/): the repository's git commit and branch for the records,
and the row of the secondary matrix (the status table) that each analysis returns, matrix.py writes and
check_matrix.py checks."""
from __future__ import annotations

import subprocess

from common import paths


def git_output(*args: str) -> str:
    """The output of a git command run in the repository, stripped; "" when the command fails."""
    p = subprocess.run(["git", *args], cwd=paths.REPO_ROOT, capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else ""


def matrix_row(module, status, evidence, outputs=None, details=None):
    """One module's row: its status (exact, partial, skipped or failed), the evidence, its output files and
    details."""
    return {
        "module": module,
        "status": status,
        "evidence": evidence,
        "outputs": outputs or [],
        "details": details or {},
    }


def integer(x):
    return int(float(x))
