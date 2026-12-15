#!/usr/bin/env python3
"""Checks for rebuild_collages.py (CPU; needs the Polyvore images, scripts/download.sh --with-images).

The stand-in is a frozen copy of the 200-outfit pilot (as in test_data_freeze.py) without its CLO and description
collages, like the published data:
1. the strict freeze check fails and the check with --published-data passes; the rebuild makes the 400 collages,
   all identical to freeze/SHA256SUMS, and the strict check passes again;
2. --out-dir writes elsewhere and leaves the data folder as it is; --check-only builds nothing;
3. a changed collage is reported (exit 1) and never rewritten; after deleting it the rebuild passes;
4. a folder without a freeze, or without the Polyvore images, stops the command (exit 2).

Run: python tests/dataprep/test_rebuild_collages.py
"""
from __future__ import annotations

import hashlib
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOOL = REPO / "scripts" / "tools" / "rebuild_collages.py"
FREEZE = REPO / "src" / "dataprep" / "data_freeze.py"
sys.path.insert(0, str(REPO / "src"))
from common import paths  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import helpers  # noqa: E402
from helpers import NO_DATA_SETTINGS, check, finish, pilot_copy, pilot_unusable, run, skip  # noqa: E402

helpers.DETAIL_ON_PASS = False  # the details are command output, shown for a failed check only

def collage_step(*args, data: Path | None = None) -> subprocess.CompletedProcess:
    """A command without the calling shell's data-folder and freeze settings; data sets TORS_DATA_DIR (the data
    folder of data_freeze.py and rebuild_collages.py)."""
    return run(*args, env={**NO_DATA_SETTINGS, **({"TORS_DATA_DIR": str(data)} if data is not None else {})})


def collages(d: Path) -> list[Path]:
    return sorted([*d.glob("clo/collages_*_demo/*.jpg"),
                   *d.glob("describe/collages_*/*.jpg")])


def remove(p: Path) -> None:
    p.chmod(p.stat().st_mode | stat.S_IWUSR)
    p.unlink()


def main() -> int:
    polyvore = paths.known_polyvore_root()
    images = (polyvore or Path("")) / "images"
    reason = None if images.is_dir() else f"the Polyvore images are not here ({images})"
    reason = reason or pilot_unusable()
    if reason:
        skip(f"every check needs the Polyvore images and the 200-outfit pilot run: {reason}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        d = pilot_copy(Path(tmp) / "stand_in")
        p = collage_step(FREEZE, "freeze", "--ids-dir", d / "ids", data=d)
        check("the stand-in is frozen", p.returncode == 0, p.stdout[-300:] + p.stderr[-300:])
        frozen = {c.relative_to(d).as_posix(): hashlib.sha256(c.read_bytes()).hexdigest() for c in collages(d)}
        check("the stand-in has the 400 CLO and description collages", len(frozen) == 400, str(len(frozen)))
        for c in collages(d):
            remove(c)

        # 1. like the published data
        p = collage_step(FREEZE, "check", data=d)
        check("strict check fails without the collages", p.returncode == 1 and "frozen files removed" in p.stdout,
              p.stdout[-200:])
        p = collage_step(FREEZE, "check", "--published-data", data=d)
        check("check --published-data passes", p.returncode == 0, p.stdout[-200:])
        other = Path(tmp) / "elsewhere"
        p = collage_step(TOOL, "--out-dir", other, "--workers", "2", data=d)
        check("--out-dir: 400 of 400 identical", p.returncode == 0 and "400 of 400 collages identical" in p.stdout,
              p.stdout[-300:])
        check("--out-dir leaves the data folder as it is", not collages(d))
        p = collage_step(TOOL, "--check-only", data=d)
        check("--check-only builds nothing and reports the missing collages", p.returncode == 1 and not collages(d)
              and "400 missing" in p.stdout, p.stdout[-200:])
        p = collage_step(TOOL, "--workers", "2", data=d)
        check("rebuild: 400 of 400 identical to freeze/SHA256SUMS",
              p.returncode == 0 and "400 of 400 collages identical" in p.stdout,
              p.stdout[-300:])
        rebuilt = {c.relative_to(d).as_posix(): hashlib.sha256(c.read_bytes()).hexdigest() for c in collages(d)}
        check("the rebuilt files are the frozen ones", rebuilt == frozen)
        p = collage_step(FREEZE, "check", data=d)
        check("strict check passes after the rebuild", p.returncode == 0, p.stdout[-200:])

        # 3. a changed collage
        c = collages(d)[0]
        c.chmod(c.stat().st_mode | stat.S_IWUSR)
        b = bytearray(c.read_bytes())
        b[1000] ^= 1
        c.write_bytes(bytes(b))
        changed = hashlib.sha256(c.read_bytes()).hexdigest()
        p = collage_step(TOOL, data=d)
        check("a changed collage is reported", p.returncode == 1 and "1 different" in p.stdout, p.stdout[-300:])
        check("... and not rewritten", hashlib.sha256(c.read_bytes()).hexdigest() == changed)
        remove(c)
        p = collage_step(TOOL, data=d)
        check("after deleting it the rebuild passes", p.returncode == 0 and "(1 built" in p.stdout, p.stdout[-300:])

        # 4. blocked
        p = collage_step(TOOL, data=Path(tmp))
        check("a folder without a freeze stops (exit 2)", p.returncode == 2 and "not frozen" in p.stderr,
              p.stderr[-200:])
        for x in collages(d)[:1]:
            remove(x)
        p = collage_step(TOOL, "--polyvore-root", Path(tmp) / "no_polyvore", data=d)
        check("no Polyvore images stops (exit 2)", p.returncode == 2 and "images not found" in p.stderr,
              p.stderr[-200:])
    return finish()


if __name__ == "__main__":
    sys.exit(main())
