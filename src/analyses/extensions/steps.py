#!/usr/bin/env python3
"""The steps of the extension analyses (src/analyses/extensions.sh runs them in order): whether a step can run, its
programs, its log logs/<step>.log and its line in EXTENSIONS_STATUS.txt, so the stage script spells none of the
folders or files.

  list   prints the steps in order
  start  checks that the run has PASSED and that TORS_DATA_DIR is set; creates the folder of the extensions, its logs/
         and EXTENSIONS_STATUS.txt
  run    one step: SKIPPED when its GPU, a download or an input is missing; else its programs, from this folder, with
         their output in logs/<step>.log, then PASSED or FAILED. A step run again replaces its line in
         EXTENSIONS_STATUS.txt; the lines of the other steps are kept. A completed Two-Tower training (its models and
         Table 8) is kept. Exit status 1 if the step FAILED.
  where  prints the path of EXTENSIONS_STATUS.txt (status) or of the folder of the step logs (logs)
  show   prints the lines of EXTENSIONS_STATUS.txt, each after --prefix (nothing when there is no such file)

The folder of the extensions is --out-dir, else <--analyses-dir or --run-root>/extensions.

Usage:
    python src/analyses/extensions/steps.py list
    python src/analyses/extensions/steps.py start --run-root RUN [--analyses-dir DIR | --out-dir DIR]
    python src/analyses/extensions/steps.py run STEP --run-root RUN [--analyses-dir DIR | --out-dir DIR]
        [--polyvore-root PATH] [--skip-gpu]
    python src/analyses/extensions/steps.py where status|logs --run-root RUN [--analyses-dir DIR | --out-dir DIR]
    python src/analyses/extensions/steps.py show --prefix TEXT --run-root RUN [--analyses-dir DIR | --out-dir DIR]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.io import read_text  # noqa: E402

HERE = Path(__file__).resolve().parent
STEPS = ("text_length", "temperature", "counterfactual", "two_tower", "color", "figures", "reliability", "text_swap",
         "outfit_generation")
FASHIONCLIP_WEIGHTS = "model.safetensors"


class Stage:
    """The run, the folder of the extensions and the optional inputs of one invocation."""

    def __init__(self, args: argparse.Namespace):
        # absolute paths as the shell writes them (cd DIR && pwd): the programs run from this folder
        self.run = os.path.abspath(args.run_root)
        base = args.analyses_dir or args.run_root
        self.folder = Path(os.path.abspath(args.out_dir or Path(base) / run_layout.EXTENSIONS))
        self.status = self.folder / run_layout.EXTENSIONS_STATUS
        polyvore = getattr(args, "polyvore_root", None)
        if polyvore and not polyvore.startswith("/"):
            polyvore = f"{os.getcwd()}/{polyvore}"
        self.polyvore_args = ["--polyvore-root", polyvore] if polyvore else []
        self.skip_gpu = getattr(args, "skip_gpu", False)
        self._gpu: bool | None = None

    def out(self, name: str) -> str:
        """The output folder of the extension program `name`."""
        if name not in run_layout.ANALYSIS_GROUPS[run_layout.EXTENSIONS]:
            raise ValueError(f"the {run_layout.EXTENSIONS} folder has no analysis {name!r}")
        return str(self.folder / name)

    def command(self, name: str, lead: list[str], tail: list[str] = (), polyvore: bool = True) -> list[str]:
        """The command of the program `name`.py of this folder: LEAD --out-dir <its folder> TAIL [--polyvore-root]."""
        return [sys.executable, f"{name}.py", *lead, "--out-dir", self.out(name), *tail,
                *(self.polyvore_args if polyvore else [])]

    def log(self, step: str) -> Path:
        return run_layout.logs_dir(self.folder) / f"{step}.log"

    def has_gpu(self) -> bool:
        if self._gpu is None:
            probe = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
            self._gpu = not self.skip_gpu and subprocess.run([sys.executable, "-c", probe], stderr=subprocess.DEVNULL,
                                                             check=False).returncode == 0
        return self._gpu

    def note(self, step: str, state: str) -> None:
        line = f"{step + ':':<15} {state}"
        kept = [x for x in read_text(self.status, missing="").splitlines() if not x.startswith(f"{step}:")]
        self.status.write_text("".join(f"{x}\n" for x in kept + [line]), encoding="utf-8")
        print(line)


def gpu_skip(stage: Stage) -> str | None:
    if stage.has_gpu():
        return None
    return f"SKIPPED ({'--skip-gpu' if stage.skip_gpu else 'no CUDA GPU'}; needs the GPU)"


def images_skip(stage: Stage) -> str | None:
    polyvore = paths.known_polyvore_root(stage.polyvore_args[1] if stage.polyvore_args else None)
    if polyvore and (polyvore / paths.IMAGES / paths.IMAGES_COMPLETE).is_file():
        return None
    return "SKIPPED (no Polyvore images; run bash scripts/download.sh --with-images)"


def fashionclip_skip(_stage: Stage) -> str | None:
    fashionclip = paths.recorded_folder(paths.FASHIONCLIP_RECORD)
    if fashionclip and (fashionclip / FASHIONCLIP_WEIGHTS).is_file():
        return None
    return "SKIPPED (no FashionCLIP; run bash scripts/download.sh --with-fashionclip)"


def detail_skip(stage: Stage) -> str | None:
    detail = Path(stage.out("main_cir_per_query")) / run_layout.unit_name("context", 1) / run_layout.DETAIL_CIR_MAIN
    return None if detail.is_file() else f"SKIPPED (needs {detail} from the text_length step)"


def two_tower_kept(stage: Stage) -> str | None:
    """A completed training (Table 8 written after all seeds) is kept: two_tower.py --train refuses an existing models/
    folder, so running the analyses of a run again would otherwise report FAILED for valid results. An interrupted
    training (models/ without Table 8) still goes to two_tower.py and is refused there."""
    out = Path(stage.out("two_tower"))
    table = out / run_layout.TABLE8_TWO_TOWER
    if (out / run_layout.TWO_TOWER_MODELS).is_dir() and table.is_file() and table.stat().st_size > 0:
        day = dt.datetime.fromtimestamp(table.stat().st_mtime).strftime("%Y-%m-%d")
        return f"PASSED (kept: the models and Table 8 of {day}; training again needs a new --out-dir)"
    return None


def plan(step: str, stage: Stage) -> tuple[list, list[list[str]]]:
    """(the checks in order, each giving a status line that ends the step or None; the commands, each run only after
    the one before it passed)."""
    run = ["--run-root", stage.run]
    if step == "text_length":
        return [gpu_skip], [stage.command("main_cir_per_query", run),
                            stage.command("text_length", [], ["--label", Path(stage.run).name])]
    if step == "temperature":  # CPU; uses the per-query files of text_length when present
        return [], [stage.command("temperature_sensitivity", run, polyvore=False)]
    if step == "counterfactual":  # the pairs are drawn from the seed-1 per-query file of text_length
        device = ["--device", "cuda"] if stage.has_gpu() else []  # CUDA with float16 autocast
        return [detail_skip, fashionclip_skip], [stage.command("counterfactual", run, device)]
    if step == "two_tower":
        return [two_tower_kept, gpu_skip], [stage.command("two_tower", ["--train"])]
    name, checks = {"color": ("color_analysis", [images_skip]), "figures": ("case_figures", [images_skip]),
                    "reliability": ("reliability", [gpu_skip]), "text_swap": ("text_swap", [gpu_skip]),
                    "outfit_generation": ("outfit_generation", [images_skip, fashionclip_skip])}[step]
    return checks, [stage.command(name, run)]


def run_step(step: str, stage: Stage) -> int:
    checks, commands = plan(step, stage)
    for check in checks:
        line = check(stage)
        if line is not None:
            stage.note(step, line)
            return 0
    log = stage.log(step)
    with open(log, "w", encoding="utf-8") as out:
        code = 0
        for command in commands:
            code = subprocess.run(command, cwd=HERE, stdout=out, stderr=subprocess.STDOUT, check=False).returncode
            if code:
                break
    stage.note(step, "PASSED" if code == 0 else f"FAILED (see {log})")
    return 1 if code else 0


def start(stage: Stage) -> int:
    if not run_layout.passed(Path(stage.run)):
        print(f"[EXTENSION BLOCKED] {stage.run}: RUN_STATUS is not PASSED", file=sys.stderr)
        return 2
    (stage.folder / run_layout.LOGS).mkdir(parents=True, exist_ok=True)
    stage.status.touch()
    if not os.environ.get("TORS_DATA_DIR"):
        print("[ERROR] set TORS_DATA_DIR to the run's data folder", file=sys.stderr)
        return 2
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    for name in ("start", "run", "where", "show"):
        p = sub.add_parser(name)
        if name == "run":
            p.add_argument("step", choices=STEPS)
        if name == "where":
            p.add_argument("which", choices=["status", "logs"])
        p.add_argument("--run-root", required=True, help="the completed full run")
        p.add_argument("--analyses-dir", default=None, help="the folder of the analyses of the run (default: the run)")
        p.add_argument("--out-dir", default=None,
                       help="the folder of the extensions (default: <analyses dir>/extensions)")
        if name == "run":
            p.add_argument("--polyvore-root", default=None)
            p.add_argument("--skip-gpu", action="store_true", help="skip the steps that need the GPU")
        if name == "show":
            p.add_argument("--prefix", required=True, help="the text before each line of the status file")
    args = parser.parse_args()
    if args.command == "list":
        print("\n".join(STEPS))
        return 0
    stage = Stage(args)
    if args.command == "start":
        return start(stage)
    if args.command == "run":
        return run_step(args.step, stage)
    if args.command == "where":
        print(stage.status if args.which == "status" else stage.folder / run_layout.LOGS)
        return 0
    for line in read_text(stage.status, missing="").splitlines():
        print(f"{args.prefix}{line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
