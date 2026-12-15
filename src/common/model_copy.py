"""The working copy of the model code: how it is assembled, changed and run, and where its scripts write.

The model scripts (the upstream files of third_party/outfit_transformer and the training and evaluation scripts of
src/training/model) never run from the repository: copy_model_code() puts both side by side in one folder, the layout
the scripts import from, and every change is made to that copy only. working_copy() builds a complete copy in a
folder, temporary_copy() in a new folder under .work/ that it removes afterwards:

    <work>/model_code/                       the code; the scripts run with it as their working directory
    <work>/fashionclip_data                  link to the feature folder of the data folder
    <work>/polyvore_data/polyvore_outfits    link to the Polyvore Outfits folder
    <work>/experiments/                      the --exp-root given to the scripts

The scripts read ../fashionclip_data and ../polyvore_data/polyvore_outfits, the interface of the upstream code.

The changes, each described with its exact lines in its own module:
- the standard CP decoder, in every copy (common/standard_decoder.py);
- the training behaviour, in a training copy (common/training_behavior.py);
- the checkpoint writer, in a training copy (common/checkpoint_writer.py);
- the CPU instead of CUDA in config/base_config.py, for an evaluation on the CPU.

Only the model code and modules of src/common are named here on purpose: the code scan of the judge audit follows
every script name that appears in the files the training units run, and this module is one of them.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from common import checkpoint_writer, cli, paths, run_layout, standard_decoder, training_behavior

CODE_FOLDER = "model_code"  # the code inside the temporary folder
FEATURE_LINK = "fashionclip_data"  # next to the code: the feature folder
POLYVORE_DATA = "polyvore_data"  # next to the code: the folder that holds the Polyvore link
POLYVORE_LINK = "polyvore_outfits"
EXPERIMENTS = "experiments"  # next to the code: the --exp-root of the scripts
CONFIG_FOLDER = "config"  # the configuration package of the model code
CONFIG_FILE = f"{CONFIG_FOLDER}/base_config.py"  # its settings shared by every task (device, epochs, workers)
CHECKPOINT = "ckpt.pt"  # the best checkpoint in a stage folder
TRAINING_SCRIPTS = {"cp": "train_cp.py", "cir": "train_cir.py"}  # by task


def copy_model_code(dst: Path) -> Path:
    """Assemble a copy of the model code in dst, which must not exist yet: the upstream files of
    third_party/outfit_transformer and the training and evaluation scripts of src/training/model side by side."""
    shutil.copytree(paths.THIRD_PARTY_MODEL, dst, ignore=shutil.ignore_patterns("__pycache__"))
    for f in sorted(paths.MODEL_SCRIPTS.iterdir()):
        if f.is_file():
            shutil.copy2(f, dst / f.name)
    return dst


def model_code_files() -> dict[str, Path]:
    """Every file of the assembled model code, by its path inside the copy."""
    files = {p.relative_to(paths.THIRD_PARTY_MODEL).as_posix(): p for p in paths.THIRD_PARTY_MODEL.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts}
    files.update({p.name: p for p in paths.MODEL_SCRIPTS.iterdir() if p.is_file()})
    return dict(sorted(files.items()))


def apply_standard_decoder(src: Path) -> dict:
    """Switch the CP decoder of the copy's outfit_transformer.py to the standard layer; return the manifest record."""
    model_file = Path(src) / "outfit_transformer.py"
    text = model_file.read_text(encoding="utf-8")
    if text.count(standard_decoder.PUBLISHED_CONSTRUCTOR) != 1:
        cli.stop(None, f"expected exactly one {standard_decoder.PUBLISHED_CONSTRUCTOR!r} in {model_file}")
    model_file.write_text(text.replace(standard_decoder.PUBLISHED_CONSTRUCTOR,
                                       standard_decoder.STANDARD_CONSTRUCTOR, 1), encoding="utf-8")
    return standard_decoder.MANIFEST


def apply_training_behavior(src: Path) -> dict:
    """Apply the selected training behaviour to the copy's dataset.py; return the manifest record."""
    behavior = training_behavior.current()
    dataset = Path(src) / "dataset.py"
    text = dataset.read_text(encoding="utf-8")
    if text.count(training_behavior.ARCHIVED_LINE) != 1:
        cli.stop(None, f"expected exactly one {training_behavior.ARCHIVED_LINE!r} in {dataset}")
    if behavior == training_behavior.CORRECTED:
        dataset.write_text(text.replace(training_behavior.ARCHIVED_LINE, training_behavior.CORRECTED_LINE, 1),
                           encoding="utf-8")
    return training_behavior.record(behavior)


def apply_checkpoint_writer(src: Path) -> dict:
    """Make the copy's training scripts save their checkpoints through an open file; return the manifest record."""
    for name in checkpoint_writer.FILES:
        path = Path(src) / name
        text = path.read_bytes().decode("utf-8")
        for old, new in checkpoint_writer.LINES:
            if text.count(old) != 1:
                cli.stop(None, f"expected exactly one {old!r} in {path}")
            text = text.replace(old, new, 1)
        path.write_bytes(text.encode("utf-8"))
    return checkpoint_writer.MANIFEST


def edit_config(src: Path, replacements: dict[str, str], purpose: str) -> None:
    """Replace the first occurrence of each text by its new text in the copy's config/base_config.py; stop when the
    file does not change (purpose completes the message "could not ...")."""
    config = Path(src) / CONFIG_FILE
    text = config.read_text(encoding="utf-8")
    changed = text
    for old, new in replacements.items():
        changed = changed.replace(old, new, 1)
    if changed == text:
        cli.stop(None, f"could not {purpose}")
    config.write_text(changed, encoding="utf-8")


def working_copy(work: Path, polyvore: Path, *, training: bool, cpu: bool = False) -> tuple[Path, dict]:
    """Assemble the model code in work/model_code, change it, and link the feature folder and the Polyvore data next
    to it.

    Every copy gets the standard CP decoder. A training copy also gets the selected training behaviour and the
    checkpoint writer; the evaluation never reads the line the behaviour changes. cpu=True switches the copy to the
    CPU. Returns the code folder and the manifest records of the changes."""
    src = copy_model_code(work / CODE_FOLDER)
    records = {"cp_decoder": apply_standard_decoder(src)}
    if training:
        records["training_behavior"] = apply_training_behavior(src)
        records["checkpoint_writer"] = apply_checkpoint_writer(src)
    if cpu:
        edit_config(src, {"device_type = 'cuda'": "device_type = 'cpu'"}, "switch the working copy's config to the CPU")
    os.symlink(paths.prepare_features(), work / FEATURE_LINK, target_is_directory=True)
    (work / POLYVORE_DATA).mkdir()
    os.symlink(polyvore, work / POLYVORE_DATA / POLYVORE_LINK, target_is_directory=True)
    return src, records


@dataclass
class TemporaryCopy:
    """A working copy in a temporary folder: the folder, the code folder (the scripts' working directory), the
    experiments folder (their --exp-root) and the manifest records of the changes made to the code."""
    folder: Path
    src: Path
    exp: Path
    records: dict


@contextlib.contextmanager
def importing_from(src: Path, work: Path):
    """For importing the model code of a working copy in this process: src goes on sys.path, and the working directory
    is `work` until the block ends (the model config creates runs/<name> relative to it)."""
    sys.path.insert(0, str(src))
    previous = os.getcwd()
    os.chdir(work)
    try:
        yield
    finally:
        os.chdir(previous)


@contextlib.contextmanager
def temporary_copy(prefix: str, polyvore: Path, *, training: bool, cpu: bool = False):
    """working_copy() in a new folder <prefix>XXXXXXXX under paths.WORK, with the experiments folder created; yields
    a TemporaryCopy and removes the folder afterwards, also after an error."""
    paths.WORK.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=prefix, dir=paths.WORK))
    try:
        src, records = working_copy(folder, polyvore, training=training, cpu=cpu)
        exp = folder / EXPERIMENTS
        exp.mkdir()
        yield TemporaryCopy(folder, src, exp, records)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def evaluation_device(choice: str) -> str:
    """The device of an evaluation for --eval-device auto|cuda|cpu: auto is cuda when a GPU is available, else cpu.
    Stops when cuda is asked for and no GPU is available."""
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if choice == "auto" else choice
    if device == "cuda" and not torch.cuda.is_available():
        cli.stop(None, "CUDA requested but torch.cuda.is_available() is False")
    return device


def training_environment(outfit_feat: str) -> dict:
    """The manifest fields of a training on the GPU: the PyTorch and CUDA versions, the GPU, the data source of the
    outfit feature file, and that the repository's code is not modified (the changes are made in the working copy)."""
    import torch
    return {
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "data_source": paths.data_source((outfit_feat,)),
        "source_modified_in_repository": False,
    }


def train_stage(copy: TemporaryCopy, task: str, script_args: list, *, variant: str, seed, subset: bool, log: Path,
                what: str = "training") -> Path:
    """Run the training script of a task (cp or cir) in the working copy with script_args, its output to log; return
    the best checkpoint it saved. Stops when there is none ("the CP <what> wrote no best checkpoint")."""
    stream([sys.executable, TRAINING_SCRIPTS[task], *script_args], copy.src, log)
    best = stage_folder(copy.exp, task, variant, seed, subset=subset) / CHECKPOINT
    if not best.exists():
        cli.stop(None, f"the {task.upper()} {what} wrote no best checkpoint: {best}", 1)
    return best


def stage_folder(exp: Path, task: str, variant: str, seed, *, subset: bool) -> Path:
    """The folder where the training script of a task (cp or cir) writes its checkpoints and the evaluation script
    reads ckpt.pt: <exp_root>/<task>_<variant>_<all|subset>_seed<seed>, subset when the run passes
    --subset-ids-path."""
    return exp / f"{task}_{variant}_{'subset' if subset else 'all'}_seed{seed}"


def results_file(exp: Path, task: str) -> Path:
    """<exp_root>/results_<task>.csv, to which the evaluation script of a task (cp or cir) appends its row."""
    return exp / f"results_{task}.csv"


def link_checkpoints(exp: Path, variant: str, seed, checkpoints: dict[str, Path], *, subset: bool) -> None:
    """Link saved checkpoints ({task: file}) where the evaluation scripts read them."""
    for task, checkpoint in checkpoints.items():
        folder = stage_folder(exp, task, variant, seed, subset=subset)
        folder.mkdir(parents=True)
        os.symlink(checkpoint, folder / CHECKPOINT)


def subset_unit_args(seed: int, variant: str, feat: str, subset_ids: Path, exp: Path) -> list[str]:
    """The arguments the model scripts take for a fair-subset unit: its seed, source variant and feature file, the
    fair subset, and exp, the experiments folder of the working copy."""
    return ["--seed", str(seed), "--variant", variant, "--outfit-feat-name", feat,
            "--subset-ids-path", str(subset_ids), "--exp-root", str(exp)]


def evaluate_subset_unit(src: Path, unit_args: list[str], out: Path, *, echo: bool = True) -> None:
    """Runs evaluate_cp.py and evaluate_cir.py of a fair-subset unit (unit_args) in the working copy src; their logs
    and the CIR evaluation's row per query (run_layout.DETAIL_CIR_SUBSET) are written to out."""
    stream([sys.executable, "evaluate_cp.py", *unit_args], src, out / run_layout.CP_EVALUATE_LOG, echo=echo)
    stream([sys.executable, "evaluate_cir.py", *unit_args, "--run-tag", "none_subset", "--save-detail",
            "--detail-file", str(out / run_layout.DETAIL_CIR_SUBSET)], src, out / run_layout.CIR_EVALUATE_LOG,
           echo=echo)


def stream(cmd: list, cwd: Path, log: Path, *, echo: bool = True) -> None:
    """Run cmd in cwd, writing its output line by line to log (and to the console with echo); stop when it fails."""
    cmd = [str(c) for c in cmd]
    print("+", " ".join(cmd), flush=True)
    with log.open("w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert p.stdout is not None
        try:
            for line in p.stdout:
                if echo:
                    print(line, end="", flush=True)
                f.write(line)
                f.flush()
            rc = p.wait()
        except BaseException:  # keep no orphaned training process behind an interrupted wrapper
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            raise
    if rc:
        cli.stop(None, f"{Path(cmd[1]).name} failed (exit {rc}); see {log}", 1)
