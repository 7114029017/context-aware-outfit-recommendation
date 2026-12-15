#!/usr/bin/env python3
"""Package one completed full run as a result set.

Copies the run's seed-level raw results and summaries into <results-dir>/raw/<run_id>/ and
<results-dir>/summary/<run_id>/, its environment evidence into environment/<run_id>/ of the repository, and writes:

- <results-dir>/summary/<run_id>/seed_index.csv: one row per training unit with manifest, checkpoint and result
  hashes, best epochs and runtime;
- <results-dir>/final_reference_manifest.json: run ID, repository, commit, seeds, environment, split checksums, the
  70 checkpoint hashes, result locations and program hashes;
- <results-dir>/SHA256SUMS_<run_id>.txt: hashes of every file written above.

Checkpoint hashes are taken from the run's manifests and cross-checked between manifests; --verify-checkpoints also
re-hashes the 70 checkpoint files. No model is trained or evaluated.

Usage:
    python scripts/tools/package_run.py --run-root RUN [--results-dir DIR] [--verify-checkpoints]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.cli import stop  # noqa: E402
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.io import read_json, read_text, relative_path, sha256  # noqa: E402
from common.units import ABLATION_VARIANTS, MAIN_VARIANTS, SEEDS  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

PACKAGE_RAW = "raw"  # <results dir>/raw/<run>/: the records and unit outputs of a run
PACKAGE_SUMMARY = "summary"  # <results dir>/summary/<run>/: the tables of a run
LOG_TIME = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
SEED_INDEX_FIELDS = (
    "family", "variant", "seed", "status", "git_commit", "training_manifest_sha256",
    "evaluation_manifest_sha256",
    "runtime_seconds_from_saved_log_span", "runtime_source_logs", "cp_checkpoint_sha256",
    "cir_checkpoint_sha256", "cp_best_epoch", "cir_best_epoch", "cp_results_sha256",
    "cir_results_sha256", "detail_results_sha256", "candidate_id_sha256",
)


def data_source_label(run: Path) -> str:
    """The data folder of data_source.txt relative to the repository (level3_full_rebuild.sh writes an absolute local
    path; the published records keep no local path)."""
    path = run / run_layout.DATA_SOURCE
    value = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    if not value:
        stop(STEP, f"{path} is missing or empty")
    try:
        return str(Path(value).resolve().relative_to(paths.REPO_ROOT))
    except ValueError:
        return Path(value).name


class Packager:
    def __init__(self, run: Path, results_dir: Path) -> None:
        self.run = run
        self.run_id = run.name
        self.results_dir = results_dir
        self.raw = results_dir / PACKAGE_RAW / self.run_id
        self.summary = results_dir / PACKAGE_SUMMARY / self.run_id
        self.environment = paths.ENVIRONMENT / self.run_id
        self.written: list[Path] = []

    def copy(self, source: Path, target: Path, required: bool = True) -> bool:
        if not source.is_file():
            if required:
                stop(STEP, f"missing run file: {source}")
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        self.written.append(target)
        return True

    def copy_tree(self, source: Path, target: Path, skip: tuple[str, ...] = ()) -> None:
        """Every file below SOURCE, except those below its folders named in SKIP; stops when SOURCE is missing."""
        if not source.is_dir():
            stop(STEP, f"missing run directory: {source}")
        for path in sorted(p for p in source.rglob("*") if p.is_file()):
            if path.relative_to(source).parts[0] not in skip:
                self.copy(path, target / path.relative_to(source))

    def write(self, target: Path, text: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        self.written.append(target)

    # ---- copies -----------------------------------------------------------
    def copy_raw(self) -> None:
        identity = self.raw / "run_identity"
        for name in (run_layout.RUN_STATUS, run_layout.STARTED_UTC, run_layout.FINISHED_UTC, run_layout.GIT_COMMIT,
                     run_layout.GIT_STATUS_START, run_layout.REPRODUCTION_SUMMARY_JSON,
                     run_layout.REPRODUCTION_SUMMARY_MD):
            self.copy(self.run / name, identity / name)
        self.copy(self.run / run_layout.GIT_REMOTE, identity / run_layout.GIT_REMOTE, required=False)
        # data source and training behavior of the run (written by level3_full_rebuild.sh); the data source is written
        # relative to the repository
        (identity / run_layout.DATA_SOURCE).write_text(data_source_label(self.run) + "\n", encoding="utf-8")
        self.written.append(identity / run_layout.DATA_SOURCE)
        self.copy(self.run / run_layout.TRAINING_BEHAVIOR, identity / run_layout.TRAINING_BEHAVIOR)
        self.copy(run_layout.logs_dir(self.run) / "final_terminal_summary.txt",
                  identity / "final_terminal_summary.txt", required=False)
        for variant in MAIN_VARIANTS:
            for seed in SEEDS:
                unit = run_layout.unit_dir(self.run, variant, seed)
                out = run_layout.main_dir(self.raw) / run_layout.unit_name(variant, seed)
                self.copy(unit / run_layout.FULL_TRAIN_MANIFEST, out / run_layout.FULL_TRAIN_MANIFEST)
                for name in (run_layout.EVALUATION_MANIFEST, run_layout.RESULTS_CP, run_layout.RESULTS_CIR):
                    self.copy(run_layout.evaluation_dir(unit) / name, out / name)
        for variant in ABLATION_VARIANTS:
            for seed in SEEDS:
                unit = run_layout.ablation_unit_dir(self.run, variant, seed)
                out = run_layout.ablation_dir(self.raw) / run_layout.unit_name(variant, seed)
                for name in (run_layout.FAIR_SUBSET_RUN_MANIFEST, run_layout.RESULTS_CP_SUBSET,
                             run_layout.RESULTS_CIR_SUBSET, run_layout.DETAIL_CIR_SUBSET):
                    self.copy(unit / name, out / name)
        fair = self.raw / "fair_subset"
        recon = run_layout.fair_subset_dir(self.run)
        self.copy(recon / run_layout.FAIR_SUBSET_RECONSTRUCTION_MANIFEST,
                  fair / run_layout.FAIR_SUBSET_RECONSTRUCTION_MANIFEST)
        self.copy(recon / run_layout.SHA256SUMS, fair / run_layout.SHA256SUMS)
        ablation = run_layout.ablation_dir(self.run)
        self.copy(ablation / run_layout.FAIR_SUBSET_CIR_SCOPE_AUDIT, fair / run_layout.FAIR_SUBSET_CIR_SCOPE_AUDIT)
        self.copy(ablation / run_layout.FAIR_SUBSET_OR_QUERY_IDS, fair / run_layout.OR_QUERY_IDS, required=False)

    def copy_summary(self) -> None:
        main = self.run / run_layout.MAIN
        for name in (run_layout.MAIN_REPRODUCTION_SUMMARY, run_layout.MAIN_REPRODUCTION_ACCEPTANCE):
            self.copy(run_layout.main_summary(self.run) / name, run_layout.main_dir(self.summary) / name)
        self.copy_tree(main / run_layout.COLLECTED, run_layout.main_collected(self.summary))
        self.copy_tree(run_layout.ablation_summary(self.run), self.summary / run_layout.ABLATION)
        self.copy_tree(self.run / run_layout.STATISTICS, self.summary / run_layout.STATISTICS)
        self.copy_tree(self.run / run_layout.RESULTS_REPORT, self.summary / run_layout.RESULTS_REPORT)
        self.copy_tree(run_layout.secondary_dir(self.run), self.summary / run_layout.SECONDARY,
                       skip=("preflight",))  # the outputs of the secondary analyses, not their input inventory
        self.copy_tree(self.run / run_layout.ENVIRONMENT, self.environment)

    # ---- seed index -------------------------------------------------------
    def runtime(self, first_log: Path, last_log: Path) -> int:
        def stamp(path: Path, last: bool) -> datetime:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            for line in (reversed(lines) if last else lines):
                match = LOG_TIME.match(line)
                if match:
                    return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
            stop(STEP, f"no timestamp in log: {path}")
        return int((stamp(last_log, True) - stamp(first_log, False)).total_seconds())

    def seed_index(self, commit: str, verify_checkpoints: bool) -> list[dict]:
        rows = []
        for variant in MAIN_VARIANTS:
            for seed in SEEDS:
                unit = run_layout.unit_dir(self.run, variant, seed)
                train = unit / run_layout.FULL_TRAIN_MANIFEST
                evaluation = run_layout.evaluation_dir(unit) / run_layout.EVALUATION_MANIFEST
                tm, em = read_json(train, step=STEP), read_json(evaluation, step=STEP)
                for key in ("cp_checkpoint_sha256", "cir_checkpoint_sha256"):
                    if tm[key] != em[key]:
                        stop(STEP, f"{unit}: {key} differs between training and evaluation manifests")
                for name, key in ((run_layout.RESULTS_CP, "results_cp_sha256"),
                                  (run_layout.RESULTS_CIR, "results_cir_sha256")):
                    if sha256(run_layout.evaluation_dir(unit) / name) != em[key]:
                        stop(STEP, f"{unit}: {name} no longer matches its evaluation manifest")
                if verify_checkpoints:
                    for name, key in ((run_layout.CP_BEST_CKPT, "cp_checkpoint_sha256"),
                                      (run_layout.CIR_BEST_CKPT, "cir_checkpoint_sha256")):
                        if sha256(unit / name) != tm[key]:
                            stop(STEP, f"{unit}: {name} does not match its manifest")
                rows.append({
                    "family": "main", "variant": variant, "seed": seed, "status": em["status"],
                    "git_commit": commit, "training_manifest_sha256": sha256(train),
                    "evaluation_manifest_sha256": sha256(evaluation),
                    "runtime_seconds_from_saved_log_span": self.runtime(unit / run_layout.CP_FULL_TRAIN_LOG,
                                                                        unit / run_layout.CIR_FULL_TRAIN_LOG),
                    "runtime_source_logs": "cp_full_train.log;cir_full_train.log",
                    "cp_checkpoint_sha256": tm["cp_checkpoint_sha256"],
                    "cir_checkpoint_sha256": tm["cir_checkpoint_sha256"],
                    "cp_best_epoch": tm["cp_best_epoch"], "cir_best_epoch": tm["cir_best_epoch"],
                    "cp_results_sha256": em["results_cp_sha256"], "cir_results_sha256": em["results_cir_sha256"],
                    "detail_results_sha256": "", "candidate_id_sha256": "",
                })
        for variant in ABLATION_VARIANTS:
            for seed in SEEDS:
                unit = run_layout.ablation_unit_dir(self.run, variant, seed)
                manifest = unit / run_layout.FAIR_SUBSET_RUN_MANIFEST
                fm = read_json(manifest, step=STEP)
                if verify_checkpoints:
                    for name, stage in ((run_layout.CP_BEST_CKPT, "cp"), (run_layout.CIR_BEST_CKPT, "cir")):
                        if sha256(unit / name) != fm[stage]["sha256"]:
                            stop(STEP, f"{unit}: {name} does not match its manifest")
                rows.append({
                    "family": "candidate_ablation", "variant": variant, "seed": seed, "status": fm["status"],
                    "git_commit": commit, "training_manifest_sha256": sha256(manifest),
                    "evaluation_manifest_sha256": "",
                    "runtime_seconds_from_saved_log_span": self.runtime(unit / run_layout.CP_TRAIN_LOG,
                                                                        unit / run_layout.CIR_TRAIN_LOG),
                    "runtime_source_logs": "cp_train.log;cir_train.log",
                    "cp_checkpoint_sha256": fm["cp"]["sha256"], "cir_checkpoint_sha256": fm["cir"]["sha256"],
                    "cp_best_epoch": fm["cp"]["best_epoch"], "cir_best_epoch": fm["cir"]["best_epoch"],
                    "cp_results_sha256": sha256(unit / run_layout.RESULTS_CP_SUBSET),
                    "cir_results_sha256": sha256(unit / run_layout.RESULTS_CIR_SUBSET),
                    "detail_results_sha256": sha256(unit / run_layout.DETAIL_CIR_SUBSET),
                    "candidate_id_sha256": fm["identity"]["candidate_id_sha256"],
                })
        if len(rows) != 35 or len({r["cp_checkpoint_sha256"] for r in rows}
                                  | {r["cir_checkpoint_sha256"] for r in rows}) != 70:
            stop(STEP, "expected 35 units with 70 distinct checkpoint hashes")
        return rows

    # ---- final manifest ---------------------------------------------------
    def final_manifest(self, commit: str, rows: list[dict], verified: bool) -> dict:
        env = read_json(run_layout.environment_dir(self.run) / run_layout.ENVIRONMENT_VALIDATION, step=STEP)
        runtime = env["torch_runtime"]
        cudnn = int(runtime["cudnn_version"])
        started = read_text(self.run / run_layout.STARTED_UTC, step=STEP).strip()
        finished = read_text(self.run / run_layout.FINISHED_UTC, step=STEP).strip()
        seconds = int((datetime.fromisoformat(finished.replace("Z", "+00:00"))
                       - datetime.fromisoformat(started.replace("Z", "+00:00"))).total_seconds())
        status_lines = read_text(self.run / run_layout.GIT_STATUS_START, step=STEP).strip().splitlines()
        branch = status_lines[0].removeprefix("## ").split("...")[0] if status_lines else "not_available"
        remote = self.run / run_layout.GIT_REMOTE
        scope = read_json(run_layout.ablation_dir(self.run) / run_layout.FAIR_SUBSET_CIR_SCOPE_AUDIT, step=STEP)
        evidence = read_json(run_layout.statistics_dir(self.run) / run_layout.STATISTICAL_EVIDENCE, step=STEP)
        fair_summary = read_json(run_layout.ablation_summary(self.run) / run_layout.FAIR_SUBSET_SUMMARY, step=STEP)

        def sums(path: Path) -> dict:
            return {name: digest for digest, name in
                    (line.split("  ", 1) for line in read_text(path, step=STEP).strip().splitlines() if line)}

        def summary_path(run_relative: str) -> str:
            summary = run_layout.ablation_summary(Path()).as_posix()
            mapped = run_relative.replace(f"{summary}/", f"{run_layout.ABLATION}/", 1)
            return relative_path(self.summary / mapped, paths.REPO_ROOT, resolve=True, outside="resolved")

        behavior = self.run / run_layout.TRAINING_BEHAVIOR
        return {
            "official_run_id": self.run_id,
            "classification": "completed full run, packaged as a result set",
            "data_source": data_source_label(self.run),
            "training_behavior": read_text(behavior, step=STEP).strip(),
            "repository": {
                "url": read_text(remote, step=STEP).strip() if remote.is_file() else "not_available",
                "branch": branch, "commit": commit, "git_status_start": status_lines,
            },
            "execution": {
                "run_status": read_text(self.run / run_layout.RUN_STATUS, step=STEP).strip(), "started_utc": started,
                "finished_utc": finished, "duration_seconds": seconds,
                "duration_hms": f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}",
            },
            "training_units": {"main": 10, "fair_subset_ablation": 25, "total": len(rows)},
            "seeds": list(SEEDS),
            "environment": {
                "python": env["python"].split()[0], "platform": env.get("platform"),
                "torch_cuda": runtime.get("torch_cuda_version"),
                "cudnn": f"{cudnn // 10000}.{cudnn % 10000 // 100}.{cudnn % 100}",
                "gpu": sorted({d["name"] for d in runtime.get("devices", [])}),
                "packages": {name: info.get("installed_version") for name, info in env.get("packages", {}).items()},
            },
            "splits": {
                "main_manifests_sha256": sums(self.run / run_layout.FROZEN_SPLITS / run_layout.SHA256SUMS),
                "fair_subset_sha256": sums(run_layout.fair_subset_dir(self.run) / run_layout.SHA256SUMS),
                "or_query_membership_sha256": scope.get("evaluable_query_membership_sha256",
                                                        fair_summary.get("evaluation_query_membership_sha256")),
                "or_evaluable_queries": scope["observed_preserved_evaluator_semantics"]["evaluable_questions"],
            },
            "checkpoints": {
                "hash_source": "re-hashed checkpoint files" if verified else "recorded in the run's manifests",
                "units": [{k: r[k] for k in ("family", "variant", "seed", "cp_checkpoint_sha256",
                                             "cir_checkpoint_sha256", "cp_best_epoch", "cir_best_epoch")}
                          for r in rows],
            },
            "results": {
                "raw": relative_path(self.raw, paths.REPO_ROOT, resolve=True, outside="resolved"),
                "summary": relative_path(self.summary, paths.REPO_ROOT, resolve=True, outside="resolved"),
                "seed_index": relative_path(self.summary / "seed_index.csv", paths.REPO_ROOT, resolve=True,
                                            outside="resolved"),
                "environment": relative_path(self.environment, paths.REPO_ROOT, resolve=True, outside="resolved"),
                "hash_manifest": relative_path(self.results_dir / f"SHA256SUMS_{self.run_id}.txt",
                                               paths.REPO_ROOT, resolve=True, outside="resolved"),
                "thesis_tables": {table: summary_path(path)
                                  for table, path in evidence.get("thesis_tables", {}).items()},
            },
            "programs": {
                "git_commit": commit,
                "statistics_script_sha256": evidence.get("analysis_script_sha256"),
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--results-dir", type=Path, default=paths.RESULTS)
    parser.add_argument("--verify-checkpoints", action="store_true",
                        help="Also re-hash the 70 checkpoint files (reads about 1.8 GB).")
    args = parser.parse_args()

    run = args.run_root.expanduser().resolve()
    if read_text(run / run_layout.RUN_STATUS, step=STEP).strip() != "PASSED":
        stop(STEP, f"run is not PASSED: {run}")
    packager = Packager(run, args.results_dir.expanduser().resolve())
    for target in (packager.raw, packager.summary, packager.environment):
        if target.exists():
            stop(STEP, f"refusing to overwrite existing output: {target}")
    commit = read_text(run / run_layout.GIT_COMMIT, step=STEP).strip()

    rows = packager.seed_index(commit, args.verify_checkpoints)
    packager.copy_raw()
    packager.copy_summary()
    seed_index = packager.summary / "seed_index.csv"
    seed_index.parent.mkdir(parents=True, exist_ok=True)
    with seed_index.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SEED_INDEX_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    packager.written.append(seed_index)
    manifest = packager.final_manifest(commit, rows, args.verify_checkpoints)
    packager.write(packager.results_dir / "final_reference_manifest.json",
                   json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    sums = packager.results_dir / f"SHA256SUMS_{packager.run_id}.txt"
    lines = sorted(f"{sha256(p)}  {p.resolve().relative_to(packager.results_dir)}"
                   for p in packager.written if p.resolve().is_relative_to(packager.results_dir))
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[PACKAGED] {packager.run_id}: {len(rows)} units, {len(packager.written)} files")
    print(f"[PACKAGED] final manifest: {packager.results_dir / 'final_reference_manifest.json'}")
    print(f"[PACKAGED] hash manifest: {sums} ({len(lines)} files)")


if __name__ == "__main__":
    main()
