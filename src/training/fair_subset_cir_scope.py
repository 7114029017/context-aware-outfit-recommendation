#!/usr/bin/env python3
"""Count the CIR queries that evaluate_cir.py evaluates on the fair subset: the denominator of the subset Recall@K.

No checkpoint, embedding or GPU is needed: the count follows the evaluator's rules at the level of item IDs.
evaluate_cir.py keeps, for each fine-grained category, the first 3,000 distinct items of the test split and then of
the training split, and evaluates a test FITB question only when the answer's category reaches 3,000. Its loop over
the training split stops (break) at the first category that the test split lacks; that is the count the units
evaluate. The count with "continue" in place of "break" is reported as a sensitivity figure only.

Reads the run's fair subset and its reconstruction manifest (RUN/ablation/fair_subset_reconstruction/, written by
src/training/rebuild_fair_subset.py; its inputs are checked by SHA-256), the Polyvore splits, metadata and test FITB
questions. Writes RUN/ablation/fair_subset_cir_scope_audit.json (counts per category, the checks and the SHA-256 of
every input) and RUN/ablation/fair_subset_or_query_ids.csv (the evaluable queries: set_id, target_item_id,
target_item_fg, sorted). Every fair-subset unit must evaluate exactly these queries. src/training/ablation.sh runs it
after the reconstruction; a scope report that is there already is kept.

Usage:
    python src/training/fair_subset_cir_scope.py --run-root RUN --polyvore-root PATH [--expect-count N]

Exit 0 when every check passes or the scope report is kept; 3 when a check fails (the outputs are written); 2 when an
input is missing or invalid or the query file exists without the scope report (nothing is written).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from common import cir_pool  # noqa: E402
from common import paths  # noqa: E402
from common import run_layout  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import read_json, sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

EXPECTED_SPLITS = {"train": 16995, "valid": 3000, "test": 15145}


def subset_fg2ims(outfits: list[dict], metadata: dict, keep: set[str]):
    """fg2ims of the subset, with the traversal order, insertion order, duplicated items and category key types of
    UIUCPolyvoreRetrievalDataset.__init__ followed by the subset filter; im2fg and the image index cover the split."""
    fg2ims = {}
    im2fg = {}
    im_map = {}
    seen_outfits = set()
    for outfit in outfits:
        sid = str(outfit["set_id"])
        if sid in seen_outfits:
            stop(STEP, f"duplicate set_id in the split: {sid}")
        seen_outfits.add(sid)
        for item in outfit["items"]:
            item_id = str(item["item_id"])
            if item_id not in metadata:
                stop(STEP, f"item missing from the metadata: {item_id}")
            fg = metadata[item_id]["category_id"]
            if not isinstance(fg, (int, str)):
                stop(STEP, f"invalid category_id for item {item_id}: {fg!r}")
            im2fg[item_id] = fg
            image_key = f'{sid}_{int(item["index"])}'
            if image_key in im_map:
                stop(STEP, f"duplicate image key: {image_key}")
            im_map[image_key] = item_id
            if sid in keep:
                fg2ims.setdefault(fg, {}).setdefault(sid, []).append(item_id)
    return fg2ims, im2fg, im_map, seen_outfits


def pool_size_by_fg(test_fg: dict, train_fg: dict, *, stop_at_missing_category: bool):
    """The distractor pools of evaluate_cir.py at the level of item IDs (common/cir_pool.py): the full pools, the
    category where the loop over the training split stopped, and the size of every pool.
    stop_at_missing_category=True is the evaluator's loop (break); False continues instead."""
    pools, stopped = cir_pool.candidate_pools(test_fg, train_fg, stop_at_missing=stop_at_missing_category)
    kept = {fg: items for fg, items in pools.items() if len(items) >= cir_pool.POOL_SIZE}
    return kept, None if stopped is None else str(stopped), {str(fg): len(items) for fg, items in pools.items()}


def question_scope(questions: list, keep_ids: set[str], im_map: dict, im2fg: dict, eligible_fg: set,
                   pairs: list | None = None):
    """Count the evaluable CIR questions; append (set_id, target_item_id, target_item_fg) to pairs."""
    total = 0
    subset = 0
    evaluable = 0
    no_fg = Counter()
    included = Counter()
    subset_ids_seen = set()
    missing = []
    for i, question in enumerate(questions):
        total += 1
        if not isinstance(question, dict) or not question.get("question") or not question.get("answers"):
            stop(STEP, f"malformed FITB question at {i}")
        query_id = str(question["question"][0]).split("_")[0]
        # as load_fitb_questions: the outfit of a question is the outfit of its first question image
        if query_id not in keep_ids:
            continue
        subset += 1
        subset_ids_seen.add(query_id)
        valid_answers = []
        for raw in question["answers"]:
            key = str(raw)
            if key not in im_map:
                missing.append({"query": query_id, "answer": key, "why": "not found in test id2im"})
                continue
            if key.split("_")[0] == query_id:
                valid_answers.append(im_map[key])
        if len(valid_answers) != 1:
            missing.append({"query": query_id, "matched_gt_answers": len(valid_answers)})
            continue
        target = valid_answers[0]
        if target not in im2fg:
            stop(STEP, f"answer item missing from the test im2fg: {target}")
        fg = im2fg[target]
        if fg not in eligible_fg:
            no_fg[str(fg)] += 1
            continue
        evaluable += 1
        included[str(fg)] += 1
        if pairs is not None:
            pairs.append((query_id, str(target), str(fg)))
    return {
        "fitb_questions_total": total,
        "fitb_questions_in_subset": subset,
        "distinct_subset_fitb_ids": len(subset_ids_seen),
        "evaluable_questions": evaluable,
        "excluded_due_to_fg_pool_below_3000": subset - evaluable - len(missing),
        "included_questions_by_fg": dict(sorted(included.items())),
        "excluded_questions_by_fg": dict(sorted(no_fg.items())),
        "question_parse_anomalies": missing[:20],
        "question_parse_anomaly_count": len(missing),
    }


def checked_subset(ids_path: Path, manifest_path: Path) -> tuple[set[str], dict]:
    """The fair subset's outfit IDs and its reconstruction manifest's overlap with each split; stops unless the manifest
    passes, its inputs still have the SHA-256 it recorded and the ID file holds its number of distinct IDs."""
    if not ids_path.is_file() or not manifest_path.is_file():
        stop(STEP, "the fair subset and its reconstruction manifest are required")
    subset_manifest = read_json(manifest_path, step=STEP)
    n_candidates = subset_manifest.get("candidate_unique_ids")
    subset_splits = subset_manifest.get("candidate_overlap_by_split")
    if subset_manifest.get("gates_passed") is not True or not isinstance(subset_splits, dict):
        stop(STEP, "the reconstruction manifest does not pass")
    inputs = subset_manifest.get("source_files")
    if not isinstance(inputs, list) or not inputs or any(
            not Path(x["path"]).is_file() or sha256(Path(x["path"])) != x["sha256"] for x in inputs):
        stop(STEP, "an input of the reconstruction changed, or the manifest lists no inputs")
    ids = ids_path.read_text(encoding="utf-8").splitlines()
    keep = set(ids)
    if len(ids) != len(keep) or len(ids) != n_candidates:
        stop(STEP, f"expected {n_candidates} distinct outfit IDs in {ids_path}")
    return keep, subset_splits


def checked_splits(polyvore: Path, keep: set[str],
                   subset_splits: dict) -> tuple[dict[str, Path], dict[str, list], dict[str, int]]:
    """The Polyvore split files, their outfits and the subset's overlap with each; stops unless every split has its
    expected size without a duplicate outfit, the overlaps equal the manifest's and the subset partitions into the
    splits."""
    split_paths = {s: polyvore / paths.DISJOINT / f"{s}.json" for s in EXPECTED_SPLITS}
    outfits = {s: read_json(p, step=STEP) for s, p in split_paths.items()}
    split_ids = {}
    coverage = {}
    for split, rows in outfits.items():
        if not isinstance(rows, list) or len(rows) != EXPECTED_SPLITS[split]:
            stop(STEP, f"unexpected size of disjoint/{split}.json")
        sid = [str(row["set_id"]) for row in rows]
        if len(sid) != len(set(sid)):
            stop(STEP, f"duplicate set_id in {split}")
        split_ids[split] = set(sid)
        coverage[split] = len(split_ids[split] & keep)
        if coverage[split] != subset_splits[split]:
            stop(STEP, f"unexpected {split} overlap: {coverage[split]}")
    if set.union(*split_ids.values()) != set.union(*split_ids.values(), keep):
        stop(STEP, "the subset holds IDs outside the Polyvore splits")
    if sum(map(len, split_ids.values())) != len(set.union(*split_ids.values())):
        stop(STEP, "the Polyvore splits overlap")
    if sum(coverage.values()) != len(keep):
        stop(STEP, "the subset does not partition into train, valid and test")
    return split_paths, outfits, coverage


@dataclass
class QueryCount:
    """The CIR queries of the fair subset. Under the evaluator's rules: the pools that reach 3,000 items, the category
    where its loop over the training split stopped, the size of every pool, the counts, and the evaluable queries
    (sorted) with their membership SHA-256. With "continue" in place of "break": the pools, sizes and counts."""
    evaluator_pools: dict[int | str, list[str]]
    stop_fg: str | None
    evaluator_raw: dict[str, int]
    scope: dict[str, object]
    pairs: list[tuple[str, str, str]]
    membership_sha: str
    continue_pools: dict[int | str, list[str]]
    continue_raw: dict[str, int]
    sensitivity: dict[str, object]


def subset_query_count(outfits: dict[str, list], keep: set[str], metadata_path: Path,
                       questions_path: Path) -> QueryCount:
    """Counts the evaluable CIR queries of the subset as the evaluator selects them, and with "continue" in place of
    "break"; stops on invalid metadata or questions, or a question that appears twice among the evaluable ones."""
    metadata = read_json(metadata_path, step=STEP)
    if not isinstance(metadata, dict):
        stop(STEP, "the Polyvore metadata must map item IDs to records")
    test_fg, test_im2fg, test_im_map, _ = subset_fg2ims(outfits["test"], metadata, keep)
    train_fg, _, _, _ = subset_fg2ims(outfits["train"], metadata, keep)
    questions = read_json(questions_path, step=STEP)
    if not isinstance(questions, list):
        stop(STEP, "the test FITB questions must be a list")

    evaluator_pools, stop_fg, evaluator_raw = pool_size_by_fg(test_fg, train_fg, stop_at_missing_category=True)
    continue_pools, _, continue_raw = pool_size_by_fg(test_fg, train_fg, stop_at_missing_category=False)
    pairs: list[tuple[str, str, str]] = []
    scope = question_scope(questions, keep, test_im_map, test_im2fg, set(evaluator_pools), pairs)
    if len(set(pairs)) != len(pairs):
        stop(STEP, "an evaluable CIR question appears twice")
    pairs.sort()
    # the canonical form of the units' evaluation-membership SHA-256 (src/reporting/check_fair_subset_units.py)
    membership_sha = hashlib.sha256("\n".join("\t".join(p) for p in pairs).encode("utf-8")).hexdigest()
    sensitivity = question_scope(questions, keep, test_im_map, test_im2fg, set(continue_pools))
    return QueryCount(evaluator_pools, stop_fg, evaluator_raw, scope, pairs, membership_sha, continue_pools,
                      continue_raw, sensitivity)


def scope_report(count: QueryCount, coverage: dict[str, int], expect_count: int | None, query_ids_name: str,
                 inputs: list[Path]) -> dict:
    """The scope audit: the counts per category, the checks and the SHA-256 of every input (inputs[0] is the fair
    subset, inputs[1] its reconstruction manifest)."""
    scope, sensitivity = count.scope, count.sensitivity
    ids_path, manifest_path = inputs[0], inputs[1]
    match = expect_count is None or scope["evaluable_questions"] == expect_count
    source_consistent = (
        scope["question_parse_anomaly_count"] == 0
        and scope["fitb_questions_in_subset"] == coverage["test"]
        and scope["distinct_subset_fitb_ids"] == coverage["test"]
        and scope["fitb_questions_total"] == EXPECTED_SPLITS["test"]
    )
    passed = bool(match and source_consistent)

    return {
        "classification": "CIR Recall@K denominator of the fair subset, counted without checkpoint or inference",
        "source_semantics": "UIUCPolyvoreRetrievalDataset fg2ims creation -> evaluate_cir.py filter_fg2ims=True -> "
                            "test unique pool then train unique pool with preserved break -> 3000-item FG threshold -> "
                            "FITB filtered by set_id -> category eligible",
        "candidate_sha256": sha256(ids_path),
        "candidate_manifest_sha256": sha256(manifest_path),
        "subset_coverage": coverage,
        "expected_cir_evaluable_pairs": expect_count,
        "observed_preserved_evaluator_semantics": scope,
        "evaluable_query_ids_file": query_ids_name,
        "evaluable_query_membership_sha256": count.membership_sha,
        "preserved_pool_categories_selected": len(count.evaluator_pools),
        "preserved_pool_category_sizes": {str(k): len(v) for k, v in count.evaluator_pools.items()},
        "preserved_train_loop_first_missing_test_fg_break": count.stop_fg,
        "preserved_unfiltered_pool_sizes": count.evaluator_raw,
        "sensitivity_train_loop_continue_instead_of_break": {
            "not_the_preserved_evaluator": True,
            "scope": sensitivity,
            "selected_categories": len(count.continue_pools),
            "category_sizes": {str(k): len(v) for k, v in count.continue_pools.items()},
            "unfiltered_pool_sizes": count.continue_raw,
        },
        "count_matches_expected": match,
        "question_source_consistent": source_consistent,
        "gates_passed": passed,
        "inputs": [
            {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in inputs
        ],
        "limits": [
            "Checks the evaluation denominator only, not the Recall@K values.",
            "Follows the evaluator's rules on item IDs; it does not load the datasets or compute embeddings.",
            "Every ablation unit must evaluate exactly these queries.",
        ],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", type=Path, required=True,
                    help="the run folder: its fair subset is read and the scope report is written in its ablation/")
    ap.add_argument("--polyvore-root", required=True)
    ap.add_argument("--expect-count", type=int, default=None,
                    help="required number of evaluable CIR queries (default: none; the observed count is recorded)")
    args = ap.parse_args()
    ablation, subset = run_layout.ablation_dir(args.run_root), run_layout.fair_subset_dir(args.run_root)
    out = paths.resolve(ablation / run_layout.FAIR_SUBSET_CIR_SCOPE_AUDIT)
    if out.is_file():
        print(f"[SKIP] the CIR scope report exists: {out}")
        return

    polyvore = paths.resolve(args.polyvore_root)
    ids_path = paths.resolve(subset / run_layout.FAIR_SUBSET_IDS)
    manifest_path = paths.resolve(subset / run_layout.FAIR_SUBSET_RECONSTRUCTION_MANIFEST)
    query_ids_out = paths.resolve(ablation / run_layout.FAIR_SUBSET_OR_QUERY_IDS)
    keep, subset_splits = checked_subset(ids_path, manifest_path)
    split_paths, outfits, coverage = checked_splits(polyvore, keep, subset_splits)
    metadata_path = polyvore / paths.ITEM_METADATA
    questions_path = polyvore / paths.DISJOINT / paths.FITB_TEST
    count = subset_query_count(outfits, keep, metadata_path, questions_path)
    report = scope_report(count, coverage, args.expect_count, query_ids_out.name,
                          [ids_path, manifest_path, *split_paths.values(), metadata_path, questions_path])
    scope, pairs = count.scope, count.pairs

    out.parent.mkdir(parents=True, exist_ok=True)
    query_ids_out.parent.mkdir(parents=True, exist_ok=True)
    for path in (out, query_ids_out):
        if path.exists():
            stop(STEP, f"the output exists already: {path}; choose a new path")
    write_json(out, report, indent=2, allow_nan=False)
    query_ids_out.write_text("set_id,target_item_id,target_item_fg\n" + "".join(",".join(p) + "\n" for p in pairs),
                             encoding="utf-8")
    print(json.dumps({
        "candidate_total": len(keep), "test_overlap": coverage["test"],
        "fitb_subset_questions": scope["fitb_questions_in_subset"],
        "evaluable_preserved_semantics": scope["evaluable_questions"],
        "expected": args.expect_count, "selected_categories": len(count.evaluator_pools),
        "corrected_loop_sensitivity_evaluable": count.sensitivity["evaluable_questions"],
        "evaluable_query_membership_sha256": count.membership_sha,
        "gates_passed": report["gates_passed"], "report": str(out), "query_ids": str(query_ids_out),
    }, ensure_ascii=False, indent=2), flush=True)
    if not report["gates_passed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
