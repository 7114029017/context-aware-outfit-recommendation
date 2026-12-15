"""Practice form for the reviewers: 5 cases that are not among the 30 formal cases.

Run before the formal audit. The formal 30 are computed in memory only, to exclude them, and are never written or
printed, so that the reviewers cannot learn them from this script's output. Each round draws 5 cases (2 low, 2 high,
1 conflict) with a collage that are neither among the formal 30 nor in an earlier round (--exclude-manifest), with
random.Random(--seed): round 1 used seed 20261116, round 2 seed 20261117. The practice answers only serve to check the
judging criteria; they are not part of the statistics.

Usage (bash scripts/human_audit.sh practice passes on the same options):
    TORS_DATA_DIR=DATA python src/human_audit/practice_form.py        # round 1 -> DATA/human_audit_practice/
    TORS_DATA_DIR=DATA python src/human_audit/practice_form.py --round 2 --seed 20261117 \\
        --exclude-manifest DATA/human_audit_practice/practice_manifest.json \\
        --translations DATA/human_audit/translations_practice2_20261117.json

Give the reviewers only practice_form_5cases.html, README.txt and images/ (the manifest names the strata).
"""
import argparse, contextlib, io, json, random, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from human_audit import sample, shared  # noqa: E402
from common.audit_scores import stratum_pools  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import sha256, write_json  # noqa: E402
from common import run_layout  # noqa: E402
from common import paths  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages


def practice_cases(frame: list, formal: set, earlier: set, data_dir: Path, seed: int) -> list:
    """Five cases (2 low, 2 high, 1 conflict) with a collage, neither among the formal 30 nor in an earlier round,
    drawn with random.Random(seed), in set_id order and numbered."""
    rest = [r for r in frame if r["set_id"] not in formal and r["set_id"] not in earlier]
    pools = stratum_pools(rest)
    rng = random.Random(seed)
    picked, used = [], set()
    for pool, n, name in ((pools["low"], 2, "low"), (pools["high"], 2, "high"), (pools["conflict"], 1, "conflict")):
        cand = [r for r in pool if r["set_id"] not in used and shared.collage_path(data_dir, r["set_id"]) is not None]
        for r in rng.sample(cand, n):
            c = dict(r); c["audit_stratum"] = name; c["sample_rule"] = "practice (not in the formal 30)"
            picked.append(c); used.add(r["set_id"])
    picked.sort(key=lambda r: r["set_id"])
    for i, r in enumerate(picked, 1):
        r["sample_order"] = i
    assert not (used & formal) and not (used & earlier) and len(picked) == 5
    return picked


def copy_practice_images(ctx, picked: list, data_dir: Path, polyvore: Path, out: Path) -> dict:
    """Copies every case's collage and its items' images into out; returns the collage's path in out per set_id."""
    (out / paths.AUDIT_IMAGES).mkdir()
    collages = {}
    for c in picked:
        p = shared.collage_path(data_dir, c["set_id"])
        shutil.copy2(p, out / paths.audit_collage(p.name))
        collages[c["set_id"]] = paths.audit_collage(p.name)
        for item in sample.item_summary_for_set(ctx, c["set_id"]):
            src = polyvore / paths.IMAGES / f"{item['item_id']}.jpg"
            if src.is_file():
                shutil.copy2(src, out / paths.AUDIT_IMAGES / src.name)
    return collages


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--exclude-manifest", type=Path, nargs="*", default=[],
                    help="practice_manifest.json of earlier rounds")
    ap.add_argument("--criteria", type=Path, help="default <data folder>/human_audit/criteria_draft.json")
    ap.add_argument("--translations", type=Path, help="default <data folder>/human_audit/translations_20261116.json")
    args = ap.parse_args()
    data_dir = paths.require_data_dir("the practice form (practice_form.py)")
    args.criteria = args.criteria or data_dir / paths.HUMAN_AUDIT_FOLDER / "criteria_draft.json"
    args.translations = args.translations or data_dir / paths.HUMAN_AUDIT_FOLDER / "translations_20261116.json"
    earlier = {sid for m in args.exclude_manifest for sid in json.loads(m.read_text(encoding="utf-8"))["set_ids"]}
    polyvore = paths.polyvore_root()
    out = data_dir / (paths.PRACTICE_FOLDER if args.round == 1 else f"{paths.PRACTICE_FOLDER}{args.round}")
    if out.exists():
        stop(STEP, f"{out} exists")
    out.mkdir()
    ctx = shared.load_inputs(shared.input_paths(data_dir, polyvore), "images")
    with contextlib.redirect_stdout(io.StringIO()):
        frame = sample.build_sampling_frame(ctx)
        formal = {r["set_id"] for r in sample.select_cases(frame)}          # never written or printed
    picked = practice_cases(frame, formal, earlier, data_dir, args.seed)
    collages = copy_practice_images(ctx, picked, data_dir, polyvore, out)
    criteria = shared.load_text_map(args.criteria)
    with contextlib.redirect_stdout(io.StringIO()):
        translations = shared.load_text_map(args.translations)
        info = sample.build_template_and_form(ctx, picked, out, translations, criteria, True, collages)
    (out / run_layout.README).write_text(
        "試判用表單（5 套，不在正式的 30 套中）。用電腦的 Chrome 或 Edge 打開 human_audit_30_form.html，輸入名字，"
        "逐題按 YES、NO 或 NA（圖片無法判斷時選 NA，並在備註寫原因），全部答完按 Export，把匯出的 CSV 交回。"
        "兩人各自判斷、不要討論；判斷時請對照《人工稽核評分對照表》。試判的結果只用來檢查判斷準則，不列入正式統計。\n",
        encoding="utf-8")
    write_json(out / "practice_manifest.json", {
        "purpose": "practice before the formal audit; cases exclude the formal 30 (computed in memory, not stored)",
        "round": args.round, "seed": args.seed, "set_ids": [c["set_id"] for c in picked],
        "excluded_earlier_rounds": sorted(earlier), "criteria": str(args.criteria),
        "criteria_sha256": sha256(args.criteria), "translations": str(args.translations),
        "form": "corrected, blind, Chinese reading aids",
        **{k: v for k, v in info.items() if isinstance(v, (int, str, bool))}}, indent=1)
    form = out / sample.FORM_HTML
    title = f"Practice round {args.round} (5 cases, not in the formal audit) – Human Audit"
    form.write_text(form.read_text(encoding="utf-8").replace("30-case Human Audit", title), encoding="utf-8")
    form.rename(out / "practice_form_5cases.html")
    readme = out / run_layout.README
    readme.write_text(readme.read_text(encoding="utf-8").replace(sample.FORM_HTML, "practice_form_5cases.html"),
                      encoding="utf-8")
    print("practice form:", out / "practice_form_5cases.html", "| cases:", len(picked),
          "| images:", len(list((out / paths.AUDIT_IMAGES).iterdir())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
