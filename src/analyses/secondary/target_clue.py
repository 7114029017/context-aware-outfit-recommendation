"""The target-clue audit of the secondary analyses (thesis appendix A03, A04): how often the description of a main CIR
query names the target item's category or shares its distinctive words or word pairs, recomputed from the CIR query
IDs, the W/O/S annotation of the data folder (TORS_DATA_DIR) and the Polyvore metadata. The rule (category_match,
distinctive_tokens, distinctive_bigrams) is also checked by supplementary/paper_value_checks.py, which imports it.

Writes under <out>/target_clue/: target_clue_counts.csv (six counts over the CIR query-target pairs),
target_clue_examples.csv (the 80 pairs with the most target-item tokens or bigrams in the description) and
target_clue_rows.csv (one row per query-target pair). matrix.py runs it.
"""
from __future__ import annotations

import csv

from analyses.secondary.shared import integer, matrix_row
from common import run_layout
from common import paths
from common.io import read_csv, read_json, read_jsonl, relative_path, write_rows

STOP = set("""
a an and are as at be by for from in into is it its of on or the this that these those to with without your you
women woman womens female fashion clothing clothes outfit outfits wear wearing style styles styled look looks item items piece pieces
new used vintage size small medium large plus petite one pair set collection design designer brand brands online shop shopping
classic modern casual chic sleek elegant effortless comfy cozy cool warm cold hot day days night nights spring summer fall autumn winter
vibe vibes scene mood ready friendly perfect practical realistic recommended temperature original title url name
""".split())


def words(text):
    import re
    return [
        w.strip("'-").lower()
        for w in re.findall(r"[A-Za-z][A-Za-z'-]*", str(text or "").lower())
        if w.strip("'-")
    ]


def category_text(text):
    import re
    x = str(text or "").strip().lower()
    x = re.sub(r"[_/|,-]+", " ", x)
    return re.sub(r"\s+", " ", x).strip()


def title_only(data, sid):
    value = data.get(str(sid), "")
    if isinstance(value, dict):
        return str(value.get("title", "") or "").strip()
    return str(value or "").strip()


def original_text(data, sid):
    value = data.get(str(sid), "")
    if isinstance(value, dict):
        return " ".join(
            x for x in [
                str(value.get("url_name", "") or "").strip(),
                str(value.get("title", "") or "").strip(),
            ] if x
        )
    return str(value or "").strip()


# ---------------------------------------------------------- target clue: the rule (paper_value_checks.py checks it)
def category_match(text, fine, major):
    """Whether the text names the fine and the major category: the whole label as a phrase, or one of its words."""
    twords = set(words(text))
    phrase = " ".join(words(text))
    def one(label):
        ws = words(label)
        return bool(ws) and (" ".join(ws) in phrase or any(w in twords for w in ws))
    return one(fine), one(major)


def meta_parts(meta):
    return [
        str(meta.get(k, "") or "").strip()
        for k in ["url_name", "title", "description", "semantic_category"]
        if str(meta.get(k, "") or "").strip()
    ]


def distinctive_tokens(meta, fine, major):
    """The target item's words of four letters or more, without the stop words and the words of its categories."""
    blocked = set(words(fine)) | set(words(major)) | STOP
    toks = []
    for part in meta_parts(meta):
        toks.extend(w for w in words(part) if len(w) >= 4 and w not in blocked)
    return sorted(set(toks))


def distinctive_bigrams(meta, fine, major):
    """The target item's word pairs (words of three letters or more, without the stop words), except its category
    labels."""
    toks = []
    for part in meta_parts(meta):
        ws = [w for w in words(part) if w not in STOP and len(w) >= 3]
        toks.extend(" ".join(ws[i:i+2]) for i in range(len(ws)-1))
    blocked = {" ".join(words(fine)), " ".join(words(major))}
    return sorted({b for b in toks if b and b not in blocked})


def valid_wos_titles(path) -> dict[str, str]:
    """The W/O/S descriptions of the outfits whose annotation is valid, by outfit ID."""
    wos_titles = {}
    for obj in read_jsonl(path):
        if obj.get("valid") is True:
            wos_titles[str(obj.get("id", ""))] = str(obj.get("title", "") or "").strip()
    return wos_titles


def category_labels(path) -> dict[str, tuple[str, str]]:
    """categories.csv: category ID -> (fine label, main label) as category_text writes them; a category ID
    listed twice keeps the labels of its last occurrence."""
    categories = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if row:
                categories[str(row[0]).strip()] = (
                    category_text(row[1]) if len(row) > 1 else "",
                    category_text(row[2]) if len(row) > 2 else "",
                )
    return categories


def audit_query_targets(polyvore_root) -> list[dict]:
    """One row per main CIR query-target pair: the target's categories and distinctive words and word pairs, and which
    of them the generated description (the W/O/S one when valid) and the original Polyvore text contain; sorted by
    outfit and item ID."""
    rows = read_csv(paths.SPLIT_IDS / run_layout.OR_IDS)
    metadata = read_json(polyvore_root / paths.ITEM_METADATA)
    originals = read_json(polyvore_root / paths.OUTFIT_TITLES)
    generated = read_json(paths.generated_titles())
    wos_titles = valid_wos_titles(paths.wos_split_results())
    categories = category_labels(polyvore_root / paths.CATEGORIES)

    audited = []
    seen = set()
    for r in rows:
        sid, iid = str(r["set_id"]), str(r["target_item_id"])
        if (sid, iid) in seen:
            continue
        seen.add((sid, iid))
        fine, major = categories.get(str(r.get("target_item_fg", "")), ("", ""))
        gt = wos_titles.get(sid, "") or title_only(generated, sid)
        ot = original_text(originals, sid)
        meta = metadata.get(iid, {})
        toks, bigs = distinctive_tokens(meta, fine, major), distinctive_bigrams(meta, fine, major)
        gw, ow = set(words(gt)), set(words(ot))
        gp, op = " ".join(words(gt)), " ".join(words(ot))
        gf, gm = category_match(gt, fine, major)
        of, om = category_match(ot, fine, major)
        gtok = sorted(t for t in toks if t in gw)
        gbig = sorted(b for b in bigs if b in gp)
        otok = sorted(t for t in toks if t in ow)
        obig = sorted(b for b in bigs if b in op)
        audited.append({
            "set_id": sid, "target_item_id": iid, "fine_category": fine, "major_category": major,
            "generated_text": gt, "original_text": ot,
            "target_item_title_or_url": str(meta.get("title", "") or meta.get("url_name", "") or ""),
            "generated_fine_category_match": str(gf), "generated_any_category_match": str(gf or gm),
            "generated_target_token_overlap_count": str(len(gtok)),
            "generated_target_token_overlap": " | ".join(gtok[:12]),
            "generated_target_bigram_overlap_count": str(len(gbig)),
            "generated_target_bigram_overlap": " | ".join(gbig[:12]),
            "original_fine_category_match": str(of), "original_any_category_match": str(of or om),
            "original_target_token_overlap_count": str(len(otok)),
            "original_target_token_overlap": " | ".join(otok[:12]),
            "original_target_bigram_overlap_count": str(len(obig)),
            "original_target_bigram_overlap": " | ".join(obig[:12]),
        })

    audited.sort(key=lambda r: (int(r["set_id"]), int(r["target_item_id"])))
    return audited


def clue_summary(audited: list[dict]) -> list[dict]:
    """The six counts over the audited pairs (A03) with their share of the pairs."""
    n = len(audited)
    def count(fn): return sum(1 for r in audited if fn(r))
    def rate_pct(v): return f"{100*v/n:.2f}"
    vals = [
        count(lambda a: a["generated_fine_category_match"] == "True"),
        count(lambda a: a["generated_any_category_match"] == "True"),
        count(lambda a: integer(a["generated_target_token_overlap_count"]) > 0),
        count(lambda a: integer(a["generated_target_bigram_overlap_count"]) > 0),
        count(lambda a: integer(a["original_target_token_overlap_count"]) > 0),
    ]
    summary = [
        {"metric": "audited_unique_main_cir_queries", "count": str(n), "rate_pct": "100.00",
         "interpretation": "Main CIR query-target pairs, not no_missing subset."},
        {"metric": "generated_fine_category_lexical_match", "count": str(vals[0]), "rate_pct": rate_pct(vals[0]),
         "interpretation": "Static category-token check; category mentions can be semantically natural and are not "
                           "automatically answer leakage."},
        {"metric": "generated_any_category_lexical_match", "count": str(vals[1]), "rate_pct": rate_pct(vals[1]),
         "interpretation": "Fine or major category mention in generated query."},
        {"metric": "generated_target_item_distinctive_token_overlap", "count": str(vals[2]),
         "rate_pct": rate_pct(vals[2]),
         "interpretation": "Potential direct target-item lexical clue; inspect examples."},
        {"metric": "generated_target_item_distinctive_bigram_overlap", "count": str(vals[3]),
         "rate_pct": rate_pct(vals[3]), "interpretation": "Stricter phrase-level clue check."},
        {"metric": "original_target_item_distinctive_token_overlap", "count": str(vals[4]),
         "rate_pct": rate_pct(vals[4]),
         "interpretation": "Baseline reference: original url_name + title can also contain item-like tokens."},
    ]
    return summary


def clue_examples(audited: list[dict]) -> list[dict]:
    """The 80 pairs whose generated description has the most of the target's word pairs, then words (A04)."""
    examples = [
        a for a in audited
        if integer(a["generated_target_token_overlap_count"]) > 0
        or integer(a["generated_target_bigram_overlap_count"]) > 0
    ]
    examples = sorted(
        examples,
        key=lambda a: (
            integer(a["generated_target_bigram_overlap_count"]),
            integer(a["generated_target_token_overlap_count"]),
        ),
        reverse=True,
    )[:80]
    return examples


def run_target_clue(out_root, polyvore_root):
    out = out_root / "target_clue"
    out.mkdir(parents=True, exist_ok=True)
    audited = audit_query_targets(polyvore_root)
    write_rows(out / run_layout.TARGET_CLUE_ROWS, audited)
    n = len(audited)
    summary = clue_summary(audited)
    write_rows(out / run_layout.TARGET_CLUE_COUNTS, summary)
    write_rows(out / run_layout.TARGET_CLUE_EXAMPLES, clue_examples(audited))

    recomputed_counts = {r["metric"]: int(float(r["count"])) for r in summary}
    return matrix_row(
        "target_clue",
        "exact",
        (
            f"Recomputed the target-clue counts on the CIR scope N={n} from the CIR query IDs, the W/O/S annotation "
            "and the Polyvore metadata, with the label of the last occurrence of a category ID listed twice in "
            "categories.csv (the supplementary paper_value_checks give the counts with both labels)."
        ),
        [relative_path(out / name, paths.REPO_ROOT, resolve=True, outside="name")
         for name in (run_layout.TARGET_CLUE_COUNTS, run_layout.TARGET_CLUE_EXAMPLES, run_layout.TARGET_CLUE_ROWS)],
        {"recomputed_counts": recomputed_counts},
    )
