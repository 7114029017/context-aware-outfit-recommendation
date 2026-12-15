"""Restrict a Polyvore dataset of the model code to a list of outfits (the fair subset, or the outfits of a smoke run).

Shared by the training and evaluation scripts of this folder. Only the outfits and their evaluation questions are
filtered; the item indexes of the dataset (category2ims, fg2ims, im2fg, ...) keep the whole split, so negatives are
still sampled from the whole split. The CIR evaluation also filters fg2ims (filter_fg2ims=True), so that the
distractors of Recall@K come from the subset as well.

The filter was part of the thesis author's versions of the training and evaluation scripts, which are adapted from
WangXin93/text-conditioned-outfit-recommendation (MIT License, Copyright (c) 2024 WangX;
third_party/outfit_transformer/LICENSE); the upstream scripts have no subset filter.
"""


def load_ids(path):
    """The set IDs listed in a text file, one per line, as a set of strings; None when no file is given."""
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as f:
        ids = {line.strip() for line in f if line.strip()}
    print(f"[subset] loaded {len(ids)} ids from {path}")
    return ids


def apply(dat, subset_ids, *, filter_fg2ims=False, logger=None):
    """Keep only the outfits of subset_ids in dat (in place) and return dat; nothing changes when subset_ids is None.

    Every list keeps its order, and fg2ims keeps the order of its categories and outfits, because the evaluation
    takes the first 3,000 distractors of each fine-grained category in that order."""
    if subset_ids is None:
        return dat

    before_n = len(dat.data)
    dat.data = [o for o in dat.data if str(o["set_id"]) in subset_ids]
    msg = f"[subset] split={getattr(dat, 'split', 'unknown')} data: {before_n} -> {len(dat.data)}"

    if hasattr(dat, "compatibility_questions"):  # q = (outfit, target, set_id)
        before_q = len(dat.compatibility_questions)
        dat.compatibility_questions = [q for q in dat.compatibility_questions if str(q[2]) in subset_ids]
        msg += f", compatibility_questions: {before_q} -> {len(dat.compatibility_questions)}"

    if hasattr(dat, "fitb_questions"):  # q = (outfits, is_correct, set_id)
        before_f = len(dat.fitb_questions)
        dat.fitb_questions = [q for q in dat.fitb_questions if str(q[2]) in subset_ids]
        msg += f", fitb_questions: {before_f} -> {len(dat.fitb_questions)}"

    if filter_fg2ims and hasattr(dat, "fg2ims") and isinstance(dat.fg2ims, dict):
        before_pairs = sum(len(v) for v in dat.fg2ims.values())
        kept_fg2ims = {}
        for fg, sid2items in dat.fg2ims.items():
            if not isinstance(sid2items, dict):
                continue
            kept = {sid: items for sid, items in sid2items.items() if str(sid) in subset_ids}
            if kept:
                kept_fg2ims[fg] = kept
        dat.fg2ims = kept_fg2ims
        msg += f", fg2ims-sets: {before_pairs} -> {sum(len(v) for v in dat.fg2ims.values())}"

    print(msg)
    if logger is not None:
        logger.info(msg)
    return dat
