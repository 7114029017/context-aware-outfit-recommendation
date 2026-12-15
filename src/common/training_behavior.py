"""Training behaviour of a run: the corrected CIR hard negatives, or the model code exactly as published.

TORS_TRAINING_BEHAVIOR selects it:

- "corrected" (the default; the main results): one line of the working copy of dataset.py is changed, in
  UIUCPolyvoreRetrievalDataset.__getitem__ (line 581 of third_party/outfit_transformer/dataset.py):

      archived:   hard_negative_imgs, hard_negative_txts =  self.load_outfit(negatives)[:2]
      corrected:  hard_negative_imgs, hard_negative_txts =  self.load_outfit(hard_negatives)[:2]

  From epoch 40 the CIR dataset samples ten fine-grained hard negatives, but the published line loads the ten
  random negatives a second time. The hard-negative term of the ranking loss then uses the hardest random negative,
  and the fine-grained candidates are never used. The upstream paper (Wang & Zhong, IEEE Access 12, 2024; Sections
  III-B and IV-B, "Hard Negative Sampling") trains the later epochs with negatives of the same fine-grained category;
  the code samples them, and only the variable name is wrong.

- "archived": the published code unchanged. Runs with it are the supplementary legacy comparison.

Compatibility prediction (CP) is the same in both behaviours: it pairs each positive outfit with one negative outfit,
and from epoch 40 with one fine-grained hard negative. The paper's "we sample 10 negative samples per positive sample"
(Section IV-B) follows the margin of the ranking loss, which is the CIR loss, and the CIR code does use ten.

The repository files are never modified; common/model_copy.py changes a working copy (apply_training_behavior). The
behaviour is recorded in every unit's manifest (common.paths.data_source), and units of different behaviours are never
reused or combined.
"""
from __future__ import annotations

import os

from common.cli import stop

ENV = "TORS_TRAINING_BEHAVIOR"
ARCHIVED = "archived"
CORRECTED = "corrected"
CHOICES = (CORRECTED, ARCHIVED)
DEFAULT = CORRECTED

ARCHIVED_LINE = "hard_negative_imgs, hard_negative_txts =  self.load_outfit(negatives)[:2]"
CORRECTED_LINE = "hard_negative_imgs, hard_negative_txts =  self.load_outfit(hard_negatives)[:2]"

DESCRIPTION = {
    CORRECTED: "CIR hard negatives corrected: dataset.py loads the sampled fine-grained hard negatives "
               "(line 581, negatives -> hard_negatives); CP unchanged",
    ARCHIVED: "published model code unchanged (the CIR hard-negative term uses the hardest random negative)",
}


def current() -> str:
    """The behaviour selected by TORS_TRAINING_BEHAVIOR; stops on an unknown value."""
    value = os.environ.get(ENV, "").strip() or DEFAULT
    if value not in CHOICES:
        stop(None, f"{ENV} must be one of {', '.join(CHOICES)}, got {value!r}")
    return value


def record(behavior: str | None = None) -> dict:
    """The manifest record of a behaviour (by default the selected one)."""
    behavior = behavior or current()
    rec = {"behavior": behavior, "description": DESCRIPTION[behavior], "repository_files_modified": False}
    if behavior == CORRECTED:
        rec["patch"] = {"file": "dataset.py", "from": ARCHIVED_LINE, "to": CORRECTED_LINE}
    return rec
