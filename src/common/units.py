"""The training units: their text conditions, seeds and metric names.

A unit is one condition and one seed: CP training, CIR training initialised from it, and the evaluation of both. The
main experiment trains the two main conditions with every seed (10 units); the fair-subset ablation trains all five
conditions with every seed (25 units). The training, the evaluation, the statistics, the reports and the analyses take
the conditions, seeds and metric names from here. The model scripts run in a working copy (common/model_copy.py).

Importing this module reads nothing and imports no other module: some steps read the constants before they
set TORS_DATA_DIR, which common.paths reads when it is imported.
"""
from __future__ import annotations

# condition label -> (variant name used by the model scripts, outfit text feature file)
VARIANTS = {
    "original": ("outfitUrlTitle", "encoded_outfitUrlTitle_en_fashionClip.pkl"),
    "context": ("NewoutfitUrlTitle", "encoded_NewoutfitUrlTitle_en_fashionClip.pkl"),
    "no_weather": ("no_weather", "encoded_no_weather_outfitUrlTitle_en_fashionClip.pkl"),
    "no_occasion": ("no_occasion", "encoded_no_occasion_outfitUrlTitle_en_fashionClip.pkl"),
    "no_style": ("no_style", "encoded_no_style_outfitUrlTitle_en_fashionClip.pkl"),
}
MAIN_VARIANTS = ("original", "context")  # the conditions of the main experiment
ABLATION_VARIANTS = tuple(VARIANTS)  # the five conditions of the fair-subset ablation, in table order
SEEDS = (1, 2, 3, 4, 5)
SEEDS_TEXT = ",".join(map(str, SEEDS))  # "1,2,3,4,5", as the tables and the --seeds options write them

# metric names of a unit's evaluation (the columns of its CP and CIR result files)
CP_METRICS = ("auc", "fitb_acc")
CIR_KS = (1, 3, 5, 10, 30, 50)  # the k of the CIR recall@k
CIR_METRICS = tuple(f"recall_at_{k}" for k in CIR_KS)
ALL_METRICS = CP_METRICS + CIR_METRICS
# the CIR metrics that the result tables of the thesis and the manuscript report, with the two CP metrics
REPORTED_CIR_METRICS = ("recall_at_10", "recall_at_30", "recall_at_50")
REPORTED_METRICS = CP_METRICS + REPORTED_CIR_METRICS
# the same eight metrics in the main experiment's comparison and statistics tables, in the order of ALL_METRICS
MAIN_METRICS = ("cp_auc", "cp_fitb", "or_r1", "or_r3", "or_r5", "or_r10", "or_r30", "or_r50")

