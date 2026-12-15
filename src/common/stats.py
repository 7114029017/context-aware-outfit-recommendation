"""Statistics and number formatting shared by the analyses, the reports, the data freeze and the human audit.

Functions that check their input take the calling program's name (step): invalid input then stops that program
through common.cli.stop (exit 2, or the given code).
"""
from __future__ import annotations

import json
import math
import statistics

import numpy as np

from common.cli import stop


# ---------------------------------------------------------------- tests and corrections
def bh_adjust(p_values: list[float], step: str | None = None) -> list[float]:
    """Benjamini-Hochberg step-up adjusted p-values (at most 1), in the input order.

    With step, the p-values must be finite numbers between 0 and 1 (else the program stops); without it they are not
    checked.
    """
    n = len(p_values)
    if step is not None and (not n or any(not (0 <= p <= 1 and math.isfinite(p)) for p in p_values)):
        stop(step, "BH adjustment requires finite p-values between 0 and 1")
    order = sorted(range(n), key=lambda i: p_values[i])
    adjusted = [0.0] * n
    running = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        running = min(running, p_values[i] * n / rank)
        adjusted[i] = running
    return adjusted


def paired_stats(baseline: list[float], compared: list[float]) -> dict:
    """Paired comparison of compared - baseline over the seeds: mean and SD of the differences, 95% interval, two-sided
    paired t test and Cohen's dz."""
    from scipy.stats import t as student_t
    diff = [c - o for o, c in zip(baseline, compared)]
    n = len(diff)
    avg = statistics.mean(diff)
    stdev = statistics.stdev(diff)
    if stdev == 0:
        # identical differences on every seed: written without NaN or Infinity, which JSON and CSV cannot hold
        p = 1.0 if avg == 0 else 0.0
        tstat = 0.0 if avg == 0 else None
        low = high = avg
        dz = 0.0 if avg == 0 else None
    else:
        standard_error = stdev / math.sqrt(n)
        tstat = avg / standard_error
        p = float(2 * student_t.sf(abs(tstat), n - 1))
        margin = float(student_t.ppf(0.975, n - 1) * standard_error)
        low, high = avg - margin, avg + margin
        dz = avg / stdev
    return {"delta_mean": avg, "delta_sd": stdev, "ci95_low": low,
            "ci95_high": high, "t_statistic": tstat, "p_value": p,
            "cohen_dz": dz, "paired_differences_by_seed": json.dumps(diff)}


# ---------------------------------------------------------------- correlation, spread, agreement
def pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation; None for fewer than two pairs or a constant series."""
    if len(xs) < 2:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


def average_ranks(values: list[float]) -> list[float]:
    """1-based ranks in the input order; tied values share the mean of their ranks."""
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg = (i + 1 + j + 1) / 2
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman correlation: the Pearson correlation of the average ranks; None as for pearson."""
    if len(xs) < 2:
        return None
    return pearson(average_ranks(xs), average_ranks(ys))


def sample_sd(values: list[float]) -> float | None:
    """Sample standard deviation; 0.0 for a single value, None for none."""
    return statistics.stdev(values) if len(values) >= 2 else 0.0 if values else None


def quantile_bins(x, n_bins: int = 10) -> np.ndarray:
    """The quantile bin (0 to n_bins - 1) of every value."""
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    return np.digitize(x, qs[1:-1], right=True)


def confusion_matrix(a, b, n: int = 10) -> np.ndarray:
    """Counts of the pairs (a[k], b[k]) of bin numbers, a in rows and b in columns."""
    cm = np.zeros((n, n), dtype=np.int64)
    for i, j in zip(a, b):
        cm[int(i), int(j)] += 1
    return cm


def quadratic_weighted_kappa(cm: np.ndarray) -> float:
    """Quadratic weighted kappa of a square confusion matrix."""
    n = cm.shape[0]
    w = np.fromfunction(lambda i, j: ((i - j) ** 2) / ((n - 1) ** 2), (n, n))
    expected = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    return float(1 - (w * cm).sum() / (w * expected).sum())


# ---------------------------------------------------------------- numbers read from files
def finite_number(value, label: str, step: str, code: int = 2) -> float:
    """value as a finite float; anything else stops the program with exit code code."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        stop(step, f"{label}: not a number: {value!r}", code)
    if not math.isfinite(number):
        stop(step, f"{label}: not a finite number: {value!r}", code)
    return number


# ---------------------------------------------------------------- formatting
def format_decimal(value, digits: int = 4, missing: str = "") -> str:
    """value with digits decimals; the text missing for None or NaN."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return missing
    return f"{value:.{digits}f}"


def format_signed(value, digits: int = 4, missing: str = "") -> str:
    """value with its sign and digits decimals; the text missing for None or NaN."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return missing
    return f"{value:+.{digits}f}"


def p_display(p: float) -> str:
    """A p-value as the thesis tables print it: "< .001" below 0.001, else four decimals."""
    return "< .001" if p < 0.001 else f"{p:.4f}"
