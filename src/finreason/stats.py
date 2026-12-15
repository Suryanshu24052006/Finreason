"""Paired significance tests for comparing two systems on the same questions."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def mcnemar_exact(a: list[bool], b: list[bool]) -> float:
    """Two-sided exact McNemar test: a binomial test on the questions where a and b disagree."""
    if len(a) != len(b):
        raise ValueError("a and b must score the same questions")
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    if only_a + only_b == 0:
        return 1.0
    return float(binomtest(only_a, only_a + only_b, 0.5).pvalue)


def paired_bootstrap_diff(
    a: list[bool], b: list[bool], n: int = 10000, seed: int = 42
) -> tuple[float, float, float]:
    """Accuracy(a) - accuracy(b) with a 95% percentile bootstrap CI over questions."""
    if len(a) != len(b) or not a:
        raise ValueError("a and b must score the same, non-empty set of questions")
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    samples = diffs[rng.integers(0, len(diffs), size=(n, len(diffs)))].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)
