"""Paired statistics with the same conventions as the archived analyses.

* conditional two-sided 95% t interval over paired cells,
* exhaustive two-sided paired sign-flip test (Monte Carlo above 20 cells),
* Holm adjustment with an optional *planned* family size, so that dropping a
  contrast never silently weakens the multiplicity correction.

Standard library only, so the archived CSV snapshots can be re-analysed on a
machine without numpy/scipy.
"""
from __future__ import annotations

import itertools
import math
import random
from statistics import mean, stdev
from typing import Iterable, Sequence

# Two-sided 95% Student t quantiles (t_{0.975, df}).
_T975 = {
    1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105, 5: 2.570581836,
    6: 2.446911851, 7: 2.364624252, 8: 2.306004135, 9: 2.262157163, 10: 2.228138852,
    11: 2.200985160, 12: 2.178812830, 13: 2.160368656, 14: 2.144786688, 15: 2.131449546,
    16: 2.119905299, 17: 2.109815578, 18: 2.100922040, 19: 2.093024054, 20: 2.085963447,
    21: 2.079613845, 22: 2.073873068, 23: 2.068657610, 24: 2.063898562, 25: 2.059538553,
    26: 2.055529439, 27: 2.051830516, 28: 2.048407142, 29: 2.045229642, 30: 2.042272456,
    35: 2.030107928, 40: 2.021075390, 50: 2.008559112, 60: 2.000297822, 80: 1.990063421,
    100: 1.983971519, 120: 1.979930405,
}


def t975(df: int) -> float:
    """t_{0.975, df}; exact table up to 30, conservative step-down above."""
    if df < 1:
        raise ValueError("df must be positive")
    if df in _T975:
        return _T975[df]
    candidates = [key for key in _T975 if key <= df]
    return _T975[max(candidates)] if candidates else 1.959963985


def sign_flip_p(differences: Sequence[float], monte_carlo: int = 200_000, seed: int = 12) -> float:
    """Two-sided paired sign-flip p-value for the mean difference."""
    values = [float(value) for value in differences]
    n = len(values)
    if n == 0:
        return float("nan")
    observed = abs(mean(values)) - 1e-12
    if n <= 20:
        hits = sum(
            abs(sum(sign * value for sign, value in zip(signs, values)) / n) >= observed
            for signs in itertools.product((-1.0, 1.0), repeat=n)
        )
        return hits / 2 ** n
    rng = random.Random(seed)
    hits = 0
    for _ in range(monte_carlo):
        total = sum(value if rng.random() < 0.5 else -value for value in values)
        hits += abs(total / n) >= observed
    return (hits + 1) / (monte_carlo + 1)


def paired(differences: Iterable[float]) -> dict:
    """Mean, SD, 95% t interval and exact sign-flip p for paired differences."""
    values = [float(value) for value in differences if value is not None and math.isfinite(float(value))]
    n = len(values)
    result = {"n": n, "mean": mean(values) if values else float("nan"),
              "sd": stdev(values) if n > 1 else float("nan"),
              "ci_low": float("nan"), "ci_high": float("nan"),
              "p_exact": sign_flip_p(values) if values else float("nan")}
    if n > 1:
        half = t975(n - 1) * result["sd"] / math.sqrt(n)
        result["ci_low"], result["ci_high"] = result["mean"] - half, result["mean"] + half
    return result


def holm(pvalues: Sequence[float], planned: int | None = None) -> list[float]:
    """Holm step-down adjustment; ``planned`` >= len(pvalues) keeps the family size."""
    size = max(len(pvalues), planned or 0)
    order = sorted(range(len(pvalues)), key=lambda index: pvalues[index])
    adjusted = [float("nan")] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        value = pvalues[index]
        if value is None or not math.isfinite(value):
            continue
        running = max(running, min(1.0, (size - rank) * value))
        adjusted[index] = running
    return adjusted


def describe(values: Iterable[float]) -> dict:
    data = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return {"n": len(data), "mean": mean(data) if data else float("nan"),
            "sd": stdev(data) if len(data) > 1 else float("nan")}


def fmt_ci(result: dict, digits: int = 2) -> str:
    """``+1.24 [+0.48, +2.00]`` formatting used in the reports."""
    if not math.isfinite(result.get("mean", float("nan"))):
        return "n/a"
    return (f"{result['mean']:+.{digits}f} [{result['ci_low']:+.{digits}f}, "
            f"{result['ci_high']:+.{digits}f}]")
