"""Memory selection, eviction and allocation rules (pure Python, unit-tested).

Used by :mod:`sv1012.memory` for the reviewer requests on

* R1.5 / R3.14 -- class composition of the per-target partition
  (``proportional`` = class-stratified with the target's own class prior),
* R3.11 -- a *bounded* global memory whose per-target share shrinks as targets
  arrive (``global_equal`` with a fixed capacity),
* R3.13 -- *adaptive* allocation driven by target difficulty, class imbalance
  and forgetting severity.

Continual-learning constraint: once a target has been left, its training data
are no longer available, so an old partition can only *shrink* (evict), never
grow. All allocation routines therefore take per-target caps.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Sequence


def _group(labels: Sequence[int]) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for position, label in enumerate(labels):
        groups[int(label)].append(position)
    return groups


def largest_remainder(shares: Sequence[float], total: int, caps: Sequence[int] | None = None) -> list[int]:
    """Integer quotas proportional to ``shares`` summing to ``total`` (within caps)."""
    k = len(shares)
    caps = [total] * k if caps is None else [max(0, int(cap)) for cap in caps]
    total = min(int(total), sum(caps))
    weight = sum(max(0.0, float(share)) for share in shares)
    if weight <= 0:
        shares, weight = [1.0] * k, float(k)
    exact = [total * max(0.0, float(share)) / weight for share in shares]
    quotas = [min(cap, int(math.floor(value + 1e-9))) for value, cap in zip(exact, caps)]
    order = sorted(range(k), key=lambda index: (-(exact[index] - math.floor(exact[index] + 1e-9)), index))
    missing = total - sum(quotas)
    while missing > 0:
        progressed = False
        for index in order:
            if missing > 0 and quotas[index] < caps[index]:
                quotas[index] += 1
                missing -= 1
                progressed = True
        if not progressed:
            break
    return quotas


def proportional_indices(labels: Sequence[int], budget: int, seed: int) -> list[int]:
    """Class-stratified sample whose composition follows the target's class prior.

    Equivalent in expectation to uniform random selection but without its
    sampling variance in class composition. Returned indices are sorted.
    """
    budget = min(int(budget), len(labels))
    if budget <= 0:
        return []
    groups = _group(labels)
    classes = sorted(groups)
    quotas = largest_remainder([len(groups[label]) for label in classes], budget,
                               [len(groups[label]) for label in classes])
    rng = random.Random(seed)
    selected: list[int] = []
    for label, quota in zip(classes, quotas):
        selected.extend(rng.sample(groups[label], quota))
    return sorted(selected)


def random_indices(size: int, budget: int, seed: int) -> list[int]:
    budget = min(int(budget), int(size))
    return sorted(random.Random(seed).sample(range(size), budget)) if budget > 0 else []


def keep_after_eviction(labels: Sequence[int], keep: int, rule: str, seed: int) -> list[int]:
    """Positions (into ``labels``) that survive when a partition shrinks to ``keep``.

    ``balanced``: repeatedly evict from the currently largest class (random member),
    which preserves a class-balanced partition. ``random``: uniform subset.
    ``proportional``: keep class shares as close as possible to the current shares.
    """
    n = len(labels)
    keep = max(0, min(int(keep), n))
    if keep == n:
        return list(range(n))
    rng = random.Random(seed)
    if rule == "random":
        return sorted(rng.sample(range(n), keep))
    groups = _group(labels)
    for members in groups.values():
        rng.shuffle(members)
    if rule == "proportional":
        classes = sorted(groups)
        quotas = largest_remainder([len(groups[label]) for label in classes], keep,
                                   [len(groups[label]) for label in classes])
        return sorted(position for label, quota in zip(classes, quotas)
                      for position in groups[label][:quota])
    if rule != "balanced":
        raise ValueError(f"Unknown eviction rule: {rule}")
    remaining = n
    while remaining > keep:
        largest = max(len(members) for members in groups.values())
        candidates = sorted(label for label, members in groups.items() if len(members) == largest)
        label = candidates[rng.randrange(len(candidates))]
        groups[label].pop()
        remaining -= 1
    return sorted(position for members in groups.values() for position in members)


def water_fill(weights: Sequence[float], caps: Sequence[int], total: int, minimum: int = 0) -> list[int]:
    """Integer allocation ~ proportional to ``weights`` with per-item caps.

    Guarantees ``0 <= n_j <= caps_j``, ``n_j >= min(minimum, caps_j)`` whenever the
    minimums fit, and ``sum(n) == min(total, sum(caps))``. Capacity that a capped
    item cannot absorb is redistributed to the others (continuous water filling
    followed by largest-remainder rounding).
    """
    k = len(weights)
    if len(caps) != k:
        raise ValueError("weights and caps must have equal length")
    caps = [max(0, int(cap)) for cap in caps]
    total = max(0, min(int(total), sum(caps)))
    base = [min(int(minimum), cap) for cap in caps]
    if sum(base) > total:
        base = [0] * k
    remaining = total - sum(base)
    room = [cap - low for cap, low in zip(caps, base)]
    w = [max(0.0, float(value)) for value in weights]
    if sum(w[index] for index in range(k) if room[index] > 0) <= 0:
        w = [1.0] * k
    exact = [0.0] * k
    active = {index for index in range(k) if room[index] > 0 and w[index] > 0}
    budget = float(remaining)
    while active and budget > 1e-9:
        level = budget / sum(w[index] for index in active)
        capped = {index for index in active if level * w[index] >= room[index]}
        if not capped:
            for index in active:
                exact[index] = level * w[index]
            budget = 0.0
            break
        for index in capped:
            exact[index] = float(room[index])
            budget -= room[index]
        active -= capped
    extra = largest_remainder(exact, remaining, room) if remaining > 0 else [0] * k
    return [low + value for low, value in zip(base, extra)]


def class_imbalance(counts: Sequence[int]) -> float:
    """1 - H(p)/log(C): 0 for a uniform prior, close to 1 for a single class."""
    total = sum(counts)
    if total <= 0 or len(counts) < 2:
        return 0.0
    entropy = -sum((count / total) * math.log(count / total) for count in counts if count > 0)
    return max(0.0, 1.0 - entropy / math.log(len(counts)))


def adaptive_weights(
    difficulty: Sequence[float], forgetting: Sequence[float], imbalance: Sequence[float],
    coefficients: Sequence[float] = (1.0, 1.0, 1.0), floor: float = 0.25,
) -> list[float]:
    """Relative allocation weights; equal scores give equal weights (= quota design).

    ``difficulty`` = 1 - acquisition development Macro-F1 of the target,
    ``forgetting`` = max(0, best dev F1 so far - current dev F1),
    ``imbalance``  = :func:`class_imbalance` of the training prior.
    ``w_j = floor + (1 - floor) * score_j / mean(score)``.
    """
    if not (len(difficulty) == len(forgetting) == len(imbalance)):
        raise ValueError("signals must have equal length")
    if not 0 <= floor <= 1:
        raise ValueError("floor must be in [0, 1]")
    a, b, c = (float(value) for value in coefficients)
    scores = [max(0.0, a * d + b * f + c * i) for d, f, i in zip(difficulty, forgetting, imbalance)]
    average = sum(scores) / len(scores) if scores else 0.0
    if average <= 0:
        return [1.0] * len(scores)
    return [floor + (1.0 - floor) * score / average for score in scores]
