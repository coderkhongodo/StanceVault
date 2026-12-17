"""Deterministic corruption plans for the robustness requests (R3.15).

* label noise: symmetric flips of training labels (dev/test untouched),
* teacher corruption: force the stored historical reference of a fraction of
  memory records to predict a wrong class while keeping its logit values
  (the top logit is swapped onto a random non-gold class).
"""
from __future__ import annotations

import random
from typing import Sequence


def symmetric_label_noise(labels: Sequence[int], rate: float, seed: int,
                          num_classes: int = 3) -> dict[int, int]:
    """Return {position: noisy_label}; exactly round(rate*N) labels change."""
    if not 0.0 <= rate < 1.0:
        raise ValueError("label noise rate must be in [0, 1)")
    count = int(round(rate * len(labels)))
    rng = random.Random(seed)
    positions = sorted(rng.sample(range(len(labels)), count)) if count else []
    plan = {}
    for position in positions:
        gold = int(labels[position])
        plan[position] = rng.choice([label for label in range(num_classes) if label != gold])
    return plan


def teacher_corruption(labels: Sequence[int], rate: float, seed: int,
                       num_classes: int = 3) -> dict[int, int]:
    """Return {record position: wrong class that must become the reference argmax}."""
    if not 0.0 <= rate <= 1.0:
        raise ValueError("teacher corruption rate must be in [0, 1]")
    count = int(round(rate * len(labels)))
    rng = random.Random(seed)
    positions = sorted(rng.sample(range(len(labels)), count)) if count else []
    return {position: rng.choice([label for label in range(num_classes)
                                  if label != int(labels[position])])
            for position in positions}


def swap_top_to(values: Sequence[float], wrong: int) -> list[float]:
    """Permute a logit vector so that its maximum sits on ``wrong``."""
    result = [float(value) for value in values]
    top = max(range(len(result)), key=result.__getitem__)
    result[top], result[wrong] = result[wrong], result[top]
    return result
