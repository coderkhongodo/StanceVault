from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import default_collate


TENSOR_FIELDS = {
    "input_ids",
    "attention_mask",
    "token_type_ids",
    "target_mask",
    "text_mask",
    "labels",
    "task_index",
    "sample_index",
}


class BalancedReplayMemory:
    """A deterministic class-balanced episodic memory with stored historical logits."""

    def __init__(self, samples_per_task: int, seed: int) -> None:
        if samples_per_task < 0:
            raise ValueError("samples_per_task must be non-negative")
        self.samples_per_task = samples_per_task
        self.seed = seed
        self._items_by_task: dict[int, list[dict[str, torch.Tensor]]] = {}
        self._draws = 0

    def __len__(self) -> int:
        return sum(len(items) for items in self._items_by_task.values())

    @staticmethod
    def _balanced_indices(dataset: Any, budget: int, seed: int) -> list[int]:
        grouped: dict[int, list[int]] = defaultdict(list)
        for index in range(len(dataset)):
            grouped[int(dataset.label_at(index))].append(index)
        rng = random.Random(seed)
        for indices in grouped.values():
            rng.shuffle(indices)

        selected: list[int] = []
        labels = sorted(grouped)
        while len(selected) < budget:
            progressed = False
            for label in labels:
                indices = grouped[label]
                if indices and len(selected) < budget:
                    selected.append(indices.pop())
                    progressed = True
            if not progressed:
                break
        return sorted(selected)

    @torch.no_grad()
    def add_task(
        self,
        dataset: Any,
        task_index: int,
        model: torch.nn.Module,
        device: torch.device,
        inference_batch_size: int,
    ) -> None:
        if self.samples_per_task == 0:
            self._items_by_task[task_index] = []
            return
        indices = self._balanced_indices(
            dataset,
            min(self.samples_per_task, len(dataset)),
            self.seed + task_index * 10_003,
        )
        items: list[dict[str, torch.Tensor]] = []
        was_training = model.training
        model.eval()
        for start in range(0, len(indices), inference_batch_size):
            chunk = indices[start : start + inference_batch_size]
            raw_items = [dataset[index] for index in chunk]
            batch = default_collate(raw_items)
            device_batch = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            logits = model(device_batch)["logits"].float().cpu()
            for row, raw in enumerate(raw_items):
                stored = {
                    key: value.detach().cpu().clone()
                    for key, value in raw.items()
                    if key in TENSOR_FIELDS and isinstance(value, torch.Tensor)
                }
                stored["stored_logits"] = logits[row].clone()
                items.append(stored)
        self._items_by_task[task_index] = items
        model.train(was_training)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor] | None:
        population = [item for items in self._items_by_task.values() for item in items]
        if not population or batch_size <= 0:
            return None
        generator = torch.Generator().manual_seed(self.seed + 1_000_003 + self._draws)
        self._draws += 1
        if batch_size <= len(population):
            indices = torch.randperm(len(population), generator=generator)[:batch_size].tolist()
        else:
            indices = torch.randint(
                len(population), (batch_size,), generator=generator
            ).tolist()
        return default_collate([population[index] for index in indices])

    def report(self) -> dict[str, Any]:
        labels = Counter()
        tasks = {}
        for task_index, items in sorted(self._items_by_task.items()):
            task_labels = Counter(int(item["labels"].item()) for item in items)
            tasks[str(task_index)] = {str(label): count for label, count in sorted(task_labels.items())}
            labels.update(task_labels)
        return {
            "size": len(self),
            "samples_per_task": self.samples_per_task,
            "label_counts": {str(label): count for label, count in sorted(labels.items())},
            "task_label_counts": tasks,
        }


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if features.size(0) < 2:
        return features.sum() * 0.0
    features = F.normalize(features.float(), dim=-1)
    logits = features @ features.T / temperature
    identity = torch.eye(features.size(0), dtype=torch.bool, device=features.device)
    positives = labels[:, None].eq(labels[None, :]) & ~identity
    valid = positives.any(dim=1)
    if not bool(valid.any()):
        return features.sum() * 0.0
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    denominator_mask = ~identity
    exp_logits = torch.exp(logits) * denominator_mask
    log_probability = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    mean_positive = (log_probability * positives).sum(dim=1) / positives.sum(dim=1).clamp_min(1)
    return -mean_positive[valid].mean()


class UpdateAwareReplayController:
    """Scale replay pressure from an exponential average of parameter updates."""

    def __init__(
        self,
        warmup_steps: int,
        smoothing: float,
        sensitivity: float,
        minimum: float,
        maximum: float,
    ) -> None:
        self.warmup_steps = max(1, warmup_steps)
        self.smoothing = smoothing
        self.sensitivity = sensitivity
        self.minimum = minimum
        self.maximum = maximum
        self._warmup: list[float] = []
        self.baseline: float | None = None
        self.ema: float | None = None
        self.multiplier = 1.0

    @torch.no_grad()
    def observe(self, before_update: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
        squared = 0.0
        for parameter, before in before_update:
            delta = parameter.detach().float() - before.float()
            squared += float(delta.pow(2).sum().item())
        magnitude = squared**0.5
        if self.baseline is None:
            self._warmup.append(magnitude)
            if len(self._warmup) >= self.warmup_steps:
                self.baseline = sum(self._warmup) / len(self._warmup)
                self.ema = magnitude
            return self.multiplier
        self.ema = (
            magnitude
            if self.ema is None
            else (1.0 - self.smoothing) * self.ema + self.smoothing * magnitude
        )
        ratio = self.ema / max(self.baseline, 1e-12)
        raw = 1.0 + self.sensitivity * (ratio - 1.0)
        self.multiplier = min(self.maximum, max(self.minimum, raw))
        return self.multiplier

    def report(self) -> dict[str, float | int | None]:
        return {
            "warmup_steps": self.warmup_steps,
            "baseline_update_magnitude": self.baseline,
            "ema_update_magnitude": self.ema,
            "final_multiplier": self.multiplier,
        }
