"""Episodic memory with the new reviewer-requested options.

Extends the archived :class:`explore.memory.RevisionMemory` without changing it.
With default options (``quota`` allocation, ``balanced``/``random`` selection,
``checkpoint`` references, no transform) it performs exactly the same
operations, so default runs are comparable to the archived supplementary runs.

New options
-----------
selection           ``proportional`` (class-stratified with the target prior).
allocation          ``quota`` (archived), ``global_equal`` or ``adaptive``
                    under ``capacity_schedule`` = ``growing`` (B x seen targets,
                    same storage as the quota at every step) or ``fixed``
                    (bounded global capacity M, R3.11).
ce_class_weight     ``prior_correction``: replay CE weights p_j(c)/q_j(c) that
                    undo the class re-balancing of a target's partition (R1.5).
reference_transform ``shuffle_within_class`` / ``class_mean``: non-record-specific
                    references with the same per-class distribution (R1.4).
teacher_corruption  fraction of records whose stored reference is forced to a
                    wrong class (R3.15, R1.3).
refresh             :meth:`refresh_references` rewrites references with the
                    model at the start of each target (most-recent-model
                    anchoring instead of acquisition-time anchoring).
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

import torch

from bird_stance.training.replay import BalancedReplayMemory
from explore.memory import RevisionMemory, identity
from sv1012 import allocation as alloc
from sv1012.noise import swap_top_to, teacher_corruption

PARENT_SELECTIONS = {"balanced", "random", "reservoir"}


class Memory1012(RevisionMemory):
    def __init__(
        self, samples_per_task: int, seed: int, total_tasks: int, *,
        selection: str = "balanced", reference: str = "checkpoint",
        reservoir_capacity: int | None = None, allocation: str = "quota",
        capacity_schedule: str = "growing", global_capacity: int | None = None,
        eviction: str | None = None, min_per_target: int = 4,
        adaptive_coefficients: tuple[float, float, float] = (1.0, 1.0, 1.0),
        adaptive_floor: float = 0.25, ce_class_weight: str = "none",
        reference_transform: str = "none", teacher_corruption_rate: float = 0.0,
    ) -> None:
        parent_selection = selection if selection in PARENT_SELECTIONS else "random"
        parent_source = "trajectory" if reference == "trajectory" else "checkpoint"
        super().__init__(samples_per_task, seed, total_tasks, parent_selection,
                         parent_source, reservoir_capacity)
        if allocation not in {"quota", "global_equal", "adaptive"}:
            raise ValueError(f"Unknown allocation {allocation}")
        if allocation != "quota" and (selection == "reservoir" or reference == "trajectory"):
            raise ValueError("Global/adaptive allocation needs boundary-written references")
        if capacity_schedule not in {"growing", "fixed"}:
            raise ValueError("capacity_schedule must be growing or fixed")
        if capacity_schedule == "fixed" and allocation != "quota" and not global_capacity:
            raise ValueError("A fixed schedule needs replay.global_capacity")
        self.selection_rule = selection
        self.reference = reference
        self.allocation = allocation
        self.capacity_schedule = capacity_schedule
        self.global_capacity = global_capacity
        self.eviction = eviction or {"balanced": "balanced", "proportional": "proportional"}.get(
            selection, "random")
        self.min_per_target = int(min_per_target)
        self.adaptive_coefficients = tuple(float(value) for value in adaptive_coefficients)
        self.adaptive_floor = float(adaptive_floor)
        self.ce_class_weight = ce_class_weight
        self.reference_transform = reference_transform
        self.teacher_corruption_rate = float(teacher_corruption_rate)
        self.task_priors: dict[int, list[float]] = {}
        self.task_imbalance: dict[int, float] = {}
        self.allocation_log: list[dict[str, Any]] = []
        self.transform_log: list[dict[str, Any]] = []
        self.refresh_count = 0

    # ------------------------------------------------------------------ selection
    def _select(self, dataset: Any, labels: list[int], budget: int, task_index: int) -> list[int]:
        seed = self.seed + task_index * 10_003
        budget = min(int(budget), len(labels))
        if self.selection_rule == "balanced":
            return BalancedReplayMemory._balanced_indices(dataset, budget, seed)
        if self.selection_rule == "proportional":
            return alloc.proportional_indices(labels, budget, seed)
        return sorted(random.Random(seed).sample(range(len(labels)), budget))

    def prepare_task(self, dataset: Any, task_index: int) -> None:
        if self.allocation != "quota":
            return  # the budget is known only after the target has been learned
        if self.selection_rule == "proportional":
            labels = [int(dataset.label_at(index)) for index in range(len(dataset))]
            indices = self._select(dataset, labels, self.samples_per_task, task_index)
            self._selected[task_index] = indices
            if self.logit_source == "trajectory":
                self._planned_ids.update(identity(dataset[index]) for index in indices)
            return
        super().prepare_task(dataset, task_index)

    # ----------------------------------------------------------------- allocation
    def _sizes(self) -> dict[int, int]:
        return dict(Counter(int(item["task_index"]) for item in self.items))

    def _capacity(self, task_index: int) -> int:
        if self.capacity_schedule == "fixed":
            return int(self.global_capacity)
        return self.samples_per_task * (task_index + 1)

    def _evict(self, task_index: int, keep: int, step: int) -> None:
        positions = [position for position, item in enumerate(self.items)
                     if int(item["task_index"]) == task_index]
        labels = [int(self.items[position]["labels"]) for position in positions]
        survivors = alloc.keep_after_eviction(labels, keep, self.eviction,
                                              self.seed + 7_919 * (task_index + 1) + step)
        dropped = {positions[index] for index in range(len(positions))} - {
            positions[index] for index in survivors}
        self.items = [item for position, item in enumerate(self.items) if position not in dropped]

    def _allocate(self, task_index: int, available: int, signals: dict[str, Any] | None) -> int:
        sizes = self._sizes()
        old = sorted(sizes)
        tasks = [*old, task_index]
        caps = [sizes[task] for task in old] + [available]
        if self.allocation == "global_equal":
            weights = [1.0] * len(tasks)
            components = None
        else:
            signals = signals or {}
            difficulty = [max(0.0, 1.0 - float(signals.get("acquisition_dev", {}).get(task, 1.0)))
                          for task in tasks]
            forgetting = [max(0.0, float(signals.get("forgetting", {}).get(task, 0.0))) for task in tasks]
            imbalance = [self.task_imbalance.get(task, 0.0) for task in tasks]
            weights = alloc.adaptive_weights(difficulty, forgetting, imbalance,
                                             self.adaptive_coefficients, self.adaptive_floor)
            components = dict(difficulty=difficulty, forgetting=forgetting, imbalance=imbalance)
        capacity = self._capacity(task_index)
        quota = alloc.water_fill(weights, caps, capacity, self.min_per_target)
        step = len(self.allocation_log)
        for task, keep in zip(old, quota[:-1]):
            if keep < sizes[task]:
                self._evict(task, keep, step)
        self.allocation_log.append({
            "after_task": task_index + 1, "capacity": capacity, "tasks": tasks,
            "before": [sizes.get(task, 0) for task in old] + [0], "after": quota,
            "weights": weights, "signals": components,
        })
        return quota[-1]

    # -------------------------------------------------------------- writing step
    @torch.no_grad()
    def add_task(
        self, dataset: Any, task_index: int, model: torch.nn.Module, device: torch.device,
        inference_batch_size: int, signals: dict[str, Any] | None = None,
    ) -> None:
        labels = [int(dataset.label_at(index)) for index in range(len(dataset))]
        counts = Counter(labels)
        self.task_priors[task_index] = [counts.get(label, 0) / max(1, len(labels)) for label in range(3)]
        self.task_imbalance[task_index] = alloc.class_imbalance([counts.get(label, 0) for label in range(3)])
        if self.selection == "reservoir":
            return super().add_task(dataset, task_index, model, device, inference_batch_size)
        if self.allocation != "quota":
            budget = self._allocate(task_index, len(dataset), signals)
            self._selected[task_index] = self._select(dataset, labels, budget, task_index)
        super().add_task(dataset, task_index, model, device, inference_batch_size)
        self._post_process(task_index)

    def _task_positions(self, task_index: int) -> list[int]:
        return [position for position, item in enumerate(self.items)
                if int(item["task_index"]) == task_index]

    def _post_process(self, task_index: int) -> None:
        positions = self._task_positions(task_index)
        labels = [int(self.items[position]["labels"]) for position in positions]
        rng = random.Random(self.seed + 104_729 * (task_index + 1))
        entry: dict[str, Any] = {"task_index": task_index, "records": len(positions)}
        if self.reference_transform == "shuffle_within_class":
            groups: dict[int, list[int]] = defaultdict(list)
            for position, label in zip(positions, labels):
                groups[label].append(position)
            moved = 0
            for members in groups.values():
                permuted = members[:]
                rng.shuffle(permuted)
                stored = [self.items[position]["stored_logits"].clone() for position in permuted]
                for position, logits in zip(members, stored):
                    moved += int(not torch.equal(self.items[position]["stored_logits"], logits))
                    self.items[position]["stored_logits"] = logits
            entry["shuffle_changed_records"] = moved
        elif self.reference_transform == "class_mean":
            groups = defaultdict(list)
            for position, label in zip(positions, labels):
                groups[label].append(position)
            for members in groups.values():
                centre = torch.stack([self.items[position]["stored_logits"] for position in members]).mean(0)
                for position in members:
                    self.items[position]["stored_logits"] = centre.clone()
        elif self.reference_transform != "none":
            raise ValueError(f"Unknown reference transform {self.reference_transform}")
        if self.teacher_corruption_rate > 0:
            plan = teacher_corruption(labels, self.teacher_corruption_rate,
                                      self.seed + 15_485_863 + task_index)
            for local, wrong in plan.items():
                item = self.items[positions[local]]
                values = swap_top_to(item["stored_logits"].tolist(), wrong)
                item["stored_logits"] = torch.tensor(values, dtype=torch.float32)
            entry["corrupted_records"] = len(plan)
        errors = sum(int(self.items[position]["stored_logits"].argmax()) != label
                     for position, label in zip(positions, labels))
        entry["reference_error_rate"] = errors / max(1, len(positions))
        self.transform_log.append(entry)
        self._recompute_weights()

    def _recompute_weights(self) -> None:
        if self.ce_class_weight == "none":
            return
        if self.ce_class_weight != "prior_correction":
            raise ValueError(f"Unknown replay CE class weighting {self.ce_class_weight}")
        by_task: dict[int, list[dict[str, torch.Tensor]]] = defaultdict(list)
        for item in self.items:
            by_task[int(item["task_index"])].append(item)
        raw = []
        for task, items in by_task.items():
            composition = Counter(int(item["labels"]) for item in items)
            prior = self.task_priors.get(task, [1 / 3] * 3)
            for item in items:
                label = int(item["labels"])
                raw.append((item, prior[label] / (composition[label] / len(items))))
        scale = len(raw) / sum(weight for _, weight in raw)
        for item, weight in raw:
            item["replay_weight"] = torch.tensor(weight * scale, dtype=torch.float32)

    # ------------------------------------------------------------------ refresh
    @torch.no_grad()
    def refresh_references(self, model: torch.nn.Module, device: torch.device, batch_size: int) -> None:
        """Rewrite every stored reference with the current model (eval, fp32)."""
        if not self.items:
            return
        from torch.utils.data import default_collate
        from bird_stance.training.common import move_batch
        was_training = model.training
        model.eval()
        try:
            for start in range(0, len(self.items), batch_size):
                chunk = self.items[start:start + batch_size]
                inputs = [{key: value for key, value in item.items()
                           if key not in {"stored_logits", "replay_weight"}} for item in chunk]
                logits = model(move_batch(default_collate(inputs), device))["logits"].float().cpu()
                for row, item in enumerate(chunk):
                    item["stored_logits"] = logits[row].clone()
        finally:
            model.train(was_training)
        self.refresh_count += 1

    def report(self) -> dict[str, Any]:
        result = super().report()
        weights = [float(item["replay_weight"]) for item in self.items if "replay_weight" in item]
        result.update({
            "selection_rule": self.selection_rule, "reference": self.reference,
            "allocation": self.allocation, "capacity_schedule": self.capacity_schedule,
            "global_capacity": self.global_capacity, "eviction": self.eviction,
            "per_task_sizes": {str(task): size for task, size in sorted(self._sizes().items())},
            "allocation_log": self.allocation_log, "transform_log": self.transform_log,
            "reference_transform": self.reference_transform,
            "teacher_corruption_rate": self.teacher_corruption_rate,
            "ce_class_weight": self.ce_class_weight,
            "replay_weight_range": [min(weights), max(weights)] if weights else None,
            "task_priors": {str(task): prior for task, prior in sorted(self.task_priors.items())},
            "reference_refresh_count": self.refresh_count,
        })
        return result
