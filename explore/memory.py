"""Train-only episodic memories for the revision experiments.

Reservoir admission visits each physical training example once, independent of
the number of epochs. Its cap is fixed at B * total_targets from the beginning;
this is a final-storage-matched comparator, not an intermediate-budget match.
Only tensors are retained. Raw text/target strings are never copied to memory.
"""
from __future__ import annotations

import math
import random
import sys
from collections import Counter, defaultdict
from typing import Any

import torch
from torch.utils.data import default_collate

from bird_stance.training.common import move_batch
from bird_stance.training.replay import BalancedReplayMemory, TENSOR_FIELDS


def identity(item: dict[str, torch.Tensor]) -> tuple[int, int]:
    return int(item["task_index"]), int(item["sample_index"])


def tensor_record(item: dict[str, Any], logits: torch.Tensor) -> dict[str, torch.Tensor]:
    result = {
        key: value.detach().cpu().clone()
        for key, value in item.items()
        if key in TENSOR_FIELDS and isinstance(value, torch.Tensor)
    }
    result["stored_logits"] = logits.detach().float().cpu().clone()
    if not bool(torch.isfinite(result["stored_logits"]).all()):
        raise ValueError("Non-finite trajectory/checkpoint logits cannot enter replay memory")
    return result


def logit_diagnostics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    if logits.numel() == 0:
        return {}
    values = logits.detach().float()
    probabilities = values.softmax(dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    top_prob = probabilities.topk(k=2, dim=-1).values
    top_logit = values.topk(k=2, dim=-1).values
    label_probability = probabilities.gather(1, labels.long()[:, None]).squeeze(1)
    return {
        "entropy_nats_mean": float(entropy.mean()),
        "normalized_entropy_mean": float(entropy.mean() / math.log(values.size(-1))),
        "confidence_mean": float(top_prob[:, 0].mean()),
        "probability_margin_mean": float((top_prob[:, 0] - top_prob[:, 1]).mean()),
        "logit_margin_mean": float((top_logit[:, 0] - top_logit[:, 1]).mean()),
        "non_label_probability_mean": float((1.0 - label_probability).mean()),
        "label_error_rate": float(values.argmax(-1).ne(labels).float().mean()),
        "confidence_gt_0_99_fraction": float(top_prob[:, 0].gt(0.99).float().mean()),
    }


def python_object_bytes(value: Any, seen: set[int] | None = None) -> int:
    """Approximate live Python overhead; Tensor storage is counted separately."""
    visited = set() if seen is None else seen
    if id(value) in visited:
        return 0
    visited.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        return size + sum(python_object_bytes(key, visited) + python_object_bytes(item, visited)
                          for key, item in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return size + sum(python_object_bytes(item, visited) for item in value)
    return size


class RevisionMemory:
    def __init__(
        self, samples_per_task: int, seed: int, total_tasks: int,
        selection: str = "balanced", logit_source: str = "checkpoint",
        reservoir_capacity: int | None = None,
    ) -> None:
        if samples_per_task < 0 or total_tasks <= 0:
            raise ValueError("Memory budget must be nonnegative and total_tasks positive")
        if selection not in {"balanced", "random", "reservoir"}:
            raise ValueError(f"Unknown memory selection: {selection}")
        if logit_source not in {"checkpoint", "trajectory", "current"}:
            raise ValueError(f"Unknown logit source: {logit_source}")
        if selection == "reservoir" and logit_source != "trajectory":
            raise ValueError("Online reservoir requires pre-update trajectory logits")
        self.samples_per_task, self.seed = samples_per_task, seed
        self.selection, self.logit_source = selection, logit_source
        self.capacity = (
            samples_per_task * total_tasks if reservoir_capacity is None else reservoir_capacity
        )
        if self.capacity < 0:
            raise ValueError("Reservoir capacity cannot be negative")
        self.items: list[dict[str, torch.Tensor]] = []
        self._rng = random.Random(seed)
        self._seen: set[tuple[int, int]] = set()
        self._draws = 0
        self._observed = 0
        self._selected: dict[int, list[int]] = {}
        self._planned_ids: set[tuple[int, int]] = set()
        self._trajectory: dict[tuple[int, int], torch.Tensor] = {}
        self.exposures: dict[str, Counter] = defaultdict(Counter)
        self.trajectory_missing = 0

    def __len__(self) -> int:
        return len(self.items)

    def prepare_task(self, dataset: Any, task_index: int) -> None:
        if self.selection == "reservoir":
            return
        budget = min(self.samples_per_task, len(dataset))
        seed = self.seed + task_index * 10_003
        if self.selection == "balanced":
            indices = BalancedReplayMemory._balanced_indices(dataset, budget, seed)
        else:
            indices = sorted(random.Random(seed).sample(range(len(dataset)), budget))
        self._selected[task_index] = indices
        if self.logit_source == "trajectory":
            self._planned_ids.update(identity(dataset[index]) for index in indices)

    def observe(self, batch: dict[str, Any], pre_update_logits: torch.Tensor) -> None:
        """Called after the optimizer step using detached *pre-update* outputs."""
        if self.logit_source != "trajectory":
            return
        for row in range(pre_update_logits.size(0)):
            item = {
                key: value[row] for key, value in batch.items()
                if key in TENSOR_FIELDS and isinstance(value, torch.Tensor)
            }
            key = identity(item)
            if self.selection != "reservoir":
                if key in self._planned_ids and key not in self._trajectory:
                    self._trajectory[key] = pre_update_logits[row].detach().float().cpu().clone()
                continue
            if key in self._seen:
                continue
            self._seen.add(key)
            self._observed += 1
            record = tensor_record(item, pre_update_logits[row])
            if len(self.items) < self.capacity:
                self.items.append(record)
            else:
                slot = self._rng.randrange(self._observed)
                if slot < self.capacity:
                    self.items[slot] = record

    @torch.no_grad()
    def add_task(
        self, dataset: Any, task_index: int, model: torch.nn.Module,
        device: torch.device, inference_batch_size: int,
    ) -> None:
        if self.selection == "reservoir":
            return
        if task_index not in self._selected:
            self.prepare_task(dataset, task_index)
        indices = self._selected[task_index]
        records = []
        was_training = model.training
        model.eval()
        try:
            for start in range(0, len(indices), inference_batch_size):
                raw = [dataset[index] for index in indices[start:start + inference_batch_size]]
                if not raw:
                    continue
                if self.logit_source == "trajectory":
                    for item in raw:
                        key = identity(item)
                        if key not in self._trajectory:
                            self.trajectory_missing += 1
                            continue
                        records.append(tensor_record(item, self._trajectory.pop(key)))
                        self._planned_ids.discard(key)
                else:
                    logits = model(move_batch(default_collate(raw), device))["logits"]
                    records.extend(tensor_record(item, logits[row]) for row, item in enumerate(raw))
        finally:
            model.train(was_training)
        self.items = [item for item in self.items if int(item["task_index"]) != task_index]
        self.items.extend(records)

    def sample(self, batch_size: int, channel: str = "ce") -> dict[str, torch.Tensor] | None:
        if batch_size <= 0 or not self.items:
            return None
        generator = torch.Generator().manual_seed(self.seed + 1_000_003 + self._draws)
        self._draws += 1
        if batch_size <= len(self.items):
            selected = torch.randperm(len(self.items), generator=generator)[:batch_size].tolist()
        else:
            selected = torch.randint(len(self.items), (batch_size,), generator=generator).tolist()
        records = [self.items[index] for index in selected]
        channels = ("ce", "kd") if channel == "ce_kd" else (channel,)
        for usage in channels:
            self.exposures[usage].update(identity(item) for item in records)
        return default_collate(records)

    def diagnostics_rows(self) -> list[dict[str, Any]]:
        rows = []
        for item in self.items:
            key = identity(item)
            diagnostics = logit_diagnostics(item["stored_logits"][None], item["labels"][None])
            rows.append({
                "task_index": key[0], "sample_index": key[1],
                "label": int(item["labels"]),
                "stored_logit_favor": float(item["stored_logits"][0]),
                "stored_logit_against": float(item["stored_logits"][1]),
                "stored_logit_none": float(item["stored_logits"][2]),
                "ce_draws": self.exposures["ce"][key],
                "kd_draws": self.exposures["kd"][key],
                **diagnostics,
            })
        return rows

    def report(self) -> dict[str, Any]:
        labels = Counter(int(item["labels"]) for item in self.items)
        tasks: dict[str, Counter] = defaultdict(Counter)
        for item in self.items:
            tasks[str(int(item["task_index"]))][str(int(item["labels"]))] += 1
        payload = sum(tensor.numel() * tensor.element_size()
                      for item in self.items for tensor in item.values())
        overhead = python_object_bytes(self.items)
        trackers = python_object_bytes((
            self._seen, self._selected, self._planned_ids, self._trajectory, self.exposures,
        ))
        diagnostics = {}
        if self.items:
            diagnostics = logit_diagnostics(
                torch.stack([item["stored_logits"] for item in self.items]),
                torch.stack([item["labels"] for item in self.items]),
            )
        exposure = {}
        for channel, counts in sorted(self.exposures.items()):
            values = list(counts.values())
            exposure[channel] = {
                "total_record_draws": sum(values), "unique_records_drawn": len(values),
                "maximum_draws": max(values, default=0),
                "mean_draws_among_drawn_records": sum(values) / max(1, len(values)),
            }
        return {
            "size": len(self), "samples_per_task": self.samples_per_task,
            "selection": self.selection, "logit_source": self.logit_source,
            "fixed_reservoir_capacity": self.capacity if self.selection == "reservoir" else None,
            "reservoir_unique_observations": self._observed,
            "reservoir_dedup_identity_count": len(self._seen),
            "payload_bytes": payload,
            "approx_record_python_overhead_bytes": overhead,
            "approx_tracking_python_overhead_bytes": trackers,
            "approx_payload_plus_python_bytes": payload + overhead + trackers,
            "metadata_caveat": (
                "sys.getsizeof recursive estimates; excludes allocator/RNG/process overhead. "
                "Unique-ID and exposure trackers grow with observed examples, outside tensor cap."
            ),
            "payload_excludes": "Python objects, identity/exposure trackers, serialization overhead",
            "label_counts": dict(sorted(labels.items())),
            "task_label_counts": {key: dict(value) for key, value in sorted(tasks.items())},
            "teacher_diagnostics": diagnostics, "exposures": exposure,
            "trajectory_selected_but_not_observed": self.trajectory_missing,
        }
