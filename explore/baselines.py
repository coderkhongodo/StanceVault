"""Supplemental EWC and memory-prototype baselines.

These are explicit adaptations to the paper's multi-epoch target-incremental
protocol. NCM is fitted only to retained training records; it is not a claim of
reproducing canonical image SCR. Fisher uses per-example true-label gradients,
not the square of an averaged minibatch gradient.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

from bird_stance.training.common import move_batch


def _payload(tensors: Iterable[torch.Tensor]) -> int:
    return sum(value.numel() * value.element_size() for value in tensors)


def _assert_training_split(dataset: Any) -> None:
    """Reject an identifiable dev/test split, including nested Subset wrappers."""
    visited: set[int] = set()
    while id(dataset) not in visited:
        visited.add(id(dataset))
        path = getattr(dataset, "path", None)
        if path is not None and str(path).replace("\\", "/").split("/")[-1] != "train.json":
            raise ValueError("Fisher must be estimated from train.json only")
        inner = getattr(dataset, "dataset", None)
        if inner is None:
            return
        dataset = inner


class OnlineEWC:
    """Online diagonal empirical-Fisher EWC with CPU-persisted state.

    The objective contribution is strength / 2 * sum_i F_i(theta_i-anchor_i)^2.
    Consolidation F <- decay*F + F_current reanchors at the latest checkpoint.
    A device cache avoids copying the full Fisher each optimizer step; both CPU
    state and device-cache payload are reported. They are additional to replay.
    """

    def __init__(self, strength: float = 1.0, decay: float = 1.0) -> None:
        if strength < 0 or not 0 <= decay <= 1:
            raise ValueError("EWC strength must be nonnegative and decay in [0,1]")
        self.strength, self.decay = float(strength), float(decay)
        self.fisher: dict[str, torch.Tensor] = {}
        self.anchors: dict[str, torch.Tensor] = {}
        self._cache: dict[tuple[str, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self.consolidations = 0
        self.last_sample_indices: list[int] = []
        self.last_label_counts: dict[int, int] = {}

    def penalty(self, model: torch.nn.Module) -> torch.Tensor:
        parameters = {name: value for name, value in model.named_parameters()
                      if value.requires_grad}
        if not parameters:
            raise ValueError("EWC requires trainable parameters")
        first = next(iter(parameters.values()))
        if not self.fisher or self.strength == 0:
            return first.sum() * 0.0
        loss = torch.zeros((), dtype=torch.float32, device=first.device)
        for name, parameter in parameters.items():
            if name not in self.fisher:
                raise ValueError(f"Trainable parameter {name} absent from consolidated Fisher")
            if self.fisher[name].shape != parameter.shape:
                raise ValueError(f"EWC shape mismatch for {name}")
            key = (name, parameter.device)
            if key not in self._cache:
                self._cache[key] = (
                    self.fisher[name].to(parameter.device),
                    self.anchors[name].to(parameter.device),
                )
            fisher, anchor = self._cache[key]
            loss = loss + (fisher * (parameter.float() - anchor).square()).sum()
        return 0.5 * self.strength * loss

    def consolidate(
        self,
        model: torch.nn.Module,
        train_dataset: Any,
        device: torch.device,
        max_samples: int | None = 128,
        seed: int = 12,
    ) -> dict[str, Any]:
        """Estimate from sampled current-train examples after dev restoration.

        Sampling is deterministic without replacement. Every example contributes
        the square of its own gradient of log p(true label | x), in eval mode.
        No model .grad fields are written. Temporary accumulators live on the
        model device and are moved to CPU once, after estimation.
        """
        _assert_training_split(train_dataset)
        if max_samples is not None and max_samples < 1:
            raise ValueError("max_samples must be positive or None")
        count = len(train_dataset)
        if count == 0:
            raise ValueError("Cannot estimate Fisher on an empty train dataset")
        cap = count if max_samples is None else min(count, int(max_samples))
        indices = sorted(random.Random(seed).sample(range(count), cap))
        parameters = [(name, value) for name, value in model.named_parameters()
                      if value.requires_grad]
        if not parameters:
            raise ValueError("EWC requires trainable parameters")
        accumulators = {name: torch.zeros_like(value, dtype=torch.float32)
                        for name, value in parameters}
        label_counts: Counter[int] = Counter()
        was_training = model.training
        model.eval()
        try:
            with torch.enable_grad():
                for index in indices:
                    batch = move_batch(default_collate([train_dataset[index]]), device)
                    labels = batch["labels"].long()
                    label_counts.update(int(value) for value in labels.cpu())
                    logits = model(batch)["logits"].float()
                    if logits.size(0) != 1 or labels.numel() != 1:
                        raise ValueError("Fisher estimation expects one example per dataset item")
                    log_likelihood = F.log_softmax(logits, dim=-1).gather(1, labels[:, None]).sum()
                    gradients = torch.autograd.grad(
                        log_likelihood, [value for _, value in parameters], allow_unused=True,
                    )
                    for (name, _), gradient in zip(parameters, gradients, strict=True):
                        if gradient is not None:
                            accumulators[name].add_(gradient.detach().float().square())
        finally:
            model.train(was_training)
        new_fisher = {}
        new_anchors = {}
        for name, parameter in parameters:
            current = (accumulators[name] / cap).cpu()
            if not bool(torch.isfinite(current).all()):
                raise ValueError(f"Non-finite empirical Fisher for {name}")
            if name in self.fisher:
                if self.fisher[name].shape != current.shape:
                    raise ValueError(f"Cannot merge changed parameter shape for {name}")
                current = current + self.decay * self.fisher[name]
            new_fisher[name] = current
            new_anchors[name] = parameter.detach().float().cpu().clone()
        self.fisher, self.anchors = new_fisher, new_anchors
        self._cache.clear()
        self.consolidations += 1
        self.last_sample_indices = indices
        self.last_label_counts = dict(sorted(label_counts.items()))
        return self.report()

    def report(self) -> dict[str, Any]:
        return {
            "method": "online_diagonal_empirical_fisher_ewc",
            "strength": self.strength,
            "decay": self.decay,
            "penalty_includes_strength": True,
            "fisher_labels": "true train labels",
            "fisher_estimator": "mean of squared individual-example log-likelihood gradients",
            "fisher_model_mode": "eval; dropout disabled",
            "consolidations": self.consolidations,
            "last_fisher_sample_count": len(self.last_sample_indices),
            "last_fisher_sample_indices": self.last_sample_indices,
            "last_fisher_label_counts": self.last_label_counts,
            "cpu_state_payload_bytes": _payload([*self.fisher.values(), *self.anchors.values()]),
            "device_cache_payload_bytes": _payload(
                tensor for pair in self._cache.values() for tensor in pair
                if tensor.device.type != "cpu"
            ),
            "device_cache_accounting": "additional accelerator tensors only; CPU aliases excluded",
            "payload_excludes": "Python objects, autograd graphs and temporary Fisher accumulators",
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "strength": self.strength, "decay": self.decay,
            "fisher": self.fisher, "anchors": self.anchors,
            "consolidations": self.consolidations,
            "last_sample_indices": self.last_sample_indices,
            "last_label_counts": self.last_label_counts,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if set(state["fisher"]) != set(state["anchors"]):
            raise ValueError("EWC state Fisher and anchor keys differ")
        self.strength = float(state["strength"])
        self.decay = float(state["decay"])
        self.fisher = {name: value.detach().float().cpu().clone()
                       for name, value in state["fisher"].items()}
        self.anchors = {name: value.detach().float().cpu().clone()
                        for name, value in state["anchors"].items()}
        self.consolidations = int(state["consolidations"])
        self.last_sample_indices = list(state.get("last_sample_indices", []))
        self.last_label_counts = dict(state.get("last_label_counts", {}))
        self._cache.clear()


class MemoryNCM:
    """Normalized nearest-class-mean classifier using retained train memory.

    Fit is repeated after each checkpoint because shared features drift. Only
    classes present in memory can be predicted; absent classes receive -inf.
    The original classifier remains the training/dev-checkpoint objective.
    """

    def __init__(self, num_labels: int = 3) -> None:
        if num_labels < 1:
            raise ValueError("num_labels must be positive")
        self.num_labels = int(num_labels)
        self.centroids: torch.Tensor | None = None
        self.counts = torch.zeros(num_labels, dtype=torch.long)
        self.fit_calls = 0

    @torch.no_grad()
    def fit(
        self,
        model: torch.nn.Module,
        items: list[dict[str, torch.Tensor]],
        device: torch.device,
        batch_size: int = 64,
    ) -> dict[str, Any]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.counts.zero_()
        self.centroids = None
        was_training = model.training
        model.eval()
        try:
            for start in range(0, len(items), batch_size):
                batch = move_batch(default_collate(items[start:start + batch_size]), device)
                features = F.normalize(model(batch)["features"].float(), dim=-1).cpu()
                if not bool(torch.isfinite(features).all()):
                    raise ValueError("Non-finite features cannot form prototypes")
                labels = batch["labels"].long().cpu()
                if bool(((labels < 0) | (labels >= self.num_labels)).any()):
                    raise ValueError("Prototype labels outside the fixed label space")
                if self.centroids is None:
                    self.centroids = torch.zeros(self.num_labels, features.size(-1))
                self.centroids.index_add_(0, labels, features)
                self.counts.add_(torch.bincount(labels, minlength=self.num_labels))
            if self.centroids is not None:
                self.centroids = F.normalize(
                    self.centroids / self.counts.clamp_min(1).float()[:, None], dim=-1,
                )
        finally:
            model.train(was_training)
        self.fit_calls += 1
        return self.report()

    def logits(self, features: torch.Tensor) -> torch.Tensor:
        if self.centroids is None or not bool(self.counts.gt(0).any()):
            raise RuntimeError("NCM has no training-memory prototypes")
        normalized = F.normalize(features.float(), dim=-1)
        centroids = self.centroids.to(features.device)
        if normalized.size(-1) != centroids.size(-1):
            raise ValueError("NCM feature dimension differs from fitted prototypes")
        logits = -(normalized[:, None] - centroids[None]).square().sum(dim=-1)
        return logits.masked_fill(self.counts.to(features.device)[None].eq(0), -torch.inf)

    def predict(self, features: torch.Tensor) -> torch.Tensor:
        return self.logits(features).argmax(dim=-1)

    def report(self) -> dict[str, Any]:
        return {
            "method": "memory_recomputed_normalized_nearest_class_mean",
            "prototype_source": "retained training-memory records only",
            "feature_normalization": "L2 each example, arithmetic mean per label, L2 mean",
            "classification": "negative squared Euclidean distance; absent labels masked",
            "class_counts": self.counts.tolist(),
            "fit_calls": self.fit_calls,
            "payload_bytes": _payload([self.counts] + (
                [] if self.centroids is None else [self.centroids]
            )),
            "payload_excludes": "training replay memory, model parameters and Python objects",
        }
