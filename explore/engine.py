"""Isolated revision trainer; the released src/ recipe remains unchanged.

This module makes architecture and replay choices independent. In particular,
full fine-tuning + replay is possible without silently enabling LoRA. DER++
uses two replay draws and immutable, pre-update trajectory outputs. The text
SupCon comparator is a variant, not a reproduction of image SCR with NCM.
"""
from __future__ import annotations

import copy
import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import Dataset

from bird_stance.data.loaders import DatasetBundle
from bird_stance.evaluation.metrics import (
    classification_metrics, continual_summary, percentage_metrics,
)
from bird_stance.models.trace import TRACEStanceModel
from bird_stance.training.common import (
    create_optimizer, load_checkpoint, move_batch, parameter_report,
    save_checkpoint, write_json,
)
from bird_stance.training.continual import ContinualStanceTrainer
from bird_stance.training.replay import supervised_contrastive_loss

from explore.memory import RevisionMemory, identity, logit_diagnostics


FEATURES = ("fusion", "class_balance", "lora", "replay", "anchoring", "contrastive")


def validate_revision_config(config: dict[str, Any]) -> None:
    settings = config.get("explore", {})
    features = settings.get("features", {})
    if set(features) != set(FEATURES) or any(type(features[key]) is not bool for key in FEATURES):
        raise ValueError(f"explore.features must explicitly specify boolean values for {FEATURES}")
    if (features["anchoring"] or features["contrastive"]) and not features["replay"]:
        raise ValueError("Anchoring/contrastive revision controls require replay enabled")
    replay = config.get("replay", {})
    if replay.get("selection", "balanced") not in {"balanced", "random", "reservoir"}:
        raise ValueError("replay.selection must be balanced, random or reservoir")
    if replay.get("logit_source", "checkpoint") not in {"checkpoint", "trajectory", "current"}:
        raise ValueError("replay.logit_source must be checkpoint, trajectory or current")
    if replay.get("selection") == "reservoir" and replay.get("logit_source") != "trajectory":
        raise ValueError("DER++ reservoir must store pre-update trajectory logits")
    if replay.get("distillation_type", "mse") not in {"mse", "kl"}:
        raise ValueError("replay.distillation_type must be mse or kl")
    if float(replay.get("temperature", 1.0)) <= 0:
        raise ValueError("Distillation temperature must be positive")
    if not 0 <= float(replay.get("label_smoothing", 0)) < 1:
        raise ValueError("Replay label smoothing must be in [0,1)")
    for key in ("classification_weight", "distillation_weight", "contrastive_weight", "batch_ratio"):
        if float(replay.get(key, 1.0)) < 0:
            raise ValueError(f"replay.{key} cannot be negative")
    if features["replay"] and int(replay.get("samples_per_task", 0)) <= 0:
        raise ValueError("Replay experiments require a positive per-target memory budget")
    if float(replay.get("contrastive_temperature", 0.1)) <= 0:
        raise ValueError("Contrastive temperature must be positive")
    repeat = config["training"].get("current_repeat", 1)
    if type(repeat) is not int or repeat < 1:
        raise ValueError("training.current_repeat must be a positive integer")
    if int(config["training"]["max_epochs"]) < 1:
        raise ValueError("At least one training epoch is required")
    if not 0 < float(settings.get("train_fraction", 1.0)) <= 1:
        raise ValueError("explore.train_fraction must be in (0,1]")
    if float(settings.get("ewc_lambda", 0.0)) < 0:
        raise ValueError("explore.ewc_lambda must be nonnegative")
    if settings.get("inference", "head") not in {"head", "ncm"}:
        raise ValueError("explore.inference must be head or ncm")
    if settings.get("inference", "head") == "ncm" and not features["replay"]:
        raise ValueError("Memory-only NCM requires replay memory")
    if settings.get("keep_checkpoints", "last") not in {"last", "all"}:
        raise ValueError("explore.keep_checkpoints must be last or all")


class RevisionModel(TRACEStanceModel):
    """Reuse the released modules, initializing only explicitly enabled parts."""

    def __init__(self, config: dict[str, Any]) -> None:
        validate_revision_config(config)
        features = config["explore"]["features"]
        initialization = copy.deepcopy(config)
        initialization["model"]["stage"] = (
            4 if features["lora"] else (2 if features["fusion"] else 1)
        )
        super().__init__(initialization)
        self.stage = int(config["model"].get("stage", 7))
        self.use_target_fusion = features["fusion"]
        self.use_class_balance = features["class_balance"]
        self.use_lora = features["lora"]
        self.use_replay = features["replay"]
        self.use_dark_distillation = features["anchoring"]
        self.use_contrastive = features["contrastive"]
        self.use_update_controller = False
        if not features["fusion"]:
            self.target_fusion = None
        if features["contrastive"]:
            projection = int(config["model"].get("contrastive_projection_size", 128))
            self.contrastive_projector = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size), nn.GELU(),
                nn.Linear(self.hidden_size, projection),
            )


def anchoring_loss(
    student: torch.Tensor, teacher: torch.Tensor, kind: str = "mse", temperature: float = 1.0,
) -> torch.Tensor:
    """MSE or T^2 KL(teacher || student); the reference never receives gradients."""
    if temperature <= 0:
        raise ValueError("Distillation temperature must be positive")
    reference = teacher.detach().float()
    if kind == "mse":
        return F.mse_loss(student.float(), reference)
    if kind == "kl":
        return F.kl_div(
            F.log_softmax(student.float() / temperature, dim=-1),
            F.softmax(reference / temperature, dim=-1), reduction="batchmean",
        ) * temperature ** 2
    raise ValueError(f"Unknown distillation type {kind}")


@torch.no_grad()
def current_reference(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
    """Same-step eval teacher: a dropout-consistency negative control, not history."""
    was_training = model.training
    model.eval()
    try:
        return model(batch)["logits"].detach().float()
    finally:
        model.train(was_training)


def fixed_classification_metrics(labels: list[int], predictions: list[int]) -> dict[str, Any]:
    """Always average all three stance classes, including absent-label subsets."""
    result = classification_metrics(labels, predictions)
    if labels:
        for key, function in (("macro_f1", f1_score), ("macro_precision", precision_score),
                              ("macro_recall", recall_score)):
            result[key] = float(function(
                labels, predictions, labels=[0, 1, 2], average="macro", zero_division=0,
            ))
    return result


class LabelledSubset(Dataset):
    """Keep physical sample_index identities stable under training subsampling."""

    def __init__(self, dataset: Any, indices: list[int]) -> None:
        self.dataset, self.indices = dataset, indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Any:
        return self.dataset[self.indices[index]]

    def label_at(self, index: int) -> int:
        return self.dataset.label_at(self.indices[index])


def stratified_subset(dataset: Any, fraction: float, seed: int) -> Any:
    if fraction == 1.0:
        return dataset
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0,1]")
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(dataset)):
        groups[dataset.label_at(index)].append(index)
    generator = torch.Generator().manual_seed(seed)
    selected = []
    for indices in groups.values():
        order = torch.randperm(len(indices), generator=generator).tolist()
        count = max(1, round(len(indices) * fraction))
        selected.extend(indices[position] for position in order[:count])
    return LabelledSubset(dataset, sorted(selected))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class RevisionTrainer(ContinualStanceTrainer):
    def __init__(
        self, model: RevisionModel, bundles: list[DatasetBundle], config: dict[str, Any],
        device: torch.device, run_dir: Path, mask_token_id: int | None = None,
    ) -> None:
        validate_revision_config(config)
        self.settings = config["explore"]
        fraction = float(self.settings.get("train_fraction", 1.0))
        for index, bundle in enumerate(bundles):
            bundle.train = stratified_subset(bundle.train, fraction, int(config["seed"]) + index)
        super().__init__(model, bundles, config, device, run_dir)
        replay = config.get("replay", {})
        self.memory = RevisionMemory(
            int(replay.get("samples_per_task", 64)) if model.use_replay else 0,
            int(config["seed"]), len(bundles), replay.get("selection", "balanced"),
            replay.get("logit_source", "checkpoint"), replay.get("reservoir_capacity"),
        )
        self.mask_token_id = mask_token_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.task_resources: list[dict[str, Any]] = []
        self.epoch_rows: list[dict[str, Any]] = []
        self.prediction_rows: list[dict[str, Any]] = []
        self.memory_rows: list[dict[str, Any]] = []
        self.replay_diagnostics_rows: list[dict[str, Any]] = []
        self.initial_unseen: dict[int, float] = {}
        self.ewc = None
        if float(self.settings.get("ewc_lambda", 0.0)) > 0:
            from explore.baselines import OnlineEWC
            self.ewc = OnlineEWC(
                strength=float(self.settings["ewc_lambda"]),
                decay=float(self.settings.get("ewc_decay", 1.0)),
            )
        self.ncm = None
        self.ncm_ready = False
        if self.settings.get("inference", "head") == "ncm":
            from explore.baselines import MemoryNCM
            self.ncm = MemoryNCM(num_labels=self.model.num_labels)

    def _train_task(
        self, task_index: int, bundle: DatasetBundle, use_amp: bool,
        amp_dtype: torch.dtype, scaler: torch.amp.GradScaler,
    ) -> tuple[int, float, dict[str, Any]]:
        counts = self._class_counts(bundle.train, self.model.num_labels)
        self.model.set_class_counts(counts)
        optimizer = create_optimizer(self.model, self.config)
        replay_cfg = self.config.get("replay", {})
        ratio = float(replay_cfg.get("batch_ratio", 1.0))
        ce_weight = float(replay_cfg.get("classification_weight", 1.0))
        kd_weight = float(replay_cfg.get("distillation_weight", 0.5))
        sc_weight = float(replay_cfg.get("contrastive_weight", 0.1))
        selection = replay_cfg.get("selection", "balanced")
        independent_kd = bool(replay_cfg.get("independent_kd_batch", selection == "reservoir"))
        max_batches = self.training.get("max_train_batches")
        repeat = int(self.training.get("current_repeat", 1))
        if self.model.use_replay:
            self.memory.prepare_task(bundle.train, task_index)
        best_dev, best_epoch = -1.0, -1
        checkpoint = self.run_dir / "checkpoints" / f"task_{task_index + 1}.pt"
        totals: dict[str, float] = defaultdict(float)
        steps, current_exposures, replay_ce_exposures, replay_kd_exposures = 0, 0, 0, 0
        train_seconds, dev_seconds = 0.0, 0.0
        reference_disagreements, reference_examples = 0, 0
        self._sync()
        task_started = time.perf_counter()

        for epoch in range(int(self.training["max_epochs"])):
            self.model.train()
            loader = self._loader(bundle.train, True, task_index, epoch)
            extra_iterators = [iter(self._loader(bundle.train, True, task_index, epoch + 1000 + i))
                               for i in range(repeat - 1)]
            self._sync()
            train_started = time.perf_counter()
            epoch_steps = 0
            for batch_index, raw_batch in enumerate(loader):
                if max_batches is not None and batch_index >= int(max_batches):
                    break
                batch = move_batch(raw_batch, self.device)
                optimizer.zero_grad(set_to_none=True)
                requested = round(batch["labels"].numel() * ratio)
                if ratio > 0:
                    requested = max(1, requested)
                channel = "ce_kd" if self.model.use_dark_distillation and not independent_kd else "ce"
                replay_batch = self.memory.sample(requested, channel) if self.model.use_replay else None
                if replay_batch is not None:
                    replay_batch = move_batch(replay_batch, self.device)
                kd_batch = replay_batch
                if self.model.use_dark_distillation and independent_kd:
                    sampled = self.memory.sample(requested, "kd")
                    kd_batch = None if sampled is None else move_batch(sampled, self.device)
                teacher = None
                if self.model.use_dark_distillation and kd_batch is not None:
                    teacher = (current_reference(self.model, kd_batch)
                               if replay_cfg.get("logit_source", "checkpoint") == "current"
                               else kd_batch["stored_logits"])
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                    current = self.model(batch, labels=batch["labels"], balanced_loss=True)
                    pre_update_logits = current["logits"].detach().float().cpu().clone()
                    loss = current["classification_loss"]
                    losses = {"current_ce": loss}
                    current_exposures += batch["labels"].numel()
                    for extra_index, iterator in enumerate(extra_iterators):
                        try:
                            extra_raw = next(iterator)
                        except StopIteration:
                            extra_iterators[extra_index] = iter(self._loader(
                                bundle.train, True, task_index, epoch + 2000 + extra_index,
                            ))
                            extra_raw = next(extra_iterators[extra_index])
                        extra_batch = move_batch(extra_raw, self.device)
                        extra_ce = self.model(
                            extra_batch, labels=extra_batch["labels"], balanced_loss=True,
                        )["classification_loss"]
                        loss = loss + extra_ce
                        losses["extra_current_ce"] = losses.get("extra_current_ce", 0) + extra_ce
                        current_exposures += extra_batch["labels"].numel()
                    replay = None
                    if replay_batch is not None:
                        replay = self.model(replay_batch)
                        replay_ce = F.cross_entropy(
                            replay["logits"], replay_batch["labels"],
                            label_smoothing=float(replay_cfg.get("label_smoothing", 0.0)),
                        )
                        loss = loss + ce_weight * replay_ce
                        losses["replay_ce"] = replay_ce
                        replay_ce_exposures += replay_batch["labels"].numel()
                    if teacher is not None and kd_batch is not None:
                        kd_output = replay if kd_batch is replay_batch else self.model(kd_batch)
                        assert kd_output is not None
                        dark = anchoring_loss(
                            kd_output["logits"], teacher,
                            replay_cfg.get("distillation_type", "mse"),
                            float(replay_cfg.get("temperature", 1.0)),
                        )
                        loss = loss + kd_weight * dark
                        losses["historical_distillation"] = dark
                        replay_kd_exposures += kd_batch["labels"].numel()
                        reference_disagreements += int(
                            kd_output["logits"].argmax(-1).ne(teacher.argmax(-1)).sum()
                        )
                        reference_examples += kd_batch["labels"].numel()
                    if self.model.use_contrastive and replay is not None:
                        features = torch.cat([
                            current["contrastive_features"], replay["contrastive_features"],
                        ])
                        labels = torch.cat([batch["labels"], replay_batch["labels"]])
                        contrastive = supervised_contrastive_loss(
                            features, labels, float(replay_cfg.get("contrastive_temperature", 0.1)),
                        )
                        loss = loss + sc_weight * contrastive
                        losses["supervised_contrastive"] = contrastive
                    if self.ewc is not None:
                        regularization = self.ewc.penalty(self.model)
                        loss = loss + regularization
                        losses["ewc"] = regularization
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                clip = float(self.training.get("gradient_clip", 0.0))
                if clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                scaler.step(optimizer)
                scaler.update()
                if self.model.use_replay:
                    self.memory.observe(raw_batch, pre_update_logits)
                for name, value in losses.items():
                    totals[name] += float(value.detach())
                totals["total"] += float(loss.detach())
                steps += 1
                epoch_steps += 1
            self._sync()
            train_seconds += time.perf_counter() - train_started
            dev_started = time.perf_counter()
            dev, _ = self._predict(bundle.dev, task_index, "dev", task_index + 1, save=False)
            self._sync()
            dev_seconds += time.perf_counter() - dev_started
            self.epoch_rows.append({
                "task_index": task_index, "epoch": epoch + 1, "optimizer_steps": epoch_steps,
                "dev_macro_f1": dev["macro_f1"], "dev_accuracy": dev["accuracy"],
            })
            if dev["macro_f1"] > best_dev:
                best_dev, best_epoch = dev["macro_f1"], epoch + 1
                save_checkpoint(checkpoint, self.model, self.config, {
                    "task_index": task_index, "best_dev_macro_f1": best_dev,
                    "selection_split": "current_target_dev",
                })
        load_checkpoint(checkpoint, self.model, self.device)
        if self.ewc is not None:
            self.ewc.consolidate(
                self.model, bundle.train, self.device,
                max_samples=int(self.settings.get("ewc_fisher_samples", 128)),
                seed=int(self.config["seed"]) + task_index * 10_003,
            )
        if self.model.use_replay:
            self.memory.add_task(
                bundle.train, task_index, self.model, self.device, int(self.training["batch_size"]),
            )
        if self.ncm is not None:
            self.ncm.fit(
                self.model, self.memory.items, self.device,
                batch_size=int(self.training["batch_size"]),
            )
            self.ncm_ready = True
        self._sync()
        self.task_resources.append({
            "task_index": task_index, "optimizer_steps": steps,
            "current_example_forwards": current_exposures,
            "replay_ce_example_forwards": replay_ce_exposures,
            "replay_kd_example_forwards": replay_kd_exposures,
            "training_update_seconds": train_seconds, "dev_selection_seconds": dev_seconds,
            "task_training_and_memory_seconds": time.perf_counter() - task_started,
            "train_size": len(bundle.train), "class_counts": counts,
            "class_weights": self.model.class_weights.detach().cpu().tolist(),
        })
        self.memory_rows.extend({"after_task": task_index + 1, **row}
                                for row in self.memory.diagnostics_rows())
        return best_epoch, best_dev, {
            **{name: value / max(steps, 1) for name, value in totals.items()},
            "reference_prediction_disagreement": (
                reference_disagreements / reference_examples if reference_examples else None
            ),
        }

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _predict(
        self, dataset: Any, task_index: int, split: str, after_task: int,
        save: bool = True, mask_target: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        self.model.eval()
        labels: list[int] = []
        predictions: list[int] = []
        rows: list[dict[str, Any]] = []
        max_batches = self.evaluation.get("max_eval_batches")
        for batch_index, raw in enumerate(self._loader(dataset, False, task_index)):
            if max_batches is not None and batch_index >= int(max_batches):
                break
            batch = move_batch(raw, self.device)
            if mask_target:
                if self.mask_token_id is None:
                    raise ValueError("Target-mask diagnostic requires tokenizer.mask_token_id")
                batch["input_ids"] = batch["input_ids"].clone()
                batch["input_ids"][batch["target_mask"].bool()] = self.mask_token_id
            output = self.model(batch)
            if self.ncm is not None and self.ncm_ready and split != "dev":
                logits = self.ncm.logits(output["features"]).float().cpu()
            else:
                logits = output["logits"].float().cpu()
            target = batch["labels"].cpu()
            predicted = logits.argmax(-1)
            labels.extend(target.tolist())
            predictions.extend(predicted.tolist())
            for row in range(target.numel()):
                rows.append({
                    "after_task": after_task, "task_index": task_index, "split": split,
                    "sample_index": int(raw["sample_index"][row]),
                    "label": int(target[row]), "prediction": int(predicted[row]),
                    "logit_favor": float(logits[row, 0]),
                    "logit_against": float(logits[row, 1]), "logit_none": float(logits[row, 2]),
                })
        metrics = fixed_classification_metrics(labels, predictions)
        if rows:
            logits = torch.tensor([[row[key] for key in ("logit_favor", "logit_against", "logit_none")]
                                   for row in rows])
            metrics["logit_diagnostics"] = logit_diagnostics(logits, torch.tensor(labels))
        if save:
            self.prediction_rows.extend(rows)
        return percentage_metrics(metrics), rows

    def _evaluate_seen(self, last_task: int) -> tuple[list[float | None], dict[str, Any]]:
        row: list[float | None] = [None] * len(self.bundles)
        pooled: list[dict[str, Any]] = []
        targets, unseen = [], []
        for index, bundle in enumerate(self.bundles):
            if index > last_task and not self.settings.get("evaluate_unseen", False):
                continue
            metrics, rows = self._predict(bundle.test, index, "test", last_task + 1)
            entry = {"task_index": index, "target": bundle.task.target, **metrics}
            if index <= last_task:
                row[index] = metrics["macro_f1"]
                targets.append(entry)
                pooled.extend(rows)
            else:
                entry["gain_over_initial_macro_f1"] = (
                    metrics["macro_f1"] - self.initial_unseen.get(index, metrics["macro_f1"])
                    if self.ncm is None else None
                )
                unseen.append(entry)
        summary = percentage_metrics(fixed_classification_metrics(
            [entry["label"] for entry in pooled], [entry["prediction"] for entry in pooled],
        ))
        old = [entry for entry in targets if entry["task_index"] < last_task]
        summary["mean_old_target_macro_f1"] = (
            sum(entry["macro_f1"] for entry in old) / len(old) if old else None
        )
        summary["new_target_macro_f1"] = targets[-1]["macro_f1"]
        summary["mean_unseen_macro_f1"] = (
            sum(entry["macro_f1"] for entry in unseen) / len(unseen) if unseen else None
        )
        return row, {"per_target": targets, "unseen_targets": unseen, **summary}

    def _final_train_and_probes(self) -> dict[str, Any]:
        """Evaluate memory members and nonmembers on *training*, plus heldout tests.

        A member/nonmember training gap can indicate memorization, but differs in
        selection and is not a causal privacy or memorization certificate.
        """
        memory_ids = {identity(item) for item in self.memory.items}
        train_metrics, probes = [], []
        for index, bundle in enumerate(self.bundles):
            _, train_rows = self._predict(bundle.train, index, "train_final", len(self.bundles))
            member = [row for row in train_rows if (index, row["sample_index"]) in memory_ids]
            nonmember = [row for row in train_rows if (index, row["sample_index"]) not in memory_ids]
            train_metrics.append({
                "task_index": index,
                "member_count": len(member), "nonmember_count": len(nonmember),
                "member": percentage_metrics(fixed_classification_metrics(
                    [row["label"] for row in member], [row["prediction"] for row in member],
                )),
                "nonmember": percentage_metrics(fixed_classification_metrics(
                    [row["label"] for row in nonmember], [row["prediction"] for row in nonmember],
                )),
            })
            if self.settings.get("target_probe", False):
                metrics, _ = self._predict(
                    bundle.test, index, "test_masked_target", len(self.bundles), mask_target=True,
                )
                probes.append({"task_index": index, **metrics})
        return {
            "training_membership_diagnostic": train_metrics,
            "masked_target_diagnostic": probes,
            "diagnostic_caveat": (
                "Member/nonmember comparison is observational; masked targets introduce an input "
                "perturbation and do not establish relational generalization by themselves. "
                "Membership means final-resident memory membership; reservoir nonmembers may "
                "have been replayed before eviction."
            ),
        }

    def _prune_checkpoints(self, last_task: int) -> None:
        if self.settings.get("keep_checkpoints", "last") != "last":
            return
        root = (self.run_dir / "checkpoints").resolve()
        for previous in range(last_task):
            candidate = (root / f"task_{previous + 1}.pt").resolve()
            if not candidate.is_relative_to(root):
                raise ValueError("Refusing checkpoint cleanup outside this run")
            if candidate.is_file():
                candidate.unlink()

    def _save_final_state(self) -> dict[str, Any]:
        artifacts = {}
        if bool(self.settings.get("save_memory", False)) and self.model.use_replay:
            destination = self.run_dir / "memory_state.pt"
            torch.save({"items": self.memory.items, "report": self.memory.report()}, destination)
            artifacts["memory_state"] = {"file": destination.name, "bytes": destination.stat().st_size}
        if self.ewc is not None:
            destination = self.run_dir / "ewc_state.pt"
            torch.save(self.ewc.state_dict(), destination)
            artifacts["ewc_state"] = {"file": destination.name, "bytes": destination.stat().st_size}
        if self.ncm is not None:
            destination = self.run_dir / "ncm_state.pt"
            torch.save({
                "centroids": self.ncm.centroids, "counts": self.ncm.counts,
                "num_labels": self.ncm.num_labels, "report": self.ncm.report(),
            }, destination)
            artifacts["ncm_state"] = {"file": destination.name, "bytes": destination.stat().st_size}
        checkpoints = [
            {"file": str(path.relative_to(self.run_dir)), "bytes": path.stat().st_size}
            for path in sorted((self.run_dir / "checkpoints").glob("task_*.pt"))
        ]
        return {
            "checkpoint_policy": self.settings.get("keep_checkpoints", "last"),
            "checkpoints": checkpoints, "checkpoint_bytes": sum(row["bytes"] for row in checkpoints),
            "save_memory": bool(self.settings.get("save_memory", False)), "artifacts": artifacts,
            "run_artifact_bytes_before_final_metrics": sum(
                path.stat().st_size for path in self.run_dir.rglob("*") if path.is_file()
            ),
            "checkpoint_caveat": (
                "Checkpoint artifacts hold model weights; final EWC/NCM and optional memory "
                "state are separate. Mid-sequence optimizer/RNG resume is not implemented."
            ),
        }

    def run(self) -> dict[str, Any]:
        if self.settings.get("evaluate_unseen", False):
            for index, bundle in enumerate(self.bundles):
                metrics, _ = self._predict(bundle.test, index, "test_initial", 0)
                self.initial_unseen[index] = metrics["macro_f1"]
        matrix: list[list[float | None]] = []
        history = []
        use_amp = bool(self.training.get("amp", True)) and self.device.type == "cuda"
        amp_dtype = (torch.bfloat16 if self.training.get("amp_dtype", "bf16") == "bf16"
                     else torch.float16)
        if use_amp and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Configured bf16 is unsupported on this GPU; use a supported GPU")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
        for index, bundle in enumerate(self.bundles):
            best_epoch, best_dev, losses = self._train_task(
                index, bundle, use_amp, amp_dtype, scaler,
            )
            row, snapshot = self._evaluate_seen(index)
            matrix.append(row)
            history.append({
                "after_task": index + 1, "best_epoch": best_epoch,
                "best_dev_macro_f1": best_dev, "losses": losses,
                "memory": self.memory.report(), **snapshot,
            })
            write_json(self.run_dir / "metrics.partial.json", {"matrix": matrix, "history": history})
            write_csv(self.run_dir / "epochs.csv", self.epoch_rows)
            self._prune_checkpoints(index)
        summary = percentage_metrics(continual_summary(matrix))
        for metric in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"):
            summary[f"final_pooled_{metric}"] = history[-1][metric]
            summary[f"final_pooled_{metric}_pct"] = history[-1][f"{metric}_pct"]
        summary["final_pooled_per_class_f1"] = history[-1]["per_class_f1"]
        summary["final_pooled_per_class_f1_pct"] = history[-1]["per_class_f1_pct"]
        diagnostics = self._final_train_and_probes()
        write_csv(self.run_dir / "predictions.csv", self.prediction_rows)
        write_csv(self.run_dir / "memory_diagnostics.csv", self.memory_rows)
        write_json(self.run_dir / "task_resources.json", self.task_resources)
        storage = self._save_final_state()
        result = {
            "experiment": self.config["run"]["name"], "protocol": "paper_target_aware",
            "corpus": self.config["data"]["corpus"], "sequence": self.config["data"]["sequence"],
            "seed": self.config["seed"], "method": self.settings.get("method", "revision"),
            "architecture": self.model.architecture_report(), "features": self.settings["features"],
            "parameters": parameter_report(self.model), "memory": self.memory.report(),
            "matrix": matrix, "history": history, "summary": summary,
            "task_resources": self.task_resources, **diagnostics,
            "storage": storage,
            "metric_contract": {
                "macro_f1": "Pooled predictions, all three labels fixed, fraction and *_pct",
                "forgetting": "mean_j<K(max_{k=j..K-1} R[k,j] - R[K,j]); signed; final excluded",
                "backward_transfer": "mean_j<K(R[K,j] - R[j,j]); signed",
                "selection": "current-target dev Macro-F1 only; strict > keeps first tied epoch",
            },
        }
        if self.ewc is not None:
            result["ewc"] = self.ewc.report()
        if self.ncm is not None:
            result["ncm"] = self.ncm.report()
            result["ncm_selection_caveat"] = (
                "Current-target dev checkpoint selection uses the trained classifier head; "
                "seen-target test inference uses class centroids recomputed from memory. "
                "Initial unseen scores use the untrained head before centroids exist."
            )
        if self.config.get("replay", {}).get("logit_source") == "current":
            result["current_reference_caveat"] = (
                "Eval-mode same-step stop-gradient teacher; with training dropout the penalty "
                "measures consistency. It contains no historical supervision."
            )
        return result
