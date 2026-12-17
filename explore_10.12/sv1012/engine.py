"""Trainer for the second-round reviewer requests.

Subclasses the archived supplementary trainer (``explore/engine.py``) and keeps
its training step unchanged for default options; every extension is opt-in:

* ``explore.evaluate_dev_seen``  pooled development metrics of all seen
  targets after every target + final dev/test logits (dev-based selection of
  the replay rule/ratio/LR, R1.5, R1.6, R2.3, R3.12; temperature scaling, R1.m3);
* ``replay.logit_source``        ``current_amp`` (eval-mode reference computed
  inside the student's autocast: the precision fix asked in R1.4),
  ``current_train`` (independent-dropout reference, same precision),
  ``refresh_boundary`` (references rewritten at every target boundary);
* ``replay.reference_transform`` / ``replay.teacher_corruption_rate`` (memory.py);
* ``replay.distillation_type=mse_centered`` (shift-invariant MSE, R3.8);
* ``replay.ce_class_weight=prior_correction`` (R1.5);
* ``replay.allocation`` global/adaptive memory (R3.11, R3.13);
* ``explore.label_noise_rate`` (R3.15);
* ``explore.olora`` replay-free O-LoRA reference (R3.17);
* ``explore.target_swap_probe`` relational probe (R3.20);
* per-target logit-magnitude statistics (diagnoses the R1.4 divergence).

Same-dropout-mask current reference: with an identical mask the reference
equals the student output, so MSE(student, student.detach()) is identically
zero together with its gradient. That variant is numerically the replay-CE
model (``lora_er``) and is therefore not run; see tests/test_torch.py.
"""
from __future__ import annotations

import copy
import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from bird_stance.evaluation.metrics import continual_summary, percentage_metrics
from bird_stance.training.common import create_optimizer, load_checkpoint, move_batch, save_checkpoint
from bird_stance.training.replay import supervised_contrastive_loss
from explore.engine import (
    RevisionModel, RevisionTrainer, anchoring_loss, current_reference,
    fixed_classification_metrics, validate_revision_config,
)
from sv1012.memory import Memory1012
from sv1012.noise import symmetric_label_noise

SELECTIONS = {"balanced", "random", "reservoir", "proportional"}
REFERENCES = {"checkpoint", "trajectory", "current", "current_amp", "current_train", "refresh_boundary"}
SAME_PRECISION = {"current_amp", "current_train"}
DISTILLATION = {"mse", "kl", "mse_centered"}


def parent_view(config: dict[str, Any]) -> dict[str, Any]:
    """Map extended values onto values accepted by the archived validator."""
    view = copy.deepcopy(config)
    replay = view.setdefault("replay", {})
    if replay.get("selection") == "proportional":
        replay["selection"] = "random"
    if replay.get("logit_source") in SAME_PRECISION | {"refresh_boundary"}:
        replay["logit_source"] = "checkpoint"
    if replay.get("distillation_type") == "mse_centered":
        replay["distillation_type"] = "mse"
    return view


def validate_1012(config: dict[str, Any]) -> None:
    validate_revision_config(parent_view(config))
    replay, settings = config.get("replay", {}), config.get("explore", {})
    checks = (
        (replay.get("selection", "balanced") in SELECTIONS, "replay.selection"),
        (replay.get("logit_source", "checkpoint") in REFERENCES, "replay.logit_source"),
        (replay.get("distillation_type", "mse") in DISTILLATION, "replay.distillation_type"),
        (replay.get("allocation", "quota") in {"quota", "global_equal", "adaptive"}, "replay.allocation"),
        (replay.get("ce_class_weight", "none") in {"none", "prior_correction"}, "replay.ce_class_weight"),
        (replay.get("reference_transform", "none") in {"none", "shuffle_within_class", "class_mean"},
         "replay.reference_transform"),
        (0.0 <= float(replay.get("teacher_corruption_rate", 0.0)) <= 1.0, "replay.teacher_corruption_rate"),
        (0.0 <= float(settings.get("label_noise_rate", 0.0)) < 1.0, "explore.label_noise_rate"),
    )
    for valid, key in checks:
        if not valid:
            raise ValueError(f"Invalid {key}")
    if replay.get("allocation", "quota") == "adaptive" and not settings.get("evaluate_dev_seen", False):
        raise ValueError("Adaptive allocation needs explore.evaluate_dev_seen=true (forgetting signal)")
    olora = settings.get("olora") or {}
    if olora.get("enabled") and (not settings["features"]["lora"] or settings["features"]["replay"]):
        raise ValueError("The O-LoRA reference is LoRA-based and replay-free")


def anchoring_loss_1012(student: torch.Tensor, teacher: torch.Tensor, kind: str,
                        temperature: float) -> torch.Tensor:
    if kind == "mse_centered":
        difference = student.float() - teacher.detach().float()
        difference = difference - difference.mean(dim=-1, keepdim=True)
        return difference.pow(2).mean()
    return anchoring_loss(student, teacher, kind, temperature)


@torch.no_grad()
def same_precision_reference(model: torch.nn.Module, batch: dict[str, Any], train_mode: bool) -> torch.Tensor:
    """Detached current-model reference computed inside the caller's autocast."""
    was_training = model.training
    model.train(train_mode)
    try:
        return model(batch)["logits"].detach().float()
    finally:
        model.train(was_training)


def replay_cross_entropy(logits: torch.Tensor, labels: torch.Tensor,
                         weights: torch.Tensor | None, smoothing: float) -> torch.Tensor:
    if weights is None:  # identical call to the archived trainer
        return F.cross_entropy(logits, labels, label_smoothing=smoothing)
    per_record = F.cross_entropy(logits.float(), labels, reduction="none", label_smoothing=smoothing)
    weights = weights.float()
    return (per_record * weights).sum() / weights.sum().clamp_min(1e-12)


class NoisyLabels(torch.utils.data.Dataset):
    """Training split with a fixed set of flipped labels (identities unchanged)."""

    def __init__(self, dataset: Any, plan: dict[int, int]) -> None:
        self.dataset, self.plan = dataset, plan

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        item = self.dataset[index]
        if index in self.plan:
            item = dict(item)
            item["labels"] = torch.tensor(self.plan[index], dtype=torch.long)
        return item

    def label_at(self, index: int) -> int:
        return self.plan.get(index, self.dataset.label_at(index))


class Model1012(RevisionModel):
    def __init__(self, config: dict[str, Any]) -> None:
        validate_1012(config)
        super().__init__(parent_view(config))
        olora = config["explore"].get("olora") or {}
        self.olora = None
        if olora.get("enabled"):
            from sv1012.olora import OLoRA
            self.olora = OLoRA(self, float(olora.get("lambda_orth", 0.5)),
                               float(olora.get("lambda_l2", 0.0)))


class Trainer1012(RevisionTrainer):
    def __init__(self, model: Model1012, bundles: list, config: dict[str, Any],
                 device: torch.device, run_dir: Path, mask_token_id: int | None = None) -> None:
        validate_1012(config)
        super().__init__(model, bundles, parent_view(config), device, run_dir, mask_token_id)
        self.config = config
        self.training, self.evaluation = config["training"], config["evaluation"]
        self.settings = config["explore"]
        replay = config.get("replay", {})
        self.memory = Memory1012(
            int(replay.get("samples_per_task", 64)) if model.use_replay else 0,
            int(config["seed"]), len(bundles),
            selection=replay.get("selection", "balanced"),
            reference=replay.get("logit_source", "checkpoint"),
            reservoir_capacity=replay.get("reservoir_capacity"),
            allocation=replay.get("allocation", "quota"),
            capacity_schedule=replay.get("capacity_schedule", "growing"),
            global_capacity=replay.get("global_capacity"),
            eviction=replay.get("eviction"),
            min_per_target=int(replay.get("min_per_target", 4)),
            adaptive_coefficients=tuple(replay.get("adaptive_coefficients", (1.0, 1.0, 1.0))),
            adaptive_floor=float(replay.get("adaptive_floor", 0.25)),
            ce_class_weight=replay.get("ce_class_weight", "none"),
            reference_transform=replay.get("reference_transform", "none"),
            teacher_corruption_rate=float(replay.get("teacher_corruption_rate", 0.0)),
        )
        self.dev_seen = bool(self.settings.get("evaluate_dev_seen", False))
        self.dev_matrix: list[list[float | None]] = []
        self.dev_snapshots: dict[int, dict[str, Any]] = {}
        self.acquisition_dev: dict[int, float] = {}
        self.final_dev_rows: list[dict[str, Any]] = []
        self.logit_rows: list[dict[str, Any]] = []
        self.noise_report: list[dict[str, Any]] = []
        rate = float(self.settings.get("label_noise_rate", 0.0))
        if rate > 0:
            for index, bundle in enumerate(self.bundles):
                labels = [bundle.train.label_at(position) for position in range(len(bundle.train))]
                plan = symmetric_label_noise(labels, rate, int(config["seed"]) + 31_337 * (index + 1))
                bundle.train = NoisyLabels(bundle.train, plan)
                self.noise_report.append({"task_index": index, "train_size": len(labels),
                                          "flipped": len(plan)})

    # ------------------------------------------------------------- evaluation
    def _evaluate_dev_seen(self, last_task: int) -> dict[str, Any]:
        per_target, rows = [], []
        final = last_task == len(self.bundles) - 1
        for index in range(last_task + 1):
            metrics, predictions = self._predict(self.bundles[index].dev, index, "dev_seen",
                                                 last_task + 1, save=False)
            per_target.append({"task_index": index, "target": self.bundles[index].task.target,
                               "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"]})
            rows.extend(predictions)
        pooled = percentage_metrics(fixed_classification_metrics(
            [row["label"] for row in rows], [row["prediction"] for row in rows]))
        if final:
            self.final_dev_rows = rows
        row = [None] * len(self.bundles)
        for entry in per_target:
            row[entry["task_index"]] = entry["macro_f1"]
        self.dev_matrix.append(row)
        return {"per_target": per_target, **{key: pooled[key] for key in (
            "accuracy", "macro_f1", "macro_f1_pct", "per_class_f1", "per_class_f1_pct")}}

    def _allocation_signals(self, task_index: int) -> dict[str, Any]:
        forgetting = {}
        for column in range(task_index + 1):
            history = [row[column] for row in self.dev_matrix if row[column] is not None]
            if history:
                forgetting[column] = max(history) - history[-1]
        return {"acquisition_dev": dict(self.acquisition_dev), "forgetting": forgetting}

    def _evaluate_seen(self, last_task: int):
        row, snapshot = super()._evaluate_seen(last_task)
        if last_task in self.dev_snapshots:
            snapshot["dev_seen"] = self.dev_snapshots[last_task]
        return row, snapshot

    # --------------------------------------------------------------- training
    def _train_task(self, task_index, bundle, use_amp, amp_dtype, scaler):  # noqa: C901
        """Fork of ``RevisionTrainer._train_task``; changes are marked [1012]."""
        counts = self._class_counts(bundle.train, self.model.num_labels)
        self.model.set_class_counts(counts)
        olora = getattr(self.model, "olora", None)
        if olora is not None and task_index > 0:  # [1012] new O-LoRA branch
            olora.new_task()
        optimizer = create_optimizer(self.model, self.config)
        replay_cfg = self.config.get("replay", {})
        ratio = float(replay_cfg.get("batch_ratio", 1.0))
        ce_weight = float(replay_cfg.get("classification_weight", 1.0))
        kd_weight = float(replay_cfg.get("distillation_weight", 0.5))
        sc_weight = float(replay_cfg.get("contrastive_weight", 0.1))
        selection = replay_cfg.get("selection", "balanced")
        reference = replay_cfg.get("logit_source", "checkpoint")
        kd_kind = replay_cfg.get("distillation_type", "mse")
        temperature = float(replay_cfg.get("temperature", 1.0))
        smoothing = float(replay_cfg.get("label_smoothing", 0.0))
        independent_kd = bool(replay_cfg.get("independent_kd_batch", selection == "reservoir"))
        max_batches = self.training.get("max_train_batches")
        repeat = int(self.training.get("current_repeat", 1))
        batch_size = int(self.training["batch_size"])
        if self.model.use_replay:
            self.memory.prepare_task(bundle.train, task_index)
            if reference == "refresh_boundary" and task_index > 0:  # [1012]
                self.memory.refresh_references(self.model, self.device, batch_size)
        best_dev, best_epoch = -1.0, -1
        checkpoint = self.run_dir / "checkpoints" / f"task_{task_index + 1}.pt"
        totals: dict[str, float] = defaultdict(float)
        stats: dict[str, float] = defaultdict(float)  # [1012] logit magnitudes
        stats_count: dict[str, int] = defaultdict(int)
        stats_max: dict[str, float] = defaultdict(float)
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
                if self.model.use_dark_distillation and kd_batch is not None and reference not in SAME_PRECISION:
                    teacher = (current_reference(self.model, kd_batch) if reference == "current"
                               else kd_batch["stored_logits"])
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                    if self.model.use_dark_distillation and kd_batch is not None and reference in SAME_PRECISION:
                        teacher = same_precision_reference(  # [1012] R1.4 precision fix
                            self.model, kd_batch, train_mode=reference == "current_train")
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
                                bundle.train, True, task_index, epoch + 2000 + extra_index))
                            extra_raw = next(extra_iterators[extra_index])
                        extra_batch = move_batch(extra_raw, self.device)
                        extra_ce = self.model(extra_batch, labels=extra_batch["labels"],
                                              balanced_loss=True)["classification_loss"]
                        loss = loss + extra_ce
                        losses["extra_current_ce"] = losses.get("extra_current_ce", 0) + extra_ce
                        current_exposures += extra_batch["labels"].numel()
                    replay = None
                    if replay_batch is not None:
                        replay = self.model(replay_batch)
                        replay_ce = replay_cross_entropy(  # [1012] optional prior correction
                            replay["logits"], replay_batch["labels"],
                            replay_batch.get("replay_weight"), smoothing)
                        loss = loss + ce_weight * replay_ce
                        losses["replay_ce"] = replay_ce
                        replay_ce_exposures += replay_batch["labels"].numel()
                    if teacher is not None and kd_batch is not None:
                        kd_output = replay if kd_batch is replay_batch else self.model(kd_batch)
                        assert kd_output is not None
                        dark = anchoring_loss_1012(kd_output["logits"], teacher, kd_kind, temperature)
                        loss = loss + kd_weight * dark
                        losses["historical_distillation"] = dark
                        replay_kd_exposures += kd_batch["labels"].numel()
                        reference_disagreements += int(
                            kd_output["logits"].argmax(-1).ne(teacher.argmax(-1)).sum())
                        reference_examples += kd_batch["labels"].numel()
                        stats["teacher_logit_abs_mean"] += float(teacher.abs().mean())
                        stats_count["teacher_logit_abs_mean"] += 1
                    if self.model.use_contrastive and replay is not None:
                        features = torch.cat([current["contrastive_features"],
                                              replay["contrastive_features"]])
                        labels = torch.cat([batch["labels"], replay_batch["labels"]])
                        contrastive = supervised_contrastive_loss(
                            features, labels, float(replay_cfg.get("contrastive_temperature", 0.1)))
                        loss = loss + sc_weight * contrastive
                        losses["supervised_contrastive"] = contrastive
                    if self.ewc is not None:
                        regularization = self.ewc.penalty(self.model)
                        loss = loss + regularization
                        losses["ewc"] = regularization
                    if olora is not None:  # [1012]
                        orth = olora.penalty()
                        loss = loss + orth
                        losses["olora_penalty"] = orth
                if not bool(torch.isfinite(loss.detach())):  # [1012] fail loudly
                    raise FloatingPointError(f"Non-finite loss at task {task_index + 1}, epoch {epoch + 1}")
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
                magnitude = pre_update_logits.abs()  # [1012]
                stats["current_logit_abs_mean"] += float(magnitude.mean())
                stats_count["current_logit_abs_mean"] += 1
                stats_max["current_logit_abs_max"] = max(stats_max["current_logit_abs_max"],
                                                         float(magnitude.max()))
                if replay is not None:
                    replay_magnitude = replay["logits"].detach().float().abs()
                    stats["replay_logit_abs_mean"] += float(replay_magnitude.mean())
                    stats_count["replay_logit_abs_mean"] += 1
                    stats_max["replay_logit_abs_max"] = max(stats_max["replay_logit_abs_max"],
                                                            float(replay_magnitude.max()))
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
        self.acquisition_dev[task_index] = best_dev  # [1012]
        if self.dev_seen:  # [1012] all seen dev splits, before memory writing
            started = time.perf_counter()
            self.dev_snapshots[task_index] = self._evaluate_dev_seen(task_index)
            self.dev_snapshots[task_index]["seconds"] = time.perf_counter() - started
        if self.ewc is not None:
            self.ewc.consolidate(
                self.model, bundle.train, self.device,
                max_samples=int(self.settings.get("ewc_fisher_samples", 128)),
                seed=int(self.config["seed"]) + task_index * 10_003,
            )
        if self.model.use_replay:
            self.memory.add_task(bundle.train, task_index, self.model, self.device, batch_size,
                                 signals=self._allocation_signals(task_index))
        if self.ncm is not None:
            self.ncm.fit(self.model, self.memory.items, self.device, batch_size=batch_size)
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
        logit_row = {"task_index": task_index, "steps": steps,
                     **{key: value / max(stats_count[key], 1) for key, value in stats.items()},
                     **stats_max}
        self.logit_rows.append(logit_row)
        return best_epoch, best_dev, {
            **{name: value / max(steps, 1) for name, value in totals.items()},
            "reference_prediction_disagreement": (
                reference_disagreements / reference_examples if reference_examples else None),
            "logit_statistics": logit_row,
        }

    # ---------------------------------------------------------------- probes
    def _target_swap_probe(self) -> list[dict[str, Any]]:
        """Replace each test target by the next target in the stream (R3.20).

        A target-conditioned predictor should change many decisions; a model
        that ignores the target, or memorised stored texts, would not.
        """
        final = len(self.bundles)
        reference = {(row["task_index"], row["sample_index"]): row["prediction"]
                     for row in self.prediction_rows
                     if row["split"] == "test" and row["after_task"] == final}
        results = []
        for index, bundle in enumerate(self.bundles):
            other = self.bundles[(index + 1) % len(self.bundles)].task.target
            swapped = copy.copy(bundle.test)
            swapped.rows = [dict(row, target=other) for row in bundle.test.rows]
            metrics, rows = self._predict(swapped, index, "test_target_swap", final, save=False)
            changed = sum(int(reference.get((index, row["sample_index"]), row["prediction"])
                              != row["prediction"]) for row in rows)
            results.append({"task_index": index, "target": bundle.task.target, "swapped_with": other,
                            "macro_f1_swapped": metrics["macro_f1"],
                            "prediction_change_rate": changed / max(1, len(rows))})
        return results

    @staticmethod
    def _write_logits(path: Path, rows: list[dict[str, Any]]) -> None:
        fields = ("task_index", "sample_index", "label", "prediction",
                  "logit_favor", "logit_against", "logit_none")
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def run(self) -> dict[str, Any]:
        result = super().run()
        final = len(self.bundles)
        if self.dev_seen:
            dev_summary = percentage_metrics(continual_summary(self.dev_matrix))
            last = self.dev_snapshots[final - 1]
            result["dev_summary"] = {**dev_summary, "final_pooled_macro_f1": last["macro_f1"],
                                     "final_pooled_macro_f1_pct": last["macro_f1_pct"],
                                     "final_pooled_accuracy": last["accuracy"],
                                     "final_pooled_per_class_f1": last["per_class_f1"],
                                     "matrix": self.dev_matrix}
            result["summary"]["final_dev_pooled_macro_f1_pct"] = last["macro_f1_pct"]
            result["summary"]["dev_average_forgetting_pct"] = dev_summary["average_forgetting_pct"]
        if self.settings.get("save_final_logits", True):
            test_rows = [row for row in self.prediction_rows
                         if row["split"] == "test" and row["after_task"] == final]
            self._write_logits(self.run_dir / "final_logits_test.csv", test_rows)
            if self.final_dev_rows:
                self._write_logits(self.run_dir / "final_logits_dev.csv", self.final_dev_rows)
        if self.settings.get("target_swap_probe", False) and len(self.bundles) > 1:
            result["target_swap_probe"] = self._target_swap_probe()
        result["logit_statistics"] = self.logit_rows
        if self.noise_report:
            result["label_noise"] = {"rate": float(self.settings["label_noise_rate"]),
                                     "per_task": self.noise_report}
        olora = getattr(self.model, "olora", None)
        if olora is not None:
            result["olora"] = olora.report()
        result["engine"] = "explore_10.12/sv1012/engine.py"
        return result

    def _save_final_state(self) -> dict[str, Any]:
        started = time.perf_counter()
        storage = super()._save_final_state()
        storage["final_state_serialization_seconds"] = time.perf_counter() - started
        return storage
