from __future__ import annotations

import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from bird_stance.data.loaders import DatasetBundle, make_loader
from bird_stance.evaluation.metrics import (
    classification_metrics,
    continual_summary,
    percentage_metrics,
)
from bird_stance.models.trace import TRACEStanceModel
from bird_stance.training.common import (
    create_optimizer,
    evaluate_loader,
    load_checkpoint,
    move_batch,
    parameter_report,
    save_checkpoint,
    write_json,
)
from bird_stance.training.replay import (
    BalancedReplayMemory,
    UpdateAwareReplayController,
    supervised_contrastive_loss,
)


LOGGER = logging.getLogger(__name__)


class ContinualStanceTrainer:
    """Paper-aligned target-incremental trainer for StanceVault and its ablations."""

    def __init__(
        self,
        model: TRACEStanceModel,
        bundles: list[DatasetBundle],
        config: dict[str, Any],
        device: torch.device,
        run_dir: Path,
    ) -> None:
        if not isinstance(model, TRACEStanceModel):
            raise TypeError("ContinualStanceTrainer requires TRACEStanceModel")
        self.model = model.to(device)
        self.bundles = bundles
        self.config = config
        self.device = device
        self.run_dir = run_dir
        self.training = config["training"]
        self.evaluation = config["evaluation"]
        replay_cfg = config.get("replay", {})
        self.memory = BalancedReplayMemory(
            samples_per_task=int(replay_cfg.get("samples_per_task", 0)),
            seed=int(config["seed"]),
        )

    def _loader(self, dataset: Any, shuffle: bool, task_index: int, epoch: int = 0) -> DataLoader:
        return make_loader(
            dataset,
            batch_size=int(self.training["batch_size"]),
            shuffle=shuffle,
            seed=int(self.config["seed"]) + task_index * 10_000 + epoch,
            num_workers=int(self.training["num_workers"]),
        )

    def _controller(self) -> UpdateAwareReplayController | None:
        if not self.model.use_update_controller:
            return None
        controller_cfg = self.config.get("update_controller", {})
        return UpdateAwareReplayController(
            warmup_steps=int(controller_cfg.get("warmup_steps", 16)),
            smoothing=float(controller_cfg.get("smoothing", 0.05)),
            sensitivity=float(controller_cfg.get("sensitivity", 1.0)),
            minimum=float(controller_cfg.get("minimum", 0.5)),
            maximum=float(controller_cfg.get("maximum", 3.0)),
        )

    @staticmethod
    def _class_counts(dataset: Any, num_labels: int) -> list[int]:
        counts = Counter(dataset.label_at(index) for index in range(len(dataset)))
        return [counts.get(label, 0) for label in range(num_labels)]

    def _train_task(
        self,
        task_index: int,
        bundle: DatasetBundle,
        use_amp: bool,
        amp_dtype: torch.dtype,
        scaler: torch.amp.GradScaler,
    ) -> tuple[int, float, dict[str, Any]]:
        self.model.set_class_counts(self._class_counts(bundle.train, self.model.num_labels))
        optimizer = create_optimizer(self.model, self.config)
        controller = self._controller()
        replay_cfg = self.config.get("replay", {})
        replay_ratio = float(replay_cfg.get("batch_ratio", 1.0))
        replay_ce_weight = float(replay_cfg.get("classification_weight", 1.0))
        distillation_weight = float(replay_cfg.get("distillation_weight", 0.5))
        contrastive_weight = float(replay_cfg.get("contrastive_weight", 0.1))
        contrastive_temperature = float(replay_cfg.get("contrastive_temperature", 0.1))
        max_train_batches = self.training.get("max_train_batches")
        max_eval_batches = self.evaluation.get("max_eval_batches")
        best_dev = -1.0
        best_epoch = -1
        component_totals: dict[str, float] = defaultdict(float)
        component_steps = 0
        checkpoint_path = self.run_dir / "checkpoints" / f"task_{task_index + 1}.pt"

        for epoch in range(int(self.training["max_epochs"])):
            self.model.train()
            progress = tqdm(
                self._loader(bundle.train, shuffle=True, task_index=task_index, epoch=epoch),
                desc=f"task={task_index + 1}/{len(self.bundles)} epoch={epoch + 1}",
                leave=False,
            )
            for batch_index, batch in enumerate(progress):
                if max_train_batches is not None and batch_index >= int(max_train_batches):
                    break
                batch = move_batch(batch, self.device)
                optimizer.zero_grad(set_to_none=True)
                replay_batch = None
                if self.model.use_replay:
                    requested = max(1, round(batch["labels"].numel() * replay_ratio))
                    replay_batch = self.memory.sample(requested)
                    if replay_batch is not None:
                        replay_batch = move_batch(replay_batch, self.device)

                replay_multiplier = 1.0 if controller is None else controller.multiplier
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    current = self.model(batch, labels=batch["labels"], balanced_loss=True)
                    loss = current["classification_loss"]
                    losses = {"current_ce": current["classification_loss"]}
                    if replay_batch is not None:
                        replay = self.model(
                            replay_batch,
                            labels=replay_batch["labels"],
                            balanced_loss=False,
                        )
                        replay_ce = replay["classification_loss"]
                        loss = loss + replay_multiplier * replay_ce_weight * replay_ce
                        losses["replay_ce"] = replay_ce
                        if self.model.use_dark_distillation:
                            dark = F.mse_loss(
                                replay["logits"].float(), replay_batch["stored_logits"].float()
                            )
                            loss = loss + replay_multiplier * distillation_weight * dark
                            losses["dark_distillation"] = dark
                        if self.model.use_contrastive:
                            features = torch.cat(
                                [
                                    current["contrastive_features"],
                                    replay["contrastive_features"],
                                ],
                                dim=0,
                            )
                            labels = torch.cat([batch["labels"], replay_batch["labels"]], dim=0)
                            contrastive = supervised_contrastive_loss(
                                features, labels, contrastive_temperature
                            )
                            loss = loss + contrastive_weight * contrastive
                            losses["supervised_contrastive"] = contrastive
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                before_update: list[tuple[torch.Tensor, torch.Tensor]] = []
                if controller is not None:
                    before_update = [
                        (parameter, parameter.detach().clone())
                        for parameter in self.model.parameters()
                        if parameter.requires_grad and parameter.grad is not None
                    ]
                if float(self.training.get("gradient_clip", 0.0)) > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), float(self.training["gradient_clip"])
                    )
                scaler.step(optimizer)
                if controller is not None:
                    controller.observe(before_update)
                scaler.update()
                for name, value in losses.items():
                    component_totals[name] += float(value.detach().item())
                component_totals["total"] += float(loss.detach().item())
                component_totals["replay_multiplier"] += replay_multiplier
                component_steps += 1

            dev_metrics, _, _ = evaluate_loader(
                self.model,
                self._loader(bundle.dev, shuffle=False, task_index=task_index),
                device=self.device,
                max_batches=None if max_eval_batches is None else int(max_eval_batches),
            )
            if dev_metrics["macro_f1"] > best_dev:
                best_dev = dev_metrics["macro_f1"]
                best_epoch = epoch + 1
                save_checkpoint(
                    checkpoint_path,
                    self.model,
                    self.config,
                    metadata={"task_index": task_index, "best_dev_macro_f1": best_dev},
                )

        load_checkpoint(checkpoint_path, self.model, self.device)
        if self.model.use_replay:
            self.memory.add_task(
                bundle.train,
                task_index,
                self.model,
                self.device,
                inference_batch_size=int(self.training["batch_size"]),
            )
        averages = {
            name: value / max(component_steps, 1) for name, value in component_totals.items()
        }
        if controller is not None:
            averages["update_controller"] = controller.report()
        return best_epoch, best_dev, averages

    def _evaluate_seen(self, last_task: int) -> tuple[list[float | None], dict[str, Any]]:
        row: list[float | None] = [None] * len(self.bundles)
        pooled_predictions: list[int] = []
        pooled_labels: list[int] = []
        per_target = []
        max_eval_batches = self.evaluation.get("max_eval_batches")
        for eval_index in range(last_task + 1):
            bundle = self.bundles[eval_index]
            metrics, predictions, labels = evaluate_loader(
                self.model,
                self._loader(bundle.test, shuffle=False, task_index=eval_index),
                device=self.device,
                max_batches=None if max_eval_batches is None else int(max_eval_batches),
            )
            row[eval_index] = metrics["macro_f1"]
            pooled_predictions.extend(predictions)
            pooled_labels.extend(labels)
            per_target.append(
                {
                    "task_index": eval_index,
                    "target": bundle.task.target,
                    **percentage_metrics(metrics),
                }
            )
        pooled = percentage_metrics(classification_metrics(pooled_labels, pooled_predictions))
        return row, {"per_target": per_target, **pooled}

    def run(self) -> dict[str, Any]:
        matrix: list[list[float | None]] = []
        history = []
        use_amp = bool(self.training.get("amp", True)) and self.device.type == "cuda"
        amp_dtype = (
            torch.bfloat16 if self.training.get("amp_dtype", "bf16") == "bf16" else torch.float16
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

        for task_index, bundle in enumerate(self.bundles):
            best_epoch, best_dev, losses = self._train_task(
                task_index, bundle, use_amp, amp_dtype, scaler
            )
            row, snapshot = self._evaluate_seen(task_index)
            matrix.append(row)
            history.append(
                {
                    "after_task": task_index + 1,
                    "best_epoch": best_epoch,
                    "best_dev_macro_f1": best_dev,
                    "losses": losses,
                    "memory": self.memory.report(),
                    **snapshot,
                }
            )
            write_json(
                self.run_dir / "metrics.partial.json",
                {"matrix": matrix, "history": history},
            )

        summary = percentage_metrics(continual_summary(matrix))
        final = history[-1]
        for metric in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"):
            summary[f"final_pooled_{metric}"] = final[metric]
            summary[f"final_pooled_{metric}_pct"] = final[f"{metric}_pct"]
        summary["final_pooled_per_class_f1"] = final["per_class_f1"]
        summary["final_pooled_per_class_f1_pct"] = final["per_class_f1_pct"]
        result = {
            "experiment": self.config["run"]["name"],
            "protocol": "paper_target_aware",
            "sequence": self.config["data"]["sequence"],
            "corpus": self.config["data"]["corpus"],
            "seed": self.config["seed"],
            "architecture": self.model.architecture_report(),
            "parameters": parameter_report(self.model),
            "memory": self.memory.report(),
            "matrix": matrix,
            "history": history,
            "summary": summary,
        }
        write_json(self.run_dir / "metrics.json", result)
        return result
