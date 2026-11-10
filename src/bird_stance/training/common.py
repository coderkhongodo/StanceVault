from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from bird_stance.evaluation.metrics import classification_metrics


LOGGER = logging.getLogger(__name__)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def model_batch(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        key: value
        for key, value in batch.items()
        if key
        in {
            "input_ids",
            "attention_mask",
            "token_type_ids",
            "target_mask",
            "text_mask",
        }
        and isinstance(value, torch.Tensor)
    }


def forward_model(
    model: torch.nn.Module,
    batch: dict[str, Any],
    labels: torch.Tensor | None,
    balanced_loss: bool = True,
) -> dict[str, torch.Tensor]:
    return model(model_batch(batch), labels=labels, balanced_loss=balanced_loss)


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[dict[str, float], list[int], list[int]]:
    model.eval()
    predictions: list[int] = []
    labels: list[int] = []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = move_batch(batch, device)
        output = forward_model(model, batch, labels=None)
        predictions.extend(output["logits"].argmax(dim=-1).cpu().tolist())
        labels.extend(batch["labels"].cpu().tolist())
    return classification_metrics(labels, predictions), predictions, labels


def create_optimizer(model: torch.nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return torch.optim.AdamW(
        trainable,
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    config: dict[str, Any],
    metadata: dict[str, Any],
    extra_state: dict[str, Any] | None = None,
) -> None:
    state = {
        "model": model.state_dict(),
        "config": config,
        "metadata": metadata,
        "extra_state": extra_state or {},
    }
    if hasattr(model, "extra_state_dict"):
        state["model_extra_state"] = model.extra_state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: Path, model: torch.nn.Module, device: torch.device) -> dict[str, Any]:
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    if hasattr(model, "load_extra_state_dict"):
        model.load_extra_state_dict(state.get("model_extra_state", {}))
    return state


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=True)


def parameter_report(model: torch.nn.Module) -> dict[str, int | float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    report = {"total_parameters": total, "trainable_parameters": trainable}
    report["trainable_fraction"] = trainable / max(total, 1)
    return report
