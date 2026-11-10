from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from bird_stance.models.lora import inject_bert_lora


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype).unsqueeze(-1)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class TargetAwareFusion(nn.Module):
    """Fuse target tokens with the text tokens they attend to."""

    def __init__(self, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.target_query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.text_key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fusion = nn.Linear(hidden_size * 5, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden: torch.Tensor,
        target_mask: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        cls = hidden[:, 0]
        target = _masked_mean(hidden, target_mask)
        scores = torch.einsum(
            "bd,bsd->bs",
            self.target_query(target),
            self.text_key(hidden),
        ) / math.sqrt(hidden.size(-1))
        valid_text = text_mask.bool()
        scores = scores.masked_fill(~valid_text, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1) * valid_text.to(scores.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        context = torch.einsum("bs,bsd->bd", weights, hidden)
        fused = torch.cat(
            [cls, target, context, torch.abs(target - context), target * context],
            dim=-1,
        )
        return self.norm(cls + self.dropout(F.gelu(self.fusion(fused))))


class TRACEStanceModel(nn.Module):
    """Target-aware replay-ready continual stance model used by all ablations."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        model_cfg = config["model"]
        self.stage = int(model_cfg["stage"])
        self.num_labels = int(model_cfg["num_labels"])
        backbone_name = str(model_cfg["backbone"])
        backbone_config = AutoConfig.from_pretrained(backbone_name)
        self.encoder = AutoModel.from_pretrained(backbone_name, config=backbone_config)
        self.hidden_size = int(backbone_config.hidden_size)
        self.use_target_fusion = self.stage >= 2
        self.use_class_balance = self.stage >= 3
        self.use_lora = self.stage >= 4
        self.use_replay = self.stage >= 5
        self.use_dark_distillation = self.stage >= 6
        self.use_contrastive = self.stage >= 7
        self.use_update_controller = self.stage >= 8
        dropout = float(model_cfg.get("dropout", 0.1))

        self.lora_modules: list[str] = []
        if self.use_lora:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
            configured_layers = model_cfg.get("lora_last_n_layers")
            last_n_layers = None if configured_layers is None else int(configured_layers)
            self.lora_modules = inject_bert_lora(
                self.encoder,
                rank=int(model_cfg.get("lora_rank", 8)),
                alpha=float(model_cfg.get("lora_alpha", 16.0)),
                dropout=float(model_cfg.get("lora_dropout", 0.05)),
                last_n_layers=last_n_layers,
                targets=tuple(model_cfg.get("lora_targets", ["query", "value"])),
            )

        self.target_fusion = (
            TargetAwareFusion(self.hidden_size, dropout) if self.use_target_fusion else None
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, self.num_labels)
        projection_size = int(model_cfg.get("contrastive_projection_size", 128))
        self.contrastive_projector = (
            nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.GELU(),
                nn.Linear(self.hidden_size, projection_size),
            )
            if self.use_contrastive
            else None
        )
        self.class_balance_beta = float(model_cfg.get("class_balance_beta", 0.999))
        self.label_smoothing = float(model_cfg.get("label_smoothing", 0.0))
        self.register_buffer("class_weights", torch.ones(self.num_labels))

    def set_class_counts(self, counts: list[int]) -> None:
        if len(counts) != self.num_labels:
            raise ValueError("Class count length does not match num_labels")
        values = torch.tensor(counts, dtype=self.class_weights.dtype, device=self.class_weights.device)
        beta = self.class_balance_beta
        effective = 1.0 - torch.pow(torch.full_like(values, beta), values)
        weights = torch.where(values > 0, (1.0 - beta) / effective.clamp_min(1e-12), 0.0)
        weights = weights * self.num_labels / weights.sum().clamp_min(1e-12)
        self.class_weights.copy_(weights)

    def encode(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        encoder_inputs = {
            key: value
            for key, value in batch.items()
            if key in {"input_ids", "attention_mask", "token_type_ids"}
        }
        output = self.encoder(**encoder_inputs)
        hidden = output.last_hidden_state
        if not self.use_target_fusion:
            pooled = getattr(output, "pooler_output", None)
            return hidden[:, 0] if pooled is None else pooled

        if self.target_fusion is None:
            raise RuntimeError("Target fusion is not initialized")
        target_mask = batch.get("target_mask")
        text_mask = batch.get("text_mask")
        if target_mask is None or text_mask is None:
            raise ValueError("Target-aware stages require target_mask and text_mask")
        return self.target_fusion(hidden, target_mask, text_mask)

    def classification_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        balanced: bool,
    ) -> torch.Tensor:
        weights = self.class_weights if balanced and self.use_class_balance else None
        return F.cross_entropy(
            logits,
            labels,
            weight=weights,
            label_smoothing=self.label_smoothing,
        )

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        labels: torch.Tensor | None = None,
        balanced_loss: bool = True,
    ) -> dict[str, torch.Tensor]:
        features = self.encode(batch)
        logits = self.classifier(self.dropout(features))
        result = {"logits": logits, "features": features}
        if labels is not None:
            result["classification_loss"] = self.classification_loss(
                logits, labels, balanced=balanced_loss
            )
            result["loss"] = result["classification_loss"]
        if self.use_contrastive:
            if self.contrastive_projector is None:
                raise RuntimeError("Contrastive projector is not initialized")
            result["contrastive_features"] = F.normalize(
                self.contrastive_projector(features), dim=-1
            )
        return result

    def architecture_report(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "target_aware_fusion": self.use_target_fusion,
            "class_balanced_objective": self.use_class_balance,
            "lora": self.use_lora,
            "lora_module_count": len(self.lora_modules),
            "replay": self.use_replay,
            "dark_distillation": self.use_dark_distillation,
            "supervised_contrastive": self.use_contrastive,
            "update_aware_controller": self.use_update_controller,
        }
