from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank residual."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.rank = rank
        self.scaling = float(alpha) / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        for parameter in self.base.parameters():
            parameter.requires_grad = False

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.lora_b(self.lora_a(self.dropout(inputs))) * self.scaling
        return self.base(inputs) + residual


def inject_bert_lora(
    encoder: nn.Module,
    rank: int,
    alpha: float,
    dropout: float,
    last_n_layers: int | None,
    targets: tuple[str, ...] = ("query", "value"),
) -> list[str]:
    """Inject LoRA into BERT attention projections and return replaced module names."""

    layers = getattr(getattr(encoder, "encoder", None), "layer", None)
    if layers is None:
        raise TypeError("StanceVault currently expects a BERT-compatible encoder")
    start = 0 if last_n_layers is None else max(0, len(layers) - last_n_layers)
    replaced: list[str] = []
    for layer_index in range(start, len(layers)):
        attention = layers[layer_index].attention.self
        for target in targets:
            module = getattr(attention, target, None)
            if not isinstance(module, nn.Linear):
                raise TypeError(f"Expected a linear attention projection at layer {layer_index}.{target}")
            setattr(attention, target, LoRALinear(module, rank, alpha, dropout))
            replaced.append(f"encoder.layer.{layer_index}.attention.self.{target}")
    return replaced
