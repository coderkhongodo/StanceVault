"""Replay-free O-LoRA-style baseline inside the StanceVault framework (R3.17, R2).

Each target receives a fresh low-rank branch on the same attention projections;
branches of earlier targets are frozen and kept in the forward pass, and the
current down-projection is pushed to be orthogonal to the earlier ones
(Wang et al., 2023, O-LoRA). Unlike the original generative setting, the
three-way stance head, target-query fusion and classifier remain shared and
trainable, exactly as in the other in-framework references; no example or
logit is stored. This is an adaptation for matched comparison, not a
reproduction of the published O-LoRA results.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from bird_stance.models.lora import LoRALinear


class MultiLoRALinear(nn.Module):
    def __init__(self, source: LoRALinear) -> None:
        super().__init__()
        self.base = source.base
        self.rank = source.rank
        self.scaling = source.scaling
        self.dropout = source.dropout
        self.lora_a = source.lora_a
        self.lora_b = source.lora_b
        self.past_a = nn.ParameterList()
        self.past_b = nn.ParameterList()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.base(inputs)
        hidden = self.dropout(inputs)
        for down, up in zip(self.past_a, self.past_b):
            output = output + F.linear(F.linear(hidden, down), up) * self.scaling
        return output + self.lora_b(self.lora_a(hidden)) * self.scaling

    def new_task(self) -> None:
        """Freeze the current branch and start a new zero-initialized one."""
        self.past_a.append(nn.Parameter(self.lora_a.weight.detach().clone(), requires_grad=False))
        self.past_b.append(nn.Parameter(self.lora_b.weight.detach().clone(), requires_grad=False))
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def orthogonality(self) -> torch.Tensor:
        current = self.lora_a.weight.float()
        if not len(self.past_a):
            return current.sum() * 0.0
        return sum((current @ past.float().t()).pow(2).sum() for past in self.past_a)

    def l2(self) -> torch.Tensor:
        return self.lora_a.weight.float().pow(2).sum() + self.lora_b.weight.float().pow(2).sum()


class OLoRA:
    def __init__(self, model: nn.Module, lambda_orth: float = 0.5, lambda_l2: float = 0.0) -> None:
        if not getattr(model, "use_lora", False):
            raise ValueError("O-LoRA requires explore.features.lora=true")
        self.lambda_orth, self.lambda_l2 = float(lambda_orth), float(lambda_l2)
        self.modules: list[MultiLoRALinear] = []
        for name in model.lora_modules:
            parent_name, attribute = name.rsplit(".", 1)
            parent = model.encoder.get_submodule(parent_name)
            source = getattr(parent, attribute)
            if not isinstance(source, LoRALinear):
                raise TypeError(f"Expected LoRALinear at {name}")
            replacement = MultiLoRALinear(source)
            setattr(parent, attribute, replacement)
            self.modules.append(replacement)
        self.tasks_started = 1

    def new_task(self) -> None:
        for module in self.modules:
            module.new_task()
        self.tasks_started += 1

    def penalty(self) -> torch.Tensor:
        orth = sum(module.orthogonality() for module in self.modules)
        loss = self.lambda_orth * orth
        if self.lambda_l2 > 0:
            loss = loss + self.lambda_l2 * sum(module.l2() for module in self.modules)
        return loss

    def report(self) -> dict:
        return {"modules": len(self.modules), "branches_per_module": self.tasks_started,
                "lambda_orth": self.lambda_orth, "lambda_l2": self.lambda_l2,
                "caveat": "Shared head/fusion stay trainable; replay-free adaptation of O-LoRA."}
