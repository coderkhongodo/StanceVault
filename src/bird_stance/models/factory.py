from __future__ import annotations

from typing import Any

from transformers import AutoTokenizer

from bird_stance.models.trace import TRACEStanceModel


def build_tokenizer(config: dict[str, Any]):
    return AutoTokenizer.from_pretrained(config["model"]["backbone"], use_fast=True)


def build_model(config: dict[str, Any], num_tasks: int):
    family = config["model"].get("family", "trace")
    if family == "trace":
        return TRACEStanceModel(config)
    raise ValueError(f"Unknown model.family: {family}")
