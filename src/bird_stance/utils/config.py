from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        current = yaml.safe_load(handle) or {}
    parent = current.pop("_base_", None)
    if parent is None:
        return current
    parent_path = (config_path.parent / parent).resolve()
    return deep_merge(load_config(parent_path), current)


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    result = copy.deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Override must be key=value, received: {item}")
        dotted_key, raw_value = item.split("=", 1)
        value = yaml.safe_load(raw_value)
        cursor = result
        keys = dotted_key.split(".")
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = value
    return result


def resolve_project_paths(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    result = copy.deepcopy(config)
    for section, key in (("data", "root"), ("run", "output_root")):
        value = Path(result[section][key])
        if not value.is_absolute():
            result[section][key] = str((project_root / value).resolve())
    return result


def validate_config(config: dict[str, Any]) -> None:
    required = ["run", "seed", "data", "protocol", "model", "training", "evaluation"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ConfigError(f"Missing top-level configuration keys: {missing}")
    if config["data"]["corpus"] not in {"doc", "x"}:
        raise ConfigError("data.corpus must be 'doc' or 'x'")
    if config["data"]["sequence"] not in {"s1", "s2", "s3"}:
        raise ConfigError("data.sequence must be s1, s2, or s3")
    if config["protocol"]["mode"] != "paper_target_aware":
        raise ConfigError("protocol.mode must be paper_target_aware")
    if config["model"].get("family") != "trace":
        raise ConfigError("model.family must be trace")
    stage = int(config["model"].get("stage", 1))
    if not 1 <= stage <= 8:
        raise ConfigError("model.stage must be in [1, 8]")
    if stage >= 2 and config["data"].get("tokenization_mode") != "text_pair":
        raise ConfigError("Target-aware stages require data.tokenization_mode=text_pair")
    if stage >= 5 and int(config.get("replay", {}).get("samples_per_task", 0)) <= 0:
        raise ConfigError("Replay stages require replay.samples_per_task > 0")


def dump_config(config: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
