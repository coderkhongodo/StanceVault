"""Minimal block-style YAML writer (no PyYAML needed to *generate* configs).

The configs are read by ``bird_stance.utils.config.load_config`` (PyYAML) on
the training machine. Strings are always JSON-quoted, which is valid YAML.
"""
from __future__ import annotations

import json
from typing import Any


def _float(value: float) -> str:
    """PyYAML (YAML 1.1) parses ``2e-05`` as a string: always keep a dot."""
    if value != value:
        return ".nan"
    if value in (float("inf"), float("-inf")):
        return ".inf" if value > 0 else "-.inf"
    text = repr(float(value))
    if "e" in text or "E" in text:
        mantissa, exponent = text.lower().split("e")
        if "." not in mantissa:
            mantissa += ".0"
        sign = "-" if exponent.startswith("-") else "+"
        return f"{mantissa}e{sign}{exponent.lstrip('+-').zfill(2)}"
    return text


def _scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _float(value)
    return json.dumps(str(value), ensure_ascii=False)


def dump(value: dict[str, Any], indent: int = 0) -> str:
    lines: list[str] = []
    pad = "  " * indent
    for key, item in value.items():
        if isinstance(item, dict):
            if item:
                lines.append(f"{pad}{key}:")
                lines.append(dump(item, indent + 1).rstrip("\n"))
            else:
                lines.append(f"{pad}{key}: {{}}")
        elif isinstance(item, (list, tuple)):
            if all(not isinstance(element, (dict, list, tuple)) for element in item):
                lines.append(f"{pad}{key}: [" + ", ".join(_scalar(element) for element in item) + "]")
            else:
                lines.append(f"{pad}{key}: " + json.dumps(item, ensure_ascii=False))
        else:
            lines.append(f"{pad}{key}: {_scalar(item)}")
    return "\n".join(lines) + "\n"
