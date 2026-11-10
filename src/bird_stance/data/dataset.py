from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from bird_stance.data.catalog import LABEL2ID


class ConStanceDataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        tokenizer: Any,
        max_length: int = 256,
        tokenization_mode: str = "literal_sep",
        task_index: int = -1,
        timestamp_field: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.tokenization_mode = tokenization_mode
        self.task_index = task_index
        self.timestamp_field = timestamp_field
        with self.path.open("r", encoding="utf-8") as handle:
            self.rows: list[dict[str, Any]] = json.load(handle)
        if timestamp_field:
            missing = [i for i, row in enumerate(self.rows) if timestamp_field not in row]
            if missing:
                raise ValueError(
                    f"{self.path} has no '{timestamp_field}' for {len(missing)} rows; "
                    "the processed ConStance release has no real timestamps"
                )
            self.rows.sort(key=lambda row: row[timestamp_field])

    def __len__(self) -> int:
        return len(self.rows)

    def _normalize(self, row: dict[str, Any]) -> tuple[str, str, int]:
        target = str(row["target"])
        text = str(row.get("text", row.get("tweet", "")))
        label_name = str(row.get("label", row.get("stance", ""))).upper()
        if label_name not in LABEL2ID:
            raise ValueError(f"Unknown label '{label_name}' in {self.path}")
        return target, text, LABEL2ID[label_name]

    def label_at(self, index: int) -> int:
        return self._normalize(self.rows[index])[2]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int | float]:
        row = self.rows[index]
        target, text, label = self._normalize(row)
        tokenizer_kwargs = {
            "truncation": True,
            "padding": "max_length",
            "max_length": self.max_length,
            "return_tensors": "pt",
            "return_special_tokens_mask": True,
        }
        if self.tokenization_mode == "literal_sep":
            encoded = self.tokenizer(f"{target} [SEP] {text}", **tokenizer_kwargs)
        elif self.tokenization_mode == "text_pair":
            encoded = self.tokenizer(target, text_pair=text, **tokenizer_kwargs)
        else:
            raise ValueError(f"Unsupported tokenization mode: {self.tokenization_mode}")
        item: dict[str, torch.Tensor | str | int | float] = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
            "task_index": torch.tensor(self.task_index, dtype=torch.long),
            "sample_index": torch.tensor(index, dtype=torch.long),
            "target": target,
        }
        if "token_type_ids" in encoded:
            item["token_type_ids"] = encoded["token_type_ids"].squeeze(0)
        sequence_ids = encoded.sequence_ids(0)
        special = encoded["special_tokens_mask"].squeeze(0).bool()
        target_mask = torch.tensor(
            [sequence_id == 0 for sequence_id in sequence_ids], dtype=torch.bool
        ) & ~special
        text_mask = torch.tensor(
            [sequence_id == 1 for sequence_id in sequence_ids], dtype=torch.bool
        ) & ~special
        if not bool(text_mask.any()):
            input_ids = encoded["input_ids"].squeeze(0)
            separator_positions = torch.nonzero(
                input_ids == self.tokenizer.sep_token_id, as_tuple=False
            ).flatten()
            if len(separator_positions) > 0:
                first_separator = int(separator_positions[0].item())
                positions = torch.arange(input_ids.numel())
                target_mask = (positions > 0) & (positions < first_separator) & ~special
                text_mask = (positions > first_separator) & ~special
        item["target_mask"] = target_mask
        item["text_mask"] = text_mask
        if self.timestamp_field:
            item["timestamp"] = float(row[self.timestamp_field])
        return item
