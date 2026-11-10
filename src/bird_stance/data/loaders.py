from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch.utils.data import DataLoader

from bird_stance.data.catalog import TaskFiles
from bird_stance.data.dataset import ConStanceDataset
from bird_stance.utils.reproducibility import dataloader_generator


@dataclass
class DatasetBundle:
    task: TaskFiles
    train: ConStanceDataset
    dev: ConStanceDataset
    test: ConStanceDataset


def build_bundles(
    tasks: list[TaskFiles], tokenizer: Any, config: dict[str, Any]
) -> list[DatasetBundle]:
    data_cfg = config["data"]
    bundles = []
    for task in tasks:
        common = {
            "tokenizer": tokenizer,
            "max_length": int(data_cfg["max_length"]),
            "tokenization_mode": data_cfg["tokenization_mode"],
            "task_index": task.task_index,
            "timestamp_field": data_cfg.get("timestamp_field"),
        }
        bundles.append(
            DatasetBundle(
                task=task,
                train=ConStanceDataset(task.train, **common),
                dev=ConStanceDataset(task.dev, **common),
                test=ConStanceDataset(task.test, **common),
            )
        )
    return bundles


def make_loader(
    dataset: ConStanceDataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        generator=dataloader_generator(seed),
    )
