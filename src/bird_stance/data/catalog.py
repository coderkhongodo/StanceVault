from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


LABEL2ID = {"FAVOR": 0, "AGAINST": 1, "NONE": 2}
ID2LABEL = {value: key for key, value in LABEL2ID.items()}
CORPUS_TASKS = {"doc": 8, "x": 10}


@dataclass(frozen=True)
class TaskFiles:
    task_index: int
    slot: str
    target: str
    train: Path
    dev: Path
    test: Path


def _read_target(path: Path) -> str:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not rows:
        raise ValueError(f"Empty data file: {path}")
    return str(rows[0]["target"])


def discover_tasks(data_root: str | Path, sequence: str, corpus: str) -> list[TaskFiles]:
    root = Path(data_root) / sequence / corpus
    expected = CORPUS_TASKS[corpus]
    tasks: list[TaskFiles] = []
    for index in range(1, expected + 1):
        task_dir = root / f"target_{index}"
        paths = {split: task_dir / f"{split}.json" for split in ("train", "dev", "test")}
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing ConStance files: {missing}")
        tasks.append(
            TaskFiles(
                task_index=index - 1,
                slot=f"target_{index}",
                target=_read_target(paths["train"]),
                train=paths["train"],
                dev=paths["dev"],
                test=paths["test"],
            )
        )
    return tasks
