from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from bird_stance.data.catalog import CORPUS_TASKS, LABEL2ID, discover_tasks


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    labels = {}
    targets = set()
    normalized_texts = set()
    has_timestamp = True
    for row in rows:
        label = str(row.get("label", row.get("stance", ""))).upper()
        if label not in LABEL2ID:
            raise ValueError(f"Invalid label '{label}' in {path}")
        labels[label] = labels.get(label, 0) + 1
        targets.add(str(row["target"]))
        text = str(row.get("text", row.get("tweet", ""))).strip().lower()
        normalized_texts.add(text)
        has_timestamp = has_timestamp and any(key in row for key in ("timestamp", "created_at"))
    if len(targets) != 1:
        raise ValueError(f"Expected one target in {path}, found {sorted(targets)}")
    return {
        "path": path.as_posix(),
        "sha256": sha256(path),
        "rows": len(rows),
        "unique_texts": len(normalized_texts),
        "target": next(iter(targets)),
        "labels": labels,
        "has_timestamp": has_timestamp,
    }


def build_manifest(data_root: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "dataset": "ConStance",
        "label_mapping": LABEL2ID,
        "sequences": {},
    }
    for sequence in ("s1", "s2", "s3"):
        manifest["sequences"][sequence] = {}
        for corpus in ("doc", "x"):
            tasks = discover_tasks(data_root, sequence, corpus)
            entries = []
            for task in tasks:
                split_entries = {}
                for split in ("train", "dev", "test"):
                    split_path = getattr(task, split)
                    split_entry = inspect_file(split_path)
                    split_entry["path"] = split_path.relative_to(data_root).as_posix()
                    split_entries[split] = split_entry
                train_texts = _texts(task.train, normalize=False)
                dev_texts = _texts(task.dev, normalize=False)
                test_texts = _texts(task.test, normalize=False)
                normalized_train = _texts(task.train, normalize=True)
                normalized_dev = _texts(task.dev, normalize=True)
                normalized_test = _texts(task.test, normalize=True)
                exact_overlap = {
                    "train_dev": len(train_texts & dev_texts),
                    "train_test": len(train_texts & test_texts),
                    "dev_test": len(dev_texts & test_texts),
                }
                normalized_overlap = {
                    "train_dev": len(normalized_train & normalized_dev),
                    "train_test": len(normalized_train & normalized_test),
                    "dev_test": len(normalized_dev & normalized_test),
                }
                entries.append(
                    {
                        "task_index": task.task_index,
                        "slot": task.slot,
                        "target": task.target,
                        "splits": split_entries,
                        "exact_text_overlap": exact_overlap,
                        "normalized_text_overlap": normalized_overlap,
                    }
                )
            if len(entries) != CORPUS_TASKS[corpus]:
                raise ValueError(f"Unexpected task count for {sequence}/{corpus}")
            manifest["sequences"][sequence][corpus] = entries
    return manifest


def _texts(path: Path, normalize: bool) -> set[str]:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    texts = [str(row.get("text", row.get("tweet", ""))) for row in rows]
    if normalize:
        return {" ".join(text.lower().split()) for text in texts}
    return set(texts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate ConStance files and write a manifest")
    parser.add_argument("--data-root", default="data/constance")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_manifest(Path(args.data_root).resolve())
    path = Path(args.manifest).resolve()
    if args.check_only:
        if not path.is_file():
            raise FileNotFoundError(f"Reference manifest does not exist: {path}")
        with path.open("r", encoding="utf-8") as handle:
            expected = json.load(handle)
        if manifest != expected:
            raise ValueError(
                "Dataset does not match the frozen manifest (order, counts, labels, "
                "overlap audit, or SHA-256 changed)"
            )
        print(f"Verified exact manifest: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
        print(f"Wrote {path}")
    totals = {"doc": {"train": 0, "dev": 0, "test": 0}, "x": {"train": 0, "dev": 0, "test": 0}}
    for corpus in totals:
        for entry in manifest["sequences"]["s1"][corpus]:
            for split in totals[corpus]:
                totals[corpus][split] += entry["splits"][split]["rows"]
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
