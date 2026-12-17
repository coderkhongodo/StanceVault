"""Additional target streams built from the benchmark partitions.

R3.6 asks for more independently generated target sequences than the three
benchmark permutations. The train/dev/test partitions of a target are
identical across s1/s2/s3 (verified when this module builds the catalogue), so
a new order only permutes target directories of s1. No data file is copied or
modified.

Order names
-----------
``rNN``   -- random permutation of one corpus (``doc`` or ``x``).
``mx2d``  -- ConTwitter targets followed by ConDoc targets (corpus ``mix``):
             a cross-domain stream for the domain-shift request (R3.15/R3.19).
``md2x``  -- ConDoc followed by ConTwitter.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

CORPUS_TASKS = {"doc": 8, "x": 10}
BENCHMARK_ORDERS = ("s1", "s2", "s3")


def _read_target(path: Path) -> str:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not rows:
        raise ValueError(f"Empty split: {path}")
    return str(rows[0]["target"])


def catalogue(data_root: Path, corpus: str) -> dict[str, dict[str, str]]:
    """Map target name -> split paths, checking identity across s1/s2/s3."""
    result: dict[str, dict[str, str]] = {}
    digests: dict[str, str] = {}
    for sequence in BENCHMARK_ORDERS:
        root = Path(data_root) / sequence / corpus
        if not root.is_dir():
            continue
        for index in range(1, CORPUS_TASKS[corpus] + 1):
            directory = root / f"target_{index}"
            paths = {split: directory / f"{split}.json" for split in ("train", "dev", "test")}
            target = _read_target(paths["train"])
            digest = hashlib.sha256(b"".join(
                json.dumps(json.loads(paths[split].read_text(encoding="utf-8")),
                           sort_keys=True).encode("utf-8") for split in ("train", "dev", "test")
            )).hexdigest()
            if target in digests and digests[target] != digest:
                raise ValueError(f"Target {target!r} differs across benchmark orders")
            digests[target] = digest
            if sequence == "s1":
                result[target] = {split: str(path) for split, path in paths.items()}
    if len(result) != CORPUS_TASKS[corpus]:
        raise ValueError(f"Expected {CORPUS_TASKS[corpus]} targets for {corpus}, found {len(result)}")
    return result


def benchmark_orders(data_root: Path, corpus: str) -> dict[str, list[str]]:
    orders = {}
    for sequence in BENCHMARK_ORDERS:
        root = Path(data_root) / sequence / corpus
        orders[sequence] = [_read_target(root / f"target_{index}" / "train.json")
                            for index in range(1, CORPUS_TASKS[corpus] + 1)]
    return orders


def generate(data_root: Path, count: int = 8, seed: int = 20261210) -> dict[str, Any]:
    """Deterministic random permutations distinct from s1-s3 and from each other."""
    rng = random.Random(seed)
    payload: dict[str, Any] = {
        "description": "Additional target orders for explore_10.12 (R3.6, R3.15). "
                       "Partitions are the released s1 files; only the target order changes.",
        "seed": seed, "orders": {},
    }
    taken = {corpus: {tuple(order) for order in benchmark_orders(data_root, corpus).values()}
             for corpus in CORPUS_TASKS}
    base = {corpus: benchmark_orders(data_root, corpus)["s1"] for corpus in CORPUS_TASKS}
    for number in range(1, count + 1):
        name = f"r{number:02d}"
        entry = {}
        for corpus in ("doc", "x"):
            for _ in range(10_000):
                candidate = base[corpus][:]
                rng.shuffle(candidate)
                if tuple(candidate) not in taken[corpus]:
                    break
            else:  # pragma: no cover - 8! permutations make this unreachable
                raise RuntimeError("Could not draw a new permutation")
            taken[corpus].add(tuple(candidate))
            entry[corpus] = [[corpus, target] for target in candidate]
        payload["orders"][name] = entry
    payload["orders"]["mx2d"] = {"mix": [["x", target] for target in base["x"]]
                                 + [["doc", target] for target in base["doc"]]}
    payload["orders"]["md2x"] = {"mix": [["doc", target] for target in base["doc"]]
                                 + [["x", target] for target in base["x"]]}
    return payload


def resolve(data_root: Path, orders_file: Path, sequence: str, corpus: str) -> list[dict[str, Any]]:
    """Task descriptors for a custom order: index, slot, target, corpus, split paths."""
    payload = json.loads(Path(orders_file).read_text(encoding="utf-8"))
    try:
        entries = payload["orders"][sequence][corpus]
    except KeyError as error:
        raise KeyError(f"Order {sequence!r} has no corpus {corpus!r} in {orders_file}") from error
    catalogues: dict[str, dict[str, dict[str, str]]] = {}
    tasks = []
    for index, (source, target) in enumerate(entries):
        if source not in catalogues:
            catalogues[source] = catalogue(data_root, source)
        if target not in catalogues[source]:
            raise KeyError(f"Unknown target {target!r} in corpus {source!r}")
        paths = catalogues[source][target]
        tasks.append({"task_index": index, "slot": f"{source}:{target}", "target": target,
                      "source_corpus": source, **paths})
    if len({(task["source_corpus"], task["target"]) for task in tasks}) != len(tasks):
        raise ValueError(f"Order {sequence} repeats a target")
    return tasks
