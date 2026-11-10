"""Read-only environment/data audit; outputs stay in explore/outputs/audit."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from copy import deepcopy
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bird_stance.cli.verify_data import build_manifest  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_data(actual: dict, expected: dict, data_root: Path) -> dict:
    """Accept only proven LF/CRLF hash differences; preserve both provenances."""
    corrected = deepcopy(actual)
    newline_only = []
    bad_hashes = []
    for sequence, corpora in actual["sequences"].items():
        for corpus, tasks in corpora.items():
            for index, task in enumerate(tasks):
                for split, entry in task["splits"].items():
                    reference = expected["sequences"][sequence][corpus][index]["splits"][split]
                    if entry["sha256"] == reference["sha256"]:
                        continue
                    raw = (data_root / entry["path"]).read_bytes()
                    lf = raw.replace(b"\r\n", b"\n")
                    alternate_hashes = {hashlib.sha256(lf).hexdigest(),
                                        hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}
                    if reference["sha256"] in alternate_hashes:
                        corrected["sequences"][sequence][corpus][index]["splits"][split][
                            "sha256"] = reference["sha256"]
                        newline_only.append(dict(path=entry["path"],
                                                 checkout_sha256=entry["sha256"],
                                                 frozen_sha256=reference["sha256"]))
                    else:
                        bad_hashes.append(entry["path"])
    return dict(frozen_manifest_matches=actual == expected,
                frozen_manifest_matches_allowing_proven_line_endings=corrected == expected,
                newline_only_differences=newline_only, unexplained_hash_differences=bad_hashes,
                note="The frozen manifest uses CRLF hashes while Git enforces LF. "
                     "Only exact alternate LF/CRLF byte hashes are accepted; all metadata "
                     "and JSON content must still match. No data files are changed.")


def audit_corpus(corpus: str) -> dict:
    """Count text reuse without exporting the potentially sensitive text."""
    occurrences = defaultdict(list)
    counts = {}
    label_counts = {}
    for task_dir in sorted((ROOT / "data/constance/s1" / corpus).glob("target_*")):
        for split in ("train", "dev", "test"):
            path = task_dir / f"{split}.json"
            rows = json.loads(path.read_text(encoding="utf-8"))
            counts[f"{task_dir.name}/{split}"] = len(rows)
            labels = Counter()
            for i, row in enumerate(rows):
                text = " ".join(str(row.get("text", row.get("tweet", ""))).lower().split())
                label = row.get("label", row.get("stance", "")).upper()
                labels[label] += 1
                occurrences[text].append((row["target"], split, label, i))
            label_counts[f"{task_dir.name}/{split}"] = dict(labels)
    repeated_targets = [items for items in occurrences.values()
                        if len({item[0] for item in items}) > 1]
    cross_split = [items for items in occurrences.values()
                   if {"train", "test"}.issubset({item[1] for item in items})]
    same_relation_overlap = 0
    for items in occurrences.values():
        relation_splits = defaultdict(set)
        for target, split, _, _ in items:
            relation_splits[target].add(split)
        same_relation_overlap += sum({"train", "test"}.issubset(splits)
                                     for splits in relation_splits.values())
    return dict(counts=counts, label_counts=label_counts,
                normalized_texts_across_targets=len(repeated_targets),
                texts_across_targets_with_different_labels=sum(
                    len({item[2] for item in items}) > 1 for items in repeated_targets),
                normalized_texts_in_train_and_test_any_target=len(cross_split),
                same_target_normalized_train_test_relations=same_relation_overlap,
                interpretation="Cross-target reuse can be a valid stance task; report exposure and "
                               "separate relation-level from text-level generalization.")


def main():
    out = ROOT / "explore/outputs/audit"
    out.mkdir(parents=True, exist_ok=True)
    packages = {}
    for name in ("torch", "transformers", "numpy", "scipy", "pandas", "pytest", "PyYAML"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    import torch
    cuda = torch.cuda.is_available()
    environment = dict(python=platform.python_version(), platform=platform.platform(),
                       packages=packages, torch_cuda_available=cuda,
                       torch_cuda_build=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(0) if cuda else None,
                       full_training_ready=cuda,
                       note="CPU smoke is supported. Full BERT matrix needs suitable CUDA "
                            "compute; existing runs used about 8-11 GiB allocated VRAM.")
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True, check=False)
    environment["git_commit"] = result.stdout.strip() if result.returncode == 0 else None
    paper = ROOT / "stancevault-paper.pdf"
    environment["paper_sha256"] = digest(paper) if paper.is_file() else None
    environment["paper_note"] = "Reference only; the PDF is not required for training on Vast."
    (out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    actual = build_manifest((ROOT / "data/constance").resolve())
    expected_path = ROOT / "data/manifest.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    verified = verify_frozen_data(actual, expected, ROOT / "data/constance")
    report = dict(**verified,
                  manifest_sha256=digest(expected_path),
                  corpus_audit={corpus: audit_corpus(corpus) for corpus in ("doc", "x")})
    (out / "data_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(cuda=cuda, frozen_manifest_matches=actual == expected,
                         line_ending_normalized_match=verified[
                             "frozen_manifest_matches_allowing_proven_line_endings"],
                         output=str(out)), indent=2))
    if not verified["frozen_manifest_matches_allowing_proven_line_endings"]:
        raise SystemExit("Frozen data manifest mismatch; resolve before new training")


if __name__ == "__main__":
    main()
