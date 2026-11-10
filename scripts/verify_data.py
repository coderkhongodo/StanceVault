#!/usr/bin/env python3
"""Verify bundled ConStance splits, target orders, labels and frozen hashes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from bird_stance.cli.verify_data import build_manifest  # noqa: E402
from explore.preflight import verify_frozen_data  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/constance")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    expected = json.loads((ROOT / "data/manifest.json").read_text())
    actual = build_manifest(data_root)
    audit = verify_frozen_data(actual, expected, data_root)
    if not audit["frozen_manifest_matches_allowing_proven_line_endings"]:
        raise ValueError(
            "Dataset mismatch: split contents, target orders, labels or hashes changed."
        )
    count = sum(
        len(task["splits"])
        for corpora in expected["sequences"].values()
        for tasks in corpora.values()
        for task in tasks
    )
    print(f"Verified {count} bundled split files, three target orders, and both corpora.")


if __name__ == "__main__":
    main()
