import json
from pathlib import Path

import pytest
import yaml

from explore.plan import ROOT, design, make_config
from explore.run import select_experiments


def test_baselines_are_independent_interventions():
    rows = {row["id"]: row for row in design()}
    assert len(rows) == len(design())
    assert rows["seqft_er_balanced"]["features"] == {
        "fusion": False, "class_balance": False, "lora": False,
        "replay": True, "anchoring": False, "contrastive": False,
    }
    assert not rows["fullft_anchor"]["features"]["lora"]
    assert rows["fullft_anchor"]["features"]["anchoring"]
    der = make_config(rows["derpp_reservoir"])
    assert der["replay"]["selection"] == "reservoir"
    assert der["replay"]["logit_source"] == "trajectory"
    assert der["training"]["learning_rate"] == 2e-5
    assert not rows["seqft_contrastive_replay"]["features"]["anchoring"]


def test_budget_sweep_changes_only_capacity():
    rows = {row["id"]: row for row in design()}
    base = make_config(rows["stancevault"])
    for budget in (16, 32, 128, 256):
        config = make_config(rows[f"budget_{budget}"])
        assert config["explore"]["features"] == base["explore"]["features"]
        assert config["replay"]["samples_per_task"] == budget


def test_generated_manifest_matches_frozen_files():
    import hashlib
    manifest = json.loads((ROOT / "explore/manifest.json").read_text(encoding="utf-8"))
    assert manifest["seeds"] == [12, 13, 14]
    for row in manifest["experiments"]:
        path = ROOT / row["config"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert (path.parent / config["_base_"]).resolve().is_file()
        assert Path(config["run"]["output_root"]).parts[0] == "explore"


def test_unknown_experiment_fails_instead_of_silent_empty_plan():
    with pytest.raises(ValueError, match="Unknown"):
        select_experiments({"experiments": design()}, ["core"], ["typo"])
