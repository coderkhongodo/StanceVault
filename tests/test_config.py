from pathlib import Path

from bird_stance.utils.config import apply_overrides, load_config, validate_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_stage_config_inherits_base() -> None:
    config = load_config(PROJECT_ROOT / "configs/stages/stage7_contrastive_replay.yaml")
    validate_config(config)
    assert config["training"]["batch_size"] == 64
    assert config["model"]["stage"] == 7
    assert config["model"]["family"] == "trace"
    assert config["protocol"]["mode"] == "paper_target_aware"
    assert config["replay"]["samples_per_task"] == 64


def test_dotted_overrides_are_typed() -> None:
    config = load_config(PROJECT_ROOT / "configs/base.yaml")
    updated = apply_overrides(
        config,
        ["seed=42", "training.max_epochs=1", "run.overwrite=true", "data.corpus=doc"],
    )
    assert updated["seed"] == 42
    assert updated["training"]["max_epochs"] == 1
    assert updated["run"]["overwrite"] is True
    assert updated["data"]["corpus"] == "doc"
