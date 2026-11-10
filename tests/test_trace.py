from pathlib import Path

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from bird_stance.data.catalog import discover_tasks
from bird_stance.data.loaders import build_bundles
from bird_stance.models.factory import build_model, build_tokenizer
from bird_stance.models.lora import LoRALinear
from bird_stance.training.continual import ContinualStanceTrainer
from bird_stance.training.replay import (
    supervised_contrastive_loss,
)
from bird_stance.utils.config import load_config, validate_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def tiny_backbone(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "a", "is", "not"]
    (path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True)
    tokenizer.save_pretrained(path)
    model = BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=64,
        )
    )
    model.save_pretrained(path)


def test_lora_is_a_zero_initialized_residual() -> None:
    base = torch.nn.Linear(5, 3)
    layer = LoRALinear(base, rank=2, alpha=4.0, dropout=0.0)
    inputs = torch.randn(4, 5)
    torch.testing.assert_close(layer(inputs), base(inputs))
    assert not any(parameter.requires_grad for parameter in layer.base.parameters())
    assert all(parameter.requires_grad for parameter in layer.lora_a.parameters())
    assert all(parameter.requires_grad for parameter in layer.lora_b.parameters())


def test_supervised_contrastive_loss_is_finite() -> None:
    features = torch.randn(8, 12, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
    loss = supervised_contrastive_loss(features, labels, temperature=0.1)
    assert torch.isfinite(loss)
    loss.backward()
    assert features.grad is not None


def test_full_trace_stage_trains_and_populates_memory(tmp_path: Path) -> None:
    from explore.smoke import tiny_data
    data_root = tmp_path / "data"
    tiny_data(data_root)
    backbone = tmp_path / "tiny-bert"
    tiny_backbone(backbone)
    config = load_config(PROJECT_ROOT / "configs/stages/stage7_contrastive_replay.yaml")
    config["data"].update(
        {
            "root": str(data_root),
            "corpus": "x",
            "sequence": "s1",
            "max_length": 16,
        }
    )
    config["model"].update(
        {
            "backbone": str(backbone),
            "lora_rank": 2,
            "lora_alpha": 4.0,
            "contrastive_projection_size": 8,
        }
    )
    config["training"].update(
        {
            "batch_size": 4,
            "max_epochs": 1,
            "max_train_batches": 1,
            "num_workers": 0,
            "amp": False,
        }
    )
    config["replay"].update({"samples_per_task": 6, "batch_ratio": 1.0})
    config["update_controller"]["warmup_steps"] = 1
    config["evaluation"]["max_eval_batches"] = 1
    validate_config(config)

    tasks = discover_tasks(data_root, "s1", "x")[:2]
    tokenizer = build_tokenizer(config)
    bundles = build_bundles(tasks, tokenizer, config)
    sample = bundles[0].train[0]
    assert bool(sample["target_mask"].any())
    assert bool(sample["text_mask"].any())
    assert not bool((sample["target_mask"] & sample["text_mask"]).any())

    model = build_model(config, num_tasks=len(tasks))
    result = ContinualStanceTrainer(
        model,
        bundles,
        config,
        torch.device("cpu"),
        tmp_path / "run",
    ).run()
    assert (tmp_path / "run/metrics.json").is_file()
    assert len(result["matrix"]) == 2
    assert result["memory"]["size"] == 12
    assert result["architecture"]["update_aware_controller"] is False
    assert "final_pooled_macro_f1_pct" in result["summary"]
