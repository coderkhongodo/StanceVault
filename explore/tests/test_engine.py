from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from torch.utils.data import default_collate
from transformers import BertConfig, BertModel

from bird_stance.utils.config import load_config
from explore.engine import (
    LabelledSubset, RevisionModel, anchoring_loss, current_reference,
    fixed_classification_metrics, stratified_subset, validate_revision_config,
    RevisionTrainer,
)
from explore.memory import RevisionMemory, identity, logit_diagnostics
from explore.train import method_config_fingerprint


ROOT = Path(__file__).resolve().parents[2]


def config() -> dict:
    value = load_config(ROOT / "configs/base.yaml")
    value["explore"] = {"features": {
        "fusion": True, "class_balance": True, "lora": False,
        "replay": True, "anchoring": True, "contrastive": False,
    }}
    return value


class Records:
    def __init__(self, labels: list[int], task: int = 0) -> None:
        self.labels, self.task = labels, task

    def __len__(self) -> int:
        return len(self.labels)

    def label_at(self, index: int) -> int:
        return self.labels[index]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor([index + 1, 2, 3, 0]),
            "attention_mask": torch.tensor([1, 1, 1, 0]),
            "token_type_ids": torch.tensor([0, 0, 1, 0]),
            "target_mask": torch.tensor([False, True, False, False]),
            "text_mask": torch.tensor([False, False, True, False]),
            "labels": torch.tensor(self.labels[index]),
            "task_index": torch.tensor(self.task), "sample_index": torch.tensor(index),
        }


class ToyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(3))
        self.dropout = torch.nn.Dropout(0.5)

    def forward(self, batch):
        size = batch["labels"].numel()
        return {"logits": self.dropout(torch.ones(size, 3)) + self.offset}


def test_kl_distillation_detaches_teacher_and_is_temperature_scaled() -> None:
    teacher = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
    student = torch.tensor([[0.0, 1.0, 2.0]], requires_grad=True)
    temperature = 2.0
    loss = anchoring_loss(student, teacher, "kl", temperature)
    expected = torch.nn.functional.kl_div(
        torch.log_softmax(student / temperature, -1),
        torch.softmax(teacher.detach() / temperature, -1), reduction="batchmean",
    ) * temperature**2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert teacher.grad is None
    assert student.grad is not None and bool(student.grad.abs().sum() > 0)
    assert float(anchoring_loss(student, student, "mse")) == 0


def test_current_reference_is_eval_detached_and_restores_mode() -> None:
    model = ToyModel().train()
    batch = default_collate([Records([0])[0]])
    first = current_reference(model, batch)
    second = current_reference(model, batch)
    assert model.training and not first.requires_grad
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first, torch.ones(1, 3))


def test_reservoir_capacity_uniqueness_and_pre_update_logit_immutability() -> None:
    dataset = Records([i % 3 for i in range(20)])
    memory = RevisionMemory(2, 12, total_tasks=3, selection="reservoir", logit_source="trajectory")
    batch = default_collate([dataset[i] for i in range(len(dataset))])
    outputs = torch.arange(60).reshape(20, 3).float().requires_grad_()
    memory.observe(batch, outputs)
    before = {identity(item): item["stored_logits"].clone() for item in memory.items}
    with torch.no_grad():
        outputs.add_(1000)
    memory.observe(batch, outputs)
    assert len(memory) == 6
    assert memory.report()["reservoir_unique_observations"] == 20
    assert len({identity(item) for item in memory.items}) == 6
    for item in memory.items:
        assert not item["stored_logits"].requires_grad
        torch.testing.assert_close(item["stored_logits"], before[identity(item)])
    memory.sample(4, "ce")
    memory.sample(4, "kd")
    report = memory.report()
    assert report["exposures"]["ce"]["total_record_draws"] == 4
    assert report["exposures"]["kd"]["total_record_draws"] == 4
    assert report["approx_tracking_python_overhead_bytes"] > 0
    assert report["payload_bytes"] == sum(
        value.numel() * value.element_size() for item in memory.items for value in item.values()
    )


def test_quota_trajectory_never_substitutes_checkpoint_for_unobserved_example() -> None:
    dataset = Records([0, 1, 2, 0, 1, 2])
    memory = RevisionMemory(6, 3, 2, "balanced", "trajectory")
    memory.prepare_task(dataset, 0)
    first = default_collate([dataset[0], dataset[1]])
    outputs = torch.tensor([[0.1, 0.2, 0.3], [1.0, 2.0, 3.0]])
    memory.observe(first, outputs)
    model = ToyModel()
    with torch.no_grad():
        model.offset.add_(100)
    memory.add_task(dataset, 0, model, torch.device("cpu"), 4)
    assert len(memory) == 2
    assert memory.report()["trajectory_selected_but_not_observed"] == 4
    for item in memory.items:
        torch.testing.assert_close(item["stored_logits"], outputs[int(item["sample_index"])])


def test_balanced_quota_preserves_subset_physical_identity_and_labels() -> None:
    dataset = Records([0] * 12 + [1] * 6 + [2] * 3)
    subset = stratified_subset(dataset, 0.5, 12)
    assert isinstance(subset, LabelledSubset)
    assert all(int(subset[i]["sample_index"]) == subset.indices[i] for i in range(len(subset)))
    memory = RevisionMemory(6, 12, 2, "balanced", "checkpoint")
    model = ToyModel().train()
    memory.prepare_task(subset, 0)
    memory.add_task(subset, 0, model, torch.device("cpu"), 3)
    assert model.training
    assert memory.report()["label_counts"] == {0: 2, 1: 2, 2: 2}
    assert {identity(item)[1] for item in memory.items}.issubset(set(subset.indices))
    assert all("target" not in item and "text" not in item for item in memory.items)


def test_random_quota_is_reproducible_without_class_balancing() -> None:
    dataset = Records([0] * 90 + [1] * 5 + [2] * 5)
    selected = []
    for _ in range(2):
        memory = RevisionMemory(12, 12, 2, "random", "checkpoint")
        memory.prepare_task(dataset, 0)
        memory.add_task(dataset, 0, ToyModel(), torch.device("cpu"), 5)
        selected.append([identity(item) for item in memory.items])
    assert selected[0] == selected[1]
    assert len(set(selected[0])) == 12


def test_missing_class_macro_f1_uses_fixed_three_label_denominator() -> None:
    assert fixed_classification_metrics([0, 0], [0, 0])["macro_f1"] == pytest.approx(1 / 3)
    uncertain = logit_diagnostics(torch.zeros(2, 3), torch.tensor([0, 1]))
    assert uncertain["normalized_entropy_mean"] == pytest.approx(1.0)
    assert uncertain["probability_margin_mean"] == 0


def test_features_allow_full_ft_replay_without_lora(tmp_path: Path) -> None:
    backbone = tmp_path / "bert"
    BertModel(BertConfig(
        vocab_size=12, hidden_size=8, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=16,
    )).save_pretrained(backbone)
    settings = config()
    settings["model"]["backbone"] = str(backbone)
    model = RevisionModel(settings)
    assert model.use_replay and model.use_dark_distillation and not model.use_lora
    assert model.target_fusion is not None
    assert all(parameter.requires_grad for parameter in model.encoder.parameters())
    assert not model.use_update_controller
    settings["explore"]["features"].update({"lora": True, "contrastive": True})
    model = RevisionModel(settings)
    assert model.use_lora and model.use_contrastive
    assert model.contrastive_projector is not None and model.lora_modules
    assert any(not parameter.requires_grad for parameter in model.encoder.parameters())


def test_invalid_controls_fail_before_training() -> None:
    settings = config()
    settings["training"]["current_repeat"] = 0
    with pytest.raises(ValueError, match="current_repeat"):
        validate_revision_config(settings)
    settings["training"]["current_repeat"] = 1
    settings["replay"].update({"selection": "reservoir", "logit_source": "checkpoint"})
    with pytest.raises(ValueError, match="trajectory"):
        validate_revision_config(settings)


def test_method_recipe_hash_removes_only_paired_identity_and_host_paths() -> None:
    original = config()
    other = copy.deepcopy(original)
    other["seed"] = 999
    other["data"].update({"corpus": "doc", "sequence": "s3", "root": "different-host"})
    other["run"].update({"name": "elsewhere", "output_root": "/tmp/other", "device": "cpu"})
    assert method_config_fingerprint(original) == method_config_fingerprint(other)
    other["training"]["learning_rate"] = 1e-3
    assert method_config_fingerprint(original) != method_config_fingerprint(other)


def test_checkpoint_policy_removes_only_previous_checkpoints_inside_run(tmp_path: Path) -> None:
    trainer = object.__new__(RevisionTrainer)
    trainer.run_dir = tmp_path / "run"
    trainer.settings = {"keep_checkpoints": "last"}
    directory = trainer.run_dir / "checkpoints"
    directory.mkdir(parents=True)
    first, second = directory / "task_1.pt", directory / "task_2.pt"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    outside = tmp_path / "task_1.pt"
    outside.write_bytes(b"outside")
    trainer._prune_checkpoints(1)
    assert not first.exists() and second.exists() and outside.exists()
