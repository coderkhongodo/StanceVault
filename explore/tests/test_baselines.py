from pathlib import Path

import pytest
import torch
import torch.nn as nn

from explore.baselines import MemoryNCM, OnlineEWC


class SignedDataset:
    def __init__(self, path=None):
        if path:
            self.path = Path(path)

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return {"x": torch.tensor([1.0 if index == 0 else -1.0]),
                "labels": torch.tensor(0)}


class SignedClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))

    def forward(self, batch):
        feature = batch["x"]
        score = self.weight * feature[:, 0]
        return {"logits": torch.stack([score, torch.zeros_like(score)], dim=-1),
                "features": feature}


class FeatureClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.transform = nn.Parameter(torch.eye(2))

    def forward(self, batch):
        features = batch["x"] @ self.transform
        return {"features": features}


def test_fisher_averages_individual_squared_gradients_not_mean_gradient_square():
    model = SignedClassifier()
    ewc = OnlineEWC(strength=2.0)
    report = ewc.consolidate(model, SignedDataset("train.json"), torch.device("cpu"))
    # At w=0, example gradients are +0.5 and -0.5. Squaring the
    # minibatch-average gradient would incorrectly produce zero.
    assert ewc.fisher["weight"].item() == pytest.approx(0.25)
    assert report["last_fisher_sample_count"] == 2
    assert model.training
    assert model.weight.grad is None
    assert ewc.penalty(model).item() == pytest.approx(0)
    with torch.no_grad():
        model.weight.fill_(1.0)
    loss = ewc.penalty(model)
    assert loss.item() == pytest.approx(0.25)
    loss.backward()
    assert model.weight.grad.item() == pytest.approx(0.5)


def test_ewc_online_merge_reanchors_and_serializes_cpu_state():
    model = SignedClassifier()
    ewc = OnlineEWC(strength=3.0, decay=0.5)
    data = SignedDataset()
    ewc.consolidate(model, data, torch.device("cpu"))
    ewc.consolidate(model, data, torch.device("cpu"))
    assert ewc.fisher["weight"].item() == pytest.approx(0.375)
    restored = OnlineEWC()
    restored.load_state_dict(ewc.state_dict())
    assert restored.consolidations == 2
    assert restored.strength == 3.0
    assert restored.decay == 0.5
    assert restored.fisher["weight"].device.type == "cpu"
    assert restored.report()["cpu_state_payload_bytes"] == 8
    with torch.no_grad():
        model.weight.fill_(2.0)
    assert restored.penalty(model).item() == pytest.approx(2.25)


def test_fisher_rejects_dev_test_and_uses_seeded_cap():
    model = SignedClassifier()
    ewc = OnlineEWC()
    for split in ("dev.json", "test.json"):
        with pytest.raises(ValueError, match="train.json"):
            ewc.consolidate(model, SignedDataset(split), torch.device("cpu"))
    one = ewc.consolidate(model, SignedDataset(), torch.device("cpu"), max_samples=1, seed=9)
    two = ewc.consolidate(model, SignedDataset(), torch.device("cpu"), max_samples=1, seed=9)
    assert one["last_fisher_sample_indices"] == two["last_fisher_sample_indices"]
    assert one["last_fisher_sample_count"] == 1
    with pytest.raises(ValueError):
        ewc.consolidate(model, SignedDataset(), torch.device("cpu"), max_samples=0)


def test_ncm_uses_normalized_individual_features_masks_absent_labels_and_refreshes():
    model = FeatureClassifier()
    model.train()
    memory = [
        {"x": torch.tensor([10.0, 0.0]), "labels": torch.tensor(0)},
        {"x": torch.tensor([0.0, 1.0]), "labels": torch.tensor(0)},
        {"x": torch.tensor([-1.0, 0.0]), "labels": torch.tensor(1)},
    ]
    ncm = MemoryNCM(num_labels=3)
    report = ncm.fit(model, memory, torch.device("cpu"), batch_size=2)
    assert report["class_counts"] == [2, 1, 0]
    assert model.training
    assert model.transform.grad is None
    assert torch.allclose(ncm.centroids[0], torch.tensor([2**-0.5, 2**-0.5]))
    features = torch.tensor([[1.0, 1.0], [-3.0, 0.0]])
    assert ncm.predict(features).tolist() == [0, 1]
    assert torch.isneginf(ncm.logits(features)[:, 2]).all()
    old = ncm.centroids.clone()
    with torch.no_grad():
        model.transform.copy_(torch.tensor([[0.0, 1.0], [-1.0, 0.0]]))
    ncm.fit(model, memory, torch.device("cpu"))
    assert not torch.allclose(ncm.centroids, old)
    assert ncm.fit_calls == 2


def test_ncm_empty_memory_and_invalid_labels_fail_explicitly():
    model = FeatureClassifier()
    ncm = MemoryNCM()
    ncm.fit(model, [], torch.device("cpu"))
    with pytest.raises(RuntimeError, match="no training-memory prototypes"):
        ncm.predict(torch.ones(1, 2))
    with pytest.raises(ValueError, match="label space"):
        ncm.fit(model, [{"x": torch.ones(2), "labels": torch.tensor(3)}], torch.device("cpu"))
