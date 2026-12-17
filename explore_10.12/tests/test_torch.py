"""Torch-dependent unit tests; skipped automatically when torch/transformers are missing.

Run from the repository root:  python3 -m unittest discover -s explore_10.12/tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_TORCH = False

if HAVE_TORCH:
    from sv1012.paths import bootstrap
    bootstrap()
    from bird_stance.models.lora import LoRALinear
    from sv1012.engine import anchoring_loss_1012, replay_cross_entropy, same_precision_reference
    from sv1012.olora import MultiLoRALinear


@unittest.skipUnless(HAVE_TORCH, "torch/transformers not installed")
class AnchoringControls(unittest.TestCase):
    def test_same_mask_reference_has_zero_loss_and_gradient(self):
        """MSE to a detached copy of the *same* forward pass is identically zero (R1.4 note)."""
        torch.manual_seed(0)
        layer = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.5), nn.Linear(8, 3)).train()
        logits = layer(torch.randn(16, 8))
        loss = anchoring_loss_1012(logits, logits.detach(), "mse", 1.0)
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in layer.parameters()))

    def test_centered_mse_ignores_per_example_shift(self):
        torch.manual_seed(1)
        student, teacher = torch.randn(10, 3), torch.randn(10, 3)
        shift = torch.randn(10, 1) * 5
        base = anchoring_loss_1012(student, teacher, "mse_centered", 1.0)
        shifted = anchoring_loss_1012(student + shift, teacher, "mse_centered", 1.0)
        self.assertAlmostEqual(base.item(), shifted.item(), places=5)
        self.assertGreater(anchoring_loss_1012(student + shift, teacher, "mse", 1.0).item(), base.item())

    def test_eval_mode_reference_restores_training_flag(self):
        model = nn.Sequential(nn.Linear(4, 3))

        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = model

            def forward(self, batch):
                return {"logits": self.inner(batch["x"])}

        wrapper = Wrapper().train()
        reference = same_precision_reference(wrapper, {"x": torch.randn(2, 4)}, train_mode=False)
        self.assertTrue(wrapper.training)
        self.assertFalse(reference.requires_grad)


@unittest.skipUnless(HAVE_TORCH, "torch/transformers not installed")
class WeightedReplay(unittest.TestCase):
    def test_unit_weights_match_archived_call(self):
        torch.manual_seed(2)
        logits, labels = torch.randn(12, 3), torch.randint(0, 3, (12,))
        archived = F.cross_entropy(logits, labels)
        self.assertAlmostEqual(replay_cross_entropy(logits, labels, None, 0.0).item(), archived.item(), places=6)
        self.assertAlmostEqual(replay_cross_entropy(logits, labels, torch.ones(12), 0.0).item(), archived.item(),
                               places=5)

    def test_weights_reweight_records(self):
        logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        labels = torch.tensor([0, 0])
        per_record = F.cross_entropy(logits, labels, reduction="none")
        weighted = replay_cross_entropy(logits, labels, torch.tensor([0.0, 1.0]), 0.0)
        self.assertAlmostEqual(weighted.item(), per_record[1].item(), places=6)


@unittest.skipUnless(HAVE_TORCH, "torch/transformers not installed")
class OLoRABranches(unittest.TestCase):
    def test_new_branch_starts_as_identity_and_past_is_frozen(self):
        torch.manual_seed(3)
        lora = LoRALinear(nn.Linear(6, 6), rank=2, alpha=4.0, dropout=0.0)
        with torch.no_grad():
            lora.lora_b.weight.normal_()
        module = MultiLoRALinear(lora).eval()
        inputs = torch.randn(5, 6)
        before = module(inputs)
        self.assertEqual(module.orthogonality().item(), 0.0)
        module.new_task()
        after = module(inputs)
        self.assertTrue(torch.allclose(before, after, atol=1e-6))  # new branch has B = 0
        self.assertFalse(module.past_a[0].requires_grad)
        self.assertGreater(module.orthogonality().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
