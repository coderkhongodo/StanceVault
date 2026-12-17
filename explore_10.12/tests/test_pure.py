"""Standard-library unit tests for the dependency-free modules.

Run from the repository root:  python3 -m unittest discover -s explore_10.12/tests -v
"""
from __future__ import annotations

import json
import math
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sv1012 import allocation, noise, orders, stats, yamlio  # noqa: E402
from sv1012.paths import DATA_ROOT  # noqa: E402


class StatsTest(unittest.TestCase):
    def test_sign_flip_all_positive(self):
        # Only the all-plus and all-minus assignments reach |mean| -> 2/2^9.
        self.assertAlmostEqual(stats.sign_flip_p([1.0] * 9), 2 / 512)

    def test_paired_matches_archived_replay_contrast(self):
        # ER -> StanceVault ConDoc F1 cells from results/supplementary/paired_cells.csv
        # are checked in analysis; here a hand example of the t interval.
        result = stats.paired([1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertAlmostEqual(result["mean"], 5.0)
        half = 2.306004135 * result["sd"] / 3
        self.assertAlmostEqual(result["ci_low"], 5 - half, places=6)

    def test_holm_planned_family(self):
        self.assertEqual(stats.holm([0.01, 0.04]), [0.02, 0.04])
        self.assertEqual(stats.holm([0.01], planned=3), [0.03])
        self.assertEqual(stats.holm([0.5, 0.5], planned=4), [1.0, 1.0])


class AllocationTest(unittest.TestCase):
    def test_largest_remainder_sum_and_caps(self):
        quotas = allocation.largest_remainder([1, 1, 1], 10, [2, 10, 10])
        self.assertEqual(sum(quotas), 10)
        self.assertLessEqual(quotas[0], 2)

    def test_proportional_follows_prior(self):
        labels = [2] * 600 + [0] * 200 + [1] * 200
        chosen = allocation.proportional_indices(labels, 64, seed=3)
        counts = Counter(labels[i] for i in chosen)
        self.assertEqual(len(chosen), 64)
        self.assertEqual(len(set(chosen)), 64)
        self.assertIn(counts[2], (38, 39))
        self.assertEqual(chosen, allocation.proportional_indices(labels, 64, seed=3))

    def test_balanced_eviction_keeps_balance(self):
        labels = [0] * 30 + [1] * 20 + [2] * 14
        kept = allocation.keep_after_eviction(labels, 30, "balanced", seed=1)
        counts = Counter(labels[i] for i in kept)
        self.assertEqual(len(kept), 30)
        self.assertEqual(sorted(counts.values()), [10, 10, 10])

    def test_eviction_rules_are_subsets(self):
        labels = [random.Random(4).randrange(3) for _ in range(50)]
        for rule in ("balanced", "random", "proportional"):
            kept = allocation.keep_after_eviction(labels, 17, rule, seed=9)
            self.assertEqual(len(kept), 17)
            self.assertTrue(set(kept) <= set(range(50)))

    def test_water_fill_invariants(self):
        rng = random.Random(0)
        for _ in range(500):
            k = rng.randint(1, 10)
            weights = [rng.random() * 3 for _ in range(k)]
            caps = [rng.randint(0, 200) for _ in range(k)]
            total = rng.randint(0, 900)
            minimum = rng.randint(0, 10)
            result = allocation.water_fill(weights, caps, total, minimum)
            self.assertEqual(sum(result), min(total, sum(caps)))
            for value, cap in zip(result, caps):
                self.assertGreaterEqual(value, 0)
                self.assertLessEqual(value, cap)

    def test_water_fill_equal_weights_reduce_to_quota(self):
        # Growing capacity 64*t with equal weights and 64 stored per old target.
        self.assertEqual(allocation.water_fill([1, 1, 1], [64, 64, 2000], 192), [64, 64, 64])

    def test_water_fill_redistributes_capped_share(self):
        # The old target cannot grow beyond its 64 stored records.
        self.assertEqual(allocation.water_fill([3, 1], [64, 2000], 128), [64, 64])
        self.assertEqual(allocation.water_fill([1, 3], [64, 2000], 128), [32, 96])

    def test_adaptive_weights(self):
        self.assertEqual(allocation.adaptive_weights([0.3] * 3, [0.0] * 3, [0.1] * 3), [1.0] * 3)
        weights = allocation.adaptive_weights([0.5, 0.1], [0.2, 0.0], [0.0, 0.0])
        self.assertGreater(weights[0], weights[1])
        self.assertAlmostEqual(sum(weights) / 2, 1.0)

    def test_class_imbalance(self):
        self.assertAlmostEqual(allocation.class_imbalance([10, 10, 10]), 0.0)
        self.assertGreater(allocation.class_imbalance([90, 5, 5]), 0.5)


class NoiseTest(unittest.TestCase):
    def test_label_noise_rate_and_flip(self):
        labels = [i % 3 for i in range(1000)]
        plan = noise.symmetric_label_noise(labels, 0.2, seed=5)
        self.assertEqual(len(plan), 200)
        self.assertTrue(all(labels[i] != new for i, new in plan.items()))
        self.assertEqual(plan, noise.symmetric_label_noise(labels, 0.2, seed=5))

    def test_teacher_corruption_moves_argmax(self):
        labels = [0, 1, 2, 0]
        plan = noise.teacher_corruption(labels, 1.0, seed=1)
        logits = [[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 1.0, 5.0], [0.5, 0.1, 0.2]]
        for position, wrong in plan.items():
            swapped = noise.swap_top_to(logits[position], wrong)
            self.assertEqual(max(range(3), key=swapped.__getitem__), wrong)
            self.assertNotEqual(wrong, labels[position])
            self.assertEqual(sorted(swapped), sorted(logits[position]))


class YamlTest(unittest.TestCase):
    def test_float_keeps_dot(self):
        text = yamlio.dump({"training": {"learning_rate": 2e-05, "x": 0.0001, "flag": True},
                            "_base_": "../a.yaml", "list": [1, "s"]})
        self.assertIn("learning_rate: 2.0e-05", text)
        self.assertIn("x: 0.0001", text)
        self.assertIn('_base_: "../a.yaml"', text)


@unittest.skipUnless((DATA_ROOT / "s1" / "doc").is_dir(), "Benchmark data not present")
class OrdersTest(unittest.TestCase):
    def test_generate_and_resolve(self):
        payload = orders.generate(DATA_ROOT, count=4, seed=7)
        self.assertEqual(payload, orders.generate(DATA_ROOT, count=4, seed=7))
        benchmark = {corpus: {tuple(order) for order in orders.benchmark_orders(DATA_ROOT, corpus).values()}
                     for corpus in ("doc", "x")}
        for name in ("r01", "r02", "r03", "r04"):
            for corpus in ("doc", "x"):
                sequence = tuple(target for _, target in payload["orders"][name][corpus])
                self.assertNotIn(sequence, benchmark[corpus])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "orders.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            tasks = orders.resolve(DATA_ROOT, path, "r01", "x")
            self.assertEqual(len(tasks), 10)
            mixed = orders.resolve(DATA_ROOT, path, "mx2d", "mix")
            self.assertEqual(len(mixed), 18)
            self.assertEqual(mixed[0]["source_corpus"], "x")
            self.assertTrue(all(Path(task["train"]).is_file() for task in mixed))


if __name__ == "__main__":
    unittest.main()
