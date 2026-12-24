"""Flow matching training draws, including the legacy RNG contract."""
import math
from pathlib import Path
import unittest

import torch
import yaml

from optimizations.timestep_sampling import TrainingSigmaSampler


CONFIG = Path(__file__).resolve().parents[1] / "configs/stage_1_5b_qwen35_9b_tar.yaml"


class TimestepSamplingTest(unittest.TestCase):
    def test_default_yaml_and_legacy_rng(self):
        scheduler = yaml.safe_load(CONFIG.read_text())["scheduler"]
        self.assertEqual(scheduler["timestep_sampling"], "logit_normal")
        self.assertIs(scheduler["dynamic_shift"], False)
        self.assertEqual(scheduler["validation_shift"], 3.0)
        x = torch.empty(17, 4, 1, 8, 8, dtype=torch.bfloat16)
        torch.manual_seed(21)
        expected = torch.sigmoid(torch.randn(len(x)) * 1.5 + math.log(3.0))
        noise = torch.randn_like(x)
        torch.manual_seed(21)
        self.assertTrue(torch.equal(TrainingSigmaSampler(scheduler)(x, (1, 1, 1)), expected))
        self.assertTrue(torch.equal(torch.randn_like(x), noise))

        for config in (dict(scheduler, timestep_sampling="uniform"), {"shift": 3}):
            sampler = TrainingSigmaSampler(config)
            x = torch.empty(17, 4, 1, 8, 8, dtype=torch.bfloat16)
            torch.manual_seed(21)
            u = torch.rand(len(x))
            expected = u * 3.0 / (1 + 2.0 * u)
            noise = torch.randn_like(x)
            torch.manual_seed(21)
            self.assertTrue(torch.equal(sampler(x, (1, 1, 1)), expected))
            self.assertTrue(torch.equal(torch.randn_like(x), noise))

    def test_token_count_and_aspect_ratio(self):
        sampler = TrainingSigmaSampler(dict(shift=2.5, dynamic_shift=True))
        for h, w in [(16, 16), (24, 32), (32, 32), (64, 64), (45, 80),
                     (80, 80), (68, 120), (80, 142), (128, 128)]:
            expected = 2.5 * (h * w / 1024) ** 0.25
            self.assertAlmostEqual(sampler.effective_shift((1, 48, 1, h, w), (1, 1, 1)), expected)
            self.assertAlmostEqual(sampler.effective_shift((4, 4, 1, w*2, h*2), (1, 2, 2)), expected)
        with self.assertRaises(ValueError):
            sampler.effective_shift((4, 48, 1, 45, 80), (1, 2, 2))

    def test_independent_switches_and_single_shift(self):
        x = torch.empty(64, 1, 1, 16, 32)
        for mode in ("uniform", "logit_normal"):
            for dynamic in (False, True):
                sampler = TrainingSigmaSampler(dict(timestep_sampling=mode, shift=2.5,
                    logit_std=1.5, dynamic_shift=dynamic, shift_reference_tokens=128,
                    shift_exponent=0.5, validation_shift=7))
                shift = 5.0 if dynamic else 2.5
                torch.manual_seed(113)
                z = torch.randn(len(x)) * 1.5 if mode == "logit_normal" else torch.logit(torch.rand(len(x)))
                expected = torch.sigmoid(z + math.log(shift))
                torch.manual_seed(113)
                torch.testing.assert_close(sampler(x, (1, 1, 1)), expected, atol=2e-7, rtol=0)

    def test_distribution(self):
        sampler = TrainingSigmaSampler(dict(timestep_sampling="logit_normal", shift=2.5,
                                            logit_std=1.5, dynamic_shift=True))
        torch.manual_seed(54)
        # A broadcast view avoids allocating an entire batch of latents.
        x = torch.empty(1).expand(200000, 48, 1, 32, 32)
        sigma = sampler(x, (1, 1, 1))
        self.assertEqual(sigma.shape, (len(x),))
        self.assertTrue(((sigma > 0) & (sigma < 1)).all())
        self.assertAlmostEqual((sigma < .3).float().mean().item(), .11985, delta=.004)
        self.assertAlmostEqual((sigma >= .7).float().mean().item(), .51834, delta=.004)

    def test_invalid_config(self):
        for name, value in [("shift", 0), ("shift", True), ("shift", float("inf")),
                            ("timestep_sampling", "typo"), ("logit_std", float("nan")),
                            ("logit_std", -1), ("dynamic_shift", "false"),
                            ("shift_reference_tokens", 0), ("shift_reference_tokens", 12.5),
                            ("shift_exponent", -0.5)]:
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                TrainingSigmaSampler({"shift": 3, name: value})
