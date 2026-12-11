from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from pong_rl.dqn import Config, optimize
from pong_rl.env import Pong
from pong_rl.training import Trainer


class NumericsTests(unittest.TestCase):
    def test_exact_paddle_edge_and_wall_hit(self):
        env = Pong()
        env.reset()
        env.state[:] = [0.01, 0, -1, 0, 0.15, 0.5]
        t = env.step(0)  # Clamps the paddle centre to exactly its half-height.
        self.assertEqual((t.reward, t.obs[2]), (0, 1))
        self.assertGreater(t.obs[3], 0)
        self.assertGreater(t.obs[1], 0)

    def test_huber_semigradient_matches_piecewise_formula(self):
        model = torch.nn.Linear(6, 3)
        model.weight.data.zero_()
        model.bias.data[:] = torch.tensor([2., 0.25, -2.])
        # Each chosen action has a single observation. Terminal y is zero.
        batch = torch.zeros(3, 15)
        batch[:, 0] = 1
        batch[:, 6] = torch.arange(3)
        batch[:, 8] = 1
        rate = 0.03
        optimizer = torch.optim.SGD(model.parameters(), lr=rate)
        initial = model.bias.detach().clone()
        loss = optimize(model, model, optimizer, batch, 0.99)
        expected = torch.tensor([1., 0.25, -1.]) / 3
        torch.testing.assert_close(model.bias, initial - rate * expected)
        torch.testing.assert_close(model.weight[:, 0], -rate * expected)
        self.assertAlmostEqual(loss, (1.5 + 0.25**2 / 2 + 1.5) / 3, places=6)

    def test_exact_latest_midpoint_restore(self):
        cfg = Config(seed=79, steps=67, batch=4, warmup=8, capacity=16, target_every=12)
        original = Trainer(cfg)
        for _ in range(27):
            original.advance()
        with TemporaryDirectory() as tmp:
            meta = {"checkpoints": []}
            original.checkpoint(Path(tmp), meta, 1.25)
            restored = Trainer(cfg)
            self.assertEqual(restored.restore(Path(tmp), meta), 1.25)
            self.assertEqual(original.env.steps, restored.env.steps)
            for _ in range(40):
                original.advance()
                restored.advance()
                self.assertEqual(original.stats(), restored.stats())
                np.testing.assert_array_equal(original.obs, restored.obs)
            np.testing.assert_array_equal(original.replay.data, restored.replay.data)
            for a, b in zip(original.online.parameters(), restored.online.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            for a, b in zip(original.target.parameters(), restored.target.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertEqual(replace(cfg, variant="fixed").epsilon(0), 0.2)
