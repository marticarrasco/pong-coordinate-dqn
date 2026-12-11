from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from pong_rl.dqn import Config, Replay, greedy, load_policy, network, targets
from pong_rl.storage import read_json, sha
from pong_rl.training import Trainer, train


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(steps=48, capacity=32, batch=4, warmup=8, target_every=16,
                          checkpoint_every=16, eval_every=24, eval_points=2, seed=3)

    def test_terminal_and_external_cutoff(self):
        layer = torch.nn.Linear(6, 3)
        layer.weight.data.zero_()
        layer.bias.data[:] = torch.tensor([1, 2, 3])
        y = targets(torch.tensor([-1., 0.]), torch.tensor([1., 0.]), torch.zeros(2, 6), layer, 0.5)
        torch.testing.assert_close(y, torch.tensor([-1., 1.5]))
        self.assertFalse(y.requires_grad)

    def test_replay_wrap_and_recent(self):
        r = Replay(4)
        for i in range(7):
            r.add(np.full(6, i), 0, 0, np.zeros(6), False)
        rng = np.random.default_rng(42)
        self.assertEqual(set(r.sample(4, rng, False)[:, 0].tolist()), {3, 4, 5, 6})
        self.assertEqual(r.sample(2, rng, True)[:, 0].tolist(), [5, 6])

    def test_model_and_target_cadence(self):
        t = Trainer(self.cfg)
        self.assertEqual(sum(p.numel() for p in t.online.parameters()), 4803)
        self.assertEqual(t.online(torch.zeros(5, 6)).shape, (5, 3))
        initial = [p.clone() for p in t.target.parameters()]
        for _ in range(12):
            t.advance()
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(initial, t.target.parameters())))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(initial, t.online.parameters())))
        for _ in range(4):
            t.advance()
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(t.target.parameters(), t.online.parameters())))
        self.assertEqual(self.cfg.epsilon(0), 1)
        self.assertAlmostEqual(self.cfg.epsilon(self.cfg.decay), self.cfg.final_eps)

    def test_split_recovery_and_fallback(self):
        with TemporaryDirectory() as tmp:
            full, split = Path(tmp) / "full", Path(tmp) / "split"
            train(full, self.cfg)
            with self.assertRaises(KeyboardInterrupt):
                train(split, self.cfg, stop_at=31)
            with self.assertRaises(ValueError):
                train(split, replace(self.cfg, gamma=0.1), resume=True)
            cp = read_json(split / "manifest.json")["checkpoints"][0]
            self.assertEqual(cp["sha256"], sha(split / cp["path"]))
            (split / cp["path"]).write_bytes(b"simulated corruption")
            train(split, self.cfg, resume=True)
            for artifact in ("metrics.jsonl", "evaluation.csv"):
                self.assertEqual((full / artifact).read_bytes(), (split / artifact).read_bytes())
            with np.load(full / "policy.npz") as a, np.load(split / "policy.npz") as b:
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
            self.assertIn(greedy(load_policy(split / "policy.npz"))(np.zeros(6, np.float32)), range(3))
            with self.assertRaises(FileExistsError):
                train(full, self.cfg)
            with self.assertRaises(ValueError):
                train(split, self.cfg, resume=True)
