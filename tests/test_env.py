import unittest

import numpy as np

from pong_rl.env import DX, HALF, Pong, reflect, screen_positions, track


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.env = Pong(12)
        self.env.reset()

    def state(self, values):
        self.env.state = np.array(values, np.float32)

    def test_scoring_and_finished_guard(self):
        for x, vx, reward in [(0.01, -1, -1), (0.99, 1, 1)]:
            self.env.reset()
            self.state([x, 0.05, vx, 0, 0.5, 0.5])
            t = self.env.step(1)
            self.assertEqual((t.reward, t.terminated, t.truncated), (reward, True, False))
            with self.assertRaises(RuntimeError):
                self.env.step(1)

    def test_swept_paddle_contact(self):
        # Inside at contact, outside at projected end of an unreflected step.
        self.state([0.01, 0.61, -1, 1, 0.5, 0.5])
        t = self.env.step(1)
        self.assertEqual(t.reward, 0)
        self.assertEqual(t.obs[2], 1)
        self.assertAlmostEqual(t.obs[0], DX - 0.01)
        self.assertGreater(t.obs[3], 0)

    def test_wall_before_paddle(self):
        self.state([0.04, 0.01, -1, -1, HALF, 0.5])
        t = self.env.step(1)
        self.assertEqual(t.obs[2], 1)
        self.assertEqual(t.reward, 0)
        self.assertGreaterEqual(t.obs[1], 0)
        self.assertEqual(reflect(1, 0.5), (1, -0.5))

    def test_truncation_and_precedence(self):
        e = Pong(max_steps=1)
        before = e.reset()
        t = e.step(1)
        self.assertEqual((t.terminated, t.truncated, t.reward), (False, True, 0))
        self.assertFalse(np.array_equal(before, t.obs))
        e.reset()
        e.state[:] = [0.99, 0, 1, 0, 0.5, 0.5]
        self.assertFalse(e.step(1).truncated)

    def test_bounds_actions(self):
        for a in [-1, 3, True, 1.5]:
            with self.assertRaises((ValueError, TypeError)):
                self.env.step(a)
        for action, start, bound in [(0, 0.15, HALF), (2, 0.85, 1 - HALF)]:
            self.env.reset()
            self.env.state[4] = start
            self.assertAlmostEqual(self.env.step(action).obs[4], bound)

    def test_seeded_policies_and_projection_parity(self):
        rng = np.random.default_rng(42)
        for seed in range(20):
            other = Pong()
            obs = self.env.reset(seed)
            np.testing.assert_array_equal(obs, other.reset(seed))
            while not self.env.done:
                screen_positions(obs, 600, 400)
                a = int(rng.integers(3)) if seed % 2 else track(obs[1], obs[4])
                t = self.env.step(a)
                np.testing.assert_array_equal(t.obs, other.step(a).obs)
                self.assertTrue(np.all((t.obs[[0, 1, 4, 5]] >= 0) & (t.obs[[0, 1, 4, 5]] <= 1)))
                obs = t.obs
            self.assertIn(t.reward, (-1, 0, 1))
