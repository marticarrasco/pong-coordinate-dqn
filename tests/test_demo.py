import unittest

import numpy as np

from pong_rl.demo import Match, frame
from pong_rl.env import Pong


class DemoTests(unittest.TestCase):
    def test_watch_uses_identical_dynamics(self):
        m = Match(lambda _: 2, "watch", 77)
        e = Pong(77)
        e.reset()
        while not e.done:
            t = e.step(2)
            before = m.obs.copy()
            self.assertEqual(frame(m, "test").size, (760, 488))
            np.testing.assert_array_equal(m.obs, before)
            m.tick()
            np.testing.assert_array_equal(m.obs, t.obs)
        self.assertEqual(m.score[t.reward], 1)
        for _ in range(18):
            m.tick()
        self.assertEqual(m.env.steps, 0)
        self.assertFalse(m.env.done)

    def test_human_input_and_pause(self):
        m = Match(lambda _: 1, "play", 5)
        m.tick(0)
        self.assertLess(m.obs[5], 0.5)
        before = m.obs.copy()
        m.paused = True
        m.tick(2)
        np.testing.assert_array_equal(m.obs, before)
        m.paused = False
        m.tick(2)
        self.assertAlmostEqual(m.obs[5], 0.5)
