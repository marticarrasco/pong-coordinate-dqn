import itertools
import unittest

import numpy as np

from pong_rl.env import DX, HALF, Pong
from pong_rl.viability import Impact, decide, next_left_impact, viable_actions


def exhaustive(obs, steps):
    """Independent oracle: execute every whole action string in the original simulator."""
    choices = set()
    for seq in itertools.product(range(3), repeat=steps):
        env = Pong(0)
        env.state = obs.copy()
        env.done = False
        for action in seq:
            t = env.step(action)
            if t.terminated or t.obs[2] > 0:
                break
        if env.steps != steps:
            raise AssertionError("incorrect predicted time of contact")
        if t.obs[2] > 0:
            choices.add(seq[0])
    return tuple(sorted(choices))


class ViabilityTests(unittest.TestCase):
    def test_mask_matches_full_enumeration(self):
        rng = np.random.default_rng(907)
        for ticks in range(1, 6):
            for _ in range(16):
                obs = np.array([(ticks - rng.uniform(.03, .97)) * DX, rng.uniform(),
                                -1, rng.uniform(-1, 1), rng.uniform(HALF, 1-HALF), .5],
                               dtype=np.float32)
                impact = next_left_impact(obs)
                self.assertEqual(impact.ticks, ticks)
                self.assertEqual(viable_actions(float(obs[4]), impact), exhaustive(obs, ticks))

    def test_grazing_and_float32_plane(self):
        for y, p in ((0, HALF), (1, 1-HALF), (.999, .8), (.001, .2)):
            for x in (DX/2, float(np.nextafter(np.float32(DX), np.float32(0))),
                      float(np.nextafter(np.float32(DX), np.float32(1)))):
                obs = np.array([x, y, -1, 0, p, .5], dtype=np.float32)
                impact = next_left_impact(obs)
                self.assertEqual(viable_actions(float(obs[4]), impact), exhaustive(obs, impact.ticks))

    def test_guaranteed_envelope_and_shortfall(self):
        for p in (float(np.float32(HALF)), float(np.float32(1-HALF))):
            for height in (0, 0.5, 1):
                self.assertTrue(viable_actions(p, Impact(10, height)))
        self.assertFalse(viable_actions(HALF, Impact(9, 1)))
        self.assertIsNone(next_left_impact(np.array([.5,.5,1,1,.5,.5],np.float32)))

    def test_all_horizons_against_reachable_position_sets(self):
        # Deduplicate equal float32 centres between ticks; keep the unrounded
        # final move, as in the actual contact test. No interval approximation.
        for start in (float(np.float32(.14)), .5, float(np.float32(.86))):
            for first in range(3):
                positions = {start}
                for n in range(1, 20):
                    actions = (first,) if n == 1 else range(3)
                    centres = {min(1-HALF, max(HALF, p+.075*(a-1)))
                               for p in positions for a in actions}
                    for height in (0., .0001, .14, .3, .5, .77, .9999, 1.):
                        possible = any(abs((height-p)/HALF) <= 1 for p in centres)
                        self.assertEqual(first in viable_actions(start, Impact(n, height)), possible)
                    positions = {float(np.float32(p)) for p in centres}

    def test_action_preservation_and_order(self):
        values = np.array([3., 1., 1.])
        self.assertEqual(decide(values, (1, 2)), 1)
        self.assertEqual(decide(values, (0, 2)), 0)
        self.assertEqual(decide(values, ()), 0)
