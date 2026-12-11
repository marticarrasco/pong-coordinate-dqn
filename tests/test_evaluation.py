import unittest

from pong_rl.evaluation import evaluate, summarize


class EvaluationTests(unittest.TestCase):
    def test_repeatable(self):
        for policy in ("reactive", "random"):
            rows = evaluate(policy, 800, 12)
            self.assertEqual(rows, evaluate(policy, 800, 12))
            s = summarize(rows)
            self.assertEqual(s["points"], s["wins"] + s["losses"] + s["timeouts"])
            self.assertEqual(s["matches"], 1)

    def test_draw_and_timeout_accounting(self):
        rows = [dict(reward=r, timeout=int(r == 0), ticks=10) for r in [1, -1, 0, 0, 0] * 2]
        s = summarize(rows)
        self.assertEqual((s["point_win"], s["timeouts"], s["match_draws"], s["match_win"]),
                         (0.2, 6, 1, 0.0))
