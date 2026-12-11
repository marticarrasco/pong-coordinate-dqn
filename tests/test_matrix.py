import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import study
from pong_rl.storage import execution, read_json


class MatrixRecoveryTests(unittest.TestCase):
    def test_interrupted_evaluation_retained_then_repeated(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            root = path / "runs"
            protocol = path / "protocol.json"
            protocol.write_text(json.dumps(dict(name="check", variants=[], seeds=[], training={},
                                               test_seed=800, test_points=10)))

            def interrupt(run, policy, seed, points):
                with execution(run, dict(policy=policy, seed=seed, points=points)):
                    raise KeyboardInterrupt("simulated stop")

            with patch.object(study, "baseline", side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    study.run_matrix(protocol, root)
            study.run_matrix(protocol, root)
            entry = read_json(root / "check-ledger.json")["check-random-test"]
            self.assertEqual(entry["status"], "completed")
            old = root / entry["earlier_attempts"][0]
            self.assertEqual(read_json(old / "manifest.json")["status"], "interrupted")
            self.assertTrue((old / "stderr.log").is_file())
            before = (root / "check-ledger.json").read_bytes()
            study.run_matrix(protocol, root)
            self.assertEqual((root / "check-ledger.json").read_bytes(), before)
