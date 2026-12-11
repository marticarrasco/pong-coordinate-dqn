"""Check a training repetition and its held-out point records against a reference."""
import argparse
from pathlib import Path

import numpy as np

from pong_rl.storage import read_json, sha


def verify(reference: Path, repetition: Path) -> None:
    for side in (reference, repetition):
        for run in (side, side.with_name(side.name + "-test")):
            if read_json(run / "manifest.json")["status"] != "completed":
                raise ValueError(f"{run}: run incomplete")
        if sha(side / "policy.npz") != read_json(side / "summary.json")["policy_sha256"]:
            raise ValueError(f"{side}: policy digest mismatch")
    with np.load(reference / "policy.npz") as a, np.load(repetition / "policy.npz") as b:
        if set(a.files) != set(b.files):
            raise ValueError("model parameter names differ")
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
        print(sum(a[key].size for key in a.files), "parameter values matched exactly")
    for ending, filename in [("", "config.yaml"), ("", "metrics.jsonl"),
                             ("", "evaluation.csv"), ("-test", "evaluation.csv")]:
        original = reference.with_name(reference.name + ending) / filename
        repeated = repetition.with_name(repetition.name + ending) / filename
        if original.read_text(encoding="utf-8") != repeated.read_text(encoding="utf-8"):
            raise ValueError(f"{repeated}: record mismatch")
        print(original, "matched", sha(original))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("repetition", type=Path)
    args = parser.parse_args()
    verify(args.reference, args.repetition)
