"""Check both local recovery generations and the final policy for each frozen run."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from pong_rl.dqn import Config, load_policy
from pong_rl.storage import read_json, sha
from pong_rl.training import Trainer, dynamics_hash


def audit(protocol: Path, root: Path) -> None:
    p = read_json(protocol)
    for variant in p["variants"]:
        for seed in p["seeds"]:
            path = root / f"{p['name']}-{variant}-{seed}"
            cfg = Config(**read_json(path / "config.yaml"))
            meta = read_json(path / "manifest.json")
            records = meta["checkpoints"]
            if len(records) != 2 or records[0]["step"] != cfg.steps:
                raise ValueError(f"{path}: missing final generations")
            for item in records:
                file = path / item["path"]
                if item["size"] != file.stat().st_size or sha(file) != item["sha256"]:
                    raise ValueError(f"{file}: integrity check failed")
            t = Trainer(cfg)
            t.restore(path, meta)
            if t.step != cfg.steps or t.replay.count != t.step or not np.array_equal(t.env.state, t.obs):
                raise ValueError(f"{path}: inconsistent interaction boundary")
            model = load_policy(path / "policy.npz")
            for key, tensor in model.state_dict().items():
                torch.testing.assert_close(tensor, t.online.state_dict()[key], atol=0, rtol=0)
            print(path.name, t.step, "verified", flush=True)
    print("Training source SHA-256", dynamics_hash())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--root", type=Path, default=Path("results/runs"))
    args = parser.parse_args()
    audit(args.protocol, args.root)
