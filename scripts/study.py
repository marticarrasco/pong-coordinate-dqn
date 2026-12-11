"""Run or continue a frozen sequential matrix from the repository root."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import time_ns

from filelock import FileLock

from pong_rl.dqn import Config
from pong_rl.evaluation import baseline
from pong_rl.storage import atomic_json, now, read_json, sha
from pong_rl.training import train


def completed(path: Path, expected: dict) -> bool:
    if not path.exists():
        return False
    if read_json(path / "config.yaml") != expected:
        raise ValueError(f"{path}: existing configuration differs")
    if read_json(path / "manifest.json")["status"] != "completed":
        return False
    summary = read_json(path / "summary.json")
    if "steps" in expected and (summary["step"] != expected["steps"] or
                                sha(path / "policy.npz") != summary["policy_sha256"]):
        raise ValueError(f"{path}: final policy or budget mismatch")
    return True


def run_matrix(protocol: Path, root: Path) -> None:
    p = read_json(protocol)
    root.mkdir(exist_ok=True, parents=True)
    name = p["name"]
    with FileLock(root / f"{name}-matrix.lock", timeout=0):
        _run_locked(p, root, name)


def _run_locked(p: dict, root: Path, name: str) -> None:
    journal = root / f"{name}-ledger.json"
    ledger = read_json(journal) if journal.exists() else {}
    ids = [f"{name}-{v}-{s}" for v in p["variants"] for s in p["seeds"]]
    if "test_seed" in p:
        ids += [k + "-test" for k in ids] + [f"{name}-{b}-test" for b in ("random", "reactive")]
    for run_id in ids:
        ledger.setdefault(run_id, {"status": "planned"})
    atomic_json(journal, ledger)

    def record(run_id: str, status: str) -> None:
        if ledger[run_id]["status"] == status:
            return
        ledger[run_id].update(status=status, time=now())
        atomic_json(journal, ledger)
        print(now(), run_id, status, flush=True)

    def archive_partial(path: Path) -> None:
        # Keep the entire earlier attempt, including its original failure manifest.
        archive = root / "attempts" / f"{path.name}-{time_ns()}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        path.rename(archive)
        ledger[path.name].setdefault("earlier_attempts", []).append(archive.relative_to(root).as_posix())
        atomic_json(journal, ledger)

    def test(label: str, controller: str) -> None:
        key = f"{label}-test"
        path = root / key
        expected = dict(policy=controller, seed=p["test_seed"], points=p["test_points"])
        if controller not in ("random", "reactive"):
            expected["policy_sha256"] = sha(Path(controller))
        if not completed(path, expected):
            if path.exists():
                archive_partial(path)
            record(key, "running")
            try:
                baseline(path, controller, p["test_seed"], p["test_points"])
            except BaseException:
                record(key, "failed/interrupted")
                raise
        record(key, "completed")

    for variant in p["variants"]:
        for seed in p["seeds"]:
            label = f"{name}-{variant}-{seed}"
            path = root / label
            cfg = Config(**p["training"], variant=variant, seed=seed)
            if not completed(path, asdict(cfg)):
                if path.exists() and not read_json(path / "manifest.json")["checkpoints"]:
                    archive_partial(path)
                record(label, "running")
                try:
                    train(path, cfg, resume=path.exists())
                except BaseException:
                    record(label, "failed/interrupted")
                    raise
            record(label, "completed")
    if "test_seed" in p:
        for variant in p["variants"]:
            for seed in p["seeds"]:
                label = f"{name}-{variant}-{seed}"
                test(label, (root / label / "policy.npz").as_posix())
        for b in ("random", "reactive"):
            test(f"{name}-{b}", b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--root", type=Path, default=Path("results/runs"))
    args = parser.parse_args()
    run_matrix(args.protocol, args.root)
