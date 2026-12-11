from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time

import numpy as np

from .env import Observation, Pong, track
from .storage import append_event, append_rows, atomic_json, execution, sha

Policy = Callable[[Observation], int]


def evaluate(policy: Policy | str, first_seed: int, points: int, step: int = 0) -> list[dict]:
    if points < 1:
        raise ValueError("points must be positive")
    rows = []
    for seed in range(first_seed, first_seed + points):
        env = Pong(seed)
        obs = env.reset()
        rng = np.random.default_rng([seed, 8191])
        while not env.done:
            if policy == "random":
                action = int(rng.integers(3))
            elif policy == "reactive":
                action = track(float(obs[1]), float(obs[4]))
            elif callable(policy):
                action = policy(obs)
            else:
                raise ValueError("unknown policy")
            t = env.step(action)
            obs = t.obs
        rows.append(dict(step=step, seed=seed, ticks=env.steps, reward=t.reward,
                         timeout=int(t.truncated)))
    return rows


def summarize(rows: list[dict]) -> dict:
    rewards = np.array([int(r["reward"]) for r in rows])
    n = len(rows)
    wins = int(sum(rewards == 1))
    matches = rewards[:n // 10 * 10].reshape(-1, 10).sum(axis=1)
    return dict(points=n, wins=wins, losses=int(sum(rewards == -1)),
                timeouts=sum(int(r["timeout"]) for r in rows), point_win=wins / n,
                mean_reward=float(rewards.mean()), ticks=sum(int(r["ticks"]) for r in rows),
                matches=len(matches), match_wins=int(sum(matches > 0)),
                match_draws=int(sum(matches == 0)), match_losses=int(sum(matches < 0)),
                match_win=float(np.mean(matches > 0)) if len(matches) else None)


def baseline(run: Path, policy: str, seed: int, points: int) -> None:
    config = dict(policy=policy, seed=seed, points=points)
    controller = policy
    if policy not in ("random", "reactive"):
        from .dqn import greedy, load_policy
        import torch
        torch.set_num_threads(1)
        config["policy_sha256"] = sha(Path(policy))
        controller = greedy(load_policy(Path(policy)))
    with execution(run, config):
        start = time.perf_counter()
        rows = evaluate(controller, seed, points)
        result = summarize(rows)
        result["runtime_s"] = time.perf_counter() - start
        append_rows(run / "evaluation.csv", rows)
        append_event(run, result)
        atomic_json(run / "summary.json", result)
        print(run, result)
