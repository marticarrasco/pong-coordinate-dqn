"""One CPU training stream, with exact mid-point recovery on the same stack."""
from __future__ import annotations

import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

from filelock import FileLock
import numpy as np
import torch

from .dqn import Config, Replay, greedy, network, optimize, save_policy
from .env import Pong
from .evaluation import evaluate, summarize
from .storage import (append_event, append_rows, atomic_json, execution, read_json,
                      sha)


def dynamics_hash() -> str:
    root = Path(__file__).parent
    return hashlib.sha256(b"".join((root / name).read_bytes() for name in
                          ("env.py", "training.py", "dqn.py", "evaluation.py"))).hexdigest()


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        streams = np.random.SeedSequence(cfg.seed).spawn(3)
        self.behavior, self.sampling = [np.random.default_rng(s) for s in streams[:2]]
        self.env = Pong(int(streams[2].generate_state(1)[0]))
        self.obs = self.env.reset()
        self.online, self.target = network(), network()
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.replay = Replay(cfg.capacity)
        self.act = greedy(self.online)
        self.step = self.updates = self.wins = self.losses = self.timeouts = 0
        self.loss_sum = 0.0
        self.last_loss = None

    def advance(self) -> None:
        c = self.cfg
        if self.behavior.random() < c.epsilon(self.step):
            action = int(self.behavior.integers(3))
        else:
            action = self.act(self.obs)
        t = self.env.step(action)
        self.replay.add(self.obs, action, t.reward, t.obs, t.terminated)
        self.obs = t.obs
        self.step += 1
        if self.env.done:
            self.wins += int(t.reward > 0)
            self.losses += int(t.reward < 0)
            self.timeouts += int(t.truncated)
            self.obs = self.env.reset()
        if self.step >= c.warmup and self.step % c.update_every == 0:
            batch = self.replay.sample(c.batch, self.sampling, c.variant == "recent")
            estimator = self.online if c.variant == "online" else self.target
            self.last_loss = optimize(self.online, estimator, self.optimizer, batch, c.gamma)
            self.loss_sum += self.last_loss
            self.updates += 1
        if self.step % c.target_every == 0:
            self.target.load_state_dict(self.online.state_dict())

    def stats(self) -> dict:
        return dict(step=self.step, updates=self.updates, epsilon=self.cfg.epsilon(self.step),
                    wins=self.wins, losses=self.losses, timeouts=self.timeouts,
                    last_loss=self.last_loss, mean_loss=self.loss_sum / self.updates
                    if self.updates else None)

    def checkpoint(self, run: Path, meta: dict, elapsed: float) -> None:
        generation = 1 + max((p["generation"] for p in meta["checkpoints"]), default=0)
        dest = run / f"recovery-{generation % 2}.pt"
        temp = dest.with_suffix(".tmp")
        state = dict(schema=1, config=asdict(self.cfg), dynamics=dynamics_hash(),
                     online=self.online.state_dict(), target=self.target.state_dict(),
                     optimizer=self.optimizer.state_dict(), replay=self.replay.data,
                     count=self.replay.count, env=self.env.__dict__, obs=self.obs,
                     behavior=self.behavior.bit_generator.state, sampling=self.sampling.bit_generator.state,
                     python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                     stats=self.stats(), loss_sum=self.loss_sum, elapsed=elapsed)
        torch.save(state, temp)
        entry = dict(path=dest.name, step=self.step, sha256=sha(temp), size=temp.stat().st_size,
                     generation=generation)
        temp.replace(dest)
        meta["checkpoints"] = [entry] + [p for p in meta["checkpoints"] if p["path"] != dest.name][:1]
        atomic_json(run / "manifest.json", meta)

    def restore(self, run: Path, meta: dict) -> float:
        for i, p in enumerate(meta["checkpoints"]):
            path = run / p["path"]
            if path.is_file() and sha(path) == p["sha256"]:
                break
        else:
            raise ValueError("no verified checkpoint")
        # Only locally produced, trusted recovery files support full Python state.
        state = torch.load(path, map_location="cpu", weights_only=False)
        if (state["schema"] != 1 or state["config"] != asdict(self.cfg)
                or state["dynamics"] != dynamics_hash() or state["stats"]["step"] != p["step"]):
            raise ValueError("checkpoint schema, configuration, source or step mismatch")
        meta["checkpoints"] = meta["checkpoints"][i:]
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.replay.data, self.replay.count = state["replay"], state["count"]
        self.env.__dict__.update(state["env"])
        self.obs = state["obs"]
        self.behavior.bit_generator.state = state["behavior"]
        self.sampling.bit_generator.state = state["sampling"]
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        for key in ("step", "updates", "wins", "losses", "timeouts", "last_loss"):
            setattr(self, key, state["stats"][key])
        self.loss_sum = state["loss_sum"]
        return state["elapsed"]


def reconcile(run: Path, step: int) -> None:
    """Archive speculative records and regenerate only the committed prefix."""
    for name in ("evaluation.csv", "metrics.jsonl"):
        path = run / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as stream:
            lines = stream.readlines()
        header = int(name.endswith(".csv"))
        keep = lines[:header]
        for line in lines[header:]:
            try:
                logged_step = int(line.split(",")[0]) if header else json.loads(line)["step"]
            except (ValueError, KeyError):
                break
            if logged_step > step:
                break
            keep.append(line)
        if len(keep) < len(lines):
            (run / f"{name}.{time.time_ns()}.partial").write_bytes(path.read_bytes())
            temp = path.with_suffix(".tmp")
            with temp.open("w", encoding="utf-8", newline="") as f:
                f.writelines(keep)
            temp.replace(path)


def train(run: Path, cfg: Config, resume: bool = False, stop_at: int | None = None) -> None:
    run.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run) + ".lock", timeout=0), execution(run, asdict(cfg), resume) as meta:
        start = time.perf_counter()
        trainer = Trainer(cfg)
        elapsed = trainer.restore(run, meta) if resume else 0.0
        if resume:
            reconcile(run, trainer.step)

        def evaluate_now() -> None:
            rows = evaluate(trainer.act, cfg.eval_seed, cfg.eval_points, trainer.step)
            append_rows(run / "evaluation.csv", rows)
            append_event(run, dict(**trainer.stats(), evaluation=summarize(rows)))

        if not resume:
            evaluate_now()
            trainer.checkpoint(run, meta, time.perf_counter() - start)
        while trainer.step < cfg.steps:
            trainer.advance()
            s = trainer.step
            if s % cfg.eval_every == 0 or s == cfg.steps:
                evaluate_now()
            elif s % min(1000, cfg.checkpoint_every) == 0:
                append_event(run, trainer.stats())
            if s % cfg.checkpoint_every == 0 or s == cfg.steps or s == stop_at:
                trainer.checkpoint(run, meta, elapsed + time.perf_counter() - start)
            if s == stop_at and s < cfg.steps:
                raise KeyboardInterrupt("requested checkpoint boundary")
        with (run / "evaluation.csv").open(newline="", encoding="utf-8") as f:
            final = [r for r in csv.DictReader(f) if int(r["step"]) == cfg.steps]
        if len(final) != cfg.eval_points:
            raise ValueError("incomplete final evaluation")
        save_policy(run / "policy.npz", trainer.online)
        summary = dict(**trainer.stats(), evaluation=summarize(final),
                       runtime_s=elapsed + time.perf_counter() - start,
                       policy_sha256=sha(run / "policy.npz"))
        atomic_json(run / "summary.json", summary)
        print(run, trainer.stats(), flush=True)
