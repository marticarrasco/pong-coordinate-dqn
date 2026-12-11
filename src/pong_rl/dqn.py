from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .env import Observation
from .evaluation import Policy


@dataclass(frozen=True)
class Config:
    seed: int = 1
    steps: int = 30000
    capacity: int = 20000
    batch: int = 64
    warmup: int = 512
    update_every: int = 4
    target_every: int = 250
    gamma: float = 0.99
    lr: float = 0.001
    decay: int = 16000
    final_eps: float = 0.05
    variant: str = "vanilla"
    checkpoint_every: int = 5000
    eval_every: int = 5000
    eval_seed: int = 2000
    eval_points: int = 30

    def __post_init__(self):
        if not (1 <= self.batch <= self.warmup <= self.capacity):
            raise ValueError("require batch <= warmup <= capacity")
        if min(self.steps, self.update_every, self.target_every, self.decay,
               self.checkpoint_every, self.eval_every, self.eval_points) < 1:
            raise ValueError("budgets and intervals must be positive")
        if not (0 <= self.gamma < 1 and 0 <= self.final_eps <= 1 and self.lr > 0):
            raise ValueError("invalid learning parameters")
        if self.variant not in {"vanilla", "online", "recent", "fixed"}:
            raise ValueError("unknown variant")

    def epsilon(self, step: int) -> float:
        if self.variant == "fixed":
            return 0.2
        return 1 - (1 - self.final_eps) * min(step / self.decay, 1)


def network() -> nn.Sequential:
    return nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 64),
                         nn.ReLU(), nn.Linear(64, 3))


def greedy(model: nn.Module) -> Policy:
    @torch.no_grad()
    def act(obs: Observation) -> int:
        return int(model(torch.from_numpy(obs)).argmax())
    return act


def save_policy(path: Path, model: nn.Module) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    temp.replace(path)


def load_policy(path: Path) -> nn.Module:
    model = network()
    with np.load(path, allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
    return model.eval()


class Replay:
    def __init__(self, capacity: int):
        # Zero initialization keeps unused slots reproducible in snapshots.
        self.data = np.zeros((capacity, 15), dtype=np.float32)
        self.count = 0

    def add(self, obs: Observation, action: int, reward: int, nxt: Observation, terminal: bool):
        row = self.data[self.count % len(self.data)]
        row[:6], row[6:9], row[9:] = obs, (action, reward, terminal), nxt
        self.count += 1

    def sample(self, size: int, rng: np.random.Generator, recent: bool) -> torch.Tensor:
        length = min(self.count, len(self.data))
        if not 1 <= size <= length:
            raise ValueError("invalid minibatch size")
        if recent:
            idx = np.arange(self.count - size, self.count) % len(self.data)
        else:
            idx = rng.choice(length, size=size, replace=False)
        return torch.from_numpy(self.data[idx])


@torch.no_grad()
def targets(reward: torch.Tensor, terminal: torch.Tensor, nxt: torch.Tensor,
            estimator: nn.Module, gamma: float) -> torch.Tensor:
    return reward + gamma * (1 - terminal) * estimator(nxt).amax(dim=1)


def optimize(model: nn.Module, target: nn.Module, optimizer: torch.optim.Optimizer,
             batch: torch.Tensor, gamma: float) -> float:
    prediction = model(batch[:, :6]).gather(1, batch[:, 6:7].long()).squeeze(1)
    y = targets(batch[:, 7], batch[:, 8], batch[:, 9:], target, gamma)
    loss = F.smooth_l1_loss(prediction, y)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite TD loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach())
