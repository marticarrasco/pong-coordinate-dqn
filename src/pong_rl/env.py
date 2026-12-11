"""Fixed-step point-ball Pong. Positions are fractions of the court extent."""
from __future__ import annotations

from dataclasses import dataclass
import operator

import numpy as np
from numpy.typing import NDArray

Observation = NDArray[np.float32]
DX, DY = 0.055, 0.070
HALF, PLAYER_SPEED, RIVAL_SPEED = 0.14, 0.075, 0.027
MAX_STEPS = 300


def clamp(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


def reflect(y: float, vy: float) -> tuple[float, float]:
    """Fold a free vertical flight back onto the court, including exact walls."""
    if y <= 0:
        return -y, abs(vy)
    if y >= 1:
        return 2 - y, -abs(vy)
    return y, vy


def track(ball: float, paddle: float, speed: float = PLAYER_SPEED) -> int:
    """Discrete nearest-to-ball step, with a half-step dead band."""
    error = ball - paddle
    return 0 if error < -speed / 2 else 2 if error > speed / 2 else 1


def direction(action: int) -> int:
    if isinstance(action, (bool, np.bool_)) or operator.index(action) not in (0, 1, 2):
        raise ValueError("action must be 0 (up), 1 (stay), or 2 (down)")
    return int(action) - 1


@dataclass(frozen=True)
class Transition:
    obs: Observation
    reward: int
    terminated: bool
    truncated: bool


class Pong:
    def __init__(self, seed: int = 0, max_steps: int = MAX_STEPS):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.done = True
        self.steps = 0
        self.state = np.zeros(6, dtype=np.float32)

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.steps = 0
        self.done = False
        self.state = np.array([0.5, self.rng.uniform(0.15, 0.85),
                               self.rng.choice([-1, 1]), self.rng.uniform(-1, 1),
                               0.5, 0.5], dtype=np.float32)
        return self.state.copy()

    def step(self, action: int, rival_action: int | None = None) -> Transition:
        if self.done:
            raise RuntimeError("reset before stepping a finished point")
        x, y, vx, vy, left, right = map(float, self.state)
        left = clamp(left + PLAYER_SPEED * direction(action), HALF, 1 - HALF)
        if rival_action is None:
            shift = clamp(y - right, -RIVAL_SPEED, RIVAL_SPEED)
        else:
            shift = RIVAL_SPEED * direction(rival_action)
        right = clamp(right + shift, HALF, 1 - HALF)
        plane = 1.0 if vx > 0 else 0.0
        contact = (plane - x) / (DX * vx)
        reward = 0
        if contact <= 1:
            y, vy = reflect(y + DY * vy * contact, vy)
            x = plane
            paddle = right if vx > 0 else left
            offset = (y - paddle) / HALF
            if abs(offset) > 1:
                reward = 1 if vx > 0 else -1
            else:
                vx = -vx
                vy = clamp(0.35 * vy + 0.85 * offset, -1, 1)
                x += DX * vx * (1 - contact)
                y, vy = reflect(y + DY * vy * (1 - contact), vy)
        else:
            x += DX * vx
            y, vy = reflect(y + DY * vy, vy)
        self.state = np.array([x, y, vx, vy, left, right], dtype=np.float32)
        self.steps += 1
        terminated = bool(reward)
        truncated = self.steps >= self.max_steps and not terminated
        self.done = terminated or truncated
        return Transition(self.state.copy(), reward, terminated, truncated)


def screen_positions(obs: Observation, width: int, height: int) -> tuple[float, ...]:
    """Read-only projection used by the demo and parity test."""
    x, y, _, _, left, right = map(float, obs)
    return x * width, y * height, left * height, right * height
