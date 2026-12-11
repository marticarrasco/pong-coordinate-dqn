"""Certify a return at the next left contact under the experiment's fixed physics."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .env import DX, DY, HALF, PLAYER_SPEED, Observation, clamp, reflect


@dataclass(frozen=True)
class Impact:
    ticks: int
    height: float


def next_left_impact(obs: Observation) -> Impact | None:
    """Follow the incoming free flight with the same tick-boundary rounding as Pong."""
    x, y, u, v = map(float, obs[:4])
    if u > 0:
        return None
    ticks = 1
    while x > DX:
        x = float(np.float32(x - DX))
        y, v = reflect(y + DY * v, v)
        y = float(np.float32(y))
        ticks += 1
    y, _ = reflect(y + DY * v * (x / DX), v)
    return Impact(ticks, y)


def move(center: float, action: int) -> float:
    return clamp(center + PLAYER_SPEED * (action - 1), HALF, 1 - HALF)


@lru_cache(maxsize=8192)
def contact_bounds(center: float, ticks: int, first: int) -> tuple[float, float]:
    """Extremal impact centres after a prescribed first action; last move is unrounded."""
    low = high = move(center, first)
    for _ in range(ticks - 1):
        low = move(float(np.float32(low)), 0)
        high = move(float(np.float32(high)), 2)
    return low, high


def viable_actions(center: float, impact: Impact) -> tuple[int, ...]:
    actions = []
    for action in range(3):
        low, high = contact_bounds(center, impact.ticks, action)
        # Compare normalized offsets in the same arithmetic as the hit test.
        if (impact.height - low) / HALF >= -1 and (impact.height - high) / HALF <= 1:
            actions.append(action)
    return tuple(actions)


def decide(values: np.ndarray, actions: tuple[int, ...]) -> int:
    """Preserve greedy tie breaking. Leave an already infeasible state unchanged."""
    if not actions:
        return int(values.argmax())
    return max(actions, key=values.__getitem__)
