"""Measure headless random-action interaction, including resets."""
import json
from time import perf_counter

import numpy as np
from pong_rl.env import Pong

env = Pong(101)
env.reset()
rng = np.random.default_rng(42)
steps = 100000
start = perf_counter()
for _ in range(steps):
    if env.done:
        env.reset()
    env.step(int(rng.integers(3)))
seconds = perf_counter() - start
print(json.dumps(dict(steps=steps, seconds=seconds, ticks_per_second=steps / seconds)))
