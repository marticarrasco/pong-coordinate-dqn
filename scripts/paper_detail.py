"""Exhibits for the Spanish edition, computed from the prespecified model and serves."""
from pathlib import Path
import csv
from collections import Counter

import matplotlib.pyplot as plt
import torch

from pong_rl.dqn import load_policy
from pong_rl.env import Pong
from pong_rl.storage import sha, read_json
from analyze import save_csv, save_figure


def read_points(run: Path) -> dict[int, dict]:
    with (run / "evaluation.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return {int(row["seed"]): row for row in rows}


def details(protocol: dict, root: Path, out: Path, paper: Path, table) -> None:
    name = protocol["name"]
    base = f"{name}-vanilla-{protocol['seeds'][0]}"
    start = protocol["test_seed"]
    reference = read_points(root / f"{base}-test")[start]
    weights = root / base / "policy.npz"
    if sha(weights) != read_json(root / f"{base}-test" / "config.yaml")["policy_sha256"]:
        raise ValueError("Illustrative model differs from evaluated weights")
    model = load_policy(weights)
    env = Pong(start)
    obs = env.reset()
    trace = []
    with torch.no_grad():
        while not env.done:
            values = model(torch.from_numpy(obs))
            action = int(values.argmax())
            transition = env.step(action)
            row = dict(step=env.steps, **dict(zip(("x", "y", "u", "v", "p", "q"), map(float, obs))),
                       up=float(values[0]), stay=float(values[1]), down=float(values[2]),
                       action=action, reward=transition.reward)
            trace.append(row)
            obs = transition.obs
    if (env.steps, transition.reward, int(transition.truncated)) != tuple(
            int(reference[k]) for k in ("ticks", "reward", "timeout")):
        raise ValueError("Replayed point differs from the frozen evaluation row")
    save_csv(out / "example-trace.csv", trace)
    fig, ax = plt.subplots(figsize=(6.1, 2.85), layout="constrained")
    xs = [r["x"] for r in trace] + [float(obs[0])]
    ys = [r["y"] for r in trace] + [float(obs[1])]
    ax.plot(xs, ys, ".-", lw=1.1, markersize=3, color="#215b77")
    ax.scatter(xs[0], ys[0], s=48, facecolors="white", edgecolors="#215b77", zorder=4)
    ax.annotate("Saque", (xs[0], ys[0]), xytext=(3, -15), textcoords="offset points")
    ax.annotate("Tanto", (xs[-1], ys[-1]), xytext=(-31, 8), textcoords="offset points")
    for current, following in zip(trace, trace[1:]):
        if current["u"] != following["u"]:
            # Identify the sampled position nearest the contacted side plane.
            side = int(current["u"] > 0)
            nearest = min((current, following), key=lambda row: abs(row["x"] - side))
            offset = (-36, -12) if side else (5, 6)
            ax.annotate(f"Paso {current['step']}", (nearest["x"], nearest["y"]),
                        xytext=offset, textcoords="offset points", fontsize=8)
    ax.set(xlim=(-0.015, 1.015), ylim=(1.03, -0.035), xlabel="Posición horizontal, x",
           ylabel="Altura desde el techo, y")
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "0,25", "0,50", "0,75", "1"])
    ax.set_yticks([0, .5, 1], ["0", "0,5", "1"])
    ax.grid(alpha=.15)
    save_figure(fig, "saque", out, paper)

    tracker = read_points(root / f"{name}-reactive-test")
    counts = Counter()
    for seed in protocol["seeds"]:
        points = read_points(root / f"{name}-vanilla-{seed}-test")
        if points.keys() != tracker.keys():
            raise ValueError("Unmatched serves")
        for serve, record in points.items():
            counts[int(tracker[serve]["reward"]), int(record["reward"])] += 1
    cells = []
    labels = {1: "Victoria", -1: "Derrota", 0: "Límite"}
    for r in (1, -1, 0):
        cells.append(labels[r] + " & " + " & ".join(str(counts[r, k]) for k in (1, -1, 0))
                     + " & " + str(sum(counts[r, k] for k in (1, -1, 0))))
    cells.append("Total & " + " & ".join(str(sum(counts[r, k] for r in (1, -1, 0)))
                 for k in (1, -1, 0)) + " & " + str(sum(counts.values())))
    table(paper / "cruce.tex", "lrrrr", "Seguidor / DQN & Victoria & Derrota & Límite & Total", cells)
