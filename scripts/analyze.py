"""Reconcile the frozen run matrix and generate manuscript exhibits from raw points."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter
import numpy as np

from pong_rl.dqn import Config
from pong_rl.evaluation import summarize
from pong_rl.storage import atomic_json, read_json, sha

LABELS = dict(vanilla="DQN base", online="Objetivo en línea", recent="Lote reciente",
              fixed="Exploración fija", random="Azar", reactive="Seguidor")
COLORS = dict(vanilla="#215b77", online="#b05b23", recent="#6b7054", fixed="#81586f")


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def panel(path: Path, seed: int, n: int, expected_steps: list[int]) -> dict[int, dict]:
    with (path / "evaluation.csv").open(newline="", encoding="utf-8") as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    require(len(rows) == n * len(expected_steps), f"{path}: wrong row count")
    result = {}
    for step in expected_steps:
        group = [r for r in rows if r["step"] == step]
        require([r["seed"] for r in group] == list(range(seed, seed + n)),
                f"{path}: missing, reordered or duplicate evaluation seed at {step}")
        for r in group:
            require(r["reward"] in (-1, 0, 1) and r["timeout"] == int(r["reward"] == 0)
                    and 1 <= r["ticks"] <= 300 and (not r["timeout"] or r["ticks"] == 300),
                    f"{path}: invalid point outcome")
        result[step] = summarize(group)
    return result


def exhibits(p: dict, curves: list[dict], final: list[dict], controls: dict,
             output: Path, paper: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#263642", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.65), sharex=True, sharey=True,
                             layout="constrained")
    for ax, variant in zip(axes.flat, p["variants"]):
        matrix = []
        for seed in p["seeds"]:
            points = [r for r in curves if r["variant"] == variant and r["train_seed"] == seed]
            x = [r["step"] for r in points]
            y = [r["point_win"] for r in points]
            matrix.append(y)
            ax.plot(x, y, color="#a6adb0", lw=0.85, alpha=0.75)
        ax.plot(x, np.mean(matrix, axis=0), color=COLORS[variant], lw=2.2, marker="o", ms=2.5)
        ax.set_title(LABELS[variant], loc="left")
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(np.arange(0, p["training"]["steps"] + 1, 15000))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:g}"))
        ax.grid(axis="y", alpha=0.17)
    fig.supxlabel("Pasos de entrenamiento (miles)", fontsize=10)
    fig.supylabel("Puntos ganados en desarrollo", fontsize=10)
    save_figure(fig, "learning", output, paper)

    fig, ax = plt.subplots(figsize=(7.05, 2.95), layout="constrained")
    for i, seed in enumerate(p["seeds"]):
        vals = [next(r["point_win"] for r in final if r["train_seed"] == seed and
                     r["variant"] == v) for v in p["variants"]]
        ax.plot(range(4), vals, color="#9aa3a7", lw=0.8, alpha=0.75, zorder=1)
    for i, variant in enumerate(p["variants"]):
        vals = [r["point_win"] for r in final if r["variant"] == variant]
        ax.scatter([i] * len(vals), vals, s=22, facecolors="white", edgecolors=COLORS[variant], zorder=3)
        ax.scatter(i, mean(vals), s=50, marker="D", color=COLORS[variant], zorder=4)
    for b, style in [("random", ":"), ("reactive", "--")]:
        level = controls[b]["point_win"]
        ax.axhline(level, color="#38434b", ls=style, lw=1.1)
        ax.text(3.18, level, LABELS[b], ha="left", va="center", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xticks(range(4), [LABELS[v] for v in p["variants"]])
    ax.set_xlim(-0.28, 3.92)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("Puntos ganados en la prueba final")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", alpha=0.15)
    save_figure(fig, "held-out", output, paper)


def save_figure(fig, name: str, output: Path, paper: Path) -> None:
    target = output / f"{name}.pdf"
    fig.savefig(target, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output / f"{name}.png", dpi=180)
    plt.close(fig)
    shutil.copyfile(target, paper / target.name)


def analyze(protocol: Path, root: Path, out: Path, paper: Path) -> None:
    p = read_json(protocol)
    ledger = read_json(root / (p["name"] + "-ledger.json"))
    out.mkdir(parents=True, exist_ok=True)
    paper.mkdir(parents=True, exist_ok=True)
    inputs = {}
    curves, final, aggregate = [], [], []
    controls = {}
    expected_steps = list(range(0, p["training"]["steps"] + 1, p["training"]["eval_every"]))

    def evidence(key: str) -> Path:
        path = root / key
        require(ledger[key]["status"] == read_json(path / "manifest.json")["status"] == "completed",
                f"{key}: incomplete run")
        inputs[key] = {f: sha(path / f) for f in ("evaluation.csv", "config.yaml", "summary.json",
                                                   "metrics.jsonl", "manifest.json")}
        return path

    def heldout(key: str, model_hash: str | None = None) -> dict:
        path = evidence(key + "-test")
        cfg = read_json(path / "config.yaml")
        require(cfg["seed"] == p["test_seed"] and cfg["points"] == p["test_points"]
                and cfg.get("policy_sha256") == model_hash, f"{key}: evaluation config")
        if model_hash is None:
            require(cfg["policy"] == key.split("-")[-1], f"{key}: baseline identity")
        summary = panel(path, p["test_seed"], p["test_points"], [0])[0]
        require(summary.items() <= read_json(path / "summary.json").items(), f"{key}: held-out summary")
        return summary

    for variant in p["variants"]:
        for seed in p["seeds"]:
            key = f"{p['name']}-{variant}-{seed}"
            path = evidence(key)
            cfg = Config(**p["training"], variant=variant, seed=seed)
            require(read_json(path / "config.yaml") == asdict(cfg), key + ": training config")
            grid = panel(path, cfg.eval_seed, cfg.eval_points, expected_steps)
            metrics = [json.loads(l) for l in (path / "metrics.jsonl").read_text().splitlines()]
            trace = [(m["step"], m["evaluation"]) for m in metrics if "evaluation" in m]
            require(trace == list(grid.items()), f"{key}: metrics disagree with raw rows")
            for step, stats in grid.items():
                curves.append(dict(run_id=key, variant=variant, train_seed=seed, step=step, **stats))
            summary = read_json(path / "summary.json")
            digest = sha(path / "policy.npz")
            inputs[key]["policy.npz"] = digest
            require(summary["step"] == cfg.steps and summary["evaluation"] == grid[cfg.steps]
                    and summary["policy_sha256"] == digest, key + ": final policy")
            require(summary["updates"] == cfg.steps // cfg.update_every -
                    (cfg.warmup - 1) // cfg.update_every, key + ": update count")
            tail = [v["point_win"] for k, v in grid.items() if k >= 20000]
            final.append(dict(run_id=key, variant=variant, train_seed=seed,
                              runtime_s=summary["runtime_s"], updates=summary["updates"],
                              development_movement=float(np.abs(np.diff(tail)).mean()),
                              **heldout(key, digest)))
    for b in ("random", "reactive"):
        controls[b] = heldout(f"{p['name']}-{b}")
    require(set(inputs) == set(ledger), "ledger includes unaccounted run IDs")
    vanilla = {r["train_seed"]: r["point_win"] for r in final if r["variant"] == "vanilla"}
    for r in final:
        r["paired_delta"] = r["point_win"] - vanilla[r["train_seed"]]
    for v in p["variants"]:
        group = [r for r in final if r["variant"] == v]
        win = [r["point_win"] for r in group]
        delta = [r["paired_delta"] for r in group]
        aggregate.append(dict(variant=v, win=mean(win), sd=stdev(win), delta=mean(delta),
                              delta_sd=stdev(delta), timeout=mean(r["timeouts"]/r["points"] for r in group),
                              reward=mean(r["mean_reward"] for r in group),
                              match=mean(r["match_win"] for r in group),
                              movement=mean(r["development_movement"] for r in group)))
    save_csv(out / "learning.csv", curves)
    save_csv(out / "seeds.csv", final)
    save_csv(out / "conditions.csv", aggregate)
    atomic_json(out / "controls.json", controls)
    atomic_json(out / "lineage.json", dict(protocol_sha256=sha(protocol), inputs=inputs))
    exhibits(p, curves, final, controls, out, paper)
    print(json.dumps(aggregate, indent=2))
    print("controls", controls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("configs/main.json"))
    parser.add_argument("--root", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    parser.add_argument("--paper", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    analyze(args.protocol, args.root, args.out, args.paper)
