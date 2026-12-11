"""Matched evaluation of frozen DQNs with and without a geometric return filter."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
from pathlib import Path
from statistics import mean, median, stdev

import torch

from pong_rl.dqn import load_policy
from pong_rl.env import Pong
from pong_rl.evaluation import summarize
from pong_rl.storage import append_event, append_rows, atomic_json, execution, read_json, sha
from pong_rl.viability import decide, next_left_impact, viable_actions


@torch.inference_mode()
def play(model, serve: int, filtered: bool) -> tuple[dict, list[dict]]:
    env = Pong(serve)
    obs = env.reset()
    trace = hashlib.sha256()
    events = []
    incoming = False
    flights = unreachable_starts = 0
    while not env.done:
        values = model(torch.from_numpy(obs)).numpy()
        proposed = int(values.argmax())
        action = proposed
        impact = next_left_impact(obs)
        at_start = impact is not None and not incoming
        incoming = impact is not None
        if at_start:
            flights += 1
        if impact is not None and env.steps + impact.ticks <= env.max_steps:
            actions = viable_actions(float(obs[4]), impact)
            unreachable_starts += int(at_start and not actions)
            if actions and proposed not in actions:
                if filtered:
                    action = decide(values, actions)
                events.append(dict(seed=serve, tick=env.steps + 1, remaining=impact.ticks,
                                   height=impact.height, paddle=float(obs[4]),
                                   x=float(obs[0]), ball_y=float(obs[1]), v=float(obs[3]),
                                   proposed=proposed, executed=action, viable="".join(map(str, actions))))
        trace.update(obs.tobytes())
        trace.update(bytes([action]))
        t = env.step(action)
        obs = t.obs
    trace.update(obs.tobytes())
    row = dict(seed=serve, ticks=env.steps, reward=t.reward, timeout=int(t.truncated),
               incoming_flights=flights, unreachable_starts=unreachable_starts,
               alerts=len(events), changes=sum(e["proposed"] != e["executed"] for e in events),
               trajectory_sha256=trace.hexdigest())
    return row, events


def rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def cell(run: Path, train_seed: int, mode: str, first: int, n: int, protocol: Path) -> None:
    base = Path(f"results/runs/main-vanilla-{train_seed}")
    weights = base / "policy.npz"
    digest = sha(weights)
    if digest != read_json(base / "summary.json")["policy_sha256"]:
        raise ValueError(f"{base}: frozen policy hash mismatch")
    cfg = dict(seed=first, points=n, mode=mode, train_seed=train_seed, policy_sha256=digest,
               protocol_sha256=sha(protocol), driver_sha256=sha(Path(__file__)))
    if run.exists():
        if read_json(run / "config.yaml") != cfg or read_json(run / "manifest.json")["status"] != "completed":
            raise ValueError(f"{run}: preserve existing attempt and choose a fresh --out")
        return
    with execution(run, cfg):
        model = load_policy(weights)
        points = []
        for seed in range(first, first + n):
            point, events = play(model, seed, mode == "filtrada")
            append_rows(run / "evaluation.csv", [point])
            if events:
                append_rows(run / "events.csv", events)
            points.append(point)
            if len(points) % 25 == 0 or len(points) == n:
                append_event(run, dict(processed=len(points), wins=sum(p["reward"] == 1 for p in points)))
        if not (run / "events.csv").exists():
            (run / "events.csv").write_text("seed,tick,remaining,height,paddle,x,ball_y,v,proposed,executed,viable\n")
        atomic_json(run / "summary.json", dict(**summarize(points),
                    alerts=sum(p["alerts"] for p in points), changes=sum(p["changes"] for p in points)))
        print(run, summarize(points), flush=True)


def analyze(output: Path, seeds: list[int], first: int, n: int) -> None:
    records, lead_times = [], []
    lineage = {}
    example = None
    for seed in seeds:
        paths = [output / f"{mode}-{seed}" for mode in ("original", "filtrada")]
        old, new = [rows(p / "evaluation.csv") for p in paths]
        for path, observations in zip(paths, (old, new)):
            if [int(r["seed"]) for r in observations] != list(range(first, first+n)):
                raise ValueError(f"{path}: seed mismatch")
            if read_json(path / "manifest.json")["status"] != "completed":
                raise ValueError(f"{path}: incomplete")
            summary = read_json(path / "summary.json")
            if any(summary[k] != v for k, v in summarize(observations).items()):
                raise ValueError(f"{path}: raw outcomes disagree with summary")
            lineage[path.name] = {f: sha(path / f) for f in ("events.csv", "evaluation.csv",
                                                        "config.yaml", "summary.json", "manifest.json")}
        paired = Counter((int(a["reward"]), int(b["reward"])) for a,b in zip(old, new))
        for a,b in zip(old,new):
            if (int(a["unreachable_starts"]) or int(b["unreachable_starts"]) or
                    int(a["alerts"]) != int(a["reward"] == "-1") or b["reward"] == "-1" or
                    (a["reward"] != "-1" and a["trajectory_sha256"] != b["trajectory_sha256"])):
                raise ValueError(f"Prediction refuted at model {seed}, serve {a['seed']}")
        events = rows(paths[0] / "events.csv")
        if sorted(int(e["seed"]) for e in events) != [int(a["seed"]) for a in old if a["reward"] == "-1"]:
            raise ValueError("unmatched first loss of viability")
        lead_times.extend(int(e["remaining"]) for e in events)
        if events and example is None:
            e = events[0]
            replacement = next(r for r in rows(paths[1] / "events.csv") if r["seed"] == e["seed"])
            example = dict(train_seed=seed, original=e, corrected=replacement,
                           final=new[int(e["seed"])-first]["reward"])
        records.append(dict(seed=seed, old_wins=paired[1,1], losses=paired[-1,0]+paired[-1,1],
                            old_caps=paired[0,0], saved_wins=paired[-1,1], saved_caps=paired[-1,0],
                            new_wins=paired[1,1]+paired[-1,1], new_caps=paired[0,0]+paired[-1,0],
                            corrections=sum(int(r["changes"]) for r in new),
                            filtered_ticks=sum(int(r["ticks"]) for r in new)))
    diffs = [100 * r["saved_wins"] / n for r in records]
    atomic_json(output / "comparison.json", dict(records=records, mean_gain_pp=mean(diffs),
                sd_gain_pp=stdev(diffs) if len(diffs)>1 else None,
                remaining_histogram=dict(sorted(Counter(lead_times).items())),
                median_remaining=median(lead_times) if lead_times else None, example=example))
    atomic_json(output / "lineage.json", lineage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("configs/defensa.json"))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/defensa"))
    args = parser.parse_args()
    p = read_json(args.protocol)
    prefix = "pilot" if args.pilot else "test"
    first, n = p[prefix+"_first"], p[prefix+"_points"]
    output = args.out / prefix
    torch.set_num_threads(1)
    for seed in p["train_seeds"]:
        for mode in p["modes"]:
            cell(output/f"{mode}-{seed}", seed, mode, first, n, args.protocol)
    analyze(output, p["train_seeds"], first, n)


if __name__ == "__main__":
    main()
