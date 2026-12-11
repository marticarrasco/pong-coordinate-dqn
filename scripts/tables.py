"""Write the manuscript's numerical tables from validated result exports."""
from __future__ import annotations

import csv
from pathlib import Path

from pong_rl.env import Pong
from pong_rl.storage import atomic_json, read_json


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def table(path: Path, columns: str, heading: str, lines: list[str]) -> None:
    body = [r"\begin{tabular}{" + columns + "}", r"\toprule", heading + r" \\",
            r"\midrule", *[line.replace('.', ',') + r" \\" for line in lines], r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def tables(out: Path, root: Path, protocol: Path, paper: Path) -> None:
    from analyze import LABELS
    p = read_json(protocol)
    seeds = read_rows(out / "seeds.csv")
    conditions = read_rows(out / "conditions.csv")
    controls = read_json(out / "controls.json")
    paper.mkdir(parents=True, exist_ok=True)
    by_seed = []
    secondary = []
    for c in conditions:
        v = c["variant"]
        group = [s for s in seeds if s["variant"] == v]
        counts = " & ".join(str(s["wins"]) for s in group)
        by_seed.append(f"{LABELS[v]} & {counts} & {100*float(c['win']):.1f} & {100*float(c['sd']):.1f}")
        delta = "---" if v == "vanilla" else f"{100*float(c['delta']):+.1f}"
        diff_sd = "---" if v == "vanilla" else f"{100*float(c['delta_sd']):.1f}"
        secondary.append(f"{LABELS[v]} & {delta} & {diff_sd} & {100*float(c['timeout']):.1f} & "
                         f"{float(c['reward']):.3f} & {100*float(c['match']):.1f} & "
                         f"{100*float(c['movement']):.1f}")
    table(paper / "seed-table.tex", "lrrrrrrr",
          "Variante & " + " & ".join(map(str, p["seeds"])) + " & Media & DE", by_seed)
    table(paper / "secondary-table.tex", "lrrrrrr",
          r"Variante & $\Delta$ & DE$(\Delta)$ & Límite & Recomp. & Partidas & Cambio", secondary)
    baselines = []
    for v in ("random", "reactive"):
        c = controls[v]
        baselines.append(f"{LABELS[v]} & {c['wins']} & {c['losses']} & {c['timeouts']} & "
                         f"{c['mean_reward']:.2f} & {c['match_wins']}/{c['matches']}")
    table(paper / "controls-table.tex", "lrrrrr", "Control & Victorias & Derrotas & Límites & Recomp. & Partidas ganadas", baselines)

    from paper_detail import details
    details(p, root, out, paper, table)

    # These serves score before the learner can touch the ball under any policy.
    uncontested = []
    for seed in range(p["test_seed"], p["test_seed"] + p["test_points"]):
        env = Pong(seed)
        obs = env.reset()
        if obs[2] <= 0:
            continue
        while not env.done and env.state[2] > 0:
            point = env.step(1)
        if point.reward == 1:
            uncontested.append(seed)
    for name in read_json(root / (p["name"] + "-ledger.json")):
        if name.endswith("-test"):
            rows = read_rows(root / name / "evaluation.csv")
            early = [int(r["seed"]) for r in rows if int(r["reward"]) == 1 and int(r["ticks"]) == 10]
            if early != uncontested:
                raise ValueError(f"{name}: first-flight wins differ")
    atomic_json(out / "first-flight.json", dict(seeds=uncontested, count=len(uncontested),
                points=p["test_points"], interpretation="exploratory geometry diagnostic"))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    parser.add_argument("--root", type=Path, default=Path("results/runs"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/main.json"))
    parser.add_argument("--paper", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    tables(args.out, args.root, args.protocol, args.paper)
