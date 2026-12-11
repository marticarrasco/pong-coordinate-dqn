"""Generate the Spanish continuation exhibits from the matched evaluation."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pong_rl.env import HALF, PLAYER_SPEED
from pong_rl.storage import read_json
from tables import table


def exhibits(data: Path, paper: Path) -> None:
    result = read_json(data / "comparison.json")
    keys = ("seed", "old_wins", "losses", "old_caps", "new_wins", "new_caps",
            "saved_wins", "saved_caps", "corrections")
    lines = [" & ".join(str(r[k]) for k in keys) for r in result["records"]]
    totals = [sum(r[k] for r in result["records"]) for k in keys[1:]]
    lines.append("Total & " + " & ".join(map(str, totals)))
    paper.mkdir(parents=True, exist_ok=True)
    table(paper / "defensa-tabla.tex", "lrrrrrrrr",
          r"Red & $V_0$ & $D_0$ & $C_0$ & $V_f$ & $C_f$ & $D_0\to V_f$ & $D_0\to C_f$ & Cambios", lines)

    fig, (area, hist) = plt.subplots(1, 2, figsize=(7.1, 3.05), layout="constrained")
    positions = np.linspace(HALF, 1-HALF, 350)
    for n, color in [(10, "#e5e9e9"), (5, "#a9c5cd"), (1, "#47798a")]:
        distance = HALF + n*PLAYER_SPEED
        area.fill_between(positions, np.maximum(0, positions-distance),
                          np.minimum(1, positions+distance), color=color, label=f"{n} pasos")
    area.set(xlim=(HALF, 1-HALF), ylim=(1, 0), xlabel="Centro de la pala, p",
             ylabel="Altura de llegada, Y", title="Alturas defendibles")
    area.set_xticks([HALF, .5, 1-HALF], ["0,14", "0,50", "0,86"])
    area.set_yticks([0, .5, 1], ["0", "0,5", "1"])
    handles, labels = area.get_legend_handles_labels()
    area.legend(handles[::-1], labels[::-1], loc="upper right", fontsize=7)
    freq = {int(k):v for k,v in result["remaining_histogram"].items()}
    ns = np.arange(1, max(freq)+1)
    bars = hist.bar(ns, [freq.get(n,0) for n in ns], color="#895535", width=.72)
    hist.bar_label(bars, labels=[str(freq[n]) if n in freq else "" for n in ns], fontsize=8)
    hist.set(xlabel="Pasos restantes, incluido el del contacto",
             ylabel="Derrotas originales", title="Primera decisión irreversible",
             xticks=ns, ylim=(0,max(freq.values())*1.16))
    for ax in (area, hist):
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(paper / "defensa.pdf", metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/defensa/test"))
    parser.add_argument("--paper", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    exhibits(args.data, args.paper)
