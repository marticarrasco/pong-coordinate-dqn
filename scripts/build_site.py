"""Export the browser game and main policies as a deployable static site."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from pong_rl.web import ASSETS, model_label


def build(models_root: Path, output: Path) -> tuple[int, int]:
    models_root = models_root.expanduser().resolve()
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    for asset in ASSETS.iterdir():
        if asset.is_file():
            shutil.copyfile(asset, output / asset.name)

    model_output = output / "models"
    model_output.mkdir(exist_ok=True)
    models = []
    for run in sorted(models_root.glob("main-*"), key=lambda p: p.name.lower()):
        policy_path = run / "policy.npz"
        if not run.is_dir() or not policy_path.is_file():
            continue
        with np.load(policy_path, allow_pickle=False) as archive:
            data = {
                "id": run.name,
                "label": model_label(run.name),
                "layers": [
                    {"weight": archive[f"{i}.weight"].tolist(),
                     "bias": archive[f"{i}.bias"].tolist()}
                    for i in (0, 2, 4)
                ],
            }
        model_file = model_output / f"{run.name}.json"
        model_file.write_text(json.dumps(data, ensure_ascii=False,
                                         separators=(",", ":")), encoding="utf-8")
        models.append({"id": run.name, "label": data["label"]})

    (model_output / "index.json").write_text(
        json.dumps({"models": models}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    files = [p for p in output.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("site"))
    args = parser.parse_args()
    count, size = build(args.models, args.out)
    print(f"Sitio listo: {args.out} ({count} archivos, {size:,} bytes)")


if __name__ == "__main__":
    main()
