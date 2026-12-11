"""Local run evidence. Directory creation reserves the run ID atomically."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import traceback
from contextlib import contextmanager
from collections.abc import Iterator


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def append_event(run: Path, event: dict) -> None:
    with (run / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, allow_nan=False) + "\n")


def append_rows(path: Path, rows: list[dict]) -> None:
    header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        if header:
            writer.writeheader()
        writer.writerows(rows)


@contextmanager
def execution(run: Path, config: dict, resume: bool = False) -> Iterator[dict]:
    if resume:
        meta = read_json(run / "manifest.json")
        if meta["status"] == "completed" or config != read_json(run / "config.yaml"):
            raise ValueError("completed run or incompatible configuration")
    else:
        run.mkdir(parents=True, exist_ok=False)
        atomic_json(run / "config.yaml", config)  # JSON is a YAML 1.2 subset.
        meta = dict(run_id=run.name, seed=config["seed"], step_budget=config.get("steps", 0),
                    source_sha256=source_hash(), platform=platform.platform(), device="cpu",
                    python=sys.version, versions={k: version(k) for k in ("torch", "numpy", "matplotlib")},
                    started=now(), command=sys.orig_argv, checkpoints=[])
    meta.update(status="running", ended=None)
    atomic_json(run / "manifest.json", meta)
    with (run / "stdout.log").open("a", encoding="utf-8") as f:
        print(now(), "resume" if resume else "start", sys.orig_argv, file=f)
    try:
        yield meta
    except BaseException as exc:
        meta["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        with (run / "stderr.log").open("a", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        raise
    else:
        meta["status"] = "completed"
    finally:
        meta["ended"] = now()
        atomic_json(run / "manifest.json", meta)
        with (run / "stdout.log").open("a", encoding="utf-8") as f:
            print(meta["ended"], meta["status"], file=f)
        (run / "stderr.log").touch(exist_ok=True)
