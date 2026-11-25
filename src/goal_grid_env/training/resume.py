"""Save and restore everything needed to continue a run after a crash.

Every ``resume_every_steps`` steps (and at every adaptive learning check, and
when a run is interrupted or fails) the run writes ``<run>/resume/``:

    model.zip           policy, critics, optimizers, step count
    replay_buffer.pkl   the agent's stored experience
    state.json          trainer bookkeeping: episode count and successes,
                        evaluation schedule, adaptive-check state, the
                        course sampler (curriculum stage, round-robin
                        position) and the wall clock so far

``state.json`` is written last, so a crash halfway through a save leaves the
previous complete save in place. ``scripts/train.py --resume <run>`` picks up
from it, in the same run folder; CSV rows written after the save (and so
about to be repeated) are trimmed first. A run that completes deletes its
``resume/`` folder, since the replay buffer is large (about 1.5 GB at the
default 1M-transition size).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from typing import Any

RESUME_DIR = "resume"


def resume_dir(run_dir: Path) -> Path:
    return Path(run_dir) / RESUME_DIR


def has_resume_state(run_dir: Path) -> bool:
    return (resume_dir(run_dir) / "state.json").is_file()


def save(run_dir: Path, model, state: dict[str, Any]) -> None:
    folder = resume_dir(run_dir)
    folder.mkdir(parents=True, exist_ok=True)

    # Each file goes to a temporary name first, then replaces the old one;
    # state.json last, as the marker that the save is complete.
    model.save(folder / "model.tmp.zip")
    os.replace(folder / "model.tmp.zip", folder / "model.zip")
    model.save_replay_buffer(folder / "replay_buffer.tmp.pkl")
    os.replace(folder / "replay_buffer.tmp.pkl", folder / "replay_buffer.pkl")
    state = dict(state, timesteps=int(model.num_timesteps))
    tmp = folder / "state.tmp.json"
    tmp.write_text(json.dumps(state, indent=2, default=_plain), encoding="utf-8")
    os.replace(tmp, folder / "state.json")


def _plain(value):
    """numpy scalars and arrays as plain numbers and lists."""
    if hasattr(value, "tolist"):
        return value.tolist()

    if hasattr(value, "item"):
        return value.item()

    return str(value)


def load_state(run_dir: Path) -> dict[str, Any]:
    path = resume_dir(run_dir) / "state.json"

    if not path.is_file():
        raise FileNotFoundError(f"No resume state in {run_dir} (looked for {path}).")

    return json.loads(path.read_text(encoding="utf-8"))


def load_model(run_dir: Path, model_class, env, device: str):
    folder = resume_dir(run_dir)
    model = model_class.load(folder / "model.zip", env=env, device=device)
    model.load_replay_buffer(folder / "replay_buffer.pkl")

    return model


def discard(run_dir: Path) -> None:
    shutil.rmtree(resume_dir(run_dir), ignore_errors=True)


def trim_csv(path: Path, max_timesteps: int, column: str = "timesteps") -> int:
    """Drop rows logged after the resume point; returns how many were kept."""
    path = Path(path)

    if not path.exists():
        return 0

    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        rows = [row for row in reader if row.get(column) not in (None, "") and int(float(row[column])) <= max_timesteps]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def task_of(env):
    """The goal-grid task inside a (possibly wrapped) gymnasium env."""
    inner = env.unwrapped
    inner = getattr(inner, "_env", inner)

    return getattr(inner, "task", None)
