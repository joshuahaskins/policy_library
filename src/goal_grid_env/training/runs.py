"""Run folders, metadata and the results index.

Layout (one folder per run)::

    runs/<phase>/<algorithm>/<task>/seed_<n>/<time>/
      metadata.json        resolved configs, git commit, exact command, versions
      course.yaml          copy of the course file as trained
      metrics/monitor.csv  one row per training episode
      metrics/eval.csv     one row per periodic evaluation
      checkpoints/         step_<n>_steps.zip and final.zip
      summary.json         headline numbers, written when the run ends
      eval/<time>/         stand-alone evaluations (scripts/evaluate.py)
    runs/index.csv         one row per finished run; every notebook starts here
"""

from __future__ import annotations

import csv
import json
import platform
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

INDEX_COLUMNS = (
    "finished_at",
    "phase",
    "algorithm",
    "task",
    "method",
    "seed",
    "status",
    "timesteps",
    "episodes",
    "episodes_to_target",
    "final_train_success",
    "final_eval_success",
    "wall_clock_seconds",
    "run_dir",
)


def timestamp(now: datetime | None = None) -> str:
    return (now or datetime.now()).strftime("%Y%m%d-%H%M%S")


def make_run_dir(
    run_root: Path,
    *,
    phase: str,
    algorithm: str,
    task: str,
    seed: int,
    now: datetime | None = None,
) -> Path:
    # A task given as skills/S01 becomes one folder level, not two.
    safe_task = task.replace("/", "__").replace("\\", "__")
    run_dir = (
        Path(run_root) / phase / algorithm / safe_task / f"seed_{seed}" / timestamp(now)
    )
    suffix = 1
    candidate = run_dir

    while candidate.exists():
        candidate = run_dir.with_name(f"{run_dir.name}_{suffix}")
        suffix += 1

    for sub in ("metrics", "checkpoints", "eval"):
        (candidate / sub).mkdir(parents=True, exist_ok=True)

    return candidate


def git_state(repo: Path) -> dict[str, Any]:
    def run(*args):
        return subprocess.run(
            ["git", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )

    head = run("rev-parse", "HEAD")

    if head.returncode != 0:
        return {"commit": None, "dirty": None}

    dirty = run("status", "--porcelain")

    return {
        "commit": head.stdout.strip(),
        "dirty": bool(dirty.stdout.strip()),
    }


def package_versions() -> dict[str, str | None]:
    from importlib import metadata

    versions: dict[str, str | None] = {"python": platform.python_version()}

    for name in ("stable-baselines3", "torch", "mujoco", "dm_control", "gymnasium", "numpy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:  # pragma: no cover - optional
            versions[name] = None

    return versions


def exact_command(argv: list[str] | None = None) -> str:
    argv = list(sys.argv if argv is None else argv)

    return shlex.join([sys.executable, *argv])


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    with Path(path).open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True, default=str)
        file.write("\n")

    return path


def append_index(run_root: Path, row: dict[str, Any]) -> Path:
    path = Path(run_root) / "index.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=INDEX_COLUMNS, extrasaction="ignore")

        if new_file:
            writer.writeheader()

        writer.writerow({key: row.get(key) for key in INDEX_COLUMNS})

    return path


def episodes_to_target(
    successes: list[bool], *, rate: float, window: int
) -> int | None:
    """First episode (1-based) whose trailing `window` success rate >= rate.

    None if the target was never reached. The window must be full, so a run
    that succeeds on its first episode is not credited with reaching 80%.
    """
    if window <= 0:
        raise ValueError("window must be positive.")

    running = 0

    for index, success in enumerate(successes):
        running += int(bool(success))

        if index >= window:
            running -= int(bool(successes[index - window]))

        if index + 1 >= window and running / window >= rate:
            return index + 1

    return None
