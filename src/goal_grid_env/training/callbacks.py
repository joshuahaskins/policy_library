"""Training callbacks: per-episode log, periodic evaluation, checkpoints.

The same columns are written whatever the algorithm, so a notebook can stack
SAC, TD3 and DDPG runs without special cases.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .evaluation import run_episodes, summarize

# Episode-end info keys copied into monitor.csv when present.
INFO_KEYS = (
    "course_id",
    "success",
    "termination_reason",
    "completion",
    "goal_i",
    "goal_j",
    "goal_distance",
    "x_position",
    "y_position",
    "start_x",
    "start_y",
    "start_yaw",
    "start_i",
    "start_j",
    "waypoints_reached",
    "waypoint_count",
    "curriculum_stage",
    "heading_error",
    "episode_seconds",
)

MONITOR_COLUMNS = ("episode", "timesteps", "wall_seconds", "return", "length", *INFO_KEYS)
EVAL_COLUMNS = (
    "timesteps",
    "episodes",
    "success_rate",
    "return_mean",
    "length_mean",
    "wall_seconds",
)


def _wandb_log(values: dict[str, Any], step: int) -> None:
    try:
        import wandb
    except ImportError:  # pragma: no cover - optional
        return

    if wandb.run is not None:
        wandb.log(values, step=step)


class _CsvAppender:
    def __init__(self, path: Path, columns, *, append: bool = False):
        self.path = Path(path)
        self.columns = tuple(columns)
        resume = append and self.path.exists()
        self._file = self.path.open("a" if resume else "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.columns, extrasaction="ignore")

        if not resume:
            self._writer.writeheader()

        self._file.flush()

    def write(self, row: dict[str, Any]) -> None:
        if self._file.closed:
            # Reopened for a final evaluation after SB3 ended training.
            self._file = self.path.open("a", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._file, fieldnames=self.columns, extrasaction="ignore")

        self._writer.writerow({key: row.get(key) for key in self.columns})
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


class EpisodeLogger(BaseCallback):
    """One monitor.csv row per finished training episode (single env)."""

    def __init__(self, path: Path, *, window: int = 50):
        super().__init__()
        self.path = Path(path)
        self.window = int(window)
        self.successes: list[bool] = []
        self.episodes = 0
        self._return = 0.0
        self._length = 0
        self._start = time.monotonic()
        self._csv: _CsvAppender | None = None
        self._resumed = False
        self._wall_offset = 0.0

    def state(self) -> dict:
        return {
            "episodes": self.episodes,
            "successes": [bool(s) for s in self.successes],
            "wall_seconds": time.monotonic() - self._start,
        }

    def restore(self, state: dict) -> None:
        self.episodes = int(state["episodes"])
        self.successes = [bool(s) for s in state["successes"]]
        self._wall_offset = float(state.get("wall_seconds", 0.0))
        self._resumed = True

    def _on_training_start(self) -> None:
        # learn() may be called several times (adaptive budgets): keep one
        # file and one clock across the calls.
        if self._csv is None:
            self._csv = _CsvAppender(self.path, MONITOR_COLUMNS, append=self._resumed)
            self._start = time.monotonic() - self._wall_offset

    def _on_step(self) -> bool:
        reward = float(np.asarray(self.locals["rewards"]).reshape(-1)[0])
        done = bool(np.asarray(self.locals["dones"]).reshape(-1)[0])
        self._return += reward
        self._length += 1

        if not done:
            return True

        info = self.locals["infos"][0]
        self.episodes += 1
        success = bool(info.get("success", False))
        self.successes.append(success)
        row = {
            "episode": self.episodes,
            "timesteps": self.num_timesteps,
            "wall_seconds": round(time.monotonic() - self._start, 3),
            "return": self._return,
            "length": self._length,
            **{key: info.get(key) for key in INFO_KEYS},
        }
        self._csv.write(row)

        recent = self.successes[-self.window:]
        _wandb_log(
            {
                "train/return": self._return,
                "train/length": self._length,
                "train/success": float(success),
                "train/rolling_success": float(np.mean(recent)),
                "train/episode": self.episodes,
            },
            self.num_timesteps,
        )
        self._return = 0.0
        self._length = 0

        return True

    def _on_training_end(self) -> None:
        if self._csv is not None:
            self._csv.close()

    def rolling_success(self) -> float | None:
        if not self.successes:
            return None

        return float(np.mean(self.successes[-self.window:]))


class RecorderClock(BaseCallback):
    """Keeps a training-env video recorder told the current step count."""

    def __init__(self, recorder):
        super().__init__()
        self.recorder = recorder

    def _on_step(self) -> bool:
        self.recorder.set_timesteps(self.num_timesteps)

        return True


class ResumeSaver(BaseCallback):
    """Calls ``save()`` every ``every_steps`` steps (0 = never)."""

    def __init__(self, save, every_steps: int):
        super().__init__()
        self.save = save
        self.every_steps = int(every_steps)
        self._next = None

    def _on_step(self) -> bool:
        if self.every_steps <= 0:
            return True

        if self._next is None:
            self._next = (self.num_timesteps // self.every_steps + 1) * self.every_steps

        if self.num_timesteps >= self._next:
            self._next += self.every_steps
            self.save()

        return True


class PeriodicEvaluation(BaseCallback):
    """Deterministic evaluation on fixed seeds every `every_steps` steps.

    With a recorder (a VideoRecorder around the eval env), every
    ``video_every``-th evaluation also films its first ``video_episodes``
    episodes.
    """

    def __init__(
        self,
        eval_env,
        path: Path,
        *,
        every_steps: int,
        episodes: int,
        seed: int,
        recorder=None,
        video_every: int = 0,
        video_episodes: int = 0,
    ):
        super().__init__()
        self.recorder = recorder
        self.video_every = int(video_every)
        self.video_episodes = int(video_episodes)
        self.evaluations = 0
        self.eval_env = eval_env
        self.path = Path(path)
        self.every_steps = int(every_steps)
        self.episodes = int(episodes)
        self.seed = int(seed)
        self.last_success: float | None = None
        self.last_timesteps: int | None = None
        self._next = self.every_steps
        self._start = time.monotonic()
        self._csv: _CsvAppender | None = None
        self._resumed = False
        self._wall_offset = 0.0

    def state(self) -> dict:
        return {
            "evaluations": self.evaluations,
            "last_success": self.last_success,
            "last_timesteps": self.last_timesteps,
            "next": self._next,
            "wall_seconds": time.monotonic() - self._start,
        }

    def restore(self, state: dict) -> None:
        self.evaluations = int(state["evaluations"])
        self.last_success = state.get("last_success")
        self.last_timesteps = state.get("last_timesteps")
        self._next = int(state["next"])
        self._wall_offset = float(state.get("wall_seconds", 0.0))
        self._resumed = True

    def _on_training_start(self) -> None:
        if self._csv is None:
            self._csv = _CsvAppender(self.path, EVAL_COLUMNS, append=self._resumed)
            self._start = time.monotonic() - self._wall_offset

    def _on_step(self) -> bool:
        if self.every_steps > 0 and self.num_timesteps >= self._next:
            self._next += self.every_steps
            self.evaluate()

        return True

    def _arm(self, count: int, tag: str) -> None:
        if self.recorder is not None and count > 0:
            self.recorder.set_timesteps(self.num_timesteps)
            self.recorder.arm(count, tag)

    def evaluate(self, record: int | None = None, tag: str = "eval") -> dict[str, Any]:
        """One evaluation. ``record`` overrides how many episodes to film."""
        self.evaluations += 1

        if record is None:
            due = self.video_every > 0 and self.evaluations % self.video_every == 0
            record = self.video_episodes if due else 0

        self._arm(min(int(record), self.episodes), tag)
        episodes = run_episodes(
            self.model,
            self.eval_env,
            episodes=self.episodes,
            seed=self.seed,
        )
        summary = summarize(episodes)

        if self._csv is None:
            self._csv = _CsvAppender(self.path, EVAL_COLUMNS, append=self._resumed)

        self.last_success = summary["success_rate"]
        self.last_timesteps = self.num_timesteps
        row = {
            "timesteps": self.num_timesteps,
            "episodes": len(episodes),
            "success_rate": summary["success_rate"],
            "return_mean": summary["return"]["mean"],
            "length_mean": summary["length"]["mean"],
            "wall_seconds": round(time.monotonic() - self._start, 3),
        }
        self._csv.write(row)
        self._csv.close()
        _wandb_log(
            {
                "eval/success_rate": row["success_rate"],
                "eval/return_mean": row["return_mean"],
                "eval/length_mean": row["length_mean"],
            },
            self.num_timesteps,
        )

        return row

    def record_only(self, count: int, tag: str = "final") -> None:
        """Film ``count`` evaluation episodes without logging another row."""
        if self.recorder is None or count <= 0:
            return

        self._arm(count, tag)
        run_episodes(self.model, self.eval_env, episodes=count, seed=self.seed)

    def _on_training_end(self) -> None:
        if self._csv is not None:
            self._csv.close()
