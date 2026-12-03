"""Adaptive training budget: train until the policy has learned every course.

Rather than a fixed step count, the run trains in chunks and, every
``check_every`` steps, runs a *learning check*: ``episodes_per_course``
deterministic episodes on each course of the evaluation environment (fixed
seeds), scored per course. The policy has learned when every course reaches
its threshold. The run stops at the first check that passes once
``min_timesteps`` is reached, or at ``max_timesteps`` regardless.

Checks run from the first ``check_every`` steps, so the step at which the
policy first passed (``learned_at``) is known to that resolution even when it
passes before ``min_timesteps``. Training continues in the same process
between checks, which is the same as resuming from that checkpoint but keeps
the replay buffer and optimizer state; a checkpoint is saved at every check.

With ``patience`` > 0 the run also stops at a plateau: once past the minimum,
when the best mean success of the last ``patience`` checks is not at least
``min_delta`` above the best before them (stop_reason ``plateau``). Use it
with threshold 1.0 to train "for as long as it keeps improving".

Every check is a row of ``metrics/checks.csv``, and the outcome goes into
``summary.json`` (``learned_at``, ``stop_reason``).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from .evaluation import run_episodes


@dataclass
class AdaptiveBudget:
    min_timesteps: int
    check_every: int
    max_timesteps: int
    threshold: float = 0.8
    thresholds: dict[str, float] = field(default_factory=dict)
    episodes_per_course: int = 10
    patience: int = 0
    min_delta: float = 0.05

    def __post_init__(self):
        if self.check_every <= 0:
            raise ValueError("check_every must be positive.")

        if not 0 < self.min_timesteps <= self.max_timesteps:
            raise ValueError("Need 0 < min_timesteps <= max_timesteps.")

        if self.episodes_per_course <= 0:
            raise ValueError("episodes_per_course must be positive.")

        if self.patience < 0:
            raise ValueError("patience must be >= 0.")

        for name, value in [("threshold", self.threshold), *self.thresholds.items()]:
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"Threshold for {name} must be in [0, 1].")

    def threshold_for(self, course: str) -> float:
        return float(self.thresholds.get(course, self.threshold))

    def next_target(self, timesteps: int) -> int:
        """The next check point after ``timesteps``, never past the maximum."""
        nxt = (timesteps // self.check_every + 1) * self.check_every

        return min(nxt, self.max_timesteps)

    def plateaued(self, history: list[float]) -> bool:
        """No gain of min_delta in the last ``patience`` checks."""
        if self.patience <= 0 or len(history) <= self.patience:
            return False

        before = max(history[: -self.patience])
        recent = max(history[-self.patience:])

        return recent < before + self.min_delta

    def should_stop(self, timesteps: int, passed: bool, history: list[float] | None = None) -> str | None:
        if passed and timesteps >= self.min_timesteps:
            return "learned"

        if timesteps >= self.max_timesteps:
            return "max_timesteps"

        if timesteps >= self.min_timesteps and self.plateaued(list(history or [])):
            return "plateau"

        return None

    def describe(self) -> dict[str, Any]:
        return {
            "min_timesteps": self.min_timesteps,
            "check_every": self.check_every,
            "max_timesteps": self.max_timesteps,
            "threshold": self.threshold,
            "thresholds": dict(self.thresholds),
            "episodes_per_course": self.episodes_per_course,
            "patience": self.patience,
            "min_delta": self.min_delta,
        }


def parse_thresholds(pairs) -> dict[str, float]:
    result = {}

    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"--course-threshold expects course=value, got {pair!r}")

        course, value = pair.split("=", 1)
        result[course.strip()] = float(value)

    return result


def course_count(eval_env) -> int:
    env = eval_env.unwrapped
    task = getattr(getattr(env, "_env", env), "task", None)

    return max(1, len(getattr(task, "_layouts", ()) or (None,)))


def learning_check(model, eval_env, budget: AdaptiveBudget, *, seed: int) -> dict[str, Any]:
    """Score the policy on every course; passed if each meets its threshold.

    The eval env of a mixture must cycle courses (round_robin) so each course
    gets the same number of episodes; a single course gets them all.
    """
    episodes = run_episodes(
        model,
        eval_env,
        episodes=budget.episodes_per_course * course_count(eval_env),
        seed=seed,
    )
    by_course: dict[str, list[bool]] = {}

    for record in episodes:
        by_course.setdefault(str(record.get("course_id")), []).append(bool(record["success"]))

    success = {course: mean(1.0 if s else 0.0 for s in results) for course, results in by_course.items()}
    failing = sorted(c for c, rate in success.items() if rate < budget.threshold_for(c))

    return {
        "episodes": len(episodes),
        "success_by_course": success,
        "mean_success": mean(success.values()) if success else 0.0,
        "min_success": min(success.values()) if success else 0.0,
        "failing": failing,
        "passed": not failing,
    }


class CheckLog:
    COLUMNS = ("timesteps", "wall_seconds", "passed", "mean_success", "min_success", "failing", "success_by_course")

    def __init__(self, path: Path, *, append: bool = False):
        self.path = Path(path)

        if append and self.path.exists():
            return

        with self.path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(self.COLUMNS)

    def write(self, timesteps: int, wall_seconds: float, result: dict[str, Any]) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [
                    timesteps,
                    round(wall_seconds, 1),
                    result["passed"],
                    round(result["mean_success"], 4),
                    round(result["min_success"], 4),
                    ";".join(result["failing"]),
                    json.dumps({k: round(v, 4) for k, v in sorted(result["success_by_course"].items())}),
                ]
            )
