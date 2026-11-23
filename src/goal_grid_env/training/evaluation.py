"""Deterministic rollouts on fixed seeds, shared by training and evaluate.py.

Episode k is reset with seed `seed + k`, so every run, algorithm and method
faces the same sequence of starts and goals.
"""

from __future__ import annotations

from statistics import mean
from typing import Any

import numpy as np

from goal_grid_env.utils.evaluation import summarize_by_direction

# Episode-end info keys kept per episode.
EPISODE_KEYS = (
    "course_id",
    "success",
    "termination_reason",
    "completion",
    "goal_i",
    "goal_j",
    "goal_distance",
    "x_position",
    "y_position",
    "z_position",
    "distance_from_start",
    "start_x",
    "start_y",
    "start_yaw",
    "start_i",
    "start_j",
    "waypoints_reached",
    "waypoint_count",
    "heading_error",
    "episode_seconds",
)


def run_episodes(
    model,
    env,
    *,
    episodes: int,
    seed: int,
    deterministic: bool = True,
) -> list[dict[str, Any]]:
    """Roll out `episodes` episodes on a gymnasium env (not a VecEnv)."""
    records = []

    for index in range(episodes):
        episode_seed = int(seed) + index
        obs, info = env.reset(seed=episode_seed)
        total = 0.0
        length = 0

        while True:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            length += 1

            if terminated or truncated:
                break

        record = {"episode": index, "seed": episode_seed, "return": total, "length": length}

        for key in EPISODE_KEYS:
            value = info.get(key)

            if isinstance(value, np.generic):
                value = value.item()

            record[key] = value

        record["success"] = bool(record.get("success") or False)
        records.append(record)

    return records


def _stats(values):
    values = [float(v) for v in values]

    return {"mean": mean(values), "min": min(values), "max": max(values)}


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"episodes": 0, "success_rate": None}

    reasons: dict[str, int] = {}

    for record in records:
        key = str(record.get("termination_reason"))
        reasons[key] = reasons.get(key, 0) + 1

    summary = {
        "episodes": len(records),
        "success_rate": mean(1.0 if r["success"] else 0.0 for r in records),
        "return": _stats(r["return"] for r in records),
        "length": _stats(r["length"] for r in records),
        "termination_reasons": reasons,
    }
    by_direction = summarize_by_direction(records)

    if by_direction:
        summary["by_direction"] = by_direction

    courses = sorted({str(r.get("course_id")) for r in records if r.get("course_id") is not None})

    if len(courses) > 1:
        # A generalist mixture: success per skill course is the number that
        # matters, not the blend.
        summary["by_course"] = {
            name: {
                "episodes": sum(1 for r in records if str(r.get("course_id")) == name),
                "success_rate": mean(
                    1.0 if r["success"] else 0.0
                    for r in records
                    if str(r.get("course_id")) == name
                ),
            }
            for name in courses
        }

    return summary
