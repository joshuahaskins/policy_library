"""Evaluation metric writers.

Rollout scripts collect one dictionary per episode. This module summarizes
those episode records with comparable mean/min/max statistics and writes both
CSV and JSON artifacts for later plotting or analysis.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any


def summarize_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        return {}

    def values(name: str, default=None):
        if default is None:
            return [float(episode[name]) for episode in episodes]

        return [float(episode.get(name, default)) for episode in episodes]

    def stats(name: str, default=None):
        series = values(name, default)

        return {
            "mean": mean(series),
            "min": min(series),
            "max": max(series),
        }

    return {
        "episodes": len(episodes),
        "return": stats("return"),
        "length": stats("length"),
        "distance_from_start": stats("distance_from_start"),
        "forward_distance": stats("forward_distance"),
        "forward_velocity": stats("forward_velocity"),
        "completion": stats("completion"),
        "episode_seconds": stats("episode_seconds"),
        "start_x": stats("start_x", 0.0),
        "start_y": stats("start_y", 0.0),
        "start_z": stats("start_z", 0.0),
        "start_yaw": stats("start_yaw", 0.0),
        "success_rate": mean(
            1.0 if episode["success"] else 0.0
            for episode in episodes
        ),
        "obstacle_contact_rate": mean(
            1.0 if episode.get("obstacle_contact", False) else 0.0
            for episode in episodes
        ),
    }


def write_episode_csv(
    path: Path,
    episodes: list[dict[str, Any]],
) -> Path:
    if not episodes:
        return path

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(episodes[0].keys()),
        )
        writer.writeheader()
        writer.writerows(episodes)

    return path


def write_evaluation_json(
    path: Path,
    episodes: list[dict[str, Any]],
    summary: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> Path:
    """Write the summary, the per-episode records, and how they were made.

    ``config`` records the settings the numbers depend on -- reward mode,
    deterministic or sampled actions, start perturbations -- so two result
    files are never compared without knowing they are comparable.
    """
    payload: dict[str, Any] = {
        "summary": summary,
        "episodes": episodes,
    }

    if config is not None:
        payload["config"] = config

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            indent=2,
            sort_keys=True,
        )
        file.write("\n")

    return path

def summarize_by_direction(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Break the outcome down per goal direction.

    An aggregate success rate hides the failure mode this exists to catch: a
    policy that has learned "walk forward" rather than "walk to the goal"
    scores well on whichever direction the spawn heading favours and near
    zero elsewhere, and averages out to something that looks like uniform
    mediocrity. The spread between the best and worst direction is the number
    that tells them apart.

    Returns an empty dict for runs with no goal information, so the corridor
    experiments are unaffected.
    """
    from goal_grid_env.environments import goal_grid_geometry

    grouped: dict[str, list[dict[str, Any]]] = {}

    for episode in episodes:
        if "goal_i" not in episode or "goal_j" not in episode:
            continue

        cell = (int(episode["goal_i"]), int(episode["goal_j"]))
        grouped.setdefault(goal_grid_geometry.goal_name(cell), []).append(
            episode
        )

    if not grouped:
        return {}

    per_direction = {}

    for name, group in sorted(grouped.items()):
        successes = sum(1 for e in group if e.get("success"))
        per_direction[name] = {
            "episodes": len(group),
            "successes": successes,
            "success_rate": successes / len(group),
            "mean_return": mean(float(e["return"]) for e in group),
            "mean_length": mean(float(e["length"]) for e in group),
        }

    rates = [entry["success_rate"] for entry in per_direction.values()]
    counts = [entry["episodes"] for entry in per_direction.values()]

    return {
        "per_direction": per_direction,
        "best_direction_success_rate": max(rates),
        "worst_direction_success_rate": min(rates),
        # The bias readout. 0.0 means every direction is equally solved;
        # near 1.0 means some directions are solved and others are not.
        "direction_spread": max(rates) - min(rates),
        # Stated so a reader can see whether the rates are comparable at all.
        # Stratified evaluation makes these equal (or off by one).
        "balanced": max(counts) - min(counts) <= 1,
    }


def format_direction_table(summary: dict[str, Any]) -> str:
    """Render the per-direction breakdown for a terminal."""
    per_direction = summary.get("per_direction")

    if not per_direction:
        return ""

    lines = [
        f"  {'direction':<12} {'n':>4} {'success':>8} {'rate':>7} "
        f"{'mean ret':>9} {'mean len':>9}",
    ]

    for name, entry in per_direction.items():
        lines.append(
            f"  {name:<12} {entry['episodes']:>4} "
            f"{entry['successes']:>8} {entry['success_rate']:>6.1%} "
            f"{entry['mean_return']:>9.3f} {entry['mean_length']:>9.1f}"
        )

    lines.append(
        f"  spread (best - worst): {summary['direction_spread']:.1%}"
    )

    if not summary.get("balanced", True):
        lines.append(
            "  WARNING: unequal episode counts; rates are not directly "
            "comparable. Use --balance-goals."
        )

    return "\n".join(lines)
