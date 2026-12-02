"""The skill library: frozen skill policies, and two ways to pick one each step.

LibraryAgent (zero-shot selection): every skill proposes its deterministic
action and scores it with its own critic. Critics were trained on different
courses, so raw values are on different scales; each skill's score is
standardised by the mean and spread of its own critic on its own course
(``calibrate``). The highest standardised score acts.

OracleAgent (upper bound on composition alone): no scoring. A fixed rule reads
the course geometry around the ant (its cell, the next cells on the route to
its current target) and names the skill made for that situation, e.g. a floor
gap ahead -> S10, a narrow doorway ahead -> S06, the route turning left -> S03.

Both expose ``act(obs) -> (action, skill, scores)``; ``scores`` is None for
the oracle.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from goal_grid_env.environments import course_layout, goal_grid_geometry as geometry

from . import algorithms
from .package import CURRENT, find_runs

SKILLS = ("S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10", "S11")
NARROW_OPENING = 2.0  # metres: below this a doorway calls for S06, else S05


# --- loading ------------------------------------------------------------------


@dataclass
class Skill:
    name: str  # S01 ... S11
    run_id: str
    run_dir: Path
    model: Any
    eval_env: str
    mean: float = 0.0
    std: float = 1.0


def skill_runs(run_root: Path, algorithm: str, seed: int) -> dict[str, dict[str, Any]]:
    """The current (library) run of every skill for one algorithm and seed."""
    found: dict[str, dict[str, Any]] = {}

    for run in find_runs(run_root):
        meta = run["metadata"]

        if not run["current"] or meta.get("algorithm") != algorithm or int(meta.get("seed", -1)) != int(seed):
            continue

        name = str(meta.get("task", ""))[:3]

        if name in SKILLS:
            found[name] = run

    return found


def load_skills(run_root: Path, algorithm: str, seed: int, *, device: str = "cpu", skills=SKILLS) -> list[Skill]:
    runs = skill_runs(run_root, algorithm, seed)
    missing = [name for name in skills if name not in runs]

    if missing:
        raise SystemExit(f"No current {algorithm} seed {seed} run with checkpoints/final.zip for: {', '.join(missing)}")

    loaded = []

    for name in skills:
        run = runs[name]
        path = run["dir"] / "checkpoints" / "final.zip"
        model = algorithms.model_class(algorithm).load(path, device=device)
        loaded.append(
            Skill(
                name=name,
                run_id=run["run_id"],
                run_dir=run["dir"],
                model=model,
                eval_env=run["metadata"].get("eval_env") or run["metadata"]["env"],
            )
        )

    return loaded


# --- scoring ------------------------------------------------------------------


def propose(skill: Skill, obs) -> tuple[np.ndarray, float]:
    """The skill's deterministic action and its own critic's value of it
    (minimum over its Q-networks: two for SAC/TD3, one for DDPG)."""
    import torch

    policy = skill.model.policy
    obs_tensor, _ = policy.obs_to_tensor(obs)

    with torch.no_grad():
        action = policy._predict(obs_tensor, deterministic=True)
        values = skill.model.critic(obs_tensor, action)
        q = torch.min(torch.cat(values, dim=1)).item()

    return np.clip(action.cpu().numpy().reshape(-1), -1.0, 1.0), float(q)


def calibrate(skill: Skill, *, episodes: int = 5, seed: int = 10_000) -> tuple[float, float]:
    """Mean and spread of the skill's critic on states its own policy visits
    on its own course."""
    from goal_grid_env.environments.gymnasium import make_gym_environment

    env = make_gym_environment(difficulty=skill.eval_env, seed=seed)
    values = []

    try:
        for index in range(episodes):
            obs, _ = env.reset(seed=seed + index)

            while True:
                action, q = propose(skill, obs)
                values.append(q)
                obs, _, terminated, truncated, _ = env.step(action)

                if terminated or truncated:
                    break
    finally:
        env.close()

    mean = float(np.mean(values))
    std = float(np.std(values))

    return mean, max(std, 1e-6)


def calibration_path(run_root: Path, algorithm: str, seed: int) -> Path:
    return Path(run_root) / "zero_shot" / "_calibration" / f"{algorithm}_seed{seed}.json"


def calibrated(skills: list[Skill], path: Path, *, episodes: int = 5) -> dict[str, Any]:
    """Fill in each skill's mean/std, reusing a saved calibration made from
    the same skill runs."""
    path = Path(path)
    saved = {}

    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))

    changed = False

    for skill in skills:
        entry = saved.get(skill.name)

        if entry is None or entry.get("run_id") != skill.run_id or entry.get("episodes") != episodes:
            mean, std = calibrate(skill, episodes=episodes)
            saved[skill.name] = {"run_id": skill.run_id, "mean": mean, "std": std, "episodes": episodes}
            changed = True

        skill.mean = float(saved[skill.name]["mean"])
        skill.std = float(saved[skill.name]["std"])

    if changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        tmp.replace(path)

    return saved


@dataclass
class LibraryAgent:
    """Zero-shot selection by standardised own-critic values.

    ``switch_margin`` (in standard deviations): only change skill when the
    best beats the current one by more than this. 0 = plain argmax.
    """

    skills: list[Skill]
    switch_margin: float = 0.0
    _current: int | None = field(default=None, init=False)

    def reset(self) -> None:
        self._current = None

    def act(self, obs, task=None, physics=None):
        proposals = [propose(skill, obs) for skill in self.skills]
        scores = np.array([(q - s.mean) / s.std for (_, q), s in zip(proposals, self.skills)])
        best = int(np.argmax(scores))

        if self._current is not None and scores[best] - scores[self._current] <= self.switch_margin:
            best = self._current

        self._current = best

        return proposals[best][0], self.skills[best].name, {s.name: float(v) for s, v in zip(self.skills, scores)}


# --- the oracle ---------------------------------------------------------------


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _blocked(closed, grid_size: int, cell, step) -> bool:
    """A wall (or the arena edge) between ``cell`` and its neighbour."""
    half = geometry.half_extent(grid_size)
    other = (cell[0] + step[0], cell[1] + step[1])

    if max(abs(other[0]), abs(other[1])) > half:
        return True

    return tuple(sorted((cell, other))) in closed


def oracle_skill(task, physics) -> str:
    """The skill the course design calls for where the ant is now."""
    config = task._config
    grid_size = int(config.grid_size)
    cell_size = float(config.cell_size)
    xy = np.asarray(task._walker_position(physics))[:2]
    cell = geometry.cell_containing(xy, cell_size, grid_size)
    target = tuple(task._targets[task._target_index])
    final = task._target_index == len(task._targets) - 1
    closed = course_layout.static_closed(config)
    path = course_layout.shortest_path(closed, grid_size, cell, target) or [cell]
    upcoming = path[: 3]
    nxt = upcoming[1] if len(upcoming) > 1 else None
    gaps = {g[0] for g in config.floor_gaps}
    obstacles = {o[0] for o in config.obstacles}
    openings = {o[0]: o[1] for o in config.openings}

    if final and int(config.hold_steps) > 0 and target in upcoming[:2]:
        return "S09"

    if cell in gaps or nxt in gaps:
        return "S10"

    if nxt is not None and tuple(sorted((cell, nxt))) in openings:
        return "S06" if openings[tuple(sorted((cell, nxt)))] < NARROW_OPENING else "S05"

    if cell in obstacles or nxt in obstacles:
        return "S07"

    # Facing away from where the route goes: turn around.
    aim = geometry.cell_centre(nxt if nxt is not None else target, cell_size)
    bearing = math.degrees(math.atan2(aim[1] - xy[1], aim[0] - xy[0]))
    yaw = math.degrees(task._walker_yaw(physics))

    if nxt is not None and abs((bearing - yaw + 180.0) % 360.0 - 180.0) > 120.0:
        return "S11"

    if len(upcoming) == 3:
        first, second = _sub(upcoming[1], upcoming[0]), _sub(upcoming[2], upcoming[1])

        if first != second:
            return "S03" if first[0] * second[1] - first[1] * second[0] > 0 else "S04"

    if nxt is not None:
        step = _sub(nxt, cell)
        side = (step[1], -step[0])

        if _blocked(closed, grid_size, cell, side) and _blocked(closed, grid_size, cell, (-side[0], -side[1])):
            return "S02"

    offset = _sub(target, cell)

    if offset[0] != 0 and offset[1] != 0 and len(path) - 1 == abs(offset[0]) + abs(offset[1]):
        return "S08"

    return "S01"


@dataclass
class OracleAgent:
    skills: list[Skill]

    def __post_init__(self):
        self._by_name = {skill.name: skill for skill in self.skills}

    def reset(self) -> None:
        pass

    def act(self, obs, task=None, physics=None):
        name = oracle_skill(task, physics)
        action, _ = propose(self._by_name[name], obs)

        return action, name, None


@dataclass
class PolicyAgent:
    """A single policy (the generalist) behind the same interface."""

    model: Any
    label: str = ""

    def reset(self) -> None:
        pass

    def act(self, obs, task=None, physics=None):
        action, _ = self.model.predict(obs, deterministic=True)

        return action, self.label, None
