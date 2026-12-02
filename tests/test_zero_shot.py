"""Zero-shot evaluation: library selection, the oracle's rules, the generalist."""

import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from goal_grid_env.environments.configs import load_course_config  # noqa: E402
from goal_grid_env.training import library, zero_shot  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HARD = REPO / "configs" / "environments" / "hard"
SKILL_TASKS = {
    "S01_straight_open": "skills", "S02_straight_corridor": "skills", "S03_corner_left": "skills",
    "S04_corner_right": "skills", "S05_opening_wide": "skills", "S06_curriculum": "curriculum",
    "S07_detour_obstacle": "skills", "S08_diagonal_room": "skills", "S09_arrive_hold_v2": "skills",
    "S10_curriculum_3M": "curriculum", "S11_turn_around_v2": "skills",
}
TINY = ["--algorithm", "td3", "--seed", "0", "--device", "cpu",
        "--set", "learning_starts=20", "--set", "batch_size=8", "--set", "net_arch={pi: [8], qf: [8]}",
        "--set", "eval.every_steps=0", "--set", "checkpoint_every_steps=0",
        "--set", "video.train_every_episodes=0", "--set", "video.eval_every=0", "--set", "video.final_episodes=0"]


def short(source: Path, target: Path, seconds: float) -> Path:
    target.write_text(source.read_text().replace("max_episode_seconds: 60.0", f"max_episode_seconds: {seconds}")
                      .replace("max_episode_seconds: 25.0", f"max_episode_seconds: {seconds}"))

    return target


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    from goal_grid_env.training.train import main

    tmp = tmp_path_factory.mktemp("zero_shot")
    root = tmp / "runs"
    course = short(REPO / "configs" / "environments" / "grid_plus.yaml", tmp / "tiny.yaml", 0.5)

    for task, phase in SKILL_TASKS.items():
        main(["--env", str(course), "--task", task, "--phase", phase, "--run-root", str(root),
              "--total-timesteps", "40", *TINY])

    main(["--env", str(course), "--task", "G_all_skills", "--phase", "generalist", "--method", "generalist",
          "--run-root", str(root), "--check-every", "40", "--min-timesteps", "40", "--max-timesteps", "80",
          "--learned-threshold", "1.0", "--check-episodes", "1", *TINY])

    return root, tmp


def test_library_run(run_root):
    root, tmp = run_root
    course = short(HARD / "H10_L03_02.yaml", tmp / "H10_short.yaml", 1.0)
    run_dir = zero_shot.main(["run", "--method", "library", "--algorithm", "td3", "--seed", "0", "--course", str(course),
                              "--run-root", str(root), "--episodes", "2", "--video-episodes", "0",
                              "--calibration-episodes", "1"])

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "completed" and summary["episodes"] == 2
    assert math.isclose(sum(summary["skill_share"].values()), 1.0, abs_tol=1e-3)

    rows = list(csv.DictReader((run_dir / "metrics" / "selection.csv").open()))
    assert rows and rows[0]["skill"] in library.SKILLS and "score_S10" in rows[0]

    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert set(metadata["source"]["skills"]) == set(library.SKILLS)
    assert library.calibration_path(root, "td3", 0).is_file()
    assert run_dir.relative_to(root).parts[:4] == ("zero_shot", "library", "td3", "H10_L03_02")


def test_oracle_and_generalist_runs(run_root):
    root, tmp = run_root
    course = short(HARD / "H01_L01_01_wp.yaml", tmp / "H01_wp_short.yaml", 0.5)

    for method in ("oracle", "generalist_final", "generalist_best"):
        run_dir = zero_shot.main(["run", "--method", method, "--algorithm", "td3", "--seed", "0", "--course", str(course),
                                  "--run-root", str(root), "--episodes", "1", "--video-episodes", "0"])
        assert json.loads((run_dir / "summary.json").read_text())["status"] == "completed"

    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["source"]["checkpoint"].startswith("check_")  # best = a learning-check checkpoint

    index = list(csv.DictReader((root / "index.csv").open()))
    assert {r["method"] for r in index if r["phase"] == "zero_shot"} >= {"oracle", "generalist_final", "generalist_best"}


def test_suite_runs_and_skips(run_root):
    root, tmp = run_root
    course = str(short(HARD / "H03_L01_03_wp.yaml", tmp / "H03_wp_short.yaml", 0.5))
    common = ["suite", "--run-root", str(root), "--methods", "oracle,library", "--algorithms", "td3", "--seeds", "0",
              "--courses", course, "--episodes", "1", "--video-episodes", "0", "--calibration-episodes", "1", "--jobs", "2"]

    assert zero_shot.main(common) == 0
    assert len(zero_shot.completed(root)) >= 2
    assert zero_shot.main([*common, "--dry-run"]) == 0  # nothing left to do


def oracle_at(course: str, cell, yaw_deg: float, target, final_index=None):
    config = load_course_config(HARD / f"{course}.yaml")
    # With waypoints the last one is the goal (as in GoalGridTask._sample_targets).
    goal = tuple(int(v) for v in str(config.fixed_goal).split(",")) if config.fixed_goal else None
    targets = tuple(tuple(t) for t in (config.waypoints or (goal,)))
    index = targets.index(tuple(target)) if final_index is None else final_index
    xy = np.array([cell[0] * config.cell_size, cell[1] * config.cell_size, 0.0])
    task = SimpleNamespace(_config=config, _targets=targets, _target_index=index,
                           _walker_position=lambda physics: xy, _walker_yaw=lambda physics: math.radians(yaw_deg))

    return library.oracle_skill(task, None)


def test_oracle_rules_on_h10():
    # The gap cell, or the cell before it on the route: S10.
    assert oracle_at("H10_L03_02", (-2, 1), -90, (-2, -1)) == "S10"
    # Through the wide doorway between (1, 1) and (0, 1): S05.
    assert oracle_at("H10_L03_02", (1, 1), 180, (-2, 1)) == "S05"
    # The block in (-1, -1) next on the route: S07.
    assert oracle_at("H10_L03_02", (-2, -1), 0, (0, -1)) == "S07"
    # In the dead-end branch facing north, the next target behind: S11.
    assert oracle_at("H10_L03_02", (0, 0), 90, (0, -1), final_index=6) == "S11"
    # Next to the goal, which needs a hold: S09.
    assert oracle_at("H10_L03_02", (2, -1), -90, (2, -2)) == "S09"


def test_oracle_turns_and_corridors_on_h01():
    # H01: bottom corridor heading east, the route turns left at (2, -2).
    assert oracle_at("H01_L01_01", (1, -2), 0, (2, 2)) == "S03"
    assert oracle_at("H01_L01_01", (-1, -2), 0, (2, 2)) == "S02"
