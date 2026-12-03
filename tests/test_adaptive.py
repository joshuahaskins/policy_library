"""Tests for the adaptive training budget and the generalist configs."""

import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

from goal_grid_env.training.adaptive import AdaptiveBudget, parse_thresholds  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COURSES = REPO / "tests" / "courses"


def test_budget_schedule_and_stopping():
    budget = AdaptiveBudget(min_timesteps=5, check_every=1, max_timesteps=8)

    assert [budget.next_target(t) for t in (0, 1, 4, 7, 8)] == [1, 2, 5, 8, 8]
    assert budget.should_stop(3, passed=True) is None          # learned, but before the minimum
    assert budget.should_stop(5, passed=True) == "learned"
    assert budget.should_stop(6, passed=False) is None
    assert budget.should_stop(8, passed=False) == "max_timesteps"

    with pytest.raises(ValueError):
        AdaptiveBudget(min_timesteps=10, check_every=1, max_timesteps=5)


def test_per_course_thresholds():
    budget = AdaptiveBudget(min_timesteps=1, check_every=1, max_timesteps=1, threshold=0.8,
                            thresholds=parse_thresholds(["S10_floor_gap_v2=0.6"]))

    assert budget.threshold_for("S10_floor_gap_v2") == 0.6
    assert budget.threshold_for("S01_straight_open") == 0.8

    with pytest.raises(ValueError):
        parse_thresholds(["no_equals"])


def short(tmp_path, name, seconds=0.5):
    text = (COURSES / f"{name}.yaml").read_text()
    path = tmp_path / f"{name}.yaml"
    path.write_text(text.replace("max_episode_seconds: 25.0", f"max_episode_seconds: {seconds}"))

    return path


def _train(tmp_path, env, *extra):
    from goal_grid_env.training.train import main

    return main([
        "--env", str(env), "--algorithm", "td3", "--seed", "0", "--phase", "dev",
        "--run-root", str(tmp_path / "runs"), "--device", "cpu",
        "--set", "learning_starts=20", "--set", "batch_size=8", "--set", "net_arch={pi: [8], qf: [8]}",
        "--set", "eval.every_steps=0", "--set", "checkpoint_every_steps=0",
        "--set", "video.train_every_episodes=0", "--set", "video.eval_every=0", "--set", "video.final_episodes=0",
        "--check-episodes", "1", *extra,
    ])


def test_runs_to_the_maximum_when_never_learned(tmp_path):
    run_dir = _train(tmp_path, short(tmp_path, "corridor"),
                     "--check-every", "40", "--min-timesteps", "80", "--max-timesteps", "160",
                     "--learned-threshold", "1.0")
    summary = json.loads((run_dir / "summary.json").read_text())

    with (run_dir / "metrics" / "checks.csv").open() as file:
        checks = list(csv.DictReader(file))

    assert summary["timesteps"] == 160
    assert summary["stop_reason"] == "max_timesteps"
    assert summary["learned_at"] is None
    assert [int(c["timesteps"]) for c in checks] == [40, 80, 120, 160]
    assert sorted(p.name for p in (run_dir / "checkpoints").glob("check_*.zip"))[-1] == "check_000000160.zip"

    # One monitor file across all four learn() chunks: 160 steps of 20-step episodes.
    with (run_dir / "metrics" / "monitor.csv").open() as file:
        episodes = list(csv.DictReader(file))

    assert [int(e["episode"]) for e in episodes] == list(range(1, 9))


def test_stops_at_the_minimum_once_learned(tmp_path):
    run_dir = _train(tmp_path, short(tmp_path, "corridor"),
                     "--check-every", "40", "--min-timesteps", "80", "--max-timesteps", "400",
                     "--learned-threshold", "0.0")
    summary = json.loads((run_dir / "summary.json").read_text())

    # Passes at the first check (40) but keeps going to the minimum.
    assert summary["learned_at"] == 40
    assert summary["timesteps"] == 80
    assert summary["stop_reason"] == "learned"


def test_check_scores_every_course_of_a_mixture(tmp_path):
    for name in ("corridor", "gap", "obstacle"):
        short(tmp_path, name)

    mixture = tmp_path / "mixture.yaml"
    mixture.write_text((COURSES / "mixture.yaml").read_text().replace("weight: 2", "weight: 1"))
    run_dir = _train(tmp_path, mixture, "--check-every", "40", "--max-timesteps", "40", "--check-episodes", "2")

    with (run_dir / "metrics" / "checks.csv").open() as file:
        check = next(csv.DictReader(file))

    assert sorted(json.loads(check["success_by_course"])) == ["corridor", "gap", "obstacle"]


def test_generalist_experiment_and_courses():
    from goal_grid_env.environments.configs import load_course_config
    from goal_grid_env.training import launch

    experiment = launch.load_experiment(REPO / "configs" / "experiments" / "generalist.yaml")
    skills = launch.load_experiment(REPO / "configs" / "experiments" / "skills.yaml")
    latest = sorted(t["env"] for t in skills["tasks"])
    every = load_course_config("generalist/G_all_skills")

    # The generalist trains on exactly the library's latest skill courses.
    assert sorted(Path(entry).stem for entry, _ in every.mixture) == sorted(Path(e).name for e in latest)
    assert len(load_course_config("generalist/G_no_S10").mixture) == 10

    job = launch.build_jobs(experiment, algorithm="sac", tasks=["G_all_skills"], seeds=[0])[0]
    command = " ".join(launch.train_command(job, experiment, run_root=Path("runs"), device="cuda"))

    assert "--max-timesteps 15000000 --min-timesteps 5000000 --check-every 1000000" in command
    assert "net_arch={pi: [256, 256, 256], qf: [256, 256, 256]}" in command


def test_plateau_rule():
    from goal_grid_env.training.adaptive import AdaptiveBudget

    budget = AdaptiveBudget(min_timesteps=1_000_000, check_every=500_000, max_timesteps=5_000_000,
                            threshold=1.0, patience=3, min_delta=0.05)

    assert not budget.plateaued([0.1, 0.2, 0.3])                 # too few checks
    assert not budget.plateaued([0.1, 0.12, 0.13, 0.16])         # 0.16 >= 0.1 + 0.05: still improving
    assert budget.plateaued([0.5, 0.52, 0.48, 0.53])             # best recent 0.53 < 0.5 + 0.05
    assert budget.plateaued([0.0, 0.0, 0.0, 0.0])                # never started
    assert budget.should_stop(2_000_000, False, [0.0] * 4) == "plateau"
    assert budget.should_stop(500_000, False, [0.0] * 4) is None  # before the minimum
    assert budget.should_stop(2_000_000, False, [0.1, 0.2, 0.3, 0.4]) is None
    assert budget.should_stop(5_000_000, False, [0.1, 0.2, 0.3, 0.4]) == "max_timesteps"
    assert budget.describe()["patience"] == 3


def test_long_and_nowp_experiments():
    from pathlib import Path

    from goal_grid_env.training import launch

    repo = Path(__file__).resolve().parents[1]
    long = launch.load_experiment(repo / "configs" / "experiments" / "hard_long.yaml")
    jobs = launch.build_jobs(long, algorithm="all")
    assert len(jobs) == 2 * 10 * 3 and {j.algorithm for j in jobs} == {"td3"}
    command = launch.train_command(next(j for j in jobs if j.task == "H10_wp__library_learner"), long,
                                   run_root=Path("runs"), device="cuda")
    assert command[command.index("--patience") + 1] == "3" and command[command.index("--max-timesteps") + 1] == "5000000"
    assert command[command.index("--learned-threshold") + 1] == "1.0"

    nowp = launch.load_experiment(repo / "configs" / "experiments" / "hard_nowp.yaml")
    jobs = launch.build_jobs(nowp, algorithm="all")
    assert len(jobs) == 4 * 10 * 3
    assert all("_wp" not in j.env for j in jobs)


def test_stops_at_a_plateau(tmp_path):
    # Never succeeds, so with patience 2 it stops at the third check (past the minimum).
    run_dir = _train(tmp_path, short(tmp_path, "corridor"),
                     "--check-every", "40", "--min-timesteps", "40", "--max-timesteps", "400",
                     "--learned-threshold", "1.0", "--patience", "2")
    summary = json.loads((run_dir / "summary.json").read_text())

    assert summary["stop_reason"] == "plateau" and summary["timesteps"] == 120
    assert summary["adaptive"]["patience"] == 2
