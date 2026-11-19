"""Tests for the multi-algorithm trainer, run bookkeeping and evaluation."""

import csv
import json
from datetime import datetime
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

from goal_grid_env.training import algorithms  # noqa: E402
from goal_grid_env.training.runs import (  # noqa: E402
    INDEX_COLUMNS,
    append_index,
    episodes_to_target,
    make_run_dir,
)
from goal_grid_env.training.train import parse_overrides  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


# --- algorithm configs ------------------------------------------------------


@pytest.mark.parametrize("name", algorithms.ALGORITHMS)
def test_every_algorithm_config_loads(name):
    config = algorithms.load_algorithm_config(name)

    assert config["algorithm"] == name
    assert config["shared_overrides"] == []


def test_shared_values_identical_across_algorithms():
    configs = [algorithms.load_algorithm_config(n) for n in algorithms.ALGORITHMS]

    for key in algorithms.SHARED_KEYS:
        assert all(c[key] == configs[0][key] for c in configs), key


def test_algorithm_specific_keys():
    sac = algorithms.load_algorithm_config("sac")
    td3 = algorithms.load_algorithm_config("td3")
    ddpg = algorithms.load_algorithm_config("ddpg")

    assert "ent_coef" in sac and "action_noise" not in sac
    assert td3["policy_delay"] == 2 and "action_noise" in td3
    assert "policy_delay" not in ddpg and "action_noise" in ddpg


def _write_configs(directory: Path, shared_extra="", algo_body="algorithm: sac\n"):
    shared = (REPO / "configs" / "algorithms" / "shared.yaml").read_text()
    (directory / "shared.yaml").write_text(shared + shared_extra)
    (directory / "sac.yaml").write_text(algo_body)


def test_unknown_algorithm_key_rejected(tmp_path):
    _write_configs(tmp_path, algo_body="algorithm: sac\npolicy_delay: 2\n")

    with pytest.raises(ValueError, match="Unknown keys in sac.yaml"):
        algorithms.load_algorithm_config("sac", tmp_path)


def test_unknown_shared_key_rejected(tmp_path):
    _write_configs(tmp_path, shared_extra="\nmystery: 1\n")

    with pytest.raises(ValueError, match="shared.yaml"):
        algorithms.load_algorithm_config("sac", tmp_path)


def test_shared_override_is_recorded_and_warns(tmp_path):
    _write_configs(tmp_path, algo_body="algorithm: sac\nlearning_rate: 0.001\n")

    with pytest.warns(UserWarning, match="overrides shared keys"):
        config = algorithms.load_algorithm_config("sac", tmp_path)

    assert config["learning_rate"] == 0.001
    assert config["shared_overrides"] == ["learning_rate"]


def test_cli_override_recorded():
    config = algorithms.load_algorithm_config("td3", overrides={"tau": 0.01})

    assert config["tau"] == 0.01
    assert config["cli_overrides"] == ["tau"]


def test_unknown_cli_override_rejected():
    with pytest.raises(ValueError, match="Unknown override"):
        algorithms.load_algorithm_config("ddpg", overrides={"policy_delay": 3})


def test_unknown_algorithm_rejected():
    with pytest.raises(ValueError, match="Unknown algorithm"):
        algorithms.load_algorithm_config("ppo")


def test_parse_overrides_nested_and_typed():
    assert parse_overrides(["learning_rate=1e-4", "eval.episodes=5", "activation=tanh"]) == {
        "learning_rate": 1e-4,
        "eval": {"episodes": 5},
        "activation": "tanh",
    }

    with pytest.raises(ValueError):
        parse_overrides(["no_equals"])


def test_action_noise_built_for_td3_and_ddpg_only():
    from stable_baselines3.common.noise import NormalActionNoise

    sac = algorithms.sb3_kwargs(algorithms.load_algorithm_config("sac"), 8)
    td3 = algorithms.sb3_kwargs(algorithms.load_algorithm_config("td3"), 8)
    ddpg = algorithms.sb3_kwargs(algorithms.load_algorithm_config("ddpg"), 8)

    assert "action_noise" not in sac
    assert isinstance(td3["action_noise"], NormalActionNoise)
    assert isinstance(ddpg["action_noise"], NormalActionNoise)
    assert td3["policy_kwargs"]["net_arch"] == sac["policy_kwargs"]["net_arch"]


# --- run bookkeeping --------------------------------------------------------


def test_episodes_to_target():
    assert episodes_to_target([True] * 3, rate=0.8, window=5) is None
    assert episodes_to_target([False, True, True, True, True, True], rate=0.8, window=5) == 5
    assert episodes_to_target([False] * 5 + [True] * 5, rate=0.8, window=5) == 9
    assert episodes_to_target([], rate=0.8, window=5) is None

    with pytest.raises(ValueError):
        episodes_to_target([True], rate=0.8, window=0)


def test_run_dir_layout_and_unique(tmp_path):
    now = datetime(2026, 11, 18, 12, 0, 0)
    first = make_run_dir(tmp_path, phase="skills", algorithm="sac", task="skills/S01", seed=2, now=now)
    second = make_run_dir(tmp_path, phase="skills", algorithm="sac", task="skills/S01", seed=2, now=now)

    assert first.relative_to(tmp_path) == Path("skills/sac/skills__S01/seed_2/20261118-120000")
    assert second != first

    for sub in ("metrics", "checkpoints", "eval"):
        assert (first / sub).is_dir()


def test_index_header_written_once(tmp_path):
    append_index(tmp_path, {"phase": "skills", "seed": 0})
    append_index(tmp_path, {"phase": "hard", "seed": 1, "ignored": "x"})

    with (tmp_path / "index.csv").open() as file:
        rows = list(csv.reader(file))

    assert rows[0] == list(INDEX_COLUMNS)
    assert len(rows) == 3


# --- end to end -------------------------------------------------------------


@pytest.fixture
def short_course(tmp_path):
    """grid_plus with 1 s episodes, loaded by path."""
    text = (REPO / "configs" / "environments" / "grid_plus.yaml").read_text()
    text = text.replace("max_episode_seconds: 25.0", "max_episode_seconds: 1.0")
    path = tmp_path / "grid_plus_short.yaml"
    path.write_text(text)

    return path


def _train(tmp_path, course, algorithm):
    from goal_grid_env.training.train import main

    return main(
        [
            "--env", str(course),
            "--algorithm", algorithm,
            "--seed", "0",
            "--phase", "dev",
            "--run-root", str(tmp_path / "runs"),
            "--total-timesteps", "120",
            "--device", "cpu",
            "--set", "learning_starts=40",
            "--set", "batch_size=16",
            "--set", "eval.every_steps=60",
            "--set", "eval.episodes=2",
            "--set", "checkpoint_every_steps=60",
            "--set", "target_success.window=2",
            "--set", "net_arch={pi: [32], qf: [32]}",
        ]
    )


@pytest.mark.parametrize("algorithm", algorithms.ALGORITHMS)
def test_train_smoke_writes_every_artifact(tmp_path, short_course, algorithm):
    run_dir = _train(tmp_path, short_course, algorithm)

    assert run_dir.relative_to(tmp_path / "runs").parts[:4] == (
        "dev", algorithm, "grid_plus_short", "seed_0",
    )

    for name in ("metadata.json", "summary.json", "course.yaml", "checkpoints/final.zip"):
        assert (run_dir / name).is_file(), name

    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["algorithm"] == algorithm
    assert "--algorithm" in metadata["command"]
    assert metadata["algorithm_config"]["net_arch"] == {"pi": [32], "qf": [32]}
    assert metadata["course_config"]["max_episode_seconds"] == 1.0

    with (run_dir / "metrics" / "monitor.csv").open() as file:
        episodes = list(csv.DictReader(file))

    # 1 s episodes at 0.025 s control steps: 40 steps each, so 3 in 120.
    assert len(episodes) == 3
    assert {"success", "termination_reason", "goal_i", "goal_j"} <= set(episodes[0])

    with (run_dir / "metrics" / "eval.csv").open() as file:
        evals = list(csv.DictReader(file))

    assert [int(row["timesteps"]) for row in evals] == [60, 120]

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "completed"
    assert summary["timesteps"] == 120
    assert summary["episodes"] == 3

    with (tmp_path / "runs" / "index.csv").open() as file:
        index = list(csv.DictReader(file))

    assert index[-1]["algorithm"] == algorithm
    assert index[-1]["status"] == "completed"


def test_critic_count_matches_algorithm(short_course):
    from goal_grid_env.environments.gymnasium import make_gym_environment

    env = make_gym_environment(difficulty=str(short_course), embodiment="ant", seed=0)
    counts = {}

    for name in algorithms.ALGORITHMS:
        config = algorithms.load_algorithm_config(
            name, overrides={"buffer_size": 1000, "net_arch": {"pi": [8], "qf": [8]}}
        )
        model = algorithms.build_model(config, env, seed=0, device="cpu")
        counts[name] = len(model.critic.q_networks)

    env.close()

    assert counts == {"sac": 2, "td3": 2, "ddpg": 1}


def test_evaluate_is_deterministic_and_supports_zero_shot(tmp_path, short_course):
    from goal_grid_env.training.evaluate import main as evaluate

    run_dir = _train(tmp_path, short_course, "sac")
    first = evaluate([str(run_dir), "--episodes", "3", "--device", "cpu"])
    second = evaluate([str(run_dir), "--episodes", "3", "--device", "cpu"])

    a = json.loads((first / "evaluation.json").read_text())
    b = json.loads((second / "evaluation.json").read_text())
    assert first != second
    assert a["summary"] == b["summary"]
    assert a["config"]["zero_shot"] is False

    with (first / "evaluation_episodes.csv").open() as file:
        rows = list(csv.DictReader(file))

    assert [int(r["seed"]) for r in rows] == [10000, 10001, 10002]

    other = evaluate([str(run_dir), "--env", "grid_open", "--episodes", "1", "--device", "cpu"])
    config = json.loads((other / "evaluation.json").read_text())["config"]
    assert config["zero_shot"] is True
    assert config["env"] == "grid_open"


def test_scientific_notation_becomes_a_number(tmp_path):
    _write_configs(tmp_path, algo_body="algorithm: sac\n")
    text = (tmp_path / "shared.yaml").read_text().replace("learning_rate: 0.0003", "learning_rate: 3e-4")
    (tmp_path / "shared.yaml").write_text(text)

    config = algorithms.load_algorithm_config("sac", tmp_path)

    assert config["learning_rate"] == pytest.approx(3e-4)
    assert isinstance(config["buffer_size"], int)


def test_mixture_course_trains_and_freezes_its_courses(tmp_path):
    source = REPO / "tests" / "courses"

    for name in ("corridor", "gap", "obstacle"):
        text = (source / f"{name}.yaml").read_text()
        (tmp_path / f"{name}.yaml").write_text(
            text.replace("max_episode_seconds: 25.0", "max_episode_seconds: 1.0")
        )

    course = tmp_path / "mixture.yaml"
    course.write_text((source / "mixture.yaml").read_text())
    run_dir = _train(tmp_path, course, "sac")

    frozen = sorted(p.name for p in (run_dir / "courses").iterdir())
    assert frozen == ["00_corridor.yaml", "01_gap.yaml", "02_obstacle.yaml"]

    with (run_dir / "metrics" / "monitor.csv").open() as file:
        rows = list(csv.DictReader(file))

    assert rows and all(row["course_id"] for row in rows)


def test_evaluation_reports_success_per_course():
    from goal_grid_env.training.evaluation import summarize

    records = [
        {"course_id": "a", "success": True, "return": 1.0, "length": 5},
        {"course_id": "a", "success": False, "return": 0.0, "length": 9},
        {"course_id": "b", "success": True, "return": 1.0, "length": 4},
    ]
    summary = summarize(records)

    assert summary["by_course"]["a"] == {"episodes": 2, "success_rate": 0.5}
    assert summary["by_course"]["b"]["success_rate"] == 1.0
