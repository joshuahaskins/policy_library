"""Follow-up experiments: mixture shared settings, diagnostics, retention, fixes."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from goal_grid_env.environments.configs import load_course_config, load_mixture_layouts  # noqa: E402
from goal_grid_env.training import diagnostics  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TINY = ["--algorithm", "td3", "--seed", "0", "--device", "cpu",
        "--set", "learning_starts=20", "--set", "batch_size=8", "--set", "net_arch={pi: [16, 16, 16], qf: [16, 16, 16]}",
        "--set", "eval.every_steps=0", "--set", "checkpoint_every_steps=0",
        "--set", "video.train_every_episodes=0", "--set", "video.eval_every=0", "--set", "video.final_episodes=0"]


def test_mixture_shared_sets_one_episode_clock(tmp_path):
    config = load_course_config(REPO / "configs" / "environments" / "followup" / "H06_wp_replay.yaml")
    layouts = load_mixture_layouts(config)

    assert len(layouts) == 12 and {l.max_episode_seconds for l in layouts} == {60.0}
    assert dict(config.mixture)[str(REPO / "configs" / "environments" / "hard" / "H06_L02_02_wp.yaml")] == 11.0

    bad = tmp_path / "bad.yaml"
    bad.write_text("mixture:\n  shared: {goal_radius: 2.0}\n  courses: [skills/S01_straight_open.yaml]\n")
    with pytest.raises(ValueError, match="mixture.shared"):
        load_course_config(bad)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """Short courses, a two-course probe mixture, and a tiny generalist."""
    from goal_grid_env.training.train import main

    tmp = tmp_path_factory.mktemp("followup")
    envs = REPO / "configs" / "environments"

    def short(source, name, seconds="0.5"):
        text = Path(source).read_text()
        for limit in ("25.0", "60.0"):
            text = text.replace(f"max_episode_seconds: {limit}", f"max_episode_seconds: {seconds}")
        path = tmp / name
        path.write_text(text)
        return path

    s01 = short(envs / "skills" / "S01_straight_open.yaml", "S01.yaml")
    s02 = short(envs / "skills" / "S02_straight_corridor.yaml", "S02.yaml")
    hard = short(envs / "hard" / "H06_L02_02_wp.yaml", "H06.yaml")
    probe = tmp / "probe.yaml"
    probe.write_text(f"meta: {{id: probe}}\nmixture:\n  sampling: round_robin\n  courses:\n"
                     f"    - {{path: {s01}}}\n    - {{path: {s02}}}\n")
    root = tmp / "runs"
    main(["--env", str(probe), "--task", "G_all_skills", "--phase", "generalist", "--method", "generalist",
          "--run-root", str(root), "--check-every", "40", "--min-timesteps", "40", "--max-timesteps", "80",
          "--learned-threshold", "1.0", "--check-episodes", "1", *TINY])

    return root, hard, probe


def _finetune(root, hard, probe, task, *extra, steps="120"):
    from goal_grid_env.training.train import main

    return main(["--env", str(hard), "--task", task, "--phase", "followup_ft", "--method", "generalist",
                 "--run-root", str(root), "--total-timesteps", steps, "--init-from", "generalist_best",
                 "--set", f"probe_env={probe}", "--set", "diagnostics_every_steps=40",
                 "--set", "retention_every_steps=60", "--set", "retention_episodes=1", *TINY, *extra])


def test_diagnostics_and_retention_logged(setup):
    root, hard, probe = setup
    run_dir = _finetune(root, hard, probe, "baseline")

    rows = list(csv.DictReader((run_dir / "metrics" / "diagnostics.csv").open()))
    assert [int(r["timesteps"]) for r in rows][:1] == [0] and len(rows) >= 3
    first = rows[0]
    assert float(first["course_action_drift"]) == 0.0 and float(first["skills_action_drift"]) == 0.0
    assert 0.0 <= float(first["actor_dormant"]) <= 1.0 and int(first["critic_srank"]) >= 1
    assert float(rows[-1]["course_action_drift"]) > 0.0  # the actor moved

    retention = list(csv.DictReader((run_dir / "metrics" / "retention.csv").open()))
    assert int(retention[0]["timesteps"]) == 0 and len(retention) >= 2
    assert {"mean_success", "S01_straight_open", "S02_straight_corridor"} <= set(retention[0])

    probes = np.load(run_dir / "metrics" / "probe.npz")
    assert probes["course_states"].shape[1] == probes["skills_states"].shape[1]


def test_lower_learning_rate_reaches_the_loaded_model(setup):
    from goal_grid_env.training import algorithms
    from goal_grid_env.training.train import _initial_model, build_parser

    root, hard, probe = setup
    args = build_parser().parse_args(["--env", str(hard), "--run-root", str(root), *TINY[:6],
                                      "--init-from", "generalist_best"])
    config = algorithms.load_algorithm_config("td3", overrides={"learning_rate": 3e-5, "learning_starts": 20})
    from goal_grid_env.environments.gymnasium import make_gym_environment

    env = make_gym_environment(difficulty=str(hard), seed=0)
    model, source = _initial_model(args, config, env)

    assert model.lr_schedule(1.0) == pytest.approx(3e-5) and model.num_timesteps == 0
    assert source["checkpoint"].startswith("check_")
    env.close()


def _params(module):
    return [p.detach().clone() for p in module.parameters()]


def test_freeze_layers_keeps_early_layers(setup):
    from goal_grid_env.training import algorithms

    root, hard, probe = setup
    run_dir = _finetune(root, hard, probe, "freeze", "--freeze-layers", "2")
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert "actor.layer0" in metadata["frozen_layers"] and "critic1.layer1" in metadata["frozen_layers"]

    start = algorithms.model_class("td3").load(Path(metadata["init_from"]["run"]).name and
                                              next((root / "generalist").rglob("check_*.zip")), device="cpu")
    end = algorithms.model_class("td3").load(run_dir / "checkpoints" / "final.zip", device="cpu")
    first, second, third = diagnostics._hidden_linears(start.actor.mu)
    efirst, esecond, ethird = diagnostics._hidden_linears(end.actor.mu)

    assert all(np.allclose(a, b) for a, b in zip(_params(first), _params(efirst)))
    assert all(np.allclose(a, b) for a, b in zip(_params(second), _params(esecond)))
    assert not all(np.allclose(a, b) for a, b in zip(_params(third), _params(ethird)))


def test_actor_warmup_then_release(setup):
    root, hard, probe = setup
    run_dir = _finetune(root, hard, probe, "warmup", "--actor-warmup-steps", "80", steps="160")
    rows = list(csv.DictReader((run_dir / "metrics" / "diagnostics.csv").open()))
    drift = {int(r["timesteps"]): float(r["course_action_drift"]) for r in rows}

    assert all(v == 0.0 for t, v in drift.items() if t < 80)  # actor fixed: same actions
    assert max(v for t, v in drift.items() if t >= 120) > 0.0  # released


def test_init_from_named_run(setup):
    from goal_grid_env.training.train import main

    root, hard, probe = setup
    run_dir = main(["--env", str(hard), "--task", "relearn", "--phase", "followup_relearn", "--method", "generalist",
                    "--run-root", str(root), "--total-timesteps", "40", "--init-from", "run:followup_ft/baseline", *TINY])
    metadata = json.loads((run_dir / "metadata.json").read_text())

    assert metadata["init_from"]["run"].startswith("followup_ft/td3/baseline/seed_0/")

    with pytest.raises(SystemExit, match="no completed"):
        main(["--env", str(hard), "--task", "x", "--phase", "followup_relearn", "--run-root", str(root),
              "--total-timesteps", "40", "--init-from", "run:followup_ft/nothing", *TINY])


def test_followup_experiments_load():
    from goal_grid_env.training import launch

    ft = launch.load_experiment(REPO / "configs" / "experiments" / "followup_ft.yaml")
    jobs = {j.task: j for j in launch.build_jobs(ft, algorithm="all")}
    assert len(jobs) == 10 and {j.algorithm for j in launch.build_jobs(ft, algorithm="all")} == {"td3"}
    command = launch.train_command(jobs["H06_wp__ft_critic_warmup"], ft, run_root=Path("runs"), device="cuda")
    assert command[command.index("--actor-warmup-steps") + 1] == "100000"

    relearn = launch.load_experiment(REPO / "configs" / "experiments" / "followup_relearn.yaml")
    jobs = {j.task: j for j in launch.build_jobs(relearn, algorithm="all")}
    assert len(jobs) == 12
    command = launch.train_command(jobs["S07__ft_collapsed"], relearn, run_root=Path("runs"), device="cuda")
    assert command[command.index("--init-from") + 1] == "run:hard/H06_wp__generalist_ft"


def test_init_seed_cycle_shares_source_networks(setup):
    from goal_grid_env.training.train import main

    root, hard, probe = setup
    args = [a for a in TINY]
    args[args.index("--seed") + 1] = "2"  # 2 mod 2 = 0: starts from the seed-0 generalist
    run_dir = main(["--env", str(hard), "--task", "cycle", "--phase", "followup_relearn", "--method", "generalist",
                    "--run-root", str(root), "--total-timesteps", "40", "--init-from", "generalist_best",
                    "--init-seed-cycle", "2", *args])
    metadata = json.loads((run_dir / "metadata.json").read_text())

    assert metadata["seed"] == 2 and metadata["init_from"]["source_seed"] == 0
    assert "/seed_0/" in metadata["init_from"]["run"]


def test_s07_extension_experiment():
    from goal_grid_env.training import launch

    experiment = launch.load_experiment(REPO / "configs" / "experiments" / "followup_relearn_s07.yaml")
    jobs = launch.build_jobs(experiment, algorithm="all")
    assert len(jobs) == 3 * 9
    job = next(j for j in jobs if j.task == "S07__ft_collapsed" and j.seed == 7)
    command = launch.train_command(job, experiment, run_root=Path("runs"), device="cuda")
    assert command[command.index("--init-seed-cycle") + 1] == "3" and command[command.index("--seed") + 1] == "7"
