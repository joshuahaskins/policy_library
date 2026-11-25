"""Tests for the launcher (experiment file, job queue, scheduler) and video."""

import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

from goal_grid_env.training import launch  # noqa: E402
from goal_grid_env.training.runs import append_index  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COURSES = REPO / "tests" / "courses"


def short_course(tmp_path, name="corridor", seconds=1.0):
    text = (COURSES / f"{name}.yaml").read_text()
    path = tmp_path / f"{name}_short.yaml"
    path.write_text(text.replace("max_episode_seconds: 25.0", f"max_episode_seconds: {seconds}"))

    return path


def experiment_file(tmp_path, *, tasks, seeds=(0, 1), algorithms=("sac", "td3", "ddpg"), extra=""):
    lines = [
        "name: test",
        "phase: dev",
        f"algorithms: [{', '.join(algorithms)}]",
        f"seeds: [{', '.join(str(s) for s in seeds)}]",
        "wandb: {project: null}",
        "total_timesteps: 60",
        "set:",
        "  - learning_starts=20",
        "  - batch_size=8",
        "  - eval.every_steps=0",
        "  - checkpoint_every_steps=0",
        "  - 'net_arch={pi: [8], qf: [8]}'",
        "  - video.train_every_episodes=0",
        "  - video.eval_every=0",
        "  - video.final_episodes=0",
        "tasks:",
    ]
    lines += [f"  - {{task: {name}, env: {env}}}" for name, env in tasks]
    path = tmp_path / "experiment.yaml"
    path.write_text("\n".join(lines) + "\n" + extra)

    return path


# --- experiment file and queue ------------------------------------------------


def test_repo_experiment_lists_every_skill_course():
    """One task per skill (its latest version), each pointing at a real course."""
    from goal_grid_env.environments.configs import load_course_config

    experiment = launch.load_experiment(launch.DEFAULT_EXPERIMENT)
    skill_dir = REPO / "configs" / "environments" / "skills"
    skills = sorted({p.stem.split("_")[0] for p in skill_dir.glob("*.yaml")})
    tasks = experiment["tasks"]

    assert sorted(t["task"].split("_")[0] for t in tasks) == skills

    for task in tasks:
        config = load_course_config(task["env"])
        assert config.course_id == task["task"]

        # The latest version of that skill.
        versions = sorted(skill_dir.glob(f"{task['task'].split('_')[0]}_*.yaml"))
        latest = max(load_course_config(str(p)).course_version for p in versions)
        assert config.course_version == latest

    assert experiment["wandb"]["project"] == "skill-library"


def test_jobs_are_seed_major_and_all_expands(tmp_path):
    path = experiment_file(tmp_path, tasks=[("a", "x"), ("b", "y")])
    experiment = launch.load_experiment(path)
    jobs = launch.build_jobs(experiment, algorithm="all")

    assert len(jobs) == 2 * 2 * 3
    assert [(j.seed, j.task, j.algorithm) for j in jobs[:4]] == [
        (0, "a", "sac"), (0, "a", "td3"), (0, "a", "ddpg"), (0, "b", "sac"),
    ]

    only = launch.build_jobs(experiment, algorithm="td3", tasks=["b"], seeds=["1"])
    assert [(j.algorithm, j.task, j.seed) for j in only] == [("td3", "b", 1)]

    with pytest.raises(ValueError, match="Unknown task"):
        launch.build_jobs(experiment, algorithm="sac", tasks=["nope"])

    with pytest.raises(ValueError, match="Unknown algorithm"):
        launch.build_jobs(experiment, algorithm="ppo")


def test_bad_experiment_files_are_rejected(tmp_path):
    path = experiment_file(tmp_path, tasks=[("a", "x"), ("a", "y")])

    with pytest.raises(ValueError, match="Duplicate"):
        launch.load_experiment(path)

    path.write_text("tasks: [{task: a, env: x}]\nmystery: 1\n")

    with pytest.raises(ValueError, match="Unknown keys"):
        launch.load_experiment(path)


def test_completed_runs_are_skipped(tmp_path):
    append_index(tmp_path, {"phase": "dev", "algorithm": "sac", "task": "a", "seed": 0, "status": "completed"})
    append_index(tmp_path, {"phase": "dev", "algorithm": "td3", "task": "a", "seed": 0, "status": "failed"})
    append_index(tmp_path, {"phase": "other", "algorithm": "ddpg", "task": "a", "seed": 0, "status": "completed"})

    assert launch.completed_runs(tmp_path, "dev") == {("sac", "a", 0)}


def test_train_command_carries_wandb_and_overrides(tmp_path):
    path = experiment_file(tmp_path, tasks=[("a", "skills/A")])
    experiment = launch.load_experiment(path)
    experiment["wandb"] = {"project": "proj", "entity": "team", "mode": "offline"}
    job = launch.build_jobs(experiment, algorithm="sac", seeds=[3])[0]
    command = launch.train_command(job, experiment, run_root=tmp_path, device="cuda", extra_set=["tau=0.01"])
    text = " ".join(command)

    assert "--env skills/A" in text and "--seed 3" in text and "--device cuda" in text
    assert "--wandb-project proj --wandb-mode offline --wandb-entity team" in text
    assert "--set tau=0.01" in text and "--set learning_starts=20" in text
    assert "--wandb-project" not in " ".join(launch.train_command(job, experiment, run_root=tmp_path, device="cpu", no_wandb=True))


def test_child_environment_pins_the_gpu():
    env = launch.child_environment("2", threads=3)

    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert env["OMP_NUM_THREADS"] == "3"
    assert launch.child_environment("cpu", 1)["CUDA_VISIBLE_DEVICES"] == ""
    assert launch.parse_gpus("0, 1,3") == ["0", "1", "3"]
    assert launch.parse_gpus("cpu") == ["cpu"]

    with pytest.raises(ValueError):
        launch.parse_gpus("a,b")


# --- end to end ---------------------------------------------------------------


def test_suite_runs_everything_then_skips_it(tmp_path, capsys):
    course = short_course(tmp_path)
    path = experiment_file(tmp_path, tasks=[("corridor", str(course))], seeds=(0, 1), algorithms=("sac", "td3"))
    runs = tmp_path / "runs"
    args = ["--experiment", str(path), "--run-root", str(runs), "suite", "--algorithm", "all", "--gpus", "cpu", "--runs-per-gpu", "2", "--threads-per-run", "1"]

    assert launch.main(args) == 0

    with (runs / "index.csv").open() as file:
        rows = list(csv.DictReader(file))

    assert sorted((r["algorithm"], r["seed"]) for r in rows) == [("sac", "0"), ("sac", "1"), ("td3", "0"), ("td3", "1")]
    assert {r["status"] for r in rows} == {"completed"}

    manifest = json.loads(next((runs / "_launch").glob("*/launch.json")).read_text())
    assert [j["status"] for j in manifest["jobs"]] == ["completed"] * 4

    capsys.readouterr()
    assert launch.main(args) == 0
    assert "0 to do, 4 already completed" in capsys.readouterr().out


def test_run_dry_run_prints_the_command(tmp_path, capsys):
    path = experiment_file(tmp_path, tasks=[("a", "skills/A")])

    assert launch.main(["--experiment", str(path), "run", "a", "--algorithm", "ddpg", "--seed", "4", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "--algorithm ddpg" in out and "--seed 4" in out and "--task a" in out


def test_status_table(tmp_path, capsys):
    path = experiment_file(tmp_path, tasks=[("a", "x")], seeds=(0, 1))
    append_index(tmp_path, {"phase": "dev", "algorithm": "sac", "task": "a", "seed": 1, "status": "completed"})

    launch.main(["--experiment", str(path), "--run-root", str(tmp_path), "status"])
    out = capsys.readouterr().out

    assert "1/6 runs completed" in out


# --- video --------------------------------------------------------------------


def test_training_and_evaluation_videos(tmp_path):
    imageio = pytest.importorskip("imageio.v2")
    from goal_grid_env.training.evaluate import main as evaluate
    from goal_grid_env.training.train import main as train

    course = short_course(tmp_path, seconds=0.5)  # 20 steps per episode
    run_dir = train([
        "--env", str(course), "--algorithm", "sac", "--seed", "0", "--phase", "dev",
        "--run-root", str(tmp_path / "runs"), "--total-timesteps", "80", "--device", "cpu",
        "--set", "learning_starts=20", "--set", "batch_size=8",
        "--set", "net_arch={pi: [8], qf: [8]}",
        "--set", "eval.every_steps=40", "--set", "eval.episodes=2",
        "--set", "checkpoint_every_steps=0",
        "--set", "video.train_every_episodes=2",
        "--set", "video.eval_every=2", "--set", "video.eval_episodes=1",
        "--set", "video.final_episodes=2",
        "--set", "video.width=96", "--set", "video.height=72",
    ])

    train_videos = sorted((run_dir / "videos" / "train").glob("*.mp4"))
    eval_videos = sorted((run_dir / "videos" / "eval").glob("*.mp4"))

    # 4 training episodes, every 2nd filmed.
    assert len(train_videos) == 2
    # Evaluations at 40 and 80 steps; every 2nd films 1 episode (the one at
    # 80 is also the final evaluation, which films 2 instead).
    assert [p.name.split("_")[1] for p in eval_videos].count("final") == 2
    assert json.loads((run_dir / "summary.json").read_text())["videos"] == len(train_videos) + len(eval_videos)

    reader = imageio.get_reader(train_videos[0])
    frame = reader.get_data(0)
    # Two cameras side by side under a caption strip.
    assert frame.shape[1] == 2 * 96 and frame.shape[0] == 72 + 22
    # 20 steps at 40 Hz filmed at 20 fps: every 2nd step plus the first and last frames.
    assert 10 <= reader.count_frames() <= 12

    out = evaluate([str(run_dir), "--episodes", "3", "--video-episodes", "2", "--device", "cpu"])
    assert len(list((out / "videos").glob("*.mp4"))) == 2


def test_video_keys_are_validated():
    from goal_grid_env.training import algorithms

    with pytest.raises(ValueError, match="Unknown video keys"):
        algorithms.load_algorithm_config("sac", overrides={"video": {"every": 3}})


def test_eval_env_is_passed_through_and_used(tmp_path):
    from goal_grid_env.training.train import main as train

    path = experiment_file(tmp_path, tasks=[("a", "skills/A")])
    text = path.read_text().replace("  - {task: a, env: skills/A}", "  - {task: a, env: skills/A, eval_env: skills/B}")
    path.write_text(text)
    experiment = launch.load_experiment(path)
    job = launch.build_jobs(experiment, algorithm="sac", seeds=[0])[0]

    assert "--eval-env skills/B" in " ".join(launch.train_command(job, experiment, run_root=tmp_path, device="cpu"))

    # Train on one course, evaluate on another.
    train_on = short_course(tmp_path, "corridor", 0.5)
    evaluate_on = short_course(tmp_path, "hold", 0.5)
    run_dir = train([
        "--env", str(train_on), "--eval-env", str(evaluate_on), "--algorithm", "td3", "--seed", "0",
        "--phase", "dev", "--run-root", str(tmp_path / "runs"), "--total-timesteps", "40", "--device", "cpu",
        "--set", "learning_starts=20", "--set", "batch_size=8", "--set", "net_arch={pi: [8], qf: [8]}",
        "--set", "eval.every_steps=40", "--set", "eval.episodes=1", "--set", "checkpoint_every_steps=0",
        "--set", "video.train_every_episodes=0", "--set", "video.eval_every=0", "--set", "video.final_episodes=0",
    ])
    metadata = json.loads((run_dir / "metadata.json").read_text())

    assert metadata["eval_env"] == str(evaluate_on)
