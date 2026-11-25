"""Resume after a crash: same folder, no repeated or missing log rows."""

import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

from goal_grid_env.training import callbacks, launch, resume  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COURSES = Path(__file__).parent / "courses"

COMMON = [
    "--algorithm", "td3", "--seed", "0", "--phase", "dev", "--device", "cpu",
    "--set", "learning_starts=20", "--set", "batch_size=8", "--set", "net_arch={pi: [8], qf: [8]}",
    "--set", "checkpoint_every_steps=0",
    "--set", "video.train_every_episodes=0", "--set", "video.eval_every=0", "--set", "video.final_episodes=0",
]


def short_course(tmp_path):
    text = (REPO / "configs" / "environments" / "grid_plus.yaml").read_text()
    path = tmp_path / "grid_plus_short.yaml"
    path.write_text(text.replace("max_episode_seconds: 25.0", "max_episode_seconds: 1.0"))

    return path


def crash_at(monkeypatch, step):
    """Make training raise once it reaches ``step``, like a CUDA or env error."""
    original = callbacks.EpisodeLogger._on_step

    def on_step(self):
        if self.num_timesteps >= step:
            raise RuntimeError("simulated crash")

        return original(self)

    monkeypatch.setattr(callbacks.EpisodeLogger, "_on_step", on_step)

    return lambda: monkeypatch.setattr(callbacks.EpisodeLogger, "_on_step", original)


def rows(path):
    with Path(path).open() as file:
        return list(csv.DictReader(file))


def the_run(tmp_path):
    (run_dir,) = [p for p in (tmp_path / "runs" / "dev").rglob("metadata.json")]

    return run_dir.parent


def test_crash_then_resume_finishes_in_the_same_folder(tmp_path, monkeypatch):
    from goal_grid_env.training.train import main

    course = short_course(tmp_path)
    undo = crash_at(monkeypatch, 100)

    with pytest.raises(RuntimeError, match="simulated crash"):
        main(["--env", str(course), "--run-root", str(tmp_path / "runs"), "--total-timesteps", "160",
              "--set", "resume_every_steps=40", "--set", "eval.every_steps=60", "--set", "eval.episodes=1", *COMMON])

    run_dir = the_run(tmp_path)
    state = resume.load_state(run_dir)
    assert state["timesteps"] == 100  # the on-exit save, after the timed ones at 40 and 80
    assert state["logger"]["episodes"] == 2
    assert json.loads((run_dir / "summary.json").read_text())["status"] == "failed"

    undo()
    assert main(["--resume", str(run_dir), "--device", "cpu"]) == run_dir

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "completed"
    assert summary["timesteps"] == 160
    assert summary["resumes"] == 1

    # 40-step episodes; the one cut off at 100 is dropped and a fresh one
    # starts there, so episodes end at 40, 80 and 140.
    monitor = rows(run_dir / "metrics" / "monitor.csv")
    assert [int(r["timesteps"]) for r in monitor] == [40, 80, 140]
    assert [int(r["episode"]) for r in monitor] == [1, 2, 3]
    assert summary["episodes"] == 3

    assert [int(r["timesteps"]) for r in rows(run_dir / "metrics" / "eval.csv")] == [60, 120, 160]
    assert [r["status"] for r in rows(tmp_path / "runs" / "index.csv")] == ["failed", "completed"]
    assert not resume.resume_dir(run_dir).exists()  # buffer deleted once finished

    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert [r["from_timesteps"] for r in metadata["resumes"]] == [100]


def test_adaptive_run_resumes_its_checks(tmp_path, monkeypatch):
    from goal_grid_env.training.train import main

    course = short_course(tmp_path)
    undo = crash_at(monkeypatch, 120)

    with pytest.raises(RuntimeError):
        main(["--env", str(course), "--run-root", str(tmp_path / "runs"),
              "--check-every", "80", "--min-timesteps", "160", "--max-timesteps", "160",
              "--learned-threshold", "0.0", "--check-episodes", "1",
              "--set", "eval.every_steps=0", *COMMON])

    run_dir = the_run(tmp_path)
    state = resume.load_state(run_dir)
    assert state["timesteps"] == 120
    assert state["adaptive"]["learned_at"] == 80  # threshold 0: the first check passes

    undo()
    main(["--resume", str(run_dir), "--device", "cpu"])
    summary = json.loads((run_dir / "summary.json").read_text())

    assert summary["status"] == "completed"
    assert summary["learned_at"] == 80
    assert summary["stop_reason"] == "learned"
    assert [int(r["timesteps"]) for r in rows(run_dir / "metrics" / "checks.csv")] == [80, 160]


def test_sampler_state_round_trip():
    from goal_grid_env.environments.gymnasium import make_gym_environment

    env = make_gym_environment(difficulty=str(COURSES / "corridor.yaml"), seed=0)
    task = resume.task_of(env)
    task._stage, task._round_robin_index, task._last_layout_index = 2, 5, 1
    task._stage_history.extend([True, False])
    saved = json.loads(json.dumps(task.sampler_state()))

    task.restore_sampler_state({})
    assert task.sampler_state()["stage"] == 0

    task.restore_sampler_state(saved)
    assert task.sampler_state() == saved
    env.close()


def test_trim_csv_drops_rows_after_the_save(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("episode,timesteps\n1,40\n2,80\n3,120\n")

    assert resume.trim_csv(path, 100) == 2
    assert [r["timesteps"] for r in rows(path)] == ["40", "80"]
    assert resume.trim_csv(tmp_path / "missing.csv", 100) == 0


def test_launcher_finds_unfinished_runs(tmp_path):
    job = launch.Job(task="skills/S01", env="x", algorithm="td3", seed=0, total_timesteps=None)
    seed_dir = tmp_path / "skills" / "td3" / "skills__S01" / "seed_0"
    old = seed_dir / "20260101-000000"
    new = seed_dir / "20260102-000000"

    for run in (old, new):
        (run / "resume").mkdir(parents=True)
        (run / "resume" / "state.json").write_text("{}")

    assert launch.unfinished_run(tmp_path, "skills", job) == new  # killed: no summary at all

    (new / "summary.json").write_text(json.dumps({"status": "completed"}))
    assert launch.unfinished_run(tmp_path, "skills", job) is None

    (new / "summary.json").write_text(json.dumps({"status": "interrupted"}))
    assert launch.attach_resumes([job], tmp_path, "skills") == 1
    command = launch.train_command(job, {}, run_root=tmp_path, device="cuda")
    assert command[2:] == ["--resume", str(new), "--device", "cuda"]
