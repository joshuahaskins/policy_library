"""The results package: tables, flags and the files of each run."""

import csv
import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

from goal_grid_env.training import package  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    """One real tiny run, plus an older repeat of it and an unfinished one."""
    from goal_grid_env.training.train import main

    tmp = tmp_path_factory.mktemp("package")
    text = (REPO / "configs" / "environments" / "grid_plus.yaml").read_text()
    course = tmp / "S01_straight_open.yaml"
    course.write_text(text.replace("max_episode_seconds: 25.0", "max_episode_seconds: 1.0"))
    root = tmp / "runs"
    run_dir = main([
        "--env", str(course), "--algorithm", "td3", "--seed", "0", "--phase", "skills",
        "--run-root", str(root), "--total-timesteps", "80", "--device", "cpu",
        "--set", "learning_starts=20", "--set", "batch_size=8", "--set", "net_arch={pi: [8], qf: [8]}",
        "--set", "eval.every_steps=40", "--set", "eval.episodes=1", "--set", "checkpoint_every_steps=40",
        "--set", "video.train_every_episodes=0", "--set", "video.eval_every=0", "--set", "video.final_episodes=0",
    ])

    # Stand-in videos: two training clips and a final-eval clip.
    for name in ("train/train_step00000040_ep00001_time_limit.mp4", "train/train_step00000080_ep00002_time_limit.mp4",
                 "eval/eval_step00000040_ep00001_time_limit.mp4", "eval/eval_final_step00000080_ep00001_finish.mp4"):
        path = run_dir / "videos" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mp4")

    older = run_dir.with_name("20200101-000000")
    shutil.copytree(run_dir, older)
    meta = json.loads((older / "metadata.json").read_text())
    meta["started_at"] = "2020-01-01T00:00:00"
    (older / "metadata.json").write_text(json.dumps(meta))

    unfinished = run_dir.parent.parent / "seed_1" / "20200101-000000"
    shutil.copytree(run_dir, unfinished)
    (unfinished / "summary.json").unlink()

    return root, run_dir


def test_flags_latest_and_current(run_root):
    root, run_dir = run_root
    runs = {r["run_id"]: r for r in package.find_runs(root)}

    assert len(runs) == 3
    newest = runs[run_dir.relative_to(root).as_posix()]
    assert newest["latest"] and newest["current"]  # skills/S01_straight_open is a library version
    assert [r["latest"] for r in runs.values()].count(True) == 1  # the repeat and the unfinished run are not

    rows = [package.run_row(r) for r in runs.values()]
    assert {r["status"] for r in rows} == {"completed", "unfinished"}

    (summary,) = package.summary_rows(rows)
    assert summary["seeds"] == 1 and summary["current"]


def test_package_contents(run_root, tmp_path):
    root, run_dir = run_root
    out = tmp_path / "pkg.tar.gz"
    package.main(["--run-root", str(root), "--out", str(out)])

    with tarfile.open(out) as tar:
        names = set(tar.getnames())
        read = lambda name: tar.extractfile(f"pkg/{name}").read().decode()  # noqa: E731
        episodes = list(csv.DictReader(io.StringIO(read("tables/episodes.csv"))))
        runs = list(csv.DictReader(io.StringIO(read("tables/runs.csv"))))
        readme = read("README.md")

    run_id = run_dir.relative_to(root).as_posix()
    base = f"pkg/runs/{run_id}"

    for name in ("metadata.json", "summary.json", "course.yaml", "metrics/monitor.csv", "metrics/eval.csv",
                 "checkpoints/final.zip", "videos/eval/eval_final_step00000080_ep00001_finish.mp4",
                 "videos/train/train_step00000080_ep00002_time_limit.mp4"):
        assert f"{base}/{name}" in names, name

    # Only the newest training clip and only the final eval clip; no step checkpoints.
    assert f"{base}/videos/train/train_step00000040_ep00001_time_limit.mp4" not in names
    assert f"{base}/videos/eval/eval_step00000040_ep00001_time_limit.mp4" not in names
    assert not any("step_" in n and n.endswith(".zip") for n in names)

    for name in ("README.md", "tables/summary.csv", "tables/evals.csv", "tables/checks.csv", "tables/index.csv",
                 "configs/algorithms/shared.yaml"):
        assert f"pkg/{name}" in names, name

    assert len(episodes) == 3 * 2 and {"run_id", "algorithm", "task", "success"} <= set(episodes[0])
    assert {r["run_id"] for r in episodes} == {r["run_id"] for r in runs}
    assert "skills/S01_straight_open" in readme


def test_options_leave_things_out(run_root, tmp_path):
    root, _ = run_root
    out = tmp_path / "lean.tar.gz"
    package.main(["--run-root", str(root), "--out", str(out), "--no-checkpoints", "--no-videos"])

    with tarfile.open(out) as tar:
        names = tar.getnames()

    assert not any(n.endswith((".zip", ".mp4")) for n in names)
    assert package.main(["--run-root", str(root), "--dry-run"]) is None
