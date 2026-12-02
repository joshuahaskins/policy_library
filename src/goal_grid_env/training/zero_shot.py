"""Zero-shot evaluation on the hard courses: no training on them.

    # one method, one algorithm, one seed, one course
    python scripts/zero_shot.py run --method library --algorithm td3 --seed 0 --course hard/H01_L01_01

    # everything, spread over CPU worker processes (skips finished runs)
    python scripts/zero_shot.py suite --jobs 24

    # a named variant, kept apart from the plain runs (method "library-margin1")
    python scripts/zero_shot.py suite --methods library --switch-margin 1.0 --tag margin1

Methods:
    library           LibraryAgent: each skill scores its own action with its
                      own critic, standardised per skill; the best acts.
    oracle            OracleAgent: the skill the course geometry calls for.
    generalist_final  the generalist at the end of training (15M steps).
    generalist_best   the generalist at its best learning check.

Every library/oracle run uses the current skill runs of the same algorithm
and seed (matched seeds); every generalist run uses G_all_skills of that
algorithm and seed. Results go to

    runs/zero_shot/<method>/<algorithm>/<course>/seed_<n>/<time>/
        metadata.json, summary.json
        metrics/episodes.csv    one row per episode (+ share of steps per skill)
        metrics/selection.csv   step by step for the first --log-episodes
                                episodes: chosen skill, every skill's score, position
        videos/                 the first --video-episodes episodes, chosen skill in the caption

and one row per run in runs/index.csv (phase zero_shot; final_eval_success is
the success rate over the episodes).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import algorithms, library
from .evaluation import EPISODE_KEYS
from .runs import append_index, exact_command, git_state, package_versions, timestamp, write_json

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "zero_shot.py"
METHODS = ("library", "oracle", "generalist_final", "generalist_best")
ALGORITHMS = ("sac", "td3", "ddpg")
# Every hard course as designed, and its _wp copy with route waypoints.
DEFAULT_COURSES = tuple(
    f"hard/{name}{suffix}"
    for name in ("H01_L01_01", "H02_L01_02", "H03_L01_03", "H04_L01_04", "H05_L02_01",
                 "H06_L02_02", "H07_L02_03", "H08_L02_04", "H09_L03_01", "H10_L03_02")
    for suffix in ("", "_wp")
)
GENERALIST_TASK = "G_all_skills"
EVAL_SEED = 20_000  # episode k starts from seed EVAL_SEED + k, for every method


# --- policies -------------------------------------------------------------------


def generalist_checkpoint(run_root: Path, algorithm: str, seed: int, which: str) -> tuple[dict[str, Any], Path, int | None]:
    """The generalist run of this algorithm and seed, and its final or best
    checkpoint (the learning check with the highest mean success)."""
    runs = [
        r for r in library.find_runs(run_root, ["generalist"])
        if r["latest"] and r["metadata"].get("task") == GENERALIST_TASK
        and r["metadata"].get("algorithm") == algorithm and int(r["metadata"].get("seed", -1)) == int(seed)
    ]

    if not runs:
        raise SystemExit(f"No completed {GENERALIST_TASK} run for {algorithm} seed {seed}.")

    run = runs[0]

    if which == "final":
        return run, run["dir"] / "checkpoints" / "final.zip", None

    with (run["dir"] / "metrics" / "checks.csv").open(newline="", encoding="utf-8") as file:
        checks = list(csv.DictReader(file))

    best = max(checks, key=lambda row: (float(row["mean_success"]), -int(row["timesteps"])))
    steps = int(best["timesteps"])

    return run, run["dir"] / "checkpoints" / f"check_{steps:09d}.zip", steps


def build_agent(method: str, run_root: Path, algorithm: str, seed: int, *, device: str, calibration_episodes: int, switch_margin: float):
    """The agent, and what to record about where it came from."""
    if method.startswith("generalist_"):
        which = method.removeprefix("generalist_")
        run, path, steps = generalist_checkpoint(run_root, algorithm, seed, which)
        model = algorithms.model_class(algorithm).load(path, device=device)
        source = {"generalist_run": run["run_id"], "checkpoint": path.name, "checkpoint_timesteps": steps}

        return library.PolicyAgent(model, label=f"generalist ({which})"), source

    skills = library.load_skills(run_root, algorithm, seed, device=device)
    source = {"skills": {s.name: s.run_id for s in skills}}

    if method == "oracle":
        return library.OracleAgent(skills), source

    saved = library.calibrated(skills, library.calibration_path(run_root, algorithm, seed), episodes=calibration_episodes)
    source["calibration"] = {name: {"mean": v["mean"], "std": v["std"]} for name, v in saved.items()}
    source["switch_margin"] = switch_margin

    return library.LibraryAgent(skills, switch_margin=switch_margin), source


# --- one run --------------------------------------------------------------------


def run_dir_for(run_root: Path, method: str, algorithm: str, course_id: str, seed: int) -> Path:
    base = Path(run_root) / "zero_shot" / method / algorithm / course_id / f"seed_{seed}"
    path = base / timestamp()
    suffix = 1

    while path.exists():
        path = base / f"{timestamp()}_{suffix}"
        suffix += 1

    (path / "metrics").mkdir(parents=True)

    return path


def evaluate(args) -> Path:
    from goal_grid_env.environments.gymnasium import make_gym_environment

    from .resume import task_of
    from .video import recorder_from_config

    started = time.monotonic()
    label = method_label(args.method, args.tag)
    agent, source = build_agent(
        args.method, args.run_root, args.algorithm, args.seed,
        device=args.device, calibration_episodes=args.calibration_episodes, switch_margin=args.switch_margin,
    )
    env = make_gym_environment(difficulty=args.course, seed=EVAL_SEED)
    task = task_of(env)
    course_id = task.course_id
    run_dir = run_dir_for(args.run_root, label, args.algorithm, course_id, args.seed)
    metadata = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "command": exact_command([str(SCRIPT.relative_to(REPO_ROOT)), *getattr(args, "argv", [])]),
        "phase": "zero_shot",
        "task": course_id,
        "method": label,
        "base_method": args.method,
        "tag": args.tag,
        "algorithm": args.algorithm,
        "seed": args.seed,
        "env": args.course,
        "eval_env": args.course,
        "episodes": args.episodes,
        "eval_seed": EVAL_SEED,
        "source": source,
        "git": git_state(REPO_ROOT),
        "versions": package_versions(),
    }
    write_json(run_dir / "metadata.json", metadata)

    recorder = None

    if args.video_episodes > 0:
        video = dict(algorithms.load_algorithm_config(args.algorithm).get("video") or {})
        recorder = recorder_from_config(env, run_dir / "videos", course_id, video)
        recorder.arm(min(args.video_episodes, args.episodes), tag=label)
        env = recorder

    skill_names = library.SKILLS if args.method in ("library", "oracle") else ()
    records = []
    selection_columns = ["episode", "step", "skill", "x", "y", "cell_i", "cell_j", "target_index",
                         *[f"score_{name}" for name in skill_names if args.method == "library"]]
    status = "failed"

    try:
        with (run_dir / "metrics" / "selection.csv").open("w", newline="", encoding="utf-8") as file:
            selection = csv.DictWriter(file, fieldnames=selection_columns, extrasaction="ignore")
            selection.writeheader()

            for index in range(args.episodes):
                obs, info = env.reset(seed=EVAL_SEED + index)
                agent.reset()
                physics = env.unwrapped._env.physics
                used: Counter = Counter()
                switches = 0
                previous = None
                total, length = 0.0, 0

                while True:
                    action, skill, scores = agent.act(obs, task=task, physics=physics)
                    used[skill] += 1
                    switches += int(previous is not None and skill != previous)
                    previous = skill

                    if recorder is not None:
                        recorder.label = skill

                    if index < args.log_episodes and length % args.log_every == 0 and skill_names:
                        xy = np.asarray(task._walker_position(physics))[:2]
                        cell = library.geometry.cell_containing(xy, float(task._config.cell_size), int(task._config.grid_size))
                        row = {"episode": index, "step": length, "skill": skill, "x": round(float(xy[0]), 3),
                               "y": round(float(xy[1]), 3), "cell_i": cell[0], "cell_j": cell[1],
                               "target_index": task._target_index}

                        for name, value in (scores or {}).items():
                            row[f"score_{name}"] = round(value, 4)

                        selection.writerow(row)

                    obs, reward, terminated, truncated, info = env.step(action)
                    total += float(reward)
                    length += 1

                    if terminated or truncated:
                        break

                record = {"episode": index, "seed": EVAL_SEED + index, "return": total, "length": length, "switches": switches}

                for key in EPISODE_KEYS:
                    value = info.get(key)
                    record[key] = value.item() if isinstance(value, np.generic) else value

                record["success"] = bool(record.get("success") or False)

                for name in skill_names:
                    record[f"share_{name}"] = round(used[name] / length, 4)

                records.append(record)
                print(f"[{label} {args.algorithm} s{args.seed} {course_id}] ep {index}: "
                      f"{'success' if record['success'] else record.get('termination_reason')} "
                      f"waypoints {record.get('waypoints_reached')}/{record.get('waypoint_count')}", flush=True)

        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        if records:
            with (run_dir / "metrics" / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)

        success = float(np.mean([r["success"] for r in records])) if records else None
        reasons = Counter(str(r.get("termination_reason")) for r in records)
        completion = [float(r["completion"]) for r in records if r.get("completion") is not None]
        summary = {
            "status": status,
            "timesteps": 0,
            "episodes": len(records),
            "final_eval_success": success,
            "mean_completion": float(np.mean(completion)) if completion else None,
            "mean_waypoints_reached": float(np.mean([r.get("waypoints_reached") or 0 for r in records])) if records else None,
            "termination_reasons": dict(reasons),
            "wall_clock_seconds": round(time.monotonic() - started, 1),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }

        if skill_names and records:
            summary["skill_share"] = {name: round(float(np.mean([r[f"share_{name}"] for r in records])), 4) for name in skill_names}
            summary["mean_switches"] = float(np.mean([r["switches"] for r in records]))

        write_json(run_dir / "summary.json", summary)
        append_index(args.run_root, {
            **summary, "phase": "zero_shot", "algorithm": args.algorithm, "task": course_id,
            "method": label, "seed": args.seed, "run_dir": str(run_dir.resolve()),
        })
        env.close()

    return run_dir


def method_label(method: str, tag: str | None) -> str:
    """How a run is named in folders, metadata and the index: the method, plus
    ``-<tag>`` for a variant (e.g. library-margin1)."""
    return f"{method}-{tag}" if tag else method


# --- suite ----------------------------------------------------------------------


def completed(run_root: Path) -> set[tuple]:
    done = set()

    for path in (Path(run_root) / "zero_shot").glob("*/*/*/seed_*/*/summary.json"):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
            meta = json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue

        if summary.get("status") == "completed":
            done.add((meta["method"], meta["algorithm"], meta["env"], int(meta["seed"])))

    return done


def suite(args) -> int:
    jobs = [
        (method, algorithm, course, seed)
        for seed in args.seeds for algorithm in args.algorithms for method in args.methods for course in args.courses
    ]
    done = set() if args.rerun else completed(args.run_root)
    todo = [job for job in jobs if (method_label(job[0], args.tag), *job[1:]) not in done]
    print(f"zero-shot: {len(jobs)} runs ({len(todo)} to do, {len(jobs) - len(todo)} already completed), {args.jobs} at a time", flush=True)

    if args.dry_run or not todo:
        for job in todo:
            print("  " + " ".join(map(str, job)))

        return 0

    # Headless rendering for the videos, as the training launcher does. The
    # policies run on CPU (--device cpu); the GPUs stay visible because EGL
    # rendering may need one.
    env = {"MUJOCO_GL": "egl", **os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    log_dir = Path(args.run_root) / "zero_shot" / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Calibrate each library first, one process per algorithm/seed, so the
    # parallel runs share one calibration file instead of racing to write it.
    pairs = sorted({(a, s) for m, a, _, s in todo if m == "library"})

    if pairs:
        print(f"calibrating {len(pairs)} libraries", flush=True)
        _run_all([[sys.executable, str(SCRIPT), "calibrate", "--algorithm", a, "--seed", str(s),
                   "--run-root", str(args.run_root), "--calibration-episodes", str(args.calibration_episodes)]
                  for a, s in pairs], env, log_dir, args.jobs, names=[f"calibrate_{a}_{s}" for a, s in pairs])

    commands, names = [], []

    for method, algorithm, course, seed in todo:
        commands.append([
            sys.executable, str(SCRIPT), "run", "--method", method, "--algorithm", algorithm, "--seed", str(seed),
            "--course", course, "--run-root", str(args.run_root), "--episodes", str(args.episodes),
            "--video-episodes", str(args.video_episodes), "--log-episodes", str(args.log_episodes),
            "--calibration-episodes", str(args.calibration_episodes), "--switch-margin", str(args.switch_margin),
            *(["--tag", args.tag] if args.tag else []),
        ])
        names.append(f"{method_label(method, args.tag)}_{algorithm}_s{seed}_{Path(course).name}")

    failures = _run_all(commands, env, log_dir, args.jobs, names=names)
    print(f"zero-shot suite finished: {len(commands) - failures} ok, {failures} failed (logs in {log_dir})", flush=True)

    return 1 if failures else 0


def _run_all(commands, env, log_dir: Path, jobs: int, *, names) -> int:
    pending = list(zip(names, commands))
    running: list[tuple[str, subprocess.Popen, Any]] = []
    failures = 0

    try:
        while pending or running:
            while pending and len(running) < jobs:
                name, command = pending.pop(0)
                log = (log_dir / f"{name}.log").open("w", encoding="utf-8")
                running.append((name, subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT), log))

            time.sleep(1.0)

            for item in list(running):
                name, process, log = item

                if process.poll() is not None:
                    log.close()
                    running.remove(item)
                    failures += int(process.returncode != 0)
                    print(f"  {'done' if process.returncode == 0 else 'FAILED'}: {name}", flush=True)
    except KeyboardInterrupt:
        for _, process, _ in running:
            process.terminate()

        raise

    return failures


# --- command line ---------------------------------------------------------------


def _list(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--run-root", type=Path, default=REPO_ROOT / "runs")
        p.add_argument("--calibration-episodes", type=int, default=5)
        p.add_argument("--switch-margin", type=float, default=0.0,
                       help="library: change skill only when the best beats the current by this many standard deviations")
        p.add_argument("--tag", default=None,
                       help="Name a variant, e.g. --switch-margin 1 --tag margin1: results go under method 'library-margin1' "
                       "and never mix with the untagged runs.")

    run = commands.add_parser("run", help="One method/algorithm/seed/course.")
    common(run)
    run.add_argument("--method", choices=METHODS, required=True)
    run.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--course", required=True, help="e.g. hard/H01_L01_01")
    run.add_argument("--episodes", type=int, default=20)
    run.add_argument("--video-episodes", type=int, default=1)
    run.add_argument("--log-episodes", type=int, default=5, help="Episodes logged step by step in selection.csv.")
    run.add_argument("--log-every", type=int, default=2, help="Log every Nth step of those episodes.")
    run.add_argument("--device", default="cpu")

    calibrate = commands.add_parser("calibrate", help="Calibrate one library's critics (done automatically by run/suite).")
    common(calibrate)
    calibrate.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    calibrate.add_argument("--seed", type=int, required=True)

    every = commands.add_parser("suite", help="Every method x algorithm x seed x course, in parallel CPU processes.")
    common(every)
    every.add_argument("--methods", type=_list, default=list(METHODS))
    every.add_argument("--algorithms", type=_list, default=list(ALGORITHMS))
    every.add_argument("--seeds", type=lambda s: [int(x) for x in _list(s)], default=[0, 1, 2])
    every.add_argument("--courses", type=_list, default=list(DEFAULT_COURSES))
    every.add_argument("--episodes", type=int, default=20)
    every.add_argument("--video-episodes", type=int, default=1)
    every.add_argument("--log-episodes", type=int, default=5)
    every.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    every.add_argument("--rerun", action="store_true", help="Run even the combinations already completed.")
    every.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)

    if args.command == "run":
        return evaluate(args)

    if args.command == "calibrate":
        skills = library.load_skills(args.run_root, args.algorithm, args.seed)
        saved = library.calibrated(skills, library.calibration_path(args.run_root, args.algorithm, args.seed),
                                   episodes=args.calibration_episodes)
        print(json.dumps(saved, indent=2))

        return saved

    return suite(args)
