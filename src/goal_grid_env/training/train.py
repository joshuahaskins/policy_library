"""Train one SAC, TD3 or DDPG policy on one course.

    python scripts/train.py --env grid_plus --algorithm td3 --seed 0

Stock Stable Baselines3 throughout: no custom losses. The run folder records
everything needed to repeat the run (see runs.py).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from . import algorithms
from .runs import (
    append_index,
    episodes_to_target,
    exact_command,
    git_state,
    make_run_dir,
    package_versions,
    write_json,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

METHODS = ("scratch", "generalist", "library_select", "library_learner", "oracle")


def parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    """`--set learning_rate=1e-4 --set eval.episodes=5` -> nested dict merge."""
    overrides: dict[str, Any] = {}

    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"--set expects key=value, got {pair!r}")

        key, raw = pair.split("=", 1)
        value = yaml.safe_load(raw)

        if isinstance(value, str):
            # YAML 1.1 reads 1e-4 as a string; numbers are what is meant.
            try:
                value = float(value)
            except ValueError:
                pass
        parts = key.strip().split(".")
        target = overrides

        for part in parts[:-1]:
            target = target.setdefault(part, {})

        target[parts[-1]] = value

    return overrides


def _merge_nested(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Top-level keys for load_algorithm_config; nested ones merged into dicts."""
    flat: dict[str, Any] = {}

    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            merged = dict(config[key])
            merged.update(value)
            flat[key] = merged
        else:
            flat[key] = value

    return flat


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", required=True, help="Course name (grid_plus, skills/S01_straight_open) or path to a course YAML.")
    parser.add_argument(
        "--eval-env",
        default=None,
        help="Course to evaluate on, if not the training course: e.g. the target course of a curriculum or mixture. Default: --env.",
    )
    parser.add_argument("--algorithm", required=True, choices=algorithms.ALGORITHMS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--embodiment", default="ant")
    parser.add_argument("--phase", default="skills", help="skills | generalist | hard | dev")
    parser.add_argument("--task", default=None, help="Name used in the run path and index. Default: the course name.")
    parser.add_argument("--method", default="scratch", choices=METHODS)
    parser.add_argument("--total-timesteps", type=int, default=None, help="Override total_timesteps.")
    adaptive = parser.add_argument_group(
        "adaptive budget",
        "Train until learned instead of for a fixed step count (see training/adaptive.py). "
        "Setting --max-timesteps turns it on; --total-timesteps is then ignored.",
    )
    adaptive.add_argument("--max-timesteps", type=int, default=None, help="Hard stop.")
    adaptive.add_argument("--min-timesteps", type=int, default=None, help="Never stop before this (default: --check-every).")
    adaptive.add_argument("--check-every", type=int, default=1_000_000, help="Steps between learning checks.")
    adaptive.add_argument("--learned-threshold", type=float, default=0.8, help="Success each course must reach.")
    adaptive.add_argument("--course-threshold", action="append", metavar="COURSE=VALUE", help="Per-course threshold override; repeatable.")
    adaptive.add_argument("--check-episodes", type=int, default=10, help="Learning-check episodes per course.")
    parser.add_argument("--set", action="append", dest="overrides", metavar="KEY=VALUE", help="Override any algorithm config key; repeatable. Dotted keys reach nested values (eval.episodes=5).")
    parser.add_argument("--algorithm-config-dir", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--wandb-project", default=None, help="Log to Weights & Biases when set.")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument(
        "--wandb-mode",
        default=None,
        choices=("online", "offline", "disabled"),
        help="offline writes the run locally for a later `wandb sync` (for servers without internet). Default: $WANDB_MODE or online.",
    )
    parser.add_argument("--wandb-group", default=None, help="Override the W&B group. Default: <phase>/<task>.")
    parser.add_argument("--verbose", type=int, default=0)

    return parser


def course_name(env: str) -> str:
    path = Path(env)

    if path.suffix in (".yaml", ".yml"):
        return path.stem

    return env


def resolved_course(env: str, embodiment: str) -> tuple[dict[str, Any], Path | None]:
    from goal_grid_env.environments.configs import (
        apply_embodiment_config,
        find_course_config,
        load_course_config,
    )

    config = apply_embodiment_config(load_course_config(env), embodiment)

    return dataclasses.asdict(config), find_course_config(env)


def adaptive_budget(args):
    if getattr(args, "max_timesteps", None) is None:
        return None

    from .adaptive import AdaptiveBudget, parse_thresholds

    return AdaptiveBudget(
        min_timesteps=int(args.min_timesteps or args.check_every),
        check_every=int(args.check_every),
        max_timesteps=int(args.max_timesteps),
        threshold=float(args.learned_threshold),
        thresholds=parse_thresholds(args.course_threshold),
        episodes_per_course=int(args.check_episodes),
    )


def train_adaptive(model, callback, eval_env, budget, run_dir, *, seed, clock):
    """Train in chunks to each check point; stop once learned (and past the
    minimum) or at the maximum. Returns learned_at / stop_reason / last_check."""
    from .adaptive import CheckLog, learning_check

    log = CheckLog(run_dir / "metrics" / "checks.csv")
    learned_at = None
    result = None

    while True:
        target = budget.next_target(int(model.num_timesteps))
        model.learn(
            total_timesteps=target - int(model.num_timesteps),
            callback=callback,
            reset_num_timesteps=False,
        )
        model.save(run_dir / "checkpoints" / f"check_{int(model.num_timesteps):09d}.zip")
        result = learning_check(model, eval_env, budget, seed=seed)
        log.write(int(model.num_timesteps), time.monotonic() - clock, result)

        if result["passed"] and learned_at is None:
            learned_at = int(model.num_timesteps)

        print(
            f"[check] {int(model.num_timesteps):,} steps: mean {result['mean_success']:.2f}, "
            f"min {result['min_success']:.2f}" + (f", failing {', '.join(result['failing'])}" if result["failing"] else ", learned"),
            flush=True,
        )
        _wandb_check(result, int(model.num_timesteps))
        reason = budget.should_stop(int(model.num_timesteps), result["passed"])

        if reason:
            return {"learned_at": learned_at, "stop_reason": reason, "last_check": result}


def _wandb_check(result, timesteps):
    try:
        import wandb
    except ImportError:  # pragma: no cover
        return

    if wandb.run is not None:
        values = {"check/mean_success": result["mean_success"], "check/min_success": result["min_success"], "check/passed": float(result["passed"])}
        values.update({f"check/{course}": rate for course, rate in result["success_by_course"].items()})
        wandb.log(values, step=timesteps)


def train(args: argparse.Namespace) -> Path:
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

    from goal_grid_env.environments.gymnasium import make_gym_environment

    from .callbacks import EpisodeLogger, PeriodicEvaluation, RecorderClock
    from .video import recorder_from_config

    base = algorithms.load_algorithm_config(args.algorithm, args.algorithm_config_dir)
    overrides = _merge_nested(base, parse_overrides(args.overrides))

    if args.total_timesteps is not None:
        overrides["total_timesteps"] = args.total_timesteps

    config = algorithms.load_algorithm_config(
        args.algorithm, args.algorithm_config_dir, overrides=overrides
    )
    task = args.task or course_name(args.env)
    course, course_path = resolved_course(args.env, args.embodiment)
    run_dir = make_run_dir(
        args.run_root,
        phase=args.phase,
        algorithm=args.algorithm,
        task=task,
        seed=args.seed,
    )

    if course_path is not None:
        shutil.copyfile(course_path, run_dir / "course.yaml")

    # A mixture's own file only lists its courses; freeze each one as well.
    for index, (entry, _) in enumerate(course.get("mixture") or ()):
        target = run_dir / "courses" / f"{index:02d}_{Path(entry).name}"
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(entry, target)

    started = datetime.now()
    metadata = {
        "started_at": started.isoformat(timespec="seconds"),
        "command": exact_command([getattr(args, "script", "scripts/train.py"), *getattr(args, "argv", [])]),
        "phase": args.phase,
        "task": task,
        "method": args.method,
        "env": args.env,
        "eval_env": args.eval_env or args.env,
        "course_file": str(course_path) if course_path else None,
        "embodiment": args.embodiment,
        "seed": args.seed,
        "algorithm": args.algorithm,
        "algorithm_config": algorithms.describe_config_for_metadata(config),
        "course_config": course,
        "git": git_state(REPO_ROOT),
        "versions": package_versions(),
        "device_requested": args.device,
        "adaptive": None if adaptive_budget(args) is None else adaptive_budget(args).describe(),
    }
    write_json(run_dir / "metadata.json", metadata)

    wandb_run = None

    if args.wandb_project:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            group=args.wandb_group or f"{args.phase}/{task}",
            job_type=args.method,
            name=f"{args.algorithm}_{task}_seed{args.seed}_{run_dir.name}",
            tags=[args.algorithm, args.phase, task, args.method],
            config=metadata,
            dir=str(run_dir),
            mode=args.wandb_mode,
        )
        metadata["wandb"] = {
            "project": args.wandb_project,
            "entity": wandb_run.entity if wandb_run else args.wandb_entity,
            "id": wandb_run.id if wandb_run else None,
            "url": getattr(wandb_run, "url", None),
            "mode": args.wandb_mode or os.environ.get("WANDB_MODE", "online"),
        }
        write_json(run_dir / "metadata.json", metadata)

    video = config.get("video") or {}
    env = make_gym_environment(difficulty=args.env, embodiment=args.embodiment, seed=args.seed)
    train_recorder = None

    if int(video.get("train_every_episodes", 0)) > 0:
        train_recorder = recorder_from_config(
            env,
            run_dir / "videos" / "train",
            "train",
            video,
            every_episodes=int(video["train_every_episodes"]),
            wandb_key="video/train",
        )
        env = train_recorder

    eval_settings = config["eval"]
    eval_env = make_gym_environment(
        difficulty=args.eval_env or args.env,
        embodiment=args.embodiment,
        seed=int(eval_settings["seed"]),
    )
    eval_recorder = None

    if int(video.get("eval_every", 0)) > 0 or int(video.get("final_episodes", 0)) > 0:
        eval_recorder = recorder_from_config(eval_env, run_dir / "videos" / "eval", "eval", video, wandb_key="video/eval")
        eval_env = eval_recorder

    model = algorithms.build_model(config, env, seed=args.seed, device=args.device, verbose=args.verbose)

    target = config["target_success"]
    logger = EpisodeLogger(run_dir / "metrics" / "monitor.csv", window=int(target["window"]))
    evaluator = PeriodicEvaluation(
        eval_env,
        run_dir / "metrics" / "eval.csv",
        every_steps=int(eval_settings["every_steps"]),
        episodes=int(eval_settings["episodes"]),
        seed=int(eval_settings["seed"]),
        recorder=eval_recorder,
        video_every=int(video.get("eval_every", 0)),
        video_episodes=int(video.get("eval_episodes", 0)),
    )
    callbacks = [logger, evaluator]

    if train_recorder is not None:
        callbacks.append(RecorderClock(train_recorder))

    if int(config["checkpoint_every_steps"]) > 0:
        callbacks.append(
            CheckpointCallback(
                save_freq=int(config["checkpoint_every_steps"]),
                save_path=str(run_dir / "checkpoints"),
                name_prefix="step",
            )
        )

    status = "failed"
    clock = time.monotonic()
    budget = adaptive_budget(args)
    adaptive_result: dict[str, Any] = {}

    try:
        if budget is None:
            model.learn(total_timesteps=int(config["total_timesteps"]), callback=CallbackList(callbacks))
        else:
            adaptive_result = train_adaptive(
                model, CallbackList(callbacks), eval_env, budget, run_dir,
                seed=int(eval_settings["seed"]) + 50_000, clock=clock,
            )
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        model.save(run_dir / "checkpoints" / "final.zip")

        # Always end on an evaluation of the final policy, filmed.
        final_videos = int(video.get("final_episodes", 0))
        evaluator.num_timesteps = model.num_timesteps

        if (
            status == "completed"
            and int(eval_settings["every_steps"]) > 0
            and evaluator.last_timesteps != model.num_timesteps
        ):
            evaluator.evaluate(record=final_videos, tag="final")
        elif status == "completed" and final_videos > 0:
            evaluator.record_only(final_videos, tag="final")

        logger._on_training_end()
        evaluator._on_training_end()
        wall = time.monotonic() - clock
        reached = episodes_to_target(logger.successes, rate=float(target["rate"]), window=int(target["window"]))
        summary = {
            "status": status,
            "timesteps": int(model.num_timesteps),
            "episodes": logger.episodes,
            "episodes_to_target": reached,
            "target_success": target,
            "final_train_success": logger.rolling_success(),
            "final_eval_success": evaluator.last_success,
            "wall_clock_seconds": round(wall, 1),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "videos": len(list((run_dir / "videos").rglob("*.mp4"))) if (run_dir / "videos").exists() else 0,
        }

        if budget is not None:
            summary["adaptive"] = budget.describe()
            summary["learned_at"] = adaptive_result.get("learned_at")
            summary["stop_reason"] = adaptive_result.get("stop_reason", status)
            summary["last_check"] = adaptive_result.get("last_check")
        write_json(run_dir / "summary.json", summary)
        append_index(
            args.run_root,
            {
                **summary,
                "phase": args.phase,
                "algorithm": args.algorithm,
                "task": task,
                "method": args.method,
                "seed": args.seed,
                "run_dir": str(Path(run_dir).resolve()),
            },
        )

        if wandb_run is not None:
            wandb_run.summary.update(summary)
            wandb_run.finish()

        env.close()
        eval_env.close()

    return run_dir


def main(argv: list[str] | None = None) -> Path:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.argv = argv
    run_dir = train(args)
    print(run_dir)

    try:
        status = json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))["status"]
    except (OSError, KeyError, ValueError):
        status = "completed"

    if status == "interrupted":
        # Non-zero, so a launcher does not count a stopped run as finished.
        raise SystemExit(130)

    return run_dir
