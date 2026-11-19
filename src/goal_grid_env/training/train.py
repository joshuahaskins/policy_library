"""Train one SAC, TD3 or DDPG policy on one course.

    python scripts/train.py --env grid_plus --algorithm td3 --seed 0

Stock Stable Baselines3 throughout: no custom losses. The run folder records
everything needed to repeat the run (see runs.py).
"""

from __future__ import annotations

import argparse
import dataclasses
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
    parser.add_argument("--algorithm", required=True, choices=algorithms.ALGORITHMS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--embodiment", default="ant")
    parser.add_argument("--phase", default="skills", help="skills | generalist | hard | dev")
    parser.add_argument("--task", default=None, help="Name used in the run path and index. Default: the course name.")
    parser.add_argument("--method", default="scratch", choices=METHODS)
    parser.add_argument("--total-timesteps", type=int, default=None, help="Override total_timesteps.")
    parser.add_argument("--set", action="append", dest="overrides", metavar="KEY=VALUE", help="Override any algorithm config key; repeatable. Dotted keys reach nested values (eval.episodes=5).")
    parser.add_argument("--algorithm-config-dir", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--wandb-project", default=None, help="Log to Weights & Biases when set.")
    parser.add_argument("--wandb-entity", default=None)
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


def train(args: argparse.Namespace) -> Path:
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

    from goal_grid_env.environments.gymnasium import make_gym_environment

    from .callbacks import EpisodeLogger, PeriodicEvaluation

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
        "course_file": str(course_path) if course_path else None,
        "embodiment": args.embodiment,
        "seed": args.seed,
        "algorithm": args.algorithm,
        "algorithm_config": algorithms.describe_config_for_metadata(config),
        "course_config": course,
        "git": git_state(REPO_ROOT),
        "versions": package_versions(),
        "device_requested": args.device,
    }
    write_json(run_dir / "metadata.json", metadata)

    wandb_run = None

    if args.wandb_project:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            group=f"{args.phase}/{task}",
            job_type=args.method,
            name=f"{args.algorithm}_{task}_seed{args.seed}_{run_dir.name}",
            tags=[args.algorithm, args.phase, task, args.method],
            config=metadata,
            dir=str(run_dir),
        )

    env = make_gym_environment(difficulty=args.env, embodiment=args.embodiment, seed=args.seed)
    eval_settings = config["eval"]
    eval_env = make_gym_environment(difficulty=args.env, embodiment=args.embodiment, seed=int(eval_settings["seed"]))
    model = algorithms.build_model(config, env, seed=args.seed, device=args.device, verbose=args.verbose)

    target = config["target_success"]
    logger = EpisodeLogger(run_dir / "metrics" / "monitor.csv", window=int(target["window"]))
    evaluator = PeriodicEvaluation(
        eval_env,
        run_dir / "metrics" / "eval.csv",
        every_steps=int(eval_settings["every_steps"]),
        episodes=int(eval_settings["episodes"]),
        seed=int(eval_settings["seed"]),
    )
    callbacks = [logger, evaluator]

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

    try:
        model.learn(total_timesteps=int(config["total_timesteps"]), callback=CallbackList(callbacks))
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        model.save(run_dir / "checkpoints" / "final.zip")

        # Always end on an evaluation of the final policy.
        if (
            status == "completed"
            and int(eval_settings["every_steps"]) > 0
            and evaluator.last_timesteps != model.num_timesteps
        ):
            evaluator.num_timesteps = model.num_timesteps
            evaluator.evaluate()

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
        }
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

    return run_dir
