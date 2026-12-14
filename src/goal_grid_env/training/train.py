"""Train one SAC, TD3 or DDPG policy on one course.

    python scripts/train.py --env grid_plus --algorithm td3 --seed 0

    python scripts/train.py --resume runs/skills/td3/S01/seed_0/<time>

Stock Stable Baselines3 throughout: no custom losses. The run folder records
everything needed to repeat the run (see runs.py), and, while the run is
going, everything needed to continue it after a crash (see resume.py).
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

import numpy as np

import yaml

from . import algorithms, resume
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
    parser.add_argument("--env", help="Course name (grid_plus, skills/S01_straight_open) or path to a course YAML.")
    parser.add_argument(
        "--eval-env",
        default=None,
        help="Course to evaluate on, if not the training course: e.g. the target course of a curriculum or mixture. Default: --env.",
    )
    parser.add_argument("--algorithm", choices=algorithms.ALGORITHMS)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        metavar="RUN_DIR",
        help="Continue an unfinished run from its last resume save, in the same folder and with its original "
        "settings (only --device and --verbose may change). --env/--algorithm/--seed are then not needed.",
    )
    parser.add_argument("--embodiment", default="ant")
    parser.add_argument("--phase", default="skills", help="skills | generalist | hard | dev")
    parser.add_argument("--task", default=None, help="Name used in the run path and index. Default: the course name.")
    parser.add_argument("--method", default="scratch", choices=METHODS)
    parser.add_argument("--total-timesteps", type=int, default=None, help="Override total_timesteps.")
    library = parser.add_argument_group(
        "library and fine-tuning",
        "--method library_learner / library_select choose among the frozen skills each step (training/library_training.py); "
        "--init-from starts from an existing policy instead of from scratch.",
    )
    library.add_argument("--library-seed", type=int, default=None, help="Seed of the skill runs to use (default: --seed).")
    library.add_argument("--library-algorithm", default=None, choices=algorithms.ALGORITHMS,
                         help="Algorithm of the skill runs (default: --algorithm).")
    library.add_argument("--library-run-root", type=Path, default=None, help="Where the skill runs are (default: --run-root).")
    library.add_argument("--select-epsilon", type=float, default=0.1,
                         help="Chance per step that a random candidate acts instead of the critic's choice.")
    library.add_argument("--init-from", default=None,
                         help="Start from this policy: a .zip; generalist_best / generalist_final (the G_all_skills run "
                         "of the same algorithm and seed); or run:<phase>/<task> (that run's final.zip, same algorithm "
                         "and seed). Its network shape is kept, the learning rate comes from this run's config, and "
                         "the replay buffer starts empty.")
    library.add_argument("--init-seed-cycle", type=int, default=0,
                         help="With generalist_* or run: sources, start from the source run of seed (--seed mod N) "
                         "instead of --seed, so several training seeds share each source network. 0 = same seed.")
    fixes = parser.add_argument_group("fine-tuning fixes (see training/diagnostics.py)")
    fixes.add_argument("--freeze-layers", type=int, default=0,
                       help="Keep the first N hidden layers of the actor and critics fixed.")
    fixes.add_argument("--actor-warmup-steps", type=int, default=0,
                       help="Keep the whole actor fixed for the first N steps, so the critic adapts first.")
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
    adaptive.add_argument("--patience", type=int, default=0,
                          help="Also stop (past the minimum) when the best mean success of the last N checks is not "
                          "--min-delta above the best before them. 0 = off.")
    adaptive.add_argument("--min-delta", type=float, default=0.05, help="Gain that counts as still improving (--patience).")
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
        patience=int(getattr(args, "patience", 0) or 0),
        min_delta=float(getattr(args, "min_delta", 0.05)),
    )


def train_adaptive(model, callback, eval_env, budget, run_dir, *, seed, clock, progress=None, after_check=None):
    """Train in chunks to each check point; stop once learned (and past the
    minimum) or at the maximum. Returns learned_at / stop_reason / last_check.

    ``progress`` (a dict, updated in place) carries learned_at and the last
    check across a resume; ``after_check`` is called after each check (the
    resume save)."""
    from .adaptive import CheckLog, learning_check

    progress = {} if progress is None else progress
    log = CheckLog(run_dir / "metrics" / "checks.csv", append=bool(progress))
    learned_at = progress.get("learned_at")
    result = progress.get("last_check")
    history = list(progress.get("history", []))

    if result is not None:
        # Resumed right after a check: it may already be time to stop.
        reason = budget.should_stop(int(model.num_timesteps), result["passed"], history)

        if reason and int(model.num_timesteps) == progress.get("checked_at"):
            return {"learned_at": learned_at, "stop_reason": reason, "last_check": result}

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

        history.append(float(result["mean_success"]))
        progress.update(learned_at=learned_at, last_check=result, checked_at=int(model.num_timesteps), history=history)

        if after_check is not None:
            after_check()

        print(
            f"[check] {int(model.num_timesteps):,} steps: mean {result['mean_success']:.2f}, "
            f"min {result['min_success']:.2f}" + (f", failing {', '.join(result['failing'])}" if result["failing"] else ", learned"),
            flush=True,
        )
        _wandb_check(result, int(model.num_timesteps))
        reason = budget.should_stop(int(model.num_timesteps), result["passed"], history)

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


def _json_args(args: argparse.Namespace) -> dict[str, Any]:
    """The parsed arguments, JSON-safe, for metadata (and so for --resume)."""
    skip = {"argv", "script", "resume"}

    return {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items() if key not in skip}


def args_for_resume(cli: argparse.Namespace) -> tuple[argparse.Namespace, dict[str, Any]]:
    """The original run's arguments, from its metadata; only --device and
    --verbose come from the resuming command line."""
    run_dir = Path(cli.resume)
    metadata_path = run_dir / "metadata.json"

    if not metadata_path.is_file():
        raise SystemExit(f"--resume: no metadata.json in {run_dir}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if "args" not in metadata:
        raise SystemExit(f"--resume: {run_dir} was started before resume support and cannot be resumed.")

    if not resume.has_resume_state(run_dir):
        raise SystemExit(f"--resume: {run_dir} has no resume save yet (resume/state.json); start it again instead.")

    saved = dict(metadata["args"])
    args = argparse.Namespace(**saved)
    args.run_root = Path(saved["run_root"])
    args.algorithm_config_dir = Path(saved["algorithm_config_dir"]) if saved.get("algorithm_config_dir") else None
    args.library_run_root = Path(saved["library_run_root"]) if saved.get("library_run_root") else None
    args.device = cli.device
    args.verbose = cli.verbose
    args.resume = run_dir
    args.argv = getattr(cli, "argv", [])
    args.script = getattr(cli, "script", "scripts/train.py")

    return args, metadata


def _set_up_run(args: argparse.Namespace):
    """New run: resolve configs, make the folder, write metadata."""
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

    budget = adaptive_budget(args)
    metadata = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "command": exact_command([getattr(args, "script", "scripts/train.py"), *getattr(args, "argv", [])]),
        "args": _json_args(args),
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
        "adaptive": None if budget is None else budget.describe(),
        "resumes": [],
    }
    write_json(run_dir / "metadata.json", metadata)

    return run_dir, config, task, metadata


def _set_up_resume(args: argparse.Namespace, metadata: dict[str, Any]):
    """Resumed run: the saved config, CSVs trimmed back to the save point."""
    run_dir = Path(args.resume)
    state = resume.load_state(run_dir)
    config = metadata["algorithm_config"]
    task = metadata["task"]
    course, _ = resolved_course(args.env, args.embodiment)

    if course != metadata.get("course_config"):
        print(f"[resume] warning: {args.env} has changed since the run started; using the current file.", flush=True)

    for name in ("monitor.csv", "eval.csv", "checks.csv", "selection.csv"):
        resume.trim_csv(run_dir / "metrics" / name, int(state["timesteps"]))

    metadata.setdefault("resumes", []).append(
        {
            "at": datetime.now().isoformat(timespec="seconds"),
            "from_timesteps": int(state["timesteps"]),
            "git": git_state(REPO_ROOT),
            "device_requested": args.device,
        }
    )
    write_json(run_dir / "metadata.json", metadata)
    print(f"[resume] {run_dir} from {int(state['timesteps']):,} steps", flush=True)

    return run_dir, config, task, state


def _start_wandb(args, task, run_dir, metadata):
    import wandb

    previous = metadata.get("wandb") or {}
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group or f"{args.phase}/{task}",
        job_type=args.method,
        name=f"{args.algorithm}_{task}_seed{args.seed}_{run_dir.name}",
        tags=[args.algorithm, args.phase, task, args.method],
        config={key: value for key, value in metadata.items() if key != "resumes"},
        dir=str(run_dir),
        mode=args.wandb_mode,
        # A resumed run continues the same W&B run.
        id=previous.get("id"),
        resume="allow" if previous.get("id") else None,
    )
    metadata["wandb"] = {
        "project": args.wandb_project,
        "entity": run.entity if run else args.wandb_entity,
        "id": run.id if run else None,
        "url": getattr(run, "url", None),
        "mode": args.wandb_mode or os.environ.get("WANDB_MODE", "online"),
    }
    write_json(run_dir / "metadata.json", metadata)

    return run


LIBRARY_METHODS = ("library_learner", "library_select")


def _initial_model(args, config, env):
    """A model loaded from --init-from, set up to train on this task."""
    from .zero_shot import generalist_checkpoint

    cycle = int(getattr(args, "init_seed_cycle", 0) or 0)
    source_seed = args.seed % cycle if cycle > 0 else args.seed

    if args.init_from in ("generalist_best", "generalist_final"):
        run, path, steps = generalist_checkpoint(args.run_root, args.algorithm, source_seed, args.init_from.removeprefix("generalist_"))
        source = {"from": args.init_from, "run": run["run_id"], "checkpoint": path.name, "checkpoint_timesteps": steps}
    elif str(args.init_from).startswith("run:"):
        run = _named_run(args.run_root, str(args.init_from)[4:], args.algorithm, source_seed)
        path = run["dir"] / "checkpoints" / "final.zip"
        source = {"from": args.init_from, "run": run["run_id"], "checkpoint": path.name}
    else:
        path = Path(args.init_from)
        source = {"from": str(path)}

    source["source_seed"] = source_seed if not Path(str(args.init_from)).suffix else None
    model = algorithms.model_class(args.algorithm).load(path, env=env, device=args.device)
    model.verbose = args.verbose
    model.learning_starts = int(config["learning_starts"])
    # This run's learning rate, not the checkpoint's (needed for the
    # lower-learning-rate fix; the same value otherwise).
    from stable_baselines3.common.utils import get_schedule_fn

    model.learning_rate = float(config["learning_rate"])
    model.lr_schedule = get_schedule_fn(model.learning_rate)
    # The checkpoint remembers its own step count (e.g. 7M); this run's budget
    # and logs count from 0.
    model.num_timesteps = 0
    model._episode_num = 0
    model.set_random_seed(args.seed)
    source["net_arch"] = model.policy_kwargs.get("net_arch")

    return model, source


def _named_run(run_root, name: str, algorithm: str, seed: int) -> dict[str, Any]:
    """The newest completed run <phase>/<task> of this algorithm and seed."""
    from .package import find_runs

    phase, _, task = name.partition("/")
    runs = [
        r for r in find_runs(run_root, [phase])
        if r["latest"] and r["metadata"].get("task") == task
        and r["metadata"].get("algorithm") == algorithm and int(r["metadata"].get("seed", -1)) == int(seed)
    ]

    if not runs:
        raise SystemExit(f"--init-from run:{name}: no completed {algorithm} seed {seed} run of {phase}/{task}.")

    return runs[0]


def _probes(args, config, model, run_dir, *, resumed: bool):
    """Probe states (training course + probe courses) and the starting policy's
    actions on them, saved so a resumed run measures drift from the same start."""
    from goal_grid_env.environments.gymnasium import make_gym_environment

    from .diagnostics import DEFAULT_PROBE_ENV, collect_probe, course_count

    path = run_dir / "metrics" / "probe.npz"

    if resumed and path.exists():
        saved = np.load(path)
        probes = {g: saved[f"{g}_states"] for g in ("course", "skills")}
        start = {g: saved[f"{g}_start"] for g in ("course", "skills")}

        return probes, start

    probes = {}

    for group, name in (("course", args.eval_env or args.env), ("skills", config.get("probe_env") or DEFAULT_PROBE_ENV)):
        env = make_gym_environment(difficulty=name, embodiment=args.embodiment, seed=31_000)

        try:
            episodes = 3 if group == "course" else course_count(env)
            probes[group] = collect_probe(model, env, episodes=episodes, every=4, limit=1000, seed=31_000)
        finally:
            env.close()

    return probes, None


def _attach_library(args, model, run_dir, metadata, *, resumed: bool):
    from . import library
    from .library_training import SelectionLogger, attach_library

    skills = library.load_skills(
        args.library_run_root or args.run_root,
        args.library_algorithm or args.algorithm,
        args.seed if args.library_seed is None else args.library_seed,
        device=args.device,
    )
    attach_library(model, skills, learner=args.method == "library_learner", epsilon=args.select_epsilon)

    if not resumed:
        metadata["library"] = {
            "skills": {skill.name: skill.run_id for skill in skills},
            "learner": args.method == "library_learner",
            "select_epsilon": args.select_epsilon,
        }
        write_json(run_dir / "metadata.json", metadata)

    return SelectionLogger(run_dir / "metrics" / "selection.csv", model.candidate_names, append=resumed)


def train(args: argparse.Namespace) -> Path:
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

    from goal_grid_env.environments.gymnasium import make_gym_environment

    from .callbacks import EpisodeLogger, PeriodicEvaluation, RecorderClock, ResumeSaver
    from .video import recorder_from_config

    state: dict[str, Any] | None = None

    if getattr(args, "resume", None):
        metadata = getattr(args, "resume_metadata", None)

        if metadata is None:
            args, metadata = args_for_resume(args)

        run_dir, config, task, state = _set_up_resume(args, metadata)
    else:
        run_dir, config, task, metadata = _set_up_run(args)

    resumes = len(metadata.get("resumes", []))
    # Fresh environment randomness after a resume, still determined by the seed.
    env_seed = args.seed + 1000 * resumes
    wandb_run = _start_wandb(args, task, run_dir, metadata) if args.wandb_project else None

    video = config.get("video") or {}
    env = make_gym_environment(difficulty=args.env, embodiment=args.embodiment, seed=env_seed)
    train_task = resume.task_of(env)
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
    eval_task = resume.task_of(eval_env)
    eval_recorder = None

    if int(video.get("eval_every", 0)) > 0 or int(video.get("final_episodes", 0)) > 0:
        eval_recorder = recorder_from_config(eval_env, run_dir / "videos" / "eval", "eval", video, wandb_key="video/eval")
        eval_env = eval_recorder

    if state is None and getattr(args, "init_from", None):
        model, source = _initial_model(args, config, env)
        metadata["init_from"] = source
        write_json(run_dir / "metadata.json", metadata)
    elif state is None:
        model = algorithms.build_model(config, env, seed=args.seed, device=args.device, verbose=args.verbose)
    else:
        model = resume.load_model(run_dir, algorithms.model_class(args.algorithm), env, args.device)
        model.verbose = args.verbose
        model.set_random_seed(env_seed)
        # Start a fresh episode rather than continue the saved one.
        model._last_obs = None

    selection_logger = None

    if args.method in LIBRARY_METHODS:
        selection_logger = _attach_library(args, model, run_dir, metadata, resumed=state is not None)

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
    budget = adaptive_budget(args)
    progress: dict[str, Any] = {}
    previous_wall = 0.0

    if state is not None:
        logger.restore(state["logger"])

        if selection_logger is not None:
            selection_logger._episode = logger.episodes
        evaluator.restore(state["evaluator"])
        progress = dict(state.get("adaptive") or {})
        previous_wall = float(state.get("wall_seconds", 0.0))

        for task_obj, key in ((train_task, "train_sampler"), (eval_task, "eval_sampler")):
            if task_obj is not None and state.get(key) and hasattr(task_obj, "restore_sampler_state"):
                task_obj.restore_sampler_state(state[key])

    clock = time.monotonic() - previous_wall
    saved_at = {"timesteps": int(state["timesteps"]) if state else -1}

    def save_resume(force: bool = False) -> None:
        if not force and int(model.num_timesteps) == saved_at["timesteps"]:
            return

        resume.save(
            run_dir,
            model,
            {
                "logger": logger.state(),
                "evaluator": evaluator.state(),
                "adaptive": progress,
                "train_sampler": train_task.sampler_state() if hasattr(train_task, "sampler_state") else None,
                "eval_sampler": eval_task.sampler_state() if hasattr(eval_task, "sampler_state") else None,
                "wall_seconds": time.monotonic() - clock,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            },
        )
        saved_at["timesteps"] = int(model.num_timesteps)

    callbacks = [logger, evaluator]

    if selection_logger is not None:
        callbacks.append(selection_logger)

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

    frozen = int(getattr(args, "freeze_layers", 0) or 0)

    if frozen > 0:
        from .diagnostics import freeze_hidden_layers

        metadata["frozen_layers"] = freeze_hidden_layers(model, frozen)
        write_json(run_dir / "metadata.json", metadata)

    warmup = int(getattr(args, "actor_warmup_steps", 0) or 0)

    if warmup > 0:
        from .diagnostics import ActorWarmup

        callbacks.append(ActorWarmup(warmup))

    if int(config.get("diagnostics_every_steps", 0)) > 0:
        from .diagnostics import DiagnosticsCallback

        probes, start = _probes(args, config, model, run_dir, resumed=state is not None)
        diagnostics = DiagnosticsCallback(run_dir / "metrics" / "diagnostics.csv", probes,
                                          int(config["diagnostics_every_steps"]), append=state is not None, start=start)

        if start is None:  # record the starting actions now, before any update
            diagnostics.init_callback(model)
            diagnostics._start = {g: diagnostics._actions(s) for g, s in probes.items()}
            np.savez_compressed(run_dir / "metrics" / "probe.npz",
                                **{f"{g}_states": s for g, s in probes.items()},
                                **{f"{g}_start": a for g, a in diagnostics._start.items()})

        callbacks.append(diagnostics)

    if int(config.get("retention_every_steps", 0)) > 0:
        from goal_grid_env.environments.gymnasium import make_gym_environment

        from .diagnostics import DEFAULT_PROBE_ENV, RetentionCallback

        retention_env = make_gym_environment(difficulty=config.get("probe_env") or DEFAULT_PROBE_ENV,
                                             embodiment=args.embodiment, seed=32_000)
        callbacks.append(RetentionCallback(run_dir / "metrics" / "retention.csv", retention_env,
                                           int(config["retention_every_steps"]), int(config.get("retention_episodes", 5)),
                                           seed=32_000, append=state is not None))

    resume_every = int(config.get("resume_every_steps", 0))

    # Adaptive runs also save at every learning check, so a timed save is
    # only worth adding when it comes more often than the checks.
    if resume_every > 0 and (budget is None or resume_every < budget.check_every):
        callbacks.append(ResumeSaver(save_resume, resume_every))

    status = "failed"
    adaptive_result: dict[str, Any] = {}

    try:
        if budget is None:
            remaining = int(config["total_timesteps"]) - int(model.num_timesteps)

            if remaining > 0:
                model.learn(
                    total_timesteps=remaining,
                    callback=CallbackList(callbacks),
                    reset_num_timesteps=state is None,
                )
        else:
            adaptive_result = train_adaptive(
                model, CallbackList(callbacks), eval_env, budget, run_dir,
                seed=int(eval_settings["seed"]) + 50_000, clock=clock,
                progress=progress,
                after_check=(lambda: save_resume(force=True)) if resume_every > 0 else None,
            )
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        model.save(run_dir / "checkpoints" / "final.zip")

        if status != "completed" and resume_every > 0:
            # Keep what was learned since the last save. A failure inside
            # this save leaves the previous complete save in place.
            try:
                save_resume()
            except Exception as error:  # pragma: no cover - best effort
                print(f"[resume] could not save on exit: {error}", flush=True)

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
            "resumes": resumes,
        }

        if budget is not None:
            summary["adaptive"] = budget.describe()
            summary["learned_at"] = adaptive_result.get("learned_at", progress.get("learned_at"))
            summary["stop_reason"] = adaptive_result.get("stop_reason", status)
            summary["last_check"] = adaptive_result.get("last_check", progress.get("last_check"))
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

        if status == "completed":
            # The replay buffer is large; a finished run no longer needs it.
            resume.discard(run_dir)

        if wandb_run is not None:
            wandb_run.summary.update(summary)
            wandb_run.finish()

        env.close()
        eval_env.close()

    return run_dir


def main(argv: list[str] | None = None) -> Path:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    args.argv = argv

    if args.resume is None:
        missing = [flag for flag, value in (("--env", args.env), ("--algorithm", args.algorithm), ("--seed", args.seed)) if value is None]

        if missing:
            parser.error(f"the following arguments are required: {', '.join(missing)} (or --resume RUN_DIR)")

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
