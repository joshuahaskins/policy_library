"""Evaluate a trained run on fixed seeds, on its own course or another one.

    python scripts/evaluate.py runs/skills/sac/grid_plus/seed_0/<time>
    python scripts/evaluate.py <run_dir> --env grid_corner --episodes 100   # zero-shot

Writes <run_dir>/eval/<time>/evaluation_episodes.csv and evaluation.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .algorithms import model_class
from .evaluation import run_episodes, summarize
from .runs import exact_command, timestamp, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", default="final", help="final, step_<n>_steps, or a path to a .zip")
    parser.add_argument("--env", default=None, help="Course to evaluate on. Default: the run's own course.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None, help="First episode seed. Default: the run's eval seed.")
    parser.add_argument("--stochastic", action="store_true", help="Sample actions instead of using the mean.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--video-episodes", type=int, default=0, help="Film the first N episodes to <eval dir>/videos/.")
    parser.add_argument("--video-lidar", action="store_true", help="Draw the lidar rays on the overhead view.")

    return parser


def checkpoint_path(run_dir: Path, checkpoint: str) -> Path:
    candidate = Path(checkpoint)

    if candidate.suffix == ".zip" and candidate.is_file():
        return candidate

    path = run_dir / "checkpoints" / f"{checkpoint}.zip"

    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint {path}")

    return path


def evaluate(args: argparse.Namespace) -> Path:
    from goal_grid_env.environments.gymnasium import make_gym_environment
    from goal_grid_env.utils.evaluation import write_episode_csv

    run_dir = Path(args.run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    # Default: the course the run was evaluated on during training.
    env_name = args.env or metadata.get("eval_env") or metadata["env"]
    seed = args.seed

    if seed is None:
        seed = int(metadata["algorithm_config"]["eval"]["seed"])

    path = checkpoint_path(run_dir, args.checkpoint)
    model = model_class(metadata["algorithm"]).load(path, device=args.device)
    env = make_gym_environment(difficulty=env_name, embodiment=metadata["embodiment"], seed=seed)

    out_dir = run_dir / "eval" / timestamp()
    suffix = 1
    base = out_dir

    while out_dir.exists():
        out_dir = base.with_name(f"{base.name}_{suffix}")
        suffix += 1

    out_dir.mkdir(parents=True)

    if args.video_episodes > 0:
        from .video import recorder_from_config

        video = dict(metadata["algorithm_config"].get("video") or {})
        video["lidar"] = args.video_lidar or video.get("lidar", False)
        env = recorder_from_config(env, out_dir / "videos", Path(env_name).stem, video)
        env.arm(min(args.video_episodes, args.episodes))

    try:
        episodes = run_episodes(
            model,
            env,
            episodes=args.episodes,
            seed=seed,
            deterministic=not args.stochastic,
        )
    finally:
        env.close()

    summary = summarize(episodes)
    write_episode_csv(out_dir / "evaluation_episodes.csv", episodes)
    write_json(
        out_dir / "evaluation.json",
        {
            "summary": summary,
            "config": {
                "command": exact_command([getattr(args, "script", "scripts/evaluate.py"), *getattr(args, "argv", [])]),
                "checkpoint": str(path),
                "env": env_name,
                "zero_shot": env_name not in (metadata["env"], metadata.get("eval_env")),
                "trained_on": metadata["env"],
                "algorithm": metadata["algorithm"],
                "seed": seed,
                "episodes": args.episodes,
                "deterministic": not args.stochastic,
            },
        },
    )

    return out_dir


def main(argv: list[str] | None = None) -> Path:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.argv = argv
    out_dir = evaluate(args)
    print(out_dir)

    return out_dir
