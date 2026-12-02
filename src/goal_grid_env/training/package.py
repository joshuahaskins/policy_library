"""Bundle every run's results into one shareable .tar.gz.

    python scripts/package_results.py                    # runs/ -> results/skill_library_results_<date>.tar.gz
    python scripts/package_results.py --dry-run          # list what would go in, with sizes

The package holds:

    README.md            what is where, and what each column means
    tables/runs.csv      one row per run: settings, outcome, current/latest flags
    tables/summary.csv   per phase/task/algorithm: mean, spread over seeds
    tables/episodes.csv  every training episode of every run (monitor.csv, merged)
    tables/evals.csv     every periodic evaluation (eval.csv, merged)
    tables/checks.csv    every learning check of adaptive runs (checks.csv, merged)
    tables/index.csv     runs/index.csv as written by the trainer
    runs/<phase>/<algorithm>/<task>/seed_<n>/<time>/
        metadata.json, summary.json, course.yaml, courses/, metrics/
        checkpoints/final.zip                     (--no-checkpoints to leave out)
        videos/eval/*final*.mp4, last training video(s)   (--no-videos to leave out)
    configs/, docs/      the repository's course, algorithm and experiment files

Every table carries ``run_id`` (the run's folder below runs/), so rows join
across tables and back to the run folders.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import tarfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]

# The course versions the library uses for each skill, and the generalist.
# A run is flagged current when its (phase, task) is listed here and it is
# the newest completed run of its algorithm and seed. Edit if a choice changes.
CURRENT = {
    ("skills", "S01_straight_open"),
    ("skills", "S02_straight_corridor"),
    ("skills", "S03_corner_left"),
    ("skills", "S04_corner_right"),
    ("skills", "S05_opening_wide"),
    ("curriculum", "S06_curriculum"),
    ("skills", "S07_detour_obstacle"),
    ("skills", "S08_diagonal_room"),
    ("skills", "S09_arrive_hold_v2"),
    ("curriculum", "S10_curriculum_3M"),
    ("skills", "S11_turn_around_v2"),
    ("generalist", "G_all_skills"),
}

RUN_COLUMNS = (
    "run_id",
    "phase",
    "algorithm",
    "task",
    "method",
    "seed",
    "current",
    "latest",
    "status",
    "timesteps",
    "episodes",
    "episodes_to_target",
    "final_train_success",
    "final_eval_success",
    "learned_at",
    "stop_reason",
    "wall_clock_hours",
    "resumes",
    "env",
    "eval_env",
    "budget_timesteps",
    "max_timesteps",
    "net_arch_pi",
    "net_arch_qf",
    "started_at",
    "finished_at",
    "git_commit",
    "wandb_url",
)
KEY_COLUMNS = ("run_id", "phase", "algorithm", "task", "method", "seed")
SUMMARY_METRICS = ("final_eval_success", "final_train_success", "episodes_to_target", "timesteps", "wall_clock_hours", "learned_at")


# --- finding runs ---------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def find_runs(run_root: Path, phases: list[str] | None = None) -> list[dict[str, Any]]:
    """Every run folder under ``run_root``: one with a metadata.json and a
    metrics/ folder (so W&B's own files and launcher logs are skipped)."""
    run_root = Path(run_root)
    runs = []

    for metadata_path in sorted(run_root.rglob("metadata.json")):
        run_dir = metadata_path.parent

        if not (run_dir / "metrics").is_dir() or "_launch" in run_dir.relative_to(run_root).parts:
            continue

        metadata = _read_json(metadata_path)

        if metadata is None or (phases and metadata.get("phase") not in phases):
            continue

        runs.append(
            {
                "dir": run_dir,
                "run_id": run_dir.relative_to(run_root).as_posix(),
                "metadata": metadata,
                "summary": _read_json(run_dir / "summary.json") or {},
            }
        )

    _flag(runs)

    return runs


def _flag(runs: list[dict[str, Any]]) -> None:
    """latest: the newest completed run of its phase/algorithm/task/method/seed
    (older ones are repeats). current: latest, and a version the library uses."""
    newest: dict[tuple, dict[str, Any]] = {}

    for run in runs:
        run["latest"] = False
        run["current"] = False
        meta = run["metadata"]

        if run["summary"].get("status") != "completed":
            continue

        combo = (meta.get("phase"), meta.get("algorithm"), meta.get("task"), meta.get("method"), meta.get("seed"))

        if combo not in newest or meta.get("started_at", "") > newest[combo]["metadata"].get("started_at", ""):
            newest[combo] = run

    for run in newest.values():
        run["latest"] = True
        run["current"] = (run["metadata"].get("phase"), run["metadata"].get("task")) in CURRENT


# --- tables ---------------------------------------------------------------------


def run_row(run: dict[str, Any]) -> dict[str, Any]:
    meta, summary = run["metadata"], run["summary"]
    config = meta.get("algorithm_config") or {}
    net = config.get("net_arch") or {}
    adaptive = meta.get("adaptive") or {}
    wall = summary.get("wall_clock_seconds")

    return {
        "run_id": run["run_id"],
        "phase": meta.get("phase"),
        "algorithm": meta.get("algorithm"),
        "task": meta.get("task"),
        "method": meta.get("method"),
        "seed": meta.get("seed"),
        "current": run["current"],
        "latest": run["latest"],
        "status": summary.get("status", "unfinished"),
        "timesteps": summary.get("timesteps"),
        "episodes": summary.get("episodes"),
        "episodes_to_target": summary.get("episodes_to_target"),
        "final_train_success": summary.get("final_train_success"),
        "final_eval_success": summary.get("final_eval_success"),
        "learned_at": summary.get("learned_at"),
        "stop_reason": summary.get("stop_reason"),
        "wall_clock_hours": None if wall is None else round(float(wall) / 3600, 2),
        "resumes": summary.get("resumes", 0),
        "env": meta.get("env"),
        "eval_env": meta.get("eval_env"),
        "budget_timesteps": config.get("total_timesteps") if not adaptive else None,
        "max_timesteps": adaptive.get("max_timesteps"),
        "net_arch_pi": json.dumps(net.get("pi")) if net else None,
        "net_arch_qf": json.dumps(net.get("qf")) if net else None,
        "started_at": meta.get("started_at"),
        "finished_at": summary.get("finished_at"),
        "git_commit": (meta.get("git") or {}).get("commit"),
        "wandb_url": (meta.get("wandb") or {}).get("url"),
    }


def _number(value) -> float | None:
    if value in (None, ""):
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per phase/task/algorithm/method, over the latest completed run of each seed."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        if row["latest"]:
            groups[(row["phase"], row["task"], row["algorithm"], row["method"])].append(row)

    out = []

    for (phase, task, algorithm, method), members in sorted(groups.items(), key=lambda item: tuple(str(k) for k in item[0])):
        entry: dict[str, Any] = {
            "phase": phase,
            "task": task,
            "algorithm": algorithm,
            "method": method,
            "current": any(m["current"] for m in members),
            "seeds": len(members),
            "reached_target": sum(_number(m["episodes_to_target"]) is not None for m in members),
        }

        for metric in SUMMARY_METRICS:
            values = [v for v in (_number(m[metric]) for m in members) if v is not None]
            entry[f"{metric}_mean"] = round(statistics.fmean(values), 4) if values else None
            entry[f"{metric}_std"] = round(statistics.stdev(values), 4) if len(values) > 1 else None
            entry[f"{metric}_min"] = min(values) if values else None
            entry[f"{metric}_max"] = max(values) if values else None

        out.append(entry)

    return out


def merged_csv(runs: list[dict[str, Any]], name: str) -> tuple[list[str], list[dict[str, Any]]]:
    """metrics/<name> of every run, one table, with the run's key columns
    first. Columns are the union, since later runs log extra fields."""
    columns: list[str] = []
    rows: list[dict[str, Any]] = []

    for run in runs:
        path = run["dir"] / "metrics" / name

        if not path.is_file():
            continue

        keys = {k: v for k, v in run_row(run).items() if k in KEY_COLUMNS}

        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            for field in reader.fieldnames or []:
                if field not in columns:
                    columns.append(field)

            for row in reader:
                rows.append({**keys, **row})

    return [*KEY_COLUMNS, *columns], rows


def _csv_bytes(columns, rows) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

    return buffer.getvalue().encode("utf-8")


# --- which files of each run ---------------------------------------------------


RUN_FILES = ("metadata.json", "summary.json", "course.yaml")


def run_files(run: dict[str, Any], *, checkpoints: bool, videos: bool, train_videos: int) -> list[Path]:
    run_dir = run["dir"]
    files = [run_dir / name for name in RUN_FILES if (run_dir / name).is_file()]
    files += sorted(p for p in (run_dir / "courses").glob("*") if p.is_file())
    files += sorted(p for p in (run_dir / "metrics").glob("*.csv") if p.is_file())

    if checkpoints and (run_dir / "checkpoints" / "final.zip").is_file():
        files.append(run_dir / "checkpoints" / "final.zip")

    if videos:
        files += sorted((run_dir / "videos" / "eval").glob("*_final_*.mp4"))

        if train_videos > 0:
            # Named train_step<00000000>_ep..., so name order is step order.
            files += sorted((run_dir / "videos" / "train").glob("*.mp4"))[-train_videos:]

    return files


def repo_files(repo_root: Path) -> list[Path]:
    files = []

    for folder in ("configs", "docs"):
        files += sorted(p for p in (Path(repo_root) / folder).rglob("*") if p.is_file())

    return files


# --- README ---------------------------------------------------------------------


def readme(runs, rows, *, created: str, options: dict[str, Any]) -> str:
    counts: dict[str, int] = defaultdict(int)

    for row in rows:
        counts[row["phase"]] += 1

    current = sorted({f"{phase}/{task}" for phase, task in CURRENT})
    lines = [
        "# Skill library: training results",
        "",
        f"Packaged {created} from {len(runs)} runs ({', '.join(f'{p}: {n}' for p, n in sorted(counts.items()))}).",
        f"Included: checkpoints {'yes' if options['checkpoints'] else 'no'}, "
        f"final eval videos {'yes' if options['videos'] else 'no'}, "
        f"last {options['train_videos'] if options['videos'] else 0} training video(s) per run.",
        "",
        "## Where to start",
        "",
        "- `tables/summary.csv`: one row per phase/task/algorithm, averaged over seeds. Filter `current == True` for the",
        "  versions the library uses.",
        "- `tables/runs.csv`: one row per run. `run_id` is its folder under `runs/` and joins every table.",
        "- `tables/episodes.csv`: every training episode (learning curves). Plot `success` (rolling mean) against",
        "  `timesteps` or `episode`, grouped by `algorithm` and `task`.",
        "- `tables/evals.csv`: periodic deterministic evaluations (`success_rate` against `timesteps`).",
        "- `tables/checks.csv`: learning checks of the adaptive (generalist) runs, with per-course success.",
        "- `tables/zero_shot_episodes.csv`: every zero-shot episode on the hard courses (phase `zero_shot`; `method`",
        "  is library, oracle, generalist_final or generalist_best), with the share of steps each skill acted.",
        "  Step-by-step skill choices are in each zero-shot run's `metrics/selection.csv`.",
        "",
        "## Flags in runs.csv and summary.csv",
        "",
        "- `latest`: the newest completed run of its phase/algorithm/task/seed. Earlier repeats are kept but not",
        "  counted in summary.csv.",
        "- `current`: latest, and one of the course versions the library uses:",
        "",
        *[f"  - {name}" for name in current],
        "",
        "## Column notes",
        "",
        "- `final_train_success`: success rate over the last `target_success.window` (50) training episodes.",
        "- `final_eval_success`: success rate of the last deterministic evaluation (20 episodes; 55 for generalists).",
        "- `episodes_to_target`: first training episode at which the rolling 50-episode success reached 0.8; empty if",
        "  never.",
        "- `learned_at` / `stop_reason`: adaptive runs only. The first learning check where every course passed, and",
        "  why training stopped (`learned` or `max_timesteps`).",
        "- `resumes`: how many times a run was continued after a crash. Its metrics are continuous.",
        "- In episodes.csv, `termination_reason` says how an episode ended (`finish`, `time_limit`, `fell_in_gap`, `obstacle_contact`, ...),",
        "  and `course_id` names the course of mixture and curriculum runs; `curriculum_stage` is the stage index.",
        "",
        "## Per-run folders",
        "",
        "`runs/<phase>/<algorithm>/<task>/seed_<n>/<time>/` holds the run's `metadata.json` (exact command, full",
        "resolved config, git commit, package versions), `summary.json`, the frozen `course.yaml` (and `courses/`",
        "for mixtures), its raw `metrics/`, and, if included, `checkpoints/final.zip` and its videos:",
        "`videos/eval/eval_final_*.mp4` (final policy) and the last `videos/train/*.mp4`.",
        "",
        "To evaluate or film a policy locally, from the repository:",
        "",
        "    python scripts/evaluate.py <path to the run folder> --episodes 20 --video-episodes 3",
        "",
        "`configs/` and `docs/` are the repository's own files at packaging time.",
        "",
    ]

    return "\n".join(lines)


# --- packaging ------------------------------------------------------------------


def build(args) -> Path | None:
    started = time.monotonic()
    runs = find_runs(args.run_root, args.phases)

    if not runs:
        raise SystemExit(f"No runs found under {args.run_root}.")

    rows = [run_row(run) for run in runs]
    files = {
        run["run_id"]: run_files(run, checkpoints=not args.no_checkpoints, videos=not args.no_videos, train_videos=args.train_videos)
        for run in runs
    }
    extra = repo_files(args.repo_root)
    sizes = defaultdict(int)

    for paths in files.values():
        for path in paths:
            kind = "checkpoints" if path.suffix == ".zip" else "videos" if path.suffix == ".mp4" else "metrics/configs"
            sizes[kind] += path.stat().st_size

    sizes["repo configs/docs"] = sum(p.stat().st_size for p in extra)
    print(f"{len(runs)} runs ({sum(r['current'] for r in rows)} current, {sum(not r['latest'] for r in rows)} repeats or unfinished)")

    for kind, size in sizes.items():
        print(f"  {kind:<18} {size / 1e6:9.1f} MB")

    print("  (plus the merged tables; everything is gzip-compressed)")

    if args.dry_run:
        for run in runs:
            flag = "current" if run["current"] else ("latest" if run["latest"] else "-")
            print(f"  {flag:<8} {run['run_id']}  ({len(files[run['run_id']])} files)")

        return None

    created = datetime.now().strftime("%Y-%m-%d %H:%M")
    out = Path(args.out or REPO_ROOT / "results" / f"skill_library_results_{datetime.now():%Y%m%d}.tar.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    root = out.name.removesuffix(".tar.gz").removesuffix(".tgz")
    options = {"checkpoints": not args.no_checkpoints, "videos": not args.no_videos, "train_videos": args.train_videos}

    summary = summary_rows(rows)
    tables = {
        "tables/runs.csv": _csv_bytes(RUN_COLUMNS, rows),
        "tables/summary.csv": _csv_bytes(list(summary[0]) if summary else ["phase"], summary),
    }

    for name, table in (("episodes.csv", "monitor.csv"), ("evals.csv", "eval.csv"), ("checks.csv", "checks.csv"),
                        ("zero_shot_episodes.csv", "episodes.csv")):
        columns, merged = merged_csv(runs, table)
        tables[f"tables/{name}"] = _csv_bytes(columns, merged)
        print(f"  tables/{name}: {len(merged):,} rows", flush=True)

    index = Path(args.run_root) / "index.csv"

    with tarfile.open(out, "w:gz") as tar:
        def add_bytes(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(data)
            info.mtime = int(time.time())
            tar.addfile(info, io.BytesIO(data))

        add_bytes("README.md", readme(runs, rows, created=created, options=options).encode("utf-8"))

        for name, data in tables.items():
            add_bytes(name, data)

        if index.is_file():
            tar.add(index, arcname=f"{root}/tables/index.csv")

        for run in runs:
            for path in files[run["run_id"]]:
                tar.add(path, arcname=f"{root}/runs/{run['run_id']}/{path.relative_to(run['dir']).as_posix()}")

        for path in extra:
            tar.add(path, arcname=f"{root}/{path.relative_to(args.repo_root).as_posix()}")

    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - started:.0f} s")

    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bundle all runs' results into one shareable .tar.gz.")
    parser.add_argument("--run-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Where configs/ and docs/ are copied from.")
    parser.add_argument("--out", type=Path, default=None, help="Default: results/skill_library_results_<date>.tar.gz")
    parser.add_argument("--phases", type=lambda s: [p.strip() for p in s.split(",") if p.strip()], default=None,
                        help="Comma list, e.g. skills,curriculum,generalist (default: all).")
    parser.add_argument("--no-checkpoints", action="store_true", help="Leave out checkpoints/final.zip.")
    parser.add_argument("--no-videos", action="store_true", help="Leave out all videos.")
    parser.add_argument("--train-videos", type=int, default=1, help="Last N training videos per run (default 1).")
    parser.add_argument("--dry-run", action="store_true", help="List runs and sizes; write nothing.")

    return parser


def main(argv: list[str] | None = None):
    return build(build_parser().parse_args(argv))
