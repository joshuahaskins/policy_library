"""Launch training runs from an experiment file, one at a time or in bulk.

    python scripts/launch.py run S03_corner_left --algorithm sac --seed 0
    python scripts/launch.py suite --algorithm sac --gpus 0,1 --runs-per-gpu 3
    python scripts/launch.py suite --algorithm all --gpus 0,1,2,3 --runs-per-gpu 2
    python scripts/launch.py status
    python scripts/launch.py wandb-setup

Every run is a separate ``scripts/train.py`` process, so a crash takes down
one run, not the batch. ``suite`` keeps ``--runs-per-gpu`` processes on each
listed GPU (``--gpus cpu`` runs on the CPU instead), starts the next queued run
as soon as a slot frees, and skips runs ``runs/index.csv`` already lists as
completed, so re-running the same command after an interruption picks up
where it stopped. Queue order is seed, then task, then algorithm: if a batch
is cut short, what finished is one full seed of everything rather than every
seed of a few tasks.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from . import algorithms

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "skills.yaml"
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"


# --- experiment file -----------------------------------------------------------


def load_experiment(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    allowed = {"name", "phase", "embodiment", "algorithms", "seeds", "wandb", "total_timesteps", "set", "tasks"}
    unknown = set(data) - allowed

    if unknown:
        raise ValueError(f"Unknown keys in {path}: {sorted(unknown)}")

    tasks = data.get("tasks") or []

    if not tasks:
        raise ValueError(f"{path} lists no tasks.")

    for task in tasks:
        if not isinstance(task, dict) or "task" not in task or "env" not in task:
            raise ValueError(f"Each task in {path} needs 'task' and 'env'.")

        extra = set(task) - {"task", "env", "eval_env", "total_timesteps", "set", "adaptive", "method", "args"}

        if not isinstance(task.get("args", []), list):
            raise ValueError(f"Task {task.get('task')}: args must be a list of command-line words.")

        if "adaptive" in task:
            unknown = set(task["adaptive"] or {}) - {"min", "check_every", "max", "threshold", "thresholds", "episodes_per_course",
                                                     "patience", "min_delta"}

            if unknown or "max" not in (task["adaptive"] or {}):
                raise ValueError(f"Task {task.get('task')}: adaptive needs 'max' and takes min, check_every, max, threshold, thresholds, episodes_per_course; got {sorted(task['adaptive'] or {})}")

        if extra:
            raise ValueError(f"Unknown keys for task {task.get('task')}: {sorted(extra)}")

    names = [task["task"] for task in tasks]

    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate task names in {path}.")

    for name in data.get("algorithms") or algorithms.ALGORITHMS:
        if name not in algorithms.ALGORITHMS:
            raise ValueError(f"Unknown algorithm {name!r} in {path}.")

    data.setdefault("name", Path(path).stem)
    data.setdefault("phase", "skills")
    data.setdefault("embodiment", "ant")
    data.setdefault("algorithms", list(algorithms.ALGORITHMS))
    data.setdefault("seeds", [0])
    data.setdefault("wandb", {})
    data.setdefault("set", [])

    return data


@dataclass
class Job:
    task: str
    env: str
    algorithm: str
    seed: int
    total_timesteps: int | None
    overrides: list[str] = field(default_factory=list)
    eval_env: str | None = None
    adaptive: dict | None = None
    method: str | None = None
    # extra train.py arguments, e.g. ["--init-from", "generalist_best"]
    args: list[str] = field(default_factory=list)
    # an unfinished run folder to continue instead of starting afresh
    resume: str | None = None
    # filled in when it runs
    status: str = "queued"
    gpu: str | None = None
    log: str | None = None
    started: str | None = None
    finished: str | None = None
    returncode: int | None = None
    seconds: float | None = None

    @property
    def name(self) -> str:
        return f"{self.algorithm}_{self.task}_seed{self.seed}"


def _split(values: str | None):
    if values is None:
        return None

    return [v.strip() for v in str(values).split(",") if v.strip()]


def select_algorithms(experiment, requested: str) -> list[str]:
    if requested == "all":
        return list(experiment["algorithms"])

    chosen = _split(requested)

    for name in chosen:
        if name not in algorithms.ALGORITHMS:
            raise ValueError(f"Unknown algorithm {name!r}; expected one of {algorithms.ALGORITHMS} or 'all'.")

    return chosen


def build_jobs(experiment, *, algorithm: str, tasks=None, seeds=None) -> list[Job]:
    """Every (seed, task, algorithm) combination, seed-major."""
    chosen_algorithms = select_algorithms(experiment, algorithm)
    all_tasks = {t["task"]: t for t in experiment["tasks"]}

    if tasks:
        missing = [t for t in tasks if t not in all_tasks]

        if missing:
            raise ValueError(f"Unknown task(s) {missing}; known: {list(all_tasks)}")

        task_list = [all_tasks[t] for t in tasks]
    else:
        task_list = list(experiment["tasks"])

    seed_list = [int(s) for s in (seeds if seeds is not None else experiment["seeds"])]
    jobs = []

    for seed in seed_list:
        for task in task_list:
            for name in chosen_algorithms:
                jobs.append(
                    Job(
                        task=task["task"],
                        env=task["env"],
                        algorithm=name,
                        seed=seed,
                        total_timesteps=task.get("total_timesteps", experiment.get("total_timesteps")),
                        overrides=[*experiment.get("set", []), *task.get("set", [])],
                        eval_env=task.get("eval_env"),
                        adaptive=task.get("adaptive"),
                        method=task.get("method"),
                        args=[str(a) for a in task.get("args", [])],
                    )
                )

    return jobs


def completed_runs(run_root: Path, phase: str) -> set[tuple[str, str, int]]:
    path = Path(run_root) / "index.csv"

    if not path.exists():
        return set()

    done = set()

    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row.get("phase") == phase and row.get("status") == "completed":
                try:
                    done.add((row["algorithm"], row["task"], int(row["seed"])))
                except (KeyError, ValueError):
                    continue

    return done


def unfinished_run(run_root: Path, phase: str, job: Job) -> Path | None:
    """The newest run folder for this job that stopped before finishing and
    has a resume save, if any."""
    from .resume import has_resume_state

    safe_task = job.task.replace("/", "__").replace("\\", "__")
    seed_dir = Path(run_root) / phase / job.algorithm / safe_task / f"seed_{job.seed}"

    if not seed_dir.is_dir():
        return None

    for run_dir in sorted((d for d in seed_dir.iterdir() if d.is_dir()), reverse=True):
        try:
            status = json.loads((run_dir / "summary.json").read_text(encoding="utf-8")).get("status")
        except (OSError, ValueError):
            status = None  # killed before it could write a summary

        if status == "completed":
            return None  # the newest attempt finished; nothing to resume

        if has_resume_state(run_dir):
            return run_dir

    return None


def attach_resumes(jobs: list[Job], run_root: Path, phase: str) -> int:
    count = 0

    for job in jobs:
        found = unfinished_run(run_root, phase, job)

        if found is not None:
            job.resume = str(found)
            count += 1

    return count


def train_command(job: Job, experiment, *, run_root: Path, device: str, extra_set=(), wandb_mode=None, no_wandb=False) -> list[str]:
    if job.resume:
        # Everything else comes from the run's own metadata.
        return [sys.executable, str(TRAIN_SCRIPT), "--resume", job.resume, "--device", device]

    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--env", job.env,
        "--algorithm", job.algorithm,
        "--seed", str(job.seed),
        "--phase", str(experiment["phase"]),
        "--task", job.task,
        "--embodiment", str(experiment["embodiment"]),
        "--run-root", str(run_root),
        "--device", device,
    ]

    if job.total_timesteps:
        command += ["--total-timesteps", str(int(job.total_timesteps))]

    if job.method:
        command += ["--method", job.method]

    command += job.args

    if job.eval_env:
        command += ["--eval-env", job.eval_env]

    if job.adaptive:
        a = job.adaptive
        command += ["--max-timesteps", str(int(a["max"]))]

        if a.get("min"):
            command += ["--min-timesteps", str(int(a["min"]))]

        if a.get("check_every"):
            command += ["--check-every", str(int(a["check_every"]))]

        if a.get("threshold") is not None:
            command += ["--learned-threshold", str(float(a["threshold"]))]

        if a.get("episodes_per_course"):
            command += ["--check-episodes", str(int(a["episodes_per_course"]))]

        if a.get("patience"):
            command += ["--patience", str(int(a["patience"])), "--min-delta", str(float(a.get("min_delta", 0.05)))]

        for course, value in (a.get("thresholds") or {}).items():
            command += ["--course-threshold", f"{course}={float(value)}"]

    for override in [*job.overrides, *extra_set]:
        command += ["--set", override]

    wandb_cfg = experiment.get("wandb") or {}
    mode = wandb_mode or wandb_cfg.get("mode", "online")

    if wandb_cfg.get("project") and not no_wandb and mode != "disabled":
        command += ["--wandb-project", str(wandb_cfg["project"]), "--wandb-mode", mode]

        if wandb_cfg.get("entity"):
            command += ["--wandb-entity", str(wandb_cfg["entity"])]

    return command


def child_environment(gpu: str | None, threads: int) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("MUJOCO_GL", "egl")
    env["PYTHONUNBUFFERED"] = "1"

    # Each run is mostly single-threaded physics; letting every process spawn
    # a full BLAS/OpenMP pool oversubscribes the CPU when several share a box.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = str(threads)

    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = "" if gpu == "cpu" else str(gpu)

    return env


# --- scheduler ----------------------------------------------------------------


def parse_gpus(value: str) -> list[str]:
    if value.strip().lower() in ("cpu", "none"):
        return ["cpu"]

    gpus = _split(value)

    if not gpus:
        raise ValueError("--gpus needs a list like 0,1 or 'cpu'.")

    for gpu in gpus:
        if not gpu.isdigit():
            raise ValueError(f"GPU ids are integers; got {gpu!r}.")

    return gpus


class Scheduler:
    """Keep ``runs_per_gpu`` processes on each GPU until the queue is empty."""

    POLL_SECONDS = 2.0

    def __init__(self, jobs, experiment, *, gpus, runs_per_gpu, run_root, log_dir, threads, extra_set=(), wandb_mode=None, no_wandb=False):
        self.queue = list(jobs)
        self.experiment = experiment
        self.slots = [gpu for gpu in gpus for _ in range(int(runs_per_gpu))]
        self.run_root = Path(run_root)
        self.log_dir = Path(log_dir)
        self.threads = int(threads)
        self.extra_set = list(extra_set)
        self.wandb_mode = wandb_mode
        self.no_wandb = no_wandb
        self.running: dict[int, tuple[Job, subprocess.Popen, float, Any]] = {}
        self.finished: list[Job] = []
        self._stopping = False

    def _manifest(self):
        jobs = [asdict(j) for j in self.finished] + [asdict(j) for j, *_ in self.running.values()] + [asdict(j) for j in self.queue]
        payload = {
            "experiment": self.experiment.get("name"),
            "updated": datetime.now().isoformat(timespec="seconds"),
            "slots": self.slots,
            "jobs": jobs,
        }
        (self.log_dir / "launch.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _start(self, slot: int) -> None:
        job = self.queue.pop(0)
        gpu = self.slots[slot]
        device = "cpu" if gpu == "cpu" else "cuda"
        command = train_command(
            job,
            self.experiment,
            run_root=self.run_root,
            device=device,
            extra_set=self.extra_set,
            wandb_mode=self.wandb_mode,
            no_wandb=self.no_wandb,
        )
        log_path = self.log_dir / f"{job.name}.log"
        log = log_path.open("w", encoding="utf-8")
        log.write(" ".join(command) + "\n\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=child_environment(gpu, self.threads),
            stdout=log,
            stderr=subprocess.STDOUT,
            # Own process group: a Ctrl-C in the terminal reaches only the
            # launcher, which forwards exactly one interrupt per job.
            start_new_session=True,
        )
        job.status = "running"
        job.gpu = gpu
        job.log = str(log_path)
        job.started = datetime.now().isoformat(timespec="seconds")
        self.running[slot] = (job, process, time.monotonic(), log)
        print(f"[start] {job.name} on {'CPU' if gpu == 'cpu' else 'GPU ' + gpu}  ({len(self.queue)} queued)", flush=True)

    def _reap(self) -> None:
        for slot, (job, process, started, log) in list(self.running.items()):
            code = process.poll()

            if code is None:
                continue

            log.close()
            job.returncode = code
            job.seconds = round(time.monotonic() - started, 1)
            job.finished = datetime.now().isoformat(timespec="seconds")
            job.status = "completed" if code == 0 else ("interrupted" if self._stopping else "failed")
            self.finished.append(job)
            del self.running[slot]
            print(f"[{job.status}] {job.name} after {job.seconds / 60:.1f} min" + ("" if code == 0 else f" (exit {code}; see {job.log})"), flush=True)

    def stop(self, *_):
        if self._stopping:
            print("Killing running jobs.", flush=True)

            for _, process, *_ in self.running.values():
                process.kill()

            return

        self._stopping = True
        print("\nStopping: asking running jobs to save and exit (Ctrl-C again to kill)...", flush=True)

        for job, process, *_ in self.running.values():
            try:
                process.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass

    def run(self) -> list[Job]:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        previous = signal.signal(signal.SIGINT, self.stop)

        try:
            while self.queue or self.running:
                self._reap()

                if not self._stopping:
                    for slot in range(len(self.slots)):
                        if slot not in self.running and self.queue:
                            self._start(slot)

                self._manifest()

                if self._stopping and not self.running:
                    break

                time.sleep(self.POLL_SECONDS)
        except KeyboardInterrupt:
            for _, process, *_ in self.running.values():
                process.kill()
            raise
        finally:
            signal.signal(signal.SIGINT, previous)
            self._manifest()

        return self.finished


# --- commands -----------------------------------------------------------------


def cmd_run(args) -> int:
    experiment = load_experiment(args.experiment)
    jobs = build_jobs(experiment, algorithm=args.algorithm, tasks=[args.task], seeds=[args.seed])
    job = jobs[0]

    if not args.no_resume and attach_resumes([job], args.run_root, experiment["phase"]):
        print(f"Resuming unfinished run {job.resume} (--no-resume to start afresh).", flush=True)

    device = args.device or ("cpu" if args.gpu == "cpu" else ("cuda" if args.gpu is not None else "auto"))
    command = train_command(
        job,
        experiment,
        run_root=args.run_root,
        device=device,
        extra_set=args.overrides or [],
        wandb_mode=args.wandb_mode,
        no_wandb=args.no_wandb,
    )
    print(" ".join(command), flush=True)

    if args.dry_run:
        return 0

    return subprocess.call(command, cwd=REPO_ROOT, env=child_environment(args.gpu, args.threads_per_run))


def cmd_suite(args) -> int:
    experiment = load_experiment(args.experiment)
    jobs = build_jobs(experiment, algorithm=args.algorithm, tasks=_split(args.tasks), seeds=_split(args.seeds))
    done = set() if args.rerun_completed else completed_runs(args.run_root, experiment["phase"])
    todo = [j for j in jobs if (j.algorithm, j.task, j.seed) not in done]
    resuming = 0 if args.no_resume else attach_resumes(todo, args.run_root, experiment["phase"])
    gpus = parse_gpus(args.gpus)
    skipped = len(jobs) - len(todo)
    print(
        f"{experiment['name']}: {len(jobs)} runs ({len(todo)} to do{f', {resuming} resuming' if resuming else ''}, {skipped} already completed) "
        f"on {len(gpus) * args.runs_per_gpu} slots ({', '.join('CPU' if g == 'cpu' else 'GPU ' + g for g in gpus)} x {args.runs_per_gpu})",
        flush=True,
    )

    if args.dry_run:
        for job in todo:
            print("  " + job.name + (f"  (resume {job.resume})" if job.resume else ""))

        return 0

    if not todo:
        return 0

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = Path(args.run_root) / "_launch" / f"{stamp}_{experiment['name']}_{args.algorithm.replace(',', '+')}"
    scheduler = Scheduler(
        todo,
        experiment,
        gpus=gpus,
        runs_per_gpu=args.runs_per_gpu,
        run_root=args.run_root,
        log_dir=log_dir,
        threads=args.threads_per_run,
        extra_set=args.overrides or [],
        wandb_mode=args.wandb_mode,
        no_wandb=args.no_wandb,
    )
    finished = scheduler.run()
    failed = [j for j in finished if j.status != "completed"]
    print(f"\nDone: {len(finished) - len(failed)} completed, {len(failed)} not. Logs and launch.json in {log_dir}", flush=True)

    for job in failed:
        print(f"  {job.status}: {job.name}  ({job.log})")

    return 1 if failed else 0


def cmd_status(args) -> int:
    experiment = load_experiment(args.experiment)
    done = completed_runs(args.run_root, experiment["phase"])
    seeds = [int(s) for s in experiment["seeds"]]
    names = list(experiment["algorithms"])
    width = max(len(t["task"]) for t in experiment["tasks"])
    print(" " * width + "  " + "  ".join(f"{a:>{len(seeds) + 4}}" for a in names))

    for task in experiment["tasks"]:
        cells = []

        for name in names:
            count = sum((name, task["task"], s) in done for s in seeds)
            cells.append(f"{count}/{len(seeds):<{len(seeds) + 2}}")

        print(f"{task['task']:<{width}}  " + "  ".join(cells))

    total = len(experiment["tasks"]) * len(names) * len(seeds)
    print(f"\n{len(done & {(a, t['task'], s) for a in names for t in experiment['tasks'] for s in seeds})}/{total} runs completed")

    return 0


def cmd_wandb_setup(args) -> int:
    """Check the W&B login and create the experiment's project if missing."""
    experiment = load_experiment(args.experiment)
    cfg = experiment.get("wandb") or {}
    project = args.project or cfg.get("project")

    if not project:
        print("No wandb.project in the experiment file.")
        return 1

    try:
        import wandb
    except ImportError:
        print("wandb is not installed: pip install -e '.[train]'")
        return 1

    try:
        api = wandb.Api(timeout=20)
        entity = args.entity or cfg.get("entity") or api.default_entity
    except Exception as error:  # no login, or no network
        print(f"Could not reach W&B ({error}).")
        print("If this machine is not logged in: `wandb login`.")
        print("If it has no internet: set wandb.mode: offline in the experiment file, then later run")
        print("  wandb sync runs/<phase>/**/wandb/offline-run-*   from a machine that does.")
        return 1

    existing = {p.name for p in api.projects(entity)}

    if project in existing:
        print(f"Project exists: https://wandb.ai/{entity}/{project}")
        return 0

    api.create_project(project, entity)
    print(f"Created project: https://wandb.ai/{entity}/{project}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch training runs from an experiment file.")
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT, help="Experiment file (default: configs/experiments/skills.yaml).")
    parser.add_argument("--run-root", type=Path, default=REPO_ROOT / "runs")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--set", action="append", dest="overrides", metavar="KEY=VALUE", help="Extra algorithm-config override for these runs; repeatable.")
        p.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default=None, help="Override the experiment file's wandb.mode.")
        p.add_argument("--no-wandb", action="store_true", help="Do not log to W&B.")
        p.add_argument("--threads-per-run", type=int, default=2, help="CPU threads each run may use (OMP/MKL).")
        p.add_argument("--dry-run", action="store_true", help="Print what would run and stop.")
        p.add_argument("--no-resume", action="store_true", help="Start unfinished runs afresh instead of continuing them from their last resume save.")

    run = sub.add_parser("run", help="Train one task / algorithm / seed.")
    run.add_argument("task")
    run.add_argument("--algorithm", required=True, choices=algorithms.ALGORITHMS)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--gpu", default=None, help="GPU id to pin the run to, or 'cpu'. Default: let the trainer choose.")
    run.add_argument("--device", default=None, help="Override the trainer's --device.")
    common(run)
    run.set_defaults(func=cmd_run)

    suite = sub.add_parser("suite", help="Train every task x seed for one algorithm, several, or all.")
    suite.add_argument("--algorithm", required=True, help="sac, td3, ddpg, a comma list, or 'all'.")
    suite.add_argument("--gpus", required=True, help="GPU ids, e.g. 0,1,2,3; or 'cpu'.")
    suite.add_argument("--runs-per-gpu", type=int, default=1)
    suite.add_argument("--tasks", default=None, help="Comma list of task names (default: all in the file).")
    suite.add_argument("--seeds", default=None, help="Comma list of seeds (default: the file's seeds).")
    suite.add_argument("--rerun-completed", action="store_true", help="Also run combinations index.csv lists as completed.")
    common(suite)
    suite.set_defaults(func=cmd_suite)

    status = sub.add_parser("status", help="Completed runs per task and algorithm, from runs/index.csv.")
    status.set_defaults(func=cmd_status)

    setup = sub.add_parser("wandb-setup", help="Check the W&B login and create the project if missing.")
    setup.add_argument("--project", default=None)
    setup.add_argument("--entity", default=None)
    setup.set_defaults(func=cmd_wandb_setup)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.run_root = Path(args.run_root).resolve()
    args.experiment = Path(args.experiment).resolve()

    return int(args.func(args) or 0)
