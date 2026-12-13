# goal-grid-env

Goal-conditioned locomotion environments on a configurable 3×3 (or larger) grid of
rooms, built on [dm_control](https://github.com/google-deepmind/dm_control). An ant
(or a humanoid) spawns in the centre cell, senses walls with a 16-ray lidar ring
plus an egocentric goal vector, and must reach a goal cell.

| `grid_plus` | `grid_corner` |
| --- | --- |
| ![grid_plus](docs/plus_arena.png) | ![grid_corner](docs/corner_arena.png) |

## Courses

| course | walls | goals |
| --- | --- | --- |
| `grid_plus` | four corner cells sealed (a plus) | the four arm ends |
| `grid_corner` | the plus, with one wall into the goal corner opened at random each episode | the four corners |
| `grid_open` | no interior walls | every cell |
| `grid_random` | each interior wall present with some probability, resampled per episode | every cell |

Course files live in `configs/environments/`; walker settings in `configs/embodiments/`.
Every course option can also be overridden when the environment is built. The
design reasoning (arena, goal encodings, reward, shaping) is in
[`docs/goal_grid_design.md`](docs/goal_grid_design.md).

## Install

Python 3.12 is required (`labmaze`, a dm_control dependency, has no wheels for newer versions).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[train,test]"
```

## Use

```python
from goal_grid_env.environments import make_gym_environment

env = make_gym_environment(difficulty="grid_corner", embodiment="ant",
                           fixed_goal="up_right", seed=0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

`make_environment` (same arguments) returns the raw dm_control environment instead
of the Gymnasium one. Useful options: `grid_walls`, `goal_set`, `fixed_goal`,
`goal_encoding`, `cell_size`, `grid_size`, `reward_mode`, `shaping_weight`.

## Course files

Skill-library courses add a `meta`, a `start` and extra `grid` keys to the files
above: explicit `closed_walls` / `removed_walls`, `openings` (doorways),
`obstacles`, `floor_gaps`, `goal_offsets`, `waypoints`, `route_waypoints`,
`hold_steps` and a facing rule (`facing`, `facing_tolerance`: success only counts
while the ant faces the given way, e.g. the turn-around skill; `reward.facing_weight`
adds a potential-based reward for turning that way). `termination.nonfoot_contact: false`
stops body-floor contact from ending an episode, for skills that need stumbling room. [`docs/course_template.yaml`](docs/course_template.yaml) lists every
field with its default; copy it to start a new course. Courses are checked when they
load: unknown keys, doorways that run off their wall, obstacles or trenches on the
start or goal, and goals the walls make unreachable are all errors.

Every course also has **downward rays**: 8 directions at 1.0 m and 1.5 m around the
torso, reporting the drop to whatever is below (floor ≈ 0.26, a 1 m trench ≈ 0.76).
They are on even where there is no trench, so every skill sees the same 187-number
observation. Both ray sets turn with the ant (`sensors.frame: body`, the default), so
a corridor reads the same whichever way it runs; `frame: world` restores the original
ring fixed to the arena.

A **generalist mixture** file lists courses instead of describing one:

```yaml
meta: {id: G_all_skills, version: 1}
mixture:
  sampling: round_robin      # round_robin | uniform
  courses:
    - {path: skills/S01_straight_open.yaml, weight: 1}
    - {path: skills/S02_straight_corridor.yaml, weight: 1}
```

`sampling: curriculum` treats the listed courses as stages, easiest first: training
moves to the next stage once `advance_at` of the last `window` episodes on the current one
succeed, and a `review` share of episodes revisits earlier stages (see
`configs/environments/curriculum/`). Train such a course with `--eval-env <target course>`
so evaluation measures the skill you actually want; experiment files take `eval_env` per task.

One environment hosts every listed course and switches walls, doorways, obstacles
and trenches per episode; each episode reports its `course_id`, and evaluation
reports success per course. Mixed courses must share grid size, cell size, sensors,
clock and physics settings.

## Train and evaluate

SAC, TD3 and DDPG from Stable Baselines3, with one shared config so the only
differences between them are the ones the algorithm files spell out:

```
configs/algorithms/
  shared.yaml   replay, updates, network sizes, evaluation, budgets
  sac.yaml      entropy settings
  td3.yaml      policy delay, target smoothing, exploration noise
  ddpg.yaml     exploration noise
```

```bash
python scripts/train.py --env grid_plus --algorithm td3 --seed 0
python scripts/train.py --env grid_plus --algorithm sac --seed 0 \
    --total-timesteps 20000 --phase dev --set learning_starts=1000
python scripts/evaluate.py runs/dev/sac/grid_plus/seed_0/<time>                 # own course
python scripts/evaluate.py runs/dev/sac/grid_plus/seed_0/<time> --env grid_open # zero-shot
```

`--env` takes a course name, a name inside a sub-folder (`skills/S01_straight_open`)
or a path to a YAML file. `--set key=value` overrides any algorithm key (dotted keys
reach nested ones, e.g. `eval.episodes=5`) and is recorded in the run's metadata.
`--wandb-project` also logs to Weights & Biases, grouped by phase and task, with the
method as the job type and the algorithm as a tag.

Each run writes:

```
runs/<phase>/<algorithm>/<task>/seed_<n>/<time>/
  metadata.json        resolved configs, git commit, exact command, package versions
  course.yaml          copy of the course file as trained
  metrics/monitor.csv  one row per training episode (return, length, success, goal, end reason)
  metrics/eval.csv     periodic deterministic evaluation on fixed seeds
  checkpoints/         step_<n>_steps.zip and final.zip
  summary.json         status, steps, episodes to target success, final success, wall time
  eval/<time>/         stand-alone evaluations
runs/index.csv         one row per finished run
```

Evaluation episode *k* always uses seed `eval.seed + k`, so every algorithm and
method faces the same starts and goals.

## Running experiments

`configs/experiments/skills.yaml` lists every skill course, the algorithms, the seeds,
the step budget and the W&B project (`skill-library`). `scripts/launch.py` turns it into
runs, each a separate `scripts/train.py` process:

```bash
python scripts/launch.py wandb-setup                     # check login, create the project
python scripts/launch.py run S03_corner_left --algorithm sac --seed 0 --gpu 0
python scripts/launch.py suite --algorithm sac --gpus 0,1 --runs-per-gpu 3
python scripts/launch.py suite --algorithm all --gpus 0,1,2,3 --runs-per-gpu 2
python scripts/launch.py status                          # completed runs per task/algorithm
```

- `suite` keeps `--runs-per-gpu` runs on each listed GPU (`--gpus cpu` for none) and starts
  the next as a slot frees. The queue is seed-major: one seed of every task and algorithm
  finishes before the next seed starts.
- Runs `runs/index.csv` lists as completed are skipped, so the same command resumes an
  interrupted batch. `--rerun-completed` forces them.
- `--tasks`, `--seeds` narrow a batch; `--set key=value` adds an algorithm override;
  `--dry-run` prints the plan. Each run's output goes to `runs/_launch/<time>_.../<run>.log`,
  and `launch.json` beside it tracks every job.
- Ctrl-C asks every running job to save and stop (their summary says `interrupted`, and the
  next `suite` reruns them); a second Ctrl-C kills them.
- No internet on the GPU server: set `wandb.mode: offline` in the experiment file (or
  `--wandb-mode offline`), then `wandb sync runs/skills/**/wandb/offline-run-*` from a
  machine that has it.

### Train until learned

Instead of a fixed step count, `train.py --max-timesteps N` (or `adaptive:` on an
experiment task) trains in chunks of `--check-every` steps and runs a learning check
after each: `--check-episodes` deterministic episodes on every course of the evaluation
environment. The run stops at the first check where every course reaches
`--learned-threshold` (per-course overrides with `--course-threshold course=value`) once
past `--min-timesteps`, or at `--max-timesteps`. Each check is a row of
`metrics/checks.csv` and a checkpoint; `summary.json` records `learned_at` (the first
passing check) and `stop_reason`. `configs/experiments/generalist.yaml` uses this: 5M
steps minimum, checks every 1M, 15M maximum, every skill at 0.8.

### Resuming after a crash

Every `resume_every_steps` (shared.yaml, default 1M; adaptive runs also save at every
learning check) and whenever a run is interrupted or fails, the run saves
`<run>/resume/`: the model, its replay buffer and the trainer's bookkeeping (episode
count, evaluation schedule, learning-check results, curriculum stage). Continue with
`scripts/train.py --resume <run> [--device cuda]`, which uses the run's original
settings and folder, trims log rows written after the save, and continues the same W&B
run. Re-running the same `launch.py run`/`suite` command does this automatically for any
unfinished run (`--no-resume` starts afresh). The replay buffer is about 1.5 GB per run,
so keep that free per running job; the folder is deleted when the run completes. A run
that resumed has more than one `index.csv` row (e.g. `failed` then `completed`): use the
last one per `run_dir`. Don't edit a run's course or algorithm files before resuming it.

### Video

The `video` block in `configs/algorithms/shared.yaml` sets how often episodes are filmed:
one training episode in every `train_every_episodes`, the first `eval_episodes` episodes of
every `eval_every`-th evaluation, and `final_episodes` with the final policy. Each frame
shows the whole-arena overhead view and `walker/track_high`, a camera that follows
the ant from above wall height (`walker/track_top` is a zoomed top-down alternative), under a caption with the course,
episode, step and outcome. Files go to `<run>/videos/{train,eval}/` and, with W&B on, to the
run's media panel. Change it per batch with e.g. `--set video.train_every_episodes=100`, or
film a finished run with `scripts/evaluate.py <run> --video-episodes 5`. On a headless
server rendering needs `MUJOCO_GL=egl` (the launcher sets it).

## Hard courses: zero-shot evaluation

`configs/environments/hard/` holds the ten hard courses (H01–H10) plus a `_wp` copy of
each with `route_waypoints: true` (between any designed waypoints, the goal vector points
at the next cell of the route), to measure what waypoints add. All use
a 60 s limit and the skills' start noise. `scripts/zero_shot.py` evaluates without any
training on them:

    python scripts/zero_shot.py suite --dry-run      # what would run
    python scripts/zero_shot.py suite --jobs 24      # every method x algorithm x seed x course, on CPU

Methods: `library` (each skill scores its own action with its own critic, standardised by
that critic's range on the skill's own course; the best acts), `oracle` (a fixed rule
picks the skill the geometry around the ant calls for: gap → S10, narrow doorway → S06,
route turning left → S03, ...), `generalist_final` and `generalist_best` (the
generalist's best learning check). Libraries use the `current` skill runs with the same
algorithm and seed (see `CURRENT` in `training/package.py`). Each run writes
`runs/zero_shot/<method>/<algorithm>/<course>/seed_<n>/<time>/` with per-episode results,
a step-by-step `selection.csv` (chosen skill, every skill's score, position) for the
first 5 episodes and a video with the chosen skill in the caption, and adds a row to
`runs/index.csv` (phase `zero_shot`). Finished combinations are skipped on re-runs.
`--tag NAME` keeps a variant apart, e.g. `suite --methods library --switch-margin 1.0
--tag margin1` (the library only switches skill when the best beats the current one by one
standard deviation) is recorded as method `library-margin1`.

## Hard courses: training

`configs/experiments/hard.yaml` trains on hard courses with the same budget per method
(task names carry the method; pick a subset with `--tasks`):

- `scratch`: a fresh policy.
- `library_learner`: each step every frozen skill proposes its action, plus the learner's
  own; the model's own critic (trained on this task) scores them all and the best acts. A
  random candidate acts with probability `--select-epsilon` (0.1). The critic and learner
  train off-policy as usual (`training/library_training.py`).
- `library_select`: the same with skills only; the critic learns which skill to use.
- `generalist_ft`: `--init-from generalist_best` fine-tunes the generalist's best
  checkpoint (its network shape is kept, the replay buffer starts empty).

Works for SAC, TD3 and DDPG (`--algorithm`), with matched-seed skills by default
(`--library-seed`, `--library-algorithm` to change). Library runs also write
`metrics/selection.csv`: per training episode, the share of steps each skill (and the
learner) acted. Saved checkpoints are the plain algorithm, without the skills.

    python scripts/launch.py --experiment configs/experiments/hard.yaml suite --algorithm td3 \
        --tasks H01_wp__scratch,H01_wp__library_learner --gpus ... --runs-per-gpu ...

## Hard courses: longer runs and no waypoints

- `configs/experiments/hard_long.yaml` (phase `hard_long`): library + learner and
  library select on all ten waypoint courses, trained for as long as they improve. A
  20-episode learning check every 500k steps; the run stops past 1M steps when the best of
  the last 3 checks is not 0.05 above the best before them (`stop_reason: plateau`), at a
  perfect check, or at 5M (`--patience`, `--min-delta` in `train.py`).
- `configs/experiments/hard_nowp.yaml` (phase `hard_nowp`): all four methods on the ten
  courses as designed (no route waypoints), 1M steps.

## Follow-up: why fine-tuning collapses

- `configs/experiments/followup_ft.yaml` (phase `followup_ft`, experiments A and C):
  fine-tune the TD3 generalist's best checkpoint on H06/H03 with waypoints for 500k
  steps, plainly and with each cheap fix (replaying the skill courses, learning rate
  3e-5, `--freeze-layers 2`, `--actor-warmup-steps 100000`).
- `configs/experiments/followup_relearn.yaml` (phase `followup_relearn`, experiment B):
  relearn S01, S03 and S07 from a fresh network, the best and final generalist, and the
  collapsed fine-tuned network (`--init-from run:hard/H06_wp__generalist_ft`).
- `diagnostics_every_steps` writes `metrics/diagnostics.csv`: critic values and actor
  drift on fixed probe states (from the training course and the skill courses),
  dormant units, feature rank, losses. `retention_every_steps` writes
  `metrics/retention.csv`: success on each skill course, from step 0
  (`training/diagnostics.py`).
- A mixture can impose shared settings on its courses (`mixture.shared`, e.g. one
  `max_episode_seconds`), so 25 s skill courses can mix with a 60 s hard course.

## Sharing results

`python scripts/package_results.py` bundles every run under `runs/` into one
`results/skill_library_results_<date>.tar.gz` for people without access to the server:
merged tables (`tables/runs.csv`, `summary.csv`, `episodes.csv`, `evals.csv`,
`checks.csv`), each run's metadata, summary, course and raw metrics, its
`checkpoints/final.zip`, its final-evaluation videos and its last training video, plus
`configs/` and `docs/`. A README inside explains the tables. `--dry-run` lists the runs
and sizes first; `--no-checkpoints`, `--no-videos`, `--train-videos N` and
`--phases skills,generalist` trim it. Runs are flagged `latest` (newest completed
repeat) and `current` (a course version the library uses; the list is `CURRENT` in
`training/package.py`).

## Tests

```bash
pytest
```

## Provenance

Copied from the goal-grid sub-project of the `self-guided-learning` repository
(`dm_control/`, commit 3c632e1 (2026-10-26)) and trimmed to the grid environment only: the
corridor and legacy `custom` backends, their configs and tests were removed, and
the package was renamed from `dm_control_experiments` to `goal_grid_env`. The trainer
(`goal_grid_env/training/`) is new and uses stock Stable Baselines3; none of the
research repository's refinement code is included.
