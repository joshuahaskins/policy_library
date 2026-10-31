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
pip install -e ".[test]"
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

## Tests

```bash
pytest
```

## Provenance

Copied from the goal-grid sub-project of the `self-guided-learning` repository
(`dm_control/`, commit 3c632e1 (2026-10-26)) and trimmed to the grid environment only: the
corridor and legacy `custom` backends, their configs and tests were removed, and
the package was renamed from `dm_control_experiments` to `goal_grid_env`. No training code is included.
