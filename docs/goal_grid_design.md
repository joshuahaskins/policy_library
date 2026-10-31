> Design notes carried over from the original research project. Sections on
> training, evaluation and launch scripts refer to tooling that is not part of
> this repository; the environment sections apply as written.

# Goal-grid design notes

Why the goal-grid environment is built the way it is: the arena, the two
courses, the observation, the reward, and the settings that matter for the
anchor comparison. For installing and running the experiments, see the
[main README](../README.md).

The experiments use two courses: `grid_plus` (easy; the source policy is
trained here) and `grid_corner` (hard; the comparison runs here).

![The plus arena](plus_arena.png)

A training snapshot: corners sealed, the ant at the centre with its lidar ring
(red where a ray strikes a wall), and the green pad marking this episode's
goal in the right-hand arm.

## Why this exists

An earlier version of these experiments used a 27 m corridor course and
plateaued around 60% success over the trailing 20 episodes. The diagnosis
pointed at one specific cause: at
`gamma = 0.99` the effective horizon is ~100 control steps, while the 27 m
course takes several hundred. A success at the finish line discounts to
`0.99^600 = 0.0024` at the start state, which is indistinguishable from zero
to the critic.

The goal grid attacks this horizon problem from the geometry side.
Spawning in the centre of a plus and putting goals at the arm ends makes the
goal reachable in a fraction of the steps, so it lands inside the critic's
horizon without changing gamma or inventing a shaping potential.

That is the actual mechanism. Goal-conditioning by itself does not make the
problem easier — four goals is four tasks where there was one. **The arm
length is the lever**, and it must be chosen deliberately rather than
inherited (see Design decisions and limits).

## Arena

A 3×3 grid of cells with configurable wall segments between them. The plus is
not a distinct arena; it is the wall configuration with all four corner cells
sealed off.

```
  grid_plus                      grid_corner (goal UR; this episode
                                 the U-UR wall is open)

    ####+-----+####                ####+-----+-----+
    ####|  U  |####                ####|  U     UR |
    +---+     +---+                +---+     +-----+
    |  L    C    R |                |  L    C    R |
    +---+     +---+                +---+     +---+
    ####|  D  |####                ####|  D  |####
    ####+-----+####                ####+-----+####
```

Cells are indexed `(i, j)` with `i` along world +x and `j` along world +y,
each in `{-1, 0, +1}`. The ant always spawns in the centre cell `(0, 0)`.
Cell centres sit at `(i * cell_pitch, j * cell_pitch)`.

Building the grid as the primitive rather than building a plus is the whole
point: the hard course and its corner goals are then configuration rather
than a second arena implementation.

### Wall presets

| preset | course | description |
| --- | --- | --- |
| `plus` | `grid_plus` | four corner cells sealed; cardinal goals only. The easy course. |
| `corner` | `grid_corner` | plus walls, goal in a corner, and **one** of the two walls sealing *that* corner opened at random each episode. The hard course. |

### `corner` — the hard course

Each corner cell is sealed by exactly two segments, one from each
neighbouring arm. `corner` removes one of them at random and leaves
everything else as the plus, so:

* there is always **exactly one** route in, and it is always two legs long
* which way round it goes changes every episode
* the other three corners stay sealed, so the goal is never ambiguous
* it is solvable by construction — no rejection sampling needed

The point is that route length is held constant while the route itself
varies. The ant cannot memorise "up then right"; it has to read its lidar to
find which side is open. There is a test asserting the ray towards the open
arm reads farther than the ray towards the sealed one, because if the opening
were not visible the task would be unsolvable rather than merely hard.

### Fixing the task

`--fixed-goal` (or `grid.fixed_goal` in a course config) pins every episode to
one goal instead of drawing from `goal_set`:

```bash
python3 scripts/train_sac.py --config goal_grid/configs/train_config.yaml \
  --difficulty grid_corner --fixed-goal up_right
```

Accepts a direction name (`up_right`, `down_left`, `right`, ...) or an `i,j`
pair. Names resolve against the grid's outer ring, so `up_right` is `(1, 1)`
on a 3×3 and `(2, 2)` on a 5×5 — the same task at a different scale rather
than a stale index.

**The goal stops moving; the gap does not.** That is the point. A fixed goal
makes the experiment nameable and repeatable — "the up-right task" means one
thing across the paper — while the wall opening still varies episode to
episode, so the policy has to read its lidar rather than replay a route.
Freezing both would turn it into a memorisation problem.

Pinning *replaces* the candidate list rather than filtering it, so everything
downstream needs no special case: the stratified evaluation is trivially
balanced, and the per-direction report shows a single row with
`direction_spread` of 0.

A cardinal goal under `walls: corner` is refused rather than run. It is
already reachable in the plus, so it would open no wall and every episode
would be an easy-course episode wearing a hard-course name.

The task identity is written into each run's `metadata.json`
(`grid_walls`, `goal_set`, `fixed_goal`, `goal_encoding`, `cell_size`,
`goal_radius`, `shaping_weight`), so a checkpoint can always be traced back
to the task it was trained on.

`grid_corner` sets `goal_set: diagonal` deliberately. A cardinal goal is
already reachable in the plus, so it would open no wall and quietly drop an
easy-course episode into a hard-course run.

### Why not random walls

The code also supports an `open` preset (no interior walls) and a `random`
preset (each wall present with some probability). Neither was used. Random
walls vary difficulty as well as route: some layouts are a straight walk,
others are a maze, so a good score might just mean easy draws. They also need
a reachability check with resampling, because a layout that seals the goal off
is unwinnable and would be recorded as a policy failure. `corner` avoids both
by construction.

## Goals

Goal cells are the eight non-centre cells. `grid_plus` uses the four
cardinals; `grid_corner` uses only the four diagonals.

| goal | cell | reachable in `plus` |
| --- | --- | --- |
| Right | `(+1, 0)` | yes |
| Up | `(0, +1)` | yes |
| Left | `(-1, 0)` | yes |
| Down | `(0, -1)` | yes |
| Up-Right | `(+1, +1)` | no — corner sealed |
| Up-Left | `(-1, +1)` | no |
| Down-Left | `(-1, -1)` | no |
| Down-Right | `(+1, -1)` | no |

The cell index *is* the goal encoding in the `absolute` mode below, which
extends to a 5×5 grid without a new representation.

## Observation contract

The goal vector is appended to the existing task observation slice — the same
mechanism that already carries the normalized ray distances, via
`task.get_policy_observation(physics)`. No new plumbing in the flatten
wrapper.

The goal adds two numbers, so the observation is 171-dimensional against the
corridor's 169. Corridor checkpoints cannot be loaded here; the source policy
is trained from scratch on `grid_plus`.

Two encodings are available, selected by `goal_encoding`. Both courses use
`egocentric`.

### `absolute`

The goal cell's coordinates, identical on every step of the episode:
`(+1, 0)` for Right, `(-1, +1)` for Up-Left, and so on.

Clean as an experimental object — unambiguously "which task", with no
directional hint leaking into the observation. Also the harder case: under
sparse reward the policy must discover four behaviours where it previously
discovered one, with no per-step signal telling it which way the goal is.

### `egocentric`

`(goal_position - ant_position)`, rotated into the ant's heading frame and
renormalized to the unit disc, recomputed every step.

Gives a usable directional signal on every step — "bear left, closing" rather
than "this is task 2" — which is the standard formulation for goal-conditioned
locomotion and much the more likely of the two to learn under sparse reward.
It also degrades gracefully when walls move, since it always points at the
goal regardless of the route.

The heading rotation is not optional. In world frame the policy would have to
combine the goal direction with its own yaw, which is elsewhere in the
observation vector; in body frame the vector is directly actionable.

## Reward and termination

Sparse binary, matching the corridor experiments so the anchor comparison
carries over: `1.0` on entering the goal cell, `0.0` everywhere else.

| event | terminates | reward |
| --- | --- | --- |
| ant enters the goal cell | yes | `1.0` |
| ant enters a non-goal outer cell | no | `0.0` |
| ant falls (`fall_height`) | yes | `0.0` |
| step limit reached | truncates | `0.0` |

Wall contact does *not* terminate. In the corridor arena obstacle contact is
a failure; here walls are the arena's boundaries and brushing one while
turning a corner is normal. Reusing the corridor's rule unchanged would end
most episodes at the first corner, so `obstacle_geom_names` is empty.

### The dense reward is replaced, not inherited

`RunThroughCorridor.get_reward` rewards `subtree_linvel[0]` — velocity along
world **+x**. In a corridor that means "towards the finish". In a plus it is
correct only for the Right goal, rewards running *away* from the Left goal,
and is identically zero for Up and Down.

`--reward-mode dense` here is therefore speed along the unit vector *to the
goal*, keeping the same `tolerance()` band and `target_velocity` so the
magnitudes stay comparable with the corridor. Direction-agnostic by
construction; there is a test asserting all four cardinals score identically
at target velocity, and another asserting the old +x behaviour would fail.

**But dense alone is exploitable, and this is inherited from the corridor.**
`tolerance()` floors negative velocity at zero:

```
v = -2.0  ->  0.000        v = +2.0  ->  0.667
```

So a zero-mean oscillation is paid on every forward half-cycle and charged
nothing on the backward half. Measured over 400 steps with the goal 5 m away:

| behaviour | net displacement | velocity return |
| --- | --- | --- |
| rock in place | 0.00 m | **107.1** |
| walk 4 m | 4.00 m | 53.5 |

Rocking scores twice what walking scores. It presents as an ant that leans
towards the goal and never moves its feet. The corridor has the same hole --
the ant escaped it there, but the grid gives it less pressure to, the journey
being shorter and unfunnelled. **Use shaping alongside dense, or instead of
it**; the shaping term below actively penalizes rocking.

### Potential-based shaping (optional, off by default)

`grid.shaping_weight` (or `--shaping-weight`) adds

```
F(s, s') = weight * (gamma * phi(s') - phi(s)),   phi = max(0, 1 - d / d_0)
```

Being
potential-based it is *policy-invariant* (Ng, Harada & Russell 1999): it
provably cannot change which policy is optimal, so it can be layered on the
sparse reward without compromising the anchor comparison. What it buys is
locality — progress is paid for as it happens rather than only at a goal
several hundred discounted steps away.

where `d` is the distance to the goal and `d_0` is this episode's starting
distance, so a diagonal goal and a cardinal one are on the same scale.

**The potential must be non-negative, and this is not a detail.** With
`gamma < 1` the sum does not telescope cleanly:

```
sum F = (gamma - 1) * sum(phi) + gamma*phi_end - phi_start
```

The first term scales with episode length. A potential that is negative
anywhere makes it *positive* there -- a survival bonus of about `(1 - gamma)`
per step for merely existing, which over 1000 steps is +10 against a goal
reward of 1.0. The first version of this shipped with `phi = -d/d_0` and
scored standing still at +9.99 against +4.19 for reaching the goal. Clamping
at zero also covers the far corners, where `1 - d/d_0` would go negative
because the walker is farther out than it spawned.

Measured totals, sparse reward included, goal 5 m away:

| behaviour | total |
| --- | --- |
| stand still, 1000 steps | 0.00 |
| rock in place, 1000 steps | **-0.25** |
| run away and loiter | 0.00 |
| walk to goal in 400 steps | +0.20 |
| walk to goal in 150 steps | **+1.20** |

Reaching the goal wins, reaching it sooner wins more, and both standing still
and rocking are non-profitable.

**It changes the reachable return, so `critic_target_max: 1.1` must be
recomputed before an anchored arm uses it.** Do not enable both naively.

## Training the source policy

Commands for every step are in the [main README](../README.md). One part
needs explaining here: **the source model on `grid_plus` needs two overrides**:

```bash
python3 scripts/train_sac.py --config goal_grid/configs/train_config.yaml \
  --difficulty grid_plus --reward-mode dense --ent-coef auto
```

Without them the ant stands still, and that is not a bug. Under sparse reward
the signal is 0 everywhere until a success that random exploration never
finds — measured at ~1.5 m of drift per episode against a 4 m goal — and
`ent_coef: 1e-4` collapses the policy to deterministic before it has any
reason to prefer one action over another. Standing still is optimal with
respect to a reward it has never seen be nonzero.

### The Bellman-target floor

`--critic-target-max 1.1` clamps the target to `[0, 1.1]`. The ceiling is the
justified half: the sparse return really is one terminal `1.0`, and without a
ceiling stalling until truncation (which bootstraps) beats reaching the goal
(which pays exactly `1.0`).

The floor at `0` came along with it and is not justified, because the clamp is
applied to the *target*, not the return:

```
r + gamma * (min Q' - ent_coef * log_prob)
```

Under sparse reward `r` is 0 almost everywhere, so that entropy subtraction
pushes honest small positive values just below zero. Everything below it
trains toward exactly `0`, and states with genuinely different values collapse
onto the same number — a critic that is flat across the whole far field, which
is precisely where the actor needs a gradient to learn to approach a goal it
cannot yet reach.

The bias only ever pushes up, so it accumulates, and it feeds itself: the
lower the critic drifts, the more of its targets fall below the subtraction.
Measured on `grid_corner`, the un-anchored critic settles at `0.02` against a
source whose measured return is `0.13` — a sevenfold underestimate. The
anchored arm reads `0.13`, because the anchor drags it back; the same
underestimate seen from the other side.

`--critic-target-min none` keeps the ceiling and removes the floor.
`refinement/critic_target_clipped_low_fraction` and `..._high_fraction` report
the two ends separately — the combined
`refinement/critic_target_clipped_fraction` read 0.75–1.0 and was taken for a
runaway bootstrap when every one of those was a floored near-zero.

The default floor stays at `0.0`. Removing it is an experimental variable,
not a bug fix to apply silently.

### Course flags

Courses are `grid_plus` and `grid_corner`, selected with `--difficulty`.
Everything in a course's `grid:` section also has a flag: `--cell-size`,
`--grid-walls`, `--goal-set`, `--goal-encoding`, `--goal-radius`,
`--grid-size`, plus `--fixed-goal`. The overhead camera is `grid_overhead`.

## Validating a policy

```bash
python3 scripts/evaluate_sac.py --config goal_grid/configs/eval_config.yaml \
  --model-path runs/sac_goal_grid_grid_plus_ant/<run_id>/checkpoints/model.zip
```

**Goals are stratified, not sampled.** With 100 episodes over four
directions each gets exactly 25. Episode order is still shuffled and
everything else stays random; the only thing fixed is the count per
direction. `--no-balance-goals` restores independent sampling.

This matters because sampling gives a multinomial spread: over 100 episodes,
one direction landing 18 times and another 32 is entirely ordinary, and a
success rate computed from 18 episodes is not comparable with one from 32.
When the episode count is not a multiple of the goal count the remainder is
dealt to a random subset, so no direction gets the spare episode every run.

The report breaks results down per direction:

```
  direction       n  success    rate  mean ret  mean len
  down           25       19   76.0%     0.760     412.3
  left           25       21   84.0%     0.840     388.1
  right          25       23   92.0%     0.920     351.7
  up             25       18   72.0%     0.720     430.5
  spread (best - worst): 20.0%
```

**`direction_spread` is the number to read.** An aggregate success rate
cannot tell a uniformly mediocre policy apart from one that solves half the
directions and fails the rest -- both average to 50%. A spread near zero says
the policy generalizes across goals; a large spread says it has learned
something narrower.

The specific failure to watch for is a policy that learned "walk forward"
rather than "walk to the goal": spawn yaw is fixed at 0, so forward is world
+x, and such a policy scores high on `right` and near zero elsewhere. That
would show up as a spread approaching 100% with `right` on top.

The same breakdown is written to `evaluation.json` under
`summary.by_direction`, and each episode row in `evaluation_episodes.csv`
carries `goal`, `goal_i`, `goal_j` and `goal_distance` for slicing after the
fact.

## Files

| path | what |
| --- | --- |
| `src/dm_control_experiments/environments/goal_grid_geometry.py` | cell indices, wall presets, reachability, goal encoding -- pure functions, no MuJoCo |
| `src/dm_control_experiments/environments/goal_grid.py` | `GoalGridArena`, `GoalGridTask`, environment factory |
| `goal_grid/configs/environments/grid_plus.yaml`, `grid_corner.yaml` | the two courses |
| `goal_grid/configs/train_config.yaml`, `eval_config.yaml` | training and evaluation defaults |
| `tests/test_goal_grid.py`, `tests/test_goal_evaluation.py` | environment and evaluation tests |

Course configs here are found automatically: `load_course_config` searches
`configs/environments/` first and `goal_grid/configs/environments/` second.

## Relationship to the corridor version

The grid task builds on dm_control's corridor task class, and the algorithm
code is shared unchanged: `RefinementSAC`, the anchored critic term, the
residual actor, the target clamp, the MC value reference, the three-phase
protocol and its episode gates, and all the launch and evaluation scripts.
Keeping one copy of the algorithm is deliberate: two copies of the anchor term
would drift apart and make results non-comparable.

## Design decisions and limits

**Cell size is 5 m**, giving a 5 m spawn-to-goal-centre distance and, with
`goal_radius: 1.0`, a 4 m journey. At a 0.025 s control step, `gamma = 0.99`
buys roughly 100 control steps (about 2.5 s of simulated time) before the
discount flattens, and the goal has to sit comfortably inside that. A larger
cell would bring back the corridor's horizon problem; if `cell_size` grows,
`ray_length: 5.0` should grow with it.

**Entering the wrong arm does not end the episode.** Nothing happens on
entering a non-goal cell, so a lost ant can recover.

**Walls are 0.12 m thick and cells are rooms, not junctions.** A 5 m centre
cell is wide enough for the ant to turn around in. If cells shrink, the turn
itself starts to cost something.

**No hindsight relabelling (HER).** Goal-conditioning plus sparse reward is
HER's home ground. Plain SAC is a deliberate choice, so that the anchored
critic term is the only thing that varies between arms.
