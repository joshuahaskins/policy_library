"""Goal-conditioned grid arena and task (the goal_grid sub-project).

See ``goal_grid/README.md`` for the design and the reasoning. In short: the
walker spawns in the centre of a grid of cells, a goal cell is drawn each
episode, and the goal is appended to the policy's observation. The plus shape
is the wall preset that seals every cell off the centre row and column.

The task subclasses ``MetricRunThroughCorridor`` deliberately. Everything that
is not about goals -- the lidar ring, fall termination, the episode metrics,
the run/metadata plumbing -- is identical to the corridor experiments, which
is what keeps results from the two sub-projects comparable. Only the
goal-specific behaviour is overridden.
"""

from __future__ import annotations

import warnings
from collections import deque

import numpy as np

from dm_control import composer
from dm_control.locomotion.walkers import ant

from . import camera, goal_grid_geometry as geometry
from .base_task import MetricRunThroughCorridor
from .embodiments import make_humanoid_walker


WALL_THICKNESS = 0.12
FLOOR_RGBA = (0.34, 0.34, 0.36, 1.0)
WALL_RGBA = (0.18, 0.24, 0.28, 1.0)
GOAL_RGBA = (0.15, 0.8, 0.25, 0.55)
# Disabled walls are moved out of the way rather than merely made
# non-colliding, because the lidar rectangles and the rendered scene must
# agree with the physics. See GoalGridArena.apply_walls.
HIDDEN_RGBA = (0.0, 0.0, 0.0, 0.0)


class GoalGridArena(composer.Arena):
    """A grid of square cells with individually switchable interior walls.

    Every possible interior wall exists in the MJCF from the start and is
    switched on or off per episode. Building the geometry once and toggling it
    is what makes ``walls: random`` possible at all -- composer compiles the
    model once per environment, so a layout that needs new geoms would need a
    new environment.
    """

    def _build(self, config):
        super()._build(name="goal_grid")
        self._config = config
        self._cell_size = float(config.cell_size)
        self._grid_size = int(config.grid_size)
        self._half = geometry.half_extent(self._grid_size)
        self._extent = self._grid_size * self._cell_size / 2.0

        self._closed_segments = frozenset()
        self._goal_cell = (self._half, 0)
        self._segment_geoms = {}

        self._mjcf_root.asset.add(
            "texture",
            type="skybox",
            name="skybox",
            builtin="gradient",
            rgb1=[0.35, 0.55, 0.8],
            rgb2=[0.05, 0.05, 0.08],
            width=512,
            height=512,
        )

        self._floor = self._mjcf_root.worldbody.add(
            "geom",
            name="floor",
            type="box",
            pos=[0.0, 0.0, -0.05],
            size=[self._extent, self._extent, 0.05],
            rgba=list(FLOOR_RGBA),
            friction=[1.0, 0.005, 0.0001],
        )

        self._build_boundary_walls()
        self._build_interior_walls()
        self._build_goal_marker()

        # The offscreen framebuffer must be sized before first render or a
        # 1080p snapshot raises mid-training rather than downscaling.
        self._mjcf_root.visual.__getattr__("global").offwidth = 1920
        self._mjcf_root.visual.__getattr__("global").offheight = 1080

        self._mjcf_root.worldbody.add(
            "light",
            name="grid_light",
            pos=[0.0, 0.0, 3.0 * self._extent],
            dir=[0.0, 0.0, -1.0],
            directional=True,
        )
        self._mjcf_root.worldbody.add(
            "camera",
            name="grid_overhead",
            pos=[
                0.0,
                0.0,
                camera.overhead_height(
                    x_extent=2.0 * self._extent,
                    y_extent=2.0 * self._extent,
                ),
            ],
            xyaxes=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            fovy=camera.OVERHEAD_FOVY,
        )

    # -- construction ---------------------------------------------------

    def _wall_size(self, horizontal: bool):
        half_length = self._cell_size / 2.0
        half_thickness = WALL_THICKNESS / 2.0
        half_height = float(self._config.wall_height) / 2.0

        if horizontal:
            return [half_length, half_thickness, half_height]

        return [half_thickness, half_length, half_height]

    def _build_boundary_walls(self):
        """The outer perimeter, always solid.

        Without it the walker simply walks off the floor and the fall
        termination fires, which reads as a policy failure rather than as the
        arena having no edge.
        """
        span = self._extent + WALL_THICKNESS / 2.0
        half_height = float(self._config.wall_height) / 2.0
        self._boundary_rectangles = []

        for name, pos, size in (
            (
                "boundary_north",
                [0.0, span, half_height],
                [span, WALL_THICKNESS / 2.0, half_height],
            ),
            (
                "boundary_south",
                [0.0, -span, half_height],
                [span, WALL_THICKNESS / 2.0, half_height],
            ),
            (
                "boundary_east",
                [span, 0.0, half_height],
                [WALL_THICKNESS / 2.0, span, half_height],
            ),
            (
                "boundary_west",
                [-span, 0.0, half_height],
                [WALL_THICKNESS / 2.0, span, half_height],
            ),
        ):
            self._mjcf_root.worldbody.add(
                "geom",
                name=name,
                type="box",
                pos=pos,
                size=size,
                rgba=list(WALL_RGBA),
            )
            self._boundary_rectangles.append(
                (
                    pos[0] - size[0],
                    pos[0] + size[0],
                    pos[1] - size[1],
                    pos[1] + size[1],
                )
            )

    def _build_interior_walls(self):
        for segment in geometry.all_segments(self._grid_size):
            (ax, ay), (bx, by) = segment
            horizontal = ax == bx
            centre = [
                (ax + bx) * self._cell_size / 2.0,
                (ay + by) * self._cell_size / 2.0,
            ]
            size = self._wall_size(horizontal)
            name = f"wall_{ax}_{ay}__{bx}_{by}".replace("-", "n")

            self._segment_geoms[segment] = self._mjcf_root.worldbody.add(
                "geom",
                name=name,
                type="box",
                pos=[centre[0], centre[1], float(self._config.wall_height) / 2.0],
                size=size,
                rgba=list(WALL_RGBA),
            )

    def _build_goal_marker(self):
        """A visual-only pad on the goal cell, moved each episode.

        contype/conaffinity are zero: it is a rendering aid so a human can see
        what the episode asked for, and it must never touch the physics or the
        lidar.
        """
        self._goal_marker = self._mjcf_root.worldbody.add(
            "geom",
            name="goal_marker",
            type="cylinder",
            pos=[self._half * self._cell_size, 0.0, 0.01],
            size=[float(self._config.goal_radius), 0.01],
            rgba=list(GOAL_RGBA),
            contype=0,
            conaffinity=0,
        )

    # -- per-episode state ----------------------------------------------

    def apply_walls(self, physics, closed_segments):
        """Switch interior walls on or off for this episode.

        A disabled wall is made non-colliding *and* sunk below the floor.
        Clearing contype alone would leave a wall the walker walks through but
        the renderer still draws, and the two must not disagree in a video
        someone is using to diagnose behaviour.
        """
        self._closed_segments = frozenset(closed_segments)
        height = float(self._config.wall_height)

        for segment, geom in self._segment_geoms.items():
            active = segment in self._closed_segments
            bound = physics.bind(geom)
            bound.contype = 1 if active else 0
            bound.conaffinity = 1 if active else 0
            bound.rgba = list(WALL_RGBA if active else HIDDEN_RGBA)
            position = np.array(bound.pos, dtype=np.float64)
            position[2] = height / 2.0 if active else -10.0 * height
            bound.pos = position

    def apply_goal(self, physics, goal_cell):
        self._goal_cell = tuple(goal_cell)
        centre = geometry.cell_centre(self._goal_cell, self._cell_size)
        bound = physics.bind(self._goal_marker)
        bound.pos = np.array([centre[0], centre[1], 0.01], dtype=np.float64)

    # -- interface consumed by MetricRunThroughCorridor -------------------

    @property
    def goal_cell(self):
        return self._goal_cell

    @property
    def goal_position(self) -> np.ndarray:
        return geometry.cell_centre(self._goal_cell, self._cell_size)

    @property
    def cell_size(self) -> float:
        return self._cell_size

    @property
    def grid_size(self) -> int:
        return self._grid_size

    @property
    def ground_geoms(self):
        return (self._floor,)

    @property
    def wall_rectangles(self):
        """Footprints the lidar can strike: the perimeter plus live walls.

        Disabled walls are excluded, so the rays report the layout the walker
        can actually feel. A ray that stopped at a wall the walker walks
        through would be a lie in the observation vector.
        """
        rectangles = list(self._boundary_rectangles)
        half_length = self._cell_size / 2.0
        half_thickness = WALL_THICKNESS / 2.0

        for segment in self._closed_segments:
            (ax, ay), (bx, by) = segment
            horizontal = ax == bx
            cx = (ax + bx) * self._cell_size / 2.0
            cy = (ay + by) * self._cell_size / 2.0
            dx = half_length if horizontal else half_thickness
            dy = half_thickness if horizontal else half_length
            rectangles.append((cx - dx, cx + dx, cy - dy, cy + dy))

        return tuple(rectangles)

    @property
    def obstacle_geom_names(self):
        """Empty on purpose.

        In the corridor arena, touching an obstacle is a failure that ends the
        episode. Here walls are the arena's structure, and brushing one while
        rounding a corner is ordinary driving -- inheriting that rule would
        end most episodes at the first turn.
        """
        return frozenset()

    @property
    def path_length(self) -> float:
        return float(np.linalg.norm(self.goal_position))

    def path_progress(self, xy_position) -> float:
        """Distance closed towards the goal, for the completion metric.

        Straight-line, not route distance: with walls that move per episode
        there is no single route to measure against, and this is a progress
        readout rather than anything the policy optimizes.
        """
        start_distance = self.path_length
        remaining = float(
            np.linalg.norm(
                self.goal_position - np.asarray(xy_position, dtype=np.float64)
            )
        )

        return float(np.clip(start_distance - remaining, 0.0, start_distance))

    def is_at_target_position(self, xy_position) -> bool:
        distance = float(
            np.linalg.norm(
                self.goal_position - np.asarray(xy_position, dtype=np.float64)
            )
        )

        return distance <= float(self._config.goal_radius)

    def regenerate(self, random_state):
        del random_state


class GoalGridTask(MetricRunThroughCorridor):
    """Goal-conditioned locomotion on the grid.

    Overrides only what goals change. Reward, discount, fall termination, the
    lidar ring and the metric plumbing are inherited unchanged from the
    corridor task, which is the point: the anchored critic term sees the same
    shape of problem in both sub-projects.
    """

    def __init__(self, *args, config, **kwargs):
        super().__init__(*args, config=config, **kwargs)

        # Rays plus the two goal numbers. The wrapper reads this to size the
        # observation space, so it must match get_policy_observation exactly.
        self.policy_observation_size = int(config.ray_count) + 2
        self._goal_cell = (geometry.half_extent(int(config.grid_size)), 0)
        self._goal_candidates = self._resolve_goal_candidates(config)
        self._warned_about_wall_sampling = False
        self._previous_potential = None
        self._initial_goal_distance = 1.0
        self._goal_schedule = deque()

    @staticmethod
    def _resolve_goal_candidates(config):
        """Either the whole goal set, or the one pinned goal.

        Pinning replaces the candidate list rather than filtering it, so
        everything downstream -- goal sampling, the evaluation stratifier, the
        per-direction report -- keeps working with no special case: the set
        simply has one member.
        """
        grid_size = int(config.grid_size)

        if config.fixed_goal is None:
            return geometry.goal_cells(config.goal_set, grid_size)

        cell = geometry.parse_goal_cell(config.fixed_goal, grid_size)

        # A corner course with a cardinal goal opens no wall, which would be
        # an easy-course episode wearing a hard-course name. Better to refuse
        # than to run a thousand of them.
        if config.grid_walls == "corner" and not geometry.is_corner(
            cell, grid_size
        ):
            raise ValueError(
                f"fixed_goal {config.fixed_goal!r} resolves to {cell}, which "
                "is not a corner. Under walls 'corner' a non-corner goal is "
                "already reachable and opens no wall, making every episode "
                "an easy-course episode. Use a corner, or walls 'plus'."
            )

        return (cell,)

    # -- episode setup ---------------------------------------------------

    def initialize_episode(self, physics, random_state):
        self._goal_cell = self._sample_goal(random_state)
        self._apply_wall_layout(physics, random_state)
        self._arena.apply_goal(physics, self._goal_cell)

        super().initialize_episode(physics, random_state)

        # Normalize the potential by this episode's own starting distance, so
        # a diagonal goal and a cardinal one are on the same scale. Set after
        # super(), which is what places the walker.
        self._initial_goal_distance = float(
            np.linalg.norm(
                self._arena.goal_position - self._current_position[:2]
            )
        )
        self._previous_potential = None

    def set_goal_schedule(self, cells):
        """Force the goal for the next N episodes, in order.

        Used by evaluation to stratify goals rather than sample them, so a
        per-direction success rate is computed from equal sample sizes. Pass
        None or an empty sequence to go back to sampling.
        """
        self._goal_schedule = deque(tuple(cell) for cell in (cells or ()))

    @property
    def goal_schedule_remaining(self) -> int:
        return len(self._goal_schedule)

    def _sample_goal(self, random_state):
        if self._goal_schedule:
            return self._goal_schedule.popleft()

        index = int(random_state.randint(len(self._goal_candidates)))

        return self._goal_candidates[index]

    def _apply_wall_layout(self, physics, random_state):
        preset = self._config.grid_walls

        if preset == "corner":
            # One random route into the goal corner; everything else stays
            # sealed. Always solvable by construction, so no rejection loop.
            closed = geometry.sample_corner_route(
                random_state,
                int(self._config.grid_size),
                self._goal_cell,
            )
        elif preset == "random":
            closed, exhausted = geometry.sample_closed(
                random_state,
                int(self._config.grid_size),
                float(self._config.wall_probability),
                self._goal_cell,
            )

            if exhausted and not self._warned_about_wall_sampling:
                self._warned_about_wall_sampling = True
                warnings.warn(
                    "goal_grid: could not sample a wall layout leaving the "
                    "goal reachable; falling back to no interior walls. "
                    "Lower wall_probability.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            closed = geometry.closed_segments(
                preset,
                int(self._config.grid_size),
            )

            if self._goal_cell not in geometry.reachable_cells(
                closed, int(self._config.grid_size)
            ):
                raise ValueError(
                    f"Goal cell {self._goal_cell} is unreachable under wall "
                    f"preset {preset!r}. A 'plus' arena cannot reach its "
                    "corners: use goal_set 'cardinal', or walls 'open'."
                )

        self._arena.apply_walls(physics, closed)

    # -- goal-specific behaviour -----------------------------------------

    def get_reward(self, physics):
        """Goal-aware reward. The corridor's dense term is unusable here.

        ``RunThroughCorridor.get_reward`` rewards ``subtree_linvel[0]`` --
        velocity along world +x. In a corridor that is 'towards the finish';
        in a plus it is correct only for the Right goal, rewards running
        *away* from the Left goal, and is identically zero for Up and Down.
        So the dense branch is replaced rather than inherited.

        Sparse is unchanged from the corridor: 1.0 on reaching the goal.
        Shaping, when enabled, is added on top of either.
        """
        if self._config.reward_mode == "sparse":
            reward = 1.0 if self._success else 0.0
        else:
            reward = self._goal_velocity_reward(physics)

            if self._success:
                reward += self._finish_bonus

        return reward + self._shaping_term()

    def _goal_velocity_reward(self, physics) -> float:
        """Speed along the direction to the goal, shaped like the corridor's.

        Identical to ``RunThroughCorridor``'s tolerance() band and
        ``target_velocity``, with the projection axis being the unit vector to
        the goal rather than a hard-coded +x. Direction-agnostic by
        construction, so all four (or eight) goals are treated alike.
        """
        from dm_control.utils import rewards

        velocity = np.asarray(
            physics.bind(self._walker.root_body).subtree_linvel[:2],
            dtype=np.float64,
        )
        offset = self._arena.goal_position - self._current_position[:2]
        distance = float(np.linalg.norm(offset))

        if distance < 1e-6:
            return 1.0

        towards_goal = float(np.dot(velocity, offset / distance))
        target = float(self._config.target_velocity)

        return float(
            rewards.tolerance(
                towards_goal,
                (target, target),
                margin=target,
                sigmoid="linear",
                value_at_margin=0.0,
            )
        )

    def _shaping_term(self) -> float:
        """Potential-based shaping: gamma * phi(s') - phi(s), phi = max(0, 1 - d / d_0).

        Potential-based means policy-invariant (Ng, Harada & Russell 1999):
        the optimal policy is provably unchanged, so this can be layered on
        the sparse reward without compromising the comparison the project is
        about. What it buys is locality -- progress is paid for as it happens
        rather than only at a goal several hundred discounted steps away.

        Returns 0.0 when disabled, and on the first step of an episode, where
        there is no previous state to difference against.
        """
        weight = float(self._config.shaping_weight)

        if weight == 0.0:
            return 0.0

        previous, current = self._previous_potential, self._potential()
        self._previous_potential = current

        if previous is None:
            return 0.0

        return weight * (
            float(self._config.shaping_gamma) * current - previous
        )

    def _potential(self) -> float:
        """phi = 1 - d/d_0: zero at the spawn, one at the goal, never negative.

        The sign is load-bearing, and getting it wrong is not subtle. With
        gamma < 1 the sum of F does not telescope cleanly:

            sum F = (gamma - 1) * sum(phi) + gamma*phi_end - phi_start

        The first term is the discounting artefact, and it scales with episode
        length. A potential that is negative everywhere (phi = -d/d_0) makes it
        POSITIVE -- a survival bonus of about (1 - gamma) per step for merely
        existing. Over a 1000-step episode that is +10 against a goal reward
        of 1.0, so standing still outscores winning by a factor of two. That
        is the same 'stalling beats winning' pathology the Bellman clamp
        exists to prevent, reintroduced through the shaping term.

        Keeping phi non-negative flips that artefact into a time penalty:
        lingering costs, and reaching the goal sooner costs less. Measured
        totals over 1000 steps, sparse reward included:

            stand still        0.00      walk to goal in 400 steps   +0.20
            rock in place     -0.00      walk to goal in 150 steps   +1.20

        Clamped at zero rather than merely shifted, because 1 - d/d_0 goes
        negative again once the walker is FARTHER from the goal than it
        started -- which is reachable, the arena being wider than one cell.
        That would restore the same survival bonus in the far corners, worth
        about +19 over a long episode. Clamping costs a shaping gradient out
        there and buys a potential that is provably in [0, 1], so the
        discounting residual can only ever be a time penalty.
        """
        scale = max(self._initial_goal_distance, 1e-6)
        distance = float(
            np.linalg.norm(
                self._arena.goal_position - self._current_position[:2]
            )
        )

        return max(0.0, 1.0 - distance / scale)

    def get_policy_observation(self, physics):
        # POLICY INPUT: the corridor lidar ring, then two goal numbers.
        #
        # Success itself is inherited: after_step calls the arena's
        # is_at_target_position, which here is a radius around the goal cell
        # rather than a distance along a corridor. The obstacle-contact
        # branch never fires because obstacle_geom_names is empty.
        rays = super().get_policy_observation(physics)

        return np.concatenate([rays, self._goal_observation(physics)]).astype(
            np.float32,
            copy=False,
        )

    def _goal_observation(self, physics) -> np.ndarray:
        encoding = self._config.goal_encoding

        if encoding == "absolute":
            # Constant for the episode: which task this is, with no hint
            # about which way to go.
            return geometry.encode_cell(
                self._goal_cell,
                int(self._config.grid_size),
            )

        return self._egocentric_goal(physics)

    def _egocentric_goal(self, physics) -> np.ndarray:
        """Goal offset in the walker's heading frame, scaled to the unit disc.

        Rotating into the body frame is not cosmetic. In world frame the
        policy would have to combine this with its own yaw, which sits
        elsewhere in the observation vector; in body frame +x is 'ahead' and
        the vector is directly actionable.
        """
        offset = self._arena.goal_position - self._current_position[:2]
        yaw = self._walker_yaw(physics)
        cos_yaw = np.cos(-yaw)
        sin_yaw = np.sin(-yaw)
        rotated = np.asarray(
            [
                cos_yaw * offset[0] - sin_yaw * offset[1],
                sin_yaw * offset[0] + cos_yaw * offset[1],
            ],
            dtype=np.float64,
        )

        # Scale by the arena's own size so the value is bounded and
        # dimensionless, then clip: the walker can be pinned in a corner
        # slightly beyond the nominal reach.
        scale = max(
            float(self._config.cell_size) * geometry.half_extent(
                int(self._config.grid_size)
            ),
            1e-6,
        )

        return np.clip(rotated / scale, -1.0, 1.0).astype(np.float32)

    def _walker_yaw(self, physics) -> float:
        """Heading about +z, from the root body's world quaternion."""
        quaternion = np.asarray(
            physics.bind(self._walker.root_body).xquat,
            dtype=np.float64,
        )
        w, x, y, z = quaternion

        return float(
            np.arctan2(
                2.0 * (w * z + x * y),
                1.0 - 2.0 * (y * y + z * z),
            )
        )

    def get_metrics(self, physics):
        metrics = super().get_metrics(physics)
        metrics.update(
            {
                "goal_i": int(self._goal_cell[0]),
                "goal_j": int(self._goal_cell[1]),
                "goal_distance": float(
                    np.linalg.norm(
                        self._arena.goal_position
                        - self._current_position[:2]
                    )
                ),
            }
        )

        return metrics


def make_goal_grid_walker(embodiment, config):
    embodiment_value = getattr(embodiment, "value", embodiment)

    match embodiment_value:
        case "humanoid" | "cmu_humanoid":
            return make_humanoid_walker(
                config=config,
                observable_options={
                    "egocentric_camera": {"enabled": False},
                },
            )
        case "ant":
            return ant.Ant()
        case _:
            raise ValueError(
                "The goal_grid backend supports 'humanoid', 'cmu_humanoid' "
                "and 'ant' embodiments."
            )


def make_goal_grid_environment(
    *,
    config,
    embodiment,
    seed: int | None = None,
    max_episode_steps: int | None = None,
):
    walker = make_goal_grid_walker(embodiment, config)
    arena = GoalGridArena(config)
    task = GoalGridTask(
        walker=walker,
        arena=arena,
        # The centre cell by default. spawn_x_offset and spawn_y both default
        # to 0.0, so honouring them changes nothing for any run that does not
        # set them -- they were previously accepted by the factory and then
        # dropped here, which made --spawn-x-offset and --spawn-y silently
        # no-ops on this backend. Used for figure renders that need the walker
        # somewhere other than the spawn.
        walker_spawn_position=(
            float(config.spawn_x_offset),
            float(config.spawn_y),
            0.0 if config.spawn_z is None else config.spawn_z,
        ),
        target_velocity=config.target_velocity,
        contact_termination=True,
        terminate_at_height=config.fall_height,
        physics_timestep=config.physics_timestep,
        control_timestep=config.control_timestep,
        config=config,
        finish_bonus=config.finish_bonus,
    )

    if max_episode_steps is None:
        time_limit = config.max_episode_seconds
    else:
        time_limit = max_episode_steps * config.control_timestep

    env = composer.Environment(
        task=task,
        random_state=seed,
        time_limit=time_limit,
        strip_singleton_obs_buffer_dim=True,
    )
    env._locomotion_task = task

    return env
