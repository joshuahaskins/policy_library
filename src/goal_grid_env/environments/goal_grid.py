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

from . import camera, course_layout as layout_geometry, goal_grid_geometry as geometry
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
OBSTACLE_RGBA = (0.45, 0.3, 0.2, 1.0)
PIT_RGBA = (0.08, 0.08, 0.1, 1.0)


class GoalGridArena(composer.Arena):
    """A grid of square cells with individually switchable interior walls.

    Every possible interior wall exists in the MJCF from the start and is
    switched on or off per episode. Building the geometry once and toggling it
    is what makes ``walls: random`` possible at all -- composer compiles the
    model once per environment, so a layout that needs new geoms would need a
    new environment.

    Course features (doorways, obstacles, floor gaps) follow the same rule:
    the arena builds the union of every course it hosts -- one course, or all
    the courses of a generalist mixture -- and ``apply_layout`` switches each
    feature on or off per episode. A floor gap is a hole in the tiled floor
    with a removable filler block, so the same model can have the trench or
    not.
    """

    def _build(self, config, layouts=None):
        super()._build(name="goal_grid")
        self._config = config
        self._layouts = tuple(layouts or (config,))
        self._cell_size = float(config.cell_size)
        self._grid_size = int(config.grid_size)
        self._half = geometry.half_extent(self._grid_size)
        self._extent = self._grid_size * self._cell_size / 2.0

        self._closed_segments = frozenset()
        self._goal_cell = (self._half, 0)
        self._final_cell = self._goal_cell
        self._start_xy = np.zeros(2, dtype=np.float64)
        self._segment_geoms = {}
        self._door_geoms = {}
        self._obstacle_geoms = {}
        self._gap_fillers = {}
        self._active_doors = frozenset()
        self._active_obstacles = frozenset()
        self._active_gaps = frozenset()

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

        self._build_floor()
        self._build_boundary_walls()
        self._build_interior_walls()
        self._build_features()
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

    def _build_floor(self):
        """One floor box, or tiles around every trench any hosted course uses."""
        cs = self._cell_size
        self._gap_rects_all = sorted(
            {layout_geometry.gap_rect(gap, cs) for layout in self._layouts for gap in layout.floor_gaps}
        )
        outer = (-self._extent, self._extent, -self._extent, self._extent)
        self._floor_geoms = []

        if not self._gap_rects_all:
            self._floor = self._mjcf_root.worldbody.add(
                "geom",
                name="floor",
                type="box",
                pos=[0.0, 0.0, -0.05],
                size=[self._extent, self._extent, 0.05],
                rgba=list(FLOOR_RGBA),
                friction=[1.0, 0.005, 0.0001],
            )
            self._floor_geoms.append(self._floor)
            self._pit = None

            return

        pieces = layout_geometry.partition_rects(outer, self._gap_rects_all)

        for index, rect in enumerate(pieces.get(frozenset(), [])):
            pos, size = layout_geometry.rect_box(rect, -0.1, 0.0)
            self._floor_geoms.append(
                self._mjcf_root.worldbody.add(
                    "geom",
                    name=f"floor_{index:02d}",
                    type="box",
                    pos=pos,
                    size=size,
                    rgba=list(FLOOR_RGBA),
                    friction=[1.0, 0.005, 0.0001],
                )
            )

        self._floor = self._floor_geoms[0]

        # Every patch of floor that some hosted course turns into trench gets
        # a filler block, keyed by the trenches that cover it. Trenches of
        # several widths in one place (a curriculum) nest, so a filler is
        # removed only when one of *its* trenches is part of the episode.
        filler_index = 0

        for cover, rects in pieces.items():
            if not cover:
                continue

            members = frozenset(self._gap_rects_all[k] for k in cover)

            for rect in rects:
                pos, size = layout_geometry.rect_box(rect, -0.1, 0.0)
                self._gap_fillers[(members, rect)] = self._mjcf_root.worldbody.add(
                    "geom",
                    name=f"gap_filler_{filler_index:02d}",
                    type="box",
                    pos=pos,
                    size=size,
                    rgba=list(FLOOR_RGBA),
                    friction=[1.0, 0.005, 0.0001],
                )
                filler_index += 1

        # The bottom of every trench. Touching it means the walker fell in.
        self._pit_depth = max(float(layout.gap_depth) for layout in self._layouts)
        self._pit = self._mjcf_root.worldbody.add(
            "geom",
            name="gap_pit",
            type="box",
            pos=[0.0, 0.0, -self._pit_depth - 0.05],
            size=[self._extent, self._extent, 0.05],
            rgba=list(PIT_RGBA),
        )

    def _build_features(self):
        cs = self._cell_size
        wall_height = float(self._config.wall_height)

        for layout in self._layouts:
            for opening in layout.openings:
                if opening in self._door_geoms:
                    continue

                geoms = []

                for index, rect in enumerate(layout_geometry.opening_piece_rects(opening, cs)):
                    pos, size = layout_geometry.rect_box(rect, 0.0, wall_height)
                    (ax, ay), (bx, by) = opening[0]
                    name = f"door_{ax}_{ay}__{bx}_{by}_{len(self._door_geoms)}_{index}".replace("-", "n")
                    geoms.append(
                        (
                            rect,
                            self._mjcf_root.worldbody.add(
                                "geom", name=name, type="box", pos=pos, size=size, rgba=list(WALL_RGBA)
                            ),
                        )
                    )

                self._door_geoms[opening] = geoms

            for obstacle in layout.obstacles:
                if obstacle in self._obstacle_geoms:
                    continue

                rect = layout_geometry.obstacle_rect(obstacle, cs)
                height = wall_height if obstacle[3] is None else float(obstacle[3])
                pos, size = layout_geometry.rect_box(rect, 0.0, height)
                self._obstacle_geoms[obstacle] = (
                    rect,
                    height,
                    self._mjcf_root.worldbody.add(
                        "geom",
                        name=f"obstacle_{len(self._obstacle_geoms):02d}",
                        type="box",
                        pos=pos,
                        size=size,
                        rgba=list(OBSTACLE_RGBA),
                    ),
                )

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
            self._toggle(physics, geom, segment in self._closed_segments, height / 2.0, WALL_RGBA)

    @staticmethod
    def _toggle(physics, geom, active: bool, z_active: float, rgba):
        bound = physics.bind(geom)
        bound.contype = 1 if active else 0
        bound.conaffinity = 1 if active else 0
        bound.rgba = list(rgba if active else HIDDEN_RGBA)
        position = np.array(bound.pos, dtype=np.float64)
        position[2] = z_active if active else -100.0
        bound.pos = position

    def apply_layout(self, physics, layout):
        """Switch doorways, obstacles and floor gaps to match ``layout``."""
        self._config = layout
        self._active_doors = frozenset(layout.openings)
        self._active_obstacles = frozenset(layout.obstacles)
        cs = self._cell_size
        self._active_gaps = frozenset(
            layout_geometry.gap_rect(gap, cs) for gap in layout.floor_gaps
        )
        self._gap_depth = float(layout.gap_depth)
        wall_height = float(self._config.wall_height)

        for opening, pieces in self._door_geoms.items():
            for _, geom in pieces:
                self._toggle(physics, geom, opening in self._active_doors, wall_height / 2.0, WALL_RGBA)

        for obstacle, (_, height, geom) in self._obstacle_geoms.items():
            self._toggle(physics, geom, obstacle in self._active_obstacles, height / 2.0, OBSTACLE_RGBA)

        for (members, _), geom in self._gap_fillers.items():
            # Present unless one of the trenches covering it is in this course.
            self._toggle(physics, geom, not (members & self._active_gaps), -0.05, FLOOR_RGBA)

        bound = physics.bind(self._goal_marker)
        size = np.array(bound.size, dtype=np.float64)
        size[0] = float(layout.goal_radius)
        bound.size = size

    def apply_goal(self, physics, goal_cell, *, intermediate: bool = False):
        """Move the target (and its marker). An intermediate target -- a
        waypoint on the way -- leaves the episode's final goal unchanged."""
        self._goal_cell = tuple(goal_cell)

        if not intermediate:
            self._final_cell = self._goal_cell

        centre = geometry.cell_centre(self._goal_cell, self._cell_size)
        bound = physics.bind(self._goal_marker)
        bound.pos = np.array([centre[0], centre[1], 0.01], dtype=np.float64)

    def set_episode_route(self, start_xy, final_cell):
        """Where this episode starts and where it ends, for the progress metric."""
        self._start_xy = np.asarray(start_xy, dtype=np.float64)[:2].copy()
        self._final_cell = tuple(final_cell)

    # -- interface consumed by MetricRunThroughCorridor -------------------

    @property
    def goal_cell(self):
        """The current target: the goal, or the waypoint being headed for."""
        return self._goal_cell

    @property
    def final_cell(self):
        return self._final_cell

    @property
    def goal_position(self) -> np.ndarray:
        return geometry.cell_centre(self._goal_cell, self._cell_size)

    @property
    def final_position(self) -> np.ndarray:
        return geometry.cell_centre(self._final_cell, self._cell_size)

    @property
    def cell_size(self) -> float:
        return self._cell_size

    @property
    def grid_size(self) -> int:
        return self._grid_size

    @property
    def ground_geoms(self):
        return tuple(self._floor_geoms) + tuple(self._gap_fillers.values())

    @property
    def pit_geom(self):
        return self._pit

    @property
    def active_gap_rects(self):
        return tuple(sorted(self._active_gaps))

    @property
    def wall_rectangles(self):
        """Footprints the lidar can strike: the perimeter plus live walls,
        doorway pieces and obstacles.

        Disabled walls are excluded, so the rays report the layout the walker
        can actually feel. A ray that stopped at a wall the walker walks
        through would be a lie in the observation vector.
        """
        rectangles = list(self._boundary_rectangles)

        for segment in self._closed_segments:
            rectangles.append(layout_geometry.segment_wall_rect(segment, self._cell_size))

        for opening in self._active_doors:
            rectangles.extend(rect for rect, _ in self._door_geoms[opening])

        for obstacle in self._active_obstacles:
            rectangles.append(self._obstacle_geoms[obstacle][0])

        return tuple(rectangles)

    def surface_height(self, x: float, y: float) -> float:
        """Height of whatever a downward ray at (x, y) would hit.

        The top of a wall or obstacle, the bottom of a trench, or the floor.
        Off the arena counts as a drop, though the perimeter wall means a
        walker can never be there.
        """
        if abs(x) > self._extent or abs(y) > self._extent:
            return -max(getattr(self, "_gap_depth", 1.0), 1.0)

        top = None
        wall_height = float(self._config.wall_height)

        for rect in self._boundary_rectangles:
            if layout_geometry.point_in_rect(x, y, rect):
                top = wall_height

        for segment in self._closed_segments:
            if layout_geometry.point_in_rect(x, y, layout_geometry.segment_wall_rect(segment, self._cell_size)):
                top = wall_height

        for opening in self._active_doors:
            if any(layout_geometry.point_in_rect(x, y, rect) for rect, _ in self._door_geoms[opening]):
                top = wall_height

        for obstacle in self._active_obstacles:
            rect, height, _ = self._obstacle_geoms[obstacle]

            if layout_geometry.point_in_rect(x, y, rect):
                top = max(top or 0.0, height)

        if top is not None:
            return top

        for rect in self._active_gaps:
            if layout_geometry.point_in_rect(x, y, rect):
                return -float(self._gap_depth)

        return 0.0

    @property
    def obstacle_geom_names(self):
        """Empty on purpose.

        In the corridor arena, touching an obstacle is a failure that ends the
        episode. Here walls are the arena's structure, and brushing one while
        rounding a corner is ordinary driving -- inheriting that rule would
        end most episodes at the first turn. Obstacle blocks follow the same
        rule: the detour skill is about going round them, not about never
        grazing one.
        """
        return frozenset()

    @property
    def path_length(self) -> float:
        return float(np.linalg.norm(self.final_position - self._start_xy))

    def path_progress(self, xy_position) -> float:
        """Distance closed towards the final goal, for the completion metric.

        Straight-line, not route distance: with walls that move per episode
        there is no single route to measure against, and this is a progress
        readout rather than anything the policy optimizes.
        """
        start_distance = self.path_length
        remaining = float(
            np.linalg.norm(
                self.final_position - np.asarray(xy_position, dtype=np.float64)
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

    Each episode runs on one *layout*: the course itself, or one course of a
    generalist mixture. ``self._config`` is switched to that layout at the
    start of the episode, so every per-course setting (start, goals, reward,
    hold rule) follows it, while the settings a mixture must share (sensors,
    clock, physics) are identical by construction.
    """

    START_ATTEMPTS = 20
    WALL_ATTEMPTS = 50

    def __init__(self, *args, config, layouts=None, **kwargs):
        super().__init__(*args, config=config, **kwargs)
        self._layouts = tuple(layouts or (config,))
        self._mixture_weights = self._resolve_mixture_weights(config, self._layouts)
        self._mixture_sampling = config.mixture_sampling
        self._mixture_config = config
        self._round_robin = self._round_robin_order(self._mixture_weights)
        self._round_robin_index = 0
        # Curriculum state (sampling: curriculum). Lives in the training
        # environment, so it advances with the agent's own successes.
        self._stage = 0
        self._stage_history = deque(maxlen=max(1, int(config.curriculum_window)))
        self._last_layout_index = None
        self._layout_index = 0

        # Rays, downward rays, then the two goal numbers. The wrapper reads
        # this to size the observation space, so it must match
        # get_policy_observation exactly.
        self._down_ray_total = int(config.down_ray_count) * len(config.down_ray_radii)
        self.policy_observation_size = int(config.ray_count) + self._down_ray_total + 2
        self._goal_cell = (geometry.half_extent(int(config.grid_size)), 0)
        self._goal_candidates_by_layout = [
            self._resolve_goal_candidates(layout) for layout in self._layouts
        ]
        self._goal_candidates = self._goal_candidates_by_layout[0]
        self._warned_about_wall_sampling = False
        self._warned_about_start_sampling_cells = False
        self._previous_potential = None
        self._initial_goal_distance = 1.0
        self._goal_schedule = deque()
        self._targets = (self._goal_cell,)
        self._target_index = 0
        self._start_cell = (0, 0)
        self._episode_start = None
        self._steer_cell = self._goal_cell
        self._route_key = None
        self._hold_count = 0
        self._waypoints_reached = 0
        self._waypoint_event = False
        self._fell_in_gap = False
        self._sensor_yaw = 0.0
        self._travel_heading = 0.0
        self._previous_facing_potential = None

    # -- mixture ---------------------------------------------------------

    @staticmethod
    def _resolve_mixture_weights(config, layouts):
        if config.mixture and len(config.mixture) == len(layouts):
            return tuple(float(weight) for _, weight in config.mixture)

        return tuple(1.0 for _ in layouts)

    @staticmethod
    def _round_robin_order(weights):
        """A cycle in which course i appears in proportion to its weight.

        Smooth weighted round robin, so courses interleave rather than run
        in blocks. Equal weights give a plain cycle 0, 1, 2, ...
        """
        if len(weights) == 1:
            return (0,)

        scale = 1.0 / min(weights)
        counts = [max(1, int(round(w * scale))) for w in weights]
        current = [0] * len(counts)
        total = sum(counts)
        order = []

        for _ in range(total):
            for index, count in enumerate(counts):
                current[index] += count

            chosen = max(range(len(counts)), key=lambda i: current[i])
            current[chosen] -= total
            order.append(chosen)

        return tuple(order)

    def _record_curriculum_outcome(self) -> None:
        """Called at each reset: score the episode that just ended."""
        previous = self._last_layout_index

        if previous is None or previous != self._stage:
            return

        self._stage_history.append(bool(getattr(self, "_success", False)))
        config = self._mixture_config
        full = len(self._stage_history) == self._stage_history.maxlen

        if (
            full
            and self._stage < len(self._layouts) - 1
            and np.mean(self._stage_history) >= float(config.curriculum_advance_at)
        ):
            self._stage += 1
            self._stage_history.clear()

    def sampler_state(self) -> dict:
        """Which course comes next: enough to continue a resumed run where
        it left off (curriculum stage and its recent results, round-robin
        position)."""
        return {
            "stage": int(self._stage),
            "stage_history": [bool(x) for x in self._stage_history],
            "round_robin_index": int(self._round_robin_index),
            "last_layout_index": self._last_layout_index,
        }

    def restore_sampler_state(self, state: dict) -> None:
        self._stage = int(state.get("stage", 0))
        self._stage_history.clear()
        self._stage_history.extend(bool(x) for x in state.get("stage_history", []))
        self._round_robin_index = int(state.get("round_robin_index", 0))
        self._last_layout_index = state.get("last_layout_index")

    def _choose_layout(self, random_state) -> int:
        if len(self._layouts) == 1:
            return 0

        if self._mixture_sampling == "curriculum":
            self._record_curriculum_outcome()
            review = float(self._mixture_config.curriculum_review)

            if self._stage > 0 and random_state.uniform() < review:
                index = int(random_state.randint(self._stage))
            else:
                index = self._stage

            self._last_layout_index = index

            return index

        if self._mixture_sampling == "uniform":
            weights = np.asarray(self._mixture_weights, dtype=np.float64)

            return int(random_state.choice(len(weights), p=weights / weights.sum()))

        index = self._round_robin[self._round_robin_index % len(self._round_robin)]
        self._round_robin_index += 1

        return int(index)

    @property
    def layout(self):
        return self._config

    @property
    def course_id(self):
        layout = self._config

        return layout.course_id or (layout.source_path and str(layout.source_path).rsplit("/", 1)[-1].rsplit(".", 1)[0])

    @staticmethod
    def _resolve_goal_candidates(config):
        """Either the whole goal set, or the one pinned goal.

        Pinning replaces the candidate list rather than filtering it, so
        everything downstream -- goal sampling, the evaluation stratifier, the
        per-direction report -- keeps working with no special case: the set
        simply has one member.

        Courses that set waypoints or goal offsets choose goals their own way
        and have no candidate list.
        """
        if config.waypoints or config.goal_offsets is not None:
            return ()

        grid_size = int(config.grid_size)

        if config.fixed_goal is None:
            return geometry.goal_cells(config.goal_set, grid_size)

        if config.start_mode == "legacy":
            cell = geometry.parse_goal_cell(config.fixed_goal, grid_size)
        else:
            from .course_fields import parse_cell

            cell = parse_cell(config.fixed_goal, grid_size, "fixed_goal")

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
        self._layout_index = self._choose_layout(random_state)
        layout = self._layouts[self._layout_index]
        self._config = layout
        self._goal_candidates = self._goal_candidates_by_layout[self._layout_index]
        self._arena.apply_layout(physics, layout)
        # Per course, so a mixture can hold courses with and without it.
        self._contact_termination = bool(layout.nonfoot_contact_termination)
        self._previous_facing_potential = None

        self._start_cell = self._sample_start_cell(random_state)
        self._targets = self._sample_targets(random_state, self._start_cell)
        self._goal_cell = self._targets[-1]
        self._target_index = 0
        self._apply_wall_layout(physics, random_state)
        self._arena.apply_goal(physics, self._targets[0], intermediate=len(self._targets) > 1)
        self._hold_count = 0
        self._waypoints_reached = 0
        self._waypoint_event = False
        self._fell_in_gap = False
        self._route_key = None

        if layout.start_mode == "legacy":
            self._episode_start = None
            start_xy = np.asarray(
                [float(layout.spawn_x_offset), float(layout.spawn_y)], dtype=np.float64
            )
        else:
            start_xy = self._sample_start_xy(random_state)
            self._update_steer(start_xy)
            yaw = self._sample_heading(random_state, start_xy)
            self._episode_start = (float(start_xy[0]), float(start_xy[1]), yaw)

        self._arena.set_episode_route(start_xy, self._goal_cell)
        travel = self._arena.final_position - np.asarray(start_xy, dtype=np.float64)[:2]
        self._travel_heading = float(np.arctan2(travel[1], travel[0]))

        super().initialize_episode(physics, random_state)

        self._update_steer(self._current_position[:2])
        # Normalize the potential by this episode's own starting distance, so
        # a diagonal goal and a cardinal one are on the same scale. Set after
        # super(), which is what places the walker.
        self._initial_goal_distance = float(
            np.linalg.norm(self._steer_position() - self._current_position[:2])
        )
        self._previous_potential = None

    def _candidate_start_cells(self):
        layout = self._config
        cs = float(layout.cell_size)

        if layout.start_mode == "cells":
            return tuple(layout.start_cells)

        if layout.start_mode == "legacy":
            return (geometry.cell_containing(
                [float(layout.spawn_x_offset), float(layout.spawn_y)], cs, int(layout.grid_size)
            ),)

        excluded = set(layout.waypoints[:1]) | set(layout.waypoints[-1:])

        return tuple(
            cell
            for cell in geometry.cells(int(layout.grid_size))
            if cell not in excluded
            and not layout_geometry.blocked_near(layout, geometry.cell_centre(cell, cs))
        )

    def _sample_start_cell(self, random_state):
        candidates = self._candidate_start_cells()

        if self._config.goal_offsets is not None:
            candidates = tuple(c for c in candidates if self._valid_offsets(c))
        elif self._config.start_mode == "random":
            # Drop starts walled off from every goal this course can ask for.
            candidates = tuple(c for c in candidates if self._reachable_goals(c))

            if not candidates:
                raise ValueError(
                    f"No start cell in course {self.course_id!r} has a goal offset "
                    "that lands on a usable, reachable cell."
                )

        if not candidates:
            raise ValueError(f"Course {self.course_id!r} has no usable start cell.")

        return tuple(candidates[int(random_state.randint(len(candidates)))])

    def _valid_offsets(self, start):
        layout = self._config
        half = geometry.half_extent(int(layout.grid_size))
        cs = float(layout.cell_size)
        closed = self._planning_walls()
        valid = []

        for di, dj in layout.goal_offsets:
            goal = (start[0] + di, start[1] + dj)

            if abs(goal[0]) > half or abs(goal[1]) > half:
                continue

            if layout_geometry.blocked_near(layout, geometry.cell_centre(goal, cs), max(float(layout.goal_radius), 0.1)):
                continue

            if closed is not None and layout_geometry.shortest_path(closed, int(layout.grid_size), start, goal) is None:
                continue

            valid.append(goal)

        return valid

    def _reachable_goals(self, start):
        """Goals (or the waypoint route) this start can reach, by the walls
        known before the episode; every goal for per-episode wall presets."""
        layout = self._config
        closed = self._planning_walls()
        grid_size = int(layout.grid_size)

        if layout.waypoints:
            if closed is None or layout_geometry.route_reachable(closed, grid_size, start, layout.waypoints):
                return tuple(layout.waypoints)

            return ()

        return tuple(
            goal
            for goal in self._goal_candidates
            if goal != start
            and (closed is None or layout_geometry.shortest_path(closed, grid_size, start, goal) is not None)
        )

    def _planning_walls(self):
        """Blocking walls known before the episode's walls are drawn.

        None for presets that sample walls per episode: their sampler is told
        what must stay reachable instead.
        """
        if self._config.grid_walls in ("corner", "random"):
            return None

        return layout_geometry.static_closed(self._config)

    def _sample_targets(self, random_state, start):
        layout = self._config

        if layout.waypoints:
            return tuple(layout.waypoints)

        if layout.goal_offsets is not None:
            options = self._valid_offsets(start)

            return (tuple(options[int(random_state.randint(len(options)))]),)

        if self._goal_schedule:
            return (tuple(self._goal_schedule.popleft()),)

        if layout.start_mode == "random":
            candidates = self._reachable_goals(start)
        else:
            # A fixed start keeps the strict check: an unreachable goal in
            # the set is a course error, raised when the walls are applied.
            candidates = tuple(c for c in self._goal_candidates if c != start)

        if not candidates:
            raise ValueError(f"Course {self.course_id!r}: the only goal is the start cell.")

        return (candidates[int(random_state.randint(len(candidates)))],)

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
        """Kept for callers of the original API: one goal from the candidates."""
        return self._sample_targets(random_state, self._start_cell)[-1]

    def _apply_wall_layout(self, physics, random_state):
        layout = self._config
        preset = layout.grid_walls
        grid_size = int(layout.grid_size)
        targets = self._targets
        start = self._start_cell

        def finish(closed):
            return layout_geometry.passable_closed(
                layout_geometry.edit_walls(closed, layout), layout.openings
            )

        if preset == "corner":
            # One random route into the goal corner; everything else stays
            # sealed. Always solvable by construction, so no rejection loop.
            closed = finish(
                geometry.sample_corner_route(random_state, grid_size, self._goal_cell)
            )
        elif preset == "random":
            closed = None

            for _ in range(self.WALL_ATTEMPTS):
                candidate, _ = geometry.sample_closed(
                    random_state,
                    grid_size,
                    float(layout.wall_probability),
                    self._goal_cell,
                    max_attempts=1,
                    start=start,
                )
                candidate = finish(candidate)

                if layout_geometry.route_reachable(candidate, grid_size, start, targets):
                    closed = candidate
                    break

            if closed is None:
                closed = finish(frozenset())

                if not self._warned_about_wall_sampling:
                    self._warned_about_wall_sampling = True
                    warnings.warn(
                        "goal_grid: could not sample a wall layout leaving the "
                        "goal reachable; falling back to no interior walls. "
                        "Lower wall_probability.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        else:
            closed = layout_geometry.static_closed(layout)

        if not layout_geometry.route_reachable(closed, grid_size, start, targets):
            if preset == "plus" and layout.start_mode == "legacy":
                raise ValueError(
                    f"Goal cell {self._goal_cell} is unreachable under wall "
                    f"preset {preset!r}. A 'plus' arena cannot reach its "
                    "corners: use goal_set 'cardinal', or walls 'open'."
                )

            raise ValueError(
                f"Course {self.course_id!r}: goal {targets[-1]} cannot be "
                f"reached from start cell {start} with this episode's walls."
            )

        self._arena.apply_walls(physics, closed)

    def _sample_start_xy(self, random_state):
        layout = self._config
        cs = float(layout.cell_size)
        centre = geometry.cell_centre(self._start_cell, cs)
        jitter = float(layout.start_position_jitter)

        if jitter <= 0.0:
            return centre

        for _ in range(self.START_ATTEMPTS):
            candidate = centre + random_state.uniform(-jitter, jitter, size=2)

            if not layout_geometry.blocked_near(layout, candidate) and self._clear_of_walls(candidate):
                return candidate

        if not self._warned_about_start_sampling_cells:
            self._warned_about_start_sampling_cells = True
            warnings.warn(
                f"goal_grid: no clear jittered start found in {self._start_cell}; "
                "using the cell centre. Lower start.position_jitter.",
                RuntimeWarning,
                stacklevel=2,
            )

        return centre

    def _clear_of_walls(self, xy, margin: float = 0.6) -> bool:
        return not any(
            layout_geometry.point_in_rect(float(xy[0]), float(xy[1]), rect, margin)
            for rect in self._arena.wall_rectangles
        )

    def _sample_heading(self, random_state, start_xy) -> float:
        layout = self._config
        heading = layout.start_heading

        if heading == "random":
            yaw = float(random_state.uniform(0.0, 2.0 * np.pi))
        elif heading in ("toward_goal", "away_from_goal"):
            offset = self._steer_position() - np.asarray(start_xy, dtype=np.float64)
            yaw = float(np.arctan2(offset[1], offset[0]))

            if heading == "away_from_goal":
                yaw += np.pi
        else:
            choices = tuple(heading)
            yaw = float(np.deg2rad(choices[int(random_state.randint(len(choices)))]))

        jitter = np.deg2rad(float(layout.start_heading_jitter))

        if jitter > 0.0:
            yaw += float(random_state.uniform(-jitter, jitter))

        return float((yaw + np.pi) % (2.0 * np.pi) - np.pi)

    def _apply_start_pose(self, physics, random_state):
        if self._episode_start is None:
            super()._apply_start_pose(physics, random_state)

            return

        x, y, yaw = self._episode_start
        layout = self._config
        # RunThroughCorridor has already placed the walker at the base spawn
        # (spawn_x_offset, spawn_y); move it by the difference.
        self._walker.shift_pose(
            physics,
            position=[x - float(layout.spawn_x_offset), y - float(layout.spawn_y), 0.0],
            quaternion=self._yaw_quaternion(yaw),
            rotate_velocity=True,
        )
        self._spawn_y = y
        self._spawn_yaw = yaw

    # -- targets, route, success -----------------------------------------

    def _steer_position(self) -> np.ndarray:
        """Where the goal vector and dense reward point: the arena's current
        target, or with route waypoints on, the next cell of the route."""
        if self._config.route_waypoints:
            return geometry.cell_centre(self._steer_cell, float(self._config.cell_size))

        return self._arena.goal_position

    def _update_steer(self, xy):
        """The cell the goal vector points at: the target, or with route
        waypoints on, the next cell on the shortest route to it (D3)."""
        target = self._targets[self._target_index]

        if not self._config.route_waypoints:
            self._steer_cell = target

            return

        layout = self._config
        cell = geometry.cell_containing(xy, float(layout.cell_size), int(layout.grid_size))
        key = (cell, self._target_index)

        if key == self._route_key:
            return

        self._route_key = key
        path = layout_geometry.shortest_path(
            self._arena._closed_segments, int(layout.grid_size), cell, target
        )
        self._steer_cell = path[1] if path and len(path) > 1 else target

    def _target_heading(self):
        """The heading the facing rule asks for, in radians, or None."""
        facing = self._config.facing

        if facing is None:
            return None

        if facing == "travel":
            return self._travel_heading

        return float(np.deg2rad(float(facing)))

    def heading_error(self, physics) -> float | None:
        """Smallest angle (degrees) between the walker's heading and the
        facing target; None when the course has no facing rule."""
        target = self._target_heading()

        if target is None:
            return None

        difference = self._walker_yaw(physics) - target

        return float(abs(np.rad2deg((difference + np.pi) % (2.0 * np.pi) - np.pi)))

    def _check_success(self, physics, position) -> bool:
        """Waypoints in order, then the goal, held for ``hold_steps`` steps.

        With a facing rule, a step only counts towards the hold when the
        walker also faces within ``facing_tolerance`` of the target heading:
        arriving backwards, or sideways, is not arriving.
        """
        if not self._arena.is_at_target_position(position[:2]):
            self._hold_count = 0

            return False

        if self._target_index < len(self._targets) - 1:
            self._target_index += 1
            self._waypoints_reached += 1
            self._waypoint_event = True
            self._arena.apply_goal(
                physics,
                self._targets[self._target_index],
                intermediate=self._target_index < len(self._targets) - 1,
            )
            self._route_key = None
            self._update_steer(position[:2])

            return False

        error = self.heading_error(physics)

        if error is not None and error > float(self._config.facing_tolerance):
            self._hold_count = 0

            return False

        self._hold_count += 1

        if self._hold_count >= max(1, int(self._config.hold_steps)):
            self._waypoints_reached = len(self._targets)

            return True

        return False

    def before_step(self, physics, action, random_state):
        self._waypoint_event = False
        super().before_step(physics, action, random_state)

    def after_step(self, physics, random_state):
        super().after_step(physics, random_state)

        if self._arena.active_gap_rects and not self._success:
            if self._touches_pit(physics) or self._termination_reason == "end_effector_below_height":
                self._fell_in_gap = True
                self._failure_termination = True
                self._termination_reason = "fell_in_gap"

        if not self._success:
            self._update_steer(self._current_position[:2])

    def should_terminate_episode(self, physics):
        return self._fell_in_gap or super().should_terminate_episode(physics)

    def get_discount(self, physics):
        if self._fell_in_gap:
            return 0.0

        return super().get_discount(physics)

    def _touches_pit(self, physics) -> bool:
        pit = self._arena.pit_geom

        if pit is None:
            return False

        pit_id = int(physics.bind(pit).element_id)
        walker_ids = self._walker_nonfoot_geomids | set(
            physics.bind(self._walker.ground_contact_geoms).element_id
        )

        for index in range(int(physics.data.ncon)):
            contact = physics.data.contact[index]

            if (contact.geom1 == pit_id and contact.geom2 in walker_ids) or (
                contact.geom2 == pit_id and contact.geom1 in walker_ids
            ):
                return True

        return False

    def _is_disallowed_contact(self, contact):
        """Non-foot contact with the floor ends the episode -- except at a
        trench edge, where a shin brushing the lip is part of crossing.
        Falling in is caught separately (pit contact / fall height)."""
        if not super()._is_disallowed_contact(contact):
            return False

        gaps = self._arena.active_gap_rects

        if not gaps:
            return True

        x, y, z = (float(v) for v in contact.pos)

        if z < -0.02:
            return False

        return not any(
            layout_geometry.point_in_rect(x, y, rect, layout_geometry.GAP_EDGE_MARGIN)
            for rect in gaps
        )

    # -- goal-specific behaviour -----------------------------------------

    def get_reward(self, physics):
        """Goal-aware reward. The corridor's dense term is unusable here.

        ``RunThroughCorridor.get_reward`` rewards ``subtree_linvel[0]`` --
        velocity along world +x. In a corridor that is 'towards the finish';
        in a plus it is correct only for the Right goal, rewards running
        *away* from the Left goal, and is identically zero for Up and Down.
        So the dense branch is replaced rather than inherited.

        Sparse is unchanged from the corridor: 1.0 on reaching the goal, and
        1.0 on reaching each waypoint of a waypoint course. Shaping, when
        enabled, is added on top of either.
        """
        if self._config.reward_mode == "sparse":
            reward = 1.0 if (self._success or self._waypoint_event) else 0.0
        else:
            reward = self._goal_velocity_reward(physics)

            if self._success:
                reward += self._finish_bonus

        return reward + self._shaping_term() + self._facing_term(physics)

    def _facing_term(self, physics) -> float:
        """Potential-based facing reward: w * (gamma * phi(s') - phi(s)),
        phi = cos(heading error).

        Paid as the walker turns towards the facing target and taken back as
        it turns away, so it teaches turning without paying the walker to
        stand still facing the right way (the potential telescopes, and the
        optimal policy is unchanged). 0 when the course sets no facing_weight.
        """
        weight = float(self._config.facing_weight)

        if weight == 0.0:
            return 0.0

        error = self.heading_error(physics)

        if error is None:
            return 0.0

        current = float(np.cos(np.deg2rad(error)))
        previous = getattr(self, "_previous_facing_potential", None)
        self._previous_facing_potential = current

        if previous is None:
            return 0.0

        return weight * (float(self._config.shaping_gamma) * current - previous)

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
        offset = self._steer_position() - self._current_position[:2]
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
            np.linalg.norm(self._steer_position() - self._current_position[:2])
        )

        return max(0.0, 1.0 - distance / scale)

    def get_policy_observation(self, physics):
        # POLICY INPUT: the corridor lidar ring, then two goal numbers.
        #
        # Success itself is inherited: after_step calls the arena's
        # is_at_target_position, which here is a radius around the goal cell
        # rather than a distance along a corridor. The obstacle-contact
        # branch never fires because obstacle_geom_names is empty.
        #
        # Order: lidar ring, downward rays, goal. With sensors.frame 'body'
        # both ray sets turn with the walker; 'world' keeps them fixed.
        if self._config.sensor_frame == "body":
            self._sensor_yaw = self._walker_yaw(physics)
        else:
            self._sensor_yaw = 0.0

        rays = super().get_policy_observation(physics)

        return np.concatenate(
            [rays, self._down_ray_readings(), self._goal_observation(physics)]
        ).astype(np.float32, copy=False)

    def _ray_angle_offset(self) -> float:
        return float(self._sensor_yaw)

    def down_ray_points(self):
        """World (x, y) of every downward ray, radius by radius."""
        layout = self._config
        count = int(layout.down_ray_count)

        if count <= 0:
            return np.zeros((0, 2), dtype=np.float64)

        angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False) + self._sensor_yaw
        directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        origin = self._current_position[:2]

        return np.concatenate(
            [origin + radius * directions for radius in layout.down_ray_radii]
        )

    def _down_ray_readings(self) -> np.ndarray:
        """Downward lidar: distance from the torso down to whatever is below
        each probe point, divided by down_ray_length and clipped to [0, 1].

        Over flat floor this is the torso height (about 0.5 m for the ant,
        reading ~0.26); over a 1 m deep trench about 0.76; over a wall or
        obstacle top taller than the torso, 0. Every course has these rays, so a skill trained with
        no gap in sight still sees the same observation shape as the gap
        skill.
        """
        if self._down_ray_total == 0:
            return np.zeros(0, dtype=np.float32)

        length = float(self._config.down_ray_length)
        torso_z = float(self._current_position[2])
        heights = np.asarray(
            [self._arena.surface_height(float(x), float(y)) for x, y in self.down_ray_points()],
            dtype=np.float64,
        )

        return np.clip((torso_z - heights) / length, 0.0, 1.0).astype(np.float32)

    def _goal_observation(self, physics) -> np.ndarray:
        encoding = self._config.goal_encoding

        if encoding == "absolute":
            # Constant for the episode: which task this is, with no hint
            # about which way to go.
            return geometry.encode_cell(
                self._steer_cell if self._config.route_waypoints else self._arena.goal_cell,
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
        offset = self._steer_position() - self._current_position[:2]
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
                        self._arena.final_position
                        - self._current_position[:2]
                    )
                ),
                "course_id": self.course_id,
                "start_i": int(self._start_cell[0]),
                "start_j": int(self._start_cell[1]),
                "waypoints_reached": int(self._waypoints_reached),
                "waypoint_count": int(len(self._targets)),
                "hold_steps_done": int(self._hold_count),
                "curriculum_stage": int(self._stage) if self._mixture_sampling == "curriculum" else None,
                "heading_error": self.heading_error(physics),
            }
        )

        return metrics


def add_tracking_cameras(walker, wall_height: float):
    """Two video cameras that follow the walker from above the walls.

    The walker's own cameras sit low and are hidden by the walls of any
    corridor course. These ride above wall height and use MuJoCo's
    ``trackcom`` mode: they follow the walker's position but keep a fixed
    orientation, so the picture does not rock with every step. "Behind" is
    the arena's -y, not the walker's back.

    - ``walker/track_top``: straight down, a zoomed-in overhead view.
    - ``walker/track_high``: above and behind, tilted ~55 degrees down, so the
      legs and gait are visible in 3D.
    """
    bodies = walker.mjcf_model.worldbody.body
    root = bodies[0] if bodies else walker.mjcf_model.worldbody
    height = max(float(wall_height), 3.0)
    root.add(
        "camera",
        name="track_top",
        mode="trackcom",
        pos=[0.0, 0.0, height + 6.0],
        xyaxes=[1, 0, 0, 0, 1, 0],
        fovy=60,
    )
    root.add(
        "camera",
        name="track_high",
        mode="trackcom",
        pos=[0.0, -5.5, height + 5.0],
        xyaxes=[1, 0, 0, 0, 0.82, 0.57],
        fovy=60,
    )

    return walker


def make_goal_grid_walker(embodiment, config):
    walker = _make_walker(embodiment, config)

    return add_tracking_cameras(walker, getattr(config, "wall_height", 3.0))


def _make_walker(embodiment, config):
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
    layouts=None,
):
    walker = make_goal_grid_walker(embodiment, config)
    arena = GoalGridArena(config, layouts=layouts)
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
        layouts=layouts,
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
