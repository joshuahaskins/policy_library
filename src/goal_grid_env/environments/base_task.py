"""Task base class for the goal grid.

``MetricRunThroughCorridor`` extends dm_control's ``RunThroughCorridor`` with
episode metrics, start-pose sampling, termination rules, the normalised ray
sensor and an optional finish bonus. ``GoalGridTask`` builds on it, supplying
the arena interface it consumes (path progress, wall rectangles, target test).

Extracted from the original project's ``builtin_corridor.py``; the corridor
arena and builders it also contained are not part of this package.
"""

import numpy as np

from dm_control.locomotion.tasks import corridors as corridor_tasks

from . import start_pose


class MetricRunThroughCorridor(corridor_tasks.RunThroughCorridor):
    """RunThroughCorridor with project-level episode metrics."""

    def __init__(
        self,
        *args,
        config,
        finish_bonus: float = 0.0,
        **kwargs,
    ):
        self._metric_control_timestep = float(
            kwargs.get("control_timestep", 0.025)
        )
        super().__init__(*args, **kwargs)

        # RunThroughCorridor.__init__ force-enables the walker's egocentric
        # camera *after* the walker is built, which overrides the
        # observable_options passed at construction. The policy never sees
        # pixels -- FlattenFloat32Wrapper drops image observations -- so
        # leaving it on renders a frame every control step and discards it.
        self._walker.observables.egocentric_camera.enabled = False

        self._config = config
        self.policy_observation_size = int(config.ray_count)
        self._corridor_sections = self._make_corridor_sections(config)
        self._finish_bonus = float(finish_bonus)
        self._success = False
        self._termination_reason = None
        self._obstacle_contact = False
        self._current_position = np.zeros(3, dtype=np.float64)
        self._spawn_y = 0.0
        self._spawn_yaw = 0.0
        self._warned_about_start_sampling = False
        self._start_x = 0.0
        self._min_x = 0.0
        self._max_x = 0.0
        self._start_progress = 0.0
        self._max_progress = 0.0
        self._previous_x = 0.0
        self._last_forward_velocity = 0.0
        self._episode_steps = 0

    def _walker_position(self, physics):
        return np.asarray(
            physics.bind(self._walker.root_body).xpos,
            dtype=np.float64,
        ).copy()

    def initialize_episode(self, physics, random_state):
        super().initialize_episode(physics, random_state)
        self._apply_start_pose(physics, random_state)
        position = self._walker_position(physics)
        self._success = False
        self._termination_reason = None
        self._obstacle_contact = False
        self._current_position = position
        self._start_x = float(position[0])
        self._min_x = float(position[0])
        self._max_x = float(position[0])
        self._start_progress = self._arena.path_progress(position[:2])
        self._max_progress = self._start_progress
        self._previous_x = float(position[0])
        self._last_forward_velocity = 0.0
        self._episode_steps = 0

    def start_y_bounds(self) -> tuple[float, float]:
        return start_pose.start_y_bounds(self._config)

    def _start_position_is_clear(self, y: float) -> bool:
        """Whether a candidate start point is outside every wall footprint.

        ``wall_rectangles`` covers the corridor boundary, the obstacle
        sections on the hard course, and the inner corner walls on a turning
        course, so one test handles all three. The margin inflates the point
        into a footprint, since the walker is a body rather than a dot.
        """
        x = float(self._config.start_x) + float(self._config.spawn_x_offset)
        margin = max(0.0, float(self._config.start_wall_margin))

        for x_min, x_max, y_min, y_max in self._arena.wall_rectangles:
            if (
                x_min - margin <= x <= x_max + margin
                and y_min - margin <= y <= y_max + margin
            ):
                return False

        return True

    def _apply_start_pose(self, physics, random_state):
        base_y = float(self._config.spawn_y)
        self._spawn_y, self._spawn_yaw, exhausted = (
            start_pose.sample_start_pose(
                self._config,
                random_state,
                self._start_position_is_clear,
            )
        )

        if exhausted and not self._warned_about_start_sampling:
            self._warned_about_start_sampling = True
            print(start_pose.warn_sampling_exhausted(self._config))

        # RunThroughCorridor has already shifted the walker by the configured
        # base spawn position. Apply only the difference from that base here;
        # shifting by the absolute y would move the walker twice and, for
        # mocap poses, add the initialized root height a second time. This is
        # why 'corridor' mode subtracts spawn_y even though it samples an
        # absolute position.
        self._walker.shift_pose(
            physics,
            position=[0.0, self._spawn_y - base_y, 0.0],
            quaternion=self._yaw_quaternion(self._spawn_yaw),
            rotate_velocity=True,
        )

    @staticmethod
    def _yaw_quaternion(yaw: float):
        half_yaw = yaw / 2.0

        return [
            float(np.cos(half_yaw)),
            0.0,
            0.0,
            float(np.sin(half_yaw)),
        ]

    def after_step(self, physics, random_state):
        super().after_step(physics, random_state)

        position = self._walker_position(physics)
        x = float(position[0])
        self._episode_steps += 1
        self._current_position = position
        self._min_x = min(self._min_x, x)
        self._max_x = max(self._max_x, x)
        self._max_progress = max(
            self._max_progress,
            self._arena.path_progress(position[:2]),
        )
        self._last_forward_velocity = (
            (x - self._previous_x) / self._metric_control_timestep
        )
        self._previous_x = x

        if self._has_obstacle_contact(physics):
            self._obstacle_contact = True
            self._success = False
            self._termination_reason = "obstacle_contact"
        elif self._check_success(physics, position):
            self._success = True
            self._termination_reason = "finish"
        elif getattr(self, "_failure_termination", False):
            self._success = False
            self._termination_reason = self._builtin_failure_reason(physics)

    def _check_success(self, physics, position) -> bool:
        """Whether this step completes the task. Subclasses add hold rules,
        waypoint sequences and the like; the corridor test is just 'inside
        the finish region'."""
        del physics
        return self._arena.is_at_target_position(position[:2])

    def _ray_angle_offset(self) -> float:
        """Rotation added to every ray angle; 0 keeps the ring in world frame."""
        return 0.0

    def _builtin_failure_reason(self, physics):
        """Identify which RunThroughCorridor safety check ended the episode."""
        if getattr(self, "_contact_termination", False):
            for contact in physics.data.contact:
                if self._is_disallowed_contact(contact):
                    return "nonfoot_ground_contact"

        threshold = getattr(self, "_terminate_at_height", None)

        if threshold is not None:
            end_effector_heights = np.asarray(
                physics.bind(self._walker.end_effectors).xpos[:, -1],
                dtype=np.float64,
            )

            if np.any(end_effector_heights < threshold):
                return "end_effector_below_height"

        return "failure"

    @property
    def distance_from_start(self):
        return float(self._current_position[0] - self._start_x)

    @property
    def forward_distance(self):
        """Distance covered along the corridor centreline.

        Path progress rather than raw x, so a turning course keeps counting
        after the corner. On a straight course the two are identical.
        """
        return float(max(0.0, self._max_progress - self._start_progress))

    @property
    def completion(self):
        course_distance = max(
            self._arena.path_length - self._start_progress,
            1e-6,
        )
        # completion = clamp(distance travelled / distance to the finish, 0, 1)
        return float(
            np.clip(
                (self._max_progress - self._start_progress) / course_distance,
                0.0,
                1.0,
            )
        )

    def get_reward(self, physics):
        """Sparse binary success reward, or the original shaped reward.

        Sparse is the default and matches the wider project's VLA
        experiments, where an episode is labelled only with success or
        failure. Obstacle contact needs no explicit penalty: it terminates
        the episode (see ``should_terminate_episode``), so the return is 0.

        Set ``reward.mode: dense`` in the course YAML, or pass
        ``--reward-mode dense``, to restore the shaped reward below.
        """
        if self._config.reward_mode == "sparse":
            return 1.0 if self._success else 0.0

        reward = super().get_reward(physics)

        if self._success:
            reward += self._finish_bonus
        elif self._obstacle_contact:
            reward -= self._config.fall_penalty

        return reward

    def should_terminate_episode(self, physics):
        return (
            self._success
            or self._obstacle_contact
            or super().should_terminate_episode(physics)
        )

    def get_discount(self, physics):
        if self._success or self._obstacle_contact:
            return 0.0

        return super().get_discount(physics)

    def _has_obstacle_contact(self, physics):
        obstacle_names = self._arena.obstacle_geom_names

        if not obstacle_names:
            return False

        for geom1, geom2 in self._active_contact_geom_ids(physics):
            if (
                self._geom_name(physics, geom1) in obstacle_names
                or self._geom_name(physics, geom2) in obstacle_names
            ):
                return True

        return False

    @staticmethod
    def _active_contact_geom_ids(physics):
        contact_count = int(physics.data.ncon)

        for index in range(contact_count):
            contact = physics.data.contact[index]
            yield int(contact.geom1), int(contact.geom2)

    @staticmethod
    def _geom_name(physics, geom_id: int):
        try:
            return physics.model.id2name(geom_id, "geom")
        except (AttributeError, TypeError):
            try:
                return physics.model.id2name("geom", geom_id)
            except (AttributeError, TypeError):
                return None

    def get_metrics(self, physics):
        x, y, z = self._current_position
        sensors = self.get_policy_observation(physics)

        return {
            "x_position": float(x),
            "y_position": float(y),
            "z_position": float(z),
            "min_x_position": float(self._min_x),
            "max_x_position": float(self._max_x),
            "distance_from_start": self.distance_from_start,
            "forward_distance": self.forward_distance,
            "forward_velocity": float(self._last_forward_velocity),
            "completion": self.completion,
            "success": bool(self._success),
            "obstacle_contact": bool(self._obstacle_contact),
            "start_x": float(self._start_x),
            "start_y": float(self._spawn_y),
            "start_z": float(self._current_position[2]),
            "start_yaw": float(self._spawn_yaw),
            "termination_reason": self._termination_reason,
            "episode_seconds": float(
                self._episode_steps * self._metric_control_timestep
            ),
            **{
                f"ray_{index:02d}": float(value)
                for index, value in enumerate(sensors)
            },
        }

    def _ray_hits(self):
        """Cast the policy's lidar ring and return (angle, distance) pairs.

        Shared by the policy observation and the video overlay so the drawn
        rays are the same computation the policy consumes, not a re-derivation
        that could silently drift from it.
        """
        origin = self._current_position[:2].astype(np.float64)
        ray_count = max(1, int(self._config.ray_count))
        ray_length = max(float(self._config.ray_length), 1e-6)
        # Equi-angular ray directions around the walker:
        # theta_i = 2*pi*i/ray_count for i in [0, ray_count).
        angles = np.linspace(
            0.0,
            2.0 * np.pi,
            ray_count,
            endpoint=False,
        ) + self._ray_angle_offset()
        hits = []

        for angle in angles:
            direction = np.asarray(
                [np.cos(angle), np.sin(angle)],
                dtype=np.float64,
            )
            distance = self._ray_distance(
                origin=origin,
                direction=direction,
                max_distance=ray_length,
            )
            hits.append((angle, distance))

        return origin, ray_length, hits

    def ray_segments(self, height_offset: float = 0.0):
        """World-space endpoints of each lidar ray, for visualization.

        Returns one ``(start, end, hit)`` triple per ray, where ``hit`` is
        True when a wall was struck inside ``ray_length``.
        """
        origin, ray_length, hits = self._ray_hits()
        z = float(self._current_position[2]) + height_offset
        segments = []

        for angle, distance in hits:
            direction = np.asarray(
                [np.cos(angle), np.sin(angle)],
                dtype=np.float64,
            )
            end_xy = origin + direction * distance
            segments.append(
                (
                    np.array([origin[0], origin[1], z], dtype=np.float64),
                    np.array([end_xy[0], end_xy[1], z], dtype=np.float64),
                    bool(distance < ray_length),
                )
            )

        return segments

    def get_policy_observation(self, physics):
        del physics

        # POLICY INPUT: fixed-length top-down lidar ring. Each value is a
        # normalized wall distance; 1.0 means no hit within ray_length.
        _, ray_length, hits = self._ray_hits()

        # Normalize meters into [0, 1] for the policy:
        # normalized_distance = hit_distance / ray_length.
        return np.asarray(
            [distance / ray_length for _, distance in hits],
            dtype=np.float32,
        )

    def _ray_distance(self, *, origin, direction, max_distance: float):
        nearest = max_distance

        for rectangle in self._arena.wall_rectangles:
            hit = self._ray_rectangle_distance(
                origin=origin,
                direction=direction,
                rectangle=rectangle,
                max_distance=max_distance,
            )

            if hit is not None:
                nearest = min(nearest, hit)

        return nearest

    @staticmethod
    def _ray_rectangle_distance(
        *,
        origin,
        direction,
        rectangle,
        max_distance: float,
    ):
        x_min, x_max, y_min, y_max = rectangle
        t_min = 0.0
        t_max = max_distance

        for axis, lower, upper in (
            (0, x_min, x_max),
            (1, y_min, y_max),
        ):
            coordinate = float(origin[axis])
            component = float(direction[axis])

            if abs(component) < 1e-9:
                if coordinate < lower or coordinate > upper:
                    return None
                continue

            # Slab ray/AABB intersection in 2D:
            # origin + t * direction intersects each rectangle interval.
            near = (lower - coordinate) / component
            far = (upper - coordinate) / component

            if near > far:
                near, far = far, near

            t_min = max(t_min, near)
            t_max = min(t_max, far)

            if t_min > t_max:
                return None

        if t_max < 0.0 or t_min > max_distance:
            return None

        return max(0.0, t_min)

    @staticmethod
    def _make_corridor_sections(config):
        if config.corridor_count <= 0 or config.corridor_width is None:
            return ()

        spacing = config.corridor_spacing

        if spacing <= 0.0:
            spacing = config.length / (config.corridor_count + 1)

        section_length = min(
            max(spacing * 0.35, 1.0),
            4.0,
        )
        sections = []

        for index in range(config.corridor_count):
            center = config.start_x + spacing * (index + 1)
            start = max(config.start_x + 0.5, center - section_length / 2.0)
            end = min(config.length - config.finish_margin, center + section_length / 2.0)

            if end > start:
                sections.append((float(start), float(end)))

        return tuple(sections)

    def _local_width(self, x: float):
        for start, end in self._corridor_sections:
            if start <= x <= end:
                return float(self._config.corridor_width)

        return float(self._config.width)

    def _next_corridor(self, x: float):
        for start, end in self._corridor_sections:
            if x <= end:
                return start, end

        return None, None


