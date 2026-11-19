"""Tests for the goal_grid sub-project.

Split by cost. The geometry layer is pure arithmetic over cell indices and is
exercised exhaustively; the arena and task tests build real MJCF and step
physics, so they cover the seams rather than re-testing the arithmetic.

The properties worth pinning are the ones that fail *quietly*: a wall preset
that seals the goal in, an observation whose declared size does not match what
it emits, a goal encoding that forgets to rotate into the body frame. Each of
those produces a run that trains on a broken problem and reports a plausible
number.
"""

import unittest
from collections import Counter

import numpy as np

from goal_grid_env.environments import goal_grid_geometry as geometry
from goal_grid_env.environments.configs import (
    apply_embodiment_config,
    load_course_config,
)


class GridShapeTests(unittest.TestCase):
    def test_grid_size_must_be_odd(self):
        """The walker spawns in the centre cell, so there must be one."""
        for size in (2, 4, 1, 0):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    geometry.half_extent(size)

    def test_three_by_three_has_nine_cells_and_twelve_segments(self):
        self.assertEqual(len(geometry.cells(3)), 9)
        self.assertEqual(len(geometry.all_segments(3)), 12)

    def test_segments_are_canonical(self):
        """(a, b) and (b, a) must name the same wall, or toggling one leaves
        the other standing."""
        forward = geometry.make_segment((0, 0), (1, 0))
        backward = geometry.make_segment((1, 0), (0, 0))

        self.assertEqual(forward, backward)

    def test_no_duplicate_segments(self):
        segments = geometry.all_segments(3)

        self.assertEqual(len(segments), len(set(segments)))

    def test_cell_centre_scales_with_cell_size(self):
        np.testing.assert_allclose(
            geometry.cell_centre((1, -1), 5.0), [5.0, -5.0]
        )
        np.testing.assert_allclose(
            geometry.cell_centre((0, 0), 5.0), [0.0, 0.0]
        )

    def test_cell_containing_round_trips_and_clamps(self):
        for cell in geometry.cells(3):
            with self.subTest(cell=cell):
                centre = geometry.cell_centre(cell, 5.0)
                self.assertEqual(
                    geometry.cell_containing(centre, 5.0, 3), cell
                )

        # Beyond the arena, clamp rather than inventing a cell index.
        self.assertEqual(
            geometry.cell_containing([500.0, -500.0], 5.0, 3), (1, -1)
        )


class WallPresetTests(unittest.TestCase):
    def test_open_seals_nothing(self):
        self.assertEqual(geometry.closed_segments("open", 3), frozenset())

    def test_plus_seals_exactly_the_corner_facing_segments(self):
        closed = geometry.closed_segments("plus", 3)

        self.assertEqual(len(closed), 8)
        self.assertEqual(len(geometry.all_segments(3)) - len(closed), 4)

    def test_plus_leaves_the_four_arms_reachable_and_corners_not(self):
        closed = geometry.closed_segments("plus", 3)
        reachable = geometry.reachable_cells(closed, 3)

        self.assertEqual(
            reachable, frozenset({(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)})
        )

        for corner in geometry.goal_cells("diagonal", 3):
            with self.subTest(corner=corner):
                self.assertNotIn(corner, reachable)

    def test_open_makes_every_cell_reachable(self):
        reachable = geometry.reachable_cells(frozenset(), 3)

        self.assertEqual(reachable, frozenset(geometry.cells(3)))

    def test_random_is_not_a_static_preset(self):
        with self.assertRaises(ValueError):
            geometry.closed_segments("random", 3)

    def test_plus_generalizes_past_three(self):
        """A 5x5 plus is the centre row and column, not just four corners."""
        closed = geometry.closed_segments("plus", 5)
        reachable = geometry.reachable_cells(closed, 5)

        self.assertEqual(reachable, frozenset(geometry.plus_cells(5)))


class GoalSetTests(unittest.TestCase):
    def test_cardinals_are_the_arm_ends(self):
        self.assertEqual(
            set(geometry.goal_cells("cardinal", 3)),
            {(1, 0), (0, 1), (-1, 0), (0, -1)},
        )

    def test_diagonals_are_the_corners(self):
        self.assertEqual(
            set(geometry.goal_cells("diagonal", 3)),
            {(1, 1), (-1, 1), (-1, -1), (1, -1)},
        )

    def test_all_is_the_outer_ring(self):
        self.assertEqual(len(geometry.goal_cells("all", 3)), 8)

    def test_goals_are_always_on_the_outer_ring(self):
        """A goal one cell away would not be a journey."""
        for size in (3, 5, 7):
            half = geometry.half_extent(size)

            for cell in geometry.goal_cells("all", size):
                with self.subTest(size=size, cell=cell):
                    self.assertEqual(max(abs(cell[0]), abs(cell[1])), half)

    def test_unknown_goal_set_raises(self):
        with self.assertRaises(ValueError):
            geometry.goal_cells("sideways", 3)


class EncodingTests(unittest.TestCase):
    def test_matches_the_intended_coordinates(self):
        cases = {
            (1, 0): [1.0, 0.0],
            (-1, 0): [-1.0, 0.0],
            (0, 1): [0.0, 1.0],
            (0, -1): [0.0, -1.0],
            (-1, 1): [-1.0, 1.0],
            (1, 1): [1.0, 1.0],
        }

        for cell, expected in cases.items():
            with self.subTest(cell=cell):
                np.testing.assert_allclose(
                    geometry.encode_cell(cell, 3), expected
                )

    def test_diagonals_keep_their_extra_reach(self):
        """Not renormalized to the unit circle: a corner really is farther."""
        diagonal = np.linalg.norm(geometry.encode_cell((1, 1), 3))
        cardinal = np.linalg.norm(geometry.encode_cell((1, 0), 3))

        self.assertAlmostEqual(diagonal, np.sqrt(2.0), places=6)
        self.assertAlmostEqual(cardinal, 1.0, places=6)

    def test_encoding_is_scale_free(self):
        """A 5x5 grid's outer ring still encodes to +/-1."""
        np.testing.assert_allclose(geometry.encode_cell((2, 0), 5), [1.0, 0.0])


class RandomWallSamplingTests(unittest.TestCase):
    def test_sampled_layouts_always_leave_the_goal_reachable(self):
        """The property that matters. An unreachable goal is not bad luck --
        it is an unwinnable episode scored as a policy failure."""
        rng = np.random.RandomState(0)

        for trial in range(200):
            goal = geometry.goal_cells("all", 3)[trial % 8]
            closed, exhausted = geometry.sample_closed(rng, 3, 0.5, goal)

            with self.subTest(trial=trial, goal=goal):
                self.assertIn(goal, geometry.reachable_cells(closed, 3))
                self.assertFalse(exhausted)

    def test_probability_zero_seals_nothing(self):
        closed, exhausted = geometry.sample_closed(
            np.random.RandomState(0), 3, 0.0, (1, 0)
        )

        self.assertEqual(closed, frozenset())
        self.assertFalse(exhausted)

    def test_probability_one_exhausts_and_falls_back_open(self):
        """Every wall closed means every goal sealed. The fallback must be a
        usable arena and must announce itself rather than silently shipping
        unwinnable episodes."""
        closed, exhausted = geometry.sample_closed(
            np.random.RandomState(0), 3, 1.0, (1, 0), max_attempts=5
        )

        self.assertTrue(exhausted)
        self.assertEqual(closed, frozenset())

    def test_higher_probability_closes_more_walls(self):
        rng = np.random.RandomState(1)
        counts = {}

        for probability in (0.1, 0.5):
            total = sum(
                len(geometry.sample_closed(rng, 3, probability, (1, 0))[0])
                for _ in range(50)
            )
            counts[probability] = total

        self.assertLess(counts[0.1], counts[0.5])


def grid_config(name="grid_plus", **overrides):
    from dataclasses import replace

    config = apply_embodiment_config(load_course_config(name), "ant")

    return replace(config, **overrides) if overrides else config


class ArenaTests(unittest.TestCase):
    """Real MJCF: these catch geometry that is arithmetically right but does
    not compile, which the pure tests above cannot see."""

    def build(self, config=None):
        from dm_control import mjcf

        from goal_grid_env.environments.goal_grid import GoalGridArena

        arena = GoalGridArena(config or grid_config())
        physics = mjcf.Physics.from_mjcf_model(arena.mjcf_model)

        return arena, physics

    def test_model_compiles_with_every_interior_wall(self):
        arena, _ = self.build()

        self.assertEqual(len(arena._segment_geoms), 12)

    def test_walls_toggle_and_rectangles_follow(self):
        """The lidar must see the layout the walker can feel. A wall that is
        non-colliding but still in wall_rectangles would put a phantom
        obstacle in the observation vector."""
        arena, physics = self.build()

        arena.apply_walls(physics, geometry.closed_segments("open", 3))
        open_count = len(arena.wall_rectangles)

        arena.apply_walls(physics, geometry.closed_segments("plus", 3))
        plus_count = len(arena.wall_rectangles)

        self.assertEqual(plus_count - open_count, 8)

    def test_disabled_walls_are_non_colliding(self):
        arena, physics = self.build()
        arena.apply_walls(physics, frozenset())

        for geom in arena._segment_geoms.values():
            with self.subTest(geom=geom.name):
                self.assertEqual(int(physics.bind(geom).contype), 0)

    def test_perimeter_is_always_present(self):
        arena, physics = self.build()
        arena.apply_walls(physics, frozenset())

        self.assertEqual(len(arena.wall_rectangles), 4)

    def test_goal_marker_never_touches_physics(self):
        """It is a rendering aid. If it collided, the walker could bump the
        thing it is meant to reach."""
        arena, physics = self.build()
        bound = physics.bind(arena._goal_marker)

        self.assertEqual(int(bound.contype), 0)
        self.assertEqual(int(bound.conaffinity), 0)

    def test_success_radius_is_around_the_goal_centre(self):
        arena, physics = self.build()
        arena.apply_goal(physics, (1, 0))

        self.assertTrue(arena.is_at_target_position([5.0, 0.0]))
        self.assertTrue(arena.is_at_target_position([4.2, 0.0]))
        self.assertFalse(arena.is_at_target_position([3.5, 0.0]))
        self.assertFalse(arena.is_at_target_position([0.0, 0.0]))

    def test_obstacle_termination_is_disabled(self):
        """Walls here are structure, not hazards. Inheriting the corridor's
        obstacle rule would end most episodes at the first corner."""
        arena, _ = self.build()

        self.assertEqual(arena.obstacle_geom_names, frozenset())

    def test_path_length_is_the_distance_to_this_episode_s_goal(self):
        arena, physics = self.build()

        arena.apply_goal(physics, (1, 0))
        self.assertAlmostEqual(arena.path_length, 5.0, places=6)

        arena.apply_goal(physics, (1, 1))
        self.assertAlmostEqual(arena.path_length, 5.0 * np.sqrt(2.0), places=6)


class EnvironmentTests(unittest.TestCase):
    """End to end through the factory, including the observation contract."""

    def make(self, difficulty="grid_plus", **kwargs):
        from goal_grid_env.environments import make_environment

        return make_environment(
            difficulty=difficulty,
            embodiment="ant",
            environment_backend="goal_grid",
            seed=kwargs.pop("seed", 0),
            max_episode_steps=kwargs.pop("max_episode_steps", 50),
            **kwargs,
        )

    def test_declared_observation_size_matches_what_is_emitted(self):
        """These are set in two places and read by the wrapper to size the
        observation space. A mismatch is a shape error at training time, or
        worse, a silently misaligned vector."""
        env = self.make()
        env.reset()
        task = env._locomotion_task
        emitted = task.get_policy_observation(env.physics)

        self.assertEqual(emitted.shape, (task.policy_observation_size,))
        # 16 lidar rays, 8 downward rays at each of 2 radii, 2 goal numbers.
        self.assertEqual(task.policy_observation_size, 16 + 16 + 2)

    def test_gym_observation_is_187(self):
        """169 for the corridor, 16 downward rays, and the two goal numbers.
        Stated here because it is the number that makes every checkpoint
        trained before the downward rays unloadable in this environment."""
        from goal_grid_env.environments import make_gym_environment

        env = make_gym_environment(
            difficulty="grid_plus",
            embodiment="ant",
            environment_backend="goal_grid",
            seed=0,
            max_episode_steps=20,
        )

        self.assertEqual(env.observation_space.shape, (187,))

    def test_goal_is_always_drawn_from_the_configured_set(self):
        env = self.make()
        seen = set()

        for _ in range(25):
            env.reset()
            seen.add(env._locomotion_task._goal_cell)

        self.assertTrue(seen <= set(geometry.goal_cells("cardinal", 3)))

    def test_goal_varies_across_episodes(self):
        """A fixed goal would make this a corridor with extra steps."""
        env = self.make()
        seen = set()

        for _ in range(25):
            env.reset()
            seen.add(env._locomotion_task._goal_cell)

        self.assertEqual(
            seen,
            set(geometry.goal_cells("cardinal", 3)),
            "25 episodes should have drawn all four cardinal goals",
        )

    def test_walker_spawns_in_the_centre_cell(self):
        env = self.make()
        env.reset()
        position = env._locomotion_task._current_position[:2]

        self.assertEqual(geometry.cell_containing(position, 5.0, 3), (0, 0))

    def test_absolute_encoding_is_constant_through_the_episode(self):
        env = self.make(difficulty="grid_plus", goal_encoding="absolute")
        env.reset()
        task = env._locomotion_task
        spec = env.action_spec()
        first = task.get_policy_observation(env.physics)[-2:].copy()

        for _ in range(10):
            env.step(np.zeros(spec.shape))

        np.testing.assert_allclose(
            task.get_policy_observation(env.physics)[-2:], first
        )
        np.testing.assert_allclose(
            first, geometry.encode_cell(task._goal_cell, 3)
        )

    def test_egocentric_encoding_tracks_the_walker(self):
        """It must change as the walker moves, or it is an absolute encoding
        with extra arithmetic."""
        env = self.make(difficulty="grid_plus", goal_encoding="egocentric")
        env.reset()
        task = env._locomotion_task
        spec = env.action_spec()
        first = task.get_policy_observation(env.physics)[-2:].copy()

        for _ in range(30):
            env.step(np.random.uniform(-1.0, 1.0, size=spec.shape))

        moved = np.linalg.norm(task._current_position[:2]) > 0.05
        changed = not np.allclose(
            task.get_policy_observation(env.physics)[-2:], first, atol=1e-4
        )

        if moved:
            self.assertTrue(changed, "goal vector did not follow the walker")

    def test_egocentric_encoding_stays_bounded(self):
        env = self.make(difficulty="grid_plus", goal_encoding="egocentric")
        spec = env.action_spec()

        for _ in range(3):
            env.reset()

            for _ in range(20):
                env.step(np.random.uniform(-1.0, 1.0, size=spec.shape))
                goal = env._locomotion_task.get_policy_observation(
                    env.physics
                )[-2:]

                self.assertTrue(np.all(np.abs(goal) <= 1.0 + 1e-6))

    def test_egocentric_is_in_the_body_frame_not_the_world(self):
        """Turn the walker in place; the goal vector must rotate with it.

        Skipping the yaw rotation is an easy mistake that leaves a plausible
        vector pointing the wrong way once the ant is not facing +x.
        """
        from goal_grid_env.environments.goal_grid import GoalGridTask

        env = self.make(difficulty="grid_plus", goal_encoding="egocentric")
        env.reset()
        task = env._locomotion_task

        class FakePhysics:
            def __init__(self, yaw):
                half = yaw / 2.0
                self._quat = np.array(
                    [np.cos(half), 0.0, 0.0, np.sin(half)]
                )

            def bind(self, _):
                return self

            @property
            def xquat(self):
                return self._quat

        task._goal_cell = (1, 0)
        task._arena.apply_goal(env.physics, (1, 0))
        task._current_position = np.zeros(3)

        facing_goal = GoalGridTask._egocentric_goal(task, FakePhysics(0.0))
        facing_away = GoalGridTask._egocentric_goal(task, FakePhysics(np.pi))

        # Goal dead ahead, then dead behind, with no movement in between.
        self.assertGreater(facing_goal[0], 0.9)
        self.assertLess(facing_away[0], -0.9)

    def test_diagonal_goal_under_plus_is_refused(self):
        """Better a loud error than 1000 unwinnable episodes that look like a
        policy that never learned."""
        env = self.make(difficulty="grid_plus", goal_set="diagonal")

        with self.assertRaises(ValueError) as caught:
            env.reset()

        self.assertIn("unreachable", str(caught.exception).lower())

    def test_open_walls_allow_diagonal_goals(self):
        env = self.make(difficulty="grid_open")

        for _ in range(10):
            env.reset()

        self.assertIn(
            env._locomotion_task._goal_cell, geometry.goal_cells("all", 3)
        )

    def test_random_walls_change_between_episodes(self):
        env = self.make(difficulty="grid_random")
        layouts = set()

        for _ in range(20):
            env.reset()
            layouts.add(env._locomotion_task._arena._closed_segments)

        self.assertGreater(len(layouts), 1)

    def test_random_walls_never_seal_the_goal_in(self):
        env = self.make(difficulty="grid_random")

        for _ in range(30):
            env.reset()
            task = env._locomotion_task
            reachable = geometry.reachable_cells(
                task._arena._closed_segments, 3
            )

            self.assertIn(task._goal_cell, reachable)

    def test_reaching_the_goal_ends_the_episode_with_reward_one(self):
        """Teleport rather than learn: the reward and termination wiring is
        what is under test, not locomotion."""
        env = self.make()
        env.reset()
        task = env._locomotion_task
        task._current_position = np.array(
            [*task._arena.goal_position, 0.5], dtype=np.float64
        )
        task._success = task._arena.is_at_target_position(
            task._current_position[:2]
        )

        self.assertTrue(task._success)
        self.assertTrue(task.should_terminate_episode(env.physics))
        self.assertEqual(task.get_reward(env.physics), 1.0)

    def test_sitting_at_the_spawn_earns_nothing(self):
        env = self.make()
        env.reset()
        task = env._locomotion_task
        spec = env.action_spec()

        for _ in range(20):
            env.step(np.zeros(spec.shape))

        self.assertEqual(task.get_reward(env.physics), 0.0)
        self.assertFalse(task._success)

    def test_metrics_record_which_goal_was_asked_for(self):
        """Without this, a per-goal success breakdown is impossible after
        the fact and a policy good at three of four directions looks like a
        uniformly mediocre one."""
        env = self.make()
        env.reset()
        task = env._locomotion_task
        metrics = task.get_metrics(env.physics)

        self.assertEqual(
            (metrics["goal_i"], metrics["goal_j"]), task._goal_cell
        )
        self.assertGreater(metrics["goal_distance"], 0.0)


class ConfigTests(unittest.TestCase):
    def test_shipped_grid_configs_load(self):
        for name in ("grid_plus", "grid_open", "grid_random"):
            with self.subTest(name=name):
                config = load_course_config(name)

                self.assertEqual(config.cell_size, 5.0)
                self.assertEqual(config.grid_size, 3)

    def test_grid_configs_are_discoverable(self):
        from goal_grid_env.environments.configs import (
            available_difficulties,
        )

        available = available_difficulties()

        self.assertIn("grid_plus", available)
        self.assertIn("grid_corner", available)

    def test_bad_enum_values_are_rejected_at_load(self):
        from goal_grid_env.environments.configs import (
            validate_goal_encoding,
            validate_goal_set,
            validate_grid_walls,
        )

        for validator, bad in (
            (validate_grid_walls, "square"),
            (validate_goal_set, "sideways"),
            (validate_goal_encoding, "polar"),
        ):
            with self.subTest(validator=validator.__name__):
                with self.assertRaises(ValueError):
                    validator(bad)


class DenseRewardTests(unittest.TestCase):
    """The corridor's dense reward is +x velocity only. Inheriting it here
    rewards running away from a Left goal and pays nothing at all for Up or
    Down, so the replacement must be direction-agnostic."""

    def make(self, **kwargs):
        from goal_grid_env.environments import make_environment

        return make_environment(
            difficulty="grid_plus",
            embodiment="ant",
            environment_backend="goal_grid",
            seed=0,
            max_episode_steps=50,
            **kwargs,
        )

    def reward_for(self, env, goal, velocity):
        """Reward with the walker at the origin moving at ``velocity``."""
        task = env._locomotion_task
        task._goal_cell = goal
        task._arena.apply_goal(env.physics, goal)
        task._current_position = np.zeros(3)

        class FakePhysics:
            def bind(self, _):
                return self

            @property
            def subtree_linvel(self):
                return np.array([velocity[0], velocity[1], 0.0])

        return task._goal_velocity_reward(FakePhysics())

    def test_every_direction_is_rewarded_alike(self):
        """The regression this exists for. Moving at target velocity towards
        the goal must score the same whichever goal it is."""
        env = self.make(reward_mode="dense")
        target = env._locomotion_task._config.target_velocity
        scores = {}

        for goal in geometry.goal_cells("cardinal", 3):
            direction = np.asarray(goal, dtype=np.float64)
            direction /= np.linalg.norm(direction)
            scores[goal] = self.reward_for(env, goal, direction * target)

        self.assertEqual(len(set(np.round(list(scores.values()), 6))), 1)
        self.assertGreater(min(scores.values()), 0.9)

    def test_moving_away_from_the_goal_earns_nothing(self):
        env = self.make(reward_mode="dense")
        target = env._locomotion_task._config.target_velocity

        for goal in geometry.goal_cells("cardinal", 3):
            direction = np.asarray(goal, dtype=np.float64)
            direction /= np.linalg.norm(direction)

            with self.subTest(goal=goal):
                self.assertEqual(
                    self.reward_for(env, goal, -direction * target), 0.0
                )

    def test_sideways_motion_earns_nothing(self):
        env = self.make(reward_mode="dense")
        target = env._locomotion_task._config.target_velocity
        # Goal is +x; move purely in +y.
        self.assertEqual(
            self.reward_for(env, (1, 0), np.array([0.0, target])), 0.0
        )

    def test_the_old_plus_x_bug_would_fail_this(self):
        """Explicitly: running +x while the goal is Left must score zero.
        Under the inherited corridor reward it scored full marks."""
        env = self.make(reward_mode="dense")
        target = env._locomotion_task._config.target_velocity

        self.assertEqual(
            self.reward_for(env, (-1, 0), np.array([target, 0.0])), 0.0
        )

    def test_sparse_mode_is_unchanged(self):
        env = self.make(reward_mode="sparse")
        env.reset()
        task = env._locomotion_task

        self.assertEqual(task.get_reward(env.physics), 0.0)

        task._success = True
        self.assertEqual(task.get_reward(env.physics), 1.0)


class ShapingTests(unittest.TestCase):
    """Potential-based shaping: F = w * (gamma * phi(s') - phi(s)),
    phi = -d / d_0. Policy-invariant, so it must telescope to a bounded
    quantity rather than paying repeatedly for the same progress."""

    def make(self, difficulty="grid_plus", **kwargs):
        from goal_grid_env.environments import make_environment

        return make_environment(
            difficulty=difficulty,
            embodiment="ant",
            environment_backend="goal_grid",
            seed=0,
            max_episode_steps=50,
            **kwargs,
        )

    def test_disabled_by_default(self):
        env = self.make()
        env.reset()

        self.assertEqual(env._locomotion_task._config.shaping_weight, 0.0)
        self.assertEqual(env._locomotion_task._shaping_term(), 0.0)

    def test_first_step_of_an_episode_pays_nothing(self):
        """There is no previous state to difference against; paying on the
        first step would hand out free reward proportional to spawn distance."""
        env = self.make(shaping_weight=1.0)
        env.reset()

        self.assertEqual(env._locomotion_task._shaping_term(), 0.0)

    def test_approaching_the_goal_pays_positive(self):
        env = self.make(shaping_weight=1.0)
        env.reset()
        task = env._locomotion_task
        task._goal_cell = (1, 0)
        task._arena.apply_goal(env.physics, (1, 0))
        task._current_position = np.zeros(3)
        task._initial_goal_distance = 5.0
        task._previous_potential = None
        task._shaping_term()

        task._current_position = np.array([1.0, 0.0, 0.5])

        self.assertGreater(task._shaping_term(), 0.0)

    def test_retreating_pays_negative(self):
        env = self.make(shaping_weight=1.0)
        env.reset()
        task = env._locomotion_task
        task._goal_cell = (1, 0)
        task._arena.apply_goal(env.physics, (1, 0))
        task._current_position = np.array([1.0, 0.0, 0.5])
        task._initial_goal_distance = 5.0
        task._previous_potential = None
        task._shaping_term()

        task._current_position = np.zeros(3)

        self.assertLess(task._shaping_term(), 0.0)

    def test_a_round_trip_is_nearly_free(self):
        """The telescoping property. Going out and coming back must not pay
        out repeatedly -- that is what a naive progress bonus gets wrong.

        Run at gamma 1.0 where telescoping is exact. The gamma < 1 case is
        covered by the trajectory tests below, which is where the sign of the
        potential actually matters.
        """
        env = self.make(shaping_weight=1.0, shaping_gamma=1.0)
        env.reset()
        task = env._locomotion_task
        task._goal_cell = (1, 0)
        task._arena.apply_goal(env.physics, (1, 0))
        task._initial_goal_distance = 5.0
        task._previous_potential = None

        total = 0.0

        for x in (0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0):
            task._current_position = np.array([x, 0.0, 0.5])
            total += task._shaping_term()

        self.assertAlmostEqual(total, 0.0, places=6)

    def test_shaping_scales_with_weight(self):
        weights = {}

        for weight in (0.5, 2.0):
            env = self.make(shaping_weight=weight)
            env.reset()
            task = env._locomotion_task
            task._goal_cell = (1, 0)
            task._arena.apply_goal(env.physics, (1, 0))
            task._current_position = np.zeros(3)
            task._initial_goal_distance = 5.0
            task._previous_potential = None
            task._shaping_term()
            task._current_position = np.array([1.0, 0.0, 0.5])
            weights[weight] = task._shaping_term()

        self.assertAlmostEqual(weights[2.0] / weights[0.5], 4.0, places=5)

    def test_shaping_normalizes_across_goal_distances(self):
        """A diagonal goal is farther than a cardinal one. Normalizing by the
        episode's own starting distance keeps both on one scale, so shaping
        does not silently favour the shorter task."""
        env = self.make(difficulty="grid_open", shaping_weight=1.0)
        env.reset()
        task = env._locomotion_task
        gains = {}

        for goal in ((1, 0), (1, 1)):
            task._goal_cell = goal
            task._arena.apply_goal(env.physics, goal)
            start = task._arena.path_length
            task._initial_goal_distance = start
            task._current_position = np.zeros(3)
            task._previous_potential = None
            task._shaping_term()
            # Close 20% of the distance in both cases.
            direction = np.asarray(goal, dtype=np.float64)
            direction /= np.linalg.norm(direction)
            task._current_position = np.array(
                [*(direction * 0.2 * start), 0.5]
            )
            gains[goal] = task._shaping_term()

        self.assertAlmostEqual(gains[(1, 0)], gains[(1, 1)], places=5)


class ShapingAtRealDiscountTests(unittest.TestCase):
    """Shaping at the gamma actually used, over whole trajectories.

    This is the class that would have caught the bug the first version
    shipped with. At gamma = 1 the shaping sum telescopes exactly and every
    formulation looks fine; at gamma < 1 it does not:

        sum F = (gamma - 1) * sum(phi) + gamma*phi_end - phi_start

    and the sign of phi decides whether that residual is a survival bonus or
    a time penalty. Testing only at gamma = 1 hid a potential under which
    standing still scored +9.99 and reaching the goal scored +4.19.
    """

    GAMMA = 0.99
    START_DISTANCE = 5.0

    def shaping_return(self, displacements):
        """Replay a 1-D approach trajectory through the real task method."""
        from goal_grid_env.environments import make_environment

        env = make_environment(
            difficulty="grid_plus",
            embodiment="ant",
            environment_backend="goal_grid",
            seed=0,
            max_episode_steps=50,
            shaping_weight=1.0,
            shaping_gamma=self.GAMMA,
        )
        env.reset()
        task = env._locomotion_task
        task._goal_cell = (1, 0)
        task._arena.apply_goal(env.physics, (1, 0))
        task._initial_goal_distance = self.START_DISTANCE
        task._previous_potential = None

        total = 0.0

        for x in displacements:
            task._current_position = np.array([x, 0.0, 0.5])
            total += task._shaping_term()

        return total

    def test_standing_still_earns_no_shaping(self):
        """The bug. A potential that is negative everywhere pays roughly
        (1 - gamma) per step for existing, which over a long episode dwarfs
        the goal reward entirely."""
        total = self.shaping_return(np.zeros(1000))

        self.assertAlmostEqual(total, 0.0, places=6)

    def test_rocking_in_place_is_not_profitable(self):
        """Rocking is what the dense velocity reward pays for: its tolerance()
        floors negative velocity at zero, so a zero-mean oscillation collects
        every forward half-cycle for free. Shaping must not compound that.

        It does better than break even -- because the potential is clamped at
        zero, forward excursions register and backward ones do not, so the
        discounting residual makes rocking cost about -0.25 over 1000 steps.
        Asserted as 'not profitable' rather than 'exactly zero': the sign is
        what matters, the magnitude is a consequence of the clamp.
        """
        rocking = 0.4 * np.sin(np.linspace(0.0, 50.0 * np.pi, 1000))
        total = self.shaping_return(rocking)

        self.assertLessEqual(total, 1e-9)
        self.assertLess(total, self.shaping_return(np.zeros(1000)) + 1e-9)

    def test_running_away_earns_no_survival_bonus(self):
        """The clamp's reason for existing: past the spawn distance the
        unclamped potential is negative, and a negative potential pays
        (1 - gamma) per step for loitering there."""
        total = self.shaping_return(np.linspace(0.0, -6.0, 1000))

        self.assertAlmostEqual(total, 0.0, places=6)

    def test_reaching_the_goal_beats_standing_still(self):
        """Including the sparse reward, which is what the agent optimizes."""
        standing = self.shaping_return(np.zeros(1000))
        walking = self.shaping_return(np.linspace(0.0, 4.0, 400)) + 1.0

        self.assertGreater(walking, standing)

    def test_reaching_the_goal_sooner_is_worth_more(self):
        """The residual becomes a time penalty, so dawdling costs."""
        slow = self.shaping_return(np.linspace(0.0, 4.0, 400)) + 1.0
        fast = self.shaping_return(np.linspace(0.0, 4.0, 150)) + 1.0

        self.assertGreater(fast, slow)

    def test_potential_is_never_negative_anywhere_in_the_arena(self):
        """The property the whole thing rests on, swept over the whole floor.

        Not just near the goal: 1 - d/d_0 goes negative once the walker is
        farther out than it spawned, which is reachable in the far corners,
        and a negative potential is a survival bonus again.
        """
        from goal_grid_env.environments import make_environment

        env = make_environment(
            difficulty="grid_open",
            embodiment="ant",
            environment_backend="goal_grid",
            seed=0,
            max_episode_steps=50,
            shaping_weight=1.0,
        )
        env.reset()
        task = env._locomotion_task
        task._initial_goal_distance = task._arena.path_length

        for x in np.linspace(-8.0, 8.0, 40):
            for y in np.linspace(-8.0, 8.0, 40):
                task._current_position = np.array([x, y, 0.5])

                with self.subTest(x=round(x, 2), y=round(y, 2)):
                    self.assertGreaterEqual(task._potential(), -1e-9)

    def test_potential_is_zero_at_spawn_and_one_at_the_goal(self):
        from goal_grid_env.environments import make_environment

        env = make_environment(
            difficulty="grid_plus",
            embodiment="ant",
            environment_backend="goal_grid",
            seed=0,
            max_episode_steps=50,
            shaping_weight=1.0,
        )
        env.reset()
        task = env._locomotion_task
        task._goal_cell = (1, 0)
        task._arena.apply_goal(env.physics, (1, 0))
        task._initial_goal_distance = 5.0

        task._current_position = np.zeros(3)
        self.assertAlmostEqual(task._potential(), 0.0, places=6)

        task._current_position = np.array([5.0, 0.0, 0.5])
        self.assertAlmostEqual(task._potential(), 1.0, places=6)


class CornerRouteTests(unittest.TestCase):
    """The hard course: plus walls, corner goal, one random way in.

    The properties that make this a controlled task rather than just 'walls
    move around': exactly one wall opens, it is always one of the two sealing
    the goal corner, both are used about equally, the other corners stay
    sealed, and the route length never changes. `walls: random` satisfies
    none of these, which is why it could not isolate whether the ant reads
    its surroundings.
    """

    def setUp(self):
        self.plus = geometry.closed_segments("plus", 3)
        self.rng = np.random.RandomState(0)

    def opened(self, goal):
        closed = geometry.sample_corner_route(self.rng, 3, goal)

        return set(self.plus) - set(closed)

    def test_exactly_one_wall_opens(self):
        for goal in geometry.goal_cells("diagonal", 3):
            for trial in range(50):
                with self.subTest(goal=goal, trial=trial):
                    self.assertEqual(len(self.opened(goal)), 1)

    def test_the_opened_wall_always_touches_the_goal_corner(self):
        """Opening a wall somewhere else would leave the corner sealed and
        the episode unwinnable."""
        for goal in geometry.goal_cells("diagonal", 3):
            for trial in range(50):
                (segment,) = self.opened(goal)

                with self.subTest(goal=goal, trial=trial):
                    self.assertIn(goal, segment)

    def test_the_goal_is_always_reachable(self):
        for goal in geometry.goal_cells("diagonal", 3):
            for trial in range(50):
                closed = geometry.sample_corner_route(self.rng, 3, goal)

                with self.subTest(goal=goal, trial=trial):
                    self.assertIn(goal, geometry.reachable_cells(closed, 3))

    def test_both_ways_round_are_used(self):
        """The point of the task. If one route were always chosen the ant
        could memorise a turn sequence instead of looking."""
        for goal in geometry.goal_cells("diagonal", 3):
            counts = Counter()

            for _ in range(200):
                counts.update(self.opened(goal))

            with self.subTest(goal=goal):
                self.assertEqual(len(counts), 2)
                # Roughly balanced; generous bound so this is not flaky.
                self.assertGreater(min(counts.values()), 60)

    def test_only_two_walls_are_ever_candidates(self):
        for goal in geometry.goal_cells("diagonal", 3):
            candidates = set(geometry.corner_gap_segments(3, goal))
            seen = set()

            for _ in range(200):
                seen.update(self.opened(goal))

            with self.subTest(goal=goal):
                self.assertEqual(len(candidates), 2)
                self.assertEqual(seen, candidates)

    def test_the_other_corners_stay_sealed(self):
        """One goal, one way in. Opening more than one corner would make it
        ambiguous which corner the episode was about."""
        for goal in geometry.goal_cells("diagonal", 3):
            closed = geometry.sample_corner_route(self.rng, 3, goal)
            reachable = geometry.reachable_cells(closed, 3)

            for other in geometry.goal_cells("diagonal", 3):
                if other == goal:
                    continue

                with self.subTest(goal=goal, other=other):
                    self.assertNotIn(other, reachable)

    def test_route_length_is_constant(self):
        """Two legs every time, whichever way round. `walls: random` varies
        this, which confounds route-finding with difficulty."""
        for goal in geometry.goal_cells("diagonal", 3):
            for route in geometry.monotone_routes(goal, 3):
                with self.subTest(goal=goal):
                    self.assertEqual(len(route), 2)

    def test_a_cardinal_goal_opens_nothing(self):
        """Already reachable in the plus, so there is no wall to remove.
        Guards against a mixed goal set silently producing easy episodes."""
        for goal in geometry.goal_cells("cardinal", 3):
            with self.subTest(goal=goal):
                self.assertEqual(self.opened(goal), set())

    def test_monotone_routes_are_shortest_paths(self):
        routes = geometry.monotone_routes((1, 1), 3)

        self.assertEqual(len(routes), 2)
        self.assertEqual({len(r) for r in routes}, {2})


class CornerEnvironmentTests(unittest.TestCase):
    def make(self):
        from goal_grid_env.environments import make_environment

        return make_environment(
            difficulty="grid_corner",
            embodiment="ant",
            environment_backend="goal_grid",
            seed=0,
            max_episode_steps=10,
        )

    def test_seven_of_eight_walls_stay_closed(self):
        env = self.make()

        for _ in range(12):
            env.reset()
            closed = env._locomotion_task._arena._closed_segments

            self.assertEqual(len(closed), 7)

    def test_goals_are_always_corners(self):
        env = self.make()

        for _ in range(12):
            env.reset()

            self.assertIn(
                env._locomotion_task._goal_cell,
                geometry.goal_cells("diagonal", 3),
            )

    def test_the_gap_moves_between_episodes(self):
        """Same goal, forced twice: the opening should not always be the
        same one, or the arena is static in disguise."""
        env = self.make()
        task = env._locomotion_task
        plus = geometry.closed_segments("plus", 3)
        seen = set()

        for _ in range(40):
            task.set_goal_schedule([(1, 1)])
            env.reset()
            seen.update(set(plus) - set(task._arena._closed_segments))

        self.assertEqual(len(seen), 2)

    def test_lidar_reports_the_gap(self):
        """The ant has to be able to *see* which side is open, or the task is
        unsolvable rather than merely hard. The ray towards the open side must
        read farther than the ray towards the sealed side."""
        env = self.make()
        task = env._locomotion_task
        plus = geometry.closed_segments("plus", 3)

        for _ in range(20):
            task.set_goal_schedule([(1, 1)])
            env.reset()
            (gap,) = set(plus) - set(task._arena._closed_segments)
            task._current_position = np.zeros(3)
            rays = task.get_policy_observation(env.physics)[:16]
            # Ray 0 is world +x, ray 4 is world +y for a 16-ray ring.
            towards_right_arm, towards_up_arm = float(rays[0]), float(rays[4])
            opened_via_up_arm = (0, 1) in gap

            with self.subTest(gap=gap):
                if opened_via_up_arm:
                    self.assertGreaterEqual(towards_up_arm, towards_right_arm)
                else:
                    self.assertGreaterEqual(towards_right_arm, towards_up_arm)


class FixedGoalTests(unittest.TestCase):
    """A pinned goal makes a nameable, repeatable task.

    The distinction that matters: the *goal* stops moving so the experiment
    can be cited as "the up-right task", but the *gap* keeps moving so the
    policy still has to look rather than memorise a turn sequence. Freezing
    both would make it a route-replay problem.
    """

    def make(self, fixed_goal, difficulty="grid_corner", **kwargs):
        from goal_grid_env.environments import make_environment

        return make_environment(
            difficulty=difficulty,
            embodiment="ant",
            environment_backend="goal_grid",
            seed=0,
            max_episode_steps=10,
            fixed_goal=fixed_goal,
            **kwargs,
        )

    def test_names_resolve_to_the_outer_ring(self):
        cases = {
            "up_right": (1, 1),
            "up-left": (-1, 1),
            "DOWN_LEFT": (-1, -1),
            "down_right": (1, -1),
            "right": (1, 0),
        }

        for spec, cell in cases.items():
            with self.subTest(spec=spec):
                self.assertEqual(geometry.parse_goal_cell(spec, 3), cell)

    def test_names_scale_with_the_grid(self):
        """'up_right' is the same task on a bigger grid, not a stale index."""
        self.assertEqual(geometry.parse_goal_cell("up_right", 3), (1, 1))
        self.assertEqual(geometry.parse_goal_cell("up_right", 5), (2, 2))

    def test_coordinate_pairs_including_negatives(self):
        """'-1,-1' must survive. Normalising dashes into underscores for the
        name form would silently mangle it."""
        self.assertEqual(geometry.parse_goal_cell("-1,-1", 3), (-1, -1))
        self.assertEqual(geometry.parse_goal_cell(" -1 , 1 ", 3), (-1, 1))
        self.assertEqual(geometry.parse_goal_cell((1, -1), 3), (1, -1))

    def test_bad_specs_are_refused(self):
        for bad in ("centre", "sideways", "9,9", "1,2,3", "(0,0)"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    geometry.parse_goal_cell(bad, 3)

    def test_the_goal_never_changes(self):
        env = self.make("up_left")

        for _ in range(25):
            env.reset()

            self.assertEqual(env._locomotion_task._goal_cell, (-1, 1))

    def test_the_gap_still_changes(self):
        """The half that must stay random. If both were fixed the arena
        would be static and the task a replay."""
        env = self.make("up_left")
        task = env._locomotion_task
        plus = geometry.closed_segments("plus", 3)
        seen = set()

        for _ in range(40):
            env.reset()
            seen.update(set(plus) - set(task._arena._closed_segments))

        self.assertEqual(len(seen), 2)

    def test_candidates_collapse_to_one_cell(self):
        """Pinning replaces the candidate list, so the evaluation stratifier
        and the per-direction report need no special case."""
        env = self.make("down_right")

        self.assertEqual(env._locomotion_task._goal_candidates, ((1, -1),))

    def test_it_overrides_goal_set(self):
        env = self.make("up_right", goal_set="cardinal")

        self.assertEqual(env._locomotion_task._goal_candidates, ((1, 1),))

    def test_a_cardinal_goal_on_the_corner_course_is_refused(self):
        """It would open no wall, making every episode an easy-course episode
        under a hard-course name -- exactly the silent confound worth a loud
        error."""
        with self.assertRaises(ValueError) as caught:
            self.make("right")

        self.assertIn("not a corner", str(caught.exception))

    def test_a_cardinal_goal_is_fine_on_the_plus_course(self):
        env = self.make("right", difficulty="grid_plus")

        for _ in range(5):
            env.reset()

            self.assertEqual(env._locomotion_task._goal_cell, (1, 0))

    def test_stratified_evaluation_reports_one_row(self):
        from goal_grid_env.utils.evaluation import (
            summarize_by_direction,
        )

        env = self.make("up_right")
        task = env._locomotion_task
        schedule = geometry.balanced_goal_schedule(
            task._goal_candidates, 20, np.random.RandomState(0)
        )
        task.set_goal_schedule(schedule)

        episodes = []

        for index in range(20):
            env.reset()
            episodes.append(
                {
                    "goal_i": task._goal_cell[0],
                    "goal_j": task._goal_cell[1],
                    "success": index % 2 == 0,
                    "return": 1.0,
                    "length": 100,
                }
            )

        summary = summarize_by_direction(episodes)

        self.assertEqual(list(summary["per_direction"]), ["up_right"])
        self.assertEqual(summary["per_direction"]["up_right"]["episodes"], 20)
        self.assertEqual(summary["direction_spread"], 0.0)
        self.assertTrue(summary["balanced"])


if __name__ == "__main__":
    unittest.main()
