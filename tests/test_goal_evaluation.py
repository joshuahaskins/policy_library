"""Tests for balanced goal evaluation and the per-direction breakdown.

The failure this machinery exists to catch is a policy that learned "walk
forward" rather than "walk to the goal": it scores well on whichever
direction the fixed spawn heading favours, near zero elsewhere, and averages
out to something that reads as uniform mediocrity. Two things have to hold
for the per-direction numbers to be trustworthy -- equal sample sizes, and
the goal actually being the one that was scheduled.
"""

import unittest
from collections import Counter

import numpy as np

from goal_grid_env.environments import goal_grid_geometry as geometry
from goal_grid_env.utils.evaluation import (
    format_direction_table,
    summarize_by_direction,
)


class GoalNameTests(unittest.TestCase):
    def test_cardinals_and_diagonals(self):
        cases = {
            (1, 0): "right",
            (-1, 0): "left",
            (0, 1): "up",
            (0, -1): "down",
            (1, 1): "up_right",
            (-1, 1): "up_left",
            (-1, -1): "down_left",
            (1, -1): "down_right",
        }

        for cell, name in cases.items():
            with self.subTest(cell=cell):
                self.assertEqual(geometry.goal_name(cell), name)

    def test_names_are_scale_free(self):
        """On a 5x5, (2, 0) is still 'right' -- names key off the sign."""
        self.assertEqual(geometry.goal_name((2, 0)), "right")
        self.assertEqual(geometry.goal_name((-3, 3)), "up_left")


class BalancedScheduleTests(unittest.TestCase):
    def setUp(self):
        self.goals = geometry.goal_cells("cardinal", 3)
        self.rng = np.random.RandomState(0)

    def test_exact_split_when_divisible(self):
        schedule = geometry.balanced_goal_schedule(self.goals, 100, self.rng)
        counts = Counter(schedule)

        self.assertEqual(len(schedule), 100)
        self.assertEqual(set(counts.values()), {25})

    def test_remainder_is_spread_not_stacked(self):
        """102 episodes over 4 goals must be 26/26/25/25, never 27/25/25/25."""
        schedule = geometry.balanced_goal_schedule(self.goals, 102, self.rng)
        counts = Counter(schedule)

        self.assertEqual(len(schedule), 102)
        self.assertEqual(sorted(counts.values()), [25, 25, 26, 26])

    def test_the_extra_episodes_do_not_always_go_to_the_same_goal(self):
        """Dealing the remainder in list order would hand 'right' the spare
        episode on every single run, which is a systematic bias in exactly
        the measurement this is meant to make unbiased."""
        favoured = Counter()

        for seed in range(60):
            rng = np.random.RandomState(seed)
            counts = Counter(
                geometry.balanced_goal_schedule(self.goals, 101, rng)
            )
            top = max(counts.values())
            favoured.update(
                cell for cell, n in counts.items() if n == top
            )

        self.assertGreater(len(favoured), 1)

    def test_order_is_shuffled(self):
        """A round-robin order correlates goal with episode index, which
        matters if anything drifts over a run."""
        schedule = geometry.balanced_goal_schedule(self.goals, 40, self.rng)
        round_robin = [self.goals[i % 4] for i in range(40)]

        self.assertNotEqual(schedule, round_robin)

    def test_deterministic_for_a_given_seed(self):
        a = geometry.balanced_goal_schedule(
            self.goals, 40, np.random.RandomState(3)
        )
        b = geometry.balanced_goal_schedule(
            self.goals, 40, np.random.RandomState(3)
        )

        self.assertEqual(a, b)

    def test_eight_goals_split_evenly_too(self):
        schedule = geometry.balanced_goal_schedule(
            geometry.goal_cells("all", 3), 80, self.rng
        )

        self.assertEqual(set(Counter(schedule).values()), {10})

    def test_empty_inputs(self):
        self.assertEqual(
            geometry.balanced_goal_schedule(self.goals, 0, self.rng), []
        )
        self.assertEqual(
            geometry.balanced_goal_schedule([], 10, self.rng), []
        )


class GoalScheduleConsumptionTests(unittest.TestCase):
    """The schedule must actually drive the environment, not just exist."""

    def make(self, **kwargs):
        from goal_grid_env.environments import make_environment

        return make_environment(
            difficulty="grid_plus",
            embodiment="ant",
            environment_backend="goal_grid",
            seed=0,
            max_episode_steps=10,
            **kwargs,
        )

    def test_episodes_follow_the_schedule_in_order(self):
        env = self.make()
        task = env._locomotion_task
        wanted = [(1, 0), (0, 1), (-1, 0), (0, -1), (0, 1), (1, 0)]
        task.set_goal_schedule(wanted)

        seen = []

        for _ in wanted:
            env.reset()
            seen.append(task._goal_cell)

        self.assertEqual(seen, wanted)

    def test_falls_back_to_sampling_once_exhausted(self):
        """An evaluation that runs more episodes than it scheduled should
        keep working rather than crash or repeat the last goal forever."""
        env = self.make()
        task = env._locomotion_task
        task.set_goal_schedule([(1, 0), (0, 1)])

        for _ in range(2):
            env.reset()

        self.assertEqual(task.goal_schedule_remaining, 0)

        for _ in range(6):
            env.reset()
            self.assertIn(
                task._goal_cell, geometry.goal_cells("cardinal", 3)
            )

    def test_clearing_the_schedule_restores_sampling(self):
        env = self.make()
        task = env._locomotion_task
        task.set_goal_schedule([(1, 0)])
        task.set_goal_schedule(None)

        self.assertEqual(task.goal_schedule_remaining, 0)

    def test_a_full_balanced_run_visits_every_direction_equally(self):
        """End to end: schedule 20 episodes, confirm the environment
        delivered 5 of each."""
        env = self.make()
        task = env._locomotion_task
        schedule = geometry.balanced_goal_schedule(
            task._goal_candidates, 20, np.random.RandomState(1)
        )
        task.set_goal_schedule(schedule)

        seen = []

        for _ in range(20):
            env.reset()
            seen.append(task._goal_cell)

        self.assertEqual(set(Counter(seen).values()), {5})


def episode(goal, success, ret=1.0, length=100):
    return {
        "goal_i": goal[0],
        "goal_j": goal[1],
        "success": success,
        "return": ret,
        "length": length,
    }


class DirectionSummaryTests(unittest.TestCase):
    def test_reports_a_rate_per_direction(self):
        episodes = (
            [episode((1, 0), True) for _ in range(8)]
            + [episode((1, 0), False) for _ in range(2)]
            + [episode((-1, 0), True) for _ in range(5)]
            + [episode((-1, 0), False) for _ in range(5)]
        )
        summary = summarize_by_direction(episodes)

        self.assertAlmostEqual(
            summary["per_direction"]["right"]["success_rate"], 0.8
        )
        self.assertAlmostEqual(
            summary["per_direction"]["left"]["success_rate"], 0.5
        )

    def test_spread_is_the_bias_readout(self):
        """The headline number. An aggregate rate cannot distinguish a
        uniformly mediocre policy from one that solves half the directions
        and fails the rest; the spread can."""
        uniform = [
            episode(g, i % 2 == 0)
            for g in geometry.goal_cells("cardinal", 3)
            for i in range(10)
        ]
        lopsided = (
            [episode((1, 0), True) for _ in range(10)]
            + [episode((0, 1), True) for _ in range(10)]
            + [episode((-1, 0), False) for _ in range(10)]
            + [episode((0, -1), False) for _ in range(10)]
        )

        # Same aggregate success rate, opposite stories.
        self.assertEqual(
            sum(e["success"] for e in uniform),
            sum(e["success"] for e in lopsided),
        )
        self.assertAlmostEqual(
            summarize_by_direction(uniform)["direction_spread"], 0.0
        )
        self.assertAlmostEqual(
            summarize_by_direction(lopsided)["direction_spread"], 1.0
        )

    def test_flags_unbalanced_episode_counts(self):
        """Rates from 18 and 32 episodes are not comparable, and the report
        must say so rather than presenting them side by side in silence."""
        unbalanced = [episode((1, 0), True) for _ in range(30)] + [
            episode((-1, 0), True) for _ in range(5)
        ]

        self.assertFalse(summarize_by_direction(unbalanced)["balanced"])
        self.assertIn(
            "WARNING",
            format_direction_table(summarize_by_direction(unbalanced)),
        )

    def test_balanced_counts_pass(self):
        balanced = [
            episode(g, True)
            for g in geometry.goal_cells("cardinal", 3)
            for _ in range(25)
        ]

        self.assertTrue(summarize_by_direction(balanced)["balanced"])
        self.assertNotIn(
            "WARNING", format_direction_table(summarize_by_direction(balanced))
        )

    def test_corridor_episodes_produce_nothing(self):
        """No goal keys means no breakdown -- the corridor experiments must
        be untouched by this."""
        corridor = [
            {"success": True, "return": 1.0, "length": 100}
            for _ in range(10)
        ]

        self.assertEqual(summarize_by_direction(corridor), {})
        self.assertEqual(format_direction_table({}), "")

    def test_table_renders_every_direction(self):
        episodes = [
            episode(g, True)
            for g in geometry.goal_cells("cardinal", 3)
            for _ in range(5)
        ]
        table = format_direction_table(summarize_by_direction(episodes))

        for name in ("right", "left", "up", "down"):
            with self.subTest(name=name):
                self.assertIn(name, table)


if __name__ == "__main__":
    unittest.main()
