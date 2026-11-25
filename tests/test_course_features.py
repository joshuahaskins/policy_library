"""Tests for the skill-library course fields.

Covers parsing and validation of every new field, the derived geometry, and
the behaviour each field promises once an episode is running: where the
walker starts, what the lidar and downward rays see, when an episode counts
as a success, and how a mixture switches between courses.
"""

from pathlib import Path

import numpy as np
import pytest

from goal_grid_env.environments import course_layout, goal_grid_geometry as geometry
from goal_grid_env.environments.configs import load_course_config
from goal_grid_env.environments.factory import make_environment

COURSES = Path(__file__).resolve().parent / "courses"


def course(name: str) -> str:
    return str(COURSES / f"{name}.yaml")


def make(name, seed=0, **kwargs):
    return make_environment(difficulty=course(name) if not str(name).endswith(".yaml") else name,
                            embodiment="ant", seed=seed, **kwargs)


def write_variant(tmp_path, base: str, old: str, new: str, name="variant") -> str:
    text = (COURSES / f"{base}.yaml").read_text()
    assert old in text, old
    path = tmp_path / f"{name}.yaml"
    path.write_text(text.replace(old, new))

    return str(path)


def teleport(env, x, y, z=0.0):
    """Move the walker; z is relative to its standing height."""
    task = env._locomotion_task
    task._walker.set_pose(env.physics, position=[x, y, z], quaternion=[1, 0, 0, 0])
    env.physics.forward()


def step_zero(env, n=1):
    timestep = None

    for _ in range(n):
        timestep = env.step(np.zeros(env.action_spec().shape))

        if timestep.last():
            break

    return timestep


# --- parsing ------------------------------------------------------------------


def test_every_fixture_loads():
    for path in sorted(COURSES.glob("*.yaml")):
        load_course_config(str(path))


def test_meta_and_start_fields():
    config = load_course_config(course("corridor"))

    assert config.course_id == "corridor"
    assert config.course_version == 1
    assert config.skill == "straight_corridor"
    assert config.start_mode == "cells"
    assert config.start_cells == ((-1, 0),)
    assert config.start_heading == (0.0,)
    assert len(config.closed_walls) == 6


def test_legacy_courses_keep_legacy_start():
    config = load_course_config("grid_plus")

    assert config.start_mode == "legacy"
    assert config.down_ray_count == 8
    assert config.down_ray_radii == (1.0, 1.5)


def test_heading_modes_and_random_start():
    config = load_course_config(course("offsets"))

    assert config.start_mode == "random"
    assert config.start_heading == "random"
    assert config.goal_offsets == ((1, 0), (0, 1), (-1, 0), (0, -1))


@pytest.mark.parametrize(
    "base, old, new, message",
    [
        ("corridor", "goal_radius: 1.0", "goal_radius: 1.0\n  mystery: 1", "Unknown key"),
        ("corridor", "heading: 0", "heading: sideways", "start.heading"),
        ("corridor", "    - [[-1, 0], [-1, 1]]", "    - [[-1, 0], [1, 1]]", "neighbours"),
        ("opening", "width: 1.5", "width: 5.0", "width"),
        ("opening", "width: 1.5, offset: 0.0", "width: 1.5, offset: 2.0", "past the end"),
        ("opening", "  fixed_goal: [0, 1]", "  removed_walls: [[[0, -1], [0, 0]]]\n  fixed_goal: [0, 1]", "removed_walls"),
        ("obstacle", "cell: [0, 0], offset: [0.0, 0.0]", "cell: [-1, 0], offset: [0.0, 0.0]", "start"),
        ("obstacle", "cell: [0, 0], offset: [0.0, 0.0]", "cell: [1, 0], offset: [0.0, 0.0]", "Goal"),
        ("gap", "crossing: x", "crossing: z", "crossing"),
        ("waypoints", "  waypoints:", "  fixed_goal: [1, 0]\n  waypoints:", "not both"),
        ("hold", "hold_steps: 20", "hold_steps: -1", "hold_steps"),
    ],
)
def test_bad_courses_are_rejected(tmp_path, base, old, new, message):
    path = write_variant(tmp_path, base, old, new)

    with pytest.raises(ValueError, match=message):
        load_course_config(path)


def test_unreachable_goal_is_rejected(tmp_path):
    # Seal the corridor's far end: the goal cell becomes an island.
    path = write_variant(
        tmp_path,
        "corridor",
        "  fixed_goal: [1, 0]",
        "    - [[1, 0], [2, 0]]\n    - [[0, 0], [1, 0]]\n  fixed_goal: [1, 0]",
    )

    with pytest.raises(ValueError, match="cannot be reached"):
        load_course_config(path)


def test_sensor_options(tmp_path):
    path = write_variant(tmp_path, "corridor", "  ray_length: 5.0", "  ray_length: 5.0\n  down_ray_count: 4\n  down_ray_radii: [1.2]\n  frame: world")
    config = load_course_config(path)

    assert (config.down_ray_count, config.down_ray_radii, config.sensor_frame) == (4, (1.2,), "world")

    env = make_environment(difficulty=path, embodiment="ant", seed=0)
    assert env._locomotion_task.policy_observation_size == 16 + 4 + 2


# --- geometry -----------------------------------------------------------------


def test_subtract_rects_tiles_exactly():
    outer = (-5.0, 5.0, -5.0, 5.0)
    holes = [(-0.25, 0.25, -2.5, 2.5), (1.0, 4.0, 3.0, 3.5)]
    tiles = course_layout.subtract_rects(outer, holes)
    area = sum((t[1] - t[0]) * (t[3] - t[2]) for t in tiles)
    hole_area = sum((h[1] - h[0]) * (h[3] - h[2]) for h in holes)

    assert area == pytest.approx(100.0 - hole_area)

    rng = np.random.default_rng(0)

    for x, y in rng.uniform(-5, 5, size=(500, 2)):
        in_hole = any(course_layout.point_in_rect(x, y, h) for h in holes)
        covering = sum(course_layout.point_in_rect(x, y, t) for t in tiles)

        if not in_hole and all(abs(x - v) > 1e-6 for t in tiles for v in t[:2]) and all(abs(y - v) > 1e-6 for t in tiles for v in t[2:]):
            assert covering == 1


def test_opening_pieces_leave_a_doorway():
    pieces = course_layout.opening_piece_rects((((0, -1), (0, 0)), 1.5, 0.0), 5.0)

    assert len(pieces) == 2
    assert pieces[0][1] == pytest.approx(-0.75)
    assert pieces[1][0] == pytest.approx(0.75)


def test_shortest_path_goes_round_a_wall():
    closed = frozenset({geometry.make_segment((-1, 0), (0, 0))})
    path = course_layout.shortest_path(closed, 5, (-1, 0), (1, 0))

    assert path[0] == (-1, 0) and path[-1] == (1, 0)
    assert (0, 0) not in path[:2]
    assert len(path) == 5


# --- episodes -----------------------------------------------------------------


def test_start_cell_and_heading():
    env = make("corridor")
    env.reset()
    task = env._locomotion_task

    assert np.allclose(task._current_position[:2], [-5.0, 0.0], atol=1e-6)
    assert task._spawn_yaw == pytest.approx(0.0)


def test_toward_goal_heading_points_at_the_goal():
    env = make("opening")
    env.reset()

    assert env._locomotion_task._spawn_yaw == pytest.approx(np.pi / 2)


def test_random_start_with_goal_offsets():
    env = make("offsets", seed=3)
    task = env._locomotion_task
    seen_starts = set()

    for _ in range(20):
        env.reset()
        start, goal = task._start_cell, task._goal_cell
        seen_starts.add(start)
        offset = (goal[0] - start[0], goal[1] - start[1])

        assert offset in ((1, 0), (0, 1), (-1, 0), (0, -1))
        assert np.max(np.abs(task._current_position[:2] - geometry.cell_centre(start, 5.0))) <= 0.3 + 1e-6

    assert len(seen_starts) > 5


def test_closed_walls_are_live_and_seen_by_the_lidar():
    env = make("corridor")
    env.reset()
    task = env._locomotion_task
    obs = task.get_policy_observation(env.physics)

    assert len(task._arena._closed_segments) == 6
    # Ray 4 of 16 points +y (90 degrees): the corridor wall is 2.5 m away.
    assert obs[4] == pytest.approx((2.5 - 0.06) / 5.0, abs=0.02)
    # Ray 0 points +x down the corridor: nothing within 5 m.
    assert obs[0] == pytest.approx(1.0)


def test_opening_is_passable_and_visible():
    env = make("opening")
    env.reset()
    task = env._locomotion_task
    obs = task.get_policy_observation(env.physics)

    # Straight up (+y, ray 4) passes through the doorway; 45 degrees (ray 2)
    # hits the wall beside it.
    assert obs[4] == pytest.approx(1.0)
    assert obs[2] < 1.0
    assert geometry.make_segment((0, -1), (0, 0)) not in task._arena._closed_segments


def test_obstacle_blocks_the_lidar_and_has_a_top():
    env = make("obstacle")
    env.reset()
    task = env._locomotion_task
    arena = task._arena

    assert arena.surface_height(0.0, 0.0) == pytest.approx(1.0)
    assert any(r == pytest.approx(course_layout.obstacle_rect(task._config.obstacles[0], 5.0)) for r in arena.wall_rectangles)

    obs = task.get_policy_observation(env.physics)
    # From (-5, 0) looking +x the obstacle face is 4.7 m away.
    assert obs[0] == pytest.approx(4.7 / 5.0, abs=0.01)


def test_downward_rays_see_the_trench():
    env = make("gap")
    env.reset()
    task = env._locomotion_task
    arena = task._arena

    assert arena.surface_height(0.0, 0.0) == pytest.approx(-1.0)
    assert arena.surface_height(1.0, 0.0) == pytest.approx(0.0)

    teleport(env, -1.0, 0.0)
    step_zero(env)
    obs = task.get_policy_observation(env.physics)
    down = obs[16:32]
    # Ray 0 at radius 1.0 points +x and lands in the 1 m deep trench:
    # (0.52 + 1.0) / 2.0.
    assert down[0] == pytest.approx(0.76, abs=0.02)
    # Ray 4 (pointing -x) lands on floor: torso height / 2 m.
    assert down[4] < 0.4


def test_flat_floor_down_rays_read_torso_height():
    env = make("corridor")
    env.reset()
    obs = env._locomotion_task.get_policy_observation(env.physics)

    assert np.allclose(obs[16:32], 0.52 / 2.0, atol=0.02)


def test_falling_into_a_trench_ends_the_episode(tmp_path):
    path = write_variant(tmp_path, "gap", "width: 0.5", "width: 3.0")
    env = make_environment(difficulty=path, embodiment="ant", seed=0)
    env.reset()
    teleport(env, 0.0, 0.0)
    timestep = step_zero(env, 200)
    metrics = env._locomotion_task.get_metrics(env.physics)

    assert timestep.last()
    assert metrics["termination_reason"] == "fell_in_gap"
    assert not metrics["success"]


def test_trench_edge_contact_is_allowed():
    env = make("gap")
    env.reset()
    task = env._locomotion_task
    nonfoot = next(iter(task._walker_nonfoot_geomids))
    floor = next(iter(task._ground_geomids))

    class Contact:
        geom1, geom2 = nonfoot, floor

        def __init__(self, pos):
            self.pos = np.asarray(pos)

    assert not task._is_disallowed_contact(Contact([0.3, 0.0, 0.0]))   # at the lip
    assert task._is_disallowed_contact(Contact([-3.0, 0.0, 0.0]))      # lying on open floor


def test_hold_rule_needs_consecutive_steps():
    env = make("hold")
    env.reset()
    task = env._locomotion_task
    teleport(env, 5.0, 0.0, 0.02)
    timestep = step_zero(env, 10)

    assert not timestep.last()
    assert not task._success
    assert task._hold_count >= 9

    timestep = step_zero(env, 30)
    assert timestep.last()
    assert task._success
    assert task.get_metrics(env.physics)["termination_reason"] == "finish"


def test_leaving_the_goal_resets_the_hold():
    env = make("hold")
    env.reset()
    task = env._locomotion_task
    teleport(env, 5.0, 0.0, 0.02)
    step_zero(env, 10)
    teleport(env, 0.0, 0.0, 0.02)
    step_zero(env, 1)

    assert task._hold_count == 0


def test_waypoints_in_order():
    env = make("waypoints")
    env.reset()
    task = env._locomotion_task
    arena = task._arena

    assert arena.goal_cell == (1, 0) and arena.final_cell == (0, 1)

    teleport(env, 5.0, 0.0, 0.02)
    timestep = step_zero(env)
    assert timestep.reward == pytest.approx(1.0)
    assert arena.goal_cell == (1, 1)
    assert not timestep.last()

    teleport(env, 5.0, 5.0, 0.02)
    step_zero(env)
    assert arena.goal_cell == (0, 1)

    teleport(env, 0.0, 5.0, 0.02)
    timestep = step_zero(env)
    metrics = task.get_metrics(env.physics)

    assert timestep.last() and task._success
    assert metrics["waypoints_reached"] == 3 == metrics["waypoint_count"]


def test_skipping_ahead_does_not_count():
    env = make("waypoints")
    env.reset()
    teleport(env, 0.0, 5.0, 0.02)  # the last waypoint, out of order
    timestep = step_zero(env)

    assert timestep.reward == 0.0
    assert env._locomotion_task._target_index == 0


def test_route_waypoints_steer_round_the_wall():
    env = make("route")
    env.reset()
    task = env._locomotion_task

    assert task._steer_cell in ((-1, 1), (-1, -1))
    obs = task.get_policy_observation(env.physics)
    # Facing +x, the next route cell is to the left or right, not ahead.
    assert abs(obs[-2]) < 0.05
    assert abs(obs[-1]) == pytest.approx(0.5, abs=0.02)


def test_mixture_cycles_courses_and_switches_features():
    env = make("mixture")
    task = env._locomotion_task
    seen = []
    sizes = set()

    for _ in range(8):
        env.reset()
        seen.append(task.course_id)
        sizes.add(task.get_policy_observation(env.physics).shape)
        arena = task._arena

        if task.course_id == "gap":
            assert arena.active_gap_rects
            assert arena.surface_height(0.0, 0.0) < 0
        else:
            assert not arena.active_gap_rects
            assert arena.surface_height(0.0, 0.0) >= 0

        if task.course_id == "corridor":
            assert len(arena._closed_segments) == 6

    # Weights 1:1:2 give obstacle twice per cycle of four.
    assert seen.count("obstacle") == 4
    assert seen.count("corridor") == seen.count("gap") == 2
    assert sizes == {(34,)}


def test_mixture_rejects_mismatched_sensors(tmp_path):
    other = write_variant(tmp_path, "gap", "ray_count: 16", "ray_count: 8", name="gap8")
    mixture = tmp_path / "mix.yaml"
    mixture.write_text(f"mixture:\n  courses:\n    - {{path: {course('corridor')}}}\n    - {{path: {other}}}\n")

    with pytest.raises(ValueError, match="ray_count"):
        load_course_config(str(mixture))


def test_metrics_name_the_course():
    env = make("corridor")
    env.reset()
    metrics = env._locomotion_task.get_metrics(env.physics)

    assert metrics["course_id"] == "corridor"
    assert (metrics["start_i"], metrics["start_j"]) == (-1, 0)
    assert (metrics["goal_i"], metrics["goal_j"]) == (1, 0)


def test_template_is_a_valid_course():
    template = Path(__file__).resolve().parents[1] / "docs" / "course_template.yaml"
    config = load_course_config(str(template))

    assert config.course_id == "S03_corner_left"
    env = make_environment(difficulty=str(template), embodiment="ant", seed=0)
    env.reset()


def test_random_start_never_lands_in_a_sealed_room(tmp_path):
    # Seal cell (2, 2) off completely; a random start must never pick it.
    path = write_variant(
        tmp_path,
        "offsets",
        "  goal_offsets: [[1, 0], [0, 1], [-1, 0], [0, -1]]",
        "  closed_walls: [[[2, 2], [1, 2]], [[2, 2], [2, 1]]]\n  fixed_goal: [0, 0]",
    )
    env = make_environment(difficulty=path, embodiment="ant", seed=0)

    for _ in range(40):
        env.reset()
        assert env._locomotion_task._start_cell != (2, 2)


def test_rays_turn_with_the_ant_by_default():
    """Same corridor, two headings: in body frame the reading follows the ant."""
    assert load_course_config(course("corridor")).sensor_frame == "body"

    env = make("corridor")
    env.reset()
    task = env._locomotion_task
    ahead = task.get_policy_observation(env.physics)

    # Turn the ant to face +y (into the corridor wall).
    task._walker.set_pose(env.physics, position=[-5.0, 0.0, 0.0],
                          quaternion=[np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    env.physics.forward()
    turned = task.get_policy_observation(env.physics)

    # Ray 0 is "straight ahead": open corridor before, wall after the turn.
    assert ahead[0] == pytest.approx(1.0)
    assert turned[0] == pytest.approx((2.5 - 0.06) / 5.0, abs=0.02)
    # Ray 4 is "to the left": wall before, back down the corridor after.
    assert ahead[4] == pytest.approx((2.5 - 0.06) / 5.0, abs=0.02)
    assert turned[4] == pytest.approx(1.0)


def test_world_frame_is_still_available(tmp_path):
    path = write_variant(tmp_path, "corridor", "  ray_length: 5.0", "  ray_length: 5.0\n  frame: world")
    env = make_environment(difficulty=path, embodiment="ant", seed=0)
    env.reset()
    task = env._locomotion_task
    task._walker.set_pose(env.physics, position=[-5.0, 0.0, 0.0],
                          quaternion=[np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    env.physics.forward()
    obs = task.get_policy_observation(env.physics)

    # World frame: ray 0 still points +x, down the open corridor.
    assert obs[0] == pytest.approx(1.0)


# --- facing rule ----------------------------------------------------------------


def _facing_course(tmp_path, tolerance=30):
    return write_variant(
        tmp_path,
        "hold",
        "  hold_steps: 20",
        f"  hold_steps: 5\n  facing: travel\n  facing_tolerance: {tolerance}",
        name="facing",
    )


def face(env, x, y, yaw_deg):
    yaw = np.deg2rad(yaw_deg)
    task = env._locomotion_task
    task._walker.set_pose(env.physics, position=[x, y, 0.02], quaternion=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    env.physics.forward()


def test_facing_fields_parse(tmp_path):
    config = load_course_config(_facing_course(tmp_path, 45))

    assert (config.facing, config.facing_tolerance) == ("travel", 45.0)

    with pytest.raises(ValueError, match="facing"):
        load_course_config(write_variant(tmp_path, "hold", "  hold_steps: 20", "  facing: backwards", name="bad"))

    with pytest.raises(ValueError, match="facing_tolerance"):
        load_course_config(_facing_course(tmp_path, 0))


def test_arriving_backwards_does_not_count(tmp_path):
    env = make_environment(difficulty=_facing_course(tmp_path), embodiment="ant", seed=0)
    env.reset()
    task = env._locomotion_task

    # Goal is +x of the start, so travel heading is 0 degrees. Sit on the goal
    # facing the wrong way.
    face(env, 5.0, 0.0, 180)
    timestep = step_zero(env, 20)

    assert not timestep.last()
    assert not task._success
    assert task.heading_error(env.physics) > 150

    face(env, 5.0, 0.0, 10)
    timestep = step_zero(env, 20)

    assert timestep.last() and task._success
    assert task.get_metrics(env.physics)["heading_error"] < 30


def test_numeric_facing_target(tmp_path):
    path = write_variant(tmp_path, "hold", "  hold_steps: 20", "  hold_steps: 3\n  facing: 90", name="north")
    env = make_environment(difficulty=path, embodiment="ant", seed=0)
    env.reset()
    task = env._locomotion_task

    face(env, 5.0, 0.0, 0)
    assert not step_zero(env, 10).last()

    face(env, 5.0, 0.0, 90)
    assert step_zero(env, 10).last() and task._success


def test_no_facing_rule_reports_no_heading_error():
    env = make("hold")
    env.reset()

    assert env._locomotion_task.get_metrics(env.physics)["heading_error"] is None


def test_every_course_in_the_repo_loads():
    root = Path(__file__).resolve().parents[1] / "configs" / "environments"

    for path in sorted(root.rglob("*.yaml")):
        load_course_config(str(path))


def test_tracking_cameras_follow_the_ant_above_the_walls():
    env = make("corridor")
    env.reset()
    physics = env.physics
    names = [physics.model.id2name(i, "camera") for i in range(physics.model.ncam)]

    assert "walker/track_top" in names and "walker/track_high" in names

    teleport(env, 3.0, 1.0)
    physics.forward()
    top = physics.named.data.cam_xpos["walker/track_top"]
    high = physics.named.data.cam_xpos["walker/track_high"]

    # Above the 3 m walls, centred on / behind the ant wherever it goes.
    assert top[2] > 3.0 and high[2] > 3.0
    assert top[0] == pytest.approx(3.0, abs=0.5) and top[1] == pytest.approx(1.0, abs=0.5)
    assert high[1] < top[1] - 4.0
    assert physics.render(height=48, width=64, camera_id="walker/track_high").shape == (48, 64, 3)


# --- termination and facing reward options ------------------------------------------


def test_nonfoot_contact_termination_can_be_turned_off(tmp_path):
    path = write_variant(tmp_path, "gap", "  fall_height: -0.75", "  fall_height: -0.75\n  nonfoot_contact: false", name="soft")
    config = load_course_config(path)
    env = make_environment(difficulty=path, embodiment="ant", seed=0)
    env.reset()
    task = env._locomotion_task

    assert config.nonfoot_contact_termination is False
    assert task._contact_termination is False

    # Dropped upside down onto open floor (the pose offset is rotated with
    # the body, hence z 1.2 for a torso ~0.6 m up): would end the episode
    # by default, not here.
    task._walker.set_pose(env.physics, position=[-3.0, 0.0, 1.2], quaternion=[0, 1, 0, 0])
    env.physics.forward()
    assert not step_zero(env, 40).last()

    default = make("gap")
    default.reset()
    default._locomotion_task._walker.set_pose(default.physics, position=[-3.0, 0.0, 1.2], quaternion=[0, 1, 0, 0])
    default.physics.forward()
    timestep = step_zero(default, 40)
    assert timestep.last()
    assert default._locomotion_task.get_metrics(default.physics)["termination_reason"] == "nonfoot_ground_contact"


def test_falling_into_the_trench_still_ends_without_contact_termination(tmp_path):
    path = write_variant(tmp_path, "gap", "width: 0.5", "width: 3.0", name="wide")
    text = Path(path).read_text().replace("  fall_height: -0.75", "  fall_height: -0.75\n  nonfoot_contact: false")
    Path(path).write_text(text)
    env = make_environment(difficulty=path, embodiment="ant", seed=0)
    env.reset()
    teleport(env, 0.0, 0.0)
    timestep = step_zero(env, 200)

    assert timestep.last()
    assert env._locomotion_task.get_metrics(env.physics)["termination_reason"] == "fell_in_gap"


def test_facing_reward_pays_for_turning_towards_the_target(tmp_path):
    path = write_variant(
        tmp_path, "hold", "  hold_steps: 20",
        "  hold_steps: 20\n  facing: 0", name="facing_reward",
    )
    Path(path).write_text(Path(path).read_text().replace("  finish_bonus: 10.0", "  finish_bonus: 10.0\n  facing_weight: 2.0"))
    env = make_environment(difficulty=path, embodiment="ant", seed=0)
    env.reset()
    task = env._locomotion_task

    face(env, -3.0, 3.0, 180)
    step_zero(env)  # sets the first potential
    face(env, -3.0, 3.0, 90)
    toward = task._facing_term(env.physics)
    face(env, -3.0, 3.0, 180)
    away = task._facing_term(env.physics)

    # cos goes 0 -> -1 -> 0: turning towards pays about +2, away about -2.
    assert toward == pytest.approx(2.0 * (0.99 * 0.0 - (-1.0)), abs=0.05)
    assert away == pytest.approx(2.0 * (0.99 * -1.0 - 0.0), abs=0.05)


def test_facing_reward_needs_a_facing_target(tmp_path):
    path = write_variant(tmp_path, "hold", "  finish_bonus: 10.0", "  finish_bonus: 10.0\n  facing_weight: 1.0", name="nofacing")

    with pytest.raises(ValueError, match="facing_weight needs grid.facing"):
        load_course_config(path)


# --- curriculum ------------------------------------------------------------------------


REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "environments"


def test_partition_handles_nested_trenches():
    outer = (-5.0, 5.0, -5.0, 5.0)
    wide = (-2.5, 2.5, -0.25, 0.25)
    narrow = (-2.5, 2.5, -0.15, 0.15)
    pieces = course_layout.partition_rects(outer, [wide, narrow])

    def area(rects):
        return sum((r[1] - r[0]) * (r[3] - r[2]) for r in rects)

    assert area(pieces[frozenset()]) == pytest.approx(100.0 - 5.0 * 0.5)
    assert area(pieces[frozenset({0, 1})]) == pytest.approx(5.0 * 0.3)  # inside both
    assert area(pieces[frozenset({0})]) == pytest.approx(5.0 * 0.2)     # the band only the wide one covers
    assert course_layout.subtract_rects(outer, [wide, narrow]) == pieces[frozenset()]


def test_mixture_of_trench_widths_opens_the_right_one():
    env = make_environment(difficulty=str(REPO_CONFIGS / "curriculum" / "S10_mixture.yaml"), embodiment="ant", seed=0)
    task = env._locomotion_task
    seen = {}

    for _ in range(40):
        env.reset()
        arena = task._arena
        # Probe 0.12 m and 0.22 m off the trench centre line.
        seen[task.course_id] = (arena.surface_height(0.0, 0.12) < 0, arena.surface_height(0.0, 0.22) < 0)

        # Every filler is solid unless one of its trenches is this course's.
        for (members, _), geom in arena._gap_fillers.items():
            solid = env.physics.bind(geom).contype == 1
            assert solid == (not (members & arena._active_gaps))

    assert seen == {
        "S10_gap_020": (False, False),
        "S10_gap_030": (True, False),
        "S10_gap_040": (True, False),
        "S10_floor_gap_v2": (True, True),
    }


def test_mixture_of_door_widths_hosts_every_doorway():
    env = make_environment(difficulty=str(REPO_CONFIGS / "curriculum" / "S06_mixture.yaml"), embodiment="ant", seed=0)
    task = env._locomotion_task
    widths = {}

    for _ in range(40):
        env.reset()
        doors = task._arena._active_doors
        assert len(doors) == 1
        widths[task.course_id] = next(iter(doors))[1]

    assert widths == {"S06_door_200": 2.0, "S06_door_160": 1.6, "S06_door_140": 1.4, "S06_opening_narrow_v2": 1.2}


def _run_curriculum(env, outcomes):
    task = env._locomotion_task
    stages = []

    for success in outcomes:
        env.reset()
        stages.append((task._stage, task.course_id))
        task._success = success

    return stages


def test_curriculum_advances_on_success_and_holds_on_failure():
    path = str(REPO_CONFIGS / "curriculum" / "S06_curriculum.yaml")
    config = load_course_config(path)

    assert config.mixture_sampling == "curriculum"
    assert (config.curriculum_advance_at, config.curriculum_window, config.curriculum_review) == (0.7, 20, 0.2)

    env = make_environment(difficulty=path, embodiment="ant", seed=0)
    stages = _run_curriculum(env, [False] * 30)
    assert {s for s, _ in stages} == {0}
    assert {c for _, c in stages} == {"S06_door_200"}

    env = make_environment(difficulty=path, embodiment="ant", seed=0)
    stages = _run_curriculum(env, [True] * 200)
    # 20 successes on a stage, then the next one starts.
    assert stages[19][0] == 0 and stages[20][0] == 1
    assert stages[-1][0] == 3
    final = [c for s, c in stages if s == 3]
    # On the last stage, ~20% of episodes revisit an earlier one.
    assert 0.05 < sum(c != "S06_opening_narrow_v2" for c in final) / len(final) < 0.4

    metrics = env._locomotion_task.get_metrics(env.physics)
    assert metrics["curriculum_stage"] == 3


def test_curriculum_settings_are_validated(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "mixture:\n  sampling: uniform\n  curriculum: {window: 5}\n  courses:\n"
        f"    - {{path: {REPO_CONFIGS / 'curriculum' / 'S06_door_200.yaml'}}}\n"
    )

    with pytest.raises(ValueError, match="need sampling: curriculum"):
        load_course_config(str(bad))

    bad.write_text(
        "mixture:\n  sampling: curriculum\n  curriculum: {advance_at: 1.5}\n  courses:\n"
        f"    - {{path: {REPO_CONFIGS / 'curriculum' / 'S06_door_200.yaml'}}}\n"
    )

    with pytest.raises(ValueError, match="advance_at"):
        load_course_config(str(bad))
