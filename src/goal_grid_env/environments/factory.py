"""Environment factory.

The single construction point for goal-grid dm_control composer environments:
loads a course config, applies the embodiment config and any overrides, and
builds the environment.
"""

from dataclasses import replace


from .configs import apply_embodiment_config
from .goal_grid import make_goal_grid_environment
from .configs import load_course_config
from .configs import load_mixture_layouts
from .configs import validate_goal_encoding
from .configs import validate_goal_set
from .configs import validate_grid_walls
from .configs import validate_reward_mode
from .configs import validate_start_y_mode
from .configs import validate_start_yaw_mode
from .embodiments import Embodiment


def make_environment(
    difficulty: str = "grid_plus",
    embodiment: Embodiment | str = Embodiment.ANT,
    environment_backend: str = "goal_grid",
    seed: int | None = None,
    max_episode_steps: int | None = None,
    corridor_width: float | None = None,
    corridor_count: int | None = None,
    corridor_spacing: float | None = None,
    ray_count: int | None = None,
    reward_mode: str | None = None,
    ray_length: float | None = None,
    walker_model_version: str | None = None,
    walker_initializer: str | None = None,
    mocap_key: str | None = None,
    mocap_version: str | None = None,
    spawn_x_offset: float | None = None,
    spawn_y: float | None = None,
    spawn_z: float | None = None,
    spawn_yaw: float | None = None,
    fall_height: float | None = None,
    start_y_noise: float | None = None,
    start_yaw_noise: float | None = None,
    start_y_mode: str | None = None,
    start_yaw_mode: str | None = None,
    start_wall_margin: float | None = None,
    # Goal-grid options.
    cell_size: float | None = None,
    grid_size: int | None = None,
    grid_walls: str | None = None,
    wall_probability: float | None = None,
    goal_set: str | None = None,
    fixed_goal: str | None = None,
    goal_encoding: str | None = None,
    goal_radius: float | None = None,
    shaping_weight: float | None = None,
    shaping_gamma: float | None = None,
):
    if isinstance(embodiment, str):
        embodiment = Embodiment(embodiment)

    config = load_course_config(difficulty)
    config = apply_embodiment_config(config, embodiment.value)

    config_overrides = {}

    if corridor_width is not None:
        config_overrides["corridor_width"] = corridor_width

    if corridor_count is not None:
        config_overrides["corridor_count"] = corridor_count

    if corridor_spacing is not None:
        config_overrides["corridor_spacing"] = corridor_spacing

    if ray_count is not None:
        config_overrides["ray_count"] = ray_count

    if reward_mode is not None:
        config_overrides["reward_mode"] = validate_reward_mode(reward_mode)

    if ray_length is not None:
        config_overrides["ray_length"] = ray_length

    if walker_model_version is not None:
        config_overrides["walker_model_version"] = walker_model_version

    if walker_initializer is not None:
        config_overrides["walker_initializer"] = walker_initializer

    if mocap_key is not None:
        config_overrides["mocap_key"] = mocap_key

    if mocap_version is not None:
        config_overrides["mocap_version"] = mocap_version

    if spawn_x_offset is not None:
        config_overrides["spawn_x_offset"] = spawn_x_offset

    if spawn_y is not None:
        config_overrides["spawn_y"] = spawn_y

    if spawn_z is not None:
        config_overrides["spawn_z"] = spawn_z

    if spawn_yaw is not None:
        config_overrides["spawn_yaw"] = spawn_yaw

    if fall_height is not None:
        config_overrides["fall_height"] = fall_height

    if start_y_noise is not None:
        config_overrides["start_y_noise"] = start_y_noise

    if start_yaw_noise is not None:
        config_overrides["start_yaw_noise"] = start_yaw_noise

    if start_y_mode is not None:
        config_overrides["start_y_mode"] = validate_start_y_mode(
            start_y_mode
        )

    if start_yaw_mode is not None:
        config_overrides["start_yaw_mode"] = validate_start_yaw_mode(
            start_yaw_mode
        )

    if start_wall_margin is not None:
        config_overrides["start_wall_margin"] = start_wall_margin

    if cell_size is not None:
        config_overrides["cell_size"] = cell_size

    if grid_size is not None:
        config_overrides["grid_size"] = grid_size

    if grid_walls is not None:
        config_overrides["grid_walls"] = validate_grid_walls(grid_walls)

    if wall_probability is not None:
        config_overrides["wall_probability"] = wall_probability

    if goal_set is not None:
        config_overrides["goal_set"] = validate_goal_set(goal_set)

    if fixed_goal is not None:
        config_overrides["fixed_goal"] = fixed_goal

    if goal_encoding is not None:
        config_overrides["goal_encoding"] = validate_goal_encoding(
            goal_encoding
        )

    if goal_radius is not None:
        config_overrides["goal_radius"] = goal_radius

    if shaping_weight is not None:
        config_overrides["shaping_weight"] = shaping_weight

    if shaping_gamma is not None:
        config_overrides["shaping_gamma"] = shaping_gamma

    layouts = load_mixture_layouts(config, embodiment.value)

    if config_overrides:
        config = replace(config, **config_overrides)
        # Overrides apply to every course the environment hosts, so a
        # mixture cannot end up with mismatched sensors.
        layouts = tuple(replace(layout, **config_overrides) for layout in layouts)

    if not config.mixture:
        layouts = (config,)

    if environment_backend != "goal_grid":
        raise ValueError(
            f"Unknown environment backend: {environment_backend!r}. "
            "This package provides 'goal_grid' only."
        )

    return make_goal_grid_environment(
        config=config,
        embodiment=embodiment,
        seed=seed,
        max_episode_steps=max_episode_steps,
        layouts=layouts,
    )
