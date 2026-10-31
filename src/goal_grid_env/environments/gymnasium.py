"""Gymnasium adapter.

Stable Baselines3 trains on Gymnasium-style environments. This module converts
the project dm_control composer environment through Shimmy, then flattens its
dictionary observations into the numeric vector consumed by the SAC policy.
"""

from shimmy.dm_control_compatibility import DmControlCompatibilityV0

from .factory import make_environment
from .lidar_overlay import make_lidar_scene_callback
from .wrappers import FlattenFloat32Wrapper


def make_gym_environment(
    difficulty: str = "grid_plus",
    embodiment: str = "ant",
    environment_backend: str = "goal_grid",
    seed: int | None = None,
    render_mode: str | None = None,
    render_kwargs: dict | None = None,
    render_lidar: bool = False,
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
    dm_env = make_environment(
        difficulty=difficulty,
        embodiment=embodiment,
        environment_backend=environment_backend,
        seed=seed,
        max_episode_steps=max_episode_steps,
        corridor_width=corridor_width,
        corridor_count=corridor_count,
        corridor_spacing=corridor_spacing,
        ray_count=ray_count,
        reward_mode=reward_mode,
        ray_length=ray_length,
        walker_model_version=walker_model_version,
        walker_initializer=walker_initializer,
        mocap_key=mocap_key,
        mocap_version=mocap_version,
        spawn_x_offset=spawn_x_offset,
        spawn_y=spawn_y,
        spawn_z=spawn_z,
        spawn_yaw=spawn_yaw,
        fall_height=fall_height,
        start_y_noise=start_y_noise,
        start_yaw_noise=start_yaw_noise,
        start_y_mode=start_y_mode,
        start_yaw_mode=start_yaw_mode,
        start_wall_margin=start_wall_margin,
        cell_size=cell_size,
        grid_size=grid_size,
        grid_walls=grid_walls,
        wall_probability=wall_probability,
        goal_set=goal_set,
        fixed_goal=fixed_goal,
        goal_encoding=goal_encoding,
        goal_radius=goal_radius,
        shaping_weight=shaping_weight,
        shaping_gamma=shaping_gamma,
    )

    if render_lidar and render_mode is not None:
        # Shimmy forwards render_kwargs straight into physics.render, which
        # accepts a scene_callback, so the overlay needs no wrapper support.
        scene_callback = make_lidar_scene_callback(dm_env.task)

        if scene_callback is not None:
            render_kwargs = {
                **(render_kwargs or {}),
                "scene_callback": scene_callback,
            }

    env = DmControlCompatibilityV0(
        env=dm_env,
        render_mode=render_mode,
        render_kwargs=render_kwargs,
    )

    env = FlattenFloat32Wrapper(env)

    return env
