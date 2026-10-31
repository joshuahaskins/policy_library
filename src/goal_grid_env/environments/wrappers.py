"""Observation/action wrappers for Stable Baselines3.

dm_control exposes dictionary observations and often uses float64 action
spaces. Stable Baselines3 SAC expects a single numeric observation vector and a
Gymnasium-compatible action space. ``FlattenFloat32Wrapper`` is therefore the
policy input boundary for the project: anything included here is visible to the
learned policy, and anything excluded here is only available for metrics,
rendering, or debugging.
"""

import gymnasium as gym
import numpy as np


DEFAULT_TASK_METRICS = {
    "x_position": 0.0,
    "y_position": 0.0,
    "z_position": 0.0,
    "min_x_position": 0.0,
    "max_x_position": 0.0,
    "distance_from_start": 0.0,
    "forward_distance": 0.0,
    "forward_velocity": 0.0,
    "completion": 0.0,
    "success": False,
    "obstacle_contact": False,
    "start_x": 0.0,
    "start_y": 0.0,
    "start_z": 0.0,
    "start_yaw": 0.0,
    "termination_reason": None,
    "episode_seconds": 0.0,
}


class FlattenFloat32Wrapper(gym.Wrapper):
    """
    Flattens dm_control Dict observations into a single float32 vector
    and exposes the continuous action space as float32.
    """

    def __init__(self, env, exclude_image_observations: bool = True):
        super().__init__(env)

        if not isinstance(env.observation_space, gym.spaces.Dict):
            raise TypeError(
                "FlattenFloat32Wrapper expects a Dict observation space."
            )

        self._obs_keys = []
        self.observation_slices = {}
        self._task_observation_size = self._task_policy_observation_size()

        obs_size = 0

        for key, space in env.observation_space.spaces.items():
            if (
                exclude_image_observations
                and len(space.shape) >= 3
            ):
                continue

            self._obs_keys.append(key)
            space = env.observation_space.spaces[key]
            size = int(np.prod(space.shape))
            self.observation_slices[key] = slice(obs_size, obs_size + size)
            obs_size += size

        if self._task_observation_size:
            self.observation_slices["task"] = slice(
                obs_size,
                obs_size + self._task_observation_size,
            )
            obs_size += self._task_observation_size

        if obs_size == 0:
            raise ValueError(
                "No non-image observations were available to flatten."
            )

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float32,
        )

        old_action_space = env.action_space

        self.action_space = gym.spaces.Box(
            low=np.asarray(
                old_action_space.low,
                dtype=np.float32,
            ),
            high=np.asarray(
                old_action_space.high,
                dtype=np.float32,
            ),
            shape=old_action_space.shape,
            dtype=np.float32,
        )

    def _dm_task_and_physics(self):
        dm_env = getattr(self.env, "_env", None)

        if dm_env is None:
            return None, None

        task = getattr(dm_env, "_locomotion_task", None)

        if task is None:
            task = getattr(dm_env, "task", None)

        if task is None:
            task = getattr(dm_env, "_task", None)

        physics = getattr(dm_env, "physics", None)

        return task, physics

    def _task_policy_observation_size(self):
        task, _ = self._dm_task_and_physics()

        if task is None:
            return 0

        return int(getattr(task, "policy_observation_size", 0) or 0)

    def _task_policy_observation(self):
        task, physics = self._dm_task_and_physics()

        if (
            task is None
            or physics is None
            or not hasattr(task, "get_policy_observation")
        ):
            return None

        return np.asarray(
            task.get_policy_observation(physics),
            dtype=np.float32,
        ).reshape(-1)

    def _flatten_obs(self, obs):
        parts = []

        # POLICY INPUT: these are the numeric dm_control observation entries
        # that become the first slice of the learned policy's input vector.
        for key in self._obs_keys:
            value = np.asarray(
                obs[key],
                dtype=np.float32,
            ).reshape(-1)

            # Empty observations are harmless; skip them.
            if value.size > 0:
                parts.append(value)

        task_obs = self._task_policy_observation()

        if task_obs is not None and task_obs.size > 0:
            # POLICY INPUT: project-level task observations, currently the
            # normalized corridor ray distances, are appended after dm_control.
            parts.append(task_obs)

        return np.concatenate(parts).astype(
            np.float32,
            copy=False,
        )

    def _task_metrics(self):
        metrics = dict(DEFAULT_TASK_METRICS)

        for index in range(self._task_observation_size):
            metrics[f"ray_{index:02d}"] = 1.0

        task, physics = self._dm_task_and_physics()

        if task is None or physics is None:
            return metrics

        get_metrics = getattr(task, "get_metrics", None)

        if get_metrics is None:
            return metrics

        task_metrics = get_metrics(physics)

        if task_metrics:
            metrics.update(task_metrics)

        return metrics

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info.update(self._task_metrics())

        return self._flatten_obs(obs), info

    def step(self, action):
        # Underlying dm_control environment may expect float64.
        dm_action = np.asarray(
            action,
            dtype=self.env.action_space.dtype,
        )

        obs, reward, terminated, truncated, info = self.env.step(
            dm_action
        )
        metrics = self._task_metrics()

        if truncated and metrics["termination_reason"] is None:
            metrics["termination_reason"] = "time_limit"

        info.update(metrics)

        return (
            self._flatten_obs(obs),
            reward,
            terminated,
            truncated,
            info,
        )
