"""Simulated video of training and evaluation episodes.

A gymnasium wrapper renders the MuJoCo scene while an episode runs and writes
an mp4 when it ends. It records either on a schedule (every Nth training
episode) or when armed (the next K evaluation episodes), so the same wrapper
serves both. Each frame puts the cameras side by side under a one-line
caption: course, episode, step, and how the episode ended.

Rendering is the expensive part of a run, so it only happens on episodes that
are being recorded. On a headless Linux server set ``MUJOCO_GL=egl`` (the
launcher does this for you).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

DEFAULT_CAMERAS = ("grid_overhead", "walker/track_high")


def _font():
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, 14)
        except OSError:
            continue

    return ImageFont.load_default()


class VideoRecorder(gym.Wrapper):
    """Record selected episodes of a goal-grid gymnasium env to mp4."""

    CAPTION_HEIGHT = 22

    def __init__(
        self,
        env,
        directory: Path,
        *,
        prefix: str,
        every_episodes: int = 0,
        cameras=DEFAULT_CAMERAS,
        width: int = 480,
        height: int = 360,
        fps: int = 20,
        lidar: bool = False,
        wandb_key: str | None = None,
    ):
        super().__init__(env)
        self.directory = Path(directory)
        self.prefix = prefix
        self.every_episodes = int(every_episodes)
        self.cameras = tuple(cameras)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.lidar = bool(lidar)
        self.wandb_key = wandb_key
        self.episode = 0
        self.timesteps = 0
        self.tag = ""
        # Extra caption text, set by the caller each step (e.g. the chosen skill).
        self.label = ""
        self.saved: list[Path] = []
        self._armed = 0
        self._recording = False
        self._frames: list[np.ndarray] = []
        self._step_in_episode = 0
        self._frame_every = 1
        self._font = None

    # -- control -------------------------------------------------------

    def arm(self, episodes: int, tag: str = "") -> None:
        """Record the next ``episodes`` episodes, whatever the schedule says."""
        self._armed = int(episodes)
        self.tag = tag

    def set_timesteps(self, timesteps: int) -> None:
        """Training step count, used in file names."""
        self.timesteps = int(timesteps)

    # -- gym API -------------------------------------------------------

    def reset(self, **kwargs):
        if self._recording and self._frames:
            # Episode cut short by a reset (e.g. evaluation started over).
            self._finish({})

        observation, info = self.env.reset(**kwargs)
        self.episode += 1
        scheduled = self.every_episodes > 0 and self.episode % self.every_episodes == 0
        self._recording = self._armed > 0 or scheduled

        if self._armed > 0:
            self._armed -= 1

        self._frames = []
        self._step_in_episode = 0

        if self._recording:
            control = float(self._dm_env().control_timestep())
            self._frame_every = max(1, int(round(1.0 / (self.fps * control))))
            self._capture(info={})

        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._step_in_episode += 1

        if self._recording:
            done = terminated or truncated

            if done or self._step_in_episode % self._frame_every == 0:
                self._capture(info=info if done else {})

            if done:
                self._finish(info)

        return observation, reward, terminated, truncated, info

    def close(self):
        if self._recording and self._frames:
            self._finish({})

        return super().close()

    # -- rendering -----------------------------------------------------

    def _dm_env(self):
        env = self.env.unwrapped

        return getattr(env, "_env", env)

    def _render_camera(self, physics, camera):
        kwargs = {}

        if self.lidar and camera == "grid_overhead":
            from goal_grid_env.environments.lidar_overlay import make_lidar_scene_callback

            callback = make_lidar_scene_callback(self._dm_env().task)

            if callback is not None:
                kwargs["scene_callback"] = callback

        return physics.render(height=self.height, width=self.width, camera_id=camera, **kwargs)

    def _capture(self, info: dict[str, Any]) -> None:
        from PIL import Image, ImageDraw

        dm_env = self._dm_env()
        physics = dm_env.physics
        panels = [self._render_camera(physics, camera) for camera in self.cameras]
        image = np.concatenate(panels, axis=1)
        caption = Image.new("RGB", (image.shape[1], self.CAPTION_HEIGHT), (18, 18, 24))
        task = dm_env.task
        text = f"{getattr(task, 'course_id', '')}  ep {self.episode}  step {self._step_in_episode}"

        if self.timesteps:
            text += f"  (train step {self.timesteps})"

        if self.label:
            text += f"  [{self.label}]"

        if info:
            result = "success" if info.get("success") else str(info.get("termination_reason", "end"))
            text += f"  -> {result}"

        if self._font is None:
            self._font = _font()

        ImageDraw.Draw(caption).text((8, 3), text, fill=(235, 235, 240), font=self._font)
        frame = np.concatenate([np.asarray(caption), image], axis=0)
        self._frames.append(frame)

    def _finish(self, info: dict[str, Any]) -> None:
        import imageio.v2 as imageio

        self._recording = False

        if not self._frames:
            return

        self.directory.mkdir(parents=True, exist_ok=True)
        parts = [self.prefix]

        if self.tag and self.tag != self.prefix:
            parts.append(self.tag)

        if self.timesteps:
            parts.append(f"step{self.timesteps:08d}")

        parts.append(f"ep{self.episode:05d}")

        if info:
            parts.append("success" if info.get("success") else str(info.get("termination_reason", "end")))

        path = self.directory / ("_".join(parts) + ".mp4")
        imageio.mimwrite(path, self._frames, fps=self.fps, macro_block_size=1)
        self._frames = []
        self.saved.append(path)

        if self.wandb_key:
            try:
                import wandb

                if wandb.run is not None:
                    wandb.log({self.wandb_key: wandb.Video(str(path), format="mp4")}, step=self.timesteps or None)
            except Exception:  # pragma: no cover - logging must never kill a run
                pass


def recorder_from_config(env, directory: Path, prefix: str, video: dict[str, Any], *, every_episodes: int = 0, wandb_key=None):
    return VideoRecorder(
        env,
        directory,
        prefix=prefix,
        every_episodes=every_episodes,
        cameras=video.get("cameras", DEFAULT_CAMERAS),
        width=int(video.get("width", 480)),
        height=int(video.get("height", 360)),
        fps=int(video.get("fps", 20)),
        lidar=bool(video.get("lidar", False)),
        wandb_key=wandb_key,
    )
