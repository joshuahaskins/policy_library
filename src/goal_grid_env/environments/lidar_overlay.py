"""Draw the policy's lidar rays into rendered frames.

The rays the policy sees are analytic 2D casts against the arena's wall
rectangles, not MuJoCo geometry, so they are invisible in a normal render.
This adds them to the render scene as capsule geoms, which means MuJoCo
handles perspective and occlusion and no pixel projection is needed.

The segments come from the task's own ``ray_segments``, which shares its
computation with ``get_policy_observation`` — what is drawn is what the
policy is fed.
"""

from __future__ import annotations

import numpy as np


# Green where a ray reached its full length without finding a wall, red where
# it struck one. Semi-transparent so the walker stays visible underneath.
MISS_RGBA = (0.25, 0.85, 0.35, 0.45)
HIT_RGBA = (0.95, 0.30, 0.25, 0.75)
RAY_RADIUS = 0.02
HEIGHT_OFFSET = 0.05


def make_lidar_scene_callback(
    task,
    *,
    radius: float = RAY_RADIUS,
    height_offset: float = HEIGHT_OFFSET,
    hit_rgba=HIT_RGBA,
    miss_rgba=MISS_RGBA,
):
    """Build a ``scene_callback`` for ``physics.render``.

    Returns None when the task has no ray sensor, so callers can pass the
    result through unconditionally.
    """
    if not hasattr(task, "ray_segments"):
        return None

    import mujoco

    identity = np.eye(3, dtype=np.float64).reshape(9)
    zeros = np.zeros(3, dtype=np.float64)

    def scene_callback(physics, scene):
        del physics

        try:
            segments = task.ray_segments(height_offset=height_offset)
        except Exception:  # noqa: BLE001 - a broken overlay must not stop a run
            return

        for start, end, hit in segments:
            if scene.ngeom >= scene.maxgeom:
                break

            scene.ngeom += 1
            geom = scene.geoms[scene.ngeom - 1]
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                zeros,
                zeros,
                identity,
                np.asarray(
                    hit_rgba if hit else miss_rgba,
                    dtype=np.float32,
                ),
            )
            mujoco.mjv_connector(
                geom,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                radius,
                np.asarray(start, dtype=np.float64),
                np.asarray(end, dtype=np.float64),
            )

    return scene_callback
