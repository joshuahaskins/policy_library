"""Per-episode start position and heading sampling.

Both environment backends randomize the start pose the same way, but they
know about obstacles differently: the built-in corridor has explicit wall
rectangles, while the locomotion course only knows its width at a given x. So
the sampling policy lives here and the obstacle test is injected, rather than
each backend growing its own copy of the same three modes.

The two axes are deliberately independent. Lateral spread and heading spread
probe different things -- where on the start line the walker begins, and which
way it is pointing -- and being able to turn on one without the other is what
makes it possible to attribute a change in performance to one of them.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


# Half of the "half turn" in START_YAW_MODES. At this extreme the walker faces
# straight across the corridor at the opposite wall; anything beyond it would
# point back down the course, which is not what the mode is for.
MAX_START_YAW = np.pi / 2.0

# Rejection-sampling budget for a clear start position. Generous enough that a
# course with a genuinely reachable start line will never exhaust it, small
# enough that an impossible one fails fast and says so.
START_SAMPLE_ATTEMPTS = 20


def start_y_bounds(config) -> tuple[float, float]:
    """The span of the start line that ``corridor`` mode samples from.

    The corridor is centred on y=0, so the walls sit at +/- width/2 and the
    margin keeps the walker's body clear of them. A margin wider than the
    corridor collapses the range onto the centreline rather than inverting it.
    """
    half_width = float(config.width) / 2.0
    margin = max(0.0, float(config.start_wall_margin))
    reach = max(0.0, half_width - margin)

    return -reach, reach


def sample_start_y(
    config,
    random_state,
    is_clear: Callable[[float], bool] | None = None,
) -> tuple[float, bool]:
    """Draw a lateral start position, returning ``(y, exhausted_attempts)``.

    Rejection sampling rather than a clamped range: on the hard course the
    obstacle sections sit inside the corridor, and a start point buried in one
    terminates the episode on its first step. Silently burning episodes that
    way would depress the success rate for reasons nothing in the logs would
    explain, so an exhausted budget is reported back to the caller.
    """
    low, high = start_y_bounds(config)

    if high <= low:
        return float(config.spawn_y), False

    for _ in range(START_SAMPLE_ATTEMPTS):
        candidate = float(random_state.uniform(low, high))

        if is_clear is None or is_clear(candidate):
            return candidate, False

    return float(config.spawn_y), True


def sample_start_pose(
    config,
    random_state,
    is_clear: Callable[[float], bool] | None = None,
) -> tuple[float, float, bool]:
    """Resolve this episode's ``(spawn_y, spawn_yaw, exhausted_attempts)``.

    Both returned values are absolute positions in the course frame, not
    offsets. Callers that shift a walker already placed at the configured base
    pose must subtract ``config.spawn_y`` themselves.
    """
    spawn_y = float(config.spawn_y)
    spawn_yaw = float(config.spawn_yaw)
    exhausted = False

    y_mode = config.start_y_mode
    yaw_mode = config.start_yaw_mode
    y_noise = max(0.0, float(config.start_y_noise))
    yaw_noise = max(0.0, float(config.start_yaw_noise))

    if y_mode == "corridor":
        spawn_y, exhausted = sample_start_y(config, random_state, is_clear)
    elif y_mode == "noise" and y_noise > 0.0:
        spawn_y += float(random_state.uniform(-y_noise, y_noise))

    if yaw_mode == "half_turn":
        spawn_yaw += float(
            random_state.uniform(-MAX_START_YAW, MAX_START_YAW)
        )
    elif yaw_mode == "noise" and yaw_noise > 0.0:
        spawn_yaw += float(random_state.uniform(-yaw_noise, yaw_noise))

    return spawn_y, spawn_yaw, exhausted


def warn_sampling_exhausted(config) -> str:
    return (
        f"start_y_mode='corridor': no clear start position found in "
        f"{START_SAMPLE_ATTEMPTS} attempts on this course; falling back to "
        f"spawn_y={config.spawn_y}. Check start_wall_margin against the "
        f"course width."
    )
