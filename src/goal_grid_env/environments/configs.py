"""Course and embodiment configuration loading.

The YAML files in ``configs/environments`` are the source of truth for course
geometry, reward weights, termination limits, simulation timesteps, and sensor
settings. The YAML files in ``configs/embodiments`` provide walker-specific
spawn and stability settings. This module converts those YAML values into an
immutable ``CourseConfig`` so training, evaluation, and visualization all build
the same environment unless a script explicitly passes an override.
"""

from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import course_fields, course_layout

try:
    import yaml
except ModuleNotFoundError:
    yaml = None


CONFIG_DIR = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "environments"
)


def course_config_dirs() -> tuple[Path, ...]:
    return (CONFIG_DIR,)


def find_course_config(difficulty: str) -> Path | None:
    """Resolve a course name to its YAML file.

    Accepts a bare name (``grid_plus``), a name inside a sub-folder of the
    config directory (``skills/S01_straight_open``), or a path to a YAML file.
    """
    as_path = Path(difficulty)

    if as_path.suffix in (".yaml", ".yml") and as_path.is_file():
        return as_path.resolve()

    for directory in course_config_dirs():
        candidate = directory / f"{difficulty}.yaml"

        if candidate.exists():
            return candidate

    return None


EMBODIMENT_CONFIG_DIR = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "embodiments"
)


REWARD_MODES = ("sparse", "dense")
TURN_DIRECTIONS = ("left", "right")
GRID_WALL_PRESETS = ("plus", "corner", "open", "random", "none")
MIXTURE_SAMPLING = ("round_robin", "uniform", "curriculum")
GOAL_SETS = ("cardinal", "diagonal", "all")
GOAL_ENCODINGS = ("absolute", "egocentric")


def _validate_choice(value, options, label):
    if value not in options:
        raise ValueError(
            f"Unknown {label} {value!r}; choose one of {options}."
        )

    return value


def validate_grid_walls(value: str) -> str:
    return _validate_choice(value, GRID_WALL_PRESETS, "grid wall preset")


def validate_goal_set(value: str) -> str:
    return _validate_choice(value, GOAL_SETS, "goal set")


def validate_goal_encoding(value: str) -> str:
    return _validate_choice(value, GOAL_ENCODINGS, "goal encoding")


# How the walker's lateral start position is drawn each episode.
#   "fixed"    always spawn_y.
#   "noise"    spawn_y +/- start_y_noise, the original randomization.
#   "corridor" anywhere on the start line, wall to wall, minus the clearance
#              in start_wall_margin. Sampled absolutely rather than as an
#              offset, so spawn_y does not bias which part of the line is
#              reachable.
START_Y_MODES = ("fixed", "noise", "corridor")

# How the walker's start heading is drawn each episode.
#   "fixed"     always spawn_yaw.
#   "noise"     spawn_yaw +/- start_yaw_noise, the original randomization.
#   "half_turn" spawn_yaw +/- 90 degrees: at the extreme the walker faces
#               straight across the corridor at the opposite wall, but never
#               back down the course.
START_YAW_MODES = ("fixed", "noise", "half_turn")


def validate_start_y_mode(mode: str) -> str:
    if mode not in START_Y_MODES:
        raise ValueError(
            f"Unknown start_y_mode {mode!r}; choose one of {START_Y_MODES}."
        )

    return mode


def validate_start_yaw_mode(mode: str) -> str:
    if mode not in START_YAW_MODES:
        raise ValueError(
            f"Unknown start_yaw_mode {mode!r}; choose one of "
            f"{START_YAW_MODES}."
        )

    return mode


def validate_turn_direction(direction: str) -> str:
    if direction not in TURN_DIRECTIONS:
        raise ValueError(
            f"Unknown turn direction {direction!r}; choose one of "
            f"{TURN_DIRECTIONS}."
        )

    return direction


def validate_reward_mode(mode: str) -> str:
    if mode not in REWARD_MODES:
        raise ValueError(
            f"Unknown reward mode {mode!r}; choose one of {REWARD_MODES}."
        )

    return mode


@dataclass(frozen=True)
class CourseConfig:
    length: float
    width: float
    start_x: float
    finish_margin: float

    progress_weight: float
    forward_velocity_reward_weight: float
    target_velocity: float
    finish_bonus: float
    fall_penalty: float

    fall_height: float
    max_episode_seconds: float

    # "sparse": 1.0 on reaching the finish line, 0.0 everywhere else. This is
    # the binary success signal the wider project's VLA experiments use, and
    # keeps a learned value head on the same scale as the critic. Obstacle
    # contact still ends the episode immediately; it simply returns 0.
    # "dense": the original shaped reward -- the RunThroughCorridor velocity
    # term plus finish_bonus, minus fall_penalty on obstacle contact.
    reward_mode: str = "sparse"

    # A 90-degree turn partway along the course. ``turn_at`` is the x position
    # of the corner; leave it unset for a straight corridor. The second leg
    # runs in +y ("left") or -y ("right") for ``turn_leg_length`` metres.
    turn_at: float | None = None
    turn_direction: str = "left"
    turn_leg_length: float = 0.0

    physics_timestep: float = 0.005
    control_timestep: float = 0.025
    walker_model_version: str | None = None
    walker_initializer: str = "upright"
    mocap_key: str = "CMU_077_02"
    mocap_version: str = "2019"
    spawn_x_offset: float = 0.0
    spawn_y: float = 0.0
    spawn_z: float | None = None
    spawn_yaw: float = 0.0
    start_y_noise: float = 0.0
    start_yaw_noise: float = 0.0

    # The two start-pose axes are independent: either can be randomized
    # without the other. See START_Y_MODES / START_YAW_MODES above.
    start_y_mode: str = "fixed"
    start_yaw_mode: str = "fixed"

    # Clearance kept between a sampled start position and the corridor walls,
    # in metres. It exists because a walker is a body, not a point: sampling
    # right up to the wall spawns the ant with its legs inside one. Lives with
    # the embodiment because the right value is a property of the walker.
    start_wall_margin: float = 1.0

    settle_steps: int = 0
    corridor_width: float | None = None
    corridor_count: int = 0
    corridor_spacing: float = 0.0
    wall_height: float = 3.0
    ray_count: int = 32
    ray_length: float = 8.0

    # --- goal_grid sub-project -------------------------------------------
    # Ignored by the corridor backends. See goal_grid/README.md.
    #
    # Cells are square and adjacent, so cell_size is also the centre-to-centre
    # pitch: a cardinal goal centre sits one cell_size from the spawn. This is
    # the number that decides whether the goal lands inside the critic's
    # horizon, so it is deliberately a config value and not a constant.
    cell_size: float = 5.0
    grid_size: int = 3
    # plus    corner cells sealed; cardinal goals only
    # corner  plus walls, with ONE of the two walls sealing the goal corner
    #         opened at random each episode. Exactly one route in, and which
    #         way round it goes changes every episode. This is the hard
    #         course: goal_set should be 'diagonal'.
    # open    no interior walls; every goal reachable
    # random  each interior segment present with wall_probability, resampled
    #         per episode, rejecting layouts that seal the goal off. Kept as a
    #         control; it varies difficulty as well as route, which 'corner'
    #         deliberately does not.
    grid_walls: str = "plus"
    wall_probability: float = 0.5
    # cardinal  the four arm cells
    # diagonal  the four corner cells
    # all       both
    goal_set: str = "cardinal"
    # Pin every episode to one goal instead of drawing from goal_set. Accepts
    # a direction name ("up_right") or an "i,j" pair; None means sample.
    #
    # This is what makes a fixed, nameable task: under walls 'corner' the goal
    # corner stops moving and the only thing that varies is which of its two
    # walls is open. A paper can then say "the up-right task" and mean one
    # thing. It overrides goal_set rather than filtering it, so the stratified
    # evaluation reports a single row and the balanced schedule is trivially
    # balanced.
    fixed_goal: str | None = None
    # absolute    the goal cell index, constant through the episode
    # egocentric  goal offset in the walker's heading frame, per step
    goal_encoding: str = "egocentric"
    # Success radius around the goal cell centre, in metres. Entering the
    # cell is not enough: the near edge of a neighbouring cell is only half a
    # cell_size away, which would make a cardinal goal a two-metre walk.
    goal_radius: float = 1.0
    # Potential-based shaping on distance to the goal, layered on whatever
    # reward_mode is set. 0.0 disables it.
    #
    # F(s, s') = weight * (gamma * phi(s') - phi(s)) with phi = -d / d_0.
    # Ng, Harada & Russell (1999): a potential-based term cannot change which
    # policy is optimal, so this addresses the horizon problem without
    # compromising the sparse comparison. It does change the reachable return,
    # so critic_target_max must be recomputed before an anchored run uses it.
    shaping_weight: float = 0.0
    # The gamma used inside F. Must match the agent's discount for the
    # policy-invariance guarantee to hold; it is stated here rather than read
    # from the SAC config because the environment cannot see that.
    shaping_gamma: float = 0.99
    # --- skill-library fields (see course_fields.py) ---------------------
    # meta
    course_id: str | None = None
    course_version: int | None = None
    skill: str | None = None
    description: str | None = None
    # downward rays: every course has them, so every skill sees one shape
    down_ray_count: int = 8
    down_ray_radii: tuple[float, ...] = (1.0, 1.5)
    down_ray_length: float = 2.0
    # Rays turn with the walker, so a corridor looks the same whichever way
    # it runs and a skill carries over between orientations.
    sensor_frame: str = "body"
    # start: "legacy" keeps the embodiment spawn block
    start_mode: str = "legacy"
    start_cells: tuple[tuple[int, int], ...] = ()
    start_heading: tuple[float, ...] | str = (0.0,)
    start_position_jitter: float = 0.0
    start_heading_jitter: float = 0.0
    # layout
    closed_walls: tuple = ()
    removed_walls: tuple = ()
    openings: tuple = ()
    obstacles: tuple = ()
    floor_gaps: tuple = ()
    gap_depth: float = 1.0
    # goals
    goal_offsets: tuple[tuple[int, int], ...] | None = None
    hold_steps: int = 0
    # None = position only; "travel" = face from start towards goal; or degrees
    facing: str | float | None = None
    facing_tolerance: float = 30.0
    # Potential-based reward for turning towards the facing target (needs
    # grid.facing): w * (gamma * cos(err') - cos(err)) each step.
    facing_weight: float = 0.0
    # End the episode when a non-foot body part touches the floor. Off lets
    # the walker recover from stumbles (squeezing through a doorway, a leg
    # dropping into a trench); falling into a trench still ends it.
    nonfoot_contact_termination: bool = True
    waypoints: tuple[tuple[int, int], ...] = ()
    route_waypoints: bool = False
    # generalist mixture: ((course file, weight), ...)
    mixture: tuple[tuple[str, float], ...] = ()
    mixture_sampling: str = "round_robin"
    # mixture.shared: settings imposed on every hosted course, e.g. one
    # episode clock for skill courses (25 s) mixed with a hard course (60 s).
    mixture_shared: tuple[tuple[str, Any], ...] = ()
    # sampling: curriculum -- courses are stages, easiest first. Move on when
    # the last `window` episodes of the current stage reach `advance_at`
    # success; a `review` share of episodes revisits earlier stages.
    curriculum_advance_at: float = 0.7
    curriculum_window: int = 20
    curriculum_review: float = 0.2
    source_path: str | None = None


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    section = data.get(name)

    if not isinstance(section, dict):
        raise ValueError(f"Missing or invalid '{name}' section.")

    return section


def _as_optional_float(value: Any) -> float | None:
    if value is None:
        return None

    return float(value)


def _parse_scalar(value: str) -> Any:
    value = value.strip()

    if value in ("", "null", "None", "~"):
        return None

    if value.lower() == "true":
        return True

    if value.lower() == "false":
        return False

    try:
        if any(char in value for char in (".", "e", "E")):
            return float(value)

        return int(value)
    except ValueError:
        return value.strip("'\"")


def _load_yaml(path: Path) -> dict[str, Any]:
    if yaml is not None:
        with path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file) or {}

    data: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip() or line.lstrip().startswith("#"):
                continue

            indent = len(line) - len(line.lstrip(" "))
            key, _, value = line.strip().partition(":")

            if indent == 0:
                parsed = _parse_scalar(value)

                if parsed is None and value == "":
                    current_section = {}
                    data[key] = current_section
                else:
                    data[key] = parsed
                    current_section = None
            elif current_section is not None:
                current_section[key] = _parse_scalar(value)

    return data


def load_course_config(difficulty: str) -> CourseConfig:
    path = find_course_config(difficulty)

    if path is None:
        available = ", ".join(available_difficulties()) or "none"
        raise ValueError(
            f"Unknown difficulty: {difficulty}. "
            f"Available difficulties: {available}."
        )

    data = _load_yaml(path)

    if "mixture" in data:
        return _load_mixture(data, path)

    config = _course_from_data(data)
    config = replace(config, source_path=str(path))
    course_layout.validate_course(config)

    if config.facing_weight and config.facing is None:
        raise ValueError(
            f"{path}: reward.facing_weight needs grid.facing (the heading to reward turning towards)."
        )

    return config


def _course_from_data(data: dict[str, Any]) -> CourseConfig:
    unknown = set(data) - {
        "difficulty", "embodiment", "meta", "course", "corridors", "grid",
        "start", "sensors", "reward", "termination", "simulation",
    }

    if unknown:
        raise ValueError(f"Unknown top-level section(s): {sorted(unknown)}")

    grid = data.get("grid") or {}

    if not isinstance(grid, dict):
        raise ValueError("Invalid 'grid' section.")

    course_fields.check_keys(grid, course_fields.GRID_KEYS, "grid")

    # 'course' and 'corridors' are leftovers of the corridor backend. They
    # stay readable for the original grid_* files but are optional.
    course = data.get("course") or {}
    corridors = data.get("corridors") or {}
    sensors = data.get("sensors") or {}

    if not isinstance(sensors, dict):
        raise ValueError("Invalid 'sensors' section.")

    reward = _section(data, "reward")
    termination = _section(data, "termination")
    simulation = _section(data, "simulation")
    grid_fields = _goal_grid_fields(grid)
    grid_size = grid_fields.get("grid_size", 3)
    cell_size = grid_fields.get("cell_size", 5.0)
    extent = grid_size * cell_size
    extras = course_fields.parse_grid_extras(grid, grid_size, cell_size)
    wall_height = extras.pop(
        "wall_height", float(corridors.get("wall_height", 3.0))
    )

    return CourseConfig(
        length=float(course.get("length", extent)),
        width=float(course.get("width", extent)),
        start_x=float(course.get("start_x", 0.0)),
        finish_margin=float(course.get("finish_margin", 0.0)),
        progress_weight=float(reward.get("progress_weight", 0.0)),
        forward_velocity_reward_weight=float(
            reward.get("forward_velocity_reward_weight", 1.0)
        ),
        target_velocity=float(reward["target_velocity"]),
        finish_bonus=float(reward.get("finish_bonus", 0.0)),
        fall_penalty=float(reward.get("fall_penalty", 0.0)),
        reward_mode=validate_reward_mode(reward.get("mode", "sparse")),
        turn_at=_as_optional_float(course.get("turn_at")),
        turn_direction=validate_turn_direction(
            course.get("turn_direction", "left")
        ),
        turn_leg_length=float(course.get("turn_leg_length", 0.0) or 0.0),
        fall_height=float(termination["fall_height"]),
        nonfoot_contact_termination=_as_bool(termination.get("nonfoot_contact", True), "termination.nonfoot_contact"),
        facing_weight=float(reward.get("facing_weight", 0.0)),
        max_episode_seconds=float(termination["max_episode_seconds"]),
        physics_timestep=float(simulation.get("physics_timestep", 0.005)),
        control_timestep=float(simulation.get("control_timestep", 0.025)),
        corridor_width=_as_optional_float(corridors.get("width")),
        corridor_count=int(corridors.get("count", 0) or 0),
        corridor_spacing=float(corridors.get("spacing", 0.0) or 0.0),
        wall_height=wall_height,
        ray_count=int(sensors.get("ray_count", 32) or 32),
        ray_length=float(sensors.get("ray_length", 8.0) or 8.0),
        **course_fields.parse_sensors(sensors),
        **course_fields.parse_meta(data.get("meta")),
        **course_fields.parse_start(data.get("start"), grid_size),
        **grid_fields,
        **extras,
    )


# Settings every course in a mixture must share: one environment hosts them
# all, so the observation, the episode clock and the physics must agree.
MIXTURE_SHARED_FIELDS = (
    "grid_size",
    "cell_size",
    "wall_height",
    "ray_count",
    "ray_length",
    "down_ray_count",
    "down_ray_radii",
    "down_ray_length",
    "sensor_frame",
    "goal_encoding",
    "fall_height",
    "max_episode_seconds",
    "physics_timestep",
    "control_timestep",
)


def _resolve_mixture_entry(entry: str, mixture_path: Path) -> str:
    candidates = [
        CONFIG_DIR / entry,
        mixture_path.parent / entry,
    ]

    for candidate in candidates:
        if candidate.suffix not in (".yaml", ".yml"):
            candidate = candidate.with_suffix(".yaml")

        if candidate.is_file():
            return str(candidate.resolve())

    raise ValueError(f"Mixture course {entry!r} not found next to {mixture_path} or in {CONFIG_DIR}.")


def _load_mixture(data: dict[str, Any], path: Path) -> CourseConfig:
    unknown = set(data) - {"meta", "mixture"}

    if unknown:
        raise ValueError(f"A mixture file holds only 'meta' and 'mixture'; found {sorted(unknown)}.")

    mixture = data.get("mixture")

    if not isinstance(mixture, dict):
        raise ValueError("Invalid 'mixture' section.")

    course_fields.check_keys(mixture, {"sampling", "courses", "curriculum", "shared"}, "mixture")
    shared = mixture.get("shared") or {}

    if not isinstance(shared, dict) or set(shared) - set(MIXTURE_SHARED_FIELDS):
        raise ValueError(f"mixture.shared may set only {MIXTURE_SHARED_FIELDS}; got {shared!r}.")

    shared = tuple(sorted(shared.items()))
    sampling = str(mixture.get("sampling", "round_robin"))

    if sampling not in MIXTURE_SAMPLING:
        raise ValueError(f"mixture.sampling must be one of {MIXTURE_SAMPLING}.")

    curriculum = mixture.get("curriculum") or {}

    if curriculum and sampling != "curriculum":
        raise ValueError("mixture.curriculum settings need sampling: curriculum.")

    course_fields.check_keys(curriculum, {"advance_at", "window", "review"}, "mixture.curriculum")
    curriculum_fields = {
        "curriculum_advance_at": float(curriculum.get("advance_at", 0.7)),
        "curriculum_window": int(curriculum.get("window", 20)),
        "curriculum_review": float(curriculum.get("review", 0.2)),
    }

    if not 0.0 < curriculum_fields["curriculum_advance_at"] <= 1.0:
        raise ValueError("mixture.curriculum.advance_at must be in (0, 1].")

    if curriculum_fields["curriculum_window"] < 1:
        raise ValueError("mixture.curriculum.window must be at least 1.")

    if not 0.0 <= curriculum_fields["curriculum_review"] < 1.0:
        raise ValueError("mixture.curriculum.review must be in [0, 1).")

    entries = []

    for item in mixture.get("courses") or []:
        if isinstance(item, str):
            item = {"path": item}

        if not isinstance(item, dict) or "path" not in item:
            raise ValueError("Each mixture course needs a 'path'.")

        course_fields.check_keys(item, {"path", "weight"}, "mixture.courses")
        weight = float(item.get("weight", 1.0))

        if weight <= 0:
            raise ValueError("Mixture weights must be positive.")

        entries.append((_resolve_mixture_entry(str(item["path"]), path), weight))

    if not entries:
        raise ValueError("A mixture needs at least one course.")

    layouts = [load_course_config(entry) for entry, _ in entries]

    for layout in layouts:
        if layout.mixture:
            raise ValueError("Mixtures cannot nest.")

    layouts = [_with_shared(layout, shared) for layout in layouts]

    check_mixture_compatible(layouts)
    meta = course_fields.parse_meta(data.get("meta"))

    return replace(
        layouts[0],
        mixture=tuple(entries),
        mixture_sampling=sampling,
        mixture_shared=shared,
        **curriculum_fields,
        source_path=str(path),
        course_id=meta.get("course_id") or path.stem,
        course_version=meta.get("course_version"),
        skill=meta.get("skill"),
        description=meta.get("description"),
    )


def _with_shared(layout: CourseConfig, shared) -> CourseConfig:
    if not shared:
        return layout

    values = dict(shared)

    if "max_episode_seconds" in values:
        values["max_episode_seconds"] = float(values["max_episode_seconds"])

    return replace(layout, **values)


def check_mixture_compatible(layouts) -> None:
    first = layouts[0]

    for layout in layouts[1:]:
        for field in MIXTURE_SHARED_FIELDS:
            if getattr(layout, field) != getattr(first, field):
                raise ValueError(
                    f"Mixture courses disagree on {field!r}: "
                    f"{getattr(first, field)!r} ({first.course_id or first.source_path}) vs "
                    f"{getattr(layout, field)!r} ({layout.course_id or layout.source_path})."
                )


def load_mixture_layouts(config: CourseConfig, embodiment: str | None = None) -> tuple[CourseConfig, ...]:
    """The courses an environment hosts: the course itself, or each mixture entry."""
    if not config.mixture:
        return (config,)

    layouts = tuple(_with_shared(load_course_config(entry), config.mixture_shared) for entry, _ in config.mixture)

    if embodiment is not None:
        layouts = tuple(apply_embodiment_config(layout, embodiment) for layout in layouts)

    return layouts


def _as_bool(value, label: str) -> bool:
    if isinstance(value, bool):
        return value

    raise ValueError(f"{label} must be true or false, got {value!r}.")


def _fixed_goal_text(value) -> str | None:
    """fixed_goal as text: a name ("up_right") or "i,j" for a [i, j] list."""
    if value in (None, "", "none"):
        return None

    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"fixed_goal {value!r}: expected [i, j].")

        return f"{int(value[0])},{int(value[1])}"

    return str(value)


def _goal_grid_fields(grid: dict[str, Any]) -> dict[str, Any]:
    """Parse the optional 'grid' section used by the goal_grid sub-project."""
    if not isinstance(grid, dict):
        raise ValueError("Invalid 'grid' section.")

    if not grid:
        return {}

    return {
        "cell_size": float(grid.get("cell_size", 5.0)),
        "grid_size": int(grid.get("grid_size", 3)),
        "grid_walls": validate_grid_walls(grid.get("walls", "plus")),
        "wall_probability": float(grid.get("wall_probability", 0.5)),
        "goal_set": validate_goal_set(grid.get("goal_set", "cardinal")),
        "fixed_goal": _fixed_goal_text(grid.get("fixed_goal")),
        "goal_encoding": validate_goal_encoding(
            grid.get("goal_encoding", "egocentric")
        ),
        "goal_radius": float(grid.get("goal_radius", 1.0)),
        "shaping_weight": float(grid.get("shaping_weight", 0.0)),
        "shaping_gamma": float(grid.get("shaping_gamma", 0.99)),
    }


def apply_embodiment_config(
    config: CourseConfig,
    embodiment: str,
) -> CourseConfig:
    """Apply walker-specific spawn/stability defaults to a course config."""
    path = EMBODIMENT_CONFIG_DIR / f"{embodiment}.yaml"

    if not path.exists():
        return config

    data = _load_yaml(path)
    walker = data.get("walker") or {}
    spawn = data.get("spawn") or {}
    stability = data.get("stability") or {}

    if not isinstance(walker, dict):
        raise ValueError("Invalid 'walker' section.")

    if not isinstance(spawn, dict):
        raise ValueError("Invalid 'spawn' section.")

    if not isinstance(stability, dict):
        raise ValueError("Invalid 'stability' section.")

    overrides: dict[str, Any] = {}

    if walker.get("model_version") is not None:
        overrides["walker_model_version"] = str(walker["model_version"])

    if walker.get("initializer") is not None:
        overrides["walker_initializer"] = str(walker["initializer"])

    if walker.get("mocap_key") is not None:
        overrides["mocap_key"] = str(walker["mocap_key"])

    if walker.get("mocap_version") is not None:
        overrides["mocap_version"] = str(walker["mocap_version"])

    spawn_key_map = {
        "x_offset": "spawn_x_offset",
        "y": "spawn_y",
        "yaw": "spawn_yaw",
        "start_y_noise": "start_y_noise",
        "start_yaw_noise": "start_yaw_noise",
        "start_wall_margin": "start_wall_margin",
    }

    for yaml_key, config_key in spawn_key_map.items():
        if yaml_key in spawn and spawn[yaml_key] is not None:
            overrides[config_key] = float(spawn[yaml_key])

    if spawn.get("start_y_mode") is not None:
        overrides["start_y_mode"] = validate_start_y_mode(
            str(spawn["start_y_mode"])
        )

    if spawn.get("start_yaw_mode") is not None:
        overrides["start_yaw_mode"] = validate_start_yaw_mode(
            str(spawn["start_yaw_mode"])
        )

    if "z" in spawn:
        overrides["spawn_z"] = (
            None
            if spawn["z"] is None
            else float(spawn["z"])
        )

    if stability.get("terminate_at_height") is not None:
        overrides["fall_height"] = float(stability["terminate_at_height"])

    if stability.get("settle_steps") is not None:
        overrides["settle_steps"] = int(stability["settle_steps"])

    if not overrides:
        return config

    return replace(config, **overrides)


def available_difficulties() -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                path.stem
                for directory in course_config_dirs()
                for path in directory.glob("*.yaml")
            }
        )
    )

