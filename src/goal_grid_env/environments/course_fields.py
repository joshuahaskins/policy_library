"""Parsing and static checks for the skill-library course fields.

These are the course-file sections added for the skill library: ``meta``,
``start``, the new ``grid`` keys (explicit walls, openings, obstacles, floor
gaps, goal offsets, hold rule, waypoints) and the downward-ray ``sensors``
keys. Everything here works on plain YAML data and returns plain tuples, so
the frozen ``CourseConfig`` stays hashable and ``dataclasses.asdict`` still
gives a JSON-friendly record of the run.

Conventions (shared with the plan doc's field reference): cells are (i, j)
with (0, 0) the centre cell; a wall segment is the pair of cells it
separates; lengths are metres, angles degrees with 0 = +x.
"""

from __future__ import annotations

from typing import Any

from . import goal_grid_geometry as geometry

Cell = tuple[int, int]
Segment = tuple[Cell, Cell]

GRID_KEYS = frozenset(
    {
        # existing
        "cell_size",
        "grid_size",
        "walls",
        "wall_probability",
        "goal_set",
        "fixed_goal",
        "goal_encoding",
        "goal_radius",
        "shaping_weight",
        "shaping_gamma",
        # new
        "wall_height",
        "closed_walls",
        "removed_walls",
        "openings",
        "obstacles",
        "floor_gaps",
        "gap_depth",
        "goal_offsets",
        "hold_steps",
        "waypoints",
        "route_waypoints",
        "facing",
        "facing_tolerance",
    }
)
START_KEYS = frozenset({"cell", "heading", "position_jitter", "heading_jitter"})
META_KEYS = frozenset({"id", "version", "skill", "description"})
SENSOR_KEYS = frozenset(
    {
        "ray_count",
        "ray_length",
        "down_ray_count",
        "down_ray_radii",
        "down_ray_length",
        "frame",
    }
)
HEADING_MODES = ("random", "toward_goal", "away_from_goal")
SENSOR_FRAMES = ("world", "body")
GAP_CROSSINGS = ("x", "y")

# Downward rays are on for every course by default, so every skill sees the
# same observation whether or not its course has a floor gap.
DEFAULT_DOWN_RAY_COUNT = 8
DEFAULT_DOWN_RAY_RADII = (1.0, 1.5)
DEFAULT_DOWN_RAY_LENGTH = 2.0


def check_keys(section: dict[str, Any], allowed, name: str) -> None:
    unknown = set(section) - set(allowed)

    if unknown:
        raise ValueError(
            f"Unknown key(s) in '{name}': {sorted(unknown)}. "
            f"Allowed: {sorted(allowed)}."
        )


def parse_cell(value, grid_size: int, label: str = "cell") -> Cell:
    """A cell from [i, j], "i,j" or a direction name (up_right, left...)."""
    half = geometry.half_extent(grid_size)

    if isinstance(value, str) and "," not in value:
        text = value.strip().lower().replace("-", "_").replace(" ", "_")

        if text in ("centre", "center"):
            return (0, 0)

        return geometry.parse_goal_cell(text, grid_size)

    if isinstance(value, str):
        parts = value.split(",")

        if len(parts) != 2:
            raise ValueError(f"Cannot read {label} {value!r}: expected 'i,j'.")

        cell = (int(parts[0]), int(parts[1]))
    else:
        try:
            cell = tuple(int(component) for component in value)
        except TypeError as error:
            raise ValueError(f"Cannot read {label} {value!r}.") from error

        if len(cell) != 2:
            raise ValueError(f"Cannot read {label} {value!r}: expected 2 values.")

    if abs(cell[0]) > half or abs(cell[1]) > half:
        raise ValueError(f"{label} {cell} is outside a {grid_size}x{grid_size} grid.")

    return cell


def parse_segment(value, grid_size: int, label: str = "wall") -> Segment:
    try:
        a, b = value
    except (TypeError, ValueError) as error:
        raise ValueError(f"Cannot read {label} {value!r}: expected [[i, j], [i, j]].") from error

    a = parse_cell(a, grid_size, label)
    b = parse_cell(b, grid_size, label)

    if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
        raise ValueError(f"{label} {value!r}: the two cells must be neighbours.")

    return geometry.make_segment(a, b)


def _pair(value, label: str) -> tuple[float, float]:
    try:
        x, y = value
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be [x, y], got {value!r}.") from error

    return (float(x), float(y))


def _list(value, label: str) -> list:
    if value is None:
        return []

    if not isinstance(value, (list, tuple)):
        raise ValueError(f"'{label}' must be a list.")

    return list(value)


def parse_grid_extras(grid: dict[str, Any], grid_size: int, cell_size: float) -> dict[str, Any]:
    """The new grid keys, parsed and range-checked."""
    fields: dict[str, Any] = {}

    if grid.get("wall_height") is not None:
        fields["wall_height"] = float(grid["wall_height"])

    fields["closed_walls"] = tuple(
        sorted({parse_segment(v, grid_size, "closed_walls") for v in _list(grid.get("closed_walls"), "closed_walls")})
    )
    fields["removed_walls"] = tuple(
        sorted({parse_segment(v, grid_size, "removed_walls") for v in _list(grid.get("removed_walls"), "removed_walls")})
    )
    both = set(fields["closed_walls"]) & set(fields["removed_walls"])

    if both:
        raise ValueError(f"Segments listed in both closed_walls and removed_walls: {sorted(both)}")

    half_cell = cell_size / 2.0
    openings = []

    for item in _list(grid.get("openings"), "openings"):
        if not isinstance(item, dict):
            raise ValueError("Each opening must be a mapping with segment, width, offset.")

        check_keys(item, {"segment", "width", "offset"}, "openings")
        segment = parse_segment(item.get("segment"), grid_size, "opening")
        width = float(item.get("width", 0.0))
        offset = float(item.get("offset", 0.0))

        if not 0.0 < width < cell_size:
            raise ValueError(f"Opening {segment}: width must be between 0 and cell_size ({cell_size}).")

        if abs(offset) + width / 2.0 > half_cell + 1e-9:
            raise ValueError(f"Opening {segment}: the doorway runs past the end of the wall.")

        if segment in fields["removed_walls"]:
            raise ValueError(f"Opening {segment} is also in removed_walls.")

        openings.append((segment, width, offset))

    if len({o[0] for o in openings}) != len(openings):
        raise ValueError("Two openings on the same wall segment.")

    fields["openings"] = tuple(sorted(openings))

    obstacles = []

    for item in _list(grid.get("obstacles"), "obstacles"):
        if not isinstance(item, dict):
            raise ValueError("Each obstacle must be a mapping with cell, offset, size.")

        check_keys(item, {"cell", "offset", "size", "height"}, "obstacles")
        cell = parse_cell(item.get("cell"), grid_size, "obstacle cell")
        offset = _pair(item.get("offset", [0.0, 0.0]), "obstacle offset")
        size = _pair(item.get("size"), "obstacle size")
        height = None if item.get("height") is None else float(item["height"])

        if min(size) <= 0.0:
            raise ValueError(f"Obstacle in {cell}: size must be positive.")

        if height is not None and height <= 0.0:
            raise ValueError(f"Obstacle in {cell}: height must be positive.")

        obstacles.append((cell, offset, size, height))

    fields["obstacles"] = tuple(obstacles)

    gaps = []

    for item in _list(grid.get("floor_gaps"), "floor_gaps"):
        if not isinstance(item, dict):
            raise ValueError("Each floor gap must be a mapping with cell, crossing, width.")

        check_keys(item, {"cell", "crossing", "width", "offset", "length"}, "floor_gaps")
        cell = parse_cell(item.get("cell"), grid_size, "floor gap cell")
        crossing = str(item.get("crossing", "y"))
        width = float(item.get("width", 0.0))
        offset = float(item.get("offset", 0.0))
        length = float(item.get("length", cell_size))

        if crossing not in GAP_CROSSINGS:
            raise ValueError(f"Floor gap in {cell}: crossing must be one of {GAP_CROSSINGS}.")

        if not 0.0 < width < cell_size:
            raise ValueError(f"Floor gap in {cell}: width must be between 0 and cell_size.")

        if not 0.0 < length <= cell_size + 1e-9:
            raise ValueError(f"Floor gap in {cell}: length must be in (0, cell_size].")

        if abs(offset) + width / 2.0 > half_cell + 1e-9:
            raise ValueError(f"Floor gap in {cell}: the trench runs out of its cell.")

        gaps.append((cell, crossing, width, offset, length))

    fields["floor_gaps"] = tuple(gaps)
    fields["gap_depth"] = float(grid.get("gap_depth", 1.0))

    if fields["gap_depth"] <= 0.0:
        raise ValueError("gap_depth must be positive.")

    offsets = grid.get("goal_offsets")

    if offsets is None:
        fields["goal_offsets"] = None
    else:
        parsed = []

        for value in _list(offsets, "goal_offsets"):
            di, dj = (int(v) for v in value)

            if (di, dj) == (0, 0):
                raise ValueError("goal_offsets cannot contain [0, 0].")

            parsed.append((di, dj))

        if not parsed:
            raise ValueError("goal_offsets is empty.")

        fields["goal_offsets"] = tuple(parsed)

    fields["hold_steps"] = int(grid.get("hold_steps", 0) or 0)

    if fields["hold_steps"] < 0:
        raise ValueError("hold_steps must be zero or more.")

    fields["waypoints"] = tuple(
        parse_cell(v, grid_size, "waypoint") for v in _list(grid.get("waypoints"), "waypoints")
    )
    fields["route_waypoints"] = bool(grid.get("route_waypoints", False))

    # Facing rule: success also needs the walker's heading within
    # facing_tolerance of a target heading -- "travel" (start to goal, fixed
    # per episode) or a number in degrees.
    facing = grid.get("facing")

    if facing in (None, "", "none"):
        fields["facing"] = None
    elif isinstance(facing, str):
        if facing != "travel":
            raise ValueError("grid.facing must be 'travel', a number of degrees, or left out.")

        fields["facing"] = "travel"
    else:
        fields["facing"] = float(facing)

    fields["facing_tolerance"] = float(grid.get("facing_tolerance", 30.0))

    if not 0.0 < fields["facing_tolerance"] <= 180.0:
        raise ValueError("grid.facing_tolerance must be in (0, 180] degrees.")

    if fields["waypoints"] and fields["goal_offsets"] is not None:
        raise ValueError("Use waypoints or goal_offsets, not both.")

    if fields["waypoints"] and grid.get("fixed_goal") not in (None, "", "none"):
        raise ValueError("Use waypoints or fixed_goal, not both: the last waypoint is the goal.")

    return fields


def parse_start(start: dict[str, Any] | None, grid_size: int) -> dict[str, Any]:
    if not start:
        return {"start_mode": "legacy"}

    if not isinstance(start, dict):
        raise ValueError("Invalid 'start' section.")

    check_keys(start, START_KEYS, "start")
    fields: dict[str, Any] = {}
    cell = start.get("cell", [0, 0])

    if isinstance(cell, str) and cell.strip().lower() == "random":
        fields["start_mode"] = "random"
        fields["start_cells"] = ()
    else:
        fields["start_mode"] = "cells"
        values = cell if (isinstance(cell, (list, tuple)) and cell and isinstance(cell[0], (list, tuple, str))) else [cell]
        fields["start_cells"] = tuple(parse_cell(v, grid_size, "start cell") for v in values)

    heading = start.get("heading", 0.0)

    if isinstance(heading, str):
        if heading not in HEADING_MODES:
            raise ValueError(f"start.heading must be a number, a list of numbers, or one of {HEADING_MODES}.")

        fields["start_heading"] = heading
    elif isinstance(heading, (list, tuple)):
        if not heading:
            raise ValueError("start.heading list is empty.")

        fields["start_heading"] = tuple(float(v) for v in heading)
    else:
        fields["start_heading"] = (float(heading),)

    fields["start_position_jitter"] = float(start.get("position_jitter", 0.0))
    fields["start_heading_jitter"] = float(start.get("heading_jitter", 0.0))

    if fields["start_position_jitter"] < 0 or fields["start_heading_jitter"] < 0:
        raise ValueError("start jitter values must be zero or more.")

    return fields


def parse_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    if not meta:
        return {}

    if not isinstance(meta, dict):
        raise ValueError("Invalid 'meta' section.")

    check_keys(meta, META_KEYS, "meta")

    return {
        "course_id": None if meta.get("id") is None else str(meta["id"]),
        "course_version": None if meta.get("version") is None else int(meta["version"]),
        "skill": None if meta.get("skill") is None else str(meta["skill"]),
        "description": None if meta.get("description") is None else str(meta["description"]),
    }


def parse_sensors(sensors: dict[str, Any]) -> dict[str, Any]:
    check_keys(sensors, SENSOR_KEYS, "sensors")
    radii = sensors.get("down_ray_radii", DEFAULT_DOWN_RAY_RADII)

    if isinstance(radii, (int, float)):
        radii = [radii]

    fields = {
        "down_ray_count": int(sensors.get("down_ray_count", DEFAULT_DOWN_RAY_COUNT)),
        "down_ray_radii": tuple(float(r) for r in radii),
        "down_ray_length": float(sensors.get("down_ray_length", DEFAULT_DOWN_RAY_LENGTH)),
        "sensor_frame": str(sensors.get("frame", "body")),
    }

    if fields["down_ray_count"] < 0:
        raise ValueError("down_ray_count must be zero or more.")

    if fields["down_ray_count"] and (not fields["down_ray_radii"] or min(fields["down_ray_radii"]) <= 0):
        raise ValueError("down_ray_radii must be positive.")

    if fields["down_ray_length"] <= 0:
        raise ValueError("down_ray_length must be positive.")

    if fields["sensor_frame"] not in SENSOR_FRAMES:
        raise ValueError(f"sensors.frame must be one of {SENSOR_FRAMES}.")

    return fields
