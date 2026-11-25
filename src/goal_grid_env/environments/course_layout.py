"""World-space geometry for a course's fixed features, and the checks on it.

A course's openings, obstacles and floor gaps are fixed for the course, so
their boxes are computed once from the config. The arena builds the union of
every course it has to host (one course, or all of a generalist mixture) and
switches features on and off per episode, the same way it already switches
interior walls.

Rectangles are axis-aligned footprints ``(x_min, x_max, y_min, y_max)``.
Boxes are ``(centre_xyz, half_size_xyz)`` as MuJoCo wants them.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from . import goal_grid_geometry as geometry

Cell = tuple[int, int]
Segment = tuple[Cell, Cell]
Rect = tuple[float, float, float, float]

WALL_THICKNESS = 0.12

# How close (m) a non-foot contact may be to a trench and still be treated as
# brushing its edge rather than the walker lying on the floor.
GAP_EDGE_MARGIN = 0.15

# Clearance (m) kept between the walker's start point and any obstacle or
# trench, and around the goal centre.
START_CLEARANCE = 0.6


# --- static features ----------------------------------------------------------


def segment_wall_rect(segment: Segment, cell_size: float) -> Rect:
    (ax, ay), (bx, by) = segment
    horizontal = ax == bx  # cells stacked in j: the wall runs along x
    cx = (ax + bx) * cell_size / 2.0
    cy = (ay + by) * cell_size / 2.0
    half_length = cell_size / 2.0
    half_thickness = WALL_THICKNESS / 2.0
    dx = half_length if horizontal else half_thickness
    dy = half_thickness if horizontal else half_length

    return (cx - dx, cx + dx, cy - dy, cy + dy)


def opening_piece_rects(opening, cell_size: float) -> tuple[Rect, ...]:
    """The two wall pieces either side of a doorway (one if it is flush)."""
    segment, width, offset = opening
    (ax, ay), (bx, by) = segment
    horizontal = ax == bx
    cx = (ax + bx) * cell_size / 2.0
    cy = (ay + by) * cell_size / 2.0
    half = cell_size / 2.0
    t = WALL_THICKNESS / 2.0
    pieces = []

    for lo, hi in ((-half, offset - width / 2.0), (offset + width / 2.0, half)):
        if hi - lo <= 1e-6:
            continue

        if horizontal:
            pieces.append((cx + lo, cx + hi, cy - t, cy + t))
        else:
            pieces.append((cx - t, cx + t, cy + lo, cy + hi))

    return tuple(pieces)


def obstacle_rect(obstacle, cell_size: float) -> Rect:
    cell, offset, size, _height = obstacle
    centre = geometry.cell_centre(cell, cell_size) + np.asarray(offset)

    return (
        float(centre[0] - size[0] / 2.0),
        float(centre[0] + size[0] / 2.0),
        float(centre[1] - size[1] / 2.0),
        float(centre[1] + size[1] / 2.0),
    )


def gap_rect(gap, cell_size: float) -> Rect:
    cell, crossing, width, offset, length = gap
    centre = geometry.cell_centre(cell, cell_size)

    if crossing == "y":  # travel along y crosses it: long in x, narrow in y
        return (
            float(centre[0] - length / 2.0),
            float(centre[0] + length / 2.0),
            float(centre[1] + offset - width / 2.0),
            float(centre[1] + offset + width / 2.0),
        )

    return (
        float(centre[0] + offset - width / 2.0),
        float(centre[0] + offset + width / 2.0),
        float(centre[1] - length / 2.0),
        float(centre[1] + length / 2.0),
    )


def rect_box(rect: Rect, z_min: float, z_max: float):
    x0, x1, y0, y1 = rect

    return (
        [(x0 + x1) / 2.0, (y0 + y1) / 2.0, (z_min + z_max) / 2.0],
        [(x1 - x0) / 2.0, (y1 - y0) / 2.0, (z_max - z_min) / 2.0],
    )


def partition_rects(outer: Rect, holes) -> dict[frozenset, list[Rect]]:
    """Split ``outer`` into non-overlapping rectangles, grouped by which holes
    cover them.

    The key is the set of indices (into ``holes``) whose rectangle contains
    the piece; the empty set is plain floor. Overlapping holes -- the same
    trench at several widths, as in a curriculum -- come out as nested bands,
    each of which can be filled or opened on its own.

    Coordinate compression on the hole edges, then each row's cells with the
    same cover are merged into runs, and identical runs in consecutive rows
    are merged vertically. A handful of trenches gives a handful of pieces.
    """
    x0, x1, y0, y1 = outer
    clipped = []

    for hx0, hx1, hy0, hy1 in holes:
        hx0, hx1 = max(hx0, x0), min(hx1, x1)
        hy0, hy1 = max(hy0, y0), min(hy1, y1)
        clipped.append((hx0, hx1, hy0, hy1) if hx1 > hx0 and hy1 > hy0 else None)

    live = [h for h in clipped if h is not None]

    if not live:
        return {frozenset(): [outer]}

    xs = sorted({x0, x1, *[v for h in live for v in h[:2]]})
    ys = sorted({y0, y1, *[v for h in live for v in h[2:]]})

    def cover(i, j):
        mx = (xs[i] + xs[i + 1]) / 2.0
        my = (ys[j] + ys[j + 1]) / 2.0

        return frozenset(
            k for k, h in enumerate(clipped)
            if h is not None and h[0] <= mx <= h[1] and h[2] <= my <= h[3]
        )

    pieces: dict[frozenset, list[Rect]] = {}
    open_runs: dict[tuple, float] = {}

    for j in range(len(ys) - 1):
        runs = []
        i = 0

        while i < len(xs) - 1:
            label = cover(i, j)
            start = i

            while i < len(xs) - 1 and cover(i, j) == label:
                i += 1

            runs.append((xs[start], xs[i], label))

        current = set(runs)

        for run in list(open_runs):
            if run not in current:
                pieces.setdefault(run[2], []).append((run[0], run[1], open_runs.pop(run), ys[j]))

        for run in runs:
            open_runs.setdefault(run, ys[j])

    for run, start in open_runs.items():
        pieces.setdefault(run[2], []).append((run[0], run[1], start, ys[-1]))

    return pieces


def subtract_rects(outer: Rect, holes) -> list[Rect]:
    """Cover ``outer`` minus ``holes`` with a few non-overlapping rectangles."""
    return partition_rects(outer, holes).get(frozenset(), [])


def point_in_rect(x: float, y: float, rect: Rect, margin: float = 0.0) -> bool:
    return (
        rect[0] - margin <= x <= rect[1] + margin
        and rect[2] - margin <= y <= rect[3] + margin
    )


def rect_circle_overlap(rect: Rect, centre, radius: float) -> bool:
    cx = min(max(centre[0], rect[0]), rect[1])
    cy = min(max(centre[1], rect[2]), rect[3])

    return (cx - centre[0]) ** 2 + (cy - centre[1]) ** 2 < radius**2


# --- cell graph ---------------------------------------------------------------


def passable_closed(closed, openings) -> frozenset[Segment]:
    """Closed segments that actually block: a wall with a doorway does not."""
    doors = {opening[0] for opening in openings}

    return frozenset(s for s in closed if s not in doors)


def shortest_path(closed, grid_size: int, start: Cell, goal: Cell) -> list[Cell] | None:
    """Breadth-first route of cells from start to goal, or None."""
    half = geometry.half_extent(grid_size)
    previous = {start: None}
    queue = deque([start])

    while queue:
        cell = queue.popleft()

        if cell == goal:
            path = [cell]

            while previous[path[-1]] is not None:
                path.append(previous[path[-1]])

            return path[::-1]

        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (cell[0] + di, cell[1] + dj)

            if abs(nxt[0]) > half or abs(nxt[1]) > half or nxt in previous:
                continue

            if geometry.make_segment(cell, nxt) in closed:
                continue

            previous[nxt] = cell
            queue.append(nxt)

    return None


def route_reachable(closed, grid_size: int, start: Cell, targets) -> bool:
    current = start

    for target in targets:
        if shortest_path(closed, grid_size, current, target) is None:
            return False

        current = target

    return True


# --- per-course derived values ----------------------------------------------


def feature_rects(config) -> dict[str, list[Rect]]:
    cs = float(config.cell_size)

    return {
        "obstacles": [obstacle_rect(o, cs) for o in config.obstacles],
        "gaps": [gap_rect(g, cs) for g in config.floor_gaps],
    }


def blocked_near(config, xy, clearance: float = START_CLEARANCE) -> bool:
    """Whether a point is within ``clearance`` of an obstacle or trench."""
    rects = feature_rects(config)

    return any(
        rect_circle_overlap(rect, xy, clearance)
        for rect in rects["obstacles"] + rects["gaps"]
    )


def validate_course(config) -> None:
    """Static checks that need geometry; raise ValueError on a bad course."""
    cs = float(config.cell_size)
    gs = int(config.grid_size)
    extent = gs * cs / 2.0

    for obstacle in config.obstacles:
        x0, x1, y0, y1 = obstacle_rect(obstacle, cs)

        if x0 < -extent or x1 > extent or y0 < -extent or y1 > extent:
            raise ValueError(f"Obstacle in {obstacle[0]} extends past the arena boundary.")

    fixed_starts = config.start_cells if config.start_mode == "cells" else ((0, 0),) if config.start_mode == "legacy" else ()

    for cell in fixed_starts:
        if blocked_near(config, geometry.cell_centre(cell, cs)):
            raise ValueError(f"Start cell {cell}: an obstacle or floor gap is within {START_CLEARANCE} m of the start point.")

    goals = list(config.waypoints)

    if config.fixed_goal is not None and not goals:
        goals.append(geometry.parse_goal_cell(config.fixed_goal, gs) if config.start_mode == "legacy" else _parse_any(config.fixed_goal, gs))

    for cell in goals:
        centre = geometry.cell_centre(cell, cs)

        if blocked_near(config, centre, max(float(config.goal_radius), 0.1)):
            raise ValueError(f"Goal {cell}: an obstacle or floor gap overlaps the goal radius.")

    preset = config.grid_walls

    if preset in ("plus", "open", "none") and goals and fixed_starts:
        closed = static_closed(config)

        for start in fixed_starts:
            if not route_reachable(closed, gs, start, goals):
                raise ValueError(
                    f"Goal {goals[-1]} cannot be reached from start {start} with this course's walls."
                )


def _parse_any(value, grid_size):
    from .course_fields import parse_cell

    return parse_cell(value, grid_size, "goal")


def static_closed(config) -> frozenset[Segment]:
    """Blocking walls for a static preset plus explicit edits."""
    preset = "open" if config.grid_walls == "none" else config.grid_walls
    base = set(geometry.closed_segments(preset, int(config.grid_size)))

    return passable_closed(edit_walls(base, config), config.openings)


def edit_walls(closed, config) -> frozenset[Segment]:
    edited = (set(closed) | set(config.closed_walls)) - set(config.removed_walls)

    return frozenset(edited)
