"""Grid geometry for the goal_grid sub-project.

Pure functions over cell indices: no MuJoCo, no MJCF, no physics. The arena in
``goal_grid.py`` turns these into geoms, and the task turns them into
observations, but every question about *shape* -- which cells exist, which
walls a preset closes, whether a goal is reachable -- is answered here and
tested here.

Cells are indexed ``(i, j)`` with ``i`` along world +x and ``j`` along world
+y, each running from ``-half`` to ``+half`` for a ``grid_size`` of
``2 * half + 1``. The walker always spawns in ``(0, 0)``. Cells are square and
adjacent, so ``cell_size`` is also the centre-to-centre pitch.

A *segment* is the boundary between two orthogonally adjacent cells,
canonicalized as a sorted pair so that ``(a, b)`` and ``(b, a)`` are the same
wall. A segment that is *closed* has a wall in it; an *open* one does not.
"""

from __future__ import annotations

from collections import deque

import numpy as np


Cell = tuple[int, int]
Segment = tuple[Cell, Cell]


def half_extent(grid_size: int) -> int:
    if grid_size < 3 or grid_size % 2 == 0:
        raise ValueError(
            f"grid_size must be odd and at least 3, got {grid_size}. "
            "The walker spawns in the centre cell, which requires a centre."
        )

    return (grid_size - 1) // 2


def cells(grid_size: int) -> tuple[Cell, ...]:
    half = half_extent(grid_size)
    span = range(-half, half + 1)

    return tuple((i, j) for i in span for j in span)


def cell_centre(cell: Cell, cell_size: float) -> np.ndarray:
    return np.asarray(
        [cell[0] * cell_size, cell[1] * cell_size],
        dtype=np.float64,
    )


def cell_containing(position, cell_size: float, grid_size: int) -> Cell:
    """Which cell a world xy position falls in, clamped to the grid."""
    half = half_extent(grid_size)
    index = np.round(np.asarray(position, dtype=np.float64) / cell_size)
    clamped = np.clip(index, -half, half).astype(int)

    return (int(clamped[0]), int(clamped[1]))


def make_segment(a: Cell, b: Cell) -> Segment:
    """Canonical (sorted) form, so a wall has exactly one name."""
    return (a, b) if a <= b else (b, a)


def all_segments(grid_size: int) -> tuple[Segment, ...]:
    half = half_extent(grid_size)
    span = range(-half, half + 1)
    segments = []

    for i in span:
        for j in span:
            for di, dj in ((1, 0), (0, 1)):
                neighbour = (i + di, j + dj)

                if abs(neighbour[0]) <= half and abs(neighbour[1]) <= half:
                    segments.append(make_segment((i, j), neighbour))

    return tuple(segments)


def is_corner(cell: Cell, grid_size: int) -> bool:
    half = half_extent(grid_size)

    return abs(cell[0]) == half and abs(cell[1]) == half


def plus_cells(grid_size: int) -> tuple[Cell, ...]:
    """The cells the plus occupies: the centre row and centre column."""
    return tuple(
        cell for cell in cells(grid_size) if cell[0] == 0 or cell[1] == 0
    )


def closed_segments(preset: str, grid_size: int) -> frozenset[Segment]:
    """Which segments carry a wall under a static preset.

    'plus' seals everything that is not on the centre row or column, which
    for a 3x3 is the four corner cells. 'open' seals nothing. 'random' is
    per-episode and so is not a static answer -- see ``sample_closed``.
    """
    if preset == "open":
        return frozenset()

    if preset == "plus":
        inside = set(plus_cells(grid_size))

        return frozenset(
            segment
            for segment in all_segments(grid_size)
            if segment[0] not in inside or segment[1] not in inside
        )

    raise ValueError(
        f"{preset!r} has no static wall layout; use sample_closed for "
        "'random'."
    )


def reachable_cells(
    closed: frozenset[Segment],
    grid_size: int,
    start: Cell = (0, 0),
) -> frozenset[Cell]:
    """Breadth-first flood fill from ``start`` across open segments."""
    half = half_extent(grid_size)
    seen = {start}
    queue = deque([start])

    while queue:
        i, j = queue.popleft()

        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbour = (i + di, j + dj)

            if abs(neighbour[0]) > half or abs(neighbour[1]) > half:
                continue

            if neighbour in seen:
                continue

            if make_segment((i, j), neighbour) in closed:
                continue

            seen.add(neighbour)
            queue.append(neighbour)

    return frozenset(seen)


def goal_cells(goal_set: str, grid_size: int) -> tuple[Cell, ...]:
    """Candidate goals: arm ends, corners, or both.

    Always the outermost ring, so a goal is a maximal journey rather than an
    adjacent cell. On a 3x3 these are the eight cells around the centre.
    """
    half = half_extent(grid_size)
    cardinal = ((half, 0), (0, half), (-half, 0), (0, -half))
    diagonal = ((half, half), (-half, half), (-half, -half), (half, -half))

    if goal_set == "cardinal":
        return cardinal

    if goal_set == "diagonal":
        return diagonal

    if goal_set == "all":
        return cardinal + diagonal

    raise ValueError(f"Unknown goal set {goal_set!r}.")


# Readable names for the outer ring, so a per-direction report says "left"
# rather than "(-1, 0)". Keyed by the sign pattern, so they hold for any
# grid_size: on a 5x5, (2, 0) is still "right".
_DIRECTION_NAMES = {
    (1, 0): "right",
    (0, 1): "up",
    (-1, 0): "left",
    (0, -1): "down",
    (1, 1): "up_right",
    (-1, 1): "up_left",
    (-1, -1): "down_left",
    (1, -1): "down_right",
    (0, 0): "centre",
}


def goal_name(cell: Cell) -> str:
    """A direction label for a goal cell, e.g. (-1, 0) -> 'left'."""
    signs = (int(np.sign(cell[0])), int(np.sign(cell[1])))

    return _DIRECTION_NAMES.get(signs, f"cell_{cell[0]}_{cell[1]}")


def parse_goal_cell(value, grid_size: int) -> Cell:
    """Turn a goal spec into a cell index.

    Accepts a direction name ("up_right", "right"), an "i,j" pair, or a
    2-sequence. Names are the point: a paper says "the up-right task", not
    "the (1, 1) task", and a config that reads `fixed_goal: up_right` needs no
    footnote explaining the axis convention.

    Names are resolved against this grid's outer ring, so "up_right" is
    (1, 1) on a 3x3 and (2, 2) on a 5x5 -- the same task at a different
    scale, rather than a cell that happens to share a label.
    """
    half = half_extent(grid_size)

    if isinstance(value, str):
        text = value.strip().lower()

        if "," in text:
            # Numeric pair. Do NOT normalize dashes here -- "-1,-1" is a
            # perfectly good goal and turning its minus signs into
            # underscores makes it unparseable.
            parts = text.split(",")

            if len(parts) != 2:
                raise ValueError(
                    f"Cannot read goal {value!r}: expected 'i,j'."
                )

            cell = (int(parts[0]), int(parts[1]))
        else:
            text = text.replace("-", "_").replace(" ", "_")
            signs = {
                name: sign for sign, name in _DIRECTION_NAMES.items()
            }

            if text not in signs:
                options = ", ".join(sorted(n for n in signs if n != "centre"))
                raise ValueError(
                    f"Unknown goal {value!r}. Use one of: {options}, "
                    "or an 'i,j' pair."
                )

            sign = signs[text]
            cell = (sign[0] * half, sign[1] * half)
    else:
        pair = tuple(int(component) for component in value)

        if len(pair) != 2:
            raise ValueError(f"Cannot read goal {value!r}: expected 2 values.")

        cell = pair

    if abs(cell[0]) > half or abs(cell[1]) > half:
        raise ValueError(
            f"Goal {cell} is outside a {grid_size}x{grid_size} grid."
        )

    if cell == (0, 0):
        raise ValueError(
            "The centre cell is the spawn, not a goal."
        )

    return cell


def balanced_goal_schedule(
    goals,
    episodes: int,
    random_state,
) -> list[Cell]:
    """An episode-to-goal assignment with every goal used equally often.

    Sampling goals independently gives a multinomial spread: over 100
    episodes with four goals, one direction landing 18 times and another 32
    is entirely ordinary, and a per-direction success rate computed from 18
    episodes is not comparable with one from 32. Stratifying removes that
    variance from the measurement, which is the point of a validation run.

    Episode order is still shuffled, so nothing correlates goal with episode
    index. When ``episodes`` is not a multiple of the goal count the
    remainder is dealt to a random subset rather than always the first
    goals -- otherwise 'right' would quietly get the extra episode every
    single time.
    """
    goals = list(goals)

    if not goals or episodes <= 0:
        return []

    repeats, remainder = divmod(episodes, len(goals))
    schedule = list(goals) * repeats

    if remainder:
        extra = random_state.permutation(len(goals))[:remainder]
        schedule.extend(goals[int(index)] for index in extra)

    order = random_state.permutation(len(schedule))

    return [schedule[int(index)] for index in order]


def monotone_routes(goal: Cell, grid_size: int) -> tuple[tuple[Segment, ...], ...]:
    """Every shortest cell-to-cell route from the centre to ``goal``.

    Monotone: each step moves one cell closer on one axis, never away. For a
    3x3 corner that is two routes -- along the arm and then in, or in and then
    along -- which is exactly the "which way round" choice the task is about.
    Returned as tuples of the segments each route crosses.
    """
    half = half_extent(grid_size)

    if abs(goal[0]) > half or abs(goal[1]) > half:
        raise ValueError(f"{goal} is outside a {grid_size}x{grid_size} grid.")

    step_x = (int(np.sign(goal[0])), 0)
    step_y = (0, int(np.sign(goal[1])))
    moves = [step_x] * abs(goal[0]) + [step_y] * abs(goal[1])

    if not moves:
        return ((),)

    routes = set()

    for ordering in set(_permutations(tuple(moves))):
        cell = (0, 0)
        segments = []

        for move in ordering:
            nxt = (cell[0] + move[0], cell[1] + move[1])
            segments.append(make_segment(cell, nxt))
            cell = nxt

        routes.add(tuple(segments))

    return tuple(sorted(routes))


def _permutations(moves):
    """Distinct orderings of a small multiset of moves."""
    from itertools import permutations

    return set(permutations(moves))


def sample_corner_route(
    random_state,
    grid_size: int,
    goal: Cell,
) -> frozenset[Segment]:
    """Plus walls, with one random route to the goal corner opened.

    The task this builds: the arena is the plus, the goal is a sealed corner,
    and exactly one of the walls sealing *that* corner is removed. On a 3x3
    each corner is sealed by two segments -- one from each neighbouring arm --
    so this opens precisely one wall, and which one changes every episode.

    That is deliberately not the same as removing walls at random. A random
    layout makes some episodes trivial and others impossible for no controlled
    reason; this keeps the route length fixed at two legs and varies only
    which way round it goes, so the ant has to read its lidar to find the
    opening rather than memorising a turn sequence. The other three corners
    stay sealed, so there is exactly one way in and no ambiguity about which
    corner was asked for.

    A goal that is already reachable in the plus -- any cardinal -- opens
    nothing, so mixing goal sets stays well defined.
    """
    closed = set(closed_segments("plus", grid_size))

    if goal in reachable_cells(frozenset(closed), grid_size):
        return frozenset(closed)

    routes = monotone_routes(goal, grid_size)
    choice = int(random_state.randint(len(routes)))

    return frozenset(closed - set(routes[choice]))


def corner_gap_segments(
    grid_size: int,
    goal: Cell,
) -> tuple[Segment, ...]:
    """The segments ``sample_corner_route`` might open for ``goal``.

    Exposed so a test can assert the sampler only ever opens one of these,
    and so a caller can report which gap an episode used.
    """
    closed = set(closed_segments("plus", grid_size))

    return tuple(
        sorted(
            {
                segment
                for route in monotone_routes(goal, grid_size)
                for segment in route
                if segment in closed
            }
        )
    )


def encode_cell(cell: Cell, grid_size: int) -> np.ndarray:
    """Cell index normalized to [-1, 1] per axis.

    On a 3x3 this reproduces the intended encoding exactly: Right is (1, 0),
    Up-Left is (-1, 1). The diagonal keeps magnitude sqrt(2) rather than being
    renormalized to the unit circle, because it genuinely is farther away --
    the encoding stays proportional to displacement.
    """
    half = half_extent(grid_size)

    return np.asarray(
        [cell[0] / half, cell[1] / half],
        dtype=np.float32,
    )


def sample_closed(
    random_state,
    grid_size: int,
    wall_probability: float,
    goal: Cell,
    max_attempts: int = 50,
    start: Cell = (0, 0),
) -> tuple[frozenset[Segment], bool]:
    """Sample a random wall layout that leaves ``goal`` reachable.

    Returns ``(closed_segments, exhausted)``. A layout that seals the goal off
    is not merely unlucky, it is unwinnable: the episode would run to its step
    limit and be recorded as a policy failure. So layouts are rejected and
    resampled, mirroring how start poses are sampled, and ``exhausted`` says
    the cap was hit and the fully-open fallback was used -- which the caller
    surfaces as a warning rather than swallowing.
    """
    segments = all_segments(grid_size)
    probability = float(np.clip(wall_probability, 0.0, 1.0))

    for _ in range(max_attempts):
        draws = random_state.uniform(size=len(segments))
        closed = frozenset(
            segment
            for segment, draw in zip(segments, draws)
            if draw < probability
        )

        if goal in reachable_cells(closed, grid_size, start):
            return closed, False

    return frozenset(), True
