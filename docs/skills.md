# Basic Skill Course Designs

Shared settings: `reward.mode: dense`; all courses use the ant embodiment. Numeric headings are in degrees: `0` = +x and `90` = +y.

Diagram legend: `#` = wall, `█` = obstacle, `~` = floor gap. Other grid lines mark cell boundaries only. Outer boundary walls are retained. Diagrams are schematic; dimensions come from the tables.

Cell coordinates and `goal_offsets` use cell units; starts and goals are at cell centers. `grid.fixed_goal` is an absolute goal cell, while `grid.goal_offsets` is relative to `start.cell`. Unlisted wall edits, openings, obstacles, floor gaps, and waypoints are planned as empty lists. Table paths for openings, obstacles, and floor gaps describe individual list entries.

# S01 — Straight Movement (Open Floor)

Draft: ant moves toward a goal on open floor. Reuse `grid_open`.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `start.cell` | `[0, 0]` |
| `start.heading` | `toward_goal` |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.goal_offsets` | `[[2, 0], [0, 2], [-2, 0], [0, -2]]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `5` (remain inside the goal region for 5 steps) |
| `grid.route_waypoints` | `false` |

`grid.closed_walls`, `grid.removed_walls`, `grid.openings`, `grid.obstacles`, `grid.floor_gaps`, and `grid.waypoints`: all `[]`.

One `goal_offsets` entry is sampled per episode; use a single entry for a fixed-direction variant. Leave `fixed_goal` unset. The ant initially faces the selected goal in all four variants.

## Layout: Example Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |   G   |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |   S   |       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: center of cell `[0, 0]`, initially facing +y.
- `G`: center of cell `[0, 2]`; success region has radius 0.5 m.

# S02 — Straight Movement (corridor)

Draft: ant moves along a straight corridor toward the goal.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-1, 0], [0, 0]], [[-1, 1], [0, 1]], [[-1, 2], [0, 2]], [[1, 0], [0, 0]], [[1, 1], [0, 1]], [[1, 2], [0, 2]]]` |
| `start.cell` | `[0, 0]` |
| `start.heading` | `toward_goal` |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[0, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `5` (remain inside the goal region for 5 steps) |
| `grid.route_waypoints` | `false` |

`grid.removed_walls`, `grid.openings`, `grid.obstacles`, `grid.floor_gaps`, and `grid.waypoints`: all `[]`.

## Layout: Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       #   G   #       |       |
  +-------+-------+-------+-------+-------+
  |       |       #       #       |       |
  +-------+-------+-------+-------+-------+
  |       |       #   S   #       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: center of cell `[0, 0]`, initially facing +y.
- `G`: center of cell `[0, 2]`; success region has radius 0.5 m.

# S03 — Navigate corner (left)

Draft: ant starts facing +y, passes the wall corner, and turns left toward the goal.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-2, 1], [-2, 2]], [[-1, 1], [-1, 2]], [[-1, 1], [0, 1]], [[-1, 0], [0, 0]], [[-1, -1], [0, -1]], [[-1, -2], [0, -2]]]` |
| `start.cell` | `[0, 0]` |
| `start.heading` | `90` degrees (+y) |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[-2, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `5` (remain inside the goal region for 5 steps) |
| `grid.route_waypoints` | `false` |

`grid.removed_walls`, `grid.openings`, `grid.obstacles`, `grid.floor_gaps`, and `grid.waypoints`: all `[]`.

## Layout: Goal Cell `[-2, 2]`

```text
                     +y
                      ^
+-------+-------+-------+-------+-------+
|   G   |       |       |       |       |
+#######+#######+-------+-------+-------+
|       |       #       |       |       |
+-------+-------+-------+-------+-------+
|       |       #   S   |       |       | --> +x
+-------+-------+-------+-------+-------+
|       |       #       |       |       |
+-------+-------+-------+-------+-------+
|       |       #       |       |       |
+-------+-------+-------+-------+-------+
```

- `S`: center of cell `[0, 0]`, initially facing +y.
- `G`: center of cell `[-2, 2]`; success region has radius 0.5 m.

# S04 — Navigate corner (right)

Draft: ant starts facing +y, passes the wall corner, and turns right toward the goal.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[1, 1], [1, 2]], [[2, 1], [2, 2]], [[0, 1], [1, 1]], [[0, 0], [1, 0]], [[0, -1], [1, -1]], [[0, -2], [1, -2]]]` |
| `start.cell` | `[0, 0]` |
| `start.heading` | `90` degrees (+y) |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[2, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `5` (remain inside the goal region for 5 steps) |
| `grid.route_waypoints` | `false` |

`grid.removed_walls`, `grid.openings`, `grid.obstacles`, `grid.floor_gaps`, and `grid.waypoints`: all `[]`.

## Layout: Goal Cell `[2, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |       |       |   G   |
  +-------+-------+-------+#######+#######+
  |       |       |       #       |       |
  +-------+-------+-------+-------+-------+
  |       |       |   S   #       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       #       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       #       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: center of cell `[0, 0]`, initially facing +y.
- `G`: center of cell `[2, 2]`; success region has radius 0.5 m.

# S05 — Go through an opening (wide)

Draft: ant reaches the goal through a centered, 3.0 m wide opening.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-2, 1], [-2, 2]], [[-1, 1], [-1, 2]], [[1, 1], [1, 2]], [[2, 1], [2, 2]]]` |
| `grid.openings.segment` | `[[0, 1], [0, 2]]` |
| `grid.openings.width` | `3.0` m |
| `grid.openings.offset` | `0.0` |
| `start.cell` | `[0, 0]` |
| `start.heading` | `toward_goal` |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[0, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `5` (remain inside the goal region for 5 steps) |
| `grid.route_waypoints` | `false` |

`grid.removed_walls`, `grid.obstacles`, `grid.floor_gaps`, and `grid.waypoints`: all `[]`.

## Layout: Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |   G   |       |       |
  +#######+#######+#-----#+#######+#######+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |   S   |       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: center of cell `[0, 0]`, initially facing +y.
- `G`: center of cell `[0, 2]`; success region has radius 0.5 m.

# S06 — Go through an opening (narrow)

Draft: ant reaches the goal through a centered, 1.2 m wide opening.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-2, 1], [-2, 2]], [[-1, 1], [-1, 2]], [[1, 1], [1, 2]], [[2, 1], [2, 2]]]` |
| `grid.openings.segment` | `[[0, 1], [0, 2]]` |
| `grid.openings.width` | `1.2` m |
| `grid.openings.offset` | `0.0` |
| `start.cell` | `[0, 0]` |
| `start.heading` | `toward_goal` |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[0, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `5` (remain inside the goal region for 5 steps) |
| `grid.route_waypoints` | `false` |

`grid.removed_walls`, `grid.obstacles`, `grid.floor_gaps`, and `grid.waypoints`: all `[]`.

## Layout: Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |   G   |       |       |
  +#######+#######+###-###+#######+#######+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |   S   |       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: center of cell `[0, 0]`, initially facing +y.
- `G`: center of cell `[0, 2]`; success region has radius 0.5 m.

# S07 — Detour around obstacle

Draft: ant detours around a block between the start and goal; either side is allowed.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `start.cell` | `[0, 0]` |
| `start.heading` | `toward_goal` |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.obstacles.cell` | `[0, 1]` |
| `grid.obstacles.offset` | `[0.0, 0.0]` |
| `grid.obstacles.size` | `[2.0, 0.5]` |
| `grid.fixed_goal` | `[0, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `5` (remain inside the goal region for 5 steps) |
| `grid.route_waypoints` | `false` |


## Layout: Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |   G   |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |   █   |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |   S   |       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: center of cell `[0, 0]`, initially facing +y.
- `G`: center of cell `[0, 2]`; success region has radius 0.5 m.

# S08 — Diagonal across a room

Draft: ant crosses open floor diagonally from `[-2, -2]` to `[0, 2]`.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `start.cell` | `[-2, -2]` |
| `start.heading` | `toward_goal` |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[0, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `5` (remain inside the goal region for 5 steps) |
| `grid.route_waypoints` | `false` |


## Layout: Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |   G   |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |   S   |       |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: center of cell `[-2, -2]`, initially facing the goal.
- `G`: center of cell `[0, 2]`; success region has radius 0.5 m.

# S09 — Arrive and hold

Draft: ant reaches the goal and remains inside its radius for 40 steps.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `start.cell` | `[-2, -2]` |
| `start.heading` | `toward_goal` |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[0, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `40` (remain inside the goal region for 40 steps) |
| `grid.route_waypoints` | `false` |


## Layout: Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |   G   |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |   S   |       |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: center of cell `[-2, -2]`, initially facing the goal.
- `G`: center of cell `[0, 2]`; success region has radius 0.5 m.

# S10 — Get over a floor gap

Draft: ant crosses a floor gap in a corridor to reach the goal.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-1, 2], [0, 2]], [[-1, 1], [0, 1]], [[-1, 0], [0, 0]], [[-1, -1], [0, -1]], [[-1, -2], [0, -2]], [[0, 2], [1, 2]], [[0, 1], [1, 1]], [[0, 0], [1, 0]], [[0, -1], [1, -1]], [[0, -2], [1, -2]]]` |
| `grid.floor_gaps.cell` | `[0, 0]` |
| `grid.floor_gaps.crossing` | `y` |
| `grid.floor_gaps.width` | `0.5` m (initial value) |
| `grid.floor_gaps.offset` | `0.0` m |
| `grid.gap_depth` | `1.0` m |
| `start.cell` | `[0, -1]` |
| `start.heading` | `toward_goal` |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[0, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `5` (remain inside the goal region for 5 steps) |
| `grid.route_waypoints` | `false` |


## Layout: Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       #   G   #       |       |
  +-------+-------+-------+-------+-------+
  |       |       #       #       |       |
  +-------+-------+-------+-------+-------+
  |       |       #~~~~~~~#       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       #   S   #       |       |
  +-------+-------+-------+-------+-------+
  |       |       #       #       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: center of cell `[0, -1]`, initially facing +y.
- `G`: center of cell `[0, 2]`; success region has radius 0.5 m.

# S11 — Turn around

Draft: ant starts facing away from the goal, turns around, and approaches it along the corridor.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-1, 2], [0, 2]], [[-1, 1], [0, 1]], [[-1, 0], [0, 0]], [[-1, -1], [0, -1]], [[-1, -2], [0, -2]], [[0, 2], [1, 2]], [[0, 1], [1, 1]], [[0, 0], [1, 0]], [[0, -1], [1, -1]], [[0, -2], [1, -2]]]` |
| `grid.floor_gaps` | `[]` |
| `start.cell` | `[0, -1]` |
| `start.heading` | `away_from_goal` |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[0, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `5` (remain inside the goal region for 5 steps) |
| `grid.route_waypoints` | `false` |


## Layout: Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       #   G   #       |       |
  +-------+-------+-------+-------+-------+
  |       |       #       #       |       |
  +-------+-------+-------+-------+-------+
  |       |       #       #       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       #   S   #       |       |
  +-------+-------+-------+-------+-------+
  |       |       #       #       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: center of cell `[0, -1]`, initially facing -y (away from the goal).
- `G`: center of cell `[0, 2]`; success region has radius 0.5 m.

TODO: Require final heading +y (90 degrees) while inside `goal_radius` throughout all 5 `hold_steps`. Agree on the angular tolerance with Josh and add configuration support and facing-aware success/hold checks. Current position-only success still allows backward arrival; this condition is not implemented yet.
