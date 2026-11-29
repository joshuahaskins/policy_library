
# Harder Course Designs

## 01 LEVEL 01 - 01 — S02 + S03 + S07

Draft: The ant follows an L-shaped corridor, turns left, and detours around an obstacle before reaching the goal.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-2, -2], [-2, -1]], [[-1, -2], [-1, -1]], [[0, -2], [0, -1]], [[1, -2], [1, -1]], [[1, -1], [2, -1]], [[1, 0], [2, 0]], [[1, 1], [2, 1]], [[1, 2], [2, 2]]]` |
| `grid.obstacles` | `[{cell: [2, 1], offset: [0.0, 0.0], size: [2.0, 0.5], height: 3.0}]` |
| `start.cell` | `[-2, -2]` |
| `start.heading` | `0` degrees (+x) |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[2, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `0` (finish on entering the goal region) |
| `grid.route_waypoints` | `false` |
| `grid.shaping_weight` | `0.0` |
| `reward.mode` | `sparse` |

`grid.removed_walls`, `grid.openings`, `grid.floor_gaps`, and `grid.waypoints`: all `[]`.

Use `grid.fixed_goal` for this layout. Leave `grid.goal_offsets` and `grid.goal_set` unset.

### Layout: Goal Cell `[2, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |       |       #   G   |
  +-------+-------+-------+-------+-------+
  |       |       |       |       #   █   |
  +-------+-------+-------+-------+-------+
  |       |       |       |       #       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       |       #       |
  +#######+#######+#######+#######+-------+
  |   S   |       |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: centre of cell `[-2, -2]`, initially facing +x.
- `G`: centre of cell `[2, 2]`; success region has radius 0.5 m.
- `█`: obstacle centred in cell `[2, 1]`, with full x/y size `[2.0, 0.5]` m and height 3.0 m. Dimensions reuse S07 and should be checked in simulation.
- `#`: closed interior walls. Other grid lines are cell references; outer boundary walls remain present.

### Expected Route

1. **S02 — Straight movement (corridor):** move along the bottom corridor toward `[2, -2]`.
2. **S03 — Navigate corner (left):** turn left near `[2, -2]`, changing travel direction from +x to +y.
3. **S07 — Detour around obstacle:** pass on either side of the obstacle at `[2, 1]`, then continue to G.

No intermediate waypoints are used. The goal vector points directly toward the final goal throughout the episode.

### Success Condition

Reach within 0.5 m of the centre of `[2, 2]`. No additional waiting or final-heading condition is required.  
  
  
## 02 LEVEL 01 - 02 — S03 + S08

Draft: The ant moves along the bottom passage, turns left to reach W1, then crosses the open area diagonally through W2 to the final goal.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-2, -2], [-2, -1]], [[-1, -2], [-1, -1]], [[0, -2], [0, -1]], [[0, -1], [1, -1]]]` |
| `grid.obstacles` | `[]` |
| `start.cell` | `[-2, -2]` |
| `start.heading` | `0` degrees (+x) |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.waypoints` | `[[1, 0], [-2, 1], [0, 2]]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `0` (finish on entering the final goal region) |
| `grid.route_waypoints` | `false` |
| `grid.shaping_weight` | `0.0` |
| `reward.mode` | `sparse` |

`grid.removed_walls`, `grid.openings`, and `grid.floor_gaps`: all `[]`.

Use `grid.waypoints` for this layout; its last entry is the final goal. Leave `grid.fixed_goal`, `grid.goal_offsets`, and `grid.goal_set` unset.

### Layout: Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |   G   |       |       |
  +-------+-------+-------+-------+-------+
  |  W2   |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |  W1   |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       #       |       |
  +#######+#######+#######+-------+-------+
  |   S   |       |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: centre of cell `[-2, -2]`, initially facing +x.
- `W1`: centre of cell `[1, 0]`, the first waypoint.
- `W2`: centre of cell `[-2, 1]`, the second waypoint.
- `G`: centre of cell `[0, 2]`, the final goal.
- Each waypoint and the final goal have a radius of 0.5 m.
- `#`: closed interior walls. Other grid lines are cell references; outer boundary walls remain present.

### Expected Route

1. **S03 — Navigate corner (left):** move east along the bottom passage, turn left near `[1, -2]`, and continue north to W1 at `[1, 0]`.
2. **S08 — Diagonal across a room:** move diagonally northwest from W1 to W2 at `[-2, 1]`.
3. **S08 — Diagonal across a room:** move diagonally northeast from W2 to G at `[0, 2]`.

The goal vector points directly toward the current waypoint and switches to the next target when it is reached. No shortest-route guidance is provided.

### Success Condition

Visit W1, W2, and G in order, entering within 0.5 m of each target's centre. Reaching G before completing the preceding waypoints does not finish the task.

No additional waiting or heading condition is required. Sparse rewards are +1 for reaching each intermediate waypoint and +1 for final success, with 0 otherwise.

## 03 LEVEL 01 - 03 — S01 + S05 + S08

Draft: The ant approaches a wide opening across open floor, passes through it, and continues diagonally northeast to the goal in the upper room.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-2, 0], [-2, 1]], [[0, 0], [0, 1]], [[1, 0], [1, 1]], [[2, 0], [2, 1]]]` |
| `grid.openings` | `[{segment: [[-1, 0], [-1, 1]], width: 3.0, offset: 0.0}]` |
| `start.cell` | `[-1, -2]` |
| `start.heading` | `90` degrees |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[2, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `0` (finish on entering the final goal region) |
| `grid.route_waypoints` | `false` |
| `grid.shaping_weight` | `0.0` |
| `reward.mode` | `sparse` |

`grid.removed_walls`, `grid.obstacles`, `grid.floor_gaps`, `grid.waypoints`: all `[]`.

Use `grid.fixed_goal` for this layout. Leave `grid.goal_offsets` and `grid.goal_set` unset.

### Layout: Goal Cell `[2, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |       |       |   G   |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +#######+—--W---+#######+#######+#######+
  |       |       |       |       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |   S   |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: centre of cell `[-1, -2]`, initially facing 90 degrees.
- `G`: centre of cell `[2, 2]`.
- Opening `[[-1, 0], [-1, 1]]`: centred wide doorway; planned width 3.0 m.
- `#`: closed interior walls. Other grid lines are cell references; outer boundary walls remain present.

### Expected Route

1. **S01 — Straight movement (open floor):** approach the opening from S at `[-1, -2]` across the lower open area; the intended approach is generally northward.
2. **S05 — Go through an opening (wide):** pass through the centred doorway between `[-1, 0]` and `[-1, 1]`.
3. **S08 — Diagonal across a room:** continue northeast across the upper room to G at `[2, 2]`.

No intermediate waypoints are used. The goal vector points directly at the final goal throughout the episode.

### Success Condition

Reach within 0.5 m of the centre of `[2, 2]`. No additional waiting is required. No heading condition is required.

Sparse reward is +1 at final success and 0 otherwise.

### Notes / TODO

- The opening is mandatory because its wall extends across the full arena. The sketch does not force an exactly straight approach or a particular diagonal trajectory; these are expected behaviours.


## 04 LEVEL 01 - 04 — S02 + S04 + S10

Draft: The ant travels north through a corridor, crosses a floor gap, turns right at the top, and follows the upper passage to the goal.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-1, 1], [0, 1]], [[-2, 0], [-1, 0]], [[-1, 0], [0, 0]], [[-2, -1], [-1, -1]], [[-1, -1], [0, -1]], [[-2, -2], [-1, -2]], [[-1, -2], [0, -2]], [[0, 1], [0, 2]], [[1, 1], [1, 2]], [[2, 1], [2, 2]], [[-2, 0], [-2, 1]]]` |
| `grid.floor_gaps` | `[{cell: [-1, -1], crossing: "y", width: 0.5, offset: 0.0, length: 5.0}]` |
| `grid.gap_depth` | `1.0` m |
| `start.cell` | `[-1, -2]` |
| `start.heading` | `90` degrees |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[2, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `0` (finish on entering the final goal region) |
| `grid.route_waypoints` | `false` |
| `grid.shaping_weight` | `0.0` |
| `reward.mode` | `sparse` |

`grid.removed_walls`, `grid.openings`, `grid.obstacles`, `grid.waypoints`: all `[]`.

Use `grid.fixed_goal` for this layout. Leave `grid.goal_offsets` and `grid.goal_set` unset.

### Layout: Goal Cell `[2, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       #       |       |       |   G   |
  +-------+-------+#######+#######+#######+
  |       #       #       |       |       |
  +#######+-------+-------+-------+-------+
  |       #       #       |       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       #~~~~~~~#       |       |       |
  +-------+-------+-------+-------+-------+
  |       #   S   #       |       |       |
  +-------+-------+-------+-------+-------+
```

- `S`: centre of cell `[-1, -2]`, initially facing 90 degrees.
- `G`: centre of cell `[2, 2]`.
- `~~~~~~~`: trench in `[-1, -1]`, crossed along y; planned width 0.5 m and length 5.0 m.
- `#`: closed interior walls. Other grid lines are cell references; outer boundary walls remain present.

### Expected Route

1. **S02 — Straight movement (corridor):** move north from S at `[-1, -2]` through the corridor centred on `x = -1`.
2. **S10 — Get over a floor gap:** cross the trench in `[-1, -1]`. Its full-cell length and the side walls prevent a side bypass at the gap.
3. **S04 — Navigate corner (right):** turn from +y toward +x near `[-1, 2]` and continue east to G at `[2, 2]`.

No intermediate waypoints are used. The goal vector points directly at the final goal throughout the episode.

### Success Condition

Reach within 0.5 m of the centre of `[2, 2]`. No additional waiting is required. No heading condition is required.

Sparse reward is +1 at final success and 0 otherwise.


## 05 LEVEL 02 - 01 — S01 + S06 + S07 + S11

Draft: The ant moves across open floor, detours around a block, passes through a narrow opening, visits W1, then turns around and returns to its starting position.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-2, 0], [-2, 1]], [[0, 0], [0, 1]], [[1, 0], [1, 1]], [[2, 0], [2, 1]]]` |
| `grid.openings` | `[{segment: [[-1, 0], [-1, 1]], width: 1.2, offset: 0.0}]` |
| `grid.obstacles` | `[{cell: [-1, 0], offset: [0.0, 0.0], size: [2.0, 0.5], height: 3.0}]` |
| `start.cell` | `[-1, -2]` |
| `start.heading` | `90` degrees |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.waypoints` | `[[-1, 2], [-1, -2]]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `0` (finish on entering the final goal region) |
| `grid.route_waypoints` | `false` |
| `grid.shaping_weight` | `0.0` |
| `reward.mode` | `sparse` |

`grid.removed_walls`, `grid.floor_gaps`: all `[]`.

Use `grid.waypoints`; its last entry is the final goal. Leave `grid.fixed_goal`, `grid.goal_offsets`, and `grid.goal_set` unset.

### Layout: Goal Cell `[-1, -2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |   W1  |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +#######+##---##+#######+#######+#######+
  |       |   █   |       |       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |  S/G  |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `W1`: centre of cell `[-1, 2]`.
- `S/G`: centre of cell `[-1, -2]`, initially facing 90 degrees.
- Opening `[[-1, 0], [-1, 1]]`: centred narrow doorway; planned width 1.2 m.
- `█`: obstacle in `[-1, 0]`, full x/y size `[2.0, 0.5]` m and height 3.0 m.
- `#`: closed interior walls. Other grid lines are cell references; outer boundary walls remain present.

### Expected Route

1. **S01 — Straight movement (open floor):** move north from S at `[-1, -2]` toward the obstacle and doorway.
2. **S07 — Detour around obstacle:** pass on either side of the block centred in `[-1, 0]` and align with the doorway beyond it.
3. **S06 — Go through an opening (narrow):** cross the doorway between `[-1, 0]` and `[-1, 1]` and reach W1 at `[-1, 2]`.
4. **S11 — Turn around:** reverse travel direction near W1 and return through the same doorway, detouring around the obstacle again, to G at `[-1, -2]`.

The goal vector points directly at the current waypoint and switches to the next target when it is reached. No shortest-route guidance is provided.


## 06 LEVEL 02 - 02 — S01 + S02 + S04 + S05

Draft: The ant moves north through the lower passage, turns right toward a wide doorway, passes into the upper open area, and continues to the goal.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-2, -1], [-1, -1]], [[-2, -2], [-1, -2]], [[-2, -1], [-2, 0]], [[-1, -1], [-1, 0]], [[0, 0], [0, -1]], [[2, -1], [2, 0]], [[0, -2], [0, -1]], [[1, -2], [1, -1]], [[2, -2], [2, -1]]]` |
| `grid.openings` | `[{segment: [[1, 0], [1, -1]], width: 3.0, offset: 0.0}]` |
| `start.cell` | `[-1, -2]` |
| `start.heading` | `90` degrees |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[1, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `0` (finish on entering the final goal region) |
| `grid.route_waypoints` | `false` |
| `grid.shaping_weight` | `0.0` |
| `reward.mode` | `sparse` |

`grid.removed_walls`, `grid.obstacles`, `grid.floor_gaps`, `grid.waypoints`: all `[]`.

Use `grid.fixed_goal` for this layout. Leave `grid.goal_offsets` and `grid.goal_set` unset.

### Layout: Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |       |   G   |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       | --> +x
  +#######+#######+#######+---W---+#######+
  |       #       |       |       |       |
  +-------+-------+#######+#######+#######+
  |       #   S   |       |       |       |
  +-------+-------+-------+-------+-------+
```

- `G`: centre of cell `[0, 2]`.
- `S`: centre of cell `[-1, -2]`, initially facing 90 degrees.
- Opening `[[0, -1], [0, 0]]`: centred wide doorway; planned width 3.0 m.
- `#`: closed interior walls. Other grid lines are cell references; outer boundary walls remain present.

### Expected Route

1. **S02 — Straight movement (corridor):** leave S at `[-1, -2]` toward `[-1, -1]` through the lower passage.
2. **S04 — Navigate corner (right):** turn from +y toward +x near `[-1, -1]` to approach the doorway from its left side.
3. **S05 — Go through an opening (wide):** turn north to pass through the doorway between `[0, -1]` and `[0, 0]`.
4. **S01 — Straight movement (open floor):** continue north across the upper open area to G at `[0, 2]`.

No intermediate waypoints are used. The goal vector points directly at the final goal throughout the episode.

### Success Condition

Reach within 0.5 m of the centre of `[0, 2]`. No additional waiting is required. No heading condition is required.

Sparse reward is +1 at final success and 0 otherwise.


## 07 LEVEL 02 - 03 — S06 + S07 + S08 + S11

Draft: The ant crosses the lower room diagonally to W1, detours around an obstacle, passes through a narrow doorway to W2, then turns around and returns to its starting position.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-2, 0], [-2, 1]], [[0, 0], [0, 1]], [[1, 0], [1, 1]], [[2, 0], [2, 1]]]` |
| `grid.openings` | `[{segment: [[-1, 0], [-1, 1]], width: 1.2, offset: 0.0}]` |
| `grid.obstacles` | `[{cell: [-1, 0], offset: [0.0, 0.0], size: [2.0, 0.5], height: 3.0}]` |
| `start.cell` | `[2, -2]` |
| `start.heading` | `toward_goal` (toward the first active waypoint) |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.waypoints` | `[[-1, -1], [-1, 2], [2, -2]]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `0` (finish on entering the final goal region) |
| `grid.route_waypoints` | `false` |
| `grid.shaping_weight` | `0.0` |
| `reward.mode` | `sparse` |

`grid.removed_walls`, `grid.floor_gaps`: all `[]`.

Use `grid.waypoints`; its last entry is the final goal. Leave `grid.fixed_goal`, `grid.goal_offsets`, and `grid.goal_set` unset.

### Layout: Goal Cell `[2, -2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |   W2  |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |       |
  +#######+---N---+#######+#######+#######+
  |       |   █   |       |       |       | --> +x
  +-------+-------+-------+-------+-------+
  |       |   W1  |       |       |       |
  +-------+-------+-------+-------+-------+
  |       |       |       |       |  S/G  |
  +-------+-------+-------+-------+-------+
```

- `W2`: centre of cell `[-1, 2]`.
- `W1`: centre of cell `[-1, -1]`.
- `S/G`: centre of cell `[2, -2]`, initially facing the first active waypoint.
- Opening `[[-1, 0], [-1, 1]]`: centred narrow doorway; planned width 1.2 m.
- `█`: obstacle in `[-1, 0]`, full x/y size `[2.0, 0.5]` m and height 3.0 m.
- `#`: closed interior walls. Other grid lines are cell references; outer boundary walls remain present.

### Expected Route

1. **S08 — Diagonal across a room:** move northwest from S at `[2, -2]` to W1 at `[-1, -1]`.
2. **S07 — Detour around obstacle:** continue north, passing on either side of the block in `[-1, 0]`.
3. **S06 — Go through an opening (narrow):** pass through the doorway between `[-1, 0]` and `[-1, 1]` and reach W2 at `[-1, 2]`.
4. **S11 — Turn around:** reverse travel direction near W2, pass back through the doorway, and return across the lower room to G at `[2, -2]`.

The goal vector points directly at the current waypoint and switches to the next target when it is reached. No shortest-route guidance is provided.

### Success Condition

Visit the listed targets in order, entering within 0.5 m of each centre, and finish at `[2, -2]`. Passing a later target early does not advance the sequence. No additional waiting is required. This is the position-based condition currently expressible by the local template. The intended S11 heading requirement is specified as a TODO below.

Sparse reward is +1 on each intermediate waypoint arrival and +1 at final success (3 rewarded target completions in total), with 0 otherwise.


## 08 LEVEL 02 - 04 — S02 + S03 + S04 + S05 + S10

Draft: The ant follows a winding corridor up the left side, down through a gap corridor, across the bottom through a wide opening, and up the right side to the goal.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-1, 2], [0, 2]], [[1, 2], [2, 2]], [[-2, 1], [-1, 1]], [[-1, 1], [0, 1]], [[1, 1], [2, 1]], [[-2, 0], [-1, 0]], [[-1, 0], [0, 0]], [[1, 0], [2, 0]], [[-2, -1], [-1, -1]], [[-1, -1], [0, -1]], [[1, -1], [2, -1]], [[-2, -2], [-1, -2]], [[0, -2], [0, -1]], [[1, -2], [1, -1]]]` |
| `grid.openings` | `[{segment: [[1, -2], [2, -2]], width: 3.0, offset: 0.0}]` |
| `grid.floor_gaps` | `[{cell: [-1, 0], crossing: "y", width: 0.5, offset: 0.0, length: 5.0}]` |
| `grid.gap_depth` | `1.0` m |
| `start.cell` | `[-2, -2]` |
| `start.heading` | `90` degrees |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.fixed_goal` | `[2, 2]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `0` (finish on entering the final goal region) |
| `grid.route_waypoints` | `false` |
| `grid.shaping_weight` | `0.0` |
| `reward.mode` | `sparse` |

`grid.removed_walls`, `grid.obstacles`, `grid.waypoints`: all `[]`.

Use `grid.fixed_goal` for this layout. Leave `grid.goal_offsets` and `grid.goal_set` unset.

### Layout: Goal Cell `[2, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       #       |       #   G   |
  +-------+-------+-------+-------+-------+
  |       #       #       |       #       |
  +-------+-------+-------+-------+-------+
  |       #~~~~~~~#       |       #       | --> +x
  +-------+-------+-------+-------+-------+
  |       #       #       |       #       |
  +-------+-------+#######+#######+-------+
  |   S   #       |       |       W       |
  +-------+-------+-------+-------+-------+
```

- `S`: centre of cell `[-2, -2]`, initially facing 90 degrees.
- `G`: centre of cell `[2, 2]`.
- Opening `[[1, -2], [2, -2]]`: centred wide doorway; planned width 3.0 m.
- `~~~~~~~`: trench in `[-1, 0]`, crossed along y; planned width 0.5 m and length 5.0 m.
- `#`: closed interior walls. Other grid lines are cell references; outer boundary walls remain present.

### Expected Route

1. **S02 — Straight movement (corridor):** move north from S at `[-2, -2]` to the upper-left passage near `[-2, 2]`.
2. **S04 — Navigate corner (right):** turn east near `[-2, 2]`, then south near `[-1, 2]` to enter the corridor centred on `x = -1`.
3. **S10 — Get over a floor gap:** travel south across the trench in `[-1, 0]`. Both sides of this gap are walled.
4. **S03 — Navigate corner (left):** turn east near `[-1, -2]` and follow the bottom corridor.
5. **S05 — Go through an opening (wide):** cross the doorway between `[1, -2]` and `[2, -2]`.
6. **S03 — Navigate corner (left):** turn north near `[2, -2]` and follow the right corridor to G at `[2, 2]`.

No intermediate waypoints are used. The goal vector points directly at the final goal throughout the episode.

### Success Condition

Reach within 0.5 m of the centre of `[2, 2]`. No additional waiting is required. No heading condition is required.

Sparse reward is +1 at final success and 0 otherwise.


## 09 LEVEL 03 - 01 — S01 ~ S11

Draft: The ant crosses the lower room, climbs the left gap corridor, traverses the upper passage through a narrow opening and around an obstacle, visits the right-hand dead end, then returns to the final goal and holds its position.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[-2, 1], [-1, 1]], [[1, 1], [2, 1]], [[-2, 0], [-1, 0]], [[1, 0], [2, 0]], [[0, -1], [1, -1]], [[0, -2], [1, -2]], [[-1, 1], [-1, 2]], [[0, 1], [0, 2]], [[1, 1], [1, 2]], [[-1, -1], [-1, 0]], [[0, -1], [0, 0]], [[2, -1], [2, 0]]]` |
| `grid.openings` | `[{segment: [[-1, 2], [0, 2]], width: 1.2, offset: 0.0}]` |
| `grid.obstacles` | `[{cell: [1, 2], offset: [0.0, 0.0], size: [0.5, 2.0], height: 3.0}]` |
| `grid.floor_gaps` | `[{cell: [-2, 1], crossing: "y", width: 0.5, offset: 0.0, length: 5.0}]` |
| `grid.gap_depth` | `1.0` m |
| `start.cell` | `[-2, -2]` |
| `start.heading` | `0` degrees |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.waypoints` | `[[0, -2], [-2, -1], [-2, 2], [2, 2], [2, 0], [2, 2], [0, 2]]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `40` (hold the final goal for 1 second) |
| `grid.route_waypoints` | `false` |
| `grid.shaping_weight` | `0.0` |
| `reward.mode` | `sparse` |

`grid.removed_walls`: all `[]`.

Use `grid.waypoints`; its last entry is the final goal. Leave `grid.fixed_goal`, `grid.goal_offsets`, and `grid.goal_set` unset.

### Layout: Goal Cell `[0, 2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |   W3  |       N   G   |   █   |   W4  |
  +-------+#######+#######+#######+-------+
  |~~~~~~~#       |       |       #       |
  +-------+-------+-------+-------+-------+
  |       #       |       |       #   W5  | --> +x
  +-------+#######+#######+-------+#######+
  |   W2  |       |       #       |       |
  +-------+-------+-------+-------+-------+
  |   S   |       |   W1  #       |       |
  +-------+-------+-------+-------+-------+
```

- `W3`: centre of cell `[-2, 2]`.
- `G`: centre of cell `[0, 2]`.
- `W4`: centre of cell `[2, 2]`.
- `W5`: centre of cell `[2, 0]`.
- `W2`: centre of cell `[-2, -1]`.
- `S`: centre of cell `[-2, -2]`, initially facing 0 degrees.
- `W1`: centre of cell `[0, -2]`.
- Opening `[[-1, 2], [0, 2]]`: centred narrow doorway; planned width 1.2 m.
- `█`: obstacle in `[1, 2]`, full x/y size `[0.5, 2.0]` m and height 3.0 m.
- `~~~~~~~`: trench in `[-2, 1]`, crossed along y; planned width 0.5 m and length 5.0 m.
- `#`: closed interior walls. Other grid lines are cell references; outer boundary walls remain present.

### Expected Route

1. **S01 — Straight movement (open floor):** move east from S at `[-2, -2]` to W1 at `[0, -2]`.
2. **S08 — Diagonal across a room:** move northwest to W2 at `[-2, -1]`.
3. **S02 + S10 — Corridor movement and floor-gap crossing:** move north through `[-2, 0]`, cross the trench in `[-2, 1]`, and reach W3 at `[-2, 2]`.
4. **S04 + S06 + S07 — Right turn, narrow opening, and obstacle detour:** turn east at W3, pass N between `[-1, 2]` and `[0, 2]`, detour around the block at `[1, 2]`, and reach W4 at `[2, 2]`.
5. **S04 + S11 — Right turn and turnaround:** travel south from W4 to W5 at `[2, 0]`, then reverse direction and return to W4.
6. **S03 + S09 — Left turn and hold:** turn west at W4, pass the obstacle again, and remain at G `[0, 2]` for 40 consecutive control steps.

The goal vector points directly at the current waypoint and switches to the next target when it is reached. No shortest-route guidance is provided.


## 10 LEVEL 03 - 02 — S01 ~ S11

Draft: The ant leaves an upper-right open room, passes through a wide opening, crosses a gap and a narrow opening on the left, detours around an obstacle, inspects a central dead-end branch, then leaves through the lower-right goal and holds its position.

| Option | Planned value |
| --- | --- |
| `grid.grid_size` | `5` |
| `grid.cell_size` | `5.0` m |
| `grid.walls` | `none` (keep outer boundary walls) |
| `grid.closed_walls` | `[[[0, 2], [1, 2]], [[-2, 0], [-1, 0]], [[-1, 0], [0, 0]], [[0, 0], [1, 0]], [[1, -2], [2, -2]], [[-2, 1], [-2, 2]], [[-1, 1], [-1, 2]], [[0, 1], [0, 2]], [[-1, 0], [-1, 1]], [[0, 0], [0, 1]], [[1, 0], [1, 1]], [[2, 0], [2, 1]], [[-1, -1], [-1, 0]], [[1, -1], [1, 0]], [[2, -1], [2, 0]], [[-2, -2], [-2, -1]], [[-1, -2], [-1, -1]], [[0, -2], [0, -1]], [[1, -2], [1, -1]]]` |
| `grid.openings` | `[{segment: [[0, 1], [1, 1]], width: 3.0, offset: 0.0}, {segment: [[-2, -1], [-2, 0]], width: 1.2, offset: 0.0}]` |
| `grid.obstacles` | `[{cell: [-1, -1], offset: [0.0, 0.0], size: [0.5, 2.0], height: 3.0}]` |
| `grid.floor_gaps` | `[{cell: [-2, 0], crossing: "y", width: 0.5, offset: 0.0, length: 5.0}]` |
| `grid.gap_depth` | `1.0` m |
| `start.cell` | `[2, 2]` |
| `start.heading` | `180` degrees |
| `start.position_jitter` | `0.0` m |
| `start.heading_jitter` | `0.0` degrees |
| `grid.waypoints` | `[[1, 2], [2, 1], [-2, 1], [-2, -1], [0, -1], [0, 0], [0, -1], [2, -1], [2, -2]]` |
| `grid.goal_radius` | `0.5` m |
| `grid.hold_steps` | `40` (hold the final goal for 1 second) |
| `grid.route_waypoints` | `false` |
| `grid.shaping_weight` | `0.0` |
| `reward.mode` | `sparse` |

`grid.removed_walls`: all `[]`.

Use `grid.waypoints`; its last entry is the final goal. Leave `grid.fixed_goal`, `grid.goal_offsets`, and `grid.goal_set` unset.

### Layout: Goal Cell `[2, -2]`

```text
                     +y
                      ^
  +-------+-------+-------+-------+-------+
  |       |       |       #   W1  |   S   |
  +#######+#######+#######+-------+-------+
  |   W3  |       |       W       |   W2  |
  +-------+#######+#######+#######+#######+
  |~~~~~~~#       #   W6  #       |       | --> +x
  +---N---+#######+-------+#######+#######+
  |   W4  |   █   |   W5  |       |   W7  |
  +#######+#######+#######+#######+-------+
  |       |       |       |       #   G   |
  +-------+-------+-------+-------+-------+
```

- `W1`: centre of cell `[1, 2]`.
- `S`: centre of cell `[2, 2]`, initially facing 180 degrees.
- `W3`: centre of cell `[-2, 1]`.
- `W2`: centre of cell `[2, 1]`.
- `W6`: centre of cell `[0, 0]`.
- `W4`: centre of cell `[-2, -1]`.
- `W5`: centre of cell `[0, -1]`.
- `W7`: centre of cell `[2, -1]`.
- `G`: centre of cell `[2, -2]`.
- Opening `[[0, 1], [1, 1]]`: centred wide doorway; planned width 3.0 m.
- Opening `[[-2, -1], [-2, 0]]`: centred narrow doorway; planned width 1.2 m.
- `█`: obstacle in `[-1, -1]`, full x/y size `[0.5, 2.0]` m and height 3.0 m.
- `~~~~~~~`: trench in `[-2, 0]`, crossed along y; planned width 0.5 m and length 5.0 m.
- `#`: closed interior walls. Other grid lines are cell references; outer boundary walls remain present.

### Expected Route

1. **S01 — Straight movement (open floor):** move west from S at `[2, 2]` to W1 at `[1, 2]`.
2. **S08 — Diagonal across a room:** move southeast across the upper-right room to W2 at `[2, 1]`.
3. **S05 + S02 — Wide opening and corridor movement:** travel west through W between `[1, 1]` and `[0, 1]`, then continue to W3 at `[-2, 1]`.
4. **S03 + S10 + S06 — Left turn, floor gap, and narrow opening:** turn south at W3, cross the trench in `[-2, 0]`, pass N between `[-2, 0]` and `[-2, -1]`, and reach W4 at `[-2, -1]`.
5. **S03 + S07 — Left turn and obstacle detour:** turn east at W4, detour around the block at `[-1, -1]`, and reach W5 at `[0, -1]`.
6. **S11 — Turn around:** enter the north-facing branch to W6 at `[0, 0]`, reverse direction there, and return to W5.
7. **S02 + S04 + S09 — Corridor movement, right turn, and hold:** travel east to W7 at `[2, -1]`, turn south, and remain at G `[2, -2]` for 40 consecutive control steps.

The goal vector points directly at the current waypoint and switches to the next target when it is reached. No shortest-route guidance is provided.




