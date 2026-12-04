# Flow frames (`foilcfd_run`, `field_frames`)

Snapshots of the flow at fixed moments of simulated time, downsampled, for a
host program to replay as slices or volumes. Written by `foilcfd_run` when
the case sets

```json
"field_frames": { "every_s": 0.002, "downsample": 4 }
```

Each frame holds two scalar fields on a coarse grid, the air speed and the
gauge pressure, and on request the velocity vector as a third quantity.
Values are IEEE 754 half precision (binary16), so a frame of a 512 x 256 x
256 grid at `downsample` 4 is 2 MB, 5 MB with the velocity. The numbers come from the C
API (`foilcfd_read_field_blocks` in `include/foilcfd/foilcfd.h`); this note
is the file format and what the numbers mean. Nihil converts these files to
its own NVF volumes. For one plane of the flow while a run goes on (a
`preview` block, or the `foilcfd_live` tool), see [LIVE.md](LIVE.md).

## Case keys

| key | type | meaning |
|---|---|---|
| `every_s` | number, > 0 | Simulated time between frames [s]. The first frame is taken at `every_s`, then every `every_s` after it, rounded to whole time steps (at least one step apart). At most 10000 frames per run. |
| `downsample` | whole number, 1 to 64 | Source cells per frame cell along each axis. 1 keeps every cell. |
| `velocity` | boolean, optional (false) | Also write `velocity_ms`, the velocity vector of each frame cell. A frame then holds 10 bytes per frame cell instead of 4. |

`every_s` and `downsample` are required. Unknown keys are refused.

## Where the files go

One file per frame, next to the result JSON:

```
<result path without .json>.field.f<kkkk>.fff
```

`<kkkk>` is the frame index, 0-based, zero-padded to four digits (more digits
past 9999 frames are never written: the run refuses more than 10000). Without
`--out` the files go next to the case file, named after it. The result JSON
lists them:

```json
"field_frames": {
  "every_s": 0.002, "downsample": 4,
  "cells": [128, 64, 64], "origin_m": [0, 0, 0], "cell_m": 0.008,
  "world_to_tunnel": [1, 0, 0, 0, 1, 0, 0, 0, 1],
  "quantities": ["speed_ms", "pressure_pa"], "velocity": false,
  "frames": [ { "index": 0, "t_s": 0.002, "step": 250, "file": "run.field.f0000.fff" } ]
}
```

`file` is relative to the result JSON's folder. With `"velocity": true`
the list reads `["speed_ms", "pressure_pa", "velocity_ms"]`.

## Layout

All little-endian. A 256-byte header, a quantity table, then the data.

### Header (256 bytes)

| offset | type        | field             | meaning |
|-------:|-------------|-------------------|---------|
| 0      | char[8]     | magic             | `FOILFF01` (no terminator) |
| 8      | uint32      | version           | 1 |
| 12     | uint32      | header_bytes      | 256 (the quantity table starts here) |
| 16     | uint32[3]   | cells             | frame grid nx, ny, nz |
| 28     | uint32      | quantity_count    | quantities in the table (2, or 3 with the velocity) |
| 32     | uint32      | value_type        | 1 = IEEE 754 binary16 (the only type) |
| 36     | uint32      | downsample        | source cells per frame cell along each axis |
| 40     | uint32[3]   | source_cells      | the solver grid nx, ny, nz |
| 52     | uint32      | frame_index       | 0-based, as in the file name |
| 56     | float64     | t_s               | simulated time of the snapshot [s] |
| 64     | float64[3]  | origin_m          | tunnel-frame position of the frame grid's low corner [m] (the domain's `origin_m`) |
| 88     | float64     | cell_m            | frame cell edge [m] = solver cell size x downsample |
| 96     | float64[9]  | world_to_tunnel   | row-major rotation, v_tunnel = R v_world (the same matrix as `foilcfd_info::world_to_tunnel`) |
| 168    | float64     | density_kgm3      | reference air density the pressure is scaled with |
| 176    | uint64      | step              | solver step of the snapshot |
| 184    | uint8[72]   | reserved          | 0 |

### Quantity table (40 bytes per quantity, right after the header)

| offset | type     | field      | meaning |
|-------:|----------|------------|---------|
| 0      | char[32] | name       | NUL-padded ASCII: `speed_ms`, then `pressure_pa`, then (when asked for) `velocity_ms` |
| 32     | uint32   | components | 1 for the speed and the pressure, 3 for the velocity |
| 36     | uint32   | reserved   | 0 |

This is the quantity table of Nihil's NVF (`NIHILVF1`), so a converter copies
it across.

### Data

Starts at `header_bytes + 40 * quantity_count`. For each quantity in table
order: `nx * ny * nz * components` binary16 values, x fastest, then y, then
z. A vector's components are interleaved per cell (`u v w`, then the next
cell), as NVF stores one. Frame cell `(i, j, k)` spans the tunnel-frame box
`origin_m + [i, i+1) * cell_m` along x, and likewise along y and z.

## What the values are

Frame cell `(i, j, k)` covers the solver cells
`[i*d, (i+1)*d) x [j*d, (j+1)*d) x [k*d, (k+1)*d)`, `d` = `downsample`. The
frame grid is `floor(source_cells / d)` along each axis: when a source size
is not a multiple of `d`, the last few cell layers on the high side (the
outlet end, the ceiling, the back wall) are left out.

Only plain fluid cells count. Solid cells (bodies, the ground layer) and the
boundary layers of the domain (inlet, outlet, slip walls) do not.

- `speed_ms`: the magnitude of the mean velocity of the block's fluid cells
  [m/s]. Speed does not depend on the frame, so world and tunnel agree.
- `velocity_ms`: the mean velocity of the block's fluid cells [m/s], three
  components in the TUNNEL frame (the axes of the grid: x downstream, y up).
  A host that draws in world axes turns each vector with the transpose of
  `world_to_tunnel`: v_world = R^T v_tunnel. `speed_ms` is its magnitude.
- `pressure_pa`: the mean gauge pressure of the block's fluid cells [Pa],
  `cs^2 (rho_lat - 1)` scaled to SI with `density_kgm3` (the same pressure
  `foilcfd_read_field` returns).
- A block with no fluid cell (inside a body, or the boundary layer of the
  domain at `downsample` 1) holds a quiet NaN (`0x7E00`) in every quantity
  and component. Mask on NaN.

Half precision keeps about three significant digits: 0.1 % of a value, plenty
for a picture and for slices, not for integrating loads (use the result's
loads for that). Values past 65504 in magnitude (a gauge pressure over
65 kPa) are stored as infinity; no run in the low-Mach range this solver
covers gets there.

The velocity is the solver's first moment `sum(c f) / rho` at the snapshot.
Inside an actuator disk or line, where the body force acts, the physical
velocity of the exact difference method is that plus half the step's force
over density; the difference is a fraction of a per cent of the local speed
and is not added to frames.

Snapshots are instants, not averages: unsteady flow (a wake, blade passing)
shows as it was at `t_s`.

## Reading it (C)

```c
#pragma pack(push, 1)
typedef struct { char magic[8]; uint32_t version, header_bytes, cells[3], quantity_count,
                 value_type, downsample, source_cells[3], frame_index; double t_s, origin_m[3],
                 cell_m, world_to_tunnel[9], density_kgm3; uint64_t step;
                 uint8_t reserved[72]; } fff_header; /* 256 */
typedef struct { char name[32]; uint32_t components, reserved; } fff_quantity; /* 40 */
#pragma pack(pop)
```

Check `magic`, `version == 1` and `value_type == 1`, read `quantity_count`
table entries starting at `header_bytes`, then the data.
