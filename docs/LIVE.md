# Live runs (`foilcfd_live`) and preview files (`foilcfd_run`, `preview`)

`foilcfd_live` runs one case on the GPU until it is told to stop and streams
what the flow is doing many times a second: a plane of speed, pressure,
vorticity or Q, the in-plane velocity for tracers, every body's loads, each
rotor's thrust, torque and power, the gauge pressure on every STL triangle
and, when asked, the whole flow downsampled into a volume (velocity, Q and
|vorticity|) for a viewer that draws it in 3-D. Commands come back as text lines: pause, a rotor's speed, the
inflow, the plane. A host (Nihil's Sandbox) paints the stream on the model
while the air runs.

`foilcfd_run` writes the same stream format into a small file beside its
result when the case has a `preview` block, so a host can show a batch run's
newest picture while the job runs.

Both read frames from the C API: `foilcfd_read_slice` (in
`include/foilcfd/foilcfd.h`) reduces one cell layer to a block-averaged
binary16 picture on the device, so a 256 x 128 plane costs 64 KiB on the bus,
not the megabytes of a velocity box read. `foilcfd_read_volume` does the
same for the whole grid: block means of the velocity, the Q-criterion and
|vorticity|, five binary16 planes (see "Volume").

## Command line

```
foilcfd_live <case.json> [options]
foilcfd_live --version | --build-info
```

| option | meaning |
|---|---|
| `--connect <host>:<port>` | Stream over a TCP connection to the viewer instead of stdout/stdin. Loopback only: `127.0.0.1` or `localhost`. |
| `--token <text>` | Sent in the greeting on `--connect`, so the viewer knows the connection is the one it started. Letters, digits, `-` and `_`, at most 128. |
| `--fps <n>` | Frames per second to aim at, 1 to 60 (default 20). |
| `--axis x\|y\|z` | The plane's normal, tunnel frame (default: the case's `preview` block, else `z`). |
| `--position <m>` | The plane's tunnel-frame coordinate (default: the `preview` block's `position_m`, else through the first rotor's point, else the middle of the bodies' voxel boxes, else the middle of the grid). |
| `--quantity speed\|pressure\|vorticity\|q` | The plane's scalar (default: the `preview` block's, else `speed`). |
| `--max-pixels <n>` | Longest side of the plane in pixels, 32 to 1024 (default: the `preview` block's, else 256). |
| `--no-surface` | Leave out the per-triangle pressure. |
| `--no-velocity` | Leave out the two in-plane velocity planes (sent by default). |
| `--shear` | Also send each triangle's wall shear after its pressure (off by default; see "Wall shear"). |
| `--volume <stride>` | Also send the downsampled volume (see "Volume"), at most ten times a second. 0 picks the finest stride the budget allows; a finer stride is raised to it. Off by default. |
| `--quiet` | No progress lines on stderr. |

The case is the one `foilcfd_run` reads, through the same parser
(`src/tools/foilcfd_case.h`), and is refused the same way (exit 2). Its
`run`, `history`, `surface_loads` and `field_frames` keys are accepted and
left unused: a live run lasts until it is told to stop. Speed tables
(`motion.speed_ms`, `motion.yaw_deg`, a rotor's `rpm` table) play over simulated time until a
command sets that speed by hand.

Every STL body's surface is measured on every step call (the pressure needs
it); modelled rotors (`rotor_model` disk or line) have no triangles.

### Exit codes

| code | meaning |
|---|---|
| 0 | A `quit`, or the end of input (the viewer gone). |
| 1 | The library refused something or the flow diverged; an `error` or `diverged` event said why first. |
| 2 | Usage error, an invalid case, or `--connect` could not reach the viewer. |

On every way out the simulation is destroyed first (the GPU memory is free),
then a `bye` event is sent, then the writer gets up to 2 s to drain before
the transport is cut.

## Threads

- **Solver thread** (the main one) owns the simulation. It steps in chunks
  sized from the last call's own time so a chunk lasts about one frame
  interval (never more than 0.05 s, so a command waits at most about that
  long; see "Throughput"), applies the waiting commands between chunks, and
  captures a frame when one is due.
- **Writer thread** owns the output. The solver hands it the newest frame
  through one slot: a frame not yet written when the next arrives is
  replaced and counted as dropped, so a slow viewer never stalls the solver.
  Hello and event messages queue (at most 256) and are never dropped while
  there is room.
- **Reader thread** turns input bytes into command lines of at most 256
  printable ASCII characters. A longer line is refused whole (an `error`
  event); a control or non-ASCII byte becomes `?`, so the line does not parse
  as a command. At most 64 lines wait; past that the oldest go and an
  `error` event says how many. The end of input is a quit.

Frame pacing adapts: when frames are being dropped the interval stretches
(up to 8 times), and capture never takes more than about 15 % of wall time.

## Throughput

A frame's `steps_per_s` is the steps of the last `foilcfd_step` calls over
the time those calls took, smoothed. A call costs a part per step and a
fixed part: at its end the loads of every body and the per-triangle forces
of every armed surface are measured twice, on its last two steps
(`foilcfd_get_surface_forces` in `include/foilcfd/foilcfd.h`).

The fixed part is small. A still body's wall links and the triangle each
one loads are found once, when the surface is armed, and every measurement
after walks that list; before, every measurement searched the triangles
again, and on a coarse grid a finely meshed part made each link read every
triangle of the part. Measured on an RTX 5090 with eleven parts of 15,764
triangles together (a propeller stand, wall model on):

| grid | per step | fixed part of a call, before | now |
|---|---|---|---|
| 92 x 40 x 50, 16 mm | 0.03 ms | 33 ms (43 ms with the card shared) | 0.35 ms |
| 146 x 64 x 80, 10 mm | 0.09 ms | 40 ms (50 ms with the card shared) | 0.44 ms |

The fixed part sat at the 0.05 s chunk itself, so what those runs made hung
on what else used the card: 8,100 to 10,400 and 1,350 to 1,720 steps a
second with the card to themselves, 60 to 80 once anything else drew on it
(the viewer's own picture is enough), where the chunk stayed at the 4 steps
it starts from. They now make about 31,000 and 11,400, which is the grid's
own rate (1 / per step), and 22,000 to 29,000 and 7,200 to 9,700 beside
other work on the card. A resolved rotor still pays the search in each of
its two measurements (its links map to its triangles through an angle that
moves every step), and a still body a rotor's swept box reaches pays it once
per call in which the rotor was re-voxelized.

The chunk is sized by direction (`nextChunk` in `src/tools/live_frames.h`):
a call that came in under the target grows the chunk by the ratio of the
two, and by one step at the least; a call that ran over shrinks it by the
ratio. It comes to rest at the chunk whose call fills the target whatever
it started from, so a run held up for a moment (a busy card, a quality
change in the viewer) finds its rate again. A call dearer than the target
however short runs one step at a time: commands are still heard after every
call.

`tests/test_live_throughput.cpp` holds both down (the armed cost of a call
on three finely meshed spheres, and the chunk rule on a cost model); given a
case file it prints the same call-cost table for that case and checks
nothing, which is the way to see where a slow live run's time goes.

## Transport

**stdio** (default): the stream goes to stdout in binary mode, commands come
from stdin, progress lines go to stderr.

**socket** (`--connect`): the viewer listens on a loopback port; the tool
connects, turns on `TCP_NODELAY`, and sends one ASCII greeting line before
the stream:

```
FOILCFD_LIVE 1 <token>\n
```

Commands come back over the same connection. A viewer should drop a
connection whose greeting is not that line with its own token.

## The stream

Every number is little-endian. The stream is a sequence of messages, each a
16-byte envelope and a payload:

| offset | type | field |
|---|---|---|
| 0 | char[4] | `FLV1` |
| 4 | u16 | version, 1 |
| 6 | u16 | kind: 1 hello, 2 frame, 3 event |
| 8 | u32 | payload bytes (a reader should refuse more than 64 MiB) |
| 12 | u32 | sequence number, counting every message the writer sent |

The first message is the hello. Frames and events follow in any order.

### Hello (kind 1)

One JSON object (UTF-8):

| key | meaning |
|---|---|
| `foilcfd_live` | 1 |
| `library` | `foilcfd_version_string()` |
| `mode` | `"live"`, or `"preview"` in a preview file |
| `name` | the case's `name`, when it has one |
| `device` | the GPU's name |
| `cells` | `[nx, ny, nz]` |
| `cell_m` | cell edge [m] |
| `origin_m` | the grid's low corner, tunnel frame [m] |
| `world_to_tunnel` | row-major 3 x 3: `v_tunnel = R v_world` |
| `time_step_s` | one lattice step [s] |
| `reference_speed_ms` | the speed the lattice was scaled for; an `inflow` command is capped at it |
| `density_kgm3` | the air's density |
| `inflow_max_ms` | the case's inflow speed |
| `q_rate_s` | the rate Q is normalised by, `reference_speed_ms / cell_m` [1/s]: the Q plane and the volume's Q plane are Q / q_rate_s^2 |
| `bodies` | one object per body, in case order: `name`, `model` (`"stl"`, `"disk"` or `"line"`), `triangles` (pressure values each frame carries, 0 for none), `rotor`; a rotor adds `omega_max_rads`, `rpm_max` (the speed the case built for: a command cannot pass it), `axis`, `point_m` (world frame) and `speed_settable` (false for a disk) |
| `slice` | the first plane: `axis` (`"x"`, `"y"` or `"z"`), `quantity`, `position_m` (tunnel frame), `max_pixels`, `velocity` (whether frames carry velocity planes), `shear` (whether bodies carry wall shear) |
| `volume` | `on` (whether frames carry the volume) and `stride` (cells per block edge it is, or would be, sent at) |
| `pace` | 0: the run starts as fast as the card goes. Its presence says the tool takes `pace` (see "Pace"); an older tool has no such key and refuses the command |

### Frame (kind 2)

A 128-byte header:

| offset | type | field |
|---|---|---|
| 0 | u64 | step |
| 8 | f64 | simulated time [s] |
| 16 | f64 | solver steps per wall second (smoothed) |
| 24 | f64 | frames written per wall second (smoothed) |
| 32 | f64 | inflow speed in effect [m/s] |
| 40 | u32 | flags: 1 paused (a still), 2 ramping (the startup ramp still scales the speeds), 4 preview, 8 velocity planes follow, 16 the volume follows the bodies |
| 44 | u32 | body count |
| 48 | u32 | plane normal: 0 x, 1 y, 2 z (tunnel frame) |
| 52 | u32 | plane quantity: 0 speed [m/s], 1 gauge pressure [Pa], 2 vorticity along the normal [1/s], 5 Q / q_rate_s^2 (dimensionless) |
| 56 | u32 | n0, pixels along the first in-plane axis |
| 60 | u32 | n1, pixels along the second in-plane axis |
| 64 | f64 | the plane's coordinate along its normal, at the cell layer's centre [m] |
| 72 | f64 | pixel edge [m] (cell edge times the block) |
| 80 | f64 | the grid's origin along the first in-plane axis [m] |
| 88 | f64 | the grid's origin along the second in-plane axis [m] |
| 96 | f32 | smallest finite value of the scalar plane (0 when none) |
| 100 | f32 | largest finite value of the scalar plane (0 when none) |
| 104 | u32 | frame index (0, 1, 2 ...) |
| 108 | u32 | frames dropped so far |
| 112 | f64 | throughput [MLUPS] |
| 120 | u32 | 0 |
| 124 | u32 | 0 |

The in-plane axes, in order, are (y, z) for a plane square to x, (x, z) for
y and (x, y) for z. Pixel (i, j) covers in-plane cells [i b, (i+1) b) x
[j b, (j+1) b) of one cell layer, where b is the block the tool chose so the
longer side is at most `max_pixels` (b = pixel edge / cell edge). Its centre
is at `origin0 + (i + 0.5) * pixel_m`, `origin1 + (j + 0.5) * pixel_m`.

Then:

1. **The scalar plane**: n0 * n1 binary16 values, the first in-plane axis
   fastest, padded with zeros to a multiple of 8 bytes. Only plain fluid
   cells count; a pixel with none (inside a body) is the quiet NaN `0x7E00`;
   a value past 65504 is infinity (the conventions of FIELD_FRAMES.md).
2. **Velocity planes** (flag 8 only): two more planes of n0 * n1 binary16,
   each padded to 8 bytes: the mean velocity component along the first
   in-plane axis, then along the second [m/s], tunnel frame, `0x7E00` where
   there is no fluid. They are the in-plane flow a viewer moves tracers in.
3. **Bodies**, in case order, each a 96-byte record:

   | offset | type | field |
   |---|---|---|
   | 0 | f64[3] | force on the body [N], world frame |
   | 24 | f64[3] | moment about its moment reference [N m] |
   | 48 | f64 | rotor thrust [N] |
   | 56 | f64 | rotor torque [N m] |
   | 64 | f64 | rotor shaft power [W] |
   | 72 | f64 | rotor speed [rad/s] |
   | 80 | f64 | rotor angle [rad] |
   | 88 | u32 | triangles whose pressure follows |
   | 92 | u32 | flags: 1 rotor (the rotor fields are filled), 2 pressure follows, 4 wall shear follows the pressure |

   followed, when the triangle count is not 0, by that many binary16 gauge
   pressures [Pa] in `foilcfd_get_triangles` order (the STL's facets less the
   degenerate ones), padded to 8 bytes. The pressure is
   `p = -(sum F . n) / (sum A)` over the triangle's **patch**, from each
   triangle's measured force F, unit outward normal n and area A: positive
   pushes into the wall.

   The patch is the triangles whose centroids lie within one cell of the
   triangle's own (its cell-sized bin and the 26 around it) and that face
   the same way (the axis the normal leans to most, and its sign), and its
   area is never taken as less than one cell face. The solver hands each
   wall link's force to the nearest triangle, so on a mesh finer than the
   grid most triangles hold no force and a few hold a cell's worth: one
   such triangle's force over its own area is thousands of pascals on a
   body whose dynamic pressure is under one (docs/SURFACE_LOADS.md,
   "integrate over patches of a few cells"). A triangle a few cells wide
   or wider is alone in its patch and reads `-(F . n) / A` as before.

   With flag 4 (the stream asked for it: `--shear` or `shear on`), the
   pressures are followed by the same triangles' **wall shear**: three
   binary16 per triangle, x, y, z [Pa], world frame, padded to 8 bytes.
   It is `tau = sum (F - (F . n) n) / (sum A)`, the tangential parts of
   the same measured forces over the same patch. On a triangle alone in
   its patch, pressure and shear together give its force back:
   `F = A (tau - p n)`; on a fine mesh they give the patch's. The body's
   whole force is in its record. With the wall model on, F carries the modelled wall
   friction (`foilcfd_get_surface_forces`), so the shear summed over a body
   is the friction the wall model applies; on one small facet it also holds
   what the staircase leaves tangential (docs/SURFACE_LOADS.md, "What the
   forces are"), which averages out over a face. A triangle of zero area
   reads NaN (`0x7E00`). A frame without flag 4 is laid out exactly as
   before, so a reader that skips the shear block only when flag 4 is set
   reads both.

4. **The volume** (flag 16 only), after the last body: see "Volume". A
   frame without flag 16 ends with its last body record, exactly as frames
   always have.

The loads are the last step call's, so they move from frame to frame; a
viewer that wants a steady figure averages them.

### Q on the plane

Quantity 5 (`quantity q`) is the Q-criterion of Hunt, Wray & Moin,
Q = 0.5 (|Omega|^2 - |S|^2) = -0.5 sum_ij (du_i/dx_j)(du_j/dx_i), from the
full 3-D velocity gradient at every fluid cell of the layer (central
differences, one-sided next to a wall or the grid's edge; the neighbours
along the plane's normal count too). Positive Q is a vortex core, negative
is strain. Q is in 1/s^2 and easily passes binary16's 65504, so the plane
carries Q / q_rate_s^2 with q_rate_s = `reference_speed_ms / cell_m` (the
hello's `q_rate_s`): a dimensionless number of order 0.01 to 10 in a real
flow. A fluid cell walled in along some axis has no gradient and is left out
of its pixel's mean; a pixel with none left is NaN.

### Volume

With `volume on` (or `--volume`), a frame may carry the whole flow, block
averaged on the device (`foilcfd_read_volume`), after its bodies. Block
(i, j, k) covers cells [i s, (i+1) s) x [j s, (j+1) s) x [k s, (k+1) s) for
the stride s; the block grid is floor(n / s) per axis and its centre is at
`origin + (i + 0.5) * block_m` (tunnel frame). Only plain fluid cells count.
The gradient behind Q and |vorticity| is taken at full resolution, cell by
cell, before anything is averaged, so a vortex thinner than a block still
shows in its block.

A 64-byte header:

| offset | type | field |
|---|---|---|
| 0 | u32 | nx, blocks along x |
| 4 | u32 | ny |
| 8 | u32 | nz |
| 12 | u32 | stride, cells per block edge |
| 16 | f64 | block edge [m] (cell edge times the stride) |
| 24 | f64[3] | the grid's low corner, tunnel frame [m] |
| 48 | f64 | q_rate_s [1/s] (as in the hello) |
| 56 | u32 | planes, 5 |
| 60 | u32 | 0 |

then five planes of nx * ny * nz binary16, x fastest, then y, then z, each
padded with zeros to a multiple of 8 bytes:

| plane | value |
|---|---|
| 0 | mean velocity u [m/s], tunnel frame |
| 1 | mean velocity v [m/s] |
| 2 | mean velocity w [m/s] |
| 3 | mean Q / q_rate_s^2 (see "Q on the plane") |
| 4 | mean vorticity magnitude, the length of curl u [1/s] |

A block with no fluid cell (inside a body) is the quiet NaN `0x7E00` in all
five planes; a value past 65504 is infinity. A block whose fluid cells all
lack a gradient (one cell in a crack) has its velocity and 0 for Q and
|vorticity|.

**Budget.** A volume holds at most 524,288 blocks (2^19: five planes of
them are 5 MiB) and at most 96^3. `volume on` with no stride, or stride 0,
picks the smallest stride that fits; a smaller stride asked for is raised to
it and the `ack` says so; a stride is never more than 64 nor more than the
grid's smallest dimension. The hello's `volume.stride` is the stride in
effect.

**Rate.** The volume rides at most one frame per 0.1 s of wall time; the
frames between carry none (flag 16 clear), so a viewer keeps its last
volume. A still (a paused frame) always carries it. Its capture time counts
in the 15 % capture budget like any frame's, so a volume that is dear to read
thins the frames out by itself. The progress line on stderr gives the
stride, the time of a frame with the volume and the bytes with and without
it.

Preview files (`foilcfd_run`'s `preview` block) never carry a volume.

**Older readers.** The volume comes after everything a reader of the
earlier layout knows and only behind flag 16, which only a viewer that sent
`volume on` (or started the tool with `--volume`) ever sees. A frame without
it is byte for byte the layout above.

### Event (kind 3)

One JSON object with `event` and, where it applies, `command` (the line it
answers) and `message`:

| event | when |
|---|---|
| `ack` | A command was done; `message` says when a value was clamped. |
| `error` | A command was refused (`message` says why), a line was too long, lines were dropped, or the run failed. |
| `paused` | `pause` took effect. |
| `resumed` | `resume` took effect. |
| `diverged` | The flow diverged; the run ends with exit 1. |
| `bye` | The last message: the simulation is already destroyed. |

## Commands

One per line, words separated by spaces. Each is answered by an event.

| command | effect |
|---|---|
| `pause` | Stop stepping; a still frame (flag 1) is sent, and again whenever the plane changes. |
| `resume` | Step again. |
| `rotor <i> rpm <x>` / `rotor <i> omega <x>` | Set body i's rotor speed. Capped at the speed the case built for (the time step was fixed by it), with the sign kept; refused for a disk (its loading is one operating point) and for a body that is not a rotor. The rotor's table stops playing. |
| `inflow <m/s>` | Set the inflow speed along the case's inflow direction (a moving ground follows in proportion). Capped at the reference speed; refused when the case has no inflow direction. The speed table stops playing. |
| `yaw <deg>` | Turn the inflow about the tunnel's up (+y), right-handed: the air then meets the bodies at that angle, as a car's sideslip in a turn does (`foilcfd_set_inflow_yaw`; a moving ground turns with it). Clamped to +-45 degrees; refused when the case has no inflow direction or its side walls are not `periodic` (the cross flow must leave through one side and come back in through the other). The yaw table stops playing. |
| `slice <x\|y\|z> <m>` | Move the plane: its normal and its tunnel-frame coordinate (clamped into the grid). |
| `quantity <speed\|pressure\|vorticity\|q>` | The plane's scalar (`q`: see "Q on the plane"). |
| `velocity <on\|off>` | Send the velocity planes or not. |
| `shear <on\|off>` | Send each triangle's wall shear after its pressure or not (flag 4 on the body records). |
| `volume on [stride]` | Send the downsampled volume (flag 16) from now on, at most every 0.1 s. No stride, or 0: the finest the budget allows; a finer one is raised to it and the `ack` names the stride in effect. |
| `volume off` | Stop sending the volume. |
| `pace max` / `pace <x>` | Hold the solver to `x` simulated seconds per real second (slow motion), or let it run as fast as the card goes (`max`, the start of every run). `x` above 0; outside 1e-6 to 1000 it is clamped and the `ack` says so. See "Pace". |
| `fps <n>` | Frames per second to aim at, 1 to 60. |
| `pixels <n>` | Longest side of the plane, 32 to 1024. |
| `quit` | Stop: exit 0. |

Anything else is refused with an `error` event naming the commands.

### Pace

`pace <x>` holds the run to `x` simulated seconds per real second: `pace
0.001` shows a millisecond of flow each second, so a 6000 rpm rotor turns
at 6 rpm of real motion and its blades crawl through their own wake. The
solver earns `x` simulated seconds for every real second and steps only
what it has earned, in whole lattice steps; the frames keep their rate
(`fps`), so a stretch with no step to take sends the same state again and
a viewer that eases by simulated time stays smooth. A run held up (a busy
card, a slow viewer) owes at most a quarter of a real second of its pace
and never bursts ahead to catch up. A pace the card cannot reach runs as
fast as the card goes. `pause` still stops stepping and `resume` starts the
pace's account again from nothing; `pace max` lets the run go.

While paced, a frame's `steps_per_s` is the rate the run is held to (at
most the card's own), so `steps_per_s x time_step_s` is the simulated
seconds per real second the viewer sees. `sim_time_s` is the simulated time
of the state the frame carries.

A tool from before `pace` has no `pace` key in its hello and answers the
command with an `error` event: such a run goes as fast as the card goes.

## Preview file

A case may carry

```json
"preview": { "every_s": 1, "quantity": "speed", "axis": "z", "position_m": 0.2, "max_pixels": 256 }
```

| key | type | meaning |
|---|---|---|
| `every_s` | number, 0.1 to 60 | Wall-clock seconds between pictures (default 1). |
| `quantity` | `"speed"`, `"pressure"` or `"vorticity"` | The plane's scalar (default speed). |
| `axis` | `"x"`, `"y"` or `"z"` | The plane's normal, tunnel frame (default z). |
| `position_m` | number | The plane's tunnel-frame coordinate (default as for `foilcfd_live`). |
| `max_pixels` | whole number, 32 to 1024 | Longest side of the plane (default 256). |

Every key is optional; unknown keys are refused. `foilcfd_live` takes the
block's values as its own defaults.

`foilcfd_run` then keeps

```
<result path without .json>.preview.flv
```

(next to the case file, named after it, without `--out`) and names it in the
result JSON as `"preview": "<file name>"`. The file holds exactly two
messages: the hello (`mode` `"preview"`, sequence 0) and the newest frame
(flag 4, no velocity planes). It is written at chunk boundaries the run has
anyway, at most once per `every_s` of wall time and once more at the end,
and replaced atomically (written beside and renamed), so a reader never sees
half a file; a write the system refuses (a reader holding the file without
delete sharing on Windows) skips that picture and never ends the run.
Reading the plane does not change the solution. Per-triangle
pressure is in it only when the case sets `surface_loads`.
