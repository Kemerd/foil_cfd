# Surface loads (`foilcfd_run`, `surface_loads`)

The aerodynamic load on every STL triangle of every body, in a small binary
file per body, for a structural solver to apply as surface tractions. Written
by `foilcfd_run` when the case sets `"surface_loads"`:

| value | what is written |
|---|---|
| `true` | one file per body, averaged over the run's averaging window (below) |
| `{ "frames": N }` | the averaged file, plus the window cut into `N` time frames, one file per frame and body (see "Time frames") |
| `{ "every_s": T }` | the same, with frames `T` seconds of simulated time long |
| `false` or absent | nothing |

The numbers come from the C API (`foilcfd_get_triangles`,
`foilcfd_get_surface_forces` in `include/foilcfd/foilcfd.h`); this note is
the file format and what the numbers mean. Bodies without geometry (an
actuator disk or line, `rotor_model`) have no triangles and get no file.

## Where the files go

One file per body, next to the result JSON:

```
<result path without .json>.body<i>.fsl
```

`<i>` is the body's index in the case's `bodies` array (0-based). Without
`--out` the result goes to stdout and the files go next to the case file,
named after the case file the same way. The result JSON lists them:

```json
"surface_loads": [
  { "body": 0, "name": "chassis", "file": "run.body0.fsl", "triangles": 51234,
    "samples": 100, "from_time_s": 0.031, "to_time_s": 0.062,
    "pressure_force_n": [..], "shear_force_n": [..], "unmapped_links": 0 }
]
```

`file` is relative to the result JSON's folder. `pressure_force_n` and
`shear_force_n` are the sums over the file's triangles, which a reader can
use as a checksum. Their sum equals the body's mean `force_n` over the same
samples, to float rounding.

## Layout

All little-endian. A 128-byte header, then one 52-byte record per triangle.

### Header (128 bytes)

| offset | type       | field            | meaning |
|-------:|------------|------------------|---------|
| 0      | char[8]    | magic            | `FOILSL01` (no terminator) |
| 8      | uint32     | version          | 1 |
| 12     | uint32     | header_bytes     | 128 (records start here) |
| 16     | uint64     | triangle_count   | records that follow, = triangles the STL reader kept (see below) |
| 24     | uint32     | body_index       | index in the case's `bodies` |
| 28     | uint32     | is_rotor         | 1 for a rotor (spinning body), else 0 (a body on a `rotation_deg` schedule is 0, with omega and axis 0: its turn is not a spin to load the structure with) |
| 32     | float64    | from_time_s      | first sample averaged [s of simulated time] |
| 40     | float64    | to_time_s        | last sample averaged [s] |
| 48     | uint32     | samples          | snapshots averaged |
| 52     | uint32     | record_bytes     | 52 |
| 56     | float64    | omega_rads       | rotor angular velocity at the end of the run [rad/s], signed, right-handed about `axis`; 0 for a still body |
| 64     | float64[3] | axis             | rotor axis, unit, world frame (0,0,0 for a still body) |
| 88     | float64[3] | axis_point_m     | a point on the rotor axis, world [m] |
| 112    | float64    | density_kgm3     | air density the loads were scaled with |
| 120    | uint32     | unmapped_links   | wall links no triangle was found for (their force is in no record; 0 in a sane run) |
| 124    | uint32     | reserved         | 0 |

### Record (52 bytes, one per triangle, in STL file order)

| offset | type       | field              | meaning |
|-------:|------------|--------------------|---------|
| 0      | float32[3] | centroid_m         | triangle centroid, world frame [m] |
| 12     | float32[3] | normal             | unit normal from the STL winding (right-hand rule over the vertices); points out of the body for an outward-wound STL |
| 24     | float32    | area_m2            | triangle area [m^2] |
| 28     | float32[3] | pressure_force_n   | normal part of the air's force on this triangle [N], world |
| 40     | float32[3] | shear_force_n      | tangential part [N], world |

Records are in the order of the triangles in the STL file, so record `k`
belongs to facet `k` of the file, with one exception: the STL reader drops
facets with two vertices bit-for-bit equal (any pair; src/geom/stl.cpp,
hasIdenticalVertices), so when a file holds such
slivers the later records shift down by one for each. `triangle_count` is
what was kept, and `foilcfd_get_triangles` returns the same list. A facet
with zero area that was kept has a zero normal; any force it collected is
all in `shear_force_n`, so the records still sum to the body's force.

## Frame and pose

Positions, normals and forces are in the case's world frame, in the pose the
case placed the body in: its `scale`, `rotation_*` and `translation_m`
applied. A rotor is reported at its placed pose, which is angle 0. Each sample's
forces are rotated back by the angle the rotor had turned at that sample, so a
blade's record holds the load that blade carries in its own frame, averaged
over the window. A structural model of the rotor at rest therefore takes the
records as they are. It also adds the centrifugal load from
`omega_rads`, `axis` and `axis_point_m` (rho_material * omega^2 * r, r the
distance from the axis), which the aerodynamic records do not include.

A body moved by a prescribed `motion` (a rotation about its hinge and up to
three translations, docs/MOVING_BODIES.md) is treated the same way: its
records are in the placed pose, and each sample's links are taken back
through the pose its cells were cut at (turned back by the angle, slid back
by the offset), the forces turned back with them. The aerodynamic records
carry no inertial load of the motion; a structural model of a moving part
adds its own from the schedule.

## What the forces are

The solver measures loads by momentum exchange on the bounce-back links. Each
link joins a fluid cell to a solid cell of the body; its force is the gauge
momentum the population carries off the wall, Galilean-invariant (Wen et al.
2014). With the wall model on, the link force also includes the modelled wall
shear. Each link's force goes to the triangle nearest the link's midpoint,
with the midpoint taken back to the placed pose for rotors. For each triangle:

- `F` = the sum of its links' forces;
- `pressure_force_n` = `(F . n) n`, the part along the triangle's normal;
- `shear_force_n` = `F - (F . n) n`, the rest.

The pressure part is area-weighted by construction. A face that is stepped on
the grid sends pressure through links on each step, in proportion to the face
area each step exposes, so a facet collects about `-p A n`. The shear is the
tangential momentum exchange: wall friction (resolved, or modelled by the
wall function) plus what the staircase leaves in the tangential direction,
which averages out over a face but not on one small facet.

Resolution limits, stated plainly:

- A facet smaller than a cell may own no link. Its record is then zero and
  the load sits on its neighbours. Integrate over patches of a few cells, not
  single small facets, when you need a local pressure.
- A long thin facet owns every link nearest to it, so its record carries the
  load of its whole strip, applied at its centroid. For a structural solver,
  spread a record over its triangle (the force is the integral over the
  facet), and do not apply it as a point load at the centroid.
- A wall thinner than a cell (foilcfd.h, "Geometry": the body's
  `voxel_rule` is `inside+surface`) stands one to two cells thick on the
  grid, and its two faces are closer together than a cell. A link is given
  to the nearest facet, which may belong to the opposite face, so the split
  between the two faces of such a wall is approximate; their sum and the
  body's total are unaffected.
- Forces are in Newtons per facet, not pascals. A pressure is
  `pressure_force_n . n / area_m2` (negative pushes into the body).

## Averaging

`foilcfd_run` samples the surface forces at every load sample
(`run.sample_every` steps) inside the averaging window, which is the last
`run.average_last_fraction` of the samples, the same window as the result's
`mean` loads. It writes the arithmetic mean of those snapshots.

Each snapshot is the mean of two consecutive steps, the last two of the step
call before it. One step alone is not a load: near tau 1/2 (real air on a
fine grid) the momentum exchange of a moving wall swings with a period of
two steps, nearly equal and opposite on odd and even steps. A floor running
with the flow in real air at 1 mm cells measured -0.195 N on even steps and
+0.196 N on odd ones; the pair gives 0.0004 N. The body loads
(`foilcfd_get_loads`) use the same pair, so the records sum to the result's
`mean.force_n`. Unsteady flow, such as
vortex shedding or blade passing, averages out over the window, so make the
window cover several periods of whatever unsteadiness matters. `from_time_s`,
`to_time_s` and `samples` say what was averaged.

## Time frames

With `{ "frames": N }` or `{ "every_s": T }` the averaging window is also cut
into consecutive frames, so a structural solver can replay the load over
time (Nihil's FEA studies do, and mark the peak). One file per frame and
body:

```
<result path without .json>.body<i>.f<kkkk>.fsl
```

`<kkkk>` is the frame index, 0-based, zero-padded to four digits. Every frame
file is an ordinary FOILSL01 file, the layout above unchanged: its
`from_time_s` and `to_time_s` are the first and last load sample of the
frame, `samples` how many it averaged. The result lists the frames:

```json
"surface_load_frames": [
  { "index": 0, "t_s": 0.0465, "from_time_s": 0.031, "to_time_s": 0.062, "samples": 25,
    "files": [ { "body": 0, "file": "run.body0.f0000.fsl" } ] }
]
```

`t_s` is the middle of the frame, `(from_time_s + to_time_s) / 2`; `file` is
relative to the result JSON's folder. Bodies without geometry are left out of
`files`.

How the window is cut. The window holds `W` load samples (the last
`run.average_last_fraction` of them, the same samples the result's `mean`
loads average):

- `frames: N` (1 to 10000, at most `W`): frame `k` takes samples
  `floor(k W / N)` to `floor((k + 1) W / N) - 1`, so frames differ by at most
  one sample.
- `every_s: T` (> 0): each frame takes `m = max(1, round(T / sample interval))`
  consecutive samples; the last frame takes what is left. At most 10000
  frames.

Frames are means of whole samples and cover the window without a gap or an
overlap, so the frames weighted by their `samples` average back to the
window's mean: for each body,

```
sum_k samples_k * (sum of the frame k file's pressure_force_n + shear_force_n)
  / sum_k samples_k  =  mean.force_n
```

to float rounding (records are float32), less what `unmapped_links`
carried. The load samples are evenly spaced in time except the last one of a
run, which may close a shorter step chunk, so this sample weighting is the
time weighting of the run's `mean` too. To replay the whole run, startup
included, set `run.average_last_fraction` to 1; the default 0.5 keeps the
settled half.

## Reading it (C)

```c
#pragma pack(push, 1)
typedef struct { char magic[8]; uint32_t version, header_bytes; uint64_t triangle_count;
                 uint32_t body_index, is_rotor; double from_time_s, to_time_s;
                 uint32_t samples, record_bytes; double omega_rads, axis[3], axis_point_m[3];
                 double density_kgm3; uint32_t unmapped_links, reserved; } fsl_header; /* 128 */
typedef struct { float centroid_m[3], normal[3], area_m2, pressure_force_n[3], shear_force_n[3]; } fsl_record; /* 52 */
#pragma pack(pop)
```

Check `magic`, `version == 1` and `record_bytes == 52`, then read
`triangle_count` records starting at `header_bytes`.
