# FoilCFD performance record

## Selftest MLUPS (integration pass, 2026-06-11)

Measured by `FoilCFD.exe --selftest` (wall-clock over 100 fused steps after a
100-step warm-up, sync-bracketed; print added during integration):

| Machine | GPU | Grid | Throughput |
|---|---|---|---|
| Primary dev box (Win 11, VS 17.14, CUDA 12.9) | RTX 5090 (sm_120, driver 596.36) | 768 x 320 x 96 (23.6 M cells) | **8151 MLUPS (8.15 GLUPS)** — 0.289 s / 100 steps |

Assessment against plan section 11: the bandwidth ceiling estimate is ~10
GLUPS (152 B/cell at ~1.5 TB/s effective) and "5-7 is a good real number";
8.15 GLUPS clears the 2.0 GLUPS sanity floor by 4x and sits at the top of the
expected band, so the SoA pull-scheme streaming is coalescing correctly — no
optimization work warranted.

Context for the number: 8.15 GLUPS = ~345 steps/s at the default grid, inside
the plan 4.6 expectation of 200-380 steps/s. Test-suite runtimes on the same
card: m0 Taylor-Green 1.7 s, m1 cavity ~2 s, m2 cylinder ~12 s.

Note: the selftest measurement includes the per-step ghost-plane refresh
kernel and the NaN-watchdog cadence (every 200 steps), i.e. it is the honest
end-to-end step cost, not a bare-kernel microbenchmark. Macroscopic stores
(writeMacro) run only on the final step of each stepN batch (1 of the 100
timed steps), matching the plan 11 guidance that the 16 B/cell store is paid
only when a freshly-rendered field needs it.

## Live call cost with armed surfaces (2026-12-04)

A live run (`foilcfd_live`, docs/LIVE.md) of the host application's
propeller stand made 78 steps a second on a grid that steps 11,000 times a
second. Measured with `test_live_throughput <scratch> <case.json>` (calls of
1, 4, 16, 64 and 256 steps, a line fitted through their times; eleven STL
parts of 15,764 triangles together, the propeller an actuator disk, wall
model on, RTX 5090):

| Grid | Plain call | Armed call, before | Armed call, now |
|---|---|---|---|
| 92 x 40 x 50 (184 k cells, 16 mm) | 0.13 ms + 32.2 us a step (5.7 GLUPS) | 33.3 ms + 31.8 us a step | 0.35 ms + 32.0 us a step |
| 146 x 64 x 80 (748 k cells, 10 mm) | 0.18 ms + 87.4 us a step (8.6 GLUPS) | 40.2 ms + 90.0 us a step | 0.44 ms + 87.0 us a step |

Those are with the card idle. With a second solver and a renderer drawing on
it the armed call before read 43.0 ms and 50.3 ms, and `nvidia-smi dmon`
showed the card 96 % busy with 4 % memory activity: a few threads each
walking thousands of triangles.

Where the time went: `surfaceForcesKernel` searched, for every wall link of
a body, every triangle in the 27 buckets around the link, in each of the two
snapshots that end every `foilcfd_step` call. A bucket is `kTriBucket` (4)
cells wide whatever the mesh, so under 10 to 16 mm cells a finely meshed
part lies whole inside those buckets and each link reads all of it. The
cost is per call, not per step, and the live loop sizes its calls to 0.05 s:
a fixed part of 40 to 50 ms left room for 4 to 90 steps a call.

What changed:

- A still body's links and their triangles are searched once per geometry
  into a list (`SurfaceLink`, `buildSurfaceLinks` in `foilcfd_capi.cpp`); a
  snapshot walks the list, one thread per link. A rotor keeps the search (its
  links map through an angle that moves every step), and a still body within
  two cells of a rotor's swept box has its list searched again after each
  re-voxelization.
- The live loop's chunk is sized from the last call's own steps and time
  (`nextChunk` in `src/tools/live_frames.h`). The rule before, the smoothed
  rate times the target and rounded, had a resting point at every small
  chunk when a call has a large fixed part: at 50 ms fixed the run stayed
  at the 4 steps it starts with, 78 steps a second.

Live runs of the same stand, the tool's own `steps_per_s` over 6 s after a
2 s warm-up, four stream sets each (pressure alone, with the velocity
planes, with the volume, with the volume and the wall shear):

| Grid | Before, card idle | Before, card shared | Now, card idle | Now, card shared |
|---|---|---|---|---|
| 92 x 40 x 50 | 8,100 to 10,400 | 9 to 16 | 31,000 to 31,300 | 22,300 to 28,900 |
| 146 x 64 x 80 | 1,350 to 1,720 | 33 to 74 | 11,360 to 11,370 | 7,200 to 9,700 |
| 529 x 179 x 227 (21.5 M cells, actuator line) | 13 | 8 to 10 | 390 | 100 to 390 |

The idle-card rates now are the grid's own (1 / per-step cost): 31,000 and
11,400 steps a second are 5.7 and 8.5 GLUPS, and 390 steps a second on the
21.5 M grid is 8.4 GLUPS. Which stream set is on no longer moves the rate.

Results: the 146 x 64 x 80 case through `foilcfd_run` with `surface_loads`
(3,651 steps) gives thrust 5.762401367 N and torque -0.1054284713 N m before
and after, digit for digit; the largest difference in any body's force or
moment is 3.3e-8 N, against 3.2e-8 N between two runs of the library before
(the snapshots add floats atomically, in no fixed order). `test_bitident`
recorded on the library before matches on this one, wall model and
bounce-back (field hashes 9cd6784ff11b7875 and 32f9985536897316). With the
propeller as resolved blades (451 x 196 x 248, 1,200 steps, 199
re-voxelizations) thrust is 5.544047353 N and 5.544047363 N in two runs of
the library before and 5.544047363 N after, no link unmapped in any; the
largest difference in the history is 4.1e-6 W of shaft power, against
5.5e-6 W between the two runs before. That `foilcfd_run` took 18.7 s before
and 15.6 s after on a shared card: the rotor's own search remains.

`test_live_throughput` holds the armed cost of a call under 2 ms and under
a quarter of a 256-step call on three finely meshed spheres (0.18 ms now,
126 ms and 87 % with the search in every snapshot).
