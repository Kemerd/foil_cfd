# Moving bodies: validation runs (2026-12-09)

The runs behind [docs/MOVING_BODIES.md](../docs/MOVING_BODIES.md), "Validation". Every
number is printed by `tests/test_moving_bodies.cpp` from the library's own loads; the
references are the published values named beside them. Card: an RTX 5060 Ti (16 GB),
Windows 11, CUDA 12.9, the `lib-windows-native` build of this branch. Grid for every
airfoil run: 1056 x 576 x 8 cells of 3.125 mm (a 0.3 m chord of 96 cells, 4 chords
ahead, 6 behind, 6 high, eight periodic cells of span), real air at 30 m/s, the wall
model on unless said; tau 0.5005, effective Reynolds number 4.6e4 (Re 6e5 asked, 2.5e6 for
dynamic stall). Throughput: 1580 to 1612 MLUPS (a still section 1612 with the wall model,
1808 without; a moving one about 2 % below the still one).

## Quick checks (CTest `test_moving_bodies`)

13 of 13 pass: the refusals (no channel, falling times, a zero direction, a wrong
struct_size, a scheduled body made a rotor), a box translated 0.1 m by a table (the
motion state is the table's value and slope to 1e-9, the cells' centroid within a cell
of the cut pose, re-cut, finite loads, the moment point carried by the offset), and a box
turned a quarter about an off-centre hinge (the cells' centroid within a cell of
(26, 32) cells).

## Theodorsen (Theodorsen 1935, NACA Report 496), k = 0.25

C(0.25) = 0.6926 - 0.1852i (|C| 0.717), from the Hankel functions. Tolerance fixed before
the runs: amplitude within 15 %, phase within 10 degrees.

| Run | Section | Cut | Amplitude measured / theory | Phase measured / theory | Verdict |
|---|---|---|---|---|---|
| plunge, h0 = 0.1 b | NACA 0012 | present pose, every 249 steps | 1.753 / 1.092 (+60.6 %) | -93.7 / -95.0 deg | amplitude FAIL |
| plunge | NACA 0004 | present pose, every 249 | 1.457 / 1.092 (+33.5 %) | -99.1 / -95.0 | amplitude FAIL |
| plunge (diagnostic) | NACA 0004 | never re-cut (the wall's speed alone) | 2.032 (+86.1 %) | -133.0 | FAIL |
| plunge (diagnostic) | NACA 0004 | present pose, every 25 | 1.315 (+20.4 %) | -100.3 | amplitude FAIL |
| plunge | NACA 0004 | **centred, every 249 (shipped)** | **1.345 (+23.2 %)** | **-100.5 / -95.0 (-5.5)** | amplitude FAIL, phase PASS |
| pitch, alpha0 = 2 deg about c/4 | NACA 0004 | present pose, every 477 | 4.776 / 4.599 (+3.8 %) | -5.4 / +8.9 (-14.3) | phase FAIL |
| pitch | NACA 0004 | **centred, every 477 (shipped)** | **4.874 / 4.599 (+6.0 %)** | **-2.6 / +8.9 (-11.5)** | amplitude PASS, phase FAIL |

What the runs say:

- **The cut lag was the largest error, and it is fixed.** With the cells cut at the
  present pose they stand behind the body by half a cut period on average, and the wall's
  exact speed then acts on a wall that is not where the body is. The plunge's excess lift
  grew with the period (+86 % never re-cut, +34 % every 249 steps, +20 % every 25), always in
  phase with the wall's speed. Cutting at the pose of the middle of the coming period
  (`cutTime`) makes the mean of that error zero: the plunge fell from +34 % to +23 % at the
  same period, and the pitch's phase error from -14.3 to -11.5 degrees.
- **The solver's own steady lift slope on this section is 13 % above 2 pi**: the still
  NACA 0004 at 2 degrees gives cl 0.248 (standard deviation 0.080 over the last third),
  7.11 per radian. Theodorsen's circulatory terms scaled by that slope give a plunge
  amplitude of 1.236; the shipped run's 1.345 is 9 % above it. The pitch's amplitude
  (+6 %) is inside that band.
- **What is left is the pitch's phase**: the measured lift lags Theodorsen's by 11.5
  degrees (the quadrature part, from the pitch rate, is -0.22 against +0.71 per radian of
  amplitude), while its in-phase part is within 7 %. This run does not separate the
  method's share from the flow's (a quasi-two-dimensional LES at an effective Reynolds
  number of 4.6e4 is not Theodorsen's inviscid flat plate); it is the open item of these
  validations.
- **The NACA 0012 cannot be the small-amplitude reference at this resolution**: still at
  4 degrees its lift is 0.102 with the wall model (standard deviation 0.135) and 0.178 with
  plain bounce-back (0.092), against thin-airfoil theory's 0.44, with drag of 0.077 to 0.080.
  The one-run polar of the NACA 0012 (holds of 14 chords, last third averaged) agrees with
  the still runs: cl -0.105, -0.056, +0.033, +0.520 at -4, 0, 4, 8 degrees (cd 0.06 to 0.15).
  That is this grid's 12 % section at an effective Reynolds number of 4.6e4, not the
  moving-body method: the still runs have no motion at all.

## Dynamic stall (McAlister, Carr & McCroskey 1978, NASA TP-1100)

NACA 0012, alpha = 15 + 10 sin wt, k = 0.10, started at the bottom of the stroke at rest
after eight chords at 5 degrees; the last two of three cycles read; 476 re-cuts every 238
steps, 48512 cells refilled, 6 min 14 s. Phases are the experiment's wt (alpha = 15 + 10
sin wt): the run's own clock shifted by pi/2.

| Quantity | Measured | McAlister et al. 1978 (case 54(d), Tables 2 and 3) |
|---|---|---|
| Cl max | 2.274 at wt 1.59 rad (alpha 25.0 deg, the top of the stroke) | 2.74; Cn max at wt 1.16 rad (alpha 24.2 deg) |
| Cm min (nose down, about c/4) | -0.557 at wt 1.95 rad (alpha 24.3 deg, downstroke) | -0.46; -Cm max at wt 1.26 rad (alpha 24.5 deg) |
| mean Cl over a cycle | 0.908 | 1.18 |
| lift loop, 8 to 22 deg | upstroke sum 132.0, downstroke 104.6 (238 samples) | hysteresis, downstroke below upstroke |

The three checks (stated before the run as the published features, not the numbers) pass:
the lift overshoots the experiment's static maximum (Fig. 6: about 1.5), the loop is a
hysteresis, and the moment stalls nose-down near the top of the stroke. Against the numbers:
the peak lift is 17 % low, the nose-down moment 21 % deeper, the mean lift 23 % low, and both
peaks come later in the cycle than measured (the lift by 0.43 rad, the moment by 0.69 rad).
That is what a quasi-two-dimensional LES resolving 4.6e4 of a 2.5e6 Reynolds number can be
expected to give: no transition, no three-dimensional breakdown of the stall vortex (eight
periodic cells of span), a leading edge 96 cells from the trailing edge. It shows the moving
section in a deep dynamic stall with the right features; it is not a quantitative match.

## Polar (one run, NACA 0004)

A rotation table holding -4, 0, 4 and 8 degrees, 14 chords each with a chord's ramp
between, the last third of each hold averaged; 3 min 35 s. The re-cut is skipped while the
section holds still: 33 re-cuts (every 119 steps while it turns) where the same table cut
589 times before the skip.

| alpha [deg] | cl | cd | cm (c/4) |
|---|---|---|---|
| -4 | -0.568 | 0.076 | +0.039 |
| 0 | +0.002 | 0.043 | +0.000 |
| +4 | +0.504 | 0.068 | -0.019 |
| +8 | +0.776 | 0.124 | -0.018 |

Least-squares lift slope over the four: 6.50 per radian, +3.4 % on thin-airfoil theory's
2 pi (tolerance 15 %): PASS. Between -4 and +4 degrees alone the slope is 7.68 per radian
(the still run at 2 degrees: 7.11), and the 8-degree hold is already below the line: at this
effective Reynolds number the thin section's lift bends early. The drag is the grid's
(laminar-like separation at the tau floor), far above a 4 % section's at Re 6e5.

## Regression

On the same card after the last change: `test_moving_bodies` 13 of 13; `test_run` PASSED
(82 checks; the runner's pitch schedule, now followed by the library itself, reaches 4.800
degrees at 0.048 s against the table's 4.800, where the runner-driven rotor was allowed half
a degree; the two new refusals name "rotation_deg, translation or both" and
"frequency_hz"); `test_capi` PASSED (67 checks: rotors, the moving ground, surface loads,
thin walls, all on the paths the moving bodies share).

## Open

- The pitch's phase lags Theodorsen's by 11.5 degrees, against a tolerance of 10, and the
  plunge's amplitude is 23 % over Theodorsen's (9 % over it scaled by this solver's own
  steady slope), against 15 %. Both are in a quasi-two-dimensional LES at an effective
  Reynolds number of 4.6e4; a finer chord (and the cost a quarter of the cell brings) or
  a resolved laminar case would say how much of each is the method.
- The dynamic stall is a qualitative match only (above).
- The covered and uncovered cells' momentum is not counted in the loads (Aidun, Lu & Ding
  1998); the spikes it leaves at the cut period average out in a cycle's fit.
