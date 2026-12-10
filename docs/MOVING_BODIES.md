# Moving bodies: prescribed rigid motion

Any STL body of the headless library can follow a prescribed rigid motion: an
airfoil pitching about its quarter chord, a wing section plunging, a control
surface turning about its hinge line, a flapping part, a part sliding along a
track, or a whole model turned through a list of angles to make its polar in
one run. This page is the design, the method and its sources, the limits, and
what was measured against published data. The C ABI is in
[include/foilcfd/foilcfd.h](../include/foilcfd/foilcfd.h) ("Moving bodies");
the case keys are in [src/tools/foilcfd_run.cpp](../src/tools/foilcfd_run.cpp).

## The motion

A body's motion has a rotation and up to three translations, each a
*channel*: a sinusoid `mean + amplitude sin(2 pi f t + phase)` or a table of
`[t, value]` rows read piecewise-linearly and held flat past either end.

- The rotation `theta(t)` [rad] turns the body about a unit axis `a` through a
  hinge point `p` (world frame, placed pose).
- The translation `d(t) = sum_k e_k s_k(t)`, each `s_k` [m] along its own unit
  direction `e_k` (world frame).

A point `x` of the placed body is at `x(t) = p + d(t) + R(a, theta(t)) (x - p)`;
the hinge rides the translation. Its wall moves at

    u(x) = d'(t) + theta'(t) a x (x(t) - p - d(t)).

The schedule's clock is sim time minus `start_s`; before `start_s` the body
stands at the pose of t = 0 with no speed, so a flow can settle before the
motion starts. The startup ramp of the inflow never scales a schedule: the
pose and the speed are the schedule's at every step.

| C ABI | Case key (`bodies[i].motion`) |
|---|---|
| `foilcfd_body_motion::axis`, `point_m` | `axis`, `point_m` |
| `rotation` (rad) | `rotation_deg`: table or `{mean, amplitude, frequency_hz, phase_deg}` (degrees) |
| `directions[k]`, `translation[k]` (m) | `translation: [{direction, m}]` (1 to 3) |
| `start_s` | `start_s` |
| `revoxelize_every` | `revoxelize_every` |
| `foilcfd_get_body_motion` | history rows: `angle_deg`, `angular_velocity_degs`, `offset_m`, `velocity_ms`, `moment_ref_m`; result `bodies[i].motion` |

## The method

The one the rotors already use, generalized from a constant spin to any rigid
schedule, plus a better refill.

1. **Stair-step wall, re-cut at the centre of its period.** The body is
   voxelized (ray parity plus the thin-wall surface pass, as every body) in a
   sub-box that holds every pose the schedule can reach: the placed vertices
   turned through the rotation channel's whole range a quarter degree apart,
   widened by every extreme of the translation channels and by the sampling's
   own slack. Every `N` steps the body is cut again, at the schedule's pose
   of the middle of the `N` steps the new cells will stand for (`cutTime`),
   so the cells lead the body for half the period and lag it for the other
   half and the mean of that error is zero. `N` is the step count in which the
   fastest surface point moves half a cell (or the caller's own). A due cut
   is skipped while the body stands where its cells already are (a sweep's
   hold, the wait before `start_s`). Why centred: between cuts the wall's
   exact speed acts on cells that stand off the body, and with the cells cut
   at the present pose they stand behind it by half a period on average. On
   the plunging NACA 0004 below, that lag added lift in phase with the wall's
   speed in proportion to the period: +86 % of Theodorsen's amplitude with
   the cells never re-cut (the wall's speed alone), +34 % re-cut every 249
   steps (the automatic period), +20 % every 25 steps.
2. **Moving-wall bounce-back** (Ladd 1994). Each bounce-back link returns
   `f~ + 6 w_q rho_w (c_q . u_w)`, `u_w` the body's rigid velocity at the
   wetted surface of the solid cell the link touches (the mean of its link
   midpoints to fluid). The velocity follows the schedule between cuts too:
   it is evaluated at the middle of every batch of at most 8 steps
   (`kBodyMotionEvery`) and written to the body's own solid cells in its box
   only (`launchWallVelocityBox`), so the wall model's slip on the fluid
   cells and every other wall are left untouched. With a sinusoid of period
   T steps, holding the speed over 8 steps follows it to
   `(8 pi / T)^2 / 24` of its amplitude.
3. **Galilean-invariant momentum exchange** (Wen et al. 2014) for the loads,
   as for every wall: `dP = c (2 (f - w) - k) - u_w k`, `k` the Ladd term the
   step used. Loads are the mean of each call's last two steps.
4. **Refill of uncovered cells: equilibrium plus non-equilibrium**
   (Caiazzo 2008, eq. 26). A cell the body held before a cut and that is
   fluid after it gets

       f_j = f_eq_j(rho~, u_B) + (f_j - f_eq_j(rho_n, u_n)) at x + c_ex

   with `rho~` the mean density of its neighbours that were fluid before the
   cut, `u_B` the body's rigid velocity at the cell centre (the boundary
   velocity, as in Lallemand & Luo 2003), and `c_ex` the link to the
   previously fluid neighbour that points furthest away from the cell's solid
   neighbours. Caiazzo shows the equilibrium part alone leaves a first-order
   error at every refill (his figures 6 and 7) and that copying a neighbour's
   non-equilibrium part brings the refilled node to the accuracy of the
   interior scheme. The solver's own refill (the averaged neighbour
   equilibrium, `launchApplyFlagEdits`) runs first; this replaces it for the
   cells a scheduled body uncovered. Rotors keep the solver's own refill, so
   their results are unchanged. Covered cells are emptied, as for a rotor.
5. **The time step.** The fastest surface speed over the schedule,
   `sum_k max |s_k'| + max |theta'| r_max` (`r_max` the farthest vertex from
   the hinge axis; the translations' slopes added whatever their
   directions), joins the speeds the reference speed is the fastest of, so no
   surface point moves more than `u_lat` (0.08) of a cell per step.
6. **The moment point rides the body**: the caller's point (or the transform
   translation) carried by the motion, so a pitching moment about the quarter
   chord stays about the quarter chord while the section plunges, and a
   control surface's moment about a point on its hinge line is its hinge
   moment.
7. **Surface loads** of a moving body are on its triangles in the placed
   pose: each link's midpoint and force are taken back through the pose the
   cells were cut at (`RigidMap` with the slide as its shift).

### What was not chosen, and why

- **Interpolated bounce-back** (Bouzidi, Firdaouss & Lallemand 2001) puts
  the wall at its true sub-cell position. The solver has it for the app's
  resolved vanes, as a dense per-link field the vane geometry is cut into
  once. A moving STL body would need every link's distance to the mesh again
  at every cut (a ray-triangle search per wall link); the stair-step wall
  with the exact wall speed is the rotors' proven path and keeps one method
  for every moving wall. The validations below measure what it gives.
- **Immersed boundary** forcing would smear the wall over cells and needs
  its own force spreading; the momentum exchange and the wall model are
  built around bounce-back.
- **Moving or overset meshes**: the lattice is one uniform grid by design.

## Limits, stated plainly

- The wall is a stair-step; between cuts the cells lag the true pose by up to
  half a cell, while the wall speed is exact. A motion much smaller than a
  cell (a flutter of a tenth of a cell) is carried by the wall speed alone:
  the cells never change.
- Cells covered and uncovered at a cut exchange momentum with the body that
  the momentum exchange does not count (Aidun, Lu & Ding 1998 add it
  explicitly); it shows as spikes in the instantaneous load at the cut
  period. Average over a cycle, or fit the loads at the motion's frequency.
- Every limit of the solver holds: weakly compressible, the tau floor at
  real air, LES and the wall model carrying what the grid cannot. A span of
  eight periodic cells is a quasi-two-dimensional flow: no three-dimensional
  turbulence can grow in it.

## Validation

`tests/test_moving_bodies.cpp`, run as
`test_moving_bodies <case> [--out <dir>]` (CTest label `validation`; each a few
minutes on a mid-range card). The section has a chord of 96 cells (0.3 m,
3.125 mm cells) in a tunnel 4 chords ahead, 6 behind and 6 high, eight
periodic cells of span (the library's least: a quasi-two-dimensional flow),
real air at 30 m/s (Re 6e5; the grid's effective Reynolds number about 4.6e4
at the tau floor, the LES and the wall model carrying the rest). The numbers
of every run are in
[notes/MOVING_BODIES_VALIDATION.md](../notes/MOVING_BODIES_VALIDATION.md).

- **Theodorsen, plunge and pitch** (Theodorsen 1935), on a thin section
  (NACA 0004): Theodorsen's is thin-airfoil theory, and at this effective
  Reynolds number the solver gives the 12 % section a lift curve that is not
  linear near zero angle (measured, the still case: 0.10 at 4 degrees with
  the wall model, 0.18 without, where thin-airfoil theory gives 0.44), so the
  NACA 0012 cannot be the small-amplitude reference. `h = h0 sin wt` with
  `h0 = 0.1 b`, and `alpha = 2 deg sin wt` about the quarter chord, both at
  `k = w b / U = 0.25`, started after eight chords of settling; the lift's
  first harmonic over the last three of four cycles against Theodorsen's
  `Cl / (h0 / b) = pi k^2 - 2 pi i k C(k)` and
  `Cl / alpha0 = i pi k - pi k^2 / 2 + 2 pi C(k) (1 + i k)`. Tolerance, fixed
  before the runs: amplitude within 15 %, phase within 10 degrees.
- **Dynamic stall** (McAlister, Carr & McCroskey 1978, NASA TP-1100), on the
  NACA 0012: `alpha = 15 + 10 sin wt`, `k = 0.10`, at the experiment's
  Reynolds number 2.5e6 (the grid resolving about 4.6e4 of it). Table 2, case
  54(d): Cl max 2.74, -Cm max 0.46, mean Cl 1.18; Table 3: Cn max at
  `wt = 1.16 rad`, -Cm max at `1.26 rad`; Fig. 6: the static normal force
  peaks at about 1.5. Checked as the published features (the lift overshoots
  the static maximum, the lift loop is a hysteresis, the moment stalls
  nose-down near the top of the stroke), with the measured extremes and
  phases printed beside the experiment's: a quasi-two-dimensional LES at this
  resolution is a qualitative check of dynamic stall, not a quantitative one.
- **Polar** (one run, the thin section): a rotation table holding -4, 0, 4
  and 8 degrees, the last third of each hold averaged; the lift slope against
  thin-airfoil theory's 2 pi per radian within 15 %.
- **Still** (a reference, checks nothing): a section at one angle with no
  motion at all, the steady lift a moving run is read against.

## Sources

The full entries are in [docs/CITATIONS.md](CITATIONS.md) ("Moving bodies").

- Ladd, A.J.C. (1994), J. Fluid Mech. 271, 285-309: the moving-wall
  bounce-back term.
- Wen, B., Zhang, C., Tu, Y., Wang, C., Fang, H. (2014), J. Comput. Phys.
  266, 161-170: the Galilean-invariant momentum exchange.
- Caiazzo, A. (2008), Prog. Comput. Fluid Dyn. 8(1-4), 3-10: the refill.
- Lallemand, P., Luo, L.-S. (2003), J. Comput. Phys. 184, 406-421: the
  boundary velocity in the refill.
- Aidun, C.K., Lu, Y., Ding, E.-J. (1998), J. Fluid Mech. 373, 287-311: the
  covered and uncovered nodes' momentum (named as a limit).
- Bouzidi, M., Firdaouss, M., Lallemand, P. (2001), Phys. Fluids 13,
  3452-3459: interpolated bounce-back (considered).
- Theodorsen, T. (1935), NACA Report 496.
- McAlister, K.W., Carr, L.W., McCroskey, W.J. (1978), NASA TP-1100.
