/**
 * @file foilcfd.h
 * @brief FoilCFD headless library: a plain C ABI over the CUDA D3Q19
 *        lattice-Boltzmann wind tunnel (TRT collision + Smagorinsky LES).
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 * ==========================================================================
 *  What this library is
 * ==========================================================================
 *  The same solver the interactive FoilCFD app runs, without a window: no
 *  OpenGL, no ImGui, nothing that needs a display. A caller creates a box of
 *  cubic cells, drops STL bodies into it, optionally turns on a moving
 *  ground and spins bodies as rotors, steps the flow and reads back forces,
 *  moments, rotor thrust and torque, and the velocity and pressure fields.
 *
 *  Every function returns a foilcfd_status; nothing throws across the ABI.
 *  On failure foilcfd_last_error(sim) holds a sentence saying why (and
 *  foilcfd_last_error(NULL) for failures with no simulation yet, such as
 *  foilcfd_create). Strings are UTF-8. The library is not thread-safe per
 *  simulation: one simulation, one calling thread at a time. Separate
 *  simulations may run on separate threads.
 *
 * ==========================================================================
 *  Frames and units
 * ==========================================================================
 *  All inputs and outputs are SI (metres, seconds, kilograms, Newtons,
 *  Pascals, radians) unless a name says otherwise (rotation_deg, rpm).
 *  Conversion to and from lattice units goes through the solver's units.h,
 *  the single unit-conversion authority:
 *    dt = u_ref_lat * dx / U_ref, where U_ref is the fastest characteristic
 *    speed of the case (inflow, moving ground, rotor tip) and u_ref_lat the
 *    lattice speed assigned to it (0.08 by default, capped at 0.12 — the
 *    low-Mach limit of the method).
 *
 *  The TUNNEL frame is the grid's own: +x runs from the inlet (x = 0) to the
 *  outlet, +y is up, the ground (when on) is the bottom face, z spans the
 *  side walls. The caller's WORLD frame is where STL bodies, moment points,
 *  rotor axes and the inflow vector are given. When the inflow points along
 *  +x the two frames coincide. Otherwise the scene is rotated so the inflow
 *  runs down the tunnel: a yaw about +y first (crosswind), then a pitch
 *  (flow from above or below). The pitch is refused while the ground is on,
 *  because the ground must stay the tunnel floor. Loads are reported back in
 *  the WORLD frame; fields are sampled on the tunnel grid with velocity
 *  components in the TUNNEL frame (foilcfd_info::world_to_tunnel gives the
 *  rotation).
 *
 *  domain_origin_m is the tunnel-frame position of the grid's low corner:
 *  cell (i, j, k) spans origin + [i, i+1) * dx and so on. The tunnel frame
 *  is the world frame rotated by world_to_tunnel about the world origin.
 *
 * ==========================================================================
 *  Boundaries
 * ==========================================================================
 *  x = 0: velocity inlet at the inflow speed. x = nx-1: pressure outlet
 *  (zero-gradient copy of the column upstream, its density held at the
 *  reference, so the interior has a pressure reference and the inlet
 *  delivers its full speed; a bare zero-gradient outlet lets the density
 *  drift with the startup wave). Air coming back IN through the outlet (a
 *  run whose inflow stops) keeps its tangential velocity but gets no normal
 *  speed: a zero-gradient copy knows nothing of what flows in, and with the
 *  wall model on, a lap ending at rest ran the floor's cells by the outlet
 *  up to the velocity limiter. y = ny-1: free-slip ceiling. y = 0:
 *  free-slip floor, or the ground when foilcfd_set_ground is on. z faces: free-slip side walls
 *  (default) or periodic (FOILCFD_SIDES_PERIODIC). Bodies are solid cells
 *  with half-way bounce-back walls; the startup ramp of the app is kept (the
 *  first 100 steps hold the wind and every wall at rest, then the inflow,
 *  the ground and every rotor ease up to speed together over about nx
 *  steps), so the first flow-through or two are a transient. Average loads
 *  over the settled part of a run, not the first steps.
 *
 * ==========================================================================
 *  Geometry: how a body becomes cells
 * ==========================================================================
 *  A body must be a CLOSED triangle mesh (watertight; open edges are counted
 *  in foilcfd_body_info::open_edges and leaky rays left as air). Its cells
 *  come from two rules:
 *   - Inside test (every body): a cell is solid when its centre lies inside
 *     the closed surface (a +x ray-parity test per cell row). The half-way
 *     bounce-back wall then sits within half a cell of the true surface, so
 *     material a cell or more thick keeps its size on average.
 *   - Surface pass (thin regions only): a triangle whose material is
 *     thinner than one cell, measured along its inward normal from four
 *     points on it (centroid and the centroid-vertex midpoints), also makes
 *     solid every cell it actually crosses (exact triangle-box overlap,
 *     Akenine-Moeller 2001; touching counts). A 1 mm motor bell on a 6 mm
 *     grid, a sheet-metal bracket, a sharp trailing edge or a part smaller
 *     than a cell therefore stays a closed wall instead of a sieve or
 *     nothing. The inward side follows the winding, flipped as a whole when
 *     the mesh's signed volume is negative.
 *  The rule is decided per triangle, so a body with no region thinner than
 *  a cell gets exactly the inside-test cells (bit for bit what the library
 *  built before the surface pass existed), and foilcfd_body_info reports
 *  FOILCFD_VOXEL_INSIDE. A body with thin regions reports
 *  FOILCFD_VOXEL_INSIDE_SURFACE, the thin triangle count and the cells the
 *  pass added. What that does to the numbers:
 *   - Volume: a thin region becomes one to two cells thick (each face's
 *     wall lands on the outer face of a crossed cell, up to a cell outside
 *     the drawn surface). A 1 mm wall on a 6.25 mm grid is drawn about
 *     6 to 12 times its real thickness: blockage and pressure drag of that
 *     part are those of the thicker wall. Thick parts of the same body are
 *     unchanged. The moment reference is a point the caller gives (or the
 *     transform translation), never a cell centroid, so it does not move.
 *   - Wall model: the added cells are ordinary walls. Their normals come
 *     from the occupancy of each side (the fluid cells on either face of a
 *     thin wall see the wall on their own side), and y+ is sampled two
 *     cells out as everywhere; the wall position, not the law, carries the
 *     up-to-one-cell offset.
 *   - Surface loads: links are still given to the nearest triangle, so on a
 *     wall thinner than a cell a link from one face may be given to a facet
 *     of the other face (they are closer together than a cell). The body's
 *     total is unaffected; split loads between the two faces of a thin wall with
 *     care (docs/SURFACE_LOADS.md).
 *   - Rotors: thickness is a property of the rigid mesh, measured once at
 *     the build; every re-voxelization runs the surface pass on the turned
 *     thin triangles, at a cost proportional to their crossed cells.
 *  A body that still voxelizes to no cell lies outside the domain or is
 *  not closed (FOILCFD_ERR_GEOMETRY).
 *
 * ==========================================================================
 *  Resolution: when the walls can be trusted
 * ==========================================================================
 *  tau = 0.5 + 3 nu dt / dx^2 (foilcfd_info::tau) says how much of the
 *  viscosity the grid itself carries. Real air on a millimetre grid lands at
 *  the floor tau of 0.5005 (foilcfd_info::tau_clamped), where the
 *  Smagorinsky LES carries the bulk and the walls need three things this
 *  library does (the app's own numerics are unchanged):
 *   - The wall model (FOILCFD_WALLS_MODELLED, the default): the app's iMEM
 *     law-of-the-wall slip on every wall, solved on the velocity relative to
 *     that wall (a rolling road, a rotor surface), with the modelled shear
 *     in the measured loads.
 *   - The TRT odd relaxation time capped at 1 (Lambda = min(3/16,
 *     (tau - 1/2) / 2)). With the magic 3/16, tau- = 0.5 + Lambda /
 *     (tau - 0.5) is 8 at tau 0.524 and 375 at 0.5005: the odd moments a
 *     moving wall or an inlet writes are never damped, and real air in an
 *     empty tunnel swings between 7.4 and 11.2 m/s at a 10 m/s inflow. With
 *     the cap it holds 9.8 to 9.95 m/s. Ladd's term uses the wall cell's own
 *     density, so a matched wall leaves a uniform flow exactly uniform.
 *   - One-cell gaps (a cell with walls on both sides of an axis, a chassis
 *     one cell above its road): their odd moments relax with the magic
 *     3/16, which alone puts a bounce-back wall on the half-way plane (at
 *     the cap the gap was all but closed to the air the road drags in: a
 *     0.24 m plate one 8 mm cell over a running ground lifted with 11 times
 *     q times its area; now 0.09); their momentum across the gap is the
 *     walls' mean (a step-to-step reversal no collision damps, which a
 *     moving wall pumped to the velocity limiter); and the wall model leaves
 *     them on plain bounce-back (no log layer fits in one cell).
 *   - The wall model's slip adds no mass. One slip for every solid link of
 *     a cell adds 6 sum w_q (c_q . u_slip) of mass a step wherever those
 *     links are not symmetric about it (corners, grooves, edges); the rest
 *     population takes it back. A post with an overhang on a plate over a
 *     running road, 8 mm cells in real air, ran to the velocity limiter at
 *     step 20679 from that source; it now runs to the end.
 *   - In a concave corner (a cell touching faces on two or three axes) the
 *     slip runs along the corner: the tangent of the averaged normal leans
 *     into one face there and pushed air into it every step (the RC car's
 *     pockets between its boards held cells at the velocity limiter for
 *     most of a lap; the fastest air is now 1.3 times the inflow). Flat
 *     walls and convex edges keep their tangent.
 *   - Loads averaged over two steps. Near tau 1/2 the even moments barely
 *     relax, so a moving wall's momentum exchange alternates step to step
 *     with nearly equal and opposite parts (a floor running with real air:
 *     -0.195 N on even steps, +0.196 N on odd ones). Every foilcfd_step ends
 *     by measuring its last two steps, and foilcfd_get_loads,
 *     foilcfd_get_rotor_loads and foilcfd_get_surface_forces report their
 *     mean.
 *  Measured with this library (test_capi), wall model on, 10 m/s:
 *   - Real air (nu 1.5e-5), dx 1 mm, tau 0.5005, a 96 x 32 x 24 tunnel: a
 *     floor at rest 0.0064 N, the same floor running with the flow
 *     0.0004 N (7 %); plain bounce-back 0.0052 N and 0.0004 N. The air over
 *     the moving floor stays within 10 % of the inflow (the empty tunnel's
 *     own spread is 2 %). Most of the floor-at-rest figure is not friction:
 *     the inlet column at y = 0 stays fluid, so the floor's first cell has
 *     an upstream face the inflow bounces off, about 0.004 N whatever the
 *     floor's length. The friction is the drag a floor of twice the length
 *     adds: 0.0012 N with the wall model and 0.0008 N on bounce-back for
 *     the stretch from 95 to 191 mm, where a laminar (Blasius) plate
 *     carries 0.0003 N and a turbulent (1/7-power) one 0.0009 N.
 *   - A sharp cube of 12 cells in real air (Re 80000 asked; the clamp gives
 *     an effective Re of 5760 to the grid, the LES the rest), 6.25 %
 *     blockage: Cd 1.29, scatter 4 % (0.98 while the slip's mass at the
 *     cube's edges went unchecked). A cube in free stream has about 1.05,
 *     which the blockage raises; separation at its edges sets that, not the
 *     boundary layer.
 *   - tau 0.524 (nu 1e-2, dx 10 mm): floor at rest 1.02 N, running with
 *     the flow -0.010 N.
 *   - tau 0.55 (nu 2e-2, dx 10 mm): floor 1.59 N against -0.020 N; the
 *     resolved cube at Re 60 Cd 2.08 (the cap moves resolved results a few
 *     per cent: 2.09 and 1.42 N with the magic Lambda).
 *  What stays qualitative at the tau floor: skin friction on a surface at
 *  rest lands in the band between laminar and turbulent flat-plate theory
 *  (above), no closer. The grid's effective Reynolds number is about a
 *  fourteenth of the real one and the law of the wall is a turbulent law,
 *  so a laminar layer reads up to about three times Blasius. Pressure
 *  loads (bluff-body drag, the ground's effect through pressure, rotor
 *  thrust) are what this regime measures best. The cells next to a wall
 *  relax with the same Smagorinsky term as the bulk: at the floor tau that
 *  strain-adaptive term is what keeps the first layer stable, and a
 *  wall-law eddy viscosity in its place (van Driest's mixing length, as
 *  in Malaspinas & Sagaut 2014) ran away on every real-air case
 *  (src/sim/lbm_core.cu has the derivation). Since
 *  tau - 0.5 = 3 nu u_ref_lat / (U_ref dx), a finer cell, a higher
 *  lattice_speed (up to 0.12) or a higher viscosity (a lower Reynolds
 *  number) raises tau.
 *  FOILCFD_WALLS_BOUNCE_BACK keeps the cap and the two-step loads but drops
 *  the wall model.
 *
 * ==========================================================================
 *  Moving ground
 * ==========================================================================
 *  The bottom cell layer (y = 0) becomes a solid wall whose surface moves at
 *  the ground velocity: the rolling road of an automotive tunnel. In the
 *  car's frame the road runs at the car's speed, so for a car driving at V
 *  set inflow = (V, 0, 0) and ground velocity = (V, 0, 0): the air and the
 *  road meet the car together and no false boundary layer grows on the
 *  floor ahead of it. The wall sits on the face between cell layers 0 and 1,
 *  i.e. at tunnel y = origin_y + dx. Method: Ladd's moving-wall bounce-back,
 *  as for rotors below. The ground velocity must be tangential (no y part in
 *  the tunnel frame).
 *
 * ==========================================================================
 *  Rotating bodies (propellers, wheels)
 * ==========================================================================
 *  Method. A rotor is an ordinary STL body that turns about an axis through
 *  a point at a constant angular velocity omega. Its wall moves at
 *  u_w = omega x (r - p). Each bounce-back link returns its population plus
 *  Ladd's moving-boundary correction 6 w_q rho_w (c_q . u_w) (rho_w the
 *  wall cell's own density; with the wall model, u_w carries its slip too),
 *  and the momentum exchange that measures the load uses the
 *  Galilean-invariant form of Wen et al. (2014):
 *    dP = (c_q - u_w) f_q + (c_q + u_w) f_q~ ,  f_q~ the returned population.
 *  The body is re-voxelized at its current angle every N steps on the GPU
 *  (ray parity over a sub-box hugging its swept cylinder, plus the surface
 *  pass for regions thinner than a cell; see "Geometry"). Cells the blade
 *  sweeps into are emptied; cells it leaves are refilled with the
 *  equilibrium of their fluid neighbours. N defaults to the step count in
 *  which the tip travels half a cell (at u_ref_lat = 0.08 a tip at the
 *  reference speed moves 0.08 cells per step, so N = 6); pass your own N to
 *  trade accuracy for speed. A sub-box re-voxelization costs well under one
 *  solver step for a few-thousand-triangle propeller. A swap that falls due
 *  at the end of a foilcfd_step call runs at the start of the next one, so
 *  loads are always read at least one step after the geometry they report
 *  was put in place (straight after a swap the new walls have not been
 *  streamed against yet and the momentum exchange measures the swap).
 *
 *  Limits, stated plainly:
 *   - Stair-step geometry: the blade is resolved only as well as dx allows.
 *     A blade a few cells thick gives qualitative thrust; resolve the chord
 *     with 20+ cells for numbers you want to trust. A blade (or a motor
 *     bell) thinner than a cell is kept as a wall by the surface pass but
 *     drawn one to two cells thick ("Geometry").
 *   - The wall velocity is stored per SOLID cell, at the mean of that
 *     cell's wetted link midpoints, so every link of a fluid cell takes the
 *     velocity of the wall it touches: a cell between a still body and a
 *     moving ground (a chassis one cell above its road, a blade root at a
 *     static hub, a wheel's contact patch) keeps each wall at its own speed.
 *     Within one solid cell a rotating wall's speed is that of the cell's
 *     wetted surface, not of each link midpoint (a difference of at most
 *     half a cell times the spin).
 *   - Between re-voxelizations the solid mask is frozen while u_w keeps the
 *     rigid-rotation field, so the mask lags the true blade by up to half a
 *     cell at the tip.
 *   - Cells covered and uncovered by the blade exchange momentum with it at
 *     each re-voxelization that the momentum exchange does not count; it
 *     shows up as small spikes in the instantaneous torque at that period.
 *     Average over whole revolutions.
 *   - The wall velocity is stored in half precision (about 3 significant
 *     digits of a lattice speed below 0.12): fine for loads, not a
 *     bit-exact wall speed.
 *   - Compressibility: the method is weakly compressible. Tip speeds map to
 *     the lattice speed cap, so tip Mach effects of a real propeller (tip
 *     Mach above about 0.5) are not represented; the flow is solved as if
 *     the air were incompressible at that tip speed.
 *   - No mesh motion, no sliding mesh, no multiple reference frame: the
 *     rotor is a moving solid in a fixed grid (immersed moving boundary).
 *
 *  Rotor outputs: thrust_n = F . a (the fluid force on the rotor along its
 *  axis a; a propeller pushing air toward -a gets positive thrust),
 *  torque_nm = M . a about the rotor point (the aerodynamic moment along a;
 *  it opposes the spin, so it is negative for positive omega), and
 *  shaft_power_w = -torque_nm * omega (what the motor must deliver).
 *
 * ==========================================================================
 *  Moving bodies: prescribed rigid motion (foilcfd_set_body_motion)
 * ==========================================================================
 *  Any STL body may follow a prescribed rigid motion instead of standing
 *  still: an airfoil pitching about its quarter chord, a wing section
 *  plunging, a control surface turning about its hinge line, a flapping or
 *  oscillating part, a part sliding along a track. The motion has two parts,
 *  each made of channels (foilcfd_motion_channel: a sinusoid
 *  {mean, amplitude, frequency, phase} or a [t, value] table):
 *    - a rotation theta(t) about a unit axis a through a hinge point p
 *      (world frame, placed pose);
 *    - a translation d(t) = sum_k e_k s_k(t), up to three channels s_k [m]
 *      along their own unit directions e_k (world frame).
 *  A point x of the placed body is at x(t) = p + d(t) + R(a, theta(t)) (x - p)
 *  and its wall moves at u(x) = d'(t) + theta'(t) a x (x(t) - p - d(t)).
 *
 *  Method: the one the rotors use, generalized from a constant spin to any
 *  rigid schedule.
 *   - The wall is a stair-step of solid cells, re-voxelized every N steps
 *     (ray parity over a sub-box that holds every pose of the schedule, plus
 *     the surface pass for thin regions) at the pose of the middle of the N
 *     steps the cells will stand for (time-centred: they lead the body for
 *     half the period and lag it for the other half, so the mean error is
 *     zero; cut at the present pose, the lag pushed the wall's own speed
 *     against a wall behind the body and the lift grew with N,
 *     docs/MOVING_BODIES.md). N is the step count in which the fastest
 *     surface point travels half a cell, or the caller's own. A due cut is
 *     skipped while the body stands where its cells already are.
 *   - Every bounce-back link returns its population plus Ladd's moving-wall
 *     term 6 w_q rho_w (c_q . u_w) (Ladd 1994), u_w the rigid velocity above
 *     at the wetted surface of the solid cell it touches (re-evaluated every
 *     few steps, between re-voxelizations too, so the wall's speed is
 *     always the schedule's), and the momentum exchange that measures the
 *     load is the Galilean-invariant form of Wen et al. (2014).
 *   - Cells the body leaves are refilled with the equilibrium-plus-non-
 *     equilibrium refill of Caiazzo (2008): f = f_eq(rho~, u_w) + f_neq of
 *     the neighbouring fluid cell that lies furthest from the body along a
 *     lattice link (the extrapolation direction c_ex), rho~ the mean density
 *     of the cell's fluid neighbours and u_w the body's rigid velocity at the
 *     cell (the boundary velocity, Lallemand & Luo 2003). Caiazzo shows the
 *     equilibrium part alone leaves a first-order error at every refill;
 *     the copied non-equilibrium part brings it to the interior scheme's.
 *     Cells the body covers are emptied, as for a rotor.
 *   - The schedule is followed exactly from t = 0 (sim time, steps * dt):
 *     the startup ramp does not scale it. Give start_s to hold the body at
 *     its start pose until the flow has settled (the schedule's clock starts
 *     there; before it the body stands at the pose of start_s).
 *   - The time step: the fastest surface speed over the schedule,
 *     max |d'| + max |theta'| r_max (r_max the farthest vertex from the
 *     hinge axis), joins the speeds the reference speed is the fastest of.
 *   - The moment point of a moving body moves with it: the point the
 *     caller gave (or the transform translation) carried by the body's
 *     motion, so a pitching moment about the quarter chord stays about the
 *     quarter chord while the section plunges.
 *  Limits, stated plainly:
 *   - The geometry is a stair-step, as everywhere in this library; between
 *     re-voxelizations the cells lag the true pose by up to half a cell,
 *     while u_w is exact. A motion much smaller than a cell (a 0.1-cell
 *     flutter) is carried by u_w alone: the cells never change, the wall
 *     speed does (the transpiration view of a small motion).
 *   - Cells covered and uncovered at a re-voxelization exchange momentum
 *     with the body that the momentum exchange does not count; it shows as
 *     small spikes in the instantaneous load at the re-voxelization period.
 *     Average over a cycle, or fit the loads at the motion's frequency.
 *   - Surface loads (foilcfd_get_surface_forces) of a moving body are given
 *     on its triangles in the placed pose, forces turned back with it.
 *   - No mesh motion, no overset grid: a moving solid in a fixed grid.
 *
 * ==========================================================================
 *  Rotor models: actuator disk and actuator line (ABI 3)
 * ==========================================================================
 *  A rotor can also be a model instead of geometry: foilcfd_add_actuator_disk
 *  and foilcfd_add_actuator_line add a body with no triangles whose blades
 *  act on the air as a body force. Both apply their force after each step's
 *  collision by the exact difference method (Kupershtokh, Medvedev & Karpov
 *  2009, Comput. Math. Appl. 58, 965) on a sparse list of cells, in their
 *  own kernels: the stream-collide is not touched, and a simulation with no
 *  rotor model runs exactly as before (no extra launch, bit-identical
 *  populations).
 *   - Disk: the loading is given, per unit radius, as thrust dT/dr and
 *     torque dQ/dr (a blade-element momentum code supplies it). It is
 *     spread over an annulus about two cells thick along the axis (a
 *     raised-cosine profile, thickness_cells wide at half height) and
 *     normalized so the cells carry exactly the table's integrated thrust
 *     and torque. The air gets -T along the axis and the torque in the
 *     sense of the spin; the disk reports the reaction: thrust_n = T,
 *     torque_nm = -Q sign(omega), shaft_power_w = Q |omega|, all times the
 *     startup ramp. Its loading is one operating point, so its speed
 *     cannot change after the build.
 *   - Line: blades x points along each blade (about one point per cell, at
 *     segment centres between the first and last section). Every
 *     update_every steps each point samples the air (trilinear), forms the
 *     inflow angle against its own motion, takes lift and drag from its
 *     polar and pushes the reaction into the air through a Gaussian of
 *     width epsilon (Sorensen & Shen 2002, J. Fluids Eng. 124, 393; 2 cells
 *     by default, Troldborg 2009, Jha et al. 2014), at the blades' angle of
 *     every step. Optional tip correction of Shen et al. (2005, Wind Energy
 *     8, 457). Polar: Cl = cl_alpha (alpha - alpha0) within +-cl_max and
 *     Cd = cd0 + k Cl^2 up to stall, Viterna & Corrigan (1982) past it with
 *     Cd_max = 1.11 + 0.018 AR (AR = blade span / mean chord, 2.01 past AR
 *     50), mirrored about zero lift for negative angles. Reported loads are
 *     the sum of the point forces of the latest update.
 *  The time step of a modelled rotor: a disk adds its ideal far-wake speed
 *  (V + 2 v_i, momentum theory with V the inflow speed) to the speeds the
 *  reference speed is the fastest of; a line adds 0.3 of its tip speed
 *  (|omega| R), which keeps the tip under a third of a cell per
 *  step at the default lattice speed and a slipstream of up to 0.3 of the
 *  tip speed at the lattice speed. Give reference_speed_ms for more margin.
 *  Limits: the model's cells must be in the grid (cells outside are left
 *  out and the reported load is what the grid carries); a modelled rotor
 *  has no surface loads (foilcfd_get_triangles and
 *  foilcfd_get_surface_forces refuse it); field reads show the first moment
 *  sum(c f) / rho, which inside the forced cells is half a step's force
 *  short of the method's physical velocity.
 */
#ifndef FOILCFD_FOILCFD_H
#define FOILCFD_FOILCFD_H

#include <stddef.h>
#include <stdint.h>

/* ------------------------------------------------------------------------ */
/* Export macro: the shared library defines FOILCFD_BUILDING_LIBRARY.        */
/* ------------------------------------------------------------------------ */
#if defined(_WIN32)
#  if defined(FOILCFD_BUILDING_LIBRARY)
#    define FOILCFD_API __declspec(dllexport)
#  else
#    define FOILCFD_API __declspec(dllimport)
#  endif
#else
#  define FOILCFD_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief ABI version of this header. Bumped on any change to a struct
 *        layout or a function signature. Compare it with foilcfd_abi_version()
 *        at load time and refuse a mismatch.
 */
#define FOILCFD_ABI_VERSION 3u

/** @brief Opaque simulation handle. */
typedef struct foilcfd_sim foilcfd_sim;

/** @brief Result of every call. 0 is success. */
typedef enum foilcfd_status {
    FOILCFD_OK                   = 0, /**< Success. */
    FOILCFD_ERR_INVALID_ARGUMENT = 1, /**< A null pointer, a range, a size. */
    FOILCFD_ERR_CUDA             = 2, /**< The CUDA runtime or a kernel failed. */
    FOILCFD_ERR_OUT_OF_MEMORY    = 3, /**< Device or host allocation failed. */
    FOILCFD_ERR_IO               = 4, /**< An STL file could not be read. */
    FOILCFD_ERR_GEOMETRY         = 5, /**< An STL was refused or voxelized empty. */
    FOILCFD_ERR_DIVERGED         = 6, /**< The NaN / runaway watchdog tripped. */
    FOILCFD_ERR_STATE            = 7, /**< Call made in the wrong state (e.g.
                                           adding a body after the first step). */
    FOILCFD_ERR_INTERNAL         = 8  /**< An unexpected internal failure. */
} foilcfd_status;

/** @brief Side-wall treatment of the two z faces. */
typedef enum foilcfd_side_walls {
    FOILCFD_SIDES_SLIP     = 0, /**< Free-slip walls (default; 3D bodies). */
    FOILCFD_SIDES_PERIODIC = 1  /**< Periodic span (2.5D sections). */
} foilcfd_side_walls;

/** @brief How walls (bodies and the ground) meet the flow. */
typedef enum foilcfd_wall_treatment {
    FOILCFD_WALLS_MODELLED    = 0, /**< Default: bounce-back plus the app's iMEM
                                        wall model (law of the wall on the
                                        velocity relative to each wall). */
    FOILCFD_WALLS_BOUNCE_BACK = 1  /**< Plain half-way bounce-back (moving
                                        walls keep Ladd's term): the library's
                                        behaviour before ABI 2. */
} foilcfd_wall_treatment;

/** @brief Fields foilcfd_read_field can return. */
typedef enum foilcfd_field {
    FOILCFD_FIELD_VELOCITY = 0, /**< 3 floats per cell (u, v, w) [m/s], tunnel frame. */
    FOILCFD_FIELD_PRESSURE = 1, /**< 1 float per cell, gauge pressure [Pa]. */
    FOILCFD_FIELD_SOLID    = 2  /**< 1 float per cell: 0 fluid, else 1 + owner
                                     (body index + 1, or 255 for the ground). */
} foilcfd_field;

/** @brief Body index that names the ground in load queries. */
#define FOILCFD_BODY_GROUND (-2)

/**
 * @brief Simulation configuration. Fill with foilcfd_config_defaults first,
 *        then set what you need; struct_size guards layout drift.
 */
typedef struct foilcfd_config {
    uint32_t struct_size;            /**< sizeof(foilcfd_config). */
    int32_t  nx, ny, nz;             /**< Domain size in cells (each >= 8). */
    double   cell_size_m;            /**< Cell edge dx [m] (> 0). */
    double   air_density_kgm3;       /**< Reference density [kg/m^3] (default 1.225). */
    double   kinematic_viscosity_m2s;/**< nu [m^2/s] (default 1.48e-5); when <= 0,
                                          dynamic_viscosity_pas / density is used. */
    double   dynamic_viscosity_pas;  /**< mu [Pa s]; used only when nu <= 0. */
    double   inflow_ms[3];           /**< Inflow velocity, world frame [m/s].
                                          May be zero (still air, hovering rotor). */
    double   domain_origin_m[3];     /**< Tunnel-frame position of the grid's low
                                          corner [m]. */
    int32_t  side_walls;             /**< foilcfd_side_walls. */
    double   lattice_speed;          /**< Lattice speed of the reference speed;
                                          0 = 0.08, capped at 0.12. */
    double   reference_speed_ms;     /**< Optional floor on the reference speed
                                          [m/s]; 0 = derived from the case. */
    int32_t  device_index;           /**< CUDA device ordinal; -1 = 0 (the card a
                                          job scheduler exposed first). */
    char     device_uuid[48];        /**< Optional "GPU-xxxxxxxx-xxxx-..." UUID;
                                          wins over device_index when set. */
    int32_t  wall_treatment;         /**< foilcfd_wall_treatment (default
                                          FOILCFD_WALLS_MODELLED). */
} foilcfd_config;

/**
 * @brief Placement of an STL body in the world frame, applied in this order:
 *        scale (file units to metres), rotation about an axis through the
 *        world origin, translation.
 */
typedef struct foilcfd_transform {
    double scale;            /**< File units to metres (0.001 for mm files). > 0. */
    double rotation_axis[3]; /**< Rotation axis (any length > 0; ignored when
                                  rotation_deg == 0). */
    double rotation_deg;     /**< Right-handed rotation angle [deg]. */
    double translation_m[3]; /**< Translation [m]. */
} foilcfd_transform;

/** @brief Integrated loads on one body (or the ground), world frame. */
typedef struct foilcfd_loads {
    double force_n[3];       /**< Fluid force on the body [N], gauge: the reference
                                  pressure is taken out link by link, so an open
                                  surface (the ground) reports its friction and
                                  its pressure above the reference only. */
    double moment_nm[3];     /**< Fluid moment about moment_ref_m [N m]. */
    double moment_ref_m[3];  /**< Point the moment is taken about (world) [m]. */
    int64_t step;            /**< Step the loads were measured at. */
    int64_t wall_links;      /**< Bounce-back links that touched the body. */
} foilcfd_loads;

/** @brief Rotor loads (a body with foilcfd_set_rotor). */
typedef struct foilcfd_rotor_loads {
    double thrust_n;         /**< F . axis [N]. */
    double torque_nm;        /**< M . axis about the rotor point [N m]. */
    double shaft_power_w;    /**< -torque_nm * omega [W]. */
    double omega_rads;       /**< Angular velocity in effect (ramped) [rad/s]. */
    double angle_rad;        /**< Angle turned since the start [rad]. */
    int64_t revoxelizations; /**< Re-voxelizations so far. */
    int32_t revoxelize_every;/**< Steps between re-voxelizations in use. */
} foilcfd_rotor_loads;

/** @brief How a body's cells were chosen (foilcfd_body_info::voxel_rule). */
typedef enum foilcfd_voxel_rule {
    FOILCFD_VOXEL_INSIDE         = 0, /**< Cells whose centre is inside the
                                           closed surface (ray parity) only. */
    FOILCFD_VOXEL_INSIDE_SURFACE = 1  /**< Those plus every cell a triangle of
                                           a sub-cell-thin region crosses. */
} foilcfd_voxel_rule;

/** @brief What the voxelizer made of one body (valid after the first step). */
typedef struct foilcfd_body_info {
    int64_t triangles;       /**< Triangles loaded. */
    int64_t open_edges;      /**< Mesh edges not shared by exactly two facets
                                  (0 for a watertight STL). */
    int64_t solid_cells;     /**< Cells the last voxelization marked solid. */
    int32_t odd_parity_rows; /**< Rays that crossed the surface an odd number
                                  of times (left fluid; non-zero = leaky mesh). */
    int32_t is_rotor;        /**< 1 when foilcfd_set_rotor was called. */
    int32_t box[6];          /**< Voxelization sub-box {x0,y0,z0,x1,y1,z1} in cells
                                  (a rotor's covers its whole swept cylinder). */
    double  tip_radius_m;    /**< Rotor: largest vertex distance from the axis [m]. */
    /* ---- ABI 3: the voxel rule (see "Geometry: how a body becomes cells").
       ---- */
    int64_t surface_cells;   /**< Cells the last voxelization's surface pass
                                  added on top of the inside test (0 when
                                  voxel_rule is FOILCFD_VOXEL_INSIDE). Included
                                  in solid_cells. */
    int32_t thin_triangles;  /**< Triangles bounding material thinner than a
                                  cell (their crossed cells are solid). */
    int32_t voxel_rule;      /**< foilcfd_voxel_rule that built the body. */
} foilcfd_body_info;

/** @brief Run information: scaling, clock, honesty numbers. */
typedef struct foilcfd_info {
    uint32_t struct_size;        /**< sizeof(foilcfd_info); set by the caller. */
    int32_t  nx, ny, nz;
    double   cell_size_m;        /**< dx [m]. */
    double   time_step_s;        /**< dt [s]. */
    int64_t  steps;              /**< Steps since creation. */
    double   sim_time_s;         /**< steps * dt [s]. */
    double   reference_speed_ms; /**< U_ref [m/s] (fastest speed of the case). */
    double   inflow_lattice;     /**< Inlet speed in lattice units. */
    double   tau;                /**< Relaxation time in use (target). */
    int32_t  tau_clamped;        /**< 1 when the target Reynolds number was out of
                                      reach at this dx (LES carries the rest). */
    double   reynolds_target;    /**< U_ref * L_ref / nu, L_ref = largest body extent. */
    double   reynolds_effective; /**< What the lattice actually resolves. */
    double   reference_length_m; /**< L_ref [m]. */
    double   mlups;              /**< Million lattice updates per second, last batch. */
    int32_t  ramping;            /**< 1 while the startup ramp is still running. */
    int32_t  body_count;         /**< Bodies added. */
    int32_t  ground_enabled;     /**< 1 when the moving ground is on. */
    int32_t  device_ordinal;     /**< CUDA device in use. */
    char     device_name[128];   /**< Device name. */
    double   world_to_tunnel[9]; /**< Row-major rotation: v_tunnel = R v_world. */
    int32_t  wall_treatment;     /**< foilcfd_wall_treatment in use. */
    int32_t  wall_model_cells;   /**< Fluid cells the wall model covers. */
    double   wall_yplus_mean;    /**< Mean y+ of the wall model's sample points
                                      over cells with attached flow, last update. */
    double   wall_yplus_max;     /**< Largest such y+, last update. */
    int32_t  wall_model_active;  /**< Cells with attached flow at the last update
                                      (the rest run plain bounce-back). */
    /* ---- ABI 3. A caller built against ABI 2 passes the ABI 2 size
       (offsetof(foilcfd_info, rotor_model_cells)) and gets the fields
       above only. ---- */
    int64_t  rotor_model_cells;  /**< Cells the rotor models force (disk cells
                                      plus line annulus cells). */
    int32_t  rotor_models;       /**< Actuator disks and lines added. */
    int32_t  reserved_abi3;      /**< 0. */
} foilcfd_info;

/**
 * @brief Section polar of an actuator line (all angles in degrees).
 *        Cl = cl_alpha_per_rad (alpha - alpha0) held within +-cl_max and
 *        Cd = cd0 + k Cl^2 while |alpha - alpha0| <= alpha_stall_deg -
 *        alpha0_deg; Viterna & Corrigan past stall (see "Rotor models").
 */
typedef struct foilcfd_polar {
    double cl_alpha_per_rad; /**< Lift slope [1/rad], 0 < . <= 20 (thin airfoil: 2 pi). */
    double alpha0_deg;       /**< Zero-lift angle [deg], -30 .. 30. */
    double cd0;              /**< Drag at zero lift, 0 .. 2. */
    double k;                /**< Drag rise per Cl^2, 0 .. 10. */
    double alpha_stall_deg;  /**< Positive stall angle [deg], above alpha0_deg, up to 60. */
    double cl_max;           /**< Largest |Cl| before stall, 0 < . <= 5. */
} foilcfd_polar;

/** @brief An actuator disk (foilcfd_add_actuator_disk). */
typedef struct foilcfd_actuator_disk {
    uint32_t      struct_size;     /**< sizeof(foilcfd_actuator_disk). */
    double        axis[3];         /**< Thrust direction, world (any length > 0): the
                                        disk pushes the air toward -axis. */
    double        point_m[3];      /**< Disk centre, world [m]. */
    double        omega_rads;      /**< Spin about axis, right-handed [rad/s], != 0:
                                        sets the swirl's sense and the power. */
    double        hub_radius_m;    /**< Inner radius [m], >= 0. */
    double        tip_radius_m;    /**< Outer radius [m], > hub_radius_m. */
    const double* radial;          /**< radial_rows rows of 3 doubles: r_m,
                                        dT_dr_npm (thrust per metre of radius,
                                        along +axis on the disk), dQ_dr_nmpm (the
                                        torque per metre the disk absorbs from its
                                        shaft); copied at the call. r strictly
                                        increasing within [hub, tip]; read
                                        piecewise-linearly, held flat to hub and
                                        tip. */
    int32_t       radial_rows;     /**< 1 .. 10000. */
    double        thickness_cells; /**< Axial thickness at half height [cells];
                                        0 = 2. 1 .. 8. */
} foilcfd_actuator_disk;

/** @brief An actuator line rotor (foilcfd_add_actuator_line). */
typedef struct foilcfd_actuator_line {
    uint32_t             struct_size;     /**< sizeof(foilcfd_actuator_line). */
    double               axis[3];         /**< Rotor axis, world (any length > 0); the
                                               blades are built to thrust along it. */
    double               point_m[3];      /**< Hub centre, world [m]. */
    double               omega_rads;      /**< Build speed, right-handed about axis
                                               [rad/s], != 0: its sign is the sense the
                                               blades are built to turn, its size the
                                               cap of foilcfd_set_rotor_speed. */
    int32_t              blades;          /**< 1 .. 16. */
    const double*        sections;        /**< section_rows rows of 3 doubles: r_m,
                                               chord_m, twist_deg (from the rotation
                                               plane, positive pitching the leading
                                               edge toward +axis); copied at the
                                               call. r strictly increasing, >= 0; the
                                               blade spans the first to the last row. */
    int32_t              section_rows;    /**< 2 .. 1000. */
    const foilcfd_polar* polars;          /**< 1 polar for every section, or one per
                                               section row (read linearly between). */
    int32_t              polar_count;     /**< 1 or section_rows. */
    double               epsilon_cells;   /**< Gaussian width [cells]; 0 = 2. 1 .. 8. */
    int32_t              tip_correction;  /**< Non-zero: Shen et al. (2005) tip factor. */
    int32_t              update_every;    /**< Steps between force updates; 0 = 1
                                               (every step). 1 .. 1000. The spread
                                               follows the blades every step. */
    int32_t              points_per_blade;/**< 0 = one per cell of blade span (at
                                               least 8); else 2 .. 512. */
} foilcfd_actuator_line;

/* ------------------------------------------------------------------------ */
/* Versioning and errors                                                    */
/* ------------------------------------------------------------------------ */

/** @brief ABI version compiled into the library (== FOILCFD_ABI_VERSION). */
FOILCFD_API uint32_t foilcfd_abi_version(void);

/**
 * @brief Human-readable library version with the commit it was built from,
 *        e.g. "foilcfd 1.0 (abi 2, commit 765dc26)"; "+dirty" follows the
 *        commit when tracked files differed from it. Never NULL.
 */
FOILCFD_API const char* foilcfd_version_string(void);

/**
 * @brief The build stamp as one line of JSON, for a host program's build
 *        record, e.g.
 *        {"foilcfd_build":1,"version":"1.0","abi":2,"commit":"<40 hex>",
 *         "dirty":false,"cuda":"12.9.86","cuda_archs":"75,86,89,120"}
 *
 *  - "commit": git's HEAD when the library was built, or the
 *    FOILCFD_BUILD_COMMIT cache value; "unknown" when neither was there.
 *  - "dirty": true when tracked files differed from that commit.
 *  - "cuda": the nvcc version it was compiled with (the CUDA runtime is
 *    linked statically, so it is also the runtime's version).
 *  - "cuda_archs": the architectures compiled in, comma separated ("native"
 *    for a build for the build machine's card only).
 *
 * Static storage, never NULL. Touches no GPU, so it answers on a machine
 * without one.
 */
FOILCFD_API const char* foilcfd_build_info(void);

/** @brief Fixed English name of a status code. Never NULL. */
FOILCFD_API const char* foilcfd_status_string(foilcfd_status status);

/**
 * @brief The last error sentence for @p sim, or for the calling thread's
 *        last simulation-less failure when @p sim is NULL. Empty string when
 *        there is none. Valid until the next call on the same simulation.
 */
FOILCFD_API const char* foilcfd_last_error(const foilcfd_sim* sim);

/* ------------------------------------------------------------------------ */
/* Lifecycle                                                                */
/* ------------------------------------------------------------------------ */

/** @brief Fill @p config with defaults (64^3 cells of 1 cm, still air). */
FOILCFD_API void foilcfd_config_defaults(foilcfd_config* config);

/**
 * @brief Create a simulation. Selects the device and checks the request
 *        against it; device memory is allocated at the first step, after the
 *        bodies are in, because the time step depends on the fastest rotor.
 * @param config Configuration (struct_size must be set).
 * @param out    Receives the handle; NULL on failure.
 */
FOILCFD_API foilcfd_status foilcfd_create(const foilcfd_config* config,
                                          foilcfd_sim** out);

/** @brief Destroy a simulation and release its device memory. NULL is a no-op. */
FOILCFD_API void foilcfd_destroy(foilcfd_sim* sim);

/* ------------------------------------------------------------------------ */
/* Scene (before the first step)                                            */
/* ------------------------------------------------------------------------ */

/**
 * @brief Add an STL body from a file (binary or ASCII).
 * @param sim       Simulation.
 * @param utf8_path File path, UTF-8.
 * @param transform Placement (NULL = identity in metres).
 * @param out_body  Receives the body index (0-based); may be NULL.
 */
FOILCFD_API foilcfd_status foilcfd_add_stl_file(foilcfd_sim* sim,
                                                const char* utf8_path,
                                                const foilcfd_transform* transform,
                                                int32_t* out_body);

/** @brief Add an STL body from a memory buffer; the bytes are copied. */
FOILCFD_API foilcfd_status foilcfd_add_stl_memory(foilcfd_sim* sim,
                                                  const void* data, size_t size,
                                                  const foilcfd_transform* transform,
                                                  int32_t* out_body);

/**
 * @brief Point the body's moment is taken about (world frame). Default: the
 *        body's transform translation. For a rotor, the rotor point is used
 *        for torque regardless.
 */
FOILCFD_API foilcfd_status foilcfd_set_moment_reference(foilcfd_sim* sim,
                                                        int32_t body,
                                                        const double point_m[3]);

/**
 * @brief Turn the moving ground on or off.
 * @param enabled     Non-zero for on.
 * @param velocity_ms Ground surface velocity, world frame [m/s] (NULL = at
 *                    rest). Must have no vertical part in the tunnel frame.
 */
FOILCFD_API foilcfd_status foilcfd_set_ground(foilcfd_sim* sim, int32_t enabled,
                                              const double velocity_ms[3]);

/**
 * @brief Make a body a rotor turning at @p omega_rads about @p axis through
 *        @p point_m (world frame, right-hand rule).
 * @param revoxelize_every Steps between re-voxelizations; 0 = automatic
 *                         (tip travel of half a cell).
 */
FOILCFD_API foilcfd_status foilcfd_set_rotor(foilcfd_sim* sim, int32_t body,
                                             const double axis[3],
                                             const double point_m[3],
                                             double omega_rads,
                                             int32_t revoxelize_every);

/* ------------------------------------------------------------------------ */
/* Running and reading                                                      */
/* ------------------------------------------------------------------------ */

/**
 * @brief Advance @p steps time steps. The first call builds the grid,
 *        voxelizes the bodies and allocates the device state (pass 0 to
 *        build without stepping, e.g. to read the solid mask). Returns
 *        FOILCFD_ERR_DIVERGED (with the solver's diagnosis) when the
 *        watchdog trips; the simulation then refuses further steps.
 */
FOILCFD_API foilcfd_status foilcfd_step(foilcfd_sim* sim, int64_t steps);

/** @brief Run information (struct_size must be set by the caller). */
FOILCFD_API foilcfd_status foilcfd_get_info(foilcfd_sim* sim, foilcfd_info* out);

/**
 * @brief Integrated loads on a body, or on the ground with
 *        FOILCFD_BODY_GROUND: the mean of the last two steps of the latest
 *        foilcfd_step call (see "Resolution" for why one step is not a
 *        load). Straight after a build with foilcfd_step(sim, 0), the present
 *        state alone.
 */
FOILCFD_API foilcfd_status foilcfd_get_loads(foilcfd_sim* sim, int32_t body,
                                             foilcfd_loads* out);

/** @brief Voxelization report of one body (after the first step). */
FOILCFD_API foilcfd_status foilcfd_get_body_info(foilcfd_sim* sim, int32_t body,
                                                 foilcfd_body_info* out);

/** @brief Thrust, torque and power of a rotor body (the same two-step mean
 *         as foilcfd_get_loads; omega and angle are the current ones). An
 *         actuator disk or line (ABI 3) answers too: its thrust and torque
 *         are the reaction of the force it put into the air on the last
 *         step (a line: the point forces of its latest update), and its
 *         revoxelization fields are 0. */
FOILCFD_API foilcfd_status foilcfd_get_rotor_loads(foilcfd_sim* sim, int32_t body,
                                                   foilcfd_rotor_loads* out);

/**
 * @brief Copy a field into a caller buffer, x fastest, then y, then z.
 * @param box   Half-open cell box {x0, y0, z0, x1, y1, z1}; NULL = the whole
 *              grid. A slice is a box one cell thick.
 * @param out   Buffer of at least @p out_count floats.
 * @param out_count Floats available: cells * 3 for velocity, cells otherwise.
 */
FOILCFD_API foilcfd_status foilcfd_read_field(foilcfd_sim* sim,
                                              foilcfd_field field,
                                              const int32_t box[6],
                                              float* out, size_t out_count);

/* ------------------------------------------------------------------------ */
/* Motion over time (between foilcfd_step calls, after the build)           */
/* ------------------------------------------------------------------------ */
/*
 * The grid's time step is fixed at the build from the fastest speed the case
 * names (inflow, ground, rotor tips, reference_speed_ms). A run whose speeds
 * change over time gives that maximum at the build: the inflow (or
 * reference_speed_ms) at its top speed, each rotor at its top omega. These
 * calls then move the speeds below it. Every wall and the inlet follow the
 * new value from the next step; the startup ramp still scales them while it
 * runs.
 */

/**
 * @brief Set the inflow speed [m/s] along the inflow direction given at the
 *        build (the tunnel's +x). 0 <= speed_ms <= reference speed
 *        (foilcfd_info::reference_speed_ms). A car accelerating on a road is
 *        this together with foilcfd_set_ground at the same speed.
 */
FOILCFD_API foilcfd_status foilcfd_set_inflow_speed(foilcfd_sim* sim, double speed_ms);

/** @brief Largest inflow yaw foilcfd_set_inflow_yaw takes [degrees]. Past it
 *         the cross flow would meet the outlet face sideways and the inlet
 *         would no longer be where the air comes in. */
#define FOILCFD_MAX_INFLOW_YAW_DEG 45.0

/**
 * @brief Turn the inflow about the tunnel's up (+y) by @p yaw_rad,
 *        right-handed (ABI 3, added with the motion.yaw_deg table): the
 *        inlet then runs at speed (cos, 0, -sin) in the tunnel frame, and a
 *        moving ground turns with it. A body that yaws to its path, seen
 *        from the body: a car's sideslip in a turn, an aircraft's sideslip.
 *        The air's speed is unchanged (foilcfd_set_inflow_speed sets it).
 *        Callable before the build (the run starts at that yaw) or after
 *        it. A yaw other than 0 needs periodic side walls
 *        (FOILCFD_SIDES_PERIODIC): the cross flow leaves through the side it
 *        reaches and comes back in through the other, which a slip wall
 *        would stop. |yaw| at most FOILCFD_MAX_INFLOW_YAW_DEG; 0 is the
 *        plain inlet bit for bit. What the yaw cannot carry: the air of a
 *        body that turns is a rotating field in the body's frame (each point
 *        meets the air at its own angle); the tunnel gives every point the
 *        same angle, the one at the reference point the caller chose.
 * @param yaw_rad The yaw [rad].
 */
FOILCFD_API foilcfd_status foilcfd_set_inflow_yaw(foilcfd_sim* sim, double yaw_rad);

/*
 * foilcfd_set_ground may also be called after the build, to change the ground
 * velocity (enabled must stay as it was built; the speed must not pass the
 * reference speed).
 */

/**
 * @brief Change a rotor's angular velocity after the build. |omega_rads| must
 *        not exceed the |omega| given to foilcfd_set_rotor before the build
 *        (it set the time step and the re-voxelization period); the sign may
 *        change. A pitch or yaw schedule of a whole body is a rotor whose
 *        omega follows the schedule's slope. An actuator line takes it the
 *        same way (its blades keep the sense they were built for, so a
 *        reversed spin meets them from behind); an actuator disk refuses it.
 */
FOILCFD_API foilcfd_status foilcfd_set_rotor_speed(foilcfd_sim* sim, int32_t body,
                                                   double omega_rads);

/* ------------------------------------------------------------------------ */
/* Surface loads per triangle (docs/SURFACE_LOADS.md)                       */
/* ------------------------------------------------------------------------ */

/**
 * @brief Copy a body's triangles as placed (scale, rotation and translation
 *        applied; a rotor at angle 0), world frame [m], 9 floats per
 *        triangle in STL file order (facets whose three vertices coincide
 *        are dropped by the reader; foilcfd_body_info::triangles counts the
 *        rest).
 * @param out_count Floats available (>= 9 * foilcfd_body_info::triangles).
 */
FOILCFD_API foilcfd_status foilcfd_get_triangles(foilcfd_sim* sim, int32_t body,
                                                 float* out, size_t out_count);

/**
 * @brief The air's force on each triangle of a body [N], world frame, 3
 *        doubles per triangle in the order of foilcfd_get_triangles. The
 *        first call for a body arms it and returns the present step alone;
 *        from then on every foilcfd_step measures the body on its last two
 *        steps, and later calls return that pair's mean, the same window as
 *        foilcfd_get_loads. Each
 *        bounce-back link's gauge momentum exchange (with the modelled wall
 *        shear when the wall model is on) goes to the triangle nearest the
 *        link midpoint; a rotor's links are taken back to its placed pose
 *        first and their forces rotated back with them, so the forces belong
 *        to the triangles of foilcfd_get_triangles. The forces of one call
 *        sum to foilcfd_get_loads' force_n, less what @p unmapped_links
 *        carried (links with no triangle within a few cells; 0 in a sane
 *        run). Split into pressure and shear along each triangle's normal
 *        as docs/SURFACE_LOADS.md describes.
 *
 *        What arming costs: a still body's links and their triangles are
 *        searched once, at the first measurement, and every measurement
 *        after only walks that list (a fraction of a millisecond per step
 *        call for a dozen bodies). A rotor's links are searched in both
 *        measurements of every step call, because they map to its
 *        triangles through its present angle; a still body within reach of
 *        a rotor's swept box is searched again after each re-voxelization.
 * @param out_count      Doubles available (>= 3 * triangles).
 * @param unmapped_links Optional: links no triangle was found for.
 */
FOILCFD_API foilcfd_status foilcfd_get_surface_forces(foilcfd_sim* sim, int32_t body,
                                                      double* out, size_t out_count,
                                                      int64_t* unmapped_links);

/* ------------------------------------------------------------------------ */
/* Rotor models (ABI 3; see "Rotor models" above)                           */
/* ------------------------------------------------------------------------ */

/**
 * @brief Add an actuator disk as a new body (no geometry). Before the first
 *        step. foilcfd_get_loads reports the reaction on the disk (moment
 *        about the disk centre unless foilcfd_set_moment_reference moves
 *        it), foilcfd_get_rotor_loads its thrust, torque and power.
 * @param out_body Receives the body index; may be NULL.
 */
FOILCFD_API foilcfd_status foilcfd_add_actuator_disk(foilcfd_sim* sim,
                                                     const foilcfd_actuator_disk* disk,
                                                     int32_t* out_body);

/**
 * @brief Add an actuator line rotor as a new body (no geometry). Before the
 *        first step. Its speed may follow foilcfd_set_rotor_speed after the
 *        build, as a resolved rotor's does.
 * @param out_body Receives the body index; may be NULL.
 */
FOILCFD_API foilcfd_status foilcfd_add_actuator_line(foilcfd_sim* sim,
                                                     const foilcfd_actuator_line* line,
                                                     int32_t* out_body);

/* ------------------------------------------------------------------------ */
/* Downsampled fields and a state fingerprint (ABI 3)                       */
/* ------------------------------------------------------------------------ */

/**
 * @brief Block means of a field over the whole grid: block (i, j, k) covers
 *        cells [i*b, (i+1)*b) x [j*b, (j+1)*b) x [k*b, (k+1)*b), and only
 *        plain fluid cells count (bodies, the ground and the domain's
 *        boundary layers do not). The block grid is floor(n / b) per axis.
 *        x fastest, then y, then z; a block with no fluid cell is NaN.
 *        Computed on the device, so only the small result crosses the bus
 *        (docs/FIELD_FRAMES.md is the file foilcfd_run writes from it).
 * @param field     FOILCFD_FIELD_VELOCITY (3 floats per block: the mean
 *                  velocity [m/s], tunnel frame) or FOILCFD_FIELD_PRESSURE
 *                  (1 float: the mean gauge pressure [Pa]).
 * @param block     Cells per block edge, 1 .. 64, at most the smallest
 *                  grid dimension.
 * @param out       Buffer of at least out_count floats.
 * @param out_count Floats available (blocks * 3 for velocity, blocks otherwise).
 * @param out_dims  Optional: receives the block grid {nx, ny, nz}.
 */
FOILCFD_API foilcfd_status foilcfd_read_field_blocks(foilcfd_sim* sim, foilcfd_field field,
                                                     int32_t block, float* out,
                                                     size_t out_count, int32_t out_dims[3]);

/* ------------------------------------------------------------------------ */
/* Plane slices for live viewers (ABI 3, added with foilcfd_live)           */
/* ------------------------------------------------------------------------ */
/*
 * A live viewer (src/tools/foilcfd_live.cpp, docs/LIVE.md) wants one plane of
 * the flow many times a second. foilcfd_read_slice reduces that plane on the
 * device and hands back binary16 values, so a 256 x 128 picture is 64 KiB on
 * the bus instead of the megabytes a velocity box read would move. Adding a
 * function changes no struct and no existing signature, so the ABI number
 * stays 3; a host that wants it checks for the symbol.
 */

/** @brief What foilcfd_read_slice returns per pixel. */
typedef enum foilcfd_slice_quantity {
    FOILCFD_SLICE_SPEED     = 0, /**< Mean |u| over the pixel's fluid cells [m/s]. */
    FOILCFD_SLICE_PRESSURE  = 1, /**< Mean gauge pressure [Pa]. */
    FOILCFD_SLICE_VORTICITY = 2, /**< Mean vorticity component along the plane's
                                      normal (+axis, right-handed) [1/s], from
                                      central differences in the plane (one-sided
                                      next to a wall). */
    FOILCFD_SLICE_VELOCITY_A = 3, /**< Mean velocity component along the plane's
                                       first in-plane axis [m/s] (y for axis 0,
                                       x for axes 1 and 2): with VELOCITY_B, the
                                       in-plane flow a viewer advects tracers in. */
    FOILCFD_SLICE_VELOCITY_B = 4, /**< Mean velocity component along the plane's
                                       second in-plane axis [m/s] (z for axes 0
                                       and 1, y for axis 2). */
    FOILCFD_SLICE_Q          = 5  /**< Mean Q-criterion, Q = 0.5 (|Omega|^2 - |S|^2)
                                       from the full 3-D velocity gradient (central
                                       differences, one-sided next to a wall),
                                       divided by rate^2 with rate = U_ref / dx
                                       [1/s] (foilcfd_info reference_speed_ms over
                                       cell_size_m): dimensionless, so it stays
                                       well inside binary16. Positive in a vortex
                                       core, negative where strain wins. */
} foilcfd_slice_quantity;

/**
 * @brief One plane of the flow, block-averaged on the device, as IEEE 754
 *        binary16 bits.
 *
 * The plane is the cell layer @p index along grid axis @p axis (0 = x,
 * 1 = y, 2 = z, tunnel frame). Its two in-plane axes, in order, are (y, z)
 * for axis 0, (x, z) for axis 1 and (x, y) for axis 2; pixel (i, j) covers
 * in-plane cells [i b, (i+1) b) x [j b, (j+1) b) and the pixel grid is
 * floor(n / b) per in-plane axis, first axis fastest. Only plain fluid cells
 * count; a pixel with none is the quiet NaN 0x7E00, a value past 65504 is
 * infinity (the same conventions as docs/FIELD_FRAMES.md).
 *
 * @param quantity  foilcfd_slice_quantity.
 * @param axis      0, 1 or 2.
 * @param index     Cell layer, 0 .. n(axis) - 1.
 * @param block     Cells per pixel edge, 1 .. 64, at most each in-plane size.
 * @param out       Buffer of at least out_count binary16 values.
 * @param out_count Values available (pixel count).
 * @param out_dims  Optional: receives the pixel grid {n0, n1}.
 */
FOILCFD_API foilcfd_status foilcfd_read_slice(foilcfd_sim* sim, int32_t quantity, int32_t axis,
                                              int32_t index, int32_t block, uint16_t* out,
                                              size_t out_count, int32_t out_dims[2]);

/**
 * @brief The whole flow, block-averaged on the device, as five planes of
 *        IEEE 754 binary16 bits: what a live viewer draws in 3-D (a velocity
 *        volume, particles advected through it, a Q-criterion isosurface).
 *
 * Block (i, j, k) covers cells [i b, (i+1) b) x [j b, (j+1) b) x
 * [k b, (k+1) b); the block grid is floor(n / b) per axis, x fastest, then y,
 * then z. Only plain fluid cells count. At every one of them the full
 * velocity gradient is taken at full resolution (central differences,
 * one-sided next to a wall or the grid's edge) before anything is averaged,
 * so a vortex thinner than a block still shows in the block's Q.
 *
 * The planes, each out_dims[0] * out_dims[1] * out_dims[2] values, back to
 * back in @p out:
 *   0, 1, 2  the mean velocity u, v, w [m/s], tunnel frame;
 *   3        the mean Q-criterion divided by rate^2 (dimensionless; see
 *            FOILCFD_SLICE_Q), rate = U_ref / dx [1/s];
 *   4        the mean vorticity magnitude |curl u| [1/s].
 * A block with no fluid cell is the quiet NaN 0x7E00 in all five; a value
 * past 65504 is infinity (docs/FIELD_FRAMES.md's conventions).
 *
 * @param block      Cells per block edge, 1 .. 64, at most the smallest grid
 *                   dimension.
 * @param out        Buffer of at least out_count binary16 values.
 * @param out_count  Values available (5 * blocks).
 * @param out_dims   Optional: receives the block grid {nx, ny, nz}.
 * @param out_rate_s Optional: receives rate = U_ref / dx [1/s], the factor
 *                   plane 3 was divided by twice.
 */
FOILCFD_API foilcfd_status foilcfd_read_volume(foilcfd_sim* sim, int32_t block, uint16_t* out,
                                               size_t out_count, int32_t out_dims[3], double* out_rate_s);

/**
 * @brief A 64-bit fingerprint of the solver state: every population of
 *        every real cell (bit patterns) and every cell flag, combined
 *        order-independently on the device. Two runs with equal fingerprints
 *        hold the same bits; it is the check that a feature switched off
 *        changes nothing. After the build.
 */
FOILCFD_API foilcfd_status foilcfd_state_fingerprint(foilcfd_sim* sim, uint64_t* out);

/* ------------------------------------------------------------------------ */
/* Moving bodies: prescribed rigid motion (see "Moving bodies" above)       */
/* ------------------------------------------------------------------------ */
/*
 * Added with ABI 3 kept: new structs and functions only, no existing struct
 * or signature changed, so a host built against ABI 3 keeps working and one
 * that wants motion checks for the symbols (foilcfd_set_body_motion).
 */

/** @brief What one motion channel is. */
typedef enum foilcfd_channel_kind {
    FOILCFD_CHANNEL_NONE  = 0, /**< Unused: the channel holds 0. */
    FOILCFD_CHANNEL_SINE  = 1, /**< mean + amplitude sin(2 pi f t + phase). */
    FOILCFD_CHANNEL_TABLE = 2  /**< [t, value] rows, piecewise linear, held
                                    flat past either end. */
} foilcfd_channel_kind;

/** @brief Most rows a channel table holds. */
#define FOILCFD_MAX_CHANNEL_ROWS 10000

/** @brief Most translation channels a motion carries. */
#define FOILCFD_MAX_TRANSLATION_CHANNELS 3

/**
 * @brief One channel of a prescribed motion: an angle [rad] for the
 *        rotation, a distance [m] for a translation. Time t is the
 *        schedule's own clock, sim time minus foilcfd_body_motion::start_s.
 */
typedef struct foilcfd_motion_channel {
    int32_t       kind;         /**< foilcfd_channel_kind. */
    double        mean;         /**< Sine: the value it oscillates about. */
    double        amplitude;    /**< Sine: the half swing (any sign). */
    double        frequency_hz; /**< Sine: > 0, at most 1e6. */
    double        phase_deg;    /**< Sine: phase at t = 0 [deg]. */
    const double* table;        /**< Table: table_rows rows of [t_s, value];
                                     t from 0, strictly increasing, at most
                                     1e4 s; copied at the call. */
    int32_t       table_rows;   /**< Table: 1 .. FOILCFD_MAX_CHANNEL_ROWS. */
} foilcfd_motion_channel;

/** @brief A body's prescribed rigid motion (foilcfd_set_body_motion). */
typedef struct foilcfd_body_motion {
    uint32_t               struct_size;   /**< sizeof(foilcfd_body_motion). */
    double                 axis[3];       /**< Rotation axis, world (any length > 0;
                                               ignored when rotation is NONE). */
    double                 point_m[3];    /**< Hinge point on the axis, world, in the
                                               placed pose [m]. */
    foilcfd_motion_channel rotation;      /**< theta(t) [rad], right-handed about axis. */
    double                 directions[FOILCFD_MAX_TRANSLATION_CHANNELS][3];
                                          /**< Unit direction of each translation
                                               channel, world (any length > 0 for
                                               a channel in use). */
    foilcfd_motion_channel translation[FOILCFD_MAX_TRANSLATION_CHANNELS];
                                          /**< s_k(t) [m] along directions[k]. */
    double                 start_s;       /**< Sim time the schedule's clock starts
                                               [s], >= 0; before it the body stands
                                               at the schedule's t = 0 pose. */
    int32_t                revoxelize_every; /**< Steps between re-voxelizations;
                                               0 = automatic (the fastest surface
                                               point travels half a cell). */
} foilcfd_body_motion;

/** @brief Where a moving body is and how it moves (foilcfd_get_body_motion). */
typedef struct foilcfd_body_motion_state {
    uint32_t struct_size;          /**< sizeof(foilcfd_body_motion_state); set by the caller. */
    double   schedule_time_s;      /**< The schedule's clock at the present step [s]
                                        (0 before start_s). */
    double   angle_rad;            /**< theta at the present step [rad]. */
    double   angular_velocity_rads;/**< theta' [rad/s]. */
    double   offset_m[3];          /**< d at the present step, world [m]. */
    double   velocity_ms[3];       /**< d', world [m/s]. */
    double   cells_angle_rad;      /**< theta of the pose the cells were cut at. */
    double   cells_offset_m[3];    /**< d of the pose the cells were cut at, world [m]. */
    double   max_surface_speed_ms; /**< Fastest surface speed over the schedule
                                        [m/s] (what the time step holds). */
    double   moment_ref_m[3];      /**< The moment point at the present step, world [m]. */
    int64_t  revoxelizations;      /**< Re-voxelizations so far. */
    int64_t  refilled_cells;       /**< Cells the body has uncovered and refilled so far. */
    int32_t  revoxelize_every;     /**< Steps between re-voxelizations in use. */
    int32_t  reserved;             /**< 0. */
} foilcfd_body_motion_state;

/**
 * @brief Give an STL body a prescribed rigid motion (before the first step;
 *        see "Moving bodies"). Not with foilcfd_set_rotor on the same body
 *        and not on a rotor model. The body is built at the schedule's
 *        t = 0 pose. Refused: a channel out of range, an axis or a direction
 *        of zero length, a table whose times do not rise, a motion that
 *        never moves (every channel NONE).
 */
FOILCFD_API foilcfd_status foilcfd_set_body_motion(foilcfd_sim* sim, int32_t body,
                                                   const foilcfd_body_motion* motion);

/**
 * @brief The present pose and speed of a moving body (after the build; also
 *        before it, with the build-time fields zero). struct_size must be set.
 */
FOILCFD_API foilcfd_status foilcfd_get_body_motion(foilcfd_sim* sim, int32_t body,
                                                   foilcfd_body_motion_state* out);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FOILCFD_FOILCFD_H */
