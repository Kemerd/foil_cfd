// FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
/**
 * @file rotor_models.cuh
 * @brief Rotor models of the headless library: the actuator disk and the
 *        actuator line, as body forces on a sparse list of cells, applied to
 *        the freshly collided populations by the exact difference method.
 *
 * ==========================================================================
 *  Where these run
 * ==========================================================================
 *  The library installs a post-collision hook on the solver
 *  (LBMSolver::setPostCollisionHook). Every step, after the stream-collide
 *  has written the buffer the next step pulls from, the hook launches the
 *  kernels below on that buffer. The stream-collide kernel is not touched,
 *  and a simulation without a rotor model installs no hook at all, so its
 *  steps are bit-identical to a library without this file.
 *
 * ==========================================================================
 *  Exact difference method (Kupershtokh, Medvedev & Karpov 2009)
 * ==========================================================================
 *  A body force F (lattice units: momentum per cell per step) changes a
 *  cell's velocity by du = F / rho over one step. The exact difference
 *  method adds the change of the equilibrium that velocity step makes:
 *
 *      f_q  +=  feq_q(rho, u + du) - feq_q(rho, u),
 *
 *  with rho and u the cell's own moments. Collision (TRT + Smagorinsky)
 *  conserves mass and momentum, so the moments of the post-collision
 *  populations are the moments the collision used, and the kernel reads them
 *  straight from the buffer: no extra per-cell array is needed. The physical
 *  velocity of the method is u + du / 2. feq is the solver's own second-order
 *  equilibrium (lbm_core.cu equilibrium19), so the added term carries exactly
 *  the momentum F and no mass.
 *    A.L. Kupershtokh, D.A. Medvedev, D.I. Karpov, "On equations of state in
 *    a lattice Boltzmann method", Comput. Math. Appl. 58 (2009) 965-974.
 *
 * ==========================================================================
 *  Actuator line (Sorensen & Shen 2002)
 * ==========================================================================
 *  Each blade is a line of points. At each point the kernel samples the air
 *  velocity (trilinear over the eight surrounding cell centres), forms the
 *  inflow angle against the blade's own motion, takes lift and drag from the
 *  section polar and spreads the reaction onto the cells with a Gaussian of
 *  width epsilon:
 *      eta(d) = exp(-(d / eps)^2) / (eps^3 pi^(3/2)).
 *    J.N. Sorensen, W.Z. Shen, "Numerical modeling of wind turbine wakes",
 *    J. Fluids Eng. 124 (2002) 393-399.
 *  epsilon defaults to 2 cells, the smallest width that keeps the forcing
 *  smooth on the grid (N. Troldborg, "Actuator line modeling of wind turbine
 *  wakes", PhD thesis, DTU 2009; P.K. Jha, M.J. Churchfield, P.J. Moriarty,
 *  S. Schmitz, "Guidelines for volume force distributions within actuator
 *  line modeling of wind turbines on large-eddy simulation-type grids",
 *  J. Sol. Energy Eng. 136 (2014) 031003).
 *  Optional tip correction (Shen, Mikkelsen, Sorensen & Bak 2005, Wind
 *  Energy 8, 457): lift and drag times
 *      F1 = (2 / pi) acos(exp(-g B (R - r) / (2 r sin phi))),
 *      g  = exp(-0.125 (B Omega R / U_inf - 21)) + 0.1.
 */
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <vector_types.h> // float2

#include "../sim/lbm_core.cuh"

namespace foilcfd {
namespace lib {

// ===========================================================================
// Actuator disk: a fixed force per listed cell.
// ===========================================================================

/// @brief The disk's forced cells: one entry per fluid cell inside the
/// annulus, with the force the disk puts on the air there at full load
/// (lattice units, tunnel frame). SoA so the kernel's reads coalesce.
struct ForcedCellsView {
    const long long* cell = nullptr; ///< Unpadded cell index x + nx (y + ny z).
    const float*     fx   = nullptr; ///< Force on the air, x [lattice].
    const float*     fy   = nullptr; ///< Force on the air, y.
    const float*     fz   = nullptr; ///< Force on the air, z.
    int              count = 0;      ///< Entries.
};

/// @brief Add the disk's force, times @p scale (the startup ramp), to the
/// listed cells of @p fresh by the exact difference method. Cells that are
/// not plain fluid at the time (a moving body swept over them) are skipped.
/// @param fresh  The buffer the step just wrote (padded view).
/// @param cells  The disk's cell list.
/// @param scale  Load factor, 0..1 (0 launches nothing).
cudaError_t launchDiskForcing(DeviceLatticeView fresh, ForcedCellsView cells, float scale,
                              cudaStream_t stream);

// ===========================================================================
// Actuator line.
// ===========================================================================

/// @brief One actuator point of a blade (the same for every blade), with its
/// section and polar. Lengths in cells, angles in radians.
struct AlPoint {
    float r      = 0.0f; ///< Distance from the axis [cells].
    float dr     = 0.0f; ///< Span the point stands for [cells].
    float chord  = 0.0f; ///< Chord [cells].
    float twist  = 0.0f; ///< Section angle from the rotation plane [rad].
    // ---- polar: Cl = clAlpha (alpha - alpha0), Cd = cd0 + k Cl^2 up to stall
    float clAlpha  = 0.0f; ///< Lift slope [1/rad].
    float alpha0   = 0.0f; ///< Zero-lift angle [rad].
    float cd0      = 0.0f; ///< Drag at zero lift.
    float k        = 0.0f; ///< Drag rise per Cl^2.
    float clMax    = 0.0f; ///< Cap on |Cl| before stall.
    float stallZ   = 0.0f; ///< Stall angle measured from zero lift [rad], > 0.
    // ---- Viterna & Corrigan (1982) post-stall constants, set on the host
    float vA1 = 0.0f, vA2 = 0.0f, vB1 = 0.0f, vB2 = 0.0f;
};

/// @brief Where a rotor sits and how its blades are laid out (lattice
/// units, tunnel frame). e2 = axis x e1, so blade b at azimuth
/// psi = angle + 2 pi b / blades points along cos(psi) e1 + sin(psi) e2 and
/// a positive angle turns right-handed about the axis.
struct AlGeometry {
    float center[3] = {0.0f, 0.0f, 0.0f}; ///< Rotor point [cells].
    float axis[3]   = {1.0f, 0.0f, 0.0f}; ///< Unit axis (thrust is along +axis).
    float e1[3]     = {0.0f, 1.0f, 0.0f}; ///< Unit radial reference.
    float e2[3]     = {0.0f, 0.0f, 1.0f}; ///< axis x e1.
    int   blades    = 2;
    int   perBlade  = 0;     ///< Points per blade.
    float epsilon   = 2.0f;  ///< Gaussian width [cells].
    float spin      = 1.0f;  ///< +1 or -1: the sense the blades are built to turn.
    float tipRadius = 0.0f;  ///< R [cells] (tip correction).
    int   tipCorrection = 0; ///< 1: Shen et al. (2005) F1 on lift and drag.
    float shenG     = 0.1f;  ///< g of the tip correction (host computes it).
    int   periodicZ = 0;     ///< 1 when the span wraps (velocity sampling).
};

/// @brief Point forces of one actuator line at the current blade angle.
///
/// One thread per point (blade-major: index = b * perBlade + k). Each thread
/// samples the velocity at its point from @p fresh (the moments of the
/// post-collision populations, plus half the line's own force density from
/// @p forcePrev, the physical velocity of the exact difference method),
/// evaluates the polar and writes the force on the AIR into @p forceNext:
/// x = along +axis, y = along the blade's direction of motion.
/// @param fresh      The buffer the step just wrote (padded view).
/// @param geo        Rotor layout.
/// @param angle      Blade angle this step [rad].
/// @param omega      Angular velocity this step, signed, ramped [rad/step].
/// @param pts        perBlade AlPoint entries (device).
/// @param forcePrev  The forces of the previous update (device, blades *
///                   perBlade), used for the half-force velocity correction.
/// @param forceNext  Output (device, same size); must not alias forcePrev.
cudaError_t launchActuatorLineForces(DeviceLatticeView fresh, AlGeometry geo, float angle,
                                     float omega, const AlPoint* pts, const float2* forcePrev,
                                     float2* forceNext, cudaStream_t stream);

/// @brief Spread an actuator line's point forces onto its cell list with the
/// Gaussian and add them to @p fresh by the exact difference method.
/// @param fresh     The buffer the step just wrote (padded view).
/// @param geo       Rotor layout.
/// @param angle     Blade angle this step [rad] (the points' positions).
/// @param pts       perBlade AlPoint entries (device; radius only is read).
/// @param force     Point forces on the air (device, blades * perBlade).
/// @param scale     Load factor (the startup ramp), 0..1.
/// @param cells     Unpadded indices of the cells that may be forced (the
///                  swept annulus grown by 3 epsilon), device.
/// @param cellCount Entries in @p cells.
cudaError_t launchActuatorLineSpread(DeviceLatticeView fresh, AlGeometry geo, float angle,
                                     const AlPoint* pts, const float2* force, float scale,
                                     const long long* cells, int cellCount,
                                     cudaStream_t stream);

} // namespace lib
} // namespace foilcfd
