// D3Q19 lattice constants (FROZEN ordering), cell flags, device field views,
// and the host-callable launch wrappers for every solver kernel: init,
// fused stream-collide (TRT + Smagorinsky), NaN watchdog, momentum-exchange
// force reduction, and the particle-advection entry point (plan section 4.1).
// FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <vector_types.h> // float4 for the particle-buffer declarations

#include "lbm_stretch.h" // StretchView (ISLBM stretched-mesh) for StepParams/launch

namespace foilcfd {

// ===========================================================================
// D3Q19 lattice — Krueger et al. ("The Lattice Boltzmann Method", Springer
// 2017, Table 3.5) ordering. THIS ORDERING IS FROZEN: VRAM and disk snapshots
// (snapshot.h) store raw f arrays indexed by these q values, so reordering
// silently corrupts every cached state. Never change it.
//
//   q  :  0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18
//   cx :  0  +1  -1   0   0   0   0  +1  -1  +1  -1   0   0  +1  -1  +1  -1   0   0
//   cy :  0   0   0  +1  -1   0   0  +1  -1   0   0  +1  -1  -1  +1   0   0  +1  -1
//   cz :  0   0   0   0   0  +1  -1   0   0  +1  -1  +1  -1   0   0  -1  +1  -1  +1
//   w  : 1/3, 1/18 x6 (q=1..6), 1/36 x12 (q=7..18)
//
// Opposite pairs (needed for bounce-back and TRT symmetric/antisymmetric
// decomposition): (1,2) (3,4) (5,6) (7,8) (9,10) (11,12) (13,14) (15,16) (17,18).
// ===========================================================================

/// Number of discrete velocities in the D3Q19 lattice.
inline constexpr int kQ = 19;

/// Lattice velocity x-components, indexed by q (frozen Krueger ordering).
inline constexpr int kCx[kQ] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
/// Lattice velocity y-components, indexed by q.
inline constexpr int kCy[kQ] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
/// Lattice velocity z-components, indexed by q.
inline constexpr int kCz[kQ] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};

/// Index of the opposite direction for each q: kCx[kOpp[q]] == -kCx[q], etc.
/// Note the pair layout: opposites are consecutive (1,2)(3,4)...(17,18), which
/// the TRT collision exploits to walk pairs as (a, a+1) for odd a.
inline constexpr int kOpp[kQ] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};

/// Index of the y-mirrored direction for each q: (cx, -cy, cz). Used by the
/// free-slip top/bottom boundary: a population arriving at cell C with
/// velocity c_q after specular reflection off a y-normal wall must have left
/// cell (x - cx, y, z - cz) travelling with the mirrored direction — the y
/// half-steps before/after the bounce cancel, so only the tangential (x,z)
/// displacement survives. Derived from the frozen table above; verify any
/// edit against kCx/kCy/kCz by hand.
inline constexpr int kMirY[kQ] = {0, 1, 2, 4, 3, 5, 6, 13, 14, 9, 10, 18, 17, 7, 8, 15, 16, 12, 11};

/// Index of the z-mirrored direction for each q: (cx, cy, -cz). Used by the
/// free-slip z side walls in STL mode (plan 7.4: spanwise-periodic BC may be
/// physically wrong for a full 3D object, so the import modal can switch the
/// z faces to specular walls). Same derivation as kMirY with the roles of y
/// and z swapped: the reflected population left cell (x - cx, y - cy, z) with
/// the mirrored direction — the z half-steps around the bounce cancel.
/// Derived from the frozen table above; verify any edit against kCx/kCy/kCz.
inline constexpr int kMirZ[kQ] = {0, 1, 2, 3, 4, 6, 5, 7, 8, 15, 16, 17, 18, 13, 14, 9, 10, 11, 12};

/// Quadrature weights, indexed by q.
inline constexpr float kW[kQ] = {
    1.0f / 3.0f,
    1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f};

/// Lattice speed of sound squared: cs^2 = 1/3 for D3Q19.
inline constexpr float kCs2 = 1.0f / 3.0f;

/// Hard validity bound on the LOCAL lattice velocity inside the collision
/// (distinct from units.h kMaxULat, which caps the INLET speed): the
/// second-order equilibrium expansion degrades rapidly past ~0.3 and a cell
/// that overshoots it at the tau clamp runs away to NaN within a few steps.
/// The fused kernel rescales any over-speed cell's velocity onto this bound
/// before forming the equilibrium — a standard LBM stabilization that never
/// engages in healthy flow (|u| ~ 0.1).
inline constexpr float kMaxSimSpeed = 0.30f;

// ===========================================================================
// Population storage type + accessors (plan section 11, Lehmann PRE 106
// 015308): the solver is memory-bandwidth bound, so FP16 *storage* with FP32
// *compute* is the single biggest future win (~2x). Every kernel goes through
// load_f()/store_f(); switching to half precision later is this typedef plus
// conversion code in the two accessors — no kernel rewrites.
// ===========================================================================

/// Storage type of one f population in device memory. FP32 today; the FP16
/// upgrade swaps this to __half (or a custom posit-style 16-bit pack) and
/// adjusts only load_f/store_f below.
using FPop = float;

#if defined(__CUDACC__)
/// @brief Load one population from storage, widened to FP32 for compute.
__device__ __forceinline__ float load_f(const FPop* __restrict__ f, long long idx) {
    return f[idx]; // FP32 storage: identity. FP16 later: __half2float(f[idx]).
}

/// @brief Store one FP32 compute value back to population storage.
__device__ __forceinline__ void store_f(FPop* __restrict__ f, long long idx, float v) {
    f[idx] = v; // FP32 storage: identity. FP16 later: __float2half_rn(v).
}
#endif // __CUDACC__

// ===========================================================================
// Cell flags (plan section 4.1). uint8 per cell; boundaries are handled by
// flag lookup on the *neighbor* during the pull, never per-q branching.
// ===========================================================================

/// @brief Per-cell type flag. Values are stored in snapshots' flag-hash
/// computation, so the numeric assignments are frozen alongside the lattice.
enum class CellFlag : std::uint8_t {
    Fluid      = 0, ///< Ordinary bulk cell: full stream + collide.
    Solid      = 1, ///< Inside foil/VG/STL: half-way bounce-back target.
    Inlet      = 2, ///< x=0 plane: equilibrium Dirichlet at u_in.
    Outlet     = 3, ///< x=nx-1 plane: zero-gradient copy from neighbor column.
    SlipTop    = 4, ///< y=ny-1 plane: free-slip (specular reflection).
    SlipBottom = 5, ///< y=0 plane: free-slip (specular reflection).
    SlipFront  = 6, ///< z=0 plane: free-slip wall (STL mode, plan 7.4).
    SlipBack   = 7, ///< z=nz-1 plane: free-slip wall (STL mode, plan 7.4).
    Interface  = 8, ///< Fine-level coupling shell (plan M-refine): written by
                    ///< the coarse-to-fine fill before every fine step. The
                    ///< fused kernel treats it like Solid/slip markers (no
                    ///< collide, no write — the existing else branch), while
                    ///< fluid neighbors PULL from it through the normal path,
                    ///< which is exactly the interface contract. Only ever
                    ///< present in fine-level flag fields.
};

// ===========================================================================
// Grid geometry and device-memory views. Views are POD structs of raw device
// pointers — cheap to pass by value into kernels, no ownership semantics.
// ===========================================================================

/// @brief Domain dimensions in cells. Linear cell index = x + nx*(y + ny*z)
/// (x fastest — matches the SoA coalescing requirement of plan section 11).
struct GridDims {
    int nx = 0;
    int ny = 0;
    int nz = 0;

    /// @brief Total cell count as 64-bit (default grid is 23.6M cells; any
    /// intermediate q*ncells index overflows 32-bit).
    long long cellCount() const {
        return static_cast<long long>(nx) * static_cast<long long>(ny)
             * static_cast<long long>(nz);
    }

    /// @brief Cell count INCLUDING the two spanwise ghost planes (see the
    /// padded-layout note on DeviceLatticeView). f and flag buffers are sized
    /// by this; macroscopic buffers stay at cellCount().
    long long paddedCellCount() const {
        return static_cast<long long>(nx) * static_cast<long long>(ny)
             * (static_cast<long long>(nz) + 2);
    }
};

/// @brief Read-only device view of the macroscopic velocity field, consumed
/// by the particle-advection and slice-rendering kernels. Components are
/// separate planar arrays (SoA) of cellCount() floats in lattice units.
struct DeviceVelocityField {
    const float* u = nullptr; ///< x-velocity per cell (lattice units).
    const float* v = nullptr; ///< y-velocity per cell.
    const float* w = nullptr; ///< z-velocity per cell.
    GridDims     dims;        ///< Grid the pointers are sized for.
};

/// @brief Mutable device view of the full solver state for one buffer of the
/// ping-pong pair. f is SoA: f[q*ncellsPad + paddedCell], cell fastest
/// (plan section 11).
///
/// PADDED SPANWISE LAYOUT (plan 11: "padded ghosts in z are simplest"): the
/// f and flag buffers carry one extra nx*ny ghost plane at EACH z end, so the
/// pull never wraps an index in the hot loop:
///
///   padded index(x, y, z) = x + nx*(y + ny*(z+1)),   z in [-1, nz]
///   buffer length         = dims.paddedCellCount()   (per q for f)
///
/// Ghost plane z=-1 mirrors real plane z=nz-1 and ghost z=nz mirrors real
/// z=0 (periodic span). The solver refreshes the destination buffer's ghost
/// planes after every stream-collide launch (launchRefreshGhostZ); flag
/// ghosts refresh once per flag upload. The real-domain region of a padded
/// buffer is contiguous and starts nx*ny elements in, which is how
/// LBMSolver::deviceFlags() hands external consumers an unpadded-indexable
/// pointer without a second copy of the flag field.
struct DeviceLatticeView {
    FPop*               f     = nullptr; ///< kQ * paddedCellCount() populations (padded base).
    const std::uint8_t* flags = nullptr; ///< paddedCellCount() CellFlag bytes (padded base).
    GridDims            dims;            ///< REAL grid dims (excluding ghosts).
};

/// @brief Read-only device view of the wall-velocity field the Ladd term of
/// the bounce-back links reads, as IEEE half bits per UNPADDED cell (planar
/// SoA, cellCount() entries each). Two kinds of cell share the one array:
///   - a FLUID cell holds the wall model's slip (the iMEM wall function,
///     lbm_wallmodel.cuh): the fictitious tangential velocity every
///     bounce-back link of that cell carries on top of the wall's own;
///   - a SOLID cell holds the wall's OWN velocity (a moving ground, a rotor,
///     a wheel: the headless library's wallVelocityKernel writes it).
/// A link from fluid cell x to solid cell s therefore carries
/// u_w = field[s] + field[x]: each link takes the velocity of the wall it
/// actually touches. One velocity per fluid cell (the mean over its links)
/// was the earlier contract, and it is wrong wherever one cell borders two
/// walls that move differently: a static body one cell above a moving
/// ground got half the ground's speed on its own links, and the Ladd term
/// then pumps mass into or out of the cell at every corner where the links
/// of the static wall are not symmetric about the motion (the 15x drag lift
/// of a car's chassis plate over its road, FoilCFD lowre-fix). Zero bits
/// everywhere else, so with no wall model and nothing moving the term
/// vanishes identically. Stored as raw uint16 so host TUs including this
/// header never need cuda_fp16.h; device code reinterprets via
/// __ushort_as_half.
struct WallSlipView {
    const std::uint16_t* uwx = nullptr; ///< Slip x-velocity (half bits).
    const std::uint16_t* uwy = nullptr; ///< Slip y-velocity (half bits).
    const std::uint16_t* uwz = nullptr; ///< Slip z-velocity (half bits).

    /// @brief True when the wall model supplies a field this step.
    bool active() const { return uwx != nullptr && uwy != nullptr && uwz != nullptr; }
};

/// @brief Read-only device view of the interpolated-bounce-back (q-LIBB) link
/// field: per UNPADDED cell and per direction q (1..18), the analytic cut
/// fraction of the vane side face, quantized into a uint8 (planar layout,
/// cellCount()*kQ entries). 0 = no q-link on that link (the kernel keeps plain
/// half-way bounce-back); a stored byte b in [1,255] decodes to
/// q = b/255 in (0,1], and the top bit of a SEPARATE per-cell ffMask records
/// whether the second fluid node exists (the q<1/2 two-node branch is usable).
/// Allocated only on levels that carry RESOLVED vanes (the fine / nested patch),
/// where the per-direction field is cheap; never on the bulk coarse grid.
struct QLinkView {
    const std::uint8_t*  qFrac   = nullptr; ///< [cell*kQ + q] cut fraction byte.
    const std::uint32_t* ffMask  = nullptr; ///< [cell] bit q: x_ff fluid (q<1/2 ok).

    /// @brief True when a q-LIBB field is supplied this step.
    bool active() const { return qFrac != nullptr && ffMask != nullptr; }
};

// ===========================================================================
// Per-step kernel parameters, grouped so the launch wrappers stay stable as
// the collision model gains terms.
// ===========================================================================

/// @brief Collision/boundary parameters for one fused stream-collide step.
struct StepParams {
    float tau         = 0.6f;   ///< Relaxation time this step (startup ramp varies it).
    float magicLambda = 3.0f / 16.0f; ///< TRT magic parameter (units.h kTRTMagicLambda).
    float smagorinskyCs = 0.1733f; ///< LES constant (Smagorinsky-Lilly value;
                                   ///< see units.h kSmagorinskyCs); 0 disables
                                   ///< the eddy-viscosity term.
    float uInlet      = 0.08f;  ///< Inlet x-velocity in lattice units (u_lat).
    /// Inlet z-velocity in lattice units: a yawed inflow (the inflow turned
    /// about the tunnel's up, +y). 0, the default and the app's setting,
    /// leaves the inlet exactly the plain (uInlet, 0, 0) Dirichlet.
    float wInlet      = 0.0f;
    bool  writeMacro  = true;   ///< Store rho/u/v/w this step (only when rendering needs it).
    /// ISLBM startup-ramp multiplier on the per-cell viscosity (tau-1/2): the
    /// stretched-mesh tau lives in a per-cell field (StretchView::tauField), so
    /// the ramp can't ride the scalar `tau` above — it rides this instead. 1.0
    /// (no ramp) for the uniform/cascade modes, which ramp via `tau` directly.
    float tauRampMul  = 1.0f;
    /// Outlet density anchor. 0 (the default, the app's setting) keeps the
    /// plain zero-gradient outlet: it copies the upstream column and so has no
    /// pressure reference, and the interior density settles wherever the
    /// startup transient left it (with the equilibrium inlet, a level above
    /// 1 lowers the delivered inflow speed by the same factor). A value > 0
    /// shifts the copied populations by feq(outletRho - rho, u): density
    /// pinned to outletRho, velocity and the non-equilibrium part unchanged
    /// (a pressure outlet; the headless library sets 1).
    float outletRho   = 0.0f;
    /// Cap on the TRT odd relaxation time tau-. 0 (the default, the app's
    /// setting) keeps the magic parameter as given. A value > 1/2 lowers
    /// Lambda to (tau - 1/2)(oddTauMax - 1/2) whenever the fixed Lambda would
    /// put tau- above it: near tau = 1/2 the fixed Lambda leaves the odd
    /// modes almost undamped and a moving wall's Ladd term feeds them (the
    /// headless library sets 1, measured in its foilcfd.h).
    float oddTauMax   = 0.0f;
    /// Ladd's moving-wall term with the wall cell's own density instead of 1
    /// (false, the app's setting, keeps rho_w = 1). Off rho = 1 the plain
    /// form gives or takes momentum a uniform flow over a matched wall
    /// should not see; the headless library turns it on.
    bool  wallDensityLocal = false;
    /// One-cell gaps, cells with a solid on both sides of an axis (false, the
    /// app's setting, leaves them alone; the headless library turns it on).
    /// Such a cell bounces every population along that axis straight back,
    /// so its momentum along the axis reverses each step and no collision
    /// damps it; near tau 1/2 a moving wall's Ladd term pumps that mode up to
    /// the velocity limiter. With this on, the step sets the cell's momentum
    /// along the axis to the mean of its two walls' (the only value both
    /// walls allow), moving it between the two axis populations so mass,
    /// the other components and every second moment are kept.
    bool  gapWalls = false;
    /// The wall-model slip's Ladd terms add no mass (false, the app's
    /// setting; the headless library turns it on). Where a cell's solid links
    /// are not symmetric about its tangent (corners, grooves, edges) one slip
    /// for all of them adds 6 sum w_q rho_w (c_q . u_slip) of mass a step;
    /// with this on, the rest population takes it back, so the slip moves
    /// momentum only. Flat walls are unchanged (the sum is zero there).
    bool  slipMassNeutral = false;
};

/// @brief Result slot of the momentum-exchange force reduction: total lattice
/// force on all SOLID-adjacent links, accumulated on device, read back by host.
struct DeviceForceAccumulator {
    float* d_force = nullptr; ///< Device buffer of 3 floats: Fx, Fy, Fz (lattice units).
};

// ===========================================================================
// Host-callable launch wrappers (implemented in lbm_core.cu / particles.cu).
// All take an explicit stream; the app runs a single CUDA stream (plan 9.3).
// Every wrapper returns the cudaGetLastError() of its launch so the solver
// can surface failures without sprinkling error checks in the hot loop.
// ===========================================================================

/// @brief Initialize a lattice buffer to equilibrium at uniform inflow
/// (rho = 1, u = (uInlet, 0, 0)); SOLID cells get zero-velocity equilibrium.
/// Used for cold starts and for the compact-snapshot equilibrium re-init.
/// @param lattice Destination buffer view (written in full).
/// @param uInlet  Lattice inflow speed.
/// @param stream  CUDA stream to launch on.
cudaError_t launchInitEquilibrium(DeviceLatticeView lattice, float uInlet,
                                  cudaStream_t stream);

/// @brief Add the spanwise "speck" perturbation to a freshly-initialized
/// field: a tiny deterministic z-dependent velocity ripple that breaks the
/// quasi-2D coherence a uniform init would otherwise lock in (the spanwise-
/// periodic domain has no other symmetry-breaking source).
/// @param lattice   Buffer to perturb in place (post-init, pre-run).
/// @param amplitude Perturbation amplitude in lattice velocity units
///                  (typically 1e-3 * u_lat).
/// @param seed      Deterministic seed so reruns are reproducible.
cudaError_t launchSpanwisePerturbation(DeviceLatticeView lattice, float amplitude,
                                       unsigned int seed, cudaStream_t stream);

/// @brief Virtual transition strip (boundary-layer trip): inject localized
/// turbulent velocity fluctuations into the fluid cells flagged by @p trip,
/// EVERY step, to force laminar->turbulent transition the way a wind-tunnel
/// zig-zag tape or trip wire does. The wall model alone cannot sustain
/// turbulence on a smooth surface at low cell-Reynolds (the wall-model audit's
/// known limitation); seeding 3D disturbances in a thin near-leading-edge band
/// trips the boundary layer so the downstream flow develops the turbulent
/// profile the wall function assumes (Schmidt & Breuer 2017 source-term trip;
/// Schlatter & Orlu 2012 random near-wall forcing).
///
/// Mechanism mirrors the spanwise speck (df_q = 3 w_q c_q . u'), but here the
/// fluctuation u' is a per-cell, per-step time-varying field: a cheap hashed
/// pseudo-random direction modulated by spanwise modes, scaled to @p intensity
/// (a fraction of u_lat). Trip cells stay CellFlag::Fluid (they collide+stream
/// normally) — the trip is an additive volume forcing, not a boundary, so the
/// hot kernel is untouched and non-trip runs pay nothing.
/// @param lattice   Buffer to force in place (the post-collision src each step).
/// @param trip      Per-cell trip mask (UNPADDED, ncells bytes; nonzero = trip),
///                  or an inactive view to no-op.
/// @param intensity Fluctuation amplitude in lattice velocity units (~0.05 u_lat
///                  typical; tune vs the resulting boundary-layer state).
/// @param step      Step counter — advances the time-varying fluctuation so the
///                  forcing is broadband, not a frozen pattern.
/// @param seed      Deterministic base seed (reproducible runs).
cudaError_t launchTransitionTrip(DeviceLatticeView lattice,
                                 const std::uint8_t* trip, float intensity,
                                 long long step, unsigned int seed,
                                 cudaStream_t stream);

/// @brief One fused pull-scheme step: read neighbor post-collision values,
/// compute rho/u, TRT collide with Smagorinsky eddy viscosity, write to dst.
/// Boundary handling is branchless via neighbor-flag lookup (plan 4.1/4.2).
/// @param src       Source buffer (read).
/// @param dst       Destination buffer (written); same dims/flags as src.
/// @param params    Relaxation/boundary parameters for this step.
/// @param macroRho  Optional device array (cellCount floats) for density; may
///                  be nullptr when params.writeMacro is false.
/// @param macroU    Optional x-velocity output, as macroRho.
/// @param macroV    Optional y-velocity output.
/// @param macroW    Optional z-velocity output.
/// @param slip      Wall-model slip field (iMEM wall function). Default
///                  (inactive) view selects the plain bounce-back kernel
///                  instantiation — bit-identical to the pre-wall-model path.
/// @param qlink     Interpolated-bounce-back (q-LIBB) link field. Default
///                  (inactive) keeps plain half-way bounce-back everywhere.
cudaError_t launchStreamCollide(DeviceLatticeView src, DeviceLatticeView dst,
                                const StepParams& params,
                                float* macroRho, float* macroU, float* macroV,
                                float* macroW, cudaStream_t stream,
                                WallSlipView slip = WallSlipView{},
                                QLinkView qlink = QLinkView{},
                                StretchView stretch = StretchView{});

/// @brief NaN watchdog (plan 4.5): checks a strided sample of cells (~1/4093,
/// prime stride so the sample set cannot alias onto boundary columns of
/// power-of-two grids) in the given buffer and sets *d_nanFlag to nonzero if
/// any sampled f is NaN/Inf. Host polls the flag every ~200 steps and pauses
/// the sim on trip.
/// @param lattice      Buffer to sample.
/// @param d_nanFlag    Device int (single value); caller zeroes it beforehand.
/// @param sampleOffset Per-launch rotation of the sampled residue class
///                     (reduced mod the stride internally); pass something
///                     derived from the step counter so successive checks
///                     sweep different cells.
/// @param flagBase     Added to the written verdict (base+1 = NaN/Inf,
///                     base+2 = velocity runaway). The refinement path passes
///                     2 for the fine buffer so a trip identifies its GRID
///                     (1/2 = coarse, 3/4 = fine) — racing writers between
///                     the two launches stay benign (any verdict pauses).
cudaError_t launchNaNWatchdog(DeviceLatticeView lattice, int* d_nanFlag,
                              long long sampleOffset, cudaStream_t stream,
                              int flagBase = 0);

/// @brief Fill a device float array with a constant value. Exists because
/// cudaMemset splats bytes only: the macroscopic density must be primed to
/// the LBM rest value 1.0 before the first step so pre-step renders and
/// snapshot captures see a physical field (rho = 0 would equilibrate to an
/// all-zero population set and divide by zero on the next collide).
/// @param d_dst Device float array.
/// @param count Number of floats to write.
/// @param value Fill value.
cudaError_t launchFillFloat(float* d_dst, long long count, float value,
                            cudaStream_t stream);

/// @brief Momentum-exchange force reduction (plan 4.4): for every fluid cell
/// with a SOLID neighbor, accumulate f_q + f_qbar momentum transfer across
/// the link into acc.d_force (3 floats, zeroed by the wrapper before launch).
/// Block-level reduction + atomics — fine at this scale.
/// @param lattice Post-collision buffer to read populations from.
/// @param acc     Device accumulator receiving (Fx, Fy, Fz) in lattice units.
/// @param slip    Wall-model slip field. When active, each solid link's
///                exchange becomes c_q*(2 f_q - 6 w_q (c_q . u_w)) — the
///                moving-wall bounce-back returns less momentum, and skipping
///                this correction here would erase the modeled wall stress
///                from Cd while the flow field still feels it.
cudaError_t launchForceReduction(DeviceLatticeView lattice,
                                 DeviceForceAccumulator acc, cudaStream_t stream,
                                 WallSlipView slip = WallSlipView{});

/// @brief Total-mass diagnostic reduction (graded-refinement health monitor,
/// 2026-06-16): sum the zeroth moment (sum_q f_q == rho) over every FLUID cell,
/// alongside the fluid-cell count, into a 2-float device accumulator. The host
/// folds successive samples into a slow mass-drift readout: with exact integer
/// streaming total fluid mass is conserved to round-off, so any sustained drift
/// is an early fingerprint of an interface/coupling instability — it shows up
/// here BEFORE the strided NaN watchdog (which only samples ~1/4093 cells every
/// ~200 steps) catches the eventual blow-up. DIAGNOSTIC ONLY: nothing rescales
/// the field from this number. A global rescale would smear a spatially
/// structured near-wall leak uniformly across the domain and bias the
/// force/pressure integration the project's Cl/Cd depend on, so the reduction
/// reports and the human (or the seam planner) acts — it never silently
/// corrects. Same block-reduction + atomic structure as the force reduction.
/// @param lattice Post-collision buffer to read populations from.
/// @param d_out   Device 2-float accumulator, zeroed by the wrapper before
///                launch: d_out[0] = sum of rho over fluid cells,
///                d_out[1] = fluid-cell count (as a float; exact to 2^24 cells,
///                far above any single-level grid, and only used as a divisor
///                for the displayed mean so sub-ULP count error is irrelevant).
cudaError_t launchMassReduction(DeviceLatticeView lattice, float* d_out,
                                cudaStream_t stream);

/// @brief Refresh the two spanwise ghost planes of a padded f buffer (all kQ
/// population slices): ghost z=-1 <- real z=nz-1, ghost z=nz <- real z=0.
/// Must run after every kernel that rewrites the buffer (stream-collide, init
/// variants run over the padded domain with z-periodic formulas and do NOT
/// need it — see lbm_core.cu notes).
/// @param f    Padded f buffer base (kQ * paddedCellCount() values).
/// @param dims Real grid dimensions.
cudaError_t launchRefreshGhostZ(FPop* f, GridDims dims, cudaStream_t stream);

/// @brief Refresh the two spanwise ghost planes of the padded flag buffer.
/// Runs once per flag upload (flags are static between geometry edits).
/// @param flags Padded flag buffer base (paddedCellCount() bytes).
cudaError_t launchRefreshGhostZFlags(std::uint8_t* flags, GridDims dims,
                                     cudaStream_t stream);

/// @brief Set f = equilibrium(rho, u) from UNPADDED macroscopic device arrays
/// (the compact-snapshot restore path, plan section 8): every padded cell gets
/// the equilibrium of its (z-wrapped) macroscopic sample; SOLID cells get the
/// rest state. Smagorinsky state needs no re-init — the eddy term rebuilds
/// from non-equilibrium populations within one step.
/// @param lattice Destination buffer view (written in full, ghosts included).
/// @param rho     Device density array, cellCount() floats (unpadded).
/// @param u       Device x-velocity, as rho.
/// @param v       Device y-velocity.
/// @param w       Device z-velocity.
cudaError_t launchInitFromMacroscopic(DeviceLatticeView lattice,
                                      const float* rho, const float* u,
                                      const float* v, const float* w,
                                      cudaStream_t stream);

/// @brief Warm-restart flag-edit fixup (plan section 8 VG-edit flow), applied
/// AFTER the new flags are uploaded and their ghosts refreshed: cells that
/// just became SOLID get all populations zeroed; cells that just became FLUID
/// get the equilibrium of the averaged (rho, u) of their still-fluid
/// neighbors (falling back to rest equilibrium when fully enclosed). Both
/// ping-pong buffers are patched so the next pull is sane regardless of
/// parity. Caller refreshes f ghosts afterwards (edits may touch z edges).
/// @param lattice    Current source buffer view with the NEW flags.
/// @param fOther     The other ping-pong buffer (padded base), patched too.
/// @param d_editMask Device byte per UNPADDED cell: 0 = unchanged,
///                   1 = newly solid, 2 = newly fluid.
cudaError_t launchApplyFlagEdits(DeviceLatticeView lattice, FPop* fOther,
                                 const std::uint8_t* d_editMask,
                                 cudaStream_t stream);

/// @brief Device-side flag diff for MOVING geometry (a rotor re-voxelized at
/// its new angle every few steps, foilcfd.h): compares the live PADDED flag
/// field against a new UNPADDED one and writes the launchApplyFlagEdits mask
/// (0 = unchanged, 1 = newly solid, 2 = newly fluid), counting the edited
/// cells into *d_editCount. The host diff in LBMSolver::applyEditedFlags does
/// the same job for interactive VG edits; this one keeps a per-few-steps
/// geometry update off the PCIe bus entirely.
/// @param oldFlagsPadded Live padded flag buffer (paddedCellCount() bytes).
/// @param newFlags       New unpadded flag field (cellCount() bytes, device).
/// @param d_editMask     Output mask, cellCount() bytes (device).
/// @param d_editCount    Device int, zeroed by the wrapper, receives the count.
/// @param dims           Real grid dimensions.
cudaError_t launchBuildFlagEditMask(const std::uint8_t* oldFlagsPadded,
                                    const std::uint8_t* newFlags,
                                    std::uint8_t* d_editMask, int* d_editCount,
                                    GridDims dims, cudaStream_t stream);

/// @brief Particle advection entry point (plan 9.1): RK2-advect `count`
/// particles through the trilinearly-sampled velocity field, handle inlet
/// respawn / solid-entry respawn / age fade. Position buffer is the CUDA-
/// mapped GL VBO; layout and the kernel itself live in render/particles.cuh —
/// this declaration exists so the solver module can drive advection without
/// including GL headers.
/// @param positions   Mapped GL buffer: float4 per particle (xyz = lattice-
///                    space position, w = normalized age in [0,1]).
/// @param count       Number of particles.
/// @param vel         Velocity field view to sample.
/// @param flags       Cell flags (for solid-entry respawn detection).
/// @param dtSteps     Advection time in lattice steps (sim steps this frame).
/// @param seed        Per-frame RNG seed for respawn jitter.
cudaError_t launchAdvectParticles(float4* positions, int count,
                                  DeviceVelocityField vel,
                                  const std::uint8_t* flags,
                                  float dtSteps, unsigned int seed,
                                  cudaStream_t stream);

} // namespace foilcfd
