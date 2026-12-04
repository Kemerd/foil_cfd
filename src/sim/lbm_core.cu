// D3Q19 kernel implementations: init, fused TRT-Smagorinsky stream-collide
// (pull scheme, branchless boundaries), spanwise speck perturbation, NaN
// watchdog, momentum-exchange force reduction, ghost-plane refresh, and the
// warm-restart helpers (equilibrium-from-macroscopic, flag-edit fixup).
// FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE

#include "lbm_core.cuh"
#include "lbm_stretch.h" // ISLBM stretched-mesh view + tunables

#include <cmath>
#include <type_traits> // std::true_type/false_type tags for the 2x2 dispatch
#include <cuda_fp16.h> // half-bit decode of the wall-model slip field

namespace foilcfd {

namespace {

// ===========================================================================
// Device copies of the frozen lattice constants. Host constexpr arrays are
// not visible to device code, so they are duplicated into __constant__ memory
// — values MUST match lbm_core.cuh exactly (snapshots depend on the order).
// ===========================================================================

__constant__ int   d_cx[kQ] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
__constant__ int   d_cy[kQ] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
__constant__ int   d_cz[kQ] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
__constant__ int   d_opp[kQ]  = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};
__constant__ int   d_mirY[kQ] = {0, 1, 2, 4, 3, 5, 6, 13, 14, 9, 10, 18, 17, 7, 8, 15, 16, 12, 11};
__constant__ int   d_mirZ[kQ] = {0, 1, 2, 3, 4, 6, 5, 7, 8, 15, 16, 17, 18, 13, 14, 9, 10, 11, 12};
__constant__ float d_w[kQ] = {
    1.0f / 3.0f,
    1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f};

/// One thread block per 256 cells everywhere: the fused kernel is bandwidth
/// bound, so block size only needs to keep the SMs occupied (plan 4.1).
constexpr int kBlock = 256;

/// Raw flag byte values, named once so kernels stay readable without the
/// scoped-enum casts (numeric values frozen alongside CellFlag).
constexpr std::uint8_t kFlagFluid  = 0;
constexpr std::uint8_t kFlagSolid  = 1;
constexpr std::uint8_t kFlagInlet  = 2;
constexpr std::uint8_t kFlagOutlet = 3;
constexpr std::uint8_t kFlagSlipT  = 4;
constexpr std::uint8_t kFlagSlipB  = 5;
constexpr std::uint8_t kFlagSlipF  = 6; // z=0 free-slip wall (STL mode)
constexpr std::uint8_t kFlagSlipK  = 7; // z=nz-1 free-slip wall (STL mode)

// ===========================================================================
// Index helpers. Layout contract (lbm_core.cuh): real cell (x,y,z) lives at
// padded index x + nx*(y + ny*(z+1)); ghost planes sit at z=-1 and z=nz.
// Per-q population: q * ncellsPad + paddedCell.
// ===========================================================================

/// @brief Padded linear index of lattice site (x, y, z) with z in [-1, nz].
__device__ __forceinline__ long long pIdx(int x, int y, int z, int nx,
                                          long long nxny) {
    return static_cast<long long>(x) + static_cast<long long>(nx) * y
         + nxny * (z + 1);
}

/**
 * @brief Unpadded index of the cell a padded index names, the z ghost planes
 *        folded back onto the real planes they mirror (periodic span).
 *
 * The wall-velocity field (WallSlipView) is indexed by unpadded cell, while
 * a pull or a force link addresses its neighbour through the padded buffer.
 * A ghost plane only ever holds a copy of the opposite real plane, so the
 * wall that link touches is that real plane's cell.
 * @param pn     Padded index, z in [-1, nz].
 * @param nxny   Cells per z plane.
 * @param ncells Real cell count (nx * ny * nz).
 */
__device__ __forceinline__ long long unpadWrapped(long long pn, long long nxny,
                                                  long long ncells) {
    long long n = pn - nxny;
    if (n < 0) n += ncells;            // ghost z = -1 mirrors z = nz - 1
    else if (n >= ncells) n -= ncells; // ghost z = nz mirrors z = 0
    return n;
}

/// @brief D3Q19 equilibrium for all 19 directions at (rho, u). Second-order
/// expansion: feq_q = w_q rho (1 + 3 c.u + 4.5 (c.u)^2 - 1.5 u.u), cs^2=1/3.
__device__ __forceinline__ void equilibrium19(float rho, float ux, float uy,
                                              float uz, float feq[kQ]) {
    const float usq = 1.5f * (ux * ux + uy * uy + uz * uz);
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float cu = 3.0f * (d_cx[q] * ux + d_cy[q] * uy + d_cz[q] * uz);
        feq[q] = d_w[q] * rho * (1.0f + cu + 0.5f * cu * cu - usq);
    }
}

/// @brief Latt-Chopard regularization of a non-equilibrium population set: project
/// fneq onto the second-order Hermite (stress) subspace, discarding the non-
/// hydrodynamic ghost moments while preserving mass and momentum exactly
/// (Latt & Chopard 2006, Eq. 10). Used by the ISLBM bulk gather to clean the
/// interpolated fneq before rescaling it across the local dx gradient — the same
/// cure lbm_refine.cu applies at a refinement interface, here on the smooth mesh.
///   Pi_ab = sum_q c_qa c_qb fneq_q ; fneq_q = (w_q/2cs^4)(c_qa c_qb - cs^2 d_ab):Pi
__device__ __forceinline__ void regularizeFneqCore(float fneq[kQ]) {
    constexpr float kCs2     = 1.0f / 3.0f;
    constexpr float kRegNorm = 4.5f; // 1 / (2 cs^4)
    float pxx = 0.0f, pyy = 0.0f, pzz = 0.0f, pxy = 0.0f, pxz = 0.0f, pyz = 0.0f;
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float f = fneq[q];
        const float cx = static_cast<float>(d_cx[q]);
        const float cy = static_cast<float>(d_cy[q]);
        const float cz = static_cast<float>(d_cz[q]);
        pxx += cx * cx * f; pyy += cy * cy * f; pzz += cz * cz * f;
        pxy += cx * cy * f; pxz += cx * cz * f; pyz += cy * cz * f;
    }
    const float trace = kCs2 * (pxx + pyy + pzz);
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float cx = static_cast<float>(d_cx[q]);
        const float cy = static_cast<float>(d_cy[q]);
        const float cz = static_cast<float>(d_cz[q]);
        const float qPi = cx * cx * pxx + cy * cy * pyy + cz * cz * pzz
                        + 2.0f * (cx * cy * pxy + cx * cz * pxz + cy * cz * pyz)
                        - trace;
        fneq[q] = kRegNorm * d_w[q] * qPi;
    }
}

/// @brief Reconstruct one tap cell's 19 populations for the ISLBM gather,
/// rescaled to the home cell's relaxation time. Reads the tap's raw f, forms its
/// moments + equilibrium, splits off fneq, REGULARIZES it (drop ghost moments),
/// then rescales: fneq carries the viscous stress ~ tau·strain, and tau varies
/// per cell on the stretched mesh, so transferring it to the home cell needs the
/// Dupuis-Chopard factor (tauHome-1/2)/(tauTap-1/2) — the continuous-gradient
/// (m=1 between neighbours) form of the cascade's interface rescale. Without
/// this the gather blends incompatibly-scaled stresses and over-diffuses the
/// near-wall boundary layer (the airfoil lift-collapse bug). Writes @p out[kQ].
/// @param src       Source population buffer.
/// @param pTap      Padded index of the tap cell.
/// @param ncellsPad Per-q stride.
/// @param tapCell   UNPADDED tap index (into the tau field).
/// @param tauField  Per-cell tau (unpadded).
/// @param tauHomeVisc Home cell's (tau - 1/2).
/// @param out       Output: feq + rescaled, regularized fneq for all 19 q.
__device__ __forceinline__ void islbmReconstructTap(
    const FPop* __restrict__ src, long long pTap, long long ncellsPad,
    long long tapCell, const float* __restrict__ tauField, float tauHomeVisc,
    float out[kQ]) {
    float fr[kQ];
    float rho = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float f = load_f(src, static_cast<long long>(q) * ncellsPad + pTap);
        fr[q] = f;
        rho += f;
        jx += d_cx[q] * f; jy += d_cy[q] * f; jz += d_cz[q] * f;
    }
    rho = fmaxf(rho, 0.05f);
    const float inv = 1.0f / rho;
    float feq[kQ];
    equilibrium19(rho, jx * inv, jy * inv, jz * inv, feq);
    // Rescale the tap's viscous stress (fneq) to the home cell's tau: fneq ~
    // tau*strain, and tau varies per cell on the stretched mesh, so transferring
    // it needs the Dupuis-Chopard factor (tauHome-1/2)/(tauTap-1/2). NO Hermite
    // regularization here: that PROJECTS fneq (drops ghost moments), which on a
    // uniform mesh would alter every bulk cell's own populations every step (a
    // strong artificial filter — it broke the uniform-collapse invariant). When
    // tau is uniform s == 1 and this is the exact identity (feq + fneq = raw f),
    // so the gather still collapses to the integer pull. Regularization belongs
    // only at a steep-stretch SEAM, not in the smooth bulk (deferred — see
    // kStretchRegularizeRatio).
    const float tauTapVisc = fmaxf(tauField[tapCell] - 0.5f, 1e-6f);
    const float s = tauHomeVisc / tauTapVisc;
#pragma unroll
    for (int q = 0; q < kQ; ++q) out[q] = feq[q] + s * (fr[q] - feq[q]);
}

/// @brief Decompose an UNPADDED linear cell index into (x, y, z).
__device__ __forceinline__ void unpackCell(long long cell, int nx, long long nxny,
                                           int& x, int& y, int& z) {
    z = static_cast<int>(cell / nxny);
    const long long rem = cell - static_cast<long long>(z) * nxny;
    y = static_cast<int>(rem / nx);
    x = static_cast<int>(rem - static_cast<long long>(y) * nx);
}

/// @brief Decompose a PADDED linear index into (x, y, z) with z in [-1, nz].
__device__ __forceinline__ void unpackPadded(long long pcell, int nx, long long nxny,
                                             int& x, int& y, int& z) {
    const int zp = static_cast<int>(pcell / nxny);
    const long long rem = pcell - static_cast<long long>(zp) * nxny;
    y = static_cast<int>(rem / nx);
    x = static_cast<int>(rem - static_cast<long long>(y) * nx);
    z = zp - 1; // padded plane 0 is the low ghost (z = -1)
}

/// @brief ISLBM bulk predicate: true when cell (x,y,z) is far enough from every
/// non-fluid cell AND domain face that the interpolated-gather stencil (a 5x5
/// in-plane neighbourhood — Chebyshev radius kStretchCollarCells — plus the two
/// z-neighbour planes) reads ONLY Fluid. Bulk cells take the off-node gather;
/// everything within the collar keeps the exact integer flag-predicated pull,
/// where bounce-back / slip mirror / q-LIBB are well-defined. The home cell is
/// already known Fluid by the caller. z rides the ghost planes (flag ghosts are
/// valid post-refreshGhostZFlags), so no z-wrap arithmetic here.
__device__ __forceinline__ bool islbmIsBulk(const std::uint8_t* flags, int x,
                                            int y, int z, int nx, int ny,
                                            long long nxny) {
    const int m = kStretchCollarCells;
    if (x < m || x >= nx - m || y < m || y >= ny - m) return false;
#pragma unroll
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -m; dy <= m; ++dy)
            for (int dx = -m; dx <= m; ++dx)
                if (flags[pIdx(x + dx, y + dy, z + dz, nx, nxny)] != kFlagFluid)
                    return false;
    return true;
}

// ===========================================================================
// Init kernels. Both run over the PADDED domain with z-periodic formulas so
// the ghost planes come out consistent by construction (no refresh needed) —
// flag ghosts must already be valid (refreshed at flag upload).
// ===========================================================================

/// @brief Equilibrium init: rho = 1, u = (uInlet,0,0) everywhere except SOLID
/// cells, which get the rest state so bounce-back starts from a clean field.
__global__ void initEquilibriumKernel(FPop* __restrict__ f,
                                      const std::uint8_t* __restrict__ flags,
                                      long long ncellsPad, float uInlet) {
    const long long pcell =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pcell >= ncellsPad) return;

    // Solid cells hold quiescent equilibrium; everything else gets inflow.
    const bool solid = flags[pcell] == kFlagSolid;
    const float ux = solid ? 0.0f : uInlet;

    float feq[kQ];
    equilibrium19(1.0f, ux, 0.0f, 0.0f, feq);
#pragma unroll
    for (int q = 0; q < kQ; ++q)
        store_f(f, static_cast<long long>(q) * ncellsPad + pcell, feq[q]);
}

/// @brief Spanwise "speck" perturbation: quasi-2D LBM around an extruded foil
/// never breaks spanwise coherence on its own (the periodic span has no
/// symmetry-breaking source), so stall never develops 3D structure. Inject a
/// tiny deterministic z-velocity ripple — two incommensurate integer spanwise
/// modes, gently modulated along x — into every fluid cell of a fresh field.
///
/// The momentum is added linearly: df_q = 3 w_q c_z[q] w'. This shifts the
/// first velocity moment by exactly w' (sum w_q c_z^2 = cs^2 = 1/3) while
/// leaving density untouched (sum w_q c_z = 0). Integer mode counts keep the
/// field exactly z-periodic, so the ghost planes stay consistent.
__global__ void spanwisePerturbKernel(FPop* __restrict__ f,
                                      const std::uint8_t* __restrict__ flags,
                                      long long ncellsPad, long long nxny,
                                      int nx, int nz, float amplitude,
                                      float phase1, float phase2, float phaseX) {
    const long long pcell =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pcell >= ncellsPad) return;
    if (flags[pcell] != kFlagFluid) return; // only bulk cells; boundary cells
                                            // are rewritten every step anyway.
    int x, y, z;
    unpackPadded(pcell, nx, nxny, x, y, z);

    // Two spanwise modes (3 and 7 wavelengths across the span) so the
    // perturbation has no single dominant wavelength to lock onto; the slow
    // x modulation de-correlates chordwise stations. All angles are exactly
    // periodic in z, so the z=-1 ghost evaluates identical to z=nz-1.
    const float tz = 6.2831853f * (static_cast<float>(z) + 0.5f) / nz;
    const float tx = 6.2831853f * (static_cast<float>(x) + 0.5f) / nx;
    const float wz = amplitude
                   * (0.6f * __sinf(3.0f * tz + phase1)
                    + 0.4f * __sinf(7.0f * tz + phase2))
                   * (1.0f + 0.3f * __sinf(2.0f * tx + phaseX));

#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        if (d_cz[q] == 0) continue; // c_z = 0 directions carry no z momentum
        const long long idx = static_cast<long long>(q) * ncellsPad + pcell;
        store_f(f, idx, load_f(f, idx) + 3.0f * d_w[q] * d_cz[q] * wz);
    }
}

/// @brief Cheap per-cell hashed pseudo-random float in [-1,1] from three integer
/// seeds (cell, step, channel). A few integer mixes (xorshift-style) — enough
/// decorrelation for a broadband trip forcing without a real RNG in the kernel.
__device__ __forceinline__ float tripHash(unsigned int a, unsigned int b,
                                          unsigned int c) {
    unsigned int h = a * 0x9e3779b9u + b * 0x85ebca6bu + c * 0xc2b2ae35u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    // Map the 24 high bits to [-1,1).
    return static_cast<float>(h >> 8) * (1.0f / 8388608.0f) - 1.0f;
}

/// @brief Virtual transition strip: add a localized, time-varying 3D velocity
/// fluctuation to every flagged fluid cell each step (boundary-layer trip).
__global__ void transitionTripKernel(FPop* __restrict__ f,
                                     const std::uint8_t* __restrict__ flags,
                                     const std::uint8_t* __restrict__ trip,
                                     long long ncells, long long ncellsPad,
                                     long long nxny, int nx, int nz,
                                     float intensity, unsigned int stepSeed) {
    const long long cell =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cell >= ncells) return;
    if (trip[cell] == 0) return;            // only the trip band
    const long long pcell = cell + nxny;
    if (flags[pcell] != kFlagFluid) return; // never force solid/boundary markers

    int x, y, z;
    unpackCell(cell, nx, nxny, x, y, z);

    // Broadband 3D fluctuation: a hashed random direction (decorrelated per
    // cell and per step via stepSeed) modulated by an incommensurate spanwise
    // mode so the disturbance is genuinely 3D (the speck's trick) rather than a
    // single plane wave. u'_x is left near zero (the trip perturbs the cross-
    // stream/spanwise components that seed streamwise vortices, like a real
    // trip wire), while u'_y and u'_z carry the energy.
    const unsigned int cu = static_cast<unsigned int>(cell);
    const float tz = 6.2831853f * (static_cast<float>(z) + 0.5f) / nz;
    const float span = 0.6f * __sinf(5.0f * tz) + 0.4f * __sinf(11.0f * tz);
    const float upy = intensity * span * tripHash(cu, stepSeed, 1u);
    const float upz = intensity * span * tripHash(cu, stepSeed, 2u);
    const float upx = 0.25f * intensity * tripHash(cu, stepSeed, 3u);

    // Inject as momentum: df_q = 3 w_q (c_q . u'). Shifts the first velocity
    // moment by u' (sum w_q c_a c_b = cs^2 d_ab) without changing density
    // (sum w_q c_q = 0). Same additive form as the spanwise speck.
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float cqu = d_cx[q] * upx + d_cy[q] * upy + d_cz[q] * upz;
        if (cqu == 0.0f) continue;
        const long long idx = static_cast<long long>(q) * ncellsPad + pcell;
        store_f(f, idx, load_f(f, idx) + 3.0f * d_w[q] * cqu);
    }
}

/// @brief f = equilibrium(rho, u) from unpadded macroscopic arrays (compact
/// snapshot restore). Ghost cells sample the z-wrapped macroscopic cell so
/// the result is consistent without a separate ghost refresh.
__global__ void initFromMacroKernel(FPop* __restrict__ f,
                                    const std::uint8_t* __restrict__ flags,
                                    const float* __restrict__ rho,
                                    const float* __restrict__ u,
                                    const float* __restrict__ v,
                                    const float* __restrict__ w,
                                    long long ncellsPad, long long nxny,
                                    int nx, int nz) {
    const long long pcell =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pcell >= ncellsPad) return;
    int x, y, z;
    unpackPadded(pcell, nx, nxny, x, y, z);

    // z-wrap the macroscopic sample for the two ghost planes (periodic span).
    const int zw = (z < 0) ? (nz - 1) : ((z >= nz) ? 0 : z);
    const long long cell = static_cast<long long>(x)
                         + static_cast<long long>(nx) * y + nxny * zw;

    // Solid cells get the rest state; everything else re-equilibrates at the
    // stored macroscopic values. The short transient this causes (~1000
    // steps) is the documented cost of the compact variant (plan section 8).
    const bool solid = flags[pcell] == kFlagSolid;
    const float r  = solid ? 1.0f : rho[cell];
    const float ux = solid ? 0.0f : u[cell];
    const float uy = solid ? 0.0f : v[cell];
    const float uz = solid ? 0.0f : w[cell];

    float feq[kQ];
    equilibrium19(r, ux, uy, uz, feq);
#pragma unroll
    for (int q = 0; q < kQ; ++q)
        store_f(f, static_cast<long long>(q) * ncellsPad + pcell, feq[q]);
}

// ===========================================================================
// The fused stream-collide kernel (plan 4.1): ONE kernel per step, pull
// scheme. Each thread owns one REAL cell, reads its 19 upstream neighbors'
// post-collision values from src (boundary types resolved branchlessly per
// link by the NEIGHBOR's flag), computes rho/u, TRT-collides with the
// Smagorinsky eddy viscosity, and writes the post-collision state to dst at
// its own cell. dst ghost planes are refreshed by a separate tiny kernel.
// ===========================================================================

/// WM = true compiles in the iMEM slip-velocity wall correction on bounce-
/// back links (lbm_wallmodel.cuh); WM = false is the exact pre-wall-model
/// kernel — the if constexpr blocks vanish, so the plain path stays
/// bit-identical and pays nothing.
template <bool WM, bool QLIBB, bool ISLBM>
__global__ void streamCollideKernel(const FPop* __restrict__ src,
                                    FPop* __restrict__ dst,
                                    const std::uint8_t* __restrict__ flags,
                                    float* __restrict__ macroRho,
                                    float* __restrict__ macroU,
                                    float* __restrict__ macroV,
                                    float* __restrict__ macroW,
                                    long long ncells, long long ncellsPad,
                                    long long nxny, int nx,
                                    float tau0, float magicLambda,
                                    float wallLambda,
                                    float smagPrefactor, float uInlet,
                                    float wInlet,
                                    int writeMacro, WallSlipView slip,
                                    QLinkView qlink, StretchView stretch,
                                    float tauRampMul, float outletRho,
                                    int gapWalls, int slipMassNeutral,
                                    int wallRhoLocal) {
    const long long cell =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cell >= ncells) return;

    int x, y, z;
    unpackCell(cell, nx, nxny, x, y, z);
    // Real cell (x,y,z) sits exactly one ghost plane (nx*ny) into the padded
    // buffer: pIdx(x,y,z) = cell + nxny. Cheapest identity in the file —
    // and the most important one to get right.
    const long long pcell = cell + nxny;

    const std::uint8_t myFlag = flags[pcell];

    // ---- boundary-cell paths (small, warp-coherent populations) ----------
    if (myFlag != kFlagFluid) {
        if (myFlag == kFlagInlet) {
            // Equilibrium Dirichlet at u_in (plan 4.2). Rewritten every step
            // so downstream pulls always see the prescribed inflow.
            float feq[kQ];
            // A yawed inflow (wInlet != 0) adds the cross component in the
            // same equilibrium; wInlet = 0 is the plain inlet bit for bit.
            equilibrium19(1.0f, uInlet, 0.0f, wInlet, feq);
#pragma unroll
            for (int q = 0; q < kQ; ++q)
                store_f(dst, static_cast<long long>(q) * ncellsPad + pcell, feq[q]);
            if (writeMacro) {
                macroRho[cell] = 1.0f;
                macroU[cell] = uInlet; macroV[cell] = 0.0f; macroW[cell] = wInlet;
            }
        } else if (myFlag == kFlagOutlet) {
            // Zero-gradient outlet: copy the upstream column's populations
            // (one step stale — the standard pull-scheme convention; the
            // wake convects out cleanly). x-1 is always in range: outlet
            // cells live only at x = nx-1.
            float r = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
            if (outletRho > 0.0f) {
                // Pressure outlet (StepParams::outletRho): the copied set is
                // shifted by feq(outletRho - rho, u), linear in rho, so the
                // density lands on the anchor while u and fneq are kept.
                float fo[kQ];
#pragma unroll
                for (int q = 0; q < kQ; ++q) {
                    fo[q] = load_f(src, static_cast<long long>(q) * ncellsPad + pcell - 1);
                    r += fo[q];
                    jx += d_cx[q] * fo[q]; jy += d_cy[q] * fo[q]; jz += d_cz[q] * fo[q];
                }
                const float invR = 1.0f / fmaxf(r, 0.05f);
                const float ux = jx * invR, uy = jy * invR, uz = jz * invR;
                // Backflow: a zero-gradient copy has no information about
                // air coming IN through the outlet, so it hands the column
                // back whatever the cell upstream holds and the two feed each
                // other. When a lap ends with the car at rest the whole
                // tunnel decelerates, air flows back in along the floor, and
                // with the wall model's slip in that copied column the cells
                // by the outlet ran up to the velocity limiter within a
                // second. Inflow through the outlet is therefore given no
                // normal speed (the directional do-nothing condition: only
                // outflow is extrapolated), with the tangential part and the
                // non-equilibrium part kept. Ordinary outflow (ux >= 0) is
                // the shift it always was.
                const float uxOut = fmaxf(ux, 0.0f);
                float feqOld[kQ], feqNew[kQ];
                equilibrium19(r, ux, uy, uz, feqOld);
                equilibrium19(outletRho, uxOut, uy, uz, feqNew);
#pragma unroll
                for (int q = 0; q < kQ; ++q)
                    store_f(dst, static_cast<long long>(q) * ncellsPad + pcell,
                            fo[q] + (feqNew[q] - feqOld[q]));
                r = outletRho;
                jx = uxOut * r; jy = uy * r; jz = uz * r;
            } else {
                // Plain zero-gradient copy (the app's outlet, unchanged).
#pragma unroll
                for (int q = 0; q < kQ; ++q) {
                    const float fq =
                        load_f(src, static_cast<long long>(q) * ncellsPad + pcell - 1);
                    store_f(dst, static_cast<long long>(q) * ncellsPad + pcell, fq);
                    r += fq;
                    jx += d_cx[q] * fq; jy += d_cy[q] * fq; jz += d_cz[q] * fq;
                }
            }
            if (writeMacro) {
                const float inv = 1.0f / r;
                macroRho[cell] = r;
                macroU[cell] = jx * inv; macroV[cell] = jy * inv; macroW[cell] = jz * inv;
            }
        } else {
            // SOLID and the free-slip marker planes: their storage is never
            // read (bounce-back pulls from the puller's own opposite slot,
            // slip pulls from a mirrored FLUID cell), so no write needed.
            // Just keep the render fields clean.
            if (writeMacro) {
                macroRho[cell] = 1.0f;
                macroU[cell] = 0.0f; macroV[cell] = 0.0f; macroW[cell] = 0.0f;
            }
        }
        return;
    }

    // ---- fluid hot path ---------------------------------------------------
    // Pull all 19 populations. Per link, the upstream neighbor's flag picks
    // ONE of three (q-slice, cell) source pairs via predicated selects — a
    // single coalesced-by-default load per q, never an if/else ladder:
    //   normal   : src[q]        at the upstream cell
    //   solid    : src[opp(q)]   at THIS cell (half-way bounce-back)
    //   slip y   : src[mirY(q)]  at the tangentially-displaced cell (same y)
    //   slip z   : src[mirZ(q)]  at the tangentially-displaced cell (same z;
    //                            STL-mode free-slip side walls, plan 7.4)
    // Fluid cells satisfy x in [1,nx-2], y in [1,ny-2] (boundary faces are
    // all flagged), so xn/yn never leave the grid; zn in [-1,nz] is covered
    // by the ghost planes — no modulo anywhere in this loop (plan 11). When
    // the z faces are flagged SlipFront/SlipBack instead of being periodic,
    // fluid cells satisfy z in [1,nz-2] too, so the ghosts are never read.
    // Wall-model slip velocity of THIS cell, decoded lazily on the first
    // bounce-back link (most fluid cells touch no solid; surface warps pay
    // one 6-byte read). Dead code when WM is false.
    float uwx = 0.0f, uwy = 0.0f, uwz = 0.0f;
    float rwWall = 1.0f; // rho_w of the Ladd term (wallRhoLocal), once per cell
    bool uwLoaded = false;
    // Axis links (q = 1..6) of this cell that bounced off a solid. A cell
    // with both links of one axis solid sits in a one-cell gap and relaxes
    // its odd moments with wallLambda (see the TRT rates below).
    std::uint32_t axisWall = 0;
    // The wall velocity of each solid axis link (q = 1..6) along its own
    // c_q: the one-cell-gap constraint below needs it.
    float axisWallU[kQ] = {};
    // Mass the wall-model slip's Ladd terms add to this cell this step (the
    // sum of 6 w_q rho_w (c_q . u_slip) over its solid links): zero on a flat
    // wall, where the solid links are symmetric about the tangent.
    float slipMass = 0.0f;

    // ISLBM: the relaxation time varies per cell (nu_lat ~ 1/dx(i)^2). Read the
    // per-cell tau and apply the startup ramp to its VISCOSITY part (tau-1/2),
    // so the whole graded field eases in from rest like the scalar ramp does for
    // the uniform/cascade modes. Inert (compiles to nothing) when ISLBM=false:
    // tau0 stays the scalar the launch wrapper passed.
    bool islbmBulk = false;
    float tauHomeVisc = 0.0f; // home cell's (tau - 1/2), for the gather rescale
    int   nz = 0;             // span extent, for the tap z-wrap
    if constexpr (ISLBM) {
        const float tauCell = stretch.tauField[cell];
        tau0 = 0.5f + tauRampMul * (tauCell - 0.5f);
        tauHomeVisc = fmaxf(tauCell - 0.5f, 1e-6f);
        // A bulk cell's whole gather stencil is pure fluid -> the off-node
        // interpolated pull is well-defined; collar cells fall back to the exact
        // integer flag-predicated pull below. ny/nz implicit in the strides.
        const int ny = static_cast<int>(nxny / nx);
        nz = static_cast<int>(ncells / nxny);
        islbmBulk = islbmIsBulk(flags, x, y, z, nx, ny, nxny);
    }

    float fpop[kQ];
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        // ---- ISLBM bulk gather: recover the population at the off-node
        // characteristic foot by a separable 3-tap quadratic interpolation
        // (He-Luo 1996). In index space the foot of a pull link sits at
        // (x,y) + footBase + footFrac per axis; Z is uniform so it uses the
        // integer upstream neighbour. All 9 in-plane taps are fluid (bulk), so
        // the source slice is q itself — no flag-predicated selection. ------
        if constexpr (ISLBM) {
            if (islbmBulk) {
                const int   cxq = d_cx[q], cyq = d_cy[q];
                const bool  mvx = (cxq != 0), mvy = (cyq != 0);
                // signBit: 0 = link travels -1 in index (pull from -x side).
                const int   sgx = (cxq > 0) ? 0 : 1;
                const int   sgy = (cyq > 0) ? 0 : 1;
                const float fx = mvx ? stretch.footFracX[sgx * nx + x] : 0.0f;
                const int   bx = x + (mvx ? stretch.footBaseX[sgx * nx + x] : 0);
                const float fy = mvy ? stretch.footFracY[sgy * stretch.ny + y]
                                     : 0.0f;
                const int   by = y + (mvy ? stretch.footBaseY[sgy * stretch.ny + y]
                                          : 0);
                // Quadratic Lagrange weights over {-1,0,+1} from the fraction.
                const float wxm = 0.5f * fx * (fx - 1.0f);
                const float wx0 = 1.0f - fx * fx;
                const float wxp = 0.5f * fx * (fx + 1.0f);
                const float wym = 0.5f * fy * (fy - 1.0f);
                const float wy0 = 1.0f - fy * fy;
                const float wyp = 0.5f * fy * (fy + 1.0f);
                const int   zn0 = z - d_cz[q]; // Z uniform: integer neighbour
                const long long qBase = static_cast<long long>(q) * ncellsPad;
                float acc = 0.0f;
                if (stretch.fastGather) {
                    // FAST: interpolate raw populations — one load per tap, near
                    // uniform throughput. Mixes per-cell-scaled fneq, so forces
                    // are qualitative; ideal for live preview (UI default).
#pragma unroll
                    for (int dyi = -1; dyi <= 1; ++dyi) {
                        const float wy = (dyi < 0) ? wym : (dyi == 0) ? wy0 : wyp;
#pragma unroll
                        for (int dxi = -1; dxi <= 1; ++dxi) {
                            const float wx = (dxi < 0) ? wxm : (dxi == 0) ? wx0 : wxp;
                            acc += wx * wy
                                 * load_f(src, qBase
                                              + pIdx(bx + dxi, by + dyi, zn0, nx, nxny));
                        }
                    }
                } else {
                    // ACCURATE: reconstruct each tap into feq + tau-rescaled fneq
                    // (each tap's dx -> own tau -> own fneq scaling), then take
                    // slice q. ~4-5x the gather cost; physically correct Cl/Cd.
#pragma unroll
                    for (int dyi = -1; dyi <= 1; ++dyi) {
                        const float wy = (dyi < 0) ? wym : (dyi == 0) ? wy0 : wyp;
#pragma unroll
                        for (int dxi = -1; dxi <= 1; ++dxi) {
                            const float wx = (dxi < 0) ? wxm : (dxi == 0) ? wx0 : wxp;
                            const float w = wx * wy;
                            if (w == 0.0f) continue; // skip zero-weight taps
                            const int tx = bx + dxi, ty = by + dyi;
                            const long long tapCell = static_cast<long long>(tx)
                                + static_cast<long long>(nx) * ty
                                + nxny * ((zn0 + nz) % nz);
                            const long long pTap = pIdx(tx, ty, zn0, nx, nxny);
                            float rec[kQ];
                            islbmReconstructTap(src, pTap, ncellsPad, tapCell,
                                                stretch.tauField, tauHomeVisc, rec);
                            acc += w * rec[q];
                        }
                    }
                }
                fpop[q] = acc;
                continue; // skip the integer flag-predicated body for bulk
            }
        }

        const int xn = x - d_cx[q];
        const int yn = y - d_cy[q];
        const int zn = z - d_cz[q];
        const long long pn = pIdx(xn, yn, zn, nx, nxny);

        const std::uint8_t nf = flags[pn];
        const bool solid = (nf == kFlagSolid);
        if (solid && q <= 6) axisWall |= 1u << q;
        const bool slipY = (nf == kFlagSlipT) || (nf == kFlagSlipB);
        const bool slipZ = (nf == kFlagSlipF) || (nf == kFlagSlipK);

        // Specular reflection off a y-normal wall departs from
        // (x - cx, y, z - cz): the two y half-steps around the bounce cancel
        // (see kMirY derivation). The z-normal wall case is identical with
        // y and z roles swapped: source is (x - cx, y - cy, z).
        const long long pslipY = pIdx(xn, y, zn, nx, nxny);
        const long long pslipZ = pIdx(xn, yn, z, nx, nxny);

        const int qs = solid ? d_opp[q]
                             : (slipY ? d_mirY[q] : (slipZ ? d_mirZ[q] : q));
        const long long cs = solid ? pcell
                                   : (slipY ? pslipY : (slipZ ? pslipZ : pn));
        fpop[q] = load_f(src, static_cast<long long>(qs) * ncellsPad + cs);

        // ---- interpolated bounce-back (q-LIBB, Bouzidi 2001) --------------
        // On a solid link carrying an analytic cut fraction qf, place the wall
        // at the TRUE sub-cell position of the vane side face instead of the
        // implicit q=0.5 of the half-way value just loaded. The plain value
        // fpop[q] already holds f~_qbar(pcell) (the half-way result); we
        // overwrite it with the Bouzidi linear interpolation.
        if constexpr (QLIBB) {
            if (solid) {
                const std::uint8_t qb = qlink.qFrac[cell * kQ + q];
                if (qb != 0) {
                    const float qf = static_cast<float>(qb) * (1.0f / 255.0f);
                    // f~_q(pcell): the OUTGOING population at this node (the one
                    // that would stream into the wall) — direction q at pcell.
                    const float fOut =
                        load_f(src, static_cast<long long>(q) * ncellsPad + pcell);
                    if (qf >= 0.5f) {
                        // Single-node branch: blend outgoing with the half-way
                        // reflected value already in fpop[q].
                        const float inv2q = 0.5f / qf;
                        fpop[q] = inv2q * fOut + (1.0f - inv2q) * fpop[q];
                    } else if (qlink.ffMask[cell] & (1u << q)) {
                        // Two-node branch: needs the second fluid node x_ff =
                        // x + c_q (opposite the wall). Read its outgoing q pop.
                        const long long pff =
                            pIdx(x + d_cx[q], y + d_cy[q], z + d_cz[q], nx, nxny);
                        const float fOutFF =
                            load_f(src, static_cast<long long>(q) * ncellsPad + pff);
                        fpop[q] = 2.0f * qf * fOut + (1.0f - 2.0f * qf) * fOutFF;
                    }
                    // else: x_ff solid (thin vane) -> keep the half-way value.
                }
            }
        }

        if constexpr (WM) {
            // Ladd moving-wall bounce-back: the population returning off a
            // solid link gains 2 w_q rho_w (c_q . u_w)/cs^2 = 6 w_q (c_q.u_w)
            // (rho_w = 1, O(Ma^2) error). u_w is zero bits for every cell the
            // wall model excluded, so vanes and degenerate cells stay exact
            // plain bounce-back even inside the WM instantiation.
            //
            // u_w is PER LINK (WallSlipView): the wall's own velocity, stored
            // on the solid cell this link bounces off, plus this cell's slip.
            // A cell between a moving ground and a still body therefore hands
            // the ground's links the ground's speed and the body's links none;
            // one mean velocity for both made the still body's links move,
            // and where those links are not symmetric about the motion (the
            // body's leading and trailing corners) the Ladd term turned into
            // a mass source of order rho u_w / 6 per step.
            if (solid) {
                if (!uwLoaded) {
                    uwx = __half2float(__ushort_as_half(slip.uwx[cell]));
                    uwy = __half2float(__ushort_as_half(slip.uwy[cell]));
                    uwz = __half2float(__ushort_as_half(slip.uwz[cell]));
                    uwLoaded = true;
                    // StepParams::wallDensityLocal: rho_w is this cell's own
                    // density (the sum of its post-collision populations, the
                    // same buffer the pull reads), so a uniform flow at any
                    // density is an exact fixed point of the moving wall.
                    // Computed once per cell; surface cells only.
                    if (wallRhoLocal) {
                        float rw = 0.0f;
#pragma unroll
                        for (int k = 0; k < kQ; ++k)
                            rw += load_f(src, static_cast<long long>(k) * ncellsPad + pcell);
                        rwWall = fmaxf(rw, 0.05f);
                    }
                }
                // The wall's own velocity, read from the solid cell (zero for
                // every still wall, so the app's slip-only arithmetic is
                // unchanged bit for bit: x + 0 is x).
                const long long ns = unpadWrapped(pn, nxny, ncells);
                float lx = uwx + __half2float(__ushort_as_half(slip.uwx[ns]));
                float ly = uwy + __half2float(__ushort_as_half(slip.uwy[ns]));
                float lz = uwz + __half2float(__ushort_as_half(slip.uwz[ns]));
                if (q <= 6) axisWallU[q] = d_cx[q] * lx + d_cy[q] * ly + d_cz[q] * lz;
                if (wallRhoLocal) { lx *= rwWall; ly *= rwWall; lz *= rwWall; }
                fpop[q] += 6.0f * d_w[q]
                         * (d_cx[q] * lx + d_cy[q] * ly + d_cz[q] * lz);
                slipMass += 6.0f * d_w[q] * rwWall
                          * (d_cx[q] * uwx + d_cy[q] * uwy + d_cz[q] * uwz);
            }
        }
    }

    if constexpr (WM) if (slipMassNeutral) {
        // ---- the slip moves momentum, never mass ---------------------------
        // The wall model's slip is one tangential velocity for every solid
        // link of the cell. On a flat wall those links are symmetric about
        // the tangent and their Ladd terms add no mass. In a corner, a groove
        // or at an edge they are not (sum of w_q c_q over the solid links
        // leans off the wall normal), and the slip adds or takes
        // 6 sum w_q (c_q . u_slip) of mass every step, a source that does not
        // decay. With the wall model on at the tau floor (real air on 8 mm
        // cells), a post and an overhang on a plate over a running road ran up
        // to the velocity limiter at step 20679 from it, and the RC car's lap
        // from the corners of its brackets. The rest population gives the
        // mass back (it carries no momentum, so the slip's momentum and every
        // stress are as they were); a flat wall's cells subtract zero. The
        // wall's own velocity (a moving ground, a rotor) keeps its Ladd
        // mass: that is the moving wall's, not the model's.
        fpop[0] -= slipMass;
    }

    if constexpr (WM) if (gapWalls) {
        // ---- one-cell gaps: the wall-normal momentum between two walls ----
        // A fluid cell with a wall on BOTH sides of an axis (a chassis one
        // cell above its road) bounces every population with a component
        // along that axis straight back, so its momentum along the axis
        // reverses every step: j(n+1) = -j(n) plus whatever its open links
        // bring. No collision can damp that (collisions conserve momentum),
        // so the mode is neutral, and at tau near 1/2, where every near-wall
        // cell carries a strong period-2 part, a moving wall's Ladd term
        // feeds it until the cell sits at the stability limiter (measured:
        // the gap cell under a plate's leading edge over a moving ground at
        // 0.3 lattice speed straight up; without this block the RC car's
        // lap, wall model on or off, had cells at the limiter from 20 s of
        // its 42 s on). Both walls stand half a cell away, so the only
        // normal velocity consistent with them is their own mean; the cell
        // is given exactly that, by moving the difference between the two
        // axis populations (mass, the other momentum components and every
        // second moment stay as they were; the walls take the momentum).
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            const int qp = 1 + 2 * a; // c = +e_a: pulled off the wall at x - e_a
            const int qm = 2 + 2 * a; // c = -e_a: pulled off the wall at x + e_a
            if (!(axisWall & (1u << qp)) || !(axisWall & (1u << qm))) continue;
            float r = 0.0f, ja = 0.0f;
#pragma unroll
            for (int q = 0; q < kQ; ++q) {
                r += fpop[q];
                ja += (a == 0 ? d_cx[q] : a == 1 ? d_cy[q] : d_cz[q]) * fpop[q];
            }
            // The two walls' velocities along +e_a (axisWallU is along c_q).
            const float target = fmaxf(r, 0.05f) * 0.5f * (axisWallU[qp] - axisWallU[qm]);
            const float d = 0.5f * (target - ja);
            fpop[qp] += d;
            fpop[qm] -= d;
        }
    }

    // Macroscopic moments from the freshly streamed populations.
    float rho = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        rho += fpop[q];
        jx += d_cx[q] * fpop[q];
        jy += d_cy[q] * fpop[q];
        jz += d_cz[q] * fpop[q];
    }
    // Density floor: a pathological transient can drag a cell's mass toward
    // (or below) zero, and 1/rho would then catapult the velocity to infinity
    // in one step. fmaxf also scrubs a NaN rho to the floor value (IEEE: the
    // non-NaN operand wins), cutting that propagation path too.
    rho = fmaxf(rho, 0.05f);
    const float invRho = 1.0f / rho;
    float ux = jx * invRho, uy = jy * invRho, uz = jz * invRho;

    // Local stability limiter: the second-order equilibrium below is only
    // valid for |u| well under cs (~0.577); once a cell overshoots ~0.3 at
    // the tau clamp, the feq error feeds back through the collision and the
    // cell runs away to NaN within a few steps (seen as the deterministic
    // ~step-3600 divergence on aggressive sections at coarse grids). Rescale
    // the velocity VECTOR (direction preserved) onto the validity bound; the
    // collision then relaxes the populations toward this bounded equilibrium,
    // dissipating the spike instead of amplifying it. Normal flow (|u| ~ 0.1)
    // never engages this branch, so resolved physics is untouched.
    const float u2 = ux * ux + uy * uy + uz * uz;
    if (u2 > kMaxSimSpeed * kMaxSimSpeed) {
        const float s = kMaxSimSpeed * rsqrtf(u2);
        ux *= s; uy *= s; uz *= s;
    }

    float feq[kQ];
    equilibrium19(rho, ux, uy, uz, feq);

    // Smagorinsky LES from non-equilibrium populations (plan 4.1): the
    // deviatoric momentum flux Pi_ab = sum_q c_a c_b (f_q - feq_q) encodes
    // the resolved strain rate without finite differences. With
    // Qbar = |Pi|_F, nu_t = (Cs dx)^2 |S| folds into a closed-form effective
    // relaxation time (Hou et al. 1996):
    //   tau_eff = (tau0 + sqrt(tau0^2 + 18 sqrt(2) Cs^2 Qbar / rho)) / 2
    // smagPrefactor carries 18*sqrt(2)*Cs^2 (0 disables the model).
    float pxx = 0.0f, pyy = 0.0f, pzz = 0.0f;
    float pxy = 0.0f, pxz = 0.0f, pyz = 0.0f;
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float fneq = fpop[q] - feq[q];
        pxx += d_cx[q] * d_cx[q] * fneq;
        pyy += d_cy[q] * d_cy[q] * fneq;
        pzz += d_cz[q] * d_cz[q] * fneq;
        pxy += d_cx[q] * d_cy[q] * fneq;
        pxz += d_cx[q] * d_cz[q] * fneq;
        pyz += d_cy[q] * d_cz[q] * fneq;
    }
    float tauEff = tau0;
    if (smagPrefactor > 0.0f) {
        const float qbar = sqrtf(pxx * pxx + pyy * pyy + pzz * pzz
                                 + 2.0f * (pxy * pxy + pxz * pxz + pyz * pyz));
        tauEff = 0.5f * (tau0 + sqrtf(tau0 * tau0 + smagPrefactor * qbar * invRho));
    }

    // ---- wall cells keep Smagorinsky, wall model or not --------------------
    // The first fluid layer relaxes with the same strain-adaptive tau_eff as
    // the bulk. A wall-law eddy viscosity in its place (the equilibrium
    // van Driest mixing length kappa u_tau y (1 - e^(-y+/26))^2, van Driest
    // 1956, as the LBM wall-modelled LES of Malaspinas & Sagaut 2014 sets
    // it in the first off-wall node) was tried and diverged on every
    // real-air case at the tau floor. The reason, per cell of size Delta:
    //   Smagorinsky  nu_t = (Cs Delta)^2 |S|   ->  |S| Delta^2 / nu_t = 1/Cs^2
    // a grid Reynolds number of about 33 whatever the local strain, which
    // is what keeps tau+ = 0.5005 (nu = 1.7e-4, a grid Reynolds number in
    // the hundreds on its own) stable. The wall-law value depends on u_tau
    // alone, so |S| Delta^2 / nu_t is unbounded wherever the resolved strain
    // leaves the log-law strain u_tau / (kappa y): at stagnation and
    // separation (u_tau = 0, nu_t = 0), where a jet or a slipstream lands
    // on a wall, and for the 16 steps and the EMA lag before u_tau follows a
    // flow that just arrived. Even the strain-adaptive form, (Cs Delta D)^2
    // |S| with the van Driest D, drops the dissipation fivefold or more on
    // a laminar real-air floor and ran away there. The wall model needs no
    // eddy viscosity in this layer anyway: iMEM imposes the modelled wall
    // stress through the slip velocity on the bounce-back links, "without
    // eddy-viscosity reconstruction" (Asmuth et al. 2021), whatever the
    // layer's own viscosity.
    // The excess it was meant to cure, a real-air floor at rest reading ten
    // times Blasius, was the inflow bouncing off the floor's upstream face at
    // the inlet column; the friction itself, the drag a longer floor adds,
    // sits between laminar and turbulent flat-plate theory (test_capi).

    // TRT relaxation rates: the even (viscous) rate carries the eddy
    // viscosity; the odd rate follows from the magic parameter
    // Lambda = (tau+ - 1/2)(tau- - 1/2), which pins the bounce-back wall to
    // the half-way plane for Lambda = 3/16 (plan 4.1).
    //
    // The library caps tau- (StepParams::oddTauMax: near tau+ = 1/2 the
    // magic Lambda puts tau- in the hundreds, and the odd modes an inlet or
    // a moving wall writes ring undamped). That cap must not reach a
    // one-cell gap: a bounce-back wall sits on the half-way plane,
    // independent of the viscosity, only for Lambda = 3/16 (Ginzburg &
    // d'Humieres 2003), and moves off it as Lambda leaves that value. In a
    // gap one cell wide that error is the whole channel: at the capped
    // Lambda (2.5e-4 at tau+ = 0.5005) the gap under a 0.24 m plate over a
    // moving ground took the road's drag with no way to let the air back
    // out, 0.26 N of lift (11 times its dynamic pressure times its area;
    // 0.002 N with 3/16 in the gap), and the RC car's chassis plate lifted
    // at 15 times the car's drag. Gap cells (both links of an axis solid)
    // therefore relax with the magic value (wallLambda); every other cell,
    // wall cells included, keeps the cap (3/16 at every wall cell let the
    // outlet's floor and the corners of the car's brackets ring up to the
    // velocity limiter). The app passes the same Lambda for both.
    const float omP  = 1.0f / tauEff;
    const bool gapCell = (axisWall & 0x06u) == 0x06u   // x: q 1 and 2
                      || (axisWall & 0x18u) == 0x18u   // y: q 3 and 4
                      || (axisWall & 0x60u) == 0x60u;  // z: q 5 and 6
    const float tauM = 0.5f + (gapCell ? wallLambda : magicLambda) / (tauEff - 0.5f);
    const float omM  = 1.0f / tauM;

    // Collide and write. q=0 has no antisymmetric part; the 9 opposite pairs
    // are consecutive (a, a+1) for odd a (kOpp layout), letting symmetric /
    // antisymmetric halves be formed once per pair.
    store_f(dst, pcell, fpop[0] - omP * (fpop[0] - feq[0]));
#pragma unroll
    for (int a = 1; a < kQ; a += 2) {
        const int b = a + 1;
        const float symRelax  = omP * (0.5f * (fpop[a] + fpop[b]) - 0.5f * (feq[a] + feq[b]));
        const float asymRelax = omM * (0.5f * (fpop[a] - fpop[b]) - 0.5f * (feq[a] - feq[b]));
        store_f(dst, static_cast<long long>(a) * ncellsPad + pcell,
                fpop[a] - symRelax - asymRelax);
        store_f(dst, static_cast<long long>(b) * ncellsPad + pcell,
                fpop[b] - symRelax + asymRelax);
    }

    // Macroscopic store only when a render mode needs it this frame
    // (plan 11: skip the 16 B/cell store otherwise).
    if (writeMacro) {
        macroRho[cell] = rho;
        macroU[cell] = ux; macroV[cell] = uy; macroW[cell] = uz;
    }
}

// ===========================================================================
// Ghost-plane refresh: copy real edge planes into the opposite ghost planes
// (periodic span). ~2 * kQ * nx * ny float copies — well under 1% of a step's
// traffic at the default grid, and far simpler than wrap arithmetic in the
// 19-load hot loop.
// ===========================================================================

__global__ void refreshGhostZKernel(FPop* __restrict__ f, long long nxny,
                                    long long ncellsPad, int nz) {
    const long long t =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = nxny * kQ;
    if (t >= total) return;
    const int q = static_cast<int>(t / nxny);
    const long long i = t - static_cast<long long>(q) * nxny;
    const long long base = static_cast<long long>(q) * ncellsPad;
    // Padded plane p holds real z = p-1: low ghost (p=0) <- z=nz-1 (p=nz),
    // high ghost (p=nz+1) <- z=0 (p=1).
    store_f(f, base + i, load_f(f, base + i + nxny * nz));
    store_f(f, base + i + nxny * (nz + 1), load_f(f, base + i + nxny));
}

__global__ void refreshGhostZFlagsKernel(std::uint8_t* __restrict__ flags,
                                         long long nxny, int nz) {
    const long long i =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nxny) return;
    flags[i] = flags[i + nxny * nz];                  // low ghost <- z = nz-1
    flags[i + nxny * (nz + 1)] = flags[i + nxny];     // high ghost <- z = 0
}

// ===========================================================================
// NaN watchdog (plan 4.5): strided ~1/4093 sample; the sum of all 19
// populations is NaN/Inf iff any member is (NaN propagates; +/-Inf either
// survives or collapses to NaN), so one isfinite() covers the whole cell.
//
// The stride MUST NOT share factors with the grid dimensions: a power-of-two
// stride aliases with power-of-two nx*ny (e.g. on a 64^3 grid every multiple
// of 4096 lands on the x=0,y=0 inlet column, which is rewritten to clean
// equilibrium each step — the watchdog could never trip). 4093 is prime, so
// the sample set sweeps every x/y column for any realistic grid dimension.
// A per-launch offset additionally rotates which residue class is sampled,
// so successive checks cover different cells over time.
// ===========================================================================

/// Prime sampling stride for the watchdog — coprime to any practical grid
/// dimension, so the strided sample cannot collapse onto boundary columns.
constexpr long long kWatchdogStride = 4093;

__global__ void nanWatchdogKernel(const FPop* __restrict__ f,
                                  long long ncells, long long ncellsPad,
                                  long long nxny, long long offset,
                                  int* __restrict__ d_flag, int flagBase) {
    const long long t =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long cell = t * kWatchdogStride + offset;
    if (cell >= ncells) return;
    const long long pcell = cell + nxny;
    float s = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float fq = load_f(f, static_cast<long long>(q) * ncellsPad + pcell);
        s += fq;
        jx += d_cx[q] * fq;
        jy += d_cy[q] * fq;
        jz += d_cz[q] * fq;
    }
    // Two failure modes, two flag values (benign races: any writer wins):
    //   1 = non-finite populations (classic NaN/Inf divergence);
    //   2 = velocity runaway — the cell sits at (or beyond) the collision
    //       limiter's cap, meaning the limiter is the only thing standing
    //       between this state and NaN. A healthy flow never reaches the cap,
    //       so a sampled cell pinned there is a diverged field even though
    //       every number in it is still finite (the "whole domain turns red"
    //       state). 0.95x: catch cells the limiter clamped EXACTLY to the cap.
    if (!isfinite(s)) {
        *d_flag = flagBase + 1;
    } else {
        const float speed2 = (jx * jx + jy * jy + jz * jz) / fmaxf(s * s, 1e-12f);
        const float cap = 0.95f * kMaxSimSpeed;
        if (speed2 > cap * cap) *d_flag = flagBase + 2;
    }
}

// ===========================================================================
// Momentum-exchange force (plan 4.4): for every fluid cell, every link whose
// neighbor is SOLID transfers 2 f_q^post c_q to the wall per step (half-way
// bounce-back returns the same post-collision population, so the exchanged
// momentum is exactly twice the outgoing one). Block-level shared reduction,
// then 3 atomics per block — microseconds at this scale.
// ===========================================================================

/// WM mirrors the stream-collide template: with the wall model active, the
/// moving-wall bounce-back hands back 6 w_q (c_q . u_w) less momentum per
/// solid link, and the wall force tally must say so or the modeled skin
/// friction silently disappears from Cd.
template <bool WM>
__global__ void forceReductionKernel(const FPop* __restrict__ f,
                                     const std::uint8_t* __restrict__ flags,
                                     long long ncells, long long ncellsPad,
                                     long long nxny, int nx,
                                     float* __restrict__ d_force,
                                     WallSlipView slip) {
    __shared__ float sFx[kBlock], sFy[kBlock], sFz[kBlock];
    const long long cell =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    if (cell < ncells) {
        const long long pcell = cell + nxny;
        if (flags[pcell] == kFlagFluid) {
            int x, y, z;
            unpackCell(cell, nx, nxny, x, y, z);
            // Lazy slip decode, as in the stream-collide hot loop.
            float uwx = 0.0f, uwy = 0.0f, uwz = 0.0f;
            bool uwLoaded = false;
#pragma unroll
            for (int q = 1; q < kQ; ++q) {
                // Link pointing INTO the candidate wall: neighbor at +c_q.
                // Fluid-cell coordinate bounds keep x+cx / y+cy in range;
                // z+cz rides the ghost planes.
                const long long pn =
                    pIdx(x + d_cx[q], y + d_cy[q], z + d_cz[q], nx, nxny);
                if (flags[pn] == kFlagSolid) {
                    const float fq =
                        load_f(f, static_cast<long long>(q) * ncellsPad + pcell);
                    float corr = 0.0f;
                    if constexpr (WM) {
                        if (!uwLoaded) {
                            uwx = __half2float(__ushort_as_half(slip.uwx[cell]));
                            uwy = __half2float(__ushort_as_half(slip.uwy[cell]));
                            uwz = __half2float(__ushort_as_half(slip.uwz[cell]));
                            uwLoaded = true;
                        }
                        // Per link, the wall receives c_q (2 f_q - corr): the
                        // Ladd correction momentum never reaches the wall.
                        // The link's velocity is this cell's slip plus the
                        // own velocity of the solid it touches (WallSlipView).
                        const long long ns = unpadWrapped(pn, nxny, ncells);
                        const float lx = uwx + __half2float(__ushort_as_half(slip.uwx[ns]));
                        const float ly = uwy + __half2float(__ushort_as_half(slip.uwy[ns]));
                        const float lz = uwz + __half2float(__ushort_as_half(slip.uwz[ns]));
                        corr = 6.0f * d_w[q]
                             * (d_cx[q] * lx + d_cy[q] * ly + d_cz[q] * lz);
                    }
                    fx += d_cx[q] * (2.0f * fq - corr);
                    fy += d_cy[q] * (2.0f * fq - corr);
                    fz += d_cz[q] * (2.0f * fq - corr);
                }
            }
        }
    }

    // Standard tree reduction in shared memory, then one atomic triplet.
    const int t = threadIdx.x;
    sFx[t] = fx; sFy[t] = fy; sFz[t] = fz;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (t < s) { sFx[t] += sFx[t + s]; sFy[t] += sFy[t + s]; sFz[t] += sFz[t + s]; }
        __syncthreads();
    }
    if (t == 0 && (sFx[0] != 0.0f || sFy[0] != 0.0f || sFz[0] != 0.0f)) {
        atomicAdd(&d_force[0], sFx[0]);
        atomicAdd(&d_force[1], sFy[0]);
        atomicAdd(&d_force[2], sFz[0]);
    }
}

// ===========================================================================
// Total-mass diagnostic reduction (graded-refinement health monitor). One
// thread per cell; fluid cells contribute their zeroth moment (sum_q f_q) and
// a unit count, block-reduced and atomically folded into the 2-float output.
// Mirrors forceReductionKernel's structure; reads the post-collision buffer.
// ===========================================================================

__global__ void massReductionKernel(const FPop* __restrict__ f,
                                     const std::uint8_t* __restrict__ flags,
                                     long long ncells, long long ncellsPad,
                                     long long nxny, float* __restrict__ d_out) {
    __shared__ float sRho[kBlock], sCnt[kBlock];
    const long long cell =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

    float rho = 0.0f, cnt = 0.0f;
    if (cell < ncells) {
        const long long pcell = cell + nxny;
        if (flags[pcell] == kFlagFluid) {
            // Zeroth moment is the density: rho = sum_q f_q (no equilibrium
            // split needed, the populations sum directly). Read through the
            // accessor so the FP16-storage path stays consistent.
#pragma unroll
            for (int q = 0; q < kQ; ++q)
                rho += load_f(f, static_cast<long long>(q) * ncellsPad + pcell);
            cnt = 1.0f;
        }
    }

    // Standard tree reduction in shared memory, then one atomic pair.
    const int t = threadIdx.x;
    sRho[t] = rho; sCnt[t] = cnt;
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (t < s) { sRho[t] += sRho[t + s]; sCnt[t] += sCnt[t + s]; }
        __syncthreads();
    }
    if (t == 0 && sCnt[0] != 0.0f) {
        atomicAdd(&d_out[0], sRho[0]);
        atomicAdd(&d_out[1], sCnt[0]);
    }
}

// ===========================================================================
// Warm-restart flag-edit fixup (plan section 8 VG-edit flow). Cold path —
// runs once per VG edit on a handful of cells; clarity over throughput.
// ===========================================================================

__global__ void applyFlagEditsKernel(FPop* __restrict__ fA, FPop* __restrict__ fB,
                                     const std::uint8_t* __restrict__ flags,
                                     const std::uint8_t* __restrict__ editMask,
                                     long long ncells, long long ncellsPad,
                                     long long nxny, int nx, int ny, int nz) {
    const long long cell =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cell >= ncells) return;
    const std::uint8_t edit = editMask[cell];
    if (edit == 0) return; // overwhelmingly common: untouched cell

    const long long pcell = cell + nxny;

    if (edit == 1) {
        // Newly SOLID: zero every population in both ping-pong buffers so no
        // stale fluid state can ever leak out of the new vane.
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            store_f(fA, static_cast<long long>(q) * ncellsPad + pcell, 0.0f);
            store_f(fB, static_cast<long long>(q) * ncellsPad + pcell, 0.0f);
        }
        return;
    }

    // Newly FLUID: average rho/u over surrounding cells that were fluid
    // BEFORE the edit (new flag Fluid, mask 0) and equilibrium-fill. The
    // restored field is wrong only here — exactly where the solver fixes it
    // first (plan section 8).
    int x, y, z;
    unpackCell(cell, nx, nxny, x, y, z);

    float rho = 0.0f, ux = 0.0f, uy = 0.0f, uz = 0.0f;
    int found = 0;
    for (int q = 1; q < kQ; ++q) {
        const int xn = x + d_cx[q];
        const int yn = y + d_cy[q];
        int zn = z + d_cz[q];
        if (xn < 0 || xn >= nx || yn < 0 || yn >= ny) continue;
        // The unpadded edit mask needs an explicit z wrap (cold path only).
        const int znw = (zn < 0) ? (nz - 1) : ((zn >= nz) ? 0 : zn);
        const long long ncell = static_cast<long long>(xn)
                              + static_cast<long long>(nx) * yn + nxny * znw;
        if (flags[ncell + nxny] != kFlagFluid || editMask[ncell] != 0) continue;

        // Moments of the (still valid) neighbor from the source buffer.
        float r = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
#pragma unroll
        for (int p = 0; p < kQ; ++p) {
            const float fq =
                load_f(fA, static_cast<long long>(p) * ncellsPad + ncell + nxny);
            r += fq;
            jx += d_cx[p] * fq; jy += d_cy[p] * fq; jz += d_cz[p] * fq;
        }
        rho += r;
        ux += jx / r; uy += jy / r; uz += jz / r;
        ++found;
    }
    if (found > 0) {
        const float inv = 1.0f / found;
        rho *= inv; ux *= inv; uy *= inv; uz *= inv;
    } else {
        // Fully enclosed (e.g. a hollow ramp interior just opened): rest
        // state is the only defensible choice.
        rho = 1.0f; ux = uy = uz = 0.0f;
    }

    float feq[kQ];
    equilibrium19(rho, ux, uy, uz, feq);
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        store_f(fA, static_cast<long long>(q) * ncellsPad + pcell, feq[q]);
        store_f(fB, static_cast<long long>(q) * ncellsPad + pcell, feq[q]);
    }
}

// ===========================================================================
// Generic float fill: cudaMemset can only splat bytes, but the macroscopic
// density must start at the LBM rest value 1.0 (a rho = 0 init renders a
// bogus pressure field and, worse, poisons compact snapshots captured before
// the first step — equilibrium(rho = 0) is an all-zero population set that
// divides by zero on the very next collide).
// ===========================================================================

__global__ void fillFloatKernel(float* __restrict__ dst, long long n,
                                float value) {
    const long long i =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = value;
}

// ===========================================================================
// Device-side flag diff for moving geometry (foilcfd.h rotors). One thread
// per real cell: compare the live padded flag against the new unpadded one
// and classify the SOLID transition exactly as LBMSolver::applyEditedFlags
// does on the host. Only Solid <-> non-Solid changes matter to the fixup
// kernel; boundary-marker changes never happen on this path.
// ===========================================================================

__global__ void buildFlagEditMaskKernel(const std::uint8_t* __restrict__ oldPad,
                                        const std::uint8_t* __restrict__ newFlags,
                                        std::uint8_t* __restrict__ editMask,
                                        int* __restrict__ editCount,
                                        long long ncells, long long nxny) {
    const long long cell =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cell >= ncells) return;
    // Old flag sits one ghost plane into the padded buffer.
    const bool wasSolid = oldPad[cell + nxny] == kFlagSolid;
    const bool isSolid  = newFlags[cell] == kFlagSolid;
    const std::uint8_t edit = (wasSolid == isSolid) ? 0 : (isSolid ? 1 : 2);
    editMask[cell] = edit;
    // Warp-aggregated count: one atomic per warp that saw any edit.
    const unsigned int ballot = __ballot_sync(__activemask(), edit != 0);
    if (ballot != 0 && (threadIdx.x & 31) == (__ffs(ballot) - 1))
        atomicAdd(editCount, __popc(ballot));
}

/// @brief 1D grid size for @p n threads at the standard block size.
inline unsigned int gridFor(long long n) {
    return static_cast<unsigned int>((n + kBlock - 1) / kBlock);
}

} // namespace

// ===========================================================================
// Host-callable launch wrappers (declared in lbm_core.cuh). Each validates
// pointers cheaply and returns the launch's cudaGetLastError().
// ===========================================================================

cudaError_t launchInitEquilibrium(DeviceLatticeView lattice, float uInlet,
                                  cudaStream_t stream) {
    const long long npad = lattice.dims.paddedCellCount();
    if (npad <= 0 || !lattice.f || !lattice.flags) return cudaErrorInvalidValue;
    initEquilibriumKernel<<<gridFor(npad), kBlock, 0, stream>>>(
        lattice.f, lattice.flags, npad, uInlet);
    return cudaGetLastError();
}

cudaError_t launchSpanwisePerturbation(DeviceLatticeView lattice, float amplitude,
                                       unsigned int seed, cudaStream_t stream) {
    const long long npad = lattice.dims.paddedCellCount();
    if (npad <= 0 || !lattice.f || !lattice.flags) return cudaErrorInvalidValue;
    const long long nxny = static_cast<long long>(lattice.dims.nx) * lattice.dims.ny;

    // Deterministic phases from the seed via a Weyl-style integer hash —
    // identical seed reproduces the identical field, per the header contract.
    auto phaseOf = [seed](unsigned int salt) {
        unsigned int h = (seed + salt) * 2654435761u;
        h ^= h >> 16;
        return 6.2831853f * static_cast<float>(h & 0xFFFFFFu) / 16777216.0f;
    };
    spanwisePerturbKernel<<<gridFor(npad), kBlock, 0, stream>>>(
        lattice.f, lattice.flags, npad, nxny, lattice.dims.nx, lattice.dims.nz,
        amplitude, phaseOf(1u), phaseOf(2u), phaseOf(3u));
    return cudaGetLastError();
}

cudaError_t launchTransitionTrip(DeviceLatticeView lattice,
                                 const std::uint8_t* trip, float intensity,
                                 long long step, unsigned int seed,
                                 cudaStream_t stream) {
    const long long ncells = lattice.dims.cellCount();
    if (ncells <= 0 || !lattice.f || !lattice.flags || !trip
        || intensity <= 0.0f)
        return cudaSuccess; // inactive -> no-op (not an error)
    const long long nxny =
        static_cast<long long>(lattice.dims.nx) * lattice.dims.ny;
    // Fold the step into the seed so the fluctuation field advances each step
    // (broadband forcing); a Weyl hash keeps successive steps decorrelated.
    const unsigned int stepSeed =
        (seed + static_cast<unsigned int>(step)) * 2654435761u;
    transitionTripKernel<<<gridFor(ncells), kBlock, 0, stream>>>(
        lattice.f, lattice.flags, trip, ncells, lattice.dims.paddedCellCount(),
        nxny, lattice.dims.nx, lattice.dims.nz, intensity, stepSeed);
    return cudaGetLastError();
}

cudaError_t launchStreamCollide(DeviceLatticeView src, DeviceLatticeView dst,
                                const StepParams& params,
                                float* macroRho, float* macroU, float* macroV,
                                float* macroW, cudaStream_t stream,
                                WallSlipView slip, QLinkView qlink,
                                StretchView stretch) {
    const long long ncells = src.dims.cellCount();
    if (ncells <= 0 || !src.f || !dst.f || !src.flags) return cudaErrorInvalidValue;
    const bool wantMacro = params.writeMacro && macroRho && macroU && macroV && macroW;

    const long long nxny = static_cast<long long>(src.dims.nx) * src.dims.ny;
    // 18*sqrt(2)*Cs^2 precomputed on host; 0 disables the LES term entirely.
    const float smagPre = (params.smagorinskyCs > 0.0f)
        ? 18.0f * 1.41421356f * params.smagorinskyCs * params.smagorinskyCs
        : 0.0f;

    // 2x2x2 template dispatch over (WM, QLIBB, ISLBM) keeps every path's machine
    // code untouched: the <false,false,false> instantiation IS the original
    // kernel, and a disabled feature's if-constexpr block vanishes (zero cost).
    // Uniform/cascade callers pass no stretch view -> ISLBM=false -> unchanged.
    // StepParams::oddTauMax: cap the TRT odd relaxation time. With the magic
    // parameter fixed, tau- = 1/2 + Lambda/(tau+ - 1/2) grows without bound
    // as tau+ nears 1/2 (375 at tau+ = 0.5005), so the odd modes a wall
    // writes into the populations are left almost undamped; the cap lowers
    // Lambda instead, to (tau+ - 1/2)(oddTauMax - 1/2), when that is smaller.
    float lambda = params.magicLambda;
    if (params.oddTauMax > 0.5f && params.tau > 0.5f)
        lambda = fminf(lambda, (params.tau - 0.5f) * (params.oddTauMax - 0.5f));
    const bool wm = slip.active();
    const bool ql = qlink.active();
    const bool is = stretch.active();
    auto launch = [&](auto wmTag, auto qlTag, auto isTag) {
        streamCollideKernel<decltype(wmTag)::value, decltype(qlTag)::value,
                            decltype(isTag)::value>
            <<<gridFor(ncells), kBlock, 0, stream>>>(
                src.f, dst.f, src.flags, macroRho, macroU, macroV, macroW,
                ncells, src.dims.paddedCellCount(), nxny, src.dims.nx,
                params.tau, lambda, params.magicLambda, smagPre, params.uInlet,
                params.wInlet,
                wantMacro ? 1 : 0, slip, qlink, stretch, params.tauRampMul,
                params.outletRho, params.gapWalls ? 1 : 0,
                params.slipMassNeutral ? 1 : 0,
                params.wallDensityLocal ? 1 : 0);
    };
    using T = std::true_type;
    using F = std::false_type;
    if (!is) {
        // Uniform / cascade: the original 2x2 paths, ISLBM tag false.
        if (wm && ql)        launch(T{}, T{}, F{});
        else if (wm && !ql)  launch(T{}, F{}, F{});
        else if (!wm && ql)  launch(F{}, T{}, F{});
        else                 launch(F{}, F{}, F{});
    } else {
        // ISLBM stretched mesh: same WM/QLIBB matrix, ISLBM tag true.
        if (wm && ql)        launch(T{}, T{}, T{});
        else if (wm && !ql)  launch(T{}, F{}, T{});
        else if (!wm && ql)  launch(F{}, T{}, T{});
        else                 launch(F{}, F{}, T{});
    }
    return cudaGetLastError();
}

cudaError_t launchRefreshGhostZ(FPop* f, GridDims dims, cudaStream_t stream) {
    if (!f || dims.cellCount() <= 0) return cudaErrorInvalidValue;
    const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
    refreshGhostZKernel<<<gridFor(nxny * kQ), kBlock, 0, stream>>>(
        f, nxny, dims.paddedCellCount(), dims.nz);
    return cudaGetLastError();
}

cudaError_t launchRefreshGhostZFlags(std::uint8_t* flags, GridDims dims,
                                     cudaStream_t stream) {
    if (!flags || dims.cellCount() <= 0) return cudaErrorInvalidValue;
    const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
    refreshGhostZFlagsKernel<<<gridFor(nxny), kBlock, 0, stream>>>(
        flags, nxny, dims.nz);
    return cudaGetLastError();
}

cudaError_t launchInitFromMacroscopic(DeviceLatticeView lattice,
                                      const float* rho, const float* u,
                                      const float* v, const float* w,
                                      cudaStream_t stream) {
    const long long npad = lattice.dims.paddedCellCount();
    if (npad <= 0 || !lattice.f || !lattice.flags || !rho || !u || !v || !w)
        return cudaErrorInvalidValue;
    const long long nxny = static_cast<long long>(lattice.dims.nx) * lattice.dims.ny;
    initFromMacroKernel<<<gridFor(npad), kBlock, 0, stream>>>(
        lattice.f, lattice.flags, rho, u, v, w, npad, nxny,
        lattice.dims.nx, lattice.dims.nz);
    return cudaGetLastError();
}

cudaError_t launchApplyFlagEdits(DeviceLatticeView lattice, FPop* fOther,
                                 const std::uint8_t* d_editMask,
                                 cudaStream_t stream) {
    const long long ncells = lattice.dims.cellCount();
    if (ncells <= 0 || !lattice.f || !fOther || !lattice.flags || !d_editMask)
        return cudaErrorInvalidValue;
    const long long nxny = static_cast<long long>(lattice.dims.nx) * lattice.dims.ny;
    applyFlagEditsKernel<<<gridFor(ncells), kBlock, 0, stream>>>(
        lattice.f, fOther, lattice.flags, d_editMask, ncells,
        lattice.dims.paddedCellCount(), nxny,
        lattice.dims.nx, lattice.dims.ny, lattice.dims.nz);
    return cudaGetLastError();
}

cudaError_t launchBuildFlagEditMask(const std::uint8_t* oldFlagsPadded,
                                    const std::uint8_t* newFlags,
                                    std::uint8_t* d_editMask, int* d_editCount,
                                    GridDims dims, cudaStream_t stream) {
    const long long ncells = dims.cellCount();
    if (ncells <= 0 || !oldFlagsPadded || !newFlags || !d_editMask || !d_editCount)
        return cudaErrorInvalidValue;
    // The wrapper owns zeroing the counter (same contract as the reductions).
    if (auto err = cudaMemsetAsync(d_editCount, 0, sizeof(int), stream);
        err != cudaSuccess)
        return err;
    const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
    buildFlagEditMaskKernel<<<gridFor(ncells), kBlock, 0, stream>>>(
        oldFlagsPadded, newFlags, d_editMask, d_editCount, ncells, nxny);
    return cudaGetLastError();
}

cudaError_t launchNaNWatchdog(DeviceLatticeView lattice, int* d_nanFlag,
                              long long sampleOffset, cudaStream_t stream,
                              int flagBase) {
    const long long ncells = lattice.dims.cellCount();
    if (ncells <= 0 || !lattice.f || !d_nanFlag) return cudaErrorInvalidValue;
    const long long nxny = static_cast<long long>(lattice.dims.nx) * lattice.dims.ny;
    // Reduce the caller-supplied offset into [0, stride): the kernel's bounds
    // guard then keeps every sampled cell inside the interior region.
    const long long offset =
        ((sampleOffset % kWatchdogStride) + kWatchdogStride) % kWatchdogStride;
    const long long samples = (ncells + kWatchdogStride - 1) / kWatchdogStride;
    nanWatchdogKernel<<<gridFor(samples), kBlock, 0, stream>>>(
        lattice.f, ncells, lattice.dims.paddedCellCount(), nxny, offset,
        d_nanFlag, flagBase);
    return cudaGetLastError();
}

cudaError_t launchFillFloat(float* d_dst, long long count, float value,
                            cudaStream_t stream) {
    if (!d_dst || count <= 0) return cudaErrorInvalidValue;
    fillFloatKernel<<<gridFor(count), kBlock, 0, stream>>>(d_dst, count, value);
    return cudaGetLastError();
}

cudaError_t launchForceReduction(DeviceLatticeView lattice,
                                 DeviceForceAccumulator acc, cudaStream_t stream,
                                 WallSlipView slip) {
    const long long ncells = lattice.dims.cellCount();
    if (ncells <= 0 || !lattice.f || !lattice.flags || !acc.d_force)
        return cudaErrorInvalidValue;
    // The wrapper owns zeroing the accumulator (header contract).
    if (auto err = cudaMemsetAsync(acc.d_force, 0, 3 * sizeof(float), stream);
        err != cudaSuccess)
        return err;
    const long long nxny = static_cast<long long>(lattice.dims.nx) * lattice.dims.ny;
    if (slip.active()) {
        forceReductionKernel<true><<<gridFor(ncells), kBlock, 0, stream>>>(
            lattice.f, lattice.flags, ncells, lattice.dims.paddedCellCount(),
            nxny, lattice.dims.nx, acc.d_force, slip);
    } else {
        forceReductionKernel<false><<<gridFor(ncells), kBlock, 0, stream>>>(
            lattice.f, lattice.flags, ncells, lattice.dims.paddedCellCount(),
            nxny, lattice.dims.nx, acc.d_force, slip);
    }
    return cudaGetLastError();
}

cudaError_t launchMassReduction(DeviceLatticeView lattice, float* d_out,
                                cudaStream_t stream) {
    const long long ncells = lattice.dims.cellCount();
    if (ncells <= 0 || !lattice.f || !lattice.flags || !d_out)
        return cudaErrorInvalidValue;
    // The wrapper owns zeroing the accumulator (matches the force-reduction
    // contract): both the mass sum and the cell count start at zero.
    if (auto err = cudaMemsetAsync(d_out, 0, 2 * sizeof(float), stream);
        err != cudaSuccess)
        return err;
    const long long nxny =
        static_cast<long long>(lattice.dims.nx) * lattice.dims.ny;
    massReductionKernel<<<gridFor(ncells), kBlock, 0, stream>>>(
        lattice.f, lattice.flags, ncells, lattice.dims.paddedCellCount(),
        nxny, d_out);
    return cudaGetLastError();
}

} // namespace foilcfd
