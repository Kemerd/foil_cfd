// iMEM wall-model update kernel (see lbm_wallmodel.cuh for the contract):
// per listed wall cell — sample moments off the wall, Newton-solve Reichardt
// for u_tau, EMA-blend, then the closed-form slip velocity that makes the
// bounce-back links carry exactly the modeled wall shear stress.
// FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE

#include "lbm_wallmodel.cuh"

#include <cuda_fp16.h>

namespace foilcfd {

namespace {

// Per-TU copies of the frozen D3Q19 constants (single-TU compilation: each
// .cu owns its constant-memory tables; values must match lbm_core.cuh).
__constant__ int   wm_cx[kQ] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
__constant__ int   wm_cy[kQ] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
__constant__ int   wm_cz[kQ] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
__constant__ int   wm_opp[kQ] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};
__constant__ float wm_w[kQ] = {
    1.0f / 3.0f,
    1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f};

/// One warp-multiple block; the kernel is tiny (O(surface) threads).
constexpr int kBlock = 128;

/// @brief Reichardt's all-y+ law: u+ as a function of y+.
__device__ __forceinline__ float reichardtUPlus(float yp) {
    return __logf(1.0f + kWallModelKappa * yp) / kWallModelKappa
         + kWallModelReichardtC
               * (1.0f - __expf(-yp / 11.0f)
                  - (yp / 11.0f) * __expf(-yp / 3.0f));
}

/// @brief d(u+)/d(y+) of the Reichardt profile (for the Newton derivative).
__device__ __forceinline__ float reichardtDuPlus(float yp) {
    return 1.0f / (1.0f + kWallModelKappa * yp)
         + kWallModelReichardtC
               * ((1.0f / 11.0f) * __expf(-yp / 11.0f)
                  - (1.0f / 11.0f) * __expf(-yp / 3.0f)
                  + (yp / 33.0f) * __expf(-yp / 3.0f));
}

/// @brief Solve u_t = u_tau * u+(y_s u_tau / nu) for u_tau by Newton's
/// method. g(u_tau) = u_tau u+(y+) - u_t is monotone increasing (u+ > 0,
/// du+/dy+ > 0), so the iteration is globally well-behaved; six iterations
/// take any sane seed to float precision.
/// @param ut   Tangential speed at the sample point (> cutoff).
/// @param ys   Sample wall distance in cells.
/// @param nu   Molecular lattice viscosity.
/// @param seed Previous u_tau (warm start) or <= 0 for a fresh seed.
__device__ float solveUTau(float ut, float ys, float nu, float seed) {
    // Fresh seed: the larger of a log-layer-typical fraction of u_t and the
    // exact viscous-sublayer solution u_tau = sqrt(nu u_t / y) — whichever
    // regime the sample sits in, the seed lands within Newton's basin.
    float utau = (seed > 0.0f)
        ? seed
        : fmaxf(0.04f * ut, sqrtf(nu * ut / ys));
#pragma unroll
    for (int it = 0; it < 6; ++it) {
        const float yp = fmaxf(ys * utau / nu, 1e-8f);
        const float up = reichardtUPlus(yp);
        const float g  = utau * up - ut;
        // dg/du_tau = u+ + y+ du+/dy+ (chain rule through y+ = ys u_tau/nu).
        const float dg = up + yp * reichardtDuPlus(yp);
        utau -= g / fmaxf(dg, 1e-6f);
        utau = fmaxf(utau, 0.0f);
    }
    return utau;
}

/**
 * @brief Unpadded index of the cell the pull link @p q of wall cell @p cell
 *        bounces off (x - c_q), the z span wrapped (periodic ghosts mirror
 *        the opposite real plane). A listed cell is plain fluid, so x - c_x
 *        and y - c_y stay inside the grid; only z can leave it.
 */
__device__ __forceinline__ long long wallNeighbour(long long cell, int q, int nx,
                                                   long long nxny, long long ncells) {
    long long n = cell - (wm_cx[q] + static_cast<long long>(nx) * wm_cy[q]
                          + nxny * wm_cz[q]);
    if (n < 0) n += ncells;
    else if (n >= ncells) n -= ncells;
    return n;
}

/// @brief The update kernel: one thread per listed wall cell.
__global__ void wallModelUpdateKernel(WallCellListView list,
                                      const FPop* __restrict__ f,
                                      long long ncellsPad, long long nxny,
                                      int nx, long long ncells,
                                      std::uint16_t* __restrict__ uwx,
                                      std::uint16_t* __restrict__ uwy,
                                      std::uint16_t* __restrict__ uwz,
                                      WallModelParams p,
                                      WallModelDeviceStats* __restrict__ stats,
                                      WallSlipView base) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= list.count) return;

    // The law of the wall's viscosity: the physical one when the caller
    // gives it (WallModelParams::nuLaw), else the grid's own (the app).
    const float nuLaw = (p.nuLaw > 0.0f) ? p.nuLaw : p.nuLat;

    const long long cell = list.cellIdx[i];
    const float nX = list.normalX[i];
    const float nY = list.normalY[i];
    const float nZ = list.normalZ[i];

    // ---- the wall's own velocity (zero for the app's still walls) --------
    // A moving ground or a rotor surface: the law of the wall describes the
    // flow RELATIVE to the wall. The own velocity lives on the solid cells
    // (WallSlipView), one per link; the flow is measured against their mean
    // over this cell's solid links, and the balance below takes each link's
    // own value, so a cell between a moving ground and a still body sees
    // each wall at its own speed.
    const std::uint32_t mask = list.linkMask[i];
    const bool moving = base.uwx && base.uwy && base.uwz;
    float vbx = 0.0f, vby = 0.0f, vbz = 0.0f;
    if (moving) {
        int links = 0;
#pragma unroll
        for (int q = 1; q < kQ; ++q) {
            if (!(mask & (1u << q))) continue;
            const long long ns = wallNeighbour(cell, q, nx, nxny, ncells);
            vbx += __half2float(__ushort_as_half(base.uwx[ns]));
            vby += __half2float(__ushort_as_half(base.uwy[ns]));
            vbz += __half2float(__ushort_as_half(base.uwz[ns]));
            ++links;
        }
        if (links > 0) {
            const float inv = 1.0f / static_cast<float>(links);
            vbx *= inv; vby *= inv; vbz *= inv;
        }
    }

    // ---- moments at the sample cell (padded index = unpadded + nx*ny) -----
    const long long ps = list.sampleIdx[i] + nxny;
    float rho = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float fq = load_f(f, static_cast<long long>(q) * ncellsPad + ps);
        rho += fq;
        jx += wm_cx[q] * fq;
        jy += wm_cy[q] * fq;
        jz += wm_cz[q] * fq;
    }
    rho = fmaxf(rho, 0.05f); // same floor as the collision kernel
    const float inv = 1.0f / rho;
    // Velocity relative to the wall (the wall's own velocity is zero for a
    // still wall, which leaves the app's arithmetic exactly as it was).
    const float ux = jx * inv - vbx, uy = jy * inv - vby, uz = jz * inv - vbz;

    // ---- tangential projection -------------------------------------------
    const float un = ux * nX + uy * nY + uz * nZ;
    const float tx = ux - un * nX;
    const float ty = uy - un * nY;
    const float tz = uz - un * nZ;
    const float ut = sqrtf(tx * tx + ty * ty + tz * tz);

    // Stagnation / separation / reattachment: no meaningful tangential flow,
    // no meaningful equilibrium wall law. Zero the state so the cell behaves
    // as plain no-slip bounce-back until the flow re-attaches over it.
    if (ut < p.utCutoff) {
        list.uTau[i] = 0.0f;
        // Plain (moving-wall) bounce-back: no slip; each link keeps its own
        // wall's velocity from the solid cell it touches.
        uwx[cell] = 0;
        uwy[cell] = 0;
        uwz[cell] = 0;
        return;
    }
    float itx = tx / ut, ity = ty / ut, itz = tz / ut;
    // ---- a slip that stays in every face the cell touches -----------------
    // The tangent comes from the cell's averaged normal. On a flat wall it
    // lies in the wall. In a concave corner or a groove the averaged normal
    // is a diagonal, and the tangent leans into one of the faces: its Ladd
    // term then pushes momentum into that face every step, a push nothing
    // takes back (the RC car's pockets between its boards ran to the
    // velocity limiter against a wall). With faceTangentSlip, a cell that
    // touches faces on two or three axes (its axis links, q = 1..6, solid
    // along more than one axis) drops the slip's components along each of
    // those axes, so the slip runs along the corner's edge. A flat wall
    // (one axis) and a convex edge (no axis link) keep their tangent as it
    // was. A slip with less than a fifth of its length left gets no slip.
    const bool faceX = (mask & ((1u << 1) | (1u << 2))) != 0;
    const bool faceY = (mask & ((1u << 3) | (1u << 4))) != 0;
    const bool faceZ = (mask & ((1u << 5) | (1u << 6))) != 0;
    if (p.faceTangentSlip && (int(faceX) + int(faceY) + int(faceZ)) >= 2) {
        if (faceX) itx = 0.0f;
        if (faceY) ity = 0.0f;
        if (faceZ) itz = 0.0f;
        const float tn = sqrtf(itx * itx + ity * ity + itz * itz);
        if (!(tn > 0.2f)) {
            list.uTau[i] = 0.0f;
            uwx[cell] = 0;
            uwy[cell] = 0;
            uwz[cell] = 0;
            return;
        }
        itx /= tn; ity /= tn; itz /= tn;
    }

    // ---- friction velocity: Newton on Reichardt, EMA against the stored
    // value so the u_tau <-> u_w feedback loop cannot ring ------------------
    const float prev = list.uTau[i];
    const float solved = solveUTau(ut, list.sampleDist[i], nuLaw, prev);
    const float utau = (prev > 0.0f)
        ? prev + p.emaAlpha * (solved - prev)
        : solved;
    list.uTau[i] = utau;

    // ---- iMEM slip velocity: the balance is LINEAR in u_w ----------------
    // Plain moving-wall bounce-back hands the wall, per solid link q' (the
    // OUTGOING direction; our mask stores pull directions, so q' = opp(q)
    // and c_q' = -c_q):  (c_q' . t) (2 f*_q' - 6 w (c_q' . u_w)).
    // Summed: F_t = M0 - u_w D. Setting F_t = rho u_tau^2 A_w (the modeled
    // shear force on this cell's stair-step area) and solving for u_w needs
    // no iteration — and no eddy viscosity, the property that makes iMEM fit
    // this solver (Asmuth et al. 2021).
    // On a moving wall each link carries V_b,q + u_w t (its own wall's
    // velocity, read from the solid cell, plus this cell's slip), so each
    // link also carries the wall's own Ladd term -6 w (c_q' . V_b,q); it
    // goes into M0 and the balance stays linear in the slip alone.
    float m0 = 0.0f, dcoef = 0.0f;
    const long long pc = cell + nxny;
    // rho_w of the Ladd term (1 for the app; the cell's own density when the
    // stream-collide uses it, WallModelParams::wallDensityLocal).
    float rw = 1.0f;
    if (p.wallDensityLocal) {
        rw = 0.0f;
#pragma unroll
        for (int q = 0; q < kQ; ++q)
            rw += load_f(f, static_cast<long long>(q) * ncellsPad + pc);
        rw = fmaxf(rw, 0.05f);
    }
#pragma unroll
    for (int q = 1; q < kQ; ++q) {
        if (!(mask & (1u << q))) continue;
        const int o = wm_opp[q]; // outgoing direction, c_o = -c_q
        const float ct = -(wm_cx[q] * itx + wm_cy[q] * ity + wm_cz[q] * itz);
        const float fo =
            load_f(f, static_cast<long long>(o) * ncellsPad + pc);
        // c_o . V_b,q with c_o = -c_q (zero on a still wall).
        float lbx = 0.0f, lby = 0.0f, lbz = 0.0f;
        if (moving) {
            const long long ns = wallNeighbour(cell, q, nx, nxny, ncells);
            lbx = __half2float(__ushort_as_half(base.uwx[ns]));
            lby = __half2float(__ushort_as_half(base.uwy[ns]));
            lbz = __half2float(__ushort_as_half(base.uwz[ns]));
        }
        const float cvb = -(wm_cx[q] * lbx + wm_cy[q] * lby + wm_cz[q] * lbz);
        m0 += (2.0f * fo - 6.0f * wm_w[q] * rw * cvb) * ct;
        dcoef += 6.0f * wm_w[q] * rw * ct * ct;
    }

    // Stair-step area of the cell's wall facet: a 45-degree facet exposes
    // sqrt(2) the axis-aligned area, and the normal encodes exactly that.
    const float maxN = fmaxf(fabsf(nX), fmaxf(fabsf(nY), fabsf(nZ)));
    const float aw = 1.0f / fmaxf(maxN, 0.1f);

    float uw = 0.0f;
    if (dcoef > 1e-6f) {
        // Target the modeled stress with the SIGN of the current exchange:
        // the wall model rescales the wall friction, never reverses it.
        const float target = rho * utau * utau * aw;
        const float sgn = (m0 >= 0.0f) ? 1.0f : -1.0f;
        uw = (m0 - sgn * target) / dcoef;
    }

    // Low-y+ fade: below kWallModelFadeY0 the sublayer is resolved and the
    // resolved stress is already right — the model steps aside instead of
    // imposing its (coarser) estimate of the same number. Linear ramp to
    // full strength at kWallModelFadeY1.
    const float ypSample = list.sampleDist[i] * utau / nuLaw;
    const float fade = fminf(fmaxf((ypSample - kWallModelFadeY0)
                                       / (kWallModelFadeY1 - kWallModelFadeY0),
                                   0.0f), 1.0f);
    uw *= fade;

    // Safety clamp: the slip is a numerical device, not a physical velocity;
    // letting it approach the sample speed (or the collision limiter's cap)
    // would mean the model is fighting the resolved flow.
    const float cap = fminf(0.5f * ut, 0.5f * kMaxSimSpeed);
    const float uwClamped = fminf(fmaxf(uw, -cap), cap);

    // Stored: the tangential slip alone, on the fluid cell; the walls' own
    // velocities stay on their solid cells (WallSlipView).
    uwx[cell] = __half_as_ushort(__float2half_rn(uwClamped * itx));
    uwy[cell] = __half_as_ushort(__float2half_rn(uwClamped * ity));
    uwz[cell] = __half_as_ushort(__float2half_rn(uwClamped * itz));

    // ---- UI diagnostics ----------------------------------------------------
    const float yplus = list.sampleDist[i] * utau / nuLaw;
    atomicAdd(&stats->sumYplus, yplus);
    atomicMax(&stats->maxYplusBits, __float_as_int(fmaxf(yplus, 0.0f)));
    atomicAdd(&stats->activeCells, 1);
    if (uwClamped != uw) atomicAdd(&stats->clampedCells, 1);
}

} // namespace

cudaError_t launchWallModelUpdate(WallCellListView list,
                                  DeviceLatticeView lattice,
                                  std::uint16_t* uwx, std::uint16_t* uwy,
                                  std::uint16_t* uwz,
                                  const WallModelParams& params,
                                  WallModelDeviceStats* d_stats,
                                  cudaStream_t stream,
                                  WallSlipView base) {
    if (list.count <= 0 || !list.cellIdx || !list.uTau || !lattice.f
        || !uwx || !uwy || !uwz || !d_stats)
        return cudaErrorInvalidValue;
    // The base must not alias the output: listed cells are rewritten as
    // base + slip, which would compound across updates on shared storage.
    if (base.active() && (base.uwx == uwx || base.uwy == uwy || base.uwz == uwz))
        return cudaErrorInvalidValue;

    // Stats are per-update; the wrapper owns the zeroing.
    if (auto err = cudaMemsetAsync(d_stats, 0, sizeof(WallModelDeviceStats),
                                   stream);
        err != cudaSuccess)
        return err;

    const long long nxny =
        static_cast<long long>(lattice.dims.nx) * lattice.dims.ny;
    const unsigned int blocks =
        static_cast<unsigned int>((list.count + kBlock - 1) / kBlock);
    wallModelUpdateKernel<<<blocks, kBlock, 0, stream>>>(
        list, lattice.f, lattice.dims.paddedCellCount(), nxny,
        lattice.dims.nx, lattice.dims.cellCount(),
        uwx, uwy, uwz, params, d_stats, base);
    return cudaGetLastError();
}

} // namespace foilcfd
