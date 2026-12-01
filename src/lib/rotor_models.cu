// FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
/**
 * @file rotor_models.cu
 * @brief Device side of the rotor models (see rotor_models.cuh for the
 *        method, its sources and the contracts).
 *
 * Three kernels, all on sparse lists, none of them on the dense grid:
 *   - diskForcingKernel: one thread per forced cell of a disk, a fixed force
 *     times the ramp, added by the exact difference method;
 *   - alForcesKernel:    one thread per actuator point: sample, polar, force;
 *   - alSpreadKernel:    one thread per cell of a line's swept annulus, the
 *     points staged through shared memory, Gaussian sum, exact difference.
 * Every write to a cell on the first or last z plane is mirrored into its
 * z-ghost copy, because the solver refreshed the ghosts before the hook ran.
 */
#include "rotor_models.cuh"

#include <cuda_runtime.h>

namespace foilcfd {
namespace lib {
namespace {

// ===========================================================================
// Device copies of the frozen D3Q19 tables (lbm_core.cuh). The populations
// this file reads and writes are indexed by them, so a compile-time check
// guards the copy, as in body_kernels.cu.
// ===========================================================================
__constant__ int   rm_cx[kQ] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
__constant__ int   rm_cy[kQ] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
__constant__ int   rm_cz[kQ] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
__constant__ float rm_w[kQ] = {
    1.0f / 3.0f,
    1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f};

/// @brief Compile-time comparison of the local tables against the frozen ones.
constexpr bool rmTablesMatch() {
    constexpr int cx[kQ] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
    constexpr int cy[kQ] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
    constexpr int cz[kQ] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
    for (int q = 0; q < kQ; ++q)
        if (cx[q] != kCx[q] || cy[q] != kCy[q] || cz[q] != kCz[q]) return false;
    return true;
}
static_assert(rmTablesMatch(), "rotor_models.cu lattice tables drifted from lbm_core.cuh");

/// Threads per block everywhere in this file (the spread kernel's shared
/// staging is sized by it).
constexpr int kRmBlock = 256;

/// Raw flag byte of a plain fluid cell (frozen alongside CellFlag).
constexpr std::uint8_t kRmFluid = static_cast<std::uint8_t>(CellFlag::Fluid);

/// pi in single precision.
constexpr float kRmPi = 3.14159265358979323846f;

/// The Gaussian is cut at this many widths: exp(-9) = 1.2e-4 of the peak.
constexpr float kRmCutWidths = 3.0f;

/// @brief Blocks for @p n threads.
inline unsigned int rmBlocks(long long n) {
    return static_cast<unsigned int>((n + kRmBlock - 1) / kRmBlock);
}

/// @brief Padded index of the z-ghost copy of an unpadded @p cell, or -1
/// when the cell is not on the first or last z plane. Ghost z = nz mirrors
/// real z = 0 and ghost z = -1 mirrors real z = nz - 1 (lbm_core.cuh, the
/// padded layout); padded index = cell + nxny for a real cell.
__device__ __forceinline__ long long ghostOf(long long cell, long long nxny, int nz) {
    const long long z = cell / nxny;
    if (z == 0) return cell + nxny + nxny * static_cast<long long>(nz);
    if (z == static_cast<long long>(nz) - 1) return cell + nxny - nxny * static_cast<long long>(nz);
    return -1;
}

// ===========================================================================
// The exact difference method on one cell (Kupershtokh et al. 2009):
//   f_q += feq_q(rho, u + F / rho) - feq_q(rho, u)
// with feq the solver's second-order form (lbm_core.cu equilibrium19):
//   feq_q = w_q rho (1 + cu + cu^2 / 2 - usq),  cu = 3 c.u,  usq = 1.5 u.u.
// The difference carries no mass (sum_q is zero) and momentum exactly F.
// ===========================================================================
__device__ __forceinline__ void addExactDifference(FPop* __restrict__ f, long long ncellsPad,
                                                   long long pc, long long ghostPc, float fx,
                                                   float fy, float fz) {
    // ---- moments of the post-collision populations (= the collision's) ----
    float fp[kQ];
    float rho = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        fp[q] = load_f(f, static_cast<long long>(q) * ncellsPad + pc);
        rho += fp[q];
        jx += rm_cx[q] * fp[q];
        jy += rm_cy[q] * fp[q];
        jz += rm_cz[q] * fp[q];
    }
    // Same density floor as the stream-collide, so 1/rho stays bounded.
    rho = fmaxf(rho, 0.05f);
    const float inv = 1.0f / rho;
    const float ux = jx * inv, uy = jy * inv, uz = jz * inv;
    // ---- the velocity after the force's step -------------------------------
    const float vx = ux + fx * inv, vy = uy + fy * inv, vz = uz + fz * inv;
    const float usq0 = 1.5f * (ux * ux + uy * uy + uz * uz);
    const float usq1 = 1.5f * (vx * vx + vy * vy + vz * vz);
    // ---- add the equilibrium's change, direction by direction --------------
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float cu0 = 3.0f * (rm_cx[q] * ux + rm_cy[q] * uy + rm_cz[q] * uz);
        const float cu1 = 3.0f * (rm_cx[q] * vx + rm_cy[q] * vy + rm_cz[q] * vz);
        // cu1^2 - cu0^2 as a product of sum and difference: no cancellation
        // of two nearly equal squares.
        const float d = rm_w[q] * rho
                      * ((cu1 - cu0) + 0.5f * (cu1 - cu0) * (cu1 + cu0) - (usq1 - usq0));
        const float nv = fp[q] + d;
        store_f(f, static_cast<long long>(q) * ncellsPad + pc, nv);
        if (ghostPc >= 0) store_f(f, static_cast<long long>(q) * ncellsPad + ghostPc, nv);
    }
}

// ===========================================================================
// Actuator disk: a fixed force per listed cell, times the ramp.
// ===========================================================================
__global__ void diskForcingKernel(FPop* __restrict__ f, const std::uint8_t* __restrict__ flagsPad,
                                  ForcedCellsView cells, float scale, long long ncellsPad,
                                  long long nxny, int nz) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cells.count) return;
    const long long cell = cells.cell[i];
    const long long pc = cell + nxny;
    // A cell a moving body has swept over is solid this step: no force.
    if (flagsPad[pc] != kRmFluid) return;
    addExactDifference(f, ncellsPad, pc, ghostOf(cell, nxny, nz), scale * cells.fx[i],
                       scale * cells.fy[i], scale * cells.fz[i]);
}

// ===========================================================================
// Actuator line helpers.
// ===========================================================================

/// @brief Section polar at angle of attack @p alpha [rad].
///
/// Before stall (|alpha - alpha0| <= stallZ): Cl = clAlpha (alpha - alpha0)
/// held within +-clMax, Cd = cd0 + k Cl^2. Past stall, Viterna & Corrigan
/// (1982), with the angle measured from zero lift and mirrored for negative
/// stall:
///   Cl = A1 sin 2a + A2 cos^2 a / sin a,   Cd = B1 sin^2 a + B2 cos a,
/// continuous with the pre-stall curve at the stall angle (the host sets
/// A1, A2, B1, B2 so). Past 90 degrees from zero lift (reversed flow) the
/// 90-degree values hold: Cl 0, Cd = B1 = Cd_max.
__device__ __forceinline__ void polarAt(const AlPoint& p, float alpha, float& cl, float& cd) {
    float az = alpha - p.alpha0;
    // Wrap into (-pi, pi]: the inflow angle can sweep all the way round.
    if (az > kRmPi) az -= 2.0f * kRmPi;
    else if (az < -kRmPi) az += 2.0f * kRmPi;
    const float a = fabsf(az);
    if (a <= p.stallZ) {
        cl = fminf(fmaxf(p.clAlpha * az, -p.clMax), p.clMax);
        cd = p.cd0 + p.k * cl * cl;
        return;
    }
    // Post-stall branch, mirrored about zero lift for negative angles.
    const float av = fminf(a, 0.5f * kRmPi);
    const float sa = sinf(av), ca = cosf(av); // sa > 0: av > stallZ > 0
    const float sgn = az < 0.0f ? -1.0f : 1.0f;
    cl = sgn * (p.vA1 * 2.0f * sa * ca + p.vA2 * ca * ca / sa);
    cd = p.vB1 * sa * sa + p.vB2 * ca;
}

/// @brief Blade-b unit vectors at blade angle @p angle: radial er and the
/// direction of motion em (= spin x tangential).
__device__ __forceinline__ void bladeFrame(const AlGeometry& g, float angle, int b, float er[3],
                                           float em[3]) {
    const float psi = angle + 2.0f * kRmPi * static_cast<float>(b) / static_cast<float>(g.blades);
    float s, c;
    sincosf(psi, &s, &c);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        er[k] = c * g.e1[k] + s * g.e2[k];
        // e_theta = axis x e_r = -sin(psi) e1 + cos(psi) e2 (e2 = axis x e1).
        em[k] = g.spin * (-s * g.e1[k] + c * g.e2[k]);
    }
}

/// @brief The line's own force density at lattice point (x, y, z) from the
/// point forces @p force at blade angle @p angle (lattice units, Gaussian
/// regularized).
__device__ void lineForceDensity(const AlGeometry& g, float angle, const AlPoint* __restrict__ pts,
                                 const float2* __restrict__ force, float x, float y, float z,
                                 float out[3]) {
    out[0] = out[1] = out[2] = 0.0f;
    const float eps = g.epsilon;
    const float cut2 = kRmCutWidths * kRmCutWidths * eps * eps;
    const float invEps2 = 1.0f / (eps * eps);
    const float norm = 1.0f / (eps * eps * eps * kRmPi * sqrtf(kRmPi));
    for (int b = 0; b < g.blades; ++b) {
        float er[3], em[3];
        bladeFrame(g, angle, b, er, em);
        for (int k = 0; k < g.perBlade; ++k) {
            const float r = pts[k].r;
            const float dx = x - (g.center[0] + r * er[0]);
            const float dy = y - (g.center[1] + r * er[1]);
            const float dz = z - (g.center[2] + r * er[2]);
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= cut2) continue;
            const float2 fp = force[b * g.perBlade + k];
            const float w = norm * __expf(-d2 * invEps2);
#pragma unroll
            for (int q = 0; q < 3; ++q) out[q] += w * (fp.x * g.axis[q] + fp.y * em[q]);
        }
    }
}

// ===========================================================================
// Actuator line: point forces. One thread per point.
// ===========================================================================
__global__ void alForcesKernel(DeviceLatticeView v, AlGeometry g, float angle, float omega,
                               const AlPoint* __restrict__ pts, const float2* __restrict__ prev,
                               float2* __restrict__ next) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = g.blades * g.perBlade;
    if (i >= total) return;
    const int b = i / g.perBlade;
    const int k = i - b * g.perBlade;
    const AlPoint p = pts[k];

    // ---- where the point is, and its frame -------------------------------
    float er[3], em[3];
    bladeFrame(g, angle, b, er, em);
    const float px = g.center[0] + p.r * er[0];
    const float py = g.center[1] + p.r * er[1];
    const float pz = g.center[2] + p.r * er[2];

    // ---- trilinear velocity over the 8 cell centres around the point -------
    // Cell (i, j, k) has its centre at (i + 0.5, j + 0.5, k + 0.5). Only
    // plain fluid corners count; their weights are renormalized.
    const int nx = v.dims.nx, ny = v.dims.ny, nz = v.dims.nz;
    const long long nxny = static_cast<long long>(nx) * ny;
    const long long ncellsPad = nxny * (static_cast<long long>(nz) + 2);
    const float gx = px - 0.5f, gy = py - 0.5f, gz = pz - 0.5f;
    const int x0 = static_cast<int>(floorf(gx));
    const int y0 = static_cast<int>(floorf(gy));
    const int z0 = static_cast<int>(floorf(gz));
    const float tx = gx - static_cast<float>(x0);
    const float ty = gy - static_cast<float>(y0);
    const float tz = gz - static_cast<float>(z0);
    float acc[3] = {0.0f, 0.0f, 0.0f};
    float wsum = 0.0f;
    for (int c = 0; c < 8; ++c) {
        const int dxi = c & 1, dyi = (c >> 1) & 1, dzi = (c >> 2) & 1;
        const int cx = x0 + dxi, cy = y0 + dyi;
        int cz = z0 + dzi;
        const float w = (dxi ? tx : 1.0f - tx) * (dyi ? ty : 1.0f - ty) * (dzi ? tz : 1.0f - tz);
        if (!(w > 0.0f)) continue;
        if (cx < 0 || cx >= nx || cy < 0 || cy >= ny) continue;
        const int czUnwrapped = cz;
        if (cz < 0 || cz >= nz) {
            if (!g.periodicZ) continue;
            cz = (cz % nz + nz) % nz;
        }
        const long long cell = static_cast<long long>(cx) + static_cast<long long>(nx) * cy + nxny * cz;
        const long long pc = cell + nxny;
        if (v.flags[pc] != kRmFluid) continue;
        // Moments of the post-collision populations.
        float rho = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const float fq = load_f(v.f, static_cast<long long>(q) * ncellsPad + pc);
            rho += fq;
            jx += rm_cx[q] * fq;
            jy += rm_cy[q] * fq;
            jz += rm_cz[q] * fq;
        }
        rho = fmaxf(rho, 0.05f);
        // The exact difference method's physical velocity adds half the
        // force density over density; the line's own force is the part of
        // it known here (the previous update's, at today's angle).
        float fd[3];
        lineForceDensity(g, angle, pts, prev, cx + 0.5f, cy + 0.5f, czUnwrapped + 0.5f, fd);
        acc[0] += w * (jx + 0.5f * fd[0]) / rho;
        acc[1] += w * (jy + 0.5f * fd[1]) / rho;
        acc[2] += w * (jz + 0.5f * fd[2]) / rho;
        wsum += w;
    }
    float u[3] = {0.0f, 0.0f, 0.0f};
    if (wsum > 0.0f)
        for (int q = 0; q < 3; ++q) u[q] = acc[q] / wsum;

    // ---- velocities seen by the section ------------------------------------
    // Vn: air through the rotor plane toward -axis (the flow a thrusting
    // rotor draws). Vt: the blade's own speed along its motion less the
    // air's swirl along it.
    const float va = u[0] * g.axis[0] + u[1] * g.axis[1] + u[2] * g.axis[2];
    const float vm = u[0] * em[0] + u[1] * em[1] + u[2] * em[2];
    const float vn = -va;
    const float vt = omega * g.spin * p.r - vm;
    const float w2 = vn * vn + vt * vt;
    const float wmag = sqrtf(w2);
    if (!(wmag > 1e-9f) || !(p.dr > 0.0f) || !(p.chord > 0.0f)) {
        next[i] = make_float2(0.0f, 0.0f);
        return;
    }

    // ---- polar --------------------------------------------------------------
    const float phi = atan2f(vn, vt);
    float cl, cd;
    polarAt(p, p.twist - phi, cl, cd);
    if (g.tipCorrection) {
        // Shen et al. (2005): F1 multiplies lift and drag; 0 at the tip.
        float f1 = 0.0f;
        if (p.r > 0.0f && p.r < g.tipRadius) {
            const float sphi = fmaxf(fabsf(vn) / wmag, 1e-4f);
            const float arg = g.shenG * static_cast<float>(g.blades) * (g.tipRadius - p.r)
                            / (2.0f * p.r * sphi);
            f1 = (2.0f / kRmPi) * acosf(fminf(__expf(-arg), 1.0f));
        }
        cl *= f1;
        cd *= f1;
    }

    // ---- forces: on the blade, then the reaction on the air ----------------
    // Dynamic pressure on the lattice's reference density (1); chord and
    // span in cells, so q * Cl is a lattice force (momentum per step).
    const float qdyn = 0.5f * w2 * p.chord * p.dr;
    const float lift = qdyn * cl, drag = qdyn * cd;
    const float cosphi = vt / wmag, sinphi = vn / wmag;
    // On the blade: along +axis L cos(phi) - D sin(phi), along the motion
    // -(L sin(phi) + D cos(phi)). The air gets the opposite.
    const float faAir = -(lift * cosphi - drag * sinphi);
    const float fmAir = lift * sinphi + drag * cosphi;
    next[i] = make_float2(faAir, fmAir);
}

// ===========================================================================
// Actuator line: spread. One thread per listed cell; the points (position
// and force vector at this angle) are staged through shared memory in tiles
// of a block.
// ===========================================================================
__global__ void alSpreadKernel(FPop* __restrict__ f, const std::uint8_t* __restrict__ flagsPad,
                               GridDims dims, AlGeometry g, float angle,
                               const AlPoint* __restrict__ pts, const float2* __restrict__ force,
                               float scale, const long long* __restrict__ cells, int count) {
    __shared__ float sp[kRmBlock * 6];
    const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
    const long long ncellsPad = nxny * (static_cast<long long>(dims.nz) + 2);
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool active = i < count;

    // ---- this thread's cell centre ------------------------------------------
    long long cell = 0;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    if (active) {
        cell = cells[i];
        const long long zc = cell / nxny;
        const long long rem = cell - zc * nxny;
        const long long yc = rem / dims.nx;
        const long long xc = rem - yc * dims.nx;
        x = static_cast<float>(xc) + 0.5f;
        y = static_cast<float>(yc) + 0.5f;
        z = static_cast<float>(zc) + 0.5f;
    }

    // ---- Gaussian sum over every point, tile by tile -----------------------
    const float eps = g.epsilon;
    const float cut2 = kRmCutWidths * kRmCutWidths * eps * eps;
    const float invEps2 = 1.0f / (eps * eps);
    const int total = g.blades * g.perBlade;
    float F[3] = {0.0f, 0.0f, 0.0f};
    for (int base = 0; base < total; base += kRmBlock) {
        const int j = base + static_cast<int>(threadIdx.x);
        if (j < total) {
            const int b = j / g.perBlade;
            const int k = j - b * g.perBlade;
            float er[3], em[3];
            bladeFrame(g, angle, b, er, em);
            const float r = pts[k].r;
            const float2 fp = force[j];
            float* s = &sp[threadIdx.x * 6];
            for (int q = 0; q < 3; ++q) {
                s[q] = g.center[q] + r * er[q];
                s[3 + q] = fp.x * g.axis[q] + fp.y * em[q];
            }
        }
        __syncthreads();
        const int m = min(kRmBlock, total - base);
        if (active) {
            for (int t = 0; t < m; ++t) {
                const float* s = &sp[t * 6];
                const float dx = x - s[0], dy = y - s[1], dz = z - s[2];
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 >= cut2) continue;
                const float w = __expf(-d2 * invEps2);
                F[0] += w * s[3];
                F[1] += w * s[4];
                F[2] += w * s[5];
            }
        }
        __syncthreads(); // the tile is read before the next one overwrites it
    }
    if (!active) return;

    // ---- apply ---------------------------------------------------------------
    const long long pc = cell + nxny;
    if (flagsPad[pc] != kRmFluid) return;
    const float norm = scale / (eps * eps * eps * kRmPi * sqrtf(kRmPi));
    const float fx = F[0] * norm, fy = F[1] * norm, fz = F[2] * norm;
    if (fx == 0.0f && fy == 0.0f && fz == 0.0f) return; // outside every point's reach
    addExactDifference(f, ncellsPad, pc, ghostOf(cell, nxny, dims.nz), fx, fy, fz);
}

} // namespace

// ===========================================================================
// Host wrappers: validate cheaply, launch, return the launch status.
// ===========================================================================

cudaError_t launchDiskForcing(DeviceLatticeView fresh, ForcedCellsView cells, float scale,
                              cudaStream_t stream) {
    if (cells.count <= 0 || !(scale != 0.0f)) return cudaSuccess; // nothing to add
    if (!fresh.f || !fresh.flags || !cells.cell || !cells.fx || !cells.fy || !cells.fz
        || fresh.dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    const long long nxny = static_cast<long long>(fresh.dims.nx) * fresh.dims.ny;
    diskForcingKernel<<<rmBlocks(cells.count), kRmBlock, 0, stream>>>(
        fresh.f, fresh.flags, cells, scale, fresh.dims.paddedCellCount(), nxny, fresh.dims.nz);
    return cudaGetLastError();
}

cudaError_t launchActuatorLineForces(DeviceLatticeView fresh, AlGeometry geo, float angle,
                                     float omega, const AlPoint* pts, const float2* forcePrev,
                                     float2* forceNext, cudaStream_t stream) {
    const long long total = static_cast<long long>(geo.blades) * geo.perBlade;
    if (total <= 0) return cudaSuccess;
    if (!fresh.f || !fresh.flags || !pts || !forcePrev || !forceNext || forcePrev == forceNext
        || !(geo.epsilon > 0.0f) || fresh.dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    alForcesKernel<<<rmBlocks(total), kRmBlock, 0, stream>>>(fresh, geo, angle, omega, pts,
                                                             forcePrev, forceNext);
    return cudaGetLastError();
}

cudaError_t launchActuatorLineSpread(DeviceLatticeView fresh, AlGeometry geo, float angle,
                                     const AlPoint* pts, const float2* force, float scale,
                                     const long long* cells, int cellCount,
                                     cudaStream_t stream) {
    if (cellCount <= 0 || geo.blades <= 0 || geo.perBlade <= 0 || !(scale != 0.0f))
        return cudaSuccess;
    if (!fresh.f || !fresh.flags || !pts || !force || !cells || !(geo.epsilon > 0.0f)
        || fresh.dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    alSpreadKernel<<<rmBlocks(cellCount), kRmBlock, 0, stream>>>(
        fresh.f, fresh.flags, fresh.dims, geo, angle, pts, force, scale, cells, cellCount);
    return cudaGetLastError();
}

} // namespace lib
} // namespace foilcfd
