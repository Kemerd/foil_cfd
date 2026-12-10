/**
 * @file body_kernels.cu
 * @brief Implementations of the headless library's device kernels (see
 *        body_kernels.cuh for the contracts).
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 */
#include "body_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace foilcfd {
namespace lib {
namespace {

// ===========================================================================
// Device copies of the frozen D3Q19 tables. They must match lbm_core.cuh
// exactly (the populations this file reads are indexed by them). A static
// check against the host tables guards the copy.
// ===========================================================================
__constant__ int   c_cx[kQ] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
__constant__ int   c_cy[kQ] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
__constant__ int   c_cz[kQ] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
__constant__ float c_w[kQ] = {
    1.0f / 3.0f,
    1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f};

/// @brief Compile-time comparison of the local tables against the frozen ones.
constexpr bool tablesMatch() {
    constexpr int cx[kQ] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
    constexpr int cy[kQ] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1};
    constexpr int cz[kQ] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1};
    for (int q = 0; q < kQ; ++q)
        if (cx[q] != kCx[q] || cy[q] != kCy[q] || cz[q] != kCz[q]) return false;
    return true;
}
static_assert(tablesMatch(), "body_kernels.cu lattice tables drifted from lbm_core.cuh");

/// Threads per block everywhere in this file.
constexpr int kBlock = 256;

/// Raw flag bytes (frozen alongside CellFlag).
constexpr std::uint8_t kFluid = static_cast<std::uint8_t>(CellFlag::Fluid);
constexpr std::uint8_t kSolid = static_cast<std::uint8_t>(CellFlag::Solid);

/// @brief Blocks for @p n threads.
inline unsigned int blocksFor(long long n) {
    return static_cast<unsigned int>((n + kBlock - 1) / kBlock);
}

/// @brief Real cell count of a grid, device side (GridDims' own helpers are
/// host-only inlines in lbm_core.cuh).
__device__ __forceinline__ long long cellsOf(const GridDims& d) {
    return static_cast<long long>(d.nx) * d.ny * d.nz;
}

/// @brief Load-slot index of an owner byte, or -1 for "not a body".
__device__ __forceinline__ int slotOf(std::uint8_t owner) {
    if (owner == kOwnerGround) return kMaxBodies;
    if (owner >= 1 && owner <= kMaxBodies) return owner - 1;
    return -1;
}

/// @brief Unpadded linear index with optional z wrap; -1 when out of range.
__device__ __forceinline__ long long cellIndex(int x, int y, int z, int nx,
                                               int ny, int nz, bool periodicZ) {
    if (x < 0 || x >= nx || y < 0 || y >= ny) return -1;
    if (z < 0 || z >= nz) {
        if (!periodicZ) return -1;
        z = (z + nz) % nz;
    }
    return static_cast<long long>(x)
         + static_cast<long long>(nx) * (y + static_cast<long long>(ny) * z);
}

/// @brief Decode one half-bit wall-velocity component (0 when absent).
__device__ __forceinline__ float halfAt(const std::uint16_t* p, long long i) {
    return p ? __half2float(__ushort_as_half(p[i])) : 0.0f;
}

/// @brief One wall link's velocities as the step used them.
struct CellWall {
    float ux = 0.0f, uy = 0.0f, uz = 0.0f; ///< The wall's own velocity.
    float tx = 0.0f, ty = 0.0f, tz = 0.0f; ///< rho_w * (wall + modelled slip).
};

/**
 * @brief The velocities of ONE wall link, from fluid cell @p cell to the
 *        solid cell @p n, exactly as the stream-collide read them.
 *
 * The field layout is WallSlipView's (lbm_core.cuh): a solid cell carries
 * its wall's own velocity, a fluid cell the wall model's slip. So the link's
 * own velocity is uw[n], and the total its Ladd term used is ut[n] + ut[cell]
 * when the wall model keeps its own field (ut: own on the solid cells, slip
 * on the fluid ones), else the own velocity alone. The total is scaled by
 * the cell's own density, the sum of this buffer's populations at the cell,
 * exactly what the next pull multiplies by (LBMSolver::setWallNumerics);
 * @p rwCache holds that sum once a link of the cell needed it (< 0: not yet).
 * @param n Unpadded index of the solid cell the link bounces off.
 */
__device__ __forceinline__ CellWall linkWall(const FPop* __restrict__ f,
                                             long long ncellsPad, long long pc,
                                             long long cell, long long n,
                                             const std::uint16_t* uwx,
                                             const std::uint16_t* uwy,
                                             const std::uint16_t* uwz,
                                             const std::uint16_t* utx,
                                             const std::uint16_t* uty,
                                             const std::uint16_t* utz,
                                             float& rwCache) {
    CellWall w;
    w.ux = halfAt(uwx, n); w.uy = halfAt(uwy, n); w.uz = halfAt(uwz, n);
    const bool split = utx && uty && utz;
    w.tx = split ? halfAt(utx, n) + halfAt(utx, cell) : w.ux;
    w.ty = split ? halfAt(uty, n) + halfAt(uty, cell) : w.uy;
    w.tz = split ? halfAt(utz, n) + halfAt(utz, cell) : w.uz;
    // Read only where a wall velocity exists (most wall links sit still).
    if (w.tx != 0.0f || w.ty != 0.0f || w.tz != 0.0f) {
        if (rwCache < 0.0f) {
            float rw = 0.0f;
            for (int k = 0; k < kQ; ++k)
                rw += load_f(f, static_cast<long long>(k) * ncellsPad + pc);
            rwCache = fmaxf(rw, 0.05f);
        }
        w.tx *= rwCache; w.ty *= rwCache; w.tz *= rwCache;
    }
    return w;
}

/// @brief Gauge, Galilean-invariant momentum one wall link carries off the
/// wall per step (Wen et al. 2014):
///   dP = c (2 (f - w) - k) - u_w k,   k = 6 w (c . u_t),
/// measured against the fluid at rest (f -> f - w, rho0 = 1): the reference
/// pressure rho0 cs^2 pushes on every wall link, sums to zero over a closed
/// body, but not over an open surface such as the ground layer, a body cut
/// by the domain edge, or the floor ends at the inlet and outlet. Gauge
/// pressure is what a load means, so the constant is taken out link by
/// link. k is the Ladd term the step actually used (u_t: wall + slip, so the
/// modelled wall shear is in the exchange) while the Galilean term keeps the
/// wall's physical velocity: Wen's correction is -u_w (f_q - f_q~) and
/// f_q - f_q~ = k.
/// @param fq Post-collision population of direction q leaving toward the wall.
__device__ __forceinline__ void linkMomentum(int q, float fq, const CellWall& w,
                                             float& px, float& py, float& pz) {
    const float k  = 6.0f * c_w[q] * (c_cx[q] * w.tx + c_cy[q] * w.ty + c_cz[q] * w.tz);
    const float fg = 2.0f * (fq - c_w[q]) - k;
    px = c_cx[q] * fg - w.ux * k;
    py = c_cy[q] * fg - w.uy * k;
    pz = c_cz[q] * fg - w.uz * k;
}

/// @brief Closest point on triangle (a, b, c) to p, squared distance
/// (Ericson, Real-Time Collision Detection, 5.1.5).
__device__ float pointTriDist2(const float* t, float px, float py, float pz) {
    const float ax = t[0], ay = t[1], az = t[2];
    const float abx = t[3] - ax, aby = t[4] - ay, abz = t[5] - az;
    const float acx = t[6] - ax, acy = t[7] - ay, acz = t[8] - az;
    const float apx = px - ax, apy = py - ay, apz = pz - az;
    float qx, qy, qz;
    const float d1 = abx * apx + aby * apy + abz * apz;
    const float d2 = acx * apx + acy * apy + acz * apz;
    if (d1 <= 0.0f && d2 <= 0.0f) { qx = ax; qy = ay; qz = az; }
    else {
        const float bpx = px - t[3], bpy = py - t[4], bpz = pz - t[5];
        const float d3 = abx * bpx + aby * bpy + abz * bpz;
        const float d4 = acx * bpx + acy * bpy + acz * bpz;
        if (d3 >= 0.0f && d4 <= d3) { qx = t[3]; qy = t[4]; qz = t[5]; }
        else {
            const float vc = d1 * d4 - d3 * d2;
            if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
                const float v = d1 / (d1 - d3);
                qx = ax + v * abx; qy = ay + v * aby; qz = az + v * abz;
            } else {
                const float cpx = px - t[6], cpy = py - t[7], cpz = pz - t[8];
                const float d5 = abx * cpx + aby * cpy + abz * cpz;
                const float d6 = acx * cpx + acy * cpy + acz * cpz;
                if (d6 >= 0.0f && d5 <= d6) { qx = t[6]; qy = t[7]; qz = t[8]; }
                else {
                    const float vb = d5 * d2 - d1 * d6;
                    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
                        const float w = d2 / (d2 - d6);
                        qx = ax + w * acx; qy = ay + w * acy; qz = az + w * acz;
                    } else {
                        const float va = d3 * d6 - d5 * d4;
                        if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
                            const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                            qx = t[3] + w * (t[6] - t[3]);
                            qy = t[4] + w * (t[7] - t[4]);
                            qz = t[5] + w * (t[8] - t[5]);
                        } else {
                            const float den = 1.0f / fmaxf(va + vb + vc, 1e-30f);
                            const float v = vb * den, w = vc * den;
                            qx = ax + abx * v + acx * w;
                            qy = ay + aby * v + acy * w;
                            qz = az + abz * v + acz * w;
                        }
                    }
                }
            }
        }
    }
    const float dx = px - qx, dy = py - qy, dz = pz - qz;
    return dx * dx + dy * dy + dz * dz;
}

// ===========================================================================
// Rigid triangle map: v' = pivot + R (v - pivot) - shift. One thread per
// vertex. The rotor path runs it every re-voxelization (a few thousand
// vertices), so it is a single trivially parallel pass.
// ===========================================================================
__global__ void mapTrianglesKernel(const float* __restrict__ src,
                                   float* __restrict__ dst, long long nVerts,
                                   RigidMap m) {
    const long long v = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v >= nVerts) return;
    const float px = src[3 * v + 0] - m.pivot[0];
    const float py = src[3 * v + 1] - m.pivot[1];
    const float pz = src[3 * v + 2] - m.pivot[2];
    dst[3 * v + 0] = m.pivot[0] + m.r[0] * px + m.r[1] * py + m.r[2] * pz - m.shift[0];
    dst[3 * v + 1] = m.pivot[1] + m.r[3] * px + m.r[4] * py + m.r[5] * pz - m.shift[1];
    dst[3 * v + 2] = m.pivot[2] + m.r[6] * px + m.r[7] * py + m.r[8] * pz - m.shift[2];
}

// ===========================================================================
// Sub-box stamp: the voxelizer filled a small grid hugging one body; copy its
// Solid cells into the full grid with the body's owner byte.
// ===========================================================================
__global__ void stampOwnerKernel(const std::uint8_t* __restrict__ sub, CellBox box,
                                 std::uint8_t* __restrict__ flags,
                                 std::uint8_t* __restrict__ ownerMap,
                                 GridDims dims, std::uint8_t owner) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= box.cells()) return;
    if (sub[i] != kSolid) return; // overwhelmingly common: empty sub cell
    // Sub-box coordinates -> full-grid coordinates.
    const int sx = box.nx(), sy = box.ny();
    const int lz = static_cast<int>(i / (static_cast<long long>(sx) * sy));
    const long long rem = i - static_cast<long long>(lz) * sx * sy;
    const int ly = static_cast<int>(rem / sx);
    const int lx = static_cast<int>(rem - static_cast<long long>(ly) * sx);
    const int x = box.x0 + lx, y = box.y0 + ly, z = box.z0 + lz;
    if (x < 0 || x >= dims.nx || y < 0 || y >= dims.ny || z < 0 || z >= dims.nz)
        return;
    const long long c = static_cast<long long>(x)
                      + static_cast<long long>(dims.nx) * (y + static_cast<long long>(dims.ny) * z);
    // Only plain fluid converts: inlet/outlet/slip markers and earlier
    // solids (ground, other bodies) keep their flag and owner.
    if (flags[c] != kFluid) return;
    flags[c] = kSolid;
    ownerMap[c] = owner;
}

// ===========================================================================
// Prescribed wall velocity, stored on the SOLID cells (WallSlipView,
// lbm_core.cuh): every solid cell of a moving owner gets that owner's rigid
// velocity at its wetted surface, so each bounce-back link reads the
// velocity of the very wall it touches. The earlier layout kept one mean per
// FLUID cell, and a cell bordering two walls that move differently (a still
// chassis one cell above a moving road) handed both walls half the road's
// speed: the Ladd term then put mass in or took it out at every corner of
// the still wall, and the gap under the chassis sat at many times the
// dynamic pressure (FoilCFD lowre-fix: a plate one cell over a moving
// ground lifted at 11 q A, 0.1 q A over a still ground).
//
// Where on the solid cell: the half-way bounce-back wall sits at the link
// midpoints, so the surface point is the mean of the midpoints of the cell's
// links to plain fluid (cell centre + c_q / 2). A rigid velocity is linear
// in position, so this is the mean of the link-midpoint velocities, the
// quantity the old per-fluid-cell mean was built from, taken over the solid
// side instead. A solid cell with no fluid neighbour is never read; it gets
// its centre's velocity so the field stays defined.
// ===========================================================================
/// @brief The rigid wall velocity of one SOLID cell (x, y, z) of an owner
/// with motion @p m: u = v + omega x r at the mean of the cell's wetted link
/// midpoints (see the block comment above), times @p ramp unless the owner
/// runs on a prescribed schedule (OwnerMotion::unramped). Shared by the full
/// field build and the per-box refresh of the moving bodies, so both write
/// the same number for the same cell.
__device__ __forceinline__ void solidWallVelocity(const std::uint8_t* __restrict__ flags,
                                                  int x, int y, int z, const GridDims& dims,
                                                  bool periodicZ, const OwnerMotion& m,
                                                  float ramp, float& vx, float& vy,
                                                  float& vz) {
    // ---- mean offset of the wetted link midpoints from the cell centre ----
    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    int wet = 0;
#pragma unroll
    for (int q = 1; q < kQ; ++q) {
        const long long n = cellIndex(x + c_cx[q], y + c_cy[q], z + c_cz[q],
                                      dims.nx, dims.ny, dims.nz, periodicZ);
        if (n < 0 || flags[n] != kFluid) continue;
        ox += 0.5f * c_cx[q];
        oy += 0.5f * c_cy[q];
        oz += 0.5f * c_cz[q];
        ++wet;
    }
    if (wet > 0) {
        const float inv = 1.0f / static_cast<float>(wet);
        ox *= inv; oy *= inv; oz *= inv;
    }
    // ---- surface point in lattice coordinates (cell centres at +0.5),
    //      relative to the owner's rotation axis point ----
    const float rx = x + 0.5f + ox - m.point[0];
    const float ry = y + 0.5f + oy - m.point[1];
    const float rz = z + 0.5f + oz - m.point[2];
    // ---- u = v + omega x r; a scheduled body is never scaled by the ramp ----
    const float s = (m.unramped != 0.0f) ? 1.0f : ramp;
    vx = s * (m.vel[0] + m.omega[1] * rz - m.omega[2] * ry);
    vy = s * (m.vel[1] + m.omega[2] * rx - m.omega[0] * rz);
    vz = s * (m.vel[2] + m.omega[0] * ry - m.omega[1] * rx);
}

__global__ void wallVelocityKernel(const std::uint8_t* __restrict__ flags,
                                   const std::uint8_t* __restrict__ ownerMap,
                                   const OwnerMotion* __restrict__ motions,
                                   float ramp, GridDims dims, bool periodicZ,
                                   std::uint16_t* __restrict__ uwx,
                                   std::uint16_t* __restrict__ uwy,
                                   std::uint16_t* __restrict__ uwz) {
    const long long cell = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long ncells = cellsOf(dims);
    if (cell >= ncells) return;

    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
    // Only a solid with an owner moves; fluid cells, boundary markers and
    // unowned (static) solids keep zero, so the wall model's slip on the
    // fluid cells starts from nothing and a still wall stays still.
    const int slot = (flags[cell] == kSolid) ? slotOf(ownerMap[cell]) : -1;
    if (slot >= 0) {
        const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
        const int z = static_cast<int>(cell / nxny);
        const long long rem = cell - static_cast<long long>(z) * nxny;
        const int y = static_cast<int>(rem / dims.nx);
        const int x = static_cast<int>(rem - static_cast<long long>(y) * dims.nx);
        solidWallVelocity(flags, x, y, z, dims, periodicZ, motions[slot], ramp, vx, vy, vz);
    }
    // Every cell is written (zero where no moving wall) so a re-voxelized
    // rotor never leaves a stale velocity behind on a cell it left.
    uwx[cell] = __half_as_ushort(__float2half_rn(vx));
    uwy[cell] = __half_as_ushort(__float2half_rn(vy));
    uwz[cell] = __half_as_ushort(__float2half_rn(vz));
}

// ===========================================================================
// Per-box wall velocity refresh of the scheduled bodies. Between two
// re-voxelizations a scheduled body's cells stand still while its speed
// follows the schedule, so only its own solid cells need their velocity
// again: one thread per cell of the body's box, a write only where the
// cell is a solid of a refreshed owner. The fluid cells' slip (the wall
// model's) and every other wall are left exactly as they were.
// ===========================================================================
__global__ void wallVelocityBoxKernel(const std::uint8_t* __restrict__ flags,
                                      const std::uint8_t* __restrict__ ownerMap,
                                      const OwnerMotion* __restrict__ motions,
                                      unsigned long long slotMask, float ramp, CellBox box,
                                      GridDims dims, bool periodicZ,
                                      std::uint16_t* __restrict__ uwx,
                                      std::uint16_t* __restrict__ uwy,
                                      std::uint16_t* __restrict__ uwz,
                                      std::uint16_t* __restrict__ utx,
                                      std::uint16_t* __restrict__ uty,
                                      std::uint16_t* __restrict__ utz) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= box.cells()) return;
    // ---- box coordinates -> grid coordinates ----
    const int sx = box.nx(), sy = box.ny();
    const int lz = static_cast<int>(i / (static_cast<long long>(sx) * sy));
    const long long rem = i - static_cast<long long>(lz) * sx * sy;
    const int ly = static_cast<int>(rem / sx);
    const int lx = static_cast<int>(rem - static_cast<long long>(ly) * sx);
    const int x = box.x0 + lx, y = box.y0 + ly, z = box.z0 + lz;
    if (x < 0 || x >= dims.nx || y < 0 || y >= dims.ny || z < 0 || z >= dims.nz) return;
    const long long cell = static_cast<long long>(x)
                         + static_cast<long long>(dims.nx) * (y + static_cast<long long>(dims.ny) * z);
    if (flags[cell] != kSolid) return;
    const int slot = slotOf(ownerMap[cell]);
    // ---- only the owners asked for (a body slot, never the ground) ----
    if (slot < 0 || slot >= kMaxBodies || !((slotMask >> slot) & 1ULL)) return;
    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
    solidWallVelocity(flags, x, y, z, dims, periodicZ, motions[slot], ramp, vx, vy, vz);
    const std::uint16_t hx = __half_as_ushort(__float2half_rn(vx));
    const std::uint16_t hy = __half_as_ushort(__float2half_rn(vy));
    const std::uint16_t hz = __half_as_ushort(__float2half_rn(vz));
    uwx[cell] = hx; uwy[cell] = hy; uwz[cell] = hz;
    // ---- with the wall model, the solid cells of the field the step reads
    //      carry the walls' own velocity too (WallSlipView) ----
    if (utx && uty && utz) { utx[cell] = hx; uty[cell] = hy; utz[cell] = hz; }
}

// ===========================================================================
// Equilibrium + non-equilibrium refill of the cells a moving body uncovers
// (Caiazzo 2008, eq. 26). One thread per cell of the body's box; nearly all
// return at once (only the one-cell layer the body just left does work).
// The solver's own refill (launchApplyFlagEdits) has already put the
// averaged neighbour equilibrium there; this replaces it with the boundary
// velocity's equilibrium plus a neighbour's non-equilibrium part, which keeps
// the refilled node's stress instead of resetting it to zero at every
// re-voxelization.
// ===========================================================================

/// @brief D3Q19 equilibrium, the same polynomial as the solver's
/// (lbm_core.cu equilibrium19): w rho (1 + 3 c.u + 4.5 (c.u)^2 - 1.5 u.u).
__device__ __forceinline__ void feq19(float rho, float ux, float uy, float uz, float out[kQ]) {
    const float usq = 1.5f * (ux * ux + uy * uy + uz * uz);
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        const float cu = 3.0f * (c_cx[q] * ux + c_cy[q] * uy + c_cz[q] * uz);
        out[q] = c_w[q] * rho * (1.0f + cu + 0.5f * cu * cu - usq);
    }
}

__global__ void refillUncoveredKernel(FPop* __restrict__ f, long long ncellsPad,
                                      const std::uint8_t* __restrict__ flags,
                                      const std::uint8_t* __restrict__ prevOwner,
                                      const std::uint8_t* __restrict__ ownerMap,
                                      CellBox box, std::uint8_t owner, OwnerMotion m,
                                      GridDims dims, bool periodicZ,
                                      unsigned long long* __restrict__ count) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= box.cells()) return;
    const int sx = box.nx(), sy = box.ny();
    const int lz = static_cast<int>(i / (static_cast<long long>(sx) * sy));
    const long long rem = i - static_cast<long long>(lz) * sx * sy;
    const int ly = static_cast<int>(rem / sx);
    const int lx = static_cast<int>(rem - static_cast<long long>(ly) * sx);
    const int x = box.x0 + lx, y = box.y0 + ly, z = box.z0 + lz;
    if (x < 0 || x >= dims.nx || y < 0 || y >= dims.ny || z < 0 || z >= dims.nz) return;
    const long long cell = static_cast<long long>(x)
                         + static_cast<long long>(dims.nx) * (y + static_cast<long long>(dims.ny) * z);
    // ---- only a cell this owner held before the swap and that is fluid now ----
    if (prevOwner[cell] != owner || flags[cell] != kFluid) return;
    const long long nxny = static_cast<long long>(dims.nx) * dims.ny;

    // ---- the neighbours: the walls' side (s, toward the solid cells), the
    //      density of those that were fluid before the swap, and the
    //      extrapolation link c_ex furthest from the walls ----
    float sxw = 0.0f, syw = 0.0f, szw = 0.0f;
    float rhoSum = 0.0f;
    int   oldFluid = 0;
    // Each old-fluid neighbour's index and its link, for the c_ex choice.
    long long nbr[kQ];
    int       nbrQ[kQ];
    for (int q = 1; q < kQ; ++q) {
        const long long n = cellIndex(x + c_cx[q], y + c_cy[q], z + c_cz[q],
                                      dims.nx, dims.ny, dims.nz, periodicZ);
        if (n < 0) continue;
        const std::uint8_t fl = flags[n];
        if (fl == kSolid) {
            sxw += c_cx[q]; syw += c_cy[q]; szw += c_cz[q];
            continue;
        }
        // Plain fluid now AND before: no owner then (a solid always has one),
        // so a cell another body uncovered in the same swap is passed over.
        if (fl != kFluid || prevOwner[n] != 0) continue;
        float r = 0.0f;
#pragma unroll
        for (int p = 0; p < kQ; ++p) r += load_f(f, static_cast<long long>(p) * ncellsPad + n + nxny);
        rhoSum += r;
        nbr[oldFluid] = n;
        nbrQ[oldFluid] = q;
        ++oldFluid;
    }
    if (oldFluid == 0) return; // enclosed: the solver's own refill stands

    // ---- c_ex: the old-fluid link most opposite the walls (normalized, so a
    //      diagonal link does not win on its length alone); with no wall in
    //      reach (s = 0) the first such neighbour ----
    int best = 0;
    float bestScore = -3.4e38f;
    for (int k = 0; k < oldFluid; ++k) {
        const int q = nbrQ[k];
        const float len = (q <= 6) ? 1.0f : 1.41421356f;
        const float score = -(c_cx[q] * sxw + c_cy[q] * syw + c_cz[q] * szw) / len;
        if (score > bestScore) { bestScore = score; best = k; }
    }
    const long long ne = nbr[best];

    // ---- the extrapolation neighbour's moments and its non-equilibrium part ----
    float fn[kQ];
    float rn = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
#pragma unroll
    for (int p = 0; p < kQ; ++p) {
        fn[p] = load_f(f, static_cast<long long>(p) * ncellsPad + ne + nxny);
        rn += fn[p];
        jx += c_cx[p] * fn[p]; jy += c_cy[p] * fn[p]; jz += c_cz[p] * fn[p];
    }
    rn = fmaxf(rn, 0.05f);
    float feqN[kQ];
    feq19(rn, jx / rn, jy / rn, jz / rn, feqN);

    // ---- the boundary velocity at the cell centre: the body's rigid motion ----
    const float rx = x + 0.5f - m.point[0];
    const float ry = y + 0.5f - m.point[1];
    const float rz = z + 0.5f - m.point[2];
    const float ubx = m.vel[0] + m.omega[1] * rz - m.omega[2] * ry;
    const float uby = m.vel[1] + m.omega[2] * rx - m.omega[0] * rz;
    const float ubz = m.vel[2] + m.omega[0] * ry - m.omega[1] * rx;
    const float rhoT = fmaxf(rhoSum / static_cast<float>(oldFluid), 0.05f);
    float feqB[kQ];
    feq19(rhoT, ubx, uby, ubz, feqB);

    // ---- f = f_eq(rho~, u_B) + f_neq(x + c_ex), into the buffer the next pull reads ----
    const long long pc = cell + nxny;
#pragma unroll
    for (int p = 0; p < kQ; ++p)
        store_f(f, static_cast<long long>(p) * ncellsPad + pc, feqB[p] + (fn[p] - feqN[p]));
    atomicAdd(count, 1ULL);
}

// ===========================================================================
// Per-owner momentum exchange. One thread per real cell; block-level
// accumulation in shared memory per load slot (float, shared atomics), then
// one double atomic per touched slot entry per block.
// ===========================================================================
__global__ void bodyLoadsKernel(const FPop* __restrict__ f,
                                const std::uint8_t* __restrict__ flagsPad,
                                const std::uint8_t* __restrict__ ownerMap,
                                const std::uint16_t* __restrict__ uwx,
                                const std::uint16_t* __restrict__ uwy,
                                const std::uint16_t* __restrict__ uwz,
                                const std::uint16_t* __restrict__ utx,
                                const std::uint16_t* __restrict__ uty,
                                const std::uint16_t* __restrict__ utz,
                                const float* __restrict__ refs, GridDims dims,
                                bool periodicZ, double* __restrict__ out) {
    __shared__ float acc[kLoadSlots * kLoadStride];
    for (int i = threadIdx.x; i < kLoadSlots * kLoadStride; i += blockDim.x)
        acc[i] = 0.0f;
    __syncthreads();

    const long long cell = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long ncells = cellsOf(dims);
    const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
    const long long ncellsPad = static_cast<long long>(dims.nx) * dims.ny * (dims.nz + 2);
    if (cell < ncells && flagsPad[cell + nxny] == kFluid) {
        const int z = static_cast<int>(cell / nxny);
        const long long rem = cell - static_cast<long long>(z) * nxny;
        const int y = static_cast<int>(rem / dims.nx);
        const int x = static_cast<int>(rem - static_cast<long long>(y) * dims.nx);
        float rw = -1.0f; // the cell's density, read once a moving link needs it
        for (int q = 1; q < kQ; ++q) {
            const long long n = cellIndex(x + c_cx[q], y + c_cy[q], z + c_cz[q],
                                          dims.nx, dims.ny, dims.nz, periodicZ);
            if (n < 0 || flagsPad[n + nxny] != kSolid) continue;
            const int slot = slotOf(ownerMap[n]);
            if (slot < 0) continue;
            // The link's own wall velocity and the total the step used.
            const CellWall w = linkWall(f, ncellsPad, cell + nxny, cell, n, uwx, uwy, uwz,
                                        utx, uty, utz, rw);
            float px, py, pz;
            linkMomentum(q, load_f(f, static_cast<long long>(q) * ncellsPad + cell + nxny), w,
                         px, py, pz);
            // Arm from the slot's reference point to the link midpoint.
            const float ax = x + 0.5f + 0.5f * c_cx[q] - refs[3 * slot + 0];
            const float ay = y + 0.5f + 0.5f * c_cy[q] - refs[3 * slot + 1];
            const float az = z + 0.5f + 0.5f * c_cz[q] - refs[3 * slot + 2];
            float* a = &acc[slot * kLoadStride];
            atomicAdd(&a[0], px);
            atomicAdd(&a[1], py);
            atomicAdd(&a[2], pz);
            atomicAdd(&a[3], ay * pz - az * py);
            atomicAdd(&a[4], az * px - ax * pz);
            atomicAdd(&a[5], ax * py - ay * px);
            atomicAdd(&a[6], 1.0f);
        }
    }
    __syncthreads();
    // Fold the block's partials into the double accumulator; only slots the
    // block actually touched (link count > 0) cost global atomics.
    for (int s = threadIdx.x; s < kLoadSlots; s += blockDim.x) {
        const float* a = &acc[s * kLoadStride];
        if (a[6] == 0.0f) continue;
        for (int k = 0; k < kLoadStride; ++k)
            atomicAdd(&out[s * kLoadStride + k], static_cast<double>(a[k]));
    }
}

// ===========================================================================
// Per-triangle surface forces: every wall link of one owner goes to the
// triangle nearest its midpoint, taken back to the placed pose first.
//
// The search is the dear part. A bucket is kTriBucket cells wide whatever
// the mesh, so on a coarse grid a finely meshed part lies whole inside the
// 27 buckets around any of its links, and one link reads every triangle of
// the part: a few threads each walk thousands of triangles while the rest
// of the card waits for them. A still body's links and their triangles are
// geometry, so they are searched once into a list (mapSurfaceLinksKernel)
// and every later snapshot only walks the list (linkForcesKernel). A rotor's
// links map through its present angle, which moves every step, so a rotor
// keeps the search in its snapshot (surfaceForcesKernel).
// ===========================================================================

/// @brief The triangle of @p g nearest the point (@p bx, @p by, @p bz)
/// (lattice cells, placed pose) among the 27 buckets around the point's
/// bucket; the lowest index wins a tie. -1 when those buckets hold none.
__device__ int nearestTriangle(const TriGridView& g, float bx, float by, float bz) {
    const int gx = static_cast<int>(floorf((bx - g.origin[0]) / g.bucket));
    const int gy = static_cast<int>(floorf((by - g.origin[1]) / g.bucket));
    const int gz = static_cast<int>(floorf((bz - g.origin[2]) / g.bucket));
    int best = -1;
    float bestD = 3.4e38f;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int cx = gx + dx, cy = gy + dy, cz = gz + dz;
                if (cx < 0 || cy < 0 || cz < 0 || cx >= g.n[0] || cy >= g.n[1] || cz >= g.n[2])
                    continue;
                const long long bkt = cx + static_cast<long long>(g.n[0]) * (cy + static_cast<long long>(g.n[1]) * cz);
                for (int i = g.start[bkt]; i < g.start[bkt + 1]; ++i) {
                    const int t = g.ids[i];
                    const float d = pointTriDist2(g.tris + 9LL * t, bx, by, bz);
                    if (d < bestD || (d == bestD && t < best)) { bestD = d; best = t; }
                }
            }
    return best;
}

/// @brief Count one owner's wall links (fluid cell, direction) into
/// @p count: the size the link list needs before it is filled.
__global__ void countSurfaceLinksKernel(const std::uint8_t* __restrict__ flagsPad,
                                        const std::uint8_t* __restrict__ ownerMap,
                                        GridDims dims, bool periodicZ, std::uint8_t owner,
                                        unsigned long long* __restrict__ count) {
    const long long cell = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long ncells = cellsOf(dims);
    if (cell >= ncells) return;
    const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
    if (flagsPad[cell + nxny] != kFluid) return;
    const int z = static_cast<int>(cell / nxny);
    const long long rem = cell - static_cast<long long>(z) * nxny;
    const int y = static_cast<int>(rem / dims.nx);
    const int x = static_cast<int>(rem - static_cast<long long>(y) * dims.nx);
    unsigned long long mine = 0;
    for (int q = 1; q < kQ; ++q) {
        const long long n = cellIndex(x + c_cx[q], y + c_cy[q], z + c_cz[q],
                                      dims.nx, dims.ny, dims.nz, periodicZ);
        if (n < 0 || flagsPad[n + nxny] != kSolid || ownerMap[n] != owner) continue;
        ++mine;
    }
    // One atomic per cell that touches the body, none for the rest of the grid.
    if (mine > 0) atomicAdd(count, mine);
}

/// @brief Fill one owner's link list: each wall link with the triangle
/// nearest its midpoint, found exactly as surfaceForcesKernel finds it (the
/// same midpoint arithmetic through @p back, the same search). Links past
/// @p capacity are counted and not written; counters[0] is the links seen,
/// counters[1] those with no triangle in reach.
__global__ void mapSurfaceLinksKernel(const std::uint8_t* __restrict__ flagsPad,
                                      const std::uint8_t* __restrict__ ownerMap,
                                      GridDims dims, bool periodicZ, std::uint8_t owner,
                                      RigidMap back, TriGridView g,
                                      SurfaceLink* __restrict__ links, long long capacity,
                                      unsigned long long* __restrict__ counters) {
    const long long cell = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long ncells = cellsOf(dims);
    if (cell >= ncells) return;
    const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
    if (flagsPad[cell + nxny] != kFluid) return;
    const int z = static_cast<int>(cell / nxny);
    const long long rem = cell - static_cast<long long>(z) * nxny;
    const int y = static_cast<int>(rem / dims.nx);
    const int x = static_cast<int>(rem - static_cast<long long>(y) * dims.nx);
    for (int q = 1; q < kQ; ++q) {
        const long long n = cellIndex(x + c_cx[q], y + c_cy[q], z + c_cz[q],
                                      dims.nx, dims.ny, dims.nz, periodicZ);
        if (n < 0 || flagsPad[n + nxny] != kSolid || ownerMap[n] != owner) continue;
        // Link midpoint back to the placed pose: v' = pivot + R (v - pivot),
        // term for term as surfaceForcesKernel writes it, so the two agree
        // on the triangle to the last bit.
        const float mx = x + 0.5f + 0.5f * c_cx[q] - back.pivot[0];
        const float my = y + 0.5f + 0.5f * c_cy[q] - back.pivot[1];
        const float mz = z + 0.5f + 0.5f * c_cz[q] - back.pivot[2];
        const float* r = back.r;
        // The shift (zero for a still body and a rotor) takes a scheduled
        // body's slide d back out: v' = pivot + R (v - pivot) - shift.
        const float bx = back.pivot[0] + r[0] * mx + r[1] * my + r[2] * mz - back.shift[0];
        const float by = back.pivot[1] + r[3] * mx + r[4] * my + r[5] * mz - back.shift[1];
        const float bz = back.pivot[2] + r[6] * mx + r[7] * my + r[8] * mz - back.shift[2];
        const int best = nearestTriangle(g, bx, by, bz);
        if (best < 0) atomicAdd(&counters[1], 1ULL);
        // A slot of its own for every link; the order is the threads' and
        // means nothing (the sums it feeds are atomic adds either way).
        const unsigned long long slot = atomicAdd(&counters[0], 1ULL);
        if (slot >= static_cast<unsigned long long>(capacity)) continue;
        SurfaceLink l;
        l.cell = cell;
        l.tri = best;
        l.q = q;
        links[slot] = l;
    }
}

/// @brief One snapshot from a link list: each listed link's momentum
/// exchange, as surfaceForcesKernel computes it for a body that has not
/// turned, added to its triangle. One thread per link.
__global__ void linkForcesKernel(const FPop* __restrict__ f,
                                 const std::uint16_t* __restrict__ uwx,
                                 const std::uint16_t* __restrict__ uwy,
                                 const std::uint16_t* __restrict__ uwz,
                                 const std::uint16_t* __restrict__ utx,
                                 const std::uint16_t* __restrict__ uty,
                                 const std::uint16_t* __restrict__ utz,
                                 GridDims dims, bool periodicZ,
                                 const SurfaceLink* __restrict__ links, long long count,
                                 float* __restrict__ out, long long triangles) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const SurfaceLink l = links[i];
    const long long ncells = cellsOf(dims);
    // A list entry is only as good as the build that wrote it: an index out
    // of the grid, a direction out of the lattice or a triangle out of the
    // body (none in reach is -1) is passed over, never read through.
    if (l.cell < 0 || l.cell >= ncells || l.q < 1 || l.q >= kQ || l.tri < 0 || l.tri >= triangles) return;
    const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
    const long long ncellsPad = static_cast<long long>(dims.nx) * dims.ny * (dims.nz + 2);
    const int z = static_cast<int>(l.cell / nxny);
    const long long rem = l.cell - static_cast<long long>(z) * nxny;
    const int y = static_cast<int>(rem / dims.nx);
    const int x = static_cast<int>(rem - static_cast<long long>(y) * dims.nx);
    const long long n = cellIndex(x + c_cx[l.q], y + c_cy[l.q], z + c_cz[l.q],
                                  dims.nx, dims.ny, dims.nz, periodicZ);
    if (n < 0) return;
    float rw = -1.0f; // the cell's density, read when a moving link needs it
    // The link's own wall velocity and the total the step used.
    const CellWall w = linkWall(f, ncellsPad, l.cell + nxny, l.cell, n, uwx, uwy, uwz,
                                utx, uty, utz, rw);
    float px, py, pz;
    linkMomentum(l.q, load_f(f, static_cast<long long>(l.q) * ncellsPad + l.cell + nxny), w,
                 px, py, pz);
    atomicAdd(&out[3LL * l.tri + 0], px);
    atomicAdd(&out[3LL * l.tri + 1], py);
    atomicAdd(&out[3LL * l.tri + 2], pz);
}

__global__ void surfaceForcesKernel(const FPop* __restrict__ f,
                                    const std::uint8_t* __restrict__ flagsPad,
                                    const std::uint8_t* __restrict__ ownerMap,
                                    const std::uint16_t* __restrict__ uwx,
                                    const std::uint16_t* __restrict__ uwy,
                                    const std::uint16_t* __restrict__ uwz,
                                    const std::uint16_t* __restrict__ utx,
                                    const std::uint16_t* __restrict__ uty,
                                    const std::uint16_t* __restrict__ utz,
                                    GridDims dims, bool periodicZ, std::uint8_t owner,
                                    RigidMap back, TriGridView g,
                                    float* __restrict__ out,
                                    unsigned long long* __restrict__ unmapped) {
    const long long cell = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long ncells = cellsOf(dims);
    if (cell >= ncells) return;
    const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
    if (flagsPad[cell + nxny] != kFluid) return;
    const long long ncellsPad = static_cast<long long>(dims.nx) * dims.ny * (dims.nz + 2);
    const int z = static_cast<int>(cell / nxny);
    const long long rem = cell - static_cast<long long>(z) * nxny;
    const int y = static_cast<int>(rem / dims.nx);
    const int x = static_cast<int>(rem - static_cast<long long>(y) * dims.nx);
    float rw = -1.0f; // the cell's density, read once a moving link needs it
    for (int q = 1; q < kQ; ++q) {
        const long long n = cellIndex(x + c_cx[q], y + c_cy[q], z + c_cz[q],
                                      dims.nx, dims.ny, dims.nz, periodicZ);
        if (n < 0 || flagsPad[n + nxny] != kSolid || ownerMap[n] != owner) continue;
        // The link's own wall velocity and the total the step used.
        const CellWall w = linkWall(f, ncellsPad, cell + nxny, cell, n, uwx, uwy, uwz,
                                    utx, uty, utz, rw);
        float px, py, pz;
        linkMomentum(q, load_f(f, static_cast<long long>(q) * ncellsPad + cell + nxny), w,
                     px, py, pz);
        // Link midpoint and force, back to the placed pose: v' = pivot + R (v - pivot).
        const float mx = x + 0.5f + 0.5f * c_cx[q] - back.pivot[0];
        const float my = y + 0.5f + 0.5f * c_cy[q] - back.pivot[1];
        const float mz = z + 0.5f + 0.5f * c_cz[q] - back.pivot[2];
        const float* r = back.r;
        // The shift (zero for a still body and a rotor) takes a scheduled
        // body's slide d back out: v' = pivot + R (v - pivot) - shift.
        const float bx = back.pivot[0] + r[0] * mx + r[1] * my + r[2] * mz - back.shift[0];
        const float by = back.pivot[1] + r[3] * mx + r[4] * my + r[5] * mz - back.shift[1];
        const float bz = back.pivot[2] + r[6] * mx + r[7] * my + r[8] * mz - back.shift[2];
        const float fx = r[0] * px + r[1] * py + r[2] * pz;
        const float fy = r[3] * px + r[4] * py + r[5] * pz;
        const float fz = r[6] * px + r[7] * py + r[8] * pz;
        // Nearest triangle among the buckets around the midpoint's bucket.
        const int best = nearestTriangle(g, bx, by, bz);
        if (best < 0) {
            atomicAdd(unmapped, 1ULL);
            continue;
        }
        atomicAdd(&out[3LL * best + 0], fx);
        atomicAdd(&out[3LL * best + 1], fy);
        atomicAdd(&out[3LL * best + 2], fz);
    }
}

// ===========================================================================
// Box gathers for field reads (x fastest in the destination).
// ===========================================================================
__global__ void gatherBoxFKernel(const float* __restrict__ src, GridDims dims,
                                 CellBox box, float* __restrict__ dst) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= box.cells()) return;
    const int bx = box.nx(), by = box.ny();
    const int lz = static_cast<int>(i / (static_cast<long long>(bx) * by));
    const long long rem = i - static_cast<long long>(lz) * bx * by;
    const int ly = static_cast<int>(rem / bx);
    const int lx = static_cast<int>(rem - static_cast<long long>(ly) * bx);
    const long long c = static_cast<long long>(box.x0 + lx)
                      + static_cast<long long>(dims.nx)
                            * ((box.y0 + ly) + static_cast<long long>(dims.ny) * (box.z0 + lz));
    dst[i] = src[c];
}

__global__ void gatherSolidKernel(const std::uint8_t* __restrict__ flags,
                                  const std::uint8_t* __restrict__ ownerMap,
                                  GridDims dims, CellBox box, float* __restrict__ dst) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= box.cells()) return;
    const int bx = box.nx(), by = box.ny();
    const int lz = static_cast<int>(i / (static_cast<long long>(bx) * by));
    const long long rem = i - static_cast<long long>(lz) * bx * by;
    const int ly = static_cast<int>(rem / bx);
    const int lx = static_cast<int>(rem - static_cast<long long>(ly) * bx);
    const long long c = static_cast<long long>(box.x0 + lx)
                      + static_cast<long long>(dims.nx)
                            * ((box.y0 + ly) + static_cast<long long>(dims.ny) * (box.z0 + lz));
    dst[i] = (flags[c] == kSolid) ? 1.0f + static_cast<float>(ownerMap[c]) : 0.0f;
}

// ===========================================================================
// Block means for downsampled field reads: one thread per block, a plain
// loop over its cells (blocks are small; the read happens a few hundred
// times per run at most).
// ===========================================================================
__global__ void blockMeansKernel(const float* __restrict__ u, const float* __restrict__ v,
                                 const float* __restrict__ w, const float* __restrict__ rho,
                                 const std::uint8_t* __restrict__ flags, GridDims dims, int block,
                                 GridDims out, float* __restrict__ dst) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long nOut = cellsOf(out);
    if (i >= nOut) return;
    // Block coordinates of this thread.
    const long long outXY = static_cast<long long>(out.nx) * out.ny;
    const int bz = static_cast<int>(i / outXY);
    const long long rem = i - static_cast<long long>(bz) * outXY;
    const int by = static_cast<int>(rem / out.nx);
    const int bx = static_cast<int>(rem - static_cast<long long>(by) * out.nx);
    // Sum over the block's plain fluid cells (double: a 64^3 block is 262144
    // cells, more than float's 24 bits keep exact).
    double su = 0.0, sv = 0.0, sw = 0.0, sr = 0.0;
    int n = 0;
    const long long nx = dims.nx, nxny = static_cast<long long>(dims.nx) * dims.ny;
    for (int z = bz * block; z < (bz + 1) * block; ++z)
        for (int y = by * block; y < (by + 1) * block; ++y)
            for (int x = bx * block; x < (bx + 1) * block; ++x) {
                const long long c = x + nx * y + nxny * z;
                if (flags[c] != kFluid) continue;
                su += u[c];
                sv += v[c];
                sw += w[c];
                sr += rho[c];
                ++n;
            }
    const double inv = n > 0 ? 1.0 / static_cast<double>(n) : 0.0;
    dst[i] = static_cast<float>(su * inv);
    dst[nOut + i] = static_cast<float>(sv * inv);
    dst[2 * nOut + i] = static_cast<float>(sw * inv);
    dst[3 * nOut + i] = static_cast<float>(sr * inv);
    dst[4 * nOut + i] = static_cast<float>(n);
}

// ===========================================================================
// The full velocity gradient at one cell, for the Q-criterion and |vorticity|
// (the Q slice and foilcfd_read_volume). Each partial follows the slice's
// rule (slicePartial): central between two plain fluid neighbours, one-sided
// next to a wall or the grid's edge; a cell with no fluid neighbour along
// some axis has no gradient and is left out of its block's mean.
// ===========================================================================

/// @brief Linear index of cell (x, y, z) in an unpadded macroscopic array.
__device__ __forceinline__ long long cellIndex(const GridDims& d, int x, int y, int z) {
    return static_cast<long long>(x) + static_cast<long long>(d.nx) * (y + static_cast<long long>(d.ny) * z);
}

/// @brief The derivative of @p f along grid axis @p ax at (x, y, z) per cell:
/// central between two fluid neighbours, one-sided with one, false with none.
__device__ __forceinline__ bool cellPartial(const float* __restrict__ f, const std::uint8_t* __restrict__ flags,
                                            const GridDims& d, int x, int y, int z, int ax, float& out) {
    const int n = ax == 0 ? d.nx : ax == 1 ? d.ny : d.nz;
    const int at = ax == 0 ? x : ax == 1 ? y : z;
    const int dx = ax == 0 ? 1 : 0, dy = ax == 1 ? 1 : 0, dz = ax == 2 ? 1 : 0;
    const bool hasP = at + 1 < n && flags[cellIndex(d, x + dx, y + dy, z + dz)] == kFluid;
    const bool hasM = at - 1 >= 0 && flags[cellIndex(d, x - dx, y - dy, z - dz)] == kFluid;
    if (hasP && hasM) {
        out = 0.5f * (f[cellIndex(d, x + dx, y + dy, z + dz)] - f[cellIndex(d, x - dx, y - dy, z - dz)]);
        return true;
    }
    const float c = f[cellIndex(d, x, y, z)];
    if (hasP) { out = f[cellIndex(d, x + dx, y + dy, z + dz)] - c; return true; }
    if (hasM) { out = c - f[cellIndex(d, x - dx, y - dy, z - dz)]; return true; }
    return false;
}

/// @brief The velocity gradient g[i][j] = d u_i / d x_j at a fluid cell, in
/// lattice units (lattice velocity per cell). False when some partial has no
/// fluid neighbour to be taken from.
__device__ __forceinline__ bool cellGradient(const float* __restrict__ u, const float* __restrict__ v,
                                             const float* __restrict__ w, const std::uint8_t* __restrict__ flags,
                                             const GridDims& d, int x, int y, int z, float g[3][3]) {
    const float* comp[3] = {u, v, w};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if (!cellPartial(comp[i], flags, d, x, y, z, j, g[i][j])) return false;
    return true;
}

/// @brief Q = 0.5 (|Omega|^2 - |S|^2) = -0.5 sum_ij g_ij g_ji (Hunt, Wray &
/// Moin 1988): positive where rotation outweighs strain, a vortex core.
__device__ __forceinline__ float qOf(const float g[3][3]) {
    float s = 0.0f;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) s += g[i][j] * g[j][i];
    return -0.5f * s;
}

/// @brief |omega| = |curl u| from the same gradient.
__device__ __forceinline__ float vortOf(const float g[3][3]) {
    const float ox = g[2][1] - g[1][2];
    const float oy = g[0][2] - g[2][0];
    const float oz = g[1][0] - g[0][1];
    return sqrtf(ox * ox + oy * oy + oz * oz);
}

// ===========================================================================
// Plane slices for live viewers (foilcfd_read_slice). One thread per output
// pixel; the plane is one cell thick, so a pixel is at most 64 x 64 cells
// and the loop stays short. Values leave the device as binary16 bits so the
// copy a viewer pays for every frame is two bytes a pixel.
// ===========================================================================

/// @brief Cell index of in-plane coordinates (a, b) on layer @p k of a plane
/// whose normal is @p axis (in-plane axes as in foilcfd_read_slice).
__device__ __forceinline__ long long sliceCell(const GridDims& d, int axis, int a, int b, int k) {
    int x, y, z;
    if (axis == 0) { x = k; y = a; z = b; }
    else if (axis == 1) { x = a; y = k; z = b; }
    else { x = a; y = b; z = k; }
    return static_cast<long long>(x) + static_cast<long long>(d.nx) * (y + static_cast<long long>(d.ny) * z);
}

/// @brief Derivative of @p f along in-plane direction (da, db) at (a, b):
/// central between two fluid neighbours, one-sided next to a wall or the
/// grid's edge. False when neither neighbour is fluid.
__device__ __forceinline__ bool slicePartial(const float* __restrict__ f, const std::uint8_t* __restrict__ flags,
                                             const GridDims& d, int axis, int a, int b, int k, int da, int db,
                                             int na, int nb, float& out) {
    const float c = f[sliceCell(d, axis, a, b, k)];
    const int ap = a + da, bp = b + db, am = a - da, bm = b - db;
    const bool hasP = ap >= 0 && ap < na && bp >= 0 && bp < nb && flags[sliceCell(d, axis, ap, bp, k)] == kFluid;
    const bool hasM = am >= 0 && am < na && bm >= 0 && bm < nb && flags[sliceCell(d, axis, am, bm, k)] == kFluid;
    if (hasP && hasM) {
        out = 0.5f * (f[sliceCell(d, axis, ap, bp, k)] - f[sliceCell(d, axis, am, bm, k)]);
        return true;
    }
    if (hasP) { out = f[sliceCell(d, axis, ap, bp, k)] - c; return true; }
    if (hasM) { out = c - f[sliceCell(d, axis, am, bm, k)]; return true; }
    return false;
}

__global__ void sliceBlocksKernel(const float* __restrict__ u, const float* __restrict__ v,
                                  const float* __restrict__ w, const float* __restrict__ rho,
                                  const std::uint8_t* __restrict__ flags, GridDims dims, int quantity,
                                  int axis, int index, int block, int n0, int n1, SliceScales s,
                                  std::uint16_t* __restrict__ dst) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(n0) * n1) return;
    const int p0 = static_cast<int>(i % n0);
    const int p1 = static_cast<int>(i / n0);
    // ---- in-plane extents of the grid (the normal axis is left out) ----
    const int na = axis == 0 ? dims.ny : dims.nx;
    const int nb = axis == 2 ? dims.ny : dims.nz;
    // ---- the two in-plane velocity components, in the plane's (a, b) order,
    //      so the normal vorticity is d(vb)/da - d(va)/db, right-handed ----
    const float* va = axis == 0 ? v : u;
    const float* vb = axis == 2 ? v : w;
    double sum = 0.0;
    int n = 0;
    for (int b = p1 * block; b < (p1 + 1) * block; ++b)
        for (int a = p0 * block; a < (p0 + 1) * block; ++a) {
            const long long c = sliceCell(dims, axis, a, b, index);
            if (flags[c] != kFluid) continue;
            float val;
            if (quantity == 0) {
                const float x = u[c], y = v[c], z = w[c];
                val = sqrtf(x * x + y * y + z * z) * s.velocity;
            } else if (quantity == 1) {
                val = (rho[c] - 1.0f) * s.pressure;
            } else if (quantity == 3) {
                // ---- the in-plane flow, first axis: what a tracer moves by ----
                val = va[c] * s.velocity;
            } else if (quantity == 4) {
                // ---- the in-plane flow, second axis ----
                val = vb[c] * s.velocity;
            } else if (quantity == 5) {
                // ---- the Q-criterion from the full 3-D gradient (neighbours
                //      along the normal too), normalised by rate^2 ----
                float g[3][3];
                int x, y, z;
                if (axis == 0) { x = index; y = a; z = b; }
                else if (axis == 1) { x = a; y = index; z = b; }
                else { x = a; y = b; z = index; }
                if (!cellGradient(u, v, w, flags, dims, x, y, z, g)) continue;
                val = qOf(g) * s.q;
            } else {
                float dvb = 0.0f, dva = 0.0f;
                if (!slicePartial(vb, flags, dims, axis, a, b, index, 1, 0, na, nb, dvb)) continue;
                if (!slicePartial(va, flags, dims, axis, a, b, index, 0, 1, na, nb, dva)) continue;
                // ---- the axis-1 plane runs (x, z), a left-handed pair seen
                //      along +y: flip so the sign is the +y component ----
                val = (dvb - dva) * s.vorticity * (axis == 1 ? -1.0f : 1.0f);
            }
            sum += val;
            ++n;
        }
    dst[i] = n > 0 ? __half_as_ushort(__float2half_rn(static_cast<float>(sum / n))) : static_cast<std::uint16_t>(0x7E00u);
}

// ===========================================================================
// The downsampled live volume (foilcfd_read_volume): one thread per output
// block loops its block^3 cells; the gradient is taken at full resolution,
// cell by cell, and only then averaged, so a vortex thinner than a block
// still raises the block's Q (a gradient of block means would smear it away).
// Five planar binary16 planes leave the device: u, v, w [m/s], Q / rate^2 and
// |omega| [1/s]; a block with no plain fluid cell is the quiet NaN 0x7E00.
// ===========================================================================
__global__ void volumeBlocksKernel(const float* __restrict__ u, const float* __restrict__ v,
                                   const float* __restrict__ w, const std::uint8_t* __restrict__ flags,
                                   GridDims dims, int block, GridDims out, VolumeScales s,
                                   std::uint16_t* __restrict__ dst) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long nOut = cellsOf(out);
    if (i >= nOut) return;
    const long long outXY = static_cast<long long>(out.nx) * out.ny;
    const int bz = static_cast<int>(i / outXY);
    const long long rem = i - static_cast<long long>(bz) * outXY;
    const int by = static_cast<int>(rem / out.nx);
    const int bx = static_cast<int>(rem - static_cast<long long>(by) * out.nx);
    // ---- sums over the block's fluid cells; Q and |omega| over the cells that
    //      also have a gradient (a fluid cell walled in on some axis has none) ----
    double su = 0.0, sv = 0.0, sw = 0.0, sq = 0.0, so = 0.0;
    int n = 0, ng = 0;
    for (int z = bz * block; z < (bz + 1) * block; ++z)
        for (int y = by * block; y < (by + 1) * block; ++y)
            for (int x = bx * block; x < (bx + 1) * block; ++x) {
                const long long c = cellIndex(dims, x, y, z);
                if (flags[c] != kFluid) continue;
                su += u[c];
                sv += v[c];
                sw += w[c];
                ++n;
                float g[3][3];
                if (!cellGradient(u, v, w, flags, dims, x, y, z, g)) continue;
                // ---- scaled per cell, as the slice does, so a stride-1 volume
                //      and a block-1 Q slice hold the same bits ----
                sq += qOf(g) * s.q;
                so += vortOf(g) * s.vorticity;
                ++ng;
            }
    const std::uint16_t nanBits = static_cast<std::uint16_t>(0x7E00u);
    auto half = [](double x) { return __half_as_ushort(__float2half_rn(static_cast<float>(x))); };
    if (n == 0) {
        for (int k = 0; k < 5; ++k) dst[k * nOut + i] = nanBits;
        return;
    }
    const double inv = 1.0 / static_cast<double>(n);
    dst[i] = half(su * inv * s.velocity);
    dst[nOut + i] = half(sv * inv * s.velocity);
    dst[2 * nOut + i] = half(sw * inv * s.velocity);
    // ---- no gradient anywhere in the block (one fluid cell in a crack): the
    //      velocity is real, the rotation is unknown; 0 says "no vortex here" ----
    const double invG = ng > 0 ? 1.0 / static_cast<double>(ng) : 0.0;
    dst[3 * nOut + i] = half(sq * invG);
    dst[4 * nOut + i] = half(so * invG);
}

/// @brief splitmix64 finalizer (Steele, Lea & Flood 2014): a cheap, well
/// mixing 64-bit hash step.
__device__ __forceinline__ unsigned long long mix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__global__ void stateFingerprintKernel(const FPop* __restrict__ f,
                                       const std::uint8_t* __restrict__ flagsPad, GridDims dims,
                                       unsigned long long* __restrict__ out) {
    const long long cell = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long ncells = cellsOf(dims);
    unsigned long long h = 0ULL;
    if (cell < ncells) {
        const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
        const long long ncellsPad = nxny * (static_cast<long long>(dims.nz) + 2);
        const long long pc = cell + nxny;
        // The cell's position and flag seed its hash, so equal populations
        // in two different cells never cancel in the sum.
        h = mix64(static_cast<unsigned long long>(cell) * 0x100ULL + flagsPad[pc]);
        for (int q = 0; q < kQ; ++q) {
            const float fq = load_f(f, static_cast<long long>(q) * ncellsPad + pc);
            h = mix64(h ^ static_cast<unsigned long long>(__float_as_uint(fq)));
        }
    }
    // Warp sum, then one atomic per warp (addition modulo 2^64 commutes:
    // the total is independent of scheduling).
    for (int off = 16; off > 0; off >>= 1) h += __shfl_down_sync(0xffffffffu, h, off);
    if ((threadIdx.x & 31) == 0 && h != 0ULL) atomicAdd(out, h);
}

} // namespace

// ===========================================================================
// Host wrappers: validate cheaply, launch, return the launch status.
// ===========================================================================

cudaError_t launchMapTriangles(const float* src, float* dst, std::uint32_t count,
                               RigidMap map, cudaStream_t stream) {
    if (!src || !dst || count == 0) return cudaErrorInvalidValue;
    const long long nVerts = 3ll * count;
    mapTrianglesKernel<<<blocksFor(nVerts), kBlock, 0, stream>>>(src, dst, nVerts, map);
    return cudaGetLastError();
}

cudaError_t launchStampOwner(const std::uint8_t* sub, CellBox box,
                             std::uint8_t* flags, std::uint8_t* ownerMap,
                             GridDims dims, std::uint8_t owner,
                             cudaStream_t stream) {
    if (!sub || !flags || !ownerMap || !box.valid() || dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    stampOwnerKernel<<<blocksFor(box.cells()), kBlock, 0, stream>>>(
        sub, box, flags, ownerMap, dims, owner);
    return cudaGetLastError();
}

cudaError_t launchWallVelocity(const std::uint8_t* flags,
                               const std::uint8_t* ownerMap,
                               const OwnerMotion* motions, float rampFactor,
                               GridDims dims, bool periodicZ,
                               std::uint16_t* uwx, std::uint16_t* uwy,
                               std::uint16_t* uwz, cudaStream_t stream) {
    if (!flags || !ownerMap || !motions || !uwx || !uwy || !uwz
        || dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    wallVelocityKernel<<<blocksFor(dims.cellCount()), kBlock, 0, stream>>>(
        flags, ownerMap, motions, rampFactor, dims, periodicZ, uwx, uwy, uwz);
    return cudaGetLastError();
}

cudaError_t launchWallVelocityBox(const std::uint8_t* flags,
                                  const std::uint8_t* ownerMap,
                                  const OwnerMotion* motions, std::uint64_t slotMask,
                                  float rampFactor, CellBox box, GridDims dims,
                                  bool periodicZ, std::uint16_t* uwx,
                                  std::uint16_t* uwy, std::uint16_t* uwz,
                                  std::uint16_t* utx, std::uint16_t* uty,
                                  std::uint16_t* utz, cudaStream_t stream) {
    // ---- defensive: every pointer the kernel writes or reads must exist;
    //      an empty box or no owner is no work, not an error ----
    if (!flags || !ownerMap || !motions || !uwx || !uwy || !uwz || dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    if (!box.valid() || slotMask == 0) return cudaSuccess;
    wallVelocityBoxKernel<<<blocksFor(box.cells()), kBlock, 0, stream>>>(
        flags, ownerMap, motions, static_cast<unsigned long long>(slotMask), rampFactor, box, dims,
        periodicZ, uwx, uwy, uwz, utx, uty, utz);
    return cudaGetLastError();
}

cudaError_t launchRefillUncovered(DeviceLatticeView lattice, const std::uint8_t* flags,
                                  const std::uint8_t* prevOwner,
                                  const std::uint8_t* ownerMap, CellBox box,
                                  std::uint8_t owner, OwnerMotion motion, bool periodicZ,
                                  unsigned long long* count, cudaStream_t stream) {
    // ---- defensive: the owner must be a body (never 0, never the ground) ----
    if (!lattice.f || !flags || !prevOwner || !ownerMap || !count || lattice.dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    if (owner == 0 || owner == kOwnerGround) return cudaErrorInvalidValue;
    if (!box.valid()) return cudaSuccess;
    refillUncoveredKernel<<<blocksFor(box.cells()), kBlock, 0, stream>>>(
        lattice.f, lattice.dims.paddedCellCount(), flags, prevOwner, ownerMap, box, owner, motion,
        lattice.dims, periodicZ, count);
    return cudaGetLastError();
}

cudaError_t launchBodyLoads(DeviceLatticeView lattice,
                            const std::uint8_t* ownerMap,
                            const std::uint16_t* uwx, const std::uint16_t* uwy,
                            const std::uint16_t* uwz, const std::uint16_t* utx,
                            const std::uint16_t* uty, const std::uint16_t* utz,
                            const float* refs, bool periodicZ, double* out,
                            cudaStream_t stream) {
    if (!lattice.f || !lattice.flags || !ownerMap || !refs || !out
        || lattice.dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    // The wrapper owns zeroing the accumulator (same contract as the core).
    if (auto err = cudaMemsetAsync(out, 0, sizeof(double) * kLoadSlots * kLoadStride, stream);
        err != cudaSuccess)
        return err;
    bodyLoadsKernel<<<blocksFor(lattice.dims.cellCount()), kBlock, 0, stream>>>(
        lattice.f, lattice.flags, ownerMap, uwx, uwy, uwz, utx, uty, utz, refs, lattice.dims,
        periodicZ, out);
    return cudaGetLastError();
}

cudaError_t launchSurfaceForces(DeviceLatticeView lattice, const std::uint8_t* ownerMap,
                                const std::uint16_t* uwx, const std::uint16_t* uwy,
                                const std::uint16_t* uwz, const std::uint16_t* utx,
                                const std::uint16_t* uty, const std::uint16_t* utz,
                                bool periodicZ, std::uint8_t owner, RigidMap back,
                                TriGridView grid, float* out, std::int64_t triangles,
                                unsigned long long* unmapped, cudaStream_t stream) {
    if (!lattice.f || !lattice.flags || !ownerMap || !out || !unmapped || triangles <= 0
        || !grid.tris || !grid.start || !grid.ids || !(grid.bucket > 0.0f)
        || lattice.dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    // The wrapper owns zeroing (one call = one snapshot).
    if (auto err = cudaMemsetAsync(out, 0, sizeof(float) * 3 * static_cast<std::size_t>(triangles), stream);
        err != cudaSuccess)
        return err;
    if (auto err = cudaMemsetAsync(unmapped, 0, sizeof(unsigned long long), stream); err != cudaSuccess)
        return err;
    surfaceForcesKernel<<<blocksFor(lattice.dims.cellCount()), kBlock, 0, stream>>>(
        lattice.f, lattice.flags, ownerMap, uwx, uwy, uwz, utx, uty, utz, lattice.dims,
        periodicZ, owner, back, grid, out, unmapped);
    return cudaGetLastError();
}

cudaError_t launchCountSurfaceLinks(DeviceLatticeView lattice, const std::uint8_t* ownerMap,
                                    bool periodicZ, std::uint8_t owner, unsigned long long* count,
                                    cudaStream_t stream) {
    if (!lattice.flags || !ownerMap || !count || lattice.dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    if (auto err = cudaMemsetAsync(count, 0, sizeof(unsigned long long), stream); err != cudaSuccess)
        return err;
    countSurfaceLinksKernel<<<blocksFor(lattice.dims.cellCount()), kBlock, 0, stream>>>(
        lattice.flags, ownerMap, lattice.dims, periodicZ, owner, count);
    return cudaGetLastError();
}

cudaError_t launchMapSurfaceLinks(DeviceLatticeView lattice, const std::uint8_t* ownerMap,
                                  bool periodicZ, std::uint8_t owner, RigidMap back, TriGridView grid,
                                  SurfaceLink* links, long long capacity, unsigned long long* counters,
                                  cudaStream_t stream) {
    if (!lattice.flags || !ownerMap || !links || capacity <= 0 || !counters || !grid.tris || !grid.start
        || !grid.ids || !(grid.bucket > 0.0f) || lattice.dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    if (auto err = cudaMemsetAsync(counters, 0, 2 * sizeof(unsigned long long), stream); err != cudaSuccess)
        return err;
    mapSurfaceLinksKernel<<<blocksFor(lattice.dims.cellCount()), kBlock, 0, stream>>>(
        lattice.flags, ownerMap, lattice.dims, periodicZ, owner, back, grid, links, capacity, counters);
    return cudaGetLastError();
}

cudaError_t launchLinkForces(DeviceLatticeView lattice, const std::uint16_t* uwx,
                             const std::uint16_t* uwy, const std::uint16_t* uwz,
                             const std::uint16_t* utx, const std::uint16_t* uty,
                             const std::uint16_t* utz, bool periodicZ, const SurfaceLink* links,
                             long long count, float* out, std::int64_t triangles, cudaStream_t stream) {
    if (!lattice.f || !out || triangles <= 0 || count < 0 || (count > 0 && !links)
        || lattice.dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    // The wrapper owns zeroing (one call = one snapshot), links or none.
    if (auto err = cudaMemsetAsync(out, 0, sizeof(float) * 3 * static_cast<std::size_t>(triangles), stream);
        err != cudaSuccess)
        return err;
    if (count == 0) return cudaSuccess;
    linkForcesKernel<<<blocksFor(count), kBlock, 0, stream>>>(
        lattice.f, uwx, uwy, uwz, utx, uty, utz, lattice.dims, periodicZ, links, count, out,
        static_cast<long long>(triangles));
    return cudaGetLastError();
}

cudaError_t launchGatherBoxF(const float* src, GridDims dims, CellBox box,
                             float* dst, cudaStream_t stream) {
    if (!src || !dst || !box.valid()) return cudaErrorInvalidValue;
    gatherBoxFKernel<<<blocksFor(box.cells()), kBlock, 0, stream>>>(src, dims, box, dst);
    return cudaGetLastError();
}

cudaError_t launchGatherSolid(const std::uint8_t* flags,
                              const std::uint8_t* ownerMap, GridDims dims,
                              CellBox box, float* dst, cudaStream_t stream) {
    if (!flags || !ownerMap || !dst || !box.valid()) return cudaErrorInvalidValue;
    gatherSolidKernel<<<blocksFor(box.cells()), kBlock, 0, stream>>>(
        flags, ownerMap, dims, box, dst);
    return cudaGetLastError();
}

cudaError_t launchBlockMeans(const float* u, const float* v, const float* w,
                             const float* rho, const std::uint8_t* flags,
                             GridDims dims, int block, GridDims out, float* dst,
                             cudaStream_t stream) {
    if (!u || !v || !w || !rho || !flags || !dst || block < 1 || out.cellCount() <= 0
        || static_cast<long long>(out.nx) * block > dims.nx
        || static_cast<long long>(out.ny) * block > dims.ny
        || static_cast<long long>(out.nz) * block > dims.nz)
        return cudaErrorInvalidValue;
    blockMeansKernel<<<blocksFor(out.cellCount()), kBlock, 0, stream>>>(
        u, v, w, rho, flags, dims, block, out, dst);
    return cudaGetLastError();
}

cudaError_t launchSliceBlocks(const float* u, const float* v, const float* w,
                              const float* rho, const std::uint8_t* flags,
                              GridDims dims, int quantity, int axis, int index,
                              int block, int n0, int n1, SliceScales scales,
                              std::uint16_t* dst, cudaStream_t stream) {
    // ---- cheap guards: the C API checked the request, this keeps a wrong
    //      internal caller from reading past the grid ----
    if (!u || !v || !w || !rho || !flags || !dst || quantity < 0 || quantity > 5 || axis < 0 || axis > 2
        || block < 1 || n0 < 1 || n1 < 1)
        return cudaErrorInvalidValue;
    const int nNormal = axis == 0 ? dims.nx : axis == 1 ? dims.ny : dims.nz;
    const int na = axis == 0 ? dims.ny : dims.nx;
    const int nb = axis == 2 ? dims.ny : dims.nz;
    if (index < 0 || index >= nNormal || static_cast<long long>(n0) * block > na
        || static_cast<long long>(n1) * block > nb)
        return cudaErrorInvalidValue;
    sliceBlocksKernel<<<blocksFor(static_cast<long long>(n0) * n1), kBlock, 0, stream>>>(
        u, v, w, rho, flags, dims, quantity, axis, index, block, n0, n1, scales, dst);
    return cudaGetLastError();
}

cudaError_t launchVolumeBlocks(const float* u, const float* v, const float* w,
                               const std::uint8_t* flags, GridDims dims, int block,
                               GridDims out, VolumeScales scales, std::uint16_t* dst,
                               cudaStream_t stream) {
    // ---- cheap guards: the block grid must lie inside the cell grid ----
    if (!u || !v || !w || !flags || !dst || block < 1 || out.nx < 1 || out.ny < 1 || out.nz < 1
        || static_cast<long long>(out.nx) * block > dims.nx || static_cast<long long>(out.ny) * block > dims.ny
        || static_cast<long long>(out.nz) * block > dims.nz)
        return cudaErrorInvalidValue;
    volumeBlocksKernel<<<blocksFor(out.cellCount()), kBlock, 0, stream>>>(u, v, w, flags, dims, block, out,
                                                                         scales, dst);
    return cudaGetLastError();
}

cudaError_t launchStateFingerprint(DeviceLatticeView lattice,
                                   unsigned long long* out, cudaStream_t stream) {
    if (!lattice.f || !lattice.flags || !out || lattice.dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    if (auto err = cudaMemsetAsync(out, 0, sizeof(unsigned long long), stream); err != cudaSuccess)
        return err;
    stateFingerprintKernel<<<blocksFor(lattice.dims.cellCount()), kBlock, 0, stream>>>(
        lattice.f, lattice.flags, lattice.dims, out);
    return cudaGetLastError();
}

} // namespace lib
} // namespace foilcfd
