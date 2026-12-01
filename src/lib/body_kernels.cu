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
// Prescribed wall velocity. For each fluid cell, walk the 18 links; every
// solid neighbour contributes its owner's rigid velocity at the LINK
// MIDPOINT (where the half-way bounce-back wall sits). The mean over the
// cell's solid links becomes its single wall velocity: the core stores one
// u_w per fluid cell, so a cell bordering two walls gets their average.
// ===========================================================================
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

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    int links = 0;
    if (flags[cell] == kFluid) {
        const long long nxny = static_cast<long long>(dims.nx) * dims.ny;
        const int z = static_cast<int>(cell / nxny);
        const long long rem = cell - static_cast<long long>(z) * nxny;
        const int y = static_cast<int>(rem / dims.nx);
        const int x = static_cast<int>(rem - static_cast<long long>(y) * dims.nx);
#pragma unroll
        for (int q = 1; q < kQ; ++q) {
            const long long n = cellIndex(x + c_cx[q], y + c_cy[q], z + c_cz[q],
                                          dims.nx, dims.ny, dims.nz, periodicZ);
            if (n < 0 || flags[n] != kSolid) continue;
            const int slot = slotOf(ownerMap[n]);
            if (slot < 0) continue; // an unowned solid: a static wall
            const OwnerMotion& m = motions[slot];
            // Link midpoint in lattice coordinates (cell centres at +0.5).
            const float rx = x + 0.5f + 0.5f * c_cx[q] - m.point[0];
            const float ry = y + 0.5f + 0.5f * c_cy[q] - m.point[1];
            const float rz = z + 0.5f + 0.5f * c_cz[q] - m.point[2];
            // u = v + omega x r
            sx += m.vel[0] + m.omega[1] * rz - m.omega[2] * ry;
            sy += m.vel[1] + m.omega[2] * rx - m.omega[0] * rz;
            sz += m.vel[2] + m.omega[0] * ry - m.omega[1] * rx;
            ++links;
        }
    }
    // Every cell is written (zero where no moving wall) so a re-voxelized
    // rotor never leaves a stale velocity behind on a cell it left.
    const float inv = links > 0 ? ramp / static_cast<float>(links) : 0.0f;
    uwx[cell] = __half_as_ushort(__float2half_rn(sx * inv));
    uwy[cell] = __half_as_ushort(__float2half_rn(sy * inv));
    uwz[cell] = __half_as_ushort(__float2half_rn(sz * inv));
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
        // The cell's wall velocity (one per fluid cell, as the step used).
        const float ux = halfAt(uwx, cell), uy = halfAt(uwy, cell), uz = halfAt(uwz, cell);
        for (int q = 1; q < kQ; ++q) {
            const long long n = cellIndex(x + c_cx[q], y + c_cy[q], z + c_cz[q],
                                          dims.nx, dims.ny, dims.nz, periodicZ);
            if (n < 0 || flagsPad[n + nxny] != kSolid) continue;
            const int slot = slotOf(ownerMap[n]);
            if (slot < 0) continue;
            // Post-collision population leaving toward the wall.
            const float fq = load_f(f, static_cast<long long>(q) * ncellsPad + cell + nxny);
            // Ladd term and the Galilean-invariant exchange (Wen et al. 2014):
            //   dP = c (2 f - k) - u_w k,  k = 6 w (c . u_w)
            // measured against the fluid at rest (f -> f - w, rho0 = 1): the
            // reference pressure rho0 cs^2 pushes on every wall link, sums to
            // zero over a closed body, but not over an open surface such as
            // the ground layer, a body cut by the domain edge, or the floor
            // ends at the inlet and outlet. Gauge pressure is what a load
            // means, so the constant is taken out link by link.
            const float k  = 6.0f * c_w[q] * (c_cx[q] * ux + c_cy[q] * uy + c_cz[q] * uz);
            const float fg = 2.0f * (fq - c_w[q]) - k;
            const float px = c_cx[q] * fg - ux * k;
            const float py = c_cy[q] * fg - uy * k;
            const float pz = c_cz[q] * fg - uz * k;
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

cudaError_t launchBodyLoads(DeviceLatticeView lattice,
                            const std::uint8_t* ownerMap,
                            const std::uint16_t* uwx, const std::uint16_t* uwy,
                            const std::uint16_t* uwz, const float* refs,
                            bool periodicZ, double* out, cudaStream_t stream) {
    if (!lattice.f || !lattice.flags || !ownerMap || !refs || !out
        || lattice.dims.cellCount() <= 0)
        return cudaErrorInvalidValue;
    // The wrapper owns zeroing the accumulator (same contract as the core).
    if (auto err = cudaMemsetAsync(out, 0, sizeof(double) * kLoadSlots * kLoadStride, stream);
        err != cudaSuccess)
        return err;
    bodyLoadsKernel<<<blocksFor(lattice.dims.cellCount()), kBlock, 0, stream>>>(
        lattice.f, lattice.flags, ownerMap, uwx, uwy, uwz, refs, lattice.dims,
        periodicZ, out);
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

} // namespace lib
} // namespace foilcfd
