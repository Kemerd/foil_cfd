// GPU ray-parity voxelizer for imported STL solids (plan section 7.3): one
// thread per (y,z) row casts a +x ray, sorts triangle crossings, fills SOLID
// between odd/even pairs, and counts odd-parity rows so non-watertight input
// is detected and reported instead of producing silent garbage. A second,
// conservative pass (triangle-box overlap) gives material thinner than a
// cell its crossed cells, so a thin wall stays a wall on a coarse grid.
// FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../sim/lbm_core.cuh"
#include "stl.h"

namespace foilcfd {

/// @brief Flat GPU-friendly triangle buffer: 9 floats per triangle
/// (v0.xyz, v1.xyz, v2.xyz), vertices already in lattice-cell coordinates
/// (i.e. after applyNormalization). File normals are not needed for parity.
struct DeviceTriangleBuffer {
    const float* vertices = nullptr; ///< Device array, 9 * count floats.
    std::uint32_t count = 0;         ///< Triangle count.
};

/// @brief Outcome of a GPU voxelization pass.
struct StlVoxelizeResult {
    bool ok = false;            ///< False on CUDA failure or hopeless geometry.
    int  oddParityRows = 0;     ///< Rows whose +x ray crossed an odd number of
                                ///< triangles — nonzero means the mesh is not
                                ///< watertight along those rows (plan 7.3).
    int  solidCells = 0;        ///< Total cells marked SOLID (sanity readout).
    std::string error;          ///< CUDA / allocation failure description.

    /// @brief Convenience: fraction of rows with bad parity. The UI warns the
    /// user above ~0.1% instead of crashing (plan 7.3 requirement).
    float badRowFraction(const GridDims& dims) const {
        const float rows = static_cast<float>(dims.ny) * static_cast<float>(dims.nz);
        return rows > 0.0f ? static_cast<float>(oddParityRows) / rows : 0.0f;
    }
};

/// @brief Upload a normalized host mesh into a flat device triangle buffer.
/// Caller owns the returned device memory; free with freeDeviceTriangles().
/// (Kept as an explicit step so repeated re-voxelizations — e.g. while the
/// user scrubs the normalization modal — skip the host->device copy.)
/// @param mesh   Normalized mesh (lattice-cell coordinates).
/// @param out    Receives the device pointer + count.
/// @param error  On failure (OOM), a description.
/// @return True on success.
bool uploadTriangles(const StlMesh& mesh, DeviceTriangleBuffer* out,
                     std::string* error);

/// @brief Free a buffer produced by uploadTriangles (safe on empty buffers).
void freeDeviceTriangles(DeviceTriangleBuffer* buf);

/// @brief Run the GPU ray-parity voxelization (plan 7.3).
///
/// One thread per (y,z) row: walk ALL triangles (brute force — acceptable to
/// ~200k triangles; uniform-grid binning is a stretch optimization), collect
/// +x ray crossings at the row's cell-center (y+0.5, z+0.5) line, sort the
/// small crossing list in-thread, then mark SOLID between alternate pairs.
/// Rows with an odd crossing count are left untouched and counted into
/// StlVoxelizeResult::oddParityRows.
/// @param tris        Device triangle buffer (lattice coordinates).
/// @param dims        Grid dimensions.
/// @param d_flags     DEVICE flag field (cellCount bytes); SOLID is OR'd in,
///                    existing boundary flags are preserved.
/// @param stream      CUDA stream to run on.
/// @return Result with parity diagnostics; flags are only valid when ok.
StlVoxelizeResult voxelizeStlOnDevice(DeviceTriangleBuffer tris,
                                      const GridDims& dims,
                                      std::uint8_t* d_flags,
                                      cudaStream_t stream);

// ===========================================================================
// Thin-wall surface pass (conservative voxelization of thin regions).
//
// The ray-parity pass above marks a cell when its CENTRE lies inside the
// closed surface. That is the right rule for material a cell or more thick:
// the half-way bounce-back wall then sits within half a cell of the true
// surface. It fails for material thinner than a cell: a 1 mm motor bell on
// a 6.25 mm grid contains almost no cell centre, so the wall comes out
// porous or vanishes entirely.
//
// The rule, applied per triangle:
//   1. findThinTriangles measures the local material thickness behind every
//      triangle: four short rays (centroid and the three centroid-vertex
//      midpoints) are cast along the INWARD normal, and a triangle is "thin"
//      when any of them meets another facet of the same mesh closer than
//      kThinWallCells. It is a property of the rigid mesh, so it is computed
//      once per body (rotors included) and never changes with the angle.
//   2. voxelizeSurfaceOnDevice then marks SOLID every still-Fluid cell that a
//      thin triangle actually crosses (exact triangle-box overlap, the
//      separating-axis test of Akenine-Moeller 2001), in addition to the
//      inside cells of step 1 of the parity pass.
// A body without thin triangles never runs step 2, so its cells are bit for
// bit what the parity pass alone produced.
// ===========================================================================

/// Local thickness [cells] below which a triangle's surface pass applies.
/// At a cell or more the inside test already gives every column through the
/// material at least one solid cell; below it the wall can open up.
inline constexpr float kThinWallCells = 1.0f;

/// @brief Find the triangles that bound material thinner than @p thinCells.
///
/// Brute force over all triangle pairs (shared-memory tiled, with an AABB
/// reject per pair), one thread per triangle. The inward normal is taken
/// from the winding: (v1 - v0) x (v2 - v0) points OUT of a mesh with a
/// positive signed volume; @p orientation = -1 flips that for a mesh wound
/// the other way. Degenerate (zero-area) triangles are never thin.
/// @param tris        Device triangle buffer (lattice coordinates).
/// @param orientation +1 for a positive signed volume, -1 for a negative one.
/// @param thinCells   Thickness threshold [cells], > 0 (kThinWallCells).
/// @param d_ids       DEVICE output, capacity tris.count: the thin triangle
///                    indices, in no particular order (the surface pass is
///                    order-independent).
/// @param outCount    Receives how many indices were written.
/// @param stream      CUDA stream to run on (synchronized before returning).
/// @param error       On failure, a description (may be nullptr).
/// @return True on success.
bool findThinTriangles(DeviceTriangleBuffer tris, float orientation,
                       float thinCells, std::uint32_t* d_ids,
                       std::uint32_t* outCount, cudaStream_t stream,
                       std::string* error);

/// @brief Conservative surface pass over a subset of triangles: every cell
/// of @p dims that one of the listed triangles crosses (or touches) and that
/// is still plain Fluid becomes SOLID. Boundary stamps and cells already
/// solid are left alone, so running it after voxelizeStlOnDevice ADDS cells
/// and never removes any.
/// @param tris    Device triangle buffer (lattice coordinates of @p dims).
/// @param d_ids   DEVICE triangle indices (findThinTriangles output).
/// @param idCount Number of indices (0 = nothing to do, ok result).
/// @param dims    Grid dimensions of @p d_flags.
/// @param d_flags DEVICE flag field (cellCount bytes).
/// @param stream  CUDA stream to run on (synchronized before returning).
/// @return ok and, in solidCells, the number of cells this pass added.
StlVoxelizeResult voxelizeSurfaceOnDevice(DeviceTriangleBuffer tris,
                                          const std::uint32_t* d_ids,
                                          std::uint32_t idCount,
                                          const GridDims& dims,
                                          std::uint8_t* d_flags,
                                          cudaStream_t stream);

/// @brief Host-convenience wrapper: upload triangles, allocate a device flag
/// field seeded from @p flags, voxelize, download the result back into
/// @p flags, and free the temporaries. The interactive path keeps its own
/// persistent device buffers; this exists for tests and one-shot imports.
/// @param mesh  Normalized mesh.
/// @param dims  Grid dimensions.
/// @param flags Host flag field (boundary flags already stamped); SOLID OR'd in.
StlVoxelizeResult voxelizeStl(const StlMesh& mesh, const GridDims& dims,
                              std::vector<std::uint8_t>& flags);

} // namespace foilcfd
