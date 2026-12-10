/**
 * @file body_kernels.cuh
 * @brief Device kernels of the headless library (include/foilcfd/foilcfd.h):
 *        per-body voxel stamping, rigid triangle transforms for rotors, the
 *        prescribed moving-wall velocity field (Ladd bounce-back input), the
 *        per-body momentum-exchange loads, and box gathers for field reads.
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 * The solver core (sim/lbm_core.cuh) owns the lattice, its frozen D3Q19
 * ordering and the padded f layout; nothing here changes how a step runs.
 * These kernels only (a) build the flag field and the wall-velocity field
 * the core's existing moving-wall path reads, and (b) read the populations
 * back out per body. Ownership of a solid cell is a byte per cell:
 *   0            not solid (or a boundary marker),
 *   1 .. 32      body index + 1,
 *   kOwnerGround the moving or fixed ground (bottom cell layer).
 */
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

#include "../sim/lbm_core.cuh"

/// Marks the small box helpers callable from host and device code: nvcc sees
/// the qualifiers, the host compiler of foilcfd_capi.cpp sees plain inlines.
#if defined(__CUDACC__)
#define FOILCFD_LIB_HD __host__ __device__
#else
#define FOILCFD_LIB_HD
#endif

namespace foilcfd {
namespace lib {

/// Most bodies one simulation carries (owner bytes 1..kMaxBodies).
inline constexpr int kMaxBodies = 32;

/// Owner byte of the ground layer.
inline constexpr std::uint8_t kOwnerGround = 255;

/// Load slots: one per body plus the ground (slot kMaxBodies).
inline constexpr int kLoadSlots = kMaxBodies + 1;

/// Doubles per load slot: Fx Fy Fz Mx My Mz links.
inline constexpr int kLoadStride = 7;

/// @brief Rigid motion of one owner, in lattice units (cells, steps):
/// u(r) = vel + omega x (r - point). Static bodies carry zeros.
struct OwnerMotion {
    float vel[3]   = {0.0f, 0.0f, 0.0f}; ///< Translational wall velocity.
    float omega[3] = {0.0f, 0.0f, 0.0f}; ///< Angular velocity [rad/step].
    float point[3] = {0.0f, 0.0f, 0.0f}; ///< Point on the rotation axis [cells].
    /// 1 for a body on a prescribed schedule (foilcfd_set_body_motion): its
    /// velocity is the schedule's own at every step, so the startup ramp does
    /// not scale it (its pose is not ramped either). 0 for the ground and the
    /// rotors, which ease up with the inflow.
    float unramped = 0.0f;
};

/// @brief Row-major 3x3 rotation plus a pivot and a post-shift, applied to
///        every vertex as v' = pivot + R (v - pivot) - shift.
struct RigidMap {
    float r[9]     = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float pivot[3] = {0.0f, 0.0f, 0.0f};
    float shift[3] = {0.0f, 0.0f, 0.0f};
};

/// @brief Integer cell box, half-open: [x0, x1) x [y0, y1) x [z0, z1).
struct CellBox {
    int x0 = 0, y0 = 0, z0 = 0;
    int x1 = 0, y1 = 0, z1 = 0;
    FOILCFD_LIB_HD int nx() const { return x1 - x0; }
    FOILCFD_LIB_HD int ny() const { return y1 - y0; }
    FOILCFD_LIB_HD int nz() const { return z1 - z0; }
    FOILCFD_LIB_HD long long cells() const {
        return static_cast<long long>(nx()) * ny() * nz();
    }
    FOILCFD_LIB_HD bool valid() const { return x1 > x0 && y1 > y0 && z1 > z0; }
};

/// @brief Map @p count triangles (9 floats each) through @p map into @p dst.
/// @param src   Source vertices (device), lattice cells, tunnel frame.
/// @param dst   Destination (device), may not alias @p src.
cudaError_t launchMapTriangles(const float* src, float* dst, std::uint32_t count,
                               RigidMap map, cudaStream_t stream);

/// @brief Copy a sub-box voxelization into the full flag/owner fields: every
/// sub cell the voxelizer marked Solid becomes Solid with @p owner in the
/// full grid, but only where the full cell is still Fluid (boundary markers,
/// the ground and earlier bodies win).
/// @param sub      Sub-box flags (device, box.cells() bytes, x fastest).
/// @param box      Where the sub-box sits in the full grid.
/// @param flags    Full unpadded flag field (device).
/// @param ownerMap Full owner field (device).
/// @param dims     Full grid dims.
cudaError_t launchStampOwner(const std::uint8_t* sub, CellBox box,
                             std::uint8_t* flags, std::uint8_t* ownerMap,
                             GridDims dims, std::uint8_t owner,
                             cudaStream_t stream);

/// @brief Build the prescribed wall-velocity field (WallSlipView's layout,
/// lbm_core.cuh): for every SOLID cell of an owner, that owner's rigid
/// velocity at the mean of the cell's wetted link midpoints (cell centre +
/// c_q / 2 over the links to plain fluid), times @p rampFactor, stored as
/// IEEE half bits in uw[3]. Each bounce-back link then reads the velocity of
/// the wall it touches; fluid cells, boundary markers and unowned solids get
/// zero (a fluid cell's entry is the wall model's slip, written elsewhere).
/// @param flags    Full unpadded flag field (device).
/// @param ownerMap Full owner field (device).
/// @param motions  Device table, kLoadSlots entries (slot = owner - 1, ground
///                 at kMaxBodies).
/// @param periodicZ True when the span is periodic (z neighbours wrap).
cudaError_t launchWallVelocity(const std::uint8_t* flags,
                               const std::uint8_t* ownerMap,
                               const OwnerMotion* motions, float rampFactor,
                               GridDims dims, bool periodicZ,
                               std::uint16_t* uwx, std::uint16_t* uwy,
                               std::uint16_t* uwz, cudaStream_t stream);

/// @brief Refresh the prescribed wall velocity of the moving bodies named in
/// @p slotMask inside @p box only: every SOLID cell of such an owner gets the
/// owner's rigid velocity at its wetted surface (the same arithmetic as
/// launchWallVelocity), written to uw and, when given, to ut (the field the
/// step reads with the wall model on, whose solid cells carry the walls' own
/// velocity). Every other cell is left exactly as it is: the fluid cells keep
/// the wall model's slip, other walls keep theirs. A scheduled body's speed
/// changes every few steps while its cells stay put; this refresh costs its
/// box, not the grid.
/// @param slotMask Bit s set: owner slot s (body index) is refreshed.
/// @param ut*      May be null (no wall model).
cudaError_t launchWallVelocityBox(const std::uint8_t* flags,
                                  const std::uint8_t* ownerMap,
                                  const OwnerMotion* motions, std::uint64_t slotMask,
                                  float rampFactor, CellBox box, GridDims dims,
                                  bool periodicZ, std::uint16_t* uwx,
                                  std::uint16_t* uwy, std::uint16_t* uwz,
                                  std::uint16_t* utx, std::uint16_t* uty,
                                  std::uint16_t* utz, cudaStream_t stream);

/// @brief Equilibrium-plus-non-equilibrium refill of the cells a moving body
/// has just uncovered (Caiazzo 2008, "Analysis of lattice Boltzmann nodes
/// initialisation in moving boundary problems", Prog. Comput. Fluid Dyn. 8,
/// 3-10, eq. 26): a cell of @p box that the owner held before the
/// re-voxelization (@p prevOwner) and that is plain fluid now gets
///   f_j = f_eq_j(rho~, u_B) + (f_j - f_eq_j(rho_n, u_n)) at x + c_ex,
/// where rho~ is the mean density of the cell's neighbours that were fluid
/// before the swap, u_B the owner's rigid velocity at the cell centre (the
/// boundary velocity, Lallemand & Luo 2003), and c_ex the link to the
/// previously fluid neighbour that points furthest away from the cell's
/// solid neighbours (the "flow depending extrapolation direction, not
/// outgoing at k" of the paper). A cell with no such neighbour keeps the
/// solver's own refill (the averaged equilibrium launchApplyFlagEdits wrote).
/// Writes the CURRENT populations (the buffer the next pull reads).
/// @param lattice   Current source view (padded f; its flags are the new ones).
/// @param flags     New unpadded flag field.
/// @param prevOwner Owner bytes before the swap (unpadded).
/// @param ownerMap  Owner bytes after the swap (unpadded).
/// @param motion    The owner's rigid motion (lattice units, unramped).
/// @param count     Device counter of refilled cells (added to, not zeroed).
cudaError_t launchRefillUncovered(DeviceLatticeView lattice, const std::uint8_t* flags,
                                  const std::uint8_t* prevOwner,
                                  const std::uint8_t* ownerMap, CellBox box,
                                  std::uint8_t owner, OwnerMotion motion, bool periodicZ,
                                  unsigned long long* count, cudaStream_t stream);

/// @brief Per-owner Galilean-invariant momentum exchange (Wen et al. 2014)
/// on the post-collision buffer: for each fluid cell and each link q whose
/// neighbour x + c_q is solid,
///   dP = c_q (2 f_q - k) - u_w k,   k = 6 w_q (c_q . u_w),
/// where u_w is the LINK's prescribed wall velocity (the own velocity of the
/// solid cell x + c_q, WallSlipView's layout); force and moment about
/// the slot's reference point (arm to the link midpoint) are accumulated per
/// owner into @p out (kLoadSlots * kLoadStride doubles, zeroed here).
/// With the wall model on, the step bounced against u_t = u_w + slip; k is
/// then taken from u_t (so the modelled wall shear is part of the load)
/// and the Galilean term from u_w alone:
///   dP = c_q (2 f_q - k) - u_w k,   k = 6 w_q rho_w (c_q . u_t),
/// rho_w the cell's own density, as the step's Ladd term uses it
/// (LBMSolver::setWallNumerics).
/// @param lattice  Post-collision view (padded f and flags, LBMSolver).
/// @param ownerMap Full unpadded owner field (device).
/// @param uw*      Wall velocity half fields (may be null = static walls):
///                 the own velocity on the solid cells, zero on fluid ones.
/// @param ut*      The field the step read with the wall model on: the own
///                 velocity on the solid cells and the slip on the fluid
///                 ones, so a link's total is ut[solid] + ut[fluid]; null =
///                 the same as uw* (no wall model).
/// @param refs     Device table, kLoadSlots * 3 floats: moment points [cells].
cudaError_t launchBodyLoads(DeviceLatticeView lattice,
                            const std::uint8_t* ownerMap,
                            const std::uint16_t* uwx, const std::uint16_t* uwy,
                            const std::uint16_t* uwz, const std::uint16_t* utx,
                            const std::uint16_t* uty, const std::uint16_t* utz,
                            const float* refs, bool periodicZ, double* out,
                            cudaStream_t stream);

/// @brief Triangles of one body binned into a uniform bucket grid (CSR):
/// bucket b = x + n0 (y + n1 z) holds ids[start[b] .. start[b+1]). A triangle
/// sits in every bucket its bounding box touches. Coordinates are lattice
/// cells, placed pose (a rotor at angle 0).
struct TriGridView {
    const float* tris  = nullptr; ///< 9 floats per triangle.
    const int*   start = nullptr; ///< n0*n1*n2 + 1 offsets.
    const int*   ids   = nullptr; ///< Triangle indices.
    float origin[3] = {0.0f, 0.0f, 0.0f};
    float bucket = 4.0f;          ///< Bucket edge [cells].
    int   n[3] = {0, 0, 0};
};

/// @brief Per-triangle force snapshot of one owner: each of its wall links'
/// momentum exchange (as launchBodyLoads computes it) is taken back to the
/// placed pose by @p back (v' = pivot + R (v - pivot) - shift; identity for a still
/// body) and added to the nearest triangle within the 27 buckets around the
/// link midpoint. Forces are lattice units in the placed pose, 3 floats per
/// triangle (zeroed here); links with no triangle in reach count in
/// @p unmapped.
cudaError_t launchSurfaceForces(DeviceLatticeView lattice, const std::uint8_t* ownerMap,
                                const std::uint16_t* uwx, const std::uint16_t* uwy,
                                const std::uint16_t* uwz, const std::uint16_t* utx,
                                const std::uint16_t* uty, const std::uint16_t* utz,
                                bool periodicZ, std::uint8_t owner, RigidMap back,
                                TriGridView grid, float* out, std::int64_t triangles,
                                unsigned long long* unmapped, cudaStream_t stream);

/// @brief One wall link of a body and the triangle it loads: the list a
/// still body's snapshots walk in place of the search (launchLinkForces).
struct SurfaceLink {
    long long    cell = 0; ///< The link's fluid cell (unpadded index).
    std::int32_t tri = -1; ///< Nearest triangle; -1 = none in reach.
    std::int32_t q = 0;    ///< The link's lattice direction, 1 .. kQ - 1.
};

/// @brief Count the wall links of @p owner (every fluid cell's directions
/// into one of its solid cells) on the lattice's present flags.
/// @param count One device counter, zeroed here.
cudaError_t launchCountSurfaceLinks(DeviceLatticeView lattice, const std::uint8_t* ownerMap,
                                    bool periodicZ, std::uint8_t owner, unsigned long long* count,
                                    cudaStream_t stream);

/// @brief Search every wall link of @p owner once and write the list
/// launchLinkForces walks: the link's cell and direction with the triangle
/// launchSurfaceForces would add it to (the same midpoint through @p back,
/// the same 27-bucket search, the same tie rule), -1 where none is in reach.
/// The list's order is the threads' own. Valid for as long as the flags and
/// the owner field it was read from stand and the body does not turn.
/// @param links    Device list of @p capacity entries (the count from
///                 launchCountSurfaceLinks on the same flags).
/// @param counters Two device counters, zeroed here: [0] links seen (those
///                 past @p capacity are not written), [1] links without a
///                 triangle.
cudaError_t launchMapSurfaceLinks(DeviceLatticeView lattice, const std::uint8_t* ownerMap,
                                  bool periodicZ, std::uint8_t owner, RigidMap back, TriGridView grid,
                                  SurfaceLink* links, long long capacity, unsigned long long* counters,
                                  cudaStream_t stream);

/// @brief Per-triangle force snapshot from a link list: each listed link's
/// momentum exchange (as launchBodyLoads computes it) added to its triangle,
/// one thread per link. For a body whose placed pose is its present one (no
/// rotation back); it gives what launchSurfaceForces gives for that body,
/// without the search. Forces are lattice units, 3 floats per triangle
/// (zeroed here, links or none).
/// @param links     The list launchMapSurfaceLinks wrote (may be null when
///                  @p count is 0).
/// @param count     Entries in @p links.
/// @param triangles The body's triangle count (entries naming a triangle
///                  outside it are passed over).
cudaError_t launchLinkForces(DeviceLatticeView lattice, const std::uint16_t* uwx,
                             const std::uint16_t* uwy, const std::uint16_t* uwz,
                             const std::uint16_t* utx, const std::uint16_t* uty,
                             const std::uint16_t* utz, bool periodicZ, const SurfaceLink* links,
                             long long count, float* out, std::int64_t triangles, cudaStream_t stream);

/// @brief Gather a half-open box of an unpadded float field into a dense
/// device buffer (x fastest).
cudaError_t launchGatherBoxF(const float* src, GridDims dims, CellBox box,
                             float* dst, cudaStream_t stream);

/// @brief Gather the ownership of a box as floats: 0 for non-solid cells,
/// 1 + owner byte for solid ones (foilcfd_field FOILCFD_FIELD_SOLID).
cudaError_t launchGatherSolid(const std::uint8_t* flags,
                              const std::uint8_t* ownerMap, GridDims dims,
                              CellBox box, float* dst, cudaStream_t stream);

/// @brief Block means of the macroscopic fields over plain fluid cells
/// (foilcfd_read_field_blocks). Block (i, j, k) covers cells
/// [i b, (i+1) b) x [j b, (j+1) b) x [k b, (k+1) b); the block grid is
/// @p out (floor(n / b) per axis). One thread per block writes five planar
/// arrays of out.cellCount() floats into @p dst: mean u, v, w, mean rho
/// (lattice units) and the fluid-cell count (as a float; 0 = no fluid).
/// @param u,v,w,rho Unpadded macroscopic arrays (LBMSolver::velocityField,
///                  deviceRho).
/// @param flags     Unpadded flag field (cellCount() bytes).
/// @param block     Cells per block edge (>= 1).
cudaError_t launchBlockMeans(const float* u, const float* v, const float* w,
                             const float* rho, const std::uint8_t* flags,
                             GridDims dims, int block, GridDims out, float* dst,
                             cudaStream_t stream);

/// @brief SI factors a plane slice applies on the device (foilcfd_read_slice).
struct SliceScales {
    float velocity = 1.0f;  ///< dx / dt: lattice speed to m/s.
    float pressure = 0.0f;  ///< rho_phys (dx/dt)^2 / 3: (rho - 1) to Pa.
    float vorticity = 1.0f; ///< 1 / dt: lattice velocity per cell to 1/s.
    float q = 1.0f;         ///< (dx / dt / U_ref)^2: lattice Q to Q / rate^2,
                            ///< rate = U_ref / dx (FOILCFD_SLICE_Q).
};

/// @brief Block means of one plane of the macroscopic fields, written as
/// binary16 bits (foilcfd_read_slice). One thread per pixel loops over its
/// block x block cells of the layer @p index along @p axis; only plain fluid
/// cells count, a pixel with none is the quiet NaN 0x7E00.
/// @param quantity 0 speed, 1 gauge pressure, 2 vorticity along the normal,
///                 3 / 4 the velocity component along the first / second
///                 in-plane axis, 5 the Q-criterion (full 3-D gradient,
///                 normalised by SliceScales::q).
/// @param axis     Plane normal: 0 x, 1 y, 2 z.
/// @param n0,n1    Pixel grid (in-plane axes in the order of the header).
cudaError_t launchSliceBlocks(const float* u, const float* v, const float* w,
                              const float* rho, const std::uint8_t* flags,
                              GridDims dims, int quantity, int axis, int index,
                              int block, int n0, int n1, SliceScales scales,
                              std::uint16_t* dst, cudaStream_t stream);

/// @brief SI factors of the downsampled live volume (foilcfd_read_volume).
struct VolumeScales {
    float velocity = 1.0f;  ///< dx / dt: lattice speed to m/s.
    float q = 1.0f;         ///< (dx / dt / U_ref)^2: lattice Q to Q / rate^2.
    float vorticity = 1.0f; ///< 1 / dt: lattice |omega| to 1/s.
};

/// @brief The downsampled live volume (foilcfd_read_volume): one thread per
/// output block loops its block^3 cells. At every plain fluid cell the full
/// velocity gradient is taken (central differences, one-sided next to a
/// wall or the grid's edge) and turned into Q = 0.5 (|Omega|^2 - |S|^2) and
/// |omega|; the block means of u, v, w, Q and |omega| are written as five
/// planar binary16 planes of out.cellCount() values each (x fastest), a
/// block with no fluid cell as the quiet NaN 0x7E00.
/// @param u,v,w  Unpadded macroscopic velocity (lattice units).
/// @param flags  Unpadded flag field.
/// @param block  Cells per block edge (>= 1).
/// @param out    The block grid (floor(n / block) per axis).
/// @param dst    Device buffer of 5 * out.cellCount() binary16 values.
cudaError_t launchVolumeBlocks(const float* u, const float* v, const float* w,
                               const std::uint8_t* flags, GridDims dims, int block,
                               GridDims out, VolumeScales scales, std::uint16_t* dst,
                               cudaStream_t stream);

/// @brief Order-independent 64-bit fingerprint of a lattice buffer: every
/// real cell's flag byte and the bit patterns of its kQ populations are
/// mixed per cell (splitmix64), and the per-cell hashes are summed modulo
/// 2^64, so the result does not depend on the order threads finish in.
/// @param lattice Buffer to hash (padded view).
/// @param out     Device accumulator (one value), zeroed here.
cudaError_t launchStateFingerprint(DeviceLatticeView lattice,
                                   unsigned long long* out, cudaStream_t stream);

} // namespace lib
} // namespace foilcfd
