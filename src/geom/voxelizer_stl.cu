// GPU ray-parity STL voxelizer (plan section 7.3): triangle upload, one
// thread per (y,z) row casting a +x ray through the brute-force triangle
// list (shared-memory tiled), in-thread crossing sort, odd/even span fill,
// and atomic counting of bad-parity rows so non-watertight input becomes a
// UI warning instead of garbage flags. Then the thin-wall surface pass:
// a per-triangle thickness probe (short inward rays, Moeller-Trumbore) and a
// conservative triangle-box overlap marking (Akenine-Moeller 2001) of the
// cells thin triangles cross, so sub-cell walls stay walls.
// FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE

#include "voxelizer_stl.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <vector>

namespace foilcfd {
namespace {

// ===========================================================================
// Tuning constants.
// ===========================================================================

/// Threads per block. Rows are independent and the kernel is bound by the
/// triangle loop, not occupancy games — 128 keeps shared memory per SM low.
constexpr int kRowBlockSize = 128;

/// Triangles staged per shared-memory tile. 128 * 9 floats = 4.5 KB shared;
/// every thread in the block tests the same staged triangle, so the global
/// triangle buffer is read once per BLOCK instead of once per THREAD —
/// a ~kRowBlockSize-fold cut in global traffic for the brute-force loop.
constexpr int kTriangleTile = 128;

/// Per-row crossing capacity. A +x ray through any sane closed part crosses
/// a handful of surfaces; 64 allows extremely convoluted geometry (32 solid
/// spans on one row). Rows that exceed it are reported like odd-parity rows
/// and left fluid — never trusted, never overrun.
constexpr int kMaxCrossingsPerRow = 64;

/// Sample-point jitter in cells. Rays are cast at cell centers (y+0.5,
/// z+0.5); meshes scaled/translated by the import modal routinely land
/// vertices and axis-aligned edges EXACTLY on those half-integer lines
/// (e.g. a box face after scale-to-chord), and a ray through a shared edge
/// either double-counts or zero-counts with a strict inside test. Nudging
/// the sample point breaks every such tie at a geometric cost (~0.02% of a
/// cell) far below stair-step voxelization error. The two axes get
/// DIFFERENT offsets on purpose: quad-meshed faces carry 45-degree
/// diagonals through lattice-aligned vertices, and an equal jitter would
/// keep every y==z sample exactly on those shared diagonals (verified the
/// hard way on a cube — entire diagonal rows came back with 0 crossings).
constexpr float kRaySampleJitterY = 1.0f / 4096.0f;
constexpr float kRaySampleJitterZ = 1.0f / 8192.0f;

// ===========================================================================
// Ray/triangle crossing test.
//
// The ray is the line { (t, py, pz) : t in R } traversed toward +x, so the
// 3D intersection collapses to 2D: project the triangle onto the (y,z)
// plane, test the point (py, pz) with barycentric edge functions, and if it
// is strictly inside, interpolate the crossing's x from the vertices with
// the same barycentric weights. Triangles parallel to the ray project to
// zero area, make the all-same-sign test fail, and are skipped — their
// boundary contribution belongs to the adjacent non-parallel facets.
//
// Edge functions (u = y, v = z), one per triangle edge, each measuring the
// signed parallelogram area between the edge and the sample point:
//   w0 = e(b, c, p),  w1 = e(c, a, p),  w2 = e(a, b, p)
// All three strictly positive (CCW projection) or strictly negative (CW)
// means strictly inside; the crossing is x = (w0*ax + w1*bx + w2*cx) / sum.
// ===========================================================================

/// @brief Strict-interior ray-parity crossing test, +x ray at (py, pz).
/// constexpr + __host__ __device__ so the compile-time sanity checks below
/// exercise the EXACT code the kernel runs.
/// @return True if the ray crosses the triangle's interior; *xOut = crossing x.
__host__ __device__ constexpr bool rayCrossingX(float ax, float ay, float az,
                                                float bx, float by, float bz,
                                                float cx, float cy, float cz,
                                                float py, float pz,
                                                float* xOut) {
    // Edge functions in the (y,z) projection. Sign convention: w0 pairs with
    // vertex a (edge b->c), w1 with b (edge c->a), w2 with c (edge a->b).
    const float w0 = (cy - by) * (pz - bz) - (cz - bz) * (py - by);
    const float w1 = (ay - cy) * (pz - cz) - (az - cz) * (py - cy);
    const float w2 = (by - ay) * (pz - az) - (bz - az) * (py - ay);

    // Strict interior only: on-edge hits (all w >= 0 with one == 0) are
    // EXCLUDED, because a shared edge would then be counted by both facets
    // and flip parity. The host-side jitter makes exact zeros measure-zero.
    const bool allPos = (w0 > 0.0f) && (w1 > 0.0f) && (w2 > 0.0f);
    const bool allNeg = (w0 < 0.0f) && (w1 < 0.0f) && (w2 < 0.0f);
    if (!(allPos || allNeg)) return false;

    // Barycentric interpolation of x. sum != 0 is guaranteed here: all three
    // weights share one sign, so their sum is bounded away from zero.
    const float sum = w0 + w1 + w2;
    *xOut = (w0 * ax + w1 * bx + w2 * cx) / sum;
    return true;
}

// ===========================================================================
// Compile-time sanity of the intersector against a hand-computed cube wall.
//
// Take the -x face of an axis-aligned box, lying in the plane x = 2, split
// into the usual two triangles; plus one slanted triangle in the plane
// x = y for the interpolation path. All arithmetic below is exact in FP32
// (small integers), so the asserts compare with == legitimately.
//
// Case 1: wall triangle a=(2,0,0) b=(2,4,0) c=(2,0,4), ray at (py,pz)=(1,1).
//   w0 = (0-4)(1-0) - (4-0)(1-4) = -4 + 12 = 8
//   w1 = (0-0)(1-4) - (0-4)(1-0) =  0 +  4 = 4
//   w2 = (4-0)(1-0) - (0-0)(1-0) =  4 -  0 = 4   -> all positive, inside
//   x  = (8*2 + 4*2 + 4*2) / 16 = 32/16 = 2      -> crossing at the wall. OK
// Case 2: the face's OTHER triangle a=(2,4,4) b=(2,0,4) c=(2,4,0), same ray:
//   w0 = (4-0)(1-4) - (0-4)(1-0) = -12 + 4 = -8
//   w1 = (4-4)(1-0) - (4-0)(1-0) =   0 - 4 = -4
//   w2 = (0-4)(1-4) - (4-4)(1-4) =  12 - 0 = 12  -> mixed signs, miss. OK
//   (Together cases 1+2 prove a cube face yields exactly ONE crossing.)
// Case 3: slanted triangle a=(0,0,0) b=(4,4,0) c=(0,0,4) (plane x = y):
//   w0 = (0-4)(1-0) - (4-0)(1-4) = 8, w1 = 4, w2 = 4 -> inside
//   x  = (8*0 + 4*4 + 4*0) / 16 = 1 = py            -> x == y as required. OK
// Case 4: ray (3,3) against case-1 wall: 3+3 > 4 puts it outside the
//   triangle's projected hypotenuse -> miss.
// ===========================================================================

/// Constexpr harness: returns the crossing x, or -1e30f on a miss.
constexpr float testCrossingX(float ax, float ay, float az, float bx, float by,
                              float bz, float cx, float cy, float cz, float py,
                              float pz) {
    float x = -1e30f;
    const bool hit = rayCrossingX(ax, ay, az, bx, by, bz, cx, cy, cz, py, pz, &x);
    return hit ? x : -1e30f;
}

static_assert(testCrossingX(2, 0, 0, 2, 4, 0, 2, 0, 4, 1, 1) == 2.0f,
              "cube wall: +x ray at (1,1) must cross x=2 plane at x=2");
static_assert(testCrossingX(2, 4, 4, 2, 0, 4, 2, 4, 0, 1, 1) == -1e30f,
              "cube wall: second face triangle must NOT also count (1,1)");
static_assert(testCrossingX(0, 0, 0, 4, 4, 0, 0, 0, 4, 1, 1) == 1.0f,
              "slanted plane x=y: crossing at y=1 must interpolate to x=1");
static_assert(testCrossingX(2, 0, 0, 2, 4, 0, 2, 0, 4, 3, 3) == -1e30f,
              "cube wall: ray outside the projected triangle must miss");

// ===========================================================================
// The kernel. One thread per (y,z) row; triangle loop tiled through shared
// memory; crossings sorted in-thread (insertion sort — the list is tiny);
// SOLID written only over Fluid so Inlet/Outlet/Slip stamps survive.
// ===========================================================================

__global__ void rayParityFillKernel(const float* __restrict__ tris,
                                    std::uint32_t triCount, int nx, int ny,
                                    int nz, std::uint8_t* __restrict__ flags,
                                    int* __restrict__ badRowCounter,
                                    int* __restrict__ solidCellCounter) {
    __shared__ float tile[kTriangleTile * 9];

    const long long rowCount = static_cast<long long>(ny) * nz;
    const long long row =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    // Out-of-range threads stay alive to help with the cooperative shared-
    // memory loads (every __syncthreads() must be reached by the whole block).
    const bool active = row < rowCount;
    const int y = active ? static_cast<int>(row % ny) : 0;
    const int z = active ? static_cast<int>(row / ny) : 0;

    // Cell-center sample line, jittered off exact half-integer alignment
    // with per-axis offsets (see the kRaySampleJitter* rationale above).
    const float py = static_cast<float>(y) + 0.5f + kRaySampleJitterY;
    const float pz = static_cast<float>(z) + 0.5f + kRaySampleJitterZ;

    float xs[kMaxCrossingsPerRow];
    int nCross = 0;
    bool overflow = false;

    // Brute force over all triangles (plan 7.3: acceptable to ~200k), staged
    // through shared memory in kTriangleTile chunks.
    for (std::uint32_t base = 0; base < triCount; base += kTriangleTile) {
        const std::uint32_t tileCount =
            (triCount - base < static_cast<std::uint32_t>(kTriangleTile))
                ? triCount - base
                : static_cast<std::uint32_t>(kTriangleTile);
        // Cooperative, coalesced load of the tile's 9*tileCount floats.
        for (std::uint32_t i = threadIdx.x; i < tileCount * 9u; i += blockDim.x) {
            tile[i] = tris[static_cast<std::size_t>(base) * 9u + i];
        }
        __syncthreads();

        if (active && !overflow) {
            for (std::uint32_t t = 0; t < tileCount; ++t) {
                const float* v = &tile[t * 9u];
                float xHit = 0.0f;
                if (rayCrossingX(v[0], v[1], v[2], v[3], v[4], v[5], v[6],
                                 v[7], v[8], py, pz, &xHit)) {
                    if (nCross < kMaxCrossingsPerRow) xs[nCross++] = xHit;
                    else overflow = true; // keep counting? no — row is condemned
                }
            }
        }
        __syncthreads(); // tile must not be overwritten while others still read
    }

    if (!active) return;

    // Parity verdict. Odd crossing count = the ray entered the solid and
    // never left (or vice versa) — the mesh is not watertight along this
    // row. Per plan 7.3 the row is left FLUID and counted for the warning;
    // overflow rows get the same conservative treatment.
    if (overflow || (nCross & 1)) {
        atomicAdd(badRowCounter, 1);
        return;
    }
    if (nCross == 0) return; // empty row, nothing to fill

    // In-thread insertion sort: nCross <= 64 and is typically 2-6, where
    // insertion sort beats anything with setup cost.
    for (int i = 1; i < nCross; ++i) {
        const float key = xs[i];
        int j = i - 1;
        while (j >= 0 && xs[j] > key) {
            xs[j + 1] = xs[j];
            --j;
        }
        xs[j + 1] = key;
    }

    // Fill alternate spans: cells whose center x+0.5 lies strictly between
    // crossing 2k (entry) and 2k+1 (exit) are inside the solid.
    //   first cell: smallest integer x with x + 0.5 > xEnter
    //   last  cell: largest  integer x with x + 0.5 < xExit
    // floor/ceil +-1 give the STRICT bounds even when the crossing sits
    // exactly on a cell center (surface-grazing cells stay fluid — the
    // half-way bounce-back wall lands at the face either way).
    int marked = 0;
    const long long rowBase =
        static_cast<long long>(nx) * (y + static_cast<long long>(ny) * z);
    for (int i = 0; i + 1 < nCross; i += 2) {
        int x0 = static_cast<int>(floorf(xs[i] - 0.5f)) + 1;
        int x1 = static_cast<int>(ceilf(xs[i + 1] - 0.5f)) - 1;
        // Geometry may stick out of the domain; clamp the span, never the ray.
        if (x0 < 0) x0 = 0;
        if (x1 > nx - 1) x1 = nx - 1;
        for (int x = x0; x <= x1; ++x) {
            std::uint8_t* cell = flags + rowBase + x;
            // SOLID is OR'd in semantically: only plain Fluid cells convert,
            // so the boundary stamps (Inlet/Outlet/Slip*) and any previously
            // stamped solids are preserved exactly as the header promises.
            if (*cell == static_cast<std::uint8_t>(CellFlag::Fluid)) {
                *cell = static_cast<std::uint8_t>(CellFlag::Solid);
                ++marked;
            }
        }
    }
    if (marked > 0) atomicAdd(solidCellCounter, marked);
}

// ===========================================================================
// Thin-wall surface pass: tuning and small constexpr vector helpers.
//
// The helpers are constexpr __host__ __device__ so the static_asserts below
// run the EXACT arithmetic the kernels run, as for rayCrossingX above.
// ===========================================================================

/// Threads per block of the thickness kernel (one thread per triangle).
constexpr int kThinBlockSize = 128;

/// Threads per block of the surface kernel (one BLOCK per thin triangle,
/// its threads striding over the cells of the triangle's bounding box).
constexpr int kSurfaceBlockSize = 128;

/// Threads per block of the finalize kernel (one thread per cell).
constexpr int kFinalizeBlockSize = 256;

/// Start of every thickness ray [cells]: hits closer than this are the
/// triangle's own coplanar neighbours meeting the ray at its origin, not an
/// opposing wall.
constexpr float kThinRayStart = 1.0e-4f;

/// Twice-area below which a triangle has no usable normal [cells^2].
constexpr float kMinTwiceArea = 1.0e-12f;

/// Temporary flag the surface kernel writes over plain Fluid cells. Many
/// blocks may hit one cell; they all write the same byte (a benign race),
/// and the finalize kernel then turns each mark into Solid exactly once and
/// counts it, so the reported count is exact and order-independent. It is
/// above every CellFlag value, so it can never be mistaken for one.
constexpr std::uint8_t kSurfaceMark = 0xFE;
static_assert(kSurfaceMark > static_cast<std::uint8_t>(CellFlag::Interface),
              "the surface mark must not collide with a real cell flag");

/// @brief |x| without <cmath> (usable in constant expressions).
__host__ __device__ constexpr float absf(float x) { return x < 0.0f ? -x : x; }

/// @brief Smallest / largest of three.
__host__ __device__ constexpr float min3f(float a, float b, float c) {
    return a < b ? (a < c ? a : c) : (b < c ? b : c);
}
__host__ __device__ constexpr float max3f(float a, float b, float c) {
    return a > b ? (a > c ? a : c) : (b > c ? b : c);
}

// ===========================================================================
// Segment/triangle hit (Moeller & Trumbore 1997, two-sided).
//
// The segment is o + t d, t in (tMin, tMax), d a unit vector. Solving
// o + t d = v0 + u e1 + v e2 with Cramer's rule:
//   p = d x e2, det = e1 . p          (det ~ 0: segment parallel to the plane)
//   s = o - v0, u = (s . p) / det     (outside unless 0 <= u <= 1)
//   q = s x e1, v = (d . q) / det     (outside unless v >= 0, u + v <= 1)
//   t = (e2 . q) / det
// Edges count as hits (inclusive): only "is there a wall within reach"
// matters here, so a hit through a shared edge counted twice is harmless.
// ===========================================================================

/// @brief Does the open segment (tMin, tMax) along unit @p d from @p o hit
/// the triangle (9 floats)?
__host__ __device__ constexpr bool segmentHitsTriangle(const float* o, const float* d,
                                                       const float* v, float tMin,
                                                       float tMax) {
    const float e1[3] = {v[3] - v[0], v[4] - v[1], v[5] - v[2]};
    const float e2[3] = {v[6] - v[0], v[7] - v[1], v[8] - v[2]};
    const float p[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2],
                        d[0] * e2[1] - d[1] * e2[0]};
    const float det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    // Parallel (or degenerate) triangle: no single crossing point.
    if (det > -1.0e-12f && det < 1.0e-12f) return false;
    const float inv = 1.0f / det;
    const float s[3] = {o[0] - v[0], o[1] - v[1], o[2] - v[2]};
    const float u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
    if (u < 0.0f || u > 1.0f) return false;
    const float q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2],
                        s[0] * e1[1] - s[1] * e1[0]};
    const float w = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
    if (w < 0.0f || u + w > 1.0f) return false;
    // Distance along the segment; only (tMin, tMax) counts as "within reach".
    const float t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
    return t > tMin && t < tMax;
}

// ===========================================================================
// Triangle/box overlap (Akenine-Moeller 2001, "Fast 3D Triangle-Box Overlap
// Testing"), for an axis-aligned cube of half size h centred at the origin
// (the caller translates the triangle by the cell centre first).
//
// By the separating axis theorem a convex triangle and a box are disjoint
// iff one of 13 axes separates their projections:
//   - the 9 cross products of the box axes with the triangle edges,
//   - the 3 box axes (the triangle's AABB against the box),
//   - the triangle's normal (its plane against the box).
// Each test compares the triangle's projected interval [min p, max p] with
// the box's [-r, r], r = h (|a_x| + |a_y| + |a_z|). Touching counts as
// overlap (strict > rejects only), so a facet lying exactly on a cell face
// marks the cells on both sides: conservative, never a hole.
// ===========================================================================

/// @brief Does the triangle @p v (9 floats, box-centred coordinates) overlap
/// the cube [-h, h]^3?
__host__ __device__ constexpr bool triangleOverlapsBox(const float* v, float h) {
    const float v0[3] = {v[0], v[1], v[2]};
    const float v1[3] = {v[3], v[4], v[5]};
    const float v2[3] = {v[6], v[7], v[8]};
    const float edges[3][3] = {{v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]},
                               {v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]},
                               {v0[0] - v2[0], v0[1] - v2[1], v0[2] - v2[2]}};

    // ---- the 9 edge-cross-axis tests --------------------------------------
    // axis = unit_k x e: unit_x x e = (0, -e_z, e_y), and so on cyclically.
    for (int j = 0; j < 3; ++j) {
        const float* e = edges[j];
        for (int k = 0; k < 3; ++k) {
            float a[3] = {0.0f, 0.0f, 0.0f};
            if (k == 0) { a[1] = -e[2]; a[2] = e[1]; }
            else if (k == 1) { a[0] = e[2]; a[2] = -e[0]; }
            else { a[0] = -e[1]; a[1] = e[0]; }
            const float p0 = a[0] * v0[0] + a[1] * v0[1] + a[2] * v0[2];
            const float p1 = a[0] * v1[0] + a[1] * v1[1] + a[2] * v1[2];
            const float p2 = a[0] * v2[0] + a[1] * v2[1] + a[2] * v2[2];
            const float r = h * (absf(a[0]) + absf(a[1]) + absf(a[2]));
            // A zero axis (edge parallel to unit_k) gives p = r = 0: no reject.
            if (min3f(p0, p1, p2) > r || max3f(p0, p1, p2) < -r) return false;
        }
    }

    // ---- the 3 box-axis tests (AABB against AABB) -------------------------
    for (int k = 0; k < 3; ++k) {
        if (min3f(v0[k], v1[k], v2[k]) > h || max3f(v0[k], v1[k], v2[k]) < -h) return false;
    }

    // ---- the plane test ---------------------------------------------------
    // Plane n . x = n . v0; the box reaches r = h (|n_x| + |n_y| + |n_z|)
    // along n from its centre (the origin).
    const float* e0 = edges[0];
    const float* e1 = edges[1];
    const float n[3] = {e0[1] * e1[2] - e0[2] * e1[1], e0[2] * e1[0] - e0[0] * e1[2],
                        e0[0] * e1[1] - e0[1] * e1[0]};
    const float dist = n[0] * v0[0] + n[1] * v0[1] + n[2] * v0[2];
    const float r = h * (absf(n[0]) + absf(n[1]) + absf(n[2]));
    return !(dist > r || dist < -r);
}

// ===========================================================================
// Compile-time checks of both tests on hand-worked cases (small integers and
// halves, exact in FP32).
//
// Segment: plate faces y = 0 and y = 0.25 over [0,4]x[0,4] in x,z.
//   Top-face triangle a=(0,.25,0) b=(4,.25,0) c=(0,.25,4); a ray from the
//   bottom face at (1,0,1) going +y: e1=(4,0,0), e2=(0,0,4), d=(0,1,0),
//   p = d x e2 = (4,0,0), det = 16, s = (1,-.25,1), u = 4/16 = .25,
//   q = s x e1 = (0,4,1), w = 4/16 = .25, t = 4/16 = .25 -> hit at 0.25.
//   The same ray limited to t < 0.2 misses; going -y it misses.
// Box: cube [-.5,.5]^3.
//   A triangle in the plane y = 0.4 spanning the box: overlaps.
//   The same triangle at y = 0.6: the y AABB test separates it.
//   A tilted triangle near the corner, plane x + y + z = 1.6 (corner
//   (.5,.5,.5) reaches 1.5 < 1.6): every AABB overlaps but the plane test
//   separates it. At x + y + z = 1.4 it overlaps.
//   The triangle (1.25,0,0),(0,1.25,0),(1.25,1.25,0) lies in the plane
//   z = 0 through the box and its AABB overlaps the box on every axis, but
//   it is the region x + y >= 1.25 and the box reaches x + y = 1 only: the
//   edge-cross axis unit_z x e0 = (-1.25,-1.25,0) projects it to
//   [-3.125, -1.5625] against the box's [-1.25, 1.25] and separates it.
// ===========================================================================

/// Constexpr harnesses (array arguments built in place).
constexpr bool testSegment(float ox, float oy, float oz, float dy, float tMax) {
    const float o[3] = {ox, oy, oz};
    const float d[3] = {0.0f, dy, 0.0f};
    const float v[9] = {0.0f, 0.25f, 0.0f, 4.0f, 0.25f, 0.0f, 0.0f, 0.25f, 4.0f};
    return segmentHitsTriangle(o, d, v, kThinRayStart, tMax);
}
constexpr bool testBox(float ax, float ay, float az, float bx, float by, float bz,
                       float cx, float cy, float cz) {
    const float v[9] = {ax, ay, az, bx, by, bz, cx, cy, cz};
    return triangleOverlapsBox(v, 0.5f);
}

static_assert(testSegment(1.0f, 0.0f, 1.0f, 1.0f, 1.0f),
              "a ray from a plate's bottom face must meet its top face 0.25 away");
static_assert(!testSegment(1.0f, 0.0f, 1.0f, 1.0f, 0.2f),
              "the opposite face 0.25 away is out of reach of a 0.2 segment");
static_assert(!testSegment(1.0f, 0.0f, 1.0f, -1.0f, 1.0f),
              "a ray pointing away from the opposite face must miss it");
static_assert(testBox(-2, 0.4f, -2, 2, 0.4f, -2, 0, 0.4f, 2),
              "a facet through the box at y = 0.4 overlaps it");
static_assert(!testBox(-2, 0.6f, -2, 2, 0.6f, -2, 0, 0.6f, 2),
              "the same facet at y = 0.6 is separated by the y axis");
static_assert(!testBox(1.6f, 0, 0, 0, 1.6f, 0, 0, 0, 1.6f),
              "a corner facet on x + y + z = 1.6 is separated by its plane");
static_assert(testBox(1.4f, 0, 0, 0, 1.4f, 0, 0, 0, 1.4f),
              "a corner facet on x + y + z = 1.4 cuts the corner");
static_assert(!testBox(1.25f, 0, 0, 0, 1.25f, 0, 1.25f, 1.25f, 0),
              "a facet beyond the corner edge is separated by an edge-cross axis");

// ===========================================================================
// Kernel 1: local thickness per triangle.
//
// One thread per triangle. Its four sample points (centroid, centroid-vertex
// midpoints) each cast a segment of length thinCells along the inward unit
// normal. The pass over all other triangles is tiled through shared memory
// (as in rayParityFillKernel) and each staged triangle is first tested
// against the bounding box of the four segments, which rejects nearly every
// pair with six comparisons. A thin triangle appends its index through an
// atomic counter (order is irrelevant downstream).
// ===========================================================================

__global__ void thinTriangleKernel(const float* __restrict__ tris,
                                   std::uint32_t triCount, float orientation,
                                   float thinCells,
                                   std::uint32_t* __restrict__ ids,
                                   unsigned int* __restrict__ idCount) {
    __shared__ float tile[kTriangleTile * 9];

    const std::uint32_t self = blockIdx.x * blockDim.x + threadIdx.x;
    // Tail threads stay alive for the cooperative tile loads (every
    // __syncthreads() must be reached by the whole block).
    const bool active = self < triCount;

    // ---- own triangle, inward normal and sample points ---------------------
    float o[4][3] = {};
    float d[3] = {0.0f, 0.0f, 0.0f};
    float lo[3] = {0.0f, 0.0f, 0.0f}, hi[3] = {0.0f, 0.0f, 0.0f};
    bool usable = false;
    if (active) {
        const float* v = tris + static_cast<std::size_t>(self) * 9u;
        const float e1[3] = {v[3] - v[0], v[4] - v[1], v[5] - v[2]};
        const float e2[3] = {v[6] - v[0], v[7] - v[1], v[8] - v[2]};
        const float n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                            e1[0] * e2[1] - e1[1] * e2[0]};
        const float len = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        // A zero-area or non-finite triangle has no inside to measure.
        usable = isfinite(len) && len > kMinTwiceArea;
        if (usable) {
            // Winding normal points out of a positively oriented mesh;
            // inward is its opposite, flipped again for an inverted mesh.
            const float s = -orientation / len;
            d[0] = n[0] * s; d[1] = n[1] * s; d[2] = n[2] * s;
            float g[3];
            for (int k = 0; k < 3; ++k) g[k] = (v[k] + v[3 + k] + v[6 + k]) * (1.0f / 3.0f);
            for (int k = 0; k < 3; ++k) {
                o[0][k] = g[k];
                o[1][k] = 0.5f * (g[k] + v[k]);
                o[2][k] = 0.5f * (g[k] + v[3 + k]);
                o[3][k] = 0.5f * (g[k] + v[6 + k]);
            }
            // Bounding box of the four segments, for the per-pair reject.
            for (int k = 0; k < 3; ++k) {
                lo[k] = hi[k] = o[0][k];
                for (int sIdx = 0; sIdx < 4; ++sIdx) {
                    const float a = o[sIdx][k], b = o[sIdx][k] + thinCells * d[k];
                    lo[k] = fminf(lo[k], fminf(a, b));
                    hi[k] = fmaxf(hi[k], fmaxf(a, b));
                }
            }
        }
    }

    // ---- brute force over every other triangle, tiled ----------------------
    bool thin = false;
    for (std::uint32_t base = 0; base < triCount; base += kTriangleTile) {
        const std::uint32_t tileCount =
            (triCount - base < static_cast<std::uint32_t>(kTriangleTile))
                ? triCount - base
                : static_cast<std::uint32_t>(kTriangleTile);
        for (std::uint32_t i = threadIdx.x; i < tileCount * 9u; i += blockDim.x) {
            tile[i] = tris[static_cast<std::size_t>(base) * 9u + i];
        }
        __syncthreads();

        if (usable && !thin) {
            for (std::uint32_t t = 0; t < tileCount && !thin; ++t) {
                if (base + t == self) continue; // never the triangle itself
                const float* w = &tile[t * 9u];
                // AABB reject: the other triangle cannot be within reach.
                if (min3f(w[0], w[3], w[6]) > hi[0] || max3f(w[0], w[3], w[6]) < lo[0]) continue;
                if (min3f(w[1], w[4], w[7]) > hi[1] || max3f(w[1], w[4], w[7]) < lo[1]) continue;
                if (min3f(w[2], w[5], w[8]) > hi[2] || max3f(w[2], w[5], w[8]) < lo[2]) continue;
                for (int sIdx = 0; sIdx < 4; ++sIdx) {
                    if (segmentHitsTriangle(o[sIdx], d, w, kThinRayStart, thinCells)) {
                        thin = true;
                        break;
                    }
                }
            }
        }
        __syncthreads(); // the tile must not be overwritten while others read it
    }

    if (thin) {
        const unsigned int slot = atomicAdd(idCount, 1u);
        // slot < triCount always (each triangle appends at most once).
        if (slot < triCount) ids[slot] = self;
    }
}

// ===========================================================================
// Kernel 2: conservative marking of the cells a thin triangle crosses.
//
// One block per listed triangle; its threads stride over the cells of the
// triangle's bounding box (clamped to the grid) and run the exact overlap
// test on each. The box runs from ceil(min) - 1 to floor(max) per axis, so a
// vertex lying exactly on a cell face still reaches the cell on its other
// side (the overlap test counts touching, and the two must agree). Only
// plain Fluid cells are marked, with kSurfaceMark, never Solid directly:
// the finalize kernel converts and counts them.
// ===========================================================================

__global__ void surfaceMarkKernel(const float* __restrict__ tris,
                                  const std::uint32_t* __restrict__ ids,
                                  std::uint32_t idCount, std::uint32_t triCount,
                                  int nx, int ny, int nz,
                                  std::uint8_t* __restrict__ flags) {
    const std::uint32_t k = blockIdx.x;
    if (k >= idCount) return; // the whole block leaves together (no syncs)
    const std::uint32_t t = ids[k];
    if (t >= triCount) return; // a corrupt index never reads past the buffer

    float v[9];
    for (int i = 0; i < 9; ++i) v[i] = tris[static_cast<std::size_t>(t) * 9u + i];
    for (int i = 0; i < 9; ++i) {
        if (!isfinite(v[i])) return; // garbage coordinates mark nothing
    }

    // Cell range of the bounding box, clamped to the grid.
    int c0[3], c1[3];
    const int n[3] = {nx, ny, nz};
    for (int a = 0; a < 3; ++a) {
        const float mn = min3f(v[a], v[3 + a], v[6 + a]);
        const float mx = max3f(v[a], v[3 + a], v[6 + a]);
        // Entirely outside on this axis: nothing to mark.
        if (mx < 0.0f || mn > static_cast<float>(n[a])) return;
        c0[a] = static_cast<int>(ceilf(mn)) - 1;
        c1[a] = static_cast<int>(floorf(mx));
        if (c0[a] < 0) c0[a] = 0;
        if (c1[a] > n[a] - 1) c1[a] = n[a] - 1;
        if (c1[a] < c0[a]) return;
    }
    const long long sx = c1[0] - c0[0] + 1;
    const long long sy = c1[1] - c0[1] + 1;
    const long long sz = c1[2] - c0[2] + 1;
    const long long count = sx * sy * sz;

    for (long long q = threadIdx.x; q < count; q += blockDim.x) {
        const int x = c0[0] + static_cast<int>(q % sx);
        const int y = c0[1] + static_cast<int>((q / sx) % sy);
        const int z = c0[2] + static_cast<int>(q / (sx * sy));
        // Triangle in the coordinates of this cell's centre.
        const float cx = static_cast<float>(x) + 0.5f;
        const float cy = static_cast<float>(y) + 0.5f;
        const float cz = static_cast<float>(z) + 0.5f;
        const float local[9] = {v[0] - cx, v[1] - cy, v[2] - cz,
                                v[3] - cx, v[4] - cy, v[5] - cz,
                                v[6] - cx, v[7] - cy, v[8] - cz};
        if (!triangleOverlapsBox(local, 0.5f)) continue;
        std::uint8_t* cell =
            flags + (static_cast<long long>(x)
                     + static_cast<long long>(nx) * (y + static_cast<long long>(ny) * z));
        // Same value from every writer: a benign race, no atomics needed.
        if (*cell == static_cast<std::uint8_t>(CellFlag::Fluid)) *cell = kSurfaceMark;
    }
}

/// @brief Kernel 3: turn every kSurfaceMark into Solid and count them
/// (block count via __syncthreads_count, one atomic per block).
__global__ void surfaceFinalizeKernel(std::uint8_t* __restrict__ flags,
                                      long long cells, int* __restrict__ counter) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    int mine = 0;
    if (i < cells && flags[i] == kSurfaceMark) {
        flags[i] = static_cast<std::uint8_t>(CellFlag::Solid);
        mine = 1;
    }
    const int blockTotal = __syncthreads_count(mine);
    if (threadIdx.x == 0 && blockTotal > 0) atomicAdd(counter, blockTotal);
}

} // namespace

// ===========================================================================
// Host-side entry points.
// ===========================================================================

bool uploadTriangles(const StlMesh& mesh, DeviceTriangleBuffer* out,
                     std::string* error) {
    if (!out) return false;
    *out = DeviceTriangleBuffer{};
    if (mesh.triangles.empty()) {
        if (error) *error = "mesh has no triangles";
        return false;
    }

    // Flatten host triangles into the 9-floats-per-triangle device layout
    // the kernel's tiled loads expect. The file normals are deliberately
    // dropped — parity voxelization never consults them (plan 7.3).
    std::vector<float> flat;
    flat.reserve(mesh.triangles.size() * 9);
    for (const StlTriangle& t : mesh.triangles) {
        for (const Vec3f* v : {&t.v0, &t.v1, &t.v2}) {
            flat.push_back(v->x);
            flat.push_back(v->y);
            flat.push_back(v->z);
        }
    }

    float* d = nullptr;
    if (auto err = cudaMalloc(&d, flat.size() * sizeof(float)); err != cudaSuccess) {
        if (error) *error = cudaGetErrorString(err);
        return false;
    }
    if (auto err = cudaMemcpy(d, flat.data(), flat.size() * sizeof(float),
                              cudaMemcpyHostToDevice);
        err != cudaSuccess) {
        cudaFree(d);
        if (error) *error = cudaGetErrorString(err);
        return false;
    }
    out->vertices = d;
    out->count = static_cast<std::uint32_t>(mesh.triangles.size());
    return true;
}

void freeDeviceTriangles(DeviceTriangleBuffer* buf) {
    if (!buf || !buf->vertices) return;
    cudaFree(const_cast<float*>(buf->vertices));
    *buf = DeviceTriangleBuffer{};
}

StlVoxelizeResult voxelizeStlOnDevice(DeviceTriangleBuffer tris,
                                      const GridDims& dims,
                                      std::uint8_t* d_flags,
                                      cudaStream_t stream) {
    StlVoxelizeResult result;

    // Input validation up front — a null launch would "succeed" silently.
    if (!tris.vertices || tris.count == 0) {
        result.error = "no triangles uploaded";
        return result;
    }
    if (dims.nx <= 0 || dims.ny <= 0 || dims.nz <= 0 || !d_flags) {
        result.error = "invalid grid dimensions or null device flag buffer";
        return result;
    }

    // Two device counters: [0] bad-parity rows (odd crossings or overflow),
    // [1] cells newly marked SOLID. Allocated per call — voxelization is an
    // import/modal-time event, not a hot path.
    int* d_counters = nullptr;
    if (auto err = cudaMalloc(&d_counters, 2 * sizeof(int)); err != cudaSuccess) {
        result.error = cudaGetErrorString(err);
        return result;
    }
    auto failWith = [&](cudaError_t err) {
        result.error = cudaGetErrorString(err);
        cudaFree(d_counters);
        return result;
    };
    if (auto err = cudaMemsetAsync(d_counters, 0, 2 * sizeof(int), stream);
        err != cudaSuccess) {
        return failWith(err);
    }

    // One thread per (y,z) row; the kernel handles tail threads internally
    // so the launch just rounds up.
    const long long rows = static_cast<long long>(dims.ny) * dims.nz;
    const int blocks = static_cast<int>((rows + kRowBlockSize - 1) / kRowBlockSize);
    rayParityFillKernel<<<blocks, kRowBlockSize, 0, stream>>>(
        tris.vertices, tris.count, dims.nx, dims.ny, dims.nz, d_flags,
        d_counters, d_counters + 1);
    if (auto err = cudaGetLastError(); err != cudaSuccess) {
        return failWith(err);
    }

    // Read the diagnostics back. The pageable-host copy synchronizes the
    // transfer; the explicit stream sync afterwards also surfaces any kernel
    // runtime fault as a checkable error instead of leaking it downstream.
    int counters[2] = {0, 0};
    if (auto err = cudaMemcpyAsync(counters, d_counters, sizeof(counters),
                                   cudaMemcpyDeviceToHost, stream);
        err != cudaSuccess) {
        return failWith(err);
    }
    if (auto err = cudaStreamSynchronize(stream); err != cudaSuccess) {
        return failWith(err);
    }
    cudaFree(d_counters);

    result.oddParityRows = counters[0];
    result.solidCells = counters[1];
    result.ok = true;
    return result;
}

bool findThinTriangles(DeviceTriangleBuffer tris, float orientation,
                       float thinCells, std::uint32_t* d_ids,
                       std::uint32_t* outCount, cudaStream_t stream,
                       std::string* error) {
    // ---- defensive input checks: a bad launch would "succeed" silently ----
    if (outCount) *outCount = 0;
    if (!outCount || !d_ids) {
        if (error) *error = "null output for the thin-triangle list";
        return false;
    }
    if (!tris.vertices || tris.count == 0) {
        if (error) *error = "no triangles uploaded";
        return false;
    }
    if (!(thinCells > 0.0f) || !std::isfinite(thinCells)) {
        if (error) *error = "thin-wall threshold must be a positive number of cells";
        return false;
    }
    // Anything but -1 is treated as the usual outward winding.
    const float orient = orientation < 0.0f ? -1.0f : 1.0f;

    // One counter on the device: the number of thin triangles appended.
    unsigned int* d_count = nullptr;
    if (auto err = cudaMalloc(&d_count, sizeof(unsigned int)); err != cudaSuccess) {
        if (error) *error = cudaGetErrorString(err);
        return false;
    }
    auto fail = [&](cudaError_t err) {
        if (error) *error = cudaGetErrorString(err);
        cudaFree(d_count);
        return false;
    };
    if (auto err = cudaMemsetAsync(d_count, 0, sizeof(unsigned int), stream); err != cudaSuccess)
        return fail(err);

    // One thread per triangle, rounded up to whole blocks.
    const unsigned int blocks =
        static_cast<unsigned int>((static_cast<unsigned long long>(tris.count) + kThinBlockSize - 1)
                                  / kThinBlockSize);
    thinTriangleKernel<<<blocks, kThinBlockSize, 0, stream>>>(tris.vertices, tris.count, orient,
                                                              thinCells, d_ids, d_count);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return fail(err);

    // Read the count back; the sync also surfaces a kernel fault here.
    unsigned int count = 0;
    if (auto err = cudaMemcpyAsync(&count, d_count, sizeof(count), cudaMemcpyDeviceToHost, stream);
        err != cudaSuccess)
        return fail(err);
    if (auto err = cudaStreamSynchronize(stream); err != cudaSuccess) return fail(err);
    cudaFree(d_count);

    // The kernel appends at most once per triangle; clamp anyway.
    *outCount = count < tris.count ? count : tris.count;
    return true;
}

StlVoxelizeResult voxelizeSurfaceOnDevice(DeviceTriangleBuffer tris,
                                          const std::uint32_t* d_ids,
                                          std::uint32_t idCount,
                                          const GridDims& dims,
                                          std::uint8_t* d_flags,
                                          cudaStream_t stream) {
    StlVoxelizeResult result;

    // ---- input validation ---------------------------------------------------
    if (dims.nx <= 0 || dims.ny <= 0 || dims.nz <= 0 || !d_flags) {
        result.error = "invalid grid dimensions or null device flag buffer";
        return result;
    }
    if (idCount == 0) { // nothing thin: an ok pass that adds no cell
        result.ok = true;
        return result;
    }
    if (!d_ids || !tris.vertices || tris.count == 0) {
        result.error = "surface pass without triangles or indices";
        return result;
    }
    const long long cells = dims.cellCount();

    // Counter of cells this pass added.
    int* d_counter = nullptr;
    if (auto err = cudaMalloc(&d_counter, sizeof(int)); err != cudaSuccess) {
        result.error = cudaGetErrorString(err);
        return result;
    }
    auto failWith = [&](cudaError_t err) {
        result.error = cudaGetErrorString(err);
        cudaFree(d_counter);
        return result;
    };
    if (auto err = cudaMemsetAsync(d_counter, 0, sizeof(int), stream); err != cudaSuccess)
        return failWith(err);

    // ---- mark: one block per thin triangle ---------------------------------
    surfaceMarkKernel<<<idCount, kSurfaceBlockSize, 0, stream>>>(
        tris.vertices, d_ids, idCount, tris.count, dims.nx, dims.ny, dims.nz, d_flags);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return failWith(err);

    // ---- finalize: marks -> Solid, counted exactly once each ---------------
    const long long fblocks = (cells + kFinalizeBlockSize - 1) / kFinalizeBlockSize;
    if (fblocks > 0x7fffffffLL) {
        cudaFree(d_counter);
        result.error = "grid too large for the surface pass";
        return result;
    }
    surfaceFinalizeKernel<<<static_cast<unsigned int>(fblocks), kFinalizeBlockSize, 0, stream>>>(
        d_flags, cells, d_counter);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return failWith(err);

    // Read the count back; the sync surfaces any kernel fault as an error.
    int added = 0;
    if (auto err = cudaMemcpyAsync(&added, d_counter, sizeof(added), cudaMemcpyDeviceToHost, stream);
        err != cudaSuccess)
        return failWith(err);
    if (auto err = cudaStreamSynchronize(stream); err != cudaSuccess) return failWith(err);
    cudaFree(d_counter);

    result.solidCells = added;
    result.ok = true;
    return result;
}

StlVoxelizeResult voxelizeStl(const StlMesh& mesh, const GridDims& dims,
                              std::vector<std::uint8_t>& flags) {
    StlVoxelizeResult result;

    // The host field must already be the full boundary-stamped grid; a size
    // mismatch means the caller passed the wrong grid and the download below
    // would corrupt memory.
    const long long cellCount = dims.cellCount();
    if (cellCount <= 0 ||
        flags.size() != static_cast<std::size_t>(cellCount)) {
        result.error = "flag field size does not match grid dimensions";
        return result;
    }

    // Upload the triangle soup (one-shot path: tests and single imports; the
    // interactive modal keeps its own persistent DeviceTriangleBuffer).
    DeviceTriangleBuffer tris;
    std::string err;
    if (!uploadTriangles(mesh, &tris, &err)) {
        result.error = err;
        return result;
    }

    // Stage the host flags on device, voxelize, and pull the result back.
    std::uint8_t* d_flags = nullptr;
    auto cleanup = [&]() {
        if (d_flags) cudaFree(d_flags);
        freeDeviceTriangles(&tris);
    };
    if (auto cuerr = cudaMalloc(&d_flags, static_cast<std::size_t>(cellCount));
        cuerr != cudaSuccess) {
        result.error = cudaGetErrorString(cuerr);
        cleanup();
        return result;
    }
    if (auto cuerr = cudaMemcpy(d_flags, flags.data(),
                                static_cast<std::size_t>(cellCount),
                                cudaMemcpyHostToDevice);
        cuerr != cudaSuccess) {
        result.error = cudaGetErrorString(cuerr);
        cleanup();
        return result;
    }

    result = voxelizeStlOnDevice(tris, dims, d_flags, /*stream=*/nullptr);

    // Only a successful pass overwrites the caller's flags — on failure the
    // input field stays untouched (header contract: flags valid only when ok).
    if (result.ok) {
        if (auto cuerr = cudaMemcpy(flags.data(), d_flags,
                                    static_cast<std::size_t>(cellCount),
                                    cudaMemcpyDeviceToHost);
            cuerr != cudaSuccess) {
            result.ok = false;
            result.error = cudaGetErrorString(cuerr);
        }
    }
    cleanup();
    return result;
}

} // namespace foilcfd
