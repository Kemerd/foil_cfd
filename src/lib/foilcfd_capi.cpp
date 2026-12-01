/**
 * @file foilcfd_capi.cpp
 * @brief The headless library behind include/foilcfd/foilcfd.h: scene setup,
 *        grid build, stepping with moving walls and rotors, load and field
 *        readback, all behind a C ABI that never lets an exception escape.
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 * Pipeline at the first foilcfd_step:
 *   1. world -> tunnel rotation from the inflow direction (yaw, then pitch);
 *   2. reference speed = fastest of inflow, ground and rotor tips; the
 *      lattice scaling comes from units.h computeScalingFromCellSize;
 *   3. boundary flags on the host (inlet/outlet/slip, ground layer, z walls),
 *      uploaded as the BASE field with an owner byte per cell;
 *   4. every body's triangles go to lattice coordinates on the host, upload
 *      once, and voxelize on the GPU into a sub-box hugging the body; static
 *      bodies are stamped into the base, rotors into a working copy;
 *   5. the solver initializes from that field; the prescribed wall-velocity
 *      field (Ladd bounce-back) is armed when anything moves.
 * Each step batch then refreshes the wall velocity while the startup ramp
 * runs, advances the solver, advances rotor angles, and re-voxelizes rotors
 * on their period through LBMSolver::replaceFlagsOnDevice.
 */
#include "foilcfd/foilcfd.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <cuda_runtime.h>

#include "geom/stl.h"
#include "geom/voxelizer.h"
#include "geom/voxelizer_stl.cuh"
#include "lib/body_kernels.cuh"
#include "sim/lbm_solver.h"
#include "sim/units.h"

using namespace foilcfd;

namespace {

// ===========================================================================
// Internal error transport. Inside the library a failure is an ApiError
// exception; every exported function catches it (and everything else) at
// the boundary and turns it into a status code plus a sentence.
// ===========================================================================

/// @brief Carries a status and a human sentence to the ABI boundary.
struct ApiError : std::runtime_error {
    foilcfd_status code;
    ApiError(foilcfd_status c, const std::string& m) : std::runtime_error(m), code(c) {}
};

/// @brief Throw an ApiError (never returns).
[[noreturn]] void raise(foilcfd_status code, const std::string& msg) {
    throw ApiError(code, msg);
}

/// @brief Throw on a CUDA failure, naming what was being done.
void cudaCheck(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return;
    const foilcfd_status code = (err == cudaErrorMemoryAllocation)
                                    ? FOILCFD_ERR_OUT_OF_MEMORY
                                    : FOILCFD_ERR_CUDA;
    raise(code, std::string(what) + ": " + cudaGetErrorString(err));
}

/// Error sentence for calls that have no simulation (create, NULL handles).
thread_local std::string g_threadError;

// ===========================================================================
// Small double-precision vector helpers (host only).
// ===========================================================================
using V3 = std::array<double, 3>;
using M3 = std::array<double, 9>; // row-major

V3 v3(const double* p) { return {p[0], p[1], p[2]}; }
double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm(const V3& a) { return std::sqrt(dot(a, a)); }
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V3 scale(const V3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
V3 cross(const V3& a, const V3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
M3 identity3() { return {1, 0, 0, 0, 1, 0, 0, 0, 1}; }
V3 mul(const M3& m, const V3& v) {
    return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2]};
}
V3 mulT(const M3& m, const V3& v) { // transpose: the inverse of a rotation
    return {m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
            m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
            m[2] * v[0] + m[5] * v[1] + m[8] * v[2]};
}
M3 mul(const M3& a, const M3& b) {
    M3 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
    return r;
}
bool finite3(const double* p) {
    return p && std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

/// @brief Rodrigues rotation matrix about a unit axis by @p angle radians.
M3 axisAngle(const V3& unitAxis, double angle) {
    const double c = std::cos(angle), s = std::sin(angle), t = 1.0 - c;
    const double x = unitAxis[0], y = unitAxis[1], z = unitAxis[2];
    return {t * x * x + c,     t * x * y - s * z, t * x * z + s * y,
            t * x * y + s * z, t * y * y + c,     t * y * z - s * x,
            t * x * z - s * y, t * y * z + s * x, t * z * z + c};
}

// ===========================================================================
// Scene objects.
// ===========================================================================

/// @brief One STL body: its world-frame triangles, its role, and what the
/// build made of it on the device.
struct Body {
    std::string        name;
    std::vector<float> world;      ///< 9 floats per triangle, world frame [m].
    V3   translation{0, 0, 0};     ///< Transform translation (default moment point).
    V3   momentRef{0, 0, 0};       ///< Moment point, world [m].
    bool momentRefSet = false;
    std::int64_t openEdges = 0;    ///< Watertightness census result.

    // ---- rotor ----
    bool   rotor = false;
    V3     axisW{1, 0, 0};         ///< Unit axis, world.
    V3     pointW{0, 0, 0};        ///< Point on the axis, world [m].
    double omega = 0.0;            ///< [rad/s], right-hand about axisW.
    int    revoxRequested = 0;     ///< 0 = automatic.
    double tipRadiusM = 0.0;       ///< Largest vertex distance from the axis.

    // ---- build products ----
    float*        dTris = nullptr; ///< Lattice-frame triangles at angle 0.
    float*        dWork = nullptr; ///< Mapped copy the voxelizer reads.
    std::uint32_t triCount = 0;
    lib::CellBox  box;             ///< Voxelization sub-box.
    std::uint8_t* dSub = nullptr;  ///< Sub-box flag scratch.
    V3     axisT{1, 0, 0};         ///< Unit axis, tunnel frame.
    V3     pointL{0, 0, 0};        ///< Axis point, lattice cells.
    double omegaLat = 0.0;         ///< [rad/step].
    double angle = 0.0;            ///< Turned so far [rad].
    std::int64_t revoxCount = 0;
    std::int64_t solidCells = 0;
    int          oddRows = 0;
};

/// @brief Wall-clock seconds helper.
double nowSeconds() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

/// @brief Parse "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" (prefix optional)
/// into 16 bytes. False on anything that is not 32 hex digits.
bool parseUuid(const char* text, unsigned char out[16]) {
    if (!text) return false;
    std::string s(text);
    if (s.rfind("GPU-", 0) == 0 || s.rfind("gpu-", 0) == 0) s = s.substr(4);
    int nibbles = 0;
    for (char ch : s) {
        if (ch == '-') continue;
        int v;
        if (ch >= '0' && ch <= '9') v = ch - '0';
        else if (ch >= 'a' && ch <= 'f') v = ch - 'a' + 10;
        else if (ch >= 'A' && ch <= 'F') v = ch - 'A' + 10;
        else return false;
        if (nibbles >= 32) return false;
        if ((nibbles & 1) == 0) out[nibbles / 2] = static_cast<unsigned char>(v << 4);
        else out[nibbles / 2] |= static_cast<unsigned char>(v);
        ++nibbles;
    }
    return nibbles == 32;
}

} // namespace

// ===========================================================================
// The opaque handle.
// ===========================================================================
struct foilcfd_sim {
    foilcfd_config cfg{};
    std::string    lastError;
    int            device = 0;
    std::string    deviceName;

    // ---- scene ----
    std::vector<Body> bodies;
    bool groundOn = false;
    V3   groundW{0, 0, 0};

    // ---- build state ----
    bool   built = false;
    bool   dead  = false;          ///< Diverged: steps refused from here on.
    M3     R = identity3();        ///< world -> tunnel.
    GridDims dims{};
    bool   periodicZ = false;
    double nuPhys = 0.0;
    LatticeScaling sc{};
    double uRef = 0.0, refLen = 0.0;
    bool   moving = false;         ///< Ground speed or rotors present.
    cudaStream_t stream = nullptr;
    std::unique_ptr<LBMSolver> solver;

    // ---- device fields owned by the library ----
    std::uint8_t*  dFlags = nullptr;     ///< Current unpadded flags.
    std::uint8_t*  dOwner = nullptr;     ///< Current owner bytes.
    std::uint8_t*  dBaseFlags = nullptr; ///< Boundaries + ground + static bodies.
    std::uint8_t*  dBaseOwner = nullptr;
    std::uint16_t* dUw[3] = {nullptr, nullptr, nullptr};
    lib::OwnerMotion* dMotion = nullptr;
    float*  dRefs  = nullptr;
    double* dLoads = nullptr;
    float*  dGather = nullptr;
    std::size_t gatherCap = 0;

    // ---- clocks ----
    std::int64_t steps = 0;
    float  slipFactor = -1.0f;
    bool   slipDirty = true;
    int    revoxEvery = 0;
    std::int64_t sinceRevox = 0;
    double mlups = 0.0;

    // ---- load cache ----
    std::vector<double> hLoads;
    std::int64_t loadsStep = -1;

    ~foilcfd_sim() { release(); }

    /// @brief Free every device allocation (safe to repeat).
    void release() {
        if (solver) { solver->shutdown(); solver.reset(); }
        for (Body& b : bodies) {
            cudaFree(b.dTris); b.dTris = nullptr;
            cudaFree(b.dWork); b.dWork = nullptr;
            cudaFree(b.dSub);  b.dSub = nullptr;
        }
        for (std::uint8_t** p : {&dFlags, &dOwner, &dBaseFlags, &dBaseOwner}) {
            cudaFree(*p); *p = nullptr;
        }
        for (auto& p : dUw) { cudaFree(p); p = nullptr; }
        cudaFree(dMotion); dMotion = nullptr;
        cudaFree(dRefs); dRefs = nullptr;
        cudaFree(dLoads); dLoads = nullptr;
        cudaFree(dGather); dGather = nullptr; gatherCap = 0;
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        built = false;
    }
};

namespace {

// ===========================================================================
// ABI boundary: run a body, map every exception to a status + sentence.
// ===========================================================================
template <class Fn>
foilcfd_status guarded(foilcfd_sim* sim, Fn&& fn) {
    std::string* sink = sim ? &sim->lastError : &g_threadError;
    try {
        sink->clear();
        if (sim) {
            // Bind the simulation's device to this thread on every entry: the
            // CUDA current device is per thread, and a caller may switch threads.
            if (auto err = cudaSetDevice(sim->device); err != cudaSuccess)
                raise(FOILCFD_ERR_CUDA, std::string("cannot select CUDA device: ")
                                            + cudaGetErrorString(err));
        }
        fn();
        return FOILCFD_OK;
    } catch (const ApiError& e) {
        *sink = e.what();
        return e.code;
    } catch (const std::bad_alloc&) {
        *sink = "host memory allocation failed";
        return FOILCFD_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        *sink = std::string("internal error: ") + e.what();
        return FOILCFD_ERR_INTERNAL;
    } catch (...) {
        *sink = "internal error of unknown type";
        return FOILCFD_ERR_INTERNAL;
    }
}

/// @brief Refuse scene edits once the grid exists.
void requireUnbuilt(const foilcfd_sim* sim, const char* what) {
    if (sim->built)
        raise(FOILCFD_ERR_STATE, std::string(what) + " must happen before the first step");
}

/// @brief Body lookup with a range check.
Body& bodyAt(foilcfd_sim* sim, std::int32_t body) {
    if (body < 0 || body >= static_cast<std::int32_t>(sim->bodies.size()))
        raise(FOILCFD_ERR_INVALID_ARGUMENT,
              "body index " + std::to_string(body) + " is out of range (have "
                  + std::to_string(sim->bodies.size()) + ")");
    return sim->bodies[static_cast<std::size_t>(body)];
}

/// @brief Turn a loaded mesh into a world-frame body via the transform.
void addMesh(foilcfd_sim* sim, StlMesh&& mesh, const foilcfd_transform* tr,
             std::int32_t* outBody) {
    if (sim->bodies.size() >= static_cast<std::size_t>(lib::kMaxBodies))
        raise(FOILCFD_ERR_INVALID_ARGUMENT,
              "a simulation takes at most " + std::to_string(lib::kMaxBodies) + " bodies");
    // Identity transform when none is given (file units are metres).
    foilcfd_transform t{};
    t.scale = 1.0;
    t.rotation_axis[0] = 1.0;
    if (tr) t = *tr;
    if (!(t.scale > 0.0) || !std::isfinite(t.scale))
        raise(FOILCFD_ERR_INVALID_ARGUMENT, "transform scale must be a positive number");
    if (!finite3(t.translation_m) || !finite3(t.rotation_axis) || !std::isfinite(t.rotation_deg))
        raise(FOILCFD_ERR_INVALID_ARGUMENT, "transform holds a non-finite number");
    M3 rot = identity3();
    if (t.rotation_deg != 0.0) {
        const V3 ax = v3(t.rotation_axis);
        const double n = norm(ax);
        if (!(n > 0.0)) raise(FOILCFD_ERR_INVALID_ARGUMENT, "transform rotation axis is zero");
        rot = axisAngle(scale(ax, 1.0 / n), t.rotation_deg * 3.14159265358979323846 / 180.0);
    }
    Body b;
    b.name = mesh.name;
    b.translation = v3(t.translation_m);
    // Edge census once at load: open or over-shared edges leak parity rays.
    const WatertightReport wt = checkWatertight(mesh);
    b.openEdges = static_cast<std::int64_t>(wt.boundaryEdges + wt.nonManifoldEdges);
    b.world.reserve(mesh.triangles.size() * 9);
    // scale -> rotate -> translate, in double, stored as float metres.
    for (const StlTriangle& tri : mesh.triangles) {
        for (const Vec3f* v : {&tri.v0, &tri.v1, &tri.v2}) {
            const V3 p = add(mul(rot, V3{v->x * t.scale, v->y * t.scale, v->z * t.scale}),
                             b.translation);
            for (double c : p) {
                if (!std::isfinite(c))
                    raise(FOILCFD_ERR_GEOMETRY, "STL vertex is not finite after the transform");
                b.world.push_back(static_cast<float>(c));
            }
        }
    }
    if (b.world.empty()) raise(FOILCFD_ERR_GEOMETRY, "STL has no triangles");
    sim->bodies.push_back(std::move(b));
    if (outBody) *outBody = static_cast<std::int32_t>(sim->bodies.size() - 1);
}

// ===========================================================================
// Build helpers.
// ===========================================================================

/// @brief world -> tunnel rotation: yaw about +y so the inflow lies in the
/// x-y plane, then pitch about +z onto +x. Identity for zero inflow.
M3 inflowRotation(const V3& u, bool* pitched) {
    *pitched = false;
    const double speed = norm(u);
    if (!(speed > 0.0)) return identity3();
    const V3 d = scale(u, 1.0 / speed);
    const double h = std::sqrt(d[0] * d[0] + d[2] * d[2]);
    const double yaw = std::atan2(d[2], d[0]);
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    const M3 ry = {cy, 0, sy, 0, 1, 0, -sy, 0, cy};
    const double pitch = std::atan2(-d[1], h);
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    const M3 rz = {cp, -sp, 0, sp, cp, 0, 0, 0, 1};
    *pitched = std::fabs(d[1]) > 1e-9;
    return mul(rz, ry);
}

/// @brief World point [m] -> lattice coordinates [cells].
V3 toLattice(const foilcfd_sim* sim, const V3& world) {
    const V3 t = mul(sim->R, world);
    const double dx = sim->cfg.cell_size_m;
    return {(t[0] - sim->cfg.domain_origin_m[0]) / dx,
            (t[1] - sim->cfg.domain_origin_m[1]) / dx,
            (t[2] - sim->cfg.domain_origin_m[2]) / dx};
}

/// @brief Clamp a floating box (cells) padded by one cell into the grid.
lib::CellBox clampBox(const foilcfd_sim* sim, const V3& lo, const V3& hi) {
    lib::CellBox b;
    const int n[3] = {sim->dims.nx, sim->dims.ny, sim->dims.nz};
    int l[3], h[3];
    for (int i = 0; i < 3; ++i) {
        l[i] = std::clamp(static_cast<int>(std::floor(lo[i])) - 1, 0, n[i]);
        h[i] = std::clamp(static_cast<int>(std::ceil(hi[i])) + 1, 0, n[i]);
    }
    b.x0 = l[0]; b.y0 = l[1]; b.z0 = l[2];
    b.x1 = h[0]; b.y1 = h[1]; b.z1 = h[2];
    return b;
}

/// @brief Voxelize one body at its current angle into its sub-box and stamp
/// it into (flags, owner) with owner byte index+1.
void voxelizeBody(foilcfd_sim* sim, std::size_t index, std::uint8_t* flags,
                  std::uint8_t* owner) {
    Body& b = sim->bodies[index];
    // The rigid map: rotate about the axis point by the current angle (rotors
    // only), then shift into sub-box coordinates.
    lib::RigidMap m;
    if (b.rotor && b.angle != 0.0) {
        const M3 r = axisAngle(b.axisT, b.angle);
        for (int i = 0; i < 9; ++i) m.r[i] = static_cast<float>(r[i]);
    }
    for (int i = 0; i < 3; ++i) m.pivot[i] = static_cast<float>(b.pointL[i]);
    m.shift[0] = static_cast<float>(b.box.x0);
    m.shift[1] = static_cast<float>(b.box.y0);
    m.shift[2] = static_cast<float>(b.box.z0);
    cudaCheck(lib::launchMapTriangles(b.dTris, b.dWork, b.triCount, m, sim->stream),
              "triangle transform");
    // Fresh all-Fluid scratch (CellFlag::Fluid == 0), then ray parity.
    cudaCheck(cudaMemsetAsync(b.dSub, 0, static_cast<std::size_t>(b.box.cells()), sim->stream),
              "voxel scratch clear");
    const GridDims subDims{b.box.nx(), b.box.ny(), b.box.nz()};
    const StlVoxelizeResult vr = voxelizeStlOnDevice(
        DeviceTriangleBuffer{b.dWork, b.triCount}, subDims, b.dSub, sim->stream);
    if (!vr.ok) raise(FOILCFD_ERR_CUDA, "voxelization of body " + std::to_string(index)
                                            + " failed: " + vr.error);
    b.solidCells = vr.solidCells;
    b.oddRows = vr.oddParityRows;
    cudaCheck(lib::launchStampOwner(b.dSub, b.box, flags, owner, sim->dims,
                                    static_cast<std::uint8_t>(index + 1), sim->stream),
              "body stamp");
}

/// @brief Startup ramp factor of every wall speed at @p step: zero during the
/// solver's pre-steps, then the same smoothstep the inlet follows
/// (units.h rampedU on a unit-speed copy of the scaling).
float rampFactor(const foilcfd_sim* sim, std::int64_t step) {
    if (step < kPreSteps) return 0.0f;
    LatticeScaling unit = sim->sc;
    unit.u_lat = 1.0f;
    return rampedU(unit, step - kPreSteps, sim->dims.nx);
}

/// @brief Last step of the startup ramp (wall speeds are constant after it).
std::int64_t rampEnd(const foilcfd_sim* sim) {
    const auto rampSteps = static_cast<std::int64_t>(
        kVelocityRampFraction * static_cast<float>(kStartupRampNxFactor)
        * static_cast<float>(sim->dims.nx));
    return kPreSteps + rampSteps;
}

/// @brief Sum of rampFactor over [s0, s0 + k): the angle a rotor turns in a
/// batch is omega_lat times this.
double rampSum(const foilcfd_sim* sim, std::int64_t s0, std::int64_t k) {
    if (s0 >= rampEnd(sim)) return static_cast<double>(k);
    double sum = 0.0;
    for (std::int64_t i = 0; i < k; ++i) sum += rampFactor(sim, s0 + i);
    return sum;
}

/// @brief Allocate a device buffer or raise OOM with the byte count.
template <class T>
void devAlloc(T** p, std::size_t count, const char* what) {
    if (auto err = cudaMalloc(reinterpret_cast<void**>(p), count * sizeof(T));
        err != cudaSuccess)
        raise(FOILCFD_ERR_OUT_OF_MEMORY,
              std::string(what) + ": " + std::to_string(count * sizeof(T) / (1024 * 1024))
                  + " MB: " + cudaGetErrorString(err));
}

/// @brief The whole build (see the file header for the order).
void build(foilcfd_sim* sim) {
    const foilcfd_config& c = sim->cfg;
    sim->dims = GridDims{c.nx, c.ny, c.nz};
    sim->periodicZ = (c.side_walls == FOILCFD_SIDES_PERIODIC);
    const double dx = c.cell_size_m;

    // ---- 1. frames -------------------------------------------------------
    const V3 inflowW = v3(c.inflow_ms);
    bool pitched = false;
    sim->R = inflowRotation(inflowW, &pitched);
    if (pitched && sim->groundOn)
        raise(FOILCFD_ERR_INVALID_ARGUMENT,
              "the inflow has a vertical part, which tilts the tunnel; the ground must "
              "stay its floor, so give a level inflow or turn the ground off");
    V3 groundT = mul(sim->R, sim->groundW);
    if (sim->groundOn) {
        const double g = norm(groundT);
        if (std::fabs(groundT[1]) > 1e-6 * std::max(g, 1e-12) + 1e-12)
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "the ground velocity must lie in the ground plane (no vertical part)");
        groundT[1] = 0.0;
    }

    // ---- 2. reference speed and scaling ------------------------------------
    double uRef = std::max(norm(inflowW), c.reference_speed_ms > 0 ? c.reference_speed_ms : 0.0);
    if (sim->groundOn) uRef = std::max(uRef, norm(groundT));
    double refLen = 0.0;
    for (Body& b : sim->bodies) {
        // Body extent for the Reynolds readout.
        V3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
        for (std::size_t i = 0; i < b.world.size(); i += 3)
            for (int k = 0; k < 3; ++k) {
                lo[k] = std::min(lo[k], static_cast<double>(b.world[i + k]));
                hi[k] = std::max(hi[k], static_cast<double>(b.world[i + k]));
            }
        refLen = std::max({refLen, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
        if (!b.rotor) continue;
        // Tip radius: farthest vertex from the axis line.
        double r2 = 0.0;
        for (std::size_t i = 0; i < b.world.size(); i += 3) {
            const V3 rel = sub(V3{b.world[i], b.world[i + 1], b.world[i + 2]}, b.pointW);
            const V3 perp = sub(rel, scale(b.axisW, dot(rel, b.axisW)));
            r2 = std::max(r2, dot(perp, perp));
        }
        b.tipRadiusM = std::sqrt(r2);
        uRef = std::max(uRef, std::fabs(b.omega) * b.tipRadiusM);
    }
    if (!(uRef > 0.0))
        raise(FOILCFD_ERR_INVALID_ARGUMENT,
              "nothing moves: give an inflow, a ground speed or a spinning rotor "
              "(or a reference_speed_ms)");
    if (!(refLen > 0.0)) refLen = dx * c.nx;
    sim->uRef = uRef;
    sim->refLen = refLen;
    const int refCells = std::max(1, static_cast<int>(std::lround(refLen / dx)));
    const double latticeSpeed = c.lattice_speed > 0.0 ? c.lattice_speed : kDefaultULat;
    sim->sc = computeScalingFromCellSize(static_cast<float>(dx),
                                         static_cast<float>(norm(inflowW)),
                                         static_cast<float>(uRef),
                                         static_cast<float>(sim->nuPhys), refCells,
                                         static_cast<float>(latticeSpeed));
    if (!(sim->sc.dt > 0.0f) || !std::isfinite(sim->sc.tau))
        raise(FOILCFD_ERR_INVALID_ARGUMENT, "the cell size, speeds and viscosity give no usable time step");

    // ---- 3. base flags on the host -----------------------------------------
    const long long ncells = sim->dims.cellCount();
    std::vector<std::uint8_t> hostFlags = buildBoundaryFlags(sim->dims);
    std::vector<std::uint8_t> hostOwner(static_cast<std::size_t>(ncells), 0);
    const auto solid = static_cast<std::uint8_t>(CellFlag::Solid);
    const auto fluid = static_cast<std::uint8_t>(CellFlag::Fluid);
    const long long nx = c.nx, nxny = static_cast<long long>(c.nx) * c.ny;
    if (sim->groundOn) {
        // The bottom layer becomes the ground wall, inlet column excepted
        // (the inlet rewrites its storage every step and wins the corner).
        for (long long z = 0; z < c.nz; ++z)
            for (long long x = 1; x < nx; ++x) {
                const auto i = static_cast<std::size_t>(x + nxny * z);
                hostFlags[i] = solid;
                hostOwner[i] = lib::kOwnerGround;
            }
    }
    if (!sim->periodicZ) {
        // Free-slip side walls on the two z faces; only plain fluid converts.
        const auto front = static_cast<std::uint8_t>(CellFlag::SlipFront);
        const auto back  = static_cast<std::uint8_t>(CellFlag::SlipBack);
        for (long long i = 0; i < nxny; ++i) {
            auto& f0 = hostFlags[static_cast<std::size_t>(i)];
            if (f0 == fluid) f0 = front;
            auto& f1 = hostFlags[static_cast<std::size_t>((c.nz - 1) * nxny + i)];
            if (f1 == fluid) f1 = back;
        }
    }

    // ---- device memory (checked against what is free first) ---------------
    std::size_t freeB = 0, totalB = 0;
    cudaCheck(cudaMemGetInfo(&freeB, &totalB), "device memory query");
    const double need = static_cast<double>(sim->dims.paddedCellCount()) * (2.0 * kQ * sizeof(FPop) + 1.0)
                      + static_cast<double>(ncells) * (4 * sizeof(float) + 5 + 3 * sizeof(std::uint16_t));
    if (need > 0.95 * static_cast<double>(freeB))
        raise(FOILCFD_ERR_OUT_OF_MEMORY,
              "the grid needs about " + std::to_string(static_cast<long long>(need / 1048576.0))
                  + " MB of device memory and " + std::to_string(freeB / 1048576)
                  + " MB are free on " + sim->deviceName);
    cudaCheck(cudaStreamCreateWithFlags(&sim->stream, cudaStreamNonBlocking), "stream creation");
    const auto ncz = static_cast<std::size_t>(ncells);
    devAlloc(&sim->dBaseFlags, ncz, "base flags");
    devAlloc(&sim->dBaseOwner, ncz, "base owner");
    devAlloc(&sim->dFlags, ncz, "flags");
    devAlloc(&sim->dOwner, ncz, "owner");
    cudaCheck(cudaMemcpyAsync(sim->dBaseFlags, hostFlags.data(), ncz, cudaMemcpyHostToDevice, sim->stream),
              "flag upload");
    cudaCheck(cudaMemcpyAsync(sim->dBaseOwner, hostOwner.data(), ncz, cudaMemcpyHostToDevice, sim->stream),
              "owner upload");

    // ---- 4. bodies ----------------------------------------------------------
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
        Body& b = sim->bodies[bi];
        b.triCount = static_cast<std::uint32_t>(b.world.size() / 9);
        // World metres -> lattice cells, and the vertex bounds.
        std::vector<float> lat(b.world.size());
        V3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
        for (std::size_t i = 0; i < b.world.size(); i += 3) {
            const V3 p = toLattice(sim, V3{b.world[i], b.world[i + 1], b.world[i + 2]});
            for (int k = 0; k < 3; ++k) {
                lat[i + k] = static_cast<float>(p[k]);
                lo[k] = std::min(lo[k], p[k]);
                hi[k] = std::max(hi[k], p[k]);
            }
        }
        if (b.rotor) {
            // The sub-box must hold every angle: the AABB of the swept
            // cylinder (axis segment spanned by the vertices, tip radius).
            b.axisT = mul(sim->R, b.axisW);
            b.pointL = toLattice(sim, b.pointW);
            b.omegaLat = sim->sc.angularVelocityToLattice(b.omega);
            double sMin = 1e300, sMax = -1e300;
            for (std::size_t i = 0; i < lat.size(); i += 3) {
                const double s = dot(sub(V3{lat[i], lat[i + 1], lat[i + 2]}, b.pointL), b.axisT);
                sMin = std::min(sMin, s);
                sMax = std::max(sMax, s);
            }
            const double rCells = b.tipRadiusM / dx;
            const V3 mid = add(b.pointL, scale(b.axisT, 0.5 * (sMin + sMax)));
            const double half = 0.5 * (sMax - sMin);
            for (int k = 0; k < 3; ++k) {
                const double a = std::fabs(b.axisT[k]);
                const double ext = a * half + rCells * std::sqrt(std::max(0.0, 1.0 - a * a));
                lo[k] = mid[k] - ext;
                hi[k] = mid[k] + ext;
            }
        } else {
            b.pointL = V3{0, 0, 0}; // static bodies never rotate; pivot unused
        }
        b.box = clampBox(sim, lo, hi);
        if (!b.box.valid())
            raise(FOILCFD_ERR_GEOMETRY, "body " + std::to_string(bi) + " (" + b.name
                                            + ") lies entirely outside the domain");
        devAlloc(&b.dTris, lat.size(), "body triangles");
        devAlloc(&b.dWork, lat.size(), "body triangle scratch");
        devAlloc(&b.dSub, static_cast<std::size_t>(b.box.cells()), "body voxel box");
        cudaCheck(cudaMemcpyAsync(b.dTris, lat.data(), lat.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, sim->stream),
                  "triangle upload");
        // Static bodies go into the base field once; rotors wait for step 5.
        if (!b.rotor) {
            voxelizeBody(sim, bi, sim->dBaseFlags, sim->dBaseOwner);
            if (b.solidCells == 0)
                raise(FOILCFD_ERR_GEOMETRY,
                      "body " + std::to_string(bi) + " (" + b.name + ") voxelized to no cells: "
                          "it is thinner than a cell, outside the domain, or not closed");
        }
    }

    // ---- 5. working field = base + rotors at angle 0 ------------------------
    cudaCheck(cudaMemcpyAsync(sim->dFlags, sim->dBaseFlags, ncz, cudaMemcpyDeviceToDevice, sim->stream),
              "flag copy");
    cudaCheck(cudaMemcpyAsync(sim->dOwner, sim->dBaseOwner, ncz, cudaMemcpyDeviceToDevice, sim->stream),
              "owner copy");
    int autoEvery = 0;
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
        Body& b = sim->bodies[bi];
        if (!b.rotor) continue;
        voxelizeBody(sim, bi, sim->dFlags, sim->dOwner);
        if (b.solidCells == 0)
            raise(FOILCFD_ERR_GEOMETRY, "rotor body " + std::to_string(bi) + " (" + b.name
                                            + ") voxelized to no cells");
        // Re-voxelization period: the tip may travel half a cell between
        // updates, unless the caller asked for its own period.
        const double tip = std::fabs(b.omegaLat) * b.tipRadiusM / dx;
        const int every = b.revoxRequested > 0
                              ? b.revoxRequested
                              : std::max(1, static_cast<int>(std::floor(0.5 / std::max(tip, 1e-9))));
        autoEvery = autoEvery == 0 ? every : std::min(autoEvery, every);
    }
    sim->revoxEvery = autoEvery;
    std::vector<std::uint8_t> initFlags(ncz);
    cudaCheck(cudaMemcpyAsync(initFlags.data(), sim->dFlags, ncz, cudaMemcpyDeviceToHost, sim->stream),
              "flag download");
    cudaCheck(cudaStreamSynchronize(sim->stream), "geometry build");

    // ---- solver -------------------------------------------------------------
    sim->solver = std::make_unique<LBMSolver>();
    std::string err;
    if (!sim->solver->init(sim->dims, sim->sc, initFlags, sim->stream, &err))
        raise(err.find("alloc") != std::string::npos ? FOILCFD_ERR_OUT_OF_MEMORY : FOILCFD_ERR_CUDA,
              "solver init failed: " + err);
    // A pressure outlet: without a density reference the zero-gradient outlet
    // lets the interior settle at whatever density the startup wave left
    // (seen at about +8 to +13 % on short tunnels), and the equilibrium inlet
    // then delivers the inflow speed divided by that factor.
    sim->solver->setOutletDensity(1.0f);

    // ---- motion table, moment points, wall-velocity field --------------------
    std::vector<lib::OwnerMotion> motions(lib::kLoadSlots);
    std::vector<float> refs(static_cast<std::size_t>(lib::kLoadSlots) * 3, 0.0f);
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
        const Body& b = sim->bodies[bi];
        const V3 refW = b.momentRefSet ? b.momentRef : (b.rotor ? b.pointW : b.translation);
        const V3 refL = toLattice(sim, refW);
        for (int k = 0; k < 3; ++k) refs[bi * 3 + k] = static_cast<float>(refL[k]);
        if (!b.rotor) continue;
        for (int k = 0; k < 3; ++k) {
            motions[bi].omega[k] = static_cast<float>(b.axisT[k] * b.omegaLat);
            motions[bi].point[k] = static_cast<float>(b.pointL[k]);
        }
        sim->moving = true;
    }
    if (sim->groundOn) {
        // Ground moments are taken about the world origin.
        const V3 refL = toLattice(sim, V3{0, 0, 0});
        for (int k = 0; k < 3; ++k) {
            refs[lib::kMaxBodies * 3 + k] = static_cast<float>(refL[k]);
            motions[lib::kMaxBodies].vel[k] =
                sim->sc.velocityToLattice(static_cast<float>(groundT[k]));
        }
        if (norm(groundT) > 0.0) sim->moving = true;
    }
    devAlloc(&sim->dMotion, motions.size(), "motion table");
    devAlloc(&sim->dRefs, refs.size(), "moment points");
    devAlloc(&sim->dLoads, static_cast<std::size_t>(lib::kLoadSlots) * lib::kLoadStride, "load accumulator");
    cudaCheck(cudaMemcpyAsync(sim->dMotion, motions.data(), motions.size() * sizeof(lib::OwnerMotion),
                              cudaMemcpyHostToDevice, sim->stream), "motion upload");
    cudaCheck(cudaMemcpyAsync(sim->dRefs, refs.data(), refs.size() * sizeof(float),
                              cudaMemcpyHostToDevice, sim->stream), "moment point upload");
    for (auto& p : sim->dUw) {
        devAlloc(&p, ncz, "wall velocity field");
        cudaCheck(cudaMemsetAsync(p, 0, ncz * sizeof(std::uint16_t), sim->stream), "wall velocity clear");
    }
    // Plain bounce-back (the faster kernel) unless something actually moves.
    if (sim->moving)
        sim->solver->setPrescribedWallVelocity(WallSlipView{sim->dUw[0], sim->dUw[1], sim->dUw[2]});
    cudaCheck(cudaStreamSynchronize(sim->stream), "build");
    sim->built = true;
}

/// @brief Re-voxelize every rotor at its current angle and swap the flags.
void revoxelize(foilcfd_sim* sim) {
    const auto ncz = static_cast<std::size_t>(sim->dims.cellCount());
    cudaCheck(cudaMemcpyAsync(sim->dFlags, sim->dBaseFlags, ncz, cudaMemcpyDeviceToDevice, sim->stream),
              "flag copy");
    cudaCheck(cudaMemcpyAsync(sim->dOwner, sim->dBaseOwner, ncz, cudaMemcpyDeviceToDevice, sim->stream),
              "owner copy");
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
        if (!sim->bodies[bi].rotor) continue;
        voxelizeBody(sim, bi, sim->dFlags, sim->dOwner);
        ++sim->bodies[bi].revoxCount;
    }
    std::string err;
    if (!sim->solver->replaceFlagsOnDevice(sim->dFlags, nullptr, &err))
        raise(FOILCFD_ERR_CUDA, "rotor geometry swap failed: " + err);
    sim->slipDirty = true; // new wall cells need their velocity
}

/// @brief Refresh the per-owner loads if the step moved since the last read.
void refreshLoads(foilcfd_sim* sim) {
    if (!sim->built) raise(FOILCFD_ERR_STATE, "no loads before the first step");
    if (sim->loadsStep == sim->steps) return;
    const bool uw = sim->moving;
    cudaCheck(lib::launchBodyLoads(sim->solver->latticeView(), sim->dOwner,
                                   uw ? sim->dUw[0] : nullptr, uw ? sim->dUw[1] : nullptr,
                                   uw ? sim->dUw[2] : nullptr, sim->dRefs, sim->periodicZ,
                                   sim->dLoads, sim->stream),
              "load reduction");
    sim->hLoads.assign(static_cast<std::size_t>(lib::kLoadSlots) * lib::kLoadStride, 0.0);
    cudaCheck(cudaMemcpyAsync(sim->hLoads.data(), sim->dLoads, sim->hLoads.size() * sizeof(double),
                              cudaMemcpyDeviceToHost, sim->stream),
              "load readback");
    cudaCheck(cudaStreamSynchronize(sim->stream), "load reduction");
    sim->loadsStep = sim->steps;
}

/// @brief Loads of one slot in SI and the world frame.
void slotLoads(foilcfd_sim* sim, int slot, const V3& refW, foilcfd_loads* out) {
    refreshLoads(sim);
    const double* a = &sim->hLoads[static_cast<std::size_t>(slot) * lib::kLoadStride];
    const double rho = sim->cfg.air_density_kgm3;
    V3 F{}, M{};
    for (int k = 0; k < 3; ++k) {
        F[k] = sim->sc.forceToPhysical(a[k], rho);
        M[k] = sim->sc.momentToPhysical(a[3 + k], rho);
    }
    const V3 Fw = mulT(sim->R, F), Mw = mulT(sim->R, M);
    for (int k = 0; k < 3; ++k) {
        out->force_n[k] = Fw[k];
        out->moment_nm[k] = Mw[k];
        out->moment_ref_m[k] = refW[k];
    }
    out->step = sim->steps;
    out->wall_links = static_cast<std::int64_t>(a[6]);
    if (!std::isfinite(F[0]) || !std::isfinite(F[1]) || !std::isfinite(F[2]))
        raise(FOILCFD_ERR_DIVERGED, "loads are not finite: the flow has diverged");
}

/// @brief Moment point of a body in the world frame (what the kernel used).
V3 bodyRef(const Body& b) {
    return b.momentRefSet ? b.momentRef : (b.rotor ? b.pointW : b.translation);
}

} // namespace

// ===========================================================================
// Exported functions.
// ===========================================================================
extern "C" {

FOILCFD_API std::uint32_t foilcfd_abi_version(void) { return FOILCFD_ABI_VERSION; }

FOILCFD_API const char* foilcfd_version_string(void) {
    return "foilcfd 1.0 (abi 1)";
}

FOILCFD_API const char* foilcfd_status_string(foilcfd_status status) {
    switch (status) {
        case FOILCFD_OK:                   return "ok";
        case FOILCFD_ERR_INVALID_ARGUMENT: return "invalid argument";
        case FOILCFD_ERR_CUDA:             return "CUDA error";
        case FOILCFD_ERR_OUT_OF_MEMORY:    return "out of memory";
        case FOILCFD_ERR_IO:               return "I/O error";
        case FOILCFD_ERR_GEOMETRY:         return "geometry refused";
        case FOILCFD_ERR_DIVERGED:         return "diverged";
        case FOILCFD_ERR_STATE:            return "wrong state";
        case FOILCFD_ERR_INTERNAL:         return "internal error";
    }
    return "unknown status";
}

FOILCFD_API const char* foilcfd_last_error(const foilcfd_sim* sim) {
    return sim ? sim->lastError.c_str() : g_threadError.c_str();
}

FOILCFD_API void foilcfd_config_defaults(foilcfd_config* config) {
    if (!config) return;
    std::memset(config, 0, sizeof(*config));
    config->struct_size = sizeof(foilcfd_config);
    config->nx = config->ny = config->nz = 64;
    config->cell_size_m = 0.01;
    config->air_density_kgm3 = 1.225;
    config->kinematic_viscosity_m2s = kNuAir;
    config->dynamic_viscosity_pas = 0.0;
    config->side_walls = FOILCFD_SIDES_SLIP;
    config->lattice_speed = 0.0;
    config->reference_speed_ms = 0.0;
    config->device_index = -1;
}

FOILCFD_API foilcfd_status foilcfd_create(const foilcfd_config* config, foilcfd_sim** out) {
    if (out) *out = nullptr;
    return guarded(nullptr, [&] {
        if (!config || !out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "config and out must not be NULL");
        if (config->struct_size != sizeof(foilcfd_config))
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "config.struct_size is " + std::to_string(config->struct_size) + ", this library expects "
                      + std::to_string(sizeof(foilcfd_config)) + " (header and library differ)");
        const foilcfd_config& c = *config;
        // Grid: at least 8 cells per axis (boundary layers plus a fluid core),
        // and the padded population index must fit 64-bit comfortably.
        if (c.nx < 8 || c.ny < 8 || c.nz < 8)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "the domain needs at least 8 cells on every axis");
        if (static_cast<double>(c.nx) * c.ny * c.nz > 2.0e9)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "the domain is over 2 billion cells");
        if (!(c.cell_size_m > 0.0) || !std::isfinite(c.cell_size_m))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "cell_size_m must be a positive number");
        if (!(c.air_density_kgm3 > 0.0) || !std::isfinite(c.air_density_kgm3))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "air_density_kgm3 must be a positive number");
        double nu = c.kinematic_viscosity_m2s;
        if (!(nu > 0.0)) nu = c.dynamic_viscosity_pas / c.air_density_kgm3;
        if (!(nu > 0.0) || !std::isfinite(nu))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "give a positive kinematic or dynamic viscosity");
        if (!finite3(c.inflow_ms) || !finite3(c.domain_origin_m))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "inflow_ms and domain_origin_m must be finite");
        if (c.side_walls != FOILCFD_SIDES_SLIP && c.side_walls != FOILCFD_SIDES_PERIODIC)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "side_walls must be FOILCFD_SIDES_SLIP or FOILCFD_SIDES_PERIODIC");
        if (!(c.lattice_speed >= 0.0) || c.lattice_speed > kMaxULat)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "lattice_speed must be 0 (default) or up to 0.12");

        // ---- device selection: UUID first, then the ordinal ----
        int count = 0;
        cudaCheck(cudaGetDeviceCount(&count), "no usable CUDA device");
        if (count <= 0) raise(FOILCFD_ERR_CUDA, "no CUDA device is visible");
        int device = c.device_index < 0 ? 0 : c.device_index;
        char uuidText[sizeof(c.device_uuid) + 1] = {0};
        std::memcpy(uuidText, c.device_uuid, sizeof(c.device_uuid));
        if (uuidText[0] != '\0') {
            unsigned char want[16];
            if (!parseUuid(uuidText, want))
                raise(FOILCFD_ERR_INVALID_ARGUMENT, std::string("device_uuid is not a GPU UUID: ") + uuidText);
            device = -1;
            for (int d = 0; d < count; ++d) {
                cudaDeviceProp p{};
                if (cudaGetDeviceProperties(&p, d) != cudaSuccess) continue;
                if (std::memcmp(p.uuid.bytes, want, 16) == 0) { device = d; break; }
            }
            if (device < 0) raise(FOILCFD_ERR_INVALID_ARGUMENT, std::string("no visible device has UUID ") + uuidText);
        }
        if (device >= count)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "device_index " + std::to_string(device) + " is out of range ("
                                                    + std::to_string(count) + " visible)");
        cudaCheck(cudaSetDevice(device), "device selection");
        cudaDeviceProp prop{};
        cudaCheck(cudaGetDeviceProperties(&prop, device), "device query");

        auto sim = std::make_unique<foilcfd_sim>();
        sim->cfg = c;
        sim->nuPhys = nu;
        sim->device = device;
        sim->deviceName = prop.name;
        *out = sim.release();
    });
}

FOILCFD_API void foilcfd_destroy(foilcfd_sim* sim) {
    if (!sim) return;
    // Bind the device so the frees land on the right context; never throw.
    cudaSetDevice(sim->device);
    try { delete sim; } catch (...) {}
}

FOILCFD_API foilcfd_status foilcfd_add_stl_file(foilcfd_sim* sim, const char* utf8_path,
                                                const foilcfd_transform* transform,
                                                std::int32_t* out_body) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        requireUnbuilt(sim, "adding a body");
        if (!utf8_path || !*utf8_path) raise(FOILCFD_ERR_INVALID_ARGUMENT, "STL path is empty");
        const std::filesystem::path p(reinterpret_cast<const char8_t*>(utf8_path));
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec))
            raise(FOILCFD_ERR_IO, std::string("STL file not found: ") + utf8_path);
        StlLoadResult r = loadStl(p);
        if (!r.ok) raise(FOILCFD_ERR_GEOMETRY, std::string("STL refused (") + utf8_path + "): " + r.rejectionReason);
        addMesh(sim, std::move(r.mesh), transform, out_body);
    });
}

FOILCFD_API foilcfd_status foilcfd_add_stl_memory(foilcfd_sim* sim, const void* data, size_t size,
                                                  const foilcfd_transform* transform,
                                                  std::int32_t* out_body) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        requireUnbuilt(sim, "adding a body");
        StlLoadResult r = loadStlFromMemory(data, size, "memory");
        if (!r.ok) raise(FOILCFD_ERR_GEOMETRY, "STL buffer refused: " + r.rejectionReason);
        addMesh(sim, std::move(r.mesh), transform, out_body);
    });
}

FOILCFD_API foilcfd_status foilcfd_set_moment_reference(foilcfd_sim* sim, std::int32_t body,
                                                        const double point_m[3]) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        requireUnbuilt(sim, "setting a moment point");
        if (!finite3(point_m)) raise(FOILCFD_ERR_INVALID_ARGUMENT, "moment point must be 3 finite numbers");
        Body& b = bodyAt(sim, body);
        b.momentRef = v3(point_m);
        b.momentRefSet = true;
    });
}

FOILCFD_API foilcfd_status foilcfd_set_ground(foilcfd_sim* sim, std::int32_t enabled,
                                              const double velocity_ms[3]) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        requireUnbuilt(sim, "setting the ground");
        if (velocity_ms && !finite3(velocity_ms))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "ground velocity must be 3 finite numbers");
        sim->groundOn = enabled != 0;
        sim->groundW = velocity_ms ? v3(velocity_ms) : V3{0, 0, 0};
    });
}

FOILCFD_API foilcfd_status foilcfd_set_rotor(foilcfd_sim* sim, std::int32_t body, const double axis[3],
                                             const double point_m[3], double omega_rads,
                                             std::int32_t revoxelize_every) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        requireUnbuilt(sim, "setting a rotor");
        if (!finite3(axis) || !finite3(point_m) || !std::isfinite(omega_rads))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "rotor axis, point and omega must be finite");
        const V3 a = v3(axis);
        const double n = norm(a);
        if (!(n > 0.0)) raise(FOILCFD_ERR_INVALID_ARGUMENT, "rotor axis is zero");
        if (revoxelize_every < 0) raise(FOILCFD_ERR_INVALID_ARGUMENT, "revoxelize_every must be 0 or more");
        Body& b = bodyAt(sim, body);
        b.rotor = true;
        b.axisW = scale(a, 1.0 / n);
        b.pointW = v3(point_m);
        b.omega = omega_rads;
        b.revoxRequested = revoxelize_every;
    });
}

FOILCFD_API foilcfd_status foilcfd_step(foilcfd_sim* sim, std::int64_t steps) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (steps < 0) raise(FOILCFD_ERR_INVALID_ARGUMENT, "steps must be 0 or more");
        if (sim->dead) raise(FOILCFD_ERR_DIVERGED, "the simulation diverged earlier; create a new one");
        if (!sim->built) {
            try {
                build(sim);
            } catch (...) {
                sim->release(); // leave no half-built state behind
                throw;
            }
        }
        if (steps == 0) return;
        const bool hasRotors = sim->revoxEvery > 0;
        const double t0 = nowSeconds();
        std::int64_t remaining = steps, done = 0;
        while (remaining > 0) {
            // A rotor whose update is due is re-voxelized here, before the
            // step, never at the end of a call: the populations next to a
            // freshly swapped wall have not streamed against it yet, so loads
            // read straight after a swap would measure the swap, not the
            // flow. Deferring it means every read follows at least one step
            // on the geometry it reports.
            if (hasRotors && sim->sinceRevox >= sim->revoxEvery) {
                revoxelize(sim);
                sim->sinceRevox = 0;
            }
            // Wall speeds follow the startup ramp; refresh the field when
            // the factor moved or the geometry changed.
            const float f = rampFactor(sim, sim->steps);
            if (sim->moving && (sim->slipDirty || std::fabs(f - sim->slipFactor) > 1e-3f)) {
                cudaCheck(lib::launchWallVelocity(sim->dFlags, sim->dOwner, sim->dMotion, f, sim->dims,
                                                  sim->periodicZ, sim->dUw[0], sim->dUw[1], sim->dUw[2],
                                                  sim->stream),
                          "wall velocity");
                sim->slipFactor = f;
                sim->slipDirty = false;
            }
            // Batch length: short while ramping (the wall speed tracks the
            // ramp), never past the next rotor update, bounded for watchdog
            // cadence.
            std::int64_t k = std::min<std::int64_t>(remaining, 4096);
            if (sim->moving && sim->steps < rampEnd(sim)) k = std::min<std::int64_t>(k, 8);
            if (hasRotors) k = std::min<std::int64_t>(k, sim->revoxEvery - sim->sinceRevox);
            k = std::max<std::int64_t>(k, 1);
            cudaCheck(sim->solver->stepN(static_cast<int>(k)), "solver step");
            if (hasRotors) {
                const double turned = rampSum(sim, sim->steps, k);
                for (Body& b : sim->bodies)
                    if (b.rotor) b.angle += b.omegaLat * turned;
            }
            sim->steps += k;
            sim->sinceRevox += k;
            remaining -= k;
            done += k;
            if (sim->solver->nanDetected()) break;
        }
        cudaCheck(sim->solver->syncReadbacks(), "solver step");
        const double secs = nowSeconds() - t0;
        if (secs > 0.0)
            sim->mlups = static_cast<double>(sim->dims.cellCount()) * static_cast<double>(done) / secs / 1e6;
        if (sim->solver->nanDetected()) {
            sim->dead = true;
            raise(FOILCFD_ERR_DIVERGED, "the flow diverged at step " + std::to_string(sim->steps) + ": "
                                            + sim->solver->nanDiagnosis());
        }
    });
}

FOILCFD_API foilcfd_status foilcfd_get_info(foilcfd_sim* sim, foilcfd_info* out) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        if (out->struct_size != sizeof(foilcfd_info))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "info.struct_size does not match this library");
        std::memset(out, 0, sizeof(*out));
        out->struct_size = sizeof(foilcfd_info);
        out->nx = sim->cfg.nx; out->ny = sim->cfg.ny; out->nz = sim->cfg.nz;
        out->cell_size_m = sim->cfg.cell_size_m;
        out->steps = sim->steps;
        out->body_count = static_cast<std::int32_t>(sim->bodies.size());
        out->ground_enabled = sim->groundOn ? 1 : 0;
        out->device_ordinal = sim->device;
        std::snprintf(out->device_name, sizeof(out->device_name), "%s", sim->deviceName.c_str());
        for (int i = 0; i < 9; ++i) out->world_to_tunnel[i] = sim->R[i];
        if (!sim->built) return; // scaling exists only after the build
        out->time_step_s = sim->sc.dt;
        out->sim_time_s = static_cast<double>(sim->steps) * sim->sc.dt;
        out->reference_speed_ms = sim->uRef;
        out->inflow_lattice = sim->sc.u_lat;
        out->tau = sim->sc.tau;
        out->tau_clamped = sim->sc.tauClamped ? 1 : 0;
        out->reynolds_target = sim->sc.reTarget;
        out->reynolds_effective = sim->sc.reEffective;
        out->reference_length_m = sim->refLen;
        out->mlups = sim->mlups;
        out->ramping = sim->steps < rampEnd(sim) ? 1 : 0;
    });
}

FOILCFD_API foilcfd_status foilcfd_get_body_info(foilcfd_sim* sim, std::int32_t body,
                                                 foilcfd_body_info* out) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        const Body& b = bodyAt(sim, body);
        std::memset(out, 0, sizeof(*out));
        out->triangles = static_cast<std::int64_t>(b.world.size() / 9);
        out->open_edges = b.openEdges;
        out->solid_cells = b.solidCells;
        out->odd_parity_rows = b.oddRows;
        out->is_rotor = b.rotor ? 1 : 0;
        out->box[0] = b.box.x0; out->box[1] = b.box.y0; out->box[2] = b.box.z0;
        out->box[3] = b.box.x1; out->box[4] = b.box.y1; out->box[5] = b.box.z1;
        out->tip_radius_m = b.tipRadiusM;
    });
}

FOILCFD_API foilcfd_status foilcfd_get_loads(foilcfd_sim* sim, std::int32_t body, foilcfd_loads* out) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        std::memset(out, 0, sizeof(*out));
        if (body == FOILCFD_BODY_GROUND) {
            if (!sim->groundOn) raise(FOILCFD_ERR_INVALID_ARGUMENT, "the ground is off");
            slotLoads(sim, lib::kMaxBodies, V3{0, 0, 0}, out);
            return;
        }
        const Body& b = bodyAt(sim, body);
        slotLoads(sim, body, bodyRef(b), out);
    });
}

FOILCFD_API foilcfd_status foilcfd_get_rotor_loads(foilcfd_sim* sim, std::int32_t body,
                                                   foilcfd_rotor_loads* out) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        std::memset(out, 0, sizeof(*out));
        const Body& b = bodyAt(sim, body);
        if (!b.rotor) raise(FOILCFD_ERR_INVALID_ARGUMENT, "body " + std::to_string(body) + " is not a rotor");
        foilcfd_loads l{};
        const V3 ref = bodyRef(b);
        slotLoads(sim, body, ref, &l);
        // Move the moment to the rotor point: M_p = M_ref + (ref - p) x F.
        const V3 F = v3(l.force_n);
        const V3 Mp = add(v3(l.moment_nm), cross(sub(ref, b.pointW), F));
        const double omegaNow = b.omega * rampFactor(sim, sim->steps);
        out->thrust_n = dot(F, b.axisW);
        out->torque_nm = dot(Mp, b.axisW);
        out->shaft_power_w = -out->torque_nm * omegaNow;
        out->omega_rads = omegaNow;
        out->angle_rad = b.angle;
        out->revoxelizations = b.revoxCount;
        out->revoxelize_every = sim->revoxEvery;
    });
}

FOILCFD_API foilcfd_status foilcfd_read_field(foilcfd_sim* sim, foilcfd_field field,
                                              const std::int32_t box[6], float* out,
                                              size_t out_count) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (!sim->built) raise(FOILCFD_ERR_STATE, "no field before the first step");
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        lib::CellBox b;
        if (box) {
            b.x0 = box[0]; b.y0 = box[1]; b.z0 = box[2];
            b.x1 = box[3]; b.y1 = box[4]; b.z1 = box[5];
        } else {
            b.x1 = sim->dims.nx; b.y1 = sim->dims.ny; b.z1 = sim->dims.nz;
        }
        if (b.x0 < 0 || b.y0 < 0 || b.z0 < 0 || b.x1 > sim->dims.nx || b.y1 > sim->dims.ny
            || b.z1 > sim->dims.nz || !b.valid())
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "box is empty or outside the grid");
        const std::size_t cells = static_cast<std::size_t>(b.cells());
        const std::size_t comps = (field == FOILCFD_FIELD_VELOCITY) ? 3 : 1;
        if (field != FOILCFD_FIELD_VELOCITY && field != FOILCFD_FIELD_PRESSURE && field != FOILCFD_FIELD_SOLID)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "unknown field");
        if (out_count < cells * comps)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "out has " + std::to_string(out_count) + " floats, the box needs "
                                                    + std::to_string(cells * comps));
        // One device staging buffer, grown on demand.
        if (sim->gatherCap < cells * comps) {
            cudaFree(sim->dGather); sim->dGather = nullptr; sim->gatherCap = 0;
            devAlloc(&sim->dGather, cells * comps, "field staging");
            sim->gatherCap = cells * comps;
        }
        std::vector<float> host(cells * comps);
        if (field == FOILCFD_FIELD_VELOCITY) {
            const DeviceVelocityField v = sim->solver->velocityField();
            const float* comp[3] = {v.u, v.v, v.w};
            for (int k = 0; k < 3; ++k)
                cudaCheck(lib::launchGatherBoxF(comp[k], sim->dims, b, sim->dGather + k * cells, sim->stream),
                          "velocity gather");
        } else if (field == FOILCFD_FIELD_PRESSURE) {
            cudaCheck(lib::launchGatherBoxF(sim->solver->deviceRho(), sim->dims, b, sim->dGather, sim->stream),
                      "density gather");
        } else {
            cudaCheck(lib::launchGatherSolid(sim->dFlags, sim->dOwner, sim->dims, b, sim->dGather, sim->stream),
                      "solid gather");
        }
        cudaCheck(cudaMemcpyAsync(host.data(), sim->dGather, host.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, sim->stream),
                  "field readback");
        cudaCheck(cudaStreamSynchronize(sim->stream), "field read");
        // Convert to SI on the host; velocity interleaves to (u, v, w) per cell.
        if (field == FOILCFD_FIELD_VELOCITY) {
            const double c = static_cast<double>(sim->sc.dx) / static_cast<double>(sim->sc.dt);
            for (std::size_t i = 0; i < cells; ++i)
                for (int k = 0; k < 3; ++k)
                    out[3 * i + k] = static_cast<float>(host[k * cells + i] * c);
        } else if (field == FOILCFD_FIELD_PRESSURE) {
            for (std::size_t i = 0; i < cells; ++i)
                out[i] = static_cast<float>(sim->sc.pressureToPhysical(host[i], sim->cfg.air_density_kgm3));
        } else {
            std::memcpy(out, host.data(), cells * sizeof(float));
        }
    });
}

} // extern "C"
