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
 *
 * Rotor models (actuator disks and lines, ABI 3) are bodies without
 * geometry. At the build their cell lists are made from the initial flags
 * and a post-collision hook is installed on the solver; every step the hook
 * adds their force to the freshly collided populations (rotor_models.cuh).
 * Without a rotor model no hook is installed and stepping is unchanged.
 */
#include "foilcfd/foilcfd.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <cuda_runtime.h>

// The build stamp (commit, CUDA version, architectures): generated into the
// build tree by the foilcfd_build_info target (CMakeLists.txt).
#include "foilcfd_build_info.h"

#include "geom/stl.h"
#include "geom/voxelizer.h"
#include "geom/voxelizer_stl.cuh"
#include "lib/body_kernels.cuh"
#include "lib/rotor_models.cuh"
#include "sim/lbm_solver.h"
#include "sim/lbm_wallmodel.cuh"
#include "sim/units.h"
#include "sim/wall_model.h"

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

/**
 * @brief One channel of a prescribed motion (foilcfd_motion_channel), kept
 *        on the host: a sinusoid or a piecewise-linear table, evaluated on
 *        the schedule's own clock. Value, slope, range and steepest slope
 *        are all the library needs from it: the pose, the wall speed, the
 *        sub-box every pose fits in, and the time step.
 */
struct Channel {
    int    kind = FOILCFD_CHANNEL_NONE; ///< foilcfd_channel_kind.
    double mean = 0.0;                  ///< Sine: centre value.
    double amp = 0.0;                   ///< Sine: half swing.
    double omega = 0.0;                 ///< Sine: 2 pi f [rad/s].
    double phase = 0.0;                 ///< Sine: phase [rad].
    std::vector<double> t, v;           ///< Table rows (times rise strictly).

    /// @brief True when the channel can move anything at all.
    bool on() const { return kind == FOILCFD_CHANNEL_SINE || kind == FOILCFD_CHANNEL_TABLE; }

    /// @brief Value at schedule time @p ts [s] (held flat past a table's ends).
    double value(double ts) const {
        if (kind == FOILCFD_CHANNEL_SINE) return mean + amp * std::sin(omega * ts + phase);
        if (kind != FOILCFD_CHANNEL_TABLE || t.empty()) return 0.0;
        if (ts <= t.front()) return v.front();
        if (ts >= t.back()) return v.back();
        const auto it = std::upper_bound(t.begin(), t.end(), ts);
        const std::size_t i = static_cast<std::size_t>(it - t.begin());
        const double a = (ts - t[i - 1]) / (t[i] - t[i - 1]);
        return v[i - 1] + a * (v[i] - v[i - 1]);
    }

    /// @brief Slope at schedule time @p ts [value per s]: the sine's
    ///        derivative, a table segment's slope (0 past either end).
    double slope(double ts) const {
        if (kind == FOILCFD_CHANNEL_SINE) return amp * omega * std::cos(omega * ts + phase);
        if (kind != FOILCFD_CHANNEL_TABLE || t.size() < 2) return 0.0;
        if (ts < t.front() || ts >= t.back()) return 0.0;
        const auto it = std::upper_bound(t.begin(), t.end(), ts);
        const std::size_t i = static_cast<std::size_t>(it - t.begin());
        if (i == 0 || i >= t.size()) return 0.0;
        return (v[i] - v[i - 1]) / (t[i] - t[i - 1]);
    }

    /// @brief Smallest and largest value the channel ever takes.
    void range(double& lo, double& hi) const {
        if (kind == FOILCFD_CHANNEL_SINE) {
            lo = mean - std::fabs(amp);
            hi = mean + std::fabs(amp);
            return;
        }
        lo = hi = 0.0;
        if (kind != FOILCFD_CHANNEL_TABLE || v.empty()) return;
        lo = hi = v.front();
        for (double x : v) { lo = std::min(lo, x); hi = std::max(hi, x); }
    }

    /// @brief Steepest |slope| the channel ever has [value per s].
    double maxSlope() const {
        if (kind == FOILCFD_CHANNEL_SINE) return std::fabs(amp) * omega;
        double m = 0.0;
        for (std::size_t i = 1; i < t.size(); ++i)
            m = std::max(m, std::fabs(v[i] - v[i - 1]) / (t[i] - t[i - 1]));
        return m;
    }
};

/// Kinds of rotor model a body can be (Body::model).
constexpr int kModelNone = 0; ///< An STL body (still, rotor or scheduled).
constexpr int kModelDisk = 1; ///< Actuator disk (foilcfd_add_actuator_disk).
constexpr int kModelLine = 2; ///< Actuator line (foilcfd_add_actuator_line).

/// @brief One body: an STL body with its world-frame triangles and its role,
/// or a rotor model without geometry, and what the build made of it on the
/// device.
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
    // ---- thin-wall surface pass (voxelizer_stl.cuh) ----
    // Triangles that bound material thinner than kThinWallCells: their
    // crossed cells are made solid on top of the inside test, at every
    // voxelization (a rigid property: measured once, at angle 0).
    std::uint32_t* dThinIds = nullptr; ///< Thin triangle indices (device).
    std::uint32_t  thinCount = 0;      ///< Entries in dThinIds; 0 = inside rule only.
    std::int64_t   surfaceCells = 0;   ///< Cells the last surface pass added.
    double       omegaBuild = 0.0;   ///< |omega| at the build: the cap of set_rotor_speed.

    // ---- prescribed rigid motion (foilcfd_set_body_motion) ----------------
    // The rotation reuses the rotor's axisW / pointW (world, placed pose),
    // axisT / pointL (tunnel frame, lattice cells), angle (the angle the
    // cells were cut at), revoxRequested and revoxCount.
    bool    scheduled = false;          ///< The body follows a prescribed motion.
    Channel rot;                        ///< theta(t) [rad].
    std::array<Channel, FOILCFD_MAX_TRANSLATION_CHANNELS> trans; ///< s_k(t) [m].
    std::array<V3, FOILCFD_MAX_TRANSLATION_CHANNELS> dirW{};     ///< Unit directions, world.
    std::array<V3, FOILCFD_MAX_TRANSLATION_CHANNELS> dirT{};     ///< The same, tunnel frame.
    double  startS = 0.0;               ///< Sim time the schedule's clock starts [s].
    V3      offsetL{0, 0, 0};           ///< d of the pose the cells were cut at [cells].
    V3      refL0{0, 0, 0};             ///< Moment point in the placed pose [cells].
    double  maxSurfaceMs = 0.0;         ///< Fastest surface speed over the schedule [m/s].
    double  rMaxM = 0.0;                ///< Farthest vertex from the hinge axis [m].

    // ---- surface loads (built on the first foilcfd_get_surface_forces) ----
    std::vector<float> latTris;      ///< Lattice-frame triangles at angle 0 (host).
    int*   dGridStart = nullptr;     ///< Bucket offsets (CSR).
    int*   dGridIds   = nullptr;     ///< Triangle ids per bucket.
    float* dTriForce  = nullptr;     ///< 3 floats per triangle: the call's last step.
    float* dTriForcePre = nullptr;   ///< The same for the step before it.
    unsigned long long* dMiss = nullptr; ///< Unmapped links [pre, post].
    bool   surfaceArmed = false;     ///< Sampled at the end of every foilcfd_step.
    std::int64_t surfaceStep = -1;   ///< Step the pair in dTriForce(Pre) belongs to.
    lib::TriGridView grid;           ///< Device view (tris = dTris).
    // ---- a still body's wall links, each with its triangle: searched once
    //      and walked by every snapshot after (buildSurfaceLinks). A rotor
    //      keeps none: its links map through an angle that moves every step.
    lib::SurfaceLink* dLinks = nullptr;  ///< The list (device), linkCap entries.
    long long linkCap = 0;               ///< Entries dLinks holds room for.
    long long linkCount = 0;             ///< Entries in use.
    unsigned long long linkMiss = 0;     ///< Links with no triangle in reach.
    bool   linksValid = false;           ///< The list matches the present flags.
    unsigned long long* dLinkCounters = nullptr; ///< Two counters of the list's build.

    // ---- rotor model (kModelDisk / kModelLine): inputs -------------------
    // A model body has no triangles; axisW, pointW and omega above hold its
    // axis, centre and speed, and rotor stays false (nothing is voxelized).
    int    model = kModelNone;       ///< kModelNone, kModelDisk or kModelLine.
    double hubM = 0.0;               ///< Disk: inner radius [m]. Line: first section r.
    double tipM = 0.0;               ///< Disk: outer radius [m]. Line: last section r.
    double thickCells = 2.0;         ///< Disk: thickness at half height [cells].
    std::vector<double> radial;      ///< Disk: rows r_m, dT/dr [N/m], dQ/dr [N m/m].
    int    blades = 0;               ///< Line: blade count.
    std::vector<double> sections;    ///< Line: rows r_m, chord_m, twist_deg.
    std::vector<foilcfd_polar> polars; ///< Line: 1, or one per section row.
    double epsCells = 2.0;           ///< Line: Gaussian width [cells].
    bool   tipCorrection = false;    ///< Line: Shen et al. (2005) tip factor.
    int    updateEvery = 1;          ///< Line: steps between force updates.
    int    pointsPerBlade = 0;       ///< Line: 0 = automatic.
    double spin = 1.0;               ///< Line: the sense the blades are built to turn.

    // ---- rotor model: build products ---------------------------------------
    long long* dModelCells = nullptr; ///< Forced cells (disk) or annulus cells (line).
    int    modelCellCount = 0;
    float* dDiskF[3] = {nullptr, nullptr, nullptr}; ///< Disk: force on the air per cell.
    double diskReact[6] = {0, 0, 0, 0, 0, 0}; ///< Disk: reaction force and moment about
                                              ///< the slot reference at full load [lattice].
    lib::AlPoint* dAlPoints = nullptr; ///< Line: points of one blade (device).
    std::vector<lib::AlPoint> hAlPoints; ///< Line: the same, host copy.
    float2* dAlForce[2] = {nullptr, nullptr}; ///< Line: point forces, double-buffered.
    int    alCur = 0;                ///< Line: buffer holding the latest forces.
    lib::AlGeometry alGeo;           ///< Line: layout (lattice, tunnel frame).
    double alAngleAtUpdate = 0.0;    ///< Line: blade angle of the latest forces [rad].
    std::int64_t alSince = 0;        ///< Line: steps since the latest update.
};

/// Steps between wall-model updates once the ramp is over. The app updates
/// once per drawn frame; u_tau is a slow quantity and the update only moves
/// it a quarter of the way per call (kWallModelEmaAlpha), so a short fixed
/// cadence keeps the model's state as fresh as the app's without paying a
/// launch per step.
constexpr std::int64_t kWallModelEvery = 16;

/// Cap on the TRT odd relaxation time (LBMSolver::setWallNumerics).
constexpr float kOddTauMax = 1.0f;

/// Cells added around the rotors' swept boxes for the region whose wall
/// list is rebuilt at each re-voxelization: a wall cell's link mask reaches
/// one cell, its normal stencil kWallNormalRadius cells and its sample point
/// kWallSampleCellsCoarse cells, so any cell farther than this from a cell
/// that can change keeps its entry.
constexpr int kWallRegionPad = kWallNormalRadius + kWallSampleCellsCoarse - 1;

/// @brief Device mirror of the wall model's cell list (wall_model.h layout).
/// Entries [0, outer) never change after the build; entries [outer, count)
/// lie in the rotor region and are replaced at every re-voxelization.
struct WallList {
    long long*     dCell   = nullptr; ///< Unpadded wall-cell index.
    long long*     dSample = nullptr; ///< Unpadded sample-cell index.
    float*         dN[3]   = {nullptr, nullptr, nullptr}; ///< Fluid normal.
    float*         dDist   = nullptr; ///< Sample wall distance [cells].
    std::uint32_t* dMask   = nullptr; ///< Bit q: pull link q is solid.
    float*         dUTau   = nullptr; ///< Friction velocity (EMA state).
    WallModelDeviceStats* dStats = nullptr;
    int capacity = 0;                 ///< Allocated entries.
    int count    = 0;                 ///< Live entries.
    int outer    = 0;                 ///< Fixed entries (outside the region).
    bool hasRegion = false;           ///< Rotors present.
    lib::CellBox inner;               ///< Cells whose entries may change.
    lib::CellBox scan;                ///< inner plus the stencil reach.
    std::vector<long long> tailCells; ///< Host copy of the region's cells.

    /// @brief Device view for the update kernel.
    WallCellListView view() const {
        return WallCellListView{dCell, dSample, dN[0], dN[1], dN[2], dDist,
                                dMask, dUTau, count};
    }

    /// @brief Release every device allocation (safe to repeat).
    void free() {
        cudaFree(dCell); cudaFree(dSample);
        for (float* p : dN) cudaFree(p);
        cudaFree(dDist); cudaFree(dMask); cudaFree(dUTau); cudaFree(dStats);
        *this = WallList{};
    }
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
    /// The inflow's yaw about the tunnel's up [rad] (foilcfd_set_inflow_yaw):
    /// the inlet and the moving ground turn by it together. 0 = along +x.
    double inflowYaw = 0.0;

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
    /// Walls' own velocity on their solid cells, zero elsewhere (WallSlipView).
    std::uint16_t* dUw[3] = {nullptr, nullptr, nullptr};
    lib::OwnerMotion* dMotion = nullptr;
    float*  dRefs  = nullptr;
    double* dLoads = nullptr;
    double* dLoadsPre = nullptr;   ///< The step before the call's last (pair average).
    float*  dGather = nullptr;
    std::size_t gatherCap = 0;
    std::uint16_t* dSlice = nullptr;     ///< foilcfd_read_slice staging (binary16 pixels).
    std::size_t sliceCap = 0;
    std::uint16_t* dVolume = nullptr;    ///< foilcfd_read_volume staging (five binary16 planes).
    std::size_t volumeCap = 0;

    // ---- motion over time ----
    std::vector<lib::OwnerMotion> hMotion; ///< Host copy of dMotion.

    // ---- prescribed body motion (foilcfd_set_body_motion) ----
    int scheduledCount = 0;                ///< Bodies on a schedule.
    std::uint8_t* dOwnerPrev = nullptr;    ///< Owner bytes before the last re-voxelization.
    unsigned long long* dRefillCount = nullptr; ///< Refilled-cell counter (one per slot).

    // ---- wall model (FOILCFD_WALLS_MODELLED) ----
    bool wallModel = false;              ///< Config asked for it.
    std::uint16_t* dUt[3] = {nullptr, nullptr, nullptr}; ///< Own velocity (solid) + slip (fluid), what the step reads.
    WallList wm;                         ///< The modelled wall cells.
    float latticeRef = 0.0f;             ///< Lattice speed of U_ref (cutoff scale).
    std::int64_t sinceWallModel = kWallModelEvery; ///< Steps since the last update (due at once).

    // ---- clocks ----
    std::int64_t steps = 0;
    float  slipFactor = -1.0f;
    bool   slipDirty = true;
    int    revoxEvery = 0;
    std::int64_t sinceRevox = 0;
    double mlups = 0.0;

    // ---- rotor models ----
    int    modelCount = 0;               ///< Actuator disks and lines added.
    std::vector<float> hRefs;            ///< Moment points per slot [cells] (host copy of dRefs).
    unsigned long long* dFingerprint = nullptr; ///< foilcfd_state_fingerprint scratch.

    // ---- load cache ----
    std::vector<double> hLoads;
    std::int64_t loadsStep = -1;
    std::int64_t pairStep = -1;    ///< Step whose (pre, post) load pair is on the device.

    ~foilcfd_sim() { release(); }

    /// @brief Free every device allocation (safe to repeat).
    void release() {
        if (solver) { solver->shutdown(); solver.reset(); }
        for (Body& b : bodies) {
            cudaFree(b.dTris); b.dTris = nullptr;
            cudaFree(b.dWork); b.dWork = nullptr;
            cudaFree(b.dSub);  b.dSub = nullptr;
            cudaFree(b.dThinIds); b.dThinIds = nullptr;
            b.thinCount = 0;
            cudaFree(b.dGridStart); b.dGridStart = nullptr;
            cudaFree(b.dGridIds);   b.dGridIds = nullptr;
            cudaFree(b.dTriForce);  b.dTriForce = nullptr;
            cudaFree(b.dTriForcePre); b.dTriForcePre = nullptr;
            cudaFree(b.dMiss); b.dMiss = nullptr;
            cudaFree(b.dLinks); b.dLinks = nullptr;
            cudaFree(b.dLinkCounters); b.dLinkCounters = nullptr;
            b.linkCap = 0; b.linkCount = 0; b.linkMiss = 0;
            b.linksValid = false;
            b.surfaceArmed = false;
            b.grid = lib::TriGridView{};
            // Rotor-model buffers (none for an STL body).
            cudaFree(b.dModelCells); b.dModelCells = nullptr;
            b.modelCellCount = 0;
            for (auto& p : b.dDiskF) { cudaFree(p); p = nullptr; }
            cudaFree(b.dAlPoints); b.dAlPoints = nullptr;
            for (auto& p : b.dAlForce) { cudaFree(p); p = nullptr; }
        }
        cudaFree(dFingerprint); dFingerprint = nullptr;
        cudaFree(dOwnerPrev); dOwnerPrev = nullptr;
        cudaFree(dRefillCount); dRefillCount = nullptr;
        cudaFree(dLoadsPre); dLoadsPre = nullptr;
        for (std::uint8_t** p : {&dFlags, &dOwner, &dBaseFlags, &dBaseOwner}) {
            cudaFree(*p); *p = nullptr;
        }
        for (auto& p : dUw) { cudaFree(p); p = nullptr; }
        for (auto& p : dUt) { cudaFree(p); p = nullptr; }
        wm.free();
        cudaFree(dMotion); dMotion = nullptr;
        cudaFree(dRefs); dRefs = nullptr;
        cudaFree(dLoads); dLoads = nullptr;
        cudaFree(dGather); dGather = nullptr; gatherCap = 0;
        cudaFree(dSlice); dSlice = nullptr; sliceCap = 0;
        cudaFree(dVolume); dVolume = nullptr; volumeCap = 0;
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

/// @brief Is the body a rotor model (an actuator disk or line, no geometry)?
bool isModel(const Body& b) { return b.model != kModelNone; }

/// @brief Moment point of a body in the world frame (what the kernel used):
/// the caller's point, else the axis point of a rotor or rotor model, else
/// the transform translation.
V3 bodyRef(const Body& b) {
    return b.momentRefSet ? b.momentRef : ((b.rotor || isModel(b)) ? b.pointW : b.translation);
}

// ===========================================================================
// Prescribed body motion: the schedule's pose and speed at a sim time.
//
// A point x of the placed body sits at p + d(t) + R(a, theta(t)) (x - p);
// its wall moves at d'(t) + theta'(t) a x (x(t) - p - d(t)). The schedule's
// clock is sim time minus start_s, held at 0 (pose of t = 0, no speed)
// before it. These helpers are the one place that arithmetic lives.
// ===========================================================================

/// @brief Does the body's wall move (a rotor or a scheduled body)?
bool moves(const Body& b) { return b.rotor || b.scheduled; }

/// @brief The pose and speed of a scheduled body, world frame, SI.
struct SchedulePose {
    double ts = 0.0;      ///< Schedule time [s].
    double angle = 0.0;   ///< theta [rad].
    double omega = 0.0;   ///< theta' [rad/s] (0 before the clock starts).
    V3     offset{0, 0, 0};   ///< d [m], world.
    V3     velocity{0, 0, 0}; ///< d' [m/s], world.
};

/// @brief The schedule of @p b at sim time @p simT [s].
SchedulePose scheduleAt(const Body& b, double simT) {
    SchedulePose p;
    if (!b.scheduled) return p;
    const bool running = simT >= b.startS;
    p.ts = running ? simT - b.startS : 0.0;
    p.angle = b.rot.value(p.ts);
    p.omega = running ? b.rot.slope(p.ts) : 0.0;
    for (int k = 0; k < FOILCFD_MAX_TRANSLATION_CHANNELS; ++k) {
        const Channel& c = b.trans[static_cast<std::size_t>(k)];
        if (!c.on()) continue;
        const V3& e = b.dirW[static_cast<std::size_t>(k)];
        p.offset = add(p.offset, scale(e, c.value(p.ts)));
        if (running) p.velocity = add(p.velocity, scale(e, c.slope(p.ts)));
    }
    return p;
}

/// @brief World displacement [m] to lattice displacement [cells] (rotation
/// into the tunnel frame, then the cell size; no origin shift).
V3 toLatticeVector(const foilcfd_sim* sim, const V3& w) {
    return scale(mul(sim->R, w), 1.0 / sim->cfg.cell_size_m);
}

/// @brief The rigid motion of a scheduled body at sim time @p simT in the
/// kernels' units (cells, steps), for the wall velocity and the refill.
lib::OwnerMotion scheduledMotion(const foilcfd_sim* sim, const Body& b, double simT) {
    lib::OwnerMotion m;
    const SchedulePose p = scheduleAt(b, simT);
    const double dt = static_cast<double>(sim->sc.dt);
    // ---- d' in cells per step, theta' in radians per step ----
    const V3 velL = scale(toLatticeVector(sim, p.velocity), dt);
    const V3 offL = toLatticeVector(sim, p.offset);
    const double omegaL = p.omega * dt;
    for (int k = 0; k < 3; ++k) {
        m.vel[k] = static_cast<float>(velL[k]);
        m.omega[k] = static_cast<float>(b.axisT[k] * omegaL);
        // The hinge rides the translation: velocities are taken about p + d.
        m.point[k] = static_cast<float>(b.pointL[k] + offL[k]);
    }
    m.unramped = 1.0f; // the schedule is followed as given, never ramped
    return m;
}

/// @brief The moment point of a scheduled body at sim time @p simT in
/// lattice cells: the placed-pose point carried by the body's motion.
V3 scheduledRefLattice(const foilcfd_sim* sim, const Body& b, double simT) {
    const SchedulePose p = scheduleAt(b, simT);
    const V3 offL = toLatticeVector(sim, p.offset);
    const V3 turned = mul(axisAngle(b.axisT, p.angle), sub(b.refL0, b.pointL));
    return add(add(b.pointL, offL), turned);
}

/// @brief The same point in the world frame [m] (what foilcfd_loads reports).
V3 scheduledRefWorld(const Body& b, double simT) {
    const SchedulePose p = scheduleAt(b, simT);
    const V3 turned = mul(axisAngle(b.axisW, p.angle), sub(bodyRef(b), b.pointW));
    return add(add(b.pointW, p.offset), turned);
}

/// @brief Sim time of step @p step [s] on the library's own clock.
double simTimeAt(const foilcfd_sim* sim, std::int64_t step) {
    return static_cast<double>(step) * static_cast<double>(sim->sc.dt);
}

/// Cut periods [steps] from which a scheduled body's cells are cut at the
/// present pose instead of the period's middle: a body that is (almost)
/// never re-cut has no coming period to centre on.
constexpr int kCentredCutMaxPeriod = 1000000;

/**
 * @brief The sim time whose pose a scheduled body's cells are cut at, for a
 *        cut made at @p tNow: the middle of the period the cells will stand
 *        for, tNow + revoxEvery dt / 2 (time-centred). Cut at the present
 *        pose instead, the cells lag the body by up to a whole period and by
 *        half of one on average, and the wall's exact speed then pushes on a
 *        wall that stands behind the body: measured on a plunging NACA 0004
 *        at k = 0.25 (docs/MOVING_BODIES.md), the lift amplitude rose with
 *        the period, +86 % with the cells never re-cut, +34 % re-cut every
 *        249 steps and +20 % every 25, all in phase with the wall's speed.
 *        Centred, the cells lead the body for half the period and lag it for
 *        the other half, so the mean of that error is zero.
 */
double cutTime(const foilcfd_sim* sim, double tNow) {
    const int n = sim->revoxEvery;
    if (n <= 0 || n >= kCentredCutMaxPeriod) return tNow;
    return tNow + 0.5 * static_cast<double>(n) * static_cast<double>(sim->sc.dt);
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

/// Angle between the poses envelopeBox samples [rad] (a quarter degree).
constexpr double kEnvelopeStepRad = 0.25 * 3.14159265358979323846 / 180.0;

/// Most vertex rotations envelopeBox spends (samples times vertices).
constexpr double kEnvelopeBudget = 2.0e7;

/**
 * @brief The box (lattice cells, tunnel frame) that holds a scheduled body
 *        at every pose its schedule can reach, before clampBox pads and clips
 *        it: the placed vertices turned about the hinge at angles sampled
 *        through the rotation channel's whole range (a quarter degree apart,
 *        fewer for a very large mesh), then widened by every extreme of the
 *        translation channels along their directions. The rotation and the
 *        translation are bounded separately, so the box holds any
 *        combination of the two whatever their timing. A point at radius r
 *        can stray r dA / 2 past the nearest sample, so that much is added.
 * @param lat Placed-pose vertices in lattice cells (9 floats per triangle).
 * @param lo,hi Receive the box corners.
 */
void envelopeBox(const foilcfd_sim* sim, const Body& b, const std::vector<float>& lat, V3& lo, V3& hi) {
    const double dx = sim->cfg.cell_size_m;
    const std::size_t nv = lat.size() / 3;
    lo = V3{1e300, 1e300, 1e300};
    hi = V3{-1e300, -1e300, -1e300};
    if (nv == 0) return;
    // ---- the rotation channel's range and the angles sampled through it ----
    double aLo = 0.0, aHi = 0.0;
    b.rot.range(aLo, aHi);
    const double span = aHi - aLo;
    std::size_t n = 1;
    if (span > 0.0) {
        const double want = std::ceil(span / kEnvelopeStepRad) + 1.0;
        const double budget = std::max(8.0, kEnvelopeBudget / static_cast<double>(nv));
        n = static_cast<std::size_t>(std::clamp(want, 2.0, budget));
    }
    const double dA = n > 1 ? span / static_cast<double>(n - 1) : 0.0;
    for (std::size_t s = 0; s < n; ++s) {
        const M3 r = axisAngle(b.axisT, aLo + dA * static_cast<double>(s));
        for (std::size_t i = 0; i + 2 < lat.size(); i += 3) {
            const V3 p = add(b.pointL, mul(r, sub(V3{lat[i], lat[i + 1], lat[i + 2]}, b.pointL)));
            for (int k = 0; k < 3; ++k) {
                lo[k] = std::min(lo[k], p[k]);
                hi[k] = std::max(hi[k], p[k]);
            }
        }
    }
    // ---- the samples' slack, then every extreme of the translation ----
    const double pad = 0.5 * dA * (b.rMaxM / dx);
    for (int j = 0; j < 3; ++j) {
        double tlo = 0.0, thi = 0.0;
        for (std::size_t k = 0; k < b.trans.size(); ++k) {
            if (!b.trans[k].on()) continue;
            double slo = 0.0, shi = 0.0;
            b.trans[k].range(slo, shi);
            const double e = b.dirT[k][static_cast<std::size_t>(j)] / dx;
            tlo += std::min(e * slo, e * shi);
            thi += std::max(e * slo, e * shi);
        }
        lo[static_cast<std::size_t>(j)] += tlo - pad;
        hi[static_cast<std::size_t>(j)] += thi + pad;
    }
}

/// @brief Voxelize one body at its current angle into its sub-box and stamp
/// it into (flags, owner) with owner byte index+1. Cells: the inside test
/// (ray parity), plus the cells its thin triangles cross (surface pass).
void voxelizeBody(foilcfd_sim* sim, std::size_t index, std::uint8_t* flags,
                  std::uint8_t* owner) {
    Body& b = sim->bodies[index];
    // The rigid map: rotate about the axis point by the current angle (rotors
    // only), then shift into sub-box coordinates.
    lib::RigidMap m;
    if (moves(b) && b.angle != 0.0) {
        const M3 r = axisAngle(b.axisT, b.angle);
        for (int i = 0; i < 9; ++i) m.r[i] = static_cast<float>(r[i]);
    }
    for (int i = 0; i < 3; ++i) m.pivot[i] = static_cast<float>(b.pointL[i]);
    // A scheduled body also slides by its offset d (cells): the map's
    // v' = pivot + R (v - pivot) - shift takes it as a smaller shift.
    const V3 slide = b.scheduled ? b.offsetL : V3{0, 0, 0};
    m.shift[0] = static_cast<float>(b.box.x0 - slide[0]);
    m.shift[1] = static_cast<float>(b.box.y0 - slide[1]);
    m.shift[2] = static_cast<float>(b.box.z0 - slide[2]);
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
    // Thin-wall surface pass: only a body with thin triangles runs it, so a
    // body without any keeps exactly the parity pass's cells (bit identity).
    b.surfaceCells = 0;
    if (b.thinCount > 0) {
        if (!b.dThinIds)
            raise(FOILCFD_ERR_INTERNAL, "body " + std::to_string(index) + " lost its thin-triangle list");
        const StlVoxelizeResult sr = voxelizeSurfaceOnDevice(
            DeviceTriangleBuffer{b.dWork, b.triCount}, b.dThinIds, b.thinCount, subDims, b.dSub,
            sim->stream);
        if (!sr.ok) raise(FOILCFD_ERR_CUDA, "surface pass of body " + std::to_string(index)
                                                + " failed: " + sr.error);
        b.surfaceCells = sr.solidCells;
        b.solidCells += sr.solidCells;
    }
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

/// @brief Measure which triangles of body @p index bound material thinner
/// than a cell (voxelizer_stl.cuh, "Thin-wall surface pass") and keep their
/// indices on the device for every voxelization of the body.
///
/// The inward side comes from the winding, checked against the mesh's
/// signed volume (divergence theorem, sum of v0 . (v1 x v2) / 6): positive
/// means the winding normals point out, negative that the whole mesh is
/// wound the other way. The lattice map (a rotation and a positive scale)
/// keeps that sign, so it is taken from the lattice-frame triangles.
/// Called once at the build, after b.dTris holds the body at angle 0.
void findThinWalls(foilcfd_sim* sim, std::size_t index) {
    Body& b = sim->bodies[index];
    b.thinCount = 0;
    if (b.triCount == 0 || !b.dTris || b.latTris.size() != static_cast<std::size_t>(b.triCount) * 9)
        raise(FOILCFD_ERR_INTERNAL, "body " + std::to_string(index) + " has no uploaded triangles");
    // Signed volume [cells^3], in double so a large mesh does not cancel out.
    double vol6 = 0.0;
    const std::vector<float>& t = b.latTris;
    for (std::size_t i = 0; i + 8 < t.size(); i += 9) {
        const double ax = t[i], ay = t[i + 1], az = t[i + 2];
        const double bx = t[i + 3], by = t[i + 4], bz = t[i + 5];
        const double cx = t[i + 6], cy = t[i + 7], cz = t[i + 8];
        vol6 += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
    }
    const float orientation = vol6 < 0.0 ? -1.0f : 1.0f;
    // Scratch list at full capacity; kept only when something is thin.
    std::uint32_t* ids = nullptr;
    devAlloc(&ids, b.triCount, "thin-triangle list");
    std::uint32_t count = 0;
    std::string err;
    if (!findThinTriangles(DeviceTriangleBuffer{b.dTris, b.triCount}, orientation, kThinWallCells,
                           ids, &count, sim->stream, &err)) {
        cudaFree(ids);
        raise(FOILCFD_ERR_CUDA, "thickness probe of body " + std::to_string(index) + " failed: " + err);
    }
    if (count == 0) {
        cudaFree(ids); // thick everywhere: the inside rule alone, as before
        return;
    }
    b.dThinIds = ids;
    b.thinCount = count;
}

// ===========================================================================
// Wall model (FOILCFD_WALLS_MODELLED).
//
// The app's iMEM wall function (sim/wall_model.h builds the cell list on the
// host, sim/lbm_wallmodel.cu solves Reichardt's law of the wall per cell and
// turns the modelled shear into a slip velocity on the bounce-back links).
// The library runs it on every wall, the ground included, with the wall's
// own velocity as the base: the law is solved on the flow relative to the
// wall and the stream-collide reads wall + slip from dUt. Rotors change the
// wall cells every re-voxelization, so only the region around their swept
// boxes is rescanned; the rest of the list is built once.
// ===========================================================================

/// @brief Is the unpadded @p cell inside @p box?
bool cellInBox(const foilcfd_sim* sim, long long cell, const lib::CellBox& box) {
    const long long nx = sim->dims.nx, nxny = nx * sim->dims.ny;
    const long long z = cell / nxny, rem = cell - z * nxny;
    const long long y = rem / nx, x = rem - y * nx;
    return x >= box.x0 && x < box.x1 && y >= box.y0 && y < box.y1 && z >= box.z0 && z < box.z1;
}

/// @brief Grow @p box by @p pad cells on every side, clamped to the grid.
lib::CellBox growBox(const foilcfd_sim* sim, const lib::CellBox& box, int pad) {
    lib::CellBox g;
    g.x0 = std::max(box.x0 - pad, 0); g.x1 = std::min(box.x1 + pad, sim->dims.nx);
    g.y0 = std::max(box.y0 - pad, 0); g.y1 = std::min(box.y1 + pad, sim->dims.ny);
    g.z0 = std::max(box.z0 - pad, 0); g.z1 = std::min(box.z1 + pad, sim->dims.nz);
    return g;
}

/// @brief Append entry @p i of @p src to @p dst with its cell and sample
/// indices replaced (sub-box to full-grid remap; identity for full lists).
void appendWallEntry(WallCellList& dst, const WallCellList& src, std::size_t i,
                     long long cell, long long sample) {
    dst.cellIdx.push_back(cell);
    dst.sampleIdx.push_back(sample);
    dst.normalX.push_back(src.normalX[i]);
    dst.normalY.push_back(src.normalY[i]);
    dst.normalZ.push_back(src.normalZ[i]);
    dst.sampleDist.push_back(src.sampleDist[i]);
    dst.linkMask.push_back(src.linkMask[i]);
}

/// @brief Grow the device list to at least @p need entries, keeping the
/// first wm.count entries (their u_tau EMA state included).
void wallReserve(foilcfd_sim* sim, int need) {
    WallList& wm = sim->wm;
    if (need <= wm.capacity) return;
    const int cap = std::max(need + need / 2, 1024);
    WallList g; // new arrays only; the metadata stays on wm
    try {
        devAlloc(&g.dCell, cap, "wall model list");
        devAlloc(&g.dSample, cap, "wall model list");
        for (float*& p : g.dN) devAlloc(&p, cap, "wall model list");
        devAlloc(&g.dDist, cap, "wall model list");
        devAlloc(&g.dMask, cap, "wall model list");
        devAlloc(&g.dUTau, cap, "wall model list");
    } catch (...) {
        g.free();
        throw;
    }
    // Carry the live entries over, device to device.
    const auto n = static_cast<std::size_t>(wm.count);
    if (n > 0) {
        auto copy = [&](void* dst, const void* src, std::size_t bytes) {
            cudaCheck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, sim->stream),
                      "wall model list copy");
        };
        copy(g.dCell, wm.dCell, n * sizeof(long long));
        copy(g.dSample, wm.dSample, n * sizeof(long long));
        for (int k = 0; k < 3; ++k) copy(g.dN[k], wm.dN[k], n * sizeof(float));
        copy(g.dDist, wm.dDist, n * sizeof(float));
        copy(g.dMask, wm.dMask, n * sizeof(std::uint32_t));
        copy(g.dUTau, wm.dUTau, n * sizeof(float));
        cudaCheck(cudaStreamSynchronize(sim->stream), "wall model list copy");
    }
    cudaFree(wm.dCell); cudaFree(wm.dSample);
    for (float* p : wm.dN) cudaFree(p);
    cudaFree(wm.dDist); cudaFree(wm.dMask); cudaFree(wm.dUTau);
    wm.dCell = g.dCell; wm.dSample = g.dSample;
    for (int k = 0; k < 3; ++k) wm.dN[k] = g.dN[k];
    wm.dDist = g.dDist; wm.dMask = g.dMask; wm.dUTau = g.dUTau;
    wm.capacity = cap;
}

/// @brief Upload @p l into the device list at @p offset, with u_tau from
/// @p uTau (one per entry) or zero when it is empty. Synchronizes: the host
/// vectors may die when the caller returns.
void wallUpload(foilcfd_sim* sim, const WallCellList& l, int offset,
                const std::vector<float>& uTau) {
    WallList& wm = sim->wm;
    const std::size_t n = l.size();
    if (n == 0) return;
    if (offset < 0 || offset + static_cast<long long>(n) > wm.capacity)
        raise(FOILCFD_ERR_INTERNAL, "wall model list upload past its capacity");
    auto up = [&](void* dst, const void* src, std::size_t bytes) {
        cudaCheck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, sim->stream),
                  "wall model list upload");
    };
    up(wm.dCell + offset, l.cellIdx.data(), n * sizeof(long long));
    up(wm.dSample + offset, l.sampleIdx.data(), n * sizeof(long long));
    up(wm.dN[0] + offset, l.normalX.data(), n * sizeof(float));
    up(wm.dN[1] + offset, l.normalY.data(), n * sizeof(float));
    up(wm.dN[2] + offset, l.normalZ.data(), n * sizeof(float));
    up(wm.dDist + offset, l.sampleDist.data(), n * sizeof(float));
    up(wm.dMask + offset, l.linkMask.data(), n * sizeof(std::uint32_t));
    if (uTau.size() == n)
        up(wm.dUTau + offset, uTau.data(), n * sizeof(float));
    else
        cudaCheck(cudaMemsetAsync(wm.dUTau + offset, 0, n * sizeof(float), sim->stream),
                  "wall model state clear");
    cudaCheck(cudaStreamSynchronize(sim->stream), "wall model list upload");
}

/// @brief Build the whole wall list from the initial flags (bodies, rotors
/// at angle 0, the ground) and split it into the fixed part and the rotor
/// region.
void wallBuild(foilcfd_sim* sim, const std::vector<std::uint8_t>& flags) {
    WallList& wm = sim->wm;
    // ---- rotor region: the union of the swept boxes, grown twice ----------
    lib::CellBox region;
    bool any = false;
    for (const Body& b : sim->bodies) {
        if (!moves(b)) continue; // rotors and scheduled bodies re-cut their cells
        if (!any) { region = b.box; any = true; continue; }
        region.x0 = std::min(region.x0, b.box.x0); region.x1 = std::max(region.x1, b.box.x1);
        region.y0 = std::min(region.y0, b.box.y0); region.y1 = std::max(region.y1, b.box.y1);
        region.z0 = std::min(region.z0, b.box.z0); region.z1 = std::max(region.z1, b.box.z1);
    }
    wm.hasRegion = any;
    if (any) {
        wm.inner = growBox(sim, region, kWallRegionPad);
        wm.scan = growBox(sim, wm.inner, kWallRegionPad);
        // The list builder wraps z periodically within the grid it is given;
        // a scan box that reaches a z face takes the whole span so its wrap
        // is the full grid's.
        if (wm.scan.z0 == 0 || wm.scan.z1 == sim->dims.nz) {
            wm.scan.z0 = 0;
            wm.scan.z1 = sim->dims.nz;
        }
    }

    // ---- the full list, split -------------------------------------------
    const WallCellList full =
        buildWallCellList(sim->dims, flags, flags, kWallSampleCellsCoarse);
    WallCellList fixed, inRegion;
    for (std::size_t i = 0; i < full.size(); ++i) {
        const bool r = any && cellInBox(sim, full.cellIdx[i], wm.inner);
        appendWallEntry(r ? inRegion : fixed, full, i, full.cellIdx[i], full.sampleIdx[i]);
    }
    const long long total = static_cast<long long>(fixed.size() + inRegion.size());
    if (total > 0x7fffffffLL)
        raise(FOILCFD_ERR_INVALID_ARGUMENT, "the wall model's cell list is too large");
    if (total > 0) wallReserve(sim, static_cast<int>(total));
    wm.outer = static_cast<int>(fixed.size());
    wallUpload(sim, fixed, 0, {});
    wallUpload(sim, inRegion, wm.outer, {});
    wm.count = static_cast<int>(total);
    wm.tailCells = inRegion.cellIdx;
    devAlloc(&wm.dStats, 1, "wall model stats");
    cudaCheck(cudaMemsetAsync(wm.dStats, 0, sizeof(WallModelDeviceStats), sim->stream),
              "wall model stats clear");
}

/// @brief After a re-voxelization: rescan the rotor region on the new flags
/// and replace the region's entries. Cells that stay wall cells keep their
/// u_tau, so the model's state does not restart at every swap.
void wallRebuildRegion(foilcfd_sim* sim) {
    WallList& wm = sim->wm;
    if (!wm.hasRegion || !wm.scan.valid()) return;
    const lib::CellBox& s = wm.scan;
    // ---- the scan box's flags, and the region's u_tau, to the host -------
    std::vector<std::uint8_t> sub(static_cast<std::size_t>(s.cells()));
    cudaMemcpy3DParms p{};
    p.srcPtr = make_cudaPitchedPtr(sim->dFlags, static_cast<std::size_t>(sim->dims.nx),
                                   static_cast<std::size_t>(sim->dims.nx),
                                   static_cast<std::size_t>(sim->dims.ny));
    p.srcPos = make_cudaPos(static_cast<std::size_t>(s.x0), static_cast<std::size_t>(s.y0),
                            static_cast<std::size_t>(s.z0));
    p.dstPtr = make_cudaPitchedPtr(sub.data(), static_cast<std::size_t>(s.nx()),
                                   static_cast<std::size_t>(s.nx()),
                                   static_cast<std::size_t>(s.ny()));
    p.extent = make_cudaExtent(static_cast<std::size_t>(s.nx()), static_cast<std::size_t>(s.ny()),
                               static_cast<std::size_t>(s.nz()));
    p.kind = cudaMemcpyDeviceToHost;
    cudaCheck(cudaMemcpy3DAsync(&p, sim->stream), "rotor region flag download");
    std::vector<float> oldTau(wm.tailCells.size());
    if (!oldTau.empty())
        cudaCheck(cudaMemcpyAsync(oldTau.data(), wm.dUTau + wm.outer, oldTau.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, sim->stream),
                  "wall model state download");
    cudaCheck(cudaStreamSynchronize(sim->stream), "rotor region download");

    // ---- rescan, keep the inner region, map back to the full grid ---------
    const GridDims sd{s.nx(), s.ny(), s.nz()};
    const WallCellList local = buildWallCellList(sd, sub, sub, kWallSampleCellsCoarse);
    const long long nx = sim->dims.nx, nxny = nx * sim->dims.ny;
    const long long snx = s.nx(), snxny = snx * s.ny();
    auto toGlobal = [&](long long li) {
        const long long z = li / snxny, rem = li - z * snxny;
        const long long y = rem / snx, x = rem - y * snx;
        return (x + s.x0) + nx * (y + s.y0) + nxny * (z + s.z0);
    };
    WallCellList region;
    std::vector<float> tau;
    std::size_t j = 0; // merge cursor: both cell lists ascend
    for (std::size_t i = 0; i < local.size(); ++i) {
        const long long cell = toGlobal(local.cellIdx[i]);
        if (!cellInBox(sim, cell, wm.inner)) continue;
        appendWallEntry(region, local, i, cell, toGlobal(local.sampleIdx[i]));
        while (j < wm.tailCells.size() && wm.tailCells[j] < cell) ++j;
        tau.push_back(j < wm.tailCells.size() && wm.tailCells[j] == cell ? oldTau[j] : 0.0f);
    }
    const long long total = static_cast<long long>(wm.outer) + static_cast<long long>(region.size());
    if (total > 0x7fffffffLL)
        raise(FOILCFD_ERR_INVALID_ARGUMENT, "the wall model's cell list is too large");
    if (total > 0) wallReserve(sim, static_cast<int>(total));
    wallUpload(sim, region, wm.outer, tau);
    wm.count = static_cast<int>(total);
    wm.tailCells = std::move(region.cellIdx);
}

/// @brief One wall-model update on the current populations: u_tau and the
/// slip of every listed cell, written into dUt's fluid cells (dUt's solid
/// cells keep the walls' own velocities, WallSlipView).
void wallUpdate(foilcfd_sim* sim) {
    sim->sinceWallModel = 0;
    if (!sim->wallModel || sim->wm.count <= 0) return;
    WallModelParams p;
    p.wallDensityLocal = true; // as the step's Ladd term (setWallNumerics)
    p.faceTangentSlip = true;  // no corner's slip pushes into one of its faces
    // The molecular lattice viscosity the step runs at, ramp included.
    p.nuLat = std::max((sim->solver->currentTau() - 0.5f) / 3.0f, 1e-7f);
    // The law of the wall runs on the AIR's viscosity, not the clamped one
    // the grid steps with: at 1 mm cells in real air the clamp raises the
    // lattice viscosity, and the raised value put the sample at a y+ of a
    // few, where the law hands back a laminar gradient at that viscosity.
    // The startup ramp scales both alike (currentTau over the base tau), so
    // early updates still see the flow's own regime.
    const float baseNu = (sim->sc.tau - 0.5f) / 3.0f;
    const float ramp = baseNu > 0.0f ? p.nuLat / baseNu : 1.0f;
    p.nuLaw = std::max(sim->sc.nu_lat_target * std::max(ramp, 1.0f), 1e-9f);
    p.utCutoff = 1e-3f * sim->latticeRef;
    const WallSlipView base = sim->moving ? WallSlipView{sim->dUw[0], sim->dUw[1], sim->dUw[2]}
                                          : WallSlipView{};
    cudaCheck(launchWallModelUpdate(sim->wm.view(), sim->solver->latticeView(), sim->dUt[0],
                                    sim->dUt[1], sim->dUt[2], p, sim->wm.dStats, sim->stream, base),
              "wall model update");
}

// ===========================================================================
// Rotor models (actuator disk and line): the host side of
// src/lib/rotor_models.cuh. Cell lists and point tables are made once at
// the build; the post-collision hook launches the kernels every step; the
// reported loads are the reaction of the force put into the air.
// ===========================================================================

/// pi in double precision.
constexpr double kPiD = 3.14159265358979323846;

/// Share of an actuator line's tip speed (|omega| R) the reference speed is
/// raised to (foilcfd.h, "Rotor models"): the tip then travels at most
/// u_lat / 0.3 cells per step (0.27 at the default 0.08), inside the one
/// cell per step an actuator line must not pass (Troldborg 2009), and a
/// slipstream of up to 0.3 of the tip speed stays at the lattice speed.
constexpr double kActuatorLineTipShare = 0.3;

/// The Gaussian is cut at this many widths (as rotor_models.cu), which
/// bounds an actuator line's annulus of cells.
constexpr double kLineCutWidths = 3.0;

/// @brief Column @p col of a row table (3 doubles per row, r first, r
/// strictly increasing) at @p r: piecewise-linear, flat past either end.
double tableAt(const std::vector<double>& rows, int col, double r) {
    const std::size_t n = rows.size() / 3;
    if (n == 0) return 0.0;
    if (r <= rows[0]) return rows[static_cast<std::size_t>(col)];
    if (r >= rows[3 * (n - 1)]) return rows[3 * (n - 1) + static_cast<std::size_t>(col)];
    std::size_t i = 1;
    while (i < n && rows[3 * i] < r) ++i; // first row at or past r
    const double r0 = rows[3 * (i - 1)], r1 = rows[3 * i];
    const double t = (r - r0) / (r1 - r0);
    const double v0 = rows[3 * (i - 1) + static_cast<std::size_t>(col)];
    const double v1 = rows[3 * i + static_cast<std::size_t>(col)];
    return v0 + t * (v1 - v0);
}

/// @brief Integral of column @p col over [hub, tip] as tableAt reads it:
/// flat from hub to the first row, trapezoids between rows, flat from the
/// last row to tip. Rows lie within [hub, tip] (validated at the add).
double tableIntegral(const std::vector<double>& rows, int col, double hub, double tip) {
    const std::size_t n = rows.size() / 3;
    if (n == 0 || !(tip > hub)) return 0.0;
    const auto c = static_cast<std::size_t>(col);
    double sum = rows[c] * (rows[0] - hub);
    for (std::size_t i = 1; i < n; ++i)
        sum += 0.5 * (rows[3 * (i - 1) + c] + rows[3 * i + c]) * (rows[3 * i] - rows[3 * (i - 1)]);
    sum += rows[3 * (n - 1) + c] * (tip - rows[3 * (n - 1)]);
    return sum;
}

/// @brief A unit vector perpendicular to the unit @p a (from the tunnel
/// axis least aligned with it), and the second one, e2 = a x e1.
void perpendicularBasis(const V3& a, V3& e1, V3& e2) {
    int k = 0;
    for (int j = 1; j < 3; ++j)
        if (std::fabs(a[j]) < std::fabs(a[k])) k = j;
    V3 t{0.0, 0.0, 0.0};
    t[static_cast<std::size_t>(k)] = 1.0;
    e1 = sub(t, scale(a, dot(t, a)));
    e1 = scale(e1, 1.0 / norm(e1)); // |e1| >= sqrt(2/3): a has a component >= 1/sqrt(3) elsewhere
    e2 = cross(a, e1);
}

/// @brief The speed a rotor model adds to the reference speed [m/s]
/// (foilcfd.h, "Rotor models").
/// @param inflow The inflow speed [m/s].
double modelSpeed(const foilcfd_sim* sim, const Body& b, double inflow) {
    if (b.model == kModelDisk) {
        // Ideal far wake of momentum theory in axial flow: T = 2 rho A
        // v_i (V + v_i), wake speed V + 2 v_i.
        const double T = std::fabs(tableIntegral(b.radial, 1, b.hubM, b.tipM));
        const double A = kPiD * (b.tipM * b.tipM - b.hubM * b.hubM);
        const double rho = sim->cfg.air_density_kgm3;
        const double vi = -0.5 * inflow + std::sqrt(0.25 * inflow * inflow + T / (2.0 * rho * A));
        return inflow + 2.0 * vi;
    }
    if (b.model == kModelLine) return kActuatorLineTipShare * std::fabs(b.omega) * b.tipM;
    return 0.0;
}

/// @brief Upload a host vector into a fresh device buffer.
template <class T>
void devUpload(T** dst, const std::vector<T>& src, cudaStream_t stream, const char* what) {
    devAlloc(dst, std::max<std::size_t>(src.size(), 1), what);
    if (!src.empty())
        cudaCheck(cudaMemcpyAsync(*dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream),
                  what);
}

/// @brief Build an actuator disk's forced cells from the initial flags.
///
/// The loading per unit radius (dT/dr, dQ/dr) is spread over the annulus
/// hub <= r <= tip with a raised-cosine axial profile
/// phi(s) = (1 + cos(pi s / H)) / 2, |s| < H (H = thickness at half height,
/// whose integral over s is H), so a ring of radius r carries the force
/// densities dT/dr phi / (2 pi r H) along the axis and dQ/dr / r phi /
/// (2 pi r H) around it. The discrete sums over every cell centre of the
/// annulus (inside the grid or not) are then scaled to the table's
/// integrals, so the cells carry the table's thrust and torque exactly;
/// cells outside the grid or not plain fluid at the build are left out and
/// their share with them. The air gets -T along the axis and the torque in
/// the sense of the spin.
void buildDisk(foilcfd_sim* sim, std::size_t bi, const std::vector<std::uint8_t>& flags) {
    Body& b = sim->bodies[bi];
    const double dx = sim->cfg.cell_size_m;
    // ---- the disk in lattice coordinates (tunnel frame) ----------------------
    b.axisT = mul(sim->R, b.axisW);
    b.pointL = toLattice(sim, b.pointW);
    b.omegaLat = sim->sc.angularVelocityToLattice(b.omega);
    b.omegaBuild = std::fabs(b.omega);
    const V3 a = b.axisT, c = b.pointL;
    const double hubC = b.hubM / dx, tipC = b.tipM / dx, H = b.thickCells;
    const double Hm = H * dx, vol = dx * dx * dx;
    const double spin = b.omega < 0.0 ? -1.0 : 1.0;
    const double fScale = sim->sc.forceToPhysical(1.0, sim->cfg.air_density_kgm3); // N per lattice force
    if (!(fScale > 0.0) || !std::isfinite(fScale))
        raise(FOILCFD_ERR_INTERNAL, "the force scale of the grid is not a positive number");

    // ---- every cell centre of the annulus, unclipped box ---------------------
    long long lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        const double ak = std::fabs(a[k]);
        const double ext = tipC * std::sqrt(std::max(0.0, 1.0 - ak * ak)) + H * ak;
        lo[k] = static_cast<long long>(std::floor(c[k] - ext)) - 1;
        hi[k] = static_cast<long long>(std::ceil(c[k] + ext)) + 1;
    }
    // The walk covers the whole annulus, in the grid or not (its sums set
    // the scale below); a disk far larger than the grid is refused before
    // it can make that walk unbounded.
    {
        const double walk = static_cast<double>(hi[0] - lo[0] + 1) * static_cast<double>(hi[1] - lo[1] + 1)
                            * static_cast<double>(hi[2] - lo[2] + 1);
        const double grid = static_cast<double>(sim->dims.cellCount());
        if (walk > 8.0 * grid + 1.0e6)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "actuator disk (body " + std::to_string(bi)
                                                    + ") is far larger than the grid");
    }
    struct Kept { long long cell; double fa, ft; V3 eth; V3 pos; };
    std::vector<Kept> kept;
    double sumT = 0.0, sumQ = 0.0;
    const long long nx = sim->dims.nx, ny = sim->dims.ny, nz = sim->dims.nz;
    const auto fluid = static_cast<std::uint8_t>(CellFlag::Fluid);
    for (long long z = lo[2]; z <= hi[2]; ++z)
        for (long long y = lo[1]; y <= hi[1]; ++y)
            for (long long x = lo[0]; x <= hi[0]; ++x) {
                const V3 p{x + 0.5, y + 0.5, z + 0.5};
                const V3 d = sub(p, c);
                const double s = dot(d, a);
                if (std::fabs(s) >= H) continue;
                const V3 rv = sub(d, scale(a, s));
                const double r = norm(rv);
                if (!(r > 0.0) || r < hubC || r > tipC) continue;
                // Force on this cell [N] at full load: axial (the disk's
                // thrust share) and tangential (its torque share / r).
                const double phi = 0.5 * (1.0 + std::cos(kPiD * s / H));
                const double rm = r * dx;
                const double ring = phi / (2.0 * kPiD * rm * Hm) * vol;
                const double fa = tableAt(b.radial, 1, rm) * ring;
                const double ft = tableAt(b.radial, 2, rm) / rm * ring;
                sumT += fa;
                sumQ += ft * rm;
                // Kept only inside the grid and on plain fluid.
                if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) continue;
                const long long cell = x + nx * (y + ny * z);
                if (flags[static_cast<std::size_t>(cell)] != fluid) continue;
                const V3 er = scale(rv, 1.0 / r);
                kept.push_back(Kept{cell, fa, ft, cross(a, er), p});
            }
    if (kept.empty())
        raise(FOILCFD_ERR_GEOMETRY, "actuator disk (body " + std::to_string(bi)
                                        + ") has no fluid cell inside the grid");

    // ---- scale the discrete sums to the table's integrals ---------------------
    const double T = tableIntegral(b.radial, 1, b.hubM, b.tipM);
    const double Q = tableIntegral(b.radial, 2, b.hubM, b.tipM);
    const double kT = (sumT != 0.0 && T / sumT > 0.0) ? T / sumT : 1.0;
    const double kQ = (sumQ != 0.0 && Q / sumQ > 0.0) ? Q / sumQ : 1.0;

    // ---- forces on the air in lattice units, and the reaction ----------------
    const V3 refL{sim->hRefs[3 * bi], sim->hRefs[3 * bi + 1], sim->hRefs[3 * bi + 2]};
    std::vector<long long> cells;
    std::vector<float> fx, fy, fz;
    cells.reserve(kept.size());
    fx.reserve(kept.size()); fy.reserve(kept.size()); fz.reserve(kept.size());
    V3 F{0, 0, 0}, M{0, 0, 0};
    for (const Kept& k : kept) {
        const V3 airN = add(scale(a, -kT * k.fa), scale(k.eth, spin * kQ * k.ft));
        const V3 air = scale(airN, 1.0 / fScale);
        cells.push_back(k.cell);
        fx.push_back(static_cast<float>(air[0]));
        fy.push_back(static_cast<float>(air[1]));
        fz.push_back(static_cast<float>(air[2]));
        F = sub(F, air);
        M = sub(M, cross(sub(k.pos, refL), air));
    }
    for (int k = 0; k < 3; ++k) { b.diskReact[k] = F[k]; b.diskReact[3 + k] = M[k]; }
    if (cells.size() > 0x7fffffffULL) raise(FOILCFD_ERR_INVALID_ARGUMENT, "the actuator disk covers too many cells");
    devUpload(&b.dModelCells, cells, sim->stream, "actuator disk cells");
    devUpload(&b.dDiskF[0], fx, sim->stream, "actuator disk forces");
    devUpload(&b.dDiskF[1], fy, sim->stream, "actuator disk forces");
    devUpload(&b.dDiskF[2], fz, sim->stream, "actuator disk forces");
    b.modelCellCount = static_cast<int>(cells.size());
    cudaCheck(cudaStreamSynchronize(sim->stream), "actuator disk upload"); // host vectors die here
}

/// @brief The polar of an actuator line at radius @p r [m]: the single
/// polar, or the per-section ones read linearly between section rows.
foilcfd_polar polarAtRadius(const Body& b, double r) {
    if (b.polars.size() == 1) return b.polars[0];
    const std::size_t n = b.sections.size() / 3;
    if (r <= b.sections[0]) return b.polars[0];
    if (r >= b.sections[3 * (n - 1)]) return b.polars[n - 1];
    std::size_t i = 1;
    while (i < n && b.sections[3 * i] < r) ++i;
    const double t = (r - b.sections[3 * (i - 1)]) / (b.sections[3 * i] - b.sections[3 * (i - 1)]);
    const foilcfd_polar& p0 = b.polars[i - 1];
    const foilcfd_polar& p1 = b.polars[i];
    auto lerp = [t](double u, double v) { return u + t * (v - u); };
    foilcfd_polar p{};
    p.cl_alpha_per_rad = lerp(p0.cl_alpha_per_rad, p1.cl_alpha_per_rad);
    p.alpha0_deg = lerp(p0.alpha0_deg, p1.alpha0_deg);
    p.cd0 = lerp(p0.cd0, p1.cd0);
    p.k = lerp(p0.k, p1.k);
    p.alpha_stall_deg = lerp(p0.alpha_stall_deg, p1.alpha_stall_deg);
    p.cl_max = lerp(p0.cl_max, p1.cl_max);
    return p;
}

/// @brief Build an actuator line: its points (one blade, the same for
/// every blade), its layout and the annulus of cells its Gaussian reaches.
///
/// Points sit at the centres of equal segments between the first and last
/// section. Past stall the polar follows Viterna & Corrigan (1982) with
/// Cd_max = 1.11 + 0.018 AR (AR = blade span / mean chord; 2.01 past AR 50),
/// its constants chosen so lift and drag are continuous at stall.
void buildLine(foilcfd_sim* sim, std::size_t bi, const std::vector<std::uint8_t>& flags) {
    Body& b = sim->bodies[bi];
    const double dx = sim->cfg.cell_size_m;
    const double deg = kPiD / 180.0;
    // ---- the rotor in lattice coordinates (tunnel frame) ---------------------
    b.axisT = mul(sim->R, b.axisW);
    b.pointL = toLattice(sim, b.pointW);
    b.omegaLat = sim->sc.angularVelocityToLattice(b.omega);
    b.omegaBuild = std::fabs(b.omega);
    const double hub = b.hubM, tip = b.tipM, span = tip - hub;

    // ---- points along one blade ------------------------------------------------
    int n = b.pointsPerBlade > 0 ? b.pointsPerBlade
                                 : std::max(8, static_cast<int>(std::ceil(span / dx)));
    n = std::min(n, 512);
    const double seg = span / n;
    std::vector<double> chords(static_cast<std::size_t>(n));
    double chordSum = 0.0;
    for (int k = 0; k < n; ++k) {
        chords[static_cast<std::size_t>(k)] = tableAt(b.sections, 1, hub + (k + 0.5) * seg);
        chordSum += chords[static_cast<std::size_t>(k)];
    }
    const double meanChord = chordSum / n;
    const double ar = meanChord > 0.0 ? span / meanChord : 0.0;
    const double cdMax = ar <= 50.0 ? 1.11 + 0.018 * ar : 2.01; // Viterna & Corrigan (1982)
    b.hAlPoints.assign(static_cast<std::size_t>(n), lib::AlPoint{});
    for (int k = 0; k < n; ++k) {
        const double rm = hub + (k + 0.5) * seg;
        const foilcfd_polar pol = polarAtRadius(b, rm);
        lib::AlPoint& p = b.hAlPoints[static_cast<std::size_t>(k)];
        p.r = static_cast<float>(rm / dx);
        p.dr = static_cast<float>(seg / dx);
        p.chord = static_cast<float>(chords[static_cast<std::size_t>(k)] / dx);
        p.twist = static_cast<float>(tableAt(b.sections, 2, rm) * deg);
        p.clAlpha = static_cast<float>(pol.cl_alpha_per_rad);
        p.alpha0 = static_cast<float>(pol.alpha0_deg * deg);
        p.cd0 = static_cast<float>(pol.cd0);
        p.k = static_cast<float>(pol.k);
        p.clMax = static_cast<float>(pol.cl_max);
        // Post-stall constants from the stall point (angle from zero lift).
        const double sz = (pol.alpha_stall_deg - pol.alpha0_deg) * deg;
        const double cls = std::min(pol.cl_alpha_per_rad * sz, pol.cl_max);
        const double cds = pol.cd0 + pol.k * cls * cls;
        const double ss = std::sin(sz), cs = std::cos(sz); // sz in (0, 80 deg]: cs > 0
        p.stallZ = static_cast<float>(sz);
        p.vA1 = static_cast<float>(0.5 * cdMax);
        p.vA2 = static_cast<float>((cls - cdMax * ss * cs) * ss / (cs * cs));
        p.vB1 = static_cast<float>(cdMax);
        p.vB2 = static_cast<float>((cds - cdMax * ss * ss) / cs);
    }

    // ---- layout ---------------------------------------------------------------
    V3 e1, e2;
    perpendicularBasis(b.axisT, e1, e2);
    lib::AlGeometry& g = b.alGeo;
    for (int k = 0; k < 3; ++k) {
        g.center[k] = static_cast<float>(b.pointL[k]);
        g.axis[k] = static_cast<float>(b.axisT[k]);
        g.e1[k] = static_cast<float>(e1[k]);
        g.e2[k] = static_cast<float>(e2[k]);
    }
    g.blades = b.blades;
    g.perBlade = n;
    g.epsilon = static_cast<float>(b.epsCells);
    g.spin = static_cast<float>(b.spin);
    g.tipRadius = static_cast<float>(tip / dx);
    g.tipCorrection = b.tipCorrection ? 1 : 0;
    g.periodicZ = sim->periodicZ ? 1 : 0;
    // Shen et al. (2005): g = exp(-0.125 (B Omega R / U - 21)) + 0.1, with U
    // the inflow along the axis at the build speed; in still air the ratio
    // is unbounded and g takes its limit 0.1. The exponent is held below 50.
    {
        const V3 inflowW = v3(sim->cfg.inflow_ms);
        const double u = std::fabs(dot(inflowW, b.axisW));
        double gs = 0.1;
        if (u > 0.0) {
            const double ratio = b.blades * std::fabs(b.omega) * tip / u;
            gs = std::exp(std::min(-0.125 * (ratio - 21.0), 50.0)) + 0.1;
        }
        g.shenG = static_cast<float>(gs);
    }

    // ---- the annulus the Gaussian reaches -----------------------------------------
    const V3 a = b.axisT, c = b.pointL;
    const double reach = kLineCutWidths * b.epsCells;
    const double rIn = std::max(0.0, hub / dx - reach), rOut = tip / dx + reach;
    long long lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        const double ak = std::fabs(a[k]);
        const double ext = rOut * std::sqrt(std::max(0.0, 1.0 - ak * ak)) + reach * ak;
        lo[k] = std::max<long long>(static_cast<long long>(std::floor(c[k] - ext)) - 1, 0);
        hi[k] = std::min<long long>(static_cast<long long>(std::ceil(c[k] + ext)) + 1,
                                    (k == 0 ? sim->dims.nx : k == 1 ? sim->dims.ny : sim->dims.nz) - 1);
    }
    const long long nx = sim->dims.nx, ny = sim->dims.ny;
    const auto fluid = static_cast<std::uint8_t>(CellFlag::Fluid);
    std::vector<long long> cells;
    for (long long z = lo[2]; z <= hi[2]; ++z)
        for (long long y = lo[1]; y <= hi[1]; ++y)
            for (long long x = lo[0]; x <= hi[0]; ++x) {
                const V3 d = sub(V3{x + 0.5, y + 0.5, z + 0.5}, c);
                const double s = dot(d, a);
                if (std::fabs(s) > reach) continue;
                const double r = norm(sub(d, scale(a, s)));
                if (r < rIn || r > rOut) continue;
                const long long cell = x + nx * (y + ny * z);
                if (flags[static_cast<std::size_t>(cell)] != fluid) continue;
                cells.push_back(cell);
            }
    if (cells.empty())
        raise(FOILCFD_ERR_GEOMETRY, "actuator line (body " + std::to_string(bi)
                                        + ") has no fluid cell inside the grid");
    if (cells.size() > 0x7fffffffULL) raise(FOILCFD_ERR_INVALID_ARGUMENT, "the actuator line covers too many cells");

    // ---- device copies ----------------------------------------------------------
    devUpload(&b.dModelCells, cells, sim->stream, "actuator line cells");
    devUpload(&b.dAlPoints, b.hAlPoints, sim->stream, "actuator line points");
    const std::size_t total = static_cast<std::size_t>(b.blades) * static_cast<std::size_t>(n);
    for (auto& p : b.dAlForce) {
        devAlloc(&p, total, "actuator line forces");
        cudaCheck(cudaMemsetAsync(p, 0, total * sizeof(float2), sim->stream), "actuator line forces");
    }
    b.modelCellCount = static_cast<int>(cells.size());
    b.alCur = 0;
    b.angle = 0.0;
    b.alAngleAtUpdate = 0.0;
    b.alSince = b.updateEvery; // the first step updates
    cudaCheck(cudaStreamSynchronize(sim->stream), "actuator line upload"); // host vectors die here
}

/// @brief The solver's post-collision hook (LBMSolver::setPostCollisionHook):
/// every rotor model's force on the freshly collided buffer. Enqueues only;
/// never throws (it runs inside the solver's step loop).
cudaError_t rotorModelHook(DeviceLatticeView fresh, long long step, void* user) noexcept {
    auto* sim = static_cast<foilcfd_sim*>(user);
    if (!sim) return cudaErrorInvalidValue;
    // The startup ramp of this step: the disk's load and every spin follow
    // it, as the walls and the inlet do.
    const float ramp = rampFactor(sim, step);
    for (Body& b : sim->bodies) {
        if (b.model == kModelDisk) {
            lib::ForcedCellsView v;
            v.cell = b.dModelCells;
            v.fx = b.dDiskF[0];
            v.fy = b.dDiskF[1];
            v.fz = b.dDiskF[2];
            v.count = b.modelCellCount;
            if (cudaError_t e = lib::launchDiskForcing(fresh, v, ramp, sim->stream); e != cudaSuccess)
                return e;
        } else if (b.model == kModelLine) {
            const double omegaStep = b.omegaLat * static_cast<double>(ramp); // signed [rad/step]
            // Keep the kernel's float angle small; the double one keeps counting.
            const float angle = static_cast<float>(std::fmod(b.angle, 2.0 * kPiD));
            if (b.alSince >= b.updateEvery) {
                // New point forces into the other buffer, then make it current.
                const int next = 1 - b.alCur;
                if (cudaError_t e = lib::launchActuatorLineForces(
                        fresh, b.alGeo, angle, static_cast<float>(omegaStep), b.dAlPoints,
                        b.dAlForce[b.alCur], b.dAlForce[next], sim->stream);
                    e != cudaSuccess)
                    return e;
                b.alCur = next;
                b.alSince = 0;
                b.alAngleAtUpdate = b.angle;
            }
            // The spread follows the blades every step.
            if (cudaError_t e = lib::launchActuatorLineSpread(fresh, b.alGeo, angle, b.dAlPoints,
                                                              b.dAlForce[b.alCur], 1.0f,
                                                              b.dModelCells, b.modelCellCount,
                                                              sim->stream);
                e != cudaSuccess)
                return e;
            ++b.alSince;
            b.angle += omegaStep;
        }
    }
    return cudaSuccess;
}

/// @brief Add every rotor model's reaction to the host loads (lattice
/// units, tunnel frame, moments about the slot points): a disk's fixed
/// reaction times the ramp of the last step, a line's from the point forces
/// of its latest update at that update's blade angle.
void addModelLoads(foilcfd_sim* sim) {
    const float ramp = sim->steps > 0 ? rampFactor(sim, sim->steps - 1) : 0.0f;
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
        const Body& b = sim->bodies[bi];
        if (!isModel(b)) continue;
        double* acc = &sim->hLoads[bi * static_cast<std::size_t>(lib::kLoadStride)];
        if (b.model == kModelDisk) {
            for (int k = 0; k < 6; ++k) acc[k] += static_cast<double>(ramp) * b.diskReact[k];
            continue;
        }
        // ---- actuator line: read the latest point forces back -------------
        const lib::AlGeometry& g = b.alGeo;
        const std::size_t total = static_cast<std::size_t>(g.blades) * static_cast<std::size_t>(g.perBlade);
        if (total == 0 || !b.dAlForce[b.alCur]) continue;
        std::vector<float2> h(total);
        cudaCheck(cudaMemcpyAsync(h.data(), b.dAlForce[b.alCur], total * sizeof(float2),
                                  cudaMemcpyDeviceToHost, sim->stream),
                  "actuator line force readback");
        cudaCheck(cudaStreamSynchronize(sim->stream), "actuator line force readback");
        const V3 axis{g.axis[0], g.axis[1], g.axis[2]};
        const V3 e1{g.e1[0], g.e1[1], g.e1[2]}, e2{g.e2[0], g.e2[1], g.e2[2]};
        const V3 center{g.center[0], g.center[1], g.center[2]};
        const V3 refL{sim->hRefs[3 * bi], sim->hRefs[3 * bi + 1], sim->hRefs[3 * bi + 2]};
        V3 F{0, 0, 0}, M{0, 0, 0};
        for (int bl = 0; bl < g.blades; ++bl) {
            const double psi = b.alAngleAtUpdate + 2.0 * kPiD * bl / g.blades;
            const double s = std::sin(psi), co = std::cos(psi);
            const V3 er = add(scale(e1, co), scale(e2, s));
            const V3 em = scale(add(scale(e1, -s), scale(e2, co)), static_cast<double>(g.spin));
            for (int k = 0; k < g.perBlade; ++k) {
                const float2 fp = h[static_cast<std::size_t>(bl) * static_cast<std::size_t>(g.perBlade)
                                    + static_cast<std::size_t>(k)];
                const V3 pos = add(center, scale(er, b.hAlPoints[static_cast<std::size_t>(k)].r));
                // The blade carries the opposite of what it pushes into the air.
                const V3 react = scale(add(scale(axis, fp.x), scale(em, fp.y)), -1.0);
                F = add(F, react);
                M = add(M, cross(sub(pos, refL), react));
            }
        }
        for (int k = 0; k < 3; ++k) { acc[k] += F[k]; acc[3 + k] += M[k]; }
    }
}

/// @brief A tunnel-frame vector turned about the tunnel's up (+y) by the
/// inflow's yaw, right-handed: (1, 0, 0) becomes (cos, 0, -sin). The ground
/// turns with the inflow, so a body that yaws to its path sees the road come
/// from the same side as the air (the frame of a car turning on its road).
/// @param sim Simulation (its inflowYaw).
/// @param t   Tunnel-frame vector.
/// @return The turned vector; @p t itself at yaw 0.
V3 yawed(const foilcfd_sim* sim, const V3& t) {
    if (!sim || sim->inflowYaw == 0.0) return t;
    const double c = std::cos(sim->inflowYaw), sn = std::sin(sim->inflowYaw);
    return V3{t[0] * c + t[2] * sn, t[1], -t[0] * sn + t[2] * c};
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
        // A yawed inflow turns the ground with it (yawed()).
        groundT = yawed(sim, groundT);
    }
    // A yawed inflow crosses the tunnel: its cross flow must leave through
    // the side faces it reaches, which only periodic side walls let it do (a
    // slip wall would stop the w the inlet gives and turn the flow by force).
    if (sim->inflowYaw != 0.0 && c.side_walls != FOILCFD_SIDES_PERIODIC)
        raise(FOILCFD_ERR_INVALID_ARGUMENT,
              "a yawed inflow crosses the side walls: give the case periodic side walls");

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
        if (isModel(b)) {
            // A rotor model has no triangles: its diameter is its size, and
            // its characteristic speed joins the reference speed (foilcfd.h,
            // "Rotor models").
            refLen = std::max(refLen, 2.0 * b.tipM);
            b.tipRadiusM = b.tipM;
            uRef = std::max(uRef, modelSpeed(sim, b, norm(inflowW)));
            continue;
        }
        if (b.scheduled) {
            // A scheduled body's fastest surface point over its whole
            // schedule: the translation's speed (the channels' steepest
            // slopes added, a bound whatever their directions) plus the
            // turn rate times the farthest vertex from the hinge axis.
            double r2 = 0.0;
            for (std::size_t i = 0; i < b.world.size(); i += 3) {
                const V3 rel = sub(V3{b.world[i], b.world[i + 1], b.world[i + 2]}, b.pointW);
                const V3 perp = sub(rel, scale(b.axisW, dot(rel, b.axisW)));
                r2 = std::max(r2, dot(perp, perp));
            }
            b.rMaxM = b.rot.on() ? std::sqrt(r2) : 0.0;
            double slide = 0.0;
            for (const Channel& ch : b.trans) slide += ch.maxSlope();
            b.maxSurfaceMs = slide + b.rot.maxSlope() * b.rMaxM;
            if (!std::isfinite(b.maxSurfaceMs))
                raise(FOILCFD_ERR_INVALID_ARGUMENT, "the motion of body " + b.name + " has no finite speed");
            uRef = std::max(uRef, b.maxSurfaceMs);
            continue;
        }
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
    sim->latticeRef = static_cast<float>(latticeSpeed);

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
                      + static_cast<double>(ncells) * (4 * sizeof(float) + 5 + 3 * sizeof(std::uint16_t))
                      + (sim->wallModel ? static_cast<double>(ncells) * 3 * sizeof(std::uint16_t) : 0.0)
                      + (sim->scheduledCount > 0 ? static_cast<double>(ncells) : 0.0); // previous owners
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
        if (isModel(b)) continue; // no geometry: built after the solver (buildDisk / buildLine)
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
        } else if (b.scheduled) {
            // ---- a scheduled body: the sub-box must hold every pose ----
            b.axisT = mul(sim->R, b.axisW);
            b.pointL = toLattice(sim, b.pointW);
            for (std::size_t k = 0; k < b.dirW.size(); ++k) b.dirT[k] = mul(sim->R, b.dirW[k]);
            b.refL0 = toLattice(sim, bodyRef(b));
            envelopeBox(sim, b, lat, lo, hi);
        } else {
            b.pointL = V3{0, 0, 0}; // static bodies never rotate; pivot unused
        }
        b.box = clampBox(sim, lo, hi);
        if (!b.box.valid())
            raise(FOILCFD_ERR_GEOMETRY, "body " + std::to_string(bi) + " (" + b.name
                                            + ") lies entirely outside the domain");
        b.latTris = lat;
        b.omegaBuild = std::fabs(b.omega);
        devAlloc(&b.dTris, lat.size(), "body triangles");
        devAlloc(&b.dWork, lat.size(), "body triangle scratch");
        devAlloc(&b.dSub, static_cast<std::size_t>(b.box.cells()), "body voxel box");
        cudaCheck(cudaMemcpyAsync(b.dTris, lat.data(), lat.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, sim->stream),
                  "triangle upload");
        findThinWalls(sim, bi);
        // Static bodies go into the base field once; rotors and scheduled
        // bodies wait for step 5 (they are cut again at every re-voxelization).
        if (!moves(b)) {
            voxelizeBody(sim, bi, sim->dBaseFlags, sim->dBaseOwner);
            if (b.solidCells == 0)
                raise(FOILCFD_ERR_GEOMETRY,
                      "body " + std::to_string(bi) + " (" + b.name + ") voxelized to no cells: "
                          "it lies outside the domain or is not closed (a closed part thinner "
                          "than a cell gets the cells its surface crosses)");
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
                                            + ") voxelized to no cells: it lies outside the "
                                              "domain or is not closed");
        // Re-voxelization period: the tip may travel half a cell between
        // updates, unless the caller asked for its own period.
        const double tip = std::fabs(b.omegaLat) * b.tipRadiusM / dx;
        const int every = b.revoxRequested > 0
                              ? b.revoxRequested
                              : std::max(1, static_cast<int>(std::floor(0.5 / std::max(tip, 1e-9))));
        autoEvery = autoEvery == 0 ? every : std::min(autoEvery, every);
    }
    // ---- scheduled bodies: the period in which their fastest surface point
    //      travels half a cell, then their first cut, at the pose of that
    //      first period's middle (cutTime) ----
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
        Body& b = sim->bodies[bi];
        if (!b.scheduled) continue;
        // Surface speed in cells per step; a schedule that never moves (all
        // its channels flat) needs no re-cut: the largest period stands.
        const double fastest = b.maxSurfaceMs * static_cast<double>(sim->sc.dt) / dx;
        constexpr double kNeverRecut = 1.0e9;
        const double autoN = fastest > 0.0 ? std::floor(0.5 / fastest) : kNeverRecut;
        const int every = b.revoxRequested > 0
                              ? b.revoxRequested
                              : static_cast<int>(std::clamp(autoN, 1.0, kNeverRecut));
        autoEvery = autoEvery == 0 ? every : std::min(autoEvery, every);
    }
    sim->revoxEvery = autoEvery;
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
        Body& b = sim->bodies[bi];
        if (!b.scheduled) continue;
        const SchedulePose p0 = scheduleAt(b, cutTime(sim, 0.0));
        b.angle = p0.angle;
        b.offsetL = toLatticeVector(sim, p0.offset);
        voxelizeBody(sim, bi, sim->dFlags, sim->dOwner);
        if (b.solidCells == 0)
            raise(FOILCFD_ERR_GEOMETRY, "moving body " + std::to_string(bi) + " (" + b.name
                                            + ") voxelized to no cells at its start pose: it lies outside "
                                              "the domain or is not closed");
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
    // Wall numerics measured for the library (foilcfd.h, "Resolution"): the
    // TRT odd relaxation time capped, so near tau 1/2 the odd modes a moving
    // wall writes are damped instead of left to ring, and Ladd's term with
    // the wall cell's own density, so a matched wall leaves a uniform flow
    // exactly uniform at any density, and one-cell gaps (a chassis one cell
    // above its road) kept on plain bounce-back with their wall-normal
    // momentum pinned to their walls' mean (StepParams::gapWalls), and the
    // wall model's slip moving momentum, never mass, in corners and at edges
    // (StepParams::slipMassNeutral).
    sim->solver->setWallNumerics(kOddTauMax, true, true, true);
    // The inflow's yaw as it was set before the build (0: the plain inlet).
    sim->solver->setInletYaw(static_cast<float>(sim->inflowYaw));

    // ---- motion table, moment points, wall-velocity field --------------------
    std::vector<lib::OwnerMotion> motions(lib::kLoadSlots);
    std::vector<float> refs(static_cast<std::size_t>(lib::kLoadSlots) * 3, 0.0f);
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
        const Body& b = sim->bodies[bi];
        const V3 refW = bodyRef(b);
        // A scheduled body's moment point rides its motion (its pose at t = 0).
        const V3 refL = b.scheduled ? scheduledRefLattice(sim, b, 0.0) : toLattice(sim, refW);
        for (int k = 0; k < 3; ++k) refs[bi * 3 + k] = static_cast<float>(refL[k]);
        if (b.scheduled) {
            motions[bi] = scheduledMotion(sim, b, 0.0);
            sim->moving = true;
            continue;
        }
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
    sim->hMotion = motions;
    sim->hRefs = refs; // rotor-model loads take their moments about these
    devAlloc(&sim->dMotion, motions.size(), "motion table");
    devAlloc(&sim->dRefs, refs.size(), "moment points");
    devAlloc(&sim->dLoads, static_cast<std::size_t>(lib::kLoadSlots) * lib::kLoadStride, "load accumulator");
    devAlloc(&sim->dLoadsPre, static_cast<std::size_t>(lib::kLoadSlots) * lib::kLoadStride, "load accumulator");
    cudaCheck(cudaMemcpyAsync(sim->dMotion, motions.data(), motions.size() * sizeof(lib::OwnerMotion),
                              cudaMemcpyHostToDevice, sim->stream), "motion upload");
    cudaCheck(cudaMemcpyAsync(sim->dRefs, refs.data(), refs.size() * sizeof(float),
                              cudaMemcpyHostToDevice, sim->stream), "moment point upload");
    for (auto& p : sim->dUw) {
        devAlloc(&p, ncz, "wall velocity field");
        cudaCheck(cudaMemsetAsync(p, 0, ncz * sizeof(std::uint16_t), sim->stream), "wall velocity clear");
    }
    if (sim->scheduledCount > 0) {
        // The owner bytes before each re-voxelization (the refill finds the
        // cells a body left by them) and one refill counter per body slot.
        devAlloc(&sim->dOwnerPrev, ncz, "previous owner field");
        devAlloc(&sim->dRefillCount, static_cast<std::size_t>(lib::kMaxBodies), "refill counters");
        cudaCheck(cudaMemsetAsync(sim->dRefillCount, 0, lib::kMaxBodies * sizeof(unsigned long long), sim->stream),
                  "refill counter clear");
    }
    if (sim->wallModel) {
        // The wall model: the step reads dUt, the walls' own velocity on
        // their solid cells plus the slip on the fluid wall cells (a link
        // adds the two); dUw keeps the own velocities alone as the base.
        for (auto& p : sim->dUt) {
            devAlloc(&p, ncz, "wall slip field");
            cudaCheck(cudaMemsetAsync(p, 0, ncz * sizeof(std::uint16_t), sim->stream), "wall slip clear");
        }
        wallBuild(sim, initFlags);
        sim->solver->setPrescribedWallVelocity(
            WallSlipView{sim->dUt[0], sim->dUt[1], sim->dUt[2]});
    } else if (sim->moving) {
        // Plain bounce-back (the faster kernel) unless something actually moves.
        sim->solver->setPrescribedWallVelocity(WallSlipView{sim->dUw[0], sim->dUw[1], sim->dUw[2]});
    }
    // ---- rotor models: cell lists from the initial flags, then the hook ----
    // Without a model no hook is installed, so the solver steps exactly as
    // it did before rotor models existed.
    if (sim->modelCount > 0) {
        for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
            if (sim->bodies[bi].model == kModelDisk) buildDisk(sim, bi, initFlags);
            else if (sim->bodies[bi].model == kModelLine) buildLine(sim, bi, initFlags);
        }
        sim->solver->setPostCollisionHook(&rotorModelHook, sim);
    }
    cudaCheck(cudaStreamSynchronize(sim->stream), "build");
    sim->built = true;
}

/// Cells a still body's box is grown by when asking whether a rotor's swept
/// box reaches its wall links: a link's fluid cell is one cell from the
/// body's solid, and the box already carries a cell of margin (clampBox);
/// the second cell is slack.
constexpr int kLinkReachCells = 2;

/// @brief True when box @p a grown by @p pad cells on every side overlaps
/// box @p b (both half-open, as CellBox is).
bool boxesWithin(const lib::CellBox& a, const lib::CellBox& b, int pad) {
    return a.x0 - pad < b.x1 && b.x0 < a.x1 + pad && a.y0 - pad < b.y1 && b.y0 < a.y1 + pad
        && a.z0 - pad < b.z1 && b.z0 < a.z1 + pad;
}

/// @brief Re-voxelize every rotor at its current angle and every scheduled
/// body at its pose of the middle of the coming cut period (cutTime), swap
/// the flags, and refill the cells the scheduled bodies left (Caiazzo 2008,
/// launchRefillUncovered).
void revoxelize(foilcfd_sim* sim) {
    const auto ncz = static_cast<std::size_t>(sim->dims.cellCount());
    const double tNow = simTimeAt(sim, sim->steps);
    // ---- the owners before the swap: the refill finds the cells a
    //      scheduled body left by them ----
    if (sim->scheduledCount > 0) {
        if (!sim->dOwnerPrev) raise(FOILCFD_ERR_INTERNAL, "the previous owner field was never allocated");
        cudaCheck(cudaMemcpyAsync(sim->dOwnerPrev, sim->dOwner, ncz, cudaMemcpyDeviceToDevice, sim->stream),
                  "owner snapshot");
    }
    cudaCheck(cudaMemcpyAsync(sim->dFlags, sim->dBaseFlags, ncz, cudaMemcpyDeviceToDevice, sim->stream),
              "flag copy");
    cudaCheck(cudaMemcpyAsync(sim->dOwner, sim->dBaseOwner, ncz, cudaMemcpyDeviceToDevice, sim->stream),
              "owner copy");
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
        Body& b = sim->bodies[bi];
        if (!moves(b)) continue;
        if (b.scheduled) {
            // The cells stand for the body over the coming period, so they
            // are cut at its pose of that period's middle (cutTime).
            const SchedulePose p = scheduleAt(b, cutTime(sim, tNow));
            b.angle = p.angle;
            b.offsetL = toLatticeVector(sim, p.offset);
        }
        voxelizeBody(sim, bi, sim->dFlags, sim->dOwner);
        ++b.revoxCount;
    }
    std::string err;
    if (!sim->solver->replaceFlagsOnDevice(sim->dFlags, nullptr, &err))
        raise(FOILCFD_ERR_CUDA, "moving geometry swap failed: " + err);
    // ---- refill what the scheduled bodies uncovered, on the populations the
    //      next pull reads, then the span's ghost planes of that buffer ----
    if (sim->scheduledCount > 0) {
        const DeviceLatticeView view = sim->solver->latticeView();
        for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
            const Body& b = sim->bodies[bi];
            if (!b.scheduled) continue;
            cudaCheck(lib::launchRefillUncovered(view, sim->dFlags, sim->dOwnerPrev, sim->dOwner, b.box,
                                                 static_cast<std::uint8_t>(bi + 1), scheduledMotion(sim, b, tNow),
                                                 sim->periodicZ, sim->dRefillCount + bi, sim->stream),
                      "moving body refill");
        }
        cudaCheck(launchRefreshGhostZ(view.f, sim->dims, sim->stream), "refill ghost planes");
    }
    if (sim->wallModel) wallRebuildRegion(sim); // the moving bodies' wall cells moved
    sim->slipDirty = true; // new wall cells need their velocity
    // A still body's link list stands on the flags it was read from. A rotor
    // or a scheduled body only ever turns plain fluid inside its box into its
    // own solid (launchStampOwner), and a still body's links start from fluid
    // cells within a cell of its box: the list of a body a moving box reaches
    // is searched again at its next snapshot, every other body's stands.
    for (Body& still : sim->bodies) {
        if (moves(still) || !still.linksValid) continue;
        for (const Body& r : sim->bodies) {
            if (!moves(r) || !boxesWithin(still.box, r.box, kLinkReachCells)) continue;
            still.linksValid = false;
            break;
        }
    }
}

/// How far a scheduled body may stand from the pose its cells were cut at
/// before a due re-cut is done [cells]: far below what changes a cell.
constexpr double kRecutSlackCells = 1e-6;

/// @brief Whether a due re-voxelization has anything to do: always with a
/// rotor (it turns at its own speed); with scheduled bodies only, when one of
/// them has moved off the pose its cells were cut at (its farthest point by
/// more than kRecutSlackCells).
bool recutNeeded(const foilcfd_sim* sim) {
    const double tNow = simTimeAt(sim, sim->steps);
    const double dx = sim->cfg.cell_size_m;
    for (const Body& b : sim->bodies) {
        if (b.rotor) return true;
        if (!b.scheduled) continue;
        const SchedulePose p = scheduleAt(b, cutTime(sim, tNow));
        const V3 off = toLatticeVector(sim, p.offset);
        const double moved = norm(sub(off, b.offsetL)) + std::fabs(p.angle - b.angle) * (b.rMaxM / dx);
        if (moved > kRecutSlackCells) return true;
    }
    return false;
}

/// Most steps a scheduled body's wall speed is held between two refreshes:
/// the speed of the batch's middle is used over the batch, so a sinusoid of
/// period T steps is followed to (pi kBodyMotionEvery / T)^2 / 24 of its
/// amplitude (about 1e-5 at T = 2000 steps).
constexpr std::int64_t kBodyMotionEvery = 8;

/// @brief Set every scheduled body's wall speed and moment point for the
/// batch [steps, steps + k): the schedule at the batch's middle, uploaded,
/// and the body's own solid cells refreshed in its box (launchWallVelocityBox).
void applyScheduledMotion(foilcfd_sim* sim, std::int64_t k) {
    if (sim->scheduledCount == 0) return;
    const double tMid = simTimeAt(sim, sim->steps) + 0.5 * static_cast<double>(k) * static_cast<double>(sim->sc.dt);
    std::uint64_t mask = 0;
    lib::CellBox box;
    bool any = false;
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
        const Body& b = sim->bodies[bi];
        if (!b.scheduled) continue;
        sim->hMotion[bi] = scheduledMotion(sim, b, tMid);
        const V3 ref = scheduledRefLattice(sim, b, tMid);
        for (int c = 0; c < 3; ++c) sim->hRefs[bi * 3 + static_cast<std::size_t>(c)] = static_cast<float>(ref[c]);
        mask |= (1ULL << bi);
        // ---- the union of the moving boxes: one launch refreshes them all ----
        if (!any) { box = b.box; any = true; continue; }
        box.x0 = std::min(box.x0, b.box.x0); box.x1 = std::max(box.x1, b.box.x1);
        box.y0 = std::min(box.y0, b.box.y0); box.y1 = std::max(box.y1, b.box.y1);
        box.z0 = std::min(box.z0, b.box.z0); box.z1 = std::max(box.z1, b.box.z1);
    }
    // Pageable host memory: the copies are staged before the calls return,
    // so the host tables may change again at the next batch.
    cudaCheck(cudaMemcpyAsync(sim->dMotion, sim->hMotion.data(), sim->hMotion.size() * sizeof(lib::OwnerMotion),
                              cudaMemcpyHostToDevice, sim->stream),
              "motion upload");
    cudaCheck(cudaMemcpyAsync(sim->dRefs, sim->hRefs.data(), sim->hRefs.size() * sizeof(float),
                              cudaMemcpyHostToDevice, sim->stream),
              "moment point upload");
    // The box grown by one cell: a solid cell's speed reads its fluid
    // neighbours (the wetted midpoints), which a box edge cell has outside.
    box = growBox(sim, box, 1);
    const bool ut = sim->wallModel;
    cudaCheck(lib::launchWallVelocityBox(sim->dFlags, sim->dOwner, sim->dMotion, mask, sim->slipFactor, box,
                                         sim->dims, sim->periodicZ, sim->dUw[0], sim->dUw[1], sim->dUw[2],
                                         ut ? sim->dUt[0] : nullptr, ut ? sim->dUt[1] : nullptr,
                                         ut ? sim->dUt[2] : nullptr, sim->stream),
              "moving body wall velocity");
}

/// @brief Momentum-exchange reduction of every owner on the current
/// populations into @p out (zeroed by the wrapper).
void reduceLoads(foilcfd_sim* sim, double* out) {
    // The walls' own velocity, and (wall model) the total the step used:
    // the momentum exchange then carries the modelled wall shear.
    const bool uw = sim->moving, ut = sim->wallModel;
    cudaCheck(lib::launchBodyLoads(sim->solver->latticeView(), sim->dOwner,
                                   uw ? sim->dUw[0] : nullptr, uw ? sim->dUw[1] : nullptr,
                                   uw ? sim->dUw[2] : nullptr, ut ? sim->dUt[0] : nullptr,
                                   ut ? sim->dUt[1] : nullptr, ut ? sim->dUt[2] : nullptr,
                                   sim->dRefs, sim->periodicZ, out, sim->stream),
              "load reduction");
}

/// @brief Refresh the per-owner loads if the step moved since the last read.
///
/// Near tau 1/2 a moving wall's exchange carries a period-2 component: the
/// even moments barely relax (1 - 1/tau is about -1), so one step's force
/// and the next step's swing about the mean with nearly equal and opposite
/// parts. Measured on a floor running with the flow in real air at 1 mm
/// cells: -0.195 N on even steps, +0.196 N on odd steps, 0.0004 N for the
/// pair, against 0.005 N for the same floor at rest. A single step's loads
/// are therefore not a load; every foilcfd_step ends by reducing its last
/// two steps (pairStep), and the loads are their mean. Only before any step
/// was taken (step 0) is a single reduction all there is.
void refreshLoads(foilcfd_sim* sim) {
    if (!sim->built) raise(FOILCFD_ERR_STATE, "no loads before the first step");
    if (sim->loadsStep == sim->steps) return;
    const auto n = static_cast<std::size_t>(lib::kLoadSlots) * lib::kLoadStride;
    const bool pair = sim->pairStep == sim->steps;
    if (!pair) reduceLoads(sim, sim->dLoads);
    sim->hLoads.assign(n, 0.0);
    std::vector<double> pre(pair ? n : 0, 0.0);
    cudaCheck(cudaMemcpyAsync(sim->hLoads.data(), sim->dLoads, n * sizeof(double),
                              cudaMemcpyDeviceToHost, sim->stream),
              "load readback");
    if (pair)
        cudaCheck(cudaMemcpyAsync(pre.data(), sim->dLoadsPre, n * sizeof(double),
                                  cudaMemcpyDeviceToHost, sim->stream),
                  "load readback");
    cudaCheck(cudaStreamSynchronize(sim->stream), "load reduction");
    if (pair) {
        // Forces and moments average; the link count (slot entry 6) is the
        // last step's.
        for (std::size_t i = 0; i < n; ++i)
            if (i % lib::kLoadStride != 6) sim->hLoads[i] = 0.5 * (sim->hLoads[i] + pre[i]);
    }
    // Rotor models touch no wall: their load is the reaction of the force
    // they put into the air.
    if (sim->modelCount > 0) addModelLoads(sim);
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

/// @brief Push the host motion table to the device and mark the wall
/// velocities for a refresh; arms the moving-wall path the first time
/// anything moves after a still build.
void uploadMotion(foilcfd_sim* sim) {
    cudaCheck(cudaMemcpyAsync(sim->dMotion, sim->hMotion.data(),
                              sim->hMotion.size() * sizeof(lib::OwnerMotion),
                              cudaMemcpyHostToDevice, sim->stream),
              "motion upload");
    cudaCheck(cudaStreamSynchronize(sim->stream), "motion upload");
    if (!sim->moving) {
        sim->moving = true;
        if (!sim->wallModel)
            sim->solver->setPrescribedWallVelocity(WallSlipView{sim->dUw[0], sim->dUw[1], sim->dUw[2]});
    }
    sim->slipDirty = true;
}

/// Bucket edge of the surface-load triangle grid [cells]: a link midpoint
/// sits within about a cell of its facet, so the 27 buckets around it reach
/// at least this far in every direction.
constexpr float kTriBucket = 4.0f;

/// Most buckets one body's grid may hold; a larger body gets bigger buckets.
constexpr long long kMaxTriBuckets = 1LL << 24;

/// @brief Bin a body's placed-pose lattice triangles into its bucket grid
/// (once, on the first surface-force read).
void buildTriGrid(foilcfd_sim* sim, Body& b) {
    if (b.dGridStart) return;
    const std::size_t nt = b.latTris.size() / 9;
    if (nt == 0 || nt > 0x7fffffffULL) raise(FOILCFD_ERR_GEOMETRY, "the body has no usable triangles");
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (std::size_t i = 0; i < b.latTris.size(); i += 3)
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], static_cast<double>(b.latTris[i + k]));
            hi[k] = std::max(hi[k], static_cast<double>(b.latTris[i + k]));
        }
    float bucket = kTriBucket;
    int n[3];
    for (;;) {
        long long total = 1;
        for (int k = 0; k < 3; ++k) {
            n[k] = static_cast<int>(std::ceil((hi[k] - lo[k]) / bucket)) + 3;
            total *= n[k];
        }
        if (total <= kMaxTriBuckets) break;
        bucket *= 2.0f;
    }
    lib::TriGridView& g = b.grid;
    g.bucket = bucket;
    for (int k = 0; k < 3; ++k) { g.origin[k] = static_cast<float>(lo[k] - bucket); g.n[k] = n[k]; }
    const long long nb = static_cast<long long>(n[0]) * n[1] * n[2];
    // Bucket range of each triangle's bounding box, counted then filled.
    auto range = [&](std::size_t t, int r0[3], int r1[3]) {
        for (int k = 0; k < 3; ++k) {
            float mn = 3.4e38f, mx = -3.4e38f;
            for (int v = 0; v < 3; ++v) {
                mn = std::min(mn, b.latTris[9 * t + 3 * v + k]);
                mx = std::max(mx, b.latTris[9 * t + 3 * v + k]);
            }
            r0[k] = std::clamp(static_cast<int>(std::floor((mn - g.origin[k]) / bucket)), 0, n[k] - 1);
            r1[k] = std::clamp(static_cast<int>(std::floor((mx - g.origin[k]) / bucket)), 0, n[k] - 1);
        }
    };
    std::vector<int> start(static_cast<std::size_t>(nb) + 1, 0);
    long long entries = 0;
    for (std::size_t t = 0; t < nt; ++t) {
        int r0[3], r1[3];
        range(t, r0, r1);
        for (int z = r0[2]; z <= r1[2]; ++z)
            for (int y = r0[1]; y <= r1[1]; ++y)
                for (int x = r0[0]; x <= r1[0]; ++x) {
                    ++start[static_cast<std::size_t>(x + static_cast<long long>(n[0]) * (y + static_cast<long long>(n[1]) * z)) + 1];
                    ++entries;
                }
    }
    if (entries > 0x7fffffffLL) raise(FOILCFD_ERR_GEOMETRY, "the body's triangle grid is too large");
    for (long long i = 0; i < nb; ++i) start[static_cast<std::size_t>(i) + 1] += start[static_cast<std::size_t>(i)];
    std::vector<int> fill(start.begin(), start.end() - 1);
    std::vector<int> ids(static_cast<std::size_t>(entries));
    for (std::size_t t = 0; t < nt; ++t) {
        int r0[3], r1[3];
        range(t, r0, r1);
        for (int z = r0[2]; z <= r1[2]; ++z)
            for (int y = r0[1]; y <= r1[1]; ++y)
                for (int x = r0[0]; x <= r1[0]; ++x)
                    ids[static_cast<std::size_t>(fill[static_cast<std::size_t>(x + static_cast<long long>(n[0]) * (y + static_cast<long long>(n[1]) * z))]++)] =
                        static_cast<int>(t);
    }
    devAlloc(&b.dGridStart, start.size(), "triangle grid");
    devAlloc(&b.dGridIds, std::max<std::size_t>(ids.size(), 1), "triangle grid");
    devAlloc(&b.dTriForce, nt * 3, "surface forces");
    devAlloc(&b.dTriForcePre, nt * 3, "surface forces");
    devAlloc(&b.dMiss, 2, "surface force counter");
    cudaCheck(cudaMemcpyAsync(b.dGridStart, start.data(), start.size() * sizeof(int),
                              cudaMemcpyHostToDevice, sim->stream), "triangle grid upload");
    if (!ids.empty())
        cudaCheck(cudaMemcpyAsync(b.dGridIds, ids.data(), ids.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, sim->stream), "triangle grid upload");
    cudaCheck(cudaStreamSynchronize(sim->stream), "triangle grid upload");
    g.tris = b.dTris;
    g.start = b.dGridStart;
    g.ids = b.dGridIds;
}

/// @brief Search a still body's wall links for their triangles, once per
/// geometry: the list every later snapshot of the body walks.
///
/// The search is what made a snapshot dear (body_kernels.cu, "Per-triangle
/// surface forces"): on the host application's propeller stand, eleven
/// parts of 15,764 triangles under 10 mm cells, two snapshots of every part
/// took 40 to 50 ms of each foilcfd_step call beside 0.09 ms a step. Which
/// triangle a link loads depends on the flags and the placed triangles
/// alone, so it is found here once, with the snapshot's own arithmetic, and
/// kept until a rotor's re-voxelization reaches the body (revoxelize).
/// Synchronizes twice (the count, then the counters): once per geometry.
void buildSurfaceLinks(foilcfd_sim* sim, std::size_t bi) {
    Body& b = sim->bodies[bi];
    if (b.linksValid) return;
    if (moves(b)) raise(FOILCFD_ERR_INTERNAL, "a moving body keeps no link list");
    if (!b.dLinkCounters) devAlloc(&b.dLinkCounters, 2, "surface link counters");
    const auto owner = static_cast<std::uint8_t>(bi + 1);
    // ---- how many links: the list is sized before it is filled ----
    cudaCheck(lib::launchCountSurfaceLinks(sim->solver->latticeView(), sim->dOwner, sim->periodicZ, owner,
                                           b.dLinkCounters, sim->stream),
              "surface link count");
    unsigned long long counted = 0;
    cudaCheck(cudaMemcpyAsync(&counted, b.dLinkCounters, sizeof counted, cudaMemcpyDeviceToHost, sim->stream),
              "surface link count");
    cudaCheck(cudaStreamSynchronize(sim->stream), "surface link count");
    // 18 links a cell at most; a count past that is not a count.
    if (counted > 18ULL * static_cast<unsigned long long>(sim->dims.cellCount()))
        raise(FOILCFD_ERR_INTERNAL, "the surface link count is out of range");
    const auto n = static_cast<long long>(counted);
    b.linkCount = 0;
    b.linkMiss = 0;
    if (n > b.linkCap) {
        // Room to spare, so a list a rotor keeps changing by a few links is
        // not allocated again at every search.
        cudaFree(b.dLinks);
        b.dLinks = nullptr;
        b.linkCap = 0;
        const long long cap = n + n / 4 + 64;
        devAlloc(&b.dLinks, static_cast<std::size_t>(cap), "surface link list");
        b.linkCap = cap;
    }
    if (n > 0) {
        // ---- the search, with the map a snapshot of a still body uses: no
        //      rotation, the pivot the body was built with ----
        lib::RigidMap back;
        for (int k = 0; k < 3; ++k) back.pivot[k] = static_cast<float>(b.pointL[k]);
        cudaCheck(lib::launchMapSurfaceLinks(sim->solver->latticeView(), sim->dOwner, sim->periodicZ, owner,
                                             back, b.grid, b.dLinks, b.linkCap, b.dLinkCounters, sim->stream),
                  "surface link search");
        unsigned long long got[2] = {0, 0};
        cudaCheck(cudaMemcpyAsync(got, b.dLinkCounters, sizeof got, cudaMemcpyDeviceToHost, sim->stream),
                  "surface link search");
        cudaCheck(cudaStreamSynchronize(sim->stream), "surface link search");
        // Both passes read the same flags: a different count is a fault here.
        if (got[0] != counted)
            raise(FOILCFD_ERR_INTERNAL, "the surface link list changed size while it was filled");
        b.linkMiss = got[1];
    }
    b.linkCount = n;
    b.linksValid = true;
}

/// @brief One surface-force snapshot of body @p bi on the current
/// populations into @p out (zeroed by the wrapper), links taken back to the
/// placed pose by the body's current angle. A still body walks its link
/// list (buildSurfaceLinks) and leaves @p miss alone: its count of links
/// without a triangle is the list's (Body::linkMiss).
void surfaceSnapshot(foilcfd_sim* sim, std::size_t bi, float* out, unsigned long long* miss) {
    Body& b = sim->bodies[bi];
    if (!moves(b)) {
        buildSurfaceLinks(sim, bi);
        const bool uwS = sim->moving, utS = sim->wallModel;
        cudaCheck(lib::launchLinkForces(sim->solver->latticeView(),
                                        uwS ? sim->dUw[0] : nullptr, uwS ? sim->dUw[1] : nullptr,
                                        uwS ? sim->dUw[2] : nullptr, utS ? sim->dUt[0] : nullptr,
                                        utS ? sim->dUt[1] : nullptr, utS ? sim->dUt[2] : nullptr,
                                        sim->periodicZ, b.dLinks, b.linkCount, out,
                                        static_cast<std::int64_t>(b.world.size() / 9), sim->stream),
                  "surface forces");
        return;
    }
    lib::RigidMap back;
    if (moves(b) && b.angle != 0.0) {
        const M3 r = axisAngle(b.axisT, -b.angle);
        for (int i = 0; i < 9; ++i) back.r[i] = static_cast<float>(r[i]);
    }
    // A scheduled body's links belong to the cells cut at (angle, offsetL):
    // back to the placed pose is v0 = p + R(-angle) (v - p - d), i.e. the
    // pivot p + d and a shift of d (RigidMap: v' = pivot + R (v - pivot) - shift).
    const V3 slide = b.scheduled ? b.offsetL : V3{0, 0, 0};
    for (int k = 0; k < 3; ++k) {
        back.pivot[k] = static_cast<float>(b.pointL[k] + slide[k]);
        back.shift[k] = static_cast<float>(slide[k]);
    }
    const bool uw = sim->moving, ut = sim->wallModel;
    cudaCheck(lib::launchSurfaceForces(sim->solver->latticeView(), sim->dOwner,
                                       uw ? sim->dUw[0] : nullptr, uw ? sim->dUw[1] : nullptr,
                                       uw ? sim->dUw[2] : nullptr, ut ? sim->dUt[0] : nullptr,
                                       ut ? sim->dUt[1] : nullptr, ut ? sim->dUt[2] : nullptr,
                                       sim->periodicZ, static_cast<std::uint8_t>(bi + 1), back, b.grid,
                                       out, static_cast<std::int64_t>(b.world.size() / 9), miss,
                                       sim->stream),
              "surface forces");
}

/// @brief The end-of-call pair, first half: loads and armed surface forces
/// on the populations of the step before the call's last.
void measurePre(foilcfd_sim* sim) {
    reduceLoads(sim, sim->dLoadsPre);
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi)
        if (sim->bodies[bi].surfaceArmed)
            surfaceSnapshot(sim, bi, sim->bodies[bi].dTriForcePre, sim->bodies[bi].dMiss);
}

/// @brief The end-of-call pair, second half, after the last step.
void measurePost(foilcfd_sim* sim) {
    reduceLoads(sim, sim->dLoads);
    for (std::size_t bi = 0; bi < sim->bodies.size(); ++bi) {
        Body& b = sim->bodies[bi];
        if (!b.surfaceArmed) continue;
        surfaceSnapshot(sim, bi, b.dTriForce, b.dMiss + 1);
        b.surfaceStep = sim->steps;
    }
    sim->pairStep = sim->steps;
}

/// @brief Common checks of a rotor model's placement; fills the body's axis,
/// point and speed. Raises on anything out of range.
void modelPlacement(Body& b, const double axis[3], const double point[3], double omega,
                    const char* what) {
    if (!finite3(axis) || !finite3(point) || !std::isfinite(omega))
        raise(FOILCFD_ERR_INVALID_ARGUMENT, std::string(what) + " axis, point and omega must be finite");
    const V3 a = v3(axis);
    const double n = norm(a);
    if (!(n > 0.0)) raise(FOILCFD_ERR_INVALID_ARGUMENT, std::string(what) + " axis is zero");
    if (!(std::fabs(omega) > 0.0))
        raise(FOILCFD_ERR_INVALID_ARGUMENT, std::string(what) + " omega must not be zero (its sign is the spin)");
    if (std::fabs(omega) > 1.0e6 * 2.0 * kPiD / 60.0)
        raise(FOILCFD_ERR_INVALID_ARGUMENT, std::string(what) + " omega is past 1e6 rpm");
    b.axisW = scale(a, 1.0 / n);
    b.pointW = v3(point);
    b.omega = omega;
}

/// @brief Append a model body (no geometry) and return its index.
std::int32_t pushModel(foilcfd_sim* sim, Body&& b) {
    if (sim->bodies.size() >= static_cast<std::size_t>(lib::kMaxBodies))
        raise(FOILCFD_ERR_INVALID_ARGUMENT,
              "a simulation takes at most " + std::to_string(lib::kMaxBodies) + " bodies");
    sim->bodies.push_back(std::move(b));
    ++sim->modelCount;
    return static_cast<std::int32_t>(sim->bodies.size() - 1);
}

/// @brief Format a number for an error sentence.
std::string fmtNum(double v) {
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.10g", v);
    return buf;
}

} // namespace

// ===========================================================================
// Exported functions.
// ===========================================================================
extern "C" {

FOILCFD_API std::uint32_t foilcfd_abi_version(void) { return FOILCFD_ABI_VERSION; }

// ---------------------------------------------------------------------------
// Version and build stamp. FOILCFD_BUILD_* come from foilcfd_build_info.h,
// written at build time by cmake/foilcfd_build_info.cmake, which holds every
// value to a plain token (no quote, no backslash), so the strings below are
// valid JSON without escaping. Built once, on first use (thread-safe static
// initialisation), and kept for the life of the process.
// ---------------------------------------------------------------------------

namespace {
/// The library's own version, apart from the ABI number.
constexpr const char* kLibraryVersion = "1.0";
} // namespace

FOILCFD_API const char* foilcfd_version_string(void) {
    static const std::string text = [] {
        // ---- the short commit is enough for a person; the full one is in
        //      foilcfd_build_info() for the records
        const std::string commit = FOILCFD_BUILD_COMMIT;
        const std::string shortCommit = commit == "unknown" ? commit : commit.substr(0, 12);
        return std::string("foilcfd ") + kLibraryVersion + " (abi " + std::to_string(FOILCFD_ABI_VERSION)
             + ", commit " + shortCommit + (FOILCFD_BUILD_DIRTY ? "+dirty" : "") + ")";
    }();
    return text.c_str();
}

FOILCFD_API const char* foilcfd_build_info(void) {
    static const std::string text = std::string("{\"foilcfd_build\":1,\"version\":\"") + kLibraryVersion
        + "\",\"abi\":" + std::to_string(FOILCFD_ABI_VERSION)
        + ",\"commit\":\"" + FOILCFD_BUILD_COMMIT
        + "\",\"dirty\":" + (FOILCFD_BUILD_DIRTY ? "true" : "false")
        + ",\"cuda\":\"" + FOILCFD_BUILD_CUDA
        + "\",\"cuda_archs\":\"" + FOILCFD_BUILD_CUDA_ARCHS + "\"}";
    return text.c_str();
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
    config->wall_treatment = FOILCFD_WALLS_MODELLED;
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
        if (c.wall_treatment != FOILCFD_WALLS_MODELLED && c.wall_treatment != FOILCFD_WALLS_BOUNCE_BACK)
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "wall_treatment must be FOILCFD_WALLS_MODELLED or FOILCFD_WALLS_BOUNCE_BACK");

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
        sim->wallModel = (c.wall_treatment == FOILCFD_WALLS_MODELLED);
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
        if (velocity_ms && !finite3(velocity_ms))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "ground velocity must be 3 finite numbers");
        if (sim->built) {
            // After the build only the speed may change (the ground layer is
            // part of the grid): tangential, and within the reference speed.
            if ((enabled != 0) != sim->groundOn)
                raise(FOILCFD_ERR_STATE, "the ground cannot be switched on or off after the first step");
            if (!sim->groundOn) return;
            V3 t = mul(sim->R, velocity_ms ? v3(velocity_ms) : V3{0, 0, 0});
            const double n = norm(t);
            if (std::fabs(t[1]) > 1e-6 * std::max(n, 1e-12) + 1e-12)
                raise(FOILCFD_ERR_INVALID_ARGUMENT, "the ground velocity must lie in the ground plane (no vertical part)");
            t[1] = 0.0;
            // The ground turns with a yawed inflow (yawed()).
            t = yawed(sim, t);
            if (n > sim->uRef * (1.0 + 1e-9))
                raise(FOILCFD_ERR_INVALID_ARGUMENT,
                      "the ground speed passes the reference speed the time step was built for");
            lib::OwnerMotion& m = sim->hMotion[lib::kMaxBodies];
            for (int k = 0; k < 3; ++k) m.vel[k] = sim->sc.velocityToLattice(static_cast<float>(t[k]));
            sim->groundW = velocity_ms ? v3(velocity_ms) : V3{0, 0, 0};
            uploadMotion(sim);
            return;
        }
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
        if (isModel(b))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "body " + std::to_string(body)
                                                    + " is a rotor model: its axis and speed were given when it was added");
        if (b.scheduled)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "body " + std::to_string(body)
                                                    + " already follows a prescribed motion (foilcfd_set_body_motion); "
                                                      "a body is a rotor or scheduled, not both");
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
            // The call's last step is measured on both sides (refreshLoads);
            // a re-voxelization or wall-model update due right before it
            // waits one step, so both halves of the pair see one geometry
            // and one slip field.
            const bool last = remaining == 1;
            if (hasRotors && sim->sinceRevox >= sim->revoxEvery && !last) {
                // A schedule that holds still (a sweep's hold, a table's flat
                // end, the wait before start_s) and no rotor: the cells are
                // already where the schedule says, so the cut is skipped.
                if (recutNeeded(sim)) revoxelize(sim);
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
                if (sim->wallModel) {
                    // The solid cells take the walls' new own velocity and
                    // the fluid cells lose their old slip (dUw holds zero
                    // there); the update below puts the slip back on the
                    // listed cells at once.
                    for (int c = 0; c < 3; ++c)
                        cudaCheck(cudaMemcpyAsync(sim->dUt[c], sim->dUw[c],
                                                  static_cast<std::size_t>(sim->dims.cellCount())
                                                      * sizeof(std::uint16_t),
                                                  cudaMemcpyDeviceToDevice, sim->stream),
                                  "wall slip reset");
                    sim->sinceWallModel = kWallModelEvery;
                }
                sim->slipFactor = f;
                sim->slipDirty = false;
            }
            // The wall model refreshes u_tau and the slip on its cadence, on
            // the populations the last batch left.
            if (sim->wallModel && sim->sinceWallModel >= kWallModelEvery && !last) wallUpdate(sim);
            // Batch length: short while ramping (the wall speed tracks the
            // ramp), never past the next rotor update, bounded for watchdog
            // cadence.
            std::int64_t k = std::min<std::int64_t>(remaining, 4096);
            if (sim->moving && sim->steps < rampEnd(sim)) k = std::min<std::int64_t>(k, 8);
            if (hasRotors) k = std::min<std::int64_t>(k, sim->revoxEvery - sim->sinceRevox);
            if (sim->wallModel) k = std::min<std::int64_t>(k, kWallModelEvery - sim->sinceWallModel);
            // A scheduled body's wall speed is held over a batch: keep it short.
            if (sim->scheduledCount > 0) k = std::min<std::int64_t>(k, kBodyMotionEvery);
            if (remaining > 1) k = std::min<std::int64_t>(k, remaining - 1); // the last runs alone
            k = std::max<std::int64_t>(k, 1);
            // The schedule's speed and moment point at this batch's middle
            // (after any full wall-velocity refresh above, which it refines).
            applyScheduledMotion(sim, k);
            if (last) measurePre(sim);
            cudaCheck(sim->solver->stepN(static_cast<int>(k)), "solver step");
            if (hasRotors) {
                const double turned = rampSum(sim, sim->steps, k);
                for (Body& b : sim->bodies)
                    if (b.rotor) b.angle += b.omegaLat * turned;
            }
            sim->steps += k;
            sim->sinceRevox += k;
            sim->sinceWallModel += k;
            remaining -= k;
            done += k;
            if (last) measurePost(sim);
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
        // Two layouts are served: this header's, and ABI 2's, which ends
        // where the ABI 3 fields begin. Only the caller's own bytes are
        // written.
        constexpr std::uint32_t kInfoSizeAbi2 =
            static_cast<std::uint32_t>(offsetof(foilcfd_info, rotor_model_cells));
        const std::uint32_t size = out->struct_size;
        if (size != sizeof(foilcfd_info) && size != kInfoSizeAbi2)
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "info.struct_size is " + std::to_string(size) + "; this library serves "
                      + std::to_string(sizeof(foilcfd_info)) + " (ABI 3) or "
                      + std::to_string(kInfoSizeAbi2) + " (ABI 2)");
        const bool abi3 = size == sizeof(foilcfd_info);
        std::memset(out, 0, size);
        out->struct_size = size;
        if (abi3) {
            // Rotor models: their count is known before the build, their
            // cells after it.
            out->rotor_models = sim->modelCount;
            long long cells = 0;
            for (const Body& b : sim->bodies) cells += b.modelCellCount;
            out->rotor_model_cells = cells;
        }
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
        out->wall_treatment = sim->wallModel ? FOILCFD_WALLS_MODELLED : FOILCFD_WALLS_BOUNCE_BACK;
        if (sim->wallModel && sim->wm.dStats) {
            out->wall_model_cells = sim->wm.count;
            WallModelDeviceStats st{};
            cudaCheck(cudaMemcpyAsync(&st, sim->wm.dStats, sizeof(st), cudaMemcpyDeviceToHost, sim->stream),
                      "wall model stats");
            cudaCheck(cudaStreamSynchronize(sim->stream), "wall model stats");
            out->wall_model_active = st.activeCells;
            if (st.activeCells > 0) {
                float maxY = 0.0f;
                std::memcpy(&maxY, &st.maxYplusBits, sizeof(maxY));
                out->wall_yplus_mean = st.sumYplus / static_cast<double>(st.activeCells);
                out->wall_yplus_max = maxY;
            }
        }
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
        out->is_rotor = (b.rotor || isModel(b)) ? 1 : 0;
        out->box[0] = b.box.x0; out->box[1] = b.box.y0; out->box[2] = b.box.z0;
        out->box[3] = b.box.x1; out->box[4] = b.box.y1; out->box[5] = b.box.z1;
        out->tip_radius_m = b.tipRadiusM;
        // ABI 3: which voxel rule built the body (foilcfd.h, "Geometry").
        out->surface_cells = b.surfaceCells;
        out->thin_triangles = static_cast<std::int32_t>(b.thinCount);
        out->voxel_rule = b.thinCount > 0 ? FOILCFD_VOXEL_INSIDE_SURFACE : FOILCFD_VOXEL_INSIDE;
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
        // A scheduled body's moment point rides its motion: report where it is now.
        const V3 ref = (b.scheduled && sim->built) ? scheduledRefWorld(b, simTimeAt(sim, sim->steps)) : bodyRef(b);
        slotLoads(sim, body, ref, out);
    });
}

FOILCFD_API foilcfd_status foilcfd_get_rotor_loads(foilcfd_sim* sim, std::int32_t body,
                                                   foilcfd_rotor_loads* out) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        std::memset(out, 0, sizeof(*out));
        const Body& b = bodyAt(sim, body);
        if (!b.rotor && !isModel(b))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "body " + std::to_string(body) + " is not a rotor");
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
        out->revoxelize_every = isModel(b) ? 0 : sim->revoxEvery; // a model is never voxelized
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

FOILCFD_API foilcfd_status foilcfd_set_inflow_speed(foilcfd_sim* sim, double speed_ms) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (!std::isfinite(speed_ms) || speed_ms < 0.0)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "the inflow speed must be a number of 0 or more");
        if (!sim->built) {
            // Before the build the speed rescales the configured inflow.
            const V3 u = v3(sim->cfg.inflow_ms);
            const double n = norm(u);
            if (!(n > 0.0)) {
                if (speed_ms > 0.0)
                    raise(FOILCFD_ERR_INVALID_ARGUMENT,
                          "the configured inflow is zero, so it has no direction to set a speed along");
                return;
            }
            for (int k = 0; k < 3; ++k) sim->cfg.inflow_ms[k] = u[k] * speed_ms / n;
            return;
        }
        if (speed_ms > sim->uRef * (1.0 + 1e-9))
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "the inflow speed " + std::to_string(speed_ms) + " m/s passes the reference speed "
                      + std::to_string(sim->uRef) + " m/s the time step was built for");
        const float uLat = sim->sc.velocityToLattice(static_cast<float>(speed_ms));
        sim->solver->setInletSpeed(uLat);
        sim->sc.u_lat = uLat;
    });
}

FOILCFD_API foilcfd_status foilcfd_set_inflow_yaw(foilcfd_sim* sim, double yaw_rad) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        // The bound keeps the inlet an inlet and the outlet an outlet: past it
        // the cross flow would reach the outlet face sideways (foilcfd.h).
        const double lim = FOILCFD_MAX_INFLOW_YAW_DEG * 3.14159265358979323846 / 180.0;
        if (!std::isfinite(yaw_rad) || std::fabs(yaw_rad) > lim * (1.0 + 1e-12))
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "the inflow yaw must be a number within +-" + std::to_string(FOILCFD_MAX_INFLOW_YAW_DEG)
                      + " degrees");
        if (!sim->built) {
            // Before the build the yaw is kept; the build checks the side
            // walls and starts the inlet and the ground at it.
            sim->inflowYaw = yaw_rad;
            return;
        }
        if (yaw_rad != 0.0 && !sim->periodicZ)
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "a yawed inflow crosses the side walls: build with periodic side walls");
        sim->inflowYaw = yaw_rad;
        sim->solver->setInletYaw(static_cast<float>(yaw_rad));
        // The moving ground turns with the inflow: its built (unturned)
        // velocity, turned by the new yaw, back into the motion table.
        if (sim->groundOn) {
            V3 t = mul(sim->R, sim->groundW);
            t[1] = 0.0;
            t = yawed(sim, t);
            lib::OwnerMotion& m = sim->hMotion[lib::kMaxBodies];
            for (int k = 0; k < 3; ++k) m.vel[k] = sim->sc.velocityToLattice(static_cast<float>(t[k]));
            uploadMotion(sim);
        }
    });
}

FOILCFD_API foilcfd_status foilcfd_set_rotor_speed(foilcfd_sim* sim, std::int32_t body, double omega_rads) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        Body& b = bodyAt(sim, body);
        if (b.model == kModelDisk)
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "body " + std::to_string(body) + " is an actuator disk: its loading is one operating "
                  "point, so its speed cannot change");
        if (!b.rotor && !isModel(b))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "body " + std::to_string(body) + " is not a rotor");
        if (!std::isfinite(omega_rads)) raise(FOILCFD_ERR_INVALID_ARGUMENT, "omega must be a finite number");
        if (!sim->built) {
            b.omega = omega_rads; // before the build this is the build speed
            return;
        }
        if (std::fabs(omega_rads) > b.omegaBuild * (1.0 + 1e-9))
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "omega " + std::to_string(omega_rads) + " rad/s passes the " + std::to_string(b.omegaBuild)
                      + " rad/s this rotor was built for (give the top speed to foilcfd_set_rotor)");
        b.omega = omega_rads;
        b.omegaLat = sim->sc.angularVelocityToLattice(omega_rads);
        // An actuator line has no wall to move: the hook reads omegaLat at
        // the next step.
        if (isModel(b)) return;
        lib::OwnerMotion& m = sim->hMotion[static_cast<std::size_t>(body)];
        for (int k = 0; k < 3; ++k) m.omega[k] = static_cast<float>(b.axisT[k] * b.omegaLat);
        uploadMotion(sim);
    });
}

FOILCFD_API foilcfd_status foilcfd_get_triangles(foilcfd_sim* sim, std::int32_t body, float* out,
                                                 size_t out_count) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        const Body& b = bodyAt(sim, body);
        if (isModel(b))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "body " + std::to_string(body)
                                                    + " is a rotor model and has no triangles");
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        if (out_count < b.world.size())
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "out holds " + std::to_string(out_count) + " floats, "
                                                    + std::to_string(b.world.size()) + " are needed");
        std::memcpy(out, b.world.data(), b.world.size() * sizeof(float));
    });
}

FOILCFD_API foilcfd_status foilcfd_get_surface_forces(foilcfd_sim* sim, std::int32_t body, double* out,
                                                      size_t out_count, std::int64_t* unmapped_links) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (unmapped_links) *unmapped_links = 0;
        Body& b = bodyAt(sim, body);
        if (isModel(b))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "body " + std::to_string(body)
                                                    + " is a rotor model and has no surface");
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        if (!sim->built) raise(FOILCFD_ERR_STATE, "no surface forces before the first step");
        const std::size_t nt = b.world.size() / 9;
        if (out_count < nt * 3)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "out holds " + std::to_string(out_count) + " doubles, "
                                                    + std::to_string(nt * 3) + " are needed");
        buildTriGrid(sim, b);
        // Armed from the first call on: every foilcfd_step then ends with a
        // snapshot before and after its last step (see refreshLoads for why
        // one step is not a load). The first call has only the present.
        const auto bi = static_cast<std::size_t>(body);
        const bool pair = b.surfaceArmed && b.surfaceStep == sim->steps;
        b.surfaceArmed = true;
        if (!pair) surfaceSnapshot(sim, bi, b.dTriForce, b.dMiss + 1);
        std::vector<float> h(nt * 3), hp(pair ? nt * 3 : 0);
        unsigned long long miss[2] = {0, 0};
        cudaCheck(cudaMemcpyAsync(h.data(), b.dTriForce, h.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                  sim->stream), "surface force readback");
        if (pair)
            cudaCheck(cudaMemcpyAsync(hp.data(), b.dTriForcePre, hp.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, sim->stream), "surface force readback");
        // A rotor's snapshots count their unmapped links on the device; a
        // still body's count is its link list's.
        if (b.rotor)
            cudaCheck(cudaMemcpyAsync(miss, b.dMiss, sizeof(miss), cudaMemcpyDeviceToHost, sim->stream),
                      "surface force readback");
        cudaCheck(cudaStreamSynchronize(sim->stream), "surface forces");
        if (pair)
            for (std::size_t i = 0; i < h.size(); ++i) h[i] = 0.5f * (h[i] + hp[i]);
        const double rho = sim->cfg.air_density_kgm3;
        for (std::size_t t = 0; t < nt; ++t) {
            V3 F{};
            for (int k = 0; k < 3; ++k) F[k] = sim->sc.forceToPhysical(h[3 * t + k], rho);
            const V3 Fw = mulT(sim->R, F);
            for (int k = 0; k < 3; ++k) out[3 * t + k] = Fw[k];
        }
        if (unmapped_links)
            *unmapped_links = static_cast<std::int64_t>(!b.rotor ? b.linkMiss
                                                        : pair   ? std::max(miss[0], miss[1])
                                                                 : miss[1]);
    });
}

// ---------------------------------------------------------------------------
// Rotor models (ABI 3). Every input is checked here, so a bad table never
// reaches the build: the first bad row is named.
// ---------------------------------------------------------------------------

FOILCFD_API foilcfd_status foilcfd_add_actuator_disk(foilcfd_sim* sim, const foilcfd_actuator_disk* disk,
                                                     std::int32_t* out_body) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        requireUnbuilt(sim, "adding an actuator disk");
        if (!disk) raise(FOILCFD_ERR_INVALID_ARGUMENT, "disk is NULL");
        if (disk->struct_size != sizeof(foilcfd_actuator_disk))
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "disk.struct_size is " + std::to_string(disk->struct_size) + ", this library expects "
                      + std::to_string(sizeof(foilcfd_actuator_disk)));
        Body b;
        b.name = "actuator disk";
        b.model = kModelDisk;
        modelPlacement(b, disk->axis, disk->point_m, disk->omega_rads, "actuator disk");
        // ---- radii and thickness ----
        const double hub = disk->hub_radius_m, tip = disk->tip_radius_m;
        if (!std::isfinite(hub) || !std::isfinite(tip) || hub < 0.0 || !(tip > hub) || tip > 1.0e3)
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "actuator disk radii must satisfy 0 <= hub_radius_m < tip_radius_m <= 1000");
        const double thick = disk->thickness_cells == 0.0 ? 2.0 : disk->thickness_cells;
        if (!std::isfinite(thick) || thick < 1.0 || thick > 8.0)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "actuator disk thickness_cells must be 0 (2) or 1 to 8");
        // ---- the radial table ----
        if (!disk->radial || disk->radial_rows < 1 || disk->radial_rows > 10000)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "actuator disk radial needs 1 to 10000 rows");
        b.radial.assign(disk->radial, disk->radial + 3 * static_cast<std::size_t>(disk->radial_rows));
        for (std::int32_t i = 0; i < disk->radial_rows; ++i) {
            const double r = b.radial[3 * static_cast<std::size_t>(i)];
            const double dT = b.radial[3 * static_cast<std::size_t>(i) + 1];
            const double dQ = b.radial[3 * static_cast<std::size_t>(i) + 2];
            const std::string row = "actuator disk radial[" + std::to_string(i) + "]";
            if (!std::isfinite(r) || !std::isfinite(dT) || !std::isfinite(dQ))
                raise(FOILCFD_ERR_INVALID_ARGUMENT, row + " holds a non-finite number");
            if (r < hub || r > tip)
                raise(FOILCFD_ERR_INVALID_ARGUMENT,
                      row + ": r_m " + fmtNum(r) + " is outside the hub and tip radii");
            if (i > 0 && !(r > b.radial[3 * static_cast<std::size_t>(i - 1)]))
                raise(FOILCFD_ERR_INVALID_ARGUMENT, row + ": r_m must strictly increase");
            if (std::fabs(dT) > 1.0e7 || std::fabs(dQ) > 1.0e7)
                raise(FOILCFD_ERR_INVALID_ARGUMENT, row + ": dT_dr and dQ_dr must be within +-1e7");
        }
        b.hubM = hub;
        b.tipM = tip;
        b.thickCells = thick;
        const std::int32_t idx = pushModel(sim, std::move(b));
        if (out_body) *out_body = idx;
    });
}

FOILCFD_API foilcfd_status foilcfd_add_actuator_line(foilcfd_sim* sim, const foilcfd_actuator_line* line,
                                                     std::int32_t* out_body) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        requireUnbuilt(sim, "adding an actuator line");
        if (!line) raise(FOILCFD_ERR_INVALID_ARGUMENT, "line is NULL");
        if (line->struct_size != sizeof(foilcfd_actuator_line))
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "line.struct_size is " + std::to_string(line->struct_size) + ", this library expects "
                      + std::to_string(sizeof(foilcfd_actuator_line)));
        Body b;
        b.name = "actuator line";
        b.model = kModelLine;
        modelPlacement(b, line->axis, line->point_m, line->omega_rads, "actuator line");
        b.spin = line->omega_rads < 0.0 ? -1.0 : 1.0;
        // ---- blades and options ----
        if (line->blades < 1 || line->blades > 16)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "actuator line blades must be 1 to 16");
        const double eps = line->epsilon_cells == 0.0 ? 2.0 : line->epsilon_cells;
        if (!std::isfinite(eps) || eps < 1.0 || eps > 8.0)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "actuator line epsilon_cells must be 0 (2) or 1 to 8");
        const int every = line->update_every == 0 ? 1 : line->update_every;
        if (every < 1 || every > 1000)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "actuator line update_every must be 0 (1) or 1 to 1000");
        if (line->points_per_blade != 0 && (line->points_per_blade < 2 || line->points_per_blade > 512))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "actuator line points_per_blade must be 0 (automatic) or 2 to 512");
        // ---- sections ----
        if (!line->sections || line->section_rows < 2 || line->section_rows > 1000)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "actuator line sections need 2 to 1000 rows");
        b.sections.assign(line->sections, line->sections + 3 * static_cast<std::size_t>(line->section_rows));
        for (std::int32_t i = 0; i < line->section_rows; ++i) {
            const double r = b.sections[3 * static_cast<std::size_t>(i)];
            const double chord = b.sections[3 * static_cast<std::size_t>(i) + 1];
            const double twist = b.sections[3 * static_cast<std::size_t>(i) + 2];
            const std::string row = "actuator line sections[" + std::to_string(i) + "]";
            if (!std::isfinite(r) || !std::isfinite(chord) || !std::isfinite(twist))
                raise(FOILCFD_ERR_INVALID_ARGUMENT, row + " holds a non-finite number");
            if (r < 0.0 || r > 1.0e3) raise(FOILCFD_ERR_INVALID_ARGUMENT, row + ": r_m must be 0 to 1000");
            if (i > 0 && !(r > b.sections[3 * static_cast<std::size_t>(i - 1)]))
                raise(FOILCFD_ERR_INVALID_ARGUMENT, row + ": r_m must strictly increase");
            if (!(chord > 0.0) || chord > 100.0)
                raise(FOILCFD_ERR_INVALID_ARGUMENT, row + ": chord_m must be above 0 and at most 100");
            if (twist < -90.0 || twist > 90.0)
                raise(FOILCFD_ERR_INVALID_ARGUMENT, row + ": twist_deg must be -90 to 90");
        }
        // ---- polars ----
        if (!line->polars || (line->polar_count != 1 && line->polar_count != line->section_rows))
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "actuator line needs 1 polar, or one per section row (" + std::to_string(line->section_rows) + ")");
        b.polars.assign(line->polars, line->polars + line->polar_count);
        for (std::int32_t i = 0; i < line->polar_count; ++i) {
            const foilcfd_polar& p = b.polars[static_cast<std::size_t>(i)];
            const std::string which = "actuator line polar[" + std::to_string(i) + "]";
            const double v[6] = {p.cl_alpha_per_rad, p.alpha0_deg, p.cd0, p.k, p.alpha_stall_deg, p.cl_max};
            for (double x : v)
                if (!std::isfinite(x)) raise(FOILCFD_ERR_INVALID_ARGUMENT, which + " holds a non-finite number");
            if (!(p.cl_alpha_per_rad > 0.0) || p.cl_alpha_per_rad > 20.0)
                raise(FOILCFD_ERR_INVALID_ARGUMENT, which + ": cl_alpha_per_rad must be above 0 and at most 20");
            if (p.alpha0_deg < -30.0 || p.alpha0_deg > 30.0)
                raise(FOILCFD_ERR_INVALID_ARGUMENT, which + ": alpha0_deg must be -30 to 30");
            if (p.cd0 < 0.0 || p.cd0 > 2.0) raise(FOILCFD_ERR_INVALID_ARGUMENT, which + ": cd0 must be 0 to 2");
            if (p.k < 0.0 || p.k > 10.0) raise(FOILCFD_ERR_INVALID_ARGUMENT, which + ": k must be 0 to 10");
            if (!(p.alpha_stall_deg > p.alpha0_deg) || p.alpha_stall_deg > 60.0
                || p.alpha_stall_deg - p.alpha0_deg > 80.0)
                raise(FOILCFD_ERR_INVALID_ARGUMENT,
                      which + ": alpha_stall_deg must be above alpha0_deg, at most 60, and within 80 of alpha0_deg");
            if (!(p.cl_max > 0.0) || p.cl_max > 5.0)
                raise(FOILCFD_ERR_INVALID_ARGUMENT, which + ": cl_max must be above 0 and at most 5");
        }
        b.blades = line->blades;
        b.epsCells = eps;
        b.tipCorrection = line->tip_correction != 0;
        b.updateEvery = every;
        b.pointsPerBlade = line->points_per_blade;
        b.hubM = b.sections[0];
        b.tipM = b.sections[3 * (static_cast<std::size_t>(line->section_rows) - 1)];
        const std::int32_t idx = pushModel(sim, std::move(b));
        if (out_body) *out_body = idx;
    });
}

FOILCFD_API foilcfd_status foilcfd_read_field_blocks(foilcfd_sim* sim, foilcfd_field field, std::int32_t block,
                                                     float* out, size_t out_count, std::int32_t out_dims[3]) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (!sim->built) raise(FOILCFD_ERR_STATE, "no field before the first step");
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        if (field != FOILCFD_FIELD_VELOCITY && field != FOILCFD_FIELD_PRESSURE)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "block means are for FOILCFD_FIELD_VELOCITY and FOILCFD_FIELD_PRESSURE");
        const int smallest = std::min({sim->dims.nx, sim->dims.ny, sim->dims.nz});
        if (block < 1 || block > 64 || block > smallest)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "block must be 1 to 64 and at most the smallest grid dimension");
        // ---- the block grid -----------------------------------------------------
        const GridDims od{sim->dims.nx / block, sim->dims.ny / block, sim->dims.nz / block};
        const auto n = static_cast<std::size_t>(od.cellCount());
        const std::size_t comps = field == FOILCFD_FIELD_VELOCITY ? 3 : 1;
        if (out_count < n * comps)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "out has " + std::to_string(out_count) + " floats, the blocks need "
                                                    + std::to_string(n * comps));
        // ---- device block means into the staging buffer (5 planes) ----------
        if (sim->gatherCap < 5 * n) {
            cudaFree(sim->dGather); sim->dGather = nullptr; sim->gatherCap = 0;
            devAlloc(&sim->dGather, 5 * n, "field staging");
            sim->gatherCap = 5 * n;
        }
        const DeviceVelocityField v = sim->solver->velocityField();
        cudaCheck(lib::launchBlockMeans(v.u, v.v, v.w, sim->solver->deviceRho(), sim->dFlags, sim->dims, block,
                                        od, sim->dGather, sim->stream),
                  "block means");
        std::vector<float> host(5 * n);
        cudaCheck(cudaMemcpyAsync(host.data(), sim->dGather, host.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, sim->stream),
                  "block means readback");
        cudaCheck(cudaStreamSynchronize(sim->stream), "block means");
        // ---- SI, NaN where a block holds no fluid ----------------------------------
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const double c = static_cast<double>(sim->sc.dx) / static_cast<double>(sim->sc.dt);
        for (std::size_t i = 0; i < n; ++i) {
            const bool any = host[4 * n + i] > 0.0f;
            if (field == FOILCFD_FIELD_VELOCITY) {
                for (std::size_t k = 0; k < 3; ++k)
                    out[3 * i + k] = any ? static_cast<float>(host[k * n + i] * c) : nan;
            } else {
                out[i] = any ? static_cast<float>(sim->sc.pressureToPhysical(host[3 * n + i],
                                                                              sim->cfg.air_density_kgm3))
                             : nan;
            }
        }
        if (out_dims) { out_dims[0] = od.nx; out_dims[1] = od.ny; out_dims[2] = od.nz; }
    });
}

FOILCFD_API foilcfd_status foilcfd_read_slice(foilcfd_sim* sim, std::int32_t quantity, std::int32_t axis,
                                              std::int32_t index, std::int32_t block, std::uint16_t* out,
                                              size_t out_count, std::int32_t out_dims[2]) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        // ---- the request: every number a viewer sends is checked here ----
        if (!sim->built) raise(FOILCFD_ERR_STATE, "no slice before the first step");
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        if (quantity < FOILCFD_SLICE_SPEED || quantity > FOILCFD_SLICE_Q)
            raise(FOILCFD_ERR_INVALID_ARGUMENT,
                  "quantity must be speed (0), pressure (1), vorticity (2), velocity_a (3), velocity_b (4) or q (5)");
        if (axis < 0 || axis > 2) raise(FOILCFD_ERR_INVALID_ARGUMENT, "axis must be 0 (x), 1 (y) or 2 (z)");
        const int nNormal = axis == 0 ? sim->dims.nx : axis == 1 ? sim->dims.ny : sim->dims.nz;
        if (index < 0 || index >= nNormal)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "index " + std::to_string(index) + " is outside the grid's "
                                                    + std::to_string(nNormal) + " layers");
        // ---- the pixel grid over the plane's in-plane axes ----
        const int na = axis == 0 ? sim->dims.ny : sim->dims.nx;
        const int nb = axis == 2 ? sim->dims.ny : sim->dims.nz;
        if (block < 1 || block > 64 || block > na || block > nb)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "block must be 1 to 64 and at most each in-plane size");
        const int n0 = na / block, n1 = nb / block;
        const std::size_t n = static_cast<std::size_t>(n0) * static_cast<std::size_t>(n1);
        if (out_count < n)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "out holds " + std::to_string(out_count) + " values, the slice needs "
                                                    + std::to_string(n));
        // ---- one staging buffer, grown on demand and kept for the next frame ----
        if (sim->sliceCap < n) {
            cudaFree(sim->dSlice); sim->dSlice = nullptr; sim->sliceCap = 0;
            devAlloc(&sim->dSlice, n, "slice staging");
            sim->sliceCap = n;
        }
        // ---- SI factors applied on the device (units.h) ----
        lib::SliceScales scales;
        const double c = static_cast<double>(sim->sc.dx) / static_cast<double>(sim->sc.dt);
        scales.velocity = static_cast<float>(c);
        scales.pressure = static_cast<float>(sim->cfg.air_density_kgm3 * c * c / 3.0);
        scales.vorticity = static_cast<float>(1.0 / static_cast<double>(sim->sc.dt));
        // ---- Q in lattice units is per step squared: (c / U_ref)^2 turns it into
        //      Q / rate^2 with rate = U_ref / dx ----
        scales.q = sim->uRef > 0.0 ? static_cast<float>((c / sim->uRef) * (c / sim->uRef)) : 0.0f;
        const DeviceVelocityField v = sim->solver->velocityField();
        cudaCheck(lib::launchSliceBlocks(v.u, v.v, v.w, sim->solver->deviceRho(), sim->dFlags, sim->dims, quantity,
                                         axis, index, block, n0, n1, scales, sim->dSlice, sim->stream),
                  "slice");
        cudaCheck(cudaMemcpyAsync(out, sim->dSlice, n * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, sim->stream),
                  "slice readback");
        cudaCheck(cudaStreamSynchronize(sim->stream), "slice");
        if (out_dims) { out_dims[0] = n0; out_dims[1] = n1; }
    });
}

FOILCFD_API foilcfd_status foilcfd_read_volume(foilcfd_sim* sim, std::int32_t block, std::uint16_t* out,
                                               size_t out_count, std::int32_t out_dims[3], double* out_rate_s) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        // ---- the request: every number a viewer sends is checked here ----
        if (!sim->built) raise(FOILCFD_ERR_STATE, "no volume before the first step");
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        const int smallest = std::min({sim->dims.nx, sim->dims.ny, sim->dims.nz});
        if (block < 1 || block > 64 || block > smallest)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "block must be 1 to 64 and at most the smallest grid dimension");
        // ---- the block grid and its five planes ----
        const GridDims od{sim->dims.nx / block, sim->dims.ny / block, sim->dims.nz / block};
        const auto blocks = static_cast<std::size_t>(od.cellCount());
        const std::size_t n = 5 * blocks;
        if (out_count < n)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "out holds " + std::to_string(out_count) + " values, the volume needs "
                                                    + std::to_string(n));
        // ---- one staging buffer, grown on demand and kept for the next frame ----
        if (sim->volumeCap < n) {
            cudaFree(sim->dVolume); sim->dVolume = nullptr; sim->volumeCap = 0;
            devAlloc(&sim->dVolume, n, "volume staging");
            sim->volumeCap = n;
        }
        // ---- SI factors applied on the device (as foilcfd_read_slice) ----
        const double c = static_cast<double>(sim->sc.dx) / static_cast<double>(sim->sc.dt);
        lib::VolumeScales scales;
        scales.velocity = static_cast<float>(c);
        scales.q = sim->uRef > 0.0 ? static_cast<float>((c / sim->uRef) * (c / sim->uRef)) : 0.0f;
        scales.vorticity = static_cast<float>(1.0 / static_cast<double>(sim->sc.dt));
        const DeviceVelocityField v = sim->solver->velocityField();
        cudaCheck(lib::launchVolumeBlocks(v.u, v.v, v.w, sim->dFlags, sim->dims, block, od, scales, sim->dVolume,
                                          sim->stream),
                  "volume");
        cudaCheck(cudaMemcpyAsync(out, sim->dVolume, n * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, sim->stream),
                  "volume readback");
        cudaCheck(cudaStreamSynchronize(sim->stream), "volume");
        if (out_dims) { out_dims[0] = od.nx; out_dims[1] = od.ny; out_dims[2] = od.nz; }
        // ---- the rate from the configured cell edge in double (as foilcfd_info's
        //      cell_size_m), so a viewer's own reference_speed_ms / cell_size_m
        //      is the same number to the last bit it can compare ----
        if (out_rate_s) *out_rate_s = sim->cfg.cell_size_m > 0.0 ? sim->uRef / sim->cfg.cell_size_m : 0.0;
    });
}

FOILCFD_API foilcfd_status foilcfd_state_fingerprint(foilcfd_sim* sim, std::uint64_t* out) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        *out = 0;
        if (!sim->built) raise(FOILCFD_ERR_STATE, "no state before the first step");
        if (!sim->dFingerprint) devAlloc(&sim->dFingerprint, 1, "fingerprint");
        cudaCheck(lib::launchStateFingerprint(sim->solver->latticeView(), sim->dFingerprint, sim->stream),
                  "fingerprint");
        unsigned long long h = 0;
        cudaCheck(cudaMemcpyAsync(&h, sim->dFingerprint, sizeof(h), cudaMemcpyDeviceToHost, sim->stream),
                  "fingerprint readback");
        cudaCheck(cudaStreamSynchronize(sim->stream), "fingerprint");
        *out = static_cast<std::uint64_t>(h);
    });
}

} // extern "C"

// ===========================================================================
// Prescribed body motion (foilcfd_set_body_motion, foilcfd_get_body_motion).
// The exported functions keep the C linkage of their header declarations.
// ===========================================================================
namespace {

/// Largest |angle| a rotation channel takes [rad] (ten turns either way).
constexpr double kMaxMotionAngleRad = 20.0 * 3.14159265358979323846;

/// Largest |distance| a translation channel takes [m].
constexpr double kMaxMotionDistanceM = 1.0e4;

/// Largest time a channel table names, and the largest start_s [s].
constexpr double kMaxMotionTimeS = 1.0e4;

/**
 * @brief Check one caller channel and copy it into a Channel.
 * @param c     The caller's channel.
 * @param what  Its name for the sentence ("rotation", "translation[1]").
 * @param limit Largest |value| (|mean| + |amplitude| for a sine).
 * @return The channel; raises FOILCFD_ERR_INVALID_ARGUMENT on anything out of range.
 */
Channel readChannel(const foilcfd_motion_channel& c, const std::string& what, double limit) {
    Channel out;
    if (c.kind == FOILCFD_CHANNEL_NONE) return out;
    if (c.kind == FOILCFD_CHANNEL_SINE) {
        // ---- a sinusoid: every number finite, the frequency positive ----
        if (!std::isfinite(c.mean) || !std::isfinite(c.amplitude) || !std::isfinite(c.frequency_hz)
            || !std::isfinite(c.phase_deg))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, what + ": every sine number must be finite");
        if (!(c.frequency_hz > 0.0) || c.frequency_hz > 1.0e6)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, what + ": frequency_hz must be above 0 and at most 1e6");
        if (std::fabs(c.mean) + std::fabs(c.amplitude) > limit)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, what + ": |mean| + |amplitude| is past " + fmtNum(limit));
        out.kind = FOILCFD_CHANNEL_SINE;
        out.mean = c.mean;
        out.amp = c.amplitude;
        out.omega = 2.0 * 3.14159265358979323846 * c.frequency_hz;
        out.phase = c.phase_deg * 3.14159265358979323846 / 180.0;
        return out;
    }
    if (c.kind != FOILCFD_CHANNEL_TABLE)
        raise(FOILCFD_ERR_INVALID_ARGUMENT, what + ": kind must be 0 (none), 1 (sine) or 2 (table)");
    // ---- a table: rows that exist, times that rise, values in range ----
    if (!c.table || c.table_rows < 1 || c.table_rows > FOILCFD_MAX_CHANNEL_ROWS)
        raise(FOILCFD_ERR_INVALID_ARGUMENT,
              what + ": a table needs 1 to " + std::to_string(FOILCFD_MAX_CHANNEL_ROWS) + " rows [t_s, value]");
    out.kind = FOILCFD_CHANNEL_TABLE;
    out.t.reserve(static_cast<std::size_t>(c.table_rows));
    out.v.reserve(static_cast<std::size_t>(c.table_rows));
    for (int i = 0; i < c.table_rows; ++i) {
        const double t = c.table[2 * i], v = c.table[2 * i + 1];
        const std::string row = what + " row " + std::to_string(i);
        if (!std::isfinite(t) || !std::isfinite(v)) raise(FOILCFD_ERR_INVALID_ARGUMENT, row + " is not two finite numbers");
        if (t < 0.0 || t > kMaxMotionTimeS)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, row + ": the time must be 0 to " + fmtNum(kMaxMotionTimeS) + " s");
        if (!out.t.empty() && !(t > out.t.back()))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, row + ": the times must strictly increase");
        if (std::fabs(v) > limit) raise(FOILCFD_ERR_INVALID_ARGUMENT, row + ": |value| is past " + fmtNum(limit));
        out.t.push_back(t);
        out.v.push_back(v);
    }
    return out;
}

} // namespace

FOILCFD_API foilcfd_status foilcfd_set_body_motion(foilcfd_sim* sim, std::int32_t body,
                                                   const foilcfd_body_motion* motion) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        requireUnbuilt(sim, "setting a body's motion");
        if (!motion) raise(FOILCFD_ERR_INVALID_ARGUMENT, "motion is NULL");
        if (motion->struct_size != sizeof(foilcfd_body_motion))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "motion.struct_size is " + std::to_string(motion->struct_size)
                                                    + "; this library takes " + std::to_string(sizeof(foilcfd_body_motion)));
        Body& b = bodyAt(sim, body);
        const std::string who = "body " + std::to_string(body) + " (" + b.name + ")";
        if (isModel(b)) raise(FOILCFD_ERR_INVALID_ARGUMENT, who + " is a rotor model and has no geometry to move");
        if (b.rotor) raise(FOILCFD_ERR_INVALID_ARGUMENT, who + " is a rotor; a body is a rotor or scheduled, not both");
        // ---- every channel checked before anything is kept ----
        Channel rot = readChannel(motion->rotation, who + " rotation", kMaxMotionAngleRad);
        std::array<Channel, FOILCFD_MAX_TRANSLATION_CHANNELS> trans;
        std::array<V3, FOILCFD_MAX_TRANSLATION_CHANNELS> dirs{};
        bool any = rot.on();
        for (int k = 0; k < FOILCFD_MAX_TRANSLATION_CHANNELS; ++k) {
            const std::string w = who + " translation[" + std::to_string(k) + "]";
            trans[static_cast<std::size_t>(k)] = readChannel(motion->translation[k], w, kMaxMotionDistanceM);
            if (!trans[static_cast<std::size_t>(k)].on()) continue;
            if (!finite3(motion->directions[k])) raise(FOILCFD_ERR_INVALID_ARGUMENT, w + ": its direction must be finite");
            const V3 d = v3(motion->directions[k]);
            const double n = norm(d);
            if (!(n > 0.0)) raise(FOILCFD_ERR_INVALID_ARGUMENT, w + ": its direction is zero");
            dirs[static_cast<std::size_t>(k)] = scale(d, 1.0 / n);
            any = true;
        }
        if (!any) raise(FOILCFD_ERR_INVALID_ARGUMENT, who + ": the motion has no channel (every one is NONE)");
        // ---- the hinge: an axis of some length when the body turns, a finite point ----
        if (!finite3(motion->point_m)) raise(FOILCFD_ERR_INVALID_ARGUMENT, who + ": point_m must be finite");
        V3 axis{1, 0, 0};
        if (rot.on()) {
            if (!finite3(motion->axis)) raise(FOILCFD_ERR_INVALID_ARGUMENT, who + ": axis must be finite");
            const V3 a = v3(motion->axis);
            const double n = norm(a);
            if (!(n > 0.0)) raise(FOILCFD_ERR_INVALID_ARGUMENT, who + ": the rotation axis is zero");
            axis = scale(a, 1.0 / n);
        }
        if (!std::isfinite(motion->start_s) || motion->start_s < 0.0 || motion->start_s > kMaxMotionTimeS)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, who + ": start_s must be 0 to " + fmtNum(kMaxMotionTimeS) + " s");
        if (motion->revoxelize_every < 0)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, who + ": revoxelize_every must be 0 (automatic) or more");
        // ---- keep it: a second call replaces the first ----
        if (!b.scheduled) ++sim->scheduledCount;
        b.scheduled = true;
        b.rot = std::move(rot);
        b.trans = std::move(trans);
        b.dirW = dirs;
        b.axisW = axis;
        b.pointW = v3(motion->point_m);
        b.startS = motion->start_s;
        b.revoxRequested = motion->revoxelize_every;
    });
}

FOILCFD_API foilcfd_status foilcfd_get_body_motion(foilcfd_sim* sim, std::int32_t body,
                                                   foilcfd_body_motion_state* out) {
    if (!sim) { g_threadError = "sim is NULL"; return FOILCFD_ERR_INVALID_ARGUMENT; }
    return guarded(sim, [&] {
        if (!out) raise(FOILCFD_ERR_INVALID_ARGUMENT, "out is NULL");
        if (out->struct_size != sizeof(foilcfd_body_motion_state))
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "out.struct_size is " + std::to_string(out->struct_size)
                                                    + "; this library serves " + std::to_string(sizeof(foilcfd_body_motion_state)));
        const Body& b = bodyAt(sim, body);
        if (!b.scheduled)
            raise(FOILCFD_ERR_INVALID_ARGUMENT, "body " + std::to_string(body) + " has no prescribed motion");
        std::memset(out, 0, sizeof(*out));
        out->struct_size = sizeof(foilcfd_body_motion_state);
        // ---- the schedule at the present step (step 0 before the build) ----
        const double tNow = sim->built ? simTimeAt(sim, sim->steps) : 0.0;
        const SchedulePose p = scheduleAt(b, tNow);
        out->schedule_time_s = p.ts;
        out->angle_rad = p.angle;
        out->angular_velocity_rads = p.omega;
        for (int k = 0; k < 3; ++k) {
            out->offset_m[k] = p.offset[static_cast<std::size_t>(k)];
            out->velocity_ms[k] = p.velocity[static_cast<std::size_t>(k)];
        }
        const V3 ref = scheduledRefWorld(b, tNow);
        for (int k = 0; k < 3; ++k) out->moment_ref_m[k] = ref[static_cast<std::size_t>(k)];
        if (!sim->built) return;
        // ---- the pose the cells were cut at, in the world frame ----
        out->cells_angle_rad = b.angle;
        const V3 cutW = mulT(sim->R, scale(b.offsetL, sim->cfg.cell_size_m));
        for (int k = 0; k < 3; ++k) out->cells_offset_m[k] = cutW[static_cast<std::size_t>(k)];
        out->max_surface_speed_ms = b.maxSurfaceMs;
        out->revoxelizations = b.revoxCount;
        out->revoxelize_every = sim->revoxEvery;
        // ---- the refill counter of this body's slot ----
        if (sim->dRefillCount) {
            unsigned long long n = 0;
            cudaCheck(cudaMemcpyAsync(&n, sim->dRefillCount + body, sizeof n, cudaMemcpyDeviceToHost, sim->stream),
                      "refill count readback");
            cudaCheck(cudaStreamSynchronize(sim->stream), "refill count");
            out->refilled_cells = static_cast<std::int64_t>(n);
        }
    });
}
