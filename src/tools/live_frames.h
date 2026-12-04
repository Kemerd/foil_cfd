/**
 * @file live_frames.h
 * @brief The live frame stream (docs/LIVE.md, "FLV1"): the envelope every
 *        message travels in, the hello a viewer reads first, and the frame
 *        that carries one plane of the flow, the bodies' loads, the rotors
 *        and the per-triangle surface pressure, and (on request) the whole
 *        flow downsampled into a volume. foilcfd_live writes a stream of
 *        them; foilcfd_run writes the newest one to a preview file (never
 *        with a volume).
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 * Everything is little-endian (the platforms this builds on are; put<>()
 * static-checks the types it writes). Frames are built into a caller-owned
 * std::string that is reused frame after frame, so a running stream
 * allocates nothing once it has reached its largest frame.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "foilcfd/foilcfd.h"
#include "foilcfd_case.h"
#include "json_lite.h"

namespace foilcfd {
namespace live {

using foilcfd::cases::BodySpec;
using foilcfd::cases::CaseSpec;
using foilcfd::cases::check;
using foilcfd::cases::put;
using foilcfd::cases::kSpecStl;
using foilcfd::json::Value;

// ===========================================================================
// The envelope
// ===========================================================================

/// Stream version (envelope and payload layouts below).
constexpr std::uint16_t kVersion = 1;

/// Message kinds.
constexpr std::uint16_t kKindHello = 1; ///< JSON: grid, bodies, slice (first message).
constexpr std::uint16_t kKindFrame = 2; ///< Binary frame (FrameHeader layout).
constexpr std::uint16_t kKindEvent = 3; ///< JSON: acknowledgements, errors, pause, bye.

/// Bytes of the envelope that precedes every payload.
constexpr std::size_t kEnvelopeBytes = 16;

/// Bytes of a frame's fixed header and of one body record in it.
constexpr std::size_t kFrameHeaderBytes = 128;
constexpr std::size_t kBodyRecordBytes = 96;

/// Largest payload a reader should accept (a frame of 32 bodies with a
/// million triangles each stays far below it).
constexpr std::uint32_t kMaxPayload = 64u << 20;

/// Frame flags.
constexpr std::uint32_t kFlagPaused = 1u;  ///< The solver is paused (the frame is a still).
constexpr std::uint32_t kFlagRamping = 2u; ///< The startup ramp is still scaling the speeds.
constexpr std::uint32_t kFlagPreview = 4u; ///< Written by foilcfd_run's preview, not a live run.
/// Two in-plane velocity planes (component A, then B, m/s) follow the scalar
/// plane, each n0 * n1 binary16 padded to 8 bytes: the flow a viewer moves
/// its tracers in (docs/LIVE.md, "Velocity planes").
constexpr std::uint32_t kFlagVelocity = 8u;
/// The downsampled volume follows the bodies (docs/LIVE.md, "Volume"): a
/// 64-byte block header, then five planes of binary16 (u, v, w [m/s],
/// Q / rate^2, |omega| [1/s]), each padded to 8 bytes. It sits after
/// everything an older reader knows, so a reader that predates it reads the
/// rest of the frame exactly as before and never meets the volume.
constexpr std::uint32_t kFlagVolume = 16u;

/// Bytes of the volume block's header.
constexpr std::size_t kVolumeHeaderBytes = 64;
/// Planes the volume carries (u, v, w, Q / rate^2, |omega|).
constexpr std::uint32_t kVolumePlanes = 5;
/// Most blocks a volume may hold: five binary16 planes of 2^19 blocks are
/// 5 MiB, which a loopback socket and a viewer's upload carry many times a
/// second.
constexpr std::size_t kVolumeMaxBlocks = 524288;
/// Most blocks as a cube (96^3). Below kVolumeMaxBlocks' bound it never binds
/// today; it is kept so the two limits the viewer was promised are both
/// written down where they are enforced.
constexpr std::size_t kVolumeMaxCube = 96u * 96u * 96u;
/// Shortest wall time between two frames that carry the volume [s]: the
/// frames between carry none (flag 16 clear), so a fast stream stays light.
constexpr double kVolumeMinIntervalS = 0.1;

/// Body record flags.
constexpr std::uint32_t kBodyRotor = 1u;    ///< Thrust, torque, power, omega and angle are filled.
constexpr std::uint32_t kBodyPressure = 2u; ///< Per-triangle pressure follows the record.
/// Per-triangle wall shear follows the pressure: 3 binary16 per triangle,
/// the tangential part of the measured force over the area [Pa], world frame
/// (docs/LIVE.md, "Wall shear"). Only with kBodyPressure, and only when the
/// stream asked for it (Slice::shear), so a reader that predates it never
/// meets it unasked.
constexpr std::uint32_t kBodyShear = 4u;

/// @brief Append the 16-byte envelope and @p payload to @p out.
inline void appendMessage(std::string& out, std::uint16_t kind, const std::string& payload, std::uint32_t seq) {
    out.append("FLV1", 4);
    put<std::uint16_t>(out, kVersion);
    put<std::uint16_t>(out, kind);
    put<std::uint32_t>(out, static_cast<std::uint32_t>(payload.size()));
    put<std::uint32_t>(out, seq);
    out.append(payload);
}

/// @brief Pad @p out with zero bytes to a multiple of 8.
inline void pad8(std::string& out) {
    while (out.size() % 8 != 0) out.push_back('\0');
}

// ===========================================================================
// The slice
// ===========================================================================

/// @brief One plane request, resolved against the grid.
struct Slice {
    int quantity = FOILCFD_SLICE_SPEED; ///< foilcfd_slice_quantity.
    int axis = 2;                       ///< Plane normal: 0 x, 1 y, 2 z (tunnel frame).
    int index = 0;                      ///< Cell layer along the normal.
    int block = 1;                      ///< Cells per pixel edge.
    int n0 = 0, n1 = 0;                 ///< Pixel grid (filled by the read).
    int maxPixels = 256;                ///< Longest side asked for.
    bool velocity = false;              ///< Also send the two in-plane velocity planes.
    bool shear = false;                 ///< Also send each triangle's wall shear (kBodyShear).
    bool volume = false;                ///< Send the downsampled volume (kFlagVolume) when it is due.
    int volumeStride = 1;               ///< Cells per volume block edge in effect (placeVolume).
};

/// @brief Name of a slice quantity ("speed", "pressure", "vorticity").
inline const char* quantityName(int q) {
    return q == FOILCFD_SLICE_PRESSURE    ? "pressure"
           : q == FOILCFD_SLICE_VORTICITY ? "vorticity"
           : q == FOILCFD_SLICE_Q         ? "q"
                                          : "speed";
}

/**
 * @brief The pace's account (docs/LIVE.md, "Pace"): simulated seconds a paced
 *        run has earned at its pace and not yet stepped.
 *
 * Every real second earns `pace` simulated seconds; the solver steps only the
 * whole lattice steps earned. What a stall leaves owed is capped at
 * `catchUpS` real seconds of the pace (plus one step, so a pace slower than
 * one step a frame still steps), so a run held up never bursts ahead.
 * Pure: the caller hands in the clock.
 */
struct PaceClock {
    double owed = 0.0;  ///< Simulated seconds earned and not yet stepped.
    double at = 0.0;    ///< The real time [s] the account was last topped up.

    /// @brief Start the account over at real time @p now (a new pace, a resume).
    void reset(double now) {
        owed = 0.0;
        at = now;
    }

    /**
     * @brief Top the account up to real time @p now and say how many whole
     *        steps it holds.
     * @param now      real time [s] (a clock that went back earns nothing)
     * @param pace     simulated seconds per real second (> 0)
     * @param dt       one lattice step [s] (> 0)
     * @param catchUpS the most real seconds of pace the account may owe
     * @return whole steps earned (0 when the inputs are not usable)
     */
    std::int64_t earn(double now, double pace, double dt, double catchUpS) {
        if (!(pace > 0.0) || !(dt > 0.0) || !std::isfinite(pace) || !std::isfinite(dt) || !std::isfinite(now)) return 0;
        const double since = std::isfinite(at) ? std::max(0.0, now - at) : 0.0;
        owed = std::min(owed + pace * since, pace * std::max(0.0, catchUpS) + dt);
        at = now;
        const double steps = std::floor(owed / dt);
        return steps >= 1.0 ? static_cast<std::int64_t>(std::min(steps, 1e15)) : 0;
    }

    /// @brief Take @p steps lattice steps of @p dt off the account.
    void spend(std::int64_t steps, double dt) {
        if (steps > 0 && dt > 0.0) owed = std::max(0.0, owed - static_cast<double>(steps) * dt);
    }

    /// @brief Real seconds until the next whole step is earned at @p pace.
    double untilStep(double pace, double dt) const {
        if (!(pace > 0.0) || !(dt > 0.0)) return 0.0;
        return std::max(0.0, (dt - owed) / pace);
    }
};

/// @brief The rate Q is normalised by (FOILCFD_SLICE_Q, the volume's plane 3):
/// the reference speed over the cell edge [1/s].
inline double qRate(const foilcfd_info& info) {
    return info.cell_size_m > 0.0 ? info.reference_speed_ms / info.cell_size_m : 0.0;
}

/// @brief The finest volume stride the budget allows: the smallest s whose
/// block grid floor(n / s) holds at most kVolumeMaxBlocks blocks (and
/// kVolumeMaxCube), clamped to 1 .. 64 and to the smallest grid dimension.
inline int volumeStrideFloor(const foilcfd_info& info) {
    const int smallest = std::max(1, std::min({info.nx, info.ny, info.nz}));
    const int top = std::min(64, smallest);
    for (int s = 1; s < top; ++s) {
        const std::size_t blocks = static_cast<std::size_t>(info.nx / s) * static_cast<std::size_t>(info.ny / s)
                                   * static_cast<std::size_t>(info.nz / s);
        if (blocks <= kVolumeMaxBlocks && blocks <= kVolumeMaxCube) return s;
    }
    return top;
}

/// @brief Fix the volume stride of @p s from a request: 0 asks for the
/// finest the budget allows; a stride finer than that is raised to it.
/// @return True when the request was raised (or clamped), so the
///         acknowledgement can say so.
inline bool placeVolume(Slice& s, const foilcfd_info& info, int requested) {
    const int floorS = volumeStrideFloor(info);
    const int top = std::min(64, std::max(1, std::min({info.nx, info.ny, info.nz})));
    const int want = requested <= 0 ? floorS : requested;
    s.volumeStride = std::clamp(std::max(want, floorS), 1, top);
    return requested > 0 && s.volumeStride != requested;
}

/// @brief Cells of the grid along @p axis.
inline int cellsAlong(const foilcfd_info& info, int axis) {
    return axis == 0 ? info.nx : axis == 1 ? info.ny : info.nz;
}

/// @brief Fix the layer and the block of @p s: the layer holding the
/// tunnel-frame coordinate @p position_m (clamped into the grid), and the
/// smallest block that keeps the longer side at most s.maxPixels.
inline void placeSlice(Slice& s, const foilcfd_info& info, const foilcfd_config& cfg, double position_m) {
    s.axis = std::clamp(s.axis, 0, 2);
    const int n = cellsAlong(info, s.axis);
    const double cell = info.cell_size_m > 0.0 ? info.cell_size_m : 1.0;
    double k = std::floor((position_m - cfg.domain_origin_m[s.axis]) / cell);
    if (!std::isfinite(k)) k = n / 2;
    s.index = static_cast<int>(std::clamp<double>(k, 0.0, static_cast<double>(n - 1)));
    // ---- in-plane sizes, then the block that fits the longer one ----
    const int na = s.axis == 0 ? info.ny : info.nx;
    const int nb = s.axis == 2 ? info.ny : info.nz;
    const int longer = std::max(na, nb);
    const int maxPx = std::clamp(s.maxPixels, 8, 4096);
    int b = (longer + maxPx - 1) / maxPx;
    b = std::clamp(b, 1, std::min({64, na, nb}));
    s.block = b;
}

/// @brief Tunnel-frame coordinate of the middle of layer @p s.index [m].
inline double slicePosition(const Slice& s, const foilcfd_info& info, const foilcfd_config& cfg) {
    return cfg.domain_origin_m[s.axis] + (s.index + 0.5) * info.cell_size_m;
}

/// @brief The default plane position: through the first rotor's point when
/// the case has one (the plane then holds its axis when that axis runs
/// along the flow), else through the middle of the bodies' voxel boxes,
/// else the middle of the grid. Tunnel frame [m].
inline double defaultPosition(foilcfd_sim* sim, const CaseSpec& cs, const foilcfd_info& info, int axis) {
    // ---- a rotor: its point, turned into the tunnel frame ----
    for (const BodySpec& b : cs.specs) {
        if (!b.rotor) continue;
        const double* R = info.world_to_tunnel;
        return R[3 * axis] * b.point[0] + R[3 * axis + 1] * b.point[1] + R[3 * axis + 2] * b.point[2];
    }
    // ---- the bodies' voxel boxes ----
    int lo = std::numeric_limits<int>::max(), hi = std::numeric_limits<int>::min();
    for (std::size_t i = 0; i < cs.specs.size(); ++i) {
        if (cs.specs[i].model != kSpecStl) continue;
        foilcfd_body_info bi{};
        if (foilcfd_get_body_info(sim, static_cast<std::int32_t>(i), &bi) != FOILCFD_OK) continue;
        lo = std::min(lo, bi.box[axis]);
        hi = std::max(hi, bi.box[3 + axis]);
    }
    const double cell = info.cell_size_m;
    if (lo < hi) return cs.cfg.domain_origin_m[axis] + 0.5 * (lo + hi) * cell;
    return cs.cfg.domain_origin_m[axis] + 0.5 * cellsAlong(info, axis) * cell;
}

// ===========================================================================
// Per-triangle surface pressure
// ===========================================================================

/// @brief One STL body's triangles as the pressure needs them: unit normal
/// and area per triangle, in foilcfd_get_triangles order.
struct Surface {
    std::int32_t body = -1;
    std::vector<float> normalArea; ///< 4 floats per triangle: nx, ny, nz, area [m^2].
    std::vector<double> forces;    ///< Scratch: 3 doubles per triangle.
};

/// @brief Read body @p body's placed triangles into @p s (after the build).
/// @param arm Also arm its surface forces (the first foilcfd_get_surface_forces
///            call), so every later step call measures it.
inline void loadSurface(foilcfd_sim* sim, std::int32_t body, Surface& s, bool arm) {
    foilcfd_body_info bi{};
    check(foilcfd_get_body_info(sim, body, &bi), sim, "body info");
    const auto nt = static_cast<std::size_t>(std::max<std::int64_t>(0, bi.triangles));
    s.body = body;
    std::vector<float> tris(nt * 9);
    if (nt > 0) check(foilcfd_get_triangles(sim, body, tris.data(), tris.size()), sim, "triangles");
    s.normalArea.resize(nt * 4);
    for (std::size_t t = 0; t < nt; ++t) {
        // ---- the facet's normal and area from its corners (the same
        //      arithmetic as the surface-load files, SURFACE_LOADS.md) ----
        const float* v = &tris[9 * t];
        const double e1[3] = {double(v[3]) - v[0], double(v[4]) - v[1], double(v[5]) - v[2]};
        const double e2[3] = {double(v[6]) - v[0], double(v[7]) - v[1], double(v[8]) - v[2]};
        const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (int k = 0; k < 3; ++k) s.normalArea[4 * t + k] = len > 0.0 ? static_cast<float>(n[k] / len) : 0.0f;
        s.normalArea[4 * t + 3] = static_cast<float>(0.5 * len);
    }
    s.forces.assign(nt * 3, 0.0);
    if (arm && nt > 0) {
        std::int64_t miss = 0;
        check(foilcfd_get_surface_forces(sim, body, s.forces.data(), s.forces.size(), &miss), sim,
              "surface forces");
    }
}

// ===========================================================================
// The frame
// ===========================================================================

/// @brief Run figures the frame carries beside the flow.
struct FrameStats {
    double stepsPerS = 0.0;   ///< Solver steps per wall second (smoothed).
    double framesPerS = 0.0;  ///< Frames written per wall second (smoothed).
    double inflowMs = 0.0;    ///< Inflow speed in effect [m/s].
    std::uint32_t flags = 0;  ///< kFlag*.
    std::uint32_t index = 0;  ///< Frame number.
    std::uint32_t dropped = 0;///< Frames replaced before they were written, so far.
    bool volume = false;      ///< This frame carries the volume (Slice::volume on and the volume due).
};

/// @brief Build one frame payload into @p out (cleared first): read the
/// slice, every body's loads, each rotor's figures and, for each surface,
/// the per-triangle gauge pressure p = -(F . n) / A.
/// @param slice    In: the request (index, block, quantity); out: n0, n1.
/// @param pixels   Scratch for the slice's binary16 values.
/// @param surfaces One per STL body whose pressure is wanted (may be empty).
/// @param volume   Scratch for the volume's five planes: the volume block is
///                 appended (kFlagVolume) only when st.volume and slice.volume
///                 are both set and this is given; null never carries one
///                 (foilcfd_run's preview).
inline void buildFrame(foilcfd_sim* sim, const CaseSpec& cs, const foilcfd_info& info, Slice& slice,
                       std::vector<std::uint16_t>& pixels, std::vector<Surface>& surfaces, const FrameStats& st,
                       std::string& out, std::vector<std::uint16_t>* volume = nullptr) {
    out.clear();
    // ---- the volume, read first so every part of the frame is visibly the
    //      same step's (nothing steps in between; the order only says so) ----
    const bool withVolume = volume && st.volume && slice.volume;
    std::int32_t vdims[3] = {0, 0, 0};
    double rate = 0.0;
    if (withVolume) {
        const int b = std::max(1, slice.volumeStride);
        const std::size_t blocks = static_cast<std::size_t>(info.nx / b) * static_cast<std::size_t>(info.ny / b)
                                   * static_cast<std::size_t>(info.nz / b);
        volume->resize(kVolumePlanes * blocks);
        check(foilcfd_read_volume(sim, b, volume->data(), volume->size(), vdims, &rate), sim, "volume");
    }
    // ---- the plane, reduced on the device ----
    const int na = slice.axis == 0 ? info.ny : info.nx;
    const int nb = slice.axis == 2 ? info.ny : info.nz;
    // ---- one plane's pixel count; with velocity on, the scratch holds three
    //      planes back to back (scalar, component A, component B) so one
    //      buffer serves all reads and nothing is allocated per frame ----
    const std::size_t px = static_cast<std::size_t>(na / slice.block) * static_cast<std::size_t>(nb / slice.block);
    const std::size_t planes = slice.velocity ? 3u : 1u;
    pixels.resize(px * planes);
    std::int32_t dims[2] = {0, 0};
    check(foilcfd_read_slice(sim, slice.quantity, slice.axis, slice.index, slice.block, pixels.data(), px, dims),
          sim, "slice");
    slice.n0 = dims[0];
    slice.n1 = dims[1];
    // ---- the in-plane flow, same plane and block, for tracers ----
    if (slice.velocity) {
        check(foilcfd_read_slice(sim, FOILCFD_SLICE_VELOCITY_A, slice.axis, slice.index, slice.block,
                                 pixels.data() + px, px, nullptr),
              sim, "velocity slice");
        check(foilcfd_read_slice(sim, FOILCFD_SLICE_VELOCITY_B, slice.axis, slice.index, slice.block,
                                 pixels.data() + 2 * px, px, nullptr),
              sim, "velocity slice");
    }
    // ---- finite range of the scalar plane, for a viewer's colour scale ----
    float lo = std::numeric_limits<float>::infinity(), hi = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < px; ++i) {
        const std::uint16_t h = pixels[i];
        if ((h & 0x7c00u) == 0x7c00u) continue; // NaN or infinity
        const float v = foilcfd::cases::halfToFloat(h);
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    if (!(lo <= hi)) lo = hi = 0.0f;
    // ---- run state ----
    foilcfd_info now{};
    now.struct_size = sizeof(now);
    check(foilcfd_get_info(sim, &now), sim, "info");

    // ---- header (128 bytes) ----
    put<std::uint64_t>(out, static_cast<std::uint64_t>(now.steps));
    put<double>(out, now.sim_time_s);
    put<double>(out, st.stepsPerS);
    put<double>(out, st.framesPerS);
    put<double>(out, st.inflowMs);
    put<std::uint32_t>(out, st.flags | (now.ramping ? kFlagRamping : 0u) | (slice.velocity ? kFlagVelocity : 0u)
                                | (withVolume ? kFlagVolume : 0u));
    put<std::uint32_t>(out, static_cast<std::uint32_t>(cs.specs.size()));
    put<std::uint32_t>(out, static_cast<std::uint32_t>(slice.axis));
    put<std::uint32_t>(out, static_cast<std::uint32_t>(slice.quantity));
    put<std::uint32_t>(out, static_cast<std::uint32_t>(slice.n0));
    put<std::uint32_t>(out, static_cast<std::uint32_t>(slice.n1));
    put<double>(out, slicePosition(slice, info, cs.cfg));
    put<double>(out, info.cell_size_m * slice.block);
    const int a0 = slice.axis == 0 ? 1 : 0;  // first in-plane axis
    const int a1 = slice.axis == 2 ? 1 : 2;  // second in-plane axis
    put<double>(out, cs.cfg.domain_origin_m[a0]);
    put<double>(out, cs.cfg.domain_origin_m[a1]);
    put<float>(out, lo);
    put<float>(out, hi);
    put<std::uint32_t>(out, st.index);
    put<std::uint32_t>(out, st.dropped);
    put<double>(out, now.mlups);
    put<std::uint32_t>(out, 0);
    put<std::uint32_t>(out, 0);

    // ---- the plane: binary16, first in-plane axis fastest ----
    out.append(reinterpret_cast<const char*>(pixels.data()), px * sizeof(std::uint16_t));
    pad8(out);
    // ---- the velocity planes (kFlagVelocity): A, then B, each padded ----
    if (slice.velocity) {
        for (std::size_t k = 1; k <= 2; ++k) {
            out.append(reinterpret_cast<const char*>(pixels.data() + k * px), px * sizeof(std::uint16_t));
            pad8(out);
        }
    }

    // ---- bodies, in case order ----
    for (std::size_t i = 0; i < cs.specs.size(); ++i) {
        const BodySpec& b = cs.specs[i];
        const auto bi = static_cast<std::int32_t>(i);
        foilcfd_loads l{};
        check(foilcfd_get_loads(sim, bi, &l), sim, "loads");
        foilcfd_rotor_loads r{};
        if (b.rotor) check(foilcfd_get_rotor_loads(sim, bi, &r), sim, "rotor loads");
        Surface* surf = nullptr;
        for (Surface& s : surfaces)
            if (s.body == bi) surf = &s;
        const std::size_t nt = surf ? surf->normalArea.size() / 4 : 0;
        for (double v : l.force_n) put<double>(out, v);
        for (double v : l.moment_nm) put<double>(out, v);
        put<double>(out, r.thrust_n);
        put<double>(out, r.torque_nm);
        put<double>(out, r.shaft_power_w);
        put<double>(out, r.omega_rads);
        put<double>(out, r.angle_rad);
        put<std::uint32_t>(out, static_cast<std::uint32_t>(nt));
        const bool shear = nt > 0 && slice.shear;
        put<std::uint32_t>(out, (b.rotor ? kBodyRotor : 0u) | (nt > 0 ? kBodyPressure : 0u) | (shear ? kBodyShear : 0u));
        if (nt == 0) continue;
        // ---- per-triangle gauge pressure from the measured forces ----
        std::int64_t miss = 0;
        check(foilcfd_get_surface_forces(sim, bi, surf->forces.data(), surf->forces.size(), &miss), sim,
              "surface forces");
        for (std::size_t t = 0; t < nt; ++t) {
            const float* na4 = &surf->normalArea[4 * t];
            const double* F = &surf->forces[3 * t];
            const double fn = F[0] * na4[0] + F[1] * na4[1] + F[2] * na4[2];
            // The air pushes a wall inward: a positive gauge pressure is a
            // force against the outward normal.
            const double p = na4[3] > 0.0f ? -fn / na4[3] : std::numeric_limits<double>::quiet_NaN();
            put<std::uint16_t>(out, foilcfd::cases::toHalf(static_cast<float>(p)));
        }
        pad8(out);
        if (!shear) continue;
        // ---- per-triangle wall shear (kBodyShear): the same force's
        //      tangential part, F - (F . n) n, over the area. With the
        //      pressure it gives the whole force back: F = A (tau - p n).
        //      It is the modelled wall friction when the wall model is on,
        //      plus what the staircase leaves tangential on a small facet
        //      (SURFACE_LOADS.md, "What the forces are") ----
        for (std::size_t t = 0; t < nt; ++t) {
            const float* na4 = &surf->normalArea[4 * t];
            const double* F = &surf->forces[3 * t];
            const double fn = F[0] * na4[0] + F[1] * na4[1] + F[2] * na4[2];
            for (int k = 0; k < 3; ++k) {
                const double tau = na4[3] > 0.0f ? (F[k] - fn * na4[k]) / na4[3] : std::numeric_limits<double>::quiet_NaN();
                put<std::uint16_t>(out, foilcfd::cases::toHalf(static_cast<float>(tau)));
            }
        }
        pad8(out);
    }

    // ---- the volume (kFlagVolume), after everything an older reader knows:
    //      a 64-byte header, then the five planes, each padded to 8 bytes ----
    if (withVolume) {
        put<std::uint32_t>(out, static_cast<std::uint32_t>(vdims[0]));
        put<std::uint32_t>(out, static_cast<std::uint32_t>(vdims[1]));
        put<std::uint32_t>(out, static_cast<std::uint32_t>(vdims[2]));
        put<std::uint32_t>(out, static_cast<std::uint32_t>(slice.volumeStride));
        put<double>(out, info.cell_size_m * slice.volumeStride);
        for (int k = 0; k < 3; ++k) put<double>(out, cs.cfg.domain_origin_m[k]);
        put<double>(out, rate);
        put<std::uint32_t>(out, kVolumePlanes);
        put<std::uint32_t>(out, 0);
        const std::size_t blocks = volume->size() / kVolumePlanes;
        for (std::uint32_t p = 0; p < kVolumePlanes; ++p) {
            out.append(reinterpret_cast<const char*>(volume->data() + p * blocks), blocks * sizeof(std::uint16_t));
            pad8(out);
        }
    }
}

/// @brief The hello: what a viewer needs before the first frame, as JSON.
inline std::string helloJson(const CaseSpec& cs, const foilcfd_info& info, const Slice& slice,
                             const std::vector<Surface>& surfaces, bool preview) {
    Value h = Value::object();
    h.set("foilcfd_live", Value::number(kVersion));
    h.set("library", Value::string(foilcfd_version_string()));
    h.set("mode", Value::string(preview ? "preview" : "live"));
    if (const Value* nm = cs.root.find("name"); nm && nm->isString()) h.set("name", Value::string(nm->s));
    h.set("device", Value::string(info.device_name));
    Value cells = Value::array();
    cells.push(Value::number(info.nx));
    cells.push(Value::number(info.ny));
    cells.push(Value::number(info.nz));
    h.set("cells", std::move(cells));
    h.set("cell_m", Value::number(info.cell_size_m));
    h.set("origin_m", foilcfd::cases::arr3(cs.cfg.domain_origin_m));
    Value rot = Value::array();
    for (double v : info.world_to_tunnel) rot.push(Value::number(v));
    h.set("world_to_tunnel", std::move(rot));
    h.set("time_step_s", Value::number(info.time_step_s));
    h.set("reference_speed_ms", Value::number(info.reference_speed_ms));
    h.set("density_kgm3", Value::number(cs.cfg.air_density_kgm3));
    // ---- the rate Q is normalised by: the Q plane and the volume's plane 3
    //      are Q / q_rate_s^2 ----
    h.set("q_rate_s", Value::number(qRate(info)));
    // ---- the solver's pace (docs/LIVE.md, "Pace"): 0 runs as fast as the
    //      card goes, which every run starts at; the key's presence says this
    //      build takes the `pace` command at all ----
    h.set("pace", Value::number(0.0));
    h.set("inflow_max_ms", Value::number(cs.inflowLen));
    // ---- bodies: name, triangles carried, rotor and its top speed ----
    Value bodies = Value::array();
    for (std::size_t i = 0; i < cs.specs.size(); ++i) {
        const BodySpec& b = cs.specs[i];
        Value o = Value::object();
        o.set("name", Value::string(b.name));
        o.set("model", Value::string(b.model == foilcfd::cases::kSpecDisk   ? "disk"
                                     : b.model == foilcfd::cases::kSpecLine ? "line"
                                                                            : "stl"));
        std::size_t nt = 0;
        for (const Surface& s : surfaces)
            if (s.body == static_cast<std::int32_t>(i)) nt = s.normalArea.size() / 4;
        o.set("triangles", Value::number(static_cast<double>(nt)));
        o.set("rotor", Value::boolean(b.rotor));
        if (b.rotor) {
            o.set("omega_max_rads", Value::number(std::fabs(b.omega)));
            o.set("rpm_max", Value::number(std::fabs(b.omega) * 60.0 / (2.0 * 3.14159265358979323846)));
            o.set("axis", foilcfd::cases::arr3(b.axis));
            o.set("point_m", foilcfd::cases::arr3(b.point));
            o.set("speed_settable", Value::boolean(b.model != foilcfd::cases::kSpecDisk));
        }
        bodies.push(std::move(o));
    }
    h.set("bodies", std::move(bodies));
    // ---- the first slice ----
    Value s = Value::object();
    s.set("axis", Value::string(std::string(1, static_cast<char>('x' + slice.axis))));
    s.set("quantity", Value::string(quantityName(slice.quantity)));
    s.set("position_m", Value::number(slicePosition(slice, info, cs.cfg)));
    s.set("max_pixels", Value::number(slice.maxPixels));
    s.set("velocity", Value::boolean(slice.velocity));
    s.set("shear", Value::boolean(slice.shear));
    h.set("slice", std::move(s));
    // ---- the volume: whether frames carry it and its stride in effect ----
    Value vol = Value::object();
    vol.set("on", Value::boolean(slice.volume));
    vol.set("stride", Value::number(slice.volumeStride));
    h.set("volume", std::move(vol));
    return foilcfd::json::dump(h, 0);
}

} // namespace live
} // namespace foilcfd
