/**
 * @file foilcfd_run.cpp
 * @brief foilcfd_run: run one JSON case through the headless library and
 *        write a JSON result. The batch front door for job runners (Nihil
 *        starts it as a GPU job); it uses only the public C ABI, so it is
 *        also the library's first consumer.
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 *   foilcfd_run <case.json> [--out <result.json>] [--quiet]
 *   foilcfd_run --version       the library version and its short commit
 *   foilcfd_run --build-info    the build stamp as one line of JSON
 *                               (foilcfd_build_info(); needs no GPU)
 *
 * Exit codes: 0 the run finished; 1 the library refused or the flow
 * diverged (the result says why, ok = false); 2 usage or an invalid case.
 * Progress lines go to stderr as "[foilcfd] ..."; the result goes to --out
 * or, without it, to stdout.
 *
 * ---------------------------------------------------------------------------
 * Case file, schema "foilcfd_case": 1 (unknown keys are refused, so a typo
 * never silently falls back to a default):
 *   {
 *     "foilcfd_case": 1,
 *     "name": "rc car at 15 m/s",                       (optional)
 *     "domain": { "cells": [nx, ny, nz], "cell_size_m": dx,
 *                 "origin_m": [x, y, z],                (optional, 0)
 *                 "side_walls": "slip" | "periodic" },  (optional, slip)
 *     "air": { "density_kgm3": 1.225,                   (optional)
 *              "kinematic_viscosity_m2s": 1.48e-5 },    (optional)
 *     "inflow_ms": [u, v, w],                           (optional, still air)
 *     "ground": { "velocity_ms": [u, v, w] },           (optional; present = on)
 *     "motion": { "speed_ms": [[t, v], ...],            (optional, see below)
 *                 "yaw_deg": [[t, deg], ...] },
 *     "bodies": [ { "name": "...", "stl": "path relative to the case file",
 *                   "scale": 0.001, "rotation_axis": [0,1,0],
 *                   "rotation_deg": 0, "translation_m": [x,y,z],
 *                   "moment_ref_m": [x,y,z],            (optional)
 *                   "rotor": { "rpm": 12000 | "omega_rads": 1256.6,
 *                              "axis": [1,0,0], "point_m": [x,y,z],
 *                              "revoxelize_every": 0 },       (optional)
 *                   "motion": { "rotation_deg": [[t, deg], ...] | sine,
 *                               "axis": [0,0,1], "point_m": [x,y,z],
 *                               "translation": [ { "direction": [0,1,0],
 *                                                  "m": [[t, m], ...] | sine } ],
 *                               "start_s": 0, "revoxelize_every": 0 } } ],
 *                                                         (optional, not with rotor;
 *                                                          sine = { "mean", "amplitude",
 *                                                          "frequency_hz", "phase_deg" })
 *     "run": { "steps": N | "sim_time_s": T,            (exactly one)
 *              "sample_every": S,                       (optional, ~200 samples)
 *              "average_last_fraction": 0.5,            (optional, (0, 1])
 *              "max_steps": 5000000 },                  (optional cap)
 *     "history": { "every_s": T },                      (optional, not with sample_every)
 *     "lattice": { "speed": 0.08, "reference_speed_ms": 0 },  (optional)
 *     "wall_model": true | false,                       (optional, true)
 *     "surface_loads": true | false | { "frames": N } | { "every_s": T },
 *                                                       (optional, false)
 *     "field_frames": { "every_s": T, "downsample": d,    (optional)
 *                       "velocity": false },             (optional, false)
 *     "preview": { "every_s": 1, "quantity": "speed",   (optional, see below)
 *                  "axis": "z", "position_m": p, "max_pixels": 256 },
 *     "device": { "index": -1, "uuid": "GPU-..." }      (optional)
 *   }
 *
 * Geometry. Every "stl" must be a closed mesh. Its cells are those whose
 * centre lies inside it, plus, where the part is thinner than one cell
 * (a sheet, a motor bell, a sharp edge, a part smaller than a cell), every
 * cell its surface crosses, so a thin wall stays a wall on a coarse grid
 * (foilcfd.h, "Geometry: how a body becomes cells"). The result's
 * bodies[i].geometry says which rule built each body:
 *   "voxel_rule": "inside" | "inside+surface", "thin_triangles": n,
 *   "surface_cells": n (included in "solid_cells"),
 * and "inside+surface" adds a warning: those walls stand one to two cells
 * thick, thicker than drawn. A body that still has no cell lies outside the
 * domain or is not closed, and the build is refused.
 *
 * Rotor models. A body with "rotor_model" has no STL: it is an actuator disk
 * or an actuator line (foilcfd.h, "Rotor models"). stl, scale, rotation_*,
 * translation_m and motion are refused on it; "rotor" gives its speed (rpm
 * or omega_rads, not 0: the sign is the spin), axis and point_m, and takes
 * no revoxelize_every.
 *   - "rotor_model": "disk", "disk": { "hub_radius_m": r0, "tip_radius_m": R,
 *       "radial": [[r_m, dT_dr_npm, dQ_dr_nmpm], ...],  (1 to 10000 rows, r
 *                                                        strictly increasing
 *                                                        within [r0, R])
 *       "thickness_cells": 2 }                          (optional, 1 to 8)
 *     The disk's speed is one number (its loading is one operating point).
 *   - "rotor_model": "line", "blades": B (1 to 16),
 *       "sections": [[r_m, chord_m, twist_deg], ...],   (2 to 1000 rows)
 *       "polar": { "cl_alpha_per_rad", "alpha0_deg", "cd0", "k",
 *                  "alpha_stall_deg", "cl_max" }        (all six required)
 *         or "polars": [ {...}, ... ]                   (one per section row),
 *       "epsilon_cells": 2, "tip_correction": false,    (optional)
 *       "update_every": 1, "points_per_blade": 0        (optional)
 *     The line's speed may be a table (a spin-up); its build speed is the
 *     table's value of largest magnitude, whose sign is the spin.
 * A rotor model reports thrust, torque and power like a resolved rotor, and
 * has no triangles (no surface-load file).
 *
 * history.every_s sets the load-sample interval in simulated time (rounded
 * to whole steps, at most 1e6 samples) and adds "load_history" to the
 * result: per-sample columns of every body's force and moment, every
 * rotor's thrust, torque and power, and the ground's force.
 *
 * Tables ("dynamic" runs). A table is [[t, value], ...]: times in seconds of
 * simulated time, from 0 up, strictly increasing, read piecewise-linearly
 * and held flat past either end; at most 10000 rows.
 *   - motion.speed_ms: the body's speed through still air. In the body's
 *     frame the inflow follows it (inflow_ms gives the direction, any
 *     non-zero length) and so does a moving ground, in proportion
 *     (ground.velocity_ms is the ground's velocity when the speed is
 *     |inflow_ms|, so a ground equal to inflow_ms is the road under a car).
 *     Values 0 to 1000 m/s; the time step is built for the table's largest.
 *   - motion.yaw_deg: the inflow turned about the tunnel's up (+y),
 *     right-handed, so the air meets the body at the table's angle: a car's
 *     sideslip as it turns, seen from the car (foilcfd_set_inflow_yaw). The
 *     inlet runs at speed (cos, 0, -sin) and a moving ground turns with it.
 *     Values within +-45 degrees (FOILCFD_MAX_INFLOW_YAW_DEG); needs a
 *     non-zero inflow_ms and domain.side_walls "periodic" (the cross flow
 *     leaves through one side and comes in through the other). Alone or with
 *     speed_ms; history rows then carry "yaw_deg".
 *   - rotor.rpm / rotor.omega_rads may be a table instead of a number (a
 *     spin-up). Values within +-1e6 rpm; the rotor is built for the largest
 *     magnitude, and its sign may change.
 *   - bodies[i].motion: a prescribed rigid motion the library follows step
 *     by step (foilcfd.h, "Moving bodies"): rotation_deg turns the body about
 *     axis through point_m (a pitch sweep, a pitching or flapping section, a
 *     control surface about its hinge line), translation slides it along up
 *     to three directions (a plunge), each a table or a sine { "mean",
 *     "amplitude", "frequency_hz", "phase_deg" } (degrees for the rotation,
 *     metres for a translation; mean and phase optional). Angles and offsets
 *     are relative to the placed pose; the body is built at the schedule's
 *     t = 0 pose, which need not be the placed one. start_s holds the body
 *     at that pose until the schedule's clock starts; the startup ramp never
 *     scales it. History rows carry the pose: angle_deg,
 *     angular_velocity_degs, offset_m, velocity_ms and the moving moment
 *     point moment_ref_m. Values within +-3600 degrees and +-1e4 m.
 * Speeds are set every few steps (kMotionEvery); the library's startup ramp
 * still scales every speed while it runs (result "run.ramp_end_s").
 *
 * surface_loads: true writes one binary file per body with the load on each
 * STL triangle, averaged over the same window as the mean loads; the format
 * is docs/SURFACE_LOADS.md and the result's "surface_loads" lists the files.
 * { "frames": N } or { "every_s": T } also cuts that window into time frames,
 * one file per frame and body ("surface_load_frames", docs/SURFACE_LOADS.md,
 * "Time frames").
 *
 * field_frames writes the flow (speed and gauge pressure, block means,
 * binary16; with "velocity": true also the mean velocity, three binary16 per
 * cell) every every_s of simulated time, one file per frame; the format
 * is docs/FIELD_FRAMES.md and the result's "field_frames" lists the files.
 *
 * preview keeps one small picture of the run up to date while it runs, in
 * "<base>.preview.flv" beside the result (docs/LIVE.md, "Preview file"): a
 * plane of speed, pressure or vorticity (quantity) across grid axis "axis"
 * at the tunnel-frame coordinate position_m (default: through the first
 * rotor's point, else the bodies' middle), at most max_pixels (32 to 1024) a
 * side, the bodies' loads and, when surface_loads is on, the pressure on
 * every triangle. It is rewritten (temporary and rename) at most once every
 * every_s seconds of wall time (0.1 to 60), at the chunk boundaries the run
 * has anyway, and once at the end; it only reads the solver, so a run with
 * a preview gives the same numbers as one without. The result's "preview"
 * names the file. foilcfd_live takes the same block as its first plane.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "foilcfd/foilcfd.h"
#include "foilcfd_case.h"
#include "live_frames.h"
#include "json_lite.h"

namespace fs = std::filesystem;
using foilcfd::json::Value;
using namespace foilcfd::cases; // the shared case parser (foilcfd_case.h)

namespace {

/// @brief Per-sample loads of one body.
struct Sample {
    double force[3] = {0, 0, 0};
    double moment[3] = {0, 0, 0};
    double thrust = 0.0, torque = 0.0, power = 0.0;
    // ---- a body on a prescribed motion: its pose at the sample ----
    bool   scheduled = false;
    double angleDeg = 0.0, rateDegS = 0.0;   ///< theta and theta' [deg, deg/s].
    double offset[3] = {0, 0, 0};            ///< d, world [m].
    double velocity[3] = {0, 0, 0};          ///< d', world [m/s].
    double ref[3] = {0, 0, 0};               ///< The moment point at the sample, world [m].
};

/// @brief Mean of the samples from index @p from on.
Sample meanFrom(const std::vector<Sample>& s, std::size_t from) {
    Sample m;
    if (from >= s.size()) return m;
    const double n = static_cast<double>(s.size() - from);
    for (std::size_t i = from; i < s.size(); ++i) {
        for (int k = 0; k < 3; ++k) {
            m.force[k] += s[i].force[k] / n;
            m.moment[k] += s[i].moment[k] / n;
        }
        m.thrust += s[i].thrust / n;
        m.torque += s[i].torque / n;
        m.power += s[i].power / n;
    }
    return m;
}

/// @brief Sums written to the result beside each surface-load file.
struct SurfaceSummary {
    std::size_t triangles = 0;
    double pressure[3] = {0, 0, 0};
    double shear[3] = {0, 0, 0};
};

/// @brief Write one body's surface-load file (docs/SURFACE_LOADS.md) from
/// the summed snapshots, through a temporary and a rename.
SurfaceSummary writeSurfaceFile(foilcfd_sim* sim, int32_t body, const BodySpec& spec, const fs::path& file,
                                const std::vector<double>& sum, std::size_t samples, double from, double to,
                                int64_t unmapped, double density) {
    SurfaceSummary out;
    const std::size_t nt = sum.size() / 3;
    out.triangles = nt;
    std::vector<float> tris(nt * 9);
    if (nt > 0) check(foilcfd_get_triangles(sim, body, tris.data(), tris.size()), sim, "triangles");
    foilcfd_rotor_loads r{};
    if (spec.rotor) check(foilcfd_get_rotor_loads(sim, body, &r), sim, "rotor loads");
    std::string buf;
    buf.reserve(128 + 52 * nt);
    buf.append("FOILSL01", 8);
    put<std::uint32_t>(buf, 1);
    put<std::uint32_t>(buf, 128);
    put<std::uint64_t>(buf, nt);
    put<std::uint32_t>(buf, static_cast<std::uint32_t>(body));
    put<std::uint32_t>(buf, spec.rotor ? 1u : 0u);
    put<double>(buf, from);
    put<double>(buf, to);
    put<std::uint32_t>(buf, static_cast<std::uint32_t>(samples));
    put<std::uint32_t>(buf, 52);
    put<double>(buf, spec.rotor ? r.omega_rads : 0.0);
    double ax[3] = {0, 0, 0}, pt[3] = {0, 0, 0};
    if (spec.rotor) {
        const double n = std::sqrt(spec.axis[0] * spec.axis[0] + spec.axis[1] * spec.axis[1]
                                   + spec.axis[2] * spec.axis[2]);
        for (int k = 0; k < 3; ++k) { ax[k] = n > 0.0 ? spec.axis[k] / n : 0.0; pt[k] = spec.point[k]; }
    }
    for (double v : ax) put<double>(buf, v);
    for (double v : pt) put<double>(buf, v);
    put<double>(buf, density);
    put<std::uint32_t>(buf, static_cast<std::uint32_t>(std::min<int64_t>(unmapped, 0xffffffffLL)));
    put<std::uint32_t>(buf, 0);
    const double inv = samples > 0 ? 1.0 / static_cast<double>(samples) : 0.0;
    for (std::size_t t = 0; t < nt; ++t) {
        const float* v = &tris[9 * t];
        const double e1[3] = {double(v[3]) - v[0], double(v[4]) - v[1], double(v[5]) - v[2]};
        const double e2[3] = {double(v[6]) - v[0], double(v[7]) - v[1], double(v[8]) - v[2]};
        double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        const double area = 0.5 * len;
        for (double& c : n) c = len > 0.0 ? c / len : 0.0;
        double F[3], P[3], S[3];
        for (int k = 0; k < 3; ++k) F[k] = sum[3 * t + k] * inv;
        const double fn = F[0] * n[0] + F[1] * n[1] + F[2] * n[2];
        for (int k = 0; k < 3; ++k) {
            P[k] = fn * n[k];          // zero for a zero normal: all of F is shear
            S[k] = F[k] - P[k];
            out.pressure[k] += P[k];
            out.shear[k] += S[k];
        }
        for (int k = 0; k < 3; ++k) put<float>(buf, static_cast<float>((double(v[k]) + v[3 + k] + v[6 + k]) / 3.0));
        for (double c : n) put<float>(buf, static_cast<float>(c));
        put<float>(buf, static_cast<float>(area));
        for (double c : P) put<float>(buf, static_cast<float>(c));
        for (double c : S) put<float>(buf, static_cast<float>(c));
    }
    fs::path tmp = file;
    tmp += ".part";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) throw RunError("cannot write the surface-load file " + utf8(file));
        f.write(buf.data(), static_cast<std::streamsize>(buf.size()));
        if (!f) throw RunError("cannot write the surface-load file " + utf8(file));
    }
    std::error_code ec;
    fs::rename(tmp, file, ec);
    if (ec) throw RunError("cannot write the surface-load file " + utf8(file) + ": " + ec.message());
    return out;
}

/// @brief Frame file name suffix: ".f" and the index in four digits.
std::string frameTag(std::int64_t index) {
    char buf[32];
    std::snprintf(buf, sizeof buf, ".f%04lld", static_cast<long long>(index));
    return buf;
}

/// @brief Write one flow frame (docs/FIELD_FRAMES.md, FOILFF01) from the
/// library's block means. @p vel and @p pres are scratch, reused.
/// @param velocity Also write velocity_ms (three binary16 per cell, the
///                 tunnel frame), the case's field_frames.velocity.
/// @param dims     Receives the frame grid {nx, ny, nz}.
void writeFieldFrame(foilcfd_sim* sim, const fs::path& file, int downsample, bool velocity, std::uint32_t index,
                     double t, std::int64_t step, const foilcfd_info& info, const foilcfd_config& cfg,
                     std::vector<float>& vel, std::vector<float>& pres, std::int32_t dims[3]) {
    // ---- block means from the library ---------------------------------------
    const std::size_t n = static_cast<std::size_t>(info.nx / downsample)
                          * static_cast<std::size_t>(info.ny / downsample)
                          * static_cast<std::size_t>(info.nz / downsample);
    vel.resize(3 * n);
    pres.resize(n);
    check(foilcfd_read_field_blocks(sim, FOILCFD_FIELD_VELOCITY, downsample, vel.data(), vel.size(), dims), sim,
          "field frame (velocity)");
    check(foilcfd_read_field_blocks(sim, FOILCFD_FIELD_PRESSURE, downsample, pres.data(), pres.size(), nullptr),
          sim, "field frame (pressure)");

    // ---- header (256 bytes) -----------------------------------------------------
    // Speed and pressure always; the velocity's three components on request.
    const std::uint32_t quantities = velocity ? 3u : 2u;
    std::string buf;
    buf.reserve(256 + 40 * quantities + (velocity ? 10 : 4) * n);
    buf.append("FOILFF01", 8);
    put<std::uint32_t>(buf, 1);   // version
    put<std::uint32_t>(buf, 256); // header_bytes
    for (int k = 0; k < 3; ++k) put<std::uint32_t>(buf, static_cast<std::uint32_t>(dims[k]));
    put<std::uint32_t>(buf, quantities); // quantity_count
    put<std::uint32_t>(buf, 1); // value_type: binary16
    put<std::uint32_t>(buf, static_cast<std::uint32_t>(downsample));
    put<std::uint32_t>(buf, static_cast<std::uint32_t>(info.nx));
    put<std::uint32_t>(buf, static_cast<std::uint32_t>(info.ny));
    put<std::uint32_t>(buf, static_cast<std::uint32_t>(info.nz));
    put<std::uint32_t>(buf, index);
    put<double>(buf, t);
    for (int k = 0; k < 3; ++k) put<double>(buf, cfg.domain_origin_m[k]);
    put<double>(buf, info.cell_size_m * downsample);
    for (int k = 0; k < 9; ++k) put<double>(buf, info.world_to_tunnel[k]);
    put<double>(buf, cfg.air_density_kgm3);
    put<std::uint64_t>(buf, static_cast<std::uint64_t>(step));
    buf.append(72, '\0'); // reserved

    // ---- quantity table (40 bytes each) --------------------------------------------
    const struct { const char* name; std::uint32_t components; } table[3] = {
        {"speed_ms", 1}, {"pressure_pa", 1}, {"velocity_ms", 3}};
    for (std::uint32_t k = 0; k < quantities; ++k) {
        char field[32] = {};
        std::snprintf(field, sizeof field, "%s", table[k].name);
        buf.append(field, sizeof field);
        put<std::uint32_t>(buf, table[k].components); // components
        put<std::uint32_t>(buf, 0);                   // reserved
    }

    // ---- data: speed, then pressure, x fastest ------------------------------------
    for (std::size_t i = 0; i < n; ++i) {
        const float u = vel[3 * i], v = vel[3 * i + 1], w = vel[3 * i + 2];
        const float s = std::sqrt(u * u + v * v + w * w); // NaN stays NaN
        put<std::uint16_t>(buf, toHalf(s));
    }
    for (std::size_t i = 0; i < n; ++i) put<std::uint16_t>(buf, toHalf(pres[i]));
    // ---- velocity: u, v, w per cell (interleaved, as NVF stores a vector),
    //      tunnel frame; a cell with no fluid keeps the NaN the library gave
    if (velocity)
        for (std::size_t i = 0; i < 3 * n; ++i) put<std::uint16_t>(buf, toHalf(vel[i]));
    writeFileAtomic(file, buf, "field frame");
}

/// @brief Run one case and fill @p result. Throws CaseError / RunError.
/// @param surfaceBase Path the surface-load files are named from
///        ("<base>.body<i>.fsl").
void runCase(const fs::path& casePath, const fs::path& surfaceBase, bool quiet, Value& result) {
    // ---- parse (foilcfd_case.h: the parser foilcfd_live shares) -------------
    CaseSpec spec;
    parseCase(casePath, spec);
    // The names the rest of this function has always used, bound to the spec.
    const Value& c = spec.root;
    foilcfd_config& cfg = spec.cfg;
    std::vector<BodySpec>& specs = spec.specs;
    const bool groundOn = spec.groundOn;
    const double* groundVel = spec.groundVel;
    const Table& speedTable = spec.speedTable;
    const Table& yawTable = spec.yawTable;
    const double inflowLen = spec.inflowLen;
    const Value* run = spec.run;
    const Value* stepsV = spec.stepsV;
    const Value* timeV = spec.timeV;
    const double maxSteps = spec.maxSteps;
    const double avgFrac = spec.avgFrac;
    const bool surfaceLoads = spec.surfaceLoads;
    const std::int64_t surfFramesN = spec.surfFramesN;
    const double surfFramesEvery = spec.surfFramesEvery;
    const bool surfFrames = spec.surfFrames;
    const double historyEvery = spec.historyEvery;
    const double fieldEvery = spec.fieldEvery;
    const int fieldDown = spec.fieldDown;

    // ---- library: the scene, then this function owns the handle ------------
    foilcfd_sim* sim = createSim(spec);
    // RAII close so every exit path frees the device memory.
    struct Closer { foilcfd_sim* s; ~Closer() { foilcfd_destroy(s); } } closer{sim};

    // Build first (step 0) so the time step is known for sim_time_s.
    check(foilcfd_step(sim, 0), sim, "build");
    foilcfd_info info{};
    info.struct_size = sizeof(info);
    check(foilcfd_get_info(sim, &info), sim, "info");
    double totalD = stepsV ? num(*stepsV, "run.steps") : std::ceil(num(*timeV, "run.sim_time_s") / info.time_step_s);
    if (!(totalD >= 1.0)) throw CaseError("the run is shorter than one step");
    if (totalD != std::floor(totalD)) throw CaseError("run.steps must be a whole number");
    if (totalD > maxSteps)
        throw CaseError("the run needs " + std::to_string(static_cast<long long>(totalD))
                        + " steps, over run.max_steps (" + std::to_string(static_cast<long long>(maxSteps))
                        + "); raise max_steps or shorten the run");
    const auto total = static_cast<int64_t>(totalD);
    int64_t every = std::max<int64_t>(1, total / 200);
    if (const Value* se = run->find("sample_every")) {
        const double v = num(*se, "run.sample_every");
        if (v != std::floor(v) || v < 1) throw CaseError("run.sample_every must be a whole number of 1 or more");
        every = static_cast<int64_t>(v);
    }
    if (historyEvery > 0.0) {
        // Whole steps, at least one; bounded so the result stays readable.
        const double steps = std::max(1.0, std::round(historyEvery / info.time_step_s));
        if (static_cast<double>(total) / steps > static_cast<double>(kMaxHistorySamples))
            throw CaseError("history.every_s gives more than " + std::to_string(kMaxHistorySamples)
                            + " load samples over this run; give a longer interval");
        every = static_cast<int64_t>(steps);
    }
    // Field frames: every fieldStep steps from fieldStep on (docs/FIELD_FRAMES.md).
    std::int64_t fieldStep = 0, fieldNext = 0;
    if (fieldDown > 0) {
        if (fieldDown > std::min({info.nx, info.ny, info.nz}))
            throw CaseError("field_frames.downsample is larger than the smallest grid dimension");
        fieldStep = static_cast<std::int64_t>(std::max(1.0, std::round(fieldEvery / info.time_step_s)));
        if (total / fieldStep > kMaxFrames)
            throw CaseError("field_frames.every_s gives more than " + std::to_string(kMaxFrames)
                            + " frames over this run; give a longer interval");
        fieldNext = fieldStep <= total ? fieldStep : 0; // 0: no frame left
    }

    // ---- motion ------------------------------------------------------------------
    const std::size_t nb = specs.size();
    // A body on a prescribed motion is followed by the library itself, step
    // by step (foilcfd_set_body_motion); only the tables the runner sets
    // (speed, yaw, rotor speed) make a run "dynamic" here.
    const bool dynamic = speedTable.on() || yawTable.on() || std::any_of(specs.begin(), specs.end(), [](const BodySpec& b) {
        return b.omegaTable.t.size() > 1;
    });
    const bool anyScheduled = std::any_of(specs.begin(), specs.end(), [](const BodySpec& b) { return b.scheduled; });
    double groundUnit[3] = {0, 0, 0}; // ground velocity per m/s of speed
    if (speedTable.on())
        for (int q = 0; q < 3; ++q) groundUnit[q] = groundVel[q] / inflowLen;
    // Sets every table's value for the chunk that starts at @p t0 and ends
    // at @p t1 (the time step is fixed, so both are known up front).
    auto applyMotion = [&](double t0, double t1) {
        const double tm = 0.5 * (t0 + t1);
        if (speedTable.on()) {
            const double v = speedTable.at(tm);
            check(foilcfd_set_inflow_speed(sim, v), sim, "inflow speed");
            if (groundOn) {
                double g[3];
                for (int q = 0; q < 3; ++q) g[q] = groundUnit[q] * v;
                check(foilcfd_set_ground(sim, 1, g), sim, "ground speed");
            }
        }
        // The inflow's yaw at the chunk's middle, as the speed (the library
        // turns a moving ground with it).
        if (yawTable.on()) check(foilcfd_set_inflow_yaw(sim, yawTable.at(tm)), sim, "inflow yaw");
        for (std::size_t i = 0; i < nb; ++i) {
            const BodySpec& b = specs[i];
            if (b.rotor && b.omegaTable.t.size() > 1) {
                check(foilcfd_set_rotor_speed(sim, static_cast<int32_t>(i), b.omegaTable.at(tm)), sim,
                      "rotor speed");
            }
        }
    };

    // ---- surface loads: arm, and know the averaging window up front ---------------
    const std::int64_t nSamplesPlanned = (total + every - 1) / every;
    const std::size_t fromPlanned = static_cast<std::size_t>(nSamplesPlanned)
        - std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(avgFrac * static_cast<double>(nSamplesPlanned))));
    std::vector<std::vector<double>> surfSum(surfaceLoads ? nb : 0);
    std::vector<std::vector<double>> surfOne(surfaceLoads ? nb : 0);
    std::vector<int64_t> surfMiss(surfaceLoads ? nb : 0, 0);
    std::size_t surfSamples = 0;
    double surfFrom = 0.0, surfTo = 0.0;
    // Time frames: the window's W samples cut into consecutive runs; frameLast[k]
    // is the last window sample of frame k (docs/SURFACE_LOADS.md, "Time frames").
    const std::size_t window = static_cast<std::size_t>(nSamplesPlanned) - fromPlanned;
    std::vector<std::size_t> frameLast;
    if (surfFrames) {
        if (surfFramesN > 0) {
            if (static_cast<std::size_t>(surfFramesN) > window)
                throw CaseError("surface_loads.frames is " + std::to_string(surfFramesN) + ", more than the "
                                + std::to_string(window) + " load samples of the averaging window");
            const auto N = static_cast<std::size_t>(surfFramesN);
            for (std::size_t k = 0; k < N; ++k) frameLast.push_back((k + 1) * window / N - 1);
        } else {
            const double interval = static_cast<double>(every) * info.time_step_s;
            const auto m = static_cast<std::size_t>(std::max(1.0, std::round(surfFramesEvery / interval)));
            const std::size_t count = (window + m - 1) / m;
            if (count > static_cast<std::size_t>(kMaxFrames))
                throw CaseError("surface_loads.every_s gives more than " + std::to_string(kMaxFrames)
                                + " frames; give a longer interval");
            for (std::size_t k = 0; k < count; ++k) frameLast.push_back(std::min((k + 1) * m, window) - 1);
        }
    }
    std::vector<std::vector<double>> frameSum(surfFrames ? nb : 0);
    std::vector<int64_t> frameMiss(surfFrames ? nb : 0, 0);
    std::size_t frameIndex = 0, frameSamples = 0;
    double frameFrom = 0.0;
    Value surfaceFrames = Value::array();
    for (std::size_t i = 0; i < surfSum.size(); ++i) {
        if (specs[i].model != kSpecStl) continue; // a rotor model has no triangles
        foilcfd_body_info bi{};
        check(foilcfd_get_body_info(sim, static_cast<int32_t>(i), &bi), sim, "body info");
        const auto nt = static_cast<std::size_t>(bi.triangles);
        surfSum[i].assign(nt * 3, 0.0);
        surfOne[i].assign(nt * 3, 0.0);
        int64_t miss = 0;
        // The first read arms the body: every step call then measures its
        // last two steps, the pair the loads are averaged over.
        check(foilcfd_get_surface_forces(sim, static_cast<int32_t>(i), surfOne[i].data(), surfOne[i].size(), &miss),
              sim, "surface forces");
        if (surfFrames) frameSum[i].assign(nt * 3, 0.0);
    }

    // ---- stepping with load samples ------------------------------------------
    std::vector<std::vector<Sample>> hist(nb);
    std::vector<Sample> groundHist;
    std::vector<int64_t> sampleSteps;
    Value history = Value::array();
    int64_t done = 0;
    const double dt = info.time_step_s;
    Value fieldList = Value::array();
    std::vector<float> fieldVel, fieldPres;
    std::int32_t fieldDims[3] = {0, 0, 0};
    std::int64_t fieldCount = 0;

    // ---- preview: the newest small picture of the run in one file beside the
    //      result (docs/LIVE.md, "Preview file"). Read-only on the solver, at
    //      the chunk boundaries the run has anyway, so the results do not move.
    const fs::path previewFile = fs::path(surfaceBase.native() + fs::path(".preview.flv").native());
    foilcfd::live::Slice pvSlice;
    std::vector<foilcfd::live::Surface> pvSurfaces;
    std::vector<std::uint16_t> pvPixels;
    std::string pvPayload, pvFile;
    std::string pvHello;
    foilcfd::live::FrameStats pvStats;
    double pvNext = 0.0, pvStepsAt = 0.0, pvWallAt = 0.0;
    bool pvWarned = false; // a skipped picture is said once, not every second
    const auto wallNow = [] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    if (spec.preview.on) {
        pvSlice.axis = spec.preview.axis;
        pvSlice.quantity = spec.preview.quantity;
        pvSlice.maxPixels = spec.preview.maxPixels;
        const double pos = spec.preview.hasPosition ? spec.preview.positionM
                                                    : foilcfd::live::defaultPosition(sim, spec, info, pvSlice.axis);
        foilcfd::live::placeSlice(pvSlice, info, cfg, pos);
        // Pressure per triangle only where the run measures surfaces anyway.
        if (surfaceLoads)
            for (std::size_t i = 0; i < nb; ++i) {
                if (specs[i].model != kSpecStl) continue;
                pvSurfaces.emplace_back();
                foilcfd::live::loadSurface(sim, static_cast<int32_t>(i), pvSurfaces.back(), false);
            }
        pvHello = foilcfd::live::helloJson(spec, info, pvSlice, pvSurfaces, true);
        pvWallAt = wallNow();
        pvNext = pvWallAt; // the first picture after the first chunk
    }
    // Writes the preview file: the hello, then the newest frame.
    const auto writePreview = [&](std::int64_t stepNow) {
        const double w = wallNow();
        if (w > pvWallAt) pvStats.stepsPerS = static_cast<double>(stepNow - pvStepsAt) / (w - pvWallAt);
        pvStepsAt = static_cast<double>(stepNow);
        pvWallAt = w;
        pvStats.flags = foilcfd::live::kFlagPreview;
        pvStats.inflowMs = speedTable.on() ? speedTable.at(static_cast<double>(stepNow) * info.time_step_s) : inflowLen;
        foilcfd::live::buildFrame(sim, spec, info, pvSlice, pvPixels, pvSurfaces, pvStats, pvPayload);
        pvFile.clear();
        foilcfd::live::appendMessage(pvFile, foilcfd::live::kKindHello, pvHello, 0);
        foilcfd::live::appendMessage(pvFile, foilcfd::live::kKindFrame, pvPayload, pvStats.index + 1);
        ++pvStats.index;
        // A preview is something to look at, never a reason to lose the run:
        // a write the system refuses (a viewer holding the file open on
        // Windows blocks the rename) skips this picture, said once.
        try {
            writeFileAtomic(previewFile, pvFile, "preview file");
        } catch (const RunError& e) {
            if (!pvWarned && !quiet) std::fprintf(stderr, "[foilcfd] preview skipped: %s\n", e.what());
            pvWarned = true;
        }
    };
    while (done < total) {
        const int64_t k = std::min(every, total - done);
        // Motion runs in short chunks inside the sample interval; a chunk
        // also ends at a field frame's step.
        for (int64_t inner = 0; inner < k;) {
            int64_t c = dynamic ? std::min<int64_t>(kMotionEvery, k - inner) : k - inner;
            if (fieldNext > 0) c = std::min<int64_t>(c, fieldNext - (done + inner)); // fieldNext > done + inner
            if (dynamic)
                applyMotion(static_cast<double>(done + inner) * dt, static_cast<double>(done + inner + c) * dt);
            check(foilcfd_step(sim, c), sim, "step");
            inner += c;
            // ---- a preview picture when one is due (wall clock) ----
            if (spec.preview.on && wallNow() >= pvNext) {
                writePreview(done + inner);
                pvNext = wallNow() + spec.preview.everyS;
            }
            if (fieldNext > 0 && done + inner == fieldNext) {
                // ---- a flow frame at this step ----
                const fs::path file =
                    fs::path(surfaceBase.native() + fs::path(".field" + frameTag(fieldCount) + ".fff").native());
                writeFieldFrame(sim, file, fieldDown, spec.fieldVelocity, static_cast<std::uint32_t>(fieldCount),
                                static_cast<double>(fieldNext) * dt, fieldNext, info, cfg, fieldVel, fieldPres,
                                fieldDims);
                Value fr = Value::object();
                fr.set("index", Value::number(static_cast<double>(fieldCount)));
                fr.set("t_s", Value::number(static_cast<double>(fieldNext) * dt));
                fr.set("step", Value::number(static_cast<double>(fieldNext)));
                fr.set("file", Value::string(utf8(file.filename())));
                fieldList.push(std::move(fr));
                ++fieldCount;
                fieldNext += fieldStep;
                if (fieldNext > total) fieldNext = 0;
            }
        }
        done += k;
        Value row = Value::object();
        row.set("step", Value::number(static_cast<double>(done)));
        row.set("time_s", Value::number(static_cast<double>(done) * dt));
        if (speedTable.on()) row.set("speed_ms", Value::number(speedTable.at(static_cast<double>(done) * dt)));
        if (yawTable.on())
            row.set("yaw_deg", Value::number(yawTable.at(static_cast<double>(done) * dt) * 180.0 / 3.14159265358979323846));
        Value rowBodies = Value::array();
        for (std::size_t i = 0; i < nb; ++i) {
            foilcfd_loads l{};
            check(foilcfd_get_loads(sim, static_cast<int32_t>(i), &l), sim, "loads");
            Sample s;
            for (int q = 0; q < 3; ++q) { s.force[q] = l.force_n[q]; s.moment[q] = l.moment_nm[q]; }
            Value rb = Value::object();
            rb.set("force_n", arr3(l.force_n));
            rb.set("moment_nm", arr3(l.moment_nm));
            if (specs[i].rotor) {
                foilcfd_rotor_loads r{};
                check(foilcfd_get_rotor_loads(sim, static_cast<int32_t>(i), &r), sim, "rotor loads");
                s.thrust = r.thrust_n; s.torque = r.torque_nm; s.power = r.shaft_power_w;
                rb.set("thrust_n", Value::number(r.thrust_n));
                rb.set("torque_nm", Value::number(r.torque_nm));
                rb.set("shaft_power_w", Value::number(r.shaft_power_w));
                rb.set("omega_rads", Value::number(r.omega_rads));
            }
            if (specs[i].scheduled) {
                // ---- the prescribed motion's pose at this sample: the replay
                //      moves the part by it, the loads are read against it ----
                foilcfd_body_motion_state ms{};
                ms.struct_size = sizeof(ms);
                check(foilcfd_get_body_motion(sim, static_cast<int32_t>(i), &ms), sim, "body motion");
                s.scheduled = true;
                s.angleDeg = ms.angle_rad * 180.0 / 3.14159265358979323846;
                s.rateDegS = ms.angular_velocity_rads * 180.0 / 3.14159265358979323846;
                for (int q = 0; q < 3; ++q) {
                    s.offset[q] = ms.offset_m[q];
                    s.velocity[q] = ms.velocity_ms[q];
                    s.ref[q] = ms.moment_ref_m[q];
                }
                rb.set("angle_deg", Value::number(s.angleDeg));
                rb.set("angular_velocity_degs", Value::number(s.rateDegS));
                rb.set("offset_m", arr3(s.offset));
                rb.set("velocity_ms", arr3(s.velocity));
                rb.set("moment_ref_m", arr3(s.ref));
            }
            hist[i].push_back(s);
            rowBodies.push(std::move(rb));
        }
        row.set("bodies", std::move(rowBodies));
        if (groundOn) {
            foilcfd_loads l{};
            check(foilcfd_get_loads(sim, FOILCFD_BODY_GROUND, &l), sim, "ground loads");
            Sample s;
            for (int q = 0; q < 3; ++q) s.force[q] = l.force_n[q];
            groundHist.push_back(s);
            row.set("ground_force_n", arr3(l.force_n));
        }
        // Surface loads inside the averaging window.
        if (surfaceLoads && sampleSteps.size() >= fromPlanned) {
            const double now = static_cast<double>(done) * dt;
            if (surfFrames && frameSamples == 0) frameFrom = now;
            for (std::size_t i = 0; i < nb; ++i) {
                if (specs[i].model != kSpecStl) continue; // no triangles
                int64_t miss = 0;
                check(foilcfd_get_surface_forces(sim, static_cast<int32_t>(i), surfOne[i].data(),
                                                 surfOne[i].size(), &miss),
                      sim, "surface forces");
                for (std::size_t q = 0; q < surfOne[i].size(); ++q) surfSum[i][q] += surfOne[i][q];
                surfMiss[i] = std::max(surfMiss[i], miss);
                if (surfFrames) {
                    for (std::size_t q = 0; q < surfOne[i].size(); ++q) frameSum[i][q] += surfOne[i][q];
                    frameMiss[i] = std::max(frameMiss[i], miss);
                }
            }
            if (surfSamples == 0) surfFrom = now;
            surfTo = now;
            ++surfSamples;
            // ---- a surface-load frame closes on its last window sample ----
            if (surfFrames) {
                ++frameSamples;
                const std::size_t j = sampleSteps.size() - fromPlanned; // this sample in the window
                if (frameIndex < frameLast.size() && j == frameLast[frameIndex]) {
                    Value files = Value::array();
                    for (std::size_t i = 0; i < nb; ++i) {
                        if (specs[i].model != kSpecStl) continue;
                        const fs::path file = fs::path(surfaceBase.native()
                                                       + fs::path(".body" + std::to_string(i)
                                                                  + frameTag(static_cast<std::int64_t>(frameIndex))
                                                                  + ".fsl").native());
                        writeSurfaceFile(sim, static_cast<int32_t>(i), specs[i], file, frameSum[i], frameSamples,
                                         frameFrom, now, frameMiss[i], cfg.air_density_kgm3);
                        Value f = Value::object();
                        f.set("body", Value::number(static_cast<double>(i)));
                        f.set("file", Value::string(utf8(file.filename())));
                        files.push(std::move(f));
                        std::fill(frameSum[i].begin(), frameSum[i].end(), 0.0);
                        frameMiss[i] = 0;
                    }
                    Value fr = Value::object();
                    fr.set("index", Value::number(static_cast<double>(frameIndex)));
                    fr.set("t_s", Value::number(0.5 * (frameFrom + now)));
                    fr.set("from_time_s", Value::number(frameFrom));
                    fr.set("to_time_s", Value::number(now));
                    fr.set("samples", Value::number(static_cast<double>(frameSamples)));
                    fr.set("files", std::move(files));
                    surfaceFrames.push(std::move(fr));
                    ++frameIndex;
                    frameSamples = 0;
                }
            }
        }
        history.push(std::move(row));
        sampleSteps.push_back(done);
        if (!quiet) {
            std::fprintf(stderr, "[foilcfd] step %lld/%lld (%.1f%%)", static_cast<long long>(done),
                         static_cast<long long>(total), 100.0 * static_cast<double>(done) / static_cast<double>(total));
            if (nb > 0)
                std::fprintf(stderr, " %s F=(%.4g, %.4g, %.4g) N", specs[0].name.c_str(), hist[0].back().force[0],
                             hist[0].back().force[1], hist[0].back().force[2]);
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
    }

    // ---- the last picture shows the run's end ----
    if (spec.preview.on) writePreview(total);

    // ---- result ----------------------------------------------------------------
    check(foilcfd_get_info(sim, &info), sim, "info");
    const std::size_t nSamples = sampleSteps.size();
    const std::size_t from = nSamples - std::max<std::size_t>(1, static_cast<std::size_t>(
                                                                    std::ceil(avgFrac * static_cast<double>(nSamples))));
    result.set("ok", Value::boolean(true));
    if (const Value* nm = c.find("name"); nm && nm->isString()) result.set("name", Value::string(nm->s));
    Value units = Value::object();
    units.set("length", Value::string("m"));
    units.set("time", Value::string("s"));
    units.set("velocity", Value::string("m/s"));
    units.set("force", Value::string("N"));
    units.set("moment", Value::string("N m"));
    units.set("power", Value::string("W"));
    units.set("angular_velocity", Value::string("rad/s"));
    units.set("frame", Value::string("world (the case's own axes)"));
    result.set("units", std::move(units));

    Value run_ = Value::object();
    run_.set("steps", Value::number(static_cast<double>(info.steps)));
    run_.set("sim_time_s", Value::number(info.sim_time_s));
    run_.set("time_step_s", Value::number(info.time_step_s));
    run_.set("cell_size_m", Value::number(info.cell_size_m));
    Value cellsOut = Value::array();
    cellsOut.push(Value::number(info.nx));
    cellsOut.push(Value::number(info.ny));
    cellsOut.push(Value::number(info.nz));
    run_.set("cells", std::move(cellsOut));
    run_.set("reference_speed_ms", Value::number(info.reference_speed_ms));
    run_.set("reference_length_m", Value::number(info.reference_length_m));
    run_.set("tau", Value::number(info.tau));
    run_.set("tau_clamped", Value::boolean(info.tau_clamped != 0));
    run_.set("reynolds_target", Value::number(info.reynolds_target));
    run_.set("reynolds_effective", Value::number(info.reynolds_effective));
    run_.set("mlups", Value::number(info.mlups));
    run_.set("averaged_from_step", Value::number(nSamples ? static_cast<double>(sampleSteps[from]) : 0.0));
    run_.set("samples_averaged", Value::number(static_cast<double>(nSamples - from)));
    run_.set("device", Value::string(info.device_name));
    run_.set("wall_model", Value::boolean(info.wall_treatment == FOILCFD_WALLS_MODELLED));
    run_.set("dynamic", Value::boolean(dynamic));
    // Bodies on a prescribed motion (each body's "motion" block says how it ran).
    run_.set("moving_bodies", Value::boolean(anyScheduled));
    if (info.rotor_models > 0) {
        run_.set("rotor_models", Value::number(info.rotor_models));
        run_.set("rotor_model_cells", Value::number(static_cast<double>(info.rotor_model_cells)));
    }
    if (info.wall_treatment == FOILCFD_WALLS_MODELLED) {
        run_.set("wall_model_cells", Value::number(info.wall_model_cells));
        run_.set("wall_model_attached", Value::number(info.wall_model_active));
        run_.set("wall_yplus_mean", Value::number(info.wall_yplus_mean));
        run_.set("wall_yplus_max", Value::number(info.wall_yplus_max));
    }
    result.set("run", std::move(run_));

    Value warnings = Value::array();
    if (info.tau_clamped)
        warnings.push(Value::string("The target Reynolds number is out of reach at this cell size; "
                                    "the LES model carries the unresolved part (reynolds_effective)."));
    if (info.ramping)
        warnings.push(Value::string("The run ended inside the startup ramp; the loads are a transient."));
    // Below this tau the grid alone no longer resolves the flow next to a
    // wall (measured: see "Resolution" in foilcfd.h). With the wall model the
    // pressure loads and a moving ground measure right and only skin friction
    // on still surfaces stays an upper bound; plain bounce-back has nothing
    // carrying the wall layer, so its near-wall loads are qualitative.
    if (info.tau > 0.0 && info.tau < kResolvedTau) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.4f", info.tau);
        if (info.wall_treatment == FOILCFD_WALLS_MODELLED)
            warnings.push(Value::string(std::string("tau is ") + buf
                                        + ": the wall model carries the layer next to every wall. Pressure "
                                          "loads, a moving ground and rotor thrust are measured; skin friction "
                                          "on surfaces at rest reads high (a smooth floor in real air at 1 mm "
                                          "cells about ten times laminar theory), so treat friction-dominated "
                                          "loads as an upper bound."));
        else
            warnings.push(Value::string(std::string("tau is ") + buf
                                        + ", below 0.52, with plain bounce-back walls: friction, the ground's "
                                          "effect and other near-wall loads are qualitative. Turn wall_model on "
                                          "(the default), or raise tau with a finer cell, a higher lattice.speed "
                                          "(up to 0.12) or a higher viscosity."));
    }

    Value bodiesOut = Value::array();
    for (std::size_t i = 0; i < nb; ++i) {
        const BodySpec& s = specs[i];
        foilcfd_body_info bi{};
        check(foilcfd_get_body_info(sim, static_cast<int32_t>(i), &bi), sim, "body info");
        foilcfd_loads l{};
        check(foilcfd_get_loads(sim, static_cast<int32_t>(i), &l), sim, "loads");
        Value b = Value::object();
        b.set("name", Value::string(s.name));
        b.set("force_n", arr3(l.force_n));
        b.set("moment_nm", arr3(l.moment_nm));
        b.set("moment_ref_m", arr3(l.moment_ref_m));
        const Sample m = meanFrom(hist[i], from);
        Value mean = Value::object();
        mean.set("force_n", arr3(m.force));
        mean.set("moment_nm", arr3(m.moment));
        if (s.rotor) {
            foilcfd_rotor_loads r{};
            check(foilcfd_get_rotor_loads(sim, static_cast<int32_t>(i), &r), sim, "rotor loads");
            Value rot = Value::object();
            rot.set("thrust_n", Value::number(r.thrust_n));
            rot.set("torque_nm", Value::number(r.torque_nm));
            rot.set("shaft_power_w", Value::number(r.shaft_power_w));
            rot.set("omega_rads", Value::number(r.omega_rads));
            rot.set("rpm", Value::number(r.omega_rads * 60.0 / (2.0 * 3.14159265358979323846)));
            rot.set("revolutions", Value::number(r.angle_rad / (2.0 * 3.14159265358979323846)));
            rot.set("revoxelize_every", Value::number(r.revoxelize_every));
            rot.set("revoxelizations", Value::number(static_cast<double>(r.revoxelizations)));
            b.set("rotor", std::move(rot));
            mean.set("thrust_n", Value::number(m.thrust));
            mean.set("torque_nm", Value::number(m.torque));
            mean.set("shaft_power_w", Value::number(m.power));
        }
        b.set("mean", std::move(mean));
        if (s.scheduled) {
            // ---- what the library made of the prescribed motion ----
            foilcfd_body_motion_state ms{};
            ms.struct_size = sizeof(ms);
            check(foilcfd_get_body_motion(sim, static_cast<int32_t>(i), &ms), sim, "body motion");
            Value mo = Value::object();
            mo.set("max_surface_speed_ms", Value::number(ms.max_surface_speed_ms));
            mo.set("revoxelize_every", Value::number(ms.revoxelize_every));
            mo.set("revoxelizations", Value::number(static_cast<double>(ms.revoxelizations)));
            mo.set("refilled_cells", Value::number(static_cast<double>(ms.refilled_cells)));
            mo.set("start_s", Value::number(s.motionStart));
            mo.set("angle_deg", Value::number(ms.angle_rad * 180.0 / 3.14159265358979323846));
            mo.set("offset_m", arr3(ms.offset_m));
            b.set("motion", std::move(mo));
        }
        if (s.model != kSpecStl) {
            // A rotor model has no geometry to report.
            b.set("rotor_model", Value::string(s.model == kSpecDisk ? "disk" : "line"));
            bodiesOut.push(std::move(b));
            continue;
        }
        Value geo = Value::object();
        geo.set("triangles", Value::number(static_cast<double>(bi.triangles)));
        geo.set("open_edges", Value::number(static_cast<double>(bi.open_edges)));
        geo.set("solid_cells", Value::number(static_cast<double>(bi.solid_cells)));
        geo.set("odd_parity_rows", Value::number(bi.odd_parity_rows));
        // The voxel rule (foilcfd.h, "Geometry"): "inside" = cell centres
        // inside the surface only; "inside+surface" = the body has regions
        // thinner than a cell whose crossed cells were made solid too.
        const bool surfaced = bi.voxel_rule == FOILCFD_VOXEL_INSIDE_SURFACE;
        geo.set("voxel_rule", Value::string(surfaced ? "inside+surface" : "inside"));
        geo.set("thin_triangles", Value::number(bi.thin_triangles));
        geo.set("surface_cells", Value::number(static_cast<double>(bi.surface_cells)));
        b.set("geometry", std::move(geo));
        if (surfaced)
            warnings.push(Value::string(s.name + ": " + std::to_string(bi.thin_triangles)
                                        + " triangles bound material thinner than a cell; their "
                                          "crossed cells were made solid ("
                                        + std::to_string(bi.surface_cells)
                                        + " cells), so those walls stand one to two cells thick, "
                                          "thicker than drawn. A finer cell_size_m resolves them."));
        if (bi.open_edges > 0 || bi.odd_parity_rows > 0)
            warnings.push(Value::string(s.name + ": the STL is not watertight (" + std::to_string(bi.open_edges)
                                        + " open edges, " + std::to_string(bi.odd_parity_rows)
                                        + " leaky rays); the leaky rows were left as air."));
        bodiesOut.push(std::move(b));
    }
    result.set("bodies", std::move(bodiesOut));
    if (groundOn) {
        foilcfd_loads l{};
        check(foilcfd_get_loads(sim, FOILCFD_BODY_GROUND, &l), sim, "ground loads");
        Value g = Value::object();
        g.set("force_n", arr3(l.force_n));
        g.set("mean_force_n", arr3(meanFrom(groundHist, from).force));
        result.set("ground", std::move(g));
    }
    if (surfaceLoads) {
        Value files = Value::array();
        for (std::size_t i = 0; i < nb; ++i) {
            if (specs[i].model != kSpecStl) continue; // a rotor model has no triangles
            const fs::path file = fs::path(surfaceBase.native() + fs::path(".body" + std::to_string(i) + ".fsl").native());
            const SurfaceSummary sum = writeSurfaceFile(sim, static_cast<int32_t>(i), specs[i], file, surfSum[i],
                                                        surfSamples, surfFrom, surfTo, surfMiss[i],
                                                        cfg.air_density_kgm3);
            Value f = Value::object();
            f.set("body", Value::number(static_cast<double>(i)));
            f.set("name", Value::string(specs[i].name));
            f.set("file", Value::string(utf8(file.filename())));
            f.set("triangles", Value::number(static_cast<double>(sum.triangles)));
            f.set("samples", Value::number(static_cast<double>(surfSamples)));
            f.set("from_time_s", Value::number(surfFrom));
            f.set("to_time_s", Value::number(surfTo));
            f.set("pressure_force_n", arr3(sum.pressure));
            f.set("shear_force_n", arr3(sum.shear));
            f.set("unmapped_links", Value::number(static_cast<double>(surfMiss[i])));
            files.push(std::move(f));
            if (surfMiss[i] > 0)
                warnings.push(Value::string(specs[i].name + ": " + std::to_string(surfMiss[i])
                                            + " wall links found no triangle; their force is in no surface record."));
        }
        result.set("surface_loads", std::move(files));
        if (surfFrames) result.set("surface_load_frames", std::move(surfaceFrames));
    }
    if (historyEvery > 0.0) {
        // ---- load_history: one column per quantity, one entry per sample ----
        Value lh = Value::object();
        lh.set("every_s", Value::number(static_cast<double>(every) * dt));
        Value stepCol = Value::array(), timeCol = Value::array();
        for (const int64_t st : sampleSteps) {
            stepCol.push(Value::number(static_cast<double>(st)));
            timeCol.push(Value::number(static_cast<double>(st) * dt));
        }
        lh.set("step", std::move(stepCol));
        lh.set("time_s", std::move(timeCol));
        Value lhBodies = Value::array();
        for (std::size_t i = 0; i < nb; ++i) {
            Value hb = Value::object();
            hb.set("body", Value::number(static_cast<double>(i)));
            hb.set("name", Value::string(specs[i].name));
            Value fc = Value::array(), mc = Value::array();
            for (const Sample& sm : hist[i]) {
                fc.push(arr3(sm.force));
                mc.push(arr3(sm.moment));
            }
            hb.set("force_n", std::move(fc));
            hb.set("moment_nm", std::move(mc));
            if (specs[i].scheduled) {
                // ---- the motion's own columns: pose, rates and the moving moment point ----
                Value ac = Value::array(), rc = Value::array(), oc = Value::array(), vc = Value::array(),
                      fc2 = Value::array();
                for (const Sample& sm : hist[i]) {
                    ac.push(Value::number(sm.angleDeg));
                    rc.push(Value::number(sm.rateDegS));
                    oc.push(arr3(sm.offset));
                    vc.push(arr3(sm.velocity));
                    fc2.push(arr3(sm.ref));
                }
                hb.set("angle_deg", std::move(ac));
                hb.set("angular_velocity_degs", std::move(rc));
                hb.set("offset_m", std::move(oc));
                hb.set("velocity_ms", std::move(vc));
                hb.set("moment_ref_m", std::move(fc2));
            }
            if (specs[i].rotor) {
                Value tc = Value::array(), qc = Value::array(), pc = Value::array();
                for (const Sample& sm : hist[i]) {
                    tc.push(Value::number(sm.thrust));
                    qc.push(Value::number(sm.torque));
                    pc.push(Value::number(sm.power));
                }
                hb.set("thrust_n", std::move(tc));
                hb.set("torque_nm", std::move(qc));
                hb.set("shaft_power_w", std::move(pc));
            }
            lhBodies.push(std::move(hb));
        }
        lh.set("bodies", std::move(lhBodies));
        if (groundOn) {
            Value gc = Value::array();
            for (const Sample& sm : groundHist) gc.push(arr3(sm.force));
            lh.set("ground_force_n", std::move(gc));
        }
        result.set("load_history", std::move(lh));
    }
    if (fieldDown > 0) {
        // ---- field_frames: the grid and the files (docs/FIELD_FRAMES.md) ----
        Value ffo = Value::object();
        ffo.set("every_s", Value::number(static_cast<double>(fieldStep) * dt));
        ffo.set("downsample", Value::number(fieldDown));
        Value fc = Value::array();
        for (int k = 0; k < 3; ++k)
            fc.push(Value::number(fieldCount > 0 ? fieldDims[k]
                                                 : (k == 0 ? info.nx : k == 1 ? info.ny : info.nz) / fieldDown));
        ffo.set("cells", std::move(fc));
        ffo.set("origin_m", arr3(cfg.domain_origin_m));
        ffo.set("cell_m", Value::number(info.cell_size_m * fieldDown));
        Value rot = Value::array();
        for (int k = 0; k < 9; ++k) rot.push(Value::number(info.world_to_tunnel[k]));
        ffo.set("world_to_tunnel", std::move(rot));
        Value qs = Value::array();
        qs.push(Value::string("speed_ms"));
        qs.push(Value::string("pressure_pa"));
        if (spec.fieldVelocity) qs.push(Value::string("velocity_ms"));
        ffo.set("quantities", std::move(qs));
        ffo.set("velocity", Value::boolean(spec.fieldVelocity));
        ffo.set("frames", std::move(fieldList));
        result.set("field_frames", std::move(ffo));
    }
    if (spec.preview.on) result.set("preview", Value::string(utf8(previewFile.filename())));
    result.set("history", std::move(history));
    result.set("warnings", std::move(warnings));
}

/// @brief Write the result to --out (atomically via a temporary) or stdout.
bool emit(const Value& result, const std::string& outPath) {
    const std::string text = foilcfd::json::dump(result, 2) + "\n";
    if (outPath.empty()) {
        std::fwrite(text.data(), 1, text.size(), stdout);
        std::fflush(stdout);
        return true;
    }
    const fs::path out(reinterpret_cast<const char8_t*>(outPath.c_str()));
    fs::path tmp = out;
    tmp += ".part";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!f) return false;
    }
    std::error_code ec;
    fs::rename(tmp, out, ec);
    return !ec;
}

} // namespace

int main(int argc, char** argv) {
    // ---- arguments --------------------------------------------------------------
    std::string casePath, outPath;
    bool quiet = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i] ? argv[i] : "";
        if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--quiet") quiet = true;
        else if (a == "--version") { std::printf("%s\n", foilcfd_version_string()); return 0; }
        // The build stamp a host program records (commit, CUDA, architectures).
        else if (a == "--build-info") { std::printf("%s\n", foilcfd_build_info()); return 0; }
        else if (!a.empty() && a[0] != '-' && casePath.empty()) casePath = a;
        else {
            std::fprintf(stderr, "usage: foilcfd_run <case.json> [--out <result.json>] [--quiet]\n");
            return 2;
        }
    }
    if (casePath.empty()) {
        std::fprintf(stderr, "usage: foilcfd_run <case.json> [--out <result.json>] [--quiet]\n");
        return 2;
    }

    Value result = Value::object();
    result.set("foilcfd_result", Value::number(kResultSchema));
    result.set("library", Value::string(foilcfd_version_string()));
    int code = 0;
    try {
        // Surface-load files: next to the result, or next to the case file.
        const fs::path cp(reinterpret_cast<const char8_t*>(casePath.c_str()));
        fs::path base;
        if (!outPath.empty()) {
            base = fs::path(reinterpret_cast<const char8_t*>(outPath.c_str()));
            if (base.extension() == ".json") base.replace_extension();
        } else {
            base = cp.parent_path() / cp.stem();
        }
        runCase(cp, base, quiet, result);
    } catch (const CaseError& e) {
        result.set("ok", Value::boolean(false));
        result.set("error", Value::string(std::string("invalid case: ") + e.what()));
        code = 2;
    } catch (const RunError& e) {
        result.set("ok", Value::boolean(false));
        result.set("error", Value::string(e.what()));
        code = 1;
    } catch (const std::exception& e) {
        result.set("ok", Value::boolean(false));
        result.set("error", Value::string(std::string("internal error: ") + e.what()));
        code = 1;
    }
    if (code != 0) {
        const Value* err = result.find("error");
        std::fprintf(stderr, "[foilcfd] %s\n", err ? err->s.c_str() : "failed");
    }
    if (!emit(result, outPath)) {
        std::fprintf(stderr, "[foilcfd] cannot write %s\n", outPath.c_str());
        return code == 0 ? 1 : code;
    }
    return code;
}
