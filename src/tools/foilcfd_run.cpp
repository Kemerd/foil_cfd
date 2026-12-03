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
 *     "motion": { "speed_ms": [[t, v], ...] },          (optional, see below)
 *     "bodies": [ { "name": "...", "stl": "path relative to the case file",
 *                   "scale": 0.001, "rotation_axis": [0,1,0],
 *                   "rotation_deg": 0, "translation_m": [x,y,z],
 *                   "moment_ref_m": [x,y,z],            (optional)
 *                   "rotor": { "rpm": 12000 | "omega_rads": 1256.6,
 *                              "axis": [1,0,0], "point_m": [x,y,z],
 *                              "revoxelize_every": 0 },       (optional)
 *                   "motion": { "rotation_deg": [[t, deg], ...],
 *                               "axis": [0,0,1], "point_m": [x,y,z] } } ],
 *                                                         (optional, not with rotor)
 *     "run": { "steps": N | "sim_time_s": T,            (exactly one)
 *              "sample_every": S,                       (optional, ~200 samples)
 *              "average_last_fraction": 0.5,            (optional, (0, 1])
 *              "max_steps": 5000000 },                  (optional cap)
 *     "history": { "every_s": T },                      (optional, not with sample_every)
 *     "lattice": { "speed": 0.08, "reference_speed_ms": 0 },  (optional)
 *     "wall_model": true | false,                       (optional, true)
 *     "surface_loads": true | false | { "frames": N } | { "every_s": T },
 *                                                       (optional, false)
 *     "field_frames": { "every_s": T, "downsample": d },  (optional)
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
 *   - rotor.rpm / rotor.omega_rads may be a table instead of a number (a
 *     spin-up). Values within +-1e6 rpm; the rotor is built for the largest
 *     magnitude, and its sign may change.
 *   - bodies[i].motion.rotation_deg: the whole body turns about axis and
 *     point_m by the table's angle (a pitch sweep), relative to its placed
 *     pose, so the table starts at 0. Values within +-3600 degrees.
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
 * binary16) every every_s of simulated time, one file per frame; the format
 * is docs/FIELD_FRAMES.md and the result's "field_frames" lists the files.
 */
#include <algorithm>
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
#include "json_lite.h"

namespace fs = std::filesystem;
using foilcfd::json::Value;

namespace {

/// Schema numbers this runner reads and writes.
constexpr int kCaseSchema = 1;
constexpr int kResultSchema = 1;

/// tau below which the grid alone no longer resolves the flow next to a
/// wall (foilcfd.h, "Resolution"): the result then says what the walls
/// measure there, which depends on the wall treatment.
constexpr double kResolvedTau = 0.52;

/// Steps between motion updates of a run with tables (speeds are held over
/// each such chunk; a rotation schedule's angle is hit at each chunk's end).
constexpr std::int64_t kMotionEvery = 32;

/// Rows a table may hold.
constexpr std::size_t kMaxTableRows = 10000;

/// A rotation schedule's rotor is built this much faster than the table's
/// steepest slope, so it can catch up after the startup ramp held it back.
constexpr double kScheduleHeadroom = 1.25;

/// Most frames of either kind a run writes (four-digit frame names).
constexpr std::int64_t kMaxFrames = 10000;

/// Most load samples a history{every_s} run keeps (each is a row of every
/// body's loads in the result).
constexpr std::int64_t kMaxHistorySamples = 1000000;

/// What a body is (BodySpec::model).
constexpr int kSpecStl = 0;  ///< An STL body.
constexpr int kSpecDisk = 1; ///< An actuator disk.
constexpr int kSpecLine = 2; ///< An actuator line.

/// @brief A case-file problem (exit 2), worded for the person who wrote it.
struct CaseError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// @brief A library refusal or a divergence (exit 1).
struct RunError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ===========================================================================
// Case-file accessors: each names the JSON path in its complaint.
// ===========================================================================

/// @brief Refuse keys the schema does not know.
void onlyKeys(const Value& obj, const std::string& where,
              std::initializer_list<const char*> allowed) {
    if (!obj.isObject()) throw CaseError(where + " must be an object");
    for (const auto& kv : obj.o) {
        bool ok = false;
        for (const char* k : allowed) ok = ok || kv.first == k;
        if (!ok) throw CaseError(where + " has an unknown key \"" + kv.first + "\"");
    }
}

/// @brief A finite number at @p where.
double num(const Value& v, const std::string& where) {
    if (!v.isNumber() || !std::isfinite(v.n)) throw CaseError(where + " must be a number");
    return v.n;
}

/// @brief Optional number with a default.
double optNum(const Value& obj, const char* key, double dflt, const std::string& where) {
    const Value* v = obj.find(key);
    return v ? num(*v, where + "." + key) : dflt;
}

/// @brief A 3-vector of finite numbers.
void vec3(const Value& v, const std::string& where, double out[3]) {
    if (!v.isArray() || v.a.size() != 3) throw CaseError(where + " must be an array of 3 numbers");
    for (int k = 0; k < 3; ++k) out[k] = num(v.a[static_cast<std::size_t>(k)], where);
}

/// @brief Optional 3-vector; false when absent.
bool optVec3(const Value& obj, const char* key, const std::string& where, double out[3]) {
    const Value* v = obj.find(key);
    if (!v) return false;
    vec3(*v, where + "." + key, out);
    return true;
}

/// @brief u8string -> std::string (UTF-8 bytes).
std::string utf8(const fs::path& p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

/// @brief Throw a RunError carrying the library's sentence.
void check(foilcfd_status st, foilcfd_sim* sim, const char* what) {
    if (st == FOILCFD_OK) return;
    throw RunError(std::string(what) + ": " + foilcfd_status_string(st) + ": "
                   + foilcfd_last_error(sim));
}

/// @brief JSON array of three numbers.
Value arr3(const double v[3]) {
    Value a = Value::array();
    for (int k = 0; k < 3; ++k) a.push(Value::number(v[k]));
    return a;
}

/// @brief A piecewise-linear table value(t), flat past either end.
struct Table {
    std::vector<double> t, v;
    bool on() const { return !t.empty(); }
    /// @brief Value at time @p x [s].
    double at(double x) const {
        if (t.empty()) return 0.0;
        if (x <= t.front()) return v.front();
        if (x >= t.back()) return v.back();
        const auto it = std::upper_bound(t.begin(), t.end(), x);
        const std::size_t i = static_cast<std::size_t>(it - t.begin());
        const double a = (x - t[i - 1]) / (t[i] - t[i - 1]);
        return v[i - 1] + a * (v[i] - v[i - 1]);
    }
    /// @brief Largest |value|.
    double maxAbs() const {
        double m = 0.0;
        for (double x : v) m = std::max(m, std::fabs(x));
        return m;
    }
    /// @brief Steepest |slope| between rows [value per s].
    double maxSlope() const {
        double m = 0.0;
        for (std::size_t i = 1; i < t.size(); ++i)
            m = std::max(m, std::fabs(v[i] - v[i - 1]) / (t[i] - t[i - 1]));
        return m;
    }
};

/// @brief Parse a [[t, value], ...] table with values in [lo, hi], each
/// value multiplied by @p scale after the check.
Table table(const Value& j, const std::string& where, double lo, double hi, double scale = 1.0) {
    if (!j.isArray() || j.a.empty())
        throw CaseError(where + " must be a table [[t, value], ...] with at least one row");
    if (j.a.size() > kMaxTableRows)
        throw CaseError(where + " holds more than " + std::to_string(kMaxTableRows) + " rows");
    Table out;
    for (std::size_t i = 0; i < j.a.size(); ++i) {
        const std::string w = where + "[" + std::to_string(i) + "]";
        const Value& row = j.a[i];
        if (!row.isArray() || row.a.size() != 2) throw CaseError(w + " must be [t, value]");
        const double t = num(row.a[0], w);
        const double v = num(row.a[1], w);
        if (t < 0.0 || t > 1.0e4) throw CaseError(w + ": the time must be 0 to 10000 s");
        if (!out.t.empty() && !(t > out.t.back()))
            throw CaseError(w + ": the times must strictly increase");
        if (v < lo || v > hi) {
            char range[96];
            std::snprintf(range, sizeof range, "from %.10g to %.10g", lo, hi);
            throw CaseError(w + ": the value must be " + range);
        }
        out.t.push_back(t);
        out.v.push_back(v * scale);
    }
    return out;
}

/// @brief A rotor speed: a number or a table, either in rpm or rad/s.
Table rotorSpeed(const Value& j, const std::string& where, bool rpm) {
    const double k = rpm ? 2.0 * 3.14159265358979323846 / 60.0 : 1.0;
    const double lim = rpm ? 1.0e6 : 1.0e6 * 2.0 * 3.14159265358979323846 / 60.0;
    if (j.isNumber()) {
        const double v = num(j, where);
        if (std::fabs(v) > lim) throw CaseError(where + " is out of range");
        return Table{{0.0}, {v * k}};
    }
    return table(j, where, -lim, lim, k);
}

/// @brief One body's parsed description.
struct BodySpec {
    std::string name;
    std::string stlPath;
    foilcfd_transform tr{};
    bool   hasRef = false;
    double ref[3] = {0, 0, 0};
    bool   rotor = false;
    double axis[3] = {1, 0, 0};
    double point[3] = {0, 0, 0};
    double omega = 0.0;           ///< Build speed [rad/s] (a table's largest).
    Table  omegaTable;            ///< Rotor speed over time [rad/s] (one row if constant).
    int    revoxEvery = 0;
    Table  angleTable;            ///< Rotation schedule [rad] (empty: none).

    // ---- rotor model (model != kSpecStl); rotor is true for one ----------
    int    model = kSpecStl;      ///< kSpecStl, kSpecDisk or kSpecLine.
    double hub = 0.0, tip = 0.0;  ///< Disk radii [m].
    double thick = 2.0;           ///< Disk thickness [cells].
    std::vector<double> radial;   ///< Disk rows r_m, dT/dr, dQ/dr.
    int    blades = 0;            ///< Line blade count.
    std::vector<double> sections; ///< Line rows r_m, chord_m, twist_deg.
    std::vector<foilcfd_polar> polars; ///< Line polar(s).
    double eps = 2.0;             ///< Line Gaussian width [cells].
    bool   tipCorrection = false; ///< Line: Shen et al. (2005) tip factor.
    int    updateEvery = 1;       ///< Line: steps between force updates.
    int    pointsPerBlade = 0;    ///< Line: 0 = automatic.
};

// ===========================================================================
// Rotor-model case keys. Every row is checked here and the first bad one is
// named by its JSON path (the library checks again and says the same).
// ===========================================================================

/// @brief A whole number within [lo, hi] at @p where.
double wholeIn(const Value& v, const std::string& where, double lo, double hi) {
    const double x = num(v, where);
    if (x != std::floor(x) || x < lo || x > hi) {
        char range[96];
        std::snprintf(range, sizeof range, "a whole number from %.10g to %.10g", lo, hi);
        throw CaseError(where + " must be " + range);
    }
    return x;
}

/// @brief A number within [lo, hi] at @p where.
double numIn(const Value& v, const std::string& where, double lo, double hi) {
    const double x = num(v, where);
    if (x < lo || x > hi) {
        char range[96];
        std::snprintf(range, sizeof range, "from %.10g to %.10g", lo, hi);
        throw CaseError(where + " must be " + range);
    }
    return x;
}

/// @brief A required key of an object.
const Value& need(const Value& obj, const char* key, const std::string& where) {
    const Value* v = obj.find(key);
    if (!v) throw CaseError(where + "." + key + " is required");
    return *v;
}

/// @brief A table of rows of three numbers, flattened row by row.
/// @param shape The row as the error names it, e.g. "[r_m, chord_m, twist_deg]".
std::vector<double> rows3(const Value& j, const std::string& where, std::size_t lo, std::size_t hi,
                          const char* shape) {
    if (!j.isArray() || j.a.size() < lo || j.a.size() > hi)
        throw CaseError(where + " must be a table of " + std::to_string(lo) + " to " + std::to_string(hi)
                        + " rows " + shape);
    std::vector<double> out;
    out.reserve(3 * j.a.size());
    for (std::size_t i = 0; i < j.a.size(); ++i) {
        const std::string wi = where + "[" + std::to_string(i) + "]";
        const Value& row = j.a[i];
        if (!row.isArray() || row.a.size() != 3) throw CaseError(wi + " must be " + shape);
        for (std::size_t k = 0; k < 3; ++k) out.push_back(num(row.a[k], wi));
    }
    return out;
}

/// @brief One section polar (foilcfd_polar; every key required).
foilcfd_polar polarFrom(const Value& j, const std::string& where) {
    onlyKeys(j, where, {"cl_alpha_per_rad", "alpha0_deg", "cd0", "k", "alpha_stall_deg", "cl_max"});
    foilcfd_polar p{};
    const Value& cla = need(j, "cl_alpha_per_rad", where);
    p.cl_alpha_per_rad = num(cla, where + ".cl_alpha_per_rad");
    if (!(p.cl_alpha_per_rad > 0.0) || p.cl_alpha_per_rad > 20.0)
        throw CaseError(where + ".cl_alpha_per_rad must be above 0 and at most 20");
    p.alpha0_deg = numIn(need(j, "alpha0_deg", where), where + ".alpha0_deg", -30.0, 30.0);
    p.cd0 = numIn(need(j, "cd0", where), where + ".cd0", 0.0, 2.0);
    p.k = numIn(need(j, "k", where), where + ".k", 0.0, 10.0);
    p.alpha_stall_deg = num(need(j, "alpha_stall_deg", where), where + ".alpha_stall_deg");
    if (!(p.alpha_stall_deg > p.alpha0_deg) || p.alpha_stall_deg > 60.0
        || p.alpha_stall_deg - p.alpha0_deg > 80.0)
        throw CaseError(where + ".alpha_stall_deg must be above alpha0_deg, at most 60, and within 80 of alpha0_deg");
    p.cl_max = num(need(j, "cl_max", where), where + ".cl_max");
    if (!(p.cl_max > 0.0) || p.cl_max > 5.0) throw CaseError(where + ".cl_max must be above 0 and at most 5");
    return p;
}

/// @brief Parse a body with "rotor_model" into @p s (see the file header).
void parseModel(const Value& b, const std::string& w, BodySpec& s) {
    const Value& rm = need(b, "rotor_model", w);
    if (!rm.isString() || (rm.s != "disk" && rm.s != "line"))
        throw CaseError(w + ".rotor_model must be \"disk\" or \"line\"");
    s.model = rm.s == "disk" ? kSpecDisk : kSpecLine;
    // ---- no geometry ----
    for (const char* k : {"stl", "scale", "rotation_axis", "rotation_deg", "translation_m", "motion"})
        if (b.find(k)) throw CaseError(w + "." + k + " does not apply to a rotor model (it has no geometry)");

    // ---- rotor: speed, axis, point ----
    const Value* r = b.find("rotor");
    if (!r) throw CaseError(w + ".rotor is required for a rotor model (its speed, axis and point_m)");
    const std::string wr = w + ".rotor";
    onlyKeys(*r, wr, {"rpm", "omega_rads", "axis", "point_m"});
    const Value* rpm = r->find("rpm");
    const Value* om = r->find("omega_rads");
    if ((rpm != nullptr) == (om != nullptr)) throw CaseError(wr + " needs exactly one of rpm and omega_rads");
    const std::string ws = wr + (rpm ? ".rpm" : ".omega_rads");
    if (s.model == kSpecDisk && !(rpm ? rpm : om)->isNumber())
        throw CaseError(ws + " must be one number for an actuator disk (its loading is one operating point)");
    s.omegaTable = rpm ? rotorSpeed(*rpm, ws, true) : rotorSpeed(*om, ws, false);
    // Built for the value of largest magnitude; its sign is the spin.
    double best = 0.0;
    for (double v : s.omegaTable.v)
        if (std::fabs(v) > std::fabs(best)) best = v;
    if (!(std::fabs(best) > 0.0)) throw CaseError(ws + " must not be 0 for a rotor model (its sign is the spin)");
    s.omega = best;
    if (!optVec3(*r, "axis", wr, s.axis)) throw CaseError(wr + ".axis is required");
    if (!optVec3(*r, "point_m", wr, s.point)) throw CaseError(wr + ".point_m is required");
    if (!(std::sqrt(s.axis[0] * s.axis[0] + s.axis[1] * s.axis[1] + s.axis[2] * s.axis[2]) > 0.0))
        throw CaseError(wr + ".axis must not be zero");
    s.rotor = true;

    if (s.model == kSpecDisk) {
        // ---- actuator disk ----
        for (const char* k : {"blades", "sections", "polar", "polars", "epsilon_cells", "tip_correction",
                              "update_every", "points_per_blade"})
            if (b.find(k)) throw CaseError(w + "." + k + " is an actuator line key (rotor_model is \"disk\")");
        const std::string wd = w + ".disk";
        const Value* d = b.find("disk");
        if (!d) throw CaseError(wd + " is required for rotor_model \"disk\"");
        onlyKeys(*d, wd, {"hub_radius_m", "tip_radius_m", "radial", "thickness_cells"});
        s.hub = num(need(*d, "hub_radius_m", wd), wd + ".hub_radius_m");
        s.tip = num(need(*d, "tip_radius_m", wd), wd + ".tip_radius_m");
        if (s.hub < 0.0 || !(s.tip > s.hub) || s.tip > 1000.0)
            throw CaseError(wd + " radii must satisfy 0 <= hub_radius_m < tip_radius_m <= 1000");
        if (const Value* t = d->find("thickness_cells")) s.thick = numIn(*t, wd + ".thickness_cells", 1.0, 8.0);
        s.radial = rows3(need(*d, "radial", wd), wd + ".radial", 1, 10000, "[r_m, dT_dr_npm, dQ_dr_nmpm]");
        for (std::size_t i = 0; i < s.radial.size() / 3; ++i) {
            const std::string wi = wd + ".radial[" + std::to_string(i) + "]";
            const double rr = s.radial[3 * i];
            if (rr < s.hub || rr > s.tip) throw CaseError(wi + ": r_m must lie within hub_radius_m and tip_radius_m");
            if (i > 0 && !(rr > s.radial[3 * (i - 1)])) throw CaseError(wi + ": r_m must strictly increase");
            if (std::fabs(s.radial[3 * i + 1]) > 1.0e7 || std::fabs(s.radial[3 * i + 2]) > 1.0e7)
                throw CaseError(wi + ": dT_dr_npm and dQ_dr_nmpm must be within +-1e7");
        }
        return;
    }

    // ---- actuator line ----
    if (b.find("disk")) throw CaseError(w + ".disk is an actuator disk key (rotor_model is \"line\")");
    s.blades = static_cast<int>(wholeIn(need(b, "blades", w), w + ".blades", 1.0, 16.0));
    s.sections = rows3(need(b, "sections", w), w + ".sections", 2, 1000, "[r_m, chord_m, twist_deg]");
    const std::size_t rows = s.sections.size() / 3;
    for (std::size_t i = 0; i < rows; ++i) {
        const std::string wi = w + ".sections[" + std::to_string(i) + "]";
        const double rr = s.sections[3 * i], chord = s.sections[3 * i + 1], twist = s.sections[3 * i + 2];
        if (rr < 0.0 || rr > 1000.0) throw CaseError(wi + ": r_m must be 0 to 1000");
        if (i > 0 && !(rr > s.sections[3 * (i - 1)])) throw CaseError(wi + ": r_m must strictly increase");
        if (!(chord > 0.0) || chord > 100.0) throw CaseError(wi + ": chord_m must be above 0 and at most 100");
        if (twist < -90.0 || twist > 90.0) throw CaseError(wi + ": twist_deg must be -90 to 90");
    }
    const Value* pol = b.find("polar");
    const Value* pols = b.find("polars");
    if ((pol != nullptr) == (pols != nullptr)) throw CaseError(w + " needs exactly one of polar and polars");
    if (pol) {
        s.polars.push_back(polarFrom(*pol, w + ".polar"));
    } else {
        if (!pols->isArray() || pols->a.size() != rows)
            throw CaseError(w + ".polars must hold one polar per section row (" + std::to_string(rows) + ")");
        for (std::size_t i = 0; i < rows; ++i)
            s.polars.push_back(polarFrom(pols->a[i], w + ".polars[" + std::to_string(i) + "]"));
    }
    if (const Value* e = b.find("epsilon_cells")) s.eps = numIn(*e, w + ".epsilon_cells", 1.0, 8.0);
    if (const Value* t = b.find("tip_correction")) {
        if (!t->isBool()) throw CaseError(w + ".tip_correction must be true or false");
        s.tipCorrection = t->b;
    }
    if (const Value* u = b.find("update_every"))
        s.updateEvery = static_cast<int>(wholeIn(*u, w + ".update_every", 1.0, 1000.0));
    if (const Value* p = b.find("points_per_blade")) {
        s.pointsPerBlade = static_cast<int>(wholeIn(*p, w + ".points_per_blade", 0.0, 512.0));
        if (s.pointsPerBlade == 1) throw CaseError(w + ".points_per_blade must be 0 (automatic) or 2 to 512");
    }
}

/// @brief Per-sample loads of one body.
struct Sample {
    double force[3] = {0, 0, 0};
    double moment[3] = {0, 0, 0};
    double thrust = 0.0, torque = 0.0, power = 0.0;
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

/// @brief Little-endian appenders (every platform this builds on is
/// little-endian; the static check keeps it honest).
template <typename T>
void put(std::string& out, T v) {
    static_assert(std::is_trivially_copyable_v<T>);
    char b[sizeof(T)];
    std::memcpy(b, &v, sizeof(T));
    out.append(b, sizeof(T));
}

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

/// @brief IEEE 754 binary16 bits of @p f, rounded to nearest even. NaN is
/// the quiet 0x7E00 (docs/FIELD_FRAMES.md); past 65504 is infinity.
std::uint16_t toHalf(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, sizeof x);
    const auto sign = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
    const std::uint32_t ax = x & 0x7fffffffu;
    if (ax > 0x7f800000u) return 0x7E00u;                                  // NaN
    if (ax >= 0x477ff000u) return static_cast<std::uint16_t>(sign | 0x7c00u); // rounds past 65504: inf
    if (ax >= 0x38800000u) {
        // Normal: rebias the exponent, keep 10 mantissa bits, round the 13
        // dropped ones to nearest even (a carry moves into the exponent).
        std::uint32_t h = ((ax >> 23) - 112u) << 10 | ((ax >> 13) & 0x3ffu);
        const std::uint32_t rem = ax & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        return static_cast<std::uint16_t>(sign | h);
    }
    if (ax <= 0x33000000u) return sign; // at most half the smallest subnormal: zero
    // Subnormal: the value in units of 2^-24, rounded to nearest even.
    const std::uint32_t m = (ax & 0x7fffffu) | 0x800000u;
    const int e = static_cast<int>(ax >> 23) - 127; // -25 .. -15
    const int shift = -(e + 1);                      // 14 .. 24
    std::uint32_t h = m >> shift;
    const std::uint32_t rem = m & ((1u << shift) - 1u);
    const std::uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1u))) ++h;
    return static_cast<std::uint16_t>(sign | h);
}

/// @brief Write @p bytes to @p file through a temporary and a rename.
void writeFileAtomic(const fs::path& file, const std::string& bytes, const char* what) {
    fs::path tmp = file;
    tmp += ".part";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) throw RunError(std::string("cannot write the ") + what + " " + utf8(file));
        f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!f) throw RunError(std::string("cannot write the ") + what + " " + utf8(file));
    }
    std::error_code ec;
    fs::rename(tmp, file, ec);
    if (ec) throw RunError(std::string("cannot write the ") + what + " " + utf8(file) + ": " + ec.message());
}

/// @brief Frame file name suffix: ".f" and the index in four digits.
std::string frameTag(std::int64_t index) {
    char buf[32];
    std::snprintf(buf, sizeof buf, ".f%04lld", static_cast<long long>(index));
    return buf;
}

/// @brief Write one flow frame (docs/FIELD_FRAMES.md, FOILFF01) from the
/// library's block means. @p vel and @p pres are scratch, reused.
/// @param dims Receives the frame grid {nx, ny, nz}.
void writeFieldFrame(foilcfd_sim* sim, const fs::path& file, int downsample, std::uint32_t index, double t,
                     std::int64_t step, const foilcfd_info& info, const foilcfd_config& cfg,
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
    std::string buf;
    buf.reserve(256 + 80 + 4 * n);
    buf.append("FOILFF01", 8);
    put<std::uint32_t>(buf, 1);   // version
    put<std::uint32_t>(buf, 256); // header_bytes
    for (int k = 0; k < 3; ++k) put<std::uint32_t>(buf, static_cast<std::uint32_t>(dims[k]));
    put<std::uint32_t>(buf, 2); // quantity_count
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
    for (const char* name : {"speed_ms", "pressure_pa"}) {
        char field[32] = {};
        std::snprintf(field, sizeof field, "%s", name);
        buf.append(field, sizeof field);
        put<std::uint32_t>(buf, 1); // components
        put<std::uint32_t>(buf, 0); // reserved
    }

    // ---- data: speed, then pressure, x fastest ------------------------------------
    for (std::size_t i = 0; i < n; ++i) {
        const float u = vel[3 * i], v = vel[3 * i + 1], w = vel[3 * i + 2];
        const float s = std::sqrt(u * u + v * v + w * w); // NaN stays NaN
        put<std::uint16_t>(buf, toHalf(s));
    }
    for (std::size_t i = 0; i < n; ++i) put<std::uint16_t>(buf, toHalf(pres[i]));
    writeFileAtomic(file, buf, "field frame");
}

/// @brief Run one case and fill @p result. Throws CaseError / RunError.
/// @param surfaceBase Path the surface-load files are named from
///        ("<base>.body<i>.fsl").
void runCase(const fs::path& casePath, const fs::path& surfaceBase, bool quiet, Value& result) {
    // ---- parse --------------------------------------------------------------
    std::string text;
    {
        std::ifstream in(casePath, std::ios::binary);
        if (!in) throw CaseError("cannot open the case file " + utf8(casePath));
        std::ostringstream ss;
        ss << in.rdbuf();
        text = ss.str();
    }
    Value c;
    try {
        c = foilcfd::json::parse(text);
    } catch (const foilcfd::json::ParseError& e) {
        throw CaseError(e.what());
    }
    onlyKeys(c, "case", {"foilcfd_case", "name", "domain", "air", "inflow_ms", "ground",
                         "bodies", "run", "lattice", "device", "wall_model",
                         "surface_loads", "motion", "history", "field_frames"});
    const Value* schema = c.find("foilcfd_case");
    if (!schema || !schema->isNumber() || schema->n != kCaseSchema)
        throw CaseError("case.foilcfd_case must be 1 (this runner reads schema 1)");
    const fs::path caseDir = casePath.parent_path();

    foilcfd_config cfg;
    foilcfd_config_defaults(&cfg);

    // domain
    const Value* dom = c.find("domain");
    if (!dom) throw CaseError("case.domain is required");
    onlyKeys(*dom, "domain", {"cells", "cell_size_m", "origin_m", "side_walls"});
    const Value* cells = dom->find("cells");
    if (!cells || !cells->isArray() || cells->a.size() != 3)
        throw CaseError("domain.cells must be [nx, ny, nz]");
    int n[3];
    for (int k = 0; k < 3; ++k) {
        const double v = num(cells->a[static_cast<std::size_t>(k)], "domain.cells");
        if (v != std::floor(v) || v < 8 || v > 4096)
            throw CaseError("domain.cells entries must be whole numbers from 8 to 4096");
        n[k] = static_cast<int>(v);
    }
    cfg.nx = n[0]; cfg.ny = n[1]; cfg.nz = n[2];
    const Value* dxv = dom->find("cell_size_m");
    if (!dxv) throw CaseError("domain.cell_size_m is required");
    cfg.cell_size_m = num(*dxv, "domain.cell_size_m");
    if (!(cfg.cell_size_m > 0.0)) throw CaseError("domain.cell_size_m must be above 0");
    optVec3(*dom, "origin_m", "domain", cfg.domain_origin_m);
    if (const Value* sw = dom->find("side_walls")) {
        if (!sw->isString() || (sw->s != "slip" && sw->s != "periodic"))
            throw CaseError("domain.side_walls must be \"slip\" or \"periodic\"");
        cfg.side_walls = sw->s == "slip" ? FOILCFD_SIDES_SLIP : FOILCFD_SIDES_PERIODIC;
    }

    // air
    if (const Value* air = c.find("air")) {
        onlyKeys(*air, "air", {"density_kgm3", "kinematic_viscosity_m2s"});
        cfg.air_density_kgm3 = optNum(*air, "density_kgm3", cfg.air_density_kgm3, "air");
        cfg.kinematic_viscosity_m2s =
            optNum(*air, "kinematic_viscosity_m2s", cfg.kinematic_viscosity_m2s, "air");
        if (!(cfg.air_density_kgm3 > 0.0)) throw CaseError("air.density_kgm3 must be above 0");
        if (!(cfg.kinematic_viscosity_m2s > 0.0))
            throw CaseError("air.kinematic_viscosity_m2s must be above 0");
    }
    optVec3(c, "inflow_ms", "case", cfg.inflow_ms);

    // lattice + device
    // wall_model: the app's wall model on every wall (default) or plain
    // bounce-back
    if (const Value* w = c.find("wall_model")) {
        if (!w->isBool()) throw CaseError("case.wall_model must be true or false");
        cfg.wall_treatment = w->b ? FOILCFD_WALLS_MODELLED : FOILCFD_WALLS_BOUNCE_BACK;
    }
    // surface_loads: true / false, or a frame request ({frames} | {every_s})
    // that also writes the averaged files (docs/SURFACE_LOADS.md).
    bool surfaceLoads = false;
    std::int64_t surfFramesN = 0;  // frames: N
    double surfFramesEvery = 0.0;  // every_s: T
    if (const Value* sl = c.find("surface_loads")) {
        if (sl->isBool()) {
            surfaceLoads = sl->b;
        } else if (sl->isObject()) {
            onlyKeys(*sl, "surface_loads", {"frames", "every_s"});
            const Value* fr = sl->find("frames");
            const Value* ev = sl->find("every_s");
            if ((fr != nullptr) == (ev != nullptr))
                throw CaseError("surface_loads needs exactly one of frames and every_s");
            if (fr) surfFramesN = static_cast<std::int64_t>(wholeIn(*fr, "surface_loads.frames", 1.0,
                                                                   static_cast<double>(kMaxFrames)));
            if (ev) {
                surfFramesEvery = num(*ev, "surface_loads.every_s");
                if (!(surfFramesEvery > 0.0) || surfFramesEvery > 1.0e4)
                    throw CaseError("surface_loads.every_s must be above 0 and at most 10000");
            }
            surfaceLoads = true;
        } else {
            throw CaseError("case.surface_loads must be true, false, {\"frames\": N} or {\"every_s\": T}");
        }
    }
    const bool surfFrames = surfFramesN > 0 || surfFramesEvery > 0.0;
    // history: the load-sample interval in seconds, and the columnar history.
    double historyEvery = 0.0;
    if (const Value* h = c.find("history")) {
        onlyKeys(*h, "history", {"every_s"});
        historyEvery = num(need(*h, "every_s", "history"), "history.every_s");
        if (!(historyEvery > 0.0) || historyEvery > 1.0e4)
            throw CaseError("history.every_s must be above 0 and at most 10000");
    }
    // field_frames: flow snapshots (docs/FIELD_FRAMES.md).
    double fieldEvery = 0.0;
    int fieldDown = 0;
    if (const Value* ff = c.find("field_frames")) {
        onlyKeys(*ff, "field_frames", {"every_s", "downsample"});
        fieldEvery = num(need(*ff, "every_s", "field_frames"), "field_frames.every_s");
        if (!(fieldEvery > 0.0) || fieldEvery > 1.0e4)
            throw CaseError("field_frames.every_s must be above 0 and at most 10000");
        fieldDown = static_cast<int>(wholeIn(need(*ff, "downsample", "field_frames"), "field_frames.downsample",
                                             1.0, 64.0));
    }
    // motion: the body's speed over time
    Table speedTable;
    if (const Value* m = c.find("motion")) {
        onlyKeys(*m, "motion", {"speed_ms"});
        const Value* sp = m->find("speed_ms");
        if (!sp) throw CaseError("motion needs speed_ms");
        speedTable = table(*sp, "motion.speed_ms", 0.0, 1000.0);
        if (!(speedTable.maxAbs() > 0.0)) throw CaseError("motion.speed_ms is 0 throughout");
    }
    if (const Value* lat = c.find("lattice")) {
        onlyKeys(*lat, "lattice", {"speed", "reference_speed_ms"});
        cfg.lattice_speed = optNum(*lat, "speed", 0.0, "lattice");
        cfg.reference_speed_ms = optNum(*lat, "reference_speed_ms", 0.0, "lattice");
        if (cfg.lattice_speed < 0.0 || cfg.lattice_speed > 0.12)
            throw CaseError("lattice.speed must be 0 (default) to 0.12");
        if (cfg.reference_speed_ms < 0.0) throw CaseError("lattice.reference_speed_ms must be 0 or more");
    }
    if (const Value* dev = c.find("device")) {
        onlyKeys(*dev, "device", {"index", "uuid"});
        const double idx = optNum(*dev, "index", -1.0, "device");
        if (idx != std::floor(idx) || idx < -1 || idx > 63)
            throw CaseError("device.index must be a whole number from -1 to 63");
        cfg.device_index = static_cast<int>(idx);
        if (const Value* u = dev->find("uuid")) {
            if (!u->isString() || u->s.size() >= sizeof(cfg.device_uuid))
                throw CaseError("device.uuid must be a GPU UUID string");
            std::snprintf(cfg.device_uuid, sizeof(cfg.device_uuid), "%s", u->s.c_str());
        }
    }

    // ground
    bool groundOn = false;
    double groundVel[3] = {0, 0, 0};
    if (const Value* g = c.find("ground")) {
        onlyKeys(*g, "ground", {"velocity_ms"});
        groundOn = true;
        optVec3(*g, "velocity_ms", "ground", groundVel);
    }

    // bodies
    std::vector<BodySpec> specs;
    if (const Value* bs = c.find("bodies")) {
        if (!bs->isArray()) throw CaseError("case.bodies must be an array");
        if (bs->a.size() > 32) throw CaseError("case.bodies holds more than 32 bodies");
        for (std::size_t i = 0; i < bs->a.size(); ++i) {
            const std::string w = "bodies[" + std::to_string(i) + "]";
            const Value& b = bs->a[i];
            onlyKeys(b, w, {"name", "stl", "scale", "rotation_axis", "rotation_deg",
                            "translation_m", "moment_ref_m", "rotor", "motion",
                            "rotor_model", "disk", "blades", "sections", "polar", "polars",
                            "epsilon_cells", "tip_correction", "update_every", "points_per_blade"});
            BodySpec s;
            const Value* nm = b.find("name");
            s.name = (nm && nm->isString()) ? nm->s : ("body " + std::to_string(i));
            s.hasRef = optVec3(b, "moment_ref_m", w, s.ref);
            // A rotor model: no STL, its own keys (parseModel).
            if (b.find("rotor_model")) {
                parseModel(b, w, s);
                specs.push_back(s);
                continue;
            }
            for (const char* k : {"disk", "blades", "sections", "polar", "polars", "epsilon_cells",
                                  "tip_correction", "update_every", "points_per_blade"})
                if (b.find(k)) throw CaseError(w + "." + k + " needs rotor_model");
            const Value* stl = b.find("stl");
            if (!stl || !stl->isString() || stl->s.empty()) throw CaseError(w + ".stl must name an STL file");
            fs::path p(reinterpret_cast<const char8_t*>(stl->s.c_str()));
            if (p.is_relative()) p = caseDir / p;
            s.stlPath = utf8(p);
            s.tr.scale = optNum(b, "scale", 1.0, w);
            if (!(s.tr.scale > 0.0)) throw CaseError(w + ".scale must be above 0");
            s.tr.rotation_axis[0] = 0; s.tr.rotation_axis[1] = 1; s.tr.rotation_axis[2] = 0;
            optVec3(b, "rotation_axis", w, s.tr.rotation_axis);
            s.tr.rotation_deg = optNum(b, "rotation_deg", 0.0, w);
            optVec3(b, "translation_m", w, s.tr.translation_m);
            if (const Value* r = b.find("rotor")) {
                const std::string wr = w + ".rotor";
                onlyKeys(*r, wr, {"rpm", "omega_rads", "axis", "point_m", "revoxelize_every"});
                const Value* rpm = r->find("rpm");
                const Value* om = r->find("omega_rads");
                if ((rpm != nullptr) == (om != nullptr))
                    throw CaseError(wr + " needs exactly one of rpm and omega_rads");
                s.omegaTable = rpm ? rotorSpeed(*rpm, wr + ".rpm", true)
                                   : rotorSpeed(*om, wr + ".omega_rads", false);
                // A constant speed keeps its sign; a table is built for its
                // largest magnitude and set to the table before every chunk.
                s.omega = s.omegaTable.t.size() == 1 ? s.omegaTable.v.front() : s.omegaTable.maxAbs();
                if (!optVec3(*r, "axis", wr, s.axis)) throw CaseError(wr + ".axis is required");
                if (!optVec3(*r, "point_m", wr, s.point)) throw CaseError(wr + ".point_m is required");
                const double ev = optNum(*r, "revoxelize_every", 0.0, wr);
                if (ev != std::floor(ev) || ev < 0 || ev > 100000)
                    throw CaseError(wr + ".revoxelize_every must be a whole number from 0 to 100000");
                s.revoxEvery = static_cast<int>(ev);
                s.rotor = true;
            }
            if (const Value* m = b.find("motion")) {
                const std::string wm = w + ".motion";
                if (s.rotor) throw CaseError(wm + " cannot go with rotor (a rotor already turns)");
                onlyKeys(*m, wm, {"rotation_deg", "axis", "point_m"});
                const Value* rd = m->find("rotation_deg");
                if (!rd) throw CaseError(wm + " needs rotation_deg");
                s.angleTable = table(*rd, wm + ".rotation_deg", -3600.0, 3600.0,
                                     3.14159265358979323846 / 180.0);
                if (s.angleTable.v.front() != 0.0)
                    throw CaseError(wm + ".rotation_deg must start at 0 (angles are relative to the placed pose)");
                if (!optVec3(*m, "axis", wm, s.axis)) throw CaseError(wm + ".axis is required");
                if (!optVec3(*m, "point_m", wm, s.point)) throw CaseError(wm + ".point_m is required");
                if (!(std::sqrt(s.axis[0] * s.axis[0] + s.axis[1] * s.axis[1] + s.axis[2] * s.axis[2]) > 0.0))
                    throw CaseError(wm + ".axis must not be zero");
                // Built as a rotor fast enough for the steepest part of the
                // table; a table that never moves leaves the body still.
                if (s.angleTable.maxSlope() > 0.0) {
                    s.omega = kScheduleHeadroom * s.angleTable.maxSlope();
                    s.omegaTable = Table{{0.0}, {0.0}};
                } else {
                    s.angleTable = Table{};
                }
            }
            specs.push_back(s);
        }
    }

    // run
    const Value* run = c.find("run");
    if (!run) throw CaseError("case.run is required");
    onlyKeys(*run, "run", {"steps", "sim_time_s", "sample_every", "average_last_fraction", "max_steps"});
    const Value* stepsV = run->find("steps");
    const Value* timeV = run->find("sim_time_s");
    if ((stepsV != nullptr) == (timeV != nullptr))
        throw CaseError("run needs exactly one of steps and sim_time_s");
    const double maxSteps = optNum(*run, "max_steps", 5.0e6, "run");
    if (maxSteps != std::floor(maxSteps) || maxSteps < 1 || maxSteps > 1.0e9)
        throw CaseError("run.max_steps must be a whole number from 1 to 1e9");
    double avgFrac = optNum(*run, "average_last_fraction", 0.5, "run");
    if (!(avgFrac > 0.0) || avgFrac > 1.0) throw CaseError("run.average_last_fraction must be in (0, 1]");
    if (historyEvery > 0.0 && run->find("sample_every"))
        throw CaseError("history.every_s and run.sample_every both set the load-sample interval; give one");

    // A speed table scales the inflow and the ground: built at the table's
    // largest speed (the time step must hold it), then set to the table.
    double inflowLen = std::sqrt(cfg.inflow_ms[0] * cfg.inflow_ms[0] + cfg.inflow_ms[1] * cfg.inflow_ms[1]
                                 + cfg.inflow_ms[2] * cfg.inflow_ms[2]);
    if (speedTable.on()) {
        if (!(inflowLen > 0.0))
            throw CaseError("motion.speed_ms needs inflow_ms to give the direction of travel");
        const double k = speedTable.maxAbs() / inflowLen;
        for (int q = 0; q < 3; ++q) { cfg.inflow_ms[q] *= k; groundVel[q] *= k; }
        inflowLen = speedTable.maxAbs();
    }

    // ---- library ------------------------------------------------------------
    if (foilcfd_abi_version() != FOILCFD_ABI_VERSION)
        throw RunError("library ABI " + std::to_string(foilcfd_abi_version()) + " does not match this runner's "
                       + std::to_string(FOILCFD_ABI_VERSION));
    foilcfd_sim* sim = nullptr;
    check(foilcfd_create(&cfg, &sim), nullptr, "create");
    // RAII close so every exit path frees the device memory.
    struct Closer { foilcfd_sim* s; ~Closer() { foilcfd_destroy(s); } } closer{sim};

    for (std::size_t i = 0; i < specs.size(); ++i) {
        const BodySpec& s = specs[i];
        int32_t idx = -1;
        const std::string what = "body " + s.name;
        if (s.model == kSpecDisk) {
            // Actuator disk: the tables are copied by the call.
            foilcfd_actuator_disk d{};
            d.struct_size = sizeof(d);
            for (int k = 0; k < 3; ++k) { d.axis[k] = s.axis[k]; d.point_m[k] = s.point[k]; }
            d.omega_rads = s.omega;
            d.hub_radius_m = s.hub;
            d.tip_radius_m = s.tip;
            d.radial = s.radial.data();
            d.radial_rows = static_cast<int32_t>(s.radial.size() / 3);
            d.thickness_cells = s.thick;
            check(foilcfd_add_actuator_disk(sim, &d, &idx), sim, what.c_str());
        } else if (s.model == kSpecLine) {
            // Actuator line.
            foilcfd_actuator_line l{};
            l.struct_size = sizeof(l);
            for (int k = 0; k < 3; ++k) { l.axis[k] = s.axis[k]; l.point_m[k] = s.point[k]; }
            l.omega_rads = s.omega;
            l.blades = s.blades;
            l.sections = s.sections.data();
            l.section_rows = static_cast<int32_t>(s.sections.size() / 3);
            l.polars = s.polars.data();
            l.polar_count = static_cast<int32_t>(s.polars.size());
            l.epsilon_cells = s.eps;
            l.tip_correction = s.tipCorrection ? 1 : 0;
            l.update_every = s.updateEvery;
            l.points_per_blade = s.pointsPerBlade;
            check(foilcfd_add_actuator_line(sim, &l, &idx), sim, what.c_str());
        } else {
            check(foilcfd_add_stl_file(sim, s.stlPath.c_str(), &s.tr, &idx), sim, what.c_str());
        }
        if (s.hasRef) check(foilcfd_set_moment_reference(sim, idx, s.ref), sim, "moment point");
        if (s.model == kSpecStl && (s.rotor || s.angleTable.on()))
            check(foilcfd_set_rotor(sim, idx, s.axis, s.point, s.omega, s.revoxEvery), sim, "rotor");
    }
    if (groundOn) check(foilcfd_set_ground(sim, 1, groundVel), sim, "ground");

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
    const bool dynamic = speedTable.on() || std::any_of(specs.begin(), specs.end(), [](const BodySpec& b) {
        return b.angleTable.on() || b.omegaTable.t.size() > 1;
    });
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
        for (std::size_t i = 0; i < nb; ++i) {
            const BodySpec& b = specs[i];
            if (b.angleTable.on()) {
                // Aim at the table's angle at the chunk's end from where the
                // body is now (the ramp may have held it back).
                foilcfd_rotor_loads r{};
                check(foilcfd_get_rotor_loads(sim, static_cast<int32_t>(i), &r), sim, "rotor state");
                double w = (b.angleTable.at(t1) - r.angle_rad) / std::max(t1 - t0, 1e-30);
                w = std::clamp(w, -b.omega, b.omega);
                check(foilcfd_set_rotor_speed(sim, static_cast<int32_t>(i), w), sim, "rotation schedule");
            } else if (b.rotor && b.omegaTable.t.size() > 1) {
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
            if (fieldNext > 0 && done + inner == fieldNext) {
                // ---- a flow frame at this step ----
                const fs::path file =
                    fs::path(surfaceBase.native() + fs::path(".field" + frameTag(fieldCount) + ".fff").native());
                writeFieldFrame(sim, file, fieldDown, static_cast<std::uint32_t>(fieldCount),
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
        Value rowBodies = Value::array();
        for (std::size_t i = 0; i < nb; ++i) {
            foilcfd_loads l{};
            check(foilcfd_get_loads(sim, static_cast<int32_t>(i), &l), sim, "loads");
            Sample s;
            for (int q = 0; q < 3; ++q) { s.force[q] = l.force_n[q]; s.moment[q] = l.moment_nm[q]; }
            Value rb = Value::object();
            rb.set("force_n", arr3(l.force_n));
            rb.set("moment_nm", arr3(l.moment_nm));
            if (specs[i].rotor || specs[i].angleTable.on()) {
                foilcfd_rotor_loads r{};
                check(foilcfd_get_rotor_loads(sim, static_cast<int32_t>(i), &r), sim, "rotor loads");
                if (specs[i].rotor) {
                    s.thrust = r.thrust_n; s.torque = r.torque_nm; s.power = r.shaft_power_w;
                    rb.set("thrust_n", Value::number(r.thrust_n));
                    rb.set("torque_nm", Value::number(r.torque_nm));
                    rb.set("shaft_power_w", Value::number(r.shaft_power_w));
                    rb.set("omega_rads", Value::number(r.omega_rads));
                } else {
                    rb.set("angle_deg", Value::number(r.angle_rad * 180.0 / 3.14159265358979323846));
                }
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
        ffo.set("quantities", std::move(qs));
        ffo.set("frames", std::move(fieldList));
        result.set("field_frames", std::move(ffo));
    }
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
