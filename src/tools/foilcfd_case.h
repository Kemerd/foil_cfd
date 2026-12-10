/**
 * @file foilcfd_case.h
 * @brief The case file both front doors read: foilcfd_run (one batch run,
 *        JSON result) and foilcfd_live (a run that streams frames until told
 *        to stop). One parser, so a case that runs in one runs in the other
 *        and every complaint names the same JSON path.
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 * The schema is documented at the top of foilcfd_run.cpp. Everything here is
 * header-only (each tool is one translation unit) and uses only the public C
 * ABI, so the tools stay the library's first consumers.
 *
 *   parseCase(path, spec)   read and check the case; throws CaseError
 *   createSim(spec)         create the simulation and add the scene (before
 *                           the build); throws RunError
 */
#pragma once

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

namespace foilcfd {
namespace cases {

namespace fs = std::filesystem;
using foilcfd::json::Value;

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
inline void onlyKeys(const Value& obj, const std::string& where,
              std::initializer_list<const char*> allowed) {
    if (!obj.isObject()) throw CaseError(where + " must be an object");
    for (const auto& kv : obj.o) {
        bool ok = false;
        for (const char* k : allowed) ok = ok || kv.first == k;
        if (!ok) throw CaseError(where + " has an unknown key \"" + kv.first + "\"");
    }
}

/// @brief A finite number at @p where.
inline double num(const Value& v, const std::string& where) {
    if (!v.isNumber() || !std::isfinite(v.n)) throw CaseError(where + " must be a number");
    return v.n;
}

/// @brief Optional number with a default.
inline double optNum(const Value& obj, const char* key, double dflt, const std::string& where) {
    const Value* v = obj.find(key);
    return v ? num(*v, where + "." + key) : dflt;
}

/// @brief A 3-vector of finite numbers.
inline void vec3(const Value& v, const std::string& where, double out[3]) {
    if (!v.isArray() || v.a.size() != 3) throw CaseError(where + " must be an array of 3 numbers");
    for (int k = 0; k < 3; ++k) out[k] = num(v.a[static_cast<std::size_t>(k)], where);
}

/// @brief Optional 3-vector; false when absent.
inline bool optVec3(const Value& obj, const char* key, const std::string& where, double out[3]) {
    const Value* v = obj.find(key);
    if (!v) return false;
    vec3(*v, where + "." + key, out);
    return true;
}

/// @brief u8string -> std::string (UTF-8 bytes).
inline std::string utf8(const fs::path& p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

/// @brief Throw a RunError carrying the library's sentence.
inline void check(foilcfd_status st, foilcfd_sim* sim, const char* what) {
    if (st == FOILCFD_OK) return;
    throw RunError(std::string(what) + ": " + foilcfd_status_string(st) + ": "
                   + foilcfd_last_error(sim));
}

/// @brief JSON array of three numbers.
inline Value arr3(const double v[3]) {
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
inline Table table(const Value& j, const std::string& where, double lo, double hi, double scale = 1.0) {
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

/**
 * @brief One channel of a body's prescribed motion as the case gives it: a
 *        sinusoid or a table, already in the library's units (radians,
 *        metres). The rows outlive the call that hands them to the library
 *        (foilcfd_set_body_motion copies them).
 */
struct ChannelSpec {
    int    kind = FOILCFD_CHANNEL_NONE; ///< foilcfd_channel_kind.
    double mean = 0.0, amplitude = 0.0, frequencyHz = 0.0, phaseDeg = 0.0;
    std::vector<double> rows;           ///< Table rows, [t, value] flattened.

    /// @brief The library's view of this channel (rows by pointer).
    foilcfd_motion_channel toAbi() const {
        foilcfd_motion_channel c{};
        c.kind = kind;
        c.mean = mean;
        c.amplitude = amplitude;
        c.frequency_hz = frequencyHz;
        c.phase_deg = phaseDeg;
        c.table = rows.empty() ? nullptr : rows.data();
        c.table_rows = static_cast<int32_t>(rows.size() / 2);
        return c;
    }
};

/// @brief A rotor speed: a number or a table, either in rpm or rad/s.
inline Table rotorSpeed(const Value& j, const std::string& where, bool rpm) {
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
    Table  angleTable;            ///< Rotation table [rad] when the rotation is a table (empty: none).

    // ---- prescribed rigid motion (body "motion", foilcfd_set_body_motion) ----
    bool        scheduled = false;   ///< The body follows a prescribed motion.
    ChannelSpec rotChannel;          ///< theta(t) [rad].
    ChannelSpec transChannel[FOILCFD_MAX_TRANSLATION_CHANNELS]; ///< s_k(t) [m].
    double      transDir[FOILCFD_MAX_TRANSLATION_CHANNELS][3] = {}; ///< Their directions (world).
    double      motionStart = 0.0;   ///< motion.start_s [s].
    bool        hasTranslation = false; ///< At least one translation channel.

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
inline double wholeIn(const Value& v, const std::string& where, double lo, double hi) {
    const double x = num(v, where);
    if (x != std::floor(x) || x < lo || x > hi) {
        char range[96];
        std::snprintf(range, sizeof range, "a whole number from %.10g to %.10g", lo, hi);
        throw CaseError(where + " must be " + range);
    }
    return x;
}

/// @brief A number within [lo, hi] at @p where.
inline double numIn(const Value& v, const std::string& where, double lo, double hi) {
    const double x = num(v, where);
    if (x < lo || x > hi) {
        char range[96];
        std::snprintf(range, sizeof range, "from %.10g to %.10g", lo, hi);
        throw CaseError(where + " must be " + range);
    }
    return x;
}

/// @brief A required key of an object.
inline const Value& need(const Value& obj, const char* key, const std::string& where) {
    const Value* v = obj.find(key);
    if (!v) throw CaseError(where + "." + key + " is required");
    return *v;
}

/**
 * @brief Parse one motion channel: a table [[t, value], ...] or a sine
 *        { "mean", "amplitude", "frequency_hz", "phase_deg" } (mean and phase
 *        optional, 0). Values are in the case's unit (degrees for a rotation,
 *        metres for a translation), checked against +-@p limit (|mean| +
 *        |amplitude| for a sine) and multiplied by @p scale into the library's.
 */
inline ChannelSpec motionChannel(const Value& j, const std::string& where, double limit, double scale) {
    ChannelSpec c;
    if (j.isArray()) {
        const Table t = table(j, where, -limit, limit, scale);
        c.kind = FOILCFD_CHANNEL_TABLE;
        for (std::size_t i = 0; i < t.t.size(); ++i) {
            c.rows.push_back(t.t[i]);
            c.rows.push_back(t.v[i]);
        }
        return c;
    }
    if (!j.isObject())
        throw CaseError(where + " must be a table [[t, value], ...] or a sine {\"mean\", \"amplitude\", \"frequency_hz\", \"phase_deg\"}");
    onlyKeys(j, where, {"mean", "amplitude", "frequency_hz", "phase_deg"});
    const double mean = optNum(j, "mean", 0.0, where);
    const double amp = num(need(j, "amplitude", where), where + ".amplitude");
    const double f = num(need(j, "frequency_hz", where), where + ".frequency_hz");
    const double ph = optNum(j, "phase_deg", 0.0, where);
    if (!(f > 0.0) || f > 1.0e6) throw CaseError(where + ".frequency_hz must be above 0 and at most 1e6");
    if (std::fabs(mean) + std::fabs(amp) > limit) {
        char lim[64];
        std::snprintf(lim, sizeof lim, "%.10g", limit);
        throw CaseError(where + ": |mean| + |amplitude| must be at most " + lim);
    }
    if (std::fabs(ph) > 3600.0) throw CaseError(where + ".phase_deg must be within +-3600");
    c.kind = FOILCFD_CHANNEL_SINE;
    c.mean = mean * scale;
    c.amplitude = amp * scale;
    c.frequencyHz = f;
    c.phaseDeg = ph;
    return c;
}

/// @brief A table of rows of three numbers, flattened row by row.
/// @param shape The row as the error names it, e.g. "[r_m, chord_m, twist_deg]".
inline std::vector<double> rows3(const Value& j, const std::string& where, std::size_t lo, std::size_t hi,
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
inline foilcfd_polar polarFrom(const Value& j, const std::string& where) {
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
inline void parseModel(const Value& b, const std::string& w, BodySpec& s) {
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

/// @brief Little-endian appenders (every platform this builds on is
/// little-endian; the static check keeps it honest).
template <typename T>
inline void put(std::string& out, T v) {
    static_assert(std::is_trivially_copyable_v<T>);
    char b[sizeof(T)];
    std::memcpy(b, &v, sizeof(T));
    out.append(b, sizeof(T));
}

/// @brief IEEE 754 binary16 bits of @p f, rounded to nearest even. NaN is
/// the quiet 0x7E00 (docs/FIELD_FRAMES.md); past 65504 is infinity.
inline std::uint16_t toHalf(float f) {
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

/// @brief The float a binary16 bit pattern holds (exact: every binary16
/// value is a float). The reverse of toHalf.
inline float halfToFloat(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1fu;
    const std::uint32_t man = h & 0x3ffu;
    std::uint32_t bits;
    if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (man << 13); // infinity or NaN
    } else if (exp != 0) {
        bits = sign | ((exp + 112u) << 23) | (man << 13); // normal
    } else if (man == 0) {
        bits = sign; // zero
    } else {
        // ---- subnormal: shift the mantissa up until its leading one is the
        //      implicit bit, lowering the exponent as it goes ----
        std::uint32_t m = man;
        int e = -1;
        do { m <<= 1; ++e; } while ((m & 0x400u) == 0);
        bits = sign | (static_cast<std::uint32_t>(112 - e) << 23) | ((m & 0x3ffu) << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

/// @brief Write @p bytes to @p file through a temporary and a rename.
inline void writeFileAtomic(const fs::path& file, const std::string& bytes, const char* what) {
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

// ===========================================================================
// The parsed case
// ===========================================================================

/// @brief A "preview" block: small flow pictures a batch run writes while
/// it runs (docs/LIVE.md, "Preview file"), so a job list can show the run
/// before it ends. Wall-clock cadence: a preview never changes the run.
struct PreviewSpec {
    bool   on = false;
    double everyS = 1.0;      ///< Wall seconds between pictures (0.1 .. 60).
    int    quantity = 0;      ///< foilcfd_slice_quantity.
    int    axis = 2;          ///< Plane normal, grid axis 0 x, 1 y, 2 z.
    bool   hasPosition = false;
    double positionM = 0.0;   ///< Tunnel-frame coordinate of the plane [m].
    int    maxPixels = 256;   ///< Longest side of the picture (32 .. 1024).
};

/// @brief Everything parseCase reads. Pointers point into root, which the
/// spec owns, so they stay valid as long as the spec does (never copy it).
struct CaseSpec {
    Value root;                     ///< The case JSON.
    fs::path caseDir;               ///< Relative STL paths start here.
    foilcfd_config cfg{};           ///< The library configuration.
    std::vector<BodySpec> specs;    ///< Bodies, in case order.
    bool   groundOn = false;
    double groundVel[3] = {0, 0, 0};
    Table  speedTable;              ///< motion.speed_ms (empty: none).
    Table  yawTable;                ///< motion.yaw_deg, in radians (empty: none).
    double inflowLen = 0.0;         ///< |inflow| at the build [m/s].
    // ---- the batch run's own keys (foilcfd_live accepts and ignores them) ----
    const Value* run = nullptr;
    const Value* stepsV = nullptr;
    const Value* timeV = nullptr;
    double maxSteps = 5.0e6;
    double avgFrac = 0.5;
    bool   surfaceLoads = false;
    std::int64_t surfFramesN = 0;
    double surfFramesEvery = 0.0;
    bool   surfFrames = false;
    double historyEvery = 0.0;
    double fieldEvery = 0.0;
    int    fieldDown = 0;
    /// field_frames.velocity: the frames also carry the mean velocity
    /// (velocity_ms, three binary16 per frame cell, docs/FIELD_FRAMES.md).
    bool   fieldVelocity = false;
    PreviewSpec preview;
    CaseSpec() = default;
    CaseSpec(const CaseSpec&) = delete;
    CaseSpec& operator=(const CaseSpec&) = delete;
};

/// @brief Parse a "preview" block into @p p (see PreviewSpec).
inline void parsePreview(const Value& pv, PreviewSpec& p) {
    onlyKeys(pv, "preview", {"every_s", "quantity", "axis", "position_m", "max_pixels"});
    p.on = true;
    if (const Value* e = pv.find("every_s")) p.everyS = numIn(*e, "preview.every_s", 0.1, 60.0);
    if (const Value* q = pv.find("quantity")) {
        if (!q->isString() || (q->s != "speed" && q->s != "pressure" && q->s != "vorticity"))
            throw CaseError("preview.quantity must be \"speed\", \"pressure\" or \"vorticity\"");
        p.quantity = q->s == "speed" ? FOILCFD_SLICE_SPEED : q->s == "pressure" ? FOILCFD_SLICE_PRESSURE
                                                                                : FOILCFD_SLICE_VORTICITY;
    }
    if (const Value* a = pv.find("axis")) {
        if (!a->isString() || (a->s != "x" && a->s != "y" && a->s != "z"))
            throw CaseError("preview.axis must be \"x\", \"y\" or \"z\"");
        p.axis = a->s[0] - 'x';
    }
    if (const Value* pos = pv.find("position_m")) {
        p.positionM = num(*pos, "preview.position_m");
        p.hasPosition = true;
    }
    if (const Value* m = pv.find("max_pixels"))
        p.maxPixels = static_cast<int>(wholeIn(*m, "preview.max_pixels", 32.0, 1024.0));
}

/// @brief Read and check the case at @p casePath into @p cs. Throws
/// CaseError worded for the person who wrote the file.
inline void parseCase(const fs::path& casePath, CaseSpec& cs) {
    std::string text;
    {
        std::ifstream in(casePath, std::ios::binary);
        if (!in) throw CaseError("cannot open the case file " + utf8(casePath));
        std::ostringstream ss;
        ss << in.rdbuf();
        text = ss.str();
    }
    Value& c = cs.root;
    try {
        c = foilcfd::json::parse(text);
    } catch (const foilcfd::json::ParseError& e) {
        throw CaseError(e.what());
    }
    onlyKeys(c, "case", {"foilcfd_case", "name", "domain", "air", "inflow_ms", "ground",
                         "bodies", "run", "lattice", "device", "wall_model",
                         "surface_loads", "motion", "history", "field_frames", "preview"});
    const Value* schema = c.find("foilcfd_case");
    if (!schema || !schema->isNumber() || schema->n != kCaseSchema)
        throw CaseError("case.foilcfd_case must be 1 (this runner reads schema 1)");
    cs.caseDir = casePath.parent_path();
    const fs::path& caseDir = cs.caseDir;

    foilcfd_config& cfg = cs.cfg;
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
    bool& surfaceLoads = cs.surfaceLoads;
    std::int64_t& surfFramesN = cs.surfFramesN;  // frames: N
    double& surfFramesEvery = cs.surfFramesEvery;  // every_s: T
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
    cs.surfFrames = surfFramesN > 0 || surfFramesEvery > 0.0;
    // history: the load-sample interval in seconds, and the columnar history.
    double& historyEvery = cs.historyEvery;
    if (const Value* h = c.find("history")) {
        onlyKeys(*h, "history", {"every_s"});
        historyEvery = num(need(*h, "every_s", "history"), "history.every_s");
        if (!(historyEvery > 0.0) || historyEvery > 1.0e4)
            throw CaseError("history.every_s must be above 0 and at most 10000");
    }
    // field_frames: flow snapshots (docs/FIELD_FRAMES.md).
    double& fieldEvery = cs.fieldEvery;
    int& fieldDown = cs.fieldDown;
    if (const Value* ff = c.find("field_frames")) {
        onlyKeys(*ff, "field_frames", {"every_s", "downsample", "velocity"});
        fieldEvery = num(need(*ff, "every_s", "field_frames"), "field_frames.every_s");
        if (!(fieldEvery > 0.0) || fieldEvery > 1.0e4)
            throw CaseError("field_frames.every_s must be above 0 and at most 10000");
        fieldDown = static_cast<int>(wholeIn(need(*ff, "downsample", "field_frames"), "field_frames.downsample",
                                             1.0, 64.0));
        // velocity (optional, false): the mean velocity per frame cell as a
        // third quantity, for a host that draws the flow in 3-D from a
        // recording (streamlines, particles, vortex surfaces). Opt in: it
        // adds three halves per cell, 2.5x a frame's size.
        if (const Value* v = ff->find("velocity")) {
            if (!v->isBool()) throw CaseError("field_frames.velocity must be true or false");
            cs.fieldVelocity = v->b;
        }
    }
    // motion: the body's speed over time, and the inflow's yaw over time
    // (the body's heading to its path: foilcfd_set_inflow_yaw). Either or
    // both; a yaw needs the periodic side walls the library asks for, said
    // here so the case is refused before the build.
    Table& speedTable = cs.speedTable;
    Table& yawTable = cs.yawTable;
    if (const Value* m = c.find("motion")) {
        onlyKeys(*m, "motion", {"speed_ms", "yaw_deg"});
        const Value* sp = m->find("speed_ms");
        const Value* yw = m->find("yaw_deg");
        if (!sp && !yw) throw CaseError("motion needs speed_ms, yaw_deg or both");
        if (sp) {
            speedTable = table(*sp, "motion.speed_ms", 0.0, 1000.0);
            if (!(speedTable.maxAbs() > 0.0)) throw CaseError("motion.speed_ms is 0 throughout");
        }
        if (yw) {
            yawTable = table(*yw, "motion.yaw_deg", -FOILCFD_MAX_INFLOW_YAW_DEG, FOILCFD_MAX_INFLOW_YAW_DEG,
                             3.14159265358979323846 / 180.0);
            if (cfg.side_walls != FOILCFD_SIDES_PERIODIC)
                throw CaseError("motion.yaw_deg turns the inflow across the tunnel: give domain.side_walls \"periodic\"");
        }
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
    bool& groundOn = cs.groundOn;
    double (&groundVel)[3] = cs.groundVel;
    if (const Value* g = c.find("ground")) {
        onlyKeys(*g, "ground", {"velocity_ms"});
        groundOn = true;
        optVec3(*g, "velocity_ms", "ground", groundVel);
    }

    // bodies
    std::vector<BodySpec>& specs = cs.specs;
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
                // ---- a prescribed rigid motion (foilcfd_set_body_motion): a
                //      rotation about axis / point_m and up to three
                //      translations, each a table or a sine ----
                const std::string wm = w + ".motion";
                if (s.rotor) throw CaseError(wm + " cannot go with rotor (a rotor already turns)");
                onlyKeys(*m, wm, {"rotation_deg", "axis", "point_m", "translation", "start_s", "revoxelize_every"});
                const Value* rd = m->find("rotation_deg");
                const Value* tr = m->find("translation");
                if (!rd && !tr) throw CaseError(wm + " needs rotation_deg, translation or both");
                const double deg = 3.14159265358979323846 / 180.0;
                if (rd) {
                    s.rotChannel = motionChannel(*rd, wm + ".rotation_deg", 3600.0, deg);
                    if (s.rotChannel.kind == FOILCFD_CHANNEL_TABLE) s.angleTable = table(*rd, wm + ".rotation_deg", -3600.0, 3600.0, deg);
                    if (!optVec3(*m, "axis", wm, s.axis)) throw CaseError(wm + ".axis is required with rotation_deg");
                    if (!(std::sqrt(s.axis[0] * s.axis[0] + s.axis[1] * s.axis[1] + s.axis[2] * s.axis[2]) > 0.0))
                        throw CaseError(wm + ".axis must not be zero");
                }
                // The hinge point: required with a rotation, the placed origin otherwise.
                if (!optVec3(*m, "point_m", wm, s.point) && rd) throw CaseError(wm + ".point_m is required with rotation_deg");
                if (tr) {
                    if (!tr->isArray() || tr->a.empty() || tr->a.size() > FOILCFD_MAX_TRANSLATION_CHANNELS)
                        throw CaseError(wm + ".translation must be a list of 1 to 3 { \"direction\": [x, y, z], \"m\": table or sine }");
                    for (std::size_t k = 0; k < tr->a.size(); ++k) {
                        const std::string wk = wm + ".translation[" + std::to_string(k) + "]";
                        onlyKeys(tr->a[k], wk, {"direction", "m"});
                        double* d = s.transDir[k];
                        if (!optVec3(tr->a[k], "direction", wk, d)) throw CaseError(wk + ".direction is required");
                        if (!(std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) > 0.0))
                            throw CaseError(wk + ".direction must not be zero");
                        s.transChannel[k] = motionChannel(need(tr->a[k], "m", wk), wk + ".m", 1.0e4, 1.0);
                    }
                    s.hasTranslation = true;
                }
                s.motionStart = optNum(*m, "start_s", 0.0, wm);
                if (s.motionStart < 0.0 || s.motionStart > 1.0e4) throw CaseError(wm + ".start_s must be 0 to 10000 s");
                const double ev = optNum(*m, "revoxelize_every", 0.0, wm);
                if (ev != std::floor(ev) || ev < 0 || ev > 1.0e9)
                    throw CaseError(wm + ".revoxelize_every must be a whole number from 0 to 1e9");
                s.revoxEvery = static_cast<int>(ev);
                s.scheduled = true;
            }
            specs.push_back(s);
        }
    }

    // run
    const Value* run = c.find("run");
    cs.run = run;
    if (!run) throw CaseError("case.run is required");
    onlyKeys(*run, "run", {"steps", "sim_time_s", "sample_every", "average_last_fraction", "max_steps"});
    const Value* stepsV = run->find("steps");
    const Value* timeV = run->find("sim_time_s");
    cs.stepsV = stepsV;
    cs.timeV = timeV;
    if ((stepsV != nullptr) == (timeV != nullptr))
        throw CaseError("run needs exactly one of steps and sim_time_s");
    const double maxSteps = cs.maxSteps = optNum(*run, "max_steps", 5.0e6, "run");
    if (maxSteps != std::floor(maxSteps) || maxSteps < 1 || maxSteps > 1.0e9)
        throw CaseError("run.max_steps must be a whole number from 1 to 1e9");
    double& avgFrac = cs.avgFrac;
    avgFrac = optNum(*run, "average_last_fraction", 0.5, "run");
    if (!(avgFrac > 0.0) || avgFrac > 1.0) throw CaseError("run.average_last_fraction must be in (0, 1]");
    if (historyEvery > 0.0 && run->find("sample_every"))
        throw CaseError("history.every_s and run.sample_every both set the load-sample interval; give one");

    // A speed table scales the inflow and the ground: built at the table's
    // largest speed (the time step must hold it), then set to the table.
    double& inflowLen = cs.inflowLen;
    inflowLen = std::sqrt(cfg.inflow_ms[0] * cfg.inflow_ms[0] + cfg.inflow_ms[1] * cfg.inflow_ms[1]
                                 + cfg.inflow_ms[2] * cfg.inflow_ms[2]);
    if (yawTable.on() && !(inflowLen > 0.0))
        throw CaseError("motion.yaw_deg needs inflow_ms to give the direction it turns from");
    if (speedTable.on()) {
        if (!(inflowLen > 0.0))
            throw CaseError("motion.speed_ms needs inflow_ms to give the direction of travel");
        const double k = speedTable.maxAbs() / inflowLen;
        for (int q = 0; q < 3; ++q) { cfg.inflow_ms[q] *= k; groundVel[q] *= k; }
        inflowLen = speedTable.maxAbs();
    }

    // ---- preview: the batch runner's live pictures (docs/LIVE.md) ----
    if (const Value* pv = c.find("preview")) parsePreview(*pv, cs.preview);
}

/// @brief Create the simulation of @p cs and add its scene: bodies, rotors,
/// rotor models and the ground. The caller builds it (foilcfd_step(sim, 0))
/// and owns the handle. Throws RunError with the library's sentence.
inline foilcfd_sim* createSim(const CaseSpec& cs) {
    if (foilcfd_abi_version() != FOILCFD_ABI_VERSION)
        throw RunError("library ABI " + std::to_string(foilcfd_abi_version()) + " does not match this runner's "
                       + std::to_string(FOILCFD_ABI_VERSION));
    foilcfd_sim* sim = nullptr;
    check(foilcfd_create(&cs.cfg, &sim), nullptr, "create");
    // RAII close until the scene is in: a refusal part-way frees the device.
    struct Closer { foilcfd_sim* s; ~Closer() { foilcfd_destroy(s); } } closer{sim};

    for (std::size_t i = 0; i < cs.specs.size(); ++i) {
        const BodySpec& s = cs.specs[i];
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
        if (s.model == kSpecStl && s.rotor)
            check(foilcfd_set_rotor(sim, idx, s.axis, s.point, s.omega, s.revoxEvery), sim, "rotor");
        if (s.model == kSpecStl && s.scheduled) {
            // ---- the prescribed motion: the library follows it step by step ----
            foilcfd_body_motion mo{};
            mo.struct_size = sizeof(mo);
            for (int k = 0; k < 3; ++k) { mo.axis[k] = s.axis[k]; mo.point_m[k] = s.point[k]; }
            mo.rotation = s.rotChannel.toAbi();
            for (int k = 0; k < FOILCFD_MAX_TRANSLATION_CHANNELS; ++k) {
                mo.translation[k] = s.transChannel[k].toAbi();
                for (int c = 0; c < 3; ++c) mo.directions[k][c] = s.transDir[k][c];
            }
            mo.start_s = s.motionStart;
            mo.revoxelize_every = s.revoxEvery;
            check(foilcfd_set_body_motion(sim, idx, &mo), sim, "body motion");
        }
    }
    if (cs.groundOn) check(foilcfd_set_ground(sim, 1, cs.groundVel), sim, "ground");
    // A yaw table starts the run at its first row (the ground turns with it).
    if (cs.yawTable.on()) check(foilcfd_set_inflow_yaw(sim, cs.yawTable.at(0.0)), sim, "inflow yaw");

    // ---- the scene is in: hand the handle to the caller ----
    closer.s = nullptr;
    return sim;
}

} // namespace cases
} // namespace foilcfd
