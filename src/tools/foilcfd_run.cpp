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
 *     "bodies": [ { "name": "...", "stl": "path relative to the case file",
 *                   "scale": 0.001, "rotation_axis": [0,1,0],
 *                   "rotation_deg": 0, "translation_m": [x,y,z],
 *                   "moment_ref_m": [x,y,z],            (optional)
 *                   "rotor": { "rpm": 12000 | "omega_rads": 1256.6,
 *                              "axis": [1,0,0], "point_m": [x,y,z],
 *                              "revoxelize_every": 0 } } ],   (optional)
 *     "run": { "steps": N | "sim_time_s": T,            (exactly one)
 *              "sample_every": S,                       (optional, ~200 samples)
 *              "average_last_fraction": 0.5,            (optional, (0, 1])
 *              "max_steps": 5000000 },                  (optional cap)
 *     "lattice": { "speed": 0.08, "reference_speed_ms": 0 },  (optional)
 *     "device": { "index": -1, "uuid": "GPU-..." }      (optional)
 *   }
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "foilcfd/foilcfd.h"
#include "json_lite.h"

namespace fs = std::filesystem;
using foilcfd::json::Value;

namespace {

/// Schema numbers this runner reads and writes.
constexpr int kCaseSchema = 1;
constexpr int kResultSchema = 1;

/// tau below which the result warns that the walls are under-resolved
/// (foilcfd.h, "Resolution": 0.548 measured clean, 0.5048 not).
constexpr double kResolvedTau = 0.52;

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
    double omega = 0.0;
    int    revoxEvery = 0;
};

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

/// @brief Run one case and fill @p result. Throws CaseError / RunError.
void runCase(const fs::path& casePath, bool quiet, Value& result) {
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
                         "bodies", "run", "lattice", "device"});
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
                            "translation_m", "moment_ref_m", "rotor"});
            BodySpec s;
            const Value* nm = b.find("name");
            s.name = (nm && nm->isString()) ? nm->s : ("body " + std::to_string(i));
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
            s.hasRef = optVec3(b, "moment_ref_m", w, s.ref);
            if (const Value* r = b.find("rotor")) {
                const std::string wr = w + ".rotor";
                onlyKeys(*r, wr, {"rpm", "omega_rads", "axis", "point_m", "revoxelize_every"});
                const Value* rpm = r->find("rpm");
                const Value* om = r->find("omega_rads");
                if ((rpm != nullptr) == (om != nullptr))
                    throw CaseError(wr + " needs exactly one of rpm and omega_rads");
                s.omega = rpm ? num(*rpm, wr + ".rpm") * 2.0 * 3.14159265358979323846 / 60.0
                              : num(*om, wr + ".omega_rads");
                if (!optVec3(*r, "axis", wr, s.axis)) throw CaseError(wr + ".axis is required");
                if (!optVec3(*r, "point_m", wr, s.point)) throw CaseError(wr + ".point_m is required");
                const double ev = optNum(*r, "revoxelize_every", 0.0, wr);
                if (ev != std::floor(ev) || ev < 0 || ev > 100000)
                    throw CaseError(wr + ".revoxelize_every must be a whole number from 0 to 100000");
                s.revoxEvery = static_cast<int>(ev);
                s.rotor = true;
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
        check(foilcfd_add_stl_file(sim, s.stlPath.c_str(), &s.tr, &idx), sim, ("body " + s.name).c_str());
        if (s.hasRef) check(foilcfd_set_moment_reference(sim, idx, s.ref), sim, "moment point");
        if (s.rotor) check(foilcfd_set_rotor(sim, idx, s.axis, s.point, s.omega, s.revoxEvery), sim, "rotor");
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

    // ---- stepping with load samples ------------------------------------------
    const std::size_t nb = specs.size();
    std::vector<std::vector<Sample>> hist(nb);
    std::vector<Sample> groundHist;
    std::vector<int64_t> sampleSteps;
    Value history = Value::array();
    int64_t done = 0;
    while (done < total) {
        const int64_t k = std::min(every, total - done);
        check(foilcfd_step(sim, k), sim, "step");
        done += k;
        Value row = Value::object();
        row.set("step", Value::number(static_cast<double>(done)));
        row.set("time_s", Value::number(static_cast<double>(done) * info.time_step_s));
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
    result.set("run", std::move(run_));

    Value warnings = Value::array();
    if (info.tau_clamped)
        warnings.push(Value::string("The target Reynolds number is out of reach at this cell size; "
                                    "the LES model carries the unresolved part (reynolds_effective)."));
    if (info.ramping)
        warnings.push(Value::string("The run ended inside the startup ramp; the loads are a transient."));
    // Below this tau the bounce-back walls no longer resolve the flow next to
    // them (measured: see "Resolution" in foilcfd.h), so say so with the number.
    if (info.tau > 0.0 && info.tau < kResolvedTau) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.4f", info.tau);
        warnings.push(Value::string(std::string("tau is ") + buf
                                    + ", below 0.52: the walls are under-resolved, so friction, the "
                                      "ground's effect and other near-wall loads are qualitative. A finer "
                                      "cell, a higher lattice.speed (up to 0.12) or a higher viscosity "
                                      "raises tau."));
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
        Value geo = Value::object();
        geo.set("triangles", Value::number(static_cast<double>(bi.triangles)));
        geo.set("open_edges", Value::number(static_cast<double>(bi.open_edges)));
        geo.set("solid_cells", Value::number(static_cast<double>(bi.solid_cells)));
        geo.set("odd_parity_rows", Value::number(bi.odd_parity_rows));
        b.set("geometry", std::move(geo));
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
        runCase(fs::path(reinterpret_cast<const char8_t*>(casePath.c_str())), quiet, result);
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
