/**
 * @file test_run.cpp
 * @brief End-to-end check of the batch runner foilcfd_run (CTest, GPU).
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 *   test_run <path to foilcfd_run> <scratch folder>
 *
 * Writes its own geometry (ASCII STL boxes) and cases into the scratch
 * folder, runs each through foilcfd_run as a child process (the way a job
 * runner starts it) and reads the result JSON and the surface-load files
 * back:
 *
 *   1. Dynamic run with surface loads and plain bounce-back: a cube over a
 *      rolling road whose speed follows a table. The result says which walls
 *      ran, the history carries the table's speed, and the surface-load file
 *      has the layout docs/SURFACE_LOADS.md gives and sums to the body's
 *      mean force.
 *   2. Rotor spin-up table and a pitch schedule: the rotor ends at the
 *      table's speed, the scheduled body follows the table's angle, and the
 *      rotor's surface-load header carries its omega and axis.
 *   3. Bad cases: a table whose times go back, a schedule that does not
 *      start at 0 and a wall_model that is not a boolean each exit 2 with a
 *      sentence naming the key; so do bad rotor-model, history, frame and
 *      field-frame keys.
 *   5. Frames and a rotor model: a cube and an actuator disk with
 *      history.every_s, surface_loads.frames and field_frames. The disk
 *      reports the table's thrust and no surface file; the load history has
 *      one entry per sample in every column; the surface-load frames cut the
 *      averaging window as docs/SURFACE_LOADS.md says and their
 *      sample-weighted mean is the body's mean force; the flow frames have
 *      the layout docs/FIELD_FRAMES.md gives, the inflow speed upstream and
 *      NaN inside the cube.
 *   7. Yawed inflow (motion.yaw_deg): a cube in a periodic tunnel whose
 *      inflow turns to +20 degrees, and the same case turned to -20. The
 *      history carries the table's yaw, the cube's side force points the
 *      way the air goes (-z for a positive yaw: the air runs at
 *      (cos, 0, -sin)), and the two runs mirror each other.
 *   6. Preview: a short case with a "preview" block. The result names the
 *      preview file, and the file holds the FLV1 stream docs/LIVE.md gives:
 *      a hello (kind 1, sequence 0) then one frame (kind 2) whose plane has
 *      pixels and whose flags say it is a preview.
 *   8. Velocity frames: field_frames.velocity adds velocity_ms (three
 *      binary16 per cell, interleaved, tunnel frame) after speed and
 *      pressure; the inflow reads (10, 0, 0) upstream, the speed is the
 *      velocity's magnitude, and a block inside the cube is NaN throughout.
 *   9. A flat plate at zero incidence, real air at the tau floor (8 mm
 *      cells, tau 0.5005): in free stream its lift is near zero; one cell
 *      above a ground running with the air it stays small too (the gap was
 *      once closed to the air the road drags in: 11 times q times the
 *      plate's area).
 *  10. The wall model at low Reynolds number: the same plate with a post
 *      and an overhang on it, one cell over the running ground, wall model
 *      on, for 15 s. It once ran away at step 20679 (a one-cell gap's
 *      wall-normal momentum pumped by the moving wall); it now runs to the
 *      end with every speed under the limiter.
 *
 * Exit code 0 = pass.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h> // WIFEXITED / WEXITSTATUS of std::system
#endif

#include "json_lite.h"

namespace fs = std::filesystem;
using foilcfd::json::Value;

namespace {

int g_failures = 0;

/// @brief Report one check; failures are counted, the run continues.
void expect(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

/// @brief Write an axis-aligned box centred at the origin with unit edges
/// as ASCII STL (outward winding); cases place it with scale/translation_m.
void writeUnitBox(const fs::path& p) {
    static const int faces[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1},
                                    {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
    double v[8][3];
    for (int i = 0; i < 8; ++i) {
        v[i][0] = (i & 1) ? 0.5 : -0.5;
        v[i][1] = (i & 2) ? 0.5 : -0.5;
        v[i][2] = (i & 4) ? 0.5 : -0.5;
    }
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << "solid box\n";
    for (const auto& q : faces) {
        const int tris[2][3] = {{q[0], q[1], q[2]}, {q[0], q[2], q[3]}};
        for (const auto& t : tris) {
            f << " facet normal 0 0 0\n  outer loop\n";
            for (int k : t) f << "   vertex " << v[k][0] << " " << v[k][1] << " " << v[k][2] << "\n";
            f << "  endloop\n endfacet\n";
        }
    }
    f << "endsolid box\n";
}

/// @brief Write an axis-aligned box from @p lo to @p hi [m] as ASCII STL
/// (outward winding), for cases whose bodies are not cubes.
void writeBox(const fs::path& p, const double lo[3], const double hi[3]) {
    static const int faces[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1},
                                    {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
    double v[8][3];
    for (int i = 0; i < 8; ++i)
        for (int k = 0; k < 3; ++k) v[i][k] = ((i >> k) & 1) ? hi[k] : lo[k];
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.precision(9);
    f << "solid box\n";
    for (const auto& q : faces) {
        const int tris[2][3] = {{q[0], q[1], q[2]}, {q[0], q[2], q[3]}};
        for (const auto& t : tris) {
            f << " facet normal 0 0 0\n  outer loop\n";
            for (int k : t) f << "   vertex " << v[k][0] << " " << v[k][1] << " " << v[k][2] << "\n";
            f << "  endloop\n endfacet\n";
        }
    }
    f << "endsolid box\n";
}

/// @brief Write a text file.
void writeText(const fs::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << text;
}

/// @brief Read a whole file (empty when missing).
std::string readAll(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/// @brief Run foilcfd_run on @p casePath with --out @p out, return its exit
/// code (-1 when it could not be started).
int runCase(const std::string& runner, const fs::path& casePath, const fs::path& out) {
    std::string cmd = "\"\"" + runner + "\" \"" + casePath.string() + "\" --out \"" + out.string() + "\" --quiet\"";
#ifndef _WIN32
    // cmd.exe wants the whole line quoted once more; /bin/sh does not.
    cmd = cmd.substr(1, cmd.size() - 2);
#endif
    const int rc = std::system(cmd.c_str());
#ifdef _WIN32
    return rc;
#else
    return (rc != -1 && WIFEXITED(rc)) ? WEXITSTATUS(rc) : -1;
#endif
}

/// @brief Parse a result file; an empty object when it does not parse.
Value readResult(const fs::path& p) {
    try {
        return foilcfd::json::parse(readAll(p));
    } catch (...) {
        return Value::object();
    }
}

/// @brief Number at a member path, NaN when absent.
double numAt(const Value& v, std::initializer_list<const char*> path) {
    const Value* cur = &v;
    for (const char* k : path) {
        cur = cur->find(k);
        if (!cur) return NAN;
    }
    return cur->isNumber() ? cur->n : NAN;
}

/// @brief Little-endian reads from a byte string.
template <typename T>
T at(const std::string& b, std::size_t off) {
    T v{};
    if (off + sizeof(T) <= b.size()) std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

// ===========================================================================
// 1. Dynamic run, surface loads, plain bounce-back
// ===========================================================================
void testDynamicSurface(const std::string& runner, const fs::path& dir) {
    std::printf("Dynamic run with surface loads (bounce-back walls)\n");
    writeUnitBox(dir / "box.stl");
    // dt = 0.08 * 0.01 / 10 = 8e-5 s; 1600 steps = 0.128 s. The speed table
    // climbs from 5 to 10 m/s over the first 0.064 s.
    writeText(dir / "dyn.json", R"({
  "foilcfd_case": 1,
  "domain": { "cells": [96, 32, 32], "cell_size_m": 0.01 },
  "air": { "kinematic_viscosity_m2s": 0.02 },
  "inflow_ms": [1, 0, 0],
  "ground": { "velocity_ms": [1, 0, 0] },
  "motion": { "speed_ms": [[0, 5], [0.064, 10]] },
  "bodies": [ { "name": "cube", "stl": "box.stl", "scale": 0.08,
                "translation_m": [0.3, 0.12, 0.16] } ],
  "run": { "steps": 1600, "sample_every": 100, "average_last_fraction": 0.25 },
  "lattice": { "speed": 0.08 },
  "wall_model": false,
  "surface_loads": true
})");
    const fs::path out = dir / "dyn_result.json";
    const int rc = runCase(runner, dir / "dyn.json", out);
    expect(rc == 0, "the dynamic case runs (exit " + std::to_string(rc) + ")");
    const Value r = readResult(out);
    const Value* ok = r.find("ok");
    expect(ok && ok->isBool() && ok->b, "the result says ok");
    const Value* run = r.find("run");
    const Value* wm = run ? run->find("wall_model") : nullptr;
    expect(wm && wm->isBool() && !wm->b, "the result records wall_model false");
    const Value* dyn = run ? run->find("dynamic") : nullptr;
    expect(dyn && dyn->isBool() && dyn->b, "the result records a dynamic run");
    // The history's speed follows the table: 5 + 5 t / 0.064 up to 10.
    const Value* hist = r.find("history");
    bool speedOk = hist && hist->isArray() && hist->a.size() == 16;
    if (speedOk) {
        for (const Value& row : hist->a) {
            const double t = numAt(row, {"time_s"});
            const double v = numAt(row, {"speed_ms"});
            const double want = t >= 0.064 ? 10.0 : 5.0 + 5.0 * t / 0.064;
            speedOk = speedOk && std::fabs(v - want) < 1e-6;
        }
    }
    expect(speedOk, "16 history rows carry the table's speed");
    // Surface loads: the listing, the file layout, the sums.
    const Value* sl = r.find("surface_loads");
    expect(sl && sl->isArray() && sl->a.size() == 1, "one surface-load file is listed");
    if (!(sl && sl->isArray() && sl->a.size() == 1)) return;
    const Value& e = sl->a[0];
    const Value* file = e.find("file");
    expect(file && file->isString() && file->s == "dyn_result.body0.fsl", "the file is named after the result");
    const std::string b = readAll(dir / "dyn_result.body0.fsl");
    const auto nt = at<std::uint64_t>(b, 16);
    expect(b.size() == 128 + 52 * 12 && std::memcmp(b.data(), "FOILSL01", 8) == 0 && at<std::uint32_t>(b, 8) == 1
               && at<std::uint32_t>(b, 12) == 128 && nt == 12 && at<std::uint32_t>(b, 52) == 52,
           "header: magic, version 1, 128 bytes, 12 records of 52 bytes");
    expect(at<std::uint32_t>(b, 48) == 4 && numAt(e, {"samples"}) == 4.0,
           "4 samples averaged (a quarter of 16)");
    expect(std::fabs(at<double>(b, 112) - 1.225) < 1e-12 && at<std::uint32_t>(b, 28) == 0,
           "density 1.225 and not a rotor");
    double F[3] = {0, 0, 0}, area = 0.0;
    bool geomOk = true;
    for (std::uint64_t t = 0; t < nt && b.size() >= 128 + 52 * (t + 1); ++t) {
        const std::size_t o = 128 + 52 * static_cast<std::size_t>(t);
        const float cx = at<float>(b, o), nx = at<float>(b, o + 12), ny = at<float>(b, o + 16),
                    nz = at<float>(b, o + 20);
        area += at<float>(b, o + 24);
        for (int k = 0; k < 3; ++k) F[k] += at<float>(b, o + 28 + 4 * k) + at<float>(b, o + 40 + 4 * k);
        // A face's pressure part lies along its normal.
        const float px = at<float>(b, o + 28), py = at<float>(b, o + 32), pz = at<float>(b, o + 36);
        const float cross = std::fabs(py * nz - pz * ny) + std::fabs(pz * nx - px * nz) + std::fabs(px * ny - py * nx);
        geomOk = geomOk && std::fabs(std::sqrt(nx * nx + ny * ny + nz * nz) - 1.0f) < 1e-5f
                 && cross < 1e-6f + 1e-4f * (std::fabs(px) + std::fabs(py) + std::fabs(pz)) && cx > 0.25f
                 && cx < 0.35f;
    }
    expect(std::fabs(area - 6.0 * 0.08 * 0.08) < 1e-6, "the records' areas add up to the cube's surface");
    expect(geomOk, "unit normals, pressure along them, centroids on the cube");
    const Value* bodies = r.find("bodies");
    double mean[3] = {NAN, NAN, NAN};
    if (bodies && bodies->isArray() && !bodies->a.empty()) {
        const Value* m = bodies->a[0].find("mean");
        const Value* f = m ? m->find("force_n") : nullptr;
        if (f && f->isArray() && f->a.size() == 3)
            for (int k = 0; k < 3; ++k) mean[k] = f->a[static_cast<std::size_t>(k)].n;
    }
    const double err = std::sqrt((F[0] - mean[0]) * (F[0] - mean[0]) + (F[1] - mean[1]) * (F[1] - mean[1])
                                 + (F[2] - mean[2]) * (F[2] - mean[2]));
    std::printf("    records sum to (%.5f, %.5f, %.5f) N, mean force (%.5f, %.5f, %.5f) N\n", F[0], F[1], F[2],
                mean[0], mean[1], mean[2]);
    expect(std::isfinite(err) && mean[0] > 0.0 && err < 2e-3 * std::fabs(mean[0]) + 1e-6,
           "the records sum to the body's mean force (0.2%)");
    expect(numAt(e, {"unmapped_links"}) == 0.0, "no unmapped links");
}

// ===========================================================================
// 2. Rotor spin-up and a pitch schedule
// ===========================================================================
void testSchedules(const std::string& runner, const fs::path& dir) {
    std::printf("Rotor spin-up table and pitch schedule\n");
    // 1200 steps at dt = 0.08 * 0.01 / 10 = 8e-5 s = 0.096 s. The spinner
    // (a 6 cm cube about x) spins up to 600 rpm by 0.04 s; the block (a 5 cm
    // cube) pitches to 8 degrees about z by 0.08 s. Both tables end before
    // the run does.
    writeText(dir / "sched.json", R"({
  "foilcfd_case": 1,
  "domain": { "cells": [96, 40, 40], "cell_size_m": 0.01 },
  "air": { "kinematic_viscosity_m2s": 0.02 },
  "inflow_ms": [10, 0, 0],
  "bodies": [
    { "name": "spinner", "stl": "box.stl", "scale": 0.06, "translation_m": [0.25, 0.2, 0.2],
      "rotor": { "rpm": [[0, 0], [0.04, 600]], "axis": [1, 0, 0], "point_m": [0.25, 0.2, 0.2] } },
    { "name": "block", "stl": "box.stl", "scale": 0.05, "translation_m": [0.6, 0.2, 0.2],
      "motion": { "rotation_deg": [[0, 0], [0.08, 8]], "axis": [0, 0, 1], "point_m": [0.6, 0.2, 0.2] } }
  ],
  "run": { "steps": 1200, "sample_every": 100 },
  "lattice": { "speed": 0.08 },
  "surface_loads": true
})");
    const fs::path out = dir / "sched_result.json";
    const int rc = runCase(runner, dir / "sched.json", out);
    expect(rc == 0, "the schedule case runs (exit " + std::to_string(rc) + ")");
    const Value r = readResult(out);
    const Value* hist = r.find("history");
    if (!(hist && hist->isArray() && !hist->a.empty())) {
        expect(false, "the result has a history");
        return;
    }
    const Value& last = hist->a.back();
    const Value* bodies = last.find("bodies");
    double omega = NAN, angle = NAN;
    if (bodies && bodies->isArray() && bodies->a.size() == 2) {
        omega = numAt(bodies->a[0], {"omega_rads"});
        angle = numAt(bodies->a[1], {"angle_deg"});
    }
    const double wantOmega = 600.0 * 2.0 * 3.14159265358979323846 / 60.0;
    std::printf("    rotor at the end %.3f rad/s (table %.3f), block at %.3f deg (table 8)\n", omega, wantOmega,
                angle);
    expect(std::fabs(omega - wantOmega) < 1e-3 * wantOmega, "the rotor ends at the table's speed");
    expect(std::fabs(angle - 8.0) < 0.25, "the block ends at the table's angle (within 0.25 degrees)");
    // The halfway sample (step 600, t = 0.048 s): the table says 4.8 degrees.
    const Value& mid = hist->a[5];
    const Value* mb = mid.find("bodies");
    const double midAngle = (mb && mb->isArray() && mb->a.size() == 2) ? numAt(mb->a[1], {"angle_deg"}) : NAN;
    const double midWant = 8.0 * numAt(mid, {"time_s"}) / 0.08;
    std::printf("    block at t = %.4f s: %.3f deg (table %.3f)\n", numAt(mid, {"time_s"}), midAngle, midWant);
    expect(std::fabs(midAngle - midWant) < 0.5, "the block follows the table halfway (within 0.5 degrees)");
    const std::string b = readAll(dir / "sched_result.body0.fsl");
    expect(b.size() >= 128 && at<std::uint32_t>(b, 28) == 1 && std::fabs(at<double>(b, 56) - wantOmega) < 1e-3 * wantOmega
               && at<double>(b, 64) == 1.0 && std::fabs(at<double>(b, 88) - 0.25) < 1e-12,
           "the rotor's file carries is_rotor, omega, axis and axis point");
}

// ===========================================================================
// 3. Bad cases
// ===========================================================================
void testRefusals(const std::string& runner, const fs::path& dir) {
    std::printf("Refused cases\n");
    struct Bad {
        const char* name;
        const char* extra;   // spliced into a valid case
        const char* mention; // the error names this
    };
    const Bad bad[] = {
        {"times", R"("motion": { "speed_ms": [[0, 5], [0.05, 8], [0.04, 9]] },)", "strictly increase"},
        {"motion_empty", R"("bodies": [ { "stl": "box.stl", "scale": 0.05, "translation_m": [0.3, 0.1, 0.1],
                      "motion": { "axis": [0, 0, 1], "point_m": [0.3, 0.1, 0.1] } } ],)",
         "rotation_deg, translation or both"},
        {"motion_sine", R"("bodies": [ { "stl": "box.stl", "scale": 0.05, "translation_m": [0.3, 0.1, 0.1],
                      "motion": { "translation": [ { "direction": [0, 1, 0], "m": { "amplitude": 0.01 } } ] } } ],)",
         "frequency_hz"},
        {"wall", R"("wall_model": "yes",)", "wall_model"},
        {"speed", R"("motion": { "speed_ms": [[0, 5], [0.05, -1]] },)", "speed_ms"},
        {"model_stl", R"("bodies": [ { "rotor_model": "disk", "stl": "box.stl",
                      "rotor": { "rpm": 3000, "axis": [-1, 0, 0], "point_m": [0.1, 0.16, 0.16] },
                      "disk": { "hub_radius_m": 0, "tip_radius_m": 0.05, "radial": [[0, 0, 0], [0.05, 1, 0]] } } ],)",
         "does not apply to a rotor model"},
        {"radial_row", R"("bodies": [ { "rotor_model": "disk",
                      "rotor": { "rpm": 3000, "axis": [-1, 0, 0], "point_m": [0.1, 0.16, 0.16] },
                      "disk": { "hub_radius_m": 0, "tip_radius_m": 0.05,
                                "radial": [[0, 0, 0], [0.04, 1, 0], [0.03, 1, 0]] } } ],)",
         "radial[2]"},
        {"polar_key", R"("bodies": [ { "rotor_model": "line", "blades": 2,
                      "rotor": { "rpm": 3000, "axis": [-1, 0, 0], "point_m": [0.1, 0.16, 0.16] },
                      "sections": [[0.01, 0.01, 10], [0.05, 0.01, 5]],
                      "polar": { "cl_alpha_per_rad": 6.28, "alpha0_deg": 0, "cd0": 0.01, "k": 0.01,
                                 "alpha_stall_deg": 12 } } ],)",
         "cl_max"},
        {"disk_speed", R"("bodies": [ { "rotor_model": "disk",
                      "rotor": { "rpm": [[0, 0], [0.01, 3000]], "axis": [-1, 0, 0], "point_m": [0.1, 0.16, 0.16] },
                      "disk": { "hub_radius_m": 0, "tip_radius_m": 0.05, "radial": [[0, 0, 0], [0.05, 1, 0]] } } ],)",
         "one number"},
        {"line_key", R"("bodies": [ { "stl": "box.stl", "scale": 0.05, "blades": 2 } ],)", "needs rotor_model"},
        {"history", R"("history": { "every_s": 0 },)", "history.every_s"},
        {"frames", R"("surface_loads": { "frame": 4 },)", "surface_loads"},
        {"field", R"("field_frames": { "every_s": 0.001, "downsample": 0 },)", "field_frames.downsample"},
        {"field_velocity", R"("field_frames": { "every_s": 0.001, "downsample": 1, "velocity": 1 },)",
         "field_frames.velocity"},
        {"yaw_walls", R"("motion": { "yaw_deg": [[0, 0], [0.01, 5]] },)", "periodic"},
        {"yaw_range", R"("motion": { "yaw_deg": [[0, 0], [0.01, 60]] },)", "motion.yaw_deg[1]"},
    };
    for (const Bad& c : bad) {
        const std::string text = std::string(R"({ "foilcfd_case": 1, )") + c.extra
                               + R"( "domain": { "cells": [32, 32, 32], "cell_size_m": 0.01 },
  "inflow_ms": [10, 0, 0], "run": { "steps": 10 } })";
        const fs::path cp = dir / (std::string("bad_") + c.name + ".json");
        const fs::path out = dir / (std::string("bad_") + c.name + "_result.json");
        writeText(cp, text);
        const int rc = runCase(runner, cp, out);
        const Value r = readResult(out);
        const Value* err = r.find("error");
        const bool named = err && err->isString() && err->s.find(c.mention) != std::string::npos;
        if (err && err->isString()) std::printf("    (%s)\n", err->s.c_str());
        expect(rc == 2 && named, std::string("refused with exit 2, naming \"") + c.mention + "\"");
    }
}

// ===========================================================================
// 5. Frames, load history and a rotor model
// ===========================================================================

/// @brief IEEE 754 binary16 bits to float.
float halfToFloat(std::uint16_t h) {
    const int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    float v;
    if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
    else if (exp == 31) v = man ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(man + 1024), exp - 25);
    return sign ? -v : v;
}

/// @brief Sum of a FOILSL01 file's records (pressure + shear) into F.
void surfaceSum(const std::string& b, double F[3]) {
    F[0] = F[1] = F[2] = 0.0;
    const auto nt = at<std::uint64_t>(b, 16);
    for (std::uint64_t t = 0; t < nt && b.size() >= 128 + 52 * (t + 1); ++t) {
        const std::size_t o = 128 + 52 * static_cast<std::size_t>(t);
        for (int k = 0; k < 3; ++k) F[k] += at<float>(b, o + 28 + 4 * k) + at<float>(b, o + 40 + 4 * k);
    }
}

void testFrames(const std::string& runner, const fs::path& dir) {
    std::printf("Frames, load history and an actuator disk\n");
    // The disk: dT/dr rising linearly to 2 N/m at the 6 cm tip, T = 0.06 N,
    // a light swirl. It sits downstream of the cube.
    writeText(dir / "frames.json", R"({
  "foilcfd_case": 1,
  "domain": { "cells": [96, 32, 32], "cell_size_m": 0.01 },
  "air": { "kinematic_viscosity_m2s": 0.02 },
  "inflow_ms": [10, 0, 0],
  "bodies": [
    { "name": "cube", "stl": "box.stl", "scale": 0.08, "translation_m": [0.3, 0.16, 0.16] },
    { "name": "fan", "rotor_model": "disk",
      "rotor": { "rpm": 3000, "axis": [-1, 0, 0], "point_m": [0.605, 0.16, 0.16] },
      "disk": { "hub_radius_m": 0, "tip_radius_m": 0.06, "radial": [[0, 0, 0], [0.06, 2.0, 0.01]] } }
  ],
  "run": { "steps": 1600, "average_last_fraction": 0.75 },
  "history": { "every_s": 0.008 },
  "lattice": { "speed": 0.08 },
  "surface_loads": { "frames": 5 },
  "field_frames": { "every_s": 0.032, "downsample": 4 }
})");
    const fs::path out = dir / "frames_result.json";
    const int rc = runCase(runner, dir / "frames.json", out);
    expect(rc == 0, "the frames case runs (exit " + std::to_string(rc) + ")");
    const Value r = readResult(out);
    const double dt = numAt(r, {"run", "time_step_s"});
    if (!(dt > 0.0)) {
        expect(false, "the result has a time step");
        return;
    }
    // ---- what the runner should have planned from the case ----
    const auto every = static_cast<std::int64_t>(std::max(1.0, std::round(0.008 / dt)));
    const std::int64_t samples = (1600 + every - 1) / every;
    const auto window = static_cast<std::int64_t>(std::ceil(0.75 * static_cast<double>(samples)));
    const auto fieldStep = static_cast<std::int64_t>(std::max(1.0, std::round(0.032 / dt)));
    const std::int64_t fieldCount = 1600 / fieldStep;
    std::printf("    dt %.6g s: %lld samples every %lld steps, window %lld, %lld flow frames every %lld steps\n", dt,
                static_cast<long long>(samples), static_cast<long long>(every), static_cast<long long>(window),
                static_cast<long long>(fieldCount), static_cast<long long>(fieldStep));

    // ---- the disk ----
    const Value* bodies = r.find("bodies");
    const bool twoBodies = bodies && bodies->isArray() && bodies->a.size() == 2;
    expect(twoBodies, "two bodies in the result");
    if (!twoBodies) return;
    const Value* model = bodies->a[1].find("rotor_model");
    const double thrust = numAt(bodies->a[1], {"rotor", "thrust_n"});
    std::printf("    disk thrust %.5f N (table 0.06)\n", thrust);
    expect(model && model->isString() && model->s == "disk", "the disk is listed as rotor_model disk");
    expect(std::fabs(thrust - 0.06) < 0.01 * 0.06, "the disk reports the table's thrust (1%)");

    // ---- load history: columns of one entry per sample ----
    const Value* lh = r.find("load_history");
    bool lhOk = lh && lh->isObject();
    auto colLen = [](const Value* v) -> std::int64_t {
        return (v && v->isArray()) ? static_cast<std::int64_t>(v->a.size()) : -1;
    };
    if (lhOk) {
        const Value* lb = lh->find("bodies");
        lhOk = colLen(lh->find("step")) == samples && colLen(lh->find("time_s")) == samples && lb && lb->isArray()
               && lb->a.size() == 2 && colLen(lb->a[0].find("force_n")) == samples
               && colLen(lb->a[0].find("moment_nm")) == samples && colLen(lb->a[1].find("thrust_n")) == samples
               && colLen(lb->a[1].find("torque_nm")) == samples && colLen(lb->a[1].find("shaft_power_w")) == samples
               && std::fabs(numAt(*lh, {"every_s"}) - static_cast<double>(every) * dt) < 1e-8 * 0.008;
    }
    expect(lhOk, "load_history: every column holds one entry per sample, every_s is the sample interval");

    // ---- surface-load frames ----
    const Value* sl = r.find("surface_loads");
    expect(sl && sl->isArray() && sl->a.size() == 1, "one averaged surface-load file (the disk has none)");
    const Value* sf = r.find("surface_load_frames");
    const bool fiveFrames = sf && sf->isArray() && sf->a.size() == 5;
    expect(fiveFrames, "five surface-load frames are listed");
    if (fiveFrames) {
        double weighted[3] = {0, 0, 0};
        std::int64_t total = 0;
        bool cutOk = true, filesOk = true;
        for (std::size_t k = 0; k < 5; ++k) {
            const Value& fr = sf->a[k];
            const auto want = static_cast<std::int64_t>((k + 1) * window / 5 - k * window / 5);
            const auto got = static_cast<std::int64_t>(numAt(fr, {"samples"}));
            cutOk = cutOk && got == want
                    && std::fabs(numAt(fr, {"t_s"}) - 0.5 * (numAt(fr, {"from_time_s"}) + numAt(fr, {"to_time_s"})))
                           < 1e-8 * numAt(fr, {"t_s"}); // the JSON keeps 10 digits
            const Value* files = fr.find("files");
            char name[64];
            std::snprintf(name, sizeof name, "frames_result.body0.f%04d.fsl", static_cast<int>(k));
            const Value* fname = (files && files->isArray() && files->a.size() == 1) ? files->a[0].find("file") : nullptr;
            filesOk = filesOk && fname && fname->isString() && fname->s == name;
            const std::string b = readAll(dir / name);
            filesOk = filesOk && b.size() >= 128 && std::memcmp(b.data(), "FOILSL01", 8) == 0
                      && static_cast<std::int64_t>(at<std::uint32_t>(b, 48)) == got;
            double F[3];
            surfaceSum(b, F);
            for (int q = 0; q < 3; ++q) weighted[q] += static_cast<double>(got) * F[q];
            total += got;
        }
        expect(cutOk && total == window, "the frames cut the window as floor(k W / N) and t_s is mid-frame");
        expect(filesOk, "each frame names its body-0 file, a FOILSL01 file with its own sample count");
        const Value* m = bodies->a[0].find("mean");
        const Value* f = m ? m->find("force_n") : nullptr;
        double mean[3] = {NAN, NAN, NAN};
        if (f && f->isArray() && f->a.size() == 3)
            for (int q = 0; q < 3; ++q) mean[q] = f->a[static_cast<std::size_t>(q)].n;
        double err = 0.0;
        for (int q = 0; q < 3; ++q) {
            weighted[q] /= static_cast<double>(std::max<std::int64_t>(total, 1));
            err += (weighted[q] - mean[q]) * (weighted[q] - mean[q]);
        }
        err = std::sqrt(err);
        std::printf("    frames' weighted mean (%.5f, %.5f, %.5f) N, mean force (%.5f, %.5f, %.5f) N\n", weighted[0],
                    weighted[1], weighted[2], mean[0], mean[1], mean[2]);
        expect(std::isfinite(err) && mean[0] > 0.0 && err < 2e-3 * std::fabs(mean[0]) + 1e-6,
               "the frames' sample-weighted mean is the body's mean force (0.2%)");
    }

    // ---- flow frames ----
    const Value* ff = r.find("field_frames");
    const Value* frames = ff ? ff->find("frames") : nullptr;
    const bool countOk = frames && frames->isArray() && static_cast<std::int64_t>(frames->a.size()) == fieldCount;
    expect(countOk, "the flow frames are listed, one per every_s");
    if (!countOk || fieldCount < 1) return;
    bool layoutOk = true;
    for (std::int64_t k = 0; k < fieldCount; ++k) {
        const Value& fr = frames->a[static_cast<std::size_t>(k)];
        char name[64];
        std::snprintf(name, sizeof name, "frames_result.field.f%04d.fff", static_cast<int>(k));
        const Value* fname = fr.find("file");
        const std::int64_t step = (k + 1) * fieldStep;
        const std::string b = readAll(dir / name);
        const std::size_t n = 24 * 8 * 8;
        layoutOk = layoutOk && fname && fname->isString() && fname->s == name
                   && static_cast<std::int64_t>(numAt(fr, {"step"})) == step && b.size() == 256 + 80 + 4 * n
                   && std::memcmp(b.data(), "FOILFF01", 8) == 0 && at<std::uint32_t>(b, 8) == 1
                   && at<std::uint32_t>(b, 12) == 256 && at<std::uint32_t>(b, 16) == 24
                   && at<std::uint32_t>(b, 20) == 8 && at<std::uint32_t>(b, 24) == 8 && at<std::uint32_t>(b, 28) == 2
                   && at<std::uint32_t>(b, 32) == 1 && at<std::uint32_t>(b, 36) == 4
                   && at<std::uint32_t>(b, 40) == 96 && at<std::uint32_t>(b, 44) == 32
                   && at<std::uint32_t>(b, 48) == 32 && at<std::uint32_t>(b, 52) == static_cast<std::uint32_t>(k)
                   && std::fabs(at<double>(b, 56) - static_cast<double>(step) * dt) < 1e-8 * static_cast<double>(step) * dt
                   && std::fabs(at<double>(b, 88) - 0.04) < 1e-12 && at<double>(b, 96) == 1.0
                   && std::fabs(at<double>(b, 168) - 1.225) < 1e-12
                   && at<std::uint64_t>(b, 176) == static_cast<std::uint64_t>(step)
                   && std::strncmp(b.data() + 256, "speed_ms", 32) == 0
                   && std::strncmp(b.data() + 296, "pressure_pa", 32) == 0;
    }
    expect(layoutOk, "every flow frame has the FOILFF01 layout: 24 x 8 x 8 cells, two binary16 quantities");
    // The last frame: the block at the inlet's side carries the inflow,
    // the block inside the cube (cells 28..31, 12..15, 12..15) is NaN.
    char last[64];
    std::snprintf(last, sizeof last, "frames_result.field.f%04d.fff", static_cast<int>(fieldCount - 1));
    const std::string b = readAll(dir / last);
    if (b.size() == 256 + 80 + 4 * 24 * 8 * 8) {
        const std::size_t data = 256 + 80;
        auto speedAt = [&](int i, int j, int k) {
            return halfToFloat(at<std::uint16_t>(b, data + 2 * (static_cast<std::size_t>(i) + 24 * (j + 8 * k))));
        };
        auto pressureAt = [&](int i, int j, int k) {
            return halfToFloat(
                at<std::uint16_t>(b, data + 2 * 24 * 8 * 8 + 2 * (static_cast<std::size_t>(i) + 24 * (j + 8 * k))));
        };
        const float up = speedAt(1, 4, 4), in = speedAt(7, 3, 3), pin = pressureAt(7, 3, 3);
        std::printf("    upstream block %.3f m/s, block inside the cube %g / %g\n", up, in, pin);
        expect(std::fabs(up - 10.0f) < 1.0f, "the block near the inlet moves at the inflow (10%)");
        expect(std::isnan(in) && std::isnan(pin), "the block inside the cube is NaN in both quantities");
    } else {
        expect(false, "the last flow frame is readable");
    }
}

// ===========================================================================
// 4. The build stamp: `foilcfd_run --build-info` prints one JSON object that
//    a host program records (Nihil's package does). No GPU is touched.
// ===========================================================================
void testBuildInfo(const std::string& runner, const fs::path& dir) {
    std::printf("Build stamp\n");
    const fs::path out = dir / "build_info.json";
    // ---- the same quoting as runCase: cmd.exe wants the whole line quoted
    //      once more, /bin/sh does not
    std::string cmd = "\"\"" + runner + "\" --build-info > \"" + out.string() + "\"\"";
#ifndef _WIN32
    cmd = cmd.substr(1, cmd.size() - 2);
#endif
    int rc = std::system(cmd.c_str());
#ifndef _WIN32
    rc = (rc != -1 && WIFEXITED(rc)) ? WEXITSTATUS(rc) : -1;
#endif
    expect(rc == 0, "--build-info exits 0 (exit " + std::to_string(rc) + ")");
    const Value v = readResult(out);
    expect(numAt(v, {"foilcfd_build"}) == 1.0, "the stamp is schema 1");
    expect(numAt(v, {"abi"}) >= 2.0, "the stamp names the library's ABI");
    // ---- the commit is git's full hash, a FOILCFD_BUILD_COMMIT token, or
    //      "unknown"; never empty
    const Value* commit = v.find("commit");
    expect(commit && commit->isString() && !commit->s.empty(), "the stamp names a commit");
    const Value* dirty = v.find("dirty");
    expect(dirty && dirty->isBool(), "the stamp says whether the checkout was dirty");
    const Value* cuda = v.find("cuda");
    const Value* archs = v.find("cuda_archs");
    expect(cuda && cuda->isString() && archs && archs->isString() && !archs->s.empty(),
           "the stamp names the CUDA version and the architectures");
    if (commit && commit->isString() && cuda && cuda->isString() && archs && archs->isString())
        std::printf("    (commit %s, CUDA %s, sm %s)\n", commit->s.c_str(), cuda->s.c_str(), archs->s.c_str());
}

// ===========================================================================
// 6. Preview file (docs/LIVE.md, "Preview file")
// ===========================================================================
void testPreview(const std::string& runner, const fs::path& dir) {
    std::printf("Preview file\n");
    writeUnitBox(dir / "box.stl");
    // ---- 400 steps of a cube in a channel: short, and long enough for the
    //      runner to write at least its first and last pictures ----
    writeText(dir / "preview.json", R"({
  "foilcfd_case": 1,
  "domain": { "cells": [64, 32, 32], "cell_size_m": 0.01 },
  "air": { "kinematic_viscosity_m2s": 0.02 },
  "inflow_ms": [10, 0, 0],
  "bodies": [ { "name": "cube", "stl": "box.stl", "scale": 0.08, "translation_m": [0.2, 0.12, 0.12] } ],
  "run": { "steps": 400 },
  "lattice": { "speed": 0.08 },
  "surface_loads": true,
  "preview": { "every_s": 0.1, "quantity": "speed", "axis": "z", "max_pixels": 64 }
})");
    const fs::path out = dir / "preview_result.json";
    const int rc = runCase(runner, dir / "preview.json", out);
    expect(rc == 0, "the preview case runs (exit " + std::to_string(rc) + ")");
    const Value r = readResult(out);
    const Value* name = r.find("preview");
    expect(name && name->isString() && name->s == "preview_result.preview.flv", "the result names the preview file");
    const std::string b = readAll(dir / "preview_result.preview.flv");
    expect(b.size() >= 16 && b.compare(0, 4, "FLV1") == 0, "the preview file starts with FLV1");
    if (b.size() < 16) return;
    // ---- envelope 1: the hello, sequence 0, a JSON object ----
    const auto kind1 = at<std::uint16_t>(b, 6);
    const auto len1 = at<std::uint32_t>(b, 8);
    const auto seq1 = at<std::uint32_t>(b, 12);
    expect(at<std::uint16_t>(b, 4) == 1 && kind1 == 1 && seq1 == 0, "the first message is the hello (version 1, sequence 0)");
    const std::size_t o2 = 16 + static_cast<std::size_t>(len1);
    bool helloOk = false;
    try {
        const Value h = foilcfd::json::parse(b.substr(16, len1));
        const Value* mode = h.find("mode");
        helloOk = numAt(h, {"foilcfd_live"}) == 1.0 && mode && mode->isString() && mode->s == "preview";
    } catch (...) {
        helloOk = false;
    }
    expect(helloOk, "the hello is JSON naming foilcfd_live 1 and mode preview");
    // ---- envelope 2: the newest frame ----
    expect(b.size() >= o2 + 16 + 128 && b.compare(o2, 4, "FLV1") == 0 && at<std::uint16_t>(b, o2 + 6) == 2,
           "a frame follows the hello");
    if (b.size() < o2 + 16 + 128) return;
    const std::size_t f = o2 + 16;
    const auto len2 = at<std::uint32_t>(b, o2 + 8);
    const auto flags = at<std::uint32_t>(b, f + 40);
    const auto bodies = at<std::uint32_t>(b, f + 44);
    const auto n0 = at<std::uint32_t>(b, f + 56);
    const auto n1 = at<std::uint32_t>(b, f + 60);
    std::printf("    preview frame: %u x %u pixels, %u bodies, flags %u, %u bytes\n", n0, n1, bodies, flags, len2);
    expect(n0 > 0 && n1 > 0 && n0 <= 64 && n1 <= 64, "the frame's plane has pixels, at most max_pixels a side");
    expect((flags & 4u) != 0 && (flags & 8u) == 0, "the frame says preview and carries no velocity planes");
    expect(bodies == 1 && o2 + 16 + len2 == b.size(), "one body, and the frame ends the file");
}

// ===========================================================================
// 7. Yawed inflow
// ===========================================================================
void testYaw(const std::string& runner, const fs::path& dir) {
    std::printf("Yawed inflow (motion.yaw_deg)\n");
    writeUnitBox(dir / "box.stl");
    // dt = 0.08 * 0.01 / 10 = 8e-5 s; 1600 steps = 0.128 s. The yaw turns
    // from 0 to the angle over the first 0.032 s and holds; the loads are
    // averaged over the last quarter. Periodic side walls let the cross
    // flow through; the cube sits mid-tunnel.
    auto caseText = [](double deg) {
        char yaw[64];
        std::snprintf(yaw, sizeof yaw, "%g", deg);
        return std::string(R"({
  "foilcfd_case": 1,
  "domain": { "cells": [96, 32, 48], "cell_size_m": 0.01, "side_walls": "periodic" },
  "air": { "kinematic_viscosity_m2s": 0.02 },
  "inflow_ms": [10, 0, 0],
  "motion": { "yaw_deg": [[0, 0], [0.032, )") + yaw + R"(]] },
  "bodies": [ { "name": "cube", "stl": "box.stl", "scale": 0.08,
                "translation_m": [0.3, 0.16, 0.24] } ],
  "run": { "steps": 1600, "sample_every": 100, "average_last_fraction": 0.25 },
  "lattice": { "speed": 0.08 },
  "wall_model": false
})";
    };
    double fz[2] = {NAN, NAN}, fx[2] = {NAN, NAN};
    const double angle[2] = {20.0, -20.0};
    for (int k = 0; k < 2; ++k) {
        const std::string tag = k == 0 ? "yaw_pos" : "yaw_neg";
        writeText(dir / (tag + ".json"), caseText(angle[k]));
        const fs::path out = dir / (tag + "_result.json");
        const int rc = runCase(runner, dir / (tag + ".json"), out);
        expect(rc == 0, "the yawed case at " + std::to_string(static_cast<int>(angle[k])) + " degrees runs (exit "
                            + std::to_string(rc) + ")");
        const Value r = readResult(out);
        // The history's yaw follows the table: angle * t / 0.032, then held.
        const Value* hist = r.find("history");
        bool yawOk = hist && hist->isArray() && hist->a.size() == 16;
        if (yawOk) {
            for (const Value& row : hist->a) {
                const double t = numAt(row, {"time_s"});
                const double want = t >= 0.032 ? angle[k] : angle[k] * t / 0.032;
                yawOk = yawOk && std::fabs(numAt(row, {"yaw_deg"}) - want) < 1e-6;
            }
        }
        expect(yawOk, "16 history rows carry the table's yaw");
        const Value* bodies = r.find("bodies");
        if (bodies && bodies->isArray() && !bodies->a.empty()) {
            const Value* m = bodies->a[0].find("mean");
            const Value* f = m ? m->find("force_n") : nullptr;
            if (f && f->isArray() && f->a.size() == 3) {
                fx[k] = f->a[0].n;
                fz[k] = f->a[2].n;
            }
        }
        std::printf("    yaw %+.0f deg: mean force x %.5f N, z %.5f N\n", angle[k], fx[k], fz[k]);
    }
    // The air runs at (cos, 0, -sin): a positive yaw pushes the cube to -z.
    expect(fx[0] > 0.0 && fz[0] < -0.1 * fx[0], "+20 degrees: the side force points to -z, over a tenth of the drag");
    expect(fz[1] > 0.1 * fx[1], "-20 degrees: the side force points to +z");
    // Mirror images of one another (the cube and the tunnel are symmetric in z).
    expect(std::fabs(fz[0] + fz[1]) < 0.05 * std::fabs(fz[0]) && std::fabs(fx[0] - fx[1]) < 0.05 * fx[0],
           "the two yaws mirror each other (side force and drag within 5%)");
}

// ===========================================================================
// 8. Velocity in the flow frames (docs/FIELD_FRAMES.md, field_frames.velocity)
// ===========================================================================
void testVelocityFrames(const std::string& runner, const fs::path& dir) {
    std::printf("Velocity in the flow frames\n");
    writeUnitBox(dir / "box.stl");
    // ---- the frames case's tunnel and cube, one frame at the end, no rotor
    writeText(dir / "velocity.json", R"({
  "foilcfd_case": 1,
  "domain": { "cells": [96, 32, 32], "cell_size_m": 0.01 },
  "air": { "kinematic_viscosity_m2s": 0.02 },
  "inflow_ms": [10, 0, 0],
  "bodies": [ { "name": "cube", "stl": "box.stl", "scale": 0.08, "translation_m": [0.3, 0.16, 0.16] } ],
  "run": { "steps": 800 },
  "lattice": { "speed": 0.08 },
  "field_frames": { "every_s": 0.064, "downsample": 4, "velocity": true }
})");
    const fs::path out = dir / "velocity_result.json";
    const int rc = runCase(runner, dir / "velocity.json", out);
    expect(rc == 0, "the velocity-frame case runs (exit " + std::to_string(rc) + ")");
    const Value r = readResult(out);
    // ---- the result lists the third quantity and says velocity
    const Value* ff = r.find("field_frames");
    const Value* qs = ff ? ff->find("quantities") : nullptr;
    const Value* vflag = ff ? ff->find("velocity") : nullptr;
    expect(qs && qs->isArray() && qs->a.size() == 3 && qs->a[2].isString() && qs->a[2].s == "velocity_ms"
               && vflag && vflag->isBool() && vflag->b,
           "the result lists speed_ms, pressure_pa and velocity_ms, and velocity true");
    const Value* frames = ff ? ff->find("frames") : nullptr;
    const Value* fname = (frames && frames->isArray() && !frames->a.empty()) ? frames->a.back().find("file") : nullptr;
    if (!fname || !fname->isString()) {
        expect(false, "a flow frame is listed");
        return;
    }
    // ---- layout: three quantities, the third with three components, 10 bytes a cell
    const std::string b = readAll(dir / fname->s);
    const std::size_t n = 24 * 8 * 8;
    const bool layoutOk = b.size() == 256 + 3 * 40 + 10 * n && std::memcmp(b.data(), "FOILFF01", 8) == 0
                          && at<std::uint32_t>(b, 28) == 3 && std::strncmp(b.data() + 256, "speed_ms", 32) == 0
                          && at<std::uint32_t>(b, 256 + 32) == 1 && std::strncmp(b.data() + 296, "pressure_pa", 32) == 0
                          && at<std::uint32_t>(b, 296 + 32) == 1 && std::strncmp(b.data() + 336, "velocity_ms", 32) == 0
                          && at<std::uint32_t>(b, 336 + 32) == 3;
    expect(layoutOk, "the frame holds three quantities, velocity_ms with three components (10 bytes a cell)");
    if (!layoutOk) return;
    const std::size_t data = 256 + 3 * 40;
    auto idx = [](int i, int j, int k) { return static_cast<std::size_t>(i) + 24 * (static_cast<std::size_t>(j) + 8 * k); };
    auto speedAt = [&](std::size_t c) { return halfToFloat(at<std::uint16_t>(b, data + 2 * c)); };
    auto velAt = [&](std::size_t c, int comp) {
        return halfToFloat(at<std::uint16_t>(b, data + 4 * n + 2 * (3 * c + static_cast<std::size_t>(comp))));
    };
    // ---- upstream: the inflow along +x; the speed is the vector's length
    const std::size_t up = idx(1, 4, 4);
    const float u = velAt(up, 0), v = velAt(up, 1), w = velAt(up, 2);
    std::printf("    upstream block velocity (%.3f, %.3f, %.3f) m/s, speed %.3f\n", u, v, w, speedAt(up));
    expect(std::fabs(u - 10.0f) < 1.0f && std::fabs(v) < 0.5f && std::fabs(w) < 0.5f,
           "the block near the inlet moves at (10, 0, 0) m/s (10 %)");
    double worst = 0.0;
    for (std::size_t c = 0; c < n; ++c) {
        const float s = speedAt(c);
        if (std::isnan(s)) continue;
        const double mag = std::sqrt(double(velAt(c, 0)) * velAt(c, 0) + double(velAt(c, 1)) * velAt(c, 1)
                                     + double(velAt(c, 2)) * velAt(c, 2));
        worst = std::max(worst, std::fabs(mag - s) / std::max(1.0, double(s)));
    }
    expect(worst < 2e-3, "every block's speed is its velocity's length (binary16 rounding)");
    // ---- inside the cube: NaN in every component
    const std::size_t in = idx(7, 3, 3);
    expect(std::isnan(velAt(in, 0)) && std::isnan(velAt(in, 1)) && std::isnan(velAt(in, 2)),
           "the block inside the cube is NaN in all three components");
}

/// @brief The 0.24 x 0.003 x 0.1725 m plate of tests 9 and 10 (the RC car's
/// chassis), its underside @p y0 above the floor, centred across a 0.32 m
/// periodic tunnel.
void writePlate(const fs::path& p, double y0) {
    const double lo[3] = {0.24, y0, 0.16 - 0.08625}, hi[3] = {0.48, y0 + 0.003, 0.16 + 0.08625};
    writeBox(p, lo, hi);
}

/// @brief A real-air case at the tau floor around @p bodies: 100 x 24 x 40
/// cells of 8 mm, periodic sides, 0.9714 m/s (the car's top speed), and a
/// ground running with the air when @p ground is set. @p extra is more
/// case keys, each line ending in a comma.
std::string plateCase(const std::string& bodies, bool ground, bool wallModel, double simTime,
                      const std::string& extra = "") {
    char run[96];
    std::snprintf(run, sizeof run, R"("run": { "sim_time_s": %g, "average_last_fraction": 0.3 },)", simTime);
    return std::string(R"({
  "foilcfd_case": 1,
  "domain": { "cells": [100, 24, 40], "cell_size_m": 0.008, "side_walls": "periodic" },
  "air": { "density_kgm3": 1.225, "kinematic_viscosity_m2s": 1.4607e-5 },
  "inflow_ms": [0.9714, 0, 0],
  )") + (ground ? R"("ground": { "velocity_ms": [0.9714, 0, 0] },)" : "") + R"(
  "bodies": [ )" + bodies + R"( ],
  )" + run + extra + R"(
  "wall_model": )" + (wallModel ? "true" : "false") + "\n}";
}

/// @brief Mean force of body @p i, NaN when the result has none.
void meanForce(const Value& r, std::size_t i, double F[3]) {
    F[0] = F[1] = F[2] = NAN;
    const Value* bodies = r.find("bodies");
    if (!bodies || !bodies->isArray() || bodies->a.size() <= i) return;
    const Value* m = bodies->a[i].find("mean");
    const Value* f = m ? m->find("force_n") : nullptr;
    if (f && f->isArray() && f->a.size() == 3)
        for (int k = 0; k < 3; ++k) F[k] = f->a[static_cast<std::size_t>(k)].n;
}

// ===========================================================================
// 9. A flat plate at zero incidence gives no lift
// ===========================================================================
void testFlatPlate(const std::string& runner, const fs::path& dir) {
    std::printf("Flat plate at zero incidence\n");
    // q times the plate's area: 0.5 * 1.225 * 0.9714^2 * 0.24 * 0.1725
    const double qA = 0.5 * 1.225 * 0.9714 * 0.9714 * 0.24 * 0.1725;
    // ---- in free stream, mid-tunnel
    writePlate(dir / "plate_free.stl", 0.0945);
    writeText(dir / "plate_free.json",
              plateCase(R"({ "name": "plate", "stl": "plate_free.stl", "scale": 1 })", false, false, 3.0));
    int rc = runCase(runner, dir / "plate_free.json", dir / "plate_free_result.json");
    double F[3];
    meanForce(readResult(dir / "plate_free_result.json"), 0, F);
    std::printf("    free stream: drag %.5f N, lift %.5f N (q A %.4f N)\n", F[0], F[1], qA);
    expect(rc == 0 && std::isfinite(F[1]) && std::fabs(F[1]) < 0.02 * qA,
           "in free stream the lift is under 2 % of q A");
    // ---- one cell over a ground running with the air: the gap row lies
    //      between the floor (row 0) and the plate (row 2)
    writePlate(dir / "plate_gap.stl", 0.019);
    writeText(dir / "plate_gap.json",
              plateCase(R"({ "name": "plate", "stl": "plate_gap.stl", "scale": 1 })", true, false, 3.0));
    rc = runCase(runner, dir / "plate_gap.json", dir / "plate_gap_result.json");
    meanForce(readResult(dir / "plate_gap_result.json"), 0, F);
    std::printf("    one cell over the running ground: drag %.5f N, lift %.5f N (%.2f q A)\n", F[0], F[1],
                F[1] / qA);
    expect(rc == 0 && std::isfinite(F[1]) && std::fabs(F[1]) < 0.25 * qA,
           "one cell over the running ground the lift is under a quarter of q A (it was 11 q A)");
}

// ===========================================================================
// 10. The wall model at low Reynolds number
// ===========================================================================
void testLowReWallModel(const std::string& runner, const fs::path& dir) {
    std::printf("Wall model at low Reynolds number\n");
    // ---- the plate one cell over the running ground, a post on it and an
    //      overhang on the post (the corners and gaps of a car's brackets);
    //      Re about 1.6e4 on the plate's length
    writePlate(dir / "lowre_plate.stl", 0.019);
    const double postLo[3] = {0.30, 0.022, 0.12}, postHi[3] = {0.34, 0.06, 0.20};
    const double capLo[3] = {0.28, 0.06, 0.12}, capHi[3] = {0.36, 0.068, 0.20};
    writeBox(dir / "lowre_post.stl", postLo, postHi);
    writeBox(dir / "lowre_cap.stl", capLo, capHi);
    writeText(dir / "lowre.json", plateCase(R"({ "name": "plate", "stl": "lowre_plate.stl", "scale": 1 },
    { "name": "post", "stl": "lowre_post.stl", "scale": 1 },
    { "name": "cap", "stl": "lowre_cap.stl", "scale": 1 })",
                                            true, true, 15.0,
                                            R"( "field_frames": { "every_s": 15, "downsample": 1, "velocity": true },)"));
    const fs::path out = dir / "lowre_result.json";
    const int rc = runCase(runner, dir / "lowre.json", out);
    const Value r = readResult(out);
    const Value* err = r.find("error");
    if (err && err->isString()) std::printf("    (%s)\n", err->s.c_str());
    const double steps = numAt(r, {"run", "steps"});
    std::printf("    %g steps, tau %.4f, wall model %s\n", steps, numAt(r, {"run", "tau"}),
                (r.find("run") && r.find("run")->find("wall_model") && r.find("run")->find("wall_model")->isBool()
                 && r.find("run")->find("wall_model")->b) ? "on" : "off");
    expect(rc == 0 && steps > 22000, "the low-Reynolds case with the wall model runs to its end");
    // ---- the last frame: no block at the velocity limiter (0.30 lattice,
    //      3.64 m/s here); the air under the plate stays below 3 times the inflow
    const Value* ff = r.find("field_frames");
    const Value* frames = ff ? ff->find("frames") : nullptr;
    const Value* fname = (frames && frames->isArray() && !frames->a.empty()) ? frames->a.back().find("file") : nullptr;
    const std::string b = (fname && fname->isString()) ? readAll(dir / fname->s) : std::string();
    const std::size_t n = 100 * 24 * 40;
    if (b.size() != 256 + 3 * 40 + 10 * n) {
        expect(false, "the low-Reynolds case's last flow frame is readable");
        return;
    }
    float fastest = 0.0f;
    for (std::size_t c = 0; c < n; ++c) {
        const float s = halfToFloat(at<std::uint16_t>(b, 256 + 3 * 40 + 2 * c));
        if (std::isfinite(s)) fastest = std::max(fastest, s);
    }
    std::printf("    fastest air in the last frame %.3f m/s (inflow 0.9714, limiter 3.64)\n", fastest);
    expect(fastest < 3.0f * 0.9714f, "no air in the last frame runs at more than 3 times the inflow");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3 || !argv[1] || !argv[2]) {
        std::fprintf(stderr, "usage: test_run <foilcfd_run> <scratch folder>\n");
        return 2;
    }
    const std::string runner = argv[1];
    const fs::path dir = fs::path(argv[2]);
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create %s\n", dir.string().c_str());
        return 2;
    }
    testDynamicSurface(runner, dir);
    testSchedules(runner, dir);
    testRefusals(runner, dir);
    testBuildInfo(runner, dir);
    testFrames(runner, dir);
    testPreview(runner, dir);
    testYaw(runner, dir);
    testVelocityFrames(runner, dir);
    testFlatPlate(runner, dir);
    testLowReWallModel(runner, dir);
    std::printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
    return g_failures ? 1 : 0;
}
