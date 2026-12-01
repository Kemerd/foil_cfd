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
 *      sentence naming the key.
 *
 * Exit code 0 = pass.
 */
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
        {"start", R"("bodies": [ { "stl": "box.stl", "scale": 0.05, "translation_m": [0.3, 0.1, 0.1],
                      "motion": { "rotation_deg": [[0, 2], [0.05, 8]], "axis": [0, 0, 1], "point_m": [0.3, 0.1, 0.1] } } ],)",
         "start at 0"},
        {"wall", R"("wall_model": "yes",)", "wall_model"},
        {"speed", R"("motion": { "speed_ms": [[0, 5], [0.05, -1]] },)", "speed_ms"},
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
    std::printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
    return g_failures ? 1 : 0;
}
