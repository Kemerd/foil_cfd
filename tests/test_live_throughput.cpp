/**
 * @file test_live_throughput.cpp
 * @brief What a foilcfd_step call costs beside its steps once surfaces are
 *        armed (docs/LIVE.md, "Throughput"), and the live tool's chunk rule.
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 *   test_live_throughput <scratch folder>             the checks below
 *   test_live_throughput <scratch folder> <case.json> profile that case only
 *
 * Why this test exists. A live run steps in chunks of about a frame, and
 * every foilcfd_step call ends by measuring each armed body's per-triangle
 * forces twice (the pair of foilcfd_capi.cpp refreshLoads). That measurement
 * once searched, for every wall link, every triangle in the 27 buckets
 * around it; on a coarse grid a finely meshed part sits whole inside those
 * buckets, so one link read thousands of triangles, one GPU thread at a
 * time. On the propeller stand of the host application (eleven parts,
 * 15,764 triangles, 10 mm cells, RTX 5090) the two measurements took 40 ms
 * of every call beside 0.09 ms a step, and 50 ms once anything else drew on
 * the card: the run then made 68 steps a second where the same grid without
 * armed surfaces made 10,700. Which triangle a link
 * loads is geometry, so a still body's links are now searched once
 * (body_kernels.cuh SurfaceLink); this test holds the per-call cost down
 * so it cannot come back unseen.
 *
 * Checks:
 *   1. The chunk rule (live_frames.h nextChunk) on a cost model of a fixed
 *      part per call and a part per step: from 1 step and from 4 it reaches
 *      the chunk that fills the target, where rounding to the nearest once
 *      held it at 3 steps; a call dearer than the target ends at 1.
 *   2. Three finely meshed spheres (3,968 triangles each) on a coarse
 *      grid: arming them adds less than kArmedCallMs to a foilcfd_step call,
 *      and less than kArmedShare of a 256-step call.
 *   3. The armed forces are still the body's: each sphere's triangles sum
 *      to its foilcfd_get_loads force on the same step, no link unmapped.
 *
 * The profile mode prints the same table for any case (the host's own, to
 * see where a slow live run's time goes) and checks nothing.
 *
 * GPU: a few seconds on a small grid.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "foilcfd/foilcfd.h"
#include "foilcfd_case.h"
#include "live_frames.h"

namespace fs = std::filesystem;
using foilcfd::cases::CaseSpec;
using foilcfd::cases::check;
using foilcfd::live::Surface;

namespace {

/// Most an armed foilcfd_step call may cost beyond a plain one [ms], on the
/// three-sphere case. Measured on an RTX 5090 shared with other work:
/// 0.18 ms with the link list, 126 ms with the search in every snapshot; the
/// bound leaves room for a busier card and a slower one.
constexpr double kArmedCallMs = 2.0;

/// Most of a 256-step call the armed measurement may be.
constexpr double kArmedShare = 0.25;

int g_failures = 0;

/// @brief Report one check; failures are counted, the run continues.
void expect(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

/// @brief Seconds on a monotonic clock.
double nowS() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

/// @brief Write a UV sphere of radius @p r [m] about the origin as ASCII STL,
/// outward winding: @p around segments about the axis, @p along from pole
/// to pole (2 * around * (along - 1) triangles).
void writeSphere(const fs::path& p, double r, int around, int along) {
    const double pi = 3.14159265358979323846;
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << "solid sphere\n";
    // ---- one vertex of the grid: ring j of along, step i of around ----
    const auto vert = [&](int i, int j, double out[3]) {
        const double th = pi * j / along, ph = 2.0 * pi * (i % around) / around;
        out[0] = r * std::sin(th) * std::cos(ph);
        out[1] = r * std::sin(th) * std::sin(ph);
        out[2] = r * std::cos(th);
    };
    const auto tri = [&](const double a[3], const double b[3], const double c[3]) {
        f << " facet normal 0 0 0\n  outer loop\n";
        for (const double* v : {a, b, c}) f << "   vertex " << v[0] << " " << v[1] << " " << v[2] << "\n";
        f << "  endloop\n endfacet\n";
    };
    for (int j = 0; j < along; ++j)
        for (int i = 0; i < around; ++i) {
            double a[3], b[3], c[3], d[3];
            vert(i, j, a);
            vert(i + 1, j, b);
            vert(i, j + 1, c);
            vert(i + 1, j + 1, d);
            // The quad's two triangles; at a pole one of them has no area and is left out.
            if (j > 0) tri(a, c, b);
            if (j < along - 1) tri(b, c, d);
        }
    f << "endsolid sphere\n";
}

/// @brief Mean wall time of one foilcfd_step(@p chunk) call [s], over calls
/// lasting about @p forS together (at least 3 calls).
double timeCalls(foilcfd_sim* sim, std::int64_t chunk, double forS) {
    check(foilcfd_step(sim, chunk), sim, "warm-up step");
    const double t0 = nowS();
    int calls = 0;
    double took = 0.0;
    do {
        check(foilcfd_step(sim, chunk), sim, "step");
        ++calls;
        took = nowS() - t0;
    } while (calls < 3 || took < forS);
    return took / calls;
}

/// @brief What a call costs: a fixed part and a part per step, fitted to the
/// mean call time at several chunk lengths.
struct CallCost {
    double fixedS = 0.0;   ///< Per call [s].
    double perStepS = 0.0; ///< Per step [s].
    double one = 0.0;      ///< Mean time of a 1-step call [s].
    double many = 0.0;     ///< Mean time of a 256-step call [s].
};

/// @brief Time calls of 1, 4, 16, 64 and 256 steps and fit a line.
CallCost measure(foilcfd_sim* sim, const char* label) {
    const std::int64_t chunks[] = {1, 4, 16, 64, 256};
    double t[5] = {0, 0, 0, 0, 0};
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < 5; ++i) {
        t[i] = timeCalls(sim, chunks[i], 0.25);
        const double x = static_cast<double>(chunks[i]);
        sx += x; sy += t[i]; sxx += x * x; sxy += x * t[i];
    }
    CallCost c;
    // ---- least squares over the five points; a slope that is no slope (a
    //      timer's noise on a tiny grid) leaves the fixed part as the mean ----
    const double den = 5.0 * sxx - sx * sx;
    c.perStepS = den > 0.0 ? std::max(0.0, (5.0 * sxy - sx * sy) / den) : 0.0;
    c.fixedS = std::max(0.0, (sy - c.perStepS * sx) / 5.0);
    c.one = t[0];
    c.many = t[4];
    std::printf("    %-8s call of 1 / 4 / 16 / 64 / 256 steps: %.3f / %.3f / %.3f / %.3f / %.3f ms\n", label,
                1e3 * t[0], 1e3 * t[1], 1e3 * t[2], 1e3 * t[3], 1e3 * t[4]);
    std::printf("    %-8s fitted: %.3f ms per call + %.2f us per step\n", label, 1e3 * c.fixedS, 1e6 * c.perStepS);
    return c;
}

/// @brief Build @p casePath, time its calls plain, arm every STL body, time
/// them again. @p plain and @p armed take the two fits; @p surfaces the
/// armed surfaces; the simulation is handed back in @p simOut (the caller
/// destroys it).
void profile(const fs::path& casePath, CaseSpec& cs, foilcfd_sim*& simOut, std::vector<Surface>& surfaces,
             CallCost& plain, CallCost& armed) {
    foilcfd::cases::parseCase(casePath, cs);
    foilcfd_sim* sim = foilcfd::cases::createSim(cs);
    simOut = sim;
    check(foilcfd_step(sim, 0), sim, "build");
    foilcfd_info info{};
    info.struct_size = sizeof(info);
    check(foilcfd_get_info(sim, &info), sim, "info");
    const double cells = static_cast<double>(info.nx) * info.ny * info.nz;
    std::printf("    %d x %d x %d cells (%.0f) of %.4g m on %s\n", info.nx, info.ny, info.nz, cells, info.cell_size_m,
                info.device_name);
    // ---- past the first batches (allocations, the ramp's short batches) ----
    check(foilcfd_step(sim, 512), sim, "settle");
    plain = measure(sim, "plain");
    std::size_t triangles = 0;
    for (std::size_t i = 0; i < cs.specs.size(); ++i) {
        if (cs.specs[i].model != foilcfd::cases::kSpecStl) continue;
        surfaces.emplace_back();
        foilcfd::live::loadSurface(sim, static_cast<std::int32_t>(i), surfaces.back(), true);
        triangles += surfaces.back().normalArea.size() / 4;
    }
    std::printf("    armed %zu bodies, %zu triangles\n", surfaces.size(), triangles);
    armed = measure(sim, "armed");
    if (plain.perStepS > 0.0)
        std::printf("    plain %.0f million cell updates a second; the armed measurement adds %.3f ms to a call\n",
                    cells / plain.perStepS / 1e6, 1e3 * (armed.one - plain.one));
}

/// @brief Check 1: the chunk rule on a cost model, no solver.
void checkChunkRule() {
    using foilcfd::live::nextChunk;
    // ---- a call costs fixedS + chunk * stepS; run the rule to rest ----
    const auto settle = [](std::int64_t chunk, double fixedS, double stepS, double targetS) {
        for (int i = 0; i < 200; ++i) chunk = nextChunk(chunk, fixedS + static_cast<double>(chunk) * stepS, targetS);
        return chunk;
    };
    // A call of 46 ms and 0.09 ms a step against a 50 ms target (the prop
    // stand's Live grid before the link list was near it): the chunk that
    // fills the target is (50 - 46) / 0.09 = 44.
    const std::int64_t from1 = settle(1, 0.046, 0.00009, 0.05), from4 = settle(4, 0.046, 0.00009, 0.05);
    std::printf("    46 ms + 0.09 ms a step against 50 ms: %lld steps from 1, %lld from 4\n",
                static_cast<long long>(from1), static_cast<long long>(from4));
    expect(from1 >= 40 && from1 <= 46 && from4 >= 40 && from4 <= 46,
           "a dear call still grows to the chunk that fills the target (rounding held it at 3 or 4)");
    // No fixed part: the chunk is the target over the step.
    const std::int64_t free1 = settle(1, 0.0, 0.0001, 0.05);
    expect(free1 >= 495 && free1 <= 505, "a call with no fixed part settles at target / step ("
                                             + std::to_string(free1) + ")");
    // A call dearer than the target cannot be made to fit: one step at a time.
    expect(settle(64, 0.08, 0.0001, 0.05) == 1, "a call dearer than the target ends at one step");
    // Garbage in: the chunk stays a chunk.
    expect(nextChunk(0, 0.01, 0.05) >= 1 && nextChunk(8, 0.0, 0.05) >= 8 && nextChunk(8, 0.01, 0.0) >= 1
               && nextChunk(8, std::nan(""), 0.05) == 8 && nextChunk(1 << 30, 1e-9, 0.05) <= 200000,
           "no input makes the chunk less than 1 or more than 200000");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_live_throughput <scratch folder> [case.json]\n");
        return 2;
    }
    const fs::path dir = argv[1];
    std::error_code ec;
    fs::create_directories(dir, ec);

    // ---- profile mode: any case, no checks -----------------------------------
    if (argc >= 3) {
        std::printf("Live call cost of %s\n", argv[2]);
        foilcfd_sim* sim = nullptr;
        struct Closer { foilcfd_sim*& s; ~Closer() { foilcfd_destroy(s); } } closer{sim};
        try {
            CaseSpec cs;
            std::vector<Surface> surfaces;
            CallCost plain, armed;
            profile(fs::path(reinterpret_cast<const char8_t*>(argv[2])), cs, sim, surfaces, plain, armed);
        } catch (const std::exception& e) {
            std::printf("  [FAIL] %s\n", e.what());
            return 1;
        }
        return 0;
    }

    std::printf("Live throughput (armed surfaces, the chunk rule)\n");
    checkChunkRule();

    // ---- three spheres of 8 cells across, 3,968 triangles each: every one
    //      sits whole in the buckets around any of its links ----
    writeSphere(dir / "sphere.stl", 0.04, 64, 32);
    {
        std::ofstream f(dir / "spheres.json", std::ios::binary | std::ios::trunc);
        f << R"({
  "foilcfd_case": 1,
  "name": "live throughput spheres",
  "domain": { "cells": [96, 48, 48], "cell_size_m": 0.01 },
  "inflow_ms": [15, 0, 0],
  "run": { "steps": 1000 },
  "wall_model": true,
  "bodies": [
    { "name": "a", "stl": "sphere.stl", "translation_m": [0.24, 0.24, 0.24] },
    { "name": "b", "stl": "sphere.stl", "translation_m": [0.48, 0.16, 0.24] },
    { "name": "c", "stl": "sphere.stl", "translation_m": [0.48, 0.32, 0.24] }
  ]
})";
    }
    foilcfd_sim* sim = nullptr;
    struct Closer { foilcfd_sim*& s; ~Closer() { foilcfd_destroy(s); } } closer{sim};
    try {
        CaseSpec cs;
        std::vector<Surface> surfaces;
        CallCost plain, armed;
        profile(dir / "spheres.json", cs, sim, surfaces, plain, armed);

        // ---- 2. what arming costs a call ----
        const double extraMs = 1e3 * (armed.one - plain.one);
        const double share = armed.many > 0.0 ? (armed.many - plain.many) / armed.many : 1.0;
        std::printf("    armed call: +%.3f ms on one step, %.1f %% of a 256-step call\n", extraMs, 100.0 * share);
        expect(extraMs < kArmedCallMs, "arming the surfaces adds under " + std::to_string(kArmedCallMs).substr(0, 3)
                                           + " ms to a step call");
        expect(share < kArmedShare, "the armed measurement is under a quarter of a 256-step call");

        // ---- 3. the forces are still the bodies' ----
        check(foilcfd_step(sim, 64), sim, "steps");
        for (Surface& s : surfaces) {
            const std::size_t nt = s.normalArea.size() / 4;
            std::int64_t miss = 0;
            check(foilcfd_get_surface_forces(sim, s.body, s.forces.data(), s.forces.size(), &miss), sim,
                  "surface forces");
            foilcfd_loads l{};
            check(foilcfd_get_loads(sim, s.body, &l), sim, "loads");
            double sum[3] = {0, 0, 0}, mag = 0.0, err = 0.0;
            for (std::size_t t = 0; t < nt; ++t)
                for (int k = 0; k < 3; ++k) sum[k] += s.forces[3 * t + k];
            for (int k = 0; k < 3; ++k) {
                mag += std::fabs(l.force_n[k]);
                err += std::fabs(sum[k] - l.force_n[k]);
            }
            std::printf("    body %d: triangles sum to (%.6g, %.6g, %.6g) N, loads (%.6g, %.6g, %.6g) N, %lld unmapped\n",
                        s.body, sum[0], sum[1], sum[2], l.force_n[0], l.force_n[1], l.force_n[2],
                        static_cast<long long>(miss));
            // Per-triangle sums are single precision, the loads double: a few parts in 1e4.
            expect(miss == 0 && mag > 0.0 && err <= 2.0e-3 * mag + 1.0e-9,
                   "body " + std::to_string(s.body) + "'s triangles sum to its loads");
        }
    } catch (const std::exception& e) {
        std::printf("  [FAIL] %s\n", e.what());
        ++g_failures;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
