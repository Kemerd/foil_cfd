/**
 * @file test_live_shear.cpp
 * @brief The live frame's per-triangle wall shear (docs/LIVE.md, "Wall
 *        shear"): a flat plate at zero incidence in real air with the wall
 *        model on, one frame built the way foilcfd_live builds it, and the
 *        frame's shear summed over the plate checked against the tangential
 *        part of foilcfd_get_surface_forces on the same step.
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 *   test_live_shear <scratch folder>
 *
 * Checks:
 *   1. With Slice::shear on, the body record carries flag 4, and the frame
 *      holds 3 binary16 per triangle after the pressures.
 *   2. sum_t A_t tau_t (the frame) equals sum_t (F_t - (F_t . n_t) n_t)
 *      (foilcfd_get_surface_forces, the same step) to binary16 rounding,
 *      and its streamwise part is a drag (positive along the inflow).
 *   3. sum_t A_t (tau_t - p_t n_t) gives the body's force in the record back.
 *   4. With shear off, flag 4 is clear and the frame is exactly the shear
 *      block shorter: older readers read it as before.
 *
 * GPU: one short run on a small grid (a few seconds).
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <fstream>
#include <string>
#include <vector>

#include "foilcfd/foilcfd.h"
#include "foilcfd_case.h"
#include "live_frames.h"

namespace fs = std::filesystem;
using foilcfd::cases::CaseSpec;
using foilcfd::cases::halfToFloat;
using foilcfd::live::Slice;
using foilcfd::live::Surface;

namespace {

int g_failures = 0;

/// @brief Report one check; failures are counted, the run continues.
void expect(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

/// @brief Little-endian read of a T at @p off (bounds checked by the caller).
template <typename T>
T at(const std::string& b, std::size_t off) {
    T v{};
    std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

/// @brief Round @p n up to a multiple of 8.
std::size_t up8(std::size_t n) { return (n + 7u) & ~static_cast<std::size_t>(7u); }

/// @brief Write an axis-aligned box from @p lo to @p hi [m] as ASCII STL,
/// outward winding (12 triangles).
void writeBox(const fs::path& p, const double lo[3], const double hi[3]) {
    static const int faces[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1},
                                    {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
    double v[8][3];
    for (int i = 0; i < 8; ++i)
        for (int k = 0; k < 3; ++k) v[i][k] = (i & (1 << k)) ? hi[k] : lo[k];
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << "solid plate\n";
    for (const auto& q : faces) {
        const int tris[2][3] = {{q[0], q[1], q[2]}, {q[0], q[2], q[3]}};
        for (const auto& t : tris) {
            f << " facet normal 0 0 0\n  outer loop\n";
            for (int k : t) f << "   vertex " << v[k][0] << " " << v[k][1] << " " << v[k][2] << "\n";
            f << "  endloop\n endfacet\n";
        }
    }
    f << "endsolid plate\n";
}

/// @brief Where body 0's record starts in a frame payload (after the header
/// and the scalar plane; the test sends no velocity planes).
std::size_t bodyAt(const std::string& b) {
    const auto n0 = at<std::uint32_t>(b, 56);
    const auto n1 = at<std::uint32_t>(b, 60);
    return 128 + up8(static_cast<std::size_t>(n0) * n1 * 2);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_live_shear <scratch folder>\n");
        return 2;
    }
    const fs::path dir = argv[1];
    std::error_code ec;
    fs::create_directories(dir, ec);
    std::printf("Live frame wall shear (flat plate, wall model on)\n");

    // ---- a plate 0.32 m long, 0.16 m wide and 0.03 m thick, edge on to a
    //      15 m/s inflow in real air, 2 cm cells: its sides are friction ----
    const double lo[3] = {-0.16, -0.08, -0.015}, hi[3] = {0.16, 0.08, 0.015};
    writeBox(dir / "plate.stl", lo, hi);
    {
        std::ofstream f(dir / "plate.json", std::ios::binary | std::ios::trunc);
        f << R"({
  "foilcfd_case": 1,
  "name": "live shear plate",
  "domain": { "cells": [96, 48, 48], "cell_size_m": 0.01 },
  "inflow_ms": [15, 0, 0],
  "run": { "steps": 1500 },
  "wall_model": true,
  "bodies": [ { "name": "plate", "stl": "plate.stl", "translation_m": [0.32, 0.24, 0.24] } ]
})";
    }

    int rc = 0;
    try {
        CaseSpec cs;
        foilcfd::cases::parseCase(dir / "plate.json", cs);
        foilcfd_sim* sim = foilcfd::cases::createSim(cs);
        struct Closer { foilcfd_sim* s; ~Closer() { foilcfd_destroy(s); } } closer{sim};
        foilcfd::cases::check(foilcfd_step(sim, 0), sim, "build");
        foilcfd_info info{};
        info.struct_size = sizeof(info);
        foilcfd::cases::check(foilcfd_get_info(sim, &info), sim, "info");

        // ---- the plate's surface, armed so every step measures it ----
        std::vector<Surface> surfaces(1);
        foilcfd::live::loadSurface(sim, 0, surfaces[0], true);
        const std::size_t nt = surfaces[0].normalArea.size() / 4;
        expect(nt == 12, "the plate keeps its 12 triangles (" + std::to_string(nt) + ")");

        // ---- let the boundary layer form: past the startup ramp ----
        foilcfd::cases::check(foilcfd_step(sim, 1500), sim, "steps");

        // ---- one frame with shear, one without, on the same step ----
        Slice slice;
        slice.axis = 2;
        slice.maxPixels = 32;
        slice.velocity = false;
        foilcfd::live::placeSlice(slice, info, cs.cfg, cs.cfg.domain_origin_m[2] + 0.24);
        std::vector<std::uint16_t> pixels;
        foilcfd::live::FrameStats st;
        std::string withShear, without;
        slice.shear = true;
        foilcfd::live::buildFrame(sim, cs, info, slice, pixels, surfaces, st, withShear);
        slice.shear = false;
        foilcfd::live::buildFrame(sim, cs, info, slice, pixels, surfaces, st, without);

        // ---- the reference: the same step's per-triangle forces ----
        std::vector<double> F(3 * nt, 0.0);
        std::int64_t miss = 0;
        foilcfd::cases::check(foilcfd_get_surface_forces(sim, 0, F.data(), F.size(), &miss), sim, "surface forces");
        double ref[3] = {0, 0, 0}, refAbs = 0.0;
        for (std::size_t t = 0; t < nt; ++t) {
            const float* n = &surfaces[0].normalArea[4 * t];
            const double fn = F[3 * t] * n[0] + F[3 * t + 1] * n[1] + F[3 * t + 2] * n[2];
            for (int k = 0; k < 3; ++k) {
                ref[k] += F[3 * t + k] - fn * n[k];
                refAbs += std::fabs(F[3 * t + k] - fn * n[k]);
            }
        }

        // ---- 1. the layout ----
        const std::size_t b0 = bodyAt(withShear);
        const bool sized = withShear.size() >= b0 + 96 + up8(2 * nt) + up8(6 * nt);
        expect(sized, "the frame holds the record, the pressures and the shear");
        if (!sized) throw std::runtime_error("frame too short");
        const auto flags = at<std::uint32_t>(withShear, b0 + 92);
        expect((flags & foilcfd::live::kBodyShear) != 0 && (flags & foilcfd::live::kBodyPressure) != 0,
               "the record says pressure and shear follow (flags " + std::to_string(flags) + ")");
        expect(withShear.size() == b0 + 96 + up8(2 * nt) + up8(6 * nt), "the shear block ends the frame");

        // ---- 2. integrated shear against the reference ----
        const std::size_t pAt = b0 + 96, sAt = pAt + up8(2 * nt);
        double got[3] = {0, 0, 0}, back[3] = {0, 0, 0};
        for (std::size_t t = 0; t < nt; ++t) {
            const float* n = &surfaces[0].normalArea[4 * t];
            const double A = n[3];
            const double p = halfToFloat(at<std::uint16_t>(withShear, pAt + 2 * t));
            for (int k = 0; k < 3; ++k) {
                const double tau = halfToFloat(at<std::uint16_t>(withShear, sAt + 6 * t + 2 * k));
                got[k] += A * tau;
                back[k] += A * (tau - p * n[k]);
            }
        }
        std::printf("    shear from the frame  (%.6g, %.6g, %.6g) N\n", got[0], got[1], got[2]);
        std::printf("    tangential F, same step (%.6g, %.6g, %.6g) N, unmapped links %lld\n", ref[0], ref[1], ref[2],
                    static_cast<long long>(miss));
        // binary16 keeps 11 bits: each triangle's value within 2^-11 of
        // itself, so the sum within that share of the summed magnitudes
        const double tol = 2.0e-3 * refAbs + 1.0e-6;
        bool match = true;
        for (int k = 0; k < 3; ++k) match = match && std::fabs(got[k] - ref[k]) <= tol;
        expect(match, "the frame's shear sums to the tangential part of foilcfd_get_surface_forces");
        // ---- the streamwise part is a drag; across the stream (y) it is nothing by symmetry. The z part is not
        //      checked: the plate's 3-cell edges are stepped, and the tangential part a step leaves on an edge
        //      facet is balanced by its pressure (check 3 holds the sum) ----
        expect(ref[0] > 0.0 && std::fabs(ref[1]) < 0.01 * ref[0], "the plate's shear is a drag along the inflow, none across it");

        // ---- 3. pressure and shear give the record's force back ----
        double rec[3];
        for (int k = 0; k < 3; ++k) rec[k] = at<double>(withShear, b0 + 8 * k);
        double recAbs = std::fabs(rec[0]) + std::fabs(rec[1]) + std::fabs(rec[2]);
        bool whole = true;
        for (int k = 0; k < 3; ++k) whole = whole && std::fabs(back[k] - rec[k]) <= 5.0e-3 * (recAbs + refAbs) + 1.0e-6;
        std::printf("    A(tau - p n) summed (%.6g, %.6g, %.6g) N, record (%.6g, %.6g, %.6g) N\n", back[0], back[1],
                    back[2], rec[0], rec[1], rec[2]);
        expect(miss == 0 && whole, "pressure and shear together give the body's force in the record");

        // ---- 4. shear off: the old layout ----
        const std::size_t c0 = bodyAt(without);
        const auto flagsOff = without.size() >= c0 + 96 ? at<std::uint32_t>(without, c0 + 92) : 0u;
        expect((flagsOff & foilcfd::live::kBodyShear) == 0 && without.size() == withShear.size() - up8(6 * nt),
               "with shear off flag 4 is clear and the frame is the shear block shorter");
    } catch (const std::exception& e) {
        std::printf("  [FAIL] %s\n", e.what());
        ++g_failures;
        rc = 1;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 && rc == 0 ? 0 : 1;
}
