/**
 * @file test_live_volume.cpp
 * @brief The live frame's downsampled volume (docs/LIVE.md, "Volume") and the
 *        Q slice: a box in a small tunnel, frames built the way foilcfd_live
 *        builds them with and without flag 16, read back byte by byte.
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 *   test_live_volume <scratch folder>
 *
 * Checks:
 *   1. The stride budget: placeVolume picks the finest stride whose block
 *      grid holds at most kVolumeMaxBlocks blocks, raises a finer request to
 *      it (and says so), keeps a coarser one, and clamps to the grid.
 *   2. Without the volume the frame is laid out exactly as before: flag 16
 *      clear and the payload ends with the last body record.
 *   3. With it, flag 16 is set and the frame is exactly the old frame plus a
 *      64-byte header and five planes each padded to 8 bytes; every header
 *      field is the grid's (dims, stride, block edge, origin, rate, planes).
 *   4. A block inside the box is NaN in all five planes; the upstream air
 *      moves at about the inflow speed; Q is finite and non-zero somewhere
 *      (the box's wake turns) and |omega| is never negative.
 *   5. The Q slice (quantity 5) at block 1 and the volume's Q plane at
 *      stride 1 hold the same bits on the same cell layer: one Q, two ways in.
 *   6. A frame asked for the volume while the stream has it off (or with no
 *      scratch, as foilcfd_run's preview builds it) carries none.
 *
 * GPU: one short run on a small grid (a few seconds).
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

/// @brief Where the bodies end in a frame without velocity planes: the
/// header, the scalar plane, then each record and its pressures.
std::size_t bodiesEnd(const std::string& b) {
    const auto n0 = at<std::uint32_t>(b, 56);
    const auto n1 = at<std::uint32_t>(b, 60);
    const auto bodies = at<std::uint32_t>(b, 44);
    std::size_t p = 128 + up8(static_cast<std::size_t>(n0) * n1 * 2);
    for (std::uint32_t i = 0; i < bodies; ++i) {
        if (p + 96 > b.size()) return 0;
        const auto nt = at<std::uint32_t>(b, p + 88);
        const auto fl = at<std::uint32_t>(b, p + 92);
        p += 96;
        if (nt > 0) {
            p += up8(2u * nt);
            if (fl & foilcfd::live::kBodyShear) p += up8(6u * nt);
        }
    }
    return p;
}

/// @brief A foilcfd_info with only the grid filled (the budget's input).
foilcfd_info gridInfo(int nx, int ny, int nz) {
    foilcfd_info i{};
    i.nx = nx;
    i.ny = ny;
    i.nz = nz;
    i.cell_size_m = 0.01;
    return i;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_live_volume <scratch folder>\n");
        return 2;
    }
    const fs::path dir = argv[1];
    std::error_code ec;
    fs::create_directories(dir, ec);
    std::printf("Live frame volume and Q slice (a box in a small tunnel)\n");

    // ---- 1. the stride budget, on grid sizes alone (no GPU) ----
    {
        Slice s;
        // 400 x 200 x 200: stride 3 gives 133 x 66 x 66 = 579,348 blocks (past
        // the budget), stride 4 gives 100 x 50 x 50 = 250,000
        const foilcfd_info big = gridInfo(400, 200, 200);
        expect(foilcfd::live::volumeStrideFloor(big) == 4, "a 400 x 200 x 200 grid's finest stride is 4");
        bool raised = foilcfd::live::placeVolume(s, big, 0);
        expect(!raised && s.volumeStride == 4, "volume on with no stride takes the finest the budget allows");
        raised = foilcfd::live::placeVolume(s, big, 1);
        expect(raised && s.volumeStride == 4, "a finer stride is raised to the budget's, and says so");
        raised = foilcfd::live::placeVolume(s, big, 6);
        expect(!raised && s.volumeStride == 6, "a coarser stride is kept");
        const foilcfd_info small = gridInfo(64, 32, 24);
        expect(foilcfd::live::volumeStrideFloor(small) == 1, "a small grid is sent at full resolution");
        raised = foilcfd::live::placeVolume(s, small, 40);
        expect(raised && s.volumeStride == 24, "a stride past the smallest dimension is clamped to it");
    }

    // ---- a 0.08 m box in a 64 x 32 x 32 tunnel of 1 cm cells, 10 m/s ----
    const double lo[3] = {-0.04, -0.04, -0.04}, hi[3] = {0.04, 0.04, 0.04};
    writeBox(dir / "box.stl", lo, hi);
    {
        std::ofstream f(dir / "box.json", std::ios::binary | std::ios::trunc);
        f << R"({
  "foilcfd_case": 1,
  "name": "live volume box",
  "domain": { "cells": [64, 32, 32], "cell_size_m": 0.01 },
  "inflow_ms": [10, 0, 0],
  "run": { "steps": 800 },
  "bodies": [ { "name": "box", "stl": "box.stl", "translation_m": [0.2, 0.16, 0.16] } ]
})";
    }

    int rc = 0;
    try {
        CaseSpec cs;
        foilcfd::cases::parseCase(dir / "box.json", cs);
        foilcfd_sim* sim = foilcfd::cases::createSim(cs);
        struct Closer { foilcfd_sim* s; ~Closer() { foilcfd_destroy(s); } } closer{sim};
        foilcfd::cases::check(foilcfd_step(sim, 0), sim, "build");
        foilcfd_info info{};
        info.struct_size = sizeof(info);
        foilcfd::cases::check(foilcfd_get_info(sim, &info), sim, "info");
        std::vector<Surface> surfaces(1);
        foilcfd::live::loadSurface(sim, 0, surfaces[0], true);
        // ---- past the startup ramp: the wake has formed ----
        foilcfd::cases::check(foilcfd_step(sim, 800), sim, "steps");

        // ---- the plane through the box's middle, one cell a pixel ----
        Slice slice;
        slice.axis = 2;
        slice.maxPixels = 64;
        slice.velocity = false;
        foilcfd::live::placeSlice(slice, info, cs.cfg, cs.cfg.domain_origin_m[2] + 0.165);
        foilcfd::live::placeVolume(slice, info, 0);
        std::vector<std::uint16_t> pixels, vol;
        foilcfd::live::FrameStats st;

        // ---- 2. without the volume ----
        std::string plain;
        slice.volume = true;
        st.volume = false; // not due: the frame between two volume frames
        foilcfd::live::buildFrame(sim, cs, info, slice, pixels, surfaces, st, plain, &vol);
        const auto plainFlags = at<std::uint32_t>(plain, 40);
        expect((plainFlags & foilcfd::live::kFlagVolume) == 0, "a frame without the volume has flag 16 clear");
        expect(bodiesEnd(plain) == plain.size() && plain.size() % 8 == 0,
               "and ends with its last body record, as frames always have");

        // ---- 3. with it ----
        std::string withVol;
        st.volume = true;
        foilcfd::live::buildFrame(sim, cs, info, slice, pixels, surfaces, st, withVol, &vol);
        const auto flags = at<std::uint32_t>(withVol, 40);
        expect((flags & foilcfd::live::kFlagVolume) != 0, "a frame with the volume has flag 16");
        const std::size_t v0 = bodiesEnd(withVol);
        expect(v0 == plain.size(), "everything before the volume is laid out as in the plain frame");
        if (v0 + 64 > withVol.size()) throw std::runtime_error("the volume header is cut short");
        const auto nx = at<std::uint32_t>(withVol, v0), ny = at<std::uint32_t>(withVol, v0 + 4),
                   nz = at<std::uint32_t>(withVol, v0 + 8), stride = at<std::uint32_t>(withVol, v0 + 12);
        const double blockM = at<double>(withVol, v0 + 16);
        const double ox = at<double>(withVol, v0 + 24), oy = at<double>(withVol, v0 + 32), oz = at<double>(withVol, v0 + 40);
        const double rate = at<double>(withVol, v0 + 48);
        const auto planes = at<std::uint32_t>(withVol, v0 + 56), zero = at<std::uint32_t>(withVol, v0 + 60);
        std::printf("    volume %u x %u x %u, stride %u, block %.4g m, rate %.6g 1/s\n", nx, ny, nz, stride, blockM, rate);
        expect(stride == 1 && nx == 64 && ny == 32 && nz == 32, "the small grid's volume is the grid itself");
        expect(std::fabs(blockM - info.cell_size_m) < 1e-12, "the block edge is the cell edge times the stride");
        expect(ox == cs.cfg.domain_origin_m[0] && oy == cs.cfg.domain_origin_m[1] && oz == cs.cfg.domain_origin_m[2],
               "the origin is the grid's low corner");
        expect(std::fabs(rate - info.reference_speed_ms / info.cell_size_m) < 1e-9 * rate,
               "the rate is the reference speed over the cell edge");
        expect(planes == 5 && zero == 0, "five planes, reserved word zero");
        const std::size_t n = static_cast<std::size_t>(nx) * ny * nz;
        expect(withVol.size() == plain.size() + 64 + 5 * up8(2 * n),
               "the frame is the plain frame plus the header and five padded planes");

        // ---- 4. the values ----
        auto plane = [&](int p, std::size_t i) {
            return halfToFloat(at<std::uint16_t>(withVol, v0 + 64 + p * up8(2 * n) + 2 * i));
        };
        auto idx = [&](int x, int y, int z) { return static_cast<std::size_t>(x) + nx * (y + static_cast<std::size_t>(ny) * z); };
        // the box spans 0.16 .. 0.24 m along x and 0.12 .. 0.20 m across: cell (20, 16, 16) is inside it
        const std::size_t inside = idx(20, 16, 16);
        bool allNan = true;
        for (int p = 0; p < 5; ++p) allNan = allNan && std::isnan(plane(p, inside));
        expect(allNan, "a block inside the box is NaN in all five planes");
        const float u0 = plane(0, idx(4, 16, 16));
        std::printf("    upstream u %.4g m/s (inflow 10)\n", u0);
        expect(std::isfinite(u0) && u0 > 7.0f && u0 < 12.0f, "the upstream air moves at about the inflow speed");
        std::size_t qFinite = 0, qNonZero = 0, qPositive = 0, vortNeg = 0;
        float qMax = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            const float q = plane(3, i), o = plane(4, i);
            if (std::isfinite(q)) {
                ++qFinite;
                if (q != 0.0f) ++qNonZero;
                if (q > 0.0f) ++qPositive;
                qMax = std::max(qMax, q);
            }
            if (std::isfinite(o) && o < 0.0f) ++vortNeg;
        }
        std::printf("    Q / rate^2: %zu finite, %zu non-zero, %zu positive, largest %.4g\n", qFinite, qNonZero,
                    qPositive, qMax);
        expect(qNonZero > 0 && qPositive > 0, "Q is finite and non-zero somewhere, positive in the wake's cores");
        expect(vortNeg == 0, "|omega| is never negative");

        // ---- 5. the Q slice against the volume's Q on the same layer ----
        std::string qFrame;
        slice.quantity = FOILCFD_SLICE_Q;
        st.volume = false;
        foilcfd::live::buildFrame(sim, cs, info, slice, pixels, surfaces, st, qFrame, &vol);
        const auto q0 = at<std::uint32_t>(qFrame, 52), n0 = at<std::uint32_t>(qFrame, 56), n1 = at<std::uint32_t>(qFrame, 60);
        expect(q0 == 5 && n0 == 64 && n1 == 32, "the Q slice is quantity 5 at one cell a pixel");
        std::size_t same = 0, total = 0;
        for (std::uint32_t j = 0; j < n1; ++j)
            for (std::uint32_t i = 0; i < n0; ++i) {
                const auto a = at<std::uint16_t>(qFrame, 128 + 2 * (i + static_cast<std::size_t>(n0) * j));
                const auto b = at<std::uint16_t>(withVol, v0 + 64 + 3 * up8(2 * n) + 2 * idx(i, j, slice.index));
                ++total;
                // ---- a fluid cell walled in on some axis has no gradient: the
                //      slice leaves it out (NaN), the volume says "no vortex" (0) ----
                if (a == b || ((a & 0x7c00u) == 0x7c00u && (a & 0x3ffu) != 0 && b == 0)) ++same;
            }
        std::printf("    Q slice and volume Q agree on %zu of %zu cells of layer %d\n", same, total, slice.index);
        expect(same == total, "the Q slice and the volume's Q plane hold the same bits on the same layer");

        // ---- 6. no volume unasked: the stream has it off, or no scratch ----
        std::string off, noScratch;
        slice.quantity = FOILCFD_SLICE_SPEED;
        slice.volume = false;
        st.volume = true;
        foilcfd::live::buildFrame(sim, cs, info, slice, pixels, surfaces, st, off, &vol);
        slice.volume = true;
        foilcfd::live::buildFrame(sim, cs, info, slice, pixels, surfaces, st, noScratch);
        expect((at<std::uint32_t>(off, 40) & foilcfd::live::kFlagVolume) == 0 && off.size() == plain.size(),
               "with volume off a due frame carries none");
        expect((at<std::uint32_t>(noScratch, 40) & foilcfd::live::kFlagVolume) == 0 && noScratch.size() == plain.size(),
               "a frame built without scratch (the preview's) carries none");

        // ---- the hello names the volume and the rate ----
        const std::string hello = foilcfd::live::helloJson(cs, info, slice, surfaces, false);
        expect(hello.find("\"volume\"") != std::string::npos && hello.find("\"q_rate_s\"") != std::string::npos,
               "the hello names the volume and q_rate_s");
    } catch (const std::exception& e) {
        std::printf("  [FAIL] %s\n", e.what());
        ++g_failures;
        rc = 1;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 && rc == 0 ? 0 : 1;
}
