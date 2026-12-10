/**
 * @file test_moving_bodies.cpp
 * @brief Prescribed rigid motion (foilcfd_set_body_motion): the C ABI's own
 *        checks, and the unsteady validations of the moving-boundary method
 *        against published theory and wind-tunnel data.
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 *   test_moving_bodies                      the quick checks (CTest, label gpu)
 *   test_moving_bodies <case> [--out <dir>] one validation run (CTest label
 *                                           validation; minutes on a mid card)
 *
 *   cases: theodorsen-plunge  a thin section (NACA 0004) plunging at small
 *                             amplitude, the lift's amplitude and phase
 *                             against Theodorsen (1935, NACA Report 496);
 *          theodorsen-pitch   the same section pitching about its quarter
 *                             chord;
 *          dynamic-stall      a NACA 0012 at alpha = 15 + 10 sin(wt),
 *                             k = 0.10, the conditions of McAlister, Carr &
 *                             McCroskey (1978, NASA TP-1100), case 54(d) of
 *                             its Table 2: the lift and moment loops;
 *          polar              a steady alpha sweep of the thin section in one
 *                             run (a rotation table with holds): the lift
 *                             slope, against thin-airfoil theory;
 *          still              a still section at --alpha degrees (no motion):
 *                             the reference a moving run is read against;
 *                             checks nothing.
 *
 *   options (for looking into a result, never the checks' own numbers):
 *          --revox N          force the re-cut period (1e9: never re-cut, the
 *                             wall speed alone carries the motion);
 *          --no-wall-model    plain moving-wall bounce-back;
 *          --thickness t/c    another NACA 00xx thickness for every case.
 *
 * Every number printed is measured by this program from the library's own
 * loads; the references are the published values named beside them. Output
 * is ASCII, one "[moving]" line per finding, then PASS or FAIL. --out writes
 * each run's load history as CSV (t, alpha, h, cl, cd, cm).
 *
 * Exit: 0 every check passed, 1 a check failed, 2 the library refused a
 * case it should have run (the sentence is printed).
 *
 * The card: whatever the CUDA runtime exposes first (device_index -1), so a
 * host pins the card with CUDA_VISIBLE_DEVICES. The device's name is printed
 * with every run.
 */
#include "foilcfd/foilcfd.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;

/// Failed checks so far (the exit code).
int g_failures = 0;

/// Run options for the validations (the command line's; the defaults are
/// the method as shipped). --revox N forces the re-cut period, --no-wall-model
/// runs plain moving-wall bounce-back: both for looking into a result, never
/// for the checks' own numbers.
int  g_revoxEvery = 0;
bool g_wallModel = true;
double g_stillAlpha = 0.0; ///< --alpha: the still section's angle [deg].
double g_thickness = 0.0;  ///< --thickness: the section's t/c for every case (0: each case's own).

/// @brief Print a check's line and count a failure.
void verdict(bool ok, const char* what) {
    std::printf("[moving] %s: %s\n", what, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    if (!ok) ++g_failures;
}

/// @brief Stop on a library refusal the test did not expect (exit 2).
void must(foilcfd_status st, foilcfd_sim* sim, const char* what) {
    if (st == FOILCFD_OK) return;
    std::printf("[moving] %s: %s: %s\n", what, foilcfd_status_string(st), foilcfd_last_error(sim));
    std::fflush(stdout);
    std::exit(2);
}

// ===========================================================================
// Geometry: a NACA 00xx section extruded along z, as a binary STL in memory
// ===========================================================================

/**
 * @brief Half thickness of a NACA 4-digit symmetric section at x in [0, 1],
 *        with the last coefficient -0.1036 that closes the trailing edge
 *        (the NACA 4-digit thickness of Abbott & von Doenhoff 1959, whose
 *        open-edge form has -0.1015).
 */
double nacaHalf(double t, double x) {
    x = std::clamp(x, 0.0, 1.0);
    return 5.0 * t * (0.2969 * std::sqrt(x) - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1036 * x * x * x * x);
}

/// @brief Append one triangle (normal left zero: the library recomputes
/// nothing from it and orients by the signed volume) to a binary STL body.
void putTri(std::vector<unsigned char>& out, const double a[3], const double b[3], const double c[3]) {
    float rec[12] = {0, 0, 0,
                     static_cast<float>(a[0]), static_cast<float>(a[1]), static_cast<float>(a[2]),
                     static_cast<float>(b[0]), static_cast<float>(b[1]), static_cast<float>(b[2]),
                     static_cast<float>(c[0]), static_cast<float>(c[1]), static_cast<float>(c[2])};
    const auto* p = reinterpret_cast<const unsigned char*>(rec);
    out.insert(out.end(), p, p + sizeof rec);
    out.push_back(0);
    out.push_back(0);
}

/**
 * @brief A closed NACA 00xx prism: the section (chord along +x, leading
 *        edge at (xLe, yMid)) between z0 and z1, cosine-spaced points, the
 *        two ends closed by a fan about the chord's middle (the section is
 *        convex, so the fan is a proper triangulation).
 * @param t      Thickness ratio (0.12 for a NACA 0012).
 * @param chord  Chord [m].
 * @param n      Points per surface (upper and lower each).
 */
std::vector<unsigned char> nacaPrism(double t, double chord, double xLe, double yMid, double z0, double z1, int n) {
    // ---- the outline, counter-clockwise seen from +z: trailing edge, upper
    //      surface to the leading edge, lower surface back ----
    std::vector<std::array<double, 2>> ring;
    for (int i = 0; i <= n; ++i) {
        const double x = 0.5 * (1.0 + std::cos(kPi * i / n)); // 1 -> 0
        ring.push_back({xLe + chord * x, yMid + chord * nacaHalf(t, x)});
    }
    for (int i = n - 1; i >= 1; --i) {
        const double x = 0.5 * (1.0 + std::cos(kPi * i / n)); // 0 -> 1
        ring.push_back({xLe + chord * x, yMid - chord * nacaHalf(t, x)});
    }
    const std::size_t m = ring.size();
    std::vector<unsigned char> out(80, 0);
    const std::uint32_t count = static_cast<std::uint32_t>(4 * m);
    const auto* cp = reinterpret_cast<const unsigned char*>(&count);
    out.insert(out.end(), cp, cp + 4);
    const double cx = xLe + 0.5 * chord, cy = yMid;
    for (std::size_t i = 0; i < m; ++i) {
        const auto& p = ring[i];
        const auto& q = ring[(i + 1) % m];
        const double a0[3] = {p[0], p[1], z0}, b0[3] = {q[0], q[1], z0};
        const double a1[3] = {p[0], p[1], z1}, b1[3] = {q[0], q[1], z1};
        // Side wall (outward for a counter-clockwise ring).
        putTri(out, a0, b0, b1);
        putTri(out, a0, b1, a1);
        // End caps: -z face clockwise from outside, +z face counter-clockwise.
        const double c0[3] = {cx, cy, z0}, c1[3] = {cx, cy, z1};
        putTri(out, c0, b0, a0);
        putTri(out, c1, a1, b1);
    }
    return out;
}

// ===========================================================================
// Theodorsen's function and the first-harmonic fit
// ===========================================================================

/**
 * @brief Theodorsen's lift deficiency function C(k) = H1(k) / (H1(k) + i H0(k)),
 *        H_n the Hankel function of the second kind, H_n = J_n - i Y_n
 *        (Theodorsen 1935, NACA Report 496).
 */
std::complex<double> theodorsenC(double k) {
    const std::complex<double> h0(std::cyl_bessel_j(0.0, k), -std::cyl_neumann(0.0, k));
    const std::complex<double> h1(std::cyl_bessel_j(1.0, k), -std::cyl_neumann(1.0, k));
    return h1 / (h1 + std::complex<double>(0.0, 1.0) * h0);
}

/// @brief A first-harmonic fit y(t) = a0 + a cos(wt) + b sin(wt).
struct Harmonic {
    double a0 = 0.0, a = 0.0, b = 0.0;
    double rms = 0.0; ///< RMS of the residual.
    /// @brief The complex amplitude Y with y = Re(Y e^{iwt}).
    std::complex<double> amp() const { return {a, -b}; }
};

/**
 * @brief Least-squares first harmonic of samples (t, y) at angular frequency w
 *        (the 3 x 3 normal equations, solved by Cramer's rule in double).
 */
Harmonic fitHarmonic(const std::vector<double>& t, const std::vector<double>& y, double w) {
    double S[3][3] = {}, r[3] = {};
    for (std::size_t i = 0; i < t.size(); ++i) {
        const double f[3] = {1.0, std::cos(w * t[i]), std::sin(w * t[i])};
        for (int a = 0; a < 3; ++a) {
            r[a] += f[a] * y[i];
            for (int b = 0; b < 3; ++b) S[a][b] += f[a] * f[b];
        }
    }
    auto det3 = [](const double m[3][3]) {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
             + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    };
    const double d = det3(S);
    Harmonic h;
    if (!(std::fabs(d) > 0.0)) return h;
    double x[3];
    for (int c = 0; c < 3; ++c) {
        double m[3][3];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) m[a][b] = (b == c) ? r[a] : S[a][b];
        x[c] = det3(m) / d;
    }
    h.a0 = x[0]; h.a = x[1]; h.b = x[2];
    double ss = 0.0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        const double e = y[i] - (h.a0 + h.a * std::cos(w * t[i]) + h.b * std::sin(w * t[i]));
        ss += e * e;
    }
    h.rms = t.empty() ? 0.0 : std::sqrt(ss / static_cast<double>(t.size()));
    return h;
}

/// @brief Wrap an angle in degrees into (-180, 180].
double wrapDeg(double d) {
    while (d > 180.0) d -= 360.0;
    while (d <= -180.0) d += 360.0;
    return d;
}

// ===========================================================================
// The section in a quasi-2-D tunnel
// ===========================================================================

/// @brief One airfoil case: the section, the tunnel and the motion.
struct AirfoilCase {
    const char* name = "";
    double chord = 0.3;       ///< [m]
    int    chordCells = 96;   ///< Cells across the chord.
    double speed = 30.0;      ///< Inflow [m/s].
    double nu = 1.5e-5;       ///< Air [m^2/s].
    double upstream = 4.0;    ///< Chords ahead of the leading edge.
    double downstream = 6.0;  ///< Chords behind the trailing edge.
    double height = 6.0;      ///< Tunnel height [chords].
    int    span = 8;          ///< Span cells (periodic; the library's least).
    bool   wallModel = true;
    foilcfd_body_motion motion{};
    /// A still section (no motion at all) set at this angle [deg] through its
    /// placement transform: the reference a moving run's hold is read
    /// against. NaN (the default): the section moves by `motion`.
    double staticAlphaDeg = std::nan("");
    /// The section's thickness ratio: a NACA 00xx with t/c this (0.12, a NACA 0012).
    double thickness = 0.12;
};

/// @brief One run's samples (schedule time, pose and coefficients).
struct History {
    std::vector<double> t, alphaDeg, h, cl, cd, cm;
    double dt = 0.0;
    std::string device;
    double mlups = 0.0;
    double reEff = 0.0, tau = 0.0;
    std::int64_t revox = 0, refilled = 0;
    int revoxEvery = 0;
};

/**
 * @brief Build and run one airfoil case, sampling the loads every
 *        @p sampleEvery steps for @p steps steps.
 *
 * The section's leading edge sits @p upstream chords from the inlet at
 * mid-height, its quarter chord is the hinge and the moment point (which
 * rides the motion). The rotation axis is -z, so a positive angle raises the
 * nose: alpha = +theta. Coefficients use q = rho U^2 / 2, the chord and the
 * span the grid holds; Cm is about the quarter chord, positive nose up.
 */
History runAirfoil(const AirfoilCase& acIn, std::int64_t steps, std::int64_t sampleEvery) {
    // The command line's thickness, when given, wins over the case's own.
    AirfoilCase ac = acIn;
    if (g_thickness > 0.0) ac.thickness = g_thickness;
    const double dx = ac.chord / ac.chordCells;
    foilcfd_config cfg;
    foilcfd_config_defaults(&cfg);
    cfg.nx = static_cast<int>(std::lround((ac.upstream + 1.0 + ac.downstream) * ac.chordCells));
    cfg.ny = static_cast<int>(std::lround(ac.height * ac.chordCells));
    cfg.nz = ac.span;
    cfg.cell_size_m = dx;
    cfg.kinematic_viscosity_m2s = ac.nu;
    cfg.inflow_ms[0] = ac.speed;
    cfg.side_walls = FOILCFD_SIDES_PERIODIC;
    cfg.wall_treatment = (ac.wallModel && g_wallModel) ? FOILCFD_WALLS_MODELLED : FOILCFD_WALLS_BOUNCE_BACK;
    cfg.device_index = -1;
    foilcfd_sim* sim = nullptr;
    must(foilcfd_create(&cfg, &sim), nullptr, "create");

    // ---- the section, spanning past both periodic faces ----
    const double xLe = ac.upstream * ac.chord;
    const double yMid = 0.5 * cfg.ny * dx;
    const double zSpan = cfg.nz * dx;
    const double hinge[3] = {xLe + 0.25 * ac.chord, yMid, 0.5 * zSpan};
    const bool still = !std::isnan(ac.staticAlphaDeg);
    int32_t body = -1;
    if (still) {
        // ---- a still section: built about its hinge at the origin, turned by
        //      its placement (about -z: a positive angle raises the nose) ----
        const std::vector<unsigned char> stl =
            nacaPrism(ac.thickness, ac.chord, -0.25 * ac.chord, 0.0, -2.0 * dx - 0.5 * zSpan, 0.5 * zSpan + 2.0 * dx, 160);
        foilcfd_transform tr{};
        tr.scale = 1.0;
        tr.rotation_axis[2] = -1.0;
        tr.rotation_deg = ac.staticAlphaDeg;
        for (int k = 0; k < 3; ++k) tr.translation_m[k] = hinge[k];
        must(foilcfd_add_stl_memory(sim, stl.data(), stl.size(), &tr, &body), sim, "add section");
    } else {
        const std::vector<unsigned char> stl = nacaPrism(ac.thickness, ac.chord, xLe, yMid, -2.0 * dx, zSpan + 2.0 * dx, 160);
        must(foilcfd_add_stl_memory(sim, stl.data(), stl.size(), nullptr, &body), sim, "add section");
    }
    must(foilcfd_set_moment_reference(sim, body, hinge), sim, "moment point");
    if (!still) {
        foilcfd_body_motion mo = ac.motion;
        mo.struct_size = sizeof(mo);
        if (g_revoxEvery > 0) mo.revoxelize_every = g_revoxEvery;
        mo.axis[0] = 0.0; mo.axis[1] = 0.0; mo.axis[2] = -1.0;
        for (int k = 0; k < 3; ++k) mo.point_m[k] = hinge[k];
        must(foilcfd_set_body_motion(sim, body, &mo), sim, "body motion");
    }
    must(foilcfd_step(sim, 0), sim, "build");
    foilcfd_info info{};
    info.struct_size = sizeof(info);
    must(foilcfd_get_info(sim, &info), sim, "info");

    History h;
    h.dt = info.time_step_s;
    h.device = info.device_name;
    h.reEff = info.reynolds_effective;
    h.tau = info.tau;
    std::printf("[moving] %s: NACA 00%02d, %s, %d x %d x %d cells of %.3g mm on %s, dt %.4g s, tau %.5f, Re %.3g "
                "(effective %.3g)\n",
                ac.name, static_cast<int>(std::lround(ac.thickness * 100.0)),
                cfg.wall_treatment == FOILCFD_WALLS_MODELLED ? "wall model" : "bounce-back", info.nx, info.ny, info.nz,
                dx * 1e3, info.device_name, info.time_step_s, info.tau, ac.speed * ac.chord / ac.nu,
                info.reynolds_effective);
    std::fflush(stdout);
    const double q = 0.5 * cfg.air_density_kgm3 * ac.speed * ac.speed;
    const double area = ac.chord * zSpan;
    std::int64_t done = 0;
    double lastPrint = 0.0;
    while (done < steps) {
        const std::int64_t k = std::min(sampleEvery, steps - done);
        must(foilcfd_step(sim, k), sim, "step");
        done += k;
        foilcfd_loads l{};
        must(foilcfd_get_loads(sim, body, &l), sim, "loads");
        if (still) {
            h.t.push_back(static_cast<double>(done) * info.time_step_s);
            h.alphaDeg.push_back(ac.staticAlphaDeg);
            h.h.push_back(0.0);
        } else {
            foilcfd_body_motion_state ms{};
            ms.struct_size = sizeof(ms);
            must(foilcfd_get_body_motion(sim, body, &ms), sim, "motion state");
            h.t.push_back(ms.schedule_time_s);
            h.alphaDeg.push_back(ms.angle_rad / kDeg);
            h.h.push_back(ms.offset_m[1]);
        }
        h.cl.push_back(l.force_n[1] / (q * area));
        h.cd.push_back(l.force_n[0] / (q * area));
        // Nose-up moment about the quarter chord: about -z.
        h.cm.push_back(-l.moment_nm[2] / (q * area * ac.chord));
        const double frac = static_cast<double>(done) / static_cast<double>(steps);
        if (frac - lastPrint >= 0.1 || done == steps) {
            lastPrint = frac;
            std::printf("[moving] %s: %3.0f %% (step %lld) cl %+.4f cd %+.4f cm %+.4f alpha %+.2f h %+.4f m\n", ac.name,
                        100.0 * frac, static_cast<long long>(done), h.cl.back(), h.cd.back(), h.cm.back(),
                        h.alphaDeg.back(), h.h.back());
            std::fflush(stdout);
        }
    }
    must(foilcfd_get_info(sim, &info), sim, "info");
    h.mlups = info.mlups;
    if (!still) {
        foilcfd_body_motion_state ms{};
        ms.struct_size = sizeof(ms);
        must(foilcfd_get_body_motion(sim, body, &ms), sim, "motion state");
        h.revox = ms.revoxelizations;
        h.refilled = ms.refilled_cells;
        h.revoxEvery = ms.revoxelize_every;
    }
    std::printf("[moving] %s: %lld re-voxelizations every %d steps, %lld cells refilled, %.0f MLUPS\n", ac.name,
                static_cast<long long>(h.revox), h.revoxEvery, static_cast<long long>(h.refilled), h.mlups);
    foilcfd_destroy(sim);
    return h;
}

/// @brief Write a history as CSV into @p dir (when given).
void writeCsv(const std::string& dir, const char* name, const History& h) {
    if (dir.empty()) return;
    std::filesystem::create_directories(dir);
    // A diagnostic run's options name its file, so it never overwrites the method's own.
    std::string file = name;
    if (g_revoxEvery > 0) file += "_revox" + std::to_string(g_revoxEvery);
    if (!g_wallModel) file += "_bounceback";
    if (g_thickness > 0.0) file += "_t" + std::to_string(static_cast<int>(std::lround(g_thickness * 100.0)));
    std::ofstream o(std::filesystem::path(dir) / (file + ".csv"));
    o << "t_s,alpha_deg,h_m,cl,cd,cm\n";
    for (std::size_t i = 0; i < h.t.size(); ++i)
        o << h.t[i] << ',' << h.alphaDeg[i] << ',' << h.h[i] << ',' << h.cl[i] << ',' << h.cd[i] << ',' << h.cm[i] << '\n';
}

/// @brief The samples of the last @p cycles periods (schedule time > the cut).
void lastCycles(const History& h, double period, double cycles, std::vector<double>& t, std::vector<double>& y,
                const std::vector<double>& src) {
    const double tEnd = h.t.empty() ? 0.0 : h.t.back();
    for (std::size_t i = 0; i < h.t.size(); ++i)
        if (h.t[i] > tEnd - cycles * period && h.t[i] > 0.0) { t.push_back(h.t[i]); y.push_back(src[i]); }
}

// ===========================================================================
// Validations
// ===========================================================================

/// Tolerances, fixed before the runs: Theodorsen is inviscid and thin; the
/// section here is 12 % thick in a viscous, wall-modelled flow on a
/// stair-step wall, which the published viscous studies put within about 10
/// to 15 % of Theodorsen's amplitude at small amplitude.
constexpr double kTheoAmpTol = 0.15;   ///< Relative amplitude tolerance.
constexpr double kTheoPhaseTol = 10.0; ///< Phase tolerance [deg].

/// @brief Settling time before a motion starts [chords travelled].
constexpr double kSettleChords = 8.0;

/**
 * @brief Theodorsen: plunge (h = h0 sin wt, h up) or pitch about the
 *        quarter chord (alpha = a0 sin wt). Prints and checks the lift's
 *        first harmonic against the theory's.
 */
void theodorsen(bool pitch, const std::string& outDir) {
    AirfoilCase ac;
    ac.name = pitch ? "theodorsen-pitch" : "theodorsen-plunge";
    // Theodorsen's is thin-airfoil theory: a 4 % section (NACA 0004). At the
    // grid's effective Reynolds number (about 5e4) this solver gives the 12 %
    // section a lift curve that is not linear near zero angle (measured with
    // the still case: notes/MOVING_BODIES_VALIDATION.md), so it cannot be the
    // small-amplitude reference.
    ac.thickness = 0.04;
    const double k = 0.25;                       // reduced frequency w b / U
    const double b = 0.5 * ac.chord;
    const double w = k * ac.speed / b;
    const double period = 2.0 * kPi / w;
    const double settle = kSettleChords * ac.chord / ac.speed;
    const double amplitude = pitch ? 2.0 * kDeg : 0.1 * b; // a0 [rad] or h0 [m]
    std::memset(&ac.motion, 0, sizeof(ac.motion));
    foilcfd_motion_channel ch{};
    ch.kind = FOILCFD_CHANNEL_SINE;
    ch.amplitude = amplitude;
    ch.frequency_hz = w / (2.0 * kPi);
    if (pitch) {
        ac.motion.rotation = ch;
    } else {
        ac.motion.translation[0] = ch;
        ac.motion.directions[0][1] = 1.0; // plunge along +y (up)
    }
    ac.motion.start_s = settle;
    // ---- the run: the settle, then four cycles (the last three are fitted) ----
    const double dtGuess = 0.08 * (ac.chord / ac.chordCells) / ac.speed;
    const auto steps = static_cast<std::int64_t>(std::ceil((settle + 4.0 * period) / dtGuess));
    const auto every = std::max<std::int64_t>(4, static_cast<std::int64_t>(period / dtGuess / 120.0));
    const History h = runAirfoil(ac, steps, every);
    writeCsv(outDir, ac.name, h);

    // ---- the fit over the last three cycles ----
    std::vector<double> t, cl, t2, cm;
    lastCycles(h, period, 3.0, t, cl, h.cl);
    lastCycles(h, period, 3.0, t2, cm, h.cm);
    const Harmonic fl = fitHarmonic(t, cl, w);
    const Harmonic fm = fitHarmonic(t2, cm, w);
    // Forcing x(t) = A sin(wt): complex amplitude -i A.
    const std::complex<double> force(0.0, -1.0);
    const std::complex<double> C = theodorsenC(k);
    const std::complex<double> I(0.0, 1.0);
    std::complex<double> theory;
    double scaleBy;
    if (pitch) {
        theory = I * kPi * k - 0.5 * kPi * k * k + 2.0 * kPi * C * (1.0 + I * k); // Cl / alpha
        scaleBy = amplitude;
    } else {
        theory = kPi * k * k - 2.0 * kPi * I * k * C; // Cl / (h / b)
        scaleBy = amplitude / b;
    }
    const std::complex<double> meas = fl.amp() / (force * scaleBy);
    const double ampErr = std::abs(meas) / std::abs(theory) - 1.0;
    const double phM = std::arg(meas) / kDeg, phT = std::arg(theory) / kDeg;
    const double phErr = wrapDeg(phM - phT);
    std::printf("[moving] %s: k %.3f, C(k) = %.4f %+.4fi (|C| %.4f)\n", ac.name, k, C.real(), C.imag(), std::abs(C));
    std::printf("[moving] %s: |Cl|/%s measured %.4f, Theodorsen %.4f (%+.1f %%, tolerance %.0f %%)\n", ac.name,
                pitch ? "alpha0" : "(h0/b)", std::abs(meas), std::abs(theory), 100.0 * ampErr, 100.0 * kTheoAmpTol);
    std::printf("[moving] %s: lift phase to the motion measured %+.1f deg, Theodorsen %+.1f deg (%+.1f, tolerance %.0f deg)\n",
                ac.name, phM, phT, phErr, kTheoPhaseTol);
    std::printf("[moving] %s: mean cl %+.4f, fit residual rms %.4f of amplitude %.4f; cm amplitude %.4f\n", ac.name,
                fl.a0, fl.rms, std::abs(fl.amp()), std::abs(fm.amp()));
    char what[160];
    std::snprintf(what, sizeof what, "%s lift amplitude within %.0f %% of Theodorsen", ac.name, 100.0 * kTheoAmpTol);
    verdict(std::fabs(ampErr) <= kTheoAmpTol, what);
    std::snprintf(what, sizeof what, "%s lift phase within %.0f deg of Theodorsen", ac.name, kTheoPhaseTol);
    verdict(std::fabs(phErr) <= kTheoPhaseTol, what);
}

/**
 * @brief Dynamic stall: alpha = 15 + 10 sin(wt), k = 0.10, about the quarter
 *        chord (McAlister, Carr & McCroskey 1978, NASA TP-1100: Re 2.5e6,
 *        M 0.09; Table 2 case 54(d), no modification, no end plates: Cl max
 *        2.74, -Cm max 0.46, mean Cl 1.18; Table 3, with end plates: Cn max
 *        at wt = 1.16 rad, -Cm max at wt = 1.26 rad).
 *
 * A quasi-2-D LES on a 96-cell chord at the tau floor cannot be expected to
 * reproduce a 2.5e6 transitional boundary layer and its leading-edge vortex
 * to a few per cent, so the checks are the published features, stated as
 * such: the lift overshoots the static maximum, the loop is a hysteresis
 * (downstroke lift below upstroke lift), and the pitching moment stalls
 * (a nose-down peak) near the top of the cycle. The measured extremes and
 * their phases are printed beside the experiment's.
 */
void dynamicStall(const std::string& outDir) {
    AirfoilCase ac;
    ac.name = "dynamic-stall";
    ac.speed = 30.0;
    ac.nu = ac.speed * ac.chord / 2.5e6; // the experiment's Reynolds number
    const double k = 0.10;
    const double b = 0.5 * ac.chord;
    const double w = k * ac.speed / b;
    const double period = 2.0 * kPi / w;
    const double settle = kSettleChords * ac.chord / ac.speed;
    std::memset(&ac.motion, 0, sizeof(ac.motion));
    ac.motion.rotation.kind = FOILCFD_CHANNEL_SINE;
    ac.motion.rotation.mean = 15.0 * kDeg;
    ac.motion.rotation.amplitude = 10.0 * kDeg;
    ac.motion.rotation.frequency_hz = w / (2.0 * kPi);
    // Start at the bottom (5 deg) at rest: alpha = 15 - 10 cos(wt), i.e. the
    // experiment's wt_M = wt - pi/2.
    ac.motion.rotation.phase_deg = -90.0;
    ac.motion.start_s = settle;
    const double dtGuess = 0.08 * (ac.chord / ac.chordCells) / ac.speed;
    const auto steps = static_cast<std::int64_t>(std::ceil((settle + 3.0 * period) / dtGuess));
    const auto every = std::max<std::int64_t>(4, static_cast<std::int64_t>(period / dtGuess / 240.0));
    const History h = runAirfoil(ac, steps, every);
    writeCsv(outDir, ac.name, h);

    // ---- the last two cycles: extremes, phases and the loop ----
    const double tEnd = h.t.back();
    double clMax = -1e9, clMaxPh = 0.0, cmMin = 1e9, cmMinPh = 0.0, clMean = 0.0;
    double upSum = 0.0, downSum = 0.0;
    int n = 0, nLoop = 0;
    for (std::size_t i = 0; i < h.t.size(); ++i) {
        if (!(h.t[i] > tEnd - 2.0 * period)) continue;
        const double phM = std::fmod(w * h.t[i] - 0.5 * kPi + 4.0 * kPi, 2.0 * kPi); // the experiment's wt
        if (h.cl[i] > clMax) { clMax = h.cl[i]; clMaxPh = phM; }
        if (h.cm[i] < cmMin) { cmMin = h.cm[i]; cmMinPh = phM; }
        clMean += h.cl[i];
        ++n;
        // Hysteresis: lift on the upstroke (wt_M in (-pi/2, pi/2)) against the
        // downstroke, both between 8 and 22 deg, where the loop opens.
        if (h.alphaDeg[i] > 8.0 && h.alphaDeg[i] < 22.0) {
            const bool up = std::cos(phM) > 0.0;
            (up ? upSum : downSum) += h.cl[i];
            ++nLoop;
        }
    }
    clMean /= std::max(n, 1);
    // ---- the static maximum of the same experiment: TP-1100 Fig. 6, the
    //      static normal force without end plates peaks at about 1.5 near
    //      16 deg (the lift there is a few per cent less) ----
    const double staticBound = 1.5;
    std::printf("[moving] dynamic-stall: Cl max %.3f at wt %.2f rad (McAlister 1978: 2.74; Cn max at 1.16 rad)\n", clMax,
                clMaxPh);
    std::printf("[moving] dynamic-stall: Cm min %.3f at wt %.2f rad (McAlister 1978: -0.46; -Cm max at 1.26 rad)\n", cmMin,
                cmMinPh);
    std::printf("[moving] dynamic-stall: mean Cl %.3f over two cycles (McAlister 1978: 1.18)\n", clMean);
    std::printf("[moving] dynamic-stall: upstroke lift sum %.2f, downstroke %.2f over %d samples between 8 and 22 deg\n",
                upSum, downSum, nLoop);
    verdict(clMax > staticBound, "dynamic-stall lift overshoots the static maximum (Cl max above TP-1100's static 1.5)");
    verdict(upSum > downSum, "dynamic-stall lift loop is a hysteresis (downstroke below upstroke)");
    verdict(cmMin < -0.15 && std::cos(cmMinPh) < 0.6 && std::sin(cmMinPh) > 0.0,
            "dynamic-stall moment stalls nose-down near the top of the stroke (Cm min below -0.15 at wt in (0.9, pi))");
}

/**
 * @brief A steady alpha sweep in one run: the section turns between holds of
 *        -4, 0, 4 and 8 degrees (a rotation table), each held long enough to
 *        settle; the last third of each hold is averaged. The lift slope over
 *        those angles is checked against thin-airfoil theory, 2 pi per radian
 *        (Abbott & von Doenhoff 1959), within 15 %: a 12 % section in a
 *        viscous flow sits somewhat below it (McAlister et al. 1978, TP-1100
 *        Fig. 6: the static normal force of the NACA 0012 at Re 2.5e6 rises
 *        about 0.1 per degree below 12 degrees, wall interference included).
 */
void polar(const std::string& outDir) {
    AirfoilCase ac;
    ac.name = "polar";
    ac.thickness = 0.04; // the thin section of the Theodorsen cases (see there)
    const double hold = 14.0 * ac.chord / ac.speed;
    const double ramp = 1.0 * ac.chord / ac.speed;
    const double angles[] = {-4.0, 0.0, 4.0, 8.0};
    std::vector<double> rows;
    double t = 0.0;
    for (double a : angles) {
        rows.push_back(t); rows.push_back(a * kDeg);
        t += hold;
        rows.push_back(t); rows.push_back(a * kDeg);
        t += ramp;
    }
    std::memset(&ac.motion, 0, sizeof(ac.motion));
    ac.motion.rotation.kind = FOILCFD_CHANNEL_TABLE;
    ac.motion.rotation.table = rows.data();
    ac.motion.rotation.table_rows = static_cast<int32_t>(rows.size() / 2);
    const double dtGuess = 0.08 * (ac.chord / ac.chordCells) / ac.speed;
    const double total = t - ramp;
    const auto steps = static_cast<std::int64_t>(std::ceil(total / dtGuess));
    const auto every = std::max<std::int64_t>(8, static_cast<std::int64_t>(ac.chord / ac.speed / dtGuess / 10.0));
    const History h = runAirfoil(ac, steps, every);
    writeCsv(outDir, ac.name, h);
    // ---- each hold's last third ----
    std::vector<double> al, clv;
    for (std::size_t j = 0; j < std::size(angles); ++j) {
        const double t0 = static_cast<double>(j) * (hold + ramp);
        const double from = t0 + hold * (2.0 / 3.0), to = t0 + hold;
        double s = 0.0, sd = 0.0, sm = 0.0;
        int c = 0;
        for (std::size_t i = 0; i < h.t.size(); ++i)
            if (h.t[i] >= from && h.t[i] <= to) { s += h.cl[i]; sd += h.cd[i]; sm += h.cm[i]; ++c; }
        if (c == 0) continue;
        al.push_back(angles[j]);
        clv.push_back(s / c);
        std::printf("[moving] polar: alpha %+5.1f deg: cl %+.4f cd %.4f cm %+.4f (%d samples)\n", angles[j], s / c, sd / c,
                    sm / c, c);
    }
    // ---- least-squares slope ----
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (std::size_t i = 0; i < al.size(); ++i) {
        sx += al[i]; sy += clv[i]; sxx += al[i] * al[i]; sxy += al[i] * clv[i];
    }
    const double nn = static_cast<double>(al.size());
    const double slopeDeg = (nn * sxy - sx * sy) / std::max(nn * sxx - sx * sx, 1e-30);
    const double slopeRad = slopeDeg / kDeg;
    std::printf("[moving] polar: lift slope %.4f per deg = %.3f per rad (thin-airfoil 2 pi = %.3f; %+.1f %%)\n", slopeDeg,
                slopeRad, 2.0 * kPi, 100.0 * (slopeRad / (2.0 * kPi) - 1.0));
    verdict(nn >= 4 && std::fabs(slopeRad / (2.0 * kPi) - 1.0) <= 0.15, "polar lift slope within 15 % of 2 pi per radian");
}

/**
 * @brief A still section at one angle (no motion at all): the reference a
 *        moving run is read against, same tunnel and air as the others. Runs
 *        14 chords of flow and prints the last third's mean coefficients and
 *        the lift's standard deviation. Checks nothing.
 */
void stillSection(double alphaDeg, const std::string& outDir) {
    AirfoilCase ac;
    ac.name = "still";
    ac.staticAlphaDeg = alphaDeg;
    const double dtGuess = 0.08 * (ac.chord / ac.chordCells) / ac.speed;
    const double total = 14.0 * ac.chord / ac.speed;
    const auto steps = static_cast<std::int64_t>(std::ceil(total / dtGuess));
    const auto every = std::max<std::int64_t>(8, static_cast<std::int64_t>(ac.chord / ac.speed / dtGuess / 10.0));
    const History h = runAirfoil(ac, steps, every);
    writeCsv(outDir, ("still_" + std::to_string(static_cast<int>(std::lround(alphaDeg)))).c_str(), h);
    double s = 0, sd = 0, sm = 0, s2 = 0;
    int c = 0;
    for (std::size_t i = 0; i < h.t.size(); ++i)
        if (h.t[i] >= total * (2.0 / 3.0)) { s += h.cl[i]; sd += h.cd[i]; sm += h.cm[i]; s2 += h.cl[i] * h.cl[i]; ++c; }
    if (c == 0) return;
    const double m = s / c;
    std::printf("[moving] still: alpha %+.1f deg: cl %+.4f (std %.4f) cd %.4f cm %+.4f over %d samples\n", alphaDeg, m,
                std::sqrt(std::max(0.0, s2 / c - m * m)), sd / c, sm / c, c);
}

// ===========================================================================
// Quick checks (CTest): refusals, the pose of the cells, the motion state
// ===========================================================================

/// @brief A small closed box (12 facets) as a binary STL [m].
std::vector<unsigned char> boxStl(const double lo[3], const double hi[3]) {
    std::vector<unsigned char> out(80, 0);
    const std::uint32_t count = 12;
    const auto* cp = reinterpret_cast<const unsigned char*>(&count);
    out.insert(out.end(), cp, cp + 4);
    auto c = [&](int i, double p[3]) {
        p[0] = (i & 1) ? hi[0] : lo[0];
        p[1] = (i & 2) ? hi[1] : lo[1];
        p[2] = (i & 4) ? hi[2] : lo[2];
    };
    const int faces[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
    for (const auto& f : faces) {
        double a[3], b[3], d[3], e[3];
        c(f[0], a); c(f[1], b); c(f[2], d); c(f[3], e);
        putTri(out, a, b, d);
        putTri(out, a, d, e);
    }
    return out;
}

/// @brief Centroid of the solid cells of body 0 [cells], from the solid field.
bool solidCentroid(foilcfd_sim* sim, const foilcfd_info& info, double out[3], long long* cells) {
    const std::size_t n = static_cast<std::size_t>(info.nx) * info.ny * info.nz;
    std::vector<float> f(n);
    if (foilcfd_read_field(sim, FOILCFD_FIELD_SOLID, nullptr, f.data(), n) != FOILCFD_OK) return false;
    double s[3] = {0, 0, 0};
    long long c = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (f[i] != 2.0f) continue; // 1 + owner, body 0
        const long long x = static_cast<long long>(i % info.nx);
        const long long y = static_cast<long long>((i / info.nx) % info.ny);
        const long long z = static_cast<long long>(i / (static_cast<std::size_t>(info.nx) * info.ny));
        s[0] += x + 0.5; s[1] += y + 0.5; s[2] += z + 0.5;
        ++c;
    }
    if (c == 0) return false;
    for (int k = 0; k < 3; ++k) out[k] = s[k] / static_cast<double>(c);
    *cells = c;
    return true;
}

void quickChecks() {
    std::printf("[moving] %s\n", foilcfd_version_string());
    // ---- a still tunnel with one small box ----
    foilcfd_config cfg;
    foilcfd_config_defaults(&cfg);
    cfg.nx = 96; cfg.ny = 48; cfg.nz = 24;
    cfg.cell_size_m = 0.01;
    cfg.inflow_ms[0] = 5.0;
    cfg.kinematic_viscosity_m2s = 1e-2;
    cfg.device_index = -1;
    const double lo[3] = {0.30, 0.20, 0.08}, hi[3] = {0.38, 0.28, 0.16};
    const std::vector<unsigned char> box = boxStl(lo, hi);

    // ---- refusals: no channel, a falling table, a zero direction, rotor + motion ----
    {
        foilcfd_sim* sim = nullptr;
        must(foilcfd_create(&cfg, &sim), nullptr, "create");
        int32_t b = -1;
        must(foilcfd_add_stl_memory(sim, box.data(), box.size(), nullptr, &b), sim, "box");
        foilcfd_body_motion mo{};
        mo.struct_size = sizeof(mo);
        verdict(foilcfd_set_body_motion(sim, b, &mo) == FOILCFD_ERR_INVALID_ARGUMENT, "a motion with no channel is refused");
        const double falling[] = {0.0, 0.0, 0.2, 0.01, 0.1, 0.02};
        mo.translation[0].kind = FOILCFD_CHANNEL_TABLE;
        mo.translation[0].table = falling;
        mo.translation[0].table_rows = 3;
        mo.directions[0][0] = 1.0;
        verdict(foilcfd_set_body_motion(sim, b, &mo) == FOILCFD_ERR_INVALID_ARGUMENT, "a table whose times fall is refused");
        const double rising[] = {0.0, 0.0, 0.2, 0.05};
        mo.translation[0].table = rising;
        mo.translation[0].table_rows = 2;
        mo.directions[0][0] = 0.0;
        verdict(foilcfd_set_body_motion(sim, b, &mo) == FOILCFD_ERR_INVALID_ARGUMENT, "a zero direction is refused");
        mo.directions[0][0] = 1.0;
        mo.struct_size = 8;
        verdict(foilcfd_set_body_motion(sim, b, &mo) == FOILCFD_ERR_INVALID_ARGUMENT, "a wrong struct_size is refused");
        mo.struct_size = sizeof(mo);
        must(foilcfd_set_body_motion(sim, b, &mo), sim, "a good motion");
        const double ax[3] = {0, 0, 1}, pt[3] = {0.34, 0.24, 0.12};
        verdict(foilcfd_set_rotor(sim, b, ax, pt, 10.0, 0) == FOILCFD_ERR_INVALID_ARGUMENT,
                "a scheduled body cannot also be a rotor");
        foilcfd_destroy(sim);
    }

    // ---- translation: the cells follow a table, the state reports it ----
    {
        foilcfd_sim* sim = nullptr;
        must(foilcfd_create(&cfg, &sim), nullptr, "create");
        int32_t b = -1;
        must(foilcfd_add_stl_memory(sim, box.data(), box.size(), nullptr, &b), sim, "box");
        foilcfd_body_motion mo{};
        mo.struct_size = sizeof(mo);
        // 0.10 m (10 cells) up along +y over 0.4 s, after holding 0.05 s.
        const double rows[] = {0.0, 0.0, 0.4, 0.10};
        mo.translation[0].kind = FOILCFD_CHANNEL_TABLE;
        mo.translation[0].table = rows;
        mo.translation[0].table_rows = 2;
        mo.directions[0][1] = 2.0; // any length: the library makes it unit
        mo.start_s = 0.05;
        must(foilcfd_set_body_motion(sim, b, &mo), sim, "translation");
        must(foilcfd_step(sim, 0), sim, "build");
        foilcfd_info info{};
        info.struct_size = sizeof(info);
        must(foilcfd_get_info(sim, &info), sim, "info");
        double c0[3];
        long long n0 = 0;
        verdict(solidCentroid(sim, info, c0, &n0), "the moving box has cells at its start pose");
        // Run to 0.25 s of schedule time (0.3 s of sim time): d = 0.0625 m.
        const auto steps = static_cast<std::int64_t>(std::lround(0.30 / info.time_step_s));
        must(foilcfd_step(sim, steps), sim, "step");
        foilcfd_body_motion_state ms{};
        ms.struct_size = sizeof(ms);
        must(foilcfd_get_body_motion(sim, b, &ms), sim, "state");
        const double want = 0.10 * (ms.schedule_time_s / 0.4);
        std::printf("[moving] translation: on %s\n", info.device_name);
        std::printf("[moving] translation: schedule time %.4f s, offset %.5f m (table %.5f), speed %.4f m/s (table 0.25), "
                    "cells cut at %.5f m, %lld re-voxelizations every %d steps\n",
                    ms.schedule_time_s, ms.offset_m[1], want, ms.velocity_ms[1], ms.cells_offset_m[1],
                    static_cast<long long>(ms.revoxelizations), ms.revoxelize_every);
        verdict(std::fabs(ms.offset_m[1] - want) < 1e-9 && std::fabs(ms.velocity_ms[1] - 0.25) < 1e-9,
                "the motion state is the table's value and slope");
        double c1[3];
        long long n1 = 0;
        verdict(solidCentroid(sim, info, c1, &n1), "the moving box still has cells");
        const double moved = c1[1] - c0[1];
        const double expect = ms.cells_offset_m[1] / cfg.cell_size_m;
        std::printf("[moving] translation: the cells' centroid moved %.3f cells up (the cut pose says %.3f), x %.3f, z %.3f\n",
                    moved, expect, c1[0] - c0[0], c1[2] - c0[2]);
        verdict(std::fabs(moved - expect) < 0.75 && std::fabs(c1[0] - c0[0]) < 0.5,
                "the cells follow the translation within a cell");
        verdict(ms.revoxelizations > 0, "the moving body was re-voxelized");
        foilcfd_loads l{};
        must(foilcfd_get_loads(sim, b, &l), sim, "loads");
        verdict(std::isfinite(l.force_n[0]) && std::isfinite(l.force_n[1]), "the moving body's loads are finite");
        std::printf("[moving] translation: moment point now (%.4f, %.4f, %.4f) m\n", l.moment_ref_m[0], l.moment_ref_m[1],
                    l.moment_ref_m[2]);
        // The default moment point is the transform's translation (0, 0, 0)
        // here; a pure translation carries it by the offset.
        verdict(std::fabs(l.moment_ref_m[1] - ms.offset_m[1]) < 1e-9 && std::fabs(l.moment_ref_m[0]) < 1e-12,
                "the moment point rides the motion");
        foilcfd_destroy(sim);
    }

    // ---- rotation: a quarter turn of an off-hinge box about +z ----
    {
        foilcfd_sim* sim = nullptr;
        must(foilcfd_create(&cfg, &sim), nullptr, "create");
        int32_t b = -1;
        must(foilcfd_add_stl_memory(sim, box.data(), box.size(), nullptr, &b), sim, "box");
        foilcfd_body_motion mo{};
        mo.struct_size = sizeof(mo);
        mo.axis[2] = 1.0;
        // Hinge 0.08 m ahead (-x) of the box centre, at its height.
        mo.point_m[0] = 0.26; mo.point_m[1] = 0.24; mo.point_m[2] = 0.12;
        const double rows[] = {0.0, 0.0, 0.2, 0.5 * kPi};
        mo.rotation.kind = FOILCFD_CHANNEL_TABLE;
        mo.rotation.table = rows;
        mo.rotation.table_rows = 2;
        must(foilcfd_set_body_motion(sim, b, &mo), sim, "rotation");
        must(foilcfd_step(sim, 0), sim, "build");
        foilcfd_info info{};
        info.struct_size = sizeof(info);
        must(foilcfd_get_info(sim, &info), sim, "info");
        const auto steps = static_cast<std::int64_t>(std::lround(0.25 / info.time_step_s));
        must(foilcfd_step(sim, steps), sim, "step");
        double c1[3];
        long long n1 = 0;
        const bool have = solidCentroid(sim, info, c1, &n1);
        foilcfd_body_motion_state ms{};
        ms.struct_size = sizeof(ms);
        must(foilcfd_get_body_motion(sim, b, &ms), sim, "state");
        // The box centre (0.34, 0.24) turned a quarter about (0.26, 0.24): (0.26, 0.32).
        std::printf("[moving] rotation: angle %.4f rad (table %.4f), cells cut at %.4f rad, centroid (%.2f, %.2f) cells, "
                    "expected (26.00, 32.00)\n",
                    ms.angle_rad, 0.5 * kPi, ms.cells_angle_rad, have ? c1[0] : -1.0, have ? c1[1] : -1.0);
        verdict(have && std::fabs(c1[0] - 26.0) < 0.75 && std::fabs(c1[1] - 32.0) < 0.75,
                "the cells follow the rotation about the hinge within a cell");
        foilcfd_destroy(sim);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string mode, outDir;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) outDir = argv[++i];
        else if (a == "--revox" && i + 1 < argc) g_revoxEvery = std::max(0, std::atoi(argv[++i]));
        else if (a == "--no-wall-model") g_wallModel = false;
        else if (a == "--alpha" && i + 1 < argc) g_stillAlpha = std::atof(argv[++i]);
        else if (a == "--thickness" && i + 1 < argc) g_thickness = std::clamp(std::atof(argv[++i]), 0.02, 0.3);
        else if (mode.empty()) mode = a;
        else {
            std::printf("usage: test_moving_bodies [theodorsen-plunge|theodorsen-pitch|dynamic-stall|polar|still] [--out <dir>] [--revox N] [--no-wall-model] [--alpha deg] [--thickness t/c]\n");
            return 2;
        }
    }
    if (foilcfd_abi_version() != FOILCFD_ABI_VERSION) {
        std::printf("[moving] library ABI %u, header %u\n", foilcfd_abi_version(), FOILCFD_ABI_VERSION);
        return 2;
    }
    if (mode.empty()) quickChecks();
    else if (mode == "theodorsen-plunge") theodorsen(false, outDir);
    else if (mode == "theodorsen-pitch") theodorsen(true, outDir);
    else if (mode == "dynamic-stall") dynamicStall(outDir);
    else if (mode == "polar") polar(outDir);
    else if (mode == "still") stillSection(g_stillAlpha, outDir);
    else {
        std::printf("[moving] unknown case \"%s\"\n", mode.c_str());
        return 2;
    }
    std::printf("[moving] %s: %d check(s) failed\n", mode.empty() ? "quick" : mode.c_str(), g_failures);
    return g_failures == 0 ? 0 : 1;
}
