// FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
/*
 * test_rotor_models.c - plain-C GPU test of the rotor models of the headless
 * library (foilcfd.h, ABI 3: foilcfd_add_actuator_disk,
 * foilcfd_add_actuator_line, foilcfd_state_fingerprint).
 *
 * Four checks, all on a real GPU:
 *
 *   1. Hover disk vs momentum theory. A uniformly loaded actuator disk in a
 *      slow coflow V (axial momentum theory in climb: the disk-plane speed is
 *      V + v_i, v_i = -V/2 + sqrt(V^2/4 + T / (2 rho A))). The mean axial
 *      speed over the disk must be within 15 % of the theory; the reported
 *      thrust must equal the table's integral and the reported power the
 *      table's torque times omega (0.5 %: the reaction is exact by
 *      construction, the rest is float storage).
 *   2. Actuator line vs a blade-element momentum theory (BEMT) solved here,
 *      with Prandtl's tip loss, on the same blade (three blades, constant
 *      chord, a twist of the local inflow angle plus 6 degrees, a linear
 *      polar). Thrust within 20 %, torque within 25 % (the resolved wake
 *      carries its own tip loss and the tunnel blocks about a tenth of the
 *      section, so the two differ by a few per cent before any error).
 *   3. Zero cost. The same short cube run three times: twice with no rotor
 *      model and once with an actuator disk whose table is all zeros (the
 *      hook and its kernel run, every force is zero). All three population
 *      fingerprints must be equal bit for bit; a loaded disk must change it.
 *   4. Ducted vs open disk. The disk of test 1 inside a cylinder duct with a
 *      rounded inlet lip (a revolved profile written here as STL). Momentum
 *      theory for a ducted fan with exit-to-disk area ratio sigma gives, at
 *      the same disk thrust, twice sigma the total thrust and sqrt(2 sigma)
 *      the figure of merit T^1.5 / P of the open disk (P = disk thrust x
 *      disk-plane speed). Both ratios must exceed 1.05 (the duct helps) and
 *      stay under 1.1 x the ideal.
 *
 * Exit code 0 = pass.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "foilcfd/foilcfd.h"

static int g_failures = 0;

/* Report one check; failures are counted, the run continues. */
static void expect(int ok, const char* what) {
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

/* Abort the current case when the library refuses a call. */
#define CALL(sim, expr)                                                        \
    do {                                                                       \
        foilcfd_status st_ = (expr);                                           \
        if (st_ != FOILCFD_OK) {                                               \
            printf("  [FAIL] %s -> %s: %s\n", #expr, foilcfd_status_string(st_), \
                   foilcfd_last_error(sim));                                   \
            ++g_failures;                                                      \
            goto done;                                                         \
        }                                                                      \
    } while (0)

#define PI 3.14159265358979323846

/* ------------------------------------------------------------------------ */
/* Binary STL builder (as test_capi.c): triangles into a growing buffer.     */
/* ------------------------------------------------------------------------ */
typedef struct {
    unsigned char* data;
    size_t size;
    uint32_t tris;
    uint32_t cap;
} Stl;

static void stl_init(Stl* s, uint32_t capTris) {
    s->cap = capTris;
    s->tris = 0;
    s->size = 84 + 50u * (size_t)capTris;
    s->data = (unsigned char*)calloc(1, s->size);
}

static void stl_tri(Stl* s, const float* a, const float* b, const float* c) {
    unsigned char* p;
    float rec[12];
    if (!s->data || s->tris >= s->cap) return;
    p = s->data + 84 + 50u * (size_t)s->tris;
    rec[0] = rec[1] = rec[2] = 0.0f; /* normal left zero: the voxelizer ignores it */
    memcpy(rec + 3, a, 3 * sizeof(float));
    memcpy(rec + 6, b, 3 * sizeof(float));
    memcpy(rec + 9, c, 3 * sizeof(float));
    memcpy(p, rec, sizeof rec);
    ++s->tris;
    memcpy(s->data + 80, &s->tris, 4);
}

/* Box with centre c and half extents h, axis-aligned. */
static void stl_box(Stl* s, const double c[3], const double h[3]) {
    static const int f[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1},
                                {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
    float v[8][3];
    int i, k;
    for (i = 0; i < 8; ++i)
        for (k = 0; k < 3; ++k)
            v[i][k] = (float)(c[k] + (((i >> k) & 1) ? h[k] : -h[k]));
    for (i = 0; i < 6; ++i) {
        stl_tri(s, v[f[i][0]], v[f[i][1]], v[f[i][2]]);
        stl_tri(s, v[f[i][0]], v[f[i][2]], v[f[i][3]]);
    }
}

/* Surface of revolution about the line through (x, cy, cz) along +x: the
   closed profile (xs[i], rs[i]), i < n (r > 0 throughout), swept through
   `segs` angular steps. Every vertex comes from its (profile, angle) index
   pair, so neighbouring quads share their vertices exactly and the surface
   is closed (watertight). */
static void stl_revolve(Stl* s, const double* xs, const double* rs, int n, int segs, double cy, double cz) {
    int i, j;
    for (i = 0; i < n; ++i) {
        const int i1 = (i + 1) % n;
        for (j = 0; j < segs; ++j) {
            const int j1 = (j + 1) % segs;
            const double t0 = 2.0 * PI * j / segs, t1 = 2.0 * PI * j1 / segs;
            float a[3], b[3], c[3], d[3];
            a[0] = (float)xs[i];  a[1] = (float)(cy + rs[i] * cos(t0));  a[2] = (float)(cz + rs[i] * sin(t0));
            b[0] = (float)xs[i1]; b[1] = (float)(cy + rs[i1] * cos(t0)); b[2] = (float)(cz + rs[i1] * sin(t0));
            c[0] = (float)xs[i1]; c[1] = (float)(cy + rs[i1] * cos(t1)); c[2] = (float)(cz + rs[i1] * sin(t1));
            d[0] = (float)xs[i];  d[1] = (float)(cy + rs[i] * cos(t1));  d[2] = (float)(cz + rs[i] * sin(t1));
            stl_tri(s, a, b, c);
            stl_tri(s, a, c, d);
        }
    }
}

static void stl_free(Stl* s) {
    free(s->data);
    s->data = NULL;
}

/* ======================================================================== */
/* Shared actuator-disk case (tests 1 and 4)                                 */
/* ======================================================================== */
/* Tunnel 192 x 64 x 64 cells of 1 cm, coflow 0.5 m/s along +x. The disk
   (radius 8 cells) sits on the cell-centre plane x = 48.5 cells, its axis
   -x (it pushes the air downstream, +x), loaded uniformly to the thrust that
   gives a hover induced speed of 2 m/s, plus a light swirl. */
enum { DNX = 192, DNY = 64, DNZ = 64, DSETTLE = 8000, DSAMPLES = 20, DEVERY = 200 };
static const double kDx = 0.01;      /* cell [m] */
static const double kRho = 1.225;    /* air density [kg/m^3] */
static const double kNu = 5.0e-4;    /* kinematic viscosity [m^2/s]: tau about 0.503 */
static const double kCoflow = 0.5;   /* V [m/s] */
static const double kDiskR = 0.08;   /* disk radius [m] = 8 cells */
static const double kVh = 2.0;       /* hover induced speed the thrust is set for [m/s] */
static const double kDiskOmega = 300.0; /* rad/s */
static const double kDiskX = 0.485;  /* disk plane: the centre of cell x = 48 */
static const double kDiskYZ = 0.32;  /* tunnel centre line */

typedef struct {
    double thrust;     /* disk thrust (reported) [N] */
    double power;      /* disk shaft power (reported) [W] */
    double vDisk;      /* mean physical axial speed over the disk [m/s] */
    double ductThrust; /* duct force along the disk axis [N] (0 open) */
    int ok;
} DiskResult;

/* Thrust and torque of the disk: T from v_h = sqrt(T / (2 rho A)); Q a
   light swirl, 2 % of T R. */
static double disk_T(void) { return 2.0 * kRho * PI * kDiskR * kDiskR * kVh * kVh; }
static double disk_Q(void) { return 0.02 * disk_T() * kDiskR; }

/* One disk run, open or inside the duct; fills the means over the samples. */
static void disk_run(int ducted, double ductInnerR, DiskResult* out) {
    foilcfd_config cfg;
    foilcfd_sim* sim = NULL;
    foilcfd_actuator_disk d;
    Stl stl;
    float* vel = NULL;
    double radial[6];
    int32_t diskBody = -1, ductBody = -1;
    const double T = disk_T(), Q = disk_Q(), A = PI * kDiskR * kDiskR;
    int i, y, z;
    memset(out, 0, sizeof *out);
    stl.data = NULL;
    foilcfd_config_defaults(&cfg);
    cfg.nx = DNX; cfg.ny = DNY; cfg.nz = DNZ;
    cfg.cell_size_m = kDx;
    cfg.inflow_ms[0] = kCoflow;
    cfg.air_density_kgm3 = kRho;
    cfg.kinematic_viscosity_m2s = kNu;
    CALL(NULL, foilcfd_create(&cfg, &sim));

    /* ---- the duct: inner radius ri, a 2.5-cell wall, a half-round inlet
       lip 5 cm upstream of the disk, the exit 11 cm downstream ---------- */
    if (ducted) {
        enum { LIP = 12, SEGS = 128 };
        double xs[LIP + 4], rs[LIP + 4];
        const double ri = ductInnerR, ro = ductInnerR + 0.025;
        const double lr = 0.5 * (ro - ri), rc = 0.5 * (ri + ro);
        const double x0 = kDiskX - 0.05, x1 = kDiskX + 0.11, xc = x0 + lr;
        foilcfd_transform tr;
        int n = 0, k;
        xs[n] = x1; rs[n] = ri; ++n;                     /* exit, inner corner */
        for (k = 0; k <= LIP; ++k) {                     /* inner wall into the lip, round the front */
            const double t = -0.5 * PI - PI * k / LIP;   /* -90 .. -270 degrees */
            xs[n] = xc + lr * cos(t);
            rs[n] = rc + lr * sin(t);
            ++n;
        }
        xs[n] = x1; rs[n] = ro; ++n;                     /* outer wall to the exit */
        stl_init(&stl, (uint32_t)(2 * n * SEGS));
        stl_revolve(&stl, xs, rs, n, SEGS, kDiskYZ, kDiskYZ);
        memset(&tr, 0, sizeof tr);
        tr.scale = 1.0;
        tr.rotation_axis[1] = 1.0;
        CALL(sim, foilcfd_add_stl_memory(sim, stl.data, stl.size, &tr, &ductBody));
    }

    /* ---- the disk: dT/dr = 2 T r / R^2 (uniform T / A), dQ/dr = 2 Q r / R^2 */
    radial[0] = 0.0;    radial[1] = 0.0;                radial[2] = 0.0;
    radial[3] = kDiskR; radial[4] = 2.0 * T / kDiskR;   radial[5] = 2.0 * Q / kDiskR;
    memset(&d, 0, sizeof d);
    d.struct_size = sizeof d;
    d.axis[0] = -1.0;
    d.point_m[0] = kDiskX; d.point_m[1] = kDiskYZ; d.point_m[2] = kDiskYZ;
    d.omega_rads = kDiskOmega;
    d.hub_radius_m = 0.0;
    d.tip_radius_m = kDiskR;
    d.radial = radial;
    d.radial_rows = 2;
    d.thickness_cells = 0.0; /* 2 */
    CALL(sim, foilcfd_add_actuator_disk(sim, &d, &diskBody));

    /* ---- settle, then sample ------------------------------------------------ */
    CALL(sim, foilcfd_step(sim, DSETTLE));
    vel = (float*)malloc(sizeof(float) * 3 * DNY * DNZ);
    if (!vel) { expect(0, "memory for the disk plane"); goto done; }
    {
        foilcfd_info info;
        double dt, dU;
        const int32_t box[6] = {48, 0, 0, 49, DNY, DNZ};
        memset(&info, 0, sizeof info);
        info.struct_size = sizeof info;
        CALL(sim, foilcfd_get_info(sim, &info));
        dt = info.time_step_s;
        /* The exact difference method's physical speed adds half a step of
           the force over the density: at the disk's mid-plane (profile peak
           1, thickness H = 2 cells) the force per volume is T / (A H). */
        dU = 0.5 * T / (kRho * A * 2.0 * kDx) * dt;
        for (i = 0; i < DSAMPLES; ++i) {
            foilcfd_rotor_loads r;
            double sum = 0.0;
            int count = 0;
            CALL(sim, foilcfd_step(sim, DEVERY));
            CALL(sim, foilcfd_get_rotor_loads(sim, diskBody, &r));
            CALL(sim, foilcfd_read_field(sim, FOILCFD_FIELD_VELOCITY, box, vel, (size_t)3 * DNY * DNZ));
            for (z = 0; z < DNZ; ++z)
                for (y = 0; y < DNY; ++y) {
                    const double ry = (y + 0.5) - kDiskYZ / kDx, rz = (z + 0.5) - kDiskYZ / kDx;
                    if (sqrt(ry * ry + rz * rz) > kDiskR / kDx) continue;
                    sum += vel[3 * ((size_t)z * DNY + (size_t)y)];
                    ++count;
                }
            out->thrust += r.thrust_n / DSAMPLES;
            out->power += r.shaft_power_w / DSAMPLES;
            out->vDisk += (count > 0 ? sum / count : 0.0) / DSAMPLES;
            if (ducted) {
                foilcfd_loads l;
                CALL(sim, foilcfd_get_loads(sim, ductBody, &l));
                out->ductThrust += -l.force_n[0] / DSAMPLES; /* along the disk axis, -x */
            }
        }
        out->vDisk += dU;
        printf("    %s: thrust %.5f N (table %.5f), power %.5f W (table %.5f), disk-plane speed %.4f m/s"
               " (half-force part %.4f)%s",
               ducted ? "ducted" : "open", out->thrust, T, out->power, Q * kDiskOmega, out->vDisk, dU,
               ducted ? "" : "\n");
        if (ducted) printf(", duct thrust %.5f N\n", out->ductThrust);
    }
    out->ok = 1;
done:
    free(vel);
    foilcfd_destroy(sim);
    stl_free(&stl);
}

/* ------------------------------------------------------------------------ */
/* 1. Hover disk vs momentum theory                                          */
/* ------------------------------------------------------------------------ */
static void test_disk_momentum(DiskResult* open) {
    const double T = disk_T(), Q = disk_Q(), A = PI * kDiskR * kDiskR;
    const double vi = -0.5 * kCoflow + sqrt(0.25 * kCoflow * kCoflow + T / (2.0 * kRho * A));
    printf("Actuator disk vs momentum theory (coflow %.2f m/s)\n", kCoflow);
    disk_run(0, 0.0, open);
    if (!open->ok) return;
    printf("    momentum theory: V + v_i = %.4f m/s\n", kCoflow + vi);
    expect(fabs(open->thrust - T) < 5e-3 * T, "the disk reports the table's thrust (0.5%)");
    expect(fabs(open->power - Q * kDiskOmega) < 5e-3 * Q * kDiskOmega,
           "the disk reports the table's torque times omega as its power (0.5%)");
    expect(isfinite(open->vDisk) && fabs(open->vDisk / (kCoflow + vi) - 1.0) < 0.15,
           "the disk-plane speed is within 15% of momentum theory");
}

/* ------------------------------------------------------------------------ */
/* 2. Actuator line vs BEMT                                                  */
/* ------------------------------------------------------------------------ */
/* Rotor: three blades, R = 0.2 m (20 cells), hub 0.04 m, chord 0.03 m,
   twist = atan(V / (Omega r)) + 6 degrees, in a 5 m/s axial flow at
   150 rad/s (tip speed ratio 6). Polar: thin airfoil, Cd = 0.01 + 0.01 Cl^2,
   stall at 12 degrees, Cl_max 1.2. */
enum { LNX = 176, LNY = 112, LNZ = 112, LROWS = 9, LPOINTS = 16, LSETTLE = 8000, LSAMPLES = 24, LEVERY = 200 };
static const double kLV = 5.0, kLOmega = 150.0, kLR = 0.2, kLHub = 0.04, kLChord = 0.03;
static const int kLBlades = 3;
static const double kLPitchDeg = 6.0;

static double line_twist_deg(double r) { return atan(kLV / (kLOmega * r)) * 180.0 / PI + kLPitchDeg; }

static void line_polar(foilcfd_polar* p) {
    p->cl_alpha_per_rad = 2.0 * PI;
    p->alpha0_deg = 0.0;
    p->cd0 = 0.01;
    p->k = 0.01;
    p->alpha_stall_deg = 12.0;
    p->cl_max = 1.2;
}

/* BEMT on the actuator line's own points (LPOINTS equal segments from hub to
   tip), Prandtl tip loss, the same polar before stall. Propeller form:
   a / (1 + a) = sigma Cn / (4 F sin^2 phi), a' / (1 - a') = sigma Ct /
   (4 F sin phi cos phi). */
static void bemt(double* thrust, double* torque) {
    foilcfd_polar p;
    const double seg = (kLR - kLHub) / LPOINTS;
    int k, it;
    line_polar(&p);
    *thrust = 0.0;
    *torque = 0.0;
    for (k = 0; k < LPOINTS; ++k) {
        const double r = kLHub + (k + 0.5) * seg;
        const double sigma = kLBlades * kLChord / (2.0 * PI * r);
        const double twist = line_twist_deg(r) * PI / 180.0;
        double a = 0.05, ap = 0.01, phi = 0.0, cn = 0.0, ct = 0.0, W2 = 0.0;
        for (it = 0; it < 2000; ++it) {
            const double va = kLV * (1.0 + a), vt = kLOmega * r * (1.0 - ap);
            double alpha, cl, cd, f, F, x, yv, an, apn;
            phi = atan2(va, vt);
            alpha = twist - phi;
            cl = p.cl_alpha_per_rad * alpha;
            if (cl > p.cl_max) cl = p.cl_max;
            if (cl < -p.cl_max) cl = -p.cl_max;
            cd = p.cd0 + p.k * cl * cl;
            cn = cl * cos(phi) - cd * sin(phi);
            ct = cl * sin(phi) + cd * cos(phi);
            f = 0.5 * kLBlades * (kLR - r) / (r * sin(phi));
            F = 2.0 / PI * acos(exp(-f));
            if (F < 1e-4) F = 1e-4;
            x = sigma * cn / (4.0 * F * sin(phi) * sin(phi));
            yv = sigma * ct / (4.0 * F * sin(phi) * cos(phi));
            an = x / (1.0 - x);
            apn = yv / (1.0 + yv);
            W2 = va * va + vt * vt;
            if (fabs(an - a) < 1e-12 && fabs(apn - ap) < 1e-12) break;
            a += 0.3 * (an - a);
            ap += 0.3 * (apn - ap);
        }
        *thrust += 0.5 * kRho * W2 * kLBlades * kLChord * cn * seg;
        *torque += 0.5 * kRho * W2 * kLBlades * kLChord * ct * r * seg;
    }
}

static void test_line_bemt(void) {
    foilcfd_config cfg;
    foilcfd_sim* sim = NULL;
    foilcfd_actuator_line l;
    foilcfd_polar pol;
    double sections[3 * LROWS];
    double tB = 0.0, qB = 0.0, tL = 0.0, qL = 0.0, pL = 0.0;
    int32_t body = -1;
    int i;
    printf("Actuator line vs BEMT (3 blades, tip speed ratio 6)\n");
    bemt(&tB, &qB);
    foilcfd_config_defaults(&cfg);
    cfg.nx = LNX; cfg.ny = LNY; cfg.nz = LNZ;
    cfg.cell_size_m = kDx;
    cfg.inflow_ms[0] = kLV;
    cfg.air_density_kgm3 = kRho;
    cfg.kinematic_viscosity_m2s = kNu;
    CALL(NULL, foilcfd_create(&cfg, &sim));
    for (i = 0; i < LROWS; ++i) {
        const double r = kLHub + (kLR - kLHub) * i / (LROWS - 1);
        sections[3 * i] = r;
        sections[3 * i + 1] = kLChord;
        sections[3 * i + 2] = line_twist_deg(r);
    }
    line_polar(&pol);
    memset(&l, 0, sizeof l);
    l.struct_size = sizeof l;
    l.axis[0] = -1.0; /* thrust upstream, the air pushed downstream */
    l.point_m[0] = 0.56; l.point_m[1] = 0.56; l.point_m[2] = 0.56;
    l.omega_rads = kLOmega;
    l.blades = kLBlades;
    l.sections = sections;
    l.section_rows = LROWS;
    l.polars = &pol;
    l.polar_count = 1;
    l.epsilon_cells = 0.0; /* 2 */
    l.tip_correction = 0;  /* the resolved wake carries the tip loss */
    l.update_every = 0;    /* every step */
    l.points_per_blade = LPOINTS;
    CALL(sim, foilcfd_add_actuator_line(sim, &l, &body));
    CALL(sim, foilcfd_step(sim, LSETTLE));
    for (i = 0; i < LSAMPLES; ++i) {
        foilcfd_rotor_loads r;
        CALL(sim, foilcfd_step(sim, LEVERY));
        CALL(sim, foilcfd_get_rotor_loads(sim, body, &r));
        tL += r.thrust_n / LSAMPLES;
        qL += -r.torque_nm / LSAMPLES; /* the torque the shaft supplies */
        pL += r.shaft_power_w / LSAMPLES;
    }
    printf("    line: thrust %.4f N, torque %.5f N m, power %.3f W; BEMT: thrust %.4f N, torque %.5f N m,"
           " power %.3f W\n",
           tL, qL, pL, tB, qB, qB * kLOmega);
    expect(isfinite(tL) && tL > 0.0 && fabs(tL / tB - 1.0) < 0.20, "thrust within 20% of BEMT");
    expect(isfinite(qL) && qL > 0.0 && fabs(qL / qB - 1.0) < 0.25, "torque within 25% of BEMT");
    expect(isfinite(pL) && fabs(pL - qL * kLOmega) < 1e-6 + 1e-6 * fabs(pL), "power is torque times omega");
done:
    foilcfd_destroy(sim);
}

/* ------------------------------------------------------------------------ */
/* 3. Zero cost: an idle rotor model changes no bit                          */
/* ------------------------------------------------------------------------ */
/* A cube in a channel, 600 steps. mode 0: no model; 1: an actuator disk
   with an all-zero table upstream (small enough not to move the reference
   length, unloaded so it leaves the reference speed alone); 2: the same disk
   loaded. */
static int fp_run(int mode, uint64_t* fp) {
    foilcfd_config cfg;
    foilcfd_sim* sim = NULL;
    Stl stl;
    foilcfd_transform tr;
    int32_t body = -1;
    int ok = 0;
    stl.data = NULL;
    foilcfd_config_defaults(&cfg);
    cfg.nx = 64; cfg.ny = 32; cfg.nz = 32;
    cfg.cell_size_m = kDx;
    cfg.inflow_ms[0] = 5.0;
    CALL(NULL, foilcfd_create(&cfg, &sim));
    stl_init(&stl, 12);
    {
        const double c[3] = {0.0, 0.0, 0.0}, h[3] = {0.5, 0.5, 0.5};
        stl_box(&stl, c, h);
    }
    memset(&tr, 0, sizeof tr);
    tr.scale = 0.08;
    tr.rotation_axis[1] = 1.0;
    tr.translation_m[0] = 0.25; tr.translation_m[1] = 0.16; tr.translation_m[2] = 0.16;
    CALL(sim, foilcfd_add_stl_memory(sim, stl.data, stl.size, &tr, &body));
    if (mode > 0) {
        foilcfd_actuator_disk d;
        double radial[6] = {0.0, 0.0, 0.0, 0.03, 0.0, 0.0};
        if (mode == 2) { radial[4] = 4.0; radial[5] = 0.02; }
        memset(&d, 0, sizeof d);
        d.struct_size = sizeof d;
        d.axis[0] = -1.0;
        d.point_m[0] = 0.105; d.point_m[1] = 0.16; d.point_m[2] = 0.16;
        d.omega_rads = 100.0;
        d.tip_radius_m = 0.03;
        d.radial = radial;
        d.radial_rows = 2;
        CALL(sim, foilcfd_add_actuator_disk(sim, &d, NULL));
    }
    CALL(sim, foilcfd_step(sim, 600));
    CALL(sim, foilcfd_state_fingerprint(sim, fp));
    ok = 1;
done:
    foilcfd_destroy(sim);
    stl_free(&stl);
    return ok;
}

static void test_zero_cost(void) {
    uint64_t a = 0, b = 0, c = 0, d = 0;
    int okA, okB, okC, okD;
    printf("Zero cost (population fingerprints)\n");
    okA = fp_run(0, &a);
    okB = fp_run(0, &b);
    okC = fp_run(1, &c);
    okD = fp_run(2, &d);
    printf("    no model %016llx, again %016llx, idle disk %016llx, loaded disk %016llx\n", (unsigned long long)a,
           (unsigned long long)b, (unsigned long long)c, (unsigned long long)d);
    expect(okA && okB && a == b, "the same run twice gives the same fingerprint (deterministic)");
    expect(okA && okC && a == c, "an idle actuator disk leaves every population bit unchanged");
    expect(okA && okD && a != d, "a loaded actuator disk changes the fingerprint");
}

/* ------------------------------------------------------------------------ */
/* 4. Ducted vs open disk                                                    */
/* ------------------------------------------------------------------------ */
static void test_ducted(const DiskResult* open) {
    DiskResult duct;
    const double ri = kDiskR + 0.5 * kDx; /* half a cell of tip clearance */
    const double sigma = (ri / kDiskR) * (ri / kDiskR);
    double tO, tD, pO, pD, mRatio, tRatio;
    printf("Ducted vs open disk (sigma %.3f)\n", sigma);
    if (!open->ok) {
        expect(0, "the open disk ran (test 1)");
        return;
    }
    disk_run(1, ri, &duct);
    if (!duct.ok) return;
    /* Induced power: disk thrust times the disk-plane speed. */
    tO = open->thrust;
    pO = open->thrust * open->vDisk;
    tD = duct.thrust + duct.ductThrust;
    pD = duct.thrust * duct.vDisk;
    tRatio = tD / tO;
    mRatio = (pow(tD, 1.5) / pD) / (pow(tO, 1.5) / pO);
    printf("    total thrust ratio %.3f (ideal %.3f), figure-of-merit ratio %.3f (ideal %.3f)\n", tRatio,
           2.0 * sigma, mRatio, sqrt(2.0 * sigma));
    expect(isfinite(tRatio) && tRatio > 1.05 && tRatio <= 1.1 * 2.0 * sigma,
           "the duct adds thrust: total over disk thrust in (1.05, 1.1 x 2 sigma]");
    expect(isfinite(mRatio) && mRatio > 1.05 && mRatio <= 1.1 * sqrt(2.0 * sigma),
           "more static thrust per power: figure-of-merit ratio in (1.05, 1.1 x sqrt(2 sigma)]");
}

int main(void) {
    DiskResult open;
    printf("%s (ABI %u)\n", foilcfd_version_string(), (unsigned)foilcfd_abi_version());
    if (foilcfd_abi_version() != FOILCFD_ABI_VERSION) {
        printf("  [FAIL] the library's ABI does not match the header\n");
        return 1;
    }
    test_disk_momentum(&open);
    test_line_bemt();
    test_zero_cost();
    test_ducted(&open);
    printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
    return g_failures ? 1 : 0;
}
