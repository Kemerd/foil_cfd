/*
 * test_capi.c - plain-C test of the foilcfd shared library (foilcfd.h).
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 * Written in C on purpose: it proves the header is valid C and the ABI is
 * reachable without C++. Four checks, all on a real GPU:
 *
 *   1. ABI and errors: version match; a refused config yields a status and a
 *      non-empty sentence, and NULL handles are refused, not dereferenced.
 *   2. Cube in a channel: drag must be finite, positive and stable (the mean
 *      of the last third within 10% of the middle third; the scatter of the
 *      last third under 10%), side force small next to drag, and the drag
 *      coefficient inside a broad physical band. Field reads are checked
 *      against the inflow upstream and the solid mask.
 *   3. Moving ground: with the floor at rest its friction drags it
 *      downstream; running at the inflow speed it carries almost none.
 *   4. Rotor: a two-blade pitched paddle spun each way in still air must
 *      produce a torque that opposes the spin and a thrust along its axis,
 *      both reversing with the spin (the moving-body path end to end).
 *   5. Real air (nu 1.5e-5) at millimetre cells, tau at its 0.5005 floor,
 *      with the wall model: a floor running with the flow carries under a
 *      fifth of the friction of the same floor at rest, the floor at rest
 *      carries flat-plate friction (between half the laminar Blasius value
 *      and twice the turbulent 1/7-power value at its length), and a cube
 *      at Re 80000 has a drag coefficient in the band of a bluff cube.
 *   6. Wall model on and off: reported, and a bad value refused.
 *   7. Surface forces: per-triangle forces sum to the body's force, the
 *      front face is pushed downstream, triangles come back placed.
 *   8. Motion: inflow and ground speeds changed after the build follow
 *      through, and speeds past what the build allows are refused.
 *
 * The geometry is generated here as binary STL in memory (exercising
 * foilcfd_add_stl_memory); no files are needed. Exit code 0 = pass.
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

/* ------------------------------------------------------------------------ */
/* Binary STL builder: oriented boxes, 12 triangles each.                    */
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
    if (!s->data || s->tris >= s->cap) return;
    unsigned char* p = s->data + 84 + 50u * (size_t)s->tris;
    float rec[12] = {0, 0, 0, a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]};
    memcpy(p, rec, sizeof rec); /* normal left zero: the voxelizer ignores it */
    ++s->tris;
    memcpy(s->data + 80, &s->tris, 4);
}

/* Box with centre c, unit axes e0/e1/e2 and half extents h. */
static void stl_box(Stl* s, const double c[3], const double e[3][3], const double h[3]) {
    float v[8][3];
    int i, k;
    for (i = 0; i < 8; ++i) {
        const double sx = (i & 1) ? 1.0 : -1.0, sy = (i & 2) ? 1.0 : -1.0, sz = (i & 4) ? 1.0 : -1.0;
        for (k = 0; k < 3; ++k)
            v[i][k] = (float)(c[k] + sx * h[0] * e[0][k] + sy * h[1] * e[1][k] + sz * h[2] * e[2][k]);
    }
    /* Six faces as quads (corner bit patterns), two triangles each. */
    {
        static const int f[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1},
                                    {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
        for (i = 0; i < 6; ++i) {
            stl_tri(s, v[f[i][0]], v[f[i][1]], v[f[i][2]]);
            stl_tri(s, v[f[i][0]], v[f[i][2]], v[f[i][3]]);
        }
    }
}

static void stl_free(Stl* s) { free(s->data); s->data = NULL; }

/* Mean and relative standard deviation of x[a..b). */
static void stats(const double* x, int a, int b, double* mean, double* relStd) {
    double m = 0.0, v = 0.0;
    int i;
    for (i = a; i < b; ++i) m += x[i];
    m /= (double)(b - a);
    for (i = a; i < b; ++i) v += (x[i] - m) * (x[i] - m);
    v /= (double)(b - a);
    *mean = m;
    *relStd = (m != 0.0) ? sqrt(v) / fabs(m) : 1e30;
}

/* ------------------------------------------------------------------------ */
/* 1. ABI and error paths                                                    */
/* ------------------------------------------------------------------------ */
static void test_abi(void) {
    foilcfd_config cfg;
    foilcfd_sim* sim = NULL;
    foilcfd_status st;
    printf("ABI and errors\n");
    expect(foilcfd_abi_version() == FOILCFD_ABI_VERSION, "library ABI matches the header");
    /* The build stamp: one JSON object with the schema key first, the ABI
       number of this header, and a commit, a CUDA version and architectures
       (their values are the build's; only the keys are held here). */
    {
        const char* info = foilcfd_build_info();
        char abiKey[32];
        snprintf(abiKey, sizeof abiKey, "\"abi\":%u,", (unsigned)FOILCFD_ABI_VERSION);
        expect(info != NULL && strncmp(info, "{\"foilcfd_build\":1,", 19) == 0
                   && info[strlen(info) - 1] == '}',
               "the build stamp is one JSON object, schema 1");
        expect(info != NULL && strstr(info, abiKey) != NULL, "the build stamp names this ABI");
        expect(info != NULL && strstr(info, "\"commit\":\"") != NULL && strstr(info, "\"cuda\":\"") != NULL
                   && strstr(info, "\"cuda_archs\":\"") != NULL,
               "the build stamp carries the commit, the CUDA version and the architectures");
        expect(strstr(foilcfd_version_string(), "commit ") != NULL, "the version names the commit");
        printf("    (%s)\n", info ? info : "(null)");
    }
    foilcfd_config_defaults(&cfg);
    cfg.nx = 2; /* below the 8-cell floor */
    st = foilcfd_create(&cfg, &sim);
    expect(st == FOILCFD_ERR_INVALID_ARGUMENT && sim == NULL, "a 2-cell domain is refused");
    expect(strlen(foilcfd_last_error(NULL)) > 0, "the refusal carries a sentence");
    printf("    (%s)\n", foilcfd_last_error(NULL));
    expect(foilcfd_step(NULL, 1) == FOILCFD_ERR_INVALID_ARGUMENT, "NULL sim is refused");
    foilcfd_destroy(NULL); /* must be a no-op */
    cfg.nx = 64;
    cfg.struct_size = 4; /* layout mismatch */
    expect(foilcfd_create(&cfg, &sim) == FOILCFD_ERR_INVALID_ARGUMENT, "a wrong struct_size is refused");
}

/* ------------------------------------------------------------------------ */
/* 2. Cube in a channel                                                      */
/* ------------------------------------------------------------------------ */
static void test_cube(void) {
    enum { NX = 128, NY = 48, NZ = 48, SAMPLES = 36, EVERY = 250 };
    const double dx = 0.01, U = 10.0, side = 0.12, rho = 1.225;
    foilcfd_config cfg;
    foilcfd_sim* sim = NULL;
    Stl stl;
    foilcfd_transform tr;
    foilcfd_info info;
    foilcfd_loads l;
    double fx[SAMPLES], fy[SAMPLES], fz[SAMPLES];
    int32_t body = -1;
    int i;
    float* vel = NULL;
    float* solid = NULL;
    printf("Cube in a channel\n");

    foilcfd_config_defaults(&cfg);
    cfg.nx = NX; cfg.ny = NY; cfg.nz = NZ;
    cfg.cell_size_m = dx;
    cfg.inflow_ms[0] = U;
    /* Re = U*side/nu = 60: a steady wake, and tau about 0.55, so the wall is
       resolved by the bounce-back itself (near tau 0.5 the method is an LES
       whose near-wall loads need the app's wall model; see foilcfd.h). */
    cfg.kinematic_viscosity_m2s = 2.0e-2;

    /* Unit cube at the origin, placed by the transform: scale to 0.12 m and
       move it 0.40 m downstream, centred across the channel. */
    stl_init(&stl, 12);
    {
        const double c[3] = {0, 0, 0}, h[3] = {0.5, 0.5, 0.5};
        const double e[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        stl_box(&stl, c, e, h);
    }
    memset(&tr, 0, sizeof tr);
    tr.scale = side;
    tr.rotation_axis[1] = 1.0;
    tr.translation_m[0] = 0.40;
    tr.translation_m[1] = 0.5 * NY * dx;
    tr.translation_m[2] = 0.5 * NZ * dx;

    CALL(NULL, foilcfd_create(&cfg, &sim));
    CALL(sim, foilcfd_add_stl_memory(sim, stl.data, stl.size, &tr, &body));
    expect(body == 0, "first body gets index 0");
    expect(foilcfd_step(sim, -1) == FOILCFD_ERR_INVALID_ARGUMENT, "negative steps are refused");

    for (i = 0; i < SAMPLES; ++i) {
        CALL(sim, foilcfd_step(sim, EVERY));
        CALL(sim, foilcfd_get_loads(sim, body, &l));
        fx[i] = l.force_n[0]; fy[i] = l.force_n[1]; fz[i] = l.force_n[2];
    }
    memset(&info, 0, sizeof info);
    info.struct_size = sizeof info;
    CALL(sim, foilcfd_get_info(sim, &info));
    printf("    dt %.3g s, tau %.4f, Re %.0f, %.0f MLUPS on %s\n", info.time_step_s, info.tau,
           info.reynolds_effective, info.mlups, info.device_name);
    {
        double mMid, sMid, mEnd, sEnd, mY, sY, mZ, sZ, cd;
        const int third = SAMPLES / 3;
        stats(fx, third, 2 * third, &mMid, &sMid);
        stats(fx, 2 * third, SAMPLES, &mEnd, &sEnd);
        stats(fy, 2 * third, SAMPLES, &mY, &sY);
        stats(fz, 2 * third, SAMPLES, &mZ, &sZ);
        cd = mEnd / (0.5 * rho * U * U * side * side);
        printf("    drag %.4f N (middle third %.4f N), scatter %.2f%%, Cd %.3f, side %.4f / %.4f N\n",
               mEnd, mMid, 100.0 * sEnd, cd, mY, mZ);
        expect(isfinite(mEnd) && isfinite(mMid), "drag is finite");
        expect(mEnd > 0.0, "drag is positive (downstream)");
        expect(fabs(mEnd - mMid) < 0.10 * fabs(mEnd), "drag is stable: last third within 10% of the middle third");
        expect(sEnd < 0.10, "drag scatter over the last third under 10%");
        expect(fabs(mY) < 0.25 * mEnd && fabs(mZ) < 0.25 * mEnd, "side forces small next to drag");
        expect(cd > 0.6 && cd < 3.0, "drag coefficient inside the physical band for a blocked cube");
    }

    /* Field reads: an upstream slice runs near the inflow; the mask has the cube. */
    {
        const int32_t slice[6] = {4, 0, 0, 5, NY, NZ};
        const size_t cells = (size_t)NY * NZ;
        double mean = 0.0;
        size_t k, n = 0;
        long solidCells = 0;
        vel = (float*)malloc(cells * 3 * sizeof(float));
        solid = (float*)malloc((size_t)NX * NY * NZ * sizeof(float));
        if (!vel || !solid) { expect(0, "test buffers"); goto done; }
        CALL(sim, foilcfd_read_field(sim, FOILCFD_FIELD_VELOCITY, slice, vel, cells * 3));
        /* Interior of the slice only: the slip walls are marker cells. */
        for (k = 0; k < cells; ++k) {
            const size_t y = k % NY, z = k / NY;
            if (y < 2 || y >= NY - 2 || z < 2 || z >= NZ - 2) continue;
            mean += vel[3 * k];
            ++n;
        }
        mean /= (double)n;
        printf("    upstream mean u %.3f m/s\n", mean);
        expect(fabs(mean - U) < 0.15 * U, "upstream velocity is the inflow within 15%");
        expect(foilcfd_read_field(sim, FOILCFD_FIELD_VELOCITY, slice, vel, 3) == FOILCFD_ERR_INVALID_ARGUMENT,
               "a short buffer is refused");
        CALL(sim, foilcfd_read_field(sim, FOILCFD_FIELD_SOLID, NULL, solid, (size_t)NX * NY * NZ));
        for (k = 0; k < (size_t)NX * NY * NZ; ++k)
            if (solid[k] == 2.0f) ++solidCells; /* 1 + owner byte 1 */
        printf("    cube cells %ld (12^3 = 1728)\n", solidCells);
        expect(solidCells > 1400 && solidCells < 2200, "solid mask holds the 12-cell cube");
    }

    /* Surface forces: the first read arms the body, the next step call
       measures its last two steps, and the triangles' sum is the force. */
    printf("Surface forces (cube)\n");
    {
        float tri[12 * 9];
        double sf[12 * 3], sum[3] = {0, 0, 0}, front = 0.0, err;
        int64_t miss = -1;
        int t, k;
        expect(foilcfd_get_triangles(sim, body, tri, 9) == FOILCFD_ERR_INVALID_ARGUMENT,
               "a short triangle buffer is refused");
        CALL(sim, foilcfd_get_triangles(sim, body, tri, 12 * 9));
        expect(fabs(tri[0] - (0.40 - 0.5 * side)) < 1e-5 && fabs(tri[1] - (0.5 * NY * dx - 0.5 * side)) < 1e-5,
               "triangles come back in the placed pose");
        CALL(sim, foilcfd_get_surface_forces(sim, body, sf, 12 * 3, &miss));
        CALL(sim, foilcfd_step(sim, 50));
        CALL(sim, foilcfd_get_loads(sim, body, &l));
        CALL(sim, foilcfd_get_surface_forces(sim, body, sf, 12 * 3, &miss));
        for (t = 0; t < 12; ++t) {
            for (k = 0; k < 3; ++k) sum[k] += sf[3 * t + k];
            /* the upstream face: all three vertices on its x plane */
            if (tri[9 * t] < 0.40 - 0.4 * side && tri[9 * t + 3] < 0.40 - 0.4 * side
                && tri[9 * t + 6] < 0.40 - 0.4 * side)
                front += sf[3 * t];
        }
        err = sqrt((sum[0] - l.force_n[0]) * (sum[0] - l.force_n[0]) + (sum[1] - l.force_n[1]) * (sum[1] - l.force_n[1])
                   + (sum[2] - l.force_n[2]) * (sum[2] - l.force_n[2]));
        printf("    sum of triangles (%.5f, %.5f, %.5f) N against the body (%.5f, %.5f, %.5f) N, "
               "front face %.5f N, %lld unmapped links\n",
               sum[0], sum[1], sum[2], l.force_n[0], l.force_n[1], l.force_n[2], front, (long long)miss);
        expect(err < 1e-3 * fabs(l.force_n[0]) + 1e-6, "the triangles' forces sum to the body's force");
        expect(miss == 0, "every wall link found a triangle");
        /* At Re 60 friction on the sides and the low base pressure carry
           about half the drag; the front face's share is the rest. */
        expect(front > 0.3 * l.force_n[0], "the front face is pushed downstream with a third of the drag or more");
        expect(foilcfd_get_surface_forces(sim, body, sf, 3, &miss) == FOILCFD_ERR_INVALID_ARGUMENT,
               "a short force buffer is refused");
    }
done:
    free(vel);
    free(solid);
    foilcfd_destroy(sim);
    stl_free(&stl);
}

/* ------------------------------------------------------------------------ */
/* 3. Moving ground: friction at rest vs. running with the flow              */
/* ------------------------------------------------------------------------ */
/* Mean floor drag [N] over 4 samples, 400 steps apart, after a warm-up.
   nu, dx and the wall treatment set the regime; walls_out gets what the
   library reports it ran, cells_out its wall-model cell count. */
static double ground_drag_in(double groundSpeed, double nu, double dx, int warm, int every,
                             int32_t walls, int32_t* walls_out, int32_t* cells_out) {
    foilcfd_config cfg;
    foilcfd_sim* sim = NULL;
    foilcfd_loads l;
    foilcfd_info info;
    double v[3] = {0, 0, 0};
    double sum = 0.0;
    int i;
    foilcfd_config_defaults(&cfg);
    cfg.nx = 96; cfg.ny = 32; cfg.nz = 24;
    cfg.cell_size_m = dx;
    cfg.inflow_ms[0] = 10.0;
    cfg.kinematic_viscosity_m2s = nu;
    cfg.wall_treatment = walls;
    v[0] = groundSpeed;
    CALL(NULL, foilcfd_create(&cfg, &sim));
    CALL(sim, foilcfd_set_ground(sim, 1, v));
    CALL(sim, foilcfd_step(sim, warm));
    for (i = 0; i < 4; ++i) {
        CALL(sim, foilcfd_step(sim, every));
        CALL(sim, foilcfd_get_loads(sim, FOILCFD_BODY_GROUND, &l));
        sum += l.force_n[0];
    }
    memset(&info, 0, sizeof info);
    info.struct_size = sizeof info;
    CALL(sim, foilcfd_get_info(sim, &info));
    if (walls_out) *walls_out = info.wall_treatment;
    if (cells_out) *cells_out = info.wall_model_cells;
    foilcfd_destroy(sim);
    return sum / 4.0;
done:
    foilcfd_destroy(sim);
    return NAN;
}

/* tau about 0.55: a laminar layer the grid resolves. */
static double ground_drag(double groundSpeed) {
    return ground_drag_in(groundSpeed, 2.0e-2, 0.01, 2400, 100, FOILCFD_WALLS_MODELLED, NULL, NULL);
}

static void test_ground(void) {
    double fixedDrag, movingDrag;
    printf("Moving ground\n");
    fixedDrag = ground_drag(0.0);
    movingDrag = ground_drag(10.0);
    printf("    floor drag at rest %.5f N, running with the flow %.5f N\n", fixedDrag, movingDrag);
    expect(isfinite(fixedDrag) && fixedDrag > 0.0, "a floor at rest is dragged downstream");
    expect(isfinite(movingDrag) && fabs(movingDrag) < 0.2 * fabs(fixedDrag),
           "a floor running with the flow carries under a fifth of that");
}

/* ------------------------------------------------------------------------ */
/* 5. Real air at millimetre cells (the RC-car regime)                      */
/* ------------------------------------------------------------------------ */
/* Flat-plate friction [N] on the test floor (96 x 24 cells at 1 mm, 10 m/s,
   nu 1.5e-5, rho 1.225) from the plate-length Reynolds number:
   laminar (Blasius)       Cf = 1.328 / sqrt(Re_L)
   turbulent (1/7 power)   Cf = 0.074 / Re_L^(1/5)
   F = Cf * 1/2 rho U^2 * area. */
static double plate_friction(int turbulent) {
    const double u = 10.0, nu = 1.5e-5, rho = 1.225, len = 0.096, span = 0.024;
    const double re = u * len / nu;
    const double cf = turbulent ? 0.074 / pow(re, 0.2) : 1.328 / sqrt(re);
    return cf * 0.5 * rho * u * u * len * span;
}

static void test_air(void) {
    double fixedDrag, movingDrag, fixedBB, movingBB;
    const double lamF = plate_friction(0), turbF = plate_friction(1);
    int32_t walls = -1, cells = -1;
    printf("Real air, 1 mm cells (nu 1.5e-5, tau at its floor)\n");
    fixedDrag = ground_drag_in(0.0, 1.5e-5, 0.001, 3200, 400, FOILCFD_WALLS_MODELLED, &walls, &cells);
    movingDrag = ground_drag_in(10.0, 1.5e-5, 0.001, 3200, 400, FOILCFD_WALLS_MODELLED, NULL, NULL);
    printf("    wall model: floor drag at rest %.5f N, running with the flow %.5f N (%d wall cells)\n",
           fixedDrag, movingDrag, (int)cells);
    expect(walls == FOILCFD_WALLS_MODELLED && cells > 0, "the wall model ran, on the floor's cells");
    expect(isfinite(fixedDrag) && fixedDrag > 0.0, "real air: a floor at rest is dragged downstream");
    printf("    flat-plate theory: laminar %.5f N, turbulent %.5f N\n", lamF, turbF);
    expect(isfinite(fixedDrag) && fixedDrag >= 0.5 * lamF && fixedDrag <= 2.0 * turbF,
           "real air: the floor at rest carries flat-plate friction (half laminar to twice turbulent)");
    expect(isfinite(movingDrag) && fabs(movingDrag) < 0.2 * fabs(fixedDrag),
           "real air: a floor running with the flow carries under a fifth of that");
    fixedBB = ground_drag_in(0.0, 1.5e-5, 0.001, 3200, 400, FOILCFD_WALLS_BOUNCE_BACK, &walls, &cells);
    movingBB = ground_drag_in(10.0, 1.5e-5, 0.001, 3200, 400, FOILCFD_WALLS_BOUNCE_BACK, NULL, NULL);
    printf("    bounce-back: floor drag at rest %.5f N, running with the flow %.5f N\n", fixedBB, movingBB);
    expect(walls == FOILCFD_WALLS_BOUNCE_BACK && cells == 0, "bounce-back ran when asked, with no wall-model cells");
    expect(isfinite(fixedBB) && fixedBB > 0.0 && isfinite(movingBB) && fabs(movingBB) < 0.2 * fabs(fixedBB),
           "bounce-back keeps the same ordering");
}

/* ------------------------------------------------------------------------ */
/* 6. Wall treatment values                                                  */
/* ------------------------------------------------------------------------ */
static void test_walls(void) {
    foilcfd_config cfg;
    foilcfd_sim* sim = NULL;
    printf("Wall treatment\n");
    foilcfd_config_defaults(&cfg);
    expect(cfg.wall_treatment == FOILCFD_WALLS_MODELLED, "the wall model is the default");
    cfg.nx = 32; cfg.ny = 32; cfg.nz = 32;
    cfg.inflow_ms[0] = 10.0;
    cfg.wall_treatment = 7;
    expect(foilcfd_create(&cfg, &sim) == FOILCFD_ERR_INVALID_ARGUMENT && sim == NULL,
           "an unknown wall treatment is refused");
}

/* ------------------------------------------------------------------------ */
/* 8. Motion after the build: the car-frame speed path                       */
/* ------------------------------------------------------------------------ */
static void test_motion(void) {
    enum { NX = 96, NY = 32, NZ = 24 };
    foilcfd_config cfg;
    foilcfd_sim* sim = NULL;
    foilcfd_loads l;
    double g[3] = {10.0, 0, 0}, up = 0.0, drag = 0.0;
    float* vel = NULL;
    size_t k, n = 0;
    int i;
    printf("Motion after the build (inflow and ground at half speed)\n");
    foilcfd_config_defaults(&cfg);
    cfg.nx = NX; cfg.ny = NY; cfg.nz = NZ;
    cfg.cell_size_m = 0.01;
    cfg.inflow_ms[0] = 10.0;
    cfg.kinematic_viscosity_m2s = 2.0e-2;
    CALL(NULL, foilcfd_create(&cfg, &sim));
    CALL(sim, foilcfd_set_ground(sim, 1, g));
    CALL(sim, foilcfd_step(sim, 0));
    expect(foilcfd_set_inflow_speed(sim, 15.0) == FOILCFD_ERR_INVALID_ARGUMENT,
           "an inflow past the built reference speed is refused");
    expect(foilcfd_set_inflow_speed(sim, -1.0) == FOILCFD_ERR_INVALID_ARGUMENT, "a negative speed is refused");
    g[0] = 0.0; g[1] = 5.0;
    expect(foilcfd_set_ground(sim, 1, g) == FOILCFD_ERR_INVALID_ARGUMENT, "a ground moving vertically is refused");
    expect(foilcfd_set_ground(sim, 0, g) == FOILCFD_ERR_STATE, "the ground cannot be removed after the build");
    g[0] = 5.0; g[1] = 0.0;
    CALL(sim, foilcfd_set_inflow_speed(sim, 5.0));
    CALL(sim, foilcfd_set_ground(sim, 1, g));
    CALL(sim, foilcfd_step(sim, 4000));
    for (i = 0; i < 4; ++i) {
        CALL(sim, foilcfd_step(sim, 100));
        CALL(sim, foilcfd_get_loads(sim, FOILCFD_BODY_GROUND, &l));
        drag += l.force_n[0] / 4.0;
    }
    {
        const int32_t slice[6] = {4, 0, 0, 5, NY, NZ};
        vel = (float*)malloc((size_t)NY * NZ * 3 * sizeof(float));
        if (!vel) { expect(0, "test buffers"); goto done; }
        CALL(sim, foilcfd_read_field(sim, FOILCFD_FIELD_VELOCITY, slice, vel, (size_t)NY * NZ * 3));
        for (k = 0; k < (size_t)NY * NZ; ++k) {
            const size_t y = k % NY, z = k / NY;
            if (y < 4 || y >= NY - 2 || z < 2 || z >= NZ - 2) continue;
            up += vel[3 * k];
            ++n;
        }
        up /= (double)n;
    }
    printf("    upstream u %.3f m/s, floor drag %.5f N\n", up, drag);
    expect(fabs(up - 5.0) < 0.5, "the inflow runs at the new speed (within 10%)");
    expect(isfinite(drag) && fabs(drag) < 0.1, "a floor matched to the new speed carries almost no drag");
done:
    free(vel);
    foilcfd_destroy(sim);
}

/* ------------------------------------------------------------------------ */
/* 4. Rotor                                                                  */
/* ------------------------------------------------------------------------ */

/* One spinning run of the paddle; mean thrust and torque over 10 samples
   taken every 100 steps after 2000 (the 100-step spacing walks the sample
   through every phase of the 6-step re-voxelization cycle). Returns 0 when
   the library refused a call. */
static int rotor_run(double omega, double* thrust, double* torque, long long* revox) {
    enum { N = 64 };
    const double dx = 0.005, pitch = 20.0 * 3.14159265358979323846 / 180.0;
    const double R = 20.0 * dx, r0 = 2.0 * dx, chord = 6.0 * dx, thick = 2.0 * dx;
    foilcfd_config cfg;
    foilcfd_sim* sim = NULL;
    foilcfd_rotor_loads r;
    Stl stl;
    int32_t body = -1;
    int i, ok = 0;
    double centre[3];
    *thrust = 0.0;
    *torque = 0.0;
    *revox = 0;
    centre[0] = 0.5 * N * dx; centre[1] = 0.5 * N * dx; centre[2] = 0.5 * N * dx;

    /* Axis +x. Blade 1 along +y moves toward +z when omega > 0, its chord
       pitched 20 degrees toward +x; blade 2 is blade 1 turned 180 degrees
       about the axis. */
    stl_init(&stl, 24);
    {
        const double h[3] = {0.5 * (R - r0), 0.5 * chord, 0.5 * thick};
        const double e1[3][3] = {{0, 1, 0},
                                 {sin(pitch), 0, cos(pitch)},
                                 {cos(pitch), 0, -sin(pitch)}};
        const double e2[3][3] = {{0, -1, 0},
                                 {sin(pitch), 0, -cos(pitch)},
                                 {cos(pitch), 0, sin(pitch)}};
        double c1[3], c2[3];
        c1[0] = centre[0]; c1[1] = centre[1] + 0.5 * (R + r0); c1[2] = centre[2];
        c2[0] = centre[0]; c2[1] = centre[1] - 0.5 * (R + r0); c2[2] = centre[2];
        stl_box(&stl, c1, e1, h);
        stl_box(&stl, c2, e2, h);
    }
    foilcfd_config_defaults(&cfg);
    cfg.nx = N; cfg.ny = N; cfg.nz = N;
    cfg.cell_size_m = dx;
    cfg.kinematic_viscosity_m2s = 2.0e-2; /* tau about 0.55: the blade walls are resolved */
    CALL(NULL, foilcfd_create(&cfg, &sim));
    CALL(sim, foilcfd_add_stl_memory(sim, stl.data, stl.size, NULL, &body));
    {
        const double axis[3] = {1, 0, 0};
        CALL(sim, foilcfd_set_rotor(sim, body, axis, centre, omega, 0));
    }
    CALL(sim, foilcfd_step(sim, 0));
    if (omega > 0.0) {
        expect(foilcfd_set_rotor_speed(sim, body, 2.0 * omega) == FOILCFD_ERR_INVALID_ARGUMENT,
               "a rotor speed past the built one is refused");
        expect(foilcfd_set_rotor_speed(sim, FOILCFD_BODY_GROUND, omega) == FOILCFD_ERR_INVALID_ARGUMENT,
               "a rotor speed for the ground is refused");
    }
    CALL(sim, foilcfd_set_rotor_speed(sim, body, omega)); /* the built speed is accepted */
    CALL(sim, foilcfd_step(sim, 2000));
    for (i = 0; i < 10; ++i) {
        CALL(sim, foilcfd_step(sim, 100));
        CALL(sim, foilcfd_get_rotor_loads(sim, body, &r));
        *thrust += r.thrust_n / 10.0;
        *torque += r.torque_nm / 10.0;
    }
    *revox = r.revoxelizations;
    printf("    omega %+.0f rad/s: thrust %.5f N, torque %.6f N m, power %.4f W, %.2f rev, "
           "re-voxelized every %d steps (%lld times)\n",
           omega, *thrust, *torque, -*torque * omega, r.angle_rad / (2.0 * 3.14159265358979323846),
           r.revoxelize_every, (long long)r.revoxelizations);
    ok = 1;
done:
    foilcfd_destroy(sim);
    stl_free(&stl);
    return ok;
}

/* The moving-body path end to end: the geometry turning, the wall velocity
   it carries and the loads on it. A paddle spun one way and then the other
   is the same flow mirrored, so its thrust must reverse and its torque must
   oppose the spin both times. The sign of the thrust itself is left out:
   in this closed 64-cell box (a zero-speed inlet face 12 cells behind the
   blades) it follows the pitch for the first fifth of a turn and then
   reverses as the paddle's own recirculation fills the box, so it measures
   the box as much as the blade. */
static void test_rotor(void) {
    const double omega = 200.0; /* tip speed 20 m/s */
    double tPos = 0, qPos = 0, tNeg = 0, qNeg = 0;
    long long revPos = 0, revNeg = 0;
    int okPos, okNeg;
    printf("Rotor (two-blade paddle, still air, both spins)\n");
    okPos = rotor_run(omega, &tPos, &qPos, &revPos);
    okNeg = rotor_run(-omega, &tNeg, &qNeg, &revNeg);
    expect(okPos && okNeg && isfinite(tPos) && isfinite(qPos) && isfinite(tNeg) && isfinite(qNeg),
           "rotor loads are finite");
    expect(qPos * omega < 0.0 && qNeg * -omega < 0.0, "aerodynamic torque opposes the spin both ways");
    expect(fabs(tPos - tNeg) > 0.01, "the paddle makes a thrust along its axis");
    expect(fabs(tPos + tNeg) < 0.15 * fabs(tPos - tNeg),
           "reversing the spin reverses the thrust (within 15%)");
    expect(fabs(qPos + qNeg) < 0.15 * fabs(qPos - qNeg),
           "reversing the spin reverses the torque (within 15%)");
    expect(revPos > 100 && revNeg > 100, "the rotor was re-voxelized as it turned");
}

/* ------------------------------------------------------------------------ */
/* 5b. Cube at Re 80000 in real air                                          */
/* ------------------------------------------------------------------------ */
/* The cube of test 2 in real air (nu 1.5e-5): Re = U side / nu = 80000,
   tau at its floor, the wall model on its faces. A sharp-edged cube in free
   stream has Cd about 1.05 at this Re, set by separation at the front edges,
   so the grid does not have to resolve a boundary layer to get it. The
   channel blocks side^2 / (NY NZ) of the section, 6.25 %, which raises the
   measured value (the solid and wake blockage push the flow past the cube
   faster). Samples run over flow-throughs 3 to 8. */
static void test_cube_air(void) {
    enum { NX = 128, NY = 48, NZ = 48, SAMPLES = 24, EVERY = 400 };
    const double dx = 0.01, U = 10.0, side = 0.12, rho = 1.225;
    foilcfd_config cfg;
    foilcfd_sim* sim = NULL;
    Stl stl;
    foilcfd_transform tr;
    foilcfd_loads l;
    foilcfd_info info;
    double fx[SAMPLES], mean, rel, cd;
    int32_t body = -1;
    int i;
    printf("Cube at Re 80000 (real air, wall model)\n");
    foilcfd_config_defaults(&cfg);
    cfg.nx = NX; cfg.ny = NY; cfg.nz = NZ;
    cfg.cell_size_m = dx;
    cfg.inflow_ms[0] = U;
    cfg.kinematic_viscosity_m2s = 1.5e-5;
    stl_init(&stl, 12);
    {
        const double c[3] = {0, 0, 0}, h[3] = {0.5, 0.5, 0.5};
        const double e[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        stl_box(&stl, c, e, h);
    }
    memset(&tr, 0, sizeof tr);
    tr.scale = side;
    tr.rotation_axis[1] = 1.0;
    tr.translation_m[0] = 0.40;
    tr.translation_m[1] = 0.5 * NY * dx;
    tr.translation_m[2] = 0.5 * NZ * dx;
    CALL(NULL, foilcfd_create(&cfg, &sim));
    CALL(sim, foilcfd_add_stl_memory(sim, stl.data, stl.size, &tr, &body));
    CALL(sim, foilcfd_step(sim, 4000));
    for (i = 0; i < SAMPLES; ++i) {
        CALL(sim, foilcfd_step(sim, EVERY));
        CALL(sim, foilcfd_get_loads(sim, body, &l));
        fx[i] = l.force_n[0];
    }
    memset(&info, 0, sizeof info);
    info.struct_size = sizeof info;
    CALL(sim, foilcfd_get_info(sim, &info));
    stats(fx, 0, SAMPLES, &mean, &rel);
    cd = mean / (0.5 * rho * U * U * side * side);
    printf("    tau %.5f, Re %.0f (target %.0f), drag %.4f N, scatter %.1f%%, Cd %.3f at %.2f%% blockage, "
           "wall y+ mean %.1f\n",
           info.tau, info.reynolds_effective, info.reynolds_target, mean, 100.0 * rel, cd,
           100.0 * side * side / (NY * dx * NZ * dx), info.wall_yplus_mean);
    expect(isfinite(cd) && cd > 0.9 && cd < 1.4,
           "Cd of a sharp cube at 6.25% blockage is in 0.9 .. 1.4 (free stream about 1.05)");
done:
    foilcfd_destroy(sim);
    stl_free(&stl);
}

int main(void) {
    printf("%s\n", foilcfd_version_string());
    test_abi();
    test_cube();
    test_ground();
    test_rotor();
    test_walls();
    test_air();
    test_cube_air();
    test_motion();
    printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
    return g_failures ? 1 : 0;
}
