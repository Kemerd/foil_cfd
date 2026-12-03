// FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
/*
 * test_bitident.c - cross-build bit-identity check of the headless library
 * (GPU). Proves that a change which adds an optional feature (the rotor
 * models of ABI 3) leaves a run without that feature bit for bit the same.
 *
 *   test_bitident record  <file> [bounce-back]   run the case, write the field hash
 *   test_bitident compare <file> [bounce-back]   run the case, compare with the hash
 *
 * It calls only functions that ABI 2 already had (create, add_stl_memory,
 * set_ground, step, read_field), so the same executable runs against an
 * older foilcfd library placed beside it: record with one build's library,
 * swap the library file, compare with the other's. The case: a cube over a
 * moving ground in a channel, 800 steps, wall model on (the default), or
 * off with "bounce-back" (foilcfd_config::wall_treatment, ABI 2): a change
 * to the wall model alone must leave that run bit for bit the same. The
 * hash is FNV-1a 64 over the bit patterns of the whole velocity and
 * pressure fields and of the solid mask, read back after the last step.
 *
 * Exit code 0 = recorded, or the hashes match; 1 = they differ or the run
 * failed; 2 = usage.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "foilcfd/foilcfd.h"

enum { NX = 96, NY = 32, NZ = 32, STEPS = 800 };

/* FNV-1a 64 over n bytes. */
static uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
    const unsigned char* p = (const unsigned char*)data;
    size_t i;
    for (i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

/* Binary STL of an axis-aligned unit box centred at the origin. */
static void unit_box(unsigned char* out /* 84 + 12 * 50 bytes */) {
    static const int f[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1},
                                {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
    float v[8][3];
    uint32_t count = 12;
    int i, k, t = 0;
    memset(out, 0, 84 + 12 * 50);
    for (i = 0; i < 8; ++i)
        for (k = 0; k < 3; ++k) v[i][k] = ((i >> k) & 1) ? 0.5f : -0.5f;
    memcpy(out + 80, &count, 4);
    for (i = 0; i < 6; ++i) {
        const int tri[2][3] = {{f[i][0], f[i][1], f[i][2]}, {f[i][0], f[i][2], f[i][3]}};
        int j;
        for (j = 0; j < 2; ++j, ++t) {
            float rec[12] = {0};
            for (k = 0; k < 3; ++k) memcpy(rec + 3 + 3 * k, v[tri[j][k]], 3 * sizeof(float));
            memcpy(out + 84 + 50 * t, rec, sizeof rec);
        }
    }
}

/* Run the case and hash the fields; 0 on failure. walls is a
   foilcfd_wall_treatment value. */
static int run_hash(uint64_t* hash, int32_t walls) {
    foilcfd_config cfg;
    foilcfd_sim* sim = NULL;
    foilcfd_transform tr;
    unsigned char stl[84 + 12 * 50];
    const double ground[3] = {8.0, 0.0, 0.0};
    const int32_t box[6] = {0, 0, 0, NX, NY, NZ};
    const size_t cells = (size_t)NX * NY * NZ;
    float* buf = (float*)malloc(sizeof(float) * 3 * cells);
    uint64_t h = 0xcbf29ce484222325ULL;
    int ok = 0;
    if (!buf) return 0;
    foilcfd_config_defaults(&cfg);
    cfg.nx = NX; cfg.ny = NY; cfg.nz = NZ;
    cfg.cell_size_m = 0.01;
    cfg.inflow_ms[0] = 8.0;
    cfg.wall_treatment = walls;
    if (foilcfd_create(&cfg, &sim) != FOILCFD_OK) goto done;
    unit_box(stl);
    memset(&tr, 0, sizeof tr);
    tr.scale = 0.08;
    tr.rotation_axis[1] = 1.0;
    tr.translation_m[0] = 0.3; tr.translation_m[1] = 0.08; tr.translation_m[2] = 0.16;
    if (foilcfd_add_stl_memory(sim, stl, sizeof stl, &tr, NULL) != FOILCFD_OK) goto done;
    if (foilcfd_set_ground(sim, 1, ground) != FOILCFD_OK) goto done;
    if (foilcfd_step(sim, STEPS) != FOILCFD_OK) goto done;
    /* Velocity, pressure, solid mask: every float's bits. */
    if (foilcfd_read_field(sim, FOILCFD_FIELD_VELOCITY, box, buf, 3 * cells) != FOILCFD_OK) goto done;
    h = fnv1a(h, buf, sizeof(float) * 3 * cells);
    if (foilcfd_read_field(sim, FOILCFD_FIELD_PRESSURE, box, buf, cells) != FOILCFD_OK) goto done;
    h = fnv1a(h, buf, sizeof(float) * cells);
    if (foilcfd_read_field(sim, FOILCFD_FIELD_SOLID, box, buf, cells) != FOILCFD_OK) goto done;
    h = fnv1a(h, buf, sizeof(float) * cells);
    *hash = h;
    ok = 1;
done:
    if (!ok) printf("the run failed: %s\n", foilcfd_last_error(sim));
    foilcfd_destroy(sim);
    free(buf);
    return ok;
}

int main(int argc, char** argv) {
    uint64_t h = 0;
    FILE* f;
    int32_t walls = FOILCFD_WALLS_MODELLED;
    if (argc < 3 || argc > 4 || (strcmp(argv[1], "record") != 0 && strcmp(argv[1], "compare") != 0)
        || (argc == 4 && strcmp(argv[3], "bounce-back") != 0)) {
        fprintf(stderr, "usage: test_bitident record|compare <file> [bounce-back]\n");
        return 2;
    }
    if (argc == 4) walls = FOILCFD_WALLS_BOUNCE_BACK;
    printf("%s, ABI %u, %s\n", foilcfd_version_string(), (unsigned)foilcfd_abi_version(),
           walls == FOILCFD_WALLS_BOUNCE_BACK ? "bounce-back walls" : "wall model");
    if (!run_hash(&h, walls)) return 1;
    printf("field hash %016llx\n", (unsigned long long)h);
    if (strcmp(argv[1], "record") == 0) {
        f = fopen(argv[2], "wb");
        if (!f || fprintf(f, "%016llx\n", (unsigned long long)h) < 0) {
            fprintf(stderr, "cannot write %s\n", argv[2]);
            if (f) fclose(f);
            return 1;
        }
        fclose(f);
        printf("recorded\n");
        return 0;
    }
    {
        unsigned long long want = 0;
        f = fopen(argv[2], "rb");
        if (!f || fscanf(f, "%llx", &want) != 1) {
            fprintf(stderr, "cannot read %s\n", argv[2]);
            if (f) fclose(f);
            return 1;
        }
        fclose(f);
        printf("%s (recorded %016llx)\n", want == (unsigned long long)h ? "MATCH" : "DIFFERENT", want);
        return want == (unsigned long long)h ? 0 : 1;
    }
}
