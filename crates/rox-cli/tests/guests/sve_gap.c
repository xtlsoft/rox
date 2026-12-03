/* Differential guest for the SVE gap forms (tests/sve_gap.rs).
 *
 * sve_gap.S holds one function per instruction (or short sequence). Each run fills Z0-Z31,
 * P0-P15 and X0-X14 from a seeded generator shaped by the test's profile (integer, FP,
 * gather offsets, vector bases or AdvSIMD memory), calls the function and prints an FNV-1a hash of the
 * resulting registers, NZCV, FPSR and the memory window. The output must be identical under
 * qemu-aarch64 -cpu max and rox at the same vector length.
 *
 * Build: aarch64-linux-gnu-gcc -O1 -static -no-pie -march=armv9-a+sve2 sve_gap.c sve_gap.S
 * Usage: sve_gap [first [count]]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*test_fn)(uint8_t *z, uint8_t *p, uint64_t *x);
extern const uint32_t test_count;
extern const uint8_t test_profile[];
extern const test_fn test_table[];
extern const char *const test_names[];

#define MEM_BYTES 8192
static uint8_t zbuf[32 * 256] __attribute__((aligned(64)));
static uint8_t pbuf[16 * 32] __attribute__((aligned(64)));
static uint64_t xbuf[24];
/* The window gathers and scatters address: below 4 GiB in a static non-PIE image, so the
 * 32-bit vector-base forms can reach it. Offsets stay inside [mem + 1024, mem + 7168). */
static uint8_t mem[MEM_BYTES] __attribute__((aligned(64)));

static uint64_t rng;
static uint64_t next(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
}

static uint64_t hash;
static void mix(const void *data, size_t len) {
    const uint8_t *b = data;
    for (size_t i = 0; i < len; i++) {
        hash ^= b[i];
        hash *= 0x100000001b3ull;
    }
}

static unsigned vl_bytes(void) {
    uint64_t vl;
    __asm__ volatile("rdvl %0, #1" : "=r"(vl));
    return (unsigned)vl;
}

/* A floating-point bit pattern that is usually a modest normal number, sometimes a special. */
static uint64_t fp_bits(unsigned bytes) {
    uint64_t r = next();
    unsigned kind = r & 15;
    if (bytes == 2) {
        uint16_t v = (uint16_t)(0x3000 + ((r >> 8) & 0x1fff)) | (uint16_t)((r >> 30 & 1) << 15);
        if (kind == 0) v = 0;
        if (kind == 1) v = 0x7c00;
        if (kind == 2) v = 0x7e01;
        return v;
    }
    if (bytes == 4) {
        float f = (float)((int32_t)(r >> 20) % 2000) / 16.0f;
        uint32_t v;
        memcpy(&v, &f, 4);
        if (kind == 0) v = 0x80000000u;
        if (kind == 1) v = 0x7f800000u;
        if (kind == 2) v = 0x7fc00001u;
        return v;
    }
    double d = (double)((int64_t)(r >> 20) % 100000) / 64.0;
    uint64_t v;
    memcpy(&v, &d, 8);
    if (kind == 0) v = 0x8000000000000000ull;
    if (kind == 1) v = 0x7ff0000000000000ull;
    if (kind == 2) v = 0x7ff8000000000001ull;
    return v;
}

static void fill(unsigned profile, unsigned vl) {
    for (unsigned r = 0; r < 32; r++) {
        uint8_t *z = zbuf + r * vl;
        for (unsigned i = 0; i < vl; i += 8) {
            uint64_t v = next();
            if (profile == 1) {
                /* Interleave element sizes per register so H, S and D lanes all see numbers. */
                unsigned bytes = (r % 3 == 0) ? 2 : (r % 3 == 1) ? 4 : 8;
                if (r >= 16) bytes = (r % 3 == 0) ? 8 : (r % 3 == 1) ? 2 : 4;
                v = 0;
                for (unsigned k = 0; k < 8; k += bytes) v |= fp_bits(bytes) << (8 * k);
            } else if (profile == 2 || profile == 4) {
                /* Offsets: every 32-bit and 64-bit lane holds a small value; elements are
                 * scaled by at most 8, so mem + 1024 + offset * 8 stays inside the window. */
                uint32_t lo = (uint32_t)(next() % 96), hi = (uint32_t)(next() % 96);
                v = ((uint64_t)hi << 32) | lo;
                if (r == 20 || r == 21 || r == 22) v = lo; /* 64-bit lanes small too */
            } else if (profile == 3) {
                uintptr_t base = (uintptr_t)mem + 1024 + (next() % 4096);
                if (r == 23) {
                    /* 32-bit lanes: two addresses per 64-bit word. */
                    uint32_t a = (uint32_t)((uintptr_t)mem + 1024 + (next() % 4096));
                    uint32_t b = (uint32_t)((uintptr_t)mem + 1024 + (next() % 4096));
                    v = ((uint64_t)b << 32) | a;
                } else {
                    v = base;
                }
            }
            memcpy(z + i, &v, 8);
        }
    }
    for (unsigned r = 0; r < 16; r++) {
        uint8_t *p = pbuf + r * (vl / 8);
        for (unsigned i = 0; i < vl / 8; i++) p[i] = (uint8_t)next();
        if (r == 7 && (next() & 3) == 0) memset(p, 0, vl / 8);
    }
    for (unsigned i = 0; i < 15; i++) xbuf[i] = next();
    xbuf[3] = next() % 64;                    /* LD1RQ scalar index */
    xbuf[4] = (next() & 1) ? xbuf[4] : (uint64_t)(int64_t)(int32_t)xbuf[4];
    xbuf[8] = (uint64_t)(uintptr_t)(mem + 1024);
    xbuf[9] = next() % 64;                    /* LD2/LD3/LD4/LDNT1 scalar index */
    xbuf[10] = next() % 64;
    for (unsigned i = 0; i < MEM_BYTES; i++) mem[i] = (uint8_t)next();
}

int main(int argc, char **argv) {
    unsigned first = argc > 1 ? (unsigned)atoi(argv[1]) : 0;
    unsigned count = argc > 2 ? (unsigned)atoi(argv[2]) : test_count;
    unsigned vl = vl_bytes();
    printf("vl %u tests %u\n", vl, test_count);
    for (unsigned t = first; t < first + count && t < test_count; t++) {
        hash = 0xcbf29ce484222325ull;
        for (unsigned iter = 0; iter < 8; iter++) {
            rng = 0x9e3779b97f4a7c15ull ^ ((uint64_t)t << 20) ^ iter;
            fill(test_profile[t], vl);
            test_table[t](zbuf, pbuf, xbuf);
            /* AdvSIMD tests (profile 4) hash only the V view: a V write zeroes the Z bits above
             * 128 architecturally, which qemu does not model for the lane loads. */
            if (test_profile[t] == 4) {
                for (unsigned r = 0; r < 32; r++) mix(zbuf + r * vl, 16);
            } else {
                mix(zbuf, 32 * vl);
            }
            mix(pbuf, 16 * (vl / 8));
            mix(xbuf, 17 * 8);
            mix(mem, MEM_BYTES);
        }
        printf("%u %016llx %s\n", t, (unsigned long long)hash, test_names[t]);
    }
    return 0;
}
