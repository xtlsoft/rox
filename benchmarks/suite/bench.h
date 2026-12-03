/* Shared helpers for the rox "% of native" suite.
 *
 * Every workload is plain ISO C plus static glibc, compiled from the same source for the host
 * (x86-64) and for the guest (aarch64), so the printed checksum must be bit-identical on every
 * engine. Rules that keep it so: only fixed-width integer types for anything checksummed, no
 * plain `char` arithmetic (its signedness differs between the two ABIs), no pointer values in a
 * checksum, total orders in every comparator (qsort is not stable), and doubles only with
 * basic IEEE operations under -ffp-contract=off (no libm). */
#ifndef ROX_SUITE_BENCH_H
#define ROX_SUITE_BENCH_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* The workload's scale: argv[1] when given (the harness passes smaller values for a short run),
 * otherwise the default that runs for roughly half a second natively. */
static inline long bench_scale(int argc, char **argv, long fallback) {
    if (argc > 1) {
        long value = strtol(argv[1], NULL, 10);
        if (value > 0) {
            return value;
        }
    }
    return fallback;
}

/* xorshift64*: a small deterministic generator. */
typedef struct {
    uint64_t state;
} bench_rng;

static inline uint64_t bench_next(bench_rng *rng) {
    uint64_t x = rng->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng->state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* FNV-1a style mixing of a 64-bit word into a running checksum. */
static inline uint64_t bench_mix(uint64_t sum, uint64_t value) {
    sum ^= value;
    sum *= 0x100000001B3ULL;
    return sum ^ (sum >> 29);
}

static inline void bench_report(const char *name, uint64_t checksum) {
    printf("%s checksum: %016llx\n", name, (unsigned long long)checksum);
}

#endif
