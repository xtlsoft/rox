/* LZ77 compression and decompression (hash-chain matcher, byte-oriented token stream) over
 * generated text-like data; every round trip is verified. Exercises byte loads/stores, hashing
 * and data-dependent branches. */
#include <string.h>

#include "bench.h"

enum { WINDOW = 1 << 15, HASH_BITS = 14, MIN_MATCH = 4, MAX_MATCH = 258, MAX_CHAIN = 16 };

static uint32_t hash4(const uint8_t *p) {
    uint32_t v = (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 |
                 (uint32_t)p[3] << 24;
    return (v * 2654435761u) >> (32 - HASH_BITS);
}

/* Output: literal run "0 len bytes..." or match "1 len dist(2 bytes)". */
static size_t compress(const uint8_t *in, size_t n, uint8_t *out, int32_t *head, int32_t *prev) {
    for (size_t i = 0; i < (1u << HASH_BITS); i++) {
        head[i] = -1;
    }
    size_t o = 0, i = 0, lit_start = 0;
    while (i < n) {
        size_t best_len = 0, best_dist = 0;
        if (i + MIN_MATCH <= n) {
            uint32_t h = hash4(in + i);
            int32_t cand = head[h];
            int chain = 0;
            while (cand >= 0 && i - (size_t)cand <= WINDOW - 1 && chain++ < MAX_CHAIN) {
                size_t len = 0, limit = n - i < MAX_MATCH ? n - i : MAX_MATCH;
                while (len < limit && in[cand + len] == in[i + len]) {
                    len++;
                }
                if (len > best_len) {
                    best_len = len;
                    best_dist = i - (size_t)cand;
                }
                cand = prev[cand & (WINDOW - 1)];
            }
            prev[i & (WINDOW - 1)] = head[h];
            head[h] = (int32_t)i;
        }
        if (best_len >= MIN_MATCH) {
            while (lit_start < i) {
                size_t run = i - lit_start > 255 ? 255 : i - lit_start;
                out[o++] = 0;
                out[o++] = (uint8_t)run;
                memcpy(out + o, in + lit_start, run);
                o += run;
                lit_start += run;
            }
            out[o++] = 1;
            out[o++] = (uint8_t)(best_len - MIN_MATCH);
            out[o++] = (uint8_t)best_dist;
            out[o++] = (uint8_t)(best_dist >> 8);
            for (size_t k = 1; k < best_len && i + k + MIN_MATCH <= n; k++) {
                uint32_t h = hash4(in + i + k);
                prev[(i + k) & (WINDOW - 1)] = head[h];
                head[h] = (int32_t)(i + k);
            }
            i += best_len;
            lit_start = i;
        } else {
            i++;
        }
    }
    while (lit_start < n) {
        size_t run = n - lit_start > 255 ? 255 : n - lit_start;
        out[o++] = 0;
        out[o++] = (uint8_t)run;
        memcpy(out + o, in + lit_start, run);
        o += run;
        lit_start += run;
    }
    return o;
}

static size_t decompress(const uint8_t *in, size_t n, uint8_t *out) {
    size_t i = 0, o = 0;
    while (i < n) {
        if (in[i] == 0) {
            size_t run = in[i + 1];
            memcpy(out + o, in + i + 2, run);
            o += run;
            i += 2 + run;
        } else {
            size_t len = (size_t)in[i + 1] + MIN_MATCH;
            size_t dist = (size_t)in[i + 2] | (size_t)in[i + 3] << 8;
            for (size_t k = 0; k < len; k++) {
                out[o + k] = out[o - dist + k];
            }
            o += len;
            i += 4;
        }
    }
    return o;
}

int main(int argc, char **argv) {
    long rounds = bench_scale(argc, argv, 96);
    const size_t n = 1 << 18;
    uint8_t *data = malloc(n), *packed = malloc(2 * n + 1024), *back = malloc(n);
    int32_t *head = malloc(sizeof(int32_t) << HASH_BITS), *prev = malloc(sizeof(int32_t) * WINDOW);
    static const char *words[] = {"the ", "quick ", "brown ", "fox ", "jumps ", "over ",
                                  "lazy ", "dog ", "rox ", "emulates ", "aarch64 ", "code ",
                                  "\n", "and ", "then ", "some "};
    bench_rng rng = {0x1234567u};
    uint64_t sum = 0;
    for (long r = 0; r < rounds; r++) {
        size_t fill = 0;
        while (fill < n) {
            uint64_t pick = bench_next(&rng);
            const char *w = words[pick & 15];
            if ((pick >> 8) % 7 == 0) {
                data[fill++] = (uint8_t)('a' + (pick >> 16) % 26);
                continue;
            }
            while (*w && fill < n) {
                data[fill++] = (uint8_t)*w++;
            }
        }
        size_t packed_len = compress(data, n, packed, head, prev);
        size_t back_len = decompress(packed, packed_len, back);
        if (back_len != n || memcmp(back, data, n) != 0) {
            printf("lz77 round trip failed in round %ld\n", r);
            return 1;
        }
        sum = bench_mix(sum, packed_len);
        for (size_t k = 0; k < packed_len; k += 97) {
            sum = bench_mix(sum, packed[k]);
        }
    }
    bench_report("lz77", sum);
    return 0;
}
