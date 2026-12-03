/* String processing: tokenising generated text with libc strlen/strchr/memcmp/memcpy plus
 * hand-written byte loops (word counting, a case-insensitive compare, hashing tokens into an
 * open-addressing table). */
#include <string.h>

#include "bench.h"

enum { TABLE = 1 << 12 };

static uint32_t token_hash(const uint8_t *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h = (h ^ s[i]) * 16777619u;
    }
    return h;
}

static int casecmp(const uint8_t *a, const uint8_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint8_t x = a[i] >= 'A' && a[i] <= 'Z' ? a[i] + 32 : a[i];
        uint8_t y = b[i] >= 'A' && b[i] <= 'Z' ? b[i] + 32 : b[i];
        if (x != y) {
            return x < y ? -1 : 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    long rounds = bench_scale(argc, argv, 220);
    const size_t n = 1 << 18;
    char *text = malloc(n + 1);
    uint8_t (*keys)[16] = malloc(TABLE * 16);
    uint32_t *lens = malloc(TABLE * sizeof(uint32_t)), *counts = malloc(TABLE * sizeof(uint32_t));
    static const char *vocab[] = {"Alpha", "beta", "GAMMA", "delta", "epsilon", "zeta", "eta",
                                  "Theta", "iota", "kappa", "lambda", "mu", "nu", "xi",
                                  "omicron", "pi", "rho", "sigma", "tau", "upsilon"};
    bench_rng rng = {2024};
    uint64_t sum = 0;
    for (long r = 0; r < rounds; r++) {
        size_t fill = 0;
        while (fill + 16 < n) {
            uint64_t pick = bench_next(&rng);
            const char *w = vocab[pick % 20];
            size_t len = strlen(w);
            memcpy(text + fill, w, len);
            fill += len;
            text[fill++] = (pick >> 20) % 9 == 0 ? ',' : ' ';
            if ((pick >> 32) % 13 == 0) {
                text[fill++] = (char)('0' + (pick >> 40) % 10);
                text[fill++] = ' ';
            }
        }
        text[fill] = '\0';
        memset(lens, 0, TABLE * sizeof(uint32_t));
        memset(counts, 0, TABLE * sizeof(uint32_t));
        uint64_t words = 0, commas = 0, digits = 0, alpha_hits = 0;
        const char *p = text;
        while (*p) {
            const char *space = strchr(p, ' ');
            size_t len = space ? (size_t)(space - p) : strlen(p);
            if (len && p[len - 1] == ',') {
                commas++;
                len--;
            }
            if (len) {
                const uint8_t *tok = (const uint8_t *)p;
                words++;
                if (tok[0] >= '0' && tok[0] <= '9') {
                    digits++;
                }
                if (len == 5 && casecmp(tok, (const uint8_t *)"ALPHA", 5) == 0) {
                    alpha_hits++;
                }
                size_t clipped = len < 16 ? len : 16;
                uint32_t slot = token_hash(tok, clipped) & (TABLE - 1);
                while (lens[slot] &&
                       (lens[slot] != clipped || memcmp(keys[slot], tok, clipped) != 0)) {
                    slot = (slot + 1) & (TABLE - 1);
                }
                if (!lens[slot]) {
                    memcpy(keys[slot], tok, clipped);
                    lens[slot] = (uint32_t)clipped;
                }
                counts[slot]++;
            }
            if (!space) {
                break;
            }
            p = space + 1;
        }
        sum = bench_mix(sum, words);
        sum = bench_mix(sum, commas);
        sum = bench_mix(sum, digits);
        sum = bench_mix(sum, alpha_hits);
        for (uint32_t i = 0; i < TABLE; i++) {
            if (lens[i]) {
                sum = bench_mix(sum, (uint64_t)counts[i] << 8 | lens[i]);
            }
        }
    }
    bench_report("strings", sum);
    return 0;
}
