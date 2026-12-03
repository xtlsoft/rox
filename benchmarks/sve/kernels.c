/* SVE workload: auto-vectorised loops the way a compiler emits them (WHILELO-governed LD1/ST1,
 * predicated integer and FP arithmetic, widening byte loads, compares into predicates, an
 * integer reduction). Built with -O3 -march=armv8-a+sve for the guest and -O3 -march=native
 * (AVX2) for the native baseline; the FP kernels use only +, - and * with -ffp-contract=off,
 * so both builds print the same checksum. The argument is the number of rounds. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define N 4099
static float fa[N], fb[N], fc[N];
static double da[N], db[N];
static int32_t ia[N], ib[N], ic[N];
static uint8_t ua[N], ub[N];
static uint64_t mix(uint64_t h, uint64_t v) { h ^= v; h *= 0x100000001b3ull; return h ^ (h >> 29); }
__attribute__((noinline)) void saxpy(float *restrict y, const float *restrict x, float a, int n) { for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i]; }
__attribute__((noinline)) void vadd_i(int32_t *restrict c, const int32_t *restrict a, const int32_t *restrict b, int n) { for (int i = 0; i < n; i++) c[i] = a[i] + 3 * b[i] - (a[i] >> 2); }
__attribute__((noinline)) int64_t isum(const int32_t *a, int n) { int64_t s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }
__attribute__((noinline)) void clampi(int32_t *restrict c, int n) { for (int i = 0; i < n; i++) c[i] = c[i] > 1000 ? 1000 : (c[i] < -1000 ? -1000 : c[i]); }
__attribute__((noinline)) void blend(uint8_t *restrict d, const uint8_t *restrict s, int n) { for (int i = 0; i < n; i++) d[i] = (uint8_t)((d[i] * 3 + s[i]) >> 2); }
__attribute__((noinline)) void dscale(double *restrict d, const double *restrict s, int n) { for (int i = 0; i < n; i++) d[i] = d[i] * 0.5 + s[i] * 0.25; }
__attribute__((noinline)) void condset(int32_t *restrict c, const int32_t *restrict a, int n) { for (int i = 0; i < n; i++) if (a[i] & 1) c[i] = a[i] ^ c[i]; }
int main(int argc, char **argv) {
    int rounds = argc > 1 ? atoi(argv[1]) : 2000;
    uint64_t r = 12345;
    for (int i = 0; i < N; i++) {
        r = r * 6364136223846793005ull + 1442695040888963407ull;
        fa[i] = (float)((r >> 40) % 1000) / 64.0f; fb[i] = (float)((r >> 20) % 1000) / 128.0f;
        da[i] = (double)((r >> 33) % 777) / 32.0; db[i] = (double)((r >> 13) % 555) / 16.0;
        ia[i] = (int32_t)(r >> 32); ib[i] = (int32_t)(r >> 7) % 4096; ic[i] = 0;
        ua[i] = (uint8_t)(r >> 50); ub[i] = (uint8_t)(r >> 24);
    }
    uint64_t h = 0;
    for (int k = 0; k < rounds; k++) {
        saxpy(fa, fb, 0.999f, N - (k & 7));
        vadd_i(ic, ia, ib, N - (k & 3));
        clampi(ic, N);
        h = mix(h, (uint64_t)isum(ic, N - (k & 5)));
        blend(ua, ub, N - (k & 15));
        dscale(da, db, N);
        condset(ib, ia, N);
        ia[k % N] ^= ib[(k * 7) % N];
    }
    uint32_t bits; double d = 0; float f = 0;
    for (int i = 0; i < N; i++) { f += fa[i]; d += da[i]; h = mix(h, ua[i]); h = mix(h, (uint64_t)(uint32_t)ib[i]); }
    memcpy(&bits, &f, 4); h = mix(h, bits); uint64_t db64; memcpy(&db64, &d, 8); h = mix(h, db64);
    printf("sve checksum %016llx\n", (unsigned long long)h);
    return 0;
}
