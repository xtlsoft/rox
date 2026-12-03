/* Dense kernels: integer matrix multiply and a double-precision 2D Jacobi stencil. The doubles
 * use only +, -, * and /, compiled with -ffp-contract=off, so results are bit-identical on
 * x86-64 and AArch64. */
#include <string.h>

#include "bench.h"

int main(int argc, char **argv) {
    long rounds = bench_scale(argc, argv, 90);
    enum { M = 160, G = 256 };
    int32_t *a = malloc(M * M * sizeof(int32_t)), *b = malloc(M * M * sizeof(int32_t));
    int64_t *c = malloc(M * M * sizeof(int64_t));
    double *u = malloc(G * G * sizeof(double)), *v = malloc(G * G * sizeof(double));
    bench_rng rng = {99};
    for (int i = 0; i < M * M; i++) {
        a[i] = (int32_t)(bench_next(&rng) % 2001) - 1000;
        b[i] = (int32_t)(bench_next(&rng) % 2001) - 1000;
    }
    uint64_t sum = 0;
    for (long r = 0; r < rounds; r++) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < M; j++) {
                int64_t acc = 0;
                for (int k = 0; k < M; k++) {
                    acc += (int64_t)a[i * M + k] * b[k * M + j];
                }
                c[i * M + j] = acc;
            }
        }
        for (int i = 0; i < M * M; i += 37) {
            sum = bench_mix(sum, (uint64_t)c[i]);
        }
        a[r % (M * M)] += (int32_t)(c[r % (M * M)] & 7);
        for (int i = 0; i < G * G; i++) {
            u[i] = (double)((i * 7 + r) % 100) / 10.0;
        }
        /* The stencil never writes the border, so both grids start with the same one. */
        memcpy(v, u, G * G * sizeof(double));
        for (int iter = 0; iter < 20; iter++) {
            for (int y = 1; y < G - 1; y++) {
                for (int x = 1; x < G - 1; x++) {
                    v[y * G + x] = 0.25 * (u[(y - 1) * G + x] + u[(y + 1) * G + x] +
                                           u[y * G + x - 1] + u[y * G + x + 1]);
                }
            }
            double *t = u;
            u = v;
            v = t;
        }
        double total = 0.0;
        for (int i = 0; i < G * G; i++) {
            total += u[i];
        }
        uint64_t bits;
        memcpy(&bits, &total, sizeof bits);
        sum = bench_mix(sum, bits);
    }
    bench_report("matrix", sum);
    return 0;
}
