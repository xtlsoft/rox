/* Sorting records: libc qsort with a multi-key comparator through a function pointer, and a
 * hand-written top-down merge sort. Exercises indirect calls, struct moves and branches. */
#include <string.h>

#include "bench.h"

typedef struct {
    uint32_t key;
    uint32_t tie;
    uint64_t payload;
} record;

static int cmp_record(const void *a, const void *b) {
    const record *x = a, *y = b;
    if (x->key != y->key) {
        return x->key < y->key ? -1 : 1;
    }
    /* `tie` is unique, so the order is total and qsort's stability does not matter. */
    return x->tie < y->tie ? -1 : x->tie > y->tie;
}

static void merge_sort(record *a, record *tmp, size_t n) {
    if (n < 2) {
        return;
    }
    size_t mid = n / 2;
    merge_sort(a, tmp, mid);
    merge_sort(a + mid, tmp, n - mid);
    size_t i = 0, j = mid, k = 0;
    while (i < mid && j < n) {
        tmp[k++] = cmp_record(&a[j], &a[i]) < 0 ? a[j++] : a[i++];
    }
    while (i < mid) {
        tmp[k++] = a[i++];
    }
    while (j < n) {
        tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof(record));
}

int main(int argc, char **argv) {
    long rounds = bench_scale(argc, argv, 18);
    const size_t n = 100000;
    record *a = malloc(n * sizeof(record)), *b = malloc(n * sizeof(record));
    record *tmp = malloc(n * sizeof(record));
    bench_rng rng = {42};
    uint64_t sum = 0;
    for (long r = 0; r < rounds; r++) {
        for (size_t i = 0; i < n; i++) {
            uint64_t v = bench_next(&rng);
            a[i].key = (uint32_t)(v % 5000);
            a[i].tie = (uint32_t)i;
            a[i].payload = v;
        }
        memcpy(b, a, n * sizeof(record));
        qsort(a, n, sizeof(record), cmp_record);
        merge_sort(b, tmp, n);
        for (size_t i = 0; i < n; i++) {
            if (a[i].tie != b[i].tie) {
                printf("sort mismatch at %zu\n", i);
                return 1;
            }
        }
        for (size_t i = 0; i < n; i += 61) {
            sum = bench_mix(sum, a[i].payload ^ a[i].tie);
        }
    }
    bench_report("sort", sum);
    return 0;
}
