/* Call-heavy recursion: naive Fibonacci, Ackermann-style nesting and building/folding/freeing
 * binary trees with malloc. Exercises calls, returns, stack traffic and the allocator. */
#include "bench.h"

typedef struct tree {
    struct tree *left, *right;
    uint32_t value;
} tree;

static uint64_t fib(uint32_t n) {
    return n < 2 ? n : fib(n - 1) + fib(n - 2);
}

static tree *build(uint32_t depth, uint32_t seed) {
    tree *t = malloc(sizeof(tree));
    t->value = seed;
    if (depth == 0) {
        t->left = t->right = NULL;
    } else {
        t->left = build(depth - 1, seed * 2 + 1);
        t->right = build(depth - 1, seed * 2 + 2);
    }
    return t;
}

static uint64_t fold(const tree *t) {
    if (!t) {
        return 0;
    }
    return (t->value ^ (fold(t->left) * 3)) + fold(t->right);
}

static void release(tree *t) {
    if (t) {
        release(t->left);
        release(t->right);
        free(t);
    }
}

static uint32_t ack(uint32_t m, uint32_t n) {
    if (m == 0) {
        return n + 1;
    }
    if (n == 0) {
        return ack(m - 1, 1);
    }
    return ack(m - 1, ack(m, n - 1));
}

int main(int argc, char **argv) {
    long rounds = bench_scale(argc, argv, 42);
    uint64_t sum = 0;
    for (long r = 0; r < rounds; r++) {
        sum = bench_mix(sum, fib(27 + (uint32_t)(r % 2)));
        sum = bench_mix(sum, ack(2, 2000 + (uint32_t)r));
        for (uint32_t d = 10; d <= 16; d += 2) {
            tree *t = build(d, (uint32_t)r + d);
            sum = bench_mix(sum, fold(t));
            release(t);
        }
    }
    bench_report("recurse", sum);
    return 0;
}
