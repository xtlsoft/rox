/* Linked structures: a binary search tree built from random keys (index-linked nodes) with
 * lookups, and a random-permutation pointer chase. Latency-bound loads and unpredictable
 * branches. */
#include "bench.h"

typedef struct node {
    uint64_t key;
    struct node *left, *right;
    uint64_t count;
} node;

typedef struct cell {
    struct cell *next;
    uint64_t value;
} cell;

int main(int argc, char **argv) {
    long rounds = bench_scale(argc, argv, 16);
    const size_t nodes = 1 << 16, cells = 1 << 18;
    node *pool = malloc(nodes * sizeof(node));
    cell *ring = malloc(cells * sizeof(cell));
    uint32_t *perm = malloc(cells * sizeof(uint32_t));
    bench_rng rng = {7};
    uint64_t sum = 0;
    for (long r = 0; r < rounds; r++) {
        /* Tree: insert, then look every key up plus as many misses. */
        node *root = NULL;
        size_t used = 0;
        for (size_t i = 0; i < nodes; i++) {
            uint64_t key = bench_next(&rng) % (nodes * 4);
            node **link = &root;
            while (*link && (*link)->key != key) {
                link = key < (*link)->key ? &(*link)->left : &(*link)->right;
            }
            if (*link) {
                (*link)->count++;
                continue;
            }
            node *fresh = &pool[used++];
            fresh->key = key;
            fresh->left = fresh->right = NULL;
            fresh->count = 1;
            *link = fresh;
        }
        uint64_t found = 0;
        for (size_t i = 0; i < 2 * nodes; i++) {
            uint64_t key = bench_next(&rng) % (nodes * 4);
            const node *at = root;
            uint64_t depth = 0;
            while (at && at->key != key) {
                at = key < at->key ? at->left : at->right;
                depth++;
            }
            found += at ? at->count + depth : depth;
        }
        sum = bench_mix(sum, found);
        sum = bench_mix(sum, used);
        /* Ring: a random cyclic permutation, chased cells times. */
        for (size_t i = 0; i < cells; i++) {
            perm[i] = (uint32_t)i;
        }
        for (size_t i = cells - 1; i > 0; i--) {
            size_t j = bench_next(&rng) % (i + 1);
            uint32_t t = perm[i];
            perm[i] = perm[j];
            perm[j] = t;
        }
        for (size_t i = 0; i < cells; i++) {
            ring[perm[i]].next = &ring[perm[(i + 1) % cells]];
            ring[perm[i]].value = i;
        }
        const cell *at = &ring[perm[0]];
        uint64_t walk = 0;
        for (size_t i = 0; i < cells; i++) {
            walk += at->value;
            at = at->next;
        }
        sum = bench_mix(sum, walk);
    }
    bench_report("pointer", sum);
    return 0;
}
