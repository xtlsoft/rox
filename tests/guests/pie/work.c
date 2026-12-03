// Static-PIE fixture with real work: loops, calls, malloc, printf and libc string code.
// Expected output: "pie work 8 314 0 21\n", exit code 0.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static long fib(int n) {
    long a = 0, b = 1;
    for (int i = 0; i < n; i++) {
        long next = a + b;
        a = b;
        b = next;
    }
    return a;
}

static long sum_squares(int n) {
    long acc = 0;
    for (long i = 1; i <= n; i++) {
        acc += i * i;
    }
    return acc;
}

int main(void) {
    char *p = malloc(64);
    if (!p) return 3;
    strcpy(p, "static pie work");
    size_t len = strlen(p);
    int match = strcmp(p, "static pie work") == 0;
    free(p);
    long f = fib(6);
    long s = sum_squares(10) % 1000;
    printf("pie work %ld %ld %d %lu\n", f, s, match, (unsigned long)len);
    return (f == 8 && s == 385 && match && len == 15) ? 0 : 4;
}
