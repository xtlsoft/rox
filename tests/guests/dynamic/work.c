#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

int main(void) {
    int *v = malloc(32 * sizeof(int));
    if (!v) return 2;
    for (int i = 0; i < 32; i++) v[i] = (i * 37 + 11) % 101;
    qsort(v, 32, sizeof(int), cmp);
    unsigned long sum = 0;
    for (int i = 0; i < 32; i++) sum = sum * 131 + (unsigned)v[i];
    char buf[64];
    strcpy(buf, "dynamic work");
    snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), " %lu", sum);
    puts(buf);
    free(v);
    return 0;
}
