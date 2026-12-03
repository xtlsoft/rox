// Static-PIE glibc fixture: self-relocation, TLS and libc calls without a dynamic loader.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static __thread int tls_a = 10;
static __thread long tls_b = 20;

int main(void) {
    tls_a += 2;
    tls_b += 7;
    char *p = malloc(32);
    if (!p) return 3;
    strcpy(p, "static pie");
    int ok = strcmp(p, "static pie") == 0;
    free(p);
    printf("pie %d %ld %d\n", tls_a, tls_b, ok);
    return ok ? 0 : 4;
}
