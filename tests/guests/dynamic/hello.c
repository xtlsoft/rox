// Dynamically linked glibc fixture: exercises PT_INTERP, symbol resolution, relocations and TLS.
#include <stdio.h>

static __thread int tls_counter = 5;

int main(void) {
    tls_counter += 37;
    printf("dynamic hello %d\n", tls_counter);
    return 0;
}
