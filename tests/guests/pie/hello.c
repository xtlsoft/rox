// Static-PIE fixture: the persistent-cache warm start for a glibc PIE.
// Expected output: "pie hello\n", exit code 0.
#include <stdio.h>

int main(void) {
    printf("pie hello\n");
    return 0;
}
