// Helper fixture for tests/guests/bench_fork_exec.c: exits 42 without printing anything.
static void sys_exit(long code) {
    register long x8 __asm__("x8") = 93;
    register long x0 __asm__("x0") = code;
    __asm__ volatile("svc #0" : : "r"(x8), "r"(x0) : "memory");
    __builtin_unreachable();
}

void _start(void) {
    sys_exit(42);
}
