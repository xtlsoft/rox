/* cpuscore: AArch64 start/syscall shim (Linux, raw syscalls, no vDSO). */
#define CPUSCORE_ARCH "aarch64"
#define SYS_WRITE 64
#define SYS_UNAME 160
#define SYS_CLOCK_GETTIME 113
#define SYS_EXIT_GROUP 94

static inline long sys3(long n, long a, long b, long c)
{
    register long x8 __asm__("x8") = n;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    __asm__ volatile("svc 0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}

/* Entry: argc at [sp], argv after it; sp is 16-byte aligned by the kernel. */
__asm__(".text\n"
        ".global _start\n"
        ".type _start,%function\n"
        "_start:\n"
        "  mov x29, #0\n"
        "  mov x30, #0\n"
        "  mov x0, sp\n"
        "  bl cpuscore_main\n"
        "  mov x8, #94\n"
        "  svc 0\n");
