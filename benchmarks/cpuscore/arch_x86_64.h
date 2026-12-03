/* cpuscore: x86-64 start/syscall shim (Linux, raw syscalls, no vDSO). */
#define CPUSCORE_ARCH "x86_64"
#define SYS_WRITE 1
#define SYS_UNAME 63
#define SYS_CLOCK_GETTIME 228
#define SYS_EXIT_GROUP 231

static inline long sys3(long n, long a, long b, long c)
{
    long r;
    __asm__ volatile("syscall"
                     : "=a"(r)
                     : "a"(n), "D"(a), "S"(b), "d"(c)
                     : "rcx", "r11", "memory");
    return r;
}

/* Entry: argc at (%rsp), argv after it. Align the stack and call the C main. */
__asm__(".text\n"
        ".global _start\n"
        ".type _start,@function\n"
        "_start:\n"
        "  xor %ebp, %ebp\n"
        "  mov %rsp, %rdi\n"
        "  and $-16, %rsp\n"
        "  call cpuscore_main\n"
        "  mov %eax, %edi\n"
        "  mov $231, %eax\n"
        "  syscall\n"
        "  hlt\n");
