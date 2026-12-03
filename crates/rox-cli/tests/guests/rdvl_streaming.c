// RDVL/RDSVL/ADDVL in and out of streaming mode, without libc (built with -nostdlib).
//
// The Arm ARM's RDVL uses CurrentVL: the streaming vector length while PSTATE.SM is set, the
// ZCR_EL1 length otherwise. RDSVL always reads the streaming length. The instructions are
// hand-encoded so the fixture builds with any assembler:
//   rdvl x0, #1          0x04bf5020
//   rdsvl x0, #1         0x04bf5820
//   addvl x0, x0, #1     0x04205020
//   smstart / smstop     0xd503477f / 0xd503467f
typedef unsigned long u64;

static void put(const char *s, u64 n) {
    register u64 x0 __asm__("x0") = 1;
    register u64 x1 __asm__("x1") = (u64)s;
    register u64 x2 __asm__("x2") = n;
    register u64 x8 __asm__("x8") = 64;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
}

static void put_u64(const char *label, u64 v) {
    char buf[64];
    int n = 0;
    while (label[n]) {
        buf[n] = label[n];
        n++;
    }
    char digits[21];
    int d = 0;
    do {
        digits[d++] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    while (d) buf[n++] = digits[--d];
    buf[n++] = ' ';
    put(buf, (u64)n);
}

void _start(void) {
    u64 vl, svl, svl_streaming, vl_streaming, addvl_streaming, vl_after, addvl_after;
    __asm__ volatile(".inst 0x04bf5020\n mov %0, x0\n"
                     ".inst 0x04bf5820\n mov %1, x0\n"
                     ".inst 0xd503477f\n"
                     ".inst 0x04bf5020\n mov %2, x0\n"
                     ".inst 0x04bf5820\n mov %3, x0\n"
                     "mov x0, #0\n .inst 0x04205020\n mov %4, x0\n"
                     ".inst 0xd503467f\n"
                     ".inst 0x04bf5020\n mov %5, x0\n"
                     "mov x0, #0\n .inst 0x04205020\n mov %6, x0\n"
                     : "=r"(vl), "=r"(svl), "=r"(vl_streaming), "=r"(svl_streaming),
                       "=r"(addvl_streaming), "=r"(vl_after), "=r"(addvl_after)
                     :
                     : "x0", "memory");
    put_u64("rdvl=", vl);
    put_u64("rdsvl=", svl);
    put_u64("sm:rdvl=", vl_streaming);
    put_u64("sm:rdsvl=", svl_streaming);
    put_u64("sm:addvl=", addvl_streaming);
    put_u64("rdvl=", vl_after);
    put_u64("addvl=", addvl_after);
    put("\n", 1);
    register u64 x0 __asm__("x0") = 0;
    register u64 x8 __asm__("x8") = 93;
    __asm__ volatile("svc #0" : : "r"(x0), "r"(x8));
    for (;;) {
    }
}
