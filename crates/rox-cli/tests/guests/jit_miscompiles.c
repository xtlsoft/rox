/* Regression guest for three miscompiles found through real programs (tests/jit_miscompiles.rs).
 *
 * 1. EON Rd, Rn, ZR is ~Rn; T1's move-alias shortcut produced all ones (HotSpot's template
 *    interpreter decodes invokedynamic indices with `eon w3, w3, wzr`).
 * 2. MVN Xd, Xm, ASR #63 (ORN with a shifted source) emits a host shift, which clobbers EFLAGS;
 *    T1 classified it flag-clean and a following CSEL read garbage flags (rustc's quicksort).
 * 3. LDPSW sign-extends both words; every engine zero-extended them (HotSpot C2's type system
 *    reads TypeInt bounds with LDPSW and built wrong constants).
 *
 * 4. A block that reads only Z (a B.EQ side exit) and then leaves through BR must hand the
 *    successor the whole tuple: T1's flag analysis skipped the unknown-exit rule for blocks
 *    that read flags, so the predecessor packed Z alone and the BR target's CSET CS read a
 *    stale C (a debug assert, "parked tuple z cannot serve nzcv", in libmvec's SVE code).
 *
 * Each kernel runs in a hot loop so T1/T2 translate it; the output must match qemu-aarch64. */
#include <stdint.h>
#include <stdio.h>

__attribute__((noinline)) static uint64_t eon_zr(uint64_t a) {
    uint64_t w, x;
    __asm__ volatile("eon %w0, %w2, wzr\n\teon %1, %2, xzr" : "=&r"(w), "=&r"(x) : "r"(a));
    return w * 3 + x;
}

__attribute__((noinline)) static uint64_t mvn_asr_flags(uint64_t a, uint64_t p, uint64_t q) {
    uint64_t r, n;
    __asm__ volatile("cmn %2, #1\n\tmvn %1, %2, asr #63\n\tcsel %0, %3, %4, gt"
                     : "=&r"(r), "=&r"(n)
                     : "r"(a), "r"(p), "r"(q)
                     : "cc");
    return r + n;
}

/* x0 = (a >= b unsigned) unless a == b, through a Z-only block that exits with BR. */
uint64_t z_then_br(uint64_t a, uint64_t b);
__asm__(".text\n.global z_then_br\n.type z_then_br, %function\n"
        "z_then_br:\n"
        "    mov x10, xzr\n"
        "    cmp x0, x1\n"
        "    cbz x10, 1f\n"
        "    b 1f\n"
        "1:  b.eq 2f\n"
        "    adr x9, 3f\n"
        "    br x9\n"
        "2:  cmp x0, x0\n"
        "    mov x0, #7\n"
        "    ret\n"
        "3:  cset x0, cs\n"
        "    ret\n");

static int32_t words[8] = {-2147483647 - 1, 2147483647, -5, 7, -1, 0, 3, -9};

__attribute__((noinline)) static uint64_t ldpsw_forms(int32_t *base) {
    int64_t a, b, c, d, e, f;
    int32_t *post = base + 4, *pre = base;
    __asm__ volatile("ldpsw %0, %1, [%2]" : "=&r"(a), "=&r"(b) : "r"(base) : "memory");
    __asm__ volatile("ldpsw %0, %1, [%2], #8" : "=&r"(c), "=&r"(d), "+r"(post) : : "memory");
    __asm__ volatile("ldpsw %0, %1, [%2, #24]!" : "=&r"(e), "=&r"(f), "+r"(pre) : : "memory");
    return (uint64_t)a ^ ((uint64_t)b << 1) ^ ((uint64_t)c << 2) ^ ((uint64_t)d << 3) ^
           ((uint64_t)e << 4) ^ ((uint64_t)f << 5) ^ (uint64_t)(post - base) ^
           ((uint64_t)(pre - base) << 8);
}

int main(void) {
    const uint64_t inputs[4] = {0xfffffffbull, 0x8000000000000001ull, 5, ~0ull};
    uint64_t e = 0, m = 0, l = 0, z = 0;
    for (int i = 0; i < 200000; i++) {
        e += eon_zr(inputs[i & 3]);
        m += mvn_asr_flags(inputs[i & 3] - 2, 100, 7);
        l += ldpsw_forms(words);
        z = z * 3 + z_then_br(5 + (i & 1), 3 + (i & 2));
    }
    printf("eon %llx\nmvn %llx\nldpsw %llx\nzbr %llx\n", (unsigned long long)e,
           (unsigned long long)m, (unsigned long long)l, (unsigned long long)z);
    printf("once %llx %llx %llx\n", (unsigned long long)eon_zr(0xfffffffb),
           (unsigned long long)mvn_asr_flags(-5, 100, 7), (unsigned long long)ldpsw_forms(words));
    return 0;
}
