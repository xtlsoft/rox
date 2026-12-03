/* Frame-alignment and register-spill instruction shapes real runtimes emit
 * (crates/rox-cli/tests/address_space.rs).
 *
 * - `and sp, x9, #~0x7f`: rustc and LLVM align over-aligned frames by writing SP with a logical
 *   immediate; AND/ORR/EOR (immediate) treat Rd = 31 as SP.
 * - `st1 {v28.1d-v31.1d}, [sp], x8` and `ld1 {v0.1d-v3.1d}`: HotSpot's register save/restore
 *   uses multi-register `.1d` lists.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t and_sp(uint64_t delta) {
    uint64_t before, after;
    __asm__ volatile("mov %0, sp\n"
                     "sub x9, sp, %2\n"
                     "and sp, x9, #0xffffffffffffff80\n"
                     "mov %1, sp\n"
                     "mov sp, %0\n"
                     : "=&r"(before), "=&r"(after)
                     : "r"(delta)
                     : "x9", "memory");
    return before - after;
}

static uint64_t orr_eor_sp(void) {
    uint64_t before, base, a, b;
    __asm__ volatile("mov %0, sp\n"
                     "sub %1, sp, #0x1000\n"
                     "and %1, %1, #0xfffffffffffff000\n"
                     "orr sp, %1, #0x40\n"
                     "mov %2, sp\n"
                     "eor sp, %1, #0x80\n"
                     "mov %3, sp\n"
                     "mov sp, %0\n"
                     : "=&r"(before), "=&r"(base), "=&r"(a), "=&r"(b)
                     :
                     : "memory");
    return ((a - base) << 32) | (b - base);
}

static int st1_ld1_1d(void) {
    uint64_t out[4] = {0}, in[4] = {0x1111, 0x2222, 0x3333, 0x4444}, back[4] = {0};
    uint64_t moved = 0;
    __asm__ volatile("ld1 {v0.1d-v3.1d}, [%[in]]\n"
                     "mov x10, sp\n"
                     "sub sp, sp, #64\n"
                     "mov x11, sp\n"
                     "mov x8, #32\n"
                     "mov v28.16b, v0.16b\n"
                     "mov v29.16b, v1.16b\n"
                     "mov v30.16b, v2.16b\n"
                     "mov v31.16b, v3.16b\n"
                     "st1 {v28.1d-v31.1d}, [sp], x8\n"
                     "mov x12, sp\n"
                     "sub %[moved], x12, x11\n"
                     "ld1 {v4.1d-v7.1d}, [x11]\n"
                     "st1 {v4.1d-v7.1d}, [%[out]]\n"
                     "ld1 {v4.2d-v5.2d}, [x11]\n"
                     "st1 {v4.2d-v5.2d}, [%[back]]\n"
                     "mov sp, x10\n"
                     : [moved] "=&r"(moved)
                     : [in] "r"(in), [out] "r"(out), [back] "r"(back)
                     : "x8", "x10", "x11", "x12", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                       "v28", "v29", "v30", "v31", "memory");
    return moved == 32 && memcmp(out, in, sizeof in) == 0 && memcmp(back, in, sizeof in) == 0;
}

int main(void) {
    uint64_t total = 0, mix = 0;
    for (int i = 0; i < 20000; i++) {
        total += and_sp(0x920 + (i & 7) * 16);
        mix += orr_eor_sp();
    }
    printf("and-sp %llu\n", (unsigned long long)total);
    printf("orr-eor-sp %llx\n", (unsigned long long)mix);
    printf("st1-ld1-1d %s\n", st1_ld1_1d() ? "ok" : "FAIL");
    return 0;
}
