.arch armv8-a+sve
// Runnable benchmark fixture (not part of the qemu e2e sweep): SVE integer kernel.
//
// PR_SVE_SET_VL pins the vector length to 32 bytes so qemu and every rox persona agree. The hot
// loop executes exactly 14 guest instructions per iteration: 12 vector operations followed by
// `subs` and `b.ne`. `cargo xtask bench` uses that model for cycles/instruction.
// Output: "sve ok <16 hex digits>\n" on stdout, exit code 0. Deterministic.
.section .text
.global _start
_start:
    mov x0, #50          // PR_SVE_SET_VL
    mov x1, #32          // 32 bytes = 256-bit VL
    mov x2, #0
    mov x3, #0
    mov x4, #0
    mov x8, #167         // prctl
    svc #0
    ptrue p0.d
    mov w0, #1
    dup z0.s, w0
    mov w0, #2
    dup z1.s, w0
    mov w0, #3
    dup z2.s, w0
    mov w0, #4
    dup z3.s, w0
    mov w0, #5
    dup z4.s, w0
    mov w0, #6
    dup z5.s, w0
    mov w0, #7
    dup z6.s, w0
    mov w0, #8
    dup z7.s, w0
    mov w0, #9
    dup z8.s, w0
    mov w0, #10
    dup z9.s, w0
    mov w0, #11
    dup z10.s, w0
    mov w0, #12
    dup z11.s, w0
    movz x0, #0x4240   // 500000 iterations
    movk x0, #0x7, lsl #16
1:
    add z0.s, z0.s, z1.s
    sub z1.s, z1.s, z2.s
    eor z2.d, p0/m, z2.d, z0.d
    and z3.d, p0/m, z3.d, z1.d
    orr z4.d, p0/m, z4.d, z2.d
    sub z5.s, z5.s, z3.s
    lsl z6.s, z6.s, #1
    asr z7.s, z7.s, #1
    add z8.s, z8.s, z4.s
    orr z9.d, p0/m, z9.d, z5.d
    eor z10.d, p0/m, z10.d, z6.d
    and z11.d, p0/m, z11.d, z7.d
    subs x0, x0, #1
    b.ne 1b
    adr x1, buf
    st1d z0.d, p0, [x1]
    add x1, x1, #32
    st1d z1.d, p0, [x1]
    add x1, x1, #32
    st1d z2.d, p0, [x1]
    add x1, x1, #32
    st1d z3.d, p0, [x1]
    add x1, x1, #32
    st1d z4.d, p0, [x1]
    add x1, x1, #32
    st1d z5.d, p0, [x1]
    add x1, x1, #32
    st1d z6.d, p0, [x1]
    add x1, x1, #32
    st1d z7.d, p0, [x1]
    add x1, x1, #32
    st1d z8.d, p0, [x1]
    add x1, x1, #32
    st1d z9.d, p0, [x1]
    add x1, x1, #32
    st1d z10.d, p0, [x1]
    add x1, x1, #32
    st1d z11.d, p0, [x1]
    adr x1, buf
    mov x2, #0
    mov x3, #0
2:  ldr x4, [x1, x3, lsl #3]
    add x2, x2, x4
    add x3, x3, #1
    cmp x3, #48
    b.ne 2b
    adr x5, out
    add x5, x5, #7
    adr x6, hex
    mov x7, #15
3:  and x9, x2, #15
    add x9, x6, x9
    ldrb w10, [x9]
    strb w10, [x5, x7]
    lsr x2, x2, #4
    subs x7, x7, #1
    b.ge 3b
    mov x0, #1
    adr x1, out
    mov x2, #24
    mov x8, #64
    svc #0
    mov x0, #0
    mov x8, #93
    svc #0
.section .rodata
hex: .ascii "0123456789abcdef"
.data
out: .ascii "sve ok 0000000000000000\n"
.bss
.align 6
buf: .skip 512
