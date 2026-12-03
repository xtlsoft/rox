.arch armv9.2-a+sme+sme-i16i64
// Runnable benchmark fixture (not part of the qemu e2e sweep): SME integer outer-product kernel.
//
// Streaming mode with the architectural SVL (qemu: sme-default-vector-length=64, rox: 512 bits).
// The hot loop executes exactly 10 guest instructions per iteration: four SMOPA .D (16-bit source,
// 64-bit ZA) outer products, two streaming SVE ALU operations, `subs` and `b.ne`. The ZA tiles
// are read back through MOVA/ST1D so the checksum covers the accumulated products.
// Output: "sme ok <16 hex digits>\n" on stdout, exit code 0. Deterministic.
.section .text
.global _start
_start:
    smstart
    sub sp, sp, #512
    ptrue p0.b
    ptrue p1.h
    zero {za}
    mov w0, #1
    dup z0.h, w0
    mov w0, #2
    dup z1.h, w0
    mov w0, #3
    dup z2.h, w0
    mov w0, #4
    dup z3.h, w0
    mov w0, #5
    dup z4.h, w0
    mov w0, #6
    dup z5.h, w0
    mov w0, #7
    dup z6.h, w0
    mov w0, #8
    dup z7.h, w0
    movz x0, #0xc350   // 50000 iterations
    movk x0, #0x0, lsl #16
1:
    smopa za0.d, p0/m, p1/m, z0.h, z1.h
    smopa za1.d, p0/m, p1/m, z2.h, z3.h
    smopa za2.d, p0/m, p1/m, z4.h, z5.h
    smopa za3.d, p0/m, p1/m, z6.h, z7.h
    add z0.h, p0/m, z0.h, z1.h
    eor z2.d, p0/m, z2.d, z3.d
    subs x0, x0, #1
    b.ne 1b
    mov w12, #0
    mov x1, sp
    mova z1.d, p0/m, za0h.d[w12, 0]
    st1d {z1.d}, p0, [x1]
    add x1, x1, #64
    mova z1.d, p0/m, za1h.d[w12, 0]
    st1d {z1.d}, p0, [x1]
    add x1, x1, #64
    mova z1.d, p0/m, za2h.d[w12, 0]
    st1d {z1.d}, p0, [x1]
    add x1, x1, #64
    mova z1.d, p0/m, za3h.d[w12, 0]
    st1d {z1.d}, p0, [x1]
    smstop
    mov x1, sp
    mov x2, #0
    mov x3, #0
2:  ldrb w4, [x1, x3]
    add x2, x2, x4
    add x3, x3, #1
    cmp x3, #256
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
out: .ascii "sme ok 0000000000000000\n"
