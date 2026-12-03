.arch armv8-a+simd
// Runnable benchmark fixture (not part of the qemu e2e sweep): Advanced SIMD integer kernel.
//
// The hot loop executes exactly 14 guest instructions per iteration: 12 vector operations
// followed by `subs` and `b.ne`. `cargo xtask bench` uses that model for cycles/instruction.
// Output: "advsimd ok <16 hex digits>\n" on stdout, exit code 0. Deterministic.
.section .text
.global _start
_start:
    movi v0.16b, #1
    movi v1.16b, #2
    movi v2.16b, #3
    movi v3.16b, #4
    movi v4.16b, #5
    movi v5.16b, #6
    movi v6.16b, #7
    movi v7.16b, #8
    movi v8.16b, #9
    movi v9.16b, #10
    movi v10.16b, #11
    movi v11.16b, #12
    movz x0, #0xa120   // 500000 iterations
    movk x0, #0x7, lsl #16
1:
    add v0.4s, v0.4s, v1.4s
    sub v1.4s, v1.4s, v2.4s
    eor v2.16b, v2.16b, v0.16b
    and v3.16b, v3.16b, v1.16b
    orr v4.16b, v4.16b, v2.16b
    mul v5.4s, v5.4s, v6.4s
    add v6.4s, v6.4s, v3.4s
    sub v7.4s, v7.4s, v4.4s
    eor v8.16b, v8.16b, v5.16b
    and v9.16b, v9.16b, v6.16b
    add v10.4s, v10.4s, v7.4s
    eor v11.16b, v11.16b, v8.16b
    subs x0, x0, #1
    b.ne 1b
    adr x1, buf
    stp q0, q1, [x1]
    stp q2, q3, [x1, #32]
    stp q4, q5, [x1, #64]
    stp q6, q7, [x1, #96]
    stp q8, q9, [x1, #128]
    stp q10, q11, [x1, #160]
    mov x2, #0
    mov x3, #0
2:  ldr x4, [x1, x3, lsl #3]
    add x2, x2, x4
    add x3, x3, #1
    cmp x3, #24
    b.ne 2b
    adr x5, out
    add x5, x5, #11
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
    mov x2, #28
    mov x8, #64
    svc #0
    mov x0, #0
    mov x8, #93
    svc #0
.section .rodata
hex: .ascii "0123456789abcdef"
.data
out: .ascii "advsimd ok 0000000000000000\n"
.bss
.align 6
buf: .skip 256
