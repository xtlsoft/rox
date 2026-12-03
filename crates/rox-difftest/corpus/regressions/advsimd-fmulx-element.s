// rox-fuzz-case v1 kind=advsimd seed=0x1ae5fabac3bf5cad vl=256
.text
.global _start
.global seq_start
.global seq_end
_start:
    adr x16, arena
    add x16, x16, #4096
    mov sp, x16
    ldr x16, =0x0000000000000000
    msr fpcr, x16
    ldr x16, =0x0000000000000000
    msr fpsr, x16
    ldr x16, =0x0000000000000000
    msr nzcv, x16
    adr x16, vinit
    ldp q0, q1, [x16], #32
    ldp q2, q3, [x16], #32
    ldp q4, q5, [x16], #32
    ldp q6, q7, [x16], #32
    ldp q8, q9, [x16], #32
    ldp q10, q11, [x16], #32
    ldp q12, q13, [x16], #32
    ldp q14, q15, [x16], #32
    ldp q16, q17, [x16], #32
    ldp q18, q19, [x16], #32
    ldp q20, q21, [x16], #32
    ldp q22, q23, [x16], #32
    ldp q24, q25, [x16], #32
    ldp q26, q27, [x16], #32
    ldp q28, q29, [x16], #32
    ldp q30, q31, [x16], #32
    ldr x0, =0x0000000000000000
    ldr x1, =0x0000000000000000
    ldr x2, =0x0000000000000000
    ldr x3, =0x0000000000000000
    ldr x4, =0x0000000000000000
    ldr x5, =0x0000000000000000
    ldr x6, =0x0000000000000000
    ldr x7, =0x0000000000000000
    ldr x8, =0x0000000000000000
    ldr x9, =0x0000000000000000
    ldr x10, =0x0000000000000000
    ldr x11, =0x0000000000000000
    ldr x12, =0x0000000000000000
    ldr x13, =0x0000000000000000
    ldr x14, =0x0000000000000000
    ldr x15, =0x0000000000000000
    ldr x16, =0x0000000000000000
    ldr x17, =0x0000000000000000
    ldr x18, =0x0000000000000000
    ldr x19, =0x0000000000000000
    ldr x20, =0x0000000000000000
    ldr x21, =0x0000000000000000
    ldr x22, =0x0000000000000000
    ldr x23, =0x0000000000000000
    ldr x24, =0x0000000000000000
    ldr x25, =0x0000000000000000
    ldr x26, =0x0000000000000000
    ldr x27, =0x0000000000000000
    ldr x28, =0x0000000000000000
    ldr x29, =0x0000000000000000
    ldr x30, =0x0000000000000000
    adr x28, arena
    adr x29, arena
    add x29, x29, #4096
seq_start:
    // item 0
    fmulx v9.8h, v13.8h, v7.h[1]
seq_end:
    stp x0, x1, [sp, #0]
    stp x2, x3, [sp, #16]
    stp x4, x5, [sp, #32]
    stp x6, x7, [sp, #48]
    stp x8, x9, [sp, #64]
    stp x10, x11, [sp, #80]
    stp x12, x13, [sp, #96]
    stp x14, x15, [sp, #112]
    stp x16, x17, [sp, #128]
    stp x18, x19, [sp, #144]
    stp x20, x21, [sp, #160]
    stp x22, x23, [sp, #176]
    stp x24, x25, [sp, #192]
    stp x26, x27, [sp, #208]
    stp x28, x29, [sp, #224]
    str x30, [sp, #240]
    adr x30, out
    ldp x0, x1, [sp, #0]
    stp x0, x1, [x30], #16
    ldp x2, x3, [sp, #16]
    stp x2, x3, [x30], #16
    ldp x4, x5, [sp, #32]
    stp x4, x5, [x30], #16
    ldp x6, x7, [sp, #48]
    stp x6, x7, [x30], #16
    ldp x8, x9, [sp, #64]
    stp x8, x9, [x30], #16
    ldp x10, x11, [sp, #80]
    stp x10, x11, [x30], #16
    ldp x12, x13, [sp, #96]
    stp x12, x13, [x30], #16
    ldp x14, x15, [sp, #112]
    stp x14, x15, [x30], #16
    ldp x16, x17, [sp, #128]
    stp x16, x17, [x30], #16
    ldp x18, x19, [sp, #144]
    stp x18, x19, [x30], #16
    ldp x20, x21, [sp, #160]
    stp x20, x21, [x30], #16
    ldp x22, x23, [sp, #176]
    stp x22, x23, [x30], #16
    ldp x24, x25, [sp, #192]
    stp x24, x25, [x30], #16
    ldp x26, x27, [sp, #208]
    stp x26, x27, [x30], #16
    ldp x28, x29, [sp, #224]
    stp x28, x29, [x30], #16
    ldr x0, [sp, #240]
    str x0, [x30], #8
    mov x0, sp
    str x0, [x30], #8
    mrs x0, nzcv
    str x0, [x30], #8
    mrs x0, fpcr
    str x0, [x30], #8
    mrs x0, fpsr
    str x0, [x30], #8
    stp q0, q1, [x30], #32
    stp q2, q3, [x30], #32
    stp q4, q5, [x30], #32
    stp q6, q7, [x30], #32
    stp q8, q9, [x30], #32
    stp q10, q11, [x30], #32
    stp q12, q13, [x30], #32
    stp q14, q15, [x30], #32
    stp q16, q17, [x30], #32
    stp q18, q19, [x30], #32
    stp q20, q21, [x30], #32
    stp q22, q23, [x30], #32
    stp q24, q25, [x30], #32
    stp q26, q27, [x30], #32
    stp q28, q29, [x30], #32
    stp q30, q31, [x30], #32
    adr x1, out
    mov x0, #1
    sub x2, x30, x1
    mov x8, #64
    svc #0
    adr x1, arena
    mov x2, #8192
    mov x0, #1
    mov x8, #64
    svc #0
    mov x0, #0
    mov x8, #93
    svc #0

.data
.align 4
vinit:
    .zero 512
arena:
    .zero 8192
out:
    .skip 856
