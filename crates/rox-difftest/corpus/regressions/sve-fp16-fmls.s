// rox-fuzz-case v1 kind=sve seed=0xdc72c1f384e0ed58 vl=256
.text
.global _start
.global seq_start
.global seq_end
_start:
    adr x16, arena
    add x16, x16, #4096
    mov sp, x16
    ldr x16, =0x0000000000800000
    msr fpcr, x16
    ldr x16, =0x0000000000000006
    msr fpsr, x16
    ldr x16, =0x0000000060000000
    msr nzcv, x16
    ptrue p7.b, all
    adr x16, zinit
    ld1b {z0.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z1.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z2.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z3.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z4.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z5.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z6.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z7.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z8.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z9.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z10.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z11.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z12.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z13.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z14.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z15.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z16.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z17.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z18.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z19.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z20.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z21.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z22.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z23.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z24.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z25.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z26.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z27.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z28.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z29.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z30.b}, p7/z, [x16]
    add x16, x16, #32
    ld1b {z31.b}, p7/z, [x16]
    add x16, x16, #32
    ptrue p0.h, pow2
    ptrue p1.b, pow2
    ptrue p2.d, vl4
    ptrue p3.d, vl2
    ptrue p4.d, vl4
    ptrue p5.d, vl8
    ptrue p6.b, vl4
    ptrue p8.h, vl2
    ptrue p9.d, vl8
    ptrue p10.h, vl2
    ptrue p11.b, vl2
    ptrue p12.b, pow2
    ptrue p13.b, pow2
    ptrue p14.d, vl4
    ptrue p15.d, vl2
    wrffr p9.b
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
    lsl z17.s, z2.s, #26
    // item 1
    lsl z26.h, p6/m, z26.h, z23.h
    // item 2
    fmls z26.h, p1/m, z13.h, z17.h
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
    cntb x20
    st1b {z0.b}, p7, [x30]
    add x30, x30, x20
    st1b {z1.b}, p7, [x30]
    add x30, x30, x20
    st1b {z2.b}, p7, [x30]
    add x30, x30, x20
    st1b {z3.b}, p7, [x30]
    add x30, x30, x20
    st1b {z4.b}, p7, [x30]
    add x30, x30, x20
    st1b {z5.b}, p7, [x30]
    add x30, x30, x20
    st1b {z6.b}, p7, [x30]
    add x30, x30, x20
    st1b {z7.b}, p7, [x30]
    add x30, x30, x20
    st1b {z8.b}, p7, [x30]
    add x30, x30, x20
    st1b {z9.b}, p7, [x30]
    add x30, x30, x20
    st1b {z10.b}, p7, [x30]
    add x30, x30, x20
    st1b {z11.b}, p7, [x30]
    add x30, x30, x20
    st1b {z12.b}, p7, [x30]
    add x30, x30, x20
    st1b {z13.b}, p7, [x30]
    add x30, x30, x20
    st1b {z14.b}, p7, [x30]
    add x30, x30, x20
    st1b {z15.b}, p7, [x30]
    add x30, x30, x20
    st1b {z16.b}, p7, [x30]
    add x30, x30, x20
    st1b {z17.b}, p7, [x30]
    add x30, x30, x20
    st1b {z18.b}, p7, [x30]
    add x30, x30, x20
    st1b {z19.b}, p7, [x30]
    add x30, x30, x20
    st1b {z20.b}, p7, [x30]
    add x30, x30, x20
    st1b {z21.b}, p7, [x30]
    add x30, x30, x20
    st1b {z22.b}, p7, [x30]
    add x30, x30, x20
    st1b {z23.b}, p7, [x30]
    add x30, x30, x20
    st1b {z24.b}, p7, [x30]
    add x30, x30, x20
    st1b {z25.b}, p7, [x30]
    add x30, x30, x20
    st1b {z26.b}, p7, [x30]
    add x30, x30, x20
    st1b {z27.b}, p7, [x30]
    add x30, x30, x20
    st1b {z28.b}, p7, [x30]
    add x30, x30, x20
    st1b {z29.b}, p7, [x30]
    add x30, x30, x20
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    st1b {z31.b}, p7, [x30]
    add x30, x30, x20
    mov w21, #0
    dup z29.b, w21
    mov w21, #255
    dup z31.b, w21
    sel z30.b, p0, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p1, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p2, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p3, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p4, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p5, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p6, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p7, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p8, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p9, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p10, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p11, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p12, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p13, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p14, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    sel z30.b, p15, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
    rdffr p6.b
    sel z30.b, p6, z31.b, z29.b
    st1b {z30.b}, p7, [x30]
    add x30, x30, x20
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
zinit:
    .zero 1024
arena:
    .zero 8192
out:
    .skip 1912
