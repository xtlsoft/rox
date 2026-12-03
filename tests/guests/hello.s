// Minimal static AArch64 Linux binary: write(1, "hello\n", 6); exit(0).
// Built by: cargo xtask guest-tests
    .text
    .global _start
_start:
    mov     x0, #1
    adr     x1, msg
    mov     x2, #6
    mov     x8, #64             // __NR_write
    svc     #0

    mov     x0, #0
    mov     x8, #93             // __NR_exit
    svc     #0

    .section .rodata
msg:
    .ascii  "hello\n"
