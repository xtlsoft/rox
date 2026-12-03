// Minimal static AArch64 Linux binary: exit(42).
    .text
    .global _start
_start:
    mov     x0, #42
    mov     x8, #93             // __NR_exit
    svc     #0
