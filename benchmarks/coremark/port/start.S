// Freestanding entry point for the rox CoreMark build (and its native x86-64 baseline).
    .text
    .global _start
_start:
#ifdef __x86_64__
    mov     (%rsp), %rdi        // argc
    lea     8(%rsp), %rsi       // argv
    and     $-16, %rsp
    call    main
    mov     %eax, %edi
    mov     $60, %eax           // __NR_exit
    syscall
#else
    ldr     x0, [sp]            // argc
    add     x1, sp, #8          // argv
    bl      main
    mov     x8, #93             // __NR_exit
    svc     #0
#endif
