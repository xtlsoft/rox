# T1 hotspots: recurse (56% of native) and strings (61%)

Method: no HW counters, so a ptrace sampler (SIGSTOP + read RIP, ~2000 samples) joined with
`ROX_T1_PERFMAP` block maps and `nm`; native x86 builds sampled the same way. Percentages are of
T1 wall time (recurse 467 ms vs native 260; strings 416 vs 253). Estimates, not counters.
T0 fallbacks are negligible (6 steps, 3 refused blocks), dispatcher entries ~1.7k: all time is in translated code.

## recurse (T1-native = 207 ms)
Per function, T1 ms vs native ms: ack 167/104 (gcc inlined 9 levels, uses x19..x27),
_int_malloc 98/74 (15% of T1 is one store = first-touch page fault, same as native),
free family (_int_free_*, unlink, free) 127/~47, fold 29/15, fib 22/8.
Hot guest: ack prologue/epilogue (`stp x29,x30,[sp,-96]!` + 4 more stp, same ldp), `bl`/`ret`;
malloc/free chunk arithmetic on x2..x9.
T1 shape of a call (fib, per call ~45 host insns vs ~15 native): BL = `mov imm,x30(mem)` + shadow-stack
push (load depth, cmp 0x40, store entry, lea, store depth) + host `call`; RET = reload x30 from
CpuState, depth load/cmp/cmp-top/lea/store, `ret`, preceded by `lahf;seto;mov word[rdi+0x108]`.
stp/ldp of memory-resident regs (x29,x30,x21..x28 have no home) = 4 host insns per pair
(load state, store stack x2).

## strings (T1-native = 163 ms)
T1 time: main 50% (207 ms vs native 145), strchr 21% (89 vs 27), strlen 13% (55 vs 21),
memcpy 7%, memcmp 6% (equal to native). PLT/indirect: <2%.
Hot guest: glibc `strchr`/`__strlen_asimd` (NEON, `rbit;clz`, `fmov x,d`, bics/ccmp/csel),
token_hash loop (`ldrb w8,[x0],#1; eor; mul; cmp; b.ne`, 8 host insns/iter, latency bound like native),
main's PRNG/constant code (`mov;movk x3` chains).
T1 shape: strchr = 510 host bytes for 20 guest insns; every v-reg lives in CpuState, dirty xmm are
`movdqu`-stored at block exit and reloaded at entry; `fmov x1,d5` = `movdqu [rdi+0x190],xmm13;
mov rax,[rdi+0x190]` (store-forward); `rbit` = ~22 host insns (3 mask/shift stages) fused with next clz.

## Ranked overheads (est. % of T1 time, recurse / strings) and fixes
1. Unhomed GPR traffic (x5..x18, x21..x30 live in CpuState; ALU on them = store then reload,
   chains of ~5-cycle store-forwards, e.g. `_int_free_create_chunk+0xa0`: 12 guest insns -> 45 host,
   strlen blocks keep x5..x8 in [rdi+0x28..0x40]): ~12% / ~10%.
   Fix: extend value_cache.rs (compiler.rs read_reg/write_reg/flush_values) from "address base/store source"
   to ALU temporaries: forward a just-written unhomed value in rax/rcx/rdx/r10/r11 to the next template
   and defer the CpuState write to block exit (dirty slot). Expected -6..-10% / -5..-8%.
   NOTE `value_cache: true` is off by default and segfaults the CLI (ROX_JIT=1 run of all 4 kernels tried):
   fix before relying on it.
2. Call/prologue state traffic (x29/x30 and callee-saved pairs memory-to-memory, x29 update, x30 reload
   in RET): ~15% / ~2%. Measured: gcc -fomit-frame-pointer on a fib microbench = -12% T1 time; homing x29,x30
   in regs (HOMES_ONLY map) = -30% on fib, 0 on recurse (map must give up x2..x4). Config-only win available:
   ROX_T1_EXTRA_HOMES=29:10 (spare r10) = -4% recurse, -2% strings, +/-1% sort/lz77.
   Fix: compiler.rs STP/LDP emit: for an adjacent unhomed pair use one 16B `movups` load+store (2 insns instead of 4,
   store side only if mixed-size forwarding is a worry). Expected -5% recurse (ack: 5 pairs x2). Also drop the
   x30 store+reload around RET when the value just came from the paired ldp.
3. Flag save/restore around flag-neutral guest ops (`lahf;seto;push rax ... pop rax;add al,0x7f;sahf`, 8 insns)
   because host add/sub clobber EFLAGS between a `cmp` and its `cset/csel/b.cc` (seen in _int_malloc+0x858,
   _int_free_create_chunk, strlen bics/ccmp): ~5% / ~5%. Fix: non-S ADD/SUB-imm -> `lea`; non-S ORR/AND/shift
   mov-only forms already free; schedule cset/csel before intervening non-S ops (compiler.rs flag-liveness,
   flags.rs not touched). Expected -3% / -3%.
4. NEON in strchr/strlen (vregs in memory, fmov via store+load, 5 dirty xmm stores per block exit):
   ~0% / ~12% (vs native AVX2 some gap is algorithmic). Fix: `fmov x,d`/umov -> `movq rax,xmm` (neon*.rs);
   keep v-regs cached in xmm8-15 across the chained loop body (skip exit stores for regs dead in the successor).
   Expected -4% / -6%.
5. RBIT+CLZ idiom (`rbit;clz` = ctz in every glibc str*/mem* routine): microbench 0.78 ns extra each (4x
   throughput test: T1 0.41 s vs native 0.10). Fix: fuse in decode-ahead to `tzcnt` (or `bsf`+cmov, 64 for 0)
   in compiler.rs. Expected ~0 / -3%.
6. Constants: `mov;movk x3` chains emit and/or merge (5 host insns per MOVK; movabs-to-memory then
   `sub r15,[rdi+0x40]` memory operand): ~1% / ~3%. Fix: fold MOV+MOVK runs into one `mov r64,imm64`
   at decode-ahead; use scratch reg instead of the memory-homed temporary.
7. Shadow-stack BL/RET counter chain: tested a host-stack variant (`push imm`/`call`/`ret 8`, no counter) in an
   x86 microbench: same speed as the counter scheme (both ~0.4 ns/call over native). NOT a win; leave as is.
Rejected/neutral measured knobs: ROX_T1_REMAP, ABI_RETURN_FLAGS, NO_SHARED_EXIT_STUBS, NO_CALL_SITE_FLAGS, x21:r10.

Caveat: recurse's ack is compiled differently by the aarch64 and x86 gcc (guest inlines 9 levels), so the
ack native comparison overstates the gap; malloc's first-touch store (15% of T1, equal natively) is not T1 overhead.
