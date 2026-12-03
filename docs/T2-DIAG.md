# T2 diagnosis: why is T2 slow?

Measured on the cobuild sub-view `rox-t2-diag`, release build, `tools/bench/suite.sh` and
`tools/bench/apps.sh` (lua, sqlite). No hardware counters: time split comes from a 1 kHz
`SIGPROF` sampler that records RIP plus the dispatcher phase (`ROX_T2_STATS=1`); code
quality comes from raw region dumps (`ROX_T2_DUMP=dir`) disassembled with
`objdump -D -b binary -mi386:x86-64 -M intel`; the "what would it cost" numbers come from
three measurement-only kill switches (`ROX_T2_NOGUARD`, `ROX_T2_DIAG_NOFLAGS=N`, and the
counters). Checksums matched native on every run that is quoted.

Headline: T2 is not slow because of the dispatcher, T0 fallbacks, helper calls or compile
time (kernels: >90% of CPU time is inside generated T2 code). It is slow because the
generated code is 3-6x larger per guest instruction than T1's, and, on real apps, because
every guest memory access that misses the 4-way guard range cache calls a Rust thunk
(157M calls in lua, 65-74% of CPU time).

## Suite and apps, T1 vs T2 (median of 3 runs; apps 1 run)

| workload | native ms | T1 ms (% nat) | T2 ms (% nat) | T2 / T1 time |
|---|---|---|---|---|
| hash | 273 | 373 (73%) | 1446 (19%) | 3.9x |
| interp | 283 | 295 (96%) | 670 (42%) | 2.3x |
| lz77 | 290 | 420 (69%) | 918 (32%) | 2.2x |
| matrix | 194 | 284 (68%) | 1008 (19%) | 3.5x |
| pointer | 281 | 311 (90%) | 558 (50%) | 1.8x |
| recurse | 255 | 459 (56%) | 1466 (17%) | 3.2x |
| sort | 299 | 391 (77%) | 802 (37%) | 2.1x |
| strings | 250 | 409 (61%) | 1071 (23%) | 2.6x |
| geomean | 264 | 363 (73%) | 944 (28%) | 2.6x |
| lua (app) | 150 | 278 (54%) | 3281 (4.6%) | 11.8x |
| sqlite (app) | 203 | 267 (76%) | 2543 (8.0%) | 9.5x |

## 1. Regions: count, size, loops

Every program compiles a few hundred regions of start-up (ld/libc init, ~230 regions in
these static binaries) before the kernel regions. Regions are formed by following guest
control flow up to 16 blocks; a region ends at a `BL` (call) and at BR/BLR/RET.

| prog | regions | guest insns lifted | x86 bytes | B x86 / guest insn | compile ms (wall) | hottest region (blocks / insns / x86 B) | indirect exits (all chained) |
|---|---|---|---|---|---|---|---|
| hash | 364 | 11,160 | 1.44 MB | 129 | 55 | 14 / 269 / 29,144 (96% of samples) | 2.2k |
| interp | 369 | 10,913 | 1.42 MB | 130 | 52 | 18 / 128 / 10,398 (92%) | 2.4k |
| lz77 | 393 | 12,961 | 1.58 MB | 122 | 63 | 16 / 107 / 9,376 (60%) + 4 more at 6-9% | 763k |
| matrix | 386 | 11,351 | 1.46 MB | 129 | 56 | 17 / 116 / 13,817 (61%), 11 / 88 / 8,202 (32%) | 2.4k |
| pointer | 388 | 11,313 | 1.45 MB | 128 | 56 | 16 / 120 / 9,371 (68%), 16 / 84 (20%) | 2.3k |
| recurse | 636 | 17,392 | 2.20 MB | 126 | 86 | flat: top region 10.6% | 73.3M |
| sort | 430 | 12,879 | 1.65 MB | 128 | 63 | 16 / 85 / 9,649 (31%), 16 / 67 / 19,661 (25%) | 121.2M |
| strings | 385 | 11,412 | 1.45 MB | 127 | 57 | 6 / 42 / 4,523 (38%) | 63.0M |
| lua | 2,024 | 37,668 | 5.27 MB | 140 | 160-225 | flat: top region 3.5% | 132.5M |
| sqlite | 3,899 | 141,898 | 19.3 MB | 136 | 607-745 | flat: top region 2.1% | 56.4M |

- Loops that fit in 16 blocks are inside one region (hash, interp, matrix, pointer, lz77
  hot loops: `loop_inside=true`, `dispatcher_entries=1`, one dispatcher entry per hot
  region, millions of iterations inside). The dispatcher is entered ~400-900 times per run.
- Calls and returns cross regions on every call: recurse/sort/strings/lua/sqlite each take
  56M-132M chained indirect exits (call-return pairs). Chain hit rate is 99.99%+, so no
  dispatcher involvement, but every boundary costs a region epilogue + chain probe +
  region prologue (see section 3).
- T0 fallbacks: 0 steps in the kernels, 4 in lua, 169 in sqlite (lift refusals: SIMD,
  conditional-compare flag image, MRS). Helper calls (`step_trampoline`/native SVE): 0.
- Code bloat: ~130 bytes of x86 per guest instruction (T1 is a small fraction of this).
  Compile throughput is ~5-6 MB x86/s, i.e. 50-85 ms fixed in every kernel run and
  0.16-0.75 s in the apps.

## 2. Where time goes (sampler, % of process CPU time)

| prog | T2 code | Rust called from T2 code (guard thunk) | dispatcher | lift + compile | T0 fallback | syscall |
|---|---|---|---|---|---|---|
| hash | 96.2 | 0.0 | 0.1 | 3.7 | 0 | 0 |
| interp | 92.2 | 0.1 | 0.1 | 7.4 | 0 | 0.1 |
| lz77 | 93.1 | 0.0 | 0.2 | 6.4 | 0 | 0.2 |
| matrix | 94.3 | 0.0 | 0.4 | 5.3 | 0 | 0 |
| pointer | 89.9 | 0.0 | 0.4 | 9.7 | 0 | 0 |
| recurse | 93.7 | 0.0 | 0.1 | 5.7 | 0 | 0.5 |
| sort | 91.9 | 0.0 | 0.4 | 7.6 | 0 | 0.1 |
| strings | 94.6 | 0.0 | 0.2 | 5.2 | 0 | 0 |
| lua | 22-28 | 65-74 | 0.2-0.4 | 3.5-7 | 0 | 0.1 |
| sqlite | 26-31 | 40-53 | 0.7-1.0 | 20-28 | 0 | 0.4 |

Findings:
- Dispatcher, syscalls, T0 fallback and helpers are noise (<1%) everywhere.
- Compile time is 4-10% of a kernel run (it is ~15-25% of what T1 needs for the whole
  run) and 5-28% of the apps. It matters but is not the main gap.
- **Guard thunk**: `probe_thunk` (rox_t2::guard, a Rust function doing a VMA lookup, a
  1-byte read/write-back and a cache fill) is called on every access that misses all 4
  cached ranges. lua: 156.7M calls, every one a miss that walks and refills the cache
  (walks == calls == fills), about 15 ns each. sqlite: 65.8M calls. The kernels call it
  <10k times (their working set fits in 4 VMAs). A real program touches stack, heap
  (brk/mmap), .data/.bss, libc data, rodata, several mmaps: more than 4 VMAs per access
  kind, so a 4-way MRU cache is thrashed round-robin.

## 3. Code quality

Same hot loop, hash kernel (SHA-style CRC byte loop, `0x400860`, 7 guest insns):

```
guest:  ldrb w0,[x3,x1]; add x1,x1,1; eor w0,w0,w2; ubfiz x0,x0,2,8;
        ldr w0,[x13,x0]; eor w2,w0,w2,lsr 8; cmp x1,#0x40,lsl 12; b.ne
T1 (14 x86 insns, 2.0/guest insn, 1 state load):
  movzx ebx,[r14+r12]; add r12,1; xor ebx,r13d; and rbx,0xff; shl rbx,2
  mov rax,[rdi+0x68]; mov ebx,[rax+rbx]; mov ecx,r13d; shr ecx,8
  mov r13d,ebx; xor r13d,ecx; cmp r12,0x40000; je exit; jmp top
T2 (43 x86 insns, 6.1/guest insn):
  mov rcx,rbx; lea rcx,[r13+rcx]                ; address
  mov rax,[rsp+0x1c30]                          ; guard pointer reloaded from stack
  mov rdx,rcx; sub rdx,[rax+0x20]; cmp rdx,[rax+0x28]; jae slow   ; probe (2 loads)
  movzx r15,byte [rcx]; add rbx,1
  mov [rdi+8],rbx                               ; x1 written through to CpuState
  xor r15d,r12d; movzx r15,r15b; shl r15,2
  mov [rdi],r15                                 ; x0 written through (dead next insn)
  mov rcx,r15; lea rcx,[r14+rcx]; <same 6-insn probe>; mov r15d,[rcx]
  mov [rdi],r15                                 ; x0 again
  mov r12d,r12d; shr r12,8; mov r12d,r12d; mov rax,r12; mov r12,r15; xor r12d,eax
  mov [rdi+0x10],r12                            ; x2 written through
  mov ecx,0x40000; cmp rbx,rcx; lahf; seto cl; movzx eax,ah; movabs rdx,tbl
  mov eax,[rdx+rax*4]; movzx ecx,cl; or eax,ecx; shl eax,0x1c
  mov [rdi+0x108],eax                           ; NZCV materialised and stored (dead in loop)
  cmp rbx,0x40000; jne top                      ; and the compare is done again for the branch
```

Per guest instruction in that loop: 5 stores to CpuState (x0,x0,x1,x2,NZCV), 4 memory loads
for the two probes (plus 2 guard-pointer reloads from the stack), 2 self-`mov r32,r32`, 1
redundant `cmp`. 22 of 43 instructions are probe + flag materialisation.

Pointer-chase loop (`0x400624`, 8 guest insns incl. `csel ls` and `ldp`): T1 = 14 x86 insns
(native flags kept in EFLAGS, `sahf` restore, registers homed); T2 = ~65 x86 insns per
iteration (8.1/guest insn), including an NZCV round trip through memory:

```
mov [rdi+0x108],eax        ; store packed NZCV
mov r15d,[rdi+0x108]       ; ...then read it straight back for the csel condition
shr r15d,0x1c
...
mov eax,0xf3f3; shr eax,cl; and eax,1   ; condition 'ls' evaluated by bit-mask lookup on packed NZCV
```

and one probe (6 insns, 2 memory operands, plus a stack reload of the guard pointer) per
load.

FP/SIMD (matrix, hash message schedule): V values are untyped i128 SSA values that have
**no XMM home**; the allocator only has 5 GPR homes (rbx, r12-r15). Every vector or FP
value lives in a stack slot and every op is load-op-store:

```
; ldr d1,[x0]   -> 11 x86 insns where T1 emits 1
mov rsi,[rcx]; mov rax,rsi; vmovq xmm0,rax; vmovdqu [rsp+0x400],xmm0
vmovdqu xmm0,[rsp+0x400]                       ; reload the value just stored
vmovdqu [rdi+0x150],xmm0; vmovdqu [rdi+0x440],xmm0   ; V state AND a second (Z) state copy
; add v,v,v (hash)
vmovdqu xmm0,[rsp+0x560]; vpaddd xmm0,xmm0,[rsp+0x4e0]; vmovq xmm0,xmm0; vmovdqu [rsp+0x4c0],xmm0
```

Other facts: frames are 1.5-7 KB (`sub rsp,0x1c38`: one stack slot per SSA value, no slot
sharing); each region prologue loads the live-in guest registers from CpuState (~14 loads and
~9 stack stores in a typical region) and each exit stores them back; a chained
call/ret boundary is ~36 prologue insns + ~15 insns of dispatch-table probe (hash, imul,
tag compare, load, test, `lea rsp`, `jmp rax`) + a locked-free but dependent
`add [r11+0x100000],1` hit counter + exit stores; the probe thunk itself has a
store-forwarding stall (byte store + overlapping qword store, then a qword load of the same
slot).

Sampled instruction mix inside T2 code, by category of the instruction under RIP (skid
makes this approximate; it over-attributes to flag/probe code that follows slow loads):

| prog | spill stack | CpuState ld/st | flag materialise | guard probe | chain/exit | zext movs | other (work + reg moves) |
|---|---|---|---|---|---|---|---|
| hash | 47% | 7 | 5 | 1 | 0 | 3 | 36 |
| interp | 0 | 11 | 28 | 14 | 0 | 1 | 45 |
| lz77 | 2 | 8 | 46 | 5 | 1 | 1 | 36 |
| matrix | 37 | 19 | 2 | 6 | 0 | 0 | 36 |
| pointer | 2 | 44 | 27 | 5 | 0 | 0 | 22 |
| recurse | 3 | 11 | 16 | 22 | 6 | 1 | 41 |
| sort | 4 | 14 | 32 | 12 | 4 | 0 | 33 |
| strings | 14 | 12 | 18 | 6 | 2 | 0 | 47 |

Only 22-47% of samples are on instructions that do the guest's actual work.

## What each cost is worth (measured)

Kill-switch experiments (wall ms, T2, checksums equal):

| switch | hash | interp | lz77 | matrix | recurse | sort | strings | pointer |
|---|---|---|---|---|---|---|---|---|
| baseline | 1442 | 676 | 933 | 1000 | 1470 | 808 | 1085 | 555 |
| `ROX_T2_NOGUARD=1` (no probes) | 1477 | 546 | 1193 | 927 | 964 | 717 | 1000 | 597 |
| `ROX_T2_DIAG_NOFLAGS=N` (no NZCV store after start-up) | 1377 | 662 | 887 | 1020 | 1470 | (breaks) | 1095 | (breaks) |

- Probes inline: -34% recurse, -19% interp, -11% sort, -9% matrix, -8% strings, 0 hash and
  pointer, +25% lz77 (alignment/branch noise; it re-ran at 1.16 s). Mean about -10%
  on the suite; and the thunk behind them is the dominant cost in the apps.
- NZCV stores: only -5% hash, -5% lz77, -2% interp, 0 elsewhere. Flag materialisation
  looks bad in the listing (9 extra insns) but is not the bottleneck by itself; these
  loops are bounded by dependent state/stack store-load traffic and total uop count.

## 4. Is T2 compiled from T1 profiles?

No. T2 is independent of T1 (`run_t2_with_persona` in crates/rox-cli/src/lib.rs). With
`ROX_T2=1` T1 is not running at all. On the first dispatcher visit to any entry PC, the
dispatcher calls `lift_region` (guest bytes -> SSA, up to 16 blocks, no profile) and
`compile_verified_function`, caches the region by entry PC, and runs it. There is no
cold threshold (T1 translates after `T1_COLD_VISITS = 4` visits; T2 compiles everything on
visit 1), no hotness counter, no tiering and no T1 code to keep running: every cold
start-up block costs a full SSA compile (~140 µs average, 55-85 ms per process, 160-745 ms
for the apps). Only pages that are writable are refused (executed one step in T0).
Regions are never recompiled, there are no loop-header counters and no profile-driven
register homes (T1 has `ROX_T1_REMAP`, T2 has nothing like it).

## Ranked causes

Percentages are shares of T2's slowdown vs T1 (suite geomean 2.6x; for the apps 9.5-11.8x).
They are estimates from the experiments above, not additive to the decimal.

| # | cause | suite | apps | evidence |
|---|---|---|---|---|
| 1 | Per-access guard probes; 4-way range cache thrashes in real programs and calls a Rust thunk that does a full lookup every time | ~10% of T2 time (up to 34% recurse) | 65-74% lua, 40-53% sqlite (157M / 66M thunk calls, 15 ns each) | NOGUARD run times; thunk counters; sampler |
| 2 | Write-through of every guest register def to CpuState + only 5 allocatable host registers (rest in 7 KB stack frames); no loop-carried homes | ~25-30% | ~25% | 5 state stores per 7 guest insns; spill+state samples 14-60% |
| 3 | FP/SIMD values have no XMM home; every op is stack load-op-store, plus a second Z-state copy | hash, matrix, strings: 35-50% of their time; ~10-12% of the suite | n/a measured | spill_stack samples 47/37/14%; `ldr d` = 11 insns |
| 4 | Call/ret = region boundary: prologue loads live-ins, exit stores them, ~15-insn chain probe, hit counter RMW | recurse/sort/strings: ~15-25% of their time | lua/sqlite: 56-132M crossings | indirect_exits; prologue 36 insns |
| 5 | NZCV materialised and stored on every flag-setting insn, cond read back from memory, compare done twice | ~2-5% as measured (more in `csel`-heavy loops: pointer) | small | NOFLAGS run; pointer loop listing |
| 6 | Lift + compile of every region on first visit, ~130 B x86 per guest insn | 4-10% | 5-28% (sqlite 0.6-0.75 s) | sampler; 55-85 ms per run |
| 7 | Redundant `mov r32,r32`, double compares, unshared stack slots, store-forward stall in the thunk | ~2-3% | in #1 | listings |
| - | Dispatcher, T0 fallback, helper calls, syscalls | <1% | <1% | sampler; counters (0 helper calls) |

## Implications for the backend rebuild

1. Replace the page-probe with something that costs ~0 on the hit path and never takes a
   per-access call: reserve the guest address space (identity map + SIGSEGV recovery, as
   T1 already does) and drop the thunk from the hot path; this alone is >2x on lua/sqlite.
2. Keep guest registers in host registers across a region and write back only at exits
   (the V-register "lazy" scheme already in the lifter generalised to GPRs), and allocate
   XMM homes for V/FP values.
3. Do not end a region at call/return: keep call targets inside the region or give
   chained entry a register-passing convention so a boundary is a `jmp`.
4. Tier: compile T2 only for hot loops/functions (T1 profile or counters), not on first
   visit; that removes most of the 50-750 ms compile cost and the code bloat.
5. Keep NZCV in EFLAGS and materialise lazily at exits (T1 already does).

## Instrumentation added (all env-gated, off by default)

- `ROX_T2_STATS=1`: SIGPROF sampler + phase split + per-region facts + hottest regions +
  thunk counters + helper call counters, printed at exit (crates/rox-cli/src/t2prof.rs).
- `ROX_T2_DUMP=<dir>`: raw x86 of every region (`r<id>_<guestpc>.bin`) and
  `samples.txt` (`<region id> <hex offset>` per sample inside T2 code).
- `ROX_T1_PERFMAP_DIR=<dir>`: where `ROX_T1_PERFMAP` writes (was hard-coded to /tmp).
- `ROX_T2_NOGUARD=1`, `ROX_T2_DIAG_NOFLAGS=N`: measurement-only (the latter is unsound for
  guests that read NZCV across a region boundary, e.g. sort/pointer break).
