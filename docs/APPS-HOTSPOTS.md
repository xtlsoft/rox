# Real-app hotspots: where T1 / T2 lose time on the Alpine apps (main v21291)

Method: `cargo build --release`, `ROX=target/release/rox tools/bench/apps.sh --engines native,t1,t2 --runs 3`
(note: apps.sh defaults to target/debug, so ROX= is mandatory; the harness adds ~12 ms of
`date`/pipe/sha256sum overhead to every row, so native CPU time is 140 / 190 / 170 ms for
lua / sqlite / sh, not 153 / 203 / 186). No HW counters, so: a ptrace RIP sampler
(`samp2.c`, 100 us period, ~1900 samples/run, user mode only; `sys` time is <= 20 ms in every run)
joined with `ROX_T1_PERFMAP` block maps (`attr3.py`, `gfunc.py`, `term.py`, `showblk.py`, kept in
`/home/ubuntu/repos/rox/target/prof-tools/`), `strace -c`, per-section Lua timers, `ROX_T1_COLD`,
`ROX_AOT_DUMP/CACHE` A/B runs, and one temporary dispatcher-visit histogram (reverted).
Percentages are estimates (+-3 points); sampling perturbs wall time but not the proportions much.

## 1. Overview (median ms, apps.sh, includes the 12 ms harness overhead)

| app | native | T1 | %nat | T2 | %nat | where the T1 gap goes (sampled share of T1 time) |
|---|---|---|---|---|---|---|
| xz | 225 | 364 | 62 | 305 | 74 | 95% translated code, 3% translation, 2% libc/host |
| zstd | 42 | 58 | 72 | 56 | 75 | too short (startup + translation dominate, ~25 ms of 58) |
| gzip | 121 | 131 | 92 | 133 | 91 | 94% translated code |
| bzip2 | 312 | 498 | 63 | 500 | 62 | 97% translated code (two functions: sort + MTF/huffman) |
| lua | 153 | 277 | 55 | 278 | 55 | 90% code, 6% translation, 3% host libc, startup 15 ms |
| sqlite | 203 | 267 | 76 | 269 | 76 | 71% code, 15% translation, 9% host libc/syscalls, 2% T0, ~5% dispatcher |
| sh | 186 | 278 | 67 | 258 | 72 | 96% code, 2.5% translation |

Per-component split for the three requested apps (ms of the T1 run; "extra" = T1 minus native CPU):

| component | lua (T1 277) | sqlite (T1 267) | sh (T1 278) |
|---|---|---|---|
| startup (rox init, ELF load, musl ld.so dyn-link; empty program = 15 / 14 / 10 ms vs native 3) | ~14 | ~11 | ~8 |
| translation (blocks x ~5-9 us; 2109 / 4583 / 1061 blocks) | ~10 (part of startup) | ~25-40 | ~5 |
| dispatcher round trips (`executed_blocks` 4.8k / 325k / 2k) | ~0 | ~15-20 (308k of them from one BLR site) | ~0 |
| T0 cold steps (`cold_steps` 53k / 148k / 27k; threshold 4 visits) | ~3 | ~10-15 | ~3 |
| syscalls / rox-linux-user (host syscalls: 590 / 4300 / 400) | <1 | ~5-8 (975 pread + 972 pwrite + 984 spurious FIONREAD ioctls + 730 mmap) | <1 |
| helper calls / T0 fallbacks (`t0_steps` 0 / 51 / 0; only `dmb ish`, `mrs fpcr`) | 0 | ~0 | 0 |
| translated code: native-equivalent work | 140 | ~190 | ~170 |
| translated code: excess over native (code quality) | ~110 | ~0-10 (sqlite JIT'd code runs ~ native speed) | ~90 |

So the three apps are two different problems:
* lua and sh (and xz/bzip2): the gap is the quality of the translated code, concentrated in calls,
  returns and PLT/indirect branches (this doc, causes 1, 2, 4) plus the known unhomed-GPR/flag costs.
* sqlite: translated code is already ~native; the gap is rox runtime cost: translating a 1.6 MB
  static binary, 148k T0 cold steps, and 308k dispatcher round trips (cause 3).

Lua by section (os.clock inside the script, ms): native / T1 / T2 =
fib(30) 28/45/47, table fill 8/16/15, **sort(400k) 96/170/167**, gmatch+format 10/18/20.
The sort alone is 60% of the lua gap (74 of 124 ms); T2 changes nothing.

## 2. Hottest guest code (T1, sampled)

stripped binaries: only musl and liblua export names; the rest is by 4 KB region.

* lua: liblua `lua_geti` 8.8%, `lua_compare` 5.1%, `lua_seti` 4.8%, `lua_type` 2.7%, `lua_settop` 2.0%
  (all reached from `table.sort` through `bl X@plt`), ltablib sort code (liblua+0x2d000) 14%,
  luaV_execute (liblua+0x7000..0xa000) ~20%, musl memcpy 1.8%. Terminator mix of the sampled
  blocks: `bl` 15%, `br x17` (PLT thunk) 10%, `ret` 6.4%, `br x0` 4.8%, i.e. 37% of the time is in
  blocks that end in a call / return / indirect jump. Static host-insns per guest-insn (weighted by
  samples, includes the 1 entry-stub call per block): lua_geti 10.0, lua_settop 12.5, lua_type 10.7,
  lua_compare 6.4, lua_seti 7.7, PLT thunk 134 B for 4 guest insns (~30 host insns: adrp/ldr/add + 12-insn
  hash lookup + `jmp rax`), average 6-8.
* sqlite: sqlite3 +0x8a000 (VDBE / btree, 13%), +0xf6000 (10%, 10.4 host/guest), memcpy 1.8% (14 host/guest);
  the rest is spread thin (hundreds of small functions). 29% of samples are outside translated code.
* sh (busybox ash): ash eval/arith (busybox+0x5c000) 21%, +0x5b000 7.7%, musl strcspn 6.5%, musl malloc/free
  region (+0x59000, +0x22000, +0x29000) ~11%, memset 1.6% at 18 host/guest (NEON `stp q`), 32% of the time is in musl.
  host/guest 4.4-9.3 per region.
* bzip2: two functions: +0xf000 82% (5.4 host/guest, the block sort), +0xe000 12% (2.5).
* xz: 73% in one lzma match-finder/encoder region (+0x4f000), 17% in the next 4 KB; blocks are too long for
  the 256-byte guest-length estimate, so no ratio.

## 3. Ranked causes (estimated share of T1 time on the app named; fix; where)

1. **Call / return / PLT machinery** - lua ~18% (about 50 ms of the 74 ms sort gap), sh ~8%, bzip2/xz 2-3%.
   `bl` = x30 store + 6-insn shadow-stack push (depth load, cmp 0x40, store, lea, store) + host call (~14
   insns vs 1); `ret` = x30 reload + depth/top compare + host ret (~11, preceded by flag packing);
   a PLT call = `bl` + `adrp/ldr/add/br x17` thunk = full IndirectMap probe (shr, imul, and, 2 table loads,
   cmp, test, `jmp rax`) ~ 12 insns and 2 dependent loads, executed ~45M times in `table.sort`
   (liblua is not -Bsymbolic, so every `lua_*` call inside the library goes through its own PLT).
   Fixes (crates/rox-t1/src/compiler.rs):
   (a) `Op::BranchReg` (line ~9300) when the register came from `ldr xN,[got]` in the same block (PLT shape)
   or any GOT slot already resolved at translation time (musl binds eagerly): emit
   `cmp target, imm; jne slow; jmp <chained block>`, i.e. an inline cache with a direct chain; saves ~9 insns and
   the table loads per PLT call. (b) fold the 4-insn PLT thunk into the caller's `bl` block (translate through
   the thunk when the callee block is a single `adrp/ldr/add/br`). (c) `emit_paired_ret` / BL push: drop the
   depth<=0 and `cmp 0x40` checks by guarding the shadow stack with a guard page / by sizing it to the
   host stack; keep x30 in a host reg across the callee (see T1-HOTSPOTS.md fix 2).
2. **Per-block unhomed GPR / flag traffic in short libc-style and API functions** - lua ~10-12%, sh ~15%, sqlite
   (its 190 ms of code are already near native), bzip2 ~25-30% (two hot functions at 2.5-5.4 host/guest).
   Same causes as docs/T1-HOTSPOTS.md (x5..x18, x21..x30 live in CpuState; `lahf;seto;mov word[rdi+0x108]` before every
   exit; STP/LDP of unhomed pairs = 4 insns). `lua_geti`: 12 guest insns -> 120 host. Fix: value_cache (off by
   default) for ALU temporaries; one `movups` for adjacent unhomed STP/LDP pairs; no flag pack on exits whose
   successor is known flag-neutral (crates/rox-t1/src/compiler.rs `prepare_exit_flags`, `flags.rs`).
3. **BLR returns always miss the shadow stack -> one dispatcher round trip per indirect call** - sqlite ~6-8% (15-20 ms);
   anything that calls through function pointers (qsort comparators, sqlite mem methods, vtables).
   `ROX_T1_FALLBACKS` + a temporary histogram showed 308,308 of sqlite's 325,651 dispatcher visits are the single
   PC 0xc77ac, the instruction after `blr x3` (x3 = `sqlite3Config.m.xMalloc`, called per allocation). In
   `Op::BranchLinkReg` (compiler.rs ~9306) the comment says a BLR "cannot be paired": it writes x30 but never pushes
   the shadow stack, so the callee's `emit_paired_ret` finds depth==0 / a mismatched top and takes the slow exit,
   which misses the IndirectMap and leaves translated code every time. Fix: BLR = push link, IndirectMap probe,
   host `call rax`; on a miss, dispatcher entry with the link pushed (same protocol as `BranchLink`, so the return
   hits the fast path). Also print `chain_hits/chain_misses/indirect_exits` in the `ROX_JIT_VERBOSE` line
   (computed in `finish_stats` but absent from the printed JitStats), so this shows up without a debugger.
4. **T2 never sees the steady state; and cannot cover call-heavy code** - affects T2 only (lua 0 gain, sqlite 0,
   sh +5 points, xz +12). `ROX_T2_STATS`: `windows=1` in every app: the single 1M-entry profile window closes
   during startup, `rearm_due(stats.translated)` never fires because the hot phases translate nothing new, so
   the lua sort phase, the sqlite VDBE and the bzip2/gzip loops are never profiled (window_cover: lua 11%, sqlite 11%,
   xz 3%, sh 44%; the >100% on bzip2/gzip is an estimator bug in `window_insns`). Promoted regions: 4 / 4 / 6;
   blockers are BranchLink, Ret and BranchReg (tier.rs `default_planner` refuses anything with a call), and
   `low-trip`/`no-back-edge` for the rest. Fix: re-arm the window on a timer / every N dispatcher exits (tier.rs
   `Tier::rearm_due`, lib.rs ~1584) instead of only on new translations, and let the planner include
   call+return pairs (inline small callee, e.g. the PLT thunk and lua_geti-sized leaf functions).
5. **Translation + cold T0 stepping for large binaries** - sqlite ~12-15% (25-40 ms), lua ~4%, sh ~2%. 4583 blocks
   at 5-9 us (`decode_block_into`, `FlagAnalysis::summary`, `DecodeCache::lookup`, `Compiler::emit_body` lead
   the rox-side samples); 148k cold T0 steps (`T1_COLD_VISITS`=4). Measured: `ROX_T1_COLD=1` +18 ms (8290
   blocks), =16 -10 ms on sqlite but +0..+15% on xz/bzip2/sh (noise-level, not a lever). The persistent cache is
   no help today: **`ROX_AOT_CACHE` with a cache dumped from sqlite3 segfaults rox** (trivial `select 1;` too; libreadline and libncursesw
   deferred images, 26 deferred blocks; reproduce: `ROX_AOT_DUMP=f` then `ROX_AOT_CACHE=f` with
   `ROX_JIT=1 rox run sqlite3 :memory:`), and for lua importing 3797 blocks costs as much as translating 2109
   (272 vs 270 ms; empty-lua 15.0 -> 13.5 ms): import is not cheaper than compile. Fix: crash in rox-aot deferred-image
   publish (crates/rox-aot, lib.rs ~1660-1720); make import lazy per page rather than eager validation of every block.
6. **Startup: ~10-15 ms fixed per process** (empty `lua -e ''` 15 ms, busybox true 7 ms, native 3 ms) - 5% of these
   short apps, and the whole of zstd's gap. About 7 ms is rox init before the guest runs (4 GB + 8 MB reservations,
   cache mapping, `/proc/sys/kernel/core_pattern` read, ld.so mapped twice), the rest is translating musl's
   dynamic linker (~1000 blocks). Fix: lazy cache mapping, one ld.so map, warm shared-image cache for musl.
7. **Spurious `ioctl(FIONREAD)` after every guest read/pread** - sqlite ~1% (984 extra syscalls, ~3 ms). `note_read_consumed`
   (crates/rox-linux-user/src/syscall.rs ~3359) does `host::fionread` for every read even when no epoll fd exists.
   Fix: return early when `fds` has no Epoll object (cheap check done before the ioctl). pread64/pwrite64 also copy
   through a temporary Vec (`read_bytes`) - fine at 4 KB.
8. **musl NEON mem*/str* at 10-18 host/guest** - sh ~2%, sqlite ~2% (memcpy 14, memset 18): vregs live in CpuState;
   same fix as T1-HOTSPOTS.md item 4 (xmm-resident v-regs, `movq` for `fmov x,d`).

Not causes (measured): syscalls/kernel time (sys <= 20 ms), mmap/munmap (sqlite 732/377 host calls vs 349/332 native,
1 host call per guest call), SMC/page protections (`invalidations` 0 in lua/sqlite/sh T1; T2 86 blocks / 1 invalidation
once at region install), atomics/exclusives (sqlite `dmb ish` -> 51 T0 steps total), T0 fallbacks (<= 51 steps),
block-cache misses (translated blocks stay < 10k), cold-tier threshold (+-5% noise), PERFMAP overhead (273 vs 275 ms).

## 4. Order of work (expected gain on the apps)

1. BLR pairing (sqlite -6..8%, general win for function-pointer code): small, local to compiler.rs.
2. PLT/GOT inline cache + thunk folding (lua -8..10%, sh -2%): small-medium.
3. Fix `ROX_AOT_CACHE` sqlite crash, then make the cache cheaper than translation (sqlite -8..10%, startup -3 ms).
4. T2 re-arming window + call-aware planner (lua/sqlite T2 from 0 to the xz-like +12 points).
5. Remaining unhomed-GPR/flag work per T1-HOTSPOTS.md (lua/sh/bzip2 -10%).

## 5. Follow-up (CODEGEN_VERSION 26): indirect probes per site, call frames on the host stack

Per-site log of every indirect probe in lua (temporary `(site, target)` trace, 18.0M records):
* **98.9% (17.8M) is one site**, liblua+0x1d534, the `br x0` that ends luaV_execute's shared opcode
  dispatch (`ldr x0,[tbl,x1,lsl #3]; br x0`, reached by a direct branch from every handler, so it is a
  one-instruction block): 26 targets, the top four 15% each, 98% of executions change target. Megamorphic by
  construction; an inline cache cannot help.
* 0.3% is ltablib's `br` jump table (18 targets); every other site is <= 20k executions and monomorphic
  (seven sites with 1-3 targets). Returns and function-pointer calls do not show up: `ret` pairs, `blr` pairs,
  PLT `br x17` takes the GOT guard. `table.sort` executes no indirect probe at all.

So the probe itself was made cheaper instead of adding per-site caches: 16-byte `(tag, entry)` slots (one
cache line and page per probe), index = `pc & 0x3fffc` (no `shr`/`imul`; one site's targets land on
neighbouring slots), no entry test (an empty slot's tag cannot match), `jmp [slot+8]`: 6 instructions and one
dependent load instead of 10 and two. Lua fib/fill sections -5% / -9%, suite `interp` -5%.

The sort gap is call overhead. A microbenchmark of the T1 call/return shape (lua `index2value` body) gave
1.21 ns per call with the depth-counter shadow stack, 0.94 ns with the link pushed on the host stack
(`push link; call` / `cmp x30,[rsp+8]; jne; ret` / `lea rsp,[rsp+8]`) and 0.79 ns with no check at all, so
pairing now uses host-stack frames (7 fewer instructions and one fewer store per call/return pair; the root
prologue pushes a root frame so a return needs no "is a call pending" test). Lua -6%, sqlite -3%, sh -3%,
recurse -5%.

Measured and dropped: a deeper frame limit (1024: recurse +9%; 16: recurse -3% but sqlite +2%; 64 kept),
`lea`/`mov imm` template peepholes (noise; the one-instruction chain padding is kept but also noise: eliminated moves and nops are free on
this host), extra direct jumps (0.05 ns each in the microbenchmark, so folding the PLT thunk or the
call-continuation jump is worth ~1% each at best), `lahf; seto; mov` (free in a microbenchmark; the samples
that pile up on it are branch-target skid).

## 6. Follow-up (CODEGEN_VERSION 43): call density, leaf calls translated in line

Method: `perf record -e cpu-clock` (5 kHz) joined with the `ROX_T1_PERFMAP` block dump
(`ROX_T1_PERFMAP_DIR` keeps the pair out of /tmp), a temporary per-site execution counter in
the paired-call and probe templates, and interleaved A/B on user+system CPU time (the host was
shared, wall time is too noisy). Main v23382, T2 tier, code cache off.

**Calls are the unit of cost.** Paired `BL` executions per run and the share that goes to a
leaf (a callee whose first decoded block ends in `RET x30` within 16 instructions):

| workload | paired `BL` | leaf share | unpaired returns | other indirect |
|---|---|---|---|---|
| lua work.lua | 79 M in ~210 ms of translated code | 48% (38 M, almost all `index2value`) | 4 k | 17.9 M (`luaV_execute` dispatch) |
| lua table.sort only | 265 M in ~550 ms | 37% | 6 k | 32 M |
| busybox sh loop | 68 M | 23% | 1 k | 1 M |
| sqlite | 20 M | 15% | 21 k | 12.8 M `BR` (VDBE), 9.5 M `BLR` |
| suite recurse | 73 M | 0 | 14.2 M, all at `ack`'s `ret` beyond 64 frames | 0 |

One call every 2-3 ns of translated code in lua and sh: at ~1 ns for a paired call/return with
its link traffic (against ~0.4 ns natively) the call sequence is a third of lua's run time.
Returns pair almost perfectly outside deep recursion, and indirect dispatch is not the gap
(the suite's `interp` is at native speed).

**What was done: `T1Config::inline_calls`** (CLI default, `ROX_T1_INLINE_CALLS=0` to disable).
A block that ends in a direct `BL` to a leaf of at most 20 instructions is translated with the
callee in line, as a region built by `T1::compile` itself (`compile_inlined_call`): the `BL`
only writes `x30`, the callee's forward branches stay inside or become side exits, and its
`RET` is a jump to the continuation's chain exit, proven by a constant propagation of `x30`
over the region (a callee that writes `x30` keeps the compare of `LeaveKind::Guard`). Gone per
inlined call: the link push, the frame-limit check, host `call`/`ret`, the `x30` reload and
compare, the callee's flag pack before its return, and one block boundary. Two details
matter:

* A side exit out of the inlined callee reaches code that ends in `RET x30` with no frame
  pushed for it, so it would return through the shadow-map probe at a site every caller
  shares. It is made as the paired call the inlining removed (`emit_side_call`: push the link,
  host-call the block the exit reaches, continue at the link). lua's `index2value` takes that
  exit for every negative stack index.
* To the dispatcher the result is an ordinary block: `guest_bytes` covers the calling block,
  `compile` hands the same block back when asked again, and the callee's words are covered by
  the callee's own block, which is translated first and recorded as embedded, so whatever
  drops it (a write, an unmap, a breakpoint, a retranslation) drops every region that inlined
  it through the closure that already drops the callers of a paired call.
* Nothing is inlined while an entry-profile window is open: the tier-up plans from per-block
  entry counts, and with the callee never entered a hot loop around a leaf call looked as if
  it had no back edge (`plan:no-back-edge`, the loop region lost). The window's hot blocks are
  translated again when it ends and inline then. Counting for the callee at the call site
  (and charging the window's budget there) kept the tier-up intact too, but was no faster
  and cost sqlite 0.4% in start-up translation.

Measured (user+system CPU, interleaved against the kill switch, 7-15 runs): lua -5% to -7%
(`table.sort` alone -4.5%), busybox sh -1.8%, sqlite +-0.5%, recurse and the rest of the suite
and apps within +-1%. That moves lua from 60% to about 63% of native; the +15% the lane asked
for on lua and recurse is not there, for the reasons under "Where the rest of the gap is".

Cost: about 5% more translation time and 6% more code on lua. The persistent image formats
hold no regions, so with the transparent code cache warm these blocks (216 of lua's 2100) are
translated again in every run, 3 ms that the 5% gain still covers; `ROX_AOT_CACHE` /
`ROX_AOT_DUMP` runs keep inlining off.

**Measured and dropped** (CPU time, interleaved, 5-7 runs):

* *Recycling the paired frames at the limit* (forget all 64 and keep pairing the newest calls,
  like a hardware return stack, instead of leaving the calls beyond the limit unpaired):
  `ack`-shaped recursion +15%. Beyond the limit a call is a `jmp` and a return a predictable
  indirect jump with no stack traffic at all; pairing every call makes each `ret`'s link
  compare a coin toss while the recursion unwinds.
* *The frame limit itself*: 16 / 24 / 32 instead of 64 gave recurse -3.0% / -2.1% / -1.8%
  and 128 gave +3.0% (the host's return-address stack is shorter than 64, so the oldest
  frames mispredict when deep recursion unwinds); lua, sqlite and sh did not move. Left at
  64: nothing else in the set runs deeper than a few frames between dispatcher entries, so
  the set cannot show what a lower limit costs a program that does.
* *A home for `x30` or `x29`* in `r10` (`ROX_T1_EXTRA_HOMES=30:10`): a call-only
  microbenchmark -4%, `ack` -14%, recurse -1.5%, sh -2.5%, lua and sqlite 0, xz and bzip2 +3%
  (the value cache and the region allocator lose `r10`). Taking `x4`'s home instead is within
  noise on everything but the microbenchmarks. A home that costs nothing needs a register
  that is free today: `rsi`, if the call frame is addressed off `rdi` (or `fs`).
* `ROX_T2_FUNC=all`, `ROX_T2_REARM_ALWAYS=1`: 0 to +4% (worse), as before.
  `ROX_T1_ABI_RETURN_FLAGS=1` and `ROX_T1_POLL_MASK=0`: 0 on recurse, lua and sqlite.

**Where the rest of the gap is.** Not in the control-flow templates any more:

* *Outside translated code.* Sampled share of the run that is not translated code: sqlite 49%
  (translation 41-54 ms for 4862 blocks, 145 k cold interpreter steps, page faults), lua 16%,
  recurse 10%. For sqlite the translated code alone (125 ms) is faster than the native run
  (190 ms); its whole gap is start-up and translation, which the code cache removes on the
  second run and the benchmark deliberately does not.
* *Unhomed registers.* Sample attribution by host instruction on recurse: stores to
  `CpuState` 21-25%, guest stack traffic 10%, call/return instructions 3-8%, flag packs 3%.
  glibc's malloc/free (40% of recurse) runs at 2.1x native with no call overhead to speak of:
  `x5`..`x18` and `x21`..`x28` live in memory. On lua extra homes do not help either way
  (`x21`, `x26`, `x27`, `x28` in `r10`: -2% to +4%).
* *Native is not a clean yardstick for recurse*: a third of the native run is kernel time in
  page faults of the allocator's trim/grow cycle (546 of 1623 samples) that rox's `brk` does
  not pay; user time alone is 59% of native, per function `ack` 80%, malloc/free 48%, the
  small recursive functions 44%.

Next, in order of expected gain per call: free `rsi` for an `x30` home; verify the link at
the landing pad instead of pushing it (`mov [x30], imm; call` / `ret` / `cmp [x30], imm`),
which needs a root-level test in the return so that unpaired returns keep their own probe
site; make call-inlining regions replayable from the code cache; fold the PLT thunk into the
calling block (one jump per library call).

## 7. Follow-up (CODEGEN_VERSION 45): `rsi` freed, a home for the link register

**What changed.** The invocation's call frame no longer has a host register. `call_block`
installs the frame's address in `CpuState::jit_frame` around every entry into translated code;
the two words the call and exit paths touch on every paired call (`host_sp`, `host_limit`) and
the indirect table base moved into `CpuState` itself (`jit_host_sp`, `jit_host_limit`,
`jit_dispatch`), so a paired call, an epilogue and an indirect probe cost exactly what they
did. The cold users (profile counters, the retired-instruction budget, helper calls, probe
miss counters, fault records) load the pointer into a scratch register first
(`load_frame` + `frame_mem(base, off)` in `rox-t1/src/compiler.rs`). `rsi` joined
`HOME_HOSTS`, `REGION_HOSTS` and the value cache's host list:

* the default static map homes **x30 in `rsi`** (9 static homes instead of 8);
* a T1 self-loop and a T2 loop region lend `rsi` like any other home whose occupant they do
  not reference (a loop without calls never references x30), so a region now has 10 hosts
  before it has to take `r10` and give up the cheap `lahf` flag park;
* under a map that leaves `rsi` free it is a third value-cache slot and a free loop home.

`rsi` is caller-saved like `r8`..`r10`: the root prologue does not save it, the three host
call-outs (helper step, system memory op, SVE probe) already pushed and popped it, and the
helper-step call now loads the frame into it for the trampoline's second argument.

**Measured** (user+system CPU, interleaved against main v23533, 5-9 runs, shared host at
load 15-30, so +-2% is noise): recurse -1.5% to -2.8%, busybox sh -1.6% to -2.5%, sqlite -1%
to -2%, sort -1.5%, strings, xz, lua and interp within noise. The same register as a home for
x29 instead measures the same on recurse and sh; as a free value-cache slot (no x30 home) it
gains nothing.

**Why this is not the 10% the lane asked for.** The x86-64 budget is now spent: `rsp`, `rdi`,
three template scratch registers and `r11` (writeback address and indirect target, 78 uses in
the templates) leave ten, and all ten carry guest registers. What the profiles show for the
three targets:

* *recurse*: 88% of translated time is in T1 blocks, flat (the hottest block is 7%). A block
  such as `_int_free_create_chunk+0xa0` already forwards its temporaries through the value
  cache; what is left is one store per write (off the dependency chain) and the callee-saved
  save/restore traffic. `ROX_T2_FUNC=all`, which puts those functions in regions with lazy
  homes, measured 0 to +4% in wave 12: the entry loads and exit stores cost what the homes save.
  A 16-byte `movups` for `stp`/`ldp` of two unhomed registers was considered and dropped: the
  wide load fails store-to-load forwarding whenever either half was written recently (a
  callee-saved register set right before the call that saves it, a short function that
  restores what it just saved), which is the common shape.
* *xz*: 98% of translated time is in T1 blocks, because the profile window closes before
  compression starts and the `bt4` match-finder loop (blocks 0x5f728..0x5f85c, 70% of the
  run) is then refused as `low-trip` (2.2 iterations per entry). With `ROX_T2_REARM_ALWAYS=1`
  and the trip-count rule lifted in a local experiment the loop is promoted, the region gets
  all ten hosts and xz measured -5% to -9% (two noisy series). The loop references 18 guest
  registers; the eight left in memory are mostly loop-invariant compare operands. That is
  tier-up policy, not allocation. T1 alone also measured faster than T2 on xz and zstd
  (-6% to -15% and -8% CPU, same noise), which the tier lane should re-check on a quiet host.
* *strings*: 82% in two regions that already had every host; the remaining memory operands
  are a loop-invariant multiplier (`imul r12d, [x23]`) and the NZCV pack on the loop exit edge.

So register allocation proper is at the host's ceiling. The levers that are left are the ones
that put more code under the region allocator (tier-up policy on low-trip loops and after
phase changes) and the per-block costs that are not register traffic (flag packs on side
exits, call sequences).
