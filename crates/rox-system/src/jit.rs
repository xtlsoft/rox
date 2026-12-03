//! Opt-in T1 execution for the S (softmmu) executor.
//!
//! The interpreter runs one guest instruction per host step. This module is the system-mode T1
//! dispatcher: it translates a guest basic block once, executes it as native code, chains
//! directly into already-translated successors, and falls back to the reference interpreter
//! for anything the template set does not cover.
//!
//! # Memory model
//!
//! T1's user-mode memory model is an identity mapping: a guest load/store is one host access.
//! System mode runs behind stage-1 translation, so a direct host access would be wrong (and a
//! kernel virtual address such as `0xffff_8000_...` is not even a canonical x86-64 address).
//! The dispatcher therefore compiles with [rox_t1::T1Config::system_mem] and
//! [rox_t1::T1Config::system_mem_native]:
//!
//! * scalar `LDR/STR`, signed loads and 32/64-bit `LDP/STP` use the native T1 memory
//!   template. It materialises the effective address, calls the per-invocation memory-operation
//!   thunk this module installs ([SystemJitMemory::native_access]), and moves the value with
//!   native instructions. The thunk translates through the vCPU's own stage-1 MMU/TLB
//!   (permissions and faults included), performs the page-locked RAM access, and refuses a
//!   non-RAM physical address (MMIO), a store that overlaps translated guest code (SMC), a
//!   translation fault and a page-crossing access. A refused access runs that one instruction
//!   through the single-instruction interpreter helper, so devices, faults and code-cache
//!   invalidation keep exactly one architectural access;
//! * every other scalar memory form (the pre-index/writeback-alias and vector forms) goes
//!   straight to that single-instruction helper, which executes exactly one instruction through
//!   the reference interpreter against a [rox_mem::Memory] this module supplies;
//! * load/store exclusives do not use the generic helper: the block calls the machine's
//!   [rox_t1::ExclusiveThunk], which runs the same free function as the interpreter's exclusive
//!   path against the global monitor and the vCPU's stage-1 view (see the fallback section
//!   below).
//!
//! Instruction fetch (at translation time) goes through the same MMU, so a block is only
//! translated from pages the guest may execute.
//!
//! # Per-vCPU translation, shared code cache
//!
//! Each vCPU owns its [rox_t1::T1] translator, its block map and its chained-edge/dispatch
//! maps, and runs against its own [crate::memory::CpuMemState] and [rox_state::CpuState]. A
//! vCPU's translation regime is the pair (exception level, SCTLR/TCR/MAIR, TTBR0, TTBR1); when
//! it changes, this module drops exactly the blocks the change can invalidate:
//!
//! * SCTLR/TCR/MAIR: every block on that vCPU;
//! * TTBR0 or the exception level: the low (TTBR0, bit 55 clear) half;
//! * TTBR1: the high half.
//!
//! The high half is only translated while the vCPU is at EL1, so an `ERET` to EL0 does not
//! throw the kernel's translations away on every syscall return. Low-half blocks are never
//! shared between vCPUs, so two address spaces can never alias in a chain or dispatch map. The
//! cooperative machine's vCPUs do share the kernel half: one more translator (the kernel set,
//! [SystemJit::kernel_set]) holds the high-half blocks of every vCPU whose walk controls and
//! TTBR1 match its own, and all vCPUs probe one inline TLB whose context ids include the walk
//! controls. A 4-vCPU Alpine boot went from 155K to 61K translations and from 4.6 s to 2.0 s
//! (the host-thread backend still translates per vCPU). The
//! code cache is machine-wide, its bytes are never reclaimed, and a full cache is retired and
//! replaced after every vCPU's metadata is dropped. `TLBI`, cache maintenance and SMC
//! invalidation run across every vCPU, because translated code is physical code.
//!
//! # Chaining, scheduling quantum and interrupts
//!
//! A direct branch exit is patched into a jump to the successor's body entry, so one
//! [T1::run_block_system] call can execute a whole chain. Two pieces keep that compatible with
//! a system dispatcher:
//!
//! * [rox_t1::T1Config::count_retired] makes every body entry charge its block's guest
//!   instructions to the invocation frame and stop the chain when the next block would exceed
//!   the limit. `run()` passes `min(remaining_budget, dispatch_limit)`, so a chain can
//!   neither overshoot `Machine::run(budget)` nor run past the scheduler quantum. The exact
//!   retired count is reported back, including the prefix of a block that faulted;
//! * call pairing stays off. A paired host call nests block bodies inside one invocation and
//!   complicates the retired-count/limit bookkeeping; a direct `BL` still chains through the
//!   dispatcher like any other direct branch. Indirect dispatch is on: its table is owned by
//!   the vCPU's translator and rebuilt when a block is dropped.
//!
//! [`JitSchedule`] chooses the granularity:
//!
//! * [`JitSchedule::Chained`] keeps the full chain (up to [`CHAIN_INSNS`]). The host-thread
//!   backend (non-deterministic by design) uses it unbounded; the cooperative machine uses it
//!   at its default quantum of 1024 (any quantum above 1, and one vCPU at quantum 1), and
//!   bounds each dispatch by the scheduled vCPU's turn (see "Cooperative quantum" below).
//! * [`JitSchedule::Quantum`] bounds every dispatch to [`DEFAULT_SCHEDULER_QUANTUM`], which
//!   is one guest instruction: exactly the cooperative interpreter's round-robin granularity at
//!   quantum 1. Translation, native memory templates and the code
//!   cache still do the work, but every guest instruction pays a dispatch. It is selected for a
//!   multi-vCPU cooperative machine at quantum 1; `ROX_SYSTEM_JIT_FREE_CHAIN=1` restores
//!   [`JitSchedule::Chained`] without the turn bound (the measurement kill switch).
//!
//! # Cooperative quantum
//!
//! [crate::Machine::set_cooperative_quantum] (`ROX_SMP_QUANTUM=N`, default 1024) sets how long
//! the deterministic cooperative scheduler leaves a vCPU on the machine. Quantum 1
//! (`ROX_SMP_QUANTUM=1`) is the original per-instruction round-robin. For a quantum `Q > 1` a turn lasts at least `Q` retired
//! instructions and ends at the first taken branch (any instruction whose next PC is not the
//! following address, which includes exception entry and return) after that; a `WFI`/`WFE`
//! ends it at once, and a vCPU that powers off leaves it. Device polls happen at turn starts
//! (at most once per 64 instructions), never inside a turn. Every input to that rule is part of
//! the retired stream, so the interpreter and this dispatcher follow the same schedule
//! instruction for instruction:
//!
//! * a chain is limited to stop short of the turn's instruction count; from there on one block
//!   runs per dispatch and [JitStep::Ran] reports whether its exit was taken. No turn can end
//!   inside a block (its inner boundaries all fall through), so no turn end ever has to be
//!   finished in the interpreter;
//! * the generic-timer bound stays exact, and a deadline that passed during a sibling's turn
//!   limits the vCPU's first dispatch to one instruction (the interpreter asserts that timer
//!   right after it);
//! * an in-block `MRS CNTVCT_EL0` reads the dispatch's starting counter plus the instructions
//!   the invocation retired before it ([rox_t1::SystemHooks::retired]), the value the
//!   interpreter publishes for that instruction;
//! * a translated `ICC_*` write marks the vCPU so the machine drops its memoised
//!   interrupt-pending answers (an SGI to a sibling, a PMR/EOI write);
//! * an ITS command queue kicked by a `GITS_CWRITER` write is processed right after that MMIO
//!   step, which both backends execute through the interpreter.
//!
//! `multi_vcpu_jit_matches_interpreter_state_at_boot_budgets` checks every vCPU's PC,
//! x0-x30, SP and power state plus the console against the interpreter at four budgets up to
//! 140M for 1/2/4 vCPUs at quanta 1, 256 and 1024, and the ignored `boot_lockstep_probe` was
//! run with 60 checkpoints to 600M at 1/2/4 vCPUs.
//!
//! 150M-instruction Alpine boot, cooperative, `cargo xtask bench --groups boot` (quantum 1024,
//! normalized to QEMU-TCG's boot-to-marker rate):
//!
//! | vCPUs | before (quantum 1) | after (quantum 1024) | vs QEMU before | vs QEMU after |
//! |-------|--------------------|----------------------|----------------|---------------|
//! | 1     | 0.62-0.72 s        | 0.68 s               | 1.07x          | 1.05x         |
//! | 2     | 9.7 s              | 0.77 s               | 0.082x         | 1.05x         |
//! | 4     | 10.2 s             | 0.87 s               | 0.089x         | 1.06x         |
//!
//! The quantum alone took 2/4 vCPUs from 9.7/10.2 s to about 2.1 s; the multi-vCPU inline TLB
//! (below) to 0.82/0.92 s; a page-precise reservation gate for it and a summarized LPI scan in
//! the GIC's pending query (which the per-dispatch interrupt check calls after every epoch
//! bump) to the table. At 2/4 vCPUs a 150M boot spends about half its time in T1's compiler:
//! each vCPU translates its own copy of the kernel blocks it runs.
//!
//! # Single-step dispatch
//!
//! One instruction per dispatch only pays off if the dispatch itself is cheap, so a quantum
//! dispatch is built around that shape rather than around chaining:
//!
//! * the translator is compiled with [rox_t1::T1Config::single_step]. Its blocks are entered
//!   at the root prologue only (no chain site, no paired call, no shadow-map probe), so
//!   [rox_t1::T1Config] hands them a precise home mask set: a block loads and spills the two
//!   or three guest registers its instruction actually touches instead of the whole static
//!   home set. A block that can reach a helper call keeps the full set, and the retired
//!   counter is off because one block per call makes the block's own count exact (`run()`
//!   reads it off the block metadata);
//! * the block map has a direct-mapped front ([`FAST_BLOCKS`]) and a refusal cache
//!   ([`DENIED_BLOCKS`]) for the PCs T1 has no template for, which a boot retries five
//!   million times;
//! * the dispatcher keeps one [rox_t1::CallFrame] and runs blocks through
//!   [rox_t1::T1::run_block_system_with_frame], so no invocation rebuilds the 640-byte
//!   shadow stack;
//! * the scheduled vCPU's stage-1 regime arrives from the scheduler, which has just published
//!   it, instead of being re-read from the system registers.
//!
//! Two per-instruction state checks are memoised rather than repeated, because both cost more
//! than the dispatch they guard: the interrupt-pending query (a GIC mutex round trip measured
//! at 12 ns, a third of the per-instruction budget) is cached per vCPU against an epoch that
//! every device poll, interpreter step and timer assert bumps, and the published regime is
//! cached per vCPU until that vCPU takes an interpreter step. Neither can change while only
//! translated instructions retire, so the schedule is unchanged; the round-robin wrap is also
//! a compare rather than a division.
//!
//! # What stays interpreted
//!
//! [rox_t1::T1Config::split_at_unsupported] ends a block before any instruction T1 has no
//! template for. The dispatcher then runs one [crate::ArmCpu::step_system] instruction at that
//! PC: MMIO, SVE/SME, scalar FP, Advanced SIMD, exclusives, LSE atomics and `CLREX` all take
//! this path. `SVC` and `HLT` end a translated block without executing, so they also reach the
//! interpreter and the machine's exception/PSCI handling unchanged.
//!
//! The system-instruction family is the exception: `MRS`/`MSR`, the barriers, `WFI`/`WFE`,
//! `TLBI` and cache maintenance (including the zeroing `DC ZVA`) stay inside a translated
//! block. Their architectural effect is not register-to-register — a register-file value and
//! its write side effects, a TLB or code-cache invalidation, an idle wait — so the translator
//! emits the ordinary helper call for them and the trampoline routes it to
//! [rox_t1::SysRegThunk], the same dispatch the interpreter's step performs, without leaving the
//! block. The ones with a machine side effect also end the block, and their exit is not a chain
//! site: [crate::cpu::exec_sysreg] records the pending action on the vCPU (a translation-sync
//! flag, a decoded `TLBI`, a cache-maintenance word, a wait) and the dispatcher applies it — and
//! republishes the regime when asked — before the next instruction is translated or fetched,
//! exactly as it does after an interpreter step. `DSB`/`DMB` (no-ops for this functional model)
//! and `DC ZVA` (an ordinary zeroing store through the same stage-1 view as a native store) do
//! not end the block.
//!
//! # Host-thread backend
//!
//! [crate::SmpExecution::HostThreads] runs the T1 dispatcher too, including the full chained
//! schedule. Each vCPU owns a [`Shard`]: its [`VcpuJit`] (translator, block map, regime,
//! counters), its [rox_t1::CallFrame], its code-cache shard and its execution gate, which is
//! the mutex around that state. A dispatch takes only its own gate, so two vCPUs run translated
//! code at the same time. Shard i translates, patches and publishes only into shard i's cache,
//! so the block map, the chain map, the shadow dispatch table and the bump allocator all have a
//! single writer: the vCPU that executes them. [rox_cache::Cache::patch_u32] is a release store,
//! so chain-patch publication is lock-free with respect to execution; no sibling ever reads a
//! block this vCPU owns.
//!
//! The one machine-wide structure is the physical code-range map every store consults for SMC
//! detection, held behind an `RwLock` and read for the length of one dispatch. `TLBI`,
//! code-hitting cache maintenance and an SMC store stop the world: [`ThreadedJit::invalidate_all`]
//! takes every shard gate, bumps the invalidation generation, drops every translated block and
//! clears the ranges. A vCPU that reaches its gate after the pass compares generations and
//! flushes itself, so a missed stop costs one re-check, not stale code. A full shard cache is
//! recycled locally, without touching a sibling.
//!
//! Shards are weighted 4:2:1:1 toward the boot vCPU. A 150M Linux boot retires almost every
//! instruction on CPU 0 while the secondaries wait; an even 32 MiB split made CPU 0 recycle six
//! times at four vCPUs, so the weights give it half the 128 MiB budget and cut that to two.
//!
//! # Measured result
//!
//! The measurement harness (`system_jit_boot_measurement`) boots the same Alpine Linux image
//! for 150M instructions at one, two and four cooperative vCPUs, with and without the JIT, and
//! compares the retired-instruction count and the console transcript after normalizing the
//! kernel's monotonic timestamp prefixes. On a release build with 512 MiB RAM and the default
//! 128 MiB code cache:
//!
//! | vCPUs | schedule | interpreter | JIT | executed | normalized console |
//! |-------|----------|-------------|-----|----------|--------------------|
//! | 1 | chained | 11.30 s | 1.80 s (6.3x) | 150,000,000 / 150,000,000 | identical |
//! | 2 | quantum | 8.55 s  | 6.39 s (1.3x) | 150,000,000 / 150,000,000 | identical |
//! | 4 | quantum | 7.65 s  | 6.67 s (1.1x) | 150,000,000 / 150,000,000 | identical |
//! | 2 | chained (kill switch) | 8.51 s | 1.79 s (4.8x) | 150,000,000 / 150,000,000 | differs (105 vs 94 lines) |
//! | 4 | chained (kill switch) | 7.77 s | 2.02 s (3.8x) | 150,000,000 / 150,000,000 | differs (103 vs 102 lines) |
//!
//! The kill-switch rows are from an earlier host measurement; the other rows are the final
//! slice's best of two runs on the reference host. The normalized `qemu-system-aarch64`
//! comparison (qemu's boot-to-marker time scaled by 150M / its retired count, median of three)
//! is 0.755/0.773/0.817 s, i.e. **2.38x/8.27x/8.17x** rox/qemu at 1/2/4 vCPUs, from
//! 2.56x/8.63x/8.22x before the PRFM/DAIF/exclusive slices. The chained schedule gained the
//! wall time; the deterministic one is dispatch-bound and stays inside host noise.
//!
//! # Inline TLB and translation reuse (one vCPU)
//!
//! A later slice profiled the chained one-vCPU boot (gdb stack sampling) and found the time
//! split between the memory thunk (~46%: a stage-1 walk, a page-lock round trip and the SMC
//! range check for each of 22.2M accesses), translation (~40% after that: 54K translations of
//! 28K distinct blocks), the single-instruction helper and the interrupt check. Four changes,
//! none of which alters the retired stream or the console (the 1/2/4-vCPU equality gate holds):
//!
//! * [FastTlb]: on a one-vCPU cooperative machine the native load/store template probes a
//!   per-vCPU direct-mapped TLB inline ([rox_t1::T1Config::system_tlb]) and accesses the RAM
//!   page's host bytes directly; the thunk fills it and still handles misses, page crossings,
//!   MMIO and pages with translated code. `DC ZVA` uses the same entries. Native templates now
//!   also cover pre-index and unhomed-base post-index forms, so `stp x29, x30, [sp, #-16]!`
//!   and the kernel's `str w, [x0], #4` loops stay native;
//! * a whole-TLB/ASID `TLBI` no longer drops every block: each vCPU re-walks its blocks' code
//!   addresses before its next dispatch and drops only those whose physical address moved
//!   (`IC IALLU` also compares the code bytes); SMC and code-hitting maintenance drop the
//!   blocks of the hit physical pages only, and T1 unlinks dropped blocks incrementally
//!   instead of republishing every survivor;
//! * SCTLR bits no block depends on (cache enables, EL0 trap controls) no longer drop the
//!   vCPU's translations — Linux sets `UCT` late in boot, which used to throw away 17K blocks;
//! * the GIC's SPI scan is word-wise.
//!
//! The same slice made the chained schedule state-exact. A chain could run past a generic
//! timer deadline, so the timer interrupt was taken up to one chain (256 instructions) later
//! than the interpreter takes it, and the boot state diverged from the interpreter's at
//! arbitrary budgets (main's JIT, e.g., at 134.7M/140M/145M; the 150M PCs only coincided
//! because both runs reconverge in the idle loop). The machine now bounds every chained
//! dispatch by the next armed timer deadline ([crate::sysreg::SysRegFile::next_timer_deadline]),
//! and `chained_jit_matches_interpreter_state_at_boot_budgets` asserts PC, every general
//! register and SP against the interpreter at 7.8M and 140M.
//!
//! 150M-instruction Alpine boot, one vCPU, chained: 1.97 s -> 0.62 s (`ROX_SYSTEM_JIT_NO_TLB=1`
//! measures 1.74 s with the other changes), translations 53,885 -> 29,840, memory thunk calls
//! 22.2M -> 0.27M. QEMU-TCG's boot-to-marker normalized to 150M is ~0.70 s on the same host, so
//! the JIT is now ~1.1x QEMU at one vCPU. The deterministic multi-vCPU schedule (one guest
//! instruction per dispatch) was still dispatch-bound and the inline TLB was off there (see
//! "Cooperative quantum").
//!
//! # Inline TLB: contexts, precise `TLBI`, shorter probe
//!
//! The first inline TLB was flushed whenever the vCPU's regime epoch moved, i.e. on every
//! exception-level switch (each syscall and interrupt, twice) and every address-space switch,
//! and on any guest `TLBI`, VA forms included; a boot to an Alpine shell plus a small busybox
//! workload (2.2G instructions) flushed it 12.3k times for `TLBI` alone and took 17.8M memory
//! thunk calls. [FastTlb] now works like an ASID-tagged hardware TLB:
//!
//! * every tag carries a small context id for (exception level, TTBR0, TTBR1) and the probe
//!   ORs the current id (one word below the table) into the address it compares, so an EL or
//!   address-space switch rewrites one word and the other contexts' entries stay cached;
//! * guest `TLBI`s are replayed from the machine journal: a VA form clears one slot (plus the
//!   block-mapped entries around it for a non-leaf form), an ASID form retires that ASID's
//!   context ids, only a whole-TLB form flushes (55 flushes in the same run);
//! * the probe is 10 host instructions instead of 18: the page-crossing check is folded into
//!   the tag compare (the page of the access's *last* byte is compared, and the entry indexed
//!   by the first byte's page never holds the next page), and the entry is addressed with a
//!   scaled index instead of being materialised;
//! * the table has 1024 entries (was 256);
//! * store-tagged slots are indexed by exclusive-monitor shard, so the per-`LDXR` and
//!   per-translation store-tag drops visit only the slots concerned instead of sweeping the
//!   table (2% of the run before).
//!
//! The per-vCPU [crate::mmu::Tlb] behind the thunk changed with it: it no longer drops every
//! entry on an exception-level change (hits re-check permissions for the current level), its
//! tag uses the ASID `TCR_EL1.A1` selects, and global leaves match under every ASID. The
//! second point is a correctness fix the EL flush had been hiding: Linux keeps the ASID in
//! TTBR1, so TTBR0 entries were tagged with ASID 0 and `TLBI ASIDE1`/`VAE1` never matched
//! them.
//!
//! Interleaved A/B on the reference host (CPU seconds, a boot to the Alpine shell plus a small
//! busybox loop/fork script, about 2.2G instructions). Before the block-sharing slice:
//! 16.2 s -> 15.0 s at one vCPU (three pairs, each 7-8% apart) with the retired-instruction
//! count identical on both sides. On top of that slice (77k translations instead of 655k):
//! one vCPU 9.65-10.7 s -> 8.4-10.6 s (five pairs, medians 9.79 -> 9.18), four vCPUs
//! 23.4-28.7 s -> 20.5-23.3 s, and `cpuscore --only logic,int,memory --tiny` in the guest
//! 7.2 s -> 6.2 s. Memory thunk calls 17.0M -> 12.0M. `qemu-system-aarch64` (TCG) runs the
//! one-vCPU script in 4.3 s of CPU.
//!
//! The host-thread backend still has no inline TLB: its stores would need a host-atomic
//! `STXR`/LSE path and a quiescence handshake for `TLBI` and for new code pages.
//!
//! # Where the per-instruction budget goes
//!
//! A one-instruction schedule pays one host dispatch per guest instruction, so the dispatcher
//! is the workload. Profiling the 150M boot (4 vCPUs, cooperative) with TSC buckets and a
//! Callgrind instruction count puts roughly two thirds of the wall time in that dispatch, of
//! which the largest parts are the Rust dispatch body (regime compare, block probe, memory
//! view and call-frame setup, counters), the generated single-step block's entry and exit, and
//! the native memory thunk's stage-1 translation. The remaining third is guest work: on the
//! deterministic multi-vCPU schedule 99.99% of the instructions retire in translated code,
//! 18.6k/19.4k take one interpreter step each, and 22.8k are MMIO exits.
//!
//! The interpreter fallbacks are not spread evenly over the instruction set. With the
//! dispatcher's per-reason counter ([SystemJit::interpreter_fallback_counts], exposed as
//! [crate::Machine::system_jit_fallback_reasons]) the same boot reports:
//!
//! | reason | hand-offs |
//! |--------|-----------|
//! | system instruction (`MRS`/`MSR`) | 3,728,692 |
//! | variable shift (`LSLV`/`LSRV`/`ASRV`/`RORV`) | 568,572 |
//! | `CLZ`/`RBIT`/`REV` | 454,548 |
//! | unallocated encoding | 273,295 |
//! | load/store exclusive | 148,549 |
//! | SVE, `SDIV`/`UDIV`, `SMULH`/`UMULH` | 19,118 |
//!
//! A later slice removed the first three rows: the variable shifts and the count/reverse group
//! are native templates now (commit fa9af62), and `MRS`/`MSR` run through the
//! system-instruction helper. That slice reported 2,972,529 fallbacks at two vCPUs and 2,973,738
//! at four, of which 2,522,731 / 2,532,772 were still "system instruction". The histogram names
//! every non-`SVC`/`HLT` system instruction the same, so the next step was to split that entry
//! by encoding: at 30M instructions it was 2,300,228 `DC ZVA`, 9,274 `DMB`, 1,531 `DSB`,
//! 946 `ISB`, 319 `TLBI`, 342 cache/AT maintenance and 6 `WFI`/`WFE`. The family is therefore
//! dominated by the zeroing `DC ZVA` (a kernel clearing pages), not by the barriers — but the
//! same ABI covers all of it, because each one's effect lives outside `CpuState` and only the
//! machine model can perform it.
//!
//! This slice runs the whole family through that helper and adds the encoding recognition
//! `rox-a64` lacks for `TLBI` and the cache/AT maintenance forms (it reports them unallocated).
//! At 150M the same boot now reports 438,017 interpreter fallbacks at two vCPUs (from 2,972,529)
//! and 433,309 at four (from 2,973,738); the remaining "system instruction" entries are 44/18/30
//! and are `CLREX` and the debug hints, which stayed interpreted at that point. The chained
//! schedule reports 2,090,112 at one vCPU, where most of the count is ordinary templates the
//! chained block cut
//! short, not the system family.
//!
//! The next slice split the remaining 265k unallocated-encoding hand-offs by raw word with the
//! opt-in `ROX_SYSTEM_JIT_WORDS` histogram ([Machine::system_jit_unallocated_words]). The family
//! was not PAC/MTE at all: at 30M instructions it was 89,829 `PRFM` prefetches, 700
//! `MSR DAIFSet/DAIFClr, #imm4` writes and a single `ERET`; there was no
//! `PAC*`/`AUT*`/`XPAC*`, pointer-auth hint, MTE or `CLREX` encoding in the boot. T1 now
//! recognises both encoding spaces. A `PRFM` is a pure hint and stays inside the block;
//! `DAIFSet/DAIFClr` is a PSTATE write that runs through the existing system thunk and ends the
//! block so the dispatcher republishes the regime. `exec_sysreg` retires the prefetch without
//! touching state. At 30M this cut interpreter fallbacks from 100,503 to 4,063, and the only
//! unallocated word left was the `ERET`.
//!
//! The same slice adds the exclusive family. `LDXR`/`LDAXR`/`STXR`/`STLXR` were 148,549/154,676
//! hand-offs at 2/4 vCPUs; `LDXP`/`STXP` and the acquire/release pairs were unallocated words
//! that `rox-a64` does not decode. A translated block now emits the helper call for both classes
//! with a new [rox_t1::ExclusiveThunk] entry: the machine context owns the global exclusive
//! monitor ([crate::exclusive::GlobalMonitor]), the vCPU's [CpuMemState] and the same
//! `SystemJitMemory` the native load/store template uses. The thunk runs the same free function
//! the interpreter's exclusive path delegates to, so stage-1 translation, natural alignment,
//! the page-generation re-check, the successful/failed status write and `CLREX` are identical
//! on both paths. A store is first translated and checked against the translated-code ranges; a
//! hit records `MemEvent::Smc` and fails the helper *before* it writes, exactly like the native
//! store template, so the dispatcher drops the stale blocks and the interpreter replays the
//! store. Pairs are recognised by encoding (the decoder reports them unallocated).
//!
//! Final 150M boot (cooperative, deterministic, best of two): interpreter fallbacks
//! 438,017 -> 18,645 at two vCPUs and 433,309 -> 19,374 at four; the whole 148k/154k exclusive
//! row is gone, as is the 265k unallocated row. What remains is SVE (14.7k/14.8k),
//! `SDIV`/`UDIV` and `SMULH`/`UMULH` (2.4k/1.3k and 2.8k/1.5k), 189/230 `ERET` and 18/30
//! interpreter-owned system reads. The console transcript and the retired count are identical
//! to the interpreter at every vCPU count. Wall time went from 1.93/6.63/6.69 s to
//! 1.80/6.39/6.67 s at 1/2/4 vCPUs; the 4-vCPU leg is host noise.
//!
//! # Deliberately still interpreted
//!
//! `ERET` is an unallocated word for this decoder and stays a one-instruction interpreter step
//! (189/230 executions in the boot). Its execution changes the exception level, the stack
//! pointer and the PSTATE mask, and the thunk ABI carries neither the EL nor SP bank state, so
//! implementing it in the helper would duplicate the interpreter's exception-return path rather
//! than share it; at 0.00013% of the retired stream it is not worth that risk. The 18/30
//! interpreter-owned system reads are `CNTPCT_EL0`, `CTR_EL0` and `DCZID_EL0`, plus the
//! `BRK`/hint forms the interpreter owns. PAC/AUT/XPAC, pointer-auth hints and MTE tag
//! operations did not occur in this boot; they stay refused as a family because the machine
//! models no key registers or MTE tags, so inlining them would have to guess at state the
//! interpreter also does not implement. `ROX_SYSTEM_JIT_WORDS=1` is the switch that re-runs
//! this split on another workload.
//!
//! The counter read is the one place where an in-block `MRS` is not bit-identical to an
//! interpreter step: `CNTVCT_EL0` reads the value published at the dispatch, so inside a
//! chained block it can lag the interpreter by the block length (it advances by the whole block
//! at the next dispatch). The one-instruction schedule is exact.
//!
//! Two consequences drove the first slice. First, translated memory and register accesses still
//! pay the dispatcher's own preamble per instruction, which is why the fallback count matters at
//! all. Second, a per-MMIO exit cannot be batched usefully: 22.8k MMIO exits against 144.8M
//! dispatches is 0.016%, far below the cost of the device-model change batching would need.
//!
//! Three dispatcher costs were removed here, none of which changes the schedule:
//!
//! * the round-robin keeps a bitmask of scheduled vCPUs (`On`/`OnPending`) and finds the next
//!   one with a masked rotate plus `trailing_zeros`, instead of walking the vCPUs that are
//!   still powered off — a boot whose secondaries are released late walked three `Off`
//!   entries on every instruction;
//! * a single-step block is entered with [rox_t1::CallFrame::begin_single_step], which installs
//!   only the fields the generated code can read (helper slot, fault state, return-context
//!   byte) instead of resetting the full shadow-stack frame, and the dispatcher skips the
//!   shadow-dispatch bookkeeping a single-step block never uses;
//! * the interpreter fallback uses [crate::Machine]'s published-regime step, so it no longer
//!   re-reads and re-publishes the vCPU's whole translation configuration for an instruction
//!   that was dispatched immediately after that publish.
//!
//! Measured on the same host with interleaved runs (best of three 150M boots, cooperative,
//! release): 1 vCPU 2.613 s -> 2.653 s (neutral, within run-to-run noise), 2 vCPUs
//! 6.815 s -> 6.749 s (-1.0%), 4 vCPUs 7.290 s -> 7.034 s (-3.5%). The multi-vCPU gain is
//! bounded by the dispatch shape itself: the one-instruction schedule spends about 30 ns per
//! guest instruction on dispatch and entry/exit that chained mode amortises over 30+
//! instructions.
//!
//! The one-instruction schedule retires exactly the interpreter's instruction stream and
//! reproduces its console ordering, and with the single-step dispatch it also beats the
//! interpreter on wall time: 9.40 s -> 7.29 s at two vCPUs and 8.49 s -> 7.59 s at four
//! (measured on the same host as the table; the two runs of the 4-vCPU leg measured 7.59 s and
//! 7.66 s). Before the single-step dispatch the same legs measured 13.44 s and 12.78 s, i.e.
//! the deterministic JIT was 40% slower than the interpreter. The chained mode is still 3.8x
//! to 4.8x faster and is one environment variable away. On the deterministic schedule 149.5M of
//! the 150M instructions retire in translated code; 21.9M memory instructions take the native
//! template and only about 23.4k fall back to the helper (MMIO, page crossings, SMC and
//! translation faults), and 0.44M instructions (0.3%) still have no template (SVE,
//! exclusives, scalar FP, a few shifted-register forms) and run through the interpreter after
//! one refused translation attempt per PC.
//!
//! The host-thread harness (`system_jit_host_threads_boot_measurement`) boots the same image
//! at two and four vCPUs on the parallel executor. It reports wall time, console progress and
//! per-vCPU counters rather than an equality claim, because host scheduling is inherently
//! non-deterministic. After the sharding slice, at 150M instructions on the reference host:
//! 2 vCPUs 4.73 s -> 3.65-3.77 s (1.28x) and 4 vCPUs 4.76 s -> 3.77-3.84 s (1.24x). The previous
//! single-mutex dispatcher measured 4.24 s -> 3.91 s and 4.23 s -> 3.76 s on a faster host; its
//! speedups were 1.08x and 1.12x, so the sharded dispatcher improves the JIT's relative gain by
//! about 18% and 12% while absolute wall time stays inside host variation. Both legs now recycle
//! their boot shard twice instead of six times at four vCPUs.
//!
//! # User code: cross-page links and the cold tier
//!
//! Low-half (user) blocks are keyed by virtual PC and checked physically per page and epoch
//! ([VcpuJit::check_low_page]). Within one epoch, a block whose pages the dispatcher checked
//! may also be reached from other pages: [VcpuJit::remember] calls
//! [rox_t1::T1::allow_cross_page], which patches the cross-page chain sites waiting for it and
//! publishes it in the indirect-dispatch table (so `RET`/`BLR` between pages stays in
//! translated code). A new epoch (another TTBR0/ASID or EL, a whole-TLB or ASID `TLBI`)
//! withdraws all of them before any low block runs ([rox_t1::T1::revoke_cross_page]); a
//! VA-scoped `TLBI` withdraws the page's ([rox_t1::T1::revoke_cross_page_range]); a dropped
//! block is unlinked with its other edges. Every regime change reaches the dispatcher first:
//! `MSR`/`ISB` end their block with a dispatcher turn, and `ERET`, exception entry and `SVC`
//! run through the interpreter. In an Alpine `echo | md5sum` loop this halves the user-half
//! dispatches (2.18M to 0.95M per 300 iterations); `ROX_SYSTEM_JIT_NO_XLINK=1` turns it off.
//!
//! Each `exec` maps its program and loader at fresh (ASLR) addresses, so a process-spawning
//! guest translates most of its user code anew in every process: about half the host time of
//! such a loop went to T1's compiler (~7 us per block). EL0 block heads are therefore
//! interpreted, one straight-line run at a time ([JitFallback::Cold], `Machine::run_cold_line`),
//! until their [COLD_RUNS]-th dispatch: 300 spawns of `/bin/true` translate 126K instead of
//! 283K blocks, and the workload (boot subtracted) runs ~20-27% faster.
//!
//! Known gaps, all deliberate:
//!
//! * low-half translations are keyed by virtual address, so an ASLR'd process retranslates
//!   code another process already translated from the same physical page (T1 blocks embed
//!   absolute guest PCs); the cold tier only limits how much of it is translated;
//! * the multi-vCPU console is only identical while [`JitSchedule::Quantum`] is in effect;
//!   the chained kill-switch mode reports its divergence instead of hiding it;
//! * a store that overlaps translated code and a cache-maintenance operation that hits code
//!   invalidate every vCPU's cache rather than only the aliasing blocks;
//! * an SMC/MMIO-heavy workload pays the single-instruction helper for the affected access;
//! * there is no persistent code cache for system mode.

use alloc::collections::{BTreeMap, BTreeSet};
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

use rox_a64::{Persona, Reg};
use rox_cache::Cache;
use rox_mem::{MemError, MemErrorKind, Memory};
use rox_state::CpuState;
use rox_t1::{
    BlockExit, CallFrame, RunParams, SYSTEM_TLB_DYNAMIC, SYSTEM_TLB_ENTRIES,
    SYSTEM_TLB_ENTRY_BYTES, SystemHooks, SystemRun, T1, T1Config, T1Error, T1Runner,
    TranslatedBlock,
};

use crate::cpu::{ArmCpu, SysRegParts};
use crate::exclusive::{GlobalMonitor, exclusive_access, exec_exclusive_word};
use crate::gic::SharedGic;
use crate::memory::{CpuMemState, CpuMemory, SystemMemory};
use crate::mmu::{Access, MmuConfig, PAGE_MASK, PAGE_SIZE, TlbInvalidate};

/// Default size of the system JIT code cache.
pub const DEFAULT_CODE_CACHE: usize = 128 << 20;

/// The code cache for a machine with `cpus` vCPUs: [DEFAULT_CODE_CACHE] for up to four, then
/// 32 MiB more per vCPU, up to 256 MiB (the primary slot below the fallback window). Every
/// vCPU translates its own copy of the kernel, so a 16-vCPU boot filled 128 MiB 32 times.
pub fn default_code_cache(cpus: u32) -> usize {
    let extra = cpus.saturating_sub(4) as usize * (32 << 20);
    (DEFAULT_CODE_CACHE + extra).min(2 * DEFAULT_CODE_CACHE)
}

/// Maximum guest instructions in one translated system block.
///
/// A block returns to the dispatcher at every direct branch, so this bounds how long one
/// translation unit can run before the cooperative loop can deliver an interrupt or poll a
/// device.
const MAX_BLOCK_INSNS: usize = 64;

/// The largest guest span of one translated block.
const MAX_BLOCK_BYTES: u64 = MAX_BLOCK_INSNS as u64 * 4;

/// Maximum guest instructions one chained dispatcher invocation may retire.
///
/// Chaining removes the Rust round trip between blocks, so without a cap a guest loop that is
/// fully translated would never return to the machine loop: no device poll, no timer interrupt
/// and no turn for the other vCPUs. The generated body-entry check enforces this bound exactly,
/// before executing the block that would exceed it.
const CHAIN_INSNS: u64 = 256;

/// Executions of a low-half (user) block head before the dispatcher translates it.
///
/// A Linux guest maps every executable with ASLR, so each `exec` runs its program and its
/// dynamic loader at fresh virtual addresses, and the low-half translations (keyed by virtual
/// PC) are new every time. A shell loop that spawns processes therefore spends about half of
/// its host time in T1's compiler (~7 us per block), mostly on start-up code that runs once or
/// twice per process. Interpreting the first runs of a block head instead, a straight-line run
/// at a time ([`JitFallback::Cold`]), costs a fraction of a translation. Only EL0 code is
/// counted: the kernel half is one long-lived mapping, and low-half code at EL1 (firmware, a
/// bare-metal payload) is translated on first use as before. `ROX_SYSTEM_JIT_COLD=N` overrides
/// the count (1 translates on first use, the previous behaviour).
const COLD_RUNS: u32 = 3;

/// Slots of a vCPU's direct-mapped cold-PC counter table ([VcpuJit::still_cold]).
const COLD_SLOTS: usize = 1 << 14;

/// [COLD_RUNS], or its `ROX_SYSTEM_JIT_COLD` override.
fn cold_runs_from_env() -> u32 {
    std::env::var("ROX_SYSTEM_JIT_COLD")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(COLD_RUNS)
}

/// The chained dispatch bound of a wall-clock machine ([SystemJit::set_wall_chain]).
///
/// With the wall clock the generic timer only moves at the machine's periodic syncs, so a
/// chain no longer has to stop at a timer deadline expressed in instructions; the bound only
/// sets how late an interrupt, a device poll and the next sync can be. At 256 a guest loop
/// paid one Rust dispatch per ~256 instructions, which cost more than the loop itself (a
/// 5-instruction ALU loop ran 2.6x slower than at this bound). 64K instructions is tens of
/// microseconds of guest work. `ROX_SYSTEM_JIT_CHAIN=N` overrides it for measurement.
pub const WALL_CHAIN_INSNS: u64 = 1 << 16;

/// The wall-clock chain bound: [WALL_CHAIN_INSNS] or `ROX_SYSTEM_JIT_CHAIN`.
fn wall_chain_insns() -> u64 {
    std::env::var("ROX_SYSTEM_JIT_CHAIN")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(WALL_CHAIN_INSNS)
}

/// Number of vCPUs the system JIT supports.
pub const MAX_JIT_CPUS: u32 = 16;

/// How much guest work one dispatcher invocation may retire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitSchedule {
    /// Bound a dispatch to the machine's scheduler quantum.
    ///
    /// The cooperative interpreter schedules one guest instruction per vCPU turn, so this is
    /// what makes a multi-vCPU JIT schedule instruction-for-instruction identical to it: every
    /// dispatch retires one instruction and the round-robin cursor advances exactly as the
    /// interpreter's does. Translation is still native, but chaining cannot run a whole loop
    /// between two scheduling points.
    Quantum,
    /// Keep chaining: one dispatch may run up to [`CHAIN_INSNS`] instructions.
    ///
    /// This is the high-throughput form and remains the default for one vCPU (where the
    /// schedule cannot diverge) and for the host-thread backend (which is not deterministic
    /// by construction).
    Chained,
}

/// The scheduler quantum [`JitSchedule::Quantum`] dispatches at: one guest instruction.
///
/// The machine selects that schedule for a multi-vCPU cooperative machine whose round-robin
/// quantum ([crate::machine::DEFAULT_COOPERATIVE_QUANTUM]) is 1. A coarser quantum uses the
/// chained schedule, and the machine bounds each dispatch by the rest of the vCPU's turn.
pub const DEFAULT_SCHEDULER_QUANTUM: u64 = 1;

/// Whether `ROX_SYSTEM_JIT_FREE_CHAIN=1` asks for the unchained-schedule kill switch.
pub fn free_chain_from_env() -> bool {
    matches!(
        std::env::var("ROX_SYSTEM_JIT_FREE_CHAIN")
            .unwrap_or_default()
            .trim(),
        "1" | "true" | "TRUE" | "True" | "yes" | "YES" | "Yes"
    )
}

/// Why a JIT attempt handed the instruction back to the interpreter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JitFallback {
    /// No fallback: the block executed to its exit.
    #[default]
    None,
    /// T1 refused the block (or could not fetch it).
    Translate,
    /// A helper call trapped for a reason other than MMIO/SMC.
    HelperTrap,
    /// The instruction touches a non-RAM physical address (MMIO).
    Mmio,
    /// A store targeted a page holding translated code.
    Smc,
    /// The block ended on `SVC`.
    Syscall,
    /// The block ended on `HLT`.
    Stop,
    /// The remaining instruction budget was smaller than the block.
    Budget,
    /// The PC is user (low-half) code that has not run often enough to be worth translating
    /// yet ([`COLD_RUNS`]): the machine interprets the straight-line run starting there.
    Cold,
}

/// Counters for the opt-in system JIT.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemJitStats {
    /// Blocks executed.
    pub blocks_run: u64,
    /// Blocks translated.
    pub blocks_translated: u64,
    /// Guest instructions retired by translated blocks.
    pub guest_insns: u64,
    /// Translation attempts that were refused.
    pub translation_failures: u64,
    /// Single-instruction helper calls that trapped.
    pub helper_faults: u64,
    /// Fallbacks caused by an MMIO access.
    pub mmio_fallbacks: u64,
    /// Fallbacks caused by a store into translated code.
    pub smc_invalidations: u64,
    /// Code-cache invalidations driven by guest `TLBI`.
    pub tlbi_invalidations: u64,
    /// Cache-maintenance/DC ZVA operations that dropped translated code.
    pub maintenance_invalidations: u64,
    /// Code pages currently tracked.
    pub code_pages: u64,
    /// Bytes of guest code translated.
    pub code_bytes: u64,
    /// Code caches retired because the previous one filled up.
    pub cache_recycles: u64,
    /// Memory instructions executed by the native system template.
    pub native_memory_ops: u64,
    /// Native-template attempts whose thunk asked for the interpreter instead.
    pub native_memory_fallbacks: u64,
    /// Guest instructions executed by the reference interpreter because T1 refused their
    /// basic block (no template for the encoding, an unfetchable word, ...).
    pub interpreter_fallbacks: u64,
    /// Helper calls that trapped on a non-RAM physical address (MMIO).
    pub helper_mmio: u64,
    /// Helper calls that trapped on a store overlapping translated code (SMC).
    pub helper_smc: u64,
    /// Helper calls that trapped for any other reason (fault, unsupported instruction).
    pub helper_trap: u64,
    /// Low-half (TTBR0) re-walks: a low-half PC ran under another (EL, TTBR0) pair (a user
    /// address-space switch) or after a whole-TLB invalidation.
    pub low_half_revalidations: u64,
    /// Low-half code pages found mapped to a different physical page than their blocks
    /// were translated from (the blocks were dropped).
    pub low_page_moves: u64,
    /// Dispatches at a not-yet-hot low-half PC handed to the interpreter ([COLD_RUNS]).
    pub cold_fallbacks: u64,
}

/// Physical byte ranges of translated guest code, keyed by physical page.
///
/// The third field tags the vCPU shard that translated the range. The cooperative backend
/// uses one owner for every block; the host-thread backend uses it to drop only the recycled
/// shard's ranges from the map every vCPU consults for self-modifying-code detection.
type CodeRanges = BTreeMap<u64, Vec<(u64, u64, u8)>>;

/// SCTLR_EL1 bits no translated block depends on: the cache enables (C, I) and the EL0 trap
/// controls (DZE, UCT, nTWI, nTWE, UCI). The trapped operations are decided at run time by the
/// system-instruction thunk, never baked into a block, so Linux setting UCT late in boot does
/// not drop every translation (on either dispatcher).
const SCTLR_RUNTIME_BITS: u64 =
    (1 << 2) | (1 << 12) | (1 << 14) | (1 << 15) | (1 << 16) | (1 << 18) | (1 << 26);

/// Physical pages covered by the [SharedCode] page bitmap: 64 GiB, which spans the RAM of
/// every machine this crate builds. A page above it always counts as possibly holding code.
const SHARED_CODE_PAGES: usize = 1 << 24;

/// The host-thread backend's translated-code ranges.
///
/// The range map sits behind a lock that is only held for a lookup or an update, never across
/// the execution of a chain. A bitmap of physical pages holding any translated code lets the
/// store-side SMC check skip the lock for the (overwhelmingly common) data page, and
/// [SharedCode::epoch] is bumped whenever a page gains its first translated block, so every
/// vCPU drops the inline-TLB store tags that might map it before its next dispatch.
struct SharedCode {
    ranges: RwLock<CodeRanges>,
    pages: alloc::boxed::Box<[AtomicU64]>,
    epoch: AtomicU64,
}

impl SharedCode {
    fn new() -> Self {
        SharedCode {
            ranges: RwLock::new(BTreeMap::new()),
            pages: (0..SHARED_CODE_PAGES / 64).map(|_| AtomicU64::new(0)).collect(),
            epoch: AtomicU64::new(0),
        }
    }

    fn page_bit(page: u64) -> Option<(usize, u64)> {
        let index = usize::try_from(page >> 12).ok()?;
        (index < SHARED_CODE_PAGES).then(|| (index / 64, 1u64 << (index % 64)))
    }

    /// Whether the physical page `page` may hold translated code.
    fn page_has_code(&self, page: u64) -> bool {
        match Self::page_bit(page) {
            Some((word, bit)) => self.pages[word].load(Ordering::Acquire) & bit != 0,
            None => true,
        }
    }

    /// Mark `page` as holding translated code; bumps [SharedCode::epoch] when it is new.
    fn mark_page(&self, page: u64) {
        if let Some((word, bit)) = Self::page_bit(page)
            && self.pages[word].fetch_or(bit, Ordering::SeqCst) & bit == 0
        {
            self.epoch.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn clear_page(&self, page: u64) {
        if let Some((word, bit)) = Self::page_bit(page) {
            self.pages[word].fetch_and(!bit, Ordering::Release);
        }
    }
}

/// Where a [SystemJitMemory] looks up translated-code ranges for its SMC checks.
#[derive(Clone, Copy)]
enum CodeView<'a> {
    /// The cooperative dispatcher's map, owned by the caller for the whole dispatch.
    Map(&'a CodeRanges),
    /// The host-thread dispatcher's shared map, locked per lookup.
    Shared(&'a SharedCode),
}

impl CodeView<'_> {
    /// Whether the physical page `page` holds any translated code.
    fn page_has_code(&self, page: u64) -> bool {
        match self {
            CodeView::Map(ranges) => ranges.contains_key(&page),
            CodeView::Shared(code) => code.page_has_code(page),
        }
    }

    /// Whether `[pa, end)` (inside one page) overlaps any translated code range.
    fn overlaps_in_page(&self, page: u64, pa: u64, end: u64) -> bool {
        let hit = |ranges: &CodeRanges| {
            ranges.get(&page).is_some_and(|list| {
                list.iter()
                    .any(|&(start, finish, _)| pa < finish && start < end)
            })
        };
        match self {
            CodeView::Map(ranges) => hit(ranges),
            CodeView::Shared(code) => {
                code.page_has_code(page) && code.ranges.read().map_or(true, |ranges| hit(&ranges))
            }
        }
    }
}

/// One entry of a vCPU's inline TLB ([rox_t1::T1Config::system_tlb]).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FastTlbEntry {
    /// Page-aligned guest VA ORed with the context tag a load may use, or [FAST_TLB_INVALID].
    read: u64,
    /// The same for a store.
    write: u64,
    /// Host address of the page minus its guest VA.
    addend: u64,
    /// Physical address of the page (not read by generated code), so a store tag can be
    /// dropped when a load-exclusive reserves the page. In the header slot below the table
    /// this field is the current context tag ([rox_t1::SYSTEM_TLB_CONTEXT_OFF]). In an entry,
    /// bit 0 ([FAST_TLB_BLOCK]) is set when the mapping came from a 2 MiB/1 GiB block
    /// descriptor, which a non-leaf `TLBI VAE1` anywhere in the block must drop.
    pa: u64,
}

/// A tag no access can match: context tags start at 1.
const FAST_TLB_INVALID: u64 = 0;

/// [FastTlbEntry::pa] flag: the page lies inside a block mapping.
const FAST_TLB_BLOCK: u64 = 1;

/// The VA bits a block-mapping `TLBI` is matched on: bit 55 (the TTBR half) down to the
/// 1 GiB boundary, the largest block this model walks.
const FAST_TLB_BLOCK_VA: u64 = 0x00ff_ffff_c000_0000;

/// Context tags live in a tag's page-offset bits.
const FAST_TLB_CONTEXTS: u64 = PAGE_SIZE - 1;

const _: () = assert!(core::mem::size_of::<FastTlbEntry>() == SYSTEM_TLB_ENTRY_BYTES);
const _: () = assert!(
    core::mem::offset_of!(FastTlbEntry, pa) as i32 - SYSTEM_TLB_ENTRY_BYTES as i32
        == rox_t1::SYSTEM_TLB_CONTEXT_OFF
);
const _: () = assert!(SYSTEM_TLB_ENTRIES <= 1 << 16);

const EMPTY_FAST_TLB_ENTRY: FastTlbEntry = FastTlbEntry {
    read: FAST_TLB_INVALID,
    write: FAST_TLB_INVALID,
    addend: 0,
    pa: 0,
};

/// The (exception level, `TTBR0_EL1`, `TTBR1_EL1`) triple a context tag stands for: with
/// SCTLR/TCR/MAIR fixed (a change of those flushes the table) it decides every walk and
/// every permission check, exactly like the per-vCPU [crate::mmu::Tlb]'s entry tag.
///
/// The walk controls (SCTLR, TCR, MAIR) lead the key, so the cooperative machine's vCPUs can
/// share one table even while they run under different walk controls (a secondary that has
/// not enabled its MMU yet): their entries simply carry different context ids.
type FastTlbKey = ((u64, u64, u64), u8, u64, u64);

/// A vCPU's inline TLB: the table its generated memory templates probe before calling the
/// memory thunk, which fills it.
///
/// Entries map a guest VA page straight to the host bytes of a RAM page, so the table is
/// only used where no other vCPU can race those bytes: the cooperative machine, whose vCPUs
/// take turns on one host thread. Inline stores do not bump the page write generations the
/// exclusive monitor checks, so store tags follow [FastTlbStores].
///
/// Every tag carries the context it was filled under (a small id for the vCPU's exception
/// level and both TTBR values, ASIDs included) and the generated probe ORs the current
/// context into the address it compares, so an exception-level switch (every syscall and
/// interrupt) or an address-space switch only rewrites the context word: the entries of the
/// other contexts stay cached and match again when their context returns, which is the
/// architectural ASID-tagged TLB behaviour.
///
/// Guest `TLBI`s are applied as precisely as the per-vCPU [crate::mmu::Tlb] applies them,
/// from the same machine journal ([SystemMemory::invalidations_since]): a VA form clears the
/// one slot that VA indexes (in every context, plus the block-mapped entries around it for a
/// non-leaf form), an ASID form retires the context ids using that ASID, and only a
/// whole-TLB form (the machine epoch) flushes. The table is also flushed by a change of
/// SCTLR/TCR/MAIR, every code-cache invalidation and running out of context ids; every new
/// translation drops the store tags of the block's pages (on every vCPU), so a page that
/// holds translated code is never written behind the SMC check. A page-crossing access, MMIO and a
/// page with translated code keep the thunk.
struct FastTlb {
    /// The header slot (whose `pa` is the context word) followed by the entries.
    slots: alloc::boxed::Box<[core::cell::Cell<FastTlbEntry>]>,
    /// Machine translation-control word the table is synchronised with.
    control: u64,
    /// Journal sequence number of the last fine-grained `TLBI` record applied.
    pending: u32,
    /// The next unused context id (ids are not reused before a flush, so the entries of a
    /// retired context can never match again).
    next_id: u64,
    /// Per vCPU: the regime epoch and the (SCTLR, TCR, MAIR) last seen. A vCPU that changes
    /// its walk controls flushes the table; the cooperative machine's vCPUs share one table
    /// ([SystemJit]), so `current` names the vCPU whose context `key` is.
    seen: [(u64, (u64, u64, u64)); MAX_JIT_CPUS as usize],
    current: usize,
    /// The current context.
    key: FastTlbKey,
    /// Context ids handed out since the last flush.
    contexts: BTreeMap<FastTlbKey, u64>,
    /// Store-tag bookkeeping, boxed so the memory view of a dispatch can hold a stable
    /// pointer to it.
    stores: alloc::boxed::Box<FastTlbStores>,
    /// Whole-table flushes (diagnostics and tests).
    flushes: u64,
}

/// Which entries of a [FastTlb] hold store tags, and the exclusive-monitor epoch they were
/// last checked against.
///
/// Inline stores do not bump the page write generations a store-exclusive checks, so no store
/// tag may map a page a reservation could cover. A tag is only filled for a page whose monitor
/// shard is empty, and whenever the monitor epoch moves (a new reservation) the tags are
/// re-checked before the vCPU's next inline store: at its next dispatch, or right after the
/// load-exclusive when the vCPU itself took it inside a block.
///
/// The store-tagged slots are indexed by the monitor shard of their physical page, so that
/// re-check (once per load-exclusive) and the per-translation "these pages now hold code"
/// drop touch only the slots of the shards concerned instead of sweeping the table.
struct FastTlbStores {
    epoch: core::cell::Cell<u64>,
    /// Bit `s` is set while `by_shard[s]` is not empty.
    shards: core::cell::Cell<u64>,
    /// Slots that may hold a store tag for a page of each monitor shard. A slot can be listed
    /// after its tag is gone (the entry was reused); every reader re-checks the entry.
    by_shard: core::cell::RefCell<[Vec<u16>; 64]>,
    /// Upper bounds on the block-mapped entries (loads included) in the low and the high VA
    /// half, kept here because the fill path reaches this struct.
    blocks: [core::cell::Cell<u32>; 2],
}

/// The vCPU's regime as the inline TLB keys it: the walk controls and the context.
fn fast_tlb_regime(mem_state: &CpuMemState) -> ((u64, u64, u64), FastTlbKey) {
    let config = mem_state.config();
    let walk = (config.sctlr, config.tcr, config.mair);
    (walk, (walk, mem_state.el(), config.ttbr0, config.ttbr1))
}

impl FastTlb {
    fn new() -> Self {
        let mut tlb = FastTlb {
            slots: (0..SYSTEM_TLB_ENTRIES + 1)
                .map(|_| core::cell::Cell::new(EMPTY_FAST_TLB_ENTRY))
                .collect(),
            control: u64::MAX,
            pending: 0,
            next_id: 2,
            seen: [(u64::MAX, (u64::MAX, u64::MAX, u64::MAX)); MAX_JIT_CPUS as usize],
            current: usize::MAX,
            key: ((u64::MAX, u64::MAX, u64::MAX), u8::MAX, 0, 0),
            contexts: BTreeMap::new(),
            stores: alloc::boxed::Box::new(FastTlbStores {
                epoch: core::cell::Cell::new(0),
                shards: core::cell::Cell::new(0),
                by_shard: core::cell::RefCell::new([const { Vec::new() }; 64]),
                blocks: [const { core::cell::Cell::new(0) }; 2],
            }),
            flushes: 0,
        };
        tlb.flush();
        tlb.flushes = 0;
        tlb
    }

    /// The entry array (the header slot sits just below it).
    fn table(&self) -> *const core::cell::Cell<FastTlbEntry> {
        // SAFETY: the allocation holds SYSTEM_TLB_ENTRIES + 1 cells.
        unsafe { self.slots.as_ptr().add(1) }
    }

    /// Drop every entry and every context id; the current context restarts as id 1, so the
    /// context word the generated code reads is never 0.
    fn flush(&mut self) {
        for entry in self.slots.iter() {
            entry.set(EMPTY_FAST_TLB_ENTRY);
        }
        self.contexts.clear();
        self.contexts.insert(self.key, 1);
        self.next_id = 2;
        self.stores.blocks[0].set(0);
        self.stores.blocks[1].set(0);
        self.slots[0].set(FastTlbEntry {
            pa: 1,
            ..EMPTY_FAST_TLB_ENTRY
        });
        for list in self.stores.by_shard.borrow_mut().iter_mut() {
            list.clear();
        }
        self.stores.shards.set(0);
        self.flushes += 1;
    }

    /// Select `key` as the current context, under a fresh id when it has none.
    fn select(&mut self, key: FastTlbKey) {
        self.key = key;
        let id = match self.contexts.get(&key) {
            Some(&id) => id,
            None => {
                if self.next_id > FAST_TLB_CONTEXTS {
                    // Out of ids: `flush` restarts the numbering with this context as 1.
                    self.flush();
                    return;
                }
                let id = self.next_id;
                self.next_id += 1;
                self.contexts.insert(key, id);
                id
            }
        };
        self.slots[0].set(FastTlbEntry {
            pa: id,
            ..EMPTY_FAST_TLB_ENTRY
        });
    }

    /// Apply one fine-grained guest `TLBI`.
    fn invalidate(&mut self, record: TlbInvalidate) {
        match record {
            TlbInvalidate::All | TlbInvalidate::Unsupported => self.flush(),
            // The slot is cleared whatever context or ASID its entry belongs to.
            TlbInvalidate::Va { va, leaf_only, .. } => {
                let index = rox_t1::system_tlb_index(va);
                self.slots[index + 1].set(EMPTY_FAST_TLB_ENTRY);
                let half = usize::from(va & (1 << 55) != 0);
                if !leaf_only && self.stores.blocks[half].get() != 0 {
                    // The VA may lie in a block mapping, whose other pages have slots of
                    // their own: drop every block-mapped entry within the largest block.
                    let mut left = 0;
                    for cell in &self.slots[1..] {
                        let entry = cell.get();
                        if entry.pa & FAST_TLB_BLOCK == 0 {
                            continue;
                        }
                        let tag = if entry.read != FAST_TLB_INVALID {
                            entry.read
                        } else {
                            entry.write
                        };
                        if usize::from(tag & (1 << 55) != 0) != half {
                            continue;
                        }
                        if (tag ^ va) & FAST_TLB_BLOCK_VA == 0 {
                            cell.set(EMPTY_FAST_TLB_ENTRY);
                        } else {
                            left += 1;
                        }
                    }
                    self.stores.blocks[half].set(left);
                }
            }
            TlbInvalidate::Asid { asid } => {
                let asid = u64::from(asid);
                let uses = |key: &FastTlbKey| key.2 >> 48 == asid || key.3 >> 48 == asid;
                self.contexts.retain(|key, _| !uses(key));
                if uses(&self.key) {
                    self.select(self.key);
                }
            }
        }
    }

    /// Bring the table in line with the machine and the vCPU's regime before a dispatch:
    /// apply the guest `TLBI`s published since the last one, flush it when cached
    /// translations can be stale otherwise, and select the context to probe with.
    fn sync(&mut self, system: &SystemMemory, mem_state: &CpuMemState) {
        self.sync_for(0, system, mem_state);
    }

    /// [FastTlb::sync] for vCPU `cpu` of a table several vCPUs share.
    fn sync_for(&mut self, cpu: usize, system: &SystemMemory, mem_state: &CpuMemState) {
        let control = system.translation_control();
        if self.control != control {
            let epoch = (self.control ^ control) >> 32 != 0;
            self.control = control;
            let mut records = [None; 8];
            let mut count = 0;
            let (complete, pending) = system.invalidations_since(self.pending, |record| {
                if count < records.len() {
                    records[count] = Some(record);
                }
                count += 1;
            });
            self.pending = pending;
            if epoch || !complete || count > records.len() {
                self.flush();
            } else {
                for record in records.into_iter().flatten() {
                    self.invalidate(record);
                }
            }
        }
        let epoch = mem_state.regime_epoch();
        if self.current == cpu && self.seen[cpu].0 == epoch {
            return;
        }
        self.current = cpu;
        let (walk, key) = fast_tlb_regime(mem_state);
        if self.seen[cpu].0 != epoch {
            self.seen[cpu].0 = epoch;
            if core::mem::replace(&mut self.seen[cpu].1, walk) != walk {
                self.key = key;
                self.flush();
                return;
            }
        }
        if self.key != key {
            self.select(key);
        }
    }
}

/// Which store tags [fast_tlb_drop_writes] removes.
#[derive(Clone, Copy)]
enum DropWrites<'a> {
    /// Every one.
    All,
    /// Those whose page a reservation may cover; also records the monitor epoch the
    /// remaining tags were checked against.
    Reserved(&'a GlobalMonitor),
    /// Those mapping one of the physical pages holding `first` and `last`.
    Pages(u64, u64),
}

/// Drop the store tags `which` selects from the inline TLB at `table` (a [FastTlb::table]).
fn fast_tlb_drop_writes(
    table: *const core::cell::Cell<FastTlbEntry>,
    stores: &FastTlbStores,
    which: DropWrites<'_>,
) {
    let listed = stores.shards.get();
    let (shards, pages) = match which {
        DropWrites::All => (listed, None),
        DropWrites::Reserved(monitor) => {
            stores.epoch.set(monitor.epoch());
            (listed & monitor.reserved_shards(), None)
        }
        DropWrites::Pages(first, last) => {
            let (first, last) = (first & !PAGE_MASK, last & !PAGE_MASK);
            let mask =
                (1u64 << GlobalMonitor::shard_of(first)) | (1u64 << GlobalMonitor::shard_of(last));
            (listed & mask, Some((first, last)))
        }
    };
    if shards == 0 {
        return;
    }
    let mut by_shard = stores.by_shard.borrow_mut();
    let mut left = listed;
    let mut pending = shards;
    while pending != 0 {
        let shard = pending.trailing_zeros() as usize;
        pending &= pending - 1;
        by_shard[shard].retain(|&slot| {
            // SAFETY: `table` is the live entry array of a FastTlb (SYSTEM_TLB_ENTRIES cells),
            // reached by the thread that owns it; listed slots are below that count.
            let cell = unsafe { &*table.add(usize::from(slot)) };
            let mut value = cell.get();
            let pa = value.pa & !PAGE_MASK;
            if value.write == FAST_TLB_INVALID || GlobalMonitor::shard_of(pa) != shard {
                return false;
            }
            if pages.is_some_and(|(first, last)| pa != first && pa != last) {
                return true;
            }
            value.write = FAST_TLB_INVALID;
            cell.set(value);
            false
        });
        if by_shard[shard].is_empty() {
            left &= !(1u64 << shard);
        }
    }
    stores.shards.set(left);
}

/// Record a successful native access in the inline TLB at `table` (a [FastTlb::table]),
/// under the context tag in its header slot.
fn fast_tlb_fill(
    table: *const core::cell::Cell<FastTlbEntry>,
    stores: &FastTlbStores,
    va: u64,
    pa: u64,
    block: bool,
    host_page: u64,
    store: bool,
) {
    let page = va & !PAGE_MASK;
    let index = rox_t1::system_tlb_index(va);
    // SAFETY: `table` is the live entry array of this vCPU's FastTlb (SYSTEM_TLB_ENTRIES
    // cells below a header slot), installed for the duration of one dispatch by the thread
    // that owns it.
    let (cell, context) = unsafe { (&*table.add(index), (*table.sub(1)).get().pa) };
    let tag = page | context;
    let mut entry = cell.get();
    let addend = host_page.wrapping_sub(page);
    if entry.addend != addend || (entry.read != tag && entry.write != tag) {
        entry = EMPTY_FAST_TLB_ENTRY;
        entry.addend = addend;
        entry.pa = pa & !PAGE_MASK;
        if block {
            entry.pa |= FAST_TLB_BLOCK;
            let half = &stores.blocks[usize::from(va & (1 << 55) != 0)];
            half.set(half.get().saturating_add(1));
        }
    }
    if store {
        if entry.write != tag {
            let shard = GlobalMonitor::shard_of(pa);
            let mut by_shard = stores.by_shard.borrow_mut();
            let list = &mut by_shard[shard];
            if list.len() >= 4 * SYSTEM_TLB_ENTRIES {
                list.sort_unstable();
                list.dedup();
            }
            list.push(index as u16);
            stores.shards.set(stores.shards.get() | (1u64 << shard));
        }
        entry.write = tag;
    } else {
        entry.read = tag;
    }
    cell.set(entry);
}

/// One resident translated block.
#[derive(Clone, Copy, Debug)]
struct JitBlock {
    /// Executable entry point, stored as an integer so a machine that owns a dispatcher stays
    /// `Send` (the host-thread backend moves it between threads even though it never uses it).
    entry: usize,
    guest_pc: u64,
    guest_bytes: u64,
    kind: rox_t1::BlockKind,
    /// Guest instructions covered (including a terminating `SVC`/`HLT`, which the block does
    /// not execute).
    insns: u64,
    /// Physical addresses of the block's first and last code byte when it was translated
    /// ([NO_PA] when the walk failed), for physically scoped invalidation.
    pa: (u64, u64),
    /// FNV-1a hash of the code bytes at [JitBlock::pa] when translated ([code_hash]).
    code: u64,
    /// In a fast-cache slot: the low-half epoch the block's pages were checked in
    /// ([VcpuJit::low_epoch]). A low-half slot from an older epoch is a miss.
    epoch: u32,
}

/// FNV-1a hash of a block's code bytes read physically from `pa` (first and last byte, as in
/// [JitBlock::pa]); `0` when a half is unknown or not RAM.
fn code_hash(system: &SystemMemory, pa: (u64, u64), bytes: u64) -> u64 {
    let (first, last) = pa;
    if first == NO_PA || last == NO_PA {
        return 0;
    }
    let bytes = bytes.max(4) as usize;
    let mut buf = alloc::vec![0u8; bytes];
    let head = core::cmp::min(bytes, (PAGE_SIZE - (first & PAGE_MASK)) as usize);
    if system.ram().read(first, &mut buf[..head]).is_err() {
        return 0;
    }
    if head < bytes {
        let tail_start = last & !PAGE_MASK;
        if system.ram().read(tail_start, &mut buf[head..]).is_err() {
            return 0;
        }
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in buf {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    hash | 1
}

/// A [JitBlock::pa] half whose walk failed: it never matches a re-walk.
const NO_PA: u64 = u64::MAX;

/// The physical addresses of the first and last byte of `[pc, pc + bytes)` under the vCPU's
/// current regime.
fn block_pas(mem_state: &CpuMemState, system: &SystemMemory, pc: u64, bytes: u64) -> (u64, u64) {
    let walk = |va: u64| {
        mem_state
            .translate(system, va & !PAGE_MASK, Access::Execute, 4)
            .map(|translation| translation.pa.wrapping_add(va & PAGE_MASK))
            .unwrap_or(NO_PA)
    };
    let last = pc.wrapping_add(bytes.max(4) - 1);
    (walk(pc), walk(last))
}

impl JitBlock {
    fn translated(&self) -> TranslatedBlock {
        TranslatedBlock {
            entry: self.entry as *const u8,
            guest_pc: self.guest_pc,
            guest_bytes: self.guest_bytes,
            kind: self.kind,
        }
    }
}

/// The stage-1 identity of one vCPU's current translation regime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Regime {
    sctlr: u64,
    tcr: u64,
    mair: u64,
    ttbr0: u64,
    ttbr1: u64,
    el: u8,
}

/// The `TTBRn_EL1` bits that select the translation table (BADDR, including the 52-bit PA
/// extension in bits 5:2). The ASID (63:48) only tags TLB entries and CnP (bit 0) only shares
/// them, so neither changes what a table walk returns.
const TTBR_BADDR: u64 = 0x0000_ffff_ffff_fffe;

impl Regime {
    /// The regime as the translations see it. Linux keeps the ASID in `TTBR1_EL1`
    /// (`TCR_EL1.A1`), so every context switch rewrites TTBR1; comparing the raw register
    /// dropped the whole kernel half on each switch (~70k kernel blocks a second in an Alpine
    /// userspace). Only the table base decides a walk.
    fn of(config: &MmuConfig, el: u8) -> Regime {
        Regime {
            sctlr: config.sctlr,
            tcr: config.tcr,
            mair: config.mair,
            ttbr0: config.ttbr0 & TTBR_BADDR,
            ttbr1: config.ttbr1 & TTBR_BADDR,
            el,
        }
    }
}

/// The result of one JIT attempt.
pub(crate) enum JitStep {
    /// The block (and any helper instructions inside it) retired `insns` instructions.
    ///
    /// `taken` is whether the last retired instruction redirected control (the next PC is not
    /// the address after it). It is only computed when the dispatch ran exactly one whole
    /// block, which is the only case the cooperative turn rule asks about (see
    /// [SystemJit::run]); a multi-block chain reports `false`.
    Ran { insns: u64, taken: bool },
    /// The block retired `insns` instructions, the last of them a `WFI`/`WFE` the helper
    /// executed in place. The caller has to hand the vCPU back to its scheduler exactly as the
    /// interpreter's [crate::SystemTrap::Wait] path does: the wait retires without advancing the
    /// architectural counter, and the timer is serviced before the next instruction.
    Wait { insns: u64 },
    /// The PC is a not-yet-hot user block head ([`COLD_RUNS`]): interpret the straight-line run
    /// starting there instead of translating it yet.
    Cold,
    /// The dispatcher should run one interpreter instruction. `retired` instructions were
    /// already retired by a partly executed block (a helper fault or a terminating `SVC`).
    Fallback { retired: u64 },
    /// A T1 invariant broke; the caller should report a trap instead of re-executing state.
    Fatal(T1Error),
}

/// Event recorded by the stage-1 memory shim during a helper call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum MemEvent {
    #[default]
    None,
    Mmio,
    /// A store was refused because it overlaps translated code. The guest VA and length let
    /// the dispatcher invalidate the affected code instead of the whole cache.
    Smc {
        va: u64,
        len: u64,
    },
}

/// The per-invocation [rox_mem::Memory] T1 helpers use.
///
/// It is a `CpuMemory` view plus the two checks that turn a guest access into a dispatcher
/// fallback: a non-RAM physical address is MMIO, and a store into a tracked code page is SMC.
/// The event and the native-template counters are cells on this stack object; the generated
/// code never sees them.
struct SystemJitMemory<'a> {
    view: CpuMemory<'a>,
    code_ranges: CodeView<'a>,
    /// The vCPU's inline TLB entries, or null when it has none.
    fast_tlb: *const core::cell::Cell<FastTlbEntry>,
    /// The inline TLB's store bookkeeping ([FastTlb::stores]), or null with `fast_tlb`.
    fast_tlb_stores: *const FastTlbStores,
    /// The machine's exclusive monitor: a store may only gain an inline entry while no vCPU
    /// holds a reservation, because inline stores do not bump the page write generations a
    /// store-exclusive checks.
    monitor: Option<&'a GlobalMonitor>,
    event: core::cell::Cell<MemEvent>,
    native_ok: core::cell::Cell<u64>,
    native_failed: core::cell::Cell<u64>,
}

impl<'a> SystemJitMemory<'a> {
    fn new(system: &'a SystemMemory, state: &'a CpuMemState, code_ranges: &'a CodeRanges) -> Self {
        Self::with_code(system, state, CodeView::Map(code_ranges))
    }

    fn with_code(system: &'a SystemMemory, state: &'a CpuMemState, code_ranges: CodeView<'a>) -> Self {
        SystemJitMemory {
            view: CpuMemory::new(system, state),
            code_ranges,
            fast_tlb: core::ptr::null(),
            fast_tlb_stores: core::ptr::null(),
            monitor: None,
            event: core::cell::Cell::new(MemEvent::None),
            native_ok: core::cell::Cell::new(0),
            native_failed: core::cell::Cell::new(0),
        }
    }

    /// Record a successful native access at `va` (host page `host`) in the inline TLB.
    ///
    /// A store tag is withheld while a reservation may cover the page: see
    /// [SystemJitMemory::monitor].
    fn fill_fast_tlb(&self, va: u64, pa: u64, block: bool, host: u64, store: bool) {
        if store
            && self
                .monitor
                .is_some_and(|monitor| monitor.may_reserve_page(pa))
        {
            return;
        }
        // SAFETY: set together with `fast_tlb`, to the same FastTlb's live bookkeeping.
        let stores = unsafe { &*self.fast_tlb_stores };
        fast_tlb_fill(self.fast_tlb, stores, va, pa, block, host, store);
    }

    fn take_event(&self) -> MemEvent {
        self.event.replace(MemEvent::None)
    }

    fn take_native(&self) -> (u64, u64) {
        (self.native_ok.replace(0), self.native_failed.replace(0))
    }

    /// Execute one exclusive instruction for a translated block.
    ///
    /// A store is first translated and checked against the translated-code ranges: an exclusive
    /// store into guest text must be refused *before* it writes, exactly like the native
    /// load/store template, so the dispatcher can drop the stale blocks and replay the store
    /// under the interpreter. The access itself is [exec_exclusive_word], the same function the
    /// interpreter's exclusive path delegates to, so monitor and page-generation semantics are
    /// identical on both paths.
    fn exclusive_word(
        &mut self,
        state: &mut CpuState,
        monitor: &GlobalMonitor,
        cpu: usize,
        word: u32,
    ) -> u64 {
        if let Some((va, total, is_store)) = exclusive_access(state, word)
            && is_store
            && let Ok(translation) = self.view.translate_va(va, Access::Write, total)
            && self.overlaps_code(translation.pa, total)
        {
            self.event.set(MemEvent::Smc { va, len: total });
            self.native_failed.set(self.native_failed.get() + 1);
            return 1;
        }
        let result = exec_exclusive_word(
            state,
            self.view.state(),
            self.view.system(),
            monitor,
            cpu,
            word,
        );
        // A load-exclusive just took a reservation: from here on every store of this chain
        // must go through the thunk, which bumps the page generations the matching
        // store-exclusive checks.
        if !self.fast_tlb.is_null() && self.monitor.is_some() {
            // SAFETY: set together with `fast_tlb`, to the same FastTlb's live bookkeeping.
            let stores = unsafe { &*self.fast_tlb_stores };
            if stores.epoch.get() != monitor.epoch() {
                fast_tlb_drop_writes(self.fast_tlb, stores, DropWrites::Reserved(monitor));
            }
        }
        match result {
            Ok(()) => {
                self.native_ok.set(self.native_ok.get() + 1);
                0
            }
            Err(_) => {
                self.native_failed.set(self.native_failed.get() + 1);
                1
            }
        }
    }

    /// Whether a physical access of `chunk` bytes may be performed directly.
    ///
    /// The 16-byte preflight is deliberately conservative: a pair helper performs two accesses,
    /// and rejecting a pair whose first half is in RAM but whose second half is not avoids a
    /// partial side effect that the interpreter fallback would then replay. No valid guest
    /// access sits within 15 bytes of the end of RAM, so this never rejects ordinary data.
    fn ram_ok(&self, pa: u64, chunk: usize) -> bool {
        let preflight = core::cmp::max(chunk, 16) as u64;
        self.view.system().ram().contains(pa, preflight)
    }

    fn fail(&self, va: u64, kind: MemErrorKind) -> MemError {
        MemError::new(va, kind)
    }

    /// Whether [pa, pa + len) overlaps any guest code we have translated.
    ///
    /// Ranges are kept per physical page and split at page boundaries when recorded, so this is
    /// one map lookup plus a short scan of the blocks that start in that page. A write next to
    /// translated code (the common bare-metal layout with code and data in one page) does not
    /// trigger an invalidation.
    fn overlaps_code(&self, pa: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let end = pa.saturating_add(len);
        let mut page = pa & !PAGE_MASK;
        while page < end {
            if self.code_ranges.overlaps_in_page(page, pa, end) {
                return true;
            }
            page = page.wrapping_add(PAGE_SIZE);
        }
        false
    }

    /// Execute one `DC ZVA`: zero the 64-byte line at `va` through the stage-1 view.
    ///
    /// This mirrors the interpreter's own `DC ZVA` (`rox-interp`'s system path) operation for
    /// operation: a 64-byte read preflight so a fault cannot leave a half-zeroed line, then the
    /// zeroing store. The read and the write go through the same view a native load/store uses,
    /// so a line over MMIO or over translated code reports `MemEvent::Mmio`/`MemEvent::Smc` and
    /// the caller runs the instruction through the interpreter instead — the zeroing store is
    /// idempotent, so replaying it after a partial write is safe.
    fn zero_line(&mut self, va: u64) -> Result<(), MemError> {
        // The inline TLB's store tag already proves a writable, non-code RAM page.
        if !self.fast_tlb.is_null() && va & 63 == 0 {
            let index = rox_t1::system_tlb_index(va);
            // SAFETY: as in [fast_tlb_fill]: the live entry array of this vCPU's FastTlb.
            let (entry, context) = unsafe {
                (
                    (*self.fast_tlb.add(index)).get(),
                    (*self.fast_tlb.sub(1)).get().pa,
                )
            };
            if entry.write == va & !PAGE_MASK | context {
                // SAFETY: a store tag maps this VA page onto one 4 KiB RAM page's host bytes
                // (see [FastTlb]); the 64-byte aligned line lies inside it.
                unsafe {
                    core::ptr::write_bytes(va.wrapping_add(entry.addend) as *mut u8, 0, 64);
                }
                return Ok(());
            }
        }
        let mut probe = [0u8; 64];
        self.read(va, &mut probe)?;
        self.write(va, &[0u8; 64])?;
        if !self.fast_tlb.is_null()
            && self.view.enabled()
            && let Ok(translation) = self.view.translate_va(va, Access::Write, 64)
            && self.view.system().ram().contains(translation.pa, 64)
            && !self
                .code_ranges
                .page_has_code(translation.pa & !PAGE_MASK)
            && let Some(host) = self.view.system().ram().page_host_ptr(translation.pa)
        {
            self.fill_fast_tlb(
                va,
                translation.pa,
                translation.level != 3,
                host as u64,
                true,
            );
        }
        Ok(())
    }

    /// A [rox_t1::SYSTEM_MEMORY_PROBE] request: check the access the way [Self::native_access]
    /// would and fill the inline TLB for it, without touching memory. The caller performs the
    /// access through the interpreter helper either way, so the result is only advisory.
    fn probe_access(&mut self, va: u64, request: u64) -> u64 {
        let load = request & 0x3 == 0;
        let total = (request >> 8) & 0xff;
        if self.fast_tlb.is_null()
            || total == 0
            || (va & PAGE_MASK).saturating_add(total) > PAGE_SIZE
        {
            return 1;
        }
        let (pa, block) = if self.view.enabled() {
            let access = if load { Access::Read } else { Access::Write };
            let Ok(translation) = self.view.translate_va(va, access, total) else {
                self.view.clear_fault();
                return 1;
            };
            (translation.pa, translation.level != 3)
        } else {
            (va, false)
        };
        if !self.ram_ok(pa, total as usize)
            || (!load && self.code_ranges.page_has_code(pa & !PAGE_MASK))
        {
            return 1;
        }
        let Some(host) = self.view.system().ram().page_host_ptr(pa) else {
            return 1;
        };
        self.fill_fast_tlb(va, pa, block, host as u64, !load);
        0
    }

    /// The native system load/store template's memory operation.
    ///
    /// `request` packs the direction in bits 0..1 (0 = load, 1 = store), the pair flag in
    /// bit 2 and the element size in bits 8..15. It returns 0 after performing the access and
    /// 1 when the generated template must execute the instruction through the interpreter
    /// helper instead. The refusal path deliberately does not set an event: the helper will see
    /// the same MMIO/SMC condition and record it exactly as before.
    fn native_access(&mut self, va: u64, request: u64, payload: *mut u64) -> u64 {
        if request & rox_t1::SYSTEM_MEMORY_PROBE != 0 {
            return self.probe_access(va, request);
        }
        let load = request & 0x3 == 0;
        let pair = request & 0x4 != 0;
        let size = ((request >> 8) & 0xff) as usize;
        if !matches!(size, 1 | 2 | 4 | 8) || payload.is_null() {
            self.native_failed.set(self.native_failed.get() + 1);
            return 1;
        }
        let total = size * if pair { 2 } else { 1 };
        // A guest access that crosses a page boundary may translate each half separately; the
        // thunk only proves the first page, so let the interpreter helper handle it.
        if (va & PAGE_MASK).saturating_add(total as u64) > PAGE_SIZE {
            self.native_failed.set(self.native_failed.get() + 1);
            return 1;
        }
        let (pa, block) = if !self.view.enabled() {
            (va, false)
        } else {
            let access = if load { Access::Read } else { Access::Write };
            match self.view.translate_va(va, access, total as u64) {
                Ok(translation) => (translation.pa, translation.level != 3),
                Err(_) => {
                    self.native_failed.set(self.native_failed.get() + 1);
                    return 1;
                }
            }
        };
        if !self.ram_ok(pa, total) {
            self.native_failed.set(self.native_failed.get() + 1);
            return 1;
        }
        if !load && self.overlaps_code(pa, total as u64) {
            self.native_failed.set(self.native_failed.get() + 1);
            return 1;
        }
        let mut bytes = [0u8; 16];
        if load {
            if self
                .view
                .system()
                .physical_read(pa, &mut bytes[..total])
                .is_err()
            {
                self.native_failed.set(self.native_failed.get() + 1);
                return 1;
            }
            let element = |offset: usize| {
                let mut raw = [0u8; 8];
                raw[..size].copy_from_slice(&bytes[offset..offset + size]);
                u64::from_le_bytes(raw)
            };
            let first = element(0);
            // SAFETY: the generated code passes a pointer to its own two-slot stack payload,
            // valid for the duration of this call.
            unsafe {
                *payload = first;
                if pair {
                    *payload.add(1) = element(size);
                }
            }
        } else {
            // SAFETY: as above; a store's payload was written by the generated code.
            let first = unsafe { *payload };
            bytes[..size].copy_from_slice(&first.to_le_bytes()[..size]);
            if pair {
                // SAFETY: the pair payload has two initialized elements written by generated code.
                let second = unsafe { *payload.add(1) };
                bytes[size..2 * size].copy_from_slice(&second.to_le_bytes()[..size]);
            }
            if self
                .view
                .system()
                .physical_write(pa, &bytes[..total])
                .is_err()
            {
                self.native_failed.set(self.native_failed.get() + 1);
                return 1;
            }
        }
        if !self.fast_tlb.is_null()
            && (load || !self.code_ranges.page_has_code(pa & !PAGE_MASK))
            && let Some(host) = self.view.system().ram().page_host_ptr(pa)
        {
            self.fill_fast_tlb(va, pa, block, host as u64, !load);
        }
        self.native_ok.set(self.native_ok.get() + 1);
        0
    }
}

impl Memory for SystemJitMemory<'_> {
    fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        self.view.clear_fault();
        if buf.is_empty() {
            return Ok(());
        }
        if !self.view.enabled() {
            if !self.ram_ok(addr, buf.len()) {
                self.event.set(MemEvent::Mmio);
                return Err(self.fail(addr, MemErrorKind::Permission));
            }
            return self.view.system().physical_read(addr, buf);
        }
        let mut done = 0usize;
        while done < buf.len() {
            let va = addr.wrapping_add(done as u64);
            let page_left = (PAGE_SIZE - (va & PAGE_MASK)) as usize;
            let chunk = core::cmp::min(buf.len() - done, page_left);
            let translation = self.view.translate_va(va, Access::Read, chunk as u64)?;
            if !self.ram_ok(translation.pa, chunk) {
                self.event.set(MemEvent::Mmio);
                return Err(self.fail(va, MemErrorKind::Permission));
            }
            self.view
                .system()
                .physical_read(translation.pa, &mut buf[done..done + chunk])?;
            done += chunk;
        }
        Ok(())
    }

    fn write(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        self.view.clear_fault();
        if buf.is_empty() {
            return Ok(());
        }
        if !self.view.enabled() {
            if !self.ram_ok(addr, buf.len()) {
                self.event.set(MemEvent::Mmio);
                return Err(self.fail(addr, MemErrorKind::Permission));
            }
            let pa = addr;
            if self.overlaps_code(pa, buf.len() as u64) {
                self.event.set(MemEvent::Smc {
                    va: addr,
                    len: buf.len() as u64,
                });
                return Err(self.fail(addr, MemErrorKind::Permission));
            }
            return self.view.system().physical_write(addr, buf);
        }
        let mut done = 0usize;
        while done < buf.len() {
            let va = addr.wrapping_add(done as u64);
            let page_left = (PAGE_SIZE - (va & PAGE_MASK)) as usize;
            let chunk = core::cmp::min(buf.len() - done, page_left);
            let translation = self.view.translate_va(va, Access::Write, chunk as u64)?;
            if !self.ram_ok(translation.pa, chunk) {
                self.event.set(MemEvent::Mmio);
                return Err(self.fail(va, MemErrorKind::Permission));
            }
            if self.overlaps_code(translation.pa, chunk as u64) {
                self.event.set(MemEvent::Smc {
                    va,
                    len: chunk as u64,
                });
                return Err(self.fail(va, MemErrorKind::Permission));
            }
            self.view
                .system()
                .physical_write(translation.pa, &buf[done..done + chunk])?;
            done += chunk;
        }
        Ok(())
    }

    fn fetch(&self, pc: u64) -> Result<u32, MemError> {
        self.view.fetch(pc)
    }
}

/// The generated native memory template's entry point.
///
/// The context's lifetime is erased to `'static` only for the duration of the call; the
/// value it points at is the `SystemJitMemory` stack object owned by `SystemJit::run`.
unsafe extern "sysv64" fn system_memory_op(
    mem: *mut (),
    va: u64,
    request: u64,
    payload: *mut u64,
) -> u64 {
    // SAFETY: the generated code only calls this with the `*mut M` stored in the helper
    // context it was invoked with, and that object outlives the call.
    let view = unsafe { &mut *(mem as *mut SystemJitMemory<'static>) };
    view.native_access(va, request, payload)
}

/// The machine context one system-instruction helper call needs.
///
/// It lives on the dispatcher's stack for exactly one block invocation and is reached through
/// [rox_t1::SystemHooks], so nothing here is global and two vCPUs on two host threads never
/// share one.
struct SysRegCall<'a> {
    /// The vCPU's machine-owned registers, borrowed disjointly from its `CpuState`.
    parts: SysRegParts<'a>,
    /// The machine's GIC, for the `ICC_*` CPU-interface registers.
    gic: &'a SharedGic,
    /// The block's stage-1 memory view, for `DC ZVA` (the one system instruction that writes
    /// guest memory). Same convention as the helper frame's memory pointer: an opaque pointer
    /// to a stack object that outlives the call.
    memory: *mut (),
    /// The architectural counter at the start of the dispatch, when the dispatcher keeps
    /// in-block counter reads exact (the deterministic cooperative backend).
    counter: Option<u64>,
    /// The counter stands still between wall-clock syncs: reads return `counter` itself.
    frozen: bool,
    /// Instructions the invocation retired before the current system instruction, written by
    /// the trampoline through [SystemHooks::retired] before every call.
    retired: u64,
}

/// The machine context one load/store exclusive helper call needs.
///
/// The view is the same `SystemJitMemory` the block runs against, so stage-1 translation, RAM
/// classification and the self-modifying-code check are shared with the native load/store
/// template. The monitor is the machine-wide reservation table; `cpu` selects this vCPU's slot.
struct ExclusiveCall<'a> {
    view: *mut (),
    monitor: &'a GlobalMonitor,
    cpu: usize,
}

/// The generated exclusive helper template's entry point.
///
/// The generated code passes the `*mut CpuState` of the current block invocation and the opaque
/// [ExclusiveCall] the dispatcher installed for it.
unsafe extern "sysv64" fn system_exclusive_op(
    state: *mut CpuState,
    ctx: *mut (),
    _pc: u64,
    word: u32,
) -> u64 {
    // SAFETY: the generated code only calls this with the `ExclusiveCall` the dispatcher
    // installed for this invocation, and that stack object outlives the call.
    let call = unsafe { &mut *(ctx as *mut ExclusiveCall<'static>) };
    // SAFETY: `state` is the `CpuState` the block was invoked with, exclusively borrowed for
    // the duration of the call.
    let state = unsafe { &mut *state };
    // SAFETY: the view is the `SystemJitMemory` the same invocation is executing against.
    // SAFETY: as above; the erased pointer is the `SystemJitMemory` the same invocation is
    // executing against, so the lifetime is that stack object's.
    let view = unsafe { &mut *(call.view as *mut SystemJitMemory<'static>) };
    view.exclusive_word(state, call.monitor, call.cpu, word)
}

/// The generated system-instruction helper template's entry point.
///
/// The generated code passes the `*mut CpuState` of the current block invocation and the opaque
/// context installed for it; the lifetime of that context is erased to `'static` only for the
/// duration of the call.
unsafe extern "sysv64" fn system_sysreg_op(
    state: *mut CpuState,
    ctx: *mut (),
    pc: u64,
    word: u32,
) -> u64 {
    // SAFETY: the generated code only calls this with the `SysRegCall` the dispatcher installed
    // for this invocation, and that stack object outlives the call.
    let call = unsafe { &mut *(ctx as *mut SysRegCall<'static>) };
    // SAFETY: `state` is the `CpuState` the block was invoked with, exclusively borrowed for
    // the duration of the call.
    let state = unsafe { &mut *state };
    // `DC ZVA` is the only system instruction with a memory operand. The interpreter zeroes the
    // 64-byte line through the vCPU's stage-1 view, and so does this: the view's write path does
    // the translation, the MMIO classification and the self-modifying-code check, so a line that
    // covers translated code refuses the write exactly like a store does and the dispatcher
    // replays the instruction after dropping the stale blocks.
    if word & 0xFFFF_FFE0 == 0xD50B_7420 {
        // SAFETY: the dispatcher installed this view for the invocation that is calling now, and
        // it outlives the call, exactly like the memory pointer in the helper frame.
        let view = unsafe { &mut *(call.memory as *mut SystemJitMemory<'static>) };
        let va = state.xr((word & 0x1f) as Reg);
        return match view.zero_line(va) {
            Ok(()) => {
                state.pc = pc.wrapping_add(4);
                0
            }
            Err(_) => 1,
        };
    }
    // The counter the interpreter would publish for this very instruction: the dispatch's
    // starting value plus every instruction retired before it in this invocation.
    if let Some(base) = call.counter {
        let retired = if call.frozen { 0 } else { call.retired };
        call.parts
            .sysregs
            .set_cntvct_el0(base.wrapping_add(retired));
    }
    crate::cpu::exec_sysreg(state, &mut call.parts, Some(call.gic), pc, word)
}

/// Map the code cache, falling back to a per-process slot when the architectural base is
/// already taken.
///
/// [Cache::new] maps at [`rox_cache::CACHE_BASE`], which is a single address range. A library
/// user normally creates one machine, but the test suite runs several JIT-equipped machines in
/// one process; the later ones would fail to map. The fallback keeps the same 2..4 GiB code
/// window and a u32 code address, and is never used by a normal single-machine run.
fn map_cache(bytes: usize) -> Option<Cache> {
    if let Ok(cache) = Cache::new(bytes) {
        return Some(cache);
    }
    // The test suite runs many JIT-equipped machines in one process. A fallback slot only has
    // to hold a test program, so shrinking it from 128 MiB to 16 MiB multiplies the number of
    // slots inside the same 2..4 GiB code window (and a long-running fallback machine still
    // recycles its cache when it fills).
    let fallback = bytes.min(8 << 20);
    let base = next_fallback_base(2 * fallback as u64)?;
    Cache::new_at(base, fallback).ok()
}

/// Bytes one fallback slot reserves in the shared post-primary window.
///
/// Every fallback machine, whether it owns one cache or one cache per vCPU, consumes at most
/// 8 MiB of code and 16 MiB of address space. Keeping one stride for both mapping paths means
/// the cooperative and sharded allocators cannot hand out overlapping slots.
const FALLBACK_STRIDE: u64 = 16 << 20;

/// Reserve the next fallback slot above the primary machine's double mapping.
///
/// The first machine in a process maps at [rox_cache::CACHE_BASE] and may reserve up to
/// `2 * DEFAULT_CODE_CACHE` (512 MiB double-mapped). Fallback machines start above that window
/// so they can never overlap it.
fn next_fallback_base(span: u64) -> Option<u64> {
    use core::sync::atomic::AtomicUsize;
    static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let base = rox_cache::CACHE_BASE
        .checked_add(4 * (DEFAULT_CODE_CACHE as u64))?
        .checked_add(FALLBACK_STRIDE.checked_mul(slot as u64)?)?;
    if base.checked_add(span.max(FALLBACK_STRIDE))? > rox_cache::CACHE_END {
        return None;
    }
    Some(base)
}

/// Host `SIGFPE`/`SIGTRAP` handler for [`T1Config::fp_trap`] in system mode.
///
/// Generated FP templates run with [`rox_t1::FP_TRAP_MXCSR`] so common operations execute bare
/// host SSE instructions with zero per-op result checks. The rare operation that raises an
/// unmasked SSE exception traps to [`handle_signal`], which redirects `RIP` to the template's
/// flag-exact path ([`T1::fp_trap_resume`]) — or single-steps an unrecorded instruction with
/// exceptions masked and re-arms on `SIGTRAP`.
///
/// Each thread stores its active `&T1` in TLS only for the duration of
/// `run_block_system_with_frame`; the faulting thread itself exclusively owns that `T1` while
/// inside generated code, so the lookup is lock-free and race-free on both cooperative and
/// host-thread backends.
mod fp_trap {
    use std::sync::Mutex;

    use rox_t1::T1;

    use super::KernelState;

    /// Whether `fp_trap` is active for system-mode translations.
    pub(super) fn enabled() -> bool {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            if std::env::var_os("ROX_FP_TRAP").is_some_and(|v| v == "0") {
                return false;
            }
            install();
            true
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            false
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[derive(Clone, Copy)]
    struct ActiveTarget {
        ptr: *const (),
        lookup: Option<unsafe fn(*const (), u64) -> Option<u64>>,
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    impl ActiveTarget {
        const NONE: Self = Self {
            ptr: core::ptr::null(),
            lookup: None,
        };
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    unsafe fn lookup_exclusive(ptr: *const (), pc: u64) -> Option<u64> {
        // SAFETY: `ptr` points to this thread's exclusively borrowed `T1` while in JIT code.
        unsafe { (*ptr.cast::<T1>()).fp_trap_resume(pc) }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    unsafe fn lookup_shared(ptr: *const (), pc: u64) -> Option<u64> {
        // SAFETY: `ptr` points to the live `Mutex<KernelState>` for the duration of the guard;
        // this thread never holds that mutex while executing JIT code, so locking cannot deadlock.
        let mutex = unsafe { &*ptr.cast::<Mutex<KernelState>>() };
        let guard = mutex.lock().ok()?;
        guard.cpu.t1.fp_trap_resume(pc)
    }

    /// RAII guard registering the current thread's active `T1` while generated code runs.
    pub(super) struct Guard {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        prev: ActiveTarget,
    }

    #[inline]
    pub(super) fn enter(t1: &T1) -> Guard {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let target = ActiveTarget {
                ptr: (t1 as *const T1).cast::<()>(),
                lookup: Some(lookup_exclusive),
            };
            let prev = ACTIVE_T1.with(|slot| slot.replace(target));
            Guard { prev }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = t1;
            Guard {}
        }
    }

    #[inline]
    pub(super) fn enter_shared(kernel: &Mutex<KernelState>) -> Guard {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let target = ActiveTarget {
                ptr: (kernel as *const Mutex<KernelState>).cast::<()>(),
                lookup: Some(lookup_shared),
            };
            let prev = ACTIVE_T1.with(|slot| slot.replace(target));
            Guard { prev }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = kernel;
            Guard {}
        }
    }

    impl Drop for Guard {
        #[inline]
        fn drop(&mut self) {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            ACTIVE_T1.with(|slot| slot.set(self.prev));
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    std::thread_local! {
        static ACTIVE_T1: core::cell::Cell<ActiveTarget> = const { core::cell::Cell::new(ActiveTarget::NONE) };
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    mod linux {
        use core::ffi::c_int;
        use std::sync::Once;

        use super::ACTIVE_T1;

        const SIGTRAP: c_int = 5;
        const SIGFPE: c_int = 8;
        const SA_SIGINFO: c_int = 4;
        const SA_RESTART: c_int = 0x1000_0000;
        const SA_NODEFER: c_int = 0x4000_0000;
        const SIG_IGN: usize = 1;

        /// Byte offsets into Linux x86-64 `ucontext_t` and its `fpstate` (`FXSAVE` image).
        const UCONTEXT_RIP_OFFSET: usize = 40 + 16 * 8;
        const UCONTEXT_EFLAGS_OFFSET: usize = 40 + 17 * 8;
        const UCONTEXT_FPREGS_OFFSET: usize = 40 + 23 * 8;
        const FPSTATE_MXCSR_OFFSET: usize = 24;
        const EFLAGS_TF: u64 = 0x100;
        const MXCSR_MASKS: u32 = 0x1f80;
        const MXCSR_FLAGS: u32 = 0x3f;

        /// glibc's `struct sigaction` on x86-64 Linux.
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SigAction {
            handler: usize,
            mask: [u64; 16],
            flags: c_int,
            restorer: usize,
        }

        const EMPTY_ACTION: SigAction = SigAction {
            handler: 0,
            mask: [0; 16],
            flags: 0,
            restorer: 0,
        };

        unsafe extern "C" {
            fn sigaction(signo: c_int, act: *const SigAction, old: *mut SigAction) -> c_int;
        }

        static INSTALL: Once = Once::new();
        static mut PREV_FPE: SigAction = EMPTY_ACTION;
        static mut PREV_TRAP: SigAction = EMPTY_ACTION;

        pub(super) fn install() {
            INSTALL.call_once(|| {
                let act = SigAction {
                    handler: handle_signal as *const () as usize,
                    mask: [0; 16],
                    flags: SA_SIGINFO | SA_RESTART | SA_NODEFER,
                    restorer: 0,
                };
                // SAFETY: `INSTALL` runs once before any system-mode `fp_trap` block executes;
                // `PREV_FPE`/`PREV_TRAP` are written here and only read afterwards.
                unsafe {
                    let _ = sigaction(SIGFPE, &act, core::ptr::addr_of_mut!(PREV_FPE));
                    let _ = sigaction(SIGTRAP, &act, core::ptr::addr_of_mut!(PREV_TRAP));
                }
            });
        }

        extern "C" fn handle_signal(
            signo: c_int,
            info: *mut core::ffi::c_void,
            context: *mut core::ffi::c_void,
        ) {
            let target = ACTIVE_T1.with(|slot| slot.get());
            if let Some(lookup) = target.lookup
                && !context.is_null()
            {
                let base = context.cast::<u8>();
                // SAFETY: the kernel passes a valid `ucontext_t` to an `SA_SIGINFO` handler.
                let (rip, eflags, fpregs) = unsafe {
                    (
                        base.add(UCONTEXT_RIP_OFFSET).cast::<u64>(),
                        base.add(UCONTEXT_EFLAGS_OFFSET).cast::<u64>(),
                        base.add(UCONTEXT_FPREGS_OFFSET)
                            .cast::<*mut u8>()
                            .read_unaligned(),
                    )
                };
                if !fpregs.is_null() {
                    // SAFETY: `fpregs` points to the thread's saved FXSAVE image.
                    let mxcsr = unsafe { fpregs.add(FPSTATE_MXCSR_OFFSET).cast::<u32>() };
                    // SAFETY: reading saved MXCSR and EFLAGS from `ucontext_t`.
                    let (csr, flags) = unsafe { (mxcsr.read_unaligned(), eflags.read_unaligned()) };
                    if signo == SIGTRAP {
                        if flags & EFLAGS_TF != 0 && csr & MXCSR_MASKS == MXCSR_MASKS {
                            // SAFETY: clearing TF and re-arming `FP_TRAP_MXCSR` in `ucontext_t`.
                            unsafe {
                                eflags.write_unaligned(flags & !EFLAGS_TF);
                                mxcsr.write_unaligned(
                                    (csr & !(MXCSR_MASKS | MXCSR_FLAGS)) | rox_t1::FP_TRAP_MXCSR,
                                );
                            }
                            return;
                        }
                    } else if signo == SIGFPE {
                        let pending = csr & MXCSR_FLAGS & !((csr & MXCSR_MASKS) >> 7);
                        if pending != 0 {
                            // SAFETY: reading faulting RIP and consulting the active `T1`.
                            let pc = unsafe { rip.read_unaligned() };
                            // SAFETY: `target` was installed by an active `fp_trap::Guard`.
                            match unsafe { lookup(target.ptr, pc) } {
                                Some(replay) => {
                                    // SAFETY: redirecting RIP to the template's flag-exact path.
                                    unsafe {
                                        rip.write_unaligned(replay);
                                        mxcsr.write_unaligned(csr & !MXCSR_FLAGS);
                                    }
                                    return;
                                }
                                None => {
                                    // SAFETY: masking SSE exceptions for one single-stepped op.
                                    unsafe {
                                        mxcsr.write_unaligned((csr & !MXCSR_FLAGS) | MXCSR_MASKS);
                                        eflags.write_unaligned(flags | EFLAGS_TF);
                                    }
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            // Not a system-JIT FP trap: chain to the previous handler or restore SIG_DFL.
            // SAFETY: `PREV_FPE`/`PREV_TRAP` were initialized once in `install()`.
            let prev = unsafe {
                if signo == SIGFPE {
                    PREV_FPE
                } else {
                    PREV_TRAP
                }
            };
            if prev.handler == SIG_IGN {
                return;
            }
            if prev.handler != 0 {
                if prev.flags & SA_SIGINFO != 0 {
                    // SAFETY: chaining to a previously installed `SA_SIGINFO` handler.
                    let func: extern "C" fn(c_int, *mut core::ffi::c_void, *mut core::ffi::c_void) =
                        unsafe { core::mem::transmute(prev.handler) };
                    func(signo, info, context);
                    return;
                }
                // SAFETY: chaining to a previously installed single-arg signal handler.
                let func: extern "C" fn(c_int) = unsafe { core::mem::transmute(prev.handler) };
                func(signo);
                return;
            }
            // SAFETY: restoring SIG_DFL so the faulting instruction terminates with default action.
            unsafe {
                let _ = sigaction(signo, &EMPTY_ACTION, core::ptr::null_mut());
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    use linux::install;
}

/// Translator configuration and dispatch bounds shared by both backends.
fn system_config(schedule: JitSchedule) -> (T1Config, u64, u64) {
    // Chaining, indirect dispatch and the tracked retired count are what make this a
    // system dispatcher rather than a per-block T1 runner. Call pairing stays off: a
    // paired host call nests two block bodies in one invocation, which would break the
    // current-block bookkeeping the limit and the exact retired count rely on.
    // Native memory templates can be disabled for A/B measurement or to isolate a
    // suspected template bug; the dispatcher then routes every access through the
    // single-instruction helper exactly as the first system-JIT slice did.
    let native_memory = std::env::var_os("ROX_SYSTEM_JIT_NO_NATIVE").is_none();
    // The system-instruction helper is the same kind of switch: (`ROX_SYSTEM_JIT_NO_SYSREG=1`)
    // restores the whole-block refusal for the whole family (`MRS`/`MSR`, the barriers,
    // `WFI`/`WFE`, `TLBI` and cache maintenance), which is both the A/B measurement and the
    // isolation path for a suspected template bug.
    let sysreg = std::env::var_os("ROX_SYSTEM_JIT_NO_SYSREG").is_none();
    let native_neon = std::env::var_os("ROX_SYSTEM_JIT_NO_NEON").is_none();
    let call_pairing = std::env::var_os("ROX_SYSTEM_JIT_NO_CALL_PAIRING").is_none();
    let fp_no_flags = std::env::var_os("ROX_FP_NO_FLAGS").is_some_and(|v| v != "0");
    let fp_host_nan = std::env::var_os("ROX_FP_HOST_NAN").is_some_and(|v| v != "0");
    let (max_insns, dispatch_limit, scheduler_quantum, single_step) = match schedule {
        JitSchedule::Quantum => (1, 1, DEFAULT_SCHEDULER_QUANTUM, true),
        JitSchedule::Chained => (MAX_BLOCK_INSNS, CHAIN_INSNS, 0, false),
    };
    let config = T1Config {
        system_mem: true,
        system_mem_native: native_memory,
        chain: true,
        call_pairing: call_pairing && !single_step,
        // A single-step block is only ever entered at its root, so neither a shadow-map
        // probe nor a chained edge may jump into its body entry.
        indirect_dispatch: !single_step,
        helper_calls: true,
        helper_memory: false,
        // `MRS`/`MSR` run through the machine's own system-register thunk (see
        // [crate::cpu::exec_sysreg]) instead of refusing the block.
        helper_sysreg: sysreg,
        native_sve: false,
        // Register-only NEON and scalar FP templates (the structure loads/stores use the inline
        // TLB when enabled). `ROX_SYSTEM_JIT_NO_NEON=1` restores the refusal for A/B measurement.
        native_neon,
        // The machine advertises no SVE/SME (ID_AA64PFR0_EL1), so no guest can observe Z:
        // skip the lazy V/Z alias marks and the Z rebuild on every exit from translated code.
        neon_z_alias: false,
        // Exact FP through host exception traps (no per-operation MXCSR/NaN checks).
        fp_trap: native_neon && !single_step && !fp_no_flags && fp_trap::enabled(),
        fp_no_flags,
        fp_host_nan,
        // A single-step dispatch runs exactly one block per call, so the dispatcher reads
        // the retired count off the block metadata and the body entry skips the
        // counter/limit check (and its two frame stores) entirely.
        count_retired: !single_step,
        single_step,
        max_insns,
        // Low-half (user) blocks survive address-space switches and are checked per page at
        // dispatch ([VcpuJit::check_low_page]), so translated code may not link into another
        // low page behind the dispatcher's back.
        system_page_local_below: LOW_HALF_END,
        ..T1Config::default()
    };
    (config, dispatch_limit, scheduler_quantum)
}

/// Round a byte count down to a whole number of guest/host pages.
fn page_floor(bytes: usize) -> usize {
    bytes & !(PAGE_SIZE as usize - 1)
}

/// Map one independent code-cache shard per vCPU.
///
/// The host-thread backend must allocate code concurrently from several threads, and
/// [rox_cache::Cache] hands out bytes through a mutable bump allocator. Giving each vCPU its
/// own shard turns that machine-wide lock into one lock per vCPU: a shard's cache is only ever
/// written by the vCPU that executes its blocks, so chain patches, the block map and the bump
/// allocator are single-writer state. A shard owns its cache outright, which is also why a full
/// shard can be recycled without stopping the other vCPUs.
///
/// The first machine in a process gets the architectural [rox_cache::CACHE_BASE] window; the
/// test suite's later machines fall back to a small per-process slot, exactly like
/// [map_cache]. Shard i is mapped at base + i * 2 * per_shard, so every shard's double
/// mapping stays disjoint and inside the 2..4 GiB code window.
fn map_cache_shards(total_bytes: usize, count: u32, shared_kernel: bool) -> Option<Vec<Cache>> {
    let count = usize::try_from(count).ok()?;
    let max_shards = MAX_JIT_CPUS as usize + usize::from(shared_kernel);
    if count == 0 || count > max_shards {
        return None;
    }
    let sizes = shard_capacities(total_bytes.min(2 * DEFAULT_CODE_CACHE), count, shared_kernel)?;
    let try_map = |base: u64, sizes: &[usize]| -> Option<Vec<Cache>> {
        let mut caches = Vec::with_capacity(sizes.len());
        let mut at = base;
        for &size in sizes {
            caches.push(Cache::new_at(at, size).ok()?);
            at = at.checked_add((2 * size) as u64)?;
        }
        Some(caches)
    };
    let span: usize = sizes.iter().map(|size| 2 * size).sum();
    // The primary window reserves up to 2 * DEFAULT_CODE_CACHE bytes (512 MiB double-mapped)
    // before the fallback allocator starts.
    if (span as u64) <= 4 * (DEFAULT_CODE_CACHE as u64) {
        let caches = try_map(rox_cache::CACHE_BASE, &sizes);
        if caches.is_some() {
            return caches;
        }
    }

    // The test suite runs several JIT-equipped machines in one process; keep a fallback slot
    // small and above the primary machine's full double mapping.
    let fallback_sizes = shard_capacities(total_bytes.min(8 << 20), count, shared_kernel)?;
    let span: u64 = fallback_sizes.iter().map(|size| 2 * *size as u64).sum();
    let base = next_fallback_base(span)?;
    try_map(base, &fallback_sizes)
}

/// Split a code-cache budget across shards. When `shared_kernel` is true, the last shard is
/// the shared kernel cache and gets half the budget while each vCPU shard shares the other half
/// for user-space code.
fn shard_capacities(total: usize, count: usize, shared_kernel: bool) -> Option<Vec<usize>> {
    let max_shards = MAX_JIT_CPUS as usize + usize::from(shared_kernel);
    if count == 0 || count > max_shards {
        return None;
    }
    let weights: Vec<usize> = if shared_kernel && count > 1 {
        let vcpus = count - 1;
        let mut w = alloc::vec![1usize; vcpus];
        // Shared kernel cache gets half of the total budget (equal to all vCPU shards combined).
        w.push(vcpus.max(2));
        w
    } else {
        (0..count)
            .map(|index| match index {
                0 => 4,
                1 => 2,
                _ => 1,
            })
            .collect()
    };
    let weights = &weights[..];
    let sum: usize = weights.iter().sum();
    let mut sizes = Vec::with_capacity(count);
    let mut used = 0usize;
    for &weight in weights {
        let size = page_floor(total.saturating_mul(weight) / sum).max(PAGE_SIZE as usize);
        sizes.push(size);
        used = used.checked_add(size)?;
    }
    if used > total.max(PAGE_SIZE as usize * count) {
        return None;
    }
    Some(sizes)
}

/// Entries in a vCPU's direct-mapped block cache.
///
/// A deterministic dispatch runs one guest instruction per scheduling turn, so the block map
/// is consulted once per guest instruction. The map itself stays a `BTreeMap` (invalidation
/// and the exact retired count need it), but the hot path goes through this direct-mapped
/// front: one load and one tag compare instead of a tree walk per instruction.
const FAST_BLOCKS: usize = 4096;

/// Entries in a vCPU's direct-mapped "translation refused here" cache.
///
/// A PC that T1 has no template for is executed by the interpreter and retried by the
/// dispatcher on every execution, so a boot retires millions of identical failed translation
/// attempts. Remembering the refusal in the dispatcher turns each of them into one array probe.
const DENIED_BLOCKS: usize = 512;

/// The slot a guest PC maps to in a vCPU's fast block cache.
///
/// Guest PCs are four-byte aligned, so the low two bits carry no information; mixing the
/// page in as well keeps a straight-line run and the head of a loop from colliding.
#[inline]
fn fast_index(pc: u64) -> usize {
    (((pc >> 2) ^ (pc >> 12)) as usize) & (FAST_BLOCKS - 1)
}

/// Reasons one vCPU can report for a hand-off to the interpreter.
///
/// A refusal reason is a `&'static str` naming the T1 operation (`"system instruction"`,
/// `"load/store exclusive"`, ...). The histogram is a fixed table with a linear probe, so a
/// counted hand-off costs a handful of compares instead of a map update, and — unlike a count
/// stored in the refusal slot — it survives the refusal cache being cleared on every stage-1
/// regime change.
const REFUSAL_KINDS: usize = 16;

/// One vCPU's translator, blocks and regime.
struct VcpuJit {
    t1: T1,
    blocks: BTreeMap<u64, JitBlock>,
    /// Direct-mapped front of `blocks`, cleared whenever a block is dropped.
    fast: Vec<Option<JitBlock>>,
    /// Guest PCs whose translation T1 refused, the refusal reason and how many times the
    /// dispatcher has since handed that PC to the interpreter. Cleared whenever a block is
    /// dropped.
    denied: Vec<Option<DeniedBlock>>,
    /// Low-half block heads that have not been translated yet and how often the dispatcher
    /// saw them, as `(pc, count)` ([VcpuJit::still_cold]). A collision restarts the count.
    cold: Vec<(u64, u32)>,
    /// Translate a low-half head on its this-many-th dispatch ([COLD_RUNS]).
    cold_runs: u32,
    /// Link low-half blocks across pages once their pages are checked
    /// ([VcpuJit::remember]); `ROX_SYSTEM_JIT_NO_XLINK=1` turns it off.
    cross_page: bool,
    regime: Option<Regime>,
    /// The (EL, TTBR0) every resident low-half (TTBR0) block was translated under. The low
    /// half is only dropped when a low-half PC is dispatched under a different pair, so a
    /// syscall or interrupt (EL0 -> EL1 -> EL0 on the same TTBR0, kernel code in the high
    /// half) keeps the user process's translations. See [`VcpuJit::claim_low`].
    low_owner: Option<(u8, u64)>,
    stats: SystemJitStats,
    /// Interpreter hand-offs by refusal reason, in first-seen order.
    fallback_kinds: Vec<(&'static str, u64)>,
    /// Optional `ROX_SYSTEM_JIT_WORDS` histogram: unallocated words that caused an interpreter
    /// hand-off, by raw encoding. The reason histogram names every one of them the same, so
    /// this is what tells a slice which encoding to implement next.
    fallback_words: Option<BTreeMap<u32, u64>>,
    /// Optional `ROX_SYSTEM_JIT_REFUSALS` histogram: why T1 refused a PC, by operation name.
    refusals: Option<BTreeMap<&'static str, u64>>,
    /// The inline TLB its generated memory templates probe, when enabled ([FastTlb]).
    fast_tlb: Option<FastTlb>,
    /// A whole-TLB or ASID `TLBI` happened since this vCPU last ran: re-walk every block's
    /// code address before the next dispatch and drop the ones whose mapping changed.
    revalidate: bool,
    /// An `IC IALLU` happened: the re-walk also compares each block's code bytes.
    recheck_code: bool,
    /// A revalidation (whole-TLB/ASID `TLBI`, `IC IALLU`) is still owed to the low-half
    /// blocks. It can only be done under their own (EL, TTBR0): the `TLBI` runs at EL1, where
    /// every user page is privileged-execute-never, so re-walking user blocks there would drop
    /// all of them. The next low-half dispatch performs it ([`VcpuJit::claim_low`]).
    low_stale: bool,
    /// The owed low-half revalidation also compares code bytes.
    low_recheck_code: bool,
    /// The current low-half epoch: bumped whenever the (EL, TTBR0) pair of a low-half dispatch
    /// changes or a whole-TLB invalidation is owed. A low-half block may only be entered from
    /// the dispatcher once its page(s) were checked in this epoch ([VcpuJit::check_low_page]);
    /// translated code never links across low pages
    /// ([rox_t1::T1Config::system_page_local_below]), so that check covers every block a
    /// dispatch can reach. Zero is never a live epoch (it marks a page as unchecked).
    low_epoch: u32,
    /// Every low-half code page this vCPU has blocks on: the physical page its blocks were
    /// translated from and the epoch it was last checked in. All resident blocks touching
    /// one virtual page share that physical page; a page that now maps elsewhere loses them.
    low_pages: std::collections::HashMap<u64, LowPage>,
    /// Guest PCs of the blocks translated from each physical page (both pages of a block
    /// that straddles two; [NO_PA_PAGE] for a block whose walk failed), so a store into code
    /// finds its victims without a pass over every block. Entries may be stale (a dropped or
    /// retranslated block); a lookup checks the block's recorded physical pages.
    pa_index: BTreeMap<u64, Vec<u64>>,
}

/// [VcpuJit::pa_index] key of the blocks whose physical address is unknown.
const NO_PA_PAGE: u64 = NO_PA & !PAGE_MASK;

/// One low-half code page of a vCPU ([VcpuJit::low_pages]).
#[derive(Clone, Copy, Debug)]
struct LowPage {
    /// Physical page the resident blocks on this virtual page were translated from.
    pa: u64,
    /// The [VcpuJit::low_epoch] this page was last found mapped to `pa` in (0: unchecked).
    epoch: u32,
}

/// The outcome of [VcpuJit::check_low_page].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageCheck {
    /// The page maps (executable) to the physical page its blocks came from.
    Valid,
    /// The page does not map executable under the running regime: the interpreter takes the
    /// fault, and the blocks are kept for when the guest maps the page again.
    Unmapped,
    /// The page maps to another physical page: its blocks were dropped.
    Moved,
}

/// One remembered "T1 has no template for this PC" slot.
#[derive(Clone, Copy, Debug)]
struct DeniedBlock {
    pc: u64,
    /// The translator's reason, e.g. `"system instruction"`.
    what: &'static str,
    /// The refused encoding, for the opt-in per-word histogram. Zero when the refusal did not
    /// come with a word (`"empty block"`).
    word: u32,
}

/// The slot a guest PC maps to in a vCPU's refusal cache.
#[inline]
fn denied_index(pc: u64) -> usize {
    (((pc >> 2) ^ (pc >> 14)) as usize) & (DENIED_BLOCKS - 1)
}

impl VcpuJit {
    /// The refusal slot for this PC, if the translator already refused it.
    #[inline]
    fn denied(&self, pc: u64) -> Option<&DeniedBlock> {
        self.denied[denied_index(pc)]
            .as_ref()
            .filter(|slot| slot.pc == pc)
    }

    /// Count one interpreter hand-off under its refusal reason.
    ///
    /// `word` is only observed when the opt-in per-word histogram is on and the reason is the
    /// translator's unallocated-encoding refusal; every other fallback pays one compare.
    #[inline]
    fn count_fallback(&mut self, what: &'static str, word: u32) {
        if let Some(words) = self.fallback_words.as_mut()
            && what == "unallocated encoding"
        {
            *words.entry(word).or_insert(0) += 1;
        }
        for (kind, count) in self.fallback_kinds.iter_mut() {
            if core::ptr::eq(kind.as_ptr(), what.as_ptr()) {
                *count += 1;
                return;
            }
        }
        if self.fallback_kinds.len() < REFUSAL_KINDS {
            self.fallback_kinds.push((what, 1));
        }
    }

    /// Remember that the translator refused this PC.
    #[inline]
    fn deny(&mut self, pc: u64, word: u32, what: &'static str) {
        let slot = denied_index(pc);
        self.denied[slot] = Some(DeniedBlock { pc, what, word });
    }

    /// Count one dispatch at the untranslated low-half PC `pc`; whether it is still too cold
    /// to translate ([COLD_RUNS]).
    #[inline]
    fn still_cold(&mut self, pc: u64) -> bool {
        if self.cold_runs <= 1 || pc >= LOW_HALF_END {
            return false;
        }
        let slot = &mut self.cold[(((pc >> 2) ^ (pc >> 16)) as usize) & (COLD_SLOTS - 1)];
        if slot.0 == pc {
            slot.1 += 1;
        } else {
            *slot = (pc, 1);
        }
        slot.1 < self.cold_runs
    }

    /// Forget every remembered refusal (any code-cache invalidation can make one stale).
    #[inline]
    fn clear_denied(&mut self) {
        self.denied.fill(None);
    }

    /// The resident block at `pc` from the fast cache, if its slot holds one that may be
    /// entered without a page check.
    #[inline]
    fn fast_block(&self, pc: u64) -> Option<JitBlock> {
        match self.fast[fast_index(pc)] {
            Some(block)
                if block.guest_pc == pc && (pc >= LOW_HALF_END || block.epoch == self.low_epoch) =>
            {
                Some(block)
            }
            _ => None,
        }
    }

    /// Put a block whose pages were just checked (or a high-half block) in the fast cache.
    ///
    /// A low-half block's pages were checked in the current epoch, so translated code may now
    /// reach it from another page too ([rox_t1::T1::allow_cross_page]) until the epoch ends.
    #[inline]
    fn remember(&mut self, cache: Option<&Cache>, block: JitBlock) {
        self.fast[fast_index(block.guest_pc)] = Some(JitBlock {
            epoch: self.low_epoch,
            ..block
        });
        if block.guest_pc < LOW_HALF_END
            && self.cross_page
            && let Some(cache) = cache
            && self.t1.allow_cross_page(cache, block.guest_pc).is_err()
        {
            self.unlink_all(Some(cache));
        }
    }

    /// Withdraw every cross-page link and low-half indirect entry; on a patch failure, drop
    /// every block instead. Without cross-page linking (the host-thread backend) nothing is
    /// ever linked, so there is nothing to withdraw.
    fn unlink_all(&mut self, cache: Option<&Cache>) {
        if !self.cross_page {
            return;
        }
        if let Some(cache) = cache
            && self.t1.revoke_cross_page(cache).is_ok()
        {
            return;
        }
        self.t1.invalidate_all();
        self.blocks.clear();
        self.fast.fill(None);
        self.clear_denied();
    }

    /// Start a new low-half epoch: every low page must be checked again before a dispatch
    /// enters one of its blocks. Nothing is dropped; the fast-cache entries and refusals of
    /// low PCs are forgotten so the next dispatch at each goes through the check.
    #[cold]
    fn new_low_epoch(&mut self, cache: Option<&Cache>) {
        // Cross-page links and indirect entries vouch for pages checked in the old epoch.
        self.unlink_all(cache);
        self.low_epoch = match self.low_epoch.wrapping_add(1) {
            0 => 1,
            epoch => epoch,
        };
        // Fast-cache slots carry the epoch they were filled in, so they need no sweep.
        for slot in self.denied.iter_mut() {
            if slot.is_some_and(|denied| denied.pc < LOW_HALF_END) {
                *slot = None;
            }
        }
        self.stats.low_half_revalidations += 1;
    }

    /// Mark one low page unchecked (a VA-scoped `TLBI` for it): its blocks stay, and the next
    /// dispatch into the page re-walks it.
    fn stale_low_page(&mut self, cache: Option<&Cache>, page: u64) {
        let Some(entry) = self.low_pages.get_mut(&page) else {
            return;
        };
        entry.epoch = 0;
        let start = page.saturating_sub(MAX_BLOCK_BYTES);
        match cache {
            _ if !self.cross_page => {}
            Some(cache)
                if self
                    .t1
                    .revoke_cross_page_range(cache, start, page.wrapping_add(PAGE_SIZE))
                    .is_ok() => {}
            _ => self.unlink_all(cache),
        }
        for (&pc, _) in self.blocks.range(start..page.wrapping_add(PAGE_SIZE)) {
            let slot = fast_index(pc);
            if self.fast[slot].is_some_and(|block| block.guest_pc == pc) {
                self.fast[slot] = None;
            }
        }
        for slot in self.denied.iter_mut() {
            if slot.is_some_and(|denied| denied.pc & !PAGE_MASK == page) {
                *slot = None;
            }
        }
    }

    /// Check that the low virtual page `page` still maps (executable, under the running
    /// regime) to the physical page its blocks were translated from, once per epoch.
    ///
    /// This is what makes low-half translations physically keyed: a fork child, or a new
    /// process that maps the same busybox/libc page at the same address, keeps them, and a
    /// page that is not mapped yet (a fresh exec faults its text in) keeps them too. Only a
    /// page that now maps other physical memory loses its blocks.
    fn check_low_page(
        &mut self,
        cache: Option<&Cache>,
        page: u64,
        mem_state: &CpuMemState,
        system: &SystemMemory,
    ) -> PageCheck {
        let known = self.low_pages.get(&page).copied();
        if known.is_some_and(|entry| entry.epoch == self.low_epoch) {
            return PageCheck::Valid;
        }
        let Ok(translation) = mem_state.translate(system, page, Access::Execute, 4) else {
            return PageCheck::Unmapped;
        };
        let pa = translation.pa & !PAGE_MASK;
        let epoch = self.low_epoch;
        self.low_pages.insert(page, LowPage { pa, epoch });
        match known {
            Some(entry) if entry.pa != pa => {
                self.drop_low_page(cache, page);
                self.stats.low_page_moves += 1;
                PageCheck::Moved
            }
            _ => PageCheck::Valid,
        }
    }

    /// Check every low page the block at `block` touches; `Valid` only when all are.
    fn check_low_block(
        &mut self,
        cache: Option<&Cache>,
        pc: u64,
        bytes: u64,
        mem_state: &CpuMemState,
        system: &SystemMemory,
    ) -> PageCheck {
        let first = pc & !PAGE_MASK;
        let last = pc.wrapping_add(bytes.max(4) - 1) & !PAGE_MASK;
        let head = self.check_low_page(cache, first, mem_state, system);
        if head != PageCheck::Valid || last == first {
            return head;
        }
        self.check_low_page(cache, last, mem_state, system)
    }

    /// Drop every resident block touching low virtual page `page`.
    fn drop_low_page(&mut self, cache: Option<&Cache>, page: u64) {
        let start = page.saturating_sub(MAX_BLOCK_BYTES);
        let victims: Vec<u64> = self
            .blocks
            .range(start..page.wrapping_add(PAGE_SIZE))
            .filter(|(_, block)| block.guest_pc.wrapping_add(block.guest_bytes.max(4)) > page)
            .map(|(&pc, _)| pc)
            .collect();
        self.drop_blocks(cache, &victims);
    }

    /// Drop the blocks at the (sorted, deduplicated) guest PCs `victims`.
    ///
    /// T1 unlinks them (and anything it had to drop with them); only their own fast-cache
    /// slots are cleared. Without a cache (a host-thread shard whose cache is being replaced)
    /// every block goes.
    fn drop_blocks(&mut self, cache: Option<&Cache>, victims: &[u64]) {
        if victims.is_empty() {
            return;
        }
        let report = cache.map(|cache| self.t1.invalidate_blocks(cache, victims));
        match report {
            Some(Ok(report)) => {
                for pc in report.guest_pcs.iter().chain(victims) {
                    self.blocks.remove(pc);
                    let slot = fast_index(*pc);
                    if self.fast[slot].is_some_and(|block| block.guest_pc == *pc) {
                        self.fast[slot] = None;
                    }
                }
            }
            _ => {
                self.t1.invalidate_all();
                self.blocks.clear();
                self.fast.fill(None);
            }
        }
        self.clear_denied();
    }

    /// Drop the blocks with guest PCs in `range` whose code no longer maps to the physical
    /// bytes they were translated from (or no longer maps executable) under the current
    /// regime; `content` also compares the code bytes.
    fn revalidate(
        &mut self,
        cache: Option<&Cache>,
        mem_state: &CpuMemState,
        system: &SystemMemory,
        range: impl core::ops::RangeBounds<u64>,
        content: bool,
    ) {
        // Blocks come in PC order, so consecutive ones share pages: walk each page once.
        let memo = core::cell::Cell::new((u64::MAX, NO_PA));
        let walk = |va: u64| {
            let page = va & !PAGE_MASK;
            let (last, pa) = memo.get();
            let pa = if last == page {
                pa
            } else {
                let pa = mem_state
                    .translate(system, page, Access::Execute, 4)
                    .map(|translation| translation.pa)
                    .unwrap_or(NO_PA);
                memo.set((page, pa));
                pa
            };
            if pa == NO_PA {
                NO_PA
            } else {
                pa.wrapping_add(va & PAGE_MASK)
            }
        };
        let mut stale: Vec<u64> = self
            .blocks
            .range(range)
            .map(|(_, block)| block)
            .filter(|block| {
                let last = block.guest_pc.wrapping_add(block.guest_bytes.max(4) - 1);
                let now = (walk(block.guest_pc), walk(last));
                now != block.pa
                    || now.0 == NO_PA
                    || (content
                        && (block.code == 0
                            || code_hash(system, now, block.guest_bytes) != block.code))
            })
            .map(|block| block.guest_pc)
            .collect();
        stale.sort_unstable();
        self.drop_blocks(cache, &stale);
    }

    /// Claim the low half for a dispatch at low `pc` under (`el`, `ttbr0`), starting a new
    /// epoch when the pair changed or a whole-TLB invalidation is owed. Returns whether an
    /// `IC IALLU` content re-check of the low half is owed (the caller performs it). A new
    /// epoch withdraws every cross-page link first ([VcpuJit::new_low_epoch]).
    #[inline]
    fn claim_low(&mut self, cache: Option<&Cache>, el: u8, ttbr0: u64) -> bool {
        let key = (el, ttbr0);
        if self.low_owner == Some(key) && !self.low_stale {
            return false;
        }
        self.low_owner = Some(key);
        self.low_stale = false;
        self.new_low_epoch(cache);
        core::mem::take(&mut self.low_recheck_code)
    }

    /// A vCPU dispatcher whose memory templates probe `fast_tlb` dynamically via
    /// `CpuState::jit_system_tlb`, when enabled.
    fn with_tlb(config: &T1Config, refusals: bool, words: bool, fast_tlb: Option<FastTlb>) -> Self {
        let base = fast_tlb.as_ref().map(|_| SYSTEM_TLB_DYNAMIC);
        VcpuJit {
            fast_tlb,
            ..VcpuJit::with_tlb_base(config, refusals, words, base)
        }
    }

    /// A vCPU dispatcher whose memory templates probe the inline TLB at `base`, which the
    /// caller owns (the cooperative machine's shared table).
    fn with_tlb_base(config: &T1Config, refusals: bool, words: bool, base: Option<u64>) -> Self {
        let mut config = *config;
        config.system_tlb = base;
        VcpuJit {
            fast_tlb: None,
            revalidate: false,
            recheck_code: false,
            low_stale: false,
            low_recheck_code: false,
            low_epoch: 1,
            low_pages: std::collections::HashMap::new(),
            pa_index: BTreeMap::new(),
            t1: T1::new(config),
            blocks: BTreeMap::new(),
            fast: alloc::vec![None; FAST_BLOCKS],
            denied: alloc::vec![None; DENIED_BLOCKS],
            cold: alloc::vec![(u64::MAX, 0); COLD_SLOTS],
            cold_runs: cold_runs_from_env(),
            cross_page: std::env::var_os("ROX_SYSTEM_JIT_NO_XLINK").is_none(),
            regime: None,
            low_owner: None,
            stats: SystemJitStats::default(),
            fallback_kinds: Vec::with_capacity(REFUSAL_KINDS),
            fallback_words: words.then(BTreeMap::new),
            refusals: refusals.then(BTreeMap::new),
        }
    }
}

/// The dispatcher's reusable host call frame.
///
/// One invocation's shadow stack is dead at its end (`depth` is zero and every live slot is
/// written by the `push` that makes it live), so a dispatcher that runs one block per guest
/// instruction can keep one frame and reset it per dispatch instead of rebuilding 640 bytes of
/// shadow stack. The host pointers it carries are only meaningful while a dispatch runs.
struct FrameSlot(alloc::boxed::Box<CallFrame>);

// SAFETY: the pointers inside a [CallFrame] are only dereferenced by the generated code of a
// dispatch that is running on the current thread, and every dispatch of one dispatcher is
// serialised: the cooperative loop owns it, and the host-thread backend holds it behind its
// mutex for the whole run. Between dispatches the frame holds no pointer that anything reads.
unsafe impl Send for FrameSlot {}

/// The opt-in T1 dispatcher.
pub(crate) struct SystemJit {
    cache: Cache,
    cpus: Vec<VcpuJit>,
    /// The frame the next dispatch runs in.
    frame: FrameSlot,
    config: T1Config,
    /// Maximum guest instructions one [`SystemJit::run`] call may retire.
    dispatch_limit: u64,
    /// The cooperative scheduler quantum this dispatcher is bound to, or zero when it always
    /// keeps chaining.
    scheduler_quantum: u64,
    /// Physical page numbers of every translated block's guest code, across every vCPU.
    code_ranges: CodeRanges,
    /// Virtual page numbers of every translated block. Used to scope a guest `TLBI` hit.
    code_va_pages: BTreeSet<u64>,
    stats: SystemJitStats,
    reason: JitFallback,
    refusals_enabled: bool,
    words_enabled: bool,
    /// The machine's counter only moves at wall-clock syncs ([crate::Machine::set_wall_clock]):
    /// an in-block counter read returns the dispatch's value instead of adding the
    /// instructions retired before it.
    frozen_counter: bool,
    /// Per-vCPU inline TLBs (empty when disabled). Generated code loads the active vCPU's table
    /// base from `CpuState::jit_system_tlb`, so shared kernel blocks probe each vCPU's own TLB
    /// without vCPUs evicting each other's entries on every cooperative turn.
    fast_tlbs: Vec<FastTlb>,
    /// The number of vCPUs. With [SystemJit::share], `cpus` holds one more entry: the
    /// kernel set at index `vcpus` (see [SystemJit::kernel_set]).
    vcpus: usize,
    /// Whether the vCPUs share one translation of the high (kernel) half.
    share: bool,
}

impl core::fmt::Debug for SystemJit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SystemJit")
            .field("cpus", &self.cpus.len())
            .field("stats", &self.stats())
            .field("reason", &self.reason)
            .finish()
    }
}

impl SystemJit {
    /// Build a dispatcher with a code cache of `cache_bytes` bytes and `cpu_count` vCPUs, or
    /// `None` when the host cannot map executable memory or `cpu_count` is out of range.
    pub fn new(cache_bytes: usize, cpu_count: u32, schedule: JitSchedule) -> Option<SystemJit> {
        if !(1..=MAX_JIT_CPUS).contains(&cpu_count) {
            return None;
        }
        let cache = map_cache(cache_bytes)?;
        let (config, dispatch_limit, scheduler_quantum) = system_config(schedule);
        let refusals_enabled = std::env::var_os("ROX_SYSTEM_JIT_REFUSALS").is_some();
        let words_enabled = std::env::var_os("ROX_SYSTEM_JIT_WORDS").is_some();
        // The inline TLB bypasses the page locks and write generations, which the cooperative
        // machine can afford because its vCPUs take turns on one host thread (see [FastTlb]
        // and [FastTlbStores]); `ROX_SYSTEM_JIT_NO_TLB=1` is the kill switch.
        let fast_tlb =
            config.system_mem_native && std::env::var_os("ROX_SYSTEM_JIT_NO_TLB").is_none();
        let fast_tlbs = if fast_tlb {
            (0..cpu_count).map(|_| FastTlb::new()).collect()
        } else {
            Vec::new()
        };
        let base = fast_tlb.then_some(SYSTEM_TLB_DYNAMIC);
        // Several vCPUs share one translation of the kernel half (`ROX_SYSTEM_JIT_NO_SHARE=1`
        // keeps one per vCPU). The shared set is one more [VcpuJit] after the vCPUs'.
        let share = cpu_count > 1 && std::env::var_os("ROX_SYSTEM_JIT_NO_SHARE").is_none();
        let sets = cpu_count as usize + usize::from(share);
        let cpus = (0..sets)
            .map(|_| VcpuJit::with_tlb_base(&config, refusals_enabled, words_enabled, base))
            .collect();
        Some(SystemJit {
            fast_tlbs,
            vcpus: cpu_count as usize,
            share,
            cache,
            cpus,
            frame: FrameSlot(alloc::boxed::Box::new(CallFrame::new(0, false))),
            config,
            dispatch_limit,
            scheduler_quantum,
            code_ranges: BTreeMap::new(),
            code_va_pages: BTreeSet::new(),
            stats: SystemJitStats::default(),
            reason: JitFallback::None,
            refusals_enabled,
            words_enabled,
            frozen_counter: false,
        })
    }

    /// See [SystemJit::frozen_counter].
    pub fn set_frozen_counter(&mut self, frozen: bool) {
        self.frozen_counter = frozen;
    }

    /// Bound chained dispatches for a wall-clock machine (`on`) or restore [CHAIN_INSNS].
    ///
    /// Only the free-chaining schedule changes: a quantum-bound dispatcher keeps its
    /// one-instruction limit.
    pub fn set_wall_chain(&mut self, on: bool) {
        if self.scheduler_quantum == 0 {
            self.dispatch_limit = if on { wall_chain_insns() } else { CHAIN_INSNS };
        }
    }

    /// Snapshot of the counters, summed across vCPUs.
    pub fn stats(&self) -> SystemJitStats {
        let mut stats = self.stats;
        for cpu in &self.cpus {
            let s = cpu.stats;
            stats.blocks_run += s.blocks_run;
            stats.blocks_translated += s.blocks_translated;
            stats.guest_insns += s.guest_insns;
            stats.translation_failures += s.translation_failures;
            stats.helper_faults += s.helper_faults;
            stats.mmio_fallbacks += s.mmio_fallbacks;
            stats.smc_invalidations += s.smc_invalidations;
            stats.tlbi_invalidations += s.tlbi_invalidations;
            stats.maintenance_invalidations += s.maintenance_invalidations;
            stats.native_memory_ops += s.native_memory_ops;
            stats.native_memory_fallbacks += s.native_memory_fallbacks;
            stats.interpreter_fallbacks += s.interpreter_fallbacks;
            stats.helper_mmio += s.helper_mmio;
            stats.helper_smc += s.helper_smc;
            stats.helper_trap += s.helper_trap;
            stats.low_half_revalidations += s.low_half_revalidations;
            stats.low_page_moves += s.low_page_moves;
            stats.cold_fallbacks += s.cold_fallbacks;
        }
        stats.code_pages = self.code_ranges.len() as u64;
        stats.code_bytes = self.cache.used() as u64;
        stats
    }

    /// Per-vCPU counters, in vCPU order.
    pub fn per_cpu_stats(&self) -> Vec<SystemJitStats> {
        self.cpus[..self.vcpus].iter().map(|cpu| cpu.stats).collect()
    }

    /// Why the most recent [SystemJit::run] call fell back.
    pub fn last_fallback(&self) -> JitFallback {
        self.reason
    }

    /// Whether vCPU `index` holds a translated low-half block at `pc` (a cold interpreted run
    /// stops there and lets the dispatcher enter it).
    pub fn has_block(&self, index: usize, pc: u64) -> bool {
        self.cpus
            .get(index)
            .is_some_and(|cpu| cpu.blocks.contains_key(&pc))
    }

    /// Maximum guest instructions one [SystemJit::run] call may retire.
    pub fn dispatch_limit(&self) -> u64 {
        self.dispatch_limit
    }

    /// The scheduler quantum this dispatcher is bound to, or 0 when it always keeps
    /// chaining.
    pub fn scheduler_quantum(&self) -> u64 {
        self.scheduler_quantum
    }

    /// Translation refusals by operation, when `ROX_SYSTEM_JIT_REFUSALS` is set.
    pub fn refusal_counts(&self) -> Option<Vec<(&'static str, u64)>> {
        let mut merged: BTreeMap<&'static str, u64> = BTreeMap::new();
        for cpu in &self.cpus {
            if let Some(refusals) = cpu.refusals.as_ref() {
                for (what, count) in refusals {
                    *merged.entry(*what).or_insert(0) += *count;
                }
            }
        }
        let mut counts: Vec<(&'static str, u64)> = merged.into_iter().collect();
        counts.sort_by(|a, b| b.1.cmp(&a.1));
        Some(counts)
    }

    /// Why the dispatcher handed guest instructions to the interpreter, by reason.
    ///
    /// Every refused PC keeps its own hit counter, so this is the dynamic count of
    /// interpreter fallbacks per reason (a refused PC that runs once and one that runs a
    /// million times are told apart) rather than a count of distinct PCs. It is always
    /// collected: the counter lives in the refusal slot the dispatcher already probes.
    pub fn interpreter_fallback_counts(&self) -> Vec<(&'static str, u64)> {
        let mut merged: BTreeMap<&'static str, u64> = BTreeMap::new();
        for cpu in &self.cpus {
            for (what, count) in &cpu.fallback_kinds {
                *merged.entry(*what).or_insert(0) += *count;
            }
        }
        let mut counts: Vec<(&'static str, u64)> = merged.into_iter().collect();
        counts.sort_by(|a, b| b.1.cmp(&a.1));
        counts
    }

    /// Unallocated words that caused an interpreter hand-off, when
    /// `ROX_SYSTEM_JIT_WORDS` asked for the per-word histogram.
    pub fn unallocated_words(&self) -> Option<Vec<(u32, u64)>> {
        let mut merged: BTreeMap<u32, u64> = BTreeMap::new();
        let mut enabled = false;
        for cpu in &self.cpus {
            if let Some(words) = cpu.fallback_words.as_ref() {
                enabled = true;
                for (word, count) in words {
                    *merged.entry(*word).or_insert(0) += *count;
                }
            }
        }
        enabled.then(|| {
            let mut counts: Vec<(u32, u64)> = merged.into_iter().collect();
            counts.sort_by(|a, b| b.1.cmp(&a.1));
            counts
        })
    }

    /// Start a fresh code cache when the current one is full.
    ///
    /// T1 never reclaims code bytes, so a long boot (every guest process re-translates its
    /// code) exhausts a fixed cache. Like qemu's `tb_flush`, every vCPU's metadata and
    /// translator is dropped and the same mapping is rewound with [Cache::reset]. This runs
    /// from the translator, outside translated code, so no host frame or chain still points
    /// into the old bytes. The guest continues at the same architectural state; only warm-up
    /// is paid again.
    ///
    /// Mapping a replacement instead (the previous scheme) kept the full cache alive, so the
    /// replacement could not take the primary slot and fell back to 16 MiB slots that were
    /// never released: a multi-minute Alpine userspace session ran out of slots and dropped
    /// to the interpreter.
    fn recycle_cache(&mut self) {
        for cpu in &mut self.cpus {
            cpu.t1.invalidate_all();
            cpu.blocks.clear();
            cpu.fast.fill(None);
            cpu.clear_denied();
        }
        for tlb in &mut self.fast_tlbs {
            tlb.flush();
        }
        self.code_ranges.clear();
        self.code_va_pages.clear();
        self.cache.reset();
        let base = (!self.fast_tlbs.is_empty()).then_some(SYSTEM_TLB_DYNAMIC);
        for cpu in &mut self.cpus {
            let stats = cpu.stats;
            *cpu = VcpuJit::with_tlb_base(
                &self.config,
                self.refusals_enabled,
                self.words_enabled,
                base,
            );
            // A fresh translator starts with no blocks, so the current regime is simply
            // observed again on the next run.
            cpu.stats = stats;
        }
        self.stats.cache_recycles += 1;
    }

    /// Drop every translated block on every vCPU. The code-cache bytes stay mapped but
    /// unreachable.
    fn invalidate_all(&mut self) {
        for cpu in &mut self.cpus {
            cpu.t1.invalidate_all();
            cpu.blocks.clear();
            cpu.pa_index.clear();
            cpu.fast.fill(None);
            cpu.clear_denied();
        }
        for tlb in &mut self.fast_tlbs {
            tlb.flush();
        }
        self.code_ranges.clear();
        self.code_va_pages.clear();
    }

    /// Drop every vCPU's blocks that intersect [start, start + len).
    fn invalidate_guest_range(&mut self, start: u64, len: u64) {
        let end = start.saturating_add(len.max(1));
        for cpu in &mut self.cpus {
            let report = match cpu.t1.invalidate_range(&self.cache, start, end) {
                Ok(report) => report,
                Err(_) => {
                    cpu.t1.invalidate_all();
                    cpu.blocks.clear();
                    continue;
                }
            };
            for pc in report.guest_pcs {
                cpu.blocks.remove(&pc);
            }
            cpu.fast.fill(None);
            cpu.clear_denied();
        }
    }

    /// Drop the blocks on every vCPU whose guest bytes intersect one page, if that page holds
    /// code. This is the VA-scoped `TLBI` form.
    fn invalidate_va_page(&mut self, va: u64) {
        let page = va & !PAGE_MASK;
        if !self.code_va_pages.contains(&page) {
            return;
        }
        self.invalidate_guest_range(page, PAGE_SIZE);
    }

    /// Drop the low (bit 55 clear) or high half of one vCPU's blocks.
    fn invalidate_cpu_half(&mut self, index: usize, high: bool) {
        let (start, end) = if high {
            (1u64 << 55, u64::MAX)
        } else {
            (0, 1u64 << 55)
        };
        let cpu = &mut self.cpus[index];
        let report = match cpu.t1.invalidate_range(&self.cache, start, end) {
            Ok(report) => report,
            Err(_) => {
                cpu.t1.invalidate_all();
                cpu.blocks.clear();
                cpu.fast.fill(None);
                cpu.clear_denied();
                return;
            }
        };
        for pc in report.guest_pcs {
            cpu.blocks.remove(&pc);
        }
        cpu.fast.fill(None);
        cpu.clear_denied();
    }

    /// Forget one vCPU's translations after a walk-affecting regime change.
    fn invalidate_cpu_all(&mut self, index: usize) {
        let cpu = &mut self.cpus[index];
        cpu.t1.invalidate_all();
        cpu.blocks.clear();
        cpu.fast.fill(None);
        cpu.clear_denied();
    }

    /// React to a vCPU's regime change before running a block.
    ///
    /// A block is only valid for the walk that produced it. TTBR0/EL changes can only affect
    /// the low half (Linux's kernel mappings live in the high half and are entered at EL1
    /// only); a TTBR1 change affects the high half; SCTLR/TCR/MAIR change how every descriptor
    /// is decoded, so they drop everything. This keeps the kernel's translations across a
    /// user/kernel transition while never running a low-half block against another address
    /// space or exception level.
    fn observe_regime(&mut self, index: usize, now: Regime) {
        let previous = self.cpus[index].regime;
        let Some(previous) = previous else {
            self.cpus[index].regime = Some(now);
            return;
        };
        if previous == now {
            return;
        }
        if (previous.sctlr ^ now.sctlr) & !SCTLR_RUNTIME_BITS != 0
            || previous.tcr != now.tcr
            || previous.mair != now.mair
        {
            self.invalidate_cpu_all(index);
        } else if previous.ttbr1 != now.ttbr1 {
            // The low half is claimed lazily at dispatch ([`VcpuJit::claim_low`]).
            self.invalidate_cpu_half(index, true);
        }
        self.cpus[index].regime = Some(now);
    }

    /// Handle a decoded guest `TLBI` after the interpreter applied it to the softmmu TLB.
    ///
    /// Translated code caches no translations, but a code page can become executable or
    /// non-executable across a `TLBI`+`ISB` pair; dropping the affected blocks is the
    /// conservative contract. A VA-scoped invalidation is applied to every vCPU (a sibling may
    /// map the same page in another address space, and dropping its copy is only a warm-up
    /// cost), while the whole-TLB and ASID forms drop everything.
    pub fn on_tlb_invalidate(&mut self, invalidation: TlbInvalidate) {
        match invalidation {
            TlbInvalidate::Va { va, .. } if va < LOW_HALF_END => {
                // A low page's blocks are keyed physically: the next dispatch into the page
                // re-walks it and keeps them if it still maps the same physical page.
                let page = va & !PAGE_MASK;
                for cpu in &mut self.cpus {
                    cpu.stale_low_page(Some(&self.cache), page);
                }
            }
            TlbInvalidate::Va { va, .. } => {
                self.invalidate_va_page(va);
            }
            TlbInvalidate::Asid { .. } => {
                // An ASID-scoped invalidation never covers a global (kernel) mapping, so only
                // the low half needs checking: the next low dispatch starts a new epoch.
                for cpu in &mut self.cpus {
                    cpu.low_stale = true;
                }
                self.stats.tlbi_invalidations += 1;
            }
            TlbInvalidate::All => {
                // Most whole-TLB flushes leave the code mappings alone (a new data mapping, an
                // ASID roll-over). Each vCPU re-walks its blocks' code addresses before its
                // next dispatch and drops only those that moved or lost execute permission,
                // instead of retranslating its whole working set.
                for cpu in &mut self.cpus {
                    cpu.revalidate = true;
                }
                self.stats.tlbi_invalidations += 1;
            }
            TlbInvalidate::Unsupported => {
                self.invalidate_all();
                self.stats.tlbi_invalidations += 1;
            }
        }
    }

    /// Drop vCPU `index`'s blocks whose code no longer maps to the physical bytes they were
    /// translated from (or no longer maps executable) under its current regime.
    #[cold]
    #[inline(never)]
    fn revalidate_cpu(&mut self, index: usize, mem_state: &CpuMemState, system: &SystemMemory) {
        self.cpus[index].revalidate = false;
        let content = core::mem::take(&mut self.cpus[index].recheck_code);
        // The high (kernel) half now; the low half at its next dispatch, under its own regime.
        self.cpus[index].low_stale = true;
        self.cpus[index].low_recheck_code |= content;
        self.revalidate_range(index, mem_state, system, LOW_HALF_END.., content);
    }

    /// Re-walk vCPU `index`'s low-half blocks under the regime about to run them.
    #[cold]
    #[inline(never)]
    fn revalidate_low(&mut self, index: usize, mem_state: &CpuMemState, system: &SystemMemory) {
        self.revalidate_range(index, mem_state, system, ..LOW_HALF_END, true);
    }

    /// Drop the blocks with guest PCs in `range` whose code no longer maps to the physical
    /// bytes they were translated from (or no longer maps executable) under the current regime.
    fn revalidate_range(
        &mut self,
        index: usize,
        mem_state: &CpuMemState,
        system: &SystemMemory,
        range: impl core::ops::RangeBounds<u64>,
        content: bool,
    ) {
        let SystemJit { cpus, cache, .. } = self;
        cpus[index].revalidate(Some(cache), mem_state, system, range, content);
    }

    /// Drop the blocks covering each `(pc, bytes)` range from vCPU `index`, in one pass.
    fn drop_cpu_blocks(&mut self, index: usize, ranges: &[(u64, u64)]) {
        if ranges.is_empty() {
            return;
        }
        let mut victims: Vec<u64> = ranges.iter().map(|&(pc, _)| pc).collect();
        victims.sort_unstable();
        victims.dedup();
        let SystemJit { cpus, cache, .. } = self;
        cpus[index].drop_blocks(Some(cache), &victims);
    }

    /// Drop every vCPU's blocks translated from physical bytes overlapping `[pa, pa + len)`,
    /// and forget the code ranges there, so the refused store can run.
    fn invalidate_physical(&mut self, pa: u64, len: u64) {
        // Whole pages: a guest that writes one line of a code page (zeroing a freed page, or
        // patching text) usually writes the rest of it next, and each further hit would cost
        // another pass over every block.
        let end = (pa.wrapping_add(len) + PAGE_MASK) & !PAGE_MASK;
        let pa = pa & !PAGE_MASK;
        for index in 0..self.cpus.len() {
            let cpu = &mut self.cpus[index];
            // A block is dropped when either of its pages is hit (a block whose walk failed,
            // always). Every page in [pa, end) is whole, so a block indexed under one of them
            // overlaps it as long as its recorded pages still name that page.
            let hit = |block: &JitBlock| {
                let (first, last) = block.pa;
                if first == NO_PA || last == NO_PA {
                    return true;
                }
                let in_range = |at: u64| (pa..end).contains(&(at & !PAGE_MASK));
                in_range(first) || in_range(last)
            };
            let mut stale: Vec<(u64, u64)> = Vec::new();
            let mut page = pa;
            let mut keys: Vec<u64> = Vec::new();
            while page < end {
                keys.push(page);
                page = page.wrapping_add(PAGE_SIZE);
            }
            keys.push(NO_PA_PAGE);
            for key in keys {
                let Some(list) = cpu.pa_index.remove(&key) else {
                    continue;
                };
                for pc in list {
                    if let Some(block) = cpu.blocks.get(&pc)
                        && hit(block)
                    {
                        stale.push((pc, block.guest_bytes.max(4)));
                    }
                }
            }
            self.drop_cpu_blocks(index, &stale);
        }
        let mut page = pa & !PAGE_MASK;
        while page < end {
            if let Some(ranges) = self.code_ranges.get_mut(&page) {
                ranges.retain(|&(start, finish, _)| !(start < end && pa < finish));
                if ranges.is_empty() {
                    self.code_ranges.remove(&page);
                }
            }
            page = page.wrapping_add(PAGE_SIZE);
        }
    }

    /// Handle a cache-maintenance instruction before the interpreter executes it.
    ///
    /// `DC ZVA` zeroes 64 bytes and `IC IVAU` publishes 64 bytes; only an operation that
    /// actually overlaps translated code needs an invalidation. Checking the operand (and
    /// translating it if the guest is in a mapped regime) keeps the millions of `DC ZVA`
    /// calls a kernel makes while clearing pages from flushing the whole code cache.
    /// `IC IALLU/IALLUIS` are the only whole-cache forms. When code is affected, every vCPU's
    /// copy is dropped: the operation names a physical cache line, and an alias in another
    /// address space is the same line.
    pub fn on_cache_maintenance(
        &mut self,
        word: u32,
        state: &rox_state::CpuState,
        mem_state: &CpuMemState,
        system: &SystemMemory,
    ) {
        if let Some(rt) = cache_line_operand(word) {
            let va = state.xr(rt);
            // DC ZVA writes; IC IVAU only publishes, and a read-only text page must still be
            // checked (using Write there would fault and miss the invalidation).
            let access = if word & 0xffff_ffe0 == 0xd50b_7420 {
                Access::Write
            } else {
                Access::Read
            };
            self.invalidate_if_code(va, 64, access, mem_state, system);
        } else if is_ic_iallu(word) {
            // Stores into translated code were already caught by the SMC check; what an
            // `IC IALLU` can still publish is code written behind it (device DMA into a
            // reused page). Every vCPU re-checks its blocks' bytes before its next dispatch
            // and drops only the ones that changed.
            for cpu in &mut self.cpus {
                cpu.revalidate = true;
                cpu.recheck_code = true;
            }
            self.stats.maintenance_invalidations += 1;
        }
    }

    /// Invalidate translated code only when [va, va + len) reaches a tracked code range.
    fn invalidate_if_code(
        &mut self,
        va: u64,
        len: u64,
        access: Access,
        mem_state: &CpuMemState,
        system: &SystemMemory,
    ) {
        if len == 0 || !self.physical_range_overlaps_code(va, len, access, mem_state, system) {
            return;
        }
        match mem_state.translate(system, va, access, len) {
            Ok(translation) if (va & PAGE_MASK) + len <= PAGE_SIZE => {
                self.invalidate_physical(translation.pa, len);
            }
            _ => self.invalidate_all(),
        }
        self.stats.maintenance_invalidations += 1;
    }

    /// Whether [va, va + len) maps onto any physical code range.
    fn physical_range_overlaps_code(
        &self,
        va: u64,
        len: u64,
        access: Access,
        mem_state: &CpuMemState,
        system: &SystemMemory,
    ) -> bool {
        let end = va.saturating_add(len);
        let mut at = va;
        let mut guard = 0u32;
        while at < end && guard < 64 {
            guard += 1;
            let page = at & !PAGE_MASK;
            let piece_end = core::cmp::min(end, page.wrapping_add(PAGE_SIZE));
            let Ok(translation) = mem_state.translate(system, page, access, 4) else {
                return false;
            };
            let start = translation.pa.wrapping_add(at - page);
            let finish = start.wrapping_add(piece_end - at);
            let mut range_page = start & !PAGE_MASK;
            while range_page < finish {
                if let Some(ranges) = self.code_ranges.get(&range_page) {
                    for &(code_start, code_finish, _) in ranges {
                        if start < code_finish && code_start < finish {
                            return true;
                        }
                    }
                }
                range_page = range_page.wrapping_add(PAGE_SIZE);
            }
            at = piece_end;
        }
        false
    }

    /// Run one translated chain at vCPU `index`'s PC, or report why the interpreter should.
    ///
    /// `budget` is the number of guest instructions the caller still allows. The first block
    /// is only run when it fits; the generated body-entry limit then stops the chain before a
    /// successor would overshoot either the remaining budget or [CHAIN_INSNS].
    ///
    /// `soft` is a further cap the first block may exceed: the chain stops before any block
    /// that would cross it, but a first block larger than `soft` (0 included) still runs, on
    /// its own. The cooperative turn rule uses it: a turn may only end after a taken branch,
    /// and no instruction boundary inside one block follows a taken branch.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        index: usize,
        cpu: &mut ArmCpu,
        mem_state: &CpuMemState,
        system: &SystemMemory,
        gic: &SharedGic,
        monitor: &GlobalMonitor,
        budget: u64,
        mmu: &MmuConfig,
        el: u8,
        counter: u64,
        soft: u64,
    ) -> JitStep {
        // The scheduler published this vCPU's stage-1 regime for the instruction it is about
        // to run; the dispatcher only has to compare it with the regime its translations were
        // compiled under, which is a handful of integer compares.
        let regime = Regime::of(mmu, el);
        if self.cpus[index].regime != Some(regime) {
            self.observe_regime(index, regime);
        }
        if self.cpus[index].revalidate {
            self.revalidate_cpu(index, mem_state, system);
        }
        let pc = cpu.state().pc;
        // EL0 may not execute a high (TTBR1) address. Besides being the architectural rule,
        // this is what lets the high-half translations survive an ERET: they are only ever
        // entered at EL1.
        if el == 0 && pc & (1 << 55) != 0 {
            self.reason = JitFallback::Translate;
            return JitStep::Fallback { retired: 0 };
        }
        if pc < LOW_HALF_END && {
            let SystemJit { cpus, cache, .. } = self;
            cpus[index].claim_low(Some(cache), el, regime.ttbr0)
        } {
            self.revalidate_low(index, mem_state, system);
        }
        // The translation set this dispatch uses: the shared kernel set for a high PC whose
        // regime it was translated under, otherwise the vCPU's own.
        let jit = if self.share && pc >= LOW_HALF_END {
            self.kernel_set(index, regime, mem_state, system)
        } else {
            index
        };
        // The probe is a direct-mapped tag compare: guest PCs are 4-byte aligned, so one
        // load of the whole slot covers the tag check.
        let block = match self.cpus[jit].fast_block(pc) {
            Some(block) => block,
            None => match self.slow_block(jit, cpu.state(), mem_state, system, pc, el) {
                Ok(block) => block,
                Err(step) => return step,
            },
        };
        if block.insns > budget {
            self.reason = JitFallback::Budget;
            return JitStep::Fallback { retired: 0 };
        }
        let limit = budget
            .min(self.dispatch_limit)
            .min(soft.max(block.insns))
            .max(block.insns);
        // One borrow of this vCPU for the dispatch, the generated call and its counters, so
        // the hot path indexes the vCPU vector once instead of four times.
        let frozen_counter = self.frozen_counter;
        let SystemJit {
            cpus,
            code_ranges,
            frame,
            fast_tlbs,
            ..
        } = self;
        let vcpu = &mut cpus[jit];
        let (fast_tlb, fast_tlb_stores) = match fast_tlbs.get_mut(index) {
            Some(tlb) => {
                tlb.sync(system, mem_state);
                if tlb.stores.epoch.get() != monitor.epoch() {
                    // Some vCPU (this one included, through an interpreter step) took a
                    // reservation since these store tags were checked.
                    fast_tlb_drop_writes(tlb.table(), &tlb.stores, DropWrites::Reserved(monitor));
                }
                (tlb.table(), &*tlb.stores as *const FastTlbStores)
            }
            None => (core::ptr::null(), core::ptr::null()),
        };
        // The block runs against the vCPU's architectural state, and its helper thunks reach the
        // machine-owned registers through the hook context: `system_parts` destructures the
        // `ArmCpu` so both borrows are disjoint.
        let (state, parts) = cpu.system_parts();
        state.jit_system_tlb = fast_tlb as u64;
        let (run, native, event) = {
            let mut view = SystemJitMemory::new(system, mem_state, code_ranges);
            view.fast_tlb = fast_tlb;
            view.fast_tlb_stores = fast_tlb_stores;
            view.monitor = Some(monitor);
            // The system thunk reaches the same view the block executes against (only `DC ZVA`
            // uses it). The pointer is taken without forming a reference, exactly like the
            // helper frame's memory pointer, and the view outlives the call.
            let mut sysreg = SysRegCall {
                parts,
                gic,
                memory: core::ptr::addr_of_mut!(view) as *mut (),
                counter: Some(counter),
                frozen: frozen_counter,
                retired: 0,
            };
            let mut exclusive = ExclusiveCall {
                view: core::ptr::addr_of_mut!(view) as *mut (),
                monitor,
                cpu: index,
            };
            let sysreg_ptr = &mut sysreg as *mut SysRegCall<'_>;
            let hooks = SystemHooks {
                memory_op: system_memory_op,
                sysreg: system_sysreg_op,
                sysreg_ctx: sysreg_ptr as *mut (),
                exclusive: system_exclusive_op,
                exclusive_ctx: &mut exclusive as *mut ExclusiveCall<'_> as *mut (),
                // SAFETY: a field of the live stack object `sysreg_ptr` points to.
                retired: unsafe { core::ptr::addr_of_mut!((*sysreg_ptr).retired) },
            };
            let _fp_guard = fp_trap::enter(&vcpu.t1);
            let run = vcpu.t1.run_block_system_with_frame(
                &mut frame.0,
                &block.translated(),
                state,
                &mut view,
                hooks,
                limit,
            );
            (run, view.take_native(), view.take_event())
        };
        let stats = &mut vcpu.stats;
        stats.blocks_run += 1;
        stats.native_memory_ops += native.0;
        stats.native_memory_fallbacks += native.1;
        let SystemRun { exit, retired } = run;
        // A `WFI`/`WFE` in the block was executed in place; the caller has to reproduce the
        // interpreter's Wait accounting, so the block reports it separately from an ordinary
        // run even though it retired normally.
        let wait = cpu.wait_pending();
        match exit {
            Ok(BlockExit::NextPc(_)) if wait => {
                stats.guest_insns += retired;
                self.reason = JitFallback::None;
                JitStep::Wait { insns: retired }
            }
            Ok(BlockExit::NextPc(_)) => {
                stats.guest_insns += retired;
                self.reason = JitFallback::None;
                let taken = retired == block.insns
                    && cpu.state().pc != block.guest_pc.wrapping_add(block.insns * 4);
                JitStep::Ran {
                    insns: retired,
                    taken,
                }
            }
            Ok(exit @ (BlockExit::Syscall { .. } | BlockExit::Stop { .. })) => {
                stats.guest_insns += retired;
                self.reason = if matches!(exit, BlockExit::Syscall { .. }) {
                    JitFallback::Syscall
                } else {
                    JitFallback::Stop
                };
                JitStep::Fallback { retired }
            }
            Err(T1Error::HelperFault { pc: fault_pc, .. }) => {
                stats.helper_faults += 1;
                stats.guest_insns += retired;
                match event {
                    MemEvent::Smc { .. } => {
                        // A store that overlaps translated code is rare (module load, ftrace
                        // patching, a guest writing its own text). The store was refused before
                        // it wrote, so every vCPU's cache can be dropped and the interpreter
                        // then executes it once; this also covers an alias in another address
                        // space, which a per-VA invalidation would miss.
                        self.cpus[index].stats.smc_invalidations += 1;
                        self.cpus[index].stats.helper_smc += 1;
                        match event {
                            MemEvent::Smc { va, len } => {
                                match mem_state.translate(system, va, Access::Write, len.max(1)) {
                                    // Physically scoped: every vCPU's blocks from those
                                    // pages, whatever VA (address space) they were
                                    // translated under.
                                    Ok(translation)
                                        if (va & PAGE_MASK) + len.max(1) <= PAGE_SIZE =>
                                    {
                                        self.invalidate_physical(translation.pa, len.max(1));
                                    }
                                    _ => self.invalidate_all(),
                                }
                            }
                            _ => self.invalidate_all(),
                        }
                        self.reason = JitFallback::Smc;
                    }
                    MemEvent::Mmio => {
                        self.cpus[index].stats.mmio_fallbacks += 1;
                        self.cpus[index].stats.helper_mmio += 1;
                        self.reason = JitFallback::Mmio;
                    }
                    MemEvent::None => {
                        self.cpus[index].stats.helper_trap += 1;
                        self.reason = JitFallback::HelperTrap;
                    }
                }
                let _ = fault_pc;
                JitStep::Fallback { retired }
            }
            Err(error) => JitStep::Fatal(error),
        }
    }

    /// The translation set vCPU `index` uses for a high-half PC under `regime`.
    ///
    /// The vCPUs of a Linux guest run one kernel mapping (the same TTBR1 and walk controls),
    /// so they share one translation of the kernel half: set `vcpus`, a [VcpuJit] like the
    /// vCPUs' own whose blocks are only ever high-half and only entered at EL1. Its blocks
    /// depend on the walk controls and TTBR1 alone (a high-half block never links into the
    /// low half, see [rox_t1::T1Config::system_page_local_below], and every vCPU's memory
    /// templates probe the one shared inline TLB under the running vCPU's context), so any
    /// vCPU whose high regime matches may enter them. A vCPU under another high regime (a
    /// secondary still on the boot page tables) keeps using its own set; the shared set
    /// follows a new regime once no vCPU runs under its old one. `TLBI` revalidation, SMC and
    /// cache maintenance treat the set like any vCPU's.
    fn kernel_set(
        &mut self,
        index: usize,
        regime: Regime,
        mem_state: &CpuMemState,
        system: &SystemMemory,
    ) -> usize {
        let kernel = self.vcpus;
        let high = |r: &Regime| (r.sctlr & !SCTLR_RUNTIME_BITS, r.tcr, r.mair, r.ttbr1);
        match self.cpus[kernel].regime {
            Some(current) if high(&current) == high(&regime) => {}
            Some(current)
                if self.cpus[..self.vcpus]
                    .iter()
                    .any(|cpu| cpu.regime.is_some_and(|r| high(&r) == high(&current))) =>
            {
                return index;
            }
            _ => self.observe_regime(kernel, regime),
        }
        if self.cpus[kernel].revalidate {
            // Its high-half walk is this vCPU's: the regimes match.
            self.revalidate_cpu(kernel, mem_state, system);
        }
        kernel
    }

    /// Resolve a PC that missed the direct-mapped block cache.
    ///
    /// Kept out of line: a resident block is the whole steady state, and nothing here runs for
    /// it. The three answers are a block from the map (promoted into the fast slot), a
    /// remembered refusal (the caller hands the instruction to the interpreter), or a fresh
    /// translation.
    #[cold]
    #[inline(never)]
    fn slow_block(
        &mut self,
        index: usize,
        state: &rox_state::CpuState,
        mem_state: &CpuMemState,
        system: &SystemMemory,
        pc: u64,
        el: u8,
    ) -> Result<JitBlock, JitStep> {
        if pc < LOW_HALF_END {
            let SystemJit { cpus, cache, .. } = self;
            let cpu = &mut cpus[index];
            let check = match cpu.blocks.get(&pc).copied() {
                Some(block) => {
                    cpu.check_low_block(Some(cache), pc, block.guest_bytes, mem_state, system)
                }
                None => cpu.check_low_page(Some(cache), pc & !PAGE_MASK, mem_state, system),
            };
            if check == PageCheck::Unmapped {
                // The interpreter takes the instruction-abort; the blocks stay for when the
                // guest maps the page.
                cpu.stats.interpreter_fallbacks += 1;
                self.reason = JitFallback::Translate;
                return Err(JitStep::Fallback { retired: 0 });
            }
        }
        if let Some(block) = self.cpus[index].blocks.get(&pc).copied() {
            let SystemJit { cpus, cache, .. } = self;
            cpus[index].remember(Some(cache), block);
            return Ok(block);
        }
        if let Some((what, word)) = self.cpus[index]
            .denied(pc)
            .map(|slot| (slot.what, slot.word))
        {
            self.cpus[index].count_fallback(what, word);
            self.cpus[index].stats.interpreter_fallbacks += 1;
            self.reason = JitFallback::Translate;
            return Err(JitStep::Fallback { retired: 0 });
        }
        if el == 0 && self.cpus[index].still_cold(pc) {
            self.cpus[index].stats.cold_fallbacks += 1;
            self.reason = JitFallback::Cold;
            return Err(JitStep::Fallback { retired: 0 });
        }
        let translated = self.translate(index, state, mem_state, system, pc);
        match translated {
            Some(block) => Ok(block),
            None => {
                self.cpus[index].stats.translation_failures += 1;
                // A refusal that was just recorded still costs this instruction an interpreter
                // step; count it under its reason so the histogram sees the first execution.
                if let Some((what, word)) = self.cpus[index]
                    .denied(pc)
                    .map(|slot| (slot.what, slot.word))
                {
                    self.cpus[index].count_fallback(what, word);
                }
                self.cpus[index].stats.interpreter_fallbacks += 1;
                self.reason = JitFallback::Translate;
                Err(JitStep::Fallback { retired: 0 })
            }
        }
    }

    /// Register one newly compiled block in vCPU `index`'s block map, PA index, SMC range
    /// tracker and inline-TLB write protection.
    fn register_compiled(
        &mut self,
        index: usize,
        block: TranslatedBlock,
        mem_state: &CpuMemState,
        system: &SystemMemory,
    ) -> JitBlock {
        self.cpus[index].stats.blocks_translated += 1;
        let pc = block.guest_pc;
        let entry = JitBlock {
            entry: block.entry as usize,
            guest_pc: pc,
            guest_bytes: block.guest_bytes,
            kind: block.kind,
            insns: block.guest_insns(),
            pa: block_pas(mem_state, system, pc, block.guest_bytes),
            code: 0,
            epoch: 0,
        };
        let entry = JitBlock {
            code: code_hash(system, entry.pa, entry.guest_bytes),
            ..entry
        };
        let checked = pc >= LOW_HALF_END || {
            // The entry page was checked before translating; a block that runs into the next
            // page records (and checks) that one too.
            let SystemJit { cpus, cache, .. } = self;
            cpus[index].check_low_block(Some(cache), pc, entry.guest_bytes, mem_state, system)
                == PageCheck::Valid
        };
        {
            let SystemJit { cpus, cache, .. } = self;
            let cpu = &mut cpus[index];
            let (first, last) = entry.pa;
            let first = if last == NO_PA { NO_PA_PAGE } else { first & !PAGE_MASK };
            cpu.pa_index.entry(first).or_default().push(pc);
            if last != NO_PA && last & !PAGE_MASK != first {
                cpu.pa_index.entry(last & !PAGE_MASK).or_default().push(pc);
            }
            cpu.blocks.insert(pc, entry);
            cpu.remember(checked.then_some(&*cache), entry);
        }
        self.track_code_ranges(pc, block.guest_bytes, mem_state, system, 0);
        // The pages this block came from now hold translated code: no inline-TLB store may
        // reach them without the SMC check.
        let which = if entry.pa.0 == NO_PA || entry.pa.1 == NO_PA {
            DropWrites::All
        } else {
            DropWrites::Pages(entry.pa.0, entry.pa.1)
        };
        for tlb in &self.fast_tlbs {
            fast_tlb_drop_writes(tlb.table(), &tlb.stores, which);
        }
        entry
    }

    /// Translate the block at `pc` for vCPU `index` and publish it in that vCPU's map.
    fn translate(
        &mut self,
        index: usize,
        state: &rox_state::CpuState,
        mem_state: &CpuMemState,
        system: &SystemMemory,
        pc: u64,
    ) -> Option<JitBlock> {
        // Inline-TLB stores do not bump the page generation the fetch cache keys on.
        mem_state.invalidate_fetch_cache();
        let (result, fresh) = {
            let view = SystemJitMemory::new(system, mem_state, &self.code_ranges);
            let SystemJit { cache, cpus, .. } = self;
            let res = cpus[index]
                .t1
                .compile(cache, state, &view, pc, Persona::baseline());
            let fresh = cpus[index].t1.take_fresh_translated();
            (res, fresh)
        };
        let block = match result {
            Ok(block) => block,
            Err(error) => {
                // An unsupported encoding and an empty block are properties of the instruction
                // words at this PC (or of their absence), so the refusal is remembered until a
                // code-cache invalidation says the words may have changed. Every other error
                // (a fetch fault, a full cache) depends on state a later attempt can fix.
                match error {
                    T1Error::Unsupported { what, word, .. } => {
                        self.cpus[index].deny(pc, word, what)
                    }
                    T1Error::EmptyBlock => self.cpus[index].deny(pc, 0, "empty block"),
                    _ => {}
                }
                if let Some(refusals) = self.cpus[index].refusals.as_mut()
                    && let T1Error::Unsupported { what, .. } = error
                {
                    *refusals.entry(what).or_insert(0) += 1;
                }

                if matches!(
                    error,
                    T1Error::Cache(rox_cache::CacheError::OutOfSpace { .. })
                ) {
                    // The fixed code cache filled up. Retire it and let the next instruction
                    // compile into a fresh one instead of interpreting the rest of the boot.
                    self.recycle_cache();
                } else {
                    for extra in fresh {
                        self.register_compiled(index, extra, mem_state, system);
                    }
                    if !matches!(
                        error,
                        T1Error::Unsupported { .. } | T1Error::Fetch { .. } | T1Error::EmptyBlock
                    ) {
                        // A cache/encoder failure is a host-side fault, not a guest instruction we
                        // can interpret. Surface it instead of hiding it behind a fallback loop.
                        eprintln!("system JIT: translation failed at pc={pc:#x}: {error}");
                    }
                }
                return None;
            }
        };
        let mut root_entry = None;
        for extra in fresh {
            let is_root = extra.guest_pc == block.guest_pc;
            let entry = self.register_compiled(index, extra, mem_state, system);
            if is_root {
                root_entry = Some(entry);
            }
        }
        Some(match root_entry {
            Some(entry) => entry,
            None => self.register_compiled(index, block, mem_state, system),
        })
    }

    /// Record the physical byte ranges and virtual pages a translated block was fetched from.
    ///
    /// A store only invalidates the code cache when it overlaps one of these ranges; a data
    /// write elsewhere in the same page (a bare-metal payload with code and data together, or a
    /// kernel's rodata neighbour) is left alone. Ranges are split at page boundaries so the
    /// store-side check is one map lookup per touched page.
    fn track_code_ranges(
        &mut self,
        pc: u64,
        bytes: u64,
        mem_state: &CpuMemState,
        system: &SystemMemory,
        owner: u8,
    ) {
        track_code_range(
            &mut self.code_ranges,
            pc,
            bytes,
            mem_state,
            system,
            owner,
            Some(&mut self.code_va_pages),
        );
    }
}

/// Record the physical byte ranges and virtual pages a translated block was fetched from.
///
/// A store only invalidates the code cache when it overlaps one of these ranges; a data write
/// elsewhere in the same page (a bare-metal payload with code and data together, or a kernel's
/// rodata neighbour) is left alone. Ranges are split at page boundaries so the store-side check
/// is one map lookup per touched page. The owner tag lets a host-thread shard drop its own
/// ranges when it recycles its cache without touching a sibling's.
fn track_code_range(
    ranges: &mut CodeRanges,
    pc: u64,
    bytes: u64,
    mem_state: &CpuMemState,
    system: &SystemMemory,
    owner: u8,
    mut va_pages: Option<&mut BTreeSet<u64>>,
) {
    let mut va = pc;
    let end = pc.wrapping_add(bytes.max(4));
    let mut guard = 0u32;
    while va < end && guard < 4096 {
        guard += 1;
        let page = va & !PAGE_MASK;
        let piece_end = core::cmp::min(end, page.wrapping_add(PAGE_SIZE));
        if let Ok(translation) = mem_state.translate(system, page, Access::Execute, 4) {
            let offset = va - page;
            let start = translation.pa.wrapping_add(offset);
            let finish = start.wrapping_add(piece_end - va);
            ranges
                .entry(start & !PAGE_MASK)
                .or_default()
                .push((start, finish, owner));
        }
        if let Some(pages) = va_pages.as_deref_mut() {
            pages.insert(page);
        }
        va = piece_end;
    }
}

/// One vCPU's execution gate: its translator, block map, call frame and the invalidation
/// generation it has observed.
///
/// The mutex around this state *is* the per-vCPU execution gate. A dispatch holds it for the
/// whole chained run, so an invalidation that needs to stop the world only has to acquire every
/// gate; a sibling that is executing translated code finishes at most one quantum before it
/// releases. Nothing else in the host-thread backend takes more than one gate.
/// Owner tag in [SharedCode::ranges] for blocks living in the shared kernel cache.
const KERNEL_OWNER: u8 = u8::MAX;

/// High-half walk controls that identify a shared kernel translation regime.
type HighRegime = (u64, u64, u64, u64);

fn high_regime(r: &Regime) -> HighRegime {
    (r.sctlr & !SCTLR_RUNTIME_BITS, r.tcr, r.mair, r.ttbr1)
}

/// Mutable half of [KernelShared], locked only on kernel compile misses, regime transitions,
/// invalidation, or cache recycle — never during kernel JIT execution.
struct KernelState {
    cache: Cache,
    cpu: VcpuJit,
    /// Each vCPU's last observed high-half regime, so the shared kernel set can follow
    /// regime transitions (early boot -> final kernel SCTLR/TCR/TTBR1) once no other vCPU
    /// is still using the old regime (mirroring [SystemJit::select_kernel]).
    vcpu_high: Vec<Option<HighRegime>>,
}

/// Shared high-half (kernel) translator and code cache for [ThreadedJit].
///
/// Every vCPU thread executes shared kernel blocks lock-free on its own [T1Runner],
/// [CallFrame], and inline [FastTlb] (probed dynamically through `CpuState::jit_system_tlb`).
struct KernelShared {
    inner: Mutex<KernelState>,
    params: RunParams,
    /// Bumped whenever blocks are dropped from or the shared kernel cache is recycled.
    epoch: AtomicU64,
    /// Set by `TLBI ALL` / `IC IALLU` so the next kernel dispatch revalidates under the lock.
    revalidate_pending: AtomicBool,
}

struct Shard {
    cpu: VcpuJit,
    frame: FrameSlot,
    applied_generation: u64,
    /// The [SharedCode::epoch] this shard's inline-TLB store tags were last checked against.
    code_epoch: u64,
    /// The physical range of an SMC store this shard's last dispatch refused, for
    /// [ThreadedJit::take_pending_smc].
    pending_smc: Option<(u64, u64)>,
    /// Low-half virtual pages invalidated by a sibling's VA-scoped `TLBI`: drained by this
    /// vCPU on its own next dispatch under its own uncontended cache lock, so cross-page links
    /// stay enabled without sibling threads ever taking this shard's cache lock.
    pending_stale_pages: Vec<u64>,
    /// Per-vCPU detached runner for executing blocks in [ThreadedJit::kernel].
    kernel_runner: Option<T1Runner>,
    /// Per-vCPU direct-mapped cache of shared kernel blocks (lock-free fast path).
    kernel_fast: Vec<Option<JitBlock>>,
    /// Last [KernelShared::epoch] this shard synchronised `kernel_fast` and `kernel_runner` to.
    kernel_epoch: u64,
    /// Whether this shard's current high-half regime matches [ThreadedJit::kernel]'s regime.
    kernel_regime_ok: bool,
}

/// The host-thread dispatcher: one execution gate and one code-cache shard per vCPU, plus a
/// shared kernel translator/cache when `cpu_count > 1`.
pub(crate) struct ThreadedJit {
    shards: Vec<Mutex<Shard>>,
    /// One cache per shard (for low-half / user blocks and regime-mismatch fallbacks).
    caches: Vec<Mutex<Option<Cache>>>,
    /// Shared kernel-half translator and code cache (`Some` when `cpu_count > 1`).
    kernel: Option<KernelShared>,
    /// Physical code ranges of every shard and the shared kernel cache, tagged by owner.
    code: SharedCode,
    /// Invalidation epoch. Bumped under every shard gate.
    generation: AtomicU64,
    /// Serialises whole-machine invalidations so two stop-the-world passes cannot deadlock.
    invalidating: Mutex<()>,
    /// Set by a dispatch that refused an SMC store; the caller must invalidate before the
    /// interpreter re-executes that store.
    pending_invalidation: AtomicBool,
    /// The most recent fallback reason, for diagnostics.
    reason: AtomicU8,
    dispatch_limit: AtomicU64,
    scheduler_quantum: u64,
    tlbi_invalidations: AtomicU64,
    maintenance_invalidations: AtomicU64,
}

impl core::fmt::Debug for ThreadedJit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ThreadedJit")
            .field("shards", &self.shards.len())
            .field("stats", &self.stats())
            .field("reason", &self.last_fallback())
            .finish()
    }
}

/// Encode a [JitFallback] in one byte for the lock-free diagnostic slot.
fn fallback_code(reason: JitFallback) -> u8 {
    match reason {
        JitFallback::None => 0,
        JitFallback::Translate => 1,
        JitFallback::HelperTrap => 2,
        JitFallback::Mmio => 3,
        JitFallback::Smc => 4,
        JitFallback::Syscall => 5,
        JitFallback::Stop => 6,
        JitFallback::Budget => 7,
        JitFallback::Cold => 8,
    }
}

fn fallback_from_code(code: u8) -> JitFallback {
    match code {
        1 => JitFallback::Translate,
        2 => JitFallback::HelperTrap,
        3 => JitFallback::Mmio,
        4 => JitFallback::Smc,
        5 => JitFallback::Syscall,
        6 => JitFallback::Stop,
        7 => JitFallback::Budget,
        8 => JitFallback::Cold,
        _ => JitFallback::None,
    }
}

/// Drop every translated block a shard owns. Code bytes stay mapped and unreachable, exactly
/// like the cooperative invalidation path.
fn clear_shard_blocks(shard: &mut Shard) {
    shard.cpu.t1.invalidate_all();
    shard.cpu.blocks.clear();
    shard.cpu.pa_index.clear();
    shard.cpu.fast.fill(None);
    shard.cpu.clear_denied();
    shard.pending_stale_pages.clear();
    // Whole-machine invalidations also stand in for TLBI forms the precise path does not
    // model, so the inline TLB goes too (as in the cooperative dispatcher).
    if let Some(tlb) = &mut shard.cpu.fast_tlb {
        tlb.flush();
    }
}

/// Remove one shard's ranges from the code-range map after it drops its translations.
fn forget_shard_ranges(code: &SharedCode, owner: u8) {
    if let Ok(mut ranges) = code.ranges.write() {
        for list in ranges.values_mut() {
            list.retain(|&(_, _, tag)| tag != owner);
        }
        ranges.retain(|&page, list| {
            if list.is_empty() {
                code.clear_page(page);
            }
            !list.is_empty()
        });
    }
}

impl ThreadedJit {
    /// Build a host-thread dispatcher with one cache shard per vCPU (plus a shared kernel
    /// cache when `cpu_count > 1`).
    pub fn new(cache_bytes: usize, cpu_count: u32, schedule: JitSchedule) -> Option<ThreadedJit> {
        if !(1..=MAX_JIT_CPUS).contains(&cpu_count) {
            return None;
        }
        let shared_kernel = cpu_count > 1;
        let shard_count = cpu_count + u32::from(shared_kernel);
        let mut caches = map_cache_shards(cache_bytes, shard_count, shared_kernel)?;
        let (config, dispatch_limit, scheduler_quantum) = system_config(schedule);
        let refusals_enabled = std::env::var_os("ROX_SYSTEM_JIT_REFUSALS").is_some();
        let words_enabled = std::env::var_os("ROX_SYSTEM_JIT_WORDS").is_some();
        let fast_tlb =
            config.system_mem_native && std::env::var_os("ROX_SYSTEM_JIT_NO_TLB").is_none();
        let kernel = if shared_kernel {
            let kernel_cache = caches.pop()?;
            let kernel_cpu = VcpuJit::with_tlb_base(
                &config,
                refusals_enabled,
                words_enabled,
                fast_tlb.then_some(SYSTEM_TLB_DYNAMIC),
            );
            let params = kernel_cpu.t1.run_params();
            Some(KernelShared {
                inner: Mutex::new(KernelState {
                    cache: kernel_cache,
                    cpu: kernel_cpu,
                    vcpu_high: alloc::vec![None; cpu_count as usize],
                }),
                params,
                epoch: AtomicU64::new(0),
                revalidate_pending: AtomicBool::new(false),
            })
        } else {
            None
        };
        let shards = (0..caches.len())
            .map(|_| {
                let kernel_runner = kernel
                    .as_ref()
                    .map(|k| k.inner.lock().unwrap().cpu.t1.new_runner());
                Mutex::new(Shard {
                    cpu: VcpuJit::with_tlb(
                        &config,
                        refusals_enabled,
                        words_enabled,
                        fast_tlb.then(FastTlb::new),
                    ),
                    frame: FrameSlot(alloc::boxed::Box::new(CallFrame::new(0, false))),
                    applied_generation: 0,
                    code_epoch: 0,
                    pending_smc: None,
                    pending_stale_pages: Vec::new(),
                    kernel_runner,
                    kernel_fast: if shared_kernel {
                        alloc::vec![None; FAST_BLOCKS]
                    } else {
                        Vec::new()
                    },
                    kernel_epoch: 0,
                    kernel_regime_ok: false,
                })
            })
            .collect();
        Some(ThreadedJit {
            shards,
            caches: caches
                .into_iter()
                .map(|cache| Mutex::new(Some(cache)))
                .collect(),
            kernel,
            code: SharedCode::new(),
            generation: AtomicU64::new(0),
            invalidating: Mutex::new(()),
            pending_invalidation: AtomicBool::new(false),
            reason: AtomicU8::new(fallback_code(JitFallback::None)),
            dispatch_limit: AtomicU64::new(dispatch_limit),
            scheduler_quantum,
            tlbi_invalidations: AtomicU64::new(0),
            maintenance_invalidations: AtomicU64::new(0),
        })
    }

    /// Bound chained dispatches for a wall-clock machine (`on`) or restore [CHAIN_INSNS].
    pub fn set_wall_chain(&self, on: bool) {
        if self.scheduler_quantum == 0 {
            let limit = if on { wall_chain_insns() } else { CHAIN_INSNS };
            self.dispatch_limit.store(limit, Ordering::Relaxed);
        }
    }

    pub fn dispatch_limit(&self) -> u64 {
        self.dispatch_limit.load(Ordering::Relaxed)
    }

    pub fn scheduler_quantum(&self) -> u64 {
        self.scheduler_quantum
    }

    pub fn last_fallback(&self) -> JitFallback {
        fallback_from_code(self.reason.load(Ordering::Relaxed))
    }

    /// The current invalidation epoch. Visible for the correctness tests that pin the
    /// stop-the-world contract.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Whether a dispatch refused an SMC store and the caller still owes an invalidation.
    /// Record the latest fallback reason. Every vCPU thread dispatches through here, so the
    /// shared byte is only written when it changes, keeping its cache line shared.
    fn set_reason(&self, code: u8) {
        if self.reason.load(Ordering::Relaxed) != code {
            self.reason.store(code, Ordering::Relaxed);
        }
    }

    /// The physical range of the SMC store vCPU `index`'s last dispatch refused, if any.
    pub fn take_pending_smc(&self, index: usize) -> Option<(u64, u64)> {
        self.shards[index].lock().unwrap().pending_smc.take()
    }

    /// Stop the world and drop, on every shard, the blocks translated from the physical pages
    /// overlapping `[pa, pa + len)` (whole pages, like the cooperative dispatcher), and forget
    /// the code ranges there, so a refused store can run without flushing the code cache.
    pub fn invalidate_physical(&self, pa: u64, len: u64) {
        let end = (pa.wrapping_add(len) + PAGE_MASK) & !PAGE_MASK;
        let pa = pa & !PAGE_MASK;
        let _serial = self.invalidating.lock().unwrap();
        let mut guards: Vec<_> = self
            .shards
            .iter()
            .map(|shard| shard.lock().unwrap())
            .collect();
        for (index, shard) in guards.iter_mut().enumerate() {
            let cpu = &mut shard.cpu;
            let hit = |block: &JitBlock| {
                let (first, last) = block.pa;
                if first == NO_PA || last == NO_PA {
                    return true;
                }
                let in_range = |at: u64| (pa..end).contains(&(at & !PAGE_MASK));
                in_range(first) || in_range(last)
            };
            let mut victims: Vec<u64> = Vec::new();
            let mut keys: Vec<u64> = (0..)
                .map(|n| pa.wrapping_add(n * PAGE_SIZE))
                .take_while(|&page| page < end)
                .collect();
            keys.push(NO_PA_PAGE);
            for key in keys {
                let Some(list) = cpu.pa_index.remove(&key) else {
                    continue;
                };
                for pc in list {
                    if let Some(block) = cpu.blocks.get(&pc)
                        && hit(block)
                    {
                        victims.push(pc);
                    }
                }
            }
            if !victims.is_empty() {
                victims.sort_unstable();
                victims.dedup();
                let cache = self.caches[index].lock().unwrap();
                cpu.drop_blocks(cache.as_ref(), &victims);
            }
        }
        if let Some(kernel) = &self.kernel {
            let mut k = kernel.inner.lock().unwrap();
            let hit = |block: &JitBlock| {
                let (first, last) = block.pa;
                if first == NO_PA || last == NO_PA {
                    return true;
                }
                let in_range = |at: u64| (pa..end).contains(&(at & !PAGE_MASK));
                in_range(first) || in_range(last)
            };
            let mut victims: Vec<u64> = Vec::new();
            let mut keys: Vec<u64> = (0..)
                .map(|n| pa.wrapping_add(n * PAGE_SIZE))
                .take_while(|&page| page < end)
                .collect();
            keys.push(NO_PA_PAGE);
            for key in keys {
                let Some(list) = k.cpu.pa_index.remove(&key) else {
                    continue;
                };
                for pc in list {
                    if let Some(block) = k.cpu.blocks.get(&pc)
                        && hit(block)
                    {
                        victims.push(pc);
                    }
                }
            }
            if !victims.is_empty() {
                victims.sort_unstable();
                victims.dedup();
                let KernelState { cache, cpu, .. } = &mut *k;
                cpu.drop_blocks(Some(cache), &victims);
                let new_epoch = kernel.epoch.fetch_add(1, Ordering::Release) + 1;
                for shard in &mut guards {
                    shard.kernel_fast.fill(None);
                    if let Some(r) = shard.kernel_runner.as_mut() {
                        r.flush(new_epoch);
                    }
                    shard.kernel_epoch = new_epoch;
                }
            }
        }
        if let Ok(mut ranges) = self.code.ranges.write() {
            let mut page = pa;
            while page < end {
                if ranges.remove(&page).is_some() {
                    self.code.clear_page(page);
                }
                page = page.wrapping_add(PAGE_SIZE);
            }
        }
    }

    pub fn take_pending_invalidation(&self) -> bool {
        self.pending_invalidation.swap(false, Ordering::AcqRel)
    }

    /// Snapshot of the counters, summed across shards.
    pub fn stats(&self) -> SystemJitStats {
        let mut stats = SystemJitStats::default();
        for shard in &self.shards {
            let shard = shard.lock().unwrap();
            let s = shard.cpu.stats;
            stats.blocks_run += s.blocks_run;
            stats.blocks_translated += s.blocks_translated;
            stats.guest_insns += s.guest_insns;
            stats.translation_failures += s.translation_failures;
            stats.helper_faults += s.helper_faults;
            stats.mmio_fallbacks += s.mmio_fallbacks;
            stats.smc_invalidations += s.smc_invalidations;
            stats.tlbi_invalidations += s.tlbi_invalidations;
            stats.maintenance_invalidations += s.maintenance_invalidations;
            stats.cache_recycles += s.cache_recycles;
            stats.native_memory_ops += s.native_memory_ops;
            stats.native_memory_fallbacks += s.native_memory_fallbacks;
            stats.interpreter_fallbacks += s.interpreter_fallbacks;
            stats.helper_mmio += s.helper_mmio;
            stats.helper_smc += s.helper_smc;
            stats.helper_trap += s.helper_trap;
            stats.low_half_revalidations += s.low_half_revalidations;
            stats.low_page_moves += s.low_page_moves;
            stats.cold_fallbacks += s.cold_fallbacks;
        }
        if let Some(kernel) = &self.kernel {
            let k = kernel.inner.lock().unwrap();
            let s = k.cpu.stats;
            stats.blocks_translated += s.blocks_translated;
            stats.translation_failures += s.translation_failures;
            stats.cache_recycles += s.cache_recycles;
            stats.code_bytes += k.cache.used() as u64;
        }
        stats.tlbi_invalidations += self.tlbi_invalidations.load(Ordering::Relaxed);
        stats.maintenance_invalidations += self.maintenance_invalidations.load(Ordering::Relaxed);
        stats.code_pages = self
            .code
            .ranges
            .read()
            .map(|ranges| ranges.len() as u64)
            .unwrap_or(0);
        stats.code_bytes += self
            .caches
            .iter()
            .map(|cache| {
                cache
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map_or(0, |cache| cache.used() as u64)
            })
            .sum::<u64>();
        stats
    }

    pub fn per_cpu_stats(&self) -> Vec<SystemJitStats> {
        self.shards
            .iter()
            .map(|shard| shard.lock().unwrap().cpu.stats)
            .collect()
    }

    /// Why the dispatcher handed guest instructions to the interpreter, by reason.
    pub fn interpreter_fallback_counts(&self) -> Vec<(&'static str, u64)> {
        let mut merged: BTreeMap<&'static str, u64> = BTreeMap::new();
        for shard in &self.shards {
            let shard = shard.lock().unwrap();
            for (what, count) in &shard.cpu.fallback_kinds {
                *merged.entry(*what).or_insert(0) += *count;
            }
        }
        let mut counts: Vec<(&'static str, u64)> = merged.into_iter().collect();
        counts.sort_by(|a, b| b.1.cmp(&a.1));
        counts
    }

    /// Unallocated words that caused an interpreter hand-off, when
    /// `ROX_SYSTEM_JIT_WORDS` asked for the per-word histogram.
    pub fn unallocated_words(&self) -> Option<Vec<(u32, u64)>> {
        let mut merged: BTreeMap<u32, u64> = BTreeMap::new();
        let mut enabled = false;
        for shard in &self.shards {
            let shard = shard.lock().unwrap();
            if let Some(words) = shard.cpu.fallback_words.as_ref() {
                enabled = true;
                for (word, count) in words {
                    *merged.entry(*word).or_insert(0) += *count;
                }
            }
        }
        enabled.then(|| {
            let mut counts: Vec<(u32, u64)> = merged.into_iter().collect();
            counts.sort_by(|a, b| b.1.cmp(&a.1));
            counts
        })
    }

    pub fn refusal_counts(&self) -> Option<Vec<(&'static str, u64)>> {
        let mut merged: BTreeMap<&'static str, u64> = BTreeMap::new();
        for shard in &self.shards {
            let shard = shard.lock().unwrap();
            if let Some(refusals) = shard.cpu.refusals.as_ref() {
                for (what, count) in refusals {
                    *merged.entry(*what).or_insert(0) += *count;
                }
            }
        }
        let mut counts: Vec<(&'static str, u64)> = merged.into_iter().collect();
        counts.sort_by(|a, b| b.1.cmp(&a.1));
        Some(counts)
    }

    /// Stop every vCPU, publish a new invalidation epoch and drop all translated code.
    ///
    /// This is the only whole-machine operation left. It takes the shard gates in index order
    /// (so two invalidators cannot deadlock) and holds them for the length of the flush, not
    /// for guest execution.
    pub fn invalidate_all(&self) {
        let _serial = self.invalidating.lock().unwrap();
        let mut guards: Vec<_> = self
            .shards
            .iter()
            .map(|shard| shard.lock().unwrap())
            .collect();
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        if let Ok(mut ranges) = self.code.ranges.write() {
            for &page in ranges.keys() {
                self.code.clear_page(page);
            }
            ranges.clear();
        }
        if let Some(kernel) = &self.kernel {
            let mut k = kernel.inner.lock().unwrap();
            k.cpu.t1.invalidate_all();
            k.cpu.blocks.clear();
            k.cpu.pa_index.clear();
            k.cpu.fast.fill(None);
            k.cpu.clear_denied();
            k.cpu.revalidate = false;
            k.cpu.recheck_code = false;
            kernel.revalidate_pending.store(false, Ordering::Release);
            let new_epoch = kernel.epoch.fetch_add(1, Ordering::Release) + 1;
            for shard in &mut guards {
                shard.kernel_fast.fill(None);
                if let Some(r) = shard.kernel_runner.as_mut() {
                    r.flush(new_epoch);
                }
                shard.kernel_epoch = new_epoch;
                shard.kernel_regime_ok = false;
            }
        }
        for shard in &mut guards {
            clear_shard_blocks(shard);
            shard.applied_generation = generation;
        }
    }

    /// Stop the world and recycle the shared kernel code cache in place.
    fn recycle_kernel(&self) {
        let Some(kernel) = &self.kernel else {
            return;
        };
        let _serial = self.invalidating.lock().unwrap();
        let mut guards: Vec<_> = self
            .shards
            .iter()
            .map(|shard| shard.lock().unwrap())
            .collect();
        let mut k = kernel.inner.lock().unwrap();
        k.cpu.t1.invalidate_all();
        k.cpu.blocks.clear();
        k.cpu.pa_index.clear();
        k.cpu.fast.fill(None);
        k.cpu.clear_denied();
        k.cpu.revalidate = false;
        k.cpu.recheck_code = false;
        kernel.revalidate_pending.store(false, Ordering::Release);
        forget_shard_ranges(&self.code, KERNEL_OWNER);
        k.cache.reset();
        k.cpu.stats.cache_recycles += 1;
        let new_epoch = kernel.epoch.fetch_add(1, Ordering::Release) + 1;
        for shard in &mut guards {
            shard.kernel_fast.fill(None);
            if let Some(r) = shard.kernel_runner.as_mut() {
                r.flush(new_epoch);
            }
            shard.kernel_epoch = new_epoch;
            shard.kernel_regime_ok = false;
            if let Some(tlb) = &mut shard.cpu.fast_tlb {
                tlb.flush();
            }
        }
    }

    /// Handle a decoded guest TLBI after the interpreter applied it to the softmmu TLB.
    ///
    /// Like the cooperative dispatcher, this is precise: a low (user) page's blocks are
    /// physically keyed and only marked for a re-walk, a high page's blocks are dropped, an
    /// ASID-scoped flush only owes the low half a new epoch, and a whole-TLB flush re-walks
    /// the high half at each vCPU's next dispatch. Each shard's gate is taken on its own (the
    /// caller holds none), so a sibling finishes at most its current chain first.
    pub fn on_tlb_invalidate(&self, invalidation: TlbInvalidate) {
        if !matches!(invalidation, TlbInvalidate::Va { .. }) {
            self.tlbi_invalidations.fetch_add(1, Ordering::Relaxed);
        }
        match invalidation {
            TlbInvalidate::Va { va, .. } if va < LOW_HALF_END => {
                let page = va & !PAGE_MASK;
                for shard in &self.shards {
                    let mut shard = shard.lock().unwrap();
                    if shard.cpu.low_stale || !shard.cpu.low_pages.contains_key(&page) {
                        continue;
                    }
                    if shard.pending_stale_pages.len() >= 16 {
                        shard.pending_stale_pages.clear();
                        shard.cpu.low_stale = true;
                    } else {
                        shard.pending_stale_pages.push(page);
                    }
                }
            }
            TlbInvalidate::Va { va, .. } => {
                let page = va & !PAGE_MASK;
                for (index, shard) in self.shards.iter().enumerate() {
                    let mut shard = shard.lock().unwrap();
                    let victims: Vec<u64> = shard
                        .cpu
                        .blocks
                        .range(page.saturating_sub(MAX_BLOCK_BYTES)..page.wrapping_add(PAGE_SIZE))
                        .filter(|(_, block)| {
                            block.guest_pc.wrapping_add(block.guest_bytes.max(4)) > page
                        })
                        .map(|(&pc, _)| pc)
                        .collect();
                    if !victims.is_empty() {
                        let cache = self.caches[index].lock().unwrap();
                        shard.cpu.drop_blocks(cache.as_ref(), &victims);
                    }
                }
                if let Some(kernel) = &self.kernel {
                    let mut k = kernel.inner.lock().unwrap();
                    let victims: Vec<u64> = k
                        .cpu
                        .blocks
                        .range(page.saturating_sub(MAX_BLOCK_BYTES)..page.wrapping_add(PAGE_SIZE))
                        .filter(|(_, block)| {
                            block.guest_pc.wrapping_add(block.guest_bytes.max(4)) > page
                        })
                        .map(|(&pc, _)| pc)
                        .collect();
                    if !victims.is_empty() {
                        let KernelState { cache, cpu, .. } = &mut *k;
                        cpu.drop_blocks(Some(cache), &victims);
                        kernel.epoch.fetch_add(1, Ordering::Release);
                    }
                }
            }
            TlbInvalidate::Asid { .. } => {
                for shard in &self.shards {
                    shard.lock().unwrap().cpu.low_stale = true;
                }
            }
            TlbInvalidate::All => {
                for shard in &self.shards {
                    shard.lock().unwrap().cpu.revalidate = true;
                }
                if let Some(kernel) = &self.kernel {
                    let mut k = kernel.inner.lock().unwrap();
                    k.cpu.revalidate = true;
                    kernel.revalidate_pending.store(true, Ordering::Release);
                }
            }
            TlbInvalidate::Unsupported => self.invalidate_all(),
        }
    }

    /// Handle a cache-maintenance instruction before the interpreter executes it.
    pub fn on_cache_maintenance(
        &self,
        word: u32,
        state: &rox_state::CpuState,
        mem_state: &CpuMemState,
        system: &SystemMemory,
    ) {
        if let Some(rt) = cache_line_operand(word) {
            let va = state.xr(rt);
            let access = if word & 0xffff_ffe0 == 0xd50b_7420 {
                Access::Write
            } else {
                Access::Read
            };
            if self.physical_range_overlaps_code(va, 64, access, mem_state, system) {
                self.maintenance_invalidations
                    .fetch_add(1, Ordering::Relaxed);
                match mem_state.translate(system, va, access, 64) {
                    Ok(translation) if (va & PAGE_MASK) + 64 <= PAGE_SIZE => {
                        self.invalidate_physical(translation.pa, 64);
                    }
                    _ => self.invalidate_all(),
                }
            }
        } else if is_ic_iallu(word) {
            // As in the cooperative dispatcher: stores into translated code were already
            // caught by the SMC check, so every shard re-checks its blocks' bytes (and walks)
            // before its next dispatch and drops only the ones that changed, instead of
            // retranslating the whole kernel. Taking each gate waits out a running chain.
            self.maintenance_invalidations
                .fetch_add(1, Ordering::Relaxed);
            for shard in &self.shards {
                let mut shard = shard.lock().unwrap();
                shard.cpu.revalidate = true;
                shard.cpu.recheck_code = true;
            }
            if let Some(kernel) = &self.kernel {
                let mut k = kernel.inner.lock().unwrap();
                k.cpu.revalidate = true;
                k.cpu.recheck_code = true;
                kernel.revalidate_pending.store(true, Ordering::Release);
            }
        }
    }

    /// Whether [va, va + len) maps onto any physical code range.
    fn physical_range_overlaps_code(
        &self,
        va: u64,
        len: u64,
        access: Access,
        mem_state: &CpuMemState,
        system: &SystemMemory,
    ) -> bool {
        let Ok(ranges) = self.code.ranges.read() else {
            return true;
        };
        let end = va.saturating_add(len);
        let mut at = va;
        let mut guard = 0u32;
        while at < end && guard < 64 {
            guard += 1;
            let page = at & !PAGE_MASK;
            let piece_end = core::cmp::min(end, page.wrapping_add(PAGE_SIZE));
            let Ok(translation) = mem_state.translate(system, page, access, 4) else {
                return false;
            };
            let start = translation.pa.wrapping_add(at - page);
            let finish = start.wrapping_add(piece_end - at);
            let mut range_page = start & !PAGE_MASK;
            while range_page < finish {
                if let Some(list) = ranges.get(&range_page) {
                    for &(code_start, code_finish, _) in list {
                        if start < code_finish && code_start < finish {
                            return true;
                        }
                    }
                }
                range_page = range_page.wrapping_add(PAGE_SIZE);
            }
            at = piece_end;
        }
        false
    }

    /// Drop one shard's translations and rewind its cache in place after the bump allocator filled.
    fn recycle_shard(&self, index: usize, shard: &mut Shard) {
        let mut slot = self.caches[index].lock().unwrap();
        let Some(cache) = slot.as_mut() else {
            return;
        };
        clear_shard_blocks(shard);
        forget_shard_ranges(&self.code, index as u8);
        cache.reset();
        shard.cpu.stats.cache_recycles += 1;
    }

    /// Register one newly compiled block in shard `index`'s map, PA index, shared SMC range
    /// tracker and inline-TLB write protection.
    fn register_compiled(
        &self,
        index: usize,
        shard: &mut Shard,
        block: TranslatedBlock,
        mem_state: &CpuMemState,
        system: &SystemMemory,
    ) -> JitBlock {
        shard.cpu.stats.blocks_translated += 1;
        let pc = block.guest_pc;
        let entry = JitBlock {
            entry: block.entry as usize,
            guest_pc: pc,
            guest_bytes: block.guest_bytes,
            kind: block.kind,
            insns: block.guest_insns(),
            // Recorded so a whole-TLB `TLBI` can re-walk instead of dropping everything.
            pa: block_pas(mem_state, system, pc, block.guest_bytes),
            code: 0,
            epoch: 0,
        };
        if pc < LOW_HALF_END {
            let slot = self.caches[index].lock().unwrap();
            let valid = shard.cpu.check_low_block(
                slot.as_ref(),
                pc,
                entry.guest_bytes,
                mem_state,
                system,
            ) == PageCheck::Valid;
            let (first, last) = entry.pa;
            let first = if last == NO_PA { NO_PA_PAGE } else { first & !PAGE_MASK };
            shard.cpu.pa_index.entry(first).or_default().push(pc);
            if last != NO_PA && last & !PAGE_MASK != first {
                shard.cpu.pa_index.entry(last & !PAGE_MASK).or_default().push(pc);
            }
            shard.cpu.blocks.insert(pc, entry);
            shard
                .cpu
                .remember(valid.then_some(slot.as_ref()).flatten(), entry);
        } else {
            let (first, last) = entry.pa;
            let first = if last == NO_PA { NO_PA_PAGE } else { first & !PAGE_MASK };
            shard.cpu.pa_index.entry(first).or_default().push(pc);
            if last != NO_PA && last & !PAGE_MASK != first {
                shard.cpu.pa_index.entry(last & !PAGE_MASK).or_default().push(pc);
            }
            shard.cpu.blocks.insert(pc, entry);
            shard.cpu.remember(None, entry);
        }
        if let Ok(mut ranges) = self.code.ranges.write() {
            track_code_range(
                &mut ranges,
                pc,
                block.guest_bytes,
                mem_state,
                system,
                index as u8,
                None,
            );
            // Publish the pages in the bitmap while the map is locked, so a store that misses
            // the bit cannot also miss the range.
            for page in [entry.pa.0, entry.pa.1] {
                if page != NO_PA {
                    self.code.mark_page(page & !PAGE_MASK);
                }
            }
            if entry.pa.0 == NO_PA || entry.pa.1 == NO_PA {
                for &page in ranges.keys() {
                    self.code.mark_page(page);
                }
            }
        }
        // The pages this block came from now hold translated code: no inline-TLB store of this
        // vCPU may reach them without the SMC check. Siblings drop theirs at their next
        // dispatch, when they see the bumped code epoch.
        if let Some(tlb) = &shard.cpu.fast_tlb {
            let which = if entry.pa.0 == NO_PA || entry.pa.1 == NO_PA {
                DropWrites::All
            } else {
                DropWrites::Pages(entry.pa.0, entry.pa.1)
            };
            fast_tlb_drop_writes(tlb.table(), &tlb.stores, which);
        }
        entry
    }

    /// Translate the block at [pc] for one shard and publish it in that shard's map.
    fn translate(
        &self,
        index: usize,
        shard: &mut Shard,
        state: &rox_state::CpuState,
        mem_state: &CpuMemState,
        system: &SystemMemory,
        pc: u64,
    ) -> Option<JitBlock> {
        let (result, fresh) = {
            let mut slot = self.caches[index].lock().unwrap();
            let cache = slot.as_mut()?;
            let view = SystemJitMemory::with_code(system, mem_state, CodeView::Shared(&self.code));
            let res = shard
                .cpu
                .t1
                .compile(cache, state, &view, pc, Persona::baseline());
            let fresh = shard.cpu.t1.take_fresh_translated();
            (res, fresh)
        };
        let block = match result {
            Ok(block) => block,
            Err(error) => {
                match error {
                    T1Error::Unsupported { what, word, .. } => shard.cpu.deny(pc, word, what),
                    T1Error::EmptyBlock => shard.cpu.deny(pc, 0, "empty block"),
                    _ => {}
                }
                if let Some(refusals) = shard.cpu.refusals.as_mut()
                    && let T1Error::Unsupported { what, .. } = error
                {
                    *refusals.entry(what).or_insert(0) += 1;
                }
                if matches!(
                    error,
                    T1Error::Cache(rox_cache::CacheError::OutOfSpace { .. })
                ) {
                    self.recycle_shard(index, shard);
                } else {
                    for extra in fresh {
                        self.register_compiled(index, shard, extra, mem_state, system);
                    }
                    if !matches!(
                        error,
                        T1Error::Unsupported { .. } | T1Error::Fetch { .. } | T1Error::EmptyBlock
                    ) {
                        eprintln!("system JIT: translation failed at pc={pc:#x}: {error}");
                    }
                }
                return None;
            }
        };
        let mut root_entry = None;
        for extra in fresh {
            let is_root = extra.guest_pc == block.guest_pc;
            let entry = self.register_compiled(index, shard, extra, mem_state, system);
            if is_root {
                root_entry = Some(entry);
            }
        }
        Some(match root_entry {
            Some(entry) => entry,
            None => self.register_compiled(index, shard, block, mem_state, system),
        })
    }

    /// Register one newly compiled block in the shared kernel cache, SMC tracker, and calling
    /// shard's runner/inline TLB.
    #[allow(clippy::too_many_arguments)]
    fn register_kernel_compiled(
        &self,
        k: &mut KernelState,
        shard: &mut Shard,
        block: TranslatedBlock,
        mem_state: &CpuMemState,
        system: &SystemMemory,
    ) -> JitBlock {
        k.cpu.stats.blocks_translated += 1;
        let pc = block.guest_pc;
        let pa = block_pas(mem_state, system, pc, block.guest_bytes);
        let entry = JitBlock {
            entry: block.entry as usize,
            guest_pc: pc,
            guest_bytes: block.guest_bytes,
            kind: block.kind,
            insns: block.guest_insns(),
            pa,
            code: code_hash(system, pa, block.guest_bytes),
            epoch: 0,
        };
        let (first, last) = entry.pa;
        let first = if last == NO_PA { NO_PA_PAGE } else { first & !PAGE_MASK };
        k.cpu.pa_index.entry(first).or_default().push(pc);
        if last != NO_PA && last & !PAGE_MASK != first {
            k.cpu.pa_index.entry(last & !PAGE_MASK).or_default().push(pc);
        }
        k.cpu.blocks.insert(pc, entry);
        if let Some(runner) = shard.kernel_runner.as_mut()
            && let Some(body) = k.cpu.t1.body_entry(&k.cache, pc)
        {
            runner.publish(k.cache.rx_addr(), pc, body);
        }
        if let Ok(mut ranges) = self.code.ranges.write() {
            track_code_range(
                &mut ranges,
                pc,
                block.guest_bytes,
                mem_state,
                system,
                KERNEL_OWNER,
                None,
            );
            for page in [entry.pa.0, entry.pa.1] {
                if page != NO_PA {
                    self.code.mark_page(page & !PAGE_MASK);
                }
            }
            if entry.pa.0 == NO_PA || entry.pa.1 == NO_PA {
                for &page in ranges.keys() {
                    self.code.mark_page(page);
                }
            }
        }
        if let Some(tlb) = &shard.cpu.fast_tlb {
            let which = if entry.pa.0 == NO_PA || entry.pa.1 == NO_PA {
                DropWrites::All
            } else {
                DropWrites::Pages(entry.pa.0, entry.pa.1)
            };
            fast_tlb_drop_writes(tlb.table(), &tlb.stores, which);
        }
        entry
    }

    /// Resolve a high-half block in the shared kernel cache (slow path: called on `kernel_fast`
    /// miss, regime change, or pending revalidation).
    #[allow(clippy::too_many_arguments)]
    fn resolve_kernel_block(
        &self,
        index: usize,
        kernel: &KernelShared,
        shard: &mut Shard,
        regime: Regime,
        state: &rox_state::CpuState,
        mem_state: &CpuMemState,
        system: &SystemMemory,
        pc: u64,
    ) -> Result<Option<JitBlock>, bool> {
        // Ok(Some(block)) => run in shared kernel
        // Ok(None) => regime mismatch, fall back to shard's private cache
        // Err(true) => OutOfSpace, caller must drop shard and call recycle_kernel()
        // Err(false) => denied / translation failure -> Fallback
        let mut k = kernel.inner.lock().unwrap();
        let wanted = high_regime(&regime);
        k.vcpu_high[index] = Some(wanted);
        let matches = match k.cpu.regime {
            None => {
                k.cpu.regime = Some(regime);
                true
            }
            Some(current) if high_regime(&current) == wanted => true,
            Some(current) => {
                let old = high_regime(&current);
                let others_using_old = k
                    .vcpu_high
                    .iter()
                    .enumerate()
                    .any(|(i, h)| i != index && *h == Some(old));
                if !others_using_old || ((regime.sctlr & 1) != 0 && (current.sctlr & 1) == 0) {
                    let KernelState { cache, cpu, .. } = &mut *k;
                    observe_shard_regime(cpu, regime, Some(cache));
                    let new_epoch = kernel.epoch.fetch_add(1, Ordering::Release) + 1;
                    shard.kernel_fast.fill(None);
                    if let Some(r) = shard.kernel_runner.as_mut() {
                        r.flush(new_epoch);
                    }
                    shard.kernel_epoch = new_epoch;
                    true
                } else {
                    false
                }
            }
        };
        if !matches {
            shard.kernel_regime_ok = false;
            return Ok(None);
        }
        shard.kernel_regime_ok = true;
        if k.cpu.revalidate {
            k.cpu.revalidate = false;
            let content = core::mem::take(&mut k.cpu.recheck_code);
            let before = k.cpu.blocks.len();
            let KernelState { cache, cpu, .. } = &mut *k;
            cpu.revalidate(Some(cache), mem_state, system, LOW_HALF_END.., content);
            kernel.revalidate_pending.store(false, Ordering::Release);
            if k.cpu.blocks.len() != before {
                let new_epoch = kernel.epoch.fetch_add(1, Ordering::Release) + 1;
                shard.kernel_fast.fill(None);
                if let Some(r) = shard.kernel_runner.as_mut() {
                    r.flush(new_epoch);
                }
                shard.kernel_epoch = new_epoch;
            }
        } else if kernel.revalidate_pending.load(Ordering::Relaxed) {
            kernel.revalidate_pending.store(false, Ordering::Release);
        }
        if let Some(block) = k.cpu.blocks.get(&pc).copied() {
            if let Some(runner) = shard.kernel_runner.as_mut()
                && let Some(body) = k.cpu.t1.body_entry(&k.cache, pc)
            {
                runner.publish(k.cache.rx_addr(), pc, body);
            }
            shard.kernel_fast[fast_index(pc)] = Some(block);
            return Ok(Some(block));
        }
        if let Some((what, word)) = k.cpu.denied(pc).map(|slot| (slot.what, slot.word)) {
            shard.cpu.count_fallback(what, word);
            shard.cpu.stats.interpreter_fallbacks += 1;
            return Err(false);
        }
        mem_state.invalidate_fetch_cache();
        let (result, fresh) = {
            let view = SystemJitMemory::with_code(system, mem_state, CodeView::Shared(&self.code));
            let KernelState { cache, cpu, .. } = &mut *k;
            let res = cpu.t1.compile(cache, state, &view, pc, Persona::baseline());
            let fresh = cpu.t1.take_fresh_translated();
            (res, fresh)
        };
        let block = match result {
            Ok(block) => block,
            Err(error) => {
                match error {
                    T1Error::Unsupported { what, word, .. } => {
                        k.cpu.deny(pc, word, what);
                        shard.cpu.count_fallback(what, word);
                    }
                    T1Error::EmptyBlock => {
                        k.cpu.deny(pc, 0, "empty block");
                        shard.cpu.count_fallback("empty block", 0);
                    }
                    _ => {}
                }
                if let Some(refusals) = k.cpu.refusals.as_mut()
                    && let T1Error::Unsupported { what, .. } = error
                {
                    *refusals.entry(what).or_insert(0) += 1;
                }
                if matches!(
                    error,
                    T1Error::Cache(rox_cache::CacheError::OutOfSpace { .. })
                ) {
                    return Err(true);
                }
                for extra in fresh {
                    self.register_kernel_compiled(&mut k, shard, extra, mem_state, system);
                }
                if !matches!(
                    error,
                    T1Error::Unsupported { .. } | T1Error::Fetch { .. } | T1Error::EmptyBlock
                ) {
                    eprintln!("system JIT: kernel translation failed at pc={pc:#x}: {error}");
                }
                k.cpu.stats.translation_failures += 1;
                shard.cpu.stats.interpreter_fallbacks += 1;
                return Err(false);
            }
        };
        let mut root_entry = None;
        for extra in fresh {
            let is_root = extra.guest_pc == block.guest_pc;
            let entry = self.register_kernel_compiled(&mut k, shard, extra, mem_state, system);
            if is_root {
                root_entry = Some(entry);
            }
        }
        let entry = match root_entry {
            Some(entry) => entry,
            None => self.register_kernel_compiled(&mut k, shard, block, mem_state, system),
        };
        shard.kernel_fast[fast_index(pc)] = Some(entry);
        Ok(Some(entry))
    }

    /// Run one translated chain at vCPU [index]'s PC.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        index: usize,
        cpu: &mut ArmCpu,
        mem_state: &CpuMemState,
        system: &SystemMemory,
        gic: &SharedGic,
        monitor: &GlobalMonitor,
        budget: u64,
        mmu: MmuConfig,
        el: u8,
    ) -> JitStep {
        let mut shard = self.shards[index].lock().unwrap();
        // Read the epoch while holding the gate: an invalidation cannot be mid-flight here,
        // and a later one will flush this shard after we release.
        let generation = self.generation.load(Ordering::Acquire);
        if shard.applied_generation != generation {
            clear_shard_blocks(&mut shard);
            shard.applied_generation = generation;
        }
        let regime = Regime::of(&mmu, el);
        if shard.cpu.regime != Some(regime) {
            let cache = self.caches[index].lock().unwrap();
            observe_shard_regime(&mut shard.cpu, regime, cache.as_ref());
            shard.kernel_regime_ok = false;
        }
        let pc = cpu.state().pc;
        if el == 0 && pc & (1 << 55) != 0 {
            self.set_reason(fallback_code(JitFallback::Translate));
            return JitStep::Fallback { retired: 0 };
        }
        let mut use_kernel = false;
        let mut kernel_block = None;
        if pc >= LOW_HALF_END
            && let Some(kernel) = &self.kernel
        {
            let kepoch = kernel.epoch.load(Ordering::Acquire);
            if shard.kernel_epoch != kepoch {
                shard.kernel_fast.fill(None);
                if let Some(r) = shard.kernel_runner.as_mut() {
                    r.flush(kepoch);
                }
                shard.kernel_epoch = kepoch;
                shard.kernel_regime_ok = false;
            }
            if shard.kernel_regime_ok
                && !kernel.revalidate_pending.load(Ordering::Acquire)
                && let Some(hit) = shard.kernel_fast[fast_index(pc)].filter(|b| b.guest_pc == pc)
            {
                use_kernel = true;
                kernel_block = Some(hit);
            } else {
                match self.resolve_kernel_block(
                    index,
                    kernel,
                    &mut shard,
                    regime,
                    cpu.state(),
                    mem_state,
                    system,
                    pc,
                ) {
                    Ok(Some(hit)) => {
                        use_kernel = true;
                        kernel_block = Some(hit);
                    }
                    Ok(None) => {}
                    Err(true) => {
                        drop(shard);
                        self.recycle_kernel();
                        self.set_reason(fallback_code(JitFallback::Translate));
                        return JitStep::Fallback { retired: 0 };
                    }
                    Err(false) => {
                        self.set_reason(fallback_code(JitFallback::Translate));
                        return JitStep::Fallback { retired: 0 };
                    }
                }
            }
        }
        let block = if let Some(hit) = kernel_block {
            hit
        } else {
        if shard.cpu.revalidate {
            // A whole-TLB `TLBI` (or an `IC IALLU`, which also re-checks the code bytes):
            // re-walk the high half now, the low half lazily.
            shard.cpu.revalidate = false;
            shard.cpu.low_stale = true;
            let content = core::mem::take(&mut shard.cpu.recheck_code);
            shard.cpu.low_recheck_code |= content;
            let cache = self.caches[index].lock().unwrap();
            shard
                .cpu
                .revalidate(cache.as_ref(), mem_state, system, LOW_HALF_END.., content);
        }
        if !shard.pending_stale_pages.is_empty() {
            let pages = core::mem::take(&mut shard.pending_stale_pages);
            let cache = self.caches[index].lock().unwrap();
            for page in pages {
                shard.cpu.stale_low_page(cache.as_ref(), page);
            }
        }
        if pc < LOW_HALF_END
            && (shard.cpu.low_owner != Some((el, regime.ttbr0)) || shard.cpu.low_stale)
        {
            let cache = self.caches[index].lock().unwrap();
            if shard.cpu.claim_low(cache.as_ref(), el, regime.ttbr0) {
                shard
                    .cpu
                    .revalidate(cache.as_ref(), mem_state, system, ..LOW_HALF_END, true);
            }
        }
        let resident = shard.cpu.fast_block(pc);
        match resident {
            Some(block) => block,
            None => {
                if pc < LOW_HALF_END {
                    let cache = self.caches[index].lock().unwrap();
                    let check = match shard.cpu.blocks.get(&pc).copied() {
                        Some(block) => shard.cpu.check_low_block(
                            cache.as_ref(),
                            pc,
                            block.guest_bytes,
                            mem_state,
                            system,
                        ),
                        None => shard.cpu.check_low_page(
                            cache.as_ref(),
                            pc & !PAGE_MASK,
                            mem_state,
                            system,
                        ),
                    };
                    if check == PageCheck::Unmapped {
                        shard.cpu.stats.interpreter_fallbacks += 1;
                        self.set_reason(fallback_code(JitFallback::Translate));
                        return JitStep::Fallback { retired: 0 };
                    }
                    if let Some(block) = shard.cpu.blocks.get(&pc).copied() {
                        shard.cpu.remember(cache.as_ref(), block);
                        block
                    } else if shard.cpu.denied(pc).is_some() {
                        if let Some((what, word)) =
                            shard.cpu.denied(pc).map(|slot| (slot.what, slot.word))
                        {
                            shard.cpu.count_fallback(what, word);
                        }
                        shard.cpu.stats.interpreter_fallbacks += 1;
                        self.set_reason(fallback_code(JitFallback::Translate));
                        return JitStep::Fallback { retired: 0 };
                    } else if el == 0 && shard.cpu.still_cold(pc) {
                        shard.cpu.stats.cold_fallbacks += 1;
                        self.set_reason(fallback_code(JitFallback::Cold));
                        return JitStep::Cold;
                    } else {
                        drop(cache);
                        match self.translate(index, &mut shard, cpu.state(), mem_state, system, pc)
                        {
                            Some(block) => block,
                            None => {
                                shard.cpu.stats.translation_failures += 1;
                                shard.cpu.stats.interpreter_fallbacks += 1;
                                self.set_reason(fallback_code(JitFallback::Translate));
                                return JitStep::Fallback { retired: 0 };
                            }
                        }
                    }
                } else {
                    let known = shard.cpu.blocks.get(&pc).copied();
                    match known {
                        Some(block) => {
                            shard.cpu.remember(None, block);
                            block
                        }
                        None if shard.cpu.denied(pc).is_some() => {
                            if let Some((what, word)) =
                                shard.cpu.denied(pc).map(|slot| (slot.what, slot.word))
                            {
                                shard.cpu.count_fallback(what, word);
                            }
                            shard.cpu.stats.interpreter_fallbacks += 1;
                            self.set_reason(fallback_code(JitFallback::Translate));
                            return JitStep::Fallback { retired: 0 };
                        }
                        None => {
                            match self.translate(
                                index,
                                &mut shard,
                                cpu.state(),
                                mem_state,
                                system,
                                pc,
                            ) {
                                Some(block) => block,
                                None => {
                                    shard.cpu.stats.translation_failures += 1;
                                    shard.cpu.stats.interpreter_fallbacks += 1;
                                    self.set_reason(fallback_code(JitFallback::Translate));
                                    return JitStep::Fallback { retired: 0 };
                                }
                            }
                        }
                    }
                }
            }
        }
        };
        if block.insns > budget {
            self.set_reason(fallback_code(JitFallback::Budget));
            return JitStep::Fallback { retired: 0 };
        }
        let limit = budget
            .min(self.dispatch_limit.load(Ordering::Relaxed))
            .max(block.insns);
        let translated = block.translated();
        let (run, native, event) = {
            let Shard {
                cpu: vcpu,
                frame,
                code_epoch,
                kernel_runner,
                ..
            } = &mut *shard;
            let mut view =
                SystemJitMemory::with_code(system, mem_state, CodeView::Shared(&self.code));
            if let Some(tlb) = vcpu.fast_tlb.as_mut() {
                tlb.sync(system, mem_state);
                // Read the epoch before dropping: a page marked after this load bumps it again
                // and is caught at the next dispatch.
                let epoch = self.code.epoch.load(Ordering::SeqCst);
                if *code_epoch != epoch {
                    *code_epoch = epoch;
                    fast_tlb_drop_writes(tlb.table(), &tlb.stores, DropWrites::All);
                }
                view.fast_tlb = tlb.table();
                view.fast_tlb_stores = &*tlb.stores as *const FastTlbStores;
            }
            let (state, parts) = cpu.system_parts();
            state.jit_system_tlb = view.fast_tlb as u64;
            let mut sysreg = SysRegCall {
                parts,
                gic,
                memory: core::ptr::addr_of_mut!(view) as *mut (),
                counter: None,
                frozen: false,
                retired: 0,
            };
            let mut exclusive = ExclusiveCall {
                view: core::ptr::addr_of_mut!(view) as *mut (),
                monitor,
                cpu: index,
            };
            let hooks = SystemHooks {
                memory_op: system_memory_op,
                sysreg: system_sysreg_op,
                sysreg_ctx: &mut sysreg as *mut SysRegCall<'_> as *mut (),
                exclusive: system_exclusive_op,
                exclusive_ctx: &mut exclusive as *mut ExclusiveCall<'_> as *mut (),
                retired: core::ptr::null_mut(),
            };
            let run = if use_kernel
                && let Some(kernel) = &self.kernel
                && let Some(runner) = kernel_runner.as_ref()
            {
                let _fp_guard = fp_trap::enter_shared(&kernel.inner);
                runner.run_detached_system_with_frame(
                    kernel.params,
                    &mut frame.0,
                    &translated,
                    state,
                    &mut view,
                    hooks,
                    limit,
                )
            } else {
                let _fp_guard = fp_trap::enter(&vcpu.t1);
                vcpu.t1.run_block_system_with_frame(
                    &mut frame.0,
                    &translated,
                    state,
                    &mut view,
                    hooks,
                    limit,
                )
            };
            (run, view.take_native(), view.take_event())
        };
        shard.cpu.stats.blocks_run += 1;
        shard.cpu.stats.native_memory_ops += native.0;
        shard.cpu.stats.native_memory_fallbacks += native.1;
        let SystemRun { exit, retired } = run;
        let wait = cpu.wait_pending();
        match exit {
            Ok(BlockExit::NextPc(_)) if wait => {
                shard.cpu.stats.guest_insns += retired;
                self.set_reason(fallback_code(JitFallback::None));
                JitStep::Wait { insns: retired }
            }
            Ok(BlockExit::NextPc(_)) => {
                shard.cpu.stats.guest_insns += retired;
                self.set_reason(fallback_code(JitFallback::None));
                JitStep::Ran {
                    insns: retired,
                    taken: false,
                }
            }
            Ok(BlockExit::Syscall { .. } | BlockExit::Stop { .. }) => {
                shard.cpu.stats.guest_insns += retired;
                let reason = if matches!(exit, Ok(BlockExit::Syscall { .. })) {
                    JitFallback::Syscall
                } else {
                    JitFallback::Stop
                };
                self.set_reason(fallback_code(reason));
                JitStep::Fallback { retired }
            }
            Err(T1Error::HelperFault { pc: fault_pc, .. }) => {
                shard.cpu.stats.helper_faults += 1;
                shard.cpu.stats.guest_insns += retired;
                match event {
                    MemEvent::Smc { va, len } => {
                        // The store was refused before it wrote. The caller drops the
                        // translations of the written pages on every shard (or all of them
                        // when the range is unknown) before the interpreter re-executes it, so
                        // no vCPU can enter the stale bytes between the refusal and the
                        // invalidation.
                        shard.cpu.stats.smc_invalidations += 1;
                        let single_page = (va & PAGE_MASK).saturating_add(len.max(1)) <= PAGE_SIZE;
                        match mem_state.translate(system, va, Access::Write, len.max(1)) {
                            Ok(translation) if single_page => {
                                shard.pending_smc = Some((translation.pa, len.max(1)));
                            }
                            _ => self.pending_invalidation.store(true, Ordering::Release),
                        }
                        self.set_reason(fallback_code(JitFallback::Smc));
                    }
                    MemEvent::Mmio => {
                        shard.cpu.stats.mmio_fallbacks += 1;
                        self.set_reason(fallback_code(JitFallback::Mmio));
                    }
                    MemEvent::None => {
                        self.set_reason(fallback_code(JitFallback::HelperTrap));
                    }
                }
                let _ = fault_pc;
                JitStep::Fallback { retired }
            }
            Err(error) => JitStep::Fatal(error),
        }
    }
}

/// Forget one vCPU's translations after a walk-affecting regime change.
///
/// This is the same half-selective rule the cooperative dispatcher uses. The cache is only
/// needed to restore chain sites whose target block is dropped; a shard always owns the cache
/// its blocks live in, so the caller can borrow it without taking a sibling's lock.
#[allow(clippy::unnecessary_unwrap)]
fn observe_shard_regime(cpu: &mut VcpuJit, now: Regime, cache: Option<&Cache>) {
    let Some(previous) = cpu.regime else {
        cpu.regime = Some(now);
        return;
    };
    if previous == now {
        return;
    }
    if (previous.sctlr ^ now.sctlr) & !SCTLR_RUNTIME_BITS != 0
        || previous.tcr != now.tcr
        || previous.mair != now.mair
        || cache.is_none()
    {
        cpu.t1.invalidate_all();
        cpu.blocks.clear();
        cpu.pa_index.clear();
        cpu.fast.fill(None);
        cpu.clear_denied();
    } else if previous.ttbr1 != now.ttbr1 {
        // The low half is claimed lazily at dispatch ([`VcpuJit::claim_low`]).
        invalidate_shard_half(cpu, true, cache);
    }
    cpu.regime = Some(now);
}

/// Drop one half of a shard's translations (`high`: the TTBR1 half).
fn invalidate_shard_half(cpu: &mut VcpuJit, high: bool, cache: Option<&Cache>) {
    let (start, end) = if high {
        (1u64 << 55, u64::MAX)
    } else {
        (0, 1u64 << 55)
    };
    match cache.map(|cache| cpu.t1.invalidate_range(cache, start, end)) {
        Some(Ok(report)) => {
            for pc in report.guest_pcs {
                cpu.blocks.remove(&pc);
            }
        }
        _ => {
            cpu.t1.invalidate_all();
            cpu.blocks.clear();
        }
    }
    cpu.fast.fill(None);
    cpu.clear_denied();
}

/// The first guest address of the high (TTBR1) half.
const LOW_HALF_END: u64 = 1 << 55;

/// The register whose value is the address of a `DC ZVA` or `IC IVAU` cache line.
pub(crate) fn cache_line_operand(word: u32) -> Option<u8> {
    // DC ZVA <Xt> and IC IVAU <Xt> share the low five bits as the register.
    if word & 0xffff_ffe0 == 0xd50b_7420 || word & 0xffff_ffe0 == 0xd50b_7520 {
        Some((word & 0x1f) as u8)
    } else {
        None
    }
}

/// Whether the encoding is `IC IALLU` or `IC IALLUIS`.
pub(crate) fn is_ic_iallu(word: u32) -> bool {
    let space = word & 0xffff_fff0;
    space == 0xd508_7510 || space == 0xd508_7110
}

#[cfg(test)]
mod fast_tlb_tests {
    use super::*;
    use crate::mmu::SCTLR_M;

    const HOST: u64 = 0x7000_0000_0000;

    fn regime(state: &mut CpuMemState, el: u8, ttbr0: u64, ttbr1: u64) {
        state.set_regime(
            MmuConfig::from_sysregs(SCTLR_M, ttbr0, ttbr1, 0x10, 0xff),
            el,
        );
    }

    fn fill(tlb: &FastTlb, va: u64, pa: u64, block: bool, store: bool) {
        fast_tlb_fill(tlb.table(), &tlb.stores, va, pa, block, HOST, store);
    }

    /// What the generated probe computes: whether an access of `size` bytes at `va` hits.
    fn hits(tlb: &FastTlb, va: u64, size: u64, store: bool) -> bool {
        let context = tlb.slots[0].get().pa;
        assert!((1..PAGE_SIZE).contains(&context), "context word {context}");
        let entry = tlb.slots[1 + rox_t1::system_tlb_index(va)].get();
        let tag = (va.wrapping_add(size - 1) & !PAGE_MASK) | context;
        tag == if store { entry.write } else { entry.read }
    }

    #[test]
    fn contexts_keep_their_entries_across_el_and_address_space_switches() {
        let system = SystemMemory::new(0x4000_0000, 1 << 20);
        let mut state = CpuMemState::new();
        let mut tlb = FastTlb::new();
        let (user_a, user_b, kernel) = (0x5_0000_0000_1000u64 >> 4, 0x0006_0000_0000_2000, 0x77);
        regime(&mut state, 0, user_a, kernel);
        tlb.sync(&system, &state);
        tlb.flushes = 0; // the first sync adopts the machine's state
        fill(&tlb, 0x1000, 0x4000_1000, false, false);
        fill(&tlb, 0x2000, 0x4000_2000, false, true);
        assert!(hits(&tlb, 0x1ff8, 8, false));
        assert!(!hits(&tlb, 0x1ff8, 8, true), "a load fill grants no store");
        assert!(hits(&tlb, 0x2000, 8, true));
        assert!(
            !hits(&tlb, 0x1ffc, 8, false),
            "a page-crossing access must miss"
        );
        // EL1 (a syscall): nothing of the EL0 context matches, nothing is flushed.
        regime(&mut state, 1, user_a, kernel);
        tlb.sync(&system, &state);
        assert!(!hits(&tlb, 0x1000, 8, false));
        fill(&tlb, 0x3000, 0x4000_3000, false, false);
        // Another address space, then back: each context finds its own entries again.
        regime(&mut state, 0, user_b, kernel);
        tlb.sync(&system, &state);
        assert!(!hits(&tlb, 0x1000, 8, false) && !hits(&tlb, 0x3000, 8, false));
        regime(&mut state, 0, user_a, kernel);
        tlb.sync(&system, &state);
        assert!(hits(&tlb, 0x1000, 1, false) && hits(&tlb, 0x2008, 8, true));
        regime(&mut state, 1, user_a, kernel);
        tlb.sync(&system, &state);
        assert!(hits(&tlb, 0x3000, 4, false));
        assert_eq!(tlb.flushes, 0);
        // A slot refilled by another context no longer serves the first one.
        fill(&tlb, 0x1000, 0x4000_5000, false, false);
        regime(&mut state, 0, user_a, kernel);
        tlb.sync(&system, &state);
        assert!(!hits(&tlb, 0x1000, 8, false));
        // SCTLR/TCR/MAIR decide the walk itself: a change flushes.
        state.set_regime(
            MmuConfig::from_sysregs(SCTLR_M, user_a, kernel, 0x11, 0xff),
            0,
        );
        tlb.sync(&system, &state);
        assert_eq!(tlb.flushes, 1);
        assert!(!hits(&tlb, 0x2000, 8, true));
    }

    #[test]
    fn guest_tlbi_forms_drop_exactly_what_they_name() {
        let system = SystemMemory::new(0x4000_0000, 1 << 20);
        let mut state = CpuMemState::new();
        let mut tlb = FastTlb::new();
        let asid = |n: u64| n << 48 | 0x4000_0000;
        regime(&mut state, 0, asid(1), 0x77);
        tlb.sync(&system, &state);
        tlb.flushes = 0; // the first sync adopts the machine's state
        fill(&tlb, 0x1000, 0x4000_1000, false, true);
        fill(&tlb, 0x2000, 0x4000_2000, false, false);
        regime(&mut state, 0, asid(2), 0x77);
        tlb.sync(&system, &state);
        fill(&tlb, 0x3000, 0x4000_3000, false, false);
        // TLBI VALE1 of one page: that slot only.
        system.invalidate_va(0x3000, Some(2), true);
        tlb.sync(&system, &state);
        assert!(!hits(&tlb, 0x3000, 8, false));
        fill(&tlb, 0x3000, 0x4000_3000, false, false);
        // TLBI ASIDE1 of the address space that is not running: its entries are gone when
        // it returns, the running one keeps its own.
        system.invalidate_asid(1);
        tlb.sync(&system, &state);
        assert!(hits(&tlb, 0x3000, 8, false));
        regime(&mut state, 0, asid(1), 0x77);
        tlb.sync(&system, &state);
        assert!(!hits(&tlb, 0x1000, 8, true) && !hits(&tlb, 0x2000, 8, false));
        // TLBI ASIDE1 of the running address space.
        fill(&tlb, 0x2000, 0x4000_2000, false, false);
        system.invalidate_asid(1);
        tlb.sync(&system, &state);
        assert!(!hits(&tlb, 0x2000, 8, false));
        assert_eq!(tlb.flushes, 0);
        // A non-leaf TLBI VAE1 inside a block mapping drops every page filled from the
        // block, a leaf-only one does not, and 4 KiB entries elsewhere survive both.
        fill(&tlb, 0x0020_0000, 0x4002_0000, true, false);
        fill(&tlb, 0x0020_5000, 0x4002_5000, true, false);
        fill(&tlb, 0x8000, 0x4000_8000, false, false);
        system.invalidate_va(0x0030_0000, None, true);
        tlb.sync(&system, &state);
        assert!(hits(&tlb, 0x0020_5000, 8, false));
        system.invalidate_va(0x0030_0000, None, false);
        tlb.sync(&system, &state);
        assert!(!hits(&tlb, 0x0020_0000, 8, false) && !hits(&tlb, 0x0020_5000, 8, false));
        assert!(hits(&tlb, 0x8000, 8, false));
        assert_eq!(tlb.flushes, 0);
        // TLBI VMALLE1 (the machine epoch) flushes.
        system.invalidate_translations();
        tlb.sync(&system, &state);
        assert_eq!(tlb.flushes, 1);
        assert!(!hits(&tlb, 0x8000, 8, false));
        // More records than one sync replays individually: flush.
        fill(&tlb, 0x8000, 0x4000_8000, false, false);
        for page in 0..20u64 {
            system.invalidate_va(0x10_0000 + page * 0x1000, None, true);
        }
        tlb.sync(&system, &state);
        assert_eq!(tlb.flushes, 2);
        assert!(!hits(&tlb, 0x8000, 8, false));
    }

    #[test]
    fn context_ids_never_alias_after_exhaustion() {
        let system = SystemMemory::new(0x4000_0000, 1 << 20);
        let mut state = CpuMemState::new();
        let mut tlb = FastTlb::new();
        regime(&mut state, 0, 0x4000_0000, 0x77);
        tlb.sync(&system, &state);
        fill(&tlb, 0x1000, 0x4000_1000, false, true);
        for space in 1..=2 * PAGE_SIZE {
            regime(&mut state, 0, 0x4000_0000 + (space << 12), 0x77);
            tlb.sync(&system, &state);
            assert!(
                !hits(&tlb, 0x1000, 8, true),
                "address space {space} aliases"
            );
            if space % 1000 == 0 {
                fill(&tlb, 0x1000, 0x4000_1000, false, true);
            }
        }
        assert!(tlb.flushes >= 2);
    }

    #[test]
    fn store_tags_drop_by_reservation_and_by_code_page() {
        let system = SystemMemory::new(0x4000_0000, 1 << 20);
        let mut state = CpuMemState::new();
        let mut tlb = FastTlb::new();
        let monitor = GlobalMonitor::new();
        regime(&mut state, 1, 0x4000_0000, 0x77);
        tlb.sync(&system, &state);
        // Three stores; pages 0x4000_1000 and 0x4004_1000 share a monitor shard.
        fill(&tlb, 0x1000, 0x4000_1000, false, true);
        fill(&tlb, 0x1000, 0x4000_1000, false, false);
        fill(&tlb, 0x2000, 0x4004_1000, false, true);
        fill(&tlb, 0x3000, 0x4000_3000, false, true);
        assert_eq!(
            GlobalMonitor::shard_of(0x4000_1000),
            GlobalMonitor::shard_of(0x4004_1000)
        );
        // A new translation from one page: only that page loses its store tag.
        fast_tlb_drop_writes(
            tlb.table(),
            &tlb.stores,
            DropWrites::Pages(0x4004_1010, 0x4004_1020),
        );
        assert!(hits(&tlb, 0x1000, 8, true) && hits(&tlb, 0x3000, 8, true));
        assert!(!hits(&tlb, 0x2000, 8, true));
        // A reservation: every store tag of its shard goes, loads and other shards stay.
        monitor.load(0, 0x4004_1000, 8, (0, 0));
        assert_ne!(tlb.stores.epoch.get(), monitor.epoch());
        fast_tlb_drop_writes(tlb.table(), &tlb.stores, DropWrites::Reserved(&monitor));
        assert_eq!(tlb.stores.epoch.get(), monitor.epoch());
        assert!(!hits(&tlb, 0x1000, 8, true) && hits(&tlb, 0x1000, 8, false));
        assert!(hits(&tlb, 0x3000, 8, true));
        assert!(monitor.take(0, 0x4004_1000, 8).is_some());
        assert_eq!(monitor.reserved_shards(), 0);
        fast_tlb_drop_writes(tlb.table(), &tlb.stores, DropWrites::All);
        assert!(!hits(&tlb, 0x3000, 8, true));
        assert_eq!(tlb.stores.shards.get(), 0);
    }
}
