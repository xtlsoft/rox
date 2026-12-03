# T2 backend rebuild: region compiler on T1 templates

Status: design, 2026-11-25. Scope: user-mode x86-64 host (AVX2, no AVX-512/APX).
Numbers marked *target* are estimates from code reading, not measurements. The measured
baseline is docs/STATUS.md: T1 70% geomean on the suite / 63% apps, T2 27% / 10%.
`rox-t2-diag/docs/T2-DIAG.md` did not exist when this was written; reconcile section 1 with it.

## 1. Diagnosis: why current T2 is slow

All paths are under `crates/`. The causes are structural, not tuning.

| # | Cause | Where | Effect |
|---|---|---|---|
| 1 | **GPR writes are committed to CpuState on every instruction.** Only V registers are lazy; the comment records that lazy GPRs were tried and lost because the allocator had too few registers. | `rox-t2/src/lifter.rs:1612-1623` (`is_lazy_key`), `:3058-3067` (`write_key`) | Every guest register write is a store, and loop-carried values round-trip through store-to-load forwarding. This is what T1's homes avoid. |
| 2 | **Six allocatable registers, no live-range splitting.** Pool is RBX, R12-R15, RBP; a spilled SSA value is reloaded at every use and stored at every def. RAX/RCX/RDX/R8-R11 are permanently scratch. | `rox-t2/src/regalloc_linear.rs:97`, `:69-73`; `rox-t2/src/backend.rs:40-45` | SSA values (several per guest instruction) compete for 6 registers while 7 sit idle as scratch; T1 keeps 8 guest registers in homes at zero allocation cost. |
| 3 | **NZCV is architectural-form with a table lookup.** A flag producer that is not fused into the very next `cond-br` runs `lahf; seto; movzx; movabs table; mov [table+rax*4]; or; store`. CSEL/CSET/CCMP/ADC and any flag that crosses a block take this path; the generic form is longer. | `rox-t2/src/backend.rs:5745-5777`; fusion limited to cmp+cond-br in `rox-t2/src/fuse.rs:8-12` | ~8 instructions + a load per flag set. T1 keeps flags in EFLAGS and parks them as `lahf/seto` host form (`rox-t1/src/abi.rs:27-45`). It also means T2's `CpuState::nzcv` is *not* in T1's host form, so the tiers cannot chain into each other. |
| 4 | **Every load/store is range-probed.** Guarded mode (always on in the CLI, `rox-cli/src/lib.rs:2773`) emits `mov rax,[rsp+frame]; mov rdx,rcx; sub rdx,[rax+lo]; cmp rdx,[rax+limit]; jae slow` before each access. | `rox-t2/src/backend.rs:5095-5147` | 5 instructions, 3 memory reads per guest access. T1 dereferences directly and recovers through host-fault sites (`rox-t1/src/compiler.rs:6499-6580`). |
| 5 | **Exits are table probes, not patched jumps.** A direct exit does `movabs pc; store pc; movabs table; cmp tag; load entry; test; release frame; jmp reg`. Indirect exits hash. BL and RET both end the region, so a call costs two probes with no return prediction. Each region has its own frame (`sub rsp` at the chained entry). | `rox-t2/src/backend.rs:8469-8516`, `:8541-8576`, `:3842-3851`; `rox-t2/src/lifter.rs` contract lines 18-23 | recurse 15.7%, strings 23%. T1 has patched `jmp rel32` chain sites, call pairing on the host stack and an inline shadow-map probe. |
| 6 | **Helper fallback re-decodes and interprets.** Anything not lowered natively calls `step_trampoline`, which runs `rox_a64::decode` + `rox_interp::execute` per execution, after a full state-map flush. | `rox-t2/src/helper.rs:327-349`, `rox-t2/src/backend.rs:8097-8165` | Dominates apps that touch SVE/SME/sysreg paths ("new SVE ops run as helpers", STATUS.md:522). |
| 7 | **T2 is a standalone tier over T0.** Every PC is lifted through the SSA pipeline on first visit (no cold filter); a refused instruction is a T0 step; code on writable pages is never compiled; the cache is never invalidated; an armed timer or second thread drops to one-block regions and runs any loop in T0. | `rox-cli/src/lib.rs:2659-2676`, `:2679-2687`, `:2738-2761`, `:2483-2515` | Explains 10% on apps: start-up cost, T0 steps, and one-block mode for any program with a timer. |
| 8 | **The SSA optimiser is not on the production path.** `PassManager` is only constructed in tests; the dispatcher goes lift -> `compile_verified_function`. | `rox-t2/src/manager.rs`; no caller outside `tests/` | "T2's SSA optimisations" currently contribute nothing to the measured 27%. |

Region formation itself is not the problem: the lifter already builds 16-block regions with real
loop headers (`rox-t2/src/lifter.rs:498-504`, `rox-cli/src/lib.rs:2682`). "One-block regions"
(STATUS.md:171) is only the timer/thread mode of cause 7.

For contrast, what still separates **T1** from native (STATUS.md:137-141 plus code):

- Only 8 static homes; every other guest register is a memory operand (`rox-t1/src/regmap.rs:8-17`).
- Loop registers exist but only for a single self-looping superblock with no NEON/SVE/helper
  instruction, and only borrow R10 plus untouched homes (`rox-t1/src/compiler.rs:4516-4660`).
  Superblocks follow at most 3 *forward fall-through* conditional branches (`:10617-10636`), so
  loops with a hot taken branch, an unconditional `b`, a join or an inner loop stay multi-block:
  flags are packed and homes are static at each boundary.
- Scalar FP re-checks `FPCR == 0` per operation and FCMP builds the NZCV word in memory
  (`rox-t1/src/neon.rs:1786-1814`): ~11 host instructions per FP op (matrix 58%).
- Calls/returns: x30 and frame traffic through memory homes (recurse 53%).

## 2. Decision

**Option (a): the new T2 is a region compiler built on T1's `Compiler` and templates, with
per-region register allocation over guest registers. No SSA IR on the hot path.** The old
lifter/backend stays behind `ROX_T2_LEGACY=1` as a differential oracle until the new path passes
e2e, then is deleted from the dispatcher (the crates `rox-ir` and the passes remain for AOT work).

Why (a) over (b) "keep rox_ir + new isel + splitting linear scan":

1. **The templates are already parameterised by the register map.** Every template reaches guest
   registers through `Compiler::home/read_reg/write_reg/rw_reg` (`compiler.rs:4483`, `:4787`,
   `:4820`, `:4851`); `RegisterMap::from_homes` accepts any assignment (`regmap.rs:168`) and
   `ROX_T1_REMAP` already runs profile-chosen maps in production and in the differential tests.
   `LoopRegs` (`compiler.rs:11549`) is a working per-block map override with borrow/restore on every
   exit and fault stub. A region map is that mechanism generalised, not a new backend.
2. **Every correctness obligation is already met by T1 and inherited for free**: host-form NZCV at
   boundaries (`prepare_exit_flags`, `compiler.rs:6202`), precise state at faults (fault sites +
   recovery stubs deduplicated by `FaultState`, `:6511-6578`; `T1::fault_resume`, `:810`), SMC
   (`invalidate_range/invalidate_blocks`, `:868`, `:901`; `rox-cli/src/smc.rs`), chaining, call
   pairing, indirect probe, preemption mode. Option (b) must re-derive each of these from IR state
   maps; the existing T2 backend is 13.5k lines and gets most of them wrong or slow (causes 3-7).
3. **A region compiled this way is a T1 block** (same entry ABI, same exit sites, same cache
   metadata). T1 <-> T2 transitions are ordinary chain jumps; there is no second dispatcher, no
   NZCV conversion, no second fault handler.
4. **SSA optimisation pays little here.** Guests are `-O2` output: the loss is translation overhead
   (memory homes, flag packing, guards, boundaries), not redundancy in the guest program. The
   optimisations that do pay are expressible as region dataflow over decoded `Inst`: flag
   liveness (exists, `rox-t1/src/flags.rs`), guest-register liveness/dirtiness, constant
   propagation for ADRP/MOVZ chains (`known_constant`, `compiler.rs:10272`), and guard hoisting
   (FPCR, SVE VL). Section 3.4 keeps exactly those.
5. **Days, not weeks.** (b) needs a new isel covering the T1 surface (integer + 4.7k lines NEON +
   SVE fast paths) before it can beat T1 on one kernel. (a) starts at T1's 70% and each step is a
   measurable delta with T1 as the fallback for anything a region refuses.

Costs of (a), accepted: `compiler.rs` (12k lines) is a single-owner hot spot; allocation is per
guest register rather than per SSA value, so two unrelated values in the same guest register share
one home (fine: the guest compiler already did the colouring for 31 registers); no cross-instruction
value numbering.

## 3. Architecture

### 3.1 Pipeline

```text
T1 block-entry counters --> hot loop heads --> region::select (CFG/trace from decoded Inst)
   --> region::liveness (guest regs, flags, V regs, FPCR/VL invariance)
   --> region::alloc (guest reg -> host reg for the whole region)  ==> RegionPlan
   --> T1::compile_region(plan)  (T1 Compiler + templates, region map, internal labels)
   --> publish as the block for entry_pc (chain map, dispatch table, cache meta, CodeGuard)
```

`RegionPlan` is plain data (defined in `rox-t1/src/region.rs`): ordered blocks
`{pc, insts, weight, successors}`, the layout order, `homes: [(guest, host)]`,
`vhomes: [(V reg, xmm)]`, entry live-in mask, hoisted guards. Selection and allocation never emit
code; emission never makes policy decisions. That boundary is what lets the workstreams run in
parallel and lets the fuzzer feed random plans.

### 3.2 Region selection

- **Counters**: the existing block-entry profile (`T1::enable_entry_profile`, `compiler.rs:526`;
  counter emitted at `:4077-4101`, patched to nops on expiry). Today it is opt-in and one-shot
  (`rox-cli/src/lib.rs:1476-1486`); T2 turns it on by default and re-arms it (3.8).
- **Seeds**: hot blocks (`entry_profile_hot_blocks`) that are the target of a backward direct branch
  from a hot block, i.e. loop heads. Later also hot call targets (phase 3).
- **Shape, in three steps of increasing generality** (each a superset; emitter support gates which
  is enabled):
  - R1 *loop trace*: from the head follow the hotter successor (successor entry counts) through
    conditional branches in either direction and unconditional `b`, until the path returns to the
    head. Linear instruction list, non-contiguous PCs, every off-trace arm a side exit. This is
    today's superblock + self-loop shape with the "forward fall-through, max 3" rule removed.
  - R2 *loop CFG*: all blocks on cycles through the head with weight >= 1/8 of the head, so
    if/else diamonds and both-hot arms stay inside; joins become internal labels (3.5).
  - R3 *nests and calls*: an inner loop inside an outer region; direct `BL` to a small hot leaf
    inlined with a guarded `RET` (`cmp x30-home, imm; jne exit`).
- **Limits**: 16 blocks / 256 instructions; stop at SVC, HLT, machine-turn sysregs, indirect
  branches (R1/R2), FPCR/FPSR writes when an FP guard is hoisted, and any instruction T1 would
  refuse. A refused region leaves the T1 blocks in place.

### 3.3 Register allocation

Variables are guest registers (x0-x30, SP, V0-V31), not SSA values. One assignment holds for the
whole region; a register without a host home stays in `CpuState` and is used as an x86 memory
operand, which is the spill slot and is always architecturally current.

GPR budget (16 host registers):

| Role | Registers | Count |
|---|---|---|
| Fixed | RSP (host stack), RDI (`CpuState`) | 2 |
| Template scratch | RAX, RCX, RDX (`abi.rs` SC0-2), R11 (writeback / indirect target) | 4 |
| Allocatable to guest registers | RBX, RBP, R8, R9, R12-R15, RSI always; R10 when the region needs no `lahf` flag park (`lahf_flag_save_ok`) | 9-10 |

So 14 usable = 10 homes + 4 scratch. T1's static map gives 9 homes chosen for the whole program;
the region gets up to 10 chosen for this loop. (Since CODEGEN_VERSION 45 the call frame has no
register: generated code loads its pointer from `CpuState::jit_frame`, the paired-call stack
words live in `CpuState::jit_host_sp/jit_host_limit`, and `RSI` is the static home of x30,
which a loop that makes no call lends like any other unreferenced home. See
`rox-t1/src/call.rs` and APPS-HOTSPOTS.md section 7.) XMM: xmm0-7 stay template scratch, xmm8-15 are 8
region-resident V homes (`VC_SLOTS`, `neon.rs:127`), pinned for the region instead of per block.

Policy (`region::alloc`):

1. Score each guest register: sum over instructions of `block weight x (reads + writes)`, doubled
   when the register is written and live around the back edge (the store-forwarding chain,
   cf. `compiler.rs:4590-4596`). Registers only read once per iteration score low on purpose: a
   memory operand is nearly free.
2. **Affinity first**: a scored register that already has a T1 static home keeps it (no entry or
   exit code at all). Remaining candidates take, in order: free hosts (R10, RSI), then static
   homes whose guest register is *not referenced in the region* ("borrowed": the occupant is stored
   to `CpuState` in the preheader and reloaded on exits, exactly `LoopRegs::borrowed`), then
   static homes whose occupant scores lower than the candidate (evicted to memory for the region).
3. Entry preheader loads only homes that are live-in; each exit stores only homes that may be
   dirty on some path to it (forward may-write dataflow) and that are not already in their static
   home. Exit code lives in the cold arm.
4. **Splitting happens at loop boundaries, not inside blocks**: when a region has more hot
   registers than hosts, an inner loop gets its own assignment and the transition moves sit in the
   inner loop's preheader/exit pads (R3). This is where splitting pays and it needs no interval
   machinery.
5. Any valid assignment must be correct. The allocator's output is checked by a verifier
   (host uniqueness, no scratch/fixed register, borrowed-occupant restore on every exit) and the
   fuzzer randomises it (section 4, WS-E).

### 3.4 Region-level optimisations kept (the "SSA where it pays" list)

- Flag liveness across the region: a flag set that is dead on all in-region paths and at all exits
  is not materialised; `cmp`+`b.cond`, `subs`+`b.cond`, `tst`+`b.cond` and FCMP+`b.cond`
  (`ucomisd; jp slow; jcc`) fuse (integer forms exist: `direct_conditions`, `compiler.rs:4401`).
- Hoisted guards: `FPCR == 0`/MXCSR default checked once in the preheader (and re-checked after an
  in-region helper call); per-op FP templates skip their own check. Same for the SVE VL guard.
- Constants: ADRP/MOVZ/MOVK/literal values propagate across the region's blocks so address
  formation folds into displacements.
- Dead guest-register stores: a write to a memory-resident register that is overwritten before
  any exit or fault site on every path is dropped (only when no fault site intervenes).

Not kept: generic SSA folding/DCE/coalescing, IR state maps, the IR verifier in the hot path.

### 3.5 Control flow inside a region, and flags

The T1 compiler tracks translation-time state along a straight line: `Flags` (in EFLAGS, which
kind, or parked), `flag_save`, the V cache, loop registers. A region adds **internal labels** with
a canonical state every incoming edge must establish:

- register map: the region map (constant, nothing to do);
- flags: per label, from region flag liveness: `Dead` (nothing required), `Eflags(kind)` when
  every predecessor leaves the same kind live (the usual loop back edge; today's flag-carrying
  loop head, `bind_flag_loop_head`, `compiler.rs:4701`), else `Parked` (host form in
  `CpuState::nzcv`);
- V homes: the pinned set, dirty bits conservatively "all pinned dirty" at labels;
- no pending flag save, no pre-indexed base awaiting undo.

R1 needs only the loop-head label (exists). R2 adds join labels. Edges that cannot meet the
canonical state cheaply get a pad.

Exits (side exits, loop exit, fault stubs) run the existing sequence: materialise flags for the
successor's need in **host form** (`prepare_exit_flags`), flush V homes, restore the static map,
then the normal chain site. So at every boundary `CpuState::nzcv` and the homes satisfy the T1
block ABI, by construction rather than by a second implementation.

### 3.6 Memory access, faults, recovery

Unchanged from T1: guest address = host address, direct `mov` with folded addressing modes
(`emit_address`, `compiler.rs:9828`), each access a recorded fault site whose cold stub makes the
state architectural and exits at the faulting PC for T0 to re-execute (`:6499-6580`). The recovery
"map" is that stub: it stores dirty region homes, reloads borrowed occupants, undoes a pre-index
writeback, packs flags and flushes V homes. Stubs dedupe on `FaultState`; the region map is constant
so it adds no new state dimension. No range probes, no helper thunks for ordinary accesses.

Required change: `cache_meta` describes one contiguous guest range per block
(`TranslatedBlock::guest_bytes`, `block.rs`; overlap test at `compiler.rs:885-891`). A region
records a **list of guest ranges**; `invalidate_range`, `guest_blocks` and `CodeGuard::sync`
(`rox-cli/src/smc.rs:149`) iterate it. Day-1 shortcut for contiguous loop traces: the covering range.

### 3.7 Exits, chaining, T1 interop

- Region entry = T1 body-entry ABI (static homes live, flags parked per the region's live-in need).
  The preheader converts to the region map; the back edge targets the label after it.
- Publishing: compile the region, then `invalidate_blocks([entry_pc])` to unlink the old T1 head
  block and publish the region under `entry_pc` in the chain map and shadow dispatch table.
  Predecessors re-link lazily through their chain stubs. T1 blocks for interior PCs stay valid
  (a side entry runs T1 until it reaches the head).
- Region exits are T1 chain sites to T1 blocks or other regions. Indirect exits use T1's inline
  probe; in-region `BL`/`RET` use call pairing unless inlined (R3).
- Fallback: if `compile_region` returns `Unsupported`, record the head as refused and keep T1.

### 3.8 Tier-up, compile mode, code cache

- **Trigger**: profile windows. Window 1 starts at process start as today (budget 2M entries,
  `rox-cli/src/lib.rs:2883`). On expiry `finish_entry_profile` (`:760-800`) already invalidates the
  hot blocks to retranslate them without counters; T2 compiles regions for the hot loop heads at
  that point instead. Windows re-arm when the count of newly translated blocks since the last
  window exceeds a threshold (new phase of the program), with exponential back-off, so steady
  state carries no counters. Target overhead of profiling: <= 2% (measured today at 1.5-3.5% for
  the one-shot window; the counter is 3 instructions with two memory RMWs and should shrink to one
  `sub dword [abs], 1; js`).
- **Synchronous compile** at the dispatcher safe point where the window expires. T1 compiles at
  ~8 us/block; a region is a few blocks of the same templates plus linear analyses, so tens to low
  hundreds of microseconds for code that will run for milliseconds. Background compilation is
  deliberately out of scope: the cache is a bump allocator with in-place chain patching and the
  differential tests want determinism. Revisit only if apps show > 2% of time in region compiles.
- **Preemptible mode** (timers armed / > 1 thread, `count_retired`): phase 1 disables regions and
  runs T1 as today. Phase 2 adds a back-edge budget check (`sub [frame+RETIRED], n; js exit`).
- **Code cache**: same `rox_cache::Cache`, regions are blocks with extra metadata. They are
  excluded from the persistent AOT image (`persist.rs`) until the image format carries region
  ranges and fault sites.
- **Switches**: `ROX_T2=1` enables region promotion on top of the T1 dispatcher (default once the
  gates pass); `ROX_T2_SHAPE=r1|r2|r3`; `ROX_T2_LEGACY=1` selects the old lifter/backend;
  `ROX_T2_REGION_LIMIT=n` bisects by compiling only the first n regions.

## 4. Work breakdown

Five workstreams. File ownership is exclusive unless stated. Hour 0 (WS-A, before the others
start): land the seam commit with `rox-t1/src/region.rs` (`RegionPlan` types, plan verifier
signature), `pub fn guest_effects`/`is_terminator` re-exports, and a stub
`T1::compile_region` returning `Unsupported`. After that nobody but WS-A edits `compiler.rs`.

| WS | Owns (files) | Delivers |
|---|---|---|
| **A. Region emitter** | `rox-t1/src/compiler.rs`, `rox-t1/src/flags.rs`, `rox-t1/src/region.rs`, `rox-t1/src/block.rs`, `rox-t1/src/chain.rs` | `compile_region`: region map (generalised `LoopRegs`), non-contiguous instruction lists, side exits in both branch directions, internal labels, multi-range cache meta, region publish/unlink |
| **B. Selection + allocation** | new `rox-t2/src/region/{mod,select,cfg,liveness,alloc}.rs`, `rox-t2/Cargo.toml`, `rox-t2/src/lib.rs` | `plan_region(decoded blocks, counts, static map) -> RegionPlan`; R1 then R2 then R3 shapes; liveness/dirty/flag/constant dataflow; allocator + its unit and property tests. Pure functions, no codegen |
| **C. FP / vector in regions** | `rox-t1/src/neon.rs`, `rox-t1/src/sve_fast.rs`, `rox-t1/src/value_cache.rs` | Hoisted FPCR/MXCSR guard (first as a per-block guard that works without regions), FCMP+`b.cond` fusion, pinned V homes across internal labels, SVE VL guard hoist |
| **D. Tiering + runtime** | `rox-cli/src/lib.rs`, `rox-cli/src/smc.rs`, `rox-cli/src/threading.rs`, `rox-t1/src/profile.rs`, `rox-t1/src/dispatch.rs`, `rox-t1/src/persist.rs` | Default-on profile windows + re-arm, hot loop-head detection, synchronous promotion in `finish_entry_profile`, refusal cache, multi-range `CodeGuard`, preemptible-mode handling, env switches, `ROX_JIT_VERBOSE` region stats |
| **E. Verification + measurement** | new `rox-t1/tests/region_*.rs`, `rox-difftest/**`, `tools/bench/suite.sh`, `tools/bench/apps.sh`, `tools/e2e.sh`, `tools/fuzz.sh`, new `tools/bench/region-report.sh` | Random-plan differential fuzzer, fault-injection and SMC fixtures, per-kernel "time in regions" and host-insns/guest-insn report, nightly-free CI gates |

C needs one field threaded from `Compiler` into `neon::Emit` ("FP guard already valid"): WS-A adds
the one-line plumbing on request; C never edits `compiler.rs`. B and A meet only at `RegionPlan`.
D calls `plan_region` + `compile_region` and nothing else from A/B.

Merging: per project practice, never trust a clean rebase of overlapping edits. Each merge runs
build + `cargo test -p rox-t1 -p rox-t2 -p rox-cli` + clippy with `TMPDIR=target/tmp`, under a
timeout, and merge is a separate step from the test run.

### Milestones (targets; suite % native, T1 today in brackets)

| When | What | Gate (measurable) | Test gate |
|---|---|---|---|
| **Day 1** | C: hoisted FP guard per block/self-loop. A+B+D: R1 loop traces for integer+memory loops with the full region map, promoted from window 1 | **matrix [58] >= 68**, and **at least one of hash [73] / lz77 [68] / sort [78] / strings [61] up by >= 5 points**; no kernel regresses > 2% | `cargo test --workspace`, e2e 54/54 with `ROX_T2=1`, CRC gates in `suite.sh`, region differential tests (fixed plans) |
| Day 2 | A+B: R2 (joins, both-hot arms), flag liveness across region, dirty-only exit stores. C: FCMP fusion, pinned V homes. E: random-plan fuzzer running | hash >= 82, lz77 >= 78, sort >= 84, matrix >= 78, strings >= 70; suite geomean >= 78 | + fuzz 40-core set under `ROX_T2=1`, fault-injection fixture (every fault site of 3 kernels), SMC fixture, busybox 10/10 |
| Day 3 | A+B: R3 nests + leaf-call inlining with guarded RET; D: profile re-arm, preemptible-mode back-edge check; interp `BR` inline target cache | recurse [53] >= 68, strings >= 76, interp [96] >= 96, pointer [86] >= 88; **suite geomean >= 80**, CoreMark >= 80 | + threads/timer fixtures with regions on, node-e2e, 2-hour T0-vs-T2 fuzz (no 24 h runs) |
| Day 4-5 | Apps: start-up cost (window tuning, cold filter interplay), lua/sqlite/zstd region coverage, AOT image exclusion verified; delete legacy T2 from the dispatcher | apps geomean [63] >= 72; profile overhead <= 2% on apps with no hot loops | full gate list in docs/GATES.md with `ROX_T2=1` as default |

Day 1 is deliberately two independent bets (C on matrix; A/B/D on integer loops) so one slipping
still leaves a measured win. If neither integer kernel moves, WS-E's region report says why before
day 2 work starts (regions not selected, not entered, or entered but exits dominate).

## 5. Risks and what to measure

| Risk | Why it matters | Mitigation / signal |
|---|---|---|
| `compiler.rs` is one 12k-line file with dense implicit state (flags, flag saves, V cache, loop regs) | Region labels add a join that straight-line state tracking never had; a missed state dimension is a silent miscompile | Single owner (WS-A); canonical-label state asserted at every edge in debug builds; random-plan fuzzer; `ROX_T2_REGION_LIMIT` bisection |
| Loops are not where the remaining time is | recurse/strings/apps lose to calls, indirect branches and start-up; R1/R2 do not touch those | Measure first: % of guest instructions executed inside regions per kernel and per app (target >= 70% on suite kernels). Day 3 call inlining and Day 4 start-up work are sized by this number |
| Exit-heavy regions get slower | Borrowed homes cost a store+reload per exit; a loop that exits every few iterations pays more than it saves (the reason T1 restricts straight-line promotion, `compiler.rs:4540-4547`) | Affinity-first allocation; selection requires expected trip count >= 8 (head count / entry-from-outside count); report exits per region entry |
| Stale profile / phase changes | One-shot window picks the wrong loops for long-running apps | Re-arm policy (3.8); measure regions compiled vs entered, and time in T1 blocks that are loop heads after the last window |
| Precise state at faults with region maps | A fault stub that forgets a dirty home or a borrowed occupant corrupts guest state only on rare paths | Fault-injection test: `mprotect(PROT_NONE)` each data page in turn, compare full `CpuState` + memory against T0 at the signal; same for SMC writes into a running region |
| SMC with non-contiguous regions | Covering range over-invalidates; missing range under-invalidates (wrong code keeps running) | Multi-range metadata before R1 follows any non-contiguous branch; SMC fixture writes into each constituent block |
| Preemption and signals | A region never returns to the dispatcher; timers/threads rely on dispatcher returns | Phase 1: regions off in `count_retired` mode (measured cost: none vs today). Phase 2: back-edge check, gated by the timer/thread fixtures |
| FP guard hoisting changes semantics | FPCR/FPSR written inside the region, or by a signal handler between iterations | Region ends at FPCR/FPSR writes; guard re-checked after helper calls and at every region entry; TestFloat quick + the fp fixture under `ROX_T2=1` |
| Parallel-merge splices | Five agents, one hot crate | Exclusive file ownership above; seam commit first; build+test+clippy before every merge |

Always-on measurements (WS-E's report, run with every milestone):

1. Suite and apps % native, medians of 5/3 runs, CRC-gated (`tools/bench/suite.sh`, `apps.sh`), T1 vs T2 side by side.
2. Coverage: fraction of guest instructions executed inside regions; regions compiled / entered / refused (with reasons).
3. Density: host instructions per guest instruction inside regions vs the same PCs under T1 (`InstSpan` + callgrind, `rox-t1/src/profile.rs`); target <= 1.3.
4. Boundary cost: exits per region entry, stores+loads per exit, flag packs per 1k guest instructions.
5. Compile cost: microseconds per region, total region compile time as % of run time, profile-window overhead.
6. Memory homes: per region, guest registers left in `CpuState` weighted by use (allocator pressure; tells whether 10 homes suffice or R3 splitting is needed).

## Function regions (`RegionShape::Func`), 2026-11-25

Loops are not where lua, sqlite and xz spend their time, so the tier also compiles hot
*acyclic* code. Measured on this host, interleaved min-of-N; see the numbers before relying
on any of it: the shape pays on call-heavy recursion and is neutral on the three apps.

* **Shape.** `RegionShape::Func`: any in-region edges, no edge has to return to block 0 (inner
  loops that do not pass through it are fine). The entry is a hot direct-call target or any hot
  block no region covers; the region ends at `RET` (the T1 paired return), at an indirect
  branch or call, at a call of an untranslated callee, or at a side exit. Direct calls of
  translated callees stay real paired calls (`LeaveKind::Call`), small callees are inlined as in
  loops, and a call of the region's own entry is a host `call` of its own body entry, so
  recursion stays paired. Selection (`select::func`) grows hottest-first from the entry over
  blocks with at least 1/8 of its count and stops at a *hot join* (a block more than twice as
  hot as the block that reaches it: copying a shared tail into a region moves only that
  entry's share of it, and cost interp 8% before the rule).
* **Entry and exit moves.** The emitter no longer loads every home in the preheader and stores
  every written home at every exit. `region::sync_facts` (shared by planner, verifier and
  emitter) keeps one invariant, *a home that may be dirty is valid*: the preheader loads
  `want_in[0]` (read before written, or possibly dirty at a join the entry path reaches without
  writing it), each exit, fault stub and helper call stores the homes that may be dirty at its
  instruction, and a real call stores those, restarts the dirty set and reloads only what its
  continuation wants. Loop regions use the same sets (never more moves than before).
* **Cost model.** `alloc::allocate_costed`: gain = weighted references, cost = weighted moves
  at the entry, the exits and the real calls; a home needs `ROX_T2_FUNC_REFS` (2) net operands
  per entry, `R10` twice that, and a lent static home additionally its two moves per entry and
  per call. A region without a home or an inlined call is not compiled.
* **Default.** Only functions that call their own entry are compiled (`ROX_T2_FUNC` unset):
  recursion is the one shape that measurably pays (suite `recurse` +5 points), and the seed
  filter (a hot `BL` back to the seed from at most 16 KB above it) keeps every other program
  on exactly the loop-only path: same regions, same translations. `ROX_T2_FUNC=all` seeds every
  hot uncovered block (neutral to -2% on xz/sqlite/lua), `ROX_T2_FUNC=0` none.
* **Windows.** Unchanged by default (a fruitless window is the last). `ROX_T2_REARM_ALWAYS=1`
  keeps opening windows with a growing translation back-off and recounts the newest blocks;
  each window costs 2-3 ms (two `invalidate_blocks` rounds at about 1 ms each plus the
  retranslations), and on lua/sqlite/xz the regions found that way did not pay for it.

What did not pay: function regions of interpreter handlers (4-18 instructions: the entry and
exit moves and the flag pack before the indirect branch cost more than one home saves),
regions without homes (`ROX_T2_FUNC_HOMES=0`), homes across real calls when the registers are
only live across the call, and extra profile windows on the apps.
