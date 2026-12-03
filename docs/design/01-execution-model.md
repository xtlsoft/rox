# 01 — Execution model: tiers, regions, code cache, control flow

Detail and rationale: [research memo](../research/design-memo.md) §1, §5.

## 1. Tiers

| Tier | What | Unit | Compile cost / guest insn | Quality (host uops / guest insn) | Trigger |
| --- | --- | --- | --- | --- | --- |
| T0 | interpreter generated from `rox-sem` | instruction | — | 30–60 (interpreted) | oracle, single-step, fallback only |
| T1 | **template JIT** (no IR), single pass with decode-ahead | extended basic block | 100–300 ns | 1.6–2.0 | first execution |
| T2 | SSA region compiler (`rox-ir`, `rox-t2`), background threads | loop / trace / function | 3–10 µs | 1.15–1.3 | ~2k back-edges / ~1k entries, or sampling |
| AOT | T2 over whole binaries, persisted | function / binary | 20–100 µs (offline) | 1.1–1.25 | install / idle / previous runs |

All numbers are estimates to be replaced by measurements.

* **T1 is a template JIT, not a lowering of IR.** Its templates are the most
  performance-critical artifact, and they are checked against the `rox-sem` semantics by
  differential and SMT tests (09). Decode-ahead over fixed-width instructions gives flag liveness
  and pair fusion (`cmp+b.cond`, `adrp+add/ldr`, `ldxr…stxr` loops) at almost no cost. Tier-up
  counters sit only on back-edges and function entries, supplemented by timer sampling
  (host PC → unit).
* **T2** never blocks the guest thread. It installs code by patching the T1 entry jump.
* **No Cranelift or LLVM on the execution path.** Cranelift has no first-class flags, allows at
  most one pinned register, has wasm-shaped SIMD and no patchable chains or recovery maps, and is
  about 10× too slow for T1. LLVM costs milliseconds per function and fights precise state. Reuse
  only `regalloc2`. LLVM and Z3 are allowed offline, to verify or superoptimise rules.
* Field evidence: box64 (no IR) is competitive with FEX (SSA IR), and Rosetta 2 is a careful
  per-instruction translator. Mapping quality and runtime mechanisms dominate. rox needs T2
  mainly because of the register deficit.

## 2. Persistent cache (designed in from the start)

* Key: content hash of the guest text range (ELF build-id as a fast path, then verified), rox
  version, host feature vector, guest persona/config (VL, TBI mode, FP mode, register map, page
  size).
* Output is position-independent and relocated against the guest load bias, the runtime helper
  table and the code cache. The file is mmapped `PROT_READ|PROT_EXEC` and shared across processes
  through the page cache.
* T2 output **and profiles** (hot edges, indirect-target sets, observed TBI/alignment/NaN
  behaviour, sites rewritten after traps) are stored, so later runs start optimised.
* Guest JIT code is never cached. Cache files are per-user, hash-verified, and never trusted if
  another principal can write them. One flag disables the cache, and CI also runs with it off.

## 3. Code cache

* A single reserved range at 2–4 GiB (05 §1), **double-mapped** from a memfd: an RW view for
  writing and patching, an RX view for execution. W^X holds without `mprotect` churn.
* **No writable data on hot code pages.** This covers counters, IBTC entries and patchable
  literals. On x86, stores near in-flight code cause SMC machine clears. Batch chain patches and
  watch `machine_clears.smc`.
* Keep code dense, put cold paths out of line, back with huge pages where possible, and measure
  DSB coverage. Front-end pressure from 1.5–2× code expansion is a real cost.
* Translations are keyed by `(pc, context)`. The context holds translation-time mode bits: FPCR.DN
  / AH / FZ16, SVE VL, PSTATE.SM / ZA, and in system mode EL and MMU state. A mode change switches
  dispatch context instead of adding dynamic checks.
* Freed code is reclaimed by epoch: it is not reused until every thread has passed a safepoint
  since the invalidation.

## 4. Direct branches

Exits start as stubs into the dispatcher and are patched to `jmp rel32` once the target exists.
Patching uses aligned atomic stores in the RW view. Unchaining reverses this, for invalidation and
for kicking threads.

## 5. Returns and indirect branches

### 5.1 Returns use the host return-address stack

```asm
; guest: bl callee          (R = return address, imm32 thanks to the low-address policy)
  mov   qword [rbp+x30], R
  call  T(callee)           ; pushes the host return address on the HOST stack
pad:                        ; the host RET lands here
  lea   rcx, [rcx - R]      ; rcx = guest return target supplied by the RET site
  jrcxz cont                ; flag-free check
  jmp   miss_R              ; cold: re-add R, then go through the indirect lookup
cont:

; guest: ret
  mov   rcx, [rbp+x30]
  ret                       ; predicted by the host RAS
```

* Any mismatch is only a miss. This covers longjmp, C++ unwinding, `swapcontext`, goroutine
  switches and guests that never return. The host stack holds only return addresses and helper
  frames.
* Overflow hits a guard page and the handler resets RSP. On underflow, the top page is pre-filled
  with an underflow stub address that dispatches on RCX.
* **Invalidation scrubs every thread's host return stack** at its next safepoint, overwriting
  entries with the underflow stub, so a stale return address never points into freed code.
* rox doesn't opt into CET shadow stacks, and disables any it inherits. `bl .+4`
  (PC materialisation) is translated as a move.

### 5.2 Indirect branches (`BR`, `BLR`, missed returns)

* **Every guest indirect site ends in its own host indirect `jmp`.** There is no shared
  dispatcher jump, so the host predictor sees the same per-site history the guest had. A hit
  makes no runtime call and saves no registers.
* Primary lookup is the **shadow target map**: one `u32` host-code offset per 4-byte guest
  instruction slot of the low code zone, at `[1 GiB, 2 GiB)`:
  ```asm
  rorx  rcx, r_tgt, 2              ; pc>>2, with pc[1:0] rotated into the high bits
  cmp   rcx, CODE_ZONE_END>>2      ; one compare rejects both out-of-zone and misaligned PCs
  jae   slow                       ; hashed IBTC, or a PC-alignment fault
  mov   ecx, [rcx*4 + SHADOW]
  jmp   rcx                        ; (in strict-flags mode, flags are parked in AX first)
  ```
  Unpopulated shadow pages are `PROT_NONE`, and the first fault fills a page with miss stubs. **The
  range check is mandatory.** Without it, a wild target indexes arbitrary memory and becomes a
  host jump target.
* The fallback is a per-thread hashed IBTC, used for code outside the zone, non-identity mode and
  non-Linux hosts.
* T2: for profile-dominant targets, emit a guard and continue the region through the target.
  Recognise **jump tables** (`cmp; b.hi; adr; ldrb/ldrh/ldrsw; add; br`) and register an
  invalidation dependency on the guest table's mapping. **PLT stubs** are translated as one unit
  and can be speculated once the GOT slot settles.

## 6. Precise faults and asynchronous signals

* There are no trapped guest FP exceptions: Arm FPCR trap enables are RAZ/WI on real cores, and
  integer divide never traps. Host faults that need precise guest state are therefore
  **memory-access faults at known sites** (SIGSEGV/SIGBUS, `#GP` for tagged addresses) plus rox's
  own deliberate traps: unmasked SSE invalid (06), poll faults, first-fault loads.
* **T1**: guest registers are in their static homes at every instruction boundary, so recovery
  needs only host PC → guest PC (delta-encoded, about 1–2 bytes per instruction) and a per-site
  flag descriptor. Templates do the access before the writeback. For LDP, the first word goes to a
  scratch register, so no guest register changes if either half faults.
* **T2**: per-site recovery maps record where each guest register lives: host reg, spill slot,
  home, constant, `reg+imm`, or "reload from memory". Guest memory accesses keep their order and
  are not hoisted speculatively. Fused RMW is allowed, with the fault attributed to the store.
* **Asynchronous signals and interrupts are delivered only at safepoints.** The host handler
  queues the signal and arms the thread's poll pointer. Polls are a flag-free
  `mov rcx,[rbp+poll]; mov cl,[rcx]` on back-edge exits, and arming means storing a non-canonical
  pointer, so the fault is the safepoint. Later this moves to patchable back-edges with no polls.
  Target latency is under 50 µs, because Go preemption, JVM safepoints and timers depend on it.

## 7. Self-modifying and JIT-generated guest code

* AArch64 **requires** `IC IVAU` + `ISB` before modified code runs, and Linux EL0 executes
  `IC IVAU` directly. rox translates `IC IVAU` as "invalidate translations overlapping this line".
  There is no write-protection and no per-store check. Stale execution before the flush is
  architecturally allowed, so this is strict, not lax.
* `ISB` ends a translation unit. Per-page translation counts give an O(1) "nothing to do".
  Advertising a larger `CTR_EL0.IminLine` lets guest flush loops issue one invalidation per page
  (still to be verified).
* Kernel-mediated changes also invalidate: `munmap`, `mmap(MAP_FIXED)` over code, `mremap`,
  `mprotect` dropping exec, `madvise(DONTNEED)` on file text, `shmdt`, and ptrace or
  `process_vm_writev` pokes. RX↔RW flips by W^X JITs are ignored, because the JIT flushes after
  writing.
* Each guest instruction word is read exactly once per translation.
* An opt-in paranoid mode write-protects translated pages, for guests that don't follow the
  rules.

## 8. Threading

Guest threads are host threads, 1:1, created with raw `clone` in the freestanding runtime (07).
The code cache is shared. T1 compiles on the thread that needs the code, T2 on a background pool.
Fork keeps the code cache as copy-on-write.
