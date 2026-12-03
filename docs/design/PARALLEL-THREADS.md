# Parallel guest threads (WS-A)

Status: **parallel is the default** (§22, flipped 2026-11-28; implemented M4b-M8; §23 has the short-run cost). Originally: design, phase 1 (2026-11-26). The implementation starts in wave 2, after WS-B and WS-H
land. This doc replaces the "Threading" sketch in [01 §8](01-execution-model.md#8-threading)
with a plan that matches the code as it is today.

Goal: under T1 and T2 every guest thread runs on its own host thread. The cooperative scheduler
stays, as `--threads=coop` and as the T0 path. Done when:
- a pthread stress suite matches qemu;
- `zstd -T4` and `xz -T4` scale;
- `make -j` works inside the rootfs;
- the Go and Java runtimes start;
- single-threaded code is not measurably slower.

## 0. Where we start

What the code does today. File references are to `crates/`.

| Area | Today | Why it matters for parallel threads |
|---|---|---|
| Thread model | `rox-cli/src/threading.rs`: one host thread runs every guest thread. `Syscalls::process.threads` (`ThreadTable`) holds every thread's `CpuState`, and the dispatcher copies the running one in and out at scheduling points. | Per-thread state already exists as records. The dispatcher's local `state` becomes the thread's own `CpuState`. |
| Per-thread syscall fields | `ProcessState::switch_to` / `save_live_thread` swap the per-thread fields (signal queue, mask, altstack, tid, robust list...) in and out of `ProcessState`. | Under one process lock, the same swap lets every host thread reuse the syscall layer unchanged (§6.1). |
| Blocking | Futex, sleep and child waits are emulated waiter records (`FutexWait`, `SleepWait`, `WaitChild`). With more than one thread, blocking I/O becomes non-blocking plus `IoWait` plus `SyscallOutcome::Retry`, and the scheduler `ppoll`s the parked descriptors. | Each kind of block is already a record the syscall layer returns. A parallel thread can wait on that record without holding any lock (§5.2). |
| Preemption | With more than one thread or an armed timer, `T1Jit::unchain` retranslates everything with `count_retired`. Every body entry then charges a retired-instruction budget (`T1_PREEMPT_INSNS`), and regions and loop-local homes are off. | Measured at 6–94% slower than plain T1 (§10). The parallel design replaces it with a poll. |
| Code cache | One `T1` (`&mut` to compile, `&self` to run) and one `rox_cache::Cache` (512 MiB reserved, committed lazily; `ROX_CODE_CACHE_SIZE`) with a bump allocator. Bytes are reused only after a full flush (`T1Jit::flush_code_cache`, when the cache is full) or a translator change that drops every block (`unchain`/`rechain`/remap), all at a dispatcher safe point. `ChainMap` and `IndirectMap` are owned by the `T1`. `run_block*` takes `&self`, but the counters are `Cell`s, `active_frame` is one `AtomicPtr`, and the CLI keeps a static `ACTIVE_T1` for the fault hook. | Execution is already read-only with respect to the translator, apart from those few fields. Translation is not. |
| Guest memory | `HostSpace` is identity-mapped: guest VA == host VA. Translated code dereferences guest addresses directly. | Futexes can be host futexes on the same address, and TSO plain moves are already right. |
| Exclusives | `emit_exclusive`: LDXR records (addr, size, value) in `CpuState`; STXR does a plain compare and a plain store. | Not atomic across host threads. |
| LSE atomics, DMB, LDAXR pairs | No user-mode T1 template. The block splits, and T0 executes one instruction (`exec_atomic` is a plain read-modify-write through `Memory`). `DMB` is a T0 no-op. | Neither atomic nor fenced across host threads, and every one exits to the dispatcher. |
| LDAR / STLR | Decoded as a plain `Op::LoadStore` (`rox-a64/src/decode.rs`, `decode_atomic`). The acquire/release bit is lost. | STLR followed by LDAR needs a store-load fence on x86 (§4.2). |
| SMC | `rox-cli/src/smc.rs` `CodeGuard` compares watched words after T0 steps and syscalls. `IC IVAU` and `IC IALLU` invalidate. | Invalidation has to reach blocks that other threads are running (§3). |
| System mode | `rox-system/src/jit.rs` host-thread backend: one translator, cache shard and gate (mutex) per vCPU, an invalidation generation, stop-the-world `invalidate_all`. `exclusive.rs`: a `GlobalMonitor` keyed by physical address with page write generations. | We reuse the patterns (gates, generations, stop-the-world) but not the monitor (§4.1) or the per-vCPU translators (§2.1). |
| Fork | `rox-cli/src/process.rs`: the host fork bridge. `hostproc::fork` requires a single-threaded host process, and the child drops the inherited code cache. | A multi-threaded host fork must quiesce the other threads and their locks first (§6.2). |

## 1. Threading model

### 1.1 Modes

- `--threads=parallel`: the T1/T2 default once M5 lands. Before that it is opt-in, with
  `ROX_THREADS=parallel` as well.
- `--threads=coop`: today's scheduler, unchanged. `--engine interp`, `t2-legacy`, AOT dumps and
  any run with a deterministic clock (`ROX_FAST_CLOCK`) force it.
- A process starts single-threaded in **solo mode**. The translator is built exactly as today:
  no polls and no atomic overheads that a single thread does not need (see §4.3 for which
  atomics stay native even here). The switch to parallel mode happens on the first successful
  `clone(CLONE_THREAD)`, on the cloning thread, before the child runs. At that moment there is
  exactly one host thread, so the switch needs no stop-the-world:
  1. retranslate: drop every block handle and reconfigure the translator with
     `poll_interrupt` (the `unchain` path today);
  2. move `Syscalls` and `HostSpace` behind the process locks (§6.1);
  3. spawn the host thread.
- A process never returns to solo mode, even when only one thread is left. The hysteresis that
  `rechain` has today is not worth it: a pool that shrinks to one thread usually grows again.
  Fork children and execve start in solo mode.

### 1.2 One host thread per guest thread

- **Spawning.** `std::thread::Builder` with an 8 MiB host stack (call pairing and helper frames
  use the host stack), named after the guest tid. We do not use raw `clone`: rox is a Rust std
  program, and host TLS and the allocator need a real pthread.
- **Tids.** The guest tid is the host tid (`gettid()` on the new host thread). Guest pid is
  already the host pid. Benefits:
  - `tgkill`, `/proc/self/task`, `sched_setaffinity(tid)` and `PI` futex owner words all work
    without translation;
  - the kernel's PI futex protocol needs the futex word to hold a real host tid.

  The child cannot know its tid before it runs, so the parent creates it with a startup
  handshake: spawn, the child publishes `gettid()`, the parent waits, then
  `CLONE_PARENT_SETTID`, `CLONE_CHILD_SETTID` and the parent's return value use the real tid.
- **Thread exit.**
  1. Run `CLONE_CHILD_CLEARTID`: an atomic store of 0 and a host `FUTEX_WAKE`.
  2. Walk the robust list (the existing walker, with host atomics and host futex wakes).
  3. Mark the record dead, then return from the host thread function.

  The robust list stays emulated rather than passed to the host's `set_robust_list`. The host
  glibc owns that slot for rox's own pthread. A guest thread only dies through our exit path,
  so we lose no robustness.

### 1.3 Ownership of `CpuState`

- Each guest thread's `CpuState` lives in a `Box` owned by its host thread, the **owner**. Only
  the owner reads or writes the architectural fields, and it passes `*mut CpuState` to the
  generated code as today.
- The shared `ThreadRecord` (in the thread registry, under the process lock) holds:
  - the tid, the status and the per-thread syscall context, as today;
  - `kick: *const AtomicU8`, which points at the owner's `CpuState::interrupt`. Other threads
    may only touch that one byte, with an atomic store, and the owner clears it;
  - `host_thread: pthread_t` for the kick signal;
  - `parked: Option<CpuState>`: a copy published while the thread is stopped at a safe point.
    Core dumps, the gdbstub, `ptrace` and `/proc/<tid>/...` read the copy, and only during a
    stop-the-world (§3.4).
- `ThreadTable::current_cpu` / `set_current_cpu` disappear from the parallel path. The coop
  path keeps them.

## 2. Code cache publication and concurrency

### 2.1 Shared cache, one translation lock

There is one `rox_cache::Cache` and one translator per process, shared by every thread:
- `Translator = Mutex<TranslatorState>`, where `TranslatorState` holds the mutable part of
  today's `T1` (decode cache, flag analysis, chain map, `cache_meta`, regions, pool, refused
  set, profile) plus the `CodeGuard`, the cold-visit counters, the `Tier`, and the shared
  `pc → TranslatedBlock` map.
- A thread that misses compiles under the lock, on its own host thread. This matches 01 §8.

Why not per-thread translators, as system mode has per vCPU?
- System mode needs per-vCPU translation because two vCPUs can run different address spaces.
  User-mode threads share one address space, so a block is valid for every thread.
- Per-thread translators would translate everything N times. That is fine for `zstd -T4`, but
  ruinous for a JVM or Go program with 20–200 threads: the system-mode doc reports that half
  of a 2–4 vCPU boot is spent in T1's compiler for exactly this reason.
- Per-thread translators also need per-thread caches (the bump allocator has one writer), and
  that multiplies the 4 MiB cache.

### 2.2 Split `T1` into a translator and a runner

The prerequisite refactor (M3), done while still single-host-threaded:
- `T1Shared` (`Sync`, behind an `Arc`, immutable after publication): the config, the shared
  sequences, the stub pool base, and the **fault-site table**.
  - The table maps host PC to recovery. It is append-only: a sorted vector of immutable
    chunks, published with an atomic pointer swap, so the SIGSEGV hook can read it without a
    lock.
  - The fault hook finds the table through a thread-local pointer instead of the static
    `ACTIVE_T1`. `active_frame` becomes a thread-local.
- `T1Runner` (one per thread, not `Sync`):
  - the per-thread `IndirectMap` (§2.4);
  - the probe and hit counters (`Cell`s today);
  - the helper context;
  - the per-thread **L1 block lookup**: a direct-mapped `pc → TranslatedBlock` array of 4 Ki
    entries, checked before the shared map;
  - the epoch it was last validated at (§3.1).
- The dispatcher hot path is: an L1 hit runs with no lock. An L1 miss takes the translation
  lock and looks in the shared map, or compiles, then fills L1.

  Today's single-threaded dispatcher pays a `HashMap` lookup per dispatch. The L1 adds one
  epoch load per dispatch, which is cheaper than the hash.

### 2.3 Chaining across threads

- Chain patching already has the right shape. `rox_cache::Cache::patch_u32` is an aligned
  4-byte release store to the `jmp rel32` displacement, through the RW view. The opcode byte
  never changes.
- A thread running the site concurrently sees the old or the new target, never a torn one.
  The displacement is 4-byte aligned, so it never straddles a cache line, and x86 cross-modifying
  code of a single aligned dword is safe in practice. QEMU's TB chaining and DynamoRIO rely on
  it.
- The patching thread holds the translation lock, so `ChainMap` has one writer.
- **Unchaining** (invalidation) restores the cold half the same way. A thread already past the
  site finishes the stale block and exits at its next unpatched edge.
- **Code bytes are never freed** while any thread can run (today's cache never reuses bytes,
  and that stays true until §3.3). A stale jump or a stale return address always lands in valid,
  if outdated, code. This is the invariant that makes everything below cheap: invalidation is a
  publication problem, not a memory-safety problem.
- Call pairing is per thread: the paired frames live on the owner's host stack.

### 2.4 Indirect-branch table: per thread

The shared `IndirectMap` has an ABA race. A probe loads the tag (`cmp target, [slot]`), then
loads the entry (`jmp [slot+8]`) as a separate access. If a writer replaces the slot from PC A
to PC B between the two loads, the reader jumps to B's block with guest target A, and the guest
silently goes wrong. TSO orders the two loads with each other, not against the writer's three
stores.

Options:

| Option | Cost |
|---|---|
| per-thread table | 1 MiB of virtual space per thread, lazily touched; a miss refills only that thread |
| 16-byte atomic slot (`cmpxchg16b` write, one `movdqa` read) | one extra uop on every indirect branch, and vector-load atomicity is only architecturally promised on AVX parts |
| validate at block entry | a compare at every block, which is the cost we are trying to avoid |

**Decision: a per-thread table.** The probe already loads the table base from `CallFrame`, so
generated code does not change: `CallFrame::new` takes the runner's base instead of the
translator's.

Rules:
- Invalidation clears matching tags in **every** live thread's table. A cross-thread clear
  writes **only the tag**, an atomic store of `empty_tag`.
- The entry word is never zeroed or repointed while the slot could be read. Today's `remove`
  zeroes it, and that becomes a jump to address 0 under the same race. A reader that loaded the
  old tag runs the stale-but-valid block once.
- Only the owner publishes new entries into its own table.

### 2.5 Other per-invocation state

- `CallFrame`, the helper context and the call-pairing shadow stack are already per invocation,
  on the owner's stack.
- The entry-profile counters are a shared array that generated code increments. Racy increments
  lose a count now and then, which a heuristic tolerates.
- `profile_stop` (the profile budget) and `entry_profile_expired` become relaxed atomics.

## 3. Invalidation: epochs, kicks and safe points

### 3.1 Publication epoch

`code_epoch: AtomicU64` is bumped by any operation that removes a block from the shared map:
- an SMC flush or `IC IVAU`/`IALLU`;
- `munmap`, `mprotect` dropping exec, or `mmap(MAP_FIXED)` over code;
- a profile window that retranslates hot blocks;
- tier-up publishing a region over its blocks;
- the solo → parallel reconfigure.

The bump happens under the translation lock, after the map, chain and indirect updates. Each
dispatcher iteration compares the runner's epoch with a relaxed load. On a change it clears its
L1 (4 Ki entries, rare) and adopts the new epoch.

### 3.2 Removing a block that other threads may be running

Under the translation lock:
1. Remove the block from the shared map and `ChainMap::remove` it. This unpatches every site
   that jumps into it.
2. Clear its tag in every runner's indirect table (§2.4).
3. Bump `code_epoch`.
4. Set every other thread's `interrupt` byte (no host signal).

The writer does **not** wait for the other threads. Stale execution is bounded:
- a thread inside the block finishes the block, or the current loop iteration;
- its next body entry polls, sees the request, and returns to the dispatcher;
- the dispatcher then sees the new epoch and re-looks-up.

This is the architecture's own contract:
- **Cross-thread SMC.** The modifying thread runs `IC IVAU` (broadcast). Another thread must
  execute a context synchronization event (`ISB`) before it is guaranteed to fetch the new
  code. Leaving the current block is our ISB.
- **`munmap` while another thread executes the range.** That is a guest race. On hardware the
  other thread faults "soon". Here it faults at its next block boundary or immediately, if its
  next access touches the unmapped page.

Interrupting every thread for an invalidation costs each thread one dispatcher round trip.
Profile windows invalidate a few times per second at most, so this is noise.

### 3.3 Reclaiming code: the only stop-the-world on the code path

The cache is never compacted while threads run. When it fills, the translator does a full
flush. In cooperative mode this exists today: `T1Jit::flush_code_cache` in
`rox-cli/src/lib.rs`, called from the dispatcher when `T1::compile` (or a region compile in
the tier-up, via `Tier::cache_full`) returns `CacheError::OutOfSpace`. It runs between
`run_block` calls, so it is already a stop-the-world point: every guest thread is parked in
the dispatcher's thread table. It calls `Cache::reset` (bump pointer back to zero) and
`T1::reconfigure` with the same config, which drops the chain map, cold-stub pool, indirect
table, `cache_meta`, regions and the entry profile, and keeps only what depends on guest words
(decode cache, flag summaries, refusals). The dispatcher drops its handles, `CodeGuard`
watches, tier-up region sets and deferred AOT images. `unchain`/`rechain`/the remap also reset
the cache, since they drop every block anyway. `--stats` reports `code_flushes`.

The parallel form keeps the same body and wraps it:
1. Stop the world (§3.4). The hook is the `OutOfSpace` arm in the compile path, which then
   holds the translation lock.
2. Run the flush body above, then reset every runner's L1 and indirect table. Scrubbing host
   return stacks is not needed: paired calls live on the host stack of one `run_block`
   invocation, and every thread is outside generated code at a safe point, so no paired
   frame (and no host return address into the cache) survives into the new generation.
3. Resume. Each thread re-enters through the dispatcher with an empty block map.

A fork child shares the parent's `MAP_SHARED` code memfd, so `reset_for_process` calls
`Cache::renew`, which maps a fresh memfd over the same addresses before the child translates.

`rox_cache::epoch::EpochClock` (the reclamation clock from 01 §3) is the natural tool if we
later want incremental reuse instead of a full flush. It is not needed for M1–M6.

### 3.4 Stop-the-world protocol

Used by:
- cache flush;
- `execve`;
- fork with threads (§6.2);
- core dumps, the gdbstub and `ptrace` reads of other threads;
- `exit_group` when cleanup must run (normally it does not: §6.3).

`world_gen: AtomicU64` plus one `ThreadRecord::state` word per thread, with the values
`InCode | InDispatcher | Blocked | Parked`.

1. The initiator takes the process lock and the translation lock, bumps `world_gen`, sets every
   other thread's `interrupt` byte, and sends each the kick signal. The signal interrupts a
   host-blocking syscall (§5.3).
2. Each thread reaches a safe point. A safe point is a dispatcher iteration boundary, or the
   entry or exit of a blocking wait. There the thread publishes its `CpuState` into `parked`,
   sets `Parked` and waits on a per-thread futex word.
   - A thread in `Blocked` (inside a lock-free host wait) counts as parked: it holds no lock
     and runs no guest code. It re-checks `world_gen` before it touches any shared state when
     it wakes.
3. The initiator waits until every thread is `Parked` or `Blocked`, does its work, bumps
   `world_gen` again and wakes the parked threads.

The system-mode backend (`ThreadedJit::invalidate_all`: take every gate, bump the generation,
flush) is the same idea with mutexes as gates. We use flags plus a futex because user-mode
threads also block in host syscalls for unbounded time, and a mutex gate cannot express "this
thread is blocked in `read` and holds nothing".

### 3.5 The interrupt poll

- **Today's spike (`T1Config::poll_interrupt`).** Each body entry gets
  `cmp byte [rdi + 13784], 0; jne exit_at_entry`, reusing the `count_retired` over-limit exit:
  the block leaves at its own PC with nothing executed.
- **Target.** Poll only where a cycle can close:
  - before a direct exit whose target is ≤ the exit's PC (back edges, including backward `BL`);
  - on the hit path of the indirect probe;
  - on the paired-`RET` path;
  - **inside** self-loop back edges, which keeps loop-local homes.

  Every guest cycle passes through one of these, because a path that only takes forward direct
  edges increases the PC strictly. §10 shows why: polling every body entry costs 0–14%, and
  turning off loop-local homes (which both today's `count_retired` and the naive poll do) is
  the 36–50% hit on bzip2.
- T2 regions emit the same poll at their loop heads, and are on in parallel mode since M6
  (§17).

## 4. Atomics and memory ordering

### 4.1 Exclusives (LDXR/STXR) on x86

- LDXR / LDAXR record `(addr, size, value)` in the thread's own `CpuState`, as today.
- STXR / STLXR become
  `if valid && addr == rec.addr && size == rec.size { lock cmpxchg [addr], new (expected = rec.value) }`,
  then status = (ZF ? 0 : 1) and clear the monitor.
- LDXP/STXP with size 8 use `lock cmpxchg16b` behind a 16-byte alignment check, which raises
  `SIGBUS` otherwise. Size 4 pairs are one `cmpxchg8b`-sized `lock cmpxchg` on the combined
  value.
- Signal delivery, `CLREX` and every syscall clear the monitor, as they should. An exception
  return clears the local monitor on Arm.

**ABA.** STXR succeeds when the word went A → B → A between the LDXR and the STXR, where
hardware would fail. Compiler-generated LL/SC loops (CAS loops, atomic add) cannot observe the
difference, and outline atomics use LSE once LSE is advertised. This is QEMU linux-user's
choice too. Hand-written lock-free stacks that rely on LL/SC to defeat ABA are the known gap;
`ROX_STRICT_EXCLUSIVE=1` routes exclusives and atomics through a reservation-granule monitor
in T0 (§25).

**Why not reuse `rox_system::exclusive::GlobalMonitor`.** Its STXR fails when the page's write
generation moved, and every plain store bumps that generation because system-mode stores go
through `SharedRam`. User-mode plain stores are raw host `mov`s that no software sees, so a
generation monitor would miss a sibling's plain store: STXR could succeed over a racing store,
which is worse than ABA. `cmpxchg` against the recorded value is the user-mode-correct form.

### 4.2 LSE and barriers: native templates (M1)

Native templates are needed in parallel mode for correctness and wanted in solo mode for speed.
Every LSE atomic and every `DMB` currently exits to the dispatcher for one T0 step.

| Guest | Host template | Notes |
|---|---|---|
| `CAS*` (1/2/4/8) | `lock cmpxchg` | Xs ↔ RAX semantics match |
| `CASP` (8+8) | `lock cmpxchg16b` | 16-byte alignment check → SIGBUS |
| `LDADD`, `STADD` | `lock xadd` / `lock add` | |
| `SWP` | `xchg` | |
| `LDCLR`/`LDSET`/`LDEOR` with Rt=ZR | `lock and(not)/or/xor` | |
| `LDCLR`/`LDSET`/`LDEOR` returning the old value, `LD[SU]MAX/MIN` | `cmpxchg` loop | |
| `LDAR`, `LDAPR` | plain load | TSO loads are acquire |
| `STLR` | `xchg` (P1), lazy release barrier (P3, 05 §4; done, §25) | **needs the decoder to keep the ordering bit** |
| `DMB ISH/SY`, `DSB` | `lock or dword [rsp-8], 0` | M1 |
| `DMB ISHLD/ISHST`, `ISB` | nothing | |

- Every locked form gets `test addr, size-1; jnz align_fault`. A misaligned `lock` is a split
  lock: thousands of cycles, and a throttled or killed thread on hosts with
  `split_lock_mitigate`.
- **STLR then LDAR.** RCsc forbids reordering a release store with a later acquire load. x86
  TSO can reorder a store with a later load, so `STLR` as a plain `mov` is unsound for C++
  `seq_cst` (Dekker, and the waiter-flag handshakes in futex-based locks).

  Today's decoder maps `LDAR`/`STLR` to `Op::LoadStore`, so the bit is gone before T1 sees the
  instruction. M1 needs WS-D to add `ordered: bool` (or `Op::LoadAcquire` / `Op::StoreRelease`)
  in `rox-a64`. **Cross-workstream dependency.**
- **T0 fallbacks must be atomic too.** In parallel mode the interpreter's `exec_atomic` /
  `exec_exclusive` run through a `Memory` that does plain read-modify-write. M1 adds
  `Memory::atomic_rmw` / `compare_exchange` hooks with a default (today's behaviour) that
  `HostSpace` implements with host atomics. `DMB` in T0 issues `fence(SeqCst)`. The refusal
  path keeps working for any atomic form the templates do not cover (LSE128, unaligned forms
  that must fault).

### 4.3 Solo mode

Locked instructions are correct in solo mode too, and cheaper than a dispatcher exit. M1
therefore enables the templates unconditionally. `STLR → xchg` (about 20 cycles) is the one
mapping that is pure overhead when there is a single thread, so it compiles as a plain `mov`
in solo mode and as `xchg` in parallel mode. It is part of the reconfigure at the mode switch.

## 5. Futexes, blocking and signals

### 5.1 Futex: host futexes on the guest address

guest VA == host VA, so `futex(uaddr, op, ...)` is a host futex on the same word:
- `FUTEX_PRIVATE_FLAG` is valid (one host process);
- `struct timespec` and `futex_waitv` have the same layout on LP64;
- the op numbers are identical;
- PI ops work because the guest tid is the host tid (§1.2).

What this buys:
- requeue, `WAKE_OP`, bitsets, PI and `futex_waitv` come from the kernel, not from the emulated
  waiter table;
- cross-process `MAP_SHARED` futexes start working (today each process emulates its own
  futexes, so a shared futex between a parent and a fork child never wakes);
- no process lock on the futex path.

In parallel mode the syscall is executed **without** the process lock and is interruptible
(§5.3). The emulated waiter table stays for coop mode only.

The robust-list walk and `CLONE_CHILD_CLEARTID` switch to host atomics plus host
`FUTEX_WAKE`.

### 5.2 Other blocking syscalls

Policy: **never hold a lock across a host block.** Most of the work is already done, because
every blocking path in the syscall layer already ends in a record:

| Record (today) | Parallel-mode wait, with no lock held |
|---|---|
| `IoWait` (fd, events, deadline) + `Retry` | `ppoll(fds, deadline, sigmask)`, with the kick signal unblocked only inside the call, then retry the syscall under the lock |
| `SleepWait` | `clock_nanosleep` |
| `WaitChild` | `waitid(P_ALL, WNOWAIT \| WEXITED \| WSTOPPED \| WCONTINUED)` blocking, then re-run `wait4` under the lock |
| `sigsuspend` / `rt_sigtimedwait` / `pause` | per-thread park on a futex word that signal queueing wakes |
| `FutexWait` | host futex (§5.1) |

- `ProcessState::cooperative_io` stays on in parallel mode, so the existing
  "would-block → record → Retry" machinery is reused unchanged. The only new code is the
  waiter.
- Calls with no record yet block the host while holding the lock. Examples: `flock`,
  `fcntl(F_SETLKW)`, `semop`, `msgrcv`, `io_getevents`, a blocking `open` of a FIFO, and
  `connect` on a blocking socket. M4 audits the syscall table (WS-B's coverage table helps) and
  turns each into a lock-free passthrough: copy the arguments in under the lock, release it,
  run the host call through the safe-syscall stub, re-take the lock, then copy out.

### 5.3 Signal delivery and the kick

- **Queueing (under the process lock).** `queue_thread_signal` (tgkill/tkill) and
  `queue_process_signal` choose the target thread as today. Then the sender **kicks** the
  target:
  1. a relaxed store of 1 to its `interrupt` byte;
  2. `tgkill(host_pid, tid, SIG_KICK)` if its state is `Blocked`.
- **Delivery.** The target delivers at its next safe point: the dispatcher boundary, or the
  return from a blocking wait. It clears `interrupt` first, then builds the frame with the
  existing `signal_checkpoint` under the lock.
- **`SIG_KICK`.** A host real-time signal reserved by rox, installed without `SA_RESTART` and
  with an empty handler, so a host-blocked syscall returns `EINTR`. The syscall layer turns
  that into the guest's `EINTR` or a transparent restart, following the guest's `SA_RESTART`
  and the syscall's restart class.

  The guest's own signal 64 (or whichever we reserve) is multiplexed: the handler tells a kick
  (`si_code == SI_TKILL`, `si_pid == getpid()`, kick sequence set) from a forwarded external
  signal.
- **Lost-wakeup race.** Thread T checks "no signal pending" and is about to enter a blocking
  host call when the kick arrives. Without care, T blocks forever. Two mechanisms close it:
  - `ppoll` / `epoll_pwait` / `pselect` / `sigtimedwait`: the kick signal is normally blocked
    on every rox thread and unblocked only atomically by the call's sigmask argument. This
    covers every `IoWait`.
  - Everything else (`futex`, `read` on a blocking fd that is not converted, `waitid`,
    `clock_nanosleep`, `flock`...): a **safe-syscall stub**, the technique in 07 §1 and
    QEMU's `safe_syscall`. A `global_asm!` stub checks the thread's `interrupt` byte, then
    executes `syscall`. If the kick handler finds the interrupted RIP inside
    `[stub_start, syscall_insn)`, it rewrites RIP to the stub's `-EINTR` return. About 40
    lines of asm plus a handler check.
- **Host-originated signals** (`kill` from another process) land on an arbitrary rox host
  thread through the existing forwarding handler. That handler records the signal in
  `FORWARDED` (unchanged) and sets **its own thread's** `interrupt` byte, through a
  thread-local pointer. That thread routes the signal to the right guest thread at its next
  safe point.
- **Synchronous guest faults** (SIGSEGV from generated code, SIGILL, SIGBUS) are raised on the
  faulting thread by the existing fault hook. They are thread-directed by construction.
- **Timers.**
  - `setitimer` / `timer_create` with `SIGEV_SIGNAL` are process-directed: one rox timer thread
    (or a host POSIX timer on `SIG_KICK`) queues the signal and kicks a thread.
  - `SIGEV_THREAD_ID` kicks that tid.
  - Polling timers at every `tick` goes away in parallel mode.
- **Latency target.** Under 50 µs from queueing to handler entry for a compute-bound target
  (01 §6). Go's async preemption (`SIGURG` via tgkill) and JVM safepoints depend on it.

## 6. Kernel-side state: locks and serialization

### 6.1 The process lock

```
Process   = Mutex<Syscalls>            // fd table, signals, VMAs-as-seen-by-syscalls, thread registry
Space     = RwLock<HostSpace>          // VMA table + mapping operations
Translator= Mutex<TranslatorState>     // §2.1
lock order: Process → Translator → Space
```

- **Syscalls** take `Process`. They `switch_to(self)` first: today's per-thread field swap, so
  `ProcessState`'s "current thread" fields become this thread's for the duration. They release
  `Process` before any host block (§5.2).

  This is a big kernel lock. It is deliberately coarse for M4, and correct because the syscall
  layer was written for a single caller. Contention only matters for syscall-heavy, highly
  parallel guests, and the fast paths there are futex (lock-free, §5.1) and `read`/`write` on
  different fds. M7 can split it when a measurement asks for it, for example by moving `read`,
  `write`, `pread` and `pwrite` on plain files to a lock-free path that only resolves the fd
  under a short lock.
- **`mmap`, `munmap`, `mprotect`, `mremap`, `brk`, `madvise(DONTNEED)` and `shmat`/`shmdt`**
  take `Process`, then `Space` for writing. The map change is serialized. Code invalidation
  happens **after** `Space` is released, under `Translator` (§3.2), to respect the lock order.

  A translation that read the old bytes in the gap is removed by the invalidation. A
  translation that read the new bytes is removed too, which costs speed only.
- **T0 fallback steps and helper calls** that touch guest memory take `Space` for reading. The
  reasons: `HostSpace::read`/`write` consult the VMA table for permissions, and a concurrent
  `munmap` must not pull the page out from under a Rust `memcpy`. Translated code takes no
  lock; it faults through the host and the fault hook. A T0 step is about 100 ns, so an
  uncontended `RwLock` read (about 20 ns) is acceptable. M1 removes the hottest T0 steps
  (atomics and barriers) anyway.

  The `Memory` trait takes `&mut self` for writes. `HostSpace` writes go through raw host
  pointers, so M3 adds `&self` access methods (`SharedHostSpace`) used under the read lock.
- **The translator reads guest code** while holding `Translator` and then `Space.read`. That
  is consistent with the lock order.

### 6.2 Fork with threads

`fork` from a multi-threaded host process copies only the calling thread. Any lock another
thread held is copied locked, including rox's locks and the host allocator's (glibc malloc has
fork handlers only through `fork(3)`, not a raw syscall).

The protocol:
1. Stop the world (§3.4).
2. Take `Process` → `Translator` → `Space.write`.
3. `hostproc::fork` via libc `fork(3)`, so glibc's atfork handlers fix the allocator.
4. The parent releases everything and resumes the world.
5. The child:
   - reinitializes the three locks (it is the only thread; it rebuilds fresh ones instead of
     unlocking copied ones);
   - drops the other threads' records;
   - goes back to solo mode, reconfiguring the translator as today's fork child already does.

`vfork` (`CLONE_VM|CLONE_VFORK`) keeps its current emulation: the parent is suspended until
the child execs.

### 6.3 `execve`, `exit`, `exit_group`

- **`execve`:** stop the world, kill the other guest threads (their host threads exit from
  `Parked` without running guest code), then the existing `exec_in_place` runs in solo mode.
  The kernel would destroy the other threads atomically, and from the guest's view this is
  equivalent.
- **`exit_group` / a fatal signal:** the root process today returns an exit code through the
  dispatcher. In parallel mode the exiting thread:
  1. sets a process-wide `exiting` flag;
  2. kicks everyone;
  3. flushes what must be flushed: the AOT dump (only in coop mode, see §1.1), the perf map
     and the stats line;
  4. calls host `exit_group`. That ends every host thread atomically, with no join, just as
     the kernel does to the guest.

  A fatal signal in a fork child keeps `die_by_signal`.
- **`exit` (thread):** §1.2. When the last thread exits, the process exits with that thread's
  status, which is today's `exit_thread` → `Step::Exit` rule.

### 6.4 Robust lists and PI futexes

- **Robust lists:** emulated walk at thread exit (§1.2) with host atomics. `set_robust_list`
  and `get_robust_list` stay emulated per-thread fields.
- **PI futexes:** host passthrough (§5.1). They need the guest tid to be the host tid, which
  §1.2 provides. The emulated PI path (`block_current_pi`, `pi_waiters`) is coop-only.

## 7. T2 / tier-up in a multi-threaded world

- The block-entry profile is a shared counter array; lost increments are tolerated. One
  profile window serves the whole process. The thread whose dispatcher sees
  `entry_profile_expired` runs `finish_tier_window` under `Translator`, and the other threads
  see the region via `code_epoch` (§3.1).
- `promote` displaces blocks (`region.unlinked`), and that is an ordinary invalidation (§3.2).
- Regions need a poll at every loop head and every self back edge (§3.5) before they are
  allowed in parallel mode. Until M6 they were refused; §17 describes what M6 did.
- Dispatch sampling (`Tier::note_dispatch`, `take_dispatch_hot`) is per thread and merged
  under the lock on the sampled path only, once every `DISPATCH_SAMPLE` dispatches.
- A background compile thread (01: "T2 on a background pool") is out of scope. Compiling on the
  thread that hit the window is what happens today; with N threads the others keep running
  during the compile, which is already better than coop.

## 8. Guest-visible CPU count

- **Parallel mode:**
  - `sched_getaffinity` returns the host mask, through the host call (same `cpu_set_t` layout);
  - `/proc/cpuinfo`, `/sys/devices/system/cpu/{online,possible,present}` and `nproc` report
    the host CPUs in that mask;
  - `getcpu` is the host `getcpu`;
  - `--cpus N` caps it.
- **Coop mode:** one CPU, as today. A guest that sizes its pool from `nproc` should not spawn
  10 threads that will be time-sliced on one host thread.
- The persona's `/proc/cpuinfo` text is replicated per CPU (WS-B/WS-C own the generator; this
  is a one-line count change).

## 9. Testing strategy

1. **Unit, in `rox-t1`.**
   - The poll (spike tests, `tests/interrupt_poll.rs`).
   - Per-template T1-vs-T0 differential tests for each atomic and barrier (M1). Run these
     single-threaded: semantics, flags, alignment faults.
   - Concurrent publication: two host threads running one shared translator's blocks while a
     third publishes and invalidates. Assert no wild jumps and eventual consistency.
2. **Litmus (M1/M4).** Small static aarch64 C programs, `-O2`, `-march=armv8.1-a` and
   `-march=armv8-a` (the LL/SC forms), run for N iterations on 2–4 threads:
   - SB (store buffering) with `seq_cst` (STLR/LDAR), which must never show `r0 = r1 = 0`;
   - MP with release/acquire;
   - IRIW (allowed or forbidden per the model, but never a crash);
   - an atomic counter under every LSE op and the LL/SC loop: exact final count.

   Each also runs under qemu-aarch64 for the expected output. The tests are statistical, so
   they bound iterations and time.
3. **pthread stress suite** (`tests/pthreads/`, built with `aarch64-linux-gnu-gcc` glibc and
   musl, differential against qemu):
   - mutex, rwlock, condvar (broadcast and timed), barrier and semaphores;
   - TLS (`__thread` and `pthread_key`) and `pthread_once`;
   - `pthread_cancel` (deferred and async), `pthread_kill` and `sigwait` per thread;
   - robust mutex owner death and PI mutexes;
   - `fork` from a threaded parent, and `execve` from a non-main thread;
   - `exit_group` while threads are blocked in `read` or `futex`;
   - `clone3`.

   Outputs are deterministic by construction: final counters and per-thread checksums, never
   interleavings.
4. **Applications.** `zstd -T4` and `xz -T4` (byte-identical output, wall-time scaling),
   `make -j4` in the rootfs, `sqlite3` with threads, a Go hello world plus a goroutine
   ping-pong (async preemption via SIGURG), and `java -version` (the JVM safepoint protocol
   and many threads).
5. **Race detection.** Build rox with `-Zsanitizer=thread` (nightly, an xtask job) to check the
   Rust side: locks, runner state, the registry. Generated code is invisible to TSAN; the
   litmus tests cover it. A debug knob `ROX_THREADS_SHUFFLE=1` adds random `sched_yield` and
   short sleeps at dispatcher safe points and after lock release, to widen windows in CI.
6. **Determinism.** No deterministic replay in parallel mode. `--threads=coop` remains the
   deterministic, debuggable mode, and a failing parallel test is re-run under coop to separate
   a translation bug from a race. Record/replay is out of scope.
7. **Single-thread regression gate.** `tools/bench/apps.sh` plus `ab.sh` against main on
   zstd, sh, xz and lua at every milestone. Solo mode must stay within noise (±1%).

## 10. Spike: the cost of the interruption check

**Built:**
- `T1Config::poll_interrupt` (rox-t1): a byte compare plus `jne` at every body entry, leaving
  through the existing over-limit exit at the block's own PC.
- `T1Config::bounded_chains()`, which shares the loop-home and region gates with
  `count_retired`.
- `CpuState::interrupt` at offset 13784, in the tail padding, so the size is unchanged.
  `_reserved` (307..312) already holds FPMR. The layout test is updated.
- Measurement knob `ROX_T1_SPIKE_PREEMPT={poll,count,noloop}` in `t1_config` (rox-cli).
- Tests in `crates/rox-t1/tests/interrupt_poll.rs`:
  - a second host thread sets the byte and stops an endless chained self-loop;
  - a pending request exits before the first instruction retires;
  - the poll is architecturally invisible (T1 vs T0 differential).

**Measured:** min of 5 interleaved runs, single-threaded, ms. `count` is today's multi-thread
preemption mode, applied to a single thread.

| app | engine | none | poll | count |
|---|---|---|---|---|
| zstd | t1 | 131 | 131 (100%) | 139 (106%) |
| xz | t1 | 335 | 307 (91%)* | 309 (92%)* |
| lua | t1 | 264 | 278 (105%) | 435 (164%) |
| sqlite | t1 | 246 | 265 (107%) | 364 (147%) |
| sh | t1 | 260 | 295 (113%) | 505 (194%) |
| bzip2 | t1 | 380 | 520 (136%) | 615 (161%) |
| gzip | t1 | 124 | 124 (100%) | 134 (108%) |
| zstd | t2 | 57 | 58 (101%) | 58 (101%) |
| xz | t2 | 258 | 265 (102%) | 275 (106%) |
| lua | t2 | 252 | 270 (107%) | 421 (167%) |
| sqlite | t2 | 254 | 257 (101%) | 348 (137%) |
| sh | t2 | 228 | 310 (135%) | 498 (218%) |
| bzip2 | t2 | 338 | 510 (150%) | 615 (181%) |
| gzip | t2 | 124 | 120 (96%) | 126 (101%) |

\* xz t1 "none" was a noisy run. In t2 the three are ordered as expected.

Attribution (t1, min of 5): `noloop` turns off loop-local homes with no poll.

| app | none | noloop | poll |
|---|---|---|---|
| bzip2 | 372 | 534 (143%) | 523 (140%) |
| sh | 249 | 248 (99%) | 285 (114%) |
| lua | 240 | 240 (100%) | 249 (103%) |
| sqlite | 237 | 234 (98%) | 249 (105%) |

**Conclusions:**
1. Today's `count_retired` preemption costs 6–94% even on one thread. That is the tax every
   multi-threaded guest pays now, before any lock contention. Parallel mode has to drop it.
2. The poll itself costs 0–14%. The worst cases are the interpreter-shaped guests (`sh`,
   `lua`), which enter many small blocks.
3. The big losses in the naive poll come from what it turns off:
   - loop-local homes: bzip2 +40%, all of it attributable to `noloop`;
   - regions: sh under t2 is 135% because regions are refused, against 113% in t1.

   Hence §3.5: poll only at back edges, indirect and paired-return edges, and inside self-loop
   back edges, keeping loop homes and regions. The target is under 2% in parallel mode, and 0%
   in solo mode, which compiles no poll at all.
4. The mechanism works: a sibling host thread's relaxed byte store stops a chained loop with
   no signal, and the exit is at a precise, re-enterable PC.

**Merge recommendation.** The spike is safe to merge:
- it is off by default;
- default codegen is byte-identical (the fingerprint only changes when the knob is set, so
  `CODEGEN_VERSION` is not bumped);
- the `CpuState` change only uses tail padding.

It is the M2 starting point. The `ROX_T1_SPIKE_PREEMPT` env knob is measurement-only and should
be removed or renamed when M2 replaces it with the back-edge placement.

## 11. Performance risks for single-threaded code

| Risk | Mitigation |
|---|---|
| Polls in solo mode | none are compiled; the switch happens at the first `clone` (§1.1) |
| L1 + epoch check in the dispatcher | replaces today's `HashMap` lookup; measure in M3 and keep it only if neutral or better |
| `Arc`/`Mutex` around the translator | only taken on an L1 miss; solo mode could use an uncontended `Mutex` (about 20 ns per miss, and misses are compiles) |
| Atomic templates (M1) | a strict win: they replace dispatcher exits. `STLR` stays `mov` in solo mode |
| `RwLock` around T0 steps | only taken in parallel mode; solo keeps `&mut HostSpace` |
| Fault-table chunking | one extra indirection on a host fault, which is a slow path anyway |
| Code size | none in solo mode |

Every milestone runs the interleaved A/B (`ab.sh 5 zstd,sh,xz,lua t2`) against main. A solo-mode
regression over 1% blocks the merge.

## 12. Implementation plan

Estimates are agent-days of focused work, including tests and the A/B. Each milestone is
mergeable on its own with every gate green (build, clippy, tests, e2e 57/0, apps bench).

| M | Content | Mergeable because | Test | Est. |
|---|---|---|---|---|
| **M1** | Native atomics and barriers: LSE templates; STXR/STXP via `lock cmpxchg`/`cmpxchg16b`; `DMB`/`DSB` fence; `STLR` (`xchg`, gated by a config bit); atomic `Memory` hooks plus host atomics in T0; `DMB` fence in T0. Needs the WS-D decoder bit for LDAR/STLR. | Single-thread semantics are unchanged; it is a speed win (no dispatcher exit per atomic) | T1-vs-T0 diff per op and size, alignment-fault tests, litmus binaries under coop | 1.5 |
| **M2** | Interrupt poll at back edges, indirect and paired-return edges, and inside loop back edges (keeps loop homes). Coop mode's `unchain` uses the poll plus a timer thread that sets the byte every quantum, instead of `count_retired`. | Coop multi-thread runs get faster (they stop paying 6–94%); solo is unchanged | `interrupt_poll.rs` plus coop thread tests, A/B on `zstd -T4` in coop | 1.5 |
| **M3** | Split `T1` into `T1Shared` and `T1Runner`; per-thread indirect table; lock-free fault table; thread-local fault hook; L1 lookup plus `code_epoch`; `SharedHostSpace` `&self` access. Still one host thread. | Pure refactor | all existing tests; new concurrent-publication unit test; solo A/B | 2 |
| **M4** | Parallel runtime behind `--threads=parallel`: host thread per clone, host tids, process/space/translator locks, `switch_to` on lock, lock-free waits for `IoWait`/`SleepWait`/`WaitChild`, host futex passthrough, safe-syscall stub, `SIG_KICK`, signal routing and kicks, CLEARTID and the robust-list walk, thread exit and `exit_group`, `nproc`/affinity | Opt-in flag; coop stays the default | pthread stress suite (mutex, condvar, atomics, TLS, signals, cancel) vs qemu; litmus on 4 threads; `zstd -T4` and `xz -T4` scaling | 3.5 |
| **M5** | Stop-the-world: `execve` with threads, fork with threads (atfork protocol), cache-full flush, core dump and gdbstub reads; audit and convert the remaining blocking syscalls; flip the default to parallel | Feature-complete parallel mode | `make -j4` in the rootfs, fork/exec stress, e2e and apps under parallel, Go hello plus goroutines | 2 |
| **M6** | Regions in parallel mode: polls at region loop heads and self back edges; tier windows across threads | Perf only | region tests with the poll, A/B multi-thread t2 vs t1 | 1 |
| **M7** | Hardening: TSAN job, `ROX_THREADS_SHUFFLE`, Java startup, lazy STLR barrier (05 §4) with litmus validation, optional lock split for `read`/`write`, optional strict-exclusive mode | Each item separately | as listed | 2 |

**Total: about 13.5 agent-days.**

- **Critical path:** M1 → M3 → M4 → M5, about 9 days.
- **Parallelism:** M2 runs alongside M3 (different files: the compiler's exit emission against
  the T1 struct split). M6 and M7 overlap after M4.
- **Calendar:** with two or three agents, about 6–7 calendar days.

## 13. Open questions and risks

1. **Lock contention on `Process`.** A syscall-heavy, highly parallel guest (`make -j`, a
   multi-threaded server) serializes on it. Mitigation: futex is already lock-free; measure in
   M5 and split hot calls in M7.
2. **The safe-syscall stub** is the subtlest piece (asm plus signal-handler RIP rewrite). QEMU
   has had bugs here for years. It gets its own test that hammers kicks against `futex_wait`
   and `read` in a loop.
3. **Reserved host signal.** Guests that use the same real-time signal for cross-process
   communication need the multiplexing in §5.3, which is untested so far.
4. **Go** uses `SIGURG` preemption, `rt_sigreturn` from arbitrary contexts, and signal stacks
   per M (`sigaltstack` per thread). The per-thread fields exist; Go is the stress test for
   §5.3's latency.
5. **The JVM** has 20+ threads, a `SIGSEGV`-based safepoint poll page, and its own JIT
   (SMC + `IC IVAU` from many threads). Its polling page faults must reach the guest handler
   on the right thread. That works because faults are synchronous and per-thread, but it has
   never been exercised.
6. **Cache size.** Now 512 MiB of reserved virtual space with a full flush when it fills
   (§3.3). The flush must become a real stop-the-world before M5.
7. **`rseq`** stays `ENOSYS` (07 §2). glibc falls back.

## 14. Design review (Fable) and resolutions

A Fable review of the draft above found the problems below. Each resolution **overrides** the
section it names. Implementers should read this section first.

### Blockers (resolved in the design)

1. **Entry-profile shutdown rewrites live code.** `T1::end_entry_profile` NOPs out every
   block's counter region with a plain `cache.write`. A sibling thread could execute torn bytes.

   **Rule:** the only cross-thread code mutation is `patch_u32` on an aligned `jmp rel32`
   displacement. In parallel mode, ending a window leaves the counters running (budget
   `i64::MAX`), or patches one aligned 2-byte `jmp short` atomically. The hot blocks are
   retranslated anyway (§7).
2. **Store-buffering lost wakeup in the kick (§5.3).** The target stores `state=Blocked` and
   then loads `interrupt`; the sender stores `interrupt` and then loads `state`. Under TSO both
   can read the old values.

   **Resolution:**
   - Both sides use SeqCst (`xchg`) for those stores.
   - Adopt QEMU's model: `SIG_KICK` is always unblocked, and **every** potentially blocking host
     call goes through the safe-syscall stub. This drops the "ppoll sigmask" trick.
   - The kick handler and the host-signal forwarding handler both do the stub RIP rewrite.
   - A kick that carries no guest signal always restarts transparently, with relative timeouts
     recomputed.
3. **Stop-the-world deadlock (§3.4).** An initiator that holds `Process` and `Translator` while
   waiting would wait forever on a thread queued on those locks.

   **Resolution:**
   - Initiators arbitrate with a CAS on `world_gen` **before** taking any lock.
   - Every lock acquisition on the parallel path is a safe point: try-lock, else check
     `world_gen` and park.
   - The initiator takes the locks only after every thread is `Parked` or `Blocked`.
   - Cache-full is detected under `Translator`. It drops the lock and requests a
     stop-the-world from the dispatcher.
   - The STW core moves **before** M4, as its own milestone (see below).
4. **A timer thread in coop mode (old M2)** breaks `hostproc::fork`, which needs one host
   thread, and makes coop nondeterministic.

   **Resolution:** coop keeps `count_retired` for deterministic runs. Otherwise the poll byte is
   set by a host timer *signal* (`timer_create` with `SIGEV_THREAD_ID` on the dispatcher
   thread), never by a helper thread. Any rox helper thread in parallel mode is covered by the
   fork protocol and recreated in the child.
5. **`HostSpace::unmap` leaves a host-visible hole.** It calls `munmap` and then
   `mmap(PROT_NONE)`, and with several host threads a glibc arena or a thread stack can land
   in between.

   **Resolution (M3):**
   - unmap is a single `mmap(MAP_FIXED, PROT_NONE)`;
   - audit `mremap`, `brk` and `share_fork_ranges` for the same multi-step pattern;
   - the fault hook gets a "recheck the VMA under `Space`, retry" path, because translated code
     takes no lock and can observe a transient state.

### Major (resolved)

- **Indirect tables (§2.4).** No cross-thread table writes. The owner could re-publish a handle
  it fetched before the clear and leave a permanent stale entry. Instead:
  - each runner drains a pending-invalidation list, or simply flushes its whole table, when it
    sees a new `code_epoch` at its dispatcher;
  - publishing re-checks the epoch afterwards (SeqCst) and undoes the entry if it moved.
- **Poll placement (§3.5).** The rule is "**every** edge to a guest PC ≤ the source PC polls".
  That includes `free_edge` conditional arms inside superblocks, region-trace internal
  branches and loop-form internal jumps.
  - A poll inside a flag-carrying loop must save EFLAGS: use `lahf`/`seto`, or put the poll
    where flags are dead.
  - The poll's exit spills the loop-local homes.
  - **Prototype this before scoping M2.** It is the piece that recovers bzip2's 40%, and it is
    unmeasured.
- **Lookup vs compile (§2.1).** The shared `pc → block` map gets a read path that is separate
  from the compile mutex (an `RwLock`, or an append-only open-addressing table), so cold
  threads do not queue behind compiles.
- **Robust lists (§1.2/§6.4), reversed.** Guest threads also die through `exit_group`, fatal
  signals and SIGKILL, and process-shared robust mutexes must still see `OWNER_DIED`.

  **Resolution:** each guest host thread registers the **guest's** head with a raw host
  `set_robust_list`. The layout is the same and the tid matches. Rust std does not use robust
  pthread mutexes, so taking glibc's slot is acceptable. Verify this in M4 with an owner-death
  test across fork.
- **execve or `pthread_exit` from a non-main thread (§6.3).** With host tids the survivor would
  have `gettid() != getpid()`.

  **Resolution:**
  - exec is handed to the leader host thread, and the caller's host thread exits;
  - `Blocked` threads are kicked and joined before the address space is replaced, so a late
    host `read` cannot write into the new image;
  - a guest main thread that calls `pthread_exit` parks its host thread instead of returning.
- **vfork/posix_spawn under threads (§6.2).** vfork is a copying host fork, so it uses the full
  stop-the-world fork protocol. Only the calling thread stays suspended, as a `Blocked` wait.
- **Shared memory in solo mode (§4.3).** Plain `mov` for STLR is unsound when a writable
  `MAP_SHARED` region is shared with another process. STLR compiles as `xchg` whenever such a
  mapping exists, as well as in parallel mode. STXR's `lock cmpxchg` is unconditional, in solo
  mode too.
- **Milestones (§12)**: revised below.

### Minor (accepted)

- **Kick pointer lifetime.** Kick only under `Process`, and unregister before the owner's
  `CpuState` box is freed.
- **Host-originated signals.** These can land on an exiting thread. Use a global pending flag
  that every dispatcher checks, so the delivery survives.
- **Fault-site table.** `lock cmpxchg` faults on a read-only page even when the compare fails,
  so the table covers every locked template.
- **Non-temporal stores.** A `movnt` (DC ZVA, STNP fast paths) needs an `sfence` for
  `DMB ISHST`/`ISH`.
- **`exit_group`.** Park the other threads before flushing stats or the perf map, to avoid the
  stdout lock.
- **`MAP_SHARED` futexes.** They work across processes only when both map the same host object,
  which holds after `share_fork_ranges`.
- **Missing topics, added to M4/M5 scope:**
  - per-thread CPU-time clocks and `ITIMER_PROF` (Go profiling);
  - the cost of the solo → parallel retranslation;
  - cache-full behaviour before M5: abort with a clear message;
  - async-signal-safety: the fault hook never takes `Space`, and a fault taken while holding
    `Space.read` (a T0 step) is a Rust-side error path, not the hook.

### Spike conclusions, corrected

- The back-edge placement was **not** measured, and `sh`/`lua` are dominated by indirect
  branches and returns, which still poll. "Under 2%" is a target, not a result.
- The two tables' baselines differ by up to 10% between sessions. Deltas of 3–7% are within
  noise; the robust findings are:
  - `count_retired` is very expensive: +37–118% on lua, sqlite, sh and bzip2, in both t1 and
    t2;
  - turning off loop-local homes explains bzip2's loss.
- The sh t2 figure (135%) is consistent with "regions refused" but was not isolated. A
  `noregion` knob is needed.
- Next step for whoever picks up M2: implement the target placement in the spike, add
  `noregion`, and run 10 or more interleaved runs.

### Revised milestone plan (replaces §12's table)

| M | Content | Est. |
|---|---|---|
| M1 | Native atomics and barriers (as in §12), plus a **host-thread hammer harness** in `rox-t1` (2–4 threads × each template, exact counts). Needs the WS-D LDAR/STLR decoder bit. | 2 |
| M2a | Prototype and measure the target poll placement, including flag-carrying loops; a `noregion` knob | 1 |
| M3 | `T1Shared`/`T1Runner` split; runner-owned indirect tables with epoch flush; lock-free fault table; a lookup map separate from the compile lock; `SharedHostSpace`; single-mmap unmap; fault-hook VMA recheck. Serialized with M2a, since both touch `compiler.rs` | 2.5 |
| M2b | Production poll; coop preemption via a per-thread timer signal (deterministic runs keep `count_retired`) | 1 |
| M4a | The STW core: `world_gen` CAS arbitration, lock-acquire safe points, the parking protocol, and tests | 1 |
| M4b | Parallel runtime for compute guests: host thread per clone, host tids, the locks, futex passthrough, host robust list, CLEARTID, thread exit and `exit_group`, `nproc` | 2 |
| M4c | Blocking: safe-syscall stub everywhere, `SIG_KICK` with SeqCst handshake, lock-free waits, transparent restarts | 2 |
| M4d | Signals and timers: routing, host-originated signals, `SIGEV_THREAD_ID`, CPU-time clocks | 1.5 |
| M5 | fork/vfork/posix_spawn with threads, execve via the leader, cache-full flush, coredump and gdbstub | 2 |
| M6 | Regions in parallel mode (polls on every backward region edge) | 1 |
| M7 | Soak (stress suite, Go, Java, `make -j`), then **flip the default** in its own change | 1.5 |
| M8 | Hardening: TSAN, shuffle, lazy STLR, lock split, strict exclusives | 2 |

**Total: about 19.5 agent-days.**
- **Critical path:** M1 → M3 → M4a → M4b → M4c → M5 → M7, about 13 days.
- **Overlap:** M2a/M2b, M4d, M6 and M8 can run alongside it.
- **Calendar:** about 8–9 calendar days with two or three agents.

## 15. Wave 2 status: M1 and M2a (2026-11-26)

### M1: native atomics and barriers (done, on by default)

- **T1 templates** (`T1Config::native_atomics`, kill switch): STXR/STLXR as `lock cmpxchg`
  against the monitor's recorded value; LDXP/STXP (32-bit pair = one 8-byte `cmpxchg`,
  64-bit pair = `lock cmpxchg16b`, the second word in the new `CpuState::exclusive_value_hi`
  tail field); CAS; CASP (8-byte `cmpxchg` / `cmpxchg16b`); LDADD = `lock xadd`; SWP = `xchg`;
  ST{ADD,CLR,SET,EOR} = `lock add/and/or/xor`; the other value-returning forms a `lock cmpxchg`
  loop; `DMB`/`DSB` full forms = `lock or dword [rsp], 0` (LD/ST forms emit nothing); `CLREX`.
  Misaligned addresses go to T0 (alignment fault). The 16-byte forms borrow `rbx` around
  `cmpxchg16b`, so they take the precise fault on a `lock or byte [addr], 0` probe first.
- **STLR**: `T1Config::store_release_xchg` (off; the parallel runtime turns it on) compiles a
  store-release as `xchg`, using `Inst::mem_order()`.
- **T0**: `Memory::compare_exchange`, `compare_exchange_u128` and `barrier` (defaults keep the
  single-thread behaviour); `HostSpace` implements them with host atomics
  (`rox_mem::atomic`). Exclusives, LSE, CASP and LSE128 in T0 all go through them; full `DMB`
  issues `fence(SeqCst)`. The pair monitor now records the real bytes, not a hash.
- **Decoder**: CASP decodes (it was unallocated), and LDEOR/LDSET had their opcodes swapped
  (`opc 010` is EOR) in every tier; both fixed.
- **Regions** still refuse atomics (unchanged): such loops stay in T1 templates.
- **Tests**: `rox-t1/tests/atomics.rs` (T1 vs T0 for every op, size and ordering, flags
  preserved, alignment hand-off), `rox-t1/tests/atomics_hammer.rs` (4 host threads × LDADD,
  STADD, LDADDH, CAS loop, LL/SC single and pair, CASP 32/64, SWP spinlock + STLR; T1-only and
  mixed T0/T1; exact counts; the old plain STXR loses ~70% of the updates there),
  `rox-cli/tests/threads.rs` `atomics_match_t0_with_llsc_and_lse` (C11 atomics, armv8-a and
  armv8.1-a).
- **Single-thread cost**: neutral (interleaved min-of-7, t1/t2: within ±2% on zstd, sh, xz,
  lua, sqlite, bzip2).

### M2a: poll placement prototype (`T1Config::poll_backedges`, off)

Polls: before every direct exit whose target is at or below its branch (including side
exits and backward paired/region calls), at every loop head inside a block or region (a label
a branch reaches backwards; `movzx ecx; jrcxz` when the flags are live in EFLAGS, otherwise
`cmp; jne`), on every indirect exit and region guard with a backward prediction. Paired
returns do not poll (a return lands on its call site's `pc + 4`, a forward step). Loop homes
and regions stay on. Knobs: `ROX_T1_SPIKE_PREEMPT=backedge`, `ROX_T1_POLL_MASK` (attribution
only), `ROX_T2_REGION_LIMIT=0` (no regions).

Measured on a loaded host (load ~15 on 10 cores), interleaved min-of-7 of `perf stat
task-clock`; the noise floor is about ±4% (an A/A run reads -1.2%, gzip reads -6%):

| app | t1 | t2 |
|---|---|---|
| sh (15 runs) | +7.4% | +11.2% |
| lua | +7.1% | +1.8% |
| sqlite | +1.4% | +5.1% |
| zstd | +0.7% | -3.9% |
| xz | +2.3% | -1.8% |
| bzip2 | +11.4% | +2.5% |
| gzip | -6.5% | -5.7% |

Attribution on sh (min-of-7): backward exits alone +8%, loop heads alone +4–5%, indirect
exits alone +3–6%; the effects overlap rather than add. `noregion` (t2, regions off) costs
sh +11.6% and bzip2 +10%, so keeping regions in parallel mode is worth what the polls cost.

**Verdict:** not free (sh, lua t1 and bzip2 t1 are well over the 2% target), so it stays off.
Next steps for M2b: an exit-site poll is a `cmp [rdi+13784]` with a disp32 plus a `jne`
(13 bytes) on every backward chain site; candidates are a poll only at loop heads of
chained cycles (a block entered by a backward edge polls once at its body entry instead of at
every backward exit), sharing the jrcxz form's taken branch, and measuring on a quiet host.

## 16. Wave 3 status: M2b, M3 and the M4a core (2026-11-26)

### M2b: cheaper polls (`T1Config::poll_entry`, `T1Config::poll_indirect_base`, both off)

Two refinements of the M2a placement, each a separate switch on top of `poll_backedges`:

- **Poll entries** (`poll_entry`). Every chainable block gets a 13-byte poll entry right
  before its body entry (`cmp byte [rdi+interrupt], 0; jne <exit at the block's own PC>`),
  which the root prologue falls through. A chain site or paired call whose target is at or
  below its branch links to the target's poll entry, a forward one to the body entry. The
  `ChainMap` records each block's poll entry next to its body entry, and a site's poll flag
  travels with its key (bit 63 in the map, bit 31 of `ChainPatch::offset` in an image). Loop
  heads inside a block or region and region-internal back edges still poll in place.
- **Table-base indirect poll** (`poll_indirect_base`). Indirect exits do not poll at all: the
  probe loads the table base from the new `CpuState::indirect_base` (offset 13864, tail
  padding, size unchanged) instead of the call frame, and `rox_t1::kick` stores the interrupt
  byte and then swaps that base for an always-miss table (`.bss`, zero tags), so the next
  probe leaves for the dispatcher. Every `run_block*` re-arms the real table unless a request
  is pending (`arm_indirect_base`: SeqCst store, then re-check the byte, so a kick that races
  with the re-arm is never lost). The hit path costs nothing.

Knobs: `ROX_T1_SPIKE_PREEMPT=entry` (both), `=indirect` (M2a exit-site polls plus the table
base), `ROX_T1_POLL_MASK` still attributes. `ROX_T1_LAYOUT_PAD=N` (measurement only) shifts
every block body by N bytes of nop to sample other code layouts.

Measured: interleaved min-of-9 of user+sys CPU time (`wait4` rusage; perf counters are not
available on this host), single thread, load 4–5 from other sessions; the A/A column read
-1.3% to +2.1%. `entry` is both switches, `indirect` is M2a plus the table base.

| app | M2a t1 | M2a t2 | entry t1 | entry t2 | indirect t1 | indirect t2 |
|---|---|---|---|---|---|---|
| sh | +7.8% | +8.9% | +7.3% | +10.7% | +5.7% | +8.0% |
| lua | +2.8% | +3.1% | -1.2% | +2.0% | +0.4% | +2.4% |
| bzip2 | +3.1% | +2.1% | +4.7% | +2.4% | +2.8% | +2.7% |
| sqlite | +3.4% | +2.0% | +2.1% | +2.0% | +1.3% | +2.4% |
| xz | +0.4% | +3.4% | +1.7% | +2.5% | +0.8% | +0.8% |
| zstd | 0.0% | 0.0% | 0.0% | +2.0% | 0.0% | +2.0% |
| gzip | 0.0% | -0.8% | +1.7% | +0.8% | +0.9% | -0.8% |

Findings:
- Outside `sh` the `indirect` form is at or near the 2% target (bzip2 and lua/sqlite t2 at
  +2.4–2.8%, the rest below); M2a is about 1 point worse.
- `sh` stays at +6–11% in every form. It is code-size bound: 8 bytes of nop per block cost it
  +2.4%, 64 bytes +7.9%, 250 bytes +16% (`ROX_T1_LAYOUT_PAD`, the nops are only executed on a
  root entry), while bzip2 does not move. The poll entry's 13 bytes per block, or M2a's 13
  bytes per backward site, cost it about as much as the polls themselves (`ROX_T1_POLL_MASK=0`
  with entries on: +3.5% t1, +6% t2, with no poll ever linked).
- An out-of-line poll thunk at the end of each block (no bytes in the hot path, backward edges
  enter `cmp; jne; jmp body`) was tried and is much worse: +22% on sh, +10% on lua t1. Two
  taken jumps per backward edge cost more than the poll.
- The table-base indirect poll is the one clear win (the `indirect` column beats M2a almost
  everywhere), and it is free on the hit path by construction. The poll entries do not pay
  for their bytes.

Verdict: not free, so all of it stays off by default; solo mode compiles no poll at all
(§1.1). The parallel runtime should use `poll_backedges + poll_indirect_base` (the `indirect`
column) and accept roughly +6% on interpreter-shaped guests while more than one thread runs.
Remaining ideas, none cheap: a 10-byte poll (`cmp byte [rdi+disp8]` needs the byte within 128
bytes of `CpuState`'s base), or a page-protection poll (one load, the kicker `mprotect`s a
per-thread page, the fault hook maps the faulting site to its exit).

The coop-mode half of the old M2b (a per-thread timer signal instead of `count_retired`) is not
done: it lives in the scheduler, and with the numbers above it would trade a 6–94% tax for a
0–9% one, which is still worth doing.

### M3: `T1` split into a shared translator and per-thread runners (done, no behaviour change)

- `rox_t1::T1Runner` (new `runner.rs`) holds what a running thread mutates: its shadow-map
  indirect table and probe counters, the active call frame for the fault hook, and the
  translator epoch it last synchronised with. `CpuState` was already the dispatcher's, the
  paired-call stack and helper context already live in the per-invocation `CallFrame`, and the
  value cache is translation-time state with no run-time part.
- `T1` keeps the shared part (cache metadata, chain map, decode cache, pool, regions) plus a
  **primary runner** that every existing entry point uses and that translation keeps current
  directly, so the single-threaded paths are unchanged.
- New API: `T1::new_runner`, `run_block_on`, `run_block_limited_on`, `sync_runner` (flushes a
  runner's whole table when `code_epoch` moved, i.e. blocks were dropped), `refill_runner` (the
  owner enters a published block into its own table after a miss), `fault_resume_on`,
  `code_epoch`. No thread writes another thread's table (§14).
- Tests: `rox-t1/tests/runner.rs` (a second runner fills its own table and matches the
  primary; an invalidation flushes other runners at their next sync; two host threads run
  shared blocks with their own runners and exact results).
- Single thread: default codegen is unchanged (lua's t1 code bytes are identical, 309518, and
  the fingerprint only moves when a new knob is set, so `CODEGEN_VERSION` stays). Interleaved
  `ab.sh 5` against main, t2 ms: zstd 53/54, sh 229/230, xz 247/249, lua 254/254.
- Not in this step (left for M4b, where the locks exist): the `Mutex` around the translator,
  the lookup map separate from the compile lock, the thread-local fault-hook pointer in the CLI,
  the L1 lookup, `SharedHostSpace`, single-mmap unmap and the fault-hook VMA recheck.

### M4a: the stop-the-world core (`rox-cli/src/world.rs`, not wired yet)

`World` / `Member` / `StopGuard`: generation CAS arbitration before any lock, kicks through
`rox_t1::kick` with a re-kick backstop, parking at dispatcher safe points, lock acquisition as
a safe point (`World::lock`: try-lock, else park for any stop), `Blocked` members counted as
parked and re-checking the generation (SeqCst Dekker pair) on the way out, and new members
starting `Blocked`. Unit tests: a stop parks every running member and no work happens while
it holds; concurrent initiators take turns without overlap; blocked members park on return;
lock attempts are safe points; leaving members are not waited for. The `SIG_KICK` for members
blocked in the kernel is M4c.

### Remaining milestones (updated estimates, agent-days)

| M | Content | Est. |
|---|---|---|
| M4b | Parallel runtime for compute guests behind `--threads=parallel`: host thread per clone, host tids, translator/process/space locks, runners per thread with a thread-local fault hook, futex passthrough, robust list, CLEARTID, exit and `exit_group`, `nproc`; wire `World` | 2.5 |
| M4c | Safe-syscall stub, `SIG_KICK` with the SeqCst handshake, lock-free waits, restarts | 2 |
| M4d | Signals and timers | 1.5 |
| M5 | fork/vfork/execve with threads, cache-full flush via `World::stop`, core dump, gdbstub | 2 |
| M2c | Coop preemption via a per-thread timer signal and the polls (scheduler owner) | 1 |
| M6 | Regions in parallel mode | 1 |
| M7 | Soak and flip the default | 1.5 |
| M8 | Hardening | 2 |

About 13.5 agent-days left; critical path M4b → M4c → M5 → M7, about 8 days.

## 17. Wave 6 status: M4c and most of M4d (2026-11-27)

M4b (wave 5) put every guest thread on its own host thread behind `--threads=parallel`
(`rox-cli/src/parallel.rs`), with futex waits cut into 4 ms slices and every other wait in a
`ppoll` on a per-thread eventfd. This wave replaces both with the §14 design.

### M4c: the safe-syscall stub and the kick signal (done)

- **Stub** (`rox_linux_user::hostproc::safe_syscall`, `global_asm!`): `cmp byte [flag], 0;
  jne eintr; <load registers>; syscall; ret`. Nothing is pushed. A handler that finds the
  interrupted RIP in `[start, after the syscall instruction)` moves it to the `-EINTR` return
  (`safe_syscall_rewind`). That range also covers a call the kernel is about to restart for a
  guest handler with `SA_RESTART`: the kernel backs RIP up to the `syscall` instruction before
  it runs the handler. A call that completed keeps its result.
- **`SIG_KICK`** is host signal 64, installed without `SA_RESTART` when a process enters the
  parallel runtime, and never blocked. Its handler only does the rewind. The
  forwarding handler for guest-caught host signals (`hostproc::forward`) does the same rewind
  after it recorded the signal. Guest signals between threads of one process never reach the
  host, so the guest keeps its own signal 64; one sent by another process arrives on the same
  host number and is told apart by its sender (`si_code`/`si_pid`) and forwarded.
- **The flag is the thread's interrupt byte** (`CpuState::interrupt`), the one generated code
  polls. So a kick is one thing everywhere: `rox_t1::kick` (SeqCst store of the byte and the
  indirect-table swap), then, if the target's `Peer::waiting` is non-zero, `tgkill(SIG_KICK)`.
  The target stores `waiting` (SeqCst), clears the byte, re-reads every condition a kick
  announces (signal attention, forwarded host signals, timer expiry, exit, exec, its record
  under the process lock), and enters the stub, which tests the byte again. Every kicker sets
  its condition before it kicks. Either the kicker sees `waiting` and the signal ends the
  call, or the target sees the condition or the byte: the store-buffering lost wakeup of §5.3
  cannot happen. The per-thread eventfd is gone.
- **Futexes** are host futexes with the guest's own timeout, no slices. A relative
  `FUTEX_WAIT` is converted once to an absolute monotonic `FUTEX_WAIT_BITSET`, and
  `FUTEX_LOCK_PI`/`futex_waitv` timeouts are absolute already, so a wait that a kick ends
  without a signal for its thread goes back to sleep against the same deadline (transparent
  restart). With a signal: `EINTR` for a handler without `SA_RESTART`, and for any handler
  when the wait has a timeout (as the kernel's `ERESTART_RESTARTBLOCK`); otherwise the handler
  runs and the `svc` executes again. `FUTEX_LOCK_PI` is always restarted.
  `FUTEX_WAIT_REQUEUE_PI` is still a plain host call (a restart would have to undo a requeue).
- **Other blocking calls** (read/write/accept/connect/poll/epoll/nanosleep/wait4 and the
  rest) keep the syscall layer's cooperative records: the call records what it waits for and
  the thread sleeps outside the lock in a `ppoll` on the record's host descriptors, now made
  through the stub; then the `svc` runs again. This was kept instead of making each call a
  real blocking host call because the syscall layer runs under the process lock and resolves
  descriptors, emulated objects and guest buffers there; the `ppoll`-then-nonblocking-call
  shape never has a host call writing guest memory outside the lock, and it keeps M4b's
  "`epoll_ctl` wakes a parked `epoll_pwait`" (the emulated epoll set is re-evaluated). What
  M4c changes for them: the thread marks itself waiting before it drops the lock, so a sibling
  that changes a record afterwards always kicks it (M4b could miss that until the slice
  ended), and a signal reaches it at once. The slices stay only as the poll interval for
  events with no kick: child exits (2 ms) and emulated objects (1 ms).
- **`World::stop_evicting`** (`world.rs`): a stop that also has every other thread out of the
  host kernel. Members inside a stub call (`World::enter_call`) get the byte and `SIG_KICK`
  until each has returned and parked in `leave_blocked`. `execve` uses it, so no blocked host
  call still names the old address space; fork and the code-cache flush use the plain stop
  and leave sleepers asleep. Found on the way: a thread that was parked or blocked across a
  sibling's exec went on to use its stale thread record (an index panic in `thread.rs`, also on
  main before this wave); a dead thread now leaves at every lock acquisition.
- **Signal kicks are targeted**: `tkill`/`tgkill` kick only the named thread (M4b kicked all).

### M4d: signals and timers (mostly done)

- **Timers reach compute-bound and sleeping processes.** The earliest guest timer deadline
  (`setitimer(ITIMER_REAL)`, `alarm`, POSIX timers) is mirrored into one host
  `timer_create(CLOCK_MONOTONIC)` timer per process that sends `SIG_KICK`
  (`hostproc::arm_kick_timer`, re-armed under the process lock when the deadline changes).
  The handler sees `SI_TIMER`, sets a due flag and kicks the thread it landed on (rewinding
  the stub if it was blocked); that thread's dispatcher expires the guest timers and kicks
  whoever takes the signal. M4b only looked at timers after a syscall.
- **`SIGEV_THREAD_ID`** timers signal the named thread (`PosixTimer::thread`; both thread
  modes). Before, the signal was process-directed.
- **Routing**: `tgkill`/`pthread_kill` to a specific thread, and a process-directed signal to
  a thread that does not block it, were already what the syscall layer's queues do; with the
  kick they now arrive while the target computes or blocks (tests below).
- **CPU-time clocks**: `CLOCK_THREAD_CPUTIME_ID` is the host thread's, which is the guest
  thread's in parallel mode. The dynamic clock ids of `pthread_getcpuclockid` and
  `clock_getcpuclockid` are passed to the host (guest tids and pids are host tids and pids).
- **Not done:** `ITIMER_PROF`/`ITIMER_VIRTUAL` and timers on CPU-time clocks (still accepted
  and never firing, resp. `ENOTSUP`; Go only uses them under the CPU profiler); a host
  `SIGCHLD` handler (child exits are still found by polling: 2 ms for a thread in `wait4`,
  the next syscall or `ppoll` pass otherwise, so a `SIGCHLD` handler in a process whose
  threads all sit in futex waits is late); a guest `SIG_DFL` signal 64 from another process
  is dropped instead of terminating.

### Tests

`rox-cli/tests/parallel_threads.rs` (t1 and t2, five runs each):
- `a_blocked_thread_takes_a_signal_promptly`: a thread blocked in `read`, a futex wait,
  `nanosleep` and `epoll_wait` runs a handler for `pthread_kill` within 50 ms, with and
  without `SA_RESTART`, and the call ends as on Linux (qemu agrees).
- `a_kicked_timed_wait_keeps_its_deadline`: a 300 ms futex wait and `nanosleep`, kicked
  every 10 ms by a signal the thread blocks, end after 300 ms.
- `signals_and_timers_are_routed_to_the_right_thread`: `setitimer` with every thread
  spinning, `pthread_kill` to a spinning thread, a process-directed `kill` with the main
  thread blocking it, `SIGEV_THREAD_ID` at either thread, the CPU-time clocks.
- `an_exec_ends_blocked_siblings`: `execve` with siblings in a futex wait, a `read`, a
  `nanosleep` and a spin loop.
- `world::tests::an_evicting_stop_ends_a_blocked_host_call`, and
  `clock::tests::dynamic_cpu_clocks_read_the_host_process_and_refuse_descriptors`.

### Numbers

- **Signal latency to a blocked thread** (`kick.c`, `pthread_kill` to handler entry, best of
  three, t2, µs; M4b is main before this wave):

  | blocked in | M4b | M4c |
  |---|---|---|
  | futex wait | 1144–1394 | 49–117 |
  | `read` (pipe) | 106–274 | 47–291 |
  | `nanosleep` | 33–51 | 35–102 |
  | `epoll_wait` | 33–85 | 40–84 |

  The futex figure was the 4 ms slice (best of three hides its mean of 2 ms); the others were
  already an eventfd write away. An idle thread in a futex wait no longer wakes 250 times a
  second.
- **Go**: `go-run` and `go-build-run` on `t2+parallel`, 20 rounds each with the M4c build and
  20 more with the final M4c+M4d build: 80/80 pass, 77–89 s per round on a quiet host with no
  outlier (a stall would show as one).
- **Compat on `t2+parallel`**: java-hello, node-workers-http, node-e, py-threads-asyncio,
  py-multiprocessing, py-http-local, make-j2-multifile, nginx-localhost, redis-roundtrip: 9/9.
- **Tests**: `cargo test --release --workspace` and `ROX_THREADS=parallel cargo test --release
  -p rox-cli` green; e2e 60/0; clippy clean.
- **Single thread (coop/solo) A/B** against main, `ab.sh 5`, t2 ms base/new: zstd 55/54,
  sh 227/228, xz 244/248, lua 257/254 (noise; the solo dispatcher is untouched).

### Remaining milestones

M5 (fork/vfork/exec via the leader with threads, core dump, gdbstub), M6 (regions, in
progress in another view), M7 (soak, flip the default), M8 (hardening), plus the M4d
leftovers above (CPU-time timers and `ITIMER_PROF`, a host `SIGCHLD` handler).

### M6: regions in parallel mode, and the parallel-mode overhead

**Where javac's time went.** `javac Hello.java` (the `java-hello` compat case, JDK 21, 27
guest threads, 126 k blocks translated, 3.9 k `IC IVAU` invalidations, 71 k syscalls of which
62 k are `clock_gettime`) took 51–58 s under `--engine t2 --threads=parallel` against 6–7 s
under qemu on the same host. A `perf record` of the process showed **0.1%** of the samples in
generated code. No stop-the-world took place at all (no fork, no cache flush), and the polls
were not visible. The time was four linear scans, each under the process or translator lock,
plus the way threads waited for those locks:

| Share of samples | What | Fix |
|---|---|---|
| ~35% (25 s of system time) | `World::lock` spun on `sched_yield` while another thread held the process or translator lock | sleep on the lock as a `Blocked` member; a sleeper that gets the lock after a stop began gives it back and parks; the initiator never parks for its own stop |
| ~22% | `CodeGuard::sync` after every `mprotect`/fixed `mmap` (1.3 k of them) walked all 126 k blocks | `sync_range`: only the blocks in the range the call named (`T1::guest_blocks_near`) |
| ~22% | `T1::drop_blocks` found the callers that embed a dropped block (paired calls) by a pass over every block, per invalidation, to a fixed point | a `(callee, caller)` index and a work list |
| ~10%, then 70% once the above were gone | `CodeGuard::changed` compared every watched word after each T0 step that "may store": HotSpot issues a `DC CVAU` next to every `IC IVAU`, 65 k T0 steps | data-cache clean/invalidate ops store nothing (`smc::is_cache_clean`); the per-syscall check knows the written range for the common calls (`syscall_writes`: read, pread, stat, mmap, munmap, ...) and region watches no longer force a full scan (`CodeGuard::scattered` is a set, not a flag) |

Result, same host, interleaved (seconds, wall):

| `javac Hello.java` | before | after |
|---|---|---|
| rox t2 `--threads=parallel` | 51–59 | **2.9–4.1** |
| qemu-aarch64 | 6.0–8.3 | 6.0–8.3 |
| rox t2 coop (default) | 92 | 74 |

After the fixes 51% of the samples are generated code and most of the rest is translation
(126 k blocks, 1.4–1.6 s). The coop figure is not part of this milestone: its remaining cost
is the full watched-word comparison after every syscall of a multi-threaded guest and after
every cold (interpreted) block visit; the ranged check is only applied there when the guest
has one thread, because the cooperative scheduler can complete another thread's call inside
this one's.

**The zstd outlier** (single worker, `zstd -16` of 1.8 MB: 49 ms coop, 58 ms parallel). It is
not the retranslation at the switch: zstd creates its I/O threads after about 90 blocks. The
8–10 ms were: every block translated on its first visit where the solo dispatcher interprets
the first three visits (2.6 k blocks against 1.5 k, +10 ms of translation; fixed, the
parallel dispatcher now runs cold visits in T0 too, per thread, unless code is watched);
about 1.5 k extra page faults for per-thread tables (the private block cache is now
allocated untouched and an empty indirect table is no longer cleared); one space read lock
per T0 memory access (now one per step); and what real threads cost: translation that
moves between cores (+2–4 ms for the same blocks), futex hand-offs and TLB shoot-downs.
After the fixes the outlier is only partly gone: 49–50 ms coop, 56–59 ms parallel, 52–55 ms
with `ROX_PARALLEL_REGIONS=0` (the one profile window costs zstd more than its three
regions give back at this size).

**Regions.** The translator already emitted polls at region loop heads and backward region
edges under `poll_backedges` (M2a), so the work was the run time:

- *Profile windows across threads.* `T1::share_entry_profile` (set by the parallel runtime
  after every reconfiguration): the counter table is allocated once and survives windows and
  `T1::reconfigure`, so the base in every thread's `RunParams` never dangles; slots are
  numbered across windows (modulo the table), so a block of an earlier window keeps its own
  counter; `end_entry_profile` rewrites **no** code (§14 blocker 1: the counters of a finished
  window keep counting, the hot blocks are retranslated without one); the budget decrement
  is `lock sub` and the translator's stores to it are atomic. The last point was found by
  the tests: a plain `sub` on one thread could write a spent budget back over the
  translator's reset, after which every profiled block left at its own PC for good (a
  livelock, 2 in 30 runs with `ROX_T2_REARM_ALWAYS=1`).
- *Finishing a window.* A thread whose dispatcher sees the spent budget
  (`RunParams::profile_expired`, one load while a window is open) takes the translator and
  runs `finish_tier_window`; the others find it done. The first window opens when the
  process turns parallel (the solo regions and counters are dropped with the solo code);
  later ones open under the translator lock before a compile, when `Tier::rearm_due` says so.
  Dispatcher-hot sampling (`ROX_T2_DISPATCH_SAMPLE`, off by default) is not wired.
- *Publication.* A region displaces the T1 block at its head; the displaced blocks go
  through `T1::take_dropped`, the lookup mirror's drop log and the epoch, and each thread
  forgets exactly those PCs (`T1Runner::forget`/`adopt`) at its next dispatcher entry. The
  displaced code stays valid; chain sites are re-pointed with aligned `patch_u32` only.
- *Faults in dropped code.* A thread can still be inside a block that was displaced or
  invalidated (it leaves at its next poll), and a guest fault there used to find no
  fault-site metadata, which is a host crash. `T1` now keeps the fault sites of dropped
  blocks until the cache bytes are reused (`dead_faults`), and `fault_resume_on` falls back
  to them.
- *Fork and exec children* stay in the parallel runtime: they now get the parallel
  translator (polls, regions) immediately instead of running poll-less T1 code until their
  next `clone`; an exec restarts the tier's knowledge (`Tier::restart`).
- `ROX_PARALLEL_REGIONS=0` keeps the parallel runtime on plain T1 blocks.

Tests: `rox-cli/tests/parallel_regions.rs` (worker threads call a generated function that
another thread rewrites 200 times, with the function and its callers promoted to regions;
threads spinning in a region stop for forks and take guest faults inside the region; the
process exits under spinning regions; the off switch), each on T1, T2 and T2 with
`ROX_T2_REARM_ALWAYS=1`, six passes, and the T2 runs must have promoted a region;
`rox-t1/tests/entry_profile.rs` (the shared profile keeps its table and never patches code);
`world.rs` (an initiating member takes a lock that sleepers wait for).

Numbers on the rebased tree (M4c included; a shared host, load 3–10, so ±3 ms):

| Workload (t2, ms, min of 5–11 interleaved) | main coop | main parallel | M6 parallel | M6, regions off |
|---|---|---|---|---|
| `zstd -16` (one worker) | 49 | 57 | 58–59 | 52–55 |
| `zstd -16 -T4` | 50 | 57 | 63 | 56 |
| `xz -6 -T4` | 257 | 248–255 | 258–259 | 246–259 |
| `sum.c`, 4 threads x 400 (s) | 1.5 | 0.30 | 0.33 | – |

Single thread, coop (`ab.sh 5`, main/M6 ms): zstd 55/54, sh 233/234, xz 253/257, lua 257/257.
Regions are safe and on, but on these short compressor runs they are neutral to slightly
negative, as they are in solo mode for zstd and xz (the window and the retranslation of its
hot blocks cost about what the few regions return); the javac and zstd gains above come
from the overhead fixes, not from regions. A multi-threaded guest whose time is in
region-shaped loops (sh- or bzip2-like) was not available to measure.

Not done: dispatcher-hot sampling in parallel mode; a background compile thread; the
`fault_resume_on` lookup is still a linear pass over the live blocks (rare, but under the
translator lock); coop javac (above).

## 18. Wave 7 status: M5 (2026-11-27)

M4b/M4c already ran a fork and an exec under a stop of the world. This wave closes what §17
left open around them, adds the missing tests, and does the two M4d leftovers.

### Fork, vfork and posix_spawn from a threaded process (done)

- **Protocol** (`Ctx::syscall` in `rox-cli/src/parallel.rs`): the forking thread wins the
  `world_gen` arbitration before it takes any lock (`World::stop`; sleepers stay asleep, they
  hold nothing), then takes the process lock, and around the host `fork` itself every lock
  that a host thread *without a running guest thread* can hold, because no stop waits for
  those threads: the translator lock (a thread that is starting or ending), the peer registry,
  the world's two locks, and new in this wave the `exit` slot and the exec hand-over slot (a
  thread in `finish`, the leader's host thread waiting for the process's end). The space lock
  is taken for writing, which also waits out any reader. The child inherits each of them held
  by its only thread and releases them like the parent; nothing is left locked by a thread
  that does not exist there. Host allocator and stdio locks are glibc's own business: the
  fork is glibc's `fork()`, whose atfork handling covers them.
- **The child** keeps the forking thread only (`become_only_thread`): the other peers are
  dropped, the world is reset to one member, the thread is the new host process's leader, the
  robust list is registered again (the kernel does not copy it), the exit state, the hand-over
  slot and the host timers' armed deadlines are cleared (the timers are the parent's), and the
  translator is rebuilt under the stop (`reset_for_process`), so no stale code survives: the
  child's code cache is dropped, not shared.
- **vfork / `CLONE_VFORK` / posix_spawn** is the same copying fork. Only the calling thread is
  suspended (it waits for the child's exec or exit as a blocked wait); a second thread that
  vforks meanwhile retries until the first child is released. Measured by the test: two
  computing siblings keep running during a 200 ms vfork child.
- **Coop:** under `--threads=coop` a second thread's `clone(CLONE_VM|CLONE_VFORK)` while
  another thread's vfork child was still pending returned `ENOSYS` (`posix_spawn` from three
  threads at once succeeded 12 times out of 48). Fixed in the follow-up below.

### execve from a thread that is not the leader (done)

Before this wave the new image simply continued on the exec'ing host thread. The syscall
layer reports `gettid() == getpid()` after an exec, but the host tid was the old thread's,
and every place where a tid goes to the host kernel was wrong: a contended PI mutex in the
new image hung (the kernel saw an owner tid that was not the unlocking thread's).

Now, as §14 prescribed, the image moves to the leader's host thread:

- The exec'ing thread stops the world with `stop_evicting`, replaces the image, marks every
  other peer dead (the leader's included) and finishes the syscall. Then it withdraws from
  the registry and the world, leaves its `CpuState` in `Shared::handoff` (`Ctx::hand_over`)
  and its host thread ends.
- The leader's host thread is in one of two places: its guest thread was running or blocked
  and now finds itself dead, or its guest thread had ended earlier (`pthread_exit` in the
  main thread) and it was waiting for the process's end. Both end in `Ctx::wait_as_leader`,
  which takes the state, joins the world as a new member and runs a new dispatcher on it
  (`Ctx::adopt`, `drive`). The leader of a detached process (a fork child that runs on a
  spawned host thread) now also stays when its guest thread ends, for the same reason.
- Robust lists: the survivor, the adopting leader and every thread an exec ended reset their
  host `set_robust_list` registration, so the kernel does not walk an address of the old
  image when those host threads end.

### Code-cache flush (done; one bug fixed)

The flush already went through `World::stop`. Under several threads it failed with "code
cache out of space": the thread that flushed assumed its retry would find an empty cache,
but its siblings had filled it again. Now a thread gives up only when nothing at all was
translated since its own flush (the block cannot fit), and a thread that waited for its turn
to stop does not flush a cache a sibling has just flushed (`jit.flushes` is compared under
the stop).

### Child exits and CPU-time timers (the M4d leftovers, done)

- **Host `SIGCHLD`** (`hostproc::install_child_kick`, `SA_RESTART`, installed when a
  process enters the parallel runtime unless the host disposition is not the default): the
  handler rewinds a safe-syscall stub call, sets a flag and kicks the thread it landed on;
  that thread harvests the child under the process lock (`Shared::service_children`), which
  queues the guest's `SIGCHLD` and wakes `wait4` sleepers. A handler in a process whose
  threads all sit in futex waits used to run at the next syscall, that is never.
- **`ITIMER_PROF` / `ITIMER_VIRTUAL`** (`SignalState::cpu_timers`, armed only in the
  parallel runtime, where the guest process's CPU time is the host process's): a second host
  timer on `CLOCK_PROCESS_CPUTIME_ID` sends `SIG_KICK`, and the dispatcher that takes it
  queues SIGPROF/SIGVTALRM. Both count user plus system time, so `ITIMER_VIRTUAL` is an
  approximation. `getitimer` and the old value of `setitimer` report them. Like the real
  timer they are not inherited by a fork child. Coop mode still accepts and never fires them.

### Core dumps and the debugger

- **Core dumps: nothing to match.** Only the T0 runner (`rox-linux-user/src/runner.rs`,
  `--engine interp`) writes cores; the T1/T2 dispatchers never do, in either thread mode,
  and the parallel runtime exists only on T1/T2. A T1/T2 core writer would give the parallel
  runtime one `NT_PRSTATUS` per thread for free once it takes the thread states under a stop
  (`coredump::CoreThread` per `Ctx`); it is not part of this wave.
- **gdbstub:** `-g` selects the cooperative scheduler even with `--threads=parallel`
  (`lib.rs`, since M4b), and the coop stub already has threads. A test now pins that
  combination down: four threads listed, each one's registers readable, everything stopped at
  a breakpoint (a counter the workers spin on does not move), continue runs to the exit. A
  stub that debugs truly parallel threads (stop the world at a breakpoint, per-thread states
  from the `Ctx`s) is future work.

### Tests

`rox-cli/tests/parallel_threads.rs`, guests in `tests/guests/par/`, t1 and t2, five runs each:

- `a_fork_while_siblings_hammer_a_mutex_and_malloc` (`fork_hammer.c`): 50 forks while four
  threads lock, allocate and free; each child allocates, prints, takes the mutex, exits 0.
- `an_exec_from_a_non_leader_thread_takes_the_leaders_tid` (`exec_nonleader.c`): in a fork
  child with the leader in `pause()`, and in the top-level process after the leader called
  `pthread_exit`; `getpid()` and `gettid()` equal the old pid, the parent reaps that pid, and
  a contended PI mutex works in the new image (which hangs without the hand-over).
- `posix_spawn_and_vfork_from_a_threaded_process` (`spawn_threads.c`): 48 children from
  three threads, statuses checked, siblings computing during a slow vfork child.
- `a_tiny_code_cache_flushes_under_running_threads` (`cache_flush.c`): 512 functions, four
  threads, a 64 KiB cache; sums equal the interpreter's and the stats show the flushes.
- `a_sigchld_handler_runs_while_every_thread_sleeps` (`sigchld.c`) and
  `cpu_time_interval_timers_fire_while_threads_compute` (`cpu_itimers.c`).
- `rox-cli/tests/gdbstub.rs`: `a_threaded_guest_lists_stops_and_resumes_every_thread`.

### Numbers (after the rebase onto M6, main v22873)

- **Tests:** `cargo test --release --workspace` and `ROX_THREADS=parallel cargo test --release
  -p rox-cli` green; clippy clean; e2e 60/0; `apps.sh` 7 of 7 workloads correct on every
  engine.
- **Compat on `t2+parallel`:** make-j2-multifile, py-multiprocessing, py-pip-local-wheel,
  java-hello, apt-get-update, git-local, bash-fork-exec, cargo-build, postgres-initdb-query,
  py-threads-asyncio, node-workers-http, redis-roundtrip, go-run: pass. go-build-run: 5/5.
  nginx-localhost failed once in the first 15-case batch (other measurements were running on
  the host at the time) and passed in every later run, alone and in batches; main's binary
  passed 3/3 alone. Not explained; M7's soak should watch it.
  **Explained later (view ngx): not a parallel-runtime bug.** The emulated epoll lost an
  `EPOLLET` edge when a source emptied and refilled between two `epoll_wait` calls: bash sends
  the request line and the blank line as two segments, nginx `recv`s the first (a short
  read), and when the second arrived before nginx's next `epoll_wait` it was never reported;
  nginx closed the connection at its 60 s header timeout with two unread bytes, which is the
  reset `head` saw. Coop loses the same edge at the same rate (8 against 9 stalls in 8000
  two-segment requests). Fixed in the syscall layer (`Syscalls::note_edges`): a call in
  which the guest itself saw the source empty or full resets the edge.
- **Fork with four hammering siblings** (`fork_hammer`, 50 forks + waits, t2, best of 3 on a
  loaded host): parallel 457 ms, coop 302 ms, qemu 291 ms: about 9 ms per fork and reap,
  which is the stop, the host fork of a process with five threads' mappings and the
  translator rebuild in the child.
- **posix_spawn/vfork** (`spawn_threads`, 49 children from three threads): parallel 442 ms,
  qemu 546 ms.
- **Cache flush** (`cache_flush`, 64 KiB cache, four threads): t1 715 flushes in 1.40 s, t2
  1014 in 1.51 s; coop t2 1192 in 1.15 s. Before the fix the parallel run ended with "code
  cache out of space".
- **exec from a non-leader thread:** main's binary hangs in `exec_nonleader` (the PI mutex in
  the new image); with the hand-over it passes on t1 and t2.
- **SIGCHLD with every thread in a futex wait:** main's binary never runs the handler
  (`sigchld` times out); now within the test's bound on every run.
- **Single thread (coop/solo) A/B** against main, `ab.sh 5`, t2 ms base/new: zstd 57/55,
  sh 232/230, xz 241/242, lua 254/256 (noise; the solo dispatcher is untouched).

### Remaining

M7 (soak, flip the default), M8 (hardening). From this wave: a core writer for the T1/T2
dispatchers (both thread modes); a debugger on truly parallel threads; timers on CPU-time
clocks through `timer_create` (still `ENOTSUP`; Go falls back to `setitimer`); a guest `SIG_DFL` signal 64 from another process (§17).

## 19. M2c status: coop preemption by a slice timer and the polls (2026-11-27)

Coop mode (the default) no longer counts retired instructions once a guest has a second thread.

**Before.** With `threads.len() > 1` the T1/T2 dispatcher retranslated with `count_retired`
(every chained run returns after 200 000 instructions) and promoted no regions, and
`Threading::tick` switched after 64 dispatcher returns or 1 ms. That bounded starvation, but
every threaded guest paid the counting tax of §10 and lost its regions.

**Now** (`rox-cli/src/threading.rs`, `T1Jit::enter_polled` in `lib.rs`):

- With a second thread the translator is rebuilt with `poll_backedges + poll_indirect_base`,
  the parallel runtime's shape without `store_release_xchg` (one host thread runs every guest
  thread). Chains stay uncounted and **regions stay on**: a profile window opens for the
  threaded phase, since the solo phase's regions went with its code.
- `Threading` arms a one-shot host timer per slice: `hostproc::arm_kick_timer`, the M4d
  process timer on host signal 64, armed in `schedule` for the thread that gets the CPU.
  `hostproc::install_tick` installs `kick_entry` **with `SA_RESTART`** (coop makes ordinary
  host calls outside the safe-syscall stub; `ppoll` and `futex_waitv` already handle `EINTR`).
  The handler's notify hook runs `rox_t1::kick` on the dispatcher's one `CpuState`: interrupt
  byte, then the always-miss indirect table. The next poll leaves generated code, `tick`
  clears the byte and switches. No helper thread exists (§14 blocker 4), so `fork` is as
  before; a fork child and an exec start untimed and re-arm if they grow a thread.
- The slice is 1 ms, the bound `tick` already enforced at dispatcher returns, so threads
  switch as often as before; the 64-return quantum and the `YIELD`/`WFE` hook are unchanged.
  `ROX_COOP_SLICE_US` overrides it. 10 ms was measured: 6–10% less CPU on `xz -T2` (fewer
  switches) but nothing on the JVM/Go/node cases and java-xint read slightly worse, so the
  default stays at parity.
- With one live thread and no armed guest timer nothing is armed (a single-threaded guest
  never enters this mode at all). While the mode is on, an armed guest timer
  (`setitimer`, POSIX timers) arms the host timer for its deadline, and a signal forwarded from
  another process kicks too, so both reach a compute-bound guest at the next poll.
- **Kept on the counted translator:** deterministic runs (`ROX_FAST_CLOCK`), a debugger
  (gdbstub), a single thread with an armed timer, the T2-legacy dispatcher, and
  `ROX_COOP_PREEMPT=count` (kill switch).
- Signal 64: as in parallel mode the host handler stays rox's once installed; another
  process's signal 64 is forwarded when the guest catches it (also when the guest installed
  its handler before the second thread), and a `SIG_DFL` one is dropped.

**Test.** `rox-cli/tests/threads.rs` `a_thread_spinning_on_a_load_is_preempted_by_the_slice_timer`:
the main thread spins on a plain volatile load (no syscall, `YIELD` or `WFE`) for a flag its
sibling sets after 60 M multiply-adds, three rounds, then spins the same way for a 20 ms
`setitimer` with the sibling gone. interp, t1, t2; on t2 the spin loop is asserted to be a
region and on both JITs the switches must come from the slice timer; `ROX_COOP_PREEMPT=count`
must not use it. 0.3 s per JIT run.

**Numbers** (host load 4–16 from other sessions, so wall times scatter):

| case, t2 coop, seconds | main | M2c 1 ms | M2c 10 ms |
|---|---|---|---|
| go-run | 167.0, 110.3 | 98.8, 102.3 | 100.6, 105.8 |
| java-hello | 79.3, 73.4 | 69.7, 73.5 | 67.4, 75.8 |
| java-xint | 44.6, 47.4 | 46.2, 45.3 | 53.7, 47.5 |
| node-workers-http | 6.2, 4.5 | 4.3, 4.7 | 4.5, 4.3 |

`xz -6 -T2` on 7 MB, user+sys ms, min of 5 interleaved: t1 main 1380, counted 1550, 1 ms 1300,
10 ms 1210; t2 main 1550, counted 1520, 1 ms 1390, 10 ms 1250.

**Remaining.** A lone thread with an armed timer and the debugger could use the same polls and
drop `count_retired` from coop entirely; `ITIMER_PROF`/`ITIMER_VIRTUAL` are still M4d
leftovers; the 10 ms slice is worth revisiting with a quiet host and a switch-cost fix (a
context switch copies the 13.9 KB `CpuState` twice).

## 19. Wave 7: the Go toolchain gap (2026-11-27)

`go run m.go` and `go build` (compat cases `go-run`, `go-build-run`: Go 1.23, 134 guest
processes, of which 63 `compile`, 44 `asm`, 2 `link`) took 76–80 s on `t2+parallel` and
93–103 s on coop t2, against 23–25 s under qemu. Profiled like M6: `perf record -g` over the
whole process tree (unprivileged `rox --rootfs`), the per-process `ROX_JIT_VERBOSE` counters,
and a temporary histogram of the instruction words that reached the T0 fallback.

**Where the time went (parallel, 206 CPU-seconds for 76 s of wall time).** 66% of the samples
were in rox itself and almost all of that was one thing: the T0 fallback for instructions T1
refuses. `Ctx::fallback` 21%, the dispatcher loop around it 9%, `World::lock` and the
translator mutex taken by `check_watched` after every such step 13%, decode and
interpretation 8%. The 21 processes that printed counters had executed
45 M T0 steps against 12 M dispatcher entries. The words:

| Instruction | T0 steps (one process lineage) | Who issues it |
|---|---|---|
| `SHA256H`, `SHA256H2` | 23.7 M each | `cmd/go`'s action and content hashes (every input and output of the build cache), the linker's build ID |
| `SHA256SU0`, `SHA256SU1` | 4.4 M each (x4 register variants) | the same |
| `AESE`, `AESMC` | 0.2 M each here, 57 M and 43 M once SHA no longer hid them | the runtime's `aeshash`: every map with string or integer keys in the compiler |

T1 had no template for the Armv8 crypto extensions and they were not in the
single-instruction helper class either (`helper::classify` covered the raw `Op::Simd` words,
but the decoder gives AES, SHA-1, SHA-256 and PMULL their own `Op`s), so each one ended its
block and cost a dispatcher round trip: a block-cache miss, the refused-set lookup under the
translator lock, one interpreted step under the space lock, then the watched-word check under
the translator lock again. Coop pays the same round trip without the locks. The other
suspects (the `SIGURG` storm, futex latency, sysmon's `usleep`, `madvise` churn) were not
measured one by one: nothing of theirs stood out in the user-side profile, and the kernel
as a whole was 11–14% of the samples.

**Fixes** (`rox-t1` only; `CODEGEN_VERSION` 39):

- `Op::Aes`, `Op::Sha1`, `Op::Sha256` and `Op::Pmull` are `HelperKind::Pure`: an inline helper
  call that leaves the block in the JIT.
- AES has native templates on AES-NI (`neon::Native::Aes`, `emit_aes`), chosen when CPUID
  reports it (`neon::host_has_aes`; otherwise the helper call). `AESE` is `pxor` then
  `aesenclast` with a zero key, `AESD` the same with `aesdeclast`, `AESMC` is
  `aesdeclast`+`aesenc` with a zero key (the pair cancels ShiftRows and SubBytes and leaves
  MixColumns), `AESIMC` is `aesimc`. With the helper alone AES was still about 6% of the samples
  (software S-box plus the call); native it is below 1%.

Tests: `rox-t1/tests/crypto_native.rs` (every AES form native, every SHA-1/SHA-256/PMULL form
through the helper, and a mixed block, against T0 on 24 vector patterns; a refusal fails);
`crypto_fallback.rs` now expects the AES guest to stay in the JIT.

**Numbers** (seconds of wall time; same host, interleaved; the range is host load):

| | main | this wave | qemu |
|---|---|---|---|
| `go-run`, `t2+parallel` | 76–80 | **23–28** | 25 |
| `go-run`, coop t2 (default) | 93–104 | **42–43** | 25 |
| `go-build-run`, `t2+parallel` | 79 | **23–29** | 23 |
| `go-build-run`, coop t2 | 105 | **42** | 23 |

`go-run` and `go-build-run` pass 5/5 on `t2+parallel`. Interleaved against main (v22944),
seconds main/new: java-hello 3.5/3.5 parallel and 68/71 coop, java-xint 2.6–2.7/2.6–2.7
parallel and 47/44–48 coop, node-workers-http 2.0/2.1 parallel and 8.6/5.4 coop. The
single-thread A/B (`ab.sh 5`, t1 and t2 ms base/new): zstd 53/52 and 56/56, sh 248/249 and
229/226, lua 251/249 and 256/253, xz 238/235 and 238/237 (min of 21).

**What is left** (profile after the fixes; parallel 67 CPU-seconds, coop 41):

| Share (parallel / coop) | What |
|---|---|
| 42% / 31% | generated code |
| ~20% / ~22% | translation: every `compile` starts cold and translates 29–50 k blocks (0.35–0.5 s each, 63 times; `asm` 44 times) |
| ~5% / ~12% | cold-visit interpretation and decode |
| 3% / 10% | the dispatcher |
| 14% / 9% | kernel: page faults on fresh processes, wake-ups, TLB shoot-downs |
| 8% | libc `memmove`/`malloc` in the translator and the syscall layer |

- The remaining gap to qemu on coop is structural: coop reports one CPU, so `go build` runs
  its 107 tool processes one after another, each translating the same two binaries from cold.
  A **persistent code cache keyed by the executable** (the `rox aot` image format, loaded at
  `execve`, written back at exit) would remove most of the 20% translation and the cold
  interpretation in both modes. The existing AOT path is not usable for it as is: it disables
  T2, needs a fresh cache at the recorded base, and refuses a process that forked or exec'd.
- SHA-256 on SHA-NI (`sha256rnds2` needs the ABEF/CDGH layout, about a dozen instructions per
  `SHA256H`) and `PMULL` on `pclmulqdq` would replace the helper calls: about 1% here, more
  for TLS-heavy guests.
- Coop still polls for child exits (`waitpid(WNOHANG)` at every scheduling point: 860 k calls
  in one `go run`) and notices a child's exit only at the next 10 ms slice when its other
  threads sleep toward a deadline (`clock_nanosleep`, 10.9 k calls averaging 9.6 ms across the
  tree). That is M2c's file (`threading.rs`); the host `SIGCHLD` of M5 could end the sleep.

### Follow-up (same day, on main v22944 with M2c)

- **The hang of `an_exec_ends_blocked_siblings` under load was in the cooperative run, not the
  parallel one.** `Threading::schedule` armed the one-shot slice timer for the next thread
  and only then cleared the interrupt byte and the timer-due flag. A dispatcher that lost the
  CPU for more than a slice in between (a loaded host) cleared the expiry it had just armed;
  `armed` stayed set, so nothing armed it again, and the guest's spinning thread, which never
  leaves generated code, kept the CPU for good. The hung process sat in the `spinning` loop
  before the exec, at 100% CPU with no syscall. Now the old request is cleared before the
  arming. Reproduction: `ROX_COOP_SLICE_US=20` hangs main's binary in 18 of 30 runs and the
  fixed one in 0 of 30; eight concurrent loops of 150 coop runs each hung five times before
  and never after; 960 parallel-mode runs under the same load never hung. Test:
  `a_coop_slice_that_expires_at_once_is_not_lost`.
- **Concurrent vforks in coop:** `ProcessBridge::fork_like` answers a vfork that finds another
  one pending with `Retry` instead of `ENOSYS`, after reading the first child's notification
  itself, and `finish_vfork` wakes the retrying threads (they wait for no descriptor, so the
  scheduler would not wake them while other threads run). `spawn_threads` is now 48 of 48
  in coop, and the test checks coop too.
- **`cpu_itimers` in coop** no longer starves (M2c's slice timer); the CPU-time timers
  themselves remain parallel-only, so the guest reports them as not firing there.

## 20. Soak results (M7 part 1, 2026-11-27)

The default is **not** flipped here. This section is the data for that decision: what was run,
what failed and why, what was fixed, and what the flip itself has to change.

### The harness: `tools/soak/soak.sh`

`tools/soak/soak.sh --rounds N --budget SECONDS` (driver `soak.py`, guest table `guests.tsv`)
runs rounds of a mix in both thread modes on t2, `coop` (today's default) and `parallel`, and
appends one JSON line per run to `target/soak/runs.jsonl` (`ts`, `round`, `phase`, `case`,
`mode`, `ok`, `verdict`, `rc`, `secs`, `detail`). It prints pass rate, median and p90 seconds
per case and mode; `soak.sh --summary FILE...` prints the table for old logs. No new phase
starts once the budget is used. A round is:

- **guests:** the 18 pthread guests of `crates/rox-cli/tests/guests/par` (19 with
  `fork_churn`, added below), ten times each, straight through the `rox` binary; the expected
  output is the one the tests assert. Guests the cooperative scheduler is not expected to
  match (`robust`, `kick`, `sigroute`, `cpu_itimers`, the region guests) run in parallel mode
  only.
- **tests:** the test binaries `threads` (under `ROX_THREADS=coop` and `=parallel`),
  `parallel_threads` and `parallel_regions`, whole.
- **make:** `make -j10 linux` of Lua 5.4.7 (34 C files) with the gcc of the compat `golang`
  rootfs, then the built `lua` and `luac` run; stdout and exit code compared with qemu
  (qemu: 12.7 s).
- **compat:** `tools/compat/run.sh --engine t2,t2+parallel -j 2` over fifteen cases with
  threads, forks and servers: go-run, go-build-run, java-hello, java-xint, node-workers-http,
  py-threads-asyncio, py-multiprocessing, make-j2-multifile, nginx-localhost,
  redis-roundtrip, postgres-initdb-query, cargo-build, apt-get-update, git-local,
  bash-fork-exec. A case passes when stdout and exit code equal qemu's inside the matrix's
  own budget (8 x qemu's time + 30 s).
- **stress:** the same compat cases at `-j 4` while the guests loop four at a time and the
  Lua build runs beside them: every run under the others' load.

After every privileged step the host `/dev/null` is checked (`crw-rw-rw-`, 1:3) and the soak
aborts if it changed; it never did. A guest that does not exit within `--guest-limit` (120 s)
gets its whole process group's host stacks written to `OUT/hangs/` (`sudo gdb`, since yama
lets only an ancestor attach) before the group is killed, and guests run with
`ROX_FAULT_DIAG=1` (below), so a hang or a crash of rox itself leaves evidence.

### The run

One soak of 17 rounds, 140 minutes, on main v22994 (with the `EPOLLET` fix), 28 942 runs.
The host has 10 cores and was shared: load 4 to 18 from other sessions before the soak's own.
From round 5 on, the reproduction loops for the failures below ran next to it (up to 12
guests at once, load up to 30), so "quiet" is quiet only in rounds 1 to 4; the failures that
this caused are marked.

Compat cases, the Lua build and the test binaries (pass count, then median / p90 seconds of
the passing runs):

| Case | quiet coop | s med / p90 | quiet parallel | s med / p90 | stress coop | s med / p90 | stress parallel | s med / p90 |
|---|---|---|---|---|---|---|---|---|
| `go-run` | 17/17 | 45.1 / 68.2 | 17/17 | 25.3 / 29.2 | 17/17 | 62.4 / 76.1 | 17/17 | 36.0 / 40.5 |
| `go-build-run` | 17/17 | 42.8 / 57.5 | 17/17 | 25.0 / 32.2 | 17/17 | 64.8 / 77.7 | 17/17 | 37.6 / 42.5 |
| `java-hello` | 15/17 | 77.1 / 84.4 | 17/17 | 3.99 / 5.70 | 1/17 | 90.2 / 90.2 | 17/17 | 5.44 / 6.52 |
| `java-xint` | 15/17 | 49.3 / 54.5 | 17/17 | 2.82 / 4.02 | 2/17 | 59.5 / 59.6 | 17/17 | 3.64 / 4.38 |
| `node-workers-http` | 17/17 | 4.50 / 5.05 | 17/17 | 1.18 / 1.35 | 17/17 | 8.54 / 10.9 | 17/17 | 2.44 / 3.02 |
| `py-threads-asyncio` | 17/17 | 0.93 / 1.06 | 17/17 | 0.93 / 1.12 | 17/17 | 2.33 / 3.63 | 17/17 | 2.84 / 3.78 |
| `py-multiprocessing` | 17/17 | 0.75 / 0.82 | 17/17 | 0.74 / 0.82 | 17/17 | 1.94 / 2.83 | 17/17 | 1.96 / 2.95 |
| `make-j2-multifile` | 17/17 | 1.82 / 2.03 | 17/17 | 1.79 / 2.02 | 17/17 | 5.12 / 6.43 | 17/17 | 4.35 / 4.92 |
| `nginx-localhost` | 17/17 | 3.34 / 3.43 | 17/17 | 3.33 / 3.44 | 17/17 | 3.49 / 3.78 | 17/17 | 3.53 / 3.75 |
| `redis-roundtrip` | 17/17 | 3.32 / 3.43 | 17/17 | 3.33 / 3.43 | 17/17 | 3.43 / 3.84 | 17/17 | 3.61 / 3.79 |
| `postgres-initdb-query` | 17/17 | 2.69 / 3.03 | 17/17 | 2.73 / 3.09 | 17/17 | 3.37 / 4.83 | 17/17 | 3.13 / 4.02 |
| `cargo-build` | 17/17 | 5.56 / 6.45 | 17/17 | 5.95 / 6.86 | 17/17 | 7.18 / 8.91 | 17/17 | 7.08 / 8.84 |
| `apt-get-update` | 17/17 | 23.2 / 24.5 | 17/17 | 23.0 / 24.4 | 17/17 | 33.4 / 38.6 | 17/17 | 25.9 / 29.0 |
| `git-local` | 17/17 | 0.92 / 1.35 | 17/17 | 0.94 / 1.39 | 17/17 | 2.63 / 3.36 | 17/17 | 2.59 / 3.13 |
| `bash-fork-exec` | 17/17 | 1.25 / 1.81 | 17/17 | 1.26 / 1.42 | 17/17 | 3.48 / 4.14 | 17/17 | 3.75 / 4.62 |
| `make -j10` Lua | 17/17 | 9.15 / 10.1 | 17/17 | 9.36 / 12.2 | 17/17 | 16.3 / 19.8 | 17/17 | 15.4 / 19.0 |
| test `threads` | 17/18 | 13.2 / 15.5 | 18/18 | 1.44 / 1.63 | – | – | – | – |
| test `parallel_threads` | – | – | 18/18 | 21.7 / 22.7 | – | – | – | – |
| test `parallel_regions` | – | – | 18/18 | 3.62 / 5.79 | – | – | – | – |

The pthread guests (pass counts; seconds are the parallel runs of the quiet phase):

| Guest | quiet coop | quiet parallel | stress coop | stress parallel | parallel s med / p90 |
|---|---|---|---|---|---|
| `churn` | 180/180 | 180/180 | 778/778 | 778/778 | 0.33 / 1.76 |
| `condvar_queue` | 180/180 | 180/180 | 778/778 | 778/778 | 0.21 / 0.23 |
| `cpu_itimers` | – | 178/180 | – | 777/778 | 0.96 / 0.97 |
| `exec_blocked` | 180/180 | 180/180 | 778/778 | 778/778 | 0.07 / 0.09 |
| `exec_nonleader` | 180/180 | 180/180 | 778/778 | 776/778 | 0.11 / 0.19 |
| `fork_hammer` | 180/180 | 180/180 | 778/778 | 778/778 | 0.28 / 0.77 |
| `futex_pingpong` | 180/180 | 180/180 | 778/778 | 778/778 | 0.51 / 0.62 |
| `kick` | – | 180/180 | – | 778/778 | 0.57 / 0.61 |
| `kick_timed` | 180/180 | 180/180 | 778/778 | 778/778 | 0.62 / 0.63 |
| `leave_regions` | – | 180/180 | – | 778/778 | 0.07 / 0.12 |
| `mutex_counter` | 180/180 | 180/180 | 778/778 | 778/778 | 0.10 / 0.11 |
| `robust` | – | 180/180 | – | 778/778 | 0.03 / 0.05 |
| `sigchld` | 180/180 | 180/180 | 778/778 | 778/778 | 0.17 / 0.20 |
| `sigroute` | – | 180/180 | – | 777/778 | 0.32 / 0.34 |
| `smc_regions` | – | 180/180 | – | 778/778 | 0.10 / 0.23 |
| `spawn_threads` | 180/180 | 180/180 | 778/778 | 777/778 | 0.33 / 0.65 |
| `stop_regions` | – | 180/180 | – | 778/778 | 0.12 / 0.30 |
| `sum` | 180/180 | 180/180 | 778/778 | 778/778 | 0.09 / 0.13 |

Totals: quiet coop 2265/2270, quiet parallel 3564/3566, stress coop 8799/8830, stress
parallel 14271/14276.

What the times say: parallel is 19 times faster than coop on the JVM cases (4.0 s against
77 s; qemu takes about 8 s), 3.8 times on node workers, 1.8 times on the Go toolchain, and
equal within noise on everything that is processes rather than threads (make, cargo, git,
bash, postgres, nginx, redis, apt, python). It is slower only on the micro guests that do
nothing but create threads or hand a token over (`churn` 0.33 s against 0.06 s,
`futex_pingpong` 0.51 against 0.08, `mutex_counter` 0.10 against 0.03): a real host thread
per `clone` and a real context switch per handoff.

### Failures and their triage

Every failure, with the mode it happened in:

| Failure | Count | Verdict |
|---|---|---|
| `spawn_threads`, parallel: no exit after 120 s | 1 (stress) | **real bug, fixed** (1 below) |
| `cpu_itimers`, parallel: `getitimer 0` | 1 (stress), 2 more in the reproduction loops | **real bug, fixed** (2 below) |
| `exec_nonleader`, parallel: the process dies of a signal after the exec | 2 (stress) | **real, not explained** (3 below) |
| `java-hello`, `java-xint`, coop: over the matrix budget | 35 (4 quiet, 31 stress) | not a hang: coop is that slow (4 below) |
| `cpu_itimers`, parallel: `prof while busy 0` | 2 (round 5, load 27 from the reproduction loops), 9 more in those loops | the guest's threshold under CPU starvation; qemu fails it the same way (5 below) |
| `sigroute`, parallel: `worker_ran=0` | 1 (stress) | the same kind of threshold (5 below) |
| test `threads`, coop: `spin_handoff_with_yield_and_wfe` took 35.9 s | 1 (round 5, load 27 from the reproduction loops) | the test's 20 s bound on a loaded host |

1. **A fork child could inherit a lock of the Rust standard library, and then never exit.**
   The guest threads' host threads were `std::thread`s. std registers each thread it starts
   in a table for its stack-overflow handler (`sys/pal/unix/stack_overflow/thread_info.rs`)
   under a private mutex, taken when the thread starts, when it ends, and in
   `std::process::exit`. A guest `fork` stops the world, but a host thread that is starting
   or ending is not running guest code and is not waited for, so the fork could copy that
   mutex locked; the child then blocked for good the first time it started a thread or
   exited, and the parent's `waitpid` (or its vfork wait) never returned. The window is a
   map insert, so it takes a descheduled thread to hit it: the soak saw it once in 778
   `spawn_threads` runs under stress; 2 500 runs of that guest alone and 6 500 runs of the
   guest mix eight at a time never did. The watchdog's stacks showed it: the child's only thread in
   `std::process::exit` -> `rt::cleanup` -> `stack_overflow::cleanup` ->
   `thread_info::delete_current_info` -> `Mutex::lock`, the parent in `wait_blocked`.

   **Fix:** `hostproc::spawn_thread`, a plain detached `pthread_create` (stack size, name via
   `PR_SET_NAME`, panics caught at the boundary), replaces `std::thread::Builder` in
   `Ctx::clone_thread`. Such threads never touch std's table; what libc itself locks around
   thread start and exit, its `fork` repairs in the child. **Test:**
   `a_fork_while_sibling_threads_start_and_end` (`guests/par/fork_churn.c`): three threads
   create and join threads without a pause while the main thread forks 60 children, every
   fourth of which starts a thread of its own. Main's binary hung it in 2 of 372 runs (same
   stacks), the fixed one in 0 of 372.
2. **`getitimer` reported an armed timer as disarmed.** A timer that has expired but that the
   dispatcher has not fired yet read as "1 ns left", which the microsecond `timeval` rounds
   to zero (and `ITIMER_REAL` as plain zero): `it_value == 0`, which means "not armed". Any
   thread mode; it shows when a guest reads a short interval timer back on a busy host
   (`cpu_itimers` reads its 5 ms `ITIMER_PROF` right after arming it). Now an armed timer
   reports at least one microsecond, as Linux does. **Test:**
   `syscall::tests::getitimer_reports_an_expired_unfired_timer_as_armed`.
3. **Not explained: `exec_nonleader` died of a signal twice in 778 stress runs** (parallel
   only; 0 of 958 in coop). Once the top-level process ended with SIGSEGV after the second
   exec, before the new image printed its line; once the forked child of the first stage did
   (the parent reaped a signal death instead of status 7). Both runs took 1.3 s where the
   slowest passing run of 956 took 0.38 s, so a thread was off the CPU for about a second
   first. 6 000 runs of the guest alone (up to 12 at a time, with CPU hogs, pinned to few
   cores, with `ROX_T2_REARM_ALWAYS=1`) did not reproduce it, on main's binary or the fixed
   one. The path is `execve` from a thread that is not the leader with a sibling spinning in
   generated code: the stop, the code-cache reset, `become_only_thread`, `Ctx::hand_over`
   to the leader's host thread and the old threads leaving. rox printed nothing, so it is
   not even known whether the fault was the emulator's own or a guest fault delivered to the
   new image. For the next occurrence: `ROX_FAULT_DIAG=1` (new) prints one line with the
   signal, fault address, host PC and tid for a host fault that no hook repairs, before the
   default action ends the process (a guest fault is repaired and delivered, and prints
   nothing); the soak sets it for the guests.
4. **The JVM cases in coop.** `java-hello` takes 67 to 88 s in coop on this host and the
   matrix gives it 96 s (8 x qemu + 30); `java-xint` 46 to 55 s of 66 s. With the host busy
   they go over. They are not hangs: see the re-run below. This is the strongest argument
   for the flip rather than against it.
5. **Guest thresholds under CPU starvation.** `cpu_itimers` wants 20 `SIGPROF` ticks from
   two spinning threads in 300 ms of wall time, that is a sixth of the CPU the threads ask
   for. Pinned to one core with five busy loops, rox counts 16 to 17 ticks and qemu 17: the
   same failure natively. Unloaded both count 100 to 119. `sigroute`'s `worker_ran` is the
   same kind of bound on a thread's CPU clock.

Not failures, but measured on the way:

- **Thread churn in coop is quadratic:** 20 000 create-and-join rounds take 67.6 s in coop,
  10.6 s in parallel and 13.2 s under qemu (5 000: 2.2 s and 7.5 s on a loaded host).
- **A fork in parallel mode gets slower as the process grows:** `fork_churn` with 60 forks
  takes 1.0 s, with 150 forks 7.3 s, with 200 about 18 s (qemu 1.6 s; coop 6.1 s for 60).
  The churning threads leave about 35 KB of resident memory each behind (also under qemu:
  it is the guest's), and every fork pays for the address space: the stop, the host fork and
  the translator rebuild of §18. M8 material.

### After the fixes

Both fixes together, on main v22994:

- `cargo test --release --workspace` and `ROX_THREADS=parallel cargo test --release -p rox-cli`
  green, clippy clean, e2e 60/0 (and 60/0 again with `ROX_THREADS=parallel`).
- A second soak of 14 minutes on the fixed build (`--phases guests,make,stress`, four rounds,
  5 054 runs, with `fork_churn` in the mix): parallel 764/764 quiet and 2423/2423 under
  stress, including 165 runs each of `fork_churn`, `spawn_threads`, `exec_nonleader` and
  `cpu_itimers` and all 52 compat and Lua runs; coop 444/444 quiet and 1417/1423 under
  stress, the six being the JVM budget again. No hang report, no `ROX_FAULT_DIAG` line.
- The coop JVM cases with the budget lifted (`run.sh --timeout 400`) and eight busy loops on
  the host: `java-hello` passes in 94.3 s, `java-xint` in 72.1 s. Slow, not hung.

That is evidence for the fork fix, not yet for the `exec_nonleader` crash: at 2 in 778 a
clean 165 says little.

### Recommendation: no-go today, go after two things

Parallel mode passed every real workload of the soak, 544 of 544 compat and build runs and
all 54 runs of the test binaries, where coop lost 35 runs to its own slowness; it is faster
or equal on all of them, by a wide margin on the JVM, node and Go. On that evidence it should
become the default. Two things block doing it right now:

1. **The `exec_nonleader` crash (3 above) is not understood.** It is rare (2 in 778 under
   stress, none in 6 000 alone) and on a path few programs take (an `execve` from a
   non-leader thread while siblings run; `posix_spawn` and `vfork` + exec, which is what Go,
   Java and Python use, exec in a single-threaded child and passed everything). But it is a
   memory fault in or under the runtime, coop does not have it, and a default must not have a
   known unexplained crash. Needed: one occurrence with `ROX_FAULT_DIAG` (the soak's stress
   phase is the only reproducer so far: `soak.sh --phases guests,stress`), then the fix.
2. **The fork fix (1 above) changes how every guest thread's host thread is made** and has
   had tests and a short re-soak, not a full one. Needed: one clean repeat of this soak (two
   hours) on the build that has it, with zero parallel failures outside the starvation
   thresholds of 5.

Not blockers, but to decide with the flip: the micro-guest costs above (thread creation,
handoffs), the fork cost in big threaded processes, and the cases that fall back to coop
without saying so (next list).

### What the flip changes (not applied here)

- **`crates/rox-cli/src/parallel.rs` `requested()`:** today `ROX_THREADS == "parallel"`;
  after the flip "not `coop`". That one function is the default. The fallbacks in
  `run_guest` (`lib.rs`, the `parallel_threads` condition) stay: an AOT cache being loaded
  or dumped, a debugger (`-g`), the deterministic clock (`ROX_FAST_CLOCK`) and
  `--engine interp` run cooperatively whatever the mode says. **A persistent code cache that
  is on by default (the xcache work in `rox-t1`/`rox-cli`) would turn parallel off for
  everyone through the `aot.load`/`aot.dump` clause**: the two defaults have to be settled
  together.
- **`--threads` (`main.rs`):** the `ThreadMode` doc comments (`Coop` says "(default)"), the
  option's help ("coop (default; one host thread schedules them) or parallel (one host
  thread each, t1/t2 only; experimental)"), which must name parallel as the default, drop
  "experimental" and say when coop is still used. An absent option keeps meaning "whatever
  `ROX_THREADS` says".
- **`ROX_THREADS`:** the help line in `main.rs` ("same as --threads (coop, parallel)") gets
  the new default; unset means parallel; `ROX_THREADS=coop` is the opt-out and, as today, is
  exported by `--threads=coop` so that forked and exec'd guest processes inherit it. The
  comments that call parallel "opt-in" (`lib.rs` at the `parallel_threads` condition,
  `threading.rs` at `set_parallel`, the module docs of `parallel.rs`) follow.
- **Tests:** `tests/threads.rs` derives `parallel` from `ROX_THREADS == "parallel"` in
  `a_thread_spinning_on_a_load_is_preempted_by_the_slice_timer` and
  `verbose_stats_report_threads_and_switches`; both must test "not coop", and the
  assertions about the slice timer and the switch counts need `--threads=coop` spelled out.
  The second verification mode becomes `ROX_THREADS=coop cargo test --release -p rox-cli`
  (today's `ROX_THREADS=parallel` run is what the default run will be; it is green).
  `parallel_threads.rs`, `parallel_regions.rs` and `gdbstub.rs` name their modes and do not
  change. The load-sensitive bounds seen here (`spin_handoff` 20 s, the `cpu_itimers` and
  `sigroute` thresholds) are worth loosening at the same time.
- **e2e and benches:** `tools/e2e.sh` and `tools/bench/apps.sh` run the default, so they
  start exercising parallel mode for their threaded cases; e2e is 60/0 with
  `ROX_THREADS=parallel` today. A coop pass
  (`ROX_THREADS=coop`) should be added to the pre-merge recipe.
- **Compat matrix:** `tools/compat/guest-run.sh` knows `ENGINE+parallel`; after the flip
  plain `t2` is parallel, so it needs a `+coop` spelling (and `tools/soak/soak.py` `MODES`
  with it), and `docs/COMPAT.md` should be regenerated: java and node times drop, and the
  cases that time out in coop under load stop doing so.
- **Guest-visible behaviour that changes with the mode:** robust mutexes report
  `EOWNERDEAD`; `ITIMER_PROF`/`ITIMER_VIRTUAL` and the thread CPU clocks work; a signal
  interrupts and restarts a futex wait as on Linux; `nproc` reports the host's CPUs;
  the thread and switch counters of `--stats` mean
  different things.
- **Docs:** the status line at the top of this file and §12's milestone table (M7 done),
  `docs/ROADMAP-FUNCTIONALITY.md` ("processes/threads (cooperative)", "the cooperative
  scheduler kept as `--threads=coop`"), `docs/STATUS.md` (the "linux-user threads" row says
  round-robin scheduler; the benchmark note about the cooperative quantum), `docs/COMPAT.md`.
  `README.md` does not mention the thread mode today.

## 21. M8 part 1: the blockers of §20 (2026-11-28)

The default is still not flipped here. This section closes the open crash of §20 and the two
costs it measured.

### The `exec_nonleader` crash: explained and fixed

**Root cause.** Waiting for a shared lock through `World::lock` is a safe point: the thread
parks there for any stop, and the stop may be the `execve` that ends it. Every caller looked
at `Peer::dead` afterwards and left, except one: `Ctx::finish_window`, where a thread whose
dispatcher saw the profile window's budget spent waits for the translator. A thread that an
exec ended while it waited there got the lock afterwards, found the *new* image's window
open and not expired, returned, and went on in `Ctx::run` to the block its private `l1`
cache remembered: an address in the code cache that the exec had just replaced
(`reset_for_process` renews the mapping). That is the SIGSEGV: `ROX_FAULT_DIAG` shows the
fault address equal to the host PC, inside the code cache (`0xa00087a0`, `0xa00039f0`).
When the dying thread was in the forked child of the guest's first stage, the parent reaped
a signal death instead of status 7: the second form of the failure.

Why it was rare and needed load: the exec has to stop the world in the few milliseconds in
which a sibling finishes the first profile window (one per image, a million block entries
after the process turned parallel) with others queued behind it. In `exec_nonleader` only
the spinning thread spends that budget, in a few milliseconds, and the exec comes 20 ms
later; they only meet when the spinner was kept off the CPU that long. The 1.3 s of the
failing runs is consistent with the host's core-dump handler (`core_pattern` pipes to
apport) rather than with a thread that slept a second; that was not measured separately.
T1 has no profile window, so the path does not exist there.

The same wait had a second, milder hole: a waiter that came back after a sibling had
finished the window (or after a stop for a cache flush) returned without adopting the new
epoch. The displaced blocks' code stays valid until the cache bytes are reused, so this
needed a flush in exactly that wait to do harm; it now synchronises before it returns.

**Fix** (`parallel.rs`): `finish_window` leaves when the thread is dead, always adopts the
current epoch before it returns, and `run` checks `dead` after it, as it does after
`lookup`. The other safe points were audited (the run loop, `lookup`, `flush_cache`,
`lock_process` and its callers, the futex and `wait_blocked` paths, `checkpoint`, `trap`):
they all leave before they use anything of the old image. `with_translator` takes its lock
as a running member, so it is not a safe point.

**Reproducer and test.** A loop of the guest pinned to two CPUs with three busy loops,
twelve copies at a time, fails 3 times in 1 200 runs on main's binary (two SIGSEGV after the
second exec, one signal death of the child: the soak's two forms, at 5 times the soak's
rate). The new guest `guests/par/exec_window.c` makes the meeting likely instead of lucky:
six threads run profiled blocks, a seventh makes `execve` calls that fail (each stops the
world like a real one) until one takes long, which is what a stop looks like that waited
for the thread in the translator, and then execs for real, 60 times in a chain. Main's
binary dies in 4 of 10 runs of 40 execs with the same fault line; the fixed one in none.
Test: `an_exec_ends_siblings_that_wait_for_the_translator` (`parallel_threads.rs`), and
the guest is in `tools/soak/guests.tsv`.

### Thread records were never reused: fork cost, memory and the coop churn

`ThreadTable` (`rox-linux-user/src/thread.rs`) kept one record for every thread a process
ever created; an exited thread's record (a `CpuState` and its contexts, about 35 KB) stayed.
Everything that walks the table grew with the process's age, in both thread modes, and so
did its memory: 20 000 create/join rounds left 700 MB resident. That one fact was both
costs of §20:

- **coop thread churn** was quadratic because the scheduler and the syscall layer scan the
  table (`pick_next`, `find`, `live`, the waiter services) on every operation;
- **fork in parallel mode** got slower as `fork_churn`'s three churning threads piled up
  records: every fork paid for a larger address space and a longer table, and the slower
  forks gave the churners time to pile up more (1.4 GB resident at 200 forks, 39 s of user
  and 31 s of system time). Which walk cost most was not profiled: the growth went away
  with the records.

Now `ThreadTable::spawn` puts a new thread in an exited thread's record (a free list;
indices of live threads never change, and the running thread's record is never replaced).
`len()` is therefore the peak number of live threads; the scheduler's spawn count for
`--stats` reads the new `ThreadTable::created()` instead.

The second part of the fork cost was the process lock. `Ctx::clone_thread` created the host
thread and waited for it to report its tid *under the process lock*, a hundred microseconds
or more each time, so with three threads doing nothing but `pthread_create` the forking
thread queued behind them for every one of its own syscalls (the fork, each `wait4`): the
host trace of a fork-and-reap round showed five waits of about a millisecond on the lock's
futex and almost nothing else. The host thread is now started before the lock is taken
(`Ctx::start_host_thread`); it waits for its guest thread and ends if the `clone` fails or
an exec ends the caller first.

Numbers (t2, CPUs 4-9 of a shared host, seconds):

| Workload | before | records reused | + lock | qemu |
|---|---|---|---|---|
| `fork_churn` 60 forks, parallel | 0.72-1.2 | 1.09 | **0.36** | 0.44-0.55 |
| `fork_churn` 200 forks, parallel | 18-44 | 3.59 | **1.1-1.2** | 1.2-1.6 |
| resident at 200 forks | 1.4 GB | 24 MB | 24 MB | |
| 20 000 create/join, parallel | 10-17.7 | 4.8 | **4.7** | 16 |
| 20 000 create/join, coop | 67.6 | **0.33** | 0.33 | 16 |
| resident after 20 000 create/join | 716 MB | 19 MB | 19 MB | 832 MB |

Tests: `thread::tests::an_exited_threads_record_is_reused`; the fork guests
(`fork_hammer`, `fork_churn`, `spawn_threads`) and `churn` cover the behaviour in both
modes.

### Verification (rebased onto main v23123, which has the code cache across exec)

- **`exec_nonleader` under stress** (twelve copies, two CPUs, three busy loops): 0 failures
  in 5 640 runs of the fix before the rebase and 2 040 after it, plus 1 200 with
  `ROX_CODE_CACHE=1`; main's binary: 3 in 1 200. `exec_window`, 40 execs: main v23123 dies
  in 4 of 10 runs, the fixed build in 0 of 10.
- `cargo test --release --workspace` and `ROX_THREADS=parallel cargo test --release -p
  rox-cli` green (the one failure of the first run, `dynamic_glibc_breadth_syscalls`
  reporting `affinity cpu0=0`, was the `taskset -c 2-9` the run was started under; it
  passes unpinned); clippy clean; e2e strict 60/0, and 60/0 with `ROX_THREADS=parallel`;
  `apps.sh` 7 of 7 correct on every engine.
- Compat, `t2` and `t2+parallel`: go-run, java-hello, nginx-localhost, make-j2-multifile,
  py-multiprocessing, bash-fork-exec, apt-get-update: 7/7 each; the host `/dev/null`
  unchanged.
- Single thread A/B against main (`ab.sh 5`, t2 ms base/new): zstd 56/53, sh 227/226,
  lua 253/256, xz 242/239.

### Remaining before the flip

- The clean two-hour repeat of the soak that §20 asked for (the `spawn_thread` change of
  §20 and now these fixes); `exec_window` is in its guest table.
- One run of 20 000 create/join rounds in parallel mode took 57 s on the shared host
  against 4.4-4.9 s in the 17 runs before and after it. It did not recur and was not
  explained; the soak should watch the `churn` times.
- `queue_process_signal` and `find` still consider exited threads' records (now only until
  the record is reused); not changed here.
- The flip itself (§20, "What the flip changes"), together with the code cache's default.

## 22. Default flipped (2026-11-28)

`--threads=parallel` is now the default; `--threads=coop` / `ROX_THREADS=coop` opts out.
Soak that cleared the flip (2026-11-28, main v23143, `tools/soak/soak.sh --rounds 20 --budget 7200`,
about 2 h, 15 rounds completed):

| phase | coop | parallel |
|---|---|---|
| quiet | 1905/1905 | 3284/3285 |
| stress | 6034/6048 | 10800/10800 |

- The one parallel failure was `cpu_itimers` "prof while busy 0" (quiet r4): the known CPU-starvation
  threshold from §20, not a bug.
- The 14 coop failures were all `java-hello`/`java-xint` timeouts under stress, because coop is that slow.
- `exec_nonleader` 678/678, `exec_window` 678/678, `fork_churn` 678/678, `spawn_threads` 1356/1356.
- Stress medians (coop → parallel, seconds):
  - go-run 59.6 → 33.2, go-build-run 60.5 → 34.5
  - java-hello 92.5 → 4.74, java-xint 64.4 → 3.17
  - node-workers-http 8.87 → 2.38, apt-get-update 33.5 → 26.0
  - every other case within noise.

What changed, as listed in §20:

- `parallel::requested()` is "not coop". The `run_guest` fallbacks are unchanged: an AOT cache
  loaded or dumped, `-g`, `ROX_FAST_CLOCK` and `--engine interp` still run cooperatively. The
  transparent code cache (`ROX_CODE_CACHE`, opt-in) does not turn parallel off: it is not part
  of the `aot.load`/`aot.dump` clause.
- `--threads` and `ROX_THREADS` help, the `ThreadMode` docs and the "opt-in" comments.
- `tests/threads.rs` derives its mode from "not coop"; the second verification mode is
  `ROX_THREADS=coop cargo test --release -p rox-cli`.
- Compat: `tools/compat/guest-run.sh` accepts `ENGINE+coop`; `+parallel` stays as a no-op
  alias. `tools/soak/soak.py` maps coop to `t2+coop` and parallel to `t2`. `docs/COMPAT.md`
  is to be regenerated (needs root).
- Docs: ROADMAP-FUNCTIONALITY.md, STATUS.md and the header of this file.

## 23. The short-run gap after the flip: zstd (2026-11-28)

The flip cost a short, lightly threaded program a few milliseconds: `zstd -16 -q -c` of the
1.8 MB apps input (one compression worker plus two I/O threads, 60 ms) went from 53 to 58 ms
on T1 and from 55 to 65 ms on T2 (`ab.sh`). This section says where that time was and what
is left.

### Where the time went

All of it is CPU time, not waiting: `perf stat` shows task-clock and wall time moving
together (the leader sleeps while the worker runs), and pinning every thread to one CPU
(`taskset -c N`) only gives back 0.5 to 1.5 ms. Sampled (`perf record -F 20000`, 16 runs per
mode, a frame-pointer build for the call chains) and counted with tracepoints:

| Cost (per run) | Size | Cause |
|---|---|---|
| The profile window's budget word | 3 to 4 ms, T2 only | every profiled block entry did `lock sub` on one word shared by all threads; the window is 1 M entries (about 20 cycles each), and the same line bounces between cores when several threads run |
| Space lock in cold visits | about 0.9 ms | `cold_block` took the space read lock for the fetch and `fallback` took it again for the step: two lock/unlock pairs for each of 68 k interpreted instructions (45% of the dispatcher's own samples) |
| Thread start | about 0.3 ms | a `CpuState` is 14 KiB and went by value through an `mpsc` slot (31 slots per block: 430 KiB), the new host stack, `thread_main` and `Ctx::new`: 316 page faults for three threads |
| Per-thread tables | 0.4 to 0.7 ms | 250 faults for the worker's indirect table (1 MiB, indexed by PC: a few hundred blocks touch every page), 145 for the private block caches, 65 for the lookup mirror |
| Page allocator and TLB across CPUs | 0.5 to 1 ms | the leader frees what the worker faults in next (per-CPU page lists miss), guest `mmap`/`munmap` cost 25% more in a multi-threaded mm, `hyperv_flush_tlb_multi` |
| Translation on two cores | about 0.7 ms | the leader translates a third of the blocks and the worker the rest; T1's user time is 6% higher, spread evenly over the translator (cache misses, not code) |
| Host futexes | about 0.5 ms | 330 calls against 7: contended runtime locks during the start-up, when all four threads translate and map at once |
| Malloc arenas | below 0.2 ms | 125 `mprotect` calls growing the worker's arena; `arena_max=1` is no faster |

`ROX_PARALLEL_REGIONS=0` "recovering 4 ms" (§17) was the first row: with the tier-up off no
window opens, so no block carries a counter.

### What changed

- **Per-thread profile allowance** (`rox-t1`: `CallFrame::profile_budget`,
  `T1Runner::grant_profile`, `RunParams::profile_take`; `parallel.rs`: `Ctx::refill_profile`,
  `Shared::window_gen`). A block translated under a shared profile no longer touches the
  window's budget: it decrements a word of its own thread (a plain `sub` through the call
  frame) and leaves at its own PC when that is negative. The dispatcher then takes the next
  batch (4096 entries) out of the budget with one atomic `fetch_sub`; the take that finds the
  budget empty leaves it negative, which is what expires the window, and that thread
  finishes it. A thread counts without a limit while no window is open, and a new window
  bumps `window_gen` and kicks every thread so that each takes a batch at its next dispatcher
  entry. The §14 livelock (a plain decrement writing a spent budget back over the
  translator's reset) cannot recur: generated code never writes the shared word. The
  translator's own runner (single-threaded users, the tests) still counts against the budget
  word directly.
- **Finished counters are skipped.** `end_entry_profile` in shared mode stores a two-byte
  short jump over each counter region (`Cache::patch_u16`: one unaligned 16-bit store that
  must lie inside one cache line, so a core fetching the bytes sees the old head or the new
  one; a head that straddles two lines, one in 64, keeps counting). A thread already inside
  a region finishes the old instructions. Before, every block of a window that was not
  retranslated kept its counter for the rest of the run. `T1::reconfigure` now forgets the
  recorded regions (the cache hands those bytes out again after a flush).
- **Cold visits**: `Ctx::cold_block` steps a run of ordinary instructions (not of the system
  class, not `SVC`) under one space read lock and without the flush decode; anything else,
  and every trap, goes through `Ctx::fallback` as before, with the lock released.
- **Thread start**: the new thread's `CpuState` travels in a `Box`.
- The dispatcher loads `Peer::attention` before it swaps it (a locked instruction per
  dispatcher entry otherwise).

`CODEGEN_VERSION` is 40 (the counter of a shared profile changed).

### Evaluated and not done

- **Lazy parallelism (a).** Running cooperatively until there is real concurrency and then
  promoting would remove everything in the table above, but the two runtimes differ in ways
  a running process cannot change: a parallel guest tid is the host tid (signals, robust
  lists and `CLONE_CHILD_CLEARTID` rely on it) while a cooperative one is a number; futexes
  are host futexes against an emulated queue; and a promoted thread parked in an emulated
  wait would have to restart its call on a new host thread. That is a redesign of thread
  identity, not a patch. The cheap variant, real threads pinned to one CPU until two of them
  are runnable for a while, was measured at 0.5 to 1.5 ms for zstd; it needs a watchdog to
  unpin (a thread in a chained loop never returns to a dispatcher), has to undo itself
  across fork and exec, and leaves a lightly threaded long-running guest stuck on a CPU
  another process may be using. Not done.
- **Mapping a busy thread's tables in one call** (`MADV_POPULATE_WRITE` after 48 blocks):
  more pages mapped than the thread would have touched and no measurable gain. Reverted.
- **Spinning longer in `World::lock`** (64 to 512 attempts): the same number of futex calls
  and no gain; the sleeps are not in that loop. Reverted.
- **One malloc arena** (`glibc.malloc.arena_max=1`): not faster.

### Numbers

`zstd -16 -q -c` of the apps input, main v23163 against this change, same host (shared, load
2 to 4), interleaved. Wall time in ms; "low half" is the mean of the faster half of 41 runs
of a harness that also reads the children's CPU time (which moves with the wall time):

| | main parallel | this change | coop | gap before | gap after |
|---|---|---|---|---|---|
| T1, low half of 41 | 57.2 | 54.8 | 52.2 | 5.0 | 2.6 |
| T2, low half of 41 | 62.5 | 57.6 | 55.0 | 7.5 | 2.6 |
| T1, `ab.sh 21` (min) | 58 | 56 | 53 | 5 | 3 |
| T2, `ab.sh 21` (min) | 63 | 59 | 55 to 56 | 7 to 8 | 3 to 4 |

Page faults per run (T1): 12 220, now 11 840, coop 10 860. Host futex calls: 330, unchanged.
The target was 2 ms; what is left is 2.5 to 3 ms, and it is what a second host thread costs
on this (virtualised) host rather than something a counter or a lock explains:

- about 830 page faults (roughly 1 ms): the worker's indirect table (248), the private block
  caches (170), three host stacks (102), the lookup mirror (80), the rest in the worker's
  malloc arena and translator tables it touches first;
- translation that alternates between the leader and the worker (T1 user time +6%);
- guest `mmap`/`munmap` and page frees in a multi-threaded address space, TLB shoot-downs;
- 330 host futex calls: the translator lock (106) and the space lock (127: a `mmap` on one
  thread waits for a compile on another, which reads guest code under the read lock) while
  all four threads start.

Single-threaded programs do not enter the parallel runtime and are unchanged (`ab.sh 5`,
main/this, ms): sh 248/248 and 229/231, lua 255/253 and 256/260, xz 249/241 and 249/250
(T1 and T2).

Heavily threaded guests: `sum.c`, 4 threads x 400: 0.32 s on main, 0.30 s now (1.29 s with
one thread, 1.31 s coop). The compat cases are in the table below (`tools/compat/run.sh
--engine t2 -j 1`, seconds, two rounds each, main then this change).

| Case (t2, s) | main | this change |
|---|---|---|
| go-run | 22.9, 23.8 | 19.6, 19.9 |
| java-hello | 3.56, 3.73 | 3.64, 3.49 |
| node-workers-http | 1.11, 1.13 | 1.10, 1.10 |
| py-threads-asyncio | 0.87, 0.88 | 0.84, 0.88 |

All four also pass under `t2+coop`. `go-run` gains because the Go toolchain runs many
threads through profile windows: before, each profiled block entry wrote the one budget
word from every core.

### Tests

`rox-t1/tests/entry_profile.rs`: the shared profile keeps its table and skips a finished
window's counters; a detached runner charges a shared window in batches (a block does not
run without an allowance, the batches add up to the budget, the take that finds it empty
expires the window, the result is T0's). `rox-cache`: a two-byte patch stays inside one
cache line. The multi-threaded window paths are covered by `parallel_regions.rs` (T1, T2 and
`ROX_T2_REARM_ALWAYS=1`), unchanged.

### Remaining

- The 2.5 to 3 ms above. The per-thread tables are the part a change could still reach
  (a compact block cache entry, an indirect table that the leader inherits from the
  translator's own runner); the rest needs one host thread until there is real concurrency,
  which is the thread-identity redesign described under "Evaluated and not done".
- A compile holds the space read lock for its whole duration, so a `mmap` on another thread
  sleeps behind it; a translator that snapshots the guest words it needs would let the two
  overlap.

## 24. M8a: race hunting with ThreadSanitizer and `ROX_THREADS_SHUFFLE` (2026-11-28)

§9 item 5, done: a TSAN build of rox with a rerunnable recipe, and a debug knob that widens
the runtime's race windows.

### The TSAN build: `tools/tsan/tsan.sh`

No nightly is needed. The pinned 1.90 ships `rust-src` and `librustc-stable_rt.tsan.a`, so

    RUSTC_BOOTSTRAP=1 RUSTFLAGS="-Zsanitizer=thread --cfg rox_tsan" \
      CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_PANIC=unwind \
      cargo build -Zbuild-std --target x86_64-unknown-linux-gnu --release -p rox-cli

builds an instrumented rox and std into `target/tsan` (the registry must be reachable once:
std's own dependencies are not in the offline cache; `panic=abort` needs `panic_abort` in
`-Zbuild-std`, so the script switches to unwinding). `tools/tsan/tsan.sh build | run ARGS |
guests [REPS] | tests [FILTER] | apps | summary` wraps it; reports land in
`target/tsan/logs` and `summary` groups them by their first rox frames.
`tools/tsan/suppressions.txt` holds the suppressions.

Three things had to change for rox to run under TSAN at all, each behind `cfg(rox_tsan)`
(registered in the workspace lints) and absent from a normal build:

- **Address-space reservation** (`rox-mem/src/host.rs`, `tsan_skip_mapped`). TSAN's shadow
  covers most of the address space and `HostSpace` bisected its reservation around it: two
  million failing `mmap` calls, 19 s per process. The TSAN build reads `/proc/self/maps` and
  probes only the gaps (50 ms).
- **Asynchronous signals.** TSAN wraps every handler and holds an asynchronous signal back
  until the thread's next intercepted libc call. rox blocks in raw syscalls and runs
  generated code, so a SIGCHLD or a forwarded guest signal never arrived (`sigchld` hung
  with every thread in the stub). Installing the handlers behind TSAN's back (`__sigaction`)
  deadlocks inside the TSAN runtime instead, when an instrumented handler interrupts it. So
  the build keeps TSAN's deferral, runs the held handlers at the dispatcher's safe point and
  after every blocking call (`hostproc::tsan_flush_signals`: one intercepted `strlen`), and
  a ticker thread kicks every guest thread every 3 ms (`parallel::tsan_ticker`). A late
  handler sees a stale context, so the safe-syscall rewind is replaced by the next tick.
  A welcome side effect: every guest runs under a steady rain of spurious kicks.
- `die_after_fork=0`: TSAN refuses new threads after a fork from a threaded process.
  A fork child of a threaded parent runs unchecked (TSAN turns itself off there).

What TSAN cannot see: generated code and the guest memory it touches (the litmus tests of
§9 cover those), fork children of threaded parents, and timing: guests that assert
promptness (`sigchld`, `cpu_itimers`) print a different line under the 3 ms tick.

### What TSAN found

Runs: the twenty thread guests of `tools/soak/guests.tsv` (plain, and again with
`ROX_THREADS_SHUFFLE=1`), the `threads`, `parallel_threads` and `parallel_regions` test
binaries, and `zstd -T4`, `xz -T4` and two busybox pipelines on 32 MB in the Alpine root.

| report | verdict |
| --- | --- |
| `T1::entry_profile_expired` read the shared profile budget word through a `Cell` while other threads charge it with `RunParams::profile_take` (an atomic `fetch_sub`) | **real, fixed**: the read is an atomic load. On x86-64 the plain load could not tear, so nothing misbehaved, but it was a data race on the one word every thread of a profile window shares. |
| the interpreter and the syscall layer read or write guest memory (`HostSpace::raw_copy_out/in`, `raw_store_shared`, `rox_mem::atomic`) while another guest thread writes it | **the guest's own race**, suppressed: 468 matches in one guest pass, all of the LL/SC fallback and cold-block kind |
| `rox_t1::kick` stores `CpuState::interrupt` and `indirect_base` atomically while the owner copies its whole `CpuState` (`create_thread`, `wait_blocked` saving and restoring the record, the leader's final copy in `parallel::run`) | **benign by protocol**, suppressed (1231 matches under the 3 ms ticker): a copy can lose or duplicate a kick, and the dispatcher clears the byte and re-reads every condition a kick announces before guest code runs again; `arm_indirect_base` re-arms the table at every entry |

With the suppressions every run above ends with 0 reports. The locks, the registry, the
world's stop protocol, the futex windows and the fork/exec paths produced none. Test
verdicts under TSAN are not all green and are not meant to be: the coop scheduler has no
flush point (coop guests that need an asynchronous signal time out), and promptness and
scaling assertions fail under the instrumentation.

### `ROX_THREADS_SHUFFLE=1`

`rox_linux_user::shuffle`: `point()` (acts once in 4), `warm()` (1 in 16) and
`hot()` (1 in 256) yield or sleep 0 to 200 µs. Off, each is one relaxed load of a static
byte, read once from the environment in `main`. `ROX_THREADS_SHUFFLE_SEED=<n>` seeds a
per-thread xorshift stream (seed, arrival order of the thread), so a seed reproduces each
thread's decisions, not the host's scheduling; `ROX_THREADS_SHUFFLE=<n>` makes the
dispatcher points n times denser. The points:

| where | kind |
| --- | --- |
| top of the dispatcher loop, before the kick acknowledgement | hot |
| after every syscall (the process lock was just released) | warm |
| before `World::lock` (process, translator) and before and after `with_translator` | point |
| `World`: between `in_call`/state stores and the generation load (`enter_call`, `enter_blocked`, `leave_blocked`), after the stop's CAS, after `kick_others`, after a park, after a stop ends, before the eviction loop | point |
| thread start (before and after `enter`), after `go_tx.send` in the creator, `retire`, `finish`, `hand_over` | point |
| the futex window (after `waiting` is stored, after the conditions were read) and between `enter_call` and the safe-syscall stub | point |

The last row is the window the stub exists for: a sleep there is ended by the kick signal,
and the stub's flag test then refuses the call.

`tools/soak/soak.sh --shuffle [SEED]` turns it on in every phase (a guest run gets
SEED + its ordinal, reported with a failure; `tools/compat/runner.py` and `guest-run.sh` pass
the two variables through sudo and `env -i`). The thread test binaries inherit the
environment, so `ROX_THREADS_SHUFFLE=1 cargo test -p rox-cli --test parallel_threads` runs
them shuffled; `shuffled_schedules_change_no_result` does it for four guests under three
seeds in every normal run.

### Shuffle results

No runtime bug fell out. `parallel_threads` (21), `parallel_regions` (4) and `threads` (9)
pass with `ROX_THREADS_SHUFFLE=1`. The soak, 24 minutes, parallel mode, on a host that ran
the TSAN test binaries beside it (load 20 and more): `tools/soak/soak.sh --rounds 2
--phases guests,stress --modes parallel --guest-reps 5 --guest-jobs 2 --shuffle 1000`:

| phase | pass | failures |
| --- | --- | --- |
| quiet guests | 195/200 | `futex_pingpong` 4 (no exit in 120 s), `kick_timed` 1 |
| stress guests | 477/480 | `futex_pingpong` 1, `kick_timed` 1, `cpu_itimers` 1 |
| stress compat (15 cases, twice) | 23/30 | `go-run` 2, `go-build-run` 2, `java-hello` 1, `java-xint` 1, `node-workers-http` 1, all timeouts |

Triage:

- `kick_timed` printed `pending=0`: **the guest's race**, not rox's. The main thread could
  send one more SIGUSR1 after the worker had unblocked the signal, and the handler ran twice
  (3 of 40 shuffled runs; possible on a real kernel). The guest now waits for the main
  thread to stop sending before it unblocks; 40 of 40 after.
- `futex_pingpong` and the compat timeouts are the knob's own cost under that load: the
  hang reports show every thread inside a shuffle `sched_yield`, each futex call passes six
  points, and a yield on a host at load 20 takes long. Alone (and with the one-in-four rate below) the same seeds take 4 s, and
  `go-run`, `java-hello` and `node-workers-http` pass shuffled (104 s, 19 s and 3 s against
  34 s, 13 s and 4 s plain). The stress timeouts themselves were not reproduced one by one.
  After this soak `point()` went from one in two to one in four.
- `cpu_itimers` (`prof while busy 0`): a thread asleep in a shuffle point burns no CPU, so
  the CPU-time timer fires late; the same known flake as under CPU starvation.

Single-thread gate (`ab.sh`, interleaved against main, `ROX_CODE_CACHE=0`): zstd 57/56, sh
247/248, xz 241/239, lua 250/250 ms on t1; zstd 58/59, sh 226/226, xz 250/254, lua 260/260
on t2. Within noise; the solo dispatcher has no shuffle point, and `sum 4 400` in parallel
mode is 0.30 s on both.

### Remaining

- TSAN for the coop scheduler: it needs the same flush point in its wait loop.
- `cargo xtask tsan` is a script, not an xtask job, and nothing runs it in CI; a nightly
  `tools/tsan/tsan.sh guests && tools/tsan/tsan.sh summary` is the obvious job.
- A shuffled stress soak on a quiet host, to tell the knob's slowdown from a real hang in
  the Go and Java cases with certainty.
- Shuffle points in the syscall layer's own waits (`thread.rs`, pipes, `wait4`) and in the
  coop scheduler; today the points are in `parallel.rs` and `world.rs` only.
- The kick-versus-copy suppression is by reasoning, not by construction: an `interrupt`
  byte outside `CpuState` (or a copy that skips the two fields) would make TSAN check it.

## 25. M8b: the cost of memory ordering — lazy STLR barrier, strict exclusives (2026-11-28)

### The lazy release barrier (default in parallel mode)

Until now the parallel configuration compiled every store-release as `xchg` (§4.2, §15):
always correct, and a full barrier (about 4 ns here) on every `STLR`, where native x86 code
pays a `mov`. RCsc only needs the store-load fence **between a store-release and a later
load-acquire of the same thread**, so the fence now runs there (05 §4):

- **`STLR*`/`STLUR*`/`STLLR*`/`STILP`/`STL1`**: the access stays a plain `mov`; one byte store
  ahead of it sets `CpuState::rel_pending` (`mov byte [rdi+306], 1`).
- **`LDAR*`/`LDLAR*`** (RCsc acquire): `movzx ecx, byte [rel_pending]; jrcxz +6;
  xchg [rel_pending], ch`, then the load. `xchg` with memory is implicitly locked: it drains
  the store buffer and clears the mark in one instruction (`ch` is zero after the `movzx`).
  `LDAPR*` (RCpc) emits nothing: a TSO load already is an acquire.
- Neither sequence writes EFLAGS (`jrcxz`, `mov`, `xchg`), so the flag bookkeeping of the
  templates is untouched, and rcx is a scratch register with nothing live between two guest
  instructions. The prefix is emitted by the main loop ahead of whatever template handles
  the instruction (scalar, pair, vector, helper), in blocks and in regions alike.
- **The mark is per thread and dynamic**, so nothing depends on how control reached the
  load: a block boundary, a chained exit, an indirect branch, a call or a return, a signal
  handler (it runs on the same host thread with the same `CpuState`) and a T0 step all see
  the mark the last store-release left. There are never more drains than store-releases.
- **Static shortcuts inside one straight-line run** (`Compiler::release_is_xchg`,
  `Compiler::mark_before`):
  - a scalar store-release that an RCsc load-acquire follows before the next branch (the
    `seq_cst` store-then-load, Dekker) is an `xchg` at once and sets no mark: the fence is
    certain to run, and one locked store costs less than a plain store plus a separate
    locked drain (4.0 ns against 6.1 to 6.8 ns measured). It clears the mark only when an
    earlier store-release of the same run set it;
  - a load-acquire whose nearest ordered predecessor in the run is another load-acquire, or
    a fenced store-release with the mark known clear, emits no test.
- **T0** (`rox-interp`): a store-release is followed by `Memory::barrier()` at once (T0 is
  the slow path and needs no mark), and an RCsc load-acquire drains a mark that translated
  code left. So every mix of tiers is ordered. Before this change T0 executed both as plain
  accesses, which was the same hole in the rare T0 fallback.
- **Kill switch**: `ROX_STLR=xchg` restores the old form (`T1Config::store_release_xchg`).
  `ROX_STLR=mov` emits no fence at all; it is unsound and exists to measure the other two
  and to show that the litmus tests can fail. Both bits are in `T1Config::fingerprint`;
  `CODEGEN_VERSION` is 41.
- Solo mode (one guest thread), coop mode and system mode are unchanged: `STLR` is a plain
  `mov` and `LDAR` a plain load there, as before.

Not done: clearing the mark at other locked instructions (CAS, SWP, `DMB`). It would save
a drain when a load-acquire follows a store-release with an atomic in between; the drain is
bounded by one per store-release either way.

### Litmus results

`crates/rox-cli/tests/memory_order.rs`: store buffering (SB) with RCsc accesses. Two host
threads per pair; each round the leader clears both cells, releases the follower through a
plain flag after a random delay of 0 to 63 loop iterations, and both run `STLR mine; LDAR
other`. Sequential consistency forbids both loads returning 0. The placements of the pair:

| placement | what sits between the store and the load |
|---|---|
| `same`, `narrow` | nothing (one block; `narrow` is `STLRB`/`LDARB`) |
| `direct`, `cond` | `B` / `CBNZ`: a block boundary and a chained exit |
| `indirect` | `BR x9` |
| `call`, `ret` | `BL` to the load / a `RET` from the store |
| `signal` | an undefined instruction; its `SIGILL` handler does the load |
| `sigret` | the store is in a `SIGTRAP` handler, the load after `sigreturn` |

| mode | rounds per placement and engine | `r0 = r1 = 0` |
|---|---|---|
| `ROX_STLR=mov` (no fence), T1 and T2 | 6 M (2 pairs x 3 M) | 60 000 to 260 000 (1 to 4%) on every branch placement |
| lazy (default), T1 and T2 | 40 M (2 pairs = 4 host threads x 20 M); 400 k for the two signal placements | **0** in all 18 runs, 562 M rounds in total |
| `ROX_STLR=xchg`, T1 and T2 | 6 M | 0 |

The two signal placements show 0 even without a fence: delivering a signal is a kernel
round trip, which serialises. They are covered structurally (the mark survives the frame
push and the return) rather than by timing. The short version (400 k rounds per placement,
both engines, default and `xchg`) runs in every `cargo test`; the 40 M one is `#[ignore]`.

`qemu-aarch64` 10.2 fails the same binary (74 000 of 2 M rounds on `same`): its TCG drops
the store-load barrier of `STLR`/`LDAR` on an x86 host.

T1 against T0 (`rox-t1/tests/atomics.rs`, `the_lazy_release_barrier_matches_t0`): 13
shapes (store alone, store then load, an earlier marked store, a load in the next block, a
mark handed in from an earlier block, `LDAPR`, both chain settings), registers, flags and
memory against T0, plus the final value of the mark; every width with live flags.

### Numbers

Microbenchmark, one worker thread plus one sleeping thread (so the parallel configuration
is on), 30 M iterations, best of 5, ns per iteration (T1; T2 is within 0.1 ns):

| loop body | `xchg` (before) | lazy (now) | `mov` (unsound floor) |
|---|---|---|---|
| `seq_cst` store (`STLR`) | 4.00 | **0.42** | 0.24 |
| `seq_cst` load (`LDAR`) | 0.29 | 0.34 | 0.28 |
| store then load (`STLR; LDAR`) | 3.98 | 4.02 | 0.29 |
| exchange lock + release-store unlock | 10.2 | **4.6** | 5.4 |
| 4 release stores, 1 acquire load | 16.4 | **6.9** | 0.81 |
| `pthread_mutex_lock/unlock` (glibc, LSE) | 16.1 | 16.2 | 15.6 |

A release store is ten times cheaper, a spinlock's unlock path twice; an acquire load pays
0.05 ns for the test; the Dekker shape costs what it did. glibc's mutex has no `STLR` (its
unlock is an atomic exchange), so it does not move.

Threaded workloads, this change's binary with `ROX_STLR=xchg` against the default, min of 5
(ms): `sum.c` 4 threads x 400: 293/291 (T1), 287/291 (T2). `zstd -T4 -10`: 43/42 (T1),
44/45 (T2); musl and zstd contain no `STLR`/`LDAR` at all.

The compat guests, T2, the same binary with `ROX_STLR=xchg` and without, interleaved, run
through `rox --rootfs` on the compat images (the harness clears the environment). The host
was shared and busy (load 10 to 60 on 10 cores during these runs), so both the wall time
and the CPU time (user + system of the whole process tree) are given, as ranges:

| case | `xchg` | lazy |
|---|---|---|
| java-hello (`javac` + run), wall s, 4 quiet rounds | 3.77 to 4.02 | 3.77 to 3.96 |
| java-hello, CPU s, 9 rounds | 5.14 to 5.73 | 5.13 to 6.00 |
| go-run (`go run`, cold cache), wall s, 2 quiet rounds | 22.4, 23.2 | 28.7, 21.1 |
| go-run, CPU s, 5 rounds | 53.4 to 58.3 | 53.9 to 56.7 |
| node-workers-http, harness wall s, 3 rounds | 2.14 to 2.60 | 2.03 to 2.48 |

(The node row is `tools/compat/run.sh --engine t2 -j 1` with an `xchg`-default build
against this one; all three cases pass there in both forms.) No difference outside the
noise: these guests are dominated by start-up, translation and the kernel, not by release
stores. The gain is where the microbenchmark says it is, in code that publishes with
release stores or unlocks with one (Go's `atomic.Store`, C++ `seq_cst`/`release` stores,
spinlocks, RCU-style publication), and nothing measured got slower.

Single-threaded gate (`ab.sh 5`, main/this, ms): zstd 57/56 and 59/60, sh 247/245 and
229/230, xz 239/243 and 246/249, lua 253/249 and 256/252 (T1 and T2). Solo code is
byte-identical apart from the version bump.

### Strict exclusives (`ROX_STRICT_EXCLUSIVE=1`, opt-in)

The default store-exclusive is `lock cmpxchg` against the value the load-exclusive read
(§4.1), which succeeds when the word went A, B, A in between. With the knob on:

- `T1Config::strict_exclusive` gives exclusives and LSE atomics no template, so the
  translator refuses them and the dispatcher runs each one in T0 (blocks and regions).
- T0 (`rox-interp/src/strict.rs`) keeps 4096 write generations, indexed by a hash of the
  16-byte reservation granule; the low bit of an entry is its lock. A load-exclusive
  samples the granule's generation into `CpuState::exclusive_gen` (new, in the padding
  after `pstate_ext`; no other offset moves) before it reads memory. A store-exclusive
  locks the entry, fails when the generation moved, otherwise does the usual
  compare-and-exchange and moves the generation when it stored. Every LSE atomic (CAS,
  CASP, SWP, LD*/ST*, LSE128) runs under the entry's lock and moves the generation.
- So a store-exclusive fails after **any atomic or exclusive store** to its granule by any
  thread, whatever the value. Two granules sharing an entry only cause a spurious failure,
  which LL/SC loops retry.
- **Not covered: a plain `STR` from another thread that puts the old value back.**
  Translated plain stores are raw host `mov`s; seeing them needs a generation bump in every
  store template (scalar, pair, vector, SVE, MOPS) and in every syscall that writes guest
  memory. A plain store that changes the value is still caught by the compare-and-exchange.
  Lock-free structures that depend on LL/SC to defeat ABA update the word with atomics on
  every side, which is the covered case.
- Cost: a dispatcher exit and a T0 step per atomic, and the block around it is not
  translated as one piece. Uncontended `pthread_mutex_lock/unlock`: 17 ns to 850 ns per
  pair (T1); an exchange spinlock: 5.6 ns to 144 ns. Debugging and conformance only.

Test (`memory_order.rs`): thread A does `LDXR`, hands over through plain flags (no syscall,
which would clear the monitor), thread B writes 9 then 5 back with `SWPAL` or with its own
`LDXR/STXR`, and A's `STXR` runs. Off: 500 of 500 store (T1, T2 and the interpreter; qemu
does the same). On: 0 of 500, and an undisturbed pair afterwards still stores. A second
test keeps exact counts for C11 atomics plus a hand-written LL/SC increment from four
threads in strict mode.

### What is default, what is opt-in

| | default | switch |
|---|---|---|
| lazy release barrier | on with parallel threads | `ROX_STLR=xchg` (old form) |
| strict exclusives | off | `ROX_STRICT_EXCLUSIVE=1` |

## 26. Lock contention: measured, and what was cheap to remove (M8c, 2026-11-28)

§23 ended with 330 host futex calls for a short `zstd` and the guess that the space lock was
behind them. This section measures every lock on the threaded workloads, removes the waits
that were cheap to remove, and says what is left and why.

### The measurement: `ROX_LOCK_STATS`

`rox-cli/src/lockstat.rs`. `ROX_LOCK_STATS=1` prints a table on stderr when a process ends;
any other value is a file the table is appended to (one table per process of a guest that
forks). Off, it costs one relaxed load per acquisition. On, an acquisition is *contended* when
a first `try_lock` fails, and its wait is the time until the lock is held. The table has

- one line per lock (`process`, `translator`, `space.read`, `space.write`, `lookup.read`,
  `lookup.write`, `peers`): acquisitions, contended acquisitions, total wait;
- one line per call site that waited (`site=parallel.rs:LINE`, `#[track_caller]`);
- the holders' side, which is what says whom the waiters wait for: per call site, how long
  the translator lock was held (`hold=parallel.rs:LINE`), and per syscall number, how long
  the process lock was held (`hold=syscall:NR`);
- the counters of the changes below (`busy_interpreted`, `snap_discards`, `fast_clock`).

### What the locks looked like (main v23212)

Waits summed over all threads and processes, `tools/compat` cases on T2 (`go-run` is 111
processes and about 20 s of wall time, `java-hello` 3.5 s, `node-workers-http` 1.1 s):

| Case | process | translator | space.read | space.write |
|---|---|---|---|---|
| go-run, contended / wait | 364 404 / 34.7 s | 60 691 / 20.0 s | 44 092 / 0.80 s | 57 697 / 7.5 s |
| java-hello | 3 633 / 0.41 s | 22 039 / 1.83 s | 6 136 / 0.04 s | 7 196 / 0.34 s |
| node-workers-http | 684 / 0.30 s | 8 962 / 1.41 s | 539 / 0.01 s | 676 / 0.06 s |
| py-threads-asyncio | 26 / 1 ms | 17 / 17 ms | 44 / 0.3 ms | 57 / 2 ms |
| redis-roundtrip | 2 / 1.5 ms | 1 / 0.1 ms | 0 | 1 / 0 |

`make -j` and `nginx` never enter the parallel runtime (they fork, they do not create
threads), so they have no table. Who was waiting for whom:

1. **Every syscall took the space lock for writing**, around the dispatch and again around
   the checkpoint after it, and so waited for every sibling that was reading guest memory: a
   block compile (the read lock for the whole compile), a tier-up window, an interpreted
   cold block. The thread held the process lock while it waited, so its siblings' syscalls
   queued behind it: most of the process lock's wait was this, not the syscalls themselves.
2. **After every syscall that writes guest memory, a guest with watched (writable) code took
   the translator lock** to compare the watched words (`with_translator` after
   `syscall_writes`), again holding the process lock: 5.7 s of waiting in `go-run`, 0.35 s in
   `java-hello`. `rt_sigreturn` had no entry in `syscall_writes`, so it compared every watched
   block: 200 µs per call in `go-run`.
3. **`mprotect`, `munmap` and `mmap` re-read the writability of every watched block**
   (`CodeGuard::refresh_pages`) under the translator and process locks: 156 µs per call with
   HotSpot's hundred thousand watched blocks, 0.35 s of a 3.5 s run with every other syscall
   waiting.
4. **`clock_gettime` was 93% of the process lock's acquisitions in `go-run`** (1.86 M of
   2.0 M; 65 k of 68 k in `java-hello`): half a microsecond each, but every one queues behind
   whatever a sibling's syscall is doing.
5. **The block compile itself**: 2.4 M compiles hold the translator for 25 s in `go-run`
   (10 µs each), 182 k for 1.9 s in `java-hello`. Every thread that needs a block waits for
   the one that is compiling.

`read`, `write`, `pread` and `pwrite` are not on the list: 10 646 reads held the process lock
for 0.2 s in all of `go-run` (18 µs each, the host call included), 9 107 writes for 73 ms,
and `java-hello` makes 300 of them. The lock split §6.1 planned for them (resolve the
descriptor under a short lock, make the host call outside) would remove none of the waits
above, and it needs a reference on the host file to be safe against `close`/`dup2`. It was
not done; the cheap split that the numbers asked for is item 4.

### What changed

- **Syscalls that keep the memory map take the space lock for reading** (`keeps_map`,
  `SpaceGuard` in `parallel.rs`). The lock protects the VMA table; a handler that does not
  map, unmap or re-protect only copies bytes, like a store in generated code. The list is
  positive (I/O, descriptors, clocks, signals, sockets, `wait4`...); the mapping calls,
  `execve`, `clone`, `prctl`, `ioctl`, `io_uring`, SysV and anything unlisted keep the write
  lock. The claim is checked on every call: `HostSpace::map_generation` (bumped by every VMA
  or permission change) must be unchanged when a shared guard is dropped, otherwise
  `rox: internal: syscall N changed the memory map under the shared space lock` is printed
  once (the output-comparing tests then fail). `ROX_SHARED_SPACE=0` is the old behaviour.
- **A checkpoint with nothing to deliver takes the read lock** (`Syscalls::checkpoint_is_quiet`:
  no frame to restore, nothing queued or forwarded). Only a delivery can map the
  `rt_sigreturn` trampoline page. A signal the host handler forwards after the check stays in
  the handler's record for the dispatcher's next ordinary checkpoint
  (`Syscalls::quiet_checkpoint`), so the quiet one cannot turn into a delivery.
- **A block compile no longer holds the space lock** (`SnapMem`). The translator reads guest
  code through a view that, on a miss, copies a run of up to 32 instruction words under a
  short read lock and serves every later fetch from the copy; data reads are copied the same
  way. After the compile, under one short read lock: the new blocks are watched
  (`CodeGuard::sync_blocks`, which also marks the summary below), then every byte the
  translator was given is compared with memory, with the access check it was read with
  (`SnapMem::still_valid`). A write, an unmap or a permission change that raced the compile
  fails the comparison: every block the compile produced is invalidated and the compile is
  repeated; after two such rounds it is made with the lock held, as before. So an `mmap` on
  another thread waits for at most 32 fetches, not for a compile. The tier-up window
  (`finish_window`) and the code-cache replay still hold the read lock: their code is
  written against `&HostSpace`, and after the first item they only delay the mapping calls.
- **A lock-free summary of where watched code is** (`smc::may_be_watched`): one bit per
  hashed 2 MiB granule that has held a watched word, set before the watch reads its words,
  cleared only when the guard is cleared. A syscall that wrote a known range with no bit
  skips the comparison and the translator lock. `syscall_writes` knows more calls
  (`rt_sigreturn`, `epoll_pwait`, `epoll_ctl`, `ppoll`, `pipe2`, `sigaltstack`, `wait4`,
  `recvfrom`, the socket and metadata calls that write nothing).
- **`CodeGuard::refresh_pages_in`**: `mprotect`, `munmap`, `madvise` and `mmap` name the
  pages they changed, so only the cached writability of those pages is dropped and only the
  watched blocks that start there (and the regions) are looked at again. A failed `mmap`
  looks at nothing. The comparison of watched words now runs *before* the refresh: a watched
  block whose page was just unmapped is invalidated (before, the refresh forgot its watch
  first and the block kept running code that no longer existed).
- **`clock_gettime` without the process lock**: the host clock and a 16-byte store through
  `ParMem`. Not taken under `--strace`, once the process has made a `prctl` or `seccomp`
  call (a filter must see every call; `Shared::gated`), or when the timespec lies where
  watched code may be. Signals are not looked at on this path; the dispatcher's own checks
  deliver them.
- **A thread that finds the translator busy interprets its block instead of sleeping**
  (`BUSY_SKIPS` = 64 visits in a row, then it waits; `ROX_BUSY_INTERPRET=0` always waits).
  Not with watched code, where every interpreted store costs a comparison under the same
  lock; so this helps the Go toolchain's unwatched phases and `zstd`/`xz`, not a JIT guest.
- **A fetch fault at a block's first instruction** went out as a fatal `T1 compile at ...`
  error when the PC was translated on its first visit (any guest with watched code,
  `ROX_T1_COLD=1`); the parallel dispatcher now lets T0 raise the guest's `SIGSEGV`. The solo
  dispatcher in `lib.rs` still has the fatal form.

Correctness of the snapshot compile, in the terms of §6.1: a mapping call still changes the
map under the write lock and invalidates afterwards under the translator. A translation that
read the old bytes before the change now also fails its own comparison (it used to be
impossible, the compile held the lock; now it is detected). A syscall under the shared lock
that writes code a *region* compile is reading is in the position a store from generated code
has always been in: the region's watch records the words it finds when it is registered.
Guests announce code changes with `IC IVAU`, which is what invalidates in that case.

### After

Same cases, same host (10 cores, shared, load 10 to 18 during these runs, so the absolute
waits move by a factor of two between runs; the acquisition and contention counts do not):

| Case | process | translator | space.read | space.write |
|---|---|---|---|---|
| go-run, contended / wait | 26 167 / 8.0 s | 10 397 / 33.9 s | 1 784 / 0.43 s | 1 097 / 0.88 s |
| java-hello | 319 / 0.33 s | 1 482 / 1.59 s | 60 / 0.01 s | 6 / 0.003 s |
| node-workers-http | 234 / 0.21 s | 2 957 / 1.26 s | 101 / 0.003 s | 20 / 0.0002 s |

- The space lock is gone from the picture: `space.write` is taken 50 k times in `go-run`
  instead of 3.85 M, and contended 1 097 times instead of 57 697.
- The process lock is taken 239 k times in `go-run` instead of 2.01 M (the clock), and waits
  a quarter as long. `mprotect` and friends hold the translator for 24 ms in `java-hello`
  instead of 348 ms.
- The translator lock is what is left, and it is the compile: the holders' table is one line,
  the block compile (41 s held in the loaded `go-run` run, 2.0 s in `java-hello`). Its waits
  did not shrink in `go-run` because the threads that used to queue on the process lock now
  reach the translator.

The short runs of §23 on a quiet host, three runs each: contended acquisitions / total wait
in ms per lock, and the host futex calls of the whole run (`strace -f -c`; 330 in §23):

| Run | | process | translator | space.read | space.write | futex calls |
|---|---|---|---|---|---|---|
| `zstd -16` (one worker) | main | 3 to 5 / 0.1 to 1.4 | 15 to 27 / 1.2 to 2.5 | 11 to 13 / 0.5 to 2.9 | 10 to 12 / 0.9 to 1.4 | 287 to 316 |
| | now | 6 to 9 / 0.4 to 1.0 | 5 to 6 / 0.3 to 0.6 | 3 to 5 / 0.1 | 0 to 2 / 0.02 | 128 to 133 |
| `zstd -16 -T4` | main | 7 to 11 / 0.3 to 0.5 | 25 to 54 / 1.5 to 4.0 | 19 to 24 / 1.1 to 2.5 | 15 to 24 / 0.5 to 1.0 | 383 to 441 |
| | now | 10 to 16 / 0.9 to 1.5 | 11 to 12 / 0.9 | 3 to 6 / 0.1 to 0.3 | 1 to 4 / 0.03 to 0.1 | 189 to 211 |
| `xz -6 -T4` | main | 5 to 8 / 0.2 | 23 to 28 / 1.4 to 1.8 | 86 to 99 / 1.3 to 1.5 | 107 to 119 / 4.6 to 4.8 | 745 to 795 |
| | now | 1 to 4 / 0.03 to 0.07 | 8 to 11 / 0.7 to 1.4 | 2 to 4 / 0.05 to 0.5 | 0 | 45 to 58 |

The futex calls are down by half (`zstd`) to a factor of fifteen (`xz -T4`). The wall time of
these runs did not move outside the noise of the host, which says that the 0.5 ms §23 put on
the futexes was about right. Minimum of 15 interleaved runs, main / this change, ms:

| Run | T1 | T2 |
|---|---|---|
| `zstd -16 -T4` | 59.5 / 57.4 | 64.7 / 63.1 |
| `zstd -16` | 56.3 / 55.2 | 59.2 / 61.4 |
| `xz -6 -T4` | 253.5 / 255.7 | 265.7 / 261.7 |
| `xz -9 -T4` | 266.7 / 270.8 | 271.8 / 269.3 |

Wall time, interleaved with main's binary, `tools/compat/run.sh --engine t2 -j 1` (seconds,
the harness included; the host was loaded, the pairs are in order):

| Case | main | this change |
|---|---|---|
| go-run | 27.0, 34.0, 33.3 | 23.0, 31.1, 29.4 |
| java-hello | 6.6, 7.0, 6.4, 6.2 | 6.0, 5.1, 7.1, 6.2 |
| node-workers-http | 2.7, 2.0, 1.8, 2.3 | 2.7, 1.7, 2.0, 1.8 |

Single-threaded programs do not enter the parallel runtime (`ab.sh`, main / this change, ms,
T1 and T2): zstd 57/56 and 62/59, sh 249/247 and 230/230, xz 259/256 and 264/263, lua 254/253
and 259/262.

### Tests

`rox-cli/tests/parallel_locks.rs`, guests in `tests/guests/par/`:

- `snap_race.c`, rewrite: a sibling rewrites a function while its first translation is in
  flight. `ROX_TEST_SNAP_DELAY=<pc>:<ms>` (a test hook) pauses the translation of that PC
  between the compile and the comparison, so the change lands exactly there; the caller then
  runs the new code, and `snap_discards` is at least 1 (T1; on T2 the tier-up may drop the
  changer's warmed blocks, so only the output is checked).
- `snap_race.c unmap`: the same with `munmap`. The mapping call does not wait for the
  translation, the block is discarded, the caller takes `SIGSEGV`, a second call faults too,
  and new code mapped at the same address runs as itself.
- `map_io_stress.c`: file, pipe, clock and descriptor calls on five threads next to two
  threads that map, protect, `MADV_DONTNEED` and unmap and one that maps, runs and unmaps
  fresh code; every thread checks what it reads, no `rox: internal` line appears, the clock
  calls take the lock-free path, and `ROX_SHARED_SPACE=0 ROX_BUSY_INTERPRET=0` agrees.

### Remaining

- **The translator lock.** One thread compiles at a time. The next step is a compile that
  holds the lock only to reserve cache space and to publish (per-thread code buffers, or a
  compile into a private buffer that is copied in), which `SnapMem` is half of: the compile
  no longer needs the space lock, it still needs the translator's tables.
- A guest with watched code waits for the translator instead of interpreting, and each of
  its interpreted stores compares every watched block (`check_watched`); the summary could
  bound that comparison to the stored range.
- The tier-up window and the code-cache replay hold the space read lock for their duration
  (`tier.rs` and `xcache.rs` take `&HostSpace`); they delay only the mapping calls now.
- `read`/`write` outside the process lock: not asked for by any workload measured here.
- `clone` holds the process lock for 4.7 ms per call in `go-run` (840 calls, 3.9 s): the
  stop-the-world fork of §18. A `vfork`-style child that does not stop the world would
  remove it.

## 27. Translating at the same time, and what a fork child pays (wave 12, 2026-12-02)

§26 left the translator lock as the one lock that still mattered: one thread compiles at a
time, and the others sleep. This section takes the emission out of the lock, makes the
remaining waits spin instead of sleep, and removes a millisecond of table clearing from every
fork child of a threaded guest.

### Where a block's translation spends its time

`javac Hello.java` (the `java-hello` case without the run; 136 k blocks translated, 2.4 s of
wall time, the JVM's compiler and GC threads next to the main thread), timed inside
`T1::compile` with the lock held throughout, as on main:

| Part of one translation | Share | Needs |
|---|---|---|
| decode, flag analysis, eager callee, bookkeeping | 38% | the translator's tables (decode cache, flag memo, chain map) |
| emission (`Compiler::compile`) | 43% | nothing but its inputs |
| publication (`publish_compiled`) | 19% | the cache allocator, chain map, pool, metadata |

8.6 µs per block in all. The waiters, though, wait 77 µs on average (20 680 contended
acquisitions, 1.63 s): a waiter sleeps in the host futex, and on this host a sleeper is not
back on a CPU for tens of microseconds, by which time the lock has been taken and given back
several times.

### What changed

- **Three-step translation** (`rox-t1/src/compiler/job.rs`). `T1::compile_prepare` does
  everything `T1::compile` does before the emitter runs and returns a `CompileJob` that owns
  copies of the emitter's inputs (the instruction list, the successors' flag needs, the paired
  callee's entry, the configuration, the shared-sequence addresses, the profile slot).
  `CompileJob::emit` runs the emitter into a private buffer and needs no translator.
  `T1::compile_finish` publishes the block exactly as `compile` would. The parallel
  dispatcher (`Ctx::lookup`) holds the translator lock for the first and the last step only.
  `ROX_PAR_COMPILE=0` translates with the lock held, as before.
- **A job can go stale.** `T1::job_gen` moves whenever something a prepared job may depend on
  goes away: a block is dropped (an invalidation, a region that takes over a PC, a reset, a
  cache change), the configuration changes, a profile window opens or closes. The dispatcher
  adds its own stamp (the cache-flush count and the drop epoch). A stale job publishes
  nothing and the thread translates again, that time with the lock held, so it cannot go stale
  twice. Blocks that *other* threads publish meanwhile do not make a job stale: a translation
  depends on other blocks only through its paired callee's entry (which only a drop removes)
  and through the chain map, which the publication reads itself. A sibling that translated
  the same PC meanwhile wins; the duplicate is dropped before it reaches the cache.
- **The profile slot is taken at preparation** (`EntryProfile::take_shared_slot`). The slot
  number is baked into the emitted counter, so two jobs emitted at once must not share the
  "next" one. (Comparing the slot at publication instead made 39% of the emissions of an
  eight-thread warm-up stale while a window was open.) A job that is thrown away leaves its
  slot without a block.
- **The cold-stub pool is not read by the emission.** The emitter gets an empty pool, so every
  pooled exit is left pending and the publication points it at the entry the real pool has
  or makes. The bytes are the same (`rox-t1/tests/compile_job.rs` compares whole cache
  images).
- **The snapshot check of §26 brackets both locked steps.** Callees that the preparation
  translated whole are watched and compared before the lock is released (another thread may
  pair with them at once); the block itself is watched and compared after its publication,
  as before.
- **Only when somebody waits.** A job costs two more lock operations and a copy of the
  emitter's inputs, which is pure loss while one thread translates alone (most of the 111
  processes of a Go build, most of the time). `Shared::contention` counts the lookups that
  found the lock taken; a thread emits outside the lock only when the count moved since its
  own last translation. `ROX_PAR_COMPILE=always` skips the test (the tests use it).
- **One emission per PC.** Threads that run the same code reach the same new PC together
  (three `node` workers running one script: 51 k of 127 k emissions were second copies).
  `Shared::emitting` lists the PCs being emitted; a thread that needs one of them waits for
  the block (`Ctx::await_emission`: it spins on the lookup mirror for at most 100 µs,
  `ROX_EMISSION_WAIT_US`, passing safe points) and translates with the lock held if the
  block does not come. The duplicates fell to 29. A guest without watched code interprets
  the visit instead of waiting, as it does when it finds the translator busy (§26): the Go
  toolchain reached a block a sibling was emitting 330 k times in one build.
- **`World::lock` spins before it sleeps**, for up to 30 µs (`ROX_LOCK_SPIN_US`; the first 64
  attempts as before, then the clock is read every 16th attempt). With the lock held for 3
  to 5 µs at a time, a waiter that spins through a typical hold has the lock an order of
  magnitude sooner than one that sleeps. The bound adapts per thread: a spin that ends in a
  sleep halves it (down to 2 µs), a spin that gets the lock doubles it again, so that on a
  host with more runnable threads than CPUs, where the holder is often not running, waiters
  go to sleep almost at once. §23 tried a longer spin *count* for `zstd` and found nothing;
  the difference here is a guest that contends twenty thousand times.
- **A dirty indirect table is given back, not cleared** (`rox-t1/src/dispatch.rs`,
  `zero_table`). A thread's table is one MiB of which it uses a few pages; flushing it wrote
  every byte. `MADV_DONTNEED` on the whole pages costs one system call. A new table is made
  the same way (uninitialised memory, then the `madvise`) instead of with `calloc`, which
  only gives untouched pages while glibc still serves a megabyte with a fresh mapping: after
  the first table is freed it does not, and every later table was cleared by hand.
- **The tables of an ended guest thread are kept for the next one** (`Ctx::recycle`, at most
  16 sets): the runner with its indirect table, and the private block cache.

### A fork child of a threaded guest

§26 read "`clone` holds the process lock for 4.7 ms" off the lock table of `go-run`. The table
adds up every process, and nearly all of that hold is in the *children*: a fork child comes
back from the host `fork` holding its own copy of the lock and rebuilds its translator before
it runs. The parent holds its lock for 0.2 ms per fork (196 µs, 300 forks with four idle
siblings), and a thread-creating `clone` for 12 µs (the host thread is started before the lock
is taken, §21). The child's 3 ms were:

| Step in the child | Before | Now |
|---|---|---|
| `reset_for_process`: a new `T1` | 0.63 ms, of which 0.45 ms the new runner's table: `calloc` clearing one MiB of copy-on-write heap | 0.11 ms |
| `ensure_polls`: discard, `reconfigure` (a second new `T1`) | 0.70 ms, the same table again | 0.02 ms |
| `sync_epoch`: flush of the thread's own runner | 0.5 ms, clearing the inherited table (256 page copies) | 0.02 ms |

(A fixed `M_MMAP_THRESHOLD` would have made `calloc` lazy again without touching the table
code. Measured and rejected: at 128 KiB `javac` lost 8% of wall time and gained 0.15 s of
system time, to mappings made and unmapped for every large temporary.)

### Numbers

The host is the shared ten-CPU VM with a load of 5 to 15 from other work during all of this
(three stray test processes from earlier sessions hold a CPU each), so every figure is an
interleaved comparison with main's binary (v23382), code cache off, wall-clock seconds as
median / minimum, and the CPU time of the whole process tree.

| Workload | main | this change | CPU, main to now |
|---|---|---|---|
| `javac Hello.java` (7 runs, load 4 to 5) | 2.34 / 2.27 | 2.01 / 1.96 | 3.5 to 4.1 s |
| `javac Hello.java` (11 runs, load 12 to 14) | 2.85 / 2.64 | 2.48 / 2.17 | 4.0 to 4.4 s |
| `java Hello` (four threads, 7 runs) | 0.708 / 0.684 | 0.583 / 0.552 | 0.83 to 0.92 s |
| `node w.js` (three workers and an HTTP round trip, 9 runs) | 1.017 / 0.995 | 0.946 / 0.929 | 1.29 to 1.97 s |
| `go run m.go`, empty build cache (111 processes, 3 runs, load 4 to 6) | 16.90 / 16.87 | 16.00 / 15.99 | 48.3 to 55.7 s |
| the same, load 6 to 10 | 18.04 / 18.02 | 16.13 / 16.13 | 48.6 to 55.1 s |

(The Java, Node and Go trees of `tools/compat`, run without the harness: `rox --rootfs
~/.cache/rox-compat/rootfs/<image> --no-default-binds --bind /dev --bind <dir>:/tmp`, which
needs no `sudo`.)

What each part gives, `javac`, 9 runs each, median: main 2.39; emission outside the lock but
sleeping waiters (`ROX_LOCK_SPIN_US=0`) 2.58, *slower* than main, because a translation now
takes the lock twice and each contended acquisition is a sleep (56 k contended acquisitions
instead of 20 k); spinning waiters with the lock held throughout (`ROX_PAR_COMPILE=0`) 2.18
to 2.38; both 2.03 to 2.13. `go run` (2 runs each, s and CPU s): main 17.26 and 48.9; jobs
without the spin 16.94 and 50.3; a 5 µs spin 16.59 and 51.4; the spin with the lock held
throughout 16.47 and 50.5; the default 15.89 and 55.3. With every translation done
as a job, the lock is held for 0.53 s (preparations) plus 0.38 s (publications and the
snapshot checks) of a `javac` run instead of 1.17 s; with the default, which makes a job
only when a waiter was seen, 40 to 50% of the translations of `javac` and `node` are jobs.

The price is CPU time: a waiter that spins is a waiter that runs. 10 to 15% for the JVM and
the Go toolchain (the Go build contends for the translator a million times, summed over its
processes, and buys 5 to 10% of wall time with 13% more CPU time), 50% for the `node` case,
whose three workers run the same script and so wait for each other's blocks 46 k times in
one second. `ROX_LOCK_SPIN_US=0` and `ROX_PAR_COMPILE=0` give the old behaviour, a smaller
`ROX_LOCK_SPIN_US` a point in between; the per-thread bound keeps the spin short when it
does not pay.

Thread and process creation, `thr.c` (create and join one thread at a time; fork and wait;
`posix_spawn` and wait; "+4" with four idle sibling threads, which is what puts the process
in the parallel runtime), microseconds per operation, median of 5:

| | main | this change | native x86-64 | coop |
|---|---|---|---|---|
| thread create + join | 183 | 184 | 38 | 13 |
| thread create + join, +4 | 179 | 177 | 46 | |
| fork + wait, +4 | 3253 | 1428 | 141 | |
| `posix_spawn` + wait, +4 | 5403 | 3666 | 347 | |
| fork + wait, single-threaded | 847 | 852 | | |

`clone` holds the process lock for 12 µs when it makes a thread and for 0.2 ms when it
forks (the parent's side); both were under the 0.5 ms target already, the child's side was
not.

Single-threaded programs (`ab.sh`, T2, medians of 11 to 31 runs, main / this change, ms): xz
245 / 248, zstd 56 / 56, lua 254 / 252, sqlite 252 / 250, sh 344 to 350 / 343 to 350 (a
build with only the indirect-table change reverted measures the same). `zstd` in coop and in
parallel mode, same binary: 55 / 56 (main: 55 / 57).

Verification: the workspace tests in both modes, `tools/e2e.sh` 60/0 in both modes, the
compat cases `go-run`, `java-hello`, `node-workers-http`, `py-multiprocessing` and
`py-threads-asyncio` on t2, t2+coop and t1, TSAN (`tsan.sh guests`, `apps`: no report; the
two promptness guests print their TSAN line, §24; one run reported the statistics counters
written by a thread's `Ctx::retire` while the leader copies them at the process's end, which
is older than this change and only miscounts), and a 17-minute soak (`soak.sh --rounds 2
--phases guests,compat,stress --modes parallel,coop`, load 13 to 18): 720 of 720 quiet runs
and 2964 of 2964 stress runs passed in both modes.

### Tests

- `rox-t1/tests/compile_job.rs`: the three steps leave a cache image identical, block for
  block and byte for byte, to the one `compile` leaves (default configuration and with
  back-edge polls; a paired call, a loop, a return); a job prepared before a block was dropped
  publishes nothing and allocates nothing; the second of two jobs for one PC returns the
  first one's block; a refused block is refused the same way.
- `rox-cli/tests/parallel_locks.rs`, `threads_translate_at_the_same_time` (guest
  `par/warmup.c`): eight threads call 4096 distinct functions, each starting at a different
  one; every thread computes what one thread computes on T1 and T2, with the cold-visit
  threshold and with `ROX_T1_COLD=1`; `par_compiled` is at least 1000, at most a tenth of
  the emissions are stale, and `ROX_PAR_COMPILE=0` gives the same answer with none.
  The guest is in `tools/soak/guests.tsv` (both modes).
- The snapshot races of §26 (`snap_race.c`) now run through the three steps.

### Remaining

- **The preparation and the publication** are what the translator lock is held for now: the
  decode and the flag analysis (38% of a translation) read and extend tables every block
  shares. A per-thread decode with a shared, read-mostly flag memo would take most of that
  out as well; the publication (19%) needs the cache allocator and the chain map.
- **The tier-up** (`finish_window`, a region compile) and the code-cache replay still hold
  the translator lock for milliseconds at a time.
- **The spin costs CPU time** (above). A waiter cannot tell a holder that is running from one
  that was descheduled; the adaptive bound is the only defence.
- **Thread creation is 180 µs against 40 natively**, and none of it is the lock: the host
  thread is created, reports its tid, and is told to go, two wake-ups before the guest's own
  `clone` returns, then the guest's stack `madvise` and the join. A parked spare host thread
  (its tid known in advance) would remove the first wake-up; it has to keep every signal
  blocked while parked and be forgotten across fork. Not done.
- **A fork child** still pays the host `fork`, a code cache of its own, and a 256 KiB
  `calloc` for the profile table.
- **The 1 to 2 ms a lightly threaded short run pays** (`zstd`, §23) needs one host thread
  until there is real concurrency: unchanged.
- **The shuffled-soak timeouts of `go` and `java` cases** (§24) were not looked at.
- `rox-cli/tests/parallel_threads.rs`: `shuffled_schedules_change_no_result` built its guests
  into the directories other tests of the binary use (and remove); under load one of them
  then ran a half-written or missing file. It builds into directories of its own now.
