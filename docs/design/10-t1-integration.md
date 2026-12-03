# 10 — Wiring T1 into the Linux-user runner

Status: design note for the next wave. T1 (crates/rox-t1) is implemented and tested against T0
(52 tests) but deliberately not yet reachable from the CLI. This note records the exact
prerequisite and the intended integration, so the next team does not rediscover it.

## 1. The blocker: VmSpace is not identity-mapped

T1 assumes user-mode identity mapping: a guest address is a host address, so a translated
`ldr x0, [x1]` is one host load and no helper call is needed. The current
`rox_mem::VmSpace` is a sparse page table of boxed heap pages: guest addresses are not host
addresses. Pointing T1 at the current `load_elf`/VmSpace result would make generated code read
and write rox's own heap at arbitrary guest-numeric addresses. It would usually crash, and when
it did not it would corrupt the emulator.

## 2. Identity-mapped address space

Add an identity-mapped `Memory` implementation (design 05):

* At process start reserve the guest zone `[64 KiB, 2^47)` with `PROT_NONE|MAP_NORESERVE`.
  With the zone reserved, no host allocation can land in guest space.
* `map_fixed(gpa, len, perms)` does `mmap(MAP_FIXED|MAP_ANONYMOUS|MAP_PRIVATE)` at the guest
  address (or `MAP_FIXED_NOREPLACE` where available), records the VMA, and returns the same
  address to the guest. `munmap`/`mprotect`/`brk` mirror the VMA table.
* File-backed mappings map the file at the guest address (read-only snapshot first; shared
  writeback later).
* The runner keeps the VMA table for `/proc/self/maps`, fault classification and
  invalidation; the `Memory` trait implementation just checks the VMA (or, on the fast path,
  trusts the identity mapping and lets the host fault for genuinely unmapped pages).
* The ELF loader must fill segments through this memory implementation. Either generalise the
  loader over `Memory` or add an identity-specific path that copies at the identity address.
* Keep `VmSpace` for T0 tests, sandboxed experiments and non-identity mode.

The zone reserve, page size and VMA bookkeeping already exist in `rox-mem`; the new part is
host-backed pages at guest addresses plus the loader path.

## 3. Dispatcher

After identity mapping:

1. `T1::compile(&mut cache, state, mem, pc, persona)`.
2. `Ok(block)`: call `run_block`; loop on `BlockExit::NextPc`.
3. `Err(T1Error::Unsupported { .. })`: run T0 (`rox_interp::step`) for one instruction or one
   block, then retry T1 at the new pc. Never emit partial code for an unsupported unit.
4. `BlockExit::Syscall { pc }`: run the existing syscall handler, advance pc past the SVC,
   continue.
5. `BlockExit::Stop`: exit.

A per-process block map keyed by guest pc (pc -> TranslatedBlock) avoids retranslating loops.
The cache owns the bytes, so the map only stores metadata; invalidation removes entries by
guest range.

## 4. Faults

T1 currently dereferences guest memory directly and a host fault aborts the thread. Before
enabling T1 by default, either:

* install a SIGSEGV/SIGBUS handler that maps the host fault to the current block and guest pc
  (needs per-block pc ranges and a recovery side table), or
* keep T1 opt-in (`--jit`) until precise recovery exists, and run the fixture suite only on
  valid memory.

The identity mapping makes the common case cheap; the fault path is a separate design
(docs/design/01 §6).

## 5. Performance follow-ups

* Global flag live-in/live-out analysis to skip the block-boundary EFLAGS round trip.
* `CBZ/CBNZ` via `test; jz` with flag parking only when flags are live, or `jrcxz`.
* Flag-free `sub` via `lea`/BMI2 where the flags are not consumed.
* Fold guest-register loads/stores into x86 memory operands of the state pointer.
* Chaining: patch block exits to direct `jmp rel32` once the successor is compiled, with the
  shadow-map indirect dispatch for BR/BLR/RET.
* Only then measure uops/guest insn and decide what T2 must own.
