//! T1: the baseline template JIT.
//!
//! T1 translates one guest basic block at a time, straight from decoded A64 instructions into
//! x86-64 machine code, and hands the bytes to [`rox_cache::Cache`]. It is the first compiled
//! tier of the design's T0 -> T1 -> T2 ladder (docs/design/01-execution-model.md): no IR, no
//! register allocator, no scheduler, one template per instruction plus a little decode-ahead
//! bookkeeping. Correctness comes before speed in this slice, so every template is checked
//! against T0 by the differential tests in `tests/`.
//!
//! # Host ABI of a translated block
//!
//! A block is a `extern "sysv64" fn(*mut CpuState, *mut CallFrame) -> u64`:
//!
//! * `RDI` holds the `*mut CpuState` for the whole block. Guest registers are read and written
//!   in place through it at `offset_of!(CpuState, x) + 8 * n`, guest `SP` at
//!   `offset_of!(CpuState, sp)`; see [`abi`].
//! * The per-invocation `CallFrame` (the base of the indirect dispatch table
//!   ([crate::dispatch]), that invocation's probe counters, the helper context) arrives in
//!   `RSI`, but no register is reserved for it: its address is in `CpuState::jit_frame` for
//!   the whole invocation and a site that needs a field loads the pointer into a scratch
//!   register. `RSI` itself is a guest home (x30 under the default map).
//! * `RSP` is a real host stack owned by the caller ([T1::run_block] just calls the block).
//!   Generated code never uses it for guest state; the traffic is the root prologue's saved
//!   host registers, balanced `pushfq`/`popfq` pairs where guest flags must survive a
//!   flag-clobbering host sequence, and the host `call`/`ret` pairs of call pairing. The
//!   shared epilogue unwinds any call frames still pending before it returns to Rust, so a
//!   block never leaks host stack.
//! * `RAX`, `RCX`, `RDX`, `R10` and `R11` are scratch. `R10` parks the `lahf` flag save and
//!   `R11` holds the indirect target/writeback address; the exit path writes the guest PC and
//!   the exit code directly instead of carrying them in reserved registers.
//! * [`RegisterMap::t1_default`] borrows `rbx`, `r12`..`r15` for x0..x4, `r8`/`r9` for
//!   x19/x20 and `rbp` for SP. The **root entry** of a block (the address [T1::compile]
//!   returns) saves the callee-saved host registers with `push`, loads the guest homes from
//!   `CpuState`, and runs the body. The **body entry** (after that prologue) is what a chained
//!   jump, a paired `BL` and a shadow-map probe use: all three edges stay inside one
//!   invocation, so the homes are already live. The shared epilogue spills every home back to
//!   `CpuState` and pops the callee-saved host registers before `ret`; `r8`/`r9` are
//!   caller-saved, so they are loaded and spilled but not pushed (the Rust caller cannot expect
//!   them to survive). With chaining on that is exactly what happens, because every body entry
//!   assumes the whole home set is live and the last block of a chain must spill whatever an
//!   earlier block wrote. With chaining off a block is only ever entered at its root, so the
//!   prologue loads only the homes the block reads before writing, the epilogue spills only the
//!   homes it writes, and the push/pop pair covers just the callee-saved ones (plus every
//!   callee-saved home the block loads: loading a home clobbers the caller's host register too).
//!
//! With chaining on every block moves the same homes, so [T1Config::shared_home_sequences]
//! (the default) emits the prologue and epilogue **once** at the start of the code cache instead
//! of ~460 identical copies. A root entry is then one five-byte `call`: the shared prologue
//! pops that return address (the body entry) into `r11`, saves the callee-saved homes, loads
//! every guest home, pushes the body entry back and `ret`s to it, so the return-address stack
//! stays balanced and the saved homes end up below the Rust return address exactly as the
//! epilogue expects. Exits jump to the shared epilogue. Turning the switch off restores the
//! per-block bytes; see [crate::persist] for how an image regenerates the shared bytes on
//! import.
//!
//! The same blob holds the **cold halves of the exit paths**
//! ([T1Config::shared_exit_stubs], also the default). A direct exit's cold fall-through is dead
//! code as soon as its chain site is patched, but every exit still has to carry it: the shared
//! form is `mov ecx, imm32` (the guest PC, ten bytes for a PC above 4 GiB) plus a five-byte
//! `jmp` to one stub that stores the PC, returns `NextPc` and jumps to the shared epilogue.
//! An indirect exit is one five-byte `jmp` to one shared copy of the shadow-map probe and the
//! dispatcher fallback, because the target is always parked in `r11` and everything else the
//! sequence touches is scratch. The sites themselves stay inline (they are the hot path), and
//! a cache that could not take the blob falls back to the per-exit copies byte for byte.
//!
//! [T1Config::stub_pool] (opt-in: it saves 4.8% of the translated bytes but measured as a small
//! gate loss) removes the last per-site copy: the guest PC is the only operand of a direct
//! exit's cold half, and several exits usually name the same PC, so
//! one **entry per distinct PC** lives in the tail of the code cache and the site is just its
//! five-byte jump. The entry is `mov ecx, imm32` plus a `jmp` to the shared
//! stub; chaining rewrites the site's displacement as before, and an unpatch points it back at
//! the entry, so an unpatched exit still stores the PC and returns `NextPc`. Pool entries are
//! not part of any block: they own the tail of the cache (blocks stay below them, with a guard
//! so a site's displacement can never be zero by accident), so a persistent image replays its
//! blocks at exactly the offsets it would use without the pool, and
//! [T1::import_cache] regenerates the entries from the chain sites the image records. On the
//! CoreMark corpus the pool takes 766 sites down to 528 entries: 7,744 -> 84 bytes of per-site
//! cold code plus 5,280 bytes of entries, i.e. 39,493 -> 32,323 block bytes and 37,603 bytes of
//! translated code in total (-4.8%).
//! * The block always leaves `CpuState::pc` holding the address of the next instruction,
//!   and returns a small exit code in `RAX` (see [`BlockExit`]).
//! * The block returns with `ret`, so it composes with the host stack and host callers.
//!
//! # Chaining
//!
//! [T1Config::chain] (on by default) patches a block's direct exits into `jmp`s to the
//! successor block's **body entry** once that successor has been translated; see [`chain`].
//! The jump skips the successor's root prologue because the guest homes are already live and
//! shared by the whole invocation. A chain touches the host stack only through the root
//! prologue's saved registers and balanced `pushfq`/`popfq` pairs, so the last block of the
//! chain returns straight to the Rust caller of the first. That means one
//! [`T1::run_block`] call may execute many blocks before it returns, and the `pc`/`BlockExit`
//! it reports describe the last block of the chain — the architecture-visible result is
//! identical either way. Set [T1Config::chain] to `false` for strict one-block-per-call
//! behaviour, or call [`T1::reset_chains`] after invalidating code.
//!
//! # Call/return pairing
//!
//! [T1Config::call_pairing] (on by default, and requiring chaining) folds a direct
//! `BL` and the callee's `RET x30` into the host stack (docs/design/01 section 5.1):
//!
//! * the call site writes `x30`, pushes the expected link on the host stack and `call`s the
//!   callee's translated entry directly, so a frame is `[link][host return address]`;
//! * a `RET x30` compares the value with the link above the return address
//!   (`cmp x30, [rsp + 8]`) and returns with a host `ret` only when it still matches, so the
//!   host return-address predictor sees the call/return pair;
//! * the landing pad after the `call` drops the link and continues at `pc + 4` through an
//!   ordinary chainable exit.
//!
//! The root prologue records the host stack pointer in the [`call::CallFrame`] and pushes a
//! root frame, so a return with no paired call pending has a link to compare against too (it
//! mismatches, or lands on a pad that leaves for the dispatcher at that very PC).
//!
//! Nothing is assumed about the callee's shape. A modified `x30`, a tail call, a syscall, an
//! indirect branch, more pending frames than the limit or a return into a function that was
//! entered through the dispatcher all take the old path: the epilogue restores the recorded
//! host stack pointer, which drops every pending frame, and returns to Rust with the guest `PC`
//! already written, so the dispatcher continues exactly as if pairing did not exist. A direct
//! callee is translated eagerly on first use, with a nesting limit, a per-translation budget
//! and cycle detection; every fallback keeps the plain dispatcher exit.
//!
//! Pairing never changes architectural state or a [`BlockExit`]; it only changes how many
//! blocks a single [`T1::run_block`] call executes. Set [T1Config::call_pairing] to `false`
//! for the pre-pairing behaviour.
//!
//! # Indirect dispatch
//!
//! [T1Config::indirect_dispatch] (on by default, and requiring chaining) handles the branches
//! pairing cannot: `BR`, `BLR` and an indirect `RET`. The successor of such an exit is unknown
//! at translation time, so each site ends in a small **shadow-map probe** ([crate::dispatch]):
//!
//! ```text
//! mov   rcx, target                    ; the guest target PC, read from its register
//! and   rcx, 0x3FFFC                   ; 64 Ki slots indexed by the 4-byte instruction slot
//! mov   rax, [rdi + JIT_DISPATCH]      ; T1-owned table of 16-byte (tag, entry) slots
//! cmp   target, [rax + rcx*4]          ; exact PC check, so a collision cannot mis-dispatch
//! jne   miss
//! jmp   [rax + rcx*4 + 8]              ; straight into the block, exactly like a chain
//! miss:                                ; NZCV is already materialised; take the old exit
//! ```
//!
//! A hit is ABI-identical to a chained direct branch: `RDI` and the homes are untouched, NZCV was
//! materialised before the probe (the probe clobbers EFLAGS), and the target's body entry
//! shares the same static guest homes as the site, so it can return straight to the Rust caller
//! or chain onward. A miss
//! falls through to the ordinary dispatcher exit with `CpuState::pc` set to the target, so the
//! dispatcher compiles and retries exactly as before; the table entry appears when that block is
//! published, and the next execution of the site hits.
//!
//! Nothing is assumed about the target: `x30` is written by `BLR` before the probe, a `RET`
//! whose `x30` no longer matches the paired call still probes its real target first, and a wild
//! or misaligned PC can only miss because the tag is the full 64-bit PC and the index is masked.
//! Entries are only valid for the cache that produced them: handing [`T1`] a different
//! [`rox_cache::Cache`] or calling [`T1::reset_chains`] clears the table.
//!
//! [T1::indirect_stats] reports probe sites emitted, hits and misses; [T1::dispatch_entries]
//! reports populated slots. The miss counter is one host instruction on the miss path, the hit
//! counter one on the hit path when [`T1Config::count_indirect_hits`] asks for it, and no
//! writable data lives in the code pages: the counters are in the per-invocation
//! [`crate::call::CallFrame`]. Set [`T1Config::indirect_dispatch`] to `false` for the
//! pre-shadow-map exit.
//!//! # Condition flags at block boundaries
//!
//! Inside a block the guest NZCV lives in EFLAGS in *canonical* form: N = SF, Z = ZF, V = OF,
//! and C in **sub polarity** (C = !CF). A producer that does not match that representation is
//! normalised before anything reads carry: `add`-kind producers (C = CF) get a `cmc`, logic
//! producers (C = V = 0, hence CF = OF = 0) get a `stc`. Consumers (`b.cond`, CSEL/CSET) then
//! use one fixed Arm-to-x86 condition table ([Cond::x86_sub] on the guest side), so the common
//! `cmp; b.cond` pair needs no fixup at all.
//!
//! At a block boundary the canonical form is `CpuState::nzcv`:
//!
//! * entry: if the block reads flags before writing them, `nzcv` is rebuilt into an EFLAGS
//!   image and installed with `popfq`;
//! * exit: if the successor reads flags, the block normalises, reads EFLAGS with `pushfq`,
//!   packs N/Z/C/V into bits 31..28 and stores `CpuState::nzcv`.
//!
//! That makes every block independently callable and composable by a dispatcher: a fallback
//! path can run T0 for one block and T1 for the next with no state left in host registers.
//! [`FlagsPolicy::AbiFlags`] drops both halves for guests whose ABI makes NZCV dead across
//! branches (all AAPCS64 compiler output); [`FlagsPolicy::Strict`] is the default.
//!
//! The exit half is conditional on the successor: [`flags`] computes per-block read/write
//! summaries while decoding and answers "does the block at this PC read the flags first?" for
//! every direct edge, transitively through flag-neutral blocks. An indirect exit, a syscall, a
//! halt, an untranslatable instruction or an over-budget query answers "yes" and keeps the
//! conservative round trip; a cycle does not, because a reader reachable from a loop is still
//! found by a simple path. [T1Config::flag_liveness] turns the whole analysis off;
//! [T1::stats] reports the materialisations and restores it saved.
//!
//! A block that neither reads nor writes the flags is *pass-through*: it restores nothing at
//! entry and materialises nothing at exit, because `CpuState::nzcv` is already correct and
//! stays untouched. Its live-in still answers "yes" when a flag reader is reachable past it, so
//! its predecessors materialise the value it carries. This matters more than it sounds: most
//! blocks of compiled integer code (loads, stores, moves, a `CBZ` back edge) touch no flags at
//! all, and before the elision every one of them paid a full NZCV round trip, including the two
//! stack-engine operations of `pushfq`/`popfq`.
//!
//! [crate::T1Config::caller_flags] (off by default) also follows a `RET x30` into the caller
//! continuations of its known `BL` sites, so a flag pass-through region that ends in a return
//! no longer forces its predecessors to pack unconditionally. A trusted return answers
//! `CallerLive`: the exit tests a monotone one-byte caller-liveness bit in the call frame and
//! packs only when a call site whose continuation reads flags has been translated. A late live
//! caller flips the bit, so already-compiled code takes its pack path without recompilation; an
//! unknown caller (a `BLR` target, a `BR` target, a modified link register) stays conservative.
//! See [crate::flags] for the caller-set model and `crates/rox-t1/tests/README.md` for why the
//! measured CoreMark result is neutral and the switch is opt-in.
//!
//! [crate::T1Config::call_site_flags] (off by default: measured as a loss) replaces the global
//! bit with one byte per call site. A paired `BL` installs the kind of its own continuation
//! (`live`, `inherit` or `dead`) in the call frame and saves the caller's byte; a paired return
//! that validated its link restores it. Deadness then propagates down a call chain, so a call
//! from a flag-writing continuation makes every pass-through pack below it disappear. It
//! removes 42 of CoreMark's 105 static packs and still costs 1.6-2.4% at 400 iterations, mostly
//! because the caller-set analysis it needs is +25% translation; see `crates/rox-t1/tests/README.md`.
//!
//! Within a block, an instruction that would clobber EFLAGS while guest flags are still live is
//! protected: plain ALU work is wrapped in a `pushfq`/`popfq` pair, and
//! `CBZ`/`CBNZ`/`TBZ`/`TBNZ` use a flag-free form (`jrcxz` after loading the
//! value into RCX, or the bit extracted between a balanced `pushfq`/`popfq` pair) so the
//! successors need neither a park nor a restore.
//!
//! # Guest memory
//!
//! v1 accesses guest memory directly: user mode identity-maps the guest, so the effective
//! address computed from the guest base register is a host address and every load/store is one
//! host instruction. Unaligned integer accesses are allowed, matching AArch64.
//!
//! An access to an unmapped or protected guest page is therefore a host `SIGSEGV`/`SIGBUS` at
//! that host instruction. Every such instruction (scalar, pair, vector, exclusive, `DC ZVA`, the
//! native NEON structure loads and stores, and the AVX2 SVE fast paths under
//! [`T1Config::sve_fast_memory`]) is a *fault site*: the compiler records its offset with a cold
//! recovery stub emitted from the compile-time state at the access (where the guest flags are,
//! the value and vector caches, loop homes, a coalesced flag save, and a base register a
//! pre-indexed template already advanced). The stub makes the guest state architectural as of
//! the start of the guest instruction and leaves through [`T1Error::HelperFault`] at its PC.
//! A host fault handler maps the faulting host PC to the stub with [`T1::fault_resume`] and
//! resumes there; the dispatcher then re-executes the instruction in T0, which raises the
//! precise guest fault (PC, registers, `si_addr`, `si_code`) or, if a guest handler repaired the
//! page, simply completes it. A template's contract is that nothing guest-visible changes
//! before its last possible faulting access except the destination of a load, which the
//! architecture leaves UNKNOWN after a faulting load. Blocks replayed from a persistent image
//! carry no fault sites, so a fault there is still a host crash.
//!
//! Instruction *fetch* at translation time, in contrast, goes through [`rox_mem::Memory`], so
//! translation respects the guest address space and the same code path works for a future
//! non-identity layout.
//!
//! # Code cache and relocations
//!
//! [T1::compile] emits fully position-independent code: the only absolute values are the guest
//! PC and link-register immediates, which are data, not addresses. Internal label fixups are
//! resolved by [`rox_asm::Assembler::finish`], so a block carries **no relocations** and a
//! `TranslatedBlock` is valid wherever the cache placed it. The bytes are written through
//! [`rox_cache::Cache::write`] (the RW view) and executed through `Cache::rx_addr()` (the RX
//! view), which is the double mapping the cache owns.
//!
//! # Persistent cache
//!
//! [T1::cache_image] snapshots every translated block for a persistent code cache: the
//! generated bytes, the per-block guest PC/guest size/entry offset/kind, the guest word hash,
//! the patchable chain sites and the populated shadow-dispatch table. The image is only valid
//! for a cache mapped at the same executable base, because chain and call edges are relative
//! displacements between the recorded offsets. [T1::import_cache] replays the image into a fresh
//! cache at that base: it validates the layout before allocating, writes the bytes at their
//! original offsets, republishes the chain map and the dispatch table, and returns the root
//! [TranslatedBlock] handles a dispatcher seeds its block map with. A cached run therefore
//! executes without calling [T1::compile]; a guest PC absent from the image is translated
//! normally, and a mismatch (base, capacity, malformed image) is rejected so the caller can
//! fall back to translation. An image exported after an invalidation has holes; the replay pads
//! them so the surviving blocks keep their recorded offsets.
//!
//! The in-memory image and its constraints are documented in [crate::persist]. The versioned
//! on-disk format, the guest identity (image fingerprint, load bias, entry point and mapped
//! span), the per-block guest word hash, the trainer and the loader live in the `rox-aot` crate,
//! so T1 stays free of I/O and of a stable file layout.
//!
//! # Invalidating translated code
//!
//! A guest may modify its own code, and T1 must be told. The primitive is guest-range based
//! because that is what the writer knows:
//!
//! * [T1::invalidate_range] drops every block whose guest range intersects a byte range, which is
//!   what an `IC IVAU` (one 64-byte line) or a store into a page of translated code implies;
//! * [T1::invalidate_blocks] drops exactly the blocks a byte-for-byte comparison found changed;
//! * [T1::invalidate_all] (the same reset as [T1::reset_chains]) is the `IC IALLU` contract;
//! * [T1::guest_blocks] lists the resident blocks a dispatcher should watch.
//!
//! Every form rebuilds the chain map (restoring a dropped target's exit site to its cold stub so
//! a chain cannot jump into stale bytes), the shadow-dispatch table, the decoded-block cache, the
//! flag summaries and the remembered refusals. The code cache bytes are left in place: they are
//! unreachable, not reclaimed. Starting a guest that never modifies its code costs nothing, and
//! `crates/rox-cli/src/smc.rs` documents what the CLI watches.
//!
//! # Coverage and fallback
//!
//! The integer/branch/load-store subset T1 translates today is listed on [T1::compile].
//! Anything else returns [`T1Error::Unsupported`] *without touching the cache*, so a dispatcher
//! can translate-or-none and run T0 for that unit: T1 never emits code for an instruction it
//! does not fully understand. Refusals are remembered per PC ([T1::refused_pcs]) because a
//! dispatcher retries [T1::compile] for every PC without a block; [T1::reset_chains] clears
//! that cache together with the chain map.
//!
//! The one exception is the SVE and SME spaces, which this template slice does not cover. With
//! [`T1Config::helper_calls`] (on by default) a block that contains an SVE or SME instruction
//! keeps that instruction inside the JIT: the compiler emits a single-instruction helper call
//! ([`crate::helper`]) that executes exactly that instruction through the reference
//! interpreter on the live `CpuState`, spilling and reloading the guest homes and parking the
//! flags around it, so the block continues afterwards instead of being refused whole. The
//! register-only subset costs one host call per instruction; the loads and stores (including
//! `LD1/ST1`/LDR/STR ZA) need the memory object and are gated by
//! [`T1Config::helper_memory`] plus [`T1::run_block_with_mem`]. The SME system-register
//! MRS/MSR forms the interpreter implements are covered too, so `SMSTART`/`SMSTOP`-style
//! feature discovery no longer splits a block.
//! `crates/rox-t1/tests/helper_calls.rs` pins the SVE state equivalence with T0 (including
//! `z`, `p` and `ffr`), the mixed scalar+SVE block, the persistent-image replay and the fault
//! path; `crates/rox-t1/tests/sme_helper_calls.rs` does the same for the whole SME surface
//! (ZA, SVCR, SMCR_ELx, the SME ID registers and the ZA memory forms);
//! `crates/rox-t1/tests/sve_cost.rs` and `crates/rox-t1/tests/sme_cost.rs` measure the loops
//! against both T0 and the whole-block fallback.
//!
//! # Decoded-block cache
//!
//! Translation needs a decoded block twice: once to emit templates and once to summarise its
//! condition-flag effects. [T1Config::decode_cache] (on by default) keeps the decoded
//! [rox_a64::Inst] list per guest PC inside T1, so the flag analysis consumes the same decode
//! instead of decoding the words again; [T1::decode_cache_stats] reports hits, misses and
//! entries. The entry also carries the block's flag summary, computed when the block was
//! decoded.
//!
//! The cache holds no host address, but it does describe guest instruction words, so it shares
//! the invalidation contract of translated code and flag summaries rather than inventing a new
//! one: [T1::reset_chains] clears it, a different [rox_cache::Cache] clears it, and it never
//! crosses [T1] instances. SMC is not supported today; a guest that rewrites its own code must
//! call [T1::reset_chains] before the new words are visible, exactly as it must for the
//! translated blocks themselves. [T1Config::decode_cache] = `false` is the kill switch: the
//! block is decoded afresh for each lookup and nothing is retained, while the generated code and
//! the [T1::compile] / [T1::run_block] contract are unchanged.
//!
//! # The block-local value cache
//!
//! [`T1Config::value_cache`] mirrors the most recently written guest registers without a static
//! home in caller-saved host registers (`r11`, and `r10` when no flag save or loop home has it)
//! for the duration of one block; [crate::value_cache] documents the policy. A register is
//! promoted when a template writes it and a later instruction of the block reads it, or at a
//! site that has to load it into a host register anyway (an address base, a store source). The
//! next reader then takes a register operand instead of a store-forwarded load, which is where
//! the time goes on chains of unmapped temporaries.
//!
//! The cache is write-through: every write also reaches `CpuState` within the same guest
//! instruction, so between instructions a slot is only a copy. No exit, helper call or fault
//! path has anything to write back, nothing is carried across a block boundary, and an
//! instruction whose template is not known to leave the cache's host registers alone simply
//! starts from an empty cache.
//!
//! It is **on by default** (measured on the "% of native" suite: about -2% geomean T1 time,
//! -5% on the interpreter kernel and -8% on lz77, see `docs/T1-HOTSPOTS.md`). The block ABI,
//! the chaining map, the call-pairing shadow stack and the indirect dispatch table are
//! untouched, and every accessor has the memory form as its fallback, so correctness never
//! depends on a promotion firing. [`T1Config::value_cache`] = `false` is the kill switch and
//! [`T1Stats::value_promotions`] / [`T1Stats::value_flushes`] report what it did.
//!
//! # Guest-state operands
//!
//! [`RegisterMap::t1_default`] puts x0..x4, x19, x20 and SP in host registers; every other
//! guest register stays in `CpuState` and templates use it as an x86 memory operand wherever the
//! instruction shape allows: `cmp [STATE+rn], imm`, `add qword [STATE+rn], imm` for a
//! 64-bit in-place add, `test [STATE+rn], rcx` for TST, a store displacement folded into the
//! access, and so on. A mapped register is used directly as a register operand, an in-place
//! ALU destination or a memory base (`[rbp + disp]` for SP); a load or store whose target is
//! mapped goes straight to the home, and a two-operand ALU whose *destination* is mapped
//! accumulates in the home itself (`mov rbx, [STATE+rn]; add rbx, [STATE+rm]` instead of a
//! scratch copy plus a final move), because every source is read before the home is written.
//! Each fold has a conservative fallback (an immediate that
//! does not fit the sign-extended imm32, a 32-bit in-place operation that would leave the
//! upper half stale, a shifted or inverted operand), so correctness never depends on the fold
//! firing. [`RegisterMap::memory_only`] puts every register back in `CpuState` and keeps the
//! memory-operand paths as the kill switch.
//!
//! # Template shape: moves, in-place ALU and home masks
//!
//! A64 encodes its moves in other instructions: `mov Rd, Rm` is `ORR Rd, XZR, Rm`, `neg Rd,
//! Rm` is `SUB Rd, XZR, Rm`, `mov Rd, SP` is `ADD Rd, SP, #0`, and `AND`/`BIC`/`ORN`/`EON`
//! with an `XZR` operand collapse to zero, a copy, all ones or a complement. `Compiler`'s move
//! selector recognizes those aliases before the generic shifted-register template and emits
//! the copy directly: two unmapped guest registers are one load and one store, a source with a
//! static home is one store, a 32-bit self-copy is one store to the register's upper half, and
//! a shifted or negated alias still gets its shift. The selector's classifier is shared with
//! `clobbers_flags`, so a flag-clean copy is not wrapped in `pushfq`/`popfq`; the flag-setting
//! forms (`ANDS`/`BICS`/`ADDS`/`SUBS`, and hence `TST`/`CMP`) stay on the generic template,
//! which is what produces their architectural NZCV.
//!
//! An unshifted in-place ALU op folds its second operand into the ALU instruction instead of
//! materialising it in a scratch register: a 64-bit unmapped destination keeps the memory form
//! (`add [rdi+rn], rsi`), a 32-bit one loads, operates at 32 bits (which clears the guest upper
//! half) and stores once. A 32-bit in-place op on an unmapped register is therefore still
//! load/op/8-byte store -- the 32-bit host op is what makes the upper half correct -- but the
//! extra copy is gone.
//!
//! `Compiler::home_masks` and its `guest_effects` table decide which static homes a
//! block's root prologue loads, which its shared epilogue spills, and which the push/pop pair
//! covers. With chaining (the default) the answer is every home, because a chained, paired or
//! shadow-map edge enters a body that expects them all live; with `T1Config::chain = false` it
//! follows what the block actually reads and writes, and a block that touches no home emits no
//! prologue or epilogue work at all (the pushes and pops it still needs are the ones that
//! protect the host registers it loads or writes). The classification is the one place that has
//! to know every register operand of every template: missing one would leave a home
//! uninitialised, so the unit tests in `compiler.rs` pin it per operation family.
//!
//! [`T1Config::template_shapes`] = `false` is the kill switch for all three: the generic
//! templates come back, the masks return to the full home set, and the generated code matches
//! the pre-change code instruction for instruction.
//!
//! # Performance
//!
//! `crates/rox-t1/tests/README.md` records the benchmark method and the measured
//! progression: on CoreMark (debug build) T1 went from 0.23x of T0 to about 11x as chaining,
//! the refusal cache, flag liveness, instruction coverage, call pairing, shadow-map dispatch
//! and the static register map landed. Indirect dispatch cut the dispatcher's executed blocks
//! from 13,795 to 545, with 13,192 probes hitting and 44 missing; since only 424 blocks are
//! translated, what remains is the compulsory first entry of each block, not dispatcher traffic.
//!
//! The code-density pass then removed most of the boundary flag round trip, which is by far the
//! largest cost the earlier templates carried: a block that never reads or writes the flags no
//! longer restores NZCV at entry or materialises it at exit, and the liveness query no longer
//! gives up on a cycle, so a neutral loop header stops paying the round trip. On the 20-iteration
//! CoreMark gate that took T1 from 13.9 ms to 6.5 ms (T0 154.2 ms, qemu-aarch64 5.8 ms), and
//! `pushfq`/`popfq` on the remaining materialisations became a `lahf`/`setcc` pack.
//!
//! The register-pressure profile later showed x19 and x20 as the two hottest registers without a
//! callee-saved home (x19 was the historical hottest; x5 is close on raw uses but has much
//! shorter live ranges). An interleaved A/B on CoreMark measured the shipped map (x19 in `r8`,
//! x20 in `r9`, neither pushed because both are caller-saved) at about -1% at 20 iterations,
//! -3 to -6% at 100 and -3 to -4.5% at 400 against x0..x4 + SP, and the instruction-count
//! cross-check is -2.27% dynamic host instructions. A third home has to take `r10`, which parks
//! the `lahf` save:
//! that disables the form and measured 18-21% slower, so the map stops at two. The remaining gap
//! is still per-template density for x5..x18 and x21..x30; `tests/README.md` records the
//! numbers and the A/B harness.
//!
//! The decoded-block cache removed the duplicate decode: CoreMark's 449 translated blocks now
//! cause 583 decodes instead of 952, with 369 compile lookups served from a decode that a flag
//! summary already performed. On the 20-iteration in-process run, translation measured 2.08 ms
//! with the cache versus 2.12 ms without (~2% faster), while the full run was 6.20 ms either
//! way: the gate is dominated by execution, not translation.

#![no_std]

extern crate alloc;

#[cfg(test)]
extern crate std;

/// Version of the generated-code ABI and template set.
///
/// Bump this whenever a change to T1's templates, prologue/epilogue, chain or dispatch
/// sequences, or the [`RegisterMap`] contract makes old generated bytes incompatible with the
/// current translator. It is mixed into [`T1Config::fingerprint`], so a persistent cache built
/// by an older code generator is rejected instead of being executed against a newer T1.
pub const CODEGEN_VERSION: u32 = 53;

/// The host `MXCSR` generated code runs with under [`T1Config::fp_trap`]: round to nearest,
/// the invalid, divide-by-zero, overflow and underflow exceptions unmasked, denormal-operand
/// and precision masked, no sticky flag set.
pub const FP_TRAP_MXCSR: u32 = 0x1100;
/// The host default `MXCSR` (every exception masked), which Rust code runs with.
pub const FP_HOST_MXCSR: u32 = 0x1f80;

pub mod abi;
mod block;
mod call;
mod chain;
mod compiler;
mod config;
mod decode_cache;
mod dispatch;
mod error;
mod flags;
pub mod fptrap;
mod helper;
mod mops;
mod neon;
mod pc_table;
mod persist;
mod pool;
mod profile;
pub mod region;
mod regmap;
mod runner;
mod sve;
mod sve_fast;
mod value_cache;

pub use block::{BlockExit, BlockKind, TranslatedBlock};
pub use call::CallFrame;
pub use chain::{ChainSite, ChainStats};
pub use compiler::{
    CompileJob, EmittedJob, InvalidationReport, Prepared, PublishReport, SystemRun, T1, T1Stats,
};
pub use config::{
    FlagsPolicy, SYSTEM_MEMORY_PROBE, SYSTEM_TLB_ADDEND_OFF, SYSTEM_TLB_CONTEXT_OFF,
    SYSTEM_TLB_DYNAMIC, SYSTEM_TLB_ENTRIES, SYSTEM_TLB_ENTRY_BYTES, SYSTEM_TLB_READ_OFF,
    SYSTEM_TLB_WRITE_OFF, T1Config, system_tlb_index,
};
pub use decode_cache::DecodeCacheStats;
pub use dispatch::{IndirectStats, TABLE_ENTRIES, dispatch_index, kick};
pub use error::T1Error;
pub use helper::{MemOpThunk, SysRegThunk, SystemHooks};
pub use persist::{
    BlockSource, CacheImage, CachedBlock, CachedRegion, ChainPatch, DispatchEntry, FaultSite,
    MAX_BLOCK_CODE, guest_words_hash,
};
pub use profile::{BlockProfile, FlagExit, InstSpan};
pub use region::{RegionError, RegionPlan, verify_plan};
pub use regmap::{HOME_HOSTS, RegisterMap, is_home_host};
pub use runner::{RunParams, T1Runner};
