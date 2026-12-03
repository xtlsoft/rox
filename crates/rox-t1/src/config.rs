//! Translation options.

use crate::regmap::{FNV_OFFSET, RegisterMap, fnv_byte, fnv_u64};

/// How a block treats the architecturally visible condition flags at its boundaries.
///
/// Blocks communicate NZCV through `CpuState::nzcv` (see [`crate::abi`]). Whether that costs
/// anything depends on what the guest promises about flags across control flow.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FlagsPolicy {
    /// NZCV is observable at every block boundary (docs/design/02 section 3.4).
    ///
    /// A block restores flags on entry when it reads them before writing them, and always
    /// leaves `CpuState::nzcv` holding the architectural value on exit. This is the only
    /// setting that keeps T1 bit-exact against T0 when blocks are dispatched one at a time,
    /// so it is the default.
    Strict,
    /// Assume the guest ABI makes NZCV dead across block boundaries.
    ///
    /// True for all AAPCS64 compiler output, where a call, a return and every branch target
    /// may be entered with arbitrary flags. With this policy a block neither restores flags on
    /// entry nor writes them on exit unless the block itself needs them, which removes the
    /// per-block flag round trip. It is *not* safe for hand-written assembly that carries flag
    /// state across a branch, and the differential tests exercise it separately.
    AbiFlags,
}

/// Entries in the system-mode inline TLB ([T1Config::system_tlb]); a power of two.
///
/// 4096 entries reach 16 MiB, so two buffers up to that far apart (cpuscore's adjacent 8 MiB
/// `copy` arrays) do not share slots under the direct mapping of [system_tlb_index].
pub const SYSTEM_TLB_ENTRIES: usize = 4096;

/// The inline system TLB slot of guest virtual address `va`: the low bits of the page number,
/// direct-mapped like qemu's softmmu TLB. The generated probe computes it with one shift and
/// one mask straight into the entry's byte offset (the XOR fold of the bits above the table's
/// reach that a 1024-entry table needed cost three more instructions per guest access).
pub const fn system_tlb_index(va: u64) -> usize {
    ((va >> 12) as usize) & (SYSTEM_TLB_ENTRIES - 1)
}

/// Bit 3 of a native system memory request: *probe* the access (translate, check, and fill
/// the inline TLB) without performing it. Bits 8..15 then hold the access's total size, up to
/// 32 bytes (an FP/SIMD pair), and the payload is unused.
pub const SYSTEM_MEMORY_PROBE: u64 = 8;
/// Bytes per system-mode inline TLB entry.
pub const SYSTEM_TLB_ENTRY_BYTES: usize = 32;
/// Offset of the load tag in a system-mode inline TLB entry.
pub const SYSTEM_TLB_READ_OFF: i32 = 0;
/// Offset of the store tag in a system-mode inline TLB entry.
pub const SYSTEM_TLB_WRITE_OFF: i32 = 8;
/// Offset of the host-minus-guest addend in a system-mode inline TLB entry.
pub const SYSTEM_TLB_ADDEND_OFF: i32 = 16;
/// Offset, from the table base, of the 64-bit context tag the inline probe ORs into the
/// page-aligned VA before the tag compare (the word just below the first entry). Its value is
/// in `1..4096`, so a tag of 0 never matches.
pub const SYSTEM_TLB_CONTEXT_OFF: i32 = -8;
/// Sentinel for [`T1Config::system_tlb`]: load the inline TLB base dynamically from
/// `CpuState::jit_system_tlb` instead of baking a fixed address into generated code, so
/// multiple vCPUs can share translated kernel blocks while each probes its own TLB.
pub const SYSTEM_TLB_DYNAMIC: u64 = 0;

/// Translation options for [`crate::T1`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct T1Config {
    /// Guest-to-host register policy.
    ///
    /// [`RegisterMap::t1_default`] maps x0..x4, x19, x20 and SP across chained blocks (x19/x20
    /// take the caller-saved `r8`/`r9`); every other guest register stays in `CpuState`. Set
    /// this to [`RegisterMap::memory_only`] to disable host homes entirely: that is the kill
    /// switch and the differential tests run both maps. [`RegisterMap::from_homes`] builds a
    /// measured alternative without changing the default.
    pub register_map: RegisterMap,
    /// Maximum number of guest instructions in one block.
    ///
    /// The block also ends at the first terminator, so this is only an upper bound that keeps
    /// translation latency and code size predictable. Must be at least one.
    pub max_insns: usize,
    /// Condition-flag policy at block boundaries.
    pub flags_policy: FlagsPolicy,
    /// Chain translated blocks together instead of returning to the dispatcher between them.
    ///
    /// With chaining on, a block whose exit goes to a guest PC that already has a translated
    /// block patches that exit into a direct jump (see [crate::chain]). One
    /// [crate::T1::run_block] call can therefore execute a whole chain of blocks and returns
    /// only when the last one exits through a non-chained path (an indirect branch, a syscall, a
    /// halt, or a target that is not translated yet). Turn it off to get exactly one block per
    /// call, which is easier to profile and cannot run an untranslated-to-untranslated loop
    /// without returning to the caller.
    ///
    /// Chaining is a dispatcher optimisation only: the architectural state, the exit codes and
    /// the [crate::BlockExit] a caller sees are the same either way.
    pub chain: bool,
    /// Drop the NZCV round trip at boundaries whose successor does not read the flags.
    ///
    /// With liveness on, an exit materialises CpuState::nzcv only when the block it transfers
    /// to (or, transitively, a block that one falls through to) reads flags before writing them;
    /// an indirect branch, a syscall, a halt or an untranslatable instruction always
    /// materialises, as does a query that exceeds its decode budget. Turning it off restores
    /// the conservative convention: every strict exit materialises NZCV. That makes it a kill
    /// switch, and the differential tests run the same programs both ways.
    ///
    /// Two elisions are independent of the switch because they are properties of a block, not
    /// of its neighbours: a block that neither reads nor writes the flags needs neither a
    /// restore at entry nor a materialisation at exit (it carries CpuState::nzcv through
    /// untouched), and a liveness query that meets a cycle keeps searching the other successors
    /// instead of giving up and answering "live".
    pub flag_liveness: bool,
    /// Decide a conditional branch straight from `CpuState::nzcv` instead of unpacking it.
    ///
    /// A block that needs the flags at entry only in order to decide its terminating `B.cond`
    /// does not have to install NZCV in EFLAGS: `CpuState::nzcv` already holds N, Z, C and V in
    /// bits 31..28, and every Arm condition is a function of those four bits. With this switch
    /// on, such a block is entered with `CpuState::nzcv` authoritative, decides its condition
    /// with one or two `test`/`cmp`/`xor` sequences on that word, and leaves the tuple
    /// untouched at both exits, so a successor that reads flags finds the value it needs without
    /// either the entry restore or a fresh pack at the branch.
    ///
    /// The same lowering serves every conditional exit whose flags are still parked, which is
    /// what makes a run of one-instruction branch blocks (`cmp; b.eq L1; b.ls L2; ...`, the
    /// shape a `switch` or a short-circuit condition lowers to when the branches start their own
    /// blocks) cost no flag work at all past the first producer.
    ///
    /// It is only sound under the strict exit convention, which is what makes the tuple
    /// authoritative at every boundary: a block may skip the restore only because its
    /// predecessor either materialised the value or was itself parked and had not changed it.
    /// The switch therefore requires [`T1Config::flags_policy`] `Strict`; under `AbiFlags` the
    /// tuple is dead at boundaries and the direct form is never emitted.
    ///
    /// The same option covers the value side of the conditional exits: `CBZ`/`CBNZ` test the
    /// guest value where it lives (a home register against itself, or the `CpuState` slot as
    /// the compare operand) and `TBZ`/`TBNZ` use a single `bt`, which reaches every bit 0..63
    /// where the mask-and-shift form could only reach bit 30 in one instruction.
    ///
    /// Turning it off restores the pre-change code (a flag-reading block unpacks NZCV into
    /// EFLAGS and every reading successor gets a pack), which is the kill switch the
    /// differential tests run the same programs against.
    pub direct_conditions: bool,
    /// Treat a `RET x30` as transferring to the caller continuations of known call sites.
    ///
    /// With this on (the default), flag liveness follows a `RET` into the `pc + 4` continuation
    /// of every `BL`/`BLR` that can reach the returning function, instead of assuming the
    /// unknown successor reads the flags. That removes the pack a flag-pass-through region would
    /// otherwise pay at the branch before the return.
    ///
    /// The optimistic form is a **conditional** pack: the generated exit tests a monotone
    /// one-byte caller-liveness bit in the call frame and only packs when it is set. The bit is
    /// set when a call site whose continuation definitely reads flags is translated, so a new
    /// caller that appears after a callee was already compiled cannot make the old code wrong:
    /// it makes the old code take its pack path. No block has to be re-materialised or
    /// invalidated, and a dispatcher that caches block handles never sees stale code.
    ///
    /// A return whose caller set is not fully known (a program entry, a `BR` target, a `RET`
    /// whose link register was modified) keeps the conservative unconditional pack, so
    /// hand-written assembly that carries flags across a return is still exact.
    ///
    /// It requires [`T1Config::flag_liveness`] and a strict [`T1Config::flags_policy`]; under
    /// `AbiFlags` the flags are dead at boundaries anyway. Turning it off restores the
    /// pre-change behaviour (every unknown exit packs) and is the kill switch the differential
    /// tests run the same programs against.
    ///
    /// It is **off by default**: measured on CoreMark the conditional sites cost more than the
    /// packs they remove (see crates/rox-t1/tests/README.md), so this is kept as an opt-in
    /// measurement knob for workloads whose returns are hotter than their packs.
    pub caller_flags: bool,
    /// Treat the guest flags as dead across a `RET x30`, as AAPCS64 specifies.
    ///
    /// NZCV is not preserved across a procedure call and carries no value at a return, so
    /// compiler output never reads the flags after a `BL` returns. With this on, the flag
    /// analysis answers "never read" for a block that ends in `RET x30`, and the return itself
    /// does not materialise NZCV. Predecessors of a return therefore stop packing flags only a
    /// return would have carried, which removes most packs in switch-heavy code. It is **not**
    /// exact for hand-written assembly that returns a result in the flags, so it is off in
    /// [`T1Config::default`]; the CLI enables it with `ROX_T1_ABI_RETURN_FLAGS=1`. Measured
    /// neutral on CoreMark (the packs it removes were not on the critical path).
    pub abi_return_flags: bool,
    /// Treat the guest flags as dead at a call (`BL`/`BLR`), as AAPCS64 specifies.
    ///
    /// NZCV is not an argument register and is not preserved across a call, so a callee
    /// compiled from conforming code writes the flags before it reads them, and the caller's
    /// continuation cannot rely on the flags it had before the call. With this on, the flag
    /// analysis answers "never read" for the callee edge of a `BL` and for a `BLR` exit, so the
    /// call does not materialise NZCV. It is **not** exact for hand-written assembly that passes
    /// a value to a callee in the flags (or reads its own pre-call flags after the callee
    /// returns), so it is off in [`T1Config::default`]; the CLI enables it with
    /// `ROX_T1_ABI_CALL_FLAGS=1` (the `performance` profile turns it on). It pairs with
    /// [`T1Config::abi_return_flags`], which covers the other half of the call boundary.
    pub abi_call_flags: bool,
    /// Record, at each paired call site, what *that* continuation needs from the flags.
    ///
    /// **Off by default: measured as a loss.** On CoreMark it removes 42 of 105 static packs
    /// (39%) and still costs 1.6-2.4% at 400 iterations, 6.5-8.6% at 100 and 14.5-15.3% at 20.
    /// Execution alone is only about 0.9% slower, so the design is sound and close to free, but
    /// the per-site analysis has to run the caller-set walk the global bit already paid for
    /// (+25% translation time) and the byte costs two or three host instructions at every paired
    /// call and two at every paired return. `crates/rox-t1/tests/README.md` has the numbers and
    /// why CoreMark's hot call sites are not the dead ones.
    ///
    /// The global caller-liveness bit above is one bit for the whole program, so one live call
    /// site turns every optimistic exit into a pack. This switch keeps the same runtime decision
    /// per call site. The call frame carries one byte, the *return context*: "the flags this
    /// function hands to its caller's continuation are needed". A paired `BL` saves the caller's
    /// byte and installs the [kind](crate::flags::CallKind) of its own `pc + 4` continuation --
    /// one when that continuation reads the flags, **nothing** when it only passes them on to
    /// its own caller (the byte already holds the caller's context), and zero when it writes
    /// them before reading them. A `RET x30` that validated its link restores the saved byte for
    /// its landing pad and gates its own pack on the installed one.
    ///
    /// The consequence is that *deadness propagates*: a call whose continuation writes the flags
    /// installs zero, and every flag-pass-through region below it -- however many blocks or
    /// nested calls deep -- skips its NZCV pack. Every site pays the two instructions that save
    /// the caller's byte; only the live and dead kinds pay one more store.
    ///
    /// It is sound for the same reason the global bit is: a return only trusts its caller set
    /// when every backward root is a known call site, and a `BLR` (which writes a new link but
    /// has no shadow slot), a dispatcher entry, a mismatched link and the depth-limit slow path
    /// all force the context byte back to one. An entry the static analysis did not see is
    /// therefore still governed by the byte at run time. A site that needs a mask
    /// *unconditionally* still packs it (one pack per arm when the byte is involved), because a
    /// pack consumes EFLAGS.
    ///
    /// It requires [`T1Config::flag_liveness`] and a strict [`T1Config::flags_policy`]; with
    /// both this and [`T1Config::caller_flags`] on, this switch wins, because it is strictly
    /// more precise and the two conditional forms must not gate one pack. Turning it off is the
    /// kill switch: the generated code is then the pre-change code byte for byte.
    ///
    /// The call frame grows two fields (the saved byte stack and the current byte), so the
    /// generated-code version was bumped when the frame grew (it is now 5, after the cold-stub
    /// pool): a persistent cache built by an older translator is rejected instead of being run
    /// against the new frame layout.
    pub call_site_flags: bool,
    /// Pair direct `BL` calls with the callee's `RET x30` through the host stack.
    ///
    /// With pairing on, a direct `BL` whose target block is (or can be translated as) a T1
    /// block emits a host `call` into that block and continues at `pc + 4` when it returns.
    /// The call site pushes the expected guest link next to the host return address (at most
    /// 64 frames deep), and a `RET x30` returns with a host `ret` only when `x30` still equals
    /// that link; any other
    /// return target, and every exit that does not match, falls back to the dispatcher exactly
    /// as before. See [`crate::T1::compile`] for the mechanism and its unwinding rules.
    ///
    /// Pairing is an optimisation only: the architectural state and the [crate::BlockExit] a
    /// caller observes are unchanged, and a miss only costs the dispatcher trip it would have
    /// paid without the feature. It requires [`T1Config::chain`] (a host call needs the
    /// callee's block entry from the chain map) and is ignored when chaining is off, which
    /// keeps the "exactly one block per [crate::T1::run_block] call" promise of unchained
    /// operation. Turning it off is the kill switch; tests run the same programs both ways.
    pub call_pairing: bool,
    /// Dispatch `BR`, `BLR` and indirect `RET` through a T1-owned shadow map.
    ///
    /// With indirect dispatch on, an indirect exit hashes the target guest PC into a
    /// direct-mapped table of translated blocks ([crate::dispatch]) and, when the slot names
    /// exactly that PC, jumps straight to the block's entry instead of returning to the
    /// dispatcher. A miss is not an error: the template writes `CpuState::pc = target` and
    /// returns the ordinary `NextPc` exit, so the dispatcher compiles and runs the target
    /// exactly as before (and the next execution of the site hits).
    ///
    /// The table is bound to one [rox_cache::Cache] and cleared when [crate::T1] is handed a
    /// different one or when [crate::T1::reset_chains] is called, so an entry can never point
    /// into retired code or another cache. Turning this off restores the pre-shadow-map exit
    /// (write `pc`, return), which is the kill switch the tests run the same programs against;
    /// [crate::T1::stats] then reports zero probe sites and [crate::T1::indirect_stats] zero
    /// hits and misses.
    ///
    /// Like [`T1Config::call_pairing`] it requires [`T1Config::chain`]: an indirect hit enters a
    /// block without a host call, exactly like a chained direct branch, and without chaining a
    /// single [crate::T1::run_block] must stay one block.
    pub indirect_dispatch: bool,
    /// Keep the decoded instruction list of every block, keyed by guest PC, and reuse it.
    ///
    /// Translation needs a decoded block twice: once to emit the templates and once to compute
    /// its condition-flag summary. With this on, [`crate::T1::compile`] decodes each PC once and
    /// the flag analysis consumes the same list, removing the duplicate decode. A cached entry
    /// holds no host address, but it does describe guest words, so it shares the chain
    /// invalidation contract: [`crate::T1::reset_chains`] clears it, and so does handing
    /// [`crate::T1::compile`] a different [`rox_cache::Cache`]. It never crosses [`crate::T1`]
    /// instances.
    ///
    /// Turning this off is the kill switch: every lookup decodes the block afresh and nothing is
    /// retained, while translation and generated code stay identical. It does not require
    /// [`T1Config::chain`]; the cache is an internal translation aid, not a code-publication
    /// mechanism.
    pub decode_cache: bool,
    /// Recognize move aliases and fold the second operand of an unshifted in-place ALU op.
    ///
    /// On by default. With it on, `ORR Rd, XZR, Rm` (a move), `SUB Rd, XZR, Rm` (a negate),
    /// `ADD Rd, SP, #0`, the `AND`/`BIC`/`ORN`/`EON` aliases with an `XZR` operand and an
    /// unshifted in-place ALU op on an unmapped register all emit the copy or the folded
    /// operation instead of the generic zero/or/store template, and a block compiled with
    /// [`T1Config::chain`] off only loads, spills and saves the static homes it touches.
    ///
    /// It also covers the minimal bitfield shapes: with the switch on, an immr == 0 extend alias
    /// is one movzx/movsx/movsxd, an in-place shift updates the destination home directly,
    /// UBFX/SBFX/LSL/UBFIZ/SBFIZ emit only the shifts and masks the field needs, and a shape that
    /// is flag-clean is not wrapped in pushfq/popfq.
    ///
    /// Turning it off is the kill switch for the template-shape work: every one of those shapes
    /// is emitted by the generic template again (which always writes its result through a
    /// scratch register and zeroes the accumulator first), the per-block home masks become the
    /// full home set, and the generated code is the pre-change code. Every differential test in
    /// `move_shapes.rs` and bitfield.rs runs both ways, and the switch is independent of chaining,
    /// pairing, indirect dispatch and the value cache.
    pub template_shapes: bool,
    /// Mirror guest registers without a static home in caller-saved host registers for one block.
    ///
    /// This is the block-local value cache ([crate::value_cache]): a register is promoted when a
    /// template writes it and a later instruction of the same block reads it (or at a read that
    /// has to load it into a host register anyway), so the reader takes a register operand
    /// instead of a store-forwarded load from `CpuState`. The cache is write-through: every
    /// write also reaches `CpuState` within the same guest instruction, so no exit, helper or
    /// fault path writes anything back and nothing is carried across a block boundary.
    /// Registers with a static home and SP are never cached, and every template keeps its
    /// memory-operand fallback, so the setting only changes the host instructions a block
    /// emits -- never the architectural state or the block ABI.
    ///
    /// It is **on by default**. With the shipped map the cache has `r11` and, in a block
    /// without a `lahf` flag save or a loop home, `r10`. Turning it off generates the
    /// memory-operand templates only. The differential tests run the same programs both ways,
    /// and `tests/value_cache.rs` also runs the unmapped-register shapes under the
    /// pre-x19/x20 home set. It is independent of chaining, call pairing and indirect dispatch.
    pub value_cache: bool,
    /// Keep the hottest unmapped guest registers of a self-loop block in host registers for
    /// the whole loop (`r10` and the static homes the block does not use), so the loop-carried
    /// values stop round-tripping through `CpuState`. On by default; off restores the
    /// pre-change code byte for byte.
    pub loop_registers: bool,
    /// Continue a block through the fall-through of up to three forward conditional branches,
    /// turning each taken path into a side exit with a cold arm after the block.
    ///
    /// The fall-through then costs no chain jump, the flags stay in EFLAGS instead of being
    /// packed for a flag-reading successor, and a loop whose body spans several basic blocks
    /// becomes a self-loop that [`T1Config::loop_registers`] can keep in host registers. The
    /// flag analysis joins the needs of side exits taken before the block's first flag write
    /// into the block's own live-in need. Not used with retired-instruction accounting or
    /// single-step blocks. On by default.
    pub superblocks: bool,
    /// Count shadow-map probe hits in [`crate::IndirectStats::hits`].
    ///
    /// Off by default: the counter is a read-modify-write on every taken indirect branch
    /// (3% of an interpreter's run time). Misses are always counted.
    pub count_indirect_hits: bool,
    /// Save guest flags once across a run of flag-clobbering instructions.
    ///
    /// On by default. A block that produces flags, then executes several instructions that
    /// clobber EFLAGS without reading them, then reads the flags (the shape a CRC loop's
    /// `ands` + shifts/logical ops + `b.ne` lowers to) used to wrap every clobbering instruction
    /// in its own `pushfq`/`popfq` pair. With this on, one pair covers the whole run: the first
    /// clobbering instruction pushes, and the pair is popped before the first flag reader,
    /// producer or terminator. Turning it off restores the per-instruction pairs and is the
    /// kill switch for the A/B in `tests/coremark.rs`.
    pub coalesce_flag_saves: bool,
    /// Use `lahf`/`sahf` instead of `pushfq`/`popfq` for a coalesced flag save when V is not
    /// observed.
    ///
    /// On by default. It only applies to a block whose only flag read is its terminating
    /// `B.cond`, whose two exits need no pack and whose condition does not read V (`r10` holds
    /// the saved flags; the value cache gives it up for such a block). `sahf` does not restore
    /// OF, so any other shape keeps an exact form: `lahf; seto` parked in `r10` when a later
    /// instruction of the block reads the flags, in `CpuState::nzcv` otherwise. Turning it off
    /// is the kill switch for its A/B.
    pub lahf_flag_saves: bool,
    /// Protect live guest flags across flag-clobbering host code by re-executing their producer
    /// at the reader instead of saving them, when the producer is a `CMP` or an `ANDS`/`BICS`
    /// whose sources the run in between leaves alone (one `cmp`/`test` instead of a save and a
    /// restore). On by default; turning it off is the kill switch for its A/B.
    pub remat_flag_saves: bool,
    /// Reuse cross-block flag-liveness answers across compiles.
    ///
    /// On by default. The flag analysis answers "does the block at this PC read the guest flags
    /// before writing them?" for both exits of every compiled block. A block in the middle of a
    /// compare chain (CoreMark's `core_state_transition` switch) is a successor of many
    /// predecessors, so the same answer used to be recomputed from scratch for every one of
    /// them: the analysis memoised only the root of each query and dropped even that memo on
    /// every new summary. With this on, answers survive unrelated compiles and a repeated query
    /// is one map lookup. Adding a summary can only reveal successors of a block that was not
    /// queried yet, so a cached answer is never less conservative than a fresh one; a query that
    /// ran out of budget caches the conservative `Read` answer. When caller-continuation
    /// liveness is on the memo is still dropped, because a new predecessor edge can change a
    /// trusted-return answer; that keeps the caller-flags A/B unchanged. Turning this off
    /// restores the original per-query analysis for the A/B in `tests/coremark.rs`.
    pub cache_flag_liveness: bool,
    /// Emit the smallest cold exit sequence.
    ///
    /// On by default. A chainable exit's cold stub is dead code whenever the chain site is
    /// patched, but it is still emitted (and encoded) for the unpatched case. The compact form
    /// writes the guest PC with one `mov qword [state+pc], imm32` when it fits (the common case
    /// for an ELF guest) and uses `xor eax,eax` for the `NextPc` exit code instead of loading a
    /// zero immediate, saving two host instructions and several bytes per exit. The fallback for
    /// a PC above 2 GiB is the original sequence. Turning this off restores it for the A/B in
    /// `tests/coremark.rs`.
    pub compact_exits: bool,
    /// Pre-encode the full-mask root prologue and shared epilogue once per translator.
    ///
    /// On by default. With chaining on every block moves the same six guest homes in its root
    /// prologue and shared epilogue, and those two sequences are byte-identical across blocks.
    /// Building them once with the assembler and emitting the bytes directly removes ~25 encoded
    /// instructions per translated block. The pre-encoded bytes come from the same assembler
    /// calls, so generated code is identical; the switch exists for the A/B in
    /// `tests/coremark.rs`. With chaining off the per-block home masks differ, so the sequences
    /// are not used.
    pub precompute_home_sequences: bool,
    /// Emit one out-of-line root prologue and epilogue for the whole code cache.
    ///
    /// On by default, and only with chaining: then every block's masks are the full home set, so
    /// the root prologue and the shared epilogue are byte-identical across blocks. Instead of
    /// emitting them per block (about 115 host bytes of the ~215 a block spends outside its
    /// templates), the translator writes one prologue and one epilogue at the start of the code
    /// cache:
    ///
    /// * a block's root entry is a five-byte `call` to the shared prologue; the prologue pops
    ///   that return address into `r11`, pushes the callee-saved homes, loads every guest home
    ///   from `CpuState` and jumps to `r11`, which is the body entry five bytes past the root
    ///   entry;
    /// * every exit's cold path jumps to the shared epilogue instead of a per-block copy; the
    ///   epilogue spills the homes, unwinds pending host call frames, pops the callee-saved
    ///   homes and returns to Rust.
    ///
    /// The walk-through is exactly the per-block partition of the work: the prologue's pushes
    /// are below the body on the host stack, the epilogue pops them and returns to the address
    /// the Rust caller pushed, and a chained, paired or shadow-map edge still enters the body
    /// directly. The shared bytes live at cache offset zero so a persistent image can regenerate
    /// them at the same address on import; the blocks' exit jumps are absolute cache addresses
    /// patched after allocation, like the entry a paired `BL` embeds.
    ///
    /// Turning this off restores the per-block prologue/epilogue byte for byte, which is the
    /// kill switch the A/B in `tests/coremark.rs` uses.
    pub shared_home_sequences: bool,
    /// Emit the cold halves of the exit paths once per code cache instead of once per exit.
    ///
    /// On by default, and only with [`T1Config::shared_home_sequences`] (the stubs live in the
    /// same offset-zero blob, so a cache that could not take the shared home sequences does not
    /// get them either).
    ///
    /// A chainable exit is a hot five-byte `jmp` whose cold fall-through writes
    /// `CpuState::pc`, sets the exit code and jumps to the shared epilogue; once the chain map
    /// knows the successor, those bytes are never executed but are still emitted for every
    /// exit. The same is true of an indirect exit's shadow-map probe, which is byte-identical
    /// at every site because the target is always in `r11`.
    ///
    /// With this on:
    ///
    /// * the cold half of a direct exit is `mov ecx, imm32` (the guest PC) plus a five-byte
    ///   `jmp` to one shared stub that stores `rcx` and returns `NextPc`, instead of an
    ///   18-byte inline pc store, exit code and epilogue jump;
    /// * an indirect exit is a five-byte `jmp` to one shared stub holding the probe and the
    ///   dispatcher fallback, instead of a ~43-byte inline copy at each of the ~40 sites.
    ///
    /// Both stubs are emitted in the offset-zero blob after the shared epilogue, so a
    /// persistent image regenerates them at the same address. Turning this off restores the
    /// inline form byte for byte; it is part of the configuration fingerprint. A direct exit
    /// drops its `mov` as well when [`T1Config::stub_pool`] is on, which is the default.
    pub shared_exit_stubs: bool,
    /// Pool the cold halves of the direct exits per guest PC instead of per exit site.
    ///
    /// **Off by default**: it shrinks the generated code but measured as a small wall-clock
    /// loss on the CoreMark gate (see `crates/rox-t1/tests/README.md`), so it is kept as an
    /// opt-in knob like [`T1Config::value_cache`]. It needs chaining and the shared exit stubs
    /// (a pool entry is just the PC materialisation in front of the shared `NextPc` stub), so a
    /// cache that could not take the offset-zero blob gets no pool either.
    ///
    /// With this on, a chainable direct exit is one five-byte `jmp rel32` at the site and the
    /// cold half lives in one **pool entry per distinct guest PC**, parked in the code cache
    /// outside every block ([crate::pool]): `mov ecx, imm32` (the PC) plus a five-byte `jmp` to
    /// the shared stub. The site starts out pointing at the entry, so an unpatched exit still
    /// writes the guest PC in `rcx`, stores it, and returns `NextPc`; chaining still rewrites
    /// the one displacement field, and [crate::chain] unpatches back to the entry instead of to
    /// a fall-through. A guest PC that several exits share therefore pays for its cold half
    /// once, and every site drops from fifteen bytes (site plus shared cold half) to five.
    ///
    /// A persistent image does not carry the pool: it is a pure function of the chain sites the
    /// image records, so [crate::T1::import_cache] regenerates one entry per distinct exit PC
    /// and re-points every unpatched site at it. That is why the switch is part of the
    /// configuration fingerprint, and why an image whose sites name a pool this translator
    /// cannot build is refused.
    ///
    /// Turning it on is the only way to get the form; turning it off (the default) restores the
    /// per-site cold half byte for byte, which is the shared form of
    /// [`T1Config::shared_exit_stubs`]. The differential, layout and A/B tests run both ways.
    pub stub_pool: bool,
    /// End a block just before an instruction T1 has no template for.
    ///
    /// On by default. A block that contains one SIMD, multiply-long or divide instruction used
    /// to be refused whole, so the dispatcher ran *every* instruction before it under T0, one
    /// fallback step each. CoreMark's `core_bench_state` entry block paid about twenty T0 steps
    /// per call for three vector instructions. With this on, decoding stops before the first
    /// instruction whose template does not exist: the prefix is translated as an ordinary
    /// fall-through block, the unsupported instruction takes one T0 step, and the rest of the
    /// function compiles normally. The block boundary is a normal fall-through exit, so the
    /// architectural result is unchanged. A block whose *first* instruction is unsupported is
    /// still refused whole, exactly as before. The same split applies to an instruction-fetch
    /// fault on a later instruction: the executable prefix becomes a normal fall-through block
    /// and the dispatcher fetches the faulting PC, so it reports the abort exactly when the
    /// guest would have reached it. Turning this off restores the whole-block refusal for both
    /// cases and is the A/B switch in `tests/coremark.rs`.
    pub split_at_unsupported: bool,
    /// Pack only the condition-flag bits the successor actually reads.
    ///
    /// On by default. An exit whose successor's first flag access is a `B.cond` needs the bits
    /// that condition tests — `Z` for `EQ`/`NE`, `C` for `CS`/`CC`, `N` for `MI`/`PL`, `V` for
    /// `VS`/`VC`, `C`+`Z` for `HI`/`LS`, `N`+`V` for `GE`/`LT`, `Z`+`N`+`V` for `GT`/`LE` — and
    /// nothing else. With this on, the flag analysis answers a *mask* instead of a boolean and
    /// the exit packs exactly those bits, zeroing the rest of `CpuState::nzcv`; the successor
    /// then decides its condition from the tuple and carries it on without a pack of its own.
    ///
    /// It is sound because the mask is the exact set of bits any reader can observe before
    /// overwriting the flags: a boundary that a guest instruction cannot see (a syscall, an
    /// indirect exit, an untrusted return) still needs all four, and a block that unpacks the
    /// tuple into EFLAGS at its entry still needs all four. A condition that only tests `Z`
    /// therefore packs four host instructions instead of ten, and a run of one-instruction
    /// branch blocks — what a `switch` lowers to — stops packing all four bits at every edge.
    ///
    /// Turning it off restores the boolean analysis and the ten-instruction full pack at every
    /// site, which is the kill switch the differential tests run the same programs against.
    pub pack_masks: bool,
    /// Call a single-instruction interpreter helper for an SVE/SME instruction T1 has no
    /// template for instead of refusing the block.
    ///
    /// On by default. Instructions in the SVE and SME spaces have no templates in this slice, so
    /// before this switch every block that contained one was refused whole and the dispatcher ran
    /// its scalar prefix and suffix under T0 as well. With it on, [`crate::helper`] emits a host
    /// call in the middle of the block that executes exactly that one instruction through the
    /// reference interpreter on the same `CpuState`, spills and reloads the guest homes around
    /// it, and lets the block continue. The state transition is exactly T0's, so the differential
    /// tests compare the whole register file (including `z`/`p`/`ffr` and SME's ZA, SVCR and
    /// SMCR_ELx) against T0.
    ///
    /// The covered system instructions are the SME register MRS/MSR forms only
    /// (`SVCR`, `SMCR_EL1`, `SMCR_EL3`, `ZCR_EL1` and the two SME ID images); every other
    /// MRS/MSR keeps the whole-block refusal.
    ///
    /// It requires chaining ([T1Config::chain]): with chaining off the root prologue loads only
    /// the homes the block reads before writing them, so the template cannot know which host
    /// homes hold a live guest value and the block keeps the old refusal.
    ///
    /// Instructions that access guest memory are covered only by [T1Config::helper_memory];
    /// this switch alone covers the register-only SVE subset.
    pub helper_calls: bool,
    /// Execute every system instruction through the caller's system-instruction thunk.
    ///
    /// **Off by default.** The family is `MRS`/`MSR`, the barriers (`DSB`/`DMB`/`ISB`),
    /// `WFI`/`WFE`, `TLBI` (every encoding) and cache maintenance (`IC`/`DC`, including the
    /// zeroing `DC ZVA`). None of them is a register-to-register operation: the architectural
    /// value of a register access lives in the machine's register file, a write can change the
    /// translation regime, the interrupt mask, a timer or a GIC register, a `TLBI` or
    /// cache-maintenance operation reaches the TLB and the translated-code cache, and an idle
    /// wait hands the vCPU back to its scheduler. With this switch on the translator emits the
    /// ordinary helper call for the instruction and `step_trampoline` routes it to the
    /// per-invocation [crate::SysRegThunk] that the caller installed with
    /// [crate::T1::run_block_system_with_frame]'s [crate::SystemHooks], instead of refusing the
    /// whole block and letting the dispatcher run one interpreter step per instruction.
    ///
    /// The instructions with a machine side effect also end the block, and their exit is not a
    /// chain site: the next instruction must be translated and fetched after the dispatcher has
    /// republished the regime the write installed, applied the TLBI/cache invalidation or
    /// accounted for the idle wait. `DSB`/`DMB` (no-ops for this functional model) and
    /// `DC ZVA` (an ordinary zeroing store through the caller's memory object) stay inside the
    /// block.
    ///
    /// It requires [T1Config::helper_calls] and chaining (the helper template's preconditions),
    /// and the default all-homes mask set. Without an installed thunk — or with the switch off —
    /// the whole family keeps the whole-block refusal.
    pub helper_sysreg: bool,
    /// Also call the helper for SVE and SME instructions that read or write guest memory.
    ///
    /// Off by default: those helpers need the guest memory object, which
    /// [`crate::T1::run_block`] does not have. A caller that wants them uses
    /// [`crate::T1::run_block_with_mem`]; running such a block through plain
    /// [`crate::T1::run_block`] reports [`crate::T1Error::HelperFault`] instead of touching
    /// memory, and the dispatcher's old whole-block T0 fallback is the safe default.
    pub helper_memory: bool,
    /// Translate every guest load/store as a single-instruction helper call instead of a
    /// direct host memory access.
    ///
    /// **Off by default.** In user mode the guest is identity-mapped, so a T1 load/store is
    /// one host instruction. In full-system mode the guest runs behind stage-1 translation and
    /// the effective address is not a host address: a direct access would touch the wrong
    /// memory (or, for a kernel address such as `0xffff_8000_...`, a non-canonical host
    /// address). With this switch on the compiler routes every `Op::LoadStore` and
    /// `Op::LoadStorePair` (including the vector forms) through the existing
    /// single-instruction helper template, which executes exactly that instruction through the
    /// reference interpreter with the caller's memory object. The caller is therefore
    /// responsible for handing [crate::T1::run_block_with_mem] a [rox_mem::Memory] that
    /// translates guest virtual addresses through the guest's stage-1 MMU; `rox-system`'s
    /// system JIT does exactly that and rejects MMIO and stores into translated code so the
    /// dispatcher can fall back to its full interpreter for those instructions.
    ///
    /// The mode moves every static guest home on entry/exit (a helper call may observe the
    /// whole `CpuState`), so it also forces the all-homes mask set even when
    /// [T1Config::chain] is off. Chaining, call pairing and indirect dispatch are independent;
    /// a system dispatcher normally turns them off so every block returns to it and a stale
    /// chain cannot outlive an SMC invalidation or an address-space switch.
    pub system_mem: bool,
    /// Emit native load/store templates for system mode instead of a single-instruction helper.
    ///
    /// Off by default. With this switch on (it also requires [T1Config::system_mem]) a scalar
    /// `LDR/STR`/signed `LDR` and a 32/64-bit `LDP/STP` compute their effective address in a
    /// scratch register, call the per-invocation memory-operation thunk installed by
    /// [crate::T1::run_block_system] to translate that address through the guest's stage-1 MMU
    /// and perform the host-side access, then move the loaded value (or the store's payload)
    /// with native instructions. The interpreter is no longer entered for a memory instruction
    /// that translates and accesses cleanly.
    ///
    /// The thunk performs the access itself because system RAM is page-locked and is not
    /// identity-mapped into the host address space; what the template removes is the guest
    /// instruction decode, the full `CpuState` spill/reload and the interpreter's fetch path.
    /// The thunk returns "needs the interpreter" for a translation fault, an MMIO physical
    /// address, a store overlapping translated code, or an access that crosses a guest page;
    /// the template then emits the ordinary single-instruction helper call for exactly that
    /// instruction, so faults, device ordering and the SMC/code-cache invalidation keep their
    /// previous semantics. Pre-index addressing and a writeback that aliases the access keep
    /// the helper (the slow path must observe the original base).
    ///
    /// It requires [T1Config::helper_calls] and chaining (the helper fallback's precondition),
    /// and the default all-homes mask set.
    pub system_mem_native: bool,
    /// Inline software-TLB fast path for the native system memory templates.
    ///
    /// `None` by default. With [T1Config::system_mem_native] on, `Some(base)` names this
    /// translator's direct-mapped TLB: [SYSTEM_TLB_ENTRIES] entries of [SYSTEM_TLB_ENTRY_BYTES]
    /// bytes at `base`, each holding the tag a load may use ([SYSTEM_TLB_READ_OFF]), the one a
    /// store may use ([SYSTEM_TLB_WRITE_OFF]) and the host-minus-guest addend
    /// ([SYSTEM_TLB_ADDEND_OFF]). A tag is the page-aligned guest VA ORed with the owner's
    /// current context word at `base + `[SYSTEM_TLB_CONTEXT_OFF] (a value in `1..4096` naming
    /// the exception level and address space the entry was filled under), so entries of
    /// several contexts share the table and a context switch needs no flush. An access whose
    /// last byte lies in the page whose tag matches is performed with one host load/store at
    /// `va + addend`; anything else (a miss, another context, a page crossing) takes the
    /// memory-operation thunk exactly as without the TLB. The owner (the system dispatcher)
    /// fills the table from that thunk and is responsible for flushing it whenever the
    /// translation, the permissions or the "RAM and not translated code" property of a page
    /// can change. An invalid tag is 0.
    pub system_tlb: Option<u64>,
    /// Page-local linking below this guest address (0, the default, turns it off).
    ///
    /// A system dispatcher that keeps translations of the user half alive across address
    /// spaces (keyed physically and revalidated per page at dispatch) must not let translated
    /// code reach a block whose page it has not checked. With a non-zero bound, an exit whose
    /// source block or target lies below it is only chained when both are in the same 4 KiB
    /// page and the target cannot straddle into the next page, and no block below it enters
    /// the indirect-dispatch table. Generated code is unchanged; only linking is.
    pub system_page_local_below: u64,
    /// Count retired guest instructions in the call frame and stop a chained run at a limit.
    ///
    /// Off by default (the user-mode dispatcher does not need it). A full-system dispatcher
    /// enables it because one [crate::T1::run_block] call may execute a whole chain of blocks:
    /// every body entry adds its block's guest-instruction count to the frame and compares the
    /// total with `limit`, so the caller learns how many instructions retired and a chain can
    /// never run past the budget or starve timer interrupts and device polls. The check is at
    /// the body entry, before that block executes, and the over-limit path exits to the
    /// dispatcher at the block's own PC, so no instruction is retired twice or lost.
    pub count_retired: bool,
    /// The retired count is only a preemption budget, so it may over-count.
    ///
    /// With [`T1Config::count_retired`], a superblock charges all its instructions at its body
    /// entry even when a side exit leaves early, so its count is exact only without
    /// superblocks. A user-mode dispatcher that uses the count to bound a chained run (see
    /// [`crate::T1::run_block_limited`]) does not need exactness, and this switch keeps
    /// superblocks on for it. A system dispatcher, which reports exact retired counts, leaves it
    /// off.
    pub retired_budget_only: bool,
    /// Poll `CpuState::interrupt` at every block body entry (parallel guest threads).
    ///
    /// Every body entry (root, chained, paired or shadow-map) loads the interrupt byte and,
    /// when it is non-zero, leaves at the block's own PC with nothing executed, exactly like
    /// the [`T1Config::count_retired`] over-limit exit. Another host thread sets the byte to
    /// make a chained run return to its dispatcher (signal delivery, stop-the-world). Like the
    /// retired counter it keeps every back edge on a body entry, so loop-local homes and
    /// regions are off while it is set. Off by default; see docs/design/PARALLEL-THREADS.md.
    pub poll_interrupt: bool,
    /// Poll `CpuState::interrupt` only where a guest cycle can close (milestone M2a of
    /// docs/design/PARALLEL-THREADS.md): before every direct exit whose target is at or below
    /// its branch, at every loop head inside a block or region (a label some branch reaches
    /// backwards), on every indirect exit, and before a backward (recursive) call. Every guest
    /// cycle passes one of them, because a path of forward edges only increases the PC; a
    /// paired return lands on its call site's `pc + 4`, so a call/return pair is a forward
    /// step and the fast `ret` needs no poll (its slow path is an indirect exit). Unlike [`T1Config::poll_interrupt`] this keeps chaining inside blocks, loop
    /// homes and regions. A pending request leaves through an unchained exit at a precise,
    /// re-enterable PC. Off by default (a prototype for the parallel runtime).
    pub poll_backedges: bool,
    /// M2b refinement of [`T1Config::poll_backedges`] (requires it): a backward edge polls at
    /// its target instead of at the edge. Every chainable block carries a 13-byte *poll entry*
    /// right before its body entry (`cmp byte [state + interrupt], 0; jne <exit at the block's
    /// own PC>`), which the root prologue falls through. A chain site or paired call whose
    /// target is at or below its branch is linked to the poll entry, a forward one to the body
    /// entry, so the edge itself carries no code and a block reached by several backward edges
    /// has one poll. Loop heads inside a block or region, and region-internal backward edges,
    /// still poll where they are (they never pass a body entry).
    pub poll_entry: bool,
    /// M2b refinement of [`T1Config::poll_backedges`] (requires it): indirect exits do not
    /// poll. Their probe loads the table base from `CpuState::indirect_base`, and an interrupt
    /// request ([`crate::kick`]) swaps that base for an always-miss table, so the next probe
    /// leaves for the dispatcher. Free on the hit path.
    pub poll_indirect_base: bool,
    /// Measurement only: this many bytes of `nop` between the root prologue and the body entry
    /// of every block, executed only by a root entry. Shifting every body by the same amount
    /// samples another code layout, so a codegen A/B can average over layouts instead of
    /// measuring one alignment lottery (`ROX_T1_LAYOUT_PAD`).
    pub layout_pad: u8,
    /// Measurement mask over the [`T1Config::poll_backedges`] kinds: bit 0 backward exits and
    /// calls, bit 1 loop heads, bit 2 indirect exits (all set by default). Clearing a bit is
    /// unsound for preemption; it exists to attribute the cost (`ROX_T1_POLL_MASK`).
    pub poll_mask: u8,
    /// Compile every block as exactly one guest instruction that is always entered at its root.
    ///
    /// A deterministic system dispatcher hands one guest instruction to the translator per
    /// scheduling turn. With this switch on the translator knows that no edge ever enters a
    /// block's body entry: chaining, call pairing and the shadow-map probe are disabled, so the
    /// only way in is the root prologue and the only way out is the block's own epilogue. That
    /// makes a precise, per-block home mask set correct even with [T1Config::chain] on:
    /// [home_masks] then moves only the homes the single instruction reads and writes instead
    /// of loading and spilling the whole static home set around every guest instruction.
    ///
    /// A block whose instruction can reach a helper call (a load/store under
    /// [T1Config::system_mem], or any instruction [crate::helper] covers) keeps the full home
    /// set, because a helper observes and rewrites the architectural register file and the
    /// generated cold path spills and reloads every home around it.
    ///
    /// [T1Config::chain] may stay on so the helper and native-memory templates remain
    /// available; this switch only stops the compiler from emitting inter-block edges. It is
    /// meant for a translator compiled with [T1Config::max_insns] of one and a dispatcher that
    /// calls [crate::T1::run_block_system] once per guest instruction.
    pub single_step: bool,
    /// Emit native T1 templates for the hottest simple SVE instructions instead of a helper call.
    ///
    /// On by default. The covered instructions are `PTRUE`, the predicated
    /// `ADD/SUB/AND/ORR/EOR` group and the contiguous same-size `LD1B/H/W/D`/`ST1B/H/W/D`
    /// loads and stores ([crate::sve]). They are emitted as an x86 element loop over the live
    /// vector length, so they need neither a Rust call nor the guest-home spill/reload that a
    /// helper call pays. Every other SVE/SME instruction keeps the helper fallback, and turning
    /// this off falls back to the helper for every one of them.
    ///
    /// The template parks the guest flags exactly like a helper call (none of these instructions
    /// writes NZCV) and does not depend on chaining, so it works under every register map and
    /// with [T1Config::chain] off.
    pub native_sve: bool,
    /// Emit native T1 templates for the hot Advanced SIMD (NEON) instructions.
    ///
    /// On by default. The covered instructions are the integer three-same
    /// `ADD/SUB/AND/ORR/EOR/CMEQ/CMGT`, `SMAX/UMAX/SMIN/UMIN`, `SABD/UABD`, `SABA/UABA`,
    /// `SQADD/UQADD/SQSUB/UQSUB` (including their exact `FPSR.QC` saturation flag),
    /// `SHADD/UHADD/SHSUB/UHSUB`, `SRHADD/URHADD` and `MUL`; the `SHL/SSHR/USHR` immediate
    /// shifts; `ABS`/`NEG`; `REV16`/`REV32`/`REV64`; the by-element `MUL/MLA/MLS`; the
    /// across-lane `ADDV/SMAXV/UMAXV/SMINV/UMINV`; `LD1R`; the 8/16-bit `SSHL/USHL` fast
    /// path; and the floating-point three-same `FADD/FSUB/FMUL/FDIV/FMIN/FMAX/FMLA/FMLS` at
    /// `.2s`/`.4s`/`.2d` ([crate::neon]). They are emitted as a short SSE2/SSSE3/SSE4
    /// sequence over the guest vector, so a NEON loop no longer leaves the JIT: the `advsimd`
    /// benchmark kernel went from 900 ms to 4.3 ms per run at the gate size (1.5x faster than
    /// qemu-aarch64 8.2.2 on the same host; see `tests/neon_cost.rs` for the in-process
    /// native-versus-whole-block-fallback measurement).
    ///
    /// The floating-point templates are a fast path with a cold fallback: a non-default FPCR,
    /// a NaN or infinity operand, an invalid operation or an underflow-boundary result takes a
    /// helper call for that one instruction, so the reference softfloat semantics (NaN
    /// propagation, default NaN and the cumulative `FPSR` flags) are never guessed. The
    /// 8/16-bit `SSHL/USHL` templates likewise fast-path a broadcast shift count and take the
    /// helper for a per-lane one, because the host variable shift is a single count.
    ///
    /// Every other NEON instruction keeps the helper fallback (or, with
    /// [T1Config::helper_calls] off, the whole-block refusal), exactly as before. Turning this
    /// switch off restores the pre-change code for every NEON instruction and is the kill
    /// switch the differential tests run.
    pub native_neon: bool,
    /// Keep `CpuState::z` alias-consistent after every native NEON write of a V register.
    ///
    /// Architecturally a V-register write also writes the low 128 bits of Zn and zeroes the
    /// rest. The translated code does that lazily: a native template writes `CpuState::v`
    /// alone and each store of a register to `CpuState::v` marks it in `CpuState::z_stale`
    /// (one byte); `CpuState::sync_z` rebuilds the marked Z registers before anything reads
    /// Z: every return from translated code and every helper call (in Rust), and every native
    /// SVE template that reads the Z storage (an inline check, once per run of consecutive
    /// SVE instructions). The 128-bit SVE fast paths work on the V file directly and need no
    /// check at all.
    ///
    /// Only a persona with SVE or SME can observe Z (signal frames, SVE instructions,
    /// SMSTART), so a caller that knows the guest has neither may switch this off and drop
    /// the marks too. The default (on) is always correct.
    pub neon_z_alias: bool,
    /// Keep the guest V registers a block's native NEON templates use in `xmm8`..`xmm15`
    /// between instructions, writing them back only before the block exits or something else
    /// reads `CpuState::v`.
    pub neon_vreg_cache: bool,
    /// Let the AVX2 SVE fast paths ([crate::sve_fast]) access guest memory directly, without
    /// the page probe the generic SVE load/store templates call: inactive lanes still never
    /// fault (`vpmaskmov`), but a fault on an active lane is a host fault, exactly like the
    /// scalar T1 loads and stores under an identity-mapped guest. Off by default, so an embedder
    /// whose guest memory is not mirrored by the host mapping keeps precise SVE faults.
    pub sve_fast_memory: bool,
    /// Inline fast paths for helper-class instructions whose common case is a few host
    /// instructions (the SVE element counts, the FEAT_MOPS sequences), with the helper call as
    /// the cold fallback. On by default; off restores the plain helper call.
    pub inline_helper_ops: bool,
    /// Native templates for the guest's atomics and barriers (docs/design/PARALLEL-THREADS.md
    /// section 4): LSE read-modify-writes and CAS/CASP as `lock`-prefixed x86 instructions,
    /// store-exclusive (single and pair) as `lock cmpxchg`/`cmpxchg16b` against the monitor's
    /// recorded value, `CLREX`, and `DMB`/`DSB` as a host fence. On by default: every one of
    /// them is atomic across host threads and cheaper than the dispatcher exit and T0 step it
    /// replaces. Off is the kill switch the differential tests use.
    pub native_atomics: bool,
    /// Compile a store-release (`STLR`, `STLUR`) as `xchg` instead of `mov`.
    ///
    /// x86 TSO may let a plain store pass a later load, which RCsc forbids between a
    /// store-release and a later load-acquire (`seq_cst` Dekker patterns). `xchg` is a full
    /// barrier and closes that gap at about 20 cycles per release. A single host thread (or a
    /// guest without writable shared mappings) cannot observe the difference, so it is off by
    /// default. The parallel-threads runtime uses [`T1Config::lazy_release`] instead and
    /// keeps this form as its kill switch (`ROX_STLR=xchg`).
    pub store_release_xchg: bool,
    /// The lazy release barrier (docs/design/05-memory.md section 4,
    /// docs/design/PARALLEL-THREADS.md section 25): a store-release stays a plain `mov` and
    /// marks `CpuState::rel_pending`; an RCsc load-acquire (`LDAR*`, `LDLAR*`) tests the mark
    /// and, when it is set, drains the store buffer with one locked instruction that also
    /// clears it. The store-load fence is paid only where a load-acquire really follows a
    /// store-release on the same thread, never more often than once per store-release.
    /// Neither sequence writes EFLAGS. Ignored when [`T1Config::store_release_xchg`] is on.
    pub lazy_release: bool,
    /// Strict exclusives (`ROX_STRICT_EXCLUSIVE=1`): no native template for a load/store
    /// exclusive or an LSE atomic, so each one leaves the block and T0 executes it under
    /// `rox_interp`'s reservation-granule generations (`rox_interp::set_strict_exclusive`).
    /// Slow by design; off by default.
    pub strict_exclusive: bool,
    /// Inline small leaf callees at their direct call sites.
    ///
    /// A block that ends in a direct `BL` whose callee is a short run of code ending in
    /// `RET x30` (forward conditional branches allowed) is translated together with that
    /// callee as one call-inlining region ([`crate::region::LeaveKind::Inline`]): the `BL`
    /// only writes the link, the callee's instructions follow in line, and its `RET` is a
    /// compare of `x30` with the link that falls into the continuation's chain exit. The
    /// paired host call and return, their frame check, the two block boundaries and the
    /// flag packs at them disappear. The region emitter owns every correctness obligation
    /// (the guard makes a callee that changes `x30` exact), so a refused plan simply leaves
    /// the ordinary paired call. Off in [`T1Config::default`]; the CLI enables it
    /// (`ROX_T1_INLINE_CALLS=0` is the kill switch).
    pub inline_calls: bool,
    /// Run the guest's libc string and memory routines as native host code.
    ///
    /// A block whose entry is the exact code of a known musl or glibc `memcpy`, `memmove`,
    /// `memset`, `memcmp`, `strlen`, `memchr`, `strchr`, `strchrnul` or `strcmp`
    /// ([rox_thunks::recognise]) gets the routine's host implementation in front of its
    /// first instruction: it computes the result the guest code would, writes x0 and returns
    /// like the routine's `RET`. Anything it does not reproduce exactly (a host fault on a
    /// guest access, an overlapping `memcpy`, a huge length) runs the guest code instead.
    /// The block's guest range is the whole routine. User mode only. Off in
    /// [`T1Config::default`]; the CLI enables it (`ROX_THUNKS=0` is the kill switch).
    pub thunks: bool,
    /// **Unsound, opt-in:** translated floating-point arithmetic stops accumulating the FPSR
    /// cumulative exception flags.
    ///
    /// The exact templates prove, per operation, that the host result raised nothing the
    /// guest FPSR does not already hold (a result range check, with a flag-exact path behind
    /// it). With this on, scalar and vector FADD/FSUB/FMUL/FDIV/FSQRT skip that proof: only a
    /// NaN result still leaves the fast path. Values stay bit-exact; a guest that reads FPSR
    /// (`fetestexcept`, `feclearexcept` round trips, libm paths that probe flags) can miss
    /// IOC/DZC/OFC/UFC/IXC raised by those instructions. Off in [`T1Config::default`]; the
    /// CLI enables it with `ROX_FP_NO_FLAGS=1`.
    pub fp_no_flags: bool,
    /// **Unsound, opt-in:** with [`T1Config::fp_no_flags`], a NaN result of those instructions
    /// is the host's.
    ///
    /// x86 and AArch64 agree on every non-NaN result and on a single quiet NaN operand. They
    /// differ for an invalid operation without a NaN operand (the host's default NaN has the
    /// sign bit set, the architecture's does not) and for a quiet NaN first operand with a
    /// signalling second one (the host keeps the first). With this on the NaN check is
    /// dropped as well, so those results keep the host pattern: visible to guests that print
    /// or bit-compare NaNs or box values in NaN payloads. It has no effect without
    /// `fp_no_flags`. Off in [`T1Config::default`]; the CLI enables it with
    /// `ROX_FP_HOST_NAN=1`.
    pub fp_host_nan: bool,
    /// Exact floating point through host exception traps (docs/design/FP-TRAP.md).
    ///
    /// Generated code runs with the host `MXCSR` invalid, divide-by-zero, overflow and
    /// underflow exceptions **unmasked** ([`crate::FP_TRAP_MXCSR`]): the FADD/FSUB/FMUL/FDIV/
    /// FSQRT fast paths are then the bare host operation, and the rare operation that would
    /// raise one of those flags (or produce a NaN the architecture defines differently) is a
    /// host `SIGFPE` at a recorded site ([`crate::T1::fp_trap_resume`]), resumed on the
    /// template's flag-exact path. Every call out of generated code and every return to Rust
    /// restores the masked host `MXCSR`.
    ///
    /// The embedder must route host `SIGFPE` (and the single-step `SIGTRAP` of an unrecorded
    /// site) to the translator, so this is off in [`T1Config::default`]; the user-mode CLI
    /// enables it (`ROX_FP_TRAP=0` is the kill switch). Ignored with `fp_no_flags`.
    pub fp_trap: bool,
}

impl T1Config {
    /// Whether generated code really runs with the trapping `MXCSR` ([`T1Config::fp_trap`]):
    /// not with the flag-free shortcut (nothing to trap for) and not in system mode (no host
    /// signal routing there).
    pub const fn fp_trap_active(&self) -> bool {
        self.fp_trap && !self.fp_no_flags
    }

    /// Whether every chained run must keep returning through body entries: the retired
    /// counter or the interrupt poll is on, so no back edge may stay inside a block.
    pub fn bounded_chains(&self) -> bool {
        self.count_retired || self.poll_interrupt
    }

    /// Whether blocks carry a poll entry that backward edges link to ([`T1Config::poll_entry`]).
    /// Only chainable blocks have edges to link.
    pub fn poll_entries(&self) -> bool {
        self.poll_backedges && self.poll_entry && self.chain && !self.single_step
    }

    /// Whether indirect probes read `CpuState::indirect_base` instead of polling
    /// ([`T1Config::poll_indirect_base`]).
    pub fn poll_indirect(&self) -> bool {
        self.poll_backedges && self.poll_indirect_base && self.chain && !self.single_step
    }

    /// A stable fingerprint of every option that changes generated code or inter-block
    /// contracts, for the persistent cache header.
    ///
    /// The [`crate::CODEGEN_VERSION`] is folded in, so a cache built by an older template set is
    /// rejected even when the options are identical. A cache image may only be imported into a
    /// translator with the same fingerprint: the
    /// bytes were emitted under these settings, the chain and dispatch maps replay them under
    /// the same rules, and a mismatched register map or flag policy would break the body-entry
    /// ABI that chained edges rely on.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        hash = fnv_u64(hash, u64::from(crate::CODEGEN_VERSION));
        hash = fnv_u64(hash, self.register_map.fingerprint());
        hash = fnv_u64(hash, self.max_insns as u64);
        hash = fnv_byte(
            hash,
            match self.flags_policy {
                FlagsPolicy::Strict => 0,
                FlagsPolicy::AbiFlags => 1,
            },
        );
        for enabled in [
            self.chain,
            self.flag_liveness,
            self.direct_conditions,
            self.caller_flags,
            self.call_site_flags,
            self.call_pairing,
            self.indirect_dispatch,
            self.decode_cache,
            self.template_shapes,
            self.value_cache,
            self.coalesce_flag_saves,
            self.lahf_flag_saves,
            self.remat_flag_saves,
            self.compact_exits,
            self.split_at_unsupported,
            self.pack_masks,
            self.shared_home_sequences,
            self.shared_exit_stubs,
            self.stub_pool,
            self.helper_calls,
            self.helper_memory,
            self.helper_sysreg,
            self.system_mem,
            self.system_mem_native,
            self.count_retired,
            self.single_step,
            self.native_sve,
            self.native_neon,
            self.neon_z_alias,
            self.neon_vreg_cache,
            self.sve_fast_memory,
            self.inline_helper_ops,
        ] {
            hash = fnv_byte(hash, u8::from(enabled));
        }
        // Folded only when set, so every fingerprint without it is unchanged.
        if self.abi_return_flags {
            hash = fnv_byte(hash, 0xa5);
        }
        if self.abi_call_flags {
            hash = fnv_byte(hash, 0xcf);
        }
        if self.loop_registers {
            hash = fnv_byte(hash, 0x5a);
        }
        if self.retired_budget_only {
            hash = fnv_byte(hash, 0x69);
        }
        if self.superblocks {
            hash = fnv_byte(hash, 0x3c);
        }
        if self.inline_calls {
            hash = fnv_byte(hash, 0x1c);
        }
        if self.thunks {
            hash = fnv_byte(hash, 0x7b);
        }
        if self.fp_no_flags {
            hash = fnv_byte(hash, 0xf1);
        }
        if self.fp_no_flags && self.fp_host_nan {
            hash = fnv_byte(hash, 0xf2);
        }
        if self.fp_trap {
            hash = fnv_byte(hash, 0xf3);
        }
        if self.count_indirect_hits {
            hash = fnv_byte(hash, 0x96);
        }
        if self.poll_interrupt {
            hash = fnv_byte(hash, 0xc3);
        }
        if !self.native_atomics {
            hash = fnv_byte(hash, 0x77);
        }
        if self.store_release_xchg {
            hash = fnv_byte(hash, 0x1d);
        }
        if self.lazy_release {
            hash = fnv_byte(hash, 0x2e);
        }
        if self.strict_exclusive {
            hash = fnv_byte(hash, 0x5a);
        }
        // Native AES templates emit AES-NI only on hosts that have it, so an image built on
        // such a host must not be imported on one without it.
        if self.native_neon && crate::neon::host_has_aes() {
            hash = fnv_byte(hash, 0xae);
        }
        if self.poll_backedges {
            hash = fnv_byte(hash, 0x3b);
        }
        if self.poll_entries() {
            hash = fnv_byte(hash, 0x5e);
        }
        if self.poll_indirect() {
            hash = fnv_byte(hash, 0x4d);
        }
        if self.layout_pad != 0 {
            hash = fnv_byte(hash, 0xa7);
            hash = fnv_byte(hash, self.layout_pad);
        }
        hash
    }
}

impl Default for T1Config {
    fn default() -> Self {
        T1Config {
            register_map: RegisterMap::t1_default(),
            max_insns: 64,
            flags_policy: FlagsPolicy::Strict,
            chain: true,
            flag_liveness: true,
            direct_conditions: true,
            caller_flags: false,
            abi_return_flags: false,
            abi_call_flags: false,
            // Off by default: measured as a loss on CoreMark (see the switch's docs).
            call_site_flags: false,
            call_pairing: true,
            indirect_dispatch: true,
            decode_cache: true,
            template_shapes: true,
            value_cache: true,
            loop_registers: true,
            superblocks: true,
            count_indirect_hits: false,
            coalesce_flag_saves: true,
            lahf_flag_saves: true,
            remat_flag_saves: true,
            cache_flag_liveness: true,
            compact_exits: true,
            precompute_home_sequences: true,
            shared_home_sequences: true,
            shared_exit_stubs: true,
            stub_pool: false,
            split_at_unsupported: true,
            pack_masks: true,
            // The helper template keeps SVE blocks in the JIT; its memory half needs the
            // caller to hand `run_block_with_mem` a memory object, so it is opt-in.
            helper_calls: true,
            helper_memory: false,
            // Off by default: only a full-system dispatcher installs a system-register thunk.
            helper_sysreg: false,
            // Off by default: a user-mode guest is identity-mapped and one direct host access is
            // the whole point. The system executor opts in when it has a stage-1 memory object.
            system_mem: false,
            // Off by default: only the full-system dispatcher installs a memory-operation thunk.
            system_mem_native: false,
            system_tlb: None,
            count_retired: false,
            retired_budget_only: false,
            poll_interrupt: false,
            poll_backedges: false,
            poll_entry: false,
            poll_indirect_base: false,
            layout_pad: 0,
            poll_mask: 0xff,
            single_step: false,
            native_sve: true,
            native_neon: true,
            neon_z_alias: true,
            neon_vreg_cache: true,
            sve_fast_memory: false,
            inline_helper_ops: true,
            native_atomics: true,
            store_release_xchg: false,
            lazy_release: false,
            strict_exclusive: false,
            inline_calls: false,
            thunks: false,
            fp_no_flags: false,
            fp_host_nan: false,
            fp_trap: false,
            system_page_local_below: 0,
        }
    }
}
