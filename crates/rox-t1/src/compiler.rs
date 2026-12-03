//! The template compiler and the [T1] facade.
//!
//! One block in, one blob of x86-64 out. The pipeline is:
//!
//! 1. fetch and decode guest words through [rox_mem::Memory] until a terminator or
//!    [T1Config::max_insns];
//! 2. compute guest-flag liveness backwards over the block;
//! 3. emit a prologue that installs NZCV into EFLAGS if the block reads flags first;
//! 4. emit one template per instruction, guarding the flag-clobbering ones while flags live;
//! 5. emit the shared epilogues (park NZCV, write pc, return an exit code);
//! 6. resolve label fixups and hand the bytes to the code cache.

use alloc::vec::Vec;
use core::ops::Deref;

use rox_a64::{
    AddSubOp, AtomicOp, BitfieldOp, Cond, CondSelectOp, CountOp, Extend, ExtendType, Inst,
    LogicalOp, MemAddr, MoveWideOp, Op, Persona, Reg, Shift, ShiftType, SysOp, decode,
};
use rox_asm::{
    AluOp, Assembler, Code, Cond as X86Cond, Label, Mem, Reg as HReg, ShiftCount, ShiftOp, Size,
};
use rox_cache::Cache;
use rox_mem::Memory;
use rox_state::CpuState;

use crate::abi::{
    DISPATCH_INDEX, DISPATCH_TARGET, LR, NZCV_OFF, PC_OFF, SC0, SC1, SC2, SP_OFF, STATE, TPIDR_OFF,
    WRITEBACK, X_OFF, X_STRIDE, XZR,
};
use crate::block::{BlockExit, BlockKind, TranslatedBlock};
use crate::call::{
    CAPACITY as CALL_DEPTH, CURRENT_INSNS_OFF, CURRENT_PC_OFF, CallFrame, DISPATCH_OFF,
    FRAME_PTR_OFF, HITS_OFF, HOST_LIMIT_OFF, HOST_SP_OFF, LIMIT_OFF, MISSES_OFF,
    PROFILE_BUDGET_OFF, PROFILE_OFF, RETIRED_OFF,
};
use crate::chain::{ChainMap, ChainSite, ChainStats};
use crate::config::{FlagsPolicy, T1Config};
use crate::decode_cache::{DecodeCache, DecodeCacheStats, DecodedLookup};
use crate::dispatch::{self, IndirectStats};
use crate::error::T1Error;
use crate::flags::{CallKind, FlagAnalysis, FlagMask, FlagNeed};
use crate::helper::SystemHooks;
use crate::persist::{
    BLOCK_ALIGN, CacheImage, CachedBlock, CachedBlockMeta, CachedRegion, ChainPatch, DispatchEntry,
    FaultSite, MAX_BLOCK_CODE, align_up, guest_words_hash, hash_insts,
};
use crate::pool::{StubPool, entry_bytes, entry_len};
use crate::profile::{BlockProfile, FlagExit, InstSpan};
use crate::runner::T1Runner;
use crate::value_cache::ValueCache;

mod job;
pub use job::{CompileJob, EmittedJob, Prepared};

/// Maximum guest call nesting the translator follows when it compiles a callee eagerly.
///
/// Deeper calls still work; the call site simply keeps its dispatcher exit, which is always
/// correct and only slower.
const MAX_CALL_DEPTH: usize = 16;

/// Maximum number of extra blocks one top-level [`T1::compile`] may translate for call pairing.
///
/// A cold path that ends in a direct call should not pull in a whole call graph. The budget is
/// reset whenever translation starts from the dispatcher, so a later site gets its own chance.
const MAX_EAGER_CALLEES: u32 = 64;

/// Exit code: the block wrote pc and the dispatcher should continue there.
pub(crate) const EXIT_NEXT_PC: u64 = 0;
/// Exit code: the block stopped on an SVC and pc names the SVC.
pub(crate) const EXIT_SYSCALL: u64 = 1;
/// Exit code: the block stopped on an HLT and pc names the HLT.
pub(crate) const EXIT_STOP: u64 = 2;

/// lahf: AH = SF:ZF:0:AF:0:PF:1:CF, leaving the flags unchanged.
const LAHF: &[u8] = &[0x9f];

/// `sahf` (load SF:ZF:AF:PF:CF from AH).
const SAHF: &[u8] = &[0x9e];

/// add al, 0x7f: sets OF exactly when al == 1 (used to reinstall a sampled OF).
const ADD_AL_7F: &[u8] = &[0x04, 0x7f];
/// cmc: complement CF (and nothing else), used to flip add polarity to sub polarity.
const CMC: &[u8] = &[0xf5];
/// stc: set CF, which presents the Arm C = 0 of a logic producer in sub polarity.
const STC: &[u8] = &[0xf9];

/// jrcxz +5: jump over the 5-byte jmp that follows, testing RCX without touching EFLAGS.
const JRCXZ_OVER_JMP: &[u8] = &[0xE3, 0x05];

/// Translation-time counters for the flag machinery, for logs, tests and the benchmark note.
///
/// A materialisation is one inline pack of EFLAGS into CpuState::nzcv (the pushfq/popfq round
/// trip); a restore is one unpack of CpuState::nzcv into EFLAGS. Both are per exit and per
/// entry, so they are exactly what flag liveness removes.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct T1Stats {
    /// NZCV packs emitted on exits.
    pub materialisations: u64,
    /// NZCV unpacks emitted on entries and around flag-clobbering templates.
    pub restores: u64,
    /// `BL` sites translated as a host call into a compiled callee and a landing pad.
    pub call_sites: u64,
    /// Blocks translated with their direct callee in line ([`T1Config::inline_calls`]).
    pub inlined_calls: u64,
    /// Eager callees replayed from the [crate::BlockSource] instead of translated.
    pub source_replays: u64,
    /// Blocks translated with a native libc routine in front ([`T1Config::thunks`]).
    pub thunks: u64,
    /// `RET x30` templates that validate the pushed link and can return with a host `ret`.
    pub call_returns: u64,
    /// `BR`/`BLR`/`RET` exits emitted with a shadow-map dispatch probe.
    pub indirect_sites: u64,
    /// Interrupt polls emitted under [T1Config::poll_backedges] (exit sites and loop heads).
    pub poll_sites: u64,
    /// Blocks translated.
    pub blocks: u64,
    /// Chain sites whose successor was already published when the site was emitted.
    pub chain_sites_known: u64,
    /// Host bytes of generated code, over every translated block.
    ///
    /// This is the code-size half of the density measurement: the ratio of
    /// [`T1Stats::code_bytes`] to the guest instructions those blocks cover is the
    /// translated-code size per guest instruction.
    pub code_bytes: u64,
    /// Bytes of the root prologues (a shared five-byte `call`, or the inline saves and loads).
    pub prologue_bytes: u64,
    /// Bytes emitted by every exit path: chain sites, alignment nops, flag packs and cold stubs.
    ///
    /// This is the block-boundary half of [`T1Stats::code_bytes`]: with chaining on, an exit
    /// that is patched never runs its cold stub, so these bytes are pure code density.
    pub exit_bytes: u64,
    /// The flag-pack part of [`T1Stats::exit_bytes`].
    pub flag_bytes: u64,
    /// The cold-stub part of [`T1Stats::exit_bytes`].
    ///
    /// One stub per unpatched exit that could not be pooled: the pc store, the exit code and
    /// the jump to the epilogue. Zero for a pooled direct exit, whose cold half is one entry of
    /// [`T1Stats::pool_bytes`].
    pub stub_bytes: u64,
    /// Chain sites whose cold half is a per-PC pool entry.
    pub pool_sites: u64,
    /// Those sites that reused an entry an earlier exit already installed for the same PC.
    pub pool_reuses: u64,
    /// Cold-stub pool entries installed in the code cache.
    pub pool_entries: u64,
    /// Bytes the pool entries occupy.
    ///
    /// They live in the code cache but outside every block, so they are not part of
    /// [`T1Stats::code_bytes`]: the translated total is `code_bytes + pool_bytes` plus the
    /// offset-zero blob.
    pub pool_bytes: u64,
    /// Alignment nops inside [`T1Stats::exit_bytes`], before a chain displacement field.
    pub align_bytes: u64,
    /// Bytes of the per-block epilogues (zero under the shared epilogue).
    pub epilogue_bytes: u64,
    /// Guest registers promoted into a block-local value-cache slot.
    ///
    /// One promotion is one `mov` from `CpuState` that the templates would have emitted anyway;
    /// what it buys is every later use of that register in the same block.
    pub value_promotions: u64,
    /// Cached guest values written back to `CpuState` at a block exit.
    ///
    /// Only dirty slots are written back, so this counts the writes the cache added to the exit
    /// paths, not the promotions.
    pub value_flushes: u64,
    /// Self-loop blocks compiled with loop-local homes ([`T1Config::loop_registers`]).
    pub loop_blocks: u64,
    /// Regions published by [T1::compile_region].
    pub regions: u64,
    /// Guest registers given a loop-local home, summed over those blocks.
    pub loop_regs: u64,
    /// Superblock side exits emitted ([`T1Config::superblocks`]).
    pub side_exits: u64,
    /// Superblock conditional branches over one instruction that stayed inside the block
    /// instead of becoming a side exit.
    pub skips: u64,
    /// Forward conditional branches over several instructions (an `if` arm inside a loop
    /// form) that stayed inside the block instead of becoming a side exit.
    pub hops: u64,
    /// CCMP + B.cond pairs lowered as one branch decision (no NZCV computed on the hot path).
    pub ccmp_fused: u64,
    /// Host instructions that access guest memory directly and carry a recovery stub for a
    /// host fault (see the crate docs, "Guest memory").
    pub fault_sites: u64,
    /// Helper-call templates emitted for instructions T1 has no template for
    /// ([`T1Config::helper_calls`]).
    ///
    /// Each one replaced a whole-block T0 fallback with one host call inside the block, plus the
    /// guest-home spill and reload around it.
    pub helper_sites: u64,
    /// The subset of [`T1Stats::helper_sites`] that needed the guest memory object
    /// ([`T1Config::helper_memory`]).
    pub helper_memory_sites: u64,
    /// Native SVE templates emitted ([`T1Config::native_sve`], [crate::sve]).
    ///
    /// Each one replaces a helper call for a PTRUE, a predicated integer op or a contiguous
    /// LD1/ST1 with an inline x86 element loop over the live vector length.
    pub native_sve_sites: u64,
    /// Cold helper-call fallbacks attached to native SVE/SME templates.
    ///
    /// The floating-point templates, the page-probed LD1/ST1 pair and the ZERO/MOVA state guards
    /// branch to one when the fast path cannot be exact: a non-default FPCR, a NaN or infinity
    /// operand, an invalid or underflow-boundary result, an inaccessible page or a disallowed
    /// PSTATE.ZA/SM. The helper then raises the architectural result or Trap.
    pub native_sve_fallbacks: u64,
    /// Native NEON templates emitted ([`T1Config::native_neon`], [crate::neon]).
    ///
    /// Each one replaces a whole-block T0 fallback (or a helper call) for a hot Advanced SIMD
    /// instruction with a short SSE2/SSSE3/SSE4 sequence over the guest vector.
    pub native_neon_sites: u64,
    /// Self-loop blocks whose guest vector registers stay in host registers across iterations.
    pub neon_loop_resident: u64,
    /// Cold helper-call fallbacks attached to native NEON floating-point templates.
    ///
    /// Every floating-point template carries one: a non-default `FPCR`, a NaN or infinity
    /// operand, an invalid operation or an underflow-boundary result branches to it, so the
    /// reference softfloat semantics are preserved for exactly the cases SSE cannot match.
    /// Integer templates have no fallback and never increment it.
    pub native_neon_fallbacks: u64,
    ///
    /// Each one would otherwise have unpacked the tuple into EFLAGS at its entry and packed it
    /// back at its exit; the direct form leaves it in `CpuState` for the whole block.
    pub direct_entries: u64,
    /// Conditional exits that decide their condition straight from `CpuState::nzcv`.
    ///
    /// Each one replaces an NZCV restore plus a `jcc` on EFLAGS with one or two bit tests on
    /// the tuple, and its exit arms leave the tuple untouched instead of packing it again.
    /// Zero when [`T1Config::direct_conditions`] is off.
    pub direct_conditions: u64,
    /// Exit arms emitted as a conditional NZCV pack for a trusted-return caller.
    ///
    /// The arm first tests the caller-liveness byte in the call frame and only takes the pack
    /// path when a call site whose continuation reads flags has been translated. These are the
    /// packs [`T1Config::caller_flags`] removes on programs whose calls do not carry flags.
    pub caller_flags_sites: u64,
    /// False-to-true transitions of the caller-liveness bit.
    ///
    /// Each one is the moment a static policy would have had to recompile or invalidate every
    /// optimistic block. The conditional form needs no recompilation: the already emitted exits
    /// simply observe the bit.
    pub caller_flags_bumps: u64,
    /// Blocks re-materialised because a late live caller invalidated an optimistic policy.
    ///
    /// Zero by construction for the conditional caller-liveness bit; the field exists so a
    /// future static policy can report the alternative and the A/B can compare them.
    pub caller_flags_recompiles: u64,
    /// Paired call sites that installed a per-call-site liveness byte.
    ///
    /// Each of them also saves the caller's return context, so this is the static cost of
    /// [`T1Config::call_site_flags`]: two host instructions to save the caller's byte plus one
    /// store for the live and dead kinds (an inheriting site installs nothing).
    pub call_site_flags_sites: u64,
    /// Those call sites whose continuation (or one of its own continuations) reads the flags.
    ///
    /// A live site installs a nonzero byte, so every flag-pass-through region it enters packs;
    /// a dead site installs zero and the region skips the packs.
    pub call_site_flags_live: u64,
    /// Call sites whose continuation only passes the flags on to *its* caller.
    ///
    /// Such a site installs nothing: the byte keeps the caller's value, which is the inherited
    /// context, so a mixed call graph costs only the two-instruction save here.
    pub call_site_flags_inherit: u64,
    /// The remaining call sites: the byte is zero and the region below it may skip its packs.
    pub call_site_flags_dead: u64,
    /// Exit packs emitted as a `movzx` + `jrcxz` over the return-context byte.
    ///
    /// These are the packs [`T1Config::call_site_flags`] makes conditional. A site whose
    /// unconditional mask is empty tests the byte and packs all four or nothing; one that also
    /// needs a mask unconditionally gets two pack bodies (all four on the live arm, the mask on
    /// the dead one), because one pack consumes EFLAGS and a second one cannot sample it again.
    pub ctx_gate_sites: u64,
    /// Coalesced flag saves emitted as `lahf`/`sahf` (no stack-engine traffic).
    pub flag_saves_lahf: u64,
    /// Coalesced flag saves emitted on the host stack (`lahf`/`seto`/`push`, restored with
    /// `pop`/`add al, 0x7f`/`sahf`).
    pub flag_saves_stack: u64,
    /// Flag saves replaced by re-executing the producer at the reader (`cmp`/`test`).
    pub flag_saves_remat: u64,
    /// Cross-block live-in queries issued while translating.
    pub flag_queries: u64,
    /// Block summaries visited by those queries, including memoised roots.
    pub flag_query_nodes: u64,
    /// NZCV packs that write fewer than all four flag bits.
    ///
    /// They are emitted where the analysis proved that the successor reads only a subset: a
    /// `B.cond` that tests `Z` needs one byte of the tuple, not four. Only counted while
    /// [`T1Config::pack_masks`] is on.
    pub partial_packs: u64,
    /// Packs per bit mask, indexed by the four-bit field (N = 8, Z = 4, C = 2, V = 1).
    ///
    /// `pack_masks[0b1111]` is the full pack; every other nonzero entry is a partial one. The
    /// histogram is the profile of what a given guest actually has to pack.
    pub pack_masks: [u64; 16],
}

/// A dropped block's code length and fault sites (`CachedBlockMeta::fault_sites` form).
type DeadFaults = (u32, Vec<(u32, u32, u64)>);

/// What [T1::invalidate_range] dropped.
///
/// The guest PCs are exactly the blocks whose guest range intersected the invalidated range, so
/// a dispatcher can drop its own block handles for them and nothing else.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct InvalidationReport {
    /// Guest PCs of the dropped blocks, ascending.
    pub guest_pcs: Vec<u64>,
}

impl InvalidationReport {
    /// Number of blocks dropped.
    pub fn len(&self) -> usize {
        self.guest_pcs.len()
    }

    /// Whether nothing was dropped.
    pub fn is_empty(&self) -> bool {
        self.guest_pcs.is_empty()
    }
}

/// What one [T1::publish_cached_blocks] did.
#[derive(Clone, Default, Debug)]
pub struct PublishReport {
    /// Blocks written and published.
    pub published: usize,
    /// Guest PCs of blocks left unpublished because a paired-call callee was unavailable.
    pub dropped: Vec<u64>,
    /// Shadow-dispatch entries republished with the blocks.
    pub dispatch_entries: usize,
    /// Handles for the published blocks, in the order they were published.
    pub handles: Vec<TranslatedBlock>,
}

impl PublishReport {
    /// Number of blocks dropped instead of published.
    pub fn dropped_len(&self) -> usize {
        self.dropped.len()
    }
}

/// The result of one tracked system-mode run: the block (or chain) exit and the number of
/// guest instructions that actually retired.
#[derive(Debug)]
pub struct SystemRun {
    /// The exit the chain ended on.
    pub exit: Result<BlockExit, T1Error>,
    /// Guest instructions retired by every block the chain completed, including the prefix of
    /// a block that faulted, and excluding a terminating `SVC`/`HLT` that did not run.
    pub retired: u64,
}

/// The T1 template JIT.
///
/// Holds translation options and the per-PC chain map: translated code lives in a
/// [rox_cache::Cache] owned by the caller, so the same T1 can feed several caches and a cache
/// can outlive it. The chain map is dropped automatically when a different cache is used.
#[derive(Debug)]
pub struct T1 {
    config: T1Config,
    chains: ChainMap,
    /// The primary runner: the per-thread run-time state (the shadow-map indirect table, its
    /// probe counters, the active call frame) of the thread that translates, which every
    /// entry point without a runner argument uses ([crate::runner]).
    runner: T1Runner,
    /// Cross-block flag liveness: memoised live-in answers, backed by the decode cache's
    /// per-PC flag summaries.
    flags: FlagAnalysis,
    /// Per-PC decoded blocks and their flag summaries, shared by translation and the flag
    /// analysis.
    decode_cache: DecodeCache,
    /// Per-PC metadata of every block published into the current cache, for the persistent
    /// cache image. Holds no code bytes: [T1::cache_image] reads those back from the cache.
    cache_meta: alloc::collections::BTreeMap<u64, CachedBlockMeta>,
    /// An upper bound on `guest_bytes` over `cache_meta` (it only grows), so a range
    /// invalidation looks at the PCs that can reach the range and not at every block.
    cache_meta_span: u32,
    /// `(callee, caller)` for every `cache_meta` block published with a paired call: the
    /// reverse of `CachedBlockMeta::call_target`, so dropping a block finds the callers that
    /// embed its entry without a pass over every block. Entries are only removed with the
    /// whole registry, so a reader confirms each one against `cache_meta`.
    callers: alloc::collections::BTreeSet<(u64, u64)>,
    /// Fault sites of blocks that were dropped while the cache kept their bytes, by block
    /// offset: `(code length, sites)` in `CachedBlockMeta::fault_sites` form. Another host
    /// thread can still be inside a dropped block (it leaves at its next poll), and a guest
    /// fault it takes there must still find its recovery stub ([T1::fault_resume_on]).
    dead_faults: alloc::collections::BTreeMap<u32, DeadFaults>,
    /// The guest byte ranges `[start, end)` of every published region, by entry PC. A region
    /// is a `cache_meta` block whose guest code is not one contiguous run, so invalidation
    /// consults this list as well.
    regions: alloc::collections::BTreeMap<u64, Vec<(u64, u64)>>,
    /// The callees whose entry address each region embeds in a paired call, by region entry
    /// PC. Only meaningful for a PC that is in `regions`.
    region_calls: alloc::collections::BTreeMap<u64, Vec<u64>>,
    /// Entry PCs of the T1 blocks that loop inside themselves (see [T1::inner_loop_blocks]).
    inner_loops: alloc::collections::BTreeSet<u64>,
    /// Entry PCs translated since the last [`T1::take_fresh_blocks`].
    fresh: Vec<u64>,
    /// Executable-view base of the cache `cache_meta` describes; 0 when unbound.
    cache_base: u64,
    /// Accumulated flag-work counters.
    stats: T1Stats,
    /// Whether the last [T1::run_block_limited] ended because a `YIELD` spent its budget.
    last_yielded: core::cell::Cell<bool>,
    /// Guest PCs whose block T1 refused, with the error it refused with.
    ///
    /// A dispatcher retries [T1::compile] for every PC without a translated block, so an
    /// untranslatable instruction used to cost a full fetch, decode and block-liveness scan on
    /// every execution. Remembering the refusal turns that into one map lookup. Only
    /// [T1Error::Unsupported] is remembered: it is a pure function of the guest instruction
    /// words and the persona, so it cannot go stale unless the guest rewrites its code (call
    /// [T1::reset_chains] then).
    refused: alloc::collections::BTreeMap<u64, T1Error>,
    /// Entry PCs of the translations currently on the stack, for eager call pairing.
    ///
    /// The stack gives both the current nesting depth and cycle detection: a `BL` back into a
    /// block that is still being translated keeps its dispatcher exit instead of recursing
    /// forever.
    compile_stack: Vec<u64>,
    /// Remaining eager callee translations for the current top-level compile.
    eager_budget: u32,
    /// Entry PCs of the regions [`T1::compile`] made by inlining a call
    /// ([`T1::compile_inlined_call`]). Only meaningful for a PC that is in `regions`: an
    /// entry may outlive its region, and a later publish under the PC clears it.
    inline_regions: alloc::collections::BTreeSet<u64>,
    /// Recorded blocks to replay before translating an eager callee ([crate::BlockSource]).
    /// A fresh translator (a reconfiguration, a fork child's) has none.
    block_source: Option<alloc::boxed::Box<dyn crate::BlockSource>>,
    /// Whether the configured register map passes [`RegisterMap::is_supported`].
    ///
    /// The map is fixed for the life of the translator, so the check runs once instead of on
    /// every compile (a dispatcher retries compile for every PC without a block).
    map_supported: bool,
    /// Whether blocks translated from now on are recorded in [`T1::profile`].
    profiling: bool,
    /// The recorded per-block code-density profile, oldest first.
    profile: Vec<BlockProfile>,
    /// Pre-encoded root prologue and shared epilogue for the all-homes mask set.
    ///
    /// Present when chaining (or a disabled template-shape switch) makes every block use the
    /// same mask set; see [HomeSequences].
    home_sequences: Option<HomeSequences>,
    /// The shared out-of-line sequences installed in the cache this translator last bound to.
    ///
    /// `None` means this cache uses per-block prologues and epilogues: it already had bytes when
    /// the translator first compiled into it (so offset zero was not free) or the shared
    /// sequences are switched off. See [HomeSequences::shared].
    shared_home: Option<SharedHome>,
    /// Cache base the shared-sequence attempt refers to, installed or not.
    shared_base: Option<u64>,
    /// The block-entry profile, while one is being collected.
    entry_profile: EntryProfile,
    /// The per-PC cold-stub pool installed in the cache this translator last bound to.
    ///
    /// Keyed by guest PC and bound to one cache by executable-view base, like the chain map:
    /// an entry is an absolute cache address, so a cache change drops the pool.
    pool: StubPool,
    /// Bumped whenever a block leaves the indirect tables (an invalidation, a reset, a cache
    /// change): a [T1Runner] that last synchronised at an older value flushes its table
    /// ([T1::sync_runner]). The primary runner is kept current directly.
    code_epoch: u64,
    /// Guest PCs dropped since the last [T1::take_dropped], while `dropped_all` is false.
    dropped_pcs: Vec<u64>,
    /// Something other than a list of blocks was dropped since the last [T1::take_dropped]
    /// (a whole table, a rebind to another cache).
    dropped_all: bool,
    /// End of the layout [T1::reserve_cached_layout] reserved in the bound cache.
    image_reserved: u32,
    /// `(offset, end)` of every block [T1::publish_cached_block] replayed, by offset.
    image_layout: alloc::collections::BTreeMap<u32, u32>,
    /// Bumped by everything that can make a prepared [CompileJob] wrong: a dropped block, a
    /// reset, a cache change, an entry-profile transition ([T1::compile_finish] compares it).
    job_gen: u64,
    /// [T1::compile_prepare] is running: the top-level block stops before emission.
    defer_emit: bool,
    /// The job the deferring compile left for [T1::compile_prepare].
    deferred: Option<alloc::boxed::Box<CompileJob>>,
}

impl T1 {
    /// Create a translator with the given options.
    pub fn new(config: T1Config) -> T1 {
        // The pre-encoded per-block sequences are only useful when every block moves the same
        // mask set; the shared blob additionally needs the chaining contract to be live.
        let home_sequences = if (config.precompute_home_sequences
            && (config.chain || !config.template_shapes))
            || (config.shared_home_sequences && config.chain)
        {
            HomeSequences::build(&config, all_homes(&config)).ok()
        } else {
            None
        };
        let mut flags = FlagAnalysis::new(
            config.caller_flags && flags_analysis_on(&config),
            config.call_site_flags && flags_analysis_on(&config),
            config.cache_flag_liveness,
            config.pack_masks && config.direct_conditions,
        );
        flags.set_abi_returns(config.abi_return_flags && flags_analysis_on(&config));
        flags.set_abi_calls(config.abi_call_flags && flags_analysis_on(&config));
        let mut decode_cache = DecodeCache::new(
            config.decode_cache,
            config.max_insns,
            config.split_at_unsupported,
            crate::helper::Coverage::of(&config),
        );
        if config.superblocks
            && (!config.count_retired || config.retired_budget_only)
            && !config.single_step
        {
            decode_cache.set_side_exits(crate::flags::MAX_SIDE_EXITS);
        }
        T1 {
            config,
            last_yielded: core::cell::Cell::new(false),
            chains: ChainMap::page_local(
                config.system_page_local_below,
                (config.max_insns as u64).saturating_mul(4),
            ),
            runner: T1Runner::new(config.indirect_dispatch, 0)
                .with_min_dispatch_pc(config.system_page_local_below),
            flags,
            decode_cache,
            cache_meta: alloc::collections::BTreeMap::new(),
            cache_meta_span: 0,
            callers: alloc::collections::BTreeSet::new(),
            dead_faults: alloc::collections::BTreeMap::new(),
            regions: alloc::collections::BTreeMap::new(),
            region_calls: alloc::collections::BTreeMap::new(),
            inner_loops: alloc::collections::BTreeSet::new(),
            fresh: Vec::new(),
            cache_base: 0,
            stats: T1Stats::default(),
            refused: alloc::collections::BTreeMap::new(),
            compile_stack: Vec::new(),
            eager_budget: 0,
            inline_regions: alloc::collections::BTreeSet::new(),
            block_source: None,
            map_supported: config.register_map.is_supported(),
            profiling: false,
            profile: Vec::new(),
            home_sequences,
            shared_home: None,
            shared_base: None,
            pool: StubPool::new(),
            entry_profile: EntryProfile::default(),
            code_epoch: 0,
            job_gen: 0,
            defer_emit: false,
            deferred: None,
            dropped_pcs: Vec::new(),
            dropped_all: false,
            image_reserved: 0,
            image_layout: alloc::collections::BTreeMap::new(),
        }
    }

    /// The options this translator was created with.
    pub fn config(&self) -> &T1Config {
        &self.config
    }

    /// Become a translator for `config` that starts from this one's guest-code knowledge.
    ///
    /// Every translated block is forgotten (the caller drops its handles, as for a fresh
    /// [T1::new]), but what depends only on the guest's instruction words and on the
    /// decode-relevant options carries over when those options agree: the decode cache with
    /// its flag summaries, the flag analysis and the remembered refusals. The indirect
    /// dispatch table keeps its allocation (already faulted in) and is cleared. A dispatcher
    /// that retranslates with a retired-instruction budget or another register map uses this
    /// instead of paying for every decode and flag query again.
    pub fn reconfigure(&mut self, config: T1Config) {
        let mut next = T1::new(config);
        let decode_same = Self::decode_key(&self.config) == Self::decode_key(&next.config);
        let flags_same = Self::flags_key(&self.config) == Self::flags_key(&next.config);
        if decode_same {
            core::mem::swap(&mut next.decode_cache, &mut self.decode_cache);
            core::mem::swap(&mut next.refused, &mut self.refused);
            if flags_same {
                core::mem::swap(&mut next.flags, &mut self.flags);
            }
        }
        if self.runner.dispatch.is_enabled() && next.runner.dispatch.is_enabled() {
            core::mem::swap(&mut next.runner.dispatch, &mut self.runner.dispatch);
            next.runner.dispatch.reset();
        }
        if self.entry_profile.shared {
            // The table stays where sibling threads' run parameters say it is; no block
            // counts through it any more, so its slots start over.
            core::mem::swap(&mut next.entry_profile, &mut self.entry_profile);
            let profile = &mut next.entry_profile;
            if let Some(used) = profile.words.get(1..=profile.pcs.len()) {
                for word in used {
                    word.set(0);
                }
                profile.set_budget(i64::MAX as u64);
            }
            profile.pcs.clear();
            // The regions named bytes of the old code, which the cache may hand out again.
            profile.regions.clear();
            profile.next = 0;
            profile.active = false;
        }
        // Every block is gone: runners synchronised with this translator flush.
        next.code_epoch = self.code_epoch + 1;
        next.job_gen = self.job_gen + 1;
        next.runner.epoch.set(next.code_epoch);
        // The block profile (`ROX_T1_PERFMAP`) spans the whole run, retranslations included.
        next.profiling = self.profiling;
        core::mem::swap(&mut next.profile, &mut self.profile);
        *self = next;
    }

    /// The options the decode cache, its flag summaries and the refusal cache depend on.
    fn decode_key(config: &T1Config) -> (usize, bool, crate::helper::Coverage, bool) {
        let sides = config.superblocks
            && (!config.count_retired || config.retired_budget_only)
            && !config.single_step;
        (
            config.max_insns,
            config.split_at_unsupported,
            crate::helper::Coverage::of(config),
            sides,
        )
    }

    /// The options [FlagAnalysis] is built from.
    fn flags_key(config: &T1Config) -> (bool, bool, bool, bool, bool, bool) {
        (
            config.caller_flags && flags_analysis_on(config),
            config.call_site_flags && flags_analysis_on(config),
            config.cache_flag_liveness,
            config.pack_masks && config.direct_conditions,
            config.abi_return_flags && flags_analysis_on(config),
            config.abi_call_flags && flags_analysis_on(config),
        )
    }

    /// Count block entries from now on, until `budget` entries have been counted.
    ///
    /// Every block translated while the profile is on starts with a counter. The entry that
    /// exhausts the budget leaves the chain at its block's own PC without executing anything,
    /// [T1::entry_profile_expired] turns true, and the caller reads the counts
    /// ([T1::entry_profile_register_weights]) and ends the profile ([T1::end_entry_profile]).
    pub fn enable_entry_profile(&mut self, budget: u64) {
        self.job_gen += 1;
        if self.entry_profile.shared && !self.entry_profile.words.is_empty() {
            // Sibling threads may be counting through the table right now: keep it where it
            // is and start the window over. A store that races with a counter loses or keeps
            // one count, which a profile tolerates.
            let profile = &mut self.entry_profile;
            for word in &profile.words[1..=profile.pcs.len()] {
                word.set(0);
            }
            profile.set_budget(budget.min(i64::MAX as u64));
            profile.active = true;
            return;
        }
        if !self.entry_profile.lingering.is_empty() {
            // Lingering counters count through this table at their own slots (generated code
            // finds the table in its frame), so it stays, and the window counts them again
            // along with the blocks it translates.
            let profile = &mut self.entry_profile;
            for word in &profile.words[1..=profile.pcs.len()] {
                word.set(0);
            }
            profile.set_budget(budget.min(i64::MAX as u64));
            profile.active = true;
            return;
        }
        let shared = self.entry_profile.shared;
        // A zeroed allocation (calloc, i.e. fresh lazily mapped pages for a table this size):
        // only the counters of blocks that are actually profiled ever touch their page, where
        // building the 256 KiB table cell by cell faulted and wrote every page of it at startup.
        let zeroed: alloc::boxed::Box<[u64]> =
            alloc::vec![0u64; ENTRY_PROFILE_SLOTS + 1].into_boxed_slice();
        // SAFETY: `Cell<u64>` is `repr(transparent)` over `u64`, so the allocation has the same
        // layout either way and ownership moves to the new box unchanged.
        let words: alloc::boxed::Box<[core::cell::Cell<u64>]> = unsafe {
            alloc::boxed::Box::from_raw(
                alloc::boxed::Box::into_raw(zeroed) as *mut [core::cell::Cell<u64>]
            )
        };
        words[0].set(budget.min(i64::MAX as u64));
        self.entry_profile = EntryProfile {
            words,
            pcs: Vec::new(),
            regions: Vec::new(),
            active: true,
            shared,
            next: 0,
            lingering: Vec::new(),
        };
    }

    /// Make the block-entry profile safe to run from several host threads (the parallel
    /// runtime, docs/design/PARALLEL-THREADS.md section 14): from the next
    /// [T1::enable_entry_profile] on the counter table is allocated once and reused by every
    /// later window (so the address generated code counts through never changes while
    /// threads run), and [T1::end_entry_profile] only replaces the first two bytes of each
    /// counter region with a short jump over it, in one atomic store, instead of rewriting
    /// bytes a sibling thread may be in the middle of. A counter whose head straddles two
    /// cache lines keeps counting harmlessly. The blocks do not write the window's budget
    /// either: each thread charges its entries to its own word
    /// ([crate::T1Runner::grant_profile], the budget word itself for the translator's own
    /// runner). The setting survives [T1::reconfigure].
    pub fn share_entry_profile(&mut self) {
        self.job_gen += 1;
        self.entry_profile.shared = true;
    }

    /// The slot the next translated block counts in, when a profile is on and has room.
    fn entry_profile_slot(&self) -> Option<u32> {
        if self.entry_profile.shared {
            let slot = self.entry_profile.next % ENTRY_PROFILE_SLOTS;
            return self.entry_profile.active.then_some(slot as u32);
        }
        let slot = self.entry_profile.pcs.len();
        (self.entry_profile.active && slot < ENTRY_PROFILE_SLOTS).then_some(slot as u32)
    }

    /// Whether a profile is on and its entry budget is spent.
    pub fn entry_profile_expired(&self) -> bool {
        self.entry_profile.words.first().is_some_and(|budget| {
            // Other threads charge the shared budget atomically while this one reads it
            // ([`crate::RunParams::profile_take`]), so the read is atomic too.
            // SAFETY: the word is live and aligned; `Cell<u64>` has the layout of `u64`.
            let budget = unsafe { &*budget.as_ptr().cast::<core::sync::atomic::AtomicI64>() };
            budget.load(core::sync::atomic::Ordering::Relaxed) < 0
        })
    }

    /// How often each guest register was touched by the profiled block entries.
    ///
    /// Every profiled block's instructions are weighted by its entry count, and an instruction
    /// adds that weight to each general register it reads or writes (index 31 is SP). This is
    /// the input for choosing which guest registers get the static host homes.
    pub fn entry_profile_register_weights<M: Memory>(
        &mut self,
        mem: &M,
        persona: Persona,
    ) -> [u64; 32] {
        let mut weights = [0u64; 32];
        for (slot, &pc) in self.entry_profile.pcs.iter().enumerate() {
            let count = self.entry_profile.words[1 + slot].get();
            if count == 0 {
                continue;
            }
            let Ok(lookup) = self.decode_cache.lookup(mem, pc, persona) else {
                continue;
            };
            let insts: &[Inst] = match &lookup {
                DecodedLookup::Cached { index, .. } => self.decode_cache.insts_at(*index),
                DecodedLookup::Owned(insts, _) => insts,
            };
            for inst in insts {
                let (reads, writes) = guest_effects(&inst.op);
                // The conservative "everything" answer of an unmodelled instruction says
                // nothing about which registers it actually uses.
                if reads == u32::MAX || writes == u32::MAX {
                    continue;
                }
                let mut touched = reads | writes;
                while touched != 0 {
                    let reg = touched.trailing_zeros() as usize;
                    weights[reg] = weights[reg].saturating_add(count);
                    touched &= touched - 1;
                }
            }
        }
        weights
    }

    /// Every profiled block with its entry count so far, as `(guest pc, entries)`, hottest
    /// first (WS-D: the tier-up input; blocks never entered are omitted).
    pub fn entry_profile_counts(&self) -> Vec<(u64, u64)> {
        let words = &self.entry_profile.words;
        let mut counts: Vec<(u64, u64)> = self
            .entry_profile
            .pcs
            .iter()
            .enumerate()
            .map(|(slot, &pc)| (pc, words[1 + slot].get()))
            .filter(|&(_, count)| count != 0)
            .collect();
        counts.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        counts
    }

    /// The profiled blocks entered at least once per `divisor` profiled entries.
    pub fn entry_profile_hot_blocks(&self, divisor: u64) -> Vec<u64> {
        let words = &self.entry_profile.words;
        let total: u64 = (0..self.entry_profile.pcs.len())
            .map(|slot| words[1 + slot].get())
            .sum();
        let mut hot: Vec<u64> = self
            .entry_profile
            .pcs
            .iter()
            .enumerate()
            .filter(|&(slot, _)| words[1 + slot].get().saturating_mul(divisor) >= total.max(1))
            .map(|(_, &pc)| pc)
            .collect();
        hot.sort_unstable();
        hot.dedup();
        hot
    }

    /// Stop counting: patch every counter region into a short jump over itself and translate
    /// later blocks without one.
    pub fn end_entry_profile(&mut self, cache: &mut Cache) -> Result<(), T1Error> {
        self.job_gen += 1;
        let profile = &mut self.entry_profile;
        if profile.words.is_empty() {
            return Ok(());
        }
        // The counters stay allocated and the budget can no longer run out, so a counter
        // region that is not patched below keeps counting harmlessly.
        profile.set_budget(i64::MAX as u64);
        profile.active = false;
        // Every region is patched, live or not: the code cache is a bump allocator that never
        // hands bytes out twice, so a dropped or superseded block's bytes are still its own.
        self.entry_profile.lingering.clear();
        if self.cache_base == cache.rx_addr() && !self.entry_profile.shared {
            let mut fill = [0u8; 255];
            for &(offset, at, len) in &self.entry_profile.regions {
                if len == 0 {
                    continue;
                }
                let fill = &mut fill[..usize::from(len)];
                fill_nops(fill);
                cache.write(offset + at, fill)?;
            }
        } else if self.cache_base == cache.rx_addr() {
            // Sibling threads may be anywhere in a counter region, so the region's bytes
            // stay and only its head changes, in one atomic store: a short jump over the
            // region. A thread already inside finishes the old instructions (which no
            // longer stop anything once its dispatcher has seen the window end); every
            // later entry skips the counter and its two stores. A head that straddles two
            // cache lines cannot be replaced atomically and keeps counting.
            for (offset, at, len) in self.entry_profile.regions.drain(..) {
                if len == 0 {
                    continue;
                }
                if let Some(skip) = len.checked_sub(2).filter(|skip| *skip <= 127) {
                    cache.patch_u16(offset + at, [0xeb, skip])?;
                }
            }
        }
        self.entry_profile.regions.clear();
        Ok(())
    }

    /// [T1::end_entry_profile], except that in the solo mode the counters of the blocks
    /// entered fewer than `linger_below` times stay live: a cold block that turns hot in a
    /// later phase of the program shows up in [T1::lingering_entries] without a new window
    /// or a retranslation. The other counters are patched out as usual. In the shared mode
    /// (several host threads) every counter ends.
    ///
    /// A lingering counter costs its block two memory increments per entry, which only cold
    /// blocks pay until the caller acts on what they count ([T1::settle_lingering]).
    pub fn end_entry_profile_lingering(
        &mut self,
        cache: &mut Cache,
        linger_below: u64,
    ) -> Result<(), T1Error> {
        let profile = &self.entry_profile;
        if profile.shared
            || profile.words.is_empty()
            || self.cache_base != cache.rx_addr()
            || profile.pcs.len() > ENTRY_PROFILE_SLOTS / 2
            || linger_below == 0
        {
            return self.end_entry_profile(cache);
        }
        self.job_gen += 1;
        let profile = &mut self.entry_profile;
        profile.set_budget(i64::MAX as u64);
        profile.active = false;
        profile.lingering.clear();
        let mut fill = [0u8; 255];
        for slot in 0..profile.regions.len() {
            let (offset, at, len) = profile.regions[slot];
            if len == 0 {
                continue;
            }
            if profile.words[1 + slot].get() < linger_below {
                profile.lingering.push(slot);
                continue;
            }
            let fill = &mut fill[..usize::from(len)];
            fill_nops(fill);
            cache.write(offset + at, fill)?;
            profile.regions[slot].2 = 0;
        }
        Ok(())
    }

    /// Entries counted by lingering counters since they were last settled.
    pub fn lingering_entries(&self) -> u64 {
        let profile = &self.entry_profile;
        profile
            .lingering
            .iter()
            .map(|&slot| profile.words[1 + slot].get())
            .sum()
    }

    /// `(guest PC, entries)` of every lingering counter that counted since it was last
    /// settled, hottest first.
    pub fn lingering_counts(&self) -> Vec<(u64, u64)> {
        let profile = &self.entry_profile;
        let mut counts: Vec<(u64, u64)> = profile
            .lingering
            .iter()
            .map(|&slot| (profile.pcs[slot], profile.words[1 + slot].get()))
            .filter(|&(_, count)| count != 0)
            .collect();
        counts.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        counts
    }

    /// End every lingering counter that counted something (the caller has acted on it); the
    /// ones that did not keep watching for the next phase.
    pub fn settle_lingering(&mut self, cache: &mut Cache) -> Result<(), T1Error> {
        if self.cache_base != cache.rx_addr() {
            self.entry_profile.lingering.clear();
            return Ok(());
        }
        let profile = &mut self.entry_profile;
        let mut fill = [0u8; 255];
        let mut keep = Vec::new();
        for &slot in &profile.lingering {
            if profile.words[1 + slot].get() == 0 {
                keep.push(slot);
                continue;
            }
            let (offset, at, len) = profile.regions[slot];
            let fill = &mut fill[..usize::from(len)];
            fill_nops(fill);
            cache.write(offset + at, fill)?;
            profile.regions[slot].2 = 0;
            profile.words[1 + slot].set(0);
        }
        profile.lingering = keep;
        Ok(())
    }

    /// Number of cold-stub pool entries installed in the current cache.
    ///
    /// One per distinct direct-exit guest PC the pool has served; the same number
    /// [`T1Stats::pool_entries`] reports, read from the live map rather than the counters.
    pub fn pool_entries(&self) -> usize {
        self.pool.len()
    }

    /// Bytes the cold-stub pool entries occupy in the current cache.
    ///
    /// They live outside every block, so this is not part of [`T1Stats::code_bytes`].
    pub fn pool_bytes(&self) -> u64 {
        self.pool.bytes()
    }

    /// Chaining counters: blocks published, exit sites emitted and sites patched.
    pub fn chain_stats(&self) -> ChainStats {
        self.chains.stats()
    }

    /// Number of blocks currently published for chaining.
    pub fn chained_blocks(&self) -> usize {
        self.chains.len()
    }

    /// Flag-work counters accumulated over every translation so far.
    pub fn stats(&self) -> T1Stats {
        let mut stats = self.stats;
        stats.flag_queries = self.flags.queries();
        stats.flag_query_nodes = self.flags.query_nodes();
        stats
    }

    /// Decoded-block cache counters: hits, misses and blocks currently held.
    ///
    /// A hit means a translation or flag-summary lookup reused an already decoded block, so the
    /// duplicate decode is observable from outside. [`T1::reset_chains`] clears the entries and
    /// the counters; a cache rebinding clears the entries but leaves the counters cumulative.
    pub fn decode_cache_stats(&self) -> DecodeCacheStats {
        self.decode_cache.stats()
    }

    /// Shadow-map dispatch counters: probe sites emitted, and hits and misses observed.
    ///
    /// `sites` is a translation-time counter (how many indirect exits carry a probe), while
    /// `hits` and `misses` are accumulated by [T1::run_block] from the per-invocation
    /// [crate::call::CallFrame], so they measure executed probes rather than emitted ones.
    pub fn indirect_stats(&self) -> IndirectStats {
        IndirectStats {
            sites: self.stats.indirect_sites,
            hits: self.runner.dispatch.hits(),
            misses: self.runner.dispatch.misses(),
        }
    }

    /// Number of populated slots in the shadow-map dispatch table.
    ///
    /// Zero after [T1::reset_chains], after a cache rebinding, and for every translator with
    /// [T1Config::indirect_dispatch] off.
    pub fn dispatch_entries(&self) -> u64 {
        self.runner.dispatch.entries()
    }

    /// Number of guest PCs T1 has remembered as untranslatable.
    pub fn refused_pcs(&self) -> usize {
        self.refused.len()
    }

    /// Whether the monotone caller-liveness bit is set.
    ///
    /// Every [crate::flags::FlagNeed::CallerLive] exit in translated code packs NZCV when this
    /// is true and skips the pack when it is false. A false answer at the end of a run therefore
    /// means every conditional caller-flag site stayed on its fast path.
    pub fn caller_flags_live(&self) -> bool {
        self.flags.caller_live()
    }

    /// Call sites that arrived after their callee was already summarised.
    ///
    /// These are the sites a static caller policy would have had to handle by re-materialising
    /// the callee; the conditional caller-liveness bit handles them without recompilation.
    pub fn late_callers(&self) -> u64 {
        self.flags.late_callers()
    }

    /// Start recording a code-density profile of every block translated from now on.
    ///
    /// The profiler is an analysis tool for the template work ([crate::profile]): it retains one
    /// [`BlockProfile`] per block, including a byte span per guest instruction, so a caller can
    /// attribute host instructions and host bytes to guest instructions. It changes no generated
    /// code and no run-time behaviour; [`T1Stats::blocks`] and [`T1Stats::code_bytes`] report the
    /// same totals without retaining anything.
    pub fn enable_profile(&mut self) {
        self.profiling = true;
    }

    /// Stop recording blocks. The profile recorded so far is kept.
    pub fn disable_profile(&mut self) {
        self.profiling = false;
    }

    /// The blocks recorded since [`T1::enable_profile`], oldest first.
    pub fn profile(&self) -> &[BlockProfile] {
        &self.profile
    }

    /// Drop every recorded block, keeping the profiler enabled or disabled as it is.
    pub fn clear_profile(&mut self) {
        self.profile.clear();
    }

    /// Forget every chained block, pending exit site, remembered refusal and decoded block.
    ///
    /// Call this before retiring and reclaiming translated code, or after a guest writes to its
    /// own code: a chain is a direct jump into another block, so a freed or stale block would be
    /// jumped into blindly, a remembered refusal may no longer describe the instruction words,
    /// and a decoded block (together with its flag summary) would keep translating the old words.
    /// Call pairing keeps no state outside this map: a paired call site names the callee's entry,
    /// and the paired-call frames live only for one [`T1::run_block`] call, so clearing
    /// the chains also invalidates every paired call.
    ///
    /// For a guest write that affects only part of the code, [T1::invalidate_range] drops just
    /// the intersecting blocks and keeps everything else, which is what a dispatcher should use
    /// for `IC IVAU` and for a store into a page that holds translated code. This method is the whole-world
    /// form, which is what `IC IALLU` requires.
    pub fn reset_chains(&mut self) {
        self.chains.reset();
        self.runner.dispatch.reset();
        self.note_dropped();
        self.flags.reset();
        self.decode_cache.reset();
        self.refused.clear();
        self.compile_stack.clear();
        self.eager_budget = 0;
        self.cache_meta.clear();
        self.callers.clear();
        self.dead_faults.clear();
        self.regions.clear();
        self.cache_base = 0;
        self.pool.clear();
    }

    /// Every resident block as `(guest PC, guest bytes)`, ascending by PC.
    ///
    /// This is the view an SMC tracker needs: the blocks it must watch (and un-watch) come from
    /// here, and it never exposes a host address.
    /// The blocks translated since the previous call (including eager callees), with their
    /// guest byte counts, oldest first. A dispatcher that watches translated code for writes
    /// uses this after each compile instead of rescanning [`T1::guest_blocks`], which made
    /// startup quadratic in the number of blocks.
    pub fn take_fresh_blocks(&mut self) -> Vec<(u64, u32)> {
        let fresh = core::mem::take(&mut self.fresh);
        fresh
            .into_iter()
            .filter_map(|pc| self.cache_meta.get(&pc).map(|meta| (pc, meta.guest_bytes)))
            .collect()
    }

    /// Like [`T1::take_fresh_blocks`], returning full [`TranslatedBlock`] handles for every
    /// block published since the previous call (including eager call-pairing callees).
    pub fn take_fresh_translated(&mut self) -> Vec<TranslatedBlock> {
        let fresh = core::mem::take(&mut self.fresh);
        if self.cache_base == 0 {
            return Vec::new();
        }
        fresh
            .into_iter()
            .filter_map(|pc| {
                let meta = self.cache_meta.get(&pc)?;
                let entry = self.cache_base.wrapping_add(u64::from(meta.offset));
                Some(TranslatedBlock {
                    entry: entry as usize as *const u8,
                    guest_pc: pc,
                    guest_bytes: u64::from(meta.guest_bytes),
                    kind: meta.kind,
                })
            })
            .collect()
    }

    /// [T1::guest_blocks] restricted to the blocks that can overlap `[start, end)`: those
    /// whose words intersect it, and every region (a region's ranges are scattered).
    pub fn guest_blocks_near(&self, start: u64, end: u64) -> impl Iterator<Item = (u64, u32)> + '_ {
        let first = start.saturating_sub(u64::from(self.cache_meta_span));
        self.cache_meta
            .range(first..end.max(first))
            .map(|(pc, meta)| (*pc, meta.guest_bytes))
            .chain(self.regions.keys().filter_map(move |pc| {
                (*pc < first || *pc >= end)
                    .then(|| self.cache_meta.get(pc).map(|meta| (*pc, meta.guest_bytes)))
                    .flatten()
            }))
    }

    pub fn guest_blocks(&self) -> impl Iterator<Item = (u64, u32)> + '_ {
        self.cache_meta
            .iter()
            .map(|(pc, meta)| (*pc, meta.guest_bytes))
    }

    /// Where a thread that faulted on a direct guest-memory access in generated code resumes.
    ///
    /// `host_pc` is the faulting host instruction (the `RIP` of a host `SIGSEGV`/`SIGBUS`).
    /// When it is a guest load or store of a block in the bound cache, the answer is that
    /// access's recovery stub: resumed there with the host registers of the fault, it makes the
    /// guest state architectural as of the start of the guest instruction and leaves through
    /// [`T1Error::HelperFault`] at its PC, so the dispatcher re-executes it in T0 and raises
    /// the precise guest fault. Anything else (a host bug, a block replayed from a persistent
    /// image, which records no fault sites) answers `None`.
    ///
    /// The lookup reads only this translator's metadata and allocates nothing, so a host signal
    /// handler may call it for a fault raised by generated code this translator emitted, as
    /// long as nothing mutates the translator concurrently (generated code never does).
    pub fn fault_resume(&self, host_pc: u64) -> Option<u64> {
        self.fault_resume_on(&self.runner, host_pc)
    }

    /// [T1::fault_resume] for a fault raised while `runner` ran generated code (the runner of
    /// the faulting thread, which a parallel dispatcher finds through a thread-local).
    pub fn fault_resume_on(&self, runner: &T1Runner, host_pc: u64) -> Option<u64> {
        let frame = runner
            .active_frame
            .load(core::sync::atomic::Ordering::Relaxed);
        if frame.is_null() {
            return None;
        }
        let (resume, pc) = self.fault_site(host_pc)?;
        if pc & crate::fptrap::SITE_TAG != 0 {
            // An FP trap site, not a guest-memory access ([T1::fp_trap_resume]).
            return None;
        }
        // SAFETY: `active_frame` is the call frame of the invocation that is running generated
        // code right now (set and cleared around it), and the faulting thread is that
        // invocation's, suspended in the fault; nothing else touches the frame meanwhile.
        unsafe {
            (*frame).helper_fault = crate::helper::FAULT_NO_CONTEXT;
            (*frame).helper_fault_pc = pc;
        }
        Some(resume)
    }

    /// Where a thread that took a host FP exception trap in generated code resumes
    /// ([`T1Config::fp_trap`]).
    ///
    /// `host_pc` is the trapping host instruction (the `RIP` of a host `SIGFPE`). When it is a
    /// recorded trap site (the bare operation of an FADD/FSUB/FMUL/FDIV/FSQRT fast path), the
    /// answer is the template's flag-exact path: resumed there with the host registers of the
    /// trap (an unmasked SSE exception changes none), it redoes the operation with the
    /// exceptions masked, folds the flags into FPSR or calls the interpreter for the cases the
    /// host computes differently, and continues in the block. `None` for any other address;
    /// the embedder then single-steps that one instruction with the exceptions masked, which
    /// is how every other template has always run.
    ///
    /// Like [T1::fault_resume] the lookup is read-only and allocation-free.
    pub fn fp_trap_resume(&self, host_pc: u64) -> Option<u64> {
        let (resume, pc) = self.fault_site(host_pc)?;
        (pc & crate::fptrap::SITE_TAG != 0).then_some(resume)
    }

    /// The way out of the block for a thread that took a host FP exception trap at the
    /// recorded site `host_pc`: resumed there instead of at [T1::fp_trap_resume]'s address,
    /// it writes the vector cache back and leaves through [`T1Error::HelperFault`] at the
    /// guest instruction, which has not executed (a multiply or divide whose boundary check
    /// trapped has at most written its destination early), so the dispatcher runs it in T0
    /// and gets control. The embedder uses it to pull a thread whose traps come in a storm
    /// out of chained code. `runner` is the trapping thread's.
    pub fn fp_trap_leave_on(&self, runner: &T1Runner, host_pc: u64) -> Option<u64> {
        let frame = runner
            .active_frame
            .load(core::sync::atomic::Ordering::Relaxed);
        if frame.is_null() {
            return None;
        }
        // The exit is recorded one byte into the site's instruction.
        let (leave, pc) = self.fault_site(host_pc + 1)?;
        if pc & crate::fptrap::SITE_TAG == 0 {
            return None;
        }
        // SAFETY: as in [T1::fault_resume_on].
        unsafe {
            (*frame).helper_fault = crate::helper::FAULT_NO_CONTEXT;
            (*frame).helper_fault_pc = pc & !crate::fptrap::SITE_TAG;
        }
        Some(leave)
    }

    /// [T1::fp_trap_leave_on] for the translator's own runner.
    pub fn fp_trap_leave(&self, host_pc: u64) -> Option<u64> {
        self.fp_trap_leave_on(&self.runner, host_pc)
    }

    /// The fault site at `host_pc`: its resume address and recorded guest PC (with
    /// [crate::fptrap::SITE_TAG]).
    fn fault_site(&self, host_pc: u64) -> Option<(u64, u64)> {
        let base = self.cache_base;
        if base == 0 || host_pc < base {
            return None;
        }
        let offset = u32::try_from(host_pc - base).ok()?;
        let live = self.cache_meta.values().find(|meta| {
            !meta.fault_sites.is_empty()
                && offset >= meta.offset
                && offset - meta.offset < meta.code_len
        });
        let (start, sites) = match live {
            Some(meta) => (meta.offset, &meta.fault_sites),
            // A block that was dropped (invalidated, or displaced by a region) while this
            // thread was still inside it.
            None => self
                .dead_faults
                .range(..=offset)
                .next_back()
                .filter(|(start, (len, _))| offset - **start < *len)
                .map(|(start, (_, sites))| (*start, sites))?,
        };
        let local = offset - start;
        let index = sites
            .binary_search_by_key(&local, |&(site, _, _)| site)
            .ok()?;
        let (_, resume, pc) = sites[index];
        Some((base + u64::from(resume), pc))
    }

    /// Drop every translated block whose guest range intersects `[start, end)`.
    ///
    /// This is the invalidation primitive for self-modifying code and for any guest write to a
    /// page that holds translated code. It is deliberately guest-range based, because that is
    /// what the writer knows: an `IC IVAU` names a cache line, a store names bytes. The guest
    /// range of a block is exactly the instruction words it was translated from, so a write that
    /// cannot overlap a block cannot affect it.
    ///
    /// The method keeps the code cache untouched (the bytes are dead, not reclaimed) and rebuilds
    /// the chain map, the shadow-dispatch table and the persistent-cache metadata from the
    /// surviving blocks:
    ///
    /// * a surviving exit site that targeted a dropped block is restored to its cold stub, so a
    ///   chain can never jump into the stale block;
    /// * a dropped block disappears from the dispatch table, so an indirect probe misses and the
    ///   dispatcher re-translates;
    /// * the decoded-block cache, the flag summaries and the remembered refusals for the affected
    ///   code are dropped, because they describe the old instruction words. The monotone
    ///   caller-liveness bit is **kept**: it only ever makes an already-emitted exit pack flags,
    ///   so keeping it cannot make surviving code wrong.
    ///
    /// Re-translating a dropped PC produces fresh code and fresh cache metadata; a later
    /// [T1::cache_image] therefore exports the new blocks and leaves holes where the old ones
    /// were. [T1::import_cache] replays those holes, so a cache trained after an invalidation is
    /// still loadable.
    ///
    /// The caller must quiesce execution first: another thread running a dropped block would
    /// keep executing bytes this method cannot reach into.
    pub fn invalidate_range(
        &mut self,
        cache: &Cache,
        start: u64,
        end: u64,
    ) -> Result<InvalidationReport, T1Error> {
        if start >= end || self.cache_meta.is_empty() {
            return Ok(InvalidationReport::default());
        }
        if self.cache_base != cache.rx_addr() {
            // The registry describes another cache, so its offsets and guest PCs are not this
            // cache's business: drop everything rather than reason about stale metadata.
            let guest_pcs: Vec<u64> = self.cache_meta.keys().copied().collect();
            self.reset_chains();
            return Ok(InvalidationReport { guest_pcs });
        }
        // A block that overlaps the range starts below `end` and within one span of `start`.
        let first = start.saturating_sub(u64::from(self.cache_meta_span));
        let mut victims: Vec<u64> = self
            .cache_meta
            .range(first..end)
            .filter(|(pc, meta)| {
                let block_end = pc.saturating_add(u64::from(meta.guest_bytes));
                **pc < end && start < block_end
            })
            .map(|(pc, _)| *pc)
            .collect();
        self.add_region_victims(&mut victims, &[(start, end)]);
        self.drop_blocks(cache, victims)
    }

    /// Drop exactly the blocks whose guest PC is in `guest_pcs`.
    ///
    /// A region is dropped only when its own entry PC is named: a caller that tracks guest
    /// writes watches every range of a region ([T1::region_ranges]) under that PC, and a
    /// caller that only wants a T1 block retranslated must not lose the region that happens
    /// to cover the same words. [T1::invalidate_range] is the form that follows the ranges.
    ///
    /// The precise form of [T1::invalidate_range]: a tracker that already knows which blocks
    /// changed (byte for byte) can drop them without also dropping a neighbour that happens to
    /// share a cache line.
    pub fn invalidate_blocks(
        &mut self,
        cache: &Cache,
        guest_pcs: &[u64],
    ) -> Result<InvalidationReport, T1Error> {
        if self.cache_meta.is_empty() {
            return Ok(InvalidationReport::default());
        }
        if self.cache_base != cache.rx_addr() {
            let guest_pcs: Vec<u64> = self.cache_meta.keys().copied().collect();
            self.reset_chains();
            return Ok(InvalidationReport { guest_pcs });
        }
        let victims: Vec<u64> = guest_pcs
            .iter()
            .filter(|pc| self.cache_meta.contains_key(pc))
            .copied()
            .collect();
        self.drop_blocks(cache, victims)
    }

    /// Remember the fault sites of a block that left `cache_meta` while its bytes stay in
    /// the cache (see `dead_faults`).
    fn bury(&mut self, meta: Option<CachedBlockMeta>) {
        if let Some(meta) = meta
            && !meta.fault_sites.is_empty()
        {
            self.dead_faults
                .insert(meta.offset, (meta.code_len, meta.fault_sites));
        }
    }

    /// Whether the block at `pc` is a region with a paired call to a callee `hit` accepts.
    fn region_embeds(&self, pc: u64, hit: impl Fn(u64) -> bool) -> bool {
        self.regions.contains_key(&pc)
            && self
                .region_calls
                .get(&pc)
                .is_some_and(|calls| calls.iter().any(|&callee| hit(callee)))
    }

    /// Add every region with a guest range that intersects one of `spans` to `victims`.
    fn add_region_victims(&self, victims: &mut Vec<u64>, spans: &[(u64, u64)]) {
        for (pc, ranges) in &self.regions {
            let hit = ranges
                .iter()
                .any(|&(start, end)| spans.iter().any(|&(from, to)| start < to && from < end));
            if hit && !victims.contains(pc) {
                victims.push(*pc);
            }
        }
    }

    /// The guest byte ranges `[start, end)` of the region published under `entry_pc`, if that
    /// block is a region. A write into any of them must invalidate the region
    /// ([T1::invalidate_range] does; an SMC tracker watches them through this view).
    pub fn region_ranges(&self, entry_pc: u64) -> Option<&[(u64, u64)]> {
        self.regions.get(&entry_pc).map(Vec::as_slice)
    }

    /// Entry PCs of the resident T1 blocks whose loop back edge stays inside the block (a
    /// self-loop with a loop head after its body entry), ascending.
    ///
    /// Such a block passes its entry-profile counter once per entry into the loop, not once
    /// per iteration, so its count in [T1::entry_profile_counts] understates how hot it is
    /// (and a profile window does not advance while the guest stays inside it). Regions are
    /// not listed.
    pub fn inner_loop_blocks(&self) -> impl Iterator<Item = u64> + '_ {
        self.inner_loops
            .iter()
            .copied()
            .filter(|pc| self.cache_meta.contains_key(pc) && !self.regions.contains_key(pc))
    }

    /// Entry PCs of every published region, ascending.
    pub fn region_pcs(&self) -> impl Iterator<Item = u64> + '_ {
        self.regions.keys().copied()
    }

    /// [T1::drop_blocks] without the full rebuild, for a translator without call pairing
    /// (nothing embeds another block's entry except chain sites and dispatch slots): unlink
    /// each victim from the chain map and the shadow-dispatch table, and forget what the
    /// decoder and the flag analysis learned about code.
    fn unlink_blocks(
        &mut self,
        cache: &Cache,
        victims: Vec<u64>,
    ) -> Result<InvalidationReport, T1Error> {
        if victims.is_empty() {
            return Ok(InvalidationReport::default());
        }
        self.job_gen += 1;
        for pc in &victims {
            let meta = self.cache_meta.remove(pc);
            self.bury(meta);
            self.regions.remove(pc);
            self.refused.remove(pc);
            if self.config.chain {
                self.chains.remove(cache, *pc, &self.pool)?;
            }
            if self.indirect_dispatch() {
                self.runner.dispatch.remove(*pc);
                self.note_dropped_pc(*pc);
            }
        }
        self.decode_cache.invalidate_all();
        self.flags.forget_code();
        Ok(InvalidationReport { guest_pcs: victims })
    }

    /// Remove `victims` and rebuild every derived structure from the survivors.
    fn drop_blocks(
        &mut self,
        cache: &Cache,
        victims: Vec<u64>,
    ) -> Result<InvalidationReport, T1Error> {
        if victims.is_empty() {
            return Ok(InvalidationReport::default());
        }
        if !self.call_pairing() && self.cache_base == cache.rx_addr() {
            return self.unlink_blocks(cache, victims);
        }
        // A paired call embeds the callee's entry address, so a caller of a dropped block would
        // keep calling into bytes nothing describes any more. Drop the callers too, transitively:
        // the caller is then re-translated (and re-paired) on its next dispatch, exactly like a
        // block whose chain site lost its target.
        let mut work: Vec<u64> = victims.clone();
        let mut victims: alloc::collections::BTreeSet<u64> = victims.into_iter().collect();
        loop {
            while let Some(callee) = work.pop() {
                for &(_, caller) in self.callers.range((callee, 0)..=(callee, u64::MAX)) {
                    if !victims.contains(&caller)
                        && self
                            .cache_meta
                            .get(&caller)
                            .is_some_and(|meta| meta.call_target == Some(callee))
                    {
                        victims.insert(caller);
                        work.push(caller);
                    }
                }
            }
            // Regions are few: one pass over them per round.
            let extra: Vec<u64> = self
                .regions
                .keys()
                .filter(|pc| {
                    !victims.contains(pc)
                        && self.cache_meta.contains_key(pc)
                        && self.region_embeds(**pc, |callee| victims.contains(&callee))
                })
                .copied()
                .collect();
            if extra.is_empty() {
                break;
            }
            victims.extend(extra.iter().copied());
            work = extra;
        }
        let victims: Vec<u64> = victims.into_iter().collect();
        if self.cache_base == cache.rx_addr() {
            // With every embedder among the victims, nothing that survives names a victim's
            // bytes except chain sites and dispatch slots: unlink those, as
            // [T1::unlink_for_region] does, instead of rebuilding every survivor's edges.
            return self.unlink_blocks(cache, victims);
        }
        self.job_gen += 1;
        for pc in &victims {
            self.cache_meta.remove(pc);
            self.regions.remove(pc);
            self.refused.remove(pc);
        }
        // Everything the translator learned about the old words is stale. The caller-liveness bit
        // survives: it is conservative in the safe direction and already-emitted code reads it.
        self.decode_cache.invalidate_all();
        self.flags.forget_code();
        // The rebuild republishes every survivor at its old address: other runners' tables
        // only lose the victims.
        let all = self.dropped_all;
        self.rebuild_edges(cache)?;
        if !all {
            self.dropped_all = false;
            for pc in &victims {
                self.log_dropped_pc(*pc);
            }
        }
        Ok(InvalidationReport { guest_pcs: victims })
    }

    /// Drop every translated block, as `IC IALLU` requires.
    ///
    /// This is [T1::reset_chains] with the same invalidation contract: nothing survives, so the
    /// caller-liveness bit and every counter may be reset too.
    pub fn invalidate_all(&mut self) {
        self.reset_chains();
    }

    /// The poll entries of the paired-call targets `callees` ([Compiler::call_polls]).
    fn call_polls(&self, callees: impl Iterator<Item = u64>) -> Vec<(u64, u32)> {
        if !self.config.poll_entries() {
            return Vec::new();
        }
        callees
            .filter_map(|pc| self.chains.poll_entry(pc).map(|poll| (pc, poll)))
            .collect()
    }

    /// The executable address of the poll entry of the block at cache `offset` whose body
    /// entry is `body_offset` bytes in: the [POLL_ENTRY_BYTES] before the body under
    /// [T1Config::poll_entry], none otherwise.
    fn poll_entry_addr(
        &self,
        cache: &Cache,
        offset: usize,
        body_offset: usize,
    ) -> Result<Option<u32>, T1Error> {
        if !self.config.poll_entries() || body_offset < POLL_ENTRY_BYTES as usize {
            return Ok(None);
        }
        Ok(Some(cache.code_addr(
            offset + body_offset - POLL_ENTRY_BYTES as usize,
        )?))
    }

    /// Let translated code reach the block at `pc` across pages
    /// ([T1Config::system_page_local_below]): cross-page chain sites waiting for it are
    /// patched, and it enters the indirect-dispatch table.
    ///
    /// A system dispatcher calls this after it checked every page of the block in its current
    /// epoch, and must call [T1::revoke_cross_page] when that epoch ends (or
    /// [T1::revoke_cross_page_range] when one page goes stale) before any translated code runs
    /// under the new state. No-op without page-local linking, chaining, or in single-step mode.
    pub fn allow_cross_page(&mut self, cache: &Cache, pc: u64) -> Result<(), T1Error> {
        if !self.config.chain
            || self.config.single_step
            || self.config.system_page_local_below == 0
            || self.cache_base != cache.rx_addr()
        {
            return Ok(());
        }
        if self.chains.allow_cross_page(cache, pc)?
            && self.indirect_dispatch()
            && let Some(entry) = self.chains.entry(pc)
        {
            self.runner.dispatch.publish_below_min(cache, pc, entry);
        }
        Ok(())
    }

    /// Withdraw every [T1::allow_cross_page]: unlink the cross-page edges and drop the
    /// indirect-table entries of the blocks below the page-local bound.
    pub fn revoke_cross_page(&mut self, cache: &Cache) -> Result<(), T1Error> {
        if !self.config.chain || self.config.system_page_local_below == 0 {
            return Ok(());
        }
        let live = self.chains.revoke_cross_page(cache, &self.pool)?;
        self.withdraw_indirect(&live);
        Ok(())
    }

    /// [T1::revoke_cross_page] for the blocks with guest PCs in `[start, end)`.
    pub fn revoke_cross_page_range(
        &mut self,
        cache: &Cache,
        start: u64,
        end: u64,
    ) -> Result<(), T1Error> {
        if !self.config.chain || self.config.system_page_local_below == 0 {
            return Ok(());
        }
        let live = self
            .chains
            .revoke_cross_page_range(cache, start, end, &self.pool)?;
        self.withdraw_indirect(&live);
        Ok(())
    }

    /// Drop the indirect-table entries of `pcs` (blocks below the page-local bound).
    fn withdraw_indirect(&mut self, pcs: &[u64]) {
        if self.indirect_dispatch() {
            for &pc in pcs {
                self.runner.dispatch.remove(pc);
                self.note_dropped_pc(pc);
            }
        }
    }

    /// Republish the chain map and the shadow-dispatch table from the surviving cache metadata.
    ///
    /// The bytes of every surviving block are unchanged, so replaying them at their recorded
    /// offsets reproduces the exact layout the relative edges were compiled against.
    fn rebuild_edges(&mut self, cache: &Cache) -> Result<(), T1Error> {
        self.chains.reset();
        self.runner.dispatch.reset();
        self.note_dropped();
        let entries: Vec<(u64, CachedBlockMeta)> = self
            .cache_meta
            .iter()
            .map(|(pc, meta)| (*pc, meta.clone()))
            .collect();
        for (pc, meta) in entries {
            let offset = meta.offset as usize;
            let body_entry = cache.code_addr(offset + meta.body_offset as usize)?;
            if self.config.chain {
                let sites: Vec<ChainSite> = meta.sites.iter().map(|site| site.to_site()).collect();
                let poll = self.poll_entry_addr(cache, offset, meta.body_offset as usize)?;
                self.chains
                    .publish(cache, offset, pc, body_entry, poll, &sites, &self.pool)?;
            }
            if self.indirect_dispatch() {
                self.runner.dispatch.publish(cache, pc, body_entry);
            }
        }
        self.cache_base = cache.rx_addr();
        Ok(())
    }

    /// A stable fingerprint of the translation options that affect generated code and the
    /// inter-block ABI, for the persistent cache header.
    ///
    /// See [T1Config::fingerprint]. Importing a cache image into a translator with a different
    /// fingerprint is not supported: a chained edge enters a body entry that assumes the
    /// static register homes and flag conventions the bytes were compiled with.
    pub fn config_fingerprint(&self) -> u64 {
        self.config.fingerprint()
    }

    /// Bind the persistent-cache metadata to `cache`, dropping it when the cache changed.
    fn bind_cache_meta(&mut self, cache: &Cache) {
        let base = cache.rx_addr();
        if self.cache_base != base {
            self.job_gen += 1;
            self.cache_meta.clear();
            self.callers.clear();
            self.dead_faults.clear();
            self.regions.clear();
            self.cache_base = base;
        }
    }

    /// The shared out-of-line home sequences this translator may install, when enabled.
    fn shared_blob(&self) -> Option<&SharedBlob> {
        if !self.config.chain || !self.config.shared_home_sequences {
            return None;
        }
        self.home_sequences.as_ref()?.shared.as_ref()
    }

    /// Where the shared sequences would be for `cache`, if they are or can become usable.
    ///
    /// A fresh cache gets them at offset zero; a cache that already holds bytes accepts them
    /// only when those bytes are exactly the blob (another translator installed it first).
    /// Otherwise the translator falls back to per-block sequences for this cache.
    fn shared_home_candidate(&self, cache: &Cache) -> Option<SharedHome> {
        let blob = self.shared_blob()?;
        let base = cache.rx_addr();
        let usable = if cache.used() == 0 {
            true
        } else {
            cache.used() >= blob.bytes.len()
                && cache.bytes_rw(0, blob.bytes.len()).ok()? == blob.bytes.as_slice()
        };
        usable.then_some(SharedHome {
            prologue: base as u32,
            epilogue: blob.epilogue_addr(base),
            stubs: blob.stubs_at(base),
            sys_mem: blob.sys_mem_stub.map(|at| base as u32 + at),
            sys_helper: blob.sys_helper_stub.map(|at| base as u32 + at),
        })
    }

    /// Whether this translator pools the cold halves of the direct exits.
    ///
    /// The pool is the second half of the shared exit stubs: an entry materialises the guest PC
    /// in `rcx` in front of the shared `NextPc` stub, so it needs chaining (a chainable site
    /// carries the cold half), the compact exit form (the shared stub is the compact one) and
    /// the shared stubs themselves. A cache that could not take the blob gets neither.
    fn stub_pool_enabled(&self) -> bool {
        self.config.chain
            && self.config.compact_exits
            && self.config.shared_exit_stubs
            && self.config.stub_pool
    }

    /// The entries a block's compiler may consult, when this cache can take them at all.
    ///
    /// `None` when the cache did not take the shared stubs: the emitted block then carries the
    /// per-site cold half exactly as before, and no entry is ever created.
    fn pool_view(&self, shared_home: Option<SharedHome>) -> Option<&StubPool> {
        if !self.stub_pool_enabled() || shared_home?.stubs.is_none() {
            return None;
        }
        Some(&self.pool)
    }

    /// Install the cold-stub pool entries for `pcs`, returning their executable addresses.
    ///
    /// An entry owns the tail of the cache: it is placed at [crate::pool::StubPool::floor] and
    /// lowers that floor, so it can never collide with a block or with the gaps a persistent
    /// image replays. Entries are cold code emitted once the block they serve compiled; nothing
    /// patches one afterwards, and the pool map only learns about an entry after its bytes are
    /// written, so a failed compile never publishes a half entry.
    fn install_pool_entries(
        &mut self,
        cache: &mut Cache,
        stub: u32,
        pcs: &[u64],
    ) -> Result<Vec<u32>, T1Error> {
        let mut addresses = Vec::with_capacity(pcs.len());
        for &pc in pcs {
            // A PC the pool already serves keeps its entry: a deferred publish may name a site
            // whose target an earlier batch already installed, and a later unpatch may still
            // use the address the earlier sites were pointed at.
            if let Some(address) = self.pool.entry(pc) {
                addresses.push(address);
                continue;
            }
            let len = entry_len(pc);
            let floor = self.pool.floor();
            // Leave [crate::pool::GUARD] bytes between the highest block byte and the entry:
            // a site must never end exactly where its entry begins (a zero displacement is the
            // fall-through form the chain map writes for an inline cold half).
            let low = floor
                .checked_sub(len)
                .filter(|low| *low >= cache.used() + crate::pool::GUARD)
                .ok_or(T1Error::Cache(rox_cache::CacheError::OutOfSpace {
                    requested: len,
                    available: floor.saturating_sub(cache.used() + crate::pool::GUARD),
                }))?;
            let address = cache.code_addr(low)?;
            let (bytes, len) = entry_bytes(pc, address, stub)?;
            cache.write(low, &bytes[..len])?;
            self.pool.insert(pc, address, len);
            self.stats.pool_entries += 1;
            self.stats.pool_bytes += len as u64;
            addresses.push(address);
        }
        Ok(addresses)
    }

    /// The shared-sequence addresses to use while emitting the next block.
    ///
    /// Pure and allocation-free: [T1::ensure_shared_home] performs the write only after the
    /// block compiled, so a refusal leaves the cache untouched.
    fn shared_home_for_compile(&self, cache: &Cache) -> Option<SharedHome> {
        // An empty cache at the remembered base is a different cache mapped where the old one
        // was (for example after a reset and a reopen), so its blob has to be written again.
        if self.shared_base == Some(cache.rx_addr()) && cache.used() != 0 {
            return self.shared_home;
        }
        self.shared_home_candidate(cache)
    }

    /// Write the shared prologue and epilogue into `cache`.
    ///
    /// They start at cache offset zero, which is only free when this translator is the first
    /// writer of the cache; a cache that already holds the blob is accepted as is.
    fn ensure_shared_home(&mut self, cache: &mut Cache) -> Result<(), T1Error> {
        let base = cache.rx_addr();
        if self.shared_base == Some(base) && cache.used() != 0 {
            return Ok(());
        }
        self.shared_home = None;
        self.shared_base = Some(base);
        let Some(blob) = self.shared_blob().map(|blob| blob.bytes.clone()) else {
            return Ok(());
        };
        if cache.used() == 0 {
            let offset = cache.alloc(blob.len(), 16)?;
            if offset != 0 {
                return Err(T1Error::CacheImage(
                    "shared home sequences did not land at cache offset zero",
                ));
            }
            cache.write(0, &blob)?;
        }
        self.shared_home = self.shared_home_candidate(cache);
        Ok(())
    }

    /// Whether the host call/return pairing is active.
    ///
    /// It needs chaining: the call site needs a published block entry for its direct callee, and
    /// without chaining a single [`T1::run_block`] must stay one block so the unchained
    /// dispatcher contract is unchanged.
    fn call_pairing(&self) -> bool {
        self.config.call_pairing && self.config.chain
    }

    /// Whether indirect exits carry a shadow-map probe.
    ///
    /// It needs chaining for the same reason pairing does: an indirect hit enters a translated
    /// block without a host call, which is only sound when one [T1::run_block] may execute more
    /// than one block.
    fn indirect_dispatch(&self) -> bool {
        self.config.indirect_dispatch && self.config.chain
    }

    /// Whether caller-continuation flag liveness is active (the global-bit form).
    ///
    /// It needs liveness (the whole analysis) and the strict boundary convention: under
    /// AbiFlags the flags are dead at every boundary, so following a return would be pointless.
    fn caller_flags(&self) -> bool {
        self.config.caller_flags && flags_analysis_on(&self.config)
    }

    /// Whether the per-call-site liveness byte is active.
    ///
    /// Same prerequisites as [T1::caller_flags]; with both switches on the per-site byte wins,
    /// because it is strictly more precise and the two conditional forms must not mix in one
    /// [crate::flags::FlagNeed].
    fn call_site_flags(&self) -> bool {
        self.config.call_site_flags && flags_analysis_on(&self.config)
    }

    /// Turn on the caller-liveness bit (monotone).
    fn set_caller_live(&mut self) {
        if self.flags.set_caller_live() {
            self.stats.caller_flags_bumps += 1;
        }
    }

    /// Evaluate the continuation of a call site: if it definitely reads flags, turn on the
    /// caller-liveness bit so every optimistic exit emitted so far takes its pack path.
    ///
    /// A continuation that needs only some bits (a `B.cond` on the result of the call, say)
    /// still forces the bit: the conditional exits pack all four bits, and a skipped pack would
    /// leave the bits it reads stale. A continuation whose need is a pure boundary observation
    /// (it ends in a syscall or an untrusted return without reading the flags itself) does not:
    /// that boundary packs at its own exit. A continuation that is itself only conditionally
    /// live leaves the decision to the bit, which is already the bit this call would set.
    fn note_caller_continuation<M: Memory>(
        &mut self,
        mem: &M,
        continuation: u64,
        persona: &Persona,
    ) {
        // The graph may have grown since this continuation was last queried (a block compiled
        // on another path adds the preds that make a return trusted), so decide the bit from a
        // fresh query rather than a possibly conservative memo.
        self.flags.clear_live_cache();
        let need = self
            .flags
            .live_need(&mut self.decode_cache, mem, continuation, persona);
        if need.has_guest_read() {
            self.set_caller_live();
        }
    }

    /// The libc routine whose code starts at `pc`, when [`T1Config::thunks`] is on and the
    /// configuration can run it: its host template recovers from guest faults through the
    /// identity map (user mode), it retires a whole routine as one block (no retired
    /// instruction count, no single-stepping), and r10 is free.
    fn thunk_at<M: Memory>(&self, mem: &M, pc: u64) -> Option<rox_thunks::Thunk> {
        if !self.config.thunks
            || self.config.system_mem
            || self.config.count_retired
            || self.config.single_step
            || !self.config.helper_memory
            // The templates use r10 as scratch, which a custom map may make a home.
            || self.config.register_map.sp_home() == Some(HReg::R10)
            || self
                .config
                .register_map
                .mapped()
                .any(|(_, host)| host == HReg::R10)
        {
            return None;
        }
        rox_thunks::recognise(pc, &mut |addr| mem.fetch(addr).ok())
    }

    /// Whether the block at `pc` is (or would be) translated as a native libc routine
    /// ([`T1Config::thunks`]). A region planner keeps such a callee a real call instead of
    /// inlining its guest code.
    pub fn is_thunk_entry<M: Memory>(&self, mem: &M, pc: u64) -> bool {
        self.thunk_at(mem, pc).is_some()
    }

    /// Whether a block compiled now may inline its direct call ([`T1Config::inline_calls`]).
    ///
    /// Not while an entry-profile window is open. The tier-up plans its regions from the
    /// window's per-block entry counts, and an inlined callee is never entered: a hot loop
    /// around a leaf call would look as if it never reached its back edge. The window's hot
    /// blocks are translated again when it ends, and then take their callees in line.
    /// (Counting for the callee at the call site was measured too: no faster, and more
    /// translation work during start-up.)
    fn inline_calls_now(&self) -> bool {
        self.config.inline_calls
            && self.call_pairing()
            && !self.entry_profile.active
            && !self.config.caller_flags
            && !self.config.call_site_flags
    }

    /// Translate `caller` (a decoded block that ends in a direct `BL` to `target`) together
    /// with its callee as one call-inlining region ([`T1Config::inline_calls`]) and publish
    /// it under the block's entry PC. `None` leaves nothing behind but eagerly translated
    /// blocks, and the caller then translates the ordinary block.
    ///
    /// To the dispatcher the result is a T1 block over the caller's own words: its
    /// `guest_bytes` cover the whole calling block, and the callee's words are covered by
    /// the callee's *own* block, which is translated first and recorded as embedded
    /// ([`T1::region_embeds`]). Whatever drops that block (a write to its words, an unmap, a
    /// breakpoint, a retranslation) therefore drops every region that inlined it, through
    /// the same closure that drops the callers of a paired call.
    fn compile_inlined_call<M: Memory>(
        &mut self,
        cache: &mut Cache,
        state: &CpuState,
        mem: &M,
        caller: &[Inst],
        target: u64,
        persona: Persona,
    ) -> Option<TranslatedBlock> {
        use crate::region::{BlockEnd, Edge, LeaveKind};
        let entry_pc = caller.first()?.addr;
        let plan = self.inline_call_plan(mem, caller, target, persona)?;
        self.pair_target(cache, state, mem, target, &persona)?;
        // The callee's side exits are made as paired calls of the blocks they reach
        // ([Compiler::emit_side_call]), which therefore should exist; one that cannot be
        // translated now keeps the plain exit.
        let callee = plan.leaves.iter().find_map(|&(_, kind)| match kind {
            LeaveKind::Inline { callee } => Some(callee as usize),
            _ => None,
        })?;
        for block in &plan.blocks[callee..] {
            if let BlockEnd::Cond { taken, fallthrough } = block.end {
                for edge in [taken, fallthrough] {
                    if let Edge::Exit { target, .. } = edge {
                        self.pair_target(cache, state, mem, target, &persona);
                    }
                }
            }
        }
        // Nothing may be displaced: a region that replaces a block unlinks it and its
        // callers, and only a dispatcher that asked for that can forget their handles.
        if self.cache_meta.contains_key(&entry_pc) {
            return None;
        }
        let span = 4 * caller.len() as u64;
        let region = self
            .compile_region_trace(cache, mem, &plan, persona, Some(span))
            .ok()?;
        debug_assert!(
            region.unlinked.is_empty(),
            "an inlined call displaced a block"
        );
        self.inline_regions.insert(entry_pc);
        self.stats.inlined_calls += 1;
        Some(region.block)
    }

    /// The plan of a call-inlining region for the block `caller` (which ends in a direct `BL`
    /// to `target`), or `None` when the callee is not a small leaf.
    ///
    /// The callee is the decoded block at `target`: at most [`INLINE_CALLEE_INSNS`]
    /// instructions ending in `RET x30`, with only forward conditional branches before it.
    /// Both lists are cut into region blocks at their conditional branches and at the
    /// instructions those branches reach inside the same list; every other branch target is
    /// a side exit. The `BL` is a [`crate::region::LeaveKind::Inline`] and the `RET` a
    /// [`crate::region::LeaveKind::Guard`] whose predicted target is the call's own link, so
    /// the plan makes no assumption the emitter does not check at run time.
    fn inline_call_plan<M: Memory>(
        &mut self,
        mem: &M,
        caller: &[Inst],
        target: u64,
        persona: Persona,
    ) -> Option<crate::region::RegionPlan> {
        use crate::region::{BlockEnd, Edge, LeaveKind, RegionPlan, RegionShape};
        let last = *caller.last()?;
        let entry_pc = caller.first()?.addr;
        let link = last.addr.wrapping_add(4);
        if target == link || caller.len() > INLINE_CALLER_INSNS {
            return None;
        }
        let callee: Vec<Inst> = match self.decode_cache.lookup(mem, target, persona).ok()? {
            DecodedLookup::Cached { index, .. } => self.decode_cache.insts_at(index).to_vec(),
            DecodedLookup::Owned(insts, _) => insts,
        };
        if callee.len() > INLINE_CALLEE_INSNS
            || !matches!(callee.last()?.op, Op::Ret { rn } if rn == LR)
        {
            return None;
        }
        // The two lists must not share an instruction: a region block is named by its PC.
        let within = |list: &[Inst], pc: u64| {
            let first = list[0].addr;
            pc >= first && pc < first + 4 * list.len() as u64
        };
        if within(caller, target) || within(&callee, entry_pc) || within(&callee, link - 4) {
            return None;
        }
        let mut blocks = Vec::new();
        let caller_last = inline_blocks(caller, 0, &mut blocks)?;
        let callee_first = blocks.len();
        let callee_last = inline_blocks(&callee, callee_first, &mut blocks)?;
        blocks[caller_last].end = BlockEnd::Leave { dirty: 0 };
        blocks[callee_last].end = BlockEnd::Leave { dirty: 0 };
        let mut plan = RegionPlan::new(entry_pc, RegionShape::Func, blocks);
        plan.leaves.push((
            caller_last as u16,
            LeaveKind::Inline {
                callee: callee_first as u16,
            },
        ));
        plan.leaves.push((
            callee_last as u16,
            LeaveKind::Guard {
                next: Edge::Exit {
                    target: link,
                    dirty: 0,
                },
            },
        ));
        Some(plan)
    }

    /// Find or translate the direct callee of a `BL` block and return its entry address.
    ///
    /// Translation is eager and bounded: the callee is pushed on [`T1::compile_stack`] so a
    /// recursive call falls back instead of recursing forever, the nesting is limited by
    /// [`MAX_CALL_DEPTH`], and one top-level compile translates at most
    /// [`MAX_EAGER_CALLEES`] extra blocks. Every fallback simply leaves the `BL` with its
    /// ordinary dispatcher exit, which is always correct.
    fn pair_callee<M: Memory>(
        &mut self,
        cache: &mut Cache,
        state: &CpuState,
        mem: &M,
        last: &Inst,
        persona: &Persona,
    ) -> Option<(u64, u32)> {
        let Op::BranchLink { target } = last.op else {
            return None;
        };
        // `bl .+4` materialises the PC in x30; it is not a function call.
        if target == last.addr.wrapping_add(4) {
            return None;
        }
        // With page-local linking (`system_page_local_below`), a paired `BL` embeds a direct
        // `call rel32` that `revoke_cross_page` does not unlink. Only pair calls inside the
        // global high half or staying on the caller's own 4 KiB page (and whose callee stays
        // on that same page).
        let below = self.config.system_page_local_below;
        if below != 0 {
            let caller_pc = self.compile_stack.last().copied().unwrap_or(last.addr);
            let high_both = caller_pc >= below && target >= below;
            let same_page = caller_pc < below
                && target < below
                && ((caller_pc ^ target) & !0xfff) == 0
                && ((last.addr ^ target) & !0xfff) == 0;
            if !high_both && !same_page {
                return None;
            }
        }
        let paired = self.pair_target(cache, state, mem, target, persona)?;
        if below != 0 && target < below {
            let fits = self
                .cache_meta
                .get(&target)
                .is_some_and(|meta| (target & 0xfff) + u64::from(meta.guest_bytes) <= 0x1000);
            if !fits {
                return None;
            }
        }
        Some(paired)
    }

    /// Find or translate the block at `target` for a paired call to it, within the eager
    /// translation bounds of [T1::pair_callee].
    fn pair_target<M: Memory>(
        &mut self,
        cache: &mut Cache,
        state: &CpuState,
        mem: &M,
        target: u64,
        persona: &Persona,
    ) -> Option<(u64, u32)> {
        if self.compile_stack.contains(&target)
            || self.compile_stack.len() >= MAX_CALL_DEPTH
            || self.eager_budget == 0
        {
            return None;
        }
        if let Some(entry) = self.chains.entry(target) {
            return Some((target, entry));
        }
        self.eager_budget -= 1;
        // A recorded copy of the callee (the transparent code cache) is cheaper than a
        // translation.
        if self.replay_from_source(cache, mem, target, 0) {
            return self.chains.entry(target).map(|entry| (target, entry));
        }
        // A refused or otherwise failed callee is no reason to fail the caller: the BL keeps its
        // dispatcher exit, and a later attempt hits the refusal cache or retries the translation.
        if self.compile(cache, state, mem, target, *persona).is_err() {
            return None;
        }
        self.chains.entry(target).map(|entry| (target, entry))
    }

    /// Install (or remove) the recorded blocks [T1::pair_target] replays instead of
    /// translating an eager callee. The blocks must belong to the layout this translator's
    /// cache reserved with [T1::reserve_cached_layout]; one that does not is refused by
    /// [T1::publish_cached_block] and the callee is translated after all.
    pub fn set_block_source(&mut self, source: Option<alloc::boxed::Box<dyn crate::BlockSource>>) {
        self.block_source = source;
    }

    /// Replay the recorded block at `pc` from the [crate::BlockSource], first the callee its
    /// paired call embeds. Only a block whose guest words are still the recorded ones is
    /// replayed; it then counts as fresh, so the dispatcher watches it like a translation.
    fn replay_from_source<M: Memory>(
        &mut self,
        cache: &mut Cache,
        mem: &M,
        pc: u64,
        depth: u32,
    ) -> bool {
        if self.block_source.is_none()
            || self.cache_meta.contains_key(&pc)
            || self.regions.contains_key(&pc)
        {
            return false;
        }
        let Some(block) = self
            .block_source
            .as_mut()
            .and_then(|source| source.block(pc))
        else {
            return false;
        };
        let mut words = Vec::with_capacity(block.guest_bytes as usize / 4);
        for at in (0..u64::from(block.guest_bytes)).step_by(4) {
            match mem.read_u32(pc.wrapping_add(at)) {
                Ok(word) => words.push(word),
                Err(_) => return false,
            }
        }
        if block.guest_words == 0 || crate::persist::guest_words_hash(words) != block.guest_words {
            return false;
        }
        if let Some(callee) = block.call_target
            && !self
                .cache_meta
                .get(&callee)
                .is_some_and(|meta| meta.from_image)
            && (depth >= 8 || !self.replay_from_source(cache, mem, callee, depth + 1))
        {
            return false;
        }
        if self.publish_cached_block(cache, &block, true).is_err() {
            return false;
        }
        self.fresh.push(pc);
        self.stats.source_replays += 1;
        true
    }

    /// Translate the block that starts at \`entry_pc\`.
    ///
    /// \`state\` is accepted for translation-time specialisation (the design's "de-hoisting" of
    /// values the guest has already materialised). v1 does not read it: every template depends
    /// only on the decoded instruction and the persona, so a block is valid for any state.
    ///
    /// The block is decoded through \`mem\`, so translation honours the guest address space, and
    /// it ends at the first terminator (branch, return, call, SVC, HLT) or after
    /// [\`T1Config::max_insns\`] instructions.
    ///
    /// # Instructions this slice translates
    ///
    /// * moves: MOVN, MOVZ, MOVK;
    /// * add/sub: immediate, shifted-register and extended-register ADD, ADDS, SUB, SUBS (and
    ///   hence CMP, CMN), at 32 and 64 bits;
    /// * logic: immediate and shifted-register AND, ORR, EOR, BIC, ORN, ANDS, BICS (and hence
    ///   TST);
    /// * bitfield: SBFM, UBFM and BFM with all their aliases (LSL/LSR/ASR immediate, UBFX, SBFX,
    ///   UBFIZ, SBFIZ, SXTB/SXTH/SXTW, UXTB/UXTH, BFI, BFXIL);
    /// * multiply: MADD, MSUB (and MUL, MNEG);
    /// * conditional select: CSEL, CSINC, CSINV, CSNEG (and hence CSET, CSETM);
    /// * conditional compare: CCMP and CCMN, lowered branchlessly;
    /// * PC-relative addresses: ADR and ADRP;
    /// * branches: B, BL, B.cond, CBZ, CBNZ, TBZ, TBNZ, BR, BLR, RET;
    /// * memory: LDR/STR/LDRB/STRB/LDRH/STRH/LDRSW with offset, pre-index, post-index,
    ///   register-offset and literal addressing, plus LDP/STP at 32 and 64 bits;
    /// * NOP and hint-space no-ops, and SVC.
    ///
    /// Everything else is [\`T1Error::Unsupported\`]; nothing is emitted for a block that fails,
    /// so the cache stays usable and the caller can run T0 instead.
    pub fn compile<M: Memory>(
        &mut self,
        cache: &mut Cache,
        state: &CpuState,
        mem: &M,
        entry_pc: u64,
        persona: Persona,
    ) -> Result<TranslatedBlock, T1Error> {
        // A compile that starts from the dispatcher gets a fresh eager-callee budget; a
        // recursive compile for call pairing shares its parent's.
        let top_level = self.compile_stack.is_empty();
        if top_level {
            self.eager_budget = MAX_EAGER_CALLEES;
        }
        self.compile_stack.push(entry_pc);
        let result = self.compile_entry(cache, state, mem, entry_pc, persona);
        self.compile_stack.pop();
        // The graph grew while this block was compiled; answers cached against the older graph
        // may be more conservative than the next caller-site query needs.
        self.flags.end_compile();
        result
    }

    /// The translation body behind [`T1::compile`], with `entry_pc` already pushed on the
    /// in-progress stack so eager callee translation can detect cycles.
    fn compile_entry<M: Memory>(
        &mut self,
        cache: &mut Cache,
        state: &CpuState,
        mem: &M,
        entry_pc: u64,
        persona: Persona,
    ) -> Result<TranslatedBlock, T1Error> {
        // A decode entry holds no host address, but it describes guest words for one code cache.
        // Bind before the refusal lookup so a cache change invalidates it on any compile attempt.
        self.decode_cache.bind(cache);
        // The persistent-cache metadata (offsets and exit sites) is only meaningful for the
        // cache that produced it, so a cache change drops it with the rest of the per-cache
        // state.
        self.bind_cache_meta(cache);
        // Pool entries are cache addresses, so they belong to exactly one cache, like the chain
        // map: a cache change drops them. The bind runs before the refusal lookup so a refused
        // compile still leaves the translator describing the cache it was handed.
        self.pool.bind(cache);
        // The shared home sequences are installed only once a block has compiled (see below),
        // so a refused block still leaves the cache untouched. This is the address the emitted
        // calls and jumps will name; it is a pure function of the cache and the blob.
        let shared_home = self.shared_home_for_compile(cache);
        // The refusal cache comes first: a dispatcher retries compile for every PC without a
        // block, and an untranslatable PC is retried on every execution of the T0 fallback, so
        // no per-compile validation may run before this lookup.
        if let Some(&error) = self.refused.get(&entry_pc) {
            return Err(error);
        }
        // A block that is already resident (translated eagerly as the callee of a paired `bl`,
        // or imported from a persistent cache) is handed back instead of translated again; a
        // call-inlining region is such a block too ([T1::compile_inlined_call]). A
        // second copy would orphan the first one, which its callers' `call` instructions still
        // name: the metadata would describe only the copy nobody calls, so an exported image
        // would hold callers whose callee bytes are missing. Every path that wants a fresh
        // translation (guest code changed, a profile retranslation, a region taking the PC)
        // drops the block first, which removes its metadata; `bind_cache_meta` above already
        // dropped everything that belongs to another cache.
        if (!self.regions.contains_key(&entry_pc) || self.inline_regions.contains(&entry_pc))
            && let Some(meta) = self.cache_meta.get(&entry_pc)
            && let Ok(entry) = cache.code_addr(meta.offset as usize)
        {
            return Ok(TranslatedBlock {
                entry: u64::from(entry) as usize as *const u8,
                guest_pc: entry_pc,
                guest_bytes: u64::from(meta.guest_bytes),
                kind: meta.kind,
            });
        }
        if !self.map_supported {
            return Err(T1Error::UnsupportedRegisterMap);
        }
        if self.call_pairing() {
            // A paired call site captures an entry address, so never consult a block map that
            // describes a different cache: bind first, which drops stale entries.
            self.chains.bind(cache);
        }
        if self.indirect_dispatch() {
            // Same rule for the dispatch table: an entry is a host address inside one cache, so
            // drop every stale entry before this compile can publish into the new one.
            if self.runner.dispatch.bind(cache) {
                self.note_dropped();
            }
        }
        let lookup = match self.decode_cache.lookup(mem, entry_pc, persona) {
            Ok(lookup) => lookup,
            Err(error) => {
                if matches!(error, T1Error::Unsupported { .. }) {
                    self.refused.insert(entry_pc, error);
                    self.flags.note_fallback(mem, entry_pc, &persona);
                }
                return Err(error);
            }
        };
        let flags = lookup.flags();
        // Compilation has the decoded list in hand; record its flag summary so the first flag
        // query for this PC is a map lookup instead of a second decode or decode-cache probe.
        self.flags.record(entry_pc, flags);
        // A hit (or a cache-on miss) leaves the instruction list resident, so the compiler
        // borrows it later. With the cache disabled the lookup hands the list back and this
        // local owns it for the duration of the compile.
        let (owned, cached) = match lookup {
            DecodedLookup::Cached { index, .. } => (None, Some(index)),
            DecodedLookup::Owned(insts, _) => (Some(insts), None),
        };
        // A known libc routine ([`T1Config::thunks`]): the block is the routine's first
        // instruction with the routine's host implementation in front of it
        // ([Compiler::emit_thunk]), and its guest range is the whole routine, so a change
        // anywhere in the routine (or a persistent cache replayed over other code) drops it.
        let thunk = self.thunk_at(mem, entry_pc).and_then(|thunk| {
            let first = match &owned {
                Some(insts) => insts[0],
                None => self
                    .decode_cache
                    .insts_at(cached.expect("a cached lookup names a resident block"))[0],
            };
            if crate::region::is_terminator(&first.op) && !is_cond_branch(&first.op) {
                return None;
            }
            let words: Option<Vec<u32>> = (0..u64::from(thunk.span / 4))
                .map(|i| mem.fetch(entry_pc.wrapping_add(4 * i)).ok())
                .collect();
            Some((thunk, first, guest_words_hash(words?)))
        });
        let (owned, cached) = match thunk {
            Some((_, first, _)) => (Some(alloc::vec![first]), None),
            None => (owned, cached),
        };
        // The guest word hash pins the exact instruction bytes this block is translated from, so
        // a persistent cache can refuse a block whose code changed after training, and a
        // self-modifying guest can be detected word for word.
        let (last, guest_bytes, guest_words) = match &owned {
            Some(insts) => (
                *insts.last().expect("a decoded block is never empty"),
                4 * insts.len() as u64,
                hash_insts(insts),
            ),
            None => {
                let insts = self
                    .decode_cache
                    .insts_at(cached.expect("a cached lookup names a resident block"));
                (
                    *insts.last().expect("a decoded block is never empty"),
                    4 * insts.len() as u64,
                    hash_insts(insts),
                )
            }
        };
        let (guest_bytes, guest_words) = match thunk {
            Some((thunk, _, words)) => (u64::from(thunk.span), words),
            None => (guest_bytes, guest_words),
        };
        let thunk = thunk.map(|(thunk, _, _)| thunk);
        if thunk.is_some() {
            self.stats.thunks += 1;
        }
        // A direct call of a small leaf callee is translated with the callee in line
        // ([`T1Config::inline_calls`]); any refusal falls through to the ordinary block.
        if let Op::BranchLink { target } = last.op
            && self.inline_calls_now()
            && !self.cache_meta.contains_key(&entry_pc)
        {
            let caller: Vec<Inst> = match &owned {
                Some(insts) => insts.clone(),
                None => self
                    .decode_cache
                    .insts_at(cached.expect("a cached lookup names a resident block"))
                    .to_vec(),
            };
            if let Some(block) =
                self.compile_inlined_call(cache, state, mem, &caller, target, persona)
            {
                return Ok(block);
            }
        }
        let kind = block_kind(&last.op);
        // A call site whose continuation reads flags turns on the monotone caller-liveness bit
        // before the callee (which may already be compiled) can execute again. The callee's
        // optimistic exits test the bit at run time, so a late caller needs no recompilation.
        if self.caller_flags() {
            match last.op {
                Op::BranchLink { target } if target != last.addr.wrapping_add(4) => {
                    let continuation = last.addr.wrapping_add(4);
                    self.note_caller_continuation(mem, continuation, &persona);
                }
                Op::BranchLinkReg { .. } => {
                    let continuation = last.addr.wrapping_add(4);
                    self.note_caller_continuation(mem, continuation, &persona);
                }
                // A BR or a RET whose link register is not x30 can leave for an arbitrary
                // target, so the caller continuations of any function it reaches are not known.
                Op::BranchReg { .. } => {
                    self.set_caller_live();
                }
                Op::Ret { rn } if rn != LR => {
                    self.set_caller_live();
                }
                _ => {}
            }
        }
        // Pair a direct BL with its callee before translating this block: the call template
        // needs the callee's published entry address, so the callee is translated first.
        let call_target = if self.call_pairing() {
            self.pair_callee(cache, state, mem, &last, &persona)
        } else {
            None
        };
        // Ask the flag analysis about every direct exit before the instructions move into the
        // compiler. The compiler then knows, per edge, whether the successor needs the flags.
        // The analysis reads decoded blocks from the same cache, so each successor PC is
        // decoded once whether this compile or a later one needs those words.
        // The block's own live-in need is queried too: a block entered with the tuple
        // authoritative needs the bits its own reads and its reachable readers share, and the
        // parked entry mask is exactly that answer.
        let analysis_on =
            self.config.flags_policy == FlagsPolicy::Strict && self.config.flag_liveness;
        let own_need = if analysis_on {
            self.flags
                .live_need(&mut self.decode_cache, mem, entry_pc, &persona)
        } else {
            FlagNeed::boundary()
        };
        // A call installs the kind of its own continuation for its callee. The analysis asks
        // for the same answer through the same memo, so the pack decisions made for this
        // block's predecessors and the byte the call installs at run time cannot disagree.
        let call_site = if self.call_site_flags() && analysis_on && thunk.is_none() {
            flags.call_cont.map(|continuation| CallSite {
                kind: self.flags.continuation_call(
                    &mut self.decode_cache,
                    mem,
                    continuation,
                    &persona,
                ),
            })
        } else {
            None
        };
        let mut successor_reads: Vec<(u64, FlagNeed)> = Vec::new();
        if analysis_on {
            // A thunk block is cut after its first instruction: its exits are that
            // instruction's, not the decoded block's.
            let targets: Vec<u64> = match (thunk, last.op) {
                (
                    Some(_),
                    Op::CondBranch { target, .. }
                    | Op::CompareBranch { target, .. }
                    | Op::TestBranch { target, .. },
                ) => alloc::vec![target, last.addr.wrapping_add(4)],
                (Some(_), _) => alloc::vec![last.addr.wrapping_add(4)],
                (None, _) => flags
                    .successors
                    .into_iter()
                    .flatten()
                    .chain(flags.sides.iter())
                    .collect(),
            };
            for target in targets {
                if successor_reads.iter().any(|&(pc, _)| pc == target) {
                    continue;
                }
                let mut need = self
                    .flags
                    .live_need(&mut self.decode_cache, mem, target, &persona);
                if let Some(site) = call_site
                    && Some(target) == flags.call_target
                {
                    need = need.resolve_call(site.kind);
                }
                // AAPCS64 (`T1Config::abi_call_flags`): the callee edge carries no flags. A
                // side exit to the same PC is an ordinary branch and keeps its need.
                if self.flags.abi_calls()
                    && Some(target) == flags.call_target
                    && !flags.sides.iter().any(|side| side == target)
                {
                    need = FlagNeed::NEVER;
                }
                successor_reads.push((target, need));
            }
        }
        // The analysis is off exactly when the call-site byte is: nothing to install then.
        let insts = match owned {
            Some(insts) => InstList::Owned(insts),
            None => InstList::Borrowed(
                self.decode_cache
                    .insts_at(cached.expect("a cached lookup names a resident block")),
            ),
        };
        let profile_exits = if self.profiling {
            successor_reads
                .iter()
                .map(|&(pc, need)| FlagExit {
                    guest_pc: pc,
                    mask: need.mask().bits(),
                    caller_live: need.caller_conditional(),
                    dynamic: need.has_dynamic(),
                })
                .collect()
        } else {
            Vec::new()
        };
        let profile_slot = self.entry_profile_slot();
        let jump_hint = loaded_branch_target(&insts, mem);
        if self.defer_emit
            && self.compile_stack.len() == 1
            && (self.entry_profile.shared || !self.entry_profile.active)
        {
            // [T1::compile_prepare]: everything that reads the translator's tables is done;
            // the emission runs without them ([CompileJob::emit]).
            let job = CompileJob {
                config: self.config,
                insts: insts.to_vec(),
                own_need,
                successor_reads,
                call_target,
                call_site,
                profiling: self.profiling,
                home_sequences: self.home_sequences.clone(),
                shared_home,
                pooled: self.pool_view(shared_home).is_some(),
                sve_vl: crate::sve_fast::FastVl::of(state),
                profile_slot,
                profile_shared: self.entry_profile.shared,
                jump_hint,
                thunk,
                call_polls: self.call_polls(call_target.iter().map(|&(pc, _)| pc)),
                entry_pc,
                guest_bytes,
                guest_words,
                kind,
                profile_exits,
                job_gen: self.job_gen,
                cache_base: cache.rx_addr(),
            };
            if profile_slot.is_some() {
                // Taken now, so that jobs emitted at the same time count in different
                // slots. A job that is thrown away leaves its slot without a block.
                self.entry_profile.take_shared_slot(entry_pc);
            }
            self.deferred = Some(alloc::boxed::Box::new(job));
            // Never seen by a caller: [T1::compile_prepare] takes the job instead.
            return Err(T1Error::UnsupportedRegisterMap);
        }
        let mut compiler = Compiler::new(
            &self.config,
            insts,
            own_need,
            successor_reads,
            call_target,
            call_site,
            self.profiling,
            self.home_sequences.as_ref(),
            shared_home,
            self.pool_view(shared_home),
        )
        .with_sve_vl(crate::sve_fast::FastVl::of(state));
        compiler.profile_slot = profile_slot;
        compiler.profile_shared = self.entry_profile.shared;
        compiler.jump_hint = jump_hint;
        compiler.thunk = thunk;
        compiler.call_polls = self.call_polls(call_target.iter().map(|&(pc, _)| pc));
        let compiled = match compiler.compile(entry_pc) {
            Ok(compiled) => compiled,
            Err(error) => {
                if matches!(error, T1Error::Unsupported { .. }) {
                    self.refused.insert(entry_pc, error);
                    self.flags.note_fallback(mem, entry_pc, &persona);
                }
                return Err(error);
            }
        };
        let (block, _, _) = self.publish_compiled(
            cache,
            compiled,
            shared_home,
            Published {
                entry_pc,
                guest_bytes,
                guest_words,
                kind,
                call_target,
                own_need,
                profile_exits,
                region: None,
                region_calls: Vec::new(),
                slot_reserved: false,
            },
        )?;
        Ok(block)
    }

    /// The emitter half of [T1::compile_region]: `plan` is verified and linear (every in-region
    /// edge is the next block in layout or the head).
    pub(crate) fn compile_region_trace<M: Memory>(
        &mut self,
        cache: &mut Cache,
        mem: &M,
        plan: &crate::region::RegionPlan,
        persona: Persona,
        inline_span: Option<u64>,
    ) -> Result<crate::region::CompiledRegion, T1Error> {
        let entry_pc = plan.entry_pc;
        let refuse = |pc: u64, what: &'static str| T1Error::Unsupported { pc, word: 0, what };
        if !self.config.chain
            || self.config.single_step
            || self.config.bounded_chains()
            || !self.map_supported
        {
            return Err(refuse(entry_pc, "region: configuration"));
        }
        if self.config.system_mem || self.config.helper_sysreg {
            return Err(refuse(entry_pc, "region: system mode"));
        }
        // The same per-cache binding a block compile does, before anything is looked up.
        self.decode_cache.bind(cache);
        self.bind_cache_meta(cache);
        self.pool.bind(cache);
        let shared_home = self.shared_home_for_compile(cache);
        self.chains.bind(cache);
        if self.indirect_dispatch() && self.runner.dispatch.bind(cache) {
            self.note_dropped();
        }
        // A libc routine with a native implementation stays its own block: a region (or an
        // inlined call) would run its guest code instead ([`T1Config::thunks`]).
        if plan.blocks.iter().any(|block| {
            block
                .insts
                .first()
                .is_some_and(|inst| self.is_thunk_entry(mem, inst.addr))
        }) {
            return Err(refuse(entry_pc, "region: native libc routine"));
        }
        // The plan was made from a decode that may be stale: translate only words that are
        // still what guest memory holds.
        let mut insts: Vec<Inst> = Vec::with_capacity(plan.insn_count());
        for block in &plan.blocks {
            for inst in &block.insts {
                let word = mem.fetch(inst.addr).map_err(|error| T1Error::Fetch {
                    pc: inst.addr,
                    error,
                })?;
                // The emitter translates its own decode of the word. A planner may have
                // normalised a hint to `Nop`; anything else has to agree.
                let actual = decode(word, inst.addr, &persona);
                if word != inst.word || (actual != *inst && inst.op != Op::Nop) {
                    return Err(refuse(inst.addr, "region: guest code changed"));
                }
                if actual != *inst && !region_plain(&actual.op) {
                    return Err(refuse(inst.addr, "region: plan op differs from the decode"));
                }
                insts.push(actual);
            }
        }
        // Flag needs: the region is entered like the T1 block at its entry, and every exit
        // (and the back edge, which targets the entry) asks the same analysis a block does.
        let analysis_on =
            self.config.flags_policy == FlagsPolicy::Strict && self.config.flag_liveness;
        let own_need = if analysis_on {
            self.flags
                .live_need(&mut self.decode_cache, mem, entry_pc, &persona)
        } else {
            FlagNeed::boundary()
        };
        let mut successor_reads: Vec<(u64, FlagNeed)> = Vec::new();
        if analysis_on {
            successor_reads.push((entry_pc, own_need));
            let callees = plan.blocks.iter().filter_map(|block| {
                match block.insts[block.insts.len() - 1].op {
                    Op::BranchLink { target } => Some(target),
                    _ => None,
                }
            });
            let sides: Vec<u64> = plan
                .side_exits()
                .into_iter()
                .map(|(_, _, target, _)| target)
                .collect();
            let callees: Vec<u64> = callees.collect();
            for &target in sides.iter().chain(callees.iter()) {
                if successor_reads.iter().any(|&(pc, _)| pc == target) {
                    continue;
                }
                // AAPCS64 (`T1Config::abi_call_flags`): a callee entered only by a call
                // carries no flags in.
                let need = if self.flags.abi_calls()
                    && callees.contains(&target)
                    && !sides.contains(&target)
                    && target != entry_pc
                {
                    FlagNeed::NEVER
                } else {
                    self.flags
                        .live_need(&mut self.decode_cache, mem, target, &persona)
                };
                successor_reads.push((target, need));
            }
        }
        let homes = self.static_homes();
        let homed = plan.region_homed(&homes);
        let mut map = RegionMap {
            homes: Vec::new(),
            released: plan.released(&homes),
        };
        for guest in 0..32u8 {
            if homed & (1 << guest) != 0
                && let crate::region::RegLoc::Host(host) = plan.regs[guest as usize]
            {
                map.homes.push((guest, host));
            }
        }
        let guest_words = hash_insts(&insts);
        // A call-inlining region of [T1::compile] stands for the whole calling block
        // ([T1::compile_inlined_call]); a planner's region reports its head block.
        let guest_bytes = inline_span.unwrap_or(4 * plan.blocks[0].insts.len() as u64);
        let count = plan.blocks.len();
        let mut cfg = RegionCfg {
            starts: Vec::with_capacity(count),
            pcs: plan.blocks.iter().map(|block| block.pc).collect(),
            succs: Vec::with_capacity(count),
            is_label: alloc::vec![false; count],
            falls: alloc::vec![false; count],
            labels: alloc::vec![None; count],
            flag_live: alloc::vec![false; count],
            ends: alloc::vec![RegionEnd::Plain; count],
            total: insts.len(),
            dirty_at: Vec::with_capacity(insts.len()),
            want: Vec::new(),
            call_link: alloc::vec![None; count],
        };
        {
            let succs = crate::region::plan_succs(plan)
                .ok_or_else(|| refuse(entry_pc, "region: malformed edges"))?;
            let facts = crate::region::sync_facts(plan, &succs);
            for (index, block) in plan.blocks.iter().enumerate() {
                let mut dirty = facts.dirty_in[index];
                for inst in &block.insts {
                    cfg.dirty_at.push(dirty & homed);
                    dirty |= guest_effects(&inst.op).1;
                }
            }
            cfg.want = facts.want_in.iter().map(|&want| want & homed).collect();
        }
        // Callees a paired call in the region names, with their published entries.
        let mut calls: Vec<(u64, u32)> = Vec::new();
        let mut start = 0;
        for (index, block) in plan.blocks.iter().enumerate() {
            use crate::region::{BlockEnd, Edge};
            cfg.starts.push(start);
            start += block.insts.len();
            use crate::region::LeaveKind;
            let last = block.insts[block.insts.len() - 1];
            let edges = match block.end {
                BlockEnd::Fall(edge) | BlockEnd::Jump(edge) => [Some(edge), None],
                BlockEnd::Cond { taken, fallthrough } => [Some(taken), Some(fallthrough)],
                BlockEnd::Leave { .. } => {
                    if self.config.caller_flags || self.config.call_site_flags {
                        return Err(refuse(block.pc, "region: caller-flag schemes"));
                    }
                    let kind = plan.leave_kind(index);
                    // A paired call embeds the callee's entry, which must exist (and must
                    // not be the block this region is about to replace).
                    let callee = match last.op {
                        Op::BranchLink { target }
                            if self.call_pairing()
                                && target != entry_pc
                                && target != last.addr.wrapping_add(4) =>
                        {
                            self.chains.entry(target).map(|entry| (target, entry))
                        }
                        _ => None,
                    };
                    match kind {
                        None => {
                            cfg.ends[index] = RegionEnd::Leave;
                            calls.extend(callee);
                            [None, None]
                        }
                        Some(LeaveKind::Call { next }) => {
                            // A call of the region's own entry (recursion) is a host call
                            // of this block's body entry: nothing to embed.
                            let own = matches!(last.op, Op::BranchLink { target }
                                if target == entry_pc && self.call_pairing());
                            match callee {
                                Some(callee) => calls.push(callee),
                                None if own => {}
                                None => {
                                    return Err(refuse(last.addr, "region: callee not translated"));
                                }
                            }
                            cfg.ends[index] = RegionEnd::Call;
                            [Some(next), None]
                        }
                        Some(LeaveKind::Inline { callee }) => {
                            if inline_span.is_some() {
                                // The callee's own block is what the dispatcher watches for
                                // the inlined words: embed it, so dropping it drops this.
                                let Op::BranchLink { target } = last.op else {
                                    return Err(refuse(last.addr, "region: inline without a BL"));
                                };
                                let entry = self.chains.entry(target).ok_or_else(|| {
                                    refuse(last.addr, "region: inlined callee not translated")
                                })?;
                                if !calls.iter().any(|&(pc, _)| pc == target) {
                                    calls.push((target, entry));
                                }
                            }
                            cfg.ends[index] = RegionEnd::Inline;
                            [Some(Edge::Block(callee)), None]
                        }
                        Some(LeaveKind::Guard { next }) => {
                            let expect = match next {
                                Edge::Block(to) => plan.blocks[to as usize].pc,
                                Edge::Exit { target, .. } => target,
                            };
                            cfg.ends[index] = RegionEnd::Guard(expect);
                            [Some(next), None]
                        }
                    }
                }
            };
            let mut succs = [None; 2];
            for (slot, edge) in edges.into_iter().enumerate() {
                succs[slot] = match edge {
                    Some(Edge::Block(to)) => {
                        let to = to as usize;
                        if to == index + 1 {
                            cfg.falls[index] = true;
                        } else if to != 0 {
                            cfg.is_label[to] = true;
                        }
                        Some(plan.blocks[to].pc)
                    }
                    Some(Edge::Exit { target, .. }) => Some(target),
                    None => None,
                };
            }
            cfg.succs.push(succs);
        }
        // A block the previous one does not run into is only reachable by a jump.
        for index in 1..count {
            if !cfg.falls[index - 1] {
                cfg.is_label[index] = true;
            }
        }
        // Inlined calls: which blocks are callee code, and which returns are proven.
        {
            use crate::region::{BlockEnd, Edge, LeaveKind};
            let succs = crate::region::plan_succs(plan)
                .ok_or_else(|| refuse(entry_pc, "region: malformed edges"))?;
            // Forward constant propagation of x30 over the region: `None` is not reached yet,
            // `Some(None)` unknown, `Some(Some(link))` the link of a `BL` on every path.
            let mut lr_in: Vec<Option<Option<u64>>> = alloc::vec![None; count];
            let mut lr_out: Vec<Option<Option<u64>>> = alloc::vec![None; count];
            lr_in[0] = Some(None);
            loop {
                let mut changed = false;
                for (index, block) in plan.blocks.iter().enumerate() {
                    let Some(mut value) = lr_in[index] else {
                        continue;
                    };
                    for inst in &block.insts {
                        if let Op::BranchLink { .. } = inst.op {
                            value = Some(inst.addr.wrapping_add(4));
                        } else if guest_effects(&inst.op).1 & (1 << LR) != 0 {
                            value = None;
                        }
                    }
                    // A real call returns with whatever the callee left in x30.
                    if cfg.ends[index] == RegionEnd::Call {
                        value = None;
                    }
                    lr_out[index] = Some(value);
                    for &(to, _) in &succs[index] {
                        let joined = match lr_in[to] {
                            None => Some(value),
                            Some(old) if old == value => Some(old),
                            Some(_) => Some(None),
                        };
                        if joined != lr_in[to] {
                            lr_in[to] = joined;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            for (index, block) in plan.blocks.iter().enumerate() {
                let last = block.insts[block.insts.len() - 1];
                if let RegionEnd::Guard(expect) = cfg.ends[index]
                    && matches!(last.op, Op::Ret { rn } if rn == LR)
                    && lr_out[index] == Some(Some(expect))
                {
                    cfg.ends[index] = RegionEnd::Return(expect);
                }
            }
            // Callee blocks: everything an inlined `BL` reaches up to the returns. Only a
            // region that runs under the static map hands control over like a T1 block.
            if map.homes.is_empty() && map.released == 0 && self.call_pairing() {
                for &(index, kind) in &plan.leaves {
                    let LeaveKind::Inline { callee } = kind else {
                        continue;
                    };
                    let block = &plan.blocks[index as usize];
                    let link = block.insts[block.insts.len() - 1].addr.wrapping_add(4);
                    let mut work = alloc::vec![callee as usize];
                    let mut seen = alloc::vec![false; count];
                    while let Some(at) = work.pop() {
                        if core::mem::replace(&mut seen[at], true) {
                            continue;
                        }
                        cfg.call_link[at] = Some(link);
                        if matches!(plan.blocks[at].end, BlockEnd::Leave { .. }) {
                            continue;
                        }
                        work.extend(succs[at].iter().map(|&(to, _)| to));
                    }
                }
                for (index, block) in plan.blocks.iter().enumerate() {
                    if cfg.call_link[index].is_none() {
                        continue;
                    }
                    if let BlockEnd::Cond { taken, fallthrough } = block.end {
                        for edge in [taken, fallthrough] {
                            if let Edge::Exit { target, .. } = edge
                                && target != entry_pc
                                && !calls.iter().any(|&(pc, _)| pc == target)
                                && let Some(entry) = self.chains.entry(target)
                            {
                                calls.push((target, entry));
                            }
                        }
                    }
                }
            }
        }
        let profile_exits = if self.profiling {
            successor_reads
                .iter()
                .map(|&(pc, need)| FlagExit {
                    guest_pc: pc,
                    mask: need.mask().bits(),
                    caller_live: need.caller_conditional(),
                    dynamic: need.has_dynamic(),
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut compiler = Compiler::new(
            &self.config,
            InstList::Owned(insts),
            own_need,
            successor_reads,
            None,
            None,
            self.profiling,
            self.home_sequences.as_ref(),
            shared_home,
            self.pool_view(shared_home),
        );
        compiler.region = Some(map);
        compiler.region_mode = true;
        compiler.cfg = Some(cfg);
        compiler.region_calls = calls.clone();
        compiler.call_polls = self.call_polls(calls.iter().map(|&(pc, _)| pc));
        let compiled = compiler.compile(entry_pc)?;
        let ranges = plan.guest_ranges();
        let (block, host_bytes, unlinked) = self.publish_compiled(
            cache,
            compiled,
            shared_home,
            Published {
                entry_pc,
                guest_bytes,
                guest_words,
                kind: BlockKind::Branch,
                call_target: None,
                own_need,
                profile_exits,
                region: Some(ranges.clone()),
                region_calls: calls.iter().map(|&(callee, _)| callee).collect(),
                slot_reserved: false,
            },
        )?;
        Ok(crate::region::CompiledRegion {
            block,
            ranges,
            host_bytes,
            unlinked,
        })
    }

    /// Place a compiled block in the cache and publish it: chain map, shadow-dispatch table,
    /// cache metadata, statistics and profile. Returns the handle, the host code length and,
    /// for a region, the guest PCs of the blocks it unlinked (see [T1::compile_region]).
    fn publish_compiled(
        &mut self,
        cache: &mut Cache,
        compiled: CompiledBlock,
        shared_home: Option<SharedHome>,
        published: Published,
    ) -> Result<(TranslatedBlock, u32, Vec<u64>), T1Error> {
        let Published {
            entry_pc,
            guest_bytes,
            guest_words,
            kind,
            call_target,
            own_need,
            profile_exits,
            region,
            region_calls,
            slot_reserved,
        } = published;
        let CompiledBlock {
            code,
            sites,
            cost,
            bytes: block_bytes,
            body_offset,
            spans,
            external_jumps,
            pool_pending,
            profile_region,
            fault_sites,
            inner_loop,
        } = compiled;
        // Record the persistent-cache metadata before allocating: a site offset that does not
        // fit the image format is a translation bug, and no code should be published for it.
        let mut patches = Vec::with_capacity(sites.len());
        for site in &sites {
            let Some(patch) = ChainPatch::from_site(*site) else {
                return Err(T1Error::CacheImage("chain site offset out of range"));
            };
            patches.push(patch);
        }
        let guest_bytes_u32 =
            u32::try_from(guest_bytes).map_err(|_| T1Error::CacheImage("guest block too large"))?;
        self.stats.materialisations += cost.materialisations;
        self.stats.restores += cost.restores;
        self.stats.direct_entries += cost.direct_entries;
        self.stats.direct_conditions += cost.direct_conditions;
        self.stats.caller_flags_sites += cost.caller_flags_sites;
        self.stats.call_site_flags_sites += cost.call_site_flags_sites;
        self.stats.call_site_flags_live += cost.call_site_flags_live;
        self.stats.call_site_flags_inherit += cost.call_site_flags_inherit;
        self.stats.call_site_flags_dead += cost.call_site_flags_dead;
        self.stats.ctx_gate_sites += cost.ctx_gate_sites;
        self.stats.call_sites += cost.call_sites;
        self.stats.call_returns += cost.call_returns;
        self.stats.indirect_sites += cost.indirect_sites;
        self.stats.poll_sites += cost.poll_sites;
        self.stats.value_promotions += cost.value_promotions;
        self.stats.value_flushes += cost.value_flushes;
        self.stats.loop_blocks += cost.loop_blocks;
        self.stats.loop_regs += cost.loop_regs;
        self.stats.side_exits += cost.side_exits;
        self.stats.skips += cost.skips;
        self.stats.hops += cost.hops;
        self.stats.ccmp_fused += cost.ccmp_fused;
        self.stats.fault_sites += cost.fault_sites;
        self.stats.helper_sites += cost.helper_sites;
        self.stats.helper_memory_sites += cost.helper_memory_sites;
        self.stats.native_sve_sites += cost.native_sve_sites;
        self.stats.native_sve_fallbacks += cost.native_sve_fallbacks;
        self.stats.native_neon_sites += cost.native_neon_sites;
        self.stats.neon_loop_resident += cost.neon_loop_resident;
        self.stats.native_neon_fallbacks += cost.native_neon_fallbacks;
        self.stats.flag_saves_lahf += cost.flag_saves_lahf;
        self.stats.flag_saves_stack += cost.flag_saves_stack;
        self.stats.flag_saves_remat += cost.flag_saves_remat;
        self.stats.partial_packs += cost.partial_packs;
        self.stats.prologue_bytes += cost.prologue_bytes;
        self.stats.exit_bytes += cost.exit_bytes;
        self.stats.flag_bytes += cost.flag_bytes;
        self.stats.stub_bytes += cost.stub_bytes;
        self.stats.pool_sites += cost.pool_sites;
        self.stats.pool_reuses += cost.pool_reuses;
        self.stats.align_bytes += cost.align_bytes;
        self.stats.epilogue_bytes += cost.epilogue_bytes;
        for (index, count) in cost.pack_masks.iter().enumerate() {
            self.stats.pack_masks[index] += count;
        }
        // The block compiled, so the sequences it calls and jumps to must exist before it is
        // visible. Installing them here keeps "a refused block allocates nothing" true while the
        // emitted displacements already named the offset-zero addresses.
        self.ensure_shared_home(cache)?;
        if shared_home.is_some() && self.shared_home.is_none() {
            return Err(T1Error::CacheImage(
                "shared home sequences disappeared between emission and installation",
            ));
        }
        self.stats.blocks += 1;
        for site in &sites {
            if self.chains.entry(site.target_pc).is_some() {
                self.stats.chain_sites_known += 1;
            }
        }
        let mut bytes = code.into_bytes();
        self.stats.code_bytes += bytes.len() as u64;
        // The pool owns the tail of the cache: a block may grow up to its floor, never past it.
        // The check runs against the floor the pending entries will leave, and only when the
        // pool can take entries at all, so the kill-switch path keeps the allocator's own
        // capacity bound byte for byte. A block that does not fit fails before any entry is
        // written.
        let pending_bytes: usize = pool_pending.iter().map(|&pc| entry_len(pc)).sum();
        if self.stub_pool_enabled() && self.pool.is_bound() && pending_bytes > 0 {
            let floor = self.pool.floor().saturating_sub(pending_bytes);
            let start = align_up(cache.used(), BLOCK_ALIGN);
            if start + bytes.len() + crate::pool::GUARD > floor {
                return Err(T1Error::Cache(rox_cache::CacheError::OutOfSpace {
                    requested: bytes.len(),
                    available: floor.saturating_sub(start + crate::pool::GUARD),
                }));
            }
        }
        // The cold-stub pool entries this block's exits named. They are cache allocations of
        // their own (outside the block), so the emitted displacements into them are only known
        // once they are placed.
        let pool_entries = if pool_pending.is_empty() {
            Vec::new()
        } else {
            let stubs = self
                .shared_home
                .and_then(|home| home.stubs)
                .ok_or(T1Error::CacheImage(
                    "cold-stub pool disappeared between emission and installation",
                ))?;
            self.install_pool_entries(cache, stubs.nextpc, &pool_pending)?
        };
        let offset = cache.alloc(bytes.len(), 16)?;
        // The shared home sequences and the pool entries live outside the block, so their
        // displacements are only known now. Everything else was resolved by the assembler; the
        // bytes recorded in a persistent image are these patched ones, which stay valid because
        // a replay puts the block and the shared sequences at the same cache offsets.
        if !external_jumps.is_empty() {
            let block = u64::from(cache.code_addr(offset)?);
            for jump in &external_jumps {
                let target = match jump.target {
                    ExternalTarget::Addr(address) => address,
                    ExternalTarget::Pool(index) => pool_entries[index as usize],
                };
                let next = block + jump.at as u64 + 5;
                let displacement = i64::from(target) - next as i64;
                let displacement = i32::try_from(displacement)
                    .map_err(|_| T1Error::CacheImage("shared home jump out of range"))?;
                bytes[jump.at + 1..jump.at + 5].copy_from_slice(&displacement.to_le_bytes());
            }
        }
        cache.write(offset, &bytes)?;
        if let Some((at, len)) = profile_region {
            let profile = &mut self.entry_profile;
            if profile.shared {
                if !slot_reserved {
                    profile.take_shared_slot(entry_pc);
                }
                profile.regions.push((offset, at, len));
            } else {
                profile.pcs.push(entry_pc);
                profile.regions.push((offset, at, len));
            }
        }
        let entry = cache.code_addr(offset)?;
        // Every inter-block edge (chain, paired call, shadow-map probe) enters the body, never
        // the root prologue: the homes are already live inside an invocation and only the root
        // may push the host registers.
        let body_entry = cache.code_addr(offset + body_offset)?;
        // A region replaces the T1 block at its entry: unlink that block (and whatever embeds
        // its entry address) only now, when nothing can fail any more.
        let unlinked = match &region {
            Some(_) => self.unlink_for_region(cache, entry_pc)?,
            None => Vec::new(),
        };
        // Whatever is published here, it is not (yet) a call-inlining region.
        self.inline_regions.remove(&entry_pc);
        match region {
            Some(ranges) => {
                self.inner_loops.remove(&entry_pc);
                self.regions.insert(entry_pc, ranges);
                self.region_calls.insert(entry_pc, region_calls);
                self.stats.regions += 1;
            }
            None => {
                self.regions.remove(&entry_pc);
                if inner_loop {
                    self.inner_loops.insert(entry_pc);
                } else {
                    self.inner_loops.remove(&entry_pc);
                }
            }
        }
        if self.config.chain {
            // Publish only after the bytes are in place: a patched jump must never land in a
            // half-written block.
            let poll = self.poll_entry_addr(cache, offset, body_offset)?;
            self.chains.publish(
                cache, offset, entry_pc, body_entry, poll, &sites, &self.pool,
            )?;
        }
        if self.indirect_dispatch() {
            // The probe can only reach a block that is fully written, so publish after the
            // cache write for the same reason chaining does.
            self.runner.dispatch.publish(cache, entry_pc, body_entry);
        }
        // Only now, with the bytes written and every map updated, make the block visible to
        // [T1::cache_image]. The registry holds no host address, only cache-relative offsets,
        // so it stays valid for exactly as long as the cache binding does.
        self.fresh.push(entry_pc);
        let cache_addr32 = cache.code_addr(0)?;
        self.cache_meta_span = self.cache_meta_span.max(guest_bytes_u32);
        if let Some((callee, _)) = call_target {
            self.callers.insert((callee, entry_pc));
        }
        let replaced = self.cache_meta.remove(&entry_pc);
        self.bury(replaced);
        self.cache_meta.insert(
            entry_pc,
            CachedBlockMeta {
                offset: offset as u32,
                code_len: bytes.len() as u32,
                body_offset: body_offset as u32,
                guest_bytes: guest_bytes_u32,
                kind,
                guest_words,
                // The paired call (if any) embeds this callee's entry, so a persistent image
                // must know which guest PC the immediate names.
                call_target: call_target.map(|(callee, _)| callee),
                sites: patches,
                from_image: false,
                fault_sites: fault_sites
                    .iter()
                    .map(|&(site, resume, pc)| {
                        let resume = match resume {
                            FaultResume::Block(rel) => offset as u32 + rel,
                            // The shared sequences are named by their low 32 address bits, like
                            // every external jump; the table wants a cache offset.
                            FaultResume::Cache(addr) => addr.wrapping_sub(cache_addr32),
                        };
                        (site, resume, pc)
                    })
                    .collect(),
                profile_region: profile_region.map(|(at, len)| (at as u32, len)),
            },
        );
        if self.profiling {
            self.profile.push(BlockProfile {
                guest_pc: entry_pc,
                entry: u64::from(entry) as u32,
                body_offset: body_offset as u32,
                host_bytes: bytes.len() as u32,
                prologue_bytes: block_bytes.prologue,
                exit_bytes: block_bytes.exit,
                flag_bytes: block_bytes.flag,
                stub_bytes: block_bytes.stub,
                align_bytes: block_bytes.align,
                epilogue_bytes: block_bytes.epilogue,
                insts: spans,
                need_in: own_need.mask().bits(),
                exits: profile_exits,
            });
        }
        Ok((
            TranslatedBlock {
                entry: u64::from(entry) as usize as *const u8,
                guest_pc: entry_pc,
                guest_bytes,
                kind,
            },
            bytes.len() as u32,
            unlinked,
        ))
    }

    /// Unlink the T1 block at `entry_pc` so a region can take its place, together with every
    /// block that embeds its entry address in a paired call (transitively). Guest code did not
    /// change, so the decode cache and the flag summaries stay.
    fn unlink_for_region(&mut self, cache: &Cache, entry_pc: u64) -> Result<Vec<u64>, T1Error> {
        if !self.cache_meta.contains_key(&entry_pc) {
            return Ok(Vec::new());
        }
        self.job_gen += 1;
        let mut victims = alloc::vec![entry_pc];
        let mut next = 0;
        while next < victims.len() {
            let callee = victims[next];
            next += 1;
            let callers: Vec<u64> = self
                .callers
                .range((callee, 0)..=(callee, u64::MAX))
                .map(|&(_, caller)| caller)
                .filter(|caller| {
                    self.cache_meta
                        .get(caller)
                        .is_some_and(|meta| meta.call_target == Some(callee))
                })
                .chain(self.regions.keys().copied().filter(|pc| {
                    self.cache_meta.contains_key(pc)
                        && self.region_embeds(*pc, |embedded| embedded == callee)
                }))
                .collect();
            for pc in callers {
                if !victims.contains(&pc) {
                    victims.push(pc);
                }
            }
        }
        for pc in &victims {
            let meta = self.cache_meta.remove(pc);
            self.bury(meta);
            self.regions.remove(pc);
            if self.config.chain {
                self.chains.remove(cache, *pc, &self.pool)?;
            }
            if self.indirect_dispatch() {
                self.runner.dispatch.remove(*pc);
                self.note_dropped_pc(*pc);
            }
        }
        Ok(victims)
    }

    /// Call a translated block.
    ///
    /// This is the safe wrapper around the generated code: it installs the [\`crate::abi\`]
    /// calling convention (the state pointer arrives in RDI, a fresh call frame in RSI, the
    /// host stack is a normal Rust stack), maps the exit code in RAX back to a [\`BlockExit\`],
    /// and hands back the PC the block left in \`CpuState::pc\`. The frame is per invocation, so
    /// a paired call can never outlive the Rust call that started it.
    ///
    /// Guest accesses inside the block are not checked (see the crate docs on guest memory): a
    /// faulting guest access is a host fault, which is out of scope for this slice.
    pub fn run_block(
        &self,
        block: &TranslatedBlock,
        state: &mut CpuState,
    ) -> Result<BlockExit, T1Error> {
        self.run_block_with(&self.runner, block, state)
    }

    /// [T1::run_block] on another thread's `runner` ([T1::new_runner]), which it synchronises
    /// first ([T1::sync_runner]).
    pub fn run_block_on(
        &self,
        runner: &mut T1Runner,
        block: &TranslatedBlock,
        state: &mut CpuState,
    ) -> Result<BlockExit, T1Error> {
        self.sync_runner(runner);
        self.run_block_with(runner, block, state)
    }

    fn run_block_with(
        &self,
        runner: &T1Runner,
        block: &TranslatedBlock,
        state: &mut CpuState,
    ) -> Result<BlockExit, T1Error> {
        if block.entry.is_null() {
            return Err(T1Error::InvalidBlock);
        }
        // SAFETY: \`entry\` comes from \`T1::compile\`, which writes a complete block into the
        // executable view of a rox_cache::Cache owned by the caller. The block implements the
        // ABI documented in \`crate::abi\`: it takes *mut CpuState in RDI, clobbers only the
        // caller-saved scratch registers, keeps a balanced host stack, writes \`CpuState::pc\`
        // on every path out, and returns one of the EXIT_* codes in RAX. \`state\` is a valid,
        // exclusively borrowed \`CpuState\` that outlives the call.
        let function: extern "sysv64" fn(*mut CpuState, *mut CallFrame) -> u64 =
            unsafe { core::mem::transmute(block.entry) };
        let mut frame = CallFrame::new(runner.dispatch.base(), self.flags.caller_live());
        frame.profile = self.entry_profile.base();
        frame.profile_budget = frame.profile;
        // A block compiled with `helper_calls` may contain the single-instruction template.
        // This entry point has no guest memory object, so register-only helpers run normally and
        // a helper that needs memory reports `HelperFault` instead of dereferencing null.
        let mut context = crate::helper::HelperContext::without_memory(helper_persona());
        frame.set_helper(&mut context as *mut crate::helper::HelperContext);
        let code = self.call_block_tracked(runner, function, state, &mut frame);
        runner.dispatch.record(frame.hits(), frame.misses());
        let pc = state.pc;
        // A helper call that trapped left a cold exit at the instruction's PC; report it instead
        // of letting the dispatcher re-enter the same block forever.
        if let Some((pc, trap)) = frame.helper_failure() {
            return Err(T1Error::HelperFault { pc, trap });
        }
        match code {
            EXIT_NEXT_PC => Ok(BlockExit::NextPc(pc)),
            EXIT_SYSCALL => Ok(BlockExit::Syscall { pc }),
            EXIT_STOP => Ok(BlockExit::Stop { pc }),
            other => Err(T1Error::BadExitCode(other)),
        }
    }

    /// Run a translated block with the guest memory object its helper calls need.
    ///
    /// This is [`T1::run_block`] plus the [`crate::helper`] context: a block that contains an
    /// SVE load, store, gather or prefetch template ([`T1Config::helper_memory`]) executes that
    /// instruction through the reference interpreter with `mem`, exactly as T0 would. The
    /// context lives on this stack frame and is reached through the call frame, so nothing is
    /// global and two vCPUs on two host threads never share one.
    ///
    /// `mem` must be the same address space the block was translated against; the helper only
    /// sees the object for the duration of this call, and the block itself never stores a
    /// pointer to it.
    pub fn run_block_with_mem<M: Memory>(
        &self,
        block: &TranslatedBlock,
        state: &mut CpuState,
        mem: &mut M,
    ) -> Result<BlockExit, T1Error> {
        self.run_block_limited(block, state, mem, u64::MAX)
    }

    /// [T1::run_block_with_mem] with a retired-instruction budget for the whole chain.
    ///
    /// Only a translator built with [`T1Config::count_retired`] maintains the counter: its body
    /// entries stop the chain, at the next block's own PC (a plain `NextPc` exit), once the
    /// budget would be exceeded. A user-mode dispatcher with several guest threads uses it as
    /// its preemption point, so a chained spin-wait still returns and lets the thread it waits
    /// for run, without giving up chaining. Other translators ignore the budget.
    /// Whether the last [T1::run_block_limited] stopped because the guest executed `YIELD` (the
    /// dispatcher then offers the CPU to another guest thread). Only a translator built with
    /// [`T1Config::count_retired`] reports it.
    pub fn last_run_yielded(&self) -> bool {
        self.last_yielded.get()
    }

    pub fn run_block_limited<M: Memory>(
        &self,
        block: &TranslatedBlock,
        state: &mut CpuState,
        mem: &mut M,
        limit: u64,
    ) -> Result<BlockExit, T1Error> {
        self.run_block_limited_with(&self.runner, block, state, mem, limit)
    }

    /// [T1::run_block_limited] on another thread's `runner` ([T1::new_runner]), which it
    /// synchronises first ([T1::sync_runner]).
    pub fn run_block_limited_on<M: Memory>(
        &self,
        runner: &mut T1Runner,
        block: &TranslatedBlock,
        state: &mut CpuState,
        mem: &mut M,
        limit: u64,
    ) -> Result<BlockExit, T1Error> {
        self.sync_runner(runner);
        self.run_block_limited_with(runner, block, state, mem, limit)
    }

    fn run_block_limited_with<M: Memory>(
        &self,
        runner: &T1Runner,
        block: &TranslatedBlock,
        state: &mut CpuState,
        mem: &mut M,
        limit: u64,
    ) -> Result<BlockExit, T1Error> {
        if block.entry.is_null() {
            return Err(T1Error::InvalidBlock);
        }
        // SAFETY: as in `run_block`; the helper context below is a stack value that outlives the
        // call, and `mem` is exclusively borrowed for its duration.
        let function: extern "sysv64" fn(*mut CpuState, *mut CallFrame) -> u64 =
            unsafe { core::mem::transmute(block.entry) };
        let mut frame = CallFrame::new(runner.dispatch.base(), self.flags.caller_live());
        frame.limit = limit;
        frame.profile = self.entry_profile.base();
        frame.profile_budget = frame.profile;
        let mut context = crate::helper::HelperContext::new(mem, helper_persona());
        frame.set_helper(&mut context as *mut crate::helper::HelperContext);
        let code = self.call_block_tracked(runner, function, state, &mut frame);
        runner.dispatch.record(frame.hits(), frame.misses());
        // A `YIELD` sets the retired counter to exactly the limit; running out of budget stops
        // at least one instruction short of it.
        self.last_yielded
            .set(self.config.count_retired && limit != u64::MAX && frame.retired == limit);
        let pc = state.pc;
        if let Some((pc, trap)) = frame.helper_failure() {
            return Err(T1Error::HelperFault { pc, trap });
        }
        match code {
            EXIT_NEXT_PC => Ok(BlockExit::NextPc(pc)),
            EXIT_SYSCALL => Ok(BlockExit::Syscall { pc }),
            EXIT_STOP => Ok(BlockExit::Stop { pc }),
            other => Err(T1Error::BadExitCode(other)),
        }
    }

    /// Run a block (and, with chaining on, its whole chain) with the system hooks and the
    /// retired-instruction limit a full-system dispatcher needs.
    ///
    /// The block must have been compiled with [`T1Config::count_retired`]; the generated body
    /// entries maintain the frame counter and stop at `limit`. `hooks` carries the memory
    /// operation the native system load/store templates call and the system-register operation
    /// an `MRS`/`MSR` template calls; a block without those templates simply never uses them.
    ///
    /// The returned [`SystemRun::retired`] is exact: a completed chain counts every block, a
    /// helper fault counts the blocks before it plus the faulting block's prefix, and a
    /// terminating `SVC`/`HLT` counts everything before the instruction that did not run.
    pub fn run_block_system<M: Memory>(
        &self,
        block: &TranslatedBlock,
        state: &mut CpuState,
        mem: &mut M,
        hooks: SystemHooks,
        limit: u64,
    ) -> SystemRun {
        if block.entry.is_null() {
            return SystemRun {
                exit: Err(T1Error::InvalidBlock),
                retired: 0,
            };
        }
        // SAFETY: as in `run_block`; the context and frame are stack values that outlive the
        // call, and `mem` is exclusively borrowed for its duration.
        let mut frame = CallFrame::new(self.runner.dispatch.base(), self.flags.caller_live());
        self.run_block_system_with_frame(&mut frame, block, state, mem, hooks, limit)
    }

    /// [T1::run_block_system] with a caller-owned frame.
    ///
    /// A deterministic system dispatcher runs exactly one block per guest instruction, so
    /// rebuilding the whole [CallFrame] for every dispatch is pure overhead.
    /// The caller keeps one frame per vCPU and this entry point resets it in place, using the
    /// same ABI and the same stack layout as [T1::run_block_system].
    #[allow(clippy::too_many_arguments)]
    pub fn run_block_system_with_frame<M: Memory>(
        &self,
        frame: &mut CallFrame,
        block: &TranslatedBlock,
        state: &mut CpuState,
        mem: &mut M,
        hooks: SystemHooks,
        limit: u64,
    ) -> SystemRun {
        if block.entry.is_null() {
            return SystemRun {
                exit: Err(T1Error::InvalidBlock),
                retired: 0,
            };
        }
        // SAFETY: as in `run_block_system`; the context and frame are values that outlive the
        // call, and `mem` is exclusively borrowed for its duration.
        let function: extern "sysv64" fn(*mut CpuState, *mut CallFrame) -> u64 =
            unsafe { core::mem::transmute(block.entry) };
        // A single-step translator maintains no call frames, no dispatch probe and no retired
        // counter, so the frame only needs the helper fields and the return-context byte. Its
        // blocks are only ever entered at the root, and the retired count comes from the block
        // metadata below.
        let single_step = self.config.single_step && !self.config.count_retired;
        if single_step {
            frame.begin_single_step();
        } else {
            frame.begin(self.runner.dispatch.base(), self.flags.caller_live());
            frame.limit = limit;
            frame.profile = self.entry_profile.base();
            frame.profile_budget = frame.profile;
        }
        let mut context = crate::helper::HelperContext::new(mem, helper_persona());
        context.set_memory_op(hooks.memory_op);
        context.set_sysreg(hooks.sysreg, hooks.sysreg_ctx);
        context.set_exclusive(hooks.exclusive, hooks.exclusive_ctx);
        context.set_retired_slot(hooks.retired);
        frame.set_helper(&mut context as *mut crate::helper::HelperContext);
        let code = self.call_block_tracked(&self.runner, function, state, frame);
        if !single_step {
            self.runner.dispatch.record(frame.hits(), frame.misses());
        }
        let pc = state.pc;
        // A block's body entry records its block before executing it, so the current block is
        // known even after a chain. A block compiled without the counter (a caller mistake)
        // falls back to the translated-block metadata for the single-block case.
        let counts_in_frame = !single_step && frame.current_insns != 0;
        let cur_insns = if counts_in_frame {
            frame.current_insns
        } else {
            block.guest_bytes / 4
        };
        let cur_pc = if counts_in_frame {
            frame.current_pc
        } else {
            block.guest_pc
        };
        // A translator that does not maintain the frame counter ([T1Config::count_retired]
        // off) runs exactly one block per call, so the block's own metadata is the exact
        // answer. This is what a single-instruction dispatcher uses.
        let counting = self.config.count_retired;
        if let Some((fault_pc, trap)) = frame.helper_failure() {
            let prefix = fault_pc.saturating_sub(cur_pc) / 4;
            let prefix = prefix.min(cur_insns);
            let retired = if counting {
                frame
                    .retired
                    .saturating_sub(cur_insns)
                    .saturating_add(prefix)
            } else {
                prefix
            };
            return SystemRun {
                exit: Err(T1Error::HelperFault { pc: fault_pc, trap }),
                retired,
            };
        }
        let exit = match code {
            EXIT_NEXT_PC => Ok(BlockExit::NextPc(pc)),
            EXIT_SYSCALL => Ok(BlockExit::Syscall { pc }),
            EXIT_STOP => Ok(BlockExit::Stop { pc }),
            other => Err(T1Error::BadExitCode(other)),
        };
        let retired = if counting {
            match code {
                // A terminating SVC/HLT is in the block's count but never executed.
                EXIT_SYSCALL | EXIT_STOP => frame.retired.saturating_sub(1),
                _ => frame.retired,
            }
        } else {
            // A terminating SVC/HLT is in the block's instruction count but never executed.
            cur_insns.saturating_sub(u64::from(matches!(code, EXIT_SYSCALL | EXIT_STOP)))
        };
        SystemRun { exit, retired }
    }

    /// One registry entry in persistent form, its code read back from `cache`.
    fn export_block(
        &self,
        cache: &Cache,
        guest_pc: u64,
        meta: &CachedBlockMeta,
    ) -> Result<CachedBlock, T1Error> {
        if meta.code_len == 0
            || meta.code_len > MAX_BLOCK_CODE
            || meta.body_offset >= meta.code_len
            || meta.guest_bytes == 0
            || !meta.guest_bytes.is_multiple_of(4)
        {
            return Err(T1Error::CacheImage("block metadata out of range"));
        }
        let mut code = cache
            .bytes_rw(meta.offset as usize, meta.code_len as usize)
            .map_err(T1Error::Cache)?
            .to_vec();
        // A profile counter counts through the translating process's table: the copy
        // gets what [T1::end_entry_profile] writes, so it replays as an uncounted block.
        if let Some((at, len)) = meta.profile_region {
            let region = code
                .get_mut(at as usize..at as usize + usize::from(len))
                .ok_or(T1Error::CacheImage("profile region outside its block"))?;
            fill_nops(region);
        }
        Ok(CachedBlock {
            guest_pc,
            guest_bytes: meta.guest_bytes,
            offset: meta.offset,
            code_len: meta.code_len,
            body_offset: meta.body_offset,
            kind: meta.kind,
            guest_words: meta.guest_words,
            call_target: meta.call_target,
            sites: meta.sites.clone(),
            fault_sites: meta
                .fault_sites
                .iter()
                .map(|&(site, resume, guest_pc)| FaultSite {
                    site,
                    resume,
                    guest_pc,
                })
                .collect(),
            code,
        })
    }

    /// The call-inlining regions ([`T1Config::inline_calls`]) in persistent form, for the
    /// transparent code cache: each one's block, guest ranges and the callees whose entries
    /// its code embeds. [T1::cache_image] leaves every region out; these replay with
    /// [T1::publish_cached_region] once their callees replayed at their recorded offsets.
    pub fn cached_inline_regions(&self, cache: &Cache) -> Result<Vec<CachedRegion>, T1Error> {
        if self.cache_base != cache.rx_addr() && !self.cache_meta.is_empty() {
            return Err(T1Error::CacheImage("cache base changed since translation"));
        }
        let mut out = Vec::new();
        for &pc in &self.inline_regions {
            let (Some(meta), Some(ranges)) = (self.cache_meta.get(&pc), self.regions.get(&pc))
            else {
                continue;
            };
            if meta.call_target.is_some() || ranges.is_empty() {
                continue;
            }
            out.push(CachedRegion {
                block: self.export_block(cache, pc, meta)?,
                ranges: ranges.clone(),
                calls: self.region_calls.get(&pc).cloned().unwrap_or_default(),
            });
        }
        Ok(out)
    }

    /// Replay a call-inlining region exported by [T1::cached_inline_regions] at its recorded
    /// offset, like [T1::publish_cached_block], and register it as the region it was: its
    /// guest ranges (for invalidation) and the callees it embeds, every one of which must
    /// have been replayed from the image already. The caller checked the guest words of
    /// every range.
    pub fn publish_cached_region(
        &mut self,
        cache: &mut Cache,
        region: &CachedRegion,
    ) -> Result<TranslatedBlock, T1Error> {
        let pc = region.block.guest_pc;
        if region.ranges.is_empty()
            || region.block.call_target.is_some()
            || region.ranges.iter().any(|&(start, end)| start >= end)
        {
            return Err(T1Error::CacheImage("region metadata out of range"));
        }
        if self.regions.contains_key(&pc) {
            return Err(T1Error::CacheImage("duplicate guest PC"));
        }
        if !region.calls.iter().all(|&callee| self.is_replayed(callee)) {
            return Err(T1Error::CacheImage(
                "region callee is not published from the image",
            ));
        }
        let handle = self.publish_cached_block(cache, &region.block, true)?;
        self.inner_loops.remove(&pc);
        self.regions.insert(pc, region.ranges.clone());
        self.region_calls.insert(pc, region.calls.clone());
        self.inline_regions.insert(pc);
        Ok(handle)
    }

    /// Snapshot every translated block of this translator for a persistent cache.
    ///
    /// The image is self-contained: it owns copies of the generated bytes, the per-block
    /// guest metadata (including the guest word hash), the patchable chain sites and the
    /// populated shadow-dispatch slots. It records the cache's executable-view base and capacity,
    /// because the replayed blocks must land at exactly their original offsets and every relative
    /// edge (a chain `jmp`, a paired `call`, an indirect probe target) is a displacement between
    /// them. Blocks dropped by an invalidation are absent, so the offsets may have holes.
    ///
    /// `cache` must be the cache the blocks were compiled into (or one mapped at the same
    /// base); a registry bound to a different cache is reported as
    /// [T1Error::CacheImage] instead of exporting stale offsets.
    ///
    /// The image contains executable code. Treat it with the same trust as the guest binary;
    /// [T1::import_cache] validates structure, not intent.
    ///
    /// The copy is a stop-the-world snapshot: the caller must not be running or patching these
    /// blocks from another thread while it is in progress, or the bytes may be observed
    /// half-patched.
    pub fn cache_image(&self, cache: &Cache) -> Result<CacheImage, T1Error> {
        if self.cache_base != cache.rx_addr() && !self.cache_meta.is_empty() {
            return Err(T1Error::CacheImage("cache base changed since translation"));
        }
        // An import regenerates the shared sequences at offset zero, so every exported block
        // must lie past them. A cache that had foreign bytes at offset zero never installed
        // them and exported local prologues instead; that image can still be translated later.
        if let Some(blob) = self.shared_blob()
            && self
                .cache_meta
                .values()
                .any(|meta| (meta.offset as usize) < blob.bytes.len())
        {
            return Err(T1Error::CacheImage(
                "shared home sequences are outside the exported blocks",
            ));
        }
        let mut blocks = Vec::with_capacity(self.cache_meta.len());
        for (guest_pc, meta) in &self.cache_meta {
            // A region is not replayable (the image format has no guest range list or fault
            // sites), and neither is a block whose paired call embeds a region's entry.
            if self.regions.contains_key(guest_pc)
                || meta
                    .call_target
                    .is_some_and(|callee| self.regions.contains_key(&callee))
            {
                continue;
            }
            blocks.push(self.export_block(cache, *guest_pc, meta)?);
        }
        // The exported guest PCs, ascending (the registry's order), for the dispatch pass.
        let exported: Vec<u64> = blocks.iter().map(|block| block.guest_pc).collect();
        blocks.sort_by_key(|block| block.offset);
        // The replay in [T1::import_cache] assumes a strict, non-overlapping layout.
        for pair in blocks.windows(2) {
            if pair[0].end() > u64::from(pair[1].offset) {
                return Err(T1Error::CacheImage("block layout overlaps"));
            }
        }
        let mut dispatch = Vec::new();
        for (guest_pc, entry) in self.runner.dispatch.snapshot() {
            if exported.binary_search(&guest_pc).is_err() && !self.regions.is_empty() {
                continue;
            }
            let base = cache.rx_addr();
            let offset = entry
                .checked_sub(base)
                .filter(|offset| *offset <= u32::MAX as u64)
                .ok_or(T1Error::CacheImage("dispatch entry outside the cache"))?;
            let offset = offset as u32;
            let index =
                blocks.partition_point(|block| u64::from(block.offset) <= u64::from(offset));
            let Some(block) = index.checked_sub(1).map(|index| &blocks[index]) else {
                return Err(T1Error::CacheImage("dispatch entry outside every block"));
            };
            if !block.contains(u64::from(offset))
                || u64::from(offset) != u64::from(block.offset) + u64::from(block.body_offset)
            {
                return Err(T1Error::CacheImage("dispatch entry is not a body entry"));
            }
            dispatch.push(DispatchEntry { guest_pc, offset });
        }
        Ok(CacheImage {
            cache_base: cache.rx_addr(),
            cache_capacity: cache.capacity() as u64,
            blocks,
            dispatch,
        })
    }

    /// Rebuild a fresh translator and cache from a persistent-cache image.
    ///
    /// The cache must be empty and mapped at [`CacheImage::cache_base`] with
    /// [`CacheImage::cache_capacity`]; the blocks are replayed in ascending offset order, so
    /// each bump allocation reproduces its recorded offset and every relative edge in the
    /// copied bytes stays valid. The method then republishes each block in the chain map (so a
    /// later compile can chain into it, and a site that targeted a not-yet-translated PC is
    /// queued for its patch) and in the shadow-dispatch table, and returns the root
    /// [`TranslatedBlock`] handles a dispatcher seeds its block map with.
    ///
    /// Validation happens before the first allocation: base, capacity, an empty cache, an
    /// ascending aligned layout with optional holes, block metadata, chain sites and dispatch
    /// targets. A failure leaves nothing published; a failure after publication clears the chain
    /// and dispatch maps (the copied bytes stay in the cache, but nothing points at them), so the
    /// caller can fall back to compiling from scratch.
    ///
    /// The translator must not have translated anything yet, and its
    /// [`T1::config_fingerprint`] must match the one the image was produced under. The latter
    /// is checked by the owner of the file format (`rox-aot`), which records it in the header;
    /// this method enforces the structural half, including that a chained image carries exit
    /// sites and an indirect image carries a dispatch table.
    pub fn import_cache(
        &mut self,
        cache: &mut Cache,
        image: &CacheImage,
    ) -> Result<Vec<TranslatedBlock>, T1Error> {
        let result = self.import_cache_inner(cache, image);
        if result.is_err() {
            self.chains.reset();
            self.runner.dispatch.reset();
            self.note_dropped();
            self.cache_meta.clear();
            self.callers.clear();
            self.dead_faults.clear();
            self.regions.clear();
            self.cache_base = 0;
        }
        result
    }

    /// Reserve cache space so a later [T1::publish_cached_blocks] can replay a recorded layout.
    ///
    /// A persistent image whose blocks are only published once their guest image is mapped
    /// cannot allocate them at import time, but their recorded offsets must stay free: every
    /// relative edge (chain jmp, paired call, shadow-map probe target) was compiled against
    /// them. Reserving pads the bump pointer out to the end offset (exclusive), so the allocator
    /// never hands the region to a new translation and the later replay finds each block at its
    /// original offset. Reserving is idempotent; the end may not exceed the cache capacity. It
    /// binds the translator to the cache exactly like an import.
    pub fn reserve_cached_layout(&mut self, cache: &mut Cache, end: u64) -> Result<(), T1Error> {
        let capacity = cache.capacity() as u64;
        if end > capacity {
            return Err(T1Error::CacheImage("reserved layout is outside the cache"));
        }
        // The pool owns the tail, so a reserved layout may not claim it; entries placed for the
        // blocks already imported are above this bound by construction.
        if self.stub_pool_enabled() && self.pool.is_bound() && end > self.pool.floor() as u64 {
            return Err(T1Error::CacheImage(
                "reserved layout would overlap the cold-stub pool",
            ));
        }
        // The deferred blocks were trained with the shared sequences at offset zero, so write
        // them before reserving the rest: their exits jump there and the reserved end already
        // accounts for the space.
        if self.shared_blob().is_some() {
            self.shared_home = None;
            self.shared_base = None;
            self.ensure_shared_home(cache)?;
            if self.shared_home.is_none() {
                return Err(T1Error::CacheImage(
                    "shared home sequences could not be reserved",
                ));
            }
        }
        let before = cache.used() as u64;
        if before >= end {
            return Ok(());
        }
        let size = usize::try_from(end - before)
            .map_err(|_| T1Error::CacheImage("reserved layout is too large"))?;
        let offset = cache.alloc(size, 1)?;
        if offset as u64 != before {
            return Err(T1Error::CacheImage("reserved layout did not replay"));
        }
        self.cache_base = cache.rx_addr();
        self.image_reserved = self.image_reserved.max(end as u32);
        Ok(())
    }

    /// Replay blocks into a layout reserved by [T1::reserve_cached_layout].
    ///
    /// This is the incremental half of [T1::import_cache]: an image deliberately left out of the
    /// initial import (because its guest mapping did not exist yet) is written at its recorded
    /// offsets and published to the chain map and the shadow-dispatch table. The caller must have
    /// validated the identity of the image and the guest words of every block first; this method
    /// enforces only the structural contract:
    ///
    /// * the cache is the one the layout was reserved in, and every block lies inside the
    ///   reserved part;
    /// * no guest PC is published twice, and no block overlaps one published earlier;
    /// * a paired call target is either already published from an image or part of this batch,
    ///   because its entry address is embedded in the caller's bytes;
    /// * every dispatch entry names the body entry of a block in this batch.
    ///
    /// Blocks that fail the paired-call check are *not* published: they are returned in the
    /// report's dropped list so the caller can count them and translate their PCs on demand.
    /// Everything is validated before the first byte is written, so a rejected batch leaves the
    /// cache and the maps untouched.
    pub fn publish_cached_blocks(
        &mut self,
        cache: &mut Cache,
        blocks: &[CachedBlock],
        dispatch: &[DispatchEntry],
    ) -> Result<PublishReport, T1Error> {
        if blocks.is_empty() {
            return Ok(PublishReport::default());
        }
        if self.cache_base != cache.rx_addr() {
            return Err(T1Error::CacheImage("cache base mismatch"));
        }
        if !self.call_pairing() && blocks.iter().any(|block| block.call_target.is_some()) {
            return Err(T1Error::CacheImage(
                "paired calls in a non-pairing translator",
            ));
        }
        if !self.config.chain && blocks.iter().any(|block| !block.sites.is_empty()) {
            return Err(T1Error::CacheImage(
                "chain sites in a non-chaining translator",
            ));
        }
        let used = cache.used() as u64;
        let mut batch: Vec<u64> = Vec::with_capacity(blocks.len());
        for block in blocks {
            if block.code_len == 0
                || block.code_len > MAX_BLOCK_CODE
                || block.code.len() != block.code_len as usize
            {
                return Err(T1Error::CacheImage("block code length out of range"));
            }
            if block.guest_bytes == 0 || !block.guest_bytes.is_multiple_of(4) {
                return Err(T1Error::CacheImage("block guest size out of range"));
            }
            if !block.guest_pc.is_multiple_of(4) || block.body_offset >= block.code_len {
                return Err(T1Error::CacheImage("block metadata out of range"));
            }
            if !(block.offset as usize).is_multiple_of(BLOCK_ALIGN) {
                return Err(T1Error::CacheImage("block offset is not aligned"));
            }
            let end = u64::from(block.offset)
                .checked_add(u64::from(block.code_len))
                .ok_or(T1Error::CacheImage("block outside the cache"))?;
            if end > used || end > cache.capacity() as u64 {
                return Err(T1Error::CacheImage("block outside the reserved layout"));
            }
            if let Some(blob) = self.shared_blob()
                && (block.offset as usize) < blob.bytes.len()
            {
                return Err(T1Error::CacheImage(
                    "shared home sequences are outside the reserved layout",
                ));
            }
            if self.shared_blob().is_none()
                && block.body_offset as usize == shared_body_offset(&self.config)
            {
                return Err(T1Error::CacheImage(
                    "image needs shared home sequences that this translator does not have",
                ));
            }
            if self.cache_meta.contains_key(&block.guest_pc) {
                return Err(T1Error::CacheImage("duplicate guest PC"));
            }
            let overlaps = self.cache_meta.values().any(|meta| {
                let start = u64::from(meta.offset);
                start < end && u64::from(block.offset) < start + u64::from(meta.code_len)
            });
            if overlaps {
                return Err(T1Error::CacheImage("block overlaps a published block"));
            }
            batch.push(block.guest_pc);
        }
        batch.sort_unstable();
        if batch.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(T1Error::CacheImage("duplicate guest PC"));
        }
        for block in blocks {
            for site in &block.sites {
                let offset = site.site_offset() as usize;
                if !offset.is_multiple_of(4)
                    || offset + 4 > block.code_len as usize
                    || !site.target_pc.is_multiple_of(4)
                {
                    return Err(T1Error::CacheImage("chain site out of range"));
                }
            }
            check_fault_sites(block, cache.capacity())?;
        }
        // A paired call's immediate names the callee's cache entry, which is only right when the
        // callee was replayed at its recorded offset. Drop the caller instead of publishing a
        // call into a block that is absent or was translated at another offset.
        let dropped: Vec<u64> = blocks
            .iter()
            .filter(|block| {
                block.call_target.is_some_and(|target| {
                    batch.binary_search(&target).is_err()
                        && !self
                            .cache_meta
                            .get(&target)
                            .is_some_and(|meta| meta.from_image)
                })
            })
            .map(|block| block.guest_pc)
            .collect();
        let mut survivors: Vec<CachedBlock> = if dropped.is_empty() {
            blocks.to_vec()
        } else {
            blocks
                .iter()
                .filter(|block| dropped.binary_search(&block.guest_pc).is_err())
                .cloned()
                .collect()
        };
        let mut report = self.publish_survivors(cache, &mut survivors, dispatch)?;
        report.dropped = dropped;
        Ok(report)
    }

    /// Publish one block of a persistent image into a layout reserved by
    /// [T1::reserve_cached_layout]: the on-demand form of [T1::publish_cached_blocks], for a
    /// cache that replays a block when execution first reaches it.
    ///
    /// The structural contract is the batch form's, for one block: it lies inside the
    /// reserved layout and past the shared sequences, its guest PC is not published, it
    /// overlaps no block replayed earlier (looked up in an offset-ordered map, not by a scan
    /// of every block), and a paired callee was itself replayed from the image, at its
    /// recorded offset, and is still published. `dispatch` also enters the block in the
    /// shadow dispatch table. The caller has validated the block's image and guest words.
    /// A refusal leaves the cache and the maps untouched.
    ///
    /// Like a translation, this writes bytes no thread runs yet and patches aligned chain
    /// displacements, so other threads may be running generated code meanwhile.
    pub fn publish_cached_block(
        &mut self,
        cache: &mut Cache,
        block: &CachedBlock,
        dispatch: bool,
    ) -> Result<TranslatedBlock, T1Error> {
        if self.cache_base != cache.rx_addr() {
            return Err(T1Error::CacheImage("cache base mismatch"));
        }
        if block.call_target.is_some() && !self.call_pairing() {
            return Err(T1Error::CacheImage(
                "paired calls in a non-pairing translator",
            ));
        }
        if !block.sites.is_empty() && !self.config.chain {
            return Err(T1Error::CacheImage(
                "chain sites in a non-chaining translator",
            ));
        }
        if block.code_len == 0
            || block.code_len > MAX_BLOCK_CODE
            || block.code.len() != block.code_len as usize
        {
            return Err(T1Error::CacheImage("block code length out of range"));
        }
        if block.guest_bytes == 0
            || !block.guest_bytes.is_multiple_of(4)
            || !block.guest_pc.is_multiple_of(4)
            || block.body_offset >= block.code_len
        {
            return Err(T1Error::CacheImage("block metadata out of range"));
        }
        if !(block.offset as usize).is_multiple_of(BLOCK_ALIGN) {
            return Err(T1Error::CacheImage("block offset is not aligned"));
        }
        let end = u64::from(block.offset) + u64::from(block.code_len);
        if end > cache.used() as u64 || end > u64::from(self.image_reserved) {
            return Err(T1Error::CacheImage("block outside the reserved layout"));
        }
        match self.shared_blob() {
            Some(blob) if (block.offset as usize) < blob.bytes.len() => {
                return Err(T1Error::CacheImage(
                    "shared home sequences are outside the reserved layout",
                ));
            }
            None if block.body_offset as usize == shared_body_offset(&self.config) => {
                return Err(T1Error::CacheImage(
                    "image needs shared home sequences that this translator does not have",
                ));
            }
            _ => {}
        }
        if self.cache_meta.contains_key(&block.guest_pc) {
            return Err(T1Error::CacheImage("duplicate guest PC"));
        }
        let before = self.image_layout.range(..=block.offset).next_back();
        let after = self.image_layout.range(block.offset..).next();
        if before.is_some_and(|(_, &before_end)| u64::from(before_end) > u64::from(block.offset))
            || after.is_some_and(|(&start, _)| u64::from(start) < end)
        {
            return Err(T1Error::CacheImage("block overlaps a published block"));
        }
        if let Some(target) = block.call_target
            && !self
                .cache_meta
                .get(&target)
                .is_some_and(|meta| meta.from_image)
        {
            return Err(T1Error::CacheImage(
                "paired call target is not published from the image",
            ));
        }
        for site in &block.sites {
            let offset = site.site_offset() as usize;
            if !offset.is_multiple_of(4)
                || offset + 4 > block.code_len as usize
                || !site.target_pc.is_multiple_of(4)
            {
                return Err(T1Error::CacheImage("chain site out of range"));
            }
        }
        check_fault_sites(block, cache.capacity())?;
        let entry = DispatchEntry {
            guest_pc: block.guest_pc,
            offset: block.offset + block.body_offset,
        };
        let mut batch = alloc::vec![block.clone()];
        let report = self.publish_survivors(
            cache,
            &mut batch,
            if dispatch && self.indirect_dispatch() {
                core::slice::from_ref(&entry)
            } else {
                &[]
            },
        )?;
        self.image_layout.insert(block.offset, end as u32);
        report
            .handles
            .first()
            .copied()
            .ok_or(T1Error::CacheImage("block was not published"))
    }

    /// The write-and-publish half of [T1::publish_cached_blocks], after its validation.
    fn publish_survivors(
        &mut self,
        cache: &mut Cache,
        blocks: &mut Vec<CachedBlock>,
        dispatch: &[DispatchEntry],
    ) -> Result<PublishReport, T1Error> {
        // The cold-stub pool entries this batch's exits name have to exist before any site is
        // re-pointed (an unpatched site is restored to its entry, not to a fall-through).
        let mut pool_pcs: Vec<u64> = blocks
            .iter()
            .flat_map(|block| block.sites.iter().map(|site| site.target_pc))
            .collect();
        pool_pcs.sort_unstable();
        pool_pcs.dedup();
        if !pool_pcs.is_empty() && self.stub_pool_enabled() {
            let stubs = self
                .shared_home
                .and_then(|home| home.stubs)
                .ok_or(T1Error::CacheImage(
                    "cold-stub pool entries need the shared exit stubs",
                ))?;
            self.install_pool_entries(cache, stubs.nextpc, &pool_pcs)?;
        }
        let mut published = 0usize;
        let mut handles = Vec::with_capacity(blocks.len());
        let mut kept = Vec::with_capacity(blocks.len());
        for block in blocks.drain(..) {
            let offset = block.offset as usize;
            let entry = cache.code_addr(offset)?;
            let body_entry = cache.code_addr(offset + block.body_offset as usize)?;
            cache.write(offset, &block.code)?;
            if self.config.chain {
                let sites: Vec<ChainSite> = block.sites.iter().map(|site| site.to_site()).collect();
                let poll = self.poll_entry_addr(cache, offset, block.body_offset as usize)?;
                self.chains.publish(
                    cache,
                    offset,
                    block.guest_pc,
                    body_entry,
                    poll,
                    &sites,
                    &self.pool,
                )?;
            }
            self.cache_meta_span = self.cache_meta_span.max(block.guest_bytes);
            if let Some(callee) = block.call_target {
                self.callers.insert((callee, block.guest_pc));
            }
            self.cache_meta.insert(
                block.guest_pc,
                CachedBlockMeta {
                    offset: block.offset,
                    code_len: block.code_len,
                    body_offset: block.body_offset,
                    guest_bytes: block.guest_bytes,
                    kind: block.kind,
                    guest_words: block.guest_words,
                    call_target: block.call_target,
                    sites: block.sites.clone(),
                    from_image: true,
                    fault_sites: block
                        .fault_sites
                        .iter()
                        .map(|fault| (fault.site, fault.resume, fault.guest_pc))
                        .collect(),
                    profile_region: None,
                },
            );
            published += 1;
            handles.push(TranslatedBlock {
                entry: entry as usize as *const u8,
                guest_pc: block.guest_pc,
                guest_bytes: u64::from(block.guest_bytes),
                kind: block.kind,
            });
            kept.push(block);
        }
        let mut entries = 0usize;
        for entry in dispatch {
            let Some(block) = kept.iter().find(|block| block.guest_pc == entry.guest_pc) else {
                continue;
            };
            if entry.offset != block.offset.wrapping_add(block.body_offset) {
                return Err(T1Error::CacheImage(
                    "dispatch entry is not a body entry of this batch",
                ));
            }
            let address = cache.code_addr(entry.offset as usize)?;
            self.runner.dispatch.publish(cache, entry.guest_pc, address);
            entries += 1;
        }
        self.cache_base = cache.rx_addr();
        *blocks = kept;
        Ok(PublishReport {
            published,
            dropped: Vec::new(),
            dispatch_entries: entries,
            handles,
        })
    }

    /// The validation and replay behind [T1::import_cache].
    fn import_cache_inner(
        &mut self,
        cache: &mut Cache,
        image: &CacheImage,
    ) -> Result<Vec<TranslatedBlock>, T1Error> {
        if !self.cache_meta.is_empty() {
            return Err(T1Error::CacheImage(
                "translator already has translated blocks",
            ));
        }
        // Nothing is translated, so no exit can still name an old entry: start from an empty
        // pool for a cache that may have been reopened at the same base.
        self.pool.clear();
        self.pool.bind(cache);
        if image.cache_base != cache.rx_addr() {
            return Err(T1Error::CacheImage("cache base mismatch"));
        }
        if image.cache_capacity != cache.capacity() as u64 {
            return Err(T1Error::CacheImage("cache capacity mismatch"));
        }
        if image.blocks.is_empty() {
            return Err(T1Error::CacheImage("image has no blocks"));
        }
        if cache.used() != 0 || cache.free_bytes() != 0 || cache.pending_bytes() != 0 {
            return Err(T1Error::CacheImage("cache is not empty"));
        }
        if !self.config.chain && image.blocks.iter().any(|block| !block.sites.is_empty()) {
            return Err(T1Error::CacheImage("chain sites in a non-chaining image"));
        }
        if !self.call_pairing() && image.blocks.iter().any(|block| block.call_target.is_some()) {
            return Err(T1Error::CacheImage("paired calls in a non-pairing image"));
        }
        if !self.indirect_dispatch() && !image.dispatch.is_empty() {
            return Err(T1Error::CacheImage(
                "dispatch table in a non-dispatching image",
            ));
        }
        // A five-byte body offset is the shared-prologue call instruction; a translator without
        // the blob would leave those calls pointing at unwritten code.
        if self.shared_blob().is_none()
            && image
                .blocks
                .iter()
                .any(|block| block.body_offset as usize == shared_body_offset(&self.config))
        {
            return Err(T1Error::CacheImage(
                "image needs shared home sequences that this translator does not have",
            ));
        }
        // A shared-sequence image jumps to the prologue and epilogue at cache offset zero, so
        // regenerate exactly those bytes before replaying any block. The cache is empty, so the
        // allocation reproduces offset zero; the recorded block offsets must all be past it.
        if let Some(blob) = self.shared_blob() {
            let blob_len = blob.bytes.len();
            if image
                .blocks
                .iter()
                .any(|block| (block.offset as usize) < blob_len)
            {
                return Err(T1Error::CacheImage(
                    "shared home sequences are missing from the image",
                ));
            }
            self.shared_home = None;
            self.shared_base = None;
            self.ensure_shared_home(cache)?;
            if self.shared_home.is_none() {
                return Err(T1Error::CacheImage(
                    "shared home sequences could not be installed",
                ));
            }
        }
        let capacity = cache.capacity();
        let mut order: Vec<usize> = (0..image.blocks.len()).collect();
        order.sort_by_key(|&index| image.blocks[index].offset);
        let mut cursor = cache.used();
        for (position, &index) in order.iter().enumerate() {
            let block = &image.blocks[index];
            if block.code_len == 0
                || block.code_len > MAX_BLOCK_CODE
                || block.code.len() != block.code_len as usize
            {
                return Err(T1Error::CacheImage("block code length out of range"));
            }
            if block.guest_bytes == 0 || !block.guest_bytes.is_multiple_of(4) {
                return Err(T1Error::CacheImage("block guest size out of range"));
            }
            if !block.guest_pc.is_multiple_of(4) || block.body_offset >= block.code_len {
                return Err(T1Error::CacheImage("block metadata out of range"));
            }
            if !(block.offset as usize).is_multiple_of(BLOCK_ALIGN) {
                return Err(T1Error::CacheImage("block offset is not aligned"));
            }
            let expected = align_up(cursor, BLOCK_ALIGN);
            if (block.offset as usize) < expected {
                return Err(T1Error::CacheImage("block layout mismatch"));
            }
            let end = expected
                .checked_add(block.code_len as usize)
                .filter(|end| *end <= capacity)
                .ok_or(T1Error::CacheImage("block outside the cache"))?;
            cursor = end;
            for site in &block.sites {
                let offset = site.site_offset() as usize;
                if !offset.is_multiple_of(4)
                    || offset + 4 > block.code_len as usize
                    || !site.target_pc.is_multiple_of(4)
                {
                    return Err(T1Error::CacheImage("chain site out of range"));
                }
            }
            check_fault_sites(block, cache.capacity())?;
            if position != 0 && image.blocks[order[position - 1]].guest_pc == block.guest_pc {
                return Err(T1Error::CacheImage("duplicate guest PC"));
            }
        }
        let mut pcs: Vec<u64> = image.blocks.iter().map(|block| block.guest_pc).collect();
        pcs.sort_unstable();
        if pcs.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(T1Error::CacheImage("duplicate guest PC"));
        }
        let mut tags: Vec<u64> = image.dispatch.iter().map(|entry| entry.guest_pc).collect();
        tags.sort_unstable();
        if tags.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(T1Error::CacheImage("duplicate dispatch guest PC"));
        }
        // A paired call embeds the callee's entry address as an immediate, so the callee must be
        // part of the same replay: importing the caller without it would call unwritten bytes.
        // A caller whose callee was filtered out is therefore rejected here, and the importer
        // drops the caller together with every other block that depends on a missing one.
        for block in &image.blocks {
            if let Some(target) = block.call_target
                && pcs.binary_search(&target).is_err()
            {
                return Err(T1Error::CacheImage(
                    "paired call target is not in the image",
                ));
            }
        }
        for entry in &image.dispatch {
            let index = image
                .blocks
                .partition_point(|block| u64::from(block.offset) <= u64::from(entry.offset));
            let Some(block) = index.checked_sub(1).map(|index| &image.blocks[index]) else {
                return Err(T1Error::CacheImage("dispatch entry outside every block"));
            };
            if !block.contains(u64::from(entry.offset))
                || u64::from(entry.offset) != u64::from(block.offset) + u64::from(block.body_offset)
            {
                return Err(T1Error::CacheImage("dispatch entry is not a body entry"));
            }
            if !entry.guest_pc.is_multiple_of(4) {
                return Err(T1Error::CacheImage("dispatch guest PC is misaligned"));
            }
        }
        // Reserve the exact original layout first, then write. The replay cannot fail after
        // this point except through a cache error, which the wrapper turns into a rollback.
        //
        // An image exported after an invalidation has holes: the dropped blocks' bytes are still
        // in the training cache but nothing references them, and the recorded offsets of the
        // survivors must be reproduced exactly because every relative edge was compiled against
        // them. A hole is replayed as one padding allocation of exactly the missing bytes, so the
        // bump pointer lands on the next recorded offset.
        let mut cursor = cache.used();
        for &index in &order {
            let block = &image.blocks[index];
            let target = block.offset as usize;
            let gap = target - cursor;
            if gap > 0 {
                // A one-byte alignment keeps the bump pointer exactly on the gap's start, so the
                // hole is replayed byte for byte and the next block lands on its recorded offset.
                let padding = cache.alloc(gap, 1)?;
                if padding != cursor {
                    return Err(T1Error::CacheImage("block allocation did not replay"));
                }
            }
            let offset = cache.alloc(block.code_len as usize, BLOCK_ALIGN)?;
            if offset != target {
                return Err(T1Error::CacheImage("block allocation did not replay"));
            }
            cache.write(offset, &block.code)?;
            cursor = offset + block.code_len as usize;
        }
        // The pool is not part of an image: an unpatched site's displacement named an entry of
        // the training cache, and an entry is a pure function of the exit PC. Build one per
        // distinct exit PC before replaying the patches, so every site that the replay leaves
        // unpatched is pointed at a regenerated entry (see [`crate::pool`]).
        let mut pool_pcs: Vec<u64> = image
            .blocks
            .iter()
            .flat_map(|block| block.sites.iter().map(|site| site.target_pc))
            .collect();
        pool_pcs.sort_unstable();
        pool_pcs.dedup();
        // A pooled image can only be replayed by a pooled translator, and the reverse is safe
        // (the replay re-points every site anyway). The image has no structural marker for the
        // form, so the setting is part of the configuration fingerprint: a mismatched image is
        // refused by the owner of the file format before it reaches this method.
        if !pool_pcs.is_empty() && self.stub_pool_enabled() {
            let stubs = self
                .shared_home
                .and_then(|home| home.stubs)
                .ok_or(T1Error::CacheImage(
                    "cold-stub pool entries need the shared exit stubs",
                ))?;
            self.install_pool_entries(cache, stubs.nextpc, &pool_pcs)?;
        }
        let mut imported = Vec::with_capacity(order.len());
        for &index in &order {
            let block = &image.blocks[index];
            let offset = block.offset as usize;
            let entry = cache.code_addr(offset)?;
            let body_entry = cache.code_addr(offset + block.body_offset as usize)?;
            if self.config.chain {
                let sites: Vec<ChainSite> = block.sites.iter().map(|site| site.to_site()).collect();
                let poll = self.poll_entry_addr(cache, offset, block.body_offset as usize)?;
                self.chains.publish(
                    cache,
                    offset,
                    block.guest_pc,
                    body_entry,
                    poll,
                    &sites,
                    &self.pool,
                )?;
            }
            self.cache_meta_span = self.cache_meta_span.max(block.guest_bytes);
            if let Some(callee) = block.call_target {
                self.callers.insert((callee, block.guest_pc));
            }
            self.cache_meta.insert(
                block.guest_pc,
                CachedBlockMeta {
                    offset: block.offset,
                    code_len: block.code_len,
                    body_offset: block.body_offset,
                    guest_bytes: block.guest_bytes,
                    kind: block.kind,
                    guest_words: block.guest_words,
                    call_target: block.call_target,
                    sites: block.sites.clone(),
                    from_image: true,
                    fault_sites: block
                        .fault_sites
                        .iter()
                        .map(|fault| (fault.site, fault.resume, fault.guest_pc))
                        .collect(),
                    profile_region: None,
                },
            );
            imported.push(TranslatedBlock {
                entry: entry as usize as *const u8,
                guest_pc: block.guest_pc,
                guest_bytes: u64::from(block.guest_bytes),
                kind: block.kind,
            });
        }
        for entry in &image.dispatch {
            let address = cache.code_addr(entry.offset as usize)?;
            self.runner.dispatch.publish(cache, entry.guest_pc, address);
        }
        self.cache_base = cache.rx_addr();
        Ok(imported)
    }
}

/// The structural contract of an image block's fault sites: strictly ascending host offsets
/// inside the block, and resume offsets inside the cache.
fn check_fault_sites(block: &CachedBlock, capacity: usize) -> Result<(), T1Error> {
    let mut previous = None;
    for fault in &block.fault_sites {
        if fault.site >= block.code_len
            || fault.resume as usize >= capacity
            || previous.is_some_and(|previous| previous >= fault.site)
        {
            return Err(T1Error::CacheImage("fault site out of range"));
        }
        previous = Some(fault.site);
    }
    Ok(())
}

impl Default for T1 {
    fn default() -> Self {
        T1::new(T1Config::default())
    }
}

/// Where the architectural NZCV lives at the current point of a block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Flags {
    /// EFLAGS hold NZCV. The payload records which producer wrote them, because carry
    /// polarity depends on it.
    Eflags(FlagKind),
    /// \`CpuState::nzcv\` is authoritative for the bits in the payload, and
    /// EFLAGS are free to clobber.
    ///
    /// The mask is the set of bits the tuple is known to hold. It is `FlagMask::ALL`
    /// after a full pack (a park, or an exit whose successor needs every bit), and the
    /// successor's live-mask when this block was entered parked: the analysis guarantees that
    /// every reader reachable from here needs a subset of it.
    Parked(FlagMask),
    /// No live guest flags: neither EFLAGS nor \`nzcv\` describes the current flags.
    Dead,
}

/// How the guest flags are preserved across a run of flag-clobbering instructions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FlagSave {
    /// A stack save (`lahf`/`seto`/`push rax`): exact for every condition.
    Stack(FlagKind),
    /// `lahf` + a copy of RAX in `r10`, restored with `mov rax, r10; sahf`.
    ///
    /// `sahf` restores SF/ZF/AF/PF/CF but not OF, so this form is only used when no consumer
    /// or exit observes V.
    Lahf(FlagKind),
    /// `lahf; seto al` + a copy of RAX in `r10`, restored with `mov rax, r10; add al, 0x7f;
    /// sahf`: exact for every condition, and no store-forwarded load in front of the reader.
    Reg(FlagKind),
    /// Nothing saved: the restore re-executes the producer (see [Remat]), whose sources the
    /// run in between does not write. One `test`/`cmp` instead of a save, a restore and the
    /// store-forwarded (or `sahf`) latency in front of the reader.
    Remat(Remat),
}

/// A flag producer that can be re-executed instead of saved: the architectural NZCV after it
/// is a function of guest registers that are still unchanged where the flags are needed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Remat {
    /// `ANDS`/`BICS` with a destination: `test rd, rd` gives the same N and Z, and C = V = 0.
    Test { reg: Reg, is_64: bool },
    /// `TST rn, #imm` (ANDS to XZR) with an immediate `test` can encode.
    TestImm { rn: Reg, imm: i32, is_64: bool },
    /// `TST rn, rm` (unshifted ANDS to XZR).
    TestReg { rn: Reg, rm: Reg, is_64: bool },
    /// `CMP rn, #imm` (SUBS to XZR).
    CmpImm { rn: Reg, imm: i32, is_64: bool },
    /// `CMP rn, rm` (unshifted SUBS to XZR).
    CmpReg { rn: Reg, rm: Reg, is_64: bool },
}

impl Remat {
    /// The producer an instruction is, if it can be re-executed.
    fn of(op: &Op) -> Option<Remat> {
        match *op {
            Op::LogicalImm { rd, op, is_64, .. } | Op::LogicalReg { rd, op, is_64, .. }
                if op.sets_flags() && rd != XZR =>
            {
                Some(Remat::Test { reg: rd, is_64 })
            }
            Op::LogicalImm {
                rd: XZR,
                rn,
                imm,
                op: LogicalOp::AndS,
                is_64,
            } if rn != XZR => {
                let full = if is_64 { imm } else { imm & 0xffff_ffff };
                Some(Remat::TestImm {
                    rn,
                    imm: i32::try_from(logical_imm32(full, is_64)?).ok()?,
                    is_64,
                })
            }
            Op::LogicalReg {
                rd: XZR,
                rn,
                rm,
                shift,
                op: LogicalOp::AndS,
                is_64,
            } if rn != XZR && rm != XZR && shift.amount == 0 => {
                Some(Remat::TestReg { rn, rm, is_64 })
            }
            Op::AddSubImm {
                rd: XZR,
                rn,
                imm,
                shift12,
                op,
                is_64,
            } if op.sets_flags() && op.is_sub() && rn != XZR => {
                let imm = if shift12 { imm << 12 } else { imm };
                Some(Remat::CmpImm {
                    rn,
                    imm: i32::try_from(imm).ok()?,
                    is_64,
                })
            }
            Op::AddSubReg {
                rd: XZR,
                rn,
                rm,
                shift,
                op,
                is_64,
            } if op.sets_flags() && op.is_sub() && rn != XZR && rm != XZR && shift.amount == 0 => {
                Some(Remat::CmpReg { rn, rm, is_64 })
            }
            _ => None,
        }
    }

    /// The guest registers the re-execution reads, as a [guest_effects] mask.
    fn sources(self) -> u32 {
        match self {
            Remat::Test { reg, .. } => 1 << reg,
            Remat::TestImm { rn, .. } | Remat::CmpImm { rn, .. } => 1 << rn,
            Remat::TestReg { rn, rm, .. } | Remat::CmpReg { rn, rm, .. } => (1 << rn) | (1 << rm),
        }
    }

    /// The producer kind the re-execution leaves in EFLAGS.
    fn kind(self) -> FlagKind {
        match self {
            Remat::Test { .. } | Remat::TestImm { .. } | Remat::TestReg { .. } => FlagKind::Logic,
            Remat::CmpImm { .. } | Remat::CmpReg { .. } => FlagKind::Sub,
        }
    }
}

/// Which kind of instruction produced the flags currently in EFLAGS.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FlagKind {
    /// \`sub\`/\`cmp\`/\`subs\`: Arm C is \`!CF\`, already the canonical representation.
    Sub,
    /// \`add\`/\`cmn\`/\`adds\`: Arm C is \`CF\`, so a \`cmc\` is needed before carry is read.
    Add,
    /// \`and\`/\`orr\`/\`eor\`/\`tst\`/\`ands\`: Arm C and V are zero while x86 gives \`CF = OF = 0\`,
    /// so a \`stc\` presents \`C = 0\` in sub polarity.
    Logic,
}

/// A writeback to apply after a load or store: \`base = address + add\`.
#[derive(Clone, Copy, Debug)]
struct Writeback {
    rn: Reg,
    /// Host register holding the post-writeback base. The new address is computed before the
    /// access because the access may target the base register itself (`ldr x0, [x0], #8`);
    /// storing it after the access keeps a fault from changing the base.
    addr: HReg,
    /// When set, the base has a home and the access does not touch it, so the update is one
    /// lea of the home after the access; addr is then that home.
    in_place: Option<i64>,
}

/// A guest memory access: a displacement from the base register held in SC0 plus the
/// writeback to apply after the access.
///
/// Keeping the displacement out of a separate lea is what lets a load or store use
/// [SC0 + off] directly, and it also removes one instruction from a pre-index access (the
/// writeback lea computes the new base once instead of twice).
#[derive(Clone, Copy, Debug)]
struct Address {
    /// Host register holding the base address (the guest base register's home, or SC0).
    base: HReg,
    disp: i32,
    /// Index register for a register-offset access, with its SIB scale.
    index: Option<HReg>,
    scale: u8,
    writeback: Option<Writeback>,
}

impl Address {
    /// The x86 memory operand for this access, with an extra displacement.
    fn mem(&self, extra: i32) -> Result<Mem, rox_asm::Error> {
        let mem = Mem::base_disp(self.base, self.disp + extra);
        match self.index {
            Some(index) => mem.index(index, self.scale),
            None => Ok(mem),
        }
    }
}

/// Where [Compiler::emit_move] writes its result.
#[derive(Clone, Copy, Debug)]
enum MoveDest {
    /// A static home or a value-cache slot.
    Home(HReg),
    /// The guest register's `CpuState` slot, written with one 8-byte store so a 32-bit result
    /// zero-extends.
    Memory(Mem),
    /// Guest SP.
    Sp,
}

/// What a guest instruction does to one guest register when its whole effect is a data
/// movement.
///
/// A64 has no spare encoding space for a separate move: the assembler writes `mov Rd, Rm` as
/// `ORR Rd, XZR, Rm`, `neg Rd, Rm` as `SUB Rd, XZR, Rm` and `mov Rd, SP` as
/// `ADD Rd, SP, #0`, and the `AND`/`BIC`/`ORN`/`EON` families collapse in the same way when
/// one operand is `XZR`. The generic shifted-register templates emit a zero into a scratch,
/// combine it and write the result back -- three host instructions for a copy. Recognizing the
/// alias lets the template emit the copy itself, which is the single largest template-shape
/// win on CoreMark's compiled code.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Move {
    /// `rd = rn`.
    Copy(Reg),
    /// `rd = SP` (the ADD/SUB immediate form with `Rn = SP` and a zero immediate).
    CopySp,
    /// `rd = 0`.
    Zero,
    /// `rd = all ones` (the `ORN`/`EON` forms whose second operand is `XZR`).
    Ones,
    /// `rd = src <shift>`.
    Shift {
        /// Guest register the value comes from.
        src: Reg,
        /// Shift applied to it.
        shift: Shift,
    },
    /// `rd = ~(src <shift>)` (`ORN`/`EON` with a zero first operand).
    Not {
        /// Guest register the value comes from.
        src: Reg,
        /// Shift applied before the complement.
        shift: Shift,
    },
    /// `rd = -(src <shift>)` (`SUB` with a zero first operand).
    Neg {
        /// Guest register the value comes from.
        src: Reg,
        /// Shift applied before the negation.
        shift: Shift,
    },
}

impl Move {
    /// The guest register the move reads, if it reads one.
    fn source(self) -> Option<Reg> {
        match self {
            Move::Copy(src)
            | Move::Shift { src, .. }
            | Move::Not { src, .. }
            | Move::Neg { src, .. } => Some(src),
            Move::CopySp | Move::Zero | Move::Ones => None,
        }
    }

    /// Whether emitting the move writes EFLAGS.
    ///
    /// A copy, a constant materialisation and a plain `not` are flag-clean; a shift, a `neg`
    /// and a `not` of a shifted source (`mvn x9, x8, asr #63` emits `sar` before the `not`)
    /// are not, which is exactly what [clobbers_flags] has to answer for the instruction.
    fn clobbers_flags(self) -> bool {
        match self {
            Move::Shift { .. } | Move::Neg { .. } => true,
            Move::Not { shift, .. } => shift.amount != 0,
            Move::Copy(_) | Move::CopySp | Move::Zero | Move::Ones => false,
        }
    }
}

/// The move a non-flag-setting logical shifted-register instruction performs, if it is one.
fn logical_move(op: LogicalOp, rn: Reg, rm: Reg, shift: Shift) -> Option<Move> {
    if op.sets_flags() {
        // ANDS/BICS keep their flags, and so do TST-style forms with no destination; the
        // generic template is the one that produces the architectural NZCV.
        return None;
    }
    match op {
        LogicalOp::Orr | LogicalOp::Eor => match (rn == XZR, rm == XZR) {
            (true, true) => Some(Move::Zero),
            (true, false) => Some(shift_move(rm, shift)),
            (false, true) => Some(Move::Copy(rn)),
            (false, false) => None,
        },
        LogicalOp::And => (rn == XZR || rm == XZR).then_some(Move::Zero),
        LogicalOp::Bic => match (rn == XZR, rm == XZR) {
            (true, _) => Some(Move::Zero),
            (false, true) => Some(Move::Copy(rn)),
            (false, false) => None,
        },
        LogicalOp::Orn => match (rn == XZR, rm == XZR) {
            (true, true) | (false, true) => Some(Move::Ones),
            (true, false) => Some(not_move(rm, shift)),
            (false, false) => None,
        },
        LogicalOp::Eon => match (rn == XZR, rm == XZR) {
            (true, true) => Some(Move::Ones),
            // `rn EOR NOT(0)` complements the first operand; the shift applies to the zero.
            // (HotSpot's interpreter decodes invokedynamic indices with `eon w, w, wzr`.)
            (false, true) => Some(Move::Not {
                src: rn,
                shift: Shift::NONE,
            }),
            (true, false) => Some(not_move(rm, shift)),
            (false, false) => None,
        },
        LogicalOp::AndS | LogicalOp::Bics => None,
    }
}

/// The move a non-flag-setting ADD/SUB shifted-register instruction performs, if it is one.
fn addsub_move(op: AddSubOp, rn: Reg, rm: Reg, shift: Shift) -> Option<Move> {
    if op.sets_flags() {
        return None;
    }
    if op.is_sub() {
        match (rn == XZR, rm == XZR) {
            (_, true) if rn == XZR => Some(Move::Zero),
            (_, true) => Some(Move::Copy(rn)),
            (true, false) => Some(Move::Neg {
                src: rm,
                shift: if shift.amount == 0 {
                    Shift::NONE
                } else {
                    shift
                },
            }),
            (false, false) => None,
        }
    } else {
        match (rn == XZR, rm == XZR) {
            (true, true) => Some(Move::Zero),
            (true, false) => Some(shift_move(rm, shift)),
            (false, true) => Some(Move::Copy(rn)),
            (false, false) => None,
        }
    }
}

/// The move an ADD/SUB immediate instruction performs: a zero immediate is a copy of `Rn`
/// (with `Rn = SP` meaning SP), and `ADD Rd, SP, #0` is the assembler's `mov Rd, SP`.
fn addsub_imm_move(rn: Reg, imm: u32, shift12: bool, op: AddSubOp) -> Option<Move> {
    if op.sets_flags() {
        return None;
    }
    let operand = u64::from(imm) << if shift12 { 12 } else { 0 };
    if operand != 0 {
        return None;
    }
    Some(if rn == XZR {
        Move::CopySp
    } else {
        Move::Copy(rn)
    })
}

/// The move shape of an instruction, if its whole effect is a data movement.
///
/// This is the one decision [Compiler::emit_inst] and [clobbers_flags] share, so a template
/// cannot emit a flag-clean copy while the block's flag bookkeeping assumes it clobbers them.
fn move_shape(op: &Op) -> Option<Move> {
    match *op {
        Op::LogicalReg {
            rn, rm, shift, op, ..
        } => logical_move(op, rn, rm, shift),
        Op::AddSubReg {
            rn, rm, shift, op, ..
        } => addsub_move(op, rn, rm, shift),
        Op::AddSubImm {
            rn,
            imm,
            shift12,
            op,
            ..
        } => addsub_imm_move(rn, imm, shift12, op),
        _ => None,
    }
}

/// A shift that collapses to a plain copy when the amount is zero.
fn shift_move(src: Reg, shift: Shift) -> Move {
    if shift.amount == 0 {
        Move::Copy(src)
    } else {
        Move::Shift { src, shift }
    }
}

/// A complement that drops the shift when the amount is zero.
fn not_move(src: Reg, shift: Shift) -> Move {
    if shift.amount == 0 {
        Move::Not {
            src,
            shift: Shift::NONE,
        }
    } else {
        Move::Not { src, shift }
    }
}

/// Which guest registers a template reads and writes, as bitmasks over guest register numbers
/// with bit 31 standing for SP.
///
/// Used only for the per-block home masks in [home_masks], so it may over-approximate: a
/// register wrongly marked as read costs one extra prologue load, a register wrongly marked as
/// written one extra epilogue store. Under-approximating would leave a home uninitialised or
/// unspilled, so the `_` arm answers "everything" for the instructions T1 refuses anyway.
pub fn guest_effects(op: &Op) -> (u32, u32) {
    // Bit 31 is SP, not XZR, and which one depends on the operand position: only the SP
    // contexts (an ADD/SUB immediate or extended base, a load/store base or writeback) map 31
    // to SP. Everywhere else 31 is the zero register and reads nothing.
    let sp: u32 = 1u32 << 31;
    let bit = |reg: Reg| if reg == XZR { 0 } else { 1u32 << reg };
    let mut reads = 0u32;
    let mut writes = 0u32;
    match *op {
        Op::Nop | Op::Halt | Op::Branch { .. } | Op::CondBranch { .. } => {}
        Op::AddSubImm { rd, rn, op, .. } => {
            reads |= if rn == XZR { sp } else { bit(rn) };
            if op.sets_flags() {
                writes |= bit(rd);
            } else if rd == XZR {
                // `ADD/SUB ..., SP, #imm` writes SP in the 64-bit form.
                writes |= sp;
            } else {
                writes |= bit(rd);
            }
        }
        Op::AddSubReg { rd, rn, rm, .. } => {
            reads |= bit(rn) | bit(rm);
            writes |= bit(rd);
        }
        Op::AddSubExtended { rd, rn, rm, op, .. } => {
            reads |= if rn == XZR { sp } else { bit(rn) };
            reads |= bit(rm);
            if op.sets_flags() {
                writes |= bit(rd);
            } else if rd == XZR {
                writes |= sp;
            } else {
                writes |= bit(rd);
            }
        }
        Op::LogicalImm { rd, rn, op, .. } => {
            reads |= bit(rn);
            // AND/ORR/EOR (immediate) write SP when Rd is 31; ANDS writes XZR.
            writes |= if rd == XZR && !op.sets_flags() {
                sp
            } else {
                bit(rd)
            };
        }
        Op::LogicalReg { rd, rn, rm, .. } => {
            reads |= bit(rn) | bit(rm);
            writes |= bit(rd);
        }
        Op::Extract { rd, rn, rm, .. } => {
            reads |= bit(rn) | bit(rm);
            writes |= bit(rd);
        }
        Op::MoveWide { rd, op, .. } => {
            if op == MoveWideOp::MovK {
                reads |= bit(rd);
            }
            writes |= bit(rd);
        }
        Op::Bitfield { rd, rn, op, .. } => {
            reads |= bit(rn);
            if op == BitfieldOp::Bfm {
                reads |= bit(rd);
            }
            writes |= bit(rd);
        }
        Op::PcRel { rd, .. } => writes |= bit(rd),
        Op::Madd { rd, rn, rm, ra, .. } | Op::MulLong { rd, rn, rm, ra, .. } => {
            reads |= bit(rn) | bit(rm) | bit(ra);
            writes |= bit(rd);
        }
        Op::MulHigh { rd, rn, rm, .. } => {
            reads |= bit(rn) | bit(rm);
            writes |= bit(rd);
        }
        Op::CondSelect { rd, rn, rm, .. } => {
            reads |= bit(rn) | bit(rm);
            writes |= bit(rd);
        }
        Op::VarShift { rd, rn, rm, .. } => {
            reads |= bit(rn) | bit(rm);
            writes |= bit(rd);
        }
        Op::MinMax {
            rd,
            rn,
            rm,
            use_imm,
            ..
        } => {
            reads |= bit(rn) | if use_imm { 0 } else { bit(rm) };
            writes |= bit(rd);
        }
        Op::Count { rd, rn, .. } => {
            reads |= bit(rn);
            writes |= bit(rd);
        }
        Op::CondCompare { rn, rm, .. } => reads |= bit(rn) | bit(rm),
        Op::BranchLink { .. } => writes |= bit(LR),
        Op::BranchLinkReg { rn } => {
            reads |= bit(rn);
            writes |= bit(LR);
        }
        Op::BranchReg { rn } | Op::Ret { rn } => reads |= bit(rn),
        Op::CompareBranch { rt, .. } | Op::TestBranch { rt, .. } => reads |= bit(rt),
        Op::LoadStore {
            rt,
            addr,
            load,
            vector,
            ..
        } => {
            if let Some(rn) = address_base(&addr) {
                reads |= if rn == XZR { sp } else { bit(rn) };
            }
            if let MemAddr::Register { rm, .. } = addr {
                reads |= bit(rm);
            }
            // A vector access moves a V register, which has no static home.
            if !vector {
                if load {
                    writes |= bit(rt);
                } else {
                    reads |= bit(rt);
                }
            }
            match addr {
                MemAddr::PreIndex { rn, .. } | MemAddr::PostIndex { rn, .. } => {
                    writes |= if rn == XZR { sp } else { bit(rn) };
                }
                _ => {}
            }
        }
        Op::LoadStorePair {
            rt,
            rt2,
            addr,
            load,
            vector,
            ..
        } => {
            if let Some(rn) = address_base(&addr) {
                reads |= if rn == XZR { sp } else { bit(rn) };
            }
            if let MemAddr::Register { rm, .. } = addr {
                reads |= bit(rm);
            }
            if !vector {
                if load {
                    writes |= bit(rt) | bit(rt2);
                } else {
                    reads |= bit(rt) | bit(rt2);
                }
            }
            match addr {
                MemAddr::PreIndex { rn, .. } | MemAddr::PostIndex { rn, .. } => {
                    writes |= if rn == XZR { sp } else { bit(rn) };
                }
                _ => {}
            }
        }
        Op::Div { rd, rn, rm, .. } => {
            reads |= bit(rn) | bit(rm);
            writes |= bit(rd);
        }
        Op::System {
            op: SysOp::Mrs { rt, .. },
        } => writes |= bit(rt),
        Op::System {
            op: SysOp::Cache { rt, .. },
        } => reads |= bit(rt),
        Op::System { .. } => {}
        _ => return (u32::MAX, u32::MAX),
    }
    (reads, writes)
}

/// The static homes one block's root prologue and epilogue have to move, as bitmasks over guest
/// register numbers with bit 31 standing for SP.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct HomeMasks {
    /// Homes loaded from `CpuState` at the root entry.
    loads: u32,
    /// Homes written back to `CpuState` at the shared epilogue.
    stores: u32,
    /// Homes pushed at the root entry and popped at the shared epilogue.
    saved: u32,
}

/// Whether a home host register is preserved by the System V calling convention.
///
/// The root prologue only has to `push`/`pop` the callee-saved homes. `r8`..`r10` are
/// caller-saved, so the Rust caller of [`crate::T1::run_block`] cannot expect them to survive
/// the call and generated code does not have to restore them; they still take part in the
/// load-at-root / store-at-epilogue contract that makes them guest homes. The home-host list is
/// the only source of homes, and `r11` is reserved for the indirect target, so this list is
/// exhaustive.
fn home_is_callee_saved(host: HReg) -> bool {
    matches!(
        host,
        HReg::RBX | HReg::RBP | HReg::R12 | HReg::R13 | HReg::R14 | HReg::R15
    )
}

/// The persona a helper call decodes with: every architectural feature enabled.
///
/// [`crate::T1::run_block`] takes no persona and a persistent image carries none, so the helper
/// cannot use "the persona the block was compiled with". It does not need to: only SVE
/// instructions reach the template, and the SVE encoding space is gated as a whole by the
/// `sve`/`sve2` persona bits, so a word the compiler decoded as an SVE instruction decodes as
/// the same instruction under the full persona. Streaming mode (SVCR.SM) is a property of
/// `CpuState`, which the interpreter reads, not of the persona.
pub(crate) fn helper_persona() -> Persona {
    Persona::MAX
}

/// Whether this configuration emits the single-instruction helper template at all.
fn helper_available(config: &T1Config) -> bool {
    crate::helper::Coverage::of(config).any()
}

/// Every home the register map defines, which is the chaining-time mask set.
fn all_homes(config: &T1Config) -> HomeMasks {
    let mut all = 0u32;
    for (guest, _) in config.register_map.mapped() {
        all |= 1u32 << guest;
    }
    if config.register_map.sp_home().is_some() {
        all |= 1u32 << 31;
    }
    HomeMasks {
        loads: all,
        stores: all,
        saved: all,
    }
}

/// Pre-encoded root prologue and shared epilogue for the "all homes live" mask set.
///
/// With chaining on (the default) every block's prologue and epilogue move the same guest
/// homes, so those two sequences are identical for all ~450 translated blocks. Encoding them
/// through the full immediate/memory encoder for every block is a large part of translation:
/// 25 of the ~49 host instructions a block emits. The sequences are built once, with the same
/// [Assembler] calls the per-block path uses, and emitted with [Assembler::raw] afterwards, so
/// the generated bytes are identical.
#[derive(Clone, Debug)]
pub(crate) struct HomeSequences {
    prologue: Vec<u8>,
    epilogue: Vec<u8>,
    /// The out-of-line prologue and epilogue for the whole cache, when sharing is enabled.
    ///
    /// Layout: the shared prologue first, then the shared epilogue. A block's root entry is a
    /// `call` to the prologue; the prologue pops the return address into `r11`, does the
    /// per-block prologue work, pushes `r11` back and returns to it, which is the body entry
    /// [SHARED_BODY_OFFSET] bytes after the root entry. Every exit jumps to the epilogue, which
    /// does the per-block epilogue work and returns to the Rust caller.
    shared: Option<SharedBlob>,
}

/// Bytes between a block's root entry and its body entry when the prologue is shared.
///
/// The root entry is one five-byte `call`; the body starts immediately after it.
pub(crate) const SHARED_BODY_OFFSET: usize = 5;

/// The body offset of a block that calls the shared prologue, under `config`: the call, then
/// the measurement padding and the poll entry when those are on.
fn shared_body_offset(config: &T1Config) -> usize {
    let chainable = config.chain && !config.single_step;
    let pad = if chainable {
        config.layout_pad as usize
    } else {
        0
    };
    let poll = if config.poll_entries() {
        POLL_ENTRY_BYTES as usize
    } else {
        0
    };
    SHARED_BODY_OFFSET + pad + poll
}

/// The out-of-line home sequences and exit stubs placed at the start of the code cache.
#[derive(Clone, Debug)]
pub(crate) struct SharedBlob {
    /// Prologue bytes, placed at cache offset zero.
    bytes: Vec<u8>,
    /// Length of the prologue half; the epilogue starts there.
    prologue_len: u32,
    /// Offset of the shared cold direct-exit stub (guest PC already in `rcx`).
    nextpc_stub: Option<u32>,
    /// Offset of the shared indirect-exit stub (guest target already in `r11`).
    indirect_stub: Option<u32>,
    /// Offset of the indirect-exit stub without the dispatch probe, for sites that probed
    /// inline and missed.
    indirect_miss_stub: Option<u32>,
    /// Offset of the out-of-line system memory-thunk call ([emit_sys_mem_stub]).
    sys_mem_stub: Option<u32>,
    /// Offset of the out-of-line system single-instruction helper call
    /// ([emit_sys_helper_stub]).
    sys_helper_stub: Option<u32>,
}

/// Executable addresses of the shared sequences installed in one cache.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct SharedHome {
    /// Entry of the shared root prologue (cache offset zero).
    prologue: u32,
    /// Entry of the shared epilogue.
    epilogue: u32,
    /// Cold halves shared by every direct and indirect exit, when enabled.
    stubs: Option<SharedStubs>,
    /// The system-mode memory-thunk call stub ([emit_sys_mem_stub]).
    sys_mem: Option<u32>,
    /// The system-mode single-instruction helper stub ([emit_sys_helper_stub]).
    sys_helper: Option<u32>,
}

/// Fill `bytes` with the recommended multi-byte `nop` forms, longest first.
///
/// A patched-out profile counter falls through these: measured cheaper than a short `jmp`
/// over the region (CoreMark 55.6 against 62.8 ms).
fn fill_nops(bytes: &mut [u8]) {
    const NOPS: [&[u8]; 9] = [
        &[0x90],
        &[0x66, 0x90],
        &[0x0F, 0x1F, 0x00],
        &[0x0F, 0x1F, 0x40, 0x00],
        &[0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
        &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    ];
    let mut at = 0;
    while at < bytes.len() {
        let len = (bytes.len() - at).min(NOPS.len());
        bytes[at..at + len].copy_from_slice(NOPS[len - 1]);
        at += len;
    }
}

/// Most blocks one block-entry profile counts; later blocks are translated without a counter.
const ENTRY_PROFILE_SLOTS: usize = 1 << 15;

/// A block-entry profile: how often each block translated while it was on was entered.
///
/// Word 0 of `words` is the remaining entry budget and word `1 + slot` the entry count of
/// block `slot`. Generated code updates the words through [CallFrame::profile], so they are
/// cells: the translator only reads them between invocations.
#[derive(Debug, Default)]
struct EntryProfile {
    /// The counters; empty when no profile is being collected.
    words: alloc::boxed::Box<[core::cell::Cell<u64>]>,
    /// The guest PC of each slot.
    pcs: Vec<u64>,
    /// Each slot's block offset in the cache, and the offset (within the block) and length of
    /// its counter region, for patching it out.
    regions: Vec<(usize, usize, u8)>,
    /// Whether newly translated blocks get a counter.
    active: bool,
    /// Several host threads run the counters ([T1::share_entry_profile]): the table is
    /// allocated once and never moves, a finished window's counter regions are skipped by
    /// one atomic store each instead of being rewritten, and slots are numbered across
    /// windows (`next`) so a block of an earlier window keeps its own.
    shared: bool,
    /// Shared mode: slots handed out so far (the slot is this modulo the table size).
    next: usize,
    /// Solo mode: slots whose counter outlived its window ([T1::end_entry_profile_lingering]).
    /// While any is live the table, the slots and their regions are kept, and the next window
    /// counts on in the same table.
    lingering: Vec<usize>,
}

impl EntryProfile {
    /// Shared mode: give the next slot to the block at `entry_pc`.
    fn take_shared_slot(&mut self, entry_pc: u64) {
        // The table went round: the slot's earlier block, if it still runs, counts
        // for this one from now on.
        let slot = self.next % ENTRY_PROFILE_SLOTS;
        if slot < self.pcs.len() {
            self.pcs[slot] = entry_pc;
        } else {
            self.pcs.push(entry_pc);
        }
        self.next += 1;
    }

    /// Store the window's remaining budget. Generated code on other threads may be
    /// decrementing the word (atomically, in shared mode), so the store is atomic too.
    fn set_budget(&self, budget: u64) {
        if let Some(word) = self.words.first() {
            // SAFETY: `Cell<u64>` has the layout of `u64`, the word is aligned and lives
            // as long as `self`; every concurrent access is an atomic one.
            let word = unsafe { &*(word.as_ptr() as *const core::sync::atomic::AtomicU64) };
            word.store(budget, core::sync::atomic::Ordering::SeqCst);
        }
    }

    /// The address generated code finds in [CallFrame::profile]; 0 when off.
    fn base(&self) -> u64 {
        if self.words.is_empty() {
            0
        } else {
            self.words.as_ptr() as u64
        }
    }
}

/// Enter generated code with the NZCV word in its host form, and convert it back on return.
///
/// Generated code keeps NZCV as [`crate::abi::nzcv_to_host`] describes; every Rust observer
/// outside a block (the dispatcher, T0, the signal and syscall layers) sees the architectural
/// word. Every way out of a block returns here, so this is the one place both directions meet.
impl T1 {
    /// [call_block], with the frame published for [T1::fault_resume] for the duration.
    fn call_block_tracked(
        &self,
        runner: &T1Runner,
        function: extern "sysv64" fn(*mut CpuState, *mut CallFrame) -> u64,
        state: &mut CpuState,
        frame: &mut CallFrame,
    ) -> u64 {
        use core::sync::atomic::Ordering;
        debug_assert_eq!(
            runner.epoch.get(),
            self.code_epoch,
            "a stale runner's table"
        );
        if self.config.poll_indirect() {
            crate::dispatch::arm_indirect_base(state, runner.dispatch.base());
        }
        runner
            .active_frame
            .store(frame as *mut CallFrame, Ordering::Relaxed);
        let code = call_block(function, state, frame, self.config.fp_trap_active());
        runner
            .active_frame
            .store(core::ptr::null_mut(), Ordering::Relaxed);
        code
    }

    /// Make `runner` safe to run with: when the translator dropped blocks since the runner
    /// last synchronised ([T1::code_epoch]), its indirect table is flushed whole (it may name
    /// dropped blocks). The thread that owns the runner calls this before running blocks with
    /// it, typically once per dispatcher iteration; [T1::run_block_on] and
    /// [T1::run_block_limited_on] do it themselves. The primary runner is always current.
    pub fn sync_runner(&self, runner: &mut T1Runner) {
        if runner.epoch.get() != self.code_epoch {
            runner.dispatch.reset();
            runner.epoch.set(self.code_epoch);
        }
    }

    /// A new runner for another thread: an empty indirect table, synchronised with this
    /// translator now ([crate::runner]).
    pub fn new_runner(&self) -> T1Runner {
        T1Runner::new(self.config.indirect_dispatch, self.code_epoch)
            .with_min_dispatch_pc(self.config.system_page_local_below)
    }

    /// Enter the published block for `pc` into `runner`'s indirect table, so that thread's
    /// probes find it without a dispatcher round trip. Returns whether it did: `false` when
    /// indirect dispatch is off or no block is published for `pc`. Only the runner's owner
    /// calls this (a runner's table has one writer), after [T1::sync_runner].
    pub fn refill_runner(&self, runner: &mut T1Runner, cache: &Cache, pc: u64) -> bool {
        if !self.indirect_dispatch() || self.cache_base != cache.rx_addr() {
            return false;
        }
        let Some(meta) = self.cache_meta.get(&pc) else {
            return false;
        };
        let Ok(entry) = cache.code_addr((meta.offset + meta.body_offset) as usize) else {
            return false;
        };
        runner.dispatch.publish(cache, pc, entry);
        true
    }

    /// The translator epoch: how many times blocks were dropped from the indirect tables
    /// ([T1::sync_runner]).
    pub fn code_epoch(&self) -> u64 {
        self.code_epoch
    }

    /// What [T1Runner::run_detached] needs from this translator, for a parallel dispatcher
    /// whose threads run generated code without holding the translator.
    pub fn run_params(&self) -> crate::runner::RunParams {
        crate::runner::RunParams {
            poll_indirect: self.config.poll_indirect(),
            fp_trap: self.config.fp_trap_active(),
            count_retired: self.config.count_retired,
            single_step: self.config.single_step,
            profile: self.entry_profile.base(),
        }
    }

    /// Whether the block at `pc` was replayed from a persistent image at its recorded offset
    /// (so a recorded caller whose paired call embeds it can be replayed too).
    pub fn is_replayed(&self, pc: u64) -> bool {
        self.cache_meta.get(&pc).is_some_and(|meta| meta.from_image)
    }

    /// The body entry of the block published for `pc` (what an indirect probe jumps to), for
    /// [T1Runner::publish]. `None` when indirect dispatch is off or `pc` has no block.
    pub fn body_entry(&self, cache: &Cache, pc: u64) -> Option<u32> {
        if !self.indirect_dispatch() || self.cache_base != cache.rx_addr() {
            return None;
        }
        let meta = self.cache_meta.get(&pc)?;
        cache
            .code_addr((meta.offset + meta.body_offset) as usize)
            .ok()
    }

    /// Record that blocks left the indirect tables: other runners must flush.
    fn note_dropped(&mut self) {
        self.job_gen += 1;
        self.code_epoch += 1;
        self.runner.epoch.set(self.code_epoch);
        self.dropped_all = true;
        self.dropped_pcs.clear();
    }

    /// Record that the block at `pc` left the indirect tables.
    fn note_dropped_pc(&mut self, pc: u64) {
        self.job_gen += 1;
        self.code_epoch += 1;
        self.runner.epoch.set(self.code_epoch);
        self.log_dropped_pc(pc);
    }

    fn log_dropped_pc(&mut self, pc: u64) {
        /// Past this many PCs a whole flush is cheaper than a list.
        const DROPPED_LIMIT: usize = 4096;
        if self.dropped_all {
            return;
        }
        if self.dropped_pcs.len() >= DROPPED_LIMIT {
            self.dropped_all = true;
            self.dropped_pcs.clear();
        } else {
            self.dropped_pcs.push(pc);
        }
    }

    /// What left the indirect tables since the last call: `Some(pcs)` when it was exactly
    /// the blocks at those guest PCs (a detached runner drops those entries,
    /// [T1Runner::forget]), `None` when a runner must flush whole ([T1Runner::flush]).
    /// Meaningful when [T1::code_epoch] moved; the record is cleared.
    pub fn take_dropped(&mut self) -> Option<Vec<u64>> {
        if core::mem::take(&mut self.dropped_all) {
            self.dropped_pcs.clear();
            return None;
        }
        Some(core::mem::take(&mut self.dropped_pcs))
    }
}

pub(crate) fn call_block(
    function: extern "sysv64" fn(*mut CpuState, *mut CallFrame) -> u64,
    state: &mut CpuState,
    frame: &mut CallFrame,
    fp_trap: bool,
) -> u64 {
    state.nzcv = crate::abi::nzcv_to_host(state.nzcv);
    // Generated code finds its frame through the state (no host register holds it). An
    // enclosing invocation on the same state, if there ever is one, gets its words back.
    let outer = (
        state.jit_frame,
        state.jit_host_sp,
        state.jit_host_limit,
        state.jit_dispatch,
    );
    state.jit_frame = frame as *mut CallFrame as u64;
    state.jit_dispatch = frame.dispatch_base();
    // [T1Config::fp_trap]: generated code runs with the FP exception traps armed, Rust never
    // does. Every way out of generated code returns here (a helper call restores the host
    // word around itself), so the host word is back before any Rust floating point.
    let host_mxcsr = fp_trap.then(|| {
        let outer = (crate::fptrap::mxcsr(), state.jit_fp_tiny);
        state.jit_fp_tiny = [crate::fptrap::TINY_FACTOR; 4];
        crate::fptrap::set_mxcsr(crate::FP_TRAP_MXCSR);
        outer
    });
    let code = function(state as *mut CpuState, frame as *mut CallFrame);
    if let Some((host, tiny)) = host_mxcsr {
        crate::fptrap::set_mxcsr(host);
        state.jit_fp_tiny = tiny;
    }
    (
        state.jit_frame,
        state.jit_host_sp,
        state.jit_host_limit,
        state.jit_dispatch,
    ) = outer;
    state.nzcv = crate::abi::nzcv_from_host(state.nzcv);
    // Translated NEON code marks its V writes instead of rewriting Z (the lazy V/Z alias).
    state.sync_z();
    code
}

/// `movzx eax, word [nzcv]; xor/and/imul/and`: the architectural NZCV word in EAX, from the
/// host form in `CpuState`. Clobbers EFLAGS.
pub(crate) fn emit_nzcv_arm_from_host(asm: &mut Assembler) -> Result<(), T1Error> {
    asm.movzx_rm(HReg::EAX, &nzcv_mem(), Size::W16)?;
    asm.xor_ri(HReg::EAX, i64::from(crate::abi::HOST_CARRY))?;
    asm.and_ri(HReg::EAX, i64::from(crate::abi::HOST_BITS))?;
    asm.imul_rri(HReg::EAX, HReg::EAX, i64::from(crate::abi::HOST_GATHER))?;
    asm.and_ri(HReg::EAX, 0xF000_0000u32 as i32 as i64)?;
    Ok(())
}

/// Store the architectural NZCV word in EAX (bits 31..28, the rest zero or ignored) into
/// `CpuState` in host form. Clobbers EAX and EFLAGS.
pub(crate) fn emit_nzcv_store_arm_as_host(asm: &mut Assembler) -> Result<(), T1Error> {
    asm.shift_r(ShiftOp::Shr, HReg::EAX, ShiftCount::Imm(28))?;
    asm.imul_rri(HReg::EAX, HReg::EAX, i64::from(crate::abi::HOST_SPREAD))?;
    asm.and_ri(HReg::EAX, i64::from(crate::abi::HOST_BITS))?;
    asm.xor_ri(HReg::EAX, i64::from(crate::abi::HOST_CARRY))?;
    asm.mov_mr(&nzcv_mem(), HReg::EAX)?;
    Ok(())
}

/// The shared cold-exit stubs' executable addresses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct SharedStubs {
    /// Cold half of a direct exit: `rcx` already holds the guest PC.
    nextpc: u32,
    /// Cold half of an indirect exit: `r11` already holds the guest target.
    indirect: u32,
    /// [SharedStubs::indirect] without the dispatch probe.
    indirect_miss: u32,
}

impl SharedBlob {
    /// Executable address of the shared epilogue for a cache at `base`.
    pub(crate) fn epilogue_addr(&self, base: u64) -> u32 {
        base as u32 + self.prologue_len
    }

    /// Executable addresses of the shared exit stubs for a cache at `base`.
    fn stubs_at(&self, base: u64) -> Option<SharedStubs> {
        Some(SharedStubs {
            nextpc: base as u32 + self.nextpc_stub?,
            indirect: base as u32 + self.indirect_stub?,
            indirect_miss: base as u32 + self.indirect_miss_stub?,
        })
    }
}

/// Emit the shared cold half of an indirect exit into `asm`, ending in a jump to `epilogue`.
///
/// This is the sequence every `BR`/`BLR`/unpaired `RET` runs when it leaves the block, and it is
/// byte-identical at every site: the target is parked in `r11` and every other register it
/// touches is scratch. The compiler emits it inline when the shared blob is unavailable, and the
/// blob emits one copy for the whole cache otherwise, which is why it is a free function instead
/// of a [Compiler] method.
fn emit_indirect_exit(
    asm: &mut Assembler,
    probe: bool,
    count_hits: bool,
    state_base: bool,
    epilogue: Label,
) -> Result<(), T1Error> {
    if probe {
        emit_dispatch_probe(asm, count_hits, state_base)?;
    }
    asm.mov_mr(&pc_mem(), DISPATCH_TARGET)?;
    asm.alu_rr(AluOp::Xor, HReg::EAX, HReg::EAX)?;
    asm.jmp(epilogue)?;
    Ok(())
}

/// The shadow-map probe, without the dispatcher fallback.
///
/// On a hit it jumps straight into the target's translated body entry (which is why the exit has
/// already materialised NZCV); on a miss it falls through with `r11` still holding the target.
/// See [Compiler::emit_exit_reg] for the layout.
///
/// `count_hits` adds the hit counter ([`T1Config::count_indirect_hits`]); it is a
/// read-modify-write on every taken indirect branch, so the default leaves it out.
///
/// `state_base` reads the table base from `CpuState::indirect_base` ([T1Config::poll_entry])
/// instead of the call frame.
fn emit_dispatch_probe(
    asm: &mut Assembler,
    count_hits: bool,
    state_base: bool,
) -> Result<(), T1Error> {
    let miss = asm.label();
    let slot = emit_dispatch_slot(asm, miss, state_base)?;
    if count_hits {
        // The exit flags are already materialised, so `rdx` is free (the slot uses rax/rcx).
        load_frame(asm, SC2)?;
        asm.alu_mi(AluOp::Add, &frame_mem(SC2, HITS_OFF), 1, Size::Q64)?;
    }
    asm.jmp_m(&slot)?;
    asm.bind(miss)?;
    // The table base in `rax` is dead on a miss.
    load_frame(asm, SC0)?;
    asm.alu_mi(AluOp::Add, &frame_mem(SC0, MISSES_OFF), 1, Size::Q64)?;
    Ok(())
}

/// The lookup half of the shadow-map probe: index the table with the target in `r11`, branch
/// to `miss` unless the slot's tag is exactly that PC, and return the operand of the slot's
/// entry, which a tag match proves is a live block ([crate::dispatch], "Empty slots").
///
/// The index is the PC's own bits (`pc & PC_MASK`, scaled by 4 to the 16-byte slot), so the
/// only work between the guest target and the host jump is one `and` and the slot's load.
fn emit_dispatch_slot(asm: &mut Assembler, miss: Label, state_base: bool) -> Result<Mem, T1Error> {
    asm.mov_rr(DISPATCH_INDEX, DISPATCH_TARGET)?;
    asm.alu_ri(AluOp::And, DISPATCH_INDEX, dispatch::PC_MASK)?;
    if state_base {
        // Swapped for an always-miss table by an interrupt request ([crate::kick]).
        asm.mov_rm(SC0, &Mem::base_disp(STATE, INDIRECT_BASE_OFF))?;
    } else {
        asm.mov_rm(SC0, &state_mem(DISPATCH_OFF))?;
    }
    let scale = 1u8 << (dispatch::SLOT_SHIFT - 2);
    let tag = Mem::base_disp(SC0, 0).index(DISPATCH_INDEX, scale)?;
    let entry = Mem::base_disp(SC0, dispatch::ENTRY_OFF).index(DISPATCH_INDEX, scale)?;
    asm.alu_rm(AluOp::Cmp, DISPATCH_TARGET, &tag)?;
    asm.jcc(X86Cond::Ne, miss)?;
    Ok(entry)
}

/// Whether blocks built with `config` run on the paired-call frame protocol: the root prologue
/// records the host stack pointer and pushes the root frame, and every epilogue restores the
/// stack pointer from the record. One predicate for every prologue and epilogue form, because
/// a chain may enter through one block's prologue and leave through another's epilogue.
fn pairing_frames(config: &T1Config) -> bool {
    config.call_pairing && config.chain && !config.single_step
}

/// Bytes of host stack one paired call uses: the guest link and the host return address.
const CALL_FRAME_BYTES: i32 = 16;

/// The link recorded in the root frame. Any value is correct (see [emit_root_call_frame]).
const ROOT_LINK: u64 = 0;

/// The tail of a root prologue under call pairing: record the host stack pointer for the
/// epilogue, set the paired-call limit, and push the *root frame*.
///
/// A paired call pushes `[guest link][host return address]`, and a paired `RET x30` returns
/// with a host `ret` when `x30` equals the link above the return address. A return that runs
/// with no paired call pending (the function was entered from the dispatcher, a chain or a
/// probe) compares against the root frame instead, whose return address is `pad`
/// ([emit_root_pad]): if the guest really returns to [`ROOT_LINK`], the pad leaves for the
/// dispatcher at exactly that PC, which is what the return's slow path would have done. So no
/// link value needs to be impossible, and the return needs no "is there a frame" test.
///
/// Clobbers `rax` and `rcx`, which are scratch at a root entry.
fn emit_root_call_frame(asm: &mut Assembler, pad: Label) -> Result<(), T1Error> {
    asm.mov_mr(&state_mem(HOST_SP_OFF), HReg::RSP)?;
    asm.lea(
        SC0,
        &Mem::base_disp(HReg::RSP, -(CALL_DEPTH as i32) * CALL_FRAME_BYTES),
    )?;
    asm.mov_mr(&state_mem(HOST_LIMIT_OFF), SC0)?;
    asm.mov_ri(SC1.with_size(Size::D32), ROOT_LINK as i64)?;
    asm.push_r(SC1)?;
    asm.lea_label(SC0, pad)?;
    asm.push_r(SC0)?;
    Ok(())
}

/// The root frame's return pad: a paired return matched [`ROOT_LINK`], so the guest continues
/// there. Leaves `CpuState::pc` and the exit code set; the caller places the jump to (or falls
/// into) the epilogue, which restores the host stack pointer.
fn emit_root_pad(asm: &mut Assembler) -> Result<(), T1Error> {
    asm.mov_mi(&pc_mem(), ROOT_LINK as i64, Size::Q64)?;
    asm.alu_rr(AluOp::Xor, HReg::EAX, HReg::EAX)?;
    Ok(())
}

/// Discard every paired-call frame still pending at an exit to the dispatcher (and the root
/// frame): the dispatcher continues from CpuState alone, so the host stack must be exactly as
/// the root prologue left it before the saved registers are popped.
fn emit_drop_call_frames(asm: &mut Assembler) -> Result<(), T1Error> {
    asm.mov_rm(HReg::RSP, &state_mem(HOST_SP_OFF))?;
    Ok(())
}

/// The push half of a paired call: branch to `full` when [`CALL_DEPTH`] frames are pending,
/// otherwise push the guest link held in `link`. The host `call` that follows completes the
/// frame, and its landing pad starts with [emit_pop_link].
fn emit_push_link(asm: &mut Assembler, link: HReg, full: Label) -> Result<(), T1Error> {
    asm.alu_rm(AluOp::Cmp, HReg::RSP, &state_mem(HOST_LIMIT_OFF))?;
    asm.jcc(X86Cond::Be, full)?;
    asm.push_r(link)?;
    Ok(())
}

/// The first instruction of a paired call's landing pad: the callee's host `ret` consumed the
/// return address, this drops the link under it. `lea` keeps EFLAGS.
fn emit_pop_link(asm: &mut Assembler) -> Result<(), T1Error> {
    asm.lea(HReg::RSP, &Mem::base_disp(HReg::RSP, 8))?;
    Ok(())
}

/// The shared out-of-line memory-thunk call of the native system memory template.
///
/// Entered with `call` from a site whose inline TLB probe missed: `r11` holds the guest VA,
/// `rax` the thunk request word, and `rcx`/`rdx` a store's payload. It runs the same sequence
/// the template used to inline (save the caller-saved homes and ABI pointers, call
/// [crate::helper::HelperContext]'s memory operation with the payload block on the host
/// stack) and returns with ZF set and a load's value(s) in `rcx`/`rdx` when the thunk
/// performed the access, or ZF clear when the instruction needs the helper. `r8`-`r11`,
/// `rdi` and `rsi` are preserved; `rax`, `rcx` and `rdx` are scratch.
fn emit_sys_mem_stub(asm: &mut Assembler, config: &T1Config) -> Result<(), T1Error> {
    const SAVED: [HReg; 6] = [
        HReg::R8,
        HReg::R9,
        HReg::R10,
        HReg::R11,
        HReg::RDI,
        HReg::RSI,
    ];
    let fp_trap = config.fp_trap_active();
    let fail = asm.label();
    for reg in SAVED {
        asm.push_r(reg)?;
    }
    asm.mov_rr(HReg::R10, HReg::RSP)?;
    asm.and_ri(HReg::RSP, -16)?;
    asm.alu_ri(AluOp::Sub, HReg::RSP, 32)?;
    asm.mov_mr(&Mem::base_disp(HReg::RSP, 16), HReg::R10)?;
    asm.mov_mr(&Mem::base_disp(HReg::RSP, 0), SC1)?;
    asm.mov_mr(&Mem::base_disp(HReg::RSP, 8), SC2)?;
    asm.mov_rr(HReg::R9, SC0)?;
    load_frame(asm, SC0)?;
    asm.mov_rm(SC0, &frame_mem(SC0, crate::call::HELPER_OFF))?;
    asm.test_rr(SC0, SC0)?;
    asm.jcc(X86Cond::E, fail)?;
    asm.mov_rm(
        HReg::RDI,
        &Mem::base_disp(SC0, crate::helper::PROBE_MEM_OFF),
    )?;
    asm.mov_rr(HReg::RDX, HReg::R9)?;
    asm.mov_rr(HReg::RSI, HReg::R11)?;
    asm.mov_rr(HReg::RCX, HReg::RSP)?;
    if fp_trap {
        crate::neon::emit_mxcsr_load(asm, crate::FP_HOST_MXCSR)?;
    }
    asm.call_m(&Mem::base_disp(SC0, crate::helper::MEMORY_OP_OFF))?;
    if fp_trap {
        crate::neon::emit_mxcsr_load(asm, crate::FP_TRAP_MXCSR)?;
    }
    asm.test_rr(HReg::RAX, HReg::RAX)?;
    asm.jcc(X86Cond::Ne, fail)?;
    asm.mov_rm(SC1, &Mem::base_disp(HReg::RSP, 0))?;
    asm.mov_rm(SC2, &Mem::base_disp(HReg::RSP, 8))?;
    asm.mov_rm(HReg::RSP, &Mem::base_disp(HReg::RSP, 16))?;
    for reg in SAVED.iter().rev() {
        asm.pop_r(*reg)?;
    }
    // ZF is still set from the status test: `mov` and `pop` keep EFLAGS.
    asm.ret()?;
    asm.bind(fail)?;
    asm.mov_rm(HReg::RSP, &Mem::base_disp(HReg::RSP, 16))?;
    for reg in SAVED.iter().rev() {
        asm.pop_r(*reg)?;
    }
    asm.mov_ri(SC0, 1)?;
    asm.test_rr(SC0, SC0)?;
    asm.ret()?;
    Ok(())
}

/// The shared out-of-line single-instruction helper call for system-mode blocks that run under
/// the full static home map.
///
/// Entered with `call`, `rdx` = guest PC, `rcx` = raw word and `rax` = helper kind, with the
/// guest flags parked in `CpuState::nzcv` (host form). It spills every static home, runs the
/// helper trampoline exactly like the inline sequence of [Compiler::emit_helper_call],
/// reloads every home and returns with ZF set on success. On a fault (or a missing
/// trampoline, recorded in the frame) the homes are reloaded too and it returns with ZF clear;
/// the site then leaves through its own `NextPc` exit at the instruction's PC.
fn emit_sys_helper_stub(asm: &mut Assembler, config: &T1Config) -> Result<(), T1Error> {
    let missing = asm.label();
    let fault = asm.label();
    let homes: Vec<(u8, HReg)> = config.register_map.mapped().collect();
    let sp_home = config.register_map.sp_home();
    for (guest, host) in &homes {
        asm.mov_mr(&x_mem(*guest), *host)?;
    }
    if let Some(host) = sp_home {
        asm.mov_mr(&sp_mem(), host)?;
    }
    // r8 (a spilled home) carries the kind; the conversion below clobbers eax.
    asm.mov_rr(HReg::R8, SC0)?;
    emit_nzcv_arm_from_host(asm)?;
    asm.mov_mr(&nzcv_mem(), HReg::EAX)?;
    load_frame(asm, SC0)?;
    asm.mov_rm(SC0, &frame_mem(SC0, crate::call::HELPER_STEP_OFF))?;
    asm.test_rr(SC0, SC0)?;
    asm.jcc(X86Cond::E, missing)?;
    asm.mov_rr(HReg::R11, HReg::RSP)?;
    asm.and_ri(HReg::RSP, -16)?;
    asm.push_r(HReg::R11)?;
    asm.push_r(HReg::RDI)?;
    asm.push_r(HReg::RSI)?;
    asm.push_r(HReg::R11)?;
    load_frame(asm, HReg::RSI)?;
    let fp_trap = config.fp_trap_active();
    if fp_trap {
        crate::neon::emit_mxcsr_load(asm, crate::FP_HOST_MXCSR)?;
    }
    asm.call_r(SC0)?;
    if fp_trap {
        crate::neon::emit_mxcsr_load(asm, crate::FP_TRAP_MXCSR)?;
    }
    asm.alu_ri(AluOp::Add, HReg::RSP, 8)?;
    asm.pop_r(HReg::RSI)?;
    asm.pop_r(HReg::RDI)?;
    asm.pop_r(HReg::R11)?;
    asm.mov_rr(HReg::RSP, HReg::R11)?;
    asm.mov_rr(HReg::R11, SC0)?;
    asm.mov_rm(HReg::EAX, &nzcv_mem())?;
    emit_nzcv_store_arm_as_host(asm)?;
    asm.mov_rr(SC0, HReg::R11)?;
    asm.test_rr(SC0, SC0)?;
    asm.jcc(X86Cond::Ne, fault)?;
    for (guest, host) in &homes {
        asm.mov_rm(*host, &x_mem(*guest))?;
    }
    if let Some(host) = sp_home {
        asm.mov_rm(host, &sp_mem())?;
    }
    // ZF is still set from the status test.
    asm.ret()?;
    asm.bind(missing)?;
    asm.mov_rm(HReg::EAX, &nzcv_mem())?;
    emit_nzcv_store_arm_as_host(asm)?;
    load_frame(asm, SC1)?;
    asm.mov_mi(
        &frame_mem(SC1, crate::call::HELPER_FAULT_OFF),
        crate::helper::FAULT_NO_CONTEXT as i64,
        Size::Q64,
    )?;
    asm.mov_mr(&frame_mem(SC1, crate::call::HELPER_FAULT_PC_OFF), SC2)?;
    asm.bind(fault)?;
    for (guest, host) in &homes {
        asm.mov_rm(*host, &x_mem(*guest))?;
    }
    if let Some(host) = sp_home {
        asm.mov_rm(host, &sp_mem())?;
    }
    asm.mov_ri(SC0, 1)?;
    asm.test_rr(SC0, SC0)?;
    asm.ret()?;
    Ok(())
}

impl HomeSequences {
    /// Build the prologue and epilogue for one (full) mask set.
    fn build(config: &T1Config, masks: HomeMasks) -> Result<HomeSequences, T1Error> {
        let mut asm = Assembler::with_capacity(128);
        for (guest, host) in config.register_map.mapped() {
            if masks.saved & (1u32 << guest) != 0 && home_is_callee_saved(host) {
                asm.push_r(host)?;
            }
        }
        if let Some(host) = config.register_map.sp_home()
            && masks.saved & (1u32 << 31) != 0
            && home_is_callee_saved(host)
        {
            asm.push_r(host)?;
        }
        for (guest, host) in config.register_map.mapped() {
            if masks.loads & (1u32 << guest) != 0 {
                asm.mov_rm(host, &x_mem(guest))?;
            }
        }
        if let Some(host) = config.register_map.sp_home()
            && masks.loads & (1u32 << 31) != 0
        {
            asm.mov_rm(host, &sp_mem())?;
        }
        let prologue = asm.finish()?.bytes().to_vec();

        // The shared prologue starts with the body-continuation handshake: the root entry just
        // called it, so the return address on top of the host stack is the body entry. Pop it
        // into a scratch register before pushing the saved homes (which must end up *below* the
        // Rust return address), then push it back and return to it after the loads.
        let mut asm = Assembler::with_capacity(128);
        if config.shared_home_sequences && config.chain {
            // The continuation goes in r11: it is outside HOME_HOSTS, so no register map can
            // load a guest home over it here, and the body only borrows r11 after the jump.
            asm.pop_r(HReg::R11)?;
        }
        for (guest, host) in config.register_map.mapped() {
            if masks.saved & (1u32 << guest) != 0 && home_is_callee_saved(host) {
                asm.push_r(host)?;
            }
        }
        if let Some(host) = config.register_map.sp_home()
            && masks.saved & (1u32 << 31) != 0
            && home_is_callee_saved(host)
        {
            asm.push_r(host)?;
        }
        for (guest, host) in config.register_map.mapped() {
            if masks.loads & (1u32 << guest) != 0 {
                asm.mov_rm(host, &x_mem(guest))?;
            }
        }
        if let Some(host) = config.register_map.sp_home()
            && masks.loads & (1u32 << 31) != 0
        {
            asm.mov_rm(host, &sp_mem())?;
        }
        // The shared prologue ends with the root call frame and the return to the body entry;
        // both are emitted into the blob below, where the frame's pad can sit next to the
        // epilogue it falls into.
        let shared_prologue = asm.finish()?.bytes().to_vec();

        let mut asm = Assembler::with_capacity(128);
        for (guest, host) in config.register_map.mapped() {
            if masks.stores & (1u32 << guest) != 0 {
                asm.mov_mr(&x_mem(guest), host)?;
            }
        }
        if let Some(host) = config.register_map.sp_home()
            && masks.stores & (1u32 << 31) != 0
        {
            asm.mov_mr(&sp_mem(), host)?;
        }
        if pairing_frames(config) {
            emit_drop_call_frames(&mut asm)?;
        }
        if let Some(host) = config.register_map.sp_home()
            && masks.saved & (1u32 << 31) != 0
            && home_is_callee_saved(host)
        {
            asm.pop_r(host)?;
        }
        let homes: Vec<(u8, HReg)> = config.register_map.mapped().collect();
        for (guest, host) in homes.iter().rev() {
            if masks.saved & (1u32 << guest) != 0 && home_is_callee_saved(*host) {
                asm.pop_r(*host)?;
            }
        }
        asm.ret()?;
        let epilogue = asm.finish()?.bytes().to_vec();
        let shared = if config.shared_home_sequences && config.chain {
            // One assembler for the whole blob so the stubs can jump to the epilogue with an
            // ordinary label instead of an absolute address.
            let mut asm = Assembler::with_capacity(256);
            asm.raw(&shared_prologue)?;
            let pad = asm.label();
            if pairing_frames(config) {
                emit_root_call_frame(&mut asm, pad)?;
            }
            // Push the body entry back and return to it: the push/ret pair balances the call the
            // root entry made (the return-address stack sees the matching return) and leaves the
            // saved homes below the Rust return address, exactly the layout the epilogue pops.
            asm.push_r(HReg::R11)?;
            asm.ret()?;
            // The root frame's pad falls into the epilogue.
            asm.bind(pad)?;
            if pairing_frames(config) {
                emit_root_pad(&mut asm)?;
            }
            let prologue_len = asm.len() as u32;
            let epilogue_label = asm.label();
            asm.bind(epilogue_label)?;
            asm.raw(&epilogue)?;
            let mut nextpc_stub = None;
            let mut indirect_stub = None;
            let mut indirect_miss_stub = None;
            if config.shared_exit_stubs {
                // The shared direct-exit stub: the site has already put the guest PC in `rcx`
                // and the exit code is `NextPc`.
                nextpc_stub = Some(asm.len() as u32);
                asm.mov_mr(&pc_mem(), SC1)?;
                asm.alu_rr(AluOp::Xor, HReg::EAX, HReg::EAX)?;
                asm.jmp(epilogue_label)?;
                // The shared indirect-exit stub: the site has already put the guest target in
                // `r11` and materialised NZCV.
                indirect_stub = Some(asm.len() as u32);
                emit_indirect_exit(
                    &mut asm,
                    config.indirect_dispatch && config.chain,
                    config.count_indirect_hits,
                    config.poll_indirect(),
                    epilogue_label,
                )?;
                indirect_miss_stub = Some(asm.len() as u32);
                emit_indirect_exit(&mut asm, false, false, false, epilogue_label)?;
            }
            // System mode only: the cold halves of the native memory template and of the
            // single-instruction helper call, shared by every site instead of inlined at each
            // (they were most of a translated kernel block's bytes). User-mode blobs are
            // unchanged.
            let mut sys_mem_stub = None;
            let mut sys_helper_stub = None;
            if config.system_mem {
                if config.system_mem_native {
                    sys_mem_stub = Some(asm.len() as u32);
                    emit_sys_mem_stub(&mut asm, config)?;
                }
                if config.helper_calls {
                    sys_helper_stub = Some(asm.len() as u32);
                    emit_sys_helper_stub(&mut asm, config)?;
                }
            }
            Some(SharedBlob {
                bytes: asm.finish()?.bytes().to_vec(),
                prologue_len,
                nextpc_stub,
                indirect_stub,
                indirect_miss_stub,
                sys_mem_stub,
                sys_helper_stub,
            })
        } else {
            None
        };
        Ok(HomeSequences {
            prologue,
            epilogue,
            shared,
        })
    }
}

/// Whether any instruction of a [T1Config::single_step] block can reach a helper call.
///
/// A helper call is opaque host code that observes and rewrites the whole architectural
/// register file, so the generated cold path spills every static home before it and reloads
/// them afterwards. A block that can take that path must therefore move the full home set,
/// while a block that cannot is free to move only what its own instruction touches.
fn block_reaches_helper(config: &T1Config, insts: &[Inst]) -> bool {
    if config.system_mem {
        // Under system memory every load/store either uses the native template (whose cold
        // path is the single-instruction helper) or the helper directly, and a covered
        // system-register access is a helper call too (its thunk observes and rewrites the
        // whole register file, so the block has to move the full home set around it).
        let sysreg = config.helper_sysreg && config.helper_calls && config.chain;
        return insts.iter().any(|inst| {
            matches!(inst.op, Op::LoadStore { .. } | Op::LoadStorePair { .. })
                || (config.helper_calls && config.chain && crate::helper::is_fp_simd(&inst.op))
                || (sysreg && crate::helper::is_system(&inst.op, inst.word))
                || (sysreg && crate::helper::is_exclusive(&inst.op, inst.word))
        });
    }
    helper_available(config)
        && insts
            .iter()
            .any(|inst| crate::helper::classify_system(&inst.op, inst.word).is_some())
}

/// Decide which homes one block really has to save, load and spill.
///
/// With chaining on, the answer is "all of them": every chained, paired and shadow-map edge
/// enters the successor's body entry, which by contract expects every static home to be live,
/// and the last block of a chain has to spill whatever any earlier block wrote, so a per-block
/// mask would be wrong. With chaining off a block is only ever entered at its root (one block
/// per [crate::T1::run_block]) and the prologue and epilogue are the same block's, so the masks
/// can follow what the block actually reads and writes:
///
/// * `loads`: a home read before the block writes it, in instruction order;
/// * `stores`: a home the block writes;
/// * `saved`: every home either of those two moves, because *loading* a home overwrites the
///   caller's host register just as writing it does.
fn home_masks(config: &T1Config, insts: &[Inst]) -> HomeMasks {
    let all = all_homes(config);
    // A system-memory block spills and reloads every home around each load/store helper call
    // (the helper may observe the whole CpuState), so it always moves the full home set even
    // with chaining off. [T1Config::single_step] is the one exception: its blocks are only ever
    // entered at the root, so a block that cannot reach a helper call moves exactly the homes
    // its instruction reads and writes.
    let precise = config.template_shapes
        && if config.single_step {
            !block_reaches_helper(config, insts)
        } else {
            !config.system_mem && !config.chain
        };
    if !precise {
        return all;
    }
    let mut loads = 0u32;
    let mut stores = 0u32;
    let mut written = 0u32;
    for inst in insts {
        let (reads, writes) = guest_effects(&inst.op);
        loads |= reads & !written;
        stores |= writes;
        written |= writes;
    }
    // A superblock side exit can leave before a later write, and the epilogue stores every
    // written home, so each home the block may store must hold the guest value from entry.
    if insts[..insts.len().saturating_sub(1)]
        .iter()
        .any(|inst| is_terminator(&inst.op))
    {
        loads |= stores;
    }
    let loads = loads & all.loads;
    let stores = stores & all.stores;
    HomeMasks {
        loads,
        stores,
        saved: loads | stores,
    }
}

/// One `jmp`/`call rel32` whose target is not a label inside the block.
///
/// The shared home sequences use one because their displacement depends on the block's cache
/// offset, which the assembler does not know; a pooled exit site uses one because its target is
/// a pool entry that is only allocated once the block compiled. Either way the emitter leaves a
/// zero displacement and [T1::compile_entry] fills it in once the allocation placed the block.
#[derive(Clone, Copy, Debug)]
struct ExternalJump {
    /// Byte offset of the `E9`/`E8` opcode inside the block.
    at: usize,
    /// Executable address the instruction must reach.
    target: ExternalTarget,
}

/// Where an [ExternalJump] must land.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ExternalTarget {
    /// A cache address that is already known, such as a shared home sequence.
    Addr(u32),
    /// The cold-stub pool entry of [CompiledBlock::pool_pending]`[index]`.
    Pool(u32),
}

/// What [T1::publish_compiled] records about a compiled block besides its bytes.
struct Published {
    entry_pc: u64,
    guest_bytes: u64,
    guest_words: u64,
    kind: BlockKind,
    call_target: Option<(u64, u32)>,
    own_need: FlagNeed,
    profile_exits: Vec<FlagExit>,
    /// The guest ranges of a region; `None` for an ordinary block.
    region: Option<Vec<(u64, u64)>>,
    /// The callees a region's paired calls embed.
    region_calls: Vec<u64>,
    /// The block's shared profile slot was taken when it was prepared ([CompileJob]).
    slot_reserved: bool,
}

/// What one compilation produced: the bytes and everything the caller publishes with them.
struct CompiledBlock {
    code: Code,
    sites: Vec<ChainSite>,
    cost: T1Stats,
    /// The byte breakdown behind `cost`'s size fields, for the block profile.
    bytes: BlockByteBreakdown,
    body_offset: usize,
    /// Per-guest-instruction byte spans, empty unless the profiler is on.
    spans: Vec<InstSpan>,
    /// Rel32 instructions that reach the shared home sequences or a pool entry, patched after
    /// allocation.
    external_jumps: Vec<ExternalJump>,
    /// Guest PCs that need a cold-stub pool entry, in creation order.
    pool_pending: Vec<u64>,
    /// Offset and length of the block-entry profile counter, when one was emitted.
    profile_region: Option<(usize, u8)>,
    /// Guest-memory fault sites: (host instruction offset, where it resumes, guest PC), sorted
    /// by instruction offset (see [Compiler::guest_access]).
    fault_sites: Vec<(u32, FaultResume, u64)>,
    /// The block loops inside itself (see [Compiler::inner_loop]).
    inner_loop: bool,
}

/// The decoded instructions a [`Compiler`] emits templates for.
///
/// A resident decode-cache entry is borrowed, so a cache hit costs no allocation; the kill
/// switch hands the freshly decoded list to the compiler by value.
enum InstList<'a> {
    /// The list lives in the decode cache for the duration of the compile.
    Borrowed(&'a [Inst]),
    /// The cache is disabled, so this compile owns the list.
    Owned(Vec<Inst>),
}

impl Deref for InstList<'_> {
    type Target = [Inst];

    fn deref(&self) -> &[Inst] {
        match self {
            InstList::Borrowed(insts) => insts,
            InstList::Owned(insts) => insts,
        }
    }
}

/// What one template does with a guest register, which is what decides a promotion.
///
/// The distinction is the cache's whole profit model. A *materialising* use needs the value
/// in a host register for more than one instruction (an address base, the source of a
/// store), so a cache slot saves the `mov` that would reload it. A *plain* use can take the
/// `CpuState` operand directly (`add rax, [rdi+off]`), which is one instruction with or
/// without the cache, so promoting there saves nothing and only adds a write-back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Use {
    /// The template needs the value in a host register: a slot saves an instruction.
    Materialise,
    /// The template can use the memory operand directly: a slot saves nothing.
    Plain,
}

/// One block being translated.
struct Compiler<'a> {
    /// The block-entry profile slot this block counts in, if a profile is being collected.
    profile_slot: Option<u32>,
    /// Other host threads count through the same table ([T1::share_entry_profile]).
    profile_shared: bool,
    asm: Assembler,
    config: &'a T1Config,
    insts: InstList<'a>,
    live_after: Vec<bool>,
    flags: Flags,
    /// How the guest flags are saved across a run of flag-clobbering instructions, or `None`
    /// when no save is active.
    flag_save: Option<FlagSave>,
    /// The parked bits a reader last unpacked into EFLAGS, and the instruction it did that
    /// for (see [Compiler::nzcv_synced]).
    flag_sync: Option<(FlagMask, usize)>,
    epilogue: Option<Label>,
    /// Guest registers with a host home, in push order, plus the SP home.
    homes: Vec<(u8, HReg)>,
    sp_home: Option<HReg>,
    /// Offset of the body entry (after the root prologue) within the block.
    body_offset: usize,
    /// Patchable exit sites emitted, relative to the block's first byte.
    sites: Vec<ChainSite>,
    /// Flag-work counters for this block.
    cost: T1Stats,
    /// This block's own live-in need, as the flag analysis answered it.
    ///
    /// Used for the parked entry: a direct edge has packed exactly these bits, so the
    /// terminating condition's test is a subset of them and the exit arms need no pack.
    own_need: FlagNeed,
    /// For each direct exit target, which flag bits that successor reads before writing them.
    ///
    /// Empty means "assume every successor reads all four", which is what chaining falls back
    /// to for indirect and unknown exits.
    successor_reads: Vec<(u64, FlagNeed)>,
    /// The direct callee this block may call through the host stack: its guest PC and published
    /// entry address.
    call_target: Option<(u64, u32)>,
    /// Whether to record one [`InstSpan`] per guest instruction.
    record_spans: bool,
    /// The recorded spans, when [`Compiler::record_spans`] is set.
    spans: Vec<InstSpan>,
    /// The block-local value cache: unmapped guest registers in caller-saved host registers.
    ///
    /// Empty (and every accessor takes the memory form) when [`T1Config::value_cache`] is off.
    values: ValueCache,
    /// Where the block's terminating `BR` goes right now, when its target is loaded from a
    /// constant address (a PLT thunk's GOT slot): see [loaded_branch_target].
    jump_hint: Option<u64>,
    /// The libc routine this block starts ([`T1Config::thunks`]): its host implementation is
    /// emitted in front of the first instruction ([Compiler::emit_thunk]).
    thunk: Option<rox_thunks::Thunk>,
    /// The current instruction's template may use the value cache (see [value_cache_safe]).
    vc_live: bool,
    /// Host registers (by number) the current instruction got a read handle on.
    vc_read_lock: u16,
    /// Host registers the current instruction wrote or must not be given out.
    vc_write_lock: u16,
    /// Guest registers the current instruction wrote through the cache interface.
    vc_written: u32,
    /// Guest registers whose slot the current instruction allocated for a write: until the
    /// template has written it, the slot holds no guest value.
    vc_fresh: u32,
    /// The current template must leave EFLAGS untouched (guest flags are live in EFLAGS and
    /// the template has a flag-free `lea` form, see [flag_free_form]).
    flag_free: bool,
    /// Loop-local homes of a self-loop block (see [Compiler::setup_loop_registers]).
    loop_regs: LoopRegs,
    /// The register assignment of a region plan, until the preheader installs it.
    region: Option<RegionMap>,
    /// The instruction list is a region ([T1::compile_region]), not a decoded block.
    region_mode: bool,
    /// Region mode: the region homes (guest-register mask) that may be dirty on the path
    /// being emitted, which is what leaving it stores. Everything outside a region.
    rdirty: u32,
    /// The region's blocks and edges, in region mode.
    cfg: Option<RegionCfg>,
    /// Region mode: the vector cache state at the loop head and at every label, when the
    /// region keeps a pinned set of guest vector registers resident in `xmm8`..`xmm15` for
    /// its whole body (all of them dirty, so any state on an in-region edge is compatible).
    vres: Option<crate::neon::VCache>,
    /// The exit being emitted must leave the region even if its target is a region block
    /// (the host vector registers no longer hold the resident set).
    leave_only: bool,
    /// Region mode: the translated callees of the region's `BL`s, with their entries.
    region_calls: Vec<(u64, u32)>,
    /// The block has a back edge that stays inside it (a loop head after the body entry), so
    /// its entry counter counts entries into the loop, not iterations.
    inner_loop: bool,
    /// [T1Config::poll_backedges]: the guest PC of the instruction whose exits are being
    /// emitted (an exit to a target at or below it is a backward edge and polls).
    poll_source: u64,
    /// [T1Config::poll_backedges]: the exit being emitted has already polled.
    poll_skip: bool,
    /// [T1Config::poll_backedges]: interrupted-poll labels to bind out of line as a jump to
    /// an existing slow arm (see [Compiler::redirect]).
    poll_redirects: Vec<(Label, Label)>,
    /// [T1Config::poll_entry]: the block's poll entry, right before its body entry.
    poll_entry_label: Option<Label>,
    /// [T1Config::poll_entry]: the poll entries of the callees this block's paired calls name,
    /// by guest PC (a backward call enters the callee there).
    call_polls: Vec<(u64, u32)>,
    /// First instruction of the straight-line run the current instruction is in: translation
    /// time knowledge about earlier instructions (a known constant) does not cross it.
    run_start: usize,
    /// Superblock side exits whose cold arms are emitted after the block's main exit.
    side_exits: Vec<SideExit>,
    /// The conditional branch at this instruction index may jump over the next instruction
    /// inside the block instead of leaving through a side exit (see [Compiler::skip_candidate]):
    /// the index and the skip target `pc + 8`.
    skip_arm: Option<(usize, u64)>,
    /// A skip jump waiting for its landing point after the skipped instruction.
    pending_skip: Option<PendingSkip>,
    /// The conditional branch at this instruction index may jump forward over several
    /// instructions inside the block (see [Compiler::hop_candidate]): the index, the target
    /// and the index of the landing instruction.
    hop_arm: Option<(usize, u64, usize)>,
    /// Hop jumps waiting for their landing instructions.
    hops: Vec<PendingHop>,
    /// The previous instruction left unconditionally (the end of an `if` arm inside a loop
    /// form): nothing falls through to the current one.
    dead_path: bool,
    /// Template cold paths moved after the block's exits (see [Compiler::defer_cold]).
    cold_chunks: Vec<ColdChunk>,
    /// The 32-byte constants of the SVE fast paths, placed after the cold chunks.
    sve_consts: crate::sve_fast::ConstPool,
    /// The vector length the SVE fast paths are specialised for: the effective VL of the state
    /// the block is translated under (a guard sends any other VL to the generic code).
    sve_vl: Option<crate::sve_fast::FastVl>,
    /// Some instruction reads the flags before the block's first flag write.
    entry_read: bool,
    /// The previous `rbit` already produced the following `clz`'s result.
    fused_clz: bool,
    /// One past the last `MOVK` that the `MOVZ`/`MOVN` before it already folded into its
    /// constant ([Compiler::emit_move_wide]); those `MOVK`s emit nothing.
    movk_fold_end: usize,
    /// The current CCMP decides the following `B.cond` by itself (see
    /// [Compiler::ccmp_branch_fusable]).
    ccmp_fuse: bool,
    /// The `B.cond` at this index tests the fused CCMP's result: ZF clear means taken.
    fused_branch: Option<usize>,
    /// The MSUB at this index is the remainder of the SDIV/UDIV just before it, which left it
    /// in RDX (see [Compiler::div_remainder_fusable]).
    div_rem: Option<usize>,
    /// While the fused branch is emitted: how its taken arms rebuild the CCMP's flags.
    ccmp_replay: Option<CcmpReplay>,
    /// The block unpacked NZCV into EFLAGS at its entry.
    restored_entry: bool,
    /// Index of the instruction currently being emitted, for the promotion hint.
    index: usize,
    /// The instruction after which `CpuState::z_stale` is known clear on the straight-line
    /// path (see [Compiler::emit_z_sync_check]).
    z_checked_at: Option<usize>,
    /// The Z registers (bit n = Zn) known current after the instruction `z_checked_at` names.
    z_fresh: u32,
    /// Which homes this block's prologue loads, its epilogue spills and its pushes cover.
    masks: HomeMasks,
    /// The block-local guest vector register cache ([crate::neon::VCache]).
    vcache: crate::neon::VCache,
    /// Host instructions that access guest memory directly, each with the label of the cold
    /// recovery stub a host fault there resumes at (see [Compiler::guest_access]).
    fault_sites: Vec<(Label, FaultTarget, u64)>,
    /// The recovery stubs emitted so far and the state each was emitted for: accesses with the
    /// same state share one (the guest PC lives in the fault-site table, not in the stub).
    fault_stubs: Vec<(FaultState, Label)>,
    /// A guest base register the current instruction has already advanced before its access
    /// (the pre-indexed home form), as `(host register, displacement)`: a recovery stub undoes
    /// it so the faulting instruction restarts from its original operands.
    fault_undo: Option<(HReg, i32)>,
    /// For a self-loop whose vector registers stay resident: the label after the loop-head
    /// preload, the guest PC the back edge targets, and the cache state at that label.
    loop_head: Option<(Label, u64, crate::neon::VCache)>,
    /// Pre-encoded prologue/epilogue for the full mask set, when the translator built them.
    home_sequences: Option<&'a HomeSequences>,
    /// The block ends in a BL or BLR, so it installs a return-context byte for its callee.
    call_site: Option<CallSite>,
    /// Absolute addresses of the shared home sequences, when this block must use them.
    ///
    /// Set only when chaining is on and every mask is the full home set, which is exactly when
    /// the shared prologue and epilogue describe this block.
    shared_home: Option<SharedHome>,
    /// Rel32 instructions that reach those sequences (or a pool entry), patched once the block
    /// is placed.
    external_jumps: Vec<ExternalJump>,
    /// The cold-stub pool this block may use, when the cache has the shared stubs.
    ///
    /// The entries are installed by [T1::install_pool_entries] after the block compiled, so a
    /// refusal creates nothing; a PC that is not in the pool yet is recorded in
    /// [`Compiler::pool_pending`] and its site's jump names the pending index.
    pool: Option<&'a StubPool>,
    /// Guest PCs that need a new pool entry, in creation order.
    pool_pending: Vec<u64>,
    /// Whether the block has emitted at least one exit path.
    ///
    /// The epilogue label used to be the proxy for this; with a shared epilogue there is no
    /// label, so the terminator fall-through check needs an explicit bit.
    exited: bool,
    /// Byte accounting of this block for the code-density profile.
    code: BlockByteBreakdown,
    /// Nesting depth of the exit-path capture: only the outermost exit counts its bytes.
    exit_depth: u32,
    /// `asm.len()` at the start of the outermost exit capture.
    exit_start: usize,
}

/// Where a block's bytes went, for the density profile.
///
/// The categories are disjoint: the prologue is captured as a whole, an exit path is captured
/// from its first instruction to its last (nested exits do not count twice), and the epilogue
/// is captured on its own. The templates are whatever neither of them covers.
#[derive(Clone, Copy, Default, Debug)]
struct BlockByteBreakdown {
    /// Root prologue bytes.
    prologue: u32,
    /// Every exit path's bytes.
    exit: u32,
    /// The flag-pack part of `exit`.
    flag: u32,
    /// The cold-stub part of `exit`.
    stub: u32,
    /// The chain-alignment nops inside `exit`.
    align: u32,
    /// Per-block epilogue bytes.
    epilogue: u32,
}

/// Pack canonical EFLAGS (CF = `!C`) into `CpuState::nzcv`: `lahf; seto al; mov [nzcv], ax`.
///
/// AH = SF ZF 0 AF 0 PF 1 CF and AL = OF is exactly the host form of the tuple (see
/// [`crate::abi::nzcv_to_host`]), so a pack is three instructions whatever its successor
/// reads, and it writes every bit with its true value. EFLAGS are not modified.
fn emit_pack(asm: &mut Assembler) -> Result<(), T1Error> {
    asm.raw(LAHF)?;
    asm.setcc(X86Cond::O, HReg::EAX.with_size(Size::B8))?;
    asm.mov_mr(&nzcv_mem(), HReg::EAX.with_size(Size::W16))?;
    Ok(())
}

/// A template's cold code cut out of the hot path, with the external jumps and chain sites
/// inside it (offsets relative to the chunk).
struct ColdChunk {
    code: rox_asm::Chunk,
    external_jumps: Vec<ExternalJump>,
    sites: Vec<ChainSite>,
}

/// What a call site needs to know about its own continuation at translation time.
#[derive(Clone, Copy, Debug)]
struct CallSite {
    /// What byte the site installs for its callee; see [CallKind].
    kind: CallKind,
}

impl<'a> Compiler<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        config: &'a T1Config,
        insts: InstList<'a>,
        own_need: FlagNeed,
        successor_reads: Vec<(u64, FlagNeed)>,
        call_target: Option<(u64, u32)>,
        call_site: Option<CallSite>,
        record_spans: bool,
        home_sequences: Option<&'a HomeSequences>,
        shared_home: Option<SharedHome>,
        pool: Option<&'a StubPool>,
    ) -> Compiler<'a> {
        let mut homes: Vec<(u8, HReg)> = Vec::new();
        for (guest, host) in config.register_map.mapped() {
            homes.push((guest, host));
        }
        let masks = home_masks(config, &insts);
        Compiler {
            profile_slot: None,
            profile_shared: false,
            values: ValueCache::new(config.value_cache, &config.register_map),
            jump_hint: None,
            thunk: None,
            vc_live: false,
            vc_read_lock: 0,
            vc_write_lock: 0,
            vc_written: 0,
            vc_fresh: 0,
            flag_free: false,
            loop_regs: LoopRegs::default(),
            region: None,
            region_mode: false,
            rdirty: u32::MAX,
            cfg: None,
            vres: None,
            leave_only: false,
            region_calls: Vec::new(),
            inner_loop: false,
            poll_source: 0,
            poll_skip: false,
            poll_redirects: Vec::new(),
            poll_entry_label: None,
            call_polls: Vec::new(),
            run_start: 0,
            side_exits: Vec::new(),
            skip_arm: None,
            pending_skip: None,
            hop_arm: None,
            hops: Vec::new(),
            dead_path: false,
            cold_chunks: Vec::new(),
            sve_consts: crate::sve_fast::ConstPool::default(),
            sve_vl: None,
            entry_read: false,
            fused_clz: false,
            movk_fold_end: 0,
            ccmp_fuse: false,
            fused_branch: None,
            div_rem: None,
            ccmp_replay: None,
            restored_entry: false,
            index: 0,
            z_checked_at: None,
            z_fresh: 0,
            asm: Assembler::with_capacity(256),
            config,
            insts,
            live_after: Vec::new(),
            flags: Flags::Dead,
            flag_save: None,
            flag_sync: None,
            epilogue: None,
            homes,
            sp_home: config.register_map.sp_home(),
            body_offset: 0,
            sites: Vec::with_capacity(4),
            cost: T1Stats::default(),
            own_need,
            successor_reads,
            call_target,
            call_site,
            record_spans,
            spans: Vec::new(),
            masks,
            vcache: crate::neon::VCache::new(vcache_enabled(config))
                .with_z_alias(config.neon_z_alias)
                .with_fp_shortcuts(config.fp_no_flags, config.fp_host_nan)
                .with_fp_trap(config.fp_trap_active()),
            fault_sites: Vec::new(),
            fault_stubs: Vec::new(),
            fault_undo: None,
            loop_head: None,
            home_sequences,
            shared_home,
            external_jumps: Vec::new(),
            pool,
            pool_pending: Vec::new(),
            exited: false,
            code: BlockByteBreakdown::default(),
            exit_depth: 0,
            exit_start: 0,
        }
    }

    /// Open an exit-path byte capture, if this is the outermost one.
    fn exit_begin(&mut self) {
        if self.exit_depth == 0 {
            self.exit_start = self.asm.len();
        }
        self.exit_depth += 1;
    }

    /// Close an exit-path byte capture and account for it at the outermost level.
    fn exit_end(&mut self) {
        self.exit_depth -= 1;
        if self.exit_depth == 0 {
            self.code.exit += (self.asm.len() - self.exit_start) as u32;
        }
    }

    /// Whether this compiler emits host call/return pairing (requires chaining).
    fn pairing(&self) -> bool {
        self.config.call_pairing && self.chainable()
    }

    /// Whether an edge may enter this block's body entry instead of its root prologue.
    ///
    /// A [T1Config::single_step] block is never entered anywhere but its root: its prologue
    /// and epilogue move only the homes its own instruction touches, so a chained or probed
    /// entry that skipped the prologue would run it against a partially loaded register file.
    fn chainable(&self) -> bool {
        self.config.chain && !self.config.single_step
    }

    /// Whether this compiler emits shadow-map probes at indirect exits.
    fn indirect(&self) -> bool {
        self.config.indirect_dispatch && self.chainable()
    }

    /// Whether this compiler makes a trusted return's pack conditional on the frame's
    /// return-context byte.
    fn call_site_flags(&self) -> bool {
        self.config.call_site_flags && flags_analysis_on(self.config)
    }

    /// [T1Config::abi_return_flags] under a policy where the flag analysis runs.
    fn abi_returns(&self) -> bool {
        self.config.abi_return_flags && flags_analysis_on(self.config)
    }

    /// [T1Config::abi_call_flags] under a policy where the flag analysis runs.
    fn abi_calls(&self) -> bool {
        self.config.abi_call_flags && flags_analysis_on(self.config)
    }

    /// What byte this block's call installs, when it ends in a `BL`/`BLR`.
    ///
    /// A block with no known continuation (impossible for a translated `BL`/`BLR`, which always
    /// knows `pc + 4`) is conservative.
    fn call_site_kind(&self) -> CallKind {
        self.call_site
            .map(|site| site.kind)
            .unwrap_or(CallKind::Live)
    }

    /// Emit the whole block and return its machine code, its patchable exit sites, its flag
    /// counters and the offset of its body entry.
    ///
    /// The body entry is the address a chained jump, a paired BL and a shadow-map probe must
    /// use: it skips the root prologue, which is only for [crate::T1::run_block]. Every block
    /// therefore has two entries into the same body:
    ///
    /// * the root entry (the first byte of the block) saves the callee-saved host registers on
    ///   the host stack and loads the guest homes from CpuState;
    /// * the body entry (after that prologue) assumes the homes are already live, which is true
    ///   for every edge inside one invocation.
    fn compile(mut self, entry_pc: u64) -> Result<CompiledBlock, T1Error> {
        if self.config.poll_entries() {
            self.poll_entry_label = Some(self.asm.label());
        }
        let prologue_start = self.asm.len();
        self.emit_home_prologue()?;
        self.code.prologue = (self.asm.len() - prologue_start) as u32;
        if self.config.layout_pad != 0 && self.chainable() {
            let mut pad = [0u8; 255];
            let pad = &mut pad[..self.config.layout_pad as usize];
            fill_nops(pad);
            self.asm.raw(pad)?;
        }
        // [T1Config::poll_entry]: the poll entry, which backward edges enter. The root
        // prologue falls through it (its dispatcher has just checked the byte anyway).
        let entry_poll = match self.poll_entry_label {
            Some(label) => {
                self.asm.bind(label)?;
                let start = self.asm.len();
                let out = self.emit_poll_check()?;
                debug_assert_eq!(self.asm.len() - start, POLL_ENTRY_BYTES as usize);
                Some(out)
            }
            None => None,
        };
        self.body_offset = self.asm.len();
        // Count the entry in the block-entry profile (see [T1::enable_entry_profile]). EFLAGS
        // and the scratch registers are dead at every body entry (the retired-instruction check
        // below relies on the same), and the region is patched into a short jump over itself
        // when the profile ends, so it costs nothing afterwards.
        let mut profile_region = None;
        let profile_stop = match self.profile_slot {
            Some(slot) => {
                let start = self.asm.len();
                let stop = self.asm.label();
                load_frame(&mut self.asm, SC0)?;
                self.asm.mov_rm(SC0, &frame_mem(SC0, PROFILE_OFF))?;
                self.asm.alu_mi(
                    AluOp::Add,
                    &Mem::base_disp(SC0, 8 + 8 * slot as i32),
                    1,
                    Size::Q64,
                )?;
                if self.profile_shared {
                    // The budget of the table is the one word whose value matters exactly:
                    // the translator stores it when a window opens or ends, and a plain
                    // read-modify-write on another thread could write a spent budget back
                    // over that store, after which every profiled block would leave at
                    // once, for good. A locked decrement would be safe, but it costs about
                    // twenty cycles per block entry and every thread writes the same cache
                    // line. So each thread charges its entries to a word of its own
                    // ([CallFrame::profile_budget]), which its dispatcher refills from the
                    // table's budget a batch at a time ([RunParams::profile_take]).
                    load_frame(&mut self.asm, SC0)?;
                    self.asm.mov_rm(SC0, &frame_mem(SC0, PROFILE_BUDGET_OFF))?;
                }
                self.asm
                    .alu_mi(AluOp::Sub, &Mem::base_disp(SC0, 0), 1, Size::Q64)?;
                self.asm.jcc(X86Cond::S, stop)?;
                let len = self.asm.len() - start;
                profile_region = Some((
                    start,
                    u8::try_from(len)
                        .map_err(|_| T1Error::CacheImage("profile counter region too long"))?,
                ));
                Some(stop)
            }
            None => None,
        };
        // Every body entry (root, chained, paired or shadow-map) passes this point exactly
        // once per executed block, so it is the one place that can charge the block's guest
        // instructions to an enclosing system dispatcher and enforce the invocation's limit.
        // The check happens before any of the block's own code runs; an over-limit entry
        // leaves the counter and the current-block fields untouched and exits at the block's
        // PC, so the dispatcher can run it with a fresh budget and no instruction is counted
        // twice.
        // Parallel guest threads: one byte load per body entry. A sibling host thread sets
        // `CpuState::interrupt` to make this chain return at the next block boundary.
        let interrupt_exit = if self.config.poll_interrupt {
            self.asm.alu_mi(
                AluOp::Cmp,
                &Mem::base_disp(STATE, INTERRUPT_OFF),
                0,
                Size::B8,
            )?;
            let over = self.asm.label();
            self.asm.jcc(X86Cond::Ne, over)?;
            Some(over)
        } else {
            None
        };
        let limit_exit = if self.config.count_retired {
            let insns = self.insts.len() as i64;
            // The scratch registers are dead at a body entry; `rdx` holds the frame.
            load_frame(&mut self.asm, SC2)?;
            self.asm.mov_rm(SC0, &frame_mem(SC2, RETIRED_OFF))?;
            self.asm.alu_ri(AluOp::Add, SC0, insns)?;
            self.asm
                .alu_rm(AluOp::Cmp, SC0, &frame_mem(SC2, LIMIT_OFF))?;
            let over = self.asm.label();
            self.asm.jcc(X86Cond::A, over)?;
            self.asm.mov_mr(&frame_mem(SC2, RETIRED_OFF), SC0)?;
            self.asm.mov_ri(SC1, entry_pc as i64)?;
            self.asm.mov_mr(&frame_mem(SC2, CURRENT_PC_OFF), SC1)?;
            self.asm.mov_ri(SC1, insns)?;
            self.asm.mov_mr(&frame_mem(SC2, CURRENT_INSNS_OFF), SC1)?;
            Some(over)
        } else {
            None
        };
        // Whether the flags at the *end* of the block must be correct in EFLAGS. A block that
        // never reads and never writes the flags is a pass-through: the architectural NZCV is
        // already in CpuState and stays there, so the block neither restores it at entry nor
        // materialises it at exit, and it does not have to protect the flags it never reads.
        // The successor analysis still makes its predecessors materialise when a flag reader
        // is reachable beyond it, so the pass-through copies a value that is already correct.
        let touches = self.strict() && self.block_touches_flags();
        let live_end = touches && self.end_needs_flags();
        self.live_after = liveness(&self.insts, live_end);
        if self.cfg.is_some() {
            self.region_flag_liveness(touches);
        }
        // A superblock side exit hands the flags to a successor the linear liveness cannot see,
        // so they are live up to every mid-block branch whose target reads them.
        if touches && self.cfg.is_none() {
            let last = self.insts.len() - 1;
            let mut live = false;
            for index in (0..last).rev() {
                if let Op::CondBranch { target, .. }
                | Op::CompareBranch { target, .. }
                | Op::TestBranch { target, .. } = self.insts[index].op
                {
                    // The arm that leaves: the target in a superblock; in a region trace the
                    // taken arm may be the one that continues.
                    let side = if target == self.insts[index + 1].addr {
                        self.insts[index].addr.wrapping_add(4)
                    } else {
                        target
                    };
                    if !self.successor_reads(side).is_never() {
                        live = true;
                    }
                }
                // An unconditional branch inside a loop-form block (the end of an `if` arm)
                // leaves to its target, not to the next instruction of the list.
                if let Op::Branch { target } = self.insts[index].op {
                    live = !self.successor_reads(target).is_never();
                }
                if live {
                    self.live_after[index] = true;
                }
                let op = self.insts[index].op;
                if sets_flags(&op) && !uses_flags(&op) && !is_terminator(&op) {
                    live = false;
                }
            }
        }
        let mut entry_read = false;
        for inst in self.insts.iter() {
            if uses_flags(&inst.op) {
                entry_read = true;
                break;
            }
            if sets_flags(&inst.op) {
                break;
            }
        }
        self.entry_read = entry_read;
        if self.live_in() && !entry_read {
            // Only superblock side exits taken before the first flag write see the entry
            // flags, and they leave through ordinary exits: CpuState already holds the tuple
            // the predecessor packed for this block, so it stays parked.
            self.flags = Flags::Parked(self.own_need.mask());
        } else if self.live_in() {
            if self.direct_entry() && self.parked_self_loop(entry_pc) {
                // A self-loop decided from the parked tuple would pack the flags for its own
                // entry on every back-edge. Unpack once here instead and let the back-edge carry
                // them in EFLAGS (see `setup_loop_registers`). Bits outside the parked mask were
                // packed as zero and nothing reads them before writing them.
                self.emit_restore_flags()?;
                self.flags = Flags::Eflags(FlagKind::Sub);
                self.restored_entry = true;
            } else if self.direct_entry() {
                // The flags are only needed by the terminating condition, and `CpuState::nzcv`
                // already holds them: park instead of unpacking the tuple into EFLAGS, and the
                // block neither writes them back at its exits nor loses them on the way. The
                // mask is this block's live-in need, which the caller queried: the predecessor
                // packed exactly those bits and the direct condition tests a subset of them.
                let last = self.insts.len() - 1;
                if let Op::CondBranch { cond, .. } = self.insts[last].op
                    && !self.insts[..last].iter().any(|inst| sets_flags(&inst.op))
                {
                    debug_assert!(
                        self.own_need.mask().contains(FlagMask::of_cond(cond)),
                        "parked entry {} cannot decide {:?}",
                        self.own_need.mask().name(),
                        cond
                    );
                }
                self.flags = Flags::Parked(self.own_need.mask());
                self.cost.direct_entries += 1;
            } else {
                // The block unpacks the whole tuple into EFLAGS, so it needs all four bits;
                // the analysis answers a full need for exactly this shape.
                debug_assert!(
                    self.region_mode || self.own_need.mask() == FlagMask::ALL,
                    "DIAG entry={entry_pc:#x} own={} insts={:?}",
                    self.own_need.mask().name(),
                    self.insts
                        .iter()
                        .map(|i| op_name(&i.op))
                        .collect::<Vec<_>>()
                );
                self.emit_restore_flags()?;
                self.flags = Flags::Eflags(FlagKind::Sub);
                self.restored_entry = true;
            }
        } else {
            self.flags = Flags::Dead;
        }
        // `xmm4`..`xmm7` become vector-cache slots when no template of the block uses them
        // as temporaries (FP-heavy loops are mostly arithmetic, compares and loads).
        let low = self.vcache.enabled()
            && self
                .insts
                .iter()
                .all(|inst| self.native_neon(inst).is_none_or(|native| native.lean()));
        self.vcache.set_low(low);
        match self.region.take() {
            Some(map) => self.setup_region_registers(entry_pc, map)?,
            None => self.setup_loop_registers(entry_pc)?,
        }
        self.emit_body()?;
        let last = self.insts[self.insts.len() - 1];
        if crate::helper::needs_machine_turn(&last.op, last.word)
            && self.helper_kind(&last).is_some()
        {
            // The block ends on a system instruction the dispatcher must observe before the next
            // guest instruction (a regime republish, a TLBI/cache invalidation, an idle wait).
            // The exit is deliberately *not* a chain site: a chained successor would run the
            // next instruction before the dispatcher applied the effect, which is exactly the
            // ordering the helper exists to preserve.
            self.emit_machine_turn_exit(last.addr.wrapping_add(4))?;
        } else if !is_terminator(&last.op) {
            self.emit_exit(last.addr.wrapping_add(4), EXIT_NEXT_PC)?;
        } else if !self.exited && self.sites.is_empty() {
            // A terminator that emitted no exit path (a hint at the very end) still needs one.
            self.emit_exit(entry_pc, EXIT_NEXT_PC)?;
        }
        self.emit_side_exits()?;
        self.emit_cold_chunks()?;
        self.sve_consts.emit(&mut self.asm)?;
        let epilogue_start = self.asm.len();
        self.emit_epilogue()?;
        self.code.epilogue = (self.asm.len() - epilogue_start) as u32;
        // The over-limit body entry: no instruction of the current block ran, every home is
        // still live, and the architectural NZCV is the value the predecessor materialised.
        // A plain cold path writes the block's own PC and returns to the dispatcher.
        // The profile budget ran out: leave at this block's own PC with nothing executed, so the
        // dispatcher can act on the profile and re-enter the block.
        if let Some(stop) = profile_stop {
            self.asm.bind(stop)?;
            self.exit_begin();
            self.asm.mov_ri(SC0, entry_pc as i64)?;
            self.asm.mov_mr(&pc_mem(), SC0)?;
            self.asm.mov_ri(HReg::EAX, EXIT_NEXT_PC as i64)?;
            self.jmp_epilogue()?;
            self.exit_end();
        }
        if let Some(over) = interrupt_exit {
            self.asm.bind(over)?;
            self.exit_begin();
            self.asm.mov_ri(SC0, entry_pc as i64)?;
            self.asm.mov_mr(&pc_mem(), SC0)?;
            self.asm.mov_ri(HReg::EAX, EXIT_NEXT_PC as i64)?;
            self.jmp_epilogue()?;
            self.exit_end();
        }
        if let Some(over) = limit_exit {
            self.asm.bind(over)?;
            self.exit_begin();
            self.asm.mov_ri(SC0, entry_pc as i64)?;
            self.asm.mov_mr(&pc_mem(), SC0)?;
            self.asm.mov_ri(HReg::EAX, EXIT_NEXT_PC as i64)?;
            self.jmp_epilogue()?;
            self.exit_end();
        }
        if let Some(out) = entry_poll {
            // The poll entry's interrupted path: nothing of this block ran, so it is the cold
            // half of a direct exit to the block's own PC (the pool entry when there is one).
            self.asm.bind(out)?;
            self.exit_begin();
            if let Some(target) = self.emit_exit_stub(entry_pc, EXIT_NEXT_PC)? {
                let at = self.asm.len();
                self.asm.raw(&[0xE9, 0, 0, 0, 0])?;
                self.external_jumps.push(ExternalJump { at, target });
            }
            self.exit_end();
        }
        let code = self.code;
        self.cost.prologue_bytes += u64::from(code.prologue);
        self.cost.exit_bytes += u64::from(code.exit);
        self.cost.flag_bytes += u64::from(code.flag);
        self.cost.stub_bytes += u64::from(code.stub);
        self.cost.align_bytes += u64::from(code.align);
        self.cost.epilogue_bytes += u64::from(code.epilogue);
        let sites = core::mem::take(&mut self.sites);
        let spans = core::mem::take(&mut self.spans);
        let mut fault_sites = Vec::with_capacity(self.fault_sites.len());
        for (site, target, pc) in core::mem::take(&mut self.fault_sites) {
            let resume = match target {
                FaultTarget::Stub(label)
                | FaultTarget::Inline(label)
                | FaultTarget::InlineLeave(label) => {
                    self.asm.label_offset(label).map(FaultResume::Block)
                }
                FaultTarget::Epilogue => match self.shared_home {
                    Some(shared) if self.shared_epilogue() => {
                        Some(FaultResume::Cache(shared.epilogue))
                    }
                    _ => self
                        .epilogue
                        .and_then(|label| self.asm.label_offset(label))
                        .map(FaultResume::Block),
                },
            };
            let inside = u32::from(matches!(target, FaultTarget::InlineLeave(_)));
            match (self.asm.label_offset(site), resume) {
                (Some(site), Some(resume)) => fault_sites.push((site + inside, resume, pc)),
                _ => return Err(T1Error::CacheImage("unbound guest-memory fault site")),
            }
        }
        fault_sites.sort_unstable_by_key(|&(site, _, _)| site);
        self.cost.fault_sites += fault_sites.len() as u64;
        Ok(CompiledBlock {
            inner_loop: self.inner_loop,
            fault_sites,
            code: self.asm.finish()?,
            sites,
            cost: self.cost,
            bytes: code,
            body_offset: self.body_offset,
            spans,
            external_jumps: core::mem::take(&mut self.external_jumps),
            pool_pending: core::mem::take(&mut self.pool_pending),
            profile_region,
        })
    }

    /// Flag liveness over a region's control flow: `live_after` per instruction and the
    /// liveness at each block entry.
    ///
    /// An edge that stays in the region asks the target block; an edge that leaves asks the
    /// flag analysis about its successor, as a block exit does. The back edge also keeps the
    /// flags alive whenever the head's own live-in need (which decides what that edge packs)
    /// is not empty.
    fn region_flag_liveness(&mut self, touches: bool) {
        let Some(cfg) = self.cfg.as_ref() else {
            return;
        };
        let blocks = cfg.starts.len();
        let mut live_in = alloc::vec![false; blocks];
        let mut live_after = alloc::vec![false; self.insts.len()];
        if touches {
            // A template outside the plain integer set may observe the tuple, as in a block.
            let opaque = self
                .insts
                .iter()
                .any(|inst| !loop_safe(&inst.op) && !is_terminator(&inst.op));
            loop {
                let mut changed = false;
                for block in (0..blocks).rev() {
                    let start = cfg.starts[block];
                    let end = cfg
                        .starts
                        .get(block + 1)
                        .copied()
                        .unwrap_or(self.insts.len());
                    // A terminator that can leave for an unknown successor (an indirect
                    // branch, a failed guard) hands the whole tuple over. A paired call hands
                    // over what its callee reads ([Compiler::emit_region_call] packs exactly
                    // that); a callee that may return with the caller's flags untouched
                    // answers caller-conditional, which is not never, and the continuation
                    // is a successor below.
                    let mut live = match cfg.ends[block] {
                        RegionEnd::Leave | RegionEnd::Guard(_) => true,
                        RegionEnd::Call => match self.insts[end - 1].op {
                            Op::BranchLink { target } => !self.successor_reads(target).is_never(),
                            _ => true,
                        },
                        _ => false,
                    };
                    for pc in cfg.succs[block].into_iter().flatten() {
                        let next =
                            block + 1 < blocks && cfg.falls[block] && cfg.pcs[block + 1] == pc;
                        live |= if pc == cfg.pcs[0] {
                            live_in[0] || !self.successor_reads(pc).is_never()
                        } else if next {
                            live_in[block + 1]
                        } else if let Some(target) = cfg.label_block(pc) {
                            live_in[target]
                        } else {
                            opaque || !self.successor_reads(pc).is_never()
                        };
                    }
                    for index in (start..end).rev() {
                        live_after[index] = live;
                        let op = self.insts[index].op;
                        live = uses_flags(&op) || (live && !sets_flags(&op));
                    }
                    if live != live_in[block] {
                        live_in[block] = live;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        self.live_after = live_after;
        if let Some(cfg) = self.cfg.as_mut() {
            cfg.flag_live = live_in;
        }
    }

    /// Bring the flags to the state every edge into label block `block` establishes: no
    /// pending flag save, and the tuple parked in `CpuState::nzcv` when flags are live there.
    fn settle_for_label(&mut self, block: usize) -> Result<(), T1Error> {
        if let Some(save) = self.flag_save {
            self.restore_flag_save(save)?;
        }
        if self.cfg.as_ref().is_some_and(|cfg| cfg.flag_live[block]) {
            self.park()?;
        }
        Ok(())
    }

    /// How the current instruction ends its region block ([RegionEnd::Plain] outside a region
    /// and for every instruction that is not a block's last).
    fn region_end(&self) -> RegionEnd {
        self.cfg
            .as_ref()
            .map_or(RegionEnd::Plain, |cfg| cfg.end_at(self.index))
    }

    /// Whether instruction `index` is a call or indirect branch the region continues after
    /// (inlined, resumed or guarded), so resident vector registers survive it.
    fn region_keeps_vregs(&self, index: usize) -> bool {
        self.cfg.as_ref().is_some_and(|cfg| {
            matches!(
                cfg.end_at(index),
                RegionEnd::Call | RegionEnd::Inline | RegionEnd::Guard(_) | RegionEnd::Return(_)
            )
        })
    }

    /// The published entry of the callee at `target`, when this block may pair a call to it.
    fn paired_entry(&self, target: u64) -> Option<u32> {
        if !self.pairing() {
            return None;
        }
        self.call_target
            .into_iter()
            .chain(self.region_calls.iter().copied())
            .find(|&(pc, _)| pc == target)
            .map(|(_, entry)| entry)
    }

    /// Re-establish the region map after code that ran under the static one (the landing pad
    /// of a call inside the region): the preheader's moves again, and the resident vector
    /// registers reloaded.
    fn reenter_region(&mut self, want: u32) -> Result<(), T1Error> {
        for i in 0..self.loop_regs.borrowed.len() {
            let (guest, host) = self.loop_regs.borrowed[i];
            self.asm.mov_mr(&guest_slot(guest), host)?;
        }
        for i in 0..self.loop_regs.promoted.len() {
            let (guest, host, _) = self.loop_regs.promoted[i];
            if guest >= 32 || want & (1 << guest) != 0 {
                self.asm.mov_rm(host, &guest_slot(guest))?;
            }
        }
        self.loop_regs.released = false;
        if let Some(resident) = self.vres {
            self.vcache = resident;
            let mut reload = resident;
            reload.reload_all(&mut self.asm)?;
        }
        Ok(())
    }

    /// A `BL` inside a region, executed as a real paired call ([RegionEnd::Call]).
    ///
    /// The sequence is [Compiler::emit_paired_call]'s, with the region map handed back before
    /// the call and re-established in the landing pad, after which the region continues at
    /// `pc + 4`. The return-stack-full arm is a cold exit to the callee. A callee that does
    /// not return through the host stack (its `x30` changed, its `RET` took the slow path)
    /// never reaches the landing pad: the dispatcher continues at `pc + 4` in T1 code.
    fn emit_region_call(&mut self, inst: &Inst, target: u64) -> Result<(), T1Error> {
        // Recursion: the callee is this region, entered at its own body entry (the preheader).
        let own = target == self.loop_regs.entry_pc && self.region_mode && self.pairing();
        let entry = match self.paired_entry(target) {
            Some(entry) => Some(entry),
            None if own => None,
            None => return Err(unsupported(inst)),
        };
        self.cost.call_sites += 1;
        self.flush_resident_vregs()?;
        self.flush_values()?;
        let continuation = inst.addr.wrapping_add(4);
        self.prepare_exit_flags(self.successor_reads(target))?;
        let link = SC0;
        self.asm.mov_ri(link, continuation as i64)?;
        self.writeback_zr(LR, link)?;
        let full = self.asm.label();
        // A backward call polls; the interrupted path is the cold exit to the callee. Under
        // [T1Config::poll_entry] the call enters the callee's poll entry instead.
        let link_poll = self.call_links_poll(target);
        if self.backward_poll(target) && !link_poll {
            let interrupt = self.emit_poll_check()?;
            self.redirect(interrupt, full)?;
        }
        emit_push_link(&mut self.asm, link, full)?;
        self.defer_side_exit(full, target);
        let at = self.asm.len();
        match entry {
            Some(entry) => {
                let entry = self.poll_link_entry(target, entry);
                self.asm.raw(&[0xE8, 0, 0, 0, 0])?;
                self.external_jumps.push(ExternalJump {
                    at,
                    target: ExternalTarget::Addr(entry),
                });
            }
            None => match self.poll_entry_label {
                // Recursion into this region through its own poll entry.
                Some(thunk) if link_poll => self.asm.call(thunk)?,
                _ => {
                    let rel = self.body_offset as i64 - (at as i64 + 5);
                    let rel = (rel as i32).to_le_bytes();
                    self.asm.raw(&[0xE8, rel[0], rel[1], rel[2], rel[3]])?;
                }
            },
        }
        self.values.reset();
        emit_pop_link(&mut self.asm)?;
        // The callee packed what its own exits needed (see `emit_paired_call`).
        self.flags = if self.strict() {
            Flags::Parked(FlagMask::ALL)
        } else {
            Flags::Dead
        };
        // The callee ran on `CpuState`: nothing is dirty, and only the homes the continuation
        // needs are loaded again (none when the region ends here).
        self.rdirty = 0;
        let want = self.cfg.as_ref().map_or(0, |cfg| {
            (0..cfg.pcs.len())
                .find(|&block| cfg.pcs[block] == continuation)
                .map_or(0, |block| cfg.want[block])
        });
        self.reenter_region(want)?;
        self.emit_goto(continuation)
    }

    /// `BR`/`RET`/`BLR` inside a region whose target is predicted to be `expect`
    /// ([RegionEnd::Guard]): compare, continue in the region on a match, and leave through
    /// the instruction's own indirect exit otherwise.
    fn emit_region_guard(&mut self, inst: &Inst, expect: u64) -> Result<(), T1Error> {
        let (rn, link) = match inst.op {
            Op::BranchReg { rn } | Op::Ret { rn } => (rn, false),
            Op::BranchLinkReg { rn } => (rn, true),
            _ => return Err(unsupported(inst)),
        };
        // The compare clobbers EFLAGS, and the miss path hands the whole tuple over.
        if matches!(self.flags, Flags::Eflags(_)) {
            self.park()?;
        }
        self.load_zr(DISPATCH_TARGET, rn, Size::Q64)?;
        if link {
            self.asm.mov_ri(SC0, inst.addr.wrapping_add(4) as i64)?;
            self.writeback_zr(LR, SC0)?;
        }
        if expect <= i32::MAX as u64 {
            self.asm
                .alu_ri(AluOp::Cmp, DISPATCH_TARGET, expect as i64)?;
        } else {
            self.asm.mov_ri(SC0, expect as i64)?;
            self.asm.alu_rr(AluOp::Cmp, DISPATCH_TARGET, SC0)?;
        }
        let miss = self.asm.label();
        self.asm.jcc(X86Cond::Ne, miss)?;
        // A predicted target at or below the branch is a backward edge: an interrupt request
        // takes the miss arm, the instruction's own indirect exit, which polls and leaves.
        if expect <= inst.addr && self.config.poll_backedges {
            let interrupt = self.emit_poll_check()?;
            self.redirect(interrupt, miss)?;
        }
        let paired = matches!(inst.op, Op::Ret { rn } if rn == LR) && self.pairing();
        self.cost.side_exits += 1;
        self.side_exits.push(SideExit {
            label: miss,
            target: inst.addr,
            flags: self.flags,
            values: self.values,
            loop_released: self.loop_regs.released,
            rdirty: self.rdirty,
            flag_save: None,
            fault: false,
            recovery: None,
            vcache: self.vres.map(|_| self.vcache),
            leave: false,
            guard: Some(if paired {
                GuardMiss::PairedRet
            } else {
                GuardMiss::Target
            }),
            replay: None,
            source: self.poll_source,
            poll: false,
        });
        self.emit_goto(expect)
    }

    /// An in-region edge needs the resident vector registers exactly where the head has them.
    /// Every cache-aware template keeps a pinned set in place, so this cannot fail today; if
    /// one ever dropped the cache the region is refused instead of miscompiled.
    fn check_resident_vregs(&self, pc: u64) -> Result<(), T1Error> {
        match self.vres {
            Some(resident) if !self.vcache.compatible_with(&resident) => {
                Err(T1Error::Unsupported {
                    pc,
                    word: 0,
                    what: "region: vector cache diverged",
                })
            }
            _ => Ok(()),
        }
    }

    /// On a path that leaves a region with resident vector registers: write the dirty ones
    /// back. The compile-time cache state is untouched, because the code after an inline exit
    /// arm continues from the state at the branch.
    fn flush_resident_vregs(&mut self) -> Result<(), T1Error> {
        if self.vres.is_some() && !self.leave_only && self.vcache.has_dirty() {
            let mut leaving = self.vcache;
            leaving.flush(&mut self.asm)?;
        }
        Ok(())
    }

    /// Pick the guest vector registers a region keeps resident and load them in the
    /// preheader, when every instruction of the region is a cache-aware vector template, a
    /// cache-transparent scalar one or a direct branch (nothing reads `CpuState::v` behind the
    /// cache's back except the exits, which write it back).
    fn setup_region_vregs(&mut self) -> Result<(), T1Error> {
        if !self.vcache.enabled() {
            return Ok(());
        }
        let mut regs: Vec<(Reg, u32)> = Vec::new();
        let add =
            |reg: Reg, regs: &mut Vec<(Reg, u32)>| match regs.iter_mut().find(|(r, _)| *r == reg) {
                Some((_, count)) => *count += 1,
                None => regs.push((reg, 1)),
            };
        for (index, inst) in self.insts.iter().enumerate() {
            if let Some(native) = self.native_neon(inst) {
                let (list, len) = native.vregs();
                for &reg in &list[..len] {
                    add(reg, &mut regs);
                }
                continue;
            }
            match inst.op {
                Op::LoadStore {
                    vector: true, rt, ..
                } => add(rt, &mut regs),
                Op::LoadStorePair {
                    vector: true,
                    rt,
                    rt2,
                    size: 4 | 8 | 16,
                    ..
                } => {
                    add(rt, &mut regs);
                    add(rt2, &mut regs);
                }
                Op::LoadStorePair { vector: true, .. } => return Ok(()),
                Op::Branch { .. }
                | Op::CondBranch { .. }
                | Op::CompareBranch { .. }
                | Op::TestBranch { .. } => {}
                // An inlined call, a real call and a guarded branch keep (or reload) the set.
                Op::BranchLink { .. }
                | Op::BranchLinkReg { .. }
                | Op::BranchReg { .. }
                | Op::Ret { .. }
                    if self.region_keeps_vregs(index) => {}
                op if vcache_transparent(&op) && self.helper_kind(inst).is_none() => {}
                _ => return Ok(()),
            }
        }
        if regs.is_empty() {
            return Ok(());
        }
        regs.sort_by(|a, b| b.1.cmp(&a.1));
        regs.truncate(self.vcache.capacity());
        for (reg, _) in regs {
            self.vcache.src(&mut self.asm, reg)?;
        }
        // Pinned even when slots are free: the slot assignment must be the same on every edge.
        self.vcache.pin();
        let written = self.lazy_vreg_writes();
        self.vcache.mark_all_dirty(written);
        self.vres = Some(self.vcache);
        self.cost.neon_loop_resident += 1;
        Ok(())
    }

    /// The label a jump to guest PC `pc` can target directly, when the edge needs no code of
    /// its own: an in-region label whose canonical state already holds, or the loop head.
    fn free_edge(&self, pc: u64) -> Option<Label> {
        if self.flag_save.is_some()
            || self.loop_head.is_some()
            || self.values.has_dirty()
            || (self.vres.is_none() && self.vcache.has_dirty())
            || self.leave_only
            || self.check_resident_vregs(pc).is_err()
        {
            return None;
        }
        if let Some(cfg) = self.cfg.as_ref()
            && let Some(block) = cfg.label_block(pc)
        {
            let settled = !cfg.flag_live[block] || matches!(self.flags, Flags::Parked(_));
            return if settled { cfg.labels[block] } else { None };
        }
        // A counted loop's back-edge charges the iteration (see [Compiler::emit_loop_charge]).
        if pc != self.loop_regs.entry_pc || self.loop_regs.released || self.config.bounded_chains()
        {
            return None;
        }
        let head = self.loop_regs.head?;
        let free = if self.loop_regs.flag_loop {
            self.flags == Flags::Eflags(FlagKind::Sub)
        } else {
            !matches!(self.flags, Flags::Eflags(_)) || self.successor_reads(pc).is_never()
        };
        free.then_some(head)
    }

    /// Enter the region block that starts at the current instruction.
    fn enter_region_block(&mut self, block: usize) -> Result<(), T1Error> {
        let Some(cfg) = self.cfg.as_ref() else {
            return Ok(());
        };
        if !cfg.is_label[block] {
            return Ok(());
        }
        let falls = cfg.falls[block - 1];
        let live = cfg.flag_live[block];
        let label = cfg.labels[block];
        if falls {
            // The fall-through path is one more edge into the label.
            if self.vres.is_none() && self.vcache.has_dirty() {
                self.vcache.flush(&mut self.asm)?;
            }
            self.settle_for_label(block)?;
        }
        match self.vres {
            Some(resident) => {
                if falls {
                    self.check_resident_vregs(self.insts[self.index].addr)?;
                }
                self.vcache = resident;
            }
            None => self.vcache.invalidate(),
        }
        if let Some(label) = label {
            self.asm.bind(label)?;
        }
        // The canonical label state, whichever edge was taken.
        self.flag_save = None;
        self.flags = if live {
            Flags::Parked(FlagMask::ALL)
        } else {
            Flags::Dead
        };
        self.loop_regs.released = false;
        self.fused_clz = false;
        self.run_start = self.index;
        let pc = self.insts[self.index].addr;
        if label.is_some() && self.is_poll_head(pc) {
            self.emit_head_poll(pc)?;
        }
        Ok(())
    }

    /// Leave the region block that ends at instruction `last` when it does not end in a
    /// branch and the next block in layout is not its continuation.
    fn leave_region_block(&mut self, last: usize) -> Result<(), T1Error> {
        let inst = self.insts[last];
        if is_terminator(&inst.op) || self.insts[last + 1].addr == inst.addr.wrapping_add(4) {
            return Ok(());
        }
        if let Some(save) = self.flag_save {
            self.restore_flag_save(save)?;
        }
        if self.vres.is_none() {
            if self.vcache.has_dirty() {
                self.vcache.flush(&mut self.asm)?;
            }
            self.vcache.invalidate();
        }
        self.emit_exit(inst.addr.wrapping_add(4), EXIT_NEXT_PC)
    }

    /// Whether NZCV is architecturally visible at block boundaries.
    fn strict(&self) -> bool {
        self.config.flags_policy == FlagsPolicy::Strict
    }

    /// Whether the block reads flags before writing them.
    fn live_in(&self) -> bool {
        let first = self.insts[0].op;
        uses_flags(&first) || (self.live_after[0] && !sets_flags(&first))
    }

    /// Whether a successor of the block's final exit can read the flags.
    ///
    /// Direct exits ask the flag analysis; every other exit (an indirect branch, a return, a
    /// syscall) observes the architectural tuple and answers yes. When no successor reads
    /// them the flags are dead at the end of the block, so nothing has to keep them alive in
    /// EFLAGS across the instructions after their last reader.
    fn end_needs_flags(&self) -> bool {
        // A helper call or any template outside the plain integer set may observe the
        // architectural tuple mid-block, so such a block keeps the conservative answer.
        if self
            .insts
            .iter()
            .any(|inst| !loop_safe(&inst.op) && !is_terminator(&inst.op))
        {
            return true;
        }
        let last = self.insts[self.insts.len() - 1];
        let next = last.addr.wrapping_add(4);
        let live = |pc| !self.successor_reads(pc).is_never();
        match last.op {
            Op::Branch { target } | Op::BranchLink { target } => live(target),
            Op::CondBranch { target, .. }
            | Op::CompareBranch { target, .. }
            | Op::TestBranch { target, .. } => live(target) || live(next),
            op if !is_terminator(&op) => live(next),
            _ => true,
        }
    }

    /// Whether any instruction of the block reads or writes the guest flags.
    ///
    /// A block with no such instruction cannot tell the difference between correct and stale
    /// flags, so it must not pay for the strict exit convention: it carries CpuState::nzcv
    /// through untouched. The flag analysis (crate::flags) still treats it as live-in when a
    /// flag reader is reachable past it, so the value it carries is the correct one.
    fn block_touches_flags(&self) -> bool {
        self.insts
            .iter()
            .any(|inst| uses_flags(&inst.op) || sets_flags(&inst.op))
    }

    /// Whether the direct-condition lowering is available in this compilation.
    fn direct_conditions(&self) -> bool {
        self.config.direct_conditions && self.strict()
    }

    /// Whether this block's flag live-in can be served from `CpuState::nzcv`.
    ///
    /// That is the case when the only flag read of the block is its terminating conditional
    /// branch: a conditional branch always ends a block, so it is the last instruction, and a
    /// block with a flag reader before it has to install the tuple in EFLAGS for that reader.
    /// A flag writer before the branch needs no special case: it moves the block to
    /// `Flags::Eflags` at that point, so the branch simply takes the ordinary path.
    fn direct_entry(&self) -> bool {
        if !self.direct_conditions() {
            return false;
        }
        let last = self.insts.len() - 1;
        for (index, inst) in self.insts.iter().enumerate() {
            if uses_flags(&inst.op) {
                return crate::flags::parkable_read(&inst.op, index == last);
            }
            if sets_flags(&inst.op) {
                break;
            }
        }
        false
    }

    // ------------------------------------------------- direct conditions

    /// Emit a conditional exit that decides its condition from the stored NZCV tuple.
    ///
    /// Returns `false` when the instruction is not such an exit, the switch is off, or the
    /// flags of this point are in EFLAGS (a producer inside this block), in which case the
    /// caller takes the ordinary restore-and-`jcc` path.
    ///
    /// Both exit arms keep `Flags::Parked`, so [`Compiler::prepare_exit_flags`] writes nothing
    /// and the tuple the successor reads is exactly the one this block was entered with. That is
    /// the whole saving: no `popfq` unpack at the entry, no `lahf`/`setcc` pack at either arm.
    fn try_direct_condition_exit(&mut self, inst: &Inst) -> Result<bool, T1Error> {
        let Op::CondBranch { cond, target } = inst.op else {
            return Ok(false);
        };
        if !self.direct_conditions() || !matches!(self.flags, Flags::Parked(_)) {
            return Ok(false);
        }
        self.cost.direct_conditions += 1;
        self.emit_direct_cond_exit(cond, target, inst.addr.wrapping_add(4))?;
        Ok(true)
    }

    /// Emit the two-way exit of a condition decided from `CpuState::nzcv`.
    ///
    /// No stack traffic and no flag image: the condition is read out of the tuple in place, and
    /// every shape ends in a single `jcc` (except `GT`/`LE`, which need the `Z` test and the
    /// `N ^ V` test in sequence).
    fn emit_direct_cond_exit(
        &mut self,
        cond: Cond,
        target: u64,
        fallthrough: u64,
    ) -> Result<(), T1Error> {
        self.exit_begin();
        let Some(direct) = direct_cond(cond) else {
            // AL and NV are unconditional: no tuple bit is even read.
            let result = self.emit_goto(target);
            self.exit_end();
            return result;
        };
        let result = (|| {
            match direct {
                DirectCond::Bit { offset, mask, cc } => {
                    self.asm.test_mi(&nzcv_byte_mem(offset), mask, Size::B8)?;
                    self.emit_cond_exit(cc, target, fallthrough)
                }
                DirectCond::Sahf { cc } => {
                    // The host form is the `sahf` image: one unpack decides any condition,
                    // including the two-test GT/LE, with a single branch.
                    self.asm.movzx_rm(HReg::EAX, &nzcv_mem(), Size::W16)?;
                    self.asm.raw(ADD_AL_7F)?;
                    self.asm.raw(SAHF)?;
                    self.emit_cond_exit(cc, target, fallthrough)
                }
            }
        })();
        self.exit_end();
        result
    }

    /// `bt r/m64, imm8`: CF = bit `bit` of the operand, which is left unchanged.
    ///
    /// `0F BA /4 ib` is the only x86 bit test that reaches bit 63 without a scratch register,
    /// and [`rox_asm`] has no helper for it, so both encodings used here are spelled out:
    ///
    /// * a register operand is `REX.W` (plus `REX.B` for `r8`..`r15`) `0F BA` and a
    ///   `ModRM` with `mod = 11`, `reg = 4` (`/4`) and `rm` = the register;
    /// * the `CpuState` form is the same with `mod = 10`, `rm = 111` (`rdi`) and a `disp32`,
    ///   i.e. `bt qword [rdi + disp], imm8`.
    ///
    /// `BT` writes CF and leaves OF, SF, ZF, AF and PF undefined, so the caller must be at a
    /// point where the guest flags are parked or dead; the flag-live case is the `pushfq` form
    /// in [`Compiler::emit_flag_free_branch`].
    fn emit_bt(&mut self, reg: Option<HReg>, disp: i32, bit: u8) -> Result<(), T1Error> {
        let bit = bit & 63;
        match reg {
            Some(reg) => {
                let num = reg.num();
                let rex = 0x48 | ((num >> 3) & 1);
                self.asm.raw(&[rex, 0x0F, 0xBA, 0xE0 | (num & 7), bit])?;
            }
            None => {
                let disp = disp.to_le_bytes();
                self.asm.raw(&[
                    0x48, 0x0F, 0xBA, 0xA7, disp[0], disp[1], disp[2], disp[3], bit,
                ])?;
            }
        }
        Ok(())
    }

    /// The host home of guest `Xn`, if this map gives it one. XZR never has a home.
    fn home(&self, guest: Reg) -> Option<HReg> {
        if guest == XZR {
            None
        } else if let Some(host) = self.loop_regs.home(guest) {
            Some(host)
        } else if self.loop_regs.evicted & (1 << guest) != 0 && !self.loop_regs.released {
            None
        } else {
            self.config.register_map.home(guest)
        }
    }

    /// The host home of guest SP at this point: the static one, unless a region released it
    /// (then SP is in `CpuState`, or in the region home the plan gave it).
    fn sp_now(&self) -> Option<HReg> {
        if self.loop_regs.evicted >> 31 == 0 || self.loop_regs.released {
            self.sp_home
        } else {
            self.loop_regs.sp
        }
    }

    /// The guest PC the instruction after the current one in the list was decoded at: `pc + 4`
    /// in a block, the next trace block in a region.
    fn continuation(&self) -> u64 {
        match self.insts.get(self.index + 1) {
            Some(next) => next.addr,
            None => self.insts[self.index].addr.wrapping_add(4),
        }
    }

    /// Continue at the constant guest PC `pc`: nothing when that is the next instruction of
    /// the list (an unconditional branch inside a region trace), an exit otherwise.
    fn emit_goto(&mut self, pc: u64) -> Result<(), T1Error> {
        if self.is_side() && pc == self.continuation() {
            return Ok(());
        }
        self.emit_exit(pc, EXIT_NEXT_PC)
    }

    /// Install a region plan's register assignment (see [crate::region]): the generalised form
    /// of [Compiler::setup_loop_registers], with the policy decided by the planner.
    ///
    /// The body entry is the preheader: it stores every released static home to `CpuState`,
    /// then loads every region home. The loop head follows; back edges jump there with the
    /// region map live. Every other way out (exit, side exit, fault stub) goes through
    /// [Compiler::release_loop_registers], which stores the region homes the region writes and
    /// reloads the released static homes.
    fn setup_region_registers(&mut self, entry_pc: u64, map: RegionMap) -> Result<(), T1Error> {
        let mut written = 0u32;
        for index in 0..self.insts.len() {
            let inst = self.insts[index];
            // Templates that only use the scratch registers run under a region map as they
            // are: the plain integer set, SDIV/UDIV, vector loads and stores, and native NEON
            // and scalar FP. A helper call spills and reloads the region map around itself.
            // The SVE templates borrow home registers and stay out.
            let op = inst.op;
            let direct_branch = matches!(
                op,
                Op::Branch { .. }
                    | Op::CondBranch { .. }
                    | Op::CompareBranch { .. }
                    | Op::TestBranch { .. }
            );
            let plain = region_plain(&op);
            let sve = self.native_sve(&op).is_some() || self.fast_sve(&op).is_some();
            let neon = self.native_neon(&inst).is_some();
            let helper = self.helper_kind(&inst).is_some()
                && !matches!(op, Op::System { .. })
                && !is_terminator(&op);
            // A call, a return, an indirect branch or an SVC where the plan ends a block.
            let end = self
                .cfg
                .as_ref()
                .map_or(RegionEnd::Plain, |cfg| cfg.end_at(index));
            let leave = end != RegionEnd::Plain
                && matches!(
                    op,
                    Op::BranchLink { .. }
                        | Op::BranchLinkReg { .. }
                        | Op::BranchReg { .. }
                        | Op::Ret { .. }
                        | Op::System { op: SysOp::Svc(_) }
                );
            if sve
                || self.native_memory(&inst)
                || !(plain || direct_branch || neon || helper || leave)
            {
                return Err(unsupported(&inst));
            }
            written |= guest_effects(&inst.op).1;
        }
        let mut regs = LoopRegs::default();
        for guest in 0..32u8 {
            if map.released & (1 << guest) == 0 {
                continue;
            }
            let host = if guest == BORROW_SP {
                self.sp_home
            } else {
                self.config.register_map.home(guest)
            };
            let Some(host) = host else {
                continue;
            };
            self.asm.mov_mr(&guest_slot(guest), host)?;
            regs.borrowed.push((guest, host));
            regs.evicted |= 1 << guest;
        }
        let want = self.cfg.as_ref().map_or(u32::MAX, |cfg| cfg.want[0]);
        for &(guest, host) in &map.homes {
            // Only the homes that have to be valid at the entry; the others are written
            // before anything reads or stores them.
            if want & (1 << guest) != 0 {
                self.asm.mov_rm(host, &guest_slot(guest))?;
            }
            regs.promoted
                .push((guest, host, written & (1 << guest) != 0));
            if guest == BORROW_SP {
                regs.sp = Some(host);
            } else {
                regs.map[guest as usize] = Some(host);
            }
        }
        if let Some(mut cfg) = self.cfg.take() {
            for block in 1..cfg.starts.len() {
                if cfg.is_label[block] {
                    cfg.labels[block] = Some(self.asm.label());
                }
            }
            self.cfg = Some(cfg);
        }
        self.setup_region_vregs()?;
        regs.active = true;
        regs.flag_loop = self.restored_entry;
        let head = self.asm.label();
        self.asm.bind(head)?;
        if self.is_poll_head(entry_pc) {
            self.emit_head_poll(entry_pc)?;
        }
        regs.head = Some(head);
        regs.entry_pc = entry_pc;
        self.cost.loop_blocks += 1;
        self.cost.loop_regs += map.homes.len() as u64;
        self.loop_regs = regs;
        Ok(())
    }

    // ------------------------------------------------------- loop registers

    /// Give the hottest unmapped guest registers of a self-loop block a host register for the
    /// whole loop.
    ///
    /// A block that branches back to its own entry (the inner loop of a matrix multiply, a
    /// list walk) carries its loop state from one iteration to the next. An unmapped guest
    /// register then makes the loop-carried chain go through `CpuState`: every iteration
    /// stores the value and the next one loads it again, which puts store-to-load forwarding
    /// latency on the critical path. Here the block borrows host registers for the loop: `r10`
    /// when no home or flag save uses it, plus the static homes of guest registers the block
    /// never touches.
    ///
    /// * The body entry (every chained, paired and root edge lands there) is a preheader: it
    ///   spills each borrowed home to `CpuState` and loads each promoted guest register into
    ///   its loop home.
    /// * The back-edge jumps to the loop head after the preheader, with nothing to flush.
    /// * Every other exit (`flush_values` runs on all of them) stores the promoted registers
    ///   back and reloads the borrowed homes, so the successor sees the static map again.
    ///
    /// Only straight-line integer blocks qualify: no helper call (which would clobber the
    /// caller-saved hosts), no flag read at the entry (the loop head expects nothing of
    /// EFLAGS), and no retired-instruction accounting (which must run every iteration).
    fn setup_loop_registers(&mut self, entry_pc: u64) -> Result<(), T1Error> {
        if !self.config.loop_registers
            || !self.chainable()
            || (self.config.bounded_chains() && !self.counted_loop())
        {
            return Ok(());
        }
        let last = self.insts[self.insts.len() - 1];
        // A body that ends in an unconditional `b loop` keeps the static map: measured on the
        // suite's `interp` (a dispatch loop that leaves through its side exits on most
        // iterations), loop homes there cost 8%, and the xz tree walk gains nothing from them.
        let self_loop = is_back_edge(&last.op, entry_pc) && !matches!(last.op, Op::Branch { .. });
        // The loop head expects nothing of EFLAGS, so a loop must not read flags at its entry.
        // A straight-line block has no loop head and only pays the preheader once.
        // A loop that reads the flags at its entry unpacks them there; its back-edge can
        // carry them in EFLAGS to a head placed after that unpack instead of packing them for
        // its own entry every iteration.
        let flag_loop = self_loop && self.restored_entry;
        if self_loop && self.live_in() && self.entry_read && !flag_loop {
            return Ok(());
        }
        // A counted system loop charges every iteration on its back-edge (see
        // [Compiler::emit_loop_charge]), whose compare clobbers EFLAGS: only a self-loop whose
        // entry needs no guest flags qualifies.
        if self.config.bounded_chains()
            && (!self_loop || flag_loop || !self.successor_reads(entry_pc).is_never())
        {
            return Ok(());
        }
        // A straight-line superblock hands its homes back on every side exit; the extra code
        // on each cold arm costs more than the few uses it saves.
        if !self_loop
            && self.insts[..self.insts.len() - 1]
                .iter()
                .any(|inst| is_terminator(&inst.op))
        {
            return Ok(());
        }
        let mut has_mem = false;
        for index in 0..self.insts.len() {
            let inst = self.insts[index];
            let terminator_ok = (!self_loop
                && index == self.insts.len() - 1
                && matches!(
                    inst.op,
                    Op::Branch { .. }
                        | Op::BranchLink { .. }
                        | Op::BranchLinkReg { .. }
                        | Op::BranchReg { .. }
                        | Op::Ret { .. }
                ))
                // The back-edges of a self-loop, the last one and those that end an `if` arm.
                || (self_loop && matches!(inst.op, Op::Branch { target } if target == entry_pc));
            // A counted system loop keeps its native loads, stores and NEON templates: their
            // slow paths hand the loop homes back around the thunk and helper calls.
            let native_neon = self.native_neon(&inst);
            let looped_memory = self.counted_loop() && self.native_memory(&inst);
            let looped_neon = self.counted_loop() && self_loop && native_neon.is_some();
            if !(loop_safe(&inst.op) || terminator_ok || looped_memory || looped_neon)
                || self.native_sve(&inst.op).is_some()
                || (native_neon.is_some() && !looped_neon)
                || (self.native_memory(&inst) && !looped_memory)
                || (self.helper_kind(&inst).is_some() && !looped_memory && !looped_neon)
            {
                return Ok(());
            }
            if looped_memory || native_neon.is_some_and(|n| n.memory_access().is_some()) {
                has_mem = true;
            }
        }
        let mut uses = [0u32; 31];
        let mut touched = 0u32;
        let mut written = 0u32;
        for inst in self.insts.iter() {
            let (reads, writes) = if let Some(native) = self.native_neon(inst) {
                neon_gpr_effects(native)
            } else {
                guest_effects(&inst.op)
            };
            let both = reads | writes;
            touched |= both;
            written |= writes;
            for (guest, count) in uses.iter_mut().enumerate() {
                if both & (1 << guest) != 0 {
                    *count += 1;
                }
            }
        }
        // x30 is excluded: a paired call writes it and a paired return reads it after the exit
        // path has already handed the loop homes back.
        let mut candidates: Vec<(u32, u8)> = (0..LR)
            .filter(|&guest| self.config.register_map.home(guest).is_none())
            .map(|guest| (uses[guest as usize], guest))
            .filter(|&(count, guest)| {
                if self_loop {
                    // A register the loop writes carries a value into the next iteration,
                    // which is exactly the store/load round trip a loop home removes; one
                    // that is only read once is already a free memory operand.
                    count >= 2 || (count == 1 && written & (1 << guest) != 0)
                } else {
                    // Straight-line code pays the load, the store and the borrowed home's
                    // spill/reload once per execution, so only heavy use is worth it.
                    count >= STRAIGHT_PROMOTE_USES
                }
            })
            .collect();
        let counted_self = self.counted_loop() && self_loop;
        if candidates.is_empty() && !counted_self {
            return self.bind_flag_loop_head(flag_loop, entry_pc);
        }
        candidates.sort_by(|a, b| b.cmp(a));
        let mut hosts: Vec<(Option<u8>, HReg)> = Vec::new();
        let r10_free = !self
            .homes
            .iter()
            .any(|(_, host)| host.num() == HReg::R10.num())
            && self
                .sp_home
                .is_none_or(|host| host.num() != HReg::R10.num());
        if r10_free {
            hosts.push((None, HReg::R10));
        }
        // The link register's home is only lent by a block whose exits are direct branches: a
        // call template writes x30 and a return reads it around the point where the exit path
        // hands the loop homes back.
        let last_op = self.insts[self.insts.len() - 1].op;
        let direct_exits =
            self_loop || matches!(last_op, Op::Branch { .. }) || !is_terminator(&last_op);
        for &(guest, host) in &self.homes {
            if touched & (1 << guest) == 0 && (guest != LR || direct_exits) {
                hosts.push((Some(guest), host));
            }
        }
        // The SP home, when the block never touches SP.
        if let Some(host) = self.sp_home
            && touched & (1 << 31) == 0
        {
            hosts.push((Some(BORROW_SP), host));
        }
        // `rsi`, when the map leaves it free (the default map homes x30 there, which the loop
        // above lends like any other untouched home).
        let rsi_free = !self
            .homes
            .iter()
            .any(|(_, host)| host.num() == HReg::RSI.num())
            && self
                .sp_home
                .is_none_or(|host| host.num() != HReg::RSI.num());
        if rsi_free {
            hosts.push((None, HReg::RSI));
        }
        let count = candidates.len().min(hosts.len());
        if count == 0 && !counted_self {
            return self.bind_flag_loop_head(flag_loop, entry_pc);
        }
        let mut regs = LoopRegs::default();
        for (&(_, guest), &(borrowed, host)) in candidates.iter().zip(hosts.iter()).take(count) {
            if let Some(original) = borrowed {
                match original {
                    BORROW_SP => self.asm.mov_mr(&sp_mem(), host)?,
                    _ => self.asm.mov_mr(&x_mem(original), host)?,
                }
                regs.borrowed.push((original, host));
            }
            self.asm.mov_rm(host, &x_mem(guest))?;
            regs.promoted
                .push((guest, host, written & (1 << guest) != 0));
            regs.map[guest as usize] = Some(host);
        }
        let mut next_host = count;
        // A counted loop with a host to spare keeps the rest of its invocation budget there
        // (`limit - retired`, this first iteration already charged by the body entry), so the
        // back-edge charge is a compare and a subtract instead of a frame round trip.
        if self.config.bounded_chains()
            && let Some(&(borrowed, host)) = hosts.get(next_host)
        {
            next_host += 1;
            if let Some(original) = borrowed {
                self.asm.mov_mr(&guest_slot(original), host)?;
                regs.borrowed.push((original, host));
            }
            load_frame(&mut self.asm, SC2)?;
            self.asm.mov_rm(host, &frame_mem(SC2, LIMIT_OFF))?;
            self.asm
                .alu_rm(AluOp::Sub, host, &frame_mem(SC2, RETIRED_OFF))?;
            regs.counter = Some(host);
        }
        // A counted system self-loop with memory accesses hoists the inline TLB base pointer
        // and its current context word out of the loop body into spare registers, turning
        // every inline TLB check from four loads (two dependent) into two independent loads.
        if counted_self
            && has_mem
            && let Some(tlb) = self.config.system_tlb
            && let Some(&(borrowed, host)) = hosts.get(next_host)
        {
            next_host += 1;
            if let Some(original) = borrowed {
                self.asm.mov_mr(&guest_slot(original), host)?;
                regs.borrowed.push((original, host));
            }
            self.emit_load_system_tlb_base_to(host, tlb)?;
            regs.tlb = Some(host);
            if let Some(&(ctx_borrowed, ctx_host)) = hosts.get(next_host) {
                if let Some(original) = ctx_borrowed {
                    self.asm.mov_mr(&guest_slot(original), ctx_host)?;
                    regs.borrowed.push((original, ctx_host));
                }
                self.asm.mov_rm(
                    ctx_host,
                    &Mem::base_disp(host, crate::config::SYSTEM_TLB_CONTEXT_OFF),
                )?;
                regs.tlb_ctx = Some(ctx_host);
            }
        }
        regs.active = count > 0 || regs.counter.is_some() || regs.tlb.is_some();
        regs.flag_loop = flag_loop;
        // If `loop_resident_vregs` will preload XMMs and own the loop head in `emit_body`,
        // leave `regs.head = None` so the back-edge jumps past both preheaders.
        let vloop = counted_self && self.loop_resident_vregs(entry_pc).is_some();
        if self_loop && !vloop {
            let head = self.asm.label();
            self.asm.bind(head)?;
            self.emit_head_poll(entry_pc)?;
            regs.head = Some(head);
            regs.entry_pc = entry_pc;
        } else {
            regs.entry_pc = u64::MAX;
        }
        self.cost.loop_blocks += 1;
        self.cost.loop_regs += count as u64;
        self.loop_regs = regs;
        Ok(())
    }

    /// Whether this block branches back to its own entry and may carry its flags across the
    /// back-edge ([`T1Config::loop_registers`] owns the loop head).
    fn parked_self_loop(&self, entry_pc: u64) -> bool {
        // A region always has a loop head after its entry unpack.
        if self.region_mode {
            return true;
        }
        if !self.config.loop_registers || !self.chainable() || self.config.bounded_chains() {
            return false;
        }
        let last = self.insts[self.insts.len() - 1].op;
        let self_loop = is_back_edge(&last, entry_pc) && !matches!(last, Op::Branch { .. });
        // The same body requirements `setup_loop_registers` applies, so the head exists.
        self_loop
            && self.insts.iter().all(|inst| {
                (loop_safe(&inst.op)
                    || matches!(inst.op, Op::Branch { target } if target == entry_pc))
                    && self.native_sve(&inst.op).is_none()
                    && self.native_neon(inst).is_none()
                    && !self.native_memory(inst)
                    && self.helper_kind(inst).is_none()
            })
    }

    /// A loop head with no loop homes, for a self-loop that only carries its flags.
    fn bind_flag_loop_head(&mut self, flag_loop: bool, entry_pc: u64) -> Result<(), T1Error> {
        if flag_loop {
            let head = self.asm.label();
            self.asm.bind(head)?;
            self.emit_head_poll(entry_pc)?;
            self.loop_regs = LoopRegs {
                head: Some(head),
                entry_pc,
                flag_loop: true,
                ..LoopRegs::default()
            };
        }
        Ok(())
    }

    /// Hand the loop homes back to the static map before leaving a self-loop block.
    fn release_loop_registers(&mut self) -> Result<(), T1Error> {
        if !self.loop_regs.active || self.loop_regs.released {
            return Ok(());
        }
        // Once per path: a paired call releases before the host call, and its landing pad's
        // exit must not store the (now stale) loop homes again.
        self.loop_regs.released = true;
        for i in 0..self.loop_regs.promoted.len() {
            let (guest, host, written) = self.loop_regs.promoted[i];
            // A register the block only reads still matches its `CpuState` copy, and so
            // does one a region has not written on the way here.
            if written && self.may_be_dirty(guest) {
                self.asm.mov_mr(&guest_slot(guest), host)?;
            }
        }
        if let Some(counter) = self.loop_regs.counter {
            // retired = limit - counter, flag-free (an exit may still carry the guest flags
            // in EFLAGS): limit + !counter + 1.
            load_frame(&mut self.asm, SC2)?;
            self.asm.mov_rm(SC1, &frame_mem(SC2, LIMIT_OFF))?;
            self.asm.mov_rr(SC0, counter)?;
            debug_assert_eq!(SC0.num(), HReg::RAX.num());
            self.asm.raw(&[0x48, 0xF7, 0xD0])?; // not rax
            self.asm.lea(SC0, &Mem::base_disp(SC1, 1).index(SC0, 1)?)?;
            self.asm.mov_mr(&frame_mem(SC2, RETIRED_OFF), SC0)?;
        }
        for i in 0..self.loop_regs.borrowed.len() {
            let (guest, host) = self.loop_regs.borrowed[i];
            self.asm.mov_rm(host, &guest_slot(guest))?;
        }
        Ok(())
    }

    /// Whether a self-loop may keep loop homes although every iteration is counted: a system
    /// dispatcher's [T1Config::count_retired] translator, whose back-edge charges the
    /// iteration to the frame instead of re-entering the body entry.
    fn counted_loop(&self) -> bool {
        self.config.count_retired
            && self.config.system_mem
            && !self.config.poll_interrupt
            && !self.config.single_step
    }

    /// Take the loop homes again after a runtime-only path released them (the slow path of
    /// a native memory access): spill the borrowed static homes and reload the promoted
    /// registers, exactly as the preheader did, and rederive the budget counter from the
    /// frame. Touches SC0 and (with a counter) EFLAGS, never SC1/SC2 (a load's value).
    fn emit_loop_reacquire(&mut self) -> Result<(), T1Error> {
        for i in 0..self.loop_regs.borrowed.len() {
            let (original, host) = self.loop_regs.borrowed[i];
            self.asm.mov_mr(&guest_slot(original), host)?;
        }
        for i in 0..self.loop_regs.promoted.len() {
            let (guest, host, _) = self.loop_regs.promoted[i];
            self.asm.mov_rm(host, &x_mem(guest))?;
        }
        if let Some(counter) = self.loop_regs.counter {
            load_frame(&mut self.asm, SC0)?;
            self.asm.mov_rm(counter, &frame_mem(SC0, LIMIT_OFF))?;
            self.asm
                .alu_rm(AluOp::Sub, counter, &frame_mem(SC0, RETIRED_OFF))?;
        }
        if let Some(tlb_reg) = self.loop_regs.tlb
            && let Some(tlb) = self.config.system_tlb
        {
            self.emit_load_system_tlb_base_to(tlb_reg, tlb)?;
            if let Some(ctx_reg) = self.loop_regs.tlb_ctx {
                self.asm.mov_rm(
                    ctx_reg,
                    &Mem::base_disp(tlb_reg, crate::config::SYSTEM_TLB_CONTEXT_OFF),
                )?;
            }
        }
        Ok(())
    }

    /// Charge one more iteration of a counted self-loop on its back-edge, or leave at the
    /// loop's entry `pc` (state architectural, nothing of the iteration retired) when it would
    /// exceed the invocation's limit, exactly like the body entry's over-limit exit. The
    /// block's current-PC fields already name this block. Clobbers SC0, SC2 and EFLAGS (the
    /// loop's entry needs no guest flags, see [Compiler::setup_loop_registers]).
    fn emit_loop_charge(&mut self, pc: u64) -> Result<(), T1Error> {
        let insns = self.insts.len() as i64;
        let over = self.asm.label();
        if let Some(counter) = self.loop_regs.counter {
            // The budget left after this iteration's charge; the exit path writes the frame.
            self.asm.alu_ri(AluOp::Cmp, counter, insns)?;
            self.asm.jcc(X86Cond::B, over)?;
            self.asm.alu_ri(AluOp::Sub, counter, insns)?;
        } else {
            load_frame(&mut self.asm, SC2)?;
            self.asm.mov_rm(SC0, &frame_mem(SC2, RETIRED_OFF))?;
            self.asm.alu_ri(AluOp::Add, SC0, insns)?;
            self.asm
                .alu_rm(AluOp::Cmp, SC0, &frame_mem(SC2, LIMIT_OFF))?;
            self.asm.jcc(X86Cond::A, over)?;
            self.asm.mov_mr(&frame_mem(SC2, RETIRED_OFF), SC0)?;
        }
        let dirty_vectors = self.vres.is_some() || self.vcache.has_dirty();
        self.side_exits.push(SideExit {
            label: over,
            target: pc,
            flags: self.flags,
            values: self.values,
            loop_released: self.loop_regs.released,
            rdirty: self.rdirty,
            flag_save: self.flag_save,
            fault: false,
            recovery: None,
            vcache: dirty_vectors.then_some(self.vcache),
            leave: true,
            guard: None,
            replay: None,
            source: pc,
            poll: true,
        });
        Ok(())
    }

    /// Whether `host` is a loop home or hoisted loop state of this block.
    fn loop_uses(&self, host: HReg) -> bool {
        self.loop_regs
            .promoted
            .iter()
            .any(|(_, used, _)| used.num() == host.num())
            || self
                .loop_regs
                .counter
                .is_some_and(|used| used.num() == host.num())
            || self
                .loop_regs
                .tlb
                .is_some_and(|used| used.num() == host.num())
            || self
                .loop_regs
                .tlb_ctx
                .is_some_and(|used| used.num() == host.num())
    }

    // ------------------------------------------------------- value cache

    /// How many instructions ahead the block next reads `guest` from the value cache: the
    /// distance to the first later instruction that reads it, or `None` when the register is
    /// rewritten first, the block ends, or an instruction the cache does not survive comes
    /// first (see [value_cache_safe]).
    fn next_read(&self, guest: Reg) -> Option<usize> {
        let bit = 1u32 << guest;
        for (index, inst) in self.insts.iter().enumerate().skip(self.index + 1) {
            if !value_cache_safe(&inst.op) {
                return None;
            }
            let (reads, writes) = guest_effects(&inst.op);
            if reads & bit != 0 {
                return Some(index - self.index);
            }
            if writes & bit != 0 {
                return None;
            }
        }
        None
    }

    /// Whether the value cache may hold `guest` in this block at all.
    fn cacheable(&self, guest: Reg) -> bool {
        guest != XZR && self.home(guest).is_none() && self.values.may_hold(guest)
    }

    /// Start the value-cache bookkeeping of one instruction. Every slot is clean here (the
    /// previous instruction wrote its results through), so dropping one costs nothing.
    fn begin_value_inst(&mut self, safe: bool) {
        self.vc_read_lock = 0;
        self.vc_write_lock = 0;
        self.vc_written = 0;
        self.vc_fresh = 0;
        self.vc_live = false;
        if !self.values.is_enabled() {
            return;
        }
        debug_assert!(!self.values.has_dirty());
        let inst = self.insts[self.index];
        if !safe || !value_cache_safe(&inst.op) {
            // The template may use the cache's host registers for its own purposes, call out
            // of the block or leave it: it sees `CpuState` only.
            self.values.reset();
            return;
        }
        self.vc_live = true;
        if matches!(
            inst.op,
            Op::LoadStore {
                addr: MemAddr::PreIndex { .. } | MemAddr::PostIndex { .. },
                ..
            } | Op::LoadStorePair {
                addr: MemAddr::PreIndex { .. } | MemAddr::PostIndex { .. },
                ..
            } | Op::Count { .. }
        ) && !(self.fused_clz
            && matches!(
                inst.op,
                Op::Count {
                    op: CountOp::Clz,
                    ..
                }
            ))
        {
            // The writeback address is computed in r11, and the bit/byte-group swaps of
            // RBIT/REV16/REV32 keep their mask there (a CLZ the `rbit` already produced emits
            // nothing).
            self.drop_value_host(WRITEBACK);
            self.vc_write_lock |= 1 << WRITEBACK.num();
        }
    }

    /// Forget whatever the value cache holds in `host` (the slot is clean).
    fn drop_value_host(&mut self, host: HReg) {
        for index in 0..self.values.host_count() {
            if self.values.host_at(index).num() == host.num()
                && let Some(guest) = self.values.guest_at(index)
            {
                debug_assert!(!self.values.is_dirty(guest));
                self.values.remove(guest);
            }
        }
    }

    /// Finish the value-cache bookkeeping of one instruction: write every slot the template
    /// changed through to `CpuState`, so the cache is clean (a pure mirror) at every
    /// instruction boundary and no exit, fault or helper ever has to write it back.
    fn end_value_inst(&mut self) -> Result<(), T1Error> {
        if !self.values.is_enabled() {
            return Ok(());
        }
        let (_, writes) = guest_effects(&self.insts[self.index].op);
        // A register the instruction wrote without going through the cache (a template that
        // stores to `CpuState` directly): the slot is stale, the memory copy is the value.
        let stale = writes & !self.vc_written;
        if stale != 0 {
            for index in 0..self.values.host_count() {
                if let Some(guest) = self.values.guest_at(index)
                    && stale & (1 << guest) != 0
                {
                    debug_assert!(!self.values.is_dirty(guest));
                    self.values.remove(guest);
                }
            }
        }
        self.flush_value_cache()
    }

    /// A slot for `guest`, which the block reads again `my` instructions ahead.
    ///
    /// An empty slot is taken first; otherwise the slot whose value is needed furthest in the
    /// future (or never again) is replaced, when that is later than `my`. Every slot is a
    /// mirror of `CpuState` unless the current instruction wrote it, so replacing one is free.
    /// `tail` says the caller has finished reading its operands, so a host register the
    /// instruction only read from may be reused; without it, neither those nor the slots of
    /// the registers the instruction still has to read are candidates.
    fn alloc_value(&mut self, guest: Reg, my: usize, tail: bool) -> Option<HReg> {
        let locked = self.vc_write_lock | if tail { 0 } else { self.vc_read_lock };
        let (reads, _) = guest_effects(&self.insts[self.index].op);
        let mut victim: Option<(usize, usize)> = None;
        for index in 0..self.values.host_count() {
            let host = self.values.host_at(index);
            if locked & (1 << host.num()) != 0 {
                continue;
            }
            match self.values.guest_at(index) {
                None => {
                    victim = Some((index, usize::MAX));
                    break;
                }
                Some(held) => {
                    if self.values.is_dirty(held) || (!tail && reads & (1 << held) != 0) {
                        continue;
                    }
                    let distance = self.next_read(held).unwrap_or(usize::MAX - 1);
                    if distance > my && victim.is_none_or(|(_, best)| distance > best) {
                        victim = Some((index, distance));
                    }
                }
            }
        }
        let (index, _) = victim?;
        if let Some(held) = self.values.guest_at(index) {
            self.values.remove(held);
        }
        let host = self.values.insert_at(index, guest);
        self.cost.value_promotions += 1;
        Some(host)
    }

    /// The host register holding `guest` for a read, promoting it into a cache slot when that
    /// pays for itself.
    ///
    /// `usage` says whether the template needs the value in a host register at all. A promotion
    /// only happens at a materialising site, and only when a later instruction reads the same
    /// register: the slot then replaces the promotion's own load, and every later read is a
    /// register operand instead of a store-forwarded load.
    fn read_reg(&mut self, guest: Reg, usage: Use) -> Result<Option<HReg>, T1Error> {
        if let Some(home) = self.home(guest) {
            return Ok(Some(home));
        }
        if !self.vc_live {
            return Ok(None);
        }
        if let Some(host) = self.values.lookup(guest) {
            self.vc_read_lock |= 1 << host.num();
            return Ok(Some(host));
        }
        if usage == Use::Plain || !self.cacheable(guest) {
            return Ok(None);
        }
        let Some(my) = self.next_read(guest) else {
            return Ok(None);
        };
        let Some(host) = self.alloc_value(guest, my, false) else {
            return Ok(None);
        };
        self.vc_read_lock |= 1 << host.num();
        // The one load the promotion costs; it replaces the load this site would have emitted.
        self.asm.mov_rm(host, &x_mem(guest))?;
        Ok(Some(host))
    }

    /// The host register a full 64-bit write of `guest` should target.
    ///
    /// A promotion here does not load the old value: the caller replaces the whole register
    /// immediately and every later reader goes through the slot. It is only worth it when a
    /// later instruction reads the register; a write whose register is not read again before
    /// it is rewritten stays a plain `CpuState` store, and a slot left over from an earlier
    /// promotion is dropped. The slot is written through at the end of the instruction.
    fn write_reg(&mut self, guest: Reg) -> Option<HReg> {
        if let Some(home) = self.home(guest) {
            return Some(home);
        }
        if !self.vc_live || !self.cacheable(guest) {
            return None;
        }
        self.vc_written |= 1 << guest;
        let Some(my) = self.next_read(guest) else {
            if let Some(host) = self.values.lookup(guest) {
                // The caller stores to CpuState itself; an earlier handle on the slot stays
                // valid for the rest of this instruction.
                self.vc_read_lock |= 1 << host.num();
                self.values.remove(guest);
            }
            return None;
        };
        let host = match self.values.lookup(guest) {
            Some(host) => host,
            None => {
                let host = self.alloc_value(guest, my, false)?;
                self.vc_fresh |= 1 << guest;
                host
            }
        };
        self.vc_write_lock |= 1 << host.num();
        self.values.mark_dirty(guest);
        Some(host)
    }

    /// The slot of `guest` for an update in place, when it has one: the caller rewrites it and
    /// the end of the instruction writes it through.
    fn update_slot(&mut self, guest: Reg) -> Option<HReg> {
        if !self.vc_live {
            return None;
        }
        let host = self.values.lookup(guest)?;
        self.vc_written |= 1 << guest;
        self.vc_write_lock |= 1 << host.num();
        self.values.mark_dirty(guest);
        Some(host)
    }

    /// The host register holding `guest` for a read-modify-write inside one template.
    ///
    /// Only an existing slot is used: for a 64-bit in-place guest operation the memory form is a
    /// single host instruction (`add [rdi+off], imm`), so promoting here could never pay for the
    /// load and the write-back it would add. `memory_ok` says whether that memory form is
    /// available at all; a 32-bit guest write cannot use it (it would leave the upper half of the
    /// guest register stale), so the slot has to be kept even without a later use to pay for the
    /// write-back.
    fn rw_reg(&mut self, guest: Reg, memory_ok: bool) -> Result<Option<HReg>, T1Error> {
        if let Some(home) = self.home(guest) {
            return Ok(Some(home));
        }
        if !self.vc_live {
            return Ok(None);
        }
        let host = match self.values.lookup(guest) {
            Some(host) => host,
            // An in-place update of a register a later instruction reads again: load it into
            // a slot once and update that (dirty, flushed at the exits), instead of a memory
            // read-modify-write whose store the next read has to wait for.
            None if self.cacheable(guest) => {
                let Some(my) = self.next_read(guest) else {
                    return Ok(None);
                };
                let Some(host) = self.alloc_value(guest, my, false) else {
                    return Ok(None);
                };
                self.asm.mov_rm(host, &x_mem(guest))?;
                host
            }
            None => return Ok(None),
        };
        self.vc_written |= 1 << guest;
        // A dirty slot means CpuState is stale, so the memory form is not an option.
        if memory_ok && !self.values.is_dirty(guest) && self.next_read(guest).is_none() {
            self.vc_read_lock |= 1 << host.num();
            self.values.remove(guest);
            return Ok(None);
        }
        self.vc_write_lock |= 1 << host.num();
        self.values.mark_dirty(guest);
        Ok(Some(host))
    }

    /// Write every dirty cache slot back to `CpuState`.
    ///
    /// This is the block-exit half of the cache and it must run on *every* path out of the block,
    /// before the code that gives control back to the dispatcher, a chained successor, the
    /// landing pad of a paired call or the host caller of a paired return. Clean slots are not
    /// written: their value is already in `CpuState`.
    fn flush_values(&mut self) -> Result<(), T1Error> {
        self.flush_vectors_for_exit()?;
        self.release_loop_registers()?;
        self.flush_value_cache()
    }

    /// Write the dirty registers of the vector cache back on a path that leaves the block.
    ///
    /// A superblock side exit keeps the cache across its branch (the fall-through goes on
    /// using it), so its cold arm starts from the state at the branch and writes back here.
    /// Every other exit has an empty or clean cache by now. A region with resident vector
    /// registers writes them back in its own exit code.
    fn flush_vectors_for_exit(&mut self) -> Result<(), T1Error> {
        if self.vres.is_none() && self.cfg.is_none() && self.vcache.has_dirty() {
            self.vcache.flush(&mut self.asm)?;
        }
        Ok(())
    }

    /// Write the dirty value-cache slots back without leaving the block: the form a template
    /// uses before a host call or a sequence that borrows the cache's registers. Loop and
    /// region homes stay live.
    fn flush_value_cache(&mut self) -> Result<(), T1Error> {
        for (guest, host) in self.values.dirty_slots() {
            if guest == XZR {
                continue;
            }
            self.asm.mov_mr(&x_mem(guest), host)?;
            self.cost.value_flushes += 1;
        }
        self.values.clear_dirty();
        Ok(())
    }

    /// `[STATE + off]` for guest `Xn`, for a template that cannot use the value cache.
    ///
    /// A cached register's `CpuState` copy may be stale, so a raw access to one is a bug: the
    /// assertion catches a template that forgot to route through [`Compiler::read_reg`] or
    /// [`Compiler::write_reg`]. It is a debug assertion because the invariant is a property of
    /// the emitter, not of guest input.
    fn state_mem(&self, guest: Reg) -> Mem {
        debug_assert!(
            !self.values.is_dirty(guest),
            "x{guest} has an unwritten cache slot, so a raw CpuState access would read a stale value"
        );
        x_mem(guest)
    }

    // ------------------------------------------------------- home registers

    /// The root prologue: preserve the host registers the map borrows and install the guest
    /// homes from `CpuState`.
    ///
    /// The callee-saved `push`es are matched by the pops in [Compiler::emit_epilogue]. Because
    /// every invocation starts with this sequence exactly once and every exit path goes through
    /// a shared epilogue, a chained block can pop the same registers without having pushed them
    /// itself. Caller-saved homes (`r8`..`r10`) are loaded but never pushed.
    fn emit_home_prologue(&mut self) -> Result<(), T1Error> {
        if self.emit_home_loads()? || !pairing_frames(self.config) {
            return Ok(());
        }
        // A per-block prologue: the root call frame follows the pushes and loads, with its
        // pad inline (the shared prologue carries its own).
        let pad = self.asm.label();
        let body = self.asm.label();
        emit_root_call_frame(&mut self.asm, pad)?;
        self.asm.jmp(body)?;
        self.asm.bind(pad)?;
        emit_root_pad(&mut self.asm)?;
        let exited = self.exited;
        self.jmp_epilogue()?;
        self.exited = exited;
        self.asm.bind(body)?;
        Ok(())
    }

    /// The pushes and loads of the root prologue. Returns `true` when the shared prologue was
    /// called, which also sets up the root call frame.
    fn emit_home_loads(&mut self) -> Result<bool, T1Error> {
        if self.homes.is_empty() && self.sp_home.is_none() {
            return Ok(false);
        }
        if let Some(shared) = self.shared_home
            && self.masks == all_homes(self.config)
        {
            // One five-byte call. The shared prologue pops this return address into r11 and
            // jumps to it after the pushes and loads, so the body starts at offset
            // SHARED_BODY_OFFSET. The displacement is patched after the block is placed.
            let at = self.asm.len();
            self.asm.raw(&[0xE8, 0, 0, 0, 0])?;
            debug_assert_eq!(self.asm.len(), SHARED_BODY_OFFSET);
            self.external_jumps.push(ExternalJump {
                at,
                target: ExternalTarget::Addr(shared.prologue),
            });
            return Ok(true);
        }
        if let Some(sequences) = self.home_sequences
            && self.masks == all_homes(self.config)
        {
            self.asm.raw(&sequences.prologue)?;
            return Ok(false);
        }
        // With chaining on these masks are "all homes" by construction, so the emitted code is
        // unchanged; with chaining off they follow what this block actually reads and writes and
        // a block that touches no home emits no prologue at all.
        let saved = self.masks.saved;
        for (guest, host) in &self.homes {
            if saved & (1u32 << guest) != 0 && home_is_callee_saved(*host) {
                self.asm.push_r(*host)?;
            }
        }
        if let Some(host) = self.sp_home
            && saved & (1u32 << 31) != 0
            && home_is_callee_saved(host)
        {
            self.asm.push_r(host)?;
        }
        let loads = self.masks.loads;
        for (guest, host) in &self.homes {
            if loads & (1u32 << guest) != 0 {
                self.asm.mov_rm(*host, &x_mem(*guest))?;
            }
        }
        if let Some(host) = self.sp_home
            && loads & (1u32 << 31) != 0
        {
            self.asm.mov_rm(host, &sp_mem())?;
        }
        Ok(false)
    }

    /// The shared epilogue's home half: spill every home to `CpuState`.
    ///
    /// This is the point where the dispatcher, the syscall layer and the T0 fallback regain
    /// control, so it must run on every exit path, including a call-pairing miss or a wild
    /// indirect target. The host registers themselves are restored by
    /// [Compiler::emit_home_restore] after any pending host call frames have been unwound.
    fn emit_home_epilogue(&mut self) -> Result<(), T1Error> {
        let stores = self.masks.stores;
        for (guest, host) in &self.homes {
            if stores & (1u32 << guest) != 0 {
                self.asm.mov_mr(&x_mem(*guest), *host)?;
            }
        }
        if let Some(host) = self.sp_home
            && stores & (1u32 << 31) != 0
        {
            self.asm.mov_mr(&sp_mem(), host)?;
        }
        Ok(())
    }

    /// Pop the host registers saved by the root prologue.
    ///
    /// Only valid after the shared epilogue has removed every pending host call frame, so the
    /// saved registers are the top of the host stack again.
    fn emit_home_restore(&mut self) -> Result<(), T1Error> {
        let saved = self.masks.saved;
        if let Some(host) = self.sp_home
            && saved & (1u32 << 31) != 0
            && home_is_callee_saved(host)
        {
            self.asm.pop_r(host)?;
        }
        for (guest, host) in self.homes.iter().rev() {
            if saved & (1u32 << guest) != 0 && home_is_callee_saved(*host) {
                self.asm.pop_r(*host)?;
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------- prologue

    /// Install \`CpuState::nzcv\` into EFLAGS in canonical sub polarity.
    ///
    /// EFLAGS image: \`CF = !C\`, \`ZF = Z\`, \`SF = N\`, \`OF = V\`. Built in \`eax\` from bits
    /// 31..28 of the NZCV word and installed with \`add al, 0x7f\` (OF) and \`sahf\` (the rest).
    fn emit_restore_flags(&mut self) -> Result<(), T1Error> {
        self.cost.restores += 1;
        // The host form already is the `sahf` image in AH (SF = N, ZF = Z, CF = !C) with V in
        // AL: `add al, 0x7f` installs OF and `sahf` the rest.
        self.asm.movzx_rm(HReg::EAX, &nzcv_mem(), Size::W16)?;
        self.asm.raw(ADD_AL_7F)?;
        self.asm.raw(SAHF)?;
        Ok(())
    }

    /// Pack canonical EFLAGS into `CpuState::nzcv` for a reader that needs `mask`.
    ///
    /// Callers must have normalised first, so that CF already means `!C`. The pack is the
    /// same three instructions for every mask (see [emit_pack]); the mask is only counted.
    fn emit_materialize_flags(&mut self, mask: FlagMask) -> Result<(), T1Error> {
        self.cost.materialisations += 1;
        self.cost.pack_masks[usize::from(mask.bits())] += 1;
        if mask != FlagMask::ALL {
            self.cost.partial_packs += 1;
        }
        emit_pack(&mut self.asm)
    }

    // ----------------------------------------------------------- flag state

    /// Convert the current producer's carry polarity to canonical sub polarity.
    fn normalize(&mut self, kind: FlagKind) -> Result<(), T1Error> {
        if !matches!(self.flags, Flags::Eflags(_)) {
            return Ok(());
        }
        match kind {
            FlagKind::Sub => {}
            FlagKind::Add => self.asm.raw(CMC)?,
            FlagKind::Logic => self.asm.raw(STC)?,
        }
        self.flags = Flags::Eflags(FlagKind::Sub);
        Ok(())
    }

    /// Normalise only when \`cond\` reads carry.
    fn normalize_for_cond(&mut self, cond: Option<Cond>) -> Result<(), T1Error> {
        let Some(cond) = cond else {
            return Ok(());
        };
        if !cond_uses_carry(cond) {
            return Ok(());
        }
        if let Flags::Eflags(kind) = self.flags {
            self.normalize(kind)?;
        }
        Ok(())
    }

    /// Make sure EFLAGS hold the guest flags, restoring them from \`nzcv\` if parked.
    fn require_flags(&mut self) -> Result<(), T1Error> {
        if let Flags::Eflags(_) = self.flags {
            return Ok(());
        }
        self.flag_sync = match self.flags {
            Flags::Parked(mask) => Some((mask, self.index)),
            _ => None,
        };
        self.emit_restore_flags()?;
        self.flags = Flags::Eflags(FlagKind::Sub);
        Ok(())
    }

    /// Spill the guest flags into \`CpuState::nzcv\` and free EFLAGS.
    ///
    /// Used where flags are live across a host sequence we cannot keep flag-clean *and* whose
    /// control flow forks (only CBZ/CBNZ/TBZ/TBNZ in this subset), so a \`pushfq\`/\`popfq\` pair
    /// cannot be balanced across both paths.
    fn park(&mut self) -> Result<(), T1Error> {
        match self.flags {
            // A parked tuple may be partial, but the join of everything reachable from here is
            // a subset of it, which is what lets a park-free block carry on without a pack.
            Flags::Parked(_) => Ok(()),
            Flags::Dead => {
                // Unreachable: `park` is only called where flags are live, and a dead flag
                // state always has a producer between here and the consumer.
                self.flags = Flags::Parked(FlagMask::ALL);
                Ok(())
            }
            Flags::Eflags(kind) => {
                if self.nzcv_synced() == Some(FlagMask::ALL) {
                    self.flags = Flags::Parked(FlagMask::ALL);
                    return Ok(());
                }
                self.normalize(kind)?;
                self.emit_materialize_flags(FlagMask::ALL)?;
                self.flags = Flags::Parked(FlagMask::ALL);
                Ok(())
            }
        }
    }

    // --------------------------------------------------------- helper calls

    /// Whether this compiler can emit a helper call for `inst`, and which kind.
    ///
    /// Returns `None` when the instruction keeps the whole-block refusal. The template needs
    /// chaining: with chaining off a block's root prologue loads only the homes it reads before
    /// writing them, so a mid-block call cannot spill a complete architectural register file.
    fn helper_kind(&self, inst: &Inst) -> Option<crate::helper::HelperKind> {
        if self.masks != all_homes(self.config) {
            return None;
        }
        // System mode has no direct host mapping for a guest address: every scalar and pair
        // load/store (including the vector forms) executes through the single-instruction
        // helper, which uses the caller's stage-1 memory object. A system instruction has no
        // memory operand, so it keeps the normal coverage rules and runs through the caller's
        // system-instruction thunk. Everything else splits the block and runs under the system
        // interpreter.
        if self.config.system_mem {
            let helper_sysreg =
                self.config.helper_sysreg && self.config.helper_calls && self.config.chain;
            if crate::helper::is_exclusive(&inst.op, inst.word) {
                return if helper_sysreg {
                    Some(crate::helper::HelperKind::Exclusive)
                } else {
                    None
                };
            }
            if crate::helper::is_system(&inst.op, inst.word) {
                return if helper_sysreg {
                    Some(crate::helper::HelperKind::System)
                } else {
                    None
                };
            }
            return match inst.op {
                Op::LoadStore { .. } | Op::LoadStorePair { .. } => {
                    Some(crate::helper::HelperKind::Memory)
                }
                // Scalar FP and Advanced SIMD without a native template: one interpreter step
                // inside the block instead of a dispatcher exit.
                ref op
                    if self.config.helper_calls
                        && self.config.chain
                        && crate::helper::is_fp_simd(op) =>
                {
                    Some(crate::helper::HelperKind::Pure)
                }
                _ => None,
            };
        }
        if !helper_available(self.config) {
            return None;
        }
        // `helper_available` is also true for a configuration that only has the native
        // templates, so the helper class itself is checked here.
        let coverage = crate::helper::Coverage::of(self.config);
        match crate::helper::classify_system(&inst.op, inst.word)? {
            kind @ crate::helper::HelperKind::Pure if coverage.pure => Some(kind),
            crate::helper::HelperKind::Pure => None,
            kind @ crate::helper::HelperKind::Memory if coverage.memory => Some(kind),
            crate::helper::HelperKind::Memory => None,
            // A user-mode translator has no machine model, so the system class is only live
            // when a caller asked for it and installs a thunk.
            kind @ crate::helper::HelperKind::System if self.config.helper_sysreg => Some(kind),
            crate::helper::HelperKind::System => None,
            // A user-mode translator has no machine-wide exclusive monitor; the system-mode
            // branch above is the only caller that installs one.
            crate::helper::HelperKind::Exclusive => None,
        }
    }

    /// Whether this instruction uses the native system load/store template.
    ///
    /// The template only covers the forms whose writeback the slow helper fallback can also
    /// reproduce without a double update of the base register: an offset, register-offset,
    /// literal or post-index-in-place access. A pre-index access updates the base home before
    /// the access, so a translation failure would re-run the helper against the new base and
    /// apply the writeback twice; those forms keep the single-instruction helper.
    fn native_memory(&self, inst: &Inst) -> bool {
        if !(self.config.system_mem
            && self.config.system_mem_native
            && self.config.helper_calls
            && self.config.chain)
        {
            return false;
        }
        if self.masks != all_homes(self.config) {
            return false;
        }
        match inst.op {
            Op::LoadStore {
                rt,
                addr,
                size: _,
                vector: false,
                ..
            } => self.native_memory_addr_ok(&addr, access_aliases_base(&addr, rt, None)),
            Op::LoadStorePair {
                rt,
                rt2,
                addr,
                size: _,
                vector: false,
                ..
            } => self.native_memory_addr_ok(&addr, access_aliases_base(&addr, rt, Some(rt2))),
            // FP/SIMD loads and stores: only with the inline TLB (the thunk's payload is
            // general-purpose), see [Compiler::emit_native_vector_memory].
            Op::LoadStore {
                addr,
                size,
                vector: true,
                ..
            } if self.config.system_tlb.is_some() && matches!(size, 1 | 2 | 4 | 8 | 16) => {
                self.native_memory_addr_ok(&addr, false)
            }
            Op::LoadStorePair {
                addr,
                size,
                vector: true,
                ..
            } if self.config.system_tlb.is_some() && matches!(size, 4 | 8 | 16) => {
                self.native_memory_addr_ok(&addr, false)
            }
            _ => false,
        }
    }

    /// The address forms [Compiler::native_memory] can fall back from without a side effect.
    fn native_memory_addr_ok(&self, addr: &MemAddr, aliases_base: bool) -> bool {
        match addr {
            MemAddr::Offset { .. } | MemAddr::Register { .. } | MemAddr::Literal { .. } => true,
            // With template shapes on, a post-index whose base has a home and does not alias
            // the access is an in-place add after the access: the base is still original when
            // a fallback helper runs. Everything else (including zero-shape mode) writes the
            // new base into r11 before the access and is left to the helper.
            MemAddr::PostIndex { rn, .. } => {
                self.config.template_shapes
                    && !aliases_base
                    && (self.sp_aware_home(*rn).is_some() || self.config.system_tlb.is_some())
            }
            // Same rule for a pre-index: the template accesses `base + imm` and adds the
            // immediate to the home only after the access succeeded (see
            // [Compiler::emit_native_memory]), so a fallback helper still sees the original base.
            MemAddr::PreIndex { rn, .. } => {
                self.config.template_shapes
                    && !aliases_base
                    && (self.sp_aware_home(*rn).is_some() || self.config.system_tlb.is_some())
            }
        }
    }

    /// Emit a native system-load/store template.
    ///
    /// The effective address is materialised in `r11`, the per-invocation memory-operation
    /// thunk (installed by [crate::T1::run_block_system]) translates it through the guest's
    /// stage-1 MMU and performs the page-locked access, and the result is moved with native
    /// instructions. The Rust callee clobbers the caller-saved guest homes, so `r8`..`r11`
    /// and the state/frame pointers are saved around the call; every callee-saved home is
    /// preserved by the System V ABI. The cold path is the ordinary single-instruction helper,
    /// which reproduces the interpreter's exact fault, MMIO and SMC behaviour.
    fn emit_native_memory(&mut self, inst: &Inst) -> Result<(), T1Error> {
        if matches!(
            inst.op,
            Op::LoadStore { vector: true, .. } | Op::LoadStorePair { vector: true, .. }
        ) {
            return self.emit_native_vector_memory(inst);
        }
        let (rt, rt2, addr, size, signed, load, reg64, pair) = match inst.op {
            Op::LoadStore {
                rt,
                addr,
                size,
                signed,
                load,
                reg64,
                vector: false,
            } => (rt, XZR, addr, size, signed, load, reg64, false),
            Op::LoadStorePair {
                rt,
                rt2,
                addr,
                size,
                load,
                signed,
                vector: false,
            } => (rt, rt2, addr, size, signed, load, true, true),
            _ => return Err(unsupported(inst)),
        };
        let aliased = access_aliases_base(&addr, rt, if pair { Some(rt2) } else { None });
        let parked = self.park_for_helper()?;
        self.flush_value_cache()?;
        self.values.reset();
        // A writeback whose base has no home: the new base is computed from the VA in r11
        // after the access (`va + post_adjust`) and stored to the guest register.
        let mut post_adjust = None;
        let address = match addr {
            MemAddr::PreIndex { rn, imm } | MemAddr::PostIndex { rn, imm }
                if self.sp_aware_home(rn).is_none() =>
            {
                let pre = matches!(addr, MemAddr::PreIndex { .. });
                let base = self.base_reg(rn)?;
                post_adjust = Some(if pre { 0 } else { imm });
                Address {
                    base,
                    disp: if pre { imm as i32 } else { 0 },
                    index: None,
                    scale: 1,
                    writeback: Some(Writeback {
                        rn,
                        addr: HReg::R11,
                        in_place: None,
                    }),
                }
            }
            // A pre-index whose base has a home (native_memory_addr_ok): access `base + imm`,
            // then add the immediate in place once the access succeeded.
            MemAddr::PreIndex { rn, imm } => {
                let base = self.base_reg(rn)?;
                Address {
                    base,
                    disp: imm as i32,
                    index: None,
                    scale: 1,
                    writeback: Some(Writeback {
                        rn,
                        addr: base,
                        in_place: Some(imm),
                    }),
                }
            }
            _ => self.emit_address(&addr, inst, size, aliased)?,
        };
        // r11 = effective guest virtual address, in one `lea`.
        let mut va = Mem::base_disp(address.base, address.disp);
        if let Some(index) = address.index {
            va = va.index(index, address.scale)?;
        }
        self.asm.lea(HReg::R11, &va)?;
        let accessed = self.asm.label();
        let done = self.asm.label();
        // With the inline TLB the hit path is straight-line: it falls through into the
        // access's tail and jumps over the out-of-line miss path, which rejoins the tail
        // with the thunk's value(s) in SC1/SC2. The tail is emitted once, from the state at
        // the hit; the miss path starts from that state too, and the helper path from the
        // state after the tail, as when the miss path was laid out in front of the tail.
        let mut after_tail = None;
        if let Some(tlb) = self.config.system_tlb {
            let miss = self.asm.label();
            self.emit_system_tlb_access(tlb, rt, rt2, size, load, pair, miss)?;
            let at_hit = (self.flags, self.values, self.rdirty, self.flag_save);
            self.asm.bind(accessed)?;
            self.emit_native_memory_tail(
                &address,
                post_adjust,
                rt,
                rt2,
                size,
                signed,
                reg64,
                load,
                pair,
                parked,
            )?;
            after_tail = Some((self.flags, self.values, self.rdirty, self.flag_save));
            self.asm.jmp(done)?;
            self.asm.bind(miss)?;
            (self.flags, self.values, self.rdirty, self.flag_save) = at_hit;
        }
        // A counted loop's slow path runs under the static map: hand the loop homes back
        // here (the thunk and the helper see `CpuState`), take them again where it rejoins.
        // Likewise spill any cached vector registers before calling Rust (which clobbers
        // caller-saved XMMs) and reload them on rejoin.
        let looped = self.loop_map_live();
        if looped {
            self.release_loop_registers()?;
        }
        if self.vcache.enabled() {
            let mut cold = self.vcache;
            cold.flush(&mut self.asm)?;
        }
        // Store payloads are read before the call and written to the stack slot the thunk
        // uses; a load leaves the slot for the callee to fill.
        if !load {
            let store_size = Size::Q64;
            if rt == XZR {
                self.asm.mov_ri(SC1, 0)?;
            } else {
                self.load_zr(SC1, rt, store_size)?;
            }
            if pair {
                if rt2 == XZR {
                    self.asm.mov_ri(SC2, 0)?;
                } else {
                    self.load_zr(SC2, rt2, store_size)?;
                }
            }
        }
        let request = u64::from(!load) | ((size as u64) << 8) | if pair { 4 } else { 0 };
        let slow_frame = self.asm.label();
        let slow = self.asm.label();
        if let Some(stub) = self.shared_home.and_then(|home| home.sys_mem) {
            // The shared stub performs the thunk call out of line ([emit_sys_mem_stub]).
            self.asm.mov_ri(SC0, request as i64)?;
            self.emit_external_call(stub)?;
            self.asm.jcc(X86Cond::Ne, slow)?;
        } else {
        // Save the caller-saved guest homes and the two ABI pointers the Rust callee would
        // otherwise clobber; push the VA too so the slow path can still re-derive nothing.
        self.asm.push_r(HReg::R8)?;
        self.asm.push_r(HReg::R9)?;
        self.asm.push_r(HReg::R10)?;
        self.asm.push_r(HReg::R11)?;
        self.asm.push_r(HReg::RDI)?;
        self.asm.push_r(HReg::RSI)?;
        // r10 is caller-saved and the Rust thunk may clobber it, so the old rsp lives in
        // the payload block itself (slot 2) until the call returns.
        self.asm.mov_rr(SC0, HReg::RSP)?;
        self.asm.and_ri(HReg::RSP, -16)?;
        self.asm.alu_ri(AluOp::Sub, HReg::RSP, 32)?;
        self.asm.mov_mr(&Mem::base_disp(HReg::RSP, 16), SC0)?;
        if !load {
            self.asm.mov_mr(&Mem::base_disp(HReg::RSP, 0), SC1)?;
            if pair {
                self.asm.mov_mr(&Mem::base_disp(HReg::RSP, 8), SC2)?;
            }
        }
        load_frame(&mut self.asm, SC0)?;
        self.asm
            .mov_rm(SC0, &frame_mem(SC0, crate::call::HELPER_OFF))?;
        self.asm.test_rr(SC0, SC0)?;
        self.asm.jcc(X86Cond::E, slow_frame)?;
        self.asm.mov_rm(
            HReg::RDI,
            &Mem::base_disp(SC0, crate::helper::PROBE_MEM_OFF),
        )?;
        self.asm.mov_ri(HReg::RDX, request as i64)?;
        self.asm.mov_rr(HReg::RSI, HReg::R11)?;
        self.asm.mov_rr(HReg::RCX, HReg::RSP)?;
        // The context pointer stays in rax; call straight through its field so rcx can hold
        // the payload pointer (a register-indirect call would overwrite the argument).
        let fp_trap = self.config.fp_trap_active();
        if fp_trap {
            crate::neon::emit_mxcsr_load(&mut self.asm, crate::FP_HOST_MXCSR)?;
        }
        self.asm
            .call_m(&Mem::base_disp(SC0, crate::helper::MEMORY_OP_OFF))?;
        if fp_trap {
            crate::neon::emit_mxcsr_load(&mut self.asm, crate::FP_TRAP_MXCSR)?;
        }
        self.asm.test_rr(HReg::RAX, HReg::RAX)?;
        self.asm.jcc(X86Cond::Ne, slow_frame)?;
        if load {
            self.asm.mov_rm(SC1, &Mem::base_disp(HReg::RSP, 0))?;
            if pair {
                self.asm.mov_rm(SC2, &Mem::base_disp(HReg::RSP, 8))?;
            }
        }
        self.asm.mov_rm(HReg::RSP, &Mem::base_disp(HReg::RSP, 16))?;
        self.asm.pop_r(HReg::RSI)?;
        self.asm.pop_r(HReg::RDI)?;
        self.asm.pop_r(HReg::R11)?;
        self.asm.pop_r(HReg::R10)?;
        self.asm.pop_r(HReg::R9)?;
        self.asm.pop_r(HReg::R8)?;
        }
        if looped {
            self.emit_loop_reacquire()?;
            self.loop_regs.released = false;
        }
        if self.vcache.enabled() {
            let mut reload = self.vcache;
            reload.reload_all(&mut self.asm)?;
        }
        match after_tail {
            // Back into the tail behind the inline TLB hit.
            Some(state) => {
                self.asm.jmp(accessed)?;
                (self.flags, self.values, self.rdirty, self.flag_save) = state;
            }
            None => {
                self.asm.bind(accessed)?;
                self.emit_native_memory_tail(
                &address,
                post_adjust,
                rt,
                rt2,
                size,
                signed,
                reg64,
                load,
                pair,
                parked,
            )?;
                self.asm.jmp(done)?;
            }
        }
        if looped {
            self.loop_regs.released = true;
        }
        self.asm.bind(slow_frame)?;
        if self.shared_home.and_then(|home| home.sys_mem).is_none() {
        self.asm.mov_rm(HReg::RSP, &Mem::base_disp(HReg::RSP, 16))?;
        self.asm.pop_r(HReg::RSI)?;
        self.asm.pop_r(HReg::RDI)?;
        self.asm.pop_r(HReg::R11)?;
        self.asm.pop_r(HReg::R10)?;
        self.asm.pop_r(HReg::R9)?;
        self.asm.pop_r(HReg::R8)?;
        }
        self.asm.bind(slow)?;
        self.emit_helper_call(inst)?;
        if looped {
            self.emit_loop_reacquire()?;
            self.loop_regs.released = false;
        }
        if self.vcache.enabled() {
            let mut reload = self.vcache;
            reload.reload_all(&mut self.asm)?;
        }
        self.asm.bind(done)?;
        Ok(())
    }

    /// The common tail of a native system load/store: the base writeback and the loaded
    /// value(s), from the VA in r11 and the value(s) in SC1/SC2.
    #[allow(clippy::too_many_arguments)]
    fn emit_native_memory_tail(
        &mut self,
        address: &Address,
        post_adjust: Option<i64>,
        rt: Reg,
        rt2: Reg,
        size: u8,
        signed: bool,
        reg64: bool,
        load: bool,
        pair: bool,
        parked: FlagMask,
    ) -> Result<(), T1Error> {
        if let Some(delta) = post_adjust {
            // r11 still holds the VA on both paths; turn it into the new base first.
            if delta != 0 {
                self.asm
                    .lea(HReg::R11, &Mem::base_disp(HReg::R11, delta as i32))?;
            }
            self.emit_writeback(address.writeback)?;
        }
        if load {
            self.emit_loaded_from_reg(rt, SC1, size, signed, reg64)?;
            if pair {
                self.emit_loaded_from_reg(rt2, SC2, size, signed, true)?;
            }
        }
        if post_adjust.is_none() {
            self.emit_writeback(address.writeback)?;
        }
        self.flags = Flags::Parked(parked);
        Ok(())
    }

    /// The native system template for an FP/SIMD load or store (`LDR`/`STR` B/H/S/D/Q,
    /// `LDP`/`STP` S/D/Q).
    ///
    /// The inline TLB ([T1Config::system_tlb]) proves a RAM page the access may touch; the
    /// value then moves between the host page and `CpuState::v` through the scratch
    /// registers, 8 bytes at a time (a load zeroes the rest of the 128-bit register, and marks
    /// it for the lazy V/Z alias). On a miss the memory thunk is asked to *probe* the access
    /// (translate and check it and fill the inline TLB, without touching memory) and the
    /// instruction runs through the single-instruction helper, so the next execution hits.
    /// Writeback forms follow [Compiler::emit_native_memory]: the base changes only on the
    /// hit path, after the access; the helper performs its own.
    fn emit_native_vector_memory(&mut self, inst: &Inst) -> Result<(), T1Error> {
        let (rt, rt2, addr, size, load, pair) = match inst.op {
            Op::LoadStore {
                rt,
                addr,
                size,
                load,
                vector: true,
                ..
            } => (rt, rt, addr, size, load, false),
            Op::LoadStorePair {
                rt,
                rt2,
                addr,
                size,
                load,
                vector: true,
                ..
            } => (rt, rt2, addr, size, load, true),
            _ => return Err(unsupported(inst)),
        };
        let Some(tlb) = self.config.system_tlb else {
            return Err(unsupported(inst));
        };
        let parked = self.park_for_helper()?;
        self.flush_value_cache()?;
        self.values.reset();
        let mut post_adjust = None;
        let address = match addr {
            MemAddr::PreIndex { rn, imm } | MemAddr::PostIndex { rn, imm }
                if self.sp_aware_home(rn).is_none() =>
            {
                let pre = matches!(addr, MemAddr::PreIndex { .. });
                let base = self.base_reg(rn)?;
                post_adjust = Some(if pre { 0 } else { imm });
                Address {
                    base,
                    disp: if pre { imm as i32 } else { 0 },
                    index: None,
                    scale: 1,
                    writeback: Some(Writeback {
                        rn,
                        addr: HReg::R11,
                        in_place: None,
                    }),
                }
            }
            MemAddr::PreIndex { rn, imm } => {
                let base = self.base_reg(rn)?;
                Address {
                    base,
                    disp: imm as i32,
                    index: None,
                    scale: 1,
                    writeback: Some(Writeback {
                        rn,
                        addr: base,
                        in_place: Some(imm),
                    }),
                }
            }
            _ => self.emit_address(&addr, inst, size, false)?,
        };
        let mut va = Mem::base_disp(address.base, address.disp);
        if let Some(index) = address.index {
            va = va.index(index, address.scale)?;
        }
        self.asm.lea(HReg::R11, &va)?;
        let total = i32::from(size) * if pair { 2 } else { 1 };
        let miss = self.asm.label();
        let slow = self.asm.label();
        let done = self.asm.label();
        let before_vcache = self.vcache;
        // SC0 = host address - VA on a hit; indexed directly with the VA in r11.
        self.emit_system_tlb_addend(tlb, total, load, miss)?;
        let x0 = rox_asm::Xmm::X0;
        let regs = if pair { &[rt, rt2][..] } else { &[rt][..] };
        for (n, &reg) in regs.iter().enumerate() {
            let at = n as i32 * i32::from(size);
            let mem = Mem::base_disp(SC0, at).index(HReg::R11, 1)?;
            let v_disp = core::mem::offset_of!(CpuState, v) as i32 + 16 * i32::from(reg);
            let cached = self.vcache.enabled() && self.vcache.admits(reg);
            match (size, load) {
                (16 | 8 | 4, true) if cached => {
                    let host = rox_asm::Xmm::new(self.vcache.dst(&mut self.asm, reg)?)?;
                    match size {
                        16 => self.asm.vmovdqu_load(host, &mem)?,
                        8 => self.asm.vmovq_load(host, &mem)?,
                        _ => self.asm.vmovd_load(host, &mem)?,
                    }
                    if size != 16 {
                        self.vcache.note_zero_extended(reg, size == 8);
                    }
                }
                (16 | 8 | 4, false) if cached => {
                    let host = rox_asm::Xmm::new(self.vcache.src(&mut self.asm, reg)?)?;
                    match size {
                        16 => self.asm.vmovdqu_store(&mem, host)?,
                        8 => self.asm.vmovq_store(&mem, host)?,
                        _ => self.asm.vmovd_store(&mem, host)?,
                    }
                }
                (16 | 8 | 4 | 2 | 1, true) => {
                    match size {
                        16 => self.asm.vmovdqu_load(x0, &mem)?,
                        8 => self.asm.vmovq_load(x0, &mem)?,
                        4 => self.asm.vmovd_load(x0, &mem)?,
                        _ => {
                            let width = if size == 2 { Size::W16 } else { Size::B8 };
                            self.asm.movzx_rm(SC1.with_size(Size::D32), &mem, width)?;
                            crate::neon::movd_xmm_gpr(&mut self.asm, 0, SC1)?;
                        }
                    }
                    crate::neon::store_v128(
                        &mut crate::neon::Emit::new(&mut self.asm, &mut self.vcache),
                        v_disp,
                        0,
                    )?;
                }
                (16 | 8 | 4, false) => {
                    crate::neon::load_v128(
                        &mut crate::neon::Emit::new(&mut self.asm, &mut self.vcache),
                        0,
                        v_disp,
                    )?;
                    match size {
                        16 => self.asm.vmovdqu_store(&mem, x0)?,
                        8 => self.asm.vmovq_store(&mem, x0)?,
                        _ => self.asm.vmovd_store(&mem, x0)?,
                    }
                }
                (1 | 2, false) => {
                    self.vcache.flush_reg(&mut self.asm, reg)?;
                    let width = if size == 2 { Size::W16 } else { Size::B8 };
                    self.asm
                        .mov_rm(SC1.with_size(width), &Mem::base_disp(STATE, v_disp))?;
                    self.asm.mov_mr(&mem, SC1.with_size(width))?;
                }
                _ => return Err(unsupported(inst)),
            }
        }
        self.sync_vector_alias(load, regs)?;
        if let Some(delta) = post_adjust
            && delta != 0
        {
            self.asm
                .lea(HReg::R11, &Mem::base_disp(HReg::R11, delta as i32))?;
        }
        self.emit_writeback(address.writeback)?;
        self.flags = Flags::Parked(parked);
        self.asm.jmp(done)?;
        // Miss: probe through the memory thunk so the inline TLB learns the page, then let
        // the helper perform the access. Spill pre-access vector cache state first and reload
        // post-access state afterwards so both paths join cleanly at `done`.
        self.asm.bind(miss)?;
        let looped = self.loop_map_live();
        if looped {
            self.release_loop_registers()?;
        }
        if before_vcache.enabled() {
            let mut cold = before_vcache;
            cold.flush(&mut self.asm)?;
        }
        let request = u64::from(!load) | ((total as u64) << 8) | crate::config::SYSTEM_MEMORY_PROBE;
        if let Some(stub) = self.shared_home.and_then(|home| home.sys_mem) {
            // The shared stub performs the probe out of line; its status is irrelevant here.
            self.asm.mov_ri(SC0, request as i64)?;
            self.emit_external_call(stub)?;
        } else {
        self.asm.push_r(HReg::R8)?;
        self.asm.push_r(HReg::R9)?;
        self.asm.push_r(HReg::R10)?;
        self.asm.push_r(HReg::R11)?;
        self.asm.push_r(HReg::RDI)?;
        self.asm.push_r(HReg::RSI)?;
        self.asm.mov_rr(SC0, HReg::RSP)?;
        self.asm.and_ri(HReg::RSP, -16)?;
        self.asm.alu_ri(AluOp::Sub, HReg::RSP, 32)?;
        self.asm.mov_mr(&Mem::base_disp(HReg::RSP, 16), SC0)?;
        let skip = self.asm.label();
        load_frame(&mut self.asm, SC0)?;
        self.asm
            .mov_rm(SC0, &frame_mem(SC0, crate::call::HELPER_OFF))?;
        self.asm.test_rr(SC0, SC0)?;
        self.asm.jcc(X86Cond::E, skip)?;
        self.asm.mov_rm(
            HReg::RDI,
            &Mem::base_disp(SC0, crate::helper::PROBE_MEM_OFF),
        )?;
        self.asm.mov_ri(HReg::RDX, request as i64)?;
        self.asm.mov_rr(HReg::RSI, HReg::R11)?;
        self.asm.mov_rr(HReg::RCX, HReg::RSP)?;
        let fp_trap = self.config.fp_trap_active();
        if fp_trap {
            crate::neon::emit_mxcsr_load(&mut self.asm, crate::FP_HOST_MXCSR)?;
        }
        self.asm
            .call_m(&Mem::base_disp(SC0, crate::helper::MEMORY_OP_OFF))?;
        if fp_trap {
            crate::neon::emit_mxcsr_load(&mut self.asm, crate::FP_TRAP_MXCSR)?;
        }
        self.asm.bind(skip)?;
        self.asm.mov_rm(HReg::RSP, &Mem::base_disp(HReg::RSP, 16))?;
        self.asm.pop_r(HReg::RSI)?;
        self.asm.pop_r(HReg::RDI)?;
        self.asm.pop_r(HReg::R11)?;
        self.asm.pop_r(HReg::R10)?;
        self.asm.pop_r(HReg::R9)?;
        self.asm.pop_r(HReg::R8)?;
        }
        self.asm.bind(slow)?;
        self.emit_helper_call(inst)?;
        if looped {
            self.emit_loop_reacquire()?;
            self.loop_regs.released = false;
        }
        if self.vcache.enabled() {
            let mut reload = self.vcache;
            reload.reload_all(&mut self.asm)?;
        }
        self.asm.bind(done)?;
        Ok(())
    }

    /// SC0 = [crate::config::system_tlb_index] of the VA in `r11`, times the entry size: one
    /// shift and one mask straight into the byte offset. Touches EFLAGS.
    fn emit_system_tlb_index(&mut self) -> Result<(), T1Error> {
        let entry_shift = crate::config::SYSTEM_TLB_ENTRY_BYTES.trailing_zeros() as u8;
        self.asm.mov_rr(SC0, HReg::R11)?;
        self.asm
            .shift_r(ShiftOp::Shr, SC0, ShiftCount::Imm(12 - entry_shift))?;
        self.asm.alu_ri(
            AluOp::And,
            SC0.with_size(Size::D32),
            ((crate::config::SYSTEM_TLB_ENTRIES - 1) << entry_shift) as i64,
        )?;
        Ok(())
    }

    /// Load the inline TLB base address into `dst`: either from `CpuState::jit_system_tlb`
    /// when `tlb == SYSTEM_TLB_DYNAMIC`, or as an immediate constant otherwise.
    fn emit_load_system_tlb_base_to(&mut self, dst: HReg, tlb: u64) -> Result<(), T1Error> {
        if tlb == crate::config::SYSTEM_TLB_DYNAMIC {
            self.asm.mov_rm(
                dst,
                &Mem::base_disp(
                    STATE,
                    core::mem::offset_of!(CpuState, jit_system_tlb) as i32,
                ),
            )?;
        } else {
            self.asm.movabs(dst, tlb)?;
        }
        Ok(())
    }

    /// The tag check of the inline TLB: with the guest VA in `r11`, leave the host-minus-VA
    /// addend of an access of `total` bytes in SC0, or jump to `miss` (page crossing
    /// included). Touches SC0, SC2 (and SC1 when the TLB base is not loop-hoisted) and EFLAGS.
    fn emit_system_tlb_addend(
        &mut self,
        tlb: u64,
        total: i32,
        load: bool,
        miss: Label,
    ) -> Result<(), T1Error> {
        // SC0 = system_tlb_index(va) * entry bytes.
        self.emit_system_tlb_index()?;
        let tlb_base = if self.loop_map_live()
            && let Some(hoisted) = self.loop_regs.tlb
        {
            hoisted
        } else {
            self.emit_load_system_tlb_base_to(SC1, tlb)?;
            SC1
        };
        if total == 1 {
            self.asm.mov_rr(SC2, HReg::R11)?;
        } else {
            self.asm.lea(SC2, &Mem::base_disp(HReg::R11, total - 1))?;
        }
        self.asm.alu_ri(AluOp::And, SC2, -4096)?;
        if self.loop_map_live()
            && let Some(ctx_reg) = self.loop_regs.tlb_ctx
        {
            self.asm.alu_rr(AluOp::Or, SC2, ctx_reg)?;
        } else {
            self.asm.alu_rm(
                AluOp::Or,
                SC2,
                &Mem::base_disp(tlb_base, crate::config::SYSTEM_TLB_CONTEXT_OFF),
            )?;
        }
        let tag = if load {
            crate::config::SYSTEM_TLB_READ_OFF
        } else {
            crate::config::SYSTEM_TLB_WRITE_OFF
        };
        self.asm.alu_rm(
            AluOp::Cmp,
            SC2,
            &Mem::base_disp(tlb_base, tag).index(SC0, 1)?,
        )?;
        self.asm.jcc(X86Cond::Ne, miss)?;
        self.asm.mov_rm(
            SC0,
            &Mem::base_disp(tlb_base, crate::config::SYSTEM_TLB_ADDEND_OFF).index(SC0, 1)?,
        )?;
        Ok(())
    }

    /// The inline TLB fast path of a native system memory template ([T1Config::system_tlb]).
    ///
    /// `r11` holds the guest VA. An access inside one page whose entry tag matches is done
    /// with one host access at `va + addend` and jumps to `accessed` with a load's value in
    /// SC1 (and SC2 for a pair); anything else falls through to the thunk path. Only the
    /// scratch registers are touched, and the host flags are parked by the caller.
    #[allow(clippy::too_many_arguments)]
    fn emit_system_tlb_access(
        &mut self,
        tlb: u64,
        rt: Reg,
        rt2: Reg,
        size: u8,
        load: bool,
        pair: bool,
        miss: Label,
    ) -> Result<(), T1Error> {
        let total = i32::from(size) * if pair { 2 } else { 1 };
        // SC0 = host address - VA: the accesses below index it with the VA in r11.
        self.emit_system_tlb_addend(tlb, total, load, miss)?;
        let element = |reg: HReg| match size {
            1 => reg.with_size(Size::B8),
            2 => reg.with_size(Size::W16),
            4 => reg.with_size(Size::D32),
            _ => reg,
        };
        let access_load = |this: &mut Self, dst: HReg, disp: i32| -> Result<(), T1Error> {
            let mem = Mem::base_disp(SC0, disp).index(HReg::R11, 1)?;
            match size {
                1 => this
                    .asm
                    .movzx_rm(dst.with_size(Size::D32), &mem, Size::B8)?,
                2 => this
                    .asm
                    .movzx_rm(dst.with_size(Size::D32), &mem, Size::W16)?,
                4 => this.asm.mov_rm(dst.with_size(Size::D32), &mem)?,
                _ => this.asm.mov_rm(dst, &mem)?,
            }
            Ok(())
        };
        if load {
            access_load(self, SC1, 0)?;
            if pair {
                access_load(self, SC2, i32::from(size))?;
            }
        } else {
            if rt == XZR {
                self.asm.mov_ri(SC1, 0)?;
            } else {
                self.load_zr(SC1, rt, Size::Q64)?;
            }
            self.asm
                .mov_mr(&Mem::base_disp(SC0, 0).index(HReg::R11, 1)?, element(SC1))?;
            if pair {
                if rt2 == XZR {
                    self.asm.mov_ri(SC1, 0)?;
                } else {
                    self.load_zr(SC1, rt2, Size::Q64)?;
                }
                self.asm.mov_mr(
                    &Mem::base_disp(SC0, i32::from(size)).index(HReg::R11, 1)?,
                    element(SC1),
                )?;
            }
        }
        Ok(())
    }

    /// Write a loaded value held in a host register with the guest's extension rules.
    ///
    /// This is [Compiler::emit_load] with its memory operand replaced by `src`: the thunk
    /// already performed the access, so the template only has to apply the size/extension
    /// semantics and store an unmapped destination back to `CpuState`.
    fn emit_loaded_from_reg(
        &mut self,
        rt: Reg,
        src: HReg,
        size: u8,
        signed: bool,
        reg64: bool,
    ) -> Result<(), T1Error> {
        if rt == XZR {
            return Ok(());
        }
        let target = self.write_reg(rt);
        let store_back = target.is_none();
        let dst = target.unwrap_or(SC1);
        match (size, signed, reg64) {
            (8, _, _) => self.asm.mov_rr(dst, src)?,
            (4, true, true) => self.asm.movsxd_rr(dst, src.with_size(Size::D32))?,
            (4, _, _) => self
                .asm
                .mov_rr(dst.with_size(Size::D32), src.with_size(Size::D32))?,
            (2, false, _) => self
                .asm
                .movzx_rr(dst.with_size(Size::D32), src.with_size(Size::W16))?,
            (2, true, true) => self.asm.movsx_rr(dst, src.with_size(Size::W16))?,
            (2, true, false) => self
                .asm
                .movsx_rr(dst.with_size(Size::D32), src.with_size(Size::W16))?,
            (1, false, _) => self
                .asm
                .movzx_rr(dst.with_size(Size::D32), src.with_size(Size::B8))?,
            (1, true, true) => self.asm.movsx_rr(dst, src.with_size(Size::B8))?,
            (1, true, false) => self
                .asm
                .movsx_rr(dst.with_size(Size::D32), src.with_size(Size::B8))?,
            _ => {
                return Err(T1Error::Unsupported {
                    pc: 0,
                    word: 0,
                    what: "native load width",
                });
            }
        }
        if store_back {
            self.spill(rt, SC1)?;
        }
        Ok(())
    }

    /// Whether a loop or region map is live at this point (and not yet handed back).
    fn loop_map_live(&self) -> bool {
        self.loop_regs.active && !self.loop_regs.released
    }

    /// Make every guest register architectural in `CpuState`: spill each host register that
    /// holds one. Under a loop or region map that is the static homes still holding their own
    /// register plus the loop/region homes the block writes (a released static home's register
    /// is already in `CpuState`, or in a region home).
    fn emit_home_spill_all(&mut self) -> Result<(), T1Error> {
        let live = self.loop_map_live();
        let evicted = if live { self.loop_regs.evicted } else { 0 };
        for (guest, host) in &self.homes {
            if evicted & (1 << guest) == 0 {
                self.asm.mov_mr(&x_mem(*guest), *host)?;
            }
        }
        if let Some(host) = self.sp_home
            && evicted >> 31 == 0
        {
            self.asm.mov_mr(&sp_mem(), host)?;
        }
        if live {
            for i in 0..self.loop_regs.promoted.len() {
                let (guest, host, written) = self.loop_regs.promoted[i];
                if written && self.may_be_dirty(guest) {
                    self.asm.mov_mr(&guest_slot(guest), host)?;
                }
            }
        }
        Ok(())
    }

    /// Whether the loop or region home of `guest` may hold a value `CpuState` does not have
    /// yet on the path being emitted ([Compiler::rdirty]).
    fn may_be_dirty(&self, guest: u8) -> bool {
        guest >= 32 || self.rdirty & (1 << guest) != 0
    }

    /// Reload every host register that holds a guest register from `CpuState`, under the map
    /// that is live here (the inverse of [Compiler::emit_home_spill_all]).
    fn emit_home_reload_all(&mut self) -> Result<(), T1Error> {
        let live = self.loop_map_live();
        let evicted = if live { self.loop_regs.evicted } else { 0 };
        for (guest, host) in &self.homes {
            if evicted & (1 << guest) == 0 {
                self.asm.mov_rm(*host, &x_mem(*guest))?;
            }
        }
        if let Some(host) = self.sp_home
            && evicted >> 31 == 0
        {
            self.asm.mov_rm(host, &sp_mem())?;
        }
        if live {
            for i in 0..self.loop_regs.promoted.len() {
                let (guest, host, _) = self.loop_regs.promoted[i];
                self.asm.mov_rm(host, &guest_slot(guest))?;
            }
        }
        Ok(())
    }

    /// Reload the whole static map from `CpuState`, which holds every guest register: the
    /// exit of a path that leaves the block right after a host call, whatever map was live.
    fn emit_static_reload_all(&mut self) -> Result<(), T1Error> {
        for (guest, host) in &self.homes {
            self.asm.mov_rm(*host, &x_mem(*guest))?;
        }
        if let Some(host) = self.sp_home {
            self.asm.mov_rm(host, &sp_mem())?;
        }
        Ok(())
    }

    /// Make the guest flags architecturally visible before a helper call.
    ///
    /// Returns the mask the parked tuple is known to hold, which becomes the block's flag state
    /// again after the call: the SVE instructions the template covers never write NZCV, so the
    /// bits the block was already carrying are still the right ones. The host EFLAGS are dead
    /// after the call either way.
    fn park_for_helper(&mut self) -> Result<FlagMask, T1Error> {
        match self.flags {
            Flags::Parked(mask) => Ok(mask),
            Flags::Dead => {
                self.flags = Flags::Parked(FlagMask::ALL);
                Ok(FlagMask::ALL)
            }
            Flags::Eflags(kind) => {
                self.normalize(kind)?;
                self.emit_materialize_flags(FlagMask::ALL)?;
                self.flags = Flags::Parked(FlagMask::ALL);
                Ok(FlagMask::ALL)
            }
        }
    }

    /// The native SVE/SME template for `op`, when the configuration enables it.
    ///
    /// Templates with a cold helper fallback need the single-instruction helper live (the same
    /// precondition as NEON FP), and the page-probed load/store pair also needs
    /// [T1Config::helper_memory]: without a memory object the probe could not prove the range
    /// safe, so the block keeps the whole-block refusal instead of risking a host fault.
    fn native_sve(&self, op: &Op) -> Option<crate::sve::Native> {
        if !self.config.native_sve {
            return None;
        }
        let native = crate::sve::plan(op)?;
        if native.needs_helper()
            && !(self.config.helper_calls
                && self.config.chain
                && self.masks == all_homes(self.config))
        {
            return None;
        }
        if native.needs_memory() && !self.config.helper_memory {
            return None;
        }
        Some(native)
    }

    /// The native NEON template for `op`, when the configuration enables it.
    ///
    /// The floating-point templates need the single-instruction helper as their cold fallback,
    /// so they are only selected when the helper class is live and the block moves every home
    /// (the same precondition [Compiler::helper_kind] applies). The integer templates are
    /// unconditional.
    fn native_neon(&self, inst: &Inst) -> Option<crate::neon::Native> {
        if !self.config.native_neon {
            return None;
        }
        let native = crate::neon::plan(&inst.op, inst.word)?;
        if native.needs_helper()
            && !(self.config.helper_calls
                && self.config.chain
                && self.masks == all_homes(self.config))
        {
            return None;
        }
        // A structure load/store addresses guest memory directly, which a system MMU forbids
        // unless the inline TLB proves the span first (see [Compiler::emit_native_neon]).
        if self.config.system_mem
            && native.base_register().is_some()
            && (self.config.system_tlb.is_none()
                || native.needs_helper()
                || native.memory_access().is_none()
                || !self.config.helper_calls
                || !self.config.chain
                || self.masks != all_homes(self.config))
        {
            return None;
        }
        Some(native)
    }

    /// Emit a native NEON template.
    ///
    /// The contract is the SVE one: the template clobbers EFLAGS and leaves NZCV alone, so the
    /// guest flags are parked, the value cache is flushed and dropped, and the parked mask is
    /// restored afterwards. A floating-point template owns a cold helper call for the cases its
    /// fast path cannot reproduce exactly; it is emitted after the fast path's `jmp done`, so
    /// the fallback costs code space and nothing on the hot path.
    fn emit_native_neon(
        &mut self,
        native: crate::neon::Native,
        inst: &Inst,
    ) -> Result<(), T1Error> {
        let mut parked = self.park_for_helper()?;
        self.flush_value_cache()?;
        self.values.reset();
        self.cost.native_neon_sites += 1;
        // A replicate load reads guest memory directly, so it needs the host register holding
        // its base; every other template ignores the operand.
        // In system mode the base is a guest VA: the inline TLB proves the whole span and the
        // template gets the host address in r11; a miss probes the page and runs the helper.
        let mut system_miss = None;
        let before_system_vcache = self.vcache;
        let base = match native.base_register() {
            Some(rn) if self.config.system_mem => {
                let (Some(tlb), Some((bytes, load))) =
                    (self.config.system_tlb, native.memory_access())
                else {
                    return Err(unsupported(inst));
                };
                let guest = self.sve_base(rn)?;
                if guest.num() != HReg::R11.num() {
                    self.asm.mov_rr(HReg::R11, guest)?;
                }
                let miss = self.asm.label();
                self.emit_system_tlb_addend(tlb, bytes, load, miss)?;
                self.asm
                    .lea(HReg::R11, &Mem::base_disp(SC0, 0).index(HReg::R11, 1)?)?;
                system_miss = Some((miss, bytes, load));
                HReg::R11
            }
            Some(rn) => self.sve_base(rn)?,
            None => HReg::R11,
        };
        // A general-register source (DUP/INS general, FMOV from a general register) arrives
        // in rax, with XZR reading as zero.
        if let Some(rn) = native.gpr_in() {
            self.load_zr(SC0, rn, Size::Q64)?;
        }
        if native.needs_helper() {
            // The cold path is a helper call, which reads `CpuState::v` and clobbers every host
            // vector register. The cache is written back first (so the helper sees current
            // state) but stays valid: the fast path keeps using it, and the cold path reloads
            // every cached register from `CpuState::v` after the call, which then also holds
            // the helper's result for the destination.
            //
            // The operands are made resident first, so the template itself never allocates or
            // evicts a slot: the cache state at every jump to the cold path is then exactly
            // `before`, and the cold path writes back `before`'s dirty registers itself instead
            // of the fast path paying for a flush.
            if self.vcache.enabled() {
                let (regs, count) = native.vregs();
                if count > self.vcache.capacity() {
                    self.vcache.flush(&mut self.asm)?;
                } else {
                    for &reg in &regs[..count] {
                        if self.vcache.admits(reg) {
                            self.vcache.src(&mut self.asm, reg)?;
                        }
                    }
                }
            }
            let before = self.vcache;
            let slow = self.asm.label();
            let done = self.asm.label();
            // WS-C: the exit an FP template leaves through when the FP environment guard it
            // hoists for the rest of the block fails on its cold path (neon::Emit::with_fp_bail).
            let fp_bail = self.asm.label();
            let mut emit =
                crate::neon::Emit::splitting(&mut self.asm, &mut self.vcache).with_fp_bail(fp_bail);
            crate::neon::emit(&mut emit, native, slow, base)?;
            let cold_from = emit.cold_from();
            let fp_bail_used = emit.fp_bail_used();
            let fp_sites = emit.take_fp_sites();
            for (site, vcache) in emit.take_sites() {
                self.add_fault_site(site, inst.addr, vcache, false)?;
            }
            // Every trap site of the template shares one way out of the block (a trap storm).
            let fp_leave = (!fp_sites.is_empty()).then(|| self.asm.label());
            for (site, resume) in fp_sites {
                // Bit 0 of the recorded PC tells an FP trap site from a guest-memory one.
                let pc = inst.addr | crate::fptrap::SITE_TAG;
                self.fault_sites
                    .push((site, FaultTarget::Inline(resume), pc));
                if let Some(leave) = fp_leave {
                    self.fault_sites
                        .push((site, FaultTarget::InlineLeave(leave), pc));
                }
            }
            // The bail-out leaves from a cold path that completed the instruction itself
            // and wrote its result straight to `CpuState::v`: under the lazy V/Z alias that
            // path marks the destination on its way out (the join below is never reached).
            let bail_exit = if fp_bail_used && self.config.neon_z_alias {
                self.asm.label()
            } else {
                fp_bail
            };
            if fp_bail_used {
                self.cost.side_exits += 1;
                self.side_exits.push(SideExit {
                    label: bail_exit,
                    target: inst.addr.wrapping_add(4),
                    flags: self.flags,
                    values: self.values,
                    loop_released: self.loop_regs.released,
                    rdirty: self.rdirty,
                    flag_save: self.flag_save,
                    fault: false,
                    recovery: None,
                    vcache: None,
                    // The helper ran the instruction: `CpuState::v` is current and the
                    // resident registers are stale.
                    leave: self.vres.is_some(),
                    guard: None,
                    replay: None,
                    source: self.poll_source,
                    poll: false,
                });
            }
            let jumps_before = self.external_jumps.len();
            let sites_before = self.sites.len();
            self.asm.jmp(done)?;
            if bail_exit != fp_bail {
                self.asm.bind(fp_bail)?;
                crate::neon::emit_z_marks(&mut self.asm, native_vreg_writes(native))?;
                self.asm.jmp(bail_exit)?;
            }
            if let Some(leave) = fp_leave {
                // Entered from a trap site with the registers of the trap: the instruction
                // has not run, so write the cache back as it was before the template and
                // leave for the dispatcher at this instruction.
                let exit = self.asm.label();
                self.cost.side_exits += 1;
                self.side_exits.push(SideExit {
                    label: exit,
                    target: inst.addr,
                    flags: self.flags,
                    values: self.values,
                    loop_released: self.loop_regs.released,
                    rdirty: self.rdirty,
                    flag_save: self.flag_save,
                    // Through the helper-fault exit: the dispatcher runs the instruction
                    // in T0 (a plain exit would chain straight back into translated code).
                    fault: true,
                    recovery: None,
                    vcache: None,
                    leave: self.vres.is_some(),
                    guard: None,
                    replay: None,
                    source: self.poll_source,
                    poll: false,
                });
                self.asm.bind(leave)?;
                let mut cold = before;
                cold.flush(&mut self.asm)?;
                self.asm.jmp(exit)?;
            }
            self.asm.bind(slow)?;
            let looped = self.loop_map_live();
            if looped {
                self.release_loop_registers()?;
            }
            let mut cold = before;
            cold.flush(&mut self.asm)?;
            self.cost.native_neon_fallbacks += 1;
            // The fallback is part of the template, not a separate helper site: the counters
            // describe what replaced what, so the cold copy is not double counted.
            let helper_sites = self.cost.helper_sites;
            let helper_memory_sites = self.cost.helper_memory_sites;
            self.emit_helper_call(inst)?;
            self.cost.helper_sites = helper_sites;
            self.cost.helper_memory_sites = helper_memory_sites;
            if looped {
                self.emit_loop_reacquire()?;
                self.loop_regs.released = false;
            }
            self.vcache.reload_all(&mut self.asm)?;
            // A general-register result is written from rax after the join: on this path the
            // helper already wrote it to the guest register, so rax takes that value.
            if let Some(rd) = native.gpr_out() {
                self.load_zr(SC0, rd, Size::Q64)?;
            }
            if let Some(from) = cold_from {
                // The template's fast path falls through to `done`; the flag-exact path and the
                // helper call move after the block's exits, so the hot path carries no jump
                // over them.
                self.asm.jmp(done)?;
                self.defer_cold(from, jumps_before, sites_before)?;
            }
            self.asm.bind(done)?;
        } else {
            let unused = self.asm.label();
            let mut emit = crate::neon::Emit::new(&mut self.asm, &mut self.vcache);
            crate::neon::emit(&mut emit, native, unused, base)?;
            for (site, vcache) in emit.take_sites() {
                self.add_fault_site(site, inst.addr, vcache, false)?;
            }
        }
        // FCMP wrote the whole tuple to `CpuState::nzcv` on both paths.
        if matches!(
            native,
            crate::neon::Native::FpCmp { .. } | crate::neon::Native::FpCcmp { .. }
        ) {
            parked = FlagMask::ALL;
        }
        // A general-register result (UMOV, FMOV to a general register) is left in rax,
        // already zero-extended.
        if let Some(rd) = native.gpr_out() {
            self.writeback_zr(rd, SC0)?;
        }
        if self.config.neon_z_alias {
            let mut writes = native_vreg_writes(native);
            while writes != 0 {
                let reg = writes.trailing_zeros() as Reg;
                writes &= writes - 1;
                self.mark_v_write(reg)?;
            }
        }
        if let Some((miss, bytes, load)) = system_miss {
            // r11 held the host address: write the guest base back from the guest's own copy.
            if let Some((rn, rm, increment)) = native.post_index() {
                let guest = self.sve_base(rn)?;
                self.neon_post_index(rn, rm, guest, increment)?;
            }
            self.flags = Flags::Parked(parked);
            let done = self.asm.label();
            self.asm.jmp(done)?;
            self.asm.bind(miss)?;
            let looped = self.loop_map_live();
            if looped {
                self.release_loop_registers()?;
            }
            if before_system_vcache.enabled() {
                let mut cold = before_system_vcache;
                cold.flush(&mut self.asm)?;
            }
            self.emit_system_probe(bytes, load)?;
            self.emit_helper_call(inst)?;
            if looped {
                self.emit_loop_reacquire()?;
                self.loop_regs.released = false;
            }
            if self.vcache.enabled() {
                let mut reload = self.vcache;
                reload.reload_all(&mut self.asm)?;
            }
            self.asm.bind(done)?;
            return Ok(());
        }
        if let Some((rn, rm, increment)) = native.post_index() {
            self.neon_post_index(rn, rm, base, increment)?;
        }
        self.flags = Flags::Parked(parked);
        Ok(())
    }

    /// Ask the memory thunk to probe an access of `bytes` at the VA in r11 (translate, check
    /// and fill the inline TLB without touching memory), so the next execution hits. The
    /// status is ignored: the helper that follows performs (or faults) the access itself.
    fn emit_system_probe(&mut self, bytes: i32, load: bool) -> Result<(), T1Error> {
        let request = u64::from(!load) | ((bytes as u64) << 8) | crate::config::SYSTEM_MEMORY_PROBE;
        if let Some(stub) = self.shared_home.and_then(|home| home.sys_mem) {
            self.asm.mov_ri(SC0, request as i64)?;
            return self.emit_external_call(stub);
        }
        self.asm.push_r(HReg::R8)?;
        self.asm.push_r(HReg::R9)?;
        self.asm.push_r(HReg::R10)?;
        self.asm.push_r(HReg::R11)?;
        self.asm.push_r(HReg::RDI)?;
        self.asm.push_r(HReg::RSI)?;
        self.asm.mov_rr(SC0, HReg::RSP)?;
        self.asm.and_ri(HReg::RSP, -16)?;
        self.asm.alu_ri(AluOp::Sub, HReg::RSP, 32)?;
        self.asm.mov_mr(&Mem::base_disp(HReg::RSP, 16), SC0)?;
        let skip = self.asm.label();
        load_frame(&mut self.asm, SC0)?;
        self.asm
            .mov_rm(SC0, &frame_mem(SC0, crate::call::HELPER_OFF))?;
        self.asm.test_rr(SC0, SC0)?;
        self.asm.jcc(X86Cond::E, skip)?;
        self.asm.mov_rm(
            HReg::RDI,
            &Mem::base_disp(SC0, crate::helper::PROBE_MEM_OFF),
        )?;
        self.asm.mov_ri(HReg::RDX, request as i64)?;
        self.asm.mov_rr(HReg::RSI, HReg::R11)?;
        self.asm.mov_rr(HReg::RCX, HReg::RSP)?;
        let fp_trap = self.config.fp_trap_active();
        if fp_trap {
            crate::neon::emit_mxcsr_load(&mut self.asm, crate::FP_HOST_MXCSR)?;
        }
        self.asm
            .call_m(&Mem::base_disp(SC0, crate::helper::MEMORY_OP_OFF))?;
        if fp_trap {
            crate::neon::emit_mxcsr_load(&mut self.asm, crate::FP_TRAP_MXCSR)?;
        }
        self.asm.bind(skip)?;
        self.asm.mov_rm(HReg::RSP, &Mem::base_disp(HReg::RSP, 16))?;
        self.asm.pop_r(HReg::RSI)?;
        self.asm.pop_r(HReg::RDI)?;
        self.asm.pop_r(HReg::R11)?;
        self.asm.pop_r(HReg::R10)?;
        self.asm.pop_r(HReg::R9)?;
        self.asm.pop_r(HReg::R8)?;
        Ok(())
    }

    /// Apply `LD1R`'s post-index writeback to guest Xn (or SP).
    ///
    /// The template has already loaded the element; `base` is the host register that held the
    /// old Xn and now receives the new value. `rm == 31` is the immediate form, otherwise the
    /// addend is guest Xm, read from its home when it has one (it may be dirty) and from
    /// `CpuState` otherwise.
    fn neon_post_index(
        &mut self,
        rn: Reg,
        rm: Reg,
        base: HReg,
        increment: u64,
    ) -> Result<(), T1Error> {
        if rm == XZR {
            self.asm.alu_ri(AluOp::Add, base, increment as i64)?;
        } else if rm == rn && self.sp_aware_home(rn) == Some(base) {
            // Xn += Xn: the addend is the old base itself, which is already in `base`.
            self.asm.mov_rr(HReg::RAX, base)?;
            self.asm.alu_rr(AluOp::Add, base, HReg::RAX)?;
        } else {
            let addend = match self.home(rm) {
                Some(home) => home,
                None => {
                    self.asm.mov_rm(HReg::RAX, &self.state_mem(rm))?;
                    HReg::RAX
                }
            };
            self.asm.alu_rr(AluOp::Add, base, addend)?;
        }
        if rn == XZR {
            if self.sp_now() != Some(base) {
                self.asm.mov_mr(&sp_mem(), base)?;
            }
        } else if self.home(rn) != Some(base) {
            self.asm.mov_mr(&self.state_mem(rn), base)?;
        }
        Ok(())
    }

    /// Emit a native SVE template.
    ///
    /// The template is opaque host code with one contract: it clobbers EFLAGS and leaves NZCV
    /// alone. Flags are therefore parked first (the same thing a helper call does), the value
    /// cache is flushed and dropped because the template uses r10, and the parked mask is
    /// restored as the block's flag state afterwards.
    /// Specialise the SVE fast paths for `vl` (see [Compiler::sve_vl]).
    fn with_sve_vl(mut self, vl: Option<crate::sve_fast::FastVl>) -> Self {
        self.sve_vl = vl;
        self
    }

    /// The AVX2 fast path for an SVE instruction at the default vector length. Its generic
    /// code is the native template or the helper call, so the same preconditions apply.
    fn fast_sve(&self, op: &Op) -> Option<crate::sve_fast::Fast> {
        let usable = self.config.native_sve
            && self.config.helper_calls
            && self.config.chain
            && self.masks == all_homes(self.config);
        if !usable {
            return None;
        }
        let fast = crate::sve_fast::plan(op)?;
        if self.sve_vl.is_none() && !fast.vl_independent() {
            return None;
        }
        if fast.touches_memory() && !(self.config.helper_memory && self.config.sve_fast_memory) {
            return None;
        }
        Some(fast)
    }

    /// An SVE instruction with an AVX2 fast path: the guarded fast path inline, and the generic
    /// code (the native template with its helper fallback, or the helper call) out of line.
    fn emit_sve_fast(
        &mut self,
        fast: crate::sve_fast::Fast,
        native: Option<crate::sve::Native>,
        inst: &Inst,
    ) -> Result<(), T1Error> {
        let parked = self.park_for_helper()?;
        self.flush_value_cache()?;
        self.values.reset();
        // The lazy V/Z alias. At 128 bits the fast path works on the V register file and
        // needs no Z register current at all. At the other lengths it needs exactly the Z
        // registers it reads, so each of those gets its own one-compare check with a cold
        // rebuild of that register alone (a libc routine that mixes NEON and SVE then rebuilds
        // one or two registers per call, not every register NEON code ever marked), and a
        // load, which rewrites its register whole, only clears the mark. The generic code
        // (out of line) reads Z through paths that assume everything is current and rebuilds
        // whatever is still marked first.
        let lazy = self.config.neon_z_alias;
        let narrow = lazy && crate::sve_fast::narrow(fast, self.sve_vl);
        let loaded = fast.z_loaded();
        if lazy && narrow {
            // The narrow fast path may mark its destination stale itself.
            self.z_checked_at = None;
        } else if lazy {
            let fresh = if self.z_run_checked() {
                self.z_fresh
            } else {
                0
            };
            let mut needed = fast.z_reads() & !fresh;
            while needed != 0 {
                let reg = needed.trailing_zeros() as Reg;
                needed &= needed - 1;
                self.emit_z_sync_reg(reg)?;
            }
            self.z_fresh = fresh | fast.z_reads() | loaded.map_or(0, |reg| 1 << reg);
            self.z_checked_at = Some(self.index);
        }
        self.cost.native_sve_sites += 1;
        let base = match fast
            .base_register()
            .or_else(|| native.and_then(|n| n.base_register()))
        {
            Some(reg) => self.sve_base(reg)?,
            None => HReg::R11,
        };
        for (host, guest, is_64) in fast.gpr_inputs(&inst.op) {
            if guest != 255 {
                self.load_zr(host, guest, if is_64 { Size::Q64 } else { Size::D32 })?;
            }
        }
        let generic = self.asm.label();
        let done = self.asm.label();
        crate::sve_fast::emit(
            &mut self.asm,
            &mut self.sve_consts,
            fast,
            self.sve_vl,
            generic,
            base,
            narrow,
        )?;
        // The fast path marks its direct guest accesses (`sve_fast_memory`).
        self.take_marked_sites(inst.addr)?;
        if lazy
            && !narrow
            && let Some(reg) = loaded
        {
            // The load rewrote the whole register (its storage above the VL included).
            crate::neon::emit_z_unmark(&mut self.asm, reg)?;
        }
        let from = self.asm.len();
        let jumps = self.external_jumps.len();
        let sites = self.sites.len();
        self.asm.bind(generic)?;
        // The generic code runs with whatever the fast path left in the host vector registers.
        self.asm.vzeroupper()?;
        let rejoin = self.asm.label();
        if lazy {
            // The generic code reads `CpuState::z`: rebuild what NEON code left stale. It
            // takes no input from the scratch registers the rebuild uses.
            let synced = self.asm.label();
            let stale = self.asm.label();
            crate::neon::emit_z_stale_check(&mut self.asm, stale)?;
            self.asm.jmp(synced)?;
            self.asm.bind(stale)?;
            crate::neon::emit_z_sync(&mut self.asm, synced)?;
            self.asm.bind(synced)?;
        }
        if let Some(rm) = native.and_then(|n| n.reads_x_offset()) {
            self.sync_home_to_state(rm)?;
        }
        let helper_sites = self.cost.helper_sites;
        let helper_memory_sites = self.cost.helper_memory_sites;
        match native {
            Some(native) if native.needs_helper() => {
                self.cost.native_sve_fallbacks += 1;
                let slow = self.asm.label();
                crate::sve::emit(&mut self.asm, native, slow, base)?;
                self.asm.jmp(rejoin)?;
                self.asm.bind(slow)?;
                self.emit_helper_call(inst)?;
            }
            Some(native) => {
                let unused = self.asm.label();
                crate::sve::emit(&mut self.asm, native, unused, base)?;
            }
            None => self.emit_helper_call(inst)?,
        }
        self.cost.helper_sites = helper_sites;
        self.cost.helper_memory_sites = helper_memory_sites;
        self.asm.bind(rejoin)?;
        if narrow && let Some(zd) = fast.writes_z() {
            // The narrow fast path wrote V itself; the generic code wrote Z only.
            crate::sve::emit_v_alias(&mut self.asm, zd)?;
        }
        self.asm.jmp(done)?;
        self.defer_cold(from, jumps, sites)?;
        self.asm.bind(done)?;
        if !narrow && let Some(zd) = fast.writes_z() {
            crate::sve::emit_v_alias(&mut self.asm, zd)?;
        }
        self.flags = Flags::Parked(if fast.writes_nzcv() {
            FlagMask::ALL
        } else {
            parked
        });
        Ok(())
    }

    /// Before an SVE fast path that reads Zn: one compare of the register's
    /// `CpuState::z_stale` mark, and a cold rebuild of that one register from Vn.
    fn emit_z_sync_reg(&mut self, reg: Reg) -> Result<(), T1Error> {
        let cold = self.asm.label();
        let back = self.asm.label();
        crate::neon::emit_z_stale_check_reg(&mut self.asm, reg, cold)?;
        let from = self.asm.len();
        let jumps = self.external_jumps.len();
        let sites = self.sites.len();
        self.asm.bind(cold)?;
        crate::neon::emit_z_sync_reg(&mut self.asm, reg)?;
        self.asm.jmp(back)?;
        self.defer_cold(from, jumps, sites)?;
        self.asm.bind(back)?;
        Ok(())
    }

    /// Whether the previous instruction was an SVE template, on the only path that reaches
    /// this one: what it left known about `CpuState::z_stale` ([Compiler::z_fresh]) holds.
    fn z_run_checked(&self) -> bool {
        self.index > 0
            && self.z_checked_at == Some(self.index - 1)
            && self.cfg.is_none()
            && self.pending_skip.is_none()
    }

    /// A helper-class instruction whose common case is a few host instructions: the inline
    /// fast path, with the single-instruction helper call as its cold fallback. Returns
    /// `false` (nothing emitted) for everything else.
    ///
    /// * `CNTB/CNTH/CNTW/CNTD` and `INCB/.../DECD` (scalar) with the `ALL` pattern: the
    ///   element count is `(ZCR_EL1.LEN + 1) * 16 / esize` outside streaming mode;
    ///   streaming mode (a different length register) takes the helper.
    /// * FEAT_MOPS main and epilogue instructions: the prologue performs the whole operation
    ///   (rox is an option A implementation that never stops early without a fault), so they
    ///   find `Xn == 0` and do nothing; a sequence resumed after a fault takes the helper.
    /// * FEAT_MOPS prologues: see [Compiler::emit_mops_prologue].
    fn emit_inline_helper_op(&mut self, inst: &Inst) -> Result<bool, T1Error> {
        if !self.config.inline_helper_ops {
            return Ok(false);
        }
        enum Kind {
            Count {
                rd: Reg,
                scale: i64,
                add: Option<bool>,
            },
            MopsRest {
                rn: Reg,
            },
            MopsPrologue,
        }
        let per_vq = |size: rox_a64::SveSize, mul: u8| 16 / size.bytes() as i64 * i64::from(mul);
        let kind = match inst.op {
            Op::SveCountScalar {
                rd,
                size,
                pattern: rox_a64::SvePattern::All,
                mul,
            } => Kind::Count {
                rd,
                scale: per_vq(size, mul),
                add: None,
            },
            Op::SveIncDecScalar {
                rd,
                size,
                dec,
                pattern: rox_a64::SvePattern::All,
                mul,
            } => Kind::Count {
                rd,
                scale: per_vq(size, mul),
                add: Some(!dec),
            },
            Op::Mops {
                stage: rox_a64::MopsStage::Main | rox_a64::MopsStage::Epilogue,
                rn,
                ..
            } => Kind::MopsRest { rn },
            Op::Mops {
                stage: rox_a64::MopsStage::Prologue,
                ..
            } if self.fault_recovery() && !self.config.system_mem => Kind::MopsPrologue,
            _ => return Ok(false),
        };
        let parked = self.park_for_helper()?;
        self.flush_value_cache()?;
        self.values.reset();
        let slow = self.asm.label();
        let done = self.asm.label();
        let mut flags = parked;
        match kind {
            Kind::Count { rd, scale, add } => {
                let svcr = core::mem::offset_of!(CpuState, svcr) as i32;
                let zcr = core::mem::offset_of!(CpuState, zcr_el1) as i32;
                self.asm.test_mi(
                    &Mem::base(STATE).disp(svcr),
                    i64::from(rox_state::SVCR_SM),
                    Size::D32,
                )?;
                self.asm.jcc(X86Cond::Ne, slow)?;
                self.asm.mov_rm(HReg::EAX, &Mem::base(STATE).disp(zcr))?;
                self.asm.and_ri(HReg::EAX, 0xF)?;
                self.asm.alu_ri(AluOp::Add, HReg::EAX, 1)?;
                self.asm.imul_rri(SC0, SC0, scale)?;
                match add {
                    None => self.writeback_zr(rd, SC0)?,
                    Some(add) => {
                        self.load_zr(SC1, rd, Size::Q64)?;
                        let op = if add { AluOp::Add } else { AluOp::Sub };
                        self.asm.alu_rr(op, SC1, SC0)?;
                        self.writeback_zr(rd, SC1)?;
                    }
                }
            }
            Kind::MopsRest { rn } => {
                if let Some(home) = self.home(rn) {
                    self.asm.test_rr(home, home)?;
                } else {
                    self.asm.alu_mi(AluOp::Cmp, &x_mem(rn), 0, Size::Q64)?;
                }
                self.asm.jcc(X86Cond::Ne, slow)?;
            }
            Kind::MopsPrologue => {
                self.emit_mops_prologue(inst, slow)?;
                // The prologue writes NZCV = 0000 on both paths.
                flags = FlagMask::ALL;
            }
        }
        self.values.reset();
        let from = self.asm.len();
        let jumps = self.external_jumps.len();
        let sites = self.sites.len();
        self.asm.bind(slow)?;
        // The fallback is part of the template, not a helper site of its own.
        let helper_sites = self.cost.helper_sites;
        let helper_memory_sites = self.cost.helper_memory_sites;
        self.emit_helper_call(inst)?;
        self.cost.helper_sites = helper_sites;
        self.cost.helper_memory_sites = helper_memory_sites;
        self.asm.jmp(done)?;
        self.defer_cold(from, jumps, sites)?;
        self.asm.bind(done)?;
        self.values.reset();
        self.flags = Flags::Parked(flags);
        Ok(true)
    }

    /// The host implementation of the libc routine this block starts
    /// ([`T1Config::thunks`], [rox_thunks]), in front of its first instruction.
    ///
    /// x0..x2 go to the template in `r10`, `r11` and `rdx`; on success its `rax` is the new
    /// x0 and the block leaves exactly like the routine's own `RET x30`. A declining template
    /// (`slow`) has changed nothing guest-visible and falls into the translation of the
    /// guest code. Every guest access of the template is a marked fault site whose recovery
    /// leaves at the entry PC with the entry state, so the dispatcher runs the routine's first
    /// instruction in T0 and the translated guest code from the next one, which raises the
    /// guest's own precise fault.
    fn emit_thunk(&mut self, thunk: rox_thunks::Thunk, pc: u64) -> Result<(), T1Error> {
        if self.region_mode || self.cfg.is_some() || !self.fault_recovery() {
            return Ok(());
        }
        let parked = self.park_for_helper()?;
        self.flush_value_cache()?;
        self.values.reset();
        self.vcache.flush(&mut self.asm)?;
        self.vcache.invalidate();
        let slow = self.asm.label();
        self.load_zr(HReg::R10, 0, Size::Q64)?;
        self.load_zr(HReg::R11, 1, Size::Q64)?;
        self.load_zr(SC2, 2, Size::Q64)?;
        rox_thunks::emit(&mut self.asm, &thunk, slow)?;
        self.take_marked_sites(pc)?;
        self.writeback_zr(0, SC0)?;
        if self.pairing() {
            self.emit_paired_ret()?;
        } else {
            self.load_zr(DISPATCH_TARGET, LR, Size::Q64)?;
            self.emit_exit_reg(DISPATCH_TARGET, EXIT_NEXT_PC)?;
        }
        self.asm.bind(slow)?;
        self.values.reset();
        self.flags = Flags::Parked(parked);
        Ok(())
    }

    /// The inline fast path of a FEAT_MOPS prologue; everything else jumps to `slow` (the
    /// helper call) with no guest-visible change.
    fn emit_mops_prologue(&mut self, inst: &Inst, slow: Label) -> Result<(), T1Error> {
        let Op::Mops {
            kind, rd, rs, rn, ..
        } = inst.op
        else {
            return Err(unsupported(inst));
        };
        let set = kind == rox_a64::MopsKind::Set;
        self.load_zr(SC1, rn, Size::Q64)?;
        self.load_zr(SC0, rd, Size::Q64)?;
        // The source pointer, or the data register of a set (31 is XZR).
        self.load_zr(SC2, rs, Size::Q64)?;
        if set {
            crate::mops::emit_set(&mut self.asm, slow)?;
        } else {
            crate::mops::emit_copy(&mut self.asm, kind == rox_a64::MopsKind::Cpy, slow)?;
        }
        // Every guest access is behind us: the option A results of a completed forward
        // operation are Xd (and Xs) at the end of the buffers, Xn = 0 and NZCV = 0000.
        self.take_marked_sites(inst.addr)?;
        self.writeback_zr(rd, SC0)?;
        if !set {
            self.writeback_zr(rs, SC2)?;
        }
        self.asm.alu_rr(
            AluOp::Xor,
            SC1.with_size(Size::D32),
            SC1.with_size(Size::D32),
        )?;
        self.writeback_zr(rn, SC1)?;
        self.asm.mov_mi(
            &nzcv_mem(),
            i64::from(crate::abi::nzcv_to_host(0)),
            Size::D32,
        )?;
        Ok(())
    }

    /// Write guest `reg` back to `CpuState::x` when it lives in a host home, for a template
    /// that reads the architectural copy.
    fn sync_home_to_state(&mut self, reg: Reg) -> Result<(), T1Error> {
        if let Some(host) = self.home(reg) {
            self.asm.mov_mr(&x_mem(reg), host)?;
        }
        Ok(())
    }

    /// Before a native SVE template: make `CpuState::z` current for every register earlier
    /// NEON code (this block's or a chained predecessor's) marked in `CpuState::z_stale`.
    /// The check is four loads and a branch; the rebuild is cold. Clobbers the scratch
    /// registers and EFLAGS, so the flags must be parked and the value cache dropped.
    ///
    /// A run of consecutive SVE templates checks once: nothing between two of them can mark a
    /// register (the marks come from NEON templates, vector loads and the narrow fast paths,
    /// which end the run), and no jump lands between them outside a region plan.
    fn emit_z_sync_check(&mut self) -> Result<(), T1Error> {
        if !self.config.neon_z_alias {
            return Ok(());
        }
        let checked = self.z_run_checked() && self.z_fresh == u32::MAX;
        self.z_checked_at = Some(self.index);
        self.z_fresh = u32::MAX;
        if checked {
            return Ok(());
        }
        let cold = self.asm.label();
        let back = self.asm.label();
        crate::neon::emit_z_stale_check(&mut self.asm, cold)?;
        let from = self.asm.len();
        let jumps = self.external_jumps.len();
        let sites = self.sites.len();
        self.asm.bind(cold)?;
        crate::neon::emit_z_sync(&mut self.asm, back)?;
        self.defer_cold(from, jumps, sites)?;
        // Bound after the cut, so it names the hot continuation rather than the cold chunk.
        self.asm.bind(back)?;
        Ok(())
    }

    fn emit_native_sve(&mut self, native: crate::sve::Native, inst: &Inst) -> Result<(), T1Error> {
        let writes_nzcv = native.writes_nzcv();
        let parked = self.park_for_helper()?;
        self.flush_value_cache()?;
        self.values.reset();
        self.emit_z_sync_check()?;
        if let Some(rm) = native.reads_x_offset() {
            self.sync_home_to_state(rm)?;
        }
        self.cost.native_sve_sites += 1;
        let base = match native.base_register() {
            Some(reg) => self.sve_base(reg)?,
            None => HReg::R11,
        };
        if native.needs_helper() {
            let slow = self.asm.label();
            let done = self.asm.label();
            crate::sve::emit(&mut self.asm, native, slow, base)?;
            self.asm.jmp(done)?;
            self.asm.bind(slow)?;
            self.cost.native_sve_fallbacks += 1;
            // The cold copy is part of the template, not a second helper site: the counters
            // describe what replaced what.
            let helper_sites = self.cost.helper_sites;
            let helper_memory_sites = self.cost.helper_memory_sites;
            self.emit_helper_call(inst)?;
            self.cost.helper_sites = helper_sites;
            self.cost.helper_memory_sites = helper_memory_sites;
            self.asm.bind(done)?;
        } else {
            let unused = self.asm.label();
            crate::sve::emit(&mut self.asm, native, unused, base)?;
        }
        // A Z write is also a write of the low 128-bit V view; keep the state alias consistent
        // after both the fast path and the helper fallback (which already did it in T0). The
        // multi-vector SME2 forms write a wrapping group, so every member is refreshed.
        if let Some((base, count)) = native.writes_z_group() {
            for member in 0..u32::from(count) {
                let zd = ((u32::from(base) + member) % 32) as u8;
                crate::sve::emit_v_alias(&mut self.asm, zd)?;
            }
        }
        // The compares write PSTATE.NZCV themselves, so every flag bit is authoritative in
        // CpuState afterwards; the other templates leave the parked image alone.
        self.flags = Flags::Parked(if writes_nzcv { FlagMask::ALL } else { parked });
        Ok(())
    }

    /// The host register holding guest `Xn` for a native SVE load/store.
    ///
    /// Unlike [`Compiler::base_reg`] this never promotes the register into the value cache:
    /// the template is about to borrow that cache's host registers (r10 holds the VL), so a
    /// slot created here would be clobbered by the loop.
    fn sve_base(&mut self, rn: Reg) -> Result<HReg, T1Error> {
        if rn == XZR {
            if let Some(home) = self.sp_now() {
                return Ok(home);
            }
            self.asm.mov_rm(HReg::R11, &sp_mem())?;
            return Ok(HReg::R11);
        }
        if let Some(home) = self.home(rn) {
            return Ok(home);
        }
        self.asm.mov_rm(HReg::R11, &x_mem(rn))?;
        Ok(HReg::R11)
    }

    /// Emit the single-instruction helper call for `inst`.
    ///
    /// The sequence is [`crate::helper`]'s ABI: spill the guest homes and the flags, call the
    /// trampoline named by the invocation frame with `rdx` set to the instruction's PC, reload
    /// the homes, and continue the block. A fault takes a cold, non-chainable exit at the
    /// instruction's PC so [`crate::T1::run_block`] can report [`crate::T1Error::HelperFault`].
    fn emit_helper_call(&mut self, inst: &Inst) -> Result<(), T1Error> {
        let parked = self.park_for_helper()?;
        // A dirty value-cache slot and the host scratch registers it lives in do not survive a
        // Rust call, so every slot is written back and dropped.
        self.flush_value_cache()?;
        self.values.reset();
        if let Some(stub) = self.sys_helper_stub() {
            return self.emit_shared_helper_call(inst, parked, stub);
        }
        self.emit_home_spill_all()?;
        // The Rust callee sees `CpuState` as T0 does, so the tuple is architectural for the
        // duration of the call (see [`crate::abi::nzcv_to_host`]).
        emit_nzcv_arm_from_host(&mut self.asm)?;
        self.asm.mov_mr(&nzcv_mem(), HReg::EAX)?;
        self.cost.helper_sites += 1;
        if self.helper_kind(inst) == Some(crate::helper::HelperKind::Memory) {
            self.cost.helper_memory_sites += 1;
        }
        // rdx = the guest PC, rcx = the raw word and r8 = the helper kind: the helper decodes
        // and executes exactly this instruction without fetching it again, and `r8` tells the
        // trampoline whether the caller's machine or the interpreter step owns it. The homes
        // are spilled above, so `r8` (a caller-saved guest home under the default map) is free.
        self.asm.mov_ri(SC2, inst.addr as i64)?;
        self.asm.mov_ri(SC1, i64::from(inst.word))?;
        let kind = match self.helper_kind(inst) {
            Some(crate::helper::HelperKind::System) => crate::helper::HELPER_KIND_SYSREG,
            Some(crate::helper::HelperKind::Exclusive) => crate::helper::HELPER_KIND_EXCLUSIVE,
            _ => crate::helper::HELPER_KIND_STEP,
        };
        if kind == 0 {
            self.asm.alu_rr(
                AluOp::Xor,
                HReg::R8.with_size(Size::D32),
                HReg::R8.with_size(Size::D32),
            )?;
        } else {
            self.asm.mov_ri(HReg::R8, kind as i64)?;
        }
        // The trampoline lives in the invocation frame, so the block names no absolute host
        // address and a persistent image replays into any process.
        load_frame(&mut self.asm, SC0)?;
        self.asm
            .mov_rm(SC0, &frame_mem(SC0, crate::call::HELPER_STEP_OFF))?;
        self.asm.test_rr(SC0, SC0)?;
        let missing = self.asm.label();
        self.asm.jcc(X86Cond::E, missing)?;
        // Align the host stack for the Rust callee (System V wants rsp 16-byte aligned before
        // the call) and preserve rdi/rsi, which a Rust function may clobber.
        self.asm.mov_rr(HReg::R11, HReg::RSP)?;
        self.asm.and_ri(HReg::RSP, -16)?;
        self.asm.push_r(HReg::R11)?;
        self.asm.push_r(HReg::RDI)?;
        self.asm.push_r(HReg::RSI)?;
        self.asm.push_r(HReg::R11)?;
        // The trampoline's second argument is the invocation frame; `rsi` (a guest home, spilled
        // before the call and reloaded after it) is restored by the `pop` below.
        load_frame(&mut self.asm, HReg::RSI)?;
        let fp_trap = self.config.fp_trap_active();
        if fp_trap {
            // Rust runs with the host's masked MXCSR; the traps are armed again on return.
            crate::neon::emit_mxcsr_load(&mut self.asm, crate::FP_HOST_MXCSR)?;
        }
        self.asm.call_r(SC0)?;
        if fp_trap {
            crate::neon::emit_mxcsr_load(&mut self.asm, crate::FP_TRAP_MXCSR)?;
        }
        self.asm.alu_ri(AluOp::Add, HReg::RSP, 8)?;
        self.asm.pop_r(HReg::RSI)?;
        self.asm.pop_r(HReg::RDI)?;
        self.asm.pop_r(HReg::R11)?;
        self.asm.mov_rr(HReg::RSP, HReg::R11)?;
        // Back to the host form on every path out of the call, the fault exit included: the
        // block's own exits (and [`call_block`]) expect it.
        self.asm.mov_rr(HReg::R11, SC0)?;
        self.asm.mov_rm(HReg::EAX, &nzcv_mem())?;
        emit_nzcv_store_arm_as_host(&mut self.asm)?;
        self.asm.mov_rr(SC0, HReg::R11)?;
        // A nonzero status is a fault the trampoline has already recorded in the frame.
        let fault = self.asm.label();
        self.asm.test_rr(SC0, SC0)?;
        self.asm.jcc(X86Cond::Ne, fault)?;
        // Success: the helper wrote every architectural register (and any memory it touched).
        self.emit_home_reload_all()?;
        // `MSR NZCV` installs the whole flag tuple in `CpuState` itself, so the parked mask
        // becomes the full set: a later reader must not trust bits the call was not entered
        // with. Every other helper leaves the parked tuple exactly as the park produced it.
        self.flags = if writes_guest_flags(&inst.op) {
            Flags::Parked(FlagMask::ALL)
        } else {
            Flags::Parked(parked)
        };
        let done = self.asm.label();
        self.asm.jmp(done)?;
        // No trampoline installed (only possible for a block that did not come from this
        // translator): record the "no context" fault locally and fall into the cold exit.
        self.asm.bind(missing)?;
        self.asm.mov_rm(HReg::EAX, &nzcv_mem())?;
        emit_nzcv_store_arm_as_host(&mut self.asm)?;
        load_frame(&mut self.asm, SC1)?;
        self.asm.mov_mi(
            &frame_mem(SC1, crate::call::HELPER_FAULT_OFF),
            crate::helper::FAULT_NO_CONTEXT as i64,
            Size::Q64,
        )?;
        self.asm.mov_ri(SC0, inst.addr as i64)?;
        self.asm
            .mov_mr(&frame_mem(SC1, crate::call::HELPER_FAULT_PC_OFF), SC0)?;
        self.asm.bind(fault)?;
        // The Rust callee clobbers the caller-saved homes (r8/r9 on the default map), so the
        // fault path must reload every home from `CpuState` before the epilogue spills them:
        // otherwise a helper trap would write garbage into x19/x20. The helper may also have
        // executed earlier instructions of the block before trapping, so the reload is what
        // makes the partially executed block's state consistent at the dispatcher boundary.
        // The exit goes straight to the epilogue, so it is the static map that is reloaded,
        // even under a loop or region map.
        self.emit_static_reload_all()?;
        // Cold exit: the instruction's PC, a `NextPc` code and the shared epilogue. No chain
        // site, so the fault can never be patched into a jump to the same block.
        self.exit_begin();
        self.asm.mov_ri(SC0, inst.addr as i64)?;
        self.asm.mov_mr(&pc_mem(), SC0)?;
        self.asm.mov_ri(HReg::EAX, EXIT_NEXT_PC as i64)?;
        self.jmp_epilogue()?;
        self.exit_end();
        self.asm.bind(done)?;
        Ok(())
    }

    /// The shared system helper stub ([emit_sys_helper_stub]), when this site may use it: a
    /// system-mode block under the full static home map (the stub spills and reloads exactly
    /// that map), with no loop or region map live.
    fn sys_helper_stub(&self) -> Option<u32> {
        if !self.config.system_mem
            || self.loop_map_live()
            || self.masks != all_homes(self.config)
            || self.sp_home != self.config.register_map.sp_home()
            || !self.homes.iter().copied().eq(self.config.register_map.mapped())
        {
            return None;
        }
        self.shared_home?.sys_helper
    }

    /// A `call rel32` to a shared sequence outside the block, patched at publication.
    fn emit_external_call(&mut self, target: u32) -> Result<(), T1Error> {
        let at = self.asm.len();
        self.asm.raw(&[0xE8, 0, 0, 0, 0])?;
        self.external_jumps.push(ExternalJump {
            at,
            target: ExternalTarget::Addr(target),
        });
        Ok(())
    }

    /// [Compiler::emit_helper_call] through the shared stub: the site only materialises the
    /// PC, word and kind, calls the stub and keeps its own fault exit.
    fn emit_shared_helper_call(
        &mut self,
        inst: &Inst,
        parked: FlagMask,
        stub: u32,
    ) -> Result<(), T1Error> {
        self.cost.helper_sites += 1;
        if self.helper_kind(inst) == Some(crate::helper::HelperKind::Memory) {
            self.cost.helper_memory_sites += 1;
        }
        let kind = match self.helper_kind(inst) {
            Some(crate::helper::HelperKind::System) => crate::helper::HELPER_KIND_SYSREG,
            Some(crate::helper::HelperKind::Exclusive) => crate::helper::HELPER_KIND_EXCLUSIVE,
            _ => crate::helper::HELPER_KIND_STEP,
        };
        self.asm.mov_ri(SC2, inst.addr as i64)?;
        self.asm.mov_ri(SC1, i64::from(inst.word))?;
        self.asm.mov_ri(SC0, kind as i64)?;
        self.emit_external_call(stub)?;
        let fault = self.asm.label();
        self.asm.jcc(X86Cond::Ne, fault)?;
        self.flags = if writes_guest_flags(&inst.op) {
            Flags::Parked(FlagMask::ALL)
        } else {
            Flags::Parked(parked)
        };
        let done = self.asm.label();
        self.asm.jmp(done)?;
        self.asm.bind(fault)?;
        self.exit_begin();
        self.asm.mov_ri(SC0, inst.addr as i64)?;
        self.asm.mov_mr(&pc_mem(), SC0)?;
        self.asm.mov_ri(HReg::EAX, EXIT_NEXT_PC as i64)?;
        self.jmp_epilogue()?;
        self.exit_end();
        self.asm.bind(done)?;
        Ok(())
    }

    // -------------------------------------------------------------- exits

    /// Get (and lazily declare) the shared epilogue.
    ///
    /// The epilogue is the cold half of every exit: it spills the guest homes, restores the
    /// host registers saved by the root prologue, and returns with the exit code in EAX (the
    /// exit stub or the indirect miss path already wrote `CpuState::pc`). Flag materialisation
    /// happens on the exit path before the jump, so a chained exit can leave without touching
    /// the epilogue at all.
    fn epilogue(&mut self) -> Result<Label, T1Error> {
        if let Some(label) = self.epilogue {
            return Ok(label);
        }
        let label = self.asm.label();
        self.epilogue = Some(label);
        Ok(label)
    }

    /// Jump to the epilogue, shared or per-block.
    ///
    /// The shared epilogue lives outside the block, so the displacement is only known after
    /// allocation; the per-block one is an ordinary assembler label. Every exit path goes
    /// through here, which is also what records that the block has an exit.
    fn jmp_epilogue(&mut self) -> Result<(), T1Error> {
        self.exited = true;
        if let Some(shared) = self.shared_home
            && self.masks == all_homes(self.config)
        {
            let at = self.asm.len();
            self.asm.raw(&[0xE9, 0, 0, 0, 0])?;
            self.external_jumps.push(ExternalJump {
                at,
                target: ExternalTarget::Addr(shared.epilogue),
            });
            return Ok(());
        }
        let label = self.epilogue()?;
        self.asm.jmp(label)?;
        Ok(())
    }

    /// Whether the block at `pc` reads guest flags before writing them.
    ///
    /// Unknown successors (an indirect exit, a syscall, or a target the analysis did not cover)
    /// answer all four bits, which makes the exit materialise NZCV the conservative way.
    fn successor_reads(&self, pc: u64) -> FlagNeed {
        match self
            .successor_reads
            .iter()
            .find(|(target, _)| *target == pc)
        {
            Some(&(_, need)) => need,
            None => FlagNeed::boundary(),
        }
    }

    /// Bring the guest flags to the state the successor needs, materialising NZCV when needed.
    ///
    /// `need` is the successor's live-in. An empty need drops the round trip entirely. A
    /// non-empty one is written as a pack of exactly its bits: a successor that only tests `Z`
    /// reads one bit of the tuple, so the exit writes one bit and zeroes the rest. A
    /// [FlagNeed::caller_conditional] need emits a conditional full pack that reads the
    /// caller-liveness byte in the call frame, so a late live caller makes an already-compiled
    /// exit take its pack path without recompilation. A [FlagNeed::has_dynamic] need emits the
    /// same test against the per-invocation return-context byte that the call site installed;
    /// when it also needs a mask unconditionally it emits one pack per arm, because a pack
    /// consumes EFLAGS and a second one cannot sample it again.
    fn prepare_exit_flags(&mut self, need: FlagNeed) -> Result<(), T1Error> {
        let start = self.asm.len();
        let result = self.prepare_exit_flags_inner(need);
        self.code.flag += (self.asm.len() - start) as u32;
        result
    }

    /// The body of [Compiler::prepare_exit_flags], measured by its caller.
    fn prepare_exit_flags_inner(&mut self, need: FlagNeed) -> Result<(), T1Error> {
        if !self.strict() {
            self.flags = Flags::Dead;
            return Ok(());
        }
        match self.flags {
            // A parked tuple already holds everything reachable from here: the analysis joins
            // this block's own reads into the live-in mask it was entered with, so nothing can
            // ask for a bit the predecessor did not write. Debug builds check it.
            Flags::Parked(mask) => {
                debug_assert!(
                    mask.contains(need.mask()),
                    "parked tuple {} cannot serve {} (block {:#x})",
                    mask.name(),
                    need.mask().name(),
                    self.insts.first().map_or(0, |inst| inst.addr)
                );
                Ok(())
            }
            Flags::Dead => Ok(()),
            Flags::Eflags(kind) => {
                if need.is_never() {
                    self.flags = Flags::Dead;
                    return Ok(());
                }
                if let Some(mask) = self.nzcv_synced()
                    && (mask == FlagMask::ALL
                        || (!need.has_dynamic()
                            && !need.caller_conditional()
                            && mask.contains(need.mask())))
                {
                    // `CpuState::nzcv` already holds these flags.
                    self.flags = Flags::Parked(mask);
                    return Ok(());
                }
                debug_assert!(
                    !(need.caller_conditional() && need.has_dynamic()),
                    "the global bit and the per-site byte cannot gate one pack"
                );
                if need.has_dynamic() {
                    // A trusted return under the per-call-site scheme: all four bits are owed
                    // only when the frame's return-context byte is nonzero. Testing the byte
                    // costs more than the three-instruction pack, and packing true values is
                    // always sound, so the site packs unconditionally.
                    self.cost.ctx_gate_sites += 1;
                    self.normalize(kind)?;
                    emit_pack(&mut self.asm)?;
                    self.flags = Flags::Dead;
                    return Ok(());
                }
                if !need.caller_conditional() {
                    self.normalize(kind)?;
                    self.emit_materialize_flags(need.mask())?;
                    self.flags = Flags::Parked(need.mask());
                    return Ok(());
                }
                // The global caller-liveness bit decides whether the pack is owed; as above,
                // the pack is cheaper than the test of the bit.
                self.cost.caller_flags_sites += 1;
                self.normalize(kind)?;
                emit_pack(&mut self.asm)?;
                self.flags = Flags::Dead;
                Ok(())
            }
        }
    }

    /// The cold half of a chainable exit: write pc, set the exit code, return.
    ///
    /// The pc and the exit code are written immediately instead of being carried in reserved
    /// registers, which is what frees r8..r10 to be guest homes. The epilogue does not touch
    /// eax, so the code survives the home spill and the host-register pops.
    ///
    /// This half is dead as soon as the chain site above it is patched, so with
    /// [`T1Config::shared_exit_stubs`] it is emitted once for the whole cache and the site only
    /// materialises the guest PC in `rcx` and jumps there. Only a `NextPc` exit can use the
    /// shared stub (a syscall or halt exit also has to load the exit code), and only with
    /// [`T1Config::compact_exits`], which is the switch that owns the whole cold-exit form.
    ///
    /// With [`T1Config::stub_pool`] the cold half is not emitted here at all: the entry is
    /// shared by every exit at that guest PC, so the caller points the site's own jump at it and
    /// this function returns that target (see [`crate::pool`]).
    fn emit_exit_stub(&mut self, pc: u64, code: u64) -> Result<Option<ExternalTarget>, T1Error> {
        let start = self.asm.len();
        // The cold half of a direct exit is the same three operations at every site and the
        // guest PC is the only operand, so with the pool one entry per PC is enough: the site
        // is the jump above it. A syscall or halt exit also has to load the exit code, so it
        // never shares.
        if code == EXIT_NEXT_PC
            && self.config.compact_exits
            && let Some(target) = self.pool_target(pc)
        {
            self.cost.pool_sites += 1;
            self.exited = true;
            self.code.stub += (self.asm.len() - start) as u32;
            return Ok(Some(target));
        }
        // The cold half of a direct exit is the same three operations at every site and the
        // guest PC is the only operand, so with the shared blob the site materialises the PC in
        // `rcx` and jumps to one shared copy. This is dead code whenever the chain site above
        // it is patched, which is the common case, so it only has to be small.
        if let Some(stubs) = self.shared_stubs()
            && code == EXIT_NEXT_PC
            && self.config.compact_exits
        {
            // Five bytes when the guest PC fits in a 32-bit immediate (the normal case for an
            // ELF guest, whose text is below 4 GiB), ten for a PC that needs the full 64.
            self.asm.mov_ri(SC1, pc as i64)?;
            let at = self.asm.len();
            self.asm.raw(&[0xE9, 0, 0, 0, 0])?;
            self.external_jumps.push(ExternalJump {
                at,
                target: ExternalTarget::Addr(stubs.nextpc),
            });
            self.exited = true;
            self.code.stub += (self.asm.len() - start) as u32;
            return Ok(None);
        }
        // The stub is cold whenever the chain site above it is patched, so emit the smallest
        // sequence: a direct store of the PC when it is a non-negative 32-bit value (the normal
        // case for an ELF guest) and a zeroing xor for the NextPc exit code.
        if self.config.compact_exits && pc <= i32::MAX as u64 {
            self.asm.mov_mi(&pc_mem(), pc as i64, Size::Q64)?;
        } else {
            self.asm.mov_ri(SC0, pc as i64)?;
            self.asm.mov_mr(&pc_mem(), SC0)?;
        }
        if self.config.compact_exits && code == EXIT_NEXT_PC {
            self.asm.alu_rr(AluOp::Xor, HReg::EAX, HReg::EAX)?;
        } else {
            self.asm.mov_ri(HReg::EAX, code as i64)?;
        }
        self.jmp_epilogue()?;
        self.code.stub += (self.asm.len() - start) as u32;
        Ok(None)
    }

    /// The pool target for a direct exit at `pc`, recording a pending entry when needed.
    ///
    /// Returns `None` when this block does not pool its cold halves (the switch is off, the
    /// cache did not take the shared stubs, or the form is not the compact one), which is the
    /// kill-switch path: the caller then emits the per-site cold half byte for byte.
    fn pool_target(&mut self, pc: u64) -> Option<ExternalTarget> {
        let pool = self.pool?;
        if let Some(address) = pool.entry(pc) {
            self.cost.pool_reuses += 1;
            return Some(ExternalTarget::Addr(address));
        }
        if let Some(index) = self.pool_pending.iter().position(|pending| *pending == pc) {
            self.cost.pool_reuses += 1;
            return Some(ExternalTarget::Pool(index as u32));
        }
        self.pool_pending.push(pc);
        Some(ExternalTarget::Pool(self.pool_pending.len() as u32 - 1))
    }

    /// Leave the block at a constant guest PC.
    ///
    /// When chaining is on and this is a `NextPc` exit, the jump is a patchable `jmp rel32`
    /// that starts out on the exit's cold half: the per-PC pool entry when the pool is on, the
    /// fall-through to the inline stub otherwise. [crate::chain] can later rewrite the
    /// displacement to jump into the successor's block, and unpatches it back to the same cold
    /// half. Either way a chained boundary costs no exit bookkeeping.
    fn emit_exit(&mut self, pc: u64, code: u64) -> Result<(), T1Error> {
        if code == EXIT_NEXT_PC
            && !self.loop_regs.released
            && !self.leave_only
            && let Some(block) = self.cfg.as_ref().and_then(|cfg| cfg.label_block(pc))
            && let Some(label) = self.cfg.as_ref().and_then(|cfg| cfg.labels[block])
        {
            // An edge that stays in the region: establish the label's state and jump.
            self.check_resident_vregs(pc)?;
            self.exit_begin();
            self.exited = true;
            self.settle_for_label(block)?;
            self.asm.jmp(label)?;
            self.exit_end();
            return Ok(());
        }
        self.flush_vectors_for_exit()?;
        if code == EXIT_NEXT_PC
            && pc == self.loop_regs.entry_pc
            && !self.loop_regs.released
            && !self.leave_only
            && let Some(head) = self.loop_regs.head
        {
            self.check_resident_vregs(pc)?;
            if !self.loop_regs.flag_loop {
                // The back-edge of a self-loop keeps its loop homes: straight to the loop head.
                self.exit_begin();
                self.exited = true;
                self.inner_loop = true;
                self.prepare_exit_flags(self.successor_reads(pc))?;
                if self.config.bounded_chains() {
                    self.emit_loop_charge(pc)?;
                }
                self.asm.jmp(head)?;
                self.exit_end();
                return Ok(());
            }
            if let Flags::Eflags(kind) = self.flags {
                // The head sits after the entry unpack, which leaves canonical flags in EFLAGS:
                // hand them over the same way, with no pack and no unpack.
                self.exit_begin();
                self.exited = true;
                self.inner_loop = true;
                self.normalize(kind)?;
                self.asm.jmp(head)?;
                self.exit_end();
                return Ok(());
            }
            if self.region_mode && matches!(self.flags, Flags::Parked(_)) {
                // A region edge that reaches the head with the tuple parked (through a label):
                // unpack it, as the entry did.
                self.exit_begin();
                self.exited = true;
                self.inner_loop = true;
                self.emit_restore_flags()?;
                self.flags = Flags::Eflags(FlagKind::Sub);
                self.asm.jmp(head)?;
                self.exit_end();
                return Ok(());
            }
            // Flags not in EFLAGS here: take the ordinary exit to the block entry below.
        }
        self.exit_begin();
        self.flush_resident_vregs()?;
        // A dirty value-cache slot has to reach CpuState before control leaves the block, on
        // every exit: chained, unchained, syscall, halt or a paired call's slow path.
        self.flush_values()?;
        let need = if code == EXIT_NEXT_PC {
            self.successor_reads(pc)
        } else {
            // Not a fall-through: a syscall or a halt observes, and resumes, the whole tuple.
            FlagNeed::boundary()
        };
        self.prepare_exit_flags(need)?;
        // A backward edge polls the interrupt byte; EFLAGS are free after the pack. The
        // interrupted path is the site's own cold half (bound right after the site), which
        // returns to the dispatcher at `pc` whether or not the site is patched.
        // Under [T1Config::poll_entry] the chain site links to the target's poll entry
        // instead (poll_entries implies chainable).
        let poll_link = code == EXIT_NEXT_PC && self.backward_poll(pc);
        let interrupt = if poll_link && !self.config.poll_entries() {
            Some(self.emit_poll_check()?)
        } else {
            None
        };
        if code == EXIT_NEXT_PC
            && !poll_link
            && let Some((link, entry)) = self.inline_side_call(pc)
        {
            self.emit_side_call(link, entry)?;
        }
        if self.chainable() && code == EXIT_NEXT_PC {
            // Align the displacement field so the patch is a single aligned atomic store.
            let pad = (4 - ((self.asm.len() + 1) & 3)) & 3;
            // One multi-byte nop: a single instruction for the pipeline whatever the pad.
            let mut nops = [0u8; 3];
            fill_nops(&mut nops[..pad]);
            self.asm.raw(&nops[..pad])?;
            let offset = self.asm.len() + 1;
            self.code.align += pad as u32;
            // The site: one jmp whose displacement is rewritten by the chain patch. Spelled out
            // instead of going through a label so each site costs no label/fixup bookkeeping in
            // the assembler.
            let at = self.asm.len();
            self.asm.raw(&[0xE9, 0, 0, 0, 0])?;
            if let Some(label) = interrupt {
                self.asm.bind(label)?;
            }
            // A pooled exit's cold half is this very jump, so point it at the entry and patch
            // the displacement once the block (and the entry) are placed; the non-pooled forms
            // fall through to the bytes emitted here.
            if let Some(target) = self.emit_exit_stub(pc, code)? {
                self.external_jumps.push(ExternalJump { at, target });
                if interrupt.is_some() {
                    // The poll's arm needs the cold half too: jump to the same pool entry.
                    let at = self.asm.len();
                    self.asm.raw(&[0xE9, 0, 0, 0, 0])?;
                    self.external_jumps.push(ExternalJump { at, target });
                }
            }
            self.sites.push(ChainSite {
                target_pc: pc,
                offset,
                poll: poll_link && self.config.poll_entries(),
            });
        } else {
            if let Some(label) = interrupt {
                self.asm.bind(label)?;
            }
            // Only a chain site can be pooled; anything else emits its cold half here.
            let pooled = self.emit_exit_stub(pc, code)?;
            debug_assert!(pooled.is_none(), "a non-chain exit cannot use the pool");
        }
        self.exit_end();
        Ok(())
    }

    /// Whether the exit to `pc` being emitted leaves an inlined callee half-way (a side exit
    /// of its code that is not its return): the link of the inlined call and the published
    /// entry of the block at `pc`.
    fn inline_side_call(&self, pc: u64) -> Option<(u64, u32)> {
        if !self.region_mode || self.leave_only || !self.chainable() {
            return None;
        }
        let cfg = self.cfg.as_ref()?;
        let link = cfg.call_link_at(self.poll_source)?;
        if pc == link || pc == cfg.pcs[0] {
            return None;
        }
        let entry = self.paired_entry(pc)?;
        Some((link, entry))
    }

    /// A side exit out of an inlined callee, made as the paired call the inlining removed.
    ///
    /// The code the exit reaches is the rest of the callee, which ends in `RET x30` with the
    /// inlined call's link in `x30`. Entered by a plain jump that return would find no frame
    /// and leave through the shadow-map probe, at a site every caller of the function
    /// shares. So the arm pushes the link and host-calls the target block, exactly like
    /// [Compiler::emit_paired_call]; the return lands here and continues at the link. With
    /// the frame limit reached it falls into the ordinary exit that follows.
    ///
    /// The caller has made the guest state architectural for the target (values flushed,
    /// flags packed for it), which is also what the fall-back exit needs.
    fn emit_side_call(&mut self, link: u64, entry: u32) -> Result<(), T1Error> {
        self.cost.call_sites += 1;
        let full = self.asm.label();
        self.asm.mov_ri(SC0, link as i64)?;
        emit_push_link(&mut self.asm, SC0, full)?;
        let at = self.asm.len();
        self.asm.raw(&[0xE8, 0, 0, 0, 0])?;
        self.external_jumps.push(ExternalJump {
            at,
            target: ExternalTarget::Addr(entry),
        });
        // Landing pad: an independently translated block ran, so nothing cached survives and
        // only a full tuple can be relied on. The fall-back arm continues from the state the
        // caller prepared.
        let flags = self.flags;
        let values = self.values;
        self.values.reset();
        emit_pop_link(&mut self.asm)?;
        self.flags = if self.strict() {
            Flags::Parked(FlagMask::ALL)
        } else {
            Flags::Dead
        };
        self.emit_exit(link, EXIT_NEXT_PC)?;
        self.flags = flags;
        self.values = values;
        self.asm.bind(full)?;
        Ok(())
    }

    /// Whether an exit to `target` from the current instruction is a backward edge that must
    /// poll ([T1Config::poll_backedges]): every guest cycle contains an edge whose target is
    /// at or below its source, an indirect branch or a return.
    fn backward_poll(&self, target: u64) -> bool {
        self.config.poll_backedges
            && !self.poll_skip
            && target <= self.poll_source
            && self.config.poll_mask & 1 != 0
    }

    /// The entry a direct call to `target` uses: the callee's poll entry, just before its body
    /// entry `entry`, when the call is a backward edge under [T1Config::poll_entry].
    fn poll_link_entry(&self, target: u64, entry: u32) -> u32 {
        if self.config.poll_entries() && self.backward_poll(target) {
            self.call_polls
                .iter()
                .find(|&&(pc, _)| pc == target)
                .map_or(entry, |&(_, poll)| poll)
        } else {
            entry
        }
    }

    /// Whether a direct call to `target` links to the callee's poll entry (a backward call
    /// under [T1Config::poll_entry] whose callee has one; [Compiler::call_polls]).
    fn call_links_poll(&self, target: u64) -> bool {
        self.config.poll_entries()
            && self.backward_poll(target)
            && (self.call_polls.iter().any(|&(pc, _)| pc == target)
                || (target == self.loop_regs.entry_pc && self.poll_entry_label.is_some()))
    }

    /// Whether a label at `pc` is a loop head: some branch of this block reaches it backwards
    /// (from a branch at or above it), so it polls under [T1Config::poll_backedges].
    fn is_poll_head(&self, pc: u64) -> bool {
        self.config.poll_backedges
            && self.insts.iter().any(|inst| {
                let target = match inst.op {
                    Op::CondBranch { cond, target } if !matches!(cond, Cond::Nv) => target,
                    Op::CompareBranch { target, .. }
                    | Op::TestBranch { target, .. }
                    | Op::Branch { target }
                    | Op::BranchLink { target } => target,
                    _ => return false,
                };
                target == pc && pc <= inst.addr
            })
    }

    /// `cmp byte [state + interrupt], 0; jne <label>`, returning the (unbound) label. EFLAGS
    /// must be free here.
    fn emit_poll_check(&mut self) -> Result<Label, T1Error> {
        self.cost.poll_sites += 1;
        self.asm.alu_mi(
            AluOp::Cmp,
            &Mem::base_disp(STATE, INTERRUPT_OFF),
            0,
            Size::B8,
        )?;
        let label = self.asm.label();
        self.asm.jcc(X86Cond::Ne, label)?;
        Ok(label)
    }

    /// Make `from` (a forward label) a trampoline to `to`: bound out of line after the next
    /// unconditional transfer, so it costs nothing on the straight path.
    fn redirect(&mut self, from: Label, to: Label) -> Result<(), T1Error> {
        self.poll_redirects.push((from, to));
        Ok(())
    }

    /// Poll at a loop head (a label some branch of this block reaches backwards). The guest
    /// state here is the head's settled state; the interrupted arm leaves to the dispatcher
    /// at `pc` from a snapshot of it. When the guest flags are live in EFLAGS (a flag-carrying
    /// loop) the check is the flag-free `movzx ecx; jrcxz`.
    fn emit_head_poll(&mut self, pc: u64) -> Result<(), T1Error> {
        if !self.config.poll_backedges || self.config.poll_mask & 2 == 0 {
            return Ok(());
        }
        self.cost.poll_sites += 1;
        let label = self.asm.label();
        let state = Mem::base_disp(STATE, INTERRUPT_OFF);
        if matches!(self.flags, Flags::Eflags(_)) || self.flag_save.is_some() {
            self.asm.movzx_rm(HReg::ECX, &state, Size::B8)?;
            // jrcxz over the 5-byte jmp to the arm.
            self.asm.raw(JRCXZ_OVER_JMP)?;
            let at = self.asm.len();
            self.asm.jmp(label)?;
            debug_assert_eq!(self.asm.len() - at, 5, "the jrcxz skips a rel32 jmp");
        } else {
            self.asm.alu_mi(AluOp::Cmp, &state, 0, Size::B8)?;
            self.asm.jcc(X86Cond::Ne, label)?;
        }
        let dirty_vectors = self.vres.is_some() || self.vcache.has_dirty();
        self.side_exits.push(SideExit {
            label,
            target: pc,
            flags: self.flags,
            values: self.values,
            loop_released: self.loop_regs.released,
            rdirty: self.rdirty,
            flag_save: self.flag_save,
            fault: false,
            recovery: None,
            vcache: dirty_vectors.then_some(self.vcache),
            leave: true,
            guard: None,
            replay: None,
            source: pc,
            poll: true,
        });
        Ok(())
    }

    /// The interrupted arm of a poll: leave to the dispatcher at `pc` without a chain site,
    /// with the guest state architectural.
    fn emit_poll_exit(&mut self, pc: u64) -> Result<(), T1Error> {
        self.flush_vectors_for_exit()?;
        self.exit_begin();
        self.flush_resident_vregs()?;
        self.flush_values()?;
        self.prepare_exit_flags(self.successor_reads(pc))?;
        self.emit_unchained_stub(pc)?;
        self.exit_end();
        Ok(())
    }

    /// Leave the block at `pc` after a system instruction the dispatcher must observe.
    ///
    /// This is [Compiler::emit_exit] without the patchable chain site: the successor must not
    /// run until the dispatcher has applied the instruction's machine effect (republish the
    /// translation regime, apply a `TLBI`/cache invalidation, honour an idle wait). The cold
    /// half is the ordinary `NextPc` stub, so the exit still writes `CpuState::pc` and returns
    /// the same code as any other fall-through; only chaining is suppressed.
    fn emit_machine_turn_exit(&mut self, pc: u64) -> Result<(), T1Error> {
        self.exit_begin();
        self.flush_resident_vregs()?;
        self.flush_values()?;
        self.prepare_exit_flags(self.successor_reads(pc))?;
        self.emit_unchained_stub(pc)?;
        self.exit_end();
        Ok(())
    }

    /// The cold half of a `NextPc` exit at `pc` with no chain site in front of it.
    ///
    /// A pooled cold half is not emitted in place, so the jump to the pool entry is.
    fn emit_unchained_stub(&mut self, pc: u64) -> Result<(), T1Error> {
        if let Some(target) = self.emit_exit_stub(pc, EXIT_NEXT_PC)? {
            let at = self.asm.len();
            self.asm.raw(&[0xE9, 0, 0, 0, 0])?;
            self.external_jumps.push(ExternalJump { at, target });
        }
        Ok(())
    }

    /// The exit of a guest-memory recovery stub: the helper fault and the guest PC are already
    /// in the call frame, so the stub only makes the guest state architectural and returns
    /// through the epilogue; [`T1::run_block`] reports the frame's fault before it looks at the
    /// exit code or `CpuState::pc`.
    ///
    /// The fault can be at any instruction of the block, where the successor analysis knows
    /// nothing, so flags still in EFLAGS are packed whole. A parked tuple already holds every
    /// bit the rest of the block can read, and the dispatcher's T0 step resumes from it.
    fn emit_recovery_exit(&mut self) -> Result<(), T1Error> {
        self.exit_begin();
        self.flush_values()?;
        if matches!(self.flags, Flags::Eflags(_)) {
            self.prepare_exit_flags(FlagNeed::boundary())?;
        }
        self.jmp_epilogue()?;
        self.exit_end();
        Ok(())
    }

    /// Whether host faults on direct guest accesses are recovered (see [Compiler::guest_access]).
    ///
    /// System mode reaches guest memory through the memory-operation thunk and its software
    /// TLB, never through the identity map, so it has no such accesses to recover.
    fn fault_recovery(&self) -> bool {
        !self.config.system_mem
    }

    /// Record that the next host instruction accesses guest memory for the instruction at `pc`.
    ///
    /// User mode dereferences guest addresses directly through the identity map, so an
    /// unmapped or protected guest page is a host `SIGSEGV`/`SIGBUS` at that instruction. The
    /// site is remembered with a cold recovery stub built from the compile-time state right
    /// here (flags, value and vector caches, loop homes, the coalesced flag save): the host
    /// fault handler resumes the faulting thread at the stub, which makes the guest state
    /// architectural as of the start of the instruction and leaves through the helper-fault
    /// exit, so the dispatcher re-executes exactly that instruction in T0 and the guest sees a
    /// precise fault with the right PC, registers, `si_addr` and `si_code`.
    ///
    /// The contract for a template is that nothing guest-visible changes between its start and
    /// its last possible faulting access, except the destination registers of a load (which
    /// are UNKNOWN after a faulting load) and a base register advance recorded in
    /// [Compiler::fault_undo].
    fn guest_access(&mut self, pc: u64) -> Result<(), T1Error> {
        if !self.fault_recovery() {
            return Ok(());
        }
        let site = self.asm.label();
        self.asm.bind(site)?;
        let vcache = self.vcache;
        self.add_fault_site(site, pc, vcache, false)
    }

    /// Attach the recovery stub for the current state (with `vcache` as the vector cache state
    /// at the access) to the already bound `site`.
    fn add_fault_site(
        &mut self,
        site: Label,
        pc: u64,
        vcache: crate::neon::VCache,
        vzero: bool,
    ) -> Result<(), T1Error> {
        if !self.fault_recovery() {
            return Ok(());
        }
        // Only what the stub has to write back: a slot the instruction allocated for its
        // destination holds no guest value yet (the faulting access did not happen), and a
        // clean slot is already in `CpuState`.
        let fault_values = self.values.dirty_only(self.vc_fresh);
        let state = FaultState {
            vzero,
            flags: self.flags,
            values: fault_values,
            loop_released: self.loop_regs.released,
            rdirty: self.rdirty,
            flag_save: self.flag_save,
            vslots: vcache.dirty_slots(),
            undo: self.fault_undo,
        };
        // Nothing to make architectural: resume in the epilogue itself, no stub bytes at all.
        let trivial = !vzero
            && !matches!(self.flags, Flags::Eflags(_))
            && !fault_values.has_dirty()
            && (!self.loop_regs.active || self.loop_regs.released)
            && self.flag_save.is_none()
            && !vcache.has_dirty()
            && self.fault_undo.is_none();
        if trivial {
            if !self.shared_epilogue() {
                self.epilogue()?;
            }
            self.fault_sites.push((site, FaultTarget::Epilogue, pc));
            return Ok(());
        }
        let known = self
            .fault_stubs
            .iter()
            .find(|(known, _)| *known == state)
            .map(|(_, label)| *label);
        let stub = match known {
            Some(label) => label,
            None => {
                let label = self.asm.label();
                self.side_exits.push(SideExit {
                    label,
                    target: pc,
                    flags: self.flags,
                    values: fault_values,
                    loop_released: self.loop_regs.released,
                    rdirty: self.rdirty,
                    flag_save: self.flag_save,
                    fault: true,
                    recovery: Some(Recovery {
                        vcache,
                        undo: self.fault_undo,
                        vzero,
                    }),
                    vcache: None,
                    leave: false,
                    guard: None,
                    replay: None,
                    source: self.poll_source,
                    poll: false,
                });
                self.fault_stubs.push((state, label));
                label
            }
        };
        self.fault_sites.push((site, FaultTarget::Stub(stub), pc));
        Ok(())
    }

    /// Whether every exit of this block leaves through the shared out-of-line epilogue.
    fn shared_epilogue(&self) -> bool {
        self.shared_home.is_some() && self.masks == all_homes(self.config)
    }

    /// Attach recovery stubs to the sites a template marked with [Assembler::mark].
    fn take_marked_sites(&mut self, pc: u64) -> Result<(), T1Error> {
        for site in self.asm.take_marks() {
            let vcache = self.vcache;
            self.add_fault_site(site, pc, vcache, true)?;
        }
        Ok(())
    }

    /// Leave the block at a guest PC held in `pc_reg` (BR, BLR, RET).
    ///
    /// The successor is unknown, so NZCV is always materialised here and the exit is not
    /// chainable: the dispatcher decides where to go next.
    ///
    /// With [T1Config::indirect_dispatch] the exit first probes the shadow map ([crate::dispatch]):
    /// on a hit it jumps straight to the successor's translated entry, which is exactly what a
    /// chained direct exit does (same ABI, same materialised NZCV), and on a miss it takes the
    /// ordinary dispatcher path with `CpuState::pc` already set to the guest target. The target
    /// is parked in [`DISPATCH_TARGET`] across the NZCV pack, which clobbers `rax`/`rcx`/`rdx`.
    fn emit_exit_reg(&mut self, pc_reg: HReg, code: u64) -> Result<(), T1Error> {
        debug_assert_eq!(code, EXIT_NEXT_PC, "only NextPc exits are indirect");
        self.emit_exit_reg_expecting(pc_reg, None)
    }

    /// [Compiler::emit_exit_reg] with an inline guess: when the target equals `expected` (the
    /// value the block's GOT slot held at translation time), leave through an ordinary
    /// chainable direct exit to it, which costs a compare and a jump instead of the
    /// shadow-map probe and its two dependent loads. Any other target takes the probe, so a
    /// slot that is rebound later only loses the shortcut.
    fn emit_exit_reg_expecting(
        &mut self,
        pc_reg: HReg,
        expected: Option<u64>,
    ) -> Result<(), T1Error> {
        let code = EXIT_NEXT_PC;
        self.exit_begin();
        // The same write-back rule as a direct exit: the dispatcher, the T0 fallback and the
        // shadow-map target all see only CpuState. The flush uses r8..r10, never the target.
        self.flush_values()?;
        // Park the target in r11 before the NZCV pack, which may clobber rax/rcx/rdx.
        if pc_reg != DISPATCH_TARGET {
            self.asm.mov_rr(DISPATCH_TARGET, pc_reg)?;
        }
        // The probe clobbers EFLAGS, so NZCV is written first; the hit target then reads it
        // back exactly as it would after a chained direct branch. Under the AAPCS64 return
        // rule a `RET x30` hands over no flags at all.
        // (A region's list does not end where its returns are, so it keeps the full pack.)
        let ret_lr = !self.region_mode
            && self
                .insts
                .last()
                .is_some_and(|inst| matches!(inst.op, Op::Ret { rn } if rn == LR));
        let blr = !self.region_mode
            && self
                .insts
                .last()
                .is_some_and(|inst| matches!(inst.op, Op::BranchLinkReg { .. }));
        let need = if (ret_lr && self.abi_returns()) || (blr && self.abi_calls()) {
            FlagNeed::NEVER
        } else {
            FlagNeed::boundary()
        };
        self.prepare_exit_flags(need)?;
        // Every indirect edge may close a cycle: poll before the guess and the probe, with the
        // ordinary dispatcher exit (pc from r11) as the interrupted path.
        // Under [T1Config::poll_entry] the probe's table base is the poll.
        let interrupt = if self.config.poll_backedges
            && !self.config.poll_indirect()
            && !self.poll_skip
            && self.config.poll_mask & 4 != 0
        {
            Some(self.emit_poll_check()?)
        } else {
            None
        };
        if let Some(expected) = expected {
            // EFLAGS are free after the pack. Both arms start from the same state: values
            // flushed, loop homes handed back, the tuple written.
            let other = self.asm.label();
            if expected <= i32::MAX as u64 {
                self.asm
                    .alu_ri(AluOp::Cmp, DISPATCH_TARGET, expected as i64)?;
            } else {
                self.asm.mov_ri(SC0, expected as i64)?;
                self.asm.alu_rr(AluOp::Cmp, DISPATCH_TARGET, SC0)?;
            }
            self.asm.jcc(X86Cond::Ne, other)?;
            let flags = self.flags;
            let skip = self.poll_skip;
            self.poll_skip |= interrupt.is_some();
            self.emit_exit(expected, EXIT_NEXT_PC)?;
            self.poll_skip = skip;
            self.flags = flags;
            self.asm.bind(other)?;
        }
        // The probe and the dispatcher fallback are the same bytes at every site, so with the
        // shared blob they are emitted once and the site is one five-byte jump. Only the exit
        // code is ever `NextPc` here: SVC and HLT exits go through [Compiler::emit_exit].
        if let Some(stubs) = self.shared_stubs()
            && code == EXIT_NEXT_PC
        {
            // The probe's hit path stays inline: one shared `jmp rax` for every indirect
            // branch of the program would give the host predictor a single site to learn all
            // of their targets from. Only the miss half is shared.
            let target = if self.indirect() {
                self.emit_dispatch_probe()?;
                stubs.indirect_miss
            } else {
                stubs.indirect
            };
            let at = self.asm.len();
            self.asm.raw(&[0xE9, 0, 0, 0, 0])?;
            self.external_jumps.push(ExternalJump {
                at,
                target: ExternalTarget::Addr(target),
            });
            if let Some(label) = interrupt {
                self.asm.bind(label)?;
                let at = self.asm.len();
                self.asm.raw(&[0xE9, 0, 0, 0, 0])?;
                // The miss half: it leaves without probing (the probing stub would find the
                // target and run on).
                self.external_jumps.push(ExternalJump {
                    at,
                    target: ExternalTarget::Addr(stubs.indirect_miss),
                });
            }
            self.exited = true;
            self.exit_end();
            return Ok(());
        }
        if self.indirect() && code == EXIT_NEXT_PC {
            self.emit_dispatch_probe()?;
        }
        if let Some(label) = interrupt {
            self.asm.bind(label)?;
        }
        // Miss (or indirect dispatch disabled): the ordinary dispatcher exit.
        self.asm.mov_mr(&pc_mem(), DISPATCH_TARGET)?;
        self.asm.mov_ri(HReg::EAX, code as i64)?;
        self.jmp_epilogue()?;
        self.exit_end();
        Ok(())
    }

    /// The shared cold-exit stubs installed in this cache, when they can be used.
    fn shared_stubs(&self) -> Option<SharedStubs> {
        if !self.config.shared_exit_stubs {
            return None;
        }
        // The shared stub's epilogue is the shared all-homes one, so a block with a precise
        // mask set (a single-step block) must keep its own cold exit half.
        if self.masks != all_homes(self.config) {
            return None;
        }
        self.shared_home.and_then(|home| home.stubs)
    }

    /// Emit the shadow-map probe for an indirect exit whose guest target is in
    /// [`DISPATCH_TARGET`].
    ///
    /// Layout (the target is `r11`, the frame `rsi`):
    ///
    /// ```text
    /// mov   rcx, r11
    /// and   rcx, 0x3FFFC            ; the index, still scaled by the 4-byte instruction slot
    /// mov   rax, [rsi + DISPATCH]   ; 16-byte (tag, entry) slots
    /// cmp   r11, [rax + rcx*4]      ; exact PC check: a collision cannot mis-dispatch
    /// jne   miss
    /// add   qword [rsi + HITS], 1   ; only with `count_indirect_hits`
    /// jmp   [rax + rcx*4 + 8]       ; straight into the translated block
    /// miss:
    /// add   qword [rsi + MISSES], 1
    /// ```
    ///
    /// It falls through on a miss with `r11` still holding the target. The counters live in
    /// the per-invocation frame (the hit one only on request, the miss one always); counting
    /// there keeps the counters out of the code pages and lets [T1::run_block] fold
    /// them into [`IndirectStats`].
    fn emit_dispatch_probe(&mut self) -> Result<(), T1Error> {
        self.cost.indirect_sites += 1;
        emit_dispatch_probe(
            &mut self.asm,
            self.config.count_indirect_hits,
            self.config.poll_indirect(),
        )
    }

    /// A paired `BL`: record the expected link, host-`call` the translated callee, and continue
    /// at `pc + 4` on the landing pad.
    ///
    /// The call frame is the guest link pushed under the host return address
    /// ([emit_push_link]). The number of pending frames is checked at run time; at the limit
    /// the template takes the cold path, which is the ordinary unpaired exit to the callee. A host return from the callee
    /// lands immediately after `call`, where the pad emits a normal (chainable) exit to
    /// `pc + 4`. The callee's `RET x30` has already validated `x30` against the pushed link, so
    /// the pad only drops it.
    fn emit_paired_call(&mut self, inst: &Inst, target: u64, entry: u32) -> Result<(), T1Error> {
        self.cost.call_sites += 1;
        // Both arms leave the block (the fast arm returns into the landing pad), so the cached
        // values are written back before the host call and the callee's slow path can rely on
        // CpuState alone.
        self.flush_values()?;
        let continuation = inst.addr.wrapping_add(4);
        let kind = self.call_site_kind();
        // Pack for the callee's entry before anything here touches EFLAGS. The exit need was
        // resolved against this site's [CallKind], so when the continuation has no
        // unconditional need it is the *current* context byte that decides the pack -- and
        // that is exactly the byte the call is about to install for the inherit kind.
        self.prepare_exit_flags(self.successor_reads(target))?;
        if self.call_site_flags() {
            self.cost.call_site_flags_sites += 1;
            match kind {
                CallKind::Live => self.cost.call_site_flags_live += 1,
                CallKind::Inherit => self.cost.call_site_flags_inherit += 1,
                CallKind::Dead => self.cost.call_site_flags_dead += 1,
            }
        }
        // x30 = pc + 4.
        let link = SC0;
        self.asm.mov_ri(link, continuation as i64)?;
        self.writeback_zr(LR, link)?;
        let slow = self.asm.label();
        // A backward call (recursion, or a loop through a lower function) polls; the slow
        // arm is the ordinary exit to the callee, which polls again and leaves. Under
        // [T1Config::poll_entry] the call enters the callee's poll entry instead.
        let entry = self.poll_link_entry(target, entry);
        if self.backward_poll(target) && !self.call_links_poll(target) {
            let interrupt = self.emit_poll_check()?;
            self.redirect(interrupt, slow)?;
        }
        // The frame: the link, then the return address the `call` pushes. With CAPACITY frames
        // pending the site takes the dispatcher exit instead.
        emit_push_link(&mut self.asm, link, slow)?;
        // A direct `call rel32` to the callee's body entry; the displacement is filled in once
        // the block is placed, like the shared-sequence jumps (the callee's offset is fixed).
        let at = self.asm.len();
        self.asm.raw(&[0xE8, 0, 0, 0, 0])?;
        self.external_jumps.push(ExternalJump {
            at,
            target: ExternalTarget::Addr(entry),
        });
        // The callee is an independently translated block: it started with an empty value cache,
        // may have used r8..r10 for its own values and spilled nothing on return, so the caller's
        // slots are gone. Anything the landing pad needs is re-read from CpuState.
        self.values.reset();
        // Landing pad: the callee returned through the host stack.
        emit_pop_link(&mut self.asm)?;
        self.flags = if self.strict() {
            // The callee packed what its own exits needed; a full tuple is the only mask this
            // block can rely on after an arbitrary callee, and `prepare_exit_flags` below
            // re-packs when the continuation wants the flags.
            Flags::Parked(FlagMask::ALL)
        } else {
            Flags::Dead
        };
        self.emit_exit(continuation, EXIT_NEXT_PC)?;
        self.asm.bind(slow)?;
        self.emit_exit(target, EXIT_NEXT_PC)?;
        Ok(())
    }

    /// Whether a `BLR` is paired with its callee's return like a `BL` ([Compiler::emit_paired_call_reg]).
    ///
    /// It needs the shadow-map probe (the only way to find the callee's translated entry) and
    /// call pairing. The two caller-flag schemes keep the plain exit: their return-context
    /// protocol is defined for direct call sites only. A region handles its own calls.
    fn pairs_indirect_calls(&self) -> bool {
        self.pairing()
            && self.indirect()
            && !self.region_mode
            && !self.config.caller_flags
            && !self.config.call_site_flags
    }

    /// A paired `BLR`: probe the shadow map for the callee and, on a hit, push the link and
    /// host-`call` the translated entry, so the callee's `RET x30` returns
    /// with a host `ret` into the landing pad instead of leaving through the dispatcher.
    ///
    /// ```text
    /// mov   r11, <rn>               ; the target, read before x30 is written
    /// (pack NZCV)                   ; the callee is an unknown block
    /// mov   rax, pc+4 ; x30 = rax
    /// (shadow-map probe of r11; miss -> ordinary indirect exit)
    /// mov   rdx, pc+4
    /// cmp   rsp, [rsi + HOST_LIMIT] ; jbe tail
    /// push  rdx
    /// call  rax
    /// lea   rsp, [rsp + 8]          ; landing pad: drop the link, chainable exit to pc+4
    /// tail: jmp rax                 ; CAPACITY frames pending: an unpaired hit, as before
    /// ```
    ///
    /// A miss leaves with nothing pushed, because the dispatcher exit discards the host frames;
    /// the next execution of the site finds the callee in the map.
    fn emit_paired_call_reg(&mut self, inst: &Inst, rn: Reg) -> Result<(), T1Error> {
        self.cost.call_sites += 1;
        self.flush_values()?;
        let continuation = inst.addr.wrapping_add(4);
        self.load_zr(DISPATCH_TARGET, rn, Size::Q64)?;
        // AAPCS64 (`T1Config::abi_call_flags`): the callee reads no flags at its entry.
        self.prepare_exit_flags(if self.abi_calls() {
            FlagNeed::NEVER
        } else {
            FlagNeed::boundary()
        })?;
        self.asm.mov_ri(SC0, continuation as i64)?;
        self.writeback_zr(LR, SC0)?;
        // The probe of [emit_dispatch_probe], with the hit turned into a call.
        self.cost.indirect_sites += 1;
        let miss = self.asm.label();
        let tail = self.asm.label();
        if self.config.poll_backedges && !self.config.poll_indirect() {
            let interrupt = self.emit_poll_check()?;
            self.redirect(interrupt, miss)?;
        }
        let entry = emit_dispatch_slot(&mut self.asm, miss, self.config.poll_indirect())?;
        self.asm.mov_rm(SC0, &entry)?;
        if self.config.count_indirect_hits {
            // `rdx` is free until the link is loaded into it below.
            load_frame(&mut self.asm, SC2)?;
            self.asm
                .alu_mi(AluOp::Add, &frame_mem(SC2, HITS_OFF), 1, Size::Q64)?;
        }
        // Push the link, unless CAPACITY frames are pending.
        self.asm.mov_ri(SC2, continuation as i64)?;
        emit_push_link(&mut self.asm, SC2, tail)?;
        self.asm.call_r(SC0)?;
        // Landing pad: the callee returned through the host stack. It is an independently
        // translated block, so nothing cached survives and only a full tuple can be relied on.
        self.values.reset();
        emit_pop_link(&mut self.asm)?;
        let flags = self.flags;
        self.flags = if self.strict() {
            Flags::Parked(FlagMask::ALL)
        } else {
            Flags::Dead
        };
        self.emit_exit(continuation, EXIT_NEXT_PC)?;
        self.flags = flags;
        self.asm.bind(tail)?;
        self.asm.jmp_r(SC0)?;
        // Miss: the ordinary dispatcher exit, with the guest target in r11.
        self.asm.bind(miss)?;
        // The table base in `rax` is dead on a miss.
        load_frame(&mut self.asm, SC0)?;
        self.asm
            .alu_mi(AluOp::Add, &frame_mem(SC0, MISSES_OFF), 1, Size::Q64)?;
        self.exit_begin();
        if let Some(stubs) = self.shared_stubs() {
            let at = self.asm.len();
            self.asm.raw(&[0xE9, 0, 0, 0, 0])?;
            self.external_jumps.push(ExternalJump {
                at,
                target: ExternalTarget::Addr(stubs.indirect_miss),
            });
        } else {
            self.asm.mov_mr(&pc_mem(), DISPATCH_TARGET)?;
            self.asm.mov_ri(HReg::EAX, EXIT_NEXT_PC as i64)?;
            self.jmp_epilogue()?;
        }
        self.exited = true;
        self.exit_end();
        Ok(())
    }

    /// `RET x30` with call pairing: return with a host `ret` when `x30` still names the link
    /// recorded by the matching call site.
    ///
    /// The fast path is `cmp x30, [rsp + 8]; jne slow; ret`: the innermost frame's link sits
    /// right above the host return address, and the host return-address predictor sees the
    /// pair. Everything else -- a modified `x30`, a return from a function that was entered
    /// through the dispatcher (which compares against the root frame, see
    /// [emit_root_call_frame]) -- falls through to the ordinary indirect exit, whose epilogue
    /// also unwinds any host frames left behind. NZCV is
    /// materialised before the check under the strict policy because the landing pad continues
    /// inside the same host invocation.
    fn emit_paired_ret(&mut self) -> Result<(), T1Error> {
        self.cost.call_returns += 1;
        // The fast path is a host ret into the caller's landing pad, which was compiled with an
        // empty cache; the slow path is an ordinary indirect exit. Both need CpuState current.
        self.flush_values()?;
        // The flags this return hands over are needed exactly when the frame's return-context
        // byte says the continuation reads them; without the switch, an unknown successor
        // keeps the unconditional pack.
        let need = if self.abi_returns() {
            FlagNeed::NEVER
        } else if self.call_site_flags() {
            FlagNeed::dynamic()
        } else {
            FlagNeed::boundary()
        };
        self.prepare_exit_flags(need)?;
        self.load_zr(SC1, LR, Size::Q64)?;
        let slow = self.asm.label();
        // No poll on the fast path: it returns exactly to its call site's `pc + 4` (the link
        // check guarantees it), so a call/return pair is a forward step at the caller's depth,
        // and a cycle through it still has a backward edge, an indirect branch or a backward
        // (recursive) call, which poll. The slow arm is an indirect exit and polls.
        // Compare x30 with the link of the innermost frame (the root frame when no paired call
        // is pending, see [emit_root_call_frame]); the caller's landing pad pops it.
        self.asm
            .alu_rm(AluOp::Cmp, SC1, &Mem::base_disp(HReg::RSP, 8))?;
        self.asm.jcc(X86Cond::Ne, slow)?;
        self.asm.ret()?;
        self.asm.bind(slow)?;
        self.emit_exit_reg(SC1, EXIT_NEXT_PC)?;
        Ok(())
    }

    /// A two-way exit used by B.cond, CBZ/CBNZ and TBZ/TBNZ.
    fn emit_cond_exit(
        &mut self,
        cc: X86Cond,
        target: u64,
        fallthrough: u64,
    ) -> Result<(), T1Error> {
        if self.is_side() && (target == self.continuation() || fallthrough == self.continuation()) {
            return self.emit_side_jcc(cc, target, fallthrough);
        }
        // An arm that needs no exit code (the loop head, a region label) is the jcc itself.
        if let Some(label) = self.free_edge(target) {
            self.exit_begin();
            self.inner_loop = true;
            self.asm.jcc(cc, label)?;
            let result = self.emit_exit(fallthrough, EXIT_NEXT_PC);
            self.exit_end();
            return result;
        }
        if let Some(label) = self.free_edge(fallthrough) {
            self.exit_begin();
            self.inner_loop = true;
            self.asm.jcc(invert_cc(cc), label)?;
            let result = self.emit_exit(target, EXIT_NEXT_PC);
            self.exit_end();
            return result;
        }
        self.exit_begin();
        // A loop-resident self-loop: the taken back edge stays in the block with the vector
        // registers live, and only the leaving path writes them back.
        if let Some((head, head_pc, head_state)) = self.loop_head
            && target == head_pc
        {
            if self.vcache.compatible_with(&head_state) {
                if self.counted_loop() {
                    let leave = self.asm.label();
                    let saved_flags = self.flags;
                    self.asm.jcc(invert_cc(cc), leave)?;
                    self.flags = Flags::Dead;
                    self.emit_loop_charge(head_pc)?;
                    self.asm.jmp(head)?;
                    self.asm.bind(leave)?;
                    self.flags = saved_flags;
                    self.inner_loop = true;
                    self.vcache.flush(&mut self.asm)?;
                    self.vcache.invalidate();
                    self.loop_head = None;
                    let result = self.emit_exit(fallthrough, EXIT_NEXT_PC);
                    self.exit_end();
                    return result;
                }
                self.asm.jcc(cc, head)?;
                self.inner_loop = true;
            }
            self.vcache.flush(&mut self.asm)?;
            self.vcache.invalidate();
            self.loop_head = None;
        }
        // A backward target (a loop back-edge) is the likely arm, so it goes on the jcc's
        // fall-through: a chained iteration then costs one taken jump instead of two.
        let backward = self.insts.last().is_some_and(|inst| target <= inst.addr);
        let (cc, target, fallthrough) = if backward {
            (invert_cc(cc), fallthrough, target)
        } else {
            (cc, target, fallthrough)
        };
        let taken = self.asm.label();
        let flags = self.flags;
        let values = self.values;
        let loop_released = self.loop_regs.released;
        self.asm.jcc(cc, taken)?;
        self.emit_exit(fallthrough, EXIT_NEXT_PC)?;
        self.asm.bind(taken)?;
        // Both arms start from the same flag and cache state: emitting the first arm only changed
        // our compile-time bookkeeping (it "flushed" the dirty slots on paper), not the values
        // that are physically live here, so the second arm must write them back as well.
        self.flags = flags;
        self.values = values;
        self.loop_regs.released = loop_released;
        self.emit_exit(target, EXIT_NEXT_PC)?;
        self.exit_end();
        Ok(())
    }

    /// Whether the next instruction is `clz rd, rd` at the same width, so a `rbit rd, ..`
    /// emitted now can produce the trailing-zero count directly.
    ///
    /// The `clz` may also be one instruction further on, past a plain ALU instruction that
    /// neither reads nor writes `rd` and cannot fault (glibc's `rbit x1, x1; add x2, x2, #16;
    /// clz x1, x1`): nothing can observe `rd` in between, so producing the count early is
    /// exact.
    fn ctz_pair(&self, rd: Reg, is_64: bool) -> bool {
        let is_clz = |index: usize| {
            self.insts.get(index).is_some_and(|next| {
                matches!(next.op, Op::Count { rd: d, rn: n, op: CountOp::Clz, is_64: w }
                    if d == rd && n == rd && w == is_64)
            })
        };
        let plain = |index: usize| {
            !self.joins_at(index)
                && !self.hops.iter().any(|hop| hop.land == index)
                && self
                    .pending_skip
                    .as_ref()
                    .is_none_or(|skip| skip.skipped + 1 != index)
        };
        if !self.config.template_shapes || rd == XZR || !plain(self.index + 1) {
            return false;
        }
        if is_clz(self.index + 1) {
            return true;
        }
        let gap = self.index + 1;
        self.insts.get(gap).is_some_and(|inst| {
            let (reads, writes) = guest_effects(&inst.op);
            matches!(
                inst.op,
                Op::AddSubImm { .. }
                    | Op::AddSubReg { .. }
                    | Op::LogicalImm { .. }
                    | Op::LogicalReg { .. }
                    | Op::MoveWide { .. }
            ) && (reads | writes) & (1 << rd) == 0
                && plain(gap + 1)
                && is_clz(gap + 1)
        })
    }

    /// Whether the instruction being emitted is a superblock side exit (a conditional branch
    /// that is not the block's last instruction).
    fn is_side(&self) -> bool {
        self.index + 1 < self.insts.len()
    }

    /// A side exit: `jcc` to a cold arm emitted after the block, fall through otherwise.
    fn emit_side_jcc(&mut self, cc: X86Cond, target: u64, fallthrough: u64) -> Result<(), T1Error> {
        // The arm that continues is the next instruction of the list: `pc + 4` in a superblock,
        // either arm in a region trace.
        let next = self.continuation();
        let (cc, side) = if target == next {
            if fallthrough == next {
                return Ok(());
            }
            (invert_cc(cc), fallthrough)
        } else {
            debug_assert_eq!(
                fallthrough, next,
                "one arm of a side exit continues the list"
            );
            (cc, target)
        };
        if let Some(label) = self.free_edge(side) {
            self.inner_loop = true;
            self.asm.jcc(cc, label)?;
            return Ok(());
        }
        let label = self.asm.label();
        self.asm.jcc(cc, label)?;
        self.defer_side_exit(label, side);
        Ok(())
    }

    /// Cut the code from `from` to the end into a cold chunk placed after the block's exits.
    /// The external jumps and chain sites recorded since `jumps`/`sites` are inside it.
    fn defer_cold(&mut self, from: usize, jumps: usize, sites: usize) -> Result<(), T1Error> {
        let mut chunk = ColdChunk {
            code: self.asm.cut(from)?,
            external_jumps: self.external_jumps.split_off(jumps),
            sites: self.sites.split_off(sites),
        };
        for jump in &mut chunk.external_jumps {
            debug_assert!(jump.at >= from);
            jump.at -= from;
        }
        for site in &mut chunk.sites {
            debug_assert!(site.offset >= from);
            site.offset -= from;
        }
        self.cold_chunks.push(chunk);
        Ok(())
    }

    /// Place the cold chunks [Compiler::defer_cold] cut out.
    fn emit_cold_chunks(&mut self) -> Result<(), T1Error> {
        for chunk in core::mem::take(&mut self.cold_chunks) {
            let base = self.asm.paste(chunk.code)?;
            for mut jump in chunk.external_jumps {
                jump.at += base;
                self.external_jumps.push(jump);
            }
            for mut site in chunk.sites {
                site.offset += base;
                self.sites.push(site);
            }
        }
        Ok(())
    }

    /// Whether the conditional branch at `index` jumps over exactly the next instruction and
    /// can do so inside the superblock (`b.hi 1f; sub w0, w0, w4; 1:`), so a loop with such an
    /// `if` in its body can still be one self-looping block.
    ///
    /// The skipped instruction must be [skippable_op]. If it clobbers EFLAGS, the guest flags
    /// must be dead after it, so that both paths agree that nothing describes them at the
    /// landing point.
    fn skip_candidate(&self, index: usize) -> bool {
        if !self.config.superblocks
            || !self.config.template_shapes
            || self.cfg.is_some()
            || self.region_mode
            || index + 2 >= self.insts.len()
        {
            return false;
        }
        let inst = self.insts[index];
        let target = match inst.op {
            Op::CondBranch { cond, target } if !matches!(cond, Cond::Al | Cond::Nv) => target,
            Op::CompareBranch { target, .. } | Op::TestBranch { target, .. } => target,
            _ => return false,
        };
        let skipped = self.insts[index + 1];
        if target != inst.addr.wrapping_add(8)
            || skipped.addr != inst.addr.wrapping_add(4)
            || self.insts[index + 2].addr != target
        {
            return false;
        }
        skippable_op(&skipped.op)
            && !uses_flags(&skipped.op)
            && !sets_flags(&skipped.op)
            && vcache_transparent(&skipped.op)
            && (!clobbers_flags(&skipped.op, true) || !self.live_after[index + 1])
    }

    /// Resolve a pending skip jump (see [PendingSkip]) at the top of instruction `index`.
    fn skip_landing(&mut self, index: usize) -> Result<(), T1Error> {
        let Some(skip) = self.pending_skip.as_ref() else {
            return Ok(());
        };
        if index == skip.skipped {
            let same = self.asm.len() == skip.at
                && self.flags == skip.flags
                && self.values == skip.values
                && self.loop_regs.released == skip.loop_released
                && self.flag_save.is_none()
                && skip.flag_save.is_none()
                && self.vcache.dirty_slots() == skip.vcache.dirty_slots();
            if !same {
                // Leave from the state at the jump, exactly as an ordinary side exit would.
                let skip = self.pending_skip.take().expect("pending skip");
                self.skip_to_side_exit(skip);
            }
            return Ok(());
        }
        debug_assert_eq!(
            index,
            skip.skipped + 1,
            "a skip lands right after one instruction"
        );
        let skip = self.pending_skip.take().expect("pending skip");
        let skipped = self.insts[skip.skipped];
        if self.flag_save.is_some()
            || self.loop_regs.released != skip.loop_released
            || self.vcache.dirty_slots() != skip.vcache.dirty_slots()
        {
            return Err(unsupported(&skipped));
        }
        if self.flags != skip.flags {
            // Only a flag clobber can make the paths differ, and the candidate rule allowed
            // that only where nothing reads the flags again.
            if self.live_after[skip.skipped] {
                return Err(unsupported(&skipped));
            }
            self.flags = Flags::Dead;
        }
        let Some(values) = self.values.join(&skip.values) else {
            return Err(unsupported(&skipped));
        };
        self.values = values;
        self.rdirty |= skip.rdirty;
        self.asm.bind(skip.label)?;
        // Translation-time knowledge of the instructions before the landing point holds on
        // one path only.
        self.run_start = index;
        self.fused_clz = false;
        self.cost.skips += 1;
        Ok(())
    }

    /// Turn a skip jump back into an ordinary side exit from the state recorded at the jump.
    fn skip_to_side_exit(&mut self, skip: PendingSkip) {
        self.cost.side_exits += 1;
        self.side_exits.push(SideExit {
            label: skip.label,
            target: skip.target,
            flags: skip.flags,
            values: skip.values,
            loop_released: skip.loop_released,
            rdirty: skip.rdirty,
            flag_save: None,
            fault: false,
            recovery: None,
            vcache: (self.vres.is_some() || skip.vcache.has_dirty()).then_some(skip.vcache),
            leave: false,
            guard: None,
            replay: None,
            source: self.poll_source,
            poll: false,
        });
    }

    /// Whether the CCMP at `index` and the `B.cond` right after it can be lowered together:
    /// the branch is the only reader of the CCMP's flags (nothing reads them after it, on either
    /// arm), so the pair only has to compute the branch decision, never the NZCV it implies.
    fn ccmp_branch_fusable(&self, index: usize) -> bool {
        if !self.config.template_shapes
            || self.cfg.is_some()
            || self.region_mode
            || index + 1 >= self.insts.len()
            || self.pending_skip.is_some()
            || self.hops.iter().any(|hop| hop.land == index + 1)
        {
            return false;
        }
        let inst = self.insts[index];
        let Op::CondCompare { cond, .. } = inst.op else {
            return false;
        };
        // CCMN leaves carry in add polarity; only the CCMP (sub) form is fused.
        let ccmn = inst.word != 0 && inst.word & 0x4000_0000 == 0;
        let branch = index + 1;
        let Op::CondBranch {
            cond: taken,
            target,
        } = self.insts[branch].op
        else {
            return false;
        };
        if ccmn || x86_cc(cond).is_none() || x86_cc(taken).is_none() {
            return false;
        }
        if branch + 1 == self.insts.len() {
            // The block's final branch: both arms are inline exits, so neither may need flags.
            return !self.live_after[branch];
        }
        // The fall-through must not need the flags. A taken arm that does (a successor such as
        // a `brk` that observes them) rebuilds them in its cold arm, which a branch straight to
        // the loop head (no arm) or a one-instruction skip (no fallback) cannot do.
        !self.live_before(branch + 1)
            && (!self.live_after[branch]
                || (target != self.insts[0].addr && !self.skip_candidate(branch)))
    }

    /// Rebuild the NZCV of a fused CCMP at the top of a taken arm (see [CcmpReplay]): the
    /// comparison again, then the constant picked by the condition the fused code left in `DL`.
    fn emit_ccmp_replay(&mut self, replay: CcmpReplay) -> Result<(), T1Error> {
        let Op::CondCompare {
            rn,
            rm,
            imm,
            nzcv,
            is_imm,
            is_64,
            ..
        } = replay.inst.op
        else {
            return Err(unsupported(&replay.inst));
        };
        let image = flag_image(nzcv, false);
        self.emit_ccmp_compare(false, AluOp::Sub, rn, rm, imm, is_imm, width(is_64))?;
        let packed = ((image & 0xd5) << 8) | ((image >> 11) & 1);
        self.asm.raw(LAHF)?;
        self.asm.setcc(X86Cond::O, HReg::AL)?;
        self.asm.mov_ri(SC1.with_size(Size::D32), packed as i64)?;
        self.asm.test_rr(HReg::DL, HReg::DL)?;
        // DL is the condition (constant when clear) or its inverse (constant when set).
        let pick = if replay.inverted {
            X86Cond::Ne
        } else {
            X86Cond::E
        };
        self.asm
            .cmovcc(pick, SC0.with_size(Size::D32), SC1.with_size(Size::D32))?;
        self.asm.raw(ADD_AL_7F)?;
        self.asm.raw(SAHF)?;
        self.flags = Flags::Eflags(FlagKind::Sub);
        Ok(())
    }

    /// Whether the conditional branch at `index` can jump forward over several instructions
    /// and stay inside the block (a hop), returning the index it lands on.
    ///
    /// The decoder admits such branches into a loop form ([hop_body_ok]); the landing is a join
    /// point where both paths must agree on the compile-time state ([Compiler::hop_landing]),
    /// and a hop whose state cannot be joined falls back to an ordinary side exit there.
    fn hop_candidate(&self, index: usize) -> Option<usize> {
        if !self.config.superblocks
            || !self.config.template_shapes
            || self.cfg.is_some()
            || self.region_mode
        {
            return None;
        }
        let inst = self.insts[index];
        let target = match inst.op {
            Op::CondBranch { cond, target } if !matches!(cond, Cond::Al | Cond::Nv) => target,
            Op::CompareBranch { target, .. } | Op::TestBranch { target, .. } => target,
            _ => return None,
        };
        if target <= inst.addr.wrapping_add(8) {
            return None;
        }
        let entry_pc = self.insts[0].addr;
        // Only a self-loop body (the loop form): a straight superblock keeps its side exits,
        // which are also the edges the region tier's block-entry profile counts.
        if !is_back_edge(&self.insts[self.insts.len() - 1].op, entry_pc) {
            return None;
        }
        let rest = &self.insts[index + 1..];
        if !hop_body_ok(rest, target, entry_pc) {
            return None;
        }
        let land = index + 1 + rest.iter().position(|next| next.addr == target)?;
        // Every instruction jumped over is compiled by its own template; none of them may be a
        // helper or native vector template (which own state the join cannot reconcile).
        let plain = self.insts[index + 1..land].iter().all(|inst| {
            self.native_sve(&inst.op).is_none()
                && self.native_neon(inst).is_none()
                && !self.native_memory(inst)
                && self.helper_kind(inst).is_none()
        });
        plain.then_some(land)
    }

    /// Whether the guest flags are live on entry to instruction `index`.
    fn live_before(&self, index: usize) -> bool {
        let op = self.insts[index].op;
        uses_flags(&op) || (self.live_after[index] && !sets_flags(&op))
    }

    /// Bind the hop jumps that land on instruction `index` (see [Compiler::hop_candidate]).
    ///
    /// The fall-through path (if the previous instruction can fall through) and every landing
    /// hop are joined: the value cache keeps what all paths agree on, the flags must agree or
    /// be dead here, and the loop homes and vector cache must be in the same state. A hop that
    /// cannot be joined leaves through a side exit from its own recorded state instead.
    fn hop_landing(&mut self, index: usize) -> Result<(), T1Error> {
        if !self.hops.iter().any(|hop| hop.land == index) {
            return Ok(());
        }
        let mut landing = Vec::new();
        let mut rest = Vec::new();
        for hop in core::mem::take(&mut self.hops) {
            if hop.land == index {
                landing.push(hop);
            } else {
                rest.push(hop);
            }
        }
        self.hops = rest;
        let mut live = !self.dead_path;
        if live && let Some(save) = self.flag_save {
            self.restore_flag_save(save)?;
        }
        let flags_live = self.live_before(index);
        let mut bound = false;
        for hop in landing {
            if !live {
                // Nothing falls through: the landing starts from the hop's state.
                self.flags = hop.flags;
                self.values = hop.values;
                self.loop_regs.released = hop.loop_released;
                self.rdirty = hop.rdirty;
                self.vcache = hop.vcache;
                self.flag_save = None;
                self.asm.bind(hop.label)?;
                live = true;
                bound = true;
                continue;
            }
            let flags_ok = self.flags == hop.flags || !flags_live;
            let joined = self.values.join(&hop.values);
            if flags_ok
                && let Some(values) = joined
                && self.loop_regs.released == hop.loop_released
                && !self.vcache.has_dirty()
                && !hop.vcache.has_dirty()
            {
                if self.flags != hop.flags {
                    self.flags = Flags::Dead;
                }
                self.values = values;
                // A home that may be dirty on either path may be dirty after the join.
                self.rdirty |= hop.rdirty;
                self.vcache.invalidate();
                self.asm.bind(hop.label)?;
                bound = true;
            } else {
                self.hop_to_side_exit(hop);
            }
        }
        self.dead_path = false;
        if bound {
            // Translation-time knowledge of the instructions before the landing point holds on
            // one path only.
            self.run_start = index;
            self.fused_clz = false;
            self.cost.hops += 1;
        }
        Ok(())
    }

    /// Turn a hop jump back into an ordinary side exit from the state recorded at the jump.
    fn hop_to_side_exit(&mut self, hop: PendingHop) {
        self.cost.side_exits += 1;
        self.side_exits.push(SideExit {
            label: hop.label,
            target: hop.target,
            flags: hop.flags,
            values: hop.values,
            loop_released: hop.loop_released,
            rdirty: hop.rdirty,
            flag_save: None,
            fault: false,
            recovery: None,
            vcache: (self.vres.is_some() || hop.vcache.has_dirty()).then_some(hop.vcache),
            leave: false,
            guard: None,
            replay: hop.replay,
            source: self.poll_source,
            poll: false,
        });
    }

    /// Record the compile-time state a side exit's cold arm starts from.
    fn defer_side_exit(&mut self, label: Label, target: u64) {
        if let Some((index, hop_target, land)) = self.hop_arm
            && index == self.index
            && hop_target == target
            && self.flag_save.is_none()
        {
            self.hop_arm = None;
            self.hops.push(PendingHop {
                label,
                land,
                target,
                flags: self.flags,
                values: self.values,
                loop_released: self.loop_regs.released,
                rdirty: self.rdirty,
                vcache: self.vcache,
                replay: self.ccmp_replay,
            });
            return;
        }
        if let Some((index, skip)) = self.skip_arm
            && index == self.index
            && skip == target
        {
            self.skip_arm = None;
            self.pending_skip = Some(PendingSkip {
                label,
                at: self.asm.len(),
                skipped: index + 1,
                target,
                flags: self.flags,
                values: self.values,
                loop_released: self.loop_regs.released,
                rdirty: self.rdirty,
                flag_save: self.flag_save,
                vcache: self.vcache,
            });
            return;
        }
        self.cost.side_exits += 1;
        self.side_exits.push(SideExit {
            label,
            target,
            flags: self.flags,
            values: self.values,
            loop_released: self.loop_regs.released,
            rdirty: self.rdirty,
            flag_save: None,
            fault: false,
            recovery: None,
            // A region keeps its resident registers across the branch; a superblock keeps
            // whatever the cache holds, and the arm writes the dirty ones back.
            vcache: (self.vres.is_some() || self.vcache.has_dirty()).then_some(self.vcache),
            leave: false,
            guard: None,
            replay: self.ccmp_replay,
            source: self.poll_source,
            poll: false,
        });
    }

    /// A cold arm that hands the instruction at `pc` to T0 (through the helper-fault return),
    /// for a case the template does not implement inline, such as a misaligned exclusive.
    fn defer_fault_exit(&mut self, label: Label, pc: u64) {
        self.side_exits.push(SideExit {
            label,
            target: pc,
            flags: self.flags,
            values: self.values,
            loop_released: self.loop_regs.released,
            rdirty: self.rdirty,
            flag_save: self.flag_save,
            fault: true,
            recovery: None,
            vcache: self.vres.map(|_| self.vcache),
            leave: false,
            guard: None,
            replay: None,
            source: self.poll_source,
            poll: false,
        });
    }

    /// Emit the cold arm of every side exit: an ordinary exit from the state at its branch.
    fn emit_side_exits(&mut self) -> Result<(), T1Error> {
        for (from, to) in core::mem::take(&mut self.poll_redirects) {
            self.asm.bind(from)?;
            self.asm.jmp(to)?;
        }
        let exits = core::mem::take(&mut self.side_exits);
        // The cold arms start from snapshots taken at their branches; the unpack record
        // describes the end of the block.
        self.flag_sync = None;
        for exit in exits {
            self.asm.bind(exit.label)?;
            self.flags = exit.flags;
            self.values = exit.values;
            self.loop_regs.released = exit.loop_released;
            self.rdirty = exit.rdirty;
            self.flag_save = None;
            match exit.vcache {
                Some(vcache) => self.vcache = vcache,
                // Outside a region an arm without a snapshot has nothing to write back (a
                // recovery arm carries its own state): do not inherit the previous arm's.
                None if self.vres.is_none() && self.cfg.is_none() => {
                    self.vcache = crate::neon::VCache::disabled();
                }
                None => {}
            }
            self.leave_only = exit.leave;
            self.poll_source = exit.source;
            if let Some(save) = exit.flag_save {
                self.restore_flag_save(save)?;
            }
            if exit.poll {
                self.emit_poll_exit(exit.target)?;
                continue;
            }
            if let Some(replay) = exit.replay {
                self.emit_ccmp_replay(replay)?;
            }
            if let Some(miss) = exit.guard {
                // The prediction failed: leave through the instruction's own indirect exit.
                self.flush_resident_vregs()?;
                match miss {
                    GuardMiss::Target => self.emit_exit_reg(DISPATCH_TARGET, EXIT_NEXT_PC)?,
                    GuardMiss::PairedRet => self.emit_paired_ret()?,
                }
                continue;
            }
            if let Some(Recovery {
                vcache,
                undo,
                vzero,
            }) = exit.recovery
            {
                // A host fault resumed here ([T1::fault_resume] already recorded the helper
                // fault and the guest PC in the call frame): the access did not happen, so put
                // back the base register the instruction had already advanced, write back the
                // vector registers cached at the access, and leave with every guest register
                // and the flags architectural.
                if let Some((reg, disp)) = undo {
                    self.asm
                        .lea(reg, &Mem::base_disp(reg, disp.wrapping_neg()))?;
                }
                let mut vcache = vcache;
                vcache.flush(&mut self.asm)?;
                if vzero {
                    // An SVE fast path may have left the upper ymm halves dirty.
                    self.asm.vzeroupper()?;
                }
                self.emit_recovery_exit()?;
                continue;
            }
            if exit.fault {
                // Hand any borrowed registers (the frame pointer among them) back first: the
                // fault fields live in the call frame.
                self.flush_values()?;
                load_frame(&mut self.asm, SC1)?;
                self.asm.mov_mi(
                    &frame_mem(SC1, crate::call::HELPER_FAULT_OFF),
                    crate::helper::FAULT_NO_CONTEXT as i64,
                    Size::Q64,
                )?;
                self.asm.mov_ri(SC0, exit.target as i64)?;
                self.asm
                    .mov_mr(&frame_mem(SC1, crate::call::HELPER_FAULT_PC_OFF), SC0)?;
                self.emit_machine_turn_exit(exit.target)?;
            } else {
                self.emit_exit(exit.target, EXIT_NEXT_PC)?;
            }
        }
        self.leave_only = false;
        // An arm emitted above (a guarded return's miss path) may have added poll redirects.
        for (from, to) in core::mem::take(&mut self.poll_redirects) {
            self.asm.bind(from)?;
            self.asm.jmp(to)?;
        }
        Ok(())
    }

    /// A two-way exit that branches on RCX being zero without touching EFLAGS.
    ///
    /// Layout: jrcxz over a 5-byte jmp, so the zero arm is the fallthrough of the short jump
    /// and the other arm follows it. Both arms are ordinary exits, so they still materialise
    /// NZCV when their successor needs it.
    fn emit_rcx_zero_exit(&mut self, zero: u64, nonzero: u64) -> Result<(), T1Error> {
        if self.is_side() && (zero == self.continuation() || nonzero == self.continuation()) {
            let fallthrough = self.continuation();
            if zero == nonzero {
                return Ok(());
            }
            let label = self.asm.label();
            if nonzero == fallthrough {
                // Leave when RCX is zero: jrcxz over a short jmp that skips the side jump.
                self.asm.raw(&[0xE3, 0x02, 0xEB, 0x05])?;
                self.asm.jmp(label)?;
                self.defer_side_exit(label, zero);
            } else {
                // Leave when RCX is nonzero: jrcxz over the side jump.
                self.asm.raw(JRCXZ_OVER_JMP)?;
                self.asm.jmp(label)?;
                self.defer_side_exit(label, nonzero);
            }
            return Ok(());
        }
        self.exit_begin();
        let other = self.asm.label();
        let flags = self.flags;
        let values = self.values;
        let loop_released = self.loop_regs.released;
        self.asm.raw(JRCXZ_OVER_JMP)?;
        self.asm.jmp(other)?;
        self.emit_exit(zero, EXIT_NEXT_PC)?;
        self.flags = flags;
        self.values = values;
        self.loop_regs.released = loop_released;
        self.asm.bind(other)?;
        self.emit_exit(nonzero, EXIT_NEXT_PC)?;
        self.exit_end();
        Ok(())
    }

    /// CBZ/CBNZ/TBZ/TBNZ while guest flags are live in EFLAGS.
    ///
    /// The ordinary templates use cmp/test, which clobber EFLAGS; while flags are live that
    /// forced a park (a full NZCV materialisation) and a restore in every successor. These
    /// forms leave EFLAGS untouched: CBZ/CBNZ test RCX with jrcxz, and TBZ/TBNZ extract the bit
    /// between a balanced stack flag save and then use the same jrcxz.
    fn emit_flag_free_branch(&mut self, inst: &Inst) -> Result<(), T1Error> {
        let fallthrough = inst.addr.wrapping_add(4);
        match inst.op {
            Op::CompareBranch {
                rt,
                target,
                nonzero,
                is_64,
            } => {
                // A 32-bit load into ECX zero-extends, so RCX == 0 iff the guest value is zero.
                self.load_zr(SC1, rt, width(is_64))?;
                if nonzero {
                    self.emit_rcx_zero_exit(fallthrough, target)
                } else {
                    self.emit_rcx_zero_exit(target, fallthrough)
                }
            }
            Op::TestBranch {
                rt,
                bit,
                target,
                nonzero,
            } => {
                self.push_flags()?;
                self.load_zr(SC1, rt, Size::Q64)?;
                self.asm
                    .shift_r(ShiftOp::Shr, SC1, ShiftCount::Imm(bit & 63))?;
                self.asm.and_ri(HReg::ECX, 1)?;
                self.pop_flags()?;
                if nonzero {
                    self.emit_rcx_zero_exit(fallthrough, target)
                } else {
                    self.emit_rcx_zero_exit(target, fallthrough)
                }
            }
            _ => Err(unsupported(inst)),
        }
    }

    /// Emit the epilogue if any exit referenced it.
    fn emit_epilogue(&mut self) -> Result<(), T1Error> {
        if self.shared_home.is_some() && self.masks == all_homes(self.config) {
            // Every exit jumped to the out-of-line epilogue; there is nothing to place here.
            return Ok(());
        }
        let Some(label) = self.epilogue else {
            return Ok(());
        };
        self.asm.bind(label)?;
        if let Some(sequences) = self.home_sequences
            && self.masks == all_homes(self.config)
        {
            self.asm.raw(&sequences.epilogue)?;
            return Ok(());
        }
        // The dispatcher only sees CpuState: spill every guest home, then give the host
        // registers back to the Rust caller.
        self.emit_home_epilogue()?;
        if pairing_frames(self.config) {
            // Discard every host call frame still pending at this exit: the dispatcher continues
            // from CpuState alone, so the host stack must be exactly as it was on entry.
            emit_drop_call_frames(&mut self.asm)?;
        }
        self.emit_home_restore()?;
        self.asm.ret()?;
        Ok(())
    }
    // --------------------------------------------------------------- body

    /// Restore the guest flags saved by [`Compiler::flag_save`].
    /// Save the guest flags on the host stack without `pushfq`: SF/ZF/CF in AH via `lahf`, OF
    /// in AL via `seto`, then `push rax`. Clobbers RAX (scratch between templates).
    fn push_flags(&mut self) -> Result<(), T1Error> {
        self.asm.raw(LAHF)?;
        self.asm.setcc(X86Cond::O, HReg::AL)?;
        self.asm.push_r(HReg::RAX)?;
        Ok(())
    }

    /// Restore flags saved by [Compiler::push_flags] without `popfq` (microcoded, tens of
    /// cycles): `pop rax`, OF from AL with `add al, 0x7f`, then SF/ZF/CF from AH with `sahf`.
    fn pop_flags(&mut self) -> Result<(), T1Error> {
        self.asm.pop_r(HReg::RAX)?;
        self.asm.raw(ADD_AL_7F)?;
        self.asm.raw(SAHF)?;
        Ok(())
    }

    fn restore_flag_save(&mut self, save: FlagSave) -> Result<(), T1Error> {
        self.flag_save = None;
        match save {
            FlagSave::Stack(kind) => {
                self.pop_flags()?;
                self.flags = Flags::Eflags(kind);
            }
            FlagSave::Lahf(kind) => {
                self.asm.mov_rr(HReg::RAX, HReg::R10)?;
                self.asm.raw(SAHF)?;
                self.flags = Flags::Eflags(kind);
            }
            FlagSave::Reg(kind) => {
                self.asm.mov_rr(HReg::RAX, HReg::R10)?;
                self.asm.raw(ADD_AL_7F)?;
                self.asm.raw(SAHF)?;
                self.flags = Flags::Eflags(kind);
            }
            FlagSave::Remat(remat) => {
                self.emit_remat(remat)?;
                self.flags = Flags::Eflags(remat.kind());
            }
        }
        Ok(())
    }

    /// Re-execute a [Remat] producer: EFLAGS hold the guest flags again afterwards.
    fn emit_remat(&mut self, remat: Remat) -> Result<(), T1Error> {
        match remat {
            Remat::Test { reg, is_64 } => {
                let size = width(is_64);
                match self.read_reg(reg, Use::Plain)? {
                    Some(host) => self
                        .asm
                        .test_rr(host.with_size(size), host.with_size(size))?,
                    None => self.asm.test_mi(&self.state_mem(reg), -1, size)?,
                }
            }
            Remat::TestImm { rn, imm, is_64 } => {
                let size = width(is_64);
                match self.read_reg(rn, Use::Plain)? {
                    Some(host) => self.asm.test_ri(host.with_size(size), i64::from(imm))?,
                    None => self
                        .asm
                        .test_mi(&self.state_mem(rn), i64::from(imm), size)?,
                }
            }
            Remat::TestReg { rn, rm, is_64 } => {
                let size = width(is_64);
                let src = match self.read_reg(rm, Use::Plain)? {
                    Some(host) => host,
                    None => {
                        self.asm.mov_rm(SC1, &self.state_mem(rm))?;
                        SC1
                    }
                };
                match self.read_reg(rn, Use::Plain)? {
                    Some(host) => self
                        .asm
                        .test_rr(host.with_size(size), src.with_size(size))?,
                    None => {
                        self.asm.mov_rm(SC0, &self.state_mem(rn))?;
                        self.asm.test_rr(SC0.with_size(size), src.with_size(size))?;
                    }
                }
            }
            Remat::CmpImm { rn, imm, is_64 } => {
                let size = width(is_64);
                match self.read_reg(rn, Use::Plain)? {
                    Some(host) => {
                        self.asm
                            .alu_ri(AluOp::Cmp, host.with_size(size), i64::from(imm))?
                    }
                    None => {
                        self.asm
                            .alu_mi(AluOp::Cmp, &self.state_mem(rn), i64::from(imm), size)?
                    }
                }
            }
            Remat::CmpReg { rn, rm, is_64 } => {
                let size = width(is_64);
                let src = match self.read_reg(rm, Use::Plain)? {
                    Some(host) => host,
                    None => {
                        self.asm.mov_rm(SC1, &self.state_mem(rm))?;
                        SC1
                    }
                };
                match self.read_reg(rn, Use::Plain)? {
                    Some(host) => {
                        self.asm
                            .alu_rr(AluOp::Cmp, host.with_size(size), src.with_size(size))?
                    }
                    None => {
                        self.asm
                            .alu_mr(AluOp::Cmp, &self.state_mem(rn), src.with_size(size))?
                    }
                }
            }
        }
        Ok(())
    }

    /// The producer of the flags in EFLAGS, when the save about to protect them across
    /// instruction `self.index` can be a re-execution instead: the last guest flag setter is in
    /// the same straight-line run, [Remat::of] accepts it, and nothing from it up to and
    /// including the current instruction writes its sources.
    fn remat_candidate(&self) -> Option<Remat> {
        if !self.config.template_shapes || !self.config.remat_flag_saves {
            return None;
        }
        let mut written = guest_effects(&self.insts[self.index].op).1;
        let mut j = self.index;
        loop {
            if j <= self.run_start || self.joins_at(j) {
                // A label or a landing: another path may join here with other flags.
                return None;
            }
            j -= 1;
            let op = &self.insts[j].op;
            if sets_flags(op) {
                let remat = Remat::of(op)?;
                return (remat.sources() & written == 0).then_some(remat);
            }
            if is_terminator(op)
                || is_control_flow(op)
                || matches!(op, Op::CondBranch { .. } | Op::Branch { .. })
            {
                return None;
            }
            written |= guest_effects(op).1;
        }
    }

    /// Whether `r10` is free to hold a flag save: no static or loop home lives there. (The
    /// value cache gives it up on demand.)
    fn r10_free(&self) -> bool {
        !self.loop_uses(HReg::R10)
            && !self
                .homes
                .iter()
                .any(|(_, host)| host.num() == HReg::R10.num())
            && self
                .sp_home
                .is_none_or(|host| host.num() != HReg::R10.num())
    }

    /// Whether a later instruction of this block reads the flags that are live now, before
    /// anything redefines them or forces a coalesced save to be restored anyway.
    fn flag_reader_ahead(&self) -> bool {
        for inst in self.insts.iter().skip(self.index + 1) {
            if uses_flags(&inst.op) {
                return true;
            }
            if sets_flags(&inst.op) || !loop_safe(&inst.op) || is_control_flow(&inst.op) {
                return false;
            }
        }
        false
    }

    /// The bits of `CpuState::nzcv` that still equal the flags in EFLAGS: a reader unpacked
    /// the parked tuple and nothing has redefined the guest flags since, so an exit (or a
    /// park) that needs a subset of them has nothing to write.
    fn nzcv_synced(&self) -> Option<FlagMask> {
        let (mask, from) = self.flag_sync?;
        if self.cfg.is_some() || !matches!(self.flags, Flags::Eflags(FlagKind::Sub)) {
            return None;
        }
        let last = self.index.min(self.insts.len() - 1);
        self.insts[from..=last]
            .iter()
            .all(|inst| !sets_flags(&inst.op) && (loop_safe(&inst.op) || is_terminator(&inst.op)))
            .then_some(mask)
    }

    /// Whether this block can use the `lahf` save instead of `pushfq`/`popfq`.
    ///
    /// It requires that the block's only flag read is its terminating `B.cond`, that the two
    /// exits do not need the flags (no pack, so V is unobserved), and that the condition does
    /// not use V (because `sahf` does not restore OF). The value cache borrows `r10`, so it must
    /// be off; the compiler's templates never touch `r10` otherwise.
    fn lahf_flag_save_ok(&self) -> bool {
        if !self.config.lahf_flag_saves || self.loop_uses(HReg::R10) {
            return false;
        }
        // The save parks EFLAGS in r10 across the run. A register map that gives r10 to a
        // guest home (or to SP) would lose that value at the first save, so the exact stack
        // pair is used instead. The default map does not take r10.
        if self
            .homes
            .iter()
            .any(|(_, host)| host.num() == HReg::R10.num())
            || self
                .sp_home
                .is_some_and(|host| host.num() == HReg::R10.num())
        {
            return false;
        }
        let last = self.insts.len() - 1;
        let Op::CondBranch { cond, target } = self.insts[last].op else {
            return false;
        };
        if matches!(cond, Cond::Al | Cond::Nv) || cond_uses_overflow(cond) {
            return false;
        }
        if self.insts[..last]
            .iter()
            .any(|inst| uses_flags(&inst.op) || is_terminator(&inst.op))
        {
            return false;
        }
        let fallthrough = self.insts[last].addr.wrapping_add(4);
        self.successor_reads(target).is_never() && self.successor_reads(fallthrough).is_never()
    }

    /// Emit every instruction, keeping guest flags alive across flag-clobbering host code.
    /// Emit every instruction, keeping guest flags alive across flag-clobbering host code.
    /// The guest vector registers a self-loop block keeps resident in the vector cache across
    /// iterations, when it qualifies.
    ///
    /// The block must be chainable and end in a `B.cond` back to its own first instruction,
    /// enter with dead flags (so the back edge can skip nothing but the preload), contain only
    /// cache-aware vector instructions and cache-transparent scalar ones before the branch,
    /// define the flags inside the block (so the branch decides from EFLAGS, not the parked
    /// tuple), and keep the most referenced vector registers resident (all of them when they
    /// fit in the cache slots).
    fn loop_resident_vregs(&self, entry_pc: u64) -> Option<(Vec<Reg>, bool)> {
        // Unchained (a multi-threaded guest): every block must come back to the dispatcher,
        // which is the scheduling point, so the back edge may not stay inside the block.
        if !self.vcache.enabled()
            || !self.chainable()
            || (self.config.bounded_chains() && !self.counted_loop())
            || (self.config.bounded_chains() && !self.successor_reads(entry_pc).is_never())
            || self.loop_regs.head.is_some()
            || self.live_in()
            || self.region_mode
        {
            return None;
        }
        let (last, body) = self.insts.split_last()?;
        match last.op {
            Op::CondBranch { target, .. } => {
                // The back edge must decide from EFLAGS: an FCMP leaves the tuple parked
                // instead.
                if target != entry_pc
                    || !body.iter().any(|inst| sets_flags(&inst.op))
                    || body.iter().any(|inst| {
                        matches!(inst.op, Op::FpCompare { .. } | Op::Simd { .. })
                            && sets_flags(&inst.op)
                    })
                {
                    return None;
                }
            }
            // CBZ/CBNZ/TBZ/TBNZ decide from a register. With no flag producer in the block
            // the flags are never in EFLAGS, so the branch is the plain test-and-jump.
            Op::CompareBranch { target, .. } | Op::TestBranch { target, .. } => {
                if target != entry_pc || body.iter().any(|inst| sets_flags(&inst.op)) {
                    return None;
                }
            }
            _ => return None,
        }
        // Each register with its reference count, in first-use order.
        let mut regs: Vec<(Reg, u32)> = Vec::new();
        let add =
            |reg: Reg, regs: &mut Vec<(Reg, u32)>| match regs.iter_mut().find(|(r, _)| *r == reg) {
                Some((_, count)) => *count += 1,
                None => regs.push((reg, 1)),
            };
        for inst in body {
            if let Some(native) = self.native_neon(inst) {
                let (list, len) = native.vregs();
                for &reg in &list[..len] {
                    add(reg, &mut regs);
                }
                continue;
            }
            match inst.op {
                Op::LoadStore {
                    vector: true, rt, ..
                } if !self.config.system_mem || self.native_memory(inst) => add(rt, &mut regs),
                Op::LoadStorePair {
                    vector: true,
                    rt,
                    rt2,
                    size: 4 | 8 | 16,
                    ..
                } if !self.config.system_mem || self.native_memory(inst) => {
                    add(rt, &mut regs);
                    add(rt2, &mut regs);
                }
                Op::LoadStore { vector: true, .. } | Op::LoadStorePair { vector: true, .. } => {
                    return None;
                }
                // A side exit keeps the cache; its cold arm writes the registers back.
                Op::CondBranch { .. } | Op::CompareBranch { .. } | Op::TestBranch { .. } => {}
                op if vcache_transparent(&op)
                    && (self.helper_kind(inst).is_none() || self.native_memory(inst)) => {}
                _ => return None,
            }
        }
        if regs.is_empty() {
            return None;
        }
        // More registers than slots: keep the most referenced ones resident (the sort is
        // stable, so ties keep first-use order) and leave the rest in memory.
        regs.sort_by(|a, b| b.1.cmp(&a.1));
        let pinned = regs.len() > self.vcache.capacity();
        regs.truncate(self.vcache.capacity());
        Some((regs.into_iter().map(|(reg, _)| reg).collect(), pinned))
    }

    fn emit_body(&mut self) -> Result<(), T1Error> {
        let lahf_save = self.lahf_flag_save_ok();
        let entry_pc = self.insts[0].addr;
        if self.region_mode || self.cfg.is_some() {
            // A region has labels the cache state would have to agree at, and its plan owns
            // the host registers.
            self.values = ValueCache::new(false, &self.config.register_map);
        } else {
            // r10 belongs to the `lahf` flag save or to a loop home when the block has one.
            if lahf_save || self.loop_uses(HReg::R10) {
                self.values.drop_host(HReg::R10);
            }
            for i in 0..self.loop_regs.promoted.len() {
                let host = self.loop_regs.promoted[i].1;
                self.values.drop_host(host);
            }
            if let Some(host) = self.loop_regs.counter {
                self.values.drop_host(host);
            }
            if let Some(host) = self.loop_regs.tlb {
                self.values.drop_host(host);
            }
            if let Some(host) = self.loop_regs.tlb_ctx {
                self.values.drop_host(host);
            }
        }
        if let Some((regs, pinned)) = self.loop_resident_vregs(entry_pc) {
            // Preload once per entry into the loop; the back edge jumps past the loads with
            // every register still resident (and conservatively dirty).
            for reg in regs {
                self.vcache.src(&mut self.asm, reg)?;
            }
            if pinned {
                self.vcache.pin();
            }
            let written = self.lazy_vreg_writes();
            self.vcache.mark_all_dirty(written);
            let head = self.asm.label();
            self.asm.bind(head)?;
            self.emit_head_poll(entry_pc)?;
            self.loop_head = Some((head, entry_pc, self.vcache));
            self.cost.neon_loop_resident += 1;
        }
        for index in 0..self.insts.len() {
            let inst = self.insts[index];
            self.index = index;
            self.poll_source = inst.addr;
            if index == 0
                && let Some(thunk) = self.thunk
            {
                self.emit_thunk(thunk, inst.addr)?;
            }
            if let Some(cfg) = self.cfg.as_ref() {
                // A call writes its link before any of its exits is taken.
                let link = matches!(inst.op, Op::BranchLink { .. } | Op::BranchLinkReg { .. });
                self.rdirty = cfg.dirty_at[index] | if link { 1 << LR } else { 0 };
            }
            self.fault_undo = None;
            self.hop_landing(index)?;
            self.dead_path = false;
            self.skip_landing(index)?;
            self.skip_arm = self
                .skip_candidate(index)
                .then(|| (index, inst.addr.wrapping_add(8)));
            self.hop_arm = if self.skip_arm.is_none() {
                self.hop_candidate(index).map(|land| {
                    let target = match inst.op {
                        Op::CondBranch { target, .. }
                        | Op::CompareBranch { target, .. }
                        | Op::TestBranch { target, .. } => target,
                        _ => unreachable!("a hop starts at a conditional branch"),
                    };
                    (index, target, land)
                })
            } else {
                None
            };
            // An unconditional branch inside the block (the end of an `if` arm) does not fall
            // through to the next instruction.
            let ends_arm = self.cfg.is_none()
                && index + 1 < self.insts.len()
                && matches!(inst.op, Op::Branch { target } if target != self.insts[index + 1].addr);
            if index != 0
                && let Some(block) = self.cfg.as_ref().and_then(|cfg| cfg.block_at(index))
            {
                self.leave_region_block(index - 1)?;
                self.enter_region_block(block)?;
            }
            let live_after = self.live_after[index];
            // A helper call is opaque host code: it observes and rewrites the architectural
            // state, so it takes its own path through the flag machinery below.
            let native = self.native_sve(&inst.op);
            let native_neon = if native.is_none() {
                self.native_neon(&inst)
            } else {
                None
            };
            let native_memory =
                native.is_none() && native_neon.is_none() && self.native_memory(&inst);
            // Anything that is not a cache-aware template sees `CpuState::v` (or may leave the
            // block, or clobber the host vector registers): write the cached registers back
            // and forget them first.
            // A region with resident vector registers keeps them across its branches: the
            // arms that leave write them back.
            let loop_branch = (self.loop_head.is_some() && index + 1 == self.insts.len())
                || (self.vres.is_some()
                    && (matches!(
                        inst.op,
                        Op::Branch { .. }
                            | Op::CondBranch { .. }
                            | Op::CompareBranch { .. }
                            | Op::TestBranch { .. }
                    ) || self.region_keeps_vregs(index)));
            // A superblock side exit: the fall-through keeps the cache, the cold arm writes the
            // dirty registers back from the state at the branch.
            let side_branch = self.cfg.is_none()
                && index + 1 < self.insts.len()
                && matches!(
                    inst.op,
                    Op::CondBranch { .. } | Op::CompareBranch { .. } | Op::TestBranch { .. }
                );
            let helper = if native.is_some() || native_neon.is_some() || native_memory {
                None
            } else {
                self.helper_kind(&inst)
            };
            if self.vcache.enabled()
                && native_neon.is_none()
                && (!vcache_transparent(&inst.op) || helper.is_some())
                && !loop_branch
                && !side_branch
            {
                self.vcache.flush(&mut self.asm)?;
                self.vcache.invalidate();
            }
            // A MOVK folded into the constant before it emits nothing.
            let folded_movk = index < self.movk_fold_end
                && matches!(
                    inst.op,
                    Op::MoveWide {
                        op: MoveWideOp::MovK,
                        ..
                    }
                );
            let clobbers = !folded_movk && clobbers_flags(&inst.op, self.config.template_shapes);
            let span_start = self.asm.len();
            if self.config.lazy_release && !self.config.store_release_xchg {
                self.emit_lazy_release(&inst)?;
            }
            self.begin_value_inst(
                native.is_none() && native_neon.is_none() && !native_memory && helper.is_none(),
            );
            // A run of flag-clobbering instructions between a producer and its reader pays one
            // `pushfq`/`popfq` pair, not one per instruction. The save is restored before the
            // first instruction that reads or redefines the flags, and before any terminator so
            // the exit packing sees the architectural value.
            // A re-executable save is only good while its producer's sources are unchanged.
            if let Some(save @ FlagSave::Remat(remat)) = self.flag_save
                && guest_effects(&inst.op).1 & remat.sources() != 0
            {
                self.restore_flag_save(save)?;
            }
            if let Some(save) = self.flag_save
                && (helper.is_some()
                    || native.is_some()
                    || native_neon.is_some()
                    || native_memory
                    || uses_flags(&inst.op)
                    || sets_flags(&inst.op)
                    || is_terminator(&inst.op)
                    || is_control_flow(&inst.op))
            {
                self.restore_flag_save(save)?;
            }
            if (native.is_some() || helper.is_some())
                && let Some(fast) = self.fast_sve(&inst.op)
            {
                self.emit_sve_fast(fast, native, &inst)?;
                if self.record_spans {
                    let (reads, writes) = guest_effects(&inst.op);
                    self.spans.push(InstSpan {
                        guest_pc: inst.addr,
                        op: op_name(&inst.op),
                        start: span_start as u32,
                        end: self.asm.len() as u32,
                        reads,
                        writes,
                    });
                }
                continue;
            }
            if helper.is_some() && self.emit_inline_helper_op(&inst)? {
                if self.record_spans {
                    let (reads, writes) = guest_effects(&inst.op);
                    self.spans.push(InstSpan {
                        guest_pc: inst.addr,
                        op: op_name(&inst.op),
                        start: span_start as u32,
                        end: self.asm.len() as u32,
                        reads,
                        writes,
                    });
                }
                continue;
            }
            if let Some(native) = native {
                self.emit_native_sve(native, &inst)?;
                if self.record_spans {
                    let (reads, writes) = guest_effects(&inst.op);
                    self.spans.push(InstSpan {
                        guest_pc: inst.addr,
                        op: op_name(&inst.op),
                        start: span_start as u32,
                        end: self.asm.len() as u32,
                        reads,
                        writes,
                    });
                }
                continue;
            }
            if let Some(native) = native_neon {
                // A NEON template parks flags that are in EFLAGS because it clobbers them.
                // Flags nothing reads again (and that this template does not read) need no
                // pack at all.
                if !live_after
                    && !uses_flags(&inst.op)
                    && self.flag_save.is_none()
                    && matches!(self.flags, Flags::Eflags(_))
                    && self.strict()
                {
                    self.flags = Flags::Dead;
                }
                self.emit_native_neon(native, &inst)?;
                if self.record_spans {
                    let (reads, writes) = guest_effects(&inst.op);
                    self.spans.push(InstSpan {
                        guest_pc: inst.addr,
                        op: op_name(&inst.op),
                        start: span_start as u32,
                        end: self.asm.len() as u32,
                        reads,
                        writes,
                    });
                }
                continue;
            }
            if native_memory {
                self.emit_native_memory(&inst)?;
                if self.record_spans {
                    let (reads, writes) = guest_effects(&inst.op);
                    self.spans.push(InstSpan {
                        guest_pc: inst.addr,
                        op: op_name(&inst.op),
                        start: span_start as u32,
                        end: self.asm.len() as u32,
                        reads,
                        writes,
                    });
                }
                continue;
            }
            if helper.is_some() {
                self.emit_helper_call(&inst)?;
                if self.record_spans {
                    let (reads, writes) = guest_effects(&inst.op);
                    self.spans.push(InstSpan {
                        guest_pc: inst.addr,
                        op: op_name(&inst.op),
                        start: span_start as u32,
                        end: self.asm.len() as u32,
                        reads,
                        writes,
                    });
                }
                continue;
            }
            self.ccmp_fuse = self.ccmp_branch_fusable(index);
            if self.fused_branch == Some(index) {
                self.fused_branch = None;
                let Op::CondBranch { target, .. } = inst.op else {
                    return Err(unsupported(&inst));
                };
                let ccmp = self.insts[index - 1];
                if self.live_after[index]
                    && let Op::CondCompare { nzcv, .. } = ccmp.op
                    && let Op::CondBranch { cond: taken, .. } = inst.op
                {
                    // The taken arm's successor reads the flags.
                    self.ccmp_replay = Some(CcmpReplay {
                        inst: ccmp,
                        inverted: cond_holds(taken, nzcv),
                    });
                }
                let emitted = self.emit_cond_exit(X86Cond::Ne, target, inst.addr.wrapping_add(4));
                self.ccmp_replay = None;
                emitted?;
                self.flags = Flags::Dead;
            } else if uses_flags(&inst.op) {
                if self.try_direct_condition_exit(&inst)? {
                    // The exits were emitted from the stored tuple; `flags` is still Parked and
                    // the architectural NZCV is exactly what the block was entered with.
                } else {
                    self.require_flags()?;
                    self.normalize_for_cond(cond_of(&inst.op))?;
                    if sets_flags(&inst.op) {
                        // CCMP reads the condition but redefines the flags; wrapping it would
                        // restore the old flags over the ones it just produced.
                        self.emit_inst(&inst)?;
                        self.flags = Flags::Eflags(flag_kind(&inst));
                        if self.ccmp_fuse {
                            // EFLAGS hold the following branch's decision, not guest flags.
                            self.cost.ccmp_fused += 1;
                            self.flags = Flags::Dead;
                            self.fused_branch = Some(index + 1);
                        }
                    } else if live_after && clobbers {
                        self.push_flags()?;
                        self.emit_inst(&inst)?;
                        self.pop_flags()?;
                    } else {
                        self.emit_inst(&inst)?;
                        if clobbers {
                            self.flags = Flags::Dead;
                        }
                    }
                }
            } else if sets_flags(&inst.op) {
                self.emit_inst(&inst)?;
                self.flags = Flags::Eflags(flag_kind(&inst));
            } else if clobbers
                && live_after
                && (matches!(self.flags, Flags::Eflags(_)) || self.flag_save.is_some())
            {
                // Live flags that are parked in CpuState (or dead) need no protection; only a
                // value held in EFLAGS does.
                // A pushfq/popfq pair cannot be balanced across a path that leaves the block,
                // so anything that forks or terminates parks the flags instead.
                if is_control_flow(&inst.op) {
                    if matches!(self.flags, Flags::Eflags(_)) {
                        // Carry the flags through the test instead of parking them: the
                        // successors then neither have to restore nor re-materialise them.
                        self.emit_flag_free_branch(&inst)?;
                    } else {
                        // Flags are already parked, so a clobbering test is free.
                        self.emit_inst(&inst)?;
                    }
                } else if is_terminator(&inst.op) {
                    self.park()?;
                    self.emit_inst(&inst)?;
                } else if self.flag_save.is_none() && !matches!(self.flags, Flags::Eflags(_)) {
                    // The live flags are parked in `CpuState::nzcv` (after a helper call or a
                    // native NEON/SVE template, for a superblock side exit further on): EFLAGS
                    // hold nothing to protect.
                    self.emit_inst(&inst)?;
                } else if self.flag_save.is_none()
                    && self.config.template_shapes
                    && flag_free_form(&inst.op)
                    && (!matches!(
                        inst.op,
                        Op::AddSubReg { op, .. } | Op::AddSubExtended { op, .. } if op.is_sub()
                    ) || self.flag_reader_ahead())
                {
                    // A non-flag-setting add/sub has an exact `lea` form, which keeps the guest
                    // flags in EFLAGS without a save (`popfq` is microcoded and slow).
                    self.flag_free = true;
                    let emitted = self.emit_inst(&inst);
                    self.flag_free = false;
                    emitted?;
                } else if self.config.coalesce_flag_saves {
                    if self.flag_save.is_none() {
                        let Flags::Eflags(kind) = self.flags else {
                            return Err(unsupported(&inst));
                        };
                        let reader = lahf_save || self.flag_reader_ahead();
                        if let Some(remat) = self.remat_candidate().filter(|_| reader) {
                            // Re-executing the producer at the reader costs one instruction.
                            self.flag_save = Some(FlagSave::Remat(remat));
                            self.cost.flag_saves_remat += 1;
                        } else if lahf_save {
                            self.asm.raw(LAHF)?;
                            self.asm.mov_rr(HReg::R10, HReg::RAX)?;
                            self.flag_save = Some(FlagSave::Lahf(kind));
                            self.cost.flag_saves_lahf += 1;
                        } else if reader {
                            // A later instruction of the block reads these flags: keep them in
                            // a register (or on the host stack when r10 is taken) so the
                            // reader does not wait for a store-forwarded load.
                            if self.r10_free() {
                                self.values.drop_host(HReg::R10);
                                self.asm.raw(LAHF)?;
                                self.asm.setcc(X86Cond::O, HReg::AL)?;
                                self.asm.mov_rr(HReg::R10, HReg::RAX)?;
                                self.flag_save = Some(FlagSave::Reg(kind));
                            } else {
                                self.push_flags()?;
                                self.flag_save = Some(FlagSave::Stack(kind));
                            }
                            self.cost.flag_saves_stack += 1;
                        } else {
                            // Park the flags in `CpuState::nzcv` instead of on the host stack:
                            // the pack costs what the push does, a later reader restores them
                            // for what the pop costs, and an exit whose successor reads them
                            // finds the tuple already written instead of popping and packing.
                            self.park()?;
                            self.cost.flag_saves_stack += 1;
                        }
                    }
                    self.emit_inst(&inst)?;
                } else {
                    self.push_flags()?;
                    self.emit_inst(&inst)?;
                    self.pop_flags()?;
                }
            } else {
                if clobbers && matches!(self.flags, Flags::Eflags(_)) {
                    self.flags = Flags::Dead;
                }
                self.emit_inst(&inst)?;
            }
            self.end_value_inst()?;
            self.dead_path = ends_arm;
            if self.record_spans {
                let (reads, writes) = guest_effects(&inst.op);
                self.spans.push(InstSpan {
                    guest_pc: inst.addr,
                    op: op_name(&inst.op),
                    start: span_start as u32,
                    end: self.asm.len() as u32,
                    reads,
                    writes,
                });
            }
        }
        if let Some(skip) = self.pending_skip.take() {
            debug_assert!(false, "a skip jump never landed");
            self.skip_to_side_exit(skip);
        }
        self.skip_arm = None;
        self.hop_arm = None;
        for hop in core::mem::take(&mut self.hops) {
            self.hop_to_side_exit(hop);
        }
        self.dead_path = false;
        if let Some(save) = self.flag_save {
            self.restore_flag_save(save)?;
        }
        debug_assert!(
            self.loop_head.is_none(),
            "a loop-resident block must leave through its conditional exit"
        );
        // The fall-through exit after the last instruction reads `CpuState::v`. (A region with
        // resident vector registers writes them back in the exit itself.)
        if self.vres.is_none() {
            if self.vcache.has_dirty() {
                self.vcache.flush(&mut self.asm)?;
            }
            self.vcache.invalidate();
        }
        Ok(())
    }

    // ----------------------------------------------------------- templates

    fn emit_inst(&mut self, inst: &Inst) -> Result<(), T1Error> {
        match inst.op {
            Op::Nop => Ok(()),
            Op::AddSubImm {
                rd,
                rn,
                imm,
                shift12,
                op,
                is_64,
            } => self.emit_addsub_imm(rd, rn, imm, shift12, op, is_64),
            Op::AddSubReg {
                rd,
                rn,
                rm,
                shift,
                op,
                is_64,
            } => self.emit_addsub_reg(rd, rn, rm, shift, op, is_64),
            Op::LogicalImm {
                rd,
                rn,
                imm,
                op,
                is_64,
            } => self.emit_logical_imm(rd, rn, imm, op, is_64),
            Op::LogicalReg {
                rd,
                rn,
                rm,
                shift,
                op,
                is_64,
            } => self.emit_logical_reg(rd, rn, rm, shift, op, is_64),
            Op::MoveWide {
                rd,
                op: MoveWideOp::MovK,
                ..
            } if self.index < self.movk_fold_end => {
                // The MOVZ/MOVN that starts the run already wrote the final constant.
                self.vc_written |= 1 << rd;
                Ok(())
            }
            Op::MoveWide {
                rd,
                imm16,
                shift,
                op,
                is_64,
            } => self.emit_move_wide(rd, imm16, shift, op, is_64),
            Op::Bitfield {
                rd,
                rn,
                lsb,
                width,
                op,
                is_64,
            } => self.emit_bitfield(rd, rn, lsb, width, op, is_64),
            Op::Extract {
                rd,
                rn,
                rm,
                lsb,
                is_64,
            } => self.emit_extract(rd, rn, rm, lsb, is_64),
            Op::VarShift {
                rd,
                rn,
                rm,
                kind,
                is_64,
            } => self.emit_var_shift(rd, rn, rm, kind, is_64),
            Op::MinMax {
                rd,
                rn,
                rm,
                imm,
                use_imm,
                op,
                is_64,
            } => self.emit_min_max(rd, rn, rm, imm, use_imm, op, is_64),
            Op::Count {
                rd,
                rn,
                op: CountOp::Rbit,
                is_64,
            } if self.ctz_pair(rd, is_64) => {
                // `rbit rd, rn ; clz rd, rd` is a count of trailing zeros, and the reversed
                // value dies at the clz: one `bsf` replaces the bit-reverse sequence.
                let size = width(is_64);
                let bits = if is_64 { 64 } else { 32 };
                self.load_zr(SC1, rn, size)?;
                emit_bsf(&mut self.asm, SC0.with_size(size), SC1.with_size(size))?;
                self.asm.mov_ri(SC1.with_size(Size::D32), bits)?;
                self.asm.cmovcc(
                    X86Cond::E,
                    SC0.with_size(Size::D32),
                    SC1.with_size(Size::D32),
                )?;
                self.fused_clz = true;
                self.writeback_zr(rd, SC0)
            }
            Op::Count {
                rd,
                op: CountOp::Clz,
                ..
            } if self.fused_clz => {
                self.fused_clz = false;
                // The `rbit` already wrote the count to `rd` (and its cache slot): the slot is
                // the CLZ's result, not a stale copy.
                if rd != XZR {
                    self.vc_written |= 1 << rd;
                }
                Ok(())
            }
            Op::Count { rd, rn, op, is_64 } => self.emit_count(rd, rn, op, is_64),
            Op::PcRel { rd, target, .. } => {
                if rd != XZR {
                    if let Some(dst) = self.write_reg(rd) {
                        self.asm.mov_ri(dst, target as i64)?;
                    } else {
                        self.asm.mov_ri(SC0, target as i64)?;
                        self.spill(rd, SC0)?;
                    }
                }
                Ok(())
            }
            Op::Madd {
                rd,
                rn,
                rm,
                ra,
                sub,
                is_64,
            } => self.emit_madd(rd, rn, rm, ra, sub, is_64),
            Op::MulLong {
                rd,
                rn,
                rm,
                ra,
                sub,
                signed,
            } => self.emit_mul_long(rd, rn, rm, ra, sub, signed),
            Op::MulHigh {
                rd, rn, rm, signed, ..
            } => {
                // SMULH/UMULH: the high half of the 128-bit product, which the one-operand
                // `imul`/`mul` leaves in rdx (both scratch registers here).
                self.load_zr(SC0, rn, Size::Q64)?;
                self.load_zr(SC1, rm, Size::Q64)?;
                self.asm.raw(if signed {
                    &[0x48, 0xF7, 0xE9]
                } else {
                    &[0x48, 0xF7, 0xE1]
                })?;
                self.writeback_zr(rd, SC2)
            }
            Op::AddSubExtended {
                rd,
                rn,
                rm,
                extend,
                op,
                is_64,
            } => self.emit_addsub_extended(rd, rn, rm, extend, op, is_64),
            Op::CondCompare {
                rn,
                rm,
                imm,
                cond,
                nzcv,
                is_imm,
                is_64,
            } => self.emit_cond_compare(inst, rn, rm, imm, cond, nzcv, is_imm, is_64),
            Op::CondSelect {
                rd,
                rn,
                rm,
                cond,
                op,
                is_64,
            } => self.emit_cond_select(rd, rn, rm, cond, op, is_64),
            Op::Branch { target } => self.emit_goto(target),
            Op::BranchLink { target } if self.region_end() == RegionEnd::Inline => {
                // An inlined call: the link register is the only trace of it.
                self.asm.mov_ri(SC0, inst.addr.wrapping_add(4) as i64)?;
                self.writeback_zr(LR, SC0)?;
                self.emit_goto(target)
            }
            Op::BranchLink { target } if self.region_end() == RegionEnd::Call => {
                self.emit_region_call(inst, target)
            }
            Op::Ret { .. } if matches!(self.region_end(), RegionEnd::Return(_)) => {
                let RegionEnd::Return(link) = self.region_end() else {
                    return Err(unsupported(inst));
                };
                // The inlined callee returns: x30 is the link on every path here.
                self.emit_goto(link)
            }
            Op::BranchReg { .. } | Op::BranchLinkReg { .. } | Op::Ret { .. }
                if matches!(self.region_end(), RegionEnd::Guard(_)) =>
            {
                let RegionEnd::Guard(expect) = self.region_end() else {
                    return Err(unsupported(inst));
                };
                self.emit_region_guard(inst, expect)
            }
            Op::BranchLink { target } => match self.paired_entry(target) {
                Some(entry) => self.emit_paired_call(inst, target, entry),
                _ => {
                    self.asm.mov_ri(SC0, inst.addr.wrapping_add(4) as i64)?;
                    self.writeback_zr(LR, SC0)?;
                    self.emit_exit(target, EXIT_NEXT_PC)
                }
            },
            Op::BranchReg { rn } => {
                // A register branch keeps x30, so it is a tail call: the callee returns to
                // the same continuation and the inherited context is already correct.
                self.load_zr(DISPATCH_TARGET, rn, Size::Q64)?;
                if let Some(expected) = self.jump_hint
                    && self.chainable()
                    && !self.region_mode
                {
                    return self.emit_exit_reg_expecting(DISPATCH_TARGET, Some(expected));
                }
                self.emit_exit_reg(DISPATCH_TARGET, EXIT_NEXT_PC)
            }
            Op::BranchLinkReg { rn } if self.pairs_indirect_calls() => {
                self.emit_paired_call_reg(inst, rn)
            }
            Op::BranchLinkReg { rn } => {
                // Without the shadow-map probe there is no translated entry to call: the BLR
                // writes its link and leaves through the ordinary indirect exit.
                self.asm.mov_ri(SC0, inst.addr.wrapping_add(4) as i64)?;
                self.writeback_zr(LR, SC0)?;
                self.load_zr(SC0, rn, Size::Q64)?;
                self.emit_exit_reg(SC0, EXIT_NEXT_PC)
            }
            Op::Ret { rn } if rn == LR && self.pairing() => self.emit_paired_ret(),
            Op::Ret { rn } => {
                self.load_zr(DISPATCH_TARGET, rn, Size::Q64)?;
                self.emit_exit_reg(DISPATCH_TARGET, EXIT_NEXT_PC)
            }
            Op::CondBranch { cond, target } => match x86_cc(cond) {
                None => self.emit_goto(target),
                Some(cc) => self.emit_cond_exit(cc, target, inst.addr.wrapping_add(4)),
            },
            Op::CompareBranch {
                rt,
                target,
                nonzero,
                is_64,
            } => {
                let size = width(is_64);
                let fallthrough = inst.addr.wrapping_add(4);
                if !self.config.direct_conditions {
                    // The kill switch: the pre-change compare, which always spent a scratch
                    // register on XZR and compared a home register against an immediate.
                    if let Some(reg) = self.read_reg(rt, Use::Plain)? {
                        self.asm.alu_ri(AluOp::Cmp, reg.with_size(size), 0)?;
                    } else if rt != XZR {
                        self.asm.alu_mi(AluOp::Cmp, &self.state_mem(rt), 0, size)?;
                    } else {
                        self.load_zr(SC0, rt, size)?;
                        self.asm.test_rr(SC0.with_size(size), SC0.with_size(size))?;
                    }
                    let cc = if nonzero { X86Cond::Ne } else { X86Cond::E };
                    return self.emit_cond_exit(cc, target, inst.addr.wrapping_add(4));
                }
                // XZR is zero: `CBZ` is always taken and `CBNZ` never is, so the whole test
                // disappears.
                if rt == XZR {
                    return if nonzero {
                        self.emit_goto(fallthrough)
                    } else {
                        self.emit_goto(target)
                    };
                }
                // Guest flags are dead or parked on this path (the flag-free form handles live
                // ones), so the guest value can be tested where it lives: a home register
                // compares with itself, and an unmapped one folds into the memory operand, which
                // is one instruction either way and never a load plus a test.
                if let Some(reg) = self.read_reg(rt, Use::Plain)? {
                    self.asm.test_rr(reg.with_size(size), reg.with_size(size))?;
                } else {
                    self.asm.alu_mi(AluOp::Cmp, &self.state_mem(rt), 0, size)?;
                }
                let cc = if nonzero { X86Cond::Ne } else { X86Cond::E };
                self.emit_cond_exit(cc, target, fallthrough)
            }
            Op::TestBranch {
                rt,
                bit,
                target,
                nonzero,
            } => {
                let bit = bit & 63;
                let fallthrough = inst.addr.wrapping_add(4);
                if !self.config.direct_conditions {
                    // The kill switch: the pre-change mask-and-shift template, which could not
                    // reach bit 31 or above with one immediate test.
                    if bit <= 30 {
                        if let Some(reg) = self.read_reg(rt, Use::Plain)? {
                            self.asm.test_ri(reg, 1i64 << bit)?;
                        } else if rt != XZR {
                            self.asm
                                .test_mi(&self.state_mem(rt), 1i64 << bit, Size::Q64)?;
                        } else {
                            self.load_zr(SC0, rt, Size::Q64)?;
                            self.asm.test_ri(SC0, 1i64 << bit)?;
                        }
                    } else {
                        self.load_zr(SC0, rt, Size::Q64)?;
                        self.asm.mov_rr(SC1, SC0)?;
                        self.asm.shift_r(ShiftOp::Shr, SC1, ShiftCount::Imm(bit))?;
                        self.asm.test_ri(SC1.with_size(Size::B8), 1)?;
                    }
                    let cc = if nonzero { X86Cond::Ne } else { X86Cond::E };
                    return self.emit_cond_exit(cc, target, inst.addr.wrapping_add(4));
                }
                // XZR has no bit set: `TBZ` is always taken and `TBNZ` never is.
                if rt == XZR {
                    return if nonzero {
                        self.emit_goto(fallthrough)
                    } else {
                        self.emit_goto(target)
                    };
                }
                // `bt` reaches every bit 0..63 in one instruction, straight out of the guest
                // register's home or its CpuState slot: no scratch register, no shift and no
                // mask immediate (which could not encode bit 31 or above anyway). It leaves CF
                // holding the tested bit, so the branch is `jc`/`jnc`. Guest flags are dead or
                // parked on this path -- `bt` leaves OF/SF/ZF undefined -- and the tuple is
                // untouched, so a parked exit stays correct.
                if let Some(reg) = self.read_reg(rt, Use::Plain)? {
                    self.emit_bt(Some(reg), 0, bit)?;
                } else {
                    self.emit_bt(None, x_disp(rt), bit)?;
                }
                let cc = if nonzero { X86Cond::B } else { X86Cond::Ae };
                self.emit_cond_exit(cc, target, fallthrough)
            }
            Op::LoadStore {
                rt,
                addr,
                size,
                signed,
                load,
                reg64,
                vector,
            } => {
                if vector {
                    let address = self.emit_address(&addr, inst, size, false)?;
                    self.emit_vector_access(rt, &address.mem(0)?, size, load, inst)?;
                    self.emit_writeback(address.writeback)?;
                    return self.sync_vector_alias(load, &[rt]);
                }
                let aliased = access_aliases_base(&addr, rt, None);
                let address = self.emit_address(&addr, inst, size, aliased)?;
                let mem = address.mem(0)?;
                if load {
                    self.emit_load(rt, &mem, size, signed, reg64, inst)?;
                } else {
                    self.emit_store(rt, &mem, size, inst)?;
                }
                self.emit_writeback(address.writeback)
            }
            Op::LoadStorePair {
                rt,
                rt2,
                addr,
                size,
                load,
                signed,
                vector,
            } => {
                if vector && matches!(size, 4 | 8 | 16) {
                    let address = self.emit_address(&addr, inst, size, false)?;
                    let first = address.mem(0)?;
                    let second = address.mem(i32::from(size))?;
                    self.emit_vector_access(rt, &first, size, load, inst)?;
                    self.emit_vector_access(rt2, &second, size, load, inst)?;
                    self.emit_writeback(address.writeback)?;
                    return self.sync_vector_alias(load, &[rt, rt2]);
                }
                if vector || !matches!(size, 4 | 8) {
                    return Err(unsupported(inst));
                }
                let aliased = access_aliases_base(&addr, rt, Some(rt2));
                let address = self.emit_address(&addr, inst, size, aliased)?;
                let first = address.mem(0)?;
                let second = address.mem(i32::from(size))?;
                let width = if size == 8 { Size::Q64 } else { Size::D32 };
                if load {
                    // A register with a home is loaded straight into it (a 32-bit load
                    // zero-extends) unless the pair aliases its base, where the ordering of
                    // the two writes matters and the scratch form keeps the old base.
                    let direct = !aliased && rt != rt2;
                    let home1 = if direct && rt != XZR {
                        self.home(rt)
                    } else {
                        None
                    };
                    let home2 = if direct && rt2 != XZR {
                        self.home(rt2)
                    } else {
                        None
                    };
                    // LDPSW sign-extends each word into the full 64-bit register.
                    let dst1 = home1.unwrap_or(SC1);
                    let dst2 = home2.unwrap_or(SC2);
                    self.guest_access(inst.addr)?;
                    if signed {
                        self.asm.movsxd_rm(dst1, &first)?;
                    } else {
                        self.asm.mov_rm(dst1.with_size(width), &first)?;
                    }
                    self.guest_access(inst.addr)?;
                    if signed {
                        self.asm.movsxd_rm(dst2, &second)?;
                    } else {
                        self.asm.mov_rm(dst2.with_size(width), &second)?;
                    }
                    if home1.is_none() {
                        self.writeback_zr(rt, SC1)?;
                    }
                    if home2.is_none() {
                        self.writeback_zr(rt2, SC2)?;
                    }
                } else {
                    // A register with a home is stored from it directly.
                    for (reg, scratch, mem) in [(rt, SC1, first), (rt2, SC2, second)] {
                        let host = if reg == XZR { None } else { self.home(reg) };
                        match host {
                            Some(home) => {
                                self.guest_access(inst.addr)?;
                                self.asm.mov_mr(&mem, home.with_size(width))?;
                            }
                            None => {
                                self.load_zr(scratch, reg, Size::Q64)?;
                                self.guest_access(inst.addr)?;
                                self.asm.mov_mr(&mem, scratch.with_size(width))?;
                            }
                        }
                    }
                }
                self.emit_writeback(address.writeback)
            }
            Op::System { op } => match op {
                SysOp::Nop | SysOp::Hint(_) | SysOp::Sev | SysOp::Sevl => Ok(()),
                // A scheduling hint. A translator built to be preempted (`count_retired`)
                // spends the whole retired-instruction budget of the chain here: the next block
                // entry fails its budget check and returns to the dispatcher, which sees
                // `T1::last_run_yielded` and offers the CPU to a sibling thread. Every other
                // configuration (single-threaded guests, system mode) emits nothing.
                SysOp::Yield => {
                    if self.config.count_retired {
                        load_frame(&mut self.asm, SC1)?;
                        self.asm.mov_rm(SC0, &frame_mem(SC1, LIMIT_OFF))?;
                        self.asm.mov_mr(&frame_mem(SC1, RETIRED_OFF), SC0)?;
                    }
                    Ok(())
                }
                SysOp::Dmb(domain) | SysOp::Dsb(domain) if native_barrier_ok(self.config) => {
                    // x86 TSO already orders load-load, load-store and store-store; only a full
                    // barrier needs the store buffer drained. `lock or [rsp], 0` is the cheap
                    // full fence (it writes EFLAGS, which `clobbers_flags` reports).
                    if barrier_full(domain) {
                        self.asm.lock()?;
                        self.asm
                            .alu_mi(AluOp::Or, &Mem::base_disp(HReg::RSP, 0), 0, Size::D32)?;
                    }
                    Ok(())
                }
                SysOp::Clrex if native_barrier_ok(self.config) => {
                    self.asm
                        .mov_mi(&Mem::base_disp(STATE, EXCL_VALID_OFF), 0, Size::B8)?;
                    Ok(())
                }
                SysOp::Svc(_) => self.emit_exit(inst.addr, EXIT_SYSCALL),
                SysOp::Hlt(_) => self.emit_exit(inst.addr, EXIT_STOP),
                SysOp::Mrs { rt, reg } if reg == rox_a64::SysReg::DCZID_EL0 => {
                    // A constant: 64-byte DC ZVA blocks, exactly what T0 reports. musl's
                    // memset reads it on every call.
                    if rt != XZR {
                        if let Some(dst) = self.write_reg(rt) {
                            self.asm.mov_ri(dst, DCZID_EL0_VALUE)?;
                        } else {
                            self.asm.mov_ri(SC0, DCZID_EL0_VALUE)?;
                            self.writeback_zr(rt, SC0)?;
                        }
                    }
                    Ok(())
                }
                SysOp::Mrs { rt, reg } if reg == rox_a64::SysReg::TPIDR_EL0 => {
                    // The thread pointer is plain CpuState: one load (glibc's malloc and every
                    // TLS access read it).
                    if rt == XZR {
                        return Ok(());
                    }
                    let mem = Mem::base_disp(STATE, TPIDR_OFF);
                    if let Some(dst) = self.write_reg(rt) {
                        self.asm.mov_rm(dst, &mem)?;
                    } else {
                        self.asm.mov_rm(SC0, &mem)?;
                        self.spill(rt, SC0)?;
                    }
                    Ok(())
                }
                SysOp::Cache {
                    rt,
                    op: rox_a64::CacheOp::DcZva,
                } if !self.config.system_mem => {
                    // DC ZVA: zero the 64-byte block (DCZID_EL0 = 4) holding Xt, through the
                    // identity map like any user-mode store (memset's main loop).
                    self.load_zr(SC0, rt, Size::Q64)?;
                    self.asm.and_ri(SC0, -64)?;
                    let zero = rox_asm::Xmm::X0;
                    self.asm.vpxor(zero, zero, zero)?;
                    for i in 0..4 {
                        self.guest_access(inst.addr)?;
                        self.asm.vmovdqu_store(&Mem::base_disp(SC0, 16 * i), zero)?;
                    }
                    Ok(())
                }
                _ => Err(unsupported(inst)),
            },
            Op::Div {
                rd,
                rn,
                rm,
                signed,
                is_64,
            } => self.emit_div(rd, rn, rm, signed, is_64),
            Op::AddSubCarry {
                rd,
                rn,
                rm,
                op,
                is_64,
            } => self.emit_add_sub_carry(inst, rd, rn, rm, op, is_64),
            Op::LoadStoreExclusive {
                rt,
                rs,
                rn,
                size,
                load,
                pair: false,
                vector: false,
                ..
            } if native_exclusive_ok(self.config, size) => {
                self.emit_exclusive(inst, rt, rs, rn, size, load)
            }
            Op::LoadStoreExclusive {
                rt,
                rt2,
                rs,
                rn,
                size,
                load,
                pair: true,
                vector: false,
                ..
            } if native_exclusive_ok(self.config, size)
                && self.config.native_atomics
                && matches!(size, 4 | 8) =>
            {
                self.emit_exclusive_pair(inst, rt, rt2, rs, rn, size, load)
            }
            Op::Atomic {
                rs,
                rt,
                rn,
                size,
                op,
                ..
            } if native_atomic_ok(self.config, op, size) => {
                if op == AtomicOp::Casp {
                    self.emit_casp(inst, rs, rt, rn, size)
                } else {
                    self.emit_atomic(inst, rs, rt, rn, size, op)
                }
            }
            _ => Err(unsupported(inst)),
        }
    }

    // ------------------------------------------------------------- integer

    /// The base address of an exclusive or atomic access (SP-aware) in `dst`.
    fn atomic_address(&mut self, rn: Reg, dst: HReg) -> Result<(), T1Error> {
        match self.sp_aware_home(rn) {
            Some(home) => self.asm.mov_rr(dst, home)?,
            None if rn == XZR => self.load_sp(dst, Size::Q64)?,
            None => self.load_zr(dst, rn, Size::Q64)?,
        }
        Ok(())
    }

    /// Branch to a cold arm that hands the instruction to T0 when `addr` is not aligned to
    /// `bytes` (T0 raises the alignment fault, and a misaligned `lock` would be a split lock).
    fn atomic_alignment(&mut self, addr: HReg, bytes: u8, pc: u64) -> Result<(), T1Error> {
        if bytes > 1 {
            let misaligned = self.asm.label();
            self.asm
                .test_ri(addr.with_size(Size::D32), i64::from(bytes - 1))?;
            self.asm.jcc(X86Cond::Ne, misaligned)?;
            self.defer_fault_exit(misaligned, pc);
        }
        Ok(())
    }

    /// LDXR/LDAXR/STXR/STLXR (single register, 1/2/4/8 bytes) with T0's monitor: a load
    /// records the address, size and loaded value in `CpuState`; a store succeeds when the
    /// monitor is valid for the same address and size and memory still holds the recorded
    /// value, which it checks and performs as one `lock cmpxchg` (atomic against other host
    /// threads, docs/design/PARALLEL-THREADS.md section 4.1), and always clears the monitor.
    /// x86's ordering already gives the acquire/release forms their semantics. A misaligned
    /// address leaves the block and lets T0 execute the instruction. With
    /// [T1Config::native_atomics] off the store is the old plain compare and store.
    fn emit_exclusive(
        &mut self,
        inst: &Inst,
        rt: Reg,
        rs: Reg,
        rn: Reg,
        size: u8,
        load: bool,
    ) -> Result<(), T1Error> {
        let monitor_addr = Mem::base_disp(STATE, EXCL_ADDR_OFF);
        let monitor_value = Mem::base_disp(STATE, EXCL_VALUE_OFF);
        let monitor_size = Mem::base_disp(STATE, EXCL_SIZE_OFF);
        let monitor_valid = Mem::base_disp(STATE, EXCL_VALID_OFF);
        let osize = atomic_size(size);
        if !load && self.config.native_atomics {
            // Address in rdx, expected value in rax, new value in rcx.
            self.atomic_address(rn, SC2)?;
            self.atomic_alignment(SC2, size, inst.addr)?;
            let fail = self.asm.label();
            let done = self.asm.label();
            self.asm.alu_mi(AluOp::Cmp, &monitor_valid, 0, Size::B8)?;
            self.asm.jcc(X86Cond::E, fail)?;
            self.asm.alu_rm(AluOp::Cmp, SC2, &monitor_addr)?;
            self.asm.jcc(X86Cond::Ne, fail)?;
            self.asm
                .alu_mi(AluOp::Cmp, &monitor_size, i64::from(size), Size::B8)?;
            self.asm.jcc(X86Cond::Ne, fail)?;
            self.load_zr(SC1, rt, Size::Q64)?;
            self.asm.mov_rm(SC0, &monitor_value)?;
            self.guest_access(inst.addr)?;
            self.asm.lock()?;
            self.asm
                .cmpxchg_mr(&Mem::base_disp(SC2, 0), SC1.with_size(osize))?;
            // Status: 0 when the exchange happened (ZF), 1 otherwise.
            self.asm.mov_ri(HReg::ECX, 0)?;
            self.asm.setcc(X86Cond::Ne, HReg::CL)?;
            self.asm.jmp(done)?;
            self.asm.bind(fail)?;
            self.asm.mov_ri(HReg::ECX, 1)?;
            self.asm.bind(done)?;
            self.asm.mov_mi(&monitor_valid, 0, Size::B8)?;
            return self.writeback_zr(rs, SC1);
        }
        // The address: SP-aware base, in rax.
        self.atomic_address(rn, SC0)?;
        self.atomic_alignment(SC0, size, inst.addr)?;
        let at = Mem::base_disp(SC0, 0);
        // The current value, zero-extended, in rcx.
        self.guest_access(inst.addr)?;
        match size {
            1 => self.asm.movzx_rm(HReg::ECX, &at, Size::B8)?,
            2 => self.asm.movzx_rm(HReg::ECX, &at, Size::W16)?,
            4 => self.asm.mov_rm(HReg::ECX, &at)?,
            _ => self.asm.mov_rm(SC1, &at)?,
        }
        if load {
            self.asm.mov_mr(&monitor_addr, SC0)?;
            self.asm.mov_mr(&monitor_value, SC1)?;
            self.asm.mov_mi(&monitor_size, i64::from(size), Size::B8)?;
            self.asm.mov_mi(&monitor_valid, 1, Size::B8)?;
            return self.writeback_zr(rt, SC1);
        }
        let fail = self.asm.label();
        let done = self.asm.label();
        self.asm.alu_mi(AluOp::Cmp, &monitor_valid, 0, Size::B8)?;
        self.asm.jcc(X86Cond::E, fail)?;
        self.asm.alu_rm(AluOp::Cmp, SC0, &monitor_addr)?;
        self.asm.jcc(X86Cond::Ne, fail)?;
        self.asm
            .alu_mi(AluOp::Cmp, &monitor_size, i64::from(size), Size::B8)?;
        self.asm.jcc(X86Cond::Ne, fail)?;
        self.asm.alu_rm(AluOp::Cmp, SC1, &monitor_value)?;
        self.asm.jcc(X86Cond::Ne, fail)?;
        // Success: store the value and report 0.
        self.load_zr(SC1, rt, Size::Q64)?;
        self.guest_access(inst.addr)?;
        self.asm.mov_mr(&at, SC1.with_size(osize))?;
        self.asm.alu_rr(AluOp::Xor, HReg::EDX, HReg::EDX)?;
        self.asm.jmp(done)?;
        self.asm.bind(fail)?;
        self.asm.mov_ri(HReg::EDX, 1)?;
        self.asm.bind(done)?;
        self.asm.mov_mi(&monitor_valid, 0, Size::B8)?;
        self.writeback_zr(rs, HReg::RDX)
    }

    /// Probe that the 16 bytes at `[addr]` are mapped and writable, with a recovery site:
    /// `lock or byte [addr], 0` changes nothing (atomically), and it faults exactly where the
    /// following `cmpxchg16b` would. The 16-byte templates must borrow `rbx` (a guest home)
    /// around the `cmpxchg16b`, where a fault stub could not restore it, so they take the
    /// precise fault here instead. Only a racing `munmap`/`mprotect` from another thread can
    /// make the `cmpxchg16b` itself fault, which is a guest race.
    fn probe_writable(&mut self, addr: HReg, pc: u64) -> Result<(), T1Error> {
        self.guest_access(pc)?;
        self.asm.lock()?;
        self.asm
            .alu_mi(AluOp::Or, &Mem::base_disp(addr, 0), 0, Size::B8)?;
        Ok(())
    }

    /// `lock cmpxchg16b [r11]` with `rdx:rax` already holding the expected value and the new
    /// value read from guest `lo`/`hi` into `rcx:rbx` (rbx is saved around the instruction).
    /// ZF reports success; the old value is in `rdx:rax`.
    fn cmpxchg16b_guest(&mut self, lo: Reg, hi: Reg) -> Result<(), T1Error> {
        self.asm.push_r(HReg::RBX)?;
        // `hi` first: reading a guest whose home is rbx must happen before rbx is rewritten.
        self.load_zr(SC1, hi, Size::Q64)?;
        self.load_zr(HReg::RBX, lo, Size::Q64)?;
        self.asm.lock()?;
        self.asm.cmpxchg16b_m(&Mem::base_disp(WRITEBACK, 0))?;
        self.asm.pop_r(HReg::RBX)?;
        Ok(())
    }

    /// LDXP/LDAXP/STXP/STLXP with two 32- or 64-bit registers. The monitor protocol is the
    /// single-register one over the whole 8- or 16-byte value: a 32-bit pair is one 8-byte
    /// access and one `lock cmpxchg`; a 64-bit pair records both words
    /// (`exclusive_value`/`exclusive_value_hi`) and stores with `lock cmpxchg16b`.
    #[allow(clippy::too_many_arguments)]
    fn emit_exclusive_pair(
        &mut self,
        inst: &Inst,
        rt: Reg,
        rt2: Reg,
        rs: Reg,
        rn: Reg,
        size: u8,
        load: bool,
    ) -> Result<(), T1Error> {
        let monitor_addr = Mem::base_disp(STATE, EXCL_ADDR_OFF);
        let monitor_value = Mem::base_disp(STATE, EXCL_VALUE_OFF);
        let monitor_hi = Mem::base_disp(STATE, EXCL_VALUE_HI_OFF);
        let monitor_size = Mem::base_disp(STATE, EXCL_SIZE_OFF);
        let monitor_valid = Mem::base_disp(STATE, EXCL_VALID_OFF);
        let total = size * 2;
        if load {
            self.atomic_address(rn, SC0)?;
            self.atomic_alignment(SC0, total, inst.addr)?;
            self.guest_access(inst.addr)?;
            self.asm.mov_rm(SC1, &Mem::base_disp(SC0, 0))?;
            if size == 8 {
                self.guest_access(inst.addr)?;
                self.asm.mov_rm(SC2, &Mem::base_disp(SC0, 8))?;
                self.asm.mov_mr(&monitor_hi, SC2)?;
            }
            self.asm.mov_mr(&monitor_addr, SC0)?;
            self.asm.mov_mr(&monitor_value, SC1)?;
            self.asm.mov_mi(&monitor_size, i64::from(total), Size::B8)?;
            self.asm.mov_mi(&monitor_valid, 1, Size::B8)?;
            if size == 8 {
                self.writeback_zr(rt, SC1)?;
                return self.writeback_zr(rt2, SC2);
            }
            // rt gets the low word, rt2 the high one.
            self.asm.mov_rr(HReg::EAX, HReg::ECX)?;
            self.writeback_zr(rt, SC0)?;
            self.asm.shift_r(ShiftOp::Shr, SC1, ShiftCount::Imm(32))?;
            return self.writeback_zr(rt2, SC1);
        }
        let fail = self.asm.label();
        let done = self.asm.label();
        self.atomic_address(rn, WRITEBACK)?;
        self.atomic_alignment(WRITEBACK, total, inst.addr)?;
        self.asm.alu_mi(AluOp::Cmp, &monitor_valid, 0, Size::B8)?;
        self.asm.jcc(X86Cond::E, fail)?;
        self.asm.alu_rm(AluOp::Cmp, WRITEBACK, &monitor_addr)?;
        self.asm.jcc(X86Cond::Ne, fail)?;
        self.asm
            .alu_mi(AluOp::Cmp, &monitor_size, i64::from(total), Size::B8)?;
        self.asm.jcc(X86Cond::Ne, fail)?;
        if size == 8 {
            self.probe_writable(WRITEBACK, inst.addr)?;
            self.asm.mov_rm(SC0, &monitor_value)?;
            self.asm.mov_rm(SC2, &monitor_hi)?;
            self.cmpxchg16b_guest(rt, rt2)?;
        } else {
            // rcx = rt2:rt as one 8-byte value.
            self.load_zr(SC1, rt2, Size::Q64)?;
            self.asm.shift_r(ShiftOp::Shl, SC1, ShiftCount::Imm(32))?;
            self.load_zr(SC2, rt, Size::D32)?;
            self.asm.alu_rr(AluOp::Or, SC1, SC2)?;
            self.asm.mov_rm(SC0, &monitor_value)?;
            self.guest_access(inst.addr)?;
            self.asm.lock()?;
            self.asm.cmpxchg_mr(&Mem::base_disp(WRITEBACK, 0), SC1)?;
        }
        self.asm.mov_ri(HReg::ECX, 0)?;
        self.asm.setcc(X86Cond::Ne, HReg::CL)?;
        self.asm.jmp(done)?;
        self.asm.bind(fail)?;
        self.asm.mov_ri(HReg::ECX, 1)?;
        self.asm.bind(done)?;
        self.asm.mov_mi(&monitor_valid, 0, Size::B8)?;
        self.writeback_zr(rs, SC1)
    }

    /// LSE atomics on 1/2/4/8 bytes as locked x86 read-modify-writes (section 4.2): CAS is
    /// `lock cmpxchg`, LDADD `lock xadd`, SWP `xchg`, the ST forms of ADD/CLR/SET/EOR (Rt =
    /// XZR) `lock add/and/or/xor`, and the remaining value-returning forms a `lock cmpxchg`
    /// retry loop. The address is in rdx; a misaligned one goes to T0.
    #[allow(clippy::too_many_arguments)]
    fn emit_atomic(
        &mut self,
        inst: &Inst,
        rs: Reg,
        rt: Reg,
        rn: Reg,
        size: u8,
        op: AtomicOp,
    ) -> Result<(), T1Error> {
        let osize = atomic_size(size);
        // 1/2/4-byte values are computed in 32-bit registers.
        let wide = if size == 8 { Size::Q64 } else { Size::D32 };
        let at = Mem::base_disp(SC2, 0);
        self.atomic_address(rn, SC2)?;
        self.atomic_alignment(SC2, size, inst.addr)?;
        let zero_extend = |c: &mut Self, reg: HReg| -> Result<(), T1Error> {
            match size {
                1 => c
                    .asm
                    .movzx_rr(reg.with_size(Size::D32), reg.with_size(Size::B8))?,
                2 => c
                    .asm
                    .movzx_rr(reg.with_size(Size::D32), reg.with_size(Size::W16))?,
                _ => {}
            }
            Ok(())
        };
        match op {
            AtomicOp::Cas => {
                self.load_zr(SC0, rs, wide)?;
                self.load_zr(SC1, rt, wide)?;
                self.guest_access(inst.addr)?;
                self.asm.lock()?;
                self.asm.cmpxchg_mr(&at, SC1.with_size(osize))?;
                zero_extend(self, SC0)?;
                return self.writeback_zr(rs, SC0);
            }
            AtomicOp::Add | AtomicOp::Clr | AtomicOp::Set | AtomicOp::Eor if rt == XZR => {
                self.load_zr(SC1, rs, wide)?;
                let alu = match op {
                    AtomicOp::Add => AluOp::Add,
                    AtomicOp::Clr => {
                        self.asm.not_r(SC1.with_size(wide))?;
                        AluOp::And
                    }
                    AtomicOp::Set => AluOp::Or,
                    _ => AluOp::Xor,
                };
                self.guest_access(inst.addr)?;
                self.asm.lock()?;
                self.asm.alu_mr(alu, &at, SC1.with_size(osize))?;
                return Ok(());
            }
            AtomicOp::Add | AtomicOp::Swp => {
                self.load_zr(SC1, rs, wide)?;
                self.guest_access(inst.addr)?;
                if op == AtomicOp::Add {
                    self.asm.lock()?;
                    self.asm.xadd_mr(&at, SC1.with_size(osize))?;
                } else {
                    self.asm.xchg_mr(&at, SC1.with_size(osize))?;
                }
                zero_extend(self, SC1)?;
                return self.writeback_zr(rt, SC1);
            }
            _ => {}
        }
        // The retry loop: rax = old (zero-extended), rcx = new, r11 = the operand (sign- or
        // zero-extended to 32 bits for the narrow signed/unsigned comparisons).
        let signed = matches!(op, AtomicOp::SMax | AtomicOp::SMin);
        self.load_zr(WRITEBACK, rs, wide)?;
        if size < 4 {
            let narrow = WRITEBACK.with_size(osize);
            if signed {
                self.asm.movsx_rr(WRITEBACK.with_size(Size::D32), narrow)?;
            } else {
                self.asm.movzx_rr(WRITEBACK.with_size(Size::D32), narrow)?;
            }
        }
        self.guest_access(inst.addr)?;
        match size {
            1 => self.asm.movzx_rm(HReg::EAX, &at, Size::B8)?,
            2 => self.asm.movzx_rm(HReg::EAX, &at, Size::W16)?,
            4 => self.asm.mov_rm(HReg::EAX, &at)?,
            _ => self.asm.mov_rm(SC0, &at)?,
        }
        let retry = self.asm.label();
        self.asm.bind(retry)?;
        let new = SC1.with_size(wide);
        let operand = WRITEBACK.with_size(wide);
        match op {
            AtomicOp::Clr => {
                self.asm.mov_rr(new, operand)?;
                self.asm.not_r(new)?;
                self.asm.alu_rr(AluOp::And, new, SC0.with_size(wide))?;
            }
            AtomicOp::Set | AtomicOp::Eor => {
                self.asm.mov_rr(new, SC0.with_size(wide))?;
                let alu = if op == AtomicOp::Set {
                    AluOp::Or
                } else {
                    AluOp::Xor
                };
                self.asm.alu_rr(alu, new, operand)?;
            }
            _ => {
                if signed && size < 4 {
                    self.asm.movsx_rr(new, SC0.with_size(osize))?;
                } else {
                    self.asm.mov_rr(new, SC0.with_size(wide))?;
                }
                self.asm.alu_rr(AluOp::Cmp, new, operand)?;
                // Take the operand when the old value loses the comparison.
                let take = match op {
                    AtomicOp::SMax => X86Cond::L,
                    AtomicOp::SMin => X86Cond::G,
                    AtomicOp::UMax => X86Cond::B,
                    _ => X86Cond::A,
                };
                self.asm.cmovcc(take, new, operand)?;
            }
        }
        self.guest_access(inst.addr)?;
        self.asm.lock()?;
        self.asm.cmpxchg_mr(&at, SC1.with_size(osize))?;
        self.asm.jcc(X86Cond::Ne, retry)?;
        self.writeback_zr(rt, SC0)
    }

    /// CASP/CASPA/CASPL/CASPAL. Two 32-bit registers are one 8-byte `lock cmpxchg` of
    /// `Ws+1:Ws` against `Wt+1:Wt`; two 64-bit registers are `lock cmpxchg16b`. The old value
    /// goes to the Rs pair.
    fn emit_casp(
        &mut self,
        inst: &Inst,
        rs: Reg,
        rt: Reg,
        rn: Reg,
        size: u8,
    ) -> Result<(), T1Error> {
        let rs2 = (rs + 1) & 31;
        let rt2 = (rt + 1) & 31;
        self.atomic_address(rn, WRITEBACK)?;
        self.atomic_alignment(WRITEBACK, size * 2, inst.addr)?;
        if size == 8 {
            self.probe_writable(WRITEBACK, inst.addr)?;
            self.load_zr(SC0, rs, Size::Q64)?;
            self.load_zr(SC2, rs2, Size::Q64)?;
            self.cmpxchg16b_guest(rt, rt2)?;
            self.writeback_zr(rs, SC0)?;
            return self.writeback_zr(rs2, SC2);
        }
        // rax = Ws+1:Ws, rcx = Wt+1:Wt.
        self.load_zr(SC0, rs2, Size::Q64)?;
        self.asm.shift_r(ShiftOp::Shl, SC0, ShiftCount::Imm(32))?;
        self.load_zr(SC2, rs, Size::D32)?;
        self.asm.alu_rr(AluOp::Or, SC0, SC2)?;
        self.load_zr(SC1, rt2, Size::Q64)?;
        self.asm.shift_r(ShiftOp::Shl, SC1, ShiftCount::Imm(32))?;
        self.load_zr(SC2, rt, Size::D32)?;
        self.asm.alu_rr(AluOp::Or, SC1, SC2)?;
        self.guest_access(inst.addr)?;
        self.asm.lock()?;
        self.asm.cmpxchg_mr(&Mem::base_disp(WRITEBACK, 0), SC1)?;
        self.asm.mov_rr(HReg::ECX, HReg::EAX)?;
        self.writeback_zr(rs, SC1)?;
        self.asm.shift_r(ShiftOp::Shr, SC0, ShiftCount::Imm(32))?;
        self.writeback_zr(rs2, SC0)
    }

    /// SDIV/UDIV: x86 `div`/`idiv` with the Arm rules for the two cases x86 traps on. A zero
    /// divisor gives zero, and `INT_MIN / -1` (the only signed overflow) gives `INT_MIN`, which
    /// is exactly `neg` of the dividend; dividing by -1 always takes the `neg` path.
    fn emit_div(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        signed: bool,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let size = width(is_64);
        let zero = self.asm.label();
        let done = self.asm.label();
        // `udiv q, a, d; msub r, q, d, a` (the C `%`): the remainder `div` leaves in RDX is the
        // MSUB's result, so both guard paths below also leave it there (`a` for a zero
        // divisor, 0 for -1) and the MSUB becomes a plain writeback.
        self.div_rem = self.div_remainder_fusable(self.index);
        let rem = self.div_rem.is_some();
        self.load_zr(SC0, rn, size)?;
        self.load_zr(SC1, rm, size)?;
        self.asm.test_rr(SC1.with_size(size), SC1.with_size(size))?;
        self.asm.jcc(X86Cond::E, zero)?;
        let rex: &[u8] = if is_64 { &[0x48] } else { &[] };
        if signed {
            let divide = self.asm.label();
            self.asm.alu_ri(AluOp::Cmp, SC1.with_size(size), -1)?;
            self.asm.jcc(X86Cond::Ne, divide)?;
            if rem {
                self.asm.alu_rr(AluOp::Xor, HReg::EDX, HReg::EDX)?;
            }
            self.asm.neg_r(SC0.with_size(size))?;
            self.asm.jmp(done)?;
            self.asm.bind(divide)?;
            // cqo/cdq; idiv rcx/ecx
            self.asm.raw(rex)?;
            self.asm.raw(&[0x99])?;
            self.asm.raw(rex)?;
            self.asm.raw(&[0xF7, 0xF9])?;
        } else {
            self.asm.alu_rr(AluOp::Xor, HReg::EDX, HReg::EDX)?;
            // div rcx/ecx
            self.asm.raw(rex)?;
            self.asm.raw(&[0xF7, 0xF1])?;
        }
        self.asm.jmp(done)?;
        self.asm.bind(zero)?;
        if rem {
            self.asm.mov_rr(SC2, SC0)?;
        }
        self.asm.alu_rr(AluOp::Xor, HReg::EAX, HReg::EAX)?;
        self.asm.bind(done)?;
        self.writeback_zr(rd, SC0)
    }

    /// The index of the MSUB that forms the remainder of the SDIV/UDIV at `index`
    /// (`msub r, q, d, a` or `msub r, d, q, a` after `div q, a, d`, same width), when RDX
    /// still holds that remainder there: the MSUB follows on the same straight line, at most
    /// [DIV_REM_WINDOW] plain ALU instructions later (`udiv x13, x1, x2; mov x4, x2; add w3,
    /// w3, #1; msub x2, x13, x2, x1`, Euclid's step), none of which writes `q`, `a` or `d` or
    /// has a template that touches RDX, and nothing else can reach any of them. The quotient
    /// must not overwrite either source the MSUB reads again.
    fn div_remainder_fusable(&self, index: usize) -> Option<usize> {
        let Some(Op::Div {
            rd: q,
            rn: a,
            rm: d,
            is_64,
            ..
        }) = self.insts.get(index).map(|inst| inst.op)
        else {
            return None;
        };
        if !self.config.template_shapes
            || q == XZR
            || a == XZR
            || d == XZR
            || q == a
            || q == d
            || self.pending_skip.is_some()
        {
            return None;
        }
        let sources = (1u32 << q) | (1u32 << a) | (1u32 << d);
        for at in index + 1..self.insts.len().min(index + 2 + DIV_REM_WINDOW) {
            if self.joins_at(at) || self.hops.iter().any(|hop| hop.land == at) {
                return None;
            }
            let op = self.insts[at].op;
            if let Op::Madd {
                rn,
                rm,
                ra,
                sub: true,
                is_64: msub_64,
                ..
            } = op
                && msub_64 == is_64
                && ra == a
                && ((rn == q && rm == d) || (rn == d && rm == q))
            {
                return Some(at);
            }
            // Templates that use only RAX/RCX as scratch (never RDX) and stay in the block.
            let rdx_free = matches!(
                op,
                Op::AddSubImm { .. }
                    | Op::AddSubReg { .. }
                    | Op::LogicalImm { .. }
                    | Op::LogicalReg { .. }
                    | Op::MoveWide { .. }
                    | Op::Bitfield { .. }
                    | Op::Extract { .. }
            );
            if !rdx_free || guest_effects(&op).1 & sources != 0 {
                return None;
            }
        }
        None
    }

    fn emit_addsub_imm(
        &mut self,
        rd: Reg,
        rn: Reg,
        imm: u32,
        shift12: bool,
        op: AddSubOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let size = width(is_64);
        let operand = (u64::from(imm) << if shift12 { 12 } else { 0 }) as i64;
        // A zero immediate is a copy of Rn (SP included): `mov Rd, Rn`, `mov Rd, SP` and
        // `mov SP, Rn` are all encoded as ADD/SUB with #0.
        if self.config.template_shapes
            && operand == 0
            && let Some(mv) = addsub_imm_move(rn, imm, shift12, op)
        {
            return self.emit_move(rd, mv, is_64, true);
        }
        let home = self.sp_aware_home(rn);
        // CMP and CMN write no guest register, so the register can stay where it lives.
        if rd == XZR && op.sets_flags() {
            let cmp_imm = if op.is_sub() {
                operand
            } else {
                // CMN is an add; comparing against the negated immediate gives the same NZCV
                // with x86's borrow in CF, which is already the canonical sub polarity.
                -operand
            };
            if let Some(home) = home {
                self.asm.alu_ri(AluOp::Cmp, home.with_size(size), cmp_imm)?;
            } else if let Some(reg) = self.read_reg(rn, Use::Plain)? {
                self.asm.alu_ri(AluOp::Cmp, reg.with_size(size), cmp_imm)?;
            } else {
                self.asm
                    .alu_mi(AluOp::Cmp, &self.sp_aware_state_mem(rn), cmp_imm, size)?;
            }
            return Ok(());
        }
        // An in-place add/sub is one ALU instruction on the register's home, or a memory-form
        // ALU instruction for an unmapped 64-bit register. A 32-bit memory form cannot be used
        // because it would leave the upper half stale.
        if rd == rn {
            if let Some(home) = home {
                if self.flag_free {
                    self.addsub_imm_into(home, operand, op, size)?;
                    return Ok(());
                }
                let alu = if op.is_sub() { AluOp::Sub } else { AluOp::Add };
                self.asm.alu_ri(alu, home.with_size(size), operand)?;
                return Ok(());
            }
            if self.flag_free
                && let Some(reg) = self.rw_reg(rn, false)?
            {
                self.addsub_imm_into(reg, operand, op, size)?;
                return Ok(());
            }
            if let Some(reg) = self.rw_reg(rn, is_64)? {
                // A host destination can be updated in place at the guest width even for a
                // 32-bit write: the 32-bit ALU write zero-extends, which is exactly the guest's
                // 32-bit write rule, so this form is safe where the memory form is not.
                let alu = if op.is_sub() { AluOp::Sub } else { AluOp::Add };
                self.asm.alu_ri(alu, reg.with_size(size), operand)?;
                return Ok(());
            }
            if is_64 && !self.flag_free {
                let mem = self.sp_aware_state_mem(rn);
                let alu = if op.is_sub() { AluOp::Sub } else { AluOp::Add };
                self.asm.alu_mi(alu, &mem, operand, Size::Q64)?;
                return Ok(());
            }
        }
        // A flag-free ADD/SUB between two different registers whose source already sits in a
        // host register (home or value-cache slot) is one three-operand `lea` into the
        // destination's home or slot (`add w8, w0, #1` -> `lea r11d, [rbx + 1]`), instead of a
        // copy, the ALU instruction and a copy into the slot. The 32-bit `lea` zero-extends,
        // which is the guest's W-register write rule, and it never touches EFLAGS.
        if self.config.template_shapes && !op.sets_flags() && rd != XZR && rd != rn {
            let source = if rn == XZR {
                self.sp_now()
            } else {
                self.read_reg(rn, Use::Plain)?
            };
            if let Some(source) = source {
                let disp = if op.is_sub() { -operand } else { operand } as i32;
                let dst = self.write_reg(rd);
                let work = dst.unwrap_or(SC0);
                self.asm
                    .lea(work.with_size(size), &Mem::base_disp(source, disp))?;
                if dst.is_none() {
                    self.spill(rd, SC0)?;
                }
                return Ok(());
            }
        }
        // Use the destination's home as the accumulator: load the source once into it and do
        // the ALU work in place, which removes the scratch copy at the end. No source aliases
        // the destination (the in-place rd == rn case is handled above), so this is safe.
        if rd != XZR
            && let Some(home) = self.home(rd)
        {
            if rn == XZR {
                self.load_sp(home, size)?;
            } else {
                self.load_for_op(home, rn, size)?;
            }
            self.addsub_imm_into(home, operand, op, size)?;
            return Ok(());
        }
        if rn == XZR {
            self.load_sp(SC0, size)?;
        } else {
            self.load_zr(SC0, rn, size)?;
        }
        self.addsub_imm_into(SC0, operand, op, size)?;
        if op.sets_flags() {
            self.writeback_zr(rd, SC0)
        } else {
            self.writeback_sp(rd, SC0)
        }
    }

    /// Apply an ADD/SUB immediate to dst, keeping the flag rules of the template.
    fn addsub_imm_into(
        &mut self,
        dst: HReg,
        operand: i64,
        op: AddSubOp,
        size: Size,
    ) -> Result<(), T1Error> {
        if op.is_sub() {
            if op.sets_flags() {
                self.asm.sub_ri(dst.with_size(size), operand)?;
            } else {
                // Flag-free: lea with a negative displacement, so guest flags survive.
                self.asm
                    .lea(dst.with_size(size), &Mem::base_disp(dst, -(operand as i32)))?;
            }
        } else if self.flag_free && !op.sets_flags() {
            self.asm
                .lea(dst.with_size(size), &Mem::base_disp(dst, operand as i32))?;
        } else {
            self.asm.add_ri(dst.with_size(size), operand)?;
        }
        Ok(())
    }

    fn emit_addsub_reg(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: Shift,
        op: AddSubOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let size = width(is_64);
        let alu = if op.is_sub() { AluOp::Sub } else { AluOp::Add };
        // `ADD Rd, XZR, Rm` is `mov Rd, Rm`, `SUB Rd, XZR, Rm` is `neg`, and a zero second
        // operand makes the instruction a copy of Rn.
        if self.config.template_shapes
            && let Some(mv) = addsub_move(op, rn, rm, shift)
        {
            return self.emit_move(rd, mv, is_64, false);
        }
        if self.flag_free
            || (self.config.template_shapes && addsub_reg_scaled_lea(rd, rn, rm, shift, op))
        {
            return self.emit_addsub_reg_flag_free(rd, rn, rm, shift, op.is_sub(), is_64);
        }
        if self.config.template_shapes
            && !op.is_sub()
            && rd == rm
            && rd != rn
            && rd != XZR
            && rn != XZR
            && shift.amount == 0
        {
            // Addition is commutative, flags included: `add x1, x2, x1` is the in-place add.
            return self.emit_addsub_reg(rd, rm, rn, shift, op, is_64);
        }
        if rd == XZR {
            // Register-form writes to 31 are discarded.
            if !op.sets_flags() {
                return Ok(());
            }
            if op.is_sub() && rn != XZR {
                // CMP: compare the guest register where it lives. An unshifted second operand
                // needs no register at all when the other side has one, so it folds into a
                // single cmp against the CpuState slot (or the home); only a shifted operand has
                // to be materialised first.
                if shift.amount == 0 && self.config.template_shapes {
                    match (
                        self.read_reg(rn, Use::Plain)?,
                        self.read_reg(rm, Use::Plain)?,
                    ) {
                        (Some(dst), Some(src)) => {
                            self.asm
                                .alu_rr(AluOp::Cmp, dst.with_size(size), src.with_size(size))?
                        }
                        (Some(dst), None) if rm == XZR => {
                            self.asm.alu_ri(AluOp::Cmp, dst.with_size(size), 0)?
                        }
                        (Some(dst), None) => {
                            self.asm
                                .alu_rm(AluOp::Cmp, dst.with_size(size), &self.state_mem(rm))?
                        }
                        (None, Some(src)) => {
                            self.asm
                                .alu_mr(AluOp::Cmp, &self.state_mem(rn), src.with_size(size))?
                        }
                        (None, None) if rm == XZR => {
                            self.asm.alu_mi(AluOp::Cmp, &self.state_mem(rn), 0, size)?
                        }
                        (None, None) => {
                            self.asm.mov_rm(SC0, &self.state_mem(rn))?;
                            self.asm.alu_rm(
                                AluOp::Cmp,
                                SC0.with_size(size),
                                &self.state_mem(rm),
                            )?;
                        }
                    }
                    return Ok(());
                }
                // A shifted operand has to be materialised before the compare.
                self.load_zr(SC1, rm, size)?;
                self.emit_shift(SC1, shift, is_64)?;
                self.cmp_guest(rn, SC1, size)?;
                return Ok(());
            }
            // CMN keeps add polarity (CF = carry), or CMP against XZR needs the zero operand.
            self.load_zr(SC0, rn, size)?;
            self.load_zr(SC1, rm, size)?;
            self.emit_shift(SC1, shift, is_64)?;
            if op.is_sub() {
                self.asm.sub_rr(SC0.with_size(size), SC1.with_size(size))?;
            } else {
                self.asm.add_rr(SC0.with_size(size), SC1.with_size(size))?;
            }
            return Ok(());
        }
        if rd == rn {
            if self.config.template_shapes && shift.amount == 0 {
                // Unshifted: the second operand folds straight into the in-place ALU, which
                // removes the scratch copy the shifted path needs.
                return self.alu_guest_inplace_reg(alu, rn, rm, size, is_64);
            }
            let home = self.home(rn);
            if home.is_some() || is_64 {
                // In-place add/sub: update the guest register where it lives.
                self.load_zr(SC1, rm, size)?;
                self.emit_shift(SC1, shift, is_64)?;
                if let Some(home) = home {
                    self.asm
                        .alu_rr(alu, home.with_size(size), SC1.with_size(size))?;
                } else {
                    self.alu_guest_inplace(alu, rn, SC1, size, is_64)?;
                }
                return Ok(());
            }
        }
        // Accumulate in the destination's home when it has one: one fewer copy at the end, and
        // the second operand is read before the home is written, so rd == rm is fine.
        if let Some(home) = self.home(rd) {
            if shift.amount == 0 {
                if rm == rd {
                    // The destination home is the second operand too: read its old value
                    // before the load below overwrites it.
                    self.load_zr(SC1, rm, size)?;
                    self.load_for_op(home, rn, size)?;
                    self.asm
                        .alu_rr(alu, home.with_size(size), SC1.with_size(size))?;
                    return Ok(());
                }
                self.load_for_op(home, rn, size)?;
                if rm == XZR {
                    self.asm.alu_ri(alu, home.with_size(size), 0)?;
                } else {
                    self.alu_guest(alu, home, rm, size)?;
                }
                return Ok(());
            }
            self.load_zr(SC1, rm, size)?;
            self.emit_shift(SC1, shift, is_64)?;
            self.load_for_op(home, rn, size)?;
            self.asm
                .alu_rr(alu, home.with_size(size), SC1.with_size(size))?;
            return Ok(());
        }
        if shift.amount == 0 && rd != rn {
            // Unshifted second operand: fold it into the ALU instruction.
            self.load_zr(SC0, rn, size)?;
            if rm == XZR {
                self.asm.alu_ri(alu, SC0.with_size(size), 0)?;
            } else {
                self.alu_guest(alu, SC0, rm, size)?;
            }
            return self.writeback_zr(rd, SC0);
        }
        self.load_zr(SC0, rn, size)?;
        self.load_zr(SC1, rm, size)?;
        self.emit_shift(SC1, shift, is_64)?;
        if op.is_sub() {
            self.asm.sub_rr(SC0.with_size(size), SC1.with_size(size))?;
        } else if op.sets_flags() {
            self.asm.add_rr(SC0.with_size(size), SC1.with_size(size))?;
        } else {
            // Flag-free add of two shifted registers.
            let mem = Mem::base(SC0).index(SC1, 1)?;
            self.asm.lea(SC0.with_size(size), &mem)?;
        }
        self.writeback_zr(rd, SC0)
    }

    /// ADD/SUB (shifted register) without touching EFLAGS, for the shapes
    /// [addsub_reg_flag_free] accepts: one `lea` for an add, `mov; not; lea` for a subtract.
    /// `ADC`/`ADCS`/`SBC`/`SBCS`: x86 `adc`/`sbb` with the guest carry in CF.
    ///
    /// The caller has installed the guest flags in EFLAGS (`require_flags`); the producer's
    /// polarity decides how CF is adjusted. `adc` wants `CF = C` (add polarity) and leaves
    /// add-polarity flags; `sbb` computes `rn - rm - CF`, which is `rn + !rm + C` when
    /// `CF = !C` (sub polarity), and leaves sub-polarity flags. N, Z and V match the Arm
    /// definitions in both cases, at 32 or 64 bits.
    fn emit_add_sub_carry(
        &mut self,
        inst: &Inst,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        op: AddSubOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let size = width(is_64);
        let sub = op.is_sub();
        // Operand loads are plain `mov`s, which leave EFLAGS intact.
        self.load_zr(SC0, rn, size)?;
        self.load_zr(SC1, rm, size)?;
        let kind = match self.flags {
            Flags::Eflags(kind) => kind,
            // require_flags restores in sub polarity; anything else is a caller bug.
            _ => return Err(unsupported(inst)),
        };
        match (kind, sub) {
            (FlagKind::Add, false) | (FlagKind::Sub, true) => {}
            (FlagKind::Sub, false) | (FlagKind::Add, true) => self.asm.raw(CMC)?,
            // Logic producers leave CF = 0 with Arm C = 0: already add polarity; a borrow
            // of one is C = 0 in sub polarity.
            (FlagKind::Logic, false) => {}
            (FlagKind::Logic, true) => self.asm.raw(STC)?,
        }
        let alu = if sub { AluOp::Sbb } else { AluOp::Adc };
        self.asm
            .alu_rr(alu, SC0.with_size(size), SC1.with_size(size))?;
        // A 32-bit adc/sbb zero-extends the destination, which is the guest's rule.
        self.writeback_zr(rd, SC0)
    }

    fn emit_addsub_reg_flag_free(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: Shift,
        sub: bool,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let size = width(is_64);
        let index = if sub {
            // rn - rm = rn + !rm + 1, and `not` leaves EFLAGS alone.
            self.load_zr(SC1, rm, size)?;
            self.asm.not_r(SC1.with_size(size))?;
            SC1
        } else {
            match self.read_reg(rm, Use::Plain)? {
                Some(reg) => reg,
                None => {
                    self.asm.mov_rm(SC1.with_size(size), &self.state_mem(rm))?;
                    SC1
                }
            }
        };
        let base = match self.read_reg(rn, Use::Plain)? {
            Some(reg) => reg,
            None => {
                self.asm.mov_rm(SC0.with_size(size), &self.state_mem(rn))?;
                SC0
            }
        };
        let scale = if sub { 1 } else { 1u8 << shift.amount };
        let mem = Mem::base(base).index(index, scale)?.disp(i32::from(sub));
        // The 32-bit `lea` truncates the sum and zero-extends it, which is the guest's rule.
        if let Some(home) = self.home(rd) {
            self.asm.lea(home.with_size(size), &mem)?;
            return Ok(());
        }
        self.asm.lea(SC0.with_size(size), &mem)?;
        self.writeback_zr(rd, SC0)
    }

    fn emit_logical_imm(
        &mut self,
        rd: Reg,
        rn: Reg,
        imm: u64,
        op: LogicalOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let size = width(is_64);
        let full = if is_64 { imm } else { imm & 0xffff_ffff };
        let rhs = if op.inverts_rhs() {
            !full & width_mask(is_64)
        } else {
            full
        };
        // `mov Rd, #imm` (ORR with XZR): materialise the constant, flag-free. Rd = 31 is SP for
        // this encoding and keeps the generic path.
        if self.config.template_shapes && op == LogicalOp::Orr && rn == XZR && rd != XZR {
            if let Some(home) = self.write_reg(rd) {
                self.asm.mov_ri(home, rhs as i64)?;
            } else {
                self.asm.mov_ri(SC0, rhs as i64)?;
                self.writeback_zr(rd, SC0)?;
            }
            return Ok(());
        }
        if let Some(imm32) = logical_imm32(rhs, is_64) {
            // TST/BICS with no destination: test the guest register where it lives.
            if rd == XZR && op.sets_flags() && rn != XZR {
                if let Some(reg) = self.read_reg(rn, Use::Plain)? {
                    self.asm.test_ri(reg.with_size(size), imm32)?;
                } else {
                    self.asm.test_mi(&self.state_mem(rn), imm32, size)?;
                }
                return Ok(());
            }
            // An in-place logical op with an encodable immediate.
            if rd == rn && rd != XZR {
                if let Some(home) = self.home(rn) {
                    self.asm
                        .alu_ri(logical_alu(op), home.with_size(size), imm32)?;
                    return Ok(());
                }
                if let Some(reg) = self.rw_reg(rn, is_64)? {
                    self.asm
                        .alu_ri(logical_alu(op), reg.with_size(size), imm32)?;
                    return Ok(());
                }
                if is_64 {
                    self.asm
                        .alu_mi(logical_alu(op), &self.state_mem(rn), imm32, Size::Q64)?;
                    return Ok(());
                }
            }
        }
        // Accumulate in the destination's home where it has one.
        if let Some(home) = self.home(rd) {
            self.load_for_op(home, rn, size)?;
            if is_64 {
                self.asm.mov_ri(SC1, rhs as i64)?;
                self.logical_rr(op, home, SC1, size)?;
            } else {
                self.logical_ri(op, home, rhs as i64)?;
            }
            return Ok(());
        }
        self.load_zr(SC0, rn, size)?;
        if is_64 {
            self.asm.mov_ri(SC1, rhs as i64)?;
            self.logical_rr(op, SC0, SC1, size)?;
        } else {
            self.logical_ri(op, SC0, rhs as i64)?;
        }
        // Rd = 31 is SP for AND/ORR/EOR (immediate) (`and sp, x9, #~0x7f` aligns a frame)
        // and XZR only for ANDS.
        if op.sets_flags() {
            self.writeback_zr(rd, SC0)
        } else {
            self.writeback_sp(rd, SC0)
        }
    }

    fn emit_logical_reg(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        shift: Shift,
        op: LogicalOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let size = width(is_64);
        // `ORR Rd, XZR, Rm` is the assembler's `mov`; AND/BIC with an XZR operand is zero and
        // ORN/EON with one is a complement. Emit the copy instead of zero/or/store.
        if self.config.template_shapes
            && let Some(mv) = logical_move(op, rn, rm, shift)
        {
            return self.emit_move(rd, mv, is_64, false);
        }
        if self.config.template_shapes
            && rd == rm
            && rd != rn
            && rd != XZR
            && shift.amount == 0
            && !op.inverts_rhs()
        {
            // AND/ORR/EOR (and ANDS) are commutative: `eor w1, w8, w1` is the in-place
            // `xor r1, r8`, not a copy of the old w1, a load of w8 and the op.
            return self.emit_logical_reg(rd, rm, rn, shift, op, is_64);
        }
        if rd == XZR {
            // Register-form writes to 31 are discarded; TST/BICS still sets the flags.
            if !op.sets_flags() || rn == XZR {
                return Ok(());
            }
            self.load_zr(SC1, rm, size)?;
            self.emit_shift(SC1, shift, is_64)?;
            if op.inverts_rhs() {
                self.asm.not_r(SC1.with_size(size))?;
            }
            self.test_guest(rn, SC1, size)?;
            return Ok(());
        }
        if rd == rn {
            if self.config.template_shapes && shift.amount == 0 && !op.inverts_rhs() {
                // Unshifted and uninverted: fold the second operand into the in-place ALU.
                return self.alu_guest_inplace_reg(logical_alu(op), rn, rm, size, is_64);
            }
            let home = self.home(rn);
            if home.is_some() || is_64 || (self.vc_live && self.values.holds(rn)) {
                // In-place logical op: update the guest register where it lives.
                self.load_zr(SC1, rm, size)?;
                self.emit_shift(SC1, shift, is_64)?;
                if op.inverts_rhs() {
                    self.asm.not_r(SC1.with_size(size))?;
                }
                if let Some(home) = home {
                    self.asm
                        .alu_rr(logical_alu(op), home.with_size(size), SC1.with_size(size))?;
                } else {
                    self.alu_guest_inplace(logical_alu(op), rn, SC1, size, is_64)?;
                }
                return Ok(());
            }
        }
        // Accumulate in the destination's home: the second operand is read before the home is
        // written, so rd == rm is fine once its old value is in SC1.
        if let Some(home) = self.home(rd) {
            if shift.amount == 0 && !op.inverts_rhs() {
                if rm == rd {
                    self.load_zr(SC1, rm, size)?;
                    self.load_for_op(home, rn, size)?;
                    self.asm
                        .alu_rr(logical_alu(op), home.with_size(size), SC1.with_size(size))?;
                    return Ok(());
                }
                self.load_for_op(home, rn, size)?;
                if rm == XZR {
                    self.asm.alu_ri(logical_alu(op), home.with_size(size), 0)?;
                } else {
                    self.alu_guest(logical_alu(op), home, rm, size)?;
                }
                return Ok(());
            }
            self.load_zr(SC1, rm, size)?;
            self.emit_shift(SC1, shift, is_64)?;
            if op.inverts_rhs() {
                self.asm.not_r(SC1.with_size(size))?;
            }
            self.load_for_op(home, rn, size)?;
            self.asm
                .alu_rr(logical_alu(op), home.with_size(size), SC1.with_size(size))?;
            return Ok(());
        }
        if shift.amount == 0 && !op.inverts_rhs() && rd != rn {
            // Unshifted, uninverted second operand: fold it into the ALU instruction.
            self.load_zr(SC0, rn, size)?;
            if rm == XZR {
                self.asm.alu_ri(logical_alu(op), SC0.with_size(size), 0)?;
            } else {
                self.alu_guest(logical_alu(op), SC0, rm, size)?;
            }
            return self.writeback_zr(rd, SC0);
        }
        self.load_zr(SC0, rn, size)?;
        self.load_zr(SC1, rm, size)?;
        self.emit_shift(SC1, shift, is_64)?;
        if op.inverts_rhs() {
            self.asm.not_r(SC1.with_size(size))?;
        }
        self.logical_rr(op, SC0, SC1, size)?;
        self.writeback_zr(rd, SC0)
    }

    /// Emit `rd = <move>`, with the guest write rules (a 32-bit write zero-extends).
    ///
    /// `rd_sp` says guest 31 names SP instead of XZR in the destination position, which is the
    /// ADD/SUB immediate form with S = 0. Every shape is split into "materialise the value in a
    /// host register" and "store it", so the addressing rules are shared:
    ///
    /// * a mapped destination accumulates in its home;
    /// * an unmapped destination is left in `SC0` and written back with one 8-byte store, which
    ///   is what makes a 32-bit result zero-extend correctly;
    /// * a copy between two unmapped registers is `mov rax, [STATE+rm]; mov [STATE+rd], rax`,
    ///   one instruction fewer than the generic zero/or/store template and two fewer when the
    ///   source has a home.
    fn emit_move(&mut self, rd: Reg, mv: Move, is_64: bool, rd_sp: bool) -> Result<(), T1Error> {
        let size = width(is_64);
        // A move whose source is its destination only has to apply the operation in place; the
        // copy half is the identity, but a 32-bit write still has to clear the upper half.
        if !(rd_sp && rd == XZR) && mv.source() == Some(rd) {
            return self.emit_move_in_place(rd, mv, is_64);
        }
        if mv == Move::CopySp && rd_sp && rd == XZR {
            // `add sp, sp, #0`: nothing to do.
            return Ok(());
        }
        let dest = if rd_sp && rd == XZR {
            MoveDest::Sp
        } else if rd == XZR {
            return Ok(());
        } else if let Some(home) = self.write_reg(rd) {
            MoveDest::Home(home)
        } else {
            MoveDest::Memory(x_mem(rd))
        };
        // A 64-bit copy from a register that has a host home into one that lives in `CpuState`
        // is a single store.
        if let MoveDest::Memory(mem) = dest
            && is_64
        {
            let source = match mv {
                Move::Copy(src) if src != XZR => self.read_reg(src, Use::Plain)?,
                Move::CopySp => self.sp_now(),
                _ => None,
            };
            if let Some(source) = source {
                self.asm.mov_mr(&mem, source)?;
                return Ok(());
            }
        }
        let work = match dest {
            MoveDest::Home(host) => host,
            MoveDest::Memory(_) | MoveDest::Sp => SC0,
        };
        match mv {
            Move::Copy(src) => self.load_guest_into(work, src, size)?,
            Move::CopySp => self.load_sp(work, size)?,
            Move::Zero => self.asm.mov_ri(work.with_size(Size::D32), 0)?,
            Move::Ones => {
                if is_64 {
                    self.asm.mov_ri(work, -1)?;
                } else {
                    self.asm
                        .mov_ri(work.with_size(Size::D32), i64::from(u32::MAX))?;
                }
            }
            Move::Shift { src, shift } => {
                self.load_guest_into(work, src, size)?;
                self.emit_shift(work, shift, is_64)?;
            }
            Move::Not { src, shift } => {
                self.load_guest_into(work, src, size)?;
                self.emit_shift(work, shift, is_64)?;
                self.asm.not_r(work.with_size(size))?;
            }
            Move::Neg { src, shift } => {
                self.load_guest_into(work, src, size)?;
                self.emit_shift(work, shift, is_64)?;
                self.asm.neg_r(work.with_size(size))?;
            }
        }
        match dest {
            MoveDest::Home(_) => {}
            MoveDest::Memory(mem) => self.asm.mov_mr(&mem, work)?,
            MoveDest::Sp => self.store_sp(work)?,
        }
        Ok(())
    }

    /// Emit a move whose source and destination are the same guest register.
    ///
    /// A 64-bit copy is the identity; a 32-bit copy only has to clear the upper half, which is
    /// one 4-byte store to `CpuState` for an unmapped register and a self `mov` for a home.
    fn emit_move_in_place(&mut self, rd: Reg, mv: Move, is_64: bool) -> Result<(), T1Error> {
        let size = width(is_64);
        let host = self.home(rd).or_else(|| self.update_slot(rd));
        match mv {
            Move::Copy(_) if is_64 => {}
            Move::Copy(_) => {
                if let Some(host) = host {
                    // A 32-bit write zeroes the upper half; a home or cache slot is the guest
                    // value, so the self-move both truncates and records the change.
                    self.values.mark_dirty(rd);
                    self.asm
                        .mov_rr(host.with_size(Size::D32), host.with_size(Size::D32))?;
                } else {
                    // Only the upper half changes, so one 4-byte zero store is enough.
                    self.asm.mov_mi(&x_hi_mem(rd), 0, Size::D32)?;
                }
            }
            Move::Zero | Move::Ones => {
                let imm = if matches!(mv, Move::Ones) {
                    if is_64 { -1 } else { i64::from(u32::MAX) }
                } else {
                    0
                };
                match host {
                    Some(host) => {
                        self.values.mark_dirty(rd);
                        if is_64 {
                            self.asm.mov_ri(host, imm)?;
                        } else {
                            self.asm.mov_ri(host.with_size(Size::D32), imm)?;
                        }
                    }
                    None if is_64 => self.asm.mov_mi(&self.state_mem(rd), imm, Size::Q64)?,
                    None => {
                        self.asm.mov_ri(SC0.with_size(Size::D32), imm)?;
                        self.spill(rd, SC0)?;
                    }
                }
            }
            Move::Shift { shift, .. } | Move::Not { shift, .. } | Move::Neg { shift, .. } => {
                let complement = matches!(mv, Move::Not { .. });
                let negate = matches!(mv, Move::Neg { .. });
                match host {
                    Some(host) => {
                        self.values.mark_dirty(rd);
                        self.emit_shift(host, shift, is_64)?;
                        if complement {
                            self.asm.not_r(host.with_size(size))?;
                        }
                        if negate {
                            self.asm.neg_r(host.with_size(size))?;
                        }
                    }
                    None => {
                        self.load_zr(SC0, rd, size)?;
                        self.emit_shift(SC0, shift, is_64)?;
                        if complement {
                            self.asm.not_r(SC0.with_size(size))?;
                        }
                        if negate {
                            self.asm.neg_r(SC0.with_size(size))?;
                        }
                        self.spill(rd, SC0)?;
                    }
                }
            }
            // `CopySp` can never name `rd` as its source.
            Move::CopySp => {}
        }
        Ok(())
    }

    /// Load guest `src` into `dst` at the guest width, zero-extending a 32-bit value.
    fn load_guest_into(&mut self, dst: HReg, src: Reg, size: Size) -> Result<(), T1Error> {
        if src == XZR {
            self.asm.mov_ri(dst.with_size(Size::D32), 0)?;
        } else if let Some(reg) = self.read_reg(src, Use::Plain)? {
            // A 32-bit self-move is the guest's zero-extension even when the value is already
            // in the destination register; a 64-bit one would be a no-op.
            if reg != dst || size == Size::D32 {
                self.asm.mov_rr(dst.with_size(size), reg.with_size(size))?;
            }
        } else {
            self.asm.mov_rm(dst.with_size(size), &self.state_mem(src))?;
        }
        Ok(())
    }

    fn emit_move_wide(
        &mut self,
        rd: Reg,
        imm16: u16,
        shift: u8,
        op: MoveWideOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        if rd == XZR {
            return Ok(());
        }
        let size = width(is_64);
        let mask = width_mask(is_64);
        let placed = (u64::from(imm16) << shift) & mask;
        if self.config.template_shapes && op != MoveWideOp::MovK {
            // `mov x3, #lo; movk x3, #hi, lsl #16; ...`: fold the MOVKs that follow on the
            // same register into one constant. Nothing can observe the partial values: the run
            // has no branch, no landing and no instruction that can fault.
            let mut value = if op == MoveWideOp::MovZ {
                placed
            } else {
                !placed & mask
            };
            let mut end = self.index + 1;
            while let Some(next) = self.insts.get(end)
                && let Op::MoveWide {
                    rd: next_rd,
                    imm16: next_imm,
                    shift: next_shift,
                    op: MoveWideOp::MovK,
                    is_64: next_64,
                } = next.op
                && next_rd == rd
                && next_64 == is_64
                && !self.joins_at(end)
                && !self.hops.iter().any(|hop| hop.land == end)
                && self
                    .pending_skip
                    .as_ref()
                    .is_none_or(|skip| skip.skipped + 1 != end && skip.skipped != end)
            {
                let clear = !(0xffffu64 << next_shift) & mask;
                value = (value & clear) | ((u64::from(next_imm) << next_shift) & mask);
                end += 1;
            }
            self.movk_fold_end = end;
            if let Some(home) = self.write_reg(rd) {
                self.asm.mov_ri(home, value as i64)?;
                return Ok(());
            }
            self.asm.mov_ri(SC0, value as i64)?;
            return self.writeback_zr(rd, SC0);
        }
        match op {
            MoveWideOp::MovZ => self.asm.mov_ri(SC0.with_size(size), placed as i64)?,
            MoveWideOp::MovN => self
                .asm
                .mov_ri(SC0.with_size(size), (!placed & mask) as i64)?,
            MoveWideOp::MovK => {
                self.load_zr(SC0, rd, size)?;
                let clear = !(0xffffu64 << shift) & mask;
                if is_64 {
                    self.asm.mov_ri(SC1, clear as i64)?;
                    self.asm.and_rr(SC0, SC1)?;
                } else {
                    self.asm.and_ri(SC0.with_size(Size::D32), clear as i64)?;
                }
                self.asm.mov_ri(SC1.with_size(size), placed as i64)?;
                self.asm.or_rr(SC0.with_size(size), SC1.with_size(size))?;
            }
        }
        self.writeback_zr(rd, SC0)?;
        Ok(())
    }

    fn emit_cond_select(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        cond: Cond,
        op: CondSelectOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        if rd == XZR {
            return Ok(());
        }
        let size = width(is_64);
        let Some(cc) = x86_cc(cond) else {
            // AL/NV: the condition is always true, so the result is rn (XZR included).
            self.load_zr(SC0, rn, size)?;
            self.writeback_zr(rd, SC0)?;
            return Ok(());
        };
        if self.config.template_shapes && op == CondSelectOp::Csel && rm == rd && rn != rd {
            // `csel x0, xzr, x0, cc` keeps x0 unless the condition holds: select the other way
            // round, so the destination stays put and only rn is loaded for the `cmov`.
            return self.emit_cond_select(rd, rm, rn, cond.invert(), op, is_64);
        }
        // The condition that selects the *transformed* rm is the complement of cc. cond is
        // neither AL nor NV here, so the complement always maps.
        let cc_else = x86_cc(cond.invert()).unwrap_or(cc);
        // CSET (`csinc rd, xzr, xzr, cond`) and CSETM (`csinv`): the value is the complement
        // of the condition, so it is one `setcc` and a `movzx` (plus a flag-free `lea` for the
        // all-ones form) instead of two constants and a `cmov`.
        if self.config.template_shapes
            && rn == XZR
            && rm == XZR
            && matches!(op, CondSelectOp::Csinc | CondSelectOp::Csinv)
        {
            let dst = self.home(rd).unwrap_or(SC0);
            if op == CondSelectOp::Csinc {
                self.asm.setcc(cc_else, HReg::AL)?;
                self.asm.movzx_rr(dst.with_size(Size::D32), HReg::AL)?;
            } else {
                self.asm.setcc(cc, HReg::AL)?;
                self.asm.movzx_rr(dst.with_size(Size::D32), HReg::AL)?;
                self.asm
                    .lea(dst.with_size(size), &Mem::base_disp(dst, -1))?;
            }
            if self.home(rd).is_none() {
                self.writeback_zr(rd, SC0)?;
            }
            return Ok(());
        }
        match op {
            CondSelectOp::Csel
            | CondSelectOp::Csinc
            | CondSelectOp::Csinv
            | CondSelectOp::Csneg => {
                // Only flag-free host forms, so cmov still sees the guest flags: CSNEG's
                // negation is `not; lea +1` rather than `neg`.
                self.load_zr(SC0, rm, size)?;
                match op {
                    CondSelectOp::Csinc => {
                        self.asm.lea(SC0.with_size(size), &Mem::base_disp(SC0, 1))?
                    }
                    CondSelectOp::Csinv => self.asm.not_r(SC0.with_size(size))?,
                    CondSelectOp::Csneg => {
                        self.asm.not_r(SC0.with_size(size))?;
                        self.asm.lea(SC0.with_size(size), &Mem::base_disp(SC0, 1))?;
                    }
                    CondSelectOp::Csel => {}
                }
                if let Some(home) = self.home(rd) {
                    // home = cond ? rn : transformed_rm, keeping the transformed rm in SC0.
                    if rn != rd {
                        self.load_zr(home, rn, size)?;
                    }
                    self.asm
                        .cmovcc(cc_else, home.with_size(size), SC0.with_size(size))?;
                    return Ok(());
                }
                self.load_zr(SC1, rn, size)?;
                self.asm
                    .cmovcc(cc_else, SC1.with_size(size), SC0.with_size(size))?;
                self.writeback_zr(rd, SC1)?;
            }
        }
        Ok(())
    }

    // ------------------------------------------------------ conditional compare

    /// CCMP/CCMN: set the flags from a comparison when `cond` holds, otherwise from the
    /// instruction's constant NZCV. Branchless, as the design requires (a branch would leak
    /// the data-dependent condition into the timing).
    ///
    /// The comparison flags are captured with `lahf`/`seto`, the condition with `setcc`, and
    /// the constant is selected with `cmov`; the result is installed with `sahf` (and OF with
    /// `add al, 0x7f`). The constant's
    /// carry polarity follows the producer kind (CCMP is sub polarity, CCMN is add polarity),
    /// so the block's flag bookkeeping stays consistent on both paths.
    #[allow(clippy::too_many_arguments)]
    fn emit_cond_compare(
        &mut self,
        inst: &Inst,
        rn: Reg,
        rm: Reg,
        imm: u8,
        cond: Cond,
        nzcv: u8,
        is_imm: bool,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let size = width(is_64);
        // The shared Op has no CCMP/CCMN discriminator; the encoding's bit 30 is 1 for the
        // subtract form, exactly as T0 reads it.
        let add = inst.word != 0 && inst.word & 0x4000_0000 == 0;
        let alu = if add { AluOp::Add } else { AluOp::Sub };
        // The condition reads the flags produced by the *previous* instruction, so capture it
        // before the comparison below overwrites EFLAGS.
        let image = flag_image(nzcv, add);
        let Some(cc) = x86_cc(cond) else {
            // AL and NV both mean "always take the comparison" in the shared condition
            // contract (NV is not "never" in AArch64), which is also how B.cond and CSEL are
            // lowered here.
            return self.emit_ccmp_compare(add, alu, rn, rm, imm, is_imm, size);
        };
        if self.ccmp_fuse
            && let Some(next) = self.insts.get(self.index + 1)
            && let Op::CondBranch { cond: taken, .. } = next.op
            && let Some(taken_cc) = x86_cc(taken)
        {
            // CCMP + B.cond (see [Compiler::ccmp_branch_fusable]): the branch is taken when
            // `cond && taken(compare)`, or `!cond && taken(constant)` where the constant's
            // answer is known now. Still branchless: two `setcc` bytes combined into ZF.
            let constant = cond_holds(taken, nzcv);
            let first = if constant {
                x86_cc(invert_cond(cond)).ok_or_else(|| unsupported(inst))?
            } else {
                cc
            };
            self.asm.setcc(first, HReg::DL)?;
            self.emit_ccmp_compare(add, alu, rn, rm, imm, is_imm, size)?;
            self.asm.setcc(taken_cc, HReg::AL)?;
            let combine = if constant { AluOp::Or } else { AluOp::And };
            self.asm.alu_rr(combine, HReg::AL, HReg::DL)?;
            return Ok(());
        }
        // RDX carries the captured condition; the comparison uses RAX/RCX.
        self.asm.setcc(cc, HReg::DL)?;
        self.asm.movzx_rr(HReg::EDX, HReg::DL)?;
        self.emit_ccmp_compare(add, alu, rn, rm, imm, is_imm, size)?;
        // Select between the comparison's flags and the constant without `popfq` (microcoded
        // and slow): sample SF/ZF/CF with `lahf` and OF with `seto`, pick with `cmov`, then
        // reinstall OF with `add al, 0x7f` (overflows exactly when al == 1) and the rest with
        // `sahf`, which leaves OF alone.
        let packed = ((image & 0xd5) << 8) | ((image >> 11) & 1);
        self.asm.raw(LAHF)?;
        self.asm.setcc(X86Cond::O, HReg::AL)?;
        self.asm.mov_ri(SC1.with_size(Size::D32), packed as i64)?;
        self.asm.test_rr(HReg::EDX, HReg::EDX)?;
        self.asm.cmovcc(
            X86Cond::E,
            SC0.with_size(Size::D32),
            SC1.with_size(Size::D32),
        )?;
        self.asm.raw(ADD_AL_7F)?;
        self.asm.raw(SAHF)?;
        Ok(())
    }

    /// The comparison half of CCMP/CCMN: set EFLAGS from rn +/- operand, writing no register.
    #[allow(clippy::too_many_arguments)]
    fn emit_ccmp_compare(
        &mut self,
        add: bool,
        alu: AluOp,
        rn: Reg,
        rm: Reg,
        imm: u8,
        is_imm: bool,
        size: Size,
    ) -> Result<(), T1Error> {
        if is_imm {
            self.load_zr(SC0, rn, size)?;
            self.asm.alu_ri(alu, SC0.with_size(size), i64::from(imm))?;
        } else if !add && rn != XZR && rm != XZR {
            self.load_zr(SC1, rm, size)?;
            self.cmp_guest(rn, SC1, size)?;
        } else {
            self.load_zr(SC0, rn, size)?;
            self.load_zr(SC1, rm, size)?;
            self.asm
                .alu_rr(alu, SC0.with_size(size), SC1.with_size(size))?;
        }
        Ok(())
    }

    // ------------------------------------------------------------- bitfield

    /// SBFM/UBFM/BFM, including their aliases (LSL/LSR/ASR immediate, UBFX/SBFX, SBFIZ/UBFIZ,
    /// SXTB/SXTH/SXTW, UXTB/UXTH, BFI/BFXIL).
    ///
    /// The decoder stores `lsb` = immr and `width` = imms + 1, while the architectural rule
    /// splits on immr <= imms, so this mirrors the T0 helper exactly: the same case split, the
    /// same masks, and the same 32-bit zero-extension of the result.
    ///
    /// The emitted sequence is the shortest x86 form the encoding allows (see
    /// [bitfield_shape] for the classification):
    ///
    /// * an in-place operation (`Rd == Rn`) whose destination has a home updates that home
    ///   directly, so `lsr w3, w3, #1` is one `shr r14d, 1`;
    /// * the `immr == 0` extend aliases are one `movzx`/`movsx`/`movsxd`, read straight from
    ///   the guest register's `CpuState` slot when it has no home. They leave EFLAGS alone, so a
    ///   live guest flag value does not need a `pushfq`/`popfq` around them;
    /// * `UBFX`/`LSR` is at most `shr` plus a one-instruction mask, and a field that reaches the
    ///   top of the register needs no mask at all because the shift already zeroes above it;
    /// * `SBFX`/`ASR` is `sar` alone for a field that reaches the top, otherwise the
    ///   `shl`/`sar` pair that puts the field's sign bit at the top and brings it back;
    /// * `LSL` (`UBFIZ` with the field at the top) is a single `shl`; other `UBFIZ` shapes are
    ///   `and` plus `shl` and `SBFIZ` is the `shl`/`sar` pair that masks, places and
    ///   sign-extends in two instructions;
    /// * `BFI`/`BFXIL` clear the destination field and `or` the extracted one in, with one
    ///   instruction fewer when the field reaches either end of the register.
    ///
    /// `W` forms work at 32 bits throughout, which is both the architecturally correct
    /// zero-extension and one instruction cheaper than a 64-bit result plus an explicit mask.
    fn emit_bitfield(
        &mut self,
        rd: Reg,
        rn: Reg,
        lsb: u8,
        width: u8,
        op: BitfieldOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let bits = if is_64 { 64u32 } else { 32u32 };
        let imms = u32::from(width).saturating_sub(1);
        match bitfield_shape(rd, rn, lsb, width, op, is_64) {
            BitfieldShape::Discard => Ok(()),
            BitfieldShape::Copy => {
                let size = if is_64 { Size::Q64 } else { Size::D32 };
                self.emit_bitfield_copy(rd, rn, size)
            }
            BitfieldShape::Extend(kind) => self.emit_bitfield_extend(rd, rn, kind, is_64),
            BitfieldShape::Generic => {
                if imms >= bits || u32::from(lsb) >= bits {
                    // An out-of-range encoding leaves the destination alone; the generic
                    // template already reproduces that (and is unreachable for valid words).
                    return self.emit_bitfield_generic(rd, rn, lsb, width, op, is_64);
                }
                if op == BitfieldOp::Bfm {
                    let immr = u32::from(lsb);
                    let top = imms >= immr;
                    let field_width = if top { imms - immr + 1 } else { imms + 1 };
                    return self.emit_bitfield_insert(rd, rn, immr, field_width, top, is_64);
                }
                self.emit_bitfield_move(rd, rn, lsb, width, op, is_64)
            }
        }
    }

    /// The pre-change bitfield template: the generic shift/mask/or chain.
    ///
    /// Used by the [`T1Config::template_shapes`] kill switch (so turning it off reproduces the
    /// generated code exactly) and for out-of-range encodings, which the minimal paths do not
    /// model.
    fn emit_bitfield_generic(
        &mut self,
        rd: Reg,
        rn: Reg,
        lsb: u8,
        width: u8,
        op: BitfieldOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let bits = if is_64 { 64u32 } else { 32u32 };
        let imms = u32::from(width).saturating_sub(1);
        let immr = u32::from(lsb);
        // Mirror the T0 guard: an out-of-range field leaves the destination unchanged, which a
        // write to XZR makes invisible.
        if imms >= bits || immr >= bits || (op == BitfieldOp::Bfm && rd == XZR) {
            return Ok(());
        }
        let mask = width_mask(is_64);
        self.load_zr(SC0, rn, Size::Q64)?;
        if imms >= immr {
            // BFXIL (BFM), UBFX (UBFM) and the SBFX forms: field = src[immr +: imms - immr + 1].
            let field_width = imms - immr + 1;
            if immr != 0 {
                self.asm
                    .shift_r(ShiftOp::Shr, SC0, ShiftCount::Imm(immr as u8))?;
            }
            self.mask_register(SC0, ones(field_width), is_64)?;
            match op {
                BitfieldOp::Ubfm => {}
                BitfieldOp::Sbfm => self.sign_extend_register(SC0, u64::from(field_width))?,
                BitfieldOp::Bfm => {
                    // Keep the destination's other bits.
                    self.load_zr(SC1, rd, Size::Q64)?;
                    self.clear_register(SC1, ones(field_width), is_64)?;
                    self.asm.or_rr(SC1, SC0)?;
                    self.writeback_zr(rd, SC1)?;
                    return Ok(());
                }
            }
        } else {
            // BFI (BFM), UBFIZ (UBFM) and LSL immediate: the field goes in at bits
            // (bits - immr) and is imms + 1 wide.
            let place = bits - immr;
            let field_width = imms + 1;
            self.mask_register(SC0, ones(field_width), is_64)?;
            if place != 0 {
                self.asm
                    .shift_r(ShiftOp::Shl, SC0, ShiftCount::Imm(place as u8))?;
            }
            match op {
                BitfieldOp::Ubfm => {}
                BitfieldOp::Sbfm => {
                    self.sign_extend_register(SC0, u64::from(field_width + place))?
                }
                BitfieldOp::Bfm => {
                    self.load_zr(SC1, rd, Size::Q64)?;
                    self.clear_register(SC1, ones(field_width) << place, is_64)?;
                    self.asm.or_rr(SC1, SC0)?;
                    self.writeback_zr(rd, SC1)?;
                    return Ok(());
                }
            }
        }
        if !is_64 {
            // A 32-bit write zero-extends the register.
            self.asm.and_ri(HReg::EAX, 0xffff_ffffu32 as i64)?;
        }
        let _ = mask;
        self.writeback_zr(rd, SC0)
    }

    /// Copy the source into the destination (a bitfield that reduces to a 'mov').
    ///
    /// A W-form write zeroes the upper half of the destination even when the value does not
    /// change, which is observable in the architectural register file (and therefore in a
    /// differential comparison against T0), so the in-place 32-bit case is one 32-bit self-move
    /// rather than nothing.
    fn emit_bitfield_copy(&mut self, rd: Reg, rn: Reg, size: Size) -> Result<(), T1Error> {
        if rd == rn {
            if size == Size::Q64 {
                return Ok(());
            }
            if let Some(home) = self.home(rd) {
                self.asm
                    .mov_rr(home.with_size(Size::D32), home.with_size(Size::D32))?;
                return Ok(());
            }
            self.load_zr(SC0, rn, Size::D32)?;
            return self.writeback_zr(rd, SC0);
        }
        if let Some(home) = self.home(rd) {
            return self.load_zr(home, rn, size);
        }
        self.load_zr(SC0, rn, size)?;
        self.writeback_zr(rd, SC0)
    }

    /// One x86 extend for the 'immr == 0' aliases: UXTB/UXTH/UXTW, SXTB/SXTH/SXTW.
    ///
    /// The source is read straight out of its CpuState slot when it has no home, and the
    /// destination is written in place when it has one, so the common case is one instruction.
    /// movzx/movsx/movsxd leave EFLAGS alone, which is why these shapes do not need the
    /// flag-protection pair even when the guest flags are live.
    fn emit_bitfield_extend(
        &mut self,
        rd: Reg,
        rn: Reg,
        kind: BitfieldExtend,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let target = self.home(rd).unwrap_or(SC0);
        let store_back = self.home(rd).is_none();
        let dst32 = target.with_size(Size::D32);
        if rn == XZR {
            self.asm.mov_ri(dst32, 0)?;
        } else {
            let src_home = self.home(rn);
            match kind {
                BitfieldExtend::Zero(width) => {
                    if width == 32 {
                        match src_home {
                            Some(home) => self.asm.mov_rr(dst32, home.with_size(Size::D32))?,
                            None => self.asm.mov_rm(dst32, &self.state_mem(rn))?,
                        }
                    } else {
                        let src_size = if width == 8 { Size::B8 } else { Size::W16 };
                        match src_home {
                            Some(home) => self.asm.movzx_rr(dst32, home.with_size(src_size))?,
                            None => self.asm.movzx_rm(dst32, &self.state_mem(rn), src_size)?,
                        }
                    }
                }
                BitfieldExtend::Sign(width) => {
                    let dst_size = if is_64 { Size::Q64 } else { Size::D32 };
                    if width == 32 {
                        // Only the X form reaches here (SXTW): sign-extend into 64 bits.
                        match src_home {
                            Some(home) => self.asm.movsxd_rr(
                                target.with_size(Size::Q64),
                                home.with_size(Size::D32),
                            )?,
                            None => self
                                .asm
                                .movsxd_rm(target.with_size(Size::Q64), &self.state_mem(rn))?,
                        }
                    } else {
                        let src_size = if width == 8 { Size::B8 } else { Size::W16 };
                        match src_home {
                            Some(home) => self
                                .asm
                                .movsx_rr(target.with_size(dst_size), home.with_size(src_size))?,
                            None => self.asm.movsx_rm(
                                target.with_size(dst_size),
                                &self.state_mem(rn),
                                src_size,
                            )?,
                        }
                    }
                }
            }
        }
        if store_back {
            self.writeback_zr(rd, SC0)?;
        }
        Ok(())
    }

    /// Shift a bitfield accumulator by an immediate, skipping the no-op shift.
    fn bitfield_shift(
        &mut self,
        reg: HReg,
        size: Size,
        op: ShiftOp,
        amount: u32,
    ) -> Result<(), T1Error> {
        if amount != 0 {
            self.asm
                .shift_r(op, reg.with_size(size), ShiftCount::Imm(amount as u8))?;
        }
        Ok(())
    }

    /// The general UBFM/SBFM template: the minimal shift and mask chain for the field.
    ///
    /// The accumulator is the destination's home when it has one (an in-place operation needs
    /// no load at all), otherwise SC0 with one write-back. All arithmetic happens at the guest
    /// width: a 32-bit result write zero-extends, which is the W-form rule, and it saves the
    /// explicit 'and' a 64-bit sequence would need.
    fn emit_bitfield_move(
        &mut self,
        rd: Reg,
        rn: Reg,
        lsb: u8,
        width: u8,
        op: BitfieldOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let bits = if is_64 { 64u32 } else { 32u32 };
        let imms = u32::from(width).saturating_sub(1);
        let immr = u32::from(lsb);
        let size = if is_64 { Size::Q64 } else { Size::D32 };
        let dst_home = self.home(rd);
        let acc = match dst_home {
            Some(home) => {
                if rd != rn {
                    self.load_zr(home, rn, size)?;
                }
                home
            }
            None => {
                self.load_zr(SC0, rn, size)?;
                SC0
            }
        };
        if imms >= immr {
            let field_width = imms - immr + 1;
            if op == BitfieldOp::Sbfm {
                if imms == bits - 1 {
                    // The field reaches bit 63: one arithmetic shift sign-extends it.
                    self.bitfield_shift(acc, size, ShiftOp::Sar, immr)?;
                } else {
                    let up = bits - (immr + field_width);
                    self.bitfield_shift(acc, size, ShiftOp::Shl, up)?;
                    self.bitfield_shift(acc, size, ShiftOp::Sar, bits - field_width)?;
                }
            } else {
                self.bitfield_shift(acc, size, ShiftOp::Shr, immr)?;
                if field_width < bits - immr {
                    self.mask_register(acc, ones(field_width), is_64)?;
                }
            }
        } else {
            let place = bits - immr;
            let field_width = imms + 1;
            if op == BitfieldOp::Sbfm {
                // shl (bits - w) discards everything above the field, and sar (bits - place - w)
                // moves the field into place and sign-extends from its new top bit.
                self.bitfield_shift(acc, size, ShiftOp::Shl, bits - field_width)?;
                self.bitfield_shift(acc, size, ShiftOp::Sar, bits - (place + field_width))?;
            } else {
                if place + field_width < bits {
                    self.mask_register(acc, ones(field_width), is_64)?;
                }
                self.bitfield_shift(acc, size, ShiftOp::Shl, place)?;
            }
        }
        if dst_home.is_none() {
            self.writeback_zr(rd, SC0)?;
        }
        Ok(())
    }

    /// BFM: insert a field of the source into the destination, keeping the other bits.
    ///
    /// 'top' is the architectural case split: imms >= immr is BFXIL (the field is inserted at
    /// bit 0) and the other case is BFI (the field goes in at bits - immr). The sequence is the
    /// shortest extract/clear/or for the shape, with one instruction fewer when the field
    /// reaches an end of the register.
    fn emit_bitfield_insert(
        &mut self,
        rd: Reg,
        rn: Reg,
        immr: u32,
        field_width: u32,
        top: bool,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let bits = if is_64 { 64u32 } else { 32u32 };
        let size = width(is_64);
        let dst_home = self.home(rd);
        let acc = dst_home.unwrap_or(SC0);
        if rd == rn {
            if dst_home.is_none() {
                self.load_zr(SC0, rn, size)?;
            }
            self.asm.mov_rr(SC1.with_size(size), acc.with_size(size))?;
        } else {
            self.load_zr(acc, rd, size)?;
            self.load_zr(SC1, rn, size)?;
        }
        if top {
            // BFXIL: field = (src >> immr) & ones(w), inserted at bit 0.
            self.bitfield_shift(SC1, size, ShiftOp::Shr, immr)?;
            if field_width < bits - immr {
                self.mask_register(SC1, ones(field_width), is_64)?;
            }
            self.clear_register(acc, ones(field_width), is_64)?;
        } else {
            // BFI: field = (src & ones(w)) << place, inserted at bit place.
            let place = bits - immr;
            if field_width + place == bits {
                // The field fills the top: the shift alone drops everything above it, so the
                // destination only has to keep its low 'place' bits.
                self.bitfield_shift(SC1, size, ShiftOp::Shl, place)?;
                self.mask_register(acc, ones(place), is_64)?;
            } else {
                self.mask_register(SC1, ones(field_width), is_64)?;
                self.bitfield_shift(SC1, size, ShiftOp::Shl, place)?;
                self.clear_register(acc, ones(field_width) << place, is_64)?;
            }
        }
        self.asm.or_rr(acc.with_size(size), SC1.with_size(size))?;
        if dst_home.is_none() {
            self.writeback_zr(rd, SC0)?;
        }
        Ok(())
    }

    /// AND the register with a mask, using an immediate when it encodes.
    fn mask_register(&mut self, reg: HReg, mask: u64, is_64: bool) -> Result<(), T1Error> {
        let mask = mask & width_mask(is_64);
        if mask == width_mask(is_64) {
            return Ok(());
        }
        if let Some(imm) = logical_imm32(mask, is_64) {
            self.asm
                .alu_ri(AluOp::And, reg.with_size(width(is_64)), imm)?;
        } else {
            self.asm.mov_ri(SC2, mask as i64)?;
            self.asm
                .alu_rr(AluOp::And, reg.with_size(width(is_64)), SC2)?;
        }
        Ok(())
    }

    /// Clear the given mask out of the register, using an immediate when it encodes.
    fn clear_register(&mut self, reg: HReg, mask: u64, is_64: bool) -> Result<(), T1Error> {
        let mask = mask & width_mask(is_64);
        let inverse = !mask & width_mask(is_64);
        if inverse == width_mask(is_64) {
            return Ok(());
        }
        if let Some(imm) = logical_imm32(inverse, is_64) {
            self.asm
                .alu_ri(AluOp::And, reg.with_size(width(is_64)), imm)?;
        } else {
            self.asm.mov_ri(SC2, inverse as i64)?;
            self.asm
                .alu_rr(AluOp::And, reg.with_size(width(is_64)), SC2)?;
        }
        Ok(())
    }

    /// Sign-extend the low `width` bits of the register (1..=64) to 64 bits.
    fn sign_extend_register(&mut self, reg: HReg, width: u64) -> Result<(), T1Error> {
        if width == 0 || width >= 64 {
            return Ok(());
        }
        let shift = (64 - width) as u8;
        self.asm
            .shift_r(ShiftOp::Shl, reg, ShiftCount::Imm(shift))?;
        self.asm
            .shift_r(ShiftOp::Sar, reg, ShiftCount::Imm(shift))?;
        Ok(())
    }

    // ------------------------------------------------------------- multiply

    /// MADD/MSUB (and the MUL/MNEG aliases): rd = ra +/- rn * rm.
    /// Emit `EXTR Rd, Rn, Rm, #lsb`.
    ///
    /// Arm concatenates **Rn in the high half and Rm in the low half**, so the operation is
    /// `(Rn:Rm) >> lsb`. x86 `shrd dst, src, n` computes `(src:dst) >> n`, so the destination is
    /// Rm and the source is Rn. The sources are materialised in the two scratch registers first,
    /// so any aliasing between Rd, Rn and Rm is harmless; the 32-bit form is a 32-bit `shrd`,
    /// which also implements the W-form zero-extension.
    fn emit_extract(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        lsb: u8,
        is_64: bool,
    ) -> Result<(), T1Error> {
        if rd == XZR {
            return Ok(());
        }
        let size = width(is_64);
        let count = if is_64 { lsb & 63 } else { lsb & 31 };
        if self.config.template_shapes && rn == rm {
            // `ror Rd, Rn, #lsb` is EXTR with both sources equal: one `ror`, straight into the
            // destination's home when it has one. `write_reg` may hand out a fresh, unloaded
            // cache slot, so an in-place rotate (`ror w24, w24, #6`) first reads its source,
            // which promotes it into the slot `write_reg` then returns.
            if rd == rn && self.home(rd).is_none() {
                self.read_reg(rn, Use::Materialise)?;
            }
            let dst = self.write_reg(rd).unwrap_or(SC0);
            self.load_for_op(dst, rn, size)?;
            if count != 0 {
                self.asm
                    .shift_r(ShiftOp::Ror, dst.with_size(size), ShiftCount::Imm(count))?;
            } else if dst == SC0 || !is_64 {
                // A zero rotate is a copy; a 32-bit one still zero-extends.
                self.asm.mov_rr(dst.with_size(size), dst.with_size(size))?;
            }
            if dst == SC0 {
                return self.writeback_zr(rd, SC0);
            }
            return Ok(());
        }
        self.load_zr(SC0, rm, size)?;
        self.load_zr(SC1, rn, size)?;
        emit_shrd(
            &mut self.asm,
            SC0.with_size(size),
            SC1.with_size(size),
            count,
        )?;
        self.writeback_zr(rd, SC0)
    }

    /// `LSLV`/`LSRV`/`ASRV`/`RORV`: a shift or rotate by a register amount.
    ///
    /// x86 masks the count in `cl` by the operand width, which is exactly the Arm rule (the
    /// amount is the low 5 or 6 bits of the register), so the guest amount needs no
    /// normalisation: one `shl/shr/sar/ror` with `ShiftCount::Cl` is the whole template. The
    /// count is loaded first because the destination may be the count register, the shifted
    /// register, or both. None of the four writes NZCV.
    fn emit_var_shift(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        kind: ShiftType,
        is_64: bool,
    ) -> Result<(), T1Error> {
        if rd == XZR {
            return Ok(());
        }
        let size = width(is_64);
        let op = match kind {
            ShiftType::Lsl => ShiftOp::Shl,
            ShiftType::Lsr => ShiftOp::Shr,
            ShiftType::Asr => ShiftOp::Sar,
            ShiftType::Ror => ShiftOp::Ror,
        };
        self.load_zr(SC1, rm, size)?;
        if let Some(home) = self.home(rd) {
            // The destination's home is the accumulator; the count already sits in `rcx`, so
            // the two-operand form is one instruction.
            self.load_for_op(home, rn, size)?;
            return Ok(self.asm.shift_r(op, home.with_size(size), ShiftCount::Cl)?);
        }
        self.load_zr(SC0, rn, size)?;
        self.asm.shift_r(op, SC0.with_size(size), ShiftCount::Cl)?;
        self.writeback_zr(rd, SC0)
    }

    /// `CLZ`/`CLS`/`RBIT`/`REV16`/`REV32`/`REV64`.
    ///
    /// Every form is integer-only: x86 has no bit-reverse or byte-reverse-immediate for the
    /// 16/32-bit groupings, and the host baseline is SSE2 without BMI2 (`pdep`/`pext`), so the
    /// reversible forms are the classic masked swap chains. The result is always
    /// zero-extended for a `W` form, because every 32-bit host write clears the upper half.
    fn emit_count(&mut self, rd: Reg, rn: Reg, op: CountOp, is_64: bool) -> Result<(), T1Error> {
        if rd == XZR {
            return Ok(());
        }
        let size = width(is_64);
        match op {
            CountOp::Clz => {
                self.load_zr(SC0, rn, size)?;
                self.emit_clz(SC0, size, is_64)?;
                self.writeback_zr(rd, SC0)
            }
            CountOp::Cls => {
                // CLS(x) = CLZ(x ^ (x >>a 1)) - 1: the arithmetic shift puts the leading run of
                // sign bits next to its own complement, so the xor's leading zero count is
                // exactly the number of equal leading bits after the first. The all-zero and
                // all-one inputs turn the shadow word into zero, which the count reports as
                // BITS and the decrement turns into the architectural BITS-1.
                self.load_zr(SC0, rn, size)?;
                self.asm.mov_rr(SC1.with_size(size), SC0.with_size(size))?;
                self.asm
                    .shift_r(ShiftOp::Sar, SC1.with_size(size), ShiftCount::Imm(1))?;
                self.asm
                    .alu_rr(AluOp::Xor, SC0.with_size(size), SC1.with_size(size))?;
                self.emit_clz(SC0, size, is_64)?;
                self.asm.alu_ri(AluOp::Sub, SC0.with_size(size), 1)?;
                self.writeback_zr(rd, SC0)
            }
            CountOp::Rbit => {
                self.load_zr(SC0, rn, size)?;
                self.emit_bit_reverse(size)?;
                self.writeback_zr(rd, SC0)
            }
            CountOp::Rev64 => {
                // A full byte reverse of the operand width: one `bswap`, in place when the
                // register reverses itself in its home.
                if self.config.template_shapes
                    && rd == rn
                    && rd != XZR
                    && let Some(home) = self.home(rd)
                {
                    emit_bswap(&mut self.asm, home.with_size(size))?;
                    return Ok(());
                }
                self.load_zr(SC0, rn, size)?;
                emit_bswap(&mut self.asm, SC0.with_size(size))?;
                self.writeback_zr(rd, SC0)
            }
            CountOp::Rev16 => {
                self.load_zr(SC0, rn, size)?;
                if is_64 {
                    // Swap the two bytes of every 16-bit halfword.
                    self.emit_swap_groups(Size::Q64, 8)?;
                } else {
                    // A 32-bit `REV` followed by a 16-bit rotate is the same permutation.
                    emit_bswap(&mut self.asm, SC0.with_size(Size::D32))?;
                    self.asm.shift_r(
                        ShiftOp::Ror,
                        SC0.with_size(Size::D32),
                        ShiftCount::Imm(16),
                    )?;
                }
                self.writeback_zr(rd, SC0)
            }
            CountOp::Rev32 => {
                self.load_zr(SC0, rn, size)?;
                if is_64 {
                    // A 64-bit byte reverse followed by a 32-bit rotate reverses the bytes of
                    // each 32-bit half independently.
                    emit_bswap(&mut self.asm, SC0.with_size(Size::Q64))?;
                    self.asm.shift_r(
                        ShiftOp::Ror,
                        SC0.with_size(Size::Q64),
                        ShiftCount::Imm(32),
                    )?;
                } else {
                    // No 32-bit `REV32` exists; the encoding's 32-bit form is `REV`.
                    emit_bswap(&mut self.asm, SC0.with_size(Size::D32))?;
                }
                self.writeback_zr(rd, SC0)
            }
            CountOp::Ctz => {
                // FEAT_CSSC CTZ: `bsf` sets ZF (and leaves its destination undefined) for a
                // zero source, which then takes the operand width.
                self.load_zr(SC0, rn, size)?;
                self.asm
                    .mov_ri(SC1.with_size(Size::D32), if is_64 { 64 } else { 32 })?;
                emit_bsf(&mut self.asm, SC0.with_size(size), SC0.with_size(size))?;
                self.asm
                    .cmovcc(X86Cond::E, SC0.with_size(size), SC1.with_size(size))?;
                self.writeback_zr(rd, SC0)
            }
            CountOp::Cnt => {
                // FEAT_CSSC CNT: one `popcnt` (every AVX-capable host, which T1 already
                // requires for its vector templates, has POPCNT).
                self.load_zr(SC0, rn, size)?;
                emit_popcnt(&mut self.asm, SC0.with_size(size), SC0.with_size(size))?;
                self.writeback_zr(rd, SC0)
            }
            CountOp::Abs => {
                // FEAT_CSSC ABS: negate, and keep the original when the negation is negative
                // (the most negative value maps to itself either way).
                self.load_zr(SC0, rn, size)?;
                self.asm.alu_rr(
                    AluOp::Xor,
                    SC1.with_size(Size::D32),
                    SC1.with_size(Size::D32),
                )?;
                self.asm
                    .alu_rr(AluOp::Sub, SC1.with_size(size), SC0.with_size(size))?;
                self.asm
                    .cmovcc(X86Cond::S, SC1.with_size(size), SC0.with_size(size))?;
                self.writeback_zr(rd, SC1)
            }
        }
    }

    /// FEAT_CSSC `SMAX/SMIN/UMAX/UMIN` (register or immediate): one compare and one `cmov`.
    #[allow(clippy::too_many_arguments)]
    fn emit_min_max(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        imm: i64,
        use_imm: bool,
        op: rox_a64::MinMaxOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        if rd == XZR {
            return Ok(());
        }
        let size = width(is_64);
        self.load_zr(SC0, rn, size)?;
        if use_imm {
            let value = if is_64 { imm } else { i64::from(imm as u32) };
            self.asm.mov_ri(SC1, value)?;
        } else {
            self.load_zr(SC1, rm, size)?;
        }
        self.asm
            .alu_rr(AluOp::Cmp, SC0.with_size(size), SC1.with_size(size))?;
        // Take Rm/#imm when Rn loses the comparison.
        let take_b = match op {
            rox_a64::MinMaxOp::Smax => X86Cond::L,
            rox_a64::MinMaxOp::Smin => X86Cond::G,
            rox_a64::MinMaxOp::Umax => X86Cond::B,
            rox_a64::MinMaxOp::Umin => X86Cond::A,
        };
        self.asm
            .cmovcc(take_b, SC0.with_size(size), SC1.with_size(size))?;
        // A 32-bit `cmov` clears the upper half whether or not it moves.
        self.writeback_zr(rd, SC0)
    }

    /// Count the leading zeros of `reg` in place.
    ///
    /// `bsr` reports the index of the most significant set bit and leaves its destination
    /// undefined for a zero source, so zero takes its own arm. `BITS - 1 - index` is one
    /// `xor`, because `BITS - 1` is an all-ones mask over the index's width.
    fn emit_clz(&mut self, reg: HReg, size: Size, is_64: bool) -> Result<(), T1Error> {
        // Branchless: `bsr` sets ZF for a zero source (its destination is then undefined), so
        // a `cmov` picks the index or 2 * BITS - 1, and the final `xor` with BITS - 1 turns
        // the index into the count and 2 * BITS - 1 into BITS.
        debug_assert_ne!(reg.num(), SC1.num());
        let bits = if is_64 { 64i64 } else { 32 };
        emit_bsr(&mut self.asm, SC1.with_size(size), reg.with_size(size))?;
        self.asm.mov_ri(reg.with_size(Size::D32), 2 * bits - 1)?;
        self.asm.cmovcc(
            X86Cond::Ne,
            reg.with_size(Size::D32),
            SC1.with_size(Size::D32),
        )?;
        self.asm
            .alu_ri(AluOp::Xor, reg.with_size(Size::D32), bits - 1)?;
        Ok(())
    }

    /// Reverse the bits of `SC0` in place.
    ///
    /// Three masked swaps reverse the bits *inside* every byte and one `bswap` then reverses
    /// the byte order; together they are the whole bit-reverse permutation, which x86 has no
    /// single instruction for (and `pdep` is BMI2, outside the host baseline). Each stage is
    /// `(x >> s) & mask | (x & mask) << s`, the same fold [Compiler::emit_swap_groups] emits.
    fn emit_bit_reverse(&mut self, size: Size) -> Result<(), T1Error> {
        for shift in [4u8, 2, 1] {
            self.emit_swap_groups(size, shift)?;
        }
        emit_bswap(&mut self.asm, SC0.with_size(size))
    }

    /// Swap the two halves of every `2 * shift`-bit group of `SC0` in place.
    ///
    /// One masked fold: `(x >> shift) & mask | (x & mask) << shift`. A 64-bit mask is wider
    /// than an `imm32`, so it is materialised in `r11`, which no template holds a value in
    /// (the indirect target and the load/store writeback are only live after the body).
    fn emit_swap_groups(&mut self, size: Size, shift: u8) -> Result<(), T1Error> {
        let is_64 = size == Size::Q64;
        let mask = bit_group_mask(shift, is_64);
        // The low half is masked first and shifted second: masking after the left shift would
        // keep the bits that crossed out of their group instead of the ones that stayed put.
        self.asm.mov_rr(SC1.with_size(size), SC0.with_size(size))?;
        self.asm
            .shift_r(ShiftOp::Shr, SC1.with_size(size), ShiftCount::Imm(shift))?;
        self.asm.mov_rr(SC2.with_size(size), SC0.with_size(size))?;
        if is_64 {
            self.asm.mov_ri(HReg::R11, mask as i64)?;
            self.asm.alu_rr(AluOp::And, SC1, HReg::R11)?;
            self.asm.alu_rr(AluOp::And, SC2, HReg::R11)?;
        } else {
            self.asm
                .alu_ri(AluOp::And, SC1.with_size(size), mask as i64)?;
            self.asm
                .alu_ri(AluOp::And, SC2.with_size(size), mask as i64)?;
        }
        self.asm
            .shift_r(ShiftOp::Shl, SC2.with_size(size), ShiftCount::Imm(shift))?;
        self.asm.alu_rr(AluOp::Or, SC1, SC2)?;
        Ok(self.asm.mov_rr(SC0, SC1)?)
    }

    fn emit_madd(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        ra: Reg,
        sub: bool,
        is_64: bool,
    ) -> Result<(), T1Error> {
        if self.div_rem.take() == Some(self.index) {
            // The remainder of the division just before (see [Compiler::emit_div]).
            debug_assert!(sub && rn != XZR && rm != XZR);
            return self.writeback_zr(rd, SC2);
        }
        if rd == XZR {
            return Ok(());
        }
        let size = width(is_64);
        if rn == XZR || rm == XZR {
            // A zero multiplicand leaves the accumulator (or zero).
            self.load_zr(SC0, ra, size)?;
            return self.writeback_zr(rd, SC0);
        }
        if let Some(home) = self.home(rd) {
            if ra == XZR && !sub && rm != rd {
                // Plain MUL: home = rn * rm, in place.
                self.load_for_op(home, rn, size)?;
                self.imul_into(home, rm, size)?;
                return Ok(());
            }
            // home = ra +/- rn * rm. The product is formed in SC1 before the home is written,
            // so the destination may alias any of the three sources.
            self.load_zr(SC1, rn, size)?;
            self.imul_into(SC1, rm, size)?;
            self.load_for_op(home, ra, size)?;
            if sub {
                self.asm.sub_rr(home.with_size(size), SC1.with_size(size))?;
            } else {
                self.asm.add_rr(home.with_size(size), SC1.with_size(size))?;
            }
            return Ok(());
        }
        if ra == XZR && !sub {
            self.load_zr(SC0, rn, size)?;
            self.imul_into(SC0, rm, size)?;
            return self.writeback_zr(rd, SC0);
        }
        self.load_zr(SC0, ra, size)?;
        self.load_zr(SC1, rn, size)?;
        self.imul_into(SC1, rm, size)?;
        if sub {
            self.asm.sub_rr(SC0.with_size(size), SC1.with_size(size))?;
        } else {
            self.asm.add_rr(SC0.with_size(size), SC1.with_size(size))?;
        }
        self.writeback_zr(rd, SC0)
    }

    /// dst = dst * rm, with rm read from its host register or CpuState.
    fn imul_into(&mut self, dst: HReg, rm: Reg, size: Size) -> Result<(), T1Error> {
        match self.read_reg(rm, Use::Plain)? {
            Some(src) => self.asm.imul_rr(dst.with_size(size), src.with_size(size))?,
            None => self.asm.imul_rm(dst.with_size(size), &self.state_mem(rm))?,
        }
        Ok(())
    }

    // -------------------------------------------------------------- extend

    /// ADD/SUB (extended register): rd = rn +/- extend(rm, amount).
    fn emit_addsub_extended(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        extend: Extend,
        op: AddSubOp,
        is_64: bool,
    ) -> Result<(), T1Error> {
        let size = width(is_64);
        let alu = if op.is_sub() { AluOp::Sub } else { AluOp::Add };
        if self.flag_free {
            // Live guest flags around a plain ADD/SUB: the extended operand without its shift
            // (the `lea` scale does that), negated with `not` for a subtract (rn + !rm + 1).
            self.load_extended(
                SC1,
                rm,
                Extend {
                    amount: 0,
                    ..extend
                },
            )?;
            if op.is_sub() {
                self.asm.not_r(SC1.with_size(size))?;
            }
            let base = match self.read_reg(rn, Use::Plain)? {
                Some(reg) => reg,
                None => {
                    self.asm.mov_rm(SC0.with_size(size), &self.state_mem(rn))?;
                    SC0
                }
            };
            let scale = 1u8 << extend.amount;
            let mem = Mem::base(base)
                .index(SC1, scale)?
                .disp(i32::from(op.is_sub()));
            if let Some(home) = self.home(rd) {
                self.asm.lea(home.with_size(size), &mem)?;
                return Ok(());
            }
            self.asm.lea(SC0.with_size(size), &mem)?;
            return self.writeback_zr(rd, SC0);
        }
        self.load_extended(SC1, rm, extend)?;
        if op.sets_flags() && rd == XZR {
            if op.is_sub() && rn != XZR {
                self.cmp_guest(rn, SC1, size)?;
                return Ok(());
            }
            // CMN keeps add polarity; CMP against SP needs the loaded operand.
            if rn == XZR {
                self.load_sp(SC0, size)?;
            } else {
                self.load_zr(SC0, rn, size)?;
            }
            self.asm
                .alu_rr(alu, SC0.with_size(size), SC1.with_size(size))?;
            return Ok(());
        }
        if rd == rn {
            if let Some(home) = self.sp_aware_home(rn) {
                self.asm
                    .alu_rr(alu, home.with_size(size), SC1.with_size(size))?;
                return Ok(());
            }
            if let Some(reg) = self.rw_reg(rn, is_64)? {
                self.asm
                    .alu_rr(alu, reg.with_size(size), SC1.with_size(size))?;
                return Ok(());
            }
            if is_64 {
                self.asm
                    .alu_mr(alu, &self.sp_aware_state_mem(rn), SC1.with_size(size))?;
                return Ok(());
            }
        }
        if rn == XZR {
            self.load_sp(SC0, size)?;
        } else {
            self.load_zr(SC0, rn, size)?;
        }
        self.asm
            .alu_rr(alu, SC0.with_size(size), SC1.with_size(size))?;
        if op.sets_flags() {
            self.writeback_zr(rd, SC0)
        } else {
            self.writeback_sp(rd, SC0)
        }
    }

    /// Load `rm` extended per the guest extend operation and shifted by its amount into `dst`.
    fn load_extended(&mut self, dst: HReg, rm: Reg, extend: Extend) -> Result<(), T1Error> {
        if rm == XZR {
            self.asm.mov_ri(dst.with_size(Size::D32), 0)?;
        } else if let Some(reg) = self.read_reg(rm, Use::Plain)? {
            match extend.kind {
                ExtendType::Uxtb => self
                    .asm
                    .movzx_rr(dst.with_size(Size::D32), reg.with_size(Size::B8))?,
                ExtendType::Uxth => self
                    .asm
                    .movzx_rr(dst.with_size(Size::D32), reg.with_size(Size::W16))?,
                ExtendType::Uxtw => self
                    .asm
                    .mov_rr(dst.with_size(Size::D32), reg.with_size(Size::D32))?,
                ExtendType::Uxtx | ExtendType::Sxtx => self.asm.mov_rr(dst, reg)?,
                ExtendType::Sxtb => self.asm.movsx_rr(dst, reg.with_size(Size::B8))?,
                ExtendType::Sxth => self.asm.movsx_rr(dst, reg.with_size(Size::W16))?,
                ExtendType::Sxtw => self.asm.movsxd_rr(dst, reg.with_size(Size::D32))?,
            }
        } else {
            let mem = self.state_mem(rm);
            match extend.kind {
                ExtendType::Uxtb => self
                    .asm
                    .movzx_rm(dst.with_size(Size::D32), &mem, Size::B8)?,
                ExtendType::Uxth => self
                    .asm
                    .movzx_rm(dst.with_size(Size::D32), &mem, Size::W16)?,
                ExtendType::Uxtw => self.asm.mov_rm(dst.with_size(Size::D32), &mem)?,
                ExtendType::Uxtx | ExtendType::Sxtx => self.asm.mov_rm(dst, &mem)?,
                ExtendType::Sxtb => self.asm.movsx_rm(dst, &mem, Size::B8)?,
                ExtendType::Sxth => self.asm.movsx_rm(dst, &mem, Size::W16)?,
                ExtendType::Sxtw => self.asm.movsxd_rm(dst, &mem)?,
            }
        }
        if extend.amount != 0 {
            self.asm
                .shift_r(ShiftOp::Shl, dst, ShiftCount::Imm(extend.amount & 63))?;
        }
        Ok(())
    }

    // -------------------------------------------------------------- memory

    /// Compute the effective address for an access and describe the writeback to apply after
    /// it (docs/design/01 section 6: the access happens before any writeback).
    ///
    /// The result is a base register plus an optional SIB index and scale, so a register-offset
    /// access folds its A64 extend and shift into the addressing mode instead of materialising
    /// the scaled offset first. A pre/post index whose base has a home and which does not alias
    /// the access updates that home in place (one lea) rather than precomputing a second
    /// register; when it does alias, the new base is still computed before the access, because
    /// the architectural writeback wins over the loaded value.
    fn emit_address(
        &mut self,
        addr: &MemAddr,
        inst: &Inst,
        access_size: u8,
        aliases_base: bool,
    ) -> Result<Address, T1Error> {
        let shapes = self.config.template_shapes;
        match *addr {
            MemAddr::Offset { rn, imm } => {
                let base = self.base_reg(rn)?;
                Ok(Address {
                    base,
                    disp: imm as i32,
                    index: None,
                    scale: 1,
                    writeback: None,
                })
            }
            MemAddr::PreIndex { rn, imm } => {
                let base = self.base_reg(rn)?;
                if shapes && !aliases_base && self.sp_aware_home(rn).is_some() {
                    // The access address is the new base, so update the home first and use it.
                    if imm != 0 {
                        self.asm.lea(base, &Mem::base_disp(base, imm as i32))?;
                        self.fault_undo = Some((base, imm as i32));
                    }
                    return Ok(Address {
                        base,
                        disp: 0,
                        index: None,
                        scale: 1,
                        writeback: None,
                    });
                }
                let wb = self.writeback_addr(base, imm)?;
                Ok(Address {
                    base,
                    disp: imm as i32,
                    index: None,
                    scale: 1,
                    writeback: Some(Writeback {
                        rn,
                        addr: wb,
                        in_place: None,
                    }),
                })
            }
            MemAddr::PostIndex { rn, imm } => {
                let base = self.base_reg(rn)?;
                if shapes && imm == 0 {
                    // The base does not change, so neither the copy nor the store is needed.
                    return Ok(Address {
                        base,
                        disp: 0,
                        index: None,
                        scale: 1,
                        writeback: None,
                    });
                }
                if shapes && !aliases_base && self.sp_aware_home(rn).is_some() {
                    // Access at the old base, then add the immediate to the home.
                    return Ok(Address {
                        base,
                        disp: 0,
                        index: None,
                        scale: 1,
                        writeback: Some(Writeback {
                            rn,
                            addr: base,
                            in_place: Some(imm),
                        }),
                    });
                }
                let wb = self.writeback_addr(base, imm)?;
                Ok(Address {
                    base,
                    disp: 0,
                    index: None,
                    scale: 1,
                    writeback: Some(Writeback {
                        rn,
                        addr: wb,
                        in_place: None,
                    }),
                })
            }
            MemAddr::Register {
                rn,
                rm,
                extend,
                shift,
            } => {
                let base = self.base_reg(rn)?;
                if rm == XZR {
                    return Ok(Address {
                        base,
                        disp: 0,
                        index: None,
                        scale: 1,
                        writeback: None,
                    });
                }
                let amount = register_offset_amount(extend, shift, access_size);
                if shapes && amount <= 3 {
                    let scale = 1u8 << amount;
                    // An identity extension can index straight from a home, with one fewer
                    // moved value than the materialising path.
                    let identity = match extend {
                        None => true,
                        Some(ext) => matches!(ext.kind, ExtendType::Uxtx | ExtendType::Sxtx),
                    };
                    // A value-cache slot is as good as a home here; promoting an uncached index
                    // costs the same one load the materialising path would emit.
                    if identity && let Some(home) = self.read_reg(rm, Use::Materialise)? {
                        return Ok(Address {
                            base,
                            disp: 0,
                            index: Some(home),
                            scale,
                            writeback: None,
                        });
                    }
                    // Materialise the exact extension; the addressing mode applies the scale.
                    match extend {
                        Some(ext) => self.load_extended(SC2, rm, Extend { amount: 0, ..ext })?,
                        None => self.load_zr(SC2, rm, Size::Q64)?,
                    }
                    return Ok(Address {
                        base,
                        disp: 0,
                        index: Some(SC2),
                        scale,
                        writeback: None,
                    });
                }
                // The pre-change path (and the never-taken out-of-range shift): materialise
                // the shifted offset and index by one.
                match extend {
                    Some(ext) => self.load_extended(SC2, rm, Extend { amount, ..ext })?,
                    None => {
                        self.load_zr(SC2, rm, Size::Q64)?;
                        if shift != 0 {
                            self.asm
                                .shift_r(ShiftOp::Shl, SC2, ShiftCount::Imm(shift & 63))?;
                        }
                    }
                }
                Ok(Address {
                    base,
                    disp: 0,
                    index: Some(SC2),
                    scale: 1,
                    writeback: None,
                })
            }
            MemAddr::Literal { imm } => {
                let target = inst.addr.wrapping_add_signed(imm);
                self.asm.mov_ri(SC0, target as i64)?;
                Ok(Address {
                    base: SC0,
                    disp: 0,
                    index: None,
                    scale: 1,
                    writeback: None,
                })
            }
        }
    }

    /// Compute the post-writeback base into [WRITEBACK] before the access.
    fn writeback_addr(&mut self, base: HReg, add: i64) -> Result<HReg, T1Error> {
        if add == 0 {
            self.asm.mov_rr(WRITEBACK, base)?;
        } else {
            self.asm.lea(WRITEBACK, &Mem::base_disp(base, add as i32))?;
        }
        Ok(WRITEBACK)
    }

    /// Apply the writeback: store the precomputed address, or update the base home in place.
    fn emit_writeback(&mut self, writeback: Option<Writeback>) -> Result<(), T1Error> {
        let Some(writeback) = writeback else {
            return Ok(());
        };
        if let Some(delta) = writeback.in_place {
            if delta != 0 {
                self.asm.lea(
                    writeback.addr,
                    &Mem::base_disp(writeback.addr, delta as i32),
                )?;
            }
            return Ok(());
        }
        if writeback.rn == XZR {
            self.store_sp(writeback.addr)?;
        } else {
            self.writeback_zr(writeback.rn, writeback.addr)?;
        }
        Ok(())
    }

    /// One vector-register load or store (`LDR/STR Bt/Ht/St/Dt/Qt`) between guest memory at
    /// `mem` and `CpuState::v[rt]`.
    ///
    /// A load zero-extends into the whole 128-bit V register. The 16-byte form moves through
    /// `xmm0`; the narrower forms move through `rcx`, so neither touches EFLAGS, a guest home,
    /// or the address registers [Compiler::emit_address] may have used (`rax`, `rdx`, `r11`).
    fn emit_vector_access(
        &mut self,
        rt: Reg,
        mem: &Mem,
        size: u8,
        load: bool,
        inst: &Inst,
    ) -> Result<(), T1Error> {
        let v_disp = core::mem::offset_of!(rox_state::CpuState, v) as i32 + 16 * i32::from(rt);
        let v_lo = Mem::base(STATE).disp(v_disp);
        let x0 = rox_asm::Xmm::X0;
        // A cached register moves straight between guest memory and its host copy.
        let cached = self.vcache.enabled() && self.vcache.admits(rt);
        match (size, load) {
            (16 | 8 | 4, true) if cached => {
                let host = rox_asm::Xmm::new(self.vcache.dst(&mut self.asm, rt)?)?;
                self.guest_access(inst.addr)?;
                match size {
                    16 => self.asm.vmovdqu_load(host, mem)?,
                    8 => self.asm.vmovq_load(host, mem)?,
                    _ => self.asm.vmovd_load(host, mem)?,
                }
                if size != 16 {
                    // `vmovq`/`vmovd` zero the rest of the register.
                    self.vcache.note_zero_extended(rt, size == 8);
                }
            }
            (16 | 8 | 4, false) if cached => {
                let host = rox_asm::Xmm::new(self.vcache.src(&mut self.asm, rt)?)?;
                self.guest_access(inst.addr)?;
                match size {
                    16 => self.asm.vmovdqu_store(mem, host)?,
                    8 => self.asm.vmovq_store(mem, host)?,
                    _ => self.asm.vmovd_store(mem, host)?,
                }
            }
            (16 | 8 | 4 | 2 | 1, true) => {
                // Zero-extend into xmm0 and write the whole register at once (into the vector
                // cache when it is on), so a later 16-byte read forwards from one store.
                self.guest_access(inst.addr)?;
                match size {
                    16 => self.asm.vmovdqu_load(x0, mem)?,
                    8 => self.asm.vmovq_load(x0, mem)?,
                    4 => self.asm.vmovd_load(x0, mem)?,
                    _ => {
                        let width = if size == 2 { Size::W16 } else { Size::B8 };
                        self.asm.movzx_rm(SC1.with_size(Size::D32), mem, width)?;
                        crate::neon::movd_xmm_gpr(&mut self.asm, 0, SC1)?;
                    }
                }
                crate::neon::store_v128(
                    &mut crate::neon::Emit::new(&mut self.asm, &mut self.vcache),
                    v_disp,
                    0,
                )?;
            }
            (16, false) => {
                crate::neon::load_v128(
                    &mut crate::neon::Emit::new(&mut self.asm, &mut self.vcache),
                    0,
                    v_disp,
                )?;
                self.guest_access(inst.addr)?;
                self.asm.vmovdqu_store(mem, x0)?;
            }
            (4 | 8, false) => {
                // Straight from the vector register (or its cached host copy): no store-forward
                // round trip through CpuState.
                crate::neon::load_v128(
                    &mut crate::neon::Emit::new(&mut self.asm, &mut self.vcache),
                    0,
                    v_disp,
                )?;
                self.guest_access(inst.addr)?;
                if size == 8 {
                    self.asm.vmovq_store(mem, x0)?;
                } else {
                    self.asm.vmovd_store(mem, x0)?;
                }
            }
            (1 | 2, false) => {
                self.vcache.flush_reg(&mut self.asm, rt)?;
                let width = if size == 2 { Size::W16 } else { Size::B8 };
                self.asm.mov_rm(SC1.with_size(width), &v_lo)?;
                self.guest_access(inst.addr)?;
                self.asm.mov_mr(mem, SC1.with_size(width))?;
            }
            _ => return Err(unsupported(inst)),
        }
        Ok(())
    }

    /// After a vector load, re-establish the V/Z alias of every loaded register when the guest
    /// can observe Z ([T1Config::neon_z_alias]).
    fn sync_vector_alias(&mut self, load: bool, regs: &[Reg]) -> Result<(), T1Error> {
        if load && self.config.neon_z_alias {
            for &reg in regs {
                self.mark_v_write(reg)?;
            }
        }
        Ok(())
    }

    /// The lazy V/Z alias mark for a write of guest vector `reg` the code just emitted. A
    /// register the vector cache holds as written is marked by its write-back instead (one
    /// mark per store to `CpuState::v`, however many times the block rewrote the register);
    /// a register written straight to `CpuState::v` is marked here.
    fn mark_v_write(&mut self, reg: Reg) -> Result<(), T1Error> {
        if !self.vcache.holds_written(reg) {
            crate::neon::sync_z(&mut self.asm, reg)?;
        }
        Ok(())
    }

    /// [Compiler::block_vreg_writes] when the lazy V/Z alias needs it, otherwise nothing.
    fn lazy_vreg_writes(&self) -> u32 {
        if self.config.neon_z_alias {
            self.block_vreg_writes()
        } else {
            0
        }
    }

    /// The guest vector registers (bit n = Vn) the block's instructions can write through the
    /// vector cache: the native NEON template destinations and the vector loads.
    fn block_vreg_writes(&self) -> u32 {
        let mut writes = 0u32;
        for inst in self.insts.iter() {
            if let Some(native) = self.native_neon(inst) {
                writes |= native_vreg_writes(native);
                continue;
            }
            match inst.op {
                Op::LoadStore {
                    vector: true,
                    load: true,
                    rt,
                    ..
                } => writes |= 1 << rt,
                Op::LoadStorePair {
                    vector: true,
                    load: true,
                    rt,
                    rt2,
                    ..
                } => writes |= (1 << rt) | (1 << rt2),
                _ => {}
            }
        }
        writes
    }

    /// `SMADDL/UMADDL/SMSUBL/UMSUBL` (and the `SMULL/UMULL` aliases): `ra +/- ext(wn) * ext(wm)`.
    ///
    /// Both 32-bit sources are sign- or zero-extended to 64 bits first, so the low 64 bits of
    /// one `imul` are the exact product.
    fn emit_mul_long(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        ra: Reg,
        sub: bool,
        signed: bool,
    ) -> Result<(), T1Error> {
        self.load_zr(SC0, rn, Size::D32)?;
        self.load_zr(SC1, rm, Size::D32)?;
        if signed {
            self.asm.movsxd_rr(SC0, SC0.with_size(Size::D32))?;
            self.asm.movsxd_rr(SC1, SC1.with_size(Size::D32))?;
        }
        self.asm.imul_rr(SC0, SC1)?;
        if ra == XZR {
            return self.writeback_zr(rd, SC0);
        }
        self.load_zr(SC1, ra, Size::Q64)?;
        if sub {
            self.asm.alu_rr(AluOp::Sub, SC1, SC0)?;
            self.writeback_zr(rd, SC1)
        } else {
            self.asm.alu_rr(AluOp::Add, SC0, SC1)?;
            self.writeback_zr(rd, SC0)
        }
    }

    /// Load \`size\` bytes from \`[base]\` into \`rt\`, with the guest's extension rules.
    fn emit_load(
        &mut self,
        rt: Reg,
        mem: &Mem,
        size: u8,
        signed: bool,
        reg64: bool,
        inst: &Inst,
    ) -> Result<(), T1Error> {
        // A mapped destination is loaded straight into its home, which saves the scratch move
        // and the CpuState store; a value-cache slot is the same deal, and it also makes every
        // later read of the loaded register a register operand. Anything else goes through SC1.
        let target = if rt == XZR { None } else { self.write_reg(rt) };
        let store_back = target.is_none() && rt != XZR;
        let dst = target.unwrap_or(SC1);
        self.guest_access(inst.addr)?;
        match (size, signed, reg64) {
            (8, _, _) => self.asm.mov_rm(dst, mem)?,
            (4, true, true) => self.asm.movsxd_rm(dst, mem)?,
            (4, _, _) => self.asm.mov_rm(dst.with_size(Size::D32), mem)?,
            (2, false, _) => self
                .asm
                .movzx_rm(dst.with_size(Size::D32), mem, Size::W16)?,
            (2, true, true) => self.asm.movsx_rm(dst, mem, Size::W16)?,
            (2, true, false) => self
                .asm
                .movsx_rm(dst.with_size(Size::D32), mem, Size::W16)?,
            (1, false, _) => self.asm.movzx_rm(dst.with_size(Size::D32), mem, Size::B8)?,
            (1, true, true) => self.asm.movsx_rm(dst, mem, Size::B8)?,
            (1, true, false) => self.asm.movsx_rm(dst.with_size(Size::D32), mem, Size::B8)?,
            _ => return Err(unsupported(inst)),
        }
        if store_back {
            self.spill(rt, SC1)?;
        }
        Ok(())
    }

    /// The lazy release barrier ([T1Config::lazy_release]), emitted ahead of the instruction's
    /// own template so that every path that executes the access (plain, vector, pair, a helper
    /// or a region) is covered.
    ///
    /// * A store-release sets `CpuState::rel_pending` (one byte store; the access itself stays
    ///   a `mov`). The mark is set before the store, so a fault in the store only leaves a
    ///   spurious mark, which costs one drain. The exception is the store-release that an RCsc
    ///   load-acquire follows in the same basic block ([Compiler::release_is_xchg]):
    ///   [Compiler::emit_store] makes that one an `xchg`.
    /// * An RCsc load-acquire reads the mark and, when it is set, runs
    ///   `xchg [rel_pending], ch`: `xchg` with memory is implicitly locked, so it drains the
    ///   store buffer (the fence RCsc needs between the store-release and this load) and
    ///   clears the mark in the same instruction (`ch` is zero after the `movzx`). The test is
    ///   dropped where the mark is known clear ([Compiler::mark_before]).
    ///
    /// Neither sequence writes EFLAGS (`jrcxz` branches on rcx), so the flag bookkeeping does
    /// not change; rcx is a scratch register that carries nothing between two guest
    /// instructions. RCpc loads (`LDAPR*`) need nothing: TSO loads already are acquire.
    fn emit_lazy_release(&mut self, inst: &Inst) -> Result<(), T1Error> {
        use rox_a64::MemOrder;
        const _: () = assert!(matches!(STATE, HReg::RDI));
        let off = REL_PENDING_OFF.to_le_bytes();
        // Translation-time knowledge is only used for the instruction the main loop is at.
        let index =
            (self.insts.get(self.index).map(|at| at.addr) == Some(inst.addr)).then_some(self.index);
        match inst.mem_order() {
            MemOrder::Release | MemOrder::LoRelease => {
                let skip = index.is_some_and(|index| {
                    self.release_is_xchg(index) || self.mark_before(index) == Mark::Set
                });
                if !skip {
                    self.asm
                        .mov_mi(&Mem::base_disp(STATE, REL_PENDING_OFF), 1, Size::B8)?;
                }
            }
            MemOrder::Acquire | MemOrder::LoAcquire => {
                if index.is_some_and(|index| self.mark_before(index) == Mark::Clear) {
                    return Ok(());
                }
                // movzx ecx, byte [rdi + rel_pending]
                self.asm
                    .raw(&[0x0f, 0xb6, 0x8f, off[0], off[1], off[2], off[3]])?;
                // jrcxz +6
                self.asm.raw(&[0xe3, 0x06])?;
                // xchg byte [rdi + rel_pending], ch
                self.asm
                    .raw(&[0x86, 0xaf, off[0], off[1], off[2], off[3]])?;
            }
            MemOrder::Plain | MemOrder::AcquirePc => {}
        }
        Ok(())
    }

    /// Whether instruction `index` starts a region block (other edges may enter there).
    fn joins_at(&self, index: usize) -> bool {
        self.cfg
            .as_ref()
            .is_some_and(|cfg| cfg.block_at(index).is_some())
    }

    /// Whether the store-release at `index` is followed, on the straight line to the end of
    /// its basic block and before any other store-release, by an RCsc load-acquire: the
    /// `seq_cst` store-then-load (Dekker) shape. Under [T1Config::lazy_release] such a scalar
    /// store is an `xchg` right away: the fence is certain to run, and one locked store is
    /// cheaper than a plain store plus a separate locked drain.
    fn release_is_xchg(&self, index: usize) -> bool {
        use rox_a64::MemOrder;
        let scalar = matches!(
            self.insts[index].op,
            Op::LoadStore { vector: false, load: false, size, .. } if matches!(size, 1 | 2 | 4 | 8)
        );
        // The system-memory configurations run a store through a helper or a thunk, not
        // through [Compiler::emit_store]: there every store-release keeps the mark.
        if !scalar || self.config.system_mem {
            return false;
        }
        for (next_index, next) in self.insts.iter().enumerate().skip(index + 1) {
            if is_terminator(&next.op) || self.joins_at(next_index) {
                return false;
            }
            match next.mem_order() {
                MemOrder::Acquire | MemOrder::LoAcquire => return true,
                MemOrder::Release | MemOrder::LoRelease => return false,
                MemOrder::Plain | MemOrder::AcquirePc => {}
            }
        }
        false
    }

    /// What translation time knows about `CpuState::rel_pending` right before instruction
    /// `index`, from the ordered accesses before it on its straight-line run. Nothing else in
    /// a run changes the mark: a helper never does, and a signal handler returns through a
    /// block entry, not into the middle of a run.
    fn mark_before(&self, index: usize) -> Mark {
        use rox_a64::MemOrder;
        let mut at = index;
        // The nearest ordered access decides, except that an `xchg`-form store-release only
        // clears a mark it knows to be set (it leaves an unknown one alone, to stay a single
        // store), so the walk continues past it with "clear unless still unknown".
        let mut through_xchg = false;
        loop {
            if at <= self.run_start || self.joins_at(at) {
                return Mark::Unknown;
            }
            at -= 1;
            let before = &self.insts[at];
            if is_terminator(&before.op) {
                return Mark::Unknown;
            }
            match before.mem_order() {
                // It tested the mark and cleared it.
                MemOrder::Acquire | MemOrder::LoAcquire => return Mark::Clear,
                MemOrder::Release | MemOrder::LoRelease => {
                    if self.release_is_xchg(at) {
                        through_xchg = true;
                    } else if through_xchg {
                        // The `xchg` after this one saw a set mark and cleared it.
                        return Mark::Clear;
                    } else {
                        return Mark::Set;
                    }
                }
                MemOrder::Plain | MemOrder::AcquirePc => {}
            }
        }
    }

    /// Store the low \`size\` bytes of \`rt\` to \`[base]\`.
    fn emit_store(&mut self, rt: Reg, mem: &Mem, size: u8, inst: &Inst) -> Result<(), T1Error> {
        let store_size = match size {
            1 => Size::B8,
            2 => Size::W16,
            4 => Size::D32,
            8 => Size::Q64,
            _ => return Err(unsupported(inst)),
        };
        // A store-release under [T1Config::store_release_xchg] is an `xchg` (a full barrier,
        // so a later load-acquire cannot pass it). `xchg` rewrites its register, so the value
        // goes through rcx, which no address the store templates build uses.
        // Under [T1Config::lazy_release] only a store-release that a load-acquire follows in
        // the same basic block takes this form; being a full barrier it also clears the mark
        // an earlier store-release of the block left.
        let lazy = self.config.lazy_release && !self.config.store_release_xchg;
        let lazy_xchg = lazy
            && self.insts.get(self.index).map(|at| at.addr) == Some(inst.addr)
            && self.release_is_xchg(self.index);
        if inst.mem_order().is_release() && (self.config.store_release_xchg || lazy_xchg) {
            self.load_zr(SC1, rt, Size::Q64)?;
            self.guest_access(inst.addr)?;
            self.asm.xchg_mr(mem, SC1.with_size(store_size))?;
            if lazy_xchg && self.mark_before(self.index) == Mark::Set {
                self.asm
                    .mov_mi(&Mem::base_disp(STATE, REL_PENDING_OFF), 0, Size::B8)?;
            }
            return Ok(());
        }
        // A store of XZR is a direct immediate store, no register needed.
        if rt == XZR {
            self.guest_access(inst.addr)?;
            self.asm.mov_mi(mem, 0, store_size)?;
            return Ok(());
        }
        if let Some(reg) = self.read_reg(rt, Use::Materialise)? {
            self.guest_access(inst.addr)?;
            self.asm.mov_mr(mem, reg.with_size(store_size))?;
            return Ok(());
        }
        self.asm.mov_rm(SC1, &self.state_mem(rt))?;
        self.guest_access(inst.addr)?;
        self.asm.mov_mr(mem, SC1.with_size(store_size))?;
        Ok(())
    }

    // -------------------------------------------------------------- pieces

    /// [Compiler::load_zr] for a destination the caller's next host instruction rewrites at
    /// `size`: that write zero-extends a 32-bit result by itself, so when `guest` already
    /// lives in `dst` the self-move is dropped.
    fn load_for_op(&mut self, dst: HReg, guest: Reg, size: Size) -> Result<(), T1Error> {
        if guest != XZR && self.home(guest) == Some(dst) {
            return Ok(());
        }
        self.load_zr(dst, guest, size)
    }

    fn load_zr(&mut self, dst: HReg, guest: Reg, size: Size) -> Result<(), T1Error> {
        if guest == XZR {
            self.asm.mov_ri(dst.with_size(Size::D32), 0)?;
        } else if let Some(reg) = self.read_reg(guest, Use::Plain)? {
            // A 32-bit self-move is the guest's zero-extension; a 64-bit one is nothing (the
            // value already sits in a slot that is also the requested register).
            if size != Size::Q64 || dst != reg {
                self.asm.mov_rr(dst.with_size(size), reg.with_size(size))?;
            }
        } else if let Some(value) = self.known_constant(guest) {
            // The value was set by an earlier constant move of this block: no reload.
            let value = if size == Size::Q64 {
                value
            } else {
                value & 0xffff_ffff
            };
            self.asm.mov_ri(dst.with_size(Size::Q64), value as i64)?;
        } else {
            self.asm
                .mov_rm(dst.with_size(size), &self.state_mem(guest))?;
        }
        Ok(())
    }

    /// The value of unmapped guest register `guest` when the last instruction of this block
    /// that wrote it (before the current one) is a constant move: `ADR`/`ADRP`, or `ORR` with
    /// `XZR` and an immediate.
    ///
    /// The block is straight-line from its entry to the current instruction, so the latest
    /// earlier writer is the one whose value is live; an instruction whose effects are not
    /// modelled counts as a writer of everything.
    fn known_constant(&self, guest: Reg) -> Option<u64> {
        if !self.config.template_shapes || guest == XZR {
            return None;
        }
        for index in (self.run_start..self.index).rev() {
            let op = self.insts[index].op;
            let (_, writes) = guest_effects(&op);
            if writes & (1 << guest) == 0 {
                continue;
            }
            return match op {
                Op::PcRel { rd, target, .. } if rd == guest => Some(target),
                Op::LogicalImm {
                    rd,
                    rn: XZR,
                    imm,
                    op: LogicalOp::Orr,
                    is_64,
                } if rd == guest => Some(if is_64 { imm } else { imm & 0xffff_ffff }),
                _ => None,
            };
        }
        None
    }

    /// Store a result to \`rd\` with XZR semantics (a write to 31 is discarded).
    /// Store `src` to guest `rd`'s `CpuState` slot.
    fn spill(&mut self, rd: Reg, src: HReg) -> Result<(), T1Error> {
        self.asm.mov_mr(&self.state_mem(rd), src)?;
        Ok(())
    }

    fn writeback_zr(&mut self, rd: Reg, src: HReg) -> Result<(), T1Error> {
        if rd == XZR {
            return Ok(());
        }
        // A full 64-bit write: every caller leaves the complete architectural value in src (a
        // 32-bit result is already zero-extended by the host instruction), so a promoted slot
        // does not have to be loaded before it is overwritten.
        if let Some(home) = self.home(rd) {
            if home != src {
                self.asm.mov_rr(home, src)?;
            }
            return Ok(());
        }
        // Write through: the store is what the memory-only template emits, and the slot (when
        // a later instruction reads the register) is one register copy on top of it.
        self.asm.mov_mr(&x_mem(rd), src)?;
        if !self.vc_live || !self.cacheable(rd) {
            return Ok(());
        }
        self.vc_written |= 1 << rd;
        let slot = match (self.values.lookup(rd), self.next_read(rd)) {
            (Some(host), Some(_)) => Some(host),
            (Some(host), None) => {
                self.vc_read_lock |= 1 << host.num();
                self.values.remove(rd);
                None
            }
            // Every caller has read its operands by now: a slot they came from can be reused.
            (None, Some(my)) => self.alloc_value(rd, my, true),
            (None, None) => None,
        };
        if let Some(host) = slot {
            self.vc_write_lock |= 1 << host.num();
            self.cost.value_flushes += 1;
            if host != src {
                self.asm.mov_rr(host, src)?;
            }
        }
        Ok(())
    }

    /// Store a result to \`rd\` with SP semantics (31 is the stack pointer).
    fn writeback_sp(&mut self, rd: Reg, src: HReg) -> Result<(), T1Error> {
        if rd == XZR {
            self.store_sp(src)?;
        } else {
            self.writeback_zr(rd, src)?;
        }
        Ok(())
    }

    /// The host register holding guest base register `rn` (31 means SP).
    ///
    /// A mapped base is used directly, which turns `[sp, #off]` into `[rbp + off]` and
    /// removes the state-pointer load the memory-only map needs. An unmapped base is
    /// materialised into SC0.
    fn base_reg(&mut self, rn: Reg) -> Result<HReg, T1Error> {
        if rn == XZR {
            if let Some(home) = self.sp_now() {
                return Ok(home);
            }
            self.asm.mov_rm(SC0, &sp_mem())?;
            return Ok(SC0);
        }
        if let Some(reg) = self.read_reg(rn, Use::Materialise)? {
            return Ok(reg);
        }
        self.asm.mov_rm(SC0, &self.state_mem(rn))?;
        Ok(SC0)
    }

    /// Store `src` into guest SP, wherever the map put it.
    fn store_sp(&mut self, src: HReg) -> Result<(), T1Error> {
        if let Some(home) = self.sp_now() {
            if home != src {
                self.asm.mov_rr(home, src)?;
            }
        } else {
            self.asm.mov_mr(&sp_mem(), src)?;
        }
        Ok(())
    }

    /// `[STATE + off]` for guest `rn` in a base context (31 means SP), asserting that the
    /// value cache does not hold it.
    fn sp_aware_state_mem(&self, rn: Reg) -> Mem {
        if rn == XZR {
            sp_mem()
        } else {
            self.state_mem(rn)
        }
    }

    /// The home of `rn` in a context where 31 means SP.
    fn sp_aware_home(&self, rn: Reg) -> Option<HReg> {
        if rn == XZR {
            self.sp_now()
        } else {
            self.home(rn)
        }
    }

    /// Materialise SP into `dst`.
    fn load_sp(&mut self, dst: HReg, size: Size) -> Result<(), T1Error> {
        if let Some(home) = self.sp_now() {
            self.asm.mov_rr(dst.with_size(size), home.with_size(size))?;
        } else {
            self.asm.mov_rm(dst.with_size(size), &sp_mem())?;
        }
        Ok(())
    }

    fn emit_shift(&mut self, reg: HReg, shift: Shift, is_64: bool) -> Result<(), T1Error> {
        if shift.amount == 0 {
            return Ok(());
        }
        let op = match shift.kind {
            ShiftType::Lsl => ShiftOp::Shl,
            ShiftType::Lsr => ShiftOp::Shr,
            ShiftType::Asr => ShiftOp::Sar,
            ShiftType::Ror => ShiftOp::Ror,
        };
        self.asm.shift_r(
            op,
            reg.with_size(width(is_64)),
            ShiftCount::Imm(shift.amount & 63),
        )?;
        Ok(())
    }

    fn logical_rr(
        &mut self,
        op: LogicalOp,
        dst: HReg,
        src: HReg,
        size: Size,
    ) -> Result<(), T1Error> {
        match op {
            LogicalOp::And | LogicalOp::AndS | LogicalOp::Bic | LogicalOp::Bics => {
                self.asm.and_rr(dst.with_size(size), src.with_size(size))?
            }
            LogicalOp::Orr | LogicalOp::Orn => {
                self.asm.or_rr(dst.with_size(size), src.with_size(size))?
            }
            LogicalOp::Eor | LogicalOp::Eon => {
                self.asm.xor_rr(dst.with_size(size), src.with_size(size))?
            }
        }
        Ok(())
    }

    fn logical_ri(&mut self, op: LogicalOp, dst: HReg, imm: i64) -> Result<(), T1Error> {
        match op {
            LogicalOp::And | LogicalOp::AndS | LogicalOp::Bic | LogicalOp::Bics => {
                self.asm.and_ri(dst.with_size(Size::D32), imm)?
            }
            LogicalOp::Orr | LogicalOp::Orn => self.asm.or_ri(dst.with_size(Size::D32), imm)?,
            LogicalOp::Eor | LogicalOp::Eon => self.asm.xor_ri(dst.with_size(Size::D32), imm)?,
        }
        Ok(())
    }

    // ------------------------------------------------ cache-aware operands

    /// Apply a two-operand ALU op whose second operand is guest `rm`.
    ///
    /// This is the value cache's main read path: when the register has a host register (a static
    /// home or a promoted cache slot) the operation becomes a register-register form, otherwise
    /// it keeps the pre-cache memory operand.
    fn alu_guest(&mut self, op: AluOp, dst: HReg, rm: Reg, size: Size) -> Result<(), T1Error> {
        match self.read_reg(rm, Use::Plain)? {
            Some(src) => self
                .asm
                .alu_rr(op, dst.with_size(size), src.with_size(size))?,
            None => self
                .asm
                .alu_rm(op, dst.with_size(size), &self.state_mem(rm))?,
        }
        Ok(())
    }

    /// Compare guest `rn` against the host register `src` (CMP/CMN with a register operand).
    fn cmp_guest(&mut self, rn: Reg, src: HReg, size: Size) -> Result<(), T1Error> {
        match self.read_reg(rn, Use::Plain)? {
            Some(dst) => self
                .asm
                .alu_rr(AluOp::Cmp, dst.with_size(size), src.with_size(size))?,
            None => self
                .asm
                .alu_mr(AluOp::Cmp, &self.state_mem(rn), src.with_size(size))?,
        }
        Ok(())
    }

    /// Test guest `rn` against the host register `src` (the TST/BICS shape).
    fn test_guest(&mut self, rn: Reg, src: HReg, size: Size) -> Result<(), T1Error> {
        match self.read_reg(rn, Use::Plain)? {
            Some(dst) => self.asm.test_rr(dst.with_size(size), src.with_size(size))?,
            None => self.asm.test_mr(&self.state_mem(rn), src.with_size(size))?,
        }
        Ok(())
    }

    /// Apply a two-operand ALU op to guest `rn` in place, reading and writing its host register.
    ///
    /// A host destination is updated at the guest width, which is safe even for a 32-bit op (the
    /// write zero-extends); the memory form is only used where the old code used it.
    fn alu_guest_inplace(
        &mut self,
        op: AluOp,
        rn: Reg,
        src: HReg,
        size: Size,
        is_64: bool,
    ) -> Result<(), T1Error> {
        match self.rw_reg(rn, is_64)? {
            Some(dst) => self
                .asm
                .alu_rr(op, dst.with_size(size), src.with_size(size))?,
            None => self
                .asm
                .alu_mr(op, &self.state_mem(rn), src.with_size(size))?,
        }
        Ok(())
    }

    /// Apply a two-operand ALU op to guest `rn` in place, with guest `rm` as the second operand.
    ///
    /// This is the unshifted in-place shape. A home or cache slot absorbs the operation
    /// directly; an unmapped 64-bit destination keeps the memory form and needs at most one
    /// load for the second operand; an unmapped 32-bit destination goes through a 32-bit host
    /// register, because the guest write has to clear the upper half and a 32-bit memory form
    /// would leave it stale. In that last case the second operand is folded into the ALU
    /// instruction instead of being copied into a scratch first, which is the difference
    /// between load/op/store and load/copy/op/store.
    fn alu_guest_inplace_reg(
        &mut self,
        op: AluOp,
        rn: Reg,
        rm: Reg,
        size: Size,
        is_64: bool,
    ) -> Result<(), T1Error> {
        if let Some(dst) = self.rw_reg(rn, is_64)? {
            return self.alu_guest(op, dst, rm, size);
        }
        if is_64 {
            // Keep the memory destination: the ALU writes CpuState directly.
            match self.read_reg(rm, Use::Plain)? {
                Some(src) => {
                    self.asm
                        .alu_mr(op, &self.state_mem(rn), src.with_size(size))?;
                }
                None if rm == XZR => {
                    self.asm.alu_mi(op, &self.state_mem(rn), 0, Size::Q64)?;
                }
                None => {
                    self.asm.mov_rm(SC1, &self.state_mem(rm))?;
                    self.asm
                        .alu_mr(op, &self.state_mem(rn), SC1.with_size(size))?;
                }
            }
            Ok(())
        } else {
            // A 32-bit guest write must clear the upper half: load the destination at 32 bits,
            // fold the source in, and write the zero-extended result back with one store.
            self.load_zr(SC0, rn, size)?;
            self.alu_guest(op, SC0, rm, size)?;
            self.writeback_zr(rn, SC0)
        }
    }
}

/// Most instructions of a callee that is inlined at its call site ([`T1Config::inline_calls`]).
const INLINE_CALLEE_INSNS: usize = 20;

/// Most instructions of a calling block that takes an inlined callee.
const INLINE_CALLER_INSNS: usize = 48;

/// Cut a decoded block (straight-line code with forward conditional branches, ending in the
/// one terminator the caller refines) into region blocks appended to `out`, whose first new
/// index is `base`. Returns the index of the last block; its `end` is a placeholder.
///
/// `None` when the list has a shape the plan does not take: a backward branch, a branch that
/// is always or never taken, or any other terminator before the end.
fn inline_blocks(
    insts: &[Inst],
    base: usize,
    out: &mut Vec<crate::region::RegionBlock>,
) -> Option<usize> {
    use crate::region::{BlockEnd, Edge, LabelFlags, RegionBlock};
    let (last, body) = insts.split_last()?;
    let first = insts[0].addr;
    let end = first + 4 * insts.len() as u64;
    let cond_target = |inst: &Inst| match inst.op {
        Op::CondBranch { target, cond } => {
            Some((!matches!(cond, Cond::Al | Cond::Nv)).then_some(target))
        }
        Op::CompareBranch { target, .. } | Op::TestBranch { target, .. } => Some(Some(target)),
        _ => None,
    };
    // Block starts: the entry, the instruction after each conditional branch, and every
    // instruction a branch of this list reaches.
    let mut starts: Vec<u64> = alloc::vec![first];
    for (index, inst) in body.iter().enumerate() {
        if inst.addr != first + 4 * index as u64 {
            return None;
        }
        match cond_target(inst) {
            Some(Some(target)) => {
                if target <= inst.addr && target >= first {
                    return None;
                }
                starts.push(inst.addr + 4);
                if target > inst.addr && target < end {
                    starts.push(target);
                }
            }
            Some(None) => return None,
            None if is_terminator(&inst.op) => return None,
            None => {}
        }
    }
    if last.addr != end - 4 || cond_target(last).is_some() {
        return None;
    }
    starts.sort_unstable();
    starts.dedup();
    let index_of = |pc: u64| starts.binary_search(&pc).ok().map(|i| (base + i) as u16);
    for (i, &start) in starts.iter().enumerate() {
        let stop = starts.get(i + 1).copied().unwrap_or(end);
        let from = ((start - first) / 4) as usize;
        let to = ((stop - first) / 4) as usize;
        let block = &insts[from..to];
        let tail = block[block.len() - 1];
        let next = Edge::Block((base + i + 1) as u16);
        let block_end = match cond_target(&tail) {
            Some(Some(target)) => BlockEnd::Cond {
                taken: match index_of(target) {
                    Some(to) if target < end => Edge::Block(to),
                    _ => Edge::Exit { target, dirty: 0 },
                },
                fallthrough: next,
            },
            // The last block's end is set by the caller.
            _ => BlockEnd::Fall(next),
        };
        out.push(RegionBlock {
            pc: start,
            insts: block.to_vec(),
            weight: 1,
            end: block_end,
            entry_flags: LabelFlags::Parked,
        });
    }
    Some(base + starts.len() - 1)
}

// ---------------------------------------------------------------- helpers

/// Decode up to max_insns instructions of the block at entry_pc into `out`.
///
/// Translation and the flag analysis share this routine so both agree on block boundaries: the
/// block ends at the first terminator or after the instruction limit, whichever comes first.
/// With `split_at_unsupported`, it also ends just before an instruction with no template and
/// just before a fetch fault on a later instruction (the executable prefix is a valid block).
/// A fetch failure on the first instruction still truncates `out` back to where this block
/// started, so a caller decoding into a larger buffer leaves no partial block behind.
///
/// A superblock (`side_exits > 0`) is decoded in the ordinary form first: at most
/// [`STRAIGHT_SIDE_EXITS`] forward side exits within the instruction limit, because straight-line
/// code gains little from more and pays for the duplicated tails in translation time. Where
/// that form stopped at a conditional branch or at the limit, the loop form is tried as well:
/// up to twice the instruction limit and `side_exits` side exits, branches to a PC before the
/// entry included. It replaces the ordinary form only when it is a self-loop (it ends in a
/// conditional branch back to its entry) whose side exits all leave the loop body (see
/// [loop_exits_leave]); such a body then translates as one block with loop homes and its
/// one-instruction `if`s inside it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_block_into<M: Memory>(
    mem: &M,
    entry_pc: u64,
    max_insns: usize,
    persona: &Persona,
    out: &mut Vec<Inst>,
    split_at_unsupported: bool,
    helpers: crate::helper::Coverage,
    side_exits: usize,
) -> Result<(), T1Error> {
    if max_insns == 0 {
        return Err(T1Error::EmptyBlock);
    }
    let start = out.len();
    decode_block_form(
        mem,
        entry_pc,
        max_insns,
        persona,
        out,
        split_at_unsupported,
        helpers,
        side_exits.min(STRAIGHT_SIDE_EXITS),
        false,
    )?;
    if side_exits <= STRAIGHT_SIDE_EXITS || max_insns < LOOP_FORM_MIN_INSNS {
        return Ok(());
    }
    // The loop form only differs where the ordinary form stopped at a conditional branch it
    // could have continued through (the side-exit cap, a branch to before the entry) or at the
    // instruction limit; anything else would end it at the same instruction.
    let straight_end = out.len();
    let extendable = straight_end - start == max_insns
        || out[start..].last().is_some_and(|inst| match inst.op {
            Op::CondBranch { target, cond } => {
                !matches!(cond, Cond::Al | Cond::Nv) && (target > inst.addr || target < entry_pc)
            }
            Op::CompareBranch { target, .. } | Op::TestBranch { target, .. } => {
                target > inst.addr || target < entry_pc
            }
            // A body that jumps back to its entry may have a second arm after the jump
            // (`b.cs 2f; ...; b loop; 2: ...; b loop`), which only the loop form decodes.
            Op::Branch { target } => target == entry_pc,
            _ => false,
        });
    if !extendable {
        return Ok(());
    }
    if decode_block_form(
        mem,
        entry_pc,
        max_insns * 2,
        persona,
        out,
        split_at_unsupported,
        helpers,
        side_exits,
        true,
    )
    .is_err()
    {
        out.truncate(straight_end);
        return Ok(());
    }
    // The loop form may have continued past an unconditional back-edge into a second arm
    // and then stopped somewhere that is not a back-edge: the body ends at the last one.
    if !out[straight_end..]
        .last()
        .is_some_and(|inst| is_back_edge(&inst.op, entry_pc))
        && let Some(last) = out[straight_end..]
            .iter()
            .rposition(|inst| matches!(inst.op, Op::Branch { target } if target == entry_pc))
    {
        out.truncate(straight_end + last + 1);
    }
    let self_loop = out[straight_end..]
        .last()
        .is_some_and(|inst| is_back_edge(&inst.op, entry_pc));
    if self_loop && loop_exits_leave(&out[straight_end..], entry_pc) {
        out.drain(start..straight_end);
    } else {
        out.truncate(straight_end);
    }
    Ok(())
}

/// Whether `op` jumps back to the block entry `entry_pc`: the last instruction of a self-loop.
pub(crate) fn is_back_edge(op: &Op, entry_pc: u64) -> bool {
    match *op {
        Op::CondBranch { cond, target } => !matches!(cond, Cond::Nv) && target == entry_pc,
        Op::CompareBranch { target, .. }
        | Op::TestBranch { target, .. }
        | Op::Branch { target } => target == entry_pc,
        _ => false,
    }
}

/// Whether every side exit of a decoded loop form leaves the loop body.
///
/// A branch to a PC outside `[entry, back-edge]` ends the loop (a mismatch, a found key); one
/// into the body is an `if` around part of it and is likely taken on many iterations, and every
/// taken side exit costs the loop homes a write-back and a reload. A branch over one plain
/// instruction stays inside the block (see [Compiler::skip_candidate]).
fn loop_exits_leave(insts: &[Inst], entry_pc: u64) -> bool {
    let Some((back, body)) = insts.split_last() else {
        return false;
    };
    body.iter().enumerate().all(|(index, inst)| {
        let target = match inst.op {
            Op::CondBranch { target, .. }
            | Op::CompareBranch { target, .. }
            | Op::TestBranch { target, .. } => target,
            _ => return true,
        };
        if target < entry_pc || target > back.addr {
            return true;
        }
        if target == inst.addr.wrapping_add(8) {
            return body
                .get(index + 1)
                .is_some_and(|next| skippable_op(&next.op));
        }
        // A forward branch over several instructions stays inside the block as a hop (see
        // [Compiler::hop_candidate]) when the instructions it jumps over are plain.
        target > inst.addr && hop_body_ok(&insts[index + 1..], target, entry_pc)
    })
}

/// Whether a forward branch may hop over the instructions of `rest` up to the one at `target`
/// inside the block: plain loop-home templates only, plus an unconditional branch as the last
/// one jumped over (the end of an `if` arm, `b loop`), and `target` must be one of them.
fn hop_body_ok(rest: &[Inst], target: u64, entry_pc: u64) -> bool {
    let Some(land) = rest.iter().position(|inst| inst.addr == target) else {
        return false;
    };
    land >= 2
        && rest[..land].iter().enumerate().all(|(k, inst)| {
            loop_safe(&inst.op)
                || (k + 1 == land && matches!(inst.op, Op::Branch { target } if target == entry_pc))
        })
}

/// The instructions a superblock branch may jump over inside the block: plain integer
/// data-processing templates that cannot fault, leave the block, read or define the guest
/// flags, touch the vector cache or be remembered as a known constant.
fn skippable_op(op: &Op) -> bool {
    match *op {
        Op::AddSubImm { rd, op, .. } | Op::AddSubReg { rd, op, .. } => {
            !op.sets_flags() && rd != XZR
        }
        Op::LogicalReg { rd, op, .. } => !op.sets_flags() && rd != XZR,
        Op::LogicalImm { rd, rn, op, .. } => !op.sets_flags() && rd != XZR && rn != XZR,
        Op::MoveWide { rd, .. } => rd != XZR,
        _ => false,
    }
}

/// Most side exits of a superblock that is not a self-loop (see [decode_block_into]).
pub(crate) const STRAIGHT_SIDE_EXITS: usize = 3;

/// The loop form of [decode_block_into] is only tried under an instruction limit of at least
/// this many; a deliberately tiny limit (single-stepping, tests) keeps its exact meaning.
const LOOP_FORM_MIN_INSNS: usize = 16;

/// One decode of [decode_block_into]: `backward` lets a side exit go to a PC before the entry.
#[allow(clippy::too_many_arguments)]
fn decode_block_form<M: Memory>(
    mem: &M,
    entry_pc: u64,
    max_insns: usize,
    persona: &Persona,
    out: &mut Vec<Inst>,
    split_at_unsupported: bool,
    helpers: crate::helper::Coverage,
    side_exits: usize,
    backward: bool,
) -> Result<(), T1Error> {
    let start = out.len();
    let mut pc = entry_pc;
    let mut sides = 0;
    // Forward branch targets seen so far (loop form): an unconditional back-edge whose next
    // instruction is one of them ends an `if` arm, and the other arm follows it.
    let mut forward: [u64; 8] = [u64::MAX; 8];
    let mut forward_len = 0usize;
    for _ in 0..max_insns {
        let word = match mem.fetch(pc) {
            Ok(word) => word,
            Err(error) => {
                // A fault on a *later* instruction is only taken when the guest reaches it, so
                // the executable prefix can be translated as an ordinary fall-through block.
                // The dispatcher then fetches the faulting PC and reports the abort exactly as
                // the interpreter would. An entry point that cannot be fetched still refuses
                // the whole block.
                if split_at_unsupported && out.len() > start {
                    break;
                }
                out.truncate(start);
                return Err(T1Error::Fetch { pc, error });
            }
        };
        let inst = decode(word, pc, persona);
        // The block boundary cannot be placed before an unsupported instruction unless at least
        // one instruction belongs to the prefix; an empty block is the refusal case and keeps
        // its old meaning (one T0 fallback step for this PC). An instruction the helper
        // template covers is not "unsupported" for this purpose: splitting before it would
        // give the SVE instruction a block of its own and drop the scalar prefix out of the
        // mixed block that the template exists to keep in the JIT.
        if split_at_unsupported
            && out.len() > start
            && !is_translatable(&inst.op)
            && !helpers.covers(&inst.op, inst.word)
        {
            break;
        }
        // A system instruction with a machine side effect ends the block even though it is a
        // helper call: the next instruction must be translated under the regime, TLB or code
        // cache the instruction installed, and the dispatcher has to republish or apply it
        // before that instruction runs. The thunk reports the need through the machine's own
        // pending flags; the boundary is what turns it into a dispatcher turn.
        let machine_turn = helpers.sysreg && crate::helper::needs_machine_turn(&inst.op, inst.word);
        let mut stop = is_terminator(&inst.op) || machine_turn;
        // A superblock keeps going through the fall-through of a forward conditional branch;
        // the taken path becomes a side exit. A branch back into the block (to its entry or
        // after it: a loop back-edge) still ends the block, so a loop body stays a self-loop;
        // in the loop form a branch to a PC before the entry is just another way out.
        if stop
            && !machine_turn
            && sides < side_exits
            && let Op::CondBranch { target, .. }
            | Op::CompareBranch { target, .. }
            | Op::TestBranch { target, .. } = inst.op
            && (target > pc || (backward && target < entry_pc))
            && !matches!(
                inst.op,
                Op::CondBranch {
                    cond: Cond::Al | Cond::Nv,
                    ..
                }
            )
        {
            sides += 1;
            stop = false;
            if backward && target > pc && forward_len < forward.len() {
                forward[forward_len] = target;
                forward_len += 1;
            }
        }
        if stop
            && backward
            && !machine_turn
            && matches!(inst.op, Op::Branch { target } if target == entry_pc)
            && forward[..forward_len].contains(&pc.wrapping_add(4))
        {
            stop = false;
        }
        out.push(inst);
        pc = pc.wrapping_add(4);
        if stop {
            break;
        }
    }
    Ok(())
}

/// Decode one block into a fresh list, for the kill switch's non-caching path.
pub(crate) fn decode_block_limited<M: Memory>(
    mem: &M,
    entry_pc: u64,
    max_insns: usize,
    persona: &Persona,
    split_at_unsupported: bool,
    helpers: crate::helper::Coverage,
    side_exits: usize,
) -> Result<Vec<Inst>, T1Error> {
    // Most blocks are short even when the configured limit is 64; a smaller initial capacity
    // avoids reserving a 64-instruction buffer for every decoded block.
    let mut insts = Vec::with_capacity(max_insns.min(8));
    decode_block_into(
        mem,
        entry_pc,
        max_insns,
        persona,
        &mut insts,
        split_at_unsupported,
        helpers,
        side_exits,
    )?;
    Ok(insts)
}

/// A single x86 extend that implements an 'immr == 0' bitfield alias.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BitfieldExtend {
    /// Zero-extend the low n bits: movzx (a 32-bit mov when n is 32).
    Zero(u32),
    /// Sign-extend the low n bits: movsx (movsxd when n is 32).
    Sign(u32),
}

/// How [Compiler::emit_bitfield] lowers one SBFM/UBFM/BFM encoding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BitfieldShape {
    /// The destination is XZR: the instruction has no architectural effect (and sets no flags).
    Discard,
    /// A copy of the source, with the W-form zero-extension.
    Copy,
    /// One x86 extend instruction.
    Extend(BitfieldExtend),
    /// The general shift/mask/insert templates.
    Generic,
}

/// Classify a bitfield encoding for [Compiler::emit_bitfield] and [clobbers_flags].
///
/// The two callers must agree exactly: the emitter decides the instructions and the flag
/// bookkeeping decides whether they need a pushfq/popfq around them, so both derive the answer
/// from this one function.
fn bitfield_shape(
    rd: Reg,
    rn: Reg,
    lsb: u8,
    width: u8,
    op: BitfieldOp,
    is_64: bool,
) -> BitfieldShape {
    let bits = if is_64 { 64u32 } else { 32u32 };
    let imms = u32::from(width).saturating_sub(1);
    let immr = u32::from(lsb);
    if rd == XZR {
        return BitfieldShape::Discard;
    }
    if imms >= bits || immr >= bits {
        return BitfieldShape::Generic;
    }
    let field_width = if imms >= immr {
        imms - immr + 1
    } else {
        imms + 1
    };
    if immr == 0 && op == BitfieldOp::Bfm && rd == rn {
        // BFXIL that inserts the low bits of the destination into its own low bits: a copy from
        // the (identical) source, which for a W form still has to zero the upper half.
        return BitfieldShape::Copy;
    }
    if immr == 0 && field_width == bits {
        // Identity for UBFM/SBFM, and "copy the source" for a full-width BFM.
        return BitfieldShape::Copy;
    }
    if immr == 0 && op != BitfieldOp::Bfm {
        match (op, field_width) {
            (BitfieldOp::Ubfm, 8 | 16) => {
                return BitfieldShape::Extend(BitfieldExtend::Zero(field_width));
            }
            (BitfieldOp::Sbfm, 8 | 16) => {
                return BitfieldShape::Extend(BitfieldExtend::Sign(field_width));
            }
            (BitfieldOp::Ubfm, 32) if bits == 64 => {
                return BitfieldShape::Extend(BitfieldExtend::Zero(32));
            }
            (BitfieldOp::Sbfm, 32) if bits == 64 => {
                return BitfieldShape::Extend(BitfieldExtend::Sign(32));
            }
            _ => {}
        }
    }
    BitfieldShape::Generic
}

/// The low `width` bits set (0..=64).
fn ones(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

/// The x86 ALU operation behind a guest logical operation.
fn logical_alu(op: LogicalOp) -> AluOp {
    match op {
        LogicalOp::And | LogicalOp::AndS | LogicalOp::Bic | LogicalOp::Bics => AluOp::And,
        LogicalOp::Orr | LogicalOp::Orn => AluOp::Or,
        LogicalOp::Eor | LogicalOp::Eon => AluOp::Xor,
    }
}

/// The immediate an x86 and/or/xor/test can encode for a guest logical operand.
///
/// A 64-bit immediate operand is sign-extended, so only values in the i32 range (including
/// the negative ones that stand for high masks) are expressible; whatever does not fit falls
/// back to the register form.
fn logical_imm32(value: u64, is_64: bool) -> Option<i64> {
    if is_64 {
        i32::try_from(value as i64).ok().map(i64::from)
    } else if value <= u64::from(u32::MAX) {
        Some(value as i64)
    } else {
        None
    }
}

/// Operand width for a 32- or 64-bit guest instruction.
fn width(is_64: bool) -> Size {
    if is_64 { Size::Q64 } else { Size::D32 }
}

/// Mask of the guest register width.
fn width_mask(is_64: bool) -> u64 {
    if is_64 { u64::MAX } else { 0xffff_ffff }
}

/// Mask of every other `shift`-bit group, at the operand width.
///
/// This is the mask of one [Compiler::emit_swap_groups] fold: `0x5555...` for a one-bit shift,
/// `0x3333...` for two and `0x0F0F...` for four.
fn bit_group_mask(shift: u8, is_64: bool) -> u64 {
    let bits = if is_64 { 64 } else { 32 };
    let mut mask = 0u64;
    let mut at = 0u32;
    while at < bits {
        mask |= ((1u64 << shift) - 1) << at;
        at += u32::from(shift) * 2;
    }
    mask
}

/// The REX prefix for one opcode at `size` over `reg` and `rm`, or nothing when the width is
/// at most 32 bits and both operands are in the low eight registers.
fn emit_rex(asm: &mut Assembler, size: Size, reg: HReg, rm: HReg) -> Result<(), T1Error> {
    let rex = 0x40
        | if size == Size::Q64 { 0x08 } else { 0 }
        | (((reg.num() >> 3) & 1) << 2)
        | ((rm.num() >> 3) & 1);
    if rex != 0x40 {
        asm.raw(&[rex])?;
    }
    Ok(())
}

/// `bsr dst, src`: the index of the most significant set bit, undefined for a zero source.
///
/// The encoder has no `bsr` wrapper; the bytes are the documented `0F BD /r`.
fn emit_bsr(asm: &mut Assembler, dst: HReg, src: HReg) -> Result<(), T1Error> {
    debug_assert_eq!(dst.size(), src.size());
    emit_rex(asm, dst.size(), dst, src)?;
    Ok(asm.raw(&[0x0F, 0xBD, 0xC0 | ((dst.num() & 7) << 3) | (src.num() & 7)])?)
}

/// `popcnt dst, src` (F3 REX 0F B8 /r).
fn emit_popcnt(asm: &mut Assembler, dst: HReg, src: HReg) -> Result<(), T1Error> {
    debug_assert_eq!(dst.size(), src.size());
    asm.raw(&[0xF3])?;
    emit_rex(asm, dst.size(), dst, src)?;
    Ok(asm.raw(&[0x0F, 0xB8, 0xC0 | ((dst.num() & 7) << 3) | (src.num() & 7)])?)
}

/// `bsf dst, src`: the index of the least significant set bit; ZF is set (and `dst` undefined)
/// for a zero source.
fn emit_bsf(asm: &mut Assembler, dst: HReg, src: HReg) -> Result<(), T1Error> {
    debug_assert_eq!(dst.size(), src.size());
    emit_rex(asm, dst.size(), dst, src)?;
    Ok(asm.raw(&[0x0F, 0xBC, 0xC0 | ((dst.num() & 7) << 3) | (src.num() & 7)])?)
}

/// `bswap reg`: reverse the bytes of a 32- or 64-bit register.
///
/// The encoder has no `bswap` wrapper; the opcode is `0F C8+rd`, with REX.W for the 64-bit
/// form and REX.B for the high registers. A 32-bit `bswap` clears the upper half, which is
/// the guest `W`-form rule.
fn emit_bswap(asm: &mut Assembler, reg: HReg) -> Result<(), T1Error> {
    let rex = 0x40 | if reg.size() == Size::Q64 { 0x08 } else { 0 } | ((reg.num() >> 3) & 1);
    if rex != 0x40 {
        asm.raw(&[rex])?;
    }
    Ok(asm.raw(&[0x0F, 0xC8 | (reg.num() & 7)])?)
}

/// \`[STATE + off]\` for guest \`Xn\`.
/// Emit `shrd dst, src, imm8` at the operand width.
///
/// The encoder has no `shrd` method yet; the instruction is small enough to spell here. The
/// ModRM `reg` field is the source and `r/m` the destination, so REX.R extends the source and
/// REX.B the destination.
fn emit_shrd(asm: &mut Assembler, dst: HReg, src: HReg, imm: u8) -> Result<(), rox_asm::Error> {
    debug_assert_eq!(dst.size(), src.size());
    let size = dst.size();
    debug_assert!(matches!(size, Size::D32 | Size::Q64));
    let rex = 0x40
        | if size == Size::Q64 { 0x08 } else { 0 }
        | if src.num() >= 8 { 0x04 } else { 0 }
        | if dst.num() >= 8 { 0x01 } else { 0 };
    let mut bytes = [0u8; 5];
    let mut len = 0;
    if rex != 0x40 {
        bytes[len] = rex;
        len += 1;
    }
    bytes[len] = 0x0f;
    bytes[len + 1] = 0xac;
    bytes[len + 2] = 0xc0 | ((src.num() & 7) << 3) | (dst.num() & 7);
    bytes[len + 3] = imm;
    asm.raw(&bytes[..len + 4])
}

fn x_mem(reg: Reg) -> Mem {
    debug_assert!(reg < XZR);
    Mem::base_disp(STATE, X_OFF + X_STRIDE * i32::from(reg))
}

/// `[STATE + off]` for the upper half of guest `Xn`.
///
/// Clearing these four bytes is the whole effect of a 32-bit self-copy on an unmapped
/// register, so it gets its own memory operand.
fn x_hi_mem(reg: Reg) -> Mem {
    debug_assert!(reg < XZR);
    Mem::base_disp(STATE, X_OFF + X_STRIDE * i32::from(reg) + 4)
}

/// `[STATE + off]` for guest SP.
/// `[STATE + off]` of a guest register in region numbering (31 is SP).
fn guest_slot(guest: u8) -> Mem {
    if guest == BORROW_SP {
        sp_mem()
    } else {
        x_mem(guest)
    }
}

fn sp_mem() -> Mem {
    Mem::base_disp(STATE, SP_OFF)
}

/// \`[STATE + off]\` for the guest PC.
fn pc_mem() -> Mem {
    Mem::base_disp(STATE, PC_OFF)
}

/// \`[STATE + off]\` for the guest NZCV word.
fn nzcv_mem() -> Mem {
    Mem::base_disp(STATE, NZCV_OFF)
}

/// Whether the caller-continuation flag analysis runs under this configuration.
///
/// It needs liveness (the whole analysis) and the strict boundary convention: under AbiFlags
/// the flags are dead at every boundary, so following a return would be pointless.
fn flags_analysis_on(config: &T1Config) -> bool {
    config.flag_liveness && config.flags_policy == FlagsPolicy::Strict
}

/// One byte of the host-form `CpuState::nzcv` ([`crate::abi::nzcv_to_host`]): byte 1 holds N
/// at bit 7, Z at 6 and the inverted carry at 0; byte 0 holds V at bit 0.
///
/// A `test` on one byte decides every one-bit Arm condition with a small immediate.
fn nzcv_byte_mem(offset: i32) -> Mem {
    Mem::base_disp(STATE, NZCV_OFF + offset)
}

/// The `CpuState` displacement of guest `Xn`.
///
/// [`Compiler::emit_bt`] encodes its memory form by hand, so it needs the displacement rather
/// than an assembled [`Mem`].
fn x_disp(reg: Reg) -> i32 {
    X_OFF + X_STRIDE * i32::from(reg)
}

/// Load the invocation's [`CallFrame`] pointer into `base` (`CpuState::jit_frame`).
///
/// No host register is reserved for the frame: a site that needs a frame field loads the
/// pointer into a scratch register first and addresses the field with [frame_mem].
fn load_frame(asm: &mut Assembler, base: HReg) -> Result<(), T1Error> {
    asm.mov_rm(base, &Mem::base_disp(STATE, FRAME_PTR_OFF))?;
    Ok(())
}

/// `[base + off]`: one field of the invocation frame whose pointer [load_frame] put in `base`.
fn frame_mem(base: HReg, off: i32) -> Mem {
    Mem::base_disp(base, off)
}

/// `[STATE + off]`: one of the invocation words that live in `CpuState` ([`HOST_SP_OFF`],
/// [`HOST_LIMIT_OFF`], [`DISPATCH_OFF`]), which the call, exit and probe paths reach without
/// a scratch register or a second load.
fn state_mem(off: i32) -> Mem {
    Mem::base_disp(STATE, off)
}

fn unsupported(inst: &Inst) -> T1Error {
    T1Error::Unsupported {
        pc: inst.addr,
        word: inst.word,
        what: op_name(&inst.op),
    }
}

/// The base register of a load/store address, if the form has one.
fn address_base(addr: &MemAddr) -> Option<Reg> {
    match *addr {
        MemAddr::Offset { rn, .. }
        | MemAddr::PreIndex { rn, .. }
        | MemAddr::PostIndex { rn, .. }
        | MemAddr::Register { rn, .. } => Some(rn),
        MemAddr::Literal { .. } => None,
    }
}

/// The amount a register-offset access shifts its index by, in bits.
///
/// A decoded extend form carries amount == 0 and puts the S=1 scale in shift (the log2 of the
/// access size), while an LSL form carries the shift itself. Values up to three fold into an
/// x86 SIB scale; anything larger has to be applied with an explicit shift.
fn register_offset_amount(extend: Option<Extend>, shift: u8, access_size: u8) -> u8 {
    match extend {
        Some(ext) => {
            if ext.amount != 0 {
                ext.amount
            } else if shift != 0 {
                access_size.trailing_zeros() as u8
            } else {
                0
            }
        }
        None => shift,
    }
}

/// Whether addressing this access writes EFLAGS.
///
/// The scaled register-offset path only uses mov-class instructions and lea; the fallback (and
/// the pre-change template) materialises the shifted offset with a shift.
fn address_clobbers_flags(addr: &MemAddr, access_size: u8, template_shapes: bool) -> bool {
    match *addr {
        MemAddr::Register { extend, shift, .. } => {
            if template_shapes {
                register_offset_amount(extend, shift, access_size) > 3
            } else {
                extend.is_some() || shift != 0
            }
        }
        _ => false,
    }
}

/// The guest vector registers (bit n = Vn) a native NEON template writes.
fn native_vreg_writes(native: crate::neon::Native) -> u32 {
    let mut writes = match native.dest() {
        Some(vd) => 1u32 << vd,
        None => 0,
    };
    let loaded = match native {
        crate::neon::Native::Ld1Multi {
            rt,
            load: true,
            count,
            ..
        } => Some((rt, count)),
        crate::neon::Native::Ld4 { rt, .. } => Some((rt, 4)),
        crate::neon::Native::Ld2 { rt, .. } => Some((rt, 2)),
        _ => None,
    };
    if let Some((rt, count)) = loaded {
        for i in 0..count {
            writes |= 1 << ((rt + i) % 32);
        }
    }
    writes
}

/// Whether the block-local vector register cache is used for this configuration.
///
/// It needs the native NEON templates, no single-step blocks, and either the user-mode memory
/// model or the system inline TLB (so vector loads and stores stay native and cache-aware).
fn vcache_enabled(config: &T1Config) -> bool {
    config.native_neon
        && config.neon_vreg_cache
        && !config.single_step
        && (!config.system_mem || config.system_tlb.is_some())
}

/// Whether an instruction neither reads nor writes `CpuState::v`, never leaves the block
/// mid-way, never calls out and never touches `xmm8`..`xmm15`, so the vector cache survives it
/// unchanged. Vector loads and stores are cache-aware themselves.
fn vcache_transparent(op: &Op) -> bool {
    matches!(
        op,
        Op::Nop
            | Op::AddSubImm { .. }
            | Op::AddSubReg { .. }
            | Op::AddSubExtended { .. }
            | Op::LogicalImm { .. }
            | Op::LogicalReg { .. }
            | Op::MoveWide { .. }
            | Op::CondSelect { .. }
            | Op::CondCompare { .. }
            | Op::Bitfield { .. }
            | Op::Extract { .. }
            | Op::PcRel { .. }
            | Op::Madd { .. }
            | Op::MulLong { .. }
            | Op::MulHigh { .. }
            | Op::VarShift { .. }
            | Op::MinMax { .. }
            | Op::Div { .. }
            | Op::Count { .. }
            | Op::LoadStore { .. }
            | Op::LoadStorePair { .. }
            | Op::System {
                op: SysOp::Nop | SysOp::Hint(_) | SysOp::Yield
            }
    )
}

/// Plain ALU instructions an SDIV/UDIV's remainder may wait across for its MSUB (see
/// `Compiler::div_remainder_fusable`).
const DIV_REM_WINDOW: usize = 4;

/// Whether the instruction installs the architectural flag tuple through a helper call.
///
/// Only `MSR NZCV` does: it writes all four bits into `CpuState::nzcv` from inside the callee,
/// while every other helper leaves the tuple the park produced untouched.
fn writes_guest_flags(op: &Op) -> bool {
    sve_writes_nzcv(op)
        || matches!(
            op,
            Op::System {
                op: SysOp::Msr {
                    reg: rox_a64::SysReg::NZCV,
                    ..
                } | SysOp::Mrs {
                    reg: rox_a64::SysReg::RNDR | rox_a64::SysReg::RNDRRS,
                    ..
                }
            } | Op::FlagM { .. }
                | Op::Fjcvtzs { .. }
                | Op::Mops {
                    stage: rox_a64::MopsStage::Prologue,
                    ..
                }
        )
}

/// The SVE instructions that write PSTATE.NZCV (`PredTest` and the WHILE/count forms): the
/// compares, WHILE*, PTEST, PFIRST/PNEXT, MATCH/NMATCH, BRK*S, RDFFRS and the flag-setting
/// predicate logic. They run as a helper (or a native template that reports
/// [crate::sve::Native::writes_nzcv]), and both leave the whole tuple in `CpuState::nzcv`.
fn sve_writes_nzcv(op: &Op) -> bool {
    matches!(
        op,
        Op::SveWhile { .. }
            | Op::SveWhilePtr { .. }
            | Op::SveWhilePair { .. }
            | Op::SveWhileCounter { .. }
            | Op::SvePtest { .. }
            | Op::SveCmp { .. }
            | Op::SveCmpImm { .. }
            | Op::SveCmpU { .. }
            | Op::SveCmpUImm { .. }
            | Op::SveCmpWide { .. }
            | Op::SveMatch { .. }
            | Op::SvePfirst { .. }
            | Op::SvePnext { .. }
            | Op::SveBrkFlags { .. }
            | Op::SveRdffrs { .. }
            | Op::SveBrkn { setflags: true, .. }
            | Op::SvePredLogicExt { flags: true, .. }
    )
}

/// Whether an access reads or writes the guest base register itself.
///
/// A pre/post index then has to precompute the new base and apply it after the access: the
/// architectural writeback wins over the loaded value, and a store of the base register must
/// store the old value.
fn access_aliases_base(addr: &MemAddr, rt: Reg, rt2: Option<Reg>) -> bool {
    let Some(rn) = address_base(addr) else {
        return false;
    };
    rn != XZR && (rt == rn || rt2 == Some(rn))
}

/// Whether the instruction writes guest `guest`.
///
/// Only used to decide whether a promotion will have to be written back at the block exit, so it
/// may over-approximate freely; under-approximating would make a slot look cheaper than it is,
/// which is why the list below covers every integer write T1 can emit (including the two
/// implicit link-register writes of `BL` and `BLR`).
pub(crate) fn writes_guest(op: &Op, guest: Reg) -> bool {
    if guest == XZR {
        return false;
    }
    let written = match *op {
        Op::AddSubImm { rd, .. }
        | Op::AddSubReg { rd, .. }
        | Op::AddSubExtended { rd, .. }
        | Op::AddSubCarry { rd, .. }
        | Op::LogicalImm { rd, .. }
        | Op::LogicalReg { rd, .. }
        | Op::MoveWide { rd, .. }
        | Op::Bitfield { rd, .. }
        | Op::Extract { rd, .. }
        | Op::CondSelect { rd, .. }
        | Op::PcRel { rd, .. }
        | Op::Madd { rd, .. }
        | Op::MulLong { rd, .. }
        | Op::MulHigh { rd, .. }
        | Op::Div { rd, .. }
        | Op::VarShift { rd, .. }
        | Op::MinMax { rd, .. }
        | Op::Count { rd, .. }
        | Op::Crc32 { rd, .. } => rd == guest,
        Op::LoadStore { rt, load, .. } => load && rt == guest,
        Op::LoadStorePair { rt, rt2, load, .. } => load && (rt == guest || rt2 == guest),
        Op::LoadStoreExclusive {
            rt, rt2, rs, load, ..
        } => (load && (rt == guest || rt2 == guest)) || (!load && rs == guest),
        Op::Atomic { rs, rt, op, .. } => match op {
            AtomicOp::Cas => rs == guest,
            AtomicOp::Casp => rs == guest || (rs + 1) & 31 == guest,
            _ => rt == guest,
        },
        _ => false,
    };
    written || (guest == LR && matches!(*op, Op::BranchLink { .. } | Op::BranchLinkReg { .. }))
}

/// The x86 condition for an Arm condition, in canonical sub polarity.
///
/// Returns \`None\` for the two "always" encodings, which callers turn into an unconditional
/// branch or select.
fn x86_cc(cond: Cond) -> Option<X86Cond> {
    Some(match cond {
        Cond::Eq => X86Cond::E,
        Cond::Ne => X86Cond::Ne,
        Cond::Cs => X86Cond::Ae,
        Cond::Cc => X86Cond::B,
        Cond::Mi => X86Cond::S,
        Cond::Pl => X86Cond::Ns,
        Cond::Vs => X86Cond::O,
        Cond::Vc => X86Cond::No,
        Cond::Hi => X86Cond::A,
        Cond::Ls => X86Cond::Be,
        Cond::Ge => X86Cond::Ge,
        Cond::Lt => X86Cond::L,
        Cond::Gt => X86Cond::G,
        Cond::Le => X86Cond::Le,
        Cond::Al | Cond::Nv => return None,
    })
}

/// The opposite Arm condition (`AL`/`NV` have none and map to themselves).
fn invert_cond(cond: Cond) -> Cond {
    match cond {
        Cond::Al | Cond::Nv => cond,
        _ => Cond::from_bits(cond as u8 ^ 1),
    }
}

/// Whether an Arm condition holds for the NZCV word `nzcv` (N in bit 3, V in bit 0).
fn cond_holds(cond: Cond, nzcv: u8) -> bool {
    let n = nzcv & 8 != 0;
    let z = nzcv & 4 != 0;
    let c = nzcv & 2 != 0;
    let v = nzcv & 1 != 0;
    match cond {
        Cond::Eq => z,
        Cond::Ne => !z,
        Cond::Cs => c,
        Cond::Cc => !c,
        Cond::Mi => n,
        Cond::Pl => !n,
        Cond::Vs => v,
        Cond::Vc => !v,
        Cond::Hi => c && !z,
        Cond::Ls => !c || z,
        Cond::Ge => n == v,
        Cond::Lt => n != v,
        Cond::Gt => !z && n == v,
        Cond::Le => z || n != v,
        Cond::Al | Cond::Nv => true,
    }
}

/// Whether an Arm condition reads carry, and so needs canonical carry polarity.
fn cond_uses_carry(cond: Cond) -> bool {
    matches!(cond, Cond::Cs | Cond::Cc | Cond::Hi | Cond::Ls)
}

/// Whether a guest condition reads V (so restoring flags with `sahf` is not enough).
fn cond_uses_overflow(cond: Cond) -> bool {
    matches!(
        cond,
        Cond::Vs | Cond::Vc | Cond::Ge | Cond::Lt | Cond::Gt | Cond::Le
    )
}

/// How a guest condition is decided from the packed NZCV tuple.
///
/// `CpuState::nzcv` keeps N, Z, C and V in bits 31..28, i.e. N at bit 7 of its most significant
/// byte with Z, C and V below it (see [`nzcv_byte_mem`]). Every Arm condition is a function of
/// those four bits and falls into one of four shapes:
///
/// * a single bit (`EQ`/`NE`, `CS`/`CC`, `MI`/`PL`, `VS`/`VC`), which is one `test` on
///   that byte plus the branch;
/// * `C && !Z` (`HI`/`LS`): the inverted carry and Z share byte 1, so one `test` of both
///   bits decides the pair (`HI` holds exactly when neither is set);
/// * `N == V` (`GE`/`LT`), where `(nzcv << 3) ^ nzcv` moves V underneath N so the sign flag
///   of that result is exactly `N ^ V`;
/// * `Z == 0 && N == V` (`GT`/`LE`), the `N == V` test behind a `Z` test.
///
/// `AL` and `NV` have no shape: they are unconditional and become a plain exit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DirectCond {
    /// `test byte [nzcv + offset], mask`, then a branch on `cc`.
    Bit { offset: i32, mask: i64, cc: X86Cond },
    /// `movzx eax, word [nzcv]; add al, 0x7f; sahf`, then a branch on `cc`.
    Sahf { cc: X86Cond },
}

/// Classify a guest condition into the tuple test that decides it.
///
/// Returns `None` for `AL`/`NV`, whose lowering is an unconditional exit. The tuple is in the
/// host form ([`crate::abi::nzcv_to_host`]): byte 1 holds N (0x80), Z (0x40) and the inverted
/// carry (0x01), byte 0 holds V (0x01). The returned branch condition holds exactly when the
/// guest condition does.
fn direct_cond(cond: Cond) -> Option<DirectCond> {
    let bit = |offset, mask, set: bool| DirectCond::Bit {
        offset,
        mask,
        // A set bit clears ZF, so "bit == 1" tests with `jne` and "bit == 0" with `je`.
        cc: if set { X86Cond::Ne } else { X86Cond::E },
    };
    Some(match cond {
        Cond::Eq => bit(1, 0x40, true),
        Cond::Ne => bit(1, 0x40, false),
        // The carry is stored inverted: C == 1 is a clear bit.
        Cond::Cs => bit(1, 0x01, false),
        Cond::Cc => bit(1, 0x01, true),
        Cond::Mi => bit(1, 0x80, true),
        Cond::Pl => bit(1, 0x80, false),
        Cond::Vs => bit(0, 0x01, true),
        Cond::Vc => bit(0, 0x01, false),
        // `C && !Z` is "neither the inverted carry nor Z is set": both live in byte 1, so
        // one `test` of the pair decides it (no unpack, no partial-flag merge of `sahf`).
        Cond::Hi => bit(1, 0x41, false),
        Cond::Ls => bit(1, 0x41, true),
        Cond::Ge => DirectCond::Sahf { cc: X86Cond::Ge },
        Cond::Lt => DirectCond::Sahf { cc: X86Cond::L },
        Cond::Gt => DirectCond::Sahf { cc: X86Cond::G },
        Cond::Le => DirectCond::Sahf { cc: X86Cond::Le },
        Cond::Al | Cond::Nv => return None,
    })
}

/// Whether the instruction reads condition flags it did not write.
///
/// `ADC`/`SBC` read the carry left by the preceding `ADDS`/`SUBS` (their S forms also write
/// the flags), so they belong here: without them the cross-block analysis treats such a block
/// as a pure producer and lets its predecessor skip the carry pack, and the carry-chain result
/// then reads whatever the host EFLAGS happened to hold.
pub fn uses_flags(op: &Op) -> bool {
    matches!(
        op,
        Op::CondBranch { .. }
            | Op::CondSelect { .. }
            | Op::CondCompare { .. }
            | Op::AddSubCarry { .. }
            // FlagM read-modify-write the tuple (CFINV/AXFLAG/XAFLAG/RMIF/SETF*).
            | Op::FlagM { .. }
    ) || matches!(op, Op::FpCondSelect { cond, .. } if !matches!(cond, Cond::Al | Cond::Nv))
        // FCCMP/FCCMPE (a raw SIMD word), unless its condition is AL/NV and reads nothing.
        || matches!(op, Op::Simd { word } if rox_a64::is_fccmp_word(*word) && (*word >> 13) & 7 != 7)
}

/// Whether the instruction writes the condition flags.
pub fn sets_flags(op: &Op) -> bool {
    match op {
        Op::AddSubImm { op, .. }
        | Op::AddSubReg { op, .. }
        | Op::AddSubExtended { op, .. }
        | Op::AddSubCarry { op, .. } => op.sets_flags(),
        Op::LogicalImm { op, .. } | Op::LogicalReg { op, .. } => op.sets_flags(),
        Op::CondCompare { .. } => true,
        // FCMP/FCMPE install the tuple in `CpuState::nzcv` (the native template or the helper),
        // and so does FCCMP/FCCMPE (a raw SIMD word).
        Op::FpCompare { .. } => true,
        Op::Simd { word } => rox_a64::is_fccmp_word(*word),
        // MSR NZCV replaces the whole tuple (a helper call where it is translated at all), and
        // so do MRS RNDR/RNDRRS.
        Op::System { .. } => writes_guest_flags(op),
        // The FlagM/JSCVT/MOPS prologue helpers install the tuple in `CpuState::nzcv`.
        Op::FlagM { .. } | Op::Fjcvtzs { .. } | Op::Mops { .. } => writes_guest_flags(op),
        // The SVE flag setters install the tuple too (helper or native template).
        op if sve_writes_nzcv(op) => true,
        _ => false,
    }
}

/// Which producer kind a flag-writing instruction is.
fn flag_kind(inst: &Inst) -> FlagKind {
    match inst.op {
        // CMN (immediate) is lowered as cmp rn, -imm, which already has sub polarity.
        Op::AddSubImm { op, rd, .. } if !op.is_sub() && rd == XZR => FlagKind::Sub,
        Op::AddSubImm { op, .. }
        | Op::AddSubReg { op, .. }
        | Op::AddSubExtended { op, .. }
        | Op::AddSubCarry { op, .. } => {
            if op.is_sub() {
                FlagKind::Sub
            } else {
                FlagKind::Add
            }
        }
        Op::LogicalImm { .. } | Op::LogicalReg { .. } => FlagKind::Logic,
        Op::CondCompare { .. } => {
            // CCMN adds (CF = carry); CCMP subtracts (CF = borrow = canonical).
            if inst.word != 0 && inst.word & 0x4000_0000 == 0 {
                FlagKind::Add
            } else {
                FlagKind::Sub
            }
        }
        _ => FlagKind::Sub,
    }
}

/// The EFLAGS image of a CCMP/CCMN constant NZCV word.
///
/// `add` selects the carry polarity: an add producer leaves C in CF, a sub producer leaves
/// !C there (docs/design/02 section 3.2).
fn flag_image(nzcv: u8, add: bool) -> u64 {
    let n = u64::from((nzcv >> 3) & 1);
    let z = u64::from((nzcv >> 2) & 1);
    let c = u64::from((nzcv >> 1) & 1);
    let v = u64::from(nzcv & 1);
    let cf = if add { c } else { 1 - c };
    (n << 7) | (z << 6) | cf | (v << 11)
}

/// Whether the emitted template can write EFLAGS.
///
/// This must be exactly right: if it under-reports, a template silently destroys live guest
/// flags. Every template listed as flag-clean uses only \`mov\`, \`lea\`, \`movzx\`, \`movsx\`,
/// \`movsxd\`, \`not\`, \`cmov\`, \`setcc\`, \`pushfq\`/\`popfq\`, \`jmp\`/\`jcc\` and \`ret\`.
fn clobbers_flags(op: &Op, template_shapes: bool) -> bool {
    // A move alias is emitted as `mov`/`not` (a copy, a constant, a complement) and leaves
    // EFLAGS alone; a shift or a negate still writes them. This is the same classifier the
    // template uses, so emission and flag bookkeeping cannot disagree. With the template-shape
    // kill switch off the generic template is emitted, and that one clobbers EFLAGS.
    if template_shapes && let Some(mv) = move_shape(op) {
        return mv.clobbers_flags();
    }
    match op {
        Op::Nop => false,
        Op::PcRel { .. } => false,
        // EXTR writes no architectural flags, but the `shrd` used to implement it does clobber
        // the host EFLAGS, so live guest flags need the usual protection.
        Op::Extract { .. } => true,
        // REV is a single `bswap`, which leaves EFLAGS alone.
        Op::Count {
            op: CountOp::Rev64, ..
        } if template_shapes => false,
        // `mov Rd, #imm` written as ORR with XZR is a plain constant move.
        Op::LogicalImm {
            op: LogicalOp::Orr,
            rn: XZR,
            rd,
            ..
        } if template_shapes && *rd != XZR => false,
        // The minimal bitfield shapes that reduce to movzx/movsx/movsxd (or to nothing at all)
        // leave EFLAGS alone; every shift/mask/insert chain still writes them.
        Op::Bitfield {
            rd,
            rn,
            lsb,
            width,
            op,
            is_64,
        } if template_shapes => matches!(
            bitfield_shape(*rd, *rn, *lsb, *width, *op, *is_64),
            BitfieldShape::Generic
        ),
        Op::MoveWide { op, .. } => *op == MoveWideOp::MovK,
        Op::AddSubReg {
            rd,
            rn,
            rm,
            shift,
            op,
            ..
        } if template_shapes && addsub_reg_scaled_lea(*rd, *rn, *rm, *shift, *op) => false,
        // Every CSEL form, CSNEG included, is `mov`/`not`/`lea` plus a `cmov`.
        Op::CondSelect { .. } => false,
        Op::Branch { .. }
        | Op::BranchLink { .. }
        | Op::BranchReg { .. }
        | Op::BranchLinkReg { .. }
        | Op::Ret { .. }
        | Op::CondBranch { .. } => false,
        // A register offset is flag-clean when its scale folds into the addressing mode; the
        // fallback path (and the pre-change template) shifts explicitly and writes EFLAGS.
        Op::LoadStore { addr, size, .. } => address_clobbers_flags(addr, *size, template_shapes),
        Op::LoadStorePair { addr, size, .. } => {
            address_clobbers_flags(addr, *size, template_shapes)
        }
        // SVC and HLT only move the PC and return; every other system instruction here is
        // unsupported, so its answer never reaches code generation.
        Op::System { op } => {
            !matches!(
                op,
                SysOp::Nop
                    | SysOp::Hint(_)
                    | SysOp::Yield
                    | SysOp::Sev
                    | SysOp::Sevl
                    | SysOp::Svc(_)
                    | SysOp::Hlt(_)
            ) && !matches!(op, SysOp::Mrs { reg, .. } if *reg == rox_a64::SysReg::TPIDR_EL0)
                && !matches!(
                    op,
                    SysOp::Cache {
                        op: rox_a64::CacheOp::DcZva,
                        ..
                    }
                )
        }
        _ => true,
    }
}

/// Whether [Compiler::emit_inst] translates this operation.
///
/// This is the predicate the flag analysis uses to decide whether it can reason about an
/// instruction. It must stay *conservative*: if it answers true for an operation the compiler
/// refuses, a block summary could under-approximate the flags its instructions read. A new
/// template therefore has to be added here as well as to emit_inst.
pub fn is_translatable(op: &Op) -> bool {
    match op {
        Op::Nop => true,
        Op::AddSubImm { .. }
        | Op::AddSubReg { .. }
        | Op::LogicalImm { .. }
        | Op::LogicalReg { .. }
        | Op::MoveWide { .. }
        | Op::CondSelect { .. }
        | Op::Branch { .. }
        | Op::BranchLink { .. }
        | Op::BranchReg { .. }
        | Op::BranchLinkReg { .. }
        | Op::Ret { .. }
        | Op::CondBranch { .. }
        | Op::CompareBranch { .. }
        | Op::TestBranch { .. }
        | Op::Bitfield { .. }
        | Op::Extract { .. }
        | Op::PcRel { .. }
        | Op::Madd { .. }
        | Op::MulLong { .. }
        | Op::MulHigh { .. }
        | Op::AddSubExtended { .. }
        | Op::CondCompare { .. }
        | Op::VarShift { .. }
        | Op::MinMax { .. }
        | Op::Div { .. }
        | Op::Count { .. } => true,
        // Single-register exclusives (see `Compiler::emit_exclusive`) and the 32/64-bit
        // pairs (`Compiler::emit_exclusive_pair`).
        Op::LoadStoreExclusive {
            size,
            pair: false,
            vector: false,
            ..
        } => matches!(size, 1 | 2 | 4 | 8),
        Op::LoadStoreExclusive {
            size,
            pair: true,
            vector: false,
            ..
        } => matches!(size, 4 | 8),
        // LSE atomics (`Compiler::emit_atomic`, `Compiler::emit_casp`).
        Op::Atomic { size, op, .. } => {
            if *op == AtomicOp::Casp {
                matches!(size, 4 | 8)
            } else {
                matches!(size, 1 | 2 | 4 | 8)
            }
        }
        Op::LoadStore { size, vector, .. } => {
            matches!(*size, 1 | 2 | 4 | 8) || (*vector && *size == 16)
        }
        Op::LoadStorePair { size, vector, .. } => {
            matches!(*size, 4 | 8) || (*vector && *size == 16)
        }
        Op::System { op } => {
            matches!(
                op,
                SysOp::Nop
                    | SysOp::Hint(_)
                    | SysOp::Yield
                    | SysOp::Sev
                    | SysOp::Sevl
                    | SysOp::Svc(_)
                    | SysOp::Hlt(_)
                    | SysOp::Dmb(_)
                    | SysOp::Dsb(_)
                    | SysOp::Clrex
            ) || matches!(op, SysOp::Mrs { reg, .. } if *reg == rox_a64::SysReg::TPIDR_EL0)
                || matches!(
                    op,
                    SysOp::Cache {
                        op: rox_a64::CacheOp::DcZva,
                        ..
                    }
                )
        }
        _ => false,
    }
}

/// [`LoopRegs::borrowed`] marker for the SP home (spilled to `CpuState::sp`).
const BORROW_SP: u8 = 31;

/// What T1 reports for `DCZID_EL0`: 64-byte `DC ZVA` blocks (T0's value).
const DCZID_EL0_VALUE: i64 = 0x4;

const EXCL_ADDR_OFF: i32 = core::mem::offset_of!(CpuState, exclusive_addr) as i32;
const INTERRUPT_OFF: i32 = core::mem::offset_of!(CpuState, interrupt) as i32;
/// Byte offset of `CpuState::indirect_base` ([T1Config::poll_entry]).
const INDIRECT_BASE_OFF: i32 = core::mem::offset_of!(CpuState, indirect_base) as i32;
/// Length of a block's poll entry (`cmp byte [rdi + disp32], 0; jne rel32`), which sits right
/// before its body entry under [T1Config::poll_entry].
pub(crate) const POLL_ENTRY_BYTES: u32 = 13;
const EXCL_VALUE_OFF: i32 = core::mem::offset_of!(CpuState, exclusive_value) as i32;
const EXCL_SIZE_OFF: i32 = core::mem::offset_of!(CpuState, exclusive_size) as i32;
const EXCL_VALID_OFF: i32 = core::mem::offset_of!(CpuState, exclusive_valid) as i32;
/// Translation-time knowledge of `CpuState::rel_pending` ([Compiler::mark_before]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mark {
    /// Nothing is known (a block entry, a join).
    Unknown,
    /// No store-release is waiting for its fence.
    Clear,
    /// An earlier store-release of the run set it.
    Set,
}

const REL_PENDING_OFF: i32 = core::mem::offset_of!(CpuState, rel_pending) as i32;
const EXCL_VALUE_HI_OFF: i32 = core::mem::offset_of!(CpuState, exclusive_value_hi) as i32;

/// Whether the native exclusive template handles this access: single register, 1/2/4/8
/// bytes, with the coalesced flag saves (its fault arm pops the one tracked save) and outside
/// the system-memory configurations, whose exclusives go through the machine's monitor.
fn native_exclusive_ok(config: &T1Config, size: u8) -> bool {
    matches!(size, 1 | 2 | 4 | 8)
        && config.coalesce_flag_saves
        && !config.system_mem
        && !config.helper_sysreg
        && !config.strict_exclusive
}

/// Whether the native LSE template handles this atomic (see [Compiler::emit_atomic]): the
/// exclusive template's configuration rules, with [T1Config::native_atomics] on.
fn native_atomic_ok(config: &T1Config, op: AtomicOp, size: u8) -> bool {
    let size_ok = if op == AtomicOp::Casp {
        matches!(size, 4 | 8)
    } else {
        matches!(size, 1 | 2 | 4 | 8)
    };
    size_ok && config.native_atomics && native_exclusive_ok(config, 1)
}

/// Whether `DMB`/`DSB`/`CLREX` compile natively (user-mode configurations only: the system
/// executor retires them through its own machine model).
fn native_barrier_ok(config: &T1Config) -> bool {
    config.native_atomics && !config.system_mem && !config.helper_sysreg
}

/// Whether a barrier domain orders an earlier store before a later load, the one ordering x86
/// TSO does not give for free (the `LD` and `ST` forms need no host instruction).
fn barrier_full(domain: rox_a64::BarrierDomain) -> bool {
    use rox_a64::BarrierDomain as D;
    matches!(domain, D::Osh | D::Nsh | D::Ish | D::Syt)
}

/// The host operand size of a 1/2/4/8-byte atomic access.
fn atomic_size(size: u8) -> Size {
    match size {
        1 => Size::B8,
        2 => Size::W16,
        4 => Size::D32,
        _ => Size::Q64,
    }
}

/// Uses (instructions touching the register) a straight-line block needs before a guest
/// register gets a block-local home.
const STRAIGHT_PROMOTE_USES: u32 = 3;

/// A forward conditional branch over several instructions, compiled as a jump inside the
/// block (see [Compiler::hop_candidate]): the compile-time state at the jump, joined with the
/// other paths at the landing instruction, or replayed by a side exit when it cannot be.
struct PendingHop {
    label: Label,
    /// Index of the instruction the hop lands on.
    land: usize,
    /// The guest target, for the side exit a hop falls back to.
    target: u64,
    flags: Flags,
    values: ValueCache,
    loop_released: bool,
    /// [Compiler::rdirty] at the jump.
    rdirty: u32,
    vcache: crate::neon::VCache,
    replay: Option<CcmpReplay>,
}

/// A conditional branch over one instruction, compiled as a jump inside the superblock.
///
/// The jump is emitted where a side exit's `jcc` would be, with the compile-time state of that
/// point recorded here. The skipped instruction is then emitted as usual, and the label is bound
/// after it with the two states joined. If anything was emitted between the jump and the
/// skipped instruction, or the state moved without code, the jump becomes an ordinary side exit
/// from the recorded state instead, which is always correct.
struct PendingSkip {
    label: Label,
    /// Assembler offset right after the jump.
    at: usize,
    /// Index of the skipped instruction.
    skipped: usize,
    /// The target the side exit would have left to (`pc + 8` of the branch).
    target: u64,
    flags: Flags,
    values: ValueCache,
    loop_released: bool,
    rdirty: u32,
    flag_save: Option<FlagSave>,
    vcache: crate::neon::VCache,
}

/// A superblock side exit waiting for its cold arm.
struct SideExit {
    label: Label,
    target: u64,
    flags: Flags,
    values: ValueCache,
    loop_released: bool,
    /// [Compiler::rdirty] at the branch.
    rdirty: u32,
    /// The coalesced flag save active at the branch, popped by the cold arm.
    flag_save: Option<FlagSave>,
    /// A fault arm: record a helper fault at `target` (the instruction, which T0 then runs)
    /// instead of leaving through an ordinary exit.
    fault: bool,
    /// A guest-memory recovery arm ([Compiler::guest_access]): the vector cache state to write
    /// back and the base-register advance to undo before the fault arm proper.
    recovery: Option<Recovery>,
    /// The vector cache state at the branch, for a region that keeps vector registers
    /// resident across its branches: the arm writes the dirty ones back when it leaves.
    vcache: Option<crate::neon::VCache>,
    /// The arm must leave the region (see [Compiler::leave_only]).
    leave: bool,
    /// The arm is the miss path of a guarded indirect branch.
    guard: Option<GuardMiss>,
    /// A fused CCMP whose flags the arm's successor needs: recomputed at the top of the arm.
    replay: Option<CcmpReplay>,
    /// The guest PC of the branch that takes this arm ([T1Config::poll_backedges]).
    source: u64,
    /// An interrupt-poll arm ([T1Config::poll_backedges]): leave to the dispatcher at
    /// `target` through an unchained exit.
    poll: bool,
}

/// A CCMP fused into the following branch ([Compiler::ccmp_branch_fusable]) whose NZCV a
/// taken arm still needs: `DL` holds the captured condition (`cond` itself, or its inverse
/// when `inverted`), and the CCMP's operands are untouched, so the arm can rebuild the flags.
#[derive(Clone, Copy)]
struct CcmpReplay {
    inst: Inst,
    inverted: bool,
}

/// What a guest-memory recovery arm does before it leaves (see [Compiler::guest_access]).
#[derive(Clone, Copy)]
struct Recovery {
    /// The vector cache state at the access, whose dirty registers are written back.
    vcache: crate::neon::VCache,
    /// A base register the template advanced before the access, and by how much.
    undo: Option<(HReg, i32)>,
    /// End with `vzeroupper` (an SVE fast-path site may leave the upper ymm halves dirty).
    vzero: bool,
}

/// Where a guest-memory fault site resumes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FaultTarget {
    /// A recovery stub that has work to do first.
    Stub(Label),
    /// Straight into the block's epilogue: the guest state is already architectural except
    /// for the homes, which the epilogue spills like at any exit.
    Epilogue,
    /// An FP trap site ([T1Config::fp_trap]): the template's own flag-exact path.
    Inline(Label),
    /// The same site's exit to the dispatcher ([T1::fp_trap_resume]), recorded one byte into
    /// the site's instruction.
    InlineLeave(Label),
}

/// Where a fault site resumes: an offset relative to the block, or the low 32 address bits of
/// a shared out-of-line sequence (the form [ExternalTarget::Addr] uses).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FaultResume {
    Block(u32),
    Cache(u32),
}

/// The compile-time state a guest-memory recovery stub is emitted from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FaultState {
    /// The stub ends in `vzeroupper` (an SVE fast-path site).
    vzero: bool,
    flags: Flags,
    values: ValueCache,
    loop_released: bool,
    rdirty: u32,
    flag_save: Option<FlagSave>,
    vslots: ([Option<Reg>; crate::neon::VC_SLOTS], u16, u16),
    undo: Option<(HReg, i32)>,
}

/// The control-flow shape of a region plan over the flattened instruction list.
struct RegionCfg {
    /// Index of each block's first instruction in the list, in layout order.
    starts: Vec<usize>,
    /// Guest PC of each block.
    pcs: Vec<u64>,
    /// The guest PCs each block continues at (one for a fall-through or `B`, two for a
    /// conditional branch).
    succs: Vec<[Option<u64>; 2]>,
    /// Whether the block is entered by a jump (a join or a forward/backward edge), so it gets
    /// a label and the canonical label state. Block 0 is the loop head and is handled apart.
    is_label: Vec<bool>,
    /// Whether the block runs into the next block in layout.
    falls: Vec<bool>,
    /// The labels of the label blocks, once the preheader is emitted.
    labels: Vec<Option<Label>>,
    /// Whether guest flags are live at each block's entry (region flag liveness).
    flag_live: Vec<bool>,
    /// What each block's terminator does, for the ones a plain branch template does not cover.
    ends: Vec<RegionEnd>,
    /// Number of instructions in the region.
    total: usize,
    /// Per instruction: the region homes that may be dirty before it
    /// ([crate::region::SyncFacts]), as a guest-register mask.
    dirty_at: Vec<u32>,
    /// Per block: the region homes that must be valid at its entry (what the preheader loads
    /// for block 0, and the landing pad of a real call for its continuation).
    want: Vec<u32>,
    /// Per block: the link of the inlined call whose callee the block belongs to. A side exit
    /// out of such a block leaves the callee half-way, and whatever it reaches returns with
    /// `RET x30` to this link, so the exit is made as a paired call ([Compiler::emit_side_call]).
    call_link: Vec<Option<u64>>,
}

/// How a region block's last instruction is emitted (see [crate::region::LeaveKind]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RegionEnd {
    /// A fall-through or a direct branch: the ordinary templates.
    Plain,
    /// The region ends through the instruction's T1 template.
    Leave,
    /// A `BL` executed as a paired call; the region resumes at `pc + 4`.
    Call,
    /// A `BL` whose callee is a region block.
    Inline,
    /// `BR`/`RET`/`BLR` predicted to go to this guest PC, where the region continues.
    Guard(u64),
    /// The `RET x30` of an inlined callee whose link is known: every path from the region
    /// entry to it passes the inlined `BL` and nothing after that writes `x30`, so the return
    /// is a jump to this guest PC with no compare.
    Return(u64),
}

/// What the cold arm of a failed [RegionEnd::Guard] does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GuardMiss {
    /// An indirect exit to the target parked in [DISPATCH_TARGET].
    Target,
    /// The paired `RET x30` template.
    PairedRet,
}

impl RegionCfg {
    /// The block that starts at instruction `index`, if one does.
    fn block_at(&self, index: usize) -> Option<usize> {
        self.starts.binary_search(&index).ok()
    }

    /// How instruction `index` is emitted when it is the last one of its block.
    fn end_at(&self, index: usize) -> RegionEnd {
        let block = self.starts.partition_point(|&start| start <= index) - 1;
        let next = self.starts.get(block + 1).copied().unwrap_or(self.total);
        if index + 1 == next {
            self.ends[block]
        } else {
            RegionEnd::Plain
        }
    }

    /// The link of the inlined call whose callee contains the instruction at guest PC `pc`.
    fn call_link_at(&self, pc: u64) -> Option<u64> {
        (0..self.pcs.len()).find_map(|block| {
            let len =
                self.starts.get(block + 1).copied().unwrap_or(self.total) - self.starts[block];
            (pc >= self.pcs[block] && pc < self.pcs[block] + 4 * len as u64)
                .then_some(self.call_link[block])
                .flatten()
        })
    }

    /// The label block (never the head) that an edge to guest PC `pc` enters.
    fn label_block(&self, pc: u64) -> Option<usize> {
        (1..self.pcs.len()).find(|&block| self.pcs[block] == pc && self.is_label[block])
    }
}

/// A region plan's register assignment, as the emitter consumes it.
struct RegionMap {
    /// Region homes: guest register (31 = SP) and its host register.
    homes: Vec<(u8, HReg)>,
    /// Guest registers (bit 31 = SP) whose static home the region releases.
    released: u32,
}

/// Loop-local homes of one self-loop block.
#[derive(Default)]
struct LoopRegs {
    /// Guest register -> loop home, for the promoted registers.
    map: [Option<HReg>; 31],
    /// Promoted guest registers, their loop homes and whether the block writes them.
    promoted: Vec<(u8, HReg, bool)>,
    /// Static homes lent to the loop: the guest register that owns the host normally.
    borrowed: Vec<(u8, HReg)>,
    /// Whether the block uses loop homes at all.
    active: bool,
    /// The loop head expects the guest flags in EFLAGS (canonical polarity).
    flag_loop: bool,
    /// Whether the exit path being emitted has already handed the loop homes back.
    released: bool,
    /// The loop head (just after the preheader), for a self-loop block.
    head: Option<Label>,
    /// Guest PC of the block entry, the back-edge target.
    entry_pc: u64,
    /// Region mode: guest registers (bit 31 = SP) whose static home the region released. Until
    /// the homes are handed back they live in `CpuState`, or in a region home from `map`/`sp`.
    evicted: u32,
    /// Region mode: the region home of SP, when the plan gives it one.
    sp: Option<HReg>,
    /// A counted system loop's budget register: `limit - retired` of the invocation frame
    /// while the loop runs (see [Compiler::emit_loop_charge]).
    counter: Option<HReg>,
    /// A counted system loop's hoisted inline-TLB base pointer.
    tlb: Option<HReg>,
    /// A counted system loop's hoisted inline-TLB context word.
    tlb_ctx: Option<HReg>,
}

/// Guest GPR read/write masks of a native NEON template (bit 31 is SP).
fn neon_gpr_effects(native: crate::neon::Native) -> (u32, u32) {
    let sp: u32 = 1u32 << 31;
    let bit = |reg: Reg| if reg == XZR { 0 } else { 1u32 << reg };
    let mut reads = 0u32;
    let mut writes = 0u32;
    if let Some(rn) = native.base_register() {
        reads |= if rn == XZR { sp } else { bit(rn) };
    }
    if let Some((rn, rm, _)) = native.post_index() {
        let base = if rn == XZR { sp } else { bit(rn) };
        reads |= base | bit(rm);
        writes |= base;
    }
    if let Some(rn) = native.gpr_in() {
        reads |= bit(rn);
    }
    if let Some(rd) = native.gpr_out() {
        writes |= bit(rd);
    }
    (reads, writes)
}

impl LoopRegs {
    fn home(&self, guest: Reg) -> Option<HReg> {
        if self.released {
            return None;
        }
        self.map.get(guest as usize).copied().flatten()
    }
}

/// Whether a self-loop block containing `op` can keep guest registers in loop homes: plain
/// integer templates only, none of which calls out of the block or uses `r8`..`r10`.
pub(crate) fn loop_safe(op: &Op) -> bool {
    match op {
        Op::Nop
        | Op::AddSubImm { .. }
        | Op::AddSubReg { .. }
        | Op::AddSubExtended { .. }
        | Op::LogicalImm { .. }
        | Op::LogicalReg { .. }
        | Op::MoveWide { .. }
        | Op::CondSelect { .. }
        | Op::CondCompare { .. }
        | Op::Bitfield { .. }
        | Op::Extract { .. }
        | Op::PcRel { .. }
        | Op::Madd { .. }
        | Op::MulLong { .. }
        | Op::MulHigh { .. }
        | Op::VarShift { .. }
        | Op::MinMax { .. }
        | Op::Count { .. }
        // SDIV/UDIV: `div`/`idiv` behind an inline zero (and -1) guard, with only RAX/RCX/RDX
        // as scratch and no helper call, so it is as register- and flag-clean as the rest.
        | Op::Div { .. }
        | Op::CondBranch { .. }
        | Op::CompareBranch { .. }
        | Op::TestBranch { .. } => true,
        // Hint-space no-ops emit nothing.
        Op::System {
            op: SysOp::Nop | SysOp::Hint(_) | SysOp::Yield | SysOp::Sev | SysOp::Sevl,
        } => true,
        Op::LoadStore { size, vector, .. } => !vector && matches!(size, 1 | 2 | 4 | 8),
        Op::LoadStorePair { size, vector, .. } => !vector && matches!(size, 4 | 8),
        _ => false,
    }
}

/// The current target of a block-ending `BR` whose register was loaded, inside the block, from
/// an address the block itself makes constant: `adrp x16, page; ldr x17, [x16, #off]; ...;
/// br x17`, the PLT thunk. The slot is read through `mem` at translation time; the caller only
/// uses the value as a guess and guards it at run time, so a slot that changes is harmless.
fn loaded_branch_target<M: Memory>(insts: &[Inst], mem: &M) -> Option<u64> {
    let (last, body) = insts.split_last()?;
    let Op::BranchReg { rn } = last.op else {
        return None;
    };
    if rn == XZR {
        return None;
    }
    // The last writer of the branch register must be a 64-bit load from `[base, #imm]`.
    let load = body
        .iter()
        .rposition(|inst| guest_effects(&inst.op).1 & (1 << rn) != 0)?;
    let Op::LoadStore {
        rt,
        addr: MemAddr::Offset { rn: base, imm },
        size: 8,
        load: true,
        vector: false,
        ..
    } = body[load].op
    else {
        return None;
    };
    if rt != rn || base == XZR {
        return None;
    }
    // ... whose base the block set with ADR/ADRP.
    let writer = body[..load]
        .iter()
        .rposition(|inst| guest_effects(&inst.op).1 & (1 << base) != 0)?;
    let Op::PcRel { rd, target, .. } = body[writer].op else {
        return None;
    };
    if rd != base {
        return None;
    }
    let slot = target.wrapping_add_signed(imm);
    let value = mem.read_u64(slot).ok()?;
    // A plausible instruction address only; anything else is not worth a guess.
    (value != 0 && value & 3 == 0).then_some(value)
}

/// Whether the value cache survives the instruction's own template: the plain integer
/// templates, which use `rax`/`rcx`/`rdx` as scratch (and `r11` only for a writeback address,
/// which [Compiler::begin_value_inst] accounts for), never call out of the block and only leave
/// it through a conditional exit.
pub(crate) fn value_cache_safe(op: &Op) -> bool {
    // RET/BR read their target first and leave: the read may come from a slot (the x30 an
    // epilogue's LDP just loaded), and nothing after it looks at the cache.
    loop_safe(op) || matches!(op, Op::Div { .. } | Op::Ret { .. } | Op::BranchReg { .. })
}

/// Whether the instruction's own template (not a helper, not NEON) may run under a region map:
/// the loop-home set plus the templates that are just as register-clean.
pub(crate) fn region_plain(op: &Op) -> bool {
    loop_safe(op)
        || matches!(op, Op::Div { .. })
        || (matches!(
            op,
            Op::LoadStore { vector: true, .. } | Op::LoadStorePair { vector: true, .. }
        ) && is_translatable(op))
}

/// The x86 condition that holds exactly when `cc` does not (the codes pair up on bit 0).
fn invert_cc(cc: X86Cond) -> X86Cond {
    match cc {
        X86Cond::O => X86Cond::No,
        X86Cond::No => X86Cond::O,
        X86Cond::B => X86Cond::Ae,
        X86Cond::Ae => X86Cond::B,
        X86Cond::E => X86Cond::Ne,
        X86Cond::Ne => X86Cond::E,
        X86Cond::Be => X86Cond::A,
        X86Cond::A => X86Cond::Be,
        X86Cond::S => X86Cond::Ns,
        X86Cond::Ns => X86Cond::S,
        X86Cond::P => X86Cond::Np,
        X86Cond::Np => X86Cond::P,
        X86Cond::L => X86Cond::Ge,
        X86Cond::Ge => X86Cond::L,
        X86Cond::Le => X86Cond::G,
        X86Cond::G => X86Cond::Le,
    }
}

/// Whether the template has an exact form that leaves EFLAGS untouched when
/// [Compiler::flag_free] is set: a non-flag-setting ADD/SUB immediate becomes `lea`.
fn flag_free_form(op: &Op) -> bool {
    match *op {
        Op::AddSubImm { op, .. } => !op.sets_flags(),
        Op::AddSubReg { .. } => addsub_reg_flag_free(op),
        // The extended-register form has the same `lea` shapes; register 31 is SP here,
        // which keeps its own templates.
        Op::AddSubExtended {
            rd,
            rn,
            rm,
            extend,
            op,
            ..
        } => {
            !op.sets_flags()
                && rd != XZR
                && rn != XZR
                && rm != XZR
                && if op.is_sub() {
                    extend.amount == 0
                } else {
                    extend.amount <= 3
                }
        }
        _ => false,
    }
}

/// Whether a non-flag-setting ADD/SUB (shifted register) has the `lea` form
/// [Compiler::emit_addsub_reg_flag_free] emits: an add whose second operand is shifted left
/// by at most three (the scale of the addressing mode), or an unshifted subtract
/// (`rn + !rm + 1`). The move aliases keep their own templates.
fn addsub_reg_flag_free(op: &Op) -> bool {
    let Op::AddSubReg {
        rd,
        rn,
        rm,
        shift,
        op: kind,
        ..
    } = *op
    else {
        return false;
    };
    if kind.sets_flags() || rd == XZR || rn == XZR || rm == XZR || move_shape(op).is_some() {
        return false;
    }
    if kind.is_sub() {
        shift.amount == 0
    } else {
        shift.amount == 0 || (shift.kind == ShiftType::Lsl && shift.amount <= 3)
    }
}

/// Whether a non-flag-setting `ADD Rd, Rn, Rm, LSL #1..3` (an array index) is always emitted as
/// one `lea Rd, [Rn + Rm * scale]`: shorter than the shift-and-add sequence and flag-free, so
/// it also never needs live guest flags protected (see [clobbers_flags]).
fn addsub_reg_scaled_lea(rd: Reg, rn: Reg, rm: Reg, shift: Shift, op: AddSubOp) -> bool {
    !op.sets_flags()
        && !op.is_sub()
        && rd != XZR
        && rn != XZR
        && rm != XZR
        && shift.kind == ShiftType::Lsl
        && (1..=3).contains(&shift.amount)
}

/// Whether the instruction's template forks control flow, so flags cannot be saved with a
/// balanced \`pushfq\`/\`popfq\` pair.
fn is_control_flow(op: &Op) -> bool {
    matches!(op, Op::CompareBranch { .. } | Op::TestBranch { .. })
}

/// Whether the instruction ends a block.
pub fn is_terminator(op: &Op) -> bool {
    match op {
        Op::Branch { .. }
        | Op::BranchLink { .. }
        | Op::BranchReg { .. }
        | Op::BranchLinkReg { .. }
        | Op::Ret { .. }
        | Op::CondBranch { .. }
        | Op::CompareBranch { .. }
        | Op::TestBranch { .. } => true,
        Op::System { op } => matches!(
            op,
            SysOp::Svc(_) | SysOp::Hvc(_) | SysOp::Smc(_) | SysOp::Brk(_) | SysOp::Hlt(_)
        ),
        _ => false,
    }
}

/// The condition an instruction consumes, if any.
fn cond_of(op: &Op) -> Option<Cond> {
    match *op {
        Op::CondBranch { cond, .. }
        | Op::CondSelect { cond, .. }
        | Op::CondCompare { cond, .. } => Some(cond),
        _ => None,
    }
}

/// The [BlockKind] a block gets from the instruction it ended on.
/// A conditional direct branch (`B.cond`, `CBZ`/`CBNZ`, `TBZ`/`TBNZ`).
fn is_cond_branch(op: &Op) -> bool {
    matches!(
        op,
        Op::CondBranch { .. } | Op::CompareBranch { .. } | Op::TestBranch { .. }
    )
}

fn block_kind(op: &Op) -> BlockKind {
    match op {
        Op::Branch { .. }
        | Op::CondBranch { .. }
        | Op::CompareBranch { .. }
        | Op::TestBranch { .. } => BlockKind::Branch,
        Op::BranchReg { .. } | Op::Ret { .. } => BlockKind::Indirect,
        Op::BranchLink { .. } | Op::BranchLinkReg { .. } => BlockKind::Call,
        Op::System { op } => match op {
            SysOp::Svc(_) | SysOp::Hvc(_) | SysOp::Smc(_) | SysOp::Brk(_) => BlockKind::Syscall,
            SysOp::Hlt(_) => BlockKind::Halt,
            _ => BlockKind::FallThrough,
        },
        _ => BlockKind::FallThrough,
    }
}

/// Guest-flag liveness after each instruction of the block.
///
/// \`live_end\` says whether NZCV must be correct when the block exits, which is the strict
/// convention. The scan is a plain backward liveness query over the block: anything that sets
/// flags kills the requirement, anything that uses them revives it.
fn liveness(insts: &[Inst], live_end: bool) -> Vec<bool> {
    let mut live_after = alloc::vec![false; insts.len()];
    let mut live = live_end;
    for index in (0..insts.len()).rev() {
        live_after[index] = live;
        let op = insts[index].op;
        live = uses_flags(&op) || (live && !sets_flags(&op));
    }
    live_after
}

/// The decoded operation's name, for [T1Error::Unsupported].
fn op_name(op: &Op) -> &'static str {
    match op {
        Op::Unallocated => "unallocated encoding",
        Op::Nop => "NOP",
        Op::Halt => "HALT",
        Op::AddSubImm { .. } => "ADD/SUB (immediate)",
        Op::AddSubReg { .. } => "ADD/SUB (shifted register)",
        Op::AddSubExtended { .. } => "ADD/SUB (extended register)",
        Op::AddSubCarry { .. } => "ADC/SBC",
        Op::LogicalImm { .. } => "logical (immediate)",
        Op::LogicalReg { .. } => "logical (shifted register)",
        Op::MoveWide { .. } => "move wide",
        Op::Bitfield { .. } => "bitfield",
        Op::Extract { .. } => "EXTR",
        Op::CondSelect { .. } => "conditional select",
        Op::CondCompare { .. } => "CCMP/CCMN",
        Op::PcRel { .. } => "ADR/ADRP",
        Op::Madd { .. } => "MADD/MSUB",
        Op::MulHigh { .. } => "SMULH/UMULH",
        Op::Div { .. } => "SDIV/UDIV",
        Op::VarShift { .. } => "variable shift",
        Op::MinMax { .. } => "CSSC min/max",
        Op::Count { .. } => "CLZ/RBIT/REV",
        Op::Crc32 { .. } => "CRC32",
        Op::Branch { .. } => "B",
        Op::BranchLink { .. } => "BL",
        Op::BranchReg { .. } => "BR",
        Op::BranchLinkReg { .. } => "BLR",
        Op::Ret { .. } => "RET",
        Op::CondBranch { .. } => "B.cond",
        Op::CompareBranch { .. } => "CBZ/CBNZ",
        Op::TestBranch { .. } => "TBZ/TBNZ",
        Op::LoadStore { .. } => "load/store",
        Op::LoadStorePair { .. } => "load/store pair",
        Op::LoadStoreExclusive { .. } => "load/store exclusive",
        Op::Atomic { .. } => "LSE atomic",
        Op::System { .. } => "system instruction",
        Op::FpCompare { .. }
        | Op::FpUnary { .. }
        | Op::FpBinary { .. }
        | Op::FpTernary { .. }
        | Op::FpCondSelect { .. }
        | Op::FpToInt { .. }
        | Op::IntToFp { .. }
        | Op::FpConvert { .. }
        | Op::FpMov { .. }
        | Op::FpMovGpr { .. }
        | Op::FpMovImm { .. } => "scalar floating point",
        Op::Simd { .. } => "SIMD",
        // The SVE and SME spaces have no T1 translation yet; name them rather than failing the
        // exhaustive match.
        Op::SmeSvcr { .. } => "SMSTART/SMSTOP",
        Op::SmeZero { .. } => "ZERO",
        Op::SmeMova { .. } => "MOVA",
        Op::SmeMovaQ { .. } => "MOVA (quadword)",
        Op::SmeLdSt1 { .. } => "LD1/ST1 (ZA tile slice)",
        Op::SmeLdStQ { .. } => "LD1Q/ST1Q",
        Op::SmeZaMem { .. } => "LDR/STR ZA",
        Op::SmeAddVec { .. } => "ADDHA/ADDVA",
        Op::SmeOuterInt { .. } => "integer outer product",
        Op::SmeOuterFp { .. } => "FMOPA/FMOPS",
        Op::SmeOuterBf { .. } => "BFMOPA/BFMOPS",
        _ => "SVE",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RegisterMap;

    /// Run `cmp lhs, rhs` plus `emit_pack` on the host and return the stored NZCV word.
    fn run_pack(lhs: u32, rhs: u32) -> (u32, usize) {
        let mut pack = Assembler::new();
        emit_pack(&mut pack).unwrap();
        let pack = pack.finish().unwrap();
        let mut asm = Assembler::new();
        asm.mov_ri(HReg::EAX, i64::from(lhs)).unwrap();
        asm.alu_ri(AluOp::Cmp, HReg::EAX, i64::from(rhs)).unwrap();
        asm.raw(pack.bytes()).unwrap();
        asm.ret().unwrap();
        let code = asm.finish().unwrap();
        let mut cache = rox_cache::Cache::new_at(0x4000_0000, 1 << 16).unwrap();
        let offset = cache.alloc(code.len(), 16).unwrap();
        cache.write(offset, code.bytes()).unwrap();
        let addr = cache.code_addr(offset).unwrap();
        let mut state = rox_state::CpuState::new();
        // SAFETY: `addr` is the RX view of the bytes just written into this `Cache`, and the
        // emitted sequence is `pack; ret`, i.e. exactly the `extern "C" fn(*mut CpuState)`
        // calling convention the ABI documents. The cache outlives the call.
        let f: extern "C" fn(*mut rox_state::CpuState) =
            unsafe { core::mem::transmute(addr as usize as *const u8) };
        f(&mut state);
        (state.nzcv, pack.len())
    }

    /// The pack stores the host form of all four flags.
    ///
    /// `cmp` is the only producer here so the polarity is canonical sub (Arm C = !CF) and the
    /// expected word is an independent hand calculation for each operand pair.
    #[test]
    fn pack_writes_the_host_form() {
        // (lhs, rhs, N, Z, C, V) for a 32-bit `cmp`.
        let cases: [(u32, u32, bool, bool, bool, bool); 6] = [
            (1, 2, true, false, false, false),
            (2, 1, false, false, true, false),
            (5, 5, false, true, true, false),
            (0x8000_0000, 1, false, false, true, true),
            (0, 0x8000_0000, true, false, false, true),
            (0x8000_0000, 0x8000_0000, false, true, true, false),
        ];
        for (lhs, rhs, n, z, c, v) in cases {
            let mut expected = 0u32;
            if n {
                expected |= 0x8000_0000;
            }
            if z {
                expected |= 0x4000_0000;
            }
            if c {
                expected |= 0x2000_0000;
            }
            if v {
                expected |= 0x1000_0000;
            }
            let (host, bytes) = run_pack(lhs, rhs);
            assert_eq!(
                crate::abi::nzcv_from_host(host),
                expected,
                "cmp {lhs:#x}, {rhs:#x}: packed {host:#x}"
            );
            assert_eq!(
                host & crate::abi::HOST_BITS,
                crate::abi::nzcv_to_host(expected) & crate::abi::HOST_BITS
            );
            assert!(bytes <= 11, "the pack grew to {bytes} bytes");
        }
    }

    /// The two conversions are inverse on every flag combination.
    #[test]
    fn host_form_round_trips() {
        for nibble in 0..16u32 {
            let nzcv = nibble << 28;
            assert_eq!(
                crate::abi::nzcv_from_host(crate::abi::nzcv_to_host(nzcv)),
                nzcv
            );
            // Junk below bit 28 of the architectural word does not leak into the host form.
            assert_eq!(
                crate::abi::nzcv_to_host(nzcv | 0x0fff_ffff),
                crate::abi::nzcv_to_host(nzcv)
            );
        }
    }

    /// The bits of the default map: x0..x4, x19, x20 and SP.
    const ALL: u32 = 0xc018_001f;

    fn block(op: Op) -> Vec<Inst> {
        alloc::vec![Inst {
            addr: 0x1000,
            word: 0,
            op,
        }]
    }

    fn masks(insts: &[Inst]) -> HomeMasks {
        // The per-block masks only exist without chaining (a chain needs the whole home set).
        let config = T1Config {
            chain: false,
            ..T1Config::default()
        };
        home_masks(&config, insts)
    }

    #[test]
    fn a_logical_move_reads_its_second_operand() {
        // `mov x2, x1` is ORR x2, XZR, x1: it reads x1 even though Rn is the zero register.
        let masks = masks(&block(Op::LogicalReg {
            rd: 2,
            rn: XZR,
            rm: 1,
            shift: Shift::NONE,
            op: LogicalOp::Orr,
            is_64: true,
        }));
        assert_eq!(masks.loads, 1 << 1);
        assert_eq!(masks.stores, 1 << 2);
        assert_eq!(masks.saved, (1 << 1) | (1 << 2));
    }

    #[test]
    fn a_write_before_a_read_needs_no_load() {
        // movz x1, #1 ; mov x2, x1 -- the block computes x1 itself.
        let insts = [
            Inst {
                addr: 0x1000,
                word: 0,
                op: Op::MoveWide {
                    rd: 1,
                    imm16: 1,
                    shift: 0,
                    op: MoveWideOp::MovZ,
                    is_64: true,
                },
            },
            Inst {
                addr: 0x1004,
                word: 0,
                op: Op::LogicalReg {
                    rd: 2,
                    rn: XZR,
                    rm: 1,
                    shift: Shift::NONE,
                    op: LogicalOp::Orr,
                    is_64: true,
                },
            },
        ];
        let masks = masks(&insts);
        assert_eq!(masks.loads, 0);
        assert_eq!(masks.stores, (1 << 1) | (1 << 2));
        assert_eq!(masks.saved, (1 << 1) | (1 << 2));
    }

    #[test]
    fn sp_is_a_home_with_its_own_bit() {
        // sub sp, sp, #16 ; str x1, [sp, #128] -- both instructions touch SP.
        let insts = [
            Inst {
                addr: 0x1000,
                word: 0,
                op: Op::AddSubImm {
                    rd: XZR,
                    rn: XZR,
                    imm: 16,
                    shift12: false,
                    op: AddSubOp::Sub,
                    is_64: true,
                },
            },
            Inst {
                addr: 0x1004,
                word: 0,
                op: Op::LoadStore {
                    rt: 1,
                    addr: MemAddr::Offset { rn: XZR, imm: 128 },
                    size: 8,
                    signed: false,
                    load: false,
                    reg64: true,
                    vector: false,
                },
            },
        ];
        let masks = masks(&insts);
        // Both instructions read SP; the store also reads x1, so x1 must be loaded but is
        // never written and therefore never stored back.
        assert_eq!(masks.loads, (1 << 31) | (1 << 1));
        assert_eq!(masks.stores, 1 << 31);
        assert_eq!(masks.saved, (1 << 31) | (1 << 1));
    }

    #[test]
    fn pre_indexed_pair_and_writeback_cover_sp() {
        // stp x29, x30, [sp, #-256]! writes SP and reads both sources; x30 has a home.
        let masks = masks(&block(Op::LoadStorePair {
            rt: 29,
            rt2: 30,
            addr: MemAddr::PreIndex { rn: XZR, imm: -256 },
            size: 8,
            load: false,
            signed: false,
            vector: false,
        }));
        assert_eq!(masks.loads, (1 << 31) | (1 << 30));
        assert_eq!(masks.stores, 1 << 31);
    }

    #[test]
    fn a_register_offset_load_reads_base_and_index() {
        let masks = masks(&block(Op::LoadStore {
            rt: 3,
            addr: MemAddr::Register {
                rn: 1,
                rm: 2,
                extend: None,
                shift: 0,
            },
            size: 8,
            signed: false,
            load: true,
            reg64: true,
            vector: false,
        }));
        assert_eq!(masks.loads, (1 << 1) | (1 << 2));
        assert_eq!(masks.stores, 1 << 3);
        assert_eq!(masks.saved, (1 << 1) | (1 << 2) | (1 << 3));
    }

    #[test]
    fn a_bfm_reads_its_destination() {
        let masks = masks(&block(Op::Bitfield {
            rd: 0,
            rn: 2,
            lsb: 0,
            width: 8,
            op: BitfieldOp::Bfm,
            is_64: true,
        }));
        assert_eq!(masks.loads, (1 << 0) | (1 << 2));
        assert_eq!(masks.stores, 1 << 0);
    }

    #[test]
    fn conditional_select_reads_both_operands() {
        let masks = masks(&block(Op::CondSelect {
            rd: 0,
            rn: 1,
            rm: 2,
            cond: Cond::Eq,
            op: CondSelectOp::Csel,
            is_64: true,
        }));
        assert_eq!(masks.loads, (1 << 1) | (1 << 2));
        assert_eq!(masks.stores, 1 << 0);
    }

    #[test]
    fn multiply_add_reads_all_three_operands() {
        let masks = masks(&block(Op::Madd {
            rd: 0,
            rn: 1,
            rm: 2,
            ra: 3,
            sub: false,
            is_64: true,
        }));
        assert_eq!(masks.loads, (1 << 1) | (1 << 2) | (1 << 3));
        assert_eq!(masks.stores, 1 << 0);
    }

    #[test]
    fn chaining_keeps_every_home() {
        let config = T1Config {
            chain: true,
            ..T1Config::default()
        };
        let masks = home_masks(
            &config,
            &block(Op::MoveWide {
                rd: 1,
                imm16: 1,
                shift: 0,
                op: MoveWideOp::MovZ,
                is_64: true,
            }),
        );
        // The body-entry contract: every chained edge expects all static homes live.
        assert_eq!(masks.loads, ALL);
        assert_eq!(masks.stores, ALL);
        assert_eq!(masks.saved, ALL);
    }

    #[test]
    fn the_template_shape_kill_switch_keeps_every_home() {
        // With the kill switch off the generic template is emitted, so the per-block masks must
        // fall back to the full home set (and the generic template clobbers EFLAGS).
        let config = T1Config {
            chain: false,
            template_shapes: false,
            ..T1Config::default()
        };
        let masks = home_masks(
            &config,
            &block(Op::LogicalReg {
                rd: 2,
                rn: XZR,
                rm: 1,
                shift: Shift::NONE,
                op: LogicalOp::Orr,
                is_64: true,
            }),
        );
        assert_eq!(masks.loads, ALL);
        assert_eq!(masks.stores, ALL);
        assert_eq!(masks.saved, ALL);
        let mov = Op::LogicalReg {
            rd: 2,
            rn: XZR,
            rm: 1,
            shift: Shift::NONE,
            op: LogicalOp::Orr,
            is_64: true,
        };
        assert!(!clobbers_flags(&mov, true));
        assert!(clobbers_flags(&mov, false));
    }

    #[test]
    fn the_memory_only_map_has_no_home_masks() {
        let config = T1Config {
            register_map: RegisterMap::memory_only(),
            ..T1Config::default()
        };
        let masks = home_masks(
            &config,
            &block(Op::MoveWide {
                rd: 1,
                imm16: 1,
                shift: 0,
                op: MoveWideOp::MovZ,
                is_64: true,
            }),
        );
        assert_eq!(masks.loads, 0);
        assert_eq!(masks.stores, 0);
        assert_eq!(masks.saved, 0);
    }
}
