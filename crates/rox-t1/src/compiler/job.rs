//! Translation in three steps, for a translator several host threads share behind one lock.
//!
//! [T1::compile] reads and writes the translator's tables from start to end, so a dispatcher
//! with one translator lock compiles one block at a time. Most of a compile's time is the
//! emission, which needs none of those tables once its inputs are known:
//!
//! 1. [T1::compile_prepare] (lock held) does everything [T1::compile] does before the
//!    emitter runs: the refusal and resident-block lookups, the decode, the flag analysis
//!    and the eager translation of a paired callee. It returns a [CompileJob] that owns
//!    copies of the emitter's inputs.
//! 2. [CompileJob::emit] (no lock) runs the emitter into a private buffer.
//! 3. [T1::compile_finish] (lock held) places the bytes in the cache and publishes the block,
//!    exactly as [T1::compile] would have. A job is *stale* when anything it was prepared
//!    against is gone: a block was dropped (its callee, a region that took the PC), the cache
//!    or the configuration changed, a profile window opened or closed. A stale job publishes
//!    nothing and the caller translates again.
//!
//! Blocks other threads publish between the steps do not make a job stale: a translation
//! never depends on which other blocks exist, except through a paired callee's entry (which
//! only a drop takes away) and through the chain map, which the publication consults itself.
//! A block that counts its entries in a shared profile takes its slot when it is prepared, so
//! jobs emitted at the same time count in different slots.
//! The cold-stub pool is not read by the emission: every pooled exit is left pending and
//! resolved by the publication (to the existing entry when there is one), which gives the
//! same bytes.

use super::*;

/// The inputs of one block's emission ([T1::compile_prepare]).
pub struct CompileJob {
    pub(super) config: T1Config,
    pub(super) insts: Vec<Inst>,
    pub(super) own_need: FlagNeed,
    pub(super) successor_reads: Vec<(u64, FlagNeed)>,
    pub(super) call_target: Option<(u64, u32)>,
    pub(super) call_site: Option<CallSite>,
    pub(super) profiling: bool,
    pub(super) home_sequences: Option<HomeSequences>,
    pub(super) shared_home: Option<SharedHome>,
    pub(super) pooled: bool,
    pub(super) sve_vl: Option<crate::sve_fast::FastVl>,
    pub(super) profile_slot: Option<u32>,
    pub(super) profile_shared: bool,
    pub(super) jump_hint: Option<u64>,
    pub(super) thunk: Option<rox_thunks::Thunk>,
    pub(super) call_polls: Vec<(u64, u32)>,
    pub(super) entry_pc: u64,
    pub(super) guest_bytes: u64,
    pub(super) guest_words: u64,
    pub(super) kind: BlockKind,
    pub(super) profile_exits: Vec<FlagExit>,
    pub(super) job_gen: u64,
    pub(super) cache_base: u64,
}

/// An emitted block that is not in the cache yet ([CompileJob::emit]).
pub struct EmittedJob {
    result: Result<CompiledBlock, T1Error>,
    config: T1Config,
    call_target: Option<(u64, u32)>,
    profiling: bool,
    shared_home: Option<SharedHome>,
    profile_slot: Option<u32>,
    profile_shared: bool,
    entry_pc: u64,
    guest_bytes: u64,
    guest_words: u64,
    kind: BlockKind,
    own_need: FlagNeed,
    profile_exits: Vec<FlagExit>,
    job_gen: u64,
    cache_base: u64,
}

impl core::fmt::Debug for EmittedJob {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "EmittedJob({:#x})", self.entry_pc)
    }
}

/// What [T1::compile_prepare] found.
#[derive(Debug)]
pub enum Prepared {
    /// The block is resident already (nothing was emitted for it).
    Done(TranslatedBlock),
    /// The block is ready to be emitted.
    Job(alloc::boxed::Box<CompileJob>),
}

impl core::fmt::Debug for CompileJob {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "CompileJob({:#x})", self.entry_pc)
    }
}

impl CompileJob {
    /// The guest PC of the block.
    pub fn entry_pc(&self) -> u64 {
        self.entry_pc
    }

    /// Run the emitter. Needs no translator: the caller may drop its lock around this.
    pub fn emit(self) -> EmittedJob {
        let CompileJob {
            config,
            insts,
            own_need,
            successor_reads,
            call_target,
            call_site,
            profiling,
            home_sequences,
            shared_home,
            pooled,
            sve_vl,
            profile_slot,
            profile_shared,
            jump_hint,
            thunk,
            call_polls,
            entry_pc,
            guest_bytes,
            guest_words,
            kind,
            profile_exits,
            job_gen,
            cache_base,
        } = self;
        // An empty pool: every pooled exit goes to the pending list, and the publication
        // points it at the entry the real pool has or makes.
        let pool = StubPool::new();
        let mut compiler = Compiler::new(
            &config,
            InstList::Owned(insts),
            own_need,
            successor_reads,
            call_target,
            call_site,
            profiling,
            home_sequences.as_ref(),
            shared_home,
            pooled.then_some(&pool),
        )
        .with_sve_vl(sve_vl);
        compiler.profile_slot = profile_slot;
        compiler.profile_shared = profile_shared;
        compiler.jump_hint = jump_hint;
        compiler.thunk = thunk;
        compiler.call_polls = call_polls;
        let result = compiler.compile(entry_pc);
        EmittedJob {
            result,
            config,
            call_target,
            profiling,
            shared_home,
            profile_slot,
            profile_shared,
            entry_pc,
            guest_bytes,
            guest_words,
            kind,
            own_need,
            profile_exits,
            job_gen,
            cache_base,
        }
    }
}

impl T1 {
    /// The first step of a [T1::compile] whose emission runs without the translator (see
    /// the module text). Errors are [T1::compile]'s; a paired callee is translated whole.
    pub fn compile_prepare<M: Memory>(
        &mut self,
        cache: &mut Cache,
        state: &CpuState,
        mem: &M,
        entry_pc: u64,
        persona: Persona,
    ) -> Result<Prepared, T1Error> {
        self.deferred = None;
        self.defer_emit = true;
        let result = self.compile(cache, state, mem, entry_pc, persona);
        self.defer_emit = false;
        if let Some(job) = self.deferred.take() {
            return Ok(Prepared::Job(job));
        }
        result.map(Prepared::Done)
    }

    /// The last step: publish `job`'s block. `Ok(None)` when the job is stale (nothing was
    /// published; translate again). `mem` and `persona` are the ones the job was prepared
    /// with.
    pub fn compile_finish<M: Memory>(
        &mut self,
        cache: &mut Cache,
        mem: &M,
        job: EmittedJob,
        persona: Persona,
    ) -> Result<Option<TranslatedBlock>, T1Error> {
        let entry_pc = job.entry_pc;
        if job.job_gen != self.job_gen
            || job.cache_base != cache.rx_addr()
            || self.cache_base != job.cache_base
            || job.config != self.config
            || job.profiling != self.profiling
            || job.profile_shared != self.entry_profile.shared
            || job.shared_home != self.shared_home_for_compile(cache)
            || !self.compile_stack.is_empty()
        {
            return Ok(None);
        }
        if let Some((callee, entry)) = job.call_target
            && self.chains.entry(callee) != Some(entry)
        {
            return Ok(None);
        }
        if let Some(&error) = self.refused.get(&entry_pc) {
            return Err(error);
        }
        // Another thread translated the PC meanwhile (as its own block or as a callee).
        if !self.regions.contains_key(&entry_pc)
            && let Some(meta) = self.cache_meta.get(&entry_pc)
            && let Ok(entry) = cache.code_addr(meta.offset as usize)
        {
            return Ok(Some(TranslatedBlock {
                entry: u64::from(entry) as usize as *const u8,
                guest_pc: entry_pc,
                guest_bytes: u64::from(meta.guest_bytes),
                kind: meta.kind,
            }));
        }
        let compiled = match job.result {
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
            job.shared_home,
            Published {
                entry_pc,
                guest_bytes: job.guest_bytes,
                guest_words: job.guest_words,
                kind: job.kind,
                call_target: job.call_target,
                own_need: job.own_need,
                profile_exits: job.profile_exits,
                region: None,
                region_calls: Vec::new(),
                // [T1::compile_prepare] took it (a window that opened or closed since
                // made the job stale above).
                slot_reserved: job.profile_slot.is_some(),
            },
        )?;
        self.flags.end_compile();
        Ok(Some(block))
    }
}
