//! Code-density profiling: what one translated block cost, per guest instruction.
//!
//! The profiler exists for the T1 performance work, not for the runtime: a dispatcher never
//! needs it and the generated code never changes because of it. Call
//! [crate::T1::enable_profile] and every block translated afterwards records
//!
//! * its guest PC, its executable entry address and the offset of its body entry;
//! * the number of host bytes it emitted (prologue, body and the shared epilogue);
//! * one [`InstSpan`] per guest instruction: the operation name and the byte range of the host
//!   code its template emitted, including any `pushfq`/`popfq` flag protection around it.
//!
//! Spans are contiguous and ordered, so a byte offset inside a block belongs to exactly one
//! guest instruction (the epilogue, prologue and exit stubs are outside every span). Combined
//! with a per-address instruction count from `valgrind --tool=callgrind --dump-instr=yes`, a
//! span turns into "host instructions executed for this guest instruction", which is the number
//! the template work optimises.
//!
//! The profile is only as good as the workload that produced it: [crate::T1Stats::blocks] and
//! [crate::T1Stats::code_bytes] give the same totals without retaining the spans.

use alloc::vec::Vec;

/// One guest instruction's share of a translated block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct InstSpan {
    /// Guest PC of the instruction.
    pub guest_pc: u64,
    /// Name of the guest operation, as [crate::T1Error::Unsupported] reports it.
    pub op: &'static str,
    /// First byte of the template, relative to the block's first byte.
    pub start: u32,
    /// One past the last byte of the template.
    pub end: u32,
    /// Guest registers the instruction reads, as a bitmask over x0..x30 with bit 31 for SP.
    ///
    /// This is the compiler's guest-effects table over the decoded operation: an over-approximation
    /// for the templates that embed a whole memory access (every register the architectural
    /// instruction can read is set), and `u32::MAX` for an operation the helper does not
    /// classify. Combined with a per-block execution count it is the dynamic register-pressure
    /// histogram the home-set experiments use; the bit is "read at least once", not an operand
    /// count.
    pub reads: u32,
    /// Guest registers the instruction writes, in [`InstSpan::reads`] form.
    pub writes: u32,
}

impl InstSpan {
    /// Number of host bytes the template emitted.
    pub const fn bytes(&self) -> u32 {
        self.end - self.start
    }
}

impl BlockProfile {
    /// Bytes the guest-instruction templates emitted.
    ///
    /// This is the block minus its prologue, its exit paths and its epilogue, so it is the part
    /// of the block that is a function of the guest instructions rather than of the block
    /// boundary. The spans overlap the exit bytes (a terminator emits its exits inside its own
    /// span), so this is `host_bytes` minus the categories, not the span sum.
    pub const fn template_bytes(&self) -> u32 {
        self.host_bytes - self.prologue_bytes - self.exit_bytes - self.epilogue_bytes
    }
}

/// One direct exit's flag need, as the profiler recorded it.
///
/// The mask is the set of flag bits the exit packed for that successor
/// (`crate::T1Stats::pack_masks` counts the same thing without the per-edge breakdown).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FlagExit {
    /// Guest PC of the successor.
    pub guest_pc: u64,
    /// The bits the successor reads before writing them: N = 8, Z = 4, C = 2, V = 1.
    pub mask: u8,
    /// Whether the pack is conditional on the call frame's caller-liveness byte.
    pub caller_live: bool,
    /// Whether the pack is conditional on the call frame's return-context byte.
    ///
    /// This is the per-call-site form: the mask is then empty and the exit tests the byte a
    /// call site installed for its own continuation.
    pub dynamic: bool,
}

/// One translated block, as the profiler recorded it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BlockProfile {
    /// Guest address of the block's first instruction.
    pub guest_pc: u64,
    /// Executable address of the block's root entry (the first byte of its prologue).
    pub entry: u32,
    /// Offset of the body entry (the chained entry) from [`BlockProfile::entry`].
    pub body_offset: u32,
    /// Host bytes emitted for the whole block.
    pub host_bytes: u32,
    /// Bytes of the root prologue (a shared five-byte `call`, or the inline saves and loads).
    pub prologue_bytes: u32,
    /// Bytes emitted by every exit path: chain sites, alignment nops, flag packs and the cold
    /// stub that writes `CpuState::pc`.
    pub exit_bytes: u32,
    /// The flag-pack part of [`BlockProfile::exit_bytes`].
    pub flag_bytes: u32,
    /// The cold-stub part of [`BlockProfile::exit_bytes`]: the pc store, the exit code and the
    /// jump to the epilogue.
    pub stub_bytes: u32,
    /// Alignment nops inside [`BlockProfile::exit_bytes`], before a chain displacement field.
    pub align_bytes: u32,
    /// Bytes of the per-block epilogue (zero with the shared epilogue).
    pub epilogue_bytes: u32,
    /// Guest instructions and their host byte ranges, in emission order.
    pub insts: Vec<InstSpan>,
    /// The block's own live-in flag need, in `FlagExit::mask` form.
    pub need_in: u8,
    /// One entry per direct exit, in the order the analysis was asked.
    pub exits: Vec<FlagExit>,
}
