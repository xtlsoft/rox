//! The T1 error type.

use core::fmt;

use rox_cache::CacheError;
use rox_mem::MemError;

/// Everything `T1` can refuse to do.
///
/// "Translate or none" is the rule: an error never leaves partially translated code reachable,
/// and the code cache is untouched, so the caller can run T0 for the unit and retry later.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum T1Error {
    /// The block contains an instruction T1 does not translate (yet).
    Unsupported {
        /// Guest address of the offending instruction.
        pc: u64,
        /// Its raw encoding, for logs and for a `--log-unsupported` mode.
        word: u32,
        /// The decoded operation name, for the same reason.
        what: &'static str,
    },
    /// Fetching an instruction word from guest memory failed while translating.
    Fetch {
        /// Guest address of the instruction that could not be fetched.
        pc: u64,
        /// The guest memory error.
        error: MemError,
    },
    /// The x86-64 encoder rejected a template. This is a T1 bug, never guest input.
    Encode(rox_asm::Error),
    /// The code cache could not allocate or accept the block.
    Cache(CacheError),
    /// [crate::T1Config::register_map] asks for a map T1 cannot implement: a home that is not
    /// one of the registers a home may use, a duplicate home, or a home that collides with the
    /// state pointer, the call frame or T1 scratch.
    UnsupportedRegisterMap,
    /// [crate::T1::run_block] was handed a block with a null entry point.
    InvalidBlock,
    /// A translated block returned an exit code outside the documented set. This means the
    /// block was not produced by T1, or the cache was overwritten.
    BadExitCode(u64),
    /// [crate::T1Config::max_insns] is zero, so no block can be decoded.
    EmptyBlock,
    /// A single-instruction helper could not execute the guest instruction it was called for.
    ///
    /// The helper template ([crate::T1Config::helper_calls]) executes an instruction through the
    /// reference interpreter on the live `CpuState`. If that instruction traps, or the block
    /// needs a memory object the invocation did not install, the block exits at the instruction's
    /// guest PC with this error instead of mis-executing or looping on the same block.
    HelperFault {
        /// Guest address of the instruction the helper was called for.
        pc: u64,
        /// The interpreter trap, or `None` when no helper context was installed (the block
        /// needs [`crate::T1::run_block_with_mem`]).
        trap: Option<rox_interp::Trap>,
    },
    /// A persistent cache image cannot be exported from, or imported into, this translator.
    ///
    /// The payload is a short static reason ("cache base mismatch", "cache is not empty",
    /// "block layout mismatch", ...), suitable for a warning line. The image and the cache are
    /// untouched when an import fails validation; a failure after publication clears the chain
    /// and dispatch maps so no pointer can reach a partially imported block.
    CacheImage(&'static str),
}

impl fmt::Display for T1Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            T1Error::Unsupported { pc, word, what } => {
                write!(f, "unsupported {what} ({word:#010x}) at pc {pc:#x}")
            }
            T1Error::Fetch { pc, error } => {
                write!(f, "cannot fetch instruction at pc {pc:#x}: {error}")
            }
            T1Error::Encode(error) => write!(f, "x86-64 encoder rejected a template: {error}"),
            T1Error::Cache(error) => write!(f, "code cache: {error}"),
            T1Error::UnsupportedRegisterMap => {
                f.write_str("the configured register map uses an unsafe host home")
            }
            T1Error::InvalidBlock => f.write_str("translated block has a null entry point"),
            T1Error::BadExitCode(code) => write!(f, "block returned unknown exit code {code}"),
            T1Error::EmptyBlock => f.write_str("max_insns is zero"),
            T1Error::HelperFault {
                pc,
                trap: Some(trap),
            } => {
                write!(
                    f,
                    "single-instruction helper at pc {pc:#x} trapped: {trap:?}"
                )
            }
            T1Error::HelperFault { pc, trap: None } => write!(
                f,
                "single-instruction helper at pc {pc:#x} needs a helper context: run the block \
                 through run_block_with_mem"
            ),
            T1Error::CacheImage(reason) => write!(f, "persistent cache image: {reason}"),
        }
    }
}

impl core::error::Error for T1Error {}

impl From<rox_asm::Error> for T1Error {
    fn from(error: rox_asm::Error) -> Self {
        T1Error::Encode(error)
    }
}

impl From<CacheError> for T1Error {
    fn from(error: CacheError) -> Self {
        T1Error::Cache(error)
    }
}
