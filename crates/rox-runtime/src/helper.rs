//! The runtime helper table: the ABI between generated code and the runtime.
//!
//! Generated x86-64 code cannot inline syscalls, memory faults, exclusive-monitor
//! bookkeeping or safepoint parking, so it calls helpers instead. This module defines the
//! set of helpers, their argument shapes, and the table that holds their addresses. It is
//! also the place where the calling convention is written down, because both the T1/T2
//! code generators and the runtime stubs depend on it.
//!
//! # Calling convention (SysV AMD64, with the state pointer pinned)
//!
//! - RDI is always a *mut CpuState. It is the guest state of the calling thread, 64-byte
//!   aligned, and it lives for the whole run. Helpers read guest operands from it and write
//!   guest results back to it.
//! - RSI, RDX, RCX and R8 carry up to four u64 arguments, interpreted per helper (see
//!   [Helper::doc] and [Helper::abi]).
//! - RAX is the result. For helpers that can trap it is a fault code: 0 means success and
//!   a non-zero [HelperFault] asks the generated glue to deliver the corresponding trap at
//!   the current guest pc. Value helpers return the value itself.
//! - R9, R10 and R11 are caller-saved scratch; a helper may clobber them.
//! - All other SysV volatile registers (RAX, RCX, RDX, RSI, RDI, R8-R11, xmm0-15) may be
//!   clobbered. Callee-saved registers (RBX, RBP, R12-R15) must be preserved by the helper,
//!   exactly as for any SysV function.
//! - The host RSP is a normal 16-byte-aligned SysV stack at the call site. Guest SP is
//!   never in RSP, so a helper may use the host stack freely.
//! - Flags are not part of the contract: the glue either parks guest flags before the
//!   call or the helper re-derives them from CpuState.
//! - The helper must not unwind. A host panic or a Rust unwind across generated code has
//!   no recovery map; the [Platform::fatal](crate::Platform::fatal) path is the only way
//!   out.
//!
//! The table is built once, before any generated code runs, and is shared read-only.
//! Generated code loads the function address from the table (RIP-relative for in-process
//! code, absolute for a persistent cache relocation).

use core::sync::atomic::{Ordering, fence};

use rox_state::CpuState;

/// The signature of every runtime helper.
///
/// # Safety
///
/// The caller must pass a valid pointer to a live [CpuState] in state and arguments that
/// match the helper's documented shape.
pub type HelperFn =
    unsafe extern "sysv64" fn(state: *mut CpuState, a0: u64, a1: u64, a2: u64, a3: u64) -> u64;

/// What a helper returns in RAX.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HelperResult {
    /// The result is a plain value (a code address, a loaded value, ...).
    Value,
    /// The result is a [HelperFault] code; zero means success.
    FaultStatus,
}

/// The shape of one helper's arguments and result.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HelperAbi {
    /// Number of u64 arguments, in RSI, RDX, RCX, R8 order (at most four).
    pub args: u8,
    /// What RAX means.
    pub result: HelperResult,
}

/// Non-zero RAX values that ask the glue to deliver a trap.
///
/// The codes are stable: they are part of the generated-code ABI and of the persistent
/// cache format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u64)]
pub enum HelperFault {
    /// No fault.
    None = 0,
    /// Guest memory fault; the guest pc names the access.
    Memory = 1,
    /// Unallocated or unsupported instruction.
    Undefined = 2,
    /// Guest SVC.
    Syscall = 3,
    /// Guest BRK.
    Breakpoint = 4,
    /// Guest HLT.
    Halt = 5,
    /// A safepoint was requested; park before the next instruction.
    Safepoint = 6,
}

impl HelperFault {
    /// The value a helper returns in RAX.
    pub const fn code(self) -> u64 {
        self as u64
    }

    /// Decode a helper result, or None for a code this runtime version does not know.
    pub const fn from_code(code: u64) -> Option<Self> {
        Some(match code {
            0 => HelperFault::None,
            1 => HelperFault::Memory,
            2 => HelperFault::Undefined,
            3 => HelperFault::Syscall,
            4 => HelperFault::Breakpoint,
            5 => HelperFault::Halt,
            6 => HelperFault::Safepoint,
            _ => return None,
        })
    }
}

/// Every helper the generated code may call.
///
/// Variants are appended, never renumbered: the index is the slot in [HelperTable] and part
/// of the persistent cache ABI.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum Helper {
    /// Load 1 byte. Args: (guest address, host destination pointer). Returns a fault code.
    MemReadU8,
    /// Load 2 bytes little-endian. Args: (guest address, host destination pointer).
    MemReadU16,
    /// Load 4 bytes little-endian. Args: (guest address, host destination pointer).
    MemReadU32,
    /// Load 8 bytes little-endian. Args: (guest address, host destination pointer).
    MemReadU64,
    /// Store 1 byte. Args: (guest address, value).
    MemWriteU8,
    /// Store 2 bytes little-endian. Args: (guest address, value).
    MemWriteU16,
    /// Store 4 bytes little-endian. Args: (guest address, value).
    MemWriteU32,
    /// Store 8 bytes little-endian. Args: (guest address, value).
    MemWriteU64,
    /// Clear the LL/SC exclusive monitor. No arguments.
    ExclusiveClear,
    /// A full host memory barrier for DMB ISH and DSB. No arguments.
    FullFence,
    /// Poll the thread's safepoint flag. No arguments; returns Safepoint when set.
    SafepointPoll,
    /// Resolve an indirect branch target that missed the shadow map. Args: (guest pc).
    /// Returns the code address, or 0 when there is no translation.
    MissDispatch,
    /// Handle a return that did not match the host return-address stack. Args: (guest pc).
    /// Returns the code address, or 0 when there is no translation.
    ReturnMiss,
    /// Deliver a BRK. Args: (imm16). Returns Breakpoint.
    Breakpoint,
    /// Deliver an SVC after the syscall layer has decoded it. No arguments; the syscall
    /// number is in guest x8. Returns Syscall.
    Syscall,
    /// Deliver HLT. No arguments. Returns Halt.
    Halt,
}

impl Helper {
    /// Number of helpers in the table.
    pub const COUNT: usize = 16;

    /// Every helper in slot order.
    pub const ALL: [Helper; Self::COUNT] = [
        Helper::MemReadU8,
        Helper::MemReadU16,
        Helper::MemReadU32,
        Helper::MemReadU64,
        Helper::MemWriteU8,
        Helper::MemWriteU16,
        Helper::MemWriteU32,
        Helper::MemWriteU64,
        Helper::ExclusiveClear,
        Helper::FullFence,
        Helper::SafepointPoll,
        Helper::MissDispatch,
        Helper::ReturnMiss,
        Helper::Breakpoint,
        Helper::Syscall,
        Helper::Halt,
    ];

    /// The table slot, which is also the persistent-cache ABI number.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// A stable name for logs, profiles and tests.
    pub const fn name(self) -> &'static str {
        match self {
            Helper::MemReadU8 => "mem_read_u8",
            Helper::MemReadU16 => "mem_read_u16",
            Helper::MemReadU32 => "mem_read_u32",
            Helper::MemReadU64 => "mem_read_u64",
            Helper::MemWriteU8 => "mem_write_u8",
            Helper::MemWriteU16 => "mem_write_u16",
            Helper::MemWriteU32 => "mem_write_u32",
            Helper::MemWriteU64 => "mem_write_u64",
            Helper::ExclusiveClear => "exclusive_clear",
            Helper::FullFence => "full_fence",
            Helper::SafepointPoll => "safepoint_poll",
            Helper::MissDispatch => "miss_dispatch",
            Helper::ReturnMiss => "return_miss",
            Helper::Breakpoint => "breakpoint",
            Helper::Syscall => "syscall",
            Helper::Halt => "halt",
        }
    }

    /// The argument and result shape.
    pub const fn abi(self) -> HelperAbi {
        match self {
            Helper::MemReadU8 | Helper::MemReadU16 | Helper::MemReadU32 | Helper::MemReadU64 => {
                HelperAbi {
                    args: 2,
                    result: HelperResult::FaultStatus,
                }
            }
            Helper::MemWriteU8
            | Helper::MemWriteU16
            | Helper::MemWriteU32
            | Helper::MemWriteU64 => HelperAbi {
                args: 2,
                result: HelperResult::FaultStatus,
            },
            Helper::ExclusiveClear
            | Helper::FullFence
            | Helper::SafepointPoll
            | Helper::Syscall
            | Helper::Halt => HelperAbi {
                args: 0,
                result: HelperResult::FaultStatus,
            },
            Helper::MissDispatch | Helper::ReturnMiss => HelperAbi {
                args: 1,
                result: HelperResult::Value,
            },
            Helper::Breakpoint => HelperAbi {
                args: 1,
                result: HelperResult::FaultStatus,
            },
        }
    }

    /// One sentence describing what the helper does, for the runtime documentation and
    /// for the generated dispatch stub comments.
    pub const fn doc(self) -> &'static str {
        match self {
            Helper::MemReadU8 => {
                "load one guest byte and store it through the host destination pointer"
            }
            Helper::MemReadU16 => {
                "load one little-endian guest halfword into the host destination pointer"
            }
            Helper::MemReadU32 => {
                "load one little-endian guest word into the host destination pointer"
            }
            Helper::MemReadU64 => {
                "load one little-endian guest doubleword into the host destination pointer"
            }
            Helper::MemWriteU8 => "store one guest byte",
            Helper::MemWriteU16 => "store one little-endian guest halfword",
            Helper::MemWriteU32 => "store one little-endian guest word",
            Helper::MemWriteU64 => "store one little-endian guest doubleword",
            Helper::ExclusiveClear => {
                "clear the LL/SC exclusive monitor (CLREX, signals, syscalls)"
            }
            Helper::FullFence => "execute a full host memory barrier for DMB ISH and DSB",
            Helper::SafepointPoll => "poll the thread safepoint flag and report a pending request",
            Helper::MissDispatch => "resolve an indirect branch that missed the shadow map",
            Helper::ReturnMiss => "resolve a return that missed the host return-address stack",
            Helper::Breakpoint => "report a guest BRK with its 16-bit immediate",
            Helper::Syscall => "report a guest SVC after the syscall layer decoded it",
            Helper::Halt => "report guest HLT",
        }
    }
}

/// A table of helper entry points, one slot per [Helper].
///
/// Slots start out pointing at a trap stub (UD2) so that a missing install in a code path
/// fails loudly instead of calling address zero.
pub struct HelperTable {
    slots: [HelperFn; Helper::COUNT],
}

impl HelperTable {
    /// An all-missing table. Every slot must be installed before generated code runs.
    pub const fn empty() -> Self {
        HelperTable {
            slots: [missing_helper; Helper::COUNT],
        }
    }

    /// A table with the helpers that need no host context installed: the exclusive-monitor
    /// clear and the full fence.
    ///
    /// Memory and dispatch helpers need a [rox_mem::Memory] implementation and a
    /// dispatcher, which are owned by the host layer, so it installs them.
    pub fn with_core_helpers() -> Self {
        let mut table = HelperTable::empty();
        table.install(Helper::ExclusiveClear, helper_exclusive_clear);
        table.install(Helper::FullFence, helper_full_fence);
        table
    }

    /// Install an implementation for one helper.
    pub fn install(&mut self, helper: Helper, function: HelperFn) {
        self.slots[helper.index()] = function;
    }

    /// The implementation for one helper.
    #[inline]
    pub fn get(&self, helper: Helper) -> HelperFn {
        self.slots[helper.index()]
    }

    /// The address of the slot, which is what generated code loads before an indirect call.
    #[inline]
    pub fn slot_addr(&self, helper: Helper) -> usize {
        &self.slots[helper.index()] as *const HelperFn as usize
    }

    /// Number of slots in the table.
    #[inline]
    pub const fn slot_count(&self) -> usize {
        Helper::COUNT
    }

    /// True when the slot still points at the trap stub.
    pub fn is_missing(&self, helper: Helper) -> bool {
        core::ptr::fn_addr_eq(self.get(helper), missing_helper as HelperFn)
    }

    /// How many slots have been installed.
    pub fn installed(&self) -> usize {
        Helper::ALL
            .iter()
            .filter(|helper| !self.is_missing(**helper))
            .count()
    }
}

impl core::fmt::Debug for HelperTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HelperTable")
            .field("slots", &Helper::COUNT)
            .field("installed", &self.installed())
            .finish()
    }
}

/// The trap stub in every uninstalled slot.
///
/// # Safety
///
/// Satisfies [HelperFn]'s contract trivially by never returning.
unsafe extern "sysv64" fn missing_helper(
    _state: *mut CpuState,
    _a0: u64,
    _a1: u64,
    _a2: u64,
    _a3: u64,
) -> u64 {
    // A helper was called that the host layer never installed. There is no recovery: the
    // generated code has no recovery map for a runtime bug. UD2 turns it into a host
    // SIGILL that the fatal path reports.
    // SAFETY: UD2 is an unconditional trap instruction; with noreturn the block has type
    // ! and the function never returns a value.
    unsafe {
        core::arch::asm!("ud2", options(noreturn));
    }
}

/// Clear the exclusive monitor. See [Helper::ExclusiveClear].
///
/// # Safety
///
/// Satisfies [HelperFn]'s contract.
unsafe extern "sysv64" fn helper_exclusive_clear(
    state: *mut CpuState,
    _a0: u64,
    _a1: u64,
    _a2: u64,
    _a3: u64,
) -> u64 {
    // SAFETY: the helper ABI guarantees state points to a live, correctly aligned CpuState
    // for the duration of the call, and no other thread mutates it during a run.
    let state = unsafe { &mut *state };
    state.exclusive_valid = false;
    state.exclusive_addr = 0;
    state.exclusive_value = 0;
    state.exclusive_size = 0;
    HelperFault::None.code()
}

/// Execute a full host memory barrier. See [Helper::FullFence].
///
/// # Safety
///
/// Satisfies [HelperFn]'s contract.
unsafe extern "sysv64" fn helper_full_fence(
    _state: *mut CpuState,
    _a0: u64,
    _a1: u64,
    _a2: u64,
    _a3: u64,
) -> u64 {
    fence(Ordering::SeqCst);
    HelperFault::None.code()
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "sysv64" fn probe(_state: *mut CpuState, a0: u64, a1: u64, _a2: u64, _a3: u64) -> u64 {
        a0.wrapping_add(a1)
    }

    /// # Safety
    ///
    /// Satisfies [HelperFn]'s contract.
    unsafe extern "sysv64" fn probe_unsafe(
        state: *mut CpuState,
        a0: u64,
        a1: u64,
        _a2: u64,
        _a3: u64,
    ) -> u64 {
        probe(state, a0, a1, 0, 0)
    }

    #[test]
    fn ids_are_dense_and_names_are_unique() {
        for (index, helper) in Helper::ALL.iter().enumerate() {
            assert_eq!(helper.index(), index, "slot order must match the enum");
            assert!(!helper.name().is_empty());
            assert!(!helper.doc().is_empty());
            assert!(
                helper.abi().args <= 4,
                "SysV gives helpers at most four arguments"
            );
        }
        for (index, helper) in Helper::ALL.iter().enumerate() {
            for other in &Helper::ALL[index + 1..] {
                assert_ne!(helper.name(), other.name(), "helper names must be unique");
            }
        }
    }

    #[test]
    fn abi_matches_each_family() {
        for helper in [Helper::MemReadU8, Helper::MemReadU64, Helper::MemWriteU32] {
            assert_eq!(helper.abi().args, 2);
            assert_eq!(helper.abi().result, HelperResult::FaultStatus);
        }
        for helper in [Helper::ExclusiveClear, Helper::FullFence, Helper::Halt] {
            assert_eq!(helper.abi().args, 0);
            assert_eq!(helper.abi().result, HelperResult::FaultStatus);
        }
        for helper in [Helper::MissDispatch, Helper::ReturnMiss] {
            assert_eq!(helper.abi().args, 1);
            assert_eq!(helper.abi().result, HelperResult::Value);
        }
        assert_eq!(Helper::Breakpoint.abi().args, 1);
    }

    #[test]
    fn fault_codes_round_trip() {
        for code in 0..=6u64 {
            let fault = HelperFault::from_code(code).expect("known code");
            assert_eq!(fault.code(), code);
        }
        assert_eq!(HelperFault::from_code(7), None);
        assert_eq!(HelperFault::None.code(), 0);
    }

    #[test]
    fn table_starts_missing_and_installs_slots() {
        let mut table = HelperTable::empty();
        assert_eq!(table.installed(), 0);
        assert!(table.is_missing(Helper::MemReadU64));
        table.install(Helper::MemReadU64, probe_unsafe);
        assert!(!table.is_missing(Helper::MemReadU64));
        assert_eq!(table.installed(), 1);
        assert_eq!(table.slot_addr(Helper::MemReadU64) % 8, 0);
        // This is what generated code does: load the pointer from the slot address, then
        // call through it.
        // SAFETY: slot_addr points at the initialised slot for MemReadU64 inside table,
        // which outlives the read, and the slot holds a valid HelperFn.
        let loaded: HelperFn =
            unsafe { core::ptr::read(table.slot_addr(Helper::MemReadU64) as *const HelperFn) };
        assert!(core::ptr::fn_addr_eq(loaded, probe_unsafe as HelperFn));
        let mut state = CpuState::new();
        // SAFETY: state is live and aligned; probe only adds its two arguments.
        let result = unsafe { loaded(&mut state, 7, 5, 0, 0) };
        assert_eq!(result, 12);
    }

    #[test]
    fn core_helpers_clear_the_exclusive_monitor_and_fence() {
        let mut table = HelperTable::with_core_helpers();
        table.install(Helper::MemReadU64, probe_unsafe);
        assert!(!table.is_missing(Helper::ExclusiveClear));
        assert!(!table.is_missing(Helper::FullFence));
        assert!(table.is_missing(Helper::Syscall));

        let mut state = CpuState::new();
        state.exclusive_valid = true;
        state.exclusive_addr = 0x4000;
        state.exclusive_value = 0x1122;
        state.exclusive_size = 8;
        let clear = table.get(Helper::ExclusiveClear);
        // SAFETY: state is a live, aligned CpuState and the helper's ABI only touches it.
        let result = unsafe { clear(&mut state, 0, 0, 0, 0) };
        assert_eq!(result, HelperFault::None.code());
        assert!(!state.exclusive_valid);
        assert_eq!(state.exclusive_addr, 0);
        assert_eq!(state.exclusive_value, 0);
        assert_eq!(state.exclusive_size, 0);

        let fence_helper = table.get(Helper::FullFence);
        // SAFETY: as above; the fence ignores its state argument.
        let result = unsafe { fence_helper(&mut state, 0, 0, 0, 0) };
        assert_eq!(result, HelperFault::None.code());
    }

    #[test]
    fn slots_are_addressable_for_generated_code() {
        let table = HelperTable::empty();
        let first = table.slot_addr(Helper::MemReadU8);
        let second = table.slot_addr(Helper::MemReadU16);
        assert_eq!(
            second - first,
            core::mem::size_of::<HelperFn>(),
            "one function pointer per slot, in enum order"
        );
        let count = Helper::COUNT;
        assert!(table.slot_addr(Helper::Halt) < first + count * core::mem::size_of::<HelperFn>());
    }
}
