//! The single-instruction helper call: the escape hatch that keeps a block in the JIT.
//!
//! T1 translates one template per guest instruction and refuses a whole block when it meets an
//! instruction it has no template for. For the SVE and SME subsets (which the template slice
//! does not cover) that meant every block containing one of their instructions ran on T0,
//! dragging the scalar prefix and suffix of the block with it. This module supplies the other
//! half of the contract:
//! a **helper call** template, emitted inline in the block, that executes exactly one guest
//! instruction through the reference interpreter and then lets the block continue.
//!
//! # ABI
//!
//! The generated sequence is
//!
//! ```text
//! rdx = guest pc of the instruction          ; mov rdx, imm64
//! rax = [rdi + JIT_FRAME] ; rax = [rax + HELPER_STEP_OFF]  ; the trampoline, from the frame
//! test rax, rax ; jz fault
//! r11 = rsp ; and rsp, -16                   ; align the host stack for the Rust callee
//! push r11 ; push rdi ; push rsi ; push r11  ; preserve state, rsi, and the saved rsp
//! rsi = [rdi + JIT_FRAME]                    ; the trampoline's frame argument
//! call rax
//! add rsp, 8 ; pop rsi ; pop rdi ; pop r11 ; mov rsp, r11
//! test rax, rax ; jnz fault                  ; 0 = instruction executed
//! ```
//!
//! The callee is [`step_trampoline`], a `extern "sysv64"` Rust function:
//!
//! * `RDI` = `*mut CpuState` (the block's state pointer, unchanged);
//! * `RSI` = `*mut CallFrame` (the block's invocation frame, unchanged);
//! * `RDX` = the guest PC of the instruction to execute;
//! * `RAX` = 0 on success, 1 when the instruction trapped or no context was installed.
//!
//! The trampoline reads the [`HelperContext`] out of the frame. The context carries the
//! per-invocation memory object and one monomorphic thunk for its type, so the helper needs no
//! generic argument in the generated code and no global (T1 runs on one thread per vCPU; a
//! thread-local or a static would be wrong under the threaded dispatcher).
//!
//! # What the template has to preserve
//!
//! The helper reads and writes `CpuState` directly, so before the call the block
//!
//! 1. materialises the guest flags (`park`), because the helper may observe `nzcv`;
//! 2. spills every static guest home (x0..x4, x19, x20, SP under the default map), because the
//!    helper reads the architectural registers from memory;
//! 3. flushes the block-local value cache and drops its slots, because `r8`..`r10` are
//!    caller-saved and the Rust callee may clobber them.
//!
//! and after a successful call it reloads every home from `CpuState` and leaves the flags
//! `Parked` with the mask the block was already carrying. NZCV is unaffected by the SVE and SME
//! instructions this template is used for, so the parked mask stays valid; the block never
//! assumes anything about the *other* state the helper wrote, which lives in `CpuState` only.
//!
//! A trapped instruction takes a cold, non-chainable exit: the template records the trap in the
//! frame, writes the instruction's PC to `CpuState::pc` and returns `NextPc`. [`crate::T1::run_block`]
//! then turns the recorded fault into [`crate::T1Error::HelperFault`] instead of silently
//! re-executing the block (the dispatcher would otherwise loop on the same PC forever).
//!
//! # Chaining and persistence
//!
//! The template names no absolute host address: the trampoline comes from the call frame, so a
//! block that contains helper calls is still position-independent and a persistent cache image
//! replays it into another process unchanged. Chaining is unaffected because the helper call is
//! an ordinary inline sequence; the block's exits are emitted exactly as before.

use rox_a64::{CacheOp, Op, Persona, SysOp, SysReg};
use rox_interp::Trap;
use rox_mem::{MemError, MemErrorKind, Memory};
use rox_state::CpuState;

use crate::call::CallFrame;

/// No fault: the last helper call executed its instruction.
pub(crate) const FAULT_NONE: u64 = 0;

/// The frame had no helper entry, or the entry had no context (the block was run through
/// [`crate::T1::run_block`] but needs the memory-carrying [`crate::T1::run_block_with_mem`]).
pub(crate) const FAULT_NO_CONTEXT: u64 = 1;

/// The single-instruction interpreter trapped.
pub(crate) const FAULT_TRAP: u64 = 2;

/// One memory type's single-instruction step, as a plain function pointer.
///
/// Returns 0 when the instruction executed (with `state.pc` advanced), 1 when it trapped (with
/// the trap stored through `trap`). The instruction arrives decoded (see
/// [HelperContext::decoded]). The signature is Rust-to-Rust only; it is spelled with
/// `extern "sysv64"` so both sides agree on the frame, and it never crosses a C boundary.
pub(crate) type StepThunk =
    unsafe extern "sysv64" fn(*mut CpuState, *mut (), *const rox_a64::Inst, *mut Trap) -> u64;

/// Slots of the per-invocation decode memo ([HelperContext::decoded]).
const DECODED_SLOTS: usize = 8;

/// One memory type's page probe, as a plain function pointer.
///
/// (mem, addr, len, write) returns 0 when every byte of [addr, addr + len) lies in a
/// mapped, readable page (and, when write is nonzero, that the page also accepts a write back
/// of the byte the probe read). It returns 1 when the range is not safely accessible, so the
/// native SVE load/store template can take its helper fallback before touching the host address
/// and let the interpreter report a guest Trap instead of the host taking a SIGSEGV.
///
/// There is deliberately no Memory::probe method: the trait has only read/write, so the probe
/// is written in terms of those two operations and works for every implementation.
pub(crate) type ProbeThunk = unsafe extern "sysv64" fn(*mut (), u64, u64, u64) -> u64;

/// One system-mode memory access with stage-1 translation, as a plain function pointer.
///
/// `(mem, va, request, payload)`: the callee translates `va` through the guest's own stage-1
/// MMU and performs one scalar or pair access on the caller's memory object. `request` packs
/// the access direction in bits 0..1 (0 = load, 1 = store), a pair flag in bit 2 and the
/// element size in bits 8..15. `payload` points at two u64 slots: the loaded values for a
/// load, the store values for a store. Returns 0 when the access completed and 1 when the
/// instruction must be executed by the single-instruction interpreter helper instead (a
/// translation fault, MMIO, a store into translated code, or a page-crossing access).
///
/// It has the same Rust-to-Rust ABI shape as [StepThunk] and is installed on the per-invocation
/// [HelperContext], so a block stays position-independent and no global is involved.
pub type MemOpThunk = unsafe extern "sysv64" fn(*mut (), u64, u64, *mut u64) -> u64;

/// The memory operation used when the caller installed none: every access goes to the helper.
pub(crate) unsafe extern "sysv64" fn memory_op_unavailable(
    _mem: *mut (),
    _va: u64,
    _request: u64,
    _payload: *mut u64,
) -> u64 {
    1
}

/// One system instruction (`MRS`/`MSR`, a barrier, `TLBI`, cache maintenance or
/// `WFI`/`WFE`) for the caller's machine model, as a plain function pointer.
///
/// `(state, ctx, pc, word)`: the callee decodes `word` and performs exactly one system
/// instruction on the caller's machine, which owns the register file, the TLB, the code cache
/// and every side effect the instruction has (a translation regime, the interrupt mask, a timer,
/// the GIC, an idle wait). Returns 0 when the instruction completed and 1 when the block must
/// stop and let the caller's dispatcher execute the instruction itself.
///
/// None of this family can run through `StepThunk`: an `MRS`/`MSR` value lives in the
/// machine's register file, not in `CpuState`, a write has side effects only the machine model
/// knows, a `TLBI`/cache-maintenance operation reaches state outside `CpuState` (the TLB, the
/// translated-code cache) and `WFI`/`WFE` has to hand the vCPU back to its scheduler. The thunk
/// therefore mirrors the caller's own system-instruction dispatch. It has the same Rust-to-Rust
/// ABI shape as [MemOpThunk] and is installed on the per-invocation `HelperContext`, so a block
/// stays position-independent and no global is involved.
pub type SysRegThunk = unsafe extern "sysv64" fn(*mut CpuState, *mut (), u64, u32) -> u64;

/// One load/store exclusive for the caller's machine model, as a plain function pointer.
///
/// `(state, ctx, pc, word)`: the callee decodes exactly one `LDXR`/`LDAXR`/`STXR`/`STLXR` or
/// pair form and executes it against the machine-wide exclusive monitor, the vCPU's stage-1
/// translation and its page generations. It returns 0 when the instruction retired (with
/// `state.pc` advanced) and 1 when the caller must run it through the interpreter instead (a
/// translation or alignment fault, an MMIO address, or a store that overlaps translated code).
///
/// The monitor and the page-generation check live outside `CpuState`, so the generated block
/// cannot perform the access itself. The thunk is the same entry the caller's interpreter uses,
/// which is what keeps a translated exclusive and an interpreted one identical under SMP.
pub type ExclusiveThunk = unsafe extern "sysv64" fn(*mut CpuState, *mut (), u64, u32) -> u64;

/// The per-invocation thunks a full-system dispatcher installs for one block run.
///
/// Both entries are plain function pointers with an opaque context, so the generated code stays
/// position-independent and no global (and no thread-local) is involved: a block compiled once
/// runs under any vCPU's machine model, and two vCPUs on two host threads never share one.
#[derive(Clone, Copy, Debug)]
pub struct SystemHooks {
    /// The stage-1 memory access the native load/store templates call ([MemOpThunk]).
    pub memory_op: MemOpThunk,
    /// The system-register access the `MRS`/`MSR` helper template calls ([SysRegThunk]), or the
    /// "unavailable" entry that defers to the interpreter step.
    pub sysreg: SysRegThunk,
    /// The opaque machine context handed to `sysreg`. A null pointer means the caller has no
    /// machine model, and the template runs the instruction through the interpreter step.
    pub sysreg_ctx: *mut (),
    /// The load/store exclusive entry ([ExclusiveThunk]), or the "unavailable" entry that
    /// refuses the instruction and lets the dispatcher interpret it.
    pub exclusive: ExclusiveThunk,
    /// The opaque machine context handed to `exclusive`. A null pointer means the caller has no
    /// machine-wide monitor, so an exclusive instruction keeps the whole-block refusal.
    pub exclusive_ctx: *mut (),
    /// Where the trampoline stores, right before each `sysreg` call, how many guest
    /// instructions this invocation retired before the instruction being executed (the chained
    /// blocks before it plus the current block's prefix), or null when the caller does not
    /// need it. A system dispatcher uses it to give an in-block counter read
    /// (`MRS CNTVCT_EL0`) the exact value the interpreter would read at that instruction.
    pub retired: *mut u64,
}

impl SystemHooks {
    /// Hooks for a dispatcher with no system-register ABI: memory only, every `MRS`/`MSR` stays
    /// refused (the default `T1Config::helper_sysreg` is off, so no template asks for it).
    pub fn memory_only(memory_op: MemOpThunk) -> SystemHooks {
        SystemHooks {
            memory_op,
            sysreg: sysreg_unavailable,
            sysreg_ctx: core::ptr::null_mut(),
            exclusive: exclusive_unavailable,
            exclusive_ctx: core::ptr::null_mut(),
            retired: core::ptr::null_mut(),
        }
    }
}

/// The system-register entry used when the caller installed none.
pub(crate) unsafe extern "sysv64" fn sysreg_unavailable(
    _state: *mut CpuState,
    _ctx: *mut (),
    _pc: u64,
    _word: u32,
) -> u64 {
    1
}

/// The exclusive entry used when the caller installed none.
pub(crate) unsafe extern "sysv64" fn exclusive_unavailable(
    _state: *mut CpuState,
    _ctx: *mut (),
    _pc: u64,
    _word: u32,
) -> u64 {
    1
}

/// The per-invocation context a helper call needs.
///
/// It lives on [crate::T1::run_block]'s stack for the duration of one invocation and is
/// reached through the call frame, so nothing here is global and two vCPUs on two host threads
/// never share one.
pub(crate) struct HelperContext {
    /// The `*mut M` handed to [crate::T1::run_block_with_mem].
    mem: *mut (),
    /// The monomorphic step thunk for `M`.
    step: StepThunk,
    /// The monomorphic page probe for `M`.
    probe: ProbeThunk,
    /// The system-mode memory-operation entry for `M`, or [memory_op_unavailable].
    memory_op: MemOpThunk,
    /// The system-register entry for the caller's machine, or [sysreg_unavailable].
    sysreg: SysRegThunk,
    /// The opaque machine context handed to `sysreg`. A null context means the caller installed
    /// no system-register ABI, so the template runs the instruction through the interpreter step
    /// instead.
    sysreg_ctx: *mut (),
    /// The load/store exclusive entry for the caller's machine, or [exclusive_unavailable].
    exclusive: ExclusiveThunk,
    /// The opaque machine context handed to `exclusive`.
    exclusive_ctx: *mut (),
    /// [crate::SystemHooks::retired], or null.
    retired: *mut u64,
    /// The decoding persona, taken from the translator's last compile.
    persona: Persona,
    /// Which [HelperContext::decoded] slots hold an instruction (bit n = slot n). One byte, so
    /// building a context for every dispatcher round trip stays free.
    decoded_valid: u8,
    /// The `(pc, word)` each valid [HelperContext::decoded] slot holds.
    decoded_key: [core::mem::MaybeUninit<(u64, u32)>; DECODED_SLOTS],
    /// The helper instructions this invocation has decoded, direct-mapped by PC.
    ///
    /// A helper call used to decode its instruction word every time, which for the SVE space
    /// costs more than executing it. A hot loop stays inside one invocation (its blocks chain),
    /// so remembering the last instruction decoded at each of a few PC slots removes the
    /// decode from every iteration after the first. The key is the PC and the word the block
    /// was translated from, so rewritten code misses.
    decoded: [core::mem::MaybeUninit<rox_a64::Inst>; DECODED_SLOTS],
}

impl HelperContext {
    /// A context that runs the instruction through the interpreter with the caller's memory.
    pub(crate) fn new<M: Memory>(mem: &mut M, persona: Persona) -> HelperContext {
        HelperContext {
            mem: mem as *mut M as *mut (),
            step: step_thunk::<M>,
            probe: probe_thunk::<M>,
            memory_op: memory_op_unavailable,
            sysreg: sysreg_unavailable,
            sysreg_ctx: core::ptr::null_mut(),
            exclusive: exclusive_unavailable,
            exclusive_ctx: core::ptr::null_mut(),
            retired: core::ptr::null_mut(),
            persona,
            decoded_valid: 0,
            decoded_key: [core::mem::MaybeUninit::uninit(); DECODED_SLOTS],
            decoded: [core::mem::MaybeUninit::uninit(); DECODED_SLOTS],
        }
    }

    /// Install the system-mode memory-operation entry for this invocation.
    pub(crate) fn set_memory_op(&mut self, op: MemOpThunk) {
        self.memory_op = op;
    }

    /// Install the machine's system-register entry and its opaque context for this invocation.
    ///
    /// A null `ctx` leaves the system-register ABI uninstalled: an `MRS`/`MSR` helper template
    /// then runs the instruction through the single-instruction interpreter step, which is what
    /// a user-mode T1 without a machine model does.
    pub(crate) fn set_sysreg(&mut self, thunk: SysRegThunk, ctx: *mut ()) {
        self.sysreg = thunk;
        self.sysreg_ctx = ctx;
    }

    /// Install the slot that receives the retired-instruction prefix before a system call.
    pub(crate) fn set_retired_slot(&mut self, slot: *mut u64) {
        self.retired = slot;
    }

    /// Install the machine's exclusive entry and its opaque context for this invocation.
    pub(crate) fn set_exclusive(&mut self, thunk: ExclusiveThunk, ctx: *mut ()) {
        self.exclusive = thunk;
        self.exclusive_ctx = ctx;
    }

    /// A context with no guest memory: pure SVE templates work, anything that touches memory
    /// traps as a memory fault instead of dereferencing a null pointer.
    pub(crate) fn without_memory(persona: Persona) -> HelperContext {
        HelperContext {
            mem: core::ptr::null_mut(),
            step: step_thunk_no_memory,
            probe: probe_unavailable,
            memory_op: memory_op_unavailable,
            sysreg: sysreg_unavailable,
            sysreg_ctx: core::ptr::null_mut(),
            exclusive: exclusive_unavailable,
            exclusive_ctx: core::ptr::null_mut(),
            retired: core::ptr::null_mut(),
            persona,
            decoded_valid: 0,
            decoded_key: [core::mem::MaybeUninit::uninit(); DECODED_SLOTS],
            decoded: [core::mem::MaybeUninit::uninit(); DECODED_SLOTS],
        }
    }
}

/// Byte offset of the monomorphic page probe inside [HelperContext].
///
/// Generated load/store templates reach the context through the call frame and load this field
/// directly, so no extra call-frame slot (and no persistent-image layout change) is needed.
pub(crate) const PROBE_STEP_OFF: i32 = core::mem::offset_of!(HelperContext, probe) as i32;

/// Byte offset of the memory object inside [HelperContext].
pub(crate) const PROBE_MEM_OFF: i32 = core::mem::offset_of!(HelperContext, mem) as i32;

/// Byte offset of the system memory-operation entry inside [HelperContext].
pub(crate) const MEMORY_OP_OFF: i32 = core::mem::offset_of!(HelperContext, memory_op) as i32;

/// The single-instruction interpreter step for one concrete memory type.
unsafe extern "sysv64" fn step_thunk<M: Memory>(
    state: *mut CpuState,
    mem: *mut (),
    inst: *const rox_a64::Inst,
    trap: *mut Trap,
) -> u64 {
    // SAFETY: the caller (the trampoline) passes the `*mut CpuState` it was called with, the
    // `*mut M` it stored in the context and a pointer to the context's own persona; all three
    // outlive the call and are exclusively borrowed for its duration.
    let state = unsafe { &mut *state };
    // SAFETY: `mem` is the context's `*mut M`, exclusively borrowed by this call.
    let mem = unsafe { &mut *(mem as *mut M) };
    // SAFETY: `inst` points at the context's decode memo, valid for this call.
    // The word it was decoded from comes from the block, not from a fetch: that is what lets a
    // register-only helper run with the no-memory context, whose every fetch would fault.
    let inst = unsafe { &*inst };
    match rox_interp::execute(state, mem, inst) {
        Ok(()) => 0,
        Err(error) => {
            // SAFETY: the trampoline passes a pointer to its own stack slot.
            unsafe {
                *trap = error;
            }
            1
        }
    }
}

/// The step used when the caller has no memory object: every access is unmapped.
unsafe extern "sysv64" fn step_thunk_no_memory(
    state: *mut CpuState,
    _mem: *mut (),
    inst: *const rox_a64::Inst,
    trap: *mut Trap,
) -> u64 {
    // SAFETY: as in `step_thunk`; the memory is a fresh stack value that faults on every access.
    let state = unsafe { &mut *state };
    // SAFETY: `inst` points at the context's decode memo, valid for this call.
    let inst = unsafe { &*inst };
    let mut mem = NoMemory;
    match rox_interp::execute(state, &mut mem, inst) {
        Ok(()) => 0,
        Err(error) => {
            // SAFETY: the trampoline passes a pointer to its own stack slot.
            unsafe {
                *trap = error;
            }
            1
        }
    }
}

/// A probe for a context that has no guest memory object: every access is unsafe.
pub(crate) unsafe extern "sysv64" fn probe_unavailable(
    _mem: *mut (),
    _addr: u64,
    _len: u64,
    _write: u64,
) -> u64 {
    1
}

/// Host page size the probe steps by. Guest mappings are page-granular, so checking the first
/// byte of every page the range touches is enough to prove the whole range is mapped.
const PROBE_PAGE: u64 = 4096;

/// The page probe for one concrete memory type.
///
/// The range is walked from `addr` to the first page boundary after it, then one byte per page
/// start. Only addresses the instruction actually covers are touched, so an identity mapping
/// whose host base is not page-aligned (the differential tests) probes successfully. A store
/// probe reads the byte and writes the same value back: that is the closest check the
/// [Memory] trait can make for write permission, and it leaves the byte unchanged.
unsafe extern "sysv64" fn probe_thunk<M: Memory>(
    mem: *mut (),
    addr: u64,
    len: u64,
    write: u64,
) -> u64 {
    if mem.is_null() || len == 0 {
        return u64::from(mem.is_null());
    }
    // SAFETY: the generated code passes the context's own `*mut M`, exclusively borrowed for
    // the duration of the probe call.
    let mem = unsafe { &mut *(mem as *mut M) };
    let Some(end) = addr.checked_add(len - 1) else {
        return 1;
    };
    let mut at = addr;
    loop {
        let mut byte = [0u8; 1];
        if mem.read(at, &mut byte).is_err() {
            return 1;
        }
        if write != 0 && mem.write(at, &byte).is_err() {
            return 1;
        }
        if at >= end {
            return 0;
        }
        let boundary = (at | (PROBE_PAGE - 1)).checked_add(1);
        match boundary {
            Some(next) if next <= end => at = next,
            _ => return 0,
        }
    }
}

/// A memory object that reports every access as unmapped.
struct NoMemory;

impl Memory for NoMemory {
    fn read(&self, addr: u64, _buf: &mut [u8]) -> Result<(), MemError> {
        Err(MemError::new(addr, MemErrorKind::Unmapped))
    }

    fn write(&mut self, addr: u64, _buf: &[u8]) -> Result<(), MemError> {
        Err(MemError::new(addr, MemErrorKind::Unmapped))
    }
}

/// Helper kind for an ordinary single-instruction interpreter call.
pub(crate) const HELPER_KIND_STEP: u64 = 0;

/// Helper kind for a system-register access routed through [HelperContext::sysreg].
pub(crate) const HELPER_KIND_SYSREG: u64 = 1;

/// Helper kind for a load/store exclusive routed through [HelperContext::exclusive].
pub(crate) const HELPER_KIND_EXCLUSIVE: u64 = 2;

/// Turn a machine-helper status into the trampoline's fault record.
///
/// A status of zero means the thunk advanced `state.pc` itself, exactly like a retired
/// instruction. Any other status leaves the guest PC on the instruction and records a helper
/// fault, which the dispatcher replays through its interpreter.
extern "sysv64" fn finish_machine_helper(frame: &mut CallFrame, pc: u64, status: u64) -> u64 {
    if status == 0 {
        FAULT_NONE
    } else {
        frame.helper_fault = FAULT_TRAP;
        frame.helper_fault_pc = pc;
        frame.helper_trap = None;
        1
    }
}

/// The trampoline generated code calls: execute one guest instruction at `pc`.
///
/// `state` is the block's state pointer, `frame` its call frame, `pc` the guest address of
/// the instruction and `kind` the class the template was emitted for
/// ([HELPER_KIND_STEP] or [HELPER_KIND_SYSREG], passed in `r8`). Returns 0 on success and 1 on
/// a fault, which is what the emitted `test`/`jnz` pair branches on. The fault record is left
/// in the frame for [`crate::T1::run_block`].
pub(crate) extern "sysv64" fn step_trampoline(
    state: *mut CpuState,
    frame: *mut CallFrame,
    pc: u64,
    word: u32,
    kind: u64,
) -> u64 {
    if state.is_null() || frame.is_null() {
        return 1;
    }
    // The lazy V/Z alias: Rust code only ever sees a current Z register file.
    // SAFETY: `state` is the non-null `CpuState` of the current invocation (see below).
    unsafe { (*state).sync_z() };
    // SAFETY: the generated code passes the `CpuState` and `CallFrame` pointers of the current
    // invocation, which outlive the call and are not aliased by anything else for its duration.
    let frame = unsafe { &mut *frame };
    frame.helper_calls += 1;
    let context = frame.helper;
    if context.is_null() {
        frame.helper_fault = FAULT_NO_CONTEXT;
        frame.helper_fault_pc = pc;
        return 1;
    }
    // SAFETY: `context` is installed by `run_block`/`run_block_with_mem` for exactly this
    // invocation and outlives the call; nothing else touches it while the block runs.
    let context = unsafe { &mut *context };
    // SAFETY: as above for the state pointer.
    let state = unsafe { &mut *state };
    // The instruction the block named is the one that executes, whatever the guest PC field
    // happened to contain: a mid-block helper instruction never moved it.
    state.pc = pc;
    if kind == HELPER_KIND_SYSREG {
        // An `MRS`/`MSR` needs the machine's register file and its side effects. The installed
        // thunk owns both; without one (a context built by a caller that has no machine model)
        // the instruction falls through to the interpreter step, which is the user-mode
        // behaviour every other system instruction keeps.
        if !context.sysreg_ctx.is_null() {
            if !context.retired.is_null() {
                // A counting frame knows the current block (its body entry already charged the
                // whole block); a single-step frame runs one one-instruction block per call.
                let before = if frame.current_insns != 0 {
                    frame
                        .retired
                        .saturating_sub(frame.current_insns)
                        .saturating_add(pc.wrapping_sub(frame.current_pc) / 4)
                } else {
                    0
                };
                // SAFETY: the caller installed this slot for the invocation and keeps it valid
                // for the duration of the call.
                unsafe { *context.retired = before };
            }
            // SAFETY: the generated code passes the `CpuState` of this invocation, and the
            // context's own opaque pointer, which the caller keeps valid for the call.
            let status =
                unsafe { (context.sysreg)(state as *mut CpuState, context.sysreg_ctx, pc, word) };
            return finish_machine_helper(frame, pc, status);
        }
    }
    if kind == HELPER_KIND_EXCLUSIVE {
        // A load/store exclusive needs the machine-wide monitor and the page generations, which
        // live outside `CpuState`. The caller installs the same entry its interpreter uses; a
        // missing one is a fault the dispatcher replays through the interpreter, never a
        // silent skip.
        let status = if context.exclusive_ctx.is_null() {
            1
        } else {
            // SAFETY: as for the system entry above.
            unsafe { (context.exclusive)(state as *mut CpuState, context.exclusive_ctx, pc, word) }
        };
        return finish_machine_helper(frame, pc, status);
    }
    let mut trap = Trap::Halt;
    let slot = (pc >> 2) as usize % DECODED_SLOTS;
    // SAFETY: a slot's key is initialised whenever its valid bit is set.
    let hit = context.decoded_valid & (1 << slot) != 0
        && unsafe { context.decoded_key[slot].assume_init() } == (pc, word);
    if !hit {
        context.decoded[slot].write(rox_a64::decode(word, pc, &context.persona));
        context.decoded_key[slot].write((pc, word));
        context.decoded_valid |= 1 << slot;
    }
    // SAFETY: the thunk is instantiated for the memory type the context was built with, and it
    // receives exactly the arguments it expects; the slot was written above or by an earlier
    // call with the same key.
    let status = unsafe {
        (context.step)(
            state as *mut CpuState,
            context.mem,
            context.decoded[slot].as_ptr(),
            &mut trap as *mut Trap,
        )
    };
    if status == 0 {
        FAULT_NONE
    } else {
        frame.helper_fault = FAULT_TRAP;
        frame.helper_fault_pc = pc;
        frame.helper_trap = Some(trap);
        1
    }
}

/// Which classes of helper-lifted instruction a translator keeps inside a block.
///
/// The decode side needs the same answer as the emitter: a block boundary must not be placed
/// before an instruction the template will translate, or the mixed scalar+SVE/SME block would
/// be split even though the vector instruction stays in the JIT.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Coverage {
    /// Register-only SVE/SME instructions ([crate::T1Config::helper_calls]).
    pub(crate) pure: bool,
    /// SVE/SME loads, stores, gathers and prefetches ([crate::T1Config::helper_memory]).
    pub(crate) memory: bool,
    /// The native template set ([crate::T1Config::native_sve], see [crate::sve]).
    pub(crate) native: bool,
    /// The native NEON templates ([crate::T1Config::native_neon], see [crate::neon]).
    pub(crate) native_neon: bool,
    /// The system-register helper class ([crate::T1Config::helper_sysreg]): every `MRS`/`MSR`
    /// an SME register does not already cover runs through the caller's [SysRegThunk].
    pub(crate) sysreg: bool,
    /// The load/store exclusive class: every `LDXR`/`LDAXR`/`STXR`/`STLXR` and pair form runs
    /// through the caller's [ExclusiveThunk]. Only a system-mode translator has the machine-wide
    /// monitor the thunk needs, so a user-mode caller keeps the refusal.
    pub(crate) exclusive: bool,
    /// Guest memory sits behind a system MMU ([crate::T1Config::system_mem]): the native NEON
    /// structure loads/stores, which address guest memory directly, are not covered.
    pub(crate) system_mem: bool,
}

impl Coverage {
    /// The coverage a configuration asks for.
    pub(crate) fn of(config: &crate::T1Config) -> Coverage {
        let live = config.helper_calls && config.chain;
        Coverage {
            pure: live,
            memory: live && config.helper_memory,
            native: config.native_sve,
            native_neon: config.native_neon,
            // A system-register write must be able to stop the block, so it keeps the helper's
            // chaining precondition; the thunk itself comes from the caller's dispatcher.
            sysreg: live && config.helper_sysreg,
            // An exclusive access needs the caller's machine-wide monitor, and the system
            // executor is the only caller that installs one.
            exclusive: live && config.helper_sysreg && config.system_mem,
            system_mem: config.system_mem,
        }
    }

    /// Whether a template covers `op`/`word`.
    ///
    /// `word` is only consulted for an unallocated encoding: the `TLBI` and cache-maintenance
    /// system spaces are recognised by their encoding, not by a decoded operation.
    pub(crate) fn covers(self, op: &Op, word: u32) -> bool {
        let helper = match classify_system(op, word) {
            Some(HelperKind::Pure) => self.pure,
            Some(HelperKind::Memory) => self.memory,
            Some(HelperKind::System) => self.sysreg,
            Some(HelperKind::Exclusive) => self.exclusive,
            None => false,
        };
        if helper || (self.system_mem && self.pure && is_fp_simd(op)) {
            return true;
        }
        if self.native && crate::sve::covers(op) {
            return true;
        }
        if !self.native_neon {
            return false;
        }
        match crate::neon::plan(op, word) {
            // The floating-point templates need a helper call as their cold fallback, which
            // only exists when the pure helper class is live; without it they are not
            // translatable at all (the block boundary is placed before them as before).
            Some(native) if self.system_mem && native.base_register().is_some() => false,
            Some(native) => !native.needs_helper() || self.pure,
            None => false,
        }
    }

    /// Whether any class is covered.
    pub(crate) const fn any(self) -> bool {
        self.pure || self.memory || self.native || self.sysreg
    }
}

/// Whether a helper-lifted instruction touches guest memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum HelperKind {
    /// The instruction reads and writes guest state only.
    Pure,
    /// The instruction may read or write guest memory, so the invocation needs a memory object.
    Memory,
    /// The instruction is a system-register access, which only the caller's machine model can
    /// execute: it runs through [SysRegThunk] instead of the interpreter step.
    System,
    /// The instruction is a load/store exclusive, which only the caller's machine-wide monitor
    /// can execute: it runs through [ExclusiveThunk] instead of the interpreter step.
    Exclusive,
}

/// The SVE/SME instructions this template can hand to the interpreter, and whether they use
/// memory.
///
/// The template is deliberately limited to the SVE and SME spaces. Those are the instructions
/// the T1 slice has no templates for *and* whose architectural state (`z0..z31`, `p0..p15`,
/// FFR, SVCR, ZA, ZT0, SMCR_ELx) lives entirely in `CpuState`, so a helper call has no
/// register-home or flag side channel to preserve beyond the general spill. The one system
/// instruction family it covers is the SME system-register MRS/MSR ([`sme_system_register`]),
/// which the interpreter implements on the same `CpuState` fields and which never touches NZCV.
/// Every other unsupported operation keeps the old whole-block refusal.
pub(crate) fn classify(op: &Op) -> Option<HelperKind> {
    match op {
        // SME loads, stores and the whole-ZA-row LDR/STR: these need the guest memory object.
        Op::SmeLdSt1 { .. } | Op::SmeLdStQ { .. } | Op::SmeZaMem { .. } => Some(HelperKind::Memory),
        // Loads, stores and prefetches: these need the guest memory object.
        Op::SveLd1r { .. }
        | Op::SveLdFf { .. }
        | Op::SveLdSt { .. }
        | Op::SveLdrStr { .. }
        | Op::SveLdStMulti { .. }
        | Op::SveLdnt1 { .. }
        | Op::SveLdnt1Base { .. }
        | Op::SveLdStConsecutive { .. }
        | Op::SveGather { .. }
        | Op::SveGatherExt { .. }
        | Op::SveLd1rExt { .. }
        | Op::SvePrf { .. } => Some(HelperKind::Memory),
        // SME state movement and arithmetic are register-only, like the SVE space below.
        Op::SmeSvcr { .. }
        | Op::SmeZero { .. }
        | Op::SmeMova { .. }
        | Op::SmeMovaQ { .. }
        | Op::SmeAddVec { .. }
        | Op::SmeOuterInt { .. }
        | Op::SmeOuterFp { .. }
        | Op::SmeOuterBf { .. }
        | Op::Sme2Sel { .. }
        | Op::Sme2Permute { .. }
        | Op::Sme2Rshr { .. }
        | Op::SmeMovaMulti { .. }
        | Op::Sme2Dot { .. }
        | Op::Sme2DotIndexed { .. }
        | Op::Sme2WidenMac { .. } => Some(HelperKind::Pure),
        // The SME system registers: SMSTART/SMSTOP's own SVCR, the SMCR_ELx length/FA64
        // controls, the ZCR_EL1 length control they interact with and the two ID images the
        // feature-discovery path reads. Every one is implemented by the interpreter on
        // `CpuState` and leaves NZCV alone.
        Op::System {
            op: SysOp::Mrs { reg, .. } | SysOp::Msr { reg, .. },
        } if sme_system_register(*reg) => Some(HelperKind::Pure),
        // EL0 registers the interpreter implements on `CpuState` alone: TPIDR2_EL0, the
        // SSBS/DIT PSTATE views, FEAT_RNG and the EL0 view of the feature ID registers.
        Op::System {
            op: SysOp::Mrs { reg, .. } | SysOp::Msr { reg, .. },
        } if user_system_register(*reg) => Some(HelperKind::Pure),
        // Armv8.x scalar extensions without a native template.
        Op::Pacga { .. } | Op::Fjcvtzs { .. } | Op::FlagM { .. } | Op::MsrImm { .. } => {
            Some(HelperKind::Pure)
        }
        Op::SveDupm { .. } => Some(HelperKind::Pure),
        // The Armv8 crypto extensions (AES, SHA-1, SHA-256, PMULL): register-only on the V
        // file, no NZCV. Refusing them cost one dispatcher round trip through T0 per
        // instruction, which is what `go build` spent most of its time on (it SHA-256s every
        // input and output of the build cache).
        Op::Aes { .. } | Op::Sha1 { .. } | Op::Sha256 { .. } | Op::Pmull { .. } => {
            Some(HelperKind::Pure)
        }
        // FEAT_MOPS: one out-of-line call performs the whole copy or set.
        Op::Mops { .. } => Some(HelperKind::Memory),
        // Every other MRS/MSR: the register file and the side effects of a write belong to the
        // caller's machine model, so the template defers to its system-register thunk.
        Op::System {
            op: SysOp::Mrs { .. } | SysOp::Msr { .. },
        } => Some(HelperKind::System),
        // The barrier/WFI family. Every one of them is a machine operation with no
        // register-to-register semantics: an `ISB` asks the dispatcher to republish the
        // translation regime, `WFI`/`WFE` hands the vCPU back to its scheduler, and
        // `DSB`/`DMB` are no-ops for this functional model but still a system instruction the
        // interpreter retires as its own step.
        Op::System {
            op: SysOp::Isb | SysOp::Dsb(_) | SysOp::Dmb(_) | SysOp::Wfi | SysOp::Wfe,
        } => Some(HelperKind::System),
        // Cache maintenance. `DC ZVA` writes the zero line through the caller's memory object,
        // `IC IVAU` asks the dispatcher to check whether the published line holds translated
        // code, and the rest of the decoded cache forms are no-ops for this model.
        Op::System {
            op: SysOp::Cache { .. },
        } => Some(HelperKind::System),
        // Everything else in the SVE space is register-only.
        Op::Sve2AbsAcc { .. }
        | Op::Sve2Adcl { .. }
        | Op::Sve2AddLongPair { .. }
        | Op::Sve2Addhn { .. }
        | Op::Sve2Cadd { .. }
        | Op::Sve2Cdot { .. }
        | Op::Sve2Cmla { .. }
        | Op::Sve2EorBt { .. }
        | Op::Sve2Extend { .. }
        | Op::Sve2IndexedInt { .. }
        | Op::Sve2Mad { .. }
        | Op::Sve2MatMul { .. }
        | Op::Sve2MinMaxImm { .. }
        | Op::Sve2Mla { .. }
        | Op::Sve2MulH { .. }
        | Op::Sve2MulHigh { .. }
        | Op::Sve2MulVec { .. }
        | Op::Sve2Pair { .. }
        | Op::Sve2Pmul { .. }
        | Op::Sve2Pmull { .. }
        | Op::Sve2PredBinary { .. }
        | Op::Sve2PredSat { .. }
        | Op::Sve2PredSatAcc { .. }
        | Op::Sve2PredShift { .. }
        | Op::Sve2PredShiftReg { .. }
        | Op::Sve2PredShiftRev { .. }
        | Op::Sve2PredShiftRound { .. }
        | Op::Sve2PredShiftRoundU { .. }
        | Op::Sve2PredShiftSatImm { .. }
        | Op::Sve2PredShiftSatReg { .. }
        | Op::Sve2PredUnary { .. }
        | Op::Sve2RevSub { .. }
        | Op::Sve2Sbc { .. }
        | Op::Sve2ShiftAcc { .. }
        | Op::Sve2ShiftImm { .. }
        | Op::Sve2ShiftInsert { .. }
        | Op::Sve2ShiftLong { .. }
        | Op::Sve2ShiftNarrow { .. }
        | Op::Sve2ShiftRoundAcc { .. }
        | Op::Sve2Sqrdcmlah { .. }
        | Op::Sve2Sqrdml { .. }
        | Op::Sve2Wide { .. }
        | Op::Sve2WideAcc { .. }
        | Op::Sve2WideIndexed { .. }
        | Op::Sve2WideMla { .. }
        | Op::Sve2WideWord { .. }
        | Op::Sve2Xar { .. }
        | Op::Sve2Xtn { .. }
        | Op::SveAddSubImm { .. }
        | Op::SveArith { .. }
        | Op::Sve2Div { .. }
        | Op::SveLogical { .. }
        | Op::SveLogicalImm { .. }
        | Op::SveBfmmla { .. }
        | Op::SveBitwise { .. }
        | Op::SveBrk { .. }
        | Op::SveBrkProp { .. }
        | Op::SveBrkn { .. }
        | Op::SveCmp { .. }
        | Op::SveCmpImm { .. }
        | Op::SveCnt { .. }
        | Op::SveCntp { .. }
        | Op::SveCompact { .. }
        | Op::SveCountScalar { .. }
        | Op::SveDot { .. }
        | Op::SveDupScalar { .. }
        | Op::SveExtConstruct { .. }
        | Op::SveFmmla { .. }
        | Op::SveFpArith { .. }
        | Op::SveFpBinary { .. }
        | Op::SveFpCadd { .. }
        | Op::SveFpCmla { .. }
        | Op::SveFpCmlaElem { .. }
        | Op::SveFpCompare { .. }
        | Op::SveFpCpyImm { .. }
        | Op::SveFpDot { .. }
        | Op::SveFpDupImm { .. }
        | Op::SveDupImm { .. }
        | Op::SveMulImm { .. }
        | Op::SveAddVl { .. }
        | Op::SveCpyImm { .. }
        | Op::SveDupIndexed { .. }
        | Op::SveFpArithImm { .. }
        | Op::SveFpEstimate { .. }
        | Op::SveFpFadda { .. }
        | Op::SveFpFexpa { .. }
        | Op::SveFpFlogb { .. }
        | Op::SveFpFma { .. }
        | Op::SveFpFtmad { .. }
        | Op::SveFpFtsmul { .. }
        | Op::SveFpFtssel { .. }
        | Op::SveFpMlaLong { .. }
        | Op::SveFpPair { .. }
        | Op::SveFpReduce { .. }
        | Op::SveFpStep { .. }
        | Op::SveFpUnary { .. }
        | Op::SveHistcnt { .. }
        | Op::SveHistseg { .. }
        | Op::SveIncDecScalar { .. }
        | Op::SveIncDecVector { .. }
        | Op::SveIncp { .. }
        | Op::SveIndex { .. }
        | Op::SveMatch { .. }
        | Op::SveMovPred { .. }
        | Op::SveMovprfx { .. }
        | Op::SveMovprfxMerge { .. }
        | Op::SveMovprfxPred { .. }
        | Op::SvePPermute { .. }
        | Op::SvePermute { .. }
        | Op::SvePfalse { .. }
        | Op::SvePfirst { .. }
        | Op::SvePnext { .. }
        | Op::SvePredLogic { .. }
        | Op::SvePredSel { .. }
        | Op::SvePredicate { .. }
        | Op::SvePtest { .. }
        | Op::SvePtrue { .. }
        | Op::SveRdffr { .. }
        | Op::SveRdffrPred { .. }
        | Op::SveReduce { .. }
        | Op::SveRev { .. }
        | Op::SveRevElem { .. }
        | Op::SveSel { .. }
        | Op::SveSetffr
        | Op::SveSplice { .. }
        | Op::SveTbl { .. }
        | Op::SveTbx { .. }
        | Op::SveWhile { .. }
        | Op::SveWhilePtr { .. }
        | Op::SveWrffr { .. }
        | Op::SveDupQ { .. }
        | Op::SveExtQ { .. }
        | Op::SveQuadPermute { .. }
        | Op::SveQuadReduce { .. }
        | Op::SveFpQuadReduce { .. }
        | Op::SveFpIndexed { .. }
        | Op::SveCmpU { .. }
        | Op::SveCmpUImm { .. }
        | Op::SveCmpWide { .. }
        | Op::SveLast { .. }
        | Op::SveCpyScalar { .. }
        | Op::SveUnpack { .. }
        | Op::SveSatArith { .. }
        | Op::SveSatImm { .. }
        | Op::SvePredRev { .. }
        | Op::SveShiftWide { .. }
        | Op::SvePredLogicExt { .. }
        | Op::SveSatIncDec { .. }
        | Op::SveAdr { .. }
        | Op::SveInsr { .. }
        | Op::SvePredPermute { .. }
        | Op::SveBrkFlags { .. }
        | Op::SveRdffrs { .. }
        | Op::SveExt { .. }
        | Op::SveIncDecP { .. } => Some(HelperKind::Pure),
        // Advanced SIMD. The structure loads/stores (LD1..LD4, ST1..ST4 and the replicate and
        // single-lane forms) need the memory object; everything else is register-only and
        // leaves NZCV alone. The scalar floating-point data-processing class is excluded:
        // rox-a64 leaves some of its compares and conditional selects (the binary16 FCMP,
        // FCCMP and FCSEL forms) as raw `Simd` words, and those read or write NZCV, which this
        // template does not model.
        Op::Simd { word } if simd_structure_memory(*word) => Some(HelperKind::Memory),
        Op::Simd { word } if !scalar_fp_word(*word) => Some(HelperKind::Pure),
        // Scalar floating point that neither reads nor writes NZCV (FCMP/FCCMP and FCSEL keep
        // the whole-block refusal). All are register-only.
        Op::FpUnary { .. }
        | Op::FpBinary { .. }
        | Op::FpTernary { .. }
        | Op::FpToInt { .. }
        | Op::IntToFp { .. }
        | Op::FpConvert { .. }
        | Op::FpMov { .. }
        | Op::FpMovGpr { .. }
        | Op::FpMovImm { .. } => Some(HelperKind::Pure),
        _ => None,
    }
}

/// Whether an Advanced SIMD word is a load/store structure instruction (multiple structures,
/// single structure and replicate, with or without post-index): bits 29..25 are `00110`.
pub(crate) const fn simd_structure_memory(word: u32) -> bool {
    word & 0x3E00_0000 == 0x0C00_0000
}

/// Whether a word is in the scalar floating-point data-processing class
/// (`M 0 S 11110 type 1 ...`), which contains the NZCV-reading/writing FCMP/FCCMP/FCSEL.
pub(crate) const fn scalar_fp_word(word: u32) -> bool {
    word & 0x5F20_0000 == 0x1E20_0000
}

/// Whether `word` is a system instruction in one of the encoding spaces `rox-a64` reports as
/// unallocated but the machine executes as a system operation.
///
/// The decoder models a small part of the system space (`MRS`/`MSR`, the barriers, `WFI`/`WFE`,
/// `DC ZVA` and `IC IVAU`); `TLBI` and the remaining cache/AT maintenance forms come back as
/// [Op::Unallocated]. They are still single, well-defined system instructions, so the translator
/// recognises their encoding spaces directly and routes them to the caller's [SysRegThunk]
/// exactly like the decoded ones. The predicates mirror the system executor's own word tests
/// (`is_tlbi_space` and `is_cache_maintenance_noop` in `rox-system`), which is what keeps the
/// translated and interpreted instruction streams identical.
fn is_system_word(word: u32) -> bool {
    // `TLBI`: `SYS #0, C8, C<CRm>, #<op2>` carries no `Xt`.
    word & 0xFFF8_F000 == 0xD508_8000
        // `DC`/`IC`/`AT` with an `Xt` operand (`SYS #0, C7, C<CRm>, ...` and the
        // `C7` cache forms).
        || word & 0xFFFF_F000 == 0xD50B_7000
        || word & 0xFFFF_F000 == 0xD508_7000
        // `MSR DAIFSet/DAIFClr, #imm4`: a PSTATE write the decoder reports as unallocated
        // because it is not an MRS/MSR register encoding.
        || is_daif_immediate(word)
        // `PRFM`: an encoding-space hint with no architectural effect. It still has to retire,
        // and the translator keeps it inside the block rather than spending a dispatcher turn.
        || is_prefetch_noop(word)
}

/// Whether `word` is `MSR DAIFSet/DAIFClr, #imm4`.
#[inline]
fn is_daif_immediate(word: u32) -> bool {
    let masked = word & 0xFFFF_F0FF;
    masked == 0xD503_40FF || masked == 0xD503_40DF
}

/// Whether `word` is a `PRFM` prefetch.
///
/// The machine models no data/instruction caches and treats a prefetch as a hint, which is what
/// the architectural definition permits. The encoding space is shared with the load/store
/// immediate/register forms, so the mask selects exactly the `PRFM` opcodes
/// (`opc == 0b11`), matching the system executor's `is_prefetch_noop`.
#[inline]
fn is_prefetch_noop(word: u32) -> bool {
    let op = word & 0xFFC0_0000;
    matches!(op, 0xF980_0000 | 0xF880_0000 | 0xF8A0_0000 | 0xD800_0000)
}

/// Whether a word in [is_system_word] is a pure, in-block no-op.
///
/// These retire without a machine turn: a prefetch has no architectural effect at all, and the
/// `DAIF` forms are the only other members that do have one, so this predicate is the
/// prefetch case alone. Keeping it separate is what stops [needs_machine_turn] from ending a
/// block on every prefetch.
#[inline]
fn is_system_noop_word(word: u32) -> bool {
    is_prefetch_noop(word)
}

/// Whether `op`/`word` is a system instruction the [SysRegThunk] owns.
///
/// This is [classify] plus the encoding-space test above: a decoded system operation takes the
/// normal classification, and an unallocated word whose encoding is `TLBI` or cache maintenance
/// is the same class.
pub(crate) fn classify_system(op: &Op, word: u32) -> Option<HelperKind> {
    if is_exclusive(op, word) {
        return Some(HelperKind::Exclusive);
    }
    match classify(op) {
        None if matches!(op, Op::Unallocated) && is_system_word(word) => Some(HelperKind::System),
        kind => kind,
    }
}

/// Whether `word` is a pair exclusive (`LDXP`/`STXP` and acquire/release forms).
///
/// `rox-a64` decodes the single-register forms but reports the pairs as unallocated, so the
/// translator recognises their encoding space directly, exactly as it does for `TLBI`.
fn is_exclusive_word(word: u32) -> bool {
    let load_word = word & 0xFFFF_8000;
    let store_word = word & 0xFFE0_8000;
    load_word == 0xC87F_0000
        || load_word == 0xC87F_8000
        || load_word == 0x887F_0000
        || load_word == 0x887F_8000
        || store_word == 0xC820_0000
        || store_word == 0xC820_8000
        || store_word == 0x8820_0000
        || store_word == 0x8820_8000
}

/// Whether `op` is a register-only scalar floating-point or Advanced SIMD instruction.
///
/// A system-mode translator ([crate::T1Config::system_mem]) keeps every one of these inside its
/// block: the ones without a native template run through the single-instruction helper (the
/// reference interpreter's step on the block's `CpuState`) instead of ending the block and
/// costing a dispatcher round trip each. The vector loads/stores are `LoadStore` forms and
/// already take the memory helper there.
pub(crate) fn is_fp_simd(op: &Op) -> bool {
    matches!(
        op,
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
            | Op::FpMovImm { .. }
            | Op::Simd { .. }
            | Op::Aes { .. }
    )
}

/// Whether `op`/`word` is a load/store exclusive the [ExclusiveThunk] owns.
pub(crate) fn is_exclusive(op: &Op, word: u32) -> bool {
    matches!(
        op,
        Op::LoadStoreExclusive { .. } | Op::System { op: SysOp::Clrex }
    ) || is_exclusive_word(word)
}

/// Whether the machine must observe the instruction before the next guest instruction runs.
///
/// A system instruction with a machine side effect ends its block so the dispatcher gets a turn
/// after it: an `MSR` can change the translation regime (and unmask an interrupt), an `ISB`
/// asks for that regime to be republished, a `TLBI` or cache-maintenance operation changes the
/// translation/code caches, and `WFI`/`WFE` hands the vCPU back to its scheduler. A chained
/// successor would skip exactly that turn, which is why the translator emits a non-chainable
/// exit after this class.
///
/// `DSB`/`DMB` are no-ops for this functional model and `DC ZVA` is an ordinary (zeroing)
/// store through the caller's memory object, so those stay inside the block.
pub(crate) fn needs_machine_turn(op: &Op, word: u32) -> bool {
    match op {
        Op::System {
            op: SysOp::Msr { .. } | SysOp::Isb | SysOp::Wfi | SysOp::Wfe,
        } => true,
        Op::System {
            op: SysOp::Cache { op, .. },
        } => *op != CacheOp::DcZva,
        Op::Unallocated => is_system_word(word) && !is_system_noop_word(word),
        _ => false,
    }
}

/// Whether `op`/`word` is a system instruction this helper class covers.
pub(crate) fn is_system(op: &Op, word: u32) -> bool {
    classify_system(op, word) == Some(HelperKind::System)
}

/// Whether `reg` is one of the SME system registers this template covers.
///
/// The set is exactly what `rox-interp`'s MRS/MSR path implements on `CpuState` without
/// touching memory: `SVCR` (the PSTATE.SM/PSTATE.ZA image SMSTART/SMSTOP also write),
/// `SMCR_EL1`/`SMCR_EL3` (the streaming vector length, EZT0 and FA64 controls), `ZCR_EL1`
/// (the non-streaming length `vl_bits()` falls back to), and the two read-only ID images
/// (`ID_AA64SMFR0_EL1`, `ID_AA64PFR1_EL1`). `SMCR_EL2` is deliberately absent: rox models
/// no EL2 and the interpreter does not implement it, so it keeps the whole-block refusal.
pub(crate) fn sme_system_register(reg: SysReg) -> bool {
    matches!(
        reg,
        SysReg::SVCR
            | SysReg::SMCR_EL1
            | SysReg::SMCR_EL3
            | SysReg::ZCR_EL1
            | SysReg::ID_AA64SMFR0_EL1
            | SysReg::ID_AA64PFR1_EL1
    )
}

/// Whether `reg` is a user-mode register the interpreter implements purely on `CpuState`
/// (see `rox-interp`'s `ext` module).
pub(crate) fn user_system_register(reg: SysReg) -> bool {
    matches!(
        reg,
        SysReg::TPIDR2_EL0 | SysReg::SSBS | SysReg::DIT | SysReg::RNDR | SysReg::RNDRRS
    ) || (reg.is_el0_id_space() && !matches!(reg, SysReg::MIDR_EL1 | SysReg::MPIDR_EL1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rox_a64::SveSize;

    /// Every SME op the decoder can produce is helper-liftable, in the right class.
    #[test]
    fn every_sme_op_is_classified() {
        let pure = [
            Op::SmeSvcr {
                sm: true,
                za: true,
                start: true,
            },
            Op::SmeZero { mask: 0x03 },
            Op::SmeMova {
                size: SveSize::B,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                zr: 0,
                to_vec: false,
            },
            Op::SmeMovaQ {
                tile: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                zr: 0,
                to_vec: true,
            },
            Op::SmeAddVec {
                va: false,
                size: SveSize::S,
                zad: 0,
                zn: 0,
                pn: 0,
                pm: 1,
            },
            Op::SmeOuterInt {
                size: SveSize::B,
                zad: 0,
                zn: 1,
                zm: 2,
                pn: 0,
                pm: 1,
                unsigned_n: false,
                unsigned_m: false,
                sub: false,
            },
            Op::SmeOuterFp {
                size: SveSize::S,
                zad: 0,
                zn: 0,
                zm: 1,
                pn: 0,
                pm: 1,
                sub: false,
            },
            Op::SmeOuterBf {
                zad: 0,
                zn: 0,
                zm: 1,
                pn: 0,
                pm: 1,
                sub: false,
            },
            Op::Sme2Sel {
                pn: 8,
                size: SveSize::H,
                nreg: 2,
                zd: 0,
                zn: 2,
                zm: 4,
            },
            Op::Sme2Permute {
                op: rox_a64::Sme2PermuteOp::Zip,
                size: SveSize::S,
                quad: false,
                nreg: 4,
                zd: 0,
                zn: 4,
                zm: 0,
            },
            Op::Sme2Rshr {
                op: rox_a64::Sme2RshrOp::Sq,
                size: SveSize::H,
                src: SveSize::S,
                nsrc: 2,
                interleaved: false,
                shift: 3,
                zd: 0,
                zn: 2,
            },
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: false,
                quad: false,
                size: SveSize::H,
                nreg: 4,
                tile: 2,
                off: 4,
                ws: 13,
                vertical: true,
                zr: 20,
            },
            Op::Sme2Dot {
                op: rox_a64::Sme2DotOp::SU,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 2,
                zm: 3,
            },
        ];
        for op in pure {
            assert_eq!(classify(&op), Some(HelperKind::Pure), "{op:?}");
        }
        let memory = [
            Op::SmeLdSt1 {
                size: SveSize::B,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                rn: 0,
                rm: 0,
                store: false,
            },
            Op::SmeLdStQ {
                tile: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                rn: 0,
                rm: 0,
                store: false,
            },
            Op::SmeZaMem {
                store: false,
                rv: 12,
                rn: 0,
                imm: 0,
            },
        ];
        for op in memory {
            assert_eq!(classify(&op), Some(HelperKind::Memory), "{op:?}");
        }
    }

    /// The SME system registers the interpreter implements are covered; the rest are not.
    #[test]
    fn sme_system_registers_are_classified() {
        for reg in [
            SysReg::SVCR,
            SysReg::SMCR_EL1,
            SysReg::SMCR_EL3,
            SysReg::ZCR_EL1,
            SysReg::ID_AA64SMFR0_EL1,
            SysReg::ID_AA64PFR1_EL1,
        ] {
            assert!(sme_system_register(reg), "{reg:?}");
            let op = Op::System {
                op: SysOp::Mrs { rt: 0, reg },
            };
            assert_eq!(classify(&op), Some(HelperKind::Pure), "{op:?}");
            let op = Op::System {
                op: SysOp::Msr { rt: 0, reg },
            };
            assert_eq!(classify(&op), Some(HelperKind::Pure), "{op:?}");
        }
        for reg in [
            SysReg::NZCV,
            SysReg::FPCR,
            SysReg::FPSR,
            SysReg::TPIDR_EL0,
            SysReg::SCTLR_EL1,
            SysReg::SMCR_EL2,
        ] {
            assert!(!sme_system_register(reg), "{reg:?}");
            // Not an SME register: the access belongs to the caller's machine model, so the
            // helper defers it to the system-register thunk instead of the interpreter step.
            let op = Op::System {
                op: SysOp::Msr { rt: 0, reg },
            };
            assert_eq!(classify(&op), Some(HelperKind::System), "{op:?}");
            let op = Op::System {
                op: SysOp::Mrs { rt: 0, reg },
            };
            assert_eq!(classify(&op), Some(HelperKind::System), "{op:?}");
        }
    }
}
