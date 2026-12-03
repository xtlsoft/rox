//! The T1 host ABI: where guest state lives and which host registers a block may use.
//!
//! Generated code addresses guest state as `[RDI + disp]` where `RDI` is the `*mut CpuState`
//! argument. The offsets below are computed with [`core::mem::offset_of!`], so they follow the
//! [`rox_state::CpuState`] definition instead of duplicating it.
//!
//! Guest `SP` is a normal field, never host `RSP`: a block can therefore be called with an
//! ordinary host `call`, and BL/RET do not have to touch the host stack.

use rox_asm::Reg;
use rox_state::CpuState;

/// Byte offset of `CpuState::x[0]`. Guest `Xn` lives at `X_OFF + 8 * n`.
pub const X_OFF: i32 = core::mem::offset_of!(CpuState, x) as i32;

/// Distance in bytes between two consecutive guest GPRs.
pub const X_STRIDE: i32 = 8;

/// Byte offset of guest `SP` (`CpuState::sp`).
pub const SP_OFF: i32 = core::mem::offset_of!(CpuState, sp) as i32;

/// Byte offset of the guest program counter (`CpuState::pc`).
pub const PC_OFF: i32 = core::mem::offset_of!(CpuState, pc) as i32;

/// Byte offset of the NZCV word (`CpuState::nzcv`).
///
/// While generated code runs, the word holds the flags in the *host form* described at
/// [`nzcv_to_host`], not the architectural `N Z C V` bits 31..28: every T1 entry point converts
/// on the way in and back on the way out, and a helper call converts around the Rust callee.
pub const NZCV_OFF: i32 = core::mem::offset_of!(CpuState, nzcv) as i32;

/// The NZCV word in the form generated code keeps it: what `lahf; seto al` leaves in AX.
///
/// Bit 15 is N (SF), bit 14 is Z (ZF), bit 8 is `!C` (CF in the canonical subtract polarity)
/// and bit 0 is V (OF); bit 9 is the always-one EFLAGS bit, and every other bit is zero. A
/// block packs its flags with `lahf; seto al; mov [nzcv], ax` and unpacks them with
/// `movzx eax, word [nzcv]; add al, 0x7f; sahf`, instead of scattering them to and from
/// bits 31..28 on every block boundary.
pub const fn nzcv_to_host(nzcv: u32) -> u32 {
    let nibble = nzcv >> 28;
    ((nibble.wrapping_mul(HOST_SPREAD) & HOST_BITS) ^ HOST_CARRY) | 0x200
}

/// The architectural NZCV word for a host-form word (see [`nzcv_to_host`]).
pub const fn nzcv_from_host(host: u32) -> u32 {
    ((host ^ HOST_CARRY) & HOST_BITS).wrapping_mul(HOST_GATHER) & 0xF000_0000
}

/// The four flag positions of the host form: V (0), `!C` (8), Z (14) and N (15).
pub(crate) const HOST_BITS: u32 = 0xC101;

/// The host-form carry bit, stored inverted.
pub(crate) const HOST_CARRY: u32 = 0x100;

/// Spreads the `N Z C V` nibble (bits 3..0) to bits 15, 14, 8 and 0 (with copies elsewhere
/// that [`HOST_BITS`] masks off): shifts of 0, 7 and 12 put bit 0 at 0, bit 1 at 8, bit 2 at
/// 14 and bit 3 at 15, and no two partial products overlap, so the product has no carries.
pub(crate) const HOST_SPREAD: u32 = 0x1081;

/// Gathers bits 0, 8, 14 and 15 to 28, 29, 30 and 31: shifts of 28, 21 and 16, whose partial
/// products below bit 32 are pairwise distinct, so the product has no carries either.
pub(crate) const HOST_GATHER: u32 = 0x1021_0000;

/// Offset of `tpidr_el0` (the EL0 thread pointer).
pub const TPIDR_OFF: i32 = core::mem::offset_of!(CpuState, tpidr_el0) as i32;

/// Register number 31: XZR in register contexts, SP in base/SP contexts.
pub const XZR: u8 = 31;

/// Register number 30: the architectural link register.
pub const LR: u8 = 30;

/// The host register holding `*mut CpuState` for the whole block.
pub const STATE: Reg = Reg::RDI;

/// Scratch register 0 (`rax`). Also holds the exit code on return.
pub const SC0: Reg = Reg::RAX;

/// Scratch register 1 (`rcx`): shifts, temporaries, writeback values.
pub const SC1: Reg = Reg::RCX;

/// Scratch register 2 (`rdx`): the second value of a pair access, addresses.
pub const SC2: Reg = Reg::RDX;

/// Scratch host register holding the hashed dispatch index and then the table base (`rcx`).
///
/// Flag materialisation runs before the probe and may clobber it; nothing live crosses that
/// point, so the probe can borrow SC1 (and SC0 for the table base). That keeps `r8`..`r10`
/// available as guest homes.
pub const DISPATCH_INDEX: Reg = Reg::RCX;

/// Scratch register that holds a pre/post-index writeback address across the access (`r11`).
///
/// R11 is otherwise only used by an indirect exit, after the body has finished, so a load or
/// store can borrow it to compute the new base before the access and apply it afterwards.
pub const WRITEBACK: Reg = Reg::R11;

/// Host register holding an indirect exit's guest target across the probe (`r11`).
///
/// `prepare_exit_flags` reads and writes `rax`, `rcx` and `rdx`; the target must survive that,
/// so the templates copy it here before the NZCV pack and probe with it afterwards.
pub const DISPATCH_TARGET: Reg = Reg::R11;

/// Every host register a block may use as scratch, in allocation order.
///
/// `RSP` (host stack) and `RDI` (state pointer) are always excluded; `RSI` is a guest home
/// (the invocation frame is reached through `CpuState::jit_frame`, see [`crate::call`]).
/// Under the default map the static homes are `rbx`, `rbp`, `r12`..`r15`, `r8`, `r9` and `rsi`,
/// so only `rax`/`rcx`/`rdx`/`r10`/`r11` remain scratch; this list is the upper bound for a
/// map that leaves `r8`..`r10` free. `R11` is reserved for an indirect target across flag
/// materialisation and `R10` parks the `lahf` save.
pub const HOST_SCRATCH: [Reg; 7] = [
    Reg::RAX,
    Reg::RCX,
    Reg::RDX,
    Reg::R8,
    Reg::R9,
    Reg::R10,
    Reg::R11,
];
