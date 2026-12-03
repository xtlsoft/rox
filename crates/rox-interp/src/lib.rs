//! T0: the reference interpreter, generated from rox-sem.
//!
//! An oracle and fallback, not a performance tier: single-stepping, rare instructions,
//! differential testing of T1/T2.
//!
//! # Contract
//!
//! - execute() runs exactly one decoded instruction and leaves state.pc at the *next*
//!   instruction. Sequential instructions advance pc by 4; branches write their target.
//! - On a Trap, the guest architectural state visible to the trap handler is the state at the
//!   faulting instruction: pc still names that instruction and no guest-visible writeback has
//!   happened. Multi-register loads and pair stores must therefore be atomic with respect to
//!   traps (stage values in temporaries first).
//! - SVC leaves pc on the SVC instruction and returns Trap::Syscall with the syscall number.
//!   The syscall layer advances pc after emulating the call.
//! - Unimplemented instructions return Trap::Unimplemented; they never panic.

#![no_std]

mod ext;
mod fp8;
mod fpmr;
#[cfg(test)]
mod simd_audit;
mod simd_fp;
mod simd_int;
#[cfg(test)]
mod simd_int_tests;
mod sme;
mod strict;
mod sve;
mod sve_gap;

pub use strict::{set_strict_exclusive, strict_exclusive};

use core::cmp::Ordering;
use core::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use rox_a64::{
    AesOp, Atomic128Op, AtomicOp, CondSelectOp, CountOp, Extend, FpBinaryOp, FpTernaryOp,
    FpToIntOp, FpUnaryOp, Inst, LogicalOp, MemAddr, MoveWideOp, Op, Persona, PmullSize, Reg,
    Sha1Op, Sha256Op, ShiftType, SysOp, SysReg, decode,
};
use rox_mem::{MemError, MemErrorKind, Memory};
use rox_sem as sem;
use rox_softfloat::{F16, F32, F64, Format, FpEnv, FpFlags, IntRound, RoundingMode};
use rox_state::{CpuState, NZCV_N, NZCV_Z, Nzcv, SVCR_MASK};

/// Why execution stopped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Trap {
    /// Guest SVC. pc is the SVC address; the handler must advance pc after emulation.
    Syscall { pc: u64, nr: u64 },
    /// Guest BRK.
    Breakpoint { pc: u64, imm: u16 },
    /// Unallocated/undefined encoding.
    Undefined { pc: u64, word: u32 },
    /// Guest memory fault, with the faulting instruction address.
    MemoryFault { pc: u64, error: MemError },
    /// Instruction is recognised but T0 does not implement it yet.
    Unimplemented { pc: u64, word: u32 },
    /// Guest executed HLT or we reached a deliberate stop.
    Halt,
    /// Guest executed WFI/WFE; the scheduler decides what to do.
    Wait,
}

/// Result of executing one instruction.
pub type ExecResult = Result<(), Trap>;

/// Execute one decoded instruction.
pub fn execute(state: &mut CpuState, mem: &mut impl Memory, inst: &Inst) -> ExecResult {
    match exec(state, mem, inst) {
        Ok(next_pc) => {
            state.pc = next_pc;
            Ok(())
        }
        Err(trap) => {
            // The contract makes the faulting instruction the visible pc. No register or
            // memory writeback has happened because every fallible access is staged first.
            state.pc = inst.addr;
            match trap {
                Trap::MemoryFault { error, .. } => Err(Trap::MemoryFault {
                    pc: inst.addr,
                    error,
                }),
                other => Err(other),
            }
        }
    }
}

#[inline]
pub(crate) fn next_pc(inst: &Inst) -> u64 {
    inst.addr.wrapping_add(4)
}

#[inline]
fn wb(state: &mut CpuState, rd: Reg, value: u64, is_64: bool) {
    if rd != 31 {
        state.set_xr(rd, if is_64 { value } else { value & 0xffff_ffff });
    }
}

#[inline]
fn wb_sp(state: &mut CpuState, rd: Reg, value: u64, is_64: bool) {
    if rd == 31 {
        state.sp = if is_64 { value } else { value & 0xffff_ffff };
    } else {
        wb(state, rd, value, is_64);
    }
}

#[inline]
fn set_flags(state: &mut CpuState, bits: u32) {
    state.set_nzcv(Nzcv(bits));
}

/// Split a 128-bit vector register into the four 32-bit words the SHA instructions address.
///
/// Word 0 is bits 31:0, so a little-endian load of a SHA state array gives the architectural
/// word order the instructions use.
#[inline]
fn sha_words(value: u128) -> [u32; 4] {
    let bytes = value.to_le_bytes();
    [
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
    ]
}

/// Write four 32-bit words back into a vector register, word 0 in bits 31:0.
#[inline]
fn set_sha_words(state: &mut CpuState, rd: Reg, words: [u32; 4]) {
    let mut bytes = [0u8; 16];
    for (i, word) in words.iter().enumerate() {
        bytes[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
    }
    state.set_vr(rd, u128::from_le_bytes(bytes));
}

#[inline]
fn set_add_flags(state: &mut CpuState, r: sem::AddResult, is_64: bool) {
    set_flags(state, sem::nzcv_from(r.value, r.carry, r.overflow, is_64));
}

#[inline]
fn set_logic_flags(state: &mut CpuState, value: u64, is_64: bool) {
    let sign_bit = if is_64 { 63 } else { 31 };
    let n = value & (1u64 << sign_bit) != 0;
    let z = value & sem::width_mask(is_64) == 0;
    let bits = (if n { NZCV_N } else { 0 }) | (if z { NZCV_Z } else { 0 });
    set_flags(state, bits);
}

#[inline]
pub(crate) fn mem_trap(pc: u64, error: MemError) -> Trap {
    Trap::MemoryFault { pc, error }
}

#[inline]
fn read_bytes(mem: &impl Memory, addr: u64, out: &mut [u8]) -> Result<(), Trap> {
    mem.read(addr, out).map_err(|e| mem_trap(addr, e))
}

pub(crate) fn read_value(mem: &impl Memory, addr: u64, size: u8) -> Result<u64, Trap> {
    let result: Result<u64, MemError> = match size {
        1 => mem.read_u8(addr).map(u64::from),
        2 => mem.read_u16(addr).map(u64::from),
        4 => mem.read_u32(addr).map(u64::from),
        8 => mem.read_u64(addr),
        _ => Err(MemError::new(addr, MemErrorKind::BadAddress)),
    };
    result.map_err(|e| mem_trap(addr, e))
}

pub(crate) fn write_value(
    mem: &mut impl Memory,
    addr: u64,
    size: u8,
    value: u64,
) -> Result<(), Trap> {
    match size {
        1 => mem.write_u8(addr, value as u8),
        2 => mem.write_u16(addr, value as u16),
        4 => mem.write_u32(addr, value as u32),
        8 => mem.write_u64(addr, value),
        _ => Err(MemError::new(addr, MemErrorKind::BadAddress)),
    }
    .map_err(|e| mem_trap(addr, e))
}

fn probe(mem: &impl Memory, addr: u64, size: u8) -> Result<(), Trap> {
    let mut buf = [0u8; 16];
    let n = size.min(16) as usize;
    read_bytes(mem, addr, &mut buf[..n])
}

#[inline]
fn align_ok(addr: u64, size: u8) -> bool {
    size.is_power_of_two() && addr & (size as u64 - 1) == 0
}

/// Effective address plus an optional base-register writeback value.
struct Ea {
    addr: u64,
    writeback: Option<(Reg, u64)>,
}

fn effective_address(state: &CpuState, inst: &Inst, mode: &MemAddr, access_size: u8) -> Ea {
    match *mode {
        MemAddr::Offset { rn, imm } => Ea {
            addr: state.xr_sp(rn).wrapping_add_signed(imm),
            writeback: None,
        },
        MemAddr::PreIndex { rn, imm } => {
            let addr = state.xr_sp(rn).wrapping_add_signed(imm);
            Ea {
                addr,
                writeback: Some((rn, addr)),
            }
        }
        MemAddr::PostIndex { rn, imm } => Ea {
            addr: state.xr_sp(rn),
            writeback: Some((rn, state.xr_sp(rn).wrapping_add_signed(imm))),
        },
        MemAddr::Register {
            rn,
            rm,
            extend,
            shift,
        } => {
            let base = state.xr_sp(rn);
            let raw = state.xr(rm);
            let offset = match extend {
                Some(ext) => {
                    // The decoder currently encodes the extend-form shift as 4 whenever S=1
                    // instead of the access scale. Derive it from the access size until that
                    // is fixed in rox-a64; this is also correct for a decoder that emits the
                    // real scale.
                    let amount = if ext.amount != 0 {
                        ext.amount
                    } else if shift != 0 {
                        access_size.trailing_zeros() as u8
                    } else {
                        0
                    };
                    sem::extend_apply(raw, Extend { amount, ..ext }, true)
                }
                None => sem::shift_apply(
                    raw,
                    rox_a64::Shift {
                        kind: ShiftType::Lsl,
                        amount: shift,
                    },
                    true,
                ),
            };
            Ea {
                addr: base.wrapping_add(offset),
                writeback: None,
            }
        }
        MemAddr::Literal { imm } => Ea {
            addr: inst.addr.wrapping_add_signed(imm),
            writeback: None,
        },
    }
}

fn load_extend(raw: u64, size: u8, signed: bool, reg64: bool) -> u64 {
    if size == 8 {
        raw
    } else if signed {
        let extended = sem::sign_extend(raw, size as u32 * 8);
        if reg64 {
            extended
        } else {
            extended & 0xffff_ffff
        }
    } else {
        raw & sem::ones(size as u32 * 8)
    }
}

/// RCsc on a TSO host, load side (docs/design/PARALLEL-THREADS.md section 25): translated
/// code under the lazy release barrier leaves a store-release as a plain `mov` and marks
/// `CpuState::rel_pending`; the next load-acquire of the thread must drain the store buffer
/// first. T0 honours the mark so that a store-release in translated code followed by a
/// load-acquire here stays ordered.
#[inline]
fn order_before(state: &mut CpuState, mem: &impl Memory, inst: &Inst) {
    if state.rel_pending
        && matches!(
            inst.mem_order(),
            rox_a64::MemOrder::Acquire | rox_a64::MemOrder::LoAcquire
        )
    {
        mem.barrier();
        state.rel_pending = false;
    }
}

/// RCsc on a TSO host, store side: a store-release executed by T0 is followed by a full
/// barrier at once (T0 is the slow path; no mark is needed), so a later load-acquire in any
/// tier cannot pass it.
#[inline]
fn order_after(mem: &impl Memory, inst: &Inst) {
    // Every ordered form sits in the load/store encoding group (op0 = x1x0).
    if inst.word & 0x0a00_0000 == 0x0800_0000 && inst.mem_order().is_release() {
        mem.barrier();
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_load_store(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    rt: Reg,
    addr: &MemAddr,
    size: u8,
    signed: bool,
    load: bool,
    reg64: bool,
    vector: bool,
) -> Result<u64, Trap> {
    let ea = effective_address(state, inst, addr, size);
    if vector {
        match size {
            16 if load => {
                let raw = mem.read_u128(ea.addr).map_err(|e| mem_trap(ea.addr, e))?;
                state.set_vr(rt, raw);
            }
            16 => {
                mem.write_u128(ea.addr, state.vr(rt))
                    .map_err(|e| mem_trap(ea.addr, e))?;
            }
            1 | 2 | 4 | 8 if load => {
                let raw = read_value(mem, ea.addr, size)?;
                state.set_vr(rt, raw as u128);
            }
            1 | 2 | 4 | 8 => {
                let value = state.vr(rt) as u64;
                write_value(mem, ea.addr, size, value)?;
            }
            _ => {
                return Err(Trap::Unimplemented {
                    pc: inst.addr,
                    word: inst.word,
                });
            }
        }
    } else if load {
        let raw = read_value(mem, ea.addr, size)?;
        let value = load_extend(raw, size, signed, reg64);
        if rt != 31 {
            state.set_xr(rt, value);
        }
    } else {
        let value = state.xr(rt);
        write_value(mem, ea.addr, size, value)?;
    }
    if let Some((rn, value)) = ea.writeback {
        state.set_xr_sp(rn, value);
    }
    Ok(next_pc(inst))
}

#[allow(clippy::too_many_arguments)]
fn exec_pair(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    rt: Reg,
    rt2: Reg,
    addr: &MemAddr,
    size: u8,
    load: bool,
    signed: bool,
    vector: bool,
) -> Result<u64, Trap> {
    let ea = effective_address(state, inst, addr, size);
    if vector {
        if !matches!(size, 1 | 2 | 4 | 8 | 16) {
            return Err(Trap::Unimplemented {
                pc: inst.addr,
                word: inst.word,
            });
        }
        if load {
            if size == 16 {
                let v1 = mem.read_u128(ea.addr).map_err(|e| mem_trap(ea.addr, e))?;
                let second = ea.addr.wrapping_add(16);
                let v2 = mem.read_u128(second).map_err(|e| mem_trap(second, e))?;
                state.set_vr(rt, v1);
                state.set_vr(rt2, v2);
            } else {
                let v1 = read_value(mem, ea.addr, size)?;
                let v2 = read_value(mem, ea.addr.wrapping_add(size as u64), size)?;
                state.set_vr(rt, v1 as u128);
                state.set_vr(rt2, v2 as u128);
            }
        } else {
            probe(mem, ea.addr, size)?;
            probe(mem, ea.addr.wrapping_add(size as u64), size)?;
            if size == 16 {
                mem.write_u128(ea.addr, state.vr(rt))
                    .map_err(|e| mem_trap(ea.addr, e))?;
                let second = ea.addr.wrapping_add(16);
                mem.write_u128(second, state.vr(rt2))
                    .map_err(|e| mem_trap(second, e))?;
            } else {
                write_value(mem, ea.addr, size, state.vr(rt) as u64)?;
                write_value(
                    mem,
                    ea.addr.wrapping_add(size as u64),
                    size,
                    state.vr(rt2) as u64,
                )?;
            }
        }
    } else {
        if !matches!(size, 4 | 8) {
            return Err(Trap::Unimplemented {
                pc: inst.addr,
                word: inst.word,
            });
        }
        if load {
            let mut v1 = read_value(mem, ea.addr, size)?;
            let mut v2 = read_value(mem, ea.addr.wrapping_add(size as u64), size)?;
            if signed {
                // LDPSW
                v1 = v1 as u32 as i32 as i64 as u64;
                v2 = v2 as u32 as i32 as i64 as u64;
            }
            if rt != 31 {
                state.set_xr(rt, v1);
            }
            if rt2 != 31 {
                state.set_xr(rt2, v2);
            }
        } else {
            probe(mem, ea.addr, size)?;
            probe(mem, ea.addr.wrapping_add(size as u64), size)?;
            write_value(mem, ea.addr, size, state.xr(rt))?;
            write_value(mem, ea.addr.wrapping_add(size as u64), size, state.xr(rt2))?;
        }
    }
    if let Some((rn, value)) = ea.writeback {
        state.set_xr_sp(rn, value);
    }
    Ok(next_pc(inst))
}

/// The 16-byte value an exclusive pair or CASP covers, as one little-endian `u128`.
fn pair_u128(lo: u64, hi: u64) -> u128 {
    u128::from(lo) | (u128::from(hi) << 64)
}

/// Load/store exclusive (LDXR/LDAXR/LDXP/LDAXP, STXR/STLXR/STXP/STLXP).
///
/// The monitor records the address, total size and the loaded bytes themselves: a value of up
/// to 8 bytes (including a 32-bit pair, as its combined 8-byte image) in `exclusive_value`, and
/// a 16-byte pair as `exclusive_value` (first register) plus `exclusive_value_hi` (second).
/// The store succeeds when the monitor matches and memory still holds the recorded bytes,
/// which it checks and performs as one atomic compare-and-exchange through
/// [`Memory::compare_exchange`], so the same protocol is atomic against translated code on
/// other host threads (T1 uses `lock cmpxchg`/`cmpxchg16b` on the same record). This accepts
/// an A-B-A change, a practical non-strict approximation (docs/design/PARALLEL-THREADS.md
/// section 4.1). A store whose monitor check fails does not access memory.
#[allow(clippy::too_many_arguments)]
fn exec_exclusive(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    rt: Reg,
    rt2: Reg,
    rs: Reg,
    rn: Reg,
    size: u8,
    load: bool,
    pair: bool,
    _acquire: bool,
    _release: bool,
    vector: bool,
) -> Result<u64, Trap> {
    let addr = state.xr_sp(rn);
    let total = if pair {
        size.saturating_mul(2)
    } else if vector {
        16
    } else {
        size
    };
    if !matches!(total, 1 | 2 | 4 | 8 | 16) || !align_ok(addr, total) {
        return Err(Trap::MemoryFault {
            pc: inst.addr,
            error: MemError::new(addr, MemErrorKind::Unaligned),
        });
    }
    if load {
        let generation = strict::sample(addr);
        let (lo, hi) = if total == 16 {
            if vector && !pair {
                let value = mem.read_u128(addr).map_err(|e| mem_trap(addr, e))?;
                state.set_vr(rt, value);
                (value as u64, (value >> 64) as u64)
            } else {
                let v1 = read_value(mem, addr, size)?;
                let v2 = read_value(mem, addr.wrapping_add(size as u64), size)?;
                if vector {
                    state.set_vr(rt, v1 as u128);
                    state.set_vr(rt2, v2 as u128);
                } else {
                    if rt != 31 {
                        state.set_xr(rt, v1);
                    }
                    if rt2 != 31 {
                        state.set_xr(rt2, v2);
                    }
                }
                (v1, v2)
            }
        } else {
            // One access covers the whole value, a 32-bit pair included.
            let value = read_value(mem, addr, total)?;
            if pair {
                let half = u64::from(u32::MAX);
                if vector {
                    state.set_vr(rt, (value & half) as u128);
                    state.set_vr(rt2, (value >> 32) as u128);
                } else {
                    if rt != 31 {
                        state.set_xr(rt, value & half);
                    }
                    if rt2 != 31 {
                        state.set_xr(rt2, value >> 32);
                    }
                }
            } else if vector {
                state.set_vr(rt, value as u128);
            } else if rt != 31 {
                state.set_xr(rt, value);
            }
            (value, 0)
        };
        state.exclusive_addr = addr;
        state.exclusive_value = lo;
        state.exclusive_value_hi = hi;
        state.exclusive_size = total;
        state.exclusive_gen = generation;
        state.exclusive_valid = true;
    } else {
        let mut success =
            state.exclusive_valid && state.exclusive_addr == addr && state.exclusive_size == total;
        // Strict exclusives: any atomic or exclusive store to the granule since the
        // load-exclusive fails this store, whatever value memory holds now.
        let mut guard = strict::lock(addr, false);
        if let Some(guard) = &guard
            && guard.generation() != state.exclusive_gen
        {
            success = false;
        }
        if success {
            let reg = |state: &CpuState, r: Reg| {
                if vector {
                    state.vr(r) as u64
                } else {
                    state.xr(r)
                }
            };
            if total == 16 {
                let new = if vector && !pair {
                    state.vr(rt)
                } else {
                    pair_u128(reg(state, rt), reg(state, rt2))
                };
                let expected = pair_u128(state.exclusive_value, state.exclusive_value_hi);
                let old = mem
                    .compare_exchange_u128(addr, expected, new)
                    .map_err(|e| mem_trap(addr, e))?;
                success = old == expected;
            } else {
                let new = if pair {
                    (reg(state, rt) & u64::from(u32::MAX)) | (reg(state, rt2) << 32)
                } else {
                    reg(state, rt)
                };
                let old = mem
                    .compare_exchange(addr, total as usize, state.exclusive_value, new)
                    .map_err(|e| mem_trap(addr, e))?;
                success = old == state.exclusive_value;
            }
        }
        if let Some(guard) = guard.as_mut() {
            guard.wrote = success;
        }
        drop(guard);
        state.exclusive_valid = false;
        if rs != 31 {
            state.set_wr(rs, if success { 0 } else { 1 });
        }
    }
    Ok(next_pc(inst))
}

fn atomic_operand_width(size: u8) -> (bool, u64) {
    (size == 8, sem::ones(size as u32 * 8))
}

/// The new memory value of an LSE read-modify-write (not CAS/CASP) from the old one.
fn atomic_rmw_value(op: AtomicOp, size: u8, old: u64, operand: u64) -> u64 {
    let (is_64, mask) = atomic_operand_width(size);
    let bits = size as u32 * 8;
    match op {
        AtomicOp::Add => old.wrapping_add(operand) & mask,
        AtomicOp::Clr => old & !operand & mask,
        AtomicOp::Set => old | operand,
        AtomicOp::Eor => old ^ operand,
        AtomicOp::Swp => operand,
        AtomicOp::SMax => {
            let a = sem::sign_extend(old, bits) as i64;
            let b = sem::sign_extend(operand, bits) as i64;
            (a.max(b) as u64) & mask
        }
        AtomicOp::SMin => {
            let a = sem::sign_extend(old, bits) as i64;
            let b = sem::sign_extend(operand, bits) as i64;
            (a.min(b) as u64) & mask
        }
        AtomicOp::UMax => sem::umax(old, operand, is_64) & mask,
        AtomicOp::UMin => sem::umin(old, operand, is_64) & mask,
        AtomicOp::Cas | AtomicOp::Casp => old,
    }
}

/// LSE atomics: CAS/CASP and the LD<op>/ST<op>/SWP read-modify-writes.
///
/// Every form goes through [`Memory::compare_exchange`] (a read-modify-write is a
/// compare-and-exchange retry loop), so it is atomic against other host threads whenever the
/// memory provides host atomics. CAS writes the old value to Ws and leaves Wt alone; the
/// others write it to Wt.
#[allow(clippy::too_many_arguments)]
fn exec_atomic(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    rs: Reg,
    rt: Reg,
    rn: Reg,
    size: u8,
    op: AtomicOp,
    _acquire: bool,
    _release: bool,
) -> Result<u64, Trap> {
    let addr = state.xr_sp(rn);
    let pair = op == AtomicOp::Casp;
    let total = if pair { size.saturating_mul(2) } else { size };
    if !matches!(total, 1 | 2 | 4 | 8 | 16) || !align_ok(addr, total) {
        return Err(Trap::MemoryFault {
            pc: inst.addr,
            error: MemError::new(addr, MemErrorKind::Unaligned),
        });
    }
    let (_, mask) = atomic_operand_width(size);
    let fault = |e| mem_trap(addr, e);
    // Strict exclusives: the access moves the granule's generation (a failed CAS too, which
    // only costs a racing store-exclusive a retry).
    let _strict = strict::lock(addr, true);

    if pair {
        let rs2 = (rs + 1) & 31;
        let rt2 = (rt + 1) & 31;
        let (old1, old2) = if size == 8 {
            let expected = pair_u128(state.xr(rs), state.xr(rs2));
            let new = pair_u128(state.xr(rt), state.xr(rt2));
            let old = mem
                .compare_exchange_u128(addr, expected, new)
                .map_err(fault)?;
            (old as u64, (old >> 64) as u64)
        } else {
            let expected = (state.xr(rs) & mask) | ((state.xr(rs2) & mask) << 32);
            let new = (state.xr(rt) & mask) | ((state.xr(rt2) & mask) << 32);
            let old = mem
                .compare_exchange(addr, 8, expected, new)
                .map_err(fault)?;
            (old & mask, old >> 32)
        };
        if rs != 31 {
            state.set_xr(rs, old1);
        }
        if rs2 != 31 {
            state.set_xr(rs2, old2);
        }
        return Ok(next_pc(inst));
    }

    let operand = state.xr(rs) & mask;
    if op == AtomicOp::Cas {
        let old = mem
            .compare_exchange(addr, size as usize, operand, state.xr(rt) & mask)
            .map_err(fault)?;
        if rs != 31 {
            state.set_xr(rs, old);
        }
        return Ok(next_pc(inst));
    }
    let mut old = read_value(mem, addr, size)? & mask;
    loop {
        let new_value = atomic_rmw_value(op, size, old, operand);
        let seen = mem
            .compare_exchange(addr, size as usize, old, new_value)
            .map_err(fault)?;
        if seen == old {
            break;
        }
        old = seen;
    }
    if rt != 31 {
        state.set_xr(rt, old);
    }
    Ok(next_pc(inst))
}

/// FEAT_LSE128 128-bit atomic read-modify-write (SWPP/LDCLRP/LDSETP).
///
/// The memory operand is a naturally aligned 16-byte pair; the architectural pair is
/// `{Rt2:Rt}` on both sides of the read-modify-write. It is a 16-byte compare-and-exchange
/// loop, so a fault leaves memory unchanged.
#[allow(clippy::too_many_arguments)]
fn exec_atomic128(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    rt: Reg,
    rt2: Reg,
    rn: Reg,
    op: Atomic128Op,
    _acquire: bool,
    _release: bool,
) -> Result<u64, Trap> {
    let addr = state.xr_sp(rn);
    if !align_ok(addr, 16) {
        return Err(Trap::MemoryFault {
            pc: inst.addr,
            error: MemError::new(addr, MemErrorKind::Unaligned),
        });
    }
    let operand_lo = state.xr(rt);
    let operand_hi = state.xr(rt2);
    let _strict = strict::lock(addr, true);
    let mut old = pair_u128(
        read_value(mem, addr, 8)?,
        read_value(mem, addr.wrapping_add(8), 8)?,
    );
    loop {
        let (old_lo, old_hi) = (old as u64, (old >> 64) as u64);
        let (new_lo, new_hi) = match op {
            Atomic128Op::Clr => (old_lo & !operand_lo, old_hi & !operand_hi),
            Atomic128Op::Set => (old_lo | operand_lo, old_hi | operand_hi),
            Atomic128Op::Swp => (operand_lo, operand_hi),
        };
        let seen = mem
            .compare_exchange_u128(addr, old, pair_u128(new_lo, new_hi))
            .map_err(|e| mem_trap(addr, e))?;
        if seen == old {
            break;
        }
        old = seen;
    }
    state.set_xr(rt, old as u64);
    state.set_xr(rt2, (old >> 64) as u64);
    Ok(next_pc(inst))
}

/// Whether a `DMB`/`DSB` domain orders a store before a later load: the only ordering x86's
/// TSO does not already provide. The load-only and store-only forms need no host fence.
pub fn barrier_is_full(domain: rox_a64::BarrierDomain) -> bool {
    use rox_a64::BarrierDomain as D;
    matches!(domain, D::Osh | D::Nsh | D::Ish | D::Syt)
}

const MIDR: u64 = 0x410f_d0c0;
const CTR_EL0: u64 = 0x8444_c004;
const DCZID_EL0: u64 = 0x4;
const CNTFRQ: u64 = 1_000_000_000;
static COUNTER: AtomicU64 = AtomicU64::new(0);

fn exec_system(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    sop: SysOp,
) -> Result<u64, Trap> {
    match sop {
        SysOp::Nop | SysOp::Hint(_) | SysOp::Yield | SysOp::Sev | SysOp::Sevl => Ok(next_pc(inst)),
        SysOp::Wfe | SysOp::Wfi => Err(Trap::Wait),
        SysOp::Dmb(domain) | SysOp::Dsb(domain) => {
            if barrier_is_full(domain) {
                mem.barrier();
            }
            Ok(next_pc(inst))
        }
        SysOp::Isb => Ok(next_pc(inst)),
        SysOp::Clrex => {
            state.exclusive_valid = false;
            Ok(next_pc(inst))
        }
        SysOp::Mrs { rt, reg } => {
            let value = if reg == SysReg::NZCV {
                state.nzcv as u64
            } else if reg == SysReg::FPCR {
                state.fpcr as u64
            } else if reg == SysReg::FPSR {
                state.fpsr as u64
            } else if reg == SysReg::FPMR {
                fpmr::read(state).bits
            } else if reg == SysReg::TPIDR_EL0 || reg == SysReg::TPIDRRO_EL0 {
                state.tpidr_el0
            } else if reg == SysReg::CNTVCT_EL0 || reg == SysReg::CNTPCT_EL0 {
                COUNTER.fetch_add(1000, AtomicOrdering::Relaxed)
            } else if reg == SysReg::CNTFRQ_EL0 {
                CNTFRQ
            } else if reg == SysReg::MIDR_EL1 {
                MIDR
            } else if reg == SysReg::MPIDR_EL1 {
                0x8000_0000
            } else if reg == SysReg::CTR_EL0 {
                CTR_EL0
            } else if reg == SysReg::DCZID_EL0 {
                DCZID_EL0
            } else if reg == SysReg::CURRENT_EL || reg == SysReg::SPSEL {
                0
            } else if reg == SysReg::ZCR_EL1 {
                state.zcr_el1()
            } else if reg == SysReg::SMCR_EL1 {
                state.smcr_el1()
            } else if reg == SysReg::SMCR_EL3 {
                state.smcr_el3()
            } else if reg == SysReg::SVCR {
                state.svcr()
            } else if reg == SysReg::ID_AA64SMFR0_EL1 {
                state.id_aa64smfr0_el1
            } else if reg == SysReg::ID_AA64PFR1_EL1 {
                state.id_aa64pfr1_el1
            } else {
                return Err(Trap::Unimplemented {
                    pc: inst.addr,
                    word: inst.word,
                });
            };
            if rt != 31 {
                state.set_xr(rt, value);
            }
            Ok(next_pc(inst))
        }
        SysOp::Msr { rt, reg } => {
            let value = state.xr(rt);
            if reg == SysReg::NZCV {
                state.nzcv = (value as u32) & 0xf000_0000;
            } else if reg == SysReg::FPCR {
                state.fpcr = value as u32 & rox_state::FPCR_WRITABLE;
            } else if reg == SysReg::FPSR {
                state.fpsr = value as u32;
            } else if reg == SysReg::FPMR {
                fpmr::write(state, value);
            } else if reg == SysReg::TPIDR_EL0 {
                state.tpidr_el0 = value;
            } else if reg == SysReg::ZCR_EL1 {
                let _ = state.set_zcr_el1(value);
            } else if reg == SysReg::SMCR_EL1 {
                state.set_smcr_el1(value);
            } else if reg == SysReg::SMCR_EL3 {
                state.set_smcr_el3(value);
            } else if reg == SysReg::SVCR {
                state.write_svcr(value, u64::from(SVCR_MASK));
            } else if reg == SysReg::ID_AA64SMFR0_EL1 || reg == SysReg::ID_AA64PFR1_EL1 {
                // ID registers are read-only; writes are ignored rather than trapped so a
                // guest probe (for example a feature-discovery routine) cannot fault the run.
            } else {
                return Err(Trap::Unimplemented {
                    pc: inst.addr,
                    word: inst.word,
                });
            }
            Ok(next_pc(inst))
        }
        SysOp::Svc(_) | SysOp::Hvc(_) | SysOp::Smc(_) => {
            if let SysOp::Svc(_) = sop {
                Err(Trap::Syscall {
                    pc: inst.addr,
                    nr: state.xr(8),
                })
            } else {
                Err(Trap::Unimplemented {
                    pc: inst.addr,
                    word: inst.word,
                })
            }
        }
        SysOp::Brk(imm) => Err(Trap::Breakpoint { pc: inst.addr, imm }),
        SysOp::Hlt(_) => Err(Trap::Halt),
        SysOp::Cache { rt, op } => {
            if op == rox_a64::CacheOp::DcZva {
                // The block holding Xt: DCZID_EL0 reports 2^4 words = 64 bytes, and the
                // architecture zeroes the aligned block whatever the low address bits are.
                let addr = state.xr(rt) & !63;
                // Preflight the whole block so a fault cannot leave a half-zeroed line.
                let mut buf = [0u8; 64];
                mem.read(addr, &mut buf).map_err(|e| mem_trap(addr, e))?;
                for i in 0..4 {
                    mem.write_u128(addr.wrapping_add(i * 16), 0)
                        .map_err(|e| mem_trap(addr, e))?;
                }
            }
            Ok(next_pc(inst))
        }
    }
}

// ---------------------------------------------------------------- scalar FP

/// The guest's floating-point environment, decoded from FPCR (rounding mode, FZ, DN).
#[inline]
fn fp_env(state: &CpuState) -> FpEnv {
    FpEnv::from_fpcr(u64::from(state.fpcr))
}

/// OR an operation's cumulative exception flags into FPSR at their architectural positions.
#[inline]
fn fpsr_insert(state: &mut CpuState, flags: FpFlags) {
    if !flags.is_empty() {
        state.fpsr |= flags.to_fpsr_bits() as u32;
    }
}

#[inline]
fn f32_of(state: &CpuState, r: Reg) -> F32 {
    F32::from_bits(state.vr(r) as u32)
}

#[inline]
fn set_f32(state: &mut CpuState, r: Reg, value: F32) {
    state.set_vr(r, u128::from(value.to_bits()));
}

#[inline]
fn f64_of(state: &CpuState, r: Reg) -> F64 {
    F64::from_bits(state.vr(r) as u64)
}

#[inline]
fn set_f64(state: &mut CpuState, r: Reg, value: F64) {
    state.set_vr(r, u128::from(value.to_bits()));
}

/// 2.0, 3.0 and 0.5 in binary32 and binary64, for the fused step operations.
const F32_TWO: F32 = F32::from_bits(0x4000_0000);
const F32_THREE: F32 = F32::from_bits(0x4040_0000);
const F64_TWO: F64 = F64::from_bits(0x4000_0000_0000_0000);
const F64_THREE: F64 = F64::from_bits(0x4008_0000_0000_0000);
const F64_HALF: F64 = F64::from_bits(0x3fe0_0000_0000_0000);

/// FMULX: multiply, except that an infinity times a zero yields +/-2.0 instead of raising
/// Invalid Operation. The special-case result takes its sign from the exclusive-or of the
/// operand signs, like an ordinary product; only the magnitude is fixed. Used by the
/// reciprocal-refinement idioms.
fn fmulx32(a: F32, b: F32, env: FpEnv) -> (F32, FpFlags) {
    // FMULX applies the FPCR.FZ input flush before its own zero-times-infinity test, so a
    // denormal operand becomes a zero (and raises IDC) and then selects the 2.0 result.
    let mut flags = FpFlags::empty();
    let a = flush_fp32(a, env.fz, &mut flags);
    let b = flush_fp32(b, env.fz, &mut flags);
    if (a.is_inf() && b.is_zero()) || (a.is_zero() && b.is_inf()) {
        let sign = (a.0 ^ b.0) & 0x8000_0000;
        (F32::from_bits(F32_TWO.0 | sign), flags)
    } else {
        let (result, extra) = a.mul(b, env);
        (result, flags.union(extra))
    }
}

fn fmulx64(a: F64, b: F64, env: FpEnv) -> (F64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a = flush_fp64(a, env.fz, &mut flags);
    let b = flush_fp64(b, env.fz, &mut flags);
    if (a.is_inf() && b.is_zero()) || (a.is_zero() && b.is_inf()) {
        let sign = (a.0 ^ b.0) & 0x8000_0000_0000_0000;
        (F64::from_bits(F64_TWO.0 | sign), flags)
    } else {
        let (result, extra) = a.mul(b, env);
        (result, flags.union(extra))
    }
}

/// FRSQRTS is a *fully fused* multiply-add-and-halve: the halving is part of the same rounding
/// as the multiply-add, which matters when the unhalved fused value would overflow (with
/// FPCR.RMode = RZ that must still yield the largest magnitude). The helpers below rewrite
/// `(3 - a*b)/2` as the exactly equivalent scaled multiply-add `-a*(b/2) + 1.5`, scale whichever
/// operand can be halved exactly, and apply the exact one-ulp directed correction when both
/// operands sit at the bottom of the format and the product is below the result's resolution.
const F64_ONE_POINT_FIVE: F64 = F64::from_bits(0x3ff8_0000_0000_0000);
const F32_ONE_POINT_FIVE: F32 = F32::from_bits(0x3fc0_0000);
const F32_HALF: F32 = F32::from_bits(0x3f00_0000);
const F16_ONE_POINT_FIVE: F16 = F16::from_bits(0x3e00);
const F16_HALF: F16 = F16::from_bits(0x3800);
const F16_THREE: F16 = F16::from_bits(0x4200);

/// Exact directed correction for an FRSQRTS whose product is too small to move the
/// round-to-nearest result off 1.5. The true result is `1.5 - a*b/2`: a positive product puts
/// it just *below* 1.5 and a negative product just *above* it, so `below` selects the exact
/// neighbour that each rounding mode must land on.
fn recip_step_tiny(base_bits: u64, below: bool, env: FpEnv) -> (u64, FpFlags) {
    let bits = match env.rm {
        RoundingMode::NearestEven => base_bits,
        RoundingMode::TowardZero | RoundingMode::TowardNegative => {
            if below {
                base_bits - 1
            } else {
                base_bits
            }
        }
        RoundingMode::TowardPositive => {
            if below {
                base_bits
            } else {
                base_bits + 1
            }
        }
        // Round-to-odd picks the adjacent value whose significand is odd: both neighbours of
        // 1.5 are odd, while 1.5 itself is even, so the direction still decides.
        RoundingMode::Odd => {
            if below {
                base_bits - 1
            } else {
                base_bits + 1
            }
        }
    };
    (bits, FpFlags::IXC)
}

/// True for the FRECPS/FRSQRTS infinity-times-zero special case: the architecture returns
/// exactly 2.0 (FRECPS) or 1.5 (FRSQRTS) without raising Invalid Operation, where a fused
/// multiply-add would produce a NaN.
fn recip_step_zero_inf(inf: bool, zero: bool) -> bool {
    inf && zero
}

/// Apply the format's FPCR.FZ/FZ16 input flush: a subnormal becomes a signed zero and IDC is
/// recorded. The reciprocal-step, FRECPX and FMULX paths share it so their flush ordering
/// matches the architecture.
fn flush_fp16(value: F16, flush: bool, flags: &mut FpFlags) -> F16 {
    if flush && value.is_subnormal() {
        *flags |= FpFlags::IDC;
        F16::from_bits(value.0 & 0x8000)
    } else {
        value
    }
}

fn flush_fp32(value: F32, flush: bool, flags: &mut FpFlags) -> F32 {
    if flush && value.is_subnormal() {
        *flags |= FpFlags::IDC;
        F32::from_bits(value.0 & 0x8000_0000)
    } else {
        value
    }
}

fn flush_fp64(value: F64, flush: bool, flags: &mut FpFlags) -> F64 {
    if flush && value.is_subnormal() {
        *flags |= FpFlags::IDC;
        F64::from_bits(value.0 & 0x8000_0000_0000_0000)
    } else {
        value
    }
}

fn rsqrts_step16(a: F16, b: F16, env: FpEnv) -> (F16, FpFlags) {
    let mut flags = FpFlags::empty();
    let a = flush_fp16(a, env.fz16, &mut flags);
    let b = flush_fp16(b, env.fz16, &mut flags);
    let base_bits = F16_ONE_POINT_FIVE.0;
    if recip_step_zero_inf(a.is_inf(), b.is_zero()) || recip_step_zero_inf(b.is_inf(), a.is_zero())
    {
        return (F16::from_bits(base_bits), flags);
    }
    if a.is_nan() || b.is_nan() {
        let (result, extra) = a.neg().fma(b, F16_THREE, env);
        return (result, flags.union(extra));
    }
    if a.is_zero() || b.is_zero() {
        return (F16::from_bits(base_bits), flags);
    }
    // (3 - a*b)/2 == -a*(b/2) + 1.5, and the scaled multiply-add rounds once. Halving is
    // exact unless the operand is at the bottom of the format (subnormal or the minimum
    // normal), so scale whichever operand allows it and fall back to the tiny-product
    // correction when neither does.
    let exp_a = (a.0 >> 10) & 0x1f;
    let exp_b = (b.0 >> 10) & 0x1f;
    let base = F16_ONE_POINT_FIVE;
    if b.is_inf() || exp_b > 1 {
        let (half_b, _) = b.mul(F16_HALF, FpEnv::AARCH64_DEFAULT);
        let (result, extra) = a.neg().fma(half_b, base, env);
        return (result, flags.union(extra));
    }
    if a.is_inf() || exp_a > 1 {
        let (half_a, _) = a.mul(F16_HALF, FpEnv::AARCH64_DEFAULT);
        let (result, extra) = half_a.neg().fma(b, base, env);
        return (result, flags.union(extra));
    }
    let (bits, extra) = recip_step_tiny(u64::from(base_bits), (a.0 ^ b.0) & 0x8000 == 0, env);
    (F16::from_bits(bits as u16), flags.union(extra))
}

fn rsqrts_step32(a: F32, b: F32, env: FpEnv) -> (F32, FpFlags) {
    let mut flags = FpFlags::empty();
    let a = flush_fp32(a, env.fz, &mut flags);
    let b = flush_fp32(b, env.fz, &mut flags);
    let base_bits = F32_ONE_POINT_FIVE.0;
    if recip_step_zero_inf(a.is_inf(), b.is_zero()) || recip_step_zero_inf(b.is_inf(), a.is_zero())
    {
        return (F32::from_bits(base_bits), flags);
    }
    if a.is_nan() || b.is_nan() {
        let (result, extra) = a.neg().fma(b, F32_THREE, env);
        return (result, flags.union(extra));
    }
    if a.is_zero() || b.is_zero() {
        return (F32::from_bits(base_bits), flags);
    }
    let exp_a = (a.0 >> 23) & 0xff;
    let exp_b = (b.0 >> 23) & 0xff;
    let base = F32_ONE_POINT_FIVE;
    if b.is_inf() || exp_b > 1 {
        let (half_b, _) = b.mul(F32_HALF, FpEnv::AARCH64_DEFAULT);
        let (result, extra) = a.neg().fma(half_b, base, env);
        return (result, flags.union(extra));
    }
    if a.is_inf() || exp_a > 1 {
        let (half_a, _) = a.mul(F32_HALF, FpEnv::AARCH64_DEFAULT);
        let (result, extra) = half_a.neg().fma(b, base, env);
        return (result, flags.union(extra));
    }
    let (bits, extra) = recip_step_tiny(u64::from(base_bits), (a.0 ^ b.0) & 0x8000_0000 == 0, env);
    (F32::from_bits(bits as u32), flags.union(extra))
}

fn rsqrts_step64(a: F64, b: F64, env: FpEnv) -> (F64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a = flush_fp64(a, env.fz, &mut flags);
    let b = flush_fp64(b, env.fz, &mut flags);
    let base_bits = F64_ONE_POINT_FIVE.0;
    if recip_step_zero_inf(a.is_inf(), b.is_zero()) || recip_step_zero_inf(b.is_inf(), a.is_zero())
    {
        return (F64::from_bits(base_bits), flags);
    }
    if a.is_nan() || b.is_nan() {
        let (result, extra) = a.neg().fma(b, F64_THREE, env);
        return (result, flags.union(extra));
    }
    if a.is_zero() || b.is_zero() {
        return (F64::from_bits(base_bits), flags);
    }
    let exp_a = (a.0 >> 52) & 0x7ff;
    let exp_b = (b.0 >> 52) & 0x7ff;
    let base = F64_ONE_POINT_FIVE;
    if b.is_inf() || exp_b > 1 {
        let (half_b, _) = b.mul(F64_HALF, FpEnv::AARCH64_DEFAULT);
        let (result, extra) = a.neg().fma(half_b, base, env);
        return (result, flags.union(extra));
    }
    if a.is_inf() || exp_a > 1 {
        let (half_a, _) = a.mul(F64_HALF, FpEnv::AARCH64_DEFAULT);
        let (result, extra) = half_a.neg().fma(b, base, env);
        return (result, flags.union(extra));
    }
    let (bits, extra) = recip_step_tiny(base_bits, (a.0 ^ b.0) & 0x8000_0000_0000_0000 == 0, env);
    (F64::from_bits(bits), flags.union(extra))
}

fn frecps16(a: F16, b: F16, env: FpEnv) -> (F16, FpFlags) {
    let mut flags = FpFlags::empty();
    let a = flush_fp16(a, env.fz16, &mut flags);
    let b = flush_fp16(b, env.fz16, &mut flags);
    let two = F16::from_bits(0x4000);
    if recip_step_zero_inf(a.is_inf(), b.is_zero()) || recip_step_zero_inf(b.is_inf(), a.is_zero())
    {
        return (two, flags);
    }
    let (result, extra) = a.neg().fma(b, two, env);
    (result, flags.union(extra))
}

fn frsqrts16(a: F16, b: F16, env: FpEnv) -> (F16, FpFlags) {
    rsqrts_step16(a, b, env)
}

/// FRECPS: 2.0 - a * b, a single fused multiply-add (there is no halving to fuse).
fn frecps32(a: F32, b: F32, env: FpEnv) -> (F32, FpFlags) {
    let mut flags = FpFlags::empty();
    let a = flush_fp32(a, env.fz, &mut flags);
    let b = flush_fp32(b, env.fz, &mut flags);
    if recip_step_zero_inf(a.is_inf(), b.is_zero()) || recip_step_zero_inf(b.is_inf(), a.is_zero())
    {
        return (F32_TWO, flags);
    }
    let (result, extra) = a.neg().fma(b, F32_TWO, env);
    (result, flags.union(extra))
}

fn frecps64(a: F64, b: F64, env: FpEnv) -> (F64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a = flush_fp64(a, env.fz, &mut flags);
    let b = flush_fp64(b, env.fz, &mut flags);
    if recip_step_zero_inf(a.is_inf(), b.is_zero()) || recip_step_zero_inf(b.is_inf(), a.is_zero())
    {
        return (F64_TWO, flags);
    }
    let (result, extra) = a.neg().fma(b, F64_TWO, env);
    (result, flags.union(extra))
}

/// FRSQRTS: (3.0 - a * b) / 2.0, with the multiply-add and the halving sharing one rounding.
fn frsqrts32(a: F32, b: F32, env: FpEnv) -> (F32, FpFlags) {
    rsqrts_step32(a, b, env)
}

fn frsqrts64(a: F64, b: F64, env: FpEnv) -> (F64, FpFlags) {
    rsqrts_step64(a, b, env)
}

fn fp_binary32(op: FpBinaryOp, a: F32, b: F32, env: FpEnv) -> (F32, FpFlags) {
    match op {
        FpBinaryOp::Add | FpBinaryOp::Faddp => a.add(b, env),
        FpBinaryOp::Sub => a.sub(b, env),
        FpBinaryOp::Mul => a.mul(b, env),
        FpBinaryOp::Fmulx => fmulx32(a, b, env),
        FpBinaryOp::Div => a.div(b, env),
        FpBinaryOp::Max => a.max(b, env),
        FpBinaryOp::Min => a.min(b, env),
        FpBinaryOp::MaxNm => a.maxnum(b, env),
        FpBinaryOp::MinNm => a.minnum(b, env),
        FpBinaryOp::Nmul => {
            let (product, flags) = a.mul(b, env);
            (product.neg(), flags)
        }
        FpBinaryOp::Recps => frecps32(a, b, env),
        FpBinaryOp::Rsqrts => frsqrts32(a, b, env),
    }
}

fn fp_binary64(op: FpBinaryOp, a: F64, b: F64, env: FpEnv) -> (F64, FpFlags) {
    match op {
        FpBinaryOp::Add | FpBinaryOp::Faddp => a.add(b, env),
        FpBinaryOp::Sub => a.sub(b, env),
        FpBinaryOp::Mul => a.mul(b, env),
        FpBinaryOp::Fmulx => fmulx64(a, b, env),
        FpBinaryOp::Div => a.div(b, env),
        FpBinaryOp::Max => a.max(b, env),
        FpBinaryOp::Min => a.min(b, env),
        FpBinaryOp::MaxNm => a.maxnum(b, env),
        FpBinaryOp::MinNm => a.minnum(b, env),
        FpBinaryOp::Nmul => {
            let (product, flags) = a.mul(b, env);
            (product.neg(), flags)
        }
        FpBinaryOp::Recps => frecps64(a, b, env),
        FpBinaryOp::Rsqrts => frsqrts64(a, b, env),
    }
}

/// The sign of an exact zero produced by a zero product and a zero addend: same-signed zeros
/// keep their sign, opposite-signed zeros are -0 only when rounding toward -infinity.
fn fma_zero_sign(product_negative: bool, addend_negative: bool, env: FpEnv) -> bool {
    if product_negative == addend_negative {
        product_negative
    } else {
        env.rm == RoundingMode::TowardNegative
    }
}

/// Fused multiply-add with the architecture's exact-zero sign rule.
///
/// The rule only applies when the product really is zero: a zero multiplicand times an
/// infinity (or NaN) is a NaN and must still raise Invalid Operation. The shared helper keeps
/// the scalar, Advanced SIMD and SVE paths identical.
pub(crate) fn fused_mul_add32(
    a: F32,
    b: F32,
    c: F32,
    negate_product: bool,
    env: FpEnv,
) -> (F32, FpFlags) {
    let product_is_zero = (a.is_zero() && b.is_finite()) || (b.is_zero() && a.is_finite());
    if product_is_zero && c.is_zero() {
        let product_negative = (a.is_sign_negative() ^ b.is_sign_negative()) ^ negate_product;
        let sign = fma_zero_sign(product_negative, c.is_sign_negative(), env);
        return (
            F32::from_bits(if sign { 0x8000_0000 } else { 0 }),
            FpFlags::empty(),
        );
    }
    if negate_product {
        a.neg().fma(b, c, env)
    } else {
        a.fma(b, c, env)
    }
}

pub(crate) fn fused_mul_add64(
    a: F64,
    b: F64,
    c: F64,
    negate_product: bool,
    env: FpEnv,
) -> (F64, FpFlags) {
    let product_is_zero = (a.is_zero() && b.is_finite()) || (b.is_zero() && a.is_finite());
    if product_is_zero && c.is_zero() {
        let product_negative = (a.is_sign_negative() ^ b.is_sign_negative()) ^ negate_product;
        let sign = fma_zero_sign(product_negative, c.is_sign_negative(), env);
        return (
            F64::from_bits(if sign { 0x8000_0000_0000_0000 } else { 0 }),
            FpFlags::empty(),
        );
    }
    if negate_product {
        a.neg().fma(b, c, env)
    } else {
        a.fma(b, c, env)
    }
}

fn fp_ternary32(op: FpTernaryOp, a: F32, b: F32, c: F32, env: FpEnv) -> (F32, FpFlags) {
    let (negate_product, addend) = match op {
        FpTernaryOp::Madd => (false, c),
        FpTernaryOp::Msub => (true, c),
        FpTernaryOp::Nmadd => (true, c.neg()),
        FpTernaryOp::Nmsub => (false, c.neg()),
    };
    fused_mul_add32(a, b, addend, negate_product, env)
}

fn fp_ternary64(op: FpTernaryOp, a: F64, b: F64, c: F64, env: FpEnv) -> (F64, FpFlags) {
    let (negate_product, addend) = match op {
        FpTernaryOp::Madd => (false, c),
        FpTernaryOp::Msub => (true, c),
        FpTernaryOp::Nmadd => (true, c.neg()),
        FpTernaryOp::Nmsub => (false, c.neg()),
    };
    fused_mul_add64(a, b, addend, negate_product, env)
}

/// The AArch64 rounding direction selected by an FCVT-to-integer opcode.
fn int_round(op: FpToIntOp) -> IntRound {
    match op {
        FpToIntOp::Z => IntRound::TowardZero,
        FpToIntOp::N => IntRound::NearestEven,
        FpToIntOp::M => IntRound::TowardNegative,
        FpToIntOp::A => IntRound::Away,
        FpToIntOp::P => IntRound::TowardPositive,
    }
}

/// FCVT-to-integer from binary32, saturated, as the 64-bit GPR image plus flags.
fn fp_to_int32(v: F32, unsigned: bool, is_64: bool, mode: IntRound, env: FpEnv) -> (u64, FpFlags) {
    if unsigned {
        if is_64 {
            let (r, f) = v.to_u64(mode, env);
            (r, f)
        } else {
            let (r, f) = v.to_u32(mode, env);
            (u64::from(r), f)
        }
    } else if is_64 {
        let (r, f) = v.to_i64(mode, env);
        (r as u64, f)
    } else {
        let (r, f) = v.to_i32(mode, env);
        (u64::from(r as u32), f)
    }
}

/// FCVT-to-integer from binary64, saturated, as the 64-bit GPR image plus flags.
fn fp_to_int64(v: F64, unsigned: bool, is_64: bool, mode: IntRound, env: FpEnv) -> (u64, FpFlags) {
    if unsigned {
        if is_64 {
            let (r, f) = v.to_u64(mode, env);
            (r, f)
        } else {
            let (r, f) = v.to_u32(mode, env);
            (u64::from(r), f)
        }
    } else if is_64 {
        let (r, f) = v.to_i64(mode, env);
        (r as u64, f)
    } else {
        let (r, f) = v.to_i32(mode, env);
        (u64::from(r as u32), f)
    }
}

/// Expand an 8-bit scalar FMOV immediate (VFPExpandImm).
fn fp_expand_imm(imm8: u8, is_double: bool) -> u64 {
    // VFPExpandImm: sign : NOT(b) : Replicate(b, expbits-1) : imm8<5:4> : imm8<3:0> : zeros.
    let sign = ((imm8 >> 7) & 1) as u64;
    let b = ((imm8 >> 6) & 1) as u64;
    let two = ((imm8 >> 4) & 3) as u64;
    let low = (imm8 & 0xf) as u64;
    if is_double {
        let exponent = ((b ^ 1) << 10) | (if b != 0 { 0xffu64 << 2 } else { 0 }) | two;
        (sign << 63) | (exponent << 52) | (low << 48)
    } else {
        let exponent = ((b ^ 1) << 7) | (if b != 0 { 0x1fu64 << 2 } else { 0 }) | two;
        (sign << 31) | (exponent << 23) | (low << 19)
    }
}

/// Expand an 8-bit FMOV immediate for an SVE element size (adds binary16 to VFPExpandImm).
pub(crate) fn fp_expand_imm_size(imm8: u8, size: rox_a64::SveSize) -> u64 {
    use rox_a64::SveSize;
    let sign = u64::from((imm8 >> 7) & 1);
    let b = u64::from((imm8 >> 6) & 1);
    let two = u64::from((imm8 >> 4) & 3);
    let low = u64::from(imm8 & 0xf);
    match size {
        SveSize::D => fp_expand_imm(imm8, true),
        SveSize::S => fp_expand_imm(imm8, false),
        _ => {
            // 5 exponent bits: NOT(b) : Replicate(b, 2) : imm8<5:4>.
            let exponent = ((b ^ 1) << 4) | (if b != 0 { 3u64 << 2 } else { 0 }) | two;
            (sign << 15) | (exponent << 10) | (low << 6)
        }
    }
}

/// FCCMP/FCCMPE: when the condition holds, the FCMP/FCMPE flags (and FPSR) of Sn/Dn against
/// Sm/Dm; otherwise the immediate NZCV.
fn exec_fccmp(state: &mut CpuState, inst: &Inst) -> Result<u64, Trap> {
    let word = inst.word;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let cond = rox_a64::Cond::from_bits(((word >> 12) & 0xf) as u8);
    if !sem::condition(cond, state.nzcv) {
        state.nzcv = (word & 0xf) << 28;
        return Ok(next_pc(inst));
    }
    let signal = word & (1 << 4) != 0;
    let env = fp_env(state);
    let (ordering, flags) = if word & (1 << 22) != 0 {
        let (a, b) = (f64_of(state, rn), f64_of(state, rm));
        if signal {
            a.compare_signaling(b, env)
        } else {
            a.compare(b, env)
        }
    } else {
        let (a, b) = (f32_of(state, rn), f32_of(state, rm));
        if signal {
            a.compare_signaling(b, env)
        } else {
            a.compare(b, env)
        }
    };
    fpsr_insert(state, flags);
    let (n, z, c, v) = match ordering {
        None => (false, false, true, true),
        Some(Ordering::Less) => (true, false, false, false),
        Some(Ordering::Equal) => (false, true, true, false),
        Some(Ordering::Greater) => (false, false, true, false),
    };
    state.set_nzcv(Nzcv::from_flags(n, z, c, v));
    Ok(next_pc(inst))
}

fn exec_fp(state: &mut CpuState, inst: &Inst) -> Result<u64, Trap> {
    let env = fp_env(state);
    match inst.op {
        Op::FpCompare {
            rn,
            rm,
            signal,
            zero,
        } => {
            // The decoder contract has no is_double field on FpCompare, so T0 follows the
            // raw encoding's type bit (bit 22): 0 = single, 1 = double.
            let is_double = inst.word & (1 << 22) != 0;
            let (ordering, flags) = if is_double {
                let a = f64_of(state, rn);
                let b = if zero {
                    F64::from_bits(0)
                } else {
                    f64_of(state, rm)
                };
                if signal {
                    a.compare_signaling(b, env)
                } else {
                    a.compare(b, env)
                }
            } else {
                let a = f32_of(state, rn);
                let b = if zero {
                    F32::from_bits(0)
                } else {
                    f32_of(state, rm)
                };
                if signal {
                    a.compare_signaling(b, env)
                } else {
                    a.compare(b, env)
                }
            };
            fpsr_insert(state, flags);
            let (n, z, c, v) = match ordering {
                None => (false, false, true, true),
                Some(Ordering::Less) => (true, false, false, false),
                Some(Ordering::Equal) => (false, true, true, false),
                Some(Ordering::Greater) => (false, false, true, false),
            };
            state.set_nzcv(Nzcv::from_flags(n, z, c, v));
            Ok(next_pc(inst))
        }
        Op::FpUnary {
            rd,
            rn,
            op,
            is_double,
        } => {
            if is_double {
                let v = f64_of(state, rn);
                let (result, flags) = match op {
                    FpUnaryOp::Abs => (v.abs(), FpFlags::empty()),
                    FpUnaryOp::Neg => (v.neg(), FpFlags::empty()),
                    FpUnaryOp::Sqrt => v.sqrt(env),
                    FpUnaryOp::RoundN => v.frintn(env),
                    FpUnaryOp::RoundP => v.frintp(env),
                    FpUnaryOp::RoundM => v.frintm(env),
                    FpUnaryOp::RoundZ => v.frintz(env),
                    FpUnaryOp::RoundA => v.frinta(env),
                    FpUnaryOp::RoundX => v.frintx(env),
                    // FRINTI rounds with FPCR.RMode but does *not* report Inexact (only
                    // FRINTX does); qemu-aarch64 8.2.2 and the ARM pseudocode agree.
                    FpUnaryOp::RoundI => v.round_to_integral(IntRound::from(env.rm), false, env),
                    FpUnaryOp::Recpe => v.recip_estimate(env),
                    FpUnaryOp::Rsqrte => v.rsqrt_estimate(env),
                    FpUnaryOp::Recpx => {
                        return Err(Trap::Unimplemented {
                            pc: inst.addr,
                            word: inst.word,
                        });
                    }
                };
                fpsr_insert(state, flags);
                set_f64(state, rd, result);
            } else {
                let v = f32_of(state, rn);
                let (result, flags) = match op {
                    FpUnaryOp::Abs => (v.abs(), FpFlags::empty()),
                    FpUnaryOp::Neg => (v.neg(), FpFlags::empty()),
                    FpUnaryOp::Sqrt => v.sqrt(env),
                    FpUnaryOp::RoundN => v.frintn(env),
                    FpUnaryOp::RoundP => v.frintp(env),
                    FpUnaryOp::RoundM => v.frintm(env),
                    FpUnaryOp::RoundZ => v.frintz(env),
                    FpUnaryOp::RoundA => v.frinta(env),
                    FpUnaryOp::RoundX => v.frintx(env),
                    // FRINTI rounds with FPCR.RMode but does *not* report Inexact (only
                    // FRINTX does); qemu-aarch64 8.2.2 and the ARM pseudocode agree.
                    FpUnaryOp::RoundI => v.round_to_integral(IntRound::from(env.rm), false, env),
                    FpUnaryOp::Recpe => v.recip_estimate(env),
                    FpUnaryOp::Rsqrte => v.rsqrt_estimate(env),
                    FpUnaryOp::Recpx => {
                        return Err(Trap::Unimplemented {
                            pc: inst.addr,
                            word: inst.word,
                        });
                    }
                };
                fpsr_insert(state, flags);
                set_f32(state, rd, result);
            }
            Ok(next_pc(inst))
        }
        Op::FpBinary {
            rd,
            rn,
            rm,
            op,
            is_double,
        } => {
            if is_double {
                let (result, flags) = fp_binary64(op, f64_of(state, rn), f64_of(state, rm), env);
                fpsr_insert(state, flags);
                set_f64(state, rd, result);
            } else {
                let (result, flags) = fp_binary32(op, f32_of(state, rn), f32_of(state, rm), env);
                fpsr_insert(state, flags);
                set_f32(state, rd, result);
            }
            Ok(next_pc(inst))
        }
        Op::FpTernary {
            rd,
            rn,
            rm,
            ra,
            op,
            is_double,
        } => {
            if is_double {
                let (result, flags) = fp_ternary64(
                    op,
                    f64_of(state, rn),
                    f64_of(state, rm),
                    f64_of(state, ra),
                    env,
                );
                fpsr_insert(state, flags);
                set_f64(state, rd, result);
            } else {
                let (result, flags) = fp_ternary32(
                    op,
                    f32_of(state, rn),
                    f32_of(state, rm),
                    f32_of(state, ra),
                    env,
                );
                fpsr_insert(state, flags);
                set_f32(state, rd, result);
            }
            Ok(next_pc(inst))
        }
        Op::FpCondSelect {
            rd,
            rn,
            rm,
            cond,
            is_double,
        } => {
            let take_n = sem::condition(cond, state.nzcv);
            let value = if take_n { state.vr(rn) } else { state.vr(rm) };
            state.set_vr(
                rd,
                if is_double {
                    value & 0xffff_ffff_ffff_ffff
                } else {
                    value & 0xffff_ffff
                },
            );
            Ok(next_pc(inst))
        }
        Op::FpToInt {
            rd,
            rn,
            unsigned,
            is_64,
            op,
            is_double,
        } => {
            let mode = int_round(op);
            let (result, flags) = if is_double {
                fp_to_int64(f64_of(state, rn), unsigned, is_64, mode, env)
            } else {
                fp_to_int32(f32_of(state, rn), unsigned, is_64, mode, env)
            };
            fpsr_insert(state, flags);
            wb(state, rd, result, is_64);
            Ok(next_pc(inst))
        }
        Op::IntToFp {
            rd,
            rn,
            unsigned,
            is_64,
            op: _,
            is_double,
        } => {
            if is_double {
                let (value, flags) = if unsigned {
                    if is_64 {
                        F64::from_u64(state.xr(rn), env)
                    } else {
                        F64::from_u32(state.wr(rn), env)
                    }
                } else if is_64 {
                    F64::from_i64(state.xr(rn) as i64, env)
                } else {
                    F64::from_i32(state.wr(rn) as i32, env)
                };
                fpsr_insert(state, flags);
                set_f64(state, rd, value);
            } else {
                let (value, flags) = if unsigned {
                    if is_64 {
                        F32::from_u64(state.xr(rn), env)
                    } else {
                        F32::from_u32(state.wr(rn), env)
                    }
                } else if is_64 {
                    F32::from_i64(state.xr(rn) as i64, env)
                } else {
                    F32::from_i32(state.wr(rn) as i32, env)
                };
                fpsr_insert(state, flags);
                set_f32(state, rd, value);
            }
            Ok(next_pc(inst))
        }
        Op::FpConvert {
            rd,
            rn,
            op: _,
            from,
            to,
        } => {
            if from == 4 && to == 8 {
                let (value, flags) = f32_of(state, rn).to_f64(env);
                fpsr_insert(state, flags);
                set_f64(state, rd, value);
            } else if from == 8 && to == 4 {
                let (value, flags) = f64_of(state, rn).to_f32(env);
                fpsr_insert(state, flags);
                set_f32(state, rd, value);
            } else {
                let bits = if to == 8 {
                    state.vr(rn)
                } else {
                    state.vr(rn) & 0xffff_ffff
                };
                state.set_vr(rd, bits);
            }
            Ok(next_pc(inst))
        }
        Op::FpMov { rd, rn, is_double } => {
            // FMOV Dd, Dn writes the scalar and zeroes the rest of the vector register
            // (qemu-aarch64 agrees); only the low element is copied.
            let bits = if is_double {
                state.vr(rn) & u128::from(u64::MAX)
            } else {
                state.vr(rn) & 0xffff_ffff
            };
            state.set_vr(rd, bits);
            Ok(next_pc(inst))
        }
        Op::FpMovImm {
            rd,
            imm8,
            is_double,
        } => {
            let bits = fp_expand_imm(imm8, is_double);
            if is_double {
                set_f64(state, rd, F64::from_bits(bits));
            } else {
                set_f32(state, rd, F32::from_bits(bits as u32));
            }
            Ok(next_pc(inst))
        }
        Op::FpMovGpr {
            rd,
            rn,
            to_gpr,
            is_64,
            is_double,
        } => {
            if to_gpr {
                let bits = if is_double {
                    state.vr(rn) as u64
                } else {
                    state.vr(rn) as u32 as u64
                };
                if is_64 {
                    if rd != 31 {
                        state.set_xr(rd, bits);
                    }
                } else if rd != 31 {
                    state.set_wr(rd, bits as u32);
                }
            } else {
                let bits = if is_64 {
                    state.xr(rn)
                } else {
                    state.wr(rn) as u64
                };
                state.set_vr(
                    rd,
                    if is_double {
                        bits as u128
                    } else {
                        bits as u32 as u128
                    },
                );
            }
            Ok(next_pc(inst))
        }
        _ => Err(Trap::Unimplemented {
            pc: inst.addr,
            word: inst.word,
        }),
    }
}

fn exec(state: &mut CpuState, mem: &mut impl Memory, inst: &Inst) -> Result<u64, Trap> {
    if let Some(result) = ext::exec(state, mem, inst) {
        return result;
    }
    if let Some(result) = sve_gap::exec(state, mem, inst) {
        return result;
    }
    if let Some(result) = sve::exec(state, mem, inst) {
        return result;
    }
    if let Some(result) = sme::exec(state, mem, inst) {
        return result;
    }
    let op = inst.op;
    // Streaming mode without FA64 makes the Advanced SIMD data-processing surface UNDEFINED.
    // The architecture's CheckFPAdvSIMDEnabled() traps, while CheckFPEnabled() (scalar FP and
    // the SIMD&FP loads/stores, which are separate Ops here) stays legal.  qemu 8.2.2's
    // sme-fa64.decode table spells out the few single-element moves that use CheckFPEnabled()
    // and therefore remain legal; the helper mirrors it.
    if state.streaming()
        && !state.fa64_enabled()
        && let Op::Simd { word } = op
        && !simd_allowed_without_fa64(word)
    {
        return Err(Trap::Undefined {
            pc: inst.addr,
            word: inst.word,
        });
    }
    match op {
        // FCCMP/FCCMPE (0 0 0 11110 0 sz 1 Rm cond 01 Rn op nzcv): rox-a64 hands the scalar
        // FP conditional compare over as a raw SIMD word, so it is executed from the word.
        Op::Simd { word } if rox_a64::is_fccmp_word(word) => exec_fccmp(state, inst),
        Op::Unallocated => Err(Trap::Undefined {
            pc: inst.addr,
            word: inst.word,
        }),
        Op::Nop => Ok(next_pc(inst)),
        Op::Halt => Err(Trap::Halt),

        Op::AddSubImm {
            rd,
            rn,
            imm,
            shift12,
            op,
            is_64,
        } => {
            let operand2 = (imm as u64) << if shift12 { 12 } else { 0 };
            let a = state.xr_sp(rn);
            let r = if op.is_sub() {
                sem::sub_with_carry(a, operand2, is_64)
            } else {
                sem::add_with_carry(a, operand2, false, is_64)
            };
            if op.sets_flags() {
                set_add_flags(state, r, is_64);
                if rd != 31 {
                    state.set_xr(
                        rd,
                        if is_64 {
                            r.value
                        } else {
                            r.value & 0xffff_ffff
                        },
                    );
                }
            } else {
                wb_sp(state, rd, r.value, is_64);
            }
            Ok(next_pc(inst))
        }
        Op::AddSubReg {
            rd,
            rn,
            rm,
            shift,
            op,
            is_64,
        } => {
            let operand2 = sem::shift_apply(state.xr(rm), shift, is_64);
            let a = state.xr(rn);
            let r = if op.is_sub() {
                sem::sub_with_carry(a, operand2, is_64)
            } else {
                sem::add_with_carry(a, operand2, false, is_64)
            };
            if op.sets_flags() {
                set_add_flags(state, r, is_64);
                wb(state, rd, r.value, is_64);
            } else {
                // The shifted-register ADD/SUB form allows Rd = SP (Rn = 31 is XZR).
                wb_sp(state, rd, r.value, is_64);
            }
            Ok(next_pc(inst))
        }
        Op::AddSubExtended {
            rd,
            rn,
            rm,
            extend,
            op,
            is_64,
        } => {
            let operand2 = sem::extend_apply(state.xr(rm), extend, is_64);
            let a = state.xr_sp(rn);
            let r = if op.is_sub() {
                sem::sub_with_carry(a, operand2, is_64)
            } else {
                sem::add_with_carry(a, operand2, false, is_64)
            };
            if op.sets_flags() {
                set_add_flags(state, r, is_64);
                wb(state, rd, r.value, is_64);
            } else {
                // Extended-register ADD/SUB allows Rd = SP (dynamic alloca in ld.so).
                wb_sp(state, rd, r.value, is_64);
            }
            Ok(next_pc(inst))
        }
        Op::AddSubCarry {
            rd,
            rn,
            rm,
            op,
            is_64,
        } => {
            let carry = state.nzcv().c();
            let a = state.xr(rn);
            let b = state.xr(rm);
            let r = if op.is_sub() {
                sem::add_with_carry(a, !b & sem::width_mask(is_64), carry, is_64)
            } else {
                sem::add_with_carry(a, b, carry, is_64)
            };
            if op.sets_flags() {
                set_add_flags(state, r, is_64);
            }
            wb(state, rd, r.value, is_64);
            Ok(next_pc(inst))
        }
        Op::LogicalImm {
            rd,
            rn,
            imm,
            op,
            is_64,
        } => {
            let mask = if is_64 { imm } else { imm & 0xffff_ffff };
            let rhs = if op.inverts_rhs() {
                !mask & sem::width_mask(is_64)
            } else {
                mask
            };
            let value = logic_apply(op, state.xr(rn), rhs, is_64);
            if op.sets_flags() {
                set_logic_flags(state, value, is_64);
                wb(state, rd, value, is_64);
            } else {
                // AND/ORR/EOR (immediate) write SP when Rd is 31 (`and sp, x9, #~0x7f`
                // aligns a frame); only ANDS treats Rd 31 as XZR.
                wb_sp(state, rd, value, is_64);
            }
            Ok(next_pc(inst))
        }
        Op::LogicalReg {
            rd,
            rn,
            rm,
            shift,
            op,
            is_64,
        } => {
            let rhs_raw = sem::shift_apply(state.xr(rm), shift, is_64);
            let rhs = if op.inverts_rhs() {
                !rhs_raw & sem::width_mask(is_64)
            } else {
                rhs_raw
            };
            let value = logic_apply(op, state.xr(rn), rhs, is_64);
            if op.sets_flags() {
                set_logic_flags(state, value, is_64);
            }
            wb(state, rd, value, is_64);
            Ok(next_pc(inst))
        }
        Op::MoveWide {
            rd,
            imm16,
            shift,
            op,
            is_64,
        } => {
            let shift = shift as u32;
            let mask = sem::width_mask(is_64);
            let placed = (imm16 as u64) << shift;
            let value = match op {
                MoveWideOp::MovN => !placed & mask,
                MoveWideOp::MovZ => placed & mask,
                MoveWideOp::MovK => {
                    let clear = !(0xffffu64 << shift) & mask;
                    (state.xr(rd) & clear) | (placed & mask)
                }
            };
            wb(state, rd, value, is_64);
            Ok(next_pc(inst))
        }
        Op::Bitfield {
            rd,
            rn,
            lsb,
            width,
            op,
            is_64,
        } => {
            // The decoder contract stores Bitfield.width as imms + 1 (so SXTB has width 8),
            // while the architectural bitfield rule consumes the raw imms field.
            let value = sem::bitfield_move(
                op,
                state.xr(rd),
                state.xr(rn),
                lsb,
                width.saturating_sub(1),
                is_64,
            );
            wb(state, rd, value, is_64);
            Ok(next_pc(inst))
        }
        Op::Extract {
            rd,
            rn,
            rm,
            lsb,
            is_64,
        } => {
            let width = if is_64 { 64u32 } else { 32u32 };
            let shift = (lsb as u32) & (width - 1);
            // EXTR forms {Rn, Rm} with Rn in the high half: Rn << width | Rm. Both operands
            // must be masked to the datasize first: in the W form the unused high halves of
            // the 64-bit registers must not leak into the low 32 bits after the shift.
            let mask = sem::width_mask(is_64);
            let combined =
                (((state.xr(rn) & mask) as u128) << width) | (state.xr(rm) & mask) as u128;
            let value = ((combined >> shift) as u64) & mask;
            wb(state, rd, value, is_64);
            Ok(next_pc(inst))
        }
        Op::CondSelect {
            rd,
            rn,
            rm,
            cond,
            op,
            is_64,
        } => {
            let cond_true = sem::condition(cond, state.nzcv);
            let value = if cond_true {
                state.xr(rn)
            } else {
                let rm = state.xr(rm);
                match op {
                    CondSelectOp::Csel => rm,
                    CondSelectOp::Csinc => rm.wrapping_add(1),
                    CondSelectOp::Csinv => !rm,
                    CondSelectOp::Csneg => rm.wrapping_neg(),
                }
            };
            wb(state, rd, value, is_64);
            Ok(next_pc(inst))
        }
        Op::CondCompare {
            rn,
            rm,
            imm,
            cond,
            nzcv,
            is_imm,
            is_64,
        } => {
            let take = sem::condition(cond, state.nzcv);
            let operand1 = state.xr(rn);
            let operand2 = if is_imm { imm as u64 } else { state.xr(rm) };
            // CondCompare has no CCMP/CCMN discriminator in the shared Op contract, so T0
            // reads the encoding's op bit (bit 30). In the real encoding bit 30 is 1 for
            // CCMP (subtract) and 0 for CCMN (add). A synthesized Inst with word == 0 is
            // treated as CCMP so direct-construction tests have an obvious default.
            let negative = inst.word != 0 && inst.word & 0x4000_0000 == 0;
            let r = if negative {
                sem::add_with_carry(operand1, operand2, false, is_64)
            } else {
                sem::sub_with_carry(operand1, operand2, is_64)
            };
            let summed = sem::nzcv_from(r.value, r.carry, r.overflow, is_64);
            let fallback = ((nzcv as u32) & 0xf) << 28;
            set_flags(state, if take { summed } else { fallback });
            Ok(next_pc(inst))
        }
        Op::PcRel {
            rd,
            target,
            page: _,
        } => {
            wb(state, rd, target, true);
            Ok(next_pc(inst))
        }
        Op::Madd {
            rd,
            rn,
            rm,
            ra,
            sub,
            is_64,
        } => {
            let a = state.xr(rn);
            let b = state.xr(rm);
            let acc = state.xr(ra);
            let product = if is_64 {
                a.wrapping_mul(b)
            } else {
                (a as u32).wrapping_mul(b as u32) as u64
            };
            let value = if sub {
                acc.wrapping_sub(product)
            } else {
                acc.wrapping_add(product)
            };
            wb(state, rd, value, is_64);
            Ok(next_pc(inst))
        }
        Op::MulLong {
            rd,
            rn,
            rm,
            ra,
            sub,
            signed,
        } => {
            // SMADDL/SMSUBL/UMADDL/UMSUBL and their SMULL/UMULL aliases: both inputs are W
            // registers and the result is an X register. Ra == 31 is XZR, which is what makes
            // SMULL/UMULL aliases work.
            let product = sem::mul_long(state.xr(rn), state.xr(rm), signed);
            let acc = state.xr(ra);
            let value = if sub {
                acc.wrapping_sub(product)
            } else {
                acc.wrapping_add(product)
            };
            wb(state, rd, value, true);
            Ok(next_pc(inst))
        }
        Op::MulHigh {
            rd,
            rn,
            rm,
            signed,
            is_64,
        } => {
            let value = sem::mul_high(state.xr(rn), state.xr(rm), signed, is_64);
            wb(state, rd, value, is_64);
            Ok(next_pc(inst))
        }
        Op::Div {
            rd,
            rn,
            rm,
            signed,
            is_64,
        } => {
            let value = sem::divide(state.xr(rn), state.xr(rm), signed, is_64);
            wb(state, rd, value, is_64);
            Ok(next_pc(inst))
        }
        Op::VarShift {
            rd,
            rn,
            rm,
            kind,
            is_64,
        } => {
            let width = if is_64 { 64u32 } else { 32u32 };
            let amount = (state.xr(rm) as u32) & (width - 1);
            let value = sem::shift_apply(
                state.xr(rn),
                rox_a64::Shift {
                    kind,
                    amount: amount as u8,
                },
                is_64,
            );
            wb(state, rd, value, is_64);
            Ok(next_pc(inst))
        }
        Op::Count { rd, rn, op, is_64 } => {
            let src = state.xr(rn);
            let value = match op {
                CountOp::Clz => sem::count_leading_zeros(src, is_64),
                CountOp::Cls => sem::count_leading_sign_bits(src, is_64),
                CountOp::Rbit => sem::reverse_bits(src, is_64),
                CountOp::Rev16 => sem::rev_bytes(src, 2, is_64),
                CountOp::Rev32 => sem::rev_bytes(src, 4, is_64),
                CountOp::Rev64 => sem::rev_bytes(src, if is_64 { 8 } else { 4 }, is_64),
                CountOp::Ctz if is_64 => u64::from(src.trailing_zeros()),
                CountOp::Ctz => u64::from((src as u32).trailing_zeros()),
                CountOp::Cnt if is_64 => u64::from(src.count_ones()),
                CountOp::Cnt => u64::from((src as u32).count_ones()),
                CountOp::Abs if is_64 => (src as i64).wrapping_abs() as u64,
                CountOp::Abs => u64::from((src as u32 as i32).wrapping_abs() as u32),
            };
            wb(state, rd, value, is_64);
            Ok(next_pc(inst))
        }
        Op::Crc32 {
            rd,
            rn,
            rm,
            size,
            crc32c,
            is_64: _,
        } => {
            let data_size = size;
            let crc = sem::crc32(state.wr(rn), state.xr(rm), data_size, crc32c);
            wb(state, rd, crc as u64, false);
            Ok(next_pc(inst))
        }

        Op::Pmull {
            rd,
            rn,
            rm,
            size,
            upper,
        } => {
            let vn = state.vr(rn);
            let vm = state.vr(rm);
            let result = match size {
                PmullSize::D => sem::pmull_1d(vn, vm, upper),
                PmullSize::H => sem::pmull_8h(vn, vm, upper),
            };
            state.set_vr(rd, result);
            Ok(next_pc(inst))
        }
        Op::Aes { rd, rn, op } => {
            // The 128-bit register holds the 16-byte AES state in memory order; the key
            // operand is Vd itself for AESE/AESD, because those read and write Vd.
            let key = state.vr(rd).to_le_bytes();
            let operand = state.vr(rn).to_le_bytes();
            let result = match op {
                AesOp::Ese => sem::aese(operand, key),
                AesOp::Dse => sem::aesd(operand, key),
                AesOp::Mc => sem::aesmc(operand),
                AesOp::Imc => sem::aesimc(operand),
            };
            state.set_vr(rd, u128::from_le_bytes(result));
            Ok(next_pc(inst))
        }
        Op::Sha1 { rd, rn, rm, op } => {
            let vd = sha_words(state.vr(rd));
            let vn = sha_words(state.vr(rn));
            let vm = sha_words(state.vr(rm));
            let result = match op {
                Sha1Op::C => sem::sha1_rounds(vd, vn[0], vm, sem::Sha1Function::Choose).0,
                Sha1Op::P => sem::sha1_rounds(vd, vn[0], vm, sem::Sha1Function::Parity).0,
                Sha1Op::M => sem::sha1_rounds(vd, vn[0], vm, sem::Sha1Function::Majority).0,
                Sha1Op::Su0 => sem::sha1_su0(vd, vn, vm),
                Sha1Op::H => [sem::sha1_h(vn[0]), 0, 0, 0],
                Sha1Op::Su1 => sem::sha1_su1(vd, vn),
            };
            set_sha_words(state, rd, result);
            Ok(next_pc(inst))
        }
        Op::Sha256 { rd, rn, rm, op } => {
            let vd = sha_words(state.vr(rd));
            let vn = sha_words(state.vr(rn));
            let vm = sha_words(state.vr(rm));
            let result = match op {
                Sha256Op::H => sem::sha256_h(vd, vn, vm),
                Sha256Op::H2 => sem::sha256_h2(vd, vn, vm),
                Sha256Op::Su0 => sem::sha256_su0(vd, vn),
                Sha256Op::Su1 => sem::sha256_su1(vd, vn, vm),
            };
            set_sha_words(state, rd, result);
            Ok(next_pc(inst))
        }

        Op::Branch { target } => Ok(target),
        Op::BranchLink { target } => {
            state.set_xr(30, next_pc(inst));
            Ok(target)
        }
        Op::BranchReg { rn } => Ok(state.xr(rn)),
        Op::BranchLinkReg { rn } => {
            let target = state.xr(rn);
            state.set_xr(30, next_pc(inst));
            Ok(target)
        }
        Op::Ret { rn } => Ok(state.xr(rn)),
        Op::CondBranch { cond, target } => {
            if sem::condition(cond, state.nzcv) {
                Ok(target)
            } else {
                Ok(next_pc(inst))
            }
        }
        Op::CompareBranch {
            rt,
            target,
            nonzero,
            is_64,
        } => {
            let value = if is_64 {
                state.xr(rt)
            } else {
                state.wr(rt) as u64
            };
            if (value != 0) == nonzero {
                Ok(target)
            } else {
                Ok(next_pc(inst))
            }
        }
        Op::TestBranch {
            rt,
            bit,
            target,
            nonzero,
        } => {
            let set = state.xr(rt) & (1u64 << (bit & 63)) != 0;
            if set == nonzero {
                Ok(target)
            } else {
                Ok(next_pc(inst))
            }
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
            order_before(state, mem, inst);
            let next = exec_load_store(
                state, mem, inst, rt, &addr, size, signed, load, reg64, vector,
            );
            order_after(mem, inst);
            next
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
            let next = exec_pair(state, mem, inst, rt, rt2, &addr, size, load, signed, vector);
            order_after(mem, inst);
            next
        }
        Op::LoadStoreExclusive {
            rt,
            rt2,
            rs,
            rn,
            size,
            load,
            pair,
            acquire,
            release,
            vector,
        } => exec_exclusive(
            state, mem, inst, rt, rt2, rs, rn, size, load, pair, acquire, release, vector,
        ),
        Op::Atomic {
            rs,
            rt,
            rn,
            size,
            op,
            acquire,
            release,
        } => exec_atomic(state, mem, inst, rs, rt, rn, size, op, acquire, release),
        Op::Atomic128 {
            rt,
            rt2,
            rn,
            op,
            acquire,
            release,
        } => exec_atomic128(state, mem, inst, rt, rt2, rn, op, acquire, release),

        Op::System { op: sop } => exec_system(state, mem, inst, sop),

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
        | Op::FpMovImm { .. } => exec_fp(state, inst),

        Op::Simd { word } => {
            let next = exec_simd(state, mem, inst, word);
            order_after(mem, inst);
            next
        }
        // SVE operations are dispatched through sve::exec at the top of this function; this arm
        // keeps the match exhaustive and turns any future unexecuted variant into the documented
        // unimplemented error instead of a panic.
        _ => Err(Trap::Unimplemented {
            pc: inst.addr,
            word: inst.word,
        }),
    }
}

// ---------------------------------------------------------------- SIMD subset

fn simd_vec_mask(q: bool) -> u128 {
    if q { u128::MAX } else { u64::MAX as u128 }
}

fn simd_elem_mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

fn simd_lane(value: u128, width: u32, lane: u32) -> u64 {
    ((value >> (lane * width)) & simd_elem_mask(width) as u128) as u64
}

fn simd_set_lane(value: &mut u128, width: u32, lane: u32, bits: u64) {
    let shift = lane * width;
    let mask = (simd_elem_mask(width) as u128) << shift;
    *value = (*value & !mask) | (((bits as u128) << shift) & mask);
}

fn simd_lanes(q: bool, width: u32) -> u32 {
    (if q { 128 } else { 64 }) / width
}

/// Widening three-register-different operations: SADDL/UADDL, SSUBL/USUBL, SMLAL/UMLAL,
/// SMLSL/UMLSL and SMULL/UMULL (with the "2" variants selected by Q).
fn simd_three_reg_diff(state: &mut CpuState, word: u32) -> bool {
    // 0 Q U 01110 size 1 Rm opcode(4) 00 Rn Rd.
    if (word & 0x9F20_0C00) != 0x0E20_0000 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let unsigned = word & (1 << 29) != 0;
    let size = (word >> 22) & 0x3;
    if size == 3 {
        return false;
    }
    let opcode = (word >> 12) & 0xf;
    if !matches!(opcode, 0x0 | 0x2 | 0x8 | 0xa | 0xc) {
        return false;
    }
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let src_bits = 8u32 << size;
    let dst_bits = src_bits * 2;
    let lanes = 64 / src_bits;
    let mask = simd_elem_mask(src_bits);
    let src_a = if q {
        (state.vr(rn) >> 64) as u64
    } else {
        state.vr(rn) as u64
    };
    let src_b = if q {
        (state.vr(rm) >> 64) as u64
    } else {
        state.vr(rm) as u64
    };
    let accumulate = matches!(opcode, 0x8 | 0xa);
    let mut out = if accumulate { state.vr(rd) } else { 0u128 };
    let mut i = 0;
    while i < lanes {
        let av = (src_a >> (i * src_bits)) & mask;
        let bv = (src_b >> (i * src_bits)) & mask;
        let va = if unsigned {
            i128::from(av)
        } else {
            i128::from(sem::sign_extend(av, src_bits) as i64)
        };
        let vb = if unsigned {
            i128::from(bv)
        } else {
            i128::from(sem::sign_extend(bv, src_bits) as i64)
        };
        let value = match opcode {
            0x0 => va + vb,
            0x2 => va - vb,
            0x8 => {
                let current = simd_lane(out, dst_bits, i);
                i128::from(current) + va * vb
            }
            0xa => {
                let current = simd_lane(out, dst_bits, i);
                i128::from(current) - va * vb
            }
            _ => va * vb,
        };
        simd_set_lane(&mut out, dst_bits, i, value as u64);
        i += 1;
    }
    state.set_vr(rd, out);
    true
}

fn simd_three_same(state: &mut CpuState, word: u32) -> bool {
    // 0 Q U 01110 size 1 Rm opcode 1 Rn Rd. Bit 10 is the fixed one that separates the
    // three-same class from the two-register miscellaneous class, so it must be checked:
    // without it an integer ABS/REV/... word can be executed as a pairwise operation.
    if (word & 0x0F20_0400) != 0x0E20_0400 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let size = (word >> 22) & 0x3;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let opcode = (word >> 11) & 0x1f;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let a = state.vr(rn);
    let b = state.vr(rm);
    let d = state.vr(rd);
    let qmask = simd_vec_mask(q);
    let width = 8u32 << size;
    let emask = simd_elem_mask(width);
    let lanes = simd_lanes(q, width);

    let lane_op = |f: &dyn Fn(u64, u64) -> u64| {
        let mut out = 0u128;
        let mut i = 0;
        while i < lanes {
            let value = f(simd_lane(a, width, i), simd_lane(b, width, i)) & emask;
            simd_set_lane(&mut out, width, i, value);
            i += 1;
        }
        out & qmask
    };

    let result = match (u, opcode) {
        // Logical: size selects AND/BIC/ORR/ORN and EOR/BSL/BIT/BIF.
        (false, 0x03) => {
            (match size {
                0 => a & b,
                1 => a & !b,
                2 => a | b,
                _ => a | !b,
            }) & qmask
        }
        (true, 0x03) => {
            (match size {
                0 => a ^ b,
                1 => (a & d) | (b & !d),
                2 => (d & !b) | (a & b),
                _ => (d & b) | (a & !b),
            }) & qmask
        }
        (false, 0x10) => lane_op(&|x, y| x.wrapping_add(y)),
        (true, 0x10) => lane_op(&|x, y| x.wrapping_sub(y)),
        (false, 0x13) => lane_op(&|x, y| x.wrapping_mul(y)),
        (true, 0x11) => lane_op(&|x, y| if x == y { emask } else { 0 }),
        (false, 0x11) => lane_op(&|x, y| if x & y != 0 { emask } else { 0 }),
        (false, 0x06) => lane_op(&|x, y| {
            if (sem::sign_extend(x, width) as i64) > (sem::sign_extend(y, width) as i64) {
                emask
            } else {
                0
            }
        }),
        (false, 0x07) => lane_op(&|x, y| {
            if (sem::sign_extend(x, width) as i64) >= (sem::sign_extend(y, width) as i64) {
                emask
            } else {
                0
            }
        }),
        (true, 0x06) => lane_op(&|x, y| if x > y { emask } else { 0 }),
        (true, 0x07) => lane_op(&|x, y| if x >= y { emask } else { 0 }),
        // MLA/MLS: integer multiply-accumulate into the destination vector.
        (false, 0x12) | (true, 0x12) => {
            if width == 64 {
                return false;
            }
            let mut out = 0u128;
            let mut i = 0;
            while i < lanes {
                let product = simd_lane(a, width, i).wrapping_mul(simd_lane(b, width, i));
                let current = simd_lane(d, width, i);
                let value = if u {
                    current.wrapping_sub(product)
                } else {
                    current.wrapping_add(product)
                };
                simd_set_lane(&mut out, width, i, value & emask);
                i += 1;
            }
            out & qmask
        }
        // Pairwise operations: ADDP, SMAXP/UMAXP and SMINP/UMINP take adjacent elements of
        // Vn for the low half of Vd and of Vm for the high half.
        (_, 0x14) | (_, 0x15) | (_, 0x17) => {
            if width == 64 && !q {
                return false;
            }
            let half = lanes / 2;
            let mut out = 0u128;
            let mut i = 0;
            while i < lanes {
                let src = if i < half { a } else { b };
                let base = (i % half) * 2;
                let x = simd_lane(src, width, base);
                let y = simd_lane(src, width, base + 1);
                let value = match opcode {
                    0x17 => x.wrapping_add(y),
                    0x14 => {
                        if u {
                            x.max(y)
                        } else {
                            let xs = sem::sign_extend(x, width) as i64;
                            let ys = sem::sign_extend(y, width) as i64;
                            if xs >= ys { x } else { y }
                        }
                    }
                    _ => {
                        if u {
                            x.min(y)
                        } else {
                            let xs = sem::sign_extend(x, width) as i64;
                            let ys = sem::sign_extend(y, width) as i64;
                            if xs <= ys { x } else { y }
                        }
                    }
                };
                simd_set_lane(&mut out, width, i, value & emask);
                i += 1;
            }
            out & qmask
        }
        // SQDMULH/SQRDMULH: signed saturating doubling multiply high (with optional rounding).
        // Only 16- and 32-bit elements exist. Saturation accumulates into FPSR.QC.
        (false, 0x16) | (true, 0x16) => {
            if !matches!(width, 16 | 32) {
                return false;
            }
            let round = u;
            let low = -(1i128 << (width - 1));
            let high = (1i128 << (width - 1)) - 1;
            let saturated = core::cell::Cell::new(false);
            let out = lane_op(&|x, y| {
                let a = sem::sign_extend(x, width) as i64 as i128;
                let b = sem::sign_extend(y, width) as i64 as i128;
                let mut product = 2 * a * b;
                if round {
                    product += 1i128 << (width - 1);
                }
                let mut result = product >> width;
                if result < low {
                    result = low;
                    saturated.set(true);
                }
                if result > high {
                    result = high;
                    saturated.set(true);
                }
                (result as i64) as u64 & emask
            });
            if saturated.get() {
                // FPSR.QC, the cumulative saturation flag.
                state.fpsr |= 1 << 27;
            }
            out
        }
        (false, 0x08) | (true, 0x08) => {
            let signed = !u;
            lane_op(&|x, y| {
                let shift = (y as u8 as i8) as i32;
                if signed {
                    if shift >= width as i32 {
                        0
                    } else if shift >= 0 {
                        (x << shift) & emask
                    } else {
                        let n = (-shift) as u32;
                        if n >= width {
                            if (sem::sign_extend(x, width) as i64) < 0 {
                                emask
                            } else {
                                0
                            }
                        } else if width == 64 {
                            ((x as i64) >> n) as u64 & emask
                        } else {
                            (sem::sign_extend(x, width) >> n) & emask
                        }
                    }
                } else if shift >= width as i32 {
                    0
                } else if shift >= 0 {
                    (x << shift) & emask
                } else {
                    let n = (-shift) as u32;
                    if n >= width { 0 } else { x >> n }
                }
            })
        }
        _ => return false,
    };
    state.set_vr(rd, result & qmask);
    true
}

fn simd_dup(state: &mut CpuState, word: u32) -> bool {
    // DUP (general): 0 Q 0 01110000 imm5 0 001 Rn Rd.
    if (word & 0xBFE0_FC00) != 0x0E00_0C00 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let imm5 = (word >> 16) & 0x1f;
    let width = imm5 * 8;
    if !matches!(width, 8 | 16 | 32 | 64) {
        return false;
    }
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let value = state.xr(rn) & simd_elem_mask(width);
    let lanes = simd_lanes(q, width);
    let mut out = 0u128;
    let mut i = 0;
    while i < lanes {
        simd_set_lane(&mut out, width, i, value);
        i += 1;
    }
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

fn simd_permute(state: &mut CpuState, word: u32) -> bool {
    // Three different: 0 Q U 01110 size 0 Rm opcode Rn Rd.
    if (word & 0x0F20_0000) != 0x0E00_0000 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let size = (word >> 22) & 0x3;
    let opcode = (word >> 12) & 0xf;
    if !matches!(opcode, 1 | 2 | 3 | 5 | 6 | 7) {
        return false;
    }
    let width = 8u32 << size;
    let lanes = simd_lanes(q, width);
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let a = state.vr(rn);
    let b = state.vr(rm);
    let mut out = 0u128;
    let mut i = 0u32;
    while i < lanes {
        let value = match opcode {
            // UZP1 / UZP2: even / odd elements of the concatenation a:b.
            1 => {
                let idx = 2 * i;
                if idx < lanes {
                    simd_lane(a, width, idx)
                } else {
                    simd_lane(b, width, idx - lanes)
                }
            }
            5 => {
                let idx = 2 * i + 1;
                if idx < lanes {
                    simd_lane(a, width, idx)
                } else {
                    simd_lane(b, width, idx - lanes)
                }
            }
            // ZIP1 / ZIP2: interleave the low / high halves.
            3 => {
                if i.is_multiple_of(2) {
                    simd_lane(a, width, i / 2)
                } else {
                    simd_lane(b, width, i / 2)
                }
            }
            7 => {
                if i.is_multiple_of(2) {
                    simd_lane(a, width, lanes / 2 + i / 2)
                } else {
                    simd_lane(b, width, lanes / 2 + i / 2)
                }
            }
            // TRN1 / TRN2: even / odd source elements interleaved.
            2 => {
                if i.is_multiple_of(2) {
                    simd_lane(a, width, i & !1)
                } else {
                    simd_lane(b, width, i & !1)
                }
            }
            _ => {
                if i.is_multiple_of(2) {
                    simd_lane(a, width, (i & !1) + 1)
                } else {
                    simd_lane(b, width, (i & !1) + 1)
                }
            }
        };
        simd_set_lane(&mut out, width, i, value);
        i += 1;
    }
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

/// SSHLL/USHLL/SSHLL2/USHLL2: widen each element and shift left by an immediate.
fn simd_sshll(state: &mut CpuState, word: u32) -> bool {
    let q = word & (1 << 30) != 0;
    let unsigned = word & (1 << 29) != 0;
    let immh = (word >> 19) & 0xf;
    let immb = (word >> 16) & 0x7;
    if immh == 0 || immh & 0x8 != 0 {
        return false;
    }
    let esize = 8u32 << (31 - immh.leading_zeros());
    let immhb = (immh << 3) | immb;
    if immhb < esize || immhb >= 2 * esize {
        return false;
    }
    let shift = immhb - esize;
    let elements = 64 / esize;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    // Q selects the low or high 64-bit half of the source vector.
    let src = if q {
        (state.vr(rn) >> 64) as u64
    } else {
        state.vr(rn) as u64
    };
    let mut out = 0u128;
    let mut i = 0;
    while i < elements {
        let raw = (src >> (i * esize)) & simd_elem_mask(esize);
        let value = if unsigned {
            raw << shift
        } else {
            sem::sign_extend(raw, esize) << shift
        };
        simd_set_lane(&mut out, esize * 2, i, value);
        i += 1;
    }
    state.set_vr(rd, out);
    true
}

/// SHRN/SHRN2/RSHRN/RSHRN2: shift right and narrow, writing the low or high half of Vd.
fn simd_shrn(state: &mut CpuState, word: u32) -> bool {
    let q = word & (1 << 30) != 0;
    let round = ((word >> 11) & 0x1f) == 0x11;
    let immh = (word >> 19) & 0xf;
    let immb = (word >> 16) & 0x7;
    if immh == 0 || immh & 0x8 != 0 {
        return false;
    }
    let dsize = 8u32 << (31 - immh.leading_zeros());
    let immhb = (immh << 3) | immb;
    if immhb >= 2 * dsize {
        return false;
    }
    let shift = 2 * dsize - immhb;
    let elements = 64 / dsize;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let src = state.vr(rn);
    let mut out = state.vr(rd);
    let mut i = 0;
    while i < elements {
        let raw = simd_lane(src, 2 * dsize, i);
        let value = i128::from(sem::sign_extend(raw, 2 * dsize));
        let shifted = if round {
            (value + (1i128 << (shift - 1))) >> shift
        } else {
            value >> shift
        };
        let dest_lane = if q { elements + i } else { i };
        simd_set_lane(&mut out, dsize, dest_lane, shifted as u64);
        i += 1;
    }
    if !q {
        out &= u64::MAX as u128;
    }
    state.set_vr(rd, out);
    true
}

fn simd_shift_imm(state: &mut CpuState, word: u32) -> bool {
    // 0 Q U 01111 0 immh immb opcode 1 Rn Rd.
    if (word & 0x0F80_0400) != 0x0F00_0400 || (word & 0x0078_0000) == 0 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let opcode = (word >> 11) & 0x1f;
    let imm = (word >> 16) & 0x7f;
    let width = if imm >= 64 {
        64
    } else if imm >= 32 {
        32
    } else if imm >= 16 {
        16
    } else {
        8
    };
    if !u && matches!(opcode, 0x10 | 0x11) {
        return simd_shrn(state, word);
    }
    if opcode == 0x14 {
        return simd_sshll(state, word);
    }
    let action = match (u, opcode) {
        (false, 0x0a) => 0, // SHL
        (true, 0x0a) => 1,  // SLI
        (false, 0x00) => 2, // SSHR
        (true, 0x00) => 3,  // USHR
        (true, 0x08) => 4,  // SRI
        _ => return false,
    };
    // SHL/SLI encode the shift as imm - esize; the right shifts encode it as 2*esize - imm.
    let left_shift = matches!(action, 0 | 1);
    let shift = if left_shift {
        if imm < width {
            return false;
        }
        imm - width
    } else {
        if imm < width || imm > 2 * width {
            return false;
        }
        2 * width - imm
    };
    if left_shift && shift >= width {
        return false;
    }
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let src = state.vr(rn);
    let dst = state.vr(rd);
    let lanes = simd_lanes(q, width);
    let emask = simd_elem_mask(width);
    let mut out = 0u128;
    let mut i = 0;
    while i < lanes {
        let s = simd_lane(src, width, i);
        let d = simd_lane(dst, width, i);
        let value = if shift == width {
            // A shift by the full element width is legal for the right shifts: all result bits
            // come from the sign (SSHR/SRI) or are zero (USHR).
            match action {
                2 => {
                    if (sem::sign_extend(s, width) as i64) < 0 {
                        emask
                    } else {
                        0
                    }
                }
                4 => d & emask,
                _ => 0,
            }
        } else {
            match action {
                0 => (s << shift) & emask,
                1 => ((s << shift) | (d & ((1u64 << shift) - 1))) & emask,
                2 => ((sem::sign_extend(s, width) as i64) >> shift) as u64 & emask,
                3 => (s >> shift) & emask,
                _ => {
                    // SRI keeps the top shift bits of Vd and inserts the logically shifted
                    // source below them.
                    let keep = width - shift;
                    let field = if keep >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << keep) - 1
                    };
                    ((d & emask & !field) | ((s >> shift) & field)) & emask
                }
            }
        };
        simd_set_lane(&mut out, width, i, value);
        i += 1;
    }
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

// ------------------------------------------------- scalar FP estimates and JSCVT

/// FRECPE/FRSQRTE share one encoding shape for scalars and vectors. The mask ignores the format
/// bit (22) and the vector Q bit (30), so one comparison per operation covers single/double and
/// 64/128-bit vectors.
const SIMD_ESTIMATE_MASK: u32 = 0xBFBF_FC00;

/// RecipEstimate over a 9-bit fixed-point value; see the Arm `RecipEstimate` pseudocode.
fn recip_estimate_scaled(scaled: u32) -> u32 {
    let a = scaled * 2 + 1;
    let b = (1u32 << 19) / a;
    b.div_ceil(2)
}

/// RecipSqrtEstimate over a 9-bit fixed-point value.
fn recip_sqrt_estimate_scaled(mut a: u32) -> u32 {
    if a < 256 {
        a = a * 2 + 1;
    } else {
        a = (a >> 1) << 1;
        a = (a + 1) * 2;
    }
    let mut b = 512u32;
    while (a as u64) * ((b + 1) as u64) * ((b + 1) as u64) < (1u64 << 28) {
        b += 1;
    }
    b.div_ceil(2)
}

/// FPRecipEstimate for binary16 (FRECPE Hd, Hn).
///
/// rox-softfloat's generic estimate works in a 52-bit normalised fraction and hard-codes the
/// single/double exponent fix-ups, so the H format needs its own copy of the same pseudocode
/// with Bias = 15. The result is exact per the Arm table arithmetic, not a host reciprocal.
fn f16_recip_estimate(bits: u16, env: FpEnv) -> (u16, FpFlags) {
    let mut flags = FpFlags::empty();
    let sign = bits >> 15 & 1;
    let mut bits = bits;
    if env.fz16 && (bits >> 10) & 0x1f == 0 && bits & 0x3ff != 0 {
        // Flush the subnormal input to zero first; the zero case below then produces the
        // signed infinity and the DivideByZero flag, exactly like the generic estimate.
        bits = sign << 15;
        flags |= FpFlags::IDC;
    }
    let f16 = F16::from_bits(bits);
    if f16.is_nan() {
        let (result, extra) = f16.add(f16, env);
        return (result.to_bits(), flags.union(extra));
    }
    if f16.is_inf() {
        return (sign << 15, flags);
    }
    if f16.is_zero() {
        return ((sign << 15) | 0x7c00, flags.union(FpFlags::DZC));
    }
    let raw_exp = ((bits >> 10) & 0x1f) as i32;
    let frac = bits & 0x3ff;
    // The overflow/underflow decisions use the *unbiased, normalised* exponent: a subnormal
    // operand is below 2^-15 and the raw exponent field alone (zero) would hide that.
    let true_exp = if raw_exp == 0 && frac != 0 {
        -15 - (frac.leading_zeros() as i32 - 6)
    } else {
        raw_exp - 15
    };
    let mut fraction = u64::from(frac) << 42;
    let mut exp = raw_exp;
    if exp == 0 {
        if fraction & (1u64 << 51) == 0 {
            exp = -1;
            fraction = (fraction << 2) & ((1u64 << 52) - 1);
        } else {
            fraction = (fraction << 1) & ((1u64 << 52) - 1);
        }
    }
    if true_exp < -16 {
        let to_inf = match env.rm {
            RoundingMode::NearestEven => true,
            RoundingMode::TowardPositive => sign == 0,
            RoundingMode::TowardNegative => sign != 0,
            RoundingMode::TowardZero | RoundingMode::Odd => false,
        };
        let value = if to_inf {
            (sign << 15) | 0x7c00
        } else {
            (sign << 15) | 0x7bff
        };
        return (value, flags.union(FpFlags::OFC).union(FpFlags::IXC));
    }
    // With FZ16 an estimate that would be subnormal is flushed.
    if env.fz16 && true_exp >= 14 {
        return (sign << 15, flags.union(FpFlags::UFC));
    }
    let scaled = (256 + (fraction >> 44)) as u32;
    let estimate = recip_estimate_scaled(scaled);
    let mut result_exp = 29 - exp;
    let mut frac_out = ((estimate & 0xff) as u64) << 44;
    if result_exp == 0 {
        frac_out = (1u64 << 51) | (frac_out >> 1);
    } else if result_exp == -1 {
        frac_out = (1u64 << 50) | (frac_out >> 2);
        result_exp = 0;
    }
    let frac_field = frac_out >> 42;
    (
        (sign << 15) | (((result_exp as u64) & 0x1f) as u16) << 10 | (frac_field as u16),
        flags,
    )
}

/// FPRSqrtEstimate for binary16 (FRSQRTE Hd, Hn).
fn f16_rsqrt_estimate(bits: u16, env: FpEnv) -> (u16, FpFlags) {
    let mut flags = FpFlags::empty();
    let mut bits = bits;
    if env.fz16 && (bits >> 10) & 0x1f == 0 && bits & 0x3ff != 0 {
        bits &= 0x8000;
        flags |= FpFlags::IDC;
    }
    let f16 = F16::from_bits(bits);
    if f16.is_nan() {
        let (result, extra) = f16.add(f16, env);
        return (result.to_bits(), flags.union(extra));
    }
    if f16.is_zero() {
        return ((bits & 0x8000) | 0x7c00, flags.union(FpFlags::DZC));
    }
    if f16.is_sign_negative() {
        return (0x7e00, flags.union(FpFlags::IOC));
    }
    if f16.is_inf() {
        return (0, flags);
    }
    let mut fraction = u64::from(bits & 0x3ff) << 42;
    let mut exp = ((bits >> 10) & 0x1f) as i32;
    if exp == 0 {
        let mut steps = 0;
        while fraction & (1u64 << 51) == 0 && steps < 51 {
            fraction = (fraction << 1) & ((1u64 << 52) - 1);
            exp -= 1;
            steps += 1;
        }
        fraction = (fraction << 1) & ((1u64 << 52) - 1);
    }
    let scaled = if exp & 1 == 0 {
        (256 + (fraction >> 44)) as u32
    } else {
        (128 + (fraction >> 45)) as u32
    };
    let estimate = recip_sqrt_estimate_scaled(scaled);
    let result_exp = (44 - exp).div_euclid(2);
    let frac_field = (((estimate & 0xff) as u64) << 44) >> 42;
    (
        (((result_exp as u64) & 0x1f) as u16) << 10 | (frac_field as u16),
        flags,
    )
}

/// Execute scalar or vector FRECPE/FRSQRTE from the raw word.
///
/// These arrive as Op::Simd because the decoder does not give them structured variants (scalar
/// FRECPE sits in the vector encoding space). The estimates are exact Arm pseudo-code, not host
/// reciprocals; see rox-softfloat's estimate module.
fn simd_estimate(state: &mut CpuState, word: u32) -> bool {
    let key = word & SIMD_ESTIMATE_MASK;
    let (vector, rsqrt, is_half) = match key {
        0x1EA1_D800 => (false, false, false),
        0x3EA1_D800 => (false, true, false),
        0x0EA1_D800 => (true, false, false),
        0x2EA1_D800 => (true, true, false),
        // Binary16 estimates are a separate encoding group (`0x...F9D800`): the H forms
        // move the format bit into the opcode field.
        0x1EB9_D800 => (false, false, true),
        0x3EB9_D800 => (false, true, true),
        0x0EB9_D800 => (true, false, true),
        0x2EB9_D800 => (true, true, true),
        _ => return false,
    };
    let rd = (word & 0x1f) as Reg;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let env = fp_env(state);
    let is_double = word & (1 << 22) != 0;
    if is_half {
        let q = word & (1 << 30) != 0;
        if !vector {
            let (bits, flags) = if rsqrt {
                f16_rsqrt_estimate(simd_lane(state.vr(rn), 16, 0) as u16, env)
            } else {
                f16_recip_estimate(simd_lane(state.vr(rn), 16, 0) as u16, env)
            };
            fpsr_insert(state, flags);
            state.set_vr(rd, u128::from(bits));
            return true;
        }
        let lanes = simd_lanes(q, 16);
        let mut out = 0u128;
        let mut flags = FpFlags::empty();
        let mut lane = 0;
        while lane < lanes {
            let element = simd_lane(state.vr(rn), 16, lane) as u16;
            let (bits, extra) = if rsqrt {
                f16_rsqrt_estimate(element, env)
            } else {
                f16_recip_estimate(element, env)
            };
            flags = flags.union(extra);
            simd_set_lane(&mut out, 16, lane, u64::from(bits));
            lane += 1;
        }
        fpsr_insert(state, flags);
        state.set_vr(rd, out & simd_vec_mask(q));
        return true;
    }
    if !vector {
        let (bits, flags) = if is_double {
            let (value, flags) = if rsqrt {
                f64_of(state, rn).rsqrt_estimate(env)
            } else {
                f64_of(state, rn).recip_estimate(env)
            };
            (u128::from(value.to_bits()), flags)
        } else {
            let (value, flags) = if rsqrt {
                f32_of(state, rn).rsqrt_estimate(env)
            } else {
                f32_of(state, rn).recip_estimate(env)
            };
            (u128::from(value.to_bits()), flags)
        };
        fpsr_insert(state, flags);
        state.set_vr(rd, bits);
        return true;
    }

    let q = word & (1 << 30) != 0;
    let width = if is_double { 64 } else { 32 };
    let lanes = simd_lanes(q, width);
    let mut out = 0u128;
    let mut flags = FpFlags::empty();
    let mut lane = 0;
    while lane < lanes {
        let (bits, extra) = if is_double {
            let src = simd_lane(state.vr(rn), width, lane);
            let value = F64::from_bits(src);
            let (result, extra) = if rsqrt {
                value.rsqrt_estimate(env)
            } else {
                value.recip_estimate(env)
            };
            (result.to_bits(), extra)
        } else {
            let src = simd_lane(state.vr(rn), width, lane) as u32;
            let value = F32::from_bits(src);
            let (result, extra) = if rsqrt {
                value.rsqrt_estimate(env)
            } else {
                value.recip_estimate(env)
            };
            (u64::from(result.to_bits()), extra)
        };
        flags = flags.union(extra);
        simd_set_lane(&mut out, width, lane, bits);
        lane += 1;
    }
    fpsr_insert(state, flags);
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

/// The low 32 bits of the exact truncated integer value of a finite binary64, computed from the
/// encoding so that magnitudes at or above 2^63 (which do not fit any integer type) are exact.
fn js_to_int32_bits(bits: u64) -> u32 {
    let neg = bits >> 63 != 0;
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let m = if exp_field == 0 {
        frac
    } else {
        frac | (1u64 << 52)
    };
    if m == 0 {
        return 0;
    }
    let shift = exp_field - 1023 - 52;
    let magnitude = if shift >= 0 {
        if shift >= 32 {
            0
        } else {
            (u128::from(m) << shift) as u32
        }
    } else {
        let sh = (-shift) as u32;
        if sh >= 64 { 0 } else { (m >> sh) as u32 }
    };
    if neg {
        magnitude.wrapping_neg()
    } else {
        magnitude
    }
}

/// FJCVTZS (FEAT_JSCVT): JavaScript ToInt32 of a binary64, with Invalid Operation for NaN,
/// infinities and values outside the signed 32-bit range. Out-of-range finite results are the
/// low 32 bits of the exact truncated value, as the architecture specifies.
fn simd_fjcvtzs(state: &mut CpuState, word: u32) -> bool {
    if word & 0xFFFF_FC00 != 0x1E7E_0000 {
        return false;
    }
    let rd = (word & 0x1f) as Reg;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let env = fp_env(state);
    let value = f64_of(state, rn);
    // NaN and infinities convert to zero with Invalid Operation (reference behaviour checked
    // against qemu-aarch64 8.2.2: it is not 0x80000000, which only the true out-of-range
    // finite cases produce when their low 32 bits happen to be 0x80000000).
    let (result, flags) = if value.is_nan() || value.is_inf() {
        (0, FpFlags::IOC)
    } else {
        // 2^31 as a binary64, and its negation.
        let two31 = F64::from_bits(0x41E0_0000_0000_0000);
        let neg_two31 = F64::from_bits(0x41E0_0000_0000_0000 ^ (1u64 << 63));
        let (hi, f1) = value.compare(two31, env);
        let (lo, f2) = value.compare(neg_two31, env);
        let flags = f1.union(f2);
        let too_high = matches!(hi, Some(Ordering::Greater | Ordering::Equal));
        let too_low = matches!(lo, Some(Ordering::Less));
        if too_high || too_low {
            (
                u64::from(js_to_int32_bits(value.to_bits())),
                flags.union(FpFlags::IOC),
            )
        } else {
            let (truncated, extra) = value.to_i32(IntRound::TowardZero, env);
            (u64::from(truncated as u32), flags.union(extra))
        }
    };
    fpsr_insert(state, flags);
    wb(state, rd, result, false);
    true
}

// ---------------------------------------------------------------- NEON additions

/// Expand an Advanced SIMD modified immediate exactly as AdvSIMDExpandImm does, including the
/// MOVI 64-bit immediate forms (cmode 111x with op=1) and the MVNI complement for every other
/// op=1 form. The returned value is the 64-bit lane pattern.
fn simd_expand_imm(op: bool, cmode: u8, imm8: u8) -> u64 {
    let mut imm = u64::from(imm8);
    match cmode {
        0 | 1 => {}
        2 | 3 => imm <<= 8,
        4 | 5 => imm <<= 16,
        6 | 7 => imm <<= 24,
        8 | 9 => imm |= imm << 16,
        10 | 11 => imm = (imm << 8) | (imm << 24),
        12 => imm = (imm << 8) | 0xff,
        13 => imm = (imm << 16) | 0xffff,
        14 => {
            if op {
                // MOVI Vd.2D, #imm: one bit per byte.
                let mut out = 0u64;
                let mut bit = 0u32;
                while bit < 8 {
                    if imm8 & (1 << bit) != 0 {
                        out |= 0xffu64 << (bit * 8);
                    }
                    bit += 1;
                }
                return out;
            }
            imm |= (imm << 8) | (imm << 16) | (imm << 24);
        }
        _ => {
            if op {
                // MOVI Vd.2D, #imm: a 64-bit floating-point bit pattern.
                let mut out = (imm & 0x3f) << 48;
                if imm8 & 0x80 != 0 {
                    out |= 1 << 63;
                }
                out |= if imm8 & 0x40 != 0 {
                    0x3fc0_0000_0000_0000
                } else {
                    0x4000_0000_0000_0000
                };
                return out;
            }
            imm = ((imm & 0x80) << 24)
                | ((imm & 0x3f) << 19)
                | if imm & 0x40 != 0 { 0x1f << 25 } else { 1 << 30 };
        }
    }
    let imm32 = if op { !(imm as u32) } else { imm as u32 };
    u64::from(imm32) * 0x1_0000_0001
}

/// LD1-LD4/ST1-ST4 (single structure): one element of one to four consecutive vector
/// registers, with optional post-index.
///
/// The encoding has no structured variant in rox-a64, so this decodes the raw word:
/// `0 Q 0011010 L R 00000 opcode S size Rn Rt` (no offset) and `0 Q 0011011 L R Rm opcode S
/// size Rn Rt` (post-index). The structure count is `opcode<0>:R + 1`, the lane index is
/// spread over Q:S:size in the architectural way, and the replicate forms (opcode 11x) are
/// left to `simd_ldst_replicate`.
fn simd_ldst_single(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    word: u32,
) -> Result<bool, Trap> {
    if (word & 0xBF00_0000) != 0x0D00_0000 {
        return Ok(false);
    }
    let post = word & (1 << 23) != 0;
    let rm = ((word >> 16) & 0x1f) as Reg;
    if !post && rm != 0 {
        return Ok(false);
    }
    let q = word & (1 << 30) != 0;
    let load = word & (1 << 22) != 0;
    let r = (word >> 21) & 1;
    let opcode = (word >> 13) & 0x7;
    let s = (word >> 12) & 1;
    let size = (word >> 10) & 0x3;
    let selem = (((opcode & 1) << 1) | r) + 1;
    let (esize, index) = match opcode >> 1 {
        0 => (8u32, (u32::from(q) << 3) | (s << 2) | size),
        1 => {
            if size & 1 != 0 {
                return Ok(false);
            }
            (16, (u32::from(q) << 2) | (s << 1) | (size >> 1))
        }
        2 => match (size, s) {
            (0, _) => (32, (u32::from(q) << 1) | s),
            (1, 0) => (64, u32::from(q)),
            _ => return Ok(false),
        },
        _ => return Ok(false),
    };
    let rt = (word & 0x1f) as Reg;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let addr = state.xr_sp(rn);
    let bytes = (esize / 8) as u8;
    if load {
        // Read every element before writing any register, so a fault leaves them unchanged.
        let mut values = [0u64; 4];
        for (i, value) in values.iter_mut().enumerate().take(selem as usize) {
            *value = read_value(mem, addr.wrapping_add(i as u64 * u64::from(bytes)), bytes)?;
        }
        for (i, value) in values.iter().enumerate().take(selem as usize) {
            let reg = ((u32::from(rt) + i as u32) % 32) as Reg;
            // The whole 128-bit register is read and written back: Q only selects the lane,
            // so a lane load with Q = 0 keeps the upper half.
            let mut out = state.vr(reg);
            simd_set_lane(&mut out, esize, index, *value);
            state.set_vr(reg, out);
        }
    } else {
        for i in 0..selem {
            let a = addr.wrapping_add(u64::from(i) * u64::from(bytes));
            mem.read(a, &mut [0u8; 8][..bytes as usize])
                .map_err(|error| mem_trap(a, error))?;
        }
        for i in 0..selem {
            let reg = ((u32::from(rt) + i) % 32) as Reg;
            let lane = simd_lane(state.vr(reg), esize, index);
            write_value(
                mem,
                addr.wrapping_add(u64::from(i) * u64::from(bytes)),
                bytes,
                lane,
            )?;
        }
    }
    // Post-index by the transfer size (Rm == 31) or by Xm.
    if post {
        let step = if rm == 31 {
            u64::from(selem) * u64::from(bytes)
        } else {
            state.xr(rm)
        };
        state.set_xr_sp(rn, addr.wrapping_add(step));
    }
    let _ = inst;
    Ok(true)
}

/// LD1-LD4 / ST1-ST4 (multiple structures): one to four vector registers loaded or stored as
/// consecutive elements, with the LDn forms de-interleaving n registers. Post-index by #imm or
/// by Xm is supported. 0x0C/0x4C words reach here now that the decoder routes them to Op::Simd.
fn simd_ldst_multiple(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    word: u32,
) -> Result<bool, Trap> {
    // 0 Q 001100 L R 00000 opcode size Rn Rt (Rm at 20:16; bit 23 marks post-index).
    if (word & 0xBF20_0000) != 0x0C00_0000 {
        return Ok(false);
    }
    let q = word & (1 << 30) != 0;
    let load = word & (1 << 22) != 0;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let opcode = (word >> 12) & 0xf;
    let size = (word >> 10) & 0x3;
    let (count, interleave) = match opcode {
        0x0 => (4u32, 4u32),
        0x2 => (4, 1),
        0x4 => (3, 3),
        0x6 => (3, 1),
        0x7 => (1, 1),
        0x8 => (2, 2),
        0xa => (2, 1),
        _ => return Ok(false),
    };
    // `.1D` is reserved only for the interleaving LD2/LD3/LD4 forms; the multi-register
    // LD1/ST1 accept it.
    if size == 3 && !q && interleave != 1 {
        return Ok(false);
    }
    let esize = 8u32 << size;
    let lanes = if q { 128 / esize } else { 64 / esize };
    let total_elements = (count * lanes) as usize;
    let total_bytes = u64::from(count) * if q { 16 } else { 8 };
    let rt = (word & 0x1f) as Reg;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let addr = state.xr_sp(rn);
    let mut elements = [0u64; 64];

    if load {
        // Read everything first so a fault leaves the register file untouched.
        let mut index = 0;
        while index < total_elements {
            let at = addr.wrapping_add((index as u64) * u64::from(esize / 8));
            elements[index] = read_value(mem, at, (esize / 8) as u8)?;
            index += 1;
        }
        let mut r = 0;
        while r < count {
            let reg = ((u32::from(rt) + r) % 32) as Reg;
            let mut out = 0u128;
            let mut e = 0;
            while e < lanes {
                let source = if interleave == 1 {
                    (r * lanes + e) as usize
                } else {
                    (e * count + r) as usize
                };
                simd_set_lane(&mut out, esize, e, elements[source]);
                e += 1;
            }
            if !q {
                out &= u64::MAX as u128;
            }
            state.set_vr(reg, out);
            r += 1;
        }
    } else {
        // Stage the source registers and prove every destination byte is accessible before
        // writing, so a fault cannot leave a partially written structure.
        let mut r = 0;
        while r < count {
            let reg = ((u32::from(rt) + r) % 32) as Reg;
            let mut e = 0;
            while e < lanes {
                let target = if interleave == 1 {
                    (r * lanes + e) as usize
                } else {
                    (e * count + r) as usize
                };
                elements[target] = simd_lane(state.vr(reg), esize, e);
                e += 1;
            }
            r += 1;
        }
        let mut index = 0;
        while index < total_elements {
            let at = addr.wrapping_add((index as u64) * u64::from(esize / 8));
            probe(mem, at, (esize / 8) as u8)?;
            index += 1;
        }
        let mut index = 0;
        while index < total_elements {
            let at = addr.wrapping_add((index as u64) * u64::from(esize / 8));
            write_value(mem, at, (esize / 8) as u8, elements[index])?;
            index += 1;
        }
    }

    let updated = if rm == 0 && word & (1 << 23) == 0 {
        None
    } else if rm == 31 {
        Some(addr.wrapping_add(total_bytes))
    } else {
        Some(addr.wrapping_add(state.xr(rm)))
    };
    if let Some(value) = updated {
        state.set_xr_sp(rn, value);
    }
    let _ = inst;
    Ok(true)
}

/// TBL/TBX: byte-wise lookup in one to four consecutive 16-byte table registers.
/// EXT: extract 8 or 16 bytes from the 256-bit concatenation Vm:Vn at a byte offset.
///
/// For Q=0 the concatenation is the low 64 bits of each source, so the Vm contribution must be
/// shifted within the 64-bit result rather than discarded.
fn simd_ext(state: &mut CpuState, word: u32) -> bool {
    // 0 Q 101110 op2=00 0 Rm 0 imm4 0 Rn Rd.
    if (word & 0xBFE0_8400) != 0x2E00_0000 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let imm4 = (word >> 11) & 0xf;
    let shift = imm4 * 8;
    if !q && shift >= 64 {
        return false;
    }
    let vn = state.vr(rn);
    let vm = state.vr(rm);
    let result = if q {
        if shift == 0 {
            vn
        } else {
            (vn >> shift) | (vm << (128 - shift))
        }
    } else if shift == 0 {
        vn & u64::MAX as u128
    } else {
        let combined = (u128::from(vm as u64) << 64) | u128::from(vn as u64);
        (combined >> shift) as u64 as u128
    };
    state.set_vr(rd, result);
    true
}

/// UMOV/SMOV: move a vector element to a general-purpose register, zero- or sign-extended.
fn simd_mov_from_vec(state: &mut CpuState, word: u32) -> bool {
    if (word & 0xBFE0_0000) != 0x0E00_0000 {
        return false;
    }
    let sel = (word >> 10) & 0x3f;
    let unsigned = sel == 0x0f;
    let sign_extend = sel == 0x0b;
    if !unsigned && !sign_extend {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let imm5 = (word >> 16) & 0x1f;
    if imm5 == 0 {
        return false;
    }
    let tz = imm5.trailing_zeros();
    if tz >= 4 {
        return false;
    }
    let esize = 8u32 << tz;
    let index = imm5 >> (tz + 1);
    if index >= 128 / esize {
        return false;
    }
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let raw = simd_lane(state.vr(rn), esize, index);
    if unsigned {
        if (q && esize != 64) || (!q && esize == 64) {
            return false;
        }
        if rd == 31 {
            return true;
        }
        if q {
            state.set_xr(rd, raw);
        } else {
            state.set_wr(rd, raw as u32);
        }
    } else if q {
        if esize == 64 || rd == 31 {
            return esize != 64;
        }
        state.set_xr(rd, sem::sign_extend(raw, esize));
    } else {
        if esize > 16 || rd == 31 {
            return esize <= 16;
        }
        state.set_wr(rd, sem::sign_extend(raw, esize) as u32);
    }
    true
}

fn simd_tbl(state: &mut CpuState, word: u32) -> bool {
    // 0 Q 001110 op2=00 0 Rm 0 len op 00 Rn Rd.
    // TBL/TBX: bits 15,12,11,10 select the family; bits 14:13 encode the table length.
    let masked = word & 0xBFE0_9C00;
    if masked != 0x0E00_0000 && masked != 0x0E00_1000 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let is_tbx = word & (1 << 12) != 0;
    let table_len = (((word >> 13) & 0x3) + 1) << 4;
    let bytes = if q { 16u32 } else { 8 };
    let mut out = if is_tbx { state.vr(rd) } else { 0u128 };
    let mut i = 0;
    while i < bytes {
        let index = simd_lane(state.vr(rm), 8, i) as u32;
        if index < table_len {
            let reg = ((u32::from(rn) + (index >> 4)) % 32) as Reg;
            let value = simd_lane(state.vr(reg), 8, index & 0xf);
            simd_set_lane(&mut out, 8, i, value);
        } else if !is_tbx {
            simd_set_lane(&mut out, 8, i, 0);
        }
        i += 1;
    }
    if !q {
        out &= u64::MAX as u128;
    }
    state.set_vr(rd, out);
    true
}

/// CNT (byte population count) and ADDV (add across vector lanes).
fn simd_cnt_addv(state: &mut CpuState, word: u32) -> bool {
    let group = word & 0x9F3E_0C00;
    let size = (word >> 22) & 0x3;
    let opcode = (word >> 12) & 0x1f;
    let q = word & (1 << 30) != 0;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;

    // CNT: 0 Q 0 01110 00 10000 00101 10 Rn Rd.
    if group == 0x0E20_0800 && size == 0 && opcode == 0x05 && word & (1 << 29) == 0 {
        let bytes = if q { 16 } else { 8 };
        let mut out = 0u128;
        let mut i = 0;
        while i < bytes {
            let value = u64::from(simd_lane(state.vr(rn), 8, i).count_ones());
            simd_set_lane(&mut out, 8, i, value);
            i += 1;
        }
        if !q {
            out &= u64::MAX as u128;
        }
        state.set_vr(rd, out);
        return true;
    }

    // CMGT/CMGE/CMEQ/CMLE/CMLT (zero): opcodes 0x8, 0x9 and 0xa of the same group.
    if group == 0x0E20_0800 && matches!(opcode, 0x8..=0xa) {
        let unsigned_ge = word & (1 << 29) != 0;
        if (opcode == 0xa && unsigned_ge) || (size == 3 && !q) {
            return false;
        }
        let width = 8u32 << size;
        let lanes = simd_lanes(q, width);
        let mut out = 0u128;
        let mut i = 0;
        while i < lanes {
            let raw = simd_lane(state.vr(rn), width, i);
            let signed = sem::sign_extend(raw, width) as i64;
            let set = match (opcode, unsigned_ge) {
                (0x8, false) => signed > 0,
                (0x8, true) => signed >= 0,
                (0x9, false) => raw == 0,
                (0x9, true) => signed <= 0,
                _ => signed < 0,
            };
            simd_set_lane(
                &mut out,
                width,
                i,
                if set { simd_elem_mask(width) } else { 0 },
            );
            i += 1;
        }
        if !q {
            out &= u64::MAX as u128;
        }
        state.set_vr(rd, out);
        return true;
    }

    // ADDV: 0 Q 0 01110 size 1 10000 11011 10 Rn Rd.
    if group == 0x0E30_0800 && opcode == 0x1b {
        if size == 3 || (size == 2 && !q) {
            return false;
        }
        let width = 8u32 << size;
        let lanes = simd_lanes(q, width);
        let mut sum = 0u64;
        let mut i = 0;
        while i < lanes {
            sum = sum.wrapping_add(simd_lane(state.vr(rn), width, i));
            i += 1;
        }
        let mut out = 0u128;
        simd_set_lane(&mut out, width, 0, sum & simd_elem_mask(width));
        state.set_vr(rd, out);
        return true;
    }
    false
}

/// SDOT/UDOT (FEAT_DotProd): four byte products accumulated into each 32-bit lane.
fn simd_dot(state: &mut CpuState, word: u32) -> bool {
    // 0 Q U 01110 size 0 Rm 1001 01 Rn Rd, with size == 10.
    if (word & 0x9F20_8400) != 0x0E00_8400 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let unsigned = word & (1 << 29) != 0;
    let size = (word >> 22) & 0x3;
    let opcode = (word >> 11) & 0xf;
    if size != 2 || opcode != 2 {
        return false;
    }
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let lanes = if q { 4 } else { 2 };
    let a = state.vr(rn);
    let b = state.vr(rm);
    let mut d = state.vr(rd);
    let mut lane = 0;
    while lane < lanes {
        let mut sum = 0u32;
        let mut k = 0;
        while k < 4 {
            let offset = lane * 4 + k;
            let av = simd_lane(a, 8, offset);
            let bv = simd_lane(b, 8, offset);
            let product = if unsigned {
                (av as u32).wrapping_mul(bv as u32)
            } else {
                ((av as u8 as i8) as i32).wrapping_mul((bv as u8 as i8) as i32) as u32
            };
            sum = sum.wrapping_add(product);
            k += 1;
        }
        let value = simd_lane(d, 32, lane) as u32;
        simd_set_lane(&mut d, 32, lane, u64::from(value.wrapping_add(sum)));
        lane += 1;
    }
    if !q {
        d &= u64::MAX as u128;
    }
    state.set_vr(rd, d);
    true
}

/// The Advanced SIMD encodings that stay legal in streaming mode without FEAT_SME_FA64.
///
/// These are the entries qemu 8.2.2's `target/arm/tcg/sme-fa64.decode` marks `OK` inside the
/// SIMD encoding space: the element-zero SMOV/UMOV moves (which use `CheckFPEnabled()`), and
/// the scalar FMULX/FRECPS/FRSQRTS and FRECPE/FRSQRTE/FRECPX forms.  Every other
/// `Op::Simd` instruction calls `CheckFPAdvSIMDEnabled()` and is undefined while
/// PSTATE.SM = 1 and FA64 is disabled; QEMU's table was verified against
/// binutils 2.42 encodings for each family.
const SIMD_FA64_ALLOWED: &[(u32, u32)] = &[
    (0xbfff_fc00, 0x0e01_2c00), // SMOV W|Xd, Vn.B[0]
    (0xbfff_fc00, 0x0e02_2c00), // SMOV W|Xd, Vn.H[0]
    (0xffff_fc00, 0x4e04_2c00), // SMOV Xd, Vn.S[0]
    (0xffff_fc00, 0x0e01_3c00), // UMOV Wd, Vn.B[0]
    (0xffff_fc00, 0x0e02_3c00), // UMOV Wd, Vn.H[0]
    (0xffff_fc00, 0x0e04_3c00), // UMOV Wd, Vn.S[0]
    (0xffff_fc00, 0x4e08_3c00), // UMOV Xd, Vn.D[0]
    (0xff20_dc00, 0x5e20_dc00), // FMULX/FRECPS/FRSQRTS (scalar)
    (0xff60_dc00, 0x5e40_1c00), // FMULX/FRECPS/FRSQRTS (scalar, FP16)
    (0xdfbf_dc00, 0x5ea1_d800), // FRECPE/FRSQRTE/FRECPX (scalar)
    (0xdfff_dc00, 0x5ef9_d800), // FRECPE/FRSQRTE/FRECPX (scalar, FP16)
];

fn simd_allowed_without_fa64(word: u32) -> bool {
    SIMD_FA64_ALLOWED
        .iter()
        .any(|(mask, value)| word & mask == *value)
}

fn exec_simd(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    word: u32,
) -> Result<u64, Trap> {
    // FMOV (general), D lane: 0 0 0 11110 0 0 01110000 0 0 imm5 001111 Rn Rd.
    // Q=0 selects the top half of the 64-bit view, i.e. d[1].
    if (word & 0xFFFF_FC00) == 0x9EAF_0000 {
        let rd = (word & 0x1f) as Reg;
        let rn = ((word >> 5) & 0x1f) as Reg;
        let low = state.vr(rd) & 0xffff_ffff_ffff_ffff;
        state.set_vr(rd, low | ((state.xr(rn) as u128) << 64));
        return Ok(next_pc(inst));
    }
    // FMOV (general), high D lane to GPR: fmov Xd, vN.d[1].
    if (word & 0xFFFF_FC00) == 0x9EAE_0000 {
        let rd = (word & 0x1f) as Reg;
        let rn = ((word >> 5) & 0x1f) as Reg;
        if rd != 31 {
            state.set_xr(rd, (state.vr(rn) >> 64) as u64);
        }
        return Ok(next_pc(inst));
    }
    // INS (general): insert a GPR into a vector lane.
    if (word & 0xBFE0_FC00) == 0x0E00_1C00 {
        let q = word & (1 << 30) != 0;
        let rd = (word & 0x1f) as Reg;
        let rn = ((word >> 5) & 0x1f) as Reg;
        let imm5 = (word >> 16) & 0x1f;
        let size = imm5.trailing_zeros();
        let esize = 8u32 << size;
        let index = imm5 >> (size + 1);
        let mut out = state.vr(rd);
        simd_set_lane(&mut out, esize, index, state.xr(rn));
        if !q {
            out &= u64::MAX as u128;
        }
        state.set_vr(rd, out);
        return Ok(next_pc(inst));
    }
    // INS (element): copy one vector lane to another, 0 Q 1 01110000 0 0 imm5 0 imm4 1 Rn Rd.
    if (word & 0xBFE0_8400) == 0x2E00_0400 {
        let q = word & (1 << 30) != 0;
        let rd = (word & 0x1f) as Reg;
        let rn = ((word >> 5) & 0x1f) as Reg;
        let imm5 = (word >> 16) & 0x1f;
        let imm4 = (word >> 11) & 0xf;
        if imm5 != 0 {
            let size = imm5.trailing_zeros();
            let esize = 8u32 << size;
            let dst = imm5 >> (size + 1);
            let src = imm4 >> size;
            let bits = (state.vr(rn) >> (src * esize)) as u64;
            let mut out = state.vr(rd);
            simd_set_lane(&mut out, esize, dst, bits);
            if !q {
                out &= u64::MAX as u128;
            }
            state.set_vr(rd, out);
            return Ok(next_pc(inst));
        }
    }
    if simd_ext(state, word) {
        return Ok(next_pc(inst));
    }
    // Scalar/vector FP estimates and FJCVTZS live in the vector encoding space.
    if simd_estimate(state, word) || simd_fjcvtzs(state, word) {
        return Ok(next_pc(inst));
    }
    // The FP pairwise group shares the three-different encoding space with the integer
    // families and the permutes, so it has to run before either of them can claim the word.
    if simd_fp::fp_pairwise(state, word) {
        return Ok(next_pc(inst));
    }
    // The integer families the earlier slices left out: three same, two-register misc,
    // three different, shifts by immediate, across lanes, by element, copy and the
    // replicate structure loads.
    if simd_int::simd_int(state, word) {
        return Ok(next_pc(inst));
    }
    // Advanced SIMD floating point: three-same, two-register miscellaneous, fixed-point VCVT.
    if simd_fp::simd_fp(state, word) {
        return Ok(next_pc(inst));
    }
    // Advanced SIMD modified immediate: 0 Q op 0 1111 0000 0 abc cmode 0 1 defgh Rd.
    if (word & 0x1F00_0000) == 0x0F00_0000 && (word & 0x00F8_0000) == 0 && (word & 0x0000_0400) != 0
    {
        let q = word & (1 << 30) != 0;
        let op = word & (1 << 29) != 0;
        let rd = (word & 0x1f) as Reg;
        let cmode = ((word >> 12) & 0xf) as u8;
        let imm8 = ((((word >> 16) & 0x7) << 5) | ((word >> 5) & 0x1f)) as u8;
        // cmode 1111 is FMOV (vector, immediate), not MOVI/ORR: bit 11 selects the binary16
        // form (FEAT_FP16) and otherwise op selects .2d against .2s/.4s.
        if cmode == 0xf {
            let fp16 = word & 0x0000_0800 != 0;
            if fp16 {
                if op {
                    return Err(Trap::Unimplemented {
                        pc: inst.addr,
                        word,
                    });
                }
                let half = fp_expand_imm_size(imm8, rox_a64::SveSize::H);
                let low = half | (half << 16) | (half << 32) | (half << 48);
                state.set_vr(
                    rd,
                    if q {
                        (low as u128) | ((low as u128) << 64)
                    } else {
                        low as u128
                    },
                );
                return Ok(next_pc(inst));
            }
            if op {
                // FMOV Vd.2D: the 64-bit VFP expansion of the same 8-bit immediate.
                if !q {
                    return Err(Trap::Unimplemented {
                        pc: inst.addr,
                        word,
                    });
                }
                let value = fp_expand_imm(imm8, true);
                state.set_vr(rd, u128::from(value) | (u128::from(value) << 64));
            } else {
                let single = fp_expand_imm(imm8, false) as u32;
                let low = u64::from(single) | (u64::from(single) << 32);
                state.set_vr(
                    rd,
                    if q {
                        (low as u128) | ((low as u128) << 64)
                    } else {
                        low as u128
                    },
                );
            }
            return Ok(next_pc(inst));
        }
        // For every other cmode, bit 11 is architecturally zero and an odd cmode is ORR/BIC
        // (immediate), not MOVI/MVNI: the expanded pattern is ANDed/ORed with the existing
        // destination instead of replacing it. The op bit selects ORR (0) vs BIC (1), and the
        // pattern itself is not complemented for either.
        if word & 0x0000_0800 != 0 {
            return Err(Trap::Unimplemented {
                pc: inst.addr,
                word,
            });
        }
        // cmode 1101 (MSL #16) is odd but still MOVI/MVNI: ORR/BIC only exist for the 32-bit
        // and 16-bit shifted forms (cmode 0xx1 and 10x1).
        let odd = cmode & 1 != 0 && cmode < 12;
        let low = if odd {
            simd_expand_imm(false, cmode, imm8)
        } else {
            simd_expand_imm(op, cmode, imm8)
        };
        let value = if q {
            (low as u128) | ((low as u128) << 64)
        } else {
            low as u128
        };
        if odd {
            let old = state.vr(rd);
            let merged = if op { old & !value } else { old | value };
            state.set_vr(rd, if q { merged } else { merged & u64::MAX as u128 });
        } else {
            state.set_vr(rd, value);
        }
        return Ok(next_pc(inst));
    }
    if simd_int::simd_ldst_replicate(state, mem, word)?
        || simd_ldst_single(state, mem, inst, word)?
        || simd_ldst_multiple(state, mem, inst, word)?
        || simd_mov_from_vec(state, word)
        || simd_tbl(state, word)
        || simd_cnt_addv(state, word)
        || simd_dot(state, word)
        || simd_three_same(state, word)
        || simd_three_reg_diff(state, word)
        || simd_dup(state, word)
        || simd_permute(state, word)
        || simd_shift_imm(state, word)
    {
        return Ok(next_pc(inst));
    }
    Err(Trap::Unimplemented {
        pc: inst.addr,
        word,
    })
}

fn logic_apply(op: LogicalOp, a: u64, b: u64, is_64: bool) -> u64 {
    let mask = sem::width_mask(is_64);
    let value = match op {
        LogicalOp::And | LogicalOp::AndS => a & b,
        LogicalOp::Orr => a | b,
        LogicalOp::Eor => a ^ b,
        LogicalOp::Bic | LogicalOp::Bics => a & b,
        LogicalOp::Orn => a | b,
        LogicalOp::Eon => a ^ b,
    };
    value & mask
}

/// Fetch, decode and execute one instruction at state.pc.
pub fn step(state: &mut CpuState, mem: &mut impl Memory) -> ExecResult {
    step_with(state, mem, &Persona::baseline())
}

/// Fetch, decode and execute one instruction with an explicit persona.
pub fn step_with(state: &mut CpuState, mem: &mut impl Memory, persona: &Persona) -> ExecResult {
    let pc = state.pc;
    let word = mem
        .fetch(pc)
        .map_err(|error| Trap::MemoryFault { pc, error })?;
    let inst = decode(word, pc, persona);
    execute(state, mem, &inst)
}

#[cfg(test)]
mod crypto_tests;
#[cfg(test)]
mod fp_tests;
#[cfg(test)]
mod neon_tests;
#[cfg(test)]
mod simd_fp_tests;
#[cfg(test)]
mod sme_tests;
#[cfg(test)]
mod sve_tests;
#[cfg(test)]
mod tests;
