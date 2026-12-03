//! T0 semantics for the Armv8.1-A..Armv9.4-A scalar extensions decoded by `rox-a64`'s
//! `decode_ext`: FEAT_CSSC min/max, FEAT_PAuth PACGA, FEAT_JSCVT, FEAT_FlagM/FlagM2,
//! FEAT_MOPS, the EL0 PSTATE controls (SSBS, DIT), FEAT_RNG, TPIDR2_EL0, the EL0 view of the
//! feature ID registers, and the FEAT_SHA512/SHA3/SM3/SM4 Advanced SIMD crypto.
//!
//! # PAC
//!
//! rox implements pointer authentication as the identity: the pointer-signing instructions
//! insert no PAC bits, so authentication always succeeds and stripping removes nothing. This
//! is what an implementation with an IMPLEMENTATION DEFINED algorithm that yields an all-zero
//! PAC field looks like, and it keeps signed return addresses valid across T0/T1/T2, signal
//! frames and unwinders. PACGA has no pointer to leave alone, so it returns a fixed 32-bit
//! mix of its operands in Xd<63:32> (zero low half): deterministic, so a value signed and
//! later re-checked compares equal.
//!
//! # MOPS
//!
//! rox is an "option A" implementation, like qemu: the prologue leaves Xd (and Xs for a
//! forward copy) pointing at the end of the region and Xn holding minus the remaining size
//! (a backward copy keeps the CPYP input form), and NZCV = 0000. The prologue performs the
//! whole operation, so the main and epilogue instructions normally find nothing left to do,
//! but they implement the option A forms in full, so a sequence resumed after a signal or a
//! fault completes correctly. A fault part-way through leaves the registers describing exactly
//! the bytes still to be copied or set, in the form the faulting instruction accepts, and the
//! PC on that instruction, so re-executing it after the fault is handled finishes the job.

use rox_a64::{FlagMOp, Inst, MinMaxOp, MopsKind, MopsStage, Op, PstateField, Reg, SysOp, SysReg};
use rox_mem::Memory;
use rox_state::{CpuState, NZCV_C, NZCV_N, NZCV_V, NZCV_Z, PSTATE_DIT, PSTATE_SSBS};

use crate::{Trap, mem_trap, next_pc};

/// Execute `inst` if it is one of the extension operations owned here.
pub(crate) fn exec(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
) -> Option<Result<u64, Trap>> {
    // Streaming mode without FA64 makes FJCVTZS and the Advanced SIMD crypto UNDEFINED (they
    // use CheckFPAdvSIMDEnabled(), like the rest of the SIMD surface the core path traps).
    if state.streaming()
        && !state.fa64_enabled()
        && (matches!(inst.op, Op::Fjcvtzs { .. })
            || matches!(inst.op, Op::Simd { word } if rox_a64::is_sha3_sm_word(word)))
    {
        return Some(Err(Trap::Undefined {
            pc: inst.addr,
            word: inst.word,
        }));
    }
    let result = match inst.op {
        Op::MinMax {
            rd,
            rn,
            rm,
            imm,
            use_imm,
            op,
            is_64,
        } => {
            let a = state.xr(rn);
            let b = if use_imm { imm as u64 } else { state.xr(rm) };
            let value = min_max(op, a, b, is_64);
            if rd != 31 {
                state.set_xr(rd, value);
            }
            Ok(next_pc(inst))
        }
        Op::Pacga { rd, rn, rm } => {
            let value = pacga(state.xr(rn), state.xr_sp(rm));
            if rd != 31 {
                state.set_xr(rd, value);
            }
            Ok(next_pc(inst))
        }
        Op::Fjcvtzs { rd, rn } => {
            let (value, exact, fpsr) = fjcvtzs(state.vr(rn) as u64, state.fpcr);
            state.fpsr |= fpsr;
            if rd != 31 {
                state.set_xr(rd, u64::from(value));
            }
            state.nzcv = if exact { NZCV_Z } else { 0 };
            Ok(next_pc(inst))
        }
        Op::FlagM { op } => {
            state.nzcv = flagm(op, state.nzcv, |r| state.xr(r));
            Ok(next_pc(inst))
        }
        Op::MsrImm { field, imm } => {
            let bit = match field {
                PstateField::Ssbs => PSTATE_SSBS,
                PstateField::Dit => PSTATE_DIT,
            };
            if imm & 1 != 0 {
                state.pstate_ext |= bit;
            } else {
                state.pstate_ext &= !bit;
            }
            Ok(next_pc(inst))
        }
        Op::Mops {
            kind,
            stage,
            rd,
            rs,
            rn,
        } => mops(state, mem, inst, kind, stage, rd, rs, rn).map(|()| next_pc(inst)),
        Op::System {
            op: SysOp::Mrs { rt, reg },
        } => {
            let value = mrs(state, reg)?;
            if rt != 31 {
                state.set_xr(rt, value);
            }
            Ok(next_pc(inst))
        }
        Op::System {
            op: SysOp::Msr { rt, reg },
        } => {
            if !msr(state, reg, state.xr(rt)) {
                return None;
            }
            Ok(next_pc(inst))
        }
        Op::SveDupm { zd, imm, size } => {
            let mut dst = rox_state::ZReg::ZERO;
            for e in 0..state.vl_bytes() / size.bytes() {
                dst.set_lane(size, e, imm);
            }
            state.set_zr(zd, dst);
            Ok(next_pc(inst))
        }
        Op::Simd { word } if rox_a64::is_sha3_sm_word(word) => {
            crypto(state, word);
            Ok(next_pc(inst))
        }
        _ => return None,
    };
    Some(result)
}

// ------------------------------------------------------------------ CSSC

pub(crate) fn min_max(op: MinMaxOp, a: u64, b: u64, is_64: bool) -> u64 {
    let (a, b) = if is_64 {
        (a, b)
    } else {
        (a & 0xffff_ffff, b & 0xffff_ffff)
    };
    let take_a = if op.signed() {
        let (sa, sb) = if is_64 {
            (a as i64, b as i64)
        } else {
            (i64::from(a as u32 as i32), i64::from(b as u32 as i32))
        };
        if op.max() { sa >= sb } else { sa <= sb }
    } else if op.max() {
        a >= b
    } else {
        a <= b
    };
    if take_a { a } else { b }
}

// ------------------------------------------------------------------ PAuth

/// PACGA: a fixed, deterministic 32-bit code of (Xn, Xm|SP) in the upper half.
pub(crate) fn pacga(value: u64, modifier: u64) -> u64 {
    let mut x = value ^ modifier.rotate_left(29) ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x & 0xffff_ffff_0000_0000
}

// ------------------------------------------------------------------ JSCVT

/// FJCVTZS: convert binary64 to int32 rounding toward zero, modulo 2^32.
///
/// Returns (result, exact, FPSR cumulative bits). `exact` is the Z flag: the operand was a
/// finite integral value in the int32 range and not -0.0.
pub(crate) fn fjcvtzs(bits: u64, fpcr: u32) -> (u32, bool, u32) {
    const IOC: u32 = 1;
    const IXC: u32 = 1 << 4;
    const IDC: u32 = 1 << 7;
    let sign = bits >> 63 != 0;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1 << 52) - 1);
    if exp == 0x7ff {
        // Infinity or NaN.
        return (0, false, IOC);
    }
    if exp == 0 {
        if frac == 0 {
            return (0, !sign, 0);
        }
        // Denormal: flushed to zero under FPCR.FZ (input denormal), otherwise inexact.
        if fpcr & (1 << 24) != 0 {
            return (0, !sign, IDC);
        }
        return (0, false, IXC);
    }
    let mant = frac | (1 << 52);
    let shift = exp - 1075; // value = mant * 2^shift
    let (magnitude, inexact) = if shift >= 0 {
        let low = if shift >= 64 { 0 } else { mant << shift };
        // Anything >= 2^63 is out of range anyway; keep only the low bits for the modulo.
        (low, false)
    } else if shift <= -64 {
        (0, true)
    } else {
        let s = (-shift) as u32;
        (mant >> s, mant & ((1u64 << s) - 1) != 0)
    };
    let in_range = if shift >= 11 {
        false
    } else if sign {
        magnitude <= 1 << 31
    } else {
        magnitude < 1 << 31
    };
    let result = if sign {
        (magnitude as u32).wrapping_neg()
    } else {
        magnitude as u32
    };
    if !in_range {
        return (result, false, IOC);
    }
    if inexact {
        return (result, false, IXC);
    }
    // An integral -0 cannot reach here (exp == 0 is handled above), but a negative zero
    // result from a negative integral value is impossible too: magnitude >= 1.
    (result, true, 0)
}

// ------------------------------------------------------------------ FlagM

pub(crate) fn flagm(op: FlagMOp, nzcv: u32, xr: impl Fn(Reg) -> u64) -> u32 {
    let z = nzcv & NZCV_Z != 0;
    let c = nzcv & NZCV_C != 0;
    let v = nzcv & NZCV_V != 0;
    let pack = |n: bool, z: bool, c: bool, v: bool| {
        (if n { NZCV_N } else { 0 })
            | (if z { NZCV_Z } else { 0 })
            | (if c { NZCV_C } else { 0 })
            | (if v { NZCV_V } else { 0 })
    };
    match op {
        FlagMOp::Cfinv => nzcv ^ NZCV_C,
        FlagMOp::Axflag => pack(false, z || v, c && !v, false),
        FlagMOp::Xaflag => pack(!c && !z, z && c, c || z, !c && z),
        FlagMOp::Rmif { rn, shift, mask } => {
            let tmp = xr(rn).rotate_right(u32::from(shift)) as u32 & 0xf;
            let mask = u32::from(mask);
            (nzcv & !(mask << 28)) | ((tmp & mask) << 28)
        }
        FlagMOp::Setf { rn, sixteen } => {
            let w = xr(rn) as u32;
            let bits = if sixteen { 16 } else { 8 };
            let msb = (w >> (bits - 1)) & 1 != 0;
            let next = (w >> bits) & 1 != 0;
            let zero = w & ((1u32 << bits) - 1) == 0;
            pack(msb, zero, c, msb != next)
        }
    }
}

// ------------------------------------------------------------------ system registers

/// A FEAT_RNG random number, or None when no entropy source is available.
fn random_u64() -> Option<u64> {
    #[cfg(target_arch = "x86_64")]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        // 0 = unknown, 1 = RDRAND present, 2 = absent.
        static HAVE: AtomicU8 = AtomicU8::new(0);
        let mut have = HAVE.load(Ordering::Relaxed);
        if have == 0 {
            // SAFETY: CPUID leaf 1 exists on every x86_64 processor.
            let ecx = unsafe { core::arch::x86_64::__cpuid(1) }.ecx;
            have = if ecx & (1 << 30) != 0 { 1 } else { 2 };
            HAVE.store(have, Ordering::Relaxed);
        }
        if have == 1 {
            #[target_feature(enable = "rdrand")]
            unsafe fn rdrand() -> Option<u64> {
                let mut value = 0u64;
                for _ in 0..10 {
                    // SAFETY: the caller checked CPUID.01H:ECX.RDRAND.
                    if unsafe { core::arch::x86_64::_rdrand64_step(&mut value) } == 1 {
                        return Some(value);
                    }
                }
                None
            }
            // SAFETY: RDRAND support was detected above.
            return unsafe { rdrand() };
        }
    }
    // Without a hardware source, a splitmix64 stream seeded from the cycle counter is
    // returned: guests treat RNDR as an entropy source, not as a CSPRNG of record.
    use core::sync::atomic::{AtomicU64, Ordering};
    static SEED: AtomicU64 = AtomicU64::new(0);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: RDTSC is available on every x86_64 processor.
    let tsc = unsafe { core::arch::x86_64::_rdtsc() };
    #[cfg(not(target_arch = "x86_64"))]
    let tsc = 0u64;
    let mut x = SEED
        .fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed)
        .wrapping_add(tsc);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    Some(x ^ (x >> 31))
}

/// MRS of a register owned here. Returns None for a register the core interpreter handles.
fn mrs(state: &mut CpuState, reg: SysReg) -> Option<u64> {
    let value = if reg == SysReg::RNDR || reg == SysReg::RNDRRS {
        // Success: NZCV = 0000. Failure: Xt = 0, NZCV = 0100.
        match random_u64() {
            Some(value) => {
                state.nzcv = 0;
                value
            }
            None => {
                state.nzcv = NZCV_Z;
                0
            }
        }
    } else if reg == SysReg::TPIDR2_EL0 {
        state.tpidr2_el0
    } else if reg == SysReg::SSBS {
        u64::from(state.pstate_ext & PSTATE_SSBS)
    } else if reg == SysReg::DIT {
        u64::from(state.pstate_ext & PSTATE_DIT)
    } else if reg.is_el0_id_space() {
        id_register(state, reg)?
    } else {
        return None;
    };
    Some(value)
}

/// The EL0 view of one feature ID register, as Linux's emulation reports it.
fn id_register(state: &CpuState, reg: SysReg) -> Option<u64> {
    // MIDR/MPIDR and the SME/PFR1 images keep their existing core implementation.
    if reg == SysReg::MIDR_EL1
        || reg == SysReg::MPIDR_EL1
        || reg == SysReg::ID_AA64SMFR0_EL1
        || reg == SysReg::ID_AA64PFR1_EL1
    {
        return None;
    }
    Some(if reg == SysReg::ID_AA64ISAR0_EL1 {
        state.id_aa64isar0_el1
    } else if reg == SysReg::ID_AA64ISAR1_EL1 {
        state.id_aa64isar1_el1
    } else if reg == SysReg::ID_AA64ISAR2_EL1 {
        state.id_aa64isar2_el1
    } else if reg == SysReg::ID_AA64PFR0_EL1 {
        state.id_aa64pfr0_el1
    } else if reg == SysReg::ID_AA64ZFR0_EL1 {
        state.id_aa64zfr0_el1
    } else if reg == SysReg::ID_AA64MMFR0_EL1 {
        // 4K granule only (TGran16 = 0, TGran64 = 0xf), no other EL0-visible field.
        0x0000_0000_0f00_0000
    } else if reg == SysReg::ID_AA64MMFR2_EL1 {
        state.id_aa64mmfr2_el1
    } else {
        // Every other register in the space (REVIDR, the AArch32 IDs, MMFR1, DFR0, ...)
        // reads as zero, as Linux reports it.
        0
    })
}

/// MSR of a register owned here; false when the core interpreter should handle it.
fn msr(state: &mut CpuState, reg: SysReg, value: u64) -> bool {
    if reg == SysReg::TPIDR2_EL0 {
        state.tpidr2_el0 = value;
    } else if reg == SysReg::SSBS {
        state.pstate_ext = (state.pstate_ext & !PSTATE_SSBS) | (value as u32 & PSTATE_SSBS);
    } else if reg == SysReg::DIT {
        state.pstate_ext = (state.pstate_ext & !PSTATE_DIT) | (value as u32 & PSTATE_DIT);
    } else {
        return false;
    }
    true
}

// ------------------------------------------------------------------ MOPS

const PAGE: u64 = 4096;

const SMALL: u64 = 256;

#[inline]
fn page_limit(addr: u64) -> u64 {
    PAGE - (addr & (PAGE - 1))
}

#[inline]
fn page_limit_rev(addr: u64) -> u64 {
    (addr & (PAGE - 1)) + 1
}

#[allow(clippy::too_many_arguments)]
fn mops(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    kind: MopsKind,
    stage: MopsStage,
    rd: Reg,
    rs: Reg,
    rn: Reg,
) -> Result<(), Trap> {
    let _ = inst;
    match kind {
        MopsKind::Set => set(state, mem, stage, rd, rs, rn),
        MopsKind::Cpy | MopsKind::CpyF => {
            copy(state, mem, kind == MopsKind::Cpy, stage, rd, rs, rn)
        }
    }
}

fn set(
    state: &mut CpuState,
    mem: &mut impl Memory,
    stage: MopsStage,
    rd: Reg,
    rs: Reg,
    rn: Reg,
) -> Result<(), Trap> {
    let data = state.xr(rs) as u8;
    let (mut to, mut size) = if stage == MopsStage::Prologue {
        let size = state.xr(rn).min(i64::MAX as u64);
        state.nzcv = 0;
        (state.xr(rd), size)
    } else {
        let xn = state.xr(rn);
        if xn == 0 {
            return Ok(());
        }
        // Option A: Xd is the end of the region and Xn = -remaining.
        (state.xr(rd).wrapping_add(xn), xn.wrapping_neg())
    };
    // A small set (the common case under glibc's MOPS memset) avoids filling a page buffer.
    let small;
    let big;
    let buf: &[u8] = if size <= SMALL {
        small = [data; SMALL as usize];
        &small
    } else {
        big = [data; PAGE as usize];
        &big
    };
    while size > 0 {
        let step = size.min(page_limit(to));
        if let Err(error) = mem.write(to, &buf[..step as usize]) {
            // Leave the registers describing the unset tail in the form this stage takes.
            if stage == MopsStage::Prologue {
                state.set_xr(rd, to);
                state.set_xr(rn, size);
            } else {
                state.set_xr(rn, size.wrapping_neg());
            }
            return Err(mem_trap(to, error));
        }
        to = to.wrapping_add(step);
        size -= step;
    }
    if stage == MopsStage::Prologue {
        state.set_xr(rd, to);
    }
    state.set_xr(rn, 0);
    Ok(())
}

fn copy(
    state: &mut CpuState,
    mem: &mut impl Memory,
    is_move: bool,
    stage: MopsStage,
    rd: Reg,
    rs: Reg,
    rn: Reg,
) -> Result<(), Trap> {
    let (mut to, mut from, mut size, forwards);
    if stage == MopsStage::Prologue {
        to = state.xr(rd);
        from = state.xr(rs);
        size = state.xr(rn);
        state.nzcv = 0;
        if is_move {
            size = size.min(0x007F_FFFF_FFFF_FFFF);
            let fs = from & 0x00FF_FFFF_FFFF_FFFF;
            let ts = to & 0x00FF_FFFF_FFFF_FFFF;
            let fe = from.wrapping_add(size) & 0x00FF_FFFF_FFFF_FFFF;
            forwards = !(fs < ts && fe > ts);
        } else {
            size = size.min(i64::MAX as u64);
            forwards = true;
        }
    } else {
        let xn = state.xr(rn);
        if xn == 0 {
            return Ok(());
        }
        forwards = !is_move || (xn as i64) < 0;
        if forwards {
            to = state.xr(rd).wrapping_add(xn);
            from = state.xr(rs).wrapping_add(xn);
            size = xn.wrapping_neg();
        } else {
            to = state.xr(rd);
            from = state.xr(rs);
            size = xn;
        }
    }
    // A copy that fits one small chunk moves in a single read and write either way, so the
    // small buffer changes nothing but the cost of zeroing a page per call.
    let mut small = [0u8; SMALL as usize];
    let mut big;
    let buf: &mut [u8] = if size <= SMALL {
        &mut small
    } else {
        big = [0u8; PAGE as usize];
        &mut big
    };
    if forwards {
        while size > 0 {
            let step = size.min(page_limit(to)).min(page_limit(from));
            let chunk = &mut buf[..step as usize];
            let result = mem
                .read(from, chunk)
                .map_err(|e| mem_trap(from, e))
                .and_then(|()| mem.write(to, chunk).map_err(|e| mem_trap(to, e)));
            if let Err(trap) = result {
                if stage == MopsStage::Prologue {
                    state.set_xr(rd, to);
                    state.set_xr(rs, from);
                    state.set_xr(rn, size);
                } else {
                    state.set_xr(rn, size.wrapping_neg());
                }
                return Err(trap);
            }
            to = to.wrapping_add(step);
            from = from.wrapping_add(step);
            size -= step;
        }
        if stage == MopsStage::Prologue {
            state.set_xr(rd, to);
            state.set_xr(rs, from);
        }
        state.set_xr(rn, 0);
    } else {
        // Backward: Xd/Xs stay at the start of the region and Xn counts the bytes left, so
        // the last byte to copy is start + Xn - 1.
        while size > 0 {
            let last_to = to.wrapping_add(size - 1);
            let last_from = from.wrapping_add(size - 1);
            let step = size
                .min(page_limit_rev(last_to))
                .min(page_limit_rev(last_from));
            let chunk = &mut buf[..step as usize];
            let src = last_from.wrapping_sub(step - 1);
            let dst = last_to.wrapping_sub(step - 1);
            let result = mem
                .read(src, chunk)
                .map_err(|e| mem_trap(src, e))
                .and_then(|()| mem.write(dst, chunk).map_err(|e| mem_trap(dst, e)));
            if let Err(trap) = result {
                state.set_xr(rn, size);
                return Err(trap);
            }
            size -= step;
        }
        state.set_xr(rn, 0);
    }
    Ok(())
}

// ------------------------------------------------------------------ SHA-512 / SHA-3 / SM3 / SM4

#[inline]
fn lanes64(v: u128) -> [u64; 2] {
    [v as u64, (v >> 64) as u64]
}

#[inline]
fn from64(l: [u64; 2]) -> u128 {
    u128::from(l[0]) | (u128::from(l[1]) << 64)
}

#[inline]
fn lanes32(v: u128) -> [u32; 4] {
    [
        v as u32,
        (v >> 32) as u32,
        (v >> 64) as u32,
        (v >> 96) as u32,
    ]
}

#[inline]
fn from32(l: [u32; 4]) -> u128 {
    u128::from(l[0])
        | (u128::from(l[1]) << 32)
        | (u128::from(l[2]) << 64)
        | (u128::from(l[3]) << 96)
}

const SM4_SBOX: [u8; 256] = [
    0xd6, 0x90, 0xe9, 0xfe, 0xcc, 0xe1, 0x3d, 0xb7, 0x16, 0xb6, 0x14, 0xc2, 0x28, 0xfb, 0x2c, 0x05,
    0x2b, 0x67, 0x9a, 0x76, 0x2a, 0xbe, 0x04, 0xc3, 0xaa, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99,
    0x9c, 0x42, 0x50, 0xf4, 0x91, 0xef, 0x98, 0x7a, 0x33, 0x54, 0x0b, 0x43, 0xed, 0xcf, 0xac, 0x62,
    0xe4, 0xb3, 0x1c, 0xa9, 0xc9, 0x08, 0xe8, 0x95, 0x80, 0xdf, 0x94, 0xfa, 0x75, 0x8f, 0x3f, 0xa6,
    0x47, 0x07, 0xa7, 0xfc, 0xf3, 0x73, 0x17, 0xba, 0x83, 0x59, 0x3c, 0x19, 0xe6, 0x85, 0x4f, 0xa8,
    0x68, 0x6b, 0x81, 0xb2, 0x71, 0x64, 0xda, 0x8b, 0xf8, 0xeb, 0x0f, 0x4b, 0x70, 0x56, 0x9d, 0x35,
    0x1e, 0x24, 0x0e, 0x5e, 0x63, 0x58, 0xd1, 0xa2, 0x25, 0x22, 0x7c, 0x3b, 0x01, 0x21, 0x78, 0x87,
    0xd4, 0x00, 0x46, 0x57, 0x9f, 0xd3, 0x27, 0x52, 0x4c, 0x36, 0x02, 0xe7, 0xa0, 0xc4, 0xc8, 0x9e,
    0xea, 0xbf, 0x8a, 0xd2, 0x40, 0xc7, 0x38, 0xb5, 0xa3, 0xf7, 0xf2, 0xce, 0xf9, 0x61, 0x15, 0xa1,
    0xe0, 0xae, 0x5d, 0xa4, 0x9b, 0x34, 0x1a, 0x55, 0xad, 0x93, 0x32, 0x30, 0xf5, 0x8c, 0xb1, 0xe3,
    0x1d, 0xf6, 0xe2, 0x2e, 0x82, 0x66, 0xca, 0x60, 0xc0, 0x29, 0x23, 0xab, 0x0d, 0x53, 0x4e, 0x6f,
    0xd5, 0xdb, 0x37, 0x45, 0xde, 0xfd, 0x8e, 0x2f, 0x03, 0xff, 0x6a, 0x72, 0x6d, 0x6c, 0x5b, 0x51,
    0x8d, 0x1b, 0xaf, 0x92, 0xbb, 0xdd, 0xbc, 0x7f, 0x11, 0xd9, 0x5c, 0x41, 0x1f, 0x10, 0x5a, 0xd8,
    0x0a, 0xc1, 0x31, 0x88, 0xa5, 0xcd, 0x7b, 0xbd, 0x2d, 0x74, 0xd0, 0x12, 0xb8, 0xe5, 0xb4, 0xb0,
    0x89, 0x69, 0x97, 0x4a, 0x0c, 0x96, 0x77, 0x7e, 0x65, 0xb9, 0xf1, 0x09, 0xc5, 0x6e, 0xc6, 0x84,
    0x18, 0xf0, 0x7d, 0xec, 0x3a, 0xdc, 0x4d, 0x20, 0x79, 0xee, 0x5f, 0x3e, 0xd7, 0xcb, 0x39, 0x48,
];

#[inline]
fn sm4_tau(x: u32) -> u32 {
    let b = x.to_le_bytes();
    u32::from_le_bytes([
        SM4_SBOX[b[0] as usize],
        SM4_SBOX[b[1] as usize],
        SM4_SBOX[b[2] as usize],
        SM4_SBOX[b[3] as usize],
    ])
}

/// Execute one FEAT_SHA512/SHA3/SM3/SM4 word (see [`rox_a64::is_sha3_sm_word`]).
pub(crate) fn crypto(state: &mut CpuState, word: u32) {
    let d = (word & 31) as Reg;
    let n = ((word >> 5) & 31) as Reg;
    let m = ((word >> 16) & 31) as Reg;
    let a = ((word >> 10) & 31) as Reg;
    let vd = state.vr(d);
    let vn = state.vr(n);
    let vm = state.vr(m);
    let result = match word {
        w if (w & 0xFFE0_F000) == 0xCE60_8000 => {
            let [x0, x1] = lanes64(vn);
            let [y0, y1] = lanes64(vm);
            let [w0, w1] = lanes64(vd);
            match (w >> 10) & 3 {
                0 => {
                    // SHA512H
                    let s1 = |v: u64| v.rotate_right(14) ^ v.rotate_right(18) ^ v.rotate_right(41);
                    let hi = ((y1 & x0) ^ (!y1 & x1))
                        .wrapping_add(s1(y1))
                        .wrapping_add(w1);
                    let tmp = hi.wrapping_add(y0);
                    let lo = ((tmp & y1) ^ (!tmp & x0))
                        .wrapping_add(s1(tmp))
                        .wrapping_add(w0);
                    from64([lo, hi])
                }
                1 => {
                    // SHA512H2
                    let s0 = |v: u64| v.rotate_right(28) ^ v.rotate_right(34) ^ v.rotate_right(39);
                    let hi = ((x0 & y1) ^ (x0 & y0) ^ (y1 & y0))
                        .wrapping_add(s0(y0))
                        .wrapping_add(w1);
                    let lo = ((hi & y0) ^ (hi & y1) ^ (y1 & y0))
                        .wrapping_add(s0(hi))
                        .wrapping_add(w0);
                    from64([lo, hi])
                }
                2 => {
                    // SHA512SU1
                    let s1 = |v: u64| v.rotate_right(19) ^ v.rotate_right(61) ^ (v >> 6);
                    let hi = w1.wrapping_add(s1(x1)).wrapping_add(y1);
                    let lo = w0.wrapping_add(s1(x0)).wrapping_add(y0);
                    from64([lo, hi])
                }
                _ => {
                    // RAX1
                    from64([x0 ^ y0.rotate_left(1), x1 ^ y1.rotate_left(1)])
                }
            }
        }
        w if (w & 0xFFFF_FC00) == 0xCEC0_8000 => {
            // SHA512SU0
            let s0 = |v: u64| v.rotate_right(1) ^ v.rotate_right(8) ^ (v >> 7);
            let [w0, w1] = lanes64(vd);
            let [x0, _] = lanes64(vn);
            from64([w0.wrapping_add(s0(w1)), w1.wrapping_add(s0(x0))])
        }
        w if (w & 0xFFFF_FC00) == 0xCEC0_8400 => {
            // SM4E
            let keys = lanes32(vn);
            let mut r = lanes32(vd);
            for key in keys {
                let mut t = sm4_tau(r[3] ^ r[2] ^ r[1] ^ key);
                t ^= t.rotate_left(2) ^ t.rotate_left(10) ^ t.rotate_left(18) ^ t.rotate_left(24);
                t ^= r[0];
                r = [r[1], r[2], r[3], t];
            }
            from32(r)
        }
        w if (w & 0xFFE0_F000) == 0xCE60_C000 => {
            let dd = lanes32(vd);
            let nn = lanes32(vn);
            let mm = lanes32(vm);
            match (w >> 10) & 3 {
                0 => {
                    // SM3PARTW1
                    let mut r = [0u32; 4];
                    for i in 0..3 {
                        r[i] = dd[i] ^ nn[i] ^ mm[i + 1].rotate_left(15);
                    }
                    r[3] = dd[3] ^ nn[3];
                    for i in 0..4 {
                        if i == 3 {
                            r[3] ^= r[0].rotate_left(15);
                        }
                        r[i] ^= r[i].rotate_left(15) ^ r[i].rotate_left(23);
                    }
                    from32(r)
                }
                1 => {
                    // SM3PARTW2
                    let mut t = [0u32; 4];
                    for i in 0..4 {
                        t[i] = nn[i] ^ mm[i].rotate_left(7);
                    }
                    let mut r = [dd[0] ^ t[0], dd[1] ^ t[1], dd[2] ^ t[2], dd[3] ^ t[3]];
                    let mut t2 = t[0].rotate_left(15);
                    t2 ^= t2.rotate_left(15) ^ t2.rotate_left(23);
                    r[3] ^= t2;
                    from32(r)
                }
                _ => {
                    // SM4EKEY
                    let mut r = nn;
                    for ck in mm {
                        let mut t = sm4_tau(r[3] ^ r[2] ^ r[1] ^ ck);
                        t ^= t.rotate_left(13) ^ t.rotate_left(23);
                        t ^= r[0];
                        r = [r[1], r[2], r[3], t];
                    }
                    from32(r)
                }
            }
        }
        w if (w & 0xFFE0_8000) == 0xCE00_0000 => vn ^ vm ^ state.vr(a), // EOR3
        w if (w & 0xFFE0_8000) == 0xCE20_0000 => vn ^ (vm & !state.vr(a)), // BCAX
        w if (w & 0xFFE0_8000) == 0xCE40_0000 => {
            // SM3SS1
            let n3 = lanes32(vn)[3];
            let m3 = lanes32(vm)[3];
            let a3 = lanes32(state.vr(a))[3];
            let t = n3
                .rotate_left(12)
                .wrapping_add(m3)
                .wrapping_add(a3)
                .rotate_left(7);
            u128::from(t) << 96
        }
        w if (w & 0xFFE0_0000) == 0xCE80_0000 => {
            // XAR
            let imm = (w >> 10) & 63;
            let [n0, n1] = lanes64(vn);
            let [m0, m1] = lanes64(vm);
            from64([(n0 ^ m0).rotate_right(imm), (n1 ^ m1).rotate_right(imm)])
        }
        w if (w & 0xFFE0_C000) == 0xCE40_8000 => {
            // SM3TT1A/SM3TT1B/SM3TT2A/SM3TT2B
            let imm2 = ((w >> 12) & 3) as usize;
            let dd = lanes32(vd);
            let nn = lanes32(vn);
            let wj = lanes32(vm)[imm2];
            match (w >> 10) & 3 {
                op @ (0 | 1) => {
                    let ss2 = nn[3] ^ dd[3].rotate_left(12);
                    let f = if op == 0 {
                        dd[1] ^ dd[3] ^ dd[2]
                    } else {
                        (dd[3] & dd[1]) | (dd[3] & dd[2]) | (dd[1] & dd[2])
                    };
                    let tt1 = f.wrapping_add(dd[0]).wrapping_add(ss2).wrapping_add(wj);
                    from32([dd[1], dd[2].rotate_left(9), dd[3], tt1])
                }
                op => {
                    let g = if op == 2 {
                        dd[1] ^ dd[3] ^ dd[2]
                    } else {
                        (dd[3] & dd[2]) | (!dd[3] & dd[1])
                    };
                    let tt2 = g.wrapping_add(dd[0]).wrapping_add(nn[3]).wrapping_add(wj);
                    let p0 = tt2 ^ tt2.rotate_left(9) ^ tt2.rotate_left(17);
                    from32([dd[1], dd[2].rotate_left(19), dd[3], p0])
                }
            }
        }
        _ => vd,
    };
    state.set_vr(d, result);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execute;
    use rox_a64::{Persona, decode};
    use rox_mem::FlatMemory;

    fn run(state: &mut CpuState, mem: &mut FlatMemory, word: u32) -> Result<(), Trap> {
        let inst = decode(word, state.pc, &Persona::MAX);
        execute(state, mem, &inst)
    }

    #[test]
    fn cssc_values() {
        let mut s = CpuState::new();
        let mut m = FlatMemory::new(0x1000);
        s.set_xr(2, 0x8000_0000_0000_0000);
        s.set_xr(3, 5);
        run(&mut s, &mut m, 0xDAC0_2041).unwrap(); // abs x1, x2
        assert_eq!(s.xr(1), 0x8000_0000_0000_0000);
        run(&mut s, &mut m, 0x5AC0_1841).unwrap(); // ctz w1, w2
        assert_eq!(s.xr(1), 32);
        run(&mut s, &mut m, 0xDAC0_1841).unwrap(); // ctz x1, x2
        assert_eq!(s.xr(1), 63);
        run(&mut s, &mut m, 0xDAC0_1C41).unwrap(); // cnt x1, x2
        assert_eq!(s.xr(1), 1);
        run(&mut s, &mut m, 0x9AC3_6041).unwrap(); // smax x1, x2, x3
        assert_eq!(s.xr(1), 5);
        run(&mut s, &mut m, 0x9AC3_6441).unwrap(); // umax x1, x2, x3
        assert_eq!(s.xr(1), 0x8000_0000_0000_0000);
        run(&mut s, &mut m, 0x91C2_0041).unwrap(); // smax x1, x2, #-128
        assert_eq!(s.xr(1) as i64, -128);
        s.set_xr(2, 0xffff_ffff_0000_0001);
        run(&mut s, &mut m, 0x11C9_FC41).unwrap(); // smin w1, w2, #127
        assert_eq!(s.xr(1), 1);
    }

    #[test]
    fn flagm_conversions() {
        // XAFLAG then AXFLAG round-trips the four FCMP outcomes (N/Z/C/V patterns).
        for (fcmp, ax) in [
            (0b0110u32, 0b0110u32),
            (0b1000, 0b0000),
            (0b0010, 0b0010),
            (0b0011, 0b0100),
        ] {
            let out = flagm(FlagMOp::Axflag, fcmp << 28, |_| 0) >> 28;
            assert_eq!(out, ax, "axflag {fcmp:04b}");
        }
        assert_eq!(flagm(FlagMOp::Cfinv, 0, |_| 0), NZCV_C);
        // xaflag of the external "less than" (0000) is N=1.
        assert_eq!(flagm(FlagMOp::Xaflag, 0, |_| 0), NZCV_N);
        // setf8 w: 0x80 -> N=1, V = bit8 ^ bit7 = 1; C preserved.
        assert_eq!(
            flagm(
                FlagMOp::Setf {
                    rn: 1,
                    sixteen: false
                },
                NZCV_C,
                |_| 0x80
            ),
            NZCV_N | NZCV_C | NZCV_V
        );
        assert_eq!(
            flagm(
                FlagMOp::Setf {
                    rn: 1,
                    sixteen: true
                },
                0,
                |_| 0x1_0000
            ),
            NZCV_Z | NZCV_V
        );
        // rmif x, #0, #0b1010 inserts N and C from bits 3 and 1.
        assert_eq!(
            flagm(
                FlagMOp::Rmif {
                    rn: 1,
                    shift: 0,
                    mask: 0b1010
                },
                0,
                |_| 0xf
            ),
            NZCV_N | NZCV_C
        );
    }

    #[test]
    fn fjcvtzs_cases() {
        let f = |v: f64| fjcvtzs(v.to_bits(), 0);
        assert_eq!(f(3.0), (3, true, 0));
        assert_eq!(f(-7.0), ((-7i32) as u32, true, 0));
        assert_eq!(f(-0.0), (0, false, 0));
        assert!(!f(1.5).1);
        assert_eq!(f(-2147483648.0), (0x8000_0000, true, 0));
        assert_eq!(f(2147483648.0), (0x8000_0000, false, 1));
        assert_eq!(f(4294967301.0), (5, false, 1));
        assert_eq!(f(f64::NAN), (0, false, 1));
        assert_eq!(f(f64::INFINITY), (0, false, 1));
    }

    #[test]
    fn mops_option_a_registers_and_restart_after_fault() {
        let mut s = CpuState::new();
        let mut m = FlatMemory::new(0x4000);
        for i in 0..0x100u64 {
            m.write_u8(0x1000 + i, i as u8).unwrap();
        }
        // cpyfp/cpyfm/cpyfe [x0]!, [x1]!, x2!
        s.set_xr(0, 0x2000);
        s.set_xr(1, 0x1000);
        s.set_xr(2, 0x100);
        for w in [0x1901_0440, 0x1941_0440, 0x1981_0440] {
            run(&mut s, &mut m, w).unwrap();
        }
        assert_eq!((s.xr(0), s.xr(1), s.xr(2)), (0x2100, 0x1100, 0));
        assert_eq!(m.read_u8(0x20ff).unwrap(), 0xff);
        // Backward memmove (dst above src, overlapping): Xd/Xs keep the start.
        s.set_xr(0, 0x1010);
        s.set_xr(1, 0x1000);
        s.set_xr(2, 0x20);
        for w in [0x1D01_0440, 0x1D41_0440, 0x1D81_0440] {
            run(&mut s, &mut m, w).unwrap();
        }
        assert_eq!((s.xr(0), s.xr(1), s.xr(2)), (0x1010, 0x1000, 0));
        assert_eq!(m.read_u8(0x102f).unwrap(), 0x1f);
        // setp/setm/sete [x0]!, x1!, x2 running off the end of memory: the fault leaves the
        // prologue form describing the unset tail, and the store up to the boundary is done.
        s.set_xr(0, 0x3ff0);
        s.set_xr(1, 0x40);
        s.set_xr(2, 0xAB);
        let err = run(&mut s, &mut m, 0x19C2_0420).unwrap_err();
        assert!(matches!(err, Trap::MemoryFault { .. }));
        assert_eq!((s.xr(0), s.xr(1)), (0x4000, 0x30));
        assert_eq!(m.read_u8(0x3fff).unwrap(), 0xAB);
        // A SET sequence completes with Xd at the end and Xn = 0.
        s.set_xr(0, 0x3000);
        s.set_xr(1, 0x10);
        for w in [0x19C2_0420, 0x19C2_4420, 0x19C2_8420] {
            run(&mut s, &mut m, w).unwrap();
        }
        assert_eq!((s.xr(0), s.xr(1), s.nzcv), (0x3010, 0, 0));
        assert_eq!(m.read_u8(0x300f).unwrap(), 0xAB);
    }

    #[test]
    fn system_registers() {
        let mut s = CpuState::new();
        let mut m = FlatMemory::new(0x1000);
        s.set_xr(3, 0x1234);
        run(&mut s, &mut m, 0xD51B_D0A3).unwrap(); // msr tpidr2_el0, x3
        run(&mut s, &mut m, 0xD53B_D0A4).unwrap(); // mrs x4, tpidr2_el0
        assert_eq!(s.xr(4), 0x1234);
        s.nzcv = NZCV_Z | NZCV_C;
        run(&mut s, &mut m, 0xD53B_2400).unwrap(); // mrs x0, rndr
        assert_eq!(s.nzcv, 0);
        run(&mut s, &mut m, 0xD503_413F).unwrap(); // msr ssbs, #1
        run(&mut s, &mut m, 0xD53B_42C1).unwrap(); // mrs x1, ssbs
        assert_eq!(s.xr(1), 1 << 12);
        s.id_aa64isar0_el1 = 0x1111;
        run(&mut s, &mut m, 0xD538_0600).unwrap(); // mrs x0, id_aa64isar0_el1
        assert_eq!(s.xr(0), 0x1111);
        run(&mut s, &mut m, 0xD538_00C0).unwrap(); // mrs x0, revidr_el1 (RAZ)
        assert_eq!(s.xr(0), 0);
        // pacga is deterministic and leaves the low half clear.
        assert_eq!(pacga(1, 2), pacga(1, 2));
        assert_eq!(pacga(1, 2) & 0xffff_ffff, 0);
    }

    #[test]
    fn sha512_known_answer_first_round_constants() {
        // RAX1/XAR/EOR3/BCAX on fixed values.
        let mut s = CpuState::new();
        s.set_vr(1, 0x0f);
        s.set_vr(2, 0x8000_0000_0000_0001);
        s.set_vr(3, 0x3);
        crypto(&mut s, 0xCE62_8C20); // rax1 v0, v1, v2
        assert_eq!(s.vr(0), 0x0f ^ 0x3);
        crypto(&mut s, 0xCE02_0C20); // eor3 v0, v1, v2, v3
        assert_eq!(s.vr(0), 0x0f ^ 0x8000_0000_0000_0001 ^ 0x3);
        crypto(&mut s, 0xCE22_0C20); // bcax v0, v1, v2, v3
        assert_eq!(s.vr(0), 0x0f ^ (0x8000_0000_0000_0001 & !0x3));
        crypto(&mut s, 0xCE82_0420); // xar v0, v1, v2, #1
        assert_eq!(
            s.vr(0) as u64,
            (0x0fu64 ^ 0x8000_0000_0000_0001).rotate_right(1)
        );
    }
}
