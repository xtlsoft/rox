//! Native T1 templates for the hot Advanced SIMD (NEON) families.
//!
//! The decoder leaves the whole Advanced SIMD space as [Op::Simd] carrying the raw word, and
//! the interpreter re-decodes that word itself, so every NEON instruction used to cost a whole
//! block of the JIT: T1 refused the containing block and the dispatcher ran it on T0. That is
//! why the NEON benchmark had T1 *slower* than T0 (docs/STATUS.md records 900 ms against
//! 565 ms at the gate size). This module gives the handful of instructions a vector loop is
//! actually built from their own templates, decoded from the same word and emitted as a short
//! SSE2/SSSE3/SSE4 sequence over the 64- or 128-bit guest vector:
//!
//! * integer three same: ADD, SUB, AND, ORR, EOR, CMEQ (quiet) and signed CMGT, the
//!   SMAX/UMAX/SMIN/UMIN family, SABD/UABD and SABA/UABA, the saturating SQADD/UQADD/SQSUB/UQSUB
//!   (whose FPSR.QC is set when a lane saturates), the halving SHADD/UHADD/SHSUB/UHSUB and
//!   rounding SRHADD/URHADD families and MUL;
//! * shifts by immediate: SHL, SSHR and USHR (every element size, including the byte forms the
//!   architecture encodes through word-sized shifts);
//! * two-register miscellaneous: ABS and NEG, and REV16/REV32/REV64 as one `pshufb` with a
//!   constant permutation;
//! * floating point three same: FADD, FSUB, FMUL, FDIV, FMLA and FMLS at
//!   .2s/.4s/.2d;
//! * vector x indexed element: MUL, MLA and MLS at 16- and 32-bit elements;
//! * across lanes: ADDV and the SMAXV/UMAXV/SMINV/UMINV reductions;
//! * LD1R, the replicate structure load (its post-index writeback is applied by the compiler,
//!   which knows where the base register lives);
//! * SSHL/USHL at 8/16-bit elements as a fast path for a broadcast shift count, with the
//!   single-instruction helper call as the cold path for a genuinely per-lane count.
//!
//! Everything else keeps the existing behaviour: the instruction either takes a helper call
//! ([crate::helper]) or keeps the whole-block refusal, exactly as before. Only the exact
//! encodings above are claimed, so no other NEON word changes path.
//!
//! # State and width
//!
//! Guest vectors live in [CpuState] as 16-byte little-endian slots (`CpuState::v`), which is
//! the architectural V register file, so a template is a load, the operation and a store at
//! `offset_of!(CpuState, v) + 16 * n`. `Q = 0` instructions write only the low 64 bits and zero
//! the upper half, exactly like the interpreter (`simd_vec_mask(false)`); the template stores
//! eight bytes and clears the other eight.
//!
//! # Flags, value cache and the host ABI
//!
//! None of these instructions writes NZCV, so the template contract is the same as
//! [crate::sve]: the caller parks the guest flags, empties the block-local value cache and
//! restores the parked mask afterwards. The templates use `rax`/`rcx`/`rdx`, `xmm0`..`xmm7` and
//! eight bytes of host stack below `rsp`; they never touch a guest home, `r10`, or any other
//! reserved register, and every stack adjustment is balanced before a branch to the fallback.
//!
//! # Floating point
//!
//! The reference semantics are rox-softfloat under the guest's FPCR, with the cumulative FPSR
//! flags, and SSE cannot reproduce either in general. The floating-point templates are
//! therefore a **fast path with a fallback**: the template first checks `FPCR == 0` (the
//! default environment: round to nearest even, no flush-to-zero, no default NaN) and that every
//! operand lane is finite; the host `MXCSR` exception flags of the operation are then read and
//! folded into FPSR with the architecture's bit mapping (IE -> IOC, ZE -> DZ, OE -> OF,
//! UE -> UF, PE -> IXC; the x86-only denormal-operand flag is ignored because the architecture
//! reports no input-denormal exception without flush-to-zero). An invalid operation
//! (signalling NaN, inf - inf, 0 * inf, 0 / 0, inf / inf) or a result at the underflow boundary,
//! where x86 detects tininess *after* rounding and the architecture *before*, takes a cold
//! branch to a helper call for that instruction, so NaN payloads, the default NaN and the exact
//! UF/IXC pair are produced by rox-softfloat rather than guessed. The same cold path covers a
//! non-default FPCR and a host MXCSR whose control bits are not the x86 default.
//!
//! FADD/FSUB/FMUL/FDIV/FSQRT avoid `MXCSR` altogether once FPSR already holds IXC: the
//! operation is one VEX three-operand instruction into a scratch register, and a result check
//! proves it raised nothing but IXC (no infinity or NaN; for a multiply or divide also no
//! result below twice the smallest normal). The scalar forms test the exponent in a general
//! register, the vector forms compare every lane with constants in memory ([FpConsts]). A
//! failed check runs the flag-exact sequence above from the untouched operands.
//!
//! With [crate::T1Config::fp_trap] (the user-mode default) generated code runs with the host
//! invalid, divide-by-zero, overflow and underflow exceptions unmasked instead, and those five
//! fast paths are the bare operation at a recorded trap site: the host `SIGFPE` of the rare
//! flag-raising operation resumes on the same flag-exact sequence (docs/design/FP-TRAP.md).
//!
//! Two **unsound opt-in** shortcuts shorten that path further and are never set by default:
//! [crate::T1Config::fp_no_flags] drops the FPSR proof (only a NaN result leaves the fast
//! path) and [crate::T1Config::fp_host_nan] the NaN check as well.
//!
//! The fast path is therefore exact for every operand set it accepts, and everything else keeps
//! T0's semantics at the cost of one interpreter call. FMLA/FMLS use `vfmadd231`/
//! `vfnmadd231`, i.e. the fused operation the architecture defines (one rounding).
//!
//! # Kill switch
//!
//! [crate::T1Config::native_neon] = false disables every template in this module; the same
//! instructions then keep the previous path (helper call or whole-block refusal). The
//! differential tests run both configurations.

use alloc::vec::Vec;
use core::mem::offset_of;

use rox_a64::{Op, Reg};
use rox_asm::{AluOp, Assembler, Cond as X86Cond, Label, Mem, Reg as HReg, ShiftCount, Size};
use rox_state::CpuState;

use crate::T1Error;
use crate::abi::STATE;

mod extra;

/// Byte offset of `CpuState::v[0]`. Vn starts at `V_OFF + n * VREG_STRIDE`.
const V_OFF: i32 = offset_of!(CpuState, v) as i32;
/// Distance between two guest vector registers.
const VREG_STRIDE: i32 = 16;
/// Byte offset of `CpuState::z[0]`, the SVE projection Vn aliases.
const Z_OFF: i32 = offset_of!(CpuState, z) as i32;
/// Distance between two guest Z registers (the 2048-bit storage width).
const ZREG_STRIDE: i32 = 256;
/// Byte offset of the guest FPCR.
const FPCR_OFF: i32 = offset_of!(CpuState, fpcr) as i32;
/// Byte offset of `CpuState::jit_fp_tiny`, the tininess-boundary multiplier of
/// [crate::T1Config::fp_trap].
const FP_TINY_OFF: i32 = offset_of!(CpuState, jit_fp_tiny) as i32;
/// Byte offset of the guest FPSR.
const FPSR_OFF: i32 = offset_of!(CpuState, fpsr) as i32;
/// FPSR.IXC, the cumulative inexact flag.
const FPSR_IXC: i64 = 0x10;

/// The x86 default MXCSR control bits: all exceptions masked, round to nearest even, no
/// flush-to-zero and no denormals-are-zero.
const MXCSR_DEFAULT_CONTROL: i64 = 0x1f80;

/// Every MXCSR control bit (DAZ, the exception masks, the rounding mode and FZ); the low six
/// bits are the exception flags.
const MXCSR_CONTROL_MASK: i64 = 0xffc0;

/// `xmm0`: the first source, then the result.
const X0: u8 = 0;
/// `xmm1`: the second source.
const X1: u8 = 1;
/// `xmm2`: the addend of a fused multiply-add.
const X2: u8 = 2;
/// `xmm3`: a general temporary.
const X3: u8 = 3;
/// `xmm4`: the floating-point operand-classification temporary.
const X4: u8 = 4;
/// `xmm5`: the floating-point operand-classification temporary.
const X5: u8 = 5;
/// `xmm6`: the floating-point `min_normal` constant.
const X6: u8 = 6;
/// `xmm7`: the floating-point absolute-value mask.
const X7: u8 = 7;

/// The first host register of the block-local vector cache: `xmm8`..`xmm15`.
const VC_BASE: u8 = 4;
/// The first `VC_LOW` slots are `xmm4`..`xmm7`, which most templates use as temporaries:
/// they hold guest registers only in a block whose every template is [Native::lean].
const VC_LOW: usize = 4;
/// Number of cached guest vector registers.
pub(crate) const VC_SLOTS: usize = 12;

/// The block-local guest vector register cache.
///
/// Without it every template loads its sources from `CpuState::v` and stores its result back,
/// so a chain of dependent NEON instructions runs through store-to-load forwarding. With it, a
/// guest V register used inside one block lives in one of `xmm8`..`xmm15` (which no other
/// T1 template touches) from its first use until the compiler flushes it: before anything
/// that reads or writes `CpuState::v` behind the templates' back (a helper call, an SVE
/// template, a block exit) the dirty registers are written back, and before anything that
/// writes `CpuState::v` or clobbers the host vector registers the cache is dropped.
///
/// The model is a translation-time one: T1 blocks are straight-line code with side exits, so
/// the cache state at each instruction is known statically. When the guest can observe Z
/// ([crate::T1Config::neon_z_alias]) a write-back of a register a template wrote also marks
/// it in `CpuState::z_stale` (the lazy V/Z alias); a register that was only loaded, or only
/// conservatively dirty at a loop head, is written back without a mark, so a live upper Z
/// half survives a NEON read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VCache {
    enabled: bool,
    /// No new register is admitted: the resident set of a loop that uses more registers than
    /// there are slots. The others are read and written in `CpuState::v` directly.
    pinned: bool,
    slot: [Option<Reg>; VC_SLOTS],
    dirty: u16,
    /// The dirty slots a template really wrote (as opposed to a loop head's conservative
    /// dirtiness): with [VCache::z_alias] their write-back also marks `CpuState::z_stale`.
    /// A slot only read keeps its Z register untouched, so a live upper Z half survives.
    /// Always zero without [VCache::z_alias], so the cache state (and the code generated
    /// from it) is exactly what it was before the lazy alias existed.
    written: u16,
    /// The lazy V/Z alias is on ([crate::T1Config::neon_z_alias]).
    z_alias: bool,
    age: [u32; VC_SLOTS],
    tick: u32,
    /// The FP environment fact: on every path reaching this point, `FPCR == 0` and FPSR.IXC is
    /// set, so a floating-point template skips both checks (see [Emit::with_fp_bail]).
    ///
    /// It is a translation-time fact like the cached registers, and it dies with them: the
    /// compiler drops the cache before any instruction that is not a cache-aware template or a
    /// cache-transparent integer/memory instruction, and only those could write FPCR or clear
    /// FPSR (`MSR`, a helper call, an exit). Every NEON template keeps it: they only ever OR
    /// cumulative flags into FPSR, so a fact true before one is true after it, on its fast and
    /// its cold paths alike.
    fp_env: bool,
    /// The bail-out exit of the template that established [VCache::fp_env], pending until its
    /// cold helper path re-checks the environment in [VCache::reload_all].
    fp_recheck: Option<Label>,
    /// [crate::T1Config::fp_no_flags]: the arithmetic fast paths do not prove their FPSR
    /// flags (unsound opt-in; never set by default).
    fp_no_flags: bool,
    /// [crate::T1Config::fp_host_nan]: with `fp_no_flags`, a NaN result keeps the host's NaN
    /// (unsound opt-in; never set by default).
    fp_host_nan: bool,
    /// [crate::T1Config::fp_trap]: generated code runs with the host invalid, divide-by-zero,
    /// overflow and underflow exceptions unmasked, so the arithmetic fast paths are the bare
    /// operation at a recorded trap site.
    fp_trap: bool,
    /// Slots (bit n = slot n) whose register is known to hold zero in bits 127..64: the
    /// result of a scalar operation or an 8-byte load. A scalar binary64 operation on such a
    /// first operand needs no zero-extending move of its result. The fact belongs to the
    /// slot's current contents: [VCache::dst] and a load into the slot drop it, and a loop
    /// head starts without any.
    zx64: u16,
    /// Like [VCache::zx64] for bits 127..32 (binary32 scalars); a subset of it.
    zx96: u16,
    /// The low slots (`xmm4`..`xmm7`) may hold guest registers: every template of the block
    /// is [Native::lean], so nothing uses them as temporaries without saving them.
    low: bool,
}

impl VCache {
    /// A cache that never holds anything: every access goes to `CpuState::v`.
    pub(crate) const fn disabled() -> VCache {
        VCache {
            enabled: false,
            pinned: false,
            slot: [None; VC_SLOTS],
            dirty: 0,
            written: 0,
            z_alias: false,
            age: [0; VC_SLOTS],
            tick: 0,
            fp_env: false,
            fp_recheck: None,
            fp_no_flags: false,
            fp_host_nan: false,
            fp_trap: false,
            zx64: 0,
            zx96: 0,
            low: false,
        }
    }

    /// Allow (or forbid) the low slots for the code that follows; see [VCache::low]. Only
    /// while the cache is empty.
    pub(crate) fn set_low(&mut self, low: bool) {
        debug_assert!(self.slot.iter().all(Option::is_none));
        self.low = low;
    }

    /// How many guest registers the cache can hold at once.
    pub(crate) fn capacity(&self) -> usize {
        if self.low {
            VC_SLOTS
        } else {
            VC_SLOTS - VC_LOW
        }
    }

    /// The slots [VCache::alloc] may use, the ones without a temporary's number first.
    fn usable(&self) -> impl Iterator<Item = usize> {
        (VC_LOW..VC_SLOTS).chain(0..if self.low { VC_LOW } else { 0 })
    }

    /// Whether cache register `host` is known zero above its low 64 (`double`) or 32 bits.
    fn zero_extended(&self, host: u8, double: bool) -> bool {
        let Some(index) = host
            .checked_sub(VC_BASE)
            .filter(|&index| (index as usize) < VC_SLOTS)
        else {
            return false;
        };
        (if double { self.zx64 } else { self.zx96 }) & (1 << index) != 0
    }

    /// Record that guest `reg`, when it is resident, was just written with a value that is
    /// zero above its low 64 (`double`) or 32 bits.
    pub(crate) fn note_zero_extended(&mut self, reg: Reg, double: bool) {
        if let Some(index) = self.find(reg) {
            self.zx64 |= 1 << index;
            if !double {
                self.zx96 |= 1 << index;
            }
        }
    }

    /// Carry [crate::T1Config::fp_trap] (builder style).
    pub(crate) const fn with_fp_trap(mut self, trap: bool) -> VCache {
        self.fp_trap = trap;
        self
    }

    /// Carry the opt-in floating-point shortcuts (builder style); see
    /// [crate::T1Config::fp_no_flags] and [crate::T1Config::fp_host_nan].
    pub(crate) const fn with_fp_shortcuts(mut self, no_flags: bool, host_nan: bool) -> VCache {
        self.fp_no_flags = no_flags;
        self.fp_host_nan = no_flags && host_nan;
        self
    }

    /// An empty, enabled cache.
    pub(crate) const fn new(enabled: bool) -> VCache {
        VCache {
            enabled,
            ..VCache::disabled()
        }
    }

    /// Make every write-back of a written register mark `CpuState::z_stale` (builder style).
    pub(crate) const fn with_z_alias(mut self, z_alias: bool) -> VCache {
        self.z_alias = z_alias;
        self
    }

    /// Whether guest `reg` is cached with a value a template wrote that has not been written
    /// back yet: its `CpuState::z_stale` mark is then emitted by that write-back.
    pub(crate) fn holds_written(&self, reg: Reg) -> bool {
        self.find(reg)
            .is_some_and(|index| self.dirty & self.written & (1 << index) != 0)
    }

    /// Whether the cache may hold registers.
    pub(crate) const fn enabled(&self) -> bool {
        self.enabled
    }

    /// The cached registers and the dirty mask: everything a write-back depends on.
    pub(crate) const fn dirty_slots(&self) -> ([Option<Reg>; VC_SLOTS], u16, u16) {
        (self.slot, self.dirty, self.written)
    }

    /// Whether any cached register is dirty.
    pub(crate) const fn has_dirty(&self) -> bool {
        self.dirty != 0
    }

    /// Admit no further register (see [VCache::pinned]); `invalidate` lifts it.
    pub(crate) fn pin(&mut self) {
        self.pinned = true;
    }

    /// Whether guest `reg` is (or may become) cached.
    pub(crate) fn admits(&self, reg: Reg) -> bool {
        self.enabled && (!self.pinned || self.find(reg).is_some())
    }

    /// Mark every cached register dirty. A loop head does this so that the state there is a
    /// superset of the state at the back edge, whichever registers the body wrote.
    ///
    /// `written` is the set of guest registers (bit n = Vn) the loop body can write; those
    /// slots also count as written, the others stay read-only for the lazy V/Z alias.
    pub(crate) fn mark_all_dirty(&mut self, written: u32) {
        // A loop head: the back edge need not prove any zero-extension fact.
        self.zx64 = 0;
        self.zx96 = 0;
        for index in 0..VC_SLOTS {
            if let Some(reg) = self.slot[index] {
                self.dirty |= 1 << index;
                if self.z_alias && written & (1 << reg) != 0 {
                    self.written |= 1 << index;
                }
            }
        }
    }

    /// Whether this cache state can jump to a loop head whose state was `head`: the same
    /// register in every slot and no dirty register the head does not also treat as dirty.
    pub(crate) fn compatible_with(&self, head: &VCache) -> bool {
        self.slot == head.slot
            && self.dirty & !head.dirty == 0
            && self.written & !head.written == 0
            && self.pinned == head.pinned
            && (self.fp_env || !head.fp_env)
            && head.zx64 & !self.zx64 == 0
            && head.zx96 & !self.zx96 == 0
    }

    fn find(&self, reg: Reg) -> Option<usize> {
        self.slot.iter().position(|slot| *slot == Some(reg))
    }

    fn touch(&mut self, index: usize) {
        self.tick += 1;
        self.age[index] = self.tick;
    }

    /// A free slot, or the least recently used one after writing it back.
    fn alloc(&mut self, asm: &mut Assembler) -> Result<usize, T1Error> {
        if let Some(free) = self.usable().find(|&index| self.slot[index].is_none()) {
            return Ok(free);
        }
        let victim = self.usable().min_by_key(|&i| self.age[i]).unwrap_or(VC_LOW);
        self.write_back(asm, victim)?;
        self.slot[victim] = None;
        Ok(victim)
    }

    fn write_back(&mut self, asm: &mut Assembler, index: usize) -> Result<(), T1Error> {
        if let Some(reg) = self.store_back(asm, index)? {
            sync_z(asm, reg)?;
        }
        Ok(())
    }

    /// Store slot `index` to `CpuState::v` when it is dirty. Returns its register when the
    /// lazy V/Z alias needs a `CpuState::z_stale` mark for the store.
    fn store_back(&mut self, asm: &mut Assembler, index: usize) -> Result<Option<Reg>, T1Error> {
        let mut mark = None;
        if self.dirty & (1 << index) != 0
            && let Some(reg) = self.slot[index]
        {
            let mut off = VCache::disabled();
            sse_mem_raw(
                &mut Emit::new(asm, &mut off),
                &[0xF3],
                &[0x0F, 0x7F],
                VC_BASE + index as u8,
                v_mem(reg),
            )?;
            if self.z_alias && self.written & (1 << index) != 0 {
                mark = Some(reg);
            }
            self.dirty &= !(1 << index);
            self.written &= !(1 << index);
        }
        Ok(mark)
    }

    /// Write every dirty register back to `CpuState::v`; the cached copies stay valid.
    ///
    /// The register stores come first and the alias marks after them: stores retire to the
    /// cache at one line per cycle unless neighbours hit the same line, and a hot loop that
    /// writes its registers back every iteration is bound by exactly that.
    pub(crate) fn flush(&mut self, asm: &mut Assembler) -> Result<(), T1Error> {
        let mut marks = 0u32;
        for index in 0..VC_SLOTS {
            if let Some(reg) = self.store_back(asm, index)? {
                marks |= 1 << reg;
            }
        }
        emit_z_marks(asm, marks)
    }

    /// Reload every cached register from `CpuState::v` without changing the cache state: the
    /// cold path of a template whose helper call clobbered the host vector registers (and
    /// wrote its result to memory) rejoins the fast path's state this way.
    ///
    /// When that template established the FP environment fact, the fast path's state includes
    /// it, so the cold path re-checks the environment first and leaves through the template's
    /// bail-out exit when it does not hold (the helper ran the instruction with every register
    /// architectural, so the exit resumes at the next one).
    pub(crate) fn reload_all(&mut self, asm: &mut Assembler) -> Result<(), T1Error> {
        if let Some(bail) = self.fp_recheck.take() {
            emit_fp_env_check(asm, bail)?;
        }
        let mut off = VCache::disabled();
        let emit = &mut Emit::new(asm, &mut off);
        for (index, slot) in self.slot.iter().enumerate() {
            if let Some(reg) = *slot {
                sse_mem_raw(
                    emit,
                    &[0xF3],
                    &[0x0F, 0x6F],
                    VC_BASE + index as u8,
                    v_mem(reg),
                )?;
            }
        }
        Ok(())
    }

    /// Write back one register (before something reads its `CpuState::v` bytes directly).
    pub(crate) fn flush_reg(&mut self, asm: &mut Assembler, reg: Reg) -> Result<(), T1Error> {
        if let Some(index) = self.find(reg) {
            self.write_back(asm, index)?;
        }
        Ok(())
    }

    /// Forget every cached register. The caller has flushed whatever must survive.
    pub(crate) fn invalidate(&mut self) {
        debug_assert!(self.dirty == 0, "dropping a dirty vector cache");
        self.slot = [None; VC_SLOTS];
        self.dirty = 0;
        self.written = 0;
        self.pinned = false;
        self.fp_env = false;
        self.fp_recheck = None;
        self.zx64 = 0;
        self.zx96 = 0;
    }

    /// The host register holding guest `reg`, loading it first when it is not cached.
    pub(crate) fn src(&mut self, asm: &mut Assembler, reg: Reg) -> Result<u8, T1Error> {
        if let Some(index) = self.find(reg) {
            self.touch(index);
            return Ok(VC_BASE + index as u8);
        }
        let index = self.alloc(asm)?;
        let mut off = VCache::disabled();
        sse_mem_raw(
            &mut Emit::new(asm, &mut off),
            &[0xF3],
            &[0x0F, 0x6F],
            VC_BASE + index as u8,
            v_mem(reg),
        )?;
        self.zx64 &= !(1 << index);
        self.zx96 &= !(1 << index);
        self.slot[index] = Some(reg);
        self.touch(index);
        Ok(VC_BASE + index as u8)
    }

    /// The host register that will hold a new value of guest `reg` (marked dirty).
    pub(crate) fn dst(&mut self, asm: &mut Assembler, reg: Reg) -> Result<u8, T1Error> {
        let index = match self.find(reg) {
            Some(index) => index,
            None => self.alloc(asm)?,
        };
        self.slot[index] = Some(reg);
        self.zx64 &= !(1 << index);
        self.zx96 &= !(1 << index);
        self.dirty |= 1 << index;
        if self.z_alias {
            self.written |= 1 << index;
        }
        self.touch(index);
        Ok(VC_BASE + index as u8)
    }
}

/// An assembler plus the vector cache the templates read and write through.
pub(crate) struct Emit<'a> {
    asm: &'a mut Assembler,
    vc: &'a mut VCache,
    /// Guest-memory accesses the template emitted, each with the vector cache state there
    /// (see [Emit::guest_access]).
    sites: Vec<(Label, VCache)>,
    /// Host instructions that may raise an unmasked FP exception under
    /// [crate::T1Config::fp_trap], each with the label the trapped thread resumes at (the
    /// template's flag-exact path, entered with the registers of the trap).
    fp_sites: Vec<(Label, Label)>,
    /// The caller moves a template's cold tail out of line (see [Emit::cold_from]).
    split: bool,
    /// Where the template's cold tail starts: everything from this offset on is reached only
    /// by branches, and the fast path before it falls through to the template's end.
    cold: Option<usize>,
    /// The caller's FP-environment bail-out exit (see [Emit::with_fp_bail]).
    fp_bail: Option<Label>,
    /// Whether the template jumps (or makes its cold path jump) to [Emit::fp_bail].
    fp_bail_used: bool,
}

impl<'a> Emit<'a> {
    pub(crate) fn new(asm: &'a mut Assembler, vc: &'a mut VCache) -> Emit<'a> {
        Emit {
            asm,
            vc,
            sites: Vec::new(),
            fp_sites: Vec::new(),
            split: false,
            cold: None,
            fp_bail: None,
            fp_bail_used: false,
        }
    }

    /// Like [Emit::new], for a caller that moves the cold tail a template marks (with
    /// [Emit::cold_from]) after the block's exits, so the fast path runs straight through.
    pub(crate) fn splitting(asm: &'a mut Assembler, vc: &'a mut VCache) -> Emit<'a> {
        Emit {
            asm,
            vc,
            sites: Vec::new(),
            fp_sites: Vec::new(),
            split: true,
            cold: None,
            fp_bail: None,
            fp_bail_used: false,
        }
    }

    /// Give a floating-point template an exit to the next instruction, which lets it hoist the
    /// FP environment guard (`FPCR == 0` and FPSR.IXC set) for the rest of the block.
    ///
    /// The first FP template after the vector cache was (re)started checks the environment as
    /// before and establishes [VCache::fp_env]; every later one skips both checks. The fact
    /// must then hold on every path out of the establishing template, so its cold paths
    /// re-check the environment once they have completed the instruction and, when it still
    /// does not hold (a non-default FPCR, or an exact first operation with IXC still clear),
    /// leave through `bail`. The caller binds `bail` to an exit to the next instruction with
    /// the template's flag state when [Emit::fp_bail_used] reports it was taken; at the jump
    /// every guest vector register is architectural in `CpuState::v`.
    pub(crate) fn with_fp_bail(mut self, bail: Label) -> Emit<'a> {
        self.fp_bail = Some(bail);
        self
    }

    /// Whether the template needs the exit given to [Emit::with_fp_bail].
    pub(crate) fn fp_bail_used(&self) -> bool {
        self.fp_bail_used
    }

    /// The FP environment guard of a template that needs only `FPCR == 0`: nothing when the
    /// block already proved it, otherwise `cmp [FPCR], 0; jne slow`.
    fn fpcr_guard(&mut self, slow: Label) -> Result<(), T1Error> {
        if self.vc.fp_env {
            return Ok(());
        }
        self.asm
            .alu_mi(AluOp::Cmp, &Mem::base(STATE).disp(FPCR_OFF), 0, Size::D32)?;
        self.asm.jcc(X86Cond::Ne, slow)?;
        Ok(())
    }

    /// How an FP template treats the environment guard: already proved, established here
    /// (with the bail-out exit), or checked here alone.
    fn fp_env_mode(&self) -> FpEnv {
        if self.vc.fp_env {
            FpEnv::Known
        } else if let (true, Some(bail)) = (self.vc.enabled, self.fp_bail) {
            FpEnv::Establish(bail)
        } else {
            FpEnv::Check
        }
    }

    /// Mark the next instruction as a direct guest-memory access: the compiler gives it a
    /// recovery stub for a host fault, built with the vector cache state at this point.
    fn guest_access(&mut self) -> Result<(), T1Error> {
        let label = self.asm.label();
        self.asm.bind(label)?;
        self.sites.push((label, *self.vc));
        Ok(())
    }

    /// The guest-memory accesses marked so far (see [Emit::guest_access]).
    pub(crate) fn take_sites(&mut self) -> Vec<(Label, VCache)> {
        core::mem::take(&mut self.sites)
    }

    /// The FP trap sites marked so far: `(site, resume)` labels.
    pub(crate) fn take_fp_sites(&mut self) -> Vec<(Label, Label)> {
        core::mem::take(&mut self.fp_sites)
    }

    /// The offset of the cold tail the template marked, if any.
    pub(crate) fn cold_from(&self) -> Option<usize> {
        self.cold
    }

    /// End the fast path here: with a splitting caller it falls through to the template's end
    /// and the code from here on moves out of line; otherwise it jumps to `end`.
    fn end_fast_path(&mut self, end: Label) -> Result<(), T1Error> {
        if self.split && self.cold.is_none() {
            self.cold = Some(self.asm.len());
            Ok(())
        } else {
            self.asm.jmp(end)?;
            Ok(())
        }
    }

    /// The guest register whose whole 16-byte `CpuState::v` slot starts at `disp`, when the
    /// cache is enabled.
    fn cacheable_vreg(&self, disp: i32) -> Option<Reg> {
        let off = disp - V_OFF;
        if self.vc.enabled && off >= 0 && off % VREG_STRIDE == 0 && off / VREG_STRIDE < 32 {
            let reg = (off / VREG_STRIDE) as Reg;
            self.vc.admits(reg).then_some(reg)
        } else {
            None
        }
    }

    /// Like [Emit::cacheable_vreg], for a source operand.
    fn cached_vreg(&self, disp: i32) -> Option<Reg> {
        self.cacheable_vreg(disp)
    }

    /// The cache register already holding the guest vector at `disp`, without emitting code.
    fn resident(&self, disp: i32) -> Option<u8> {
        let reg = self.cached_vreg(disp)?;
        self.vc.find(reg).map(|index| VC_BASE + index as u8)
    }

    /// The register to read the 16-byte guest vector at `disp` from: its cache register when
    /// resident (no code), otherwise `scratch` after a load.
    pub(crate) fn operand(&mut self, scratch: u8, disp: i32) -> Result<u8, T1Error> {
        if let Some(host) = self.resident(disp) {
            return Ok(host);
        }
        load_v128(self, scratch, disp)?;
        Ok(scratch)
    }

    /// The cache register of guest `reg` holding its current value and marked as written,
    /// for an accumulating template that updates it in place; `None` without the cache.
    pub(crate) fn accumulator(&mut self, reg: Reg) -> Result<Option<u8>, T1Error> {
        if self.cacheable_vreg(v_mem(reg)).is_none() {
            return Ok(None);
        }
        self.vsrc(reg)?;
        Ok(Some(self.vdst(reg)?))
    }

    fn vsrc(&mut self, reg: Reg) -> Result<u8, T1Error> {
        self.vc.src(self.asm, reg)
    }

    fn vdst(&mut self, reg: Reg) -> Result<u8, T1Error> {
        self.vc.dst(self.asm, reg)
    }

    /// Make `CpuState::v[reg]` current before a template reads its bytes directly.
    fn vflush_reg(&mut self, reg: Reg) -> Result<(), T1Error> {
        self.vc.flush_reg(self.asm, reg)
    }
}

/// The lane constants of the vector arithmetic result checks, reached through
/// [crate::call::CallFrame] (`mov rax, [rdi + FRAME_PTR_OFF]; mov rax, [rax + FP_CONSTS_OFF]`) so generated code names no
/// absolute host address. Four 16-byte rows per format, binary32 first:
///
/// * row 0: the magnitude mask;
/// * row 1: the largest finite magnitude (a lane above it is an infinity or a NaN);
/// * row 2: twice the smallest normal plus the sign bias, subtracted from the magnitude;
/// * row 3: the signed limit of that difference: anything above it is a magnitude below
///   twice the smallest normal (zero and the underflow range) or an infinity/NaN.
#[repr(C, align(16))]
struct FpConsts {
    single: [[u32; 4]; 4],
    double: [[u64; 2]; 4],
}

static FP_CONSTS: FpConsts = FpConsts {
    single: [
        [0x7FFF_FFFF; 4],
        [0x7F7F_FFFF; 4],
        [0x8100_0000; 4],
        [0xFE7F_FFFF; 4],
    ],
    double: [
        [0x7FFF_FFFF_FFFF_FFFF; 2],
        [0x7FEF_FFFF_FFFF_FFFF; 2],
        [0x8020_0000_0000_0000; 2],
        [0xFFCF_FFFF_FFFF_FFFF; 2],
    ],
};

/// The address [crate::call::CallFrame] publishes for the generated code.
pub(crate) fn fp_consts_addr() -> u64 {
    core::ptr::addr_of!(FP_CONSTS) as u64
}

/// See [Emit::fp_env_mode].
#[derive(Clone, Copy)]
enum FpEnv {
    Known,
    Establish(Label),
    Check,
}

/// `mov dword [rsp - 4], value; ldmxcsr [rsp - 4]` (the red zone; no register or flag changes).
pub(crate) fn emit_mxcsr_load(asm: &mut Assembler, value: u32) -> Result<(), T1Error> {
    let v = value.to_le_bytes();
    asm.raw(&[0xC7, 0x44, 0x24, 0xFC, v[0], v[1], v[2], v[3]])?;
    asm.raw(&[0x0F, 0xAE, 0x54, 0x24, 0xFC])?;
    Ok(())
}

/// Park `xmm4`..`xmm7` in the red zone (`[rsp - 0x60, rsp - 0x20)`), or with `restore` bring
/// them back: `movdqu [rsp + disp8], xmm` / `movdqu xmm, [rsp + disp8]`.
fn emit_low_xmm(asm: &mut Assembler, restore: bool) -> Result<(), T1Error> {
    for index in 0..4u8 {
        asm.raw(&[
            0xF3,
            0x0F,
            if restore { 0x6F } else { 0x7F },
            0x44 | ((4 + index) << 3),
            0x24,
            0xA0 + 0x10 * index,
        ])?;
    }
    Ok(())
}

/// `cmp [FPCR], 0; jne bail; test [FPSR], IXC; je bail`: leave unless the FP environment fact
/// (see [VCache::fp_env]) holds.
fn emit_fp_env_check(asm: &mut Assembler, bail: Label) -> Result<(), T1Error> {
    asm.alu_mi(AluOp::Cmp, &Mem::base(STATE).disp(FPCR_OFF), 0, Size::D32)?;
    asm.jcc(X86Cond::Ne, bail)?;
    asm.test_mi(&Mem::base(STATE).disp(FPSR_OFF), FPSR_IXC, Size::D32)?;
    asm.jcc(X86Cond::E, bail)?;
    Ok(())
}

impl core::ops::Deref for Emit<'_> {
    type Target = Assembler;

    fn deref(&self) -> &Assembler {
        self.asm
    }
}

impl core::ops::DerefMut for Emit<'_> {
    fn deref_mut(&mut self) -> &mut Assembler {
        self.asm
    }
}

/// The integer three-same operations this module emits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum IntOp {
    /// `ADD Vd.T, Vn.T, Vm.T`.
    Add,
    /// `SUB Vd.T, Vn.T, Vm.T`.
    Sub,
    /// `AND Vd.16B, Vn.16B, Vm.16B` (the whole-register bitwise and).
    And,
    /// `ORR Vd.16B, Vn.16B, Vm.16B`.
    Orr,
    /// `EOR Vd.16B, Vn.16B, Vm.16B`.
    Eor,
    /// `CMEQ Vd.T, Vn.T, Vm.T` (quiet: never raises FPSR).
    CmEq,
    /// `CMGT Vd.T, Vn.T, Vm.T` (signed compare).
    CmGt,
    /// `SMAX Vd.T, Vn.T, Vm.T` (signed maximum).
    SMax,
    /// `UMAX Vd.T, Vn.T, Vm.T` (unsigned maximum).
    UMax,
    /// `SMIN Vd.T, Vn.T, Vm.T` (signed minimum).
    SMin,
    /// `UMIN Vd.T, Vn.T, Vm.T` (unsigned minimum).
    UMin,
    /// `SABD Vd.T, Vn.T, Vm.T` (signed absolute difference).
    SAbd,
    /// `UABD Vd.T, Vn.T, Vm.T` (unsigned absolute difference).
    UAbd,
    /// `SABA Vd.T, Vn.T, Vm.T` (signed absolute difference accumulate).
    SAba,
    /// `UABA Vd.T, Vn.T, Vm.T` (unsigned absolute difference accumulate).
    UAba,
    /// `SQADD Vd.T, Vn.T, Vm.T` (signed saturating add).
    SqAdd,
    /// `UQADD Vd.T, Vn.T, Vm.T` (unsigned saturating add).
    UqAdd,
    /// `SQSUB Vd.T, Vn.T, Vm.T` (signed saturating subtract).
    SqSub,
    /// `UQSUB Vd.T, Vn.T, Vm.T` (unsigned saturating subtract).
    UqSub,
    /// `SHADD Vd.T, Vn.T, Vm.T` (signed halving add).
    ShAdd,
    /// `UHADD Vd.T, Vn.T, Vm.T` (unsigned halving add).
    UhAdd,
    /// `SHSUB Vd.T, Vn.T, Vm.T` (signed halving subtract).
    ShSub,
    /// `UHSUB Vd.T, Vn.T, Vm.T` (unsigned halving subtract).
    UhSub,
    /// `SRHADD Vd.T, Vn.T, Vm.T` (signed rounding halving add).
    SrhAdd,
    /// `URHADD Vd.T, Vn.T, Vm.T` (unsigned rounding halving add).
    UrhAdd,
    /// `MUL Vd.T, Vn.T, Vm.T` (the low half of the product).
    Mul,
}

/// The by-element multiply family.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ElemOp {
    /// `MUL Vd.T, Vn.T, Vm.Ts[index]`.
    Mul,
    /// `MLA Vd.T, Vn.T, Vm.Ts[index]`.
    Mla,
    /// `MLS Vd.T, Vn.T, Vm.Ts[index]`.
    Mls,
}

/// The across-lane reductions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AcrossOp {
    /// `ADDV Bd, Vn.T`.
    AddV,
    /// `SMAXV Bd, Vn.T`.
    SMaxV,
    /// `UMAXV Bd, Vn.T`.
    UMaxV,
    /// `SMINV Bd, Vn.T`.
    SMinV,
    /// `UMINV Bd, Vn.T`.
    UMinV,
}

/// Shifts by immediate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ShiftOp {
    /// `SHL Vd.T, Vn.T, #amount`.
    Shl,
    /// `SSHR Vd.T, Vn.T, #amount` (arithmetic).
    Sshr,
    /// `USHR Vd.T, Vn.T, #amount` (logical).
    Ushr,
}

/// Two-register miscellaneous integer operations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum UnOp {
    /// `ABS Vd.T, Vn.T`.
    Abs,
    /// `NEG Vd.T, Vn.T`.
    Neg,
}

/// The REV shapes, each a byte permutation of the whole register.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RevOp {
    /// `REV16 Vd.8B/.16B`: swap the two bytes of every 16-bit group.
    Rev16,
    /// `REV32 Vd.8B/.16B`: reverse every 32-bit group.
    Rev32Bytes,
    /// `REV32 Vd.4H/.8H`: swap the two halfwords of every 32-bit group.
    Rev32Halfwords,
    /// `REV64 Vd.8B/.16B`: reverse every 64-bit group.
    Rev64Bytes,
    /// `REV64 Vd.4H/.8H`: swap the four halfwords of every 64-bit group.
    Rev64Halfwords,
    /// `REV64 Vd.2S/.4S`: swap the two words of every 64-bit group.
    Rev64Words,
}

/// The floating-point operations that raise no IEEE exception for non-NaN operands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum NoExcOp {
    /// FMAX/FMAXNM (identical without a NaN operand).
    Max,
    /// FMIN/FMINNM.
    Min,
    /// FCMEQ (register).
    CmEq,
    /// FCMGE (register).
    CmGe,
    /// FCMGT (register).
    CmGt,
    /// FCMEQ #0.
    CmEq0,
    /// FCMGE #0.
    CmGe0,
    /// FCMGT #0.
    CmGt0,
    /// FCMLE #0.
    CmLe0,
    /// FCMLT #0.
    CmLt0,
}

/// The floating-point three-same operations this module emits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FpOp {
    /// `FADD Vd.T, Vn.T, Vm.T`.
    Add,
    /// `FSUB Vd.T, Vn.T, Vm.T`.
    Sub,
    /// `FMUL Vd.T, Vn.T, Vm.T`.
    Mul,
    /// `FDIV Vd.T, Vn.T, Vm.T`.
    Div,
    /// `FSQRT Vd.T, Vn.T` (the template's Vm is Vn).
    Sqrt,
    /// `FMLA Vd.T, Vn.T, Vm.T` (fused `Vd + Vn * Vm`).
    Mla,
    /// `FMLS Vd.T, Vn.T, Vm.T` (fused `Vd - Vn * Vm`).
    Mls,
}

/// A native NEON template, selected at translation time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Native {
    /// `ADD/SUB/AND/ORR/EOR/CMEQ/CMGT Vd.T, Vn.T, Vm.T`.
    ThreeSame {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        /// Element width in bits (8, 16, 32 or 64).
        size: u8,
        op: IntOp,
    },
    /// `SHL/SSHR/USHR Vd.T, Vn.T, #amount`.
    Shift {
        vd: Reg,
        vn: Reg,
        q: bool,
        size: u8,
        op: ShiftOp,
        amount: u8,
    },
    /// `ABS/NEG Vd.T, Vn.T`.
    Unary {
        vd: Reg,
        vn: Reg,
        q: bool,
        size: u8,
        op: UnOp,
    },
    /// `REV16/REV32/REV64 Vd.T, Vn.T`.
    Rev {
        vd: Reg,
        vn: Reg,
        q: bool,
        op: RevOp,
    },
    /// `FADD/FSUB/FMUL/FDIV/FMLA/FMLS Vd.T, Vn.T, Vm.T`.
    Fp {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        double: bool,
        op: FpOp,
        /// The by-element forms: the lane of Vm every lane uses.
        elem: Option<u8>,
    },
    /// `MUL/MLA/MLS Vd.T, Vn.T, Vm.Ts[index]` (by element).
    ByElement {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        /// Element width in bits (16 or 32).
        size: u8,
        /// The scalar lane index inside Vm.
        index: u8,
        op: ElemOp,
    },
    /// `ADDV/SMAXV/UMAXV/SMINV/UMINV Bd, Vn.T` (across lanes).
    Across {
        vd: Reg,
        vn: Reg,
        q: bool,
        /// Source element width in bits (8, 16 or 32).
        size: u8,
        op: AcrossOp,
    },
    /// `LD1R {Vt.T}, [Xn]` and its post-index form.
    Ld1r {
        rt: Reg,
        rn: Reg,
        /// Post-index register, or 31 for the immediate form.
        rm: Reg,
        /// Whether the encoding has the post-index R bit set.
        writeback: bool,
        q: bool,
        /// Element width in bits (8, 16, 32 or 64).
        size: u8,
    },
    /// `SSHL/USHL Vd.T, Vn.T, Vm.T` at 8/16-bit elements.
    ///
    /// The host variable shift applies one count to every lane, so the template fast-paths a
    /// broadcast count and takes the helper for a genuinely per-lane one.
    ShiftReg {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        /// Element width in bits (8 or 16).
        size: u8,
        /// `true` for SSHL (arithmetic right shift), `false` for USHL.
        signed: bool,
    },
    /// Scalar `FADD/FSUB/FMUL/FDIV Sd/Dd, Sn/Dn, Sm/Dm`: the vector FP fast path on lane 0,
    /// with the same helper fallback.
    FpScalar {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        double: bool,
        op: FpOp,
    },
    /// FMAX/FMIN/FMAXNM/FMINNM and the FP compares (vector, or scalar max/min): exact for
    /// non-NaN operands (no exception, the architecture's signed-zero rule); a NaN operand or
    /// a non-default FPCR takes the helper.
    FpNoExc {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        double: bool,
        scalar: bool,
        op: NoExcOp,
    },
    /// `FCMP/FCMPE Sn/Dn, Sm/Dm` (or `#0.0`): `ucomiss/ucomisd` sets the ordered outcome and
    /// the template writes the NZCV tuple to `CpuState::nzcv`. An unordered comparison (a NaN
    /// operand, where FPSR.IOC depends on the NaN kind and the instruction) and a non-default
    /// FPCR take the helper.
    FpCmp {
        rn: Reg,
        rm: Reg,
        zero: bool,
        signal: bool,
        double: bool,
    },
    /// `FCCMP/FCCMPE Sn/Dn, Sm/Dm, #nzcv, cond`: the FCMP template when the condition holds
    /// (decided from the parked tuple), the immediate tuple otherwise.
    FpCcmp {
        rn: Reg,
        rm: Reg,
        cond: u8,
        nzcv: u8,
        double: bool,
    },
    /// `FCSEL Sd/Dd, Sn/Dn, Sm/Dm, cond`, decided from the parked `CpuState::nzcv`.
    FpCsel {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        /// The condition code (rox_a64::Cond as its 4-bit encoding).
        cond: u8,
        double: bool,
    },
    /// `FCVT Dd, Sn` / `FCVT Sd, Dn`. Widening is exact (a NaN operand takes the helper);
    /// narrowing uses the IXC-preset fast path (a normal result while FPSR.IXC is already set).
    FpCvt { vd: Reg, vn: Reg, to_double: bool },
    /// `FCVTZS/FCVTZU Wd/Xd, Sn/Dn` (result in `rax`): truncation with an inexact check; NaN,
    /// out-of-range and negative-unsigned operands take the helper.
    Fcvtz {
        rd: Reg,
        vn: Reg,
        unsigned: bool,
        is_64: bool,
        double: bool,
        /// The `roundsd` mode applied before the truncation: `None` for FCVTZ*, 0/1/2 for
        /// FCVTN*/FCVTM*/FCVTP* (nearest even, toward minus, toward plus infinity).
        round: Option<u8>,
    },
    /// `FRINTN/FRINTM/FRINTP/FRINTZ/FRINTI/FRINTX Sd/Dd, Sn/Dn`: `roundsd` with the precision
    /// exception suppressed; FRINTX records IXC itself when the result differs. NaN operands
    /// and a non-default FPCR take the helper.
    Frint {
        vd: Reg,
        vn: Reg,
        double: bool,
        mode: u8,
        exact: bool,
    },
    /// `FRINTN/M/P/Z/A/X/I Vd.T, Vn.T` (vector): NaN lanes and a non-default FPCR take the
    /// helper; FRINTX records IXC when a lane changed.
    FrintVec {
        vd: Reg,
        vn: Reg,
        q: bool,
        double: bool,
        mode: u8,
        exact: bool,
    },
    /// `FMAXNMV/FMINNMV/FMAXV/FMINV Sd, Vn.4S`: two pairwise max/min steps with the
    /// signed-zero rule; a NaN lane or a non-default FPCR takes the helper.
    FpAcross { vd: Reg, vn: Reg, max: bool },
    /// `LD1/ST1 {Vt.T}[index], [Xn]` (single structure, one lane), with the post-index forms.
    LdStLane {
        rt: Reg,
        rn: Reg,
        rm: Reg,
        writeback: bool,
        load: bool,
        /// Element width in bits.
        size: u8,
        index: u8,
    },
    /// `FCVTL/FCVTL2 Vd.2D, Vn.2S/4S` (exact widening; a NaN lane takes the helper).
    Fcvtl { vd: Reg, vn: Reg, upper: bool },
    /// `SCVTF Vd.2D, Vn.2D` (two scalar conversions, IXC set when one is inexact).
    Scvtf2d { vd: Reg, vn: Reg },
    /// `SCVTF Vd.4S/2S, Vn` (`to_float`) and `FCVTZS Vd.4S/2S, Vn` at 32-bit lanes.
    VecCvt {
        vd: Reg,
        vn: Reg,
        q: bool,
        to_float: bool,
    },
    /// `SCVTF/UCVTF Sd/Dd, Wn/Xn`: the host conversion in the default FP environment. The
    /// only exception an integer conversion can raise is IXC, which the template sets itself
    /// when converting the result back does not give the source. A non-default FPCR or an
    /// unsigned 64-bit source with the top bit set takes the helper.
    Cvtf {
        vd: Reg,
        rn: Reg,
        unsigned: bool,
        is_64: bool,
        double: bool,
    },
    /// `LD1/ST1 {Vt.T - Vt+n.T}, [Xn]` (multiple structures, one to four registers, no
    /// interleave) and the post-index forms; the writeback is applied by the compiler.
    Ld1Multi {
        rt: Reg,
        rn: Reg,
        /// Post-index register, or 31 for the immediate form.
        rm: Reg,
        writeback: bool,
        load: bool,
        q: bool,
        /// Number of consecutive registers (1..4).
        count: u8,
    },
    /// `LD2 {Vt.T, Vt+1.T}, [Xn]` at .16b/.8h/.4s/.2d (and the post-index forms).
    Ld2 {
        rt: Reg,
        rn: Reg,
        rm: Reg,
        writeback: bool,
        size: u8,
    },
    /// `LD4 {Vt.T - Vt+3.T}, [Xn]` at .16b/.8h/.4s (and the post-index forms): load 64
    /// bytes and de-interleave them into four consecutive registers.
    Ld4 {
        rt: Reg,
        rn: Reg,
        /// Post-index register, or 31 for the immediate form.
        rm: Reg,
        writeback: bool,
        /// Element width in bits (8, 16 or 32).
        size: u8,
    },
    /// The second wave of integer templates (see [extra]).
    Extra(extra::Extra),
    /// `AESE/AESD Vd.16B, Vn.16B` and `AESMC/AESIMC Vd.16B, Vn.16B` on AES-NI.
    Aes {
        vd: Reg,
        vn: Reg,
        op: rox_a64::AesOp,
    },
}

impl Native {
    /// Whether the template needs a helper call as its cold fallback.
    ///
    /// The floating-point templates and the shift-by-register templates do. Every other
    /// integer template is exact for every operand.
    pub(crate) const fn needs_helper(self) -> bool {
        matches!(
            self,
            Native::Fp { .. }
                | Native::FpScalar { .. }
                | Native::ShiftReg { .. }
                | Native::Cvtf { .. }
                | Native::FpCmp { .. }
                | Native::FpCcmp { .. }
                | Native::FpNoExc { .. }
                | Native::FpCvt { .. }
                | Native::Fcvtz { .. }
                | Native::VecCvt { .. }
                | Native::Fcvtl { .. }
                | Native::Scvtf2d { .. }
                | Native::Frint { .. }
                | Native::FrintVec { .. }
                | Native::FpAcross { .. }
        )
    }

    /// The guest vector register the template writes, if any.
    pub(crate) const fn dest(self) -> Option<Reg> {
        Some(match self {
            Native::ThreeSame { vd, .. }
            | Native::Shift { vd, .. }
            | Native::Unary { vd, .. }
            | Native::Rev { vd, .. }
            | Native::Fp { vd, .. }
            | Native::FpScalar { vd, .. }
            | Native::Cvtf { vd, .. }
            | Native::ByElement { vd, .. }
            | Native::Across { vd, .. }
            | Native::Aes { vd, .. }
            | Native::ShiftReg { vd, .. } => vd,
            Native::Ld1r { rt, .. } => rt,
            Native::Ld1Multi { .. }
            | Native::Ld4 { .. }
            | Native::Ld2 { .. }
            | Native::FpCmp { .. }
            | Native::FpCcmp { .. } => return None,
            Native::FpCsel { vd, .. }
            | Native::FpNoExc { vd, .. }
            | Native::FpCvt { vd, .. }
            | Native::VecCvt { vd, .. }
            | Native::Fcvtl { vd, .. }
            | Native::Scvtf2d { vd, .. }
            | Native::Frint { vd, .. }
            | Native::FrintVec { vd, .. }
            | Native::FpAcross { vd, .. } => vd,
            Native::LdStLane { rt, load: true, .. } => rt,
            Native::LdStLane { .. } => return None,
            Native::Fcvtz { .. } => return None,
            Native::Extra(extra) => return extra.dest(),
        })
    }

    /// Every guest vector register the template may read or write (an over-approximation),
    /// as a list and its length.
    pub(crate) const fn vregs(self) -> ([Reg; 4], usize) {
        match self {
            Native::ThreeSame { vd, vn, vm, .. }
            | Native::Fp { vd, vn, vm, .. }
            | Native::FpScalar { vd, vn, vm, .. }
            | Native::ByElement { vd, vn, vm, .. }
            | Native::ShiftReg { vd, vn, vm, .. } => ([vd, vn, vm, 0], 3),
            Native::Shift { vd, vn, .. }
            | Native::Unary { vd, vn, .. }
            | Native::Rev { vd, vn, .. }
            | Native::Aes { vd, vn, .. }
            | Native::Across { vd, vn, .. } => ([vd, vn, 0, 0], 2),
            Native::Ld1r { rt, .. } => ([rt, 0, 0, 0], 1),
            Native::Cvtf { vd, .. } => ([vd, 0, 0, 0], 1),
            Native::FpCmp { rn, rm, .. } | Native::FpCcmp { rn, rm, .. } => ([rn, rm, 0, 0], 2),
            Native::FpCvt { vd, vn, .. }
            | Native::VecCvt { vd, vn, .. }
            | Native::Fcvtl { vd, vn, .. }
            | Native::Frint { vd, vn, .. }
            | Native::FrintVec { vd, vn, .. }
            | Native::FpAcross { vd, vn, .. }
            | Native::Scvtf2d { vd, vn } => ([vd, vn, 0, 0], 2),
            Native::LdStLane { rt, .. } => ([rt, 0, 0, 0], 1),
            Native::Fcvtz { vn, .. } => ([vn, 0, 0, 0], 1),
            Native::FpCsel { vd, vn, vm, .. } | Native::FpNoExc { vd, vn, vm, .. } => {
                ([vd, vn, vm, 0], 3)
            }
            Native::Ld1Multi { rt, count, .. } => (
                [rt, (rt + 1) % 32, (rt + 2) % 32, (rt + 3) % 32],
                count as usize,
            ),
            Native::Ld4 { rt, .. } => ([rt, (rt + 1) % 32, (rt + 2) % 32, (rt + 3) % 32], 4),
            Native::Ld2 { rt, .. } => ([rt, (rt + 1) % 32, 0, 0], 2),
            Native::Extra(extra) => {
                let (list, len) = extra.vregs();
                ([list[0], list[1], list[2], 0], len)
            }
        }
    }

    /// The post-index writeback a memory template leaves to the compiler:
    /// `(rn, rm, immediate increment)`.
    pub(crate) const fn post_index(self) -> Option<(Reg, Reg, u64)> {
        match self {
            Native::Ld1r {
                rn,
                rm,
                writeback: true,
                size,
                ..
            } => Some((rn, rm, (size / 8) as u64)),
            Native::Ld1Multi {
                rn,
                rm,
                writeback: true,
                q,
                count,
                ..
            } => Some((rn, rm, count as u64 * if q { 16 } else { 8 })),
            Native::Ld4 {
                rn,
                rm,
                writeback: true,
                ..
            } => Some((rn, rm, 64)),
            Native::Ld2 {
                rn,
                rm,
                writeback: true,
                ..
            } => Some((rn, rm, 32)),
            Native::LdStLane {
                rn,
                rm,
                writeback: true,
                size,
                ..
            } => Some((rn, rm, (size / 8) as u64)),
            _ => None,
        }
    }

    /// The guest memory a structure template touches at its base: the byte count and
    /// whether it is a load (system mode proves the whole span through the inline TLB).
    pub(crate) const fn memory_access(self) -> Option<(i32, bool)> {
        match self {
            Native::Ld1r { size, .. } => Some(((size / 8) as i32, true)),
            Native::Ld1Multi { load, q, count, .. } => {
                Some((count as i32 * if q { 16 } else { 8 }, load))
            }
            Native::Ld4 { .. } => Some((64, true)),
            Native::Ld2 { .. } => Some((32, true)),
            Native::LdStLane { load, size, .. } => Some(((size / 8) as i32, load)),
            _ => None,
        }
    }

    /// The guest general register the compiler loads into `rax` before the template.
    pub(crate) const fn gpr_in(self) -> Option<Reg> {
        match self {
            Native::Cvtf { rn, .. } => Some(rn),
            Native::Extra(extra) => extra.gpr_in(),
            _ => None,
        }
    }

    /// The guest general register the compiler writes from `rax` after the template.
    pub(crate) const fn gpr_out(self) -> Option<Reg> {
        match self {
            Native::Fcvtz { rd, .. } => Some(rd),
            Native::Extra(extra) => extra.gpr_out(),
            _ => None,
        }
    }

    /// The guest base register of a template that reads guest memory.
    pub(crate) const fn base_register(self) -> Option<Reg> {
        match self {
            Native::Ld1r { rn, .. }
            | Native::Ld1Multi { rn, .. }
            | Native::Ld4 { rn, .. }
            | Native::Ld2 { rn, .. }
            | Native::LdStLane { rn, .. } => Some(rn),
            _ => None,
        }
    }
}

impl Native {
    /// Whether the template leaves `xmm4`..`xmm7` alone on its fast path and saves them
    /// around its cold one, so those registers can be vector-cache slots ([VCache::low]).
    pub(crate) fn lean(&self) -> bool {
        match *self {
            Native::Fp { op, elem, .. } => elem.is_none() && !matches!(op, FpOp::Mla | FpOp::Mls),
            Native::FpScalar { op, .. } => !matches!(op, FpOp::Mla | FpOp::Mls),
            Native::FpCmp { .. } | Native::FpCcmp { .. } | Native::FpCsel { .. } => true,
            _ => false,
        }
    }
}

/// Select the native template for `op`, if there is one.
pub(crate) fn plan(op: &Op, word: u32) -> Option<Native> {
    if let Op::FpCompare {
        rn,
        rm,
        signal,
        zero,
    } = *op
    {
        // The decoded op carries no precision; the type field (bit 22) does.
        return Some(Native::FpCmp {
            rn,
            rm,
            zero,
            signal,
            double: word & (1 << 22) != 0,
        });
    }
    if let Op::FpCondSelect {
        rd,
        rn,
        rm,
        cond,
        is_double,
    } = *op
    {
        return Some(Native::FpCsel {
            vd: rd,
            vn: rn,
            vm: rm,
            cond: cond as u8,
            double: is_double,
        });
    }
    // FCCMP/FCCMPE: rox-a64 hands the scalar conditional compare over as a raw word.
    if matches!(op, Op::Simd { .. } | Op::Unallocated)
        && let Some(extra) = extra::fmov_high(word)
    {
        return Some(Native::Extra(extra));
    }
    if matches!(op, Op::Simd { .. }) && rox_a64::is_fccmp_word(word) {
        return Some(Native::FpCcmp {
            rn: ((word >> 5) & 0x1f) as Reg,
            rm: ((word >> 16) & 0x1f) as Reg,
            cond: ((word >> 12) & 0xf) as u8,
            nzcv: (word & 0xf) as u8,
            double: word & (1 << 22) != 0,
        });
    }
    // Every Advanced SIMD data-processing and structure encoding has bit 31 clear; the raw
    // words with it set are the FEAT_SHA512/SHA3/SM3/SM4 crypto block (0xCE..), which the
    // templates below would otherwise misread through masks that ignore bit 31.
    if matches!(op, Op::Simd { .. }) && word & 0x8000_0000 != 0 {
        return None;
    }
    let Op::Simd { word } = *op else {
        if let Op::Aes { rd, rn, op } = *op {
            // Without AES-NI the instruction keeps the single-instruction helper call.
            return host_has_aes().then_some(Native::Aes { vd: rd, vn: rn, op });
        }
        if let Op::FpBinary {
            rd,
            rn,
            rm,
            op,
            is_double,
        } = *op
        {
            let op = match op {
                rox_a64::FpBinaryOp::Add => FpOp::Add,
                rox_a64::FpBinaryOp::Sub => FpOp::Sub,
                rox_a64::FpBinaryOp::Mul => FpOp::Mul,
                rox_a64::FpBinaryOp::Div => FpOp::Div,
                rox_a64::FpBinaryOp::Max
                | rox_a64::FpBinaryOp::Min
                | rox_a64::FpBinaryOp::MaxNm
                | rox_a64::FpBinaryOp::MinNm => {
                    let nop = match op {
                        rox_a64::FpBinaryOp::Max | rox_a64::FpBinaryOp::MaxNm => NoExcOp::Max,
                        _ => NoExcOp::Min,
                    };
                    return Some(Native::FpNoExc {
                        vd: rd,
                        vn: rn,
                        vm: rm,
                        q: false,
                        double: is_double,
                        scalar: true,
                        op: nop,
                    });
                }
                _ => return None,
            };
            return Some(Native::FpScalar {
                vd: rd,
                vn: rn,
                vm: rm,
                double: is_double,
                op,
            });
        }
        if let Op::FpUnary {
            rd,
            rn,
            op: rox_a64::FpUnaryOp::Sqrt,
            is_double,
        } = *op
        {
            return Some(Native::FpScalar {
                vd: rd,
                vn: rn,
                vm: rn,
                double: is_double,
                op: FpOp::Sqrt,
            });
        }
        if let Op::FpConvert {
            rd, rn, from, to, ..
        } = *op
        {
            return match (from, to) {
                (4, 8) => Some(Native::FpCvt {
                    vd: rd,
                    vn: rn,
                    to_double: true,
                }),
                (8, 4) => Some(Native::FpCvt {
                    vd: rd,
                    vn: rn,
                    to_double: false,
                }),
                _ => None,
            };
        }
        if let Op::FpToInt {
            rd,
            rn,
            unsigned,
            is_64,
            op: mode,
            is_double,
        } = *op
        {
            let round = match mode {
                rox_a64::FpToIntOp::Z => None,
                rox_a64::FpToIntOp::N => Some(0),
                rox_a64::FpToIntOp::M => Some(1),
                rox_a64::FpToIntOp::P => Some(2),
                rox_a64::FpToIntOp::A => Some(4),
            };
            return Some(Native::Fcvtz {
                rd,
                vn: rn,
                unsigned,
                is_64,
                double: is_double,
                round,
            });
        }
        if let Op::FpUnary {
            rd,
            rn,
            op: rop,
            is_double,
        } = *op
        {
            let (mode, exact) = match rop {
                rox_a64::FpUnaryOp::RoundN | rox_a64::FpUnaryOp::RoundI => (0, false),
                rox_a64::FpUnaryOp::RoundM => (1, false),
                rox_a64::FpUnaryOp::RoundP => (2, false),
                rox_a64::FpUnaryOp::RoundZ => (3, false),
                rox_a64::FpUnaryOp::RoundX => (0, true),
                rox_a64::FpUnaryOp::RoundA => (4, false),
                _ => (0xFF, false),
            };
            if mode != 0xFF {
                return Some(Native::Frint {
                    vd: rd,
                    vn: rn,
                    double: is_double,
                    mode,
                    exact,
                });
            }
        }
        if let Op::IntToFp {
            rd,
            rn,
            unsigned,
            is_64,
            is_double,
            ..
        } = *op
        {
            return Some(Native::Cvtf {
                vd: rd,
                rn,
                unsigned,
                is_64,
                double: is_double,
            });
        }
        return extra::plan(op).map(Native::Extra);
    };
    integer_three_same(word)
        .or_else(|| shift_imm(word))
        .or_else(|| unary(word))
        .or_else(|| reverse(word))
        .or_else(|| by_element(word))
        .or_else(|| across_lanes(word))
        .or_else(|| replicate_load(word))
        .or_else(|| ld1_multiple(word))
        .or_else(|| ld4(word))
        .or_else(|| ld2(word))
        .or_else(|| ldst_lane(word))
        .or_else(|| fp_across(word))
        .or_else(|| shift_by_register(word))
        .or_else(|| fp_three_same(word))
        .or_else(|| fp_by_element(word))
        .or_else(|| fp_sqrt_vector(word))
        .or_else(|| fp_noexc(word))
        .or_else(|| vec_cvt(word))
        .or_else(|| extra::plan(op).map(Native::Extra))
}

/// `ADD/SUB/AND/ORR/EOR/CMEQ/CMGT Vd.T, Vn.T, Vm.T`.
///
/// The class is `0 Q U 01110 size 1 Rm opcode 1 Rn Rd`, the same shape rox-interp's
/// `simd_three_same` decodes. The variants are selected exactly as there: the logical group
/// uses `size` as the operation selector (AND 00, ORR 10, EOR 00 with U), so only those three
/// forms are claimed and BIC/ORN/BSL/BIT/BIF stay on the old path.
fn integer_three_same(word: u32) -> Option<Native> {
    if word & 0x0F20_0400 != 0x0E20_0400 {
        return None;
    }
    // Bit 28 is the scalar prefix. The scalar forms have their own allocation (and a
    // different destination rule), so they keep the whole-block refusal instead of being
    // executed as the four-lane vector form.
    if word & (1 << 28) != 0 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let size_field = (word >> 22) & 3;
    let opcode = (word >> 11) & 0x1f;
    let (op, size) = match (u, opcode, size_field) {
        (false, 0x10, _) => (IntOp::Add, 8u8 << size_field),
        (true, 0x10, _) => (IntOp::Sub, 8u8 << size_field),
        (false, 0x03, 0) => (IntOp::And, 8),
        (false, 0x03, 2) => (IntOp::Orr, 8),
        (true, 0x03, 0) => (IntOp::Eor, 8),
        (true, 0x11, _) => (IntOp::CmEq, 8u8 << size_field),
        (false, 0x06, _) => (IntOp::CmGt, 8u8 << size_field),
        (false, 0x13, _) => (IntOp::Mul, 8u8 << size_field),
        (false, 0x0c, _) => (IntOp::SMax, 8u8 << size_field),
        (true, 0x0c, _) => (IntOp::UMax, 8u8 << size_field),
        (false, 0x0d, _) => (IntOp::SMin, 8u8 << size_field),
        (true, 0x0d, _) => (IntOp::UMin, 8u8 << size_field),
        (false, 0x0e, _) => (IntOp::SAbd, 8u8 << size_field),
        (true, 0x0e, _) => (IntOp::UAbd, 8u8 << size_field),
        (false, 0x0f, _) => (IntOp::SAba, 8u8 << size_field),
        (true, 0x0f, _) => (IntOp::UAba, 8u8 << size_field),
        (false, 0x01, _) => (IntOp::SqAdd, 8u8 << size_field),
        (true, 0x01, _) => (IntOp::UqAdd, 8u8 << size_field),
        (false, 0x05, _) => (IntOp::SqSub, 8u8 << size_field),
        (true, 0x05, _) => (IntOp::UqSub, 8u8 << size_field),
        (false, 0x00, _) => (IntOp::ShAdd, 8u8 << size_field),
        (true, 0x00, _) => (IntOp::UhAdd, 8u8 << size_field),
        (false, 0x04, _) => (IntOp::ShSub, 8u8 << size_field),
        (true, 0x04, _) => (IntOp::UhSub, 8u8 << size_field),
        (false, 0x02, _) => (IntOp::SrhAdd, 8u8 << size_field),
        (true, 0x02, _) => (IntOp::UrhAdd, 8u8 << size_field),
        _ => return None,
    };
    // A 64-bit element three-same form is always a .2d: the .1d encoding does not exist.
    if size == 64 && !q {
        return None;
    }
    // Only the saturating add/subtract family exists at 64-bit elements.
    let supports_64 = matches!(
        op,
        IntOp::Add
            | IntOp::Sub
            | IntOp::CmEq
            | IntOp::CmGt
            | IntOp::SqAdd
            | IntOp::UqAdd
            | IntOp::SqSub
            | IntOp::UqSub
    );
    if size == 64 && !supports_64 {
        return None;
    }
    Some(Native::ThreeSame {
        vd: (word & 0x1f) as Reg,
        vn: ((word >> 5) & 0x1f) as Reg,
        vm: ((word >> 16) & 0x1f) as Reg,
        q,
        size,
        op,
    })
}

/// `SHL/SSHR/USHR Vd.T, Vn.T, #amount`, the non-saturating immediate shifts.
///
/// `simd_shift_imm` decodes the class `0 Q U 01111 0 immh immb opcode 1 Rn Rd`; SLI/SRI and the
/// saturating SQSHL/UQSHL, the accumulating SSRA/USRA, the rounding SRSHR/URSHR and the
/// narrowing forms are left to their existing paths.
fn shift_imm(word: u32) -> Option<Native> {
    if word & 0x0F80_0400 != 0x0F00_0400 || word & 0x0078_0000 == 0 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let opcode = (word >> 11) & 0x1f;
    let imm = (word >> 16) & 0x7f;
    let op = match (u, opcode) {
        (false, 0x0a) => ShiftOp::Shl,
        (false, 0x00) => ShiftOp::Sshr,
        (true, 0x00) => ShiftOp::Ushr,
        _ => return None,
    };
    let width = if imm >= 64 {
        64u32
    } else if imm >= 32 {
        32
    } else if imm >= 16 {
        16
    } else {
        8
    };
    let amount = match op {
        ShiftOp::Shl => {
            if imm < width {
                return None;
            }
            imm - width
        }
        ShiftOp::Sshr | ShiftOp::Ushr => {
            if imm < width || imm > 2 * width {
                return None;
            }
            2 * width - imm
        }
    };
    if op == ShiftOp::Shl && amount >= width {
        return None;
    }
    Some(Native::Shift {
        vd: (word & 0x1f) as Reg,
        vn: ((word >> 5) & 0x1f) as Reg,
        q,
        size: width as u8,
        op,
        amount: amount as u8,
    })
}

/// `ABS`/`NEG Vd.T, Vn.T` from the vector two-register miscellaneous group.
fn unary(word: u32) -> Option<Native> {
    if word & 0x9F3E_0C00 != 0x0E20_0800 {
        return None;
    }
    // Bit 28 selects the scalar form, which has different allocation rules and a single lane.
    if word & (1 << 28) != 0 {
        return None;
    }
    let u = word & (1 << 29) != 0;
    let size_field = (word >> 22) & 3;
    let opcode = (word >> 12) & 0x1f;
    let op = match (u, opcode) {
        (false, 0x0b) => UnOp::Abs,
        (true, 0x0b) => UnOp::Neg,
        _ => return None,
    };
    let q = word & (1 << 30) != 0;
    let size = 8u8 << size_field;
    if size == 64 && !q {
        return None;
    }
    Some(Native::Unary {
        vd: (word & 0x1f) as Reg,
        vn: ((word >> 5) & 0x1f) as Reg,
        q,
        size,
        op,
    })
}

/// `REV16`/`REV32`/`REV64`, decoded exactly like rox-interp's `reverse_register`.
fn reverse(word: u32) -> Option<Native> {
    if word & 0x9F3E_0C00 != 0x0E20_0800 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let size = (word >> 22) & 3;
    let opcode = (word >> 12) & 0x1f;
    let op = match (u, opcode, size) {
        (false, 0x00, 0) => RevOp::Rev64Bytes,
        (false, 0x00, 1) => RevOp::Rev64Halfwords,
        (false, 0x00, 2) => RevOp::Rev64Words,
        (true, 0x00, 0) => RevOp::Rev32Bytes,
        (true, 0x00, 1) => RevOp::Rev32Halfwords,
        (false, 0x01, 0) => RevOp::Rev16,
        _ => return None,
    };
    Some(Native::Rev {
        vd: (word & 0x1f) as Reg,
        vn: ((word >> 5) & 0x1f) as Reg,
        q,
        op,
    })
}

/// `MUL/MLA/MLS Vd.T, Vn.T, Vm.Ts[index]` from the vector-by-element group.
///
/// The class is `0 Q U 01111 size L M Rm opcode H 0 Rn Rd` and `size` selects the element
/// width (01 = 16-bit, 10 = 32-bit). The U bit is fixed by the encoding: the integer MLA/MLS
/// forms have U = 1 and MUL has U = 0; the other combinations are the binary16 FMLAL/FMLSL
/// group, which stays on its existing path.
fn by_element(word: u32) -> Option<Native> {
    if word & 0x0F00_0400 != 0x0F00_0000 {
        return None;
    }
    // Bit 28 is the scalar prefix; only the vector forms are claimed.
    if word & (1 << 28) != 0 {
        return None;
    }
    let size_field = (word >> 22) & 3;
    if size_field != 1 && size_field != 2 {
        return None;
    }
    let u = word & (1 << 29) != 0;
    let opcode = (word >> 12) & 0xf;
    let op = match (opcode, u) {
        (0x0, true) => ElemOp::Mla,
        (0x4, true) => ElemOp::Mls,
        (0x8, false) => ElemOp::Mul,
        _ => return None,
    };
    let q = word & (1 << 30) != 0;
    let l = (word >> 21) & 1;
    let m = (word >> 20) & 1;
    let n = (word >> 11) & 1;
    let (index, vm) = if size_field == 1 {
        (n * 4 + l * 2 + m, ((word >> 16) & 0xf) as Reg)
    } else {
        (n * 2 + l, ((word >> 16) & 0x1f) as Reg)
    };
    Some(Native::ByElement {
        vd: (word & 0x1f) as Reg,
        vn: ((word >> 5) & 0x1f) as Reg,
        vm,
        q,
        size: 8u8 << size_field,
        index: index as u8,
        op,
    })
}

/// `ADDV/SMAXV/UMAXV/SMINV/UMINV Bd, Vn.T`.
///
/// The across-lane class is `0 Q U 01110 size 1 10000 opcode 10 Rn Rd`. ADDV uses opcode
/// 11011, the max/min reductions 01010/11010. `size` 11 does not exist and `size` 10 is
/// only valid with Q = 1, exactly like rox-interp's decoder.
fn across_lanes(word: u32) -> Option<Native> {
    if word & 0x9F3E_0C00 != 0x0E30_0800 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let size_field = (word >> 22) & 3;
    if size_field == 3 || (size_field == 2 && !q) {
        return None;
    }
    let opcode = (word >> 12) & 0x1f;
    let op = match (opcode, u) {
        (0x1b, _) => AcrossOp::AddV,
        (0x0a, false) => AcrossOp::SMaxV,
        (0x0a, true) => AcrossOp::UMaxV,
        (0x1a, false) => AcrossOp::SMinV,
        (0x1a, true) => AcrossOp::UMinV,
        _ => return None,
    };
    Some(Native::Across {
        vd: (word & 0x1f) as Reg,
        vn: ((word >> 5) & 0x1f) as Reg,
        q,
        size: 8u8 << size_field,
        op,
    })
}

/// `LD1R {Vt.T}, [Xn]` (and the post-index form).
///
/// The replicate-load class is `0 Q 001101 0 R 00000 opcode size Rn Rt`; opcode 110 with
/// bit 21 clear is the single-register LD1R. LD2R/LD3R/LD4R keep their existing path.
fn replicate_load(word: u32) -> Option<Native> {
    if word & 0x3F40_0000 != 0x0D40_0000 {
        return None;
    }
    if (word >> 13) & 7 != 6 || word & (1 << 21) != 0 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let size = (word >> 10) & 3;
    if size == 3 && !q {
        return None;
    }
    Some(Native::Ld1r {
        rt: (word & 0x1f) as Reg,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        writeback: word & (1 << 23) != 0,
        q,
        size: 8u8 << size,
    })
}

/// `LD1/ST1` (multiple structures) with one to four registers: `0 Q 0011000 L 000000 opcode
/// size Rn Rt`, and the post-index form `0 Q 0011001 L 0 Rm opcode size Rn Rt`. Opcodes 0111,
/// 1010, 0110 and 0010 are the one-, two-, three- and four-register LD1/ST1, which move whole
/// registers in memory order whatever the element size is.
fn ld1_multiple(word: u32) -> Option<Native> {
    if word & 0xBFBF_0000 != 0x0C00_0000 && word & 0xBFA0_0000 != 0x0C80_0000 {
        return None;
    }
    let count = match (word >> 12) & 0xF {
        0x7 => 1,
        0xA => 2,
        0x6 => 3,
        0x2 => 4,
        _ => return None,
    };
    let q = word & (1 << 30) != 0;
    // The .1d arrangement is size = 11 with Q = 0: still eight bytes per register.
    Some(Native::Ld1Multi {
        rt: (word & 0x1f) as Reg,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        writeback: word & (1 << 23) != 0,
        load: word & (1 << 22) != 0,
        q,
        count,
    })
}

/// `LD1/ST1` (single structure, one lane): `0 Q 0011010 L 0 00000 opcode S size Rn Rt` and
/// the post-index `0 Q 0011011 L 0 Rm opcode S size Rn Rt`.
fn ldst_lane(word: u32) -> Option<Native> {
    if word & 0xBF9F_0000 != 0x0D00_0000 && word & 0xBFA0_0000 != 0x0D80_0000 {
        return None;
    }
    let q = (word >> 30) & 1;
    let s = (word >> 12) & 1;
    let size = (word >> 10) & 3;
    let (bits, index) = match (word >> 13) & 7 {
        0 => (8u8, (q << 3) | (s << 2) | size),
        2 if size & 1 == 0 => (16, (q << 2) | (s << 1) | (size >> 1)),
        4 if size == 0 => (32, (q << 1) | s),
        4 if size == 1 && s == 0 => (64, q),
        _ => return None,
    };
    Some(Native::LdStLane {
        rt: (word & 0x1f) as Reg,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        writeback: word & (1 << 23) != 0,
        load: word & (1 << 22) != 0,
        size: bits,
        index: index as u8,
    })
}

/// `FMAXNMV/FMINNMV/FMAXV/FMINV Sd, Vn.4S`.
fn fp_across(word: u32) -> Option<Native> {
    let max = match word & 0xFFFF_FC00 {
        0x6E30_C800 | 0x6E30_F800 => true,
        0x6EB0_C800 | 0x6EB0_F800 => false,
        _ => return None,
    };
    Some(Native::FpAcross {
        vd: (word & 0x1f) as Reg,
        vn: ((word >> 5) & 0x1f) as Reg,
        max,
    })
}

/// The non-NaN max/min of the lanes of `a` and `b` into `a` (the signed-zero rule: equal
/// operands take `a & b` for the maximum and `a | b` for the minimum). Uses `xmm2`/`xmm3`.
fn fp_minmax_lanes(
    asm: &mut Emit<'_>,
    a: u8,
    b: u8,
    max: bool,
    packed: &[u8],
) -> Result<(), T1Error> {
    copy(asm, X2, a)?;
    sse_rr(asm, packed, &[0x0F, if max { 0x5F } else { 0x5D }], X2, b)?;
    copy(asm, X3, a)?;
    sse_rr_imm(asm, packed, &[0x0F, 0xC2], X3, b, 0)?;
    sse_rr(asm, packed, &[0x0F, if max { 0x54 } else { 0x56 }], a, b)?;
    sse_rr(asm, packed, &[0x0F, 0x54], a, X3)?;
    sse_rr(asm, packed, &[0x0F, 0x55], X3, X2)?;
    sse_rr(asm, packed, &[0x0F, 0x56], a, X3)
}

/// `LD4` (multiple structures) at .16b/.8h/.4s: the LD1 multiple-structure shapes with
/// opcode 0000, L = 1 and Q = 1.
fn ld4(word: u32) -> Option<Native> {
    if word & 0xBFBF_0000 != 0x0C00_0000 && word & 0xBFA0_0000 != 0x0C80_0000 {
        return None;
    }
    if word & (1 << 30) == 0 || word & (1 << 22) == 0 || (word >> 12) & 0xF != 0 {
        return None;
    }
    let size = (word >> 10) & 3;
    if size == 3 {
        return None;
    }
    Some(Native::Ld4 {
        rt: (word & 0x1f) as Reg,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        writeback: word & (1 << 23) != 0,
        size: 8u8 << size,
    })
}

/// `LD2` (multiple structures, Q = 1): opcode 1000, L = 1.
fn ld2(word: u32) -> Option<Native> {
    if word & 0xBFBF_0000 != 0x0C00_0000 && word & 0xBFA0_0000 != 0x0C80_0000 {
        return None;
    }
    if word & (1 << 30) == 0 || word & (1 << 22) == 0 || (word >> 12) & 0xF != 0x8 {
        return None;
    }
    Some(Native::Ld2 {
        rt: (word & 0x1f) as Reg,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        writeback: word & (1 << 23) != 0,
        size: 8u8 << ((word >> 10) & 3),
    })
}

/// De-interleave 32 bytes at `[base]` into Vt (even elements) and Vt+1 (odd elements).
fn emit_ld2(asm: &mut Emit<'_>, rt: Reg, size: u8, base: HReg) -> Result<(), T1Error> {
    asm.guest_access()?;
    asm.vmovdqu_load(rox_asm::Xmm::X0, &Mem::base(base))?;
    asm.guest_access()?;
    asm.vmovdqu_load(rox_asm::Xmm::X1, &Mem::base_disp(base, 16))?;
    if size == 64 {
        copy(asm, X2, X0)?;
        sse_rr(asm, P66, &[0x0F, 0x6C], X2, X1)?; // even
        sse_rr(asm, P66, &[0x0F, 0x6D], X0, X1)?; // odd
    } else {
        // Gather each chunk's even elements into its low half and the odd ones into its high
        // half, then join the halves.
        let es = usize::from(size / 8);
        let mut mask = [0u8; 16];
        let per = 8 / es;
        for k in 0..per {
            for b in 0..es {
                mask[k * es + b] = (2 * k * es + b) as u8;
                mask[8 + k * es + b] = ((2 * k + 1) * es + b) as u8;
            }
        }
        let positions = const_block(asm, &[mask])?;
        load_const(asm, X3, positions[0])?;
        pshufb(asm, X0, X3)?;
        pshufb(asm, X1, X3)?;
        copy(asm, X2, X0)?;
        sse_rr(asm, P66, &[0x0F, 0x6C], X2, X1)?; // even halves
        sse_rr(asm, P66, &[0x0F, 0x6D], X0, X1)?; // odd halves
    }
    store_guest(asm, v_mem(rt), X2, true)?;
    store_guest(asm, v_mem((rt + 1) % 32), X0, true)
}

/// De-interleave 64 bytes at `[base]` into Vt..Vt+3: gather each 16-byte chunk's elements
/// by index modulo 4 into its four dword groups, then transpose the 4x4 dword matrix.
fn emit_ld4(asm: &mut Emit<'_>, rt: Reg, size: u8, base: HReg) -> Result<(), T1Error> {
    let es = usize::from(size / 8);
    let mut mask = [0u8; 16];
    for group in 0..4 {
        for k in 0..4 / es {
            let element = group + 4 * k;
            for byte in 0..es {
                mask[group * 4 + k * es + byte] = (element * es + byte) as u8;
            }
        }
    }
    let positions = const_block(asm, &[mask])?;
    load_const(asm, X4, positions[0])?;
    for chunk in 0..4u8 {
        let mem = Mem::base_disp(base, i32::from(chunk) * 16);
        asm.guest_access()?;
        asm.vmovdqu_load(rox_asm::Xmm::new(chunk).map_err(T1Error::Encode)?, &mem)?;
        if es < 4 {
            pshufb(asm, chunk, X4)?;
        }
    }
    // t0 = [a0 b0 a1 b1], t1 = [a2 b2 a3 b3], t2 = [c0 d0 c1 d1], t3 = [c2 d2 c3 d3].
    copy(asm, X5, X0)?;
    sse_rr(asm, P66, &[0x0F, 0x62], X5, X1)?; // punpckldq: X5 = t0
    sse_rr(asm, P66, &[0x0F, 0x6A], X0, X1)?; // punpckhdq: X0 = t1
    copy(asm, X6, X2)?;
    sse_rr(asm, P66, &[0x0F, 0x62], X6, X3)?; // X6 = t2
    sse_rr(asm, P66, &[0x0F, 0x6A], X2, X3)?; // X2 = t3
    copy(asm, X7, X5)?;
    sse_rr(asm, P66, &[0x0F, 0x6C], X7, X6)?; // R0 = lo(t0, t2)
    sse_rr(asm, P66, &[0x0F, 0x6D], X5, X6)?; // R1 = hi(t0, t2)
    copy(asm, X1, X0)?;
    sse_rr(asm, P66, &[0x0F, 0x6C], X1, X2)?; // R2 = lo(t1, t3)
    sse_rr(asm, P66, &[0x0F, 0x6D], X0, X2)?; // R3 = hi(t1, t3)
    store_guest(asm, v_mem(rt), X7, true)?;
    store_guest(asm, v_mem((rt + 1) % 32), X5, true)?;
    store_guest(asm, v_mem((rt + 2) % 32), X1, true)?;
    store_guest(asm, v_mem((rt + 3) % 32), X0, true)
}

/// Byte offset of the guest NZCV tuple.
const NZCV_OFF: i32 = offset_of!(CpuState, nzcv) as i32;

/// FCMP/FCMPE on ordered operands: N = less, Z = equal, C = !less, V = 0.
fn emit_fcmp(
    asm: &mut Emit<'_>,
    rn: Reg,
    rm: Reg,
    zero: bool,
    double: bool,
    slow: Label,
) -> Result<(), T1Error> {
    asm.fpcr_guard(slow)?;
    load_guest(asm, X0, v_mem(rn), false)?;
    if zero {
        clear(asm, X1)?;
    } else {
        load_guest(asm, X1, v_mem(rm), false)?;
    }
    // ucomisd (66 0F 2E) / ucomiss (0F 2E): ZF/PF/CF; PF marks an unordered result. With no
    // NaN operand the comparison raises no IEEE exception.
    let prefix = if double { P66 } else { P0 };
    asm.alu_rr(AluOp::Xor, HReg::EAX, HReg::EAX)?;
    sse_rr(asm, prefix, &[0x0F, 0x2E], X0, X1)?;
    asm.jcc(X86Cond::P, slow)?;
    // The tuple is kept in host form ([`crate::abi::nzcv_to_host`]): N = less at bit 15, Z =
    // equal at bit 14, the inverted carry !C = less at bit 8, V = 0 and the fixed bit 9. After
    // an ordered `ucomis` `lahf` leaves exactly ZF at 14, the fixed bit at 9 and CF = less at 8
    // (SF, AF and PF are clear), so only N is added: `sbb` spreads CF.
    asm.raw(&[0x9F])?; // lahf
    asm.raw(&[0x19, 0xD2])?; // sbb edx, edx
    asm.and_ri(HReg::EDX, 0x8000)?;
    asm.alu_rr(AluOp::Or, HReg::EAX, HReg::EDX)?;
    asm.mov_mr(&Mem::base(STATE).disp(NZCV_OFF), HReg::EAX)?;
    Ok(())
}

/// `SCVTF Vd.4S/2S` and `FCVTZS Vd.4S/2S` (32-bit lanes, two-register miscellaneous).
fn vec_cvt(word: u32) -> Option<Native> {
    // FRINT* (vector): 0 Q U 01110 x sz 10000 1100x 10 Rn Rd.
    if word & 0x9F3E_0C00 == 0x0E20_0800 {
        let opcode = (word >> 12) & 0x1f;
        let u = word & (1 << 29) != 0;
        let high = word & (1 << 23) != 0;
        let (mode, exact) = match (u, high, opcode) {
            (false, false, 0x18) => (0, false),
            (false, false, 0x19) => (1, false),
            (false, true, 0x18) => (2, false),
            (false, true, 0x19) => (3, false),
            (true, false, 0x18) => (4, false),
            (true, false, 0x19) => (0, true),
            (true, true, 0x19) => (0, false),
            _ => (0xFF, false),
        };
        let q = word & (1 << 30) != 0;
        let double = word & (1 << 22) != 0;
        if mode != 0xFF && (q || !double) {
            return Some(Native::FrintVec {
                vd: (word & 0x1f) as Reg,
                vn: ((word >> 5) & 0x1f) as Reg,
                q,
                double,
                mode,
                exact,
            });
        }
    }
    // FCVTL/FCVTL2 from binary32 (sz = 1) and SCVTF .2D.
    if word & 0xBFFF_FC00 == 0x0E61_7800 {
        return Some(Native::Fcvtl {
            vd: (word & 0x1f) as Reg,
            vn: ((word >> 5) & 0x1f) as Reg,
            upper: word & (1 << 30) != 0,
        });
    }
    if word & 0xFFFF_FC00 == 0x4E61_D800 {
        return Some(Native::Scvtf2d {
            vd: (word & 0x1f) as Reg,
            vn: ((word >> 5) & 0x1f) as Reg,
        });
    }
    let to_float = match word & 0xBFFF_FC00 {
        0x0E21_D800 => true,
        0x0EA1_B800 => false,
        _ => return None,
    };
    Some(Native::VecCvt {
        vd: (word & 0x1f) as Reg,
        vn: ((word >> 5) & 0x1f) as Reg,
        q: word & (1 << 30) != 0,
        to_float,
    })
}

/// FCVT between binary32 and binary64 (scalar).
fn emit_fp_cvt(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    to_double: bool,
    slow: Label,
) -> Result<(), T1Error> {
    asm.fpcr_guard(slow)?;
    load_guest(asm, X0, v_mem(vn), false)?;
    if to_double {
        // A NaN (signalling or quiet payload rules) is the helper's; everything else widens
        // exactly and raises nothing.
        sse_rr(asm, P0, &[0x0F, 0x2E], X0, X0)?; // ucomiss
        asm.jcc(X86Cond::P, slow)?;
        clear(asm, X1)?;
        sse_rr(asm, &[0xF3], &[0x0F, 0x5A], X1, X0)?; // cvtss2sd
        store_guest(asm, v_mem(vd), X1, false)
    } else {
        // Narrowing rounds: only when IXC is already recorded and the result is a normal
        // binary32 strictly above the smallest normal (or an exact zero from a zero) is the
        // inexact flag the only possible exception.
        asm.test_mi(&Mem::base(STATE).disp(FPSR_OFF), 0x10, Size::D32)?;
        asm.jcc(X86Cond::E, slow)?;
        clear(asm, X1)?;
        sse_rr(asm, &[0xF2], &[0x0F, 0x5A], X1, X0)?; // cvtsd2ss
        movd_gpr_xmm(asm, HReg::EAX, X1)?;
        asm.and_ri(HReg::EAX, 0x7FFF_FFFF)?;
        let ok = asm.label();
        let zero = asm.label();
        asm.test_rr(HReg::EAX, HReg::EAX)?;
        asm.jcc(X86Cond::E, zero)?;
        asm.alu_ri(AluOp::Cmp, HReg::EAX, 0x0080_0000)?;
        asm.jcc(X86Cond::Be, slow)?;
        asm.alu_ri(AluOp::Cmp, HReg::EAX, 0x7F7F_FFFF)?;
        asm.jcc(X86Cond::A, slow)?;
        asm.jmp(ok)?;
        asm.bind(zero)?;
        // A zero result is exact only from a zero operand.
        sse_group_imm(asm, 0x73, 6, X0, 1)?; // psllq 1: drop the sign
        sse_rr(asm, P66, &[0x0F, 0xD6], X0, X0)?; // movq (keep low 64)
        asm.raw(&[0x66, 0x48, 0x0F, 0x7E, 0xC0])?; // movq rax, xmm0
        asm.test_rr(HReg::RAX, HReg::RAX)?;
        asm.jcc(X86Cond::Ne, slow)?;
        asm.bind(ok)?;
        store_guest(asm, v_mem(vd), X1, true)
    }
}

/// Round lane 0 of `src` to an integral value into `dst`, raising no host exception: modes
/// 0-3 are `roundsd`'s (nearest even, down, up, toward zero); mode 4 is ties away from zero
/// (FRINTA/FCVTA*), built exactly as `t = trunc(x); |x - t| >= 0.5 ? t + copysign(1, x) : t`
/// (`x - t` and `t +- 1` are exact, and the blend keeps the sign of a zero `t`). `src` must not
/// be `dst`; uses `xmm4`..`xmm7` and `rax`.
fn emit_round_scalar(
    asm: &mut Emit<'_>,
    dst: u8,
    src: u8,
    double: bool,
    mode: u8,
) -> Result<(), T1Error> {
    emit_round(asm, dst, src, double, mode, false)
}

/// [emit_round_scalar] on every lane (`roundps/roundpd` and the packed ties-away sequence).
fn emit_round(
    asm: &mut Emit<'_>,
    dst: u8,
    src: u8,
    double: bool,
    mode: u8,
    vector: bool,
) -> Result<(), T1Error> {
    let round_op: &[u8] = &[
        0x0F,
        0x3A,
        match (vector, double) {
            (false, true) => 0x0B,
            (false, false) => 0x0A,
            (true, true) => 0x09,
            (true, false) => 0x08,
        },
    ];
    if mode < 4 {
        copy(asm, dst, src)?;
        return sse_rr_imm(asm, P66, round_op, dst, src, mode | 8);
    }
    let packed = if double { P66 } else { P0 };
    let scalar: &[u8] = match (vector, double) {
        (true, _) => packed,
        (false, true) => &[0xF2],
        (false, false) => &[0xF3],
    };
    copy(asm, dst, src)?;
    sse_rr_imm(asm, P66, round_op, dst, src, 3 | 8)?; // t = trunc(x)
    copy(asm, X4, src)?;
    sse_rr(asm, scalar, &[0x0F, 0x5C], X4, dst)?; // x - t
    pcmpeqb(asm, X5, X5)?;
    copy(asm, X6, X5)?;
    if double {
        sse_group_imm(asm, 0x73, 2, X5, 1)?; // abs mask
        sse_group_imm(asm, 0x73, 6, X6, 63)?; // sign mask
    } else {
        sse_group_imm(asm, 0x72, 2, X5, 1)?;
        sse_group_imm(asm, 0x72, 6, X6, 31)?;
    }
    sse_rr(asm, packed, &[0x0F, 0x54], X4, X5)?; // |x - t|
    sse_rr(asm, packed, &[0x0F, 0x54], X6, src)?; // sign of x
    let (half, one) = if double {
        (0x3FE0_0000_0000_0000i64, 0x3FF0_0000_0000_0000i64)
    } else {
        (0x3F00_0000, 0x3F80_0000)
    };
    let broadcast = |asm: &mut Emit<'_>, value: i64| -> Result<(), T1Error> {
        asm.mov_ri(HReg::RAX, value)?;
        movq_xmm_gpr(asm, X5, HReg::RAX)?;
        if vector {
            if double {
                pshufd(asm, X5, X5, 0x44)?;
            } else {
                pshufd(asm, X5, X5, 0x00)?;
            }
        }
        Ok(())
    };
    broadcast(asm, half)?;
    sse_rr_imm(asm, scalar, &[0x0F, 0xC2], X4, X5, 5)?; // mask = |x - t| >= 0.5
    broadcast(asm, one)?;
    sse_rr(asm, packed, &[0x0F, 0x56], X6, X5)?; // copysign(1, x)
    copy(asm, X7, dst)?;
    sse_rr(asm, scalar, &[0x0F, 0x58], X7, X6)?; // t + copysign(1, x)
    sse_rr(asm, packed, &[0x0F, 0x54], X7, X4)?;
    sse_rr(asm, packed, &[0x0F, 0x55], X4, dst)?;
    sse_rr(asm, packed, &[0x0F, 0x56], X4, X7)?;
    copy(asm, dst, X4)
}

/// FCVTZS/FCVTZU to a general register, result left in `rax`.
fn emit_fcvtz(
    asm: &mut Emit<'_>,
    vn: Reg,
    unsigned: bool,
    is_64: bool,
    double: bool,
    round: Option<u8>,
    slow: Label,
) -> Result<(), T1Error> {
    asm.fpcr_guard(slow)?;
    load_guest(asm, X0, v_mem(vn), false)?;
    // X3 keeps the operand for the inexact check; X0 becomes the rounded value (the
    // truncation below is then exact).
    copy(asm, X3, X0)?;
    if let Some(mode) = round {
        emit_round_scalar(asm, X0, X3, double, mode)?;
    }
    let prefix: u8 = if double { 0xF2 } else { 0xF3 };
    // Always the 64-bit truncation: a NaN or an out-of-range value gives the indefinite
    // integer 0x8000_0000_0000_0000, and the W/unsigned ranges are checked on the 64-bit value.
    asm.raw(&[prefix, 0x48, 0x0F, 0x2C, 0xC0])?; // cvttsd2si/ss rax, xmm0
    asm.mov_ri(HReg::RCX, i64::MIN)?;
    asm.alu_rr(AluOp::Cmp, HReg::RAX, HReg::RCX)?;
    asm.jcc(X86Cond::E, slow)?;
    match (unsigned, is_64) {
        (false, true) => {}
        (false, false) => {
            // The value must fit a signed 32-bit register.
            asm.movsxd_rr(HReg::RCX, HReg::EAX)?;
            asm.alu_rr(AluOp::Cmp, HReg::RCX, HReg::RAX)?;
            asm.jcc(X86Cond::Ne, slow)?;
        }
        (true, true) => {
            // Negative: the helper (0 with IOC or IXC). 2^63 and above already took the
            // indefinite path.
            asm.test_rr(HReg::RAX, HReg::RAX)?;
            asm.jcc(X86Cond::S, slow)?;
        }
        (true, false) => {
            asm.test_rr(HReg::RAX, HReg::RAX)?;
            asm.jcc(X86Cond::S, slow)?;
            asm.mov_ri(HReg::RCX, 0xFFFF_FFFF)?;
            asm.alu_rr(AluOp::Cmp, HReg::RAX, HReg::RCX)?;
            asm.jcc(X86Cond::A, slow)?;
        }
    }
    // Inexact when converting back does not give the operand (a negative fraction truncated
    // to zero for the unsigned forms already went to the helper above only when the integer
    // was negative; -0.5 truncates to 0, which is handled here: 0 != -0.5 sets IXC).
    clear(asm, X1)?;
    asm.raw(&[prefix, 0x48, 0x0F, 0x2A, 0xC8])?; // cvtsi2sd/ss xmm1, rax
    let ucomis: &[u8] = if double { P66 } else { P0 };
    sse_rr(asm, ucomis, &[0x0F, 0x2E], X1, X3)?;
    let exact = asm.label();
    asm.jcc(X86Cond::E, exact)?;
    asm.alu_mi(AluOp::Or, &Mem::base(STATE).disp(FPSR_OFF), 0x10, Size::D32)?;
    asm.bind(exact)?;
    if !is_64 {
        asm.mov_rr(HReg::EAX, HReg::EAX)?;
    }
    Ok(())
}

/// SCVTF / FCVTZS on 32-bit lanes.
fn emit_vec_cvt(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    q: bool,
    to_float: bool,
    slow: Label,
) -> Result<(), T1Error> {
    asm.fpcr_guard(slow)?;
    load_guest(asm, X0, v_mem(vn), q)?;
    let exact = asm.label();
    if to_float {
        sse_rr(asm, P0, &[0x0F, 0x5B], X1, X0)?; // cvtdq2ps
        // Exact iff truncating back gives the operand in every lane.
        sse_rr(asm, &[0xF3], &[0x0F, 0x5B], X2, X1)?; // cvttps2dq
        sse_rr(asm, P66, &[0x0F, 0x76], X2, X0)?;
    } else {
        sse_rr(asm, &[0xF3], &[0x0F, 0x5B], X1, X0)?; // cvttps2dq
        // The indefinite value 0x8000_0000 marks a NaN or out-of-range lane.
        pcmpeqb(asm, X3, X3)?;
        sse_group_imm(asm, 0x72, 6, X3, 31)?; // 0x8000_0000 per lane
        copy(asm, X4, X1)?;
        sse_rr(asm, P66, &[0x0F, 0x76], X4, X3)?;
        sse_rr(asm, P0, &[0x0F, 0x50], 1, X4)?;
        asm.test_ri(HReg::ECX, if q { 0xF } else { 0x3 })?;
        asm.jcc(X86Cond::Ne, slow)?;
        sse_rr(asm, P0, &[0x0F, 0x5B], X2, X1)?; // cvtdq2ps back
        sse_rr(asm, P0, &[0x0F, 0xC2], X2, X0)?;
        asm.raw(&[0])?; // cmpeqps imm 0
    }
    sse_rr(asm, P0, &[0x0F, 0x50], 1, X2)?;
    let live = if q { 0xF } else { 0x3 };
    asm.and_ri(HReg::ECX, live)?;
    asm.alu_ri(AluOp::Cmp, HReg::ECX, live)?;
    asm.jcc(X86Cond::E, exact)?;
    asm.alu_mi(AluOp::Or, &Mem::base(STATE).disp(FPSR_OFF), 0x10, Size::D32)?;
    asm.bind(exact)?;
    store_guest(asm, v_mem(vd), X1, q)
}

/// Max/min/compare on non-NaN operands; see [Native::FpNoExc].
#[allow(clippy::too_many_arguments)]
fn emit_fp_noexc(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    double: bool,
    scalar: bool,
    op: NoExcOp,
    slow: Label,
) -> Result<(), T1Error> {
    asm.fpcr_guard(slow)?;
    let packed = if double { P66 } else { P0 };
    let zero_form = matches!(
        op,
        NoExcOp::CmEq0 | NoExcOp::CmGe0 | NoExcOp::CmGt0 | NoExcOp::CmLe0 | NoExcOp::CmLt0
    );
    let wide = q && !scalar;
    load_guest(asm, X0, v_mem(vn), wide)?;
    if zero_form {
        clear(asm, X1)?;
    } else {
        load_guest(asm, X1, v_mem(vm), wide)?;
    }
    // Any NaN in a live lane: the architecture's NaN propagation and IOC are the helper's.
    copy(asm, X4, X0)?;
    sse_rr_imm(asm, packed, &[0x0F, 0xC2], X4, X4, 3)?;
    copy(asm, X5, X1)?;
    sse_rr_imm(asm, packed, &[0x0F, 0xC2], X5, X5, 3)?;
    sse_rr(asm, packed, &[0x0F, 0x56], X4, X5)?;
    sse_rr(asm, packed, &[0x0F, 0x50], 1, X4)?;
    let lanes = match (scalar, double, q) {
        (true, _, _) => 1,
        (false, true, _) => 2,
        (false, false, false) => 2,
        (false, false, true) => 4,
    };
    asm.test_ri(HReg::ECX, (1i64 << lanes) - 1)?;
    asm.jcc(X86Cond::Ne, slow)?;
    // cmpps/cmppd predicates: 0 = EQ, 1 = LT, 2 = LE.
    let compare = |asm: &mut Emit<'_>, a: u8, b: u8, pred: u8| -> Result<(), T1Error> {
        copy(asm, X2, a)?;
        sse_rr_imm(asm, packed, &[0x0F, 0xC2], X2, b, pred)
    };
    match op {
        NoExcOp::Max | NoExcOp::Min => {
            let max = op == NoExcOp::Max;
            // m = the x86 max/min (b when equal); for equal operands (only +0/-0 can differ)
            // take a & b for the maximum and a | b for the minimum instead.
            copy(asm, X2, X0)?;
            sse_rr(asm, packed, &[0x0F, if max { 0x5F } else { 0x5D }], X2, X1)?;
            copy(asm, X3, X0)?;
            sse_rr_imm(asm, packed, &[0x0F, 0xC2], X3, X1, 0)?; // eq mask
            copy(asm, X4, X0)?;
            sse_rr(asm, packed, &[0x0F, if max { 0x54 } else { 0x56 }], X4, X1)?;
            sse_rr(asm, packed, &[0x0F, 0x54], X4, X3)?; // eq & (a op b)
            sse_rr(asm, packed, &[0x0F, 0x55], X3, X2)?; // !eq & m
            sse_rr(asm, packed, &[0x0F, 0x56], X3, X4)?;
            copy(asm, X2, X3)?;
        }
        NoExcOp::CmEq | NoExcOp::CmEq0 => compare(asm, X0, X1, 0)?,
        NoExcOp::CmGe | NoExcOp::CmGe0 => compare(asm, X1, X0, 2)?,
        NoExcOp::CmGt | NoExcOp::CmGt0 => compare(asm, X1, X0, 1)?,
        NoExcOp::CmLe0 => compare(asm, X0, X1, 2)?,
        NoExcOp::CmLt0 => compare(asm, X0, X1, 1)?,
    }
    fp_publish(asm, vd, X2, q, double, scalar)
}

/// The 16-entry truth table of an A64 condition over the tuple `N Z C V` (index bit 3 = N).
const fn cond_table(cond: u8) -> u16 {
    let mut table = 0u16;
    let mut index = 0;
    while index < 16 {
        let n = index & 8 != 0;
        let z = index & 4 != 0;
        let c = index & 2 != 0;
        let v = index & 1 != 0;
        let base = match cond >> 1 {
            0 => z,
            1 => c,
            2 => n,
            3 => v,
            4 => c && !z,
            5 => n == v,
            6 => n == v && !z,
            _ => true,
        };
        let holds = if cond & 1 == 1 && cond != 15 {
            !base
        } else {
            base
        };
        if holds {
            table |= 1 << index;
        }
        index += 1;
    }
    table
}

/// FCSEL: `Vd = cond ? Vn : Vm` (scalar, the rest of Vd zeroed).
fn emit_fcsel(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    cond: u8,
    double: bool,
) -> Result<(), T1Error> {
    load_guest(asm, X0, v_mem(vn), false)?;
    load_guest(asm, X1, v_mem(vm), false)?;
    crate::compiler::emit_nzcv_arm_from_host(asm)?;
    asm.shr_r(HReg::EAX, ShiftCount::Imm(28))?;
    asm.mov_ri(HReg::ECX, i64::from(cond_table(cond)))?;
    // bt ecx, eax: CF = condition holds.
    asm.raw(&[0x0F, 0xA3, 0xC1])?;
    let keep = asm.label();
    asm.jcc(X86Cond::B, keep)?;
    copy(asm, X0, X1)?;
    asm.bind(keep)?;
    if double {
        store_guest(asm, v_mem(vd), X0, false)
    } else {
        clear(asm, X3)?;
        sse_rr(asm, &[0xF3], &[0x0F, 0x10], X3, X0)?;
        store_guest(asm, v_mem(vd), X3, true)
    }
}

/// SCVTF/UCVTF from the general register the compiler left in `rax`.
fn emit_cvtf(
    asm: &mut Emit<'_>,
    vd: Reg,
    unsigned: bool,
    is_64: bool,
    double: bool,
    slow: Label,
) -> Result<(), T1Error> {
    asm.fpcr_guard(slow)?;
    // The source as a signed 64-bit value: a W register is sign- or zero-extended, which the
    // 64-bit conversion then handles exactly; an unsigned X register must fit in 63 bits.
    match (is_64, unsigned) {
        (false, false) => asm.movsxd_rr(HReg::RAX, HReg::EAX)?,
        (false, true) => asm.mov_rr(HReg::EAX, HReg::EAX)?,
        (true, true) => {
            asm.test_rr(HReg::RAX, HReg::RAX)?;
            asm.jcc(X86Cond::S, slow)?;
        }
        (true, false) => {}
    }
    let prefix: u8 = if double { 0xF2 } else { 0xF3 };
    clear(asm, X0)?;
    asm.raw(&[prefix, 0x48, 0x0F, 0x2A, 0xC0])?; // cvtsi2sd/ss xmm0, rax
    // Exact iff truncating the result back gives the source (2^63 converts back to the
    // integer-indefinite value, which only equals INT64_MIN, itself exact).
    asm.raw(&[prefix, 0x48, 0x0F, 0x2C, 0xC8])?; // cvttsd2si/ss rcx, xmm0
    let exact = asm.label();
    asm.alu_rr(AluOp::Cmp, HReg::RCX, HReg::RAX)?;
    asm.jcc(X86Cond::E, exact)?;
    asm.alu_mi(AluOp::Or, &Mem::base(STATE).disp(FPSR_OFF), 0x10, Size::D32)?;
    asm.bind(exact)?;
    store_guest(asm, v_mem(vd), X0, true)
}

fn emit_ld1_multiple(
    asm: &mut Emit<'_>,
    rt: Reg,
    load: bool,
    q: bool,
    count: u8,
    base: HReg,
) -> Result<(), T1Error> {
    let bytes = if q { 16 } else { 8 };
    let x0 = rox_asm::Xmm::X0;
    for i in 0..count {
        let reg = (rt + i) % 32;
        let mem = Mem::base_disp(base, i32::from(i) * bytes);
        if load {
            if q && asm.cacheable_vreg(v_mem(reg)).is_some() {
                // Straight into the register's cache slot (as the vector LDR does).
                let host = rox_asm::Xmm::new(asm.vdst(reg)?).map_err(T1Error::Encode)?;
                asm.guest_access()?;
                asm.vmovdqu_load(host, &mem)?;
                continue;
            }
            asm.guest_access()?;
            if q {
                asm.vmovdqu_load(x0, &mem)?;
            } else {
                asm.vmovq_load(x0, &mem)?;
            }
            store_guest(asm, v_mem(reg), X0, true)?;
        } else {
            load_guest(asm, X0, v_mem(reg), q)?;
            asm.guest_access()?;
            if q {
                asm.vmovdqu_store(&mem, x0)?;
            } else {
                asm.vmovq_store(&mem, x0)?;
            }
        }
    }
    Ok(())
}

/// `SSHL/USHL Vd.T, Vn.T, Vm.T` at 8/16-bit elements.
///
/// The encoding is the integer three-same class with opcode 01000; U selects USHL. Only the
/// 8/16-bit vector forms are claimed here: the host variable shifts move every lane by one
/// count, so the template fast-paths a broadcast count and takes the helper otherwise.
fn shift_by_register(word: u32) -> Option<Native> {
    if word & 0x0F20_0400 != 0x0E20_0400 {
        return None;
    }
    // Bit 28 is the scalar prefix.
    if word & (1 << 28) != 0 {
        return None;
    }
    if (word >> 11) & 0x1f != 0x08 {
        return None;
    }
    let size = 8u8 << ((word >> 22) & 3);
    if !matches!(size, 8 | 16) {
        return None;
    }
    Some(Native::ShiftReg {
        vd: (word & 0x1f) as Reg,
        vn: ((word >> 5) & 0x1f) as Reg,
        vm: ((word >> 16) & 0x1f) as Reg,
        q: word & (1 << 30) != 0,
        size,
        signed: word & (1 << 29) == 0,
    })
}

/// `FADD/FSUB/FMUL/FDIV/FMLA/FMLS Vd.T, Vn.T, Vm.T` at .2s/.4s/.2d.
///
/// The class and the `(opcode, variant, U)` decode mirror rox-interp's `fp_three_same`. The
/// binary16 forms (a different `0E40` prefix) stay on their existing path.
fn fp_three_same(word: u32) -> Option<Native> {
    if word & 0x1F20_0400 != 0x0E20_0400 {
        return None;
    }
    // Bit 28 is the scalar prefix (0 1 1 11110): only the vector forms are claimed.
    if word & (1 << 28) != 0 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let variant = word & (1 << 23) != 0;
    let double = word & (1 << 22) != 0;
    let opcode = (word >> 11) & 0x1f;
    let op = match (opcode, variant, u) {
        (0x1A, false, false) => FpOp::Add,
        (0x1A, true, false) => FpOp::Sub,
        (0x1B, false, true) => FpOp::Mul,
        (0x1F, false, true) => FpOp::Div,
        // FMAX/FMIN are not claimed: the fast path's select-and-sign sequence was only ever
        // exercised through its fallback (the host flags it checked were sticky), and it does
        // not reproduce the signed-zero rule. They take the single-instruction helper.
        (0x19, false, false) => FpOp::Mla,
        (0x19, true, false) => FpOp::Mls,
        _ => return None,
    };
    // A binary64 vector is always .2d.
    if double && !q {
        return None;
    }
    Some(Native::Fp {
        vd: (word & 0x1f) as Reg,
        vn: ((word >> 5) & 0x1f) as Reg,
        vm: ((word >> 16) & 0x1f) as Reg,
        q,
        double,
        op,
        elem: None,
    })
}

/// FMAXNM/FMINNM/FMAX/FMIN and FCMEQ/FCMGE/FCMGT (three same, `0 Q U 01110 0 x sz 1 Rm
/// opcode 1 Rn Rd`) and the compare-with-zero forms (two-register miscellaneous,
/// `0 Q U 01110 1 sz 10000 opcode 10 Rn Rd`), at .2s/.4s/.2d.
fn fp_noexc(word: u32) -> Option<Native> {
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let double = word & (1 << 22) != 0;
    if double && !q {
        return None;
    }
    let vd = (word & 0x1f) as Reg;
    let vn = ((word >> 5) & 0x1f) as Reg;
    let vm = ((word >> 16) & 0x1f) as Reg;
    let op = if word & 0x9F20_0400 == 0x0E20_0400 {
        let high = word & (1 << 23) != 0;
        match ((word >> 11) & 0x1f, u, high) {
            (0x18, false, false) | (0x1E, false, false) => NoExcOp::Max,
            (0x18, false, true) | (0x1E, false, true) => NoExcOp::Min,
            (0x1C, false, false) => NoExcOp::CmEq,
            (0x1C, true, false) => NoExcOp::CmGe,
            (0x1C, true, true) => NoExcOp::CmGt,
            _ => return None,
        }
    } else if word & 0x9FBE_0C00 == 0x0EA0_0800 {
        match ((word >> 12) & 0x1f, u) {
            (0x0C, false) => NoExcOp::CmGt0,
            (0x0C, true) => NoExcOp::CmGe0,
            (0x0D, false) => NoExcOp::CmEq0,
            (0x0D, true) => NoExcOp::CmLe0,
            (0x0E, false) => NoExcOp::CmLt0,
            _ => return None,
        }
    } else {
        return None;
    };
    Some(Native::FpNoExc {
        vd,
        vn,
        vm,
        q,
        double,
        scalar: false,
        op,
    })
}

/// FMUL/FMLA/FMLS (vector, by element) at .2s/.4s/.2d:
/// `0 Q 0 01111 1 sz L M Rm opcode H 0 Rn Rd`, opcode 1001 / 0001 / 0101.
fn fp_by_element(word: u32) -> Option<Native> {
    if word & 0xBF80_0400 != 0x0F80_0000 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let double = word & (1 << 22) != 0;
    let op = match (word >> 12) & 0xF {
        0x9 => FpOp::Mul,
        0x1 => FpOp::Mla,
        0x5 => FpOp::Mls,
        _ => return None,
    };
    let h = (word >> 11) & 1;
    let l = (word >> 21) & 1;
    let index = if double {
        if l != 0 || !q {
            return None;
        }
        h
    } else {
        (h << 1) | l
    };
    Some(Native::Fp {
        vd: (word & 0x1f) as Reg,
        vn: ((word >> 5) & 0x1f) as Reg,
        vm: ((word >> 16) & 0x1f) as Reg,
        q,
        double,
        op,
        elem: Some(index as u8),
    })
}

/// FSQRT (vector): `0 Q 1 01110 1 sz 10000 11111 10 Rn Rd`.
fn fp_sqrt_vector(word: u32) -> Option<Native> {
    if word & 0xBFBF_FC00 != 0x2EA1_F800 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let double = word & (1 << 22) != 0;
    if double && !q {
        return None;
    }
    let vn = ((word >> 5) & 0x1f) as Reg;
    Some(Native::Fp {
        vd: (word & 0x1f) as Reg,
        vn,
        vm: vn,
        q,
        double,
        op: FpOp::Sqrt,
        elem: None,
    })
}

/// Emit one native template.
///
/// `slow` is the compiler's cold fallback label: the floating-point and shift-by-register
/// templates branch there when the fast path cannot be exact, and the caller emits the
/// single-instruction helper call at that label. `base` is the host register holding guest Xn
/// for [Native::Ld1r] and is otherwise ignored; the caller has already materialised it.
pub(crate) fn emit(
    asm: &mut Emit<'_>,
    native: Native,
    slow: Label,
    base: HReg,
) -> Result<(), T1Error> {
    match native {
        Native::ThreeSame {
            vd,
            vn,
            vm,
            q,
            size,
            op,
        } => emit_three_same(asm, vd, vn, vm, q, size, op),
        Native::Shift {
            vd,
            vn,
            q,
            size,
            op,
            amount,
        } => emit_shift(asm, vd, vn, q, size, op, amount),
        Native::Unary {
            vd,
            vn,
            q,
            size,
            op,
        } => emit_unary(asm, vd, vn, q, size, op),
        Native::Rev { vd, vn, q, op } => emit_rev(asm, vd, vn, q, op),
        Native::Aes { vd, vn, op } => emit_aes(asm, vd, vn, op),
        Native::Fp {
            vd,
            vn,
            vm,
            q,
            double,
            op,
            elem,
        } => emit_fp(asm, vd, vn, vm, q, double, op, slow, false, elem),
        Native::FpScalar {
            vd,
            vn,
            vm,
            double,
            op,
        } => emit_fp(asm, vd, vn, vm, false, double, op, slow, true, None),
        Native::ByElement {
            vd,
            vn,
            vm,
            q,
            size,
            index,
            op,
        } => emit_by_element(asm, vd, vn, vm, q, size, index, op),
        Native::Across {
            vd,
            vn,
            q,
            size,
            op,
        } => emit_across(asm, vd, vn, q, size, op),
        Native::Ld1r { rt, q, size, .. } => emit_ld1r(asm, rt, q, size, base),
        Native::ShiftReg {
            vd,
            vn,
            vm,
            q,
            size,
            signed,
        } => emit_shift_register(asm, vd, vn, vm, q, size, signed, slow),
        Native::Ld1Multi {
            rt, load, q, count, ..
        } => emit_ld1_multiple(asm, rt, load, q, count, base),
        Native::Ld4 { rt, size, .. } => emit_ld4(asm, rt, size, base),
        Native::Ld2 { rt, size, .. } => emit_ld2(asm, rt, size, base),
        Native::Cvtf {
            vd,
            unsigned,
            is_64,
            double,
            ..
        } => emit_cvtf(asm, vd, unsigned, is_64, double, slow),
        Native::FpCmp {
            rn,
            rm,
            zero,
            double,
            ..
        } => emit_fcmp(asm, rn, rm, zero, double, slow),
        Native::FpCcmp {
            rn,
            rm,
            cond,
            nzcv,
            double,
        } => {
            asm.fpcr_guard(slow)?;
            let compare = asm.label();
            let done = asm.label();
            crate::compiler::emit_nzcv_arm_from_host(asm)?;
            asm.shr_r(HReg::EAX, ShiftCount::Imm(28))?;
            asm.mov_ri(HReg::ECX, i64::from(cond_table(cond)))?;
            asm.raw(&[0x0F, 0xA3, 0xC1])?; // bt ecx, eax
            asm.jcc(X86Cond::B, compare)?;
            asm.mov_mi(
                &Mem::base(STATE).disp(NZCV_OFF),
                i64::from(crate::abi::nzcv_to_host(u32::from(nzcv) << 28)),
                Size::D32,
            )?;
            asm.jmp(done)?;
            asm.bind(compare)?;
            emit_fcmp(asm, rn, rm, false, double, slow)?;
            asm.bind(done)?;
            Ok(())
        }
        Native::FpNoExc {
            vd,
            vn,
            vm,
            q,
            double,
            scalar,
            op,
        } => emit_fp_noexc(asm, vd, vn, vm, q, double, scalar, op, slow),
        Native::FpCvt { vd, vn, to_double } => emit_fp_cvt(asm, vd, vn, to_double, slow),
        Native::Fcvtz {
            vn,
            unsigned,
            is_64,
            double,
            round,
            ..
        } => emit_fcvtz(asm, vn, unsigned, is_64, double, round, slow),
        Native::Frint {
            vd,
            vn,
            double,
            mode,
            exact,
        } => {
            asm.fpcr_guard(slow)?;
            load_guest(asm, X0, v_mem(vn), false)?;
            let ucomis: &[u8] = if double { P66 } else { P0 };
            sse_rr(asm, ucomis, &[0x0F, 0x2E], X0, X0)?;
            asm.jcc(X86Cond::P, slow)?;
            emit_round_scalar(asm, X1, X0, double, mode)?;
            if exact {
                let same = asm.label();
                sse_rr(asm, ucomis, &[0x0F, 0x2E], X1, X0)?;
                asm.jcc(X86Cond::E, same)?;
                asm.alu_mi(AluOp::Or, &Mem::base(STATE).disp(FPSR_OFF), 0x10, Size::D32)?;
                asm.bind(same)?;
            }
            fp_publish(asm, vd, X1, false, double, true)
        }
        Native::VecCvt {
            vd,
            vn,
            q,
            to_float,
        } => emit_vec_cvt(asm, vd, vn, q, to_float, slow),
        Native::FpAcross { vd, vn, max } => {
            asm.fpcr_guard(slow)?;
            load_v128(asm, X0, v_mem(vn))?;
            copy(asm, X1, X0)?;
            sse_rr_imm(asm, P0, &[0x0F, 0xC2], X1, X1, 3)?; // NaN lanes
            sse_rr(asm, P0, &[0x0F, 0x50], 1, X1)?;
            asm.test_rr(HReg::ECX, HReg::ECX)?;
            asm.jcc(X86Cond::Ne, slow)?;
            pshufd(asm, X1, X0, 0x4E)?; // swap the halves
            fp_minmax_lanes(asm, X0, X1, max, P0)?;
            pshufd(asm, X1, X0, 0xB1)?; // swap within the pairs
            fp_minmax_lanes(asm, X0, X1, max, P0)?;
            clear(asm, X3)?;
            sse_rr(asm, &[0xF3], &[0x0F, 0x10], X3, X0)?; // movss: lane 0 only
            store_guest(asm, v_mem(vd), X3, true)
        }
        Native::LdStLane {
            rt,
            load,
            size,
            index,
            ..
        } => {
            let mem = Mem::base(base);
            if load {
                asm.guest_access()?;
                match size {
                    8 => asm.movzx_rm(HReg::EAX, &mem, Size::B8)?,
                    16 => asm.movzx_rm(HReg::EAX, &mem, Size::W16)?,
                    32 => asm.mov_rm(HReg::EAX, &mem)?,
                    _ => asm.mov_rm(HReg::RAX, &mem)?,
                }
                load_v128(asm, X0, v_mem(rt))?;
                extra::pinsr_lane(asm, X0, HReg::RAX, size, index)?;
                store_guest(asm, v_mem(rt), X0, true)
            } else {
                asm.vflush_reg(rt)?;
                let disp = v_mem(rt) + i32::from(index) * i32::from(size / 8);
                let width = match size {
                    8 => Size::B8,
                    16 => Size::W16,
                    32 => Size::D32,
                    _ => Size::Q64,
                };
                asm.mov_rm(HReg::RAX.with_size(width), &Mem::base(STATE).disp(disp))?;
                asm.guest_access()?;
                asm.mov_mr(&mem, HReg::RAX.with_size(width))?;
                Ok(())
            }
        }
        Native::FrintVec {
            vd,
            vn,
            q,
            double,
            mode,
            exact,
        } => {
            asm.fpcr_guard(slow)?;
            load_guest(asm, X0, v_mem(vn), q)?;
            let packed = if double { P66 } else { P0 };
            copy(asm, X1, X0)?;
            sse_rr_imm(asm, packed, &[0x0F, 0xC2], X1, X1, 3)?; // NaN lanes
            sse_rr(asm, packed, &[0x0F, 0x50], 1, X1)?;
            asm.test_rr(HReg::ECX, HReg::ECX)?;
            asm.jcc(X86Cond::Ne, slow)?;
            emit_round(asm, X1, X0, double, mode, true)?;
            if exact {
                // IXC when any live lane changed (no NaN lanes remain).
                let same = asm.label();
                copy(asm, X2, X1)?;
                sse_rr_imm(asm, packed, &[0x0F, 0xC2], X2, X0, 4)?; // cmpneq
                sse_rr(asm, packed, &[0x0F, 0x50], 1, X2)?;
                asm.test_rr(HReg::ECX, HReg::ECX)?;
                asm.jcc(X86Cond::E, same)?;
                asm.alu_mi(AluOp::Or, &Mem::base(STATE).disp(FPSR_OFF), 0x10, Size::D32)?;
                asm.bind(same)?;
            }
            store_guest(asm, v_mem(vd), X1, q)
        }
        Native::Fcvtl { vd, vn, upper } => {
            asm.fpcr_guard(slow)?;
            load_v128(asm, X0, v_mem(vn))?;
            if upper {
                pshufd(asm, X0, X0, 0xEE)?;
            }
            sse_rr(asm, &[0xF3], &[0x0F, 0x7E], X0, X0)?; // keep the two source lanes
            copy(asm, X1, X0)?;
            sse_rr_imm(asm, P0, &[0x0F, 0xC2], X1, X1, 3)?; // cmpunordps
            sse_rr(asm, P0, &[0x0F, 0x50], 1, X1)?;
            asm.test_rr(HReg::ECX, HReg::ECX)?;
            asm.jcc(X86Cond::Ne, slow)?;
            sse_rr(asm, P0, &[0x0F, 0x5A], X1, X0)?; // cvtps2pd
            store_guest(asm, v_mem(vd), X1, true)
        }
        Native::Scvtf2d { vd, vn } => {
            asm.fpcr_guard(slow)?;
            load_v128(asm, X0, v_mem(vn))?;
            let exact = asm.label();
            let inexact = asm.label();
            clear(asm, X1)?;
            clear(asm, X2)?;
            asm.raw(&[0x66, 0x48, 0x0F, 0x7E, 0xC0])?; // movq rax, xmm0
            asm.raw(&[0xF2, 0x48, 0x0F, 0x2A, 0xC8])?; // cvtsi2sd xmm1, rax
            asm.raw(&[0xF2, 0x48, 0x0F, 0x2C, 0xC9])?; // cvttsd2si rcx, xmm1
            asm.alu_rr(AluOp::Cmp, HReg::RCX, HReg::RAX)?;
            asm.jcc(X86Cond::Ne, inexact)?;
            asm.raw(&[0x66, 0x48, 0x0F, 0x3A, 0x16, 0xC0, 0x01])?; // pextrq rax, xmm0, 1
            asm.raw(&[0xF2, 0x48, 0x0F, 0x2A, 0xD0])?; // cvtsi2sd xmm2, rax
            asm.raw(&[0xF2, 0x48, 0x0F, 0x2C, 0xCA])?; // cvttsd2si rcx, xmm2
            asm.alu_rr(AluOp::Cmp, HReg::RCX, HReg::RAX)?;
            asm.jcc(X86Cond::E, exact)?;
            asm.bind(inexact)?;
            // Complete the second lane on the inexact path, then record IXC.
            asm.raw(&[0x66, 0x48, 0x0F, 0x3A, 0x16, 0xC0, 0x01])?; // pextrq rax, xmm0, 1
            clear(asm, X2)?;
            asm.raw(&[0xF2, 0x48, 0x0F, 0x2A, 0xD0])?; // cvtsi2sd xmm2, rax
            asm.alu_mi(AluOp::Or, &Mem::base(STATE).disp(FPSR_OFF), 0x10, Size::D32)?;
            asm.bind(exact)?;
            sse_rr(asm, P66, &[0x0F, 0x6C], X1, X2)?; // punpcklqdq
            store_guest(asm, v_mem(vd), X1, true)
        }
        Native::FpCsel {
            vd,
            vn,
            vm,
            cond,
            double,
        } => emit_fcsel(asm, vd, vn, vm, cond, double),
        Native::Extra(extra) => extra::emit(asm, extra),
    }
}

// ---------------------------------------------------------------- encodings

/// The 66 mandatory prefix.
const P66: &[u8] = &[0x66];
/// No mandatory prefix.
const P0: &[u8] = &[];

/// The REX prefix for an SSE instruction whose ModRM `reg` field names `reg` and whose `r/m`
/// field names register `rm` (`None` for a memory operand based on `rdi`), when one of them is
/// `xmm8`..`xmm15`.
fn sse_rex(asm: &mut Emit<'_>, reg: u8, rm: Option<u8>) -> Result<(), T1Error> {
    let r = (reg >> 3) & 1;
    let b = rm.map_or(0, |rm| (rm >> 3) & 1);
    if r | b != 0 {
        asm.raw(&[0x40 | (r << 2) | b])?;
    }
    Ok(())
}

/// Emit `prefix opcode /r` with a register ModRM operand.
fn sse_rr(
    asm: &mut Emit<'_>,
    prefix: &[u8],
    opcode: &[u8],
    dst: u8,
    src: u8,
) -> Result<(), T1Error> {
    debug_assert!(dst < 16 && src < 16);
    asm.raw(prefix)?;
    sse_rex(asm, dst, Some(src))?;
    asm.raw(opcode)?;
    asm.raw(&[0xC0 | ((dst & 7) << 3) | (src & 7)])?;
    Ok(())
}

/// Emit `prefix opcode /r` with a `[rdi + disp32]` operand, always in memory.
fn sse_mem_raw(
    asm: &mut Emit<'_>,
    prefix: &[u8],
    opcode: &[u8],
    reg: u8,
    disp: i32,
) -> Result<(), T1Error> {
    debug_assert!(reg < 16);
    asm.raw(prefix)?;
    sse_rex(asm, reg, None)?;
    asm.raw(opcode)?;
    asm.raw(&[0x80 | ((reg & 7) << 3) | 7])?;
    asm.raw(&disp.to_le_bytes())?;
    Ok(())
}

/// Emit `prefix opcode /r` with a guest vector source operand at `[rdi + disp32]`.
///
/// When the block's vector cache holds that register, the register form is emitted against
/// its cached host register instead. Only *source* operands go through here: a store uses
/// [store_v128].
fn sse_mem(
    asm: &mut Emit<'_>,
    prefix: &[u8],
    opcode: &[u8],
    reg: u8,
    disp: i32,
) -> Result<(), T1Error> {
    if let Some(vreg) = asm.cached_vreg(disp) {
        let host = asm.vsrc(vreg)?;
        return sse_rr(asm, prefix, opcode, reg, host);
    }
    sse_mem_raw(asm, prefix, opcode, reg, disp)
}

/// Emit `prefix opcode /r ib` (a register ModRM plus one immediate byte).
fn sse_rr_imm(
    asm: &mut Emit<'_>,
    prefix: &[u8],
    opcode: &[u8],
    dst: u8,
    src: u8,
    imm: u8,
) -> Result<(), T1Error> {
    sse_rr(asm, prefix, opcode, dst, src)?;
    asm.raw(&[imm])?;
    Ok(())
}

/// Emit a 0F-escape group-immediate shift: `66 0F opcode /group ib`, where the ModRM register
/// field is the group opcode and the ModRM r/m field is the xmm register.
fn sse_group_imm(
    asm: &mut Emit<'_>,
    opcode: u8,
    group: u8,
    xmm: u8,
    imm: u8,
) -> Result<(), T1Error> {
    debug_assert!(xmm < 16);
    asm.raw(P66)?;
    sse_rex(asm, 0, Some(xmm))?;
    asm.raw(&[0x0F, opcode])?;
    asm.raw(&[0xC0 | ((group & 7) << 3) | (xmm & 7)])?;
    asm.raw(&[imm])?;
    Ok(())
}

/// `movdqu xmm, [rdi + disp]`: load 16 bytes (from the vector cache when it holds the
/// register).
pub(crate) fn load_v128(asm: &mut Emit<'_>, xmm: u8, disp: i32) -> Result<(), T1Error> {
    sse_mem(asm, &[0xF3], &[0x0F, 0x6F], xmm, disp)
}

/// `movdqu [rdi + disp], xmm`: store 16 bytes. A whole guest vector register goes to the
/// vector cache instead, when it is enabled.
pub(crate) fn store_v128(asm: &mut Emit<'_>, disp: i32, xmm: u8) -> Result<(), T1Error> {
    if let Some(vreg) = asm.cacheable_vreg(disp) {
        let host = asm.vdst(vreg)?;
        return copy(asm, host, xmm);
    }
    sse_mem_raw(asm, &[0xF3], &[0x0F, 0x7F], xmm, disp)
}

/// `movdqu xmm, [rdi + disp]` on a plain assembler, for the SVE templates.
pub(crate) fn load_v128_raw(asm: &mut Assembler, xmm: u8, disp: i32) -> Result<(), T1Error> {
    let mut vc = VCache::disabled();
    load_v128(&mut Emit::new(asm, &mut vc), xmm, disp)
}

/// `movdqu [rdi + disp], xmm` on a plain assembler, for the SVE templates.
pub(crate) fn store_v128_raw(asm: &mut Assembler, disp: i32, xmm: u8) -> Result<(), T1Error> {
    let mut vc = VCache::disabled();
    store_v128(&mut Emit::new(asm, &mut vc), disp, xmm)
}

/// `movq xmm, [rdi + disp]`: load 8 bytes and clear the upper half.
fn load_v64(asm: &mut Emit<'_>, xmm: u8, disp: i32) -> Result<(), T1Error> {
    // The upper half of a cached register: move it down first.
    if let Some(vreg) = asm.cached_vreg(disp - 8)
        && (disp - V_OFF) % VREG_STRIDE == 8
    {
        let host = asm.vsrc(vreg)?;
        pshufd(asm, xmm, host, 0xEE)?;
        return sse_rr(asm, &[0xF3], &[0x0F, 0x7E], xmm, xmm);
    }
    sse_mem(asm, &[0xF3], &[0x0F, 0x7E], xmm, disp)
}

/// Store a guest vector: 16 bytes for Q = 1, 8 bytes plus a zeroed upper half for Q = 0.
///
/// This writes `CpuState::v` only. A V-register write is architecturally also a write of the
/// low 128 bits of the matching Z register with the rest of Z zeroed; when the guest can
/// observe Z (an SVE or SME persona, [crate::T1Config::neon_z_alias]) every store of a
/// written register to `CpuState::v` is paired with a [sync_z] mark, and whatever reads Z
/// next rebuilds the marked registers first.
///
/// The Q = 0 form clears the upper half in the register and still stores 16 bytes: a later
/// 16-byte load of the same register then forwards from one store instead of stalling on two
/// 8-byte ones.
fn store_guest(asm: &mut Emit<'_>, disp: i32, xmm: u8, q: bool) -> Result<(), T1Error> {
    if !q {
        // movq xmm, xmm: keep the low quadword, zero the high one.
        sse_rr(asm, &[0xF3], &[0x0F, 0x7E], xmm, xmm)?;
    }
    store_v128(asm, disp, xmm)?;
    if !q && let Some(vreg) = asm.cacheable_vreg(disp) {
        asm.vc.note_zero_extended(vreg, true);
    }
    Ok(())
}

/// Byte offset of `CpuState::z_stale[0]`.
const Z_STALE_OFF: i32 = offset_of!(CpuState, z_stale) as i32;

/// Record a write of guest vector `reg` for the lazy V/Z alias: one byte store into
/// `CpuState::z_stale`. `CpuState::v[reg]` is authoritative from here on and `CpuState::z[reg]`
/// is rebuilt (low half from V, the rest zero) by the next [emit_z_sync] or
/// `CpuState::sync_z`, which every consumer of Z runs first.
///
/// A plain store rather than a read-modify-write of a mask: consecutive NEON writes then form
/// no dependency chain through memory. Uses no register and leaves EFLAGS alone.
pub(crate) fn sync_z(asm: &mut Assembler, reg: Reg) -> Result<(), T1Error> {
    asm.mov_mi(
        &Mem::base(STATE).disp(Z_STALE_OFF + i32::from(reg)),
        1,
        Size::B8,
    )?;
    Ok(())
}

/// [sync_z] for a set of registers (bit n = Vn), in ascending order with each adjacent pair
/// merged into one 16-bit store.
pub(crate) fn emit_z_marks(asm: &mut Assembler, mut marks: u32) -> Result<(), T1Error> {
    while marks != 0 {
        let reg = marks.trailing_zeros();
        let mem = Mem::base(STATE).disp(Z_STALE_OFF + reg as i32);
        if reg < 31 && marks & (2 << reg) != 0 {
            asm.mov_mi(&mem, 0x0101, Size::W16)?;
            marks &= !(3 << reg);
        } else {
            asm.mov_mi(&mem, 1, Size::B8)?;
            marks &= !(1 << reg);
        }
    }
    Ok(())
}

/// Clear the lazy V/Z alias mark of `reg`: an SVE template has rewritten the whole Z register
/// (and refreshes `CpuState::v` from it). Uses no register and leaves EFLAGS alone.
pub(crate) fn emit_z_unmark(asm: &mut Assembler, reg: Reg) -> Result<(), T1Error> {
    asm.mov_mi(
        &Mem::base(STATE).disp(Z_STALE_OFF + i32::from(reg)),
        0,
        Size::B8,
    )?;
    Ok(())
}

/// Jump to `cold` when `reg` is marked in `CpuState::z_stale`. Clobbers EFLAGS.
pub(crate) fn emit_z_stale_check_reg(
    asm: &mut Assembler,
    reg: Reg,
    cold: Label,
) -> Result<(), T1Error> {
    asm.alu_mi(
        AluOp::Cmp,
        &Mem::base(STATE).disp(Z_STALE_OFF + i32::from(reg)),
        0,
        Size::B8,
    )?;
    asm.jcc(X86Cond::Ne, cold)?;
    Ok(())
}

/// Rebuild Z`reg` from V`reg` (zero above bit 127) and clear its `CpuState::z_stale` mark.
/// Uses `ymm0` and ends with `vzeroupper`; no general register, EFLAGS untouched.
pub(crate) fn emit_z_sync_reg(asm: &mut Assembler, reg: Reg) -> Result<(), T1Error> {
    use rox_asm::{VexOp, VexRm};
    let vmovdqu = |load: bool, l: bool| VexOp {
        pp: 2,
        map: 1,
        w: false,
        l,
        opcode: if load { 0x6F } else { 0x7F },
    };
    let z = Z_OFF + i32::from(reg) * ZREG_STRIDE;
    // A 128-bit VEX load clears the rest of ymm0: the first 32 bytes of Z in one store.
    let v = Mem::base(STATE).disp(v_mem(reg));
    asm.vex(vmovdqu(true, false), 0, 0, VexRm::Mem(&v), None)?;
    asm.vex(
        vmovdqu(false, true),
        0,
        0,
        VexRm::Mem(&Mem::base(STATE).disp(z)),
        None,
    )?;
    // vpxor ymm0, ymm0, ymm0
    let vpxor = VexOp {
        pp: 1,
        map: 1,
        w: false,
        l: true,
        opcode: 0xEF,
    };
    asm.vex(vpxor, 0, 0, VexRm::Reg(0), None)?;
    let mut offset = 32;
    while offset < ZREG_STRIDE {
        asm.vex(
            vmovdqu(false, true),
            0,
            0,
            VexRm::Mem(&Mem::base(STATE).disp(z + offset)),
            None,
        )?;
        offset += 32;
    }
    asm.vzeroupper()?;
    emit_z_unmark(asm, reg)
}

/// The inline half of the lazy V/Z alias check: jump to `cold` when any register is marked in
/// `CpuState::z_stale`. Clobbers `rax` and EFLAGS.
pub(crate) fn emit_z_stale_check(asm: &mut Assembler, cold: Label) -> Result<(), T1Error> {
    asm.mov_rm(HReg::RAX, &Mem::base(STATE).disp(Z_STALE_OFF))?;
    for word in 1..4 {
        asm.alu_rm(
            AluOp::Or,
            HReg::RAX,
            &Mem::base(STATE).disp(Z_STALE_OFF + 8 * word),
        )?;
    }
    asm.jcc(X86Cond::Ne, cold)?;
    Ok(())
}

/// The cold half of the lazy V/Z alias check: rebuild every marked Z register from its V
/// register, clear the marks and jump to `back`. Clobbers `rax`, `rcx`, `rdx` and EFLAGS.
pub(crate) fn emit_z_sync(asm: &mut Assembler, back: Label) -> Result<(), T1Error> {
    let top = asm.label();
    let next = asm.label();
    // rdx = register index, rcx = index * 16 (the V offset; shifted to index * 256 for Z).
    asm.alu_rr(AluOp::Xor, HReg::ECX, HReg::ECX)?;
    asm.alu_rr(AluOp::Xor, HReg::EDX, HReg::EDX)?;
    asm.bind(top)?;
    let mark = Mem::base(STATE).index(HReg::RDX, 1)?.disp(Z_STALE_OFF);
    asm.alu_mi(AluOp::Cmp, &mark, 0, Size::B8)?;
    asm.jcc(X86Cond::E, next)?;
    asm.mov_mi(&mark, 0, Size::B8)?;
    for half in 0..2 {
        asm.mov_rm(
            HReg::RAX,
            &Mem::base(STATE).index(HReg::RCX, 1)?.disp(V_OFF + 8 * half),
        )?;
        asm.shift_r(rox_asm::ShiftOp::Shl, HReg::RCX, ShiftCount::Imm(4))?;
        asm.mov_mr(
            &Mem::base(STATE).index(HReg::RCX, 1)?.disp(Z_OFF + 8 * half),
            HReg::RAX,
        )?;
        if half == 0 {
            asm.shift_r(rox_asm::ShiftOp::Shr, HReg::RCX, ShiftCount::Imm(4))?;
        }
    }
    asm.alu_rr(AluOp::Xor, HReg::EAX, HReg::EAX)?;
    let mut offset = VREG_STRIDE;
    while offset < ZREG_STRIDE {
        asm.mov_mr(
            &Mem::base(STATE).index(HReg::RCX, 1)?.disp(Z_OFF + offset),
            HReg::RAX,
        )?;
        offset += 8;
    }
    asm.shift_r(rox_asm::ShiftOp::Shr, HReg::RCX, ShiftCount::Imm(4))?;
    asm.bind(next)?;
    asm.alu_ri(AluOp::Add, HReg::RCX, i64::from(VREG_STRIDE))?;
    asm.alu_ri(AluOp::Add, HReg::RDX, 1)?;
    asm.alu_ri(AluOp::Cmp, HReg::RDX, 32)?;
    asm.jcc(X86Cond::Ne, top)?;
    asm.jmp(back)?;
    Ok(())
}

/// Load a guest vector: 16 bytes for Q = 1, the low 8 bytes (upper half cleared) for Q = 0.
fn load_guest(asm: &mut Emit<'_>, xmm: u8, disp: i32, q: bool) -> Result<(), T1Error> {
    if q {
        load_v128(asm, xmm, disp)
    } else {
        load_v64(asm, xmm, disp)
    }
}

/// The `[CpuState::v + 16 * reg]` offset of guest vector `reg`.
fn v_mem(reg: Reg) -> i32 {
    V_OFF + i32::from(reg) * VREG_STRIDE
}

/// `movdqa xmm, xmm`: register copy.
fn copy(asm: &mut Emit<'_>, dst: u8, src: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, 0x6F], dst, src)
}

/// The host register to read guest vector `reg` from in a whole-register template: its cache
/// register (loaded and marked recently used when absent), or `scratch` after a load when the
/// cache does not admit it.
pub(crate) fn src_xmm(asm: &mut Emit<'_>, scratch: u8, reg: Reg) -> Result<u8, T1Error> {
    if asm.cacheable_vreg(v_mem(reg)).is_some() {
        asm.vsrc(reg)
    } else {
        load_v128(asm, scratch, v_mem(reg))?;
        Ok(scratch)
    }
}

/// The host register a whole-register template writes guest `vd` into: its cache register, or
/// `scratch` when the cache does not admit it (then [finish_xmm] stores it).
///
/// Call this after every source was obtained with [src_xmm]: allocating the destination may
/// evict the least recently used slot, which is never a source just touched.
pub(crate) fn dst_xmm(asm: &mut Emit<'_>, scratch: u8, vd: Reg) -> Result<u8, T1Error> {
    if asm.cacheable_vreg(v_mem(vd)).is_some() {
        asm.vdst(vd)
    } else {
        Ok(scratch)
    }
}

/// Complete a write made into the register [dst_xmm] returned.
pub(crate) fn finish_xmm(asm: &mut Emit<'_>, vd: Reg, host: u8) -> Result<(), T1Error> {
    if asm.cacheable_vreg(v_mem(vd)).is_none() {
        store_v128(asm, v_mem(vd), host)?;
    }
    Ok(())
}

/// The VEX form of a legacy `66`-prefixed SSE opcode (`0F xx`, `0F 38 xx` or `0F 3A xx`).
fn vex_op(encoding: &[u8]) -> rox_asm::VexOp {
    let (map, opcode) = match encoding {
        [0x0F, op] => (1, *op),
        [0x0F, 0x38, op] => (2, *op),
        [0x0F, 0x3A, op] => (3, *op),
        _ => unreachable!("not an SSE opcode"),
    };
    rox_asm::VexOp {
        pp: 1,
        map,
        w: false,
        l: false,
        opcode,
    }
}

/// `v<op> dst, a, b` (VEX.128, three operands) for a `66`-prefixed SSE opcode.
pub(crate) fn vex3(
    asm: &mut Emit<'_>,
    encoding: &[u8],
    dst: u8,
    a: u8,
    b: u8,
) -> Result<(), T1Error> {
    debug_assert!(dst < 16 && a < 16 && b < 16);
    asm.vex(vex_op(encoding), dst, a, rox_asm::VexRm::Reg(b), None)?;
    Ok(())
}

/// `v<shift> dst, src, imm` for the `66 0F 71/72/73 /group ib` shift-by-immediate family.
pub(crate) fn vex_shift(
    asm: &mut Emit<'_>,
    opcode: u8,
    group: u8,
    dst: u8,
    src: u8,
    imm: u8,
) -> Result<(), T1Error> {
    debug_assert!(dst < 16 && src < 16);
    asm.vex(
        vex_op(&[0x0F, opcode]),
        group,
        dst,
        rox_asm::VexRm::Reg(src),
        Some(imm),
    )?;
    Ok(())
}

/// `vpbroadcast{b,w,d,q} dst, src` (AVX2): the low lane of `src` into every lane of `dst`.
pub(crate) fn vbroadcast(asm: &mut Emit<'_>, size: u8, dst: u8, src: u8) -> Result<(), T1Error> {
    let opcode = match size {
        8 => 0x78,
        16 => 0x79,
        32 => 0x58,
        _ => 0x59,
    };
    asm.vex(
        vex_op(&[0x0F, 0x38, opcode]),
        dst,
        0,
        rox_asm::VexRm::Reg(src),
        None,
    )?;
    Ok(())
}

/// `pxor xmm, xmm`: clear a register.
fn clear(asm: &mut Emit<'_>, xmm: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, 0xEF], xmm, xmm)
}

/// `pshufd xmm, xmm, imm`.
fn pshufd(asm: &mut Emit<'_>, dst: u8, src: u8, imm: u8) -> Result<(), T1Error> {
    sse_rr_imm(asm, P66, &[0x0F, 0x70], dst, src, imm)
}

/// `pshuflw xmm, xmm, imm`.
fn pshuflw(asm: &mut Emit<'_>, dst: u8, src: u8, imm: u8) -> Result<(), T1Error> {
    sse_rr_imm(asm, &[0xF2], &[0x0F, 0x70], dst, src, imm)
}

/// `pshufb xmm, xmm` (the control operand is the second register).
fn pshufb(asm: &mut Emit<'_>, dst: u8, control: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, 0x38, 0x00], dst, control)
}

/// `pcmpeqb xmm, xmm`.
fn pcmpeqb(asm: &mut Emit<'_>, dst: u8, src: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, 0x74], dst, src)
}

/// `pcmpgtb/w/d/q xmm, xmm` (signed).
fn pcmpgtb(asm: &mut Emit<'_>, dst: u8, src: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, 0x64], dst, src)
}

fn pcmpgtd(asm: &mut Emit<'_>, dst: u8, src: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, 0x66], dst, src)
}

fn pcmpgtq(asm: &mut Emit<'_>, dst: u8, src: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, 0x38, 0x37], dst, src)
}

/// `pand xmm, xmm`.
fn pand(asm: &mut Emit<'_>, dst: u8, src: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, 0xDB], dst, src)
}

/// `pandn xmm, xmm`: `dst = ~dst & src`.
fn pandn(asm: &mut Emit<'_>, dst: u8, src: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, 0xDF], dst, src)
}

/// `por xmm, xmm`.
fn por(asm: &mut Emit<'_>, dst: u8, src: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, 0xEB], dst, src)
}

/// `pxor xmm, xmm`.
fn pxor(asm: &mut Emit<'_>, dst: u8, src: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, 0xEF], dst, src)
}

/// `pmovmskb r32, xmm`.
fn pmovmskb(asm: &mut Assembler, gpr: HReg, xmm: u8) -> Result<(), T1Error> {
    debug_assert!(xmm < 8);
    asm.raw(P66)?;
    asm.raw(&[0x0F, 0xD7])?;
    asm.raw(&[0xC0 | ((gpr.num() & 7) << 3) | (xmm & 7)])?;
    Ok(())
}

/// `movd xmm, r32`.
pub(crate) fn movd_xmm_gpr(asm: &mut Assembler, xmm: u8, gpr: HReg) -> Result<(), T1Error> {
    debug_assert!(xmm < 8 && gpr.num() < 8);
    asm.raw(P66)?;
    asm.raw(&[0x0F, 0x6E])?;
    asm.raw(&[0xC0 | ((xmm & 7) << 3) | (gpr.num() & 7)])?;
    Ok(())
}

/// `movd r32, xmm`.
fn movd_gpr_xmm(asm: &mut Assembler, gpr: HReg, xmm: u8) -> Result<(), T1Error> {
    debug_assert!(xmm < 8 && gpr.num() < 8);
    asm.raw(P66)?;
    asm.raw(&[0x0F, 0x7E])?;
    asm.raw(&[0xC0 | ((xmm & 7) << 3) | (gpr.num() & 7)])?;
    Ok(())
}

/// Read lane `index` of `size` bits (zero-extended) of cache register `xmm` into `eax`/`rax`
/// with no memory round trip: `movd`/`movq` for lane 0, `pextr{b,w,d,q}` otherwise.
pub(crate) fn extract_lane_rax(
    asm: &mut Emit<'_>,
    xmm: u8,
    size: u8,
    index: u8,
) -> Result<(), T1Error> {
    debug_assert!(xmm < 16);
    let r = (xmm >> 3) & 1;
    let modrm = 0xC0 | ((xmm & 7) << 3);
    match (size, index) {
        (64, 0) => asm.raw(&[0x66, 0x48 | (r << 2), 0x0F, 0x7E, modrm])?,
        (32, 0) => {
            asm.raw(&[0x66])?;
            if r != 0 {
                asm.raw(&[0x44])?;
            }
            asm.raw(&[0x0F, 0x7E, modrm])?;
        }
        (64, _) => asm.raw(&[0x66, 0x48 | (r << 2), 0x0F, 0x3A, 0x16, modrm, index])?,
        (32, _) => {
            asm.raw(&[0x66])?;
            if r != 0 {
                asm.raw(&[0x44])?;
            }
            asm.raw(&[0x0F, 0x3A, 0x16, modrm, index])?;
        }
        (16, _) => {
            // pextrw r32, xmm, imm8 (reg = destination).
            asm.raw(&[0x66])?;
            if r != 0 {
                asm.raw(&[0x41])?;
            }
            asm.raw(&[0x0F, 0xC5, 0xC0 | (xmm & 7), index])?;
        }
        _ => {
            asm.raw(&[0x66])?;
            if r != 0 {
                asm.raw(&[0x44])?;
            }
            asm.raw(&[0x0F, 0x3A, 0x14, modrm, index])?;
        }
    }
    Ok(())
}

/// `movq xmm, r64`.
fn movq_xmm_gpr(asm: &mut Assembler, xmm: u8, gpr: HReg) -> Result<(), T1Error> {
    debug_assert!(xmm < 8 && gpr.num() < 8);
    asm.raw(&[0x66, 0x48, 0x0F, 0x6E])?;
    asm.raw(&[0xC0 | ((xmm & 7) << 3) | (gpr.num() & 7)])?;
    Ok(())
}

/// A variable shift whose count comes from the low 64 bits of `count`.
///
/// Intel clamps the count per element width: a left/right logical shift above the width gives
/// zero, and an arithmetic right shift gives the sign fill, which is exactly the architecture's
/// out-of-range behaviour.
fn shift_by(asm: &mut Emit<'_>, opcode: u8, dst: u8, count: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, opcode], dst, count)
}

/// Emit a 16-byte constant into the instruction stream and return its offset.
///
/// The constant is reached by a RIP-relative load; the block image moves as a unit, so the
/// displacement stays valid in a persistent cache.
fn emit_const16(asm: &mut Emit<'_>, bytes: &[u8; 16]) -> Result<i32, T1Error> {
    let pos = i32::try_from(asm.len()).map_err(|_| T1Error::CacheImage("block too large"))?;
    asm.raw(bytes)?;
    Ok(pos)
}

/// `movdqu xmm, [rip + disp]`: load a 16-byte constant emitted by [`emit_const16`].
fn load_const(asm: &mut Emit<'_>, xmm: u8, pos: i32) -> Result<(), T1Error> {
    debug_assert!(xmm < 8, "the templates only use xmm0..xmm7");
    let start = i32::try_from(asm.len()).map_err(|_| T1Error::CacheImage("block too large"))?;
    let displacement = pos - (start + 8);
    asm.raw(&[0xF3, 0x0F, 0x6F, 0x05 | ((xmm & 7) << 3)])?;
    asm.raw(&displacement.to_le_bytes())?;
    Ok(())
}

/// Emit the constants of a template out of line: jump over them, place them, continue.
fn const_block(asm: &mut Emit<'_>, constants: &[[u8; 16]]) -> Result<Vec<i32>, T1Error> {
    let skip = asm.label();
    asm.jmp(skip)?;
    let mut positions = Vec::with_capacity(constants.len());
    for constant in constants {
        positions.push(emit_const16(asm, constant)?);
    }
    asm.bind(skip)?;
    Ok(positions)
}

/// The integer three-same x86 encoding for one element width, when one host instruction
/// computes the whole lane operation.
fn three_same_enc(size: u8, op: IntOp) -> (&'static [u8], &'static [u8]) {
    match (op, size) {
        (IntOp::Add, 8) => (P66, &[0x0F, 0xFC]),
        (IntOp::Add, 16) => (P66, &[0x0F, 0xFD]),
        (IntOp::Add, 32) => (P66, &[0x0F, 0xFE]),
        (IntOp::Add, 64) => (P66, &[0x0F, 0xD4]),
        (IntOp::Sub, 8) => (P66, &[0x0F, 0xF8]),
        (IntOp::Sub, 16) => (P66, &[0x0F, 0xF9]),
        (IntOp::Sub, 32) => (P66, &[0x0F, 0xFA]),
        (IntOp::Sub, 64) => (P66, &[0x0F, 0xFB]),
        (IntOp::And, _) => (P66, &[0x0F, 0xDB]),
        (IntOp::Orr, _) => (P66, &[0x0F, 0xEB]),
        (IntOp::Eor, _) => (P66, &[0x0F, 0xEF]),
        (IntOp::CmEq, 8) => (P66, &[0x0F, 0x74]),
        (IntOp::CmEq, 16) => (P66, &[0x0F, 0x75]),
        (IntOp::CmEq, 32) => (P66, &[0x0F, 0x76]),
        (IntOp::CmEq, 64) => (P66, &[0x0F, 0x38, 0x29]),
        (IntOp::CmGt, 8) => (P66, &[0x0F, 0x64]),
        (IntOp::CmGt, 16) => (P66, &[0x0F, 0x65]),
        (IntOp::CmGt, 32) => (P66, &[0x0F, 0x66]),
        (IntOp::CmGt, 64) => (P66, &[0x0F, 0x38, 0x37]),
        (IntOp::SMax, 8) => (P66, &[0x0F, 0x38, 0x3C]),
        (IntOp::SMax, 16) => (P66, &[0x0F, 0xEE]),
        (IntOp::SMax, 32) => (P66, &[0x0F, 0x38, 0x3D]),
        (IntOp::UMax, 8) => (P66, &[0x0F, 0xDE]),
        (IntOp::UMax, 16) => (P66, &[0x0F, 0x38, 0x3E]),
        (IntOp::UMax, 32) => (P66, &[0x0F, 0x38, 0x3F]),
        (IntOp::SMin, 8) => (P66, &[0x0F, 0x38, 0x38]),
        (IntOp::SMin, 16) => (P66, &[0x0F, 0xEA]),
        (IntOp::SMin, 32) => (P66, &[0x0F, 0x38, 0x39]),
        (IntOp::UMin, 8) => (P66, &[0x0F, 0xDA]),
        (IntOp::UMin, 16) => (P66, &[0x0F, 0x38, 0x3A]),
        (IntOp::UMin, 32) => (P66, &[0x0F, 0x38, 0x3B]),
        (IntOp::SqAdd, 8) => (P66, &[0x0F, 0xEC]),
        (IntOp::SqAdd, 16) => (P66, &[0x0F, 0xED]),
        (IntOp::UqAdd, 8) => (P66, &[0x0F, 0xDC]),
        (IntOp::UqAdd, 16) => (P66, &[0x0F, 0xDD]),
        (IntOp::SqSub, 8) => (P66, &[0x0F, 0xE8]),
        (IntOp::SqSub, 16) => (P66, &[0x0F, 0xE9]),
        (IntOp::UqSub, 8) => (P66, &[0x0F, 0xD8]),
        (IntOp::UqSub, 16) => (P66, &[0x0F, 0xD9]),
        (IntOp::Mul, 16) => (P66, &[0x0F, 0xD5]),
        (IntOp::Mul, 32) => (P66, &[0x0F, 0x38, 0x40]),
        _ => unreachable!("the plan never selects this encoding"),
    }
}

/// `ADD/SUB/AND/ORR/EOR/CMEQ/CMGT`, the min/max family and the 8/16-bit multiplies.
fn emit_direct_three(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    size: u8,
    op: IntOp,
) -> Result<(), T1Error> {
    let (prefix, encoding) = three_same_enc(size, op);
    debug_assert!(prefix == P66);
    let a = src_xmm(asm, X0, vn)?;
    let b = src_xmm(asm, X1, vm)?;
    let d = dst_xmm(asm, X2, vd)?;
    if q {
        vex3(asm, encoding, d, a, b)?;
    } else {
        // The 64-bit form: compute on all lanes, keep the low half and zero the rest.
        vex3(asm, encoding, X3, a, b)?;
        vmovq_zero(asm, d, X3)?;
    }
    finish_xmm(asm, vd, d)
}

/// `vmovq dst, src`: the low quadword of `src`, the upper half cleared.
pub(crate) fn vmovq_zero(asm: &mut Emit<'_>, dst: u8, src: u8) -> Result<(), T1Error> {
    asm.vex(
        rox_asm::VexOp {
            pp: 2,
            map: 1,
            w: false,
            l: false,
            opcode: 0x7E,
        },
        dst,
        0,
        rox_asm::VexRm::Reg(src),
        None,
    )?;
    Ok(())
}

/// The two host encodings of a min/max operation, signed or unsigned.
fn minmax_enc(size: u8, max: bool, signed: bool) -> (&'static [u8], &'static [u8]) {
    match (size, max, signed) {
        (8, true, true) => (P66, &[0x0F, 0x38, 0x3C]),
        (16, true, true) => (P66, &[0x0F, 0xEE]),
        (32, true, true) => (P66, &[0x0F, 0x38, 0x3D]),
        (8, true, false) => (P66, &[0x0F, 0xDE]),
        (16, true, false) => (P66, &[0x0F, 0x38, 0x3E]),
        (32, true, false) => (P66, &[0x0F, 0x38, 0x3F]),
        (8, false, true) => (P66, &[0x0F, 0x38, 0x38]),
        (16, false, true) => (P66, &[0x0F, 0xEA]),
        (32, false, true) => (P66, &[0x0F, 0x38, 0x39]),
        (8, false, false) => (P66, &[0x0F, 0xDA]),
        (16, false, false) => (P66, &[0x0F, 0x38, 0x3A]),
        (32, false, false) => (P66, &[0x0F, 0x38, 0x3B]),
        _ => unreachable!("the plan only selects 8/16/32-bit min/max"),
    }
}

/// The host add/subtract encoding first, then the saturating family.
fn add_sub_enc(
    size: u8,
    sub: bool,
    saturating: bool,
    signed: bool,
) -> (&'static [u8], &'static [u8]) {
    match (size, sub, saturating, signed) {
        (8, false, false, _) => (P66, &[0x0F, 0xFC]),
        (16, false, false, _) => (P66, &[0x0F, 0xFD]),
        (32, false, false, _) => (P66, &[0x0F, 0xFE]),
        (8, true, false, _) => (P66, &[0x0F, 0xF8]),
        (16, true, false, _) => (P66, &[0x0F, 0xF9]),
        (32, true, false, _) => (P66, &[0x0F, 0xFA]),
        (8, false, true, true) => (P66, &[0x0F, 0xEC]),
        (16, false, true, true) => (P66, &[0x0F, 0xED]),
        (8, false, true, false) => (P66, &[0x0F, 0xDC]),
        (16, false, true, false) => (P66, &[0x0F, 0xDD]),
        (8, true, true, true) => (P66, &[0x0F, 0xE8]),
        (16, true, true, true) => (P66, &[0x0F, 0xE9]),
        (8, true, true, false) => (P66, &[0x0F, 0xD8]),
        (16, true, true, false) => (P66, &[0x0F, 0xD9]),
        _ => unreachable!("the plan only selects the direct encodings"),
    }
}

/// `SABD/UABD/SABA/UABA`.
///
/// `|a - b|` is `max(a, b) - min(a, b)` and the difference of the two extremes is always in
/// `[0, 2^w - 1]`, so a wrapping lane subtract produces the exact magnitude. SABA/UABA then
/// add the destination lane, wrapping (the architecture does not saturate these).
#[allow(clippy::too_many_arguments)]
fn emit_abd(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    size: u8,
    unsigned: bool,
    accumulate: bool,
) -> Result<(), T1Error> {
    load_guest(asm, X0, v_mem(vn), q)?;
    load_guest(asm, X1, v_mem(vm), q)?;
    let (max_prefix, max_enc) = minmax_enc(size, true, !unsigned);
    let (min_prefix, min_enc) = minmax_enc(size, false, !unsigned);
    copy(asm, X2, X0)?;
    sse_rr(asm, max_prefix, max_enc, X2, X1)?;
    sse_rr(asm, min_prefix, min_enc, X0, X1)?;
    let (sub_prefix, sub_enc) = add_sub_enc(size, true, false, false);
    sse_rr(asm, sub_prefix, sub_enc, X2, X0)?;
    if accumulate {
        load_guest(asm, X3, v_mem(vd), q)?;
        let (add_prefix, add_enc) = add_sub_enc(size, false, false, false);
        sse_rr(asm, add_prefix, add_enc, X2, X3)?;
    }
    copy(asm, X0, X2)?;
    store_guest(asm, v_mem(vd), X0, q)
}

/// The 16-bit lane mask with `value` in every element.
fn broadcast16(value: u16) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    for index in 0..8 {
        bytes[2 * index..2 * index + 2].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// The 32-bit lane mask with `value` in every element.
fn broadcast32(value: u32) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    for index in 0..4 {
        bytes[4 * index..4 * index + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// `SHADD/UHADD/SHSUB/UHSUB/SRHADD/URHADD`.
///
/// With `a = 2A + x` and `b = 2B + y` (`A`, `B` the per-lane shifts and `x`, `y` the low
/// bits), `floor((a + b) / 2) = A + B + (x & y)` and `floor((a - b) / 2) = A - B - (x < y)`;
/// the rounding forms replace the correction with `x | y`. The 8-bit shifts of the whole
/// 16-bit lane are masked per byte, and the signed ones also OR in the byte sign bits, so no
/// widening is needed.
fn emit_halving(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    size: u8,
    op: IntOp,
) -> Result<(), T1Error> {
    let logical = matches!(op, IntOp::UhAdd | IntOp::UhSub | IntOp::UrhAdd);
    let sub = matches!(op, IntOp::ShSub | IntOp::UhSub);
    let rounding = matches!(op, IntOp::SrhAdd | IntOp::UrhAdd);
    let signed = !logical;
    if size == 8 {
        // The byte path needs the 0x7F/0x80 masks and the low-bit mask.
        let constants = [
            broadcast16(0x7F7F),
            broadcast16(0x8080),
            broadcast16(0x0101),
        ];
        let positions = const_block(asm, &constants)?;
        load_guest(asm, X0, v_mem(vn), q)?;
        load_guest(asm, X1, v_mem(vm), q)?;
        clear(asm, X4)?;
        emit_byte_shift1(asm, X0, X2, X4, signed, positions[0], positions[1])?;
        emit_byte_shift1(asm, X1, X3, X4, signed, positions[0], positions[1])?;
        // The combine must stay inside each byte: a 16-bit add would carry into the
        // neighbouring lane.
        let (opcode, prefix) = if sub {
            (0xF8u8, P66) // psubb
        } else {
            (0xFC, P66) // paddb
        };
        sse_rr(asm, prefix, &[0x0F, opcode], X2, X3)?;
        if rounding {
            copy(asm, X5, X0)?;
            por(asm, X5, X1)?;
        } else if sub {
            copy(asm, X5, X0)?;
            pandn(asm, X5, X1)?;
        } else {
            copy(asm, X5, X0)?;
            pand(asm, X5, X1)?;
        }
        load_const(asm, X6, positions[2])?;
        pand(asm, X5, X6)?;
        let byte_opcode = if sub { 0xF8u8 } else { 0xFCu8 };
        sse_rr(asm, P66, &[0x0F, byte_opcode], X2, X5)?;
        copy(asm, X0, X2)?;
        return store_guest(asm, v_mem(vd), X0, q);
    }
    let (code, unit_position) = match size {
        16 => (0x71u8, emit_halving_constants(asm, 16)?),
        32 => (0x72, emit_halving_constants(asm, 32)?),
        _ => unreachable!("the plan only selects 8/16/32-bit halving"),
    };
    load_guest(asm, X0, v_mem(vn), q)?;
    load_guest(asm, X1, v_mem(vm), q)?;
    let shift_group = if logical { 2 } else { 4 };
    copy(asm, X2, X0)?;
    sse_group_imm(asm, code, shift_group, X2, 1)?;
    copy(asm, X3, X1)?;
    sse_group_imm(asm, code, shift_group, X3, 1)?;
    let (arith_prefix, arith_enc) = add_sub_enc(size, sub, false, false);
    sse_rr(asm, arith_prefix, arith_enc, X2, X3)?;
    if rounding {
        copy(asm, X5, X0)?;
        por(asm, X5, X1)?;
    } else if sub {
        copy(asm, X5, X0)?;
        pandn(asm, X5, X1)?;
    } else {
        copy(asm, X5, X0)?;
        pand(asm, X5, X1)?;
    }
    load_const(asm, X6, unit_position)?;
    pand(asm, X5, X6)?;
    sse_rr(asm, arith_prefix, arith_enc, X2, X5)?;
    copy(asm, X0, X2)?;
    store_guest(asm, v_mem(vd), X0, q)
}

/// Emit the "low bit set" constant for a halving width and return its position.
fn emit_halving_constants(asm: &mut Emit<'_>, size: u8) -> Result<i32, T1Error> {
    let constant = if size == 16 {
        broadcast16(1)
    } else {
        broadcast32(1)
    };
    let positions = const_block(asm, &[constant])?;
    Ok(positions[0])
}

/// A one-byte logical or arithmetic shift right of every byte in `src`, into `dst`.
///
/// The 16-bit `psrlw` moves the whole word; the mask drops the bits that crossed the byte
/// boundary, and the signed form ORs the source sign bits back in.
fn emit_byte_shift1(
    asm: &mut Emit<'_>,
    src: u8,
    dst: u8,
    zero: u8,
    signed: bool,
    mask_position: i32,
    sign_position: i32,
) -> Result<(), T1Error> {
    copy(asm, dst, src)?;
    sse_group_imm(asm, 0x71, 2, dst, 1)?;
    load_const(asm, X5, mask_position)?;
    pand(asm, dst, X5)?;
    if signed {
        copy(asm, X6, zero)?;
        pcmpgtb(asm, X6, src)?;
        load_const(asm, X5, sign_position)?;
        pand(asm, X6, X5)?;
        por(asm, dst, X6)?;
    }
    Ok(())
}

/// FPSR.QC, the cumulative saturation flag.
const FPSR_QC: i64 = 1 << 27;

/// Set FPSR.QC when the lane-equality mask `same` is not all-ones over the live elements.
fn emit_qc_if_differ(
    asm: &mut Emit<'_>,
    sat: u8,
    wrap: u8,
    size: u8,
    q: bool,
) -> Result<(), T1Error> {
    let valid: i64 = if q { 0xFFFF } else { 0x00FF };
    copy(asm, X5, sat)?;
    let opcode: &[u8] = if size == 16 {
        &[0x0F, 0x75] // pcmpeqw
    } else {
        &[0x0F, 0x74] // pcmpeqb
    };
    sse_rr(asm, P66, opcode, X5, wrap)?;
    pmovmskb(asm, HReg::EAX, X5)?;
    asm.and_ri(HReg::EAX, valid)?;
    asm.alu_ri(AluOp::Cmp, HReg::EAX, valid)?;
    let skip = asm.label();
    asm.jcc(X86Cond::E, skip)?;
    asm.alu_mi(
        AluOp::Or,
        &Mem::base(STATE).disp(FPSR_OFF),
        FPSR_QC,
        Size::D32,
    )?;
    asm.bind(skip)?;
    Ok(())
}

/// Set FPSR.QC when any lane of the all-ones `mask` is set.
fn emit_qc_if_mask(asm: &mut Emit<'_>, mask: u8) -> Result<(), T1Error> {
    pmovmskb(asm, HReg::EAX, mask)?;
    asm.test_rr(HReg::EAX, HReg::EAX)?;
    let skip = asm.label();
    asm.jcc(X86Cond::E, skip)?;
    asm.alu_mi(
        AluOp::Or,
        &Mem::base(STATE).disp(FPSR_OFF),
        FPSR_QC,
        Size::D32,
    )?;
    asm.bind(skip)?;
    Ok(())
}

/// `SQADD/UQADD/SQSUB/UQSUB` at 8/16 bits: the host SAT instruction plus the wrapping
/// instruction, whose difference is exactly the set of saturating lanes.
fn emit_sat_direct(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    size: u8,
    op: IntOp,
) -> Result<(), T1Error> {
    let signed = matches!(op, IntOp::SqAdd | IntOp::SqSub);
    let sub = matches!(op, IntOp::SqSub | IntOp::UqSub);
    let (sat_prefix, sat_enc) = add_sub_enc(size, sub, true, signed);
    let (wrap_prefix, wrap_enc) = add_sub_enc(size, sub, false, false);
    load_guest(asm, X0, v_mem(vn), q)?;
    load_guest(asm, X1, v_mem(vm), q)?;
    copy(asm, X4, X0)?;
    sse_rr(asm, sat_prefix, sat_enc, X0, X1)?;
    sse_rr(asm, wrap_prefix, wrap_enc, X4, X1)?;
    emit_qc_if_differ(asm, X0, X4, size, q)?;
    store_guest(asm, v_mem(vd), X0, q)
}

/// `MUL Vd.8B, Vn.8B, Vm.8B`.
///
/// There is no byte multiply: widen both operands to 16-bit lanes, multiply, mask each product
/// to its low byte and pack the two halves back.
fn emit_mul8(asm: &mut Emit<'_>, vd: Reg, vn: Reg, vm: Reg, q: bool) -> Result<(), T1Error> {
    let constants = [broadcast16(0x00FF)];
    let positions = const_block(asm, &constants)?;
    load_guest(asm, X0, v_mem(vn), q)?;
    load_guest(asm, X1, v_mem(vm), q)?;
    clear(asm, X4)?;
    copy(asm, X2, X0)?;
    sse_rr(asm, P66, &[0x0F, 0x60], X2, X4)?;
    copy(asm, X3, X0)?;
    sse_rr(asm, P66, &[0x0F, 0x68], X3, X4)?;
    copy(asm, X5, X1)?;
    sse_rr(asm, P66, &[0x0F, 0x60], X5, X4)?;
    copy(asm, X6, X1)?;
    sse_rr(asm, P66, &[0x0F, 0x68], X6, X4)?;
    sse_rr(asm, P66, &[0x0F, 0xD5], X2, X5)?;
    sse_rr(asm, P66, &[0x0F, 0xD5], X3, X6)?;
    load_const(asm, X5, positions[0])?;
    pand(asm, X2, X5)?;
    pand(asm, X3, X5)?;
    sse_rr(asm, P66, &[0x0F, 0x67], X2, X3)?;
    copy(asm, X0, X2)?;
    store_guest(asm, v_mem(vd), X0, q)
}

/// The `0x7FFF...` saturate constant for the signed forms.
fn sat_signed_constant() -> [u8; 16] {
    let mut bytes = [0xFFu8; 16];
    bytes[7] = 0x7F;
    bytes[15] = 0x7F;
    bytes
}

/// The `0x8000...` sign-bit constant.
fn sign64_constant() -> [u8; 16] {
    let mut bytes = [0x00u8; 16];
    bytes[7] = 0x80;
    bytes[15] = 0x80;
    bytes
}

/// `SQADD/UQADD/SQSUB/UQSUB` at 32- and 64-bit lanes, which have no host SAT instruction.
fn emit_saturating(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    size: u8,
    op: IntOp,
) -> Result<(), T1Error> {
    let signed = matches!(op, IntOp::SqAdd | IntOp::SqSub);
    let sub = matches!(op, IntOp::SqSub | IntOp::UqSub);
    let add = matches!(op, IntOp::SqAdd | IntOp::UqAdd);
    if size == 32 {
        let constants = [
            broadcast32(if signed { 0x7FFF_FFFF } else { 0x8000_0000 }),
            broadcast32(0x8000_0000),
        ];
        let positions = const_block(asm, &constants)?;
        load_guest(asm, X0, v_mem(vn), q)?;
        load_guest(asm, X1, v_mem(vm), q)?;
        let base_enc: u8 = if sub { 0xFA } else { 0xFE };
        copy(asm, X4, X0)?;
        sse_rr(asm, P66, &[0x0F, base_enc], X0, X1)?;
        if signed {
            // ovf = ((a ^ t) & (b ^ t)) >> 31; sat = (a >> 31) ^ 0x7FFFFFFF.
            copy(asm, X2, X4)?;
            pxor(asm, X2, X0)?;
            if sub {
                // For the subtract the second factor is (a ^ b), not (b ^ t).
                copy(asm, X3, X4)?;
                pxor(asm, X3, X1)?;
            } else {
                copy(asm, X3, X1)?;
                pxor(asm, X3, X0)?;
            }
            pand(asm, X2, X3)?;
            sse_group_imm(asm, 0x72, 4, X2, 31)?;
            emit_qc_if_mask(asm, X2)?;
            copy(asm, X3, X4)?;
            sse_group_imm(asm, 0x72, 4, X3, 31)?;
            load_const(asm, X5, positions[0])?;
            pxor(asm, X3, X5)?;
            // result = t ^ (ovf & (sat ^ t)); keep t in X5 for the last step.
            copy(asm, X5, X0)?;
            pxor(asm, X0, X3)?;
            pand(asm, X0, X2)?;
            pxor(asm, X0, X5)?;
        } else {
            // carry/borrow via an unsigned compare: flip the sign bit and compare.
            load_const(asm, X5, positions[1])?;
            if add {
                // carry = a > t (unsigned) -> saturate to all ones.
                copy(asm, X2, X4)?;
                pxor(asm, X2, X5)?;
                copy(asm, X3, X0)?;
                pxor(asm, X3, X5)?;
                pcmpgtd(asm, X2, X3)?;
                emit_qc_if_mask(asm, X2)?;
                por(asm, X0, X2)?;
            } else {
                // borrow = b > a (unsigned) -> zero.
                copy(asm, X2, X1)?;
                pxor(asm, X2, X5)?;
                copy(asm, X3, X4)?;
                pxor(asm, X3, X5)?;
                pcmpgtd(asm, X2, X3)?;
                emit_qc_if_mask(asm, X2)?;
                pandn(asm, X2, X0)?;
                copy(asm, X0, X2)?;
            }
        }
        return store_guest(asm, v_mem(vd), X0, q);
    }
    // 64-bit lanes.
    let constants = [sat_signed_constant(), sign64_constant()];
    let positions = const_block(asm, &constants)?;
    load_guest(asm, X0, v_mem(vn), q)?;
    load_guest(asm, X1, v_mem(vm), q)?;
    let base_enc: u8 = if sub { 0xFB } else { 0xD4 };
    if add && !signed {
        // UQADD: t = a + b; carry = a > t (unsigned).
        copy(asm, X2, X0)?;
        sse_rr(asm, P66, &[0x0F, base_enc], X0, X1)?;
        load_const(asm, X3, positions[1])?;
        pxor(asm, X2, X3)?;
        copy(asm, X4, X0)?;
        pxor(asm, X4, X3)?;
        pcmpgtq(asm, X2, X4)?;
        emit_qc_if_mask(asm, X2)?;
        por(asm, X0, X2)?;
        return store_guest(asm, v_mem(vd), X0, q);
    }
    if sub && !signed {
        // UQSUB: t = a - b; borrow = b > a (unsigned).
        copy(asm, X5, X0)?;
        sse_rr(asm, P66, &[0x0F, base_enc], X0, X1)?;
        load_const(asm, X3, positions[1])?;
        copy(asm, X2, X1)?;
        pxor(asm, X2, X3)?;
        copy(asm, X4, X5)?;
        pxor(asm, X4, X3)?;
        pcmpgtq(asm, X2, X4)?;
        emit_qc_if_mask(asm, X2)?;
        pandn(asm, X2, X0)?;
        copy(asm, X0, X2)?;
        return store_guest(asm, v_mem(vd), X0, q);
    }
    // Signed add/sub.
    copy(asm, X7, X0)?;
    copy(asm, X2, X0)?;
    sse_rr(asm, P66, &[0x0F, base_enc], X0, X1)?;
    pxor(asm, X2, X0)?;
    if sub {
        copy(asm, X3, X7)?;
        pxor(asm, X3, X1)?;
    } else {
        copy(asm, X3, X1)?;
        pxor(asm, X3, X0)?;
    }
    clear(asm, X4)?;
    copy(asm, X5, X4)?;
    pcmpgtq(asm, X5, X2)?;
    copy(asm, X6, X4)?;
    pcmpgtq(asm, X6, X3)?;
    pand(asm, X5, X6)?;
    emit_qc_if_mask(asm, X5)?;
    copy(asm, X6, X4)?;
    pcmpgtq(asm, X6, X7)?;
    load_const(asm, X2, positions[0])?;
    pxor(asm, X6, X2)?;
    // result = t ^ (ovf & (sat ^ t)).
    copy(asm, X3, X0)?;
    pxor(asm, X0, X6)?;
    pand(asm, X0, X5)?;
    pxor(asm, X0, X3)?;
    store_guest(asm, v_mem(vd), X0, q)
}

/// `ADD/SUB/AND/ORR/EOR/CMEQ/CMGT` and the other three-same families.
fn emit_three_same(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    size: u8,
    op: IntOp,
) -> Result<(), T1Error> {
    match op {
        IntOp::SAbd | IntOp::UAbd | IntOp::SAba | IntOp::UAba => {
            let unsigned = matches!(op, IntOp::UAbd | IntOp::UAba);
            let accumulate = matches!(op, IntOp::SAba | IntOp::UAba);
            emit_abd(asm, vd, vn, vm, q, size, unsigned, accumulate)
        }
        IntOp::ShAdd
        | IntOp::UhAdd
        | IntOp::ShSub
        | IntOp::UhSub
        | IntOp::SrhAdd
        | IntOp::UrhAdd => emit_halving(asm, vd, vn, vm, q, size, op),
        IntOp::SqAdd | IntOp::UqAdd | IntOp::SqSub | IntOp::UqSub if size >= 32 => {
            emit_saturating(asm, vd, vn, vm, q, size, op)
        }
        IntOp::SqAdd | IntOp::UqAdd | IntOp::SqSub | IntOp::UqSub => {
            emit_sat_direct(asm, vd, vn, vm, q, size, op)
        }
        IntOp::Mul if size == 8 => emit_mul8(asm, vd, vn, vm, q),
        _ => emit_direct_three(asm, vd, vn, vm, q, size, op),
    }
}

/// The byte permutation of a REV form.
fn rev_pattern(op: RevOp) -> [u8; 16] {
    let mut pattern = [0u8; 16];
    let (group, element) = match op {
        RevOp::Rev16 => (2usize, 1usize),
        RevOp::Rev32Bytes => (4, 1),
        RevOp::Rev32Halfwords => (4, 2),
        RevOp::Rev64Bytes => (8, 1),
        RevOp::Rev64Halfwords => (8, 2),
        RevOp::Rev64Words => (8, 4),
    };
    let per_group = group / element;
    for (index, slot) in pattern.iter_mut().enumerate() {
        let group_start = index / group * group;
        let within = index % group;
        let source = group_start + (per_group - 1 - within / element) * element + within % element;
        *slot = source as u8;
    }
    pattern
}

/// Whether the host has AES-NI (CPUID.1:ECX bit 25), asked once.
pub(crate) fn host_has_aes() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering};
    static KNOWN: AtomicU8 = AtomicU8::new(0);
    match KNOWN.load(Ordering::Relaxed) {
        0 => {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: CPUID leaf 1 exists on every x86-64 processor.
            let has = unsafe { core::arch::x86_64::__cpuid(1) }.ecx & (1 << 25) != 0;
            #[cfg(not(target_arch = "x86_64"))]
            let has = false;
            KNOWN.store(if has { 2 } else { 1 }, Ordering::Relaxed);
            has
        }
        known => known == 2,
    }
}

/// One Armv8 AES instruction on AES-NI.
///
/// The two instruction sets cut the round differently. `AESE` is
/// `SubBytes(ShiftRows(Vd ^ Vn))` and x86 `aesenclast s, k` is `SubBytes(ShiftRows(s)) ^ k`, so
/// `AESE` is the xor followed by `aesenclast` with a zero key; `AESD` is the same with
/// `aesdeclast`. `AESMC` is MixColumns alone: `aesdeclast` with a zero key undoes
/// ShiftRows and SubBytes, and `aesenc` with a zero key then applies ShiftRows, SubBytes and
/// MixColumns, which leaves MixColumns (ShiftRows permutes bytes and SubBytes maps each byte,
/// so the two commute). `AESIMC` is `aesimc`.
fn emit_aes(asm: &mut Emit<'_>, vd: Reg, vn: Reg, op: rox_a64::AesOp) -> Result<(), T1Error> {
    const AESIMC: &[u8] = &[0x0F, 0x38, 0xDB];
    const AESENC: &[u8] = &[0x0F, 0x38, 0xDC];
    const AESENCLAST: &[u8] = &[0x0F, 0x38, 0xDD];
    const AESDECLAST: &[u8] = &[0x0F, 0x38, 0xDF];
    match op {
        rox_a64::AesOp::Ese | rox_a64::AesOp::Dse => {
            load_guest(asm, X0, v_mem(vd), true)?;
            load_guest(asm, X1, v_mem(vn), true)?;
            pxor(asm, X0, X1)?;
            pxor(asm, X1, X1)?;
            let last = if op == rox_a64::AesOp::Ese {
                AESENCLAST
            } else {
                AESDECLAST
            };
            sse_rr(asm, P66, last, X0, X1)?;
        }
        rox_a64::AesOp::Mc => {
            load_guest(asm, X0, v_mem(vn), true)?;
            pxor(asm, X1, X1)?;
            sse_rr(asm, P66, AESDECLAST, X0, X1)?;
            sse_rr(asm, P66, AESENC, X0, X1)?;
        }
        rox_a64::AesOp::Imc => {
            load_guest(asm, X0, v_mem(vn), true)?;
            sse_rr(asm, P66, AESIMC, X0, X0)?;
        }
    }
    store_guest(asm, v_mem(vd), X0, true)
}

/// `REV16/REV32/REV64 Vd.T, Vn.T` as one `pshufb`.
fn emit_rev(asm: &mut Emit<'_>, vd: Reg, vn: Reg, q: bool, op: RevOp) -> Result<(), T1Error> {
    let positions = const_block(asm, &[rev_pattern(op)])?;
    load_const(asm, X1, positions[0])?;
    load_guest(asm, X0, v_mem(vn), q)?;
    sse_rr(asm, P66, &[0x0F, 0x38, 0x00], X0, X1)?;
    store_guest(asm, v_mem(vd), X0, q)
}

/// The two 16-byte constants a byte-element shift needs: the value mask and the sign fill.
fn byte_shift_masks(op: ShiftOp, amount: u8) -> ([u8; 16], [u8; 16]) {
    let n = u32::from(amount);
    // A byte shift is a word shift followed by a mask that drops the bits that leaked across
    // the byte boundary of the 16-bit lane.
    let (low, high) = match op {
        // Left: the low byte is exact in place; the high byte keeps only the bits it produced.
        ShiftOp::Shl => (0xFFu32, (0xFFu32 << n) & 0xFF),
        // Right: the high byte is exact in place; the low byte drops the bits the high byte
        // shifted into it.
        ShiftOp::Ushr | ShiftOp::Sshr => (0xFFu32 >> n, 0xFF),
    };
    let mask = low | (high << 8);
    // The arithmetic right shift also fills the vacated bits of each byte with its sign bit.
    let fill = ((0xFFu32 << (8 - n)) & 0xFF) * 0x0101;
    let mut mask_bytes = [0u8; 16];
    let mut fill_bytes = [0u8; 16];
    for index in 0..8 {
        mask_bytes[2 * index] = mask as u8;
        mask_bytes[2 * index + 1] = (mask >> 8) as u8;
        fill_bytes[2 * index] = fill as u8;
        fill_bytes[2 * index + 1] = (fill >> 8) as u8;
    }
    (mask_bytes, fill_bytes)
}

/// `SHL/SSHR/USHR` by an immediate amount.
fn emit_shift(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    q: bool,
    size: u8,
    op: ShiftOp,
    amount: u8,
) -> Result<(), T1Error> {
    // A zero shift is the architectural copy for the left shift and both right shifts.
    if amount == 0 {
        load_guest(asm, X0, v_mem(vn), q)?;
        return store_guest(asm, v_mem(vd), X0, q);
    }
    // 16/32/64-bit lanes with a native host shift: one VEX three-operand shift from the cached
    // source into the cached destination (plus one `vmovq` that clears the upper half for
    // Q = 0) instead of a copy into a scratch, the shift and a copy back.
    let group = match op {
        ShiftOp::Shl => 6,
        ShiftOp::Ushr => 2,
        ShiftOp::Sshr => 4,
    };
    let opcode = match size {
        16 => Some(0x71),
        32 => Some(0x72),
        64 if op != ShiftOp::Sshr => Some(0x73),
        _ => None,
    };
    if let Some(opcode) = opcode {
        let src = src_xmm(asm, X0, vn)?;
        let dst = dst_xmm(asm, X2, vd)?;
        if q {
            vex_shift(asm, opcode, group, dst, src, amount)?;
        } else {
            vmovq_zero(asm, X3, src)?;
            vex_shift(asm, opcode, group, dst, X3, amount)?;
        }
        return finish_xmm(asm, vd, dst);
    }
    match (size, op) {
        (8, ShiftOp::Shl) | (8, ShiftOp::Ushr) | (8, ShiftOp::Sshr) => {
            let (mask, fill) = byte_shift_masks(op, amount);
            let mut constants = Vec::new();
            constants.push(mask);
            if op == ShiftOp::Sshr {
                constants.push(fill);
            }
            let positions = const_block(asm, &constants)?;
            load_guest(asm, X0, v_mem(vn), q)?;
            // `psllw`/`psrlw` move whole 16-bit lanes, then the masks remove the bits that
            // crossed the byte boundary.
            match op {
                ShiftOp::Shl => sse_group_imm(asm, 0x71, 6, X0, amount)?,
                _ => sse_group_imm(asm, 0x71, 2, X0, amount)?,
            }
            load_const(asm, X1, positions[0])?;
            sse_rr(asm, P66, &[0x0F, 0xDB], X0, X1)?;
            if op == ShiftOp::Sshr {
                // The sign bits of the source bytes, shifted down into each byte's high bits.
                load_guest(asm, X2, v_mem(vn), q)?;
                clear(asm, X3)?;
                sse_rr(asm, P66, &[0x0F, 0x64], X3, X2)?;
                sse_group_imm(asm, 0x71, 6, X3, 8 - amount)?;
                load_const(asm, X1, positions[1])?;
                sse_rr(asm, P66, &[0x0F, 0xDB], X3, X1)?;
                sse_rr(asm, P66, &[0x0F, 0xEB], X0, X3)?;
            }
            store_guest(asm, v_mem(vd), X0, q)
        }
        (64, ShiftOp::Sshr) => {
            // There is no `psraq`: shift logically and OR in the sign bits, which `psrad` plus a
            // shuffle replicate per 64-bit lane.
            load_guest(asm, X0, v_mem(vn), q)?;
            copy(asm, X1, X0)?;
            sse_group_imm(asm, 0x72, 4, X1, 31)?;
            sse_rr_imm(asm, P66, &[0x0F, 0x70], X1, X1, 0xF5)?;
            sse_group_imm(asm, 0x73, 2, X0, amount)?;
            sse_group_imm(asm, 0x73, 6, X1, 64 - amount)?;
            sse_rr(asm, P66, &[0x0F, 0xEB], X0, X1)?;
            store_guest(asm, v_mem(vd), X0, q)
        }
        _ => unreachable!("the plan only selects 8/16/32/64-bit elements"),
    }
}

/// `ABS`/`NEG`.
fn emit_unary(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    q: bool,
    size: u8,
    op: UnOp,
) -> Result<(), T1Error> {
    match (op, size) {
        (UnOp::Abs, 8) => {
            load_guest(asm, X0, v_mem(vn), q)?;
            sse_rr(asm, P66, &[0x0F, 0x38, 0x1C], X0, X0)?;
        }
        (UnOp::Abs, 16) => {
            load_guest(asm, X0, v_mem(vn), q)?;
            sse_rr(asm, P66, &[0x0F, 0x38, 0x1D], X0, X0)?;
        }
        (UnOp::Abs, 32) => {
            load_guest(asm, X0, v_mem(vn), q)?;
            sse_rr(asm, P66, &[0x0F, 0x38, 0x1E], X0, X0)?;
        }
        (UnOp::Abs, 64) => {
            load_guest(asm, X0, v_mem(vn), q)?;
            copy(asm, X1, X0)?;
            sse_group_imm(asm, 0x72, 4, X1, 31)?;
            sse_rr_imm(asm, P66, &[0x0F, 0x70], X1, X1, 0xF5)?;
            sse_rr(asm, P66, &[0x0F, 0xEF], X0, X1)?;
            sse_rr(asm, P66, &[0x0F, 0xFB], X0, X1)?;
        }
        (UnOp::Neg, 8) => {
            clear(asm, X0)?;
            sse_mem(asm, P66, &[0x0F, 0xF8], X0, v_mem(vn))?;
        }
        (UnOp::Neg, 16) => {
            clear(asm, X0)?;
            sse_mem(asm, P66, &[0x0F, 0xF9], X0, v_mem(vn))?;
        }
        (UnOp::Neg, 32) => {
            clear(asm, X0)?;
            sse_mem(asm, P66, &[0x0F, 0xFA], X0, v_mem(vn))?;
        }
        (UnOp::Neg, 64) => {
            clear(asm, X0)?;
            sse_mem(asm, P66, &[0x0F, 0xFB], X0, v_mem(vn))?;
        }
        _ => unreachable!("the plan only selects 8/16/32/64-bit elements"),
    }
    store_guest(asm, v_mem(vd), X0, q)
}

/// The byte pattern that broadcasts lane `index` of a 16/32-bit vector.
fn element_pattern(size: u8, index: u8) -> [u8; 16] {
    let width = usize::from(size / 8);
    let base = width * usize::from(index);
    let mut bytes = [0u8; 16];
    for (slot, byte) in bytes.iter_mut().enumerate() {
        *byte = (base + slot % width) as u8;
    }
    bytes
}

/// `MUL/MLA/MLS Vd.T, Vn.T, Vm.Ts[index]`.
///
/// The scalar lane is broadcast with one `pshufb`, then the 16-bit or 32-bit lane multiply
/// runs over the whole vector. The low half of a signed and an unsigned product is the same
/// bit pattern, so MLA/MLS are plain wrapping lane adds/subtracts of that product.
#[allow(clippy::too_many_arguments)]
fn emit_by_element(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    size: u8,
    index: u8,
    op: ElemOp,
) -> Result<(), T1Error> {
    let positions = const_block(asm, &[element_pattern(size, index)])?;
    // Vm is indexed across the full 128 bits even for Q = 0.
    load_v128(asm, X1, v_mem(vm))?;
    load_const(asm, X2, positions[0])?;
    pshufb(asm, X1, X2)?;
    load_guest(asm, X0, v_mem(vn), q)?;
    let (mul_opcode, add_opcode, sub_opcode) = if size == 16 {
        (0xD5u8, 0xFD, 0xF9) // pmullw / paddw / psubw
    } else {
        (0x40, 0xFE, 0xFA) // pmulld / paddd / psubd, 0F 38 escape
    };
    if size == 16 {
        sse_rr(asm, P66, &[0x0F, mul_opcode], X0, X1)?;
    } else {
        sse_rr(asm, P66, &[0x0F, 0x38, mul_opcode], X0, X1)?;
    }
    match op {
        ElemOp::Mul => {}
        ElemOp::Mla => {
            load_guest(asm, X3, v_mem(vd), q)?;
            sse_rr(asm, P66, &[0x0F, add_opcode], X0, X3)?;
        }
        ElemOp::Mls => {
            // MLS is Vd - Vn * Vm, not product - Vd: keep the product as the subtrahend.
            load_guest(asm, X3, v_mem(vd), q)?;
            sse_rr(asm, P66, &[0x0F, sub_opcode], X3, X0)?;
            copy(asm, X0, X3)?;
        }
    }
    store_guest(asm, v_mem(vd), X0, q)
}

/// `ADDV/SMAXV/UMAXV/SMINV/UMINV Bd, Vn.T`.
fn emit_across(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    q: bool,
    size: u8,
    op: AcrossOp,
) -> Result<(), T1Error> {
    if op == AcrossOp::AddV {
        emit_addv(asm, vd, vn, q, size)
    } else {
        emit_across_minmax(asm, vd, vn, q, size, op)
    }
}

/// `ADDV Bd, Vn.T`.
fn emit_addv(asm: &mut Emit<'_>, vd: Reg, vn: Reg, q: bool, size: u8) -> Result<(), T1Error> {
    match size {
        8 => {
            let mut mask = [0u8; 16];
            mask[0] = 0xFF;
            let positions = const_block(asm, &[mask])?;
            load_guest(asm, X0, v_mem(vn), q)?;
            clear(asm, X1)?;
            // Sum the absolute differences against zero: the low 16 bits of each 64-bit lane
            // hold the sum of its eight bytes.
            sse_rr(asm, P66, &[0x0F, 0xF6], X0, X1)?;
            copy(asm, X1, X0)?;
            pshufd(asm, X1, X1, 0x4E)?;
            sse_rr(asm, P66, &[0x0F, 0xFE], X0, X1)?;
            load_const(asm, X2, positions[0])?;
            pand(asm, X0, X2)?;
        }
        16 => {
            let positions = const_block(asm, &[broadcast16(1)])?;
            let mut mask = [0u8; 16];
            mask[..2].copy_from_slice(&0xFFFFu16.to_le_bytes());
            let masks = const_block(asm, &[mask])?;
            load_guest(asm, X0, v_mem(vn), q)?;
            load_const(asm, X1, positions[0])?;
            // pmaddwd multiplies each word by one and adds adjacent pairs.
            sse_rr(asm, P66, &[0x0F, 0xF5], X0, X1)?;
            sse_rr(asm, P66, &[0x0F, 0x38, 0x02], X0, X0)?;
            sse_rr(asm, P66, &[0x0F, 0x38, 0x02], X0, X0)?;
            load_const(asm, X1, masks[0])?;
            pand(asm, X0, X1)?;
        }
        32 => {
            let mut mask = [0u8; 16];
            mask[..4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            let positions = const_block(asm, &[mask])?;
            load_guest(asm, X0, v_mem(vn), q)?;
            sse_rr(asm, P66, &[0x0F, 0x38, 0x02], X0, X0)?;
            sse_rr(asm, P66, &[0x0F, 0x38, 0x02], X0, X0)?;
            load_const(asm, X1, positions[0])?;
            pand(asm, X0, X1)?;
        }
        _ => unreachable!("the plan only selects 8/16/32-bit across lanes"),
    }
    store_guest(asm, v_mem(vd), X0, q)
}

/// `SMAXV/UMAXV/SMINV/UMINV Bd, Vn.T`.
fn emit_across_minmax(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    q: bool,
    size: u8,
    op: AcrossOp,
) -> Result<(), T1Error> {
    let max = matches!(op, AcrossOp::SMaxV | AcrossOp::UMaxV);
    let signed = matches!(op, AcrossOp::SMaxV | AcrossOp::SMinV);
    let (prefix, encoding) = minmax_enc(size, max, signed);
    let mask = match size {
        8 => {
            let mut mask = [0u8; 16];
            mask[0] = 0xFF;
            mask
        }
        16 => {
            let mut mask = [0u8; 16];
            mask[..2].copy_from_slice(&0xFFFFu16.to_le_bytes());
            mask
        }
        _ => {
            let mut mask = [0u8; 16];
            mask[..4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            mask
        }
    };
    let mut constants = [mask; 2];
    if size == 8 {
        let mut swap = [0u8; 16];
        for (slot, byte) in swap.iter_mut().enumerate() {
            *byte = (slot ^ 1) as u8;
        }
        constants[1] = swap;
    }
    let positions = const_block(asm, &constants)?;
    load_guest(asm, X0, v_mem(vn), q)?;
    if !q {
        // The reduction reads both 64-bit halves, so duplicate the live half.
        sse_rr(asm, P66, &[0x0F, 0x6C], X0, X0)?;
    }
    copy(asm, X1, X0)?;
    pshufd(asm, X1, X1, 0x4E)?;
    sse_rr(asm, prefix, encoding, X0, X1)?;
    copy(asm, X1, X0)?;
    pshufd(asm, X1, X1, 0xB1)?;
    sse_rr(asm, prefix, encoding, X0, X1)?;
    if size != 32 {
        copy(asm, X1, X0)?;
        pshuflw(asm, X1, X1, 0xB1)?;
        sse_rr(asm, prefix, encoding, X0, X1)?;
    }
    if size == 8 {
        copy(asm, X1, X0)?;
        load_const(asm, X2, positions[1])?;
        pshufb(asm, X1, X2)?;
        sse_rr(asm, prefix, encoding, X0, X1)?;
    }
    load_const(asm, X1, positions[0])?;
    pand(asm, X0, X1)?;
    store_guest(asm, v_mem(vd), X0, q)
}

/// `LD1R {Vt.T}, [Xn]`: load one element from guest memory and replicate it.
fn emit_ld1r(asm: &mut Emit<'_>, rt: Reg, q: bool, size: u8, base: HReg) -> Result<(), T1Error> {
    let mem = Mem::base(base);
    asm.guest_access()?;
    match size {
        8 => asm.movzx_rm(HReg::EAX, &mem, Size::B8)?,
        16 => asm.movzx_rm(HReg::EAX, &mem, Size::W16)?,
        32 => asm.mov_rm(HReg::EAX, &mem)?,
        64 => asm.mov_rm(HReg::RAX, &mem)?,
        _ => unreachable!("the plan only selects 8/16/32/64-bit elements"),
    }
    // Spread a byte or halfword over the low doubleword, then splat with one pshufd.
    match size {
        8 => asm.imul_rri(HReg::EAX, HReg::EAX, 0x0101_0101)?,
        16 => asm.imul_rri(HReg::EAX, HReg::EAX, 0x0001_0001)?,
        _ => {}
    }
    let splat = if size == 64 {
        movq_xmm_gpr(asm, X0, HReg::RAX)?;
        0x44
    } else {
        movd_xmm_gpr(asm, X0, HReg::EAX)?;
        0x00
    };
    if q && let Some(vreg) = asm.cacheable_vreg(v_mem(rt)) {
        let host = asm.vdst(vreg)?;
        return pshufd(asm, host, X0, splat);
    }
    pshufd(asm, X0, X0, splat)?;
    store_guest(asm, v_mem(rt), X0, q)
}

/// `SSHL/USHL Vd.T, Vn.T, Vm.T` at 8/16-bit elements.
///
/// The host variable shifts take one count for the whole vector, so the template checks that
/// every live lane holds the same shift byte (only the low byte of each element is
/// architectural) and branches to the helper call otherwise. A positive count shifts left;
/// a negative one shifts right, and the two's-complement magnitude beyond the element width
/// maps to the architecture's zero / sign-fill result for free.
#[allow(clippy::too_many_arguments)]
fn emit_shift_register(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    size: u8,
    signed: bool,
    slow: Label,
) -> Result<(), T1Error> {
    load_guest(asm, X1, v_mem(vm), q)?;
    // Broadcast the low byte of Vm and compare it with every lane byte.
    movd_gpr_xmm(asm, HReg::EAX, X1)?;
    asm.imul_rri(HReg::EAX, HReg::EAX, 0x0101_0101)?;
    movd_xmm_gpr(asm, X2, HReg::EAX)?;
    pshufd(asm, X2, X2, 0)?;
    pcmpeqb(asm, X2, X1)?;
    pmovmskb(asm, HReg::EAX, X2)?;
    let valid: i64 = match (size, q) {
        (8, true) => 0xFFFF,
        (8, false) => 0x00FF,
        (16, true) => 0x5555,
        _ => 0x0055,
    };
    asm.and_ri(HReg::EAX, valid)?;
    asm.alu_ri(AluOp::Cmp, HReg::EAX, valid)?;
    asm.jcc(X86Cond::Ne, slow)?;
    // The signed shift count lives in cl for the scalar mask arithmetic.
    movd_gpr_xmm(asm, HReg::ECX, X1)?;
    asm.movsx_rr(HReg::ECX, HReg::CL)?;
    load_guest(asm, X0, v_mem(vn), q)?;
    if size == 16 {
        let negative = asm.label();
        let done = asm.label();
        asm.test_rr(HReg::ECX, HReg::ECX)?;
        asm.jcc(X86Cond::S, negative)?;
        movd_xmm_gpr(asm, X3, HReg::ECX)?;
        shift_by(asm, 0xF1, X0, X3)?; // psllw
        asm.jmp(done)?;
        asm.bind(negative)?;
        asm.imul_rri(HReg::ECX, HReg::ECX, -1)?;
        movd_xmm_gpr(asm, X3, HReg::ECX)?;
        shift_by(asm, if signed { 0xE1 } else { 0xD1 }, X0, X3)?;
        asm.bind(done)?;
    } else {
        let unchanged = asm.label();
        let zero = asm.label();
        let negative = asm.label();
        let wide_negative = asm.label();
        let left = asm.label();
        let right = asm.label();
        let done = asm.label();
        asm.alu_ri(AluOp::Cmp, HReg::ECX, 0)?;
        asm.jcc(X86Cond::E, unchanged)?;
        asm.jcc(X86Cond::S, negative)?;
        asm.alu_ri(AluOp::Cmp, HReg::ECX, 8)?;
        asm.jcc(X86Cond::Ge, zero)?;
        asm.jmp(left)?;
        asm.bind(negative)?;
        asm.imul_rri(HReg::ECX, HReg::ECX, -1)?;
        asm.alu_ri(AluOp::Cmp, HReg::ECX, 8)?;
        asm.jcc(X86Cond::Ge, wide_negative)?;
        asm.jmp(right)?;
        asm.bind(wide_negative)?;
        if signed {
            // A shift by the full width or more leaves only the source sign bit.
            clear(asm, X2)?;
            pcmpgtb(asm, X2, X0)?;
            copy(asm, X0, X2)?;
        } else {
            clear(asm, X0)?;
        }
        asm.jmp(done)?;
        asm.bind(zero)?;
        clear(asm, X0)?;
        asm.jmp(done)?;
        asm.bind(unchanged)?;
        asm.jmp(done)?;
        asm.bind(left)?;
        // mask = 0xFF | (((0xFF << s) & 0xFF) << 8).
        asm.mov_ri(HReg::EAX, 0xFF)?;
        asm.mov_rr(HReg::EDX, HReg::EAX)?;
        asm.shl_r(HReg::EDX, ShiftCount::Cl)?;
        asm.and_ri(HReg::EDX, 0xFF)?;
        asm.shl_r(HReg::EDX, ShiftCount::Imm(8))?;
        asm.alu_rr(AluOp::Or, HReg::EAX, HReg::EDX)?;
        movd_xmm_gpr(asm, X2, HReg::EAX)?;
        pshufd(asm, X2, X2, 0)?;
        movd_xmm_gpr(asm, X3, HReg::ECX)?;
        shift_by(asm, 0xF1, X0, X3)?; // psllw
        pand(asm, X0, X2)?;
        asm.jmp(done)?;
        asm.bind(right)?;
        if signed {
            copy(asm, X4, X0)?;
            clear(asm, X5)?;
            pcmpgtb(asm, X5, X4)?;
        }
        movd_xmm_gpr(asm, X3, HReg::ECX)?;
        shift_by(asm, if signed { 0xE1 } else { 0xD1 }, X0, X3)?;
        // mask = (0xFF >> m) | 0xFF00.
        asm.mov_ri(HReg::EAX, 0xFF)?;
        asm.shr_r(HReg::EAX, ShiftCount::Cl)?;
        asm.alu_ri(AluOp::Or, HReg::EAX, 0xFF00)?;
        movd_xmm_gpr(asm, X2, HReg::EAX)?;
        pshufd(asm, X2, X2, 0)?;
        pand(asm, X0, X2)?;
        if signed {
            // fill = ((0xFF << (8 - m)) & 0xFF) * 0x0101; sign mask shifted by 8 - m.
            asm.mov_ri(HReg::EDX, 8)?;
            asm.alu_rr(AluOp::Sub, HReg::EDX, HReg::ECX)?;
            asm.mov_ri(HReg::EAX, 0xFF)?;
            asm.mov_rr(HReg::ECX, HReg::EDX)?;
            asm.shl_r(HReg::EAX, ShiftCount::Cl)?;
            asm.and_ri(HReg::EAX, 0xFF)?;
            asm.imul_rri(HReg::EAX, HReg::EAX, 0x0101)?;
            movd_xmm_gpr(asm, X2, HReg::EAX)?;
            pshufd(asm, X2, X2, 0)?;
            movd_xmm_gpr(asm, X3, HReg::EDX)?;
            shift_by(asm, 0xF1, X5, X3)?; // psllw
            pand(asm, X5, X2)?;
            por(asm, X0, X5)?;
        }
        asm.bind(done)?;
    }
    store_guest(asm, v_mem(vd), X0, q)
}

// ------------------------------------------------------------ floating point

/// The x86 encoding of one arithmetic floating-point three-same operation.
fn fp_arith_enc(double: bool, op: FpOp) -> Option<(&'static [u8], &'static [u8])> {
    let prefix = if double { P66 } else { P0 };
    Some(match op {
        FpOp::Add => (prefix, &[0x0F, 0x58]),
        FpOp::Sub => (prefix, &[0x0F, 0x5C]),
        FpOp::Mul => (prefix, &[0x0F, 0x59]),
        FpOp::Div => (prefix, &[0x0F, 0x5E]),
        FpOp::Sqrt => (prefix, &[0x0F, 0x51]),
        _ => return None,
    })
}

/// `FADD/FSUB/FMUL/FDIV/FMLA/FMLS` with the exactness guard.
///
/// The emitted layout is:
///
/// ```text
///   cmp dword [rdi + FPCR], 0 ; jne slow
///   jmp constants
///   <min_normal, absolute mask, (sign mask)>
/// constants:
///   load Vn, Vm (and Vd for FMLA/FMLS)
///   <operand classification> ; jne slow        ; NaN or infinity -> interpreter
///   sub rsp, 8 ; stmxcsr [rsp] ; and [rsp], ~0x3f ; ldmxcsr [rsp]   ; clear the sticky flags
///   <the operation>
///   stmxcsr [rsp] ; mov eax, [rsp] ; add rsp, 8
///   <MXCSR control check> ; jne slow
///   and eax, 0x3f ; test eax, 1 ; jnz slow     ; invalid -> interpreter (NaN payloads)
///   <underflow-boundary check> ; jne slow
///   or [rdi + FPSR], mapped flags
///   store Vd
/// ```
///
/// Every branch to `slow` happens with `rsp` restored, so the fallback is an ordinary helper
/// call with the guest state untouched.
#[allow(clippy::too_many_arguments)]
fn emit_fp(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    double: bool,
    op: FpOp,
    slow: Label,
    scalar: bool,
    elem: Option<u8>,
) -> Result<(), T1Error> {
    debug_assert!(
        !scalar
            || matches!(
                op,
                FpOp::Add | FpOp::Sub | FpOp::Mul | FpOp::Div | FpOp::Sqrt
            )
    );
    // 1. The default FP environment only: any FPCR bit changes rounding, flush-to-zero, the
    //    default NaN or the half-precision mode, none of which the host operation implements.
    //    Skipped when an earlier template in the block proved it (and IXC) already; the first
    //    one establishes that fact for the rest of the block (see [Emit::with_fp_bail]).
    let env = asm.fp_env_mode();
    if let FpEnv::Establish(_) = env {
        asm.vc.fp_env = true;
    }
    if !matches!(env, FpEnv::Known) {
        asm.alu_mi(AluOp::Cmp, &Mem::base(STATE).disp(FPCR_OFF), 0, Size::D32)?;
        asm.jcc(X86Cond::Ne, slow)?;
    }
    if let FpEnv::Establish(bail) = env {
        // The helper path re-checks after the call (see [VCache::reload_all]).
        asm.vc.fp_recheck = Some(bail);
        asm.fp_bail_used = true;
    }

    // 2. Operands, and the lane constants built in registers (no memory constant, no jump):
    //    X7 = the absolute-value mask, X6 = the smallest normal.
    let fused = matches!(op, FpOp::Mla | FpOp::Mls);
    // A scalar operation reads lane 0 only: take the whole register (a plain register copy
    // from the vector cache, off the dependency chain) and clear the other lanes only on the
    // flag-exact path, which classifies every lane.
    let arithmetic = matches!(
        op,
        FpOp::Add | FpOp::Sub | FpOp::Mul | FpOp::Div | FpOp::Sqrt
    );
    // The scalar arithmetic fast path reads cached operands in place; the flag-exact path
    // then loads its own copies (the cache registers are unchanged until the publish).
    // A full-width vector operation does the same: the VEX three-operand form computes into a
    // scratch register straight from the cached operands.
    let in_place = arithmetic && elem.is_none() && (scalar || q);
    let (src_n, src_m) = if in_place {
        let src_n = match asm.resident(v_mem(vn)) {
            Some(host) => host,
            None => {
                load_v128(asm, X0, v_mem(vn))?;
                X0
            }
        };
        // A second source that is not resident is read from `CpuState::v` by the operation
        // itself (lane 0 for a scalar form, the whole register for a vector).
        let src_m = match asm.resident(v_mem(vm)) {
            Some(host) => Some(host),
            None if vm == vn => Some(src_n),
            None => None,
        };
        (src_n, src_m)
    } else {
        (X0, Some(X1))
    };
    if in_place {
        // Loaded above or read in place.
    } else if scalar {
        load_v128(asm, X0, v_mem(vn))?;
    } else {
        load_guest(asm, X0, v_mem(vn), q)?;
    }
    match elem {
        _ if in_place => {}
        // The element may sit in the upper half even for a 64-bit vector.
        Some(index) => {
            load_v128(asm, X1, v_mem(vm))?;
            let imm = if double {
                if index == 0 { 0x44 } else { 0xEE }
            } else {
                index * 0x55
            };
            pshufd(asm, X1, X1, imm)?;
            if !q {
                sse_rr(asm, &[0xF3], &[0x0F, 0x7E], X1, X1)?;
            }
        }
        None if scalar => load_v128(asm, X1, v_mem(vm))?,
        None => load_guest(asm, X1, v_mem(vm), q)?,
    }
    if fused {
        load_guest(asm, X2, v_mem(vd), q)?;
    }
    // The scalar arithmetic fast path checks its result in a general register and the vector
    // add/subtract builds its own exponent mask, so neither needs the lane constants;
    // everything else builds them now.
    // The arithmetic fast paths check their result in a general register (scalar) or
    // against the lane constants in memory (vector); everything else builds them now.
    if !arithmetic {
        fp_lane_constants(asm, double)?;
    }
    let packed = if double { P66 } else { P0 };

    // 3. The common case without touching MXCSR (`ldmxcsr` is slow): once the guest FPSR
    //    already holds IXC, an operation whose every live result lane is a normal number
    //    strictly above the smallest normal (or an exact zero from an add/subtract) raised
    //    nothing but IXC, which is already recorded. That also proves the operands were not
    //    NaN or infinite (they would have produced a NaN, an infinity or, for a division by
    //    infinity, a zero). Anything else takes the flag-exact path, out of line below.
    let flags_path = asm.label();
    let publish = asm.label();
    let end = asm.label();
    // [crate::T1Config::fp_trap]: the flag-exact path below runs with the exceptions masked
    // (it reads the host flags instead) and re-arms the traps on every way out.
    let trap = asm.vc.fp_trap;
    let slow_rearm = asm.label();
    let slow_masked = if trap || asm.vc.low { slow_rearm } else { slow };
    // The register the fast path computes into: `X2`, published afterwards, or the
    // destination's cache register itself (`direct`).
    let mut out = X2;
    let mut direct = false;
    if arithmetic {
        // The opt-in shortcuts (never set by default): without FPSR tracking the operation
        // needs no IXC precondition and no result range check.
        let no_flags = asm.vc.fp_no_flags;
        let host_nan = asm.vc.fp_host_nan;
        if trap && !scalar && !q && op == FpOp::Div {
            // The inactive lanes of a 64-bit vector are zero in both operands, and `0 / 0`
            // would trap: make the divisor's a quiet NaN (which raises nothing).
            pcmpeqb(asm, X3, X3)?;
            sse_group_imm(asm, 0x73, 7, X3, 8)?; // pslldq 8
            sse_rr(asm, P66, &[0x0F, 0xEB], X1, X3)?; // por
        }
        if !matches!(env, FpEnv::Known) && !no_flags {
            asm.test_mi(&Mem::base(STATE).disp(FPSR_OFF), FPSR_IXC, Size::D32)?;
            asm.jcc(X86Cond::E, flags_path)?;
        }
        let (_, encoding) = fp_arith_enc(double, op).expect("the arithmetic forms have encodings");
        // `v<op> xmm2, n, m`: the scalar forms compute lane 0 only (the other lanes are
        // copies of `n`, discarded by the publish), so they cannot raise a host exception of
        // their own. A packed square root has no first source.
        let form = rox_asm::VexOp {
            pp: match (scalar, double) {
                (true, true) => 3,
                (true, false) => 2,
                (false, true) => 1,
                (false, false) => 0,
            },
            map: 1,
            w: false,
            l: false,
            opcode: encoding[1],
        };
        let first = if op == FpOp::Sqrt && !scalar {
            0
        } else {
            src_n
        };
        // A scalar result copies its upper bits from the first source: when those are known
        // zero the result needs no zero-extending move, and a full vector never does.
        let extended = if scalar {
            asm.vc.zero_extended(src_n, double)
        } else {
            q
        };
        // Under fp_trap nothing is checked after the operation (a trap leaves the
        // destination untouched), so it can compute straight into the destination's cache
        // register. A multiply or divide still has its boundary check behind it, whose trap
        // re-reads the operands: not when the destination is one of them.
        let aliased = matches!(op, FpOp::Mul | FpOp::Div) && (vd == vn || vd == vm);
        direct = trap && in_place && extended && !aliased && asm.resident(v_mem(vd)).is_some();
        if direct {
            out = asm.vdst(vd)?;
        }
        let plain_copy = !direct && in_place && extended && asm.resident(v_mem(vd)).is_some();
        if trap {
            // The operation is the trap site: an unmasked exception leaves every register
            // untouched and the thread resumes on the flag-exact path.
            let site = asm.label();
            asm.bind(site)?;
            asm.fp_sites.push((site, flags_path));
        }
        match src_m {
            Some(host) => asm.vex(form, out, first, rox_asm::VexRm::Reg(host), None)?,
            None => {
                let operand = Mem::base(STATE).disp(v_mem(vm));
                asm.vex(form, out, first, rox_asm::VexRm::Mem(&operand), None)?;
            }
        }
        let lanes = match (scalar, double, q) {
            (true, _, _) => 1,
            (false, true, _) => 2,
            (false, false, false) => 2,
            (false, false, true) => 4,
        };
        if trap {
            // No trap: the operation raised at most IXC (already recorded) and its result,
            // a propagated quiet NaN included, is the architecture's. The one case the host
            // cannot see is a multiply or divide whose result was tiny before rounding and
            // rounded up to the smallest normal (the host detects tininess after rounding):
            // a second, discarded multiply traps for a result of that magnitude, which then
            // takes the flag-exact path like any other trap.
            if matches!(op, FpOp::Mul | FpOp::Div) {
                // `r * c` with `c` just below one ([FP_TINY_OFF]) underflows, and so traps
                // (an unmasked underflow traps on an exact tiny result too), exactly when the
                // magnitude of `r` is the smallest normal for binary32 and when it is below
                // 256 times that for binary64. Zero, infinite and NaN results raise nothing.
                let site = asm.label();
                asm.bind(site)?;
                asm.fp_sites.push((site, flags_path));
                let check = rox_asm::VexOp {
                    opcode: 0x59,
                    ..form
                };
                let tiny = Mem::base(STATE).disp(FP_TINY_OFF);
                asm.vex(check, X3, out, rox_asm::VexRm::Mem(&tiny), None)?;
            }
        } else if no_flags {
            if host_nan {
                // Nothing to prove: the host result is published as it is.
            } else if scalar {
                // Only a NaN result can differ from the architecture's (its payload choice
                // and the default NaN's sign): `ucomis r, r` is unordered exactly then.
                sse_rr(asm, packed, &[0x0F, 0x2E], X2, X2)?;
                asm.jcc(X86Cond::P, flags_path)?;
            } else {
                copy(asm, X3, X2)?;
                sse_rr_imm(asm, packed, &[0x0F, 0xC2], X3, X3, 3)?;
                sse_rr(asm, packed, &[0x0F, 0x50], 1, X3)?;
                asm.test_ri(HReg::ECX, (1i64 << lanes) - 1)?;
                asm.jcc(X86Cond::Ne, flags_path)?;
            }
        } else if scalar && matches!(op, FpOp::Add | FpOp::Sub | FpOp::Sqrt) {
            // An add, subtract or square root of finite operands under the default environment
            // can raise nothing but IXC unless its result is an infinity or a NaN (overflow,
            // invalid, or a special operand): a result below the smallest normal is exact
            // (Hauser: the sum of two floats that is subnormal is representable; a square root
            // is never that small), and the architecture raises UF only for an inexact tiny
            // result. So only the all-ones exponent leaves: `(exponent + 1) & max == 0`.
            if double {
                asm.raw(&[0x66, 0x48, 0x0F, 0x7E, 0xD0])?; // movq rax, xmm2
                asm.shr_r(HReg::RAX, ShiftCount::Imm(52))?; // sign:exponent
                asm.raw(&[0xFF, 0xC0])?; // inc eax
                asm.test_ri(HReg::EAX, 0x7FF)?;
            } else {
                movd_gpr_xmm(asm, HReg::EAX, X2)?;
                asm.shr_r(HReg::EAX, ShiftCount::Imm(23))?;
                asm.raw(&[0xFF, 0xC0])?; // inc eax
                asm.test_ri(HReg::EAX, 0xFF)?;
            }
            asm.jcc(X86Cond::E, flags_path)?;
        } else if scalar {
            // The biased exponent of r in a general register: good when it is in [2, max - 1]
            // (finite, and at least twice the smallest normal, which conservatively keeps the
            // tininess-before-rounding boundary on the flag-exact path). A multiply or divide
            // can underflow to zero, so a zero result leaves too.
            if double {
                asm.raw(&[0x66, 0x48, 0x0F, 0x7E, 0xD0])?; // movq rax, xmm2
                asm.alu_rr(AluOp::Add, HReg::RAX, HReg::RAX)?; // drop the sign
                asm.shr_r(HReg::RAX, ShiftCount::Imm(53))?;
                asm.alu_ri(AluOp::Sub, HReg::EAX, 2)?;
                asm.alu_ri(AluOp::Cmp, HReg::EAX, 0x7FC)?;
            } else {
                movd_gpr_xmm(asm, HReg::EAX, X2)?;
                asm.alu_rr(AluOp::Add, HReg::EAX, HReg::EAX)?;
                asm.shr_r(HReg::EAX, ShiftCount::Imm(24))?;
                asm.alu_ri(AluOp::Sub, HReg::EAX, 2)?;
                asm.alu_ri(AluOp::Cmp, HReg::EAX, 0xFC)?;
            }
            asm.jcc(X86Cond::A, flags_path)?;
        } else {
            // Vector lanes against the constants in memory (see [FpConsts]). An add, subtract
            // or square root leaves only for an infinite or NaN lane (as the scalar forms
            // above); a multiply or divide also for a lane below twice the smallest normal,
            // zero included (an underflow to zero is not told apart from an exact zero).
            let row =
                |index: i32| Mem::base(HReg::RAX).disp(if double { 64 } else { 0 } + 16 * index);
            // The frame pointer lives in the state (`rsi` is a guest home): load it, then
            // the constants' address from the frame.
            asm.mov_rm(
                HReg::RAX,
                &Mem::base(HReg::RDI).disp(crate::call::FRAME_PTR_OFF),
            )?;
            asm.mov_rm(
                HReg::RAX,
                &Mem::base(HReg::RAX).disp(crate::call::FP_CONSTS_OFF),
            )?;
            let greater: &[u8] = if double {
                &[0x0F, 0x38, 0x37]
            } else {
                &[0x0F, 0x66]
            };
            asm.vex(
                vex_op(&[0x0F, 0xDB]),
                X3,
                X2,
                rox_asm::VexRm::Mem(&row(0)),
                None,
            )?;
            if matches!(op, FpOp::Add | FpOp::Sub | FpOp::Sqrt) {
                asm.vex(vex_op(greater), X3, X3, rox_asm::VexRm::Mem(&row(1)), None)?;
            } else {
                let subtract: &[u8] = if double { &[0x0F, 0xFB] } else { &[0x0F, 0xFA] };
                asm.vex(vex_op(subtract), X3, X3, rox_asm::VexRm::Mem(&row(2)), None)?;
                asm.vex(vex_op(greater), X3, X3, rox_asm::VexRm::Mem(&row(3)), None)?;
            }
            if q {
                sse_rr(asm, P66, &[0x0F, 0x38, 0x17], X3, X3)?; // ptest
            } else {
                // The upper lanes of a 64-bit vector are not results.
                sse_rr(asm, packed, &[0x0F, 0x50], 1, X3)?;
                asm.test_ri(HReg::ECX, (1i64 << lanes) - 1)?;
            }
            asm.jcc(X86Cond::Ne, flags_path)?;
        }
        asm.bind(publish)?;
        if direct {
            // Already in place.
        } else if plain_copy {
            // `X2` is zero above the result lane already (here and from the flag-exact path).
            let host = asm.vdst(vd)?;
            copy(asm, host, X2)?;
        } else {
            fp_publish(asm, vd, X2, q, double, scalar)?;
        }
        asm.end_fast_path(end)?;
    }
    asm.bind(flags_path)?;
    // This path builds its constants and classifications in `xmm4`..`xmm7`: when those are
    // cache slots they are parked below the stack pointer (the red zone) and come back on
    // every way out.
    let low = asm.vc.low;
    if low {
        emit_low_xmm(asm.asm, false)?;
    }
    if trap {
        emit_mxcsr_load(asm.asm, crate::FP_HOST_MXCSR)?;
    }
    if in_place {
        load_v128(asm, X0, v_mem(vn))?;
        load_v128(asm, X1, v_mem(vm))?;
    }
    if scalar {
        // Only lane 0 is an operand; the classification below looks at every lane.
        sse_rr(asm, &[0xF3], &[0x0F, 0x7E], X0, X0)?;
        sse_rr(asm, &[0xF3], &[0x0F, 0x7E], X1, X1)?;
    }
    if arithmetic {
        // The fast path may have clobbered the constants.
        fp_lane_constants(asm, double)?;
    }

    // 4. Classification: `x - x` is NaN exactly for a NaN or an infinity, so one subtract and
    //    one unordered compare per source lane catches every special operand.
    copy(asm, X4, X0)?;
    sse_rr(asm, packed, &[0x0F, 0x5C], X4, X0)?;
    copy(asm, X5, X1)?;
    sse_rr(asm, packed, &[0x0F, 0x5C], X5, X1)?;
    sse_rr(asm, packed, &[0x0F, 0x56], X4, X5)?;
    if fused {
        copy(asm, X5, X2)?;
        sse_rr(asm, packed, &[0x0F, 0x5C], X5, X2)?;
        sse_rr(asm, packed, &[0x0F, 0x56], X4, X5)?;
    }
    sse_rr_imm(asm, packed, &[0x0F, 0xC2], X4, X4, 3)?;
    sse_rr(asm, packed, &[0x0F, 0x50], 0, X4)?;
    asm.test_rr(HReg::EAX, HReg::EAX)?;
    asm.jcc(X86Cond::Ne, slow_masked)?;

    // 5. Take the host exception-flag snapshot and run the operation.
    //    The host exception flags are sticky, so they are cleared first: the flags read back
    //    afterwards are then exactly this operation's. (Under fp_trap the masked word loaded
    //    at the top of this path has them clear already.)
    if !trap {
        asm.alu_ri(AluOp::Sub, HReg::RSP, 8)?;
        asm.raw(&[0x0F, 0xAE, 0x1C, 0x24])?; // stmxcsr [rsp]
        asm.raw(&[0x83, 0x24, 0x24, 0xC0])?; // and dword [rsp], ~0x3f
        asm.raw(&[0x0F, 0xAE, 0x14, 0x24])?; // ldmxcsr [rsp]
    }
    let result = match op {
        FpOp::Add | FpOp::Sub | FpOp::Mul | FpOp::Div | FpOp::Sqrt => {
            let (prefix, encoding) =
                fp_arith_enc(double, op).expect("the arithmetic forms have encodings");
            // The scalar forms use addss/addsd (F3/F2): only lane 0 is computed, so the other
            // lanes cannot raise a host exception of their own.
            let prefix: &[u8] = match (scalar, double) {
                (true, true) => &[0xF2],
                (true, false) => &[0xF3],
                _ => prefix,
            };
            sse_rr(asm, prefix, encoding, X0, X1)?;
            X0
        }
        FpOp::Mla | FpOp::Mls => {
            emit_fma(asm, double, op == FpOp::Mls)?;
            X0
        }
    };

    // 6. Read the host flags back and restore the host stack.
    if trap {
        asm.raw(&[0x0F, 0xAE, 0x5C, 0x24, 0xFC])?; // stmxcsr [rsp - 4]
        asm.mov_rm(HReg::EAX, &Mem::base(HReg::RSP).disp(-4))?;
        // Unmask again: every way out of the template from here on runs trapping.
        emit_mxcsr_load(asm.asm, crate::FP_TRAP_MXCSR)?;
    } else {
        asm.raw(&[0x0F, 0xAE, 0x1C, 0x24])?; // stmxcsr [rsp]
        asm.mov_rm(HReg::EAX, &Mem::base(HReg::RSP))?;
        asm.alu_ri(AluOp::Add, HReg::RSP, 8)?;
        // A host control word that is not the x86 default would have changed the operation
        // itself.
        asm.mov_rr(HReg::EDX, HReg::EAX)?;
        asm.and_ri(HReg::EDX, MXCSR_CONTROL_MASK)?;
        asm.alu_ri(AluOp::Cmp, HReg::EDX, MXCSR_DEFAULT_CONTROL)?;
        asm.jcc(X86Cond::Ne, slow_masked)?;
    }
    asm.and_ri(HReg::EAX, 0x3f)?;
    // Invalid operations (signalling NaN, inf - inf, 0 * inf, 0 / 0, inf / inf) need the
    // interpreter's NaN propagation and default NaN.
    asm.test_ri(HReg::EAX, 1)?;
    asm.jcc(X86Cond::Ne, slow_masked)?;

    // 7. The underflow boundary: x86 reports tininess after rounding, the architecture before,
    //    so a result that is exactly the smallest normal while inexact goes to the interpreter.
    let exact = asm.label();
    asm.mov_rr(HReg::EDX, HReg::EAX)?;
    asm.and_ri(HReg::EDX, 0x30)?;
    asm.alu_ri(AluOp::Cmp, HReg::EDX, 0x20)?;
    asm.jcc(X86Cond::Ne, exact)?;
    //    The lane compare is the integer `pcmpeqd` (66 0F 76 for both formats: without the
    //    prefix it is the MMX form), and the mask goes to ecx so eax keeps the host flags.
    copy(asm, X3, result)?;
    sse_rr(asm, packed, &[0x0F, 0x54], X3, X7)?;
    if double {
        sse_rr(asm, P66, &[0x0F, 0x38, 0x29], X3, X6)?;
    } else {
        sse_rr(asm, P66, &[0x0F, 0x76], X3, X6)?;
    }
    sse_rr(asm, packed, &[0x0F, 0x50], 1, X3)?;
    asm.test_rr(HReg::ECX, HReg::ECX)?;
    asm.jcc(X86Cond::Ne, slow_masked)?;
    asm.bind(exact)?;

    // 8. FPSR |= (IE) | (ZE >> 1) | (OE >> 1) | (UE >> 1) | (PE >> 1): IOC keeps the low
    //    bit and the other four shift down one, dropping the x86-only denormal flag.
    asm.mov_rr(HReg::EDX, HReg::EAX)?;
    asm.and_ri(HReg::EDX, 1)?;
    asm.shr_r(HReg::EAX, ShiftCount::Imm(1))?;
    asm.and_ri(HReg::EAX, 0x1e)?;
    asm.alu_rr(AluOp::Or, HReg::EAX, HReg::EDX)?;
    asm.alu_mr(AluOp::Or, &Mem::base(STATE).disp(FPSR_OFF), HReg::EAX)?;

    // 8b. The template establishing the FP environment fact rejoins only when it holds: an
    //     exact operation with IXC still clear publishes to `CpuState::v` (after writing the
    //     cached registers back) and leaves for the next instruction. FPCR was checked above.
    if let FpEnv::Establish(bail) = env {
        let holds = asm.label();
        asm.test_mi(&Mem::base(STATE).disp(FPSR_OFF), FPSR_IXC, Size::D32)?;
        asm.jcc(X86Cond::Ne, holds)?;
        if low {
            emit_low_xmm(asm.asm, true)?;
        }
        let mut cache = *asm.vc;
        cache.flush(asm.asm)?;
        let mut off = VCache::disabled();
        fp_publish(
            &mut Emit::new(asm.asm, &mut off),
            vd,
            result,
            q,
            double,
            scalar,
        )?;
        asm.jmp(bail)?;
        asm.bind(holds)?;
    }

    // 9. Publish the result.
    if low {
        emit_low_xmm(asm.asm, true)?;
    }
    if direct {
        fp_publish(asm, vd, result, q, double, scalar)?;
        asm.jmp(end)?;
    } else if arithmetic {
        copy(asm, X2, result)?;
        asm.jmp(publish)?;
    } else {
        fp_publish(asm, vd, result, q, double, scalar)?;
        if trap || low {
            asm.jmp(end)?;
        }
    }
    if trap || low {
        // The helper path, left from the stretch above with the exceptions masked and the
        // low cache registers parked.
        asm.bind(slow_rearm)?;
        if low {
            emit_low_xmm(asm.asm, true)?;
        }
        if trap {
            emit_mxcsr_load(asm.asm, crate::FP_TRAP_MXCSR)?;
        }
        asm.jmp(slow)?;
    }
    asm.bind(end)?;
    if scalar && let Some(vreg) = asm.cacheable_vreg(v_mem(vd)) {
        // Every path above (and the helper behind `slow`) left a scalar result: zero above
        // its lane.
        asm.vc.note_zero_extended(vreg, double);
    }
    Ok(())
}

/// Store an FP template's result. A scalar result keeps only its own lane: `movq` drops the
/// upper half for binary64, `movss` into a cleared register keeps 32 bits for binary32.
fn fp_publish(
    asm: &mut Emit<'_>,
    vd: Reg,
    result: u8,
    q: bool,
    double: bool,
    scalar: bool,
) -> Result<(), T1Error> {
    if scalar
        && !double
        && let Some(vreg) = asm.cacheable_vreg(v_mem(vd))
    {
        // One `vinsertps cache, result, result, 0x0E`: lane 0 with the other three cleared.
        let host = asm.vdst(vreg)?;
        asm.vex(
            vex_op(&[0x0F, 0x3A, 0x21]),
            host,
            result,
            rox_asm::VexRm::Reg(result),
            Some(0x0E),
        )?;
        return Ok(());
    }
    if scalar && !double {
        clear(asm, X3)?;
        sse_rr(asm, &[0xF3], &[0x0F, 0x10], X3, result)?;
        return store_guest(asm, v_mem(vd), X3, true);
    }
    if !q && let Some(vreg) = asm.cacheable_vreg(v_mem(vd)) {
        // One `movq cache, result`: the low quadword with the upper half cleared.
        let host = asm.vdst(vreg)?;
        return sse_rr(asm, &[0xF3], &[0x0F, 0x7E], host, result);
    }
    store_guest(asm, v_mem(vd), result, q)
}

/// Build the FP lane constants in registers: `xmm7` = the absolute-value mask, `xmm6` = the
/// smallest normal, for binary64 or binary32 lanes.
fn fp_lane_constants(asm: &mut Emit<'_>, double: bool) -> Result<(), T1Error> {
    pcmpeqb(asm, X7, X7)?;
    copy(asm, X6, X7)?;
    if double {
        sse_group_imm(asm, 0x73, 2, X7, 1)?; // psrlq 1: 0x7FFF...
        sse_group_imm(asm, 0x73, 2, X6, 63)?; // 1
        sse_group_imm(asm, 0x73, 6, X6, 52)?; // psllq 52: 0x0010...
    } else {
        sse_group_imm(asm, 0x72, 2, X7, 1)?; // psrld 1: 0x7FFFFFFF
        sse_group_imm(asm, 0x72, 2, X6, 31)?; // 1
        sse_group_imm(asm, 0x72, 6, X6, 23)?; // pslld 23: 0x00800000
    }
    Ok(())
}

/// FMLA/FMLS as one fused multiply-add: `vd + vn * vm` (or `vd - vn * vm`).
fn emit_fma(asm: &mut Emit<'_>, double: bool, negate: bool) -> Result<(), T1Error> {
    // `vfmadd231ps dst, src2, src3` is `dst = src2 * src3 + dst`; `vfnmadd231ps` negates the
    // product, which is the architecture's FMLS (the multiplicand is negated before the fused
    // operation).
    let opcode = if negate { 0xBCu8 } else { 0xB8u8 };
    let w = if double { 0x80u8 } else { 0x00 };
    let src2 = X0;
    let src3 = X1;
    let dst = X2;
    let payload1 = 0xE2; // R, X and B unset (xmm0..7), map 0F38.
    let payload2 = w | (((!src2) & 0x0F) << 3) | 0x01; // W, vvvv = src2, pp = 66.
    debug_assert!(dst < 8 && src3 < 8);
    asm.raw(&[
        0xC4,
        payload1,
        payload2,
        opcode,
        0xC0 | ((dst & 7) << 3) | (src3 & 7),
    ])?;
    copy(asm, X0, X2)
}

#[cfg(test)]
mod crypto_word_tests {
    /// The SHA-512/SHA-3/SM3/SM4 words (bit 31 set) must never match a NEON template: before
    /// the guard, SHA512H2 planned as a vector ADD and BCAX as SMAX.
    #[test]
    fn sha3_sm_words_are_not_native() {
        for word in [
            0xCE62_8420u32, // sha512h2 q0, q1, v2.2d
            0xCE3F_65CE,    // bcax v14.16b, v14.16b, v31.16b, v25.16b
            0xCE62_8020,    // sha512h
            0xCE02_0C20,    // eor3
            0xCE82_3420,    // xar
            0xCE42_9020,    // sm3tt1a
            0xCEC0_8420,    // sm4e
        ] {
            assert!(
                super::plan(&rox_a64::Op::Simd { word }, word).is_none(),
                "{word:#010x} planned natively"
            );
        }
    }
}
