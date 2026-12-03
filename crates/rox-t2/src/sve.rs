//! Native lowering for the hottest SVE register forms.
//!
//! Since [crate::helper] a guest block that contains an SVE instruction is kept in the region
//! by ending it with a call to the reference interpreter. That is exact and it made the SVE
//! loop measurable for the first time, but every instruction still pays a Rust call, a full
//! word decode and an interpreter dispatch, and the interpreter then walks the architectural
//! element loop one lane at a time.
//!
//! This module replaces that call for the small, regular instruction family a vectorised loop
//! is built from:
//!
//! * unpredicated ADD/SUB and the predicated (merging) integer ADD/SUB/AND/ORR/EOR forms;
//! * predicated MUL and the register SMAX/SMIN/UMAX/UMIN forms, plus unpredicated MUL;
//! * predicated MLA/MLS and the unpredicated by-element MUL/MLA/MLS forms;
//! * predicate-writing CMPEQ/CMPGT/CMPGE, including the architectural NZCV update;
//! * unpredicated FADD/FSUB/FMUL and the predicated binary FADD/FSUB/FMUL/FDIV forms at .S
//!   and .D;
//! * predicated FMLA/FMLS at .S and .D;
//! * SEL and the scalar DUP;
//! * the FEAT_SME2 multi-vector `MOVA`/`MOVAZ` array and tile forms;
//! * the FEAT_SME2 multi-vector integer dot products into ZA: the 4-way `.B` to `.S`,
//!   2-way `.H` to `.S` and 4-way `.H` to `.D` classes in all four signedness
//!   combinations (`SDOT`/`UDOT`/`SUDOT`/`USDOT`), in the single-`Zm` and
//!   multiple-vectors shapes;
//! * the FEAT_SME2 by-element (indexed) integer dot products: the horizontal
//!   `SDOT`/`UDOT`/`SUDOT`/`USDOT`-with-index classes and the vertical
//!   `SVDOT`/`UVDOT`/`SUVDOT`/`USVDOT` families, in every VGx2/VGx4 shape;
//! * the FEAT_SME2 integer widening multiply-accumulates: `SMLAL`/`SMLSL`/`UMLAL`/
//!   `UMLSL`, the `SMLALL`/`SMLSLL`/`UMLALL`/`UMLSLL` long-long classes and the
//!   mixed-sign `SUMLALL`/`USMLALL` forms, in the one-, two-, four- and
//!   multiple-vectors shapes and their by-element shapes;
//! * the FEAT_SVE2p1 and FEAT_SME2 multi-vector predicate-as-counter `LD1`/`ST1`/
//!   `LDNT1`/`STNT1` groups, consecutive and strided, in the two- and four-register
//!   shapes with every element size and both address forms.
//!
//! The FP16/BFloat16/FP8 `FDOT` classes and the FP16/BFloat16/FP8 `FMLAL` widening
//! classes keep the interpreter helper: they depend on FPCR/FPMR and on a single fused
//! rounding step per destination element, which the packed integer path cannot reproduce.
//! The integer widening classes above are lowered natively, matching the T1 templates.
//!
//! Every other SVE/SME instruction keeps the interpreter helper exactly as before, and
//! [crate::lifter::RegionConfig::sve_native] = false restores the helper for this family too.
//!
//! # Lowering
//!
//! The lifter classifies the instruction ([descriptor]) and emits the same
//! Call { Helper } shape, but with helper id [NATIVE_HELPER_ID] and a packed descriptor
//! instead of "pc, word". The backend then calls [native_step] directly: no decode, no
//! interpreter, and the whole loop is a 128-bit chunk loop using packed SSE2 arithmetic.
//! Every architectural vector length from 128 to 2048 bits is a whole number of 16-byte
//! chunks, so one routine serves every VL. The routine reads the live vector length from the
//! CpuState (svcr.SM selects svl_bits, otherwise ZCR_EL1.LEN), exactly like the T0 element
//! loops and the T1 native templates.
//!
//! # ZA
//!
//! The SME2 families that touch ZA address it with the interpreter's layout: the fixed
//! `SVL_MAX/8` byte square (64 x 64 bytes at the 512-bit maximum), row `r` at byte offset
//! `r * ZA_ROW_BYTES`. The multi-vector `MOVA`/`MOVAZ` array forms move one whole row and
//! walk `svl_bytes / nreg` rows per member, while the tile forms move a slice of
//! `ZA_ROWS >> esz` elements, so — exactly like T0's `Slice` — they are SVL-invariant and
//! always address the full tile slice. A horizontal slice is a contiguous run inside one row
//! and a vertical slice strides down the rows; `MOVAZ` zeroes the source after the read.
//! The multi-vector MOVA family is the only one here that also writes Z registers. The dot
//! products accumulate into the live `svl_bytes` prefix of their destination vector, one
//! 16-byte chunk at a time: the dot length times the source width is the destination width,
//! so a chunk of the destination needs only the same chunk of both sources, and the packed
//! products of a chunk are summed into the destination width with one `paddd`/`paddq`.
//!
//! Storage follows T0 exactly: the unpredicated, SEL and DUP forms replace the whole
//! 2048-bit register with zero padding above the live VL, while the predicated merging forms
//! keep the old destination bits for inactive elements and above the VL. Predicate bits are
//! the architectural byte-lane bits, so element e of size T uses predicate bit e * T/8; the
//! merge mask is built from that rule once per chunk.
//!
//! # FP environment
//!
//! The packed floating-point path is only valid in the AArch64 default FP environment
//! (round-to-nearest, no flush-to-zero, no default NaN, no alternative half precision), which
//! is what the whole T2 backend assumes and what the lifter's region-entry FPCR guard already
//! enforces for IR floating point. To stay exact even when that guard is absent, the native
//! step checks FPCR itself and returns "not handled" for any non-zero value: the backend then
//! takes the helper block's unbound dispatch exit, so the dispatcher re-executes that one
//! instruction in T0 and the architectural rounding, flushing, default-NaN and FPSR behaviour
//! is exactly T0's. NaN results are repaired lane by lane with the architecture's
//! FPProcessNaNs/FPProcessNaNs3 order, so the +0-sign default NaN and the signalling-NaN
//! priority do not depend on the host.
//!
//! Like the rest of T2's floating-point slice, the native fast path does **not** accumulate
//! FPSR exception flags; a program that observes FPSR after a T2 floating-point instruction is
//! the same documented gap the packed AdvSIMD lowering has. A non-default FPCR (and therefore
//! the path that could need flags) always falls back to T0 above.
//!
//! # ABI
//!
//! ```text
//! extern "sysv64" fn(
//!     state: *mut CpuState,
//!     guest_base: *mut u8,
//!     desc: u64,
//!     word: u32,
//!     guard: *const MemoryGuard,
//! ) -> u64
//!     RDI = state, RSI = guest base, RDX = descriptor, RCX = raw instruction word,
//!     R8 = page guard, or null for the unchecked identity mapping
//!     RAX = 0 when the instruction executed, 1 when it must be finished in T0
//! ```
//!
//! The register-only instructions ignore guest_base, word and guard; they keep the call
//! shape identical to [crate::helper::step_trampoline] so the backend's call sequence stays
//! one implementation. The multi-vector predicate-as-counter groups are the one
//! memory-touching family: they translate the guest address through the same base the
//! generated code uses, probe the contiguous range the all-active counter expansion touches
//! through the region's page guard when one is installed, and decline to T0 when a page is not
//! mapped, so the dispatcher reports the architectural abort by re-executing the instruction.
//! Every counter value whose expansion leaves part of the group inactive also stays on the
//! interpreter helper, which reproduces the active-subset walk exactly.

#![allow(unsafe_code)]
// the Z/P state is addressed through raw pointers for packed loads
// Every unsafe block below is one SSE load/store or arithmetic intrinsic over the live
// CpuState Z storage at a 16-byte chunk offset, or the CPUID probe. The invariant is stated
// once in the module documentation and on each private routine, so repeating it at every
// intrinsic call would only add noise.
#![allow(clippy::undocumented_unsafe_blocks)]

use rox_a64::{
    Op, Sme2DotOp, Sme2PermuteOp, Sme2RshrOp, Sme2WidenMacOp, Sve2IndexedIntOp, Sve2IntOp,
    Sve2ShiftKind, SveAddr, SveCmpKind, SveFpBinaryOp, SveFpFmaOp, SveLogicalImmOp, SveLogicalOp,
    SvePredOp, SveSize,
};
use rox_state::{CpuState, ZA_ROW_BYTES, ZA_ROWS, ZReg};

/// The helper-table index the lifter emits for the native SVE step.
pub(crate) const NATIVE_HELPER_ID: u32 = crate::helper::NATIVE_SVE_HELPER_ID;

/// The architectural maximum Z register storage.
const ZREG_BYTES: usize = 256;
/// The packed host chunk width.
const CHUNK_BYTES: usize = 16;

/// The operation family encoded in a descriptor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Unpredicated wrapping ADD.
    Add = 0,
    /// Unpredicated wrapping SUB.
    Sub = 1,
    /// Predicated merging integer ADD.
    PredAdd = 2,
    /// Predicated merging integer SUB.
    PredSub = 3,
    /// Predicated merging integer AND.
    PredAnd = 4,
    /// Predicated merging integer ORR.
    PredOrr = 5,
    /// Predicated merging integer EOR.
    PredEor = 6,
    /// SEL.
    Sel = 7,
    /// Scalar DUP.
    Dup = 8,
    /// Predicated binary floating point.
    FpPred = 9,
    /// Unpredicated FADD/FSUB/FMUL.
    FpArith = 10,
    /// Predicated FMLA/FMLS.
    FpFma = 11,
    /// Unpredicated whole-register AND.
    And = 12,
    /// Unpredicated whole-register ORR.
    Orr = 13,
    /// Unpredicated whole-register EOR.
    Eor = 14,
    /// Unpredicated whole-register BIC.
    Bic = 15,
    /// Unpredicated AND with a modified immediate (the raw word carries the immediate).
    AndImm = 16,
    /// Unpredicated ORR with a modified immediate.
    OrrImm = 17,
    /// Unpredicated EOR with a modified immediate.
    EorImm = 18,
    /// Unpredicated low-half MUL.
    MulVec = 19,
    /// Predicated merging signed maximum.
    PredSmax = 20,
    /// Predicated merging signed minimum.
    PredSmin = 21,
    /// Predicated merging unsigned maximum.
    PredUmax = 22,
    /// Predicated merging unsigned minimum.
    PredUmin = 23,
    /// Predicated merging MUL.
    PredMul = 24,
    /// Predicated merging MLA.
    Mla = 25,
    /// Predicated merging MLS.
    Mls = 26,
    /// Predicate-writing CMPEQ.
    CmpEq = 27,
    /// Predicate-writing CMPGT (signed).
    CmpGt = 28,
    /// Predicate-writing CMPGE (signed).
    CmpGe = 29,
    /// Unpredicated by-element MUL.
    IdxMul = 30,
    /// Unpredicated by-element MLA.
    IdxMla = 31,
    /// Unpredicated by-element MLS.
    IdxMls = 32,
    /// Unpredicated LSL/LSR/ASR by immediate.
    ShiftImm = 33,
    /// Predicated merging LSL/LSR/ASR by immediate.
    PredShift = 34,
    Sme2Sel = 35,
    Sme2Permute = 36,
    Sme2Rshr = 37,
    /// FEAT_SME2 multi-vector MOVA/MOVAZ, array and tile forms.
    Sme2MovaMulti = 38,
    /// FEAT_SME2 multi-vector integer dot products into ZA.
    Sme2Dot = 39,
    /// FEAT_SME2 by-element (indexed) integer dot products into ZA, including the vertical
    /// SVDOT family.
    Sme2DotIndexed = 40,
    /// FEAT_SME2 integer widening multiply-accumulates into a group of ZA array vectors.
    Sme2WidenMac = 41,
    /// Multi-vector predicate-as-counter LD1/ST1/LDNT1/STNT1, consecutive and strided.
    LdStCounter = 42,
}

impl Kind {
    const fn from_bits(bits: u64) -> Option<Kind> {
        Some(match bits {
            0 => Kind::Add,
            1 => Kind::Sub,
            2 => Kind::PredAdd,
            3 => Kind::PredSub,
            4 => Kind::PredAnd,
            5 => Kind::PredOrr,
            6 => Kind::PredEor,
            7 => Kind::Sel,
            8 => Kind::Dup,
            9 => Kind::FpPred,
            10 => Kind::FpArith,
            11 => Kind::FpFma,
            12 => Kind::And,
            13 => Kind::Orr,
            14 => Kind::Eor,
            15 => Kind::Bic,
            16 => Kind::AndImm,
            17 => Kind::OrrImm,
            18 => Kind::EorImm,
            19 => Kind::MulVec,
            20 => Kind::PredSmax,
            21 => Kind::PredSmin,
            22 => Kind::PredUmax,
            23 => Kind::PredUmin,
            24 => Kind::PredMul,
            25 => Kind::Mla,
            26 => Kind::Mls,
            27 => Kind::CmpEq,
            28 => Kind::CmpGt,
            29 => Kind::CmpGe,
            30 => Kind::IdxMul,
            31 => Kind::IdxMla,
            32 => Kind::IdxMls,
            33 => Kind::ShiftImm,
            34 => Kind::PredShift,
            35 => Kind::Sme2Sel,
            36 => Kind::Sme2Permute,
            37 => Kind::Sme2Rshr,
            38 => Kind::Sme2MovaMulti,
            39 => Kind::Sme2Dot,
            40 => Kind::Sme2DotIndexed,
            41 => Kind::Sme2WidenMac,
            42 => Kind::LdStCounter,
            _ => return None,
        })
    }

    const fn is_fp(self) -> bool {
        matches!(self, Kind::FpPred | Kind::FpArith | Kind::FpFma)
    }

    /// Whether the instruction writes a predicate instead of a Z register.
    const fn writes_predicate(self) -> bool {
        matches!(self, Kind::CmpEq | Kind::CmpGt | Kind::CmpGe)
    }

    /// Whether the operation is one of the by-element multiply forms.
    const fn is_indexed(self) -> bool {
        matches!(self, Kind::IdxMul | Kind::IdxMla | Kind::IdxMls)
    }

    /// Whether the immediate comes from the raw instruction word.
    const fn is_logical_imm(self) -> bool {
        matches!(self, Kind::AndImm | Kind::OrrImm | Kind::EorImm)
    }
}

/// The logical floating-point operation of the FpPred/FpArith/FpFma kinds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FpKind {
    Add,
    Sub,
    Mul,
    Div,
}

impl FpKind {
    const fn from_bits(bits: u64) -> Option<FpKind> {
        Some(match bits {
            0 => FpKind::Add,
            1 => FpKind::Sub,
            2 => FpKind::Mul,
            3 => FpKind::Div,
            _ => return None,
        })
    }
}

/// One decoded native SVE step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Native {
    kind: Kind,
    fp: FpKind,
    /// The compare relation for CmpEq/CmpGt/CmpGe, the selected element for the indexed
    /// multiply forms, or the shift amount and direction for the shift forms.
    aux: u16,
    size: SveSize,
    a: u8,
    b: u8,
    c: u8,
    d: u8,
}

/// Descriptor bit position of the small operation-specific field.
const AUX_SHIFT: u64 = 34;

/// Mask of the operation-specific field.
///
/// The widening multiply-accumulates need twelve bits (three arithmetic selectors, the group
/// and by-element selectors, the source width, the group size and the four-bit index); every
/// other kind uses at most ten and leaves the top two clear.
const AUX_MASK: u64 = 0xfff;

/// Packs one descriptor: kind in bits 7:0, size in 9:8, four five-bit register fields, fp in 33:32.
const fn pack(kind: Kind, size: SveSize, a: u8, b: u8, c: u8, d: u8) -> u64 {
    (kind as u64)
        | ((size as u64) << 8)
        | (((a & 0x1f) as u64) << 10)
        | (((b & 0x1f) as u64) << 15)
        | (((c & 0x1f) as u64) << 20)
        | (((d & 0x1f) as u64) << 25)
}

/// Packs the operation-specific field (a compare relation, an element index or a shift).
const fn with_aux(desc: u64, aux: u16) -> u64 {
    desc | (((aux as u64) & AUX_MASK) << AUX_SHIFT)
}

impl Native {
    /// Decodes a descriptor; None for a word this module does not own.
    const fn decode(desc: u64) -> Option<Native> {
        let kind = match Kind::from_bits(desc & 0xff) {
            Some(kind) => kind,
            None => return None,
        };
        let size = SveSize::from_bits(((desc >> 8) & 3) as u32);
        let a = ((desc >> 10) & 0x1f) as u8;
        let b = ((desc >> 15) & 0x1f) as u8;
        let c = ((desc >> 20) & 0x1f) as u8;
        let d = ((desc >> 25) & 0x1f) as u8;
        let aux = ((desc >> AUX_SHIFT) & AUX_MASK) as u16;
        let fp = match FpKind::from_bits((desc >> 32) & 3) {
            Some(fp) => fp,
            None => return None,
        };
        if kind.is_fp() {
            // Only binary32 and binary64 are handled natively; binary16 keeps the helper.
            if !matches!(size, SveSize::S | SveSize::D) {
                return None;
            }
            if matches!(kind, Kind::FpArith) && matches!(fp, FpKind::Div) {
                return None;
            }
        }
        if matches!(kind, Kind::CmpEq | Kind::CmpGt | Kind::CmpGe) && aux > 2 {
            return None;
        }
        if kind.is_indexed() {
            // The selected element must exist inside one 128-bit segment, or the indexed chunk
            // loop would read past its 16-byte block.
            let per_segment = 128 / (size.bytes() * 8);
            if aux as usize >= per_segment as usize {
                return None;
            }
        }
        if matches!(kind, Kind::ShiftImm | Kind::PredShift) {
            let (shift, operation) = unpack_shift(aux);
            let bits = (size.bytes() * 8) as u8;
            let valid = match operation {
                Sve2ShiftKind::Lsl => shift < bits,
                Sve2ShiftKind::Lsr | Sve2ShiftKind::Asr => shift <= bits,
            };
            if matches!(size, SveSize::B) || !valid {
                return None;
            }
        }
        if matches!(kind, Kind::Sme2MovaMulti) {
            // The tile forms move a fixed 64-byte slice, so a quadword group must be the
            // single-register .D class; the group code is one, two or four registers.
            let nreg = (aux >> 5) & 3;
            if nreg == 3 || (aux & 8 != 0 && (nreg != 0 || !matches!(size, SveSize::D))) {
                return None;
            }
            let count = match nreg {
                1 => 2u16,
                2 => 4,
                _ => 1,
            };
            if a as u16 + count > 32 {
                return None;
            }
        }
        if matches!(kind, Kind::Sme2Dot) {
            // Only the .S and .D destinations are allocated, with a dot length of two or four
            // source elements per destination element.
            let src_bits = if aux & 4 != 0 { 16 } else { 8 };
            let count = size.bits() / src_bits;
            if !matches!(size, SveSize::S | SveSize::D) || !matches!(count, 2 | 4) {
                return None;
            }
        }
        if matches!(kind, Kind::Sme2DotIndexed) {
            // The indexed classes repeat one source element group inside every 128-bit
            // segment, so the destination must be .S or .D with a two- or four-element dot,
            // and the index must name an existing group of that segment.
            let src_bits = if aux & 4 != 0 { 16 } else { 8 };
            let count = size.bits() / src_bits;
            if !matches!(size, SveSize::S | SveSize::D)
                || !matches!(count, 2 | 4)
                || ((aux >> 5) & 3) as u32 >= 128 / size.bits()
            {
                return None;
            }
        }
        if matches!(kind, Kind::Sme2WidenMac) {
            // The destination is .S or .D; the source width is the one the class uses (the
            // 8-bit long-long forms into .S and the halfword classes everywhere else), and
            // the by-element index names an element inside every 128-bit source segment.
            let src_bits: u32 = if aux & 0x20 != 0 { 8 } else { 16 };
            let nreg_code = (aux >> 6) & 3;
            if !matches!(size, SveSize::S | SveSize::D)
                || (matches!(size, SveSize::D) && src_bits == 8)
                || nreg_code == 3
                || ((aux >> 8) & 0xf) as u32 >= 128 / src_bits
            {
                return None;
            }
        }
        if matches!(kind, Kind::LdStCounter) {
            // The descriptor names a two- or four-register group, one of the three element
            // strides, a predicate-as-counter PN8-PN15, and either a scalar register offset
            // or a signed MUL VL immediate biased by eight. The decoder can only produce
            // group sizes two and four, so the group bit is always a group selector.
            let stride_code = (d >> 3) & 3;
            let scalar = aux & 4 != 0;
            let payload = (aux >> 3) & 0x1f;
            if stride_code == 3
                || b < 8
                || b > 15
                || (!scalar && payload > 15)
                || (scalar && payload > 31)
            {
                return None;
            }
        }
        if matches!(kind, Kind::Sme2Rshr) {
            // The descriptor must name one of the three allocated source/destination width
            // pairs and a legal shift; a decoder-allocated Op always does.
            let nsrc4 = d & 8 != 0;
            let valid = matches!(
                (size, nsrc4),
                (SveSize::H, false) | (SveSize::B, true) | (SveSize::H, true)
            );
            if !valid || aux == 0 {
                return None;
            }
        }
        Some(Native {
            kind,
            fp,
            aux,
            size,
            a,
            b,
            c,
            d,
        })
    }

    /// The number of consecutive destination registers of a group form.
    const fn nreg(self) -> u8 {
        match self.kind {
            Kind::Sme2Sel => {
                if self.aux & 1 != 0 {
                    4
                } else {
                    2
                }
            }
            Kind::Sme2Permute => {
                if self.d & 4 != 0 {
                    4
                } else {
                    2
                }
            }
            Kind::Sme2MovaMulti => match (self.aux >> 5) & 3 {
                1 => 2,
                2 => 4,
                _ => 1,
            },
            Kind::Sme2Dot | Kind::Sme2DotIndexed => {
                if self.aux & 8 != 0 {
                    4
                } else {
                    2
                }
            }
            Kind::Sme2WidenMac => match (self.aux >> 6) & 3 {
                0 => 1,
                1 => 2,
                _ => 4,
            },
            Kind::LdStCounter => {
                if self.d & 4 != 0 {
                    4
                } else {
                    2
                }
            }
            _ => 1,
        }
    }

    /// Whether the multi-vector MOVA moves a ZA slice into Z instead of Z into ZA.
    const fn mova_to_vec(self) -> bool {
        self.aux & 1 != 0
    }

    /// Whether the multi-vector MOVA addresses the ZA array rows instead of a tile slice.
    const fn mova_array(self) -> bool {
        self.aux & 4 != 0
    }

    /// The element-size exponent of the moved slice: four for the quadword class.
    const fn mova_esz(self) -> u32 {
        if self.aux & 8 != 0 {
            4
        } else {
            self.size.log2_bytes()
        }
    }

    /// The destination-register stride of a counter group: one for the consecutive forms and
    /// four or eight for the strided FEAT_SME2 forms.
    const fn stride(self) -> u8 {
        match (self.d >> 3) & 3 {
            0 => 1,
            1 => 4,
            _ => 8,
        }
    }

    /// Whether the counter group is a store.
    const fn counter_store(self) -> bool {
        self.aux & 1 != 0
    }

    /// The addressing form of a counter group.
    const fn counter_addr(self) -> SveAddr {
        let payload = ((self.aux >> 3) & 0x1f) as u8;
        if self.aux & 4 != 0 {
            SveAddr::Scalar { rm: payload & 0x1f }
        } else {
            // The immediate is stored biased by eight, which covers its signed four-bit range.
            SveAddr::MulVl((payload as i32 - 8) as i8)
        }
    }

    /// Whether the expansion of the group's predicate-as-counter makes every element slot
    /// active, so the native contiguous copy touches exactly the range the interpreter walks.
    ///
    /// This mirrors the interpreter's `CounterToPredicate` decode exactly: a counter element
    /// narrower than the consumer is scaled up (with a rounding carry), a wider one strides
    /// over consumer slots and can never cover the whole group, and an inverted counter leaves
    /// every slot true only when its count is zero.
    fn counter_covers_group(self, state: &CpuState) -> bool {
        let png = state.pred(self.b).low_u32() as u16;
        let low = png & 0xf;
        if low == 0 {
            // The interpreter decodes this as the architectural all-false value, which ignores
            // the invert bit.
            return false;
        }
        let p_esz = low.trailing_zeros();
        let esz = self.size.log2_bytes();
        let vl_bits = state.vl_bits();
        let mask = vl_bits.wrapping_mul(8).wrapping_sub(1);
        let raw = (u32::from(png) & mask) >> (p_esz + 1);
        if png & 0x8000 != 0 {
            // An inverted predicate is all-true exactly when its active prefix is empty; a
            // scaling stride does not matter for an empty prefix.
            return raw == 0;
        }
        if p_esz > esz {
            // A wider counter advances by more than one consumer element per count, so at
            // least the second slot is a hole.
            return false;
        }
        let count = if p_esz < esz {
            let shift = esz - p_esz;
            let truncated = raw >> shift;
            truncated + u32::from(raw != truncated << shift)
        } else {
            raw
        };
        let elements = vl_bits / self.size.bits();
        count >= elements * u32::from(self.nreg())
    }

    /// The effective address and byte length of a counter group's access, exactly as the
    /// interpreter computes them: `nregs * VL` contiguous bytes from the base plus the
    /// signed MUL VL immediate or the scalar register offset scaled by the element size.
    fn counter_range(&self, state: &CpuState) -> (u64, u64) {
        let nregs = u64::from(self.nreg());
        let vl_bytes = u64::from(state.vl_bytes());
        let base = state.xr_sp(self.c);
        let ea = match self.counter_addr() {
            SveAddr::MulVl(imm) => {
                base.wrapping_add_signed(i64::from(imm) * (nregs * vl_bytes) as i64)
            }
            SveAddr::Scalar { rm } => {
                base.wrapping_add(state.xr(rm).wrapping_shl(self.size.log2_bytes()))
            }
        };
        (ea, nregs * vl_bytes)
    }

    /// Whether the step touches guest memory, so it needs the guest base to run natively.
    const fn needs_memory(self) -> bool {
        matches!(self.kind, Kind::LdStCounter)
    }

    /// The destination registers a successful step writes, as (base, count) with the group
    /// wrapping modulo 32.
    const fn written_z(self) -> (u8, u8) {
        match self.kind {
            Kind::Sme2Sel | Kind::Sme2Permute => (self.a, self.nreg()),
            Kind::Sme2MovaMulti => {
                if self.mova_to_vec() {
                    (self.a, self.nreg())
                } else {
                    (0, 0)
                }
            }
            // The dot products and the widening multiply-accumulates write ZA only, and the
            // counter groups refresh their own strided destination registers.
            Kind::Sme2Dot | Kind::Sme2DotIndexed | Kind::Sme2WidenMac | Kind::LdStCounter => (0, 0),
            _ => (self.a, 1),
        }
    }

    /// Whether the live state permits this step, or T0 must finish the instruction.
    ///
    /// The SME2 forms are streaming-only and the permutes are UNDEFINED when the source group
    /// does not fit in the current SVL. Both are architectural traps, so the native step
    /// declines and the dispatcher re-executes the word in T0, which raises the trap.
    fn precheck(self, state: &CpuState) -> bool {
        match self.kind {
            Kind::Sme2Sel | Kind::Sme2Permute | Kind::Sme2Rshr => {
                if !state.streaming() {
                    return false;
                }
                if self.kind == Kind::Sme2Permute {
                    let esize_bits = if self.d & 2 != 0 {
                        128
                    } else {
                        self.size.bits()
                    };
                    if state.svl_bits() < esize_bits * u32::from(self.nreg()) {
                        return false;
                    }
                }
                true
            }
            Kind::Sme2Dot | Kind::Sme2DotIndexed | Kind::Sme2WidenMac => {
                state.streaming() && state.za_enabled()
            }
            Kind::LdStCounter => {
                // The consecutive groups are shared with FEAT_SVE2p1 and work outside
                // streaming mode; the strided FEAT_SME2 groups are UNDEFINED there and T0
                // raises the trap, so the native step declines.
                if self.stride() != 1 && !state.streaming() {
                    return false;
                }
                // Only an all-active expansion maps onto the contiguous copy. Every other
                // counter value goes back to T0, which walks the active subset.
                self.counter_covers_group(state)
            }
            Kind::Sme2MovaMulti => {
                if !state.streaming() || !state.za_enabled() {
                    return false;
                }
                if !self.mova_array() {
                    // The interpreter's tile form counts slices in the fixed 64-byte square
                    // (its `SVL_BYTES`, not the live SVL) and does not wrap the slice index
                    // around the end of the tile, so a group that crosses it is left for T0.
                    let slices = ((ZA_ROWS as u32) >> self.mova_esz()).max(1);
                    let nreg = u32::from(self.nreg());
                    let index = state.xr(self.b) as u32;
                    let start = if nreg == 1 {
                        index.wrapping_add(u32::from(self.d)) % slices
                    } else {
                        (index - index % nreg).wrapping_add(u32::from(self.d)) % slices
                    };
                    if start + nreg > slices {
                        return false;
                    }
                }
                true
            }
            _ => true,
        }
    }
}

/// The descriptor the lifter emits for op, if this module lowers it natively.
///
/// None means "keep the interpreter helper". Only the register-only, VL-regular forms are
/// covered; every memory access, reduction, permute or saturating form stays on the helper.
pub(crate) fn descriptor(op: &Op) -> Option<u64> {
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = op;
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    match *op {
        Op::SveArith {
            zd,
            zn,
            zm,
            size,
            sub,
        } => {
            let kind = if sub { Kind::Sub } else { Kind::Add };
            Some(pack(kind, size, zd, zn, zm, 0))
        }
        Op::SvePredicate {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let kind = match op {
                SvePredOp::Add => Kind::PredAdd,
                SvePredOp::Sub => Kind::PredSub,
                SvePredOp::And => Kind::PredAnd,
                SvePredOp::Orr => Kind::PredOrr,
                SvePredOp::Eor => Kind::PredEor,
            };
            Some(pack(kind, size, zdn, zdn, zm, pg))
        }
        Op::SveLogical { zd, zn, zm, op } => {
            let kind = match op {
                SveLogicalOp::And => Kind::And,
                SveLogicalOp::Orr => Kind::Orr,
                SveLogicalOp::Eor => Kind::Eor,
                SveLogicalOp::Bic => Kind::Bic,
            };
            Some(pack(kind, SveSize::D, zd, zn, zm, 0))
        }
        Op::SveLogicalImm { zdn, op, .. } => {
            let kind = match op {
                SveLogicalImmOp::And => Kind::AndImm,
                SveLogicalImmOp::Orr => Kind::OrrImm,
                SveLogicalImmOp::Eor => Kind::EorImm,
            };
            // The 64-bit modified immediate does not fit in the descriptor; the step re-expands
            // it from the raw instruction word, which the call already carries.
            Some(pack(kind, SveSize::D, zdn, 0, 0, 0))
        }
        Op::SveSel {
            zdn,
            pg,
            zn,
            zm,
            size,
        } => Some(pack(Kind::Sel, size, zdn, zn, zm, pg)),
        Op::SveDupScalar { zdn, rn, size } => Some(pack(Kind::Dup, size, zdn, rn, 0, 0)),
        Op::SveFpArith {
            zd,
            zn,
            zm,
            size,
            op,
        } => {
            let fp = match op {
                SveFpBinaryOp::Add => FpKind::Add,
                SveFpBinaryOp::Sub => FpKind::Sub,
                SveFpBinaryOp::Mul => FpKind::Mul,
                _ => return None,
            };
            if !matches!(size, SveSize::S | SveSize::D) {
                return None;
            }
            Some(pack(Kind::FpArith, size, zd, zn, zm, 0) | ((fp as u64) << 32))
        }
        Op::SveFpBinary {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let fp = match op {
                SveFpBinaryOp::Add => FpKind::Add,
                SveFpBinaryOp::Sub => FpKind::Sub,
                SveFpBinaryOp::Mul => FpKind::Mul,
                SveFpBinaryOp::Div => FpKind::Div,
                _ => return None,
            };
            if !matches!(size, SveSize::S | SveSize::D) {
                return None;
            }
            Some(pack(Kind::FpPred, size, zdn, zdn, zm, pg) | ((fp as u64) << 32))
        }
        Op::SveFpFma {
            zdn,
            pg,
            zm,
            za,
            size,
            op,
        } => {
            let fp = match op {
                SveFpFmaOp::Mla => FpKind::Add,
                SveFpFmaOp::Mls => FpKind::Sub,
                _ => return None,
            };
            if !matches!(size, SveSize::S | SveSize::D) {
                return None;
            }
            Some(pack(Kind::FpFma, size, zdn, za, zm, pg) | ((fp as u64) << 32))
        }
        Op::Sve2MulVec { zd, zn, zm, size } => Some(pack(Kind::MulVec, size, zd, zn, zm, 0)),
        Op::Sve2PredBinary {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let kind = match op {
                Sve2IntOp::Smax => Kind::PredSmax,
                Sve2IntOp::Smin => Kind::PredSmin,
                Sve2IntOp::Umax => Kind::PredUmax,
                Sve2IntOp::Umin => Kind::PredUmin,
                Sve2IntOp::Mul => Kind::PredMul,
                _ => return None,
            };
            Some(pack(kind, size, zdn, zdn, zm, pg))
        }
        Op::Sve2Mla {
            zdn,
            pg,
            zn,
            zm,
            size,
            sub,
        } => {
            let kind = if sub { Kind::Mls } else { Kind::Mla };
            Some(pack(kind, size, zdn, zn, zm, pg))
        }
        Op::SveCmp {
            pd,
            pg,
            zn,
            zm,
            size,
            kind,
        } => {
            let (kind, aux) = match kind {
                SveCmpKind::Eq => (Kind::CmpEq, 0),
                SveCmpKind::Gt => (Kind::CmpGt, 1),
                SveCmpKind::Ge => (Kind::CmpGe, 2),
                // CMPNE and the immediate relations keep the interpreter helper.
                _ => return None,
            };
            Some(with_aux(pack(kind, size, pd, zn, zm, pg), aux))
        }
        Op::Sve2IndexedInt {
            zdn,
            zn,
            zm,
            size,
            index,
            op,
        } => {
            let kind = match op {
                Sve2IndexedIntOp::Mul => Kind::IdxMul,
                Sve2IndexedIntOp::Mla => Kind::IdxMla,
                Sve2IndexedIntOp::Mls => Kind::IdxMls,
                _ => return None,
            };
            Some(with_aux(pack(kind, size, zdn, zn, zm, 0), u16::from(index)))
        }
        Op::Sve2ShiftImm {
            zd,
            zn,
            size,
            shift,
            kind,
        } => {
            // The packed byte shift needs a sign-extension round trip; the other widths are
            // one SSE2 shift, so .B keeps the interpreter helper.
            if size == SveSize::B {
                return None;
            }
            Some(with_aux(
                pack(Kind::ShiftImm, size, zd, zn, 0, 0),
                shift_aux(shift, kind),
            ))
        }
        Op::Sve2PredShift {
            zdn,
            pg,
            size,
            shift,
            kind,
        } => {
            if size == SveSize::B {
                return None;
            }
            Some(with_aux(
                pack(Kind::PredShift, size, zdn, zdn, 0, pg),
                shift_aux(shift, kind),
            ))
        }
        Op::Sme2Sel {
            pn,
            size,
            nreg,
            zd,
            zn,
            zm,
        } => {
            if !matches!(nreg, 2 | 4) {
                return None;
            }
            let group = u64::from(nreg == 4);
            Some(pack(Kind::Sme2Sel, size, zd, zn, zm, pn) | (group << AUX_SHIFT))
        }
        Op::Sme2Permute {
            op,
            size,
            quad,
            nreg,
            zd,
            zn,
            zm,
        } => {
            if !matches!(nreg, 2 | 4) || (quad && size != SveSize::B) {
                return None;
            }
            let flags = (op == Sme2PermuteOp::Uzp) as u64
                | (u64::from(quad) << 1)
                | (u64::from(nreg == 4) << 2);
            Some(pack(Kind::Sme2Permute, size, zd, zn, zm, 0) | (flags << 25))
        }
        Op::Sme2Rshr {
            op,
            size,
            src,
            nsrc,
            interleaved,
            shift,
            zd,
            zn,
        } => {
            let valid = matches!(
                (size, src, nsrc),
                (SveSize::H, SveSize::S, 2)
                    | (SveSize::B, SveSize::S, 4)
                    | (SveSize::H, SveSize::D, 4)
            );
            if !valid || !(1..=64).contains(&shift) {
                return None;
            }
            let operation = match op {
                Sme2RshrOp::Sq => 0u8,
                Sme2RshrOp::SqU => 1,
                Sme2RshrOp::Uq => 2,
            };
            let flags =
                u64::from(operation) | (u64::from(interleaved) << 2) | (u64::from(nsrc == 4) << 3);
            Some(
                with_aux(pack(Kind::Sme2Rshr, size, zd, zn, 0, 0), u16::from(shift))
                    | (flags << 25),
            )
        }
        Op::Sme2Dot {
            op,
            dest,
            src,
            nreg,
            multi,
            rv,
            off,
            zn,
            zm,
        } => {
            let (unsigned_n, unsigned_m) = match op {
                Sme2DotOp::S => (false, false),
                Sme2DotOp::U => (true, true),
                Sme2DotOp::SU => (false, true),
                Sme2DotOp::US => (true, false),
                // The FP16, BFloat16 and FP8 classes keep the interpreter helper.
                _ => return None,
            };
            if !matches!(dest, SveSize::S | SveSize::D) || !matches!(src, SveSize::B | SveSize::H) {
                return None;
            }
            // The dot length times the source width is the destination width, so the only
            // allocated shapes are the 4-way .B and 2-way .H forms into .S and the 4-way .H
            // form into .D.
            if !matches!(dest.bytes() / src.bytes(), 2 | 4) || !matches!(nreg, 2 | 4) || off > 7 {
                return None;
            }
            let flags = u64::from(unsigned_n)
                | (u64::from(unsigned_m) << 1)
                | (u64::from(matches!(src, SveSize::H)) << 2)
                | (u64::from(nreg == 4) << 3)
                | (u64::from(multi) << 4);
            Some(pack(Kind::Sme2Dot, dest, zn, zm, rv, off) | (flags << AUX_SHIFT))
        }
        Op::Sme2DotIndexed {
            op,
            dest,
            src,
            nreg,
            vertical,
            rv,
            off,
            zn,
            zm,
            index,
        } => {
            let (unsigned_n, unsigned_m) = match op {
                Sme2DotOp::S => (false, false),
                Sme2DotOp::U => (true, true),
                Sme2DotOp::SU => (false, true),
                Sme2DotOp::US => (true, false),
                // The FP16, BFloat16 and FP8 classes keep the interpreter helper.
                _ => return None,
            };
            if !matches!(dest, SveSize::S | SveSize::D) || !matches!(src, SveSize::B | SveSize::H) {
                return None;
            }
            // The dot length times the source width is the destination width, and the index
            // names one element group inside every 128-bit source segment.
            if !matches!(dest.bytes() / src.bytes(), 2 | 4)
                || !matches!(nreg, 2 | 4)
                || off > 7
                || u32::from(index) >= 128 / dest.bits()
            {
                return None;
            }
            let flags = u64::from(unsigned_n)
                | (u64::from(unsigned_m) << 1)
                | (u64::from(matches!(src, SveSize::H)) << 2)
                | (u64::from(nreg == 4) << 3)
                | (u64::from(vertical) << 4)
                | (u64::from(index) << 5);
            Some(pack(Kind::Sme2DotIndexed, dest, zn, zm, rv, off) | (flags << AUX_SHIFT))
        }
        Op::Sme2WidenMac {
            op,
            dest,
            src,
            nreg,
            multi,
            indexed,
            index,
            rv,
            off,
            zn,
            zm,
        } => {
            // The arithmetic selectors identify the ten integer classes together with the
            // destination/source width pair; the FP16/BFloat16/FP8 classes keep the helper.
            let (unsigned_n, unsigned_m, subtract) = match op {
                Sme2WidenMacOp::Smlal => (false, false, false),
                Sme2WidenMacOp::Smlsl => (false, false, true),
                Sme2WidenMacOp::Umlal => (true, true, false),
                Sme2WidenMacOp::Umlsl => (true, true, true),
                Sme2WidenMacOp::Smlall => (false, false, false),
                Sme2WidenMacOp::Smlsll => (false, false, true),
                Sme2WidenMacOp::Umlall => (true, true, false),
                Sme2WidenMacOp::Umlsll => (true, true, true),
                Sme2WidenMacOp::SuMlall => (false, true, false),
                Sme2WidenMacOp::UsMlall => (true, false, false),
                _ => return None,
            };
            if !matches!(dest, SveSize::S | SveSize::D)
                || !matches!(src, SveSize::B | SveSize::H)
                || u32::from(op.wide()) != dest.bytes() / src.bytes()
            {
                return None;
            }
            if !matches!(nreg, 1 | 2 | 4)
                || (multi && indexed)
                || index > 15
                || off > 15
                || u32::from(index) >= 128 / src.bits()
            {
                return None;
            }
            let nreg_code = match nreg {
                1 => 0u64,
                2 => 1,
                _ => 2,
            };
            let flags = u64::from(unsigned_n)
                | (u64::from(unsigned_m) << 1)
                | (u64::from(subtract) << 2)
                | (u64::from(multi) << 3)
                | (u64::from(indexed) << 4)
                | (u64::from(src == SveSize::B) << 5)
                | (nreg_code << 6)
                | (u64::from(index) << 8);
            Some(pack(Kind::Sme2WidenMac, dest, zn, zm, rv, off) | (flags << AUX_SHIFT))
        }
        Op::SveLdStConsecutive {
            zt,
            pn,
            rn,
            msize,
            nregs,
            stride,
            nontemporal: _,
            addr,
            store,
        } => {
            // The group must be two or four registers, the stride one of the allocated ones
            // and the governing predicate one of the predicate-as-counter registers.
            if !matches!(nregs, 2 | 4) || !matches!(stride, 1 | 4 | 8) || !(8..=15).contains(&pn) {
                return None;
            }
            let stride_code = match stride {
                1 => 0u64,
                4 => 1,
                _ => 2,
            };
            // d carries the group bit and the stride code; the size stays in its own field.
            let d = (msize as u64) | (u64::from(nregs == 4) << 2) | (stride_code << 3);
            let (scalar, payload) = match addr {
                SveAddr::MulVl(imm) if (-8..=7).contains(&imm) => (false, (imm + 8) as u64),
                SveAddr::MulVl(_) => return None,
                SveAddr::Scalar { rm } if rm < 32 => (true, u64::from(rm)),
                SveAddr::Scalar { .. } => return None,
            };
            let aux = u64::from(store) | (u64::from(scalar) << 2) | (payload << 3);
            Some(pack(Kind::LdStCounter, msize, zt, pn, rn, d as u8) | (aux << AUX_SHIFT))
        }
        Op::SmeMovaMulti {
            to_vec,
            zero,
            array,
            quad,
            size,
            nreg,
            tile,
            off,
            ws,
            vertical,
            zr,
        } => {
            // The multi-vector forms move a group of one (the FEAT_SME2p1 MOVAZ single), two
            // or four registers; the 128-bit `.Q` slice exists only in the single-register
            // class and always carries the `.D` size code.
            if !matches!(nreg, 1 | 2 | 4)
                || (zero && !to_vec)
                || (quad && (nreg != 1 || size != SveSize::D))
                || !(8..=15).contains(&ws)
                // The interpreter indexes Z with `zr + r` and drops an out-of-range write,
                // so a group that would cross Z31 keeps the helper.
                || u16::from(zr) + u16::from(nreg) > 32
            {
                return None;
            }
            let nreg_code = match nreg {
                1 => 0u64,
                2 => 1,
                _ => 2,
            };
            let flags = u64::from(to_vec)
                | (u64::from(zero) << 1)
                | (u64::from(array) << 2)
                | (u64::from(quad) << 3)
                | (u64::from(vertical) << 4)
                | (nreg_code << 5);
            Some(pack(Kind::Sme2MovaMulti, size, zr, ws, tile, off) | (flags << AUX_SHIFT))
        }
        _ => None,
    }
}

/// Packs a shift amount and direction into the operation-specific field.
const fn shift_aux(shift: u8, kind: Sve2ShiftKind) -> u16 {
    let operation = match kind {
        Sve2ShiftKind::Lsl => 0,
        Sve2ShiftKind::Lsr => 1,
        Sve2ShiftKind::Asr => 2,
    };
    (shift as u16) | (operation << 7)
}

/// Decodes a packed shift amount and direction.
const fn unpack_shift(aux: u16) -> (u8, Sve2ShiftKind) {
    let shift = (aux & 0x7f) as u8;
    let kind = match aux >> 7 {
        0 => Sve2ShiftKind::Lsl,
        1 => Sve2ShiftKind::Lsr,
        _ => Sve2ShiftKind::Asr,
    };
    (shift, kind)
}

/// The step entry generated code calls.
///
/// Returns 0 when the instruction executed. Returns 1 when it was not handled (a non-default
/// FPCR, a host without FMA, or an unknown descriptor); the backend turns 1 into the helper
/// block's unbound dispatch exit, so the dispatcher finishes exactly that instruction in T0.
pub(crate) extern "sysv64" fn native_step(
    state: *mut CpuState,
    guest_base: *mut u8,
    desc: u64,
    word: u32,
    // The helper call passes the page guard in the fifth argument slot for every helper id;
    // only the counter memory groups probe through it.
    guard: *const crate::guard::GuardInner,
) -> u64 {
    if state.is_null() {
        return 1;
    }
    // SAFETY: the generated code passes the CpuState pointer of the current run; it outlives
    // the call exactly like the interpreter helper's pointer does, and the guest base and
    // guard describe the mapping the region was compiled against.
    let state = unsafe { &mut *state };
    // The lazy V/Z alias: translated V writes only mark `CpuState::z_stale`.
    state.sync_z();
    u64::from(!unsafe { step_descriptor_mem(state, desc, word, guest_base, guard) })
}

/// Executes one packed descriptor against `state`; `false` means "finish it in T0".
///
/// This is the reusable body of [native_step] for the register-only families: the integration
/// tests' IR evaluator calls it so a lifted region with a native helper call can be evaluated
/// without generated code. The memory-touching counter groups need a guest base, so they always
/// decline here and are only executed by [step_descriptor_mem] from generated code.
#[doc(hidden)]
#[allow(clippy::needless_range_loop)]
pub fn step_descriptor(state: &mut CpuState, desc: u64, word: u32) -> bool {
    if let Some(native) = Native::decode(desc)
        && native.needs_memory()
    {
        return false;
    }
    // SAFETY: no memory-touching step reaches the pointer arguments.
    unsafe { step_descriptor_mem(state, desc, word, core::ptr::null_mut(), core::ptr::null()) }
}

/// Executes one packed descriptor against `state` with the generated code's guest base and
/// page guard; `false` means "finish it in T0".
///
/// # Safety
///
/// `guest` is null for a true identity mapping, or the base the region's guest addresses are
/// relative to; `guard` is null or a live [crate::guard::MemoryGuard] address. Both are the
/// values the backend passed to [native_step].
pub unsafe fn step_descriptor_mem(
    state: &mut CpuState,
    desc: u64,
    word: u32,
    guest: *mut u8,
    guard: *const crate::guard::GuardInner,
) -> bool {
    let Some(native) = Native::decode(desc) else {
        return false;
    };
    if native.kind.is_fp() && state.fpcr != 0 {
        return false;
    }
    // The SME2 families are streaming-only and the permutes are UNDEFINED below their group
    // width; both are traps, so the instruction is left for T0 to raise.
    if !native.precheck(state) {
        return false;
    }
    // The immediate logical forms carry only the destination in the descriptor; the modified
    // immediate is re-expanded from the raw word. A word whose field is not a valid
    // DecodeBitMasks pattern is left to T0.
    let imm = if native.kind.is_logical_imm() {
        match rox_a64::sve_logical_imm_from_word(word) {
            Some((imm, _size)) => imm,
            None => return false,
        }
    } else {
        0
    };
    // The memory-touching counter family probes its whole contiguous range before it
    // dereferences it. A null guard is the unchecked identity mapping the rest of the backend
    // uses; a failed probe declines the step, so the dispatcher re-executes the instruction in
    // T0 and raises the architectural abort there.
    if native.kind == Kind::LdStCounter && !guard.is_null() {
        let (address, len) = native.counter_range(state);
        // SAFETY: the guard is the region's live page guard, as documented on the caller.
        if !unsafe { crate::guard::probe_guard(guard, address, len, native.counter_store()) } {
            return false;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if native.kind == Kind::FpFma && !fma_available() {
            return false;
        }
        // SAFETY: the descriptors are built by descriptor from decoded SVE ops, every register
        // index is five bits, and the state reference is live.
        unsafe { native.execute(state, imm, guest) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (state, native, imm, guest, guard);
        false
    }
}

#[cfg(target_arch = "x86_64")]
mod host {
    use super::*;
    use core::arch::x86_64::*;
    use core::sync::atomic::{AtomicU8, Ordering};

    const F32_SIGN: u64 = 0x8000_0000;
    const F32_EXP: u64 = 0x7f80_0000;
    const F32_QUIET: u64 = 0x0040_0000;
    const F32_DEFAULT: u64 = 0x7fc0_0000;
    const F64_SIGN: u64 = 0x8000_0000_0000_0000;
    const F64_EXP: u64 = 0x7ff0_0000_0000_0000;
    const F64_QUIET: u64 = 0x0008_0000_0000_0000;
    const F64_DEFAULT: u64 = 0x7ff8_0000_0000_0000;

    /// One floating-point format's NaN fields.
    #[derive(Clone, Copy)]
    struct Fmt {
        sign: u64,
        exp: u64,
        quiet: u64,
        default: u64,
    }

    const F32_FMT: Fmt = Fmt {
        sign: F32_SIGN,
        exp: F32_EXP,
        quiet: F32_QUIET,
        default: F32_DEFAULT,
    };
    const F64_FMT: Fmt = Fmt {
        sign: F64_SIGN,
        exp: F64_EXP,
        quiet: F64_QUIET,
        default: F64_DEFAULT,
    };

    /// FMA3 availability, probed once with CPUID.
    ///
    /// The rest of the backend already targets x86-64-v3, but the probe keeps the module
    /// honest on a host that only has SSE2: FMLA then falls back to T0 instead of faulting.
    pub(super) fn fma_available() -> bool {
        static STATE: AtomicU8 = AtomicU8::new(0);
        match STATE.load(Ordering::Relaxed) {
            1 => true,
            2 => false,
            _ => {
                // CPUID leaf 1, ECX bit 12 is FMA3.
                let supported = unsafe { __cpuid(1) }.ecx & (1 << 12) != 0;
                STATE.store(if supported { 1 } else { 2 }, Ordering::Relaxed);
                supported
            }
        }
    }

    #[inline]
    const fn is_nan(bits: u64, fmt: Fmt) -> bool {
        (bits & fmt.exp) == fmt.exp && (bits & !(fmt.exp | fmt.sign)) != 0
    }

    #[inline]
    const fn is_snan(bits: u64, fmt: Fmt) -> bool {
        is_nan(bits, fmt) && (bits & fmt.quiet) == 0
    }

    #[inline]
    const fn is_inf(bits: u64, fmt: Fmt) -> bool {
        (bits & !fmt.sign) == fmt.exp
    }

    #[inline]
    const fn is_zero(bits: u64, fmt: Fmt) -> bool {
        (bits & !fmt.sign) == 0
    }

    /// FPProcessNaNs for the binary forms: first signalling NaN in (a, b) order, then the
    /// first quiet NaN, and otherwise the default NaN.
    #[inline]
    const fn nan2(a: u64, b: u64, fmt: Fmt) -> u64 {
        if is_snan(a, fmt) {
            a | fmt.quiet
        } else if is_snan(b, fmt) {
            b | fmt.quiet
        } else if is_nan(a, fmt) {
            a
        } else if is_nan(b, fmt) {
            b
        } else {
            fmt.default
        }
    }

    /// FPProcessNaNs3 for the fused forms: the addend c takes priority, then the two
    /// multiplicands, with the architecture's "infinity times zero with a quiet NaN addend
    /// yields the default NaN" rule.
    #[inline]
    const fn nan3(a: u64, b: u64, c: u64, fmt: Fmt) -> u64 {
        if ((is_inf(a, fmt) && is_zero(b, fmt)) || (is_zero(a, fmt) && is_inf(b, fmt)))
            && is_nan(c, fmt)
            && !is_snan(c, fmt)
        {
            return fmt.default;
        }
        if is_snan(c, fmt) {
            c | fmt.quiet
        } else if is_snan(a, fmt) {
            a | fmt.quiet
        } else if is_snan(b, fmt) {
            b | fmt.quiet
        } else if is_nan(c, fmt) {
            c
        } else if is_nan(a, fmt) {
            a
        } else if is_nan(b, fmt) {
            b
        } else {
            fmt.default
        }
    }

    #[inline]
    unsafe fn load(ptr: *const u8) -> __m128i {
        // SAFETY: the caller only passes pointers inside a live 256-byte Z register at a
        // 16-byte chunk offset, so the load stays in bounds; it is unaligned by construction.
        unsafe { _mm_loadu_si128(ptr.cast()) }
    }

    #[inline]
    unsafe fn store(ptr: *mut u8, value: __m128i) {
        // SAFETY: as load.
        unsafe { _mm_storeu_si128(ptr.cast(), value) };
    }

    #[inline]
    fn mask_vector(mask: u128) -> __m128i {
        // SAFETY: a 16-byte value read from an aligned local is always a valid load.
        unsafe { _mm_loadu_si128((&mask as *const u128).cast()) }
    }

    /// Zeroes the part of a Z register above the live VL.
    ///
    /// The architecture makes those bytes invisible, and T0's whole-register writes (which
    /// build a fresh zero staging vector) leave them zero. Zeroing after the chunk loop keeps
    /// the loop's sources intact when the destination aliases one of them.
    unsafe fn zero_above(state: &mut CpuState, reg: usize, vl: usize) {
        if vl < ZREG_BYTES {
            unsafe {
                core::ptr::write_bytes(
                    (state.z[reg].words.as_mut_ptr() as *mut u8).add(vl),
                    0,
                    ZREG_BYTES - vl,
                );
            }
        }
    }

    /// Active byte mask for one 16-byte chunk.
    fn predicate_mask(pred: &[u64; 4], byte_base: usize, element_bytes: usize) -> __m128i {
        let elements = CHUNK_BYTES / element_bytes;
        let element_mask: u128 = if element_bytes == 8 {
            u64::MAX as u128
        } else {
            (1u128 << (element_bytes * 8)) - 1
        };
        let mut mask = 0u128;
        for element in 0..elements {
            let bit = byte_base + element * element_bytes;
            if (pred[bit / 64] >> (bit % 64)) & 1 != 0 {
                mask |= element_mask << (element * element_bytes * 8);
            }
        }
        mask_vector(mask)
    }

    /// (old & !mask) | (new & mask).
    #[inline]
    fn blend(old: __m128i, new: __m128i, mask: __m128i) -> __m128i {
        unsafe {
            _mm_or_si128(
                _mm_and_si128(old, _mm_andnot_si128(mask, _mm_set1_epi8(-1))),
                _mm_and_si128(new, mask),
            )
        }
    }

    impl Native {
        /// Executes the instruction against the live state.
        ///
        /// # Safety
        ///
        /// The descriptor must come from descriptor and state must be the live run's
        /// CpuState.
        pub(super) unsafe fn execute(self, state: &mut CpuState, imm: u64, guest: *mut u8) {
            let vl = state.vl_bytes() as usize;
            match self.kind {
                Kind::Add | Kind::Sub => unsafe { self.unpredicated_int(state, vl) },
                Kind::MulVec => unsafe { self.unpredicated_mul(state, vl) },
                Kind::AndImm | Kind::OrrImm | Kind::EorImm => unsafe {
                    self.logical_imm(state, vl, imm)
                },
                Kind::And | Kind::Orr | Kind::Eor | Kind::Bic => unsafe { self.logical(state, vl) },
                Kind::PredAdd
                | Kind::PredSub
                | Kind::PredAnd
                | Kind::PredOrr
                | Kind::PredEor
                | Kind::PredMul
                | Kind::PredSmax
                | Kind::PredSmin
                | Kind::PredUmax
                | Kind::PredUmin => unsafe { self.predicated_int(state, vl) },
                Kind::Mla | Kind::Mls => unsafe { self.predicated_mla(state, vl) },
                Kind::CmpEq | Kind::CmpGt | Kind::CmpGe => unsafe { self.compare(state, vl) },
                Kind::IdxMul | Kind::IdxMla | Kind::IdxMls => unsafe {
                    self.indexed_int(state, vl)
                },
                Kind::ShiftImm => unsafe { self.shift_imm(state, vl) },
                Kind::PredShift => unsafe { self.pred_shift(state, vl) },
                Kind::Sel => unsafe { self.sel(state, vl) },
                Kind::Dup => unsafe { self.dup(state, vl) },
                Kind::FpPred => unsafe { self.fp_predicted(state, vl) },
                Kind::FpArith => unsafe { self.fp_arith(state, vl) },
                Kind::FpFma => unsafe { self.fp_fma(state, vl) },
                Kind::Sme2Sel => self.sme2_sel(state),
                Kind::Sme2Permute => self.sme2_permute(state),
                Kind::Sme2Rshr => self.sme2_rshr(state),
                Kind::Sme2MovaMulti => self.sme2_mova_multi(state),
                Kind::Sme2Dot => self.sme2_dot(state),
                Kind::Sme2DotIndexed => self.sme2_dot_indexed(state),
                Kind::Sme2WidenMac => self.sme2_widen_mac(state),
                Kind::LdStCounter => self.ldst_counter(state, guest),
            }
            // Every Z-writing native kind defines its low 128-bit V view. Mirror it once per
            // destination register so the T2 tier keeps the same alias the interpreter's
            // CpuState::set_zr maintains. The compare forms write a predicate and leave Z alone.
            if !self.kind.writes_predicate() {
                let (base, count) = self.written_z();
                for member in 0..u32::from(count) {
                    state.sync_v_from_z_reg(((u32::from(base) + member) % 32) as u8);
                }
            }
        }

        /// Unpredicated low-half MUL: zero above the live VL, like ADD/SUB.
        unsafe fn unpredicated_mul(self, state: &mut CpuState, vl: usize) {
            let dst = self.a as usize;
            let lhs = self.b as usize;
            let rhs = self.c as usize;
            let mut offset = 0;
            while offset < vl {
                let a = unsafe { load((state.z[lhs].words.as_ptr() as *const u8).add(offset)) };
                let b = unsafe { load((state.z[rhs].words.as_ptr() as *const u8).add(offset)) };
                let value = unsafe { int_mul(self.size, a, b) };
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        value,
                    )
                };
                offset += CHUNK_BYTES;
            }
            unsafe { zero_above(state, dst, vl) };
        }

        /// Predicated merging MLA/MLS: Zdn = Zdn +/- Zn * Zm on the active elements.
        unsafe fn predicated_mla(self, state: &mut CpuState, vl: usize) {
            let element = self.size.bytes() as usize;
            let dst = self.a as usize;
            let lhs = self.b as usize;
            let rhs = self.c as usize;
            let pred = state.p[self.d as usize].words;
            let sub = self.kind == Kind::Mls;
            let mut offset = 0;
            while offset < vl {
                let old = unsafe { load((state.z[dst].words.as_ptr() as *const u8).add(offset)) };
                let a = unsafe { load((state.z[lhs].words.as_ptr() as *const u8).add(offset)) };
                let b = unsafe { load((state.z[rhs].words.as_ptr() as *const u8).add(offset)) };
                let product = unsafe { int_mul(self.size, a, b) };
                // The accumulate must wrap at the element width: a 64-bit add would carry
                // from the low element of a packed pair into the high one.
                let value = unsafe {
                    int_bin(
                        if sub { Kind::PredSub } else { Kind::PredAdd },
                        self.size,
                        old,
                        product,
                    )
                };
                let mask = predicate_mask(&pred, offset, element);
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        blend(old, value, mask),
                    )
                };
                offset += CHUNK_BYTES;
            }
        }

        /// Predicate-writing CMPEQ/CMPGT/CMPGE with the architectural Pg/Z merge and NZCV.
        unsafe fn compare(self, state: &mut CpuState, vl: usize) {
            let element = self.size.bytes() as usize;
            let pd = self.a as usize;
            let lhs = self.b as usize;
            let rhs = self.c as usize;
            let pg = state.p[self.d as usize].words;
            let mut dst = [0u64; 4];
            let mut offset = 0;
            while offset < vl {
                let a = unsafe { load((state.z[lhs].words.as_ptr() as *const u8).add(offset)) };
                let b = unsafe { load((state.z[rhs].words.as_ptr() as *const u8).add(offset)) };
                let mask = unsafe { int_cmp(self.kind, self.size, a, b) };
                let mut lanes = [0u8; CHUNK_BYTES];
                unsafe {
                    _mm_storeu_si128(lanes.as_mut_ptr().cast(), mask);
                }
                for lane in 0..CHUNK_BYTES / element {
                    let bit = offset + lane * element;
                    let governed = (pg[bit / 64] >> (bit % 64)) & 1 != 0;
                    if governed && lanes[lane * element] != 0 {
                        dst[bit / 64] |= 1 << (bit % 64);
                    }
                }
                offset += CHUNK_BYTES;
            }
            state.p[pd].words = dst;
            compare_flags(state, &pg, &dst, element, vl);
        }

        /// Unpredicated by-element MUL/MLA/MLS: the selected Zm element of each 128-bit
        /// segment is broadcast over that segment.
        unsafe fn indexed_int(self, state: &mut CpuState, vl: usize) {
            let element = self.size.bytes() as usize;
            let dst = self.a as usize;
            let lhs = self.b as usize;
            let rhs = self.c as usize;
            let index = self.aux as usize;
            let mut offset = 0;
            while offset < vl {
                let a = unsafe { load((state.z[lhs].words.as_ptr() as *const u8).add(offset)) };
                let chunk = unsafe { load((state.z[rhs].words.as_ptr() as *const u8).add(offset)) };
                // Each 16-byte chunk is exactly the architecture's 128-bit segment.
                let mut lanes = [0u8; CHUNK_BYTES];
                unsafe {
                    _mm_storeu_si128(lanes.as_mut_ptr().cast(), chunk);
                }
                let scalar = lane_bytes(&lanes, element, index);
                let factor = broadcast(self.size, scalar);
                let product = unsafe { int_mul(self.size, a, factor) };
                let value = match self.kind {
                    Kind::IdxMul => product,
                    Kind::IdxMla => unsafe {
                        let old = load((state.z[dst].words.as_ptr() as *const u8).add(offset));
                        int_bin(Kind::PredAdd, self.size, old, product)
                    },
                    _ => unsafe {
                        let old = load((state.z[dst].words.as_ptr() as *const u8).add(offset));
                        int_bin(Kind::PredSub, self.size, old, product)
                    },
                };
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        value,
                    )
                };
                offset += CHUNK_BYTES;
            }
            // T0 starts these unpredicated forms from the old destination and only rewrites
            // the live elements, so bytes above the live VL keep their old value.
        }

        /// Unpredicated LSL/LSR/ASR by immediate: zero above the live VL.
        unsafe fn shift_imm(self, state: &mut CpuState, vl: usize) {
            let dst = self.a as usize;
            let src = self.b as usize;
            let (shift, operation) = unpack_shift(self.aux);
            let mut offset = 0;
            while offset < vl {
                let value = unsafe { load((state.z[src].words.as_ptr() as *const u8).add(offset)) };
                let shifted = unsafe { shift_chunk(self.size, operation, shift, value) };
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        shifted,
                    )
                };
                offset += CHUNK_BYTES;
            }
            unsafe { zero_above(state, dst, vl) };
        }

        /// Predicated merging LSL/LSR/ASR by immediate: active elements shift the old
        /// destination, inactive elements and the bytes above the live VL keep it.
        unsafe fn pred_shift(self, state: &mut CpuState, vl: usize) {
            let element = self.size.bytes() as usize;
            let dst = self.a as usize;
            let (shift, operation) = unpack_shift(self.aux);
            let pred = state.p[self.d as usize].words;
            let mut offset = 0;
            while offset < vl {
                let old = unsafe { load((state.z[dst].words.as_ptr() as *const u8).add(offset)) };
                let shifted = unsafe { shift_chunk(self.size, operation, shift, old) };
                let mask = predicate_mask(&pred, offset, element);
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        blend(old, shifted, mask),
                    )
                };
                offset += CHUNK_BYTES;
            }
        }

        unsafe fn unpredicated_int(self, state: &mut CpuState, vl: usize) {
            let dst = self.a as usize;
            let lhs = self.b as usize;
            let rhs = self.c as usize;
            let mut offset = 0;
            while offset < vl {
                let a = unsafe { load((state.z[lhs].words.as_ptr() as *const u8).add(offset)) };
                let b = unsafe { load((state.z[rhs].words.as_ptr() as *const u8).add(offset)) };
                let value = unsafe { int_bin(self.kind, self.size, a, b) };
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        value,
                    )
                };
                offset += CHUNK_BYTES;
            }
            unsafe { zero_above(state, dst, vl) };
        }

        /// Unpredicated whole-register AND/ORR/EOR/BIC over the live VL.
        unsafe fn logical(self, state: &mut CpuState, vl: usize) {
            let dst = self.a as usize;
            let lhs = self.b as usize;
            let rhs = self.c as usize;
            let mut offset = 0;
            while offset < vl {
                let a = unsafe { load((state.z[lhs].words.as_ptr() as *const u8).add(offset)) };
                let b = unsafe { load((state.z[rhs].words.as_ptr() as *const u8).add(offset)) };
                let value = unsafe {
                    match self.kind {
                        Kind::And => _mm_and_si128(a, b),
                        Kind::Orr => _mm_or_si128(a, b),
                        Kind::Eor => _mm_xor_si128(a, b),
                        _ => _mm_andnot_si128(b, a),
                    }
                };
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        value,
                    )
                };
                offset += CHUNK_BYTES;
            }
            unsafe { zero_above(state, dst, vl) };
        }

        /// Unpredicated AND/ORR/EOR with the 64-bit modified immediate repeated over the
        /// whole register.
        unsafe fn logical_imm(self, state: &mut CpuState, vl: usize, imm: u64) {
            let dst = self.a as usize;
            let value = unsafe { _mm_set1_epi64x(imm as i64) };
            let mut offset = 0;
            while offset < vl {
                let a = unsafe { load((state.z[dst].words.as_ptr() as *const u8).add(offset)) };
                let result = unsafe {
                    match self.kind {
                        Kind::AndImm => _mm_and_si128(a, value),
                        Kind::OrrImm => _mm_or_si128(a, value),
                        _ => _mm_xor_si128(a, value),
                    }
                };
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        result,
                    )
                };
                offset += CHUNK_BYTES;
            }
            unsafe { zero_above(state, dst, vl) };
        }

        unsafe fn predicated_int(self, state: &mut CpuState, vl: usize) {
            let element = self.size.bytes() as usize;
            let dst = self.a as usize;
            let rhs = self.c as usize;
            let pred = state.p[self.d as usize].words;
            let mut offset = 0;
            while offset < vl {
                let old = unsafe { load((state.z[dst].words.as_ptr() as *const u8).add(offset)) };
                let other = unsafe { load((state.z[rhs].words.as_ptr() as *const u8).add(offset)) };
                let value = unsafe { int_bin(self.kind, self.size, old, other) };
                let mask = predicate_mask(&pred, offset, element);
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        blend(old, value, mask),
                    )
                };
                offset += CHUNK_BYTES;
            }
        }

        unsafe fn sel(self, state: &mut CpuState, vl: usize) {
            let element = self.size.bytes() as usize;
            let dst = self.a as usize;
            let lhs = self.b as usize;
            let rhs = self.c as usize;
            let pred = state.p[self.d as usize].words;
            let mut offset = 0;
            while offset < vl {
                let a = unsafe { load((state.z[lhs].words.as_ptr() as *const u8).add(offset)) };
                let b = unsafe { load((state.z[rhs].words.as_ptr() as *const u8).add(offset)) };
                let mask = predicate_mask(&pred, offset, element);
                // Active elements take Zn, inactive take Zm.
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        blend(b, a, mask),
                    )
                };
                offset += CHUNK_BYTES;
            }
            unsafe { zero_above(state, dst, vl) };
        }

        unsafe fn dup(self, state: &mut CpuState, vl: usize) {
            let dst = self.a as usize;
            // Rn = 31 is XZR, which has no storage in CpuState; `xr` maps it to zero.
            let scalar = state.xr(self.b);
            let value = match self.size {
                SveSize::B => unsafe { _mm_set1_epi8(scalar as i8) },
                SveSize::H => unsafe { _mm_set1_epi16(scalar as i16) },
                SveSize::S => unsafe { _mm_set1_epi32(scalar as i32) },
                SveSize::D => unsafe { _mm_set1_epi64x(scalar as i64) },
            };
            let mut offset = 0;
            while offset < vl {
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        value,
                    )
                };
                offset += CHUNK_BYTES;
            }
            unsafe { zero_above(state, dst, vl) };
        }

        unsafe fn fp_predicted(self, state: &mut CpuState, vl: usize) {
            let element = self.size.bytes() as usize;
            let dst = self.a as usize;
            let rhs = self.c as usize;
            let pred = state.p[self.d as usize].words;
            let mut offset = 0;
            while offset < vl {
                let old = unsafe { load((state.z[dst].words.as_ptr() as *const u8).add(offset)) };
                let other = unsafe { load((state.z[rhs].words.as_ptr() as *const u8).add(offset)) };
                let value = unsafe { fp_bin(self.fp, self.size, old, other) };
                let mask = predicate_mask(&pred, offset, element);
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        blend(old, value, mask),
                    )
                };
                offset += CHUNK_BYTES;
            }
        }

        unsafe fn fp_arith(self, state: &mut CpuState, vl: usize) {
            let dst = self.a as usize;
            let lhs = self.b as usize;
            let rhs = self.c as usize;
            let mut offset = 0;
            while offset < vl {
                let a = unsafe { load((state.z[lhs].words.as_ptr() as *const u8).add(offset)) };
                let b = unsafe { load((state.z[rhs].words.as_ptr() as *const u8).add(offset)) };
                let value = unsafe { fp_bin(self.fp, self.size, a, b) };
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        value,
                    )
                };
                offset += CHUNK_BYTES;
            }
            unsafe { zero_above(state, dst, vl) };
        }

        unsafe fn fp_fma(self, state: &mut CpuState, vl: usize) {
            let element = self.size.bytes() as usize;
            let dst = self.a as usize;
            let lhs = self.b as usize;
            let rhs = self.c as usize;
            let pred = state.p[self.d as usize].words;
            let mut offset = 0;
            while offset < vl {
                let old = unsafe { load((state.z[dst].words.as_ptr() as *const u8).add(offset)) };
                let a = unsafe { load((state.z[lhs].words.as_ptr() as *const u8).add(offset)) };
                let b = unsafe { load((state.z[rhs].words.as_ptr() as *const u8).add(offset)) };
                let value = unsafe { fp_fma_chunk(self.size, old, a, b, self.fp == FpKind::Sub) };
                let mask = predicate_mask(&pred, offset, element);
                unsafe {
                    store(
                        (state.z[dst].words.as_mut_ptr() as *mut u8).add(offset),
                        blend(old, value, mask),
                    )
                };
                offset += CHUNK_BYTES;
            }
        }

        /// FEAT_SME2 multi-vector conditional select: every destination element of the group
        /// takes the matching source element when its expanded predicate-as-counter element
        /// is active and the other source group otherwise.
        #[allow(clippy::needless_range_loop)]
        fn sme2_sel(self, state: &mut CpuState) {
            let vl = state.svl_bits();
            let bits = self.size.bits();
            let esize = self.size.bytes() as usize;
            let elements = (vl / bits) as usize;
            let nreg = self.nreg() as usize;
            let width = (vl / 8) * nreg as u32;
            let (prefix, invert) = counter_prefix(state.pr(self.d) as u16, vl, bits, width);
            let mut staged = [[0u8; ZREG_BYTES]; 4];
            for r in 0..nreg {
                let a = state
                    .zr(((u32::from(self.b) + r as u32) % 32) as u8)
                    .to_bytes();
                let b = state
                    .zr(((u32::from(self.c) + r as u32) % 32) as u8)
                    .to_bytes();
                let out = &mut staged[r];
                for e in 0..elements {
                    let index = (r * elements + e) as u32;
                    let source = if (index < prefix) != invert { &a } else { &b };
                    copy_element(out, e, source, e, esize);
                }
            }
            for (r, out) in staged.iter().enumerate().take(nreg) {
                state.set_zr(
                    ((u32::from(self.a) + r as u32) % 32) as u8,
                    ZReg::from_bytes(out),
                );
            }
        }

        /// FEAT_SME2 multi-vector ZIP/UZP over the two- and four-register classes.
        #[allow(clippy::needless_range_loop)]
        fn sme2_permute(self, state: &mut CpuState) {
            let op = if self.d & 1 != 0 {
                Sme2PermuteOp::Uzp
            } else {
                Sme2PermuteOp::Zip
            };
            let quad = self.d & 2 != 0;
            let nreg = self.nreg() as usize;
            let esize_bits = if quad { 128 } else { self.size.bits() };
            let vl = state.svl_bits();
            let esize = (esize_bits / 8) as usize;
            let elements = (vl / esize_bits) as usize;
            let mut staged = [[0u8; ZREG_BYTES]; 4];
            if nreg == 2 {
                let a = state.zr(self.b).to_bytes();
                let b = state.zr(self.c).to_bytes();
                let pairs = elements / 2;
                match op {
                    Sme2PermuteOp::Zip => {
                        for r in 0..2 {
                            let base = r * pairs;
                            for p in 0..pairs {
                                copy_element(&mut staged[r], 2 * p, &a, base + p, esize);
                                copy_element(&mut staged[r], 2 * p + 1, &b, base + p, esize);
                            }
                        }
                    }
                    Sme2PermuteOp::Uzp => {
                        for r in 0..2 {
                            let source = if r == 0 { &a } else { &b };
                            let base = r * pairs;
                            for p in 0..pairs {
                                copy_element(&mut staged[0], base + p, source, 2 * p, esize);
                                copy_element(&mut staged[1], base + p, source, 2 * p + 1, esize);
                            }
                        }
                    }
                }
            } else {
                let mut sources = [[0u8; ZREG_BYTES]; 4];
                for (r, source) in sources.iter_mut().enumerate() {
                    *source = state
                        .zr(((u32::from(self.b) + r as u32) % 32) as u8)
                        .to_bytes();
                }
                let quads = elements / 4;
                match op {
                    Sme2PermuteOp::Zip => {
                        for r in 0..4 {
                            let base = r * quads;
                            for q in 0..quads {
                                for k in 0..4 {
                                    copy_element(
                                        &mut staged[r],
                                        4 * q + k,
                                        &sources[k],
                                        base + q,
                                        esize,
                                    );
                                }
                            }
                        }
                    }
                    Sme2PermuteOp::Uzp => {
                        for r in 0..4 {
                            let base = r * quads;
                            for q in 0..quads {
                                for k in 0..4 {
                                    copy_element(
                                        &mut staged[k],
                                        base + q,
                                        &sources[r],
                                        4 * q + k,
                                        esize,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            for (r, out) in staged.iter().enumerate().take(nreg) {
                state.set_zr(
                    ((u32::from(self.a) + r as u32) % 32) as u8,
                    ZReg::from_bytes(out),
                );
            }
        }

        /// FEAT_SME2 saturating rounding shift-right-narrow over the two- and four-register
        /// classes and their interleaved forms.
        fn sme2_rshr(self, state: &mut CpuState) {
            let op = match self.d & 3 {
                0 => Sme2RshrOp::Sq,
                1 => Sme2RshrOp::SqU,
                _ => Sme2RshrOp::Uq,
            };
            let interleaved = self.d & 4 != 0;
            let nsrc = if self.d & 8 != 0 { 4usize } else { 2usize };
            let src = match (self.size, nsrc) {
                (SveSize::B, _) => SveSize::S,
                (SveSize::H, 2) => SveSize::S,
                _ => SveSize::D,
            };
            let sb = src.bytes() as usize;
            let db = self.size.bytes() as usize;
            let elements = (state.svl_bits() / src.bits()) as usize;
            let shift = u32::from(self.aux).max(1);
            let mut out = [0u8; ZREG_BYTES];
            for r in 0..nsrc {
                let source = state
                    .zr(((u32::from(self.b) + r as u32) % 32) as u8)
                    .to_bytes();
                for e in 0..elements {
                    let mut field = [0u8; 8];
                    field[..sb].copy_from_slice(&source[e * sb..e * sb + sb]);
                    let raw = u64::from_le_bytes(field);
                    let extended: u128 = match op {
                        Sme2RshrOp::Uq => (u128::from(raw) + (1u128 << (shift - 1))) >> shift,
                        Sme2RshrOp::Sq | Sme2RshrOp::SqU => {
                            let sign = 64 - src.bits();
                            let signed = ((raw << sign) as i64 >> sign) as i128;
                            let rounded = (signed + (1i128 << (shift - 1))) >> shift;
                            match op {
                                Sme2RshrOp::Sq => {
                                    u128::from(signed_sat_width(rounded, self.size.bits()))
                                }
                                _ => u128::from(unsigned_sat_width(rounded, self.size.bits())),
                            }
                        }
                    };
                    let value = match op {
                        Sme2RshrOp::Uq => unsigned_sat_width(extended as i128, self.size.bits()),
                        _ => extended as u64,
                    };
                    let index = if interleaved {
                        e * nsrc + r
                    } else {
                        r * elements + e
                    };
                    out[index * db..index * db + db].copy_from_slice(&value.to_le_bytes()[..db]);
                }
            }
            state.set_zr(self.a, ZReg::from_bytes(&out));
        }

        /// FEAT_SME2 multi-vector MOVA/MOVAZ between a group of ZA rows or tile slices and a
        /// group of Z registers.
        ///
        /// The geometry is the interpreter's (docs/SME.md section 2): the ZA storage is the
        /// fixed 64x64 byte square T0 addresses, row `r` at byte offset `r * ZA_ROW_BYTES`.
        /// The array forms move that whole row and walk `svl_bytes / nreg` rows per member;
        /// the tile forms move a slice of `ZA_ROWS >> esz` elements, which is the
        /// architectural slice at the 512-bit maximum SVL and the shape T0's `Slice` builds
        /// at every SVL. A horizontal slice is one contiguous 64-byte run inside a row and a
        /// vertical slice strides down the rows, so the former is four packed 16-byte moves
        /// and the latter one element move per slice element.
        ///
        /// `MOVAZ` additionally zeroes the source row or slice after the read, member by
        /// member, exactly in T0's order.
        fn sme2_mova_multi(self, state: &mut CpuState) {
            let to_vec = self.mova_to_vec();
            let zero_source = self.aux & 2 != 0;
            let array = self.mova_array();
            let vertical = self.aux & 16 != 0;
            let nreg = u32::from(self.nreg());
            let zr = u32::from(self.a);
            let ws = self.b;
            let tile = u32::from(self.c);
            let off = u32::from(self.d);
            let za_base = state.za.bytes.as_mut_ptr();
            if array {
                let vectors = state.svl_bits() / 8;
                let stride = vectors / nreg;
                let mut vector = (state.xr(ws) as u32).wrapping_add(off) % stride;
                for r in 0..nreg {
                    let reg = ((zr + r) % 32) as usize;
                    // SAFETY: `vector` is reduced modulo the live vector count, which is at
                    // most ZA_ROWS, so this addresses one whole 64-byte ZA row; the Z register
                    // is one of the 32 architectural registers.
                    unsafe {
                        let row = za_base.add(vector as usize * ZA_ROW_BYTES);
                        let reg_ptr = state.z[reg].words.as_mut_ptr() as *mut u8;
                        if to_vec {
                            let mut chunk = 0;
                            while chunk < ZA_ROW_BYTES {
                                store(reg_ptr.add(chunk), load(row.add(chunk)));
                                chunk += CHUNK_BYTES;
                            }
                            core::ptr::write_bytes(
                                reg_ptr.add(ZA_ROW_BYTES),
                                0,
                                ZREG_BYTES - ZA_ROW_BYTES,
                            );
                        } else {
                            let src = state.z[reg].words.as_ptr() as *const u8;
                            let mut chunk = 0;
                            while chunk < ZA_ROW_BYTES {
                                store(row.add(chunk), load(src.add(chunk)));
                                chunk += CHUNK_BYTES;
                            }
                        }
                        if to_vec && zero_source {
                            core::ptr::write_bytes(row, 0, ZA_ROW_BYTES);
                        }
                    }
                    if to_vec {
                        state.sync_v_from_z_reg(reg as u8);
                    }
                    vector += stride;
                }
                return;
            }
            let esz = self.mova_esz();
            let eb = 1usize << esz;
            // The interpreter counts the slices of the fixed 64-byte ZA square, so the tile
            // forms are SVL-invariant: the whole square is always addressable.
            let slices = (ZA_ROWS as u32) >> esz;
            let index = state.xr(ws) as u32;
            let start = if nreg == 1 {
                index.wrapping_add(off) % slices
            } else {
                (index - index % nreg).wrapping_add(off) % slices
            };
            // The interpreter's `Slice` always spans `ZA_ROWS >> esz` elements: the full
            // tile slice at the 512-bit maximum SVL, which is the layout T0 addresses.
            let elements = ((ZA_ROWS as u32) >> esz) as usize;
            let tiles = 1u32 << esz;
            for r in 0..nreg {
                let reg = ((zr + r) % 32) as usize;
                let slice = start + r;
                // A horizontal slice is the contiguous run of `elements * eb` bytes at the
                // start of row `tile + slice * tiles`; a vertical slice keeps its byte column
                // and strides down the rows by the tile count.
                let (base_row, row_stride, base_column) = if vertical {
                    (tile, tiles, slice * eb as u32)
                } else {
                    (tile + slice * tiles, 0, 0)
                };
                let z_ptr = state.z[reg].words.as_mut_ptr() as *mut u8;
                // `element_at` is one element's address; the slice geometry keeps
                // `row < ZA_ROWS` and `column + eb <= ZA_ROW_BYTES` for the shapes the
                // lifter accepts (the precheck rejects a group crossing the tile end), so the
                // element lies inside the ZA square, and the Z offset stays below 64.
                let element_at = |element: usize| -> *mut u8 {
                    let row = base_row + element as u32 * row_stride;
                    let column = if vertical {
                        base_column
                    } else {
                        element as u32 * eb as u32
                    };
                    // SAFETY: as stated above.
                    unsafe { za_base.add(row as usize * ZA_ROW_BYTES + column as usize) }
                };
                if to_vec {
                    for element in 0..elements {
                        // SAFETY: both sides address one whole `eb`-byte element.
                        unsafe {
                            move_element(element_at(element), z_ptr.add(element * eb), eb, true)
                        };
                    }
                    // SAFETY: the moves above wrote `elements * eb = 64` bytes; the rest of the
                    // 256-byte register is zeroed like the interpreter's fresh staging register.
                    unsafe {
                        core::ptr::write_bytes(
                            z_ptr.add(elements * eb),
                            0,
                            ZREG_BYTES - elements * eb,
                        );
                    }
                    state.sync_v_from_z_reg(reg as u8);
                    if zero_source {
                        for element in 0..elements {
                            // SAFETY: as the move above.
                            unsafe { core::ptr::write_bytes(element_at(element), 0, eb) };
                        }
                    }
                } else {
                    for element in 0..elements {
                        // SAFETY: as the to-vector move.
                        unsafe {
                            move_element(element_at(element), z_ptr.add(element * eb), eb, false)
                        };
                    }
                }
            }
        }

        /// FEAT_SME2 multi-vector integer dot products into ZA.
        ///
        /// Destination vector `r` is `(Wv + offs) MOD (SVL/8/nreg) + r * SVL/8/nreg`; the
        /// first source is `Z[(Zn + r) MOD 32]` and the second is either the single `Zm`
        /// or `Z[(Zm + r) MOD 32]`. The interpreter writes the live `svl_bytes` bytes of
        /// the destination row, which is a whole number of 16-byte chunks at every SVL, and
        /// one chunk of the destination needs only the same chunk of the two sources.
        fn sme2_dot(self, state: &mut CpuState) {
            let unsigned_n = self.aux & 1 != 0;
            let unsigned_m = self.aux & 2 != 0;
            let src_half = self.aux & 4 != 0;
            let multi = self.aux & 16 != 0;
            let nreg = u32::from(self.nreg());
            let dest_bytes = self.size.bytes() as usize;
            let bytes = state.svl_bytes() as usize;
            let stride = bytes as u32 / nreg;
            let mut vector = (state.xr(self.c) as u32).wrapping_add(u32::from(self.d)) % stride;
            for r in 0..nreg {
                let n = ((u32::from(self.a) + r) % 32) as usize;
                let m = if multi {
                    ((u32::from(self.b) + r) % 32) as usize
                } else {
                    usize::from(self.b)
                };
                let n_ptr = state.z[n].words.as_ptr() as *const u8;
                let m_ptr = state.z[m].words.as_ptr() as *const u8;
                // SAFETY: `vector` is reduced modulo the live vector count, which is at most
                // ZA_ROWS; the destination vector is the live `svl_bytes` prefix of that row
                // and the sources are 16-byte chunks below `svl_bytes <= ZREG_BYTES`.
                unsafe {
                    let row = state
                        .za
                        .bytes
                        .as_mut_ptr()
                        .add(vector as usize * ZA_ROW_BYTES);
                    let mut offset = 0;
                    while offset < bytes {
                        let a = load(n_ptr.add(offset));
                        let b = load(m_ptr.add(offset));
                        let acc = dot_chunk(unsigned_n, unsigned_m, src_half, dest_bytes, a, b);
                        let old = load(row.add(offset));
                        let sum = if dest_bytes == 8 {
                            _mm_add_epi64(old, acc)
                        } else {
                            _mm_add_epi32(old, acc)
                        };
                        store(row.add(offset), sum);
                        offset += CHUNK_BYTES;
                    }
                }
                vector += stride;
            }
        }

        /// FEAT_SME2 by-element (indexed) integer dot products, including the vertical
        /// SVDOT families.
        ///
        /// Member `r` of the two- or four-register group accumulates into ZA vector
        /// `(Wv + offs) MOD (SVL/8/nreg) + r * SVL/8/nreg`. For destination element `e` the
        /// indexed second source is the element group at `s = e - e MOD (128/dest_bits) +
        /// index` of the single `Zm`, so one group feeds every element of a 128-bit
        /// destination segment. The horizontal classes take their first operands from
        /// consecutive lanes of `Z[(Zn + r) MOD 32]`; the vertical classes take lane
        /// `count*e + r` of each `Z[(Zn + i) MOD 32]`. The accumulation wraps at the
        /// destination width exactly like the interpreter's 32- or 64-bit lane arithmetic.
        fn sme2_dot_indexed(self, state: &mut CpuState) {
            let unsigned_n = self.aux & 1 != 0;
            let unsigned_m = self.aux & 2 != 0;
            let src = if self.aux & 4 != 0 {
                SveSize::H
            } else {
                SveSize::B
            };
            let vertical = self.aux & 16 != 0;
            let index = usize::from((self.aux >> 5) & 3);
            let nreg = u32::from(self.nreg());
            let dest_bytes = self.size.bytes() as usize;
            let count = dest_bytes / src.bytes() as usize;
            let bytes = state.svl_bytes() as usize;
            let elements = bytes / dest_bytes;
            let per_segment = 128 / (dest_bytes * 8);
            let stride = bytes / nreg as usize;
            let mask = if dest_bytes == 8 {
                u64::MAX
            } else {
                (1u64 << (dest_bytes * 8)) - 1
            };
            let mut vector =
                ((state.xr(self.c) as u32).wrapping_add(u32::from(self.d)) as usize) % stride;
            let m = self.b as usize;
            for r in 0..nreg {
                let member = r as usize;
                for e in 0..elements {
                    let s = e - e % per_segment + index;
                    let mut sum = unsafe {
                        za_element(state.za.bytes.as_ptr(), vector, e * dest_bytes, dest_bytes)
                    };
                    for i in 0..count {
                        let a_reg = if vertical {
                            ((u32::from(self.a) + i as u32) % 32) as usize
                        } else {
                            ((u32::from(self.a) + r) % 32) as usize
                        };
                        let a_lane = if vertical {
                            count * e + member
                        } else {
                            count * e + i
                        };
                        let a = unsafe { source_element(&state.z[a_reg], a_lane, src, unsigned_n) };
                        let b =
                            unsafe { source_element(&state.z[m], count * s + i, src, unsigned_m) };
                        sum = sum.wrapping_add(a.wrapping_mul(b) as u64);
                    }
                    unsafe {
                        set_za_element(
                            state.za.bytes.as_mut_ptr(),
                            vector,
                            e * dest_bytes,
                            dest_bytes,
                            sum & mask,
                        );
                    }
                }
                vector += stride;
            }
        }
        /// FEAT_SME2 integer widening multiply-accumulate into a group of ZA array vectors.
        ///
        /// The destination group covers `wide` rows (two for the 16-bit-to-32-bit long
        /// classes, four for the long-long classes) starting at `(Wv + offs) MOD
        /// (SVL/8/nreg)`, aligned down to a multiple of the group width; member `r` of the
        /// register group advances by `SVL/8/nreg` rows. For group row `i` and destination
        /// element `e` the first source lane is `wide*e + i` of `Z[(Zn + r) MOD 32]`; the
        /// second source lane is the same lane of `Zm` (or `Z[(Zm + r) MOD 32]` in the
        /// multiple-vectors shape), except in the by-element shapes, where it is
        /// `wide*segmentbase + index` of every 128-bit segment of the one `Zm` register.
        /// Products are widened to the destination width and accumulated modulo that width,
        /// exactly like the interpreter's 32- or 64-bit wrapping arithmetic.
        fn sme2_widen_mac(self, state: &mut CpuState) {
            let unsigned_n = self.aux & 1 != 0;
            let unsigned_m = self.aux & 2 != 0;
            let subtract = self.aux & 4 != 0;
            let multi = self.aux & 8 != 0;
            let indexed = self.aux & 16 != 0;
            let src = if self.aux & 0x20 != 0 {
                SveSize::B
            } else {
                SveSize::H
            };
            let index = usize::from((self.aux >> 8) & 0xf);
            let nreg = u32::from(self.nreg());
            let dest_bytes = self.size.bytes() as usize;
            let src_bytes = src.bytes() as usize;
            let wide = dest_bytes / src_bytes;
            let bytes = state.svl_bytes() as usize;
            let elements = bytes / dest_bytes;
            let stride = bytes / nreg as usize;
            let mask = if dest_bytes == 8 {
                u64::MAX
            } else {
                (1u64 << (dest_bytes * 8)) - 1
            };
            let mut vector =
                ((state.xr(self.c) as u32).wrapping_add(u32::from(self.d)) as usize) % stride;
            // The group is aligned down to a whole number of destination vectors.
            vector -= vector % wide;
            let per_segment = 128 / (dest_bytes * 8);
            let m = self.b as usize;
            for r in 0..nreg {
                let n = ((u32::from(self.a) + r) % 32) as usize;
                let m_reg = if multi {
                    ((u32::from(self.b) + r) % 32) as usize
                } else {
                    m
                };
                for i in 0..wide {
                    let row = vector + i;
                    for e in 0..elements {
                        let lane = wide * e + i;
                        let b_lane = if indexed {
                            let segment = e - e % per_segment;
                            wide * segment + index
                        } else {
                            lane
                        };
                        let acc = unsafe {
                            za_element(state.za.bytes.as_ptr(), row, e * dest_bytes, dest_bytes)
                        };
                        let a = unsafe { source_element(&state.z[n], lane, src, unsigned_n) };
                        let b = unsafe { source_element(&state.z[m_reg], b_lane, src, unsigned_m) };
                        let product = a.wrapping_mul(b) as u64;
                        let value = if subtract {
                            acc.wrapping_sub(product)
                        } else {
                            acc.wrapping_add(product)
                        };
                        unsafe {
                            set_za_element(
                                state.za.bytes.as_mut_ptr(),
                                row,
                                e * dest_bytes,
                                dest_bytes,
                                value & mask,
                            );
                        }
                    }
                }
                vector += stride;
            }
        }

        /// Multi-vector predicate-as-counter LD1/ST1/LDNT1/STNT1, consecutive and strided.
        ///
        /// The precheck proved that the counter expansion makes every slot of the group
        /// active, so the access is exactly the contiguous `nregs * VL`-byte range starting at
        /// the effective address, and the page probe before the step (when the region has a
        /// guard) proved that range accessible. The destination register of member `r` is
        /// `(Zt + r * stride) MOD 32`. Loads replace the whole register with the live VL
        /// prefix zero-padded above it, exactly like the interpreter's fresh staging register;
        /// stores copy the live prefix out.
        fn ldst_counter(self, state: &mut CpuState, guest: *mut u8) {
            let zt = u32::from(self.a);
            let nregs = u32::from(self.nreg());
            let stride = u32::from(self.stride());
            let store = self.counter_store();
            let vl_bytes = state.vl_bytes() as usize;
            let (ea, _) = self.counter_range(state);
            for r in 0..nregs {
                let reg = ((zt + r * stride) % 32) as usize;
                let address = ea.wrapping_add(u64::from(r) * vl_bytes as u64);
                // SAFETY: the generated code's guest base maps every address the region may
                // touch, and the guard probe before the step proved this range accessible.
                let ptr = unsafe { guest_pointer(guest, address) };
                let z = state.z[reg].words.as_mut_ptr() as *mut u8;
                if store {
                    // SAFETY: both ranges are vl_bytes long, the guest range was probed and
                    // the Z register image is a separate CpuState field.
                    unsafe { core::ptr::copy_nonoverlapping(z, ptr, vl_bytes) };
                } else {
                    // SAFETY: as the store above; zeroing the full register reproduces the
                    // interpreter's staged all-zero register.
                    unsafe {
                        core::ptr::write_bytes(z, 0, ZREG_BYTES);
                        core::ptr::copy_nonoverlapping(ptr, z, vl_bytes);
                    }
                    state.sync_v_from_z_reg(reg as u8);
                }
            }
        }
    }

    /// Translates one guest address through the region's base.
    ///
    /// # Safety
    ///
    /// `guest` is null for a true identity mapping, or the base of the region's guest mapping;
    /// the resulting pointer must be valid for the access the caller makes.
    #[inline]
    unsafe fn guest_pointer(guest: *mut u8, address: u64) -> *mut u8 {
        if guest.is_null() {
            address as usize as *mut u8
        } else {
            // SAFETY: the caller guarantees the address is inside the mapping.
            unsafe { guest.add(address as usize) }
        }
    }

    /// The exact 32-bit products of two 16-bit vectors, as (low halves, high halves).
    ///
    /// `_mm_mullo_epi16` is the low 16 bits of every product whatever the signedness; the
    /// high half is the signed or unsigned high multiply. A mixed-sign pair needs one bias:
    /// treating an unsigned lane as signed subtracts 2^16 from it, so the signed high product
    /// is short by the other operand for every lane whose top bit is set.
    unsafe fn products16(
        unsigned_n: bool,
        unsigned_m: bool,
        a: __m128i,
        b: __m128i,
    ) -> (__m128i, __m128i) {
        let low = unsafe { _mm_mullo_epi16(a, b) };
        let high = if !unsigned_n && !unsigned_m {
            unsafe { _mm_mulhi_epi16(a, b) }
        } else if unsigned_n && unsigned_m {
            unsafe { _mm_mulhi_epu16(a, b) }
        } else if unsigned_m {
            let top_bit = unsafe { _mm_srai_epi16(b, 15) };
            unsafe { _mm_add_epi16(_mm_mulhi_epi16(a, b), _mm_and_si128(a, top_bit)) }
        } else {
            let top_bit = unsafe { _mm_srai_epi16(a, 15) };
            unsafe { _mm_add_epi16(_mm_mulhi_epi16(a, b), _mm_and_si128(b, top_bit)) }
        };
        (low, high)
    }

    /// Sums the four exact 32-bit products of one 64-bit destination lane into both 64-bit
    /// lanes of the result.
    ///
    /// The products are sign-extended when either source is signed and zero-extended when
    /// both are unsigned; either way the extension is exact, because a product of two 16-bit
    /// lanes is at most 2^30 and a mixed-sign or unsigned one is below 2^32.
    unsafe fn sum_products64(four: __m128i, signed: bool) -> __m128i {
        let (low, high) = if signed {
            let sign = unsafe { _mm_srai_epi32(four, 31) };
            (unsafe { _mm_unpacklo_epi32(four, sign) }, unsafe {
                _mm_unpackhi_epi32(four, sign)
            })
        } else {
            let zero = unsafe { _mm_setzero_si128() };
            (unsafe { _mm_unpacklo_epi32(four, zero) }, unsafe {
                _mm_unpackhi_epi32(four, zero)
            })
        };
        let pairs = unsafe { _mm_add_epi64(low, high) };
        // Each 64-bit lane now holds one pair sum; swapping the halves and adding gives all
        // four products in both lanes. Four products of two 16-bit values fit in 64 bits.
        unsafe { _mm_add_epi64(pairs, _mm_shuffle_epi32::<0x4E>(pairs)) }
    }

    /// One 16-byte chunk of an integer dot product into ZA.
    ///
    /// The source lanes of destination element `e` start at the same byte offset as the
    /// element itself, because the dot length times the source width is the destination
    /// width. `dest_bytes` is 4 for the `.S` destination (four 4-way byte dots or two
    /// 2-way halfword dots per chunk) and 8 for the 4-way `.H` to `.D` form (two dots per
    /// chunk). Each destination element of the result lands in its own lane, ready for a
    /// single packed add into ZA at the destination width.
    unsafe fn dot_chunk(
        unsigned_n: bool,
        unsigned_m: bool,
        src_half: bool,
        dest_bytes: usize,
        a: __m128i,
        b: __m128i,
    ) -> __m128i {
        if !src_half {
            // 8-bit sources: extend to 16-bit lanes (the fill is the sign mask or zero, and
            // an unsigned byte is a positive halfword) and let PMADDWD sum the two adjacent
            // products that belong to one destination element. Four products of two bytes
            // cannot overflow the 32-bit lane.
            let zero = unsafe { _mm_setzero_si128() };
            let fill_a = if unsigned_n {
                zero
            } else {
                unsafe { _mm_cmpgt_epi8(zero, a) }
            };
            let fill_b = if unsigned_m {
                zero
            } else {
                unsafe { _mm_cmpgt_epi8(zero, b) }
            };
            let low = unsafe {
                _mm_madd_epi16(_mm_unpacklo_epi8(a, fill_a), _mm_unpacklo_epi8(b, fill_b))
            };
            let high = unsafe {
                _mm_madd_epi16(_mm_unpackhi_epi8(a, fill_a), _mm_unpackhi_epi8(b, fill_b))
            };
            // Each lane holds a pair sum; add the neighbour so lane 0 of each pair of lanes
            // holds all four products of one destination element.
            let low = unsafe { _mm_add_epi32(low, _mm_shuffle_epi32::<0xB1>(low)) };
            let high = unsafe { _mm_add_epi32(high, _mm_shuffle_epi32::<0xB1>(high)) };
            return unsafe { to_i32(_mm_shuffle_ps::<0x88>(as_ps(low), as_ps(high))) };
        }
        let (product_low, product_high) = unsafe { products16(unsigned_n, unsigned_m, a, b) };
        // Interleaving a low and a high half reconstructs the exact 32-bit product.
        let low = unsafe { _mm_unpacklo_epi16(product_low, product_high) };
        let high = unsafe { _mm_unpackhi_epi16(product_low, product_high) };
        if dest_bytes == 4 {
            // 2-way: two products per destination element, wrapping at the architectural
            // 32-bit destination width.
            let low = unsafe { _mm_add_epi32(low, _mm_shuffle_epi32::<0xB1>(low)) };
            let high = unsafe { _mm_add_epi32(high, _mm_shuffle_epi32::<0xB1>(high)) };
            return unsafe { to_i32(_mm_shuffle_ps::<0x88>(as_ps(low), as_ps(high))) };
        }
        // The largest product of two 16-bit lanes is 2^30, so every product fits a signed
        // 32-bit lane exactly and the 64-bit sum needs no correction.
        let signed = !(unsigned_n && unsigned_m);
        let low = unsafe { sum_products64(low, signed) };
        let high = unsafe { sum_products64(high, signed) };
        unsafe { _mm_unpacklo_epi64(low, high) }
    }

    /// One element of the ZA square, zero-extended little-endian.
    ///
    /// # Safety
    ///
    /// `za` must address at least `row * ZA_ROW_BYTES + column + bytes` readable bytes.
    unsafe fn za_element(za: *const u8, row: usize, column: usize, bytes: usize) -> u64 {
        let at = unsafe { za.add(row * ZA_ROW_BYTES + column) };
        // SAFETY: the caller guarantees the range; the loads are unaligned because a ZA
        // element can start at any byte column.
        if bytes == 8 {
            u64::from_le(unsafe { core::ptr::read_unaligned(at as *const u64) })
        } else {
            u64::from(u32::from_le(unsafe {
                core::ptr::read_unaligned(at as *const u32)
            }))
        }
    }

    /// Writes one ZA element from its low `bytes` of `value`.
    ///
    /// # Safety
    ///
    /// `za` must address at least `row * ZA_ROW_BYTES + column + bytes` writable bytes.
    unsafe fn set_za_element(za: *mut u8, row: usize, column: usize, bytes: usize, value: u64) {
        let at = unsafe { za.add(row * ZA_ROW_BYTES + column) };
        // SAFETY: the caller guarantees the range; the stores are unaligned for the same
        // reason as the loads above.
        if bytes == 8 {
            unsafe { core::ptr::write_unaligned(at as *mut u64, value.to_le()) };
        } else {
            unsafe { core::ptr::write_unaligned(at as *mut u32, (value as u32).to_le()) };
        }
    }

    /// One source element of a Z register, sign- or zero-extended to 64 bits.
    ///
    /// # Safety
    ///
    /// The lane must lie inside the 256-byte register image.
    unsafe fn source_element(z: &ZReg, lane: usize, src: SveSize, unsigned: bool) -> i64 {
        let base = z.words.as_ptr() as *const u8;
        if src == SveSize::B {
            // SAFETY: the caller keeps the lane inside the register image.
            let raw = unsafe { core::ptr::read(base.add(lane)) };
            if unsigned {
                i64::from(raw)
            } else {
                i64::from(raw as i8)
            }
        } else {
            // SAFETY: as the byte lane above; the register stores the architectural little
            // endian halfword order.
            let low = unsafe { core::ptr::read(base.add(lane * 2)) };
            // SAFETY: as above.
            let high = unsafe { core::ptr::read(base.add(lane * 2 + 1)) };
            let raw = u16::from(low) | (u16::from(high) << 8);
            if unsigned {
                i64::from(raw)
            } else {
                i64::from(raw as i16)
            }
        }
    }

    /// Moves one slice element between the ZA square and a Z register.
    ///
    /// # Safety
    ///
    /// `za` must address `bytes` readable and writable bytes inside the ZA square and `z`
    /// `bytes` readable and writable bytes inside one of the 32 architectural Z registers.
    #[inline]
    unsafe fn move_element(za: *mut u8, z: *mut u8, bytes: usize, from_za: bool) {
        // SAFETY: the caller guarantees both ranges are valid and non-overlapping (ZA and Z
        // are separate CpuState fields) and `copy_nonoverlapping` is used with that invariant.
        unsafe {
            if from_za {
                core::ptr::copy_nonoverlapping(za, z, bytes);
            } else {
                core::ptr::copy_nonoverlapping(z as *const u8, za, bytes);
            }
        }
    }

    /// Copies one element between two Z-register byte images.
    fn copy_element(
        dst: &mut [u8; ZREG_BYTES],
        dst_index: usize,
        src: &[u8; ZREG_BYTES],
        src_index: usize,
        esize: usize,
    ) {
        let d = dst_index * esize;
        let s = src_index * esize;
        dst[d..d + esize].copy_from_slice(&src[s..s + esize]);
    }

    /// The architectural CounterToPredicate expansion to a consumer-element prefix.
    fn counter_prefix(png: u16, vl_bits: u32, esize_bits: u32, width_bits: u32) -> (u32, bool) {
        let low = png & 0xf;
        if low == 0 {
            return (0, false);
        }
        let pl = vl_bits / 8;
        let maxbit = 31 - (pl * 4).leading_zeros();
        let cesize_log2 = low.trailing_zeros();
        let cesize = 8u32 << cesize_log2;
        let sel = cesize_log2 + 1;
        let count = (u32::from(png) >> sel) & ((1u32 << (maxbit - sel + 1)) - 1);
        let invert = png & 0x8000 != 0;
        let span = count * cesize;
        let mut prefix = span / esize_bits + u32::from(!span.is_multiple_of(esize_bits));
        let max_elements = width_bits * 8 / esize_bits;
        if prefix > max_elements {
            prefix = max_elements;
        }
        (prefix, invert)
    }

    /// Saturates a signed value to an unsigned narrow width.
    fn unsigned_sat_width(value: i128, bits: u32) -> u64 {
        let max = (1i128 << bits) - 1;
        value.clamp(0, max) as u64
    }

    /// Saturates a signed value to a signed narrow width.
    fn signed_sat_width(value: i128, bits: u32) -> u64 {
        let min = -(1i128 << (bits - 1));
        let max = (1i128 << (bits - 1)) - 1;
        let clamped = value.clamp(min, max) as i64 as u64;
        if bits == 64 {
            clamped
        } else {
            clamped & ((1u64 << bits) - 1)
        }
    }

    /// One packed integer binary operation at the requested lane width.
    unsafe fn int_bin(kind: Kind, size: SveSize, a: __m128i, b: __m128i) -> __m128i {
        if matches!(
            kind,
            Kind::PredSmax | Kind::PredSmin | Kind::PredUmax | Kind::PredUmin
        ) {
            return unsafe { int_minmax(kind, size, a, b) };
        }
        if kind == Kind::PredMul {
            return unsafe { int_mul(size, a, b) };
        }
        match (kind, size) {
            (Kind::Add, SveSize::B) | (Kind::PredAdd, SveSize::B) => unsafe { _mm_add_epi8(a, b) },
            (Kind::Add, SveSize::H) | (Kind::PredAdd, SveSize::H) => unsafe { _mm_add_epi16(a, b) },
            (Kind::Add, SveSize::S) | (Kind::PredAdd, SveSize::S) => unsafe { _mm_add_epi32(a, b) },
            (Kind::Add, SveSize::D) | (Kind::PredAdd, SveSize::D) => unsafe { _mm_add_epi64(a, b) },
            (Kind::Sub, SveSize::B) | (Kind::PredSub, SveSize::B) => unsafe { _mm_sub_epi8(a, b) },
            (Kind::Sub, SveSize::H) | (Kind::PredSub, SveSize::H) => unsafe { _mm_sub_epi16(a, b) },
            (Kind::Sub, SveSize::S) | (Kind::PredSub, SveSize::S) => unsafe { _mm_sub_epi32(a, b) },
            (Kind::Sub, SveSize::D) | (Kind::PredSub, SveSize::D) => unsafe { _mm_sub_epi64(a, b) },
            (Kind::PredAnd, _) => unsafe { _mm_and_si128(a, b) },
            (Kind::PredOrr, _) => unsafe { _mm_or_si128(a, b) },
            (Kind::PredEor, _) => unsafe { _mm_xor_si128(a, b) },
            _ => a,
        }
    }

    /// mask ? a : b, with an all-ones lane selecting a.
    #[inline]
    unsafe fn select(mask: __m128i, a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b)) }
    }

    #[inline]
    unsafe fn not(value: __m128i) -> __m128i {
        unsafe { _mm_xor_si128(value, _mm_set1_epi8(-1)) }
    }

    /// Element-wise low-half multiply at the requested lane width.
    ///
    /// SSE2 has a packed 16-bit multiply and a 32x32->64 multiply but no 32-bit or 64-bit
    /// low-half form, so .S is the even/odd pmuludq pair and .D falls back to two scalar
    /// products per chunk.
    unsafe fn int_mul(size: SveSize, a: __m128i, b: __m128i) -> __m128i {
        match size {
            SveSize::B => {
                // Each 16-bit lane holds two independent bytes. The even bytes multiply in
                // the low byte and the odd bytes are shifted down, multiplied and shifted
                // back, so no product crosses an element boundary.
                let low = unsafe { _mm_set1_epi16(0x00ff) };
                let even = unsafe { _mm_mullo_epi16(_mm_and_si128(a, low), _mm_and_si128(b, low)) };
                let odd =
                    unsafe { _mm_mullo_epi16(_mm_srli_epi16::<8>(a), _mm_srli_epi16::<8>(b)) };
                unsafe { _mm_or_si128(_mm_and_si128(even, low), _mm_slli_epi16::<8>(odd)) }
            }
            SveSize::H => unsafe { _mm_mullo_epi16(a, b) },
            SveSize::S => unsafe {
                let low = _mm_mul_epu32(a, b);
                let high = _mm_mul_epu32(_mm_srli_epi64::<32>(a), _mm_srli_epi64::<32>(b));
                _mm_unpacklo_epi64(_mm_unpacklo_epi32(low, high), _mm_unpackhi_epi32(low, high))
            },
            SveSize::D => unsafe {
                let mut left = [0u64; 2];
                let mut right = [0u64; 2];
                let mut out = [0u64; 2];
                _mm_storeu_si128(left.as_mut_ptr().cast(), a);
                _mm_storeu_si128(right.as_mut_ptr().cast(), b);
                out[0] = left[0].wrapping_mul(right[0]);
                out[1] = left[1].wrapping_mul(right[1]);
                _mm_loadu_si128(out.as_ptr().cast())
            },
        }
    }

    /// Element-wise signed/unsigned minimum and maximum; the caller blends the merge mask.
    unsafe fn int_minmax(kind: Kind, size: SveSize, a: __m128i, b: __m128i) -> __m128i {
        let signed = matches!(kind, Kind::PredSmax | Kind::PredSmin);
        let maximum = matches!(kind, Kind::PredSmax | Kind::PredUmax);
        if size == SveSize::D {
            let mut left = [0u64; 2];
            let mut right = [0u64; 2];
            let mut out = [0u64; 2];
            unsafe {
                _mm_storeu_si128(left.as_mut_ptr().cast(), a);
                _mm_storeu_si128(right.as_mut_ptr().cast(), b);
            }
            for lane in 0..2 {
                let (x, y) = (left[lane], right[lane]);
                out[lane] = if signed {
                    let (sx, sy) = (x as i64, y as i64);
                    if (maximum && sx >= sy) || (!maximum && sx <= sy) {
                        x
                    } else {
                        y
                    }
                } else if (maximum && x >= y) || (!maximum && x <= y) {
                    x
                } else {
                    y
                };
            }
            return unsafe { _mm_loadu_si128(out.as_ptr().cast()) };
        }
        match (size, signed, maximum) {
            (SveSize::B, false, true) => unsafe { _mm_max_epu8(a, b) },
            (SveSize::B, false, false) => unsafe { _mm_min_epu8(a, b) },
            (SveSize::B, true, true) => unsafe { select(_mm_cmpgt_epi8(a, b), a, b) },
            (SveSize::B, true, false) => unsafe { select(_mm_cmpgt_epi8(a, b), b, a) },
            (SveSize::H, true, true) => unsafe { _mm_max_epi16(a, b) },
            (SveSize::H, true, false) => unsafe { _mm_min_epi16(a, b) },
            (SveSize::H, false, _) => {
                // Flip the sign bit so the signed compare orders unsigned lanes.
                let sign = unsafe { _mm_set1_epi16(i16::MIN) };
                let greater =
                    unsafe { _mm_cmpgt_epi16(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)) };
                unsafe {
                    if maximum {
                        select(greater, a, b)
                    } else {
                        select(greater, b, a)
                    }
                }
            }
            (SveSize::S, true, true) => unsafe { select(_mm_cmpgt_epi32(a, b), a, b) },
            (SveSize::S, true, false) => unsafe { select(_mm_cmpgt_epi32(a, b), b, a) },
            (SveSize::S, false, _) => {
                let sign = unsafe { _mm_set1_epi32(i32::MIN) };
                let greater =
                    unsafe { _mm_cmpgt_epi32(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign)) };
                unsafe {
                    if maximum {
                        select(greater, a, b)
                    } else {
                        select(greater, b, a)
                    }
                }
            }
            _ => a,
        }
    }

    /// Element-wise compare returning an all-ones lane per matching element.
    unsafe fn int_cmp(kind: Kind, size: SveSize, a: __m128i, b: __m128i) -> __m128i {
        if size == SveSize::D {
            let mut left = [0u64; 2];
            let mut right = [0u64; 2];
            let mut out = [0u64; 2];
            unsafe {
                _mm_storeu_si128(left.as_mut_ptr().cast(), a);
                _mm_storeu_si128(right.as_mut_ptr().cast(), b);
            }
            for lane in 0..2 {
                let hit = match kind {
                    Kind::CmpEq => left[lane] == right[lane],
                    Kind::CmpGt => (left[lane] as i64) > (right[lane] as i64),
                    _ => (left[lane] as i64) >= (right[lane] as i64),
                };
                out[lane] = if hit { u64::MAX } else { 0 };
            }
            return unsafe { _mm_loadu_si128(out.as_ptr().cast()) };
        }
        match (size, kind) {
            (SveSize::B, Kind::CmpEq) => unsafe { _mm_cmpeq_epi8(a, b) },
            (SveSize::B, Kind::CmpGt) => unsafe { _mm_cmpgt_epi8(a, b) },
            (SveSize::B, _) => unsafe { not(_mm_cmpgt_epi8(b, a)) },
            (SveSize::H, Kind::CmpEq) => unsafe { _mm_cmpeq_epi16(a, b) },
            (SveSize::H, Kind::CmpGt) => unsafe { _mm_cmpgt_epi16(a, b) },
            (SveSize::H, _) => unsafe { not(_mm_cmpgt_epi16(b, a)) },
            (SveSize::S, Kind::CmpEq) => unsafe { _mm_cmpeq_epi32(a, b) },
            (SveSize::S, Kind::CmpGt) => unsafe { _mm_cmpgt_epi32(a, b) },
            _ => unsafe { not(_mm_cmpgt_epi32(b, a)) },
        }
    }

    /// Element-wise LSL/LSR/ASR by a constant amount.
    ///
    /// The shift count is a runtime value in the descriptor, so the variable-count SSE2
    /// shifts are used. A logical/arithmetic right shift by exactly the element width is
    /// handled explicitly: all bits leave the element (LSR gives zero, ASR gives the sign
    /// fill), which also covers the 64-bit ASR that SSE2 does not provide.
    unsafe fn shift_chunk(
        size: SveSize,
        operation: Sve2ShiftKind,
        shift: u8,
        value: __m128i,
    ) -> __m128i {
        let bits = size.bytes() * 8;
        if operation != Sve2ShiftKind::Lsl && shift == bits as u8 {
            if operation == Sve2ShiftKind::Lsr {
                return unsafe { _mm_setzero_si128() };
            }
            return unsafe {
                match size {
                    SveSize::H => _mm_srai_epi16::<15>(value),
                    SveSize::S => _mm_srai_epi32::<31>(value),
                    _ => {
                        let mut lanes = [0u64; 2];
                        let mut out = [0u64; 2];
                        _mm_storeu_si128(lanes.as_mut_ptr().cast(), value);
                        out[0] = if (lanes[0] as i64) < 0 { u64::MAX } else { 0 };
                        out[1] = if (lanes[1] as i64) < 0 { u64::MAX } else { 0 };
                        _mm_loadu_si128(out.as_ptr().cast())
                    }
                }
            };
        }
        let count = unsafe { _mm_cvtsi32_si128(i32::from(shift)) };
        unsafe {
            match (size, operation) {
                (SveSize::H, Sve2ShiftKind::Lsl) => _mm_sll_epi16(value, count),
                (SveSize::H, Sve2ShiftKind::Lsr) => _mm_srl_epi16(value, count),
                (SveSize::H, Sve2ShiftKind::Asr) => _mm_sra_epi16(value, count),
                (SveSize::S, Sve2ShiftKind::Lsl) => _mm_sll_epi32(value, count),
                (SveSize::S, Sve2ShiftKind::Lsr) => _mm_srl_epi32(value, count),
                (SveSize::S, Sve2ShiftKind::Asr) => _mm_sra_epi32(value, count),
                (SveSize::D, Sve2ShiftKind::Lsl) => _mm_sll_epi64(value, count),
                (SveSize::D, Sve2ShiftKind::Asr) => {
                    let mut lanes = [0u64; 2];
                    let mut out = [0u64; 2];
                    _mm_storeu_si128(lanes.as_mut_ptr().cast(), value);
                    for lane in 0..2 {
                        out[lane] = ((lanes[lane] as i64) >> shift) as u64;
                    }
                    _mm_loadu_si128(out.as_ptr().cast())
                }
                (SveSize::D, _) => _mm_srl_epi64(value, count),
                (SveSize::B, _) => value,
            }
        }
    }

    /// One element of a 16-byte chunk as a zero-extended scalar.
    #[inline]
    fn lane_bytes(bytes: &[u8; CHUNK_BYTES], element: usize, index: usize) -> u64 {
        let mut value = 0u64;
        for byte in 0..element {
            value |= u64::from(bytes[index * element + byte]) << (8 * byte);
        }
        value
    }

    /// Broadcasts a scalar to every lane of a packed chunk at the requested element width.
    #[inline]
    fn broadcast(size: SveSize, scalar: u64) -> __m128i {
        match size {
            SveSize::B => unsafe { _mm_set1_epi8(scalar as i8) },
            SveSize::H => unsafe { _mm_set1_epi16(scalar as i16) },
            SveSize::S => unsafe { _mm_set1_epi32(scalar as i32) },
            SveSize::D => unsafe { _mm_set1_epi64x(scalar as i64) },
        }
    }

    /// The architectural PredTest(Ones, result, esize) NZCV update of CMPEQ/CMPGT/CMPGE.
    ///
    /// Only the elements the governing predicate selected take part: N comes from the first
    /// active result bit, C from the last, Z from any set active bit, and V is always 0. An
    /// empty governing predicate leaves N=0, Z=1, C=1.
    fn compare_flags(
        state: &mut CpuState,
        pred: &[u64; 4],
        result: &[u64; 4],
        element: usize,
        vl: usize,
    ) {
        let bit = |words: &[u64; 4], lane: usize| {
            let index = lane * element;
            (words[index / 64] >> (index % 64)) & 1 != 0
        };
        let count = vl / element;
        let mut n = false;
        for lane in 0..count {
            if bit(pred, lane) {
                n = bit(result, lane);
                break;
            }
        }
        let mut z = true;
        for lane in 0..count {
            if bit(pred, lane) && bit(result, lane) {
                z = false;
                break;
            }
        }
        let mut c = true;
        for lane in (0..count).rev() {
            if bit(pred, lane) {
                c = !bit(result, lane);
                break;
            }
        }
        state.set_flags(n, z, c, false);
    }

    /// Reinterprets a packed integer / single-precision / double-precision vector.
    ///
    /// The cast intrinsics carry the `sse2` target feature, which is part of the x86-64
    /// baseline, so these wrappers are safe on every host this backend supports.
    #[inline]
    unsafe fn as_ps(value: __m128i) -> __m128 {
        unsafe { _mm_castsi128_ps(value) }
    }

    #[inline]
    unsafe fn as_pd(value: __m128i) -> __m128d {
        unsafe { _mm_castsi128_pd(value) }
    }

    #[inline]
    unsafe fn to_i32(value: __m128) -> __m128i {
        unsafe { _mm_castps_si128(value) }
    }

    #[inline]
    unsafe fn to_i64(value: __m128d) -> __m128i {
        unsafe { _mm_castpd_si128(value) }
    }

    /// The four binary32 lanes of a packed value, bit for bit.
    #[inline]
    fn lanes_f32(value: __m128) -> [u32; 4] {
        let mut lanes = [0u32; 4];
        unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast(), _mm_castps_si128(value)) };
        lanes
    }

    /// The two binary64 lanes of a packed value, bit for bit.
    #[inline]
    fn lanes_f64(value: __m128d) -> [u64; 2] {
        let mut lanes = [0u64; 2];
        unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast(), _mm_castpd_si128(value)) };
        lanes
    }

    #[inline]
    fn f32_lanes_to_vector(lanes: [u32; 4]) -> __m128i {
        unsafe { _mm_loadu_si128(lanes.as_ptr().cast()) }
    }

    #[inline]
    fn f64_lanes_to_vector(lanes: [u64; 2]) -> __m128i {
        unsafe { _mm_loadu_si128(lanes.as_ptr().cast()) }
    }

    /// One packed floating-point binary operation with the architecture's NaN repair.
    ///
    /// The host result is exact for the default environment whenever no lane is a NaN; a lane
    /// whose result is a NaN is replaced by the architectural FPProcessNaNs result, which
    /// fixes both the invalid-operation default NaN (the host's is negative, AArch64's is
    /// positive) and the signalling-NaN priority.
    unsafe fn fp_bin(op: FpKind, size: SveSize, a: __m128i, b: __m128i) -> __m128i {
        if size == SveSize::S {
            let a = unsafe { as_ps(a) };
            let b = unsafe { as_ps(b) };
            let result = match op {
                FpKind::Add => unsafe { _mm_add_ps(a, b) },
                FpKind::Sub => unsafe { _mm_sub_ps(a, b) },
                FpKind::Mul => unsafe { _mm_mul_ps(a, b) },
                FpKind::Div => unsafe { _mm_div_ps(a, b) },
            };
            if unsafe { _mm_movemask_ps(_mm_cmpunord_ps(result, result)) } == 0 {
                return unsafe { to_i32(result) };
            }
            let values = lanes_f32(result);
            let left = lanes_f32(a);
            let right = lanes_f32(b);
            let mut fixed = values;
            for lane in 0..4 {
                if is_nan(u64::from(values[lane]), F32_FMT) {
                    fixed[lane] =
                        nan2(u64::from(left[lane]), u64::from(right[lane]), F32_FMT) as u32;
                }
            }
            return f32_lanes_to_vector(fixed);
        }
        let a = unsafe { as_pd(a) };
        let b = unsafe { as_pd(b) };
        let result = match op {
            FpKind::Add => unsafe { _mm_add_pd(a, b) },
            FpKind::Sub => unsafe { _mm_sub_pd(a, b) },
            FpKind::Mul => unsafe { _mm_mul_pd(a, b) },
            FpKind::Div => unsafe { _mm_div_pd(a, b) },
        };
        if unsafe { _mm_movemask_pd(_mm_cmpunord_pd(result, result)) } == 0 {
            return unsafe { to_i64(result) };
        }
        let values = lanes_f64(result);
        let left = lanes_f64(a);
        let right = lanes_f64(b);
        let mut fixed = values;
        for lane in 0..2 {
            if is_nan(values[lane], F64_FMT) {
                fixed[lane] = nan2(left[lane], right[lane], F64_FMT);
            }
        }
        f64_lanes_to_vector(fixed)
    }

    /// FMLA/FMLS on one chunk: old + za * zm or old - za * zm, fused.
    unsafe fn fp_fma_chunk(
        size: SveSize,
        old: __m128i,
        a: __m128i,
        b: __m128i,
        sub: bool,
    ) -> __m128i {
        if size == SveSize::S {
            let old = unsafe { as_ps(old) };
            let a = unsafe { as_ps(a) };
            let b = unsafe { as_ps(b) };
            let result = unsafe { fma_ps(old, a, b, sub) };
            if unsafe { _mm_movemask_ps(_mm_cmpunord_ps(result, result)) } == 0 {
                return unsafe { to_i32(result) };
            }
            let values = lanes_f32(result);
            let left = lanes_f32(a);
            let right = lanes_f32(b);
            let addend = lanes_f32(old);
            let mut fixed = values;
            for lane in 0..4 {
                if is_nan(u64::from(values[lane]), F32_FMT) {
                    let mut left_bits = u64::from(left[lane]);
                    if sub {
                        left_bits ^= F32_SIGN;
                    }
                    fixed[lane] = nan3(
                        left_bits,
                        u64::from(right[lane]),
                        u64::from(addend[lane]),
                        F32_FMT,
                    ) as u32;
                }
            }
            return f32_lanes_to_vector(fixed);
        }
        let old = unsafe { as_pd(old) };
        let a = unsafe { as_pd(a) };
        let b = unsafe { as_pd(b) };
        let result = unsafe { fma_pd(old, a, b, sub) };
        if unsafe { _mm_movemask_pd(_mm_cmpunord_pd(result, result)) } == 0 {
            return unsafe { to_i64(result) };
        }
        let values = lanes_f64(result);
        let left = lanes_f64(a);
        let right = lanes_f64(b);
        let addend = lanes_f64(old);
        let mut fixed = values;
        for lane in 0..2 {
            if is_nan(values[lane], F64_FMT) {
                let mut left_bits = left[lane];
                if sub {
                    left_bits ^= F64_SIGN;
                }
                fixed[lane] = nan3(left_bits, right[lane], addend[lane], F64_FMT);
            }
        }
        f64_lanes_to_vector(fixed)
    }

    #[target_feature(enable = "fma")]
    unsafe fn fma_ps(old: __m128, a: __m128, b: __m128, sub: bool) -> __m128 {
        if sub {
            _mm_fnmadd_ps(a, b, old)
        } else {
            _mm_fmadd_ps(a, b, old)
        }
    }

    #[target_feature(enable = "fma")]
    unsafe fn fma_pd(old: __m128d, a: __m128d, b: __m128d, sub: bool) -> __m128d {
        if sub {
            _mm_fnmadd_pd(a, b, old)
        } else {
            _mm_fmadd_pd(a, b, old)
        }
    }
}

#[cfg(target_arch = "x86_64")]
use host::fma_available;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptors_cover_the_hot_family() {
        let cases = [
            (
                Op::SveArith {
                    zd: 1,
                    zn: 2,
                    zm: 3,
                    size: SveSize::S,
                    sub: false,
                },
                Kind::Add,
                SveSize::S,
                [1, 2, 3, 0],
            ),
            (
                Op::SvePredicate {
                    zdn: 4,
                    pg: 5,
                    zm: 6,
                    size: SveSize::D,
                    op: SvePredOp::Sub,
                },
                Kind::PredSub,
                SveSize::D,
                [4, 4, 6, 5],
            ),
            (
                Op::SveSel {
                    zdn: 7,
                    pg: 2,
                    zn: 8,
                    zm: 9,
                    size: SveSize::H,
                },
                Kind::Sel,
                SveSize::H,
                [7, 8, 9, 2],
            ),
            (
                Op::SveDupScalar {
                    zdn: 10,
                    rn: 11,
                    size: SveSize::B,
                },
                Kind::Dup,
                SveSize::B,
                [10, 11, 0, 0],
            ),
        ];
        for (op, kind, size, fields) in cases {
            let desc = descriptor(&op).expect("hot op has a descriptor");
            let native = Native::decode(desc).expect("descriptor decodes");
            assert_eq!(native.kind, kind);
            assert_eq!(native.size, size);
            assert_eq!([native.a, native.b, native.c, native.d], fields);
        }
    }

    #[test]
    fn descriptors_cover_the_sve2_integer_wave() {
        let cases = [
            (
                Op::Sve2MulVec {
                    zd: 3,
                    zn: 4,
                    zm: 5,
                    size: SveSize::H,
                },
                Kind::MulVec,
                SveSize::H,
                [3, 4, 5, 0],
                0,
            ),
            (
                Op::Sve2PredBinary {
                    zdn: 6,
                    pg: 2,
                    zm: 7,
                    size: SveSize::S,
                    op: Sve2IntOp::Umax,
                },
                Kind::PredUmax,
                SveSize::S,
                [6, 6, 7, 2],
                0,
            ),
            (
                Op::Sve2Mla {
                    zdn: 8,
                    pg: 1,
                    zn: 9,
                    zm: 10,
                    size: SveSize::D,
                    sub: true,
                },
                Kind::Mls,
                SveSize::D,
                [8, 9, 10, 1],
                0,
            ),
            (
                Op::SveCmp {
                    pd: 3,
                    pg: 4,
                    zn: 5,
                    zm: 6,
                    size: SveSize::B,
                    kind: SveCmpKind::Ge,
                },
                Kind::CmpGe,
                SveSize::B,
                [3, 5, 6, 4],
                2,
            ),
            (
                Op::Sve2IndexedInt {
                    zdn: 11,
                    zn: 12,
                    zm: 5,
                    size: SveSize::S,
                    index: 3,
                    op: Sve2IndexedIntOp::Mla,
                },
                Kind::IdxMla,
                SveSize::S,
                [11, 12, 5, 0],
                3,
            ),
            (
                Op::Sve2ShiftImm {
                    zd: 13,
                    zn: 14,
                    size: SveSize::D,
                    shift: 40,
                    kind: Sve2ShiftKind::Asr,
                },
                Kind::ShiftImm,
                SveSize::D,
                [13, 14, 0, 0],
                40 | (2 << 7),
            ),
            (
                Op::Sve2PredShift {
                    zdn: 15,
                    pg: 1,
                    size: SveSize::H,
                    shift: 7,
                    kind: Sve2ShiftKind::Lsr,
                },
                Kind::PredShift,
                SveSize::H,
                [15, 15, 0, 1],
                7 | (1 << 7),
            ),
        ];
        for (op, kind, size, fields, aux) in cases {
            let desc = descriptor(&op).expect("SVE2 op has a descriptor");
            let native = Native::decode(desc).expect("descriptor decodes");
            assert_eq!(native.kind, kind);
            assert_eq!(native.size, size);
            assert_eq!([native.a, native.b, native.c, native.d], fields);
            assert_eq!(native.aux, aux);
        }
    }

    #[test]
    fn descriptors_cover_the_sme2_multi_vector_mova() {
        let base = Op::SmeMovaMulti {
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
        };
        let desc = descriptor(&base).expect("the multi-vector MOVA has a descriptor");
        let native = Native::decode(desc).expect("descriptor decodes");
        assert_eq!(native.kind, Kind::Sme2MovaMulti);
        assert_eq!(native.size, SveSize::H);
        assert_eq!([native.a, native.b, native.c, native.d], [20, 13, 2, 4]);
        assert_eq!(native.nreg(), 4);
        assert!(native.mova_to_vec());
        assert!(!native.mova_array());
        assert_eq!(native.mova_esz(), 1);
        assert_eq!(native.written_z(), (20, 4));

        // The vector-to-array direction writes no Z register at all, so the step must not
        // refresh the V alias from a Z register it did not touch.
        let to_array = Op::SmeMovaMulti {
            to_vec: false,
            zero: false,
            array: true,
            quad: false,
            size: SveSize::H,
            nreg: 4,
            tile: 2,
            off: 4,
            ws: 13,
            vertical: true,
            zr: 20,
        };
        let native = Native::decode(descriptor(&to_array).unwrap()).unwrap();
        assert_eq!(native.written_z(), (0, 0));
        assert!(native.mova_array());

        // The single-register quadword MOVAZ moves the 128-bit slice class.
        let quad = Op::SmeMovaMulti {
            to_vec: true,
            zero: true,
            array: false,
            quad: true,
            size: SveSize::D,
            nreg: 1,
            tile: 15,
            off: 0,
            ws: 12,
            vertical: false,
            zr: 3,
        };
        let native = Native::decode(descriptor(&quad).unwrap()).unwrap();
        assert_eq!(native.mova_esz(), 4);
        assert_eq!(native.nreg(), 1);

        // Shapes the multi-vector class does not allocate keep the interpreter helper.
        let bad = [
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: false,
                quad: false,
                size: SveSize::H,
                nreg: 3,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                zr: 0,
            },
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: false,
                quad: true,
                size: SveSize::D,
                nreg: 2,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                zr: 0,
            },
            Op::SmeMovaMulti {
                to_vec: false,
                zero: true,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 2,
                tile: 0,
                off: 0,
                ws: 8,
                vertical: false,
                zr: 0,
            },
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 2,
                tile: 0,
                off: 0,
                ws: 7,
                vertical: false,
                zr: 0,
            },
            // A group that would run past Z31 is left for the interpreter, which drops the
            // out-of-range write instead of wrapping the register number.
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 8,
                vertical: false,
                zr: 30,
            },
        ];
        for op in bad {
            assert!(descriptor(&op).is_none(), "{op:?}");
        }
    }

    #[test]
    fn descriptors_cover_the_sme2_integer_dots() {
        // 4-way .H to .D, unsigned, multiple vectors, four-register group.
        let op = Op::Sme2Dot {
            op: Sme2DotOp::U,
            dest: SveSize::D,
            src: SveSize::H,
            nreg: 4,
            multi: true,
            rv: 10,
            off: 6,
            zn: 8,
            zm: 12,
        };
        let desc = descriptor(&op).expect("the integer dot has a descriptor");
        let native = Native::decode(desc).expect("descriptor decodes");
        assert_eq!(native.kind, Kind::Sme2Dot);
        assert_eq!(native.size, SveSize::D);
        assert_eq!([native.a, native.b, native.c, native.d], [8, 12, 10, 6]);
        assert_eq!(native.nreg(), 4);
        // The dot products write ZA only, so no Z register is refreshed.
        assert_eq!(native.written_z(), (0, 0));
        assert_eq!(
            native.aux & 7,
            0b111,
            "both operands unsigned, halfword source"
        );

        // The mixed-sign 4-way .B form carries one unsigned flag only.
        let su = Op::Sme2Dot {
            op: Sme2DotOp::SU,
            dest: SveSize::S,
            src: SveSize::B,
            nreg: 2,
            multi: false,
            rv: 8,
            off: 0,
            zn: 2,
            zm: 3,
        };
        let native = Native::decode(descriptor(&su).unwrap()).unwrap();
        assert_eq!(native.nreg(), 2);
        assert_eq!(native.aux & 7, 0b010, "signed first, unsigned second");

        // The floating-point classes and the unallocated .B-to-.D width pair keep the
        // interpreter helper.
        let fp = [Sme2DotOp::F, Sme2DotOp::Bf, Sme2DotOp::F8, Sme2DotOp::S];
        for (index, op) in fp.into_iter().enumerate() {
            let shape = Op::Sme2Dot {
                op,
                dest: if index == 3 { SveSize::D } else { SveSize::S },
                src: if index == 3 { SveSize::B } else { SveSize::H },
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 1,
            };
            assert!(descriptor(&shape).is_none(), "{shape:?}");
        }
    }

    #[test]
    fn descriptors_cover_the_sme2_indexed_integer_dots() {
        // The vertical 4-way .H to .D form: signed first, unsigned second, four registers.
        let op = Op::Sme2DotIndexed {
            op: Sme2DotOp::SU,
            dest: SveSize::D,
            src: SveSize::H,
            nreg: 4,
            vertical: true,
            rv: 9,
            off: 5,
            zn: 4,
            zm: 7,
            index: 1,
        };
        let desc = descriptor(&op).expect("the indexed integer dot has a descriptor");
        let native = Native::decode(desc).expect("descriptor decodes");
        assert_eq!(native.kind, Kind::Sme2DotIndexed);
        assert_eq!(native.size, SveSize::D);
        assert_eq!([native.a, native.b, native.c, native.d], [4, 7, 9, 5]);
        assert_eq!(native.nreg(), 4);
        assert_eq!(native.written_z(), (0, 0));
        assert_eq!(
            native.aux & 31,
            0b11110,
            "signed first, unsigned second, halfword source, four registers, vertical"
        );
        assert_eq!((native.aux >> 5) & 3, 1, "the index is preserved");

        // The horizontal 4-way .B form keeps its own flag bits.
        let horizontal = Op::Sme2DotIndexed {
            op: Sme2DotOp::U,
            dest: SveSize::S,
            src: SveSize::B,
            nreg: 2,
            vertical: false,
            rv: 8,
            off: 0,
            zn: 2,
            zm: 3,
            index: 3,
        };
        let native = Native::decode(descriptor(&horizontal).unwrap()).unwrap();
        assert_eq!(native.nreg(), 2);
        assert_eq!(native.aux & 7, 0b011, "both operands unsigned, byte source");
        assert_eq!((native.aux >> 5) & 3, 3);

        // The FP classes, an out-of-segment index and the unallocated width pair keep the
        // interpreter helper.
        for shape in [
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 1,
                index: 0,
            },
            Op::Sme2DotIndexed {
                op: Sme2DotOp::S,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 1,
                index: 2,
            },
            Op::Sme2DotIndexed {
                op: Sme2DotOp::S,
                dest: SveSize::D,
                src: SveSize::B,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 1,
                index: 0,
            },
        ] {
            assert!(descriptor(&shape).is_none(), "{shape:?}");
        }
    }

    #[test]
    fn descriptors_cover_the_sme2_widening_multiply_accumulates() {
        // The 16-bit to 64-bit signed long-long by-element form in the four-register shape.
        let op = Op::Sme2WidenMac {
            op: Sme2WidenMacOp::Smlall,
            dest: SveSize::D,
            src: SveSize::H,
            nreg: 4,
            multi: false,
            indexed: true,
            index: 5,
            rv: 10,
            off: 12,
            zn: 8,
            zm: 3,
        };
        let desc = descriptor(&op).expect("the integer widening MAC has a descriptor");
        let native = Native::decode(desc).expect("descriptor decodes");
        assert_eq!(native.kind, Kind::Sme2WidenMac);
        assert_eq!(native.size, SveSize::D);
        assert_eq!([native.a, native.b, native.c, native.d], [8, 3, 10, 12]);
        assert_eq!(native.nreg(), 4);
        assert_eq!(native.written_z(), (0, 0));
        assert_eq!(native.aux & 1, 0, "signed first source");
        assert_eq!((native.aux >> 4) & 1, 1, "by-element shape");
        assert_eq!((native.aux >> 5) & 1, 0, "halfword source");
        assert_eq!((native.aux >> 8) & 0xf, 5, "the index is preserved");

        // The mixed-sign 8-bit long-long form into .S with multiple vectors.
        let mixed = Op::Sme2WidenMac {
            op: Sme2WidenMacOp::SuMlall,
            dest: SveSize::S,
            src: SveSize::B,
            nreg: 2,
            multi: true,
            indexed: false,
            index: 0,
            rv: 8,
            off: 0,
            zn: 2,
            zm: 6,
        };
        let native = Native::decode(descriptor(&mixed).unwrap()).unwrap();
        assert_eq!(native.nreg(), 2);
        assert_eq!(native.aux & 7, 0b010, "signed first, unsigned second");
        assert_eq!((native.aux >> 3) & 1, 1, "multiple vectors");
        assert_eq!((native.aux >> 5) & 1, 1, "byte source");

        // The FP16/BFloat16/FP8 classes, the impossible multi-vector by-element combination
        // and an unallocated width pair keep the interpreter helper.
        for shape in [
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 1,
            },
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Bfmlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                multi: true,
                indexed: false,
                index: 0,
                rv: 9,
                off: 2,
                zn: 4,
                zm: 8,
            },
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: true,
                indexed: true,
                index: 1,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 1,
            },
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlal,
                dest: SveSize::D,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 1,
            },
        ] {
            assert!(descriptor(&shape).is_none(), "{shape:?}");
        }
    }

    #[test]
    fn descriptors_cover_the_counter_memory_groups() {
        // The four-register strided store with a MUL VL immediate.
        let op = Op::SveLdStConsecutive {
            zt: 12,
            pn: 9,
            rn: 3,
            msize: SveSize::H,
            nregs: 4,
            stride: 4,
            nontemporal: true,
            addr: SveAddr::MulVl(-2),
            store: true,
        };
        let desc = descriptor(&op).expect("the counter group has a descriptor");
        let native = Native::decode(desc).expect("descriptor decodes");
        assert_eq!(native.kind, Kind::LdStCounter);
        assert_eq!(native.size, SveSize::H);
        assert_eq!([native.a, native.b, native.c], [12, 9, 3]);
        assert_eq!(native.nreg(), 4);
        assert_eq!(native.stride(), 4);
        assert!(native.counter_store());
        assert_eq!(native.counter_addr(), SveAddr::MulVl(-2));
        assert!(native.needs_memory());
        // Counter groups refresh their own strided destinations.
        assert_eq!(native.written_z(), (0, 0));

        // The two-register consecutive load with a scalar register offset.
        let load = Op::SveLdStConsecutive {
            zt: 2,
            pn: 8,
            rn: 5,
            msize: SveSize::D,
            nregs: 2,
            stride: 1,
            nontemporal: false,
            addr: SveAddr::Scalar { rm: 7 },
            store: false,
        };
        let native = Native::decode(descriptor(&load).unwrap()).unwrap();
        assert_eq!(native.nreg(), 2);
        assert_eq!(native.stride(), 1);
        assert!(!native.counter_store());
        assert_eq!(native.counter_addr(), SveAddr::Scalar { rm: 7 });

        // An unallocated group size, stride, predicate register or immediate keeps the
        // interpreter helper.
        for shape in [
            Op::SveLdStConsecutive {
                zt: 0,
                pn: 8,
                rn: 0,
                msize: SveSize::B,
                nregs: 3,
                stride: 1,
                nontemporal: false,
                addr: SveAddr::MulVl(0),
                store: false,
            },
            Op::SveLdStConsecutive {
                zt: 0,
                pn: 8,
                rn: 0,
                msize: SveSize::B,
                nregs: 2,
                stride: 2,
                nontemporal: false,
                addr: SveAddr::MulVl(0),
                store: false,
            },
            Op::SveLdStConsecutive {
                zt: 0,
                pn: 4,
                rn: 0,
                msize: SveSize::B,
                nregs: 2,
                stride: 1,
                nontemporal: false,
                addr: SveAddr::MulVl(0),
                store: false,
            },
            Op::SveLdStConsecutive {
                zt: 0,
                pn: 8,
                rn: 0,
                msize: SveSize::B,
                nregs: 2,
                stride: 1,
                nontemporal: false,
                addr: SveAddr::Scalar { rm: 32 },
                store: false,
            },
        ] {
            assert!(descriptor(&shape).is_none(), "{shape:?}");
        }
    }

    #[test]
    fn counter_expansion_and_range_match_the_interpreter() {
        let mut state = CpuState::new();
        state.svcr = rox_state::SVCR_SM;
        state.set_svl_bits(256).unwrap();
        state.x[3] = 0x8000;
        state.x[4] = 0x20;
        let op = Op::SveLdStConsecutive {
            zt: 4,
            pn: 10,
            rn: 3,
            msize: SveSize::H,
            nregs: 4,
            stride: 1,
            nontemporal: false,
            addr: SveAddr::MulVl(-1),
            store: false,
        };
        let native = Native::decode(descriptor(&op).unwrap()).unwrap();
        // 256-bit VL, .H consumer: 16 elements per register, 64 slots for four registers.
        state.p[10] = rox_state::PReg::from_u32(
            (64u32 << (SveSize::H.log2_bytes() + 1)) | (1 << SveSize::H.log2_bytes()),
        );
        assert!(native.counter_covers_group(&state));
        // A covering count (more slots than needed) is still all-active.
        state.p[10] = rox_state::PReg::from_u32(
            (70u32 << (SveSize::H.log2_bytes() + 1)) | (1 << SveSize::H.log2_bytes()),
        );
        assert!(native.counter_covers_group(&state));
        // The architectural all-false value ignores its invert bit.
        state.p[10] = rox_state::PReg::from_u32(0x8000);
        assert!(!native.counter_covers_group(&state));
        // An inverted empty prefix is all-active even when its element size is wider.
        state.p[10] = rox_state::PReg::from_u32(0x8000 | (1 << (SveSize::H.log2_bytes() + 1)));
        assert!(native.counter_covers_group(&state));
        // A counter narrower than the consumer is scaled up; half the slots are active.
        state.p[10] = rox_state::PReg::from_u32((32u32 << SveSize::H.log2_bytes()) | 1);
        assert!(!native.counter_covers_group(&state));

        // MUL VL is in units of nregs * VL bytes.
        assert_eq!(native.counter_range(&state), (0x8000 - 4 * 32, 4 * 32));
        // The scalar offset is the Xm value shifted by the element size.
        let scalar = Op::SveLdStConsecutive {
            zt: 4,
            pn: 10,
            rn: 3,
            msize: SveSize::H,
            nregs: 4,
            stride: 1,
            nontemporal: false,
            addr: SveAddr::Scalar { rm: 4 },
            store: false,
        };
        let native = Native::decode(descriptor(&scalar).unwrap()).unwrap();
        assert_eq!(native.counter_range(&state), (0x8000 + (0x20 << 1), 4 * 32));
        let add = Op::SveArith {
            zd: 1,
            zn: 2,
            zm: 3,
            size: SveSize::S,
            sub: false,
        };
        assert!(
            !Native::decode(descriptor(&add).unwrap())
                .unwrap()
                .needs_memory()
        );
    }

    #[test]
    fn unsupported_shapes_keep_the_helper() {
        for op in [
            Op::SveFpBinary {
                zdn: 0,
                pg: 0,
                zm: 1,
                size: SveSize::H,
                op: SveFpBinaryOp::Add,
            },
            Op::SveFpFma {
                zdn: 0,
                pg: 0,
                zm: 1,
                za: 2,
                size: SveSize::S,
                op: SveFpFmaOp::Nmla,
            },
            Op::SveFpArith {
                zd: 0,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                op: SveFpBinaryOp::Div,
            },
        ] {
            assert!(descriptor(&op).is_none(), "{op:?}");
        }
    }
}
