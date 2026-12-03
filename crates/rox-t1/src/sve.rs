//! Native T1 templates for the hottest simple SVE and SME instructions.
//!
//! The single-instruction helper ([crate::helper]) keeps an SVE block in the JIT, but every
//! instruction still costs a Rust call, the guest-home spill/reload and a full decode through
//! rox-interp. The instructions here are the small, regular ones a vectorised loop is built
//! from, so T1 emits them directly instead:
//!
//! * PTRUE Pd.T, pattern;
//! * the predicated ADD/SUB/AND/ORR/EOR Zdn.T, Pg/M, Zdn.T, Zm.T group;
//! * unpredicated ADD/SUB Zd.T, Zn.T, Zm.T;
//! * SEL, DUP (scalar) and CMPEQ/CMPGT/CMPGE/CMPLT/CMPLE predicate compares;
//! * predicated FADD/FSUB/FMUL/FDIV and FMLA/FMLS at .S and .D;
//! * contiguous LD1B/H/W/D and ST1B/H/W/D (memory element size == vector element size);
//! * SME ZERO and MOVA B/H/S/D (the 128-bit MOVA is still a helper);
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
//! * the multi-vector predicate-as-counter `LD1`/`ST1`/`LDNT1`/`STNT1` groups (the
//!   consecutive FEAT_SVE2p1 form and the strided FEAT_SME2 form), with the cold helper
//!   taking every counter value that does not expand to the whole group.
//!
//! The FP16/BFloat16/FP8 `FDOT` classes keep the interpreter helper: they depend on
//! FPCR/FPMR and on a single fused rounding step per destination element
//! (`FPDotAdd_ZA`/`BFDotAdd`/`FP8DotAddFP`), which the packed integer path cannot
//! reproduce exactly, so a native template would have to fall back on every lane. The same
//! applies to the widening `FMLAL`/`FMLSL`/`BFMLAL`/`BFMLSL` and FP8 `FMLAL` classes;
//! the integer widening counterparts are native. Every one of those classes is still
//! helper-liftable ([crate::helper::classify] keeps them in the JIT as one interpreter call),
//! and both test files pin them against T0 through that path; the cost tests print the
//! measured cost, about 2.0 us per instruction against the 20-45 ns of the native integer
//! dot and widening templates, which is what a correct FP lowering would have to recover.
//!
//! Everything else in the SVE and SME spaces keeps the helper fallback. A native template is
//! selected only for exactly the shapes above, so a gather/scatter, a sign-extending load, an
//! FP16 operation or an unpredicated logical op is still translated as one helper call.
//!
//! # State and vector length
//!
//! The generated code reads the vector length from the live CpuState on every instruction:
//! svcr.SM selects the streaming length (svl_bits), otherwise ZCR_EL1.LEN gives
//! (LEN + 1) * 128 bits. It then loops over the elements of the current VL, so one template
//! serves every architectural length from 128 to 2048 bits. Z storage is always the 2048-bit
//! maximum and predicates keep one bit per byte lane, exactly as the interpreter's lane loops
//! assume.
//!
//! # Flags
//!
//! The loop control, the predicate test and the arithmetic all write EFLAGS, and none of these
//! instructions may change NZCV. The caller therefore parks the guest flags before the template
//! (the same contract as a helper call) and restores the parked state afterwards; the template
//! never reads or writes CpuState::nzcv.
//!
//! # Memory and page-probe recovery
//!
//! Guest memory is identity-mapped for the JIT (see crate::abi), so a load/store is an ordinary
//! host access at the guest address, exactly like the scalar templates. A native LD1/ST1 used to
//! be able to fault the host process: the generated code had no precise-fault table and an
//! unmapped guest page was a host SIGSEGV. The memory templates now call the per-invocation page
//! probe reached through the call frame ([crate::helper::ProbeThunk]) before touching the range.
//! The probe walks every page the access covers through the guest Memory object; when a page is
//! not safely accessible the template takes its helper fallback, which raises the architectural
//! Trap and becomes [crate::T1Error::HelperFault]. A store probe also writes the probed byte
//! back unchanged, which is the only write-permission check the Memory trait permits.
//!
//! Native memory templates therefore require the helper class and helper_memory: a block with
//! neither keeps the whole-block refusal instead of risking a host fault.
//!
//! # Floating point
//!
//! The reference semantics are rox-softfloat under the guest FPCR. The SVE FP templates are a
//! fast path with a helper fallback, like the NEON ones: only the default FPCR and a default
//! host MXCSR are accepted, every operand lane must be finite, and an invalid operation or an
//! underflow-boundary result takes the helper. Results for the accepted inputs are exact:
//! scalar SSE arithmetic and fused FMA at round-to-nearest-even, with the host exception flags
//! folded into FPSR using the architectural bit mapping (IE -> IOC, ZE -> DZ, OE -> OF,
//! UE -> UF, PE -> IXC). FP16 keeps the helper because the host has no guaranteed F16C.
//!
//! # Kill switch
//!
//! [crate::T1Config::native_sve] = false disables every template in this module; the same
//! instructions then take the helper path, and [crate::T1Config::helper_calls] = false restores
//! the whole-block refusal. The differential tests run all three configurations.
//!
//! # SME
//!
//! ZERO and MOVA guard PSTATE.ZA/PSTATE.SM at runtime and take the helper fallback when the
//! state does not permit the operation, so an UNDEFINED SME instruction still traps through the
//! interpreter. ZA storage is the fixed 64 x 64-byte square the rest of rox models.
//!
//! The SME2 families address that square with the interpreter's layout: row `r` at byte offset
//! `r * ZA_ROW_BYTES` (T0's `SVL_BYTES` is the 512-bit maximum, so the square is fixed). The
//! multi-vector `MOVA`/`MOVAZ` array forms move one whole 64-byte row and walk
//! `svl_bytes / nreg` rows per member, while the tile forms move a slice of
//! `ZA_ROWS >> esz` elements, so - exactly like T0's `Slice` - they are SVL-invariant and
//! always address the full tile slice. A horizontal slice is a contiguous run inside one row
//! and a vertical slice strides down the rows; `MOVAZ` zeroes the source after the read. A
//! tile group that runs past the end of the tile is not representable in T0's `Slice` (the
//! interpreter faults on it), so the template takes the cold helper for that shape. The dot
//! products accumulate into the live `svl_bytes` prefix of their destination vector, one
//! destination element at a time, with the same wrapping at the destination width.

use core::mem::offset_of;

use rox_a64::{
    Op, Reg, Sme2DotOp, Sme2PermuteOp, Sme2RshrOp, Sme2WidenMacOp, SveAddr, SveCmpKind,
    SveFpBinaryOp, SveFpFmaOp, SveLogicalImmOp, SveLogicalOp, SvePattern, SvePredOp, SveSize,
};
use rox_asm::{AluOp, Assembler, Cond as X86Cond, Label, Mem, Reg as HReg, ShiftCount, Size};
use rox_state::{CpuState, SVCR_SM, SVCR_ZA, ZA_ROW_BYTES, ZA_ROWS};

use crate::T1Error;
use crate::abi::STATE;
use crate::call::HELPER_OFF;
use crate::helper::{PROBE_MEM_OFF, PROBE_STEP_OFF};
use crate::neon::{load_v128_raw as load_v128, store_v128_raw as store_v128};

/// Byte offset of CpuState::z[0]. Zn starts at Z_OFF + n * ZREG_STRIDE.
const Z_OFF: i32 = offset_of!(CpuState, z) as i32;
/// Distance between two Z registers (the 2048-bit storage width).
const ZREG_STRIDE: i32 = 256;
/// Byte offset of CpuState::v[0]. Vn starts at V_OFF + n * VREG_STRIDE.
const V_OFF: i32 = offset_of!(CpuState, v) as i32;
/// Distance between two V registers.
const VREG_STRIDE: i32 = 16;
/// Byte offset of CpuState::p[0].
const P_OFF: i32 = offset_of!(CpuState, p) as i32;
/// Distance between two predicate registers (256 bits).
const PREG_STRIDE: i32 = 32;
/// Byte offset of CpuState::zcr_el1.
const ZCR_OFF: i32 = offset_of!(CpuState, zcr_el1) as i32;
/// Byte offset of CpuState::svcr.
const SVCR_OFF: i32 = offset_of!(CpuState, svcr) as i32;
/// Byte offset of CpuState::svl_bits.
const SVL_OFF: i32 = offset_of!(CpuState, svl_bits) as i32;
/// Byte offset of CpuState::x[0].
const X_OFF: i32 = offset_of!(CpuState, x) as i32;
/// Byte offset of CpuState::za.
const ZA_OFF: i32 = offset_of!(CpuState, za) as i32;
/// Byte offset of CpuState::fpcr.
const FPCR_OFF: i32 = offset_of!(CpuState, fpcr) as i32;
/// Byte offset of CpuState::fpsr.
const FPSR_OFF: i32 = offset_of!(CpuState, fpsr) as i32;
/// Bytes per ZA row.
const ZA_ROW: i32 = ZA_ROW_BYTES as i32;
/// Rows in ZA.
const ZA_ROW_COUNT: i32 = ZA_ROWS as i32;

/// The host scratch register the templates keep the current VL (in bytes) in.
///
/// The caller flushes and resets the block-local value cache before a native template, so this
/// register is free even when that cache is enabled (it is the cache's last host candidate).
const VL: HReg = HReg::R10;

/// x86 default MXCSR control bits: all exceptions masked, round to nearest even, no FTZ/DAZ.
const MXCSR_DEFAULT: i64 = 0x1f80;

/// The x86 scalar SIMD registers the FP templates use.
const FX0: u8 = 0;
const FX1: u8 = 1;
const FX2: u8 = 2;

/// A native SVE/SME template, selected at translation time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Native {
    /// PTRUE Pd.T, pattern.
    Ptrue {
        pd: Reg,
        size: SveSize,
        pattern: SvePattern,
    },
    /// ADD/SUB/AND/ORR/EOR Zdn.T, Pg/M, Zdn.T, Zm.T.
    Predicated {
        zdn: Reg,
        pg: Reg,
        zm: Reg,
        size: SveSize,
        op: SvePredOp,
    },
    /// Unpredicated ADD/SUB Zd.T, Zn.T, Zm.T.
    Arith {
        zd: Reg,
        zn: Reg,
        zm: Reg,
        size: SveSize,
        sub: bool,
    },
    /// Unpredicated AND/ORR/EOR/BIC Zd.D, Zn.D, Zm.D (whole-register bitwise).
    Logical {
        zd: Reg,
        zn: Reg,
        zm: Reg,
        op: SveLogicalOp,
    },
    /// Unpredicated AND/ORR/EOR Zdn.T, Zdn.T, #imm (whole-register bitwise).
    LogicalImm {
        zdn: Reg,
        imm: u64,
        op: SveLogicalImmOp,
    },
    /// SEL Zdn.T, Pg, Zn.T, Zm.T.
    Sel {
        zdn: Reg,
        pg: Reg,
        zn: Reg,
        zm: Reg,
        size: SveSize,
    },
    /// DUP Zdn.T, Rn.
    Dup { zdn: Reg, rn: Reg, size: SveSize },
    /// CMPEQ/CMPGT/CMPGE/CMPLT/CMPLE Pd.T, Pg/Z, Zn.T, Zm.T.
    Cmp {
        pd: Reg,
        pg: Reg,
        zn: Reg,
        zm: Reg,
        size: SveSize,
        kind: SveCmpKind,
    },
    /// Predicated FADD/FSUB/FMUL/FDIV Zdn.T, Pg/M, Zdn.T, Zm.T at .S/.D.
    FpBinary {
        zdn: Reg,
        pg: Reg,
        zm: Reg,
        size: SveSize,
        op: SveFpBinaryOp,
    },
    /// Predicated FMLA/FMLS Zdn.T, Pg/M, Zn.T, Zm.T at .S/.D.
    FpFma {
        zdn: Reg,
        pg: Reg,
        zm: Reg,
        za: Reg,
        size: SveSize,
        sub: bool,
    },
    /// Contiguous LD1B/H/W/D, LD1SB/SH/SW (sign-extending) and ST1B/H/W/D.
    LoadStore {
        zt: Reg,
        pg: Reg,
        rn: Reg,
        msize: SveSize,
        esize: SveSize,
        addr: SveAddr,
        store: bool,
        signed: bool,
    },
    /// LD1R{B,H,W,D}: replicate one memory element to every active lane.
    Ld1r {
        zt: Reg,
        pg: Reg,
        rn: Reg,
        msize: SveSize,
        imm: u8,
    },
    /// ZERO {mask}.
    SmeZero { mask: u8 },
    /// MOVA between a ZA tile slice and a Z register, B/H/S/D.
    SmeMova {
        size: SveSize,
        tile: u8,
        off: u8,
        ws: Reg,
        vertical: bool,
        pg: Reg,
        zr: Reg,
        to_vec: bool,
    },
    /// FEAT_SME2 ZIP/UZP between a two- or four-register group and its sources.
    Sme2Permute {
        op: Sme2PermuteOp,
        size: SveSize,
        quad: bool,
        nreg: u8,
        zd: Reg,
        zn: Reg,
        zm: Reg,
    },
    /// FEAT_SME2 SQRSHR/UQRSHR/SQRSHRU and their interleaved narrowing forms.
    Sme2Rshr {
        op: Sme2RshrOp,
        size: SveSize,
        src: SveSize,
        nsrc: u8,
        interleaved: bool,
        shift: u8,
        zd: Reg,
        zn: Reg,
    },
    /// FEAT_SME2 multi-vector SEL governed by a predicate-as-counter register.
    Sme2Sel {
        pn: Reg,
        size: SveSize,
        nreg: u8,
        zd: Reg,
        zn: Reg,
        zm: Reg,
    },
    /// FEAT_SME2 (and the SME2p1 single-register MOVAZ) multi-vector MOVA/MOVAZ array and
    /// tile forms: a two- or four-register group of ZA rows or tile slices and Z registers.
    Sme2MovaMulti {
        to_vec: bool,
        zero: bool,
        array: bool,
        quad: bool,
        size: SveSize,
        nreg: u8,
        tile: u8,
        off: u8,
        ws: Reg,
        vertical: bool,
        zr: Reg,
    },
    /// FEAT_SME2 multi-vector integer dot product accumulating into a ZA array vector group.
    Sme2Dot {
        op: Sme2DotOp,
        dest: SveSize,
        src: SveSize,
        nreg: u8,
        multi: bool,
        rv: Reg,
        off: u8,
        zn: Reg,
        zm: Reg,
    },
    /// FEAT_SME2 widening integer multiply-accumulate into a group of ZA array vectors:
    /// `SMLAL`/`SMLSL`/`UMLAL`/`UMLSL`, the long-long
    /// `SMLALL`/`SMLSLL`/`UMLALL`/`UMLSLL` classes and the mixed-sign
    /// `SUMLALL`/`USMLALL` forms, in their single-, multiple-and-single-, multiple-vectors
    /// and by-element shapes.
    Sme2WidenMac {
        op: Sme2WidenMacOp,
        dest: SveSize,
        src: SveSize,
        nreg: u8,
        multi: bool,
        indexed: bool,
        index: u8,
        rv: Reg,
        off: u8,
        zn: Reg,
        zm: Reg,
    },
    /// FEAT_SME2 (and FEAT_SVE2p1) multi-vector consecutive or strided
    /// `LD1`/`ST1`/`LDNT1`/`STNT1` governed by a predicate-as-counter: the two- or
    /// four-register group `{ <Zt>... }`, `<PNv>/Z`, `[<Xn|SP>{, <Xm>}]`.
    LdStCounter {
        zt: Reg,
        pn: Reg,
        rn: Reg,
        msize: SveSize,
        nregs: u8,
        stride: u8,
        addr: SveAddr,
        store: bool,
    },
    /// FEAT_SME2 by-element (indexed) integer dot product, including the vertical
    /// `SVDOT`/`UVDOT`/`SUVDOT`/`USVDOT` families.
    Sme2DotIndexed {
        op: Sme2DotOp,
        dest: SveSize,
        src: SveSize,
        nreg: u8,
        vertical: bool,
        rv: Reg,
        off: u8,
        zn: Reg,
        zm: Reg,
        index: u8,
    },
}

impl Native {
    /// Whether the template owns a cold helper call for cases its fast path cannot reproduce.
    pub(crate) const fn needs_helper(self) -> bool {
        matches!(
            self,
            Native::FpBinary { .. }
                | Native::FpFma { .. }
                | Native::LoadStore { .. }
                | Native::Ld1r { .. }
                | Native::SmeZero { .. }
                | Native::SmeMova { .. }
                | Native::Sme2Permute { .. }
                | Native::Sme2Rshr { .. }
                | Native::Sme2Sel { .. }
                | Native::Sme2MovaMulti { .. }
                | Native::Sme2Dot { .. }
                | Native::Sme2DotIndexed { .. }
                | Native::Sme2WidenMac { .. }
                | Native::LdStCounter { .. }
        )
    }

    /// The guest offset register the template reads straight from `CpuState::x`, which the
    /// compiler must write back from its host home first.
    pub(crate) const fn reads_x_offset(self) -> Option<Reg> {
        match self {
            Native::LoadStore {
                addr: SveAddr::Scalar { rm },
                ..
            }
            | Native::LdStCounter {
                addr: SveAddr::Scalar { rm },
                ..
            } if rm != 31 => Some(rm),
            _ => None,
        }
    }

    /// Whether the template writes PSTATE.NZCV itself.
    ///
    /// Only the SVE compares do: every other template may not change the flags, which the
    /// compiler relies on when it restores the parked state.
    pub(crate) const fn writes_nzcv(self) -> bool {
        matches!(self, Native::Cmp { .. })
    }

    /// The destination Z register group whose low 128-bit V views a successful template
    /// writes, as (base, count) with the group wrapping modulo 32.
    ///
    /// The compiler emits [`emit_v_alias`] for every member after the template, so T1 keeps
    /// the same V/Z alias the interpreter's `CpuState::set_zr` maintains. Predicate-only
    /// templates, ZA-only SME forms, stores and a ZA-bound MOVA write no Z register.
    pub(crate) const fn writes_z_group(self) -> Option<(Reg, u8)> {
        match self {
            Native::Predicated { zdn, .. }
            | Native::Arith { zd: zdn, .. }
            | Native::Logical { zd: zdn, .. }
            | Native::LogicalImm { zdn, .. }
            | Native::Sel { zdn, .. }
            | Native::Dup { zdn, .. }
            | Native::FpBinary { zdn, .. }
            | Native::FpFma { zdn, .. }
            | Native::Ld1r { zt: zdn, .. }
            | Native::Sme2Rshr { zd: zdn, .. } => Some((zdn, 1)),
            Native::Sme2Permute { zd, nreg, .. } | Native::Sme2Sel { zd, nreg, .. } => {
                Some((zd, nreg))
            }
            Native::LoadStore {
                zt, store: false, ..
            } => Some((zt, 1)),
            Native::SmeMova {
                zr, to_vec: true, ..
            } => Some((zr, 1)),
            Native::Sme2MovaMulti {
                zr,
                nreg,
                to_vec: true,
                ..
            } => Some((zr, nreg)),
            Native::Ptrue { .. }
            | Native::Cmp { .. }
            | Native::LoadStore { store: true, .. }
            | Native::SmeZero { .. }
            | Native::Sme2Dot { .. }
            | Native::Sme2DotIndexed { .. }
            | Native::Sme2WidenMac { .. }
            | Native::LdStCounter { .. }
            | Native::SmeMova { to_vec: false, .. }
            | Native::Sme2MovaMulti { to_vec: false, .. } => None,
        }
    }

    /// Whether the helper fallback needs the guest memory object.
    pub(crate) const fn needs_memory(self) -> bool {
        matches!(
            self,
            Native::LoadStore { .. } | Native::Ld1r { .. } | Native::LdStCounter { .. }
        )
    }

    /// The guest base register a template reads, when it has one.
    pub(crate) const fn base_register(self) -> Option<Reg> {
        match self {
            Native::LoadStore { rn, .. }
            | Native::Ld1r { rn, .. }
            | Native::LdStCounter { rn, .. } => Some(rn),
            // DUP's Rn is a plain GPR: rn == 31 is XZR, while sve_base would treat it as SP.
            Native::Dup { rn, .. } if rn != 31 => Some(rn),
            Native::SmeMova { ws, .. } => Some(ws),
            Native::Sme2MovaMulti { ws, .. } => Some(ws),
            Native::Sme2Dot { rv, .. }
            | Native::Sme2DotIndexed { rv, .. }
            | Native::Sme2WidenMac { rv, .. } => Some(rv),
            _ => None,
        }
    }
}

/// Whether T1 has a native template for op, independent of configuration.
pub(crate) fn covers(op: &Op) -> bool {
    plan(op).is_some()
}

/// Select the native template for op, if there is one.
pub(crate) fn plan(op: &Op) -> Option<Native> {
    match *op {
        Op::SvePtrue { pd, size, pattern } => Some(Native::Ptrue { pd, size, pattern }),
        Op::SvePredicate {
            zdn,
            pg,
            zm,
            size,
            op,
        } => Some(Native::Predicated {
            zdn,
            pg,
            zm,
            size,
            op,
        }),
        Op::SveArith {
            zd,
            zn,
            zm,
            size,
            sub,
        } => Some(Native::Arith {
            zd,
            zn,
            zm,
            size,
            sub,
        }),
        Op::SveLogical { zd, zn, zm, op } => Some(Native::Logical { zd, zn, zm, op }),
        Op::SveLogicalImm { zdn, imm, op, .. } => Some(Native::LogicalImm { zdn, imm, op }),
        Op::SveSel {
            zdn,
            pg,
            zn,
            zm,
            size,
        } => Some(Native::Sel {
            zdn,
            pg,
            zn,
            zm,
            size,
        }),
        Op::SveDupScalar { zdn, rn, size } => Some(Native::Dup { zdn, rn, size }),
        // A destination that aliases the governing predicate needs a staged predicate; keep
        // that shape on the helper path rather than buffering it in this slice.
        Op::SveCmp {
            pd,
            pg,
            zn,
            zm,
            size,
            kind,
        } if pd != pg => Some(Native::Cmp {
            pd,
            pg,
            zn,
            zm,
            size,
            kind,
        }),
        Op::SveFpBinary {
            zdn,
            pg,
            zm,
            size,
            op,
        } if matches!(size, SveSize::S | SveSize::D)
            && matches!(
                op,
                SveFpBinaryOp::Add | SveFpBinaryOp::Sub | SveFpBinaryOp::Mul | SveFpBinaryOp::Div
            ) =>
        {
            Some(Native::FpBinary {
                zdn,
                pg,
                zm,
                size,
                op,
            })
        }
        Op::SveFpFma {
            zdn,
            pg,
            zm,
            za,
            size,
            op,
        } if matches!(size, SveSize::S | SveSize::D)
            && matches!(op, SveFpFmaOp::Mla | SveFpFmaOp::Mls) =>
        {
            Some(Native::FpFma {
                zdn,
                pg,
                zm,
                za,
                size,
                sub: op == SveFpFmaOp::Mls,
            })
        }
        // Contiguous loads/stores, including the sign-extending LD1SB/SH/SW loads (which
        // widen a narrower memory element into the destination element). Stores have no
        // sign-extending form, and the memory element is never wider than the destination.
        Op::SveLdSt {
            zt,
            pg,
            rn,
            msize,
            esize,
            addr,
            store,
            signed,
        } if (!signed || !store) && msize.bytes() <= esize.bytes() => Some(Native::LoadStore {
            zt,
            pg,
            rn,
            msize,
            esize,
            addr,
            store,
            signed,
        }),
        // LD1R (non-quadword): one element is read and broadcast. The quadword LD1RQ form
        // stays on the helper because its per-lane segment rotation is a different shape.
        Op::SveLd1r {
            zt,
            pg,
            rn,
            msize,
            imm,
            quad: false,
        } => Some(Native::Ld1r {
            zt,
            pg,
            rn,
            msize,
            imm,
        }),
        Op::SmeZero { mask } => Some(Native::SmeZero { mask }),
        Op::SmeMova {
            size,
            tile,
            off,
            ws,
            vertical,
            pg,
            zr,
            to_vec,
        } => Some(Native::SmeMova {
            size,
            tile,
            off,
            ws,
            vertical,
            pg,
            zr,
            to_vec,
        }),
        // The multi-vector permutes and selects need the whole source group present: below
        // their group width they are UNDEFINED and the runtime guard takes the helper.
        Op::Sme2Permute {
            op,
            size,
            quad,
            nreg,
            zd,
            zn,
            zm,
        } if matches!(nreg, 2 | 4) && !(quad && size != SveSize::B) => Some(Native::Sme2Permute {
            op,
            size,
            quad,
            nreg,
            zd,
            zn,
            zm,
        }),
        // The saturating rounding shifts narrow by one size class; the decoder only produces
        // the three allocated (destination, source, register count) combinations, and the
        // immediate is at most the source width.
        Op::Sme2Rshr {
            op,
            size,
            src,
            nsrc,
            interleaved,
            shift,
            zd,
            zn,
        } if matches!(
            (size, src, nsrc),
            (SveSize::H, SveSize::S, 2) | (SveSize::B, SveSize::S, 4) | (SveSize::H, SveSize::D, 4)
        ) && (1..=64).contains(&shift) =>
        {
            Some(Native::Sme2Rshr {
                op,
                size,
                src,
                nsrc,
                interleaved,
                shift,
                zd,
                zn,
            })
        }
        Op::Sme2Sel {
            pn,
            size,
            nreg,
            zd,
            zn,
            zm,
        } if matches!(nreg, 2 | 4) => Some(Native::Sme2Sel {
            pn,
            size,
            nreg,
            zd,
            zn,
            zm,
        }),
        // The multi-vector MOVA family moves whole ZA rows or tile slices between the array
        // and a one-, two- or four-register group (the SME2p1 MOVAZ single is the
        // one-register, 128-bit-element class). The template's run-time guard leaves the
        // tile shapes T0 cannot represent to the interpreter, and the array forms always
        // address a whole row, so only the shapes the decoder actually allocates are
        // selected here.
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
        } if matches!(nreg, 1 | 2 | 4)
            && u32::from(zr) + u32::from(nreg) <= 32
            && (to_vec || !zero)
            && (!quad || (nreg == 1 && size == SveSize::D))
            && if array {
                (8..=11).contains(&ws)
            } else {
                let esz = if quad { 4 } else { size.log2_bytes() };
                (12..=15).contains(&ws) && u32::from(off) < ((ZA_ROW_COUNT as u32) >> esz)
            } =>
        {
            Some(Native::Sme2MovaMulti {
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
            })
        }
        // Only the integer classes are claimed: the FP16, BFloat16 and FP8 dots keep the
        // interpreter helper, as do the by-element (indexed) forms, which are a different
        // op. The dot length times the source width is the destination width, so the only
        // allocated width pairs are 2:1 (the 2-way .H forms) and 4:1.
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
        } if matches!(
            op,
            Sme2DotOp::S | Sme2DotOp::U | Sme2DotOp::SU | Sme2DotOp::US
        ) && matches!(dest, SveSize::S | SveSize::D)
            && matches!(src, SveSize::B | SveSize::H)
            && matches!(dest.bytes() / src.bytes(), 2 | 4)
            && matches!(nreg, 2 | 4)
            && off <= 7
            && (8..=11).contains(&rv) =>
        {
            Some(Native::Sme2Dot {
                op,
                dest,
                src,
                nreg,
                multi,
                rv,
                off,
                zn,
                zm,
            })
        }
        // The by-element (indexed) integer classes: the same three width pairs, but the
        // single source register broadcasts one element group out of every 128-bit segment
        // and the vertical family gathers one lane per group member. The FP16/BFloat16/FP8
        // classes keep the helper: they additionally depend on FPCR/FPMR and on the
        // one-rounding-step FP helpers, which the packed integer path cannot reproduce.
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
        } if matches!(
            op,
            Sme2DotOp::S | Sme2DotOp::U | Sme2DotOp::SU | Sme2DotOp::US
        ) && matches!(dest, SveSize::S | SveSize::D)
            && matches!(src, SveSize::B | SveSize::H)
            && matches!(dest.bytes() / src.bytes(), 2 | 4)
            && matches!(nreg, 2 | 4)
            && index <= 3
            && off <= 7
            && (8..=11).contains(&rv) =>
        {
            Some(Native::Sme2DotIndexed {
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
            })
        }
        // The integer widening multiply-accumulates: the 16-bit to 32-bit long classes, the
        // 8-bit to 32-bit and 16-bit to 64-bit long-long classes and the mixed-sign
        // SUMLALL/USMLALL forms, in the single-, group- and by-element shapes. The FP/BF16
        // classes and the FP8 FMLAL keep the interpreter helper (their one fused rounding
        // step is not reproducible with integer arithmetic).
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
        } if matches!(
            op,
            Sme2WidenMacOp::Smlal
                | Sme2WidenMacOp::Smlsl
                | Sme2WidenMacOp::Umlal
                | Sme2WidenMacOp::Umlsl
                | Sme2WidenMacOp::Smlall
                | Sme2WidenMacOp::Smlsll
                | Sme2WidenMacOp::Umlall
                | Sme2WidenMacOp::Umlsll
                | Sme2WidenMacOp::SuMlall
                | Sme2WidenMacOp::UsMlall
        ) && u32::from(op.wide()) == dest.bytes() / src.bytes()
            && matches!(dest, SveSize::S | SveSize::D)
            && matches!(src, SveSize::B | SveSize::H)
            && matches!(nreg, 1 | 2 | 4)
            && !(multi && indexed)
            && index <= 15
            && off <= 15
            && (8..=11).contains(&rv) =>
        {
            Some(Native::Sme2WidenMac {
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
            })
        }
        // The multi-vector predicate-as-counter loads and stores (the consecutive
        // FEAT_SVE2p1 group and the strided FEAT_SME2 group, with or without the
        // non-temporal hint). The template claims only the all-active counter expansion and
        // takes the cold helper for every other counter value, so the probed range is always
        // exactly the range the interpreter touches.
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
        } if matches!(nregs, 2 | 4)
            && matches!(stride, 1 | 4 | 8)
            && (8..=15).contains(&pn)
            && u32::from(zt) < 32 =>
        {
            Some(Native::LdStCounter {
                zt,
                pn,
                rn,
                msize,
                nregs,
                stride,
                addr,
                store,
            })
        }
        _ => None,
    }
}

/// Emit one native template.
///
/// base is the host register holding guest Xn for a load/store and guest Ws for MOVA; the other
/// forms ignore it. slow is the compiler's cold fallback label; the templates that can need the
/// interpreter branch there with the host stack balanced. The caller has already parked the
/// guest flags and emptied the value cache.
pub(crate) fn emit(
    asm: &mut Assembler,
    native: Native,
    slow: Label,
    base: HReg,
) -> Result<(), T1Error> {
    match native {
        Native::Ptrue { pd, size, pattern } => emit_ptrue(asm, pd, size, pattern),
        Native::Predicated {
            zdn,
            pg,
            zm,
            size,
            op,
        } => emit_predicated(asm, zdn, pg, zm, size, op),
        Native::Arith {
            zd,
            zn,
            zm,
            size,
            sub,
        } => emit_arith(asm, zd, zn, zm, size, sub),
        Native::Logical { zd, zn, zm, op } => emit_logical(asm, zd, zn, zm, op),
        Native::LogicalImm { zdn, imm, op } => emit_logical_imm(asm, zdn, imm, op),
        Native::Sel {
            zdn,
            pg,
            zn,
            zm,
            size,
        } => emit_sel(asm, zdn, pg, zn, zm, size),
        Native::Dup { zdn, rn, size } => emit_dup(asm, zdn, rn, size, base),
        Native::Cmp {
            pd,
            pg,
            zn,
            zm,
            size,
            kind,
        } => emit_cmp(asm, pd, pg, zn, zm, size, kind),
        Native::FpBinary {
            zdn,
            pg,
            zm,
            size,
            op,
        } => emit_fp_binary(asm, zdn, pg, zm, size, op, slow),
        Native::FpFma {
            zdn,
            pg,
            zm,
            za,
            size,
            sub,
        } => emit_fp_fma(asm, zdn, pg, zm, za, size, sub, slow),
        Native::LoadStore {
            zt,
            pg,
            msize,
            esize,
            addr,
            store,
            signed,
            ..
        } => emit_load_store(asm, zt, pg, msize, esize, addr, store, signed, base, slow),
        Native::Ld1r {
            zt, pg, msize, imm, ..
        } => emit_ld1r(asm, zt, pg, msize, imm, base, slow),
        Native::SmeZero { mask } => emit_sme_zero(asm, mask, slow),
        Native::Sme2Permute {
            op,
            size,
            quad,
            nreg,
            zd,
            zn,
            zm,
        } => emit_sme2_permute(asm, op, size, quad, nreg, zd, zn, zm, slow),
        Native::Sme2Rshr {
            op,
            size,
            src,
            nsrc,
            interleaved,
            shift,
            zd,
            zn,
        } => emit_sme2_rshr(asm, op, size, src, nsrc, interleaved, shift, zd, zn, slow),
        Native::Sme2Sel {
            pn,
            size,
            nreg,
            zd,
            zn,
            zm,
        } => emit_sme2_sel(asm, pn, size, nreg, zd, zn, zm, slow),
        Native::Sme2MovaMulti {
            to_vec,
            zero,
            array,
            quad,
            size,
            nreg,
            tile,
            off,
            vertical,
            zr,
            ..
        } => emit_sme2_mova_multi(
            asm, to_vec, zero, array, quad, size, nreg, tile, off, vertical, zr, base, slow,
        ),
        Native::Sme2Dot {
            op,
            dest,
            src,
            nreg,
            multi,
            off,
            zn,
            zm,
            ..
        } => emit_sme2_dot(asm, op, dest, src, nreg, multi, off, zn, zm, base, slow),
        Native::Sme2DotIndexed {
            op,
            dest,
            src,
            nreg,
            vertical,
            off,
            zn,
            zm,
            index,
            ..
        } => emit_sme2_dot_indexed(
            asm, op, dest, src, nreg, vertical, off, zn, zm, index, base, slow,
        ),
        Native::Sme2WidenMac {
            op,
            dest,
            src,
            nreg,
            multi,
            indexed,
            index,
            off,
            zn,
            zm,
            ..
        } => emit_sme2_widen_mac(
            asm, op, dest, src, nreg, multi, indexed, index, off, zn, zm, base, slow,
        ),
        Native::LdStCounter {
            zt,
            pn,
            msize,
            nregs,
            stride,
            addr,
            store,
            ..
        } => emit_ldst_counter(asm, zt, pn, msize, nregs, stride, addr, store, base, slow),
        Native::SmeMova {
            size,
            tile,
            off,
            vertical,
            pg,
            zr,
            to_vec,
            ..
        } => emit_sme_mova(asm, size, tile, off, vertical, pg, zr, to_vec, base, slow),
    }
}

/// The x86 operand width of one SveSize element.
const fn lane_size(size: SveSize) -> Size {
    match size {
        SveSize::B => Size::B8,
        SveSize::H => Size::W16,
        SveSize::S => Size::D32,
        SveSize::D => Size::Q64,
    }
}

/// Load one lane into dst at the element width.
fn load_lane(asm: &mut Assembler, dst: HReg, mem: &Mem, size: SveSize) -> Result<(), T1Error> {
    match size {
        SveSize::B => asm.movzx_rm(dst.with_size(Size::D32), mem, Size::B8)?,
        SveSize::H => asm.movzx_rm(dst.with_size(Size::D32), mem, Size::W16)?,
        SveSize::S => asm.mov_rm(dst.with_size(Size::D32), mem)?,
        SveSize::D => asm.mov_rm(dst.with_size(Size::Q64), mem)?,
    }
    Ok(())
}

/// Store the low element of src at the element width.
fn store_lane(asm: &mut Assembler, mem: &Mem, src: HReg, size: SveSize) -> Result<(), T1Error> {
    asm.mov_mr(mem, src.with_size(lane_size(size)))?;
    Ok(())
}

/// bt dword [rdi + disp], reg: set CF from a predicate bit.
///
/// The encoder has no bt/bts wrapper; both forms are two opcode bytes plus a mod=10 ModRM
/// naming [rdi + disp32], which is what the raw bytes below are.
/// Copy the low 128 bits of guest Zn into its architectural Vn view.
///
/// A Z write is a write of the whole register, so the V alias has to follow. One 16-byte load
/// and one 16-byte store from scratch `xmm0`; SSE does not touch EFLAGS, so the parked guest
/// flags stay intact. The compiler emits this after every native template selected by
/// [`Native::writes_z`], including after the helper fallback (whose interpreter path already
/// maintained the alias).
pub(crate) fn emit_v_alias(asm: &mut Assembler, zd: Reg) -> Result<(), T1Error> {
    let z = Z_OFF + i32::from(zd) * ZREG_STRIDE;
    let v = V_OFF + i32::from(zd) * VREG_STRIDE;
    load_v128(asm, 0, z)?;
    store_v128(asm, v, 0)
}

fn emit_bt(asm: &mut Assembler, disp: i32, bit: HReg) -> Result<(), T1Error> {
    let modrm = 0x80 | ((bit.num() & 7) << 3) | (STATE.num() & 7);
    asm.raw(&[0x0F, 0xA3, modrm])?;
    asm.raw(&disp.to_le_bytes())?;
    Ok(())
}

/// bts dword [rdi + disp], reg: set a predicate bit.
fn emit_bts(asm: &mut Assembler, disp: i32, bit: HReg) -> Result<(), T1Error> {
    let modrm = 0x80 | ((bit.num() & 7) << 3) | (STATE.num() & 7);
    asm.raw(&[0x0F, 0xAB, modrm])?;
    asm.raw(&disp.to_le_bytes())?;
    Ok(())
}

/// Compute the current vector length in bytes into [VL].
fn emit_vl_bytes(asm: &mut Assembler) -> Result<(), T1Error> {
    let vl = VL.with_size(Size::D32);
    let stream = asm.label();
    let done = asm.label();
    asm.mov_rm(vl, &Mem::base(STATE).disp(SVCR_OFF))?;
    asm.test_ri(vl, i64::from(SVCR_SM))?;
    asm.jcc(X86Cond::Ne, stream)?;
    // (LEN + 1) * 128 bits == (LEN + 1) * 16 bytes.
    asm.mov_rm(vl, &Mem::base(STATE).disp(ZCR_OFF))?;
    asm.and_ri(vl, 0xf)?;
    asm.add_ri(vl, 1)?;
    asm.shl_r(vl, ShiftCount::Imm(4))?;
    asm.jmp(done)?;
    asm.bind(stream)?;
    // svl_bits / 8.
    asm.mov_rm(vl, &Mem::base(STATE).disp(SVL_OFF))?;
    asm.shr_r(vl, ShiftCount::Imm(3))?;
    asm.bind(done)?;
    Ok(())
}

/// The number of elements in [VL] at size.
fn emit_elements(asm: &mut Assembler, size: SveSize) -> Result<(), T1Error> {
    emit_vl_bytes(asm)?;
    asm.shr_r(VL, ShiftCount::Imm(size.log2_bytes() as u8))?;
    Ok(())
}

/// The predicate byte-lane bit index of element ecx in edx.
fn emit_bit_index(asm: &mut Assembler, size: SveSize) -> Result<(), T1Error> {
    asm.mov_rr(HReg::EDX, HReg::ECX)?;
    let shift = size.log2_bytes();
    if shift != 0 {
        asm.shl_r(HReg::EDX, ShiftCount::Imm(shift as u8))?;
    }
    Ok(())
}

/// Emit a bounded element loop header: cmp ecx, r10d ; jae done.
fn loop_head(asm: &mut Assembler, done: Label) -> Result<(), T1Error> {
    asm.cmp_rr(HReg::ECX, VL.with_size(Size::D32))?;
    asm.jcc(X86Cond::Ae, done)?;
    Ok(())
}

/// Emit the loop tail: inc ecx ; jmp head.
fn loop_tail(asm: &mut Assembler, head: Label) -> Result<(), T1Error> {
    asm.inc_r(HReg::ECX)?;
    asm.jmp(head)?;
    Ok(())
}

/// Zero a whole predicate register slot (the architectural maximum width).
fn clear_predicate(asm: &mut Assembler, pd: Reg) -> Result<(), T1Error> {
    for word in 0..4 {
        asm.mov_mi(
            &Mem::base(STATE).disp(P_OFF + pd as i32 * PREG_STRIDE + word * 8),
            0,
            Size::Q64,
        )?;
    }
    Ok(())
}

/// PTRUE Pd.T, pattern for every pattern and element size.
fn emit_ptrue(
    asm: &mut Assembler,
    pd: Reg,
    size: SveSize,
    pattern: SvePattern,
) -> Result<(), T1Error> {
    // The architectural write replaces the whole predicate; storage above the current VL is
    // invisible, but zeroing it keeps a later VL increase from exposing stale bits.
    clear_predicate(asm, pd)?;
    emit_vl_bytes(asm)?;
    asm.shr_r(VL, ShiftCount::Imm(size.log2_bytes() as u8))?;
    match pattern {
        SvePattern::All => {}
        SvePattern::Pow2 => {
            // Largest power of two <= elements, by doubling while it fits.
            let head = asm.label();
            let done = asm.label();
            asm.mov_ri(HReg::ECX, 1)?;
            asm.bind(head)?;
            asm.mov_rr(HReg::EDX, HReg::ECX)?;
            asm.add_rr(HReg::EDX, HReg::EDX)?;
            asm.cmp_rr(HReg::EDX, VL.with_size(Size::D32))?;
            asm.jcc(X86Cond::A, done)?;
            asm.mov_rr(HReg::ECX, HReg::EDX)?;
            asm.jmp(head)?;
            asm.bind(done)?;
            asm.mov_rr(VL.with_size(Size::D32), HReg::ECX)?;
        }
        SvePattern::Vl(count) => {
            // The constraint selects nothing when it names more elements than the VL holds.
            let zero = asm.label();
            let done = asm.label();
            asm.mov_ri(HReg::EAX, i64::from(count))?;
            asm.cmp_rr(VL.with_size(Size::D32), HReg::EAX)?;
            asm.jcc(X86Cond::B, zero)?;
            asm.mov_rr(VL.with_size(Size::D32), HReg::EAX)?;
            asm.jmp(done)?;
            asm.bind(zero)?;
            asm.xor_rr(HReg::EAX, HReg::EAX)?;
            asm.mov_rr(VL.with_size(Size::D32), HReg::EAX)?;
            asm.bind(done)?;
        }
        SvePattern::Imm(count) => {
            // The constraint selects nothing when it names more elements than the VL holds.
            let zero = asm.label();
            let done = asm.label();
            asm.mov_ri(HReg::EAX, i64::from(count))?;
            asm.cmp_rr(VL.with_size(Size::D32), HReg::EAX)?;
            asm.jcc(X86Cond::B, zero)?;
            asm.mov_rr(VL.with_size(Size::D32), HReg::EAX)?;
            asm.jmp(done)?;
            asm.bind(zero)?;
            asm.xor_rr(HReg::EAX, HReg::EAX)?;
            asm.mov_rr(VL.with_size(Size::D32), HReg::EAX)?;
            asm.bind(done)?;
        }
        SvePattern::Mul4 => asm.and_ri(VL.with_size(Size::D32), -4)?,
        SvePattern::Mul3 => {
            // elements - elements % 3, with the unsigned divide the interpreter uses.
            asm.mov_rr(HReg::EAX, VL.with_size(Size::D32))?;
            asm.xor_rr(HReg::EDX, HReg::EDX)?;
            asm.mov_ri(HReg::ECX, 3)?;
            asm.div_r(HReg::ECX)?;
            asm.sub_rr(VL.with_size(Size::D32), HReg::EDX)?;
        }
    }
    // Build the prefix while the count is in r10d: set bit e * element-bytes for e < count.
    let head = asm.label();
    let done = asm.label();
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    emit_bit_index(asm, size)?;
    emit_bts(asm, P_OFF + pd as i32 * PREG_STRIDE, HReg::EDX)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    Ok(())
}

/// Zero the 2048-bit storage above the live VL after an unpredicated vector write.
///
/// The interpreter builds these destinations from a zero staging vector, so the bytes above the
/// current VL are zero even though the architecture cannot observe them. Matching that keeps the
/// differential state comparisons exact when a later ZCR_EL1 write raises the VL.
fn emit_zero_tail(asm: &mut Assembler, zd: Reg, size: SveSize) -> Result<(), T1Error> {
    emit_zero_tail_bytes(asm, zd, size.bytes())
}

/// The zero-tail pass for an element width that is not one of the four SVE sizes (the
/// 128-bit element form of the SME2 permutes).
fn emit_zero_tail_bytes(asm: &mut Assembler, zd: Reg, bytes: u32) -> Result<(), T1Error> {
    let head = asm.label();
    let done = asm.label();
    asm.mov_rr(HReg::ECX, VL.with_size(Size::D32))?;
    let shift = bytes.trailing_zeros();
    if shift != 0 {
        asm.shl_r(HReg::ECX, ShiftCount::Imm(shift as u8))?;
    }
    asm.bind(head)?;
    asm.alu_ri(AluOp::Cmp, HReg::ECX, i64::from(ZREG_STRIDE))?;
    asm.jcc(X86Cond::Ae, done)?;
    asm.mov_mi(
        &Mem::base(STATE)
            .disp(Z_OFF + zd as i32 * ZREG_STRIDE)
            .index(HReg::RCX, 1)?,
        0,
        Size::Q64,
    )?;
    asm.alu_ri(AluOp::Add, HReg::ECX, 8)?;
    asm.jmp(head)?;
    asm.bind(done)?;
    Ok(())
}

/// The predicated ADD/SUB/AND/ORR/EOR group, merging inactive elements.
fn emit_predicated(
    asm: &mut Assembler,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    op: SvePredOp,
) -> Result<(), T1Error> {
    emit_elements(asm, size)?;
    let head = asm.label();
    let skip = asm.label();
    let done = asm.label();
    let scale = size.bytes() as u8;
    let dst = Mem::base(STATE)
        .disp(Z_OFF + zdn as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let src = Mem::base(STATE)
        .disp(Z_OFF + zm as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    emit_bit_index(asm, size)?;
    emit_bt(asm, P_OFF + pg as i32 * PREG_STRIDE, HReg::EDX)?;
    asm.jcc(X86Cond::Ae, skip)?;
    load_lane(asm, HReg::RAX, &dst, size)?;
    let alu = match op {
        SvePredOp::Add => AluOp::Add,
        SvePredOp::Sub => AluOp::Sub,
        SvePredOp::And => AluOp::And,
        SvePredOp::Orr => AluOp::Or,
        SvePredOp::Eor => AluOp::Xor,
    };
    asm.alu_rm(alu, HReg::RAX.with_size(lane_size(size)), &src)?;
    store_lane(asm, &dst, HReg::RAX, size)?;
    asm.bind(skip)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    Ok(())
}

/// Unpredicated element-wise ADD/SUB; every lane of the current VL is written.
fn emit_arith(
    asm: &mut Assembler,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    sub: bool,
) -> Result<(), T1Error> {
    emit_elements(asm, size)?;
    let head = asm.label();
    let done = asm.label();
    let scale = size.bytes() as u8;
    let dst = Mem::base(STATE)
        .disp(Z_OFF + zd as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let a = Mem::base(STATE)
        .disp(Z_OFF + zn as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let b = Mem::base(STATE)
        .disp(Z_OFF + zm as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    load_lane(asm, HReg::RAX, &a, size)?;
    asm.alu_rm(
        if sub { AluOp::Sub } else { AluOp::Add },
        HReg::RAX.with_size(lane_size(size)),
        &b,
    )?;
    store_lane(asm, &dst, HReg::RAX, size)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    emit_zero_tail(asm, zd, size)?;
    Ok(())
}

/// Unpredicated AND/ORR/EOR/BIC over the 64-bit lanes of the live VL.
///
/// The class has no element size: every bit of the register is written, and the storage above
/// the live VL is zeroed like the other unpredicated whole-register templates.
fn emit_logical(
    asm: &mut Assembler,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    op: SveLogicalOp,
) -> Result<(), T1Error> {
    emit_elements(asm, SveSize::D)?;
    let head = asm.label();
    let done = asm.label();
    let dst = Mem::base(STATE)
        .disp(Z_OFF + zd as i32 * ZREG_STRIDE)
        .index(HReg::RCX, 8)?;
    let a = Mem::base(STATE)
        .disp(Z_OFF + zn as i32 * ZREG_STRIDE)
        .index(HReg::RCX, 8)?;
    let b = Mem::base(STATE)
        .disp(Z_OFF + zm as i32 * ZREG_STRIDE)
        .index(HReg::RCX, 8)?;
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    load_lane(asm, HReg::RAX, &a, SveSize::D)?;
    load_lane(asm, HReg::R11, &b, SveSize::D)?;
    match op {
        SveLogicalOp::And => asm.alu_rr(AluOp::And, HReg::RAX, HReg::R11)?,
        SveLogicalOp::Orr => asm.alu_rr(AluOp::Or, HReg::RAX, HReg::R11)?,
        SveLogicalOp::Eor => asm.alu_rr(AluOp::Xor, HReg::RAX, HReg::R11)?,
        SveLogicalOp::Bic => {
            // BIC is AndNot: a & ~b.
            asm.alu_ri(AluOp::Xor, HReg::R11, -1)?;
            asm.alu_rr(AluOp::And, HReg::RAX, HReg::R11)?;
        }
    }
    store_lane(asm, &dst, HReg::RAX, SveSize::D)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    emit_zero_tail(asm, zd, SveSize::D)?;
    Ok(())
}

/// Unpredicated AND/ORR/EOR with a modified immediate over the 64-bit lanes of the live VL.
fn emit_logical_imm(
    asm: &mut Assembler,
    zdn: Reg,
    imm: u64,
    op: SveLogicalImmOp,
) -> Result<(), T1Error> {
    emit_elements(asm, SveSize::D)?;
    asm.mov_ri(HReg::R11.with_size(Size::Q64), imm as i64)?;
    let head = asm.label();
    let done = asm.label();
    let dst = Mem::base(STATE)
        .disp(Z_OFF + zdn as i32 * ZREG_STRIDE)
        .index(HReg::RCX, 8)?;
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    load_lane(asm, HReg::RAX, &dst, SveSize::D)?;
    let alu = match op {
        SveLogicalImmOp::And => AluOp::And,
        SveLogicalImmOp::Orr => AluOp::Or,
        SveLogicalImmOp::Eor => AluOp::Xor,
    };
    asm.alu_rr(alu, HReg::RAX, HReg::R11)?;
    store_lane(asm, &dst, HReg::RAX, SveSize::D)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    emit_zero_tail(asm, zdn, SveSize::D)?;
    Ok(())
}

/// SEL Zdn.T, Pg, Zn.T, Zm.T: active lanes take Zn, inactive lanes take Zm.
fn emit_sel(
    asm: &mut Assembler,
    zdn: Reg,
    pg: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), T1Error> {
    emit_elements(asm, size)?;
    let head = asm.label();
    let from_zm = asm.label();
    let then = asm.label();
    let done = asm.label();
    let scale = size.bytes() as u8;
    let dst = Mem::base(STATE)
        .disp(Z_OFF + zdn as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let src_n = Mem::base(STATE)
        .disp(Z_OFF + zn as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let src_m = Mem::base(STATE)
        .disp(Z_OFF + zm as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    emit_bit_index(asm, size)?;
    emit_bt(asm, P_OFF + pg as i32 * PREG_STRIDE, HReg::EDX)?;
    asm.jcc(X86Cond::Ae, from_zm)?;
    load_lane(asm, HReg::RAX, &src_n, size)?;
    asm.jmp(then)?;
    asm.bind(from_zm)?;
    load_lane(asm, HReg::RAX, &src_m, size)?;
    asm.bind(then)?;
    store_lane(asm, &dst, HReg::RAX, size)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    emit_zero_tail(asm, zdn, size)?;
    Ok(())
}

/// DUP Zdn.T, Rn: broadcast the scalar to every element of the live VL.
///
/// Rn is read from the host register the compiler selected, not from CpuState: a static home may
/// hold a value the scalar template wrote but has not spilled yet (the CLI's dup loop writes
/// w0..w11 immediately before DUP).
fn emit_dup(
    asm: &mut Assembler,
    zdn: Reg,
    rn: Reg,
    size: SveSize,
    base: HReg,
) -> Result<(), T1Error> {
    emit_elements(asm, size)?;
    if rn == 31 {
        asm.xor_rr(HReg::RAX, HReg::RAX)?;
    } else {
        asm.mov_rr(HReg::RAX, base.with_size(Size::Q64))?;
    }
    let head = asm.label();
    let done = asm.label();
    let scale = size.bytes() as u8;
    let dst = Mem::base(STATE)
        .disp(Z_OFF + zdn as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    store_lane(asm, &dst, HReg::RAX, size)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    emit_zero_tail(asm, zdn, size)?;
    Ok(())
}

/// CMPEQ/CMPGT/CMPGE/CMPLT/CMPLE Pd.T, Pg/Z, Zn.T, Zm.T.
///
/// The destination predicate is zeroed first (the architectural Pg/Z form); plan() only selects
/// this template when Pd and Pg are different registers, so the governing predicate survives.
fn emit_cmp(
    asm: &mut Assembler,
    pd: Reg,
    pg: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    kind: SveCmpKind,
) -> Result<(), T1Error> {
    clear_predicate(asm, pd)?;
    emit_elements(asm, size)?;
    let head = asm.label();
    let set = asm.label();
    let skip = asm.label();
    let done = asm.label();
    let scale = size.bytes() as u8;
    let a_mem = Mem::base(STATE)
        .disp(Z_OFF + zn as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let b_mem = Mem::base(STATE)
        .disp(Z_OFF + zm as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let dst = P_OFF + pd as i32 * PREG_STRIDE;
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    emit_bit_index(asm, size)?;
    emit_bt(asm, P_OFF + pg as i32 * PREG_STRIDE, HReg::EDX)?;
    asm.jcc(X86Cond::Ae, skip)?;
    load_lane(asm, HReg::RAX, &a_mem, size)?;
    load_lane(asm, HReg::R11, &b_mem, size)?;
    // Equality compares raw bits; the ordering relations compare signed element values, so
    // narrow elements are sign-extended to 64 bits first.
    if matches!(
        kind,
        SveCmpKind::Gt | SveCmpKind::Ge | SveCmpKind::Lt | SveCmpKind::Le
    ) {
        match size {
            SveSize::B => {
                asm.movsx_rr(HReg::RAX, HReg::RAX.with_size(Size::B8))?;
                asm.movsx_rr(HReg::R11, HReg::R11.with_size(Size::B8))?;
            }
            SveSize::H => {
                asm.movsx_rr(HReg::RAX, HReg::RAX.with_size(Size::W16))?;
                asm.movsx_rr(HReg::R11, HReg::R11.with_size(Size::W16))?;
            }
            SveSize::S => {
                asm.movsxd_rr(HReg::RAX, HReg::RAX.with_size(Size::D32))?;
                asm.movsxd_rr(HReg::R11, HReg::R11.with_size(Size::D32))?;
            }
            SveSize::D => {}
        }
    }
    asm.cmp_rr(HReg::RAX, HReg::R11)?;
    let cond = match kind {
        SveCmpKind::Eq => X86Cond::E,
        SveCmpKind::Ne => X86Cond::Ne,
        SveCmpKind::Gt => X86Cond::G,
        SveCmpKind::Ge => X86Cond::Ge,
        SveCmpKind::Lt => X86Cond::L,
        SveCmpKind::Le => X86Cond::Le,
    };
    asm.jcc(cond, set)?;
    asm.jmp(skip)?;
    asm.bind(set)?;
    emit_bit_index(asm, size)?;
    emit_bts(asm, dst, HReg::EDX)?;
    asm.bind(skip)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    emit_cmp_flags(asm, dst, pg, size)?;
    Ok(())
}

/// PSTATE.NZCV from PredTest(Pg, result): N is the result bit of the first governing element,
/// Z is "no result bit" (the result is already zero outside Pg), C is the inverse of the result
/// bit of the last governing element (set when no element governs) and V is 0. `r10` still
/// holds the element count of the current VL.
fn emit_cmp_flags(asm: &mut Assembler, dst: i32, pg: Reg, size: SveSize) -> Result<(), T1Error> {
    let pg_disp = P_OFF + pg as i32 * PREG_STRIDE;
    // r11d accumulates the image: C starts set (no governing element) and bit 0 marks "the
    // first governing element is still to come".
    asm.mov_ri(HReg::R11.with_size(Size::D32), (1i64 << 29) | 1)?;
    let head = asm.label();
    let next = asm.label();
    let done = asm.label();
    let not_first = asm.label();
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    emit_bit_index(asm, size)?;
    emit_bt(asm, pg_disp, HReg::EDX)?;
    asm.jcc(X86Cond::Ae, next)?;
    // eax = the result bit of this governing element.
    emit_bt(asm, dst, HReg::EDX)?;
    asm.setcc(X86Cond::B, HReg::EAX.with_size(Size::B8))?;
    asm.movzx_rr(HReg::EAX, HReg::EAX.with_size(Size::B8))?;
    asm.test_ri(HReg::R11.with_size(Size::D32), 1)?;
    asm.jcc(X86Cond::E, not_first)?;
    // The first governing element: N = its result bit.
    asm.mov_rr(HReg::EDX, HReg::EAX)?;
    asm.shl_r(HReg::EDX, ShiftCount::Imm(31))?;
    asm.alu_rr(AluOp::Or, HReg::R11.with_size(Size::D32), HReg::EDX)?;
    asm.and_ri(HReg::R11.with_size(Size::D32), !1i64)?;
    asm.bind(not_first)?;
    // C = NOT this element's result bit (the last one seen wins).
    asm.and_ri(HReg::R11.with_size(Size::D32), !(1i64 << 29))?;
    asm.xor_ri(HReg::EAX, 1)?;
    asm.shl_r(HReg::EAX, ShiftCount::Imm(29))?;
    asm.alu_rr(AluOp::Or, HReg::R11.with_size(Size::D32), HReg::EAX)?;
    asm.bind(next)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    asm.and_ri(HReg::R11.with_size(Size::D32), !1i64)?;

    // Z: every one of the four result words is zero.
    asm.mov_rm(HReg::RDX, &Mem::base(STATE).disp(dst))?;
    for word in 1..4 {
        asm.alu_rm(AluOp::Or, HReg::RDX, &Mem::base(STATE).disp(dst + word * 8))?;
    }
    asm.setcc(X86Cond::E, HReg::ECX.with_size(Size::B8))?;
    asm.movzx_rr(HReg::ECX, HReg::ECX.with_size(Size::B8))?;
    asm.shl_r(HReg::ECX, ShiftCount::Imm(30))?;
    asm.alu_rr(AluOp::Or, HReg::R11.with_size(Size::D32), HReg::ECX)?;

    // V is zero, so the packed word is the PSTATE.NZCV image; T1 keeps it in host form.
    asm.mov_rr(HReg::EAX, HReg::R11.with_size(Size::D32))?;
    crate::compiler::emit_nzcv_store_arm_as_host(asm)?;
    Ok(())
}

// ---------------------------------------------------------------- floating point

/// prefix opcode /r on two XMM registers.
fn sse_rr(
    asm: &mut Assembler,
    prefix: &[u8],
    opcode: &[u8],
    dst: u8,
    src: u8,
) -> Result<(), T1Error> {
    debug_assert!(dst < 8 && src < 8, "the templates only use xmm0..xmm7");
    asm.raw(prefix)?;
    asm.raw(opcode)?;
    asm.raw(&[0xC0 | ((dst & 7) << 3) | (src & 7)])?;
    Ok(())
}

/// movd xmm, r32.
fn movd_xmm_gpr(asm: &mut Assembler, xmm: u8, gpr: HReg) -> Result<(), T1Error> {
    debug_assert!(xmm < 8 && gpr.num() < 8);
    asm.raw(&[0x66, 0x0F, 0x6E])?;
    asm.raw(&[0xC0 | ((xmm & 7) << 3) | (gpr.num() & 7)])?;
    Ok(())
}

/// movd r32, xmm.
fn movd_gpr_xmm(asm: &mut Assembler, gpr: HReg, xmm: u8) -> Result<(), T1Error> {
    debug_assert!(xmm < 8 && gpr.num() < 8);
    asm.raw(&[0x66, 0x0F, 0x7E])?;
    asm.raw(&[0xC0 | ((xmm & 7) << 3) | (gpr.num() & 7)])?;
    Ok(())
}

/// movq xmm, r64.
fn movq_xmm_gpr(asm: &mut Assembler, xmm: u8, gpr: HReg) -> Result<(), T1Error> {
    debug_assert!(xmm < 8 && gpr.num() < 8);
    asm.raw(&[0x66, 0x48, 0x0F, 0x6E])?;
    asm.raw(&[0xC0 | ((xmm & 7) << 3) | (gpr.num() & 7)])?;
    Ok(())
}

/// movq r64, xmm.
fn movq_gpr_xmm(asm: &mut Assembler, gpr: HReg, xmm: u8) -> Result<(), T1Error> {
    debug_assert!(xmm < 8 && gpr.num() < 8);
    asm.raw(&[0x66, 0x48, 0x0F, 0x7E])?;
    asm.raw(&[0xC0 | ((xmm & 7) << 3) | (gpr.num() & 7)])?;
    Ok(())
}

/// stmxcsr [rsp + disp32].
fn stmxcsr_at(asm: &mut Assembler, disp: i32) -> Result<(), T1Error> {
    asm.raw(&[0x0F, 0xAE, 0x9C, 0x24])?;
    asm.raw(&disp.to_le_bytes())?;
    Ok(())
}

/// ldmxcsr [rsp + disp32].
fn ldmxcsr_at(asm: &mut Assembler, disp: i32) -> Result<(), T1Error> {
    asm.raw(&[0x0F, 0xAE, 0x94, 0x24])?;
    asm.raw(&disp.to_le_bytes())?;
    Ok(())
}

/// Move a 32- or 64-bit scalar between a GP register and an XMM register.
fn to_xmm(asm: &mut Assembler, size: SveSize, xmm: u8, gpr: HReg) -> Result<(), T1Error> {
    if size == SveSize::D {
        movq_xmm_gpr(asm, xmm, gpr)
    } else {
        movd_xmm_gpr(asm, xmm, gpr)
    }
}

/// Move a 32- or 64-bit scalar result out of an XMM register.
fn from_xmm(asm: &mut Assembler, size: SveSize, gpr: HReg, xmm: u8) -> Result<(), T1Error> {
    if size == SveSize::D {
        movq_gpr_xmm(asm, gpr, xmm)
    } else {
        movd_gpr_xmm(asm, gpr, xmm)
    }
}

/// Fail the fast path when the lane in rax is NaN or infinity.
fn fp_check_finite(asm: &mut Assembler, size: SveSize, fail: Label) -> Result<(), T1Error> {
    if size == SveSize::D {
        asm.mov_rr(HReg::R11, HReg::RAX)?;
        asm.shr_r(HReg::R11, ShiftCount::Imm(52))?;
        asm.and_ri(HReg::R11.with_size(Size::D32), 0x7ff)?;
        asm.alu_ri(AluOp::Cmp, HReg::R11.with_size(Size::D32), 0x7ff)?;
    } else {
        asm.mov_rr(HReg::R11.with_size(Size::D32), HReg::EAX)?;
        asm.shr_r(HReg::R11.with_size(Size::D32), ShiftCount::Imm(23))?;
        asm.and_ri(HReg::R11.with_size(Size::D32), 0xff)?;
        asm.alu_ri(AluOp::Cmp, HReg::R11.with_size(Size::D32), 0xff)?;
    }
    asm.jcc(X86Cond::E, fail)?;
    Ok(())
}

/// One predicated FP binary operation with the exactness guard.
fn emit_fp_binary(
    asm: &mut Assembler,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    op: SveFpBinaryOp,
    slow: Label,
) -> Result<(), T1Error> {
    let fail = asm.label();
    fp_prologue(asm, slow, fail, size)?;
    emit_elements(asm, size)?;
    let head = asm.label();
    let skip = asm.label();
    let no_boundary = asm.label();
    let done = asm.label();
    let scale = size.bytes() as u8;
    let dst = Mem::base(STATE)
        .disp(Z_OFF + zdn as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let src = Mem::base(STATE)
        .disp(Z_OFF + zm as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let scratch = Mem::base(HReg::RSP).index(HReg::RCX, scale)?;
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    emit_bit_index(asm, size)?;
    emit_bt(asm, P_OFF + pg as i32 * PREG_STRIDE, HReg::EDX)?;
    asm.jcc(X86Cond::Ae, skip)?;
    load_lane(asm, HReg::RAX, &dst, size)?;
    fp_check_finite(asm, size, fail)?;
    to_xmm(asm, size, FX0, HReg::RAX)?;
    load_lane(asm, HReg::RAX, &src, size)?;
    fp_check_finite(asm, size, fail)?;
    to_xmm(asm, size, FX1, HReg::RAX)?;
    let (prefix, opcode): (&[u8], &[u8]) = match (size, op) {
        (SveSize::D, SveFpBinaryOp::Add) => (&[0xF2], &[0x0F, 0x58]),
        (SveSize::D, SveFpBinaryOp::Sub) => (&[0xF2], &[0x0F, 0x5C]),
        (SveSize::D, SveFpBinaryOp::Mul) => (&[0xF2], &[0x0F, 0x59]),
        (SveSize::D, SveFpBinaryOp::Div) => (&[0xF2], &[0x0F, 0x5E]),
        (_, SveFpBinaryOp::Add) => (&[0xF3], &[0x0F, 0x58]),
        (_, SveFpBinaryOp::Sub) => (&[0xF3], &[0x0F, 0x5C]),
        (_, SveFpBinaryOp::Mul) => (&[0xF3], &[0x0F, 0x59]),
        (_, SveFpBinaryOp::Div) => (&[0xF3], &[0x0F, 0x5E]),
        _ => unreachable!("plan() only selects the FP binary operations"),
    };
    sse_rr(asm, prefix, opcode, FX0, FX1)?;
    fp_finish_lane(asm, size, FX0, &scratch, &fail, &no_boundary)?;
    asm.bind(skip)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    fp_commit(asm, size, &dst, pg)?;
    let end = asm.label();
    fp_epilogue(asm, end)?;
    fp_fail(asm, fail, slow)?;
    asm.bind(end)?;
    Ok(())
}

/// One predicated FMLA/FMLS with the exactness guard.
#[allow(clippy::too_many_arguments)]
fn emit_fp_fma(
    asm: &mut Assembler,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    za: Reg,
    size: SveSize,
    sub: bool,
    slow: Label,
) -> Result<(), T1Error> {
    let fail = asm.label();
    fp_prologue(asm, slow, fail, size)?;
    emit_elements(asm, size)?;
    let head = asm.label();
    let skip = asm.label();
    let no_boundary = asm.label();
    let done = asm.label();
    let scale = size.bytes() as u8;
    let dst = Mem::base(STATE)
        .disp(Z_OFF + zdn as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let a = Mem::base(STATE)
        .disp(Z_OFF + za as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let b = Mem::base(STATE)
        .disp(Z_OFF + zm as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let scratch = Mem::base(HReg::RSP).index(HReg::RCX, scale)?;
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    emit_bit_index(asm, size)?;
    emit_bt(asm, P_OFF + pg as i32 * PREG_STRIDE, HReg::EDX)?;
    asm.jcc(X86Cond::Ae, skip)?;
    // The addend (Zdn) goes to xmm2, the multiplicands (Za, Zm) to xmm0/xmm1.
    load_lane(asm, HReg::RAX, &dst, size)?;
    fp_check_finite(asm, size, fail)?;
    to_xmm(asm, size, FX2, HReg::RAX)?;
    load_lane(asm, HReg::RAX, &a, size)?;
    fp_check_finite(asm, size, fail)?;
    to_xmm(asm, size, FX0, HReg::RAX)?;
    load_lane(asm, HReg::RAX, &b, size)?;
    fp_check_finite(asm, size, fail)?;
    to_xmm(asm, size, FX1, HReg::RAX)?;
    scalar_fma(asm, size, sub, FX2, FX0, FX1)?;
    fp_finish_lane(asm, size, FX2, &scratch, &fail, &no_boundary)?;
    asm.bind(skip)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    fp_commit(asm, size, &dst, pg)?;
    let end = asm.label();
    fp_epilogue(asm, end)?;
    fp_fail(asm, fail, slow)?;
    asm.bind(end)?;
    Ok(())
}

/// Save the host MXCSR, accept only the default FP environment and clear the host flags.
fn fp_prologue(
    asm: &mut Assembler,
    slow: Label,
    fail: Label,
    size: SveSize,
) -> Result<(), T1Error> {
    asm.alu_mi(AluOp::Cmp, &Mem::base(STATE).disp(FPCR_OFF), 0, Size::D32)?;
    asm.jcc(X86Cond::Ne, slow)?;
    asm.alu_ri(AluOp::Sub, HReg::RSP, 288)?;
    asm.mov_mi(&Mem::base(HReg::RSP).disp(256), 0, Size::D32)?;
    asm.mov_mi(&Mem::base(HReg::RSP).disp(264), MXCSR_DEFAULT, Size::D32)?;
    stmxcsr_at(asm, 260)?;
    asm.mov_rm(HReg::EAX, &Mem::base(HReg::RSP).disp(260))?;
    // Under `T1Config::fp_trap` the caller's word has the invalid, divide-by-zero, overflow
    // and underflow traps armed: accept that too. The masked default is loaded below either
    // way and the caller's word comes back on every exit.
    asm.alu_ri(AluOp::Or, HReg::EAX, 0x0e80)?;
    asm.and_ri(HReg::EAX, MXCSR_DEFAULT)?;
    asm.alu_ri(AluOp::Cmp, HReg::EAX, MXCSR_DEFAULT)?;
    asm.jcc(X86Cond::Ne, fail)?;
    ldmxcsr_at(asm, 264)?;
    // min_normal and the absolute-value mask, kept on the frame because they are 64-bit
    // immediates that the per-lane boundary check compares against.
    let (abs_mask, min_normal) = if size == SveSize::D {
        (0x7fff_ffff_ffff_ffffu64, 0x0010_0000_0000_0000u64)
    } else {
        (0x7fff_ffffu64, 0x0080_0000u64)
    };
    asm.mov_ri(HReg::RAX, abs_mask as i64)?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(272), HReg::RAX)?;
    asm.mov_ri(HReg::RAX, min_normal as i64)?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(280), HReg::RAX)?;
    Ok(())
}

/// Check the lane result in an XMM register, fold its exception flags into the frame slot and
/// stage it. Every branch here is before any architectural write.
fn fp_finish_lane(
    asm: &mut Assembler,
    size: SveSize,
    result: u8,
    scratch: &Mem,
    fail: &Label,
    no_boundary: &Label,
) -> Result<(), T1Error> {
    from_xmm(asm, size, HReg::RAX, result)?;
    stmxcsr_at(asm, 268)?;
    asm.mov_rm(HReg::EDX, &Mem::base(HReg::RSP).disp(268))?;
    asm.test_ri(HReg::EDX, 1)?;
    asm.jcc(X86Cond::Ne, *fail)?;
    // Tininess before rounding: an inexact result that rounds exactly to min_normal may have
    // underflowed architecturally even though x86 reported no underflow.
    asm.mov_rr(HReg::R11.with_size(Size::D32), HReg::EDX)?;
    asm.and_ri(HReg::R11.with_size(Size::D32), 0x30)?;
    asm.alu_ri(AluOp::Cmp, HReg::R11.with_size(Size::D32), 0x20)?;
    asm.jcc(X86Cond::Ne, *no_boundary)?;
    if size == SveSize::D {
        asm.mov_rr(HReg::R11, HReg::RAX)?;
        asm.alu_rm(AluOp::And, HReg::R11, &Mem::base(HReg::RSP).disp(272))?;
        asm.alu_rm(AluOp::Cmp, HReg::R11, &Mem::base(HReg::RSP).disp(280))?;
    } else {
        asm.mov_rr(HReg::R11.with_size(Size::D32), HReg::EAX)?;
        asm.and_ri(HReg::R11.with_size(Size::D32), 0x7fff_ffff)?;
        asm.alu_rm(
            AluOp::Cmp,
            HReg::R11.with_size(Size::D32),
            &Mem::base(HReg::RSP).disp(280),
        )?;
    }
    asm.jcc(X86Cond::E, *fail)?;
    asm.bind(*no_boundary)?;
    store_lane(asm, scratch, HReg::RAX, size)?;
    // FPSR |= IOC | (DZ << 1) | ...: IE stays in bit 0, the other four shift down one and the
    // x86-only denormal-operand flag is dropped.
    asm.mov_rr(HReg::EAX, HReg::EDX)?;
    asm.and_ri(HReg::EAX, 1)?;
    asm.shr_r(HReg::EDX, ShiftCount::Imm(1))?;
    asm.and_ri(HReg::EDX, 0x1e)?;
    asm.alu_rr(AluOp::Or, HReg::EAX, HReg::EDX)?;
    asm.alu_mr(AluOp::Or, &Mem::base(HReg::RSP).disp(256), HReg::EAX)?;
    Ok(())
}

/// Stage-to-register pass: copy every active lane from the frame scratch into Zdn.
fn fp_commit(asm: &mut Assembler, size: SveSize, dst: &Mem, pg: Reg) -> Result<(), T1Error> {
    let head = asm.label();
    let skip = asm.label();
    let done = asm.label();
    let scale = size.bytes() as u8;
    let scratch = Mem::base(HReg::RSP).index(HReg::RCX, scale)?;
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    emit_bit_index(asm, size)?;
    emit_bt(asm, P_OFF + pg as i32 * PREG_STRIDE, HReg::EDX)?;
    asm.jcc(X86Cond::Ae, skip)?;
    load_lane(asm, HReg::RAX, &scratch, size)?;
    store_lane(asm, dst, HReg::RAX, size)?;
    asm.bind(skip)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    Ok(())
}

/// Restore the host MXCSR, release the frame, fold the accumulated flags into FPSR and jump
/// past the cold fallback block that follows in the instruction stream.
fn fp_epilogue(asm: &mut Assembler, end: Label) -> Result<(), T1Error> {
    asm.mov_rm(HReg::EAX, &Mem::base(HReg::RSP).disp(256))?;
    ldmxcsr_at(asm, 260)?;
    asm.alu_ri(AluOp::Add, HReg::RSP, 288)?;
    asm.alu_mr(AluOp::Or, &Mem::base(STATE).disp(FPSR_OFF), HReg::EAX)?;
    asm.jmp(end)?;
    Ok(())
}

/// The cold branch: restore the host MXCSR and frame, then take the helper fallback.
fn fp_fail(asm: &mut Assembler, fail: Label, slow: Label) -> Result<(), T1Error> {
    asm.bind(fail)?;
    ldmxcsr_at(asm, 260)?;
    asm.alu_ri(AluOp::Add, HReg::RSP, 288)?;
    asm.jmp(slow)?;
    Ok(())
}

/// dst = src2 * src3 + dst (or the negated-product FMLS form), one rounding.
fn scalar_fma(
    asm: &mut Assembler,
    size: SveSize,
    negate: bool,
    dst: u8,
    src2: u8,
    src3: u8,
) -> Result<(), T1Error> {
    let opcode = if negate { 0xBDu8 } else { 0xB9u8 };
    let w = if size == SveSize::D { 0x80u8 } else { 0x00 };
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
    Ok(())
}

// ---------------------------------------------------------------- SME

/// ZERO {mask}: clear every ZA row selected by the mask.
fn emit_sme_zero(asm: &mut Assembler, mask: u8, slow: Label) -> Result<(), T1Error> {
    asm.mov_rm(HReg::EAX, &Mem::base(STATE).disp(SVCR_OFF))?;
    asm.test_ri(HReg::EAX, i64::from(SVCR_ZA))?;
    asm.jcc(X86Cond::E, slow)?;
    // Save the state pointer, walk the 64 rows with rdi as the destination and dl as the
    // rotating mask byte. rep stosq zeroes one 64-byte row per selected bit.
    asm.mov_rr(HReg::R11, HReg::RDI)?;
    asm.lea(HReg::RDI, &Mem::base(STATE).disp(ZA_OFF))?;
    asm.mov_ri(HReg::EDX, i64::from(mask))?;
    asm.xor_rr(HReg::R10D, HReg::R10D)?;
    let head = asm.label();
    let skip = asm.label();
    let next = asm.label();
    asm.bind(head)?;
    asm.test_ri(HReg::EDX, 1)?;
    asm.jcc(X86Cond::E, skip)?;
    asm.xor_rr(HReg::EAX, HReg::EAX)?;
    asm.mov_ri(HReg::ECX, 8)?;
    asm.raw(&[0xF3, 0x48, 0xAB])?; // rep stosq
    asm.jmp(next)?;
    asm.bind(skip)?;
    asm.alu_ri(AluOp::Add, HReg::RDI, i64::from(ZA_ROW))?;
    asm.bind(next)?;
    asm.ror_r(HReg::EDX.with_size(Size::B8), ShiftCount::One)?;
    asm.inc_r(HReg::R10D)?;
    asm.alu_ri(AluOp::Cmp, HReg::R10D, i64::from(ZA_ROW_COUNT))?;
    asm.jcc(X86Cond::Ne, head)?;
    asm.mov_rr(HReg::RDI, HReg::R11)?;
    Ok(())
}

/// MOVA between a ZA tile slice and a Z register, B/H/S/D.
#[allow(clippy::too_many_arguments)]
fn emit_sme_mova(
    asm: &mut Assembler,
    size: SveSize,
    tile: u8,
    off: u8,
    vertical: bool,
    pg: Reg,
    zr: Reg,
    to_vec: bool,
    base: HReg,
    slow: Label,
) -> Result<(), T1Error> {
    asm.mov_rm(HReg::EAX, &Mem::base(STATE).disp(SVCR_OFF))?;
    asm.and_ri(HReg::EAX, i64::from(SVCR_SM | SVCR_ZA))?;
    asm.alu_ri(AluOp::Cmp, HReg::EAX, i64::from(SVCR_SM | SVCR_ZA))?;
    asm.jcc(X86Cond::Ne, slow)?;
    // Slice geometry: index = (Ws + off) mod rows_per_tile, where rows_per_tile is 64 >> esz.
    let esz = size.log2_bytes();
    let rows_per_tile = (ZA_ROW_COUNT as u32) >> esz;
    let tiles = 1u32 << esz;
    // The compiler hands non-home Ws in r11; it is read here before r11 becomes the ZA cursor.
    if base.num() != 31 {
        asm.mov_rr(HReg::EAX, base.with_size(Size::D32))?;
    } else {
        asm.xor_rr(HReg::EAX, HReg::EAX)?;
    }
    asm.alu_ri(AluOp::Add, HReg::EAX, i64::from(off))?;
    asm.and_ri(HReg::EAX, i64::from(rows_per_tile - 1))?;
    if vertical {
        asm.shl_r(HReg::EAX, ShiftCount::Imm(esz as u8))?;
    } else {
        asm.shl_r(HReg::EAX, ShiftCount::Imm(esz as u8 + 6))?;
    }
    asm.alu_ri(AluOp::Add, HReg::EAX, i64::from(ZA_OFF))?;
    asm.mov_rr(HReg::R11, HReg::RDI)?;
    asm.alu_rr(AluOp::Add, HReg::R11, HReg::RAX)?;
    let elements = rows_per_tile;
    // r10 is free here: MOVA does not read the VL. Keep the element count for the loop bound.
    asm.mov_ri(HReg::R10.with_size(Size::D32), i64::from(elements))?;
    let scale = size.bytes() as u8;
    let z_mem = Mem::base(STATE)
        .disp(Z_OFF + zr as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    let za_mem = if vertical {
        Mem::base(HReg::R11).disp(i32::from(tile) * ZA_ROW)
    } else {
        match Mem::base(HReg::R11)
            .disp(i32::from(tile) * ZA_ROW)
            .index(HReg::RCX, scale)
        {
            Ok(mem) => mem,
            Err(_) => return Err(T1Error::CacheImage("bad MOVA address")),
        }
    };
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    let head = asm.label();
    let skip = asm.label();
    let done = asm.label();
    asm.bind(head)?;
    asm.cmp_rr(HReg::ECX, HReg::R10.with_size(Size::D32))?;
    asm.jcc(X86Cond::Ae, done)?;
    emit_bit_index(asm, size)?;
    emit_bt(asm, P_OFF + pg as i32 * PREG_STRIDE, HReg::EDX)?;
    asm.jcc(X86Cond::Ae, skip)?;
    if to_vec {
        load_lane(asm, HReg::RAX, &za_mem, size)?;
        store_lane(asm, &z_mem, HReg::RAX, size)?;
    } else {
        load_lane(asm, HReg::RAX, &z_mem, size)?;
        store_lane(asm, &za_mem, HReg::RAX, size)?;
    }
    asm.bind(skip)?;
    if vertical {
        asm.alu_ri(AluOp::Add, HReg::R11, i64::from(tiles * ZA_ROW as u32))?;
    }
    asm.inc_r(HReg::ECX)?;
    asm.jmp(head)?;
    asm.bind(done)?;
    Ok(())
}

// ---------------------------------------------------------------- memory

/// Probe the byte range [base, base + elements * element_size) through the guest memory.
///
/// r11 holds the address and r10d the element count on entry. The caller jumps to slow when the
/// probe reports an inaccessible page; the helper fallback then raises the architectural Trap.
/// The byte range one native SVE memory template has to prove accessible before it touches
/// the host address.
enum ProbeLen {
    /// The whole contiguous range: the live VL in bytes, which is `elements * element bytes`.
    /// The probe runs with the element count in R10, so the length is rebuilt from it.
    Vector(SveSize),
    /// A single element (LD1R) or a 16-byte quadword: a translation-time constant.
    Fixed(u64),
}

fn emit_probe(asm: &mut Assembler, len: ProbeLen, store: bool, slow: Label) -> Result<(), T1Error> {
    // The call frame's helper slot points at the per-invocation context; old persistent images
    // keep the same frame layout because the probe lives in that context, not in the frame.
    asm.mov_rm(
        HReg::RAX,
        &Mem::base(HReg::RDI).disp(crate::call::FRAME_PTR_OFF),
    )?;
    asm.mov_rm(HReg::RAX, &Mem::base(HReg::RAX).disp(HELPER_OFF))?;
    asm.test_rr(HReg::RAX, HReg::RAX)?;
    asm.jcc(X86Cond::E, slow)?;
    asm.mov_rm(HReg::RAX, &Mem::base(HReg::RAX).disp(PROBE_STEP_OFF))?;
    asm.test_rr(HReg::RAX, HReg::RAX)?;
    asm.jcc(X86Cond::E, slow)?;
    // R12 is callee-saved, so it survives the Rust probe; every other free register is
    // caller-saved and would be clobbered by the thunk. Save the guest home it may hold.
    asm.push_r(HReg::R12)?;
    // r8/r9 are caller-saved and are static guest homes under the default map; r12 is the
    // callee-saved register that holds the saved stack pointer across the Rust call.
    asm.push_r(HReg::R8)?;
    asm.push_r(HReg::R9)?;
    asm.push_r(HReg::R11)?;
    asm.push_r(HReg::R10)?;
    asm.push_r(HReg::RDI)?;
    asm.push_r(HReg::RSI)?;
    asm.mov_rr(HReg::R12, HReg::RSP)?;
    asm.and_ri(HReg::RSP, -16)?;
    asm.mov_rm(
        HReg::RDI,
        &Mem::base(HReg::RDI).disp(crate::call::FRAME_PTR_OFF),
    )?;
    asm.mov_rm(HReg::RDI, &Mem::base(HReg::RDI).disp(HELPER_OFF))?;
    asm.mov_rm(HReg::RDI, &Mem::base(HReg::RDI).disp(PROBE_MEM_OFF))?;
    asm.mov_rm(HReg::RSI, &Mem::base(HReg::R12).disp(24))?;
    match len {
        ProbeLen::Vector(size) => {
            asm.mov_rr(HReg::EDX, HReg::R10.with_size(Size::D32))?;
            let shift = size.log2_bytes();
            if shift != 0 {
                asm.shl_r(HReg::RDX, ShiftCount::Imm(shift as u8))?;
            }
        }
        ProbeLen::Fixed(bytes) => asm.mov_ri(HReg::EDX, bytes as i64)?,
    }
    asm.mov_ri(HReg::ECX, i64::from(store))?;
    asm.call_r(HReg::RAX)?;
    asm.mov_rr(HReg::RSP, HReg::R12)?;
    asm.pop_r(HReg::RSI)?;
    asm.pop_r(HReg::RDI)?;
    asm.pop_r(HReg::R10)?;
    asm.pop_r(HReg::R11)?;
    asm.pop_r(HReg::R9)?;
    asm.pop_r(HReg::R8)?;
    asm.pop_r(HReg::R12)?;
    asm.test_rr(HReg::RAX, HReg::RAX)?;
    asm.jcc(X86Cond::Ne, slow)?;
    Ok(())
}

/// Sign-extend the low element of RAX from `size` to 64 bits.
fn sign_extend_rax(asm: &mut Assembler, size: SveSize) -> Result<(), T1Error> {
    match size {
        SveSize::B => asm.movsx_rr(HReg::RAX, HReg::RAX.with_size(Size::B8))?,
        SveSize::H => asm.movsx_rr(HReg::RAX, HReg::RAX.with_size(Size::W16))?,
        SveSize::S => asm.movsxd_rr(HReg::RAX, HReg::RAX.with_size(Size::D32))?,
        SveSize::D => {}
    }
    Ok(())
}

/// Zero all 2048 bits of one Z register slot.
fn clear_vector(asm: &mut Assembler, zt: Reg) -> Result<(), T1Error> {
    for word in 0..(ZREG_STRIDE / 8) {
        asm.mov_mi(
            &Mem::base(STATE).disp(Z_OFF + zt as i32 * ZREG_STRIDE + word * 8),
            0,
            Size::Q64,
        )?;
    }
    Ok(())
}

/// Contiguous LD1B/H/W/D and LD1SB/SH/SW (zeroing, sign-extending) and ST1B/H/W/D (active
/// elements only).
///
/// The memory stride is the *memory* element size (`msize`) and the destination element size is
/// `esize`; the sign-extending forms read `msize` bytes and widen them into each `esize` lane.
/// Both are the same when the sizes match. The page probe runs before the first access of the
/// whole range, so a fault takes the helper fallback and becomes the interpreter's Trap instead
/// of a host SIGSEGV.
#[allow(clippy::too_many_arguments)]
fn emit_load_store(
    asm: &mut Assembler,
    zt: Reg,
    pg: Reg,
    msize: SveSize,
    esize: SveSize,
    addr: SveAddr,
    store: bool,
    signed: bool,
    base: HReg,
    slow: Label,
) -> Result<(), T1Error> {
    // The effective address: Xn + imm * (elements * msize bytes) or
    // Xn + (Xm << log2(memory element bytes)). A widening load or narrowing store transfers
    // VL >> (log2 esize - log2 msize) bytes per register.
    asm.mov_rr(HReg::R11, base)?;
    match addr {
        SveAddr::MulVl(imm) => {
            if imm != 0 {
                emit_vl_bytes(asm)?;
                let narrow = esize.log2_bytes() - msize.log2_bytes();
                asm.mov_rr(HReg::EAX, VL.with_size(Size::D32))?;
                if narrow != 0 {
                    asm.shr_r(HReg::EAX, ShiftCount::Imm(narrow as u8))?;
                }
                asm.imul_rri(HReg::RAX, HReg::RAX, i64::from(imm))?;
                asm.add_rr(HReg::R11, HReg::RAX)?;
            }
        }
        SveAddr::Scalar { rm } => {
            if rm == 31 {
                asm.xor_rr(HReg::EAX, HReg::EAX)?;
            } else {
                asm.mov_rm(HReg::RAX, &Mem::base(STATE).disp(X_OFF + rm as i32 * 8))?;
            }
            let shift = msize.log2_bytes();
            if shift != 0 {
                asm.shl_r(HReg::RAX, ShiftCount::Imm(shift as u8))?;
            }
            asm.add_rr(HReg::R11, HReg::RAX)?;
        }
    }
    emit_elements(asm, esize)?;
    emit_probe(asm, ProbeLen::Vector(esize), store, slow)?;
    let z_scale = esize.bytes() as u8;
    let m_scale = msize.bytes() as u8;
    let z_mem = Mem::base(STATE)
        .disp(Z_OFF + zt as i32 * ZREG_STRIDE)
        .index(HReg::RCX, z_scale)?;
    let mem = Mem::base(HReg::R11).index(HReg::RCX, m_scale)?;
    if !store {
        // LD1 is a zeroing load: the destination vector is replaced whole, inactive lanes
        // included, so all 2048 bits of storage have to be cleared to match the interpreter's
        // ZReg::ZERO staging vector.
        clear_vector(asm, zt)?;
    }
    let head = asm.label();
    let skip = asm.label();
    let done = asm.label();
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    emit_bit_index(asm, esize)?;
    emit_bt(asm, P_OFF + pg as i32 * PREG_STRIDE, HReg::EDX)?;
    asm.jcc(X86Cond::Ae, skip)?;
    if store {
        load_lane(asm, HReg::RAX, &z_mem, esize)?;
        store_lane(asm, &mem, HReg::RAX, msize)?;
    } else {
        load_lane(asm, HReg::RAX, &mem, msize)?;
        if signed {
            sign_extend_rax(asm, msize)?;
        }
        store_lane(asm, &z_mem, HReg::RAX, esize)?;
    }
    asm.bind(skip)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    Ok(())
}

/// LD1R{B,H,W,D}: read one memory element and broadcast it to every active lane.
///
/// The architectural access happens only when at least one lane is active: with an empty
/// predicate the instruction performs no memory access, so the template must not even probe (a
/// fully masked LD1R over an unmapped page is a silent no-op in T0). The destination is zeroed
/// in full, which also matches the interpreter's ZReg::ZERO staging and the Pg/Z rule.
fn emit_ld1r(
    asm: &mut Assembler,
    zt: Reg,
    pg: Reg,
    msize: SveSize,
    imm: u8,
    base: HReg,
    slow: Label,
) -> Result<(), T1Error> {
    clear_vector(asm, zt)?;
    asm.mov_rr(HReg::R11, base)?;
    if imm != 0 {
        asm.alu_ri(
            AluOp::Add,
            HReg::R11,
            i64::from(imm) * i64::from(msize.bytes()),
        )?;
    }
    emit_elements(asm, msize)?;
    // Scan the predicate for the first active lane. Nothing is probed or read when the
    // predicate is empty.
    let scan = asm.label();
    let found = asm.label();
    let done = asm.label();
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(scan)?;
    asm.cmp_rr(HReg::ECX, VL.with_size(Size::D32))?;
    asm.jcc(X86Cond::Ae, done)?;
    emit_bit_index(asm, msize)?;
    emit_bt(asm, P_OFF + pg as i32 * PREG_STRIDE, HReg::EDX)?;
    asm.jcc(X86Cond::B, found)?;
    asm.inc_r(HReg::ECX)?;
    asm.jmp(scan)?;
    asm.bind(found)?;
    // LD1R reads the single element at the effective address, not at the first active lane's
    // offset: the predicate only decides whether the access happens at all.
    let scale = msize.bytes() as u8;
    let mem = Mem::base(HReg::R11);
    emit_probe(asm, ProbeLen::Fixed(u64::from(msize.bytes())), false, slow)?;
    load_lane(asm, HReg::RAX, &mem, msize)?;
    let head = asm.label();
    let skip = asm.label();
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(head)?;
    loop_head(asm, done)?;
    emit_bit_index(asm, msize)?;
    emit_bt(asm, P_OFF + pg as i32 * PREG_STRIDE, HReg::EDX)?;
    asm.jcc(X86Cond::Ae, skip)?;
    let z_mem = Mem::base(STATE)
        .disp(Z_OFF + zt as i32 * ZREG_STRIDE)
        .index(HReg::RCX, scale)?;
    store_lane(asm, &z_mem, HReg::RAX, msize)?;
    asm.bind(skip)?;
    loop_tail(asm, head)?;
    asm.bind(done)?;
    Ok(())
}

// ---------------------------------------------------------------- SME2 multi-vector

/// The host-stack staging frame the multi-vector SME2 templates build their results in.
///
/// Each destination member of a group is assembled in a full Z-sized slot and committed only
/// after the last source read, so a group whose destination aliases its source is still
/// correct. The SEL counter expansion keeps its scalars above the slots.
const SME2_STAGE_SLOT: i32 = ZREG_STRIDE;
/// Bytes of staging: one full Z slot per member of the widest (four-register) group.
const SME2_STAGE: i32 = 4 * SME2_STAGE_SLOT;
/// The host-stack frame the integer dot template uses for its two run-time scalars.
///
/// Both slots sit at non-zero displacements: x86 has no [rsp + 0] form, and the encoder's
/// ModRM plan needs a displacement to emit the SIB form for an rsp base.
const SME2_DOT_FRAME: i32 = 24;
/// The dot template's element count slot (the live VL / destination element bytes).
const SME2_DOT_COUNT: i32 = 8;
/// The dot template's destination row step in bytes (svl_bytes / nreg * 64).
const SME2_DOT_STEP: i32 = 16;

/// The SEL counter-expansion prefix in elements.
const SME2_PREFIX: i32 = SME2_STAGE;
/// The SEL counter-expansion invert bit.
const SME2_INVERT: i32 = SME2_STAGE + 8;
/// A template-private scalar (the per-register element quotient or the counter element size).
const SME2_TEMP: i32 = SME2_STAGE + 16;
/// The whole frame, including the scratch scalars.
const SME2_FRAME: i32 = SME2_STAGE + 64;

/// Fail the template into the cold helper unless the register is streaming.
///
/// Every covered SME2 form is streaming-only; in non-streaming state the instruction is
/// UNDEFINED and T0 must raise the trap.
fn emit_sme2_streaming(asm: &mut Assembler, slow: Label) -> Result<(), T1Error> {
    asm.test_mi(
        &Mem::base(STATE).disp(SVCR_OFF),
        i64::from(SVCR_SM),
        Size::Q64,
    )?;
    asm.jcc(X86Cond::E, slow)?;
    Ok(())
}

/// Shift a byte offset by log2(bytes), i.e. turn an element index into a byte offset.
fn emit_scale_bytes(asm: &mut Assembler, reg: HReg, bytes: u32) -> Result<(), T1Error> {
    let shift = bytes.trailing_zeros() as u8;
    if shift != 0 {
        asm.shl_r(reg, ShiftCount::Imm(shift))?;
    }
    Ok(())
}

/// bsr dst, src (32-bit): the index of the most significant set bit.
///
/// The encoder has no bsr wrapper; the bytes are the documented 0F BD /r.
fn emit_bsr(asm: &mut Assembler, dst: HReg, src: HReg) -> Result<(), T1Error> {
    let rex = 0x40 | (((dst.num() >> 3) & 1) << 2) | ((src.num() >> 3) & 1);
    if rex != 0x40 {
        asm.raw(&[rex])?;
    }
    let modrm = 0xC0 | ((dst.num() & 7) << 3) | (src.num() & 7);
    Ok(asm.raw(&[0x0F, 0xBD, modrm])?)
}

/// bsf dst, src (32-bit): the index of the least significant set bit.
///
/// The bytes are the documented 0F BC /r; src must be non-zero.
fn emit_bsf(asm: &mut Assembler, dst: HReg, src: HReg) -> Result<(), T1Error> {
    let rex = 0x40 | (((dst.num() >> 3) & 1) << 2) | ((src.num() >> 3) & 1);
    if rex != 0x40 {
        asm.raw(&[rex])?;
    }
    let modrm = 0xC0 | ((dst.num() & 7) << 3) | (src.num() & 7);
    Ok(asm.raw(&[0x0F, 0xBC, modrm])?)
}

/// Copy one element of bytes width between two byte-addressed operands.
///
/// 16-byte elements (the 128-bit permute form) are two 64-bit moves because x86 addressing has
/// no scale of 16 and SSE would tie up an XMM register the templates do not track.
fn emit_copy_element(
    asm: &mut Assembler,
    dst: &Mem,
    src: &Mem,
    bytes: usize,
) -> Result<(), T1Error> {
    match bytes {
        1 => {
            asm.movzx_rm(HReg::EAX.with_size(Size::D32), src, Size::B8)?;
            asm.mov_mr(dst, HReg::AL)?;
        }
        2 => {
            asm.movzx_rm(HReg::EAX.with_size(Size::D32), src, Size::W16)?;
            asm.mov_mr(dst, HReg::AX)?;
        }
        4 => {
            asm.mov_rm(HReg::EAX, src)?;
            asm.mov_mr(dst, HReg::EAX)?;
        }
        8 => {
            asm.mov_rm(HReg::RAX, src)?;
            asm.mov_mr(dst, HReg::RAX)?;
        }
        16 => {
            asm.mov_rm(HReg::RAX, src)?;
            asm.mov_mr(dst, HReg::RAX)?;
            asm.mov_rm(HReg::RAX, &src.disp(src.disp + 8))?;
            asm.mov_mr(&dst.disp(dst.disp + 8), HReg::RAX)?;
        }
        _ => {
            return Err(T1Error::Unsupported {
                pc: 0,
                word: 0,
                what: "SME2 element width",
            });
        }
    }
    Ok(())
}

/// Stage one element of Z[zreg], addressed by its byte offset, into a frame slot.
fn emit_stage_from_z(
    asm: &mut Assembler,
    zreg: Reg,
    src_off: HReg,
    slot: i32,
    dst_off: HReg,
    bytes: usize,
) -> Result<(), T1Error> {
    let src = Mem::base(STATE)
        .disp(Z_OFF + i32::from(zreg) * ZREG_STRIDE)
        .index(src_off, 1)?;
    let dst = Mem::base(HReg::RSP).disp(slot).index(dst_off, 1)?;
    emit_copy_element(asm, &dst, &src, bytes)
}

/// Store the low element of RAX at the given element width.
fn store_element(asm: &mut Assembler, dst: &Mem, bytes: usize) -> Result<(), T1Error> {
    match bytes {
        1 => asm.mov_mr(dst, HReg::AL)?,
        2 => asm.mov_mr(dst, HReg::AX)?,
        4 => asm.mov_mr(dst, HReg::EAX)?,
        8 => asm.mov_mr(dst, HReg::RAX)?,
        _ => {
            return Err(T1Error::Unsupported {
                pc: 0,
                word: 0,
                what: "SME2 destination width",
            });
        }
    }
    Ok(())
}

/// Copy the live VL-sized prefix of one staging slot into Z[zd] and zero the storage above it.
///
/// R10 must hold the element count at bytes width; the commit preserves it for the next member.
fn emit_commit_slot(asm: &mut Assembler, zd: Reg, slot: i32, bytes: u32) -> Result<(), T1Error> {
    asm.mov_rr(HReg::ECX, VL.with_size(Size::D32))?;
    let shift = bytes.trailing_zeros();
    if shift != 0 {
        asm.shl_r(HReg::ECX, ShiftCount::Imm(shift as u8))?;
    }
    // VL bytes are always a multiple of 16, hence of 8: copy whole qwords.
    asm.shr_r(HReg::ECX, ShiftCount::Imm(3))?;
    asm.lea(HReg::R11, &Mem::base(HReg::RSP).disp(slot))?;
    asm.lea(
        HReg::RAX,
        &Mem::base(STATE).disp(Z_OFF + i32::from(zd) * ZREG_STRIDE),
    )?;
    let head = asm.label();
    let done = asm.label();
    asm.bind(head)?;
    asm.test_rr(HReg::ECX, HReg::ECX)?;
    asm.jcc(X86Cond::E, done)?;
    asm.mov_rm(HReg::RDX, &Mem::base(HReg::R11))?;
    asm.mov_mr(&Mem::base(HReg::RAX), HReg::RDX)?;
    asm.alu_ri(AluOp::Add, HReg::R11, 8)?;
    asm.alu_ri(AluOp::Add, HReg::RAX, 8)?;
    asm.dec_r(HReg::ECX)?;
    asm.jmp(head)?;
    asm.bind(done)?;
    emit_zero_tail_bytes(asm, zd, bytes)
}

/// FEAT_SME2 ZIP/UZP over the two- and four-register classes.
///
/// The interpreter per-element staging is reproduced exactly: every destination member is
/// built in its own frame slot and committed afterwards, so Zd may alias Zn or Zm. Below
/// nreg * esize the instruction is UNDEFINED and the streaming guard has already taken the
/// helper.
#[allow(clippy::too_many_arguments)]
fn emit_sme2_permute(
    asm: &mut Assembler,
    op: Sme2PermuteOp,
    size: SveSize,
    quad: bool,
    nreg: u8,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    slow: Label,
) -> Result<(), T1Error> {
    emit_sme2_streaming(asm, slow)?;
    let esize_bits = if quad { 128 } else { size.bits() };
    let esize = (esize_bits / 8) as usize;
    emit_vl_bytes(asm)?;
    let element_shift = esize.trailing_zeros() as u8;
    if element_shift != 0 {
        asm.shr_r(VL, ShiftCount::Imm(element_shift))?;
    }
    // The group needs nreg registers worth of elements; below that it is UNDEFINED.
    asm.alu_ri(AluOp::Cmp, HReg::R10.with_size(Size::D32), i64::from(nreg))?;
    asm.jcc(X86Cond::B, slow)?;
    asm.alu_ri(AluOp::Sub, HReg::RSP, i64::from(SME2_FRAME))?;
    // pairs (two registers) or quads (four) bound the per-register loops.
    asm.mov_rr(HReg::EAX, HReg::R10.with_size(Size::D32))?;
    asm.shr_r(HReg::EAX, ShiftCount::Imm(if nreg == 2 { 1 } else { 2 }))?;
    // A full qword so the 64-bit index adds below read a clean value.
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_TEMP), HReg::RAX)?;
    match (nreg, op) {
        (2, Sme2PermuteOp::Zip) => {
            for r in 0..2u8 {
                let head = asm.label();
                let done = asm.label();
                asm.xor_rr(HReg::ECX, HReg::ECX)?;
                asm.bind(head)?;
                asm.alu_rm(AluOp::Cmp, HReg::ECX, &Mem::base(HReg::RSP).disp(SME2_TEMP))?;
                asm.jcc(X86Cond::Ae, done)?;
                for (source, step) in [(zn, 0u8), (zm, 1u8)] {
                    // Source element r * pairs + p, destination element 2p + step.
                    asm.mov_rr(HReg::EDX, HReg::ECX)?;
                    if r == 1 {
                        asm.alu_rm(AluOp::Add, HReg::EDX, &Mem::base(HReg::RSP).disp(SME2_TEMP))?;
                    }
                    asm.mov_rr(HReg::R11.with_size(Size::D32), HReg::ECX)?;
                    asm.alu_rr(AluOp::Add, HReg::R11, HReg::R11)?;
                    if step != 0 {
                        asm.inc_r(HReg::R11)?;
                    }
                    emit_scale_bytes(asm, HReg::EDX, esize as u32)?;
                    emit_scale_bytes(asm, HReg::R11, esize as u32)?;
                    emit_stage_from_z(
                        asm,
                        source,
                        HReg::RDX,
                        i32::from(r) * SME2_STAGE_SLOT,
                        HReg::R11,
                        esize,
                    )?;
                }
                asm.inc_r(HReg::ECX)?;
                asm.jmp(head)?;
                asm.bind(done)?;
            }
        }
        (2, Sme2PermuteOp::Uzp) => {
            for r in 0..2u8 {
                let source = if r == 0 { zn } else { zm };
                let head = asm.label();
                let done = asm.label();
                asm.xor_rr(HReg::ECX, HReg::ECX)?;
                asm.bind(head)?;
                asm.alu_rm(AluOp::Cmp, HReg::ECX, &Mem::base(HReg::RSP).disp(SME2_TEMP))?;
                asm.jcc(X86Cond::Ae, done)?;
                // Source elements 2p and 2p + 1, destination element r * pairs + p.
                asm.mov_rr(HReg::EDX, HReg::ECX)?;
                asm.alu_rr(AluOp::Add, HReg::EDX, HReg::EDX)?;
                asm.mov_rr(HReg::R11.with_size(Size::D32), HReg::ECX)?;
                if r == 1 {
                    asm.alu_rm(AluOp::Add, HReg::R11, &Mem::base(HReg::RSP).disp(SME2_TEMP))?;
                }
                emit_scale_bytes(asm, HReg::EDX, esize as u32)?;
                emit_scale_bytes(asm, HReg::R11, esize as u32)?;
                for (slot, step) in [(0i32, 0u8), (SME2_STAGE_SLOT, 1u8)] {
                    if step != 0 {
                        asm.alu_ri(AluOp::Add, HReg::RDX, esize as i64)?;
                    }
                    emit_stage_from_z(asm, source, HReg::RDX, slot, HReg::R11, esize)?;
                }
                asm.inc_r(HReg::ECX)?;
                asm.jmp(head)?;
                asm.bind(done)?;
            }
        }
        (4, Sme2PermuteOp::Zip) => {
            for r in 0..4u8 {
                let head = asm.label();
                let done = asm.label();
                asm.xor_rr(HReg::ECX, HReg::ECX)?;
                asm.bind(head)?;
                asm.alu_rm(AluOp::Cmp, HReg::ECX, &Mem::base(HReg::RSP).disp(SME2_TEMP))?;
                asm.jcc(X86Cond::Ae, done)?;
                // Source element r * quads + q (shared by the four lanes).
                asm.mov_rr(HReg::EDX, HReg::ECX)?;
                for _ in 0..r {
                    asm.alu_rm(AluOp::Add, HReg::EDX, &Mem::base(HReg::RSP).disp(SME2_TEMP))?;
                }
                emit_scale_bytes(asm, HReg::EDX, esize as u32)?;
                for k in 0..4u8 {
                    // Destination element 4q + k.
                    asm.mov_rr(HReg::R11.with_size(Size::D32), HReg::ECX)?;
                    asm.shl_r(HReg::R11.with_size(Size::D32), ShiftCount::Imm(2))?;
                    if k != 0 {
                        asm.alu_ri(AluOp::Add, HReg::R11.with_size(Size::D32), i64::from(k))?;
                    }
                    emit_scale_bytes(asm, HReg::R11, esize as u32)?;
                    emit_stage_from_z(
                        asm,
                        ((u32::from(zn) + u32::from(k)) % 32) as u8,
                        HReg::RDX,
                        i32::from(r) * SME2_STAGE_SLOT,
                        HReg::R11,
                        esize,
                    )?;
                }
                asm.inc_r(HReg::ECX)?;
                asm.jmp(head)?;
                asm.bind(done)?;
            }
        }
        (4, Sme2PermuteOp::Uzp) => {
            for r in 0..4u8 {
                let source = ((u32::from(zn) + u32::from(r)) % 32) as u8;
                let head = asm.label();
                let done = asm.label();
                asm.xor_rr(HReg::ECX, HReg::ECX)?;
                asm.bind(head)?;
                asm.alu_rm(AluOp::Cmp, HReg::ECX, &Mem::base(HReg::RSP).disp(SME2_TEMP))?;
                asm.jcc(X86Cond::Ae, done)?;
                // Destination element r * quads + q (shared by the four lanes).
                asm.mov_rr(HReg::R11.with_size(Size::D32), HReg::ECX)?;
                for _ in 0..r {
                    asm.alu_rm(AluOp::Add, HReg::R11, &Mem::base(HReg::RSP).disp(SME2_TEMP))?;
                }
                emit_scale_bytes(asm, HReg::R11, esize as u32)?;
                for k in 0..4u8 {
                    // Source element 4q + k.
                    asm.mov_rr(HReg::EDX.with_size(Size::D32), HReg::ECX)?;
                    asm.shl_r(HReg::EDX.with_size(Size::D32), ShiftCount::Imm(2))?;
                    if k != 0 {
                        asm.alu_ri(AluOp::Add, HReg::EDX.with_size(Size::D32), i64::from(k))?;
                    }
                    emit_scale_bytes(asm, HReg::EDX, esize as u32)?;
                    emit_stage_from_z(
                        asm,
                        source,
                        HReg::RDX,
                        i32::from(k) * SME2_STAGE_SLOT,
                        HReg::R11,
                        esize,
                    )?;
                }
                asm.inc_r(HReg::ECX)?;
                asm.jmp(head)?;
                asm.bind(done)?;
            }
        }
        _ => {
            return Err(T1Error::Unsupported {
                pc: 0,
                word: 0,
                what: "SME2 permute shape",
            });
        }
    }
    for r in 0..nreg {
        let member = ((u32::from(zd) + u32::from(r)) % 32) as u8;
        emit_commit_slot(asm, member, i32::from(r) * SME2_STAGE_SLOT, esize as u32)?;
    }
    asm.alu_ri(AluOp::Add, HReg::RSP, i64::from(SME2_FRAME))?;
    Ok(())
}

/// FEAT_SME2 SQRSHR/UQRSHR/SQRSHRU and the interleaved narrowing forms.
///
/// The rounding addition is folded into (v >> sh) + ((v >> (sh - 1)) & 1), which is exact
/// for the architectural (v + 2^(sh-1)) >> sh and cannot overflow at sh == 64 (where the
/// two halves are handled directly). The narrowed result then saturates to the destination
/// width, matching the interpreter signed_sat_width/unsigned_sat_width.
#[allow(clippy::too_many_arguments)]
fn emit_sme2_rshr(
    asm: &mut Assembler,
    op: Sme2RshrOp,
    size: SveSize,
    src: SveSize,
    nsrc: u8,
    interleaved: bool,
    shift: u8,
    zd: Reg,
    zn: Reg,
    slow: Label,
) -> Result<(), T1Error> {
    emit_sme2_streaming(asm, slow)?;
    let sb = src.bytes();
    let db = size.bytes();
    emit_elements(asm, src)?;
    asm.alu_ri(AluOp::Sub, HReg::RSP, i64::from(SME2_FRAME))?;
    for r in 0..nsrc {
        let head = asm.label();
        let done = asm.label();
        asm.xor_rr(HReg::ECX, HReg::ECX)?;
        asm.bind(head)?;
        asm.alu_rr(AluOp::Cmp, HReg::ECX, VL.with_size(Size::D32))?;
        asm.jcc(X86Cond::Ae, done)?;
        // Source element e lives at byte offset e * src bytes.
        asm.mov_rr(HReg::EDX, HReg::ECX)?;
        emit_scale_bytes(asm, HReg::EDX, sb)?;
        let source = ((u32::from(zn) + u32::from(r)) % 32) as u8;
        let src_mem = Mem::base(STATE)
            .disp(Z_OFF + i32::from(source) * ZREG_STRIDE)
            .index(HReg::RDX, 1)?;
        match src {
            SveSize::S => asm.mov_rm(HReg::EAX, &src_mem)?,
            _ => asm.mov_rm(HReg::RAX, &src_mem)?,
        };
        emit_rshr_value(asm, op, src.bits(), size.bits(), shift)?;
        // Destination element: consecutive in the group, or nsrc-way interleaved.
        asm.mov_rr(HReg::R11.with_size(Size::D32), HReg::ECX)?;
        if interleaved {
            asm.shl_r(
                HReg::R11.with_size(Size::D32),
                ShiftCount::Imm(if nsrc == 4 { 2 } else { 1 }),
            )?;
            if r != 0 {
                asm.alu_ri(AluOp::Add, HReg::R11.with_size(Size::D32), i64::from(r))?;
            }
        } else {
            for _ in 0..r {
                asm.alu_rr(
                    AluOp::Add,
                    HReg::R11.with_size(Size::D32),
                    VL.with_size(Size::D32),
                )?;
            }
        }
        emit_scale_bytes(asm, HReg::R11, db)?;
        let dst_mem = Mem::base(HReg::RSP).index(HReg::R11, 1)?;
        store_element(asm, &dst_mem, db as usize)?;
        asm.inc_r(HReg::ECX)?;
        asm.jmp(head)?;
        asm.bind(done)?;
    }
    // The commit walks destination elements, so rebuild the count at the destination width.
    emit_elements(asm, size)?;
    emit_commit_slot(asm, zd, 0, db)?;
    asm.alu_ri(AluOp::Add, HReg::RSP, i64::from(SME2_FRAME))?;
    Ok(())
}

/// Round and saturate the source element in RAX, giving the narrowed result in RAX.
fn emit_rshr_value(
    asm: &mut Assembler,
    op: Sme2RshrOp,
    src_bits: u32,
    dst_bits: u32,
    shift: u8,
) -> Result<(), T1Error> {
    let sh = u32::from(shift);
    match op {
        Sme2RshrOp::Uq => {
            if sh == 64 {
                asm.shr_r(HReg::RAX, ShiftCount::Imm(63))?;
            } else {
                asm.mov_rr(HReg::R11, HReg::RAX)?;
                asm.shr_r(HReg::R11, ShiftCount::Imm(sh as u8))?;
                asm.mov_rr(HReg::RDX, HReg::RAX)?;
                if sh > 1 {
                    asm.shr_r(HReg::RDX, ShiftCount::Imm((sh - 1) as u8))?;
                }
                asm.and_ri(HReg::EDX, 1)?;
                asm.alu_rr(AluOp::Add, HReg::R11, HReg::RDX)?;
                asm.mov_rr(HReg::RAX, HReg::R11)?;
            }
            let max = (1i64 << dst_bits) - 1;
            asm.mov_ri(HReg::RDX, max)?;
            asm.alu_rr(AluOp::Cmp, HReg::RAX, HReg::RDX)?;
            asm.cmovcc(X86Cond::A, HReg::RAX, HReg::RDX)?;
        }
        Sme2RshrOp::Sq | Sme2RshrOp::SqU => {
            if src_bits == 32 {
                asm.movsxd_rr(HReg::RAX, HReg::EAX)?;
            }
            if sh == 64 {
                asm.xor_rr(HReg::EAX, HReg::EAX)?;
            } else {
                asm.mov_rr(HReg::R11, HReg::RAX)?;
                asm.sar_r(HReg::R11, ShiftCount::Imm(sh as u8))?;
                asm.mov_rr(HReg::RDX, HReg::RAX)?;
                if sh > 1 {
                    asm.sar_r(HReg::RDX, ShiftCount::Imm((sh - 1) as u8))?;
                }
                asm.and_ri(HReg::EDX, 1)?;
                asm.alu_rr(AluOp::Add, HReg::R11, HReg::RDX)?;
                asm.mov_rr(HReg::RAX, HReg::R11)?;
            }
            match op {
                Sme2RshrOp::Sq => {
                    let min = -(1i64 << (dst_bits - 1));
                    let max = (1i64 << (dst_bits - 1)) - 1;
                    asm.mov_ri(HReg::RDX, min)?;
                    asm.alu_rr(AluOp::Cmp, HReg::RAX, HReg::RDX)?;
                    asm.cmovcc(X86Cond::L, HReg::RAX, HReg::RDX)?;
                    asm.mov_ri(HReg::RDX, max)?;
                    asm.alu_rr(AluOp::Cmp, HReg::RAX, HReg::RDX)?;
                    asm.cmovcc(X86Cond::G, HReg::RAX, HReg::RDX)?;
                }
                _ => {
                    let max = (1i64 << dst_bits) - 1;
                    asm.xor_rr(HReg::EDX, HReg::EDX)?;
                    asm.alu_rr(AluOp::Cmp, HReg::RAX, HReg::RDX)?;
                    asm.cmovcc(X86Cond::L, HReg::RAX, HReg::RDX)?;
                    asm.mov_ri(HReg::RDX, max)?;
                    asm.alu_rr(AluOp::Cmp, HReg::RAX, HReg::RDX)?;
                    asm.cmovcc(X86Cond::G, HReg::RAX, HReg::RDX)?;
                }
            }
        }
    }
    Ok(())
}

/// Expand the predicate-as-counter register PN[pn] into the SEL active-element prefix.
///
/// This is the architectural CounterToPredicate mapping the interpreter implements in
/// counter_prefix: the low nibble selects the counter element size, the count sits above it
/// up to FloorLog2(PL * 4), and bit 15 inverts the active prefix. The prefix counts consumer
/// elements of the whole group, so the per-member select compares the member-wide index.
fn emit_counter_prefix(
    asm: &mut Assembler,
    pn: Reg,
    size: SveSize,
    nreg: u8,
) -> Result<(), T1Error> {
    let bits = size.bits();
    let esize_log2 = size.log2_bytes();
    let all_false = asm.label();
    let done = asm.label();
    asm.movzx_rm(
        HReg::EAX.with_size(Size::D32),
        &Mem::base(STATE).disp(P_OFF + i32::from(pn) * PREG_STRIDE),
        Size::W16,
    )?;
    asm.mov_rr(HReg::EDX, HReg::EAX)?;
    asm.and_ri(HReg::EDX, 0xf)?;
    asm.jcc(X86Cond::E, all_false)?;
    // cesize_log2 = ctz(low nibble).
    emit_bsf(asm, HReg::ECX, HReg::EDX)?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_TEMP), HReg::RCX)?;
    // maxbit = floor(log2(PL * 4)); PL bytes are the element count scaled by esize, and
    // PL * 4 scales that by four.
    asm.mov_rr(HReg::EDX.with_size(Size::D32), VL.with_size(Size::D32))?;
    emit_scale_bytes(asm, HReg::EDX.with_size(Size::D32), bits / 8)?;
    emit_scale_bytes(asm, HReg::EDX.with_size(Size::D32), 4)?;
    emit_bsr(asm, HReg::EDX, HReg::EDX)?;
    // nbits = maxbit - cesize_log2; mask = (1 << nbits) - 1.
    asm.mov_rm(HReg::ECX, &Mem::base(HReg::RSP).disp(SME2_TEMP))?;
    asm.alu_rr(AluOp::Sub, HReg::EDX, HReg::ECX)?;
    asm.mov_rr(HReg::ECX, HReg::EDX)?;
    asm.mov_ri(HReg::R11, 1)?;
    asm.shl_r(HReg::R11.with_size(Size::D32), ShiftCount::Cl)?;
    asm.alu_ri(AluOp::Sub, HReg::R11.with_size(Size::D32), 1)?;
    // count = (C >> (cesize_log2 + 1)) & mask.
    asm.mov_rm(HReg::ECX, &Mem::base(HReg::RSP).disp(SME2_TEMP))?;
    asm.alu_ri(AluOp::Add, HReg::ECX, 1)?;
    asm.mov_rr(HReg::EDX, HReg::EAX)?;
    asm.shr_r(HReg::EDX, ShiftCount::Cl)?;
    asm.alu_rr(AluOp::And, HReg::EDX, HReg::R11.with_size(Size::D32))?;
    // span = count << (cesize_log2 + 3).
    asm.mov_rm(HReg::ECX, &Mem::base(HReg::RSP).disp(SME2_TEMP))?;
    asm.alu_ri(AluOp::Add, HReg::ECX, 3)?;
    asm.shl_r(HReg::EDX, ShiftCount::Cl)?;
    // prefix = ceil(span / element bits), capped at nreg * elements.
    if bits > 1 {
        asm.alu_ri(AluOp::Add, HReg::EDX, i64::from(bits) - 1)?;
    }
    let bit_shift = 3 + esize_log2;
    if bit_shift != 0 {
        asm.shr_r(HReg::EDX, ShiftCount::Imm(bit_shift as u8))?;
    }
    asm.mov_rr(HReg::ECX, VL.with_size(Size::D32))?;
    if nreg == 2 {
        asm.alu_rr(AluOp::Add, HReg::ECX, HReg::ECX)?;
    } else {
        asm.shl_r(HReg::ECX, ShiftCount::Imm(2))?;
    }
    asm.alu_rr(AluOp::Cmp, HReg::EDX, HReg::ECX)?;
    asm.cmovcc(X86Cond::A, HReg::EDX, HReg::ECX)?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_PREFIX), HReg::EDX)?;
    // invert = (C >> 15) & 1.
    asm.mov_rr(HReg::ECX, HReg::EAX)?;
    asm.shr_r(HReg::ECX, ShiftCount::Imm(15))?;
    asm.and_ri(HReg::ECX, 1)?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_INVERT), HReg::ECX)?;
    asm.jmp(done)?;
    asm.bind(all_false)?;
    asm.mov_mi(&Mem::base(HReg::RSP).disp(SME2_PREFIX), 0, Size::D32)?;
    asm.mov_mi(&Mem::base(HReg::RSP).disp(SME2_INVERT), 0, Size::D32)?;
    asm.bind(done)?;
    Ok(())
}

/// FEAT_SME2 multi-vector SEL with a predicate-as-counter governing register.
///
/// The expanded counter is a prefix over the whole destination group, not per member: member
/// r element e uses group index r * elements + e. Staging makes an aliasing destination safe,
/// and the streaming guard leaves the UNDEFINED non-streaming case to T0.
#[allow(clippy::too_many_arguments)]
fn emit_sme2_sel(
    asm: &mut Assembler,
    pn: Reg,
    size: SveSize,
    nreg: u8,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    slow: Label,
) -> Result<(), T1Error> {
    emit_sme2_streaming(asm, slow)?;
    emit_elements(asm, size)?;
    asm.alu_ri(AluOp::Sub, HReg::RSP, i64::from(SME2_FRAME))?;
    emit_counter_prefix(asm, pn, size, nreg)?;
    let esize = size.bytes();
    for r in 0..nreg {
        let head = asm.label();
        let done = asm.label();
        let from_m = asm.label();
        let next = asm.label();
        asm.xor_rr(HReg::ECX, HReg::ECX)?;
        asm.bind(head)?;
        asm.alu_rr(AluOp::Cmp, HReg::ECX, VL.with_size(Size::D32))?;
        asm.jcc(X86Cond::Ae, done)?;
        // Group-wide element index r * elements + e.
        asm.mov_rr(HReg::EAX, HReg::ECX)?;
        for _ in 0..r {
            asm.alu_rr(AluOp::Add, HReg::EAX, VL.with_size(Size::D32))?;
        }
        asm.alu_rm(
            AluOp::Cmp,
            HReg::EAX,
            &Mem::base(HReg::RSP).disp(SME2_PREFIX),
        )?;
        asm.setcc(X86Cond::B, HReg::AL)?;
        asm.alu_rm(
            AluOp::Xor,
            HReg::AL,
            &Mem::base(HReg::RSP).disp(SME2_INVERT),
        )?;
        asm.test_rr(HReg::AL, HReg::AL)?;
        asm.jcc(X86Cond::E, from_m)?;
        asm.mov_rr(HReg::R11.with_size(Size::D32), HReg::ECX)?;
        emit_scale_bytes(asm, HReg::R11, esize)?;
        emit_stage_from_z(
            asm,
            ((u32::from(zn) + u32::from(r)) % 32) as u8,
            HReg::R11,
            i32::from(r) * SME2_STAGE_SLOT,
            HReg::R11,
            esize as usize,
        )?;
        asm.jmp(next)?;
        asm.bind(from_m)?;
        asm.mov_rr(HReg::R11.with_size(Size::D32), HReg::ECX)?;
        emit_scale_bytes(asm, HReg::R11, esize)?;
        emit_stage_from_z(
            asm,
            ((u32::from(zm) + u32::from(r)) % 32) as u8,
            HReg::R11,
            i32::from(r) * SME2_STAGE_SLOT,
            HReg::R11,
            esize as usize,
        )?;
        asm.bind(next)?;
        asm.inc_r(HReg::ECX)?;
        asm.jmp(head)?;
        asm.bind(done)?;
    }
    for r in 0..nreg {
        let member = ((u32::from(zd) + u32::from(r)) % 32) as u8;
        emit_commit_slot(asm, member, i32::from(r) * SME2_STAGE_SLOT, esize)?;
    }
    asm.alu_ri(AluOp::Add, HReg::RSP, i64::from(SME2_FRAME))?;
    Ok(())
}

// ---------------------------------------------------------------- SME2 ZA movement

/// Fail the template into the cold helper unless streaming mode and ZA are both active.
///
/// The SME2 array/tile and dot forms require PSTATE.SM and PSTATE.ZA; with either clear the
/// instruction is UNDEFINED and only the interpreter can raise the architectural trap.
fn emit_sme2_streaming_za(asm: &mut Assembler, slow: Label) -> Result<(), T1Error> {
    asm.mov_rm(HReg::EAX, &Mem::base(STATE).disp(SVCR_OFF))?;
    asm.and_ri(HReg::EAX, i64::from(SVCR_SM | SVCR_ZA))?;
    asm.alu_ri(AluOp::Cmp, HReg::EAX, i64::from(SVCR_SM | SVCR_ZA))?;
    asm.jcc(X86Cond::Ne, slow)?;
    Ok(())
}

/// pxor xmm0, xmm0: the zero vector for the 16-byte ZA stores.
fn emit_clear_xmm0(asm: &mut Assembler) -> Result<(), T1Error> {
    asm.raw(&[0x66, 0x0F, 0xEF, 0xC0])?;
    Ok(())
}

/// movdqu xmm, [r11 + disp]: 16 bytes of the ZA square through the r11 cursor.
///
/// The ZA row addresses are run-time values (the slice geometry depends on Ws), so the
/// crate::neon [rdi + disp] form does not apply here; these two encoders are the same
/// instruction with REX.B naming r11 as the base.
fn emit_load_za_v128(asm: &mut Assembler, xmm: u8, disp: i32) -> Result<(), T1Error> {
    debug_assert!(xmm < 8, "the templates only use xmm0..xmm7");
    asm.raw(&[0xF3, 0x41, 0x0F, 0x6F])?;
    asm.raw(&[0x80 | ((xmm & 7) << 3) | 3])?;
    asm.raw(&disp.to_le_bytes())?;
    Ok(())
}

/// movdqu [r11 + disp], xmm.
fn emit_store_za_v128(asm: &mut Assembler, xmm: u8, disp: i32) -> Result<(), T1Error> {
    debug_assert!(xmm < 8, "the templates only use xmm0..xmm7");
    asm.raw(&[0xF3, 0x41, 0x0F, 0x7F])?;
    asm.raw(&[0x80 | ((xmm & 7) << 3) | 3])?;
    asm.raw(&disp.to_le_bytes())?;
    Ok(())
}

/// Copy the whole 64-byte ZA row at [r11] into Zn.
fn emit_copy_row_to_z(asm: &mut Assembler, z: Reg) -> Result<(), T1Error> {
    let base = Z_OFF + i32::from(z) * ZREG_STRIDE;
    let mut chunk = 0;
    while chunk < ZA_ROW {
        emit_load_za_v128(asm, 0, chunk)?;
        store_v128(asm, base + chunk, 0)?;
        chunk += 16;
    }
    Ok(())
}

/// Copy the low 64 bytes of Zn into the ZA row at [r11].
fn emit_copy_z_to_row(asm: &mut Assembler, z: Reg) -> Result<(), T1Error> {
    let base = Z_OFF + i32::from(z) * ZREG_STRIDE;
    let mut chunk = 0;
    while chunk < ZA_ROW {
        load_v128(asm, 0, base + chunk)?;
        emit_store_za_v128(asm, 0, chunk)?;
        chunk += 16;
    }
    Ok(())
}

/// Zero the whole 64-byte ZA row at [r11] (the MOVAZ source).
fn emit_zero_za_row(asm: &mut Assembler) -> Result<(), T1Error> {
    emit_clear_xmm0(asm)?;
    let mut chunk = 0;
    while chunk < ZA_ROW {
        emit_store_za_v128(asm, 0, chunk)?;
        chunk += 16;
    }
    Ok(())
}

/// Zero the 192 bytes of Zn above the 64-byte row or slice image a MOVA writes.
///
/// T0 builds the destination from a zero staging register, so the storage above the 64 bytes
/// the square can hold is zero even though the architecture cannot observe it; matching that
/// keeps the differential state comparisons exact when a later length change raises SVL.
fn emit_zero_z_above_row(asm: &mut Assembler, z: Reg) -> Result<(), T1Error> {
    let base = Z_OFF + i32::from(z) * ZREG_STRIDE;
    emit_clear_xmm0(asm)?;
    let mut offset = ZA_ROW;
    while offset < ZREG_STRIDE {
        store_v128(asm, base + offset, 0)?;
        offset += 16;
    }
    Ok(())
}

/// Zero one slice element of the given width in bytes.
fn emit_zero_element(asm: &mut Assembler, mem: &Mem, bytes: usize) -> Result<(), T1Error> {
    match bytes {
        1 => asm.mov_mi(mem, 0, Size::B8)?,
        2 => asm.mov_mi(mem, 0, Size::W16)?,
        4 => asm.mov_mi(mem, 0, Size::D32)?,
        8 => asm.mov_mi(mem, 0, Size::Q64)?,
        16 => {
            asm.mov_mi(mem, 0, Size::Q64)?;
            asm.mov_mi(&mem.disp(mem.disp + 8), 0, Size::Q64)?;
        }
        _ => {
            return Err(T1Error::Unsupported {
                pc: 0,
                word: 0,
                what: "SME2 slice element width",
            });
        }
    }
    Ok(())
}

/// FEAT_SME2 multi-vector MOVA/MOVAZ between ZA rows or tile slices and a group of Z
/// registers.
///
/// The array forms move one whole 64-byte row per member and step by svl_bytes / nreg rows;
/// the tile forms move the ZA_ROWS >> esz elements of one slice, the shape T0's Slice builds
/// at every SVL. A horizontal slice is one contiguous run inside a row and a vertical slice
/// strides down the rows by the tile count, so the two differ only in the element and member
/// strides. MOVAZ zeroes the source after the read, member by member in T0's order.
#[allow(clippy::too_many_arguments)]
fn emit_sme2_mova_multi(
    asm: &mut Assembler,
    to_vec: bool,
    zero: bool,
    array: bool,
    quad: bool,
    size: SveSize,
    nreg: u8,
    tile: u8,
    off: u8,
    vertical: bool,
    zr: Reg,
    base: HReg,
    slow: Label,
) -> Result<(), T1Error> {
    emit_sme2_streaming_za(asm, slow)?;
    // The vector/slice index is inside a 32-bit register in every form (Ws is W8-W15).
    if base.num() != 31 {
        asm.mov_rr(HReg::EAX, base.with_size(Size::D32))?;
    } else {
        asm.xor_rr(HReg::EAX, HReg::EAX)?;
    }
    if array {
        // vectors = svl_bytes, stride = vectors / nreg. Both are powers of two, so the
        // interpreter's modulo is a mask; a zero stride would divide by zero, which only a
        // corrupt SVL can produce, so that shape takes the helper instead of faulting the
        // host.
        asm.mov_rm(HReg::ECX, &Mem::base(STATE).disp(SVL_OFF))?;
        asm.shr_r(HReg::ECX, ShiftCount::Imm(3))?;
        if nreg > 1 {
            asm.shr_r(HReg::ECX, ShiftCount::Imm(nreg.trailing_zeros() as u8))?;
        }
        asm.test_rr(HReg::ECX, HReg::ECX)?;
        asm.jcc(X86Cond::E, slow)?;
        asm.alu_ri(AluOp::Add, HReg::EAX, i64::from(off))?;
        asm.mov_rr(HReg::EDX, HReg::ECX)?;
        asm.dec_r(HReg::EDX)?;
        asm.alu_rr(AluOp::And, HReg::EAX, HReg::EDX)?;
        asm.shl_r(HReg::RAX, ShiftCount::Imm(6))?;
        asm.alu_ri(AluOp::Add, HReg::RAX, i64::from(ZA_OFF))?;
        asm.mov_rr(HReg::R11, HReg::RDI)?;
        asm.alu_rr(AluOp::Add, HReg::R11, HReg::RAX)?;
        // The row step in bytes; the member loop is unrolled, so ECX only carries it.
        asm.shl_r(HReg::ECX, ShiftCount::Imm(6))?;
        for r in 0..nreg {
            let member = zr + r;
            if to_vec {
                emit_copy_row_to_z(asm, member)?;
                emit_zero_z_above_row(asm, member)?;
                if zero {
                    emit_zero_za_row(asm)?;
                }
            } else {
                emit_copy_z_to_row(asm, member)?;
            }
            if r + 1 < nreg {
                asm.alu_rr(AluOp::Add, HReg::R11, HReg::RCX)?;
            }
        }
        return Ok(());
    }

    let esz = if quad { 4 } else { size.log2_bytes() };
    let slices = (ZA_ROW_COUNT as u32) >> esz;
    let elements = slices;
    let eb = 1usize << esz;
    let tiles = 1u32 << esz;
    // Bytes between two consecutive members of the group: one whole row block for a
    // horizontal slice, one element for a vertical one (and the transpose for the stride
    // between elements inside one slice).
    let row_block = tiles * ZA_ROW as u32;
    let (element_step, member_step) = if vertical {
        (row_block as i32, eb as i32)
    } else {
        (eb as i32, row_block as i32)
    };
    // start = (Ws - Ws MOD nreg + off) MOD slices, with the single-register form taking Ws
    // directly. slices is a power of two, so the interpreter's modulo is a mask.
    if nreg == 1 {
        asm.alu_ri(AluOp::Add, HReg::EAX, i64::from(off))?;
    } else {
        asm.mov_rr(HReg::EDX, HReg::EAX)?;
        asm.and_ri(HReg::EDX, i64::from(nreg - 1))?;
        asm.alu_rr(AluOp::Sub, HReg::EAX, HReg::EDX)?;
        asm.alu_ri(AluOp::Add, HReg::EAX, i64::from(off))?;
    }
    asm.and_ri(HReg::EAX, i64::from(slices - 1))?;
    // T0's Slice has no wrap-around at the end of the tile: a group crossing it is left to
    // the interpreter, which faults on it exactly as it did before the template existed.
    asm.mov_rr(HReg::EDX, HReg::EAX)?;
    asm.alu_ri(AluOp::Add, HReg::EDX, i64::from(nreg))?;
    asm.alu_ri(AluOp::Cmp, HReg::EDX, i64::from(slices))?;
    asm.jcc(X86Cond::A, slow)?;
    // Element 0's address. A horizontal slice starts at row tile + slice * tiles; a vertical
    // one at row tile, column slice * element bytes.
    if vertical {
        asm.shl_r(HReg::EAX, ShiftCount::Imm(esz as u8))?;
    } else {
        asm.shl_r(HReg::EAX, ShiftCount::Imm((esz + 6) as u8))?;
    }
    asm.alu_ri(
        AluOp::Add,
        HReg::EAX,
        i64::from(ZA_OFF + i32::from(tile) * ZA_ROW),
    )?;
    asm.mov_rr(HReg::R11, HReg::RDI)?;
    asm.alu_rr(AluOp::Add, HReg::R11, HReg::RAX)?;
    for r in 0..nreg {
        let member = zr + r;
        if eb == 16 {
            // The 128-bit element class is the single-register MOVAZ form: four elements, and
            // x86 addressing has no scale of 16, so the loop is unrolled.
            for e in 0..elements {
                let z =
                    Mem::base(STATE).disp(Z_OFF + i32::from(member) * ZREG_STRIDE + e as i32 * 16);
                let za = Mem::base(HReg::R11);
                if to_vec {
                    emit_copy_element(asm, &z, &za, 16)?;
                    if zero {
                        emit_zero_element(asm, &za, 16)?;
                    }
                } else {
                    emit_copy_element(asm, &za, &z, 16)?;
                }
                asm.alu_ri(AluOp::Add, HReg::R11, i64::from(element_step))?;
            }
        } else {
            let head = asm.label();
            let done = asm.label();
            asm.xor_rr(HReg::ECX, HReg::ECX)?;
            asm.bind(head)?;
            asm.alu_ri(AluOp::Cmp, HReg::ECX, i64::from(elements))?;
            asm.jcc(X86Cond::Ae, done)?;
            let z = Mem::base(STATE)
                .disp(Z_OFF + i32::from(member) * ZREG_STRIDE)
                .index(HReg::ECX, eb as u8)?;
            let za = Mem::base(HReg::R11);
            if to_vec {
                emit_copy_element(asm, &z, &za, eb)?;
                if zero {
                    emit_zero_element(asm, &za, eb)?;
                }
            } else {
                emit_copy_element(asm, &za, &z, eb)?;
            }
            asm.alu_ri(AluOp::Add, HReg::R11, i64::from(element_step))?;
            asm.inc_r(HReg::ECX)?;
            asm.jmp(head)?;
            asm.bind(done)?;
        }
        if to_vec {
            emit_zero_z_above_row(asm, member)?;
        }
        if r + 1 < nreg {
            // Rewind the element walk and step to the next slice.
            asm.alu_ri(
                AluOp::Add,
                HReg::R11,
                i64::from(member_step - element_step * elements as i32),
            )?;
        }
    }
    Ok(())
}

/// FEAT_SME2 multi-vector integer dot products into ZA.
///
/// Destination vector r is (Wv + offs) MOD (svl_bytes / nreg) + r * svl_bytes / nreg; the
/// first source is Z[(Zn + r) MOD 32] and the second is either the single Zm or
/// Z[(Zm + r) MOD 32]. T0 accumulates over the live svl_bytes prefix of the destination row,
/// so the element count is svl_bytes / destination element bytes at run time. The source
/// element of destination element e starts at the same byte offset as the element itself (the
/// dot length times the source width is the destination width), and a product of two 8- or
/// 16-bit lanes is exact in a 32-bit register, so the packed sum either fits the 32-bit
/// destination or needs the 64-bit form; the memory add wraps at the destination width,
/// exactly like the interpreter's mask.
#[allow(clippy::too_many_arguments)]
fn emit_sme2_dot(
    asm: &mut Assembler,
    op: Sme2DotOp,
    dest: SveSize,
    src: SveSize,
    nreg: u8,
    multi: bool,
    off: u8,
    zn: Reg,
    zm: Reg,
    base: HReg,
    slow: Label,
) -> Result<(), T1Error> {
    let (unsigned_n, unsigned_m) = match op {
        Sme2DotOp::S => (false, false),
        Sme2DotOp::U => (true, true),
        Sme2DotOp::SU => (false, true),
        Sme2DotOp::US => (true, false),
        _ => {
            return Err(T1Error::Unsupported {
                pc: 0,
                word: 0,
                what: "SME2 dot class",
            });
        }
    };
    emit_sme2_streaming_za(asm, slow)?;
    if base.num() != 31 {
        asm.mov_rr(HReg::EAX, base.with_size(Size::D32))?;
    } else {
        asm.xor_rr(HReg::EAX, HReg::EAX)?;
    }
    // vstride = svl_bytes / nreg, a power of two; a zero stride takes the helper.
    asm.mov_rm(HReg::ECX, &Mem::base(STATE).disp(SVL_OFF))?;
    asm.shr_r(HReg::ECX, ShiftCount::Imm(3))?;
    if nreg > 1 {
        asm.shr_r(HReg::ECX, ShiftCount::Imm(nreg.trailing_zeros() as u8))?;
    }
    asm.test_rr(HReg::ECX, HReg::ECX)?;
    asm.jcc(X86Cond::E, slow)?;
    asm.alu_ri(AluOp::Add, HReg::EAX, i64::from(off))?;
    asm.mov_rr(HReg::EDX, HReg::ECX)?;
    asm.dec_r(HReg::EDX)?;
    asm.alu_rr(AluOp::And, HReg::EAX, HReg::EDX)?;
    asm.shl_r(HReg::RAX, ShiftCount::Imm(6))?;
    asm.alu_ri(AluOp::Add, HReg::RAX, i64::from(ZA_OFF))?;
    asm.mov_rr(HReg::R11, HReg::RDI)?;
    asm.alu_rr(AluOp::Add, HReg::R11, HReg::RAX)?;
    // The element count and the row step live in a small host-stack frame: the element loop
    // keeps the index in rcx and needs rax and rdx for the two source loads.
    asm.alu_ri(AluOp::Sub, HReg::RSP, i64::from(SME2_DOT_FRAME))?;
    asm.mov_rm(HReg::EAX, &Mem::base(STATE).disp(SVL_OFF))?;
    asm.shr_r(HReg::EAX, ShiftCount::Imm((3 + dest.log2_bytes()) as u8))?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_DOT_COUNT), HReg::RAX)?;
    asm.shl_r(HReg::ECX, ShiftCount::Imm(6))?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_DOT_STEP), HReg::RCX)?;
    let products = (dest.bytes() / src.bytes()) as usize;
    let src_size = if src == SveSize::B {
        Size::B8
    } else {
        Size::W16
    };
    // A .S destination sums at most four products of two source lanes; the exact sum wraps
    // at 32 bits, so 32-bit registers are enough. A .D destination needs the 64-bit form
    // because four 16-bit products do not fit a 32-bit lane.
    let wide = dest == SveSize::D;
    let (left, right) = if wide {
        (
            HReg::RAX.with_size(Size::Q64),
            HReg::RDX.with_size(Size::Q64),
        )
    } else {
        (HReg::EAX, HReg::EDX)
    };
    let scale = dest.bytes() as u8;
    for r in 0..nreg {
        let n = ((u32::from(zn) + u32::from(r)) % 32) as i32;
        let m = if multi {
            ((u32::from(zm) + u32::from(r)) % 32) as i32
        } else {
            i32::from(zm)
        };
        asm.xor_rr(HReg::ECX, HReg::ECX)?;
        let head = asm.label();
        let done = asm.label();
        asm.bind(head)?;
        asm.alu_rm(
            AluOp::Cmp,
            HReg::ECX,
            &Mem::base(HReg::RSP).disp(SME2_DOT_COUNT),
        )?;
        asm.jcc(X86Cond::Ae, done)?;
        let za = Mem::base(HReg::R11).index(HReg::RCX, scale)?;
        for i in 0..products {
            let delta = (i * src.bytes() as usize) as i32;
            let a = Mem::base(STATE)
                .disp(Z_OFF + n * ZREG_STRIDE + delta)
                .index(HReg::RCX, scale)?;
            let b = Mem::base(STATE)
                .disp(Z_OFF + m * ZREG_STRIDE + delta)
                .index(HReg::RCX, scale)?;
            if unsigned_n {
                asm.movzx_rm(left, &a, src_size)?;
            } else {
                asm.movsx_rm(left, &a, src_size)?;
            }
            if unsigned_m {
                asm.movzx_rm(right, &b, src_size)?;
            } else {
                asm.movsx_rm(right, &b, src_size)?;
            }
            asm.imul_rr(right, left)?;
            asm.alu_mr(AluOp::Add, &za, right)?;
        }
        asm.inc_r(HReg::ECX)?;
        asm.jmp(head)?;
        asm.bind(done)?;
        if r + 1 < nreg {
            asm.alu_rm(
                AluOp::Add,
                HReg::R11,
                &Mem::base(HReg::RSP).disp(SME2_DOT_STEP),
            )?;
        }
    }
    asm.alu_ri(AluOp::Add, HReg::RSP, i64::from(SME2_DOT_FRAME))?;
    Ok(())
}

/// FEAT_SME2 by-element (indexed) integer dot product, including the vertical SVDOT family.
///
/// Member r of the two- or four-register group accumulates into ZA vector
/// (Wv + offs) MOD (SVL/8/nreg), every later member stepping by SVL/8/nreg. The index
/// immediate picks one element group inside every 128-bit segment of the single source
/// register Zm: the second-source lane of destination element e is count * s + i with
/// s = (e - e MOD (128/dest_bits)) + index. The horizontal classes take the first operands
/// from consecutive lanes of Z[(zn + r) MOD 32]; the vertical classes take lane
/// count * e + r of each group register Z[(zn + i) MOD 32], so every destination member
/// reads one lane of the same source group. The accumulation wraps at the destination
/// width exactly like the interpreter's 32- or 64-bit lane arithmetic.
#[allow(clippy::too_many_arguments)]
fn emit_sme2_dot_indexed(
    asm: &mut Assembler,
    op: Sme2DotOp,
    dest: SveSize,
    src: SveSize,
    nreg: u8,
    vertical: bool,
    off: u8,
    zn: Reg,
    zm: Reg,
    index: u8,
    base: HReg,
    slow: Label,
) -> Result<(), T1Error> {
    let (unsigned_n, unsigned_m) = match op {
        Sme2DotOp::S => (false, false),
        Sme2DotOp::U => (true, true),
        Sme2DotOp::SU => (false, true),
        Sme2DotOp::US => (true, false),
        _ => {
            return Err(T1Error::Unsupported {
                pc: 0,
                word: 0,
                what: "SME2 indexed dot class",
            });
        }
    };
    emit_sme2_streaming_za(asm, slow)?;
    // vec = (Wv + off) MOD (svl_bytes / nreg): a zero stride leaves the shape to the helper.
    if base.num() != 31 {
        asm.mov_rr(HReg::EAX, base.with_size(Size::D32))?;
    } else {
        asm.xor_rr(HReg::EAX, HReg::EAX)?;
    }
    asm.mov_rm(HReg::ECX, &Mem::base(STATE).disp(SVL_OFF))?;
    asm.shr_r(HReg::ECX, ShiftCount::Imm(3))?;
    if nreg > 1 {
        asm.shr_r(HReg::ECX, ShiftCount::Imm(nreg.trailing_zeros() as u8))?;
    }
    asm.test_rr(HReg::ECX, HReg::ECX)?;
    asm.jcc(X86Cond::E, slow)?;
    asm.alu_ri(AluOp::Add, HReg::EAX, i64::from(off))?;
    asm.mov_rr(HReg::EDX, HReg::ECX)?;
    asm.dec_r(HReg::EDX)?;
    asm.alu_rr(AluOp::And, HReg::EAX, HReg::EDX)?;
    asm.shl_r(HReg::RAX, ShiftCount::Imm(6))?;
    asm.alu_ri(AluOp::Add, HReg::RAX, i64::from(ZA_OFF))?;
    asm.mov_rr(HReg::R11, HReg::RDI)?;
    asm.alu_rr(AluOp::Add, HReg::R11, HReg::RAX)?;
    // The element count and the per-member row step live in the shared dot frame.
    asm.alu_ri(AluOp::Sub, HReg::RSP, i64::from(SME2_DOT_FRAME))?;
    asm.mov_rm(HReg::EAX, &Mem::base(STATE).disp(SVL_OFF))?;
    asm.shr_r(HReg::EAX, ShiftCount::Imm((3 + dest.log2_bytes()) as u8))?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_DOT_COUNT), HReg::RAX)?;
    asm.shl_r(HReg::ECX, ShiftCount::Imm(6))?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_DOT_STEP), HReg::RCX)?;
    let dest_bytes = dest.bytes() as usize;
    let scale = dest_bytes as u8;
    let src_bytes = src.bytes() as i32;
    // count is the dot length: 2 or 4 products per destination element.
    let count = (dest_bytes / src.bytes() as usize) as i32;
    let src_size = if src == SveSize::B {
        Size::B8
    } else {
        Size::W16
    };
    // The indexed second source repeats its group inside every 128-bit segment: mask the
    // destination element index down to a segment base and scale it by the destination width.
    let seg_mask = -((128 / dest.bits()) as i64);
    let wide = dest == SveSize::D;
    let (left, right) = if wide {
        (
            HReg::RAX.with_size(Size::Q64),
            HReg::RDX.with_size(Size::Q64),
        )
    } else {
        (HReg::EAX, HReg::EDX)
    };
    for r in 0..nreg {
        let n = ((u32::from(zn) + u32::from(r)) % 32) as i32;
        asm.xor_rr(HReg::ECX, HReg::ECX)?;
        let head = asm.label();
        let done = asm.label();
        asm.bind(head)?;
        asm.alu_rm(
            AluOp::Cmp,
            HReg::ECX,
            &Mem::base(HReg::RSP).disp(SME2_DOT_COUNT),
        )?;
        asm.jcc(X86Cond::Ae, done)?;
        // r10 holds the segment base of this element for every product of the group.
        asm.mov_rr(HReg::R10, HReg::RCX)?;
        asm.and_ri(HReg::R10, seg_mask)?;
        for i in 0..count {
            let delta = (count * i32::from(index) + i) * src_bytes;
            let b = Mem::base(STATE)
                .disp(Z_OFF + i32::from(zm) * ZREG_STRIDE + delta)
                .index(HReg::R10, scale)?;
            if unsigned_m {
                asm.movzx_rm(right, &b, src_size)?;
            } else {
                asm.movsx_rm(right, &b, src_size)?;
            }
            let a = if vertical {
                // Every group register contributes lane count*e + r of the same dot.
                let reg = ((u32::from(zn) + i as u32) % 32) as i32;
                Mem::base(STATE)
                    .disp(Z_OFF + reg * ZREG_STRIDE + r as i32 * src_bytes)
                    .index(HReg::RCX, scale)?
            } else {
                Mem::base(STATE)
                    .disp(Z_OFF + n * ZREG_STRIDE + i * src_bytes)
                    .index(HReg::RCX, scale)?
            };
            if unsigned_n {
                asm.movzx_rm(left, &a, src_size)?;
            } else {
                asm.movsx_rm(left, &a, src_size)?;
            }
            asm.imul_rr(right, left)?;
            let za = Mem::base(HReg::R11).index(HReg::RCX, scale)?;
            asm.alu_mr(AluOp::Add, &za, right)?;
        }
        asm.inc_r(HReg::ECX)?;
        asm.jmp(head)?;
        asm.bind(done)?;
        if r + 1 < nreg {
            asm.alu_rm(
                AluOp::Add,
                HReg::R11,
                &Mem::base(HReg::RSP).disp(SME2_DOT_STEP),
            )?;
        }
    }
    asm.alu_ri(AluOp::Add, HReg::RSP, i64::from(SME2_DOT_FRAME))?;
    Ok(())
}

/// FEAT_SME2 integer widening multiply-accumulate into a group of ZA array vectors.
///
/// The destination group covers op.wide() rows (2 for the 16-bit to 32-bit long classes, 4
/// for the long-long classes) starting at (Wv + offs) MOD (SVL/8/nreg), aligned down to a
/// multiple of the group width; member r of the register group advances by SVL/8/nreg rows.
/// For group row i and destination element e the first source lane is wide*e + i of
/// Z[(zn + r) MOD 32]; the second source lane is the same lane of Zm (or
/// Z[(zm + r) MOD 32] in the multiple-vectors shape), except in the by-element shapes, where
/// it is wide*segmentbase + index of every 128-bit segment of the one Zm register. Products
/// are widened to the destination width and accumulated modulo that width, exactly like the
/// interpreter's 32- or 64-bit wrapping arithmetic.
#[allow(clippy::too_many_arguments)]
fn emit_sme2_widen_mac(
    asm: &mut Assembler,
    op: Sme2WidenMacOp,
    dest: SveSize,
    src: SveSize,
    nreg: u8,
    multi: bool,
    indexed: bool,
    index: u8,
    off: u8,
    zn: Reg,
    zm: Reg,
    base: HReg,
    slow: Label,
) -> Result<(), T1Error> {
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
        _ => {
            return Err(T1Error::Unsupported {
                pc: 0,
                word: 0,
                what: "SME2 widening multiply-accumulate class",
            });
        }
    };
    let wide = u32::from(op.wide());
    emit_sme2_streaming_za(asm, slow)?;
    // vec = ((Wv + off) MOD (svl_bytes / nreg)), then aligned down to the group width.
    if base.num() != 31 {
        asm.mov_rr(HReg::EAX, base.with_size(Size::D32))?;
    } else {
        asm.xor_rr(HReg::EAX, HReg::EAX)?;
    }
    asm.mov_rm(HReg::ECX, &Mem::base(STATE).disp(SVL_OFF))?;
    asm.shr_r(HReg::ECX, ShiftCount::Imm(3))?;
    if nreg > 1 {
        asm.shr_r(HReg::ECX, ShiftCount::Imm(nreg.trailing_zeros() as u8))?;
    }
    asm.test_rr(HReg::ECX, HReg::ECX)?;
    asm.jcc(X86Cond::E, slow)?;
    asm.alu_ri(AluOp::Add, HReg::EAX, i64::from(off))?;
    asm.mov_rr(HReg::EDX, HReg::ECX)?;
    asm.dec_r(HReg::EDX)?;
    asm.alu_rr(AluOp::And, HReg::EAX, HReg::EDX)?;
    asm.mov_rr(HReg::EDX, HReg::EAX)?;
    asm.and_ri(HReg::EDX, i64::from(wide - 1))?;
    asm.alu_rr(AluOp::Sub, HReg::EAX, HReg::EDX)?;
    asm.shl_r(HReg::RAX, ShiftCount::Imm(6))?;
    asm.alu_ri(AluOp::Add, HReg::RAX, i64::from(ZA_OFF))?;
    asm.mov_rr(HReg::R11, HReg::RDI)?;
    asm.alu_rr(AluOp::Add, HReg::R11, HReg::RAX)?;
    // The element count and the per-member row step live in the shared dot frame.
    asm.alu_ri(AluOp::Sub, HReg::RSP, i64::from(SME2_DOT_FRAME))?;
    asm.mov_rm(HReg::EAX, &Mem::base(STATE).disp(SVL_OFF))?;
    asm.shr_r(HReg::EAX, ShiftCount::Imm((3 + dest.log2_bytes()) as u8))?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_DOT_COUNT), HReg::RAX)?;
    asm.shl_r(HReg::ECX, ShiftCount::Imm(6))?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_DOT_STEP), HReg::RCX)?;
    let dest_bytes = dest.bytes() as i32;
    let scale = dest_bytes as u8;
    let src_bytes = src.bytes() as i32;
    let src_size = if src == SveSize::B {
        Size::B8
    } else {
        Size::W16
    };
    // The by-element second source repeats its group inside every 128-bit segment.
    let seg_mask = -((128 / dest.bits()) as i64);
    let wide_or_q = dest == SveSize::D;
    let (left, right) = if wide_or_q {
        (
            HReg::RAX.with_size(Size::Q64),
            HReg::RDX.with_size(Size::Q64),
        )
    } else {
        (HReg::EAX, HReg::EDX)
    };
    let arith = if subtract { AluOp::Sub } else { AluOp::Add };
    for r in 0..nreg {
        let n = ((u32::from(zn) + u32::from(r)) % 32) as i32;
        let m = if multi {
            ((u32::from(zm) + u32::from(r)) % 32) as i32
        } else {
            i32::from(zm)
        };
        asm.xor_rr(HReg::ECX, HReg::ECX)?;
        let head = asm.label();
        let done = asm.label();
        asm.bind(head)?;
        asm.alu_rm(
            AluOp::Cmp,
            HReg::ECX,
            &Mem::base(HReg::RSP).disp(SME2_DOT_COUNT),
        )?;
        asm.jcc(X86Cond::Ae, done)?;
        if indexed {
            // One indexed second-source element feeds every row of the group.
            asm.mov_rr(HReg::R10, HReg::RCX)?;
            asm.and_ri(HReg::R10, seg_mask)?;
            let b = Mem::base(STATE)
                .disp(Z_OFF + m * ZREG_STRIDE + i32::from(index) * src_bytes)
                .index(HReg::R10, scale)?;
            if unsigned_m {
                asm.movzx_rm(right, &b, src_size)?;
            } else {
                asm.movsx_rm(right, &b, src_size)?;
            }
        }
        for i in 0..wide {
            if !indexed {
                let b = Mem::base(STATE)
                    .disp(Z_OFF + m * ZREG_STRIDE + i as i32 * src_bytes)
                    .index(HReg::RCX, scale)?;
                if unsigned_m {
                    asm.movzx_rm(right, &b, src_size)?;
                } else {
                    asm.movsx_rm(right, &b, src_size)?;
                }
            }
            let a = Mem::base(STATE)
                .disp(Z_OFF + n * ZREG_STRIDE + i as i32 * src_bytes)
                .index(HReg::RCX, scale)?;
            if unsigned_n {
                asm.movzx_rm(left, &a, src_size)?;
            } else {
                asm.movsx_rm(left, &a, src_size)?;
            }
            // Keep the second source in place: the by-element shape reuses it for every
            // row of the group, so the product has to land in the first source register.
            asm.imul_rr(left, right)?;
            let za = Mem::base(HReg::R11)
                .disp((i as i32) * ZA_ROW)
                .index(HReg::RCX, scale)?;
            asm.alu_mr(arith, &za, left)?;
        }
        asm.inc_r(HReg::ECX)?;
        asm.jmp(head)?;
        asm.bind(done)?;
        if r + 1 < nreg {
            asm.alu_rm(
                AluOp::Add,
                HReg::R11,
                &Mem::base(HReg::RSP).disp(SME2_DOT_STEP),
            )?;
        }
    }
    asm.alu_ri(AluOp::Add, HReg::RSP, i64::from(SME2_DOT_FRAME))?;
    Ok(())
}

/// FEAT_SME2/SVE2p1 multi-vector predicate-as-counter LD1/ST1/LDNT1/STNT1.
///
/// The group touches nregs consecutive vector-length blocks starting at the effective
/// address; each block holds the elements of one destination register, in memory order. The
/// counter expands over nregs * VL element slots. This template claims only the counter
/// values that make every slot active (a canonical all-true PTRUE, or any counter whose
/// expanded prefix covers the whole group), so the probed range is exactly the range the
/// interpreter touches and the store probe cannot fault on an element T0 would skip. Every
/// other counter value takes the cold helper, which reproduces the active-subset walk.
///
/// The consecutive group is shared with FEAT_SVE2p1 and works outside streaming mode; the
/// strided FEAT_SME2 group is UNDEFINED there and is guarded at run time.
#[allow(clippy::too_many_arguments)]
fn emit_ldst_counter(
    asm: &mut Assembler,
    zt: Reg,
    pn: Reg,
    msize: SveSize,
    nregs: u8,
    stride: u8,
    addr: SveAddr,
    store: bool,
    base: HReg,
    slow: Label,
) -> Result<(), T1Error> {
    let esz = msize.log2_bytes();

    if stride != 1 {
        // The strided groups are FEAT_SME2 only: outside streaming mode they are UNDEFINED.
        emit_sme2_streaming(asm, slow)?;
    }
    // Decode the predicate-as-counter and require the expanded predicate to be all-true over
    // the nregs * elements consumer slots. The arithmetic mirrors the interpreter's
    // CounterToPredicate decode exactly, including the inverted (bit 15) form where only a
    // zero count makes every slot active.
    emit_vl_bytes(asm)?;
    asm.mov_rr(HReg::EAX, VL.with_size(Size::D32))?;
    asm.shr_r(HReg::EAX, ShiftCount::Imm(esz as u8))?;
    asm.mov_rr(HReg::R11.with_size(Size::D32), HReg::EAX)?;
    asm.shl_r(HReg::R11, ShiftCount::Imm(nregs.trailing_zeros() as u8))?;
    // The counter field spans log2(VL * 8) bits: mask == vl_bits * 8 - 1, and vl_bits is the
    // VL in bytes times eight, so the shift below is six.
    asm.mov_rr(HReg::ECX, VL.with_size(Size::D32))?;
    asm.shl_r(HReg::ECX, ShiftCount::Imm(6))?;
    asm.dec_r(HReg::ECX)?;
    asm.movzx_rm(
        HReg::R10.with_size(Size::D32),
        &Mem::base(STATE).disp(P_OFF + i32::from(pn) * PREG_STRIDE),
        Size::W16,
    )?;
    asm.mov_rr(HReg::EAX, HReg::R10.with_size(Size::D32))?;
    asm.and_ri(HReg::EAX, 0xf)?;
    let zero_ctr = asm.label();
    let inverted = asm.label();
    let ok = asm.label();
    asm.jcc(X86Cond::E, zero_ctr)?;
    emit_bsf(asm, HReg::EAX, HReg::EAX)?;
    asm.mov_rr(HReg::EDX, HReg::R10.with_size(Size::D32))?;
    asm.alu_rr(AluOp::And, HReg::EDX, HReg::ECX)?;
    asm.mov_rr(HReg::ECX, HReg::EAX)?;
    asm.inc_r(HReg::ECX)?;
    asm.shr_r(HReg::EDX, ShiftCount::Cl)?;
    asm.mov_rr(HReg::EAX, HReg::R10.with_size(Size::D32))?;
    asm.and_ri(HReg::EAX, 0xf)?;
    emit_bsf(asm, HReg::EAX, HReg::EAX)?;
    asm.test_ri(HReg::R10.with_size(Size::D32), 0x8000)?;
    asm.jcc(X86Cond::Ne, inverted)?;
    // Not inverted: the count must cover every slot, which also requires a unit element
    // stride (p_esz <= esz). count >= need is raw > (need - 1) << (esz - p_esz).
    asm.alu_ri(AluOp::Cmp, HReg::EAX, i64::from(esz))?;
    asm.jcc(X86Cond::A, slow)?;
    asm.mov_ri(HReg::ECX, i64::from(esz))?;
    asm.alu_rr(AluOp::Sub, HReg::ECX, HReg::EAX)?;
    asm.mov_rr(HReg::EAX, HReg::R11.with_size(Size::D32))?;
    asm.dec_r(HReg::EAX)?;
    asm.shl_r(HReg::EAX, ShiftCount::Cl)?;
    asm.alu_rr(AluOp::Cmp, HReg::EDX, HReg::EAX)?;
    asm.jcc(X86Cond::Be, slow)?;
    asm.jmp(ok)?;
    // Inverted: only an empty prefix makes every slot active.
    asm.bind(inverted)?;
    asm.test_rr(HReg::EDX, HReg::EDX)?;
    asm.jcc(X86Cond::Ne, slow)?;
    asm.jmp(ok)?;
    asm.bind(zero_ctr)?;
    asm.test_ri(HReg::R10.with_size(Size::D32), 0x8000)?;
    asm.jcc(X86Cond::E, slow)?;
    asm.bind(ok)?;
    // The effective address: Xn + imm * nregs * VL bytes, or Xn + (Xm << log2(msize)).
    asm.mov_rr(HReg::R11, base)?;
    match addr {
        SveAddr::MulVl(imm) => {
            if imm != 0 {
                emit_vl_bytes(asm)?;
                asm.imul_rri(HReg::RAX, VL, i64::from(imm) * i64::from(nregs))?;
                asm.add_rr(HReg::R11, HReg::RAX)?;
            }
        }
        SveAddr::Scalar { rm } => {
            if rm == 31 {
                asm.xor_rr(HReg::EAX, HReg::EAX)?;
            } else {
                asm.mov_rm(HReg::RAX, &Mem::base(STATE).disp(X_OFF + i32::from(rm) * 8))?;
            }
            if esz != 0 {
                asm.shl_r(HReg::RAX, ShiftCount::Imm(esz as u8))?;
            }
            asm.add_rr(HReg::R11, HReg::RAX)?;
        }
    }
    // Probe the whole range before touching it. The probe runs before the frame is pushed so
    // its cold exit reaches the helper with a balanced stack.
    emit_vl_bytes(asm)?;
    asm.mov_rr(HReg::EAX, VL.with_size(Size::D32))?;
    asm.shr_r(HReg::EAX, ShiftCount::Imm(esz as u8))?;
    asm.shl_r(HReg::EAX, ShiftCount::Imm(nregs.trailing_zeros() as u8))?;
    asm.mov_rr(VL.with_size(Size::D32), HReg::EAX)?;
    emit_probe(asm, ProbeLen::Vector(msize), store, slow)?;
    asm.alu_ri(AluOp::Sub, HReg::RSP, i64::from(SME2_DOT_FRAME))?;
    emit_vl_bytes(asm)?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_DOT_STEP), VL)?;
    // The access is one contiguous vector-length block per register, in memory order, so the
    // copy is width-independent: whole qwords of the live VL prefix.
    asm.mov_rr(HReg::EAX, VL.with_size(Size::D32))?;
    asm.shr_r(HReg::EAX, ShiftCount::Imm(3))?;
    asm.mov_mr(&Mem::base(HReg::RSP).disp(SME2_DOT_COUNT), HReg::RAX)?;
    asm.mov_rm(VL, &Mem::base(HReg::RSP).disp(SME2_DOT_COUNT))?;
    for r in 0..nregs {
        let z = ((u32::from(zt) + u32::from(r) * u32::from(stride)) % 32) as Reg;
        if !store {
            clear_vector(asm, z)?;
        }
        asm.xor_rr(HReg::ECX, HReg::ECX)?;
        let head = asm.label();
        let done = asm.label();
        asm.bind(head)?;
        loop_head(asm, done)?;
        let mem = Mem::base(HReg::R11).index(HReg::RCX, 8)?;
        let z_mem = Mem::base(STATE)
            .disp(Z_OFF + i32::from(z) * ZREG_STRIDE)
            .index(HReg::RCX, 8)?;
        if store {
            asm.mov_rm(HReg::RAX, &z_mem)?;
            asm.mov_mr(&mem, HReg::RAX)?;
        } else {
            asm.mov_rm(HReg::RAX, &mem)?;
            asm.mov_mr(&z_mem, HReg::RAX)?;
        }
        loop_tail(asm, head)?;
        asm.bind(done)?;
        if !store {
            emit_v_alias(asm, z)?;
        }
        if r + 1 < nregs {
            asm.alu_rm(
                AluOp::Add,
                HReg::R11,
                &Mem::base(HReg::RSP).disp(SME2_DOT_STEP),
            )?;
        }
    }
    asm.alu_ri(AluOp::Add, HReg::RSP, i64::from(SME2_DOT_FRAME))?;
    Ok(())
}
