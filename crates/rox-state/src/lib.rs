//! Guest architectural state shared by every execution tier.
//!
//! CpuState is the single definition of guest-visible registers and flags. It is used by the
//! T0 interpreter, the T1 template JIT, the T2 region compiler, the runtime and Linux user
//! mode, so it lives below all of them in the dependency graph.
//!
//! Layout follows docs/design/02: the 31 GPRs first, then SP, PC and the flag/FP control words,
//! then the SIMD/FP registers, then the SVE state. Guest SP is never host RSP.
//!
//! # SVE state (VL = 128..2048)
//!
//! The SVE register file is allocated for the architectural maximum vector length:
//! `ZREG_BYTES = 256` (2048 bits) per Z register, one predicate bit per *byte lane*, so a
//! predicate register and FFR hold `PREG_BYTES = 32` bytes (256 bits). The vector length in
//! effect is selected by `ZCR_EL1.LEN`, which encodes `VL = (LEN + 1) * 128`; the reset value
//! is `LEN = 1` (256 bits). [`CpuState::vl_bits`] (and the `vl` alias) report the current
//! length and every execution path must use it rather than the storage width.
//!
//! Predicate registers hold one bit per byte lane of a Z register. An element of size T at
//! index `e` is governed by predicate bit `e * (T / 8)`: this byte-lane indexing is
//! architectural (see `PredicateElement()` in the Arm pseudocode), so a predicate produced for
//! one element size and consumed at another lines up the way hardware does. At the current VL
//! only the low `VL / 8` predicate bits are visible.
//!
//! # The V/Z alias
//!
//! When SVE is implemented, V0..V31 are the low 128 bits of Z0..Z31. [`CpuState`] keeps both
//! views in one struct, so every accessor maintains that alias:
//!
//! * [`CpuState::set_vr`] (the Advanced SIMD projection) writes Vn, copies the same 128 bits
//!   into the low half of Zn, and zeroes the rest of Zn. The architecture defines a V-register
//!   write as a Z-register write with the upper bits cleared because SVE exists.
//! * [`CpuState::set_zr`] and [`CpuState::set_z_lane`] (the SVE projection) write Zn and
//!   refresh Vn from its low 128 bits.
//! * A PSTATE.SM transition invalidates Z, so it invalidates V too.
//!
//! Translated code keeps the alias lazily: an Advanced SIMD write stores Vn and marks the
//! register in [`CpuState::z_stale`], and [`CpuState::sync_z`] rebuilds the marked Z registers
//! before anything reads Z. Every transition from translated code back to Rust runs it, so
//! the invariant above holds wherever Rust code can observe the state.
//!
//! `set_vr`/[`CpuState::set_zr`] are therefore the only correct way to write either view;
//! [`CpuState::vz_alias_consistent`] and [`CpuState::assert_vz_alias`] check the relation.
//! A signal-frame restore or a test that seeds the raw arrays can re-establish it with
//! [`CpuState::sync_v_from_z`] (the SVE frame carries Z, whose low half wins) or
//! [`CpuState::sync_z_from_v`] (a frame that only carried the FPSIMD V registers).
//!
//! [`CpuState::set_zcr_el1`] accepts every architectural length (LEN 0..15); there is no
//! smaller implemented subset any more. [`CpuState::set_vl_bits`] is the checked entry point a
//! loader or prctl implementation should use. At reset FFR is all ones and ZCR_EL1 holds
//! `LEN = 1`.
//!
//! # SME state (SVL = 512 bits, fixed)
//!
//! SME support in rox is a deliberately small foundation: the streaming vector length (SVL) is
//! fixed at 512 bits and the whole ZA array is held inline. ZA is the architectural square whose
//! width and height are each SVL in bytes, so at SVL = 512 bits it is 64 rows of 64 bytes
//! (4096 bytes); `SVL_BITS`, `SVL_BYTES`, `ZA_ROW_BYTES`, `ZA_ROWS` and `ZA_BYTES` name that
//! geometry. The streaming vector length is stored explicitly in `svl_bits` so a later wave can
//! make it programmable without changing every consumer.
//!
//! PSTATE.SM and PSTATE.ZA live in one word, `svcr` (SVCR_EL1 image), with the `SVCR_SM` and
//! `SVCR_ZA` bits. While PSTATE.SM is set, `vl_bits()` reports the SVL; the non-streaming SVE
//! vector length (`ZCR_EL1.LEN`) is untouched. A change of PSTATE.SM makes Z/P/FFR UNKNOWN and
//! a change of PSTATE.ZA makes ZA UNKNOWN; this implementation models UNKNOWN as zero, which is
//! the value qemu 8.2.2 produces and is permitted by the architecture.
//!
//! ZT0 is FEAT_SME2 state (64 bytes), not part of the SME1 surface. rox keeps it so the
//! `ResetSMEState()` lifecycle is modelled: a PSTATE.ZA transition also resets ZT0 (zeroed on
//! 0 -> 1, UNKNOWN — modelled as zero — on 1 -> 0), when the FEAT_SME2 state would exist. No
//! SME2 instruction is decoded, so the array is currently unobservable from a guest; qemu
//! 8.2.2 has no SME2 support and cannot differentially verify it.
//!
//! # Layout (64-byte aligned)
//!
//! | offset | field | bytes |
//! |--------|-------|-------|
//! | 0    | `x[31]` | 248 |
//! | 248  | `sp` | 8 |
//! | 256  | `pc` | 8 |
//! | 264  | `nzcv` | 4 |
//! | 268  | `fpcr` | 4 |
//! | 272  | `fpsr` | 4 |
//! | 280  | `tpidr_el0` | 8 |
//! | 288  | `exclusive_addr` | 8 |
//! | 296  | `exclusive_value` | 8 |
//! | 304  | `exclusive_size` | 1 |
//! | 305  | `exclusive_valid` | 1 |
//! | 306  | `rel_pending` | 1 |
//! | 307  | `_reserved` | 5 |
//! | 320  | `v[32]` | 512 |
//! | 832  | `z[32]` | 8192 |
//! | 9024 | `p[16]` | 512 |
//! | 9536 | `ffr` | 32 |
//! | 9568 | `zcr_el1` | 4 |
//! | 9572 | `svcr` | 4 |
//! | 9576 | `svl_bits` | 4 |
//! | 9580 | padding to the 64-byte alignment | 20 |
//! | 9600 | `za` | 4096 |
//! | 13696 | `zt0` | 64 |
//! | 13784 | `interrupt` | 1 |
//! | 13792 | `id_aa64isar0/1/2_el1`, `id_aa64pfr0_el1`, `id_aa64zfr0_el1` | 40 |
//! | 13832 | `tpidr2_el0` | 8 |
//! | 13840 | `id_aa64mmfr2_el1` | 8 |
//! | 13848 | `pstate_ext` | 4 |
//! | 13852 | `exclusive_gen` | 4 |
//! | 13856 | `exclusive_value_hi` | 8 |
//! | 13864 | `indirect_base` | 8 |
//! | 13872 | `z_stale[32]` | 32 |
//! | 13904 | `jit_frame` | 8 |
//! | 13912 | `jit_host_sp` | 8 |
//! | 13920 | `jit_host_limit` | 8 |
//! | 13928 | `jit_dispatch` | 8 |
//! | 13936 | `jit_fp_tiny` | 16 |
//! | 13952 | `jit_system_tlb` | 8 |
//!
//! The table is asserted by `layout_is_stable`; every consumer uses `offset_of!` rather than
//! hard-coded offsets.

#![no_std]

use core::fmt;

use rox_a64::{Cond, Reg, SveSize};

/// The FPCR bits a write keeps: FIZ/AH/NEP (0..2), EBF (13), Len/Stride (16..21), FZ16 (19),
/// RMode (22..23), FZ (24), DN (25), AHP (26). The trap enables IOE/DZE/OFE/UFE/IXE/IDE
/// (8..12, 15) are RES0 on the modelled cores, which do not implement FP traps, so they read
/// back as zero (as on qemu-aarch64 and the Neoverse parts); bits 3..7, 14 and 27..31 are RES0.
pub const FPCR_WRITABLE: u32 = 0x07ff_2007;

/// Number of addressable guest GPRs (x0..x30). x31 is XZR or SP depending on context.
pub const XREGS: usize = 31;
/// Number of guest SIMD/FP registers.
pub const VREGS: usize = 32;
/// Number of SVE vector registers Z0..Z31.
pub const ZREGS: usize = 32;
/// Number of SVE predicate registers P0..P15.
pub const PREGS: usize = 16;
/// Smallest architectural SVE vector length, in bits.
pub const VL_MIN_BITS: u32 = 128;
/// Largest architectural SVE vector length, in bits.
pub const VL_MAX_BITS: u32 = 2048;
/// Architectural vector-length step, in bits.
pub const VL_STEP_BITS: u32 = 128;
/// Default SVE vector length in bits (ZCR_EL1.LEN = 1).
pub const VL_BITS: u32 = 256;
/// Default SVE vector length in bytes.
pub const VL_BYTES: u32 = VL_BITS / 8;
/// Largest architectural SVE vector length, in bytes: the width of a Z register.
pub const VL_MAX_BYTES: u32 = VL_MAX_BITS / 8;
/// Width of one Z register in bytes (allocated for the maximum VL).
pub const ZREG_BYTES: usize = VL_MAX_BYTES as usize;
/// Width of a predicate register (and FFR) in bits at the maximum VL.
///
/// One bit per byte lane of the widest Z register: 2048 / 8 = 256 bits.
pub const PREG_MAX_BITS: u32 = VL_MAX_BITS / 8;
/// Width of a predicate register (and FFR) in bytes at the maximum VL.
pub const PREG_BYTES: usize = (PREG_MAX_BITS / 8) as usize;
/// Width of a predicate register in bits at the default VL, one bit per byte lane.
pub const PREG_BITS: u32 = VL_BYTES;
/// Mask of the low 32 architecturally valid predicate/FFR bits.
///
/// This is the compatibility view used by `CpuState::pr` and `CpuState::ffr`; a full
/// architectural predicate is a `PReg` and can be up to `PREG_MAX_BITS` bits wide.
pub const PREG_MASK: u32 = u32::MAX;

/// Streaming vector length implemented by the SME foundation, in bits.
///
/// SME has its own vector length, selected by `SMCR_EL1.LEN` and reported here as SVL. rox
/// fixes it at 512 bits: the foundation does not implement a programmable SVL and deliberately
/// does not advertise HWCAP_SME.
pub const SVL_BITS: u32 = 512;
/// Streaming vector length implemented by the SME foundation, in bytes (64).
pub const SVL_BYTES: u32 = SVL_BITS / 8;
/// Bytes in one row of ZA: the architectural square has SVL bytes per row.
pub const ZA_ROW_BYTES: usize = SVL_BYTES as usize;
/// Rows in ZA: the architectural square has SVL rows.
pub const ZA_ROWS: usize = SVL_BYTES as usize;
/// Total ZA storage in bytes (SVL x SVL bytes, 4096 at SVL = 512 bits).
pub const ZA_BYTES: usize = ZA_ROW_BYTES * ZA_ROWS;
/// SVCR_EL1 / PSTATE.SM: streaming mode is active.
pub const SVCR_SM: u32 = 1 << 0;
/// SVCR_EL1 / PSTATE.ZA: ZA storage is enabled.
pub const SVCR_ZA: u32 = 1 << 1;
/// Mask of the SVCR_EL1 bits this foundation models.
pub const SVCR_MASK: u32 = SVCR_SM | SVCR_ZA;
/// Largest streaming vector length this implementation supports, in bits.
///
/// The SME state arrays are sized for this maximum: ZA is SME_MAX_SVL_BYTES squared and Z/P
/// storage already covers 2048 bits.  SMCR_EL1.LEN values that ask for a longer SVL are
/// constrained by ImplementedSMEVectorLength(), which clamps to this maximum and rounds down
/// to a supported power of two (128, 256 or 512 bits).
pub const SME_MAX_SVL_BITS: u32 = 512;
/// Largest streaming vector length this implementation supports, in bytes (64).
pub const SME_MAX_SVL_BYTES: u32 = SME_MAX_SVL_BITS / 8;
/// SMCR_EL1/SMCR_EL3.LEN: the request is (LEN + 1) * 128 bits before implementation limits.
pub const SMCR_LEN_MASK: u32 = 0xf;
/// SMCR_EL1/SMCR_EL3.EZT0 (FEAT_SME2): ZT0 access enable.
///
/// Every ZT0/table instruction gates on `CheckSMEZT0Enabled()`, so this field is the
/// control a guest programs before it can use ZT0, `MOVT` or `LUTI2`/`LUTI4`/`LUTI6`.
/// The loader leaves it clear because the advertised persona stops at SME1 (docs/SME.md
/// section 6), not because the field is unimplemented.
pub const SMCR_EZT0: u32 = 1 << 30;
/// SMCR_EL1/SMCR_EL3.FA64: permit the full A64 instruction set in streaming mode.
pub const SMCR_FA64: u32 = 1 << 31;
/// Mask of the SMCR_EL1/SMCR_EL3 bits this implementation models.
pub const SMCR_MASK: u32 = SMCR_LEN_MASK | SMCR_EZT0 | SMCR_FA64;
/// Reset value of SMCR_EL1/SMCR_EL3: SVL = 512 bits and FA64 enabled.
///
/// The architectural reset value is UNKNOWN; rox chooses the Linux-like value the kernel
/// programs before running EL0 code, so a guest that enters streaming mode can use the full
/// A64 instruction set unless it explicitly clears FA64.  This is the generic architectural
/// reset; the loader's SME2 persona projection additionally sets EZT0 through
/// `SMCR_RESET_SME2`.
pub const SMCR_RESET: u32 = 3 | SMCR_FA64;
/// The SMCR_EL1/SMCR_EL3 value the loader installs for the SME2 persona.
///
/// It is `SMCR_RESET` plus EZT0 in both registers, so a guest can use `LDR/STR ZT0`,
/// `ZERO {ZT0}`, vector `MOVT` and `LUTI2`/`LUTI4`/`LUTI6` from its first instruction,
/// exactly as `HWCAP2_SME2` promises (docs/SME.md section 4).
pub const SMCR_RESET_SME2: u32 = SMCR_RESET | SMCR_EZT0;
/// ID_AA64PFR1_EL1.SME field shift, bits [27:24]: 1 means FEAT_SME is implemented (SME1).
pub const ID_AA64PFR1_SME_SHIFT: u32 = 24;
/// ID_AA64PFR1_EL1.SME field mask.
pub const ID_AA64PFR1_SME: u64 = 0xf << ID_AA64PFR1_SME_SHIFT;
/// ID_AA64PFR1_EL1.SME encoding for "implemented" (FEAT_SME1).
pub const ID_AA64PFR1_SME_IMPLEMENTED: u64 = 1 << ID_AA64PFR1_SME_SHIFT;
/// ID_AA64PFR1_EL1.SME encoding for FEAT_SME2 (0b0010).
///
/// The loader projects this value for every persona that sets the `sme` flag: rox implements
/// the complete FEAT_SME2 base instruction surface, so an SME guest sees SME2 in both the ID
/// register and `AT_HWCAP2` (docs/SME.md section 4).
pub const ID_AA64PFR1_SME2_IMPLEMENTED: u64 = 2 << ID_AA64PFR1_SME_SHIFT;

/// ID_AA64SMFR0_EL1.FA64, bit 63: FEAT_SME_FA64 is implemented.
pub const ID_AA64SMFR0_FA64: u64 = 1 << 63;
/// ID_AA64SMFR0_EL1.I16I64, bits [55:52]: 0b1111 means FEAT_SME_I16I64 is implemented.
pub const ID_AA64SMFR0_I16I64: u64 = 0xf << 52;
/// ID_AA64SMFR0_EL1.F64F64, bit 48: FEAT_SME_F64F64 is implemented.
pub const ID_AA64SMFR0_F64F64: u64 = 1 << 48;
/// ID_AA64SMFR0_EL1.I8I32, bits [39:36]: FEAT_SME_I8I32 (0b1111 when implemented).
pub const ID_AA64SMFR0_I8I32: u64 = 0xf << 36;
/// ID_AA64SMFR0_EL1.F16F32, bit 35: FEAT_SME_F16F32 is implemented.
pub const ID_AA64SMFR0_F16F32: u64 = 1 << 35;
/// ID_AA64SMFR0_EL1.B16F32, bit 34: FEAT_SME_B16F32 is implemented.
pub const ID_AA64SMFR0_B16F32: u64 = 1 << 34;
/// ID_AA64SMFR0_EL1.F32F32, bit 32: FEAT_SME_F32F32 is implemented.
pub const ID_AA64SMFR0_F32F32: u64 = 1 << 32;
/// ID_AA64SMFR0_EL1.BI32I32, bit 33: FEAT_SME_BI32I32 (the `BMOPA`/`BMOPS` class).
pub const ID_AA64SMFR0_BI32I32: u64 = 1 << 33;
/// ID_AA64SMFR0_EL1.F8F32, bit 40: FEAT_SME_F8F32 is implemented.
pub const ID_AA64SMFR0_F8F32: u64 = 1 << 40;
/// ID_AA64SMFR0_EL1.F8F16, bit 41: FEAT_SME_F8F16 is implemented.
pub const ID_AA64SMFR0_F8F16: u64 = 1 << 41;
/// ID_AA64SMFR0_EL1.F16F16, bit 42: FEAT_SME_F16F16 is implemented.
pub const ID_AA64SMFR0_F16F16: u64 = 1 << 42;
/// ID_AA64SMFR0_EL1.B16B16, bit 43: FEAT_SME_B16B16 is implemented.
pub const ID_AA64SMFR0_B16B16: u64 = 1 << 43;
/// ID_AA64SMFR0_EL1.I16I32, bits [47:44]: 0b0101 means FEAT_SME_I16I32 is implemented.
pub const ID_AA64SMFR0_I16I32: u64 = 0x5 << 44;
/// ID_AA64SMFR0_EL1.SMEver, bits [59:56]: the implemented SME version.
///
/// 0b0000 is FEAT_SME (SME1), 0b0001 FEAT_SME2, 0b0010 FEAT_SME2p1, 0b0011 FEAT_SME2p2 and
/// 0b0100 FEAT_SME2p3.
pub const ID_AA64SMFR0_SMEVER_SHIFT: u32 = 56;
/// ID_AA64SMFR0_EL1.SMEver field mask.
pub const ID_AA64SMFR0_SMEVER: u64 = 0xf << ID_AA64SMFR0_SMEVER_SHIFT;
/// ID_AA64SMFR0_EL1.SMEver encoding for FEAT_SME2 (0b0001).
pub const ID_AA64SMFR0_SMEVER_SME2: u64 = 1 << ID_AA64SMFR0_SMEVER_SHIFT;
/// ID_AA64SMFR0_EL1.LUTv2, bit 60: FEAT_SME_LUTv2 is implemented.
pub const ID_AA64SMFR0_LUTV2: u64 = 1 << 60;
/// The legacy SME1 `ID_AA64SMFR0_EL1` image.
///
/// FA64, I16I64, F64F64, B16F32 and F32F32 are implemented; SMEver is 0 (SME1) and every
/// SME2-only field stays clear.  `set_sme_persona` keeps projecting this image for callers
/// that ask for SME1 only; the loader projects `ID_AA64SMFR0_SME2_IMPLEMENTED` instead.
pub const ID_AA64SMFR0_IMPLEMENTED: u64 = ID_AA64SMFR0_FA64
    | ID_AA64SMFR0_I16I64
    | ID_AA64SMFR0_F64F64
    | ID_AA64SMFR0_B16F32
    | ID_AA64SMFR0_F32F32;

/// The `ID_AA64SMFR0_EL1` image the loader projects for the SME2 persona.
///
/// SMEver = 1 (FEAT_SME2), LUTv2 and every optional field whose instruction group rox
/// executes: I16I64, F64F64, I16I32, BI32I32, B16B16, F16F16, F8F16, F8F32, I8I32, F16F32,
/// B16F32 and F32F32.  `LUT6` stays clear because FEAT_SME2p3 is not advertised as a whole.
/// This is the ID side of the same advertisement `HWCAP2_SME2` and the SME2 HWCAP2 feature
/// bits carry (docs/SME.md section 4).
pub const ID_AA64SMFR0_SME2_IMPLEMENTED: u64 = ID_AA64SMFR0_SMEVER_SME2
    | ID_AA64SMFR0_LUTV2
    | ID_AA64SMFR0_FA64
    | ID_AA64SMFR0_I16I64
    | ID_AA64SMFR0_F64F64
    | ID_AA64SMFR0_I16I32
    | ID_AA64SMFR0_BI32I32
    | ID_AA64SMFR0_B16B16
    | ID_AA64SMFR0_F16F16
    | ID_AA64SMFR0_F8F16
    | ID_AA64SMFR0_F8F32
    | ID_AA64SMFR0_I8I32
    | ID_AA64SMFR0_F16F32
    | ID_AA64SMFR0_B16F32
    | ID_AA64SMFR0_F32F32;
/// Width of the SME2 table register ZT0, in bits.
pub const ZT0_BITS: u32 = 512;
/// Storage of the SME2 table register ZT0, in bytes.
pub const ZT0_BYTES: usize = (ZT0_BITS / 8) as usize;

/// A request to change the vector length to a value this implementation does not support.
///
/// Every architectural length from `VL_MIN_BITS` to `VL_MAX_BITS` in
/// `VL_STEP_BITS` steps is supported, so this only reports malformed requests from
/// convenience APIs such as `CpuState::set_vl_bits`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VlError {
    /// The vector length implied by the rejected write, in bits.
    pub requested_bits: u32,
}

impl VlError {
    /// The vector length implied by the rejected write, in bits.
    pub const fn requested_bits(self) -> u32 {
        self.requested_bits
    }
}

/// Whether `bits` is one of the architecturally supported SVE vector lengths.
#[inline]
pub const fn vl_bits_supported(bits: u32) -> bool {
    bits >= VL_MIN_BITS && bits <= VL_MAX_BITS && bits.is_multiple_of(VL_STEP_BITS)
}

impl fmt::Display for VlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unsupported SVE vector length {} bits (supported: {}..{} in {} bit steps)",
            self.requested_bits, VL_MIN_BITS, VL_MAX_BITS, VL_STEP_BITS
        )
    }
}

/// One SVE vector register: 2048 bits stored as 32 little-endian 64-bit words.
///
/// The storage width is the architectural maximum; the active vector length is selected by
/// `ZCR_EL1.LEN` and reported by `CpuState::vl_bytes`. The 32-byte alignment matches the
/// architectural register granule and keeps a Z register cache-line friendly.
#[repr(C, align(32))]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ZReg {
    /// Words 0..31; word 0 holds bytes 0..7 in little-endian order.
    pub words: [u64; 32],
}

impl ZReg {
    /// All-zero vector.
    pub const ZERO: ZReg = ZReg { words: [0; 32] };

    /// Build a vector from the low four little-endian words; the upper words are zero.
    ///
    /// This is the 256-bit constructor kept from the fixed-VL state layout; use
    /// `from_words_full` for the whole 2048-bit register.
    pub const fn from_words(words: [u64; 4]) -> Self {
        let mut all = [0u64; 32];
        all[0] = words[0];
        all[1] = words[1];
        all[2] = words[2];
        all[3] = words[3];
        ZReg { words: all }
    }

    /// Build a vector from all 32 little-endian words.
    pub const fn from_words_full(words: [u64; 32]) -> Self {
        ZReg { words }
    }

    /// Build a vector from its 256 little-endian bytes.
    pub fn from_bytes(bytes: &[u8; ZREG_BYTES]) -> Self {
        let mut words = [0u64; 32];
        for (index, word) in words.iter_mut().enumerate() {
            let mut chunk = [0u8; 8];
            chunk.copy_from_slice(&bytes[index * 8..index * 8 + 8]);
            *word = u64::from_le_bytes(chunk);
        }
        ZReg { words }
    }

    /// The vector's 256 little-endian bytes.
    pub fn to_bytes(self) -> [u8; ZREG_BYTES] {
        let mut bytes = [0u8; ZREG_BYTES];
        for (index, word) in self.words.iter().enumerate() {
            bytes[index * 8..index * 8 + 8].copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// Read element `lane` of element size `size`, zero-extended into a `u64`.
    ///
    /// Every supported element size divides the 64-bit word size, so an element never straddles
    /// two words.
    #[inline]
    pub fn lane(self, size: SveSize, lane: u32) -> u64 {
        let bits = size.bits();
        let bit = lane * bits;
        let word = (bit / 64) as usize;
        let shift = bit % 64;
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        (self.words[word] >> shift) & mask
    }

    /// The low 128 bits as a `u128`: the architectural Vn view of this Z register.
    #[inline]
    pub const fn low_u128(self) -> u128 {
        (self.words[0] as u128) | ((self.words[1] as u128) << 64)
    }

    /// Replace the low 128 bits, leaving the rest of the register alone.
    #[inline]
    pub fn set_low_u128(&mut self, value: u128) {
        self.words[0] = value as u64;
        self.words[1] = (value >> 64) as u64;
    }

    /// Replace the low 128 bits and zero everything above them.
    ///
    /// This is the architectural effect of a write to the matching V register once SVE exists:
    /// the Advanced SIMD write covers all 128 bits of Vn, and the bits of Zn above bit 127
    /// become zero.
    #[inline]
    pub fn set_low_u128_zero_upper(&mut self, value: u128) {
        self.set_low_u128(value);
        self.words[2..].fill(0);
    }

    /// Write element `lane` of element size `size`; the value is truncated to the element width.
    #[inline]
    pub fn set_lane(&mut self, size: SveSize, lane: u32, value: u64) {
        let bits = size.bits();
        let bit = lane * bits;
        let word = (bit / 64) as usize;
        let shift = bit % 64;
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let field = mask << shift;
        self.words[word] = (self.words[word] & !field) | ((value & mask) << shift);
    }
}

/// One SVE predicate register (or FFR): one bit per byte lane, up to 256 bits.
///
/// Bit `b` belongs to byte lane `b` and lives in `words[b / 64]` at bit `b % 64`. Storage is
/// always the maximum architectural width; the active width is the current VL in bytes.
#[repr(C, align(32))]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PReg {
    /// Words 0..3; word 0 holds byte-lane bits 0..63.
    pub words: [u64; 4],
}

impl PReg {
    /// All bits clear.
    pub const ZERO: PReg = PReg { words: [0; 4] };
    /// Every implemented bit set.
    pub const ALL: PReg = PReg {
        words: [u64::MAX; 4],
    };

    /// Build a predicate from four little-endian words.
    pub const fn from_words(words: [u64; 4]) -> Self {
        PReg { words }
    }

    /// Build a predicate from a 32-bit low-word image.
    pub const fn from_u32(value: u32) -> Self {
        PReg {
            words: [value as u64, 0, 0, 0],
        }
    }

    /// The low 32 bits of the predicate.
    pub const fn low_u32(self) -> u32 {
        self.words[0] as u32
    }

    /// Test one byte-lane bit; bits past 255 read as zero.
    #[inline]
    pub const fn bit(self, index: u32) -> bool {
        index < PREG_MAX_BITS && (self.words[(index / 64) as usize] >> (index % 64)) & 1 != 0
    }

    /// Set or clear one byte-lane bit; bits past 255 are ignored.
    #[inline]
    pub fn set_bit(&mut self, index: u32, value: bool) {
        if index >= PREG_MAX_BITS {
            return;
        }
        let word = (index / 64) as usize;
        let mask = 1u64 << (index % 64);
        if value {
            self.words[word] |= mask;
        } else {
            self.words[word] &= !mask;
        }
    }

    /// Number of set bits.
    #[inline]
    pub fn count_ones(self) -> u32 {
        self.words.iter().map(|word| word.count_ones()).sum()
    }

    /// True when no bit is set.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.words.iter().all(|word| *word == 0)
    }

    /// Keep only the low `bits` predicate bits.
    #[inline]
    pub fn with_bits(self, bits: u32) -> Self {
        let mut out = self;
        for (index, word) in out.words.iter_mut().enumerate() {
            let low = index as u32 * 64;
            if bits <= low {
                *word = 0;
            } else if bits < low + 64 {
                *word &= (1u64 << (bits - low)) - 1;
            }
        }
        out
    }
}

impl core::ops::BitAnd for PReg {
    type Output = PReg;
    fn bitand(self, rhs: PReg) -> PReg {
        PReg {
            words: [
                self.words[0] & rhs.words[0],
                self.words[1] & rhs.words[1],
                self.words[2] & rhs.words[2],
                self.words[3] & rhs.words[3],
            ],
        }
    }
}

impl core::ops::BitOr for PReg {
    type Output = PReg;
    fn bitor(self, rhs: PReg) -> PReg {
        PReg {
            words: [
                self.words[0] | rhs.words[0],
                self.words[1] | rhs.words[1],
                self.words[2] | rhs.words[2],
                self.words[3] | rhs.words[3],
            ],
        }
    }
}

/// The SME ZA array: an `SVL_BYTES` x `SVL_BYTES` square of bytes.
///
/// ZA is architecturally a two-dimensional array whose width and height are each the streaming
/// vector length in bytes. At the fixed SVL of 512 bits that is 64 rows of 64 bytes. Row `r`,
/// column `c` lives at `bytes[r * SVL_BYTES + c]`; the SME tile mapping layers element sizes on
/// top of that square (see `docs/SME.md`).
#[repr(C, align(64))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ZaArray {
    /// Row-major bytes, `ZA_ROW_BYTES` per row.
    pub bytes: [u8; ZA_BYTES],
}

impl ZaArray {
    /// All-zero ZA (the reset value and the value a ZA 0->1 transition is modelled with).
    pub const ZERO: ZaArray = ZaArray {
        bytes: [0; ZA_BYTES],
    };

    /// One ZA row (SVL bytes).
    #[inline]
    pub fn row(&self, row: u32) -> &[u8] {
        let start = row as usize * ZA_ROW_BYTES;
        &self.bytes[start..start + ZA_ROW_BYTES]
    }

    /// One ZA row (SVL bytes), mutably.
    #[inline]
    pub fn row_mut(&mut self, row: u32) -> &mut [u8] {
        let start = row as usize * ZA_ROW_BYTES;
        &mut self.bytes[start..start + ZA_ROW_BYTES]
    }

    /// Read one ZA byte.
    #[inline]
    pub fn byte(&self, row: u32, column: u32) -> u8 {
        self.bytes[row as usize * ZA_ROW_BYTES + column as usize]
    }

    /// Write one ZA byte.
    #[inline]
    pub fn set_byte(&mut self, row: u32, column: u32, value: u8) {
        self.bytes[row as usize * ZA_ROW_BYTES + column as usize] = value;
    }

    /// Zero the whole array.
    pub fn clear(&mut self) {
        self.bytes = [0; ZA_BYTES];
    }

    /// Zero every row whose index modulo 8 is selected by `mask` (the ZERO `imm8` mapping).
    ///
    /// `mask == 0xff` therefore clears all of ZA.
    pub fn clear_mask(&mut self, mask: u8) {
        if mask == 0xff {
            self.clear();
            return;
        }
        for row in 0..ZA_ROWS {
            if mask & (1 << (row % 8)) != 0 {
                self.row_mut(row as u32).fill(0);
            }
        }
    }
}

impl Default for ZaArray {
    fn default() -> Self {
        ZaArray::ZERO
    }
}

impl core::fmt::Debug for ZaArray {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "ZaArray({} bytes)", ZA_BYTES)
    }
}

/// The SME2 table register ZT0: 512 bits (64 bytes) of lookup-table storage.
///
/// ZT0 is FEAT_SME2 state, not part of the SME1 surface. The decoded SME2 ZT0/table subset
/// (`LDR/STR ZT0`, `ZERO {ZT0}`, vector `MOVT`, `LUTI2`/`LUTI4`/`LUTI6`) reads and
/// writes it once both SMCR_EL1.EZT0 and SMCR_EL3.EZT0 are set.  The loader's SME2 persona
/// projection installs `SMCR_RESET_SME2`, so a guest starts with ZT0 enabled just as
/// `HWCAP2_SME2` says (docs/SME.md section 4).
/// It is carried in `CpuState` so the architectural lifecycle from `ResetSMEState()` is
/// modelled rather than left implicit: a PSTATE.ZA transition makes ZT0 UNKNOWN, which this
/// implementation models as zero, in the same way it models UNKNOWN ZA and Z/P/FFR.
/// qemu 8.2.2 has no SME2 support, so only the Arm pseudocode pins this contract.
#[repr(C, align(64))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Zt0 {
    /// The table bytes, offset 0..`ZT0_BYTES`.
    pub bytes: [u8; ZT0_BYTES],
}

impl Zt0 {
    /// All-zero ZT0 (the reset value and the value a ZA 0->1 transition is modelled with).
    pub const ZERO: Zt0 = Zt0 {
        bytes: [0; ZT0_BYTES],
    };

    /// Read one table byte.
    #[inline]
    pub fn byte(&self, offset: usize) -> u8 {
        self.bytes[offset]
    }

    /// Write one table byte.
    #[inline]
    pub fn set_byte(&mut self, offset: usize, value: u8) {
        self.bytes[offset] = value;
    }

    /// Zero the whole table.
    pub fn clear(&mut self) {
        self.bytes = [0; ZT0_BYTES];
    }
}

impl Default for Zt0 {
    fn default() -> Self {
        Zt0::ZERO
    }
}

impl core::fmt::Debug for Zt0 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Zt0({} bytes)", ZT0_BYTES)
    }
}

pub const NZCV_N: u32 = 1 << 31;
pub const NZCV_Z: u32 = 1 << 30;
pub const NZCV_C: u32 = 1 << 29;
pub const NZCV_V: u32 = 1 << 28;

/// AArch64 condition flags in their architectural bit positions.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Nzcv(pub u32);

impl Nzcv {
    pub const fn n(self) -> bool {
        self.0 & NZCV_N != 0
    }
    pub const fn z(self) -> bool {
        self.0 & NZCV_Z != 0
    }
    pub const fn c(self) -> bool {
        self.0 & NZCV_C != 0
    }
    pub const fn v(self) -> bool {
        self.0 & NZCV_V != 0
    }
    pub const fn from_flags(n: bool, z: bool, c: bool, v: bool) -> Self {
        Nzcv(
            (if n { NZCV_N } else { 0 })
                | (if z { NZCV_Z } else { 0 })
                | (if c { NZCV_C } else { 0 })
                | (if v { NZCV_V } else { 0 }),
        )
    }
}

/// One guest thread's or vCPU's architectural state.
///
/// The struct is 64-byte aligned so a pinned base register can address it with short
/// displacements and cache-line-friendly accesses.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct CpuState {
    /// x0..x30.
    pub x: [u64; XREGS],
    /// Guest stack pointer (not host RSP).
    pub sp: u64,
    /// Guest program counter.
    pub pc: u64,
    /// NZCV in architectural bit positions (bits 31..28).
    pub nzcv: u32,
    /// Floating-point control register. Writes go through [FPCR_WRITABLE].
    pub fpcr: u32,
    /// Floating-point status register.
    pub fpsr: u32,
    /// Thread pointer.
    pub tpidr_el0: u64,
    /// Exclusive monitor address (0 when no monitor is held).
    pub exclusive_addr: u64,
    /// Exclusive monitor value.
    pub exclusive_value: u64,
    /// Exclusive monitor width in bytes.
    pub exclusive_size: u8,
    /// Whether the exclusive monitor is valid.
    pub exclusive_valid: bool,
    /// Pending-release flag for the lazy STLR barrier (docs/design/05).
    pub rel_pending: bool,
    pub _reserved: [u8; 5],
    /// v0..v31, low 128 bits each.
    ///
    /// Always equal to the low 128 bits of the matching `z` entry; see the module docs on the
    /// V/Z alias and write through [`CpuState::set_vr`] rather than assigning here.
    pub v: [u128; VREGS],
    /// z0..z31, 2048 bits each (VL_MAX_BITS); only the current VL is architecturally visible.
    ///
    /// The low 128 bits alias `v`; write through [`CpuState::set_zr`] or
    /// [`CpuState::set_z_lane`] rather than assigning here. While translated code runs, a
    /// register marked in [`CpuState::z_stale`] is out of date here until
    /// [`CpuState::sync_z`]; Rust code never sees a mark.
    pub z: [ZReg; ZREGS],
    /// p0..p15, one bit per byte lane, 256 bits of storage at the maximum VL.
    pub p: [PReg; PREGS],
    /// First-fault register, one bit per byte lane, all ones at reset.
    pub ffr: PReg,
    /// ZCR_EL1.LEN: VL = (LEN + 1) * 128 bits.
    pub zcr_el1: u32,
    /// SVCR_EL1 image: `SVCR_SM` (PSTATE.SM) and `SVCR_ZA` (PSTATE.ZA).
    pub svcr: u32,
    /// Streaming vector length in bits. Fixed at `SVL_BITS`; stored so the contract is
    /// explicit in state rather than implied by a constant at each use site.
    pub svl_bits: u32,
    /// The SME ZA array (SVL bytes square).
    pub za: ZaArray,
    /// The SME2 table register ZT0 (64 bytes).
    ///
    /// FEAT_SME2 state, kept for the `ResetSMEState()` lifecycle. The decoded ZT0/table
    /// instructions reach it only while both SMCRs enable EZT0; the SME2 persona projection
    /// sets both bits in its reset value (docs/SME.md section 4).
    pub zt0: Zt0,
    /// SMCR_EL1 image: LEN in bits 3:0, EZT0 in bit 30, FA64 in bit 31.
    ///
    /// LEN selects the requested SVL; the implementation then clamps it to
    /// `SME_MAX_SVL_BITS` and rounds down to a supported power of two.  FA64 gates the full
    /// A64 instruction set in streaming mode.
    pub smcr_el1: u32,
    /// SMCR_EL3 image, with the same field layout as SMCR_EL1.
    ///
    /// When EL3 is present, `CurrentSVL()` takes the minimum of the SMCR_EL1 and SMCR_EL3
    /// lengths and `IsFullA64Enabled()` requires FA64 in both registers; rox models that
    /// combination, with EL3 present.
    pub smcr_el3: u32,
    /// `ID_AA64SMFR0_EL1` image.
    ///
    /// rox reports the SME1 feature set it implements (FA64, I16I64, F64F64, B16F32 and
    /// F32F32) and leaves every SME2-only field clear.  Zero for a persona without SME.
    pub id_aa64smfr0_el1: u64,
    /// `ID_AA64PFR1_EL1` image.
    ///
    /// Bit 24 reports FEAT_SME to a guest that reads the ID register directly; the loader
    /// sets it from the persona together with `id_aa64smfr0_el1`.
    pub id_aa64pfr1_el1: u64,
    /// Asynchronous interrupt request, polled by translated code built with
    /// `T1Config::poll_interrupt` at every block body entry.
    ///
    /// Zero means "keep running". Another host thread (a signal sender, a stop-the-world
    /// request) stores a non-zero value through a raw pointer with a relaxed atomic store; the
    /// owning thread's next body entry then leaves the chain at that block's own PC so its
    /// dispatcher can act on the request. Only the owning thread clears it. See
    /// docs/design/PARALLEL-THREADS.md.
    pub interrupt: u8,
    /// `ID_AA64ISAR0_EL1` image as Linux exposes it to EL0 (the loader projects the persona).
    pub id_aa64isar0_el1: u64,
    /// `ID_AA64ISAR1_EL1` image.
    pub id_aa64isar1_el1: u64,
    /// `ID_AA64ISAR2_EL1` image.
    pub id_aa64isar2_el1: u64,
    /// `ID_AA64PFR0_EL1` image.
    pub id_aa64pfr0_el1: u64,
    /// `ID_AA64ZFR0_EL1` image (zero without SVE).
    pub id_aa64zfr0_el1: u64,
    /// `TPIDR2_EL0`, the SME ABI thread register (FEAT_SME).
    pub tpidr2_el0: u64,
    /// `ID_AA64MMFR2_EL1` image (AT = 1 reports FEAT_LSE2).
    pub id_aa64mmfr2_el1: u64,
    /// PSTATE bits outside NZCV that EL0 can write: [`PSTATE_SSBS`] and [`PSTATE_DIT`], in
    /// their `MRS SSBS`/`MRS DIT` bit positions.
    pub pstate_ext: u32,
    /// Strict exclusives (`ROX_STRICT_EXCLUSIVE=1`): the write generation of the reservation
    /// granule that the load-exclusive sampled; the store-exclusive fails when the granule's
    /// generation has moved. Unused otherwise.
    pub exclusive_gen: u32,
    /// High 64 bits of the exclusive monitor value for a 16-byte exclusive (LDXP/LDAXP with
    /// 64-bit registers, where `exclusive_value` holds the first register's word). Unused for
    /// the narrower forms, whose whole loaded value fits `exclusive_value`.
    pub exclusive_value_hi: u64,
    /// Base of the indirect-branch table that translated code built with
    /// `T1Config::poll_indirect_base` probes (the runner's own table, or an always-miss table while an
    /// interrupt request is pending). Not architectural: only the T1 runner and the kick
    /// protocol in `rox_t1::kick` write it. See docs/design/PARALLEL-THREADS.md.
    pub indirect_base: u64,
    /// Lazy V-to-Z alias marks, one byte per vector register, written only by translated code.
    ///
    /// Translated Advanced SIMD code writes `v[n]` alone and stores a nonzero byte here instead
    /// of rewriting the 256-byte `z[n]`. A nonzero mark means `v[n]` is authoritative and
    /// `z[n]` is stale; [`CpuState::sync_z`] rebuilds `z[n]` (low half = `v[n]`, the rest zero)
    /// and clears the mark. Every transition from translated code to Rust (a block return, a
    /// helper call) and every translated SVE template calls it first, so Rust code only ever
    /// sees all-zero marks and may keep using `v`/`z` as an always-consistent pair.
    pub z_stale: [u8; VREGS],
    /// The T1 invocation frame (`rox_t1::CallFrame`) of the translated code running on this
    /// state, or 0. Not architectural: `rox_t1` installs it around every entry into translated
    /// code, which reaches the frame through the state pointer so that no host register has to
    /// hold it.
    pub jit_frame: u64,
    /// Host stack pointer of the running T1 invocation's root frame (what every exit to the
    /// dispatcher restores). Not architectural; written by T1's root prologue.
    pub jit_host_sp: u64,
    /// Lowest host stack pointer a T1 paired call may push from. Not architectural; written by
    /// T1's root prologue.
    pub jit_host_limit: u64,
    /// Base of the running T1 invocation's indirect-branch table (a copy of the frame's), so
    /// that a probe reads it with one load. Not architectural; installed with `jit_frame`.
    pub jit_dispatch: u64,
    /// Four binary32 lanes of `1 - 2^-24` while translated code runs with the host FP
    /// exception traps armed (`rox_t1::T1Config::fp_trap`), else zero: the multiplier of the
    /// tininess-boundary check. Not architectural; installed with `jit_frame`. It occupies
    /// what used to be tail padding.
    pub jit_fp_tiny: [u32; 4],
    /// Base address of the running vCPU's system-mode inline TLB (`rox_t1::SYSTEM_TLB_DYNAMIC`),
    /// or 0. Not architectural: installed by the system JIT before entering translated code so
    /// shared kernel blocks probe the executing vCPU's own TLB without baking its address.
    pub jit_system_tlb: u64,
}

/// `PSTATE.SSBS` in [`CpuState::pstate_ext`] (the `MRS SSBS` bit position).
pub const PSTATE_SSBS: u32 = 1 << 12;
/// `PSTATE.DIT` in [`CpuState::pstate_ext`] (the `MRS DIT` bit position).
pub const PSTATE_DIT: u32 = 1 << 24;

impl CpuState {
    pub const fn new() -> Self {
        CpuState {
            x: [0; XREGS],
            sp: 0,
            pc: 0,
            nzcv: 0,
            fpcr: 0,
            fpsr: 0,
            tpidr_el0: 0,
            exclusive_addr: 0,
            exclusive_value: 0,
            exclusive_size: 0,
            exclusive_valid: false,
            rel_pending: false,
            _reserved: [0; 5],
            v: [0; VREGS],
            z: [ZReg::ZERO; ZREGS],
            p: [PReg::ZERO; PREGS],
            ffr: PReg::ALL,
            zcr_el1: VL_BITS / 128 - 1,
            svcr: 0,
            svl_bits: SVL_BITS,
            za: ZaArray::ZERO,
            zt0: Zt0::ZERO,
            smcr_el1: SMCR_RESET,
            smcr_el3: SMCR_RESET,
            id_aa64smfr0_el1: 0,
            id_aa64pfr1_el1: 0,
            id_aa64isar0_el1: 0,
            id_aa64isar1_el1: 0,
            id_aa64isar2_el1: 0,
            id_aa64pfr0_el1: 0,
            id_aa64zfr0_el1: 0,
            tpidr2_el0: 0,
            pstate_ext: 0,
            exclusive_gen: 0,
            exclusive_value_hi: 0,
            indirect_base: 0,
            z_stale: [0; VREGS],
            jit_frame: 0,
            jit_host_sp: 0,
            jit_host_limit: 0,
            jit_dispatch: 0,
            jit_fp_tiny: [0; 4],
            jit_system_tlb: 0,
            id_aa64mmfr2_el1: 0,
            interrupt: 0,
        }
    }

    /// Read Xn, with register 31 reading as zero.
    #[inline]
    pub fn xr(&self, r: Reg) -> u64 {
        if r >= XREGS as u8 {
            0
        } else {
            self.x[r as usize]
        }
    }

    /// Write Xn; writes to register 31 are discarded.
    #[inline]
    pub fn set_xr(&mut self, r: Reg, value: u64) {
        if r < XREGS as u8 {
            self.x[r as usize] = value;
        }
    }

    /// Read Xn where register 31 means SP.
    #[inline]
    pub fn xr_sp(&self, r: Reg) -> u64 {
        if r == 31 { self.sp } else { self.xr(r) }
    }

    /// Write Xn where register 31 means SP.
    #[inline]
    pub fn set_xr_sp(&mut self, r: Reg, value: u64) {
        if r == 31 {
            self.sp = value;
        } else {
            self.set_xr(r, value);
        }
    }

    /// Read Wn (zero-extended).
    #[inline]
    pub fn wr(&self, r: Reg) -> u32 {
        self.xr(r) as u32
    }

    /// Write Wn, zero-extending to 64 bits.
    #[inline]
    pub fn set_wr(&mut self, r: Reg, value: u32) {
        self.set_xr(r, value as u64);
    }

    #[inline]
    pub fn nzcv(&self) -> Nzcv {
        Nzcv(self.nzcv & 0xf000_0000)
    }

    #[inline]
    pub fn set_nzcv(&mut self, nzcv: Nzcv) {
        self.nzcv = (self.nzcv & !0xf000_0000) | (nzcv.0 & 0xf000_0000);
    }

    #[inline]
    pub fn set_flags(&mut self, n: bool, z: bool, c: bool, v: bool) {
        self.set_nzcv(Nzcv::from_flags(n, z, c, v));
    }

    /// Evaluate an AArch64 condition against the current flags.
    #[inline]
    pub fn cond(&self, cond: Cond) -> bool {
        let f = self.nzcv();
        match cond {
            Cond::Eq => f.z(),
            Cond::Ne => !f.z(),
            Cond::Cs => f.c(),
            Cond::Cc => !f.c(),
            Cond::Mi => f.n(),
            Cond::Pl => !f.n(),
            Cond::Vs => f.v(),
            Cond::Vc => !f.v(),
            Cond::Hi => f.c() && !f.z(),
            Cond::Ls => !f.c() || f.z(),
            Cond::Ge => f.n() == f.v(),
            Cond::Lt => f.n() != f.v(),
            Cond::Gt => !f.z() && (f.n() == f.v()),
            Cond::Le => f.z() || (f.n() != f.v()),
            Cond::Al => true,
            Cond::Nv => true,
        }
    }

    /// Vn as u128.
    #[inline]
    pub fn vr(&self, r: Reg) -> u128 {
        if r < VREGS as u8 {
            self.v[r as usize]
        } else {
            0
        }
    }

    /// Write Vn, which is also a write of the low 128 bits of Zn with the upper bits zeroed.
    ///
    /// This is the architectural V/Z alias: with SVE implemented, Vn *is* the low half of Zn, so
    /// an Advanced SIMD write defines the whole 2048-bit register (zero above bit 127).
    #[inline]
    pub fn set_vr(&mut self, r: Reg, value: u128) {
        if r < VREGS as u8 {
            let index = r as usize;
            self.v[index] = value;
            self.z[index].set_low_u128_zero_upper(value);
            debug_assert_eq!(self.z[index].low_u128(), self.v[index]);
            debug_assert!(self.z[index].words[2..].iter().all(|word| *word == 0));
        }
    }

    /// Current SVE vector length in bits.
    ///
    /// In non-streaming mode this is selected by `ZCR_EL1.LEN`. While PSTATE.SM is set the
    /// architectural vector length is the streaming vector length (SVL), so this reports
    /// `svl_bits()`; every SVE lane loop then executes at SVL in streaming mode while the
    /// non-streaming behaviour is unchanged.
    #[inline]
    pub const fn vl_bits(&self) -> u32 {
        if self.svcr & SVCR_SM != 0 {
            self.svl_bits
        } else {
            ((self.zcr_el1 & 0xf) + 1) * VL_STEP_BITS
        }
    }

    /// Current SVE vector length in bits; alias for `vl_bits`.
    #[inline]
    pub const fn vl(&self) -> u32 {
        self.vl_bits()
    }

    /// Current SVE vector length in bytes.
    #[inline]
    pub const fn vl_bytes(&self) -> u32 {
        self.vl_bits() / 8
    }

    /// Streaming vector length in bits: the SVL selected by `SMCR_EL1.LEN`.
    ///
    /// The foundation fixes this at `SVL_BITS` (512); the field is carried in state so later
    /// waves can make it programmable.
    #[inline]
    pub const fn svl_bits(&self) -> u32 {
        self.svl_bits
    }

    /// Streaming vector length in bytes.
    #[inline]
    pub const fn svl_bytes(&self) -> u32 {
        self.svl_bits / 8
    }

    /// Whether `bits` is a streaming vector length this implementation supports.
    ///
    /// Supported SVLs are the powers of two from 128 through `SME_MAX_SVL_BITS` (512), the
    /// set the architecture's `ImplementedSMEVectorLength()` reduces a request to.
    pub const fn svl_bits_supported(bits: u32) -> bool {
        bits >= 128 && bits <= SME_MAX_SVL_BITS && bits.is_power_of_two()
    }

    /// Apply `ImplementedSMEVectorLength()`: clamp to the implementation maximum and round a
    /// non-power-of-two length down to the next supported SVL.
    pub const fn implemented_svl_bits(requested_bits: u32) -> u32 {
        let mut bits = if requested_bits > SME_MAX_SVL_BITS {
            SME_MAX_SVL_BITS
        } else {
            requested_bits
        };
        while bits > 128 && !bits.is_power_of_two() {
            bits -= 128;
        }
        bits
    }

    /// `SMCR_EL1` as a 64-bit sysreg image: LEN in bits 3:0, EZT0 in bit 30, FA64 in bit 31.
    #[inline]
    pub const fn smcr_el1(&self) -> u64 {
        (self.smcr_el1 & SMCR_MASK) as u64
    }

    /// Write `SMCR_EL1`, updating the effective SVL.
    ///
    /// A narrowing SVL zeroes the Z/P/FFR storage above the new length while streaming, which
    /// is the architecturally permitted choice QEMU makes; widening keeps the old values (the
    /// other permitted choice, CONSTRAINED UNPREDICTABLE).
    pub fn set_smcr_el1(&mut self, value: u64) {
        self.smcr_el1 = (value as u32) & SMCR_MASK;
        self.refresh_svl();
    }

    /// `SMCR_EL3` as a 64-bit sysreg image.
    #[inline]
    pub const fn smcr_el3(&self) -> u64 {
        (self.smcr_el3 & SMCR_MASK) as u64
    }

    /// Write `SMCR_EL3`, updating the effective SVL.
    pub fn set_smcr_el3(&mut self, value: u64) {
        self.smcr_el3 = (value as u32) & SMCR_MASK;
        self.refresh_svl();
    }

    /// `IsFullA64Enabled()`: FEAT_SME_FA64 is implemented and enabled in both SMCR_EL1 and
    /// SMCR_EL3.
    #[inline]
    pub const fn fa64_enabled(&self) -> bool {
        self.smcr_el1 & SMCR_FA64 != 0 && self.smcr_el3 & SMCR_FA64 != 0
    }

    /// Whether `SMCR_EL1.EZT0` and `SMCR_EL3.EZT0` both permit ZT0 access.
    ///
    /// No decoded instruction reaches ZT0 today (that needs FEAT_SME2), so this only mirrors
    /// the architectural field for MRS tests.
    #[inline]
    pub const fn ezt0_enabled(&self) -> bool {
        self.smcr_el1 & SMCR_EZT0 != 0 && self.smcr_el3 & SMCR_EZT0 != 0
    }

    /// Whether the persona set on this state advertises FEAT_SME.
    #[inline]
    pub const fn sme_supported(&self) -> bool {
        self.id_aa64pfr1_el1 & ID_AA64PFR1_SME != 0
    }

    /// Set the legacy SME1 `ID_AA64PFR1_EL1`/`ID_AA64SMFR0_EL1` images.
    ///
    /// This is the SME1-only projection kept for callers that model an SME1 core.  It does
    /// not touch the SMCRs.  The linux-user loader uses [`Self::set_sme2_persona`], which
    /// reports FEAT_SME2 and enables ZT0 as well.
    pub fn set_sme_persona(&mut self, enabled: bool) {
        self.id_aa64pfr1_el1 = if enabled {
            ID_AA64PFR1_SME_IMPLEMENTED
        } else {
            0
        };
        self.id_aa64smfr0_el1 = if enabled { ID_AA64SMFR0_IMPLEMENTED } else { 0 };
    }

    /// Set the FEAT_SME2 `ID_AA64PFR1_EL1`/`ID_AA64SMFR0_EL1` images and the ZT0 reset.
    ///
    /// `enabled` reports `ID_AA64PFR1_EL1.SME` = 2, projects the complete
    /// `ID_AA64SMFR0_EL1` SME2 image and sets `SMCR_EL1`/`SMCR_EL3.EZT0` so the ZT0 and
    /// lookup-table instructions are usable from the first instruction; disabling clears the
    /// ID images and EZT0 while preserving a caller-selected LEN.  This is the loader's
    /// projection for the `sme`/`sme2` personas and it agrees with `HWCAP2_SME2` and the
    /// SME2 HWCAP2 feature bits (docs/SME.md section 4).
    pub fn set_sme2_persona(&mut self, enabled: bool) {
        self.id_aa64pfr1_el1 = if enabled {
            ID_AA64PFR1_SME2_IMPLEMENTED
        } else {
            0
        };
        self.id_aa64smfr0_el1 = if enabled {
            ID_AA64SMFR0_SME2_IMPLEMENTED
        } else {
            0
        };
        let ezt0 = if enabled { SMCR_EZT0 } else { 0 };
        self.smcr_el1 = (self.smcr_el1 & !SMCR_EZT0) | ezt0;
        self.smcr_el3 = (self.smcr_el3 & !SMCR_EZT0) | ezt0;
    }

    /// Select an implemented streaming vector length directly, as a signal-frame restore or a
    /// test does.  The request must be one of 128, 256 or 512 bits.
    pub fn set_svl_bits(&mut self, bits: u32) -> Result<(), VlError> {
        if !Self::svl_bits_supported(bits) {
            return Err(VlError {
                requested_bits: bits,
            });
        }
        let len = bits / VL_STEP_BITS - 1;
        self.smcr_el1 = (self.smcr_el1 & !SMCR_LEN_MASK) | len;
        self.smcr_el3 = (self.smcr_el3 & !SMCR_LEN_MASK) | len;
        self.refresh_svl();
        Ok(())
    }

    /// Recompute `svl_bits` from the SMCR_EL1/SMCR_EL3 lengths.
    fn refresh_svl(&mut self) {
        let len = (self.smcr_el1 & SMCR_LEN_MASK).min(self.smcr_el3 & SMCR_LEN_MASK);
        let bits = Self::implemented_svl_bits((len + 1) * VL_STEP_BITS);
        if bits == self.svl_bits {
            return;
        }
        if self.streaming() && bits < self.svl_bits {
            self.narrow_zp(bits);
        }
        self.svl_bits = bits;
    }

    /// Zero the Z/P/FFR storage above a new, narrower streaming vector length.
    fn narrow_zp(&mut self, bits: u32) {
        let bytes = (bits / 8) as usize;
        for z in &mut self.z {
            for word in &mut z.words[bytes / 8..] {
                *word = 0;
            }
        }
        for p in &mut self.p {
            *p = p.with_bits(bits / 8);
        }
        self.ffr = self.ffr.with_bits(bits / 8);
    }

    /// Whether streaming mode (PSTATE.SM) is active.
    #[inline]
    pub const fn streaming(&self) -> bool {
        self.svcr & SVCR_SM != 0
    }

    /// Whether ZA storage (PSTATE.ZA) is enabled.
    #[inline]
    pub const fn za_enabled(&self) -> bool {
        self.svcr & SVCR_ZA != 0
    }

    /// `SVCR_EL1` as a 64-bit sysreg image (SM in bit 0, ZA in bit 1).
    #[inline]
    pub const fn svcr(&self) -> u64 {
        (self.svcr & SVCR_MASK) as u64
    }

    /// Write `SVCR_EL1` under `mask`, applying the architectural side effects.
    ///
    /// A 0->1 or 1->0 change of PSTATE.SM makes Z0-Z31, P0-P15 and FFR UNKNOWN; a change of
    /// PSTATE.ZA makes ZA and (when FEAT_SME2 state exists) ZT0 UNKNOWN. This implementation
    /// models UNKNOWN as zero, which is what qemu 8.2.2 does and what the architecture permits.
    /// A write that does not change a bit leaves the corresponding storage alone, so e.g. a
    /// repeated `SMSTART ZA` is a no-op.
    pub fn write_svcr(&mut self, value: u64, mask: u64) {
        let mask = (mask as u32) & SVCR_MASK;
        let value = (value as u32) & SVCR_MASK;
        let next = (self.svcr & !mask) | (value & mask);
        let changed = self.svcr ^ next;
        if changed & SVCR_SM != 0 {
            // Z is UNKNOWN, and V is its low half, so both views go to their zero model.
            self.v = [0; VREGS];
            self.z = [ZReg::ZERO; ZREGS];
            self.p = [PReg::ZERO; PREGS];
            self.ffr = PReg::ZERO;
        }
        if changed & SVCR_ZA != 0 {
            self.za.clear();
            // ResetSMEState() zeroes ZT0 for a new PSTATE.ZA of 1 and makes it UNKNOWN for
            // 0; rox models UNKNOWN as zero, so every ZA transition clears it.
            self.zt0.clear();
        }
        self.svcr = next;
    }

    /// Width of a predicate register in bits: one bit per byte lane of the current VL.
    #[inline]
    pub const fn pred_bits(&self) -> u32 {
        self.vl_bytes()
    }

    /// Number of elements of `size` in one vector at the current VL.
    #[inline]
    pub const fn sve_elements(&self, size: SveSize) -> u32 {
        self.vl_bytes() / size.bytes()
    }

    /// Read Zn, or an all-zero vector for an out-of-range register.
    #[inline]
    pub fn zr(&self, r: Reg) -> ZReg {
        if r < ZREGS as u8 {
            self.z[r as usize]
        } else {
            ZReg::ZERO
        }
    }

    /// Rebuild every Z register translated code marked stale in [`CpuState::z_stale`] from its
    /// V register (zero above bit 127) and clear the marks. A no-op when nothing is marked.
    #[inline]
    pub fn sync_z(&mut self) {
        let marks: &[u8; VREGS] = &self.z_stale;
        let any = marks.iter().fold(0u8, |acc, mark| acc | *mark);
        if any != 0 {
            self.sync_z_slow();
        }
    }

    #[cold]
    #[inline(never)]
    fn sync_z_slow(&mut self) {
        for index in 0..VREGS {
            if self.z_stale[index] != 0 {
                self.z_stale[index] = 0;
                self.z[index].set_low_u128_zero_upper(self.v[index]);
            }
        }
    }

    /// Write Zn; out-of-range writes are discarded.
    ///
    /// The low 128 bits of the value become Vn, keeping the alias consistent.
    #[inline]
    pub fn set_zr(&mut self, r: Reg, value: ZReg) {
        if r < ZREGS as u8 {
            let index = r as usize;
            self.z[index] = value;
            self.v[index] = value.low_u128();
            debug_assert_eq!(self.v[index], self.z[index].low_u128());
        }
    }

    /// Read one element of Zn.
    #[inline]
    pub fn z_lane(&self, r: Reg, size: SveSize, lane: u32) -> u64 {
        self.zr(r).lane(size, lane)
    }

    /// Write one element of Zn.
    ///
    /// The element may live in the low 128 bits, so Vn is refreshed from the new low half.
    #[inline]
    pub fn set_z_lane(&mut self, r: Reg, size: SveSize, lane: u32, value: u64) {
        if r < ZREGS as u8 {
            let index = r as usize;
            self.z[index].set_lane(size, lane, value);
            self.v[index] = self.z[index].low_u128();
            debug_assert_eq!(self.v[index], self.z[index].low_u128());
        }
    }

    /// Refresh one V register from the low 128 bits of the matching Z register.
    ///
    /// This is the primitive a SVE native template uses after it has written Z: the template
    /// owns the Z half of the alias, so this restores the V half.
    #[inline]
    pub fn sync_v_from_z_reg(&mut self, r: Reg) {
        if r < VREGS as u8 {
            let index = r as usize;
            self.v[index] = self.z[index].low_u128();
        }
    }

    /// Refresh every V register from the low 128 bits of its Z register.
    ///
    /// Used after a restore that wrote the Z storage directly (the SVE signal frame carries Z,
    /// so its low half is authoritative) and by tests that seed `z` as a pattern.
    pub fn sync_v_from_z(&mut self) {
        for index in 0..VREGS {
            self.v[index] = self.z[index].low_u128();
        }
    }

    /// Refresh every Z register's low 128 bits from V and zero its upper storage.
    ///
    /// The inverse of [`CpuState::sync_v_from_z`], for a restore that only carried the FPSIMD
    /// V registers: V wins, and the Z bits above 128 take the architectural zero an Advanced
    /// SIMD write would have produced.
    pub fn sync_z_from_v(&mut self) {
        for index in 0..VREGS {
            self.z[index].set_low_u128_zero_upper(self.v[index]);
        }
    }

    /// Whether every V register equals the low 128 bits of the matching Z register.
    ///
    /// This is the state-level V/Z alias invariant. Every accessor in this module maintains
    /// it, and the T1/T2 native templates restore it after writing Z storage directly.
    pub fn vz_alias_consistent(&self) -> bool {
        (0..VREGS).all(|index| self.v[index] == self.z[index].low_u128())
    }

    /// Assert the V/Z alias invariant, naming the first inconsistent register.
    ///
    /// A diagnostic and test helper: T0 and the native tiers run it from debug assertions and
    /// the state tests use it after every write path.
    #[track_caller]
    pub fn assert_vz_alias(&self) {
        for index in 0..VREGS {
            assert_eq!(
                self.v[index],
                self.z[index].low_u128(),
                "V{index} is not the low 128 bits of Z{index}"
            );
        }
    }

    /// Read the full predicate Pn, masked to the current VL.
    #[inline]
    pub fn pred(&self, r: Reg) -> PReg {
        if r < PREGS as u8 {
            self.p[r as usize].with_bits(self.pred_bits())
        } else {
            PReg::ZERO
        }
    }

    /// Write the full predicate Pn, discarding bits above the current VL.
    #[inline]
    pub fn set_pred(&mut self, r: Reg, value: PReg) {
        if r < PREGS as u8 {
            self.p[r as usize] = value.with_bits(self.pred_bits());
        }
    }

    /// Test one byte-lane bit of Pn.
    #[inline]
    pub fn pred_bit(&self, r: Reg, bit: u32) -> bool {
        r < PREGS as u8 && bit < self.pred_bits() && self.p[r as usize].bit(bit)
    }

    /// Set or clear one byte-lane bit of Pn.
    #[inline]
    pub fn set_pred_bit(&mut self, r: Reg, bit: u32, value: bool) {
        if r < PREGS as u8 && bit < self.pred_bits() {
            self.p[r as usize].set_bit(bit, value);
        }
    }

    /// Read Pn's low 32 bits; the compatibility view for predicates at up to 256 bits.
    #[inline]
    pub fn pr(&self, r: Reg) -> u32 {
        self.pred(r).low_u32()
    }

    /// Write Pn's low 32 bits, leaving higher byte-lane bits untouched.
    #[inline]
    pub fn set_pr(&mut self, r: Reg, value: u32) {
        if r < PREGS as u8 {
            let mut pred = self.p[r as usize];
            pred.words[0] = (pred.words[0] & !0xffff_ffff) | u64::from(value);
            self.p[r as usize] = pred.with_bits(self.pred_bits());
        }
    }

    /// Read the full first-fault register, masked to the current VL.
    #[inline]
    pub fn ffr_pred(&self) -> PReg {
        self.ffr.with_bits(self.pred_bits())
    }

    /// Write the full first-fault register, discarding bits above the current VL.
    #[inline]
    pub fn set_ffr_pred(&mut self, value: PReg) {
        self.ffr = value.with_bits(self.pred_bits());
    }

    /// Read the first-fault register's low 32 bits.
    #[inline]
    pub fn ffr(&self) -> u32 {
        self.ffr_pred().low_u32()
    }

    /// Write the first-fault register's low 32 bits, leaving higher bits untouched.
    #[inline]
    pub fn set_ffr(&mut self, value: u32) {
        self.ffr.words[0] = (self.ffr.words[0] & !0xffff_ffff) | u64::from(value);
        self.ffr = self.ffr.with_bits(self.pred_bits());
    }

    /// `ZCR_EL1` as a 64-bit sysreg value (LEN in bits 3:0).
    #[inline]
    pub fn zcr_el1(&self) -> u64 {
        u64::from(self.zcr_el1 & 0xf)
    }

    /// Write `ZCR_EL1`. Every LEN value 0..15 selects a supported 128..2048-bit VL.
    ///
    /// Upper bits are RES0 in hardware and are ignored here.
    pub fn set_zcr_el1(&mut self, value: u64) -> Result<(), VlError> {
        self.zcr_el1 = (value & 0xf) as u32;
        Ok(())
    }

    /// Write `ZCR_EL1`. Every architectural length is implemented, so this never rejects.
    pub fn clamp_zcr_el1(&mut self, value: u64) -> Option<VlError> {
        self.zcr_el1 = (value & 0xf) as u32;
        None
    }

    /// Select a vector length in bits, rejecting values outside the architectural set.
    ///
    /// This is the entry point for a loader `ROX_SVE_VL` setting or a `PR_SVE_SET_VL`
    /// implementation; it validates the range and the 128-bit step.
    pub fn set_vl_bits(&mut self, bits: u32) -> Result<(), VlError> {
        if !vl_bits_supported(bits) {
            return Err(VlError {
                requested_bits: bits,
            });
        }
        self.zcr_el1 = bits / VL_STEP_BITS - 1;
        Ok(())
    }

    /// Select a vector length in bytes, rejecting values outside the architectural set.
    pub fn set_vl_bytes(&mut self, bytes: u32) -> Result<(), VlError> {
        match bytes.checked_mul(8) {
            Some(bits) => self.set_vl_bits(bits),
            None => Err(VlError {
                requested_bits: u32::MAX,
            }),
        }
    }

    /// Clear everything (used by tests and exec).
    pub fn reset(&mut self) {
        *self = CpuState::new();
    }
}

impl Default for CpuState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x31_reads_as_zero_and_sp_separately() {
        let mut s = CpuState::new();
        s.set_xr(31, 0xdead);
        assert_eq!(s.xr(31), 0);
        s.set_xr_sp(31, 0x1000);
        assert_eq!(s.sp, 0x1000);
        assert_eq!(s.xr_sp(31), 0x1000);
        s.set_xr(3, 0x42);
        assert_eq!(s.xr(3), 0x42);
    }

    #[test]
    fn w_writes_zero_extend() {
        let mut s = CpuState::new();
        s.set_xr(2, 0xffff_ffff_ffff_ffff);
        s.set_wr(2, 1);
        assert_eq!(s.xr(2), 1);
    }

    #[test]
    fn conditions() {
        let mut s = CpuState::new();
        s.set_flags(false, true, false, false);
        assert!(s.cond(Cond::Eq));
        assert!(!s.cond(Cond::Ne));
        assert!(s.cond(Cond::Ls));
        s.set_flags(true, false, true, false);
        assert!(s.cond(Cond::Hi));
        assert!(!s.cond(Cond::Ge));
        assert!(s.cond(Cond::Lt));
        s.set_flags(true, false, false, true);
        assert!(!s.cond(Cond::Lt));
        assert!(s.cond(Cond::Ge));
    }

    #[test]
    fn nzcv_roundtrip() {
        let mut s = CpuState::new();
        s.set_nzcv(Nzcv::from_flags(true, false, true, false));
        assert_eq!(s.nzcv, NZCV_N | NZCV_C);
        assert!(s.nzcv().n() && !s.nzcv().z() && s.nzcv().c() && !s.nzcv().v());
    }

    #[test]
    fn sve_reset_state() {
        let s = CpuState::new();
        assert_eq!(s.vl_bits(), 256);
        assert_eq!(s.vl_bytes(), 32);
        assert_eq!(s.pred_bits(), 32);
        assert_eq!(s.zr(0), ZReg::ZERO);
        assert_eq!(s.pr(0), 0);
        assert_eq!(s.ffr(), u32::MAX, "FFR is all ones at reset");
        assert_eq!(s.zcr_el1(), 1, "ZCR_EL1.LEN selects the 256-bit VL");
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            assert_eq!(s.sve_elements(size), 32 / size.bytes());
        }
        assert_eq!(s.ffr(), PREG_MASK);
    }

    #[test]
    fn z_lane_roundtrip_all_widths() {
        let mut s = CpuState::new();
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let lanes = s.sve_elements(size);
            for lane in 0..lanes {
                let value = match size {
                    SveSize::B => 0xa5,
                    SveSize::H => 0xbeef,
                    SveSize::S => 0xdead_beef,
                    SveSize::D => 0x0123_4567_89ab_cdef,
                };
                s.set_z_lane(7, size, lane, value);
            }
            for lane in 0..lanes {
                let expected = match size {
                    SveSize::B => 0xa5,
                    SveSize::H => 0xbeef,
                    SveSize::S => 0xdead_beef,
                    SveSize::D => 0x0123_4567_89ab_cdef,
                };
                assert_eq!(s.z_lane(7, size, lane), expected, "{size:?} lane {lane}");
            }
        }
        // Truncation: a byte lane keeps only its low eight bits.
        s.set_z_lane(0, SveSize::B, 1, 0x1ff);
        assert_eq!(s.z_lane(0, SveSize::B, 1), 0xff);
        // Neighbouring bytes are untouched by a 16-bit write.
        let before = s.z_lane(0, SveSize::B, 0);
        s.set_z_lane(0, SveSize::H, 0, 0x1234);
        assert_eq!(s.z_lane(0, SveSize::B, 0), 0x34);
        assert_eq!(s.z_lane(0, SveSize::B, 1), 0x12);
        assert_eq!(s.z_lane(0, SveSize::B, 2), before);
    }

    #[test]
    fn z_bytes_are_little_endian() {
        let reg = ZReg::from_words([0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908, 0, 0]);
        let bytes = reg.to_bytes();
        for (index, byte) in bytes[..16].iter().enumerate() {
            assert_eq!(*byte, index as u8);
        }
        assert_eq!(ZReg::from_bytes(&bytes), reg);
        assert_eq!(reg.lane(SveSize::B, 0), 0x00);
        assert_eq!(reg.lane(SveSize::D, 0), 0x0706_0504_0302_0100);
        assert_eq!(reg.lane(SveSize::S, 2), 0x0b0a_0908);
    }

    #[test]
    fn advsimd_write_updates_the_z_alias_and_zeroes_the_upper_bits() {
        let mut s = CpuState::new();
        // Make every Z register visibly non-zero so a missed zeroing would show up.
        s.z[5] = ZReg::from_bytes(&[0xa5; ZREG_BYTES]);
        s.v[5] = u128::MAX;
        let value = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeffu128;
        s.set_vr(5, value);
        assert_eq!(s.vr(5), value);
        assert_eq!(s.zr(5).low_u128(), value, "Vn is the low half of Zn");
        assert!(
            s.zr(5).words[2..].iter().all(|word| *word == 0),
            "an Advanced SIMD write zeroes Zn above bit 127"
        );
        // The rest of the register file is untouched.
        assert_eq!(s.zr(4), ZReg::ZERO);
        s.assert_vz_alias();
        assert!(s.vz_alias_consistent());
    }

    #[test]
    fn sve_writes_refresh_the_v_view() {
        let mut s = CpuState::new();
        let pattern = ZReg::from_words([
            0x0706_0504_0302_0100,
            0x0f0e_0d0c_0b0a_0908,
            0x1716_1514_1312_1110,
            0x1f1e_1d1c_1b1a_1918,
        ]);
        s.set_zr(9, pattern);
        assert_eq!(s.vr(9), pattern.low_u128());
        s.assert_vz_alias();

        // A byte lane in the low half changes the V view.
        let mut expected = pattern.low_u128().to_le_bytes();
        expected[3] = 0x5a;
        s.set_z_lane(9, SveSize::B, 3, 0x5a);
        assert_eq!(s.vr(9), u128::from_le_bytes(expected));
        s.assert_vz_alias();

        // A lane above bit 127 leaves the V view alone, but the alias still holds.
        let before = s.vr(9);
        s.set_z_lane(9, SveSize::D, 2, 0xdead_beef_dead_beef);
        assert_eq!(s.vr(9), before);
        assert_eq!(s.z_lane(9, SveSize::D, 2), 0xdead_beef_dead_beef);
        s.assert_vz_alias();
    }

    #[test]
    fn alias_repair_helpers_handle_direct_storage_writes() {
        let mut s = CpuState::new();
        // A frame restore that carried Z only: Z wins.
        s.z[2] = ZReg::from_bytes(&[0x11; ZREG_BYTES]);
        assert!(!s.vz_alias_consistent());
        s.sync_v_from_z();
        assert_eq!(s.vr(2), s.zr(2).low_u128());
        s.assert_vz_alias();

        // A frame restore that carried V only: V wins and the Z upper bits are zeroed.
        s.v[3] = u128::MAX - 7;
        s.z[3] = ZReg::from_bytes(&[0xff; ZREG_BYTES]);
        assert!(!s.vz_alias_consistent());
        s.sync_z_from_v();
        assert_eq!(s.vr(3), s.zr(3).low_u128());
        assert!(s.zr(3).words[2..].iter().all(|word| *word == 0));
        s.assert_vz_alias();
    }

    #[test]
    fn sm_transition_clears_the_v_alias_with_the_z_file() {
        let mut s = CpuState::new();
        s.set_vr(1, u128::MAX);
        s.set_zr(2, ZReg::from_bytes(&[0x5a; ZREG_BYTES]));
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert_eq!(
            s.vr(1),
            0,
            "PSTATE.SM invalidates all of Z, so V is zero too"
        );
        assert_eq!(s.vr(2), 0);
        assert!(s.vz_alias_consistent());
        s.assert_vz_alias();
    }

    #[test]
    fn predicate_and_ffr_accessors_mask() {
        let mut s = CpuState::new();
        s.set_pr(3, 0xffff_ffff);
        assert_eq!(s.pr(3), u32::MAX);
        s.set_pr(3, !0u32);
        assert_eq!(s.pr(3), PREG_MASK);
        s.set_ffr(0x0000_000f);
        assert_eq!(s.ffr(), 0xf);
        s.set_pr(16, 0xffff_ffff);
        assert_eq!(s.pr(16), 0, "P16 does not exist");
        s.set_zr(32, ZReg::from_words([1, 2, 3, 4]));
        assert_eq!(s.zr(32), ZReg::ZERO);
    }

    #[test]
    fn zcr_el1_selects_every_architectural_length() {
        let mut s = CpuState::new();
        for len in 0..=15u64 {
            assert_eq!(s.set_zcr_el1(len), Ok(()));
            assert_eq!(s.zcr_el1(), len);
            assert_eq!(s.vl_bits(), (len as u32 + 1) * 128);
            assert_eq!(s.vl(), s.vl_bits());
            assert_eq!(s.vl_bytes(), s.vl_bits() / 8);
            assert_eq!(s.pred_bits(), s.vl_bytes());
            for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
                assert_eq!(
                    s.sve_elements(size),
                    s.vl_bytes() / size.bytes(),
                    "len {len} size {size:?}"
                );
            }
            assert_eq!(s.clamp_zcr_el1(len), None);
            assert_eq!(s.zcr_el1(), len);
        }
        // Upper bits are RES0 and do not affect the length.
        assert_eq!(s.set_zcr_el1(0xffff_ffff_ffff_ff03), Ok(()));
        assert_eq!(s.zcr_el1(), 3);
        assert_eq!(s.vl_bits(), 512);
    }

    #[test]
    fn set_vl_bits_validates_range_and_step() {
        let mut s = CpuState::new();
        for bits in (VL_MIN_BITS..=VL_MAX_BITS).step_by(VL_STEP_BITS as usize) {
            assert_eq!(s.set_vl_bits(bits), Ok(()));
            assert_eq!(s.vl_bits(), bits);
            assert_eq!(s.set_vl_bytes(bits / 8), Ok(()));
            assert_eq!(s.vl_bits(), bits);
        }
        for bits in [0, 64, 96, 192, 2176, 4096] {
            let error = s.set_vl_bits(bits).unwrap_err();
            assert_eq!(error.requested_bits, bits);
        }
        assert_eq!(
            s.vl_bits(),
            VL_MAX_BITS,
            "rejected writes leave the VL alone"
        );
        assert!(vl_bits_supported(128));
        assert!(vl_bits_supported(2048));
        assert!(!vl_bits_supported(0));
        assert!(!vl_bits_supported(4096));
    }

    #[test]
    fn full_width_predicates_and_ffr_mask_to_the_current_vl() {
        let mut s = CpuState::new();
        s.set_vl_bits(2048).unwrap();
        s.set_pred(1, PReg::ALL);
        assert_eq!(s.pred(1), PReg::ALL);
        assert_eq!(s.pred(1).count_ones(), 256);
        assert!(s.pred_bit(1, 0) && s.pred_bit(1, 255));
        s.set_pred_bit(1, 255, false);
        assert!(!s.pred_bit(1, 255));
        assert_eq!(s.pr(1), u32::MAX, "low 32-bit view");
        s.set_pr(2, 0x0f0f_0f0f);
        assert_eq!(s.pred(2).low_u32(), 0x0f0f_0f0f);
        s.set_ffr_pred(PReg::ALL);
        assert_eq!(s.ffr_pred().count_ones(), 256);
        s.set_ffr(0);
        assert_eq!(
            s.ffr_pred().count_ones(),
            224,
            "only the low 32 bits cleared"
        );
        // At 128 bits only 16 byte-lane bits exist, and the same storage masks down.
        s.set_vl_bits(128).unwrap();
        s.set_pred(3, PReg::ALL);
        assert_eq!(s.pred(3).count_ones(), 16);
        assert!(!s.pred_bit(3, 16));
        assert_eq!(s.pred(3).words[0], 0xffff);
    }

    #[test]
    fn z_lane_roundtrip_at_max_vl() {
        let mut s = CpuState::new();
        s.set_vl_bits(2048).unwrap();
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let lanes = s.sve_elements(size);
            for lane in 0..lanes {
                s.set_z_lane(9, size, lane, u64::MAX);
            }
            for lane in 0..lanes {
                let expected = rox_sem_lane_mask(size.bits());
                assert_eq!(s.z_lane(9, size, lane), expected, "{size:?} lane {lane}");
            }
        }
    }

    fn rox_sem_lane_mask(bits: u32) -> u64 {
        if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        }
    }

    #[test]
    fn reset_clears_sve_state() {
        let mut s = CpuState::new();
        s.set_z_lane(1, SveSize::D, 0, 42);
        s.set_pr(2, 3);
        s.set_ffr(0);
        s.set_zcr_el1(7).unwrap();
        s.reset();
        assert_eq!(s.zr(1), ZReg::ZERO);
        assert_eq!(s.pr(2), 0);
        assert_eq!(s.ffr(), PREG_MASK);
        assert_eq!(s.zcr_el1(), 1);
    }

    #[test]
    fn sme_reset_state() {
        let s = CpuState::new();
        assert_eq!(s.svl_bits(), 512);
        assert_eq!(s.svl_bytes(), 64);
        assert!(!s.streaming());
        assert!(!s.za_enabled());
        assert_eq!(s.svcr(), 0);
        assert_eq!(s.za, ZaArray::ZERO);
        assert_eq!(s.zt0, Zt0::ZERO);
        // The streaming length is explicit state and does not disturb the non-streaming VL.
        assert_eq!(s.vl_bits(), 256);
        assert_eq!(s.vl_bytes(), 32);
    }

    #[test]
    fn streaming_mode_selects_the_streaming_vector_length() {
        let mut s = CpuState::new();
        s.set_vl_bits(1024).unwrap();
        assert_eq!(s.vl_bits(), 1024);
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(s.streaming());
        assert!(!s.za_enabled());
        assert_eq!(s.vl_bits(), 512, "streaming SVE runs at SVL");
        assert_eq!(s.vl_bytes(), 64);
        assert_eq!(s.pred_bits(), 64);
        assert_eq!(s.zcr_el1(), 7, "ZCR_EL1 still holds the non-streaming VL");
        s.write_svcr(0, u64::from(SVCR_SM));
        assert!(!s.streaming());
        assert_eq!(s.vl_bits(), 1024, "leaving streaming restores ZCR_EL1's VL");
    }

    #[test]
    fn sm_transition_clears_vectors_predicates_and_ffr_only() {
        let mut s = CpuState::new();
        s.set_z_lane(1, SveSize::D, 0, 42);
        s.set_pr(2, 3);
        s.set_ffr(0);
        s.za.set_byte(0, 0, 0x5a);
        // Enabling and disabling SM both make Z/P/FFR UNKNOWN; ZA is unaffected by SM.
        for value in [u64::from(SVCR_SM), 0] {
            s.write_svcr(value, u64::from(SVCR_SM));
            assert_eq!(s.zr(1), ZReg::ZERO);
            assert_eq!(s.pr(2), 0);
            assert_eq!(s.ffr(), 0);
            assert_eq!(s.za.byte(0, 0), 0x5a, "SM must not touch ZA");
        }
        // A write that does not change SM leaves the register file alone.
        s.set_z_lane(1, SveSize::D, 0, 7);
        s.write_svcr(0, u64::from(SVCR_SM));
        assert_eq!(s.z_lane(1, SveSize::D, 0), 7);
    }

    #[test]
    fn za_transition_clears_za_only() {
        let mut s = CpuState::new();
        s.set_z_lane(0, SveSize::D, 0, 9);
        s.write_svcr(u64::from(SVCR_ZA), u64::from(SVCR_ZA));
        assert!(s.za_enabled());
        assert!(!s.streaming());
        s.za.set_byte(3, 4, 0xaa);
        s.za.set_byte(63, 63, 0xbb);
        assert_eq!(s.za.byte(3, 4), 0xaa);
        // Repeated SMSTART ZA does not clear.
        s.write_svcr(u64::from(SVCR_ZA), u64::from(SVCR_ZA));
        assert_eq!(s.za.byte(3, 4), 0xaa);
        // Disabling ZA makes it UNKNOWN (modelled as zero); Z is untouched.
        s.write_svcr(0, u64::from(SVCR_ZA));
        assert_eq!(s.za, ZaArray::ZERO);
        assert_eq!(s.z_lane(0, SveSize::D, 0), 9);
        // Re-enabling it also clears.
        s.za.set_byte(0, 0, 1);
        s.write_svcr(u64::from(SVCR_ZA), u64::from(SVCR_ZA));
        assert_eq!(s.za, ZaArray::ZERO);
    }

    #[test]
    fn za_transition_resets_zt0_and_sm_does_not() {
        // ResetSMEState() resets ZT0 as well as ZA when PSTATE.ZA changes. Both directions
        // clear it here because rox models the UNKNOWN of the 1->0 direction as zero; a write
        // that leaves PSTATE.ZA alone must preserve it.
        let mut s = CpuState::new();
        s.zt0.set_byte(0, 0x5a);
        s.zt0.set_byte(63, 0xa5);
        s.write_svcr(u64::from(SVCR_ZA), u64::from(SVCR_ZA));
        assert_eq!(s.zt0, Zt0::ZERO, "0->1 ZA transition resets ZT0");
        s.zt0.set_byte(7, 0x11);
        s.write_svcr(u64::from(SVCR_ZA), u64::from(SVCR_ZA));
        assert_eq!(s.zt0.byte(7), 0x11, "repeated SMSTART ZA preserves ZT0");
        // An SM-only transition leaves ZA and ZT0 alone.
        s.write_svcr(u64::from(SVCR_ZA | SVCR_SM), u64::from(SVCR_SM));
        assert_eq!(s.zt0.byte(7), 0x11, "SM does not reset ZT0");
        assert_eq!(s.zt0.byte(0), 0);
        // Disabling ZA makes ZT0 UNKNOWN, which rox models as zero.
        s.write_svcr(0, u64::from(SVCR_ZA));
        assert_eq!(s.zt0, Zt0::ZERO, "1->0 ZA transition resets ZT0");
    }

    #[test]
    fn za_rows_and_the_zero_mask_mapping() {
        let mut s = CpuState::new();
        for row in 0..ZA_ROWS as u32 {
            for column in 0..ZA_ROW_BYTES as u32 {
                s.za.set_byte(row, column, (row * 7 + column) as u8);
            }
        }
        assert_eq!(s.za.row(0)[0], 0);
        assert_eq!(s.za.row(0)[1], 1);
        assert_eq!(s.za.row(1)[0], 7);
        // ZERO {ZA0.S} is mask 0x11 and clears rows whose index is a multiple of four.
        s.za.clear_mask(0x11);
        for row in 0..ZA_ROWS as u32 {
            if row % 4 == 0 {
                assert_eq!(s.za.row(row), &[0u8; 64][..], "row {row} cleared");
            } else {
                assert_ne!(s.za.row(row)[0], 0, "row {row} untouched");
            }
        }
        // Mask 0xff clears everything.
        s.za.clear_mask(0xff);
        assert_eq!(s.za, ZaArray::ZERO);
    }

    #[test]
    fn layout_is_stable() {
        use core::mem::{align_of, offset_of, size_of};
        assert_eq!(offset_of!(CpuState, x), 0);
        assert_eq!(offset_of!(CpuState, sp), 248);
        assert_eq!(offset_of!(CpuState, pc), 256);
        assert_eq!(offset_of!(CpuState, nzcv), 264);
        assert_eq!(offset_of!(CpuState, fpcr), 268);
        assert_eq!(offset_of!(CpuState, fpsr), 272);
        assert_eq!(offset_of!(CpuState, tpidr_el0), 280);
        assert_eq!(offset_of!(CpuState, exclusive_addr), 288);
        assert_eq!(offset_of!(CpuState, exclusive_value), 296);
        assert_eq!(offset_of!(CpuState, exclusive_size), 304);
        assert_eq!(offset_of!(CpuState, exclusive_valid), 305);
        assert_eq!(offset_of!(CpuState, rel_pending), 306);
        assert_eq!(offset_of!(CpuState, _reserved), 307);
        assert_eq!(offset_of!(CpuState, v), 320);
        assert_eq!(offset_of!(CpuState, z), 832);
        assert_eq!(offset_of!(CpuState, p), 9024);
        assert_eq!(offset_of!(CpuState, ffr), 9536);
        assert_eq!(offset_of!(CpuState, zcr_el1), 9568);
        assert_eq!(offset_of!(CpuState, svcr), 9572);
        assert_eq!(offset_of!(CpuState, svl_bits), 9576);
        assert_eq!(offset_of!(CpuState, za), 9600);
        assert_eq!(offset_of!(CpuState, zt0), 13696);
        assert_eq!(offset_of!(CpuState, smcr_el1), 13760);
        assert_eq!(offset_of!(CpuState, smcr_el3), 13764);
        assert_eq!(offset_of!(CpuState, id_aa64smfr0_el1), 13768);
        assert_eq!(offset_of!(CpuState, id_aa64pfr1_el1), 13776);
        assert_eq!(offset_of!(CpuState, interrupt), 13784);
        assert_eq!(align_of::<CpuState>(), 64);
        assert_eq!(offset_of!(CpuState, id_aa64isar0_el1), 13792);
        assert_eq!(offset_of!(CpuState, id_aa64zfr0_el1), 13824);
        assert_eq!(offset_of!(CpuState, tpidr2_el0), 13832);
        assert_eq!(offset_of!(CpuState, id_aa64mmfr2_el1), 13840);
        assert_eq!(offset_of!(CpuState, pstate_ext), 13848);
        assert_eq!(offset_of!(CpuState, exclusive_gen), 13852);
        assert_eq!(offset_of!(CpuState, exclusive_value_hi), 13856);
        assert_eq!(offset_of!(CpuState, indirect_base), 13864);
        assert_eq!(offset_of!(CpuState, z_stale), 13872);
        assert_eq!(offset_of!(CpuState, jit_frame), 13904);
        assert_eq!(offset_of!(CpuState, jit_host_sp), 13912);
        assert_eq!(offset_of!(CpuState, jit_host_limit), 13920);
        assert_eq!(offset_of!(CpuState, jit_dispatch), 13928);
        assert_eq!(offset_of!(CpuState, jit_fp_tiny), 13936);
        assert_eq!(offset_of!(CpuState, jit_system_tlb), 13952);
        assert_eq!(size_of::<CpuState>(), 14016);
        assert_eq!(align_of::<ZReg>(), 32);
        assert_eq!(size_of::<ZReg>(), 256);
        assert_eq!(align_of::<PReg>(), 32);
        assert_eq!(size_of::<PReg>(), 32);
        assert_eq!(ZREG_BYTES, 256);
        assert_eq!(PREG_BYTES, 32);
        assert_eq!(PREG_MAX_BITS, 256);
        assert_eq!(size_of::<PReg>(), PREG_BYTES);
        assert_eq!(ZA_BYTES, 4096);
        assert_eq!(ZA_ROWS, 64);
        assert_eq!(ZA_ROW_BYTES, 64);
        assert_eq!(SVL_BITS, 512);
        assert_eq!(SVL_BYTES, 64);
        assert_eq!(align_of::<ZaArray>(), 64);
        assert_eq!(size_of::<ZaArray>(), ZA_BYTES);
        assert_eq!(size_of::<Zt0>(), ZT0_BYTES);
        assert_eq!(ZT0_BITS, 512);
        assert_eq!(ZT0_BYTES, 64);
    }

    #[test]
    fn smcr_defaults_and_programmable_svl() {
        let mut s = CpuState::new();
        assert_eq!(s.smcr_el1(), u64::from(SMCR_RESET));
        assert_eq!(s.smcr_el3(), u64::from(SMCR_RESET));
        assert_eq!(s.svl_bits(), 512);
        assert!(s.fa64_enabled(), "the reset value enables FA64");
        assert!(
            !s.ezt0_enabled(),
            "the generic reset is EZT0-clear; the SME2 persona projection sets it"
        );

        // LEN is the request; the effective SVL is clamped and rounded down to a supported
        // power of two, exactly like ImplementedSMEVectorLength().
        for (len, svl) in [
            (0u32, 128u32),
            (1, 256),
            (2, 256),
            (3, 512),
            (4, 512),
            (15, 512),
        ] {
            s.set_smcr_el1(u64::from(len));
            assert_eq!(s.smcr_el1() & u64::from(SMCR_LEN_MASK), u64::from(len));
            assert_eq!(s.svl_bits(), svl, "LEN {len}");
        }
        assert_eq!(CpuState::implemented_svl_bits(384), 256);
        assert_eq!(CpuState::implemented_svl_bits(2048), 512);

        // FA64 and EZT0 are independently writable and bits 8:4 are RAZ.
        s.set_smcr_el3(u64::from(SMCR_FA64 | SMCR_EZT0));
        s.set_smcr_el1(u64::from(SMCR_FA64 | SMCR_EZT0) | 0x1f0);
        assert_eq!(s.smcr_el1(), u64::from(SMCR_FA64 | SMCR_EZT0));
        assert!(s.fa64_enabled());
        assert!(s.ezt0_enabled());
        s.set_smcr_el1(0);
        assert!(!s.fa64_enabled());
        assert!(!s.ezt0_enabled());
        assert_eq!(s.svl_bits(), 128);
    }

    #[test]
    fn smcr_el3_bounds_the_svl_and_fa64() {
        let mut s = CpuState::new();
        s.set_smcr_el1(u64::from(SMCR_FA64) | 3);
        s.set_smcr_el3(u64::from(SMCR_FA64) | 1);
        assert_eq!(s.svl_bits(), 256, "SMCR_EL3.LEN caps the effective SVL");
        s.set_smcr_el3(u64::from(SMCR_FA64) | 3);
        assert_eq!(s.svl_bits(), 512);
        // IsFullA64Enabled() requires FA64 in both registers.
        s.set_smcr_el3(3);
        assert!(!s.fa64_enabled());
        s.set_smcr_el3(u64::from(SMCR_FA64) | 3);
        s.set_smcr_el1(3);
        assert!(!s.fa64_enabled());
        s.set_smcr_el1(u64::from(SMCR_FA64) | 3);
        assert!(s.fa64_enabled());
    }

    #[test]
    fn narrowing_the_svl_zeroes_the_upper_zp_storage_while_streaming() {
        let mut s = CpuState::new();
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        s.set_z_lane(0, SveSize::B, 63, 0x12);
        s.set_pr(0, u32::MAX);
        s.ffr = PReg::ALL;
        // Narrow from 512 to 128 bits: the upper words are no longer architecturally visible
        // and QEMU's narrowing choice is to clear them.
        s.set_smcr_el1(0);
        assert_eq!(s.svl_bits(), 128);
        assert_eq!(s.z_lane(0, SveSize::B, 63), 0);
        assert_eq!(s.z_lane(0, SveSize::D, 1), 0);
        assert_eq!(s.pr(0), 0xffff, "16 byte lanes at 128 bits");
        assert_eq!(s.ffr(), 0xffff);
        // Widening keeps the surviving low elements (the other CONSTRAINED UNPREDICTABLE
        // choice, and the one QEMU makes).
        s.set_z_lane(0, SveSize::D, 0, 0x55);
        s.set_smcr_el1(3);
        assert_eq!(s.svl_bits(), 512);
        assert_eq!(s.z_lane(0, SveSize::D, 0), 0x55);
        assert_eq!(s.z_lane(0, SveSize::B, 63), 0);
    }

    #[test]
    fn set_svl_bits_accepts_only_implemented_lengths() {
        let mut s = CpuState::new();
        for bits in [128u32, 256, 512] {
            assert_eq!(s.set_svl_bits(bits), Ok(()));
            assert_eq!(s.svl_bits(), bits);
        }
        for bits in [0u32, 64, 384, 1024, 2048] {
            let error = s.set_svl_bits(bits).unwrap_err();
            assert_eq!(error.requested_bits(), bits);
            assert_eq!(s.svl_bits(), 512, "a rejected write leaves the SVL alone");
        }
    }

    #[test]
    fn sme1_setter_keeps_the_legacy_image() {
        let mut s = CpuState::new();
        assert!(!s.sme_supported());
        assert_eq!(s.id_aa64smfr0_el1, 0);
        s.set_sme_persona(true);
        assert!(s.sme_supported());
        assert_eq!(s.id_aa64smfr0_el1, ID_AA64SMFR0_IMPLEMENTED);
        assert_eq!(
            s.id_aa64pfr1_el1 & ID_AA64PFR1_SME,
            ID_AA64PFR1_SME_IMPLEMENTED
        );
        assert_eq!(
            s.smcr_el1 & SMCR_EZT0,
            0,
            "the SME1 setter leaves ZT0 disabled"
        );
        s.set_sme_persona(false);
        assert!(!s.sme_supported());
        assert_eq!(s.id_aa64smfr0_el1, 0);
    }

    #[test]
    fn sme2_persona_projects_the_id_registers_and_zt0_reset() {
        // Field positions from the 2025-12 ID_AA64SMFR0_EL1 layout. A guest reads these
        // fields to decide whether it may dispatch streaming SME2, so the projected image
        // must name every implemented optional group.
        assert_eq!(ID_AA64SMFR0_SMEVER, 0xf << 56);
        assert_eq!(ID_AA64SMFR0_SMEVER_SME2, 1 << 56);
        assert_eq!(ID_AA64SMFR0_LUTV2, 1 << 60);
        assert_eq!(ID_AA64SMFR0_I16I32, 0x5 << 44);
        assert_eq!(ID_AA64SMFR0_B16B16, 1 << 43);
        assert_eq!(ID_AA64SMFR0_F16F16, 1 << 42);
        assert_eq!(ID_AA64SMFR0_F8F16, 1 << 41);
        assert_eq!(ID_AA64SMFR0_F8F32, 1 << 40);
        assert_eq!(ID_AA64SMFR0_BI32I32, 1 << 33);
        assert_eq!(ID_AA64PFR1_SME2_IMPLEMENTED, 2 << ID_AA64PFR1_SME_SHIFT);

        assert_eq!(
            ID_AA64SMFR0_SME2_IMPLEMENTED & ID_AA64SMFR0_SMEVER,
            ID_AA64SMFR0_SMEVER_SME2
        );
        assert_ne!(ID_AA64SMFR0_SME2_IMPLEMENTED & ID_AA64SMFR0_LUTV2, 0);
        assert_ne!(
            ID_AA64SMFR0_SME2_IMPLEMENTED & ID_AA64SMFR0_BI32I32,
            0,
            "BMOPA/BMOPS are complete, so BI32I32 is advertised"
        );
        assert_eq!(ID_AA64SMFR0_SME2_IMPLEMENTED & (1 << 61), 0, "LUT6");
        assert_ne!(ID_AA64SMFR0_SME2_IMPLEMENTED, ID_AA64SMFR0_IMPLEMENTED);

        let mut s = CpuState::new();
        s.set_sme2_persona(true);
        assert!(s.sme_supported());
        assert_eq!(s.id_aa64smfr0_el1, ID_AA64SMFR0_SME2_IMPLEMENTED);
        assert_eq!(
            s.id_aa64pfr1_el1 & ID_AA64PFR1_SME,
            ID_AA64PFR1_SME2_IMPLEMENTED
        );
        assert_eq!(
            s.smcr_el1, SMCR_RESET_SME2,
            "the SME2 persona installs the EZT0-enabled reset"
        );
        assert_eq!(s.smcr_el3, SMCR_RESET_SME2);
        assert!(s.ezt0_enabled());

        // A narrowed length survives the projection, and clearing the persona removes only
        // the advertisement and the ZT0 enable, not the requested SVL.
        s.set_svl_bits(256).unwrap();
        s.set_sme2_persona(true);
        assert_eq!(s.svl_bits(), 256);
        assert!(s.ezt0_enabled());
        s.set_sme2_persona(false);
        assert!(!s.sme_supported());
        assert_eq!(s.id_aa64smfr0_el1, 0);
        assert!(!s.ezt0_enabled());
        assert_eq!(s.svl_bits(), 256);
    }
}
