//! ELF loading, initial-stack construction and the bridge to the dynamic linker.

use core::fmt;

use rox_a64::Persona;
use rox_mem::{AddressSpace, GuestAddr, PAGE_SIZE, Perms, VmSpace, VmaKind, align_down};
use rox_state::{CpuState, vl_bits_supported};

use crate::UserError;
use crate::dynlink::{self, InterpInfo, LoadMode, Sysroot};

/// Base chosen for an ET_DYN (PIE or static-PIE) main image. Well below 1 GiB so code offsets are
/// small.
pub const DYN_BASE: GuestAddr = 0x1_0000;
/// Size of the synthetic initial stack.
pub const STACK_SIZE: u64 = 8 * 1024 * 1024;

/// Linux auxiliary vector tags used by the initial stack.
pub mod at {
    pub const NULL: u64 = 0;
    pub const PHDR: u64 = 3;
    pub const PHENT: u64 = 4;
    pub const PHNUM: u64 = 5;
    pub const PAGESZ: u64 = 6;
    pub const BASE: u64 = 7;
    pub const FLAGS: u64 = 8;
    pub const ENTRY: u64 = 9;
    pub const UID: u64 = 11;
    pub const EUID: u64 = 12;
    pub const GID: u64 = 13;
    pub const EGID: u64 = 14;
    pub const PLATFORM: u64 = 15;
    pub const HWCAP: u64 = 16;
    pub const CLKTCK: u64 = 17;
    pub const SECURE: u64 = 23;
    pub const RANDOM: u64 = 25;
    pub const HWCAP2: u64 = 26;
    pub const EXECFN: u64 = 31;
    pub const MINSIGSTKSZ: u64 = 51;
}

/// A loaded program: guest address space plus the initial register state.
///
/// The default space is [`VmSpace`] (T0 tests and non-identity mode). The identity-mapped
/// [`HostSpace`] is used through [`load_elf_into`] or [`load_elf_host`].
#[derive(Debug)]
pub struct LoadedImage<S = VmSpace> {
    /// Guest address space with the image and initial stack mapped.
    pub mem: S,
    /// Initialised architectural state (pc, sp, tpidr_el0; argc/argv/envp are on the stack).
    pub state: CpuState,
    /// Entry point of the main image (what `AT_ENTRY` reports).
    pub entry: GuestAddr,
    /// Load bias of the main image (0 for ET_EXEC, [`DYN_BASE`] or higher for ET_DYN).
    pub base: GuestAddr,
    /// Guest address of the program header table of the main image.
    pub phdr: GuestAddr,
    /// Size of one program header.
    pub phentsize: u16,
    /// Number of program headers.
    pub phnum: u16,
    /// Initial program break (page aligned, end of the main image).
    pub brk_base: GuestAddr,
    /// Address one past the top of the initial stack.
    pub stack_top: GuestAddr,
    /// Initial stack pointer.
    pub sp: GuestAddr,
    /// argc.
    pub argc: u64,
    /// Guest address of `argv[0]`.
    pub argv: GuestAddr,
    /// Guest address of `envp[0]`.
    pub envp: GuestAddr,
    /// Guest address of the 16 random bytes for AT_RANDOM.
    pub random: GuestAddr,
    /// Guest address of the first auxiliary vector entry.
    pub auxv: GuestAddr,
    /// The program interpreter, when the image was started through one.
    pub interp: Option<InterpInfo>,
    /// Thread pointer installed in `TPIDR_EL0`, when static TLS was set up here.
    pub tls_tp: Option<GuestAddr>,
    /// Shared objects mapped by the eager loader, in load order.
    pub libraries: Vec<String>,
}

/// Configuration for loading one program image.
#[derive(Clone, Debug)]
pub struct LoadConfig {
    /// CPU persona advertised through auxv and used for decoding.
    pub persona: Persona,
    /// Guest sysroot for the interpreter and shared libraries. `None` means discover one with
    /// [`Sysroot::discover`].
    pub sysroot: Option<std::path::PathBuf>,
    /// Whether to start `PT_INTERP` or to load dependencies eagerly.
    pub mode: LoadMode,
    /// Path of the main image on the host, used to expand `$ORIGIN` run paths.
    pub main_path: Option<std::path::PathBuf>,
    /// Initial SVE vector length in bits (128..2048 in 128-bit steps).
    ///
    /// `None` consults the `ROX_SVE_VL` environment variable and otherwise leaves the
    /// architectural default of 256 bits. The value is installed in the returned
    /// [`CpuState`] before the first instruction executes.
    pub sve_vl_bits: Option<u32>,
}

impl Default for LoadConfig {
    fn default() -> Self {
        LoadConfig {
            persona: Persona::baseline(),
            sysroot: None,
            mode: LoadMode::Interpreter,
            main_path: None,
            sve_vl_bits: None,
        }
    }
}

impl fmt::Display for LoadConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.sysroot {
            Some(path) => write!(f, "sysroot={} mode={:?}", path.display(), self.mode),
            None => write!(f, "sysroot=auto mode={:?}", self.mode),
        }
    }
}

/// Persona for the current SVE foundation: the baseline feature set plus SVE.
///
/// SVE2 is advertised. A fresh audit of the 277 representative FEAT_SVE2 encoding forms in the
/// 2026-03 SVE instruction index (232 distinct path classes, excluding FEAT_SVE2p1/FEAT_SVE2.2,
/// FP8, FAMINMAX and anything gated on a separate feature) now decodes every form with the
/// expected mnemonic: the final wave added indexed `MUL/MLA/MLS/SQDMULH/SQRDMULH/SQRDMLAH/
/// SQRDMLSH`, `SQRDCMLAH` (vector and indexed), and the FEAT_I8MM `SMMLA/UMMLA/USMMLA`
/// matrix family; the Advanced SIMD SMMLA/UMMLA/USMMLA forms execute as well, and
/// HWCAP_ASIMD is part of every persona now, so HWCAP2_I8MM is consistent for both.
/// HWCAP2_SVE2 and HWCAP2_SVE2P1 are set only for this persona; the baseline persona keeps
/// them clear.  The complete FEAT_FP8 group (FPMR plus F8CVT/F8FMA/F8DP4/F8DP2 and both
/// E4M3/E5M2 formats) executes and is advertised through HWCAP2_FPMR and HWCAP2_F8*.
/// The complete FEAT_SVE2p2 zeroing class and FEAT_SVE_B16B16 non-widening BFloat16 group
/// execute, so HWCAP_SVE2P2 (AT_HWCAP bit 41) and HWCAP2_SVE_B16B16 (bit 45) are advertised
/// for the SVE2 personas too (docs/SVE.md section 6).
/// The complete FEAT_SVE_AES2 group (vector AESE/AESD, the indexed two- and
/// four-register rounds and PMULL/PMLAL) executes, so the SVE crypto personas also advertise
/// HWCAP2_SVEAES, HWCAP2_SVEPMULL and the upper-half HWCAP_SVE_AES2 bit (bit 39); a
/// crypto-less persona keeps them clear. HWCAP2_BF16 follows the persona's bf16 flag (the SVE
/// persona inherits the baseline feature set, which excludes FEAT_BF16, not because the SVE
/// BF16 group is missing; the MAX persona sets both HWCAP2_BF16 and HWCAP2_SVEBF16). Every
/// FEAT_BF16 form that the bit promises executes exactly (docs/ADVSIMD.md).
/// There are no predicated SVE FCMP/FCMPE encodings: the predicate-writing compares are
/// FCM<cc>.
///
/// This is the persona a caller should pass to [`load_elf_with`] or set on
/// [`RunOptions`](crate::RunOptions) to make a real `-march=armv8-a+sve` binary discover SVE
/// through `AT_HWCAP` and configure it through `PR_SVE_SET_VL`/`PR_SVE_GET_VL`. The initial
/// vector length comes from [`LoadConfig::sve_vl_bits`] or `ROX_SVE_VL` and defaults to 256
/// bits.
pub fn sve_persona() -> Persona {
    let mut persona = Persona::baseline();
    persona.sve = true;
    persona.sve2 = true;
    persona.sme = false;
    persona
}

/// Persona for the SME foundation: baseline plus SVE/SVE2 and complete FEAT_SME2.
///
/// This is the persona a caller passes to [`load_elf_with`] or sets on
/// [`RunOptions`](crate::RunOptions) to make an SME-aware libc discover `HWCAP2_SME` and
/// `HWCAP2_SME2` through `AT_HWCAP2`, read the matching `ID_AA64SMFR0_EL1` fields, and
/// configure SVL through `SMCR_EL1`.  The `sme` flag enables the complete FEAT_SME2 base
/// instruction set plus the optional I16I64, F64F64, I8I32, F16F32, B16F32, F32F32, I16I32,
/// BI32I32, B16B16, F16F16, F8F16 and F8F32 groups; the ID registers and `AT_HWCAP2` report
/// exactly that set.  FA64 is part of the advertised set, and the loader projects
/// `SMCR_RESET_SME2` so EZT0 is enabled in both SMCRs from the first instruction.
///
/// Every persona with `sme` set advertises the SME group; the baseline, `sve` and `sve2`
/// personas keep every SME bit clear.  `sme2` is an accepted alias for this persona because
/// the SME implementation is now FEAT_SME2 rather than an SME1-only subset.
pub fn sme_persona() -> Persona {
    let mut persona = Persona::baseline();
    persona.sve = true;
    persona.sve2 = true;
    persona.sme = true;
    persona
}

/// Persona for SVE without SVE2: the baseline feature set plus SVE.
///
/// This is the --persona=sve projection. It advertises HWCAP_SVE while keeping HWCAP2_SVE2
/// clear, which is what a -march=armv8-a+sve binary expects; the decoder can still execute
/// FEAT_SVE2 instructions, because decode gating is a property of the implementation, not of
/// the advertisement.
pub fn sve1_persona() -> Persona {
    let mut persona = Persona::baseline();
    persona.sve = true;
    persona.sve2 = false;
    persona.sme = false;
    persona
}

/// Project the persona's EL0-visible feature ID registers into `state` (the SME fields of
/// `ID_AA64PFR1_EL1` are installed separately by `set_sme2_persona`; the BT and SSBS fields are
/// merged in here).
pub fn project_id_regs(state: &mut CpuState, persona: &Persona) {
    let ids = persona.id_regs();
    state.id_aa64isar0_el1 = ids.isar0;
    state.id_aa64isar1_el1 = ids.isar1;
    state.id_aa64isar2_el1 = ids.isar2;
    state.id_aa64pfr0_el1 = ids.pfr0;
    state.id_aa64zfr0_el1 = ids.zfr0;
    state.id_aa64mmfr2_el1 = ids.mmfr2;
    state.id_aa64pfr1_el1 = (state.id_aa64pfr1_el1 & !0xff) | ids.pfr1;
}

/// Canonical command-line persona names, in increasing feature order.
pub const PERSONA_NAMES: [&str; 8] = [
    "baseline",
    "sve",
    "sve2",
    "sme",
    "sme2",
    "neoverse-n2",
    "armv9.4",
    "max",
];

/// Map a canonical command-line persona name to its loader/decoder projection.
///
/// baseline is the default, sve advertises SVE1 only, sve2 is sve_persona, sme and sme2 are
/// both sme_persona (the SME projection now carries complete FEAT_SME2) and max is
/// Persona::MAX. The name is matched exactly; callers that accept user input should trim it
/// first (the CLI does).
pub fn persona_named(name: &str) -> Option<Persona> {
    match name {
        "baseline" => Some(Persona::baseline()),
        "sve" => Some(sve1_persona()),
        "sve2" => Some(sve_persona()),
        "sme" | "sme2" => Some(sme_persona()),
        "neoverse-n2" => Some(Persona::NEOVERSE_N2),
        "armv9.4" => Some(Persona::ARMV9_4),
        "max" => Some(Persona::MAX),
        _ => None,
    }
}

/// Project a decoder persona onto aarch64 AT_HWCAP/AT_HWCAP2 bits.
///
/// The bits advertise what rox itself can execute, never more. This is deliberately rough for
/// wave 1: tests only require that a plausible aarch64 feature set is visible.
pub fn hwcap(persona: &Persona) -> (u64, u64) {
    const FP: u64 = 1 << 0;
    // T0 now executes the mandatory Advanced SIMD surface and the optional FCMA, FRINTTS,
    // BF16 and RDM groups; docs/ADVSIMD.md records the audit (1112 checked encodings, all
    // executed, plus the qemu differential fixtures).
    const ASIMD: u64 = 1 << 1;
    const EVTSTRM: u64 = 1 << 2;
    const AES: u64 = 1 << 3;
    const PMULL: u64 = 1 << 4;
    const SHA1: u64 = 1 << 5;
    const SHA2: u64 = 1 << 6;
    const CRC32: u64 = 1 << 7;
    const ATOMICS: u64 = 1 << 8;
    const FPHP: u64 = 1 << 9;
    const ASIMDHP: u64 = 1 << 10;
    const ASIMDRDM: u64 = 1 << 12;
    const JSCVT: u64 = 1 << 13;
    const LRCPC: u64 = 1 << 15;
    const SVE: u64 = 1 << 22;
    const ASIMDFHM: u64 = 1 << 23;
    const USCAT: u64 = 1 << 25;
    const FLAGM: u64 = 1 << 27;

    const H2_SVE2: u64 = 1 << 1;
    // FEAT_SVE2p1: the whole base SVE2.1 surface is decoded and executed.
    const H2_SVE2P1: u64 = 1 << 36;
    // FEAT_SVE2p2 is an AT_HWCAP bit (41), not an HWCAP2 bit.  Linux calls it
    // HWCAP_SVE2P2; HWCAP2 bit 41 is HWCAP2_SME_B16B16.  The whole remaining /Z class
    // (sign/zero extends, FSQRT/BFCVT, FCVTZS/FCVTZU and the top conversions) executes.
    const SVE2P2: u64 = 1 << 41;
    // FEAT_SVE_B16B16 (HWCAP2 bit 45) adds the non-widening SVE BFloat16 arithmetic group:
    // BFADD/BFSUB/BFMUL/BFMAX/BFMIN/BFMAXNM/BFMINNM and BFMLA/BFMLS, all vectors (the
    // architecture has no indexed non-widening form).
    const H2_SVE_B16B16: u64 = 1 << 45;
    // FEAT_FPMR and the FEAT_FP8 group are complete and gated on the SVE2 persona below.
    const H2_FPMR: u64 = 1 << 48;
    const H2_F8CVT: u64 = 1 << 51;
    const H2_F8FMA: u64 = 1 << 52;
    const H2_F8DP4: u64 = 1 << 53;
    const H2_F8DP2: u64 = 1 << 54;
    const H2_F8E4M3: u64 = 1 << 55;
    const H2_F8E5M2: u64 = 1 << 56;
    // FEAT_SVE_AES / FEAT_SVE_PMULL128 are the SVE1 crypto halves; FEAT_SVE_AES2 is the
    // SVE2 multi-vector group and lives in the upper half of the 64-bit AT_HWCAP.
    const H2_SVEAES: u64 = 1 << 2;
    const H2_SVEPMULL: u64 = 1 << 3;
    const SVE_AES2: u64 = 1 << 39;
    const H2_SME: u64 = 1 << 23;
    const H2_SME_I16I64: u64 = 1 << 24;
    const H2_SME_F64F64: u64 = 1 << 25;
    const H2_SME_I8I32: u64 = 1 << 26;
    const H2_SME_F16F32: u64 = 1 << 27;
    const H2_SME_B16F32: u64 = 1 << 28;
    const H2_SME_F32F32: u64 = 1 << 29;
    const H2_SME_FA64: u64 = 1 << 30;
    const H2_SME2: u64 = 1 << 37;
    const H2_SME2P1: u64 = 1 << 38;
    const H2_SME_I16I32: u64 = 1 << 39;
    const H2_SME_BI32I32: u64 = 1 << 40;
    const H2_SME_B16B16: u64 = 1 << 41;
    const H2_SME_F16F16: u64 = 1 << 42;
    const H2_FLAGM2: u64 = 1 << 7;
    const H2_I8MM: u64 = 1 << 13;
    const H2_BF16: u64 = 1 << 14;
    const H2_SVEBF16: u64 = 1 << 12;
    const H2_MOPS: u64 = 1 << 43;

    // T0 executes scalar FP but only part of Advanced SIMD, and it has no MOPS, acquire-load or
    // FlagM support yet. Advertising those bits would steer glibc's IFUNC selection (string and
    // memory routines, MOPS `cpy*`) into instructions the tier cannot execute, so they are
    // withheld here until the translator covers them. AT_HWCAP is supposed to describe what rox
    // can run, not what an ideal Armv8.2 core has.
    // Advanced SIMD is part of the AArch64 baseline: every persona reports it.
    let mut cap = FP | ASIMD | EVTSTRM;
    let mut cap2 = 0;
    if persona.crc {
        cap |= CRC32;
    }
    if persona.crypto {
        // T0 implements every PMULL/PMULL2 form (1D and 8H, both Q variants), so the crypto
        // group is advertised as a whole: AES, PMULL, SHA-1 and SHA-2.
        cap |= AES | PMULL | SHA1 | SHA2;
    }
    if persona.lse {
        cap |= ATOMICS;
    }
    if persona.fp16 {
        cap |= FPHP | ASIMDHP | ASIMDFHM;
    }
    // FEAT_RDM: SQRDMLAH/SQRDMLSH execute exactly in the vector, scalar and by-element forms,
    // so HWCAP_ASIMDRDM follows the persona flag.
    if persona.rdm {
        cap |= ASIMDRDM;
    }
    if persona.jscvt {
        cap |= JSCVT;
    }
    // FEAT_LRCPC/LRCPC2/LRCPC3: LDAPR, LDAPUR/STLUR and the LRCPC3 pair/writeback/SIMD forms
    // all execute (as ordinary accesses on the TSO host). HWCAP_LRCPC is advertised only by the
    // personas that opt into the newer feature set, so the baseline's IFUNC choices are
    // unchanged.
    const ILRCPC: u64 = 1 << 26;
    const H2_LRCPC3: u64 = 1 << 46;
    if persona.lrcpc && (persona.lrcpc2 || persona.lrcpc3) {
        cap |= LRCPC;
    }
    if persona.lrcpc2 {
        cap |= ILRCPC;
    }
    if persona.lrcpc3 {
        cap2 |= H2_LRCPC3;
    }
    if persona.lse2 {
        cap |= USCAT;
    }
    // FEAT_FlagM (CFINV/RMIF/SETF8/SETF16) and FlagM2 (AXFLAG/XAFLAG) execute; like LRCPC the
    // bits follow the newer personas only.
    if persona.flagm && persona.flagm2 {
        cap |= FLAGM;
        cap2 |= H2_FLAGM2;
    }
    // Every other Armv8.x/9.x feature this persona carries (see Persona::id_regs, which must
    // agree bit for bit).
    const FCMA: u64 = 1 << 14;
    const DCPOP: u64 = 1 << 16;
    const SHA3: u64 = 1 << 17;
    const SM3: u64 = 1 << 18;
    const SM4: u64 = 1 << 19;
    const SHA512: u64 = 1 << 21;
    const DIT: u64 = 1 << 24;
    const SSBS: u64 = 1 << 28;
    const SB: u64 = 1 << 29;
    const PACA: u64 = 1 << 30;
    const PACG: u64 = 1 << 31;
    const H2_DCPODP: u64 = 1;
    const H2_FRINT: u64 = 1 << 8;
    const H2_RNG: u64 = 1 << 16;
    const H2_BTI: u64 = 1 << 17;
    const H2_WFXT: u64 = 1 << 31;
    const H2_HBC: u64 = 1 << 44;
    const H2_CSSC: u64 = 1 << 34;
    if persona.sha3 {
        cap |= SHA3 | SHA512;
    }
    if persona.sm4 {
        cap |= SM3 | SM4;
    }
    // HWCAP_CPUID: MRS of the EL0 feature ID registers is emulated (Persona::id_regs).
    const CPUID: u64 = 1 << 11;
    const ASIMDDP: u64 = 1 << 20;
    if persona.v85_misc {
        cap |= FCMA | DCPOP | DIT | SSBS | SB | CPUID;
        if persona.dotprod {
            cap |= ASIMDDP;
        }
        cap2 |= H2_DCPODP | H2_FRINT;
    }
    if persona.pauth {
        cap |= PACA | PACG;
    }
    if persona.bti {
        cap2 |= H2_BTI;
    }
    if persona.rng {
        cap2 |= H2_RNG;
    }
    if persona.v88_hints {
        cap2 |= H2_WFXT | H2_HBC;
    }
    if persona.cssc {
        cap2 |= H2_CSSC;
    }
    if persona.sve {
        cap |= SVE;
    }
    if persona.sve2 {
        cap2 |= H2_SVE2;
    }
    // The 2022+ SVE/FP8 additions are advertised by the personas that model a newer core;
    // the Armv9.0 neoverse-n2 persona keeps them clear.
    if persona.sve2 && persona.sve2_ext {
        cap2 |= H2_SVE2P1;
        // FEAT_FPMR and the complete FEAT_FP8 group.  FPMR is written and read by MSR/MRS
        // and drives the F8S1/F8S2/F8D formats, LSCALE/LSCALE2, NSCALE and OSC/OSM; F8CVT
        // (F1CVT/F2CVT/BF1CVT/BF2CVT, FCVTN/FCVTNB/FCVTNT/BFCVTN), F8FMA (FMLALB/T and
        // FMLALLBB/BT/TB/TT, vector and indexed), F8DP4 (4-way FDOT to .S) and F8DP2
        // (2-way FDOT to .H) all execute with both E5M2 and E4M3 selected through FPMR, so
        // every FP8 HWCAP2 bit is truthful.  The FP8 instructions are not persona-gated in
        // decode; the advertisement follows the SVE2 personas (sve2, sme/sme2 and max).
        cap2 |= H2_FPMR | H2_F8CVT | H2_F8FMA | H2_F8DP4 | H2_F8DP2 | H2_F8E4M3 | H2_F8E5M2;
    }
    // FEAT_SVE_AES/AES2 and FEAT_SVE_PMULL128: the vector AESE/AESD rounds, the indexed
    // two- and four-register AES2 forms and PMULL/PMLAL all execute at every VL.  The two
    // HWCAP2 bits are the SVE1 halves (and are the names /proc/cpuinfo already knows);
    // HWCAP_SVE_AES2 (bit 39) is the modern AES2 capability.  A persona without crypto
    // keeps all three clear even when it requests SVE2.
    if persona.sve && persona.crypto {
        cap2 |= H2_SVEAES | H2_SVEPMULL;
    }
    if persona.sve2 && persona.sve2_ext && persona.crypto {
        cap |= SVE_AES2;
    }
    // FEAT_SME2: rox executes the whole SME1 surface and the complete FEAT_SME2 base set at
    // an SVL of up to 512 bits, implements the I16I64/F64F64/I8I32/F16F32/B16F32/F32F32 and
    // I16I32/BI32I32/B16B16/F16F16 optional groups, and gates full A64 in streaming mode
    // through SMCR_EL1/SMCR_EL3.FA64.  SME implies SVE, so the SVE bit is set even if a
    // caller built an inconsistent persona.  HWCAP2_SME2P1 stays clear: rox implements
    // several SME2.1 forms but not the complete surface, so the bit would over-promise.
    if persona.sme {
        cap |= SVE;
        cap2 |= H2_SME
            | H2_SME_I16I64
            | H2_SME_F64F64
            | H2_SME_I8I32
            | H2_SME_F16F32
            | H2_SME_B16F32
            | H2_SME_F32F32
            | H2_SME_FA64
            | H2_SME2
            | H2_SME_I16I32
            | H2_SME_BI32I32
            | H2_SME_B16B16
            | H2_SME_F16F16;
        if persona.sve2 {
            cap2 |= H2_SVE2 | H2_SVE2P1;
        }
        let _ = H2_SME2P1;
    }
    // FEAT_I8MM is reachable through both Advanced SIMD (SMMLA/UMMLA/USMMLA) and SVE, and
    // HWCAP_ASIMD is now visible, so the matrix bit is consistent with the execution surface
    // and follows the persona flag.
    if persona.i8mm {
        cap2 |= H2_I8MM;
    }
    // FEAT_BF16: BFCVT/BFCVTN/BFDOT/BFMMLA and the SVE BFMLALB/T forms all execute with
    // the fixed EBF=0 environment, so HWCAP2_BF16 follows the persona flag.  A persona that
    // also has SVE advertises HWCAP2_SVEBF16 for the SVE half; the baseline (and every
    // persona derived from it without bf16) keeps both clear because FEAT_BF16 is an
    // Armv8.6 optional feature, not because the SVE BF16 group is incomplete.
    if persona.bf16 {
        cap2 |= H2_BF16;
        if persona.sve {
            cap2 |= H2_SVEBF16;
        }
    }
    // FEAT_MOPS executes in T0 (and through one out-of-line helper call in T1).
    if persona.mops {
        cap2 |= H2_MOPS;
    }
    // FEAT_SVE2p2 and FEAT_SVE_B16B16 are complete: every remaining predicated /Z class and
    // every non-widening BFloat16 arithmetic form decodes and executes at every VL.  Both
    // follow the SVE2 personas (sve2, sme/sme2 and max); baseline and sve keep them clear.
    // The /Z forms are not persona-gated in decode, matching the existing SVE policy.
    if persona.sve2 && persona.sve2_ext {
        cap |= SVE2P2;
        cap2 |= H2_SVE_B16B16;
    }
    (cap, cap2)
}

/// Load an ELF image into a fresh address space and build its initial stack.
///
/// The sysroot is discovered automatically and `PT_INTERP` is honoured. A dynamic image with no
/// interpreter is loaded eagerly.
pub fn load_elf(bytes: &[u8], argv: &[String], env: &[String]) -> Result<LoadedImage, UserError> {
    load_elf_config(bytes, argv, env, &LoadConfig::default())
}

/// Load an ELF image with an explicit CPU persona.
pub fn load_elf_with(
    bytes: &[u8],
    argv: &[String],
    env: &[String],
    persona: &Persona,
) -> Result<LoadedImage, UserError> {
    let config = LoadConfig {
        persona: *persona,
        ..LoadConfig::default()
    };
    load_elf_config(bytes, argv, env, &config)
}

/// Load an ELF image with an explicit configuration (sysroot and dynamic-loading mode).
pub fn load_elf_config(
    bytes: &[u8],
    argv: &[String],
    env: &[String],
    config: &LoadConfig,
) -> Result<LoadedImage, UserError> {
    load_elf_into(VmSpace::new(), bytes, argv, env, config)
}

/// Parse `ROX_SVE_VL`, which names an SVE vector length in bits.
///
/// Decimal is the documented form; a `0x` prefix is accepted for convenience. The caller
/// validates the result against the architectural set.
fn parse_sve_vl(text: &str) -> Result<u32, UserError> {
    let text = text.trim();
    let parsed = match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16),
        None => text.parse::<u32>(),
    };
    parsed.map_err(|_| UserError::InvalidSveVl(text.to_string()))
}

/// The SVE vector length an image starts at: the explicit configuration, then `ROX_SVE_VL`,
/// then the architectural default of 256 bits.
fn initial_sve_vl(configured: Option<u32>) -> Result<Option<u32>, UserError> {
    let bits = match configured {
        Some(bits) => bits,
        None => match std::env::var("ROX_SVE_VL") {
            Ok(text) => parse_sve_vl(&text)?,
            Err(std::env::VarError::NotPresent) => return Ok(None),
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(UserError::InvalidSveVl(
                    "ROX_SVE_VL is not valid UTF-8".into(),
                ));
            }
        },
    };
    if !vl_bits_supported(bits) {
        return Err(UserError::InvalidSveVl(bits.to_string()));
    }
    Ok(Some(bits))
}

/// Load an ELF image into a caller-provided address space.
///
/// This is the identity-mapping entry point: pass a [`HostSpace`] to have the image, its stack
/// and every later mapping live at guest virtual addresses in the host process.
pub fn load_elf_into<S: AddressSpace>(
    mut mem: S,
    bytes: &[u8],
    argv: &[String],
    env: &[String],
    config: &LoadConfig,
) -> Result<LoadedImage<S>, UserError> {
    let info = load_elf_in_place(&mut mem, bytes, argv, env, config)?;
    Ok(LoadedImage {
        mem,
        state: info.state,
        entry: info.entry,
        base: info.base,
        phdr: info.phdr,
        phentsize: info.phentsize,
        phnum: info.phnum,
        brk_base: info.brk_base,
        stack_top: info.stack_top,
        sp: info.sp,
        argc: info.argc,
        argv: info.argv,
        envp: info.envp,
        random: info.random,
        auxv: info.auxv,
        interp: info.interp,
        tls_tp: info.tls_tp,
        libraries: info.libraries,
    })
}

/// Load an image into an existing address space and return its layout.
///
/// This is the shared body of [`load_elf_into`]. The T1/T2 `execve` path needs it because an
/// identity-mapped [`rox_mem::HostSpace`] cannot be replaced by a second instance in the same
/// host process: it clears the old guest mappings in place and loads the new image into the same
/// space. Every mapping the loader installs replaces whatever the old image left at that
/// address, and the caller is responsible for unmapping the ranges the new image does not use.
pub fn load_elf_in_place<S: AddressSpace>(
    mem: &mut S,
    bytes: &[u8],
    argv: &[String],
    env: &[String],
    config: &LoadConfig,
) -> Result<LoadedImage<()>, UserError> {
    let sysroot = match &config.sysroot {
        Some(path) => Some(Sysroot::new(path.clone())),
        None => Sysroot::discover(None),
    };
    let sve_vl_bits = initial_sve_vl(config.sve_vl_bits)?;

    let layout = dynlink::load(
        &mut *mem,
        bytes,
        sysroot.as_ref(),
        config.mode,
        DYN_BASE,
        config.main_path.as_deref(),
    )?;

    // Synthetic stack.
    let stack_top = mem.stack_top();
    let stack_base = stack_top - STACK_SIZE;
    mem.map_fixed_kind(stack_base, STACK_SIZE, Perms::RW, VmaKind::Stack)?;

    let (cap, cap2) = hwcap(&config.persona);
    let (sp, argc, argv_addr, envp_addr, random, auxv_addr) = build_stack(
        mem,
        stack_base,
        argv,
        env,
        StackAuxv {
            phdr: layout.phdr,
            phentsize: layout.phentsize,
            phnum: layout.phnum,
            entry: layout.entry,
            base: layout.at_base(),
            hwcap: cap,
            hwcap2: cap2,
        },
    )?;

    mem.set_brk_base(layout.brk_base)?;

    let mut state = CpuState::new();
    // The ID registers describe the persona's feature set to a guest that reads them directly;
    // AT_HWCAP/AT_HWCAP2 are projected from the same persona below.  The SME projection is
    // FEAT_SME2 and installs the EZT0-enabled SMCR reset, so the ID reads agree with
    // HWCAP2_SME2 and ZT0 is usable from the first guest instruction.
    state.set_sme2_persona(config.persona.sme);
    project_id_regs(&mut state, &config.persona);
    if let Some(bits) = sve_vl_bits {
        state
            .set_vl_bits(bits)
            .map_err(|_| UserError::InvalidSveVl(bits.to_string()))?;
    }
    state.pc = layout.start_pc;
    state.sp = sp;
    // Linux enters user space with zeroed registers: argc/argv/envp live on the stack, and
    // glibc's crt startup treats the incoming x0 as the linker-provided finalizer. Passing argc
    // in x0 would make a static-PIE process register a bogus atexit function.
    state.tpidr_el0 = layout.tls_tp.unwrap_or(0);

    let libraries = layout.library_names();
    Ok(LoadedImage {
        mem: (),
        state,
        entry: layout.entry,
        base: layout.base,
        phdr: layout.phdr,
        phentsize: layout.phentsize,
        phnum: layout.phnum,
        brk_base: layout.brk_base,
        stack_top,
        sp,
        argc,
        argv: argv_addr,
        envp: envp_addr,
        random,
        auxv: auxv_addr,
        interp: layout.interp,
        tls_tp: layout.tls_tp,
        libraries,
    })
}

/// Load an ELF image into an identity-mapped [`HostSpace`].
#[cfg(target_os = "linux")]
pub fn load_elf_host(
    bytes: &[u8],
    argv: &[String],
    env: &[String],
) -> Result<LoadedImage<rox_mem::HostSpace>, UserError> {
    load_elf_host_config(bytes, argv, env, &LoadConfig::default())
}

/// Load an ELF image into an identity-mapped [`HostSpace`] with an explicit configuration.
#[cfg(target_os = "linux")]
pub fn load_elf_host_config(
    bytes: &[u8],
    argv: &[String],
    env: &[String],
    config: &LoadConfig,
) -> Result<LoadedImage<rox_mem::HostSpace>, UserError> {
    load_elf_into(rox_mem::HostSpace::new(), bytes, argv, env, config)
}

/// Load an ELF image into an existing identity-mapped address space (the T1/T2 `execve` path).
///
/// The caller must have removed the previous image's guest mappings from `mem` first; this only
/// adds the new image, its stack and the program break. It returns the layout and leaves the
/// address space in place, which is what an identity mapping requires: a second
/// [`rox_mem::HostSpace`] cannot be created in the same host process.
#[cfg(target_os = "linux")]
pub fn load_elf_host_in_place(
    mem: &mut rox_mem::HostSpace,
    bytes: &[u8],
    argv: &[String],
    env: &[String],
    config: &LoadConfig,
) -> Result<LoadedImage<()>, UserError> {
    load_elf_in_place(mem, bytes, argv, env, config)
}

struct StackAuxv {
    phdr: GuestAddr,
    phentsize: u16,
    phnum: u16,
    entry: GuestAddr,
    /// `AT_BASE`: interpreter load address, or zero.
    base: GuestAddr,
    hwcap: u64,
    hwcap2: u64,
}

fn push_string<S: AddressSpace>(
    mem: &mut S,
    cursor: &mut GuestAddr,
    base: GuestAddr,
    bytes: &[u8],
) -> Result<GuestAddr, UserError> {
    let len = bytes.len() as u64;
    let start = cursor
        .checked_sub(len + 1)
        .ok_or(UserError::StackOverflow)?;
    if start < base {
        return Err(UserError::StackOverflow);
    }
    mem.write(start, bytes)?;
    mem.write_u8(start + len, 0)?;
    *cursor = start;
    Ok(start)
}

/// Lay out strings, auxv and the pointer arrays in the stack, returning the initial state.
fn build_stack<S: AddressSpace>(
    mem: &mut S,
    stack_base: GuestAddr,
    argv: &[String],
    env: &[String],
    auxv: StackAuxv,
) -> Result<(GuestAddr, u64, GuestAddr, GuestAddr, GuestAddr, GuestAddr), UserError> {
    let mut cursor = stack_base + STACK_SIZE;

    // Environment and argument strings, highest first.
    let mut env_ptrs = Vec::with_capacity(env.len());
    for value in env {
        env_ptrs.push(push_string(mem, &mut cursor, stack_base, value.as_bytes())?);
    }
    let mut argv_ptrs = Vec::with_capacity(argv.len());
    for value in argv {
        argv_ptrs.push(push_string(mem, &mut cursor, stack_base, value.as_bytes())?);
    }
    let platform = push_string(mem, &mut cursor, stack_base, b"aarch64")?;
    let execfn = match argv_ptrs.first() {
        Some(&ptr) => ptr,
        None => push_string(mem, &mut cursor, stack_base, b"")?,
    };

    // AT_RANDOM: 16 bytes, 16-byte aligned.
    cursor = align_down(cursor, 16);
    let random_addr = cursor.checked_sub(16).ok_or(UserError::StackOverflow)?;
    if random_addr < stack_base {
        return Err(UserError::StackOverflow);
    }
    let mut random = [0u8; 16];
    if crate::host::getrandom_bytes(&mut random, 0).is_err() {
        // Fallback for hosts without getrandom: clock and pid are good enough for AT_RANDOM.
        let ts = crate::host::clock_gettime_host(0).unwrap_or_default();
        let seed = (ts.tv_sec as u64) ^ ((ts.tv_nsec as u64) << 20) ^ (crate::host::pid() as u64);
        let mut x = seed | 1;
        for byte in &mut random {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *byte = x as u8;
        }
    }
    mem.write(random_addr, &random)?;
    cursor = random_addr;

    let uid = crate::host::uid() as u64;
    let euid = crate::host::euid() as u64;
    let gid = crate::host::gid() as u64;
    let egid = crate::host::egid() as u64;

    let entries: [(u64, u64); 19] = [
        (at::PHDR, auxv.phdr),
        (at::PHENT, auxv.phentsize as u64),
        (at::PHNUM, auxv.phnum as u64),
        (at::PAGESZ, PAGE_SIZE),
        (at::BASE, auxv.base),
        (at::FLAGS, 0),
        (at::ENTRY, auxv.entry),
        (at::UID, uid),
        (at::EUID, euid),
        (at::GID, gid),
        (at::EGID, egid),
        (at::SECURE, 0),
        (at::RANDOM, random_addr),
        (at::HWCAP, auxv.hwcap),
        (at::HWCAP2, auxv.hwcap2),
        (at::CLKTCK, 100),
        (at::PLATFORM, platform),
        (at::EXECFN, execfn),
        (at::MINSIGSTKSZ, 5120),
    ];
    // The auxiliary vector must start immediately after the envp NULL terminator: glibc finds
    // it by skipping argv and envp pointers until a null pointer. Pick the auxv address first,
    // shifted down in 8-byte steps if needed, so that the pointer array below it can start at a
    // 16-byte aligned stack pointer with no gap.
    let argc = argv.len() as u64;
    // argc word, argv pointers plus terminator, envp pointers plus terminator.
    let ptr_bytes = 8 + 8 * (argc + 1) + 8 * (env_ptrs.len() as u64 + 1);
    let auxv_len = ((entries.len() + 1) * 16) as u64;
    let mut auxv_addr = align_down(
        cursor
            .checked_sub(auxv_len)
            .ok_or(UserError::StackOverflow)?,
        8,
    );
    while (auxv_addr % 16) != (ptr_bytes % 16) {
        auxv_addr = auxv_addr.checked_sub(8).ok_or(UserError::StackOverflow)?;
    }
    if auxv_addr < stack_base {
        return Err(UserError::StackOverflow);
    }
    for (i, &(tag, value)) in entries.iter().enumerate() {
        let at = auxv_addr + (i as u64) * 16;
        mem.write_u64(at, tag)?;
        mem.write_u64(at + 8, value)?;
    }
    mem.write_u64(auxv_addr + entries.len() as u64 * 16, at::NULL)?;
    mem.write_u64(auxv_addr + entries.len() as u64 * 16 + 8, 0)?;

    let sp = auxv_addr
        .checked_sub(ptr_bytes)
        .ok_or(UserError::StackOverflow)?;
    if sp < stack_base {
        return Err(UserError::StackOverflow);
    }

    let argv_addr = sp + 8;
    let envp_addr = argv_addr + 8 * (argc + 1);
    mem.write_u64(sp, argc)?;
    for (i, &ptr) in argv_ptrs.iter().enumerate() {
        mem.write_u64(argv_addr + (i as u64) * 8, ptr)?;
    }
    mem.write_u64(argv_addr + argc * 8, 0)?;
    for (i, &ptr) in env_ptrs.iter().enumerate() {
        mem.write_u64(envp_addr + (i as u64) * 8, ptr)?;
    }
    mem.write_u64(envp_addr + env_ptrs.len() as u64 * 8, 0)?;

    Ok((sp, argc, argv_addr, envp_addr, random_addr, auxv_addr))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::elf::{DT_NULL, DT_RELA, DT_RELAENT, DT_RELASZ, PF_R, PF_W, PF_X, PT_DYNAMIC};
    use crate::test_support::{Seg, bss_only_exec, bss_only_pie, executable, pie};
    use rox_a64::{Op, SveFp8UpKind, decode};
    use rox_mem::{Memory, VmSpace};

    fn code() -> Seg {
        Seg::load(PF_R | PF_X, 0x40_0000, &[0x1f, 0x20, 0x03, 0xd5], 0x1000)
    }

    fn read_cstr(mem: &VmSpace, addr: GuestAddr) -> Vec<u8> {
        let mut out = Vec::new();
        let mut at = addr;
        loop {
            let byte = mem.read_u8(at).unwrap();
            if byte == 0 {
                return out;
            }
            out.push(byte);
            at += 1;
        }
    }

    #[test]
    fn loads_exec_image_and_sets_entry() {
        let image = load_elf(&executable(0x40_0000, &[code()]), &[], &[]).unwrap();
        assert_eq!(image.entry, 0x40_0000);
        assert_eq!(image.base, 0);
        assert_eq!(image.phdr, 0x40_0040);
        assert_eq!(image.phentsize, 56);
        assert_eq!(image.phnum, 2);
        assert_eq!(image.state.pc, 0x40_0000);
        assert_eq!(image.mem.fetch(0x40_0000).unwrap(), 0xd503_201f);
        assert_eq!(image.brk_base, 0x40_1000);
        assert_eq!(image.brk_base % PAGE_SIZE, 0);
        assert!(!image.mem.vmas().is_empty());
    }

    #[test]
    fn zeroes_bss_and_keeps_file_bytes() {
        let seg = Seg::load(PF_R | PF_W, 0x41_0000, &[0xaa, 0xbb, 0xcc, 0xdd], 16);
        let image = load_elf(&executable(0x41_0000, &[seg]), &[], &[]).unwrap();
        let mut buf = [0xffu8; 16];
        image.mem.read(0x41_0000, &mut buf).unwrap();
        assert_eq!(&buf[..4], &[0xaa, 0xbb, 0xcc, 0xdd]);
        assert_eq!(&buf[4..], &[0u8; 12]);
    }

    #[test]
    fn applies_segment_permissions() {
        let rx = Seg::load(PF_R | PF_X, 0x42_0000, &[0x1f, 0x20, 0x03, 0xd5], 0x1000);
        let mut image = load_elf(&executable(0x42_0000, &[rx]), &[], &[]).unwrap();
        assert_eq!(
            image.mem.write_u8(0x42_0000, 0).unwrap_err().kind,
            rox_mem::MemErrorKind::Permission
        );
        assert_eq!(image.mem.fetch(0x42_0000).unwrap(), 0xd503_201f);

        let rw = Seg::load(PF_R | PF_W, 0x43_0000, &[0u8; 8], 0x1000);
        let mut image = load_elf(&executable(0x43_0000, &[rw]), &[], &[]).unwrap();
        image.mem.write_u8(0x43_0000, 5).unwrap();
        assert_eq!(
            image.mem.fetch(0x43_0000).unwrap_err().kind,
            rox_mem::MemErrorKind::Permission
        );
    }

    #[test]
    fn loads_static_pie_at_a_low_base() {
        let seg = Seg::load(PF_R | PF_X, 0, &[0x1f, 0x20, 0x03, 0xd5], 0x1000);
        let image = load_elf(&pie(0, &[seg]), &[], &[]).unwrap();
        assert_eq!(image.base, DYN_BASE);
        assert!(image.base < 1 << 30);
        assert_eq!(image.entry, DYN_BASE);
        assert_eq!(image.state.pc, DYN_BASE);
        assert_eq!(image.phdr, DYN_BASE + 64);
        assert_eq!(image.mem.fetch(DYN_BASE).unwrap(), 0xd503_201f);
    }

    #[test]
    fn applies_relative_relocations_for_static_pie() {
        // The image and its dynamic tables must all live in the PT_LOAD mapping, because the
        // loader reads the dynamic section from guest memory after mapping.
        let mut data = vec![0u8; 0x1000];
        // RELA record at vaddr 0x300: R_AARCH64_RELATIVE at vaddr 0x400, addend 0x123.
        data[0x300..0x308].copy_from_slice(&0x400u64.to_le_bytes());
        data[0x308..0x310].copy_from_slice(&1027u64.to_le_bytes());
        data[0x310..0x318].copy_from_slice(&0x123i64.to_le_bytes());
        // Dynamic table at vaddr 0x500.
        let mut dynamic = vec![0u8; 4 * 16];
        dynamic[0..8].copy_from_slice(&DT_RELA.to_le_bytes());
        dynamic[8..16].copy_from_slice(&0x300u64.to_le_bytes());
        dynamic[16..24].copy_from_slice(&DT_RELASZ.to_le_bytes());
        dynamic[24..32].copy_from_slice(&24u64.to_le_bytes());
        dynamic[32..40].copy_from_slice(&DT_RELAENT.to_le_bytes());
        dynamic[40..48].copy_from_slice(&24u64.to_le_bytes());
        dynamic[48..56].copy_from_slice(&DT_NULL.to_le_bytes());
        dynamic[56..64].copy_from_slice(&0u64.to_le_bytes());
        data[0x500..0x500 + dynamic.len()].copy_from_slice(&dynamic);

        let seg = Seg::load(PF_R | PF_W | PF_X, 0, &data, data.len() as u64);
        let dynseg = Seg {
            p_type: PT_DYNAMIC,
            flags: PF_R,
            vaddr: 0x500,
            data: dynamic,
            memsz: 64,
        };
        let image = load_elf(&pie(0, &[seg, dynseg]), &[], &[]).unwrap();
        assert_eq!(
            image.mem.read_u64(DYN_BASE + 0x400).unwrap(),
            DYN_BASE + 0x123
        );
    }

    #[test]
    fn maps_a_bss_only_segment_whose_offset_is_past_eof() {
        for (bytes, base, entry, bss_vaddr) in [
            (bss_only_exec(), 0, 0x40_0000, 0x41_0000),
            (bss_only_pie(), DYN_BASE, DYN_BASE, 0x1_0000),
        ] {
            let elf = crate::elf::ElfFile::parse(&bytes).unwrap();
            let bss = elf
                .phdrs
                .iter()
                .find(|ph| ph.p_type == crate::elf::PT_LOAD && ph.p_filesz == 0)
                .copied()
                .expect("fixture has a pure-BSS PT_LOAD");
            assert_eq!(bss.p_memsz, 0x2000);
            assert!(
                bss.p_offset > bytes.len() as u64,
                "fixture must place the BSS segment past EOF"
            );

            let mut image = load_elf(&bytes, &[String::from("bss")], &[]).unwrap();
            assert_eq!(image.base, base);
            assert_eq!(image.entry, entry);
            let start = base + bss_vaddr;
            let mut bytes_in_bss = [0xffu8; 0x40];
            image.mem.read(start, &mut bytes_in_bss).unwrap();
            assert!(
                bytes_in_bss.iter().all(|&byte| byte == 0),
                "the BSS-only page must be zero filled"
            );
            // RW, not executable: the segment keeps its own permissions even though its file
            // range is empty.
            assert_eq!(
                image.mem.fetch(start).unwrap_err().kind,
                rox_mem::MemErrorKind::Permission
            );
            image.mem.write_u32(start + 0x1ffc, 0xdead_beef).unwrap();
            assert_eq!(image.mem.read_u32(start + 0x1ffc).unwrap(), 0xdead_beef);
            let bss_end = start + bss.p_memsz;
            assert_eq!(
                image.brk_base,
                rox_mem::align_up(bss_end, PAGE_SIZE).unwrap()
            );
        }
    }

    #[test]
    fn builds_stack_and_auxv() {
        let argv = vec!["prog".to_string(), "-x".to_string()];
        let env = vec!["A=1".to_string(), "B=2".to_string()];
        let image = load_elf(&executable(0x40_0000, &[code()]), &argv, &env).unwrap();
        assert_eq!(image.state.sp % 16, 0);
        assert!(image.state.sp < image.stack_top);
        assert!(image.state.sp >= image.stack_top - STACK_SIZE);
        assert_eq!(image.state.x[0], 0, "x0 is rtld_fini on entry");
        assert_eq!(image.state.x[1], 0);
        assert_eq!(image.argc, 2);
        assert_eq!(image.argv, image.state.sp + 8);

        let sp = image.state.sp;
        assert_eq!(image.mem.read_u64(sp).unwrap(), 2);
        let argv0 = image.mem.read_u64(sp + 8).unwrap();
        let argv1 = image.mem.read_u64(sp + 16).unwrap();
        assert_eq!(image.mem.read_u64(sp + 24).unwrap(), 0);
        assert_eq!(read_cstr(&image.mem, argv0), b"prog");
        assert_eq!(read_cstr(&image.mem, argv1), b"-x");

        let envp = sp + 32;
        assert_eq!(image.state.x[2], 0);
        assert_eq!(
            image.mem.read_u64(envp).unwrap(),
            image.mem.read_u64(sp + 32).unwrap()
        );
        let e0 = image.mem.read_u64(envp).unwrap();
        let e1 = image.mem.read_u64(envp + 8).unwrap();
        assert_eq!(image.mem.read_u64(envp + 16).unwrap(), 0);
        assert_eq!(read_cstr(&image.mem, e0), b"A=1");
        assert_eq!(read_cstr(&image.mem, e1), b"B=2");

        // Auxiliary vector starts right after the envp NULL and ends with AT_NULL.
        let mut at = image.auxv;
        assert!(at >= envp + 24);
        let mut aux = BTreeMap::new();
        loop {
            let tag = image.mem.read_u64(at).unwrap();
            let value = image.mem.read_u64(at + 8).unwrap();
            if tag == at::NULL {
                break;
            }
            aux.insert(tag, value);
            at += 16;
            assert!(at < image.stack_top + 16);
        }
        assert_eq!(aux.get(&at::PAGESZ), Some(&4096));
        assert_eq!(aux.get(&at::PHENT), Some(&56));
        assert_eq!(aux.get(&at::PHNUM), Some(&2));
        assert_eq!(aux.get(&at::PHDR), Some(&0x40_0040));
        assert_eq!(aux.get(&at::ENTRY), Some(&0x40_0000));
        assert_eq!(aux.get(&at::SECURE), Some(&0));
        assert_eq!(aux.get(&at::CLKTCK), Some(&100));
        assert_ne!(aux.get(&at::HWCAP).copied().unwrap_or(0) & 0b11, 0);
        assert_eq!(aux.get(&at::UID), Some(&(crate::host::uid() as u64)));
        assert_eq!(aux.get(&at::EUID), Some(&(crate::host::euid() as u64)));
        assert_eq!(aux.get(&at::GID), Some(&(crate::host::gid() as u64)));
        assert_eq!(aux.get(&at::EGID), Some(&(crate::host::egid() as u64)));

        let random = aux.get(&at::RANDOM).copied().unwrap();
        assert_eq!(random % 16, 0);
        assert!(random >= image.stack_top - STACK_SIZE);
        assert!(random + 16 <= image.stack_top);
        let mut bytes = [0u8; 16];
        image.mem.read(random, &mut bytes).unwrap();

        let platform = aux.get(&at::PLATFORM).copied().unwrap();
        assert_eq!(read_cstr(&image.mem, platform), b"aarch64");
        let execfn = aux.get(&at::EXECFN).copied().unwrap();
        assert_eq!(read_cstr(&image.mem, execfn), b"prog");

        // The pointer array region must be fully mapped.
        assert!(image.mem.find_vma(sp).is_some());
    }

    #[test]
    fn auxv_starts_right_after_envp() {
        let seg = Seg::load(PF_R | PF_X, 0x40_0000, &[0x1f, 0x20, 0x03, 0xd5], 0x1000);
        for env_count in 0..6 {
            for arg_count in 1..4 {
                let argv: Vec<String> = (0..arg_count).map(|i| format!("arg{i}")).collect();
                let env: Vec<String> = (0..env_count).map(|i| format!("K{i}=V{i}")).collect();
                let image = load_elf(
                    &executable(0x40_0000, std::slice::from_ref(&seg)),
                    &argv,
                    &env,
                )
                .unwrap();
                assert_eq!(image.state.sp % 16, 0);
                let expected =
                    image.sp + 8 + 8 * (arg_count as u64 + 1) + 8 * (env_count as u64 + 1);
                assert_eq!(image.auxv, expected, "argc={arg_count} envc={env_count}");
                // The first word after the envp NULL must be the first auxv tag.
                assert_eq!(image.mem.read_u64(image.auxv).unwrap(), at::PHDR);
            }
        }
    }

    #[test]
    fn id_registers_and_hwcaps_agree_for_every_persona() {
        // The kernel derives HWCAPs from the ID registers (arm64_elf_hwcaps); every pair that
        // rox projects must agree, so MRS-based and getauxval-based detection match.
        let field = |reg: u64, shift: u32| (reg >> shift) & 0xf;
        for name in PERSONA_NAMES {
            let persona = persona_named(name).unwrap();
            let (cap, cap2) = hwcap(&persona);
            let id = persona.id_regs();
            let checks: [(&str, bool, bool); 22] = [
                ("sha3", cap & (1 << 17) != 0, field(id.isar0, 32) >= 1),
                ("sha512", cap & (1 << 21) != 0, field(id.isar0, 12) >= 2),
                ("sm3", cap & (1 << 18) != 0, field(id.isar0, 36) >= 1),
                ("sm4", cap & (1 << 19) != 0, field(id.isar0, 40) >= 1),
                ("asimddp", cap & (1 << 20) != 0, field(id.isar0, 44) >= 1),
                ("flagm", cap & (1 << 27) != 0, field(id.isar0, 52) >= 1),
                ("flagm2", cap2 & (1 << 7) != 0, field(id.isar0, 52) >= 2),
                ("rng", cap2 & (1 << 16) != 0, field(id.isar0, 60) >= 1),
                ("dcpop", cap & (1 << 16) != 0, field(id.isar1, 0) >= 1),
                ("dcpodp", cap2 & 1 != 0, field(id.isar1, 0) >= 2),
                ("paca", cap & (1 << 30) != 0, field(id.isar1, 8) >= 1),
                ("pacg", cap & (1 << 31) != 0, field(id.isar1, 28) >= 1),
                ("jscvt", cap & (1 << 13) != 0, field(id.isar1, 12) >= 1),
                ("lrcpc", cap & (1 << 15) != 0, field(id.isar1, 20) >= 1),
                ("ilrcpc", cap & (1 << 26) != 0, field(id.isar1, 20) >= 2),
                ("lrcpc3", cap2 & (1 << 46) != 0, field(id.isar1, 20) >= 3),
                ("sb", cap & (1 << 29) != 0, field(id.isar1, 36) >= 1),
                ("mops", cap2 & (1 << 43) != 0, field(id.isar2, 16) >= 1),
                ("hbc", cap2 & (1 << 44) != 0, field(id.isar2, 20) >= 1),
                ("cssc", cap2 & (1 << 34) != 0, field(id.isar2, 52) >= 1),
                ("dit", cap & (1 << 24) != 0, field(id.pfr0, 48) >= 1),
                ("bti", cap2 & (1 << 17) != 0, field(id.pfr1, 0) >= 1),
            ];
            for (feature, from_hwcap, from_id) in checks {
                assert_eq!(from_hwcap, from_id, "{name}: {feature}");
            }
        }
    }

    #[test]
    fn hwcap_reflects_persona() {
        let baseline = hwcap(&Persona::baseline()).0;
        assert_ne!(baseline & (1 << 8), 0); // ATOMICS (LSE)
        assert_eq!(baseline & (1 << 22), 0); // SVE off by default
        // The mandatory Advanced SIMD surface executes, so the baseline persona advertises
        // HWCAP_ASIMD and, with it, the I8MM matrix bit (docs/ADVSIMD.md).
        assert_ne!(baseline & (1 << 1), 0, "HWCAP_ASIMD");
        assert_ne!(
            hwcap(&Persona::baseline()).1 & (1 << 13),
            0,
            "HWCAP2_I8MM follows HWCAP_ASIMD"
        );
        // SQRDMLAH/SQRDMLSH execute, so HWCAP_ASIMDRDM follows the baseline rdm flag.
        assert_ne!(baseline & (1 << 12), 0, "HWCAP_ASIMDRDM");
        // The baseline persona keeps FEAT_BF16 off, so HWCAP2_BF16 stays clear even though
        // every BF16 form now executes for the personas that do enable it.
        assert_eq!(
            hwcap(&Persona::baseline()).1 & (1 << 14),
            0,
            "baseline leaves HWCAP2_BF16 clear"
        );
        let max = hwcap(&Persona::MAX);
        assert_ne!(max.0 & (1 << 22), 0);
        assert_ne!(max.1 & (1 << 1), 0); // SVE2 in HWCAP2
        assert_ne!(max.1 & (1 << 14), 0, "MAX advertises HWCAP2_BF16");
        assert_ne!(max.0 & (1 << 12), 0, "MAX advertises HWCAP_ASIMDRDM");
    }

    /// The FEAT_FP8 group, HWCAP_SVE2P2 (AT_HWCAP bit 41) and HWCAP2_SVE_B16B16 (bit 45)
    /// follow the SVE2 persona; baseline and sve keep them clear.  HWCAP2 bit 41 must stay
    /// clear even on SVE2 (it is HWCAP2_SME_B16B16, not SVE2P2).
    #[test]
    fn fp8_and_2023_dpisa_bits_are_advertised_only_for_sve2_personas() {
        const FP8: u64 =
            (1 << 48) | (1 << 51) | (1 << 52) | (1 << 53) | (1 << 54) | (1 << 55) | (1 << 56);
        for persona in [sve_persona(), sme_persona(), Persona::MAX] {
            let (cap, cap2) = hwcap(&persona);
            assert_eq!(cap2 & FP8, FP8, "every FEAT_FP8/FPMR bit");
            assert_ne!(cap & (1 << 41), 0, "HWCAP_SVE2P2");
            assert_ne!(cap2 & (1 << 45), 0, "HWCAP2_SVE_B16B16");
        }
        assert_eq!(
            hwcap(&sve_persona()).1 & (1 << 41),
            0,
            "HWCAP2 bit 41 is SME_B16B16, not SVE2P2"
        );
        for persona in [Persona::baseline(), sve1_persona()] {
            let (cap, cap2) = hwcap(&persona);
            assert_eq!(cap & (1 << 41), 0, "HWCAP_SVE2P2 on a non-SVE2 persona");
            assert_eq!(cap2 & FP8, 0, "no FEAT_FP8 without SVE2");
            assert_eq!(cap2 & (1 << 45), 0, "HWCAP2_SVE_B16B16 without SVE2");
        }
    }

    /// Audit every newly advertised FP8 bit against a representative encoding: the bit is
    /// only allowed to be set because these words decode to the matching instruction, not
    /// to an `Op::Unallocated` hole.  E4M3/E5M2 execution is pinned by the linux-user
    /// `sve_fp8_hwcap` integration test and the 108-word audit in `docs/SVE.md`.
    #[test]
    fn advertised_fp8_bits_have_decodable_representatives() {
        let cases: [(u32, &str); 6] = [
            (0x6508_3020, "f1cvt (F8CVT)"),
            (0x650A_3040, "fcvtn (F8CVT)"),
            (0x64A2_8820, "fmlalb (F8FMA)"),
            (0x6422_8820, "fmlallbb (F8FMA)"),
            (0x6462_8420, "fdot .S 4-way (F8DP4)"),
            (0x6422_8420, "fdot .H 2-way (F8DP2)"),
        ];
        for (word, what) in cases {
            let inst = decode(word, 0x1000, &Persona::MAX);
            assert!(
                !matches!(inst.op, Op::Unallocated),
                "{what} word {word:#010x} must decode"
            );
        }
        assert!(matches!(
            decode(0x6508_3020, 0x1000, &Persona::MAX).op,
            Op::SveFp8Up {
                kind: SveFp8UpKind::F1,
                ..
            }
        ));
        assert!(matches!(
            decode(0x6462_8420, 0x1000, &Persona::MAX).op,
            Op::SveFp8DotF32 { .. }
        ));
        assert!(matches!(
            decode(0x6422_8420, 0x1000, &Persona::MAX).op,
            Op::SveFp8Dot { .. }
        ));
    }

    /// Audit the two 2023-DPISA bits against representatives of every group they promise:
    /// the six /Z extends, FSQRT/BFCVT, all FCVTZS/FCVTZU width pairs, the top conversions
    /// and the complete non-widening BFloat16 group.
    #[test]
    fn advertised_sve2p2_and_b16b16_bits_have_decodable_representatives() {
        let cases: [(u32, &str); 26] = [
            (0x0440_a8c5, "sxtb /z"),
            (0x0441_a8c5, "uxtb /z"),
            (0x0482_a8c5, "sxth /z"),
            (0x0483_a8c5, "uxth /z"),
            (0x04c4_a8c5, "sxtw /z"),
            (0x04c5_a8c5, "uxtw /z"),
            (0x645b_a020, "fsqrt /z"),
            (0x649a_c020, "bfcvt /z"),
            (0x645e_c020, "fcvtzs h<-h /z"),
            (0x645e_e020, "fcvtzu h<-h /z"),
            (0x645f_8020, "fcvtzs h<-s /z"),
            (0x645f_c020, "fcvtzs h<-d /z"),
            (0x649f_8020, "fcvtzs s<-s /z"),
            (0x64df_a020, "fcvtzu s<-d /z"),
            (0x64df_8020, "fcvtzs s<-d /z"),
            (0x64df_c020, "fcvtzs d<-d /z"),
            (0x6480_a020, "fcvtnt /z"),
            (0x6481_a020, "fcvtlt /z"),
            (0x6482_a020, "bfcvtnt /z"),
            (0x64c2_a020, "fcvtnt d->s /z"),
            (0x64c3_a020, "fcvtlt s->d /z"),
            (0x6500_8020, "bfadd"),
            (0x6501_8020, "bfsub"),
            (0x6502_8020, "bfmul"),
            (0x6522_0020, "bfmla"),
            (0x6522_2020, "bfmls"),
        ];
        for (word, what) in cases {
            assert!(
                !matches!(decode(word, 0x1000, &Persona::MAX).op, Op::Unallocated),
                "{what} ({word:#010x}) must decode"
            );
        }
        for word in [0x6506_8020, 0x6507_8020, 0x6504_8020, 0x6505_8020] {
            assert!(!matches!(
                decode(word, 0x1000, &Persona::MAX).op,
                Op::Unallocated
            ));
        }
    }

    #[test]
    fn hwcap_advertises_rdm_and_bf16_only_with_their_persona_flags() {
        let mut persona = Persona::baseline();
        assert!(persona.rdm, "the baseline persona carries FEAT_RDM");
        assert_ne!(hwcap(&persona).0 & (1 << 12), 0, "HWCAP_ASIMDRDM");
        persona.rdm = false;
        assert_eq!(
            hwcap(&persona).0 & (1 << 12),
            0,
            "HWCAP_ASIMDRDM must follow the rdm flag"
        );
        persona.rdm = true;
        assert_eq!(
            hwcap(&persona).1 & (1 << 14),
            0,
            "HWCAP2_BF16 must follow the bf16 flag"
        );
        persona.bf16 = true;
        assert_ne!(
            hwcap(&persona).1 & (1 << 14),
            0,
            "HWCAP2_BF16 follows the bf16 flag now that BFDOT/BFMMLA are exact"
        );
        assert_eq!(
            hwcap(&persona).1 & (1 << 12),
            0,
            "HWCAP2_SVEBF16 needs SVE as well as bf16"
        );
        persona.sve = true;
        persona.sve2 = true;
        assert_ne!(
            hwcap(&persona).1 & (1 << 12),
            0,
            "HWCAP2_SVEBF16 follows a complete SVE BF16 surface"
        );
    }

    #[test]
    fn sve_aes2_bits_follow_sve2_and_crypto() {
        let (cap, cap2) = hwcap(&sve1_persona());
        assert_eq!(
            cap & (1 << 39),
            0,
            "FEAT_SVE_AES2 needs SVE2, so the SVE1 persona keeps it clear"
        );
        assert_ne!(cap2 & (1 << 2), 0, "FEAT_SVE_AES is an SVE1 crypto group");
        assert_ne!(cap2 & (1 << 3), 0, "FEAT_SVE_PMULL128 is an SVE1 group");

        let mut persona = sve_persona();
        persona.crypto = false;
        let (cap, cap2) = hwcap(&persona);
        assert_eq!(cap & (1 << 39), 0, "AES2 without crypto");
        assert_eq!(cap2 & ((1 << 2) | (1 << 3)), 0, "SVE crypto without crypto");

        for persona in [Persona::MAX, sme_persona()] {
            let (cap, cap2) = hwcap(&persona);
            assert_ne!(cap & (1 << 39), 0, "HWCAP_SVE_AES2");
            assert_ne!(cap2 & (1 << 2), 0, "HWCAP2_SVEAES");
            assert_ne!(cap2 & (1 << 3), 0, "HWCAP2_SVEPMULL");
        }
    }

    #[test]
    fn hwcap_advertises_pmull_only_with_crypto() {
        // PMULL/PMULL2 are implemented in T0 for both the 1D and 8H forms, so the crypto
        // persona advertises HWCAP_PMULL (bit 4) alongside AES/SHA1/SHA2.
        let crypto = hwcap(&Persona::baseline()).0;
        for (name, bit) in [("AES", 3), ("PMULL", 4), ("SHA1", 5), ("SHA2", 6)] {
            assert_ne!(crypto & (1 << bit), 0, "HWCAP_{name}");
        }

        let mut persona = Persona::baseline();
        persona.crypto = false;
        let without = hwcap(&persona).0;
        for bit in [3, 4, 5, 6] {
            assert_eq!(without & (1 << bit), 0, "bit {bit} without crypto");
        }
    }

    #[test]
    fn auxv_carries_hwcap_pmull_with_the_crypto_persona() {
        let image = load_elf(&executable(0x40_0000, &[code()]), &[], &[]).unwrap();
        let mut at = image.auxv;
        let mut cap = 0;
        loop {
            let tag = image.mem.read_u64(at).unwrap();
            let value = image.mem.read_u64(at + 8).unwrap();
            if tag == at::NULL {
                break;
            }
            if tag == at::HWCAP {
                cap = value;
            }
            at += 16;
        }
        assert_ne!(cap & (1 << 4), 0, "AT_HWCAP must carry HWCAP_PMULL");

        let mut persona = Persona::baseline();
        persona.crypto = false;
        let image = load_elf_with(&executable(0x40_0000, &[code()]), &[], &[], &persona).unwrap();
        let mut at = image.auxv;
        let mut cap = 0;
        loop {
            let tag = image.mem.read_u64(at).unwrap();
            let value = image.mem.read_u64(at + 8).unwrap();
            if tag == at::NULL {
                break;
            }
            if tag == at::HWCAP {
                cap = value;
            }
            at += 16;
        }
        assert_eq!(
            cap & (1 << 4),
            0,
            "AT_HWCAP must not claim PMULL without crypto"
        );
    }

    #[test]
    fn sve_persona_advertises_the_implemented_sve2_foundation() {
        let persona = sve_persona();
        assert!(persona.sve, "sve_persona must enable SVE");
        assert!(
            persona.sve2,
            "the 277-form FEAT_SVE2 audit decodes cleanly (docs/SVE.md section 6)"
        );
        assert!(
            !persona.bf16,
            "the SVE persona keeps the baseline feature set, which excludes FEAT_BF16"
        );
        assert!(!persona.sme, "SME is not implemented and must stay off");
        let (cap, cap2) = hwcap(&persona);
        assert_ne!(cap & (1 << 22), 0, "HWCAP_SVE");
        assert_ne!(cap2 & (1 << 1), 0, "HWCAP2_SVE2");
        assert_ne!(cap2 & (1 << 36), 0, "HWCAP2_SVE2P1");
        assert_ne!(
            cap2 & (1 << 13),
            0,
            "HWCAP2_I8MM follows the implemented SVE SMMLA family"
        );
        assert_ne!(cap & (1 << 39), 0, "HWCAP_SVE_AES2");
        assert_ne!(cap2 & (1 << 2), 0, "HWCAP2_SVEAES");
        assert_ne!(cap2 & (1 << 3), 0, "HWCAP2_SVEPMULL");
        // FEAT_BF16 is an Armv8.6 optional feature that this persona's baseline feature set
        // excludes; the SVE BF16 group itself is complete, which the MAX persona advertises.
        assert_eq!(cap2 & (1 << 14), 0, "HWCAP2_BF16 follows the bf16 flag");
        assert_ne!(
            hwcap(&Persona::MAX).1 & (1 << 12),
            0,
            "MAX advertises HWCAP2_SVEBF16"
        );
        assert_eq!(hwcap(&Persona::baseline()).0 & (1 << 22), 0);
        assert_eq!(
            hwcap(&Persona::baseline()).0 & (1 << 39),
            0,
            "the baseline persona does not advertise SVE"
        );
    }

    #[test]
    fn sme_persona_projects_hwcap2_and_the_id_registers() {
        use rox_state::{
            ID_AA64PFR1_SME, ID_AA64PFR1_SME2_IMPLEMENTED, ID_AA64SMFR0_SME2_IMPLEMENTED,
            ID_AA64SMFR0_SMEVER, ID_AA64SMFR0_SMEVER_SME2, SMCR_EZT0,
        };

        let persona = sme_persona();
        assert!(persona.sme && persona.sve && persona.sve2);
        let (cap, cap2) = hwcap(&persona);
        assert_ne!(cap & (1 << 22), 0, "SME implies HWCAP_SVE");
        for (bit, name) in [
            (23, "HWCAP2_SME"),
            (24, "HWCAP2_SME_I16I64"),
            (25, "HWCAP2_SME_F64F64"),
            (26, "HWCAP2_SME_I8I32"),
            (27, "HWCAP2_SME_F16F32"),
            (28, "HWCAP2_SME_B16F32"),
            (29, "HWCAP2_SME_F32F32"),
            (30, "HWCAP2_SME_FA64"),
            (37, "HWCAP2_SME2"),
            (39, "HWCAP2_SME_I16I32"),
            (40, "HWCAP2_SME_BI32I32"),
            (41, "HWCAP2_SME_B16B16"),
            (42, "HWCAP2_SME_F16F16"),
        ] {
            assert_ne!(cap2 & (1 << bit), 0, "{name}");
            assert_ne!(
                hwcap(&Persona::MAX).1 & (1u64 << bit),
                0,
                "{name} must also follow Persona::MAX"
            );
        }
        // SME2p1 is not complete, so it must stay clear even though several SME2.1 forms
        // execute.
        assert_eq!(cap2 & (1 << 38), 0, "HWCAP2_SME2P1 is not advertised");

        // Every non-SME persona keeps the whole SME group clear.
        for persona in [Persona::baseline(), sve1_persona(), sve_persona()] {
            let (_, cap2) = hwcap(&persona);
            assert_eq!(cap2 & (1 << 23), 0, "HWCAP2_SME without the SME persona");
            assert_eq!(cap2 & (1 << 37), 0, "HWCAP2_SME2 without the SME persona");
        }

        let image =
            load_elf_with(&executable(0x40_0000, &[code()]), &[], &[], &sme_persona()).unwrap();
        let mut at = image.auxv;
        let mut cap2 = 0;
        loop {
            let tag = image.mem.read_u64(at).unwrap();
            let value = image.mem.read_u64(at + 8).unwrap();
            if tag == at::NULL {
                break;
            }
            if tag == at::HWCAP2 {
                cap2 = value;
            }
            at += 16;
        }
        assert_ne!(cap2 & (1 << 23), 0, "AT_HWCAP2 must carry HWCAP2_SME");
        assert_ne!(cap2 & (1 << 30), 0, "AT_HWCAP2 must carry HWCAP2_SME_FA64");
        assert_ne!(cap2 & (1 << 37), 0, "AT_HWCAP2 must carry HWCAP2_SME2");

        assert!(image.state.sme_supported());
        assert_eq!(
            image.state.id_aa64smfr0_el1, ID_AA64SMFR0_SME2_IMPLEMENTED,
            "ID_AA64SMFR0 describes exactly the advertised SME2 groups"
        );
        assert_eq!(
            image.state.id_aa64smfr0_el1 & ID_AA64SMFR0_SMEVER,
            ID_AA64SMFR0_SMEVER_SME2,
            "SMEver = 1 (SME2) matches HWCAP2_SME2"
        );
        assert_eq!(
            image.state.id_aa64pfr1_el1 & ID_AA64PFR1_SME,
            ID_AA64PFR1_SME2_IMPLEMENTED,
            "ID_AA64PFR1.SME reports FEAT_SME2"
        );
        assert_eq!(image.state.svl_bits(), 512);
        assert!(image.state.fa64_enabled());
        // The loader projects the SME2 reset: EZT0 is enabled in both SMCRs, so ZT0 and the
        // lookup-table instructions are usable from the first instruction.
        assert_eq!(
            image.state.smcr_el1() & u64::from(SMCR_EZT0),
            u64::from(SMCR_EZT0),
            "SMCR_EL1.EZT0 is set by the SME2 persona reset"
        );
        assert_eq!(
            image.state.smcr_el3() & u64::from(SMCR_EZT0),
            u64::from(SMCR_EZT0)
        );
        assert!(image.state.ezt0_enabled());
    }

    #[test]
    fn sme2_is_an_alias_for_the_sme_projection() {
        assert_eq!(persona_named("sme2"), Some(sme_persona()));
        assert!(PERSONA_NAMES.contains(&"sme2"));
        assert_eq!(
            hwcap(&persona_named("sme2").unwrap()),
            hwcap(&sme_persona())
        );
    }

    #[test]
    fn sve_auxv_is_visible_to_getauxval_style_readers() {
        let image =
            load_elf_with(&executable(0x40_0000, &[code()]), &[], &[], &sve_persona()).unwrap();
        let mut at = image.auxv;
        let mut cap = 0;
        let mut cap2 = 0;
        loop {
            let tag = image.mem.read_u64(at).unwrap();
            let value = image.mem.read_u64(at + 8).unwrap();
            if tag == at::NULL {
                break;
            }
            if tag == at::HWCAP {
                cap = value;
            }
            if tag == at::HWCAP2 {
                cap2 = value;
            }
            at += 16;
        }
        assert_ne!(cap & (1 << 22), 0, "AT_HWCAP must carry HWCAP_SVE");
        assert_ne!(cap2 & (1 << 1), 0, "AT_HWCAP2 must carry HWCAP2_SVE2");
    }

    #[test]
    fn load_config_sets_the_initial_sve_vl() {
        for bits in [128, 256, 512, 1024, 2048] {
            let config = LoadConfig {
                sve_vl_bits: Some(bits),
                ..LoadConfig::default()
            };
            let image =
                load_elf_config(&executable(0x40_0000, &[code()]), &[], &[], &config).unwrap();
            assert_eq!(image.state.vl_bits(), bits);
            assert_eq!(image.state.vl_bytes(), bits / 8);
        }
    }

    #[test]
    fn invalid_sve_vl_in_the_load_config_is_rejected() {
        for bits in [0, 64, 192, 4096] {
            let config = LoadConfig {
                sve_vl_bits: Some(bits),
                ..LoadConfig::default()
            };
            let result = load_elf_config(&executable(0x40_0000, &[code()]), &[], &[], &config);
            assert!(
                matches!(result, Err(UserError::InvalidSveVl(_))),
                "{bits} bits must be rejected"
            );
        }
    }

    #[test]
    fn auxv_reports_the_requested_persona() {
        let image = load_elf(&executable(0x40_0000, &[code()]), &[], &[]).unwrap();
        let mut at = image.auxv;
        let mut cap = 0;
        let mut cap2 = 0;
        loop {
            let tag = image.mem.read_u64(at).unwrap();
            let value = image.mem.read_u64(at + 8).unwrap();
            if tag == at::NULL {
                break;
            }
            if tag == at::HWCAP {
                cap = value;
            }
            if tag == at::HWCAP2 {
                cap2 = value;
            }
            at += 16;
        }
        assert_eq!(cap & (1 << 22), 0, "baseline must not advertise SVE");
        assert_eq!(cap2 & (1 << 1), 0, "baseline must not advertise SVE2");

        let mut persona = Persona::baseline();
        persona.sve = true;
        persona.sve2 = true;
        persona.bf16 = true;
        let image = load_elf_with(&executable(0x40_0000, &[code()]), &[], &[], &persona).unwrap();
        let mut at = image.auxv;
        let mut cap = 0;
        let mut cap2 = 0;
        loop {
            let tag = image.mem.read_u64(at).unwrap();
            let value = image.mem.read_u64(at + 8).unwrap();
            if tag == at::NULL {
                break;
            }
            if tag == at::HWCAP {
                cap = value;
            }
            if tag == at::HWCAP2 {
                cap2 = value;
            }
            at += 16;
        }
        assert_ne!(cap & (1 << 22), 0);
        assert_ne!(cap2 & (1 << 1), 0);
        assert_ne!(cap2 & (1 << 14), 0);
    }

    #[test]
    fn rejects_empty_image_before_mapping() {
        let err = load_elf(b"not an elf", &[], &[]).unwrap_err();
        assert!(matches!(err, UserError::NotElf));
    }
}
