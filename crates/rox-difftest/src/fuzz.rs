//! Seeded random-instruction differential fuzzing for A64, Advanced SIMD and SVE.
//!
//! The RISU-lite generator in [crate::risu] covers the scalar integer subset and compares only
//! the 31 general-purpose registers. This module generalises the same idea:
//!
//! * every case is derived from one seed, so a failing run is reproducible from (seed, kind);
//! * the generated guest dumps the complete architectural state it can observe at EL0:
//!   x0..x30, SP, NZCV, FPCR, FPSR, V0..V31 (or, for SVE, Z0..Z31, P0..P15 and FFR), plus a
//!   seeded 8 KiB scratch arena;
//! * the same ELF runs under qemu-aarch64 and rox T0, and both dumps are compared byte for byte;
//! * a mismatch is delta-debugged down to a minimal instruction sequence and written back as a
//!   self-contained assembly corpus entry.
//!
//! The SVE cases run at the architectural default of 256 bits. rox reaches that through the
//! sve persona and CpuState::set_vl_bits, while qemu is told sve-default-vector-length=32. SVE
//! writes only the Z view (Z architecturally subsumes V's low 128 bits), while A64/AdvSIMD cases
//! write only the V view, so the comparison never relies on a particular implementation keeping
//! the two internal arrays in sync.

use std::fmt::Write as _;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use rox_a64::Persona;

use crate::risu::Rng;
use crate::runner::{self, ExecOutput, Toolchain};
use crate::trace::{self, EmulateConfig};

/// Default number of generated cases for a bounded CI run.
pub const DEFAULT_CASES: usize = 40;
/// Default base seed (ASCII "rox_fuzz", chosen to be non-zero and stable).
pub const DEFAULT_SEED: u64 = 0x0072_6f78_5f66_757a;
/// Scratch arena size. SP starts in the middle so signed [sp, #imm] accesses stay in range.
pub const ARENA_BYTES: usize = 8192;
/// Architectural default SVE vector length used by every SVE case.
pub const SVE_VL_BITS: u32 = 256;
/// Bytes in one SVE vector at SVE_VL_BITS.
pub const SVE_VL_BYTES: usize = (SVE_VL_BITS / 8) as usize;
/// Bytes of scalar state before the V/Z/P dump: x0..x30, SP, NZCV, FPCR, FPSR.
pub const SCALAR_STATE_BYTES: usize = 31 * 8 + 4 * 8;

/// Instruction family of one generated case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Scalar A64 integer and floating-point instructions.
    A64,
    /// Advanced SIMD (NEON) instructions.
    AdvSimd,
    /// SVE instructions at SVE_VL_BITS.
    Sve,
}

impl Kind {
    /// Stable name used in logs, corpus headers and output directories.
    pub const fn name(self) -> &'static str {
        match self {
            Kind::A64 => "a64",
            Kind::AdvSimd => "advsimd",
            Kind::Sve => "sve",
        }
    }

    /// Parse the --kind spelling.
    pub fn parse(text: &str) -> Option<Kind> {
        match text {
            "a64" | "scalar" => Some(Kind::A64),
            "advsimd" | "neon" | "asimd" => Some(Kind::AdvSimd),
            "sve" => Some(Kind::Sve),
            _ => None,
        }
    }

    /// Whether this family needs the SVE persona and vector-length setup.
    pub const fn uses_sve(self) -> bool {
        matches!(self, Kind::Sve)
    }

    /// -march argument used for the cross assembler.
    pub const fn march(self) -> &'static str {
        match self {
            Kind::A64 => "-march=armv8.2-a+fp16",
            Kind::AdvSimd => "-march=armv8.2-a+fp16+fcma",
            Kind::Sve => "-march=armv8.2-a+sve2+fp16",
        }
    }

    /// Persona used by the in-process T0 run.
    pub fn persona(self) -> Persona {
        if self.uses_sve() {
            rox_linux_user::sve_persona()
        } else {
            Persona::baseline()
        }
    }

    /// SVE vector length, when this kind needs one.
    pub const fn vl_bits(self) -> Option<u32> {
        if self.uses_sve() {
            Some(SVE_VL_BITS)
        } else {
            None
        }
    }

    /// Number of bytes after SCALAR_STATE_BYTES reserved by the dump contract.
    pub const fn vector_state_bytes(self) -> usize {
        match self {
            Kind::A64 | Kind::AdvSimd => 32 * 16,
            Kind::Sve => 32 * SVE_VL_BYTES + 16 * SVE_VL_BYTES + SVE_VL_BYTES,
        }
    }

    /// Total state bytes before the memory dump.
    pub const fn state_bytes(self) -> usize {
        SCALAR_STATE_BYTES + self.vector_state_bytes()
    }

    /// Decode a state offset into a human-readable field name.
    pub fn describe_offset(self, offset: usize) -> String {
        if offset < 31 * 8 {
            return format!("x{}", offset / 8);
        }
        if offset < 31 * 8 + 8 {
            return "sp".into();
        }
        if offset < 31 * 8 + 16 {
            return "nzcv".into();
        }
        if offset < 31 * 8 + 24 {
            return "fpcr".into();
        }
        if offset < SCALAR_STATE_BYTES {
            return "fpsr".into();
        }
        let vector_start = SCALAR_STATE_BYTES;
        match self {
            Kind::A64 | Kind::AdvSimd => {
                let at = offset - vector_start;
                if at < 32 * 16 {
                    return format!("v{} (bytes {})", at / 16, at % 16);
                }
            }
            Kind::Sve => {
                let at = offset - vector_start;
                if at < 32 * SVE_VL_BYTES {
                    return format!("z{} (byte {})", at / SVE_VL_BYTES, at % SVE_VL_BYTES);
                }
                let at = at - 32 * SVE_VL_BYTES;
                if at < 16 * SVE_VL_BYTES {
                    return format!("p{} (byte {})", at / SVE_VL_BYTES, at % SVE_VL_BYTES);
                }
                let at = at - 16 * SVE_VL_BYTES;
                if at < SVE_VL_BYTES {
                    return format!("ffr (byte {at})");
                }
            }
        }
        let at = offset.saturating_sub(self.state_bytes());
        format!("memory[{at}]")
    }
}

/// Instruction-pool profile for a campaign.
///
/// The core profile is what the bounded CI gate runs: it holds the original families plus the
/// expanded forms that are known to agree with qemu. The extended profile adds the forms tracked
/// in corpus/known-gaps plus larger, more adversarial data initialisation; it is meant for the
/// opt-in long campaign (tools/fuzz-long.sh) where a mismatch is expected to be triaged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    /// Bounded-CI instruction pool and plain random initial data.
    #[default]
    Core,
    /// Full expanded pool plus curated floating-point edge-case initial data.
    Extended,
}

impl Profile {
    /// Stable name used in logs and by the CLI.
    pub const fn name(self) -> &'static str {
        match self {
            Profile::Core => "core",
            Profile::Extended => "extended",
        }
    }

    /// Parse the --profile spelling.
    pub fn parse(text: &str) -> Option<Profile> {
        match text {
            "core" | "default" => Some(Profile::Core),
            "extended" | "long" | "full" => Some(Profile::Extended),
            _ => None,
        }
    }

    /// Whether the extended-only instruction arms and edge-case data are enabled.
    pub const fn is_extended(self) -> bool {
        matches!(self, Profile::Extended)
    }
}

/// One generated differential-fuzz case.
#[derive(Clone, Debug)]
pub struct FuzzCase {
    /// Seed this case was generated from.
    pub seed: u64,
    /// Instruction family.
    pub kind: Kind,
    /// Initial x0..x30.
    pub x: [u64; 31],
    /// Initial NZCV in architectural bit positions.
    pub nzcv: u32,
    /// Initial FPCR.
    pub fpcr: u32,
    /// Initial FPSR.
    pub fpsr: u32,
    /// Initial V0..V31 for A64/AdvSIMD cases.
    pub vinit: [u128; 32],
    /// Initial Z0..Z31 for SVE cases, at SVE_VL_BITS.
    pub zinit: [[u8; SVE_VL_BYTES]; 32],
    /// Prologue instructions that initialise P0..P15 and FFR.
    pub pred_init: Vec<String>,
    /// Instruction lines in execution order.
    pub items: Vec<String>,
    /// Seeded contents of the scratch arena.
    pub arena: Vec<u8>,
}

impl FuzzCase {
    /// Generate a deterministic case from seed with the bounded-CI instruction pool.
    pub fn generate(seed: u64, forced: Option<Kind>) -> FuzzCase {
        Self::generate_with_profile(seed, forced, Profile::Core)
    }

    /// Generate a deterministic case from seed with the selected instruction-pool profile.
    pub fn generate_with_profile(seed: u64, forced: Option<Kind>, profile: Profile) -> FuzzCase {
        let mut rng = Rng::new(seed);
        let kind = forced.unwrap_or_else(|| match rng.below(100) {
            0..=44 => Kind::A64,
            45..=74 => Kind::AdvSimd,
            _ => Kind::Sve,
        });
        let mut x = [0u64; 31];
        for value in &mut x {
            *value = rng.next_u64();
        }
        let nzcv = ((rng.below(16) as u32) << 28) & 0xf000_0000;
        let mut fpcr = (rng.below(4) as u32) << 22;
        let fz = rng.below(2) == 0;
        if fz && profile.is_extended() {
            // FZ/DN are edge-case knobs: qemu and rox still disagree on some denormal/NaN
            // combinations, so the core pool keeps them clear and the extended campaign owns
            // that coverage.
            fpcr |= 1 << 24; // FZ
        }
        let dn = rng.below(2) == 0;
        if dn && profile.is_extended() {
            fpcr |= 1 << 25; // DN
        }
        let fz16 = rng.below(2) == 0;
        if fz16 && profile.is_extended() {
            // The extended pool enables FZ16 so the harness exercises denormal flushing in the
            // half-precision forms. The core pool leaves it clear: qemu 8.2.2 does not model
            // FPCR.FZ16 for every SVE FP helper, and a bounded CI run must not trip on that
            // qemu-side difference.
            fpcr |= 1 << 19; // FZ16
        }
        let mut fpsr = 0u32;
        for bit in [0u32, 1, 2, 3, 4, 7, 27] {
            if rng.below(2) == 0 {
                fpsr |= 1 << bit;
            }
        }
        let mut vinit = [0u128; 32];
        for value in &mut vinit {
            *value = ((rng.next_u64() as u128) << 64) | rng.next_u64() as u128;
        }
        let mut zinit = [[0u8; SVE_VL_BYTES]; 32];
        for z in &mut zinit {
            for byte in z.iter_mut() {
                *byte = rng.next_u64() as u8;
            }
        }
        if profile.is_extended() {
            seed_edge_case_data(&mut rng, &mut x, &mut vinit, &mut zinit);
        }
        let pred_init = if kind.uses_sve() {
            generate_predicate_init(&mut rng)
        } else {
            Vec::new()
        };
        let mut arena = vec![0u8; ARENA_BYTES];
        for byte in &mut arena {
            *byte = rng.next_u64() as u8;
        }
        let target = 10 + rng.below(18) as usize;
        let mut items = Vec::with_capacity(target);
        let mut sp_delta = 0i64;
        let mut index = 0usize;
        let mut attempts = 0usize;
        while items.len() < target && attempts < target * 4 + 16 {
            attempts += 1;
            let lines = match kind {
                Kind::A64 => {
                    if rng.below(2) == 0 {
                        crate::risu::random_a64_lines(&mut rng, index, &mut sp_delta)
                    } else {
                        vec![generate_scalar_fp_line(&mut rng, profile)]
                    }
                }
                Kind::AdvSimd => vec![generate_advsimd_line(&mut rng, profile)],
                Kind::Sve => vec![generate_sve_line(&mut rng, profile)],
            };
            if lines.is_empty() {
                continue;
            }
            items.extend(lines);
            index += 1;
        }
        FuzzCase {
            seed,
            kind,
            x,
            nzcv,
            fpcr,
            fpsr,
            vinit,
            zinit,
            pred_init,
            items,
            arena,
        }
    }

    /// Number of generated instruction lines.
    pub fn instruction_count(&self) -> usize {
        self.items.len()
    }

    /// Render the complete self-contained assembly source.
    pub fn source(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "// rox-fuzz-case v1 kind={} seed={:#018x} vl={}",
            self.kind.name(),
            self.seed,
            SVE_VL_BITS
        );
        out.push_str(".text\n.global _start\n.global seq_start\n.global seq_end\n_start:\n");
        out.push_str("    adr x16, arena\n    add x16, x16, #4096\n    mov sp, x16\n");
        let _ = writeln!(
            out,
            "    ldr x16, ={:#018x}\n    msr fpcr, x16",
            self.fpcr as u64
        );
        let _ = writeln!(
            out,
            "    ldr x16, ={:#018x}\n    msr fpsr, x16",
            self.fpsr as u64
        );
        let _ = writeln!(
            out,
            "    ldr x16, ={:#018x}\n    msr nzcv, x16",
            self.nzcv as u64
        );
        match self.kind {
            Kind::A64 | Kind::AdvSimd => {
                out.push_str("    adr x16, vinit\n");
                for pair in 0..16 {
                    let _ = writeln!(out, "    ldp q{}, q{}, [x16], #32", pair * 2, pair * 2 + 1);
                }
            }
            Kind::Sve => {
                out.push_str("    ptrue p7.b, all\n    adr x16, zinit\n");
                for z in 0..32 {
                    let _ = writeln!(out, "    ld1b {{z{z}.b}}, p7/z, [x16]");
                    out.push_str("    add x16, x16, #32\n");
                }
                for line in &self.pred_init {
                    let _ = writeln!(out, "    {line}");
                }
            }
        }
        for (reg, value) in self.x.iter().enumerate() {
            let _ = writeln!(out, "    ldr x{reg}, ={value:#018x}");
        }
        if self.kind != Kind::A64 {
            out.push_str("    adr x28, arena\n    adr x29, arena\n    add x29, x29, #4096\n");
        }
        out.push_str("seq_start:\n");
        for (index, line) in self.items.iter().enumerate() {
            let _ = writeln!(out, "    // item {index}");
            let _ = writeln!(out, "    {line}");
        }
        out.push_str("seq_end:\n");
        out.push_str(&self.dump_code());
        out.push_str("\n.data\n.align 4\n");
        match self.kind {
            Kind::A64 | Kind::AdvSimd => {
                out.push_str("vinit:\n");
                emit_bytes(&mut out, &self.vinit_bytes());
            }
            Kind::Sve => {
                out.push_str("zinit:\n");
                let mut bytes = Vec::with_capacity(32 * SVE_VL_BYTES);
                for z in &self.zinit {
                    bytes.extend_from_slice(z);
                }
                emit_bytes(&mut out, &bytes);
            }
        }
        out.push_str("arena:\n");
        emit_bytes(&mut out, &self.arena);
        out.push_str("out:\n");
        let _ = writeln!(out, "    .skip {}", self.kind.state_bytes() + 64);
        out
    }

    fn vinit_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(32 * 16);
        for value in &self.vinit {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn dump_code(&self) -> String {
        let mut out = String::new();
        for pair in 0..15 {
            let _ = writeln!(
                out,
                "    stp x{}, x{}, [sp, #{}]",
                pair * 2,
                pair * 2 + 1,
                pair * 16
            );
        }
        out.push_str("    str x30, [sp, #240]\n    adr x30, out\n");
        for pair in 0..15 {
            let _ = writeln!(
                out,
                "    ldp x{}, x{}, [sp, #{}]",
                pair * 2,
                pair * 2 + 1,
                pair * 16
            );
            let _ = writeln!(out, "    stp x{}, x{}, [x30], #16", pair * 2, pair * 2 + 1);
        }
        out.push_str("    ldr x0, [sp, #240]\n    str x0, [x30], #8\n");
        out.push_str("    mov x0, sp\n    str x0, [x30], #8\n");
        out.push_str("    mrs x0, nzcv\n    str x0, [x30], #8\n");
        out.push_str("    mrs x0, fpcr\n    str x0, [x30], #8\n");
        out.push_str("    mrs x0, fpsr\n    str x0, [x30], #8\n");
        match self.kind {
            Kind::A64 | Kind::AdvSimd => {
                for pair in 0..16 {
                    let _ = writeln!(out, "    stp q{}, q{}, [x30], #32", pair * 2, pair * 2 + 1);
                }
            }
            Kind::Sve => {
                out.push_str("    cntb x20\n");
                for z in 0..32 {
                    let _ = writeln!(out, "    st1b {{z{z}.b}}, p7, [x30]");
                    out.push_str("    add x30, x30, x20\n");
                }
                out.push_str("    mov w21, #0\n    dup z29.b, w21\n");
                out.push_str("    mov w21, #255\n    dup z31.b, w21\n");
                for p in 0..16 {
                    let _ = writeln!(out, "    sel z30.b, p{p}, z31.b, z29.b");
                    out.push_str("    st1b {z30.b}, p7, [x30]\n");
                    out.push_str("    add x30, x30, x20\n");
                }
                out.push_str("    rdffr p6.b\n    sel z30.b, p6, z31.b, z29.b\n");
                out.push_str("    st1b {z30.b}, p7, [x30]\n");
                out.push_str("    add x30, x30, x20\n");
            }
        }
        out.push_str("    adr x1, out\n    mov x0, #1\n    sub x2, x30, x1\n");
        out.push_str("    mov x8, #64\n    svc #0\n");
        let _ = writeln!(
            out,
            "    adr x1, arena\n    mov x2, #{ARENA_BYTES}\n    mov x0, #1\n    mov x8, #64\n    svc #0"
        );
        out.push_str("    mov x0, #0\n    mov x8, #93\n    svc #0\n");
        out
    }
}

/// Append bytes as .byte directives, 16 per line, collapsing zero runs to .zero.
fn emit_bytes(out: &mut String, bytes: &[u8]) {
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] == 0 {
            let start = index;
            while index < bytes.len() && bytes[index] == 0 {
                index += 1;
            }
            let _ = writeln!(out, "    .zero {}", index - start);
            continue;
        }
        let end = (index + 16).min(bytes.len());
        out.push_str("    .byte ");
        for (offset, byte) in bytes[index..end].iter().enumerate() {
            if offset != 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "0x{byte:02x}");
        }
        out.push('\n');
        index = end;
    }
}

/// Parse the corpus header written by FuzzCase::source.
pub fn parse_header(source: &str) -> Option<(Kind, u64)> {
    let line = source.lines().next()?;
    let rest = line.strip_prefix("// rox-fuzz-case v1 ")?;
    let mut kind = None;
    let mut seed = None;
    for token in rest.split_whitespace() {
        if let Some(value) = token.strip_prefix("kind=") {
            kind = Kind::parse(value);
        } else if let Some(value) = token.strip_prefix("seed=") {
            seed = parse_u64(value);
        }
    }
    Some((kind?, seed?))
}

fn parse_u64(text: &str) -> Option<u64> {
    if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        text.parse().ok()
    }
}

/// Floating-point bit patterns that exercise NaNs, infinities, signed zeroes and the
/// subnormal boundaries. They are only injected by the extended profile; the core profile keeps
/// the plain random initial data so a bounded run stays cheap and reproducible.
const FP16_EDGE: [u16; 18] = [
    0x0000, 0x8000, 0x3c00, 0xbc00, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0xfe00, 0x0001, 0x03ff, 0x0400,
    0x7bff, 0xfbff, 0x3555, 0xb555, 0x0002, 0x4248,
];
const FP32_EDGE: [u32; 18] = [
    0x0000_0000,
    0x8000_0000,
    0x3f80_0000,
    0xbf80_0000,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0x7f80_0001,
    0xffc0_0000,
    0x0000_0001,
    0x007f_ffff,
    0x0080_0000,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x3eaa_aaab,
    0xbeaa_aaab,
    0x0000_0002,
    0x4049_0fdb,
];
const FP64_EDGE: [u64; 18] = [
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x3ff0_0000_0000_0000,
    0xbff0_0000_0000_0000,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_0000_0000_0000,
    0x7ff0_0000_0000_0001,
    0xfff8_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x000f_ffff_ffff_ffff,
    0x0010_0000_0000_0000,
    0x7fef_ffff_ffff_ffff,
    0xffef_ffff_ffff_ffff,
    0x3fd5_5555_5555_5555,
    0xbfd5_5555_5555_5555,
    0x0000_0000_0000_0002,
    0x4009_21fb_5444_2d18,
];
const INT_EDGE: [u64; 16] = [
    0,
    1,
    2,
    0xffff_ffff_ffff_ffff,
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0x0000_0000_ffff_ffff,
    0xffff_ffff_0000_0000,
    0x8000_0000,
    0x7fff_ffff,
    0x0001_0001_0001_0001,
    0x5555_5555_5555_5555,
    0xaaaa_aaaa_aaaa_aaaa,
    0x00ff_00ff_00ff_00ff,
    0xff00_ff00_ff00_ff00,
    0x0000_0000_0000_0001,
];

fn edge_vector(rng: &mut Rng, want: u128) -> u128 {
    let bits = one_of(rng, &[16u32, 32, 64]);
    let pattern: u128 = match bits {
        16 => one_of(rng, &FP16_EDGE) as u128,
        32 => one_of(rng, &FP32_EDGE) as u128,
        _ => one_of(rng, &FP64_EDGE) as u128,
    };
    let mut value = 0u128;
    let mut shift = 0u32;
    while shift < 128 {
        value |= pattern << shift;
        shift += bits;
    }
    // Keep a little random entropy so the edge case is not a single repeated lane everywhere.
    value ^ (want & ((1u128 << 32) - 1))
}

fn edge_z_bytes(rng: &mut Rng) -> [u8; SVE_VL_BYTES] {
    let want_low = rng.next_u64() as u128;
    let want_high = rng.next_u64() as u128;
    let low = edge_vector(rng, want_low);
    let high = edge_vector(rng, want_high);
    let mut bytes = [0u8; SVE_VL_BYTES];
    bytes[..16].copy_from_slice(&low.to_le_bytes());
    bytes[16..32].copy_from_slice(&high.to_le_bytes());
    bytes
}

fn seed_edge_case_data(
    rng: &mut Rng,
    x: &mut [u64; 31],
    vinit: &mut [u128; 32],
    zinit: &mut [[u8; SVE_VL_BYTES]; 32],
) {
    for _ in 0..10 {
        x[rng.below(31) as usize] = one_of(rng, &INT_EDGE);
    }
    for _ in 0..12 {
        let reg = rng.below(32) as usize;
        let want = rng.next_u64() as u128;
        vinit[reg] = edge_vector(rng, want);
    }
    for _ in 0..12 {
        let reg = rng.below(32) as usize;
        zinit[reg] = edge_z_bytes(rng);
    }
}

fn generate_predicate_init(rng: &mut Rng) -> Vec<String> {
    let patterns = ["all", "pow2", "vl2", "vl4", "vl8"];
    let sizes = ["b", "h", "s", "d"];
    let mut lines = Vec::new();
    for p in 0..16 {
        if p == 7 {
            continue;
        }
        let pattern = patterns[rng.below(patterns.len() as u64) as usize];
        let size = sizes[rng.below(sizes.len() as u64) as usize];
        lines.push(format!("ptrue p{p}.{size}, {pattern}"));
    }
    if rng.below(2) == 0 {
        lines.push("setffr".into());
    } else {
        let p = rng.below(16) as usize;
        let p = if p == 7 { 0 } else { p };
        lines.push(format!("wrffr p{p}.b"));
    }
    lines
}

fn vector_reg(rng: &mut Rng) -> u32 {
    rng.below(32) as u32
}

/// Governing predicate. p7 is reserved as the all-true dump predicate, and the many SVE
/// encodings that carry Pg in three bits only accept p0-p7, so the generator stays in p0-p6.
fn predicate_reg(rng: &mut Rng) -> u32 {
    rng.below(7) as u32
}

fn gpr_reg(rng: &mut Rng, limit: u64) -> u64 {
    rng.below(limit)
}

fn one_of<T: Copy>(rng: &mut Rng, values: &[T]) -> T {
    values[rng.below(values.len() as u64) as usize]
}

fn generate_scalar_fp_line(rng: &mut Rng, profile: Profile) -> String {
    let d = vector_reg(rng);
    let n = vector_reg(rng);
    let m = vector_reg(rng);
    let a = vector_reg(rng);
    use std::fmt::Write as _;
    let mut line = String::new();
    // Core adds the scalar FP16 forms to the original S/D pool. Extended additionally draws the
    // reciprocal/estimate, conversion and misc arms below.
    let arms = if profile.is_extended() { 20 } else { 14 };
    match rng.below(arms) {
        0 => {
            let op = one_of(
                rng,
                &[
                    "fadd", "fsub", "fmul", "fdiv", "fmax", "fmin", "fmaxnm", "fminnm",
                ],
            );
            // FP16 two-source arithmetic (notably FMAX/FMIN NaN handling) still diverges;
            // the extended profile owns that coverage.
            let size = if profile.is_extended() {
                one_of(rng, &["h", "s", "d"])
            } else {
                one_of(rng, &["s", "d"])
            };
            let _ = write!(line, "{op} {size}{d}, {size}{n}, {size}{m}");
        }
        1 => {
            let op = one_of(
                rng,
                &[
                    "fabs", "fneg", "fsqrt", "frintn", "frintp", "frintm", "frintz", "frinta",
                ],
            );
            let size = one_of(rng, &["h", "s", "d"]);
            let _ = write!(line, "{op} {size}{d}, {size}{n}");
        }
        2 => {
            let op = one_of(rng, &["fmadd", "fmsub", "fnmadd", "fnmsub"]);
            // Scalar FP16 fused multiply-add still disagrees with qemu; keep it in the extended
            // pool and track it under corpus/known-gaps.
            let size = if profile.is_extended() {
                one_of(rng, &["h", "s", "d"])
            } else {
                one_of(rng, &["s", "d"])
            };
            let _ = write!(line, "{op} {size}{d}, {size}{n}, {size}{m}, {size}{a}");
        }
        3 => {
            let op = one_of(rng, &["fcmp", "fcmpe"]);
            let size = one_of(rng, &["h", "s", "d"]);
            if rng.below(2) == 0 {
                let _ = write!(line, "{op} {size}{n}, {size}{m}");
            } else {
                let _ = write!(line, "{op} {size}{n}, #0.0");
            }
            let r = gpr_reg(rng, 28);
            let cond = one_of(rng, &["eq", "ne", "mi", "cs", "vs", "hi", "ge", "lt"]);
            let _ = write!(line, "\n    cset w{r}, {cond}");
        }
        4 => {
            let (from, to) = one_of(
                rng,
                &[
                    ("s", "d"),
                    ("d", "s"),
                    ("h", "s"),
                    ("s", "h"),
                    ("h", "d"),
                    ("d", "h"),
                ],
            );
            let _ = write!(line, "fcvt {to}{d}, {from}{n}");
        }
        5 => {
            let op = one_of(rng, &["scvtf", "ucvtf"]);
            // Scalar integer<->FP16 conversions are part of the extended pool only: rox T0
            // currently leaves those encodings unallocated (see corpus/known-gaps).
            let size = if profile.is_extended() {
                one_of(rng, &["h", "s", "d"])
            } else {
                one_of(rng, &["s", "d"])
            };
            if rng.below(2) == 0 {
                let r = gpr_reg(rng, 28);
                let _ = write!(line, "{op} {size}{d}, w{r}");
            } else {
                let r = gpr_reg(rng, 28);
                let _ = write!(line, "{op} {size}{d}, x{r}");
            }
        }
        6 => {
            let op = one_of(rng, &["fcvtzs", "fcvtzu"]);
            let size = if profile.is_extended() {
                one_of(rng, &["h", "s", "d"])
            } else {
                one_of(rng, &["s", "d"])
            };
            let r = gpr_reg(rng, 28);
            if size == "h" || rng.below(2) == 0 {
                let _ = write!(line, "{op} w{r}, {size}{n}");
            } else {
                let _ = write!(line, "{op} x{r}, {size}{n}");
            }
        }
        7 => {
            let size = one_of(rng, &["h", "s", "d"]);
            if size == "d" {
                let r = gpr_reg(rng, 28);
                let _ = write!(line, "fmov d{d}, x{r}");
            } else {
                let r = gpr_reg(rng, 28);
                let _ = write!(line, "fmov {size}{d}, w{r}");
            }
        }
        8 => {
            let size = one_of(rng, &["h", "s", "d"]);
            if size == "d" {
                let r = gpr_reg(rng, 28);
                let _ = write!(line, "fmov x{r}, d{n}");
            } else {
                let r = gpr_reg(rng, 28);
                let _ = write!(line, "fmov w{r}, {size}{n}");
            }
        }
        9 => {
            let size = one_of(rng, &["h", "s", "d"]);
            let imm = one_of(rng, &["1.0", "1.5", "2.0", "-1.0", "0.5", "-2.5"]);
            let _ = write!(line, "fmov {size}{d}, #{imm}");
        }
        10 => {
            let op = one_of(rng, &["fcvtas", "fcvtau"]);
            let size = if profile.is_extended() {
                one_of(rng, &["h", "s", "d"])
            } else {
                one_of(rng, &["s", "d"])
            };
            let r = gpr_reg(rng, 28);
            if size == "h" || rng.below(2) == 0 {
                let _ = write!(line, "{op} w{r}, {size}{n}");
            } else {
                let _ = write!(line, "{op} x{r}, {size}{n}");
            }
        }
        11 => {
            let op = one_of(
                rng,
                &[
                    "fcvtns", "fcvtnu", "fcvtps", "fcvtpu", "fcvtms", "fcvtmu", "fcvtzs", "fcvtzu",
                ],
            );
            let size = if profile.is_extended() {
                one_of(rng, &["h", "s", "d"])
            } else {
                one_of(rng, &["s", "d"])
            };
            let r = gpr_reg(rng, 28);
            let _ = write!(line, "{op} w{r}, {size}{n}");
        }
        12 => {
            let op = one_of(
                rng,
                &["fcvtns", "fcvtnu", "fcvtps", "fcvtpu", "fcvtms", "fcvtmu"],
            );
            let size = one_of(rng, &["s", "d"]);
            let r = gpr_reg(rng, 28);
            let _ = write!(line, "{op} x{r}, {size}{n}");
        }
        13 => {
            let op = one_of(rng, &["fmaxnm", "fminnm", "fmax", "fmin"]);
            let size = one_of(rng, &["h", "s", "d"]);
            let _ = write!(line, "{op} {size}{d}, {size}{n}, {size}{m}");
        }
        14 => {
            let op = one_of(rng, &["frecpe", "frsqrte", "frintx", "frinti", "fcvtxn"]);
            let size = one_of(rng, &["s", "d"]);
            if op == "fcvtxn" {
                let _ = write!(line, "fcvtxn s{d}, d{n}");
            } else {
                let _ = write!(line, "{op} {size}{d}, {size}{n}");
            }
        }
        15 => {
            let op = one_of(rng, &["frecps", "frsqrts", "fabd", "fmulx"]);
            let size = one_of(rng, &["h", "s", "d"]);
            let _ = write!(line, "{op} {size}{d}, {size}{n}, {size}{m}");
        }
        16 => {
            let size = one_of(rng, &["h", "s", "d"]);
            let r = gpr_reg(rng, 28);
            if size == "d" {
                let _ = write!(line, "fmov d{d}, x{r}");
                let _ = write!(line, "\n    fmov x{r}, d{d}");
            } else {
                let _ = write!(line, "fmov {size}{d}, w{r}");
                let _ = write!(line, "\n    fmov w{r}, {size}{d}");
            }
        }
        17 => {
            let op = one_of(rng, &["fcvtas", "fcvtau", "fcvtns", "fcvtnu"]);
            let size = one_of(rng, &["s", "d"]);
            let r = gpr_reg(rng, 28);
            let _ = write!(line, "{op} x{r}, {size}{n}");
        }
        18 => {
            let op = one_of(
                rng,
                &["fcvtas", "fcvtau", "fcvtps", "fcvtpu", "fcvtms", "fcvtmu"],
            );
            let size = if profile.is_extended() {
                one_of(rng, &["h", "s", "d"])
            } else {
                one_of(rng, &["s", "d"])
            };
            let r = gpr_reg(rng, 28);
            if size == "h" || rng.below(2) == 0 {
                let _ = write!(line, "{op} w{r}, {size}{n}");
            } else {
                let _ = write!(line, "{op} x{r}, {size}{n}");
            }
        }
        _ => {
            let size = one_of(rng, &["h", "s", "d"]);
            let _ = write!(line, "fcmp {size}{n}, #0.0");
            let r = gpr_reg(rng, 28);
            let _ = write!(line, "\n    cset w{r}, eq");
        }
    }
    line
}

fn generate_advsimd_line(rng: &mut Rng, profile: Profile) -> String {
    let d = vector_reg(rng);
    let n = vector_reg(rng);
    let m = vector_reg(rng);
    use std::fmt::Write as _;
    let mut line = String::new();
    // Arms 0..=17 are the bounded-CI pool. The extended pool adds the saturating, by-element,
    // reduction and FP16/FP miscellaneous arms appended below.
    let arms = if profile.is_extended() { 34 } else { 18 };
    match rng.below(arms) {
        0 => {
            let op = one_of(
                rng,
                &[
                    "add", "sub", "mul", "smax", "smin", "umax", "umin", "sqadd", "uqsub", "shadd",
                    "urhadd", "sabd", "uabd", "cmgt", "cmhi", "cmeq",
                ],
            );
            let sizes: &[&str] = match op {
                "mul" | "smax" | "smin" | "umax" | "umin" | "shadd" | "urhadd" | "sabd"
                | "uabd" => &["16b", "8h", "4s"],
                _ => &["16b", "8h", "4s", "2d"],
            };
            let size = one_of(rng, sizes);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}, v{m}.{size}");
        }
        1 => {
            let op = one_of(
                rng,
                &["and", "orr", "eor", "bic", "orn", "bsl", "bit", "bif"],
            );
            let _ = write!(line, "{op} v{d}.16b, v{n}.16b, v{m}.16b");
        }
        2 => {
            let op = one_of(
                rng,
                &[
                    "fadd", "fsub", "fmul", "fdiv", "fmax", "fmin", "fmaxnm", "fminnm",
                ],
            );
            let size = one_of(rng, &["4s", "2d", "8h"]);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}, v{m}.{size}");
        }
        3 => {
            let op = one_of(rng, &["fmla", "fmls"]);
            let size = one_of(rng, &["4s", "2d", "8h"]);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}, v{m}.{size}");
        }
        4 => {
            let op = one_of(rng, &["shl", "sshr", "ushr", "sli", "sri", "ssra", "usra"]);
            let (size, bits) = one_of(rng, &[("16b", 8u64), ("8h", 16), ("4s", 32), ("2d", 64)]);
            let amount = if matches!(op, "sshr" | "ushr" | "ssra" | "usra" | "sri") {
                1 + rng.below(bits - 1)
            } else {
                rng.below(bits)
            };
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}, #{amount}");
        }
        5 => {
            let op = one_of(
                rng,
                &[
                    "abs", "neg", "mvn", "rbit", "rev16", "rev32", "rev64", "clz", "cls", "cnt",
                ],
            );
            let sizes: &[&str] = match op {
                "abs" | "neg" => &["16b", "8h", "4s", "2d"],
                "mvn" | "rbit" | "rev16" => &["16b"],
                "rev32" => &["16b", "8h"],
                "rev64" => &["16b", "8h", "4s"],
                "clz" | "cls" => &["16b", "8h", "4s"],
                _ => &["16b"],
            };
            let size = one_of(rng, sizes);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}");
        }
        6 => {
            let op = one_of(
                rng,
                &[
                    "fabs", "fneg", "fsqrt", "frintn", "frintp", "frintm", "frintz", "frinta",
                ],
            );
            let size = one_of(rng, &["4s", "2d", "8h"]);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}");
        }
        7 => {
            let op = one_of(rng, &["zip1", "zip2", "uzp1", "uzp2", "trn1", "trn2"]);
            let size = one_of(rng, &["16b", "8h", "4s", "2d"]);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}, v{m}.{size}");
        }
        8 => {
            let imm = rng.below(16);
            let _ = write!(line, "ext v{d}.16b, v{n}.16b, v{m}.16b, #{imm}");
        }
        9 => {
            let _ = write!(line, "tbl v{d}.16b, {{v{n}.16b}}, v{m}.16b");
        }
        10 => {
            let imm = rng.below(128);
            let _ = write!(line, "movi v{d}.16b, #{imm}");
        }
        11 => {
            let imm = one_of(rng, &["1.0", "1.5", "2.0", "-1.0", "0.5", "-2.5"]);
            let size = one_of(rng, &["4s", "2d"]);
            let _ = write!(line, "fmov v{d}.{size}, #{imm}");
        }
        12 => {
            let r = gpr_reg(rng, 28);
            let size = one_of(rng, &["16b", "8h", "4s", "2d"]);
            if size == "2d" {
                let _ = write!(line, "dup v{d}.2d, x{r}");
            } else {
                let _ = write!(line, "dup v{d}.{size}, w{r}");
            }
        }
        13 => {
            let (elem, arrangement) =
                one_of(rng, &[("b", "16b"), ("h", "8h"), ("s", "4s"), ("d", "2d")]);
            let lane = rng.below(if elem == "d" { 2 } else { 4 });
            let _ = write!(line, "dup v{d}.{arrangement}, v{n}.{elem}[{lane}]");
        }
        14 => {
            let r = gpr_reg(rng, 28);
            let lane = rng.below(4);
            let _ = write!(line, "ins v{d}.s[{lane}], w{r}");
        }
        15 => {
            let r = gpr_reg(rng, 28);
            let lane = rng.below(4);
            let _ = write!(line, "umov w{r}, v{n}.s[{lane}]");
        }
        16 => {
            let op = one_of(rng, &["addv", "smaxv", "sminv", "umaxv", "uminv"]);
            let (dst, size) = one_of(rng, &[("b", "16b"), ("h", "8h"), ("s", "4s")]);
            let _ = write!(line, "{op} {dst}{d}, v{n}.{size}");
        }
        17 => {
            let off = rng.below(ARENA_BYTES as u64 / 16) * 16;
            if rng.below(2) == 0 {
                let _ = write!(line, "ldr q{d}, [x28, #{off}]");
            } else {
                let _ = write!(line, "str q{d}, [x28, #{off}]");
            }
        }
        18 => {
            // Saturating three-same, including the signed/unsigned halving and doubling forms.
            let op = one_of(
                rng,
                &[
                    "sqadd", "uqadd", "sqsub", "uqsub", "sqshl", "uqshl", "sqrshl", "uqrshl",
                    "sqdmulh", "sqrdmulh", "shadd", "uhadd", "shsub", "uhsub", "srhadd", "urhadd",
                ],
            );
            let sizes: &[&str] = match op {
                "sqdmulh" | "sqrdmulh" => &["8h", "4s"],
                "shadd" | "uhadd" | "shsub" | "uhsub" | "srhadd" | "urhadd" => &["16b", "8h", "4s"],
                _ => &["16b", "8h", "4s", "2d"],
            };
            let size = one_of(rng, sizes);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}, v{m}.{size}");
        }
        19 => {
            let op = one_of(rng, &["sqabs", "sqneg"]);
            let size = one_of(rng, &["16b", "8h", "4s", "2d"]);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}");
        }
        20 => {
            let op = one_of(rng, &["suqadd", "usqadd"]);
            let size = one_of(rng, &["16b", "8h", "4s", "2d"]);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}");
        }
        21 => {
            // Saturating narrowing from a double-width source, both to the bottom and top half.
            let op = one_of(rng, &["sqxtn", "uqxtn", "sqxtun"]);
            let (dst, src, suffix) = one_of(
                rng,
                &[
                    ("8b", "8h", ""),
                    ("4h", "4s", ""),
                    ("2s", "2d", ""),
                    ("16b", "8h", "2"),
                ],
            );
            let _ = write!(line, "{op}{suffix} v{d}.{dst}, v{n}.{src}");
        }
        22 => {
            // Integer multiply and multiply-accumulate by an element of the second source.
            let op = one_of(rng, &["mul", "mla", "mls", "sqdmulh", "sqrdmulh"]);
            let (size, elem, lanes) = one_of(rng, &[("8h", "h", 8u64), ("4s", "s", 4)]);
            let mi = gpr_reg(rng, 16);
            let lane = rng.below(lanes);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}, v{mi}.{elem}[{lane}]");
        }
        23 => {
            // FP multiply by an element, including the fused multiply-accumulate and the
            // non-propagating multiply (FMULX).
            let op = one_of(rng, &["fmul", "fmla", "fmls", "fmulx"]);
            let (size, elem, lanes) = one_of(rng, &[("8h", "h", 8u64), ("4s", "s", 4)]);
            let mi = gpr_reg(rng, 16);
            let lane = rng.below(lanes);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}, v{mi}.{elem}[{lane}]");
        }
        24 => {
            // Widening multiply/accumulate by an element: the destination is twice as wide.
            let op = one_of(
                rng,
                &[
                    "smull", "umull", "sqdmull", "smlal", "umlal", "smlsl", "umlsl", "sqdmlal",
                    "sqdmlsl",
                ],
            );
            let (dst, src, elem, lanes) =
                one_of(rng, &[("4s", "4h", "h", 8u64), ("2d", "2s", "s", 4)]);
            let mi = gpr_reg(rng, 16);
            let lane = rng.below(lanes);
            let _ = write!(line, "{op} v{d}.{dst}, v{n}.{src}, v{mi}.{elem}[{lane}]");
        }
        25 => {
            // Integer across-lane reductions (already covered) plus pairwise ADDP.
            let op = one_of(rng, &["addv", "smaxv", "sminv", "umaxv", "uminv"]);
            let (dst, size) = one_of(rng, &[("b", "16b"), ("h", "8h"), ("s", "4s")]);
            let _ = write!(line, "{op} {dst}{d}, v{n}.{size}");
            let _ = write!(line, "\n    addp v{d}.{size}, v{n}.{size}, v{m}.{size}");
        }
        26 => {
            let op = one_of(rng, &["fmaxv", "fminv", "fmaxnmv", "fminnmv"]);
            let (dst, size) = one_of(rng, &[("h", "8h"), ("s", "4s")]);
            let _ = write!(line, "{op} {dst}{d}, v{n}.{size}");
        }
        27 => {
            let op = one_of(
                rng,
                &["addp", "faddp", "fmaxp", "fminp", "fmaxnmp", "fminnmp"],
            );
            let size = one_of(rng, &["8h", "4s", "2d"]);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}, v{m}.{size}");
        }
        28 => {
            // Two-register FP miscellaneous and conversions that exercise NaNs, signed zeroes,
            // subnormals and rounding flags in the FP16, single and double formats.
            let op = one_of(
                rng,
                &[
                    "frecpe", "frsqrte", "frintx", "frinti", "fcvtas", "fcvtau", "fcvtns",
                    "fcvtnu", "fcvtps", "fcvtpu", "fcvtms", "fcvtmu", "fcvtzs", "fcvtzu",
                ],
            );
            let size = one_of(rng, &["8h", "4s", "2d"]);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}");
        }
        29 => {
            let op = one_of(rng, &["frecps", "frsqrts", "fabd", "fmulx"]);
            let size = one_of(rng, &["8h", "4s", "2d"]);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}, v{m}.{size}");
        }
        30 => {
            // FP16/single/double conversion between vector arrangements.
            let (op, dst, src) = one_of(
                rng,
                &[
                    ("fcvtn", "4h", "4s"),
                    ("fcvtn2", "8h", "4s"),
                    ("fcvtl", "4s", "4h"),
                    ("fcvtl2", "4s", "8h"),
                    ("fcvtxn", "2s", "2d"),
                    ("fcvtxn2", "4s", "2d"),
                ],
            );
            let _ = write!(line, "{op} v{d}.{dst}, v{n}.{src}");
        }
        31 => {
            let op = one_of(
                rng,
                &["fcvtas", "fcvtau", "fcvtms", "fcvtmu", "fcvtns", "fcvtnu"],
            );
            let size = one_of(rng, &["8h", "4s", "2d"]);
            let _ = write!(line, "{op} v{d}.{size}, v{n}.{size}");
        }
        32 => {
            let rot = one_of(rng, &[90u64, 270]);
            let size = one_of(rng, &["8h", "4s", "2d"]);
            let _ = write!(line, "fcadd v{d}.{size}, v{n}.{size}, v{m}.{size}, #{rot}");
        }
        _ => {
            let rot = one_of(rng, &[0u64, 90, 180, 270]);
            let size = one_of(rng, &["8h", "4s", "2d"]);
            let _ = write!(line, "fcmla v{d}.{size}, v{n}.{size}, v{m}.{size}, #{rot}");
        }
    }
    line
}

fn generate_sve_line(rng: &mut Rng, profile: Profile) -> String {
    let d = vector_reg(rng);
    let n = vector_reg(rng);
    let m = vector_reg(rng);
    let p = predicate_reg(rng);
    let q = predicate_reg(rng);
    use std::fmt::Write as _;
    let mut line = String::new();
    // Arms 0..=23 are the bounded-CI pool. The extended pool appends SVE2 indexed, logical
    // immediate, compare, predicated-FP and widening/reduction arms.
    let arms = if profile.is_extended() { 41 } else { 24 };
    match rng.below(arms) {
        0 => {
            let op = one_of(rng, &["add", "sub", "mul", "smax", "smin", "umax", "umin"]);
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{d}.{size}, z{m}.{size}");
        }
        1 => {
            let op = one_of(rng, &["add", "sub"]);
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let _ = write!(line, "{op} z{d}.{size}, z{n}.{size}, z{m}.{size}");
        }
        2 => {
            let op = one_of(rng, &["and", "orr", "eor", "bic"]);
            let _ = write!(line, "{op} z{d}.d, z{n}.d, z{m}.d");
        }
        3 => {
            let op = one_of(rng, &["lsl", "asr", "lsr"]);
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{d}.{size}, z{m}.{size}");
        }
        4 => {
            let op = one_of(rng, &["abs", "neg", "clz", "cls", "cnt"]);
            let size = if op == "cnt" { "b" } else { "s" };
            let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{n}.{size}");
        }
        5 => {
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let imm1 = rng.range(-16, 15);
            let imm2 = rng.range(-16, 15);
            let _ = write!(line, "index z{d}.{size}, #{imm1}, #{imm2}");
        }
        6 => {
            let r = gpr_reg(rng, 28);
            let size = one_of(rng, &["b", "h", "s", "d"]);
            if size == "d" {
                let _ = write!(line, "dup z{d}.d, x{r}");
            } else {
                let _ = write!(line, "dup z{d}.{size}, w{r}");
            }
        }
        7 => {
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let _ = write!(line, "sel z{d}.{size}, p{p}, z{n}.{size}, z{m}.{size}");
        }
        8 => {
            let op = one_of(rng, &["zip1", "zip2", "uzp1", "uzp2", "trn1", "trn2"]);
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let _ = write!(line, "{op} z{d}.{size}, z{n}.{size}, z{m}.{size}");
        }
        9 => {
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let _ = write!(line, "rev z{d}.{size}, z{n}.{size}");
        }
        10 => {
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let _ = write!(line, "ld1b {{z{d}.{size}}}, p{p}/z, [x28]");
        }
        11 => {
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let _ = write!(line, "st1b {{z{n}.{size}}}, p{p}, [x29]");
        }
        12 => {
            let op = one_of(
                rng,
                &[
                    "fadd", "fsub", "fmul", "fdiv", "fmax", "fmin", "fmaxnm", "fminnm",
                ],
            );
            let size = one_of(rng, &["h", "s", "d"]);
            let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{d}.{size}, z{m}.{size}");
        }
        13 => {
            let op = one_of(rng, &["fmla", "fmls"]);
            // FP16 fused multiply-add has a remaining rounding/denormal divergence; the
            // extended pool owns it.
            let size = if profile.is_extended() {
                one_of(rng, &["h", "s", "d"])
            } else {
                one_of(rng, &["s", "d"])
            };
            let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{n}.{size}, z{m}.{size}");
        }
        14 => {
            let op = one_of(
                rng,
                &[
                    "fabs", "fneg", "fsqrt", "frintn", "frintp", "frintm", "frintz", "frinta",
                ],
            );
            let size = one_of(rng, &["h", "s", "d"]);
            let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{n}.{size}");
        }
        15 => {
            let op = one_of(rng, &["smax", "smin", "umax", "umin"]);
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{d}.{size}, z{m}.{size}");
        }
        16 => {
            let op = one_of(rng, &["lsl", "asr", "lsr"]);
            let (size, bits) = one_of(rng, &[("b", 8u64), ("h", 16), ("s", 32), ("d", 64)]);
            let amount = if op == "lsl" {
                rng.below(bits)
            } else {
                1 + rng.below(bits - 1)
            };
            let _ = write!(line, "{op} z{d}.{size}, z{n}.{size}, #{amount}");
        }
        17 => {
            let op = one_of(rng, &["whilelt", "whilele", "whilels"]);
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let a = gpr_reg(rng, 28);
            let b = gpr_reg(rng, 28);
            let _ = write!(line, "{op} p{p}.{size}, x{a}, x{b}");
        }
        18 => {
            let r = gpr_reg(rng, 28);
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let _ = write!(line, "cntp x{r}, p{p}, p{q}.{size}");
        }
        19 => {
            let _ = write!(line, "ptest p{p}, p{q}.b");
            let r = gpr_reg(rng, 28);
            let _ = write!(line, "\n    cset w{r}, eq");
        }
        20 => {
            let _ = write!(line, "setffr");
        }
        21 => {
            let _ = write!(line, "wrffr p{p}.b");
        }
        22 => {
            let _ = write!(line, "rdffr p{p}.b");
        }
        23 => {
            let r = gpr_reg(rng, 28);
            let _ = write!(line, "ptrue p{p}.b, pow2");
            let _ = write!(line, "\n    cset w{r}, cs");
        }
        24 => {
            // SVE2 indexed integer multiply/accumulate. Zm is restricted to Z0-Z7, which every
            // indexed element size can name.
            let op = one_of(
                rng,
                &[
                    "mul", "mla", "mls", "sqdmulh", "sqrdmulh", "sqrdmlah", "sqrdmlsh",
                ],
            );
            let (size, lanes) = one_of(rng, &[("h", 8u64), ("s", 4), ("d", 2)]);
            let mi = gpr_reg(rng, 8);
            let lane = rng.below(lanes);
            let _ = write!(line, "{op} z{d}.{size}, z{n}.{size}, z{mi}.{size}[{lane}]");
        }
        25 => {
            // SVE2 indexed widening multiply/accumulate. The destination is twice as wide and
            // the indexed source stays in Z0-Z7.
            let op = one_of(
                rng,
                &[
                    "smlalb", "smlalt", "umlalb", "umlalt", "smlslb", "smlslt", "umlslb", "umlslt",
                    "smullb", "smullt", "umullb", "umullt", "sqdmlalb", "sqdmlalt", "sqdmlslb",
                    "sqdmlslt", "sqdmullb", "sqdmullt",
                ],
            );
            let (src, dst, lanes) = one_of(rng, &[("h", "s", 8u64), ("s", "d", 4)]);
            let mi = gpr_reg(rng, 8);
            let lane = rng.below(lanes);
            let _ = write!(line, "{op} z{d}.{dst}, z{n}.{src}, z{mi}.{src}[{lane}]");
        }
        26 => {
            // Unpredicated bitwise logical with a modified immediate. Only immediates that the
            // assembler can encode for the chosen repeat width are listed.
            let op = one_of(rng, &["and", "orr", "eor", "orn", "eon"]);
            let (size, imm) = one_of(
                rng,
                &[
                    ("b", 0x55u64),
                    ("b", 0x0f),
                    ("h", 0xff),
                    ("h", 0x00ff),
                    ("h", 0x5555),
                    ("s", 0xff),
                    ("s", 0xffff),
                    ("s", 0x00ff_00ff),
                    ("s", 0x5555_5555),
                    ("d", 0xff),
                    ("d", 0xffff),
                    ("d", 0xffff_ffff),
                    ("d", 0x00ff_00ff_00ff_00ff),
                    ("d", 0x5555_5555_5555_5555),
                    ("d", 0xaaaa_aaaa_aaaa_aaaa),
                    ("d", 0x0f0f_0f0f_0f0f_0f0f),
                    ("d", 0xf0f0_f0f0_f0f0_f0f0),
                ],
            );
            let _ = write!(line, "{op} z{d}.{size}, z{d}.{size}, #{imm:#x}");
        }
        27 => {
            // Predicate-writing integer compares, both vector and immediate. The immediate is a
            // signed 5-bit value sign-extended to the element size.
            let op = one_of(rng, &["cmpeq", "cmpne", "cmpgt", "cmpge", "cmplt", "cmple"]);
            let size = one_of(rng, &["b", "h", "s", "d"]);
            if rng.below(2) == 0 {
                let _ = write!(line, "{op} p{p}.{size}, p{q}/z, z{n}.{size}, z{m}.{size}");
            } else {
                let imm = rng.range(-16, 15);
                let _ = write!(line, "{op} p{p}.{size}, p{q}/z, z{n}.{size}, #{imm}");
            }
        }
        28 => {
            // Predicate-writing FP compares (ordered and absolute-value variants).
            let op = one_of(
                rng,
                &[
                    "fcmeq", "fcmne", "fcmgt", "fcmge", "fcmlt", "fcmle", "facge", "facgt",
                    "facle", "faclt",
                ],
            );
            let size = one_of(rng, &["h", "s", "d"]);
            let _ = write!(line, "{op} p{p}.{size}, p{q}/z, z{n}.{size}, z{m}.{size}");
        }
        29 => {
            let op = one_of(rng, &["fcmeq", "fcmne", "fcmgt", "fcmge", "fcmlt", "fcmle"]);
            let size = one_of(rng, &["h", "s", "d"]);
            let _ = write!(line, "{op} p{p}.{size}, p{q}/z, z{n}.{size}, #0.0");
        }
        30 => {
            // Predicated FP binary operations beyond the core arithmetic group.
            let op = one_of(rng, &["fabd", "fmulx", "fscale"]);
            let size = one_of(rng, &["h", "s", "d"]);
            let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{d}.{size}, z{m}.{size}");
        }
        31 => {
            // Predicated FP unary conversions and rounding.
            let op = one_of(
                rng,
                &[
                    "frecpx", "frintx", "frinti", "fcvtzs", "fcvtzu", "scvtf", "ucvtf",
                ],
            );
            let size = one_of(rng, &["h", "s", "d"]);
            if op == "frecpx" && size == "h" {
                let _ = write!(line, "frecpx z{d}.s, p{p}/m, z{n}.s");
            } else {
                let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{n}.{size}");
            }
        }
        32 => {
            // FP precision conversion between element widths.
            let (dst, src) = one_of(
                rng,
                &[
                    ("h", "s"),
                    ("s", "h"),
                    ("s", "d"),
                    ("d", "s"),
                    ("h", "d"),
                    ("d", "h"),
                ],
            );
            let _ = write!(line, "fcvt z{d}.{dst}, p{p}/m, z{n}.{src}");
        }
        33 => {
            // FP narrowing/widening-into-odd-elements family.
            let (op, dst, src) = one_of(
                rng,
                &[
                    ("fcvtnt", "h", "s"),
                    ("fcvtlt", "s", "h"),
                    ("fcvtx", "s", "d"),
                    ("fcvtxnt", "s", "d"),
                ],
            );
            let _ = write!(line, "{op} z{d}.{dst}, p{p}/m, z{n}.{src}");
        }
        34 => {
            // Unpredicated FP pairwise operations.
            let op = one_of(rng, &["faddp", "fmaxp", "fminp", "fmaxnmp", "fminnmp"]);
            let size = one_of(rng, &["h", "s", "d"]);
            let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{d}.{size}, z{m}.{size}");
        }
        35 => {
            // Across-vector reductions to a scalar register.
            if rng.below(2) == 0 {
                let op = one_of(rng, &["fmaxv", "fminv", "fmaxnmv", "fminnmv"]);
                let (dst, size) = one_of(rng, &[("h", "h"), ("s", "s"), ("d", "d")]);
                let _ = write!(line, "{op} {dst}{d}, p{p}, z{n}.{size}");
            } else {
                let op = one_of(
                    rng,
                    &[
                        "saddv", "uaddv", "smaxv", "sminv", "umaxv", "uminv", "andv", "orv", "eorv",
                    ],
                );
                if matches!(op, "saddv" | "uaddv") {
                    let size = one_of(rng, &["b", "h", "s"]);
                    let _ = write!(line, "{op} d{d}, p{p}, z{n}.{size}");
                } else {
                    let size = one_of(rng, &["b", "h", "s", "d"]);
                    let _ = write!(line, "{op} {size}{d}, p{p}, z{n}.{size}");
                }
            }
        }
        36 => {
            // Saturating and rounding integer shifts by register or by immediate.
            let op = one_of(
                rng,
                &["sqshl", "uqshl", "sqrshl", "uqrshl", "srshl", "urshl"],
            );
            let (size, bits) = one_of(rng, &[("b", 8u64), ("h", 16), ("s", 32), ("d", 64)]);
            let immediate_form = matches!(op, "sqshl" | "uqshl") && rng.below(2) == 0;
            if immediate_form {
                let amount = rng.below(bits);
                let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{d}.{size}, #{amount}");
            } else {
                let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{d}.{size}, z{m}.{size}");
            }
        }
        37 => {
            // SVE2 saturating arithmetic and halving family.
            let op = one_of(
                rng,
                &[
                    "sqadd", "uqadd", "sqsub", "uqsub", "shadd", "uhadd", "shsub", "uhsub",
                    "srhadd", "urhadd", "sqdmulh", "sqrdmulh",
                ],
            );
            let size = one_of(rng, &["b", "h", "s", "d"]);
            if matches!(op, "sqdmulh" | "sqrdmulh") {
                let _ = write!(line, "{op} z{d}.{size}, z{n}.{size}, z{m}.{size}");
            } else {
                let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{d}.{size}, z{m}.{size}");
            }
        }
        38 => {
            // Predicated saturating unary forms.
            let op = one_of(rng, &["sqabs", "sqneg"]);
            let size = one_of(rng, &["b", "h", "s", "d"]);
            let _ = write!(line, "{op} z{d}.{size}, p{p}/m, z{n}.{size}");
        }
        39 => {
            // Widening long add/subtract and multiplies, bottom and top halves.
            let op = one_of(
                rng,
                &[
                    "saddlb", "saddlt", "uaddlb", "uaddlt", "ssublb", "ssublt", "usublb", "usublt",
                    "sabdlb", "sabdlt", "uabdlb", "uabdlt", "smullb", "smullt", "umullb", "umullt",
                    "sqdmullb", "sqdmullt",
                ],
            );
            let (src, dst) = one_of(rng, &[("b", "h"), ("h", "s"), ("s", "d")]);
            let _ = write!(line, "{op} z{d}.{dst}, z{n}.{src}, z{m}.{src}");
        }
        _ => {
            // Byte-granular table lookup, single- and two-register forms.
            if rng.below(2) == 0 {
                let _ = write!(line, "tbl z{d}.b, {{z{n}.b}}, z{m}.b");
            } else {
                let n1 = (n + 1) % 32;
                let _ = write!(line, "tbl z{d}.b, {{z{n}.b, z{n1}.b}}, z{m}.b");
            }
        }
    }
    line
}

/// Result of running one case under both engines.
#[derive(Clone, Debug)]
pub struct CaseOutcome {
    /// Both dumps and exit statuses agree.
    pub pass: bool,
    /// qemu reference run.
    pub qemu: ExecOutput,
    /// rox T0 run.
    pub rox: ExecOutput,
    /// Generated source path.
    pub source: PathBuf,
    /// Linked ELF path.
    pub elf: PathBuf,
    /// First differing field or byte, when the case failed.
    pub difference: Option<String>,
}

impl CaseOutcome {
    /// One-line summary.
    pub fn summary(&self) -> String {
        if self.pass {
            format!("PASS ({} dump bytes)", self.qemu.stdout.len())
        } else {
            self.difference
                .clone()
                .unwrap_or_else(|| "FAIL".to_string())
        }
    }
}

/// Compare a case under qemu-aarch64 and rox T0.
pub fn run_case(case: &FuzzCase, dir: &Path, name: &str) -> Result<CaseOutcome, String> {
    std::fs::create_dir_all(dir).map_err(|error| format!("create {}: {error}", dir.display()))?;
    let source = dir.join(format!("{name}.s"));
    let elf = dir.join(format!("{name}.elf"));
    std::fs::write(&source, case.source())
        .map_err(|error| format!("write {}: {error}", source.display()))?;
    runner::assemble_with_args(&source, &elf, &[case.kind.march()])?;
    let qemu = run_qemu_case(&elf, case.kind)?;
    let rox = run_rox_case(&elf, case.kind)?;
    let difference = if qemu.stdout == rox.stdout && qemu.exit == rox.exit {
        None
    } else {
        Some(describe_difference(case.kind, &qemu, &rox))
    };
    Ok(CaseOutcome {
        pass: difference.is_none(),
        qemu,
        rox,
        source,
        elf,
        difference,
    })
}

fn run_qemu_case(elf: &Path, kind: Kind) -> Result<ExecOutput, String> {
    let mut command = Command::new("qemu-aarch64");
    if kind.uses_sve() {
        command.args(["-cpu", "max,sve=on,sve-default-vector-length=32"]);
    }
    command.arg(elf);
    capture_drained(command, Duration::from_secs(60))
}

fn run_rox_case(elf: &Path, kind: Kind) -> Result<ExecOutput, String> {
    let argv = [elf.to_string_lossy().into_owned()];
    match trace::emulate_with_config(
        elf,
        &argv,
        None,
        5_000_000,
        None,
        false,
        EmulateConfig {
            persona: kind.persona(),
            vl_bits: kind.vl_bits(),
            deterministic_clock: false,
        },
    ) {
        Ok(run) => Ok(ExecOutput {
            stdout: run.stdout,
            stderr: run.stderr,
            exit: run.exit.code,
            note: None,
        }),
        Err(error) => Ok(ExecOutput {
            stdout: Vec::new(),
            stderr: error.to_string().into_bytes(),
            exit: 2,
            note: Some(error.to_string()),
        }),
    }
}

/// Capture stdout/stderr while draining both pipes, so a large dump cannot deadlock the child.
fn capture_drained(mut command: Command, timeout: Duration) -> Result<ExecOutput, String> {
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|error| format!("spawn {:?}: {error}", command.get_program()))?;
    let mut stdout_pipe = child.stdout.take().ok_or("child stdout pipe missing")?;
    let mut stderr_pipe = child.stderr.take().ok_or("child stderr pipe missing")?;
    let stdout_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut bytes);
        bytes
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut bytes);
        bytes
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("poll child: {error}"));
            }
        }
        if start.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("command timed out after {}s", timeout.as_secs()));
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();
    Ok(ExecOutput {
        stdout,
        stderr,
        exit: status.code().unwrap_or(-1),
        note: None,
    })
}

/// Human-readable first difference between two dumps.
pub fn describe_difference(kind: Kind, qemu: &ExecOutput, rox: &ExecOutput) -> String {
    if qemu.exit != rox.exit {
        return format!(
            "exit status differs: qemu {} rox {}{}",
            qemu.exit,
            rox.exit,
            rox.note
                .as_deref()
                .map(|note| format!(" ({note})"))
                .unwrap_or_default()
        );
    }
    if qemu.stdout.len() != rox.stdout.len() {
        return format!(
            "dump length differs: qemu {} bytes, rox {} bytes",
            qemu.stdout.len(),
            rox.stdout.len()
        );
    }
    let Some(at) = qemu
        .stdout
        .iter()
        .zip(rox.stdout.iter())
        .position(|(a, b)| a != b)
    else {
        return "dumps differ but no differing byte was found".into();
    };
    let field = kind.describe_offset(at);
    let mut detail = format!(
        "first difference at byte {at} ({field}): qemu {:02x?}, rox {:02x?}",
        &qemu.stdout[at..(at + 8).min(qemu.stdout.len())],
        &rox.stdout[at..(at + 8).min(rox.stdout.len())]
    );
    if at >= kind.state_bytes() {
        let memory = at - kind.state_bytes();
        let start = memory.saturating_sub(16) & !15usize;
        let end = (start + 64).min(ARENA_BYTES);
        if let (Some(q), Some(r)) = (
            qemu.stdout
                .get(kind.state_bytes() + start..kind.state_bytes() + end),
            rox.stdout
                .get(kind.state_bytes() + start..kind.state_bytes() + end),
        ) {
            let _ = write!(
                detail,
                "\n  arena[{start}..{end}] qemu {q:02x?}\n  arena[{start}..{end}] rox  {r:02x?}"
            );
        }
    }
    detail
}

/// First difference between two arbitrary corpus dumps, without assuming the generated state
/// layout. Hand-written corpus entries are free to dump whatever they like.
pub fn describe_raw_difference(qemu: &ExecOutput, rox: &ExecOutput) -> String {
    if qemu.exit != rox.exit {
        return format!("exit status differs: qemu {} rox {}", qemu.exit, rox.exit);
    }
    if qemu.stdout.len() != rox.stdout.len() {
        return format!(
            "dump length differs: qemu {} bytes, rox {} bytes",
            qemu.stdout.len(),
            rox.stdout.len()
        );
    }
    let Some(at) = qemu
        .stdout
        .iter()
        .zip(rox.stdout.iter())
        .position(|(a, b)| a != b)
    else {
        return "dumps differ but no differing byte was found".into();
    };
    format!(
        "first difference at byte {at}: qemu {:02x?}, rox {:02x?}",
        &qemu.stdout[at..(at + 8).min(qemu.stdout.len())],
        &rox.stdout[at..(at + 8).min(rox.stdout.len())]
    )
}

/// A failing iteration and its minimized reproduction.
#[derive(Clone, Debug)]
pub struct FuzzFailure {
    /// Zero-based iteration.
    pub iter: usize,
    /// Seed that generated the original case.
    pub seed: u64,
    /// Instruction family.
    pub kind: Kind,
    /// Original instruction count.
    pub original_instructions: usize,
    /// Minimized instruction count.
    pub minimized_instructions: usize,
    /// One-line difference.
    pub summary: String,
    /// Multi-line diagnostic (original and minimized differences).
    pub detail: String,
    /// Minimized self-contained assembly file.
    pub repro: PathBuf,
}

/// Summary of a fuzz campaign.
#[derive(Clone, Debug, Default)]
pub struct FuzzReport {
    /// Cases that matched.
    pub passed: usize,
    /// Cases that differed.
    pub failed: usize,
    /// Set when the external toolchain is missing.
    pub skipped: Option<String>,
    /// Detailed failures.
    pub failures: Vec<FuzzFailure>,
    /// Output directory.
    pub dir: PathBuf,
    /// Wall-clock duration.
    pub elapsed: Duration,
}

impl FuzzReport {
    /// Exit code for the CLI.
    pub fn exit_code(&self) -> i32 {
        if self.failed == 0 { 0 } else { 1 }
    }

    /// Human-readable summary.
    pub fn summary(&self) -> String {
        if let Some(reason) = &self.skipped {
            return format!("SKIP: {reason}");
        }
        format!(
            "{} passed, {} failed in {:.2}s (artifacts: {})",
            self.passed,
            self.failed,
            self.elapsed.as_secs_f64(),
            self.dir.display()
        )
    }
}

/// Knobs for one fuzz campaign.
#[derive(Clone, Debug)]
pub struct FuzzOptions {
    /// Number of generated cases.
    pub cases: usize,
    /// Number of cases to skip at the start of the deterministic seed stream.
    ///
    /// tools/fuzz-long.sh resumes an interrupted campaign by replaying the stream from the next
    /// uncommitted case, so `skip + index` must derive the same seed as an uninterrupted run.
    pub skip: usize,
    /// Base seed; case i uses a deterministic derived seed.
    pub seed: u64,
    /// Restrict generation to one family.
    pub kind: Option<Kind>,
    /// Instruction-pool profile; the extended profile is for the opt-in long campaign.
    pub profile: Profile,
    /// Keep passing artifacts.
    pub keep: bool,
    /// Delta-debug failing cases.
    pub shrink: bool,
    /// Maximum executions spent shrinking one case.
    pub max_shrink_runs: usize,
    /// Output directory.
    pub dir: PathBuf,
    /// Stop after this many failures (0 means no limit).
    pub max_failures: usize,
}

impl FuzzOptions {
    /// Seed of case `index` relative to this options set.
    ///
    /// Skipping is positional in the same deterministic stream as an uninterrupted run, so a
    /// resumed campaign derives exactly the seeds it would have reached without a restart.
    pub fn case_seed(&self, index: usize) -> u64 {
        crate::difftest::iteration_seed(self.seed, self.skip + index)
    }
}

impl Default for FuzzOptions {
    fn default() -> Self {
        FuzzOptions {
            cases: DEFAULT_CASES,
            skip: 0,
            seed: DEFAULT_SEED,
            kind: None,
            profile: Profile::Core,
            keep: false,
            shrink: true,
            max_shrink_runs: 96,
            dir: PathBuf::from("target/fuzz"),
            max_failures: 0,
        }
    }
}

/// Run a bounded fuzz campaign.
pub fn run(options: &FuzzOptions) -> Result<FuzzReport, String> {
    let start = Instant::now();
    let mut report = FuzzReport {
        dir: options.dir.clone(),
        ..Default::default()
    };
    let toolchain = Toolchain::detect();
    if !toolchain.ready() {
        let reason = match toolchain {
            Toolchain { gcc: false, .. } => "aarch64-linux-gnu-gcc is not installed",
            Toolchain { qemu: false, .. } => "qemu-aarch64 is not installed",
            _ => "toolchain is incomplete",
        };
        report.skipped = Some(reason.to_string());
        report.elapsed = start.elapsed();
        return Ok(report);
    }
    std::fs::create_dir_all(&options.dir)
        .map_err(|error| format!("create {}: {error}", options.dir.display()))?;
    let run_dir = options.dir.join("work");
    let corpus_dir = options.dir.join("corpus");
    std::fs::create_dir_all(&corpus_dir)
        .map_err(|error| format!("create {}: {error}", corpus_dir.display()))?;
    for local in 0..options.cases {
        let iter = options.skip + local;
        let seed = options.case_seed(local);
        let case = FuzzCase::generate_with_profile(seed, options.kind, options.profile);
        let name = format!("iter-{iter:03}-{}", case.kind.name());
        println!(
            "fuzz {iter:03} kind={} profile={} seed={seed:#018x} insns={} ...",
            case.kind.name(),
            options.profile.name(),
            case.instruction_count()
        );
        let outcome = run_case(&case, &run_dir, &name)?;
        if outcome.pass {
            report.passed += 1;
            println!("fuzz {iter:03} {}", outcome.summary());
            if !options.keep {
                let _ = std::fs::remove_file(&outcome.source);
                let _ = std::fs::remove_file(&outcome.elf);
            }
            continue;
        }
        report.failed += 1;
        let original_detail = outcome
            .difference
            .clone()
            .unwrap_or_else(|| "mismatch".into());
        let mut minimized = case.clone();
        let mut minimized_instructions = case.instruction_count();
        let mut shrink_note = String::new();
        if options.shrink {
            let shrink_dir = options.dir.join("shrink").join(format!("{seed:016x}"));
            match shrink_case(&case, &shrink_dir, options.max_shrink_runs) {
                Ok(result) => {
                    minimized = result.case;
                    minimized_instructions = minimized.instruction_count();
                    shrink_note = format!(
                        "shrunk {} -> {} instructions in {} runs",
                        case.instruction_count(),
                        minimized_instructions,
                        result.runs
                    );
                }
                Err(error) => shrink_note = format!("shrinking failed: {error}"),
            }
        }
        let repro = corpus_dir.join(format!("{}-{seed:016x}.s", case.kind.name()));
        std::fs::write(&repro, minimized.source())
            .map_err(|error| format!("write {}: {error}", repro.display()))?;
        let minimized_outcome = run_case(&minimized, &run_dir, "minimized")?;
        let minimized_detail = minimized_outcome
            .difference
            .clone()
            .unwrap_or_else(|| "minimized case unexpectedly passed".into());
        let mut detail = String::new();
        let _ = writeln!(detail, "original: {original_detail}");
        let _ = writeln!(detail, "{shrink_note}");
        let _ = writeln!(detail, "minimized: {minimized_detail}");
        let _ = writeln!(detail, "reproduce: {}", repro.display());
        println!(
            "fuzz {iter:03} FAIL kind={} seed={seed:#018x}",
            case.kind.name()
        );
        for line in detail.lines() {
            println!("  {line}");
        }
        report.failures.push(FuzzFailure {
            iter,
            seed,
            kind: case.kind,
            original_instructions: case.instruction_count(),
            minimized_instructions,
            summary: original_detail,
            detail,
            repro,
        });
        if options.max_failures != 0 && report.failures.len() >= options.max_failures {
            break;
        }
    }
    if !options.keep {
        let _ = std::fs::remove_dir_all(&run_dir);
    }
    report.elapsed = start.elapsed();
    Ok(report)
}

/// Result of shrinking one case.
#[derive(Clone, Debug)]
pub struct ShrinkResult {
    /// The minimized case.
    pub case: FuzzCase,
    /// Executions spent.
    pub runs: usize,
}

/// Delta-debug a failing case down to a minimal instruction sequence.
pub fn shrink_case(case: &FuzzCase, dir: &Path, max_runs: usize) -> Result<ShrinkResult, String> {
    std::fs::create_dir_all(dir).map_err(|error| format!("create {}: {error}", dir.display()))?;
    let mut current = case.clone();
    let mut runs = 0usize;
    let failed = |candidate: &FuzzCase, runs: &mut usize| -> Result<bool, String> {
        *runs += 1;
        let outcome = run_case(candidate, dir, "candidate")?;
        Ok(!outcome.pass)
    };
    'phase: for chunk in [8usize, 4, 2, 1] {
        let mut index = 0usize;
        while index < current.items.len() {
            if runs >= max_runs {
                break 'phase;
            }
            let end = (index + chunk).min(current.items.len());
            if end <= index {
                break;
            }
            let mut candidate = current.clone();
            candidate.items.drain(index..end);
            if failed(&candidate, &mut runs)? {
                current = candidate;
            } else {
                index = end;
            }
        }
    }
    // Try to simplify the non-instruction inputs too. Each simplification is kept only when the
    // mismatch survives, and the run budget bounds the work.
    type Simplification = (&'static str, fn(&mut FuzzCase));
    let simplifications: [Simplification; 4] = [
        ("zero GPRs", |case| case.x = [0; 31]),
        ("zero FPCR/FPSR/NZCV", |case| {
            case.fpcr = 0;
            case.fpsr = 0;
            case.nzcv = 0;
        }),
        ("zero vector init", |case| {
            case.vinit = [0; 32];
            case.zinit = [[0; SVE_VL_BYTES]; 32];
        }),
        ("zero arena", |case| case.arena.fill(0)),
    ];
    for (_, simplify) in simplifications {
        if runs >= max_runs {
            break;
        }
        let mut candidate = current.clone();
        simplify(&mut candidate);
        if failed(&candidate, &mut runs)? {
            current = candidate;
        }
    }
    Ok(ShrinkResult {
        case: current,
        runs,
    })
}

/// Result of running a corpus directory.
#[derive(Clone, Debug, Default)]
pub struct CorpusReport {
    /// Cases that matched.
    pub passed: usize,
    /// Cases that differed.
    pub failed: usize,
    /// Files that could not be assembled or executed.
    pub errors: Vec<String>,
    /// Wall-clock duration.
    pub elapsed: Duration,
}

impl CorpusReport {
    /// Exit code for the CLI.
    pub fn exit_code(&self) -> i32 {
        if self.failed == 0 && self.errors.is_empty() {
            0
        } else {
            1
        }
    }

    /// One-line summary.
    pub fn summary(&self) -> String {
        format!(
            "{} passed, {} failed, {} errors in {:.2}s",
            self.passed,
            self.failed,
            self.errors.len(),
            self.elapsed.as_secs_f64()
        )
    }
}

/// Run every *.s corpus entry in dir.
pub fn run_corpus(dir: &Path, work: &Path) -> Result<CorpusReport, String> {
    let start = Instant::now();
    let mut report = CorpusReport::default();
    std::fs::create_dir_all(work).map_err(|error| format!("create {}: {error}", work.display()))?;
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|error| format!("read {}: {error}", dir.display()))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("s"))
        .collect();
    entries.sort();
    for path in entries {
        let source = std::fs::read_to_string(&path)
            .map_err(|error| format!("read {}: {error}", path.display()))?;
        let Some((kind, _seed)) = parse_header(&source) else {
            report
                .errors
                .push(format!("{}: missing rox-fuzz-case header", path.display()));
            continue;
        };
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("corpus");
        let elf = work.join(format!("{stem}.elf"));
        match runner::assemble_with_args(&path, &elf, &[kind.march()]) {
            Ok(()) => {}
            Err(error) => {
                report.errors.push(format!("{}: {error}", path.display()));
                continue;
            }
        }
        let qemu = match run_qemu_case(&elf, kind) {
            Ok(qemu) => qemu,
            Err(error) => {
                report.errors.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        let rox = match run_rox_case(&elf, kind) {
            Ok(rox) => rox,
            Err(error) => {
                report.errors.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        if qemu.stdout == rox.stdout && qemu.exit == rox.exit {
            report.passed += 1;
            println!("corpus PASS {}", path.display());
        } else {
            report.failed += 1;
            println!(
                "corpus FAIL {}: {}",
                path.display(),
                describe_raw_difference(&qemu, &rox)
            );
        }
    }
    report.elapsed = start.elapsed();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_is_reproducible() {
        for seed in [1u64, 2, 0xdead_beef, DEFAULT_SEED] {
            for kind in [Kind::A64, Kind::AdvSimd, Kind::Sve] {
                let a = FuzzCase::generate(seed, Some(kind));
                let b = FuzzCase::generate(seed, Some(kind));
                assert_eq!(a.source(), b.source());
                assert_eq!(a.items, b.items);
                assert_eq!(a.kind, kind);
            }
        }
    }

    #[test]
    fn skip_is_positional_in_the_seed_stream() {
        let base = DEFAULT_SEED;
        for skip in [0usize, 1, 39, 40, 1000] {
            let options = FuzzOptions {
                seed: base,
                skip,
                ..FuzzOptions::default()
            };
            assert_eq!(
                options.case_seed(0),
                crate::difftest::iteration_seed(base, skip)
            );
            assert_eq!(
                options.case_seed(7),
                crate::difftest::iteration_seed(base, skip + 7)
            );
            let case = FuzzCase::generate_with_profile(
                options.case_seed(3),
                Some(Kind::A64),
                Profile::Core,
            );
            assert_eq!(case.seed, options.case_seed(3));
        }
    }

    #[test]
    fn corpus_header_round_trips() {
        for kind in [Kind::A64, Kind::AdvSimd, Kind::Sve] {
            let case = FuzzCase::generate(7, Some(kind));
            let (parsed_kind, parsed_seed) = parse_header(&case.source()).expect("header");
            assert_eq!(parsed_kind, kind);
            assert_eq!(parsed_seed, 7);
        }
        assert!(parse_header("not a case").is_none());
    }

    #[test]
    fn sources_have_the_full_dump_contract() {
        let sve = FuzzCase::generate(1, Some(Kind::Sve)).source();
        assert!(sve.contains("st1b {z0.b}, p7"));
        assert!(sve.contains("rdffr p6.b"));
        assert!(sve.contains("mrs x0, fpcr"));
        assert!(sve.contains("mrs x0, fpsr"));
        let simd = FuzzCase::generate(1, Some(Kind::AdvSimd)).source();
        assert!(simd.contains("stp q0, q1, [x30], #32"));
        assert!(simd.contains("mrs x0, nzcv"));
    }

    #[test]
    fn generated_offsets_are_named() {
        assert_eq!(Kind::A64.describe_offset(0), "x0");
        assert_eq!(Kind::A64.describe_offset(248), "sp");
        assert_eq!(Kind::A64.describe_offset(256), "nzcv");
        assert_eq!(Kind::A64.describe_offset(264), "fpcr");
        assert_eq!(Kind::A64.describe_offset(272), "fpsr");
        assert_eq!(Kind::A64.describe_offset(280), "v0 (bytes 0)");
        assert_eq!(
            Kind::Sve.describe_offset(SCALAR_STATE_BYTES + SVE_VL_BYTES + 3),
            "z1 (byte 3)"
        );
        assert_eq!(
            Kind::A64.describe_offset(Kind::A64.state_bytes() + 5),
            "memory[5]"
        );
    }
}
