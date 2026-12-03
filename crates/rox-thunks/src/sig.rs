//! Recognising a guest libc routine by its exact code.
//!
//! A [Sig] describes one implementation as it was assembled or compiled: its length, its first
//! two instruction words (the cheap filter every block compile pays) and an FNV-1a hash of all
//! its words. A direct branch (`B`/`BL`) that leaves the routine is hashed with its offset
//! cleared, because the same object code links at different distances from its callees; the
//! branch's target must then itself be recognised as the routine the signature names, so a
//! matched routine still runs exactly the code it was hashed from.
//!
//! The table holds the implementations rox has a native equivalent for. Adding one is a matter
//! of printing its signature (`tools/thunks/siggen.py ELF SYMBOL...`) and checking that its
//! results and return-register conventions are one of the [Conv]s.

use crate::{Conv, Routine, Thunk};

/// One known implementation.
#[derive(Clone, Copy, Debug)]
pub struct Sig {
    /// Where it comes from, for diagnostics (`musl-1.2.5:memcpy`).
    pub name: &'static str,
    /// What it computes.
    pub routine: Routine,
    /// Its result conventions.
    pub conv: Conv,
    /// Code length in bytes.
    pub len: u32,
    /// The first two instruction words.
    pub head: [u32; 2],
    /// FNV-1a over the normalised words.
    pub hash: u64,
    /// Outgoing direct branches: (byte offset, the routine their target must be).
    pub calls: &'static [(u32, Routine)],
}

const fn sig(
    name: &'static str,
    routine: Routine,
    conv: Conv,
    len: u32,
    head: [u32; 2],
    hash: u64,
    calls: &'static [(u32, Routine)],
) -> Sig {
    Sig {
        name,
        routine,
        conv,
        len,
        head,
        hash,
        calls,
    }
}

/// glibc's AArch64 routines all start with `BTI c`.
const BTI_C: u32 = 0xd503_245f;

/// Every implementation rox replaces.
pub static SIGS: &[Sig] = &[
    // musl 1.2.5 as Alpine builds it (ld-musl-aarch64.so.1, gcc -O2): memcpy and memset are
    // the AArch64 assembly versions, the others are the generic C.
    sig(
        "musl:memcpy",
        Routine::Memcpy,
        Conv::Musl,
        0x18c,
        [0x8b02_0024, 0x8b02_0005],
        0x5ba0_aec8_af5c_ba41,
        &[],
    ),
    sig(
        "musl:memmove",
        Routine::Memmove,
        Conv::Musl,
        0x128,
        [0xaa00_03e5, 0xaa01_03e4],
        0x45fa_2a35_6b62_3cf1,
        &[(0x60, Routine::Memcpy)],
    ),
    sig(
        "musl:memset",
        Routine::Memset,
        Conv::Musl,
        0x104,
        [0x4e01_0c20, 0x8b02_0004],
        0x78ad_d6d5_bd07_f0c5,
        &[],
    ),
    sig(
        "musl:memcmp",
        Routine::Memcmp,
        Conv::Musl,
        0x30,
        [0xb400_0142, 0x3940_0003],
        0x8926_cb8f_6ac1_507a,
        &[],
    ),
    sig(
        "musl:strlen",
        Routine::Strlen,
        Conv::Musl,
        0x58,
        [0xaa00_03e1, 0x1400_0002],
        0xf80a_e6d3_2610_22f0,
        &[],
    ),
    sig(
        "musl:memchr",
        Routine::Memchr,
        Conv::Musl,
        0xb8,
        [0xaa00_03e3, 0x1200_1c21],
        0x9ec8_0064_4030_6e0c,
        &[],
    ),
    sig(
        "musl:strcmp",
        Routine::Strcmp,
        Conv::Musl,
        0x28,
        [0xd280_0002, 0x3862_6804],
        0xc2cc_cae4_e015_455d,
        &[],
    ),
    // glibc 2.43 (the AArch64 assembly routines; IFUNC picks these on a core without SVE,
    // MOPS or MTE, which is what rox's default persona reports).
    sig(
        "glibc:memcpy_generic",
        Routine::Memcpy,
        Conv::Glibc,
        0x13c,
        [BTI_C, 0x8b02_0024],
        0x498e_b2ef_e48b_3dce,
        &[],
    ),
    sig(
        "glibc:memset_generic",
        Routine::Memset,
        Conv::Glibc,
        0x120,
        [BTI_C, 0x4e01_0c20],
        0xd34d_8597_e700_226e,
        &[],
    ),
    sig(
        "glibc:memset_zva64",
        Routine::Memset,
        Conv::Glibc,
        0x110,
        [BTI_C, 0x4e01_0c20],
        0xe934_1efa_de53_fe77,
        &[],
    ),
    sig(
        "glibc:memcmp",
        Routine::Memcmp,
        Conv::Glibc,
        0x1c8,
        [BTI_C, 0xf100_405f],
        0x11d6_4f4b_3785_6c33,
        &[],
    ),
    sig(
        "glibc:strlen_asimd",
        Routine::Strlen,
        Conv::Glibc,
        0x130,
        [BTI_C, 0x9240_2c04],
        0xac32_a149_1115_d22b,
        &[],
    ),
    sig(
        "glibc:strlen_generic",
        Routine::Strlen,
        Conv::Glibc,
        0xa8,
        [BTI_C, 0x927c_ec01],
        0xe492_77ec_b1c5_48f9,
        &[],
    ),
    sig(
        "glibc:strchr",
        Routine::Strchr,
        Conv::Glibc,
        0xac,
        [BTI_C, 0x927c_ec02],
        0x15e5_298f_7cea_d62a,
        &[],
    ),
    sig(
        "glibc:strchrnul",
        Routine::Strchrnul,
        Conv::Glibc,
        0x90,
        [BTI_C, 0x927c_ec02],
        0x88b6_d833_34fe_a987,
        &[],
    ),
    sig(
        "glibc:memchr_generic",
        Routine::Memchr,
        Conv::Glibc,
        0xc4,
        [BTI_C, 0x927c_ec03],
        0x7a24_c35a_6046_d423,
        &[],
    ),
    // Not glibc's strcmp: it returns the difference of two 64-bit windows shifted to the
    // first differing *bit*, whose magnitude depends on the word alignment of its loads.
];

/// The words of a direct branch (`B` or `BL`) and its byte displacement.
fn branch_disp(word: u32) -> Option<i64> {
    if word & 0x7c00_0000 != 0x1400_0000 {
        return None;
    }
    let imm = i64::from(word & 0x03ff_ffff);
    let imm = if imm & 0x0200_0000 != 0 {
        imm - 0x0400_0000
    } else {
        imm
    };
    Some(imm * 4)
}

/// The byte displacement of `B.cond`, `CBZ`/`CBNZ` or `TBZ`/`TBNZ`.
fn cond_branch_disp(word: u32) -> Option<i64> {
    let sext = |value: u32, bits: u32| {
        let value = i64::from(value);
        if value & (1 << (bits - 1)) != 0 {
            value - (1 << bits)
        } else {
            value
        }
    };
    if word & 0xff00_0010 == 0x5400_0000 || word & 0x7e00_0000 == 0x3400_0000 {
        Some(4 * sext((word >> 5) & 0x7ffff, 19))
    } else if word & 0x7e00_0000 == 0x3600_0000 {
        Some(4 * sext((word >> 5) & 0x3fff, 14))
    } else {
        None
    }
}

/// FNV-1a 64 over little-endian words.
pub fn fnv(words: impl IntoIterator<Item = u32>) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

/// Up to four outgoing direct branches: (offset, absolute target), and how many there are.
type Calls = ([(u32, u64); 4], usize);

/// The hash of the `len` bytes at `pc` with outgoing branch offsets cleared, and the outgoing
/// branches.
fn normalised(
    fetch: &mut dyn FnMut(u64) -> Option<u32>,
    pc: u64,
    len: u32,
) -> Option<(u64, Calls)> {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut calls = [(0u32, 0u64); 4];
    let mut ncalls = 0;
    let mut off = 0u32;
    while off < len {
        let mut word = fetch(pc.wrapping_add(u64::from(off)))?;
        if let Some(disp) = branch_disp(word) {
            let target = i64::from(off) + disp;
            if target < 0 || target >= i64::from(len) {
                if ncalls == calls.len() {
                    return None;
                }
                calls[ncalls] = (off, pc.wrapping_add_signed(target));
                ncalls += 1;
                word &= 0xfc00_0000;
            }
        } else if let Some(disp) = cond_branch_disp(word) {
            // A conditional branch out of the routine would run code no signature covers.
            let target = i64::from(off) + disp;
            if target < 0 || target >= i64::from(len) {
                return None;
            }
        }
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        off += 4;
    }
    Some((hash, (calls, ncalls)))
}

fn find(fetch: &mut dyn FnMut(u64) -> Option<u32>, pc: u64, depth: u32) -> Option<&'static Sig> {
    let first = fetch(pc)?;
    let mut second = None;
    for sig in SIGS {
        if sig.head[0] != first {
            continue;
        }
        let word = match second {
            Some(word) => word,
            None => {
                let word = fetch(pc.wrapping_add(4))?;
                second = Some(word);
                word
            }
        };
        if sig.head[1] != word {
            continue;
        }
        let Some((hash, (calls, ncalls))) = normalised(fetch, pc, sig.len) else {
            continue;
        };
        if hash != sig.hash || ncalls != sig.calls.len() {
            continue;
        }
        let calls_ok = depth < 2
            && calls[..ncalls]
                .iter()
                .zip(sig.calls)
                .all(|(&(off, target), &(want_off, want))| {
                    off == want_off
                        && find(fetch, target, depth + 1)
                            .is_some_and(|callee| callee.routine == want)
                });
        if calls_ok {
            return Some(sig);
        }
    }
    None
}

/// The routine whose code starts at `pc`, if it is one rox knows exactly.
///
/// `fetch` reads one guest instruction word (`None` when it cannot be read). The common
/// answer, "not a known routine", costs one fetch and a scan of the table's first words.
pub fn recognise(pc: u64, fetch: &mut dyn FnMut(u64) -> Option<u32>) -> Option<Thunk> {
    let sig = find(fetch, pc, 0)?;
    Some(Thunk {
        routine: sig.routine,
        conv: sig.conv,
        span: sig.len,
        name: sig.name,
    })
}
