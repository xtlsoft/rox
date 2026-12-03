//! Execution tests for the crypto extensions.
//!
//! The per-instruction expectations were captured from qemu-aarch64 -cpu max (and are repeated
//! in rox-sem); the AES-128 vector is FIPS-197 Appendix B/C and the digests are the SHA-1 and
//! SHA-256 known answers. The message schedules here are written out directly from FIPS 180-4
//! rather than through the SHA1SU*/SHA256SU* semantics, so a schedule bug cannot hide behind
//! them, and the SHA-256 rounds use the same register assignment as the kernel's sha256-ce code
//! (SHA256H on {a,b,c,d} with a saved copy feeding SHA256H2 on {e,f,g,h}).

use super::*;
use rox_a64::{AesOp, PmullSize, Sha1Op, Sha256Op};
use rox_mem::FlatMemory;

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn new_state() -> CpuState {
    let mut state = CpuState::new();
    state.pc = 0x1000;
    state
}

fn run_op(state: &mut CpuState, mem: &mut FlatMemory, op: Op) {
    let inst = Inst {
        addr: state.pc,
        word: 0,
        op,
    };
    execute(state, mem, &inst).expect("crypto op executes");
}

fn nibble(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("bad hex digit"),
    }
}

/// Decode 32 hex digits into the byte order a 128-bit vector register holds in memory.
fn hex_state(text: &str) -> [u8; 16] {
    let text = text.as_bytes();
    assert_eq!(text.len(), 32);
    let mut bytes = [0u8; 16];
    for i in 0..16 {
        bytes[i] = (nibble(text[2 * i]) << 4) | nibble(text[2 * i + 1]);
    }
    bytes
}

fn words128(words: [u32; 4]) -> u128 {
    let mut bytes = [0u8; 16];
    for (i, word) in words.iter().enumerate() {
        bytes[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
    }
    u128::from_le_bytes(bytes)
}

/// Run one AES instruction with Vd = key (0 when the op ignores it) and Vn = state.
fn aes_inst(
    s: &mut CpuState,
    m: &mut FlatMemory,
    key: [u8; 16],
    operand: [u8; 16],
    op: AesOp,
) -> [u8; 16] {
    s.set_vr(0, u128::from_le_bytes(key));
    s.set_vr(1, u128::from_le_bytes(operand));
    run_op(s, m, Op::Aes { rd: 0, rn: 1, op });
    s.vr(0).to_le_bytes()
}

/// Run one SHA-1 instruction with Vd, Vn and Vm in v0..v2 and return the new Vd.
fn sha1_inst(
    s: &mut CpuState,
    m: &mut FlatMemory,
    vd: [u32; 4],
    vn: [u32; 4],
    vm: [u32; 4],
    op: Sha1Op,
) -> [u32; 4] {
    s.set_vr(0, words128(vd));
    s.set_vr(1, words128(vn));
    s.set_vr(2, words128(vm));
    run_op(
        s,
        m,
        Op::Sha1 {
            rd: 0,
            rn: 1,
            rm: if matches!(op, Sha1Op::H | Sha1Op::Su1) {
                0
            } else {
                2
            },
            op,
        },
    );
    sha_words(s.vr(0))
}

/// Run one SHA-256 instruction with Vd, Vn and Vm in v0..v2 and return the new Vd.
fn sha256_inst(
    s: &mut CpuState,
    m: &mut FlatMemory,
    vd: [u32; 4],
    vn: [u32; 4],
    vm: [u32; 4],
    op: Sha256Op,
) -> [u32; 4] {
    s.set_vr(0, words128(vd));
    s.set_vr(1, words128(vn));
    s.set_vr(2, words128(vm));
    run_op(
        s,
        m,
        Op::Sha256 {
            rd: 0,
            rn: 1,
            rm: if op == Sha256Op::Su0 { 0 } else { 2 },
            op,
        },
    );
    sha_words(s.vr(0))
}

/// Run one PMULL/PMULL2 with Vn and Vm in v1/v2 and return the new Vd (v0).
fn pmull_inst(
    s: &mut CpuState,
    m: &mut FlatMemory,
    vn: u128,
    vm: u128,
    size: PmullSize,
    upper: bool,
) -> u128 {
    s.set_vr(1, vn);
    s.set_vr(2, vm);
    run_op(
        s,
        m,
        Op::Pmull {
            rd: 0,
            rn: 1,
            rm: 2,
            size,
            upper,
        },
    );
    s.vr(0)
}

fn xor_key(state: &mut [u8; 16], key: &[u8; 16]) {
    for i in 0..16 {
        state[i] ^= key[i];
    }
}

#[test]
fn crypto_instructions_match_qemu() {
    let mut s = new_state();
    let mut m = FlatMemory::new(0x1_0000);
    let d0 = hex_state("11111111222222223333333344444444");
    let d1 = hex_state("55555555666666667777777788888888");
    let d0w = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];
    let d1w = [0x5555_5555, 0x6666_6666, 0x7777_7777, 0x8888_8888];
    let d2w = [0x9999_9999, 0xaaaa_aaaa, 0xbbbb_bbbb, 0xcccc_cccc];

    // AES: AESE/AESD read Vd as the round key and Vn as the state. AESMC/AESIMC of d1 is d1
    // because every column of d1 is constant, which is also what qemu returns.
    assert_eq!(
        aes_inst(&mut s, &mut m, d0, d1, AesOp::Ese),
        hex_state("1b1b1b4b1b1b4b1b1b4b1b1b4b1b1b1b")
    );
    assert_eq!(
        aes_inst(&mut s, &mut m, d0, d1, AesOp::Dse),
        hex_state("86278686868627868686862727868686")
    );
    assert_eq!(aes_inst(&mut s, &mut m, d0, d1, AesOp::Mc), d1);
    assert_eq!(aes_inst(&mut s, &mut m, d0, d1, AesOp::Imc), d1);

    // SHA-1: Vd is {a,b,c,d}, the low word of Vn is e and Vm holds the message words. The
    // qemu capture for SHA1C left its Vd in d1, the other two used d0.
    let e = [0x5555_5555, 0, 0, 0];
    assert_eq!(
        sha1_inst(&mut s, &mut m, d1w, e, d2w, Sha1Op::C),
        [0xeeed_ec6c, 0x3333_2b1d, 0x9ddd_ddcd, 0xa222_2221]
    );
    assert_eq!(
        sha1_inst(&mut s, &mut m, d0w, e, d2w, Sha1Op::P),
        [0x9ddd_5559, 0x6666_6223, 0x1999_9991, 0x5999_9999]
    );
    assert_eq!(
        sha1_inst(&mut s, &mut m, d0w, e, d2w, Sha1Op::M),
        [0x1110_8cef, 0xbbbb_b79a, 0x5999_9991, 0x8ccc_cccc]
    );
    assert_eq!(
        sha1_inst(&mut s, &mut m, d0w, d1w, d2w, Sha1Op::Su0),
        [0xbbbb_bbbb, 0xcccc_cccc, 0xdddd_dddd, 0xeeee_eeee]
    );
    assert_eq!(
        sha1_inst(&mut s, &mut m, d0w, d1w, [0; 4], Sha1Op::Su1),
        [0xeeee_eeee, 0xaaaa_aaaa, 0x7777_7777, 0x5555_5555]
    );
    assert_eq!(
        sha1_inst(&mut s, &mut m, d0w, d1w, [0; 4], Sha1Op::H),
        [0x5555_5555, 0, 0, 0]
    );

    // SHA-256: Vd is {a,b,c,d} for SHA256H and {e,f,g,h} for SHA256H2.
    assert_eq!(
        sha256_inst(&mut s, &mut m, d0w, d1w, d2w, Sha256Op::H),
        [0xa246_86b7, 0x1d64_2594, 0x99d2_4926, 0x9999_9997]
    );
    assert_eq!(
        sha256_inst(&mut s, &mut m, d0w, d1w, d2w, Sha256Op::H2),
        [0xe15c_a5e0, 0x9093_6549, 0xe72e_efef, 0x7777_7775]
    );
    assert_eq!(
        sha256_inst(&mut s, &mut m, d0w, d1w, [0; 4], Sha256Op::Su0),
        [0xd999_9999, 0xceee_eeee, 0xc444_4444, 0x3999_9999]
    );
    assert_eq!(
        sha256_inst(&mut s, &mut m, d0w, d1w, d2w, Sha256Op::Su1),
        [0x21fb_bbbb, 0x9966_6665, 0x665e_45e7, 0xddb6_03e3]
    );
}

/// FIPS-197 AES-128 key expansion, used to drive the instruction sequence.
fn aes128_schedule(key: [u8; 16]) -> [[u8; 16]; 11] {
    const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];
    let mut keys = [[0u8; 16]; 11];
    keys[0] = key;
    for round in 0..10 {
        let previous = keys[round];
        let rotated = [previous[13], previous[14], previous[15], previous[12]];
        let temp = [
            sem::AES_SBOX[rotated[0] as usize] ^ RCON[round],
            sem::AES_SBOX[rotated[1] as usize],
            sem::AES_SBOX[rotated[2] as usize],
            sem::AES_SBOX[rotated[3] as usize],
        ];
        let mut next = [0u8; 16];
        for i in 0..4 {
            next[i] = previous[i] ^ temp[i];
        }
        for i in 4..16 {
            next[i] = previous[i] ^ next[i - 4];
        }
        keys[round + 1] = next;
    }
    keys
}

#[test]
fn aes128_fips197_through_instructions() {
    let mut s = new_state();
    let mut m = FlatMemory::new(0x1_0000);
    let plain = hex_state("00112233445566778899aabbccddeeff");
    let key = hex_state("000102030405060708090a0b0c0d0e0f");
    let keys = aes128_schedule(key);

    // The canonical Arm sequence: nine AESE/AESMC pairs with rk0..rk8, AESE with rk9 and a
    // final plain eor with rk10.
    let mut state = plain;
    for key in keys.iter().take(9) {
        state = aes_inst(&mut s, &mut m, *key, state, AesOp::Ese);
        state = aes_inst(&mut s, &mut m, [0u8; 16], state, AesOp::Mc);
    }
    state = aes_inst(&mut s, &mut m, keys[9], state, AesOp::Ese);
    xor_key(&mut state, &keys[10]);
    let cipher = hex_state("69c4e0d86a7b0430d8cdb78070b4c55a");
    assert_eq!(state, cipher);

    // Inverse: AESD with a zero key gives ISR(ISB(y)), so the inverse-cipher key xor is a
    // separate step and AESIMC runs before AESD.
    let mut back = cipher;
    xor_key(&mut back, &keys[10]);
    back = aes_inst(&mut s, &mut m, [0u8; 16], back, AesOp::Dse);
    xor_key(&mut back, &keys[9]);
    for round in (0..9).rev() {
        back = aes_inst(&mut s, &mut m, [0u8; 16], back, AesOp::Imc);
        back = aes_inst(&mut s, &mut m, [0u8; 16], back, AesOp::Dse);
        xor_key(&mut back, &keys[round]);
    }
    assert_eq!(back, plain);
}

/// SHA-1 message schedule straight from FIPS 180-4.
fn sha1_schedule(block: &[u8; 64]) -> [u32; 80] {
    let mut w = [0u32; 80];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    for i in 16..80 {
        w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
    }
    w
}

#[test]
fn sha1_abc_through_instructions() {
    let mut s = new_state();
    let mut m = FlatMemory::new(0x1_0000);
    let mut block = [0u8; 64];
    block[..3].copy_from_slice(b"abc");
    block[3] = 0x80;
    block[56..64].copy_from_slice(&24u64.to_be_bytes());
    let w = sha1_schedule(&block);

    let iv = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let mut state = iv;
    let mut e = 0xc3d2_e1f0u32;
    for group in 0..20 {
        let (op, constant) = match group {
            0..=4 => (Sha1Op::C, 0x5a82_7999u32),
            5..=9 => (Sha1Op::P, 0x6ed9_eba1),
            10..=14 => (Sha1Op::M, 0x8f1b_bcdc),
            _ => (Sha1Op::P, 0xca62_c1d6),
        };
        let mut words = [0u32; 4];
        for j in 0..4 {
            words[j] = w[4 * group + j].wrapping_add(constant);
        }
        let old_a = state[0];
        state = sha1_inst(&mut s, &mut m, state, [e, 0, 0, 0], words, op);
        // The fifth state word after a group is ROR 2 of the group's a input (SHA1H).
        e = old_a.rotate_right(2);
    }
    let mut out = [0u8; 20];
    for i in 0..4 {
        out[4 * i..4 * i + 4].copy_from_slice(&state[i].wrapping_add(iv[i]).to_be_bytes());
    }
    out[16..20].copy_from_slice(&e.wrapping_add(0xc3d2_e1f0).to_be_bytes());
    assert_eq!(
        out,
        [
            0xa9, 0x99, 0x3e, 0x36, 0x47, 0x06, 0x81, 0x6a, 0xba, 0x3e, 0x25, 0x71, 0x78, 0x50,
            0xc2, 0x6c, 0x9c, 0xd0, 0xd8, 0x9d
        ]
    );
}

/// SHA-256 message schedule straight from FIPS 180-4.
fn sha256_schedule(block: &[u8; 64]) -> [u32; 64] {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    w
}

#[test]
fn sha256_abc_through_instructions() {
    let mut s = new_state();
    let mut m = FlatMemory::new(0x1_0000);
    let mut block = [0u8; 64];
    block[..3].copy_from_slice(b"abc");
    block[3] = 0x80;
    block[56..64].copy_from_slice(&24u64.to_be_bytes());
    let w = sha256_schedule(&block);

    let iv = [
        0x6a09_e667u32,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut abcd = [iv[0], iv[1], iv[2], iv[3]];
    let mut efgh = [iv[4], iv[5], iv[6], iv[7]];
    for group in 0..16 {
        let mut words = [0u32; 4];
        for j in 0..4 {
            words[j] = w[4 * group + j].wrapping_add(K256[4 * group + j]);
        }
        let saved = abcd;
        let next_abcd = sha256_inst(&mut s, &mut m, abcd, efgh, words, Sha256Op::H);
        let next_efgh = sha256_inst(&mut s, &mut m, efgh, saved, words, Sha256Op::H2);
        abcd = next_abcd;
        efgh = next_efgh;
    }
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[4 * i..4 * i + 4].copy_from_slice(&abcd[i].wrapping_add(iv[i]).to_be_bytes());
    }
    for i in 0..4 {
        out[16 + 4 * i..16 + 4 * i + 4]
            .copy_from_slice(&efgh[i].wrapping_add(iv[4 + i]).to_be_bytes());
    }
    assert_eq!(
        out,
        [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad
        ]
    );
}

#[test]
fn pmull_matches_qemu() {
    let mut s = new_state();
    let mut m = FlatMemory::new(0x1_0000);
    // Lane 0 / lane 1 pairs chosen so the low and high doubleword forms pick different
    // operands. The expectations were captured from qemu-aarch64 -cpu max.
    let vn = 0xdead_beef_cafe_babe_0123_4567_89ab_cdefu128;
    let vm = 0x1111_2222_3333_4444_fedc_ba98_7654_3210u128;
    assert_eq!(
        pmull_inst(&mut s, &mut m, vn, vm, PmullSize::D, false),
        0x00e0_38d8_6888_50b0_40a0_7898_28c8_10f0
    );
    assert_eq!(
        pmull_inst(&mut s, &mut m, vn, vm, PmullSize::D, true),
        0x0d39_5854_d071_0467_6255_0369_11f3_3d78
    );

    // Byte p * byte q, with the operands' two halves different so PMULL2 must use bytes 8..16.
    let hn = u128::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    let hm = u128::from_le_bytes([
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e,
        0x1f,
    ]);
    assert_eq!(
        pmull_inst(&mut s, &mut m, hn, hm, PmullSize::H, false),
        0x0065_0074_0041_0050_0035_0024_0011_0000
    );
    assert_eq!(
        pmull_inst(&mut s, &mut m, hn, hm, PmullSize::H, true),
        0x00a5_00b4_0081_0090_00f5_00e4_00d1_00c0
    );

    // Vd may alias a source: the instruction must read both operands before writing Vd.
    s.set_vr(1, vn);
    s.set_vr(2, vm);
    run_op(
        &mut s,
        &mut m,
        Op::Pmull {
            rd: 1,
            rn: 1,
            rm: 2,
            size: PmullSize::D,
            upper: false,
        },
    );
    assert_eq!(
        s.vr(1),
        0x00e0_38d8_6888_50b0_40a0_7898_28c8_10f0,
        "reading Vn and Vm before writing Vd"
    );
}

#[test]
fn adjacent_crypto_extensions_execute_their_own_semantics() {
    // SHA-512, SHA-3 and SM3/SM4 decode to their own raw words and execute through the
    // FEAT_SHA512/SHA3/SM3/SM4 path (rox-interp's ext module), never as a lookalike NEON op.
    let mut s = new_state();
    let mut m = FlatMemory::new(0x1_0000);
    s.set_vr(7, 0x1111);
    s.set_vr(8, 0x2222);
    s.set_vr(9, 0x4444);
    // eor3 v6.16b, v7.16b, v8.16b, v9.16b
    let word = 0xCE08_24E6;
    let inst = Inst {
        addr: s.pc,
        word,
        op: rox_a64::decode(word, s.pc, &Persona::baseline()).op,
    };
    execute(&mut s, &mut m, &inst).unwrap();
    assert_eq!(s.vr(6), 0x1111 ^ 0x2222 ^ 0x4444);
}
