//! Crypto extension semantics: the AES single-round instructions and the SHA-1/SHA-256
//! compression and message-schedule helpers.
//!
//! These are portable, table-driven reference implementations of the architectural
//! transformations, so every tier (T0 here, the T2 lifter later, the SMT model) shares one
//! definition and no host AES or SHA instructions are required. The AES tables and the
//! MixColumns polynomial are the FIPS-197 constants.
//!
//! Byte and word layout. The AES instructions view a 128-bit register as a 4x4 byte matrix in
//! which byte 4*column + row holds element [row][column]. That makes ShiftRows a rotation of
//! row r left by r and MixColumns a transform of each aligned group of four bytes, which is
//! the layout AES software uses for an in-memory block.
//!
//! The SHA instructions view the register as four 32-bit words, word 0 in bits 31:0 (so a
//! little-endian load of the state array gives the architectural word order). The kernels
//! take and return [u32; 4] in that order.

/// The AES state: 16 bytes addressed as 4*column + row.
pub type AesState = [u8; 16];

/// The AES S-box (FIPS-197 figure 7).
pub const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

/// The inverse AES S-box (FIPS-197 figure 14).
pub const AES_INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

/// Multiplication by x in GF(2^8) modulo the AES polynomial x^8 + x^4 + x^3 + x + 1.
#[inline]
pub const fn aes_xtime(x: u8) -> u8 {
    (x << 1) ^ (((x >> 7) & 1) * 0x1b)
}

/// Multiply a field element by 9, 11, 13 or 14, the InvMixColumns coefficients.
#[inline]
fn gmul(mut x: u8, mut factor: u8) -> u8 {
    let mut product = 0u8;
    let mut i = 0;
    while i < 8 {
        if factor & 1 != 0 {
            product ^= x;
        }
        factor >>= 1;
        x = aes_xtime(x);
        i += 1;
    }
    product
}

/// SubBytes: replace every byte with its S-box entry.
#[inline]
pub fn aes_sub_bytes(state: AesState) -> AesState {
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = AES_SBOX[state[i] as usize];
    }
    out
}

/// InvSubBytes: replace every byte with its inverse S-box entry.
#[inline]
pub fn aes_inv_sub_bytes(state: AesState) -> AesState {
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = AES_INV_SBOX[state[i] as usize];
    }
    out
}

/// ShiftRows: row r is rotated left by r, so byte 4*c + r comes from byte 4*((c+r)%4) + r.
#[inline]
pub fn aes_shift_rows(state: AesState) -> AesState {
    let mut out = [0u8; 16];
    for column in 0..4 {
        for row in 0..4 {
            out[4 * column + row] = state[4 * ((column + row) % 4) + row];
        }
    }
    out
}

/// InvShiftRows: the inverse of aes_shift_rows.
#[inline]
pub fn aes_inv_shift_rows(state: AesState) -> AesState {
    let mut out = [0u8; 16];
    for column in 0..4 {
        for row in 0..4 {
            out[4 * column + row] = state[4 * ((column + 4 - row) % 4) + row];
        }
    }
    out
}

/// MixColumns: multiply every column by the fixed polynomial 3x^3 + x^2 + x + 2.
#[inline]
pub fn aes_mix_columns(state: AesState) -> AesState {
    let mut out = [0u8; 16];
    for column in 0..4 {
        let a0 = state[4 * column];
        let a1 = state[4 * column + 1];
        let a2 = state[4 * column + 2];
        let a3 = state[4 * column + 3];
        out[4 * column] = aes_xtime(a0) ^ aes_xtime(a1) ^ a1 ^ a2 ^ a3;
        out[4 * column + 1] = a0 ^ aes_xtime(a1) ^ aes_xtime(a2) ^ a2 ^ a3;
        out[4 * column + 2] = a0 ^ a1 ^ aes_xtime(a2) ^ aes_xtime(a3) ^ a3;
        out[4 * column + 3] = aes_xtime(a0) ^ a0 ^ a1 ^ a2 ^ aes_xtime(a3);
    }
    out
}

/// InvMixColumns: multiply every column by 11x^3 + 13x^2 + 9x + 14.
#[inline]
pub fn aes_inv_mix_columns(state: AesState) -> AesState {
    let mut out = [0u8; 16];
    for column in 0..4 {
        let a0 = state[4 * column];
        let a1 = state[4 * column + 1];
        let a2 = state[4 * column + 2];
        let a3 = state[4 * column + 3];
        out[4 * column] = gmul(a0, 14) ^ gmul(a1, 11) ^ gmul(a2, 13) ^ gmul(a3, 9);
        out[4 * column + 1] = gmul(a0, 9) ^ gmul(a1, 14) ^ gmul(a2, 11) ^ gmul(a3, 13);
        out[4 * column + 2] = gmul(a0, 13) ^ gmul(a1, 9) ^ gmul(a2, 14) ^ gmul(a3, 11);
        out[4 * column + 3] = gmul(a0, 11) ^ gmul(a1, 13) ^ gmul(a2, 9) ^ gmul(a3, 14);
    }
    out
}

/// AESE: AddRoundKey (architecturally first), then SubBytes and ShiftRows.
#[inline]
pub fn aese(state: AesState, key: AesState) -> AesState {
    let mut mixed = [0u8; 16];
    for i in 0..16 {
        mixed[i] = state[i] ^ key[i];
    }
    aes_shift_rows(aes_sub_bytes(mixed))
}

/// AESD: AddRoundKey (first), then InvSubBytes and InvShiftRows.
#[inline]
pub fn aesd(state: AesState, key: AesState) -> AesState {
    let mut mixed = [0u8; 16];
    for i in 0..16 {
        mixed[i] = state[i] ^ key[i];
    }
    aes_inv_shift_rows(aes_inv_sub_bytes(mixed))
}

/// AESMC: MixColumns.
#[inline]
pub fn aesmc(state: AesState) -> AesState {
    aes_mix_columns(state)
}

/// AESIMC: InvMixColumns.
#[inline]
pub fn aesimc(state: AesState) -> AesState {
    aes_inv_mix_columns(state)
}

// ---------------------------------------------------------------------------
// SHA-1
// ---------------------------------------------------------------------------

/// The SHA-1 boolean function a compression group uses, selected by the instruction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sha1Function {
    /// SHA1C: Ch(b, c, d).
    Choose,
    /// SHA1P: b XOR c XOR d.
    Parity,
    /// SHA1M: Maj(b, c, d).
    Majority,
}

/// Ch(x, y, z), written in the branch-free form the architecture specifies.
#[inline]
fn choose(x: u32, y: u32, z: u32) -> u32 {
    (x & (y ^ z)) ^ z
}

/// Maj(x, y, z).
#[inline]
fn majority(x: u32, y: u32, z: u32) -> u32 {
    (x & y) | ((x | y) & z)
}

/// SHA-1 group of four rounds (SHA1C/SHA1P/SHA1M).
///
/// state is {a, b, c, d} with a in word 0, e is the fifth state word and message holds the
/// four message words. The round constant K is *not* part of the instruction: software adds it
/// to the message words, so the same SHA1P encoding serves both K = 0x6ED9EBA1 and
/// K = 0xCA62C1D6.
///
/// Returns the new {a, b, c, d} and the new e. The instruction itself only writes Vd; the fifth
/// state word after the four rounds is an internal value that software tracks itself, and it is
/// exactly SHA1H of the old a (the e register ends up holding ROR 2 of the group's a input).
#[inline]
pub fn sha1_rounds(
    state: [u32; 4],
    e: u32,
    message: [u32; 4],
    function: Sha1Function,
) -> ([u32; 4], u32) {
    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = e;
    for word in message {
        let f = match function {
            Sha1Function::Choose => choose(b, c, d),
            Sha1Function::Parity => b ^ c ^ d,
            Sha1Function::Majority => majority(b, c, d),
        };
        let t = a
            .rotate_left(5)
            .wrapping_add(f)
            .wrapping_add(e)
            .wrapping_add(word);
        e = d;
        d = c;
        c = b.rotate_left(30);
        b = a;
        a = t;
    }
    ([a, b, c, d], e)
}

/// SHA1H: the fixed rotate, ROR 2 of the low word (ROTL 30, the SHA-1 B rotate).
#[inline]
pub fn sha1_h(value: u32) -> u32 {
    value.rotate_right(2)
}

/// SHA1SU0: three-term message-schedule XOR over the previous 16 words.
#[inline]
pub fn sha1_su0(d: [u32; 4], n: [u32; 4], m: [u32; 4]) -> [u32; 4] {
    [
        d[0] ^ d[2] ^ m[0],
        d[1] ^ d[3] ^ m[1],
        n[0] ^ d[2] ^ m[2],
        n[1] ^ d[3] ^ m[3],
    ]
}

/// SHA1SU1: the final rotate-1 step of the SHA-1 message schedule.
#[inline]
pub fn sha1_su1(d: [u32; 4], n: [u32; 4]) -> [u32; 4] {
    let d0 = (d[0] ^ n[1]).rotate_left(1);
    let d1 = (d[1] ^ n[2]).rotate_left(1);
    let d2 = (d[2] ^ n[3]).rotate_left(1);
    let d3 = (d[3] ^ d0).rotate_left(1);
    [d0, d1, d2, d3]
}

// ---------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------

/// Sigma0(x), the SHA-256 upper-case sigma with rotations 2, 13 and 22.
#[inline]
fn sha256_big_sigma0(x: u32) -> u32 {
    x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22)
}

/// Sigma1(x), the SHA-256 upper-case sigma with rotations 6, 11 and 25.
#[inline]
fn sha256_big_sigma1(x: u32) -> u32 {
    x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25)
}

/// sigma0(x), the SHA-256 lower-case sigma with rotations 7, 18 and a shift of 3.
#[inline]
fn sha256_small_sigma0(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}

/// sigma1(x), the SHA-256 lower-case sigma with rotations 17, 19 and a shift of 10.
#[inline]
fn sha256_small_sigma1(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

/// SHA256H: four rounds over {a, b, c, d}, returning the new {a, b, c, d}.
///
/// efgh is the second half of the working state and message holds four message words with the
/// round constants already added, so the instruction itself adds no K.
#[inline]
pub fn sha256_h(abcd: [u32; 4], efgh: [u32; 4], message: [u32; 4]) -> [u32; 4] {
    let mut d = abcd;
    let mut n = efgh;
    for word in message {
        let t = choose(n[0], n[1], n[2])
            .wrapping_add(n[3])
            .wrapping_add(sha256_big_sigma1(n[0]))
            .wrapping_add(word);
        let new_e = d[3].wrapping_add(t);
        let new_a = t
            .wrapping_add(majority(d[0], d[1], d[2]))
            .wrapping_add(sha256_big_sigma0(d[0]));
        n = [new_e, n[0], n[1], n[2]];
        d = [new_a, d[0], d[1], d[2]];
    }
    d
}

/// SHA256H2: four rounds over {e, f, g, h}, returning the new {e, f, g, h}.
///
/// The first half of the working state {a, b, c, d} is read from abcd and consumed in reverse
/// word order, one word per round: the new e is old d + T1, then old c + T1, and so on.
#[inline]
pub fn sha256_h2(efgh: [u32; 4], abcd: [u32; 4], message: [u32; 4]) -> [u32; 4] {
    let mut d = efgh;
    for (i, word) in message.into_iter().enumerate() {
        let t = choose(d[0], d[1], d[2])
            .wrapping_add(d[3])
            .wrapping_add(sha256_big_sigma1(d[0]))
            .wrapping_add(word);
        let new_e = abcd[3 - i].wrapping_add(t);
        d = [new_e, d[0], d[1], d[2]];
    }
    d
}

/// SHA256SU0: first message-schedule step, adding sigma0 of the following words.
#[inline]
pub fn sha256_su0(d: [u32; 4], m: [u32; 4]) -> [u32; 4] {
    [
        d[0].wrapping_add(sha256_small_sigma0(d[1])),
        d[1].wrapping_add(sha256_small_sigma0(d[2])),
        d[2].wrapping_add(sha256_small_sigma0(d[3])),
        d[3].wrapping_add(sha256_small_sigma0(m[0])),
    ]
}

/// SHA256SU1: second message-schedule step.
#[inline]
pub fn sha256_su1(d: [u32; 4], n: [u32; 4], m: [u32; 4]) -> [u32; 4] {
    let d0 = d[0]
        .wrapping_add(sha256_small_sigma1(m[2]))
        .wrapping_add(n[1]);
    let d1 = d[1]
        .wrapping_add(sha256_small_sigma1(m[3]))
        .wrapping_add(n[2]);
    let d2 = d[2]
        .wrapping_add(sha256_small_sigma1(d0))
        .wrapping_add(n[3]);
    let d3 = d[3]
        .wrapping_add(sha256_small_sigma1(d1))
        .wrapping_add(m[0]);
    [d0, d1, d2, d3]
}

/// Carry-less product of two 64-bit polynomials.
///
/// Bit i of an operand is the coefficient of x^i, so the returned 128-bit value is
/// sum over the set bits i of `b` of `a << i`, with all additions being xor. This is the
/// portable definition behind PMULL/PMULL2; no host CLMUL instruction is required.
#[inline]
pub fn clmul64(a: u64, b: u64) -> u128 {
    let mut multiplicand = a as u128;
    let mut multiplier = b;
    let mut product = 0u128;
    while multiplier != 0 {
        if multiplier & 1 != 0 {
            product ^= multiplicand;
        }
        multiplicand <<= 1;
        multiplier >>= 1;
    }
    product
}

/// PMULL/PMULL2 1D: multiply one doubleword lane of each operand, producing 128 bits.
///
/// The result is the carry-less product with its low half in lane 0 and its high half in lane
/// 1, which is exactly how the architectural register holds a 128-bit integer. `upper`
/// selects lane 1 (PMULL2) instead of lane 0 (PMULL) of both source operands.
#[inline]
pub fn pmull_1d(vn: u128, vm: u128, upper: bool) -> u128 {
    let shift = if upper { 64 } else { 0 };
    let a = (vn >> shift) as u64;
    let b = (vm >> shift) as u64;
    clmul64(a, b)
}

/// PMULL/PMULL2 8H: eight independent 8x8 -> 16 carry-less products.
///
/// Byte lane i of Vd receives the product of byte lane i of the two source operands. With
/// `upper` set (PMULL2 Vd.8H) the sources are bytes 8..16 instead of bytes 0..8.
#[inline]
pub fn pmull_8h(vn: u128, vm: u128, upper: bool) -> u128 {
    let shift = if upper { 64 } else { 0 };
    let a = vn >> shift;
    let b = vm >> shift;
    let mut result = 0u128;
    for i in 0..8 {
        let byte = 8 * i;
        let product = clmul64(((a >> byte) & 0xff) as u64, ((b >> byte) & 0xff) as u64);
        result |= (product & 0xffff) << (16 * i);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    const K256: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn nibble(c: u8) -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("bad hex digit"),
        }
    }

    /// Decode 32 hex digits into the 16 bytes the AES instructions operate on.
    fn hex_state(text: &str) -> AesState {
        let text = text.as_bytes();
        assert_eq!(text.len(), 32);
        let mut out = [0u8; 16];
        for i in 0..16 {
            out[i] = (nibble(text[2 * i]) << 4) | nibble(text[2 * i + 1]);
        }
        out
    }

    /// Decode 32 hex digits as four little-endian SHA words.
    fn hex_words(text: &str) -> [u32; 4] {
        let bytes = hex_state(text);
        [
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        ]
    }

    fn assert_hex(bytes: &[u8], expected: &str) {
        assert_eq!(bytes.len() * 2, expected.len());
        let expected = expected.as_bytes();
        for (i, byte) in bytes.iter().enumerate() {
            assert_eq!(
                *byte,
                (nibble(expected[2 * i]) << 4) | nibble(expected[2 * i + 1]),
                "byte {i} differs"
            );
        }
    }

    fn xor16(a: AesState, b: AesState) -> AesState {
        let mut out = [0u8; 16];
        for i in 0..16 {
            out[i] = a[i] ^ b[i];
        }
        out
    }

    /// FIPS-197 AES-128 key expansion: 11 round keys of 16 bytes.
    fn aes128_schedule(key: AesState) -> [[u8; 16]; 11] {
        const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];
        let mut keys = [[0u8; 16]; 11];
        keys[0] = key;
        for round in 0..10 {
            let previous = keys[round];
            let rotated = [previous[13], previous[14], previous[15], previous[12]];
            let temp = [
                AES_SBOX[rotated[0] as usize] ^ RCON[round],
                AES_SBOX[rotated[1] as usize],
                AES_SBOX[rotated[2] as usize],
                AES_SBOX[rotated[3] as usize],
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

    /// The canonical Arm AES-128 encryption sequence: the first AESE xors rk0 as part of the
    /// instruction, nine AESE/AESMC pairs use rk0..rk8, AESE uses rk9 and a final eor rk10.
    fn aes128_encrypt(plain: AesState, keys: &[[u8; 16]; 11]) -> AesState {
        let mut state = plain;
        for key in keys.iter().take(9) {
            state = aesmc(aese(state, *key));
        }
        state = aese(state, keys[9]);
        xor16(state, keys[10])
    }

    /// The inverse of aes128_encrypt. AESD applies AddRoundKey before InvSubBytes, so the
    /// inverse cipher's key xor is a separate step: ISR(ISB(y)) ^ k is aesd(y, 0) ^ k.
    fn aes128_decrypt(cipher: AesState, keys: &[[u8; 16]; 11]) -> AesState {
        let zero = [0u8; 16];
        let mut state = xor16(cipher, keys[10]);
        state = xor16(aesd(state, zero), keys[9]);
        for round in (0..9).rev() {
            state = xor16(aesd(aesimc(state), zero), keys[round]);
        }
        state
    }

    #[test]
    fn aes_sbox_is_a_permutation_with_known_entries() {
        assert_eq!(AES_SBOX[0x00], 0x63);
        assert_eq!(AES_SBOX[0x01], 0x7c);
        assert_eq!(AES_SBOX[0x53], 0xed);
        assert_eq!(AES_INV_SBOX[0xed], 0x53);
        assert_eq!(AES_INV_SBOX[0x00], 0x52);
        let mut seen = [false; 256];
        for (i, entry) in AES_SBOX.iter().enumerate() {
            let value = *entry as usize;
            assert!(!seen[value], "S-box is not injective");
            seen[value] = true;
            assert_eq!(AES_INV_SBOX[value] as usize, i);
        }
    }

    #[test]
    fn aes_xtime_and_column_transforms_round_trip() {
        assert_eq!(aes_xtime(0x57), 0xae);
        assert_eq!(aes_xtime(0x80), 0x1b);
        assert_eq!(aes_xtime(0xd4), 0xb3);
        let state = [
            0x3f, 0x11, 0x22, 0x33, 0x00, 0xff, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
            0x09, 0x0a,
        ];
        assert_eq!(aes_inv_mix_columns(aes_mix_columns(state)), state);
        assert_eq!(aes_inv_shift_rows(aes_shift_rows(state)), state);
        assert_eq!(aes_inv_sub_bytes(aes_sub_bytes(state)), state);
    }

    #[test]
    fn aes_round_transforms_match_qemu() {
        let pattern = hex_state("000102030405060708090a0b0c0d0e0f");
        let key = hex_state("101112131415161718191a1b1c1d1e1f");
        // aese/aesd on the d0/d1 operand pair and aesmc/aesimc of the byte pattern,
        // captured from qemu-aarch64 -cpu max.
        let d0 = hex_state("11111111222222223333333344444444");
        let d1 = hex_state("55555555666666667777777788888888");
        assert_eq!(aese(d0, d1), hex_state("1b1b1b4b1b1b4b1b1b4b1b1b4b1b1b1b"));
        assert_eq!(aesd(d0, d1), hex_state("86278686868627868686862727868686"));
        // Both operands xor to a constant byte, so the S-box output is uniform and ShiftRows
        // is invisible here; that is what qemu produced for the pattern/key pair.
        assert_eq!(aese(pattern, key), [0xcau8; 16]);
        assert_eq!(
            aesmc(pattern),
            hex_state("02070005060304010a0f080d0e0b0c09")
        );
        assert_eq!(
            aesimc(pattern),
            hex_state("0a0f080d0e0b0c090207000506030401")
        );
        // Zero-key AESE is ShiftRows(SubBytes(state)).
        assert_eq!(
            aese(pattern, [0u8; 16]),
            hex_state("636b6776f201ab7b30d777c5fe7c6f2b")
        );
        // ShiftRows moves row r left by r: byte 4*c + r comes from 4*((c+r)%4) + r.
        assert_eq!(
            aes_shift_rows(pattern),
            hex_state("00050a0f04090e03080d02070c01060b")
        );
    }

    #[test]
    fn aes128_fips197_vector() {
        let plain = hex_state("00112233445566778899aabbccddeeff");
        let key = hex_state("000102030405060708090a0b0c0d0e0f");
        let keys = aes128_schedule(key);
        // FIPS-197 Appendix A.1 round keys 1 and 10.
        assert_eq!(keys[1], hex_state("d6aa74fdd2af72fadaa678f1d6ab76fe"));
        assert_eq!(keys[10], hex_state("13111d7fe3944a17f307a78b4d2b30c5"));
        let cipher = aes128_encrypt(plain, &keys);
        // FIPS-197 Appendix B/C: AES-128 of this block under this key.
        assert_eq!(cipher, hex_state("69c4e0d86a7b0430d8cdb78070b4c55a"));
        assert_eq!(aes128_decrypt(cipher, &keys), plain);
        // AESE and AESD are inverses only for a zero key, because both xor the key before the
        // (inverse) S-box.
        assert_eq!(aesd(aese(plain, [0u8; 16]), [0u8; 16]), plain);
    }

    #[test]
    fn sha1_schedule_and_round_instructions_match_qemu() {
        let d = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];
        let n = [0x5555_5555, 0x6666_6666, 0x7777_7777, 0x8888_8888];
        let m = [0x9999_9999, 0xaaaa_aaaa, 0xbbbb_bbbb, 0xcccc_cccc];
        // The QEMU capture for SHA1C ran with the state left in d1 by the preceding AESIMC,
        // so its Vd is d1; SHA1P/SHA1M used d0. All four use the same e and message words.
        let (state, next_e) = sha1_rounds(n, n[0], m, Sha1Function::Choose);
        assert_eq!(state, hex_words("6cecedee1d2b3333cddddd9d212222a2"));
        assert_eq!(next_e, sha1_h(n[0]));
        let (state, next_e) = sha1_rounds(d, n[0], m, Sha1Function::Parity);
        assert_eq!(state, hex_words("5955dd9d236266669199991999999959"));
        assert_eq!(next_e, sha1_h(d[0]));
        let (state, _) = sha1_rounds(d, n[0], m, Sha1Function::Majority);
        assert_eq!(state, hex_words("ef8c10119ab7bbbb91999959cccccc8c"));
        assert_eq!(
            sha1_su0(d, n, m),
            hex_words("bbbbbbbbccccccccddddddddeeeeeeee")
        );
        assert_eq!(
            sha1_su1(d, n),
            hex_words("eeeeeeeeaaaaaaaa7777777755555555")
        );
        // SHA1H is ROR 2: qemu turns 0x03020100 into 0x00c08040.
        assert_eq!(sha1_h(0x0302_0100), 0x00c0_8040);
        assert_eq!(sha1_h(0x5555_5555), 0x5555_5555);
    }

    #[test]
    fn sha256_round_instructions_match_qemu() {
        let d = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];
        let n = [0x5555_5555, 0x6666_6666, 0x7777_7777, 0x8888_8888];
        let m = [0x9999_9999, 0xaaaa_aaaa, 0xbbbb_bbbb, 0xcccc_cccc];
        assert_eq!(
            sha256_h(d, n, m),
            hex_words("b78646a29425641d2649d29997999999")
        );
        assert_eq!(
            sha256_h2(d, n, m),
            hex_words("e0a55ce149659390efef2ee775777777")
        );
        assert_eq!(
            sha256_su0(d, n),
            hex_words("999999d9eeeeeece444444c499999939")
        );
        assert_eq!(
            sha256_su1(d, n, m),
            hex_words("bbbbfb2165666699e7455e66e303b6dd")
        );
    }

    /// One padded message of up to 111 bytes, as one or two 64-byte blocks.
    fn padded(message: &[u8]) -> ([u8; 128], usize) {
        assert!(message.len() < 112);
        let mut block = [0u8; 128];
        block[..message.len()].copy_from_slice(message);
        block[message.len()] = 0x80;
        let total = if message.len() + 9 <= 64 { 64 } else { 128 };
        block[total - 8..total].copy_from_slice(&((message.len() as u64) * 8).to_be_bytes());
        (block, total)
    }

    fn block_words(block: &[u8], at: usize) -> [u32; 16] {
        let mut words = [0u32; 16];
        for (i, word) in words.iter_mut().enumerate() {
            let b = at + 4 * i;
            *word = u32::from_be_bytes([block[b], block[b + 1], block[b + 2], block[b + 3]]);
        }
        words
    }

    /// SHA-1 driven by the SHA1C/P/M and SHA1SU0/SU1 instruction semantics.
    fn sha1_digest(message: &[u8]) -> [u8; 20] {
        let (block, total) = padded(message);
        let mut h = [
            0x6745_2301u32,
            0xefcd_ab89,
            0x98ba_dcfe,
            0x1032_5476,
            0xc3d2_e1f0,
        ];
        for chunk in 0..total / 64 {
            let mut working = [h[0], h[1], h[2], h[3]];
            let mut e = h[4];
            let first = block_words(&block, chunk * 64);
            let mut w = [0u32; 80];
            w[..16].copy_from_slice(&first);
            for i in (16..80).step_by(4) {
                let d = [w[i - 16], w[i - 15], w[i - 14], w[i - 13]];
                let n = [w[i - 12], w[i - 11], w[i - 10], w[i - 9]];
                let m = [w[i - 8], w[i - 7], w[i - 6], w[i - 5]];
                let o = [w[i - 4], w[i - 3], w[i - 2], w[i - 1]];
                let scheduled = sha1_su1(sha1_su0(d, n, m), o);
                w[i..i + 4].copy_from_slice(&scheduled);
            }
            for group in 0..20 {
                let (function, constant) = match group {
                    0..=4 => (Sha1Function::Choose, 0x5a82_7999u32),
                    5..=9 => (Sha1Function::Parity, 0x6ed9_eba1),
                    10..=14 => (Sha1Function::Majority, 0x8f1b_bcdc),
                    _ => (Sha1Function::Parity, 0xca62_c1d6),
                };
                let mut words = [0u32; 4];
                for j in 0..4 {
                    words[j] = w[4 * group + j].wrapping_add(constant);
                }
                let (next, next_e) = sha1_rounds(working, e, words, function);
                working = next;
                e = next_e;
            }
            for i in 0..4 {
                h[i] = h[i].wrapping_add(working[i]);
            }
            h[4] = h[4].wrapping_add(e);
        }
        let all = [h[0], h[1], h[2], h[3], h[4]];
        let mut out = [0u8; 20];
        for i in 0..5 {
            out[4 * i..4 * i + 4].copy_from_slice(&all[i].to_be_bytes());
        }
        out
    }

    /// SHA-256 driven by the SHA256H/H2 and SHA256SU0/SU1 instruction semantics.
    fn sha256_digest(message: &[u8]) -> [u8; 32] {
        let (block, total) = padded(message);
        let mut h = [
            0x6a09_e667u32,
            0xbb67_ae85,
            0x3c6e_f372,
            0xa54f_f53a,
            0x510e_527f,
            0x9b05_688c,
            0x1f83_d9ab,
            0x5be0_cd19,
        ];
        for chunk in 0..total / 64 {
            let first = block_words(&block, chunk * 64);
            let mut w = [0u32; 64];
            w[..16].copy_from_slice(&first);
            for i in (16..64).step_by(4) {
                let d = [w[i - 16], w[i - 15], w[i - 14], w[i - 13]];
                let n = [w[i - 12], w[i - 11], w[i - 10], w[i - 9]];
                let m = [w[i - 8], w[i - 7], w[i - 6], w[i - 5]];
                let o = [w[i - 4], w[i - 3], w[i - 2], w[i - 1]];
                let scheduled = sha256_su1(sha256_su0(d, n), m, o);
                w[i..i + 4].copy_from_slice(&scheduled);
            }
            let mut abcd = [h[0], h[1], h[2], h[3]];
            let mut efgh = [h[4], h[5], h[6], h[7]];
            for group in 0..16 {
                let mut words = [0u32; 4];
                for j in 0..4 {
                    words[j] = w[4 * group + j].wrapping_add(K256[4 * group + j]);
                }
                let next_efgh = sha256_h2(efgh, abcd, words);
                let next_abcd = sha256_h(abcd, efgh, words);
                abcd = next_abcd;
                efgh = next_efgh;
            }
            h[0] = h[0].wrapping_add(abcd[0]);
            h[1] = h[1].wrapping_add(abcd[1]);
            h[2] = h[2].wrapping_add(abcd[2]);
            h[3] = h[3].wrapping_add(abcd[3]);
            h[4] = h[4].wrapping_add(efgh[0]);
            h[5] = h[5].wrapping_add(efgh[1]);
            h[6] = h[6].wrapping_add(efgh[2]);
            h[7] = h[7].wrapping_add(efgh[3]);
        }
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
        }
        out
    }

    #[test]
    fn sha1_known_answer_vectors() {
        assert_hex(
            &sha1_digest(b"abc"),
            "a9993e364706816aba3e25717850c26c9cd0d89d",
        );
        assert_hex(
            &sha1_digest(b""),
            "da39a3ee5e6b4b0d3255bfef95601890afd80709",
        );
        // 100 bytes: two blocks, so the second block's schedule runs too.
        assert_hex(
            &sha1_digest(&[b'a'; 100]),
            "7f9000257a4918d7072655ea468540cdcbd42e0c",
        );
    }

    #[test]
    fn sha256_known_answer_vectors() {
        assert_hex(
            &sha256_digest(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        );
        assert_hex(
            &sha256_digest(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        );
        assert_hex(
            &sha256_digest(&[b'a'; 100]),
            "2816597888e4a0d3a36b82b83316ab32680eb8f00f8cd3b904d681246d285a0e",
        );
    }

    #[test]
    fn clmul64_matches_the_polynomial_definition() {
        // x^63 * x^63 = x^126, i.e. bit 126 of the 128-bit product.
        assert_eq!(
            clmul64(0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
            0x4000_0000_0000_0000_0000_0000_0000_0000
        );
        // The all-ones square has every even coefficient set.
        assert_eq!(
            clmul64(u64::MAX, u64::MAX),
            0x5555_5555_5555_5555_5555_5555_5555_5555
        );
        // A mixed vector generated from the bitwise definition and confirmed against qemu.
        assert_eq!(
            clmul64(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210),
            0x00e0_38d8_6888_50b0_40a0_7898_28c8_10f0
        );
        // Algebraic identities the definition implies.
        for a in [0u64, 1, 0x8000_0000_0000_0000, 0xdead_beef_cafe_babe] {
            assert_eq!(clmul64(a, 0), 0);
            assert_eq!(clmul64(a, 1), a as u128);
            assert_eq!(clmul64(a, a), clmul64(a, a));
        }
        assert_eq!(
            clmul64(0xdead_beef_cafe_babe, 0x0123_4567_89ab_cdef),
            clmul64(0x0123_4567_89ab_cdef, 0xdead_beef_cafe_babe)
        );
    }

    #[test]
    fn pmull_1d_selects_the_requested_lane() {
        // Lane 0 = 0x0123456789abcdef, lane 1 = 0xdeadbeefcafebabe.
        let vn = 0xdead_beef_cafe_babe_0123_4567_89ab_cdefu128;
        // Lane 0 = 0xfedcba9876543210, lane 1 = 0x1111222233334444.
        let vm = 0x1111_2222_3333_4444_fedc_ba98_7654_3210u128;
        assert_eq!(
            pmull_1d(vn, vm, false),
            0x00e0_38d8_6888_50b0_40a0_7898_28c8_10f0
        );
        assert_eq!(
            pmull_1d(vn, vm, true),
            0x0d39_5854_d071_0467_6255_0369_11f3_3d78
        );
    }

    #[test]
    fn pmull_8h_multiplies_every_byte_lane() {
        let vn = u128::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
        let vm = u128::from_le_bytes([
            0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d,
            0x1e, 0x1f,
        ]);
        // qemu-aarch64 -cpu max: lane 0 first, each product 8x8 -> 16 bits.
        assert_eq!(
            pmull_8h(vn, vm, false),
            0x0065_0074_0041_0050_0035_0024_0011_0000
        );
        assert_eq!(
            pmull_8h(vn, vm, true),
            0x00a5_00b4_0081_0090_00f5_00e4_00d1_00c0
        );
    }
}
