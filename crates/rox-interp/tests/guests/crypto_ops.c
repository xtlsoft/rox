// Freestanding AES/SHA-1/SHA-256 fixture for the T0 differential test.
//
// Built with -nostdlib like the other e2e guests, so it exercises only rox-interp: there is no
// glibc startup. Every crypto instruction is reached through the Arm ACLE intrinsics, which map
// one-to-one onto AESE/AESD/AESMC/AESIMC, SHA1C/P/M/H/SU0/SU1 and SHA256H/H2/SU0/SU1. The
// program prints deterministic hex lines (the AES-128 FIPS-197 ciphertext and the round trip
// back to plaintext, the SHA-1 and SHA-256 known answers for "abc", and one probe per
// instruction on fixed patterns) so the differential test can require byte-identical output
// from qemu-aarch64 -cpu max and from T0.
#include <arm_neon.h>
#include <stdint.h>

typedef long i64;
typedef unsigned long u64;

static i64 sys_call3(i64 nr, i64 a, i64 b, i64 c) {
    register i64 x8 __asm__("x8") = nr;
    register i64 x0 __asm__("x0") = a;
    register i64 x1 __asm__("x1") = b;
    register i64 x2 __asm__("x2") = c;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}

static void sys_exit(i64 code) {
    register i64 x8 __asm__("x8") = 93;
    register i64 x0 __asm__("x0") = code;
    __asm__ volatile("svc #0" : : "r"(x8), "r"(x0) : "memory");
    __builtin_unreachable();
}

void *memset(void *dst, int value, unsigned long n) {
    unsigned char *p = dst;
    while (n--) *p++ = (unsigned char)value;
    return dst;
}

void *memcpy(void *dst, const void *src, unsigned long n) {
    unsigned char *p = dst;
    const unsigned char *q = src;
    while (n--) *p++ = *q++;
    return dst;
}

static char out[4096];
static unsigned out_len;

static void emit_char(char ch) {
    if (out_len < sizeof(out)) out[out_len++] = ch;
}

static void emit_text(const char *text) {
    while (*text) emit_char(*text++);
}

static void emit_hex_byte(uint8_t value) {
    static const char hex[] = "0123456789abcdef";
    emit_char(hex[value >> 4]);
    emit_char(hex[value & 0xf]);
}

static void emit_bytes(const uint8_t *bytes, unsigned count) {
    for (unsigned i = 0; i < count; i++) emit_hex_byte(bytes[i]);
    emit_char('\n');
}

static void emit_vec(uint8x16_t value) {
    uint8_t bytes[16];
    vst1q_u8(bytes, value);
    emit_bytes(bytes, 16);
}

static void emit_words(const uint32_t *words, unsigned count) {
    for (unsigned i = 0; i < count; i++) {
        emit_hex_byte((uint8_t)(words[i] >> 24));
        emit_hex_byte((uint8_t)(words[i] >> 16));
        emit_hex_byte((uint8_t)(words[i] >> 8));
        emit_hex_byte((uint8_t)words[i]);
    }
    emit_char('\n');
}

// FIPS-197 Appendix A.1: the AES-128 round keys for key 000102...0f.
static const uint8_t aes_round_keys[176] = {
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
    0xd6, 0xaa, 0x74, 0xfd, 0xd2, 0xaf, 0x72, 0xfa, 0xda, 0xa6, 0x78, 0xf1, 0xd6, 0xab, 0x76, 0xfe,
    0xb6, 0x92, 0xcf, 0x0b, 0x64, 0x3d, 0xbd, 0xf1, 0xbe, 0x9b, 0xc5, 0x00, 0x68, 0x30, 0xb3, 0xfe,
    0xb6, 0xff, 0x74, 0x4e, 0xd2, 0xc2, 0xc9, 0xbf, 0x6c, 0x59, 0x0c, 0xbf, 0x04, 0x69, 0xbf, 0x41,
    0x47, 0xf7, 0xf7, 0xbc, 0x95, 0x35, 0x3e, 0x03, 0xf9, 0x6c, 0x32, 0xbc, 0xfd, 0x05, 0x8d, 0xfd,
    0x3c, 0xaa, 0xa3, 0xe8, 0xa9, 0x9f, 0x9d, 0xeb, 0x50, 0xf3, 0xaf, 0x57, 0xad, 0xf6, 0x22, 0xaa,
    0x5e, 0x39, 0x0f, 0x7d, 0xf7, 0xa6, 0x92, 0x96, 0xa7, 0x55, 0x3d, 0xc1, 0x0a, 0xa3, 0x1f, 0x6b,
    0x14, 0xf9, 0x70, 0x1a, 0xe3, 0x5f, 0xe2, 0x8c, 0x44, 0x0a, 0xdf, 0x4d, 0x4e, 0xa9, 0xc0, 0x26,
    0x47, 0x43, 0x87, 0x35, 0xa4, 0x1c, 0x65, 0xb9, 0xe0, 0x16, 0xba, 0xf4, 0xae, 0xbf, 0x7a, 0xd2,
    0x54, 0x99, 0x32, 0xd1, 0xf0, 0x85, 0x57, 0x68, 0x10, 0x93, 0xed, 0x9c, 0xbe, 0x2c, 0x97, 0x4e,
    0x13, 0x11, 0x1d, 0x7f, 0xe3, 0x94, 0x4a, 0x17, 0xf3, 0x07, 0xa7, 0x8b, 0x4d, 0x2b, 0x30, 0xc5,
};

static const uint8_t aes_plain[16] = {
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
};

// Canonical Arm AES-128 sequence: the first AESE folds in rk0, nine AESE/AESMC pairs cover
// rk0..rk8, AESE applies rk9 and a plain eor applies rk10.
static uint8x16_t aes_encrypt(uint8x16_t block) {
    uint8x16_t v = block;
    for (unsigned round = 0; round < 9; round++) {
        v = vaesmcq_u8(vaeseq_u8(v, vld1q_u8(aes_round_keys + 16 * round)));
    }
    v = vaeseq_u8(v, vld1q_u8(aes_round_keys + 16 * 9));
    return veorq_u8(v, vld1q_u8(aes_round_keys + 16 * 10));
}

// The inverse. AESD xors its key before InvSubBytes, so the inverse-cipher key xor is a separate
// step: ISR(ISB(y)) ^ k is aesd(y, 0) ^ k, and AESIMC runs before AESD.
static uint8x16_t aes_decrypt(uint8x16_t block) {
    const uint8x16_t zero = vdupq_n_u8(0);
    uint8x16_t v = veorq_u8(block, vld1q_u8(aes_round_keys + 16 * 10));
    v = veorq_u8(vaesdq_u8(v, zero), vld1q_u8(aes_round_keys + 16 * 9));
    for (int round = 8; round >= 0; round--) {
        v = vaesimcq_u8(v);
        v = vaesdq_u8(v, zero);
        v = veorq_u8(v, vld1q_u8(aes_round_keys + 16 * round));
    }
    return v;
}

static const uint32_t sha1_iv[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
static const uint32_t sha256_iv[8] = {
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
};
static const uint32_t sha256_k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

// Pad b"abc" into one 64-byte block.
static void abc_block(uint8_t block[64]) {
    memset(block, 0, 64);
    block[0] = 'a';
    block[1] = 'b';
    block[2] = 'c';
    block[3] = 0x80;
    block[56] = 0;
    block[57] = 0;
    block[58] = 0;
    block[59] = 0;
    block[60] = 0;
    block[61] = 0;
    block[62] = 0;
    block[63] = 24;
}

static void run_sha1(void) {
    uint8_t block[64];
    abc_block(block);
    uint32x4_t w[20];
    for (unsigned i = 0; i < 4; i++) {
        uint32_t words[4];
        for (unsigned j = 0; j < 4; j++) {
            const uint8_t *p = block + 16 * i + 4 * j;
            words[j] = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) |
                       (uint32_t)p[3];
        }
        w[i] = vld1q_u32(words);
    }
    for (unsigned k = 0; k < 16; k++) {
        w[k + 4] = vsha1su1q_u32(vsha1su0q_u32(w[k], w[k + 1], w[k + 2]), w[k + 3]);
    }
    uint32x4_t abcd = vld1q_u32(sha1_iv);
    uint32_t e = 0xc3d2e1f0;
    for (unsigned group = 0; group < 20; group++) {
        const uint32_t constant = group < 5    ? 0x5a827999u
                                  : group < 10 ? 0x6ed9eba1u
                                  : group < 15 ? 0x8f1bbcdcu
                                               : 0xca62c1d6u;
        const uint32x4_t wk = vaddq_u32(w[group], vdupq_n_u32(constant));
        const uint32_t a = vgetq_lane_u32(abcd, 0);
        if (group < 5) {
            abcd = vsha1cq_u32(abcd, e, wk);
        } else if (group < 10) {
            abcd = vsha1pq_u32(abcd, e, wk);
        } else if (group < 15) {
            abcd = vsha1mq_u32(abcd, e, wk);
        } else {
            abcd = vsha1pq_u32(abcd, e, wk);
        }
        // SHA1H: the fifth state word after each group is ROR 2 of the group's a input.
        e = vsha1h_u32(a);
    }
    uint32_t state[4];
    vst1q_u32(state, abcd);
    uint32_t digest[5];
    for (unsigned i = 0; i < 4; i++) digest[i] = state[i] + sha1_iv[i];
    digest[4] = e + 0xc3d2e1f0;
    emit_text("sha1_abc ");
    emit_words(digest, 5);
}

static void run_sha256(void) {
    uint8_t block[64];
    abc_block(block);
    uint32x4_t w[16];
    for (unsigned i = 0; i < 4; i++) {
        uint32_t words[4];
        for (unsigned j = 0; j < 4; j++) {
            const uint8_t *p = block + 16 * i + 4 * j;
            words[j] = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) |
                       (uint32_t)p[3];
        }
        w[i] = vld1q_u32(words);
    }
    for (unsigned k = 0; k < 12; k++) {
        w[k + 4] = vsha256su1q_u32(vsha256su0q_u32(w[k], w[k + 1]), w[k + 2], w[k + 3]);
    }
    uint32x4_t abcd = vld1q_u32(sha256_iv);
    uint32x4_t efgh = vld1q_u32(sha256_iv + 4);
    for (unsigned group = 0; group < 16; group++) {
        const uint32x4_t wk = vaddq_u32(w[group], vld1q_u32(sha256_k + 4 * group));
        const uint32x4_t saved = abcd;
        abcd = vsha256hq_u32(abcd, efgh, wk);
        efgh = vsha256h2q_u32(efgh, saved, wk);
    }
    uint32_t first[4];
    uint32_t second[4];
    vst1q_u32(first, abcd);
    vst1q_u32(second, efgh);
    uint32_t digest[8];
    for (unsigned i = 0; i < 4; i++) {
        digest[i] = first[i] + sha256_iv[i];
        digest[4 + i] = second[i] + sha256_iv[4 + i];
    }
    emit_text("sha256_abc ");
    emit_words(digest, 8);
}

// Fixed patterns for the per-instruction probes: each 32-bit word is a constant byte, so a
// wrong ShiftRows or lane order shows up immediately.
static const uint8_t probe_a[16] = {
    0x11, 0x11, 0x11, 0x11, 0x22, 0x22, 0x22, 0x22,
    0x33, 0x33, 0x33, 0x33, 0x44, 0x44, 0x44, 0x44,
};
static const uint8_t probe_b[16] = {
    0x55, 0x55, 0x55, 0x55, 0x66, 0x66, 0x66, 0x66,
    0x77, 0x77, 0x77, 0x77, 0x88, 0x88, 0x88, 0x88,
};
static const uint8_t probe_c[16] = {
    0x99, 0x99, 0x99, 0x99, 0xaa, 0xaa, 0xaa, 0xaa,
    0xbb, 0xbb, 0xbb, 0xbb, 0xcc, 0xcc, 0xcc, 0xcc,
};

static void run_probes(void) {
    const uint8x16_t a = vld1q_u8(probe_a);
    const uint8x16_t b = vld1q_u8(probe_b);
    const uint8x16_t c = vld1q_u8(probe_c);

    emit_text("aese ");
    emit_vec(vaeseq_u8(a, b));
    emit_text("aesd ");
    emit_vec(vaesdq_u8(a, b));
    emit_text("aesmc ");
    emit_vec(vaesmcq_u8(a));
    emit_text("aesimc ");
    emit_vec(vaesimcq_u8(a));

    const uint32x4_t va = vreinterpretq_u32_u8(a);
    const uint32x4_t vb = vreinterpretq_u32_u8(b);
    const uint32x4_t vc = vreinterpretq_u32_u8(c);
    const uint32_t e = vgetq_lane_u32(vb, 0);
    emit_text("sha1c ");
    emit_vec(vreinterpretq_u8_u32(vsha1cq_u32(va, e, vc)));
    emit_text("sha1p ");
    emit_vec(vreinterpretq_u8_u32(vsha1pq_u32(va, e, vc)));
    emit_text("sha1m ");
    emit_vec(vreinterpretq_u8_u32(vsha1mq_u32(va, e, vc)));
    emit_text("sha1su0 ");
    emit_vec(vreinterpretq_u8_u32(vsha1su0q_u32(va, vb, vc)));
    // SHA1H writes the whole 128-bit register: word 0 is ROR 2 of the source and words 1..3
    // are cleared. The ACLE intrinsic only returns the scalar, so probe the architectural
    // effect with the instruction itself on a pre-filled register.
    {
        uint32x4_t filled = vdupq_n_u32(0xffffffff);
        uint32x4_t result;
        __asm__ volatile(
            "mov v21.16b, %1.16b\n\t"
            "mov v20.16b, %2.16b\n\t"
            "sha1h s20, s21\n\t"
            "mov %0.16b, v20.16b"
            : "=w"(result)
            : "w"(vb), "w"(filled)
            : "v20", "v21");
        emit_text("sha1h ");
        emit_vec(vreinterpretq_u8_u32(result));
    }
    emit_text("sha1su1 ");
    emit_vec(vreinterpretq_u8_u32(vsha1su1q_u32(va, vb)));
    emit_text("sha256h ");
    emit_vec(vreinterpretq_u8_u32(vsha256hq_u32(va, vb, vc)));
    emit_text("sha256h2 ");
    emit_vec(vreinterpretq_u8_u32(vsha256h2q_u32(va, vb, vc)));
    emit_text("sha256su0 ");
    emit_vec(vreinterpretq_u8_u32(vsha256su0q_u32(va, vb)));
    emit_text("sha256su1 ");
    emit_vec(vreinterpretq_u8_u32(vsha256su1q_u32(va, vb, vc)));
}

// ---------------------------------------------------------------------------
// PMULL/PMULL2 and a GHASH-style loop
// ---------------------------------------------------------------------------

typedef unsigned __int128 u128;

// Carry-less 64x64 -> 128 through the architectural instruction itself.
static u128 clmul64_pmull(uint64_t a, uint64_t b) {
    poly128_t product = vmull_p64((poly64_t)a, (poly64_t)b);
    uint64x2_t lanes = vreinterpretq_u64_p128(product);
    return ((u128)vgetq_lane_u64(lanes, 1) << 64) | (u128)vgetq_lane_u64(lanes, 0);
}

// Reverse the 128-bit string: GHASH is defined in a bit-reflected field, so the reflection
// turns its multiplication into an ordinary carry-less product modulo x^128+x^7+x^2+x+1.
static u128 bitrev128(u128 value) {
    uint8_t bytes[16];
    memcpy(bytes, &value, sizeof(bytes));
    u128 result = 0;
    for (unsigned i = 0; i < 16; i++) {
        uint8_t b = bytes[i];
        b = (uint8_t)(((b & 0xf0) >> 4) | ((b & 0x0f) << 4));
        b = (uint8_t)(((b & 0xcc) >> 2) | ((b & 0x33) << 2));
        b = (uint8_t)(((b & 0xaa) >> 1) | ((b & 0x55) << 1));
        result |= (u128)b << (8 * (15 - i));
    }
    return result;
}

// 128x128 carry-less product (three PMULLs, Karatsuba) reduced modulo
// x^128 + x^7 + x^2 + x + 1.
static u128 clmul128_reduce(u128 a, u128 b) {
    uint64_t a0 = (uint64_t)a;
    uint64_t a1 = (uint64_t)(a >> 64);
    uint64_t b0 = (uint64_t)b;
    uint64_t b1 = (uint64_t)(b >> 64);
    u128 p0 = clmul64_pmull(a0, b0);
    u128 p1 = clmul64_pmull(a1, b1);
    u128 p2 = clmul64_pmull(a0 ^ a1, b0 ^ b1);
    u128 mid = p2 ^ p0 ^ p1;
    u128 lo = p0 ^ (mid << 64);
    u128 hi = p1 ^ (mid >> 64);

    // Fold every coefficient at x^128 and above with x^128 = x^7 + x^2 + x + 1.
    for (int bit = 127; bit >= 0; bit--) {
        if ((hi >> bit) & 1) {
            unsigned k = (unsigned)bit;
            lo ^= (u128)0x87 << k;
            u128 spill = k ? ((u128)0x87 >> (128 - k)) : 0;
            hi ^= ((u128)1 << k) | spill;
        }
    }
    return lo;
}

static u128 ghash_mul(u128 x, u128 y) {
    return bitrev128(clmul128_reduce(bitrev128(x), bitrev128(y)));
}

static u128 load_be128(const uint8_t *p) {
    u128 value = 0;
    for (unsigned i = 0; i < 16; i++) value = (value << 8) | p[i];
    return value;
}

static u128 ghash_blocks(u128 h, const uint8_t *data, unsigned blocks) {
    u128 y = 0;
    for (unsigned i = 0; i < blocks; i++) y = ghash_mul(y ^ load_be128(data + 16 * i), h);
    // Zero AAD, then the ciphertext length in bits in the low half of the length block.
    return ghash_mul(y ^ (u128)(blocks * 16 * 8), h);
}

static void emit_u128_be(u128 value) {
    for (int i = 15; i >= 0; i--) emit_hex_byte((uint8_t)(value >> (8 * i)));
    emit_char('\n');
}

static const uint8_t ghash_h[16] = {
    0x66, 0xe9, 0x4b, 0xd4, 0xef, 0x8a, 0x2c, 0x3b,
    0x88, 0x4c, 0xfa, 0x59, 0xca, 0x34, 0x2b, 0x2e,
};
static const uint8_t ghash_data[32] = {
    0x03, 0x88, 0xda, 0xce, 0x60, 0xb6, 0xa3, 0x92,
    0xf3, 0x28, 0xc2, 0xb9, 0x71, 0xb2, 0xfe, 0x78,
    0xab, 0xaf, 0x11, 0xc6, 0x5a, 0x29, 0x70, 0xb1,
    0x30, 0xab, 0xfe, 0x4d, 0xbf, 0xcf, 0xc9, 0x60,
};

static void run_pmull(void) {
    const uint64_t d_lanes[2] = {0x0123456789abcdefULL, 0xdeadbeefcafebabeULL};
    const uint64_t e_lanes[2] = {0xfedcba9876543210ULL, 0x1111222233334444ULL};
    const uint64x2_t d = vld1q_u64(d_lanes);
    const uint64x2_t e = vld1q_u64(e_lanes);
    uint64_t out64[2];
    vst1q_u64(
        out64, vreinterpretq_u64_p128(vmull_p64((poly64_t)d_lanes[0], (poly64_t)e_lanes[0])));
    emit_text("pmull_d ");
    emit_bytes((const uint8_t *)out64, 16);
    vst1q_u64(out64, vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(d),
                                                          vreinterpretq_p64_u64(e))));
    emit_text("pmull2_d ");
    emit_bytes((const uint8_t *)out64, 16);

    const uint8_t h_lanes[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const uint8_t i_lanes[16] = {0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
                                 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f};
    const uint8x16_t h = vld1q_u8(h_lanes);
    const uint8x16_t i = vld1q_u8(i_lanes);
    uint16_t out16[8];
    vst1q_u16(out16, vreinterpretq_u16_p16(vmull_p8(vreinterpret_p8_u8(vget_low_u8(h)),
                                                    vreinterpret_p8_u8(vget_low_u8(i)))));
    emit_text("pmull_h ");
    emit_bytes((const uint8_t *)out16, 16);
    vst1q_u16(out16, vreinterpretq_u16_p16(
                         vmull_high_p8(vreinterpretq_p8_u8(h), vreinterpretq_p8_u8(i))));
    emit_text("pmull2_h ");
    emit_bytes((const uint8_t *)out16, 16);

    const u128 gh = ghash_blocks(load_be128(ghash_h), ghash_data, 2);
    emit_text("ghash ");
    emit_u128_be(gh);
}

void _start(void) {
    const uint8x16_t plain = vld1q_u8(aes_plain);
    const uint8x16_t cipher = aes_encrypt(plain);
    emit_text("aes128_ct ");
    emit_vec(cipher);
    emit_text("aes128_pt ");
    emit_vec(aes_decrypt(cipher));
    run_sha1();
    run_sha256();
    run_probes();
    run_pmull();
    sys_call3(64, 1, (i64)out, (i64)out_len);
    sys_exit(0);
    __builtin_unreachable();
}
