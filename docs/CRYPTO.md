# Crypto extensions: AES, SHA-1 and SHA-256

Status: implemented in the T0 path (decoder + semantics + interpreter) and differentially tested
against qemu-aarch64 -cpu max. T1 and T2 do not translate these operations yet and fall back to
T0 per instruction.

Owner: rox-a64 (decode), rox-sem (semantics), rox-interp (T0 execution). No third-party code and
no host AES/SHA intrinsics: the S-box, MixColumns and the SHA kernels are portable Rust tables
and arithmetic in `rox-sem`, so T0, a future T2 lifter and the SMT model share one definition.

## Decoded instructions

Encoding is (value, mask); every word was cross-checked with aarch64-linux-gnu-as 2.42 by
varying all register and immediate fields, and the decode tests sweep the register fields for
each family.

### AES

| Mnemonic | Encoding | Form | Operation |
|---|---|---|---|
| AESE | 0x4E284800, 0xFFFFFC00 | Vd.16B, Vn.16B | Vd = ShiftRows(SubBytes(Vn ^ Vd)) |
| AESD | 0x4E285800, 0xFFFFFC00 | Vd.16B, Vn.16B | Vd = InvShiftRows(InvSubBytes(Vn ^ Vd)) |
| AESMC | 0x4E286800, 0xFFFFFC00 | Vd.16B, Vn.16B | Vd = MixColumns(Vn) |
| AESIMC | 0x4E287800, 0xFFFFFC00 | Vd.16B, Vn.16B | Vd = InvMixColumns(Vn) |

AESE/AESD read Vd as the round key (Q is fixed to 1; the 0x0E28xxxx forms are UNDEFINED).
AESMC/AESIMC read only Vn. The byte at offset `4*column + row` is element [row][column],
ShiftRows rotates row r left by r, and MixColumns uses the FIPS-197 polynomial x^8+x^4+x^3+x+1.

AddRoundKey is architecturally *first* in AESE/AESD, which is what makes the usual Arm sequence
work without explicit xors: AESE with rk0, then nine AESE/AESMC pairs with rk1..rk8, AESE with
rk9, and one plain `eor` with rk10 for AES-128. The inverse cipher round is
ISR(ISB(y)) ^ k, which is AESD(y, #0) followed by the key xor, with AESIMC applied to the state.

### SHA-1

| Mnemonic | Encoding | Form | Operation |
|---|---|---|---|
| SHA1C | 0x5E000000, 0xFFE0FC00 | Qd, Sn, Vm.4S | four rounds with Ch(b,c,d) |
| SHA1P | 0x5E001000, 0xFFE0FC00 | Qd, Sn, Vm.4S | four rounds with b^c^d |
| SHA1M | 0x5E002000, 0xFFE0FC00 | Qd, Sn, Vm.4S | four rounds with Maj(b,c,d) |
| SHA1SU0 | 0x5E003000, 0xFFE0FC00 | Vd.4S, Vn.4S, Vm.4S | schedule step 1 |
| SHA1H | 0x5E280800, 0xFFFFFC00 | Sd, Sn | word 0 = ROR 2, words 1..3 cleared |
| SHA1SU1 | 0x5E281800, 0xFFFFFC00 | Vd.4S, Vn.4S | schedule step 2 |

Vd is {a,b,c,d} with a in the low word, the low word of Vn is e, and Vm holds four message
words. The round constant K is *not* part of the instruction: software adds it to the message
words, which is why the same SHA1P encoding serves K = 0x6ED9EBA1 (rounds 20-39) and
K = 0xCA62C1D6 (rounds 60-79). After a group the fifth state word is ROR 2 of the group's a
input, i.e. SHA1H of the old a; the digest's fifth word after the last group is that value.

SHA1SU0 keeps {Vd[0]^Vd[2]^Vm[0], Vd[1]^Vd[3]^Vm[1], Vn[0]^Vd[2]^Vm[2], Vn[1]^Vd[3]^Vm[3]} and
SHA1SU1 applies `rol1(Vd[i] ^ Vn[i+1])` with i = 0..2 and `rol1(Vd[3] ^ Vd[0])` using the
already-updated Vd[0]. Called with d = w[i-16..i-13], n = w[i-12..i-9], m = w[i-8..i-5] and then
o = w[i-4..i-1], the pair produces w[i..i+3] exactly as FIPS 180-4 specifies.

### SHA-256

| Mnemonic | Encoding | Form | Operation |
|---|---|---|---|
| SHA256H | 0x5E004000, 0xFFE0FC00 | Qd, Qn, Vm.4S | four rounds updating {a,b,c,d} |
| SHA256H2 | 0x5E005000, 0xFFE0FC00 | Qd, Qn, Vm.4S | four rounds updating {e,f,g,h} |
| SHA256SU0 | 0x5E282800, 0xFFFFFC00 | Vd.4S, Vn.4S | schedule step 1 |
| SHA256SU1 | 0x5E006000, 0xFFE0FC00 | Vd.4S, Vn.4S, Vm.4S | schedule step 2 |

SHA256H takes Vd = {a,b,c,d} and Vn = {e,f,g,h}; SHA256H2 takes Vd = {e,f,g,h} and Vn = a saved
copy of {a,b,c,d}, consuming one word per round in reverse order. Both consume the same
w+K words, which is the register assignment the kernel's sha256-ce code uses:

    abcd' = SHA256H(abcd, efgh, w+k)
    efgh' = SHA256H2(efgh, abcd, w+k)      (the old abcd)

SHA256SU0 adds sigma0 of the following words; SHA256SU1 adds sigma1 of w[i-2]/w[i-1] plus the
remaining schedule words. The sequence su0(w[i-16..], w[i-12..]) then
su1(that, w[i-8..], w[i-4..]) produces w[i..i+3] per FIPS 180-4.

## Feature baseline

Persona::baseline() advertises FEAT_AES, FEAT_SHA1 and FEAT_SHA2 (`crypto: true`). SHA-512,
SHA-3 (EOR3/RAX1/XAR/BCAX), SM3 and SM4 are **not** advertised, so their encodings decode to
Op::Unallocated, i.e. UNDEFINED on this CPU model, instead of being guessed at or executed as a
lookalike NEON opcode; the interrupt handler or the guest's SIGILL path sees a clean undefined
instruction. PMULL/PMULL2 (FEAT_PMULL) are implemented in T0 for the 1D and 8H forms: a portable carry-less 64x64 -> 128 multiply and eight 8x8 -> 16-bit polynomial products, with qemu GHASH/Karatsuba vectors. HWCAP PMULL is advertised again with the crypto persona.

The decoder does not consult the persona for these yet (the same is true of CRC32): the baseline
advertises them unconditionally, and a constrained persona would still decode them.

## Tests

| Layer | What it covers |
|---|---|
| rox-a64 | exact encodings from binutils for all 18 instructions (including PMULL/PMULL2 D/H), a full register-field sweep per family, Q=0 rejection, unsupported crypto -> Unallocated, disassembler renderings |
| rox-sem | S-box/inverse table identity, xtime and column round trips, FIPS-197 AES-128 round keys and ciphertext plus the inverse, qemu per-instruction vectors, SHA-1/SHA-256 known answers for "", "abc" and a 100-byte message |
| rox-interp | per-instruction execution against the qemu vectors, FIPS-197 through decoded instruction execution, SHA-1/SHA-256 KATs through execution |
| qemu differential | `crates/rox-interp/tests/crypto_qemu.rs` builds `tests/guests/crypto_ops.c` and requires byte-identical stdout and exit status from qemu-aarch64 -cpu max and from rox-linux-user on T0 |

The differential guest prints the AES-128 FIPS-197 ciphertext and the recovered plaintext, the
SHA-1 and SHA-256 digests of "abc", and one probe per instruction on fixed patterns. Its
reference output is pinned to the published vectors before the comparison, so a broken reference
cannot bless a broken emulator. The test skips (rather than fails) when the cross compiler or
qemu is unavailable.

## Gaps

- SHA-512, SHA-3/SHAKE and SM3/SM4 are decoded as UNDEFINED (not approximated).
- T1 and T2 do not translate these instructions yet; they fall back to T0 per instruction.
- No idiom fusion or host instruction selection (AES-NI, SHA-NI, VAES) yet; that is a P2
  performance item in docs/PLAN.md, and T0 stays the bit-exact oracle.
- Only the 128-bit vector forms exist; there are no SVE/SME crypto instructions in this change.
