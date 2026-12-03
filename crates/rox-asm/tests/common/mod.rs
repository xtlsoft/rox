//! Shared helpers for the integration tests.

#![allow(dead_code)]

use iced_x86::{Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter};

use rox_asm::Assembler;

/// The bytes an assembler produced, after resolving fixups.
pub fn bytes(asm: Assembler) -> Vec<u8> {
    match asm.finish() {
        Ok(code) => code.bytes().to_vec(),
        Err(e) => panic!("assembly failed: {e}"),
    }
}

/// The bytes of a block that is expected to fail, for error tests.
pub fn hex(bytes: &[u8]) -> String {
    let mut out = String::new();
    for b in bytes {
        out.push_str(&format!("{b:02X}"));
    }
    out
}

/// Assert exact encoding, with a readable diff of the hex bytes.
pub fn assert_bytes(actual: &[u8], expected: &[u8]) {
    if actual != expected {
        panic!(
            "wrong encoding\n  actual:   {}\n  expected: {}",
            hex(actual),
            hex(expected)
        );
    }
}

/// Decode exactly one instruction, checking that the encoder emitted a complete, valid encoding.
pub fn decode_one(bytes: &[u8]) -> Instruction {
    let mut decoder = Decoder::with_ip(64, bytes, 0, DecoderOptions::NONE);
    let inst = decoder.decode();
    assert!(
        !inst.is_invalid(),
        "encoder produced an invalid instruction: {} ({:?})",
        hex(bytes),
        decoder.last_error()
    );
    assert_eq!(
        inst.len(),
        bytes.len(),
        "decoded length {} != {} emitted bytes: {}",
        inst.len(),
        bytes.len(),
        hex(bytes)
    );
    inst
}

/// Intel-syntax disassembly of the single instruction in `bytes`, with spaces removed so that
/// assertions do not depend on formatter padding.
pub fn disasm(bytes: &[u8]) -> String {
    let inst = decode_one(bytes);
    let mut formatter = IntelFormatter::new();
    let mut out = String::new();
    formatter.format(&inst, &mut out);
    out.replace(' ', "")
}

/// The iced-x86 mnemonic of the single instruction in `bytes`, lowercase.
pub fn mnemonic(bytes: &[u8]) -> String {
    format!("{:?}", decode_one(bytes).mnemonic()).to_lowercase()
}

/// Decode a whole block, checking that every instruction is valid and that the decoder consumes
/// exactly the bytes the encoder emitted. Returns the instructions in order.
pub fn decode_block(bytes: &[u8]) -> Vec<Instruction> {
    let mut decoder = Decoder::with_ip(64, bytes, 0, DecoderOptions::NONE);
    let mut out = Vec::new();
    while decoder.can_decode() {
        let at = decoder.position();
        let inst = decoder.decode();
        assert!(
            !inst.is_invalid(),
            "invalid instruction at offset {at} in block {}: {:?}",
            hex(bytes),
            decoder.last_error()
        );
        assert_eq!(inst.ip(), at as u64);
        out.push(inst);
    }
    let total: usize = out.iter().map(|i| i.len()).sum();
    assert_eq!(
        total,
        bytes.len(),
        "decoder did not consume the whole block: {}",
        hex(bytes)
    );
    out
}

/// A small deterministic PRNG (xorshift64*), so the randomized tests are reproducible.
pub struct Rng(u64);

impl Rng {
    /// A generator with a fixed seed.
    pub fn new(seed: u64) -> Rng {
        Rng(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    /// The next 64 random bits.
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// A value in `0..n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A random `bool`.
    pub fn flip(&mut self) -> bool {
        self.next() & 1 == 1
    }
}
