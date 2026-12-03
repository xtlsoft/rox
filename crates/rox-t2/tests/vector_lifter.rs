//! Differential tests for the SIMD&FP load/store lowering (vector state in T2).
//!
//! Every case is a real A64 sequence run through rox-interp and through the lifted region, and
//! compared on x0..x30, SP, NZCV, all 32 V registers and the touched data page. Q accesses move
//! all 16 bytes; D/S/H/B accesses must load into the low lane with the architectural zero
//! extension and store only the low element.

mod common;

use common::*;
use rox_ir::StateKey;
use rox_state::ZReg;
use rox_t2::lifter::{RegionConfig, lift_region};

fn vector_region(words: &[u32]) -> rox_t2::lifter::LiftedRegion {
    let mem = code_memory(words);
    lift_region(
        &mem,
        CODE,
        rox_a64::Persona::BASELINE,
        RegionConfig::default(),
    )
    .unwrap()
}

#[test]
fn ldr_and_str_q_move_all_sixteen_bytes() {
    let words = [
        ldst_vector_unsigned(0, 20, 16, 0x40, false),
        ldst_vector_unsigned(2, 20, 16, 0x40, true),
        ldst_vector_indexed(3, 21, 16, 0x20, false, true),
        ldst_vector_indexed(4, 21, 16, -0x20, true, false),
        movz(5, 0x10, 0, true),
        ldst_vector_reg(5, 20, 5, 16, false, 0b011, true),
        ldst_vector_reg(6, 20, 5, 16, true, 0b011, true),
        exit_branch(),
    ];
    let region = vector_region(&words);
    assert!(region.function.live_out().contains(StateKey::V(0)));
    for seed in 0..8u64 {
        differential_region(&words, seed, 64).unwrap();
    }
}

#[test]
fn lifted_advsimd_write_zeroes_the_upper_z_storage() {
    // V0 is the low 128 bits of Z0: the SetState V lowering must therefore write Zn and clear
    // its upper 192 bits, not just the 16-byte V slot. Plant junk above bit 127 first; the
    // differential comparison includes the Z file, so a V-only lowering shows up immediately.
    let words = [vadd(true, 2, 0, 1, 2), exit_branch()];
    for seed in 0..4u64 {
        let mut state = initial_state(seed);
        state.z[0] = ZReg::from_bytes(&[0xa5; rox_state::ZREG_BYTES]);
        differential_region_from(&words, state, 64).unwrap();
    }
}

#[test]
fn narrow_simd_loads_zero_extend_and_stores_take_the_low_lane() {
    let words = [
        ldst_vector_unsigned(0, 20, 8, 0x40, false),
        ldst_vector_unsigned(1, 20, 8, 0x40, true),
        ldst_vector_unsigned(2, 20, 4, 0x48, false),
        ldst_vector_unsigned(3, 20, 4, 0x48, true),
        ldst_vector_unsigned(4, 20, 2, 0x4c, false),
        ldst_vector_unsigned(5, 20, 2, 0x4c, true),
        ldst_vector_unsigned(6, 20, 1, 0x4e, false),
        ldst_vector_unsigned(7, 20, 1, 0x4e, true),
        exit_branch(),
    ];
    for seed in 0..8u64 {
        differential_region(&words, seed, 64).unwrap();
    }
}

#[test]
fn ldp_and_stp_q_round_trip_with_writeback() {
    let words = [
        ldst_vector_pair(0, 1, 20, 16, 0x20, false, 0),
        ldst_vector_pair(2, 3, 20, 16, 0x20, true, 0),
        ldst_vector_pair(4, 5, 21, 16, -32, false, 2),
        ldst_vector_pair(4, 5, 21, 16, 32, true, 1),
        ldst_vector_pair(6, 7, 20, 8, 0x40, false, 0),
        ldst_vector_pair(8, 9, 20, 8, 0x40, true, 0),
        ldst_vector_pair(10, 11, 20, 4, 0x50, false, 0),
        ldst_vector_pair(12, 13, 20, 4, 0x50, true, 0),
        exit_branch(),
    ];
    for seed in 0..8u64 {
        differential_region(&words, seed, 64).unwrap();
    }
}

#[test]
fn a_simd_prologue_and_epilogue_saves_and_restores_q_registers() {
    // The canonical callee prologue/epilogue shape: spill q0..q3 with pre-index and offset STP,
    // reload them with LDP and a post-index writeback, then leave the region. The region must
    // lift as one piece (no fallback) and thread the touched V registers as 128-bit parameters.
    let words = [
        ldst_vector_pair(0, 1, 31, 16, -32, false, 2), // stp q0, q1, [sp, #-32]!
        ldst_vector_pair(2, 3, 31, 16, 16, false, 0),  // stp q2, q3, [sp, #16]
        ldst_vector_pair(2, 3, 31, 16, 16, true, 0),   // ldp q2, q3, [sp, #16]
        ldst_vector_pair(0, 1, 31, 16, 32, true, 1),   // ldp q0, q1, [sp], #32
        exit_branch(),
    ];
    let region = vector_region(&words);
    let live = *region.function.live_out();
    for reg in [0u8, 1, 2, 3] {
        assert!(
            live.contains(StateKey::V(reg)),
            "v{reg} should be live in the prologue region"
        );
    }
    let first = &region.blocks[0];
    // The block contains the four prologue/epilogue accesses plus the exit branch.
    assert_eq!(first.instruction_count, 5, "the whole prologue should lift");
    assert!(
        first.param_keys.contains(&StateKey::V(0)),
        "the prologue reads v0/v1 before writing them, so they are parameters: {:?}",
        first.param_keys
    );
    for seed in 0..8u64 {
        differential_region(&words, seed, 64).unwrap();
    }
}

/// Every lifted SIMD-integer family in one region: three-same ADD/SUB/MUL/AND/ORR/EOR at every
/// lane size A64 encodes and both Q settings, CMTST, MOVI/MVNI, DUP (general) and the
/// compare-against-zero group.
fn simd_integer_words() -> Vec<u32> {
    let mut words = Vec::new();
    for size in 0..4u32 {
        let base = size;
        words.push(vadd(true, size, base, base + 4, base + 8));
        words.push(vsub(true, size, base + 12, base + 4, base + 8));
        words.push(vcmtst(true, size, base + 8, base + 4, base + 12));
        if size != 3 {
            words.push(vcmtst(false, size, base + 4, base + 12, base + 8));
            words.push(vmul(true, size, base + 12, base + 4, base + 8));
            words.push(vmul(false, size, base + 8, base + 12, base + 4));
        }
        // A 64-bit lane has only the .2d form: `add v0.1d` is unallocated.
        if size == 3 {
            words.push(vadd(true, size, base + 16, base + 8, base + 12));
        } else {
            words.push(vadd(false, size, base + 16, base + 8, base + 12));
        }
        words.push(vlogical(true, false, 0, base + 20, base + 4, base + 8));
        words.push(vlogical(true, false, 2, base + 24, base + 8, base + 12));
        words.push(vlogical(true, true, 0, base + 28, base + 12, base + 4));
        words.push(vlogical(false, false, 0, base, base + 16, base + 20));
    }
    for (cmode, imm8) in [(0u32, 0xabu32), (4, 0x5a), (8, 0xa5), (14, 0x3c)] {
        words.push(simd_modified_imm(true, false, cmode, imm8, 0));
        words.push(simd_modified_imm(false, true, cmode, imm8, 1));
    }
    words.push(simd_modified_imm(true, true, 14, 0xf0, 2));
    for imm5 in [1u32, 2, 4, 8] {
        words.push(simd_dup_general(true, imm5, 1, imm5));
        words.push(simd_dup_general(false, imm5, 2, imm5 + 8));
    }
    for size in 0..4u32 {
        for (opcode, inverted) in [(8u32, false), (8, true), (9, false), (9, true), (10, false)] {
            for q in [true, false] {
                if size == 3 && !q {
                    continue;
                }
                words.push(simd_cmp_zero(q, inverted, size, opcode, size + 1, size + 8));
            }
        }
    }
    words.push(exit_branch());
    words
}

#[test]
fn simd_integer_sequences_lift_in_one_region_and_match_the_interpreter() {
    let words = simd_integer_words();
    let region = vector_region(&words);
    // The whole sequence is lifted, including its final out-of-region branch, so no instruction
    // of the sequence falls back to T0. (The region is split at the 64-instruction block cap,
    // which is a fall-through edge, not a refusal.)
    let lifted: usize = region
        .blocks
        .iter()
        .map(|block| block.instruction_count)
        .sum();
    assert_eq!(
        lifted,
        words.len(),
        "the SIMD integer sequence must lift completely; {}",
        region.function.to_text()
    );
    assert_eq!(
        region.exits.len(),
        1,
        "only the exit branch leaves the region"
    );
    // V registers that the region reads or writes are threaded as 128-bit state.
    let live = *region.function.live_out();
    assert!(live.contains(StateKey::V(0)));
    assert!(live.contains(StateKey::V(31)));
    for seed in 0..8u64 {
        differential_region(&words, seed, 256).unwrap();
    }
}

#[test]
fn three_same_multiply_and_bit_test_match_the_interpreter() {
    // The wrapping multiply keeps the low half of each lane's product, so lane boundaries and
    // the byte-lane masking are exactly what the interpreter computes. CMTST sets a lane when
    // the AND is nonzero, at every lane size including .2d.
    let mut words = Vec::new();
    for size in 0..3u32 {
        for q in [false, true] {
            words.push(vmul(q, size, size, size + 4, size + 8));
            words.push(vcmtst(q, size, size + 12, size + 8, size + 4));
        }
    }
    // A 64-bit lane needs Q = 1; the Q = 0 form is unallocated.
    words.push(vcmtst(true, 3, 20, 16, 17));
    words.push(exit_branch());
    for seed in 0..8u64 {
        differential_region(&words, seed, 64).unwrap();
    }
}

#[test]
fn byte_lane_multiply_after_modified_immediates_matches_the_interpreter() {
    // The byte-lane multiply is the one form with an emulated host sequence (two 16-bit
    // products, one per byte parity), so pin it right after the modified-immediate forms that
    // build its operands.
    let words = [
        simd_modified_imm(true, false, 0xe, 0x80, 0),
        simd_modified_imm(true, false, 0xe, 0xff, 1),
        vmul(true, 0, 2, 0, 1),
        vlogical(true, false, 0, 3, 0, 1),
        exit_branch(),
    ];
    for seed in 0..8u64 {
        differential_region(&words, seed, 64).unwrap();
    }
}

#[test]
fn simd_q_zero_forms_zero_the_upper_half() {
    // A Q = 0 write covers the low 64 bits only; the interpreter (and therefore the differential
    // check) sees the architectural zeroing, which the initial random V state makes visible.
    let words = [
        simd_modified_imm(true, false, 0, 0xff, 0),
        vadd(true, 2, 1, 0, 0),
        vadd(false, 2, 2, 0, 0),
        vlogical(false, false, 0, 3, 1, 1),
        simd_cmp_zero(false, false, 0, 9, 1, 4),
        simd_dup_general(false, 8, 0, 5),
        exit_branch(),
    ];
    for seed in 0..8u64 {
        differential_region(&words, seed, 64).unwrap();
    }
}

#[test]
fn fp16_forms_that_double_round_or_are_bf16_stay_unsupported() {
    // The binary16 slice is exact: the arithmetic forms round once through binary32, the
    // min/max forms are defined on the half encodings, and the rounding/integer forms are
    // composed from exact widenings. What remains outside it is refused rather than
    // approximated: the fused forms need a single binary16 rounding, FMULX's
    // zero-times-infinity case belongs to the half encoding, the reciprocal estimates are
    // architected tables the IR does not carry, the flag-setting FCMP/FCSEL forms are not
    // modelled, and the BFloat16 forms need FEAT_BF16: this test uses the baseline persona, so
    // BFCVT/BFCVTN/BFCVTN2 are refused here exactly as before. Their own exact slice and its
    // qemu-pinned values live in `tests/fp_bf16.rs`. The words are assembler-pinned
    // (`-march=armv8.6-a+fp16`, `armv8.6-a+bf16+fp16fml`).
    let unsupported = [
        ("fmla v0.8h, v1.8h, v2.8h", 0x4E42_0C20),
        ("fmls v0.8h, v1.8h, v2.8h", 0x4EC2_0C20),
        ("fmulx v0.8h, v1.8h, v2.8h", 0x4E42_1C20),
        ("fmadd h0, h1, h2, h3", 0x1FC2_0C20),
        ("fmsub h0, h1, h2, h3", 0x1FC2_8C20),
        ("fnmadd h0, h1, h2, h3", 0x1FE2_0C20),
        ("fnmsub h0, h1, h2, h3", 0x1FE2_8C20),
        ("bfcvt h0, s1", 0x1E63_4020),
        ("bfcvtn v0.4h, v1.4s", 0x0EA1_6820),
        ("bfcvtn2 v0.8h, v1.4s", 0x4EA1_6820),
        ("fmlal v0.4s, v1.4h, v2.4h", 0x4E22_EC20),
        ("fmlsl v0.4s, v1.4h, v2.4h", 0x4EA2_EC20),
        ("fmlal2 v0.4s, v1.4h, v2.4h", 0x6E22_CC20),
        ("fmlsl2 v0.4s, v1.4h, v2.4h", 0x6EA2_CC20),
        ("frecpe h0, h1", 0x5EF9_D820),
        ("frsqrte h0, h1", 0x7EF9_D820),
        ("frecpx h0, h1", 0x5EF9_F820),
        // A 64-bit integer scaled by more than 32 fractional bits can carry significand bits
        // below binary64's 53, which the binary64 intermediate cannot see; the form stays in
        // T0 rather than double-rounding. The 32-bit source and every half -> integer
        // direction (including #fbits 33..64) are lifted.
        ("scvtf h0, x1, #33", 0x9EC2_7C20),
        ("scvtf h0, x1, #64", 0x9EC2_0020),
        ("ucvtf h0, x1, #64", 0x9EC3_0020),
        ("fcmp h1, h2", 0x1EE2_2020),
        ("fcmpe h1, h2", 0x1EE2_2030),
        ("fcsel h0, h1, h2, eq", 0x1EE2_0C20),
        // `type = 10` is unallocated for the scalar FP data-processing group; rox-a64 reads
        // only bit 22, so it arrives as the binary64 form and must be refused rather than
        // lowered as binary16.
        ("unallocated fadd type=10", 0x1EA2_2820),
    ];
    for (name, word) in unsupported {
        let mem = code_memory(&[word, exit_branch()]);
        match lift_region(
            &mem,
            CODE,
            rox_a64::Persona::BASELINE,
            RegionConfig::default(),
        ) {
            Err(error) => assert!(
                error.is_unsupported(),
                "{name} must be an unsupported lift, got {error:?}"
            ),
            Ok(region) => panic!(
                "{name} must stay unsupported; {}",
                region.function.to_text()
            ),
        }
    }
}

#[test]
fn other_simd_families_stay_unsupported() {
    // Lane insert, a structure load and the register forms of the integer compares are outside
    // this slice, and so is the part of the FP space the packed lowerings do not cover: each
    // must fail the lift rather than miscompile.
    let unsupported = [
        // SHRN/RSHRN are lifted (tests/vector_narrow.rs); the saturating narrowing forms share
        // their opcodes but set U and stay in T0.
        ("sqshrun v0.8b, v1.8h, #1", 0x2F0F_8420),
        ("sqrshrun v0.8b, v1.8h, #1", 0x2F0F_8C20),
        ("uqshrn v0.8b, v1.8h, #1", 0x2F0F_9420),
        ("uqrshrn v0.8b, v1.8h, #1", 0x2F0F_9C20),
        // The scalar pairwise form is a different encoding group; it stays in T0.
        ("addp d0, v1.2d", 0x5EF1_B820),
        // A64 has no .2d maximum/minimum pairwise form, and no .1d ADDP.
        (
            "smaxp v0.2d, v1.2d, v2.2d (unallocated)",
            simd_three_same(true, false, 3, 2, 0x14, 1, 0),
        ),
        (
            "addp v0.1d, v1.1d, v2.1d (unallocated)",
            simd_three_same(false, false, 3, 2, 0x17, 1, 0),
        ),
        // A64 encodes no 64-bit lane vector multiply.
        (
            "mul v0.2d, v1.2d, v2.2d (unallocated)",
            simd_three_same(true, false, 3, 2, 0x13, 1, 0),
        ),
        ("mla v0.2d, v1.2d, v2.2d", simd_mla(true, false, 3, 1, 2, 0)),
        (
            "trn2 v0.1d, v1.1d, v2.1d",
            simd_permute(false, 3, 6, 1, 2, 0),
        ),
        ("ext v0.8b, v1.8b, v2.8b, #8", simd_ext(false, 8, 1, 2, 0)),
        (
            "ins v0.h[1], v1.h[4] (source outside the 64-bit container)",
            simd_ins_element(false, 0x06, 0x08, 1, 0),
        ),
        // AVX2 has no sub-dword variable shift, so the 8- and 16-bit register shifts stay in T0.
        (
            "sshl v0.8h, v1.8h, v2.8h",
            simd_three_same(true, false, 1, 2, 0x08, 1, 0),
        ),
        (
            "ushl v0.16b, v1.16b, v2.16b",
            simd_three_same(true, true, 0, 2, 0x08, 1, 0),
        ),
        // The .1d register shift has no second lane.
        (
            "sshl v0.1d, v1.1d, v2.1d (unallocated)",
            simd_three_same(false, false, 3, 2, 0x08, 1, 0),
        ),
        // The saturating narrowings and the widening reductions have no IR form yet; the
        // non-shifting narrowing extract is outside this slice too.
        ("sqxtn v0.8b, v1.8h", 0x0E21_4820),
        ("uqxtn v0.8b, v1.8h", 0x2E21_4820),
        ("saddlv h0, v1.16b", 0x4E30_3820),
        ("xtn v0.8b, v1.8h", 0x0E21_2820),
        ("xtn2 v0.16b, v1.8h", 0x4E21_2820),
    ];
    for (name, word) in unsupported {
        let mem = code_memory(&[word, exit_branch()]);
        match lift_region(
            &mem,
            CODE,
            rox_a64::Persona::BASELINE,
            RegionConfig::default(),
        ) {
            Err(error) => assert!(
                error.is_unsupported(),
                "{name} must be an unsupported lift, got {error:?}"
            ),
            Ok(region) => panic!(
                "{name} must stay unsupported; {}",
                region.function.to_text()
            ),
        }
    }
}
