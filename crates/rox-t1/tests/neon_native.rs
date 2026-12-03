//! Native T1 Advanced SIMD (NEON) templates: differential equivalence, the fallbacks and the
//! kill switch.
//!
//! Every case is a guest program of the form `<instruction>; svc #0` run from identical vector,
//! FP-environment and control state on T0 (the reference interpreter) and on T1. The complete
//! architectural state - including all 32 V registers, FPCR and FPSR - and the guest memory
//! image must match. The counters prove which path ran: a covered integer instruction must
//! report exactly one `native_neon_sites` and no refusal, a floating-point instruction reports
//! its cold fallback as well, and the kill switch must put the instruction back on the
//! whole-block refusal.
//!
//! The instruction words are the encodings aarch64-linux-gnu-as 2.42 produces for the listed
//! mnemonics, so this file is also the audit of the decode masks in src/neon.rs: a mask that
//! misses a word shows up as a refusal (and a failed native-site count), and a mask that claims
//! a different instruction shows up as a state difference.

mod common;

use std::collections::HashMap;

use common::{CODE_OFF, DATA_OFF, GuestMem, new_cache};
use rox_a64::Persona;
use rox_interp::Trap;
use rox_state::{CpuState, ZREG_BYTES, ZReg};
use rox_t1::{T1, T1Config, T1Stats, TranslatedBlock};

/// The SVC the programs end with.
const SVC0: u32 = 0xD400_0001;

/// One covered encoding: the mnemonic and the assembled word.
struct Case {
    name: &'static str,
    word: u32,
    float: bool,
}

const fn case(name: &'static str, word: u32, float: bool) -> Case {
    Case { name, word, float }
}

/// Every covered encoding, assembled with aarch64-linux-gnu-as 2.42.
const CASES: &[Case] = &[
    case("fmaxnmv s0, v1.4s", 0x6e30_c820, true),
    case("fminnmv s0, v2.4s", 0x6eb0_c840, true),
    case("fmaxv s0, v1.4s", 0x6e30_f820, true),
    case("fminv s0, v2.4s", 0x6eb0_f840, true),
    case("frintn v0.4s, v1.4s", 0x4e21_8820, true),
    case("frintm v0.2d, v1.2d", 0x4e61_9820, true),
    case("frintp v0.2s, v1.2s", 0x0ea1_8820, true),
    case("frintz v0.4s, v1.4s", 0x4ea1_9820, true),
    case("frinta v0.2d, v1.2d", 0x6e61_8820, true),
    case("frinta v0.4s, v1.4s", 0x6e21_8820, true),
    case("frintx v0.4s, v1.4s", 0x6e21_9820, true),
    case("frintx v0.2d, v1.2d", 0x6e61_9820, true),
    case("frinti v0.2s, v1.2s", 0x2ea1_9820, true),
    case("fcvtl v0.2d, v1.2s", 0x0e61_7820, true),
    case("fcvtl2 v0.2d, v1.4s", 0x4e61_7820, true),
    case("scvtf v0.2d, v1.2d", 0x4e61_d820, true),
    case("scvtf v0.4s, v1.4s", 0x4e21_d820, true),
    case("scvtf v0.2s, v1.2s", 0x0e21_d820, true),
    case("fcvtzs v0.4s, v1.4s", 0x4ea1_b820, true),
    case("fcvtzs v0.2s, v1.2s", 0x0ea1_b820, true),
    case("fmul v0.4s, v1.4s, v2.s[3]", 0x4fa2_9820, true),
    case("fmul v0.2s, v1.2s, v2.s[2]", 0x0f82_9820, true),
    case("fmla v0.4s, v1.4s, v2.s[1]", 0x4fa2_1020, true),
    case("fmls v0.2s, v1.2s, v2.s[0]", 0x0f82_5020, true),
    case("fsqrt v0.4s, v1.4s", 0x6ea1_f820, true),
    case("fsqrt v0.2s, v1.2s", 0x2ea1_f820, true),
    case("fmaxnm v0.4s, v1.4s, v2.4s", 0x4e22_c420, true),
    case("fminnm v0.2s, v1.2s, v2.2s", 0x0ea2_c420, true),
    case("fmax v0.4s, v1.4s, v2.4s", 0x4e22_f420, true),
    case("fmin v0.2s, v1.2s, v2.2s", 0x0ea2_f420, true),
    case("fcmeq v0.4s, v1.4s, v2.4s", 0x4e22_e420, true),
    case("fcmge v0.2s, v1.2s, v2.2s", 0x2e22_e420, true),
    case("fcmgt v0.4s, v1.4s, v2.4s", 0x6ea2_e420, true),
    case("fcmeq v0.4s, v1.4s, #0.0", 0x4ea0_d820, true),
    case("fcmge v0.2s, v1.2s, #0.0", 0x2ea0_c820, true),
    case("fcmgt v0.4s, v1.4s, #0.0", 0x4ea0_c820, true),
    case("fcmle v0.4s, v1.4s, #0.0", 0x6ea0_d820, true),
    case("fcmlt v0.2s, v1.2s, #0.0", 0x0ea0_e820, true),
    case("fmul v0.2d, v1.2d, v2.d[1] 2d", 0x4fc2_9820, true),
    case("fmla v0.2d, v1.2d, v2.d[0] 2d", 0x4fc2_1020, true),
    case("fmls v0.2d, v1.2d, v2.d[1] 2d", 0x4fc2_5820, true),
    case("fsqrt v0.2d, v1.2d 2d", 0x6ee1_f820, true),
    case("fmaxnm v0.2d, v1.2d, v2.2d 2d", 0x4e62_c420, true),
    case("fminnm v0.2d, v1.2d, v2.2d 2d", 0x4ee2_c420, true),
    case("fmax v0.2d, v1.2d, v2.2d 2d", 0x4e62_f420, true),
    case("fmin v0.2d, v1.2d, v2.2d 2d", 0x4ee2_f420, true),
    case("fcmeq v0.2d, v1.2d, v2.2d 2d", 0x4e62_e420, true),
    case("fcmge v0.2d, v1.2d, v2.2d 2d", 0x6e62_e420, true),
    case("fcmgt v0.2d, v1.2d, v2.2d 2d", 0x6ee2_e420, true),
    case("fcmeq v0.2d, v1.2d, #0.0 2d", 0x4ee0_d820, true),
    case("fcmle v0.2d, v1.2d, #0.0 2d", 0x6ee0_d820, true),
    case("fcmlt v0.2d, v1.2d, #0.0 2d", 0x4ee0_e820, true),
    // Integer three same.
    case("add v0.16b", 0x4E22_8420, false),
    case("add v0.8b", 0x0E22_8420, false),
    case("add v0.8h", 0x4E62_8420, false),
    case("add v0.4h", 0x0E62_8420, false),
    case("add v0.4s", 0x4EA2_8420, false),
    case("add v0.2s", 0x0EA2_8420, false),
    case("add v0.2d", 0x4EE2_8420, false),
    case("sub v0.16b", 0x6E22_8420, false),
    case("sub v0.8h", 0x6E62_8420, false),
    case("sub v0.4s", 0x6EA2_8420, false),
    case("sub v0.2d", 0x6EE2_8420, false),
    case("and v0.16b", 0x4E22_1C20, false),
    case("and v0.8b", 0x0E22_1C20, false),
    case("orr v0.16b", 0x4EA2_1C20, false),
    case("orr v0.8b", 0x0EA2_1C20, false),
    case("eor v0.16b", 0x6E22_1C20, false),
    case("eor v0.8b", 0x2E22_1C20, false),
    case("cmeq v0.16b", 0x6E22_8C20, false),
    case("cmeq v0.8b", 0x2E22_8C20, false),
    case("cmeq v0.8h", 0x6E62_8C20, false),
    case("cmeq v0.4h", 0x2E62_8C20, false),
    case("cmeq v0.4s", 0x6EA2_8C20, false),
    case("cmeq v0.2s", 0x2EA2_8C20, false),
    case("cmeq v0.2d", 0x6EE2_8C20, false),
    case("cmgt v0.16b", 0x4E22_3420, false),
    case("cmgt v0.8b", 0x0E22_3420, false),
    case("cmgt v0.8h", 0x4E62_3420, false),
    case("cmgt v0.4h", 0x0E62_3420, false),
    case("cmgt v0.4s", 0x4EA2_3420, false),
    case("cmgt v0.2s", 0x0EA2_3420, false),
    case("cmgt v0.2d", 0x4EE2_3420, false),
    // Shifts by immediate.
    case("shl v0.16b #3", 0x4F0B_5420, false),
    case("shl v0.8b #3", 0x0F0B_5420, false),
    case("shl v0.8h #5", 0x4F15_5420, false),
    case("shl v0.4h #5", 0x0F15_5420, false),
    case("shl v0.4s #7", 0x4F27_5420, false),
    case("shl v0.2s #7", 0x0F27_5420, false),
    case("shl v0.2d #9", 0x4F49_5420, false),
    case("sshr v0.16b #3", 0x4F0D_0420, false),
    case("sshr v0.8b #3", 0x0F0D_0420, false),
    case("sshr v0.8h #5", 0x4F1B_0420, false),
    case("sshr v0.4h #5", 0x0F1B_0420, false),
    case("sshr v0.4s #7", 0x4F39_0420, false),
    case("sshr v0.2s #7", 0x0F39_0420, false),
    case("sshr v0.2d #9", 0x4F77_0420, false),
    case("sshr v0.8h #16", 0x4F10_0420, false),
    case("sshr v0.4s #32", 0x4F20_0420, false),
    case("sshr v0.2d #64", 0x4F40_0420, false),
    case("ushr v0.16b #3", 0x6F0D_0420, false),
    case("ushr v0.8b #3", 0x2F0D_0420, false),
    case("ushr v0.8h #5", 0x6F1B_0420, false),
    case("ushr v0.4h #5", 0x2F1B_0420, false),
    case("ushr v0.4s #7", 0x6F39_0420, false),
    case("ushr v0.2s #7", 0x2F39_0420, false),
    case("ushr v0.2d #9", 0x6F77_0420, false),
    case("ushr v0.8h #16", 0x6F10_0420, false),
    case("ushr v0.4s #32", 0x6F20_0420, false),
    case("ushr v0.2d #64", 0x6F40_0420, false),
    // ABS and NEG.
    case("abs v0.16b", 0x4E20_B820, false),
    case("abs v0.8b", 0x0E20_B820, false),
    case("abs v0.8h", 0x4E60_B820, false),
    case("abs v0.4h", 0x0E60_B820, false),
    case("abs v0.4s", 0x4EA0_B820, false),
    case("abs v0.2s", 0x0EA0_B820, false),
    case("abs v0.2d", 0x4EE0_B820, false),
    case("neg v0.16b", 0x6E20_B820, false),
    case("neg v0.8b", 0x2E20_B820, false),
    case("neg v0.8h", 0x6E60_B820, false),
    case("neg v0.4h", 0x2E60_B820, false),
    case("neg v0.4s", 0x6EA0_B820, false),
    case("neg v0.2s", 0x2EA0_B820, false),
    case("neg v0.2d", 0x6EE0_B820, false),
    // REV16/REV32/REV64.
    case("rev16 v0.16b", 0x4E20_1820, false),
    case("rev16 v0.8b", 0x0E20_1820, false),
    case("rev32 v0.16b", 0x6E20_0820, false),
    case("rev32 v0.8b", 0x2E20_0820, false),
    case("rev32 v0.8h", 0x6E60_0820, false),
    case("rev32 v0.4h", 0x2E60_0820, false),
    case("rev64 v0.16b", 0x4E20_0820, false),
    case("rev64 v0.8b", 0x0E20_0820, false),
    case("rev64 v0.8h", 0x4E60_0820, false),
    case("rev64 v0.4h", 0x0E60_0820, false),
    case("rev64 v0.4s", 0x4EA0_0820, false),
    case("rev64 v0.2s", 0x0EA0_0820, false),
    // Integer min/max, absolute difference, saturating, halving and multiply.
    case("smax v0.16b", 0x4E22_6420, false),
    case("smax v0.8b", 0x0E22_6420, false),
    case("smax v0.8h", 0x4E62_6420, false),
    case("smax v0.4h", 0x0E62_6420, false),
    case("smax v0.4s", 0x4EA2_6420, false),
    case("smax v0.2s", 0x0EA2_6420, false),
    case("umax v0.16b", 0x6E22_6420, false),
    case("umax v0.8b", 0x2E22_6420, false),
    case("umax v0.8h", 0x6E62_6420, false),
    case("umax v0.4h", 0x2E62_6420, false),
    case("umax v0.4s", 0x6EA2_6420, false),
    case("umax v0.2s", 0x2EA2_6420, false),
    case("smin v0.16b", 0x4E22_6C20, false),
    case("smin v0.8b", 0x0E22_6C20, false),
    case("smin v0.8h", 0x4E62_6C20, false),
    case("smin v0.4h", 0x0E62_6C20, false),
    case("smin v0.4s", 0x4EA2_6C20, false),
    case("smin v0.2s", 0x0EA2_6C20, false),
    case("umin v0.16b", 0x6E22_6C20, false),
    case("umin v0.8b", 0x2E22_6C20, false),
    case("umin v0.8h", 0x6E62_6C20, false),
    case("umin v0.4h", 0x2E62_6C20, false),
    case("umin v0.4s", 0x6EA2_6C20, false),
    case("umin v0.2s", 0x2EA2_6C20, false),
    case("sabd v0.16b", 0x4E22_7420, false),
    case("sabd v0.8b", 0x0E22_7420, false),
    case("sabd v0.8h", 0x4E62_7420, false),
    case("sabd v0.4h", 0x0E62_7420, false),
    case("sabd v0.4s", 0x4EA2_7420, false),
    case("sabd v0.2s", 0x0EA2_7420, false),
    case("uabd v0.16b", 0x6E22_7420, false),
    case("uabd v0.8b", 0x2E22_7420, false),
    case("uabd v0.8h", 0x6E62_7420, false),
    case("uabd v0.4h", 0x2E62_7420, false),
    case("uabd v0.4s", 0x6EA2_7420, false),
    case("uabd v0.2s", 0x2EA2_7420, false),
    case("saba v0.16b", 0x4E22_7C20, false),
    case("saba v0.8b", 0x0E22_7C20, false),
    case("saba v0.8h", 0x4E62_7C20, false),
    case("saba v0.4h", 0x0E62_7C20, false),
    case("saba v0.4s", 0x4EA2_7C20, false),
    case("saba v0.2s", 0x0EA2_7C20, false),
    case("uaba v0.16b", 0x6E22_7C20, false),
    case("uaba v0.8b", 0x2E22_7C20, false),
    case("uaba v0.8h", 0x6E62_7C20, false),
    case("uaba v0.4h", 0x2E62_7C20, false),
    case("uaba v0.4s", 0x6EA2_7C20, false),
    case("uaba v0.2s", 0x2EA2_7C20, false),
    case("sqadd v0.16b", 0x4E22_0C20, false),
    case("sqadd v0.8b", 0x0E22_0C20, false),
    case("sqadd v0.8h", 0x4E62_0C20, false),
    case("sqadd v0.4h", 0x0E62_0C20, false),
    case("sqadd v0.4s", 0x4EA2_0C20, false),
    case("sqadd v0.2s", 0x0EA2_0C20, false),
    case("sqadd v0.2d", 0x4EE2_0C20, false),
    case("uqadd v0.16b", 0x6E22_0C20, false),
    case("uqadd v0.8b", 0x2E22_0C20, false),
    case("uqadd v0.8h", 0x6E62_0C20, false),
    case("uqadd v0.4h", 0x2E62_0C20, false),
    case("uqadd v0.4s", 0x6EA2_0C20, false),
    case("uqadd v0.2s", 0x2EA2_0C20, false),
    case("uqadd v0.2d", 0x6EE2_0C20, false),
    case("sqsub v0.16b", 0x4E22_2C20, false),
    case("sqsub v0.8b", 0x0E22_2C20, false),
    case("sqsub v0.8h", 0x4E62_2C20, false),
    case("sqsub v0.4h", 0x0E62_2C20, false),
    case("sqsub v0.4s", 0x4EA2_2C20, false),
    case("sqsub v0.2s", 0x0EA2_2C20, false),
    case("sqsub v0.2d", 0x4EE2_2C20, false),
    case("uqsub v0.16b", 0x6E22_2C20, false),
    case("uqsub v0.8b", 0x2E22_2C20, false),
    case("uqsub v0.8h", 0x6E62_2C20, false),
    case("uqsub v0.4h", 0x2E62_2C20, false),
    case("uqsub v0.4s", 0x6EA2_2C20, false),
    case("uqsub v0.2s", 0x2EA2_2C20, false),
    case("uqsub v0.2d", 0x6EE2_2C20, false),
    case("shadd v0.16b", 0x4E22_0420, false),
    case("shadd v0.8b", 0x0E22_0420, false),
    case("shadd v0.8h", 0x4E62_0420, false),
    case("shadd v0.4h", 0x0E62_0420, false),
    case("shadd v0.4s", 0x4EA2_0420, false),
    case("shadd v0.2s", 0x0EA2_0420, false),
    case("uhadd v0.16b", 0x6E22_0420, false),
    case("uhadd v0.8b", 0x2E22_0420, false),
    case("uhadd v0.8h", 0x6E62_0420, false),
    case("uhadd v0.4h", 0x2E62_0420, false),
    case("uhadd v0.4s", 0x6EA2_0420, false),
    case("uhadd v0.2s", 0x2EA2_0420, false),
    case("shsub v0.16b", 0x4E22_2420, false),
    case("shsub v0.8b", 0x0E22_2420, false),
    case("shsub v0.8h", 0x4E62_2420, false),
    case("shsub v0.4h", 0x0E62_2420, false),
    case("shsub v0.4s", 0x4EA2_2420, false),
    case("shsub v0.2s", 0x0EA2_2420, false),
    case("uhsub v0.16b", 0x6E22_2420, false),
    case("uhsub v0.8b", 0x2E22_2420, false),
    case("uhsub v0.8h", 0x6E62_2420, false),
    case("uhsub v0.4h", 0x2E62_2420, false),
    case("uhsub v0.4s", 0x6EA2_2420, false),
    case("uhsub v0.2s", 0x2EA2_2420, false),
    case("srhadd v0.16b", 0x4E22_1420, false),
    case("srhadd v0.8b", 0x0E22_1420, false),
    case("srhadd v0.8h", 0x4E62_1420, false),
    case("srhadd v0.4h", 0x0E62_1420, false),
    case("srhadd v0.4s", 0x4EA2_1420, false),
    case("srhadd v0.2s", 0x0EA2_1420, false),
    case("urhadd v0.16b", 0x6E22_1420, false),
    case("urhadd v0.8b", 0x2E22_1420, false),
    case("urhadd v0.8h", 0x6E62_1420, false),
    case("urhadd v0.4h", 0x2E62_1420, false),
    case("urhadd v0.4s", 0x6EA2_1420, false),
    case("urhadd v0.2s", 0x2EA2_1420, false),
    case("mul v0.16b", 0x4E22_9C20, false),
    case("mul v0.8b", 0x0E22_9C20, false),
    case("mul v0.8h", 0x4E62_9C20, false),
    case("mul v0.4h", 0x0E62_9C20, false),
    case("mul v0.4s", 0x4EA2_9C20, false),
    case("mul v0.2s", 0x0EA2_9C20, false),
    case("mul v0.8h[7]", 0x4F72_8820, false),
    case("mul v0.4h[0]", 0x0F42_8020, false),
    case("mla v0.8h[7]", 0x6F72_0820, false),
    case("mls v0.8h[7]", 0x6F72_4820, false),
    case("mul v0.4s[3]", 0x4FA2_8820, false),
    case("mul v0.2s[1]", 0x0FA2_8020, false),
    case("mla v0.4s[3]", 0x6FA2_0820, false),
    case("mls v0.4s[3]", 0x6FA2_4820, false),
    case("mul v0.8h[3]", 0x4F72_8020, false),
    case("mul v0.4h[3]", 0x0F72_8020, false),
    case("mla v0.4h[3]", 0x2F72_0020, false),
    case("mls v0.4h[3]", 0x2F72_4020, false),
    case("mul v0.2s[3]", 0x0FA2_8820, false),
    case("mla v0.2s[1]", 0x2FA2_0020, false),
    case("mls v0.2s[1]", 0x2FA2_4020, false),
    case("addv b0, v1.16b", 0x4E31_B820, false),
    case("addv b0, v1.8b", 0x0E31_B820, false),
    case("addv b0, v1.8h", 0x4E71_B820, false),
    case("addv b0, v1.4h", 0x0E71_B820, false),
    case("addv b0, v1.4s", 0x4EB1_B820, false),
    case("smaxv b0, v1.16b", 0x4E30_A820, false),
    case("smaxv b0, v1.8b", 0x0E30_A820, false),
    case("smaxv b0, v1.8h", 0x4E70_A820, false),
    case("smaxv b0, v1.4h", 0x0E70_A820, false),
    case("smaxv b0, v1.4s", 0x4EB0_A820, false),
    case("umaxv b0, v1.16b", 0x6E30_A820, false),
    case("umaxv b0, v1.8b", 0x2E30_A820, false),
    case("umaxv b0, v1.8h", 0x6E70_A820, false),
    case("umaxv b0, v1.4h", 0x2E70_A820, false),
    case("umaxv b0, v1.4s", 0x6EB0_A820, false),
    case("sminv b0, v1.16b", 0x4E31_A820, false),
    case("sminv b0, v1.8b", 0x0E31_A820, false),
    case("sminv b0, v1.8h", 0x4E71_A820, false),
    case("sminv b0, v1.4h", 0x0E71_A820, false),
    case("sminv b0, v1.4s", 0x4EB1_A820, false),
    case("uminv b0, v1.16b", 0x6E31_A820, false),
    case("uminv b0, v1.8b", 0x2E31_A820, false),
    case("uminv b0, v1.8h", 0x6E71_A820, false),
    case("uminv b0, v1.4h", 0x2E71_A820, false),
    case("uminv b0, v1.4s", 0x6EB1_A820, false),
    // Floating point three same.
    case("fadd v0.2s", 0x0E22_D420, true),
    case("fadd v0.4s", 0x4E22_D420, true),
    case("fadd v0.2d", 0x4E62_D420, true),
    case("fsub v0.2s", 0x0EA2_D420, true),
    case("fsub v0.4s", 0x4EA2_D420, true),
    case("fsub v0.2d", 0x4EE2_D420, true),
    case("fmul v0.2s", 0x2E22_DC20, true),
    case("fmul v0.4s", 0x6E22_DC20, true),
    case("fmul v0.2d", 0x6E62_DC20, true),
    case("fdiv v0.2s", 0x2E22_FC20, true),
    case("fdiv v0.4s", 0x6E22_FC20, true),
    case("fdiv v0.2d", 0x6E62_FC20, true),
    case("fmla v0.2s", 0x0E22_CC20, true),
    case("fmla v0.4s", 0x4E22_CC20, true),
    case("fmla v0.2d", 0x4E62_CC20, true),
    case("fmls v0.2s", 0x0EA2_CC20, true),
    case("fmls v0.4s", 0x4EA2_CC20, true),
    case("fmls v0.2d", 0x4EE2_CC20, true),
];

/// NEON words the templates deliberately do not claim: they must keep the old path.
const UNCLAIMED: &[(&str, u32)] = &[
    ("fmla v0.4h", 0x0E42_0C20),
    ("sli v0.4s #3", 0x6F23_5420),
    ("sqadd d0, d1, d2", 0x5EE2_0C20),
    ("uqsub d0, d1, d2", 0x7EE2_2C20),
    ("add d0, d1, d2", 0x5EE2_8420),
    ("sub d0, d1, d2", 0x7EE2_8420),
    ("cmeq d0, d1, d2", 0x7EE2_8C20),
    ("cmgt d0, d1, d2", 0x5EE2_3420),
    ("ushl v0.2d", 0x6EE2_4420),
];

/// The complete architectural state comparison, including the vector file and FPSR.
fn assert_same(label: &str, t0: &CpuState, t1: &CpuState, mem0: &[u8], mem1: &[u8]) {
    for reg in 0..31 {
        assert_eq!(t0.x[reg], t1.x[reg], "{label}: x{reg} differs");
    }
    assert_eq!(t0.sp, t1.sp, "{label}: sp differs");
    assert_eq!(t0.pc, t1.pc, "{label}: pc differs");
    assert_eq!(t0.nzcv, t1.nzcv, "{label}: nzcv differs");
    assert_eq!(t0.fpcr, t1.fpcr, "{label}: fpcr differs");
    assert_eq!(
        t0.fpsr, t1.fpsr,
        "{label}: fpsr differs (T0 {:#x}, T1 {:#x})",
        t0.fpsr, t1.fpsr
    );
    for reg in 0..32 {
        assert_eq!(
            t0.v[reg], t1.v[reg],
            "{label}: v{reg} differs (T0 {:#034x}, T1 {:#034x})",
            t0.v[reg], t1.v[reg]
        );
        assert_eq!(
            t0.z[reg], t1.z[reg],
            "{label}: z{reg} differs (a V write must zero the upper Z storage)"
        );
    }
    t0.assert_vz_alias();
    t1.assert_vz_alias();
    assert_eq!(mem0, mem1, "{label}: guest memory differs");
}

/// What one T1 run did.
struct T1Outcome {
    state: CpuState,
    stats: T1Stats,
    refused: usize,
}

/// Run the same program on T0 and on T1 over one shared memory image.
///
/// The two runs must see the same guest addresses: the block's final PC and any pointer held
/// in a register are compared with T0, so a second allocation with a different host base would
/// make the comparison meaningless.
fn run_pair(
    words: &[u32],
    data: &[u8],
    setup: &dyn Fn(u64) -> CpuState,
    config: T1Config,
) -> (CpuState, Vec<u8>, T1Outcome, Vec<u8>) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    mem.install_bytes(DATA_OFF, data);
    let initial = mem.snapshot();

    let mut t0 = setup(mem.base());
    t0.pc = mem.addr(CODE_OFF);
    let mut steps = 0;
    loop {
        match rox_interp::step_with(&mut t0, &mut mem, &Persona::MAX) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 100_000, "T0 did not stop");
    }
    let mem0 = mem.snapshot();
    mem.restore(&initial);

    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut refused = 0usize;
    let mut steps = 0;
    loop {
        let pc = state.pc;
        let compiled = match blocks.get(&pc) {
            Some(block) => Ok(*block),
            None => jit
                .compile(&mut cache, &state, &mem, pc, Persona::MAX)
                .inspect(|block| {
                    blocks.insert(pc, *block);
                }),
        };
        match compiled {
            Ok(block) => {
                let exit = jit
                    .run_block_with_mem(&block, &mut state, &mut mem)
                    .unwrap_or_else(|error| panic!("block at {pc:#x} failed: {error}"));
                if !exit.is_continue() {
                    break;
                }
            }
            Err(_) => {
                // The dispatcher's contract for a refused block: one T0 step.
                refused += 1;
                match rox_interp::step_with(&mut state, &mut mem, &Persona::MAX) {
                    Ok(()) => {}
                    Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
                    Err(other) => panic!("T0 fallback trapped: {other:?}"),
                }
            }
        }
        steps += 1;
        assert!(steps < 100_000, "T1 did not stop");
    }
    let stats = jit.stats();
    let mem1 = mem.snapshot();
    (
        t0,
        mem0,
        T1Outcome {
            state,
            stats,
            refused,
        },
        mem1,
    )
}

/// One case on one seed: compare T0 and T1 and return the T1 outcome.
fn compare(
    label: &str,
    words: &[u32],
    setup: &dyn Fn(u64) -> CpuState,
    config: T1Config,
) -> T1Outcome {
    let (t0, mem0, outcome, mem1) = run_pair(words, &[], setup, config);
    assert_same(label, &t0, &outcome.state, &mem0, &mem1);
    outcome
}
/// An instruction without a native template takes the old path: the single-instruction helper
/// call when its class is live (every register-only NEON word under the default
/// configuration), otherwise the whole-block refusal.
fn assert_fallback(label: &str, outcome: &T1Outcome) {
    assert_eq!(
        outcome.refused + outcome.stats.helper_sites as usize,
        1,
        "{label}: expected exactly one helper site or one refused block"
    );
}

/// A deterministic xorshift generator, so a failure reproduces.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn u128(&mut self) -> u128 {
        (u128::from(self.next()) << 64) | u128::from(self.next())
    }
}

/// Interesting vector patterns: boundaries, sign bits, zeros and random data.
fn integer_patterns() -> Vec<u128> {
    let mut patterns = vec![
        0u128,
        u128::MAX,
        0x8000_0000_0000_0000_0000_0000_0000_0000u128,
        0x0101_0101_0101_0101_0101_0101_0101_0101u128,
        0x7F7F_7F7F_7F7F_7F7F_7F7F_7F7F_7F7F_7F7Fu128,
        0x8080_8080_8080_8080_8080_8080_8080_8080u128,
        0x00FF_00FF_00FF_00FF_00FF_00FF_00FF_00FFu128,
        0xFF00_FF00_FF00_FF00_FF00_FF00_FF00_FF00u128,
        0x0000_0000_8000_0000_0000_0000_8000_0000u128,
        0xFFFF_FFFF_7FFF_FFFF_FFFF_FFFF_7FFF_FFFFu128,
    ];
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    for _ in 0..12 {
        patterns.push(rng.u128());
    }
    patterns
}

/// Floating-point patterns: normals, subnormals, infinities, quiet and signalling NaNs,
/// signed zeros and the smallest normal - the cases the fast path and the fallback split.
fn float_patterns(double: bool) -> Vec<u128> {
    let mut lanes = Vec::new();
    if double {
        lanes.extend_from_slice(&[
            0x0000_0000_0000_0000u64,
            0x8000_0000_0000_0000u64,
            0x3FF0_0000_0000_0000u64,
            0xBFF0_0000_0000_0000u64,
            0x4008_0000_0000_0000u64,
            0x7FF0_0000_0000_0000u64,
            0xFFF0_0000_0000_0000u64,
            0x7FF8_0000_0000_0000u64,
            0x7FF4_0000_0000_0000u64,
            0x0010_0000_0000_0000u64,
            0x000F_FFFF_FFFF_FFFFu64,
            0x7FEF_FFFF_FFFF_FFFFu64,
            0x0000_0000_0000_0001u64,
            0x3FE0_0000_0000_0000u64,
        ]);
    } else {
        lanes.extend(
            [
                0x0000_0000u32,
                0x8000_0000u32,
                0x3F80_0000u32,
                0xBF80_0000u32,
                0x4040_0000u32,
                0x7F80_0000u32,
                0xFF80_0000u32,
                0x7FC0_0000u32,
                0x7FA0_0000u32,
                0x0080_0000u32,
                0x007F_FFFFu32,
                0x7F7F_FFFFu32,
                0x0000_0001u32,
                0x3F00_0000u32,
            ]
            .map(u64::from),
        );
    }
    let mut rng = Rng(0x0F1E_2D3C_4B5A_6978);
    let mut patterns = Vec::new();
    for lane in &lanes {
        // A broadcast and a mixed vector of the pattern with random data.
        if double {
            patterns.push(u128::from(*lane) | (u128::from(*lane) << 64));
            patterns.push(u128::from(*lane) | (rng.u128() & !(u64::MAX as u128)));
        } else {
            let lane = *lane as u32;
            let pair = u64::from(lane) | (u64::from(lane) << 32);
            patterns.push(u128::from(pair) | (u128::from(pair) << 64));
            patterns.push(u128::from(lane) | (rng.u128() & !(u64::MAX as u128)));
        }
    }
    for _ in 0..12 {
        patterns.push(rng.u128());
    }
    patterns
}

/// Seed the vector file and a nonzero FPSR so the templates have to OR into it.
fn seed(patterns: &[u128], index: usize) -> CpuState {
    let mut state = CpuState::new();
    // Write through the accessor so the Z view starts out as the seeded V registers' upper
    // half rather than the raw zero storage: a template that only updated V would then leave
    // a visible difference in the Z comparison.
    state.set_vr(1, patterns[index % patterns.len()]);
    state.set_vr(2, patterns[(index * 7 + 3) % patterns.len()]);
    state.set_vr(0, patterns[(index * 13 + 5) % patterns.len()]);
    for reg in 3..32 {
        state.set_vr(
            reg,
            patterns[(index * 17 + reg as usize * 3) % patterns.len()],
        );
    }
    state.fpsr = 0x10;
    state
}
#[test]
fn integer_encodings_match_t0_every_form() {
    let patterns = integer_patterns();
    for case in CASES.iter().filter(|case| !case.float) {
        for index in 0..patterns.len() {
            let words = [case.word, SVC0];
            let label = format!("{} #{index}", case.name);
            let setup = |_base: u64| seed(&patterns, index);
            let outcome = compare(&label, &words, &setup, T1Config::default());
            assert_eq!(outcome.refused, 0, "{label}: the block was refused");
            assert_eq!(
                outcome.stats.native_neon_sites, 1,
                "{label}: expected exactly one native NEON template"
            );
            assert_eq!(
                outcome.stats.native_neon_fallbacks, 0,
                "{label}: an integer template has no fallback"
            );
        }
    }
}

#[test]
fn float_encodings_match_t0_every_form_and_fpsr() {
    for case in CASES.iter().filter(|case| case.float) {
        let double = case.name.ends_with("2d");
        let patterns = float_patterns(double);
        for index in 0..patterns.len() {
            let words = [case.word, SVC0];
            let label = format!("{} #{index}", case.name);
            // Alternate FPSR.IXC so both the MXCSR-free path and the flag-exact path run.
            let setup = |_base: u64| {
                let mut state = seed(&patterns, index);
                if index % 2 == 1 {
                    state.fpsr = 0;
                }
                state
            };
            let outcome = compare(&label, &words, &setup, T1Config::default());
            assert_eq!(outcome.refused, 0, "{label}: the block was refused");
            assert_eq!(
                outcome.stats.native_neon_sites, 1,
                "{label}: expected exactly one native NEON template"
            );
            assert_eq!(
                outcome.stats.native_neon_fallbacks, 1,
                "{label}: every floating-point template carries one cold fallback"
            );
        }
    }
}

#[test]
fn special_float_operands_take_the_helper_fallback() {
    // NaN, infinity and invalid operations must produce the interpreter's payloads and FPSR.
    let cases = [
        (
            "fadd v0.4s  inf + -inf",
            0x4E22_D420u32,
            0x7F80_0000_7F80_0000_7F80_0000_7F80_0000u128,
            0xFF80_0000_FF80_0000_FF80_0000_FF80_0000,
        ),
        (
            "fmul v0.4s  0 * inf",
            0x6E22_DC20,
            0x0000_0000_0000_0000_0000_0000_0000_0000,
            0x7F80_0000_7F80_0000_7F80_0000_7F80_0000,
        ),
        (
            "fdiv v0.4s  0 / 0",
            0x6E22_FC20,
            0x0000_0000_0000_0000_0000_0000_0000_0000,
            0x0000_0000_0000_0000_0000_0000_0000_0000,
        ),
        (
            "fdiv v0.4s  1 / 0",
            0x6E22_FC20,
            0x3F80_0000_3F80_0000_3F80_0000_3F80_0000,
            0x0000_0000_0000_0000_0000_0000_0000_0000,
        ),
        (
            "fadd v0.4s  qnan",
            0x4E22_D420,
            0x7FC0_1234_7FC0_1234_7FC0_1234_7FC0_1234,
            0x3F80_0000_3F80_0000_3F80_0000_3F80_0000,
        ),
        (
            "fadd v0.4s  snan",
            0x4E22_D420,
            0x7F80_0001_7F80_0001_7F80_0001_7F80_0001,
            0x3F80_0000_3F80_0000_3F80_0000_3F80_0000,
        ),
    ];
    for (label, word, v1, v2) in cases {
        let words = [word, SVC0];
        let setup = move |_base: u64| {
            let mut state = CpuState::new();
            state.set_vr(1, v1);
            state.set_vr(2, v2);
            state.set_vr(0, u128::MAX);
            state.fpsr = 0x10;
            state
        };
        let outcome = compare(label, &words, &setup, T1Config::default());
        assert_eq!(
            outcome.stats.native_neon_fallbacks, 1,
            "{label}: no fallback"
        );
    }
}

#[test]
fn non_default_fpcr_takes_the_helper_fallback() {
    let cases = [
        ("flush to zero", 0x0100_0000u32),
        ("default nan", 0x0200_0000),
        ("round toward plus infinity", 0x0040_0000),
        ("round toward minus infinity", 0x0080_0000),
        ("half precision fz", 0x0003_0000),
    ];
    let patterns = float_patterns(false);
    for (label, fpcr) in cases {
        let words = [0x4E22_D420u32, SVC0]; // fadd v0.4s
        let patterns = patterns.clone();
        let setup = move |_base: u64| {
            let mut state = seed(&patterns, 4);
            state.fpcr = fpcr;
            state
        };
        let outcome = compare(label, &words, &setup, T1Config::default());
        assert_eq!(
            outcome.stats.native_neon_fallbacks, 1,
            "{label}: the FPCR guard must route through the helper"
        );
    }
}

#[test]
fn mixed_scalar_and_neon_block_stays_in_the_jit() {
    // add x0, x0, #1 ; add v0.4s, v1.4s, v2.4s ; eor v3.16b, v0.16b, v2.16b ;
    // fmul v4.4s, v3.4s, v1.4s ; subs x0, x0, #7 ; svc #0
    let words = [
        0x9100_0400u32, // add x0, x0, #1
        0x4E22_8420,    // add v0.4s, v1.4s, v2.4s
        0x6E22_1C20,    // eor v3.16b, v0.16b, v2.16b
        0x6E22_DC20,    // fmul v4.4s, v3.4s, v1.4s
        0xF100_1C00,    // subs x0, x0, #7
        SVC0,
    ];
    let patterns = integer_patterns();
    let setup = |_base: u64| {
        let mut state = seed(&patterns, 2);
        state.x[0] = 6;
        state
    };
    let outcome = compare("mixed block", &words, &setup, T1Config::default());
    assert_eq!(outcome.refused, 0, "no block was refused");
    assert_eq!(outcome.state.x[0], 0, "1 + 6 - 7 = 0");
    assert_eq!(
        outcome.stats.native_neon_sites, 3,
        "the three NEON instructions are native templates"
    );
    assert_eq!(
        outcome.stats.native_neon_fallbacks, 1,
        "only the floating-point template carries a fallback"
    );
}

#[test]
fn kill_switch_restores_the_whole_block_refusal() {
    let patterns = integer_patterns();
    let config = T1Config {
        native_neon: false,
        ..T1Config::default()
    };
    for case in CASES.iter().filter(|case| !case.float) {
        let words = [case.word, SVC0];
        let label = format!("{} (kill switch)", case.name);
        let setup = |_base: u64| seed(&patterns, 3);
        let outcome = compare(&label, &words, &setup, config);
        assert_eq!(
            outcome.stats.native_neon_sites, 0,
            "{label}: no native template with the switch off"
        );
        assert_fallback(&label, &outcome);
    }
}

#[test]
fn unclaimed_neon_words_are_not_native() {
    let patterns = integer_patterns();
    for (name, word) in UNCLAIMED {
        let words = [*word, SVC0];
        let setup = |_base: u64| seed(&patterns, 1);
        let outcome = compare(name, &words, &setup, T1Config::default());
        assert_eq!(
            outcome.stats.native_neon_sites, 0,
            "{name}: claimed by mistake"
        );
        assert_fallback(name, &outcome);
    }
}

/// The LD1R encodings: (label, word, whether a register post-index is used).
const LD1R_CASES: &[(&str, u32, bool)] = &[
    ("ld1r v0.16b", 0x4D40_C000, false),
    ("ld1r v0.8b", 0x0D40_C000, false),
    ("ld1r v0.8h", 0x4D40_C400, false),
    ("ld1r v0.4h", 0x0D40_C400, false),
    ("ld1r v0.4s", 0x4D40_C800, false),
    ("ld1r v0.2s", 0x0D40_C800, false),
    ("ld1r v0.2d", 0x4D40_CC00, false),
    ("ld1r v0.16b [x0],#1", 0x4DDF_C000, false),
    ("ld1r v0.8h [x0],#2", 0x4DDF_C400, false),
    ("ld1r v0.4s [x0],#4", 0x4DDF_C800, false),
    ("ld1r v0.2d [x0],#8", 0x4DDF_CC00, false),
    ("ld1r v5.16b [x0],x1", 0x4DC1_C005, true),
    ("ld1r v0.16b [x0],x0", 0x4DC0_C000, true),
    ("ld1r v0.8h [x5],#2", 0x4DDF_C4A0, false),
    ("ld1r v0.4s [x5],x6", 0x4DC6_C8A0, true),
    ("ld1r v0.16b [x5],x5", 0x4DC5_C0A0, true),
    ("ld1r v0.8b [x6]", 0x0D40_C0C0, false),
    ("ld1r v0.4s [sp],#4", 0x4DDF_CBE0, false),
];

/// The data the replicate loads read: sign boundaries, zeros and small counts.
const LD1R_DATA: &[u8] = &[
    0x00, 0x80, 0xFF, 0x7F, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C,
];

fn ld1r_setup(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.x[0] = base + DATA_OFF as u64;
    state.x[1] = 8;
    state.x[5] = base + DATA_OFF as u64;
    state.x[6] = base + DATA_OFF as u64;
    state.sp = base + DATA_OFF as u64 + 3;
    state.set_vr(0, u128::MAX);
    state.set_vr(5, u128::MAX);
    state
}

#[test]
fn ld1r_matches_t0_for_every_form_and_writeback() {
    for &(label, word, _) in LD1R_CASES {
        let words = [word, SVC0];
        let (t0, mem0, outcome, mem1) = run_pair(
            &words,
            LD1R_DATA,
            &|base| ld1r_setup(base),
            T1Config::default(),
        );
        assert_same(label, &t0, &outcome.state, &mem0, &mem1);
        assert_eq!(outcome.refused, 0, "{label}: the block was refused");
        assert_eq!(
            outcome.stats.native_neon_sites, 1,
            "{label}: expected one native replicate load"
        );
        assert_eq!(
            outcome.stats.native_neon_fallbacks, 0,
            "{label}: the replicate load has no fallback"
        );
    }
}

#[test]
fn ld1r_kill_switch_restores_the_whole_block_refusal() {
    let config = T1Config {
        native_neon: false,
        ..T1Config::default()
    };
    for &(label, word, _) in LD1R_CASES {
        let words = [word, SVC0];
        let outcome = {
            let (t0, mem0, outcome, mem1) =
                run_pair(&words, LD1R_DATA, &|base| ld1r_setup(base), config);
            assert_same(label, &t0, &outcome.state, &mem0, &mem1);
            outcome
        };
        assert_eq!(
            outcome.stats.native_neon_sites, 0,
            "{label}: no native template with the switch off"
        );
        assert_fallback(label, &outcome);
    }
}

/// The `SSHL/USHL` encodings: (label, word, element width, signed).
const SHIFT_REG_CASES: &[(&str, u32, u8, bool)] = &[
    ("sshl v0.16b", 0x4E22_4420, 8, true),
    ("sshl v0.8b", 0x0E22_4420, 8, true),
    ("sshl v0.8h", 0x4E62_4420, 16, true),
    ("sshl v0.4h", 0x0E62_4420, 16, true),
    ("ushl v0.16b", 0x6E22_4420, 8, false),
    ("ushl v0.8b", 0x2E22_4420, 8, false),
    ("ushl v0.8h", 0x6E62_4420, 16, false),
    ("ushl v0.4h", 0x2E62_4420, 16, false),
];

/// A vector whose live shift bytes are all `shift`; the ignored high element bytes are not
/// the same, so a template that reads them fails.
fn uniform_shift(size: u8, shift: i8) -> u128 {
    let mut bytes = [0u8; 16];
    if size == 8 {
        bytes.fill(shift as u8);
    } else {
        for lane in 0..8 {
            bytes[2 * lane] = shift as u8;
            bytes[2 * lane + 1] = 0xA5;
        }
    }
    u128::from_le_bytes(bytes)
}

#[test]
fn shift_by_register_uniform_matches_t0() {
    let patterns = integer_patterns();
    for &(label, word, size, _) in SHIFT_REG_CASES {
        for (index, shift) in [-16i8, -9, -8, -7, -3, -1, 0, 1, 3, 7, 8, 15]
            .into_iter()
            .enumerate()
        {
            let words = [word, SVC0];
            let count = uniform_shift(size, shift);
            let setup = |_base: u64| {
                let mut state = seed(&patterns, index);
                state.set_vr(2, count);
                state
            };
            let outcome = compare(label, &words, &setup, T1Config::default());
            assert_eq!(outcome.refused, 0, "{label} {shift}: block refused");
            assert_eq!(
                outcome.stats.native_neon_sites, 1,
                "{label} {shift}: expected one template"
            );
            assert_eq!(
                outcome.stats.native_neon_fallbacks, 1,
                "{label} {shift}: the template owns its helper fallback"
            );
        }
    }
}

#[test]
fn shift_by_register_per_lane_falls_back_to_the_helper() {
    let patterns = integer_patterns();
    for &(label, word, size, _) in SHIFT_REG_CASES {
        for index in 0..patterns.len().min(8) {
            // Make the live shift bytes differ lane by lane: some positive, some negative.
            let mut bytes = patterns[index].to_le_bytes();
            let width = if size == 8 { 1 } else { 2 };
            for lane in 0..16 / width {
                bytes[lane * width] = if lane % 2 == 0 {
                    lane as u8
                } else {
                    0xF0 | lane as u8
                };
            }
            let count = u128::from_le_bytes(bytes);
            let words = [word, SVC0];
            let setup = |_base: u64| {
                let mut state = seed(&patterns, index);
                state.set_vr(2, count);
                state
            };
            let outcome = compare(label, &words, &setup, T1Config::default());
            assert_eq!(outcome.refused, 0, "{label} #{index}: block refused");
            assert_eq!(
                outcome.stats.native_neon_sites, 1,
                "{label} #{index}: expected one template"
            );
            assert_eq!(
                outcome.stats.native_neon_fallbacks, 1,
                "{label} #{index}: the helper is the fallback"
            );
        }
    }
}

#[test]
fn shift_by_register_kill_switch_restores_the_refusal() {
    let config = T1Config {
        native_neon: false,
        ..T1Config::default()
    };
    let patterns = integer_patterns();
    for &(label, word, size, _) in SHIFT_REG_CASES {
        let words = [word, SVC0];
        let count = uniform_shift(size, 2);
        let setup = |_base: u64| {
            let mut state = seed(&patterns, 4);
            state.set_vr(2, count);
            state
        };
        let outcome = compare(label, &words, &setup, config);
        assert_eq!(
            outcome.stats.native_neon_sites, 0,
            "{label}: no native template with the switch off"
        );
        assert_fallback(label, &outcome);
    }
}

#[test]
fn zero_quantity_forms_zero_the_upper_half() {
    // A Q = 0 destination write must clear the upper 64 bits of the vector register, which is
    // what the interpreter's `simd_vec_mask(false)` does.
    let patterns = integer_patterns();
    for case in CASES
        .iter()
        .filter(|case| !case.float && !case.name.contains(".2d"))
    {
        let words = [case.word, SVC0];
        let label = format!("{} upper half", case.name);
        let setup = |_base: u64| seed(&patterns, 9);
        compare(&label, &words, &setup, T1Config::default());
    }
}

#[test]
fn native_advsimd_writes_zero_the_upper_z_storage() {
    // A native template must not only update the V slot: because Vn is the low 128 bits of Zn,
    // the architectural write covers the whole Z register with the upper 192 bits zeroed. Seed
    // Z0 with a non-zero upper half (the shape a prior frame restore or an SVE write leaves) and
    // check that both tiers clear it and stay alias-consistent.
    let patterns = integer_patterns();
    let setup = |_base: u64| {
        let mut state = seed(&patterns, 3);
        state.z[0] = ZReg::from_bytes(&[0xa5; ZREG_BYTES]);
        state
    };
    for word in [0x4E22_8420u32, 0x6EA2_8420, 0x4EE2_8420, 0x0E22_8420] {
        let words = [word, SVC0];
        let label = format!("z alias {word:#010x}");
        let outcome = compare(&label, &words, &setup, T1Config::default());
        let state = &outcome.state;
        assert_eq!(state.zr(0).low_u128(), state.vr(0), "{label}: low alias");
        assert!(
            state.zr(0).words[2..].iter().all(|word| *word == 0),
            "{label}: an Advanced SIMD write zeroes Z above bit 127"
        );
        state.assert_vz_alias();
    }
}

#[test]
fn mixed_new_family_block_stays_in_the_jit() {
    // One block that touches every new register-only family: min/max, absolute difference,
    // saturating subtract, halving, rounding halving, vector multiply, by-element MLA,
    // across-lane reductions and the accumulating absolute difference.
    let words = [
        0x4EA2_6420, // smax v0.4s, v1.4s, v2.4s
        0x4E22_7420, // sabd v0.16b, v1.16b, v2.16b
        0x6EA2_2C20, // uqsub v0.4s, v1.4s, v2.4s
        0x4E62_0420, // shadd v0.8h, v1.8h, v2.8h
        0x6E22_1420, // urhadd v0.16b, v1.16b, v2.16b
        0x4E22_9C20, // mul v0.16b, v1.16b, v2.16b
        0x6FA2_0820, // mla v0.4s, v1.4s, v2.s[3]
        0x4EB1_B820, // addv s0, v1.4s
        0x4E30_A820, // smaxv b0, v1.16b
        0x6E71_A820, // uminv h0, v1.8h
        0x4E22_7C20, // saba v0.16b, v1.16b, v2.16b
        SVC0,
    ];
    let patterns = integer_patterns();
    let setup = |_base: u64| seed(&patterns, 6);
    let outcome = compare("new family block", &words, &setup, T1Config::default());
    assert_eq!(outcome.refused, 0, "no block was refused");
    assert_eq!(
        outcome.stats.native_neon_sites, 11,
        "every instruction is a native template"
    );
    assert_eq!(
        outcome.stats.native_neon_fallbacks, 0,
        "none of these integer templates has a fallback"
    );
}

/// The second wave of register-only templates (src/neon/extra.rs), assembled with
/// aarch64-linux-gnu-as 2.42.
const EXTRA_CASES: &[Case] = &[
    case("ushl v0.4s, v1.4s, v2.4s", 0x6ea2_4420, false),
    case("sshl v0.4s, v1.4s, v2.4s", 0x4ea2_4420, false),
    case("ushl v0.2s, v1.2s, v2.2s", 0x2ea2_4420, false),
    case("sshl v0.2s, v1.2s, v2.2s", 0x0ea2_4420, false),
    case("clz v0.4s, v1.4s", 0x6ea0_4820, false),
    case("clz v0.2s, v2.2s", 0x2ea0_4840, false),
    case("sxtl v0.2d, v1.2s", 0x0f20_a420, false),
    case("sxtl2 v0.2d, v1.4s", 0x4f20_a420, false),
    case("uxtl v0.8h, v1.8b", 0x2f08_a420, false),
    case("uxtl2 v0.4s, v1.8h", 0x6f10_a420, false),
    case("sshll v0.4s, v1.4h, #3", 0x0f13_a420, false),
    case("ushll2 v0.2d, v1.4s, #31", 0x6f3f_a420, false),
    case("sshll2 v0.8h, v1.16b, #7", 0x4f0f_a420, false),
    case("addp d0, v1.2d", 0x5ef1_b820, false),
    case("mov d0, v1.d[1]", 0x5e18_0420, false),
    case("mov d0, v1.d[0]", 0x5e08_0420, false),
    case("mov s0, v1.s[3]", 0x5e1c_0420, false),
    case("mov h0, v1.h[5]", 0x5e16_0420, false),
    case("mov b0, v1.b[13]", 0x5e1b_0420, false),
    case("mov s5, v0.s[2]", 0x5e14_0405, false),
    case("fmov d0, #1.000000000000000000e+00", 0x1e6e_1000, false),
    case("fmov s0, #-1.250000000000000000e-01", 0x1e38_1000, false),
    case("fmov d5, #3.100000000000000000e+01", 0x1e67_f005, false),
    case("fmov s9, #2.500000000000000000e+00", 0x1e20_9009, false),
    case("usra v0.4s, v1.4s, #3", 0x6f3d_1420, false),
    case("usra v0.2s, v1.2s, #32", 0x2f20_1420, false),
    case("usra v0.8h, v1.8h, #9", 0x6f17_1420, false),
    case("usra v0.4h, v1.4h, #16", 0x2f10_1420, false),
    case("usra v0.2d, v1.2d, #17", 0x6f6f_1420, false),
    case("usra v0.2d, v1.2d, #64", 0x6f40_1420, false),
    case("ssra v0.4s, v1.4s, #31", 0x4f21_1420, false),
    case("ssra v0.2s, v1.2s, #32", 0x0f20_1420, false),
    case("ssra v0.8h, v1.8h, #1", 0x4f1f_1420, false),
    case("ssra v0.4h, v1.4h, #16", 0x0f10_1420, false),
    case("usra v0.16b, v1.16b, #1", 0x6f0f_1420, false),
    case("usra v0.16b, v1.16b, #7", 0x6f09_1420, false),
    case("usra v0.16b, v1.16b, #8", 0x6f08_1420, false),
    case("usra v0.8b, v1.8b, #5", 0x2f0b_1420, false),
    case("usra v0.16b, v0.16b, #2", 0x6f0e_1400, false),
    case("ssra v0.16b, v1.16b, #1", 0x4f0f_1420, false),
    case("ssra v0.16b, v1.16b, #7", 0x4f09_1420, false),
    case("ssra v0.16b, v1.16b, #8", 0x4f08_1420, false),
    case("ssra v0.8b, v1.8b, #2", 0x0f0e_1420, false),
    case("ssra v0.8b, v1.8b, #8", 0x0f08_1420, false),
    case("ssra v0.16b, v0.16b, #3", 0x4f0d_1400, false),
    case("fneg d1, d1", 0x1e61_4021, false),
    case("fabs s2, s2", 0x1e20_c042, false),
    case("shll v0.8h, v1.8b, #8", 0x2e21_3820, false),
    case("shll2 v0.8h, v1.16b, #8", 0x6e21_3820, false),
    case("shll v0.4s, v1.4h, #16", 0x2e61_3820, false),
    case("shll2 v0.4s, v1.8h, #16", 0x6e61_3820, false),
    case("shll v0.2d, v1.2s, #32", 0x2ea1_3820, false),
    case("shll2 v0.2d, v1.4s, #32", 0x6ea1_3820, false),
    case("shll2 v24.8h, v22.16b, #8", 0x6e21_3ad8, false),
    case("mla v0.16b, v1.16b, v2.16b", 0x4e22_9420, false),
    case("mla v0.8b, v1.8b, v2.8b", 0x0e22_9420, false),
    case("mla v0.8h, v1.8h, v2.8h", 0x4e62_9420, false),
    case("mla v0.4h, v1.4h, v2.4h", 0x0e62_9420, false),
    case("mla v0.4s, v1.4s, v2.4s", 0x4ea2_9420, false),
    case("mla v0.2s, v1.2s, v2.2s", 0x0ea2_9420, false),
    case("mls v0.16b, v1.16b, v2.16b", 0x6e22_9420, false),
    case("mls v0.8h, v1.8h, v2.8h", 0x6e62_9420, false),
    case("mls v0.2s, v1.2s, v2.2s", 0x2ea2_9420, false),
    case("movi v0.16b, #0x5a", 0x4f02_e740, false),
    case("movi v0.8b, #0xa5", 0x0f05_e4a0, false),
    case("movi v0.4s, #0x12, lsl #8", 0x4f00_2640, false),
    case("movi v0.2s, #0x34, lsl #24", 0x0f01_6680, false),
    case("movi v0.8h, #0x56", 0x4f02_86c0, false),
    case("movi v0.4h, #0x78, lsl #8", 0x0f03_a700, false),
    case("movi v0.4s, #0x9a, msl #8", 0x4f04_c740, false),
    case("movi v0.4s, #0xbc, msl #16", 0x4f05_d780, false),
    case("movi v0.2d, #0xff00ff0000ff00ff", 0x6f05_e4a0, false),
    case("movi d0, #0xffff00ff0000ff", 0x2f03_e520, false),
    case("mvni v0.4s, #0x12, lsl #16", 0x6f00_4640, false),
    case("mvni v0.4h, #0x34", 0x2f01_8680, false),
    case("mvni v0.2s, #0x56, msl #8", 0x2f02_c6c0, false),
    case("orr v0.4s, #0x12, lsl #8", 0x4f00_3640, false),
    case("orr v0.4h, #0x34, lsl #8", 0x0f01_b680, false),
    case("orr v0.2s, #0x77", 0x0f03_16e0, false),
    case("bic v0.8h, #0xff, lsl #8", 0x6f07_b7e0, false),
    case("bic v0.4s, #0x81", 0x6f04_1420, false),
    case("bic v0.2s, #0x81, lsl #16", 0x2f04_5420, false),
    case("fmov v0.4s, #1.000000000000000000e+00", 0x4f03_f600, false),
    case("fmov v0.2s, #-1.250000000000000000e-01", 0x0f06_f400, false),
    case("fmov v0.2d, #3.100000000000000000e+01", 0x6f01_f7e0, false),
    case("saddl v0.8h, v1.8b, v2.8b", 0x0e22_0020, false),
    case("saddl2 v0.8h, v1.16b, v2.16b", 0x4e22_0020, false),
    case("uaddl v0.4s, v1.4h, v2.4h", 0x2e62_0020, false),
    case("uaddl2 v0.2d, v1.4s, v2.4s", 0x6ea2_0020, false),
    case("ssubl v0.2d, v1.2s, v2.2s", 0x0ea2_2020, false),
    case("usubl2 v0.8h, v1.16b, v2.16b", 0x6e22_2020, false),
    case("saddw v0.4s, v1.4s, v2.4h", 0x0e62_1020, false),
    case("uaddw v0.4s, v1.4s, v2.4h", 0x2e62_1020, false),
    case("uaddw2 v0.8h, v1.8h, v2.16b", 0x6e22_1020, false),
    case("ssubw2 v0.2d, v1.2d, v2.4s", 0x4ea2_3020, false),
    case("usubw v0.2d, v1.2d, v2.2s", 0x2ea2_3020, false),
    case("smull v0.8h, v1.8b, v2.8b", 0x0e22_c020, false),
    case("umull2 v0.8h, v1.16b, v2.16b", 0x6e22_c020, false),
    case("smull v0.4s, v1.4h, v2.4h", 0x0e62_c020, false),
    case("umull v0.4s, v1.4h, v2.4h", 0x2e62_c020, false),
    case("smull2 v0.2d, v1.4s, v2.4s", 0x4ea2_c020, false),
    case("umull v0.2d, v1.2s, v2.2s", 0x2ea2_c020, false),
    case("smlal v0.4s, v1.4h, v2.4h", 0x0e62_8020, false),
    case("smlal2 v0.4s, v1.8h, v2.8h", 0x4e62_8020, false),
    case("umlal v0.8h, v1.8b, v2.8b", 0x2e22_8020, false),
    case("umlal2 v0.2d, v1.4s, v2.4s", 0x6ea2_8020, false),
    case("smlsl v0.2d, v1.2s, v2.2s", 0x0ea2_a020, false),
    case("umlsl2 v0.4s, v1.8h, v2.8h", 0x6e62_a020, false),
    case("zip1 v0.16b, v1.16b, v2.16b", 0x4e02_3820, false),
    case("zip2 v0.16b, v1.16b, v2.16b", 0x4e02_7820, false),
    case("zip1 v0.8b, v1.8b, v2.8b", 0x0e02_3820, false),
    case("zip2 v0.8b, v1.8b, v2.8b", 0x0e02_7820, false),
    case("zip1 v0.8h, v1.8h, v2.8h", 0x4e42_3820, false),
    case("zip2 v0.4h, v1.4h, v2.4h", 0x0e42_7820, false),
    case("zip1 v0.4s, v1.4s, v2.4s", 0x4e82_3820, false),
    case("zip2 v0.2s, v1.2s, v2.2s", 0x0e82_7820, false),
    case("zip1 v0.2d, v1.2d, v2.2d", 0x4ec2_3820, false),
    case("zip2 v0.2d, v1.2d, v2.2d", 0x4ec2_7820, false),
    case("uzp1 v0.16b, v1.16b, v2.16b", 0x4e02_1820, false),
    case("uzp2 v0.16b, v1.16b, v2.16b", 0x4e02_5820, false),
    case("uzp1 v0.8b, v1.8b, v2.8b", 0x0e02_1820, false),
    case("uzp2 v0.4h, v1.4h, v2.4h", 0x0e42_5820, false),
    case("uzp1 v0.4s, v1.4s, v2.4s", 0x4e82_1820, false),
    case("uzp2 v0.2s, v1.2s, v2.2s", 0x0e82_5820, false),
    case("uzp1 v0.2d, v1.2d, v2.2d", 0x4ec2_1820, false),
    case("trn1 v0.16b, v1.16b, v2.16b", 0x4e02_2820, false),
    case("trn2 v0.8b, v1.8b, v2.8b", 0x0e02_6820, false),
    case("trn1 v0.8h, v1.8h, v2.8h", 0x4e42_2820, false),
    case("trn2 v0.4s, v1.4s, v2.4s", 0x4e82_6820, false),
    case("trn1 v0.2s, v1.2s, v2.2s", 0x0e82_2820, false),
    case("trn2 v0.2d, v1.2d, v2.2d", 0x4ec2_6820, false),
    case("addp v0.16b, v1.16b, v2.16b", 0x4e22_bc20, false),
    case("addp v0.8b, v1.8b, v2.8b", 0x0e22_bc20, false),
    case("addp v0.8h, v1.8h, v2.8h", 0x4e62_bc20, false),
    case("addp v0.4h, v1.4h, v2.4h", 0x0e62_bc20, false),
    case("addp v0.4s, v1.4s, v2.4s", 0x4ea2_bc20, false),
    case("addp v0.2s, v1.2s, v2.2s", 0x0ea2_bc20, false),
    case("addp v0.2d, v1.2d, v2.2d", 0x4ee2_bc20, false),
    case("smaxp v0.16b, v1.16b, v2.16b", 0x4e22_a420, false),
    case("umaxp v0.16b, v1.16b, v2.16b", 0x6e22_a420, false),
    case("umaxp v0.8b, v1.8b, v2.8b", 0x2e22_a420, false),
    case("sminp v0.8h, v1.8h, v2.8h", 0x4e62_ac20, false),
    case("uminp v0.4h, v1.4h, v2.4h", 0x2e62_ac20, false),
    case("uminp v0.16b, v1.16b, v2.16b", 0x6e22_ac20, false),
    case("smaxp v0.4s, v1.4s, v2.4s", 0x4ea2_a420, false),
    case("umaxp v0.2s, v1.2s, v2.2s", 0x2ea2_a420, false),
    case("cmhi v0.16b, v1.16b, v2.16b", 0x6e22_3420, false),
    case("cmhi v0.4h, v1.4h, v2.4h", 0x2e62_3420, false),
    case("cmhi v0.4s, v1.4s, v2.4s", 0x6ea2_3420, false),
    case("cmhi v0.2d, v1.2d, v2.2d", 0x6ee2_3420, false),
    case("cmhs v0.8b, v1.8b, v2.8b", 0x2e22_3c20, false),
    case("cmhs v0.8h, v1.8h, v2.8h", 0x6e62_3c20, false),
    case("cmhs v0.2s, v1.2s, v2.2s", 0x2ea2_3c20, false),
    case("cmhs v0.2d, v1.2d, v2.2d", 0x6ee2_3c20, false),
    case("cmge v0.16b, v1.16b, v2.16b", 0x4e22_3c20, false),
    case("cmge v0.4s, v1.4s, v2.4s", 0x4ea2_3c20, false),
    case("cmge v0.2d, v1.2d, v2.2d", 0x4ee2_3c20, false),
    case("cmtst v0.16b, v1.16b, v2.16b", 0x4e22_8c20, false),
    case("cmtst v0.4h, v1.4h, v2.4h", 0x0e62_8c20, false),
    case("cmtst v0.2d, v1.2d, v2.2d", 0x4ee2_8c20, false),
    case("cmeq v0.16b, v1.16b, #0", 0x4e20_9820, false),
    case("cmeq v0.8b, v1.8b, #0", 0x0e20_9820, false),
    case("cmeq v0.2d, v1.2d, #0", 0x4ee0_9820, false),
    case("cmgt v0.8h, v1.8h, #0", 0x4e60_8820, false),
    case("cmge v0.4s, v1.4s, #0", 0x6ea0_8820, false),
    case("cmle v0.2s, v1.2s, #0", 0x2ea0_9820, false),
    case("cmlt v0.16b, v1.16b, #0", 0x4e20_a820, false),
    case("cmlt v0.2d, v1.2d, #0", 0x4ee0_a820, false),
    case("cmge v0.8b, v1.8b, #0", 0x2e20_8820, false),
    case("bic v0.16b, v1.16b, v2.16b", 0x4e62_1c20, false),
    case("bic v0.8b, v1.8b, v2.8b", 0x0e62_1c20, false),
    case("orn v0.16b, v1.16b, v2.16b", 0x4ee2_1c20, false),
    case("orn v0.8b, v1.8b, v2.8b", 0x0ee2_1c20, false),
    case("bsl v0.16b, v1.16b, v2.16b", 0x6e62_1c20, false),
    case("bsl v0.8b, v1.8b, v2.8b", 0x2e62_1c20, false),
    case("bit v0.16b, v1.16b, v2.16b", 0x6ea2_1c20, false),
    case("bit v0.8b, v1.8b, v2.8b", 0x2ea2_1c20, false),
    case("bif v0.16b, v1.16b, v2.16b", 0x6ee2_1c20, false),
    case("bif v0.8b, v1.8b, v2.8b", 0x2ee2_1c20, false),
    case("xtn v0.8b, v1.8h", 0x0e21_2820, false),
    case("xtn2 v0.16b, v1.8h", 0x4e21_2820, false),
    case("xtn v0.4h, v1.4s", 0x0e61_2820, false),
    case("xtn2 v0.4s, v1.2d", 0x4ea1_2820, false),
    case("shrn v0.8b, v1.8h, #4", 0x0f0c_8420, false),
    case("shrn2 v0.16b, v1.8h, #1", 0x4f0f_8420, false),
    case("shrn v0.4h, v1.4s, #16", 0x0f10_8420, false),
    case("shrn2 v0.8h, v1.4s, #7", 0x4f19_8420, false),
    case("shrn v0.2s, v1.2d, #32", 0x0f20_8420, false),
    case("shrn2 v0.4s, v1.2d, #3", 0x4f3d_8420, false),
    case("dup v0.16b, v1.b[5]", 0x4e0b_0420, false),
    case("dup v0.8b, v1.b[15]", 0x0e1f_0420, false),
    case("dup v0.8h, v1.h[3]", 0x4e0e_0420, false),
    case("dup v0.4h, v1.h[7]", 0x0e1e_0420, false),
    case("dup v0.4s, v1.s[2]", 0x4e14_0420, false),
    case("dup v0.2s, v1.s[1]", 0x0e0c_0420, false),
    case("dup v0.2d, v1.d[1]", 0x4e18_0420, false),
    case("mov v0.b[3], v1.b[9]", 0x6e07_4c20, false),
    case("mov v0.h[7], v1.h[0]", 0x6e1e_0420, false),
    case("mov v0.s[2], v1.s[3]", 0x6e14_6420, false),
    case("mov v0.d[1], v1.d[0]", 0x6e18_0420, false),
    case("ext v0.16b, v1.16b, v2.16b, #0", 0x6e02_0020, false),
    case("ext v0.16b, v1.16b, v2.16b, #5", 0x6e02_2820, false),
    case("ext v0.16b, v1.16b, v2.16b, #15", 0x6e02_7820, false),
    case("ext v0.8b, v1.8b, v2.8b, #3", 0x2e02_1820, false),
    case("ext v0.8b, v1.8b, v2.8b, #7", 0x2e02_3820, false),
    case("cnt v0.16b, v1.16b", 0x4e20_5820, false),
    case("cnt v0.8b, v1.8b", 0x0e20_5820, false),
    case("tbl v0.16b, {v1.16b}, v2.16b", 0x4e02_0020, false),
    case("tbl v0.8b, {v1.16b}, v2.8b", 0x0e02_0020, false),
];

#[test]
fn extra_integer_encodings_match_t0_every_form() {
    let patterns = integer_patterns();
    for case in EXTRA_CASES {
        for index in 0..patterns.len() {
            let words = [case.word, SVC0];
            let label = format!("{} #{index}", case.name);
            let setup = |_base: u64| seed(&patterns, index);
            let outcome = compare(&label, &words, &setup, T1Config::default());
            assert_eq!(outcome.refused, 0, "{label}: the block was refused");
            assert_eq!(
                outcome.stats.native_neon_sites, 1,
                "{label}: expected exactly one native NEON template"
            );
            assert_eq!(outcome.stats.helper_sites, 0, "{label}: no helper call");
        }
    }
}

/// With [T1Config::neon_z_alias] off (a persona without SVE/SME) the templates must still
/// produce exactly T0's V registers; only the unobservable Z storage may differ.
#[test]
fn extra_integer_encodings_without_z_alias_match_t0_v() {
    let patterns = integer_patterns();
    let config = T1Config {
        neon_z_alias: false,
        ..T1Config::default()
    };
    for case in EXTRA_CASES
        .iter()
        .chain(CASES.iter().filter(|case| !case.float))
    {
        for index in [0, 5, 13, 21] {
            let words = [case.word, SVC0];
            let label = format!("{} #{index} (no z alias)", case.name);
            let setup = |_base: u64| seed(&patterns, index);
            let (t0, mem0, outcome, mem1) = run_pair(&words, &[], &setup, config);
            assert_eq!(outcome.refused, 0, "{label}: the block was refused");
            assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
            assert_eq!(t0.x, outcome.state.x, "{label}: X differs");
            assert_eq!(t0.fpsr, outcome.state.fpsr, "{label}: FPSR differs");
            assert_eq!(mem0, mem1, "{label}: memory differs");
        }
    }
}

/// The templates that move a general register: DUP/INS (general), UMOV and FMOV.
const GPR_CASES: &[(&str, u32)] = &[
    ("fmov v0.d[1], x5", 0x9eaf_00a0),
    ("fmov x5, v1.d[1]", 0x9eae_0025),
    ("fmov v3.d[1], xzr", 0x9eaf_03e3),
    ("scvtf d0, x5", 0x9e62_00a0),
    ("scvtf d0, w5", 0x1e62_00a0),
    ("ucvtf d0, x5", 0x9e63_00a0),
    ("ucvtf d0, w5", 0x1e63_00a0),
    ("scvtf s0, x5", 0x9e22_00a0),
    ("scvtf s0, w5", 0x1e22_00a0),
    ("ucvtf s0, x5", 0x9e23_00a0),
    ("ucvtf s0, w5", 0x1e23_00a0),
    ("scvtf d3, xzr", 0x9e62_03e3),
    ("ucvtf s7, x19", 0x9e23_0267),
    ("dup v0.16b, w5", 0x4e01_0ca0),
    ("dup v0.8b, w5", 0x0e01_0ca0),
    ("dup v0.8h, w5", 0x4e02_0ca0),
    ("dup v0.4h, w5", 0x0e02_0ca0),
    ("dup v0.4s, w5", 0x4e04_0ca0),
    ("dup v0.2s, w5", 0x0e04_0ca0),
    ("dup v0.2d, x5", 0x4e08_0ca0),
    ("dup v0.4s, wzr", 0x4e04_0fe0),
    ("mov v0.b[3], w5", 0x4e07_1ca0),
    ("mov v0.h[6], w5", 0x4e1a_1ca0),
    ("mov v0.s[1], w5", 0x4e0c_1ca0),
    ("mov v0.d[1], x5", 0x4e18_1ca0),
    ("mov v0.d[0], xzr", 0x4e08_1fe0),
    ("umov w5, v1.b[3]", 0x0e07_3c25),
    ("umov w5, v1.b[15]", 0x0e1f_3c25),
    ("umov w5, v1.h[7]", 0x0e1e_3c25),
    ("mov w5, v1.s[2]", 0x0e14_3c25),
    ("mov x5, v1.d[1]", 0x4e18_3c25),
    ("mov w0, v1.s[0]", 0x0e04_3c20),
    ("mov x20, v1.d[0]", 0x4e08_3c34),
    ("fmov x5, d1", 0x9e66_0025),
    ("fmov w5, s1", 0x1e26_0025),
    ("fmov d0, x5", 0x9e67_00a0),
    ("fmov s0, w5", 0x1e27_00a0),
    ("fmov d0, xzr", 0x9e67_03e0),
    ("fmov x0, d1", 0x9e66_0020),
    ("fmov w19, s1", 0x1e26_0033),
    ("fmov s0, w0", 0x1e27_0000),
    ("fmov d0, x19", 0x9e67_0260),
];

#[test]
fn general_register_neon_forms_match_t0() {
    let patterns = integer_patterns();
    for (name, word) in GPR_CASES {
        for index in 0..patterns.len() {
            let words = [*word, SVC0];
            let label = format!("{name} #{index}");
            let setup = |_base: u64| {
                let mut state = seed(&patterns, index);
                for reg in 0..31 {
                    state.x[reg] =
                        (patterns[(index + reg * 5) % patterns.len()] >> (reg % 3 * 17)) as u64;
                }
                state
            };
            let outcome = compare(&label, &words, &setup, T1Config::default());
            assert_eq!(outcome.refused, 0, "{label}: the block was refused");
            assert_eq!(
                outcome.stats.native_neon_sites, 1,
                "{label}: expected exactly one native NEON template"
            );
        }
    }
}

/// UMOV/FMOV-to-general of a register the vector cache holds (written earlier in the block):
/// the lane is read straight from its xmm register.
#[test]
fn general_extract_from_cached_vector_matches_t0() {
    let patterns = integer_patterns();
    let extracts: Vec<(&str, u32)> = GPR_CASES
        .iter()
        .copied()
        .filter(|(name, _)| {
            name.contains("umov")
                || name.contains("fmov x")
                || name.contains("fmov w")
                || name.starts_with("mov w")
                || name.starts_with("mov x")
        })
        .filter(|(name, _)| {
            !name.contains("v0.d[1], x")
                && !name.contains("v3.d[1]")
                && !name.contains("fmov d")
                && !name.contains("fmov s")
        })
        .collect();
    assert!(extracts.len() >= 12);
    // Prefixes: v1 written alone, and v1 written after eight other registers so it sits in a
    // high cache register (xmm8..15 need a REX prefix).
    let eor = |d: u32| 0x6e22_1c00 | d | (d << 5) & 0x3e0; // eor vd.16b, vd.16b, v2.16b
    let mut high = Vec::new();
    for d in 10..18u32 {
        high.push(0x6e22_1c00 | d | ((d - 9) << 5));
    }
    for prefix in [vec![eor(1)], high] {
        for (name, word) in &extracts {
            for index in 0..patterns.len() {
                let mut words = prefix.clone();
                words.push(0x6e22_1c21); // eor v1.16b, v1.16b, v2.16b
                words.push(*word);
                words.push(SVC0);
                let label = format!("cached {name} #{index} p{}", prefix.len());
                let setup = |_base: u64| {
                    let mut state = seed(&patterns, index);
                    for reg in 0..31 {
                        state.x[reg] =
                            (patterns[(index + reg * 5) % patterns.len()] >> (reg % 3 * 17)) as u64;
                    }
                    state
                };
                let config = T1Config {
                    neon_z_alias: false,
                    ..T1Config::default()
                };
                let (t0, mem0, outcome, mem1) = run_pair(&words, &[], &setup, config);
                assert_eq!(outcome.refused, 0, "{label}: the block was refused");
                assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
                assert_eq!(t0.x, outcome.state.x, "{label}: X differs");
                assert_eq!(mem0, mem1, "{label}: memory differs");
            }
        }
    }
}

/// The three-operand VEX templates (compare, bitwise select, pairwise of a register with
/// itself, narrowing shifts, DUP/MOVI) with the vector cache both off and on, and with the
/// operands resident (written earlier in the block) or loaded by the template.
const VEX_CASES: &[(&str, u32)] = &[
    ("umaxp 16b vn=vm", 0x6e21_a420),
    ("uminp 16b vn=vm", 0x6e21_ac20),
    ("addp 16b vn=vm", 0x4e21_bc20),
    ("smaxp 16b vn=vm", 0x4e21_a420),
    ("sminp 16b vn=vm", 0x4e21_ac20),
    ("umaxp 8h vn=vm", 0x6e61_a420),
    ("addp 8h vn=vm", 0x4e61_bc20),
    ("sminp 8h vn=vm", 0x4e61_ac20),
    ("uminp 4s vn=vm", 0x6ea1_ac20),
    ("addp 4s vn=vm", 0x4ea1_bc20),
    ("smaxp 4s vn=vm", 0x4ea1_a420),
    ("umaxp v2 v2 v2", 0x6e22_a442),
    ("uminp 16b", 0x6e22_ac20),
    ("uminp 8h", 0x6e62_ac20),
    ("sminp 16b", 0x4e22_ac20),
    ("smaxp 8h", 0x4e62_a420),
    ("addp 16b", 0x4e22_bc20),
    ("shrn 8b #1", 0x0f0f_8420),
    ("shrn 8b #4", 0x0f0c_8420),
    ("shrn 8b #8", 0x0f08_8420),
    ("xtn 8b", 0x0e21_2820),
    ("shrn 4h #4", 0x0f1c_8420),
    ("shrn2 16b #4", 0x4f0c_8420),
    ("movi 2d #0", 0x6f00_e400),
    ("movi 2d #ones", 0x6f07_e7e0),
    ("movi 16b #0x5a", 0x4f02_e740),
    ("dup 16b", 0x4e01_0ca0),
    ("dup 8h", 0x4e02_0ca0),
    ("dup 4s", 0x4e04_0ca0),
    ("dup 2d", 0x4e08_0ca0),
    ("dup 8b", 0x0e01_0ca0),
    ("bic", 0x4e60_1c20),
    ("orn", 0x4ee2_1c20),
    ("bsl", 0x6e62_1c20),
    ("bit", 0x6ea2_1c20),
    ("bif", 0x6ee2_1c20),
    ("bit vd=vn", 0x6ea2_1c21),
    ("bsl vd=vm", 0x6e61_1c41),
    ("cmhi 8h", 0x6e62_3420),
    ("cmhs 4s", 0x6ea2_3c20),
    ("cmhs 16b", 0x6e22_3c20),
    ("cmhi 16b", 0x6e22_3420),
    ("cmeq0 4s", 0x4ea0_9820),
    ("cmeq0 8h", 0x4e60_9820),
    ("cmeq0 16b", 0x4e20_9820),
    ("cmeq0 2d", 0x4ee0_9820),
    ("cmeq 16b", 0x6e22_8c20),
    ("cmeq 8b", 0x2e22_8c20),
    ("cmeq0 8b", 0x0e20_9820),
    ("cmhs 8b", 0x2e22_3c20),
    ("cmhi 4h", 0x2e62_3420),
    ("add 8b", 0x0e22_8420),
    ("sub 2s", 0x2ea2_8420),
    ("cmeq 2d", 0x6ee2_8c20),
    ("add 4s", 0x4ea2_8420),
    ("sub 2d", 0x6ee2_8420),
    ("umax 8h", 0x6e62_6420),
    ("ld1 {v1.16b-v2.16b}", 0x4c40_a001),
    ("ld1 {v3.16b}, #16", 0x4cdf_7003),
    ("usra v0.16b, v1.16b, #3", 0x6f0d_1420),
    ("usra v2.8b, v1.8b, #1", 0x2f0f_1422),
    ("ssra v0.16b, v1.16b, #7", 0x4f09_1420),
    ("ssra v1.16b, v1.16b, #8", 0x4f08_1421),
    ("fneg s0, s1", 0x1e21_4020),
    ("fabs d2, d1", 0x1e60_c022),
    ("fneg d1, d1", 0x1e61_4021),
    ("fabs s0, s0", 0x1e20_c000),
];

#[test]
fn vex_templates_match_t0_with_and_without_the_vector_cache() {
    let patterns = integer_patterns();
    for (name, word) in VEX_CASES {
        for cache in [false, true] {
            // Prefixes: none, or write v1/v2/v0 first so the operands are cache-resident.
            for prefix in [&[][..], &[0x6e22_1c21, 0x6e21_1c42, 0x6e22_1c00][..]] {
                for index in (0..patterns.len()).step_by(3) {
                    let mut words = prefix.to_vec();
                    words.push(*word);
                    words.push(SVC0);
                    let label = format!("{name} #{index} cache={cache} prefix={}", prefix.len());
                    let setup = |base: u64| {
                        let mut state = seed(&patterns, index);
                        for reg in 0..31 {
                            state.x[reg] = (patterns[(index + reg * 5) % patterns.len()]
                                >> (reg % 3 * 17))
                                as u64;
                        }
                        state.x[0] = base + DATA_OFF as u64;
                        state
                    };
                    let config = T1Config {
                        neon_z_alias: !cache,
                        ..T1Config::default()
                    };
                    let (t0, mem0, outcome, mem1) = run_pair(&words, &[0xA5; 64], &setup, config);
                    assert_eq!(outcome.refused, 0, "{label}: the block was refused");
                    assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
                    assert_eq!(t0.x, outcome.state.x, "{label}: X differs");
                    assert_eq!(mem0, mem1, "{label}: memory differs");
                }
            }
        }
    }
}

/// Vector LDR/STR/LDUR/STUR/LDP/STP at every width and addressing mode, and the LD1/ST1
/// and LD4 multiple-structure forms.
const VECTOR_MEMORY_CASES: &[(&str, u32)] = &[
    ("ld2 {v0.16b-v1.16b}, [x0]", 0x4c40_8000),
    ("ld2 {v1.8h-v2.8h}, [x0]", 0x4c40_8401),
    ("ld2 {v2.4s-v3.4s}, [x0], #32", 0x4cdf_8802),
    ("ld2 {v0.2d-v1.2d}, [x0], x1", 0x4cc1_8c00),
    ("ld2 {v31.4s-v0.4s}, [x0]", 0x4c40_881f),
    ("ld1 {v0.b}[13], [x0]", 0x4d40_1400),
    ("ld1 {v1.h}[5], [x0], #2", 0x4ddf_4801),
    ("ld1 {v2.s}[3], [x0]", 0x4d40_9002),
    ("ld1 {v3.d}[1], [x0], x1", 0x4dc1_8403),
    ("st1 {v1.s}[2], [x0]", 0x4d00_8001),
    ("st1 {v2.b}[7], [x0], #1", 0x0d9f_1c02),
    ("st1 {v0.d}[1], [x0], x1", 0x4d81_8400),
    ("st1 {v4.h}[3], [x0]", 0x0d00_5804),
    ("ld4 {v0.16b-v3.16b}, [x0]", 0x4c40_0000),
    ("ld4 {v4.8h-v7.8h}, [x0]", 0x4c40_0404),
    ("ld4 {v30.4s-v1.4s}, [x0]", 0x4c40_081e),
    ("ld4 {v20.16b-v23.16b}, [x0], #64", 0x4cdf_0014),
    ("ld4 {v8.8h-v11.8h}, [x0], x1", 0x4cc1_0408),
    ("ld4 {v8.4s-v11.4s}, [x0], #64", 0x4cdf_0808),
    ("ld1 {v0.16b}, [x0]", 0x4c40_7000),
    ("ld1 {v0.8b}, [x0]", 0x0c40_7000),
    ("ld1 {v1.4s-v2.4s}, [x0]", 0x4c40_a801),
    ("ld1 {v30.2d-v0.2d}, [x0]", 0x4c40_6c1e),
    ("ld1 {v3.8h-v6.8h}, [x0]", 0x4c40_2403),
    ("ld1 {v7.2s-v10.2s}, [x0]", 0x0c40_2807),
    ("ld1 {v0.1d}, [x0]", 0x0c40_7c00),
    ("ld1 {v1.16b}, [x0], #16", 0x4cdf_7001),
    ("ld1 {v1.8b}, [x0], #8", 0x0cdf_7001),
    ("ld1 {v1.16b-v2.16b}, [x0], #32", 0x4cdf_a001),
    ("ld1 {v1.4h-v3.4h}, [x0], #24", 0x0cdf_6401),
    ("ld1 {v1.16b-v4.16b}, [x0], #64", 0x4cdf_2001),
    ("ld1 {v1.16b}, [x0], x1", 0x4cc1_7001),
    ("ld1 {v1.8b-v2.8b}, [x0], x2", 0x0cc2_a001),
    ("st1 {v0.16b}, [x0]", 0x4c00_7000),
    ("st1 {v0.8b}, [x0]", 0x0c00_7000),
    ("st1 {v1.4s-v2.4s}, [x0]", 0x4c00_a801),
    ("st1 {v29.2d-v31.2d}, [x0]", 0x4c00_6c1d),
    ("st1 {v3.8h-v6.8h}, [x0]", 0x4c00_2403),
    ("st1 {v1.16b}, [x0], #16", 0x4c9f_7001),
    ("st1 {v1.2s-v2.2s}, [x0], #16", 0x0c9f_a801),
    ("st1 {v1.16b-v4.16b}, [x0], #64", 0x4c9f_2001),
    ("st1 {v1.16b}, [x0], x1", 0x4c81_7001),
    ("st1 {v1.4h}, [x0], x2", 0x0c82_7401),
    ("ld1 {v5.16b}, [sp]", 0x4c40_73e5),
    ("st1 {v5.16b}, [sp], #16", 0x4c9f_73e5),
    ("ldr q0, [x0]", 0x3dc0_0000),
    ("ldr q3, [x0, #16]", 0x3dc0_0403),
    ("ldr q31, [x0, #32]!", 0x3cc2_0c1f),
    ("ldr q4, [x0], #-16", 0x3cdf_0404),
    ("ldr q5, [x0, x1]", 0x3ce1_6805),
    ("ldr q6, [x0, x2, lsl #4]", 0x3ce2_7806),
    ("ldr d0, [x0, #8]", 0xfd40_0400),
    ("ldr d7, [x0], #8", 0xfc40_8407),
    ("ldr d8, [x0, x1]", 0xfc61_6808),
    ("ldr d9, [x0, x2, lsl #3]", 0xfc62_7809),
    ("ldr s0, [x0, #4]", 0xbd40_0400),
    ("ldr s10, [x0, #12]!", 0xbc40_cc0a),
    ("ldr s11, [x0, w2, uxtw #2]", 0xbc62_580b),
    ("ldr h0, [x0, #2]", 0x7d40_0400),
    ("ldr h12, [x0, x2, lsl #1]", 0x7c62_780c),
    ("ldr b0, [x0, #1]", 0x3d40_0400),
    ("ldr b13, [x0, x1]", 0x3c61_680d),
    ("ldur q14, [x0, #3]", 0x3cc0_300e),
    ("ldur d15, [x0, #-1]", 0xfc5f_f00f),
    ("str q1, [x0]", 0x3d80_0001),
    ("str q2, [x0, #16]", 0x3d80_0402),
    ("str q3, [x0, #32]!", 0x3c82_0c03),
    ("str q4, [x0], #16", 0x3c81_0404),
    ("str q5, [x0, x1]", 0x3ca1_6805),
    ("str q6, [x0, x2, lsl #4]", 0x3ca2_7806),
    ("str d1, [x0, #8]", 0xfd00_0401),
    ("str d2, [x0, x1]", 0xfc21_6802),
    ("str s1, [x0, #4]", 0xbd00_0401),
    ("str s2, [x0], #-4", 0xbc1f_c402),
    ("str h1, [x0, #2]", 0x7d00_0401),
    ("str b1, [x0, #7]", 0x3d00_1c01),
    ("stur q7, [x0, #5]", 0x3c80_5007),
    ("ldp q0, q1, [x0]", 0xad40_0400),
    ("ldp q2, q3, [x0, #32]", 0xad41_0c02),
    ("ldp q4, q5, [x0, #-32]!", 0xadff_1404),
    ("ldp q6, q7, [x0], #32", 0xacc1_1c06),
    ("ldp d0, d1, [x0, #16]", 0x6d41_0400),
    ("ldp d2, d3, [x0], #16", 0x6cc1_0c02),
    ("ldp s0, s1, [x0, #8]", 0x2d41_0400),
    ("ldp s2, s3, [x0, #-8]!", 0x2dff_0c02),
    ("stp q0, q1, [x0]", 0xad00_0400),
    ("stp q2, q3, [x0, #32]!", 0xad81_0c02),
    ("stp q4, q5, [x0], #-32", 0xacbf_1404),
    ("stp d0, d1, [x0, #8]", 0x6d00_8400),
    ("stp d2, d3, [x0], #16", 0x6c81_0c02),
    ("stp s0, s1, [x0, #4]", 0x2d00_8400),
    ("stp s2, s3, [sp, #-8]!", 0x2dbf_0fe2),
    ("ldr q0, [sp, #16]", 0x3dc0_07e0),
    ("str q1, [sp, #-16]!", 0x3c9f_0fe1),
];

#[test]
fn vector_loads_and_stores_match_t0() {
    let mut data = vec![0u8; 256];
    let mut rng = Rng(0xFEED_F00D_1234_5678);
    for byte in data.iter_mut() {
        *byte = rng.next() as u8;
    }
    let patterns = integer_patterns();
    for config in [
        T1Config::default(),
        T1Config {
            neon_z_alias: false,
            ..T1Config::default()
        },
    ] {
        for (name, word) in VECTOR_MEMORY_CASES {
            let words = [*word, SVC0];
            let setup = |base: u64| {
                let mut state = seed(&patterns, 7);
                // The base points into the middle of the data so negative offsets stay inside.
                state.x[0] = base + DATA_OFF as u64 + 96;
                state.x[1] = 24;
                state.x[2] = 3;
                state.sp = base + DATA_OFF as u64 + 128;
                state
            };
            let (t0, mem0, outcome, mem1) = run_pair(&words, &data, &setup, config);
            if config.neon_z_alias {
                assert_same(name, &t0, &outcome.state, &mem0, &mem1);
            } else {
                assert_eq!(t0.v, outcome.state.v, "{name}: V differs");
                assert_eq!(t0.x, outcome.state.x, "{name}: X differs");
                assert_eq!(t0.sp, outcome.state.sp, "{name}: SP differs");
                assert_eq!(mem0, mem1, "{name}: memory differs");
            }
            assert_eq!(outcome.refused, 0, "{name}: the block was refused");
            assert_eq!(outcome.stats.helper_sites, 0, "{name}: no helper call");
        }
    }
}

/// Random straight-line blocks of native NEON templates, vector loads/stores, scalar integer
/// instructions, helper-path NEON words and floating-point templates, with the vector register
/// cache on (a persona without SVE) and off. Every block must leave exactly T0's V registers,
/// general registers and memory.
#[test]
fn random_neon_blocks_match_t0_with_the_vector_cache() {
    // Register-only words whose Rd/Rn fields (bits 0..9) may be rewritten freely.
    let mut pool: Vec<u32> = Vec::new();
    for case in EXTRA_CASES.iter().chain(CASES.iter()) {
        pool.push(case.word);
    }
    // The general-register forms, except the ones that overwrite the x0 memory base.
    let gpr: Vec<u32> = GPR_CASES
        .iter()
        .filter(|(name, _)| !name.contains(" w0,") && !name.contains(" x0,"))
        .map(|(_, word)| *word)
        .collect();
    let memory: Vec<u32> = VECTOR_MEMORY_CASES
        .iter()
        .filter(|(name, _)| !name.contains("sp"))
        .map(|(_, word)| *word)
        .collect();
    let scalar = [
        0x9100_0421u32, // add x1, x1, #1
        0x8B02_0063,    // add x3, x3, x2
        0xD100_0442,    // sub x2, x2, #1
        0xF100_043F,    // cmp x1, #1
        0x9A82_1063,    // csel x3, x3, x2, ne
    ];
    let helper = [
        0x4EA1_D820u32, // frecpe v0.4s, v1.4s
        0x4EA2_B420,    // sqdmulh v0.4s, v1.4s, v2.4s
        0x6EA1_D820,    // frsqrte v0.4s, v1.4s
    ];
    let mut data = vec![0u8; 4096];
    let mut rng = Rng(0xC0DE_CAFE_F00D_0001);
    for byte in data.iter_mut() {
        *byte = rng.next() as u8;
    }
    let patterns = integer_patterns();
    for round in 0..300 {
        let len = 4 + (rng.next() % 28) as usize;
        let mut words = Vec::with_capacity(len + 1);
        for _ in 0..len {
            let pick = rng.next() % 100;
            let word = if pick < 70 {
                let word = pool[(rng.next() % pool.len() as u64) as usize];
                // Reuse a small register set so values flow between instructions and the
                // eight cache slots overflow sometimes.
                let rd = (rng.next() % 12) as u32;
                let rn = (rng.next() % 12) as u32;
                if word & 0x9FF8_0400 == 0x0F00_0400 || word & 0xFF20_1FE0 == 0x1E20_1000 {
                    (word & !0x1F) | rd
                } else {
                    (word & !0x3FF) | rd | (rn << 5)
                }
            } else if pick < 80 {
                memory[(rng.next() % memory.len() as u64) as usize]
            } else if pick < 88 {
                scalar[(rng.next() % scalar.len() as u64) as usize]
            } else if pick < 94 {
                gpr[(rng.next() % gpr.len() as u64) as usize]
            } else {
                helper[(rng.next() % helper.len() as u64) as usize]
            };
            words.push(word);
        }
        words.push(SVC0);
        for cache in [true, false] {
            let config = T1Config {
                neon_z_alias: false,
                neon_vreg_cache: cache,
                helper_memory: true,
                ..T1Config::default()
            };
            let label = format!("round {round} cache {cache}: {words:08x?}");
            let setup = |base: u64| {
                let mut state = seed(&patterns, round);
                state.x[0] = base + DATA_OFF as u64 + 2048;
                state.x[1] = 24;
                state.x[2] = 3;
                state.x[3] = 0x1234_5678_9ABC_DEF0;
                state.x[5] = 0x8000_0000_0000_00FF;
                state.x[19] = 0xFFFF_FFFF;
                state.sp = base + DATA_OFF as u64 + 1024;
                state
            };
            let (t0, mem0, outcome, mem1) = run_pair(&words, &data, &setup, config);
            assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
            assert_eq!(t0.x, outcome.state.x, "{label}: X differs");
            assert_eq!(t0.nzcv, outcome.state.nzcv, "{label}: NZCV differs");
            assert_eq!(t0.fpsr, outcome.state.fpsr, "{label}: FPSR differs");
            assert_eq!(mem0, mem1, "{label}: memory differs");
        }
    }
}

/// Random self-loops (`body; subs x9, x9, #1; b.ne body`) over the cache-aware NEON templates,
/// vector loads/stores and scalar instructions: the loop-resident vector cache, including the
/// pinned form for loops that touch more registers than there are slots, must match T0.
#[test]
fn random_neon_loops_match_t0_with_resident_vector_registers() {
    let pool: Vec<u32> = EXTRA_CASES
        .iter()
        .chain(CASES.iter().filter(|case| !case.float))
        .map(|case| case.word)
        .collect();
    let memory: Vec<u32> = VECTOR_MEMORY_CASES
        .iter()
        .filter(|(name, _)| !name.contains("sp") && !name.contains('!') && !name.contains("], #"))
        .map(|(_, word)| *word)
        .collect();
    let gpr: Vec<u32> = GPR_CASES
        .iter()
        .filter(|(name, _)| !name.contains(" w0,") && !name.contains(" x0,"))
        .map(|(_, word)| *word)
        .collect();
    let scalar = [0x9100_0421u32, 0x8B02_0063, 0x9A82_1063];
    let mut data = vec![0u8; 4096];
    let mut rng = Rng(0x5EED_0000_1111_2222);
    for byte in data.iter_mut() {
        *byte = rng.next() as u8;
    }
    let patterns = integer_patterns();
    let mut resident = 0u64;
    for round in 0..300 {
        let len = 2 + (rng.next() % 20) as usize;
        // Rounds alternate between a small register set (fully resident) and a large one
        // (pinned).
        let regs = if round % 2 == 0 { 6 } else { 16 };
        let mut words = Vec::with_capacity(len + 3);
        for _ in 0..len {
            let pick = rng.next() % 100;
            let word = if pick < 75 {
                let word = pool[(rng.next() % pool.len() as u64) as usize];
                let rd = (rng.next() % regs) as u32;
                let rn = (rng.next() % regs) as u32;
                if word & 0x9FF8_0400 == 0x0F00_0400 || word & 0xFF20_1FE0 == 0x1E20_1000 {
                    (word & !0x1F) | rd
                } else {
                    (word & !0x3FF) | rd | (rn << 5)
                }
            } else if pick < 87 {
                memory[(rng.next() % memory.len() as u64) as usize]
            } else if pick < 94 {
                scalar[(rng.next() % scalar.len() as u64) as usize]
            } else {
                gpr[(rng.next() % gpr.len() as u64) as usize]
            };
            words.push(word);
        }
        words.push(0xF100_0529); // subs x9, x9, #1
        let back = -(words.len() as i32);
        words.push(0x5400_0001 | (((back as u32) & 0x7_FFFF) << 5)); // b.ne start
        words.push(SVC0);
        let config = T1Config {
            neon_z_alias: false,
            helper_memory: true,
            ..T1Config::default()
        };
        let label = format!("loop round {round}: {words:08x?}");
        let setup = |base: u64| {
            let mut state = seed(&patterns, round);
            state.x[0] = base + DATA_OFF as u64 + 2048;
            state.x[1] = 24;
            state.x[2] = 3;
            state.x[3] = 0x1234_5678_9ABC_DEF0;
            state.x[5] = 0x8000_0000_0000_00FF;
            state.x[9] = 5;
            state.x[19] = 0xFFFF_FFFF;
            state
        };
        let (t0, mem0, outcome, mem1) = run_pair(&words, &data, &setup, config);
        resident += outcome.stats.neon_loop_resident;
        assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
        assert_eq!(t0.x, outcome.state.x, "{label}: X differs");
        assert_eq!(t0.nzcv, outcome.state.nzcv, "{label}: NZCV differs");
        assert_eq!(t0.fpsr, outcome.state.fpsr, "{label}: FPSR differs");
        assert_eq!(mem0, mem1, "{label}: memory differs");
    }
    assert!(
        resident > 200,
        "most loops keep their registers resident ({resident})"
    );
}

/// Scalar FADD/FSUB/FMUL/FDIV (binary32 and binary64).
const SCALAR_FP_CASES: &[(&str, u32)] = &[
    ("frinta s0, s1", 0x1e26_4020),
    ("frinta d0, d1 d0", 0x1e66_4020),
    ("fcvtas w5, s1", 0x1e24_0025),
    ("fcvtau x5, d1 d0", 0x9e65_0025),
    ("frintn d0, d1 d0", 0x1e64_4020),
    ("frintm s0, s1", 0x1e25_4020),
    ("frintp d0, d1 d0", 0x1e64_c020),
    ("frintz s0, s1", 0x1e25_c020),
    ("frinti d0, d1 d0", 0x1e67_c020),
    ("frintx s0, s1", 0x1e27_4020),
    ("frintx d0, d1 d0", 0x1e67_4020),
    ("fcvtns x5, d1 d0", 0x9e60_0025),
    ("fcvtms w5, s1", 0x1e30_0025),
    ("fcvtps x5, s1", 0x9e28_0025),
    ("fcvtnu w5, d1 d0", 0x1e61_0025),
    ("fcvtmu x5, d1 d0", 0x9e71_0025),
    ("fmov s0, s1", 0x1e20_4020),
    ("fmov d0, d1 d0", 0x1e60_4020),
    ("fcvt d0, s1", 0x1e22_c020),
    ("fcvt s0, d1 d0", 0x1e62_4020),
    ("fcvtzs w5, d1 d0", 0x1e78_0025),
    ("fcvtzs x5, s1", 0x9e38_0025),
    ("fcvtzu w5, d1 d0", 0x1e79_0025),
    ("fcvtzu x5, d1 d0", 0x9e79_0025),
    ("fcvtzs w5, s2", 0x1e38_0045),
    ("fcvtzs x0, d1 d0", 0x9e78_0020),
    ("fsqrt s0, s1", 0x1e21_c020),
    ("fsqrt d0, d1", 0x1e61_c020),
    ("fmax s0, s1, s2", 0x1e22_4820),
    ("fmin d0, d1, d2", 0x1e62_5820),
    ("fmaxnm d0, d1, d2", 0x1e62_6820),
    ("fminnm s0, s1, s2", 0x1e22_7820),
    ("fadd s0, s1, s2", 0x1e22_2820),
    ("fsub s0, s1, s2", 0x1e22_3820),
    ("fmul s0, s1, s2", 0x1e22_0820),
    ("fdiv s0, s1, s2", 0x1e22_1820),
    ("fadd d0, d1, d2", 0x1e62_2820),
    ("fsub d0, d1, d2", 0x1e62_3820),
    ("fmul d0, d1, d2", 0x1e62_0820),
    ("fdiv d0, d1, d2", 0x1e62_1820),
];

#[test]
fn scalar_fp_arithmetic_matches_t0_and_fpsr() {
    for (name, word) in SCALAR_FP_CASES {
        let double = name.contains(" d0");
        let patterns = float_patterns(double);
        // FPSR.IXC preset (the MXCSR-free fast path) and clear (the flag-exact path).
        for fpsr in [0x10u32, 0] {
            for index in 0..patterns.len() {
                let words = [*word, SVC0];
                let label = format!("{name} #{index} fpsr {fpsr:#x}");
                let setup = |_base: u64| {
                    let mut state = seed(&patterns, index);
                    state.fpsr = fpsr;
                    state
                };
                let outcome = compare(&label, &words, &setup, T1Config::default());
                assert_eq!(outcome.refused, 0, "{label}: the block was refused");
                assert_eq!(outcome.stats.native_neon_sites, 1, "{label}: not native");
            }
        }
        // The non-default FP environment takes the helper.
        let patterns = float_patterns(double);
        let setup = |_base: u64| {
            let mut state = seed(&patterns, 3);
            state.fpcr = 0x0100_0000;
            state
        };
        compare(
            &format!("{name} fz"),
            &[*word, SVC0],
            &setup,
            T1Config::default(),
        );
    }
}

/// A superblock whose flags stay live across a native NEON template (which parks them) and a
/// flag-clobbering scalar instruction, up to a side exit and a final condition: the block must
/// translate (it used to be refused, sending every instruction of it to T0) and match T0 on
/// both arms of both branches.
#[test]
fn superblock_flags_live_across_a_parking_neon_template() {
    let words = [
        0xF100_053Fu32, // cmp x9, #1
        0x4EA2_8420,    // add v0.4s, v1.4s, v2.4s
        0xD37E_F421,    // lsl x1, x1, #2
        0x5400_0041,    // b.ne +8 (side exit)
        0x9100_0442,    // add x2, x2, #1
        0x9100_0463,    // add x3, x3, #1
        0x5400_0040,    // b.eq +8
        0x9100_0484,    // add x4, x4, #1
        SVC0,
    ];
    let patterns = integer_patterns();
    for x9 in [0u64, 1, 2] {
        for cache in [true, false] {
            let config = T1Config {
                neon_z_alias: !cache,
                ..T1Config::default()
            };
            let setup = |_base: u64| {
                let mut state = seed(&patterns, 5);
                state.x[1] = 3;
                state.x[9] = x9;
                state
            };
            let (t0, mem0, outcome, mem1) = run_pair(&words, &[], &setup, config);
            let label = format!("x9={x9} cache={cache}");
            assert_eq!(outcome.refused, 0, "{label}: the superblock was refused");
            assert_eq!(t0.x, outcome.state.x, "{label}: X differs");
            assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
            assert_eq!(t0.nzcv, outcome.state.nzcv, "{label}: NZCV differs");
            assert_eq!(mem0, mem1, "{label}: memory differs");
        }
    }
}

/// FCMP/FCMPE (register and zero forms) followed by FCSEL, a conditional branch and an
/// integer compare-select, over the special-value float patterns: NZCV, FPSR (IOC for NaN
/// operands through the helper), the selected values and the branch must all match T0, and
/// the blocks must not be refused.
#[test]
fn fcmp_and_fcsel_match_t0() {
    let compares = [
        0x1E62_2020u32, // fcmp d1, d2
        0x1E62_2030,    // fcmpe d1, d2
        0x1E22_2020,    // fcmp s1, s2
        0x1E22_2030,    // fcmpe s1, s2
        0x1E60_2028,    // fcmp d1, #0.0
        0x1E20_2058,    // fcmpe s2, #0.0
    ];
    let selects = [
        0x1E62_CC20u32, // fcsel d0, d1, d2, gt
        0x1E22_4C20,    // fcsel s0, s1, s2, mi
        0x1E62_6C20,    // fcsel d0, d1, d2, vs
        0x1E62_8C20,    // fcsel d0, d1, d2, hi
        0x1E22_DC20,    // fcsel s0, s1, s2, le
        0x1E62_EC20,    // fcsel d0, d1, d2, al
        0x1E62_0C20,    // fcsel d0, d1, d2, eq
        0x1E22_AC20,    // fcsel s0, s1, s2, ge
    ];
    for double in [false, true] {
        let patterns = float_patterns(double);
        for (c, compare) in compares.iter().enumerate() {
            for (s, select) in selects.iter().enumerate() {
                let words = [
                    *compare,
                    *select,
                    0x9A82_B063, // csel x3, x3, x2, lt
                    0x5400_004B, // b.lt +8
                    0x9100_0484, // add x4, x4, #1
                    SVC0,
                ];
                for index in (c * 3 + s)..patterns.len() {
                    if index % 5 != 0 {
                        continue;
                    }
                    let label = format!("fcmp#{c} fcsel#{s} #{index} double={double}");
                    let setup = |_base: u64| {
                        let mut state = seed(&patterns, index);
                        state.x[2] = 7;
                        state.x[3] = 9;
                        state.fpsr = if index % 2 == 0 { 0x10 } else { 0 };
                        state
                    };
                    for config in [
                        T1Config::default(),
                        T1Config {
                            neon_z_alias: false,
                            ..T1Config::default()
                        },
                    ] {
                        let (t0, mem0, outcome, mem1) = run_pair(&words, &[], &setup, config);
                        assert_eq!(outcome.refused, 0, "{label}: refused");
                        assert_eq!(t0.nzcv, outcome.state.nzcv, "{label}: NZCV differs");
                        assert_eq!(t0.fpsr, outcome.state.fpsr, "{label}: FPSR differs");
                        assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
                        assert_eq!(t0.x, outcome.state.x, "{label}: X differs");
                        assert_eq!(t0.pc, outcome.state.pc, "{label}: PC differs");
                        assert_eq!(mem0, mem1, "{label}: memory differs");
                    }
                }
            }
        }
    }
}

/// FCSEL reading flags an integer compare produced in the previous block: the predecessor must
/// materialise the tuple for its successor's FP conditional select.
#[test]
fn fcsel_reads_flags_across_a_block_boundary() {
    let patterns = float_patterns(true);
    for (a, b) in [(1u64, 2u64), (2, 1), (5, 5), (0, u64::MAX)] {
        for select in [0x1E62_CC20u32, 0x1E62_0C20, 0x1E62_8C20, 0x1E22_AC20] {
            let words = [
                0xEB02_003F, // cmp x1, x2
                0x1400_0001, // b +4 (next block)
                select,
                SVC0,
            ];
            let setup = |_base: u64| {
                let mut state = seed(&patterns, 3);
                state.x[1] = a;
                state.x[2] = b;
                state
            };
            let label = format!("cmp {a} {b} then {select:#x}");
            let (t0, mem0, outcome, mem1) = run_pair(&words, &[], &setup, T1Config::default());
            assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
            assert_eq!(t0.nzcv, outcome.state.nzcv, "{label}: NZCV differs");
            assert_eq!(mem0, mem1, "{label}: memory differs");
        }
    }
}

/// DC ZVA zeroes the aligned 64-byte block holding Xt (memset's main loop), natively.
#[test]
fn dc_zva_zeroes_the_aligned_block() {
    let mut data = vec![0u8; 512];
    for (i, byte) in data.iter_mut().enumerate() {
        *byte = (i as u8).wrapping_mul(37).wrapping_add(1);
    }
    for offset in [64u64, 128 + 5, 255, 320 + 63] {
        let words = [0xD50B_7420u32, SVC0]; // dc zva, x0
        let setup = |base: u64| {
            let mut state = CpuState::new();
            state.x[0] = base + DATA_OFF as u64 + offset;
            state
        };
        let (t0, mem0, outcome, mem1) = run_pair(&words, &data, &setup, T1Config::default());
        let label = format!("dc zva at +{offset}");
        assert_eq!(outcome.refused, 0, "{label}: refused");
        assert_eq!(t0.x, outcome.state.x, "{label}: X differs");
        assert_eq!(mem0, mem1, "{label}: memory differs");
    }
}

/// FCCMP/FCCMPE after an integer compare (true and false conditions, AL, NaN operands through
/// the helper), then FCSEL and a branch on the result.
#[test]
fn fccmp_matches_t0() {
    let fccmps = [
        0x1E62_0424u32, // fccmp d1, d2, #0x4, eq
        0x1E22_1432,    // fccmpe s1, s2, #0x2, ne
        0x1E62_E428,    // fccmp d1, d2, #0x8, al
        0x1E22_8431,    // fccmp s1, s2, #0x1, hi
        0x1E62_143F,    // fccmpe d1, d2, #0xf, ne
    ];
    for double in [false, true] {
        let patterns = float_patterns(double);
        for (f, fccmp) in fccmps.iter().enumerate() {
            for (a, b) in [(1u64, 1u64), (1, 2), (3, 2)] {
                for index in (f..patterns.len()).step_by(7) {
                    let words = [
                        0xEB0A_013F, // cmp x9, x10
                        *fccmp,
                        0x1E62_CC20, // fcsel d0, d1, d2, gt
                        0x5400_004B, // b.lt +8
                        0x9100_0484, // add x4, x4, #1
                        SVC0,
                    ];
                    let setup = |_base: u64| {
                        let mut state = seed(&patterns, index);
                        state.x[9] = a;
                        state.x[10] = b;
                        state.fpsr = 0x10;
                        state
                    };
                    let label = format!("fccmp#{f} cmp {a},{b} #{index} double={double}");
                    let (t0, mem0, outcome, mem1) =
                        run_pair(&words, &[], &setup, T1Config::default());
                    assert_eq!(outcome.refused, 0, "{label}: refused");
                    assert_eq!(t0.nzcv, outcome.state.nzcv, "{label}: NZCV differs");
                    assert_eq!(t0.fpsr, outcome.state.fpsr, "{label}: FPSR differs");
                    assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
                    assert_eq!(t0.x, outcome.state.x, "{label}: X differs");
                    assert_eq!(mem0, mem1, "{label}: memory differs");
                }
            }
        }
    }
}

/// FP arithmetic used by the FP-environment guard tests: (word with rd = rn = rm = 0, whether
/// it is unary). Bit 22 selects binary64.
const GUARD_FP_OPS: &[(u32, bool)] = &[
    (0x1E60_2800, false), // fadd d
    (0x1E60_3800, false), // fsub d
    (0x1E60_0800, false), // fmul d
    (0x1E60_1800, false), // fdiv d
    (0x1E61_C000, true),  // fsqrt d
    (0x1E20_2800, false), // fadd s
    (0x1E20_3800, false), // fsub s
    (0x1E20_0800, false), // fmul s
    (0x1E20_1800, false), // fdiv s
    (0x1E21_C000, true),  // fsqrt s
    (0x4E60_D400, false), // fadd v.2d (bit 22 clear: v.4s)
    (0x4EE0_D400, false), // fsub v.2d
    (0x6E60_DC00, false), // fmul v.2d
];

/// Other FP templates that consume the hoisted guard (rd/rn fields free in the low ten bits).
const GUARD_FP_OTHERS: &[u32] = &[
    0x1E60_2000, // fcmp d0, d0 (rn/rm patched)
    0x1E64_4000, // frintn d
    0x1E62_4000, // fcvt s, d
    0x1E22_C000, // fcvt d, s
    0x1E78_0000, // fcvtzs w, d
    0x1E62_CC00, // fcsel d, gt
];

/// Values for the guard tests: exact small integers (so a first operation can be exact with
/// IXC clear), inexact fractions, huge and tiny magnitudes (overflow, subnormal results of an
/// add or a multiply), the smallest normal and the specials.
fn guard_lanes(double: bool) -> Vec<u64> {
    let doubles = [
        1.0f64,
        2.0,
        -3.0,
        0.5,
        0.1,
        1.0 / 3.0,
        -7.25,
        1.0e300,
        -1.7e308,
        2.2250738585072014e-308,
        4.9e-324,
        3.0e-308,
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NAN,
    ];
    let mut lanes: Vec<u64> = if double {
        doubles.iter().map(|v| v.to_bits()).collect()
    } else {
        doubles
            .iter()
            .map(|v| u64::from((*v as f32).to_bits()))
            .chain([0x0080_0000u64, 0x0000_0003, 0x7F7F_FFFF, 0x7FA0_0000])
            .collect()
    };
    if double {
        lanes.extend([0x7FF4_0000_0000_0000u64, 0x0010_0000_0000_0001]);
    }
    lanes
}

/// Random straight-line blocks and loops of scalar FP arithmetic, mixed with the other FP
/// templates and integer instructions, under every FP environment the hoisted guard must
/// honour: IXC clear (the first operation may be exact, so the establishing template leaves
/// through its bail-out exit), IXC set, and non-default FPCR values (flush-to-zero, a rounding
/// mode, default NaN), which must keep every operation on the exact path.
#[test]
fn hoisted_fp_environment_guard_matches_t0() {
    let mut rng = Rng(0xF9E0_1234_5678_9ABC);
    let config = T1Config {
        neon_z_alias: false,
        ..T1Config::default()
    };
    let envs: [(u32, u32); 6] = [
        (0, 0),
        (0, 0x10),
        (0, 0x9F),
        (0x0100_0000, 0x10),
        (0x0040_0000, 0x10),
        (0x0200_0000, 0),
    ];
    let mut native = 0u64;
    for round in 0..600 {
        let double = round % 3 != 0;
        let lanes = guard_lanes(double);
        let len = 1 + (rng.next() % 10) as usize;
        let looped = round % 4 == 3;
        let mut words = Vec::new();
        for _ in 0..len {
            let pick = rng.next() % 100;
            let rd = (rng.next() % 6) as u32;
            let rn = (rng.next() % 6) as u32;
            let rm = (rng.next() % 6) as u32;
            let word = if pick < 70 {
                let (base, unary) = GUARD_FP_OPS[(rng.next() % GUARD_FP_OPS.len() as u64) as usize];
                let base = if double {
                    base | 0x0040_0000
                } else {
                    base & !0x0040_0000
                };
                if unary {
                    base | rd | (rn << 5)
                } else {
                    base | rd | (rn << 5) | (rm << 16)
                }
            } else if pick < 85 {
                let base = GUARD_FP_OTHERS[(rng.next() % GUARD_FP_OTHERS.len() as u64) as usize];
                if base == 0x1E60_2000 || base == 0x1E62_CC00 {
                    base | (rn << 5) | (rm << 16) | if base == 0x1E62_CC00 { rd } else { 0 }
                } else if base == 0x1E78_0000 {
                    base | 5 | (rn << 5)
                } else {
                    base | rd | (rn << 5)
                }
            } else if pick < 95 {
                // add x6, x6, #1 / eor x7, x7, x6
                if pick < 90 { 0x9100_04C6 } else { 0xCA06_00E7 }
            } else if pick < 98 {
                0xD51B_440A // msr fpcr, x10
            } else {
                0xD51B_442B // msr fpsr, x11
            };
            words.push(word);
        }
        if looped {
            words.push(0xF100_0529); // subs x9, x9, #1
            let back = -(words.len() as i32);
            words.push(0x5400_0001 | (((back as u32) & 0x7_FFFF) << 5)); // b.ne start
        }
        words.push(SVC0);
        let (fpcr, fpsr) = envs[round % envs.len()];
        let picks: Vec<u64> = (0..6)
            .map(|_| lanes[(rng.next() % lanes.len() as u64) as usize])
            .collect();
        let setup = |_base: u64| {
            let mut state = CpuState::new();
            for (reg, lane) in picks.iter().enumerate() {
                state.set_vr(reg as u8, u128::from(*lane) | (0xDEAD_u128 << 64));
            }
            state.fpcr = fpcr;
            state.fpsr = fpsr;
            state.x[9] = 4;
            state.x[10] = u64::from(envs[(round + 3) % envs.len()].0);
            state.x[11] = u64::from(envs[(round + 1) % envs.len()].1);
            state
        };
        let label = format!("guard round {round} fpcr {fpcr:#x} fpsr {fpsr:#x}: {words:08x?}");
        let (t0, mem0, outcome, mem1) = run_pair(&words, &[], &setup, config);
        native += outcome.stats.native_neon_sites;
        assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
        assert_eq!(t0.x, outcome.state.x, "{label}: X differs");
        assert_eq!(t0.nzcv, outcome.state.nzcv, "{label}: NZCV differs");
        assert_eq!(t0.fpsr, outcome.state.fpsr, "{label}: FPSR differs");
        assert_eq!(t0.pc, outcome.state.pc, "{label}: PC differs");
        assert_eq!(mem0, mem1, "{label}: memory differs");
    }
    assert!(native > 1000, "the FP templates ran natively ({native})");
}

/// An exact first operation with IXC clear: the establishing template must leave through its
/// bail-out exit instead of letting the next (inexact) operation skip recording IXC, and a
/// subnormal sum (exact, no flag) and an overflowing sum (OFC) keep their flags.
#[test]
fn exact_first_operation_does_not_hide_ixc() {
    let config = T1Config {
        neon_z_alias: false,
        ..T1Config::default()
    };
    let cases: [(f64, f64, f64); 4] = [
        (1.0, 2.0, 0.1),
        (4.9e-324, 4.9e-324, 1.0),
        (1.7e308, 1.7e308, 2.0),
        (2.2250738585072014e-308, -4.9e-324, 3.0),
    ];
    for (a, b, c) in cases {
        for fpsr in [0u32, 0x10] {
            let words = [
                0x1E62_2820u32, // fadd d0, d1, d2
                0x1E63_2800,    // fadd d0, d0, d3
                0x1E63_0804,    // fmul d4, d0, d3
                SVC0,
            ];
            let setup = |_base: u64| {
                let mut state = CpuState::new();
                state.set_vr(1, u128::from(a.to_bits()));
                state.set_vr(2, u128::from(b.to_bits()));
                state.set_vr(3, u128::from(c.to_bits()));
                state.fpsr = fpsr;
                state
            };
            let label = format!("{a} + {b} then {c}, fpsr {fpsr:#x}");
            let (t0, mem0, outcome, mem1) = run_pair(&words, &[], &setup, config);
            assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
            assert_eq!(t0.fpsr, outcome.state.fpsr, "{label}: FPSR differs");
            assert_eq!(mem0, mem1, "{label}: memory differs");
        }
    }
}

#[test]
fn immediate_shift_and_accumulate_runs_match_t0() {
    // The SHA-256 message-schedule shape (64-bit `.2s` shifts and USRA chained through the
    // vector cache) plus the 128-bit and 16/64-bit lane forms, the accumulating forms with
    // the destination as a source, and an in-place shift. The 64-bit forms must clear the
    // upper half whatever the cached source held there.
    const WORDS: &[u32] = &[
        0x0f2e_57be, // shl v30.2s, v29.2s, #14
        0x0f39_57bc, // shl v28.2s, v29.2s, #25
        0x2f2e_17be, // usra v30.2s, v29.2s, #18
        0x2f39_17bc, // usra v28.2s, v29.2s, #7
        0x2f3d_07bd, // ushr v29.2s, v29.2s, #3
        0x2e3c_1fde, // eor v30.8b, v30.8b, v28.8b
        0x4f37_1423, // ssra v3.4s, v1.4s, #9
        0x0f11_1444, // ssra v4.4h, v2.4h, #15
        0x6f41_1425, // usra v5.2d, v1.2d, #63
        0x6f1f_14c6, // usra v6.8h, v6.8h, #1
        0x0f1d_0427, // sshr v7.4h, v1.4h, #3
        0x6f58_0448, // ushr v8.2d, v2.2d, #40
        0x0f1f_5529, // shl v9.4h, v9.4h, #15
        0x0f21_054a, // sshr v10.2s, v10.2s, #31
        0x0ebd_87df, // add v31.2s, v30.2s, v29.2s
        SVC0,
    ];
    let patterns = integer_patterns();
    for index in 0..patterns.len() {
        let label = format!("shift run #{index}");
        let setup = |_base: u64| seed(&patterns, index);
        let outcome = compare(&label, WORDS, &setup, T1Config::default());
        assert_eq!(outcome.refused, 0, "{label}: the block was refused");
        compare(
            &label,
            WORDS,
            &setup,
            T1Config {
                superblocks: false,
                ..T1Config::default()
            },
        );
    }
}

/// Scalar FABS/FNEG are pure sign-bit operations: every NaN payload (signalling ones
/// included), infinity, zero and denormal passes through bit for bit, FPSR is untouched and a
/// non-default FPCR changes nothing, so the template needs no helper under any environment.
#[test]
fn scalar_fabs_fneg_match_t0_for_special_operands_and_any_fpcr() {
    for (name, word) in [
        ("fneg s0, s1", 0x1e21_4020u32),
        ("fabs s0, s1", 0x1e20_c020),
        ("fneg d0, d1", 0x1e61_4020),
        ("fabs d0, d1", 0x1e60_c020),
    ] {
        let double = name.contains(" d0");
        let patterns = float_patterns(double);
        // Default, round towards zero + flush-to-zero, and default NaN.
        for fpcr in [0u32, 0x01C0_0000, 0x0200_0000] {
            for index in 0..patterns.len() {
                let label = format!("{name} #{index} fpcr {fpcr:#x}");
                let setup = |_base: u64| {
                    let mut state = seed(&patterns, index);
                    state.fpcr = fpcr;
                    state
                };
                let outcome = compare(&label, &[word, SVC0], &setup, T1Config::default());
                assert_eq!(outcome.refused, 0, "{label}: the block was refused");
                assert_eq!(outcome.stats.native_neon_sites, 1, "{label}: not native");
                assert_eq!(outcome.stats.helper_sites, 0, "{label}: no helper call");
            }
        }
    }
}

// ------------------------------------------------- FP arithmetic result checks

/// The scalar and vector FADD/FSUB/FMUL/FDIV/FSQRT words with `rd = 0`, `rn = 1`, `rm = 2`:
/// (name, word, double, lanes, binary).
const FP_ARITH_CASES: &[(&str, u32, bool, usize, bool)] = &[
    ("fadd d0, d1, d2", 0x1e62_2820, true, 1, true),
    ("fsub d0, d1, d2", 0x1e62_3820, true, 1, true),
    ("fmul d0, d1, d2", 0x1e62_0820, true, 1, true),
    ("fdiv d0, d1, d2", 0x1e62_1820, true, 1, true),
    ("fsqrt d0, d1", 0x1e61_c020, true, 1, false),
    ("fadd s0, s1, s2", 0x1e22_2820, false, 1, true),
    ("fsub s0, s1, s2", 0x1e22_3820, false, 1, true),
    ("fmul s0, s1, s2", 0x1e22_0820, false, 1, true),
    ("fdiv s0, s1, s2", 0x1e22_1820, false, 1, true),
    ("fsqrt s0, s1", 0x1e21_c020, false, 1, false),
    ("fadd v0.4s, v1.4s, v2.4s", 0x4e22_d420, false, 4, true),
    ("fsub v0.4s, v1.4s, v2.4s", 0x4ea2_d420, false, 4, true),
    ("fmul v0.4s, v1.4s, v2.4s", 0x6e22_dc20, false, 4, true),
    ("fdiv v0.4s, v1.4s, v2.4s", 0x6e22_fc20, false, 4, true),
    ("fsqrt v0.4s, v1.4s", 0x6ea1_f820, false, 4, false),
    ("fadd v0.2s, v1.2s, v2.2s", 0x0e22_d420, false, 2, true),
    ("fsub v0.2s, v1.2s, v2.2s", 0x0ea2_d420, false, 2, true),
    ("fmul v0.2s, v1.2s, v2.2s", 0x2e22_dc20, false, 2, true),
    ("fdiv v0.2s, v1.2s, v2.2s", 0x2e22_fc20, false, 2, true),
    ("fsqrt v0.2s, v1.2s", 0x2ea1_f820, false, 2, false),
    ("fadd v0.2d, v1.2d, v2.2d", 0x4e62_d420, true, 2, true),
    ("fsub v0.2d, v1.2d, v2.2d", 0x4ee2_d420, true, 2, true),
    ("fmul v0.2d, v1.2d, v2.2d", 0x6e62_dc20, true, 2, true),
    ("fdiv v0.2d, v1.2d, v2.2d", 0x6e62_fc20, true, 2, true),
    ("fsqrt v0.2d, v1.2d", 0x6ee1_f820, true, 2, false),
];

/// One operand lane: a special value, or a random significand with an exponent at one of the
/// boundaries the result checks care about (the subnormal range, the smallest normals, the
/// largest finite values) or anywhere.
fn fp_lane(rng: &mut Rng, double: bool) -> u64 {
    let (exp_bits, frac_bits) = if double { (11u32, 52u32) } else { (8, 23) };
    let max_exp = (1u64 << exp_bits) - 1;
    let frac_mask = (1u64 << frac_bits) - 1;
    let sign = (rng.next() & 1) << (exp_bits + frac_bits);
    let frac = match rng.next() % 4 {
        0 => 0,
        1 => frac_mask,
        _ => rng.next() & frac_mask,
    };
    let exp = match rng.next() % 16 {
        0 => return sign,                          // zero
        1 => return sign | (max_exp << frac_bits), // infinity
        2 => return sign | (max_exp << frac_bits) | (1 << (frac_bits - 1)) | (frac >> 1), // qNaN
        3 => return sign | (max_exp << frac_bits) | (frac >> 1) | 1, // sNaN
        4 => 0,                                    // subnormal
        5 => 1,
        6 => 2,
        7 => 3,
        8 => max_exp - 1,
        9 => max_exp - 2,
        10 => max_exp / 2,
        11 => max_exp / 2 + 1,
        _ => 1 + rng.next() % (max_exp - 1),
    };
    sign | (exp << frac_bits) | frac
}

/// A second operand whose biased exponent puts the product or the quotient with `first` at
/// a chosen boundary: the underflow threshold, twice the smallest normal, or the overflow
/// threshold.
fn fp_partner(rng: &mut Rng, double: bool, first: u64, divide: bool) -> u64 {
    let (exp_bits, frac_bits) = if double { (11u32, 52u32) } else { (8, 23) };
    let max_exp = (1i64 << exp_bits) - 1;
    let bias = max_exp / 2;
    let frac_mask = (1u64 << frac_bits) - 1;
    let first_exp = ((first >> frac_bits) as i64) & max_exp;
    // The biased exponent the result should land near.
    let target = match rng.next() % 6 {
        0 => -1,
        1 => 0,
        2 => 1,
        3 => 2,
        4 => max_exp - 1,
        _ => max_exp,
    } + (rng.next() % 3) as i64
        - 1;
    let exp = if divide {
        first_exp - target + bias
    } else {
        target - first_exp + bias
    };
    let exp = exp.clamp(1, max_exp - 1) as u64;
    let sign = (rng.next() & 1) << (exp_bits + frac_bits);
    let frac = if rng.next().is_multiple_of(3) {
        0
    } else {
        rng.next() & frac_mask
    };
    sign | (exp << frac_bits) | frac
}

/// A vector of `lanes` operand lanes (the rest random, which a narrower form must ignore).
fn fp_vector(rng: &mut Rng, double: bool, lane: impl Fn(&mut Rng, usize) -> u64) -> u128 {
    let mut value = rng.u128();
    let (width, count) = if double { (64, 2) } else { (32, 4) };
    for index in 0..count {
        // Leave some upper lanes random so scalar and 64-bit forms see garbage above.
        if index > 0 && rng.next().is_multiple_of(4) {
            continue;
        }
        let mask = if double {
            u128::from(u64::MAX)
        } else {
            u128::from(u32::MAX)
        };
        let bits = u128::from(lane(rng, index)) & mask;
        value = (value & !(mask << (width * index))) | (bits << (width * index));
    }
    value
}

/// Whether lane `index` of `value` is a NaN in the given format.
fn lane_is_nan(value: u128, double: bool, index: usize) -> bool {
    if double {
        let lane = (value >> (64 * index)) as u64 & 0x7FFF_FFFF_FFFF_FFFF;
        lane > 0x7FF0_0000_0000_0000
    } else {
        let lane = (value >> (32 * index)) as u32 & 0x7FFF_FFFF;
        lane > 0x7F80_0000
    }
}

/// How a configuration's result is compared with T0's.
#[derive(Clone, Copy, PartialEq)]
enum FpCheck {
    /// The complete architectural state, FPSR included.
    Exact,
    /// Every register; FPSR is not tracked (`fp_no_flags`).
    Values,
    /// Every register unless the destination holds a NaN lane, where only NaN-ness must
    /// agree (`fp_host_nan`).
    ValuesModuloNan,
}

fn fp_arith_sweep(config: T1Config, check: FpCheck, rounds: usize) {
    let mut rng = Rng(0x5EED_F00D_CAFE_0001);
    for (name, word, double, lanes, binary) in FP_ARITH_CASES.iter().copied() {
        let divide = name.starts_with("fdiv");
        let product = name.starts_with("fmul") || divide;
        for round in 0..rounds {
            // The operands: independent lanes, or (for a multiply or divide, half of the
            // time) a second operand that lands the result at a boundary.
            let coupled = product && round % 2 == 0;
            let first = fp_vector(&mut rng, double, |rng, _| fp_lane(rng, double));
            let width = if double { 64 } else { 32 };
            let second = fp_vector(&mut rng, double, |rng, index| {
                if coupled {
                    fp_partner(rng, double, (first >> (width * index)) as u64, divide)
                } else {
                    fp_lane(rng, double)
                }
            });
            let accumulator = rng.u128();
            // Register shapes: distinct, and the aliased forms (the sources are the same or
            // the destination is a source), which the fast path must not clobber before its
            // check.
            let shape = round % 5;
            let word = match (shape, binary) {
                (1, true) => (word & !0x1F) | 1,                 // rd = rn
                (2, true) => (word & !0x1F) | 2,                 // rd = rm
                (3, true) => (word & !(0x1F << 16)) | (1 << 16), // rm = rn
                (1, false) => (word & !0x1F) | 1,                // rd = rn
                _ => word,
            };
            // With and without the operands resident in the vector cache.
            let prefix: &[u32] = if round % 3 == 0 {
                &[0x4EA1_1C21, 0x4EA2_1C42, 0x4EA0_1C00] // mov v1, v1; mov v2, v2; mov v0, v0
            } else {
                &[]
            };
            let fpsr = if round % 4 == 3 { 0 } else { 0x10 };
            let fpcr = match round % 16 {
                7 => 0x0040_0000,  // round towards plus infinity
                11 => 0x0100_0000, // flush-to-zero
                15 => 0x0200_0000, // default NaN
                _ => 0,
            };
            let mut words = prefix.to_vec();
            words.push(word);
            words.push(SVC0);
            let label = format!("{name} round {round} shape {shape} fpsr {fpsr:#x} fpcr {fpcr:#x}");
            let setup = |_base: u64| {
                let mut state = CpuState::new();
                for reg in 3..32 {
                    state.set_vr(reg, 0);
                }
                state.set_vr(0, accumulator);
                state.set_vr(1, first);
                state.set_vr(2, second);
                state.fpsr = fpsr;
                state.fpcr = fpcr;
                state
            };
            let (t0, mem0, outcome, mem1) = run_pair(&words, &[], &setup, config);
            assert_eq!(outcome.refused, 0, "{label}: the block was refused");
            let destination = (word & 0x1F) as u8;
            match check {
                FpCheck::Exact => assert_same(&label, &t0, &outcome.state, &mem0, &mem1),
                // A non-default FPCR takes the helper under every configuration.
                _ if fpcr != 0 => assert_same(&label, &t0, &outcome.state, &mem0, &mem1),
                FpCheck::Values => {
                    assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
                }
                FpCheck::ValuesModuloNan => {
                    let expected = t0.vr(destination);
                    let actual = outcome.state.vr(destination);
                    let any_nan = (0..lanes).any(|index| lane_is_nan(expected, double, index));
                    if any_nan {
                        for index in 0..lanes {
                            let nan = lane_is_nan(expected, double, index);
                            assert_eq!(
                                nan,
                                lane_is_nan(actual, double, index),
                                "{label}: lane {index} NaN-ness differs"
                            );
                            if !nan {
                                let mask = if double {
                                    u128::from(u64::MAX)
                                } else {
                                    u128::from(u32::MAX)
                                };
                                let shift = if double { 64 } else { 32 } * index;
                                assert_eq!(
                                    (expected >> shift) & mask,
                                    (actual >> shift) & mask,
                                    "{label}: lane {index} differs"
                                );
                            }
                        }
                        // The lanes above the result are zero either way.
                        let used = if double { 64 } else { 32 } * lanes;
                        if used < 128 {
                            assert_eq!(actual >> used, 0, "{label}: the upper lanes are not zero");
                        }
                        for reg in (0..32u8).filter(|reg| *reg != destination) {
                            assert_eq!(t0.vr(reg), outcome.state.vr(reg), "{label}: V{reg}");
                        }
                    } else {
                        assert_eq!(t0.v, outcome.state.v, "{label}: V differs");
                    }
                }
            }
        }
    }
}

/// The default (exact) configuration: values, NaN payloads and FPSR match T0 at every
/// boundary of the result checks, for every register shape, with and without resident
/// operands, with FPSR.IXC preset and clear, and under non-default FPCR settings.
#[test]
fn fp_arithmetic_boundaries_match_t0_and_fpsr() {
    fp_arith_sweep(T1Config::default(), FpCheck::Exact, 400);
    let no_cache = T1Config {
        neon_vreg_cache: false,
        ..T1Config::default()
    };
    fp_arith_sweep(no_cache, FpCheck::Exact, 120);
}

/// `fp_no_flags` (opt-in) gives up FPSR only: every value, NaN payloads included, is T0's.
#[test]
fn fp_no_flags_keeps_every_value_exact() {
    let config = T1Config {
        fp_no_flags: true,
        ..T1Config::default()
    };
    fp_arith_sweep(config, FpCheck::Values, 300);
}

/// `fp_no_flags` + `fp_host_nan` (opt-in): every non-NaN result is T0's and a NaN result
/// is a NaN.
#[test]
fn fp_host_nan_keeps_every_non_nan_value_exact() {
    let config = T1Config {
        fp_no_flags: true,
        fp_host_nan: true,
        ..T1Config::default()
    };
    fp_arith_sweep(config, FpCheck::ValuesModuloNan, 300);
    // Without `fp_no_flags` the knob does nothing: the configuration is exact.
    let alone = T1Config {
        fp_host_nan: true,
        ..T1Config::default()
    };
    fp_arith_sweep(alone, FpCheck::Exact, 60);
}
