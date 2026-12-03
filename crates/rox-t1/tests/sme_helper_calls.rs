//! The SME half of the single-instruction helper template: blocks that contain SME stay in the
//! JIT.
//!
//! Every test runs the same instruction words on T0 and on T1 from identical state and compares
//! the complete architectural state (including SME's ZA, SVCR, SMCR_ELx and ID images, plus
//! z/p/ffr) and the guest memory image. The translated run must not refuse a block (no
//! whole-block T0 fallback), and the helper sites it reports are the SME instructions the block
//! kept.

mod common;

use std::collections::HashMap;

use common::{CODE_OFF, DATA_OFF, GuestMem, new_cache};
use rox_a64::{Op, Persona, SveSize, SysOp, SysReg, decode};
use rox_cache::Cache;
use rox_interp::{Trap, step_with};
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config, TranslatedBlock};

/// The persona these tests decode and translate with. SME decoding is not persona-gated, so
/// MAX is the same choice the SVE helper tests make.
const PERSONA: Persona = Persona::MAX;

// ---------------------------------------------------------------------------
// Encoders (see docs/SME.md section 3 for the field layouts)
// ---------------------------------------------------------------------------

fn ptrue_word(size: SveSize, pd: u32, pattern: u32) -> u32 {
    0x2518_E000 | (size.log2_bytes() << 22) | (pattern << 5) | pd
}

fn dup_word(size: SveSize, zdn: u32, rn: u32) -> u32 {
    0x0520_3800 | (size.log2_bytes() << 22) | (rn << 5) | zdn
}

/// SMSTART (start) / SMSTOP (!start) with the given SVCR field selection.
fn smvcr_word(sm: bool, za: bool, start: bool) -> u32 {
    let field = u32::from(sm) | (u32::from(za) << 1);
    0xD503_4000 | (field << 9) | (u32::from(start) << 8) | 0x7F
}

fn zero_word(mask: u8) -> u32 {
    0xC008_0000 | u32::from(mask)
}

fn za_field(size: SveSize) -> u32 {
    size.log2_bytes()
}

/// MOVA ZAda.T[Ws, offs], Pg/M, Zn.T (to_vec == false) and its reverse.
#[allow(clippy::too_many_arguments)]
fn mova_word(
    size: SveSize,
    tile: u32,
    off: u32,
    ws: u32,
    vertical: bool,
    pg: u32,
    zr: u32,
    to_vec: bool,
) -> u32 {
    let esz = za_field(size);
    let slot = (tile << (4 - esz)) | off;
    let common = (esz << 22) | (u32::from(vertical) << 15) | ((ws - 12) << 13) | (pg << 10);
    if to_vec {
        0xC002_0000 | common | (slot << 5) | zr
    } else {
        0xC000_0000 | common | (zr << 5) | slot
    }
}

#[allow(clippy::too_many_arguments)]
fn movaq_word(tile: u32, ws: u32, vertical: bool, pg: u32, zr: u32, to_vec: bool) -> u32 {
    let common = (u32::from(vertical) << 15) | ((ws - 12) << 13) | (pg << 10);
    if to_vec {
        0xC0C3_0000 | common | (tile << 5) | zr
    } else {
        0xC0C1_0000 | common | (zr << 5) | tile
    }
}

#[allow(clippy::too_many_arguments)]
fn ldst1_word(
    size: SveSize,
    tile: u32,
    off: u32,
    ws: u32,
    vertical: bool,
    pg: u32,
    rn: u32,
    rm: u32,
    store: bool,
) -> u32 {
    let esz = za_field(size);
    let slot = (tile << (4 - esz)) | off;
    0xE000_0000
        | (esz << 22)
        | (u32::from(store) << 21)
        | (rm << 16)
        | (u32::from(vertical) << 15)
        | ((ws - 12) << 13)
        | (pg << 10)
        | (rn << 5)
        | slot
}

fn ldstq_word(tile: u32, ws: u32, vertical: bool, pg: u32, rn: u32, rm: u32, store: bool) -> u32 {
    0xE1C0_0000
        | (u32::from(store) << 21)
        | (rm << 16)
        | (u32::from(vertical) << 15)
        | ((ws - 12) << 13)
        | (pg << 10)
        | (rn << 5)
        | tile
}

fn zamem_word(store: bool, rv: u32, rn: u32, imm: u32) -> u32 {
    0xE100_0000 | (u32::from(store) << 21) | ((rv - 12) << 13) | (rn << 5) | imm
}

fn addvec_word(va: bool, size: SveSize, zad: u32, zn: u32, pn: u32, pm: u32) -> u32 {
    let base = match size {
        SveSize::D => 0xC0D0_0000,
        _ => 0xC090_0000,
    };
    base | (u32::from(va) << 16) | zad | (zn << 5) | (pn << 10) | (pm << 13)
}

#[allow(clippy::too_many_arguments)]
fn outerint_word(
    size: SveSize,
    zad: u32,
    zn: u32,
    zm: u32,
    pn: u32,
    pm: u32,
    unsigned_n: bool,
    unsigned_m: bool,
    sub: bool,
) -> u32 {
    let base = match size {
        SveSize::H => 0xA0C0_0000,
        _ => 0xA080_0000,
    };
    base | (u32::from(unsigned_n) << 24)
        | (u32::from(unsigned_m) << 21)
        | (u32::from(sub) << 4)
        | zad
        | (zn << 5)
        | (zm << 16)
        | (pn << 10)
        | (pm << 13)
}

#[allow(clippy::too_many_arguments)]
fn outerfp_word(size: SveSize, zad: u32, zn: u32, zm: u32, pn: u32, pm: u32, sub: bool) -> u32 {
    let base = match size {
        SveSize::D => 0x80C0_0000,
        _ => 0x8080_0000,
    };
    base | (u32::from(sub) << 4) | zad | (zn << 5) | (zm << 16) | (pn << 10) | (pm << 13)
}

fn outerbf_word(zad: u32, zn: u32, zm: u32, pn: u32, pm: u32, sub: bool) -> u32 {
    0x8180_0000 | (u32::from(sub) << 4) | zad | (zn << 5) | (zm << 16) | (pn << 10) | (pm << 13)
}

fn sysreg_bits(reg: SysReg) -> u32 {
    (u32::from(reg.op0() & 1) << 19)
        | (u32::from(reg.op1()) << 16)
        | (u32::from(reg.crn()) << 12)
        | (u32::from(reg.crm()) << 8)
        | (u32::from(reg.op2()) << 5)
}

fn mrs_word(rt: u32, reg: SysReg) -> u32 {
    0xD530_0000 | sysreg_bits(reg) | rt
}

fn msr_word(rt: u32, reg: SysReg) -> u32 {
    0xD510_0000 | sysreg_bits(reg) | rt
}

fn b_ne(offset_insns: i32) -> u32 {
    0x5400_0000 | (((offset_insns as u32) & 0x7FFFF) << 5) | 1
}

fn cmp_imm(imm: u32) -> u32 {
    0xF100_001F | ((imm & 0xfff) << 10)
}

const ADD_X0_1: u32 = 0x9100_0400;
const SVC0: u32 = 0xD400_0001;

// ---------------------------------------------------------------------------
// Program shapes
// ---------------------------------------------------------------------------

/// The mixed loop: ptrue / SMSTART / ZERO as a prologue, then a body whose fourteen
/// instructions are all SME or SVE and which also contains two scalar instructions and a
/// backward branch. The loop revisits the body four times, so the ZA accumulators (ADDHA,
/// ADDVA, SMOPA, BFMOPA, FMOPA) build up a non-trivial ZA image, and the LD1W/ST1W pair keeps
/// ZA row 2 and the data page moving.
fn loop_words() -> Vec<u32> {
    // SMSTART resets Z/P/FFR, so the predicate is established after it.
    let mut words = vec![
        smvcr_word(true, true, true),       // smstart sm, za
        ptrue_word(SveSize::S, 0, 0b11111), // ptrue p0.s, all
        zero_word(0xFF),                    // zero {za}
    ];
    let body = [
        dup_word(SveSize::S, 0, 2), // dup z0.s, w2
        // mova za0h.s[w12, 0], p0/m, z0.s
        mova_word(SveSize::S, 0, 0, 12, false, 0, 0, false),
        // mova za3v.s[w13, 1], p0/m, z0.s
        mova_word(SveSize::S, 3, 1, 13, true, 0, 0, false),
        // mova z1.s, p0/m, za0h.s[w12, 0]
        mova_word(SveSize::S, 0, 0, 12, false, 0, 1, true),
        addvec_word(false, SveSize::S, 0, 1, 0, 0), // addha za0.s, p0/m, p0/m, z1.s
        addvec_word(true, SveSize::S, 3, 1, 0, 0),  // addva za3.s, p0/m, p0/m, z1.s
        outerint_word(SveSize::B, 1, 0, 0, 0, 0, false, false, false), // smopa za1.s, ...
        outerbf_word(2, 1, 1, 0, 0, false),         // bfmopa za2.s, p0/m, p0/m, z1.h, z1.h
        outerfp_word(SveSize::S, 2, 1, 1, 0, 0, false), // fmopa za2.s, ...
        // ld1w {za2h.s[w14, 0]}, p0/z, [x1, x5, lsl #2]
        ldst1_word(SveSize::S, 2, 0, 14, false, 0, 1, 5, false),
        // st1w {za2h.s[w14, 0]}, p0, [x1, x6, lsl #2]
        ldst1_word(SveSize::S, 2, 0, 14, false, 0, 1, 6, true),
        ADD_X0_1,   // add x0, x0, #1
        cmp_imm(4), // cmp x0, #4
        b_ne(-13),  // b.ne body
    ];
    words.extend_from_slice(&body);
    words.push(SVC0);
    words
}

/// One pass over the SME surface the loop does not visit: the quadword forms, the whole-ZA-row
/// LDR/STR ZA, the SME system registers and the SMSTOP side effects.
fn state_words() -> Vec<u32> {
    vec![
        smvcr_word(true, true, true),             // 0:  smstart sm, za
        ptrue_word(SveSize::S, 0, 0b11111),       // 4:  ptrue p0.s, all
        dup_word(SveSize::D, 0, 2),               // 8:  dup z0.d, x2
        zero_word(0x02),                          // 12: zero {za1.h}
        movaq_word(5, 12, false, 0, 0, false),    // 16: mova za5h.q[w12, 0], p0/m, z0.q
        movaq_word(5, 12, false, 0, 2, true),     // 20: mova z2.q, p0/m, za5h.q[w12, 0]
        ldstq_word(6, 12, false, 0, 1, 5, true),  // 24: st1q {za6h.q[w12, 0]}, p0, [x1, x5, lsl #4]
        ldstq_word(7, 12, false, 0, 1, 5, false), // 28: ld1q {za7h.q[w12, 0]}, p0/z, [x1, x5, lsl #4]
        mrs_word(4, SysReg::SVCR),                // 32: mrs x4, svcr
        msr_word(4, SysReg::SVCR),                // 36: msr svcr, x4
        mrs_word(6, SysReg::SMCR_EL1),            // 40: mrs x6, smcr_el1
        msr_word(6, SysReg::SMCR_EL1),            // 44: msr smcr_el1, x6
        mrs_word(8, SysReg::ID_AA64PFR1_EL1),     // 48: mrs x8, id_aa64pfr1_el1
        mrs_word(9, SysReg::ZCR_EL1),             // 52: mrs x9, zcr_el1
        msr_word(9, SysReg::ZCR_EL1),             // 56: msr zcr_el1, x9
        zamem_word(false, 15, 7, 3),              // 60: ldr za[w15, 3], [x7, #3, mul vl]
        zamem_word(true, 15, 7, 9),               // 64: str za[w15, 9], [x7, #9, mul vl]
        smvcr_word(true, false, false),           // 68: smstop sm
        mrs_word(10, SysReg::SVCR),               // 72: mrs x10, svcr
        smvcr_word(false, true, false),           // 76: smstop za
        mrs_word(11, SysReg::SVCR),               // 80: mrs x11, svcr
        SVC0,                                     // 84: svc #0
    ]
}

fn data_image() -> Vec<u8> {
    (0..1024u32)
        .map(|i| (i.wrapping_mul(7).wrapping_add(1) & 0xff) as u8)
        .collect()
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Outcome {
    state: CpuState,
    mem: Vec<u8>,
    exit: BlockExit,
    blocks: usize,
    stats: rox_t1::T1Stats,
    refused: usize,
}

fn seed(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.x[1] = base + DATA_OFF as u64;
    state.x[2] = 3; // the duplicated vector value
    state.x[5] = 1; // ld1w/st1q/ld1q index
    state.x[6] = 4; // st1w index (16 bytes past the load)
    state.x[7] = base + DATA_OFF as u64;
    state
}

fn setup_mem(words: &[u32], data: &[u8]) -> GuestMem {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    mem.install_bytes(DATA_OFF, data);
    mem
}

fn run_t0(mem: &mut GuestMem) -> CpuState {
    let mut state = seed(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut steps = 0;
    loop {
        match step_with(&mut state, mem, &PERSONA) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 200_000, "T0 did not stop");
    }
    state
}

fn run_t1(mem: &mut GuestMem, config: T1Config) -> Outcome {
    let mut state = seed(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut compiled = 0usize;
    let exit = loop {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, mem, pc, PERSONA)
                    .unwrap_or_else(|error| panic!("T1 refused a block at {pc:#x}: {error}"));
                compiled += 1;
                assert!(compiled < 10_000, "T1 did not stop");
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block_with_mem(&block, &mut state, mem)
            .unwrap_or_else(|error| panic!("block at {pc:#x} failed: {error}"));
        if !exit.is_continue() {
            break exit;
        }
    };
    let stats = jit.stats();
    Outcome {
        state,
        mem: mem.snapshot(),
        exit,
        blocks: compiled,
        stats,
        refused: jit.refused_pcs(),
    }
}

/// Compare every architecturally visible field, including the whole SME state.
fn assert_same(label: &str, t0: &CpuState, t1: &CpuState, mem0: &[u8], mem1: &[u8]) {
    for reg in 0..31 {
        assert_eq!(t0.x[reg], t1.x[reg], "{label}: x{reg} differs");
    }
    assert_eq!(t0.sp, t1.sp, "{label}: sp differs");
    assert_eq!(t0.pc, t1.pc, "{label}: pc differs");
    assert_eq!(t0.nzcv, t1.nzcv, "{label}: nzcv differs");
    assert_eq!(t0.fpcr, t1.fpcr, "{label}: fpcr differs");
    assert_eq!(t0.fpsr, t1.fpsr, "{label}: fpsr differs");
    assert_eq!(t0.z, t1.z, "{label}: z registers differ");
    assert_eq!(t0.p, t1.p, "{label}: p registers differ");
    assert_eq!(t0.ffr, t1.ffr, "{label}: ffr differs");
    assert_eq!(t0.zcr_el1, t1.zcr_el1, "{label}: zcr_el1 differs");
    assert_eq!(t0.svcr, t1.svcr, "{label}: svcr differs");
    assert_eq!(t0.svl_bits, t1.svl_bits, "{label}: svl_bits differs");
    assert_eq!(t0.smcr_el1, t1.smcr_el1, "{label}: smcr_el1 differs");
    assert_eq!(t0.smcr_el3, t1.smcr_el3, "{label}: smcr_el3 differs");
    assert_eq!(
        t0.id_aa64smfr0_el1, t1.id_aa64smfr0_el1,
        "{label}: id_aa64smfr0_el1 differs"
    );
    assert_eq!(
        t0.id_aa64pfr1_el1, t1.id_aa64pfr1_el1,
        "{label}: id_aa64pfr1_el1 differs"
    );
    assert_eq!(t0.za.bytes, t1.za.bytes, "{label}: ZA differs");
    assert_eq!(t0.zt0.bytes, t1.zt0.bytes, "{label}: ZT0 differs");
    assert_eq!(mem0, mem1, "{label}: guest memory differs");
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The encoder table decodes to exactly the ops these tests mean to exercise.
#[test]
fn sme_test_words_decode_as_expected() {
    let check = |word: u32, expected: Op| {
        let inst = decode(word, 0, &PERSONA);
        assert_eq!(inst.op, expected, "word {word:#010x}");
    };
    check(
        smvcr_word(true, true, true),
        Op::SmeSvcr {
            sm: true,
            za: true,
            start: true,
        },
    );
    check(zero_word(0x02), Op::SmeZero { mask: 0x02 });
    check(
        mova_word(SveSize::S, 3, 1, 13, true, 0, 0, false),
        Op::SmeMova {
            size: SveSize::S,
            tile: 3,
            off: 1,
            ws: 13,
            vertical: true,
            pg: 0,
            zr: 0,
            to_vec: false,
        },
    );
    check(
        mova_word(SveSize::S, 0, 0, 12, false, 0, 1, true),
        Op::SmeMova {
            size: SveSize::S,
            tile: 0,
            off: 0,
            ws: 12,
            vertical: false,
            pg: 0,
            zr: 1,
            to_vec: true,
        },
    );
    check(
        movaq_word(5, 12, false, 0, 0, false),
        Op::SmeMovaQ {
            tile: 5,
            ws: 12,
            vertical: false,
            pg: 0,
            zr: 0,
            to_vec: false,
        },
    );
    check(
        ldst1_word(SveSize::S, 2, 0, 14, false, 0, 1, 6, true),
        Op::SmeLdSt1 {
            size: SveSize::S,
            tile: 2,
            off: 0,
            ws: 14,
            vertical: false,
            pg: 0,
            rn: 1,
            rm: 6,
            store: true,
        },
    );
    check(
        ldstq_word(7, 12, false, 0, 1, 5, false),
        Op::SmeLdStQ {
            tile: 7,
            ws: 12,
            vertical: false,
            pg: 0,
            rn: 1,
            rm: 5,
            store: false,
        },
    );
    check(
        zamem_word(true, 15, 7, 9),
        Op::SmeZaMem {
            store: true,
            rv: 15,
            rn: 7,
            imm: 9,
        },
    );
    check(
        addvec_word(true, SveSize::S, 3, 1, 0, 0),
        Op::SmeAddVec {
            va: true,
            size: SveSize::S,
            zad: 3,
            zn: 1,
            pn: 0,
            pm: 0,
        },
    );
    check(
        outerint_word(SveSize::B, 1, 0, 0, 0, 0, false, false, false),
        Op::SmeOuterInt {
            size: SveSize::B,
            zad: 1,
            zn: 0,
            zm: 0,
            pn: 0,
            pm: 0,
            unsigned_n: false,
            unsigned_m: false,
            sub: false,
        },
    );
    check(
        outerfp_word(SveSize::S, 2, 1, 1, 0, 0, false),
        Op::SmeOuterFp {
            size: SveSize::S,
            zad: 2,
            zn: 1,
            zm: 1,
            pn: 0,
            pm: 0,
            sub: false,
        },
    );
    check(
        outerbf_word(2, 1, 1, 0, 0, false),
        Op::SmeOuterBf {
            zad: 2,
            zn: 1,
            zm: 1,
            pn: 0,
            pm: 0,
            sub: false,
        },
    );
    check(
        mrs_word(4, SysReg::SMCR_EL1),
        Op::System {
            op: SysOp::Mrs {
                rt: 4,
                reg: SysReg::SMCR_EL1,
            },
        },
    );
    check(
        msr_word(9, SysReg::ZCR_EL1),
        Op::System {
            op: SysOp::Msr {
                rt: 9,
                reg: SysReg::ZCR_EL1,
            },
        },
    );
}

#[test]
fn sme_loop_stays_in_the_jit_and_matches_t0() {
    let words = loop_words();
    let data = data_image();
    let mut mem = setup_mem(&words, &data);
    let initial = mem.snapshot();
    let t0 = run_t0(&mut mem);
    let mem0 = mem.snapshot();
    mem.restore(&initial);
    let outcome = run_t1(
        &mut mem,
        T1Config {
            helper_memory: true,
            native_sve: false,
            ..T1Config::default()
        },
    );
    assert_same("SME loop", &t0, &outcome.state, &mem0, &outcome.mem);
    assert_eq!(outcome.state.x[0], 4, "the loop ran four times");
    assert_eq!(
        outcome.state.svcr, 3,
        "the block left PSTATE.SM|PSTATE.ZA enabled"
    );
    assert!(
        outcome.state.za.bytes.iter().any(|&byte| byte != 0),
        "the loop left a non-trivial ZA image"
    );
    assert!(
        outcome.stats.helper_sites >= 14,
        "every SVE/SME instruction of the loop is a helper site, got {}",
        outcome.stats.helper_sites
    );
    assert!(
        outcome.stats.helper_memory_sites >= 2,
        "ld1w and st1w are memory helper sites, got {}",
        outcome.stats.helper_memory_sites
    );
    assert_eq!(outcome.refused, 0, "no block was refused");
    assert!(
        outcome.blocks <= 3,
        "the prologue and body blocks at most, got {}",
        outcome.blocks
    );
    assert!(
        matches!(outcome.exit, BlockExit::Syscall { .. }),
        "the program stops on its SVC"
    );
}

#[test]
fn sme_state_and_system_registers_match_t0() {
    let words = state_words();
    let data = data_image();
    let mut mem = setup_mem(&words, &data);
    let initial = mem.snapshot();
    let t0 = run_t0(&mut mem);
    let mem0 = mem.snapshot();
    mem.restore(&initial);
    let outcome = run_t1(
        &mut mem,
        T1Config {
            helper_memory: true,
            native_sve: false,
            ..T1Config::default()
        },
    );
    assert_same("SME state", &t0, &outcome.state, &mem0, &outcome.mem);
    assert_eq!(outcome.refused, 0, "no block was refused");
    assert_eq!(outcome.state.svcr, 0, "SMSTOP SM and SMSTOP ZA both ran");
    assert_eq!(
        outcome.state.smcr_el1, t0.smcr_el1,
        "the SMCR_EL1 round trip kept the reset image"
    );
    assert!(
        !outcome.state.za.bytes.iter().any(|&byte| byte != 0),
        "SMSTOP ZA cleared the array"
    );
    assert_eq!(
        outcome.state.x[4], 3,
        "SVCR read back as PSTATE.SM|PSTATE.ZA"
    );
    assert_eq!(outcome.state.x[10], 2, "SMSTOP SM cleared only PSTATE.SM");
    assert_eq!(outcome.state.x[11], 0, "SMSTOP ZA cleared the last bit");
    // The quadword store wrote 64 bytes one element past the data start.
    assert_ne!(
        &outcome.mem[DATA_OFF + 16..DATA_OFF + 80],
        &data[16..80],
        "the st1q wrote ZA back to memory"
    );
    assert_eq!(
        outcome.stats.helper_sites, 21,
        "every instruction but the SVC is a helper site"
    );
    assert!(
        outcome.stats.helper_memory_sites >= 4,
        "st1q, ld1q, ldr za and str za are memory helper sites, got {}",
        outcome.stats.helper_memory_sites
    );
}

#[test]
fn sme_memory_instructions_keep_the_refusal_without_helper_memory() {
    // The default configuration does not enable the memory half, so the block that starts at an
    // SME load keeps the documented whole-block refusal.
    let words = loop_words();
    let data = data_image();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    mem.install_bytes(DATA_OFF, &data);
    let mut state = seed(mem.base());
    state.pc = mem.addr(CODE_OFF + 48);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config {
        native_sve: false,
        ..T1Config::default()
    });
    let error = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect_err("an SME memory block is refused without helper_memory");
    assert!(
        matches!(error, rox_t1::T1Error::Unsupported { .. }),
        "expected Unsupported, got {error}"
    );
    assert_eq!(jit.refused_pcs(), 1, "the refusal is remembered");
}

#[test]
fn sme_helper_calls_off_keeps_the_whole_block_refusal() {
    let words = loop_words();
    let data = data_image();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    mem.install_bytes(DATA_OFF, &data);
    let mut state = seed(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config {
        helper_calls: false,
        native_sve: false,
        ..T1Config::default()
    });
    let error = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect_err("the kill switch restores the refusal");
    assert!(matches!(error, rox_t1::T1Error::Unsupported { .. }));
}

#[test]
fn an_undefined_sme_helper_reports_a_helper_fault() {
    // MOVA requires PSTATE.SM and PSTATE.ZA; both are clear here, so the interpreter reports an
    // undefined instruction and the block exits with HelperFault at the MOVA's PC instead of
    // re-executing the block forever.
    let words = vec![mova_word(SveSize::S, 0, 0, 12, false, 0, 0, false), SVC0];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = seed(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config {
        native_sve: false,
        ..T1Config::default()
    });
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect("the register-only MOVA block translates");
    match jit.run_block(&block, &mut state) {
        Err(rox_t1::T1Error::HelperFault { pc, trap }) => {
            assert_eq!(pc, mem.addr(CODE_OFF), "the fault names the MOVA");
            assert!(
                matches!(trap, Some(Trap::Undefined { .. })),
                "the trap is the interpreter's undefined-instruction trap"
            );
        }
        other => panic!("expected HelperFault, got {other:?}"),
    }
}

/// A persistent image of an SME helper block replays into a fresh cache and still runs.
#[test]
fn an_sme_helper_block_replays_from_a_cache_image() {
    let words = loop_words();
    let data = data_image();
    let config = T1Config {
        helper_memory: true,
        native_sve: false,
        ..T1Config::default()
    };
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    mem.install_bytes(DATA_OFF, &data);
    let initial = mem.snapshot();
    let mut cache = new_cache();
    let base = cache.rx_addr();
    let capacity = cache.capacity() as u64;
    let mut jit = T1::new(config);
    let mut state = seed(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    loop {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, &mem, pc, PERSONA)
                    .expect("the block translates");
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .expect("block runs");
        if !exit.is_continue() {
            break;
        }
    }
    let first = state;
    let first_mem = mem.snapshot();
    let image = jit.cache_image(&cache).expect("the cache exports");
    assert!(jit.stats().helper_sites >= 14);
    drop(cache);
    drop(jit);

    let mut cache = Cache::new_at(base - capacity, capacity as usize).expect("reopen the cache");
    let mut jit = T1::new(config);
    let loaded = jit
        .import_cache(&mut cache, &image)
        .expect("the image imports");
    let mut replayed: HashMap<u64, TranslatedBlock> = HashMap::new();
    for block in &loaded {
        replayed.insert(block.guest_pc, *block);
    }
    mem.restore(&initial);
    let mut state = seed(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut compiles = 0;
    loop {
        let pc = state.pc;
        let block = match replayed.get(&pc) {
            Some(block) => *block,
            None => {
                compiles += 1;
                let block = jit
                    .compile(&mut cache, &state, &mem, pc, PERSONA)
                    .expect("no new translation is needed");
                replayed.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .expect("replayed block runs");
        if !exit.is_continue() {
            break;
        }
    }
    assert_eq!(compiles, 0, "every executed PC came from the image");
    assert_eq!(state.x[0], first.x[0]);
    assert_eq!(state.pc, first.pc);
    assert_eq!(state.nzcv, first.nzcv);
    assert_eq!(state.svcr, first.svcr);
    assert_eq!(state.za.bytes, first.za.bytes, "ZA survived the replay");
    assert!(
        mem.snapshot() == first_mem,
        "the replayed run left the same memory image"
    );
    for reg in 0..31 {
        assert_eq!(state.x[reg], first.x[reg], "x{reg} differs after import");
    }
}
