//! `T1::compile_region` against T0: hand-written R1 loop traces under many register assignments.
//!
//! Each program is run on T0, then on T1 with one loop promoted to a region whose plan is built
//! here (the trace is given as block start indices; edges are derived from the instructions).
//! The register assignment is either explicit or drawn from a seeded generator, so every valid
//! assignment shape is exercised: region homes in free hosts, in borrowed static homes, in
//! evicted ones, moved static homes, SP in a region home and SP in memory.
//!
//! Programs are hand-assembled (aarch64-linux-gnu-as); the source is in the comments.

mod common;

use std::collections::HashMap;

use rox_a64::{Inst, Op, Persona, decode};
use rox_asm::Reg as HostReg;
use rox_interp::{Trap, step};
use rox_mem::Memory;
use rox_state::CpuState;
use rox_t1::region::{
    BlockEnd, Edge, LabelFlags, LeaveKind, REGION_HOSTS, RegLoc, RegionBlock, RegionError,
    RegionPlan, RegionShape, is_terminator, verify_plan,
};
use rox_t1::{BlockExit, T1, T1Config, TranslatedBlock};

/// mov x8, #0 ; mov x6, #0 ; mov x7, #3
/// 1: ldrsh w5, [x0, x8, lsl #1] ; add w8, w8, #1 ; mul w5, w5, w7 ; add x6, x6, x5
///    str w6, [x0, x8, lsl #2] ; add x7, x7, #1 ; cmp w8, #40 ; b.ne 1b
/// hlt
const P1: &[u32] = &[
    0xd2800008, 0xd2800006, 0xd2800067, 0x78e87805, 0x11000508, 0x1b077ca5, 0x8b0500c6, 0xb8287806,
    0x910004e7, 0x7100a11f, 0x54ffff21, 0xd4400000,
];

/// mov x9, #50 ; mov x10, #0 ; mov x11, #1
/// 1: cbz x9, 3f ; add x10, x10, x9 ; tbnz x10, #9, 2f ; eor x11, x11, x10, lsl #1
///    sub x9, x9, #1 ; b 1b
/// 2: add x11, x11, #7 ; sub x9, x9, #1 ; sub x10, x10, #300 ; b 1b
/// 3: hlt
const P2: &[u32] = &[
    0xd2800649, 0xd280000a, 0xd280002b, 0xb4000149, 0x8b09014a, 0x3748008a, 0xca0a056b, 0xd1000529,
    0x17fffffb, 0x91001d6b, 0xd1000529, 0xd104b14a, 0x17fffff7, 0xd4400000,
];

/// mov x1, #0 ; mov x2, #37 ; mov x3, #0 ; cmp x2, #0
/// 1: b.eq 4f ; add x3, x3, x2 ; tst x3, #4 ; b.ne 2f ; add x1, x1, #3 ; b 3f ; nop ; nop
/// 2: add x1, x1, x3 ; stp x1, x3, [sp, #-16]! ; ldp x4, x5, [sp], #16 ; add x1, x4, x5, lsr #3
/// 3: subs x2, x2, #1 ; b 1b
/// 4: hlt
const P3: &[u32] = &[
    0xd2800001, 0xd28004a2, 0xd2800003, 0xf100005f, 0x540001c0, 0x8b020063, 0xf27e007f, 0x540000a1,
    0x91000c21, 0x14000007, 0xd503201f, 0xd503201f, 0x8b030021, 0xa9bf0fe1, 0xa8c117e4, 0x8b450c81,
    0xf1000442, 0x17fffff3, 0xd4400000,
];

/// sub sp, sp, #64 ; mov x12, #7 ; mov x13, #0 ; mov x14, #5 ; mov x15, #0
/// 1: str x13, [sp, #8] ; add x13, x13, x14 ; ldr x16, [sp, #8] ; add x15, x15, x16
///    str x15, [sp, x12, lsl #3] ; add x19, x19, x15 ; eor x20, x20, x19 ; add x0, x0, x20
///    adds x14, x14, x0 ; ccmp x12, #3, #4, vc ; sub x12, x12, #1 ; cbnz x12, 1b
/// add sp, sp, #64 ; hlt
const P4: &[u32] = &[
    0xd10103ff, 0xd28000ec, 0xd280000d, 0xd28000ae, 0xd280000f, 0xf90007ed, 0x8b0e01ad, 0xf94007f0,
    0x8b1001ef, 0xf82c7bef, 0x8b0f0273, 0xca130294, 0x8b140000, 0xab0001ce, 0xfa437984, 0xd100058c,
    0xb5fffeac, 0x910103ff, 0xd4400000,
];

/// mov x21, #100 ; mov x22, #0 ; mov x23, #0
/// 1: subs x21, x21, #3 ; b.mi 3f ; cset x24, hi ; add x22, x22, x24 ; tbz x21, #2, 1b
///    add x23, x23, x21 ; cmp x23, #700 ; b.lo 1b
/// 3: hlt
const P5: &[u32] = &[
    0xd2800c95, 0xd2800016, 0xd2800017, 0xf1000eb5, 0x540000e4, 0x9a9f97f8, 0x8b1802d6, 0x3617ff95,
    0x8b1502f7, 0xf10af2ff, 0x54ffff23, 0xd4400000,
];

/// mov x1, #40 ; mov x2, #0 ; mov x3, #0
/// 1: cmp x1, #20 ; tbz x1, #0, 2f ; add x2, x2, #5 ; b 3f
/// 2: add x3, x3, x1
/// 3: csinc x2, x2, x3, lt ; b.hi 4f ; eor x3, x3, x2
/// 4: sub x1, x1, #1 ; cbnz x1, 1b
/// hlt
///
/// A diamond whose join reads the flags set before it, then a second diamond.
const P6: &[u32] = &[
    0xd2800501, 0xd2800002, 0xd2800003, 0xf100503f, 0x36000061, 0x91001442, 0x14000002, 0x8b010063,
    0x9a83b442, 0x54000048, 0xca020063, 0xd1000421, 0xb5fffee1, 0xd4400000,
];

/// mov x5, #41 ; mov x6, #0 ; cmp x5, #0
/// 1: b.eq 9f ; add x6, x6, x5 ; tbnz x6, #1, 2f ; subs x5, x5, #1 ; b 3f
/// 2: sub x6, x6, #3 ; subs x5, x5, #2 ; b.le 9f
/// 3: add x7, x7, x6 ; b 1b
/// 9: hlt
///
/// The head reads flags that both arms set; they reach it through a join.
const P7: &[u32] = &[
    0xd2800525, 0xd2800006, 0xf10000bf, 0x54000140, 0x8b0500c6, 0x37080066, 0xf10004a5, 0x14000004,
    0xd1000cc6, 0xf10008a5, 0x5400006d, 0x8b0600e7, 0x17fffff7, 0xd4400000,
];

/// mov x1, #16 ; mov x6, #1000 ; scvtf d1, x1 ; fmov d0, xzr
/// 1: ldr d2, [x0, x1, lsl #3] ; fadd d0, d0, d2 ; fmul d3, d2, d1 ; str d3, [x0, x1, lsl #3]
///    udiv x5, x6, x1 ; add x7, x7, x5 ; fcmp d0, d2 ; csinc x8, x8, x7, gt
///    subs x1, x1, #1 ; b.ne 1b
/// fmov x9, d0 ; hlt
const P8: &[u32] = &[
    0xd2800201, 0xd2807d06, 0x9e620021, 0x9e6703e0, 0xfc617802, 0x1e622800, 0x1e610843, 0xfc217803,
    0x9ac108c5, 0x8b0500e7, 0x1e622000, 0x9a87c508, 0xf1000421, 0x54fffee1, 0x9e660009, 0xd4400000,
];

/// mov x1, #12 ; ldr q4, [x0, #32]
/// 1: ldr q5, [x0, x1, lsl #4] ; add v4.4s, v4.4s, v5.4s ; eor v6.16b, v4.16b, v5.16b
///    str q6, [x0, x1, lsl #4] ; umov w10, v4.s[1] ; add x11, x11, x10 ; adds x12, x12, x11
///    csinc x13, x13, x12, cc ; tbz x1, #0, 2f ; fmov d7, x11 ; sdiv x14, x12, x1
/// 2: sub x1, x1, #1 ; cbnz x1, 1b
/// hlt
const P9: &[u32] = &[
    0xd2800181, 0x3dc00804, 0x3ce17805, 0x4ea58484, 0x6e251c86, 0x3ca17806, 0x0e0c3c8a, 0x8b0a016b,
    0xab0b018c, 0x9a8c35ad, 0x36000061, 0x9e670167, 0x9ac10d8e, 0xd1000421, 0xb5fffe81, 0xd4400000,
];

/// mov x21, #25 ; mov x22, #0 ; mov x9, #3
/// 1: add x22, x22, x21 ; mov x0, x22 ; bl f ; add x22, x22, x0 ; eor x9, x9, x22
///    subs x21, x21, #1 ; b.ne 1b
/// hlt
/// f: add x0, x0, x9, lsl #1 ; tbz x0, #3, 2f ; sub x0, x0, #5 ; 2: ret
const P10: &[u32] = &[
    0xd2800335, 0xd2800016, 0xd2800069, 0x8b1502d6, 0xaa1603e0, 0x94000006, 0x8b0002d6, 0xca160129,
    0xf10006b5, 0x54ffff41, 0xd4400000, 0x8b090400, 0x36180040, 0xd1001400, 0xd65f03c0,
];

/// Flags live across a real call only because the callee reads them at its entry (the
/// continuation does not).
///
/// mov x21, #25 ; mov x22, #0
/// 1: cmp x21, #7 ; mul x0, x22, x21 ; bl f ; add x22, x22, x0 ; subs x21, x21, #1 ; b.ne 1b
/// hlt
/// f: csel x0, x0, x21, hi ; add x0, x0, #3 ; ret
const P14: &[u32] = &[
    0xd2800335, 0xd2800016, 0xf1001ebf, 0x9b157ec0, 0x94000005, 0x8b0002d6, 0xf10006b5, 0x54ffff61,
    0xd4400000, 0x9a958000, 0x91000c00, 0xd65f03c0,
];

/// mov x21, #40 ; mov x22, #0 ; adr x17, t1 ; adr x18, t2
/// 1: add x22, x22, #3 ; tst x21, #7 ; csel x16, x17, x18, ne ; br x16
/// t1: add x22, x22, x21 ; b 3f
/// t2: mov x0, x22 ; bl g ; add x22, x22, x0
/// 3: subs x21, x21, #1 ; b.ne 1b
/// hlt
/// g: add x0, x0, #9 ; ret
const P11: &[u32] = &[
    0xd2800515, 0xd2800016, 0x100000d1, 0x100000f2, 0x91000ed6, 0xf2400abf, 0x9a921230, 0xd61f0200,
    0x8b1502d6, 0x14000004, 0xaa1603e0, 0x94000005, 0x8b0002d6, 0xf10006b5, 0x54fffec1, 0xd4400000,
    0x91002400, 0xd65f03c0,
];

/// mov x21, #30 ; mov x22, #0
/// 1: add x22, x22, x21 ; tbz x21, #2, 2f ; mov x0, x22 ; bl h ; add x22, x22, x0
/// 2: subs x21, x21, #1 ; b.ne 1b
/// hlt
/// h: add x0, x0, #9 ; ret
const P12: &[u32] = &[
    0xd28003d5, 0xd2800016, 0x8b1502d6, 0x36100095, 0xaa1603e0, 0x94000005, 0x8b0002d6, 0xf10006b5,
    0x54ffff41, 0xd4400000, 0x91002400, 0xd65f03c0,
];

/// mov x21, #12 ; ldr q4, [x0, #32]
/// 1: ldr q5, [x0, x21, lsl #4] ; add v4.4s, v4.4s, v5.4s ; umov w1, v4.s[0] ; bl f
///    add x9, x9, x1 ; str q4, [x0, x21, lsl #4] ; subs x21, x21, #1 ; b.ne 1b
/// hlt
/// f: add x1, x1, #7 ; add v4.4s, v4.4s, v4.4s ; ret
///
/// The callee changes a vector register the loop keeps resident.
const P13: &[u32] = &[
    0xd2800195, 0x3dc00804, 0x3cf57805, 0x4ea58484, 0x0e043c81, 0x94000006, 0x8b010129, 0x3cb57804,
    0xf10006b5, 0x54ffff21, 0xd4400000, 0x91001c21, 0x4ea48484, 0xd65f03c0,
];

/// How a test plan refines the block that ends at an instruction index (see `LeaveKind`).
#[derive(Clone, Copy)]
enum Refine {
    /// A real call that resumes the region.
    Call,
    /// An inlined call.
    Inline,
    /// A guarded indirect branch predicted to go to this instruction index.
    Guard(usize),
}

/// One program with the trace to promote: instruction indices of the block starts, in layout
/// order; the first is the head.
struct Case<'a> {
    name: &'static str,
    words: &'static [u32],
    trace: &'a [usize],
    /// Refinements of the calls and indirect branches, by instruction index; the others
    /// end the region.
    refine: &'a [(usize, Refine)],
}

const CASES: &[Case<'static>] = &[
    Case {
        name: "p1 counted loop",
        words: P1,
        refine: &[],
        trace: &[3],
    },
    Case {
        name: "p2 fall-through trace",
        words: P2,
        refine: &[],
        trace: &[3, 4, 6],
    },
    Case {
        name: "p2 taken trace",
        words: P2,
        refine: &[],
        trace: &[3, 4, 9],
    },
    Case {
        name: "p3 through b",
        words: P3,
        refine: &[],
        trace: &[4, 5, 8, 16],
    },
    Case {
        name: "p3 taken arm",
        words: P3,
        refine: &[],
        trace: &[4, 5, 12],
    },
    Case {
        name: "p4 sp and carried flags",
        words: P4,
        refine: &[],
        trace: &[5],
    },
    Case {
        name: "p5 mid-trace back edge",
        words: P5,
        refine: &[],
        trace: &[3, 5, 8],
    },
    Case {
        name: "p2 both arms",
        words: P2,
        refine: &[],
        trace: &[3, 4, 6, 9],
    },
    Case {
        name: "p3 whole loop",
        words: P3,
        refine: &[],
        trace: &[4, 5, 8, 12, 16],
    },
    Case {
        name: "p3 whole loop, cold arm first",
        words: P3,
        refine: &[],
        trace: &[4, 5, 12, 16, 8],
    },
    Case {
        name: "p6 diamonds",
        words: P6,
        refine: &[],
        trace: &[3, 5, 7, 8, 10, 11],
    },
    Case {
        name: "p8 scalar fp, div and fcmp",
        words: P8,
        refine: &[],
        trace: &[4],
    },
    Case {
        name: "p9 neon, carry read, join",
        words: P9,
        refine: &[],
        trace: &[2, 11, 13],
    },
    Case {
        name: "p9 cold arm as a side exit",
        words: P9,
        refine: &[],
        trace: &[2, 13],
    },
    Case {
        name: "p10 real call resumes the region",
        words: P10,
        refine: &[(5, Refine::Call)],
        trace: &[3, 6],
    },
    Case {
        name: "p14 flags through a real call",
        words: P14,
        refine: &[(4, Refine::Call)],
        trace: &[2, 5],
    },
    Case {
        name: "p10 inlined leaf with a guarded ret",
        words: P10,
        refine: &[(5, Refine::Inline), (14, Refine::Guard(6))],
        trace: &[3, 11, 13, 14, 6],
    },
    Case {
        name: "p13 neon loop with a real call",
        words: P13,
        refine: &[(5, Refine::Call)],
        trace: &[2, 6],
    },
    Case {
        name: "p13 neon loop with an inlined call",
        words: P13,
        refine: &[(5, Refine::Inline), (13, Refine::Guard(6))],
        trace: &[2, 11, 6],
    },
    Case {
        name: "p11 guarded br, miss leaves",
        words: P11,
        refine: &[(7, Refine::Guard(8))],
        trace: &[4, 8, 13],
    },
    Case {
        name: "p11 guarded br to a call",
        words: P11,
        refine: &[(7, Refine::Guard(10)), (11, Refine::Call)],
        trace: &[4, 10, 12, 13],
    },
    Case {
        name: "p11 guard, inlined callee and return",
        words: P11,
        refine: &[
            (7, Refine::Guard(10)),
            (11, Refine::Inline),
            (17, Refine::Guard(12)),
        ],
        trace: &[4, 10, 16, 12, 13],
    },
    Case {
        name: "p12 call on a cold arm leaves",
        words: P12,
        refine: &[],
        trace: &[2, 7, 4],
    },
    Case {
        name: "p12 inlined callee whose ret leaves",
        words: P12,
        refine: &[(5, Refine::Inline)],
        trace: &[2, 7, 4, 10],
    },
    Case {
        name: "p12 call on a cold arm resumes",
        words: P12,
        refine: &[(5, Refine::Call)],
        trace: &[2, 7, 4, 6],
    },
    Case {
        name: "p7 flags through a join",
        words: P7,
        refine: &[],
        trace: &[3, 4, 6, 8, 11],
    },
];

/// Every block start of the two control-flow programs, head first, for layout permutations.
const P6_BLOCKS: &[usize] = &[3, 5, 7, 8, 10, 11];
const P7_BLOCKS: &[usize] = &[3, 4, 6, 8, 11];

fn code_pc(base: u64, index: usize) -> u64 {
    base + common::CODE_OFF as u64 + 4 * index as u64
}

/// Build the plan for `case` loaded at `base`, with every register `Static`.
fn plan_for(case: &Case, base: u64) -> RegionPlan {
    let persona = Persona::baseline();
    let starts: Vec<u64> = case.trace.iter().map(|&i| code_pc(base, i)).collect();
    let mut blocks = Vec::new();
    let mut leaves = Vec::new();
    for (n, &first) in case.trace.iter().enumerate() {
        let mut insts: Vec<Inst> = Vec::new();
        let mut index = first;
        loop {
            let inst = decode(case.words[index], code_pc(base, index), &persona);
            insts.push(inst);
            index += 1;
            if is_terminator(&inst.op) || case.trace.contains(&index) {
                break;
            }
        }
        let next_pc = code_pc(base, index);
        let edge = |pc: u64| {
            if let Some(block) = starts.iter().position(|&start| start == pc) {
                Edge::Block(block as u16)
            } else {
                Edge::Exit {
                    target: pc,
                    dirty: u32::MAX,
                }
            }
        };
        let end = match insts[insts.len() - 1].op {
            Op::Branch { target } => BlockEnd::Jump(edge(target)),
            Op::CondBranch { target, .. }
            | Op::CompareBranch { target, .. }
            | Op::TestBranch { target, .. } => BlockEnd::Cond {
                taken: edge(target),
                fallthrough: edge(next_pc),
            },
            op if is_terminator(&op) => {
                let refine = case
                    .refine
                    .iter()
                    .find(|(at, _)| *at == index - 1)
                    .map(|&(_, refine)| refine);
                match (refine, op) {
                    (Some(Refine::Call), _) => leaves.push((
                        n as u16,
                        LeaveKind::Call {
                            next: edge(next_pc),
                        },
                    )),
                    (Some(Refine::Inline), Op::BranchLink { target }) => {
                        let callee = starts.iter().position(|&start| start == target);
                        leaves.push((
                            n as u16,
                            LeaveKind::Inline {
                                callee: callee.expect("inlined callee is a block") as u16,
                            },
                        ));
                    }
                    (Some(Refine::Guard(to)), _) => leaves.push((
                        n as u16,
                        LeaveKind::Guard {
                            next: edge(code_pc(base, to)),
                        },
                    )),
                    _ => {}
                }
                BlockEnd::Leave { dirty: u32::MAX }
            }
            _ => BlockEnd::Fall(edge(next_pc)),
        };
        blocks.push(RegionBlock {
            pc: starts[n],
            insts,
            weight: 1,
            end,
            entry_flags: LabelFlags::Parked,
        });
    }
    let mut plan = RegionPlan::new(starts[0], RegionShape::LoopCfg, blocks);
    plan.live_in = u32::MAX;
    plan.leaves = leaves;
    plan
}

/// A small deterministic generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A random valid assignment: some guest registers take distinct hosts, the occupants of taken
/// static homes are released, and a few more static homes are released for no reason at all.
fn random_regs(rng: &mut Rng, jit: &T1) -> [RegLoc; 32] {
    let homes = jit.static_homes();
    let mut regs = [RegLoc::Static; 32];
    let mut hosts: Vec<HostReg> = REGION_HOSTS.to_vec();
    let count = rng.below(hosts.len() as u64 + 1);
    for _ in 0..count {
        let guest = rng.below(32) as usize;
        if regs[guest] != RegLoc::Static {
            continue;
        }
        let host = hosts.swap_remove(rng.below(hosts.len() as u64) as usize);
        regs[guest] = RegLoc::Host(host);
    }
    for guest in 0..32u8 {
        let Some(home) = homes.home(guest) else {
            continue;
        };
        let taken = (0..32).any(|other| {
            other != guest as usize
                && matches!(regs[other], RegLoc::Host(h) if h.num() == home.num())
        });
        if regs[guest as usize] == RegLoc::Static && (taken || rng.below(4) == 0) {
            regs[guest as usize] = RegLoc::Memory;
        }
    }
    regs
}

thread_local! {
    /// The FPCR every run of the current test starts with.
    static FPCR: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Whether the translator mirrors V writes into Z (which turns the vector cache off).
    static Z_ALIAS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn setup(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.fpcr = FPCR.with(|fpcr| fpcr.get());
    state.x[0] = base + common::DATA_OFF as u64;
    state.sp = base + common::MEM_SIZE as u64 - 0x100;
    for reg in 1..31 {
        state.x[reg] = 0x0101_0101_0101_0101u64.wrapping_mul(reg as u64);
    }
    state
}

fn run_t0(mem: &mut common::GuestMem) -> CpuState {
    let mut state = setup(mem.base());
    state.pc = mem.addr(common::CODE_OFF);
    for _ in 0..200_000 {
        match step(&mut state, mem) {
            Ok(()) => {}
            Err(Trap::Halt) => return state,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
    }
    panic!("T0 did not halt");
}

/// Run on T1, promoting the loop when the dispatcher first reaches its head. With `replace`
/// the T1 block for the head is compiled (and linked) first, so the region has to unlink it.
fn run_t1(
    case: &Case,
    mem: &mut common::GuestMem,
    regs: Option<[RegLoc; 32]>,
    seed: Option<&mut Rng>,
    replace: bool,
) -> (CpuState, rox_t1::T1Stats) {
    let persona = Persona::baseline();
    let mut state = setup(mem.base());
    state.pc = mem.addr(common::CODE_OFF);
    let mut cache = common::new_cache();
    let mut jit = T1::new(T1Config {
        neon_z_alias: Z_ALIAS.with(|alias| alias.get()),
        ..T1Config::default()
    });
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut plan = plan_for(case, mem.base());
    plan.regs = match (regs, seed) {
        (Some(regs), _) => regs,
        (None, Some(rng)) => random_regs(rng, &jit),
        (None, None) => [RegLoc::Static; 32],
    };
    verify_plan(&plan, &jit.static_homes())
        .unwrap_or_else(|error| panic!("{}: plan rejected: {error}", case.name));
    let mut promoted = false;
    for _ in 0..20_000 {
        let pc = state.pc;
        if pc == plan.entry_pc && !promoted {
            promoted = true;
            if replace {
                let block = jit
                    .compile(&mut cache, &state, mem, pc, persona)
                    .expect("head block");
                blocks.insert(pc, block);
            }
            // A real call pairs with a callee that is already translated.
            for block in &plan.blocks {
                if let Op::BranchLink { target } = block.insts[block.insts.len() - 1].op
                    && !blocks.contains_key(&target)
                {
                    let callee = jit
                        .compile(&mut cache, &state, mem, target, persona)
                        .expect("callee block");
                    blocks.insert(target, callee);
                }
            }
            let region = match jit.compile_region(&mut cache, mem, &plan, persona) {
                Ok(region) => region,
                Err(error) => panic!("{}: region refused: {error} ({:?})", case.name, plan.regs),
            };
            for pc in &region.unlinked {
                blocks.remove(pc);
            }
            assert_eq!(region.ranges, plan.guest_ranges());
            assert_eq!(jit.region_ranges(pc), Some(&region.ranges[..]));
            blocks.insert(pc, region.block);
        }
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, mem, pc, persona)
                    .unwrap_or_else(|error| panic!("T1 refused {pc:#x}: {error}"));
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block_with_mem(&block, &mut state, mem)
            .expect("block runs");
        match exit {
            BlockExit::NextPc(_) => {}
            BlockExit::Stop { .. } => {
                assert!(promoted, "{}: the loop head was never reached", case.name);
                return (state, jit.stats());
            }
            other => panic!("unexpected exit {other:?}"),
        }
    }
    panic!("{}: T1 did not halt", case.name);
}

fn data_image() -> Vec<u8> {
    (0..0x400usize)
        .map(|i| (i as u8).wrapping_mul(37) ^ 0x5a)
        .collect()
}

/// Run `case` on both tiers and compare everything architectural.
fn check(
    case: &Case,
    regs: Option<[RegLoc; 32]>,
    seed: Option<&mut Rng>,
    replace: bool,
) -> rox_t1::T1Stats {
    let mut mem = common::GuestMem::new();
    mem.install_words(common::CODE_OFF, case.words);
    mem.install_bytes(common::DATA_OFF, &data_image());
    let initial = mem.snapshot();
    let t0 = run_t0(&mut mem);
    let mem0 = mem.snapshot();
    mem.restore(&initial);
    let label = format!("{} regs={:?}", case.name, regs);
    let (t1, stats) = run_t1(case, &mut mem, regs, seed, replace);
    assert_eq!(stats.regions, 1, "{label}: one region published");
    for reg in 0..31 {
        assert_eq!(
            t0.x[reg], t1.x[reg],
            "{label}: x{reg} differs (T0 {:#x}, T1 {:#x})",
            t0.x[reg], t1.x[reg]
        );
    }
    assert_eq!(t0.sp, t1.sp, "{label}: sp");
    assert_eq!(t0.pc, t1.pc, "{label}: pc");
    assert_eq!(t0.nzcv, t1.nzcv, "{label}: nzcv");
    assert_eq!(t0.v, t1.v, "{label}: vector registers");
    assert_eq!(t0.fpsr, t1.fpsr, "{label}: fpsr");
    assert_eq!(mem0, mem.snapshot(), "{label}: guest memory");
    stats
}

#[test]
fn static_assignment_matches_t0() {
    for case in CASES {
        let stats = check(case, None, None, false);
        check(case, None, None, true);
        if case.name.starts_with("p8")
            || case.name.starts_with("p9")
            || case.name.starts_with("p13")
        {
            assert!(
                stats.neon_loop_resident >= 1,
                "{}: the region keeps its vector registers resident",
                case.name
            );
        }
    }
}

#[test]
fn z_alias_configuration_matches_t0() {
    // With the Z alias on there is no vector cache, so the NEON regions take the other path.
    Z_ALIAS.with(|alias| alias.set(true));
    let mut rng = Rng(0x5eed_5eed_5eed_5eed);
    for round in 0..20 {
        for case in CASES {
            check(case, None, Some(&mut rng), round % 2 == 0);
        }
    }
    Z_ALIAS.with(|alias| alias.set(false));
}

#[test]
fn explicit_assignments_match_t0() {
    // Region homes for the loop-carried registers of each program: free r10, borrowed and
    // evicted static homes, a moved static home, SP in a region home and SP in memory.
    let mut all_memory = [RegLoc::Static; 32];
    for guest in [0usize, 1, 2, 3, 4, 19, 20, 31] {
        all_memory[guest] = RegLoc::Memory;
    }
    let mut moved = [RegLoc::Static; 32];
    moved[0] = RegLoc::Host(HostReg::R10);
    moved[5] = RegLoc::Host(HostReg::RBX);
    moved[6] = RegLoc::Host(HostReg::R12);
    moved[1] = RegLoc::Host(HostReg::R13);
    moved[2] = RegLoc::Host(HostReg::R14);
    moved[3] = RegLoc::Memory;
    moved[31] = RegLoc::Host(HostReg::R15);
    moved[4] = RegLoc::Memory;
    moved[9] = RegLoc::Host(HostReg::RBP);
    moved[19] = RegLoc::Host(HostReg::R9);
    moved[20] = RegLoc::Host(HostReg::R8);
    let mut hot = [RegLoc::Static; 32];
    for (guest, host) in [
        (8usize, HostReg::R10),
        (9, HostReg::R8),
        (10, HostReg::R9),
        (11, HostReg::R14),
        (12, HostReg::R15),
        (13, HostReg::R13),
        (21, HostReg::R12),
    ] {
        hot[guest] = RegLoc::Host(host);
    }
    for guest in [19usize, 20, 3, 4, 2, 1] {
        hot[guest] = RegLoc::Memory;
    }
    for case in CASES {
        for regs in [all_memory, moved, hot] {
            check(case, Some(regs), None, false);
            check(case, Some(regs), None, true);
        }
    }
}

#[test]
fn random_assignments_match_t0() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for round in 0..60 {
        for case in CASES {
            check(case, None, Some(&mut rng), round % 2 == 0);
        }
    }
}

#[test]
fn every_layout_of_a_loop_cfg_matches_t0() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for (name, words, blocks) in [
        ("p6", P6, P6_BLOCKS),
        ("p7", P7, P7_BLOCKS),
        ("p9", P9, &[2, 11, 13][..]),
    ] {
        for round in 0..150 {
            // A random layout with the head first.
            let mut trace = blocks.to_vec();
            for i in (2..trace.len()).rev() {
                let j = 1 + rng.below(i as u64) as usize;
                trace.swap(i, j);
            }
            let case = Case {
                name,
                words,
                trace: &trace,
                refine: &[],
            };
            if round % 3 == 0 {
                check(&case, None, None, round % 2 == 0);
            } else {
                check(&case, None, Some(&mut rng), round % 2 == 0);
            }
        }
    }
}

#[test]
fn fp_slow_paths_keep_the_region_map() {
    // A non-default rounding mode sends every FP template to its helper call or its
    // environment bail-out, both of which have to preserve (or hand back) the region map.
    let mut rng = Rng(0x0dd0_feed_face_cafe);
    for fpcr in [0x0040_0000u32, 0x00c0_0000, 0x0100_0000] {
        FPCR.with(|cell| cell.set(fpcr));
        for round in 0..40 {
            for case in CASES
                .iter()
                .filter(|case| case.name.starts_with("p8") || case.name.starts_with("p9"))
            {
                check(case, None, Some(&mut rng), round % 2 == 0);
            }
        }
    }
    FPCR.with(|cell| cell.set(0));
}

#[test]
fn dropping_a_paired_callee_drops_the_region() {
    let case = CASES
        .iter()
        .find(|case| case.name == "p10 real call resumes the region")
        .expect("case");
    let mut mem = common::GuestMem::new();
    mem.install_words(common::CODE_OFF, case.words);
    let persona = Persona::baseline();
    let mut cache = common::new_cache();
    let mut jit = T1::new(T1Config::default());
    let plan = plan_for(case, mem.base());
    let callee = code_pc(mem.base(), 11);
    let state = setup(mem.base());
    jit.compile(&mut cache, &state, &mem, callee, persona)
        .expect("callee");
    jit.compile_region(&mut cache, &mem, &plan, persona)
        .expect("region");
    assert_eq!(jit.region_pcs().count(), 1);
    // The region's call embeds the callee's entry address, so it goes with the callee.
    let report = jit
        .invalidate_blocks(&cache, &[callee])
        .expect("invalidate");
    assert!(report.guest_pcs.contains(&plan.entry_pc));
    assert_eq!(jit.region_pcs().count(), 0);
    // Without the callee translated the call cannot be paired, and the region is refused.
    let error = jit
        .compile_region(&mut cache, &mem, &plan, persona)
        .expect_err("callee missing");
    assert!(matches!(error, RegionError::Unsupported { .. }), "{error}");
}

#[test]
fn unsupported_shapes_are_refused_without_side_effects() {
    let case = &CASES[1];
    let mut mem = common::GuestMem::new();
    mem.install_words(common::CODE_OFF, case.words);
    let persona = Persona::baseline();
    let mut cache = common::new_cache();
    let mut jit = T1::new(T1Config::default());
    let plan = plan_for(case, mem.base());
    // The guest code changes after planning: the region is refused and nothing is published.
    let pc = plan.blocks[1].pc;
    mem.write(pc, &0xd503201fu32.to_le_bytes()).expect("write");
    let used = cache.used();
    let error = jit
        .compile_region(&mut cache, &mem, &plan, persona)
        .expect_err("stale plan");
    assert!(matches!(error, RegionError::Unsupported { .. }), "{error}");
    assert_eq!(cache.used(), used);
    assert_eq!(jit.region_pcs().count(), 0);
}

#[test]
fn a_write_into_any_range_drops_the_region() {
    let case = &CASES[3];
    let mut mem = common::GuestMem::new();
    mem.install_words(common::CODE_OFF, case.words);
    let persona = Persona::baseline();
    let mut cache = common::new_cache();
    let mut jit = T1::new(T1Config::default());
    let plan = plan_for(case, mem.base());
    let ranges = plan.guest_ranges();
    assert!(ranges.len() > 1, "the trace is not contiguous");
    for &(start, _) in &ranges {
        let region = jit
            .compile_region(&mut cache, &mem, &plan, persona)
            .expect("region");
        assert_eq!(region.ranges, ranges);
        let report = jit
            .invalidate_range(&cache, start, start + 4)
            .expect("invalidate");
        assert!(report.guest_pcs.contains(&plan.entry_pc));
        assert_eq!(jit.region_pcs().count(), 0);
    }
    // A write next to the region leaves it alone.
    jit.compile_region(&mut cache, &mem, &plan, persona)
        .expect("region");
    let gap = ranges[0].1;
    assert!(gap < ranges[1].0);
    jit.invalidate_range(&cache, gap, gap + 4)
        .expect("invalidate");
    assert_eq!(jit.region_pcs().count(), 1);
}
