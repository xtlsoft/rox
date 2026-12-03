use ::alloc::vec;
use ::alloc::vec::Vec;

use rox_a64::{Persona, decode};
use rox_asm::Reg as HostReg;
use rox_t1::RegisterMap;
use rox_t1::region::{
    BlockEnd, Edge, LabelFlags, RegLoc, RegionPlan, RegionShape, StaticHomes, guest_effects,
    verify_plan,
};

use super::*;

fn homes() -> StaticHomes {
    StaticHomes::from_map(&RegisterMap::t1_default())
}

fn block(pc: u64, words: &[u32], count: u64) -> GuestBlock {
    GuestBlock {
        pc,
        insts: words
            .iter()
            .enumerate()
            .map(|(i, &w)| decode(w, pc + 4 * i as u64, &Persona::MAX))
            .collect(),
        count,
    }
}

// Encoders (64-bit forms).
fn add(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8b00_0000 | rm << 16 | rn << 5 | rd
}
fn subs_imm(rd: u32, rn: u32, imm: u32) -> u32 {
    0xf100_0000 | imm << 10 | rn << 5 | rd
}
fn adds_imm(rd: u32, rn: u32, imm: u32) -> u32 {
    0xb100_0000 | imm << 10 | rn << 5 | rd
}
fn add_imm(rd: u32, rn: u32, imm: u32) -> u32 {
    0x9100_0000 | imm << 10 | rn << 5 | rd
}
fn ldr(rt: u32, rn: u32, off8: u32) -> u32 {
    0xf940_0000 | off8 << 10 | rn << 5 | rt
}
fn str_(rt: u32, rn: u32, off8: u32) -> u32 {
    0xf900_0000 | off8 << 10 | rn << 5 | rt
}
fn movz(rd: u32, imm: u32) -> u32 {
    0xd280_0000 | imm << 5 | rd
}
fn csel_ne(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9a80_0000 | rm << 16 | NE << 12 | rn << 5 | rd
}
fn rel19(from: u64, to: u64) -> u32 {
    ((to.wrapping_sub(from) as i64 >> 2) as u32) & 0x7ffff
}
fn b_cond(from: u64, to: u64, cond: u32) -> u32 {
    0x5400_0000 | rel19(from, to) << 5 | cond
}
fn cbnz(from: u64, to: u64, rt: u32) -> u32 {
    0xb500_0000 | rel19(from, to) << 5 | rt
}
fn cbz(from: u64, to: u64, rt: u32) -> u32 {
    0xb400_0000 | rel19(from, to) << 5 | rt
}
fn b(from: u64, to: u64) -> u32 {
    0x1400_0000 | ((to.wrapping_sub(from) as i64 >> 2) as u32 & 0x03ff_ffff)
}

const NE: u32 = 1;

fn plan(head: u64, blocks: &[GuestBlock], opts: &PlanOptions) -> Option<RegionPlan> {
    let p = plan_region(head, blocks, &homes(), opts)?;
    assert_eq!(verify_plan(&p, &homes()), Ok(()));
    Some(p)
}

#[test]
fn counted_self_loop() {
    // add x5,x5,x6 ; subs x7,x7,#1 ; b.ne head
    let pc = 0x1000;
    let blocks = [block(
        pc,
        &[add(5, 5, 6), subs_imm(7, 7, 1), b_cond(pc + 8, pc, NE)],
        1000,
    )];
    let p = plan(pc, &blocks, &PlanOptions::default()).unwrap();
    assert_eq!(p.shape, RegionShape::LoopTrace);
    assert_eq!(p.blocks.len(), 1);
    assert_eq!(p.blocks[0].entry_flags, LabelFlags::Dead);
    // x5 and x7 are loop-carried and hot; x6 is only read once per iteration.
    assert!(has_region_home(&p, 5));
    assert!(has_region_home(&p, 7));
    assert_eq!(p.regs[6], RegLoc::Static);
    assert_eq!(p.live_in, 1 << 5 | 1 << 7);
    // Free host first (static homes are all taken except r10, so x5 evicts the coldest
    // unreferenced static occupant instead of r10).
    let RegLoc::Host(h5) = p.regs[5] else {
        panic!()
    };
    assert_ne!(h5.num(), HostReg::R10.num());
    // Exit stores exactly the dirty homes.
    let exits = p.side_exits();
    assert_eq!(exits.len(), 1);
    assert_eq!(exits[0].3, 1 << 5 | 1 << 7);
    // The occupants evicted were unreferenced.
    let released = p.released(&homes());
    assert_eq!(released.count_ones(), 2);
    assert_eq!(released & (1 << 5 | 1 << 7 | 1 << 6), 0);
}

#[test]
fn static_homes_are_kept() {
    // x0 (static) and x5 hot: x0 stays Static, x5 borrows an unreferenced occupant.
    let pc = 0x2000;
    let blocks = [block(
        pc,
        &[
            add(0, 0, 5),
            add(5, 5, 5),
            subs_imm(1, 1, 1),
            b_cond(pc + 12, pc, NE),
        ],
        500,
    )];
    let p = plan(pc, &blocks, &PlanOptions::default()).unwrap();
    assert_eq!(p.regs[0], RegLoc::Static);
    assert_eq!(p.regs[1], RegLoc::Static);
    assert!(has_region_home(&p, 5));
}

#[test]
fn loop_trace_with_side_exit_not_taken_hot() {
    // head: ldr x9,[x10] ; cbz x9, exit(0x3100) ; <fall> add x11,x11,x9 ; add x10,x10,#8 ;
    // b head   (same block run: head ends at cbz, tail block follows)
    let head = 0x3000;
    let blocks = [
        block(head, &[ldr(9, 10, 0), cbz(head + 4, 0x3100, 9)], 100),
        block(
            head + 8,
            &[add(11, 11, 9), add_imm(10, 10, 8), b(head + 16, head)],
            99,
        ),
    ];
    let p = plan(head, &blocks, &PlanOptions::default()).unwrap();
    assert_eq!(p.shape, RegionShape::LoopTrace);
    assert_eq!(p.blocks.len(), 2);
    assert_eq!(p.blocks[1].entry_flags, LabelFlags::Inherit);
    // At the cbz side exit x9 is not yet... it was written by the ldr in the same block, so
    // x9 is dirty if homed; x11 and x10 only dirty after the first iteration.
    let (_, dir, target, dirty) = p.side_exits()[0];
    assert_eq!(target, 0x3100);
    assert_eq!(dir, rox_t1::region::ExitDir::Taken);
    let homed = p.region_homed(&homes());
    // Tight: the exit is reached after a full iteration, so everything written is dirty.
    assert_eq!(dirty, (1 << 9 | 1 << 10 | 1 << 11) & homed);
}

#[test]
fn hot_taken_direction_is_cfg_shaped() {
    // head: cbnz x1, body ; (fall) exit...   body is the hot taken target.
    let head = 0x4000;
    let body = 0x4100;
    let blocks = [
        block(head, &[cbnz(head, body, 1)], 100),
        block(body, &[subs_imm(1, 1, 1), b(body + 4, head)], 100),
    ];
    let p = plan(head, &blocks, &PlanOptions::default()).unwrap();
    assert_eq!(p.shape, RegionShape::LoopCfg);
    let BlockEnd::Cond { taken, fallthrough } = p.blocks[0].end else {
        panic!()
    };
    assert_eq!(taken, Edge::Block(1));
    assert!(matches!(fallthrough, Edge::Exit { target, .. } if target == head + 4));
}

#[test]
fn flags_live_across_back_edge_are_parked() {
    // head: csel x1,x1,x2 ; subs x3,x3,#1 ; b.ne head.  csel reads the flags from the previous
    // iteration, so flags are live at the head.
    let pc = 0x5000;
    let blocks = [block(
        pc,
        &[csel_ne(1, 1, 2), subs_imm(3, 3, 1), b_cond(pc + 8, pc, NE)],
        100,
    )];
    let p = plan(pc, &blocks, &PlanOptions::default()).unwrap();
    assert_eq!(p.blocks[0].entry_flags, LabelFlags::Parked);
}

#[test]
fn cold_loop_and_missing_head_rejected() {
    let pc = 0x1000;
    let blocks = [block(pc, &[subs_imm(7, 7, 1), b_cond(pc + 4, pc, NE)], 3)];
    let opts = PlanOptions {
        min_head_count: 10,
        ..PlanOptions::default()
    };
    assert!(plan_region(pc, &blocks, &homes(), &opts).is_none());
    assert!(plan_region(0x9999, &blocks, &homes(), &PlanOptions::default()).is_none());
    let opts = PlanOptions {
        entry_count: Some(2),
        ..PlanOptions::default()
    };
    // trip count 1.5 < 8
    assert!(plan_region(pc, &blocks, &homes(), &opts).is_none());
}

#[test]
fn unsupported_op_refuses() {
    // BL in the loop path.
    let pc = 0x1000;
    let bl = 0x9400_0000 | 0x10; // bl +0x40
    let blocks = [block(pc, &[bl], 10), block(pc + 4, &[b(pc + 4, pc)], 10)];
    assert!(plan_region(pc, &blocks, &homes(), &PlanOptions::default()).is_none());
}

#[test]
fn diamond_needs_cfg() {
    // head: cbz x1, else ; then: add x2,x2,#1 ; b join ; else: add x3,x3,#1 ; join: subs x4.. b.ne head
    let head = 0x6000;
    let then = 0x6004;
    let els = 0x6020;
    let join = 0x6030;
    let blocks = [
        block(head, &[cbz(head, els, 1)], 100),
        block(then, &[add_imm(2, 2, 1), b(then + 4, join)], 55),
        block(els, &[add_imm(3, 3, 1), b(els + 4, join)], 45),
        block(join, &[subs_imm(4, 4, 1), b_cond(join + 4, head, NE)], 100),
    ];
    let t = plan(head, &blocks, &PlanOptions::default()).unwrap();
    // R1 follows one arm.
    assert_eq!(t.blocks.len(), 3);
    let opts = PlanOptions {
        enable_cfg: true,
        ..PlanOptions::default()
    };
    let c = plan(head, &blocks, &opts).unwrap();
    assert_eq!(c.shape, RegionShape::LoopCfg);
    assert_eq!(c.blocks.len(), 4);
    // The join has two predecessors and no live flags: Dead, never Inherit.
    let ji = c.blocks.iter().position(|b| b.pc == join).unwrap();
    assert_eq!(c.blocks[ji].entry_flags, LabelFlags::Dead);
    // A cold arm (weight < 1/8) stays out.
    let mut cold = blocks.clone();
    cold[2].count = 5;
    cold[1].count = 95;
    let c = plan(head, &cold, &opts).unwrap();
    assert_eq!(c.blocks.len(), 3);
}

#[test]
fn eviction_prefers_hot_over_cold_static() {
    // Reference every static register once (cold) and x5..x9 heavily: the hot ones evict.
    let pc = 0x7000;
    let mut words = vec![];
    for r in [0, 1, 2, 3, 4, 19, 20] {
        words.push(add(r, r, r));
    }
    for r in 5..10 {
        words.push(add(r, r, r));
        words.push(add(r, r, r));
        words.push(add(r, r, r));
    }
    let n = words.len() as u64;
    words.push(subs_imm(10, 10, 1));
    words.push(b_cond(pc + 4 * (n + 1), pc, NE));
    let blocks = [block(pc, &words, 1000)];
    let p = plan(pc, &blocks, &PlanOptions::default()).unwrap();
    let homed = p.region_homed(&homes()).count_ones();
    assert!(homed >= 5, "{homed}");
}

// ---------------------------------------------------------------------------------------
// Property test: random small CFGs against an instruction-level brute-force reference.
// ---------------------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn random_cfg(rng: &mut Rng) -> Vec<GuestBlock> {
    let n = 1 + rng.below(6) as usize;
    let pc_of = |i: usize| 0x1000 + 0x100 * i as u64;
    let mut blocks = vec![];
    for i in 0..n {
        let pc = pc_of(i);
        let mut words = vec![];
        for _ in 0..rng.below(4) {
            let (a, b2, c) = (
                rng.below(12) as u32,
                rng.below(12) as u32,
                rng.below(12) as u32,
            );
            words.push(match rng.below(8) {
                0 => add(a, b2, c),
                1 => subs_imm(a, b2, 1),
                2 => adds_imm(a, b2, 3),
                3 => ldr(a, b2, 1),
                4 => str_(a, b2, 2),
                5 => movz(a, 7),
                6 => csel_ne(a, b2, c),
                _ => add_imm(a, b2, 1),
            });
        }
        let at = pc + 4 * words.len() as u64;
        let target = if rng.below(5) == 0 {
            0x9000 + 0x10 * rng.below(4) // outside the graph
        } else {
            pc_of(rng.below(n as u64) as usize)
        };
        match rng.below(5) {
            0 => words.push(b(at, target)),
            1 => words.push(cbz(at, target, rng.below(12) as u32)),
            2 => words.push(b_cond(at, target, rng.below(14) as u32)),
            3 => words.push(cbnz(at, target, rng.below(12) as u32)),
            _ => {
                if words.is_empty() {
                    words.push(movz(0, 1));
                }
            } // falls through (to the next block or off the graph)
        }
        let count = rng.below(200);
        blocks.push(block(pc, &words, count));
    }
    blocks
}

/// Instruction-level reference. Nodes are `(block, inst)` positions in the plan; returns
/// `(live_in over all regs, per-exit-site may-dirty)`.
fn reference(plan: &RegionPlan) -> (u32, Vec<(usize, u32)>) {
    let succ_nodes = |bi: usize, ii: usize| -> Vec<(usize, usize)> {
        let b = &plan.blocks[bi];
        if ii + 1 < b.insts.len() {
            return vec![(bi, ii + 1)];
        }
        let mut v = vec![];
        let mut add = |e: Edge| {
            if let Edge::Block(t) = e {
                v.push((t as usize, 0));
            }
        };
        match b.end {
            BlockEnd::Fall(e) | BlockEnd::Jump(e) => add(e),
            BlockEnd::Cond { taken, fallthrough } => {
                add(taken);
                add(fallthrough);
            }
            BlockEnd::Leave { .. } => {}
        }
        v
    };
    // Live-in: for each register, search for a path head.. reaching a read with no earlier kill.
    let mut live = 0u32;
    for g in 0..32u32 {
        let mut seen = alloc_set();
        let mut stack = vec![(0usize, 0usize)];
        'search: while let Some((bi, ii)) = stack.pop() {
            if !seen.insert((bi, ii)) {
                continue;
            }
            let (r, w) = guest_effects(&plan.blocks[bi].insts[ii].op);
            if r >> g & 1 != 0 {
                live |= 1 << g;
                break 'search;
            }
            if w >> g & 1 != 0 && r != u32::MAX {
                continue;
            }
            stack.extend(succ_nodes(bi, ii));
        }
    }
    // Dirty: every instruction reachable from the head that is the last of an exiting block
    // sees the union of writes of all instructions that can precede it.
    let mut dirty_at = Vec::new();
    let mut reach = alloc_set();
    let mut stack = vec![(0usize, 0usize)];
    while let Some(n) = stack.pop() {
        if reach.insert(n) {
            stack.extend(succ_nodes(n.0, n.1));
        }
    }
    for bi in 0..plan.blocks.len() {
        let last = plan.blocks[bi].insts.len() - 1;
        if !reach.contains(&(bi, last)) {
            continue;
        }
        // Writes of every node that reaches (bi, last) (inclusive).
        let mut w_all = 0u32;
        for &(pb, pi) in &reach {
            let mut seen = alloc_set();
            let mut st = vec![(pb, pi)];
            let mut hits = false;
            while let Some(n) = st.pop() {
                if !seen.insert(n) {
                    continue;
                }
                if n == (bi, last) {
                    hits = true;
                    break;
                }
                st.extend(succ_nodes(n.0, n.1));
            }
            if hits {
                w_all |= guest_effects(&plan.blocks[pb].insts[pi].op).1;
            }
        }
        dirty_at.push((bi, w_all));
    }
    (live, dirty_at)
}

fn alloc_set() -> ::alloc::collections::BTreeSet<(usize, usize)> {
    ::alloc::collections::BTreeSet::new()
}

#[test]
fn random_cfgs_verify_and_cover_reference() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut planned, mut cfgs) = (0, 0);
    for _ in 0..4000 {
        let blocks = random_cfg(&mut rng);
        for enable_cfg in [false, true] {
            let opts = PlanOptions {
                enable_cfg,
                ..PlanOptions::default()
            };
            let Some(p) = plan_region(0x1000, &blocks, &homes(), &opts) else {
                continue;
            };
            planned += 1;
            cfgs += (p.shape == RegionShape::LoopCfg) as u32;
            assert_eq!(verify_plan(&p, &homes()), Ok(()));
            let homed = p.region_homed(&homes());
            let (live, dirty_at) = reference(&p);
            assert_eq!(live & homed & !p.live_in, 0, "live_in not a superset");
            for (bi, w) in dirty_at {
                let (r, _) = (0, 0);
                let _ = r;
                let mut masks = vec![];
                match p.blocks[bi].end {
                    BlockEnd::Fall(e) | BlockEnd::Jump(e) => masks.push(e),
                    BlockEnd::Cond { taken, fallthrough } => masks.extend([taken, fallthrough]),
                    BlockEnd::Leave { .. } => {}
                }
                for e in masks {
                    if let Edge::Exit { dirty, .. } = e {
                        assert_eq!(w & homed & !dirty, 0, "dirty not a superset");
                        // Tightness: nothing outside what may have been written.
                        assert_eq!(dirty & !w, 0, "dirty over-approximates");
                    }
                }
            }
            // Live-in is tight too: only homed registers that are really live, or that may
            // be dirty somewhere (a home that may be stored has to be valid).
            let written = p
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .fold(0, |m, i| m | guest_effects(&i.op).1);
            assert_eq!(
                p.live_in & !(live | written),
                0,
                "live_in over-approximates"
            );
            walk_sync(&p, &mut rng);
        }
    }
    assert!(planned > 200, "only {planned} plans");
    assert!(cfgs > 20, "only {cfgs} cfg plans");
}

#[test]
fn call_in_a_loop_becomes_a_paired_call_leave() {
    use rox_t1::region::LeaveKind;
    // 0x1000: add x5,x5,x6 ; bl 0x2000      (call, resumes at 0x1008)
    // 0x1008: subs x7,x7,#1 ; b.ne 0x1000
    let bl = 0x9400_0000 | ((0x2000u64 - 0x1004) as u32 >> 2) & 0x03ff_ffff;
    let blocks = [
        block(0x1000, &[add(5, 5, 6), bl], 1000),
        block(
            0x1008,
            &[subs_imm(7, 7, 1), b_cond(0x100c, 0x1000, NE)],
            1000,
        ),
    ];
    let opts = PlanOptions {
        enable_cfg: true,
        callable: &[0x2000],
        ..PlanOptions::default()
    };
    let plan = plan_region(0x1000, &blocks, &homes(), &opts).expect("a plan with a call");
    assert_eq!(plan.leaves.len(), 1);
    assert!(matches!(
        plan.leaves[0],
        (
            0,
            LeaveKind::Call {
                next: Edge::Block(1)
            }
        )
    ));
    assert_eq!(verify_plan(&plan, &homes()), Ok(()));
    // An untranslated callee keeps the call out of regions.
    let none = PlanOptions {
        callable: &[],
        ..opts
    };
    assert!(plan_region(0x1000, &blocks, &homes(), &none).is_none());
}

fn bl(from: u64, to: u64) -> u32 {
    0x9400_0000 | ((to.wrapping_sub(from) as i64 >> 2) as u32 & 0x03ff_ffff)
}

const RET: u32 = 0xd65f_03c0;

/// `0x1000: add x5,x5,x6 ; bl 0x2000` / `0x1008: subs x7,x7,#1 ; b.ne 0x1000`, with the leaf
/// `0x2000: add x0,x0,x5 ; ret`.
fn loop_with_leaf() -> [GuestBlock; 3] {
    [
        block(0x1000, &[add(5, 5, 6), bl(0x1004, 0x2000)], 1000),
        block(
            0x1008,
            &[subs_imm(7, 7, 1), b_cond(0x100c, 0x1000, NE)],
            1000,
        ),
        block(0x2000, &[add(0, 0, 5), RET], 1000),
    ]
}

#[test]
fn small_leaf_is_inlined_with_a_guarded_return() {
    use rox_t1::region::LeaveKind;
    let blocks = loop_with_leaf();
    let opts = PlanOptions {
        enable_cfg: true,
        inline_max_insts: 48,
        ..PlanOptions::default()
    };
    let plan = plan(0x1000, &blocks, &opts).expect("a plan with an inlined call");
    let at = |pc: u64| plan.blocks.iter().position(|b| b.pc == pc).unwrap() as u16;
    assert_eq!(plan.blocks.len(), 3);
    assert_eq!(
        plan.leave_kind(at(0x1000) as usize),
        Some(LeaveKind::Inline { callee: at(0x2000) })
    );
    assert_eq!(
        plan.leave_kind(at(0x2000) as usize),
        Some(LeaveKind::Guard {
            next: Edge::Block(at(0x1008))
        })
    );
    // No real call: the loop's registers get region homes, x30 is tracked like any other.
    assert!(has_region_home(&plan, 5) || homes().home(5).is_some());
    // Inlining off and the callee not translated: no region.
    let off = PlanOptions {
        inline_max_insts: 0,
        ..opts
    };
    assert!(plan_region(0x1000, &blocks, &homes(), &off).is_none());
}

#[test]
fn a_callee_over_the_budget_stays_a_real_call() {
    use rox_t1::region::LeaveKind;
    let blocks = loop_with_leaf();
    let opts = PlanOptions {
        enable_cfg: true,
        inline_max_insts: 1,
        callable: &[0x2000],
        ..PlanOptions::default()
    };
    let plan = plan(0x1000, &blocks, &opts).expect("a plan with a call");
    assert_eq!(plan.blocks.len(), 2);
    assert!(matches!(plan.leaves[..], [(0, LeaveKind::Call { .. })]));
}

#[test]
fn second_call_site_of_an_inlined_callee_is_a_real_call() {
    use rox_t1::region::LeaveKind;
    // Two calls of the same leaf in one loop: the region holds the leaf once, so its return
    // predicts the hotter site and the other site calls the translated block.
    let blocks = [
        block(0x1000, &[add(5, 5, 6), bl(0x1004, 0x2000)], 1000),
        block(0x1008, &[add(6, 6, 0), bl(0x100c, 0x2000)], 900),
        block(
            0x1010,
            &[subs_imm(7, 7, 1), b_cond(0x1014, 0x1000, NE)],
            1000,
        ),
        block(0x2000, &[add(0, 0, 5), RET], 1900),
    ];
    let opts = PlanOptions {
        enable_cfg: true,
        inline_max_insts: 48,
        callable: &[0x2000],
        ..PlanOptions::default()
    };
    let plan = plan(0x1000, &blocks, &opts).expect("a plan");
    let kinds: Vec<_> = plan
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(i, b)| plan.leave_kind(i).map(|k| (b.pc, k)))
        .collect();
    assert!(
        kinds
            .iter()
            .any(|&(pc, k)| pc == 0x1000 && matches!(k, LeaveKind::Inline { .. }))
    );
    assert!(
        kinds
            .iter()
            .any(|&(pc, k)| pc == 0x1008 && matches!(k, LeaveKind::Call { .. }))
    );
    assert!(kinds.iter().any(|&(pc, k)| pc == 0x2000
        && matches!(k, LeaveKind::Guard { next: Edge::Block(i) } if plan.blocks[i as usize].pc == 0x1008)));
}

#[test]
fn plt_thunk_and_its_target_are_inlined_through_a_predicted_branch() {
    use rox_t1::region::LeaveKind;
    // bl thunk ; thunk: add x16,x16,#8 ; br x17 (predicted 0x3000) ; 0x3000: add x0,x0,x5 ; ret
    let br17 = 0xd61f_0220;
    let blocks = [
        block(0x1000, &[add(5, 5, 6), bl(0x1004, 0x2000)], 1000),
        block(
            0x1008,
            &[subs_imm(7, 7, 1), b_cond(0x100c, 0x1000, NE)],
            1000,
        ),
        block(0x2000, &[add_imm(16, 16, 8), br17], 1000),
        block(0x3000, &[add(0, 0, 5), RET], 1000),
    ];
    let opts = PlanOptions {
        enable_cfg: true,
        inline_max_insts: 48,
        predicted: &[(0x2000, 0x3000)],
        ..PlanOptions::default()
    };
    let plan = plan(0x1000, &blocks, &opts).expect("a plan through the thunk");
    let at = |pc: u64| plan.blocks.iter().position(|b| b.pc == pc).unwrap();
    assert_eq!(
        plan.leave_kind(at(0x2000)),
        Some(LeaveKind::Guard {
            next: Edge::Block(at(0x3000) as u16)
        })
    );
    assert_eq!(
        plan.leave_kind(at(0x3000)),
        Some(LeaveKind::Guard {
            next: Edge::Block(at(0x1008) as u16)
        })
    );
    // Without the prediction the thunk cannot be followed.
    let blind = PlanOptions {
        predicted: &[],
        ..opts
    };
    assert!(plan_region(0x1000, &blocks, &homes(), &blind).is_none());
}

/// Random walks through a plan against [`rox_t1::region::sync_facts`], the emitter's source
/// for what it loads and stores. Along every path: a register is read only from a valid home,
/// and every home that may be dirty at a block (so that an exit, a fault stub or a helper call
/// there would store it) is valid. "Valid" starts as what the preheader loads, grows with
/// writes, and after a real call is what the landing pad reloads.
fn walk_sync(p: &RegionPlan, rng: &mut Rng) {
    use rox_t1::region::{LeaveKind, plan_succs, sync_facts};
    let succs = plan_succs(p).expect("edges");
    let facts = sync_facts(p, &succs);
    for _ in 0..8 {
        let mut at = 0usize;
        let mut valid = facts.want_in[0];
        let mut dirty = 0u32;
        for _ in 0..40 {
            assert_eq!(
                facts.dirty_in[at] & !valid,
                0,
                "a may-dirty home is not valid"
            );
            assert_eq!(dirty & !facts.dirty_in[at], 0, "dirty_in misses a write");
            for inst in &p.blocks[at].insts {
                let (r, w) = guest_effects(&inst.op);
                assert_eq!(r & !valid, 0, "read of a home that is not valid");
                valid |= w;
                dirty |= w;
            }
            let call = matches!(p.leave_kind(at), Some(LeaveKind::Call { .. }));
            if succs[at].is_empty() {
                break;
            }
            let next = succs[at][rng.below(succs[at].len() as u64) as usize].0;
            if call {
                dirty = 0;
                valid = facts.want_in[next];
            }
            at = next;
        }
    }
}

#[test]
fn function_region_is_acyclic_and_ends_at_its_return() {
    // 0x1000: add x5,x5,x6 ; cbz x9, 0x1100 (cold)
    // 0x1008: add x5,x5,x7 ; add x6,x5,x5 ; ret
    let blocks = [
        block(0x1000, &[add(5, 5, 6), cbz(0x1004, 0x1100, 9)], 1000),
        block(0x1008, &[add(5, 5, 7), add(6, 5, 5), RET], 990),
        block(0x1100, &[add(5, 5, 5), RET], 10),
    ];
    let opts = PlanOptions {
        func: true,
        ..PlanOptions::default()
    };
    let p = plan_region(0x1000, &blocks, &homes(), &opts).expect("a function plan");
    assert_eq!(p.shape, RegionShape::Func);
    assert_eq!(p.blocks.len(), 2, "the cold arm is a side exit");
    assert!(matches!(p.blocks[1].end, BlockEnd::Leave { .. }));
    assert!(p.leaves.is_empty(), "the return ends the region");
    assert_eq!(verify_plan(&p, &homes()), Ok(()));
    // The same blocks are no loop.
    assert!(plan_region(0x1000, &blocks, &homes(), &PlanOptions::default()).is_none());
    // A loop shape without an edge to the head is still rejected by the verifier.
    let mut q = p.clone();
    q.shape = RegionShape::LoopCfg;
    assert!(verify_plan(&q, &homes()).is_err());
}

#[test]
fn function_region_stops_at_a_hot_join() {
    // The entry runs 100 times and jumps to a block that runs 1000 times (a shared tail).
    let blocks = [
        block(0x1000, &[add(5, 5, 6), b(0x1004, 0x2000)], 100),
        block(0x2000, &[add(5, 5, 7), RET], 1000),
    ];
    let opts = PlanOptions {
        func: true,
        ..PlanOptions::default()
    };
    let p = plan_region(0x1000, &blocks, &homes(), &opts).expect("a function plan");
    assert_eq!(p.blocks.len(), 1);
    assert!(matches!(
        p.blocks[0].end,
        BlockEnd::Jump(Edge::Exit { target: 0x2000, .. })
    ));
}

#[test]
fn function_region_homes_only_what_pays() {
    // x5 is referenced eight times per entry, x6 once: only x5 is worth an exit store.
    let body: Vec<u32> = (0..4)
        .map(|_| add(5, 5, 5))
        .chain([movz(6, 1), RET])
        .collect();
    let blocks = [block(0x1000, &body, 1000)];
    let opts = PlanOptions {
        func: true,
        home_min_refs: 2,
        ..PlanOptions::default()
    };
    let p = plan_region(0x1000, &blocks, &homes(), &opts).expect("a function plan");
    assert!(has_region_home(&p, 5));
    assert!(!has_region_home(&p, 6));
    assert_eq!(p.live_in, 1 << 5);
    assert!(matches!(p.blocks[0].end, BlockEnd::Leave { dirty } if dirty == 1 << 5));
    // With a move costed at four references nothing pays.
    let dear = PlanOptions {
        move_cost: 4,
        ..opts
    };
    let p = plan_region(0x1000, &blocks, &homes(), &dear).expect("a function plan");
    assert_eq!(p.region_homed(&homes()), 0);
}

#[test]
fn a_real_call_restarts_the_dirty_set_and_a_may_dirty_home_is_loaded() {
    use rox_t1::region::{LeaveKind, plan_succs, sync_facts};
    // 0x1000: cbz x9, 0x1008        (skips the write of x5)
    // 0x1004: movz x5, #7
    // 0x1008: bl 0x2000             (real call)
    // 0x100c: add x6,x5,x6 ; ret
    let blocks = [
        block(0x1000, &[cbz(0x1000, 0x1008, 9)], 1000),
        block(0x1004, &[movz(5, 7)], 500),
        block(0x1008, &[bl(0x1008, 0x2000)], 1000),
        block(0x100c, &[add(6, 5, 6), RET], 1000),
    ];
    let opts = PlanOptions {
        func: true,
        callable: &[0x2000],
        alloc_with_calls: true,
        ..PlanOptions::default()
    };
    let p = plan_region(0x1000, &blocks, &homes(), &opts).expect("a function plan");
    assert_eq!(verify_plan(&p, &homes()), Ok(()));
    let at = |pc: u64| p.blocks.iter().position(|b| b.pc == pc).unwrap();
    assert!(matches!(
        p.leave_kind(at(0x1008)),
        Some(LeaveKind::Call { .. })
    ));
    let facts = sync_facts(&p, &plan_succs(&p).unwrap());
    // x5 may be dirty at the call (stored there), so its home must be valid on the path
    // that skips the write: the preheader loads it although nothing reads it before a write.
    assert_ne!(facts.dirty_in[at(0x1008)] & 1 << 5, 0);
    assert_ne!(facts.want_in[0] & 1 << 5, 0);
    // After the call nothing is dirty, and the landing pad reloads what is read.
    assert_eq!(facts.dirty_in[at(0x100c)], 0);
    assert_eq!(facts.want_in[at(0x100c)], 1 << 5 | 1 << 6 | 1 << 30);
    let mut rng = Rng(7);
    walk_sync(&p, &mut rng);
}

#[test]
fn random_function_regions_verify_and_keep_dirty_homes_valid() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let (mut planned, mut homed) = (0, 0);
    for _ in 0..3000 {
        let blocks = random_cfg(&mut rng);
        let opts = PlanOptions {
            func: true,
            home_min_refs: 1,
            ..PlanOptions::default()
        };
        let Some(p) = plan_region(0x1000, &blocks, &homes(), &opts) else {
            continue;
        };
        planned += 1;
        homed += (p.region_homed(&homes()) != 0) as u32;
        assert_eq!(p.shape, RegionShape::Func);
        assert_eq!(verify_plan(&p, &homes()), Ok(()));
        walk_sync(&p, &mut rng);
    }
    assert!(planned > 1000, "only {planned} plans");
    assert!(homed > 100, "only {homed} plans with a region home");
}
