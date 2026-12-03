//! Whole-region register allocation: guest register to host home or memory.
//!
//! Variables are guest registers; one assignment holds for the whole region. Policy, in order:
//!
//! 1. Score each register: sum of `block weight x (reads + writes)`, doubled when it is written
//!    in the region and live at the head (a loop-carried chain through store forwarding).
//! 2. A referenced register that has a static home keeps it (`Static`): no entry or exit code.
//! 3. Remaining registers scoring at least `2 x head weight` (more than a memory operand pays
//!    for) are placed hottest first: a free host that is nobody's static home, else the host of
//!    an *unreferenced* static occupant (borrowed; in a loop without calls that includes the
//!    link register's `rsi`), else `R10` (it disables the cheap `lahf` flag
//!    park, so it needs 4x), else the host of the coldest referenced static occupant provided it
//!    scores strictly lower (evicted to memory).

use rox_asm::Reg as HostReg;
use rox_t1::region::{
    BlockEnd, Edge, GUEST_REGS, LeaveKind, REGION_HOSTS, RegLoc, RegionBlock, RegionPlan,
    StaticHomes, SyncFacts, guest_effects,
};

/// Per-guest-register frequency score.
pub(crate) fn scores(blocks: &[RegionBlock], live_head: u32) -> [u64; GUEST_REGS] {
    let mut score = [0u64; GUEST_REGS];
    let mut written = 0u32;
    for b in blocks {
        let w = b.weight.max(1);
        for inst in &b.insts {
            let (r, wr) = guest_effects(&inst.op);
            if r == u32::MAX || wr == u32::MAX {
                continue; // unknown effects: no preference
            }
            written |= wr;
            for (g, s) in score.iter_mut().enumerate() {
                let n = (r >> g & 1) + (wr >> g & 1);
                *s = s.saturating_add(w * n as u64);
            }
        }
    }
    for (g, s) in score.iter_mut().enumerate() {
        if written & live_head & (1 << g) != 0 {
            *s = s.saturating_mul(2);
        }
    }
    score
}

/// Choose region homes. `head_weight` is the head block's weight.
pub(crate) fn allocate(
    blocks: &[RegionBlock],
    live_head: u32,
    homes: &StaticHomes,
    head_weight: u64,
    min_refs: u64,
) -> [RegLoc; GUEST_REGS] {
    let min_refs = if min_refs == 0 { 2 } else { min_refs };
    let score = scores(blocks, live_head);
    let head = head_weight.max(1);
    let mut regs = [RegLoc::Static; GUEST_REGS];
    // Hosts already spoken for: static homes of registers that stay Static.
    let mut taken: [bool; 16] = [false; 16];
    for g in 0..GUEST_REGS as u8 {
        if let Some(h) = homes.home(g) {
            taken[h.num() as usize] = true;
        }
    }
    let mut cands: alloc::vec::Vec<u8> = (0..GUEST_REGS as u8)
        .filter(|&g| homes.home(g).is_none() && score[g as usize] >= min_refs * head)
        .collect();
    cands.sort_by_key(|&g| (core::cmp::Reverse(score[g as usize]), g));
    let is_r10 = |h: HostReg| h.num() == HostReg::R10.num();
    let free_host = |taken: &[bool; 16], r10: bool| {
        REGION_HOSTS
            .iter()
            .copied()
            .find(|&h| !taken[h.num() as usize] && is_r10(h) == r10)
    };
    for g in cands {
        let s = score[g as usize];
        // Static occupants still holding their home, coldest first.
        let victim = |regs: &[RegLoc; GUEST_REGS], max: u64| {
            REGION_HOSTS
                .iter()
                .copied()
                .filter_map(|h| homes.occupant(h).map(|o| (o, h)))
                .filter(|&(o, _)| regs[o as usize] == RegLoc::Static)
                .min_by_key(|&(o, _)| (score[o as usize], o))
                .filter(|&(o, _)| score[o as usize] < max)
        };
        let host = if let Some(h) = free_host(&taken, false) {
            Some((h, None))
        } else if let Some((o, h)) = victim(&regs, 1) {
            Some((h, Some(o))) // unreferenced occupant: borrowed
        } else if s >= 2 * min_refs * head && free_host(&taken, true).is_some() {
            free_host(&taken, true).map(|h| (h, None))
        } else {
            victim(&regs, s).map(|(o, h)| (h, Some(o)))
        };
        let Some((h, evict)) = host else { continue };
        taken[h.num() as usize] = true;
        if let Some(o) = evict {
            regs[o as usize] = RegLoc::Memory;
        }
        regs[g as usize] = RegLoc::Host(h);
    }
    regs
}

/// Region homes for a function region ([`rox_t1::region::RegionShape::Func`]), by cost.
///
/// A register without a static home *gains* one memory operand per reference
/// (`block weight x (reads + writes)`) and *pays* one move wherever the emitter synchronises
/// its home: a load in the preheader when it must be valid there (`want_in[0]`), a store at
/// every exit and real call where it may be dirty, a reload after every real call whose
/// continuation wants it. A move is charged `move_cost` references (it is a load or a store of
/// its own, where a reference is at best a folded operand). The register gets a home when the
/// gain is at least `margin` times the entry weight above the cost (0 = 1 for both). Hosts, best net gain first: `R10` (free, but it
/// costs the cheap flag park, so the register must gain twice the margin), then the static
/// home of an occupant the region never references, which adds a store and a reload of the
/// occupant per region entry and per real call.
pub(crate) fn allocate_costed(
    plan: &RegionPlan,
    sync: &SyncFacts,
    succs: &[alloc::vec::Vec<(usize, bool)>],
    homes: &StaticHomes,
    margin: u64,
    move_cost: u64,
) -> [RegLoc; GUEST_REGS] {
    let blocks = &plan.blocks;
    let margin = margin.max(1);
    let move_cost = move_cost.max(1);
    let entry = blocks[0].weight.max(1);
    let mut gain = [0u64; GUEST_REGS];
    let mut cost = [0u64; GUEST_REGS];
    let mut referenced = 0u32;
    let mut calls = 0u64;
    let charge = |cost: &mut [u64; GUEST_REGS], mask: u32, weight: u64| {
        for (g, c) in cost.iter_mut().enumerate() {
            if mask >> g & 1 != 0 {
                *c = c.saturating_add(weight);
            }
        }
    };
    charge(&mut cost, sync.want_in[0], entry);
    for (i, b) in blocks.iter().enumerate() {
        let w = b.weight.max(1);
        for inst in &b.insts {
            let (r, wr) = guest_effects(&inst.op);
            if r == u32::MAX || wr == u32::MAX {
                // Unknown effects (a helper): every home is stored and reloaded around it.
                charge(&mut cost, u32::MAX, 2 * w);
                continue;
            }
            referenced |= r | wr;
            for (g, s) in gain.iter_mut().enumerate() {
                let n = (r >> g & 1) + (wr >> g & 1);
                *s = s.saturating_add(w * u64::from(n));
            }
        }
        let dirty = sync.dirty_in[i] | sync.writes[i];
        let inside: u64 = succs[i].iter().map(|&(to, _)| blocks[to].weight).sum();
        let leaving = w.saturating_sub(inside);
        let exit = |edge: Edge| matches!(edge, Edge::Exit { .. });
        match b.end {
            BlockEnd::Fall(e) | BlockEnd::Jump(e) => {
                if exit(e) {
                    charge(&mut cost, dirty, w);
                }
            }
            BlockEnd::Cond { taken, fallthrough } => {
                if exit(taken) && exit(fallthrough) {
                    charge(&mut cost, dirty, w);
                } else if exit(taken) || exit(fallthrough) {
                    charge(&mut cost, dirty, leaving);
                }
            }
            BlockEnd::Leave { .. } => match plan.leave_kind(i) {
                Some(LeaveKind::Call { next }) => {
                    calls = calls.saturating_add(w);
                    charge(&mut cost, dirty, w);
                    if let Edge::Block(to) = next {
                        charge(&mut cost, sync.want_in[to as usize], w);
                    }
                }
                Some(LeaveKind::Guard { .. }) => charge(&mut cost, dirty, leaving),
                Some(LeaveKind::Inline { .. }) => {}
                None => charge(&mut cost, dirty, w),
            },
        }
    }
    let mut regs = [RegLoc::Static; GUEST_REGS];
    let net = |g: u8| gain[g as usize].saturating_sub(cost[g as usize].saturating_mul(move_cost));
    let mut cands: alloc::vec::Vec<u8> = (0..GUEST_REGS as u8)
        .filter(|&g| homes.home(g).is_none() && net(g) >= margin * entry)
        .collect();
    cands.sort_by_key(|&g| (core::cmp::Reverse(net(g)), g));
    // Hosts whose static occupant the region never touches, in preference order.
    let mut lend: alloc::vec::Vec<(HostReg, u8)> = REGION_HOSTS
        .iter()
        .filter_map(|&h| homes.occupant(h).map(|o| (h, o)))
        .filter(|&(_, o)| referenced >> o & 1 == 0)
        .collect();
    lend.reverse();
    let borrow = 2 * move_cost * (entry + calls);
    let mut r10 = REGION_HOSTS.iter().any(|h| h.num() == HostReg::R10.num())
        && homes.occupant(HostReg::R10).is_none();
    for g in cands {
        // The hottest register that can pay for a lent home takes one; `R10` goes to the
        // first that cannot (or to the next one when the lent homes run out).
        if net(g) >= borrow + margin * entry
            && let Some((h, o)) = lend.pop()
        {
            regs[o as usize] = RegLoc::Memory;
            regs[g as usize] = RegLoc::Host(h);
        } else if r10 && net(g) >= 2 * margin * entry {
            r10 = false;
            regs[g as usize] = RegLoc::Host(HostReg::R10);
        }
    }
    regs
}
