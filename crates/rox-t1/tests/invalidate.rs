//! Range invalidation at the T1 API level: the primitive a self-modifying guest needs.
//!
//! These tests drive the dispatcher by hand (like the CLI does), rewrite guest words, invalidate
//! the affected range and require two things: only the intersecting blocks are dropped, and no
//! surviving chain edge can reach the stale bytes.

mod common;

use std::collections::HashMap;

use common::{CODE_OFF, GuestMem, new_cache};
use rox_a64::Persona;
use rox_cache::Cache;
use rox_mem::Memory;
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config, TranslatedBlock};

/// What one dispatcher run did.
struct Run {
    /// Blocks translated during the run.
    compiles: usize,
    /// How the last block exited.
    exit: BlockExit,
    /// The dispatcher's block map, for seeding a later run.
    blocks: HashMap<u64, TranslatedBlock>,
}

/// One dispatcher run: compile on demand, run, return the block map.
fn dispatch(
    jit: &mut T1,
    cache: &mut Cache,
    mem: &GuestMem,
    state: &mut CpuState,
    seeded: &HashMap<u64, TranslatedBlock>,
) -> Run {
    let mut blocks = seeded.clone();
    let mut compiles = 0;
    let mut steps = 0;
    loop {
        steps += 1;
        assert!(steps < 10_000, "guest did not halt");
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(cache, state, mem, pc, Persona::baseline())
                    .expect("the test program is fully translatable");
                compiles += 1;
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit.run_block(&block, state).expect("block runs");
        if !exit.is_continue() {
            return Run {
                compiles,
                exit,
                blocks,
            };
        }
    }
}

fn reopen_cache(base: u64, capacity: u64) -> Cache {
    Cache::new_at(base - capacity, capacity as usize).expect("recreate the cache at its base")
}

fn start(pc: u64) -> CpuState {
    let mut state = CpuState::new();
    state.pc = pc;
    state
}

const PROLOGUE: &[u32] = &[
    0xd2800021, // movz x1, #1
    0x14000001, // b +4  (to the tail block at +8)
];
const TAIL_ADD3: &[u32] = &[
    0x91000c20, // add x0, x1, #3
    0xd4400000, // hlt
];
const TAIL_ADD7: &[u32] = &[
    0x91001c20, // add x0, x1, #7
    0xd4400000, // hlt
];

fn program(tail: &[u32]) -> Vec<u32> {
    let mut words = PROLOGUE.to_vec();
    words.extend_from_slice(tail);
    words
}

#[test]
fn range_invalidation_keeps_survivors_and_drops_stale_chains() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &program(TAIL_ADD3));
    let tail_pc = mem.addr(CODE_OFF + 8);
    let prologue_pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    let run = dispatch(
        &mut jit,
        &mut cache,
        &mem,
        &mut start(prologue_pc),
        &HashMap::new(),
    );
    assert!(!matches!(run.exit, BlockExit::NextPc(_)));
    assert_eq!(run.compiles, 2, "one block per basic block");
    assert_eq!(run.blocks.len(), 2);
    assert_eq!(
        jit.chained_blocks(),
        2,
        "both blocks were published to the chain map"
    );
    let mut state = start(prologue_pc);
    dispatch(&mut jit, &mut cache, &mem, &mut state, &run.blocks);
    assert_eq!(state.x[0], 4, "the trained tail computes 1 + 3");
    assert_eq!(jit.guest_blocks().count(), 2);

    // The guest rewrites the tail function.
    mem.install_words(CODE_OFF + 8, TAIL_ADD7);
    let report = jit
        .invalidate_range(&cache, tail_pc, tail_pc + 8)
        .expect("invalidate");
    assert_eq!(report.guest_pcs, vec![tail_pc], "only the tail intersects");
    assert_eq!(jit.guest_blocks().count(), 1, "the prologue survives");
    assert_eq!(jit.chained_blocks(), 1, "the chain map was rebuilt");
    let image = jit.cache_image(&cache).expect("export");
    assert_eq!(
        image.blocks.len(),
        1,
        "the export no longer names the dropped block"
    );
    assert_eq!(image.blocks[0].guest_pc, prologue_pc);

    // The surviving prologue must return to the dispatcher at the tail PC rather than jump into
    // the stale block; the tail is then translated from the new words. The prologue handle the
    // dispatcher already holds stays valid, because the block was not dropped, and a dispatcher
    // drops exactly the reported PCs (which is what the CLI does).
    let mut seed = run.blocks.clone();
    for pc in &report.guest_pcs {
        seed.remove(pc);
    }
    let mut state = start(prologue_pc);
    let run = dispatch(&mut jit, &mut cache, &mem, &mut state, &seed);
    assert_eq!(run.compiles, 1, "exactly the dropped tail is re-translated");
    assert_eq!(state.x[0], 8, "the rewritten tail computes 1 + 7");
    assert_eq!(jit.guest_blocks().count(), 2);

    // A cache exported after an invalidation carries a hole; it must still import and run.
    let image = jit.cache_image(&cache).expect("post-invalidation export");
    assert!(
        image
            .blocks
            .windows(2)
            .any(|pair| pair[0].end() < u64::from(pair[1].offset)),
        "the re-translated tail left a hole in the layout"
    );
    let base = cache.rx_addr();
    let capacity = cache.capacity() as u64;
    drop(cache);
    drop(jit);
    let mut cache = reopen_cache(base, capacity);
    let mut jit = T1::new(T1Config::default());
    let loaded = jit.import_cache(&mut cache, &image).expect("holes replay");
    assert_eq!(loaded.len(), image.blocks.len());
    let seed: HashMap<u64, TranslatedBlock> = loaded
        .iter()
        .map(|block| (block.guest_pc, *block))
        .collect();
    let mut state = start(prologue_pc);
    let run = dispatch(&mut jit, &mut cache, &mem, &mut state, &seed);
    assert_eq!(run.compiles, 0, "the replayed image is complete");
    assert_eq!(state.x[0], 8);
}

#[test]
fn invalidating_an_unrelated_range_keeps_every_block() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &program(TAIL_ADD3));
    let prologue_pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    let run = dispatch(
        &mut jit,
        &mut cache,
        &mem,
        &mut start(prologue_pc),
        &HashMap::new(),
    );
    let report = jit
        .invalidate_range(&cache, mem.addr(0x1_0000), mem.addr(0x1_0010))
        .expect("invalidate");
    assert!(report.is_empty());
    assert_eq!(jit.guest_blocks().count(), 2);
    let mut state = start(prologue_pc);
    let run = dispatch(&mut jit, &mut cache, &mem, &mut state, &run.blocks);
    assert_eq!(
        run.compiles, 0,
        "nothing was dropped, so nothing is translated"
    );
    assert_eq!(state.x[0], 4);
}

#[test]
fn a_block_straddling_the_invalidated_range_is_dropped() {
    // One four-instruction block: add, add, add, hlt. Invalidating the middle word must drop it.
    const BLOCK: &[u32] = &[0x91000400, 0x91000400, 0x91000400, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, BLOCK);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    let run = dispatch(
        &mut jit,
        &mut cache,
        &mem,
        &mut start(mem.addr(CODE_OFF)),
        &HashMap::new(),
    );
    assert_eq!(
        jit.cache_image(&cache).expect("export").blocks.len(),
        1,
        "the three adds and the hlt form one block"
    );
    assert!(run.compiles >= 1);
    let report = jit
        .invalidate_range(&cache, mem.addr(CODE_OFF + 8), mem.addr(CODE_OFF + 12))
        .expect("invalidate");
    assert_eq!(report.guest_pcs, vec![mem.addr(CODE_OFF)]);
}

#[test]
fn invalidate_all_drops_every_block_and_its_metadata() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &program(TAIL_ADD3));
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    dispatch(
        &mut jit,
        &mut cache,
        &mem,
        &mut start(mem.addr(CODE_OFF)),
        &HashMap::new(),
    );
    assert_eq!(jit.guest_blocks().count(), 2);
    jit.invalidate_all();
    assert_eq!(jit.guest_blocks().count(), 0);
    assert_eq!(jit.chained_blocks(), 0);
    assert_eq!(jit.dispatch_entries(), 0);
    assert!(jit.cache_image(&cache).expect("export").blocks.is_empty());
}

#[test]
fn every_block_carries_the_hash_of_its_guest_words() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &program(TAIL_ADD3));
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    dispatch(
        &mut jit,
        &mut cache,
        &mem,
        &mut start(mem.addr(CODE_OFF)),
        &HashMap::new(),
    );
    let image = jit.cache_image(&cache).expect("export");
    for block in &image.blocks {
        let words: Vec<u32> = (0..block.guest_bytes / 4)
            .map(|index| {
                mem.read_u32(block.guest_pc + u64::from(index) * 4)
                    .expect("guest words are readable")
            })
            .collect();
        assert_eq!(
            block.guest_words,
            rox_t1::guest_words_hash(words),
            "the block hash is over its guest words"
        );
        assert_ne!(block.guest_words, 0, "a real block always hashes its words");
    }
    let tail = image
        .blocks
        .iter()
        .find(|block| block.guest_pc == mem.addr(CODE_OFF + 8))
        .expect("the tail block is exported");
    assert_eq!(
        tail.guest_words,
        rox_t1::guest_words_hash(TAIL_ADD3.iter().copied())
    );
    assert_ne!(
        tail.guest_words,
        rox_t1::guest_words_hash(TAIL_ADD7.iter().copied()),
        "rewriting the words changes the hash"
    );
}
