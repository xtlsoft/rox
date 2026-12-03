//! Persistent cache export/import at the T1 API level.
//!
//! These tests do not know the on-disk format: `rox-aot` owns that. They exercise the minimal
//! safe API (`T1::cache_image` / `T1::import_cache`) directly: compile and run a program,
//! snapshot the live cache, recreate an empty cache at the same base, import the snapshot into
//! a fresh translator, and require the imported run to produce the same architectural state
//! with zero translation.

mod common;

use std::collections::HashMap;

use common::{CODE_OFF, DATA_OFF, GuestMem, new_cache};
use rox_a64::Persona;
use rox_asm::Reg as HostReg;
use rox_cache::Cache;
use rox_state::CpuState;
use rox_t1::{BlockExit, RegisterMap, T1, T1Config, TranslatedBlock};

fn initial_state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    // The back-edge loop counts x0 from zero to five.
    state
}

/// Dispatch `program` through `jit`, compiling on demand and counting compilations.
///
/// This mirrors the CLI dispatcher: a block map keyed by guest PC, `run_block` for the call,
/// and a loop on `BlockExit::is_continue`. Chaining may run several blocks inside one call.
fn dispatch(
    jit: &mut T1,
    cache: &mut Cache,
    mem: &GuestMem,
    state: &mut CpuState,
    seeded: &[TranslatedBlock],
) -> (usize, BlockExit) {
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    for block in seeded {
        blocks.insert(block.guest_pc, *block);
    }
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
            return (compiles, exit);
        }
    }
}

/// Recreate an empty cache at the recorded base (the dump/load path the CLI uses).
fn reopen_cache(base: u64, capacity: u64) -> Cache {
    Cache::new_at(base - capacity, capacity as usize).expect("recreate the cache at its base")
}

#[test]
fn loop_cache_imports_and_runs_without_translation() {
    // add x0,x0,#1 ; cmp x0,#5 ; b.lt back ; hlt
    const LOOP: &[u32] = &[0x91000400, 0xf100141f, 0x54ffffc1, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, LOOP);
    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);

    let mut cache = new_cache();
    let base = cache.rx_addr();
    let capacity = cache.capacity() as u64;
    let config = T1Config::default();
    let mut jit = T1::new(config);
    let (compiles, exit) = dispatch(&mut jit, &mut cache, &mem, &mut state, &[]);
    assert!(!matches!(exit, BlockExit::NextPc(_)));
    assert_eq!(state.x[0], 5, "the trained run computed the loop result");
    assert!(
        compiles >= 2,
        "the loop needs at least a body and a halt block"
    );
    assert!(jit.chained_blocks() >= 2);

    let image = jit.cache_image(&cache).expect("a live cache exports");
    let first = state;
    drop(cache);
    drop(jit);

    let mut cache = reopen_cache(base, capacity);
    let mut jit = T1::new(config);
    let loaded = jit
        .import_cache(&mut cache, &image)
        .expect("the image imports into an empty cache at its base");
    assert_eq!(loaded.len(), image.blocks.len());
    assert_eq!(jit.chained_blocks(), image.blocks.len());
    assert!(
        image.blocks.iter().any(|block| !block.sites.is_empty()),
        "the loop must exercise a chain site"
    );

    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let (compiles, exit) = dispatch(&mut jit, &mut cache, &mem, &mut state, &loaded);
    assert!(!matches!(exit, BlockExit::NextPc(_)));
    assert_eq!(compiles, 0, "every executed PC came from the image");
    assert_eq!(state.x[0], 5);
    assert_eq!(state.pc, first.pc);
    assert_eq!(state.nzcv, first.nzcv);
    assert_eq!(state.sp, first.sp);
    for reg in 0..31 {
        assert_eq!(state.x[reg], first.x[reg], "x{reg} differs after import");
    }
}

/// The home set is part of the AOT cache key.
///
/// A cache image carries generated code whose body entry assumes the static homes of the map it
/// was compiled with. Moving x19/x20 into `r8`/`r9` therefore has to change
/// [T1::config_fingerprint], so `rox-aot` rejects an image trained under the old map instead of
/// executing code that expects different registers. The frame layout did not change, so
/// [rox_t1::CODEGEN_VERSION] stays put; the map is folded into the fingerprint directly.
#[test]
fn the_register_map_is_part_of_the_aot_fingerprint() {
    let base_map = RegisterMap::from_homes(
        &[
            (0, HostReg::RBX),
            (1, HostReg::R12),
            (2, HostReg::R13),
            (3, HostReg::R14),
            (4, HostReg::R15),
        ],
        Some(HostReg::RBP),
    )
    .expect("the base map is supported");
    let current = T1::new(T1Config::default());
    let old = T1::new(T1Config {
        register_map: base_map,
        ..T1Config::default()
    });
    assert_ne!(
        current.config_fingerprint(),
        old.config_fingerprint(),
        "the register map must invalidate a persistent cache"
    );
    assert_eq!(
        current.config_fingerprint(),
        T1::new(T1Config::default()).config_fingerprint(),
        "the fingerprint is deterministic"
    );
}

/// The shared-sequence switch changes the block layout and root-entry ABI, so it is part of
/// the AOT cache key even though the on-disk format and `CallFrame` layout are unchanged.
#[test]
fn the_shared_home_switch_is_part_of_the_aot_fingerprint() {
    let on = T1::new(T1Config::default());
    let off = T1::new(T1Config {
        shared_home_sequences: false,
        ..T1Config::default()
    });
    assert_ne!(
        on.config_fingerprint(),
        off.config_fingerprint(),
        "a per-block image must not replay into the shared layout or the reverse"
    );
    assert_eq!(
        on.config_fingerprint(),
        T1::new(T1Config::default()).config_fingerprint(),
        "the fingerprint is deterministic"
    );
}

#[test]
fn the_shared_exit_stub_switch_is_part_of_the_aot_fingerprint() {
    let on = T1::new(T1Config::default());
    let off = T1::new(T1Config {
        shared_exit_stubs: false,
        ..T1Config::default()
    });
    assert_ne!(
        on.config_fingerprint(),
        off.config_fingerprint(),
        "an image whose exits jump into the shared stubs must not replay without them"
    );
    assert_eq!(
        on.config_fingerprint(),
        T1::new(T1Config::default()).config_fingerprint(),
        "the fingerprint is deterministic"
    );
}

#[test]
fn indirect_dispatch_table_is_rebuilt() {
    // add x0,x0,#1 ; br x1 ; hlt ; nop ; target: movz x2,#7 ; hlt
    const BR: &[u32] = &[
        0x91000400, 0xd61f0020, 0xd4400000, 0xd503201f, 0xd28000e2, 0xd4400000,
    ];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, BR);
    let mut state = initial_state(mem.base());
    state.x[1] = mem.addr(CODE_OFF + 16);
    state.pc = mem.addr(CODE_OFF);

    let mut cache = new_cache();
    let base = cache.rx_addr();
    let capacity = cache.capacity() as u64;
    let config = T1Config {
        count_indirect_hits: true,
        ..T1Config::default()
    };
    let mut jit = T1::new(config);
    dispatch(&mut jit, &mut cache, &mem, &mut state, &[]);
    assert_eq!(state.x[2], 7);
    let image = jit.cache_image(&cache).expect("a live cache exports");
    assert!(
        !image.dispatch.is_empty(),
        "BR publishes its target in the shadow map"
    );
    let first = state;
    assert!(jit.dispatch_entries() > 0);
    drop(cache);
    drop(jit);

    let mut cache = reopen_cache(base, capacity);
    let mut jit = T1::new(config);
    let loaded = jit
        .import_cache(&mut cache, &image)
        .expect("the image imports");
    assert_eq!(jit.dispatch_entries(), image.dispatch.len() as u64);
    assert_eq!(jit.indirect_stats().sites, 0, "imports do not translate");

    let mut state = initial_state(mem.base());
    state.x[1] = mem.addr(CODE_OFF + 16);
    state.pc = mem.addr(CODE_OFF);
    let (compiles, _) = dispatch(&mut jit, &mut cache, &mem, &mut state, &loaded);
    assert_eq!(compiles, 0);
    assert_eq!(state.x[2], 7);
    assert_eq!(state.x[0], first.x[0]);
    assert!(
        jit.indirect_stats().hits > 0,
        "the imported probe hits the imported target"
    );
}

/// A shared-sequence image carries only blocks: the importer regenerates the out-of-line
/// prologue and epilogue at cache offset zero. A translator without them must refuse the image
/// instead of letting the root entries call unwritten bytes.
#[test]
fn a_shared_home_image_replays_the_out_of_line_sequences() {
    const LOOP: &[u32] = &[0x91000400, 0xf100141f, 0x54ffffc1, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, LOOP);
    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let base = cache.rx_addr();
    let capacity = cache.capacity() as u64;
    // The pooled form is the one whose sites the importer has to re-point.
    let config = T1Config {
        stub_pool: true,
        ..T1Config::default()
    };
    let mut jit = T1::new(config);
    dispatch(&mut jit, &mut cache, &mem, &mut state, &[]);
    let first = state;
    let image = jit.cache_image(&cache).expect("a live cache exports");
    assert!(
        image.blocks.iter().all(|block| block.offset >= 118),
        "every block must lie past the shared blob"
    );
    assert!(
        image
            .blocks
            .iter()
            .all(|block| block.body_offset as usize == 5),
        "the shared root entry is one call"
    );
    assert!(
        image.blocks.iter().all(|block| block.code[0] == 0xE8),
        "the root entry is a call to the shared prologue"
    );
    drop(cache);
    drop(jit);

    // The same image into a translator whose kill switch is off: fail closed, do not execute.
    let mut cache = reopen_cache(base, capacity);
    let mut plain = T1::new(T1Config {
        shared_home_sequences: false,
        ..T1Config::default()
    });
    let error = plain
        .import_cache(&mut cache, &image)
        .expect_err("a shared image needs the shared sequences");
    assert!(
        error.to_string().contains("shared home sequences"),
        "{error}"
    );
    assert_eq!(plain.chained_blocks(), 0);
    drop(cache);

    // The default configuration regenerates the blob and replays the same offsets.
    let mut cache = reopen_cache(base, capacity);
    let mut jit = T1::new(config);
    let loaded = jit
        .import_cache(&mut cache, &image)
        .expect("the image imports with its shared sequences");
    assert_eq!(
        cache.bytes_rw(0, 2).expect("shared prologue")[..2],
        [0x41, 0x5b],
        "the importer regenerated the prologue at offset zero"
    );
    assert_eq!(
        loaded[0].entry as usize - cache.rx_addr() as usize,
        image.blocks[0].offset as usize
    );
    // The shared exit stubs are part of the same blob, and the pool on top of them is
    // regenerated from the image's sites: a pooled site is one five-byte jump into the pool at
    // the tail of the cache, and the entry materialises the PC and jumps into the blob's
    // `mov [state+pc], rcx`.
    let first_block = &image.blocks[0];
    let block_bytes = cache
        .bytes_rw(first_block.offset as usize, first_block.code.len())
        .expect("block bytes");
    let floor = image.cache_capacity - jit.pool_bytes();
    // One regenerated entry per distinct exit PC of the whole image (the harness guest is above
    // 4 GiB, so each is the wide fifteen-byte form).
    assert_eq!(jit.pool_bytes(), 2 * 15);
    let mut cold_paths = 0;
    for site in &first_block.sites {
        let at = site.offset as usize;
        let disp = i32::from_le_bytes(block_bytes[at..at + 4].try_into().unwrap());
        let target = i64::from(first_block.offset) + (at + 4) as i64 + i64::from(disp);
        cold_paths += 1;
        let patched = image
            .blocks
            .iter()
            .find(|block| block.guest_pc == site.target_pc)
            .map(|block| i64::from(block.offset) + i64::from(block.body_offset));
        if let Some(entry) = patched {
            assert_eq!(
                target, entry,
                "a site whose target is in the image is patched to its body entry"
            );
            continue;
        }
        assert!(
            target >= floor as i64,
            "an unpatched site must jump into the regenerated pool ({target} < {floor})"
        );
    }
    assert_eq!(cold_paths, 2, "both arms of the loop branch");
    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let (compiles, exit) = dispatch(&mut jit, &mut cache, &mem, &mut state, &loaded);
    assert!(!matches!(exit, BlockExit::NextPc(_)));
    assert_eq!(compiles, 0, "the replay must not translate");
    assert_eq!(state.x[0], first.x[0]);
    assert_eq!(state.pc, first.pc);
    assert_eq!(state.nzcv, first.nzcv);
}

#[test]
fn import_rejects_a_different_cache_base() {
    const LOOP: &[u32] = &[0x91000400, 0xf100141f, 0x54ffffc1, 0xd4400000];
    // Train in one cache, then try to import into a cache mapped elsewhere.
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, LOOP);
    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let config = T1Config::default();
    let mut jit = T1::new(config);
    dispatch(&mut jit, &mut cache, &mem, &mut state, &[]);
    let image = jit.cache_image(&cache).unwrap();
    let mut other = new_cache();
    assert_ne!(other.rx_addr(), image.cache_base);
    let mut fresh = T1::new(config);
    let error = fresh
        .import_cache(&mut other, &image)
        .expect_err("a different base must be rejected");
    assert!(error.to_string().contains("cache base mismatch"), "{error}");
    // The failed import must not leave a block published.
    assert_eq!(fresh.chained_blocks(), 0);
    assert_eq!(fresh.dispatch_entries(), 0);
}

#[test]
fn reset_chains_drops_the_image_registry() {
    const LOOP: &[u32] = &[0x91000400, 0xf100141f, 0x54ffffc1, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, LOOP);
    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    dispatch(&mut jit, &mut cache, &mem, &mut state, &[]);
    assert!(!jit.cache_image(&cache).unwrap().blocks.is_empty());
    jit.reset_chains();
    let image = jit.cache_image(&cache).unwrap();
    assert!(image.blocks.is_empty(), "reset drops the export metadata");
    assert!(image.dispatch.is_empty());
}

/// The incremental half of the import: reserve the whole layout, import one image now, publish
/// another image later at its recorded offsets.
#[test]
fn a_reserved_layout_can_be_published_in_two_steps() {
    const LOOP: &[u32] = &[0x91000400, 0xf100141f, 0x54ffffc1, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, LOOP);
    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let base = cache.rx_addr();
    let capacity = cache.capacity() as u64;
    let config = T1Config::default();
    let mut jit = T1::new(config);
    let (_, exit) = dispatch(&mut jit, &mut cache, &mem, &mut state, &[]);
    assert!(!matches!(exit, BlockExit::NextPc(_)));
    let first = state;
    let image = jit.cache_image(&cache).expect("a live cache exports");
    assert!(image.blocks.len() >= 2, "the loop has at least two blocks");
    drop(cache);
    drop(jit);

    // Import the first block now and leave the rest for later, exactly the way the CLI defers a
    // shared library whose mapping does not exist yet.
    let (early, late) = image.blocks.split_at(1);
    let early_pcs: std::collections::BTreeSet<u64> = early.iter().map(|b| b.guest_pc).collect();
    let early_dispatch: Vec<_> = image
        .dispatch
        .iter()
        .filter(|entry| early_pcs.contains(&entry.guest_pc))
        .copied()
        .collect();
    let early_image = rox_t1::CacheImage {
        cache_base: image.cache_base,
        cache_capacity: image.cache_capacity,
        blocks: early.to_vec(),
        dispatch: early_dispatch,
    };
    let reserved_end = image
        .blocks
        .iter()
        .map(|block| u64::from(block.offset) + u64::from(block.code_len))
        .max()
        .unwrap();
    let mut cache = reopen_cache(base, capacity);
    let mut jit = T1::new(config);
    let mut loaded = jit
        .import_cache(&mut cache, &early_image)
        .expect("the eager image imports");
    assert_eq!(loaded.len(), 1);
    jit.reserve_cached_layout(&mut cache, reserved_end)
        .expect("the rest of the layout stays free");
    assert!(cache.used() as u64 >= reserved_end);

    let report = jit
        .publish_cached_blocks(&mut cache, late, &image.dispatch)
        .expect("the deferred blocks publish at their recorded offsets");
    assert_eq!(report.published, late.len());
    assert!(report.dropped.is_empty());
    assert_eq!(jit.guest_blocks().count(), image.blocks.len());
    loaded.extend(report.handles);

    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let (compiles, exit) = dispatch(&mut jit, &mut cache, &mem, &mut state, &loaded);
    assert!(!matches!(exit, BlockExit::NextPc(_)));
    assert_eq!(compiles, 0, "nothing is translated after both steps");
    assert_eq!(state.x[0], first.x[0]);
    assert_eq!(state.pc, first.pc);
    assert_eq!(state.nzcv, first.nzcv);

    // Publishing a block twice is a structural error, not a silent overwrite.
    let error = jit
        .publish_cached_blocks(&mut cache, late, &[])
        .expect_err("a duplicate guest PC must be rejected");
    assert!(error.to_string().contains("duplicate guest PC"), "{error}");
}

/// The cold-stub pool switch is part of the AOT cache key.
///
/// An image whose sites are five-byte jumps into a pool carries no pool of its own, so it can
/// only be replayed by a translator that rebuilds one; the reverse mismatch would leave a
/// pooled site with a zero displacement. Both are rejected by the fingerprint.
#[test]
fn the_stub_pool_switch_is_part_of_the_aot_fingerprint() {
    let on = T1::new(T1Config {
        stub_pool: true,
        ..T1Config::default()
    });
    let off = T1::new(T1Config::default());
    assert_ne!(
        on.config_fingerprint(),
        off.config_fingerprint(),
        "a pooled image must not replay into a translator without the pool"
    );
    assert_eq!(
        on.config_fingerprint(),
        T1::new(T1Config {
            stub_pool: true,
            ..T1Config::default()
        })
        .config_fingerprint(),
        "the fingerprint is deterministic"
    );
}

/// An imported image rebuilds the pool from its chain sites, so an unpatched site still works.
///
/// The sub-image holds only the branch block: its exit's target is not part of the image, so the
/// replay must regenerate the pool entry the training cache used and re-point the five-byte site
/// at it. Nothing is translated, and the run must leave the same state as the training run.
#[test]
fn an_imported_image_regenerates_the_stub_pool() {
    // b +8 ; nop ; add x0,x0,#1 ; hlt
    const WORDS: &[u32] = &[0x14000002, 0xd503201f, 0x91000400, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, WORDS);
    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let base = cache.rx_addr();
    let capacity = cache.capacity() as u64;
    let config = T1Config {
        stub_pool: true,
        ..T1Config::default()
    };
    let mut jit = T1::new(config);
    let (_, exit) = dispatch(&mut jit, &mut cache, &mem, &mut state, &[]);
    assert!(!matches!(exit, BlockExit::NextPc(_)));
    let trained_pool = jit.pool_entries();
    assert!(
        trained_pool >= 1,
        "the trained cache pooled its branch exit"
    );
    let trained_pool_bytes = jit.pool_bytes();
    let image = jit.cache_image(&cache).expect("a live cache exports");
    drop(cache);
    drop(jit);

    // Keep only the block that exits into the rest of the program.
    // A block with a patchable exit to a *different* guest PC: the sub-image keeps only this
    // block, so that exit is unpatched on replay.
    let head = image
        .blocks
        .iter()
        .find(|block| {
            block
                .sites
                .iter()
                .any(|site| site.target_pc != block.guest_pc)
        })
        .expect("the program has a block that exits to another PC");
    assert!(
        head.code[0] == 0xE8,
        "the trained block uses the shared blob"
    );
    let sub = rox_t1::CacheImage {
        cache_base: image.cache_base,
        cache_capacity: image.cache_capacity,
        blocks: vec![head.clone()],
        dispatch: Vec::new(),
    };
    let mut cache = reopen_cache(base, capacity);
    let mut jit = T1::new(config);
    let loaded = jit
        .import_cache(&mut cache, &sub)
        .expect("the sub-image imports");
    assert_eq!(loaded.len(), 1);
    // One entry per distinct exit PC of the image, rebuilt after the replayed layout.
    let mut pcs: Vec<u64> = head.sites.iter().map(|site| site.target_pc).collect();
    pcs.sort_unstable();
    pcs.dedup();
    assert_eq!(jit.pool_entries(), pcs.len());
    assert!(jit.pool_bytes() <= trained_pool_bytes);
    assert_eq!(jit.chain_stats().sites, head.sites.len() as u64);

    // Running the imported block must take the regenerated entry for the missing target,
    // without translating anything.
    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let loaded_head = loaded[0];
    let exit = jit
        .run_block(&loaded_head, &mut state)
        .expect("the imported block runs");
    assert_eq!(
        exit,
        BlockExit::NextPc(mem.addr(CODE_OFF + 8)),
        "the unpatched exit took its regenerated pool entry"
    );
    assert_eq!(state.pc, mem.addr(CODE_OFF + 8));
    assert_eq!(state.x[0], 0, "the successor did not run");

    // The rest of the program is translated on demand, exactly as after a partial image.
    let (compiles, exit) = dispatch(&mut jit, &mut cache, &mem, &mut state, &loaded);
    assert_eq!(compiles, 1, "the missing successor is translated on demand");
    assert!(!matches!(exit, BlockExit::NextPc(_)));
    assert_eq!(state.x[0], 1, "the add ran after the cold exit");

    // A translator without the pool must not be handed a pooled image: the image has no
    // structural marker for the form, so the setting is part of the configuration fingerprint
    // (rox-aot refuses the mismatch before [T1::import_cache] is reached).
    let plain = T1::new(T1Config::default());
    assert_ne!(
        plain.config_fingerprint(),
        T1::new(config).config_fingerprint(),
        "the pool setting is part of the cache key"
    );
}

/// A callee translated eagerly for a paired `bl` is already resident; compiling its PC again
/// (the dispatcher does so when it reaches the callee through an unchained exit) must hand back
/// that block instead of writing a second copy. A second copy orphans the first, which the
/// caller's call instruction still names, and the exported image then holds a caller whose
/// callee bytes are missing (a zero-filled hole after import: SIGSEGV on load).
#[test]
fn compiling_a_resident_eager_callee_again_does_not_orphan_its_callers() {
    // bl f ; hlt ; f: ret
    const PROGRAM: &[u32] = &[0x94000002, 0xd4400000, 0xd65f03c0];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, PROGRAM);
    let mut state = initial_state(mem.base());
    let caller = mem.addr(CODE_OFF);
    let callee = mem.addr(CODE_OFF + 8);
    state.pc = caller;

    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    jit.compile(&mut cache, &state, &mem, caller, Persona::baseline())
        .expect("caller compiles");
    let image = jit.cache_image(&cache).expect("exports");
    if !image.blocks.iter().any(|b| b.call_target == Some(callee)) {
        eprintln!("skipping: call pairing is off in the default configuration");
        return;
    }
    let used = cache.used();
    let first = image
        .blocks
        .iter()
        .find(|b| b.guest_pc == callee)
        .unwrap()
        .offset;
    let again = jit
        .compile(&mut cache, &state, &mem, callee, Persona::baseline())
        .expect("callee compiles");
    assert_eq!(
        cache.used(),
        used,
        "the resident callee was translated twice"
    );
    let image = jit.cache_image(&cache).expect("exports");
    let kept = image.blocks.iter().find(|b| b.guest_pc == callee).unwrap();
    assert_eq!(kept.offset, first, "the callee moved under its caller");
    assert_eq!(again.guest_pc, callee);
}

/// The on-demand form of a replay (the transparent code cache): the layout is reserved in an
/// empty cache and each block is published alone, when it is first needed.
///
/// The trained blocks carry what a real run's blocks carry: a profile counter region (the
/// training translator has a block-entry profile open, and its counters live in a table of
/// that translator) and a guest load with its fault site. The image must replay in a
/// translator that has no profile at all, so the exported copy has its counter region filled
/// with nops, and the fault sites must come back with the block.
#[test]
fn blocks_replay_on_demand_into_a_reserved_layout() {
    // ldr x1,[sp] ; add x0,x0,#1 ; cmp x0,#5 ; b.ne back to the ldr ; hlt
    const LOOP: &[u32] = &[0xf94003e1, 0x91000400, 0xf100141f, 0x54ffffa1, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, LOOP);
    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let base = cache.rx_addr();
    let capacity = cache.capacity() as u64;
    let config = T1Config::default();
    let mut jit = T1::new(config);
    jit.enable_entry_profile(1_000_000);
    let (_, exit) = dispatch(&mut jit, &mut cache, &mem, &mut state, &[]);
    assert!(!matches!(exit, BlockExit::NextPc(_)));
    assert_eq!(state.x[0], 5);
    assert!(
        jit.entry_profile_counts().iter().any(|&(_, count)| count > 1),
        "the trained blocks count their entries"
    );
    let image = jit.cache_image(&cache).expect("a live cache exports");
    assert!(
        image.blocks.iter().any(|block| !block.fault_sites.is_empty()),
        "the load's fault site is part of the image"
    );
    let reserved_end = image.blocks.iter().map(|block| block.end()).max().unwrap();
    drop(cache);
    drop(jit);

    let mut cache = reopen_cache(base, capacity);
    let mut jit = T1::new(config);
    // Nothing is reserved yet: a block may not land in space translation could still use.
    let error = jit
        .publish_cached_block(&mut cache, &image.blocks[0], true)
        .expect_err("an unreserved layout is refused");
    assert!(error.to_string().contains("cache base mismatch"), "{error}");
    jit.reserve_cached_layout(&mut cache, reserved_end)
        .expect("the layout is reserved in the empty cache");
    let mut loaded = Vec::new();
    // Last block first: the order of first use is not the layout order.
    for block in image.blocks.iter().rev() {
        loaded.push(
            jit.publish_cached_block(&mut cache, block, true)
                .expect("a block of the image publishes at its recorded offset"),
        );
    }
    assert_eq!(jit.guest_blocks().count(), image.blocks.len());
    let error = jit
        .publish_cached_block(&mut cache, &image.blocks[0], true)
        .expect_err("a published guest PC is refused");
    assert!(error.to_string().contains("duplicate guest PC"), "{error}");
    // A second block over the bytes of a published one (a damaged file) is refused too.
    let mut clash = image.blocks[0].clone();
    clash.guest_pc += 0x1000;
    let error = jit
        .publish_cached_block(&mut cache, &clash, false)
        .expect_err("an overlapping block is refused");
    assert!(error.to_string().contains("overlaps"), "{error}");
    let mut outside = image.blocks[0].clone();
    outside.guest_pc += 0x2000;
    outside.offset = (reserved_end as u32).next_multiple_of(16) + 64;
    let error = jit
        .publish_cached_block(&mut cache, &outside, false)
        .expect_err("a block past the reserved layout is refused");
    assert!(error.to_string().contains("reserved layout"), "{error}");

    // The replayed image keeps its fault sites, and a new translation lands past the layout.
    let again = jit.cache_image(&cache).expect("the replayed cache exports");
    assert_eq!(again.blocks, image.blocks);

    let mut state = initial_state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let (compiles, exit) = dispatch(&mut jit, &mut cache, &mem, &mut state, &loaded);
    assert!(!matches!(exit, BlockExit::NextPc(_)));
    assert_eq!(compiles, 0, "every executed PC came from the image");
    assert_eq!(state.x[0], 5);
}
