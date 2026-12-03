//! API behaviour: refusal, cache reuse, host-stack safety, config validation and block
//! metadata.

mod common;

use common::{CODE_OFF, DATA_OFF, GuestMem, check, new_cache};
use rox_a64::Persona;
use rox_state::CpuState;
use rox_t1::{BlockExit, BlockKind, FlagsPolicy, RegisterMap, T1, T1Config, TranslatedBlock};

/// The default configuration with one block per basic block: these tests pin the
/// per-block flag, exit and stub shapes that superblocks would merge away.
fn basic_blocks() -> T1Config {
    T1Config {
        superblocks: false,
        ..T1Config::default()
    }
}

fn state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state
}

/// Compile one block at CODE_OFF, returning the cache, the JIT and the block.
fn compile_one(words: &[u32], config: T1Config) -> (GuestMem, rox_cache::Cache, CpuState, T1) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let cache = new_cache();
    let jit = T1::new(config);
    (mem, cache, state, jit)
}

#[test]
fn unsupported_instruction_is_refused_and_leaves_the_cache_usable() {
    // mrs x0, nzcv is a perfectly good instruction that this slice does not translate.
    const MRS_NZCV: &[u32] = &[0xd53b4200, 0xd4400000];
    let (mem, mut cache, state, mut jit) = compile_one(MRS_NZCV, basic_blocks());
    let used_before = cache.used();
    let error = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect_err("MRS NZCV must be refused");
    match error {
        rox_t1::T1Error::Unsupported { pc, word, .. } => {
            assert_eq!(pc, state.pc);
            assert_eq!(word, 0xd53b4200);
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
    assert!(
        error.to_string().contains("system"),
        "the error should name the operation: {error}"
    );
    assert_eq!(
        cache.used(),
        used_before,
        "a refused block must not allocate"
    );

    // The same cache must still work for a supported block.
    let mut mem2 = GuestMem::new();
    mem2.install_words(CODE_OFF, &[0xd2800020, 0xd4400000]);
    let mut state2 = state;
    state2.pc = mem2.addr(CODE_OFF);
    let block = jit
        .compile(&mut cache, &state2, &mem2, state2.pc, Persona::baseline())
        .expect("a NOP+MOVZ block still compiles");
    let mut state3 = state2;
    assert!(matches!(
        jit.run_block(&block, &mut state3).expect("runs"),
        BlockExit::Stop { .. }
    ));
    assert_eq!(state3.x[0], 1);
}

#[test]
fn every_unsupported_form_is_refused() {
    // mrs x0, nzcv ; crc32x w0,w1,x2 ; swpp x0,x1,[x2] ; isb
    // Each is the first instruction of its own block, and each must be refused rather than
    // translated wrongly. (The count/reverse templates have their own differential coverage in
    // tests/bits.rs, so the shift group is no longer a refusal to assert here.)
    let cases: [(u32, &str); 4] = [
        (0xd53b4200, "mrs x0, nzcv"),
        (0x9ac24c20, "crc32x w0,w1,x2"),
        (0x1921_8040, "swpp x0,x1,[x2]"),
        (0xd5033fdf, "isb"),
    ];
    for (word, name) in cases {
        let words = [word, 0xd4400000];
        let (mem, mut cache, state, mut jit) = compile_one(
            &words,
            T1Config {
                shared_home_sequences: false,
                ..basic_blocks()
            },
        );
        let error = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect_err(name);
        assert!(
            matches!(error, rox_t1::T1Error::Unsupported { .. }),
            "{name}: expected Unsupported, got {error:?}"
        );
    }
}

#[test]
fn unsupported_after_supported_instructions_splits_the_block() {
    // movz x0,#1 ; mrs x0, nzcv ; hlt
    const WORDS: &[u32] = &[0xd2800020, 0xd53b4200, 0xd4400000];
    let (mem, mut cache, state, mut jit) = compile_one(WORDS, basic_blocks());
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the supported prefix compiles");
    assert_eq!(block.guest_bytes, 4, "the block ends before the MRS");
    assert_eq!(block.kind, BlockKind::FallThrough);
    let prefix_pc = state.pc;
    let mut state = state;
    match jit.run_block(&block, &mut state).expect("runs") {
        BlockExit::NextPc(pc) => assert_eq!(pc, prefix_pc + 4),
        other => panic!("expected a fall-through exit, got {other:?}"),
    }
    // The MRS itself is still refused: with no supported instruction before it there is no
    // prefix to translate, so the dispatcher takes its one T0 fallback step.
    let error = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect_err("the unsupported instruction is refused");
    assert!(matches!(error, rox_t1::T1Error::Unsupported { .. }));
}

#[test]
fn the_unsupported_split_kill_switch_refuses_the_whole_block() {
    const WORDS: &[u32] = &[0xd2800020, 0xd53b4200, 0xd4400000];
    let config = T1Config {
        split_at_unsupported: false,
        ..basic_blocks()
    };
    let (mem, mut cache, state, mut jit) = compile_one(WORDS, config);
    let used_before = cache.used();
    assert!(
        jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .is_err()
    );
    assert_eq!(cache.used(), used_before);
}

#[test]
fn precomputed_home_sequences_generate_identical_bytes() {
    // The pre-encoded prologue/epilogue must be byte-identical to the per-block path; only
    // translation time may differ.
    const WORDS: &[u32] = &[0xd2800020, 0xd4400000];
    let mut images = Vec::new();
    for precompute in [true, false] {
        let config = T1Config {
            precompute_home_sequences: precompute,
            ..basic_blocks()
        };
        let (mem, mut cache, state, mut jit) = compile_one(WORDS, config);
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("the block compiles");
        let used = cache.used();
        images.push((
            cache.bytes_rw(0, used).expect("code bytes").to_vec(),
            block.guest_bytes,
        ));
    }
    assert_eq!(
        images[0].1, images[1].1,
        "the two configurations must translate the same guest unit"
    );
    assert_eq!(
        images[0].0, images[1].0,
        "pre-encoding the home sequences must not change the generated bytes"
    );
}

/// The shared sequences are one out-of-line prologue and epilogue, not per-block copies.
///
/// With chaining every block moves the same homes, so a shared build emits a blob at cache
/// offset zero and one five-byte call per root entry; the kill switch puts the 102-byte prologue
/// back in front of the block and the 65-byte epilogue back at its end.
#[test]
fn shared_home_sequences_are_out_of_line() {
    // movz x0,#1 ; hlt
    const WORDS: &[u32] = &[0xd2800020, 0xd4400000];
    let mut layouts = Vec::new();
    for shared in [true, false] {
        let config = T1Config {
            shared_home_sequences: shared,
            ..basic_blocks()
        };
        let (mem, mut cache, state, mut jit) = compile_one(WORDS, config);
        jit.enable_profile();
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("the block compiles");
        let body_offset = jit.profile()[0].body_offset;
        let entry_offset = block.entry as usize - cache.rx_addr() as usize;
        let mut state = state;
        assert!(matches!(
            jit.run_block(&block, &mut state).expect("runs"),
            BlockExit::Stop { .. }
        ));
        assert_eq!(state.x[0], 1);
        layouts.push((shared, body_offset, entry_offset, cache));
    }

    let (_, shared_body, shared_entry, shared_cache) = &layouts[0];
    let (_, local_body, local_entry, local_cache) = &layouts[1];
    assert_eq!(*shared_body, 5, "a shared root entry is one call");
    assert_eq!(
        *local_body, 116,
        "the kill switch restores the inline prologue (pushes, loads and the root call frame)"
    );
    assert_eq!(*local_entry, 0, "the local block starts the cache");
    assert_eq!(
        shared_cache.bytes_rw(*shared_entry, 1).expect("entry byte")[0],
        0xE8,
        "the shared root entry is a call"
    );
    assert_eq!(
        local_cache.bytes_rw(*local_entry, 1).expect("entry byte")[0],
        0x53,
        "the local root entry starts with push rbx"
    );
    assert_eq!(
        &shared_cache.bytes_rw(0, 2).expect("shared prologue")[..2],
        &[0x41, 0x5b],
        "the shared prologue pops the body continuation into r11"
    );
    assert!(
        *shared_entry >= 118,
        "the blob occupies the cache prefix, so the first block starts past it"
    );

    // A one-block program is dominated by the blob; a loop amortises it over several blocks.
    // add x0,x0,#1 ; cmp x0,#5 ; b.lt back ; hlt
    const LOOP: &[u32] = &[0x91000400, 0xf100141f, 0x54ffffc1, 0xd4400000];
    let setup = |base| state(base);
    let on = common::check_with_config("shared homes", LOOP, &[], &setup, basic_blocks());
    let off = common::check_with_config(
        "per-block homes",
        LOOP,
        &[],
        &setup,
        T1Config {
            shared_home_sequences: false,
            ..basic_blocks()
        },
    );
    assert_eq!(on.t1.x[0], off.t1.x[0]);
    assert_eq!(on.t1.nzcv, off.t1.nzcv);
    assert!(
        on.stats.code_bytes < off.stats.code_bytes,
        "sharing must shrink a multi-block run ({} vs {} bytes)",
        on.stats.code_bytes,
        off.stats.code_bytes
    );
}

/// The cold halves of the exit paths are pooled, shared or inline, and never inline twice.
///
/// The same two-exit block in its three forms:
///
/// * the default pool: each site is one five-byte `jmp rel32` to a per-PC entry in the tail of
///   the cache, and the entries are the only cold bytes (`mov rcx, imm64` plus a jump to the
///   shared stub, because the test harness's guest lives above 4 GiB);
/// * [`T1Config::stub_pool`] off: the site materialises the PC itself and jumps to the shared
///   stub (`mov ecx, imm32` / `mov rcx, imm64` plus a jump);
/// * [`T1Config::shared_exit_stubs`] off: the site carries its own inline cold half.
#[test]
fn exit_cold_halves_are_pooled_shared_or_inline() {
    // movz x0,#0 ; cbz x0, +12 ; hlt ; hlt
    //
    // The conditional branch ends the block and emits two direct exits, so it pins the cold
    // size per form without any other exit bookkeeping in the way.
    const WORDS: &[u32] = &[0xd2800000, 0xb4000060, 0xd4400000, 0xd4400000];
    struct Layout {
        profile: rox_t1::BlockProfile,
        entry: usize,
        capacity: usize,
        cache: rox_cache::Cache,
        stats: rox_t1::T1Stats,
        pool_entries: usize,
        pool_bytes: u64,
        guest_pc: u64,
    }
    let mut layouts = Vec::new();
    for config in [
        T1Config {
            stub_pool: true,
            ..basic_blocks()
        },
        T1Config {
            stub_pool: false,
            ..basic_blocks()
        },
        T1Config {
            stub_pool: false,
            shared_exit_stubs: false,
            ..basic_blocks()
        },
    ] {
        let (mem, mut cache, state, mut jit) = compile_one(WORDS, config);
        jit.enable_profile();
        let mut state = state;
        let guest_pc = state.pc;
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("the block compiles");
        let profile = jit.profile()[0].clone();
        let entry = block.entry as usize - cache.rx_addr() as usize;
        let exit = jit.run_block(&block, &mut state).expect("runs");
        assert!(matches!(exit, BlockExit::NextPc(_)));
        layouts.push(Layout {
            profile,
            entry,
            capacity: cache.capacity(),
            cache,
            stats: jit.stats(),
            pool_entries: jit.pool_entries(),
            pool_bytes: jit.pool_bytes(),
            guest_pc,
        });
    }

    // The guest PC decides the cold half's encoding: five bytes below 4 GiB (plus the jump), the
    // ten-byte `mov rcx, imm64` above it. The harness guest is heap-allocated, so the wide form
    // is normally the one under test; the inline form adds the pc store, the exit code and the
    // epilogue jump.
    let narrow = layouts[0].guest_pc <= u32::MAX as u64;
    let cold: u32 = if narrow { 10 } else { 15 };
    let inline: u32 = if narrow { 18 } else { 24 };
    let [pooled, shared, local] = [&layouts[0], &layouts[1], &layouts[2]];
    assert_eq!(
        pooled.profile.stub_bytes, 0,
        "a pooled exit emits no site stub"
    );
    assert_eq!(shared.profile.stub_bytes, 2 * cold, "two shared cold paths");
    assert_eq!(
        local.profile.stub_bytes,
        2 * inline,
        "two inline cold paths"
    );
    for other in [shared, local] {
        assert_eq!(
            pooled.profile.template_bytes(),
            other.profile.template_bytes(),
            "the forms must not change the templates"
        );
    }
    // A pooled site is the five-byte jump alone; the shared form is that jump plus its cold
    // half, so the exit bytes shrink by one cold path per exit, plus or minus the chain-site
    // alignment of the second arm.
    let saved = shared.profile.exit_bytes - pooled.profile.exit_bytes;
    assert!(
        (2 * cold - 3..=2 * cold + 3).contains(&saved),
        "each site loses its {cold}-byte cold path, exit bytes shrank by {saved}"
    );
    // The two arms are five-byte sites; everything else in the exit bytes is the condition
    // jump and the chain-site alignment, which the pool does not touch.
    // The pads depend on where the body ends (a shorter template moves them), so only their
    // bound is pinned: each keeps a four-byte displacement inside one cache line.
    assert!(
        (2 * 5 + 6..=2 * 5 + 6 + 2 * 3).contains(&pooled.profile.exit_bytes),
        "two five-byte sites, one six-byte condition jump and two alignment pads, got {}",
        pooled.profile.exit_bytes
    );
    assert_eq!(pooled.stats.pool_sites, 2);
    assert_eq!(pooled.pool_entries, 2, "one entry per distinct exit PC");
    assert_eq!(pooled.pool_bytes, 2 * u64::from(cold));
    assert_eq!(shared.stats.pool_sites, 0);
    assert_eq!(shared.pool_entries, 0);
    assert_eq!(local.pool_entries, 0);

    // Both pooled sites are the five-byte jump the chain patch rewrites, and they point into
    // the pool at the tail of the cache: nothing materialises the PC inside the block.
    let base = pooled.cache.rx_addr() as i64;
    let bytes = pooled
        .cache
        .bytes_rw(pooled.entry, pooled.profile.host_bytes as usize)
        .expect("block bytes");
    let floor = base + pooled.capacity as i64 - pooled.pool_bytes as i64;
    let mut sites = 0;
    let mut at = 0;
    while at + 4 < bytes.len() {
        if bytes[at] != 0xE9 {
            at += 1;
            continue;
        }
        let disp = i32::from_le_bytes(bytes[at + 1..at + 5].try_into().unwrap());
        let target = base + (pooled.entry + at + 5) as i64 + i64::from(disp);
        if target >= floor {
            sites += 1;
            // A displacement byte can itself be 0xE9: skip the whole site.
            at += 5;
        } else {
            at += 1;
        }
    }
    assert_eq!(sites, 2, "both cold halves are pool entries");
    // The exit-byte equality above already pins the layout: a site that materialised the PC
    // would be ten bytes, not five.

    // The shared form still materialises the PC in rcx and jumps into the blob at offset zero.
    let base = shared.cache.rx_addr() as i64;
    let bytes = shared
        .cache
        .bytes_rw(shared.entry, shared.profile.host_bytes as usize)
        .expect("block bytes");
    let mov = cold - 5;
    let mut sites = 0;
    for at in 0..=bytes.len().saturating_sub(mov as usize + 5) {
        let is_mov = if narrow {
            bytes[at] == 0xB9
        } else {
            bytes[at..at + 2] == [0x48, 0xB9]
        };
        if !is_mov {
            continue;
        }
        let jmp = at + mov as usize;
        if bytes[jmp] != 0xE9 {
            continue;
        }
        let disp = i32::from_le_bytes(bytes[jmp + 1..jmp + 5].try_into().unwrap());
        let target = base + (shared.entry + jmp + 5) as i64 + i64::from(disp);
        assert!(
            (base..base + shared.entry as i64).contains(&target),
            "the shared cold path jumps into the blob at offset zero"
        );
        sites += 1;
    }
    assert_eq!(
        sites, 2,
        "both shared cold halves materialise the PC in rcx"
    );

    // The inline form still writes the PC straight to CpuState, not through a register.
    let bytes = local
        .cache
        .bytes_rw(local.entry, local.profile.host_bytes as usize)
        .expect("block bytes");
    assert!(
        !bytes.windows(3).any(|pair| pair == [0x48, 0x89, 0x8F]),
        "the kill switch must not store rcx"
    );
}

/// The pool is keyed by guest PC, so two exits at the same PC share one entry.
#[test]
fn pool_entries_are_shared_per_guest_pc() {
    // cbz x0, +8 ; cbz x1, +4 ; hlt
    //
    // The first branch's arms exit to +4 and +8; the second branch is its own block (entered at
    // +4) and both of its arms exit to +8. Four sites, two guest PCs.
    const WORDS: &[u32] = &[0xb4000040, 0xb4000021, 0xd4400000];
    let config = T1Config {
        stub_pool: true,
        ..basic_blocks()
    };
    let (mem, mut cache, state, mut jit) = compile_one(WORDS, config);
    jit.enable_profile();
    let head = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the head compiles");
    jit.compile(
        &mut cache,
        &state,
        &mem,
        mem.addr(CODE_OFF + 4),
        Persona::baseline(),
    )
    .expect("the second branch compiles");
    let stats = jit.stats();
    assert_eq!(stats.pool_sites, 4, "two exits per conditional branch");
    assert_eq!(jit.pool_entries(), 2, "one entry per distinct guest PC");
    assert_eq!(stats.pool_reuses, 2, "two of the four sites share an entry");
    let cold = if state.pc <= u32::MAX as u64 { 10 } else { 15 };
    assert_eq!(jit.pool_bytes(), 2 * cold, "one entry per distinct PC");

    // Every pooled site is one five-byte jump, and the second block's two exits name the same
    // entry because both leave for +8.
    let base = cache.rx_addr() as i64;
    let profiles = jit.profile().to_vec();
    assert_eq!(profiles.len(), 2);
    let mut targets = Vec::new();
    for profile in &profiles {
        let entry = profile.entry as usize - cache.rx_addr() as usize;
        let bytes = cache
            .bytes_rw(entry, profile.host_bytes as usize)
            .expect("block bytes");
        let mut block_targets = Vec::new();
        for at in 0..bytes.len().saturating_sub(4) {
            if bytes[at] != 0xE9 {
                continue;
            }
            let disp = i32::from_le_bytes(bytes[at + 1..at + 5].try_into().unwrap());
            block_targets.push(base + (entry + at + 5) as i64 + i64::from(disp));
        }
        assert_eq!(block_targets.len(), 2, "two direct exits per branch block");
        targets.push(block_targets);
    }
    assert_ne!(
        targets[0][0], targets[0][1],
        "the first branch's arms leave for different PCs"
    );
    assert_eq!(
        targets[1][0], targets[1][1],
        "the second branch's two arms share one pool entry"
    );
    assert!(
        targets[0].contains(&targets[1][0]),
        "the first block's +8 arm names the entry the second block reuses"
    );
    let _ = head;
}

/// The shared exit stubs are part of the chained ABI, so both forms must match T0.
#[test]
fn shared_exit_stubs_are_differentially_equivalent() {
    // movz x1,#0 ; loop: add x1,x1,#1 ; cmp x1,#3 ; b.lt loop ; cbz x1, out ; br x2 ; out: hlt
    //
    // Covers a direct branch's two arms, a conditional branch with a live flag consumer and an
    // indirect exit, all inside one guest program.
    const WORDS: &[u32] = &[
        0xd280_0001, // 1000: movz x1, #0
        0x9100_0421, // 1004: add  x1, x1, #1
        0xf100_0c3f, // 1008: cmp  x1, #3
        0x54ff_ffcb, // 100c: b.lt 1004
        0xb400_0061, // 1010: cbz  x1, 101c
        0xd61f_0040, // 1014: br   x2
        0xd440_0000, // 1018: hlt
        0xd440_0000, // 101c: hlt
    ];
    let setup = |base: u64| {
        let mut state = state(base);
        state.pc = base + CODE_OFF as u64;
        state.x[2] = base + CODE_OFF as u64 + 0x1c;
        state
    };
    let on = common::check_with_config("shared stubs", WORDS, &[], &setup, basic_blocks());
    let off = common::check_with_config(
        "inline stubs",
        WORDS,
        &[],
        &setup,
        T1Config {
            shared_exit_stubs: false,
            ..basic_blocks()
        },
    );
    // Each run has its own heap-allocated guest, and under parallel tests the two allocations
    // land at different addresses: compare the address-valued state relative to each run's x2
    // (base + 0x101c), everything else exactly.
    let relative = |state: &CpuState| {
        let anchor = state.x[2];
        let mut x = state.x;
        x[2] = 0;
        (x, state.pc.wrapping_sub(anchor))
    };
    assert_eq!(relative(&on.t1), relative(&off.t1));
    assert_eq!(on.t1.nzcv, off.t1.nzcv);
    assert_eq!(on.blocks, off.blocks, "the same blocks must run");
    assert!(
        on.stats.exit_bytes < off.stats.exit_bytes,
        "sharing must shrink the exit paths ({} vs {} bytes)",
        on.stats.exit_bytes,
        off.stats.exit_bytes
    );
    // The shared form also has to hold up with chaining off, where the cold stubs are what the
    // dispatcher actually runs.
    for shared in [true, false] {
        common::check_with_config(
            "unchained shared stubs",
            WORDS,
            &[],
            &setup,
            T1Config {
                chain: false,
                shared_exit_stubs: shared,
                ..basic_blocks()
            },
        );
    }
}

#[test]
fn the_compact_exit_kill_switch_is_differentially_equivalent() {
    // movz x0,#1 ; cmp x0,#1 ; b.eq A ; movz x1,#2 ; b END ; A: movz x2,#3 ; END: hlt
    const WORDS: &[u32] = &[
        0xd280_0020,
        0xf100_041f,
        0x5400_0060,
        0xd280_0041,
        0x1400_0002,
        0xd280_0062,
        0xd440_0000,
    ];
    let setup = |base| state(base);
    let on = common::check_with_config("compact exits on", WORDS, &[], &setup, basic_blocks());
    let off = common::check_with_config(
        "compact exits off",
        WORDS,
        &[],
        &setup,
        T1Config {
            compact_exits: false,
            ..basic_blocks()
        },
    );
    assert_eq!(on.blocks, off.blocks);
    assert!(
        on.stats.code_bytes < off.stats.code_bytes,
        "the compact form must be smaller ({} vs {} bytes)",
        on.stats.code_bytes,
        off.stats.code_bytes
    );
}

#[test]
fn unmapped_entry_point_reports_a_fetch_error() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &[0xd4400000]);
    let state = state(mem.base());
    let mut cache = new_cache();
    let mut jit = T1::new(basic_blocks());
    let error = jit
        .compile(&mut cache, &state, &mem, 0xdead_0000, Persona::baseline())
        .expect_err("unmapped pc");
    assert!(
        matches!(error, rox_t1::T1Error::Fetch { .. }),
        "expected Fetch, got {error:?}"
    );
}

#[test]
fn host_register_homes_are_implemented() {
    // movz x0,#1 ; hlt, with x0 in its host home. Both the root prologue and the epilogue must
    // place the value in CpuState before run_block returns.
    let words = [0xd2800020, 0xd4400000];
    for map in [RegisterMap::memory_only(), RegisterMap::t1_default()] {
        let config = T1Config {
            register_map: map,
            ..basic_blocks()
        };
        let (mem, mut cache, state, mut jit) = compile_one(&words, config);
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("the block compiles with either register map");
        let mut state = state;
        assert!(matches!(
            jit.run_block(&block, &mut state).expect("runs"),
            BlockExit::Stop { .. }
        ));
        assert_eq!(state.x[0], 1);
    }
}

#[test]
fn null_block_is_rejected() {
    let jit = T1::default();
    let block = TranslatedBlock {
        entry: core::ptr::null(),
        guest_pc: CODE_OFF as u64,
        guest_bytes: 4,
        kind: BlockKind::Halt,
    };
    let mut state = CpuState::new();
    assert!(matches!(
        jit.run_block(&block, &mut state),
        Err(rox_t1::T1Error::InvalidBlock)
    ));
}

#[test]
fn generated_code_keeps_the_host_stack_intact() {
    // cmp x1,x2 ; add x0,x0,#1 ; b . ; hlt
    // The middle instruction clobbers EFLAGS while the compare's flags are live, so the block
    // contains a pushfq/popfq pair; the exit parks NZCV. Calling it ten thousand times must
    // leave the host stack exactly as it was.
    const WORDS: &[u32] = &[0xeb02003f, 0x91000400, 0x14000000, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, WORDS);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    state.x[1] = 5;
    state.x[2] = 5;
    let mut cache = new_cache();
    // Chaining off: the block ends on "b .", so a chained exit would spin inside run_block
    // instead of returning once per call, which is exactly what this test checks.
    let mut jit = T1::new(T1Config {
        chain: false,
        ..basic_blocks()
    });
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the loop block compiles");
    assert_eq!(block.guest_bytes, 12, "cmp, add and b");
    assert_eq!(block.kind, BlockKind::Branch);

    let canary = [0xa5u8; 256];
    let canary_ptr = core::hint::black_box(canary.as_ptr());
    let rsp_before = read_rsp();
    for expected in 1..=10_000u64 {
        let exit = jit.run_block(&block, &mut state).expect("runs");
        assert!(matches!(exit, BlockExit::NextPc(_)));
        assert_eq!(
            state.x[0], expected,
            "the block ran the wrong number of times"
        );
    }
    let rsp_after = read_rsp();
    assert_eq!(rsp_before, rsp_after, "the host stack pointer moved");
    assert_eq!(state.x[1], 5);
    assert_eq!(state.x[2], 5);
    // SAFETY: canary is still alive and canary_ptr points at its first byte.
    let canary_again = unsafe { core::slice::from_raw_parts(canary_ptr, canary.len()) };
    assert_eq!(canary_again, &canary[..], "generated code wrote below RSP");
}

fn read_rsp() -> u64 {
    let rsp: u64;
    // SAFETY: reading RSP into a general-purpose register has no side effects.
    unsafe {
        core::arch::asm!("mov {}, rsp", out(reg) rsp, options(nomem, nostack, preserves_flags));
    }
    rsp
}

#[test]
fn strict_and_abi_flags_differ_only_in_nzcv() {
    // adds x0,x1,x2 ; hlt
    const WORDS: &[u32] = &[0xab020020, 0xd4400000];
    let seed = 0x2000_0000u32; // Z set before the program runs
    let strict = common::run(
        WORDS,
        &[],
        &|base| {
            let mut state = state(base);
            state.x[1] = 1;
            state.x[2] = 2;
            state.nzcv = seed;
            state
        },
        FlagsPolicy::Strict,
    );
    common::assert_same("strict", &strict);
    assert_eq!(strict.t1.nzcv, strict.t0.nzcv);
    assert_ne!(strict.t1.nzcv, seed, "strict mode must write NZCV");

    let abi = common::run(
        WORDS,
        &[],
        &|base| {
            let mut state = state(base);
            state.x[1] = 1;
            state.x[2] = 2;
            state.nzcv = seed;
            state
        },
        FlagsPolicy::AbiFlags,
    );
    common::assert_same("abi_flags", &abi);
    assert_eq!(abi.t1.x[0], 3, "registers are still exact");
    assert_eq!(
        abi.t1.nzcv, seed,
        "the abi-flags policy leaves NZCV alone at a block exit"
    );
}

#[test]
fn block_metadata_describes_the_translated_unit() {
    // bl +8 ; hlt ; hlt  -- three words, the block ends on the BL.
    let words = [0x94000002, 0xd4400000, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    // The metadata is about one translated block; call pairing would also translate the callee.
    let mut jit = T1::new(T1Config {
        call_pairing: false,
        ..basic_blocks()
    });
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("compiles");
    assert_eq!(block.guest_pc, state.pc);
    assert_eq!(block.guest_bytes, 4);
    assert_eq!(block.guest_insns(), 1);
    assert_eq!(block.kind, BlockKind::Call);
    assert!(block.entry_addr() >= cache.rx_addr());
    let exit = jit.run_block(&block, &mut state).expect("runs");
    assert_eq!(exit, BlockExit::NextPc(state.pc));
}

#[test]
fn block_kinds_follow_the_terminator() {
    let cases: [(&[u32], BlockKind, usize); 6] = [
        (&[0x14000000], BlockKind::Branch, 64),
        (&[0xd65f03c0], BlockKind::Indirect, 64),
        (&[0x94000000], BlockKind::Call, 64),
        (&[0xd4000001], BlockKind::Syscall, 64),
        (&[0xd4400000], BlockKind::Halt, 64),
        // Two nops with a two-instruction limit: no terminator, so the block falls through.
        (&[0xd503201f, 0xd503201f], BlockKind::FallThrough, 2),
    ];
    for (words, kind, max_insns) in cases {
        let mut mem = GuestMem::new();
        mem.install_words(CODE_OFF, words);
        let mut state = state(mem.base());
        state.pc = mem.addr(CODE_OFF);
        let mut cache = new_cache();
        let mut jit = T1::new(T1Config {
            max_insns,
            ..basic_blocks()
        });
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("compiles");
        assert_eq!(block.kind, kind);
        assert_eq!(block.guest_bytes, 4 * words.len() as u64);
    }
}

#[test]
fn zero_instruction_limit_is_rejected() {
    let config = T1Config {
        max_insns: 0,
        ..basic_blocks()
    };
    let (mem, mut cache, state, mut jit) = compile_one(&[0xd4400000], config);
    assert!(matches!(
        jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline()),
        Err(rox_t1::T1Error::EmptyBlock)
    ));
}

#[test]
fn default_config_uses_the_static_register_map_and_strict_flags() {
    let config = T1Config::default();
    assert_eq!(config.register_map, RegisterMap::t1_default());
    assert!(config.register_map.is_supported());
    assert!(!config.register_map.is_memory_only());
    assert_eq!(config.flags_policy, FlagsPolicy::Strict);
    assert!(config.max_insns >= 1);
    assert_eq!(config, T1::default().config().clone());

    let map = RegisterMap::t1_default();
    assert_eq!(map.home(0), Some(rox_asm::Reg::RBX));
    assert_eq!(map.home(1), Some(rox_asm::Reg::R12));
    assert_eq!(map.home(2), Some(rox_asm::Reg::R13));
    assert_eq!(map.home(3), Some(rox_asm::Reg::R14));
    assert_eq!(map.home(4), Some(rox_asm::Reg::R15));
    assert_eq!(map.home(5), None);
    assert_eq!(map.home(8), None);
    assert_eq!(map.home(19), Some(rox_asm::Reg::R8));
    assert_eq!(map.home(20), Some(rox_asm::Reg::R9));
    assert_eq!(map.home(21), None);
    assert_eq!(map.home(31), None);
    assert_eq!(map.sp_home(), Some(rox_asm::Reg::RBP));

    // The kill switch stays available and allocates no host homes.
    let memory = RegisterMap::memory_only();
    assert!(memory.is_memory_only());
    assert!(memory.is_supported());
    assert_eq!(memory.home(0), None);
    assert_eq!(memory.sp_home(), None);
}

/// EXTR is lowered to one `shrd`; check the 64-bit form, the 32-bit W-form and the
/// `ror` alias (Rn == Rm) against T0, including the source/destination aliasing cases.
#[test]
fn extr_matches_t0() {
    let words = [
        0x93c2_1020, // extr x0, x1, x2, #4
        0xf900_0060, // str  x0, [x3]
        0x1382_1c24, // extr w4, w1, w2, #7
        0xf900_0464, // str  x4, [x3, #8]
        0x93c1_3425, // ror  x5, x1, #13
        0xf900_0865, // str  x5, [x3, #16]
        0x93c1_0046, // extr x6, x2, x1, #0
        0xf900_0c66, // str  x6, [x3, #24]
        0x1381_7c47, // extr w7, w2, w1, #31
        0xf900_1067, // str  x7, [x3, #32]
        0xd440_0000, // hlt
    ];
    check("extr", &words, &[], &|base| {
        let mut state = state(base);
        state.x[1] = 0x0123_4567_89ab_cdef;
        state.x[2] = 0xfedc_ba98_7654_3210;
        state.x[3] = base + DATA_OFF as u64;
        state
    });
}

/// EXTR writes no architectural flags, but its host `shrd` clobbers EFLAGS; live guest flags
/// must survive the template (the flag machinery protects them).
#[test]
fn extr_preserves_live_guest_flags() {
    let words = [
        0xeb01_003f, // cmp  x1, x1      (Z = 1)
        0x93c2_1020, // extr x0, x1, x2, #4
        0x5400_0061, // b.ne bad
        0xd280_0020, // movz x0, #1
        0xd440_0000, // hlt
        0xd280_0040, // bad: movz x0, #2
        0xd440_0000, // hlt
    ];
    let outcome = check("extr-flags", &words, &[], &|base| {
        let mut state = state(base);
        state.x[1] = 0x0123_4567_89ab_cdef;
        state.x[2] = 0xfedc_ba98_7654_3210;
        state
    });
    assert_eq!(
        outcome.t1.x[0], 1,
        "the taken branch means flags were clobbered"
    );
}

#[test]
fn multiply_long_matches_t0() {
    // SMADDL/UMADDL/SMSUBL/UMSUBL, the SMULL/UMULL aliases and SMULH/UMULH, including aliased registers
    // and XZR operands, over sign-boundary inputs (flags live across them via the cmp/b).
    let cases: &[(&str, u32)] = &[
        ("umull x0, w1, w2", 0x9ba2_7c20),
        ("smull x0, w1, w2", 0x9b22_7c20),
        ("umaddl x0, w1, w2, x3", 0x9ba2_0c20),
        ("smaddl x0, w1, w2, x3", 0x9b22_0c20),
        ("umsubl x0, w1, w2, x3", 0x9ba2_8c20),
        ("smsubl x0, w1, w2, x3", 0x9b22_8c20),
        ("smaddl x1, w1, w1, x1", 0x9b21_0421),
        ("umull x3, w3, w2", 0x9ba2_7c63),
        ("smull x0, wzr, w2", 0x9b22_7fe0),
        ("smaddl xzr, w1, w2, x3", 0x9b22_0c3f),
        ("umulh x0, x1, x2", 0x9bc2_7c20),
        ("smulh x0, x1, x2", 0x9b42_7c20),
        ("umulh x1, x1, x1", 0x9bc1_7c21),
    ];
    let values = [
        0u64,
        1,
        0xFFFF_FFFF,
        0x8000_0000,
        0x7FFF_FFFF,
        0xDEAD_BEEF_8000_0001,
        u64::MAX,
        0x1234_5678_9ABC_DEF0,
    ];
    for (name, word) in cases {
        for (i, &a) in values.iter().enumerate() {
            for &b in &values {
                // cmp x9, #1 ; <mul> ; b.ne +8 ; mov x4, #1 ; hlt: the flags must survive.
                let words = [0xF100_053F, *word, 0x5400_0041, 0xD280_0024, 0xD440_0000];
                let setup = move |base: u64| {
                    let mut s = state(base);
                    s.x[1] = a;
                    s.x[2] = b;
                    s.x[3] = values[(i + 3) % values.len()];
                    s.x[9] = i as u64;
                    s
                };
                check(&format!("{name} {a:#x} {b:#x}"), &words, &[], &setup);
            }
        }
    }
}
