//! The block-local value cache: guest registers in caller-saved host registers inside one block.
//!
//! The cache is off by default (see [rox_t1::T1Config::value_cache] and the measurement in
//! crates/rox-t1/tests/README.md), so every program here runs **twice**: once with the cache
//! enabled and once with it disabled, and both runs are compared against T0 field for field and
//! byte for byte. That is the same two-way differential the other switches use, and it means the
//! cache can never be "correct only when it fires": the disabled run is the pre-cache template
//! set, and the enabled run has to agree with it *and* with T0.
//!
//! Every program is hand-assembled (aarch64-linux-gnu-as, then the words below), uses only
//! register- and PC-relative addresses, and names the exact shape it pins:
//!
//! | test | shape |
//! |------|-------|
//! | a load/use/store chain | one base register reused three times in a block |
//! | a paired call | a dirty slot must reach CpuState before the host call |
//! | a syscall exit | the syscall layer reads the register from CpuState |
//! | an indirect exit | the dispatcher and the target block read CpuState |
//! | flags materialisation | two exits, both of which have to write the value back |
//! | aliasing base and destination | the slot is the address base and the destination |
//! | a loop body | a dirty slot written and re-read on every iteration |

mod common;

use common::GuestMem;
use rox_a64::Persona;
use rox_asm::Reg as HostReg;
use rox_state::CpuState;
use rox_t1::{RegisterMap, T1, T1Config};

/// The pre-x19/x20 home set, so these programs keep exercising the cache on an unmapped
/// register. The shipped default now homes x19 and x20 (the measured winner), which would
/// otherwise turn every program below into "static home, nothing to promote"; the default-map
/// exclusion is checked separately by [default_map_homes_are_never_cached].
fn legacy_homes() -> RegisterMap {
    RegisterMap::from_homes(
        &[
            (0, HostReg::RBX),
            (1, HostReg::R12),
            (2, HostReg::R13),
            (3, HostReg::R14),
            (4, HostReg::R15),
        ],
        Some(HostReg::RBP),
    )
    .expect("the legacy map is supported")
}

/// The configuration with the value cache enabled.
fn cached() -> T1Config {
    T1Config {
        register_map: legacy_homes(),
        value_cache: true,
        // A straight-line block would otherwise give its hottest unmapped register a loop home,
        // and a register with a home never reaches the cache.
        loop_registers: false,
        ..T1Config::default()
    }
}

/// The configuration with the value cache disabled (the kill switch).
fn uncached() -> T1Config {
    T1Config {
        register_map: legacy_homes(),
        value_cache: false,
        loop_registers: false,
        ..T1Config::default()
    }
}

/// Compile only the first block of a program and return the translator's statistics.
///
/// Translation is where the cache decides what to do (which registers to promote, where to write
/// them back), so the counters are observable without executing anything.
fn compile_first(
    words: &[u32],
    data: &[u8],
    setup: &dyn Fn(u64) -> CpuState,
    config: T1Config,
) -> rox_t1::T1Stats {
    let mut mem = GuestMem::new();
    mem.install_words(common::CODE_OFF, words);
    mem.install_bytes(common::DATA_OFF, data);
    let state = setup(mem.base());
    let mut cache = common::new_cache();
    let mut jit = T1::new(config);
    jit.compile(
        &mut cache,
        &state,
        &mem,
        mem.addr(common::CODE_OFF),
        Persona::baseline(),
    )
    .expect("the first block compiles");
    jit.stats()
}

/// Run a program with the cache on and with it off, both against T0, and return the statistics of
/// the cached translation.
fn check_both(
    label: &str,
    words: &[u32],
    data: &[u8],
    setup: &dyn Fn(u64) -> CpuState,
) -> rox_t1::T1Stats {
    common::check_with_config(label, words, data, setup, cached());
    common::check_with_config(label, words, data, setup, uncached());
    compile_first(words, data, setup, cached())
}

/// add x19, x0, #0x80 ; ldr x1, [x19, #8] ; ldr x2, [x19, #16] ; str x1, [x19, #24]
/// add x3, x3, x19 ; hlt
const CHAIN: &[u32] = &[
    0x91020013, 0xf9400661, 0xf9400a62, 0xf9000e61, 0x8b130063, 0xd4400000,
];

/// add x19, x0, #0x80 ; ldr x1, [x19, #8] ; ldr x2, [x19, #16] ; add x19, x19, #0x20
/// bl callee ; add x19, x19, #1 ; hlt ; nop ; callee: add x5, x19, #1 ; ret
const CALL: &[u32] = &[
    0x91020013, 0xf9400661, 0xf9400a62, 0x91008273, 0x94000004, 0x91000673, 0xd4400000, 0xd503201f,
    0x91000665, 0xd65f03c0,
];

/// A guest memory image with recognisable 8-byte values in every slot.
fn image(size: usize) -> Vec<u8> {
    let mut data = vec![0u8; size];
    for index in 0..size / 8 {
        data[index * 8..index * 8 + 8]
            .copy_from_slice(&(0x1000_0000 + index as u64).wrapping_mul(3).to_le_bytes());
    }
    data
}

/// x0 points at the data area, which is all the programs below need.
fn data_pointer(base: u64) -> u64 {
    base + common::DATA_OFF as u64
}

#[test]
fn a_load_use_store_chain_matches_t0() {
    // One pointer in x19, three base uses and one store source: exactly the shape the cache is
    // for. The cached run promotes x19 once, keeps it across every base use and writes it back at
    // the HLT, and must still agree with T0 on the whole register file and memory image.
    let data = image(0x300);
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = data_pointer(base);
        state.x[3] = 0x55;
        state
    };
    let stats = check_both("chain", CHAIN, &data, &setup);
    assert!(
        stats.value_promotions >= 1,
        "the chain must promote x19: {stats:?}"
    );
    assert!(
        stats.value_flushes >= 1,
        "x19 is written, so the write must go through to CpuState: {stats:?}"
    );
    let off = compile_first(CHAIN, &data, &setup, uncached());
    assert_eq!(off.value_promotions, 0, "the kill switch must not promote");
    assert_eq!(off.value_flushes, 0, "the kill switch must not write back");
    assert!(
        stats.code_bytes < off.code_bytes,
        "the cached block must be smaller ({} vs {})",
        stats.code_bytes,
        off.code_bytes
    );
}

#[test]
fn a_paired_call_flushes_before_the_host_call() {
    // The caller's block builds a pointer in x19, reads through it twice and then bumps it, so
    // x19 is dirty when the block ends in BL. The callee is a separately compiled block that
    // starts with an empty cache and reads x19 from CpuState, so it only sees the bumped value if
    // the call site flushed first: without the flush it computes x5 from the stale x19 and the
    // register-file comparison against T0 fails.
    let data = image(0x300);
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.sp = base + (common::DATA_OFF + 0x400) as u64;
        state.x[0] = data_pointer(base);
        state.x[19] = 0;
        state
    };
    let stats = check_both("call", CALL, &data, &setup);
    assert!(
        stats.value_promotions >= 1,
        "x19 must be promoted: {stats:?}"
    );
    assert!(
        stats.value_flushes >= 1,
        "x19 must be written through before the call: {stats:?}"
    );
    assert!(stats.call_sites >= 1, "the BL must be paired: {stats:?}");
}

#[test]
fn a_syscall_exit_flushes_the_cached_value() {
    // add x19, x0, #0x80 ; ldr x1, [x19] ; str x1, [x19, #8] ; add x19, x19, #1 ; svc #0
    // The block ends in EXIT_SYSCALL, so x19 has to reach CpuState before the syscall layer looks
    // at the register file. T0 stops on the same SVC, so the harness compares the two states.
    const WORDS: &[u32] = &[0x91020013, 0xf9400261, 0xf9000661, 0x91000673, 0xd4000001];
    let data = image(0x200);
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = data_pointer(base);
        state
    };
    let outcome = common::check_with_config("syscall cached", WORDS, &data, &setup, cached());
    assert!(matches!(outcome.t1_exit, rox_t1::BlockExit::Syscall { .. }));
    common::check_with_config("syscall uncached", WORDS, &data, &setup, uncached());
    let stats = compile_first(WORDS, &data, &setup, cached());
    assert!(stats.value_promotions >= 1, "{stats:?}");
    assert!(stats.value_flushes >= 1, "{stats:?}");
}

#[test]
fn an_indirect_exit_flushes_the_cached_value() {
    // add x20, x0, #0x80 ; ldr x1, [x20] ; ldr x2, [x20, #8] ; str x1, [x20, #16]
    // add x20, x20, #24 ; adr x19, target ; br x19 ; target: hlt
    // x20 is dirty at the BR, so the target block -- reached through the dispatcher or the shadow
    // map, never through the caller's registers -- only sees the bumped value if the exit flushed.
    const WORDS: &[u32] = &[
        0x91020014, 0xf9400281, 0xf9400682, 0xf9000a81, 0x91006294, 0x10000053, 0xd61f0260,
        0xd4400000,
    ];
    let data = image(0x300);
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = data_pointer(base);
        state
    };
    let stats = check_both("indirect", WORDS, &data, &setup);
    assert!(
        stats.value_promotions >= 1,
        "x20 must be promoted: {stats:?}"
    );
    assert!(
        stats.value_flushes >= 1,
        "x20 must be written through before the BR: {stats:?}"
    );
    assert!(stats.indirect_sites >= 1, "the BR must probe: {stats:?}");
}

#[test]
fn flags_materialisation_keeps_the_cached_value_correct() {
    // mov x19, #6 ; add x19, x19, #1 ; str x19, [x0, #8] ; ldr x2, [x0] ; cmp x19, x2 ; b.eq tgt
    // hlt ; tgt: hlt
    // The block ends in a conditional branch, so it has two exit arms and both have to write the
    // dirty x19 back. The comparison reads the cached value and the strict flag convention
    // materialises NZCV on both arms, so this also pins the flush-before-flag order.
    const WORDS: &[u32] = &[
        0xd28000d3, 0x91000673, 0xf9000413, 0xf9400002, 0xeb02027f, 0x54000040, 0xd4400000,
        0xd4400000,
    ];
    for value in [7u64, 6, 0, u64::MAX] {
        let mut data = image(0x200);
        data[0..8].copy_from_slice(&value.to_le_bytes());
        let setup = |base: u64| {
            let mut state = CpuState::new();
            state.x[0] = data_pointer(base);
            state
        };
        let stats = check_both("flags", WORDS, &data, &setup);
        assert!(
            stats.value_promotions >= 1,
            "x19 must be promoted: {stats:?}"
        );
        assert!(
            stats.value_flushes >= 2,
            "both writes of x19 must go through to CpuState: {stats:?}"
        );
    }
}

#[test]
fn aliasing_base_and_destination_matches_t0() {
    // add x19, x0, #0x40 ; add x19, x19, #0x40 ; ldr x20, [x19] ; str x20, [x19, #8]!
    // ldr x21, [x19], #8 ; str x21, [x19, #-8] ; hlt
    // x19 is the address base, the writeback destination and the load destination in the same
    // block, so the promoted slot has to be written before it is used as an address again.
    const WORDS: &[u32] = &[
        0x91010013, 0x91010273, 0xf9400274, 0xf8008e74, 0xf8408675, 0xf81f8275, 0xd4400000,
    ];
    let data = image(0x300);
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = data_pointer(base);
        state
    };
    let stats = check_both("aliasing", WORDS, &data, &setup);
    assert!(
        stats.value_promotions >= 1,
        "x19 must be promoted: {stats:?}"
    );
}

#[test]
fn a_loop_body_matches_t0() {
    // add x19, x0, #0x40 ; mov x2, #4 ; loop: ldr x1, [x19] ; ldr x3, [x19, #8] ; str x1, [x19]
    // str x3, [x19, #8] ; add x19, x19, #16 ; sub x2, x2, #1 ; cbnz x2, loop ; hlt
    // x19 is written on every iteration and read as a base twice in the same block, so each
    // iteration only sees the right base if the previous one wrote the value back at its exit.
    const WORDS: &[u32] = &[
        0x91010013, 0xd2800082, 0xf9400261, 0xf9400663, 0xf9000261, 0xf9000663, 0x91004273,
        0xd1000442, 0xb5ffff42, 0xd4400000,
    ];
    let data = image(0x200);
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = data_pointer(base);
        state
    };
    let outcome = common::check_with_config("loop cached", WORDS, &data, &setup, cached());
    common::check_with_config("loop uncached", WORDS, &data, &setup, uncached());
    assert_eq!(outcome.t1.x[19], outcome.t0.x[19]);
    assert_eq!(outcome.t1.x[2], 0, "the counter must run out");
    let stats = compile_first(WORDS, &data, &setup, cached());
    assert!(
        stats.value_promotions >= 1,
        "the loop body must promote x19: {stats:?}"
    );
}

#[test]
fn static_homes_are_never_cached() {
    // x0..x4 and SP already live in callee-saved host registers that every block shares; caching
    // them as well would only add a load and a write-back, so a block that uses them heavily must
    // promote nothing.
    // add x0, x0, #1 ; add x1, x1, #1 ; add x2, x2, #1 ; add x3, x3, #1 ; add x4, x4, #1
    // add x0, x0, x1 ; add x2, x2, x3 ; hlt
    const WORDS: &[u32] = &[
        0x91000400, 0x91000421, 0x91000442, 0x91000463, 0x91000484, 0x8b010000, 0x8b030042,
        0xd4400000,
    ];
    let setup = |_base: u64| CpuState::new();
    let stats = compile_first(WORDS, &[], &setup, cached());
    assert_eq!(
        stats.value_promotions, 0,
        "a static home must never be promoted: {stats:?}"
    );
    assert_eq!(stats.value_flushes, 0);
    common::check_with_config("static homes", WORDS, &[], &setup, cached());
}

#[test]
fn default_map_homes_are_never_cached() {
    // x19 and x20 are static homes in the shipped map. A block that writes them heavily must
    // promote nothing, exactly like x0..x4: the cache only owns host registers the map leaves
    // free (r10 under the default map).
    // add x19, x0, #1 ; add x20, x19, #1 ; str x19, [x0, #8] ; str x20, [x0, #16] ; hlt
    const WORDS: &[u32] = &[0x91000413, 0x91000674, 0xf9000413, 0xf9000814, 0xd4400000];
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = data_pointer(base);
        state
    };
    let config = T1Config {
        value_cache: true,
        ..T1Config::default()
    };
    let stats = compile_first(WORDS, &[], &setup, config);
    assert_eq!(
        stats.value_promotions, 0,
        "x19/x20 are static homes and must never be promoted: {stats:?}"
    );
    assert_eq!(stats.value_flushes, 0);
    common::check_with_config("default map homes", WORDS, &[], &setup, config);
}

#[test]
fn the_kill_switch_changes_nothing_architectural() {
    // A program that promotes and dirties x19, run with the cache on and off: the same T0
    // comparison either way, and the counters move only for the cached run.
    const WORDS: &[u32] = &[
        0x91020013, 0xf9400661, 0xf9400a62, 0xf9000e61, 0x91000673, 0x8b130063, 0xd4400000,
    ];
    let data = image(0x300);
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = data_pointer(base);
        state
    };
    let on = compile_first(WORDS, &data, &setup, cached());
    let off = compile_first(WORDS, &data, &setup, uncached());
    assert!(on.value_promotions >= 1 && on.value_flushes >= 1, "{on:?}");
    assert_eq!((off.value_promotions, off.value_flushes), (0, 0), "{off:?}");
    common::check_with_config("kill switch on", WORDS, &data, &setup, cached());
    common::check_with_config("kill switch off", WORDS, &data, &setup, uncached());
}
