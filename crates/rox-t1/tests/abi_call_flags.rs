//! `T1Config::abi_call_flags`: the guest flags are dead at a call (`BL`/`BLR`), as AAPCS64
//! specifies (NZCV is neither an argument nor preserved across a call).
//!
//! Conforming programs (the callee writes the flags before reading them, the continuation
//! writes them before reading them) run exactly like T0 with the knob on and off, with and
//! without leaf-call inlining and together with `abi_return_flags`. The last test documents the
//! unsound case the knob accepts: hand-written assembly that passes a value to its callee in
//! NZCV sees stale flags.

mod common;

use common::{CODE_OFF, DATA_OFF, GuestMem, check_with_config, new_cache, run_with_config};
use rox_a64::Persona;
use rox_state::CpuState;
use rox_t1::{T1, T1Config, T1Stats};

/// cmp w0, #0 ; bl 1f ; cmp w1, #3 ; cset w3, eq ; hlt
/// 1: cmp w0, #5 ; csinc w1, w1, w2, ne ; add w1, w1, #2 ; ret
const BL: &[u32] = &[
    0x7100001f, 0x94000004, 0x71000c3f, 0x1a9f17e3, 0xd4400000, 0x7100141f, 0x1a821421, 0x11000821,
    0xd65f03c0,
];

/// cmp w0, #0 ; bl 1f ; cmp w1, #3 ; cset w3, eq ; hlt
/// 1: add w1, w1, #2 ; ret
///
/// The callee passes the flags through to its return, so without either ABI knob the call
/// packs NZCV for it.
const BL_PASS: &[u32] = &[
    0x7100001f, 0x94000004, 0x71000c3f, 0x1a9f17e3, 0xd4400000, 0x11000821, 0xd65f03c0,
];

/// adr x9, 1f ; cmp w0, #0 ; blr x9 ; adds w4, w1, #1 ; cset w5, mi ; hlt
/// 1: cmp w0, #7 ; cset w1, lt ; ret
const BLR: &[u32] = &[
    0x100000c9, 0x7100001f, 0xd63f0120, 0x31000424, 0x1a9f57e5, 0xd4400000, 0x71001c1f, 0x1a9fa7e1,
    0xd65f03c0,
];

/// cmp w0, #0 ; bl 1f ; hlt
/// 1: cset w1, eq ; ret
///
/// Not AAPCS64: the callee reads the caller's flags.
const FLAGS_ARGUMENT: &[u32] = &[0x7100001f, 0x94000002, 0xd4400000, 0x1a9f17e1, 0xd65f03c0];

fn state(base: u64, w0: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state.x[0] = w0;
    state.x[1] = 3;
    state.x[2] = 9;
    state
}

fn config(calls: bool, returns: bool, inline: bool) -> T1Config {
    T1Config {
        abi_call_flags: calls,
        abi_return_flags: returns,
        inline_calls: inline,
        ..T1Config::default()
    }
}

/// Compile the block at CODE_OFF (and its eagerly paired callees) and report the counters.
fn compile_stats(words: &[u32], config: T1Config) -> T1Stats {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state(mem.base(), 0);
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the block compiles");
    jit.stats()
}

#[test]
fn conforming_calls_match_t0_with_the_knob_on_and_off() {
    for (name, words) in [("bl", BL), ("bl pass-through", BL_PASS), ("blr", BLR)] {
        for calls in [false, true] {
            for returns in [false, true] {
                for inline in [false, true] {
                    for w0 in [0u64, 5, 7, 0xffff_ffff] {
                        let label = format!(
                            "{name} calls={calls} returns={returns} inline={inline} w0={w0:#x}"
                        );
                        check_with_config(
                            &label,
                            words,
                            &[],
                            &|base| state(base, w0),
                            config(calls, returns, inline),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_call_drops_the_pack_for_its_callee() {
    for words in [BL_PASS, BLR] {
        let off = compile_stats(words, config(false, false, false));
        let on = compile_stats(words, config(true, false, false));
        assert!(
            on.materialisations < off.materialisations,
            "the call must stop packing NZCV for the callee (off {}, on {})",
            off.materialisations,
            on.materialisations
        );
    }
}

#[test]
fn the_knob_is_part_of_the_config_fingerprint() {
    let off = T1Config::default();
    let on = T1Config {
        abi_call_flags: true,
        ..T1Config::default()
    };
    assert_ne!(off.fingerprint(), on.fingerprint());
}

/// The documented unsound case: a callee that reads flags its caller set sees stale NZCV.
#[test]
fn a_flags_argument_is_not_passed_with_the_knob_on() {
    let setup = |base: u64| {
        let mut state = state(base, 0);
        // The stale tuple the callee will see: Z clear.
        state.nzcv = 0;
        state.x[1] = 0x55;
        state
    };
    // Exact without the knob: `cmp w0, #0` sets Z and the callee's `cset w1, eq` gives 1.
    let exact = check_with_config("flags argument, knob off", FLAGS_ARGUMENT, &[], &setup, {
        config(false, false, false)
    });
    assert_eq!(exact.t1.x[1], 1);
    // With the knob the BL does not materialise NZCV, so the paired callee restores the stale
    // tuple from CpuState and computes 0.
    let outcome = run_with_config(FLAGS_ARGUMENT, &[], &setup, config(true, false, false));
    assert_eq!(outcome.t0.x[1], 1);
    assert_eq!(
        outcome.t1.x[1], 0,
        "abi_call_flags is unsound for flags passed into a call (by design)"
    );
}
