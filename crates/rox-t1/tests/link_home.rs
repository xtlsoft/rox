//! The link register's host home (`x30` in `rsi` under [`RegisterMap::t1_default`]).
//!
//! `rsi` used to hold the invocation's call frame. Generated code now reaches the frame through
//! `CpuState::jit_frame`, and `rsi` is an ordinary caller-saved guest home. Every test runs the
//! same program on T0 and on T1 and compares the complete integer state and the memory image,
//! with the default map, with the link register left in memory (the old assignment) and with
//! the memory-only kill switch.

mod common;

use common::{DATA_OFF, check_with_config};
use rox_asm::Reg as HostReg;
use rox_state::CpuState;
use rox_t1::{RegisterMap, T1Config};

/// The default map without the link register's home: what T1 shipped before `rsi` was freed.
fn without_link_home() -> RegisterMap {
    let homes: Vec<(u8, HostReg)> = RegisterMap::t1_default()
        .mapped()
        .filter(|&(guest, _)| guest != 30)
        .collect();
    RegisterMap::from_homes(&homes, RegisterMap::t1_default().sp_home()).expect("a valid map")
}

/// The default map with `rsi` holding x21 instead of the link register.
fn rsi_for_x21() -> RegisterMap {
    let homes: Vec<(u8, HostReg)> = RegisterMap::t1_default()
        .mapped()
        .map(|(guest, host)| if guest == 30 { (21, host) } else { (guest, host) })
        .collect();
    RegisterMap::from_homes(&homes, RegisterMap::t1_default().sp_home()).expect("a valid map")
}

fn configs() -> Vec<(&'static str, T1Config)> {
    let with = |register_map| T1Config {
        register_map,
        ..T1Config::default()
    };
    vec![
        ("default", T1Config::default()),
        ("x30 in memory", with(without_link_home())),
        ("x21 in rsi", with(rsi_for_x21())),
        ("memory only", with(RegisterMap::memory_only())),
        (
            "no loop homes",
            T1Config {
                loop_registers: false,
                ..T1Config::default()
            },
        ),
        (
            "no value cache",
            T1Config {
                value_cache: false,
                ..T1Config::default()
            },
        ),
        (
            "unchained",
            T1Config {
                chain: false,
                ..T1Config::default()
            },
        ),
    ]
}

/// Every register distinct, a stack above the data area and x1 pointing at the data.
fn setup(base: u64) -> CpuState {
    let mut state = CpuState::new();
    for (reg, value) in state.x.iter_mut().enumerate() {
        *value = (reg as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    state.x[1] = base + DATA_OFF as u64;
    state.x[15] = 1;
    state.sp = base + DATA_OFF as u64 + 0x4000;
    state
}

fn check_all(label: &str, words: &[u32]) {
    let data = [0x5au8; 256];
    for (name, config) in configs() {
        check_with_config(&format!("{label} ({name})"), words, &data, &setup, config);
    }
}

#[test]
fn the_default_map_homes_the_link_register_in_rsi() {
    let map = RegisterMap::t1_default();
    assert_eq!(map.home(30).map(|host| host.num()), Some(HostReg::RSI.num()));
    assert!(map.is_supported());
    assert!(rox_t1::is_home_host(HostReg::RSI));
    assert!(without_link_home().home(30).is_none());
    assert_ne!(map.fingerprint(), without_link_home().fingerprint());
}

/// Nested calls that save and restore the link register, a callee that reads it, and a
/// recursion deeper than the paired-call limit (64 frames), whose returns unwind through the
/// indirect exit.
const NESTED: &[u32] = &[
    0xd28000a0, // 0:   mov x0, #0x5
    0x94000006, // 4:   bl 1c
    0x91000402, // 8:   add x2, x0, #0x1
    0xd2800c80, // c:   mov x0, #0x64
    0x9400000c, // 10:  bl 40
    0x8b020003, // 14:  add x3, x0, x2
    0xd4400000, // 18:  hlt #0x0
    0xa9bf7bfd, // 1c:  stp x29, x30, [sp, #-16]!
    0x910003fd, // 20:  mov x29, sp
    0x94000004, // 24:  bl 34
    0x8b1e0000, // 28:  add x0, x0, x30
    0xa8c17bfd, // 2c:  ldp x29, x30, [sp], #16
    0xd65f03c0, // 30:  ret
    0x91000c00, // 34:  add x0, x0, #0x3
    0xca1e0021, // 38:  eor x1, x1, x30
    0xd65f03c0, // 3c:  ret
    0xb40000c0, // 40:  cbz x0, 58
    0xa9bf7be0, // 44:  stp x0, x30, [sp, #-16]!
    0xd1000400, // 48:  sub x0, x0, #0x1
    0x97fffffd, // 4c:  bl 40
    0xa8c17be1, // 50:  ldp x1, x30, [sp], #16
    0x8b010000, // 54:  add x0, x0, x1
    0xd65f03c0, // 58:  ret
];

#[test]
fn nested_calls_and_deep_recursion_keep_the_link_register() {
    check_all("nested calls", NESTED);
}

/// `BLR`, a return to a link the guest computed itself, `BR x30`, a callee that clobbers and
/// restores x30, and a tail jump between a call and its return.
const INDIRECT: &[u32] = &[
    0x100001a9, // 0:   adr x9, 34
    0xd63f0120, // 4:   blr x9
    0x91000402, // 8:   add x2, x0, #0x1
    0x100000be, // c:   adr x30, 20
    0x910013de, // 10:  add x30, x30, #0x4
    0xd10013de, // 14:  sub x30, x30, #0x4
    0xd65f03c0, // 18:  ret
    0xd4400020, // 1c:  hlt #0x1
    0xaa1e03e4, // 20:  mov x4, x30
    0x94000009, // 24:  bl 48
    0x1000019e, // 28:  adr x30, 58
    0xd61f03c0, // 2c:  br x30
    0xd4400040, // 30:  hlt #0x2
    0x91001c00, // 34:  add x0, x0, #0x7
    0xaa1e03ea, // 38:  mov x10, x30
    0xd280001e, // 3c:  mov x30, #0x0
    0xaa0a03fe, // 40:  mov x30, x10
    0xd65f03c0, // 44:  ret
    0x1000004b, // 48:  adr x11, 50
    0xd61f0160, // 4c:  br x11
    0x910007c5, // 50:  add x5, x30, #0x1
    0xd65f03c0, // 54:  ret
    0x8b0403c6, // 58:  add x6, x30, x4
    0xd4400000, // 5c:  hlt #0x0
];

#[test]
fn unpaired_returns_and_indirect_branches_through_the_link_register() {
    check_all("indirect", INDIRECT);
}

/// x30 as data, a base with writeback, a pair half, a shift count, a compare operand, a select
/// source, a flag-setting destination and a loop accumulator.
const GENERAL: &[u32] = &[
    0xd282469e, // 0:   mov x30, #0x1234
    0xf2d579be, // 4:   movk x30, #0xabcd, lsl #32
    0x8b0003de, // 8:   add x30, x30, x0
    0xf900003e, // c:   str x30, [x1]
    0xf9400022, // 10:  ldr x2, [x1]
    0xa901083e, // 14:  stp x30, x2, [x1, #16]
    0xa9417823, // 18:  ldp x3, x30, [x1, #16]
    0x910007de, // 1c:  add x30, x30, #0x1
    0xaa0103fe, // 20:  mov x30, x1
    0xf9400bc4, // 24:  ldr x4, [x30, #16]
    0xf84087c5, // 28:  ldr x5, [x30], #8
    0xb8020fc4, // 2c:  str w4, [x30, #32]!
    0xcb0103c6, // 30:  sub x6, x30, x1
    0x528004be, // 34:  mov w30, #0x25
    0x9ade2087, // 38:  lsl x7, x4, x30
    0xf10097df, // 3c:  cmp x30, #0x25
    0x9a8403c8, // 40:  csel x8, x30, x4, eq
    0x9a8817de, // 44:  csinc x30, x30, x8, ne
    0xab1e03de, // 48:  adds x30, x30, x30
    0xd28000c9, // 4c:  mov x9, #0x6
    0x8b0903de, // 50:  add x30, x30, x9
    0xca1e014a, // 54:  eor x10, x10, x30
    0xf1000529, // 58:  subs x9, x9, #0x1
    0x54ffffa1, // 5c:  b.ne 50
    0x9b1e2bcb, // 60:  madd x11, x30, x30, x10
    0xb400007e, // 64:  cbz x30, 70
    0x3700005e, // 68:  tbnz w30, #0, 70
    0x91000bcc, // 6c:  add x12, x30, #0x2
    0xd4400000, // 70:  hlt #0x0
];

#[test]
fn the_link_register_is_an_ordinary_general_register() {
    check_all("general", GENERAL);
}

/// A self-loop that touches every static home but the link register's and nine unmapped
/// registers, so it borrows `r10`, the SP home and the link register's home; the code after
/// it reads x30.
const WIDE_LOOP: &[u32] = &[
    0xd2800009, // 0:   mov x9, #0x0
    0x8b0000a5, // 4:   add x5, x5, x0
    0x8b0100c6, // 8:   add x6, x6, x1
    0xca0200e7, // c:   eor x7, x7, x2
    0x8b030108, // 10:  add x8, x8, x3
    0x8b04014a, // 14:  add x10, x10, x4
    0xca13016b, // 18:  eor x11, x11, x19
    0x8b14018c, // 1c:  add x12, x12, x20
    0x8b0501ad, // 20:  add x13, x13, x5
    0x8b0601ce, // 24:  add x14, x14, x6
    0x91000529, // 28:  add x9, x9, #0x1
    0xf100513f, // 2c:  cmp x9, #0x14
    0x54fffec1, // 30:  b.ne 4
    0x8b0903d0, // 34:  add x16, x30, x9
    0xaa1003fe, // 38:  mov x30, x16
    0xd4400000, // 3c:  hlt #0x0
];

/// The same loop with a side exit in the middle (`cbz x15`), taken or not.
const WIDE_LOOP_SIDE_EXIT: &[u32] = &[
    0xd2800009, // 0:   mov x9, #0x0
    0x8b0000a5, // 4:   add x5, x5, x0
    0x8b0100c6, // 8:   add x6, x6, x1
    0xca0200e7, // c:   eor x7, x7, x2
    0x8b030108, // 10:  add x8, x8, x3
    0x8b04014a, // 14:  add x10, x10, x4
    0xca13016b, // 18:  eor x11, x11, x19
    0x8b14018c, // 1c:  add x12, x12, x20
    0x8b0501ad, // 20:  add x13, x13, x5
    0x8b0601ce, // 24:  add x14, x14, x6
    0xb400008f, // 28:  cbz x15, 38
    0x91000529, // 2c:  add x9, x9, #0x1
    0xf100513f, // 30:  cmp x9, #0x14
    0x54fffe81, // 34:  b.ne 4
    0x8b0903d0, // 38:  add x16, x30, x9
    0xaa1003fe, // 3c:  mov x30, x16
    0xd4400000, // 40:  hlt #0x0
];

#[test]
fn a_loop_that_borrows_the_link_home_hands_it_back_on_every_exit() {
    let data = [0u8; 16];
    for (name, config) in configs() {
        let outcome = check_with_config(
            &format!("wide loop ({name})"),
            WIDE_LOOP,
            &data,
            &setup,
            config,
        );
        if name == "default" {
            assert!(
                outcome.stats.loop_regs >= 3,
                "r10, the SP home and the link register's home, got {}",
                outcome.stats.loop_regs
            );
        }
        if name == "x30 in memory" {
            assert!(
                outcome.stats.loop_regs >= 3,
                "r10, the SP home and the free rsi, got {}",
                outcome.stats.loop_regs
            );
        }
    }
    for side_exit in [false, true] {
        let setup = move |base: u64| {
            let mut state = setup(base);
            state.x[15] = u64::from(!side_exit);
            state
        };
        for (name, config) in configs() {
            check_with_config(
                &format!("wide loop ({name}, side exit {side_exit})"),
                WIDE_LOOP_SIDE_EXIT,
                &data,
                &setup,
                config,
            );
        }
    }
}
