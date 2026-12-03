//! Data-path template shapes, compared against T0: the scaled-index `lea` for `ADD ...,
//! LSL #1..3`, the commutative in-place ADD/AND/ORR/EOR, the flag-free CSNEG, MOVZ/MOVN + MOVK
//! folding and the RBIT/CLZ trailing-zero fusion across one independent instruction. Each
//! program mixes homed (x0..x4, x19, x20) and `CpuState`-resident registers and runs under
//! the default configuration, with superblocks off and with the template-shape kill switch.

mod common;

use common::check_with_config;
use rox_state::CpuState;
use rox_t1::T1Config;

const PROGRAM: &[u32] = &[
    0x8b020c20, // add	x0, x1, x2, lsl #3
    0x0b0708c5, // add	w5, w6, w7, lsl #2
    0x8b090508, // add	x8, x8, x9, lsl #1
    0x8b0a0d6a, // add	x10, x11, x10, lsl #3
    0x8b020062, // add	x2, x3, x2
    0x0b0c01ac, // add	w12, w13, w12
    0xab0e01ee, // adds	x14, x15, x14
    0x4a010101, // eor	w1, w8, w1
    0x8a100230, // and	x16, x17, x16
    0x2a120272, // orr	w18, w19, w18
    0xea1402b4, // ands	x20, x21, x20
    0x5a802400, // cneg	w0, w0, cc	// cc = lo, ul, last
    0xda850483, // csneg	x3, x4, x5, eq	// eq = none
    0x5a88b4e6, // csneg	w6, w7, w8, lt	// lt = tstop
    0x1a9f07e9, // cset	w9, ne	// ne = any
    0xd282468a, // mov	x10, #0x1234                	// #4660
    0xf2aacf0a, // movk	x10, #0x5678, lsl #16
    0xf2d3578a, // movk	x10, #0x9abc, lsl #32
    0xf2fbde0a, // movk	x10, #0xdef0, lsl #48
    0x529fffeb, // mov	w11, #0xffff                	// #65535
    0x72a0002b, // movk	w11, #0x1, lsl #16
    0x9280002c, // mov	x12, #0xfffffffffffffffe    	// #-2
    0xf2c000ec, // movk	x12, #0x7, lsl #32
    0xd28000ad, // mov	x13, #0x5                   	// #5
    0x910005ce, // add	x14, x14, #0x1
    0xf2a0006d, // movk	x13, #0x3, lsl #16
    0xdac001e1, // rbit	x1, x15
    0x91004042, // add	x2, x2, #0x10
    0xdac01021, // clz	x1, x1
    0x5ac00203, // rbit	w3, w16
    0xca050084, // eor	x4, x4, x5
    0x5ac01063, // clz	w3, w3
    0xdac00226, // rbit	x6, x17
    0xdac010c6, // clz	x6, x6
    0xdac01047, // clz	x7, x2
    0x5ac01028, // clz	w8, w1
    0xdac01449, // cls	x9, x2
    0xeb02002b, // subs	x11, x1, x2
    0x9a8033e0, // csel	x0, xzr, x0, cc
    0x1a85c0c5, // csel	w5, w6, w5, gt
    0x9a876107, // csel	x7, x8, x7, vs
    0xd4400000, // hlt	#0x0
];

/// Register seeds: boundaries, sign bits and a few mixed values.
const VALUES: &[u64] = &[
    0,
    1,
    0x8000_0000,
    0xffff_ffff,
    0x8000_0000_0000_0000,
    u64::MAX,
    0x0123_4567_89ab_cdef,
    0xfedc_ba98_7654_3210,
    0x10,
];

fn setup(seed: usize) -> impl Fn(u64) -> CpuState {
    move |_base| {
        let mut state = CpuState::new();
        for reg in 0..31 {
            state.x[reg] = VALUES[(seed * 7 + reg * 5) % VALUES.len()]
                .rotate_left((reg as u32 * 13 + seed as u32) % 64);
        }
        state
    }
}

#[test]
fn data_path_shapes_match_t0() {
    for seed in 0..VALUES.len() * 4 {
        let setup = setup(seed);
        for (name, config) in [
            ("default", T1Config::default()),
            (
                "basic blocks",
                T1Config {
                    superblocks: false,
                    ..T1Config::default()
                },
            ),
            (
                "no template shapes",
                T1Config {
                    template_shapes: false,
                    ..T1Config::default()
                },
            ),
        ] {
            check_with_config(&format!("{name} #{seed}"), PROGRAM, &[], &setup, config);
        }
    }
}
