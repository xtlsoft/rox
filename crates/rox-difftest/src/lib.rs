//! Verification: RISU-style generator and replayer, tier-differential fuzzing (T0/T1/T2), oracles
//! (real-hardware traces, Arm ASL/Sail, QEMU), litmus runner. See docs/design/09.

pub mod difftest;
pub mod elf;
pub mod fuzz;
pub mod qemu_trace;
pub mod risu;
pub mod runner;
pub mod testfloat;
pub mod trace;
