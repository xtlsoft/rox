//! Replay Berkeley TestFloat vectors through rox-softfloat.
//!
//! The vectors are produced by tools/testfloat.sh; this binary is the comparison side.

fn main() {
    std::process::exit(rox_difftest::testfloat::run_cli());
}
