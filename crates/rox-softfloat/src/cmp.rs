//! Comparison, including the quiet (FCMP) and signalling (FCMPE) invalid-operation rules.

use core::cmp::Ordering;

use crate::flags::{FpEnv, FpFlags};
use crate::format::{Format, Fp, Kind, flush_input, unpack};

/// Compare two unpacked non-NaN values, returning their numeric ordering.
///
/// -0.0 and +0.0 compare equal; infinities compare greater than every finite value.
pub(crate) fn cmp_values(a: &Fp, b: &Fp) -> Ordering {
    // Infinities dominate every other value of the same sign.
    match (a.kind, b.kind) {
        (Kind::Inf, Kind::Inf) => {
            return if a.neg == b.neg {
                Ordering::Equal
            } else if a.neg {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        (Kind::Inf, _) => {
            return if a.neg {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        (_, Kind::Inf) => {
            return if b.neg {
                Ordering::Greater
            } else {
                Ordering::Less
            };
        }
        _ => {}
    }
    // Zeros and finite values: if the signs differ, the negative value is smaller (with -0 equal
    // to +0); otherwise compare magnitudes, inverting the ordering for negative values.
    if a.neg != b.neg {
        if a.kind == Kind::Zero && b.kind == Kind::Zero {
            return Ordering::Equal;
        }
        return if a.neg {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    let mag = match (a.kind, b.kind) {
        (Kind::Zero, Kind::Zero) => Ordering::Equal,
        (Kind::Zero, _) => Ordering::Less,
        (_, Kind::Zero) => Ordering::Greater,
        _ => a.exp.cmp(&b.exp).then(a.sig.cmp(&b.sig)),
    };
    if a.neg { mag.reverse() } else { mag }
}

/// Numeric comparison. Returns None when unordered (a NaN operand was present).
///
/// The signalling flag selects FCMPE semantics: the invalid-operation flag is raised for any NaN
/// operand. Without it (FCMP) only signalling NaNs raise the flag, matching FPCompare in the
/// AArch64 pseudocode.
pub(crate) fn compare_bits(
    a_bits: u64,
    b_bits: u64,
    f: Format,
    env: FpEnv,
    signaling: bool,
) -> (Option<Ordering>, FpFlags) {
    let mut flags = FpFlags::empty();
    let a_bits = flush_input(a_bits, f, env, &mut flags);
    let b_bits = flush_input(b_bits, f, env, &mut flags);
    let ua = unpack(a_bits, f);
    let ub = unpack(b_bits, f);
    if ua.is_nan() || ub.is_nan() {
        if signaling || ua.kind == Kind::SNan || ub.kind == Kind::SNan {
            flags = flags.union(FpFlags::IOC);
        }
        return (None, flags);
    }
    (Some(cmp_values(&ua, &ub)), flags)
}
