//! FMAX, FMIN, FMAXNM and FMINNM with AArch64 NaN semantics.
//!
//! FMAX/FMIN propagate a NaN operand through FPProcessNaNs (signalling NaNs first, then the first
//! quiet NaN) and raise the invalid-operation flag for signalling NaNs. FMAXNM/FMINNM follow
//! FPMaxNum/FPMinNum: a single quiet NaN is replaced by -infinity (max) or +infinity (min) before
//! the comparison, so the numeric operand wins, while a signalling NaN is still propagated. The
//! zero result takes the most positive sign (FMAX) or the most negative sign (FMIN) of the two
//! operands, as the pseudocode specifies.

use core::cmp::Ordering;

use crate::flags::{FpEnv, FpFlags};
use crate::format::{Format, Kind, flush_input, nan_result2, unpack};

/// Shared implementation of FMAX/FMIN/FMAXNM/FMINNM.
pub(crate) fn minmax_bits(
    a_bits: u64,
    b_bits: u64,
    f: Format,
    env: FpEnv,
    is_max: bool,
    is_num: bool,
) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    let mut a_bits = flush_input(a_bits, f, env, &mut flags);
    let mut b_bits = flush_input(b_bits, f, env, &mut flags);
    let mut ua = unpack(a_bits, f);
    let mut ub = unpack(b_bits, f);

    if is_num {
        // FPMaxNum/FPMinNum: treat a lone quiet NaN as the identity value of the operation.
        if ua.kind == Kind::QNan && ub.kind != Kind::QNan {
            // FMAXNM treats a lone quiet NaN as -infinity, FMINNM as +infinity.
            a_bits = f.pack(is_max, f.exp_mask(), 0);
            ua = unpack(a_bits, f);
        } else if ub.kind == Kind::QNan && ua.kind != Kind::QNan {
            b_bits = f.pack(is_max, f.exp_mask(), 0);
            ub = unpack(b_bits, f);
        }
    }

    if ua.is_nan() || ub.is_nan() {
        let (bits, extra) = nan_result2(&ua, &ub, f, env);
        return (bits, flags.union(extra));
    }

    let ord = crate::cmp::cmp_values(&ua, &ub);
    let (winner_bits, winner) = if is_max {
        if ord == Ordering::Greater {
            (a_bits, ua)
        } else {
            (b_bits, ub)
        }
    } else if ord == Ordering::Less {
        (a_bits, ua)
    } else {
        (b_bits, ub)
    };

    match winner.kind {
        Kind::Zero => {
            // FMAX uses the most positive sign, FMIN the most negative sign.
            let sign = if is_max {
                ua.neg && ub.neg
            } else {
                ua.neg || ub.neg
            };
            (f.zero(sign), flags)
        }
        _ => (winner_bits, flags),
    }
}
