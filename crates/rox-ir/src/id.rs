//! Typed arena indices.
//!
//! Every entity in the IR lives in a flat `Vec` and is named by a `u32` wrapper. Indices are
//! deliberately small and `Copy`; they are never pointers, so an `Ir` can be cloned, serialised and
//! moved between arenas without fixups.

use core::fmt;

macro_rules! define_id {
    ($name:ident, $prefix:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(transparent)]
        pub struct $name(u32);

        impl $name {
            /// Wraps a raw arena index. The index is not checked here; the owning arena does that.
            pub const fn from_raw(raw: u32) -> Self {
                Self(raw)
            }

            /// Returns the raw arena index.
            pub const fn raw(self) -> u32 {
                self.0
            }

            /// Returns the index as a `usize`, for use with slices.
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}{}", $prefix, self.0)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}{}", $prefix, self.0)
            }
        }
    };
}

define_id!(BlockId, "bb", "An index into the function's block arena.");
define_id!(ValueId, "v", "An index into the function's value arena.");
define_id!(
    InstId,
    "i",
    "An index into the function's instruction arena."
);
define_id!(
    StateMapId,
    "s",
    "An index into the function's state-map table."
);
define_id!(
    RecoveryMapId,
    "r",
    "An index into the function's recovery-map table."
);
