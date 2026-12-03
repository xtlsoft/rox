//! Label identifiers.

/// A code label: a name for a code offset that may not be known yet.
///
/// Labels are allocated with [`Assembler::label`](crate::Assembler::label) and bound with
/// [`Assembler::bind`](crate::Assembler::bind). They are per-assembler ids: a `Label` from one
/// `Assembler` used with another is rejected with [`Error::UnknownLabel`](crate::Error).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Label(u32);

impl Label {
    /// The numeric id. Useful for tables that map labels to metadata (fault maps, for example).
    pub const fn id(self) -> u32 {
        self.0
    }

    /// The label with the given id, for tests and for round-tripping [`Label::id`].
    pub const fn from_id(id: u32) -> Label {
        Label(id)
    }
}
