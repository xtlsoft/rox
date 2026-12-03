//! A guest-PC-keyed hash table for the translator's per-block memo tables.
//!
//! The flag analysis looks up a block summary and a live-in answer several times per
//! translated block; at start-up (thousands of blocks translated once) the B-tree walks behind
//! those lookups were a visible share of translation time. Guest PCs are word-aligned and
//! clustered, so a multiplicative hash with linear probing spreads them well, and the memo
//! tables only ever insert, overwrite, look up and clear: no deletion, no ordered iteration.

use alloc::vec::Vec;

/// An open-addressing map from guest PC to a small `Copy` value.
#[derive(Clone, Debug)]
pub(crate) struct PcTable<V: Copy> {
    slots: Vec<Option<(u64, V)>>,
    len: usize,
}

impl<V: Copy> Default for PcTable<V> {
    fn default() -> Self {
        PcTable::new()
    }
}

impl<V: Copy> PcTable<V> {
    /// An empty table with no allocation.
    pub(crate) const fn new() -> PcTable<V> {
        PcTable {
            slots: Vec::new(),
            len: 0,
        }
    }

    /// The slot a PC probes first.
    fn home(pc: u64, mask: usize) -> usize {
        ((pc >> 2).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask
    }

    /// The slot holding `pc`, or the empty slot where it would go.
    fn find(&self, pc: u64) -> usize {
        let mask = self.slots.len() - 1;
        let mut index = Self::home(pc, mask);
        while let Some((tag, _)) = self.slots[index] {
            if tag == pc {
                break;
            }
            index = (index + 1) & mask;
        }
        index
    }

    /// The value for `pc`.
    pub(crate) fn get(&self, pc: &u64) -> Option<&V> {
        if self.slots.is_empty() {
            return None;
        }
        self.slots[self.find(*pc)].as_ref().map(|(_, value)| value)
    }

    /// Whether `pc` has a value.
    pub(crate) fn contains_key(&self, pc: &u64) -> bool {
        self.get(pc).is_some()
    }

    /// Store `value` for `pc`, replacing any earlier one.
    pub(crate) fn insert(&mut self, pc: u64, value: V) {
        if self.slots.is_empty() {
            self.slots = alloc::vec![None; 256];
        } else if (self.len + 1) * 4 >= self.slots.len() * 3 {
            self.grow();
        }
        let index = self.find(pc);
        if self.slots[index].is_none() {
            self.len += 1;
        }
        self.slots[index] = Some((pc, value));
    }

    /// Drop every value, releasing the slot array.
    pub(crate) fn clear(&mut self) {
        self.slots = Vec::new();
        self.len = 0;
    }

    /// Number of stored values.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Double the table and reinsert every value.
    fn grow(&mut self) {
        let doubled = alloc::vec![None; self.slots.len() * 2];
        let old = core::mem::replace(&mut self.slots, doubled);
        for (pc, value) in old.into_iter().flatten() {
            let index = self.find(pc);
            self.slots[index] = Some((pc, value));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PcTable;

    #[test]
    fn inserts_overwrites_and_grows() {
        let mut table = PcTable::new();
        assert_eq!(table.get(&0x1000), None);
        for pc in (0..10_000u64).map(|i| 0x40_0000 + 4 * i) {
            table.insert(pc, pc + 1);
        }
        table.insert(0x40_0000, 7);
        assert_eq!(table.len(), 10_000);
        assert_eq!(table.get(&0x40_0000), Some(&7));
        assert_eq!(
            table.get(&(0x40_0000 + 4 * 9_999)),
            Some(&(0x40_0000 + 4 * 9_999 + 1))
        );
        assert!(!table.contains_key(&0x3f_fffc));
        table.clear();
        assert!(!table.contains_key(&0x40_0004));
    }
}
