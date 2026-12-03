//! The per-PC cold-stub pool.
//!
//! A chainable direct exit is a five-byte `jmp rel32` whose displacement is zero until the
//! successor is translated; the fall-through behind it writes `CpuState::pc`, sets the
//! `NextPc` exit code and jumps to the shared epilogue. That cold half is dead code as soon as
//! the site is patched, but it still has to be there for the unpatched case, and it dominated
//! the exit bytes of the CoreMark corpus (7.7 kB of ~39 kB of generated code).
//!
//! The guest PC is the only operand of that cold half, and there are fewer distinct exit PCs
//! than exit sites (a join point, a loop header and a shared continuation are all reachable
//! from several blocks). The pool turns the PC into a cache address:
//!
//! * one **entry** per distinct guest PC, built once and parked outside every block:
//!   `mov ecx, imm32` (the PC; `mov rcx, imm64` above 4 GiB) followed by a five-byte
//!   `jmp rel32` to the shared `NextPc` stub in the offset-zero blob;
//! * the site itself is then only the five-byte `jmp rel32`, pointing at the entry while the
//!   exit is unpatched and at the successor's body entry once [crate::chain] patches it.
//!
//! An unpatch therefore writes the entry's displacement instead of the zero fall-through, and
//! the pc/exit-code/epilogue contract is exactly the shared stub's: the site's jump reaches
//! code that puts the guest PC in `rcx`, and the stub stores it and returns `NextPc`.
//!
//! # Where the entries live, and the persistent cache
//!
//! The entries own the **tail of the code cache**, growing down from the end, while blocks and
//! the offset-zero blob grow up from the start ([StubPool::floor] is the lowest entry). That
//! keeps every block offset a pure function of the translation order and of the block sizes, so
//! a persistent image replays them exactly as it did before the pool existed, and an entry is
//! never part of a block or of the gap between two blocks. A block allocation may not grow into
//! the pool: the translator checks the floor before it allocates, and leaves [GUARD] bytes so a
//! site's displacement can never be zero by accident (zero is the fall-through form).
//!
//! An image does not carry the pool. It is a pure function of the chain sites the image already
//! records, so [crate::T1::import_cache] regenerates one entry per distinct exit PC, above the
//! replayed layout, before it replays any patch: a site whose successor is part of the image is
//! patched to it, and every other site is pointed at its regenerated entry, so the recorded
//! displacement of an unpatched site never has to survive the move.
//!
//! The pool is bound to one cache by executable-view base, like the chain map: entries are
//! absolute cache addresses, so handing [crate::T1] a different cache drops them.

use alloc::vec::Vec;

use rox_cache::Cache;

use crate::error::T1Error;

/// Largest cold-stub pool entry: `mov rcx, imm64` plus a `jmp rel32`.
pub(crate) const MAX_ENTRY: usize = 15;

/// Bytes the block area leaves free below the pool.
///
/// A site's `jmp rel32` displacement is zero for the fall-through form, so a pooled site must
/// never land exactly on its entry. With the guard the lowest entry is at least this far above
/// the highest byte any block may occupy.
pub(crate) const GUARD: usize = 64;

/// Bytes one entry occupies for `pc`.
///
/// The length is the length of the move [rox_asm] would emit for `pc` plus the fixed five-byte
/// jump. Three forms, exactly mirroring `Assembler::mov_ri`:
///
/// * `mov ecx, imm32` (five bytes) for a PC that fits an unsigned 32-bit immediate, which is
///   the normal case for an ELF guest whose text is below 4 GiB;
/// * `mov rcx, imm32` (seven bytes, sign-extended) for a PC that fits a *signed* 32-bit
///   immediate, i.e. one in the top 2 GiB of the address space;
/// * `mov rcx, imm64` (ten bytes) for everything else.
pub(crate) const fn entry_len(pc: u64) -> usize {
    if pc <= u32::MAX as u64 {
        10
    } else if pc as i64 >= i32::MIN as i64 && pc as i64 <= i32::MAX as i64 {
        12
    } else {
        15
    }
}

/// Build one pool entry: materialise `pc` in `rcx` and jump to the shared `NextPc` stub.
///
/// `addr` is the entry's own executable address (the jump is relative to it), and `stub` is
/// the shared stub's. The two are in the same cache, so the displacement always fits.
///
/// The bytes are encoded by hand rather than through [rox_asm::Assembler]: one entry per new
/// exit PC is on the translation path, and building an assembler (and its buffer) per entry
/// measured as the pool's whole translation cost. [`tests::entry_matches_the_assembler`] pins
/// the encoding to [rox_asm]'s `mov r64, imm64`.
pub(crate) fn entry_bytes(
    pc: u64,
    addr: u32,
    stub: u32,
) -> Result<([u8; MAX_ENTRY], usize), T1Error> {
    let mut out = [0u8; MAX_ENTRY];
    let at = entry_len(pc) - 5;
    if pc <= u32::MAX as u64 {
        // B9 id: mov ecx, imm32 zero-extends into rcx.
        out[0] = 0xB9;
        out[1..5].copy_from_slice(&(pc as u32).to_le_bytes());
    } else if pc as i64 >= i32::MIN as i64 && pc as i64 <= i32::MAX as i64 {
        // REX.W C7 /0 id: mov rcx, imm32, sign-extended.
        out[0] = 0x48;
        out[1] = 0xC7;
        out[2] = 0xC1;
        out[3..7].copy_from_slice(&(pc as i32).to_le_bytes());
    } else {
        // REX.W B9 iq: mov rcx, imm64.
        out[0] = 0x48;
        out[1] = 0xB9;
        out[2..10].copy_from_slice(&pc.to_le_bytes());
    }
    out[at] = 0xE9;
    let next = u64::from(addr) + (at as u64) + 5;
    let displacement = i64::from(stub) - next as i64;
    let displacement = i32::try_from(displacement)
        .map_err(|_| T1Error::CacheImage("cold-stub pool entry out of range"))?;
    out[at + 1..at + 5].copy_from_slice(&displacement.to_le_bytes());
    Ok((out, at + 5))
}

#[cfg(test)]
mod tests {
    use rox_asm::Assembler;

    use super::*;
    use crate::abi::SC1;

    /// The hand-encoded entry must be byte-for-byte what the assembler would emit.
    #[test]
    fn entry_matches_the_assembler() {
        for pc in [
            0u64,
            0x4000_0000,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_ffff,
            0x1_0000_0000,
            0xffff_ffff_8000_0000,
            0xffff_ffff_ffff_ffff,
        ] {
            let mut asm = Assembler::with_capacity(MAX_ENTRY);
            asm.mov_ri(SC1, pc as i64).expect("mov r64, imm64");
            let mov = asm.finish().expect("encoded").bytes().to_vec();
            let (bytes, len) = entry_bytes(pc, 0x1000, 0x1080).expect("entry");
            assert_eq!(len, entry_len(pc), "length for {pc:#x}");
            assert_eq!(&bytes[..len - 5], mov.as_slice(), "mov for {pc:#x}");
            assert_eq!(bytes[len - 5], 0xE9, "jmp opcode for {pc:#x}");
            let disp = i32::from_le_bytes(bytes[len - 4..len].try_into().unwrap());
            assert_eq!(
                0x1000 + len as i64 + i64::from(disp),
                0x1080,
                "the jump reaches the shared stub for {pc:#x}"
            );
        }
    }
}

/// The per-PC cold-stub pool of one code cache.
///
/// The PC-to-entry map is a small open-addressing table rather than a [BTreeMap]: it is touched
/// twice per exit site (once when the site is emitted, once when it is published) and a tree
/// walk per touch measured as the pool's whole translation cost, because every node is a
/// separate cache line. A linear probe over one contiguous table is one or two loads. An
/// entry's address is never zero, so a zero address marks a free slot and no deletion is needed:
/// the pool is only ever dropped as a whole.
#[derive(Debug, Default)]
pub(crate) struct StubPool {
    /// Executable-view base of the cache the entries belong to; 0 when unbound.
    base: u64,
    /// Capacity of that cache, so [StubPool::floor] never needs one.
    capacity: usize,
    /// Open-addressing table of `(guest PC, entry address)`; `address == 0` is a free slot.
    slots: Vec<(u64, u32)>,
    /// Number of occupied slots.
    len: usize,
    /// Bytes the entries occupy, for [crate::T1Stats::pool_bytes].
    bytes: u64,
}

/// A guest PC's first probe index.
#[inline]
fn home_slot(pc: u64, mask: usize) -> usize {
    // A guest PC is 4-byte aligned, so the low two bits carry nothing; the multiplicative hash
    // spreads the block addresses (which differ by tens or hundreds of bytes) over the table.
    let mixed = (pc >> 2).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (mixed >> 32) as usize & mask
}

impl StubPool {
    /// An empty pool, not yet bound to a cache.
    pub(crate) fn new() -> StubPool {
        StubPool::default()
    }

    /// Bind the pool to `cache`, dropping every entry when the cache changed.
    ///
    /// Returns `true` when an existing pool had to be dropped.
    pub(crate) fn bind(&mut self, cache: &Cache) -> bool {
        if self.base == cache.rx_addr() && self.capacity == cache.capacity() {
            return false;
        }
        let had_entries = self.len != 0;
        self.clear();
        self.base = cache.rx_addr();
        self.capacity = cache.capacity();
        had_entries
    }

    /// Forget every entry.
    pub(crate) fn clear(&mut self) {
        self.slots.clear();
        self.len = 0;
        self.bytes = 0;
        self.base = 0;
        self.capacity = 0;
    }

    /// Whether the pool is bound to a cache.
    pub(crate) fn is_bound(&self) -> bool {
        self.base != 0
    }

    /// Lowest cache offset the pool owns; blocks must stay below it.
    ///
    /// The capacity when the pool is empty, so a bound pool with no entry constrains nothing.
    pub(crate) fn floor(&self) -> usize {
        self.capacity - self.bytes as usize
    }

    /// The executable address of the entry for `pc`, if one exists.
    pub(crate) fn entry(&self, pc: u64) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut index = home_slot(pc, mask);
        loop {
            let (tag, address) = self.slots[index];
            if address == 0 {
                return None;
            }
            if tag == pc {
                return Some(address);
            }
            index = (index + 1) & mask;
        }
    }

    /// Record an installed entry.
    pub(crate) fn insert(&mut self, pc: u64, addr: u32, len: usize) {
        if self.len * 4 >= self.slots.len() * 3 {
            self.grow();
        }
        self.insert_without_growing(pc, addr);
        self.bytes += len as u64;
    }

    fn insert_without_growing(&mut self, pc: u64, addr: u32) {
        debug_assert_ne!(addr, 0, "a pool entry address is never zero");
        let mask = self.slots.len() - 1;
        let mut index = home_slot(pc, mask);
        loop {
            let slot = &mut self.slots[index];
            if slot.1 == 0 {
                *slot = (pc, addr);
                self.len += 1;
                return;
            }
            if slot.0 == pc {
                slot.1 = addr;
                return;
            }
            index = (index + 1) & mask;
        }
    }

    /// Double the table and re-insert every entry.
    fn grow(&mut self) {
        let size = if self.slots.is_empty() {
            16
        } else {
            self.slots.len() * 2
        };
        let mut slots = Vec::new();
        slots.resize(size, (0, 0));
        core::mem::swap(&mut self.slots, &mut slots);
        self.len = 0;
        for (pc, address) in slots {
            if address != 0 {
                self.insert_without_growing(pc, address);
            }
        }
    }

    /// Number of installed entries.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Bytes the entries occupy.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}
