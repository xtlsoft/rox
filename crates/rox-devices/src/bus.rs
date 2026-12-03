//! A small MMIO bus: register device ranges, dispatch accesses, fault when unmapped.
//!
//! The bus owns devices behind `Box<dyn MmioDevice>`. Reads take `&self` because the guest
//! [`crate::ram::Ram`] and the system memory wrapper expose a read-only `Memory` view, while
//! some device reads have side effects (the PL011 data register pops the RX FIFO). Interior
//! mutability via `RefCell` is safe here because the bus is single-threaded and a device never
//! re-enters the bus.
//!
//! Registration is the only allocating operation. Dispatch is a short linear scan over the
//! registered ranges; machine maps have only a handful of devices, so this stays cache-friendly.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::any::Any;
use core::cell::RefCell;
use core::fmt;

/// Width of one MMIO access.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AccessSize {
    /// One byte.
    U8,
    /// Two bytes.
    U16,
    /// Four bytes.
    U32,
    /// Eight bytes.
    U64,
}

impl AccessSize {
    /// Number of bytes covered by the access.
    pub const fn bytes(self) -> u64 {
        match self {
            AccessSize::U8 => 1,
            AccessSize::U16 => 2,
            AccessSize::U32 => 4,
            AccessSize::U64 => 8,
        }
    }

    /// Classify a byte length, or `None` if it is not 1, 2, 4 or 8.
    pub const fn from_len(len: usize) -> Option<Self> {
        match len {
            1 => Some(AccessSize::U8),
            2 => Some(AccessSize::U16),
            4 => Some(AccessSize::U32),
            8 => Some(AccessSize::U64),
            _ => None,
        }
    }

    /// Mask selecting exactly the bits carried by the access.
    pub const fn mask(self) -> u64 {
        match self {
            AccessSize::U8 => 0xff,
            AccessSize::U16 => 0xffff,
            AccessSize::U32 => 0xffff_ffff,
            AccessSize::U64 => u64::MAX,
        }
    }

    /// Whether `addr` is naturally aligned for this access width.
    pub const fn is_aligned(self, addr: u64) -> bool {
        addr & (self.bytes() - 1) == 0
    }
}

/// Why an MMIO access or range registration failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MmioErrorKind {
    /// No registered range covers the access.
    Unmapped,
    /// The access is not naturally aligned.
    Misaligned,
    /// A zero-length or otherwise invalid range/access size.
    BadSize,
    /// The requested range overlaps a registered device.
    Overlap,
    /// The address arithmetic overflowed.
    BadAddress,
}

/// A failed MMIO operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MmioError {
    /// Address the failed access or registration started at.
    pub addr: u64,
    /// Why it failed.
    pub kind: MmioErrorKind,
}

impl MmioError {
    /// Construct an error.
    pub const fn new(addr: u64, kind: MmioErrorKind) -> Self {
        MmioError { addr, kind }
    }
}

impl fmt::Display for MmioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MMIO {:?} at {:#x}", self.kind, self.addr)
    }
}

/// A device reachable through memory-mapped I/O.
///
/// Offsets passed to [`MmioDevice::read`] and [`MmioDevice::write`] are relative to the
/// device's registered base address. A device returns zero for registers it does not model and
/// ignores writes to those registers (the usual RAZ/WI behaviour for unimplemented IP blocks).
///
/// The `Send` bound lets a machine move its bus to a host-thread executor. The bus itself is
/// still single-threaded: one machine lock (or the cooperative loop) serializes every access,
/// so devices keep their plain `&mut self` state machine.
pub trait MmioDevice: Send {
    /// Short name used by diagnostics, e.g. `"pl011"`.
    fn name(&self) -> &'static str;

    /// Read a register at `offset`. `offset` is already known to lie inside the device range.
    fn read(&mut self, offset: u64, size: AccessSize) -> u64;

    /// Write a register at `offset`. `offset` is already known to lie inside the device range.
    fn write(&mut self, offset: u64, size: AccessSize, value: u64);

    /// Upcast for typed access through [`MmioBus::device_mut`].
    fn as_any(&self) -> &dyn Any;

    /// Upcast for typed access through [`MmioBus::device_mut`].
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Read a 32-bit register value through an access of the given width (zero extending).
pub fn read_register(value: u32, size: AccessSize) -> u64 {
    (value as u64) & size.mask()
}

/// Write a 32-bit register through an access of the given width.
///
/// Byte and halfword writes merge into the low bytes of the register; word and doubleword
/// writes replace it (a 64-bit write to a 32-bit register truncates).
pub fn write_register(reg: &mut u32, size: AccessSize, value: u64) {
    *reg = match size {
        AccessSize::U8 => (*reg & !0xff) | ((value as u32) & 0xff),
        AccessSize::U16 => (*reg & !0xffff) | ((value as u32) & 0xffff),
        AccessSize::U32 | AccessSize::U64 => value as u32,
    };
}

/// One registered device range.
struct MmioRegion {
    base: u64,
    len: u64,
    device: RefCell<Box<dyn MmioDevice>>,
}

impl MmioRegion {
    fn end(&self) -> u64 {
        // Validated at registration time.
        self.base + self.len
    }

    fn covers(&self, addr: u64, len: u64) -> bool {
        addr >= self.base && addr - self.base + len <= self.len
    }
}

impl fmt::Debug for MmioRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MmioRegion")
            .field("base", &format_args!("{:#x}", self.base))
            .field("len", &format_args!("{:#x}", self.len))
            .field("device", &self.device.borrow().name())
            .finish()
    }
}

/// A set of memory-mapped devices.
#[derive(Default)]
pub struct MmioBus {
    regions: Vec<MmioRegion>,
}

impl MmioBus {
    /// Create an empty bus.
    pub const fn new() -> Self {
        MmioBus {
            regions: Vec::new(),
        }
    }

    /// Register `device` for the address range `[base, base + len)`.
    ///
    /// Fails on a zero length, overflowing range or an overlap with an existing device.
    pub fn register(
        &mut self,
        base: u64,
        len: u64,
        device: Box<dyn MmioDevice>,
    ) -> Result<(), MmioError> {
        if len == 0 {
            return Err(MmioError::new(base, MmioErrorKind::BadSize));
        }
        let end = base
            .checked_add(len)
            .ok_or_else(|| MmioError::new(base, MmioErrorKind::BadAddress))?;
        for region in &self.regions {
            if base < region.end() && region.base < end {
                return Err(MmioError::new(base, MmioErrorKind::Overlap));
            }
        }
        self.regions.push(MmioRegion {
            base,
            len,
            device: RefCell::new(device),
        });
        Ok(())
    }

    /// Number of registered devices.
    pub fn len(&self) -> usize {
        self.regions.len()
    }

    /// Whether no device is registered.
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// Whether one registered range fully covers `[addr, addr + len)`.
    pub fn contains(&self, addr: u64, len: u64) -> bool {
        self.regions.iter().any(|region| region.covers(addr, len))
    }

    fn find(&self, addr: u64, len: u64) -> Option<&MmioRegion> {
        self.regions.iter().find(|region| region.covers(addr, len))
    }

    /// Dispatch a read. The device sees an offset relative to its registered base.
    pub fn read(&self, addr: u64, size: AccessSize) -> Result<u64, MmioError> {
        if !size.is_aligned(addr) {
            return Err(MmioError::new(addr, MmioErrorKind::Misaligned));
        }
        let region = self
            .find(addr, size.bytes())
            .ok_or_else(|| MmioError::new(addr, MmioErrorKind::Unmapped))?;
        Ok(region.device.borrow_mut().read(addr - region.base, size))
    }

    /// Dispatch a write. The device sees an offset relative to its registered base.
    pub fn write(&self, addr: u64, size: AccessSize, value: u64) -> Result<(), MmioError> {
        if !size.is_aligned(addr) {
            return Err(MmioError::new(addr, MmioErrorKind::Misaligned));
        }
        let region = self
            .find(addr, size.bytes())
            .ok_or_else(|| MmioError::new(addr, MmioErrorKind::Unmapped))?;
        region
            .device
            .borrow_mut()
            .write(addr - region.base, size, value);
        Ok(())
    }

    /// Typed mutable access to the device registered at exactly `base`.
    ///
    /// Returns `None` if no device is registered there or it is of another type.
    pub fn device_mut<T: MmioDevice + 'static>(&mut self, base: u64) -> Option<&mut T> {
        self.regions
            .iter_mut()
            .find(|region| region.base == base)
            .and_then(|region| region.device.get_mut().as_any_mut().downcast_mut::<T>())
    }

    /// Typed shared access to the device registered at exactly `base`.
    pub fn with_device<T: MmioDevice + 'static, R>(
        &self,
        base: u64,
        f: impl FnOnce(&T) -> R,
    ) -> Option<R> {
        self.regions
            .iter()
            .find(|region| region.base == base)
            .and_then(|region| region.device.borrow().as_any().downcast_ref::<T>().map(f))
    }
}

impl fmt::Debug for MmioBus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.regions.iter()).finish()
    }
}

/// A read-as-zero, write-ignored device for machine ranges that are reserved but not modelled.
#[derive(Clone, Copy, Debug, Default)]
pub struct Placeholder {
    name: &'static str,
}

impl Placeholder {
    /// Create a placeholder device with a diagnostic name.
    pub const fn new(name: &'static str) -> Self {
        Placeholder { name }
    }
}

impl MmioDevice for Placeholder {
    fn name(&self) -> &'static str {
        self.name
    }

    fn read(&mut self, _offset: u64, _size: AccessSize) -> u64 {
        0
    }

    fn write(&mut self, _offset: u64, _size: AccessSize, _value: u64) {}

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;

    #[derive(Debug, Default)]
    struct Probe {
        reads: u32,
        writes: u32,
        last: u64,
    }

    impl MmioDevice for Probe {
        fn name(&self) -> &'static str {
            "probe"
        }

        fn read(&mut self, offset: u64, _size: AccessSize) -> u64 {
            self.reads += 1;
            0xaa00 + offset
        }

        fn write(&mut self, offset: u64, _size: AccessSize, value: u64) {
            self.writes += 1;
            self.last = (offset << 8) | value;
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    #[test]
    fn registers_and_dispatches_by_offset() {
        let mut bus = MmioBus::new();
        bus.register(0x1000, 0x100, Box::new(Probe::default()))
            .unwrap();
        assert_eq!(bus.read(0x1010, AccessSize::U32).unwrap(), 0xaa10);
        bus.write(0x1020, AccessSize::U32, 0x55).unwrap();
        bus.with_device::<Probe, _>(0x1000, |p| {
            assert_eq!(p.reads, 1);
            assert_eq!(p.writes, 1);
            assert_eq!(p.last, (0x20 << 8) | 0x55);
        })
        .unwrap();
        let probe = bus.device_mut::<Probe>(0x1000).unwrap();
        assert_eq!(probe.writes, 1);
    }

    #[test]
    fn unmapped_and_straddling_accesses_fault() {
        let mut bus = MmioBus::new();
        bus.register(0x1000, 0x10, Box::new(Placeholder::new("x")))
            .unwrap();
        assert_eq!(
            bus.read(0x2000, AccessSize::U32).unwrap_err().kind,
            MmioErrorKind::Unmapped
        );
        assert_eq!(
            bus.read(0x1010, AccessSize::U32).unwrap_err().kind,
            MmioErrorKind::Unmapped
        );
        assert_eq!(
            bus.write(0x1001, AccessSize::U32, 0).unwrap_err().kind,
            MmioErrorKind::Misaligned
        );
    }

    #[test]
    fn rejects_overlap_and_bad_ranges() {
        let mut bus = MmioBus::new();
        bus.register(0x1000, 0x100, Box::new(Placeholder::new("a")))
            .unwrap();
        assert_eq!(
            bus.register(0x1080, 0x100, Box::new(Placeholder::new("b")))
                .unwrap_err()
                .kind,
            MmioErrorKind::Overlap
        );
        assert_eq!(
            bus.register(0x2000, 0, Box::new(Placeholder::new("c")))
                .unwrap_err()
                .kind,
            MmioErrorKind::BadSize
        );
        assert_eq!(
            bus.register(u64::MAX, 2, Box::new(Placeholder::new("d")))
                .unwrap_err()
                .kind,
            MmioErrorKind::BadAddress
        );
    }

    #[test]
    fn placeholder_is_raz_wi() {
        let mut bus = MmioBus::new();
        bus.register(0x8000_0000, 0x1000, Box::new(Placeholder::new("gicd")))
            .unwrap();
        assert_eq!(bus.read(0x8000_0000, AccessSize::U32).unwrap(), 0);
        bus.write(0x8000_0004, AccessSize::U32, 0xffff_ffff)
            .unwrap();
        assert_eq!(bus.read(0x8000_0004, AccessSize::U32).unwrap(), 0);
    }

    #[test]
    fn register_width_helpers_merge_bytes() {
        let mut reg = 0x1122_3344u32;
        write_register(&mut reg, AccessSize::U8, 0xaa);
        assert_eq!(reg, 0x1122_33aa);
        write_register(&mut reg, AccessSize::U16, 0xbeef);
        assert_eq!(reg, 0x1122_beef);
        write_register(&mut reg, AccessSize::U32, 0x5566_7788);
        assert_eq!(reg, 0x5566_7788);
        assert_eq!(read_register(reg, AccessSize::U8), 0x88);
        assert_eq!(read_register(reg, AccessSize::U16), 0x7788);
        assert_eq!(read_register(reg, AccessSize::U32), 0x5566_7788);
        assert_eq!(read_register(reg, AccessSize::U64), 0x5566_7788);
    }
}
