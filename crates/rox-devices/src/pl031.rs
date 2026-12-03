//! ARM PrimeCell PL031 real-time clock stub.
//!
//! The counter is settable by software and by the host ([`Pl031::set_counter`]), and reads of
//! DR return the current value. The match register, control, interrupt mask/status and the
//! PrimeCell ID registers are modelled; the alarm itself does not raise an interrupt yet.
//!
//! Reading DR has no side effects and the value is never cached by the bus, so a test can
//! change the counter between two reads and observe both values.

use core::any::Any;

use crate::bus::{AccessSize, MmioDevice, read_register, write_register};

/// PL031 register offsets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u64)]
pub enum Pl031Register {
    /// Data register: current counter value (read-only).
    Dr = 0x000,
    /// Match register.
    Mr = 0x004,
    /// Load register: writing it sets the counter.
    Lr = 0x008,
    /// Control register (bit 0 starts the counter).
    Cr = 0x00c,
    /// Interrupt mask set/clear.
    Imsc = 0x010,
    /// Raw interrupt status.
    Ris = 0x014,
    /// Masked interrupt status.
    Mis = 0x018,
    /// Interrupt clear (write 1 to clear).
    Icr = 0x01c,
}

impl Pl031Register {
    /// Byte offset of the register in the PL031 MMIO window.
    pub const fn offset(self) -> u64 {
        self as u64
    }
}

/// Counter-enable bit in CR.
pub const CR_RTC_EN: u32 = 1 << 0;
/// Match interrupt bit in RIS/IMSC/MIS/ICR.
pub const RIS_MATCH: u32 = 1 << 0;

/// A PL031 RTC stub with a settable counter.
#[derive(Clone, Debug, Default)]
pub struct Pl031 {
    counter: u32,
    match_value: u32,
    cr: u32,
    imsc: u32,
    ris: u32,
}

impl Pl031 {
    /// Create an RTC whose counter reads zero.
    pub const fn new() -> Self {
        Pl031 {
            counter: 0,
            match_value: 0,
            cr: 0,
            imsc: 0,
            ris: 0,
        }
    }

    /// Current counter value.
    pub const fn counter(&self) -> u32 {
        self.counter
    }

    /// Set the counter (the host-side equivalent of writing LR).
    pub fn set_counter(&mut self, value: u32) {
        self.counter = value;
        self.check_match();
    }

    /// Advance the counter by `delta` seconds, wrapping.
    pub fn advance(&mut self, delta: u32) {
        self.counter = self.counter.wrapping_add(delta);
        self.check_match();
    }

    /// Current control register.
    pub const fn cr(&self) -> u32 {
        self.cr
    }

    /// Masked interrupt status (`RIS & IMSC`).
    pub const fn masked_status(&self) -> u32 {
        self.ris & self.imsc
    }

    fn check_match(&mut self) {
        if self.counter == self.match_value {
            self.ris |= RIS_MATCH;
        }
    }

    fn id_register(offset: u64) -> Option<u32> {
        Some(match offset {
            0xfe0 => 0x31,
            0xfe4 => 0x10,
            0xfe8 => 0x14,
            0xfec => 0x00,
            0xff0 => 0x0d,
            0xff4 => 0xf0,
            0xff8 => 0x05,
            0xffc => 0xb1,
            _ => return None,
        })
    }
}

impl MmioDevice for Pl031 {
    fn name(&self) -> &'static str {
        "pl031"
    }

    fn read(&mut self, offset: u64, size: AccessSize) -> u64 {
        if let Some(id) = Self::id_register(offset) {
            return read_register(id, size);
        }
        match offset {
            x if x == Pl031Register::Dr.offset() => read_register(self.counter, size),
            x if x == Pl031Register::Mr.offset() => read_register(self.match_value, size),
            x if x == Pl031Register::Lr.offset() => 0,
            x if x == Pl031Register::Cr.offset() => read_register(self.cr, size),
            x if x == Pl031Register::Imsc.offset() => read_register(self.imsc, size),
            x if x == Pl031Register::Ris.offset() => read_register(self.ris, size),
            x if x == Pl031Register::Mis.offset() => read_register(self.masked_status(), size),
            x if x == Pl031Register::Icr.offset() => 0,
            _ => 0,
        }
    }

    fn write(&mut self, offset: u64, size: AccessSize, value: u64) {
        match offset {
            x if x == Pl031Register::Mr.offset() => {
                write_register(&mut self.match_value, size, value)
            }
            x if x == Pl031Register::Lr.offset() => {
                self.counter = value as u32;
                self.check_match();
            }
            x if x == Pl031Register::Cr.offset() => write_register(&mut self.cr, size, value),
            x if x == Pl031Register::Imsc.offset() => write_register(&mut self.imsc, size, value),
            x if x == Pl031Register::Icr.offset() => {
                let bits = (value as u32) & (size.mask() as u32);
                self.ris &= !bits;
            }
            // DR, LR (read) and RIS/MIS are read-only.
            _ => {}
        }
    }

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

    #[test]
    fn counter_is_settable_and_readable() {
        let mut rtc = Pl031::new();
        assert_eq!(rtc.read(Pl031Register::Dr.offset(), AccessSize::U32), 0);
        rtc.set_counter(1_700_000_000);
        assert_eq!(
            rtc.read(Pl031Register::Dr.offset(), AccessSize::U32),
            1_700_000_000
        );
        rtc.write(Pl031Register::Lr.offset(), AccessSize::U32, 42);
        assert_eq!(rtc.counter(), 42);
        rtc.advance(8);
        assert_eq!(rtc.counter(), 50);
        assert_eq!(rtc.read(Pl031Register::Dr.offset(), AccessSize::U8), 50);
    }

    #[test]
    fn match_status_is_raw_masked_and_w1c() {
        let mut rtc = Pl031::new();
        rtc.write(Pl031Register::Mr.offset(), AccessSize::U32, 100);
        rtc.write(Pl031Register::Imsc.offset(), AccessSize::U32, 1);
        rtc.set_counter(99);
        assert_eq!(rtc.read(Pl031Register::Ris.offset(), AccessSize::U32), 0);
        rtc.set_counter(100);
        assert_ne!(
            rtc.read(Pl031Register::Ris.offset(), AccessSize::U32) & RIS_MATCH as u64,
            0
        );
        assert_ne!(
            rtc.read(Pl031Register::Mis.offset(), AccessSize::U32) & RIS_MATCH as u64,
            0
        );
        rtc.write(Pl031Register::Icr.offset(), AccessSize::U32, 1);
        assert_eq!(rtc.read(Pl031Register::Ris.offset(), AccessSize::U32), 0);
        assert_eq!(rtc.read(Pl031Register::Mis.offset(), AccessSize::U32), 0);
    }

    #[test]
    fn control_and_id_registers() {
        let mut rtc = Pl031::new();
        rtc.write(
            Pl031Register::Cr.offset(),
            AccessSize::U32,
            CR_RTC_EN as u64,
        );
        assert_eq!(rtc.cr(), CR_RTC_EN);
        assert_eq!(rtc.read(0xfe0, AccessSize::U32), 0x31);
        assert_eq!(rtc.read(0xffc, AccessSize::U32), 0xb1);
    }
}
