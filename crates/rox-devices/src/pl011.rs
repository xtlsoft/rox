//! ARM PrimeCell PL011 UART.
//!
//! The model covers the register subset a bare-metal payload or an early console driver uses:
//! DR, FR, IBRD/FBRD, LCR_H, CR, IMSC, RIS, MIS and ICR, plus a software-fillable RX FIFO and
//! the PrimeCell identification registers.
//!
//! Transmit behaviour: a byte written to DR is appended to [`Pl011::output`] when the UART is
//! enabled (`CR.UARTEN`) and transmit is enabled (`CR.TXE`), matching the PL011's gating.
//! The transmit FIFO is modelled as infinitely fast, so `FR.TXFE` is always set and
//! `FR.TXFF`/`FR.BUSY` are always clear.
//!
//! Receive behaviour: [`Pl011::push_rx`] queues a host byte into the RX FIFO and raises
//! `RIS.RX`; reading DR pops the FIFO and updates `FR.RXFE`/`FR.RXFF`. The RX status is
//! level-like: it stays set while the FIFO is non-empty (the model treats any queued byte as
//! past the configured trigger level, so a single interactive keystroke does not have to wait
//! for the real receive-timeout timer) and is cleared when the FIFO empties. `CR.ICR` still
//! acknowledges the interrupt with W1C semantics. [`Pl011::irq_level`] reports whether the
//! device is asserting its interrupt line for the machine to forward to the GIC, gated by
//! `CR.UARTEN` and `IMSC`.

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::any::Any;

use crate::bus::{AccessSize, MmioDevice, read_register, write_register};

/// PL011 register offsets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u64)]
pub enum Pl011Register {
    /// Data register: writes transmit, reads pop the RX FIFO.
    Dr = 0x000,
    /// Receive status / error clear.
    Rsr = 0x004,
    /// Flag register.
    Fr = 0x018,
    /// IrDA low-power counter (unmodelled).
    Ilpr = 0x020,
    /// Integer baud-rate divisor.
    Ibrd = 0x024,
    /// Fractional baud-rate divisor.
    Fbrd = 0x028,
    /// Line control (word length, parity, stop bits, FIFO enable).
    LcrH = 0x02c,
    /// Control register (UART, TX, RX enables).
    Cr = 0x030,
    /// Interrupt FIFO level select.
    Ifls = 0x034,
    /// Interrupt mask set/clear.
    Imsc = 0x038,
    /// Raw interrupt status.
    Ris = 0x03c,
    /// Masked interrupt status.
    Mis = 0x040,
    /// Interrupt clear (write 1 to clear).
    Icr = 0x044,
    /// DMA control (unmodelled).
    Dmacr = 0x048,
}

impl Pl011Register {
    /// Byte offset of the register in the PL011 MMIO window.
    pub const fn offset(self) -> u64 {
        self as u64
    }
}

/// Transmit FIFO empty.
pub const FR_TXFE: u32 = 1 << 7;
/// Receive FIFO full.
pub const FR_RXFF: u32 = 1 << 6;
/// Transmit FIFO full.
pub const FR_TXFF: u32 = 1 << 5;
/// Receive FIFO empty.
pub const FR_RXFE: u32 = 1 << 4;
/// UART busy.
pub const FR_BUSY: u32 = 1 << 3;
/// UART enable.
pub const CR_UARTEN: u32 = 1 << 0;
/// Transmit enable.
pub const CR_TXE: u32 = 1 << 8;
/// Receive enable.
pub const CR_RXE: u32 = 1 << 9;
/// FIFO enable in LCR_H.
pub const LCR_FEN: u32 = 1 << 4;
/// Receive interrupt bit in RIS/IMSC/MIS/ICR.
pub const RIS_RX: u32 = 1 << 4;
/// Receive timeout interrupt bit.
pub const RIS_RT: u32 = 1 << 6;

const DEFAULT_RX_CAPACITY: usize = 16;

/// A PL011 UART with a console output sink and an RX FIFO.
#[derive(Clone, Debug)]
pub struct Pl011 {
    cr: u32,
    lcr_h: u32,
    ibrd: u32,
    fbrd: u32,
    ifls: u32,
    imsc: u32,
    ris: u32,
    dmacr: u32,
    rx: VecDeque<u8>,
    rx_capacity: usize,
    output: Vec<u8>,
    tx_writes: u64,
    cr_gate: bool,
}

impl Default for Pl011 {
    fn default() -> Self {
        Self::new()
    }
}

impl Pl011 {
    /// Create a UART with a 16-byte RX FIFO and no output.
    pub fn new() -> Self {
        Self::with_rx_capacity(DEFAULT_RX_CAPACITY)
    }

    /// Create a UART with the given RX FIFO depth (must be at least one byte).
    pub fn with_rx_capacity(capacity: usize) -> Self {
        Pl011 {
            cr: 0,
            lcr_h: 0,
            ibrd: 0,
            fbrd: 0,
            ifls: 0,
            imsc: 0,
            ris: 0,
            dmacr: 0,
            rx: VecDeque::with_capacity(capacity),
            rx_capacity: capacity.max(1),
            output: Vec::new(),
            tx_writes: 0,
            cr_gate: true,
        }
    }

    /// Create a console UART that transmits DR writes even before software enables CR.
    ///
    /// This matches the behaviour firmware and Linux earlycon rely on: the boot loader may
    /// leave the UART enabled, and an early console can write before the DR gate is set.
    pub fn new_console() -> Self {
        let mut uart = Self::new();
        uart.cr_gate = false;
        uart
    }

    /// Control whether DR writes are gated by `CR.UARTEN`/`CR.TXE`.
    pub fn set_cr_gate(&mut self, gate: bool) {
        self.cr_gate = gate;
    }

    /// Number of bytes software has written to DR (whether or not the UART was enabled).
    pub fn tx_writes(&self) -> u64 {
        self.tx_writes
    }

    /// Console bytes transmitted so far.
    pub fn output(&self) -> &[u8] {
        &self.output
    }

    /// Take the transmitted bytes, leaving the sink empty.
    pub fn take_output(&mut self) -> Vec<u8> {
        core::mem::take(&mut self.output)
    }

    /// Discard the transmitted bytes.
    pub fn clear_output(&mut self) {
        self.output.clear();
    }

    /// Push a byte into the RX FIFO. Returns `false` when the FIFO is full.
    ///
    /// This is the device-side input hook; the machine-level console API is
    /// `Machine::push_console_input`, which feeds this FIFO as the guest drains it.
    pub fn push_rx(&mut self, byte: u8) -> bool {
        if self.rx.len() >= self.rx_capacity {
            return false;
        }
        self.rx.push_back(byte);
        self.ris |= RIS_RX;
        true
    }

    /// Pop a byte from the RX FIFO, updating the RX status/interrupt level.
    pub fn pop_rx(&mut self) -> Option<u8> {
        let byte = self.rx.pop_front();
        self.update_rx_status();
        byte
    }

    /// Whether the UART is enabled and configured to receive (`CR.UARTEN|CR.RXE`).
    pub const fn rx_enabled(&self) -> bool {
        self.cr & (CR_UARTEN | CR_RXE) == (CR_UARTEN | CR_RXE)
    }

    /// Current level of the UART interrupt line (`RIS & IMSC` with the UART enabled).
    ///
    /// The machine samples this after each device poll and forwards it to the GIC as SPI 1.
    /// When the guest only polls DR (no `IMSC` enable) reads still make progress: the level is
    /// irrelevant to a polled receiver.
    pub const fn irq_level(&self) -> bool {
        self.cr & CR_UARTEN != 0 && self.masked_status() & (RIS_RX | RIS_RT) != 0
    }

    fn update_rx_status(&mut self) {
        if self.rx.is_empty() {
            self.ris &= !RIS_RX;
        } else {
            self.ris |= RIS_RX;
        }
    }

    /// Number of bytes currently in the RX FIFO.
    pub fn rx_len(&self) -> usize {
        self.rx.len()
    }

    /// Depth of the RX FIFO.
    pub fn rx_capacity(&self) -> usize {
        self.rx_capacity
    }

    /// Current flag register value.
    pub fn flags(&self) -> u32 {
        let mut fr = FR_TXFE;
        if self.rx.is_empty() {
            fr |= FR_RXFE;
        }
        if self.rx.len() >= self.rx_capacity {
            fr |= FR_RXFF;
        }
        fr
    }

    /// Current control register value.
    pub const fn cr(&self) -> u32 {
        self.cr
    }

    /// Current line control value.
    pub const fn lcr_h(&self) -> u32 {
        self.lcr_h
    }

    /// Masked interrupt status (`RIS & IMSC`).
    pub const fn masked_status(&self) -> u32 {
        self.ris & self.imsc
    }

    /// Raw interrupt status.
    pub const fn raw_status(&self) -> u32 {
        self.ris
    }

    fn transmit(&mut self, value: u64) {
        self.tx_writes = self.tx_writes.wrapping_add(1);
        if !self.cr_gate || self.cr & (CR_UARTEN | CR_TXE) == (CR_UARTEN | CR_TXE) {
            self.output.push(value as u8);
        }
    }

    fn id_register(offset: u64) -> Option<u32> {
        Some(match offset {
            0xfe0 => 0x11,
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

impl MmioDevice for Pl011 {
    fn name(&self) -> &'static str {
        "pl011"
    }

    fn read(&mut self, offset: u64, size: AccessSize) -> u64 {
        if let Some(id) = Self::id_register(offset) {
            return read_register(id, size);
        }
        match offset {
            x if x == Pl011Register::Dr.offset() => self.pop_rx().map(u64::from).unwrap_or(0),
            x if x == Pl011Register::Rsr.offset() => 0,
            x if x == Pl011Register::Fr.offset() => read_register(self.flags(), size),
            x if x == Pl011Register::Ilpr.offset() => 0,
            x if x == Pl011Register::Ibrd.offset() => read_register(self.ibrd, size),
            x if x == Pl011Register::Fbrd.offset() => read_register(self.fbrd, size),
            x if x == Pl011Register::LcrH.offset() => read_register(self.lcr_h, size),
            x if x == Pl011Register::Cr.offset() => read_register(self.cr, size),
            x if x == Pl011Register::Ifls.offset() => read_register(self.ifls, size),
            x if x == Pl011Register::Imsc.offset() => read_register(self.imsc, size),
            x if x == Pl011Register::Ris.offset() => read_register(self.ris, size),
            x if x == Pl011Register::Mis.offset() => read_register(self.masked_status(), size),
            x if x == Pl011Register::Icr.offset() => 0,
            x if x == Pl011Register::Dmacr.offset() => read_register(self.dmacr, size),
            _ => 0,
        }
    }

    fn write(&mut self, offset: u64, size: AccessSize, value: u64) {
        match offset {
            x if x == Pl011Register::Dr.offset() => self.transmit(value),
            x if x == Pl011Register::Ibrd.offset() => write_register(&mut self.ibrd, size, value),
            x if x == Pl011Register::Fbrd.offset() => write_register(&mut self.fbrd, size, value),
            x if x == Pl011Register::LcrH.offset() => write_register(&mut self.lcr_h, size, value),
            x if x == Pl011Register::Cr.offset() => write_register(&mut self.cr, size, value),
            x if x == Pl011Register::Ifls.offset() => write_register(&mut self.ifls, size, value),
            x if x == Pl011Register::Imsc.offset() => write_register(&mut self.imsc, size, value),
            x if x == Pl011Register::Icr.offset() => {
                let bits = (value as u32) & (size.mask() as u32);
                self.ris &= !bits;
                if bits & (RIS_RX | RIS_RT) != 0 {
                    // The RX condition is level-like: acknowledging while data is still
                    // queued does not silence the line, only draining does.
                    self.update_rx_status();
                }
            }
            x if x == Pl011Register::Dmacr.offset() => write_register(&mut self.dmacr, size, value),
            // RSR/ECR, FR, RIS, MIS and the ID registers are read-only or W1C handled above.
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
    use alloc::vec;

    fn enable(uart: &mut Pl011) {
        uart.write(
            Pl011Register::Cr.offset(),
            AccessSize::U32,
            (CR_UARTEN | CR_TXE | CR_RXE) as u64,
        );
    }

    #[test]
    fn transmits_only_when_enabled() {
        let mut uart = Pl011::new();
        uart.write(Pl011Register::Dr.offset(), AccessSize::U8, b'x' as u64);
        assert!(uart.output().is_empty());
        enable(&mut uart);
        for b in b"hello" {
            uart.write(Pl011Register::Dr.offset(), AccessSize::U8, *b as u64);
        }
        assert_eq!(uart.output(), b"hello");
        uart.clear_output();
        uart.write(
            Pl011Register::Cr.offset(),
            AccessSize::U32,
            (CR_UARTEN) as u64,
        );
        uart.write(Pl011Register::Dr.offset(), AccessSize::U8, b'!' as u64);
        assert!(uart.output().is_empty(), "TXE clear must suppress output");
        assert_eq!(uart.take_output(), Vec::<u8>::new());
    }

    #[test]
    fn flags_track_the_rx_fifo() {
        let mut uart = Pl011::with_rx_capacity(2);
        assert_ne!(uart.flags() & FR_TXFE, 0);
        assert_ne!(uart.flags() & FR_RXFE, 0);
        assert_eq!(uart.flags() & FR_TXFF, 0);
        assert!(uart.push_rx(0x41));
        assert_eq!(uart.flags() & FR_RXFE, 0);
        assert!(uart.push_rx(0x42));
        assert_ne!(uart.flags() & FR_RXFF, 0);
        assert!(!uart.push_rx(0x43));
        assert_eq!(uart.read(Pl011Register::Dr.offset(), AccessSize::U8), 0x41);
        assert_eq!(uart.read(Pl011Register::Dr.offset(), AccessSize::U32), 0x42);
        assert_eq!(uart.read(Pl011Register::Dr.offset(), AccessSize::U8), 0);
        assert_ne!(uart.flags() & FR_RXFE, 0);
    }

    #[test]
    fn divisors_and_line_control_round_trip() {
        let mut uart = Pl011::new();
        uart.write(Pl011Register::Ibrd.offset(), AccessSize::U32, 26);
        uart.write(Pl011Register::Fbrd.offset(), AccessSize::U32, 3);
        uart.write(Pl011Register::LcrH.offset(), AccessSize::U32, 0x70);
        assert_eq!(uart.read(Pl011Register::Ibrd.offset(), AccessSize::U32), 26);
        assert_eq!(uart.read(Pl011Register::Fbrd.offset(), AccessSize::U32), 3);
        assert_eq!(
            uart.read(Pl011Register::LcrH.offset(), AccessSize::U32),
            0x70
        );
        // A byte write merges into the low byte.
        uart.write(Pl011Register::Ibrd.offset(), AccessSize::U8, 7);
        assert_eq!(uart.read(Pl011Register::Ibrd.offset(), AccessSize::U32), 7);
    }

    #[test]
    fn interrupt_status_is_raw_masked_and_w1c() {
        let mut uart = Pl011::new();
        assert!(uart.push_rx(0x55));
        assert_ne!(
            uart.read(Pl011Register::Ris.offset(), AccessSize::U32) & RIS_RX as u64,
            0
        );
        assert_eq!(uart.read(Pl011Register::Mis.offset(), AccessSize::U32), 0);
        uart.write(Pl011Register::Imsc.offset(), AccessSize::U32, RIS_RX as u64);
        assert_ne!(
            uart.read(Pl011Register::Mis.offset(), AccessSize::U32) & RIS_RX as u64,
            0
        );
        // Acknowledging while the byte is still queued keeps the level condition; the byte
        // remains readable and the MIS bit stays set.
        uart.write(Pl011Register::Icr.offset(), AccessSize::U32, RIS_RX as u64);
        assert_ne!(
            uart.read(Pl011Register::Ris.offset(), AccessSize::U32) & RIS_RX as u64,
            0
        );
        assert_eq!(uart.read(Pl011Register::Dr.offset(), AccessSize::U8), 0x55);
        assert_eq!(uart.read(Pl011Register::Ris.offset(), AccessSize::U32), 0);
        assert_eq!(uart.read(Pl011Register::Mis.offset(), AccessSize::U32), 0);
    }

    #[test]
    fn irq_level_tracks_fifo_enable_and_mask() {
        let mut uart = Pl011::new();
        assert!(uart.push_rx(b'A'));
        assert!(!uart.irq_level(), "interrupts require CR.UARTEN");
        // Enabling RX alone does not assert; IMSC.RX is still zero.
        uart.write(
            Pl011Register::Cr.offset(),
            AccessSize::U32,
            (CR_UARTEN | CR_RXE) as u64,
        );
        assert!(!uart.irq_level());
        uart.write(Pl011Register::Imsc.offset(), AccessSize::U32, RIS_RX as u64);
        assert!(uart.irq_level());
        // Draining the last byte clears the level even before ICR is written.
        assert_eq!(
            uart.read(Pl011Register::Dr.offset(), AccessSize::U8),
            b'A' as u64
        );
        assert!(!uart.irq_level());
        assert_ne!(uart.flags() & FR_RXFE, 0);
        // A second byte re-arms the line, and an explicit ICR also acknowledges it.
        assert!(uart.push_rx(b'B'));
        assert!(uart.irq_level());
        uart.write(Pl011Register::Icr.offset(), AccessSize::U32, RIS_RX as u64);
        assert!(uart.irq_level(), "queued data keeps the level asserted");
        assert_eq!(
            uart.read(Pl011Register::Dr.offset(), AccessSize::U8),
            b'B' as u64
        );
        assert!(!uart.irq_level());
    }

    #[test]
    fn identification_registers_match_pl011() {
        let mut uart = Pl011::new();
        let ids: Vec<u64> = (0..8)
            .map(|i| uart.read(0xfe0 + i * 4, AccessSize::U32))
            .collect();
        assert_eq!(ids, vec![0x11, 0x10, 0x14, 0x00, 0x0d, 0xf0, 0x05, 0xb1]);
    }
}
