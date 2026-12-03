//! CFI parallel NOR flash (Intel/Sharp command set), as QEMU's `cfi.pflash01`.
//!
//! The `virt` machine has two 64 MiB banks: the firmware code at `0x0000_0000` and the UEFI
//! variable store at `0x0400_0000` ([`crate::memmap::FLASH0_BASE`]/[`crate::memmap::FLASH1_BASE`]).
//! Each bank is 32 bits wide and built from two interleaved x16 chips, so a command written
//! as a 32-bit word carries the same command byte in each 16-bit half (EDK2's
//! `CREATE_DUAL_CMD`), and status/ID/CFI answers are replicated into both halves.
//!
//! The banks are not MMIO devices on the bus: [`crate::SystemMemory`] routes physical reads,
//! writes and instruction fetches in the flash window here, because EDK2 executes in place
//! from bank 0 (SEC and PEI) and reads variables with ordinary, possibly unaligned, loads.
//! In read-array mode a read returns the array bytes at any width and alignment; in the
//! command modes it returns the status register, the device ID or the CFI query table.
//!
//! Supported commands (per chip): `0xff` read array, `0x70` read status, `0x50` clear
//! status, `0x90` read identifier, `0x98` CFI query, `0x40`/`0x10` word program, `0xe8`
//! write-to-buffer + `0xd0` confirm, `0x20` + `0xd0` block erase and `0x60` + `0x01`/`0xd0`/`0x2f`
//! block lock/unlock (accepted, blocks are never locked). Operations complete instantly, so
//! status always reports ready (`SR.7`). A bank opened from a file writes every program and
//! erase back to that file (`--vars` persistence); a read-only bank ignores array changes.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;

/// Erase block size of each bank (QEMU `virt`: 256 KiB sectors).
pub const FLASH_SECTOR_SIZE: u64 = 256 * 1024;
/// Bank width in bytes (two interleaved x16 devices).
pub const FLASH_BANK_WIDTH: u64 = 4;
/// Intel manufacturer code reported by `0x90`.
const MANUFACTURER_ID: u16 = 0x89;
/// Device code reported by `0x90` (QEMU `virt` uses 0x18).
const DEVICE_ID: u16 = 0x18;
/// Status register: write state machine ready.
const SR_READY: u16 = 0x80;
/// Status register error bits (erase/program/VPP/lock); never set because nothing fails.
const SR_ERRORS: u16 = 0x3a;
/// Write-buffer size in bytes per bank (64 bytes per chip, as QEMU's 2 * 64).
const WRITE_BUFFER: u64 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    ReadArray,
    ReadStatus,
    ReadId,
    Query,
    /// After 0x40/0x10: the next write is the data word.
    Program,
    /// After 0xe8: the next write is the word count minus one.
    BufferCount,
    /// Collecting buffered words.
    BufferData {
        remaining: u32,
    },
    /// All words received: expect 0xd0.
    BufferConfirm,
    /// After 0x20: expect 0xd0 at the block address.
    Erase,
    /// After 0x60: expect 0x01 (lock), 0xd0 (unlock) or 0x2f (lock-down).
    Lock,
}

/// One flash bank: its array, command state and optional backing file.
#[derive(Debug)]
pub struct FlashBank {
    data: Vec<u8>,
    mode: Mode,
    status: u16,
    /// Buffered-program bytes, flushed on confirm: (offset, bytes).
    buffer: Vec<(u64, Vec<u8>)>,
    file: Option<File>,
    /// Length of the backing file; bytes past it live in memory only.
    file_len: u64,
    writable: bool,
    /// Programs and erases performed (diagnostics and tests).
    pub writes: u64,
}

impl FlashBank {
    /// A bank of `size` bytes holding `image` (padded with 0xff, the erased state).
    pub fn from_bytes(size: u64, image: &[u8], writable: bool) -> Self {
        let mut data = vec![0xffu8; size as usize];
        let len = image.len().min(data.len());
        data[..len].copy_from_slice(&image[..len]);
        FlashBank {
            data,
            mode: Mode::ReadArray,
            status: SR_READY,
            buffer: Vec::new(),
            file: None,
            file_len: 0,
            writable,
            writes: 0,
        }
    }

    /// A bank initialised from `path`. When `persist` is set the file is opened read-write
    /// and every program/erase is written back to it.
    pub fn from_file(size: u64, path: &Path, persist: bool) -> io::Result<Self> {
        let image = std::fs::read(path)?;
        if image.len() as u64 > size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{}: {} bytes does not fit a {} MiB flash bank",
                    path.display(),
                    image.len(),
                    size >> 20
                ),
            ));
        }
        let mut bank = FlashBank::from_bytes(size, &image, persist);
        if persist {
            bank.file = Some(std::fs::OpenOptions::new().write(true).open(path)?);
            bank.file_len = image.len() as u64;
        }
        Ok(bank)
    }

    /// Bank size in bytes.
    pub fn size(&self) -> u64 {
        self.data.len() as u64
    }

    /// The array contents.
    pub fn contents(&self) -> &[u8] {
        &self.data
    }

    /// Whether the bank is in read-array mode (reads return array data).
    pub fn in_array_mode(&self) -> bool {
        self.mode == Mode::ReadArray
    }

    fn dual(value: u16, len: usize) -> u64 {
        let pair = u64::from(value) | (u64::from(value) << 16);
        let wide = pair | (pair << 32);
        if len >= 8 {
            wide
        } else {
            wide & ((1u64 << (len * 8)) - 1)
        }
    }

    /// Read `buf.len()` bytes at bank offset `offset`.
    pub fn read(&mut self, offset: u64, buf: &mut [u8]) {
        let value = match self.mode {
            Mode::ReadArray => {
                let start = offset as usize;
                let end = (start + buf.len()).min(self.data.len());
                let n = end.saturating_sub(start);
                buf[..n].copy_from_slice(&self.data[start..end]);
                buf[n..].fill(0xff);
                return;
            }
            Mode::ReadId => {
                // Per-chip word address: one bank word per chip word.
                let index = offset / FLASH_BANK_WIDTH;
                let answer = match index & 0xff {
                    0 => MANUFACTURER_ID,
                    1 => DEVICE_ID,
                    _ => 0, // block lock status: unlocked
                };
                Self::dual(answer, buf.len())
            }
            Mode::Query => Self::dual(self.cfi(offset / FLASH_BANK_WIDTH), buf.len()),
            // Status (also during the multi-cycle commands, which is what QEMU returns).
            _ => Self::dual(self.status, buf.len()),
        };
        let bytes = value.to_le_bytes();
        let n = buf.len().min(8);
        buf[..n].copy_from_slice(&bytes[..n]);
    }

    /// One CFI query word for one chip (x16 device, 32 MiB, 128 KiB blocks per chip).
    fn cfi(&self, index: u64) -> u16 {
        let chip_size = self.size() / 2;
        let chip_block = FLASH_SECTOR_SIZE / 2;
        let blocks = self.size() / FLASH_SECTOR_SIZE;
        match index {
            0x10 => u16::from(b'Q'),
            0x11 => u16::from(b'R'),
            0x12 => u16::from(b'Y'),
            0x13 => 0x01, // primary command set: Intel/Sharp extended
            0x14 => 0x00,
            0x15 => 0x31, // primary extended table at 0x31
            0x16 => 0x00,
            0x1b => 0x45, // Vcc min 4.5 V
            0x1c => 0x55, // Vcc max 5.5 V
            0x1f => 0x07, // typical word program 128 us
            0x20 => 0x07, // typical buffer write 128 us
            0x21 => 0x0a, // typical block erase 1 s
            0x23 => 0x04,
            0x24 => 0x04,
            0x25 => 0x04,
            0x27 => chip_size.trailing_zeros() as u16,
            0x28 => 0x01, // x16 interface
            0x29 => 0x00,
            0x2a => (WRITE_BUFFER / 2).trailing_zeros() as u16,
            0x2b => 0x00,
            0x2c => 0x01, // one erase-block region
            0x2d => ((blocks - 1) & 0xff) as u16,
            0x2e => ((blocks - 1) >> 8) as u16,
            0x2f => ((chip_block >> 8) & 0xff) as u16,
            0x30 => ((chip_block >> 16) & 0xff) as u16,
            0x31 => u16::from(b'P'),
            0x32 => u16::from(b'R'),
            0x33 => u16::from(b'I'),
            0x34 => u16::from(b'1'),
            0x35 => u16::from(b'0'),
            _ => 0,
        }
    }

    fn store(&mut self, offset: u64, bytes: &[u8]) {
        if !self.writable {
            return;
        }
        let start = offset as usize;
        let end = (start + bytes.len()).min(self.data.len());
        if start >= end {
            return;
        }
        self.data[start..end].copy_from_slice(&bytes[..end - start]);
        self.writes += 1;
        self.persist(offset, (end - start) as u64);
    }

    fn persist(&mut self, offset: u64, len: u64) {
        let Some(file) = self.file.as_ref() else {
            return;
        };
        let end = (offset + len).min(self.file_len);
        if offset >= end {
            return;
        }
        let bytes = &self.data[offset as usize..end as usize];
        // A failed write-back cannot be reported to the guest (the status register has no
        // "host I/O error"); the in-memory array stays authoritative for this run.
        let _ = file.write_all_at(bytes, offset);
    }

    fn erase(&mut self, offset: u64) {
        if !self.writable {
            return;
        }
        let start = offset & !(FLASH_SECTOR_SIZE - 1);
        if start >= self.size() {
            return;
        }
        let end = (start + FLASH_SECTOR_SIZE).min(self.size());
        self.data[start as usize..end as usize].fill(0xff);
        self.writes += 1;
        self.persist(start, end - start);
    }

    /// Write `bytes` (1, 2, 4 or 8 of them) at bank offset `offset`.
    pub fn write(&mut self, offset: u64, bytes: &[u8]) {
        let mut raw = [0u8; 8];
        let n = bytes.len().min(8);
        raw[..n].copy_from_slice(&bytes[..n]);
        let value = u64::from_le_bytes(raw);
        let cmd = (value & 0xff) as u8;
        match self.mode {
            Mode::Program => {
                self.store(offset, bytes);
                self.mode = Mode::ReadStatus;
            }
            Mode::BufferCount => {
                let words = (value & 0xffff) as u32 + 1;
                if u64::from(words) * FLASH_BANK_WIDTH > WRITE_BUFFER * 2 {
                    self.status |= 0x30; // command sequence error
                    self.mode = Mode::ReadStatus;
                } else {
                    self.buffer.clear();
                    self.mode = Mode::BufferData { remaining: words };
                }
            }
            Mode::BufferData { remaining } => {
                self.buffer.push((offset, bytes.to_vec()));
                self.mode = if remaining <= 1 {
                    Mode::BufferConfirm
                } else {
                    Mode::BufferData {
                        remaining: remaining - 1,
                    }
                };
            }
            Mode::BufferConfirm => {
                if cmd == 0xd0 {
                    for (offset, data) in core::mem::take(&mut self.buffer) {
                        self.store(offset, &data);
                    }
                } else {
                    self.buffer.clear();
                    self.status |= 0x30;
                }
                self.mode = Mode::ReadStatus;
            }
            Mode::Erase => {
                if cmd == 0xd0 {
                    self.erase(offset);
                } else {
                    self.status |= 0x30;
                }
                self.mode = Mode::ReadStatus;
            }
            Mode::Lock => {
                // 0x01 lock, 0xd0 unlock, 0x2f lock-down: blocks are always writable.
                if !matches!(cmd, 0x01 | 0xd0 | 0x2f) {
                    self.status |= 0x30;
                }
                self.mode = Mode::ReadStatus;
            }
            Mode::ReadArray | Mode::ReadStatus | Mode::ReadId | Mode::Query => match cmd {
                0xff | 0x00 | 0xf0 => self.mode = Mode::ReadArray,
                0x70 => self.mode = Mode::ReadStatus,
                0x50 => self.status &= !SR_ERRORS,
                0x90 => self.mode = Mode::ReadId,
                0x98 => self.mode = Mode::Query,
                0x40 | 0x10 => self.mode = Mode::Program,
                0xe8 => self.mode = Mode::BufferCount,
                0x20 => self.mode = Mode::Erase,
                0x60 => self.mode = Mode::Lock,
                // Program/erase suspend and resume: operations are instantaneous.
                0xb0 | 0xd0 => {}
                _ => {
                    // Unknown command: QEMU drops back to read-array mode.
                    self.mode = Mode::ReadArray;
                }
            },
        }
    }
}

/// The machine's flash banks, each at a fixed physical base.
#[derive(Debug, Default)]
pub struct Pflash {
    banks: Vec<(u64, u64, Mutex<FlashBank>)>,
}

impl Pflash {
    /// No banks.
    pub const fn new() -> Self {
        Pflash { banks: Vec::new() }
    }

    /// Add a bank at physical `base`.
    pub fn add_bank(&mut self, base: u64, bank: FlashBank) {
        self.banks.push((base, bank.size(), Mutex::new(bank)));
    }

    fn find(&self, pa: u64, len: u64) -> Option<(u64, &Mutex<FlashBank>)> {
        self.banks.iter().find_map(|(base, size, bank)| {
            (pa >= *base && pa - *base + len <= *size).then_some((pa - *base, bank))
        })
    }

    /// Whether `[pa, pa + len)` lies inside one bank.
    pub fn contains(&self, pa: u64, len: u64) -> bool {
        self.find(pa, len).is_some()
    }

    /// Physical read; `None` when the range is not flash.
    pub fn read(&self, pa: u64, buf: &mut [u8]) -> Option<()> {
        let (offset, bank) = self.find(pa, buf.len() as u64)?;
        bank.lock().unwrap().read(offset, buf);
        Some(())
    }

    /// Physical write; `None` when the range is not flash.
    pub fn write(&self, pa: u64, bytes: &[u8]) -> Option<()> {
        let (offset, bank) = self.find(pa, bytes.len() as u64)?;
        bank.lock().unwrap().write(offset, bytes);
        Some(())
    }

    /// Run `f` on the bank based at `base`.
    pub fn with_bank<R>(&self, base: u64, f: impl FnOnce(&mut FlashBank) -> R) -> Option<R> {
        self.banks
            .iter()
            .find(|(b, _, _)| *b == base)
            .map(|(_, _, bank)| f(&mut bank.lock().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: u64 = 4 * FLASH_SECTOR_SIZE;

    fn dual(cmd: u32) -> [u8; 4] {
        (cmd | (cmd << 16)).to_le_bytes()
    }

    fn read32(bank: &mut FlashBank, offset: u64) -> u32 {
        let mut b = [0u8; 4];
        bank.read(offset, &mut b);
        u32::from_le_bytes(b)
    }

    #[test]
    fn array_reads_any_width_and_alignment() {
        let mut bank = FlashBank::from_bytes(SIZE, &[1, 2, 3, 4, 5, 6, 7, 8, 9], false);
        let mut b = [0u8; 3];
        bank.read(1, &mut b);
        assert_eq!(b, [2, 3, 4]);
        let mut b = [0u8; 8];
        bank.read(5, &mut b);
        assert_eq!(b, [6, 7, 8, 9, 0xff, 0xff, 0xff, 0xff]);
    }

    #[test]
    fn status_id_and_cfi_are_replicated_per_chip() {
        let mut bank = FlashBank::from_bytes(SIZE, &[], true);
        bank.write(0, &dual(0x70));
        assert_eq!(read32(&mut bank, 0x1234), 0x0080_0080);
        bank.write(0, &dual(0x90));
        assert_eq!(read32(&mut bank, 0), 0x0089_0089);
        assert_eq!(read32(&mut bank, 4), 0x0018_0018);
        assert_eq!(read32(&mut bank, 8), 0); // unlocked
        bank.write(0, &dual(0x98));
        let qry: Vec<u8> = (0x10..0x13)
            .map(|i| read32(&mut bank, i * 4) as u8)
            .collect();
        assert_eq!(qry, b"QRY");
        // 32 MiB per chip for a 64 MiB bank; here 512 KiB per chip.
        assert_eq!(read32(&mut bank, 0x27 * 4) & 0xffff, 19);
        bank.write(0, &dual(0xff));
        assert_eq!(read32(&mut bank, 0), 0xffff_ffff);
    }

    #[test]
    fn word_program_then_block_erase() {
        let mut bank = FlashBank::from_bytes(SIZE, &[], true);
        bank.write(0x40_000, &dual(0x40));
        bank.write(0x40_010, &0xdead_beefu32.to_le_bytes());
        assert_eq!(
            read32(&mut bank, 0) & 0x80,
            0x80,
            "status mode after program"
        );
        bank.write(0, &dual(0xff));
        assert_eq!(read32(&mut bank, 0x40_010), 0xdead_beef);
        // Erase the second sector (any address inside it).
        bank.write(0x40_100, &dual(0x20));
        bank.write(0x40_100, &dual(0xd0));
        bank.write(0, &dual(0xff));
        assert_eq!(read32(&mut bank, 0x40_010), 0xffff_ffff);
        assert_eq!(bank.writes, 2);
    }

    #[test]
    fn buffered_program_writes_all_words_on_confirm() {
        let mut bank = FlashBank::from_bytes(SIZE, &[], true);
        bank.write(0x100, &dual(0xe8));
        assert_eq!(read32(&mut bank, 0x100) & 0x80, 0x80, "buffer available");
        bank.write(0x100, &dual(3)); // four words
        for i in 0..4u32 {
            bank.write(0x100 + u64::from(i) * 4, &(0x1111_0000 + i).to_le_bytes());
        }
        // Nothing lands before the confirm.
        assert_eq!(bank.contents()[0x100], 0xff);
        bank.write(0x100, &dual(0xd0));
        bank.write(0, &dual(0xff));
        for i in 0..4u64 {
            assert_eq!(read32(&mut bank, 0x100 + i * 4), 0x1111_0000 + i as u32);
        }
    }

    #[test]
    fn unlock_sequence_and_clear_status() {
        let mut bank = FlashBank::from_bytes(SIZE, &[], true);
        bank.write(0, &dual(0x60));
        bank.write(0, &dual(0xd0));
        assert!(!bank.in_array_mode());
        bank.write(0, &dual(0x50));
        bank.write(0, &dual(0xff));
        assert!(bank.in_array_mode());
    }

    #[test]
    fn read_only_bank_ignores_program() {
        let mut bank = FlashBank::from_bytes(SIZE, &[0x12; 4], false);
        bank.write(0, &dual(0x40));
        bank.write(0, &[0, 0, 0, 0]);
        bank.write(0, &dual(0xff));
        assert_eq!(read32(&mut bank, 0), 0x1212_1212);
    }

    #[test]
    fn persistent_bank_writes_back_to_its_file() {
        let dir = std::env::temp_dir().join(format!("rox-pflash-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("vars.fd");
        std::fs::write(&path, vec![0xffu8; 2 * FLASH_SECTOR_SIZE as usize]).unwrap();
        {
            let mut bank = FlashBank::from_file(SIZE, &path, true).unwrap();
            bank.write(8, &dual(0x40));
            bank.write(8, &0x0102_0304u32.to_le_bytes());
            // Past the end of the file: kept in memory only, the file does not grow.
            bank.write(3 * FLASH_SECTOR_SIZE, &dual(0x40));
            bank.write(3 * FLASH_SECTOR_SIZE, &[0; 4]);
        }
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.len(), 2 * FLASH_SECTOR_SIZE as usize);
        assert_eq!(&bytes[8..12], &[4, 3, 2, 1]);
        let mut again = FlashBank::from_file(SIZE, &path, false).unwrap();
        assert_eq!(read32(&mut again, 8), 0x0102_0304);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn pflash_routes_by_physical_address() {
        let mut flash = Pflash::new();
        flash.add_bank(0, FlashBank::from_bytes(SIZE, &[0xaa; 16], false));
        flash.add_bank(0x0400_0000, FlashBank::from_bytes(SIZE, &[0xbb; 16], true));
        let mut b = [0u8; 2];
        flash.read(0x0400_0002, &mut b).unwrap();
        assert_eq!(b, [0xbb, 0xbb]);
        assert!(
            flash.read(SIZE - 1, &mut [0u8; 2]).is_none(),
            "crosses the bank end"
        );
        assert!(flash.contains(0, 4));
        assert!(!flash.contains(0x0900_0000, 4));
    }
}
