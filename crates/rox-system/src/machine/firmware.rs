//! UEFI firmware boot: CFI flash at the reset vector, fw_cfg, and the firmware's device tree.
//!
//! [`Machine::boot_firmware`] maps the firmware code (`--bios`) and the variable store
//! (`--vars`) as CFI flash banks at QEMU `virt`'s addresses, registers the fw_cfg device,
//! places the machine's device tree at the start of RAM (where EDK2 ArmVirtQemu looks for it,
//! `PcdDeviceTreeInitialBaseAddress`) with the extra `cfi-flash` and `qemu,fw-cfg-mmio` nodes,
//! and resets the boot vCPU to EL1 at physical address 0 with the MMU off. The firmware then
//! loads the ACPI tables from fw_cfg (see [`crate::acpi_fw`]) and, when ACPI is in use, hides
//! the device tree from the OS, exactly as under QEMU.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::{BootError, Machine};
use crate::fdt::FdtWriter;
use crate::fw_cfg::{self, FwCfg};
use crate::memmap;
use crate::pflash::{FlashBank, Pflash};

/// Size of the `etc/ramfb` configuration record.
pub const RAMFB_CONFIG_LEN: usize = 28;

/// What a firmware boot loads.
#[derive(Clone, Debug, Default)]
pub struct FirmwareConfig {
    /// Firmware code image for flash bank 0 (for example EDK2's `QEMU_EFI.fd`).
    pub code: PathBuf,
    /// Variable store for flash bank 1, written back on every update. `None` gives a blank
    /// (erased) in-memory store.
    pub vars: Option<PathBuf>,
    /// Kernel for fw_cfg direct boot (`-kernel` through the firmware), raw bytes.
    pub kernel: Option<Vec<u8>>,
    /// Initrd for fw_cfg direct boot.
    pub initrd: Option<Vec<u8>>,
    /// Kernel command line for fw_cfg direct boot.
    pub cmdline: Option<String>,
    /// Offer a RAM framebuffer (`etc/ramfb`) the firmware's QemuRamfbDxe configures.
    pub ramfb: bool,
    /// Install the ACPI tables through fw_cfg (`etc/table-loader`). Without them EDK2 hands
    /// the OS the device tree instead.
    pub acpi: bool,
}

/// The framebuffer the guest configured through `etc/ramfb`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamfbConfig {
    /// Guest physical address of the first pixel.
    pub addr: u64,
    /// DRM fourcc of the pixel format (`XR24` = 32-bit xRGB little-endian).
    pub fourcc: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Bytes per line.
    pub stride: u32,
}

impl RamfbConfig {
    /// Decode the big-endian `etc/ramfb` record; `None` while it is unconfigured.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < RAMFB_CONFIG_LEN {
            return None;
        }
        let be32 = |at: usize| u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap());
        let config = RamfbConfig {
            addr: u64::from_be_bytes(bytes[0..8].try_into().unwrap()),
            fourcc: be32(8),
            width: be32(16),
            height: be32(20),
            stride: be32(24),
        };
        (config.addr != 0 && config.width != 0 && config.height != 0).then_some(config)
    }
}

/// Append child nodes to the root of an existing DTB.
///
/// `f` emits complete nodes into a fresh writer; their structure tokens are spliced in front
/// of the root's closing `FDT_END_NODE` and their property names are appended to the strings
/// block.
pub fn dtb_append_root_nodes(blob: &[u8], f: impl FnOnce(&mut FdtWriter)) -> Vec<u8> {
    let be32 = |b: &[u8], at: usize| u32::from_be_bytes(b[at..at + 4].try_into().unwrap());
    let mut extra = FdtWriter::new();
    extra.begin_node("");
    f(&mut extra);
    extra.end_node();
    let added = extra.finish(&[], 0);

    let (old_struct_off, old_strings_off) = (be32(blob, 8) as usize, be32(blob, 12) as usize);
    let (old_strings_len, old_struct_len) = (be32(blob, 32) as usize, be32(blob, 36) as usize);
    let old_struct = &blob[old_struct_off..old_struct_off + old_struct_len];
    let old_strings = &blob[old_strings_off..old_strings_off + old_strings_len];
    let (new_struct_off, new_strings_off) = (be32(&added, 8) as usize, be32(&added, 12) as usize);
    let (new_strings_len, new_struct_len) = (be32(&added, 32) as usize, be32(&added, 36) as usize);
    // Skip the wrapper root's BEGIN_NODE("") (8 bytes) and its END_NODE + END (8 bytes).
    let mut body = added[new_struct_off + 8..new_struct_off + new_struct_len - 8].to_vec();
    let new_strings = &added[new_strings_off..new_strings_off + new_strings_len];
    // Rebase every property's name offset onto the combined strings block.
    let mut at = 0;
    while at < body.len() {
        match be32(&body, at) {
            1 => {
                let name_end = body[at + 4..].iter().position(|&b| b == 0).unwrap();
                at += 4 + (name_end + 1).div_ceil(4) * 4;
            }
            3 => {
                let len = be32(&body, at + 4) as usize;
                let name = be32(&body, at + 8) + old_strings_len as u32;
                body[at + 8..at + 12].copy_from_slice(&name.to_be_bytes());
                at += 12 + len.div_ceil(4) * 4;
            }
            _ => at += 4,
        }
    }
    // The old structure ends with the root's END_NODE followed by END.
    let split = old_struct_len - 8;
    let mut structure = old_struct[..split].to_vec();
    structure.extend_from_slice(&body);
    structure.extend_from_slice(&old_struct[split..]);
    let mut strings = old_strings.to_vec();
    strings.extend_from_slice(new_strings);

    let rsv_off = be32(blob, 16) as usize;
    let rsvmap = &blob[rsv_off..old_struct_off];
    let struct_off = 40 + rsvmap.len();
    let strings_off = struct_off + structure.len();
    let total = strings_off + strings.len();
    let mut out = blob[..40].to_vec();
    out[4..8].copy_from_slice(&(total as u32).to_be_bytes());
    out[8..12].copy_from_slice(&(struct_off as u32).to_be_bytes());
    out[12..16].copy_from_slice(&(strings_off as u32).to_be_bytes());
    out[16..20].copy_from_slice(&40u32.to_be_bytes());
    out[32..36].copy_from_slice(&(strings.len() as u32).to_be_bytes());
    out[36..40].copy_from_slice(&(structure.len() as u32).to_be_bytes());
    out.extend_from_slice(rsvmap);
    out.extend_from_slice(&structure);
    out.extend_from_slice(&strings);
    out
}

/// The firmware-only device-tree nodes: both flash banks and fw_cfg (QEMU `virt` bindings).
pub fn firmware_nodes(w: &mut FdtWriter) {
    w.begin_node(&format!("flash@{:x}", memmap::FLASH0_BASE));
    w.property_str("compatible", "cfi-flash");
    w.property_u32(
        "reg",
        &[
            0,
            memmap::FLASH0_BASE as u32,
            0,
            memmap::FLASH_BANK_SIZE as u32,
            0,
            memmap::FLASH1_BASE as u32,
            0,
            memmap::FLASH_BANK_SIZE as u32,
        ],
    );
    w.property_u32("bank-width", &[4]);
    w.end_node();

    w.begin_node(&format!("fw-cfg@{:x}", memmap::FW_CFG_BASE));
    w.property_str("compatible", "qemu,fw-cfg-mmio");
    w.property_reg(memmap::FW_CFG_BASE, memmap::FW_CFG_SIZE);
    w.property_empty("dma-coherent");
    w.end_node();
}

/// Service a pending fw_cfg DMA descriptor. Returns whether one ran.
pub(super) fn poll_fw_cfg_now(memory: &crate::SystemMemory) -> bool {
    let ram = memory.ram();
    let mut bus = memory.bus();
    bus.device_mut::<FwCfg>(memmap::FW_CFG_BASE)
        .is_some_and(|cfg| cfg.run_dma(ram))
}

impl Machine {
    /// Boot UEFI firmware from flash (see the module docs).
    ///
    /// Call once, after attaching devices. The fw_cfg device carries the vCPU count, the
    /// optional direct-boot kernel/initrd/command line, the RAM framebuffer record and, with
    /// `config.acpi`, the ACPI tables and their table-loader script.
    pub fn boot_firmware(&mut self, config: &FirmwareConfig) -> Result<(), BootError> {
        let mut flash = Pflash::new();
        flash.add_bank(
            memmap::FLASH0_BASE,
            FlashBank::from_file(memmap::FLASH_BANK_SIZE, &config.code, false)?,
        );
        let vars = match &config.vars {
            Some(path) => FlashBank::from_file(memmap::FLASH_BANK_SIZE, path, true)?,
            None => FlashBank::from_bytes(memmap::FLASH_BANK_SIZE, &[], true),
        };
        flash.add_bank(memmap::FLASH1_BASE, vars);
        if !self.memory.set_flash(Arc::new(flash)) {
            return Err(BootError::Io(std::io::Error::other(
                "firmware flash is already mapped",
            )));
        }

        let mut cfg = FwCfg::new();
        cfg.add_u32(fw_cfg::FW_CFG_NB_CPUS, self.config.cpu_count);
        cfg.add_u32(fw_cfg::FW_CFG_MAX_CPUS, self.config.cpu_count);
        cfg.add_u32(fw_cfg::FW_CFG_SETUP_SIZE, 0);
        if let Some(kernel) = &config.kernel {
            cfg.add_u32(fw_cfg::FW_CFG_KERNEL_SIZE, kernel.len() as u32);
            cfg.add_item(fw_cfg::FW_CFG_KERNEL_DATA, kernel.clone());
            let initrd = config.initrd.clone().unwrap_or_default();
            cfg.add_u32(fw_cfg::FW_CFG_INITRD_SIZE, initrd.len() as u32);
            cfg.add_item(fw_cfg::FW_CFG_INITRD_DATA, initrd);
            let mut cmdline = config.cmdline.clone().unwrap_or_default().into_bytes();
            cmdline.push(0);
            cfg.add_u32(fw_cfg::FW_CFG_CMDLINE_SIZE, cmdline.len() as u32);
            cfg.add_item(fw_cfg::FW_CFG_CMDLINE_DATA, cmdline);
        }
        if config.ramfb {
            cfg.add_file("etc/ramfb", vec![0; RAMFB_CONFIG_LEN], true);
        }
        if config.acpi {
            let cpu_ids = (0..self.config.cpu_count)
                .map(|index| u64::from(self.config.cpu_affinity(index)))
                .collect();
            let tpm = self.tpm_attached();
            let tables =
                crate::acpi_fw::build(&crate::acpi_fw::FirmwareAcpiConfig { cpu_ids, tpm });
            cfg.add_file(crate::acpi_fw::TABLES_FILE, tables.tables, false);
            cfg.add_file(crate::acpi_fw::RSDP_FILE, tables.rsdp, false);
            cfg.add_file(crate::acpi_fw::LOADER_FILE, tables.loader, false);
        }
        let kick = cfg.kick_flag();
        self.memory
            .bus()
            .register(memmap::FW_CFG_BASE, memmap::FW_CFG_SIZE, Box::new(cfg))
            .map_err(|e| BootError::Io(std::io::Error::other(format!("fw_cfg: {e:?}"))))?;
        self.fw_cfg_kick = Some(kick);

        // The DTB sits at the start of RAM, where ArmVirtQemu expects it.
        self.boot_with_dtb(memmap::FLASH0_BASE, memmap::RAM_BASE, "", None)?;
        let blob = self.memory.ram().slice(memmap::RAM_BASE, {
            let mut header = [0u8; 8];
            self.memory.ram().read(memmap::RAM_BASE, &mut header)?;
            u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize
        })?;
        let blob = dtb_append_root_nodes(&blob, firmware_nodes);
        self.memory.ram().write(memmap::RAM_BASE, &blob)?;
        Ok(())
    }

    /// The RAM framebuffer the firmware or OS configured, if any.
    pub fn ramfb(&self) -> Option<RamfbConfig> {
        self.memory
            .bus()
            .with_device::<FwCfg, _>(memmap::FW_CFG_BASE, |cfg| {
                cfg.file("etc/ramfb").and_then(RamfbConfig::parse)
            })
            .flatten()
    }

    /// Run a pending fw_cfg DMA request (called after an instruction raised the kick).
    pub(super) fn poll_fw_cfg(&mut self) {
        if let Some(kick) = &self.fw_cfg_kick
            && kick.load(Ordering::Relaxed)
        {
            kick.store(false, Ordering::Relaxed);
            poll_fw_cfg_now(&self.memory);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appended_nodes_parse_with_rebased_names() {
        let base = crate::fdt::virt_dtb(memmap::RAM_BASE, 128 << 20, 0);
        let blob = dtb_append_root_nodes(&base, firmware_nodes);
        assert_eq!(&blob[0..4], &0xd00d_feedu32.to_be_bytes());
        let total = u32::from_be_bytes(blob[4..8].try_into().unwrap()) as usize;
        assert_eq!(total, blob.len());
        let text = String::from_utf8_lossy(&blob);
        assert!(text.contains("fw-cfg@9020000") && text.contains("qemu,fw-cfg-mmio"));
        assert!(text.contains("flash@0") && text.contains("cfi-flash"));
        // The appended "compatible" property must name the string "compatible".
        let strings_off = u32::from_be_bytes(blob[12..16].try_into().unwrap()) as usize;
        let struct_off = u32::from_be_bytes(blob[8..12].try_into().unwrap()) as usize;
        let needle = b"qemu,fw-cfg-mmio\0";
        let at = blob[struct_off..strings_off]
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap()
            + struct_off;
        let nameoff = u32::from_be_bytes(blob[at - 4..at].try_into().unwrap()) as usize;
        let name = &blob[strings_off + nameoff..];
        assert!(name.starts_with(b"compatible\0"));
        // The tree still ends with END_NODE, END.
        let struct_len = u32::from_be_bytes(blob[36..40].try_into().unwrap()) as usize;
        let tail = &blob[struct_off + struct_len - 8..struct_off + struct_len];
        assert_eq!(tail, &[0, 0, 0, 2, 0, 0, 0, 9]);
    }

    #[test]
    fn ramfb_record_parses_big_endian() {
        let mut rec = Vec::new();
        rec.extend_from_slice(&0x4800_0000u64.to_be_bytes());
        rec.extend_from_slice(&u32::from_le_bytes(*b"XR24").to_be_bytes());
        rec.extend_from_slice(&0u32.to_be_bytes());
        rec.extend_from_slice(&800u32.to_be_bytes());
        rec.extend_from_slice(&600u32.to_be_bytes());
        rec.extend_from_slice(&3200u32.to_be_bytes());
        let cfg = RamfbConfig::parse(&rec).unwrap();
        assert_eq!(
            (cfg.addr, cfg.width, cfg.height, cfg.stride),
            (0x4800_0000, 800, 600, 3200)
        );
        assert_eq!(RamfbConfig::parse(&[0; 28]), None);
    }
}
