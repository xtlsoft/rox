//! ACPI table writer for the machine's GICv3/ITS and PCIe host bridge.
//!
//! rox's direct-kernel boot path describes the machine with a device tree. This module
//! provides the ACPI description of the same platform (an RSDP v2, an XSDT, a MADT with
//! GICC/GICD/GICR/GIC-ITS entries, an IORT with the ITS group and PCIe root complex, and an
//! MCFG allocation structure) so a UEFI/ACPI boot path can reuse the memory map without a
//! second source of truth.
//!
//! The tables are **opt-in**: generation is gated behind ROX_ACPI=1 ([acpi_requested])
//! and the direct-kernel path always uses the DTB built in [crate::fdt]. In particular, no
//! FADT/DSDT/GTDT/SPCR/PPTT tables are installed, so these tables describe the interrupt
//! and PCIe topology rather than a complete ACPI platform.
//!
//! # Why this cannot boot Linux on rox
//!
//! Linux 6.6 on arm64 cannot consume these tables from a direct `Image` boot, and handing
//! them over with a fabricated RSDP does not help:
//!
//! * the only RSDP discovery path on arm64 is the EFI configuration table
//!   (`drivers/acpi/osl.c: acpi_os_get_root_pointer`); arm64 selects neither
//!   `ACPI_LEGACY_TABLES_LOOKUP` nor `acpi_arch_get_root_pointer`), so a machine without
//!   EFI firmware has to force the RSDP in with the `acpi_rsdp=` early parameter (a
//!   `CONFIG_KEXEC` backdoor);
//! * even then, `acpi_early_init()` sets `acpi_permanent_mmap` and reallocates the root
//!   table through `acpi_os_ioremap()`, which in `arch/arm64/kernel/acpi.c` starts with
//!   `WARN_ON_ONCE(!efi_enabled(EFI_MEMMAP)); return NULL;`. A direct boot has no EFI
//!   memory map (`efi: UEFI not found.`), so the table mapping fails and the namespace
//!   load reports `AE_NO_ACPI_TABLES`;
//! * no ACPI namespace means no ACPI devices at all: no PL011 console, no PCIe root
//!   bridge, no ITS, hence no PCIe/MSI-X "via ACPI". A probe with the complete table set
//!   (the ones here plus FADT, GTDT and DSDT) reaches userspace only as a console-less
//!   init that reports `/sys/bus/acpi/devices` has zero entries.
//!
//! [crate::machine::Machine::boot_image] therefore keeps the device tree, and ROX_ACPI
//! only opts the table bytes in. `tests/system/ACPI-BOOT.md` records the full transcript
//! and kernel references, and the ignored
//! `machine::tests::linux_acpi_boot_probe_documents_the_efi_blocker` test reproduces the
//! blocker under a 180 s wall bound.

use alloc::vec::Vec;
use std::ffi::OsStr;

use crate::memmap;

/// ACPI MCFG signature.
pub const MCFG_SIGNATURE: [u8; 4] = *b"MCFG";
/// ACPI MADT signature.
pub const MADT_SIGNATURE: [u8; 4] = *b"APIC";
/// ACPI IORT signature.
pub const IORT_SIGNATURE: [u8; 4] = *b"IORT";
/// ACPI XSDT signature.
pub const XSDT_SIGNATURE: [u8; 4] = *b"XSDT";
/// ACPI RSDP signature.
pub const RSDP_SIGNATURE: [u8; 8] = *b"RSD PTR ";
/// Environment variable that opts the ACPI table generation in.
pub const ACPI_ENV: &str = "ROX_ACPI";

const TABLE_HEADER_LEN: usize = 36;
const RSDP_LEN: usize = 36;
const MCFG_HEADER_LEN: usize = 44;
const MCFG_ALLOCATION_LEN: usize = 16;
const MADT_HEADER_LEN: usize = 44;
const GICC_LEN: usize = 80;
const GICD_LEN: usize = 24;
const GICR_LEN: usize = 16;
const GITS_LEN: usize = 20;
const IORT_HEADER_LEN: usize = 48;
const IORT_ITS_GROUP_LEN: u16 = 24;
const IORT_ROOT_COMPLEX_LEN: u16 = 56;
const IORT_ROOT_MAPPING_OFFSET: u16 = 36;

fn set_checksum(table: &mut [u8]) {
    table[9] = 0;
    let sum = table.iter().fold(0u8, |sum, byte| sum.wrapping_add(*byte));
    table[9] = 0u8.wrapping_sub(sum);
}

pub(crate) fn set_rsdp_checksums(rsdp: &mut [u8; RSDP_LEN]) {
    rsdp[8] = 0;
    let sum = rsdp[..20]
        .iter()
        .fold(0u8, |sum, byte| sum.wrapping_add(*byte));
    rsdp[8] = 0u8.wrapping_sub(sum);
    rsdp[32] = 0;
    let sum = rsdp.iter().fold(0u8, |sum, byte| sum.wrapping_add(*byte));
    rsdp[32] = 0u8.wrapping_sub(sum);
}

pub(crate) fn push_table_header(
    buffer: &mut Vec<u8>,
    signature: [u8; 4],
    length: usize,
    revision: u8,
    oem_table_id: &[u8; 8],
) {
    buffer.extend_from_slice(&signature);
    buffer.extend_from_slice(&(length as u32).to_le_bytes());
    buffer.push(revision);
    buffer.push(0); // checksum, filled in by finish_table
    buffer.extend_from_slice(b"ROX   ");
    buffer.extend_from_slice(oem_table_id);
    buffer.extend_from_slice(&1u32.to_le_bytes()); // OEM revision
    buffer.extend_from_slice(b"ROX ");
    buffer.extend_from_slice(&1u32.to_le_bytes()); // creator revision
}

pub(crate) fn finish_table(table: &mut [u8]) {
    debug_assert!(table.len() >= TABLE_HEADER_LEN);
    debug_assert_eq!(
        u32::from_le_bytes(table[4..8].try_into().unwrap()) as usize,
        table.len()
    );
    set_checksum(table);
}

/// Physical addresses at which the caller places the generated tables.
///
/// The RSDP is not referenced by any table; the caller passes its address to the firmware.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcpiTableAddresses {
    /// Physical address of the XSDT.
    pub xsdt: u64,
    /// Physical address of the MADT.
    pub madt: u64,
    /// Physical address of the IORT.
    pub iort: u64,
    /// Physical address of the MCFG.
    pub mcfg: u64,
}

impl AcpiTableAddresses {
    /// Explicit addresses for the four tables that are cross-referenced.
    pub const fn new(xsdt: u64, madt: u64, iort: u64, mcfg: u64) -> Self {
        AcpiTableAddresses {
            xsdt,
            madt,
            iort,
            mcfg,
        }
    }

    /// A contiguous 4 KiB-per-table layout beginning at base.
    pub const fn contiguous(base: u64) -> Self {
        AcpiTableAddresses {
            xsdt: base,
            madt: base + 0x1000,
            iort: base + 0x2000,
            mcfg: base + 0x3000,
        }
    }

    /// The historical two-address form: the MADT and IORT are assumed to follow the MCFG.
    ///
    /// The legacy [PcieAcpiTables::new] constructor used to describe only the MCFG. Its
    /// callers pass an XSDT address and an MCFG address, so the two new tables are placed on
    /// the pages after the MCFG; callers that install the tables should use
    /// [AcpiTableAddresses::new] or [AcpiTableAddresses::contiguous].
    pub const fn legacy(xsdt: u64, mcfg: u64) -> Self {
        AcpiTableAddresses {
            xsdt,
            madt: mcfg + 0x1000,
            iort: mcfg + 0x2000,
            mcfg,
        }
    }
}

/// The GIC and PCIe topology described by the ACPI tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcpiPlatformConfig {
    /// MPIDR affinities of the vCPUs, in boot order. An empty list describes one CPU 0.
    pub cpu_ids: Vec<u64>,
    /// GICv3 distributor base.
    pub gicd_base: u64,
    /// GICv3 redistributor discovery-range base.
    pub gicr_base: u64,
    /// GICv3 redistributor discovery-range length.
    pub gicr_size: u64,
    /// GICv3 ITS control-window base.
    pub its_base: u64,
    /// GIC ITS identifier (the MADT translation ID and the IORT ITS-group entry).
    pub its_id: u32,
    /// PCIe ECAM window base.
    pub ecam_base: u64,
    /// PCIe ECAM window size; each MiB covers one bus.
    pub ecam_size: u64,
    /// PCI segment group of the ECAM window.
    pub pci_segment: u16,
}

impl Default for AcpiPlatformConfig {
    fn default() -> Self {
        AcpiPlatformConfig {
            cpu_ids: alloc::vec![0],
            gicd_base: memmap::GICD_BASE,
            gicr_base: memmap::GICR_BASE,
            gicr_size: memmap::GICR_SIZE,
            its_base: memmap::GICITS_BASE,
            its_id: 0,
            ecam_base: memmap::PCI_ECAM_BASE,
            ecam_size: memmap::PCI_ECAM_SIZE,
            pci_segment: 0,
        }
    }
}

/// The ACPI tables that describe the machine's interrupt controller and PCIe host bridge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PcieAcpiTables {
    /// Physical addresses the tables claim for themselves.
    pub addresses: AcpiTableAddresses,
    /// Root System Description Pointer (ACPI 2.0, 36 bytes).
    pub rsdp: Vec<u8>,
    /// Extended System Description Table pointing at the MADT, IORT and MCFG.
    pub xsdt: Vec<u8>,
    /// Multiple APIC Description Table (GICC/GICD/GICR/GIC-ITS).
    pub madt: Vec<u8>,
    /// I/O Remapping Table (ITS group and PCIe root complex).
    pub iort: Vec<u8>,
    /// PCI Express Memory-mapped Configuration space table.
    pub mcfg: Vec<u8>,
}

impl PcieAcpiTables {
    /// Build the tables with a single-CPU platform and the legacy address layout.
    ///
    /// This preserves the original two-address API. New callers should use
    /// [PcieAcpiTables::with_platform] so the MADT and IORT addresses are explicit.
    pub fn new(xsdt_address: u64, mcfg_address: u64) -> Self {
        Self::with_platform(
            AcpiTableAddresses::legacy(xsdt_address, mcfg_address),
            AcpiPlatformConfig::default(),
        )
    }

    /// Build the tables for one platform and one placement.
    pub fn with_platform(addresses: AcpiTableAddresses, platform: AcpiPlatformConfig) -> Self {
        let madt = build_madt(&platform);
        let iort = build_iort(&platform);
        let mcfg = build_mcfg(&platform);

        let xsdt_len = TABLE_HEADER_LEN + 3 * 8;
        let mut xsdt = Vec::with_capacity(xsdt_len);
        push_table_header(&mut xsdt, XSDT_SIGNATURE, xsdt_len, 1, b"ROXPCIE ");
        xsdt.extend_from_slice(&addresses.madt.to_le_bytes());
        xsdt.extend_from_slice(&addresses.iort.to_le_bytes());
        xsdt.extend_from_slice(&addresses.mcfg.to_le_bytes());
        finish_table(&mut xsdt);

        let mut rsdp = [0u8; RSDP_LEN];
        rsdp[..8].copy_from_slice(&RSDP_SIGNATURE);
        rsdp[9..15].copy_from_slice(b"ROX   ");
        rsdp[15] = 2; // ACPI 2.0 (XSDT present)
        // RsdtAddress stays zero: the XSDT is authoritative.
        rsdp[20..24].copy_from_slice(&(RSDP_LEN as u32).to_le_bytes());
        rsdp[24..32].copy_from_slice(&addresses.xsdt.to_le_bytes());
        set_rsdp_checksums(&mut rsdp);

        PcieAcpiTables {
            addresses,
            rsdp: rsdp.to_vec(),
            xsdt,
            madt,
            iort,
            mcfg,
        }
    }

    /// The physical address recorded in the MCFG allocation structure.
    pub fn ecam_base(&self) -> u64 {
        u64::from_le_bytes(self.mcfg[44..52].try_into().unwrap())
    }

    /// The first bus number recorded in the MCFG allocation structure.
    pub fn start_bus(&self) -> u8 {
        self.mcfg[54]
    }

    /// The last bus number recorded in the MCFG allocation structure.
    pub fn end_bus(&self) -> u8 {
        self.mcfg[55]
    }
}

pub(crate) fn build_madt(platform: &AcpiPlatformConfig) -> Vec<u8> {
    let fallback = [0u64];
    let cpus: &[u64] = if platform.cpu_ids.is_empty() {
        &fallback
    } else {
        &platform.cpu_ids
    };
    let length = MADT_HEADER_LEN + GICD_LEN + cpus.len() * GICC_LEN + GICR_LEN + GITS_LEN;
    let mut madt = Vec::with_capacity(length);
    push_table_header(&mut madt, MADT_SIGNATURE, length, 4, b"ROXAPIC ");
    madt.extend_from_slice(&0u32.to_le_bytes()); // local APIC address (GIC only)
    madt.extend_from_slice(&0u32.to_le_bytes()); // PC-AT compatibility flags

    // Generic Distributor.
    madt.push(0x0c);
    madt.push(GICD_LEN as u8);
    madt.extend_from_slice(&0u16.to_le_bytes()); // reserved
    madt.extend_from_slice(&0u32.to_le_bytes()); // GIC ID
    madt.extend_from_slice(&platform.gicd_base.to_le_bytes());
    madt.extend_from_slice(&0u32.to_le_bytes()); // global IRQ base
    madt.push(3); // GICv3
    madt.extend_from_slice(&[0u8; 3]);

    // One Generic Interrupt Controller CPU Interface per vCPU.
    for (index, mpidr) in cpus.iter().enumerate() {
        madt.push(0x0b);
        madt.push(GICC_LEN as u8);
        madt.extend_from_slice(&0u16.to_le_bytes()); // reserved
        madt.extend_from_slice(&(index as u32).to_le_bytes()); // CPU interface number
        madt.extend_from_slice(&(index as u32).to_le_bytes()); // ACPI processor UID
        madt.extend_from_slice(&1u32.to_le_bytes()); // enabled
        madt.extend_from_slice(&0u32.to_le_bytes()); // parking protocol version
        madt.extend_from_slice(&0u32.to_le_bytes()); // performance interrupt GSIV
        madt.extend_from_slice(&0u64.to_le_bytes()); // parked address
        madt.extend_from_slice(&0u64.to_le_bytes()); // GICv2 CPU interface base
        madt.extend_from_slice(&0u64.to_le_bytes()); // GICV
        madt.extend_from_slice(&0u64.to_le_bytes()); // GICH
        madt.extend_from_slice(&0u32.to_le_bytes()); // VGIC maintenance interrupt
        let gicr = platform
            .gicr_base
            .wrapping_add(index as u64 * crate::gic::GICR_FRAME_SIZE);
        madt.extend_from_slice(&gicr.to_le_bytes());
        madt.extend_from_slice(&mpidr.to_le_bytes());
        madt.push(0); // efficiency class
        madt.push(0); // reserved
        madt.extend_from_slice(&0u16.to_le_bytes()); // SPE overflow interrupt
    }

    // Generic Redistributor discovery range.
    madt.push(0x0e);
    madt.push(GICR_LEN as u8);
    madt.push(0); // flags
    madt.push(0); // reserved
    madt.extend_from_slice(&platform.gicr_base.to_le_bytes());
    madt.extend_from_slice(&(platform.gicr_size as u32).to_le_bytes());

    // Generic Translator (GIC ITS).
    madt.push(0x0f);
    madt.push(GITS_LEN as u8);
    madt.push(0); // flags
    madt.push(0); // reserved
    madt.extend_from_slice(&platform.its_id.to_le_bytes());
    madt.extend_from_slice(&platform.its_base.to_le_bytes());
    madt.extend_from_slice(&0u32.to_le_bytes()); // reserved

    finish_table(&mut madt);
    madt
}

pub(crate) fn build_iort(platform: &AcpiPlatformConfig) -> Vec<u8> {
    let its_group_offset = IORT_HEADER_LEN as u32;
    let root_complex_offset = its_group_offset + u32::from(IORT_ITS_GROUP_LEN);
    let length =
        IORT_HEADER_LEN + usize::from(IORT_ITS_GROUP_LEN) + usize::from(IORT_ROOT_COMPLEX_LEN);
    let mut iort = Vec::with_capacity(length);
    push_table_header(&mut iort, IORT_SIGNATURE, length, 3, b"ROXIORT ");
    iort.extend_from_slice(&2u32.to_le_bytes()); // node count
    iort.extend_from_slice(&(IORT_HEADER_LEN as u32).to_le_bytes()); // node offset
    iort.extend_from_slice(&0u32.to_le_bytes()); // reserved

    // ITS group: one GIC ITS with the identifier the MADT advertises.
    iort.push(0x00); // ITS group
    iort.extend_from_slice(&IORT_ITS_GROUP_LEN.to_le_bytes());
    iort.push(1); // revision
    iort.extend_from_slice(&0u32.to_le_bytes()); // identifier
    iort.extend_from_slice(&0u32.to_le_bytes()); // mapping count
    iort.extend_from_slice(&0u32.to_le_bytes()); // mapping offset
    iort.extend_from_slice(&1u32.to_le_bytes()); // ITS count
    iort.extend_from_slice(&platform.its_id.to_le_bytes());

    // PCIe root complex: identity map the 16-bit PCI requester ID space into the ITS.
    iort.push(0x02); // PCI root complex
    iort.extend_from_slice(&IORT_ROOT_COMPLEX_LEN.to_le_bytes());
    iort.push(3); // revision
    iort.extend_from_slice(&1u32.to_le_bytes()); // identifier
    iort.extend_from_slice(&1u32.to_le_bytes()); // one ID mapping
    iort.extend_from_slice(&u32::from(IORT_ROOT_MAPPING_OFFSET).to_le_bytes());
    // Memory access properties: fully coherent, no allocation hints, coherency and
    // attributes flags set (the same encoding QEMU emits).
    iort.extend_from_slice(&1u32.to_le_bytes()); // cache coherency: fully coherent
    iort.push(0); // allocation hints
    iort.extend_from_slice(&0u16.to_le_bytes()); // reserved
    iort.push(3); // memory flags: coherency + attributes
    iort.extend_from_slice(&0u32.to_le_bytes()); // no ATS/PRI forwarding
    iort.extend_from_slice(&u32::from(platform.pci_segment).to_le_bytes());
    iort.push(64); // 64-bit memory address size limit
    iort.extend_from_slice(&[0u8; 3]); // reserved
    iort.extend_from_slice(&0u32.to_le_bytes()); // input base (PCI RID 0)
    iort.extend_from_slice(&0xffffu32.to_le_bytes()); // all 16-bit requester IDs
    iort.extend_from_slice(&0u32.to_le_bytes()); // output base
    iort.extend_from_slice(&its_group_offset.to_le_bytes()); // output reference
    iort.extend_from_slice(&0u32.to_le_bytes()); // flags: range mapping

    debug_assert_eq!(
        root_complex_offset as usize + usize::from(IORT_ROOT_COMPLEX_LEN),
        iort.len()
    );
    finish_table(&mut iort);
    iort
}

pub(crate) fn build_mcfg(platform: &AcpiPlatformConfig) -> Vec<u8> {
    let bus_count = (platform.ecam_size / 0x10_0000).clamp(1, 256) as u16;
    let mut mcfg = Vec::with_capacity(MCFG_HEADER_LEN + MCFG_ALLOCATION_LEN);
    push_table_header(
        &mut mcfg,
        MCFG_SIGNATURE,
        MCFG_HEADER_LEN + MCFG_ALLOCATION_LEN,
        1,
        b"ROXPCIE ",
    );
    mcfg.extend_from_slice(&[0u8; 8]); // reserved
    mcfg.extend_from_slice(&platform.ecam_base.to_le_bytes());
    mcfg.extend_from_slice(&platform.pci_segment.to_le_bytes());
    mcfg.push(0); // start bus
    mcfg.push((bus_count - 1) as u8); // end bus
    mcfg.extend_from_slice(&[0u8; 4]); // reserved
    finish_table(&mut mcfg);
    mcfg
}

/// Build the ACPI description of the machine's PCIe ECAM window (legacy constructor).
pub fn pcie_acpi_tables(xsdt_address: u64, mcfg_address: u64) -> PcieAcpiTables {
    PcieAcpiTables::new(xsdt_address, mcfg_address)
}

/// Whether the ACPI tables were requested through ROX_ACPI.
///
/// 1, true, yes and on (case-insensitive) enable them; anything else, including an absent
/// variable, leaves the direct-kernel FDT path in charge. Linux cannot consume the tables
/// without EFI firmware (see the module docs), so this only gates table generation.
pub fn acpi_requested() -> bool {
    acpi_requested_from(std::env::var_os(ACPI_ENV).as_deref())
}

fn acpi_requested_from(value: Option<&OsStr>) -> bool {
    let Some(value) = value else {
        return false;
    };
    matches!(
        value.to_string_lossy().trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum_is_zero(bytes: &[u8]) -> bool {
        bytes.iter().fold(0u8, |sum, byte| sum.wrapping_add(*byte)) == 0
    }

    fn table(bytes: &[u8]) -> (u32, usize) {
        let length = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        (length, bytes.len())
    }

    #[test]
    fn mcfg_describes_the_ecam_window() {
        let tables = pcie_acpi_tables(0x0d00_0000, 0x0d00_1000);
        assert_eq!(&tables.mcfg[..4], &MCFG_SIGNATURE);
        assert_eq!(tables.ecam_base(), memmap::PCI_ECAM_BASE);
        assert_eq!(tables.start_bus(), 0);
        assert_eq!(tables.end_bus(), 0);
        assert!(sum_is_zero(&tables.mcfg));
        assert_eq!(
            u32::from_le_bytes(tables.mcfg[4..8].try_into().unwrap()) as usize,
            tables.mcfg.len()
        );
    }

    #[test]
    fn xsdt_points_at_madt_iort_and_mcfg_and_rsdp_points_at_xsdt() {
        let tables = pcie_acpi_tables(0x0d00_0000, 0x0d00_1000);
        assert_eq!(&tables.xsdt[..4], &XSDT_SIGNATURE);
        assert!(sum_is_zero(&tables.xsdt));
        assert_eq!(
            u64::from_le_bytes(tables.xsdt[36..44].try_into().unwrap()),
            tables.addresses.madt
        );
        assert_eq!(
            u64::from_le_bytes(tables.xsdt[44..52].try_into().unwrap()),
            tables.addresses.iort
        );
        assert_eq!(
            u64::from_le_bytes(tables.xsdt[52..60].try_into().unwrap()),
            0x0d00_1000
        );
        assert_eq!(&tables.rsdp[..8], &RSDP_SIGNATURE);
        assert_eq!(tables.rsdp[15], 2);
        assert_eq!(
            u64::from_le_bytes(tables.rsdp[24..32].try_into().unwrap()),
            0x0d00_0000
        );
        assert_eq!(
            u32::from_le_bytes(tables.rsdp[20..24].try_into().unwrap()),
            RSDP_LEN as u32
        );
        assert!(sum_is_zero(&tables.rsdp[..20]));
        assert!(sum_is_zero(&tables.rsdp));
        assert_eq!(table(&tables.xsdt).0 as usize, tables.xsdt.len());
        assert_eq!(table(&tables.madt).0 as usize, tables.madt.len());
        assert_eq!(table(&tables.iort).0 as usize, tables.iort.len());
    }

    #[test]
    fn madt_describes_every_cpu_the_distributor_redistributor_and_its() {
        let platform = AcpiPlatformConfig {
            cpu_ids: alloc::vec![0, 1, 2, 3],
            ..AcpiPlatformConfig::default()
        };
        let tables = PcieAcpiTables::with_platform(
            AcpiTableAddresses::contiguous(0x0d00_0000),
            platform.clone(),
        );
        assert_eq!(&tables.madt[..4], &MADT_SIGNATURE);
        assert!(sum_is_zero(&tables.madt));
        assert_eq!(
            u32::from_le_bytes(tables.madt[4..8].try_into().unwrap()) as usize,
            tables.madt.len()
        );
        assert_eq!(
            tables.madt.len(),
            MADT_HEADER_LEN + GICD_LEN + 4 * GICC_LEN + GICR_LEN + GITS_LEN
        );
        assert_eq!(tables.madt[8], 4); // revision

        let mut offset = MADT_HEADER_LEN;
        let mut giccs = 0;
        while offset < tables.madt.len() {
            let kind = tables.madt[offset];
            let length = u16::from_le_bytes(tables.madt[offset + 1..offset + 3].try_into().unwrap())
                as usize;
            assert!(length >= 2);
            assert!(offset + length <= tables.madt.len());
            match kind {
                0x0b => {
                    assert_eq!(length, GICC_LEN);
                    let cpu = giccs;
                    assert_eq!(
                        u32::from_le_bytes(tables.madt[offset + 4..offset + 8].try_into().unwrap()),
                        cpu
                    );
                    assert_eq!(
                        u32::from_le_bytes(
                            tables.madt[offset + 8..offset + 12].try_into().unwrap()
                        ),
                        cpu
                    );
                    assert_eq!(
                        u32::from_le_bytes(
                            tables.madt[offset + 12..offset + 16].try_into().unwrap()
                        ),
                        1
                    );
                    let gicr = u64::from_le_bytes(
                        tables.madt[offset + 60..offset + 68].try_into().unwrap(),
                    );
                    assert_eq!(
                        gicr,
                        platform.gicr_base + cpu as u64 * crate::gic::GICR_FRAME_SIZE
                    );
                    let mpidr = u64::from_le_bytes(
                        tables.madt[offset + 68..offset + 76].try_into().unwrap(),
                    );
                    assert_eq!(mpidr, u64::from(cpu));
                    giccs += 1;
                }
                0x0c => {
                    assert_eq!(length, GICD_LEN);
                    assert_eq!(
                        u64::from_le_bytes(
                            tables.madt[offset + 8..offset + 16].try_into().unwrap()
                        ),
                        platform.gicd_base
                    );
                    assert_eq!(tables.madt[offset + 20], 3);
                }
                0x0e => {
                    assert_eq!(length, GICR_LEN);
                    assert_eq!(
                        u64::from_le_bytes(
                            tables.madt[offset + 4..offset + 12].try_into().unwrap()
                        ),
                        platform.gicr_base
                    );
                    assert_eq!(
                        u32::from_le_bytes(
                            tables.madt[offset + 12..offset + 16].try_into().unwrap()
                        ) as u64,
                        platform.gicr_size
                    );
                }
                0x0f => {
                    assert_eq!(length, GITS_LEN);
                    assert_eq!(
                        u32::from_le_bytes(tables.madt[offset + 4..offset + 8].try_into().unwrap()),
                        platform.its_id
                    );
                    assert_eq!(
                        u64::from_le_bytes(
                            tables.madt[offset + 8..offset + 16].try_into().unwrap()
                        ),
                        platform.its_base
                    );
                }
                other => panic!("unexpected MADT subtable {other:#x}"),
            }
            offset += length;
        }
        assert_eq!(offset, tables.madt.len());
        assert_eq!(giccs, 4);
    }

    #[test]
    fn iort_maps_the_pci_requester_id_space_to_the_its_group() {
        let tables = pcie_acpi_tables(0x0d00_0000, 0x0d00_1000);
        assert_eq!(&tables.iort[..4], &IORT_SIGNATURE);
        assert!(sum_is_zero(&tables.iort));
        assert_eq!(tables.iort.len(), 128);
        assert_eq!(
            u32::from_le_bytes(tables.iort[4..8].try_into().unwrap()),
            128
        );
        assert_eq!(tables.iort[8], 3);
        assert_eq!(
            u32::from_le_bytes(tables.iort[36..40].try_into().unwrap()),
            2
        );
        assert_eq!(
            u32::from_le_bytes(tables.iort[40..44].try_into().unwrap()),
            48
        );

        let its = 48usize;
        assert_eq!(tables.iort[its], 0);
        assert_eq!(
            u16::from_le_bytes(tables.iort[its + 1..its + 3].try_into().unwrap()),
            IORT_ITS_GROUP_LEN
        );
        assert_eq!(
            u32::from_le_bytes(tables.iort[its + 16..its + 20].try_into().unwrap()),
            1
        );
        assert_eq!(
            u32::from_le_bytes(tables.iort[its + 20..its + 24].try_into().unwrap()),
            0
        );

        let rc = its + usize::from(IORT_ITS_GROUP_LEN);
        assert_eq!(tables.iort[rc], 0x02);
        assert_eq!(
            u16::from_le_bytes(tables.iort[rc + 1..rc + 3].try_into().unwrap()),
            IORT_ROOT_COMPLEX_LEN
        );
        assert_eq!(tables.iort[rc + 3], 3);
        assert_eq!(
            u32::from_le_bytes(tables.iort[rc + 8..rc + 12].try_into().unwrap()),
            1
        );
        assert_eq!(
            u32::from_le_bytes(tables.iort[rc + 12..rc + 16].try_into().unwrap()),
            u32::from(IORT_ROOT_MAPPING_OFFSET)
        );
        assert_eq!(
            u64::from_le_bytes(tables.iort[rc + 16..rc + 24].try_into().unwrap()),
            0x0300_0000_0000_0001
        );
        let mapping = rc + usize::from(IORT_ROOT_MAPPING_OFFSET);
        assert_eq!(
            u32::from_le_bytes(tables.iort[mapping..mapping + 4].try_into().unwrap()),
            0
        );
        assert_eq!(
            u32::from_le_bytes(tables.iort[mapping + 4..mapping + 8].try_into().unwrap()),
            0xffff
        );
        assert_eq!(
            u32::from_le_bytes(tables.iort[mapping + 8..mapping + 12].try_into().unwrap()),
            0
        );
        assert_eq!(
            u32::from_le_bytes(tables.iort[mapping + 12..mapping + 16].try_into().unwrap())
                as usize,
            its
        );
        assert_eq!(
            u32::from_le_bytes(tables.iort[mapping + 16..mapping + 20].try_into().unwrap()),
            0
        );
        assert_eq!(rc + usize::from(IORT_ROOT_COMPLEX_LEN), tables.iort.len());
    }

    #[test]
    fn acpi_is_gated_behind_rox_acpi() {
        assert!(!acpi_requested_from(None));
        for value in ["", "0", "false", "off", "no", "2"] {
            assert!(
                !acpi_requested_from(Some(OsStr::new(value))),
                "{value:?} must not enable ACPI"
            );
        }
        for value in ["1", "true", "TRUE", " yes ", "On"] {
            assert!(
                acpi_requested_from(Some(OsStr::new(value))),
                "{value:?} must enable ACPI"
            );
        }
    }

    /// One sparse physical address space used to walk the tables exactly as firmware would.
    struct AddressSpace {
        regions: Vec<(u64, Vec<u8>)>,
    }

    impl AddressSpace {
        fn new(tables: &PcieAcpiTables, rsdp_address: u64) -> Self {
            AddressSpace {
                regions: alloc::vec![
                    (tables.addresses.xsdt, tables.xsdt.clone()),
                    (tables.addresses.madt, tables.madt.clone()),
                    (tables.addresses.iort, tables.iort.clone()),
                    (tables.addresses.mcfg, tables.mcfg.clone()),
                    (rsdp_address, tables.rsdp.clone()),
                ],
            }
        }

        fn read(&self, address: u64, length: usize) -> Vec<u8> {
            for (base, bytes) in &self.regions {
                if address >= *base && address + length as u64 <= *base + bytes.len() as u64 {
                    let start = (address - *base) as usize;
                    return bytes[start..start + length].to_vec();
                }
            }
            panic!("address {address:#x}+{length:#x} is not backed");
        }

        fn table(&self, address: u64) -> Vec<u8> {
            let header = self.read(address, TABLE_HEADER_LEN);
            let length = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
            self.read(address, length)
        }
    }

    fn checked_table(bytes: &[u8], signature: [u8; 4]) -> u32 {
        assert_eq!(&bytes[..4], &signature);
        let length = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        assert_eq!(length as usize, bytes.len());
        assert_eq!(
            bytes.iter().fold(0u8, |sum, byte| sum.wrapping_add(*byte)),
            0,
            "{signature:?} checksum"
        );
        length
    }

    #[test]
    fn parser_walks_rsdp_xsdt_madt_iort_and_mcfg() {
        let platform = AcpiPlatformConfig {
            cpu_ids: alloc::vec![0, 1],
            ..AcpiPlatformConfig::default()
        };
        let tables = PcieAcpiTables::with_platform(
            AcpiTableAddresses::contiguous(0x0d00_0000),
            platform.clone(),
        );
        let rsdp_address = 0x0d00_4000;
        let space = AddressSpace::new(&tables, rsdp_address);

        // RSDP -> XSDT.
        let rsdp = space.read(rsdp_address, RSDP_LEN);
        assert_eq!(&rsdp[..8], &RSDP_SIGNATURE);
        assert_eq!(rsdp[15], 2);
        assert_eq!(
            u32::from_le_bytes(rsdp[20..24].try_into().unwrap()) as usize,
            RSDP_LEN
        );
        assert!(sum_is_zero(&rsdp[..20]));
        assert!(sum_is_zero(&rsdp));
        let xsdt = space.table(u64::from_le_bytes(rsdp[24..32].try_into().unwrap()));
        assert_eq!(checked_table(&xsdt, XSDT_SIGNATURE), 60);
        let entries: Vec<u64> = xsdt[36..60]
            .chunks_exact(8)
            .map(|entry| u64::from_le_bytes(entry.try_into().unwrap()))
            .collect();
        assert_eq!(
            entries,
            alloc::vec![
                tables.addresses.madt,
                tables.addresses.iort,
                tables.addresses.mcfg
            ]
        );

        // MADT: GICD, two GICCs, GICR and GIC-ITS.
        let madt = space.table(entries[0]);
        assert_eq!(
            checked_table(&madt, MADT_SIGNATURE) as usize,
            MADT_HEADER_LEN + GICD_LEN + 2 * GICC_LEN + GICR_LEN + GITS_LEN
        );
        let mut offset = MADT_HEADER_LEN;
        let mut kinds = Vec::new();
        while offset < madt.len() {
            let kind = madt[offset];
            let length =
                u16::from_le_bytes(madt[offset + 1..offset + 3].try_into().unwrap()) as usize;
            kinds.push(kind);
            match kind {
                0x0b => {
                    assert_eq!(length, GICC_LEN);
                    let index = kinds.len() - 2;
                    assert_eq!(
                        u64::from_le_bytes(madt[offset + 68..offset + 76].try_into().unwrap()),
                        platform.cpu_ids[index]
                    );
                }
                0x0c => {
                    assert_eq!(length, GICD_LEN);
                    assert_eq!(
                        u64::from_le_bytes(madt[offset + 8..offset + 16].try_into().unwrap()),
                        platform.gicd_base
                    );
                }
                0x0e => {
                    assert_eq!(length, GICR_LEN);
                    assert_eq!(
                        u64::from_le_bytes(madt[offset + 4..offset + 12].try_into().unwrap()),
                        platform.gicr_base
                    );
                }
                0x0f => {
                    assert_eq!(length, GITS_LEN);
                    assert_eq!(
                        u64::from_le_bytes(madt[offset + 8..offset + 16].try_into().unwrap()),
                        platform.its_base
                    );
                }
                other => panic!("unexpected MADT subtable {other:#x}"),
            }
            offset += length;
        }
        assert_eq!(offset, madt.len());
        assert_eq!(kinds, alloc::vec![0x0c, 0x0b, 0x0b, 0x0e, 0x0f]);

        // IORT: ITS group then PCIe root complex, with an ID mapping back to the ITS group.
        let iort = space.table(entries[1]);
        assert_eq!(checked_table(&iort, IORT_SIGNATURE), 128);
        assert_eq!(u32::from_le_bytes(iort[36..40].try_into().unwrap()), 2);
        let node_offset = u32::from_le_bytes(iort[40..44].try_into().unwrap()) as usize;
        assert_eq!(node_offset, IORT_HEADER_LEN);
        let its = node_offset;
        assert_eq!(iort[its], 0x00);
        assert_eq!(
            u16::from_le_bytes(iort[its + 1..its + 3].try_into().unwrap()),
            IORT_ITS_GROUP_LEN
        );
        assert_eq!(
            u32::from_le_bytes(iort[its + 16..its + 20].try_into().unwrap()),
            1
        );
        assert_eq!(
            u32::from_le_bytes(iort[its + 20..its + 24].try_into().unwrap()),
            platform.its_id
        );
        let rc = its + usize::from(IORT_ITS_GROUP_LEN);
        assert_eq!(iort[rc], 0x02);
        assert_eq!(
            u16::from_le_bytes(iort[rc + 1..rc + 3].try_into().unwrap()),
            IORT_ROOT_COMPLEX_LEN
        );
        let mapping_count = u32::from_le_bytes(iort[rc + 8..rc + 12].try_into().unwrap());
        assert_eq!(mapping_count, 1);
        let mapping_offset =
            u32::from_le_bytes(iort[rc + 12..rc + 16].try_into().unwrap()) as usize;
        assert_eq!(mapping_offset, usize::from(IORT_ROOT_MAPPING_OFFSET));
        assert_eq!(
            u64::from_le_bytes(iort[rc + 16..rc + 24].try_into().unwrap()),
            0x0300_0000_0000_0001
        );
        let mapping = rc + mapping_offset;
        assert_eq!(
            u32::from_le_bytes(iort[mapping + 4..mapping + 8].try_into().unwrap()),
            0xffff
        );
        assert_eq!(
            u32::from_le_bytes(iort[mapping + 12..mapping + 16].try_into().unwrap()) as usize,
            its,
            "the ID mapping must reference the ITS group node"
        );
        assert_eq!(
            rc + usize::from(IORT_ROOT_COMPLEX_LEN),
            iort.len(),
            "the last node must end the table"
        );

        // MCFG.
        let mcfg = space.table(entries[2]);
        assert_eq!(checked_table(&mcfg, MCFG_SIGNATURE), 60);
        assert_eq!(
            u64::from_le_bytes(mcfg[44..52].try_into().unwrap()),
            platform.ecam_base
        );
        assert_eq!(u16::from_le_bytes(mcfg[52..54].try_into().unwrap()), 0);
        assert_eq!(mcfg[54], 0);
        assert_eq!(mcfg[55], 0);

        // Every table's recorded length equals the bytes and no address overlaps.
        for (index, address) in entries.iter().enumerate() {
            let t = space.table(*address);
            let length = u32::from_le_bytes(t[4..8].try_into().unwrap()) as usize;
            assert_eq!(length, t.len(), "table {index}");
        }
    }
    #[test]
    #[ignore = "QEMU ACPI differential fixture; run tests/system/acpi-qemu-diff.sh"]
    fn qemu_differential_fixture() {
        let tables = PcieAcpiTables::with_platform(
            AcpiTableAddresses::contiguous(0x0d00_0000),
            AcpiPlatformConfig::default(),
        );
        for (name, bytes) in [
            ("RSDP", &tables.rsdp),
            ("XSDT", &tables.xsdt),
            ("MADT", &tables.madt),
            ("IORT", &tables.iort),
            ("MCFG", &tables.mcfg),
        ] {
            print!("ROX-ACPI {name} ");
            for byte in bytes {
                print!("{byte:02x}");
            }
            println!();
        }
    }
}

/// Test-only scaffolding for the bounded ACPI boot probe in [crate::machine].
///
/// The probe has to hand over a FADT, a GTDT and a DSDT as well, because Linux stops at
/// "Failed to get FADT table" without the FADT and panics in `time_init` without the GTDT
/// before it ever reaches the EFI-only table mapping. Those three tables stay test-only:
/// the production boot path still uses the device tree, and the opt-in table set stays the
/// MADT/IORT/MCFG of [PcieAcpiTables].
#[cfg(test)]
pub(crate) mod boot_probe {
    use super::*;

    /// Length of the ACPI 6.0 FADT.
    pub(crate) const FADT_LEN: usize = 276;
    /// Length of a GTDT without platform timers.
    pub(crate) const GTDT_LEN: usize = 96;
    /// A DSDT with a header and an empty AML body: the smallest definition block.
    pub(crate) const DSDT_LEN: usize = TABLE_HEADER_LEN;

    /// The 32-bit DSDT pointer in the FADT.
    pub(crate) const FADT_DSDT_OFFSET: usize = 40;
    /// The FADT `flags` field (ACPI 2.0+).
    pub(crate) const FADT_FLAGS_OFFSET: usize = 112;
    /// The FADT `arm_boot_flags` field (ACPI 5.1+).
    pub(crate) const FADT_ARM_BOOT_FLAGS_OFFSET: usize = 129;
    /// The 64-bit `Xdsdt` pointer in the FADT.
    pub(crate) const FADT_XDSDT_OFFSET: usize = 140;
    /// `ACPI_FADT_HW_REDUCED`: no PM register blocks and no FACS.
    pub(crate) const FADT_HW_REDUCED: u32 = 1 << 20;
    /// `ACPI_FADT_PSCI_COMPLIANT | ACPI_FADT_PSCI_USE_HVC`.
    pub(crate) const FADT_PSCI_HVC: u16 = 3;

    /// Secure-EL1, non-secure-EL1, virtual and non-secure-EL2 timer GSIVs (QEMU `virt`).
    pub(crate) const GTDT_TIMER_GSIVS: [(usize, u32); 4] = [(48, 13), (56, 14), (64, 11), (72, 10)];
    /// The GTDT platform-timer count lives here.
    pub(crate) const GTDT_PLATFORM_TIMER_COUNT_OFFSET: usize = 88;

    /// One probe handoff: the RSDP address and the regions to place in guest RAM.
    #[derive(Debug, PartialEq, Eq)]
    pub(crate) struct AcpiHandoff {
        /// Physical address of the RSDP; pass it to the kernel with `acpi_rsdp=`.
        pub rsdp: u64,
        /// Tables to write, as (physical address, bytes).
        pub regions: Vec<(u64, Vec<u8>)>,
    }

    fn table(
        signature: [u8; 4],
        length: usize,
        revision: u8,
        oem_table_id: &[u8; 8],
        fill: impl FnOnce(&mut [u8]),
    ) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(length);
        push_table_header(&mut bytes, signature, length, revision, oem_table_id);
        bytes.resize(length, 0);
        fill(&mut bytes);
        finish_table(&mut bytes);
        bytes
    }

    /// A hardware-reduced FADT with the PSCI/HVC ARM boot flags, pointing at `dsdt`.
    pub(crate) fn fadt(dsdt: u64) -> Vec<u8> {
        table(*b"FACP", FADT_LEN, 6, b"ROXFADT ", |fadt| {
            fadt[FADT_DSDT_OFFSET..FADT_DSDT_OFFSET + 4]
                .copy_from_slice(&(dsdt as u32).to_le_bytes());
            fadt[FADT_FLAGS_OFFSET..FADT_FLAGS_OFFSET + 4]
                .copy_from_slice(&FADT_HW_REDUCED.to_le_bytes());
            fadt[FADT_ARM_BOOT_FLAGS_OFFSET..FADT_ARM_BOOT_FLAGS_OFFSET + 2]
                .copy_from_slice(&FADT_PSCI_HVC.to_le_bytes());
            fadt[FADT_XDSDT_OFFSET..FADT_XDSDT_OFFSET + 8].copy_from_slice(&dsdt.to_le_bytes());
        })
    }

    /// A GTDT with the four architectural timer GSIVs and no platform timers.
    pub(crate) fn gtdt() -> Vec<u8> {
        table(*b"GTDT", GTDT_LEN, 2, b"ROXGTDT ", |gtdt| {
            // 0xffff_ffff_ffff_ffff means "no counter control base" (QEMU virt).
            gtdt[36..44].copy_from_slice(&u64::MAX.to_le_bytes());
            for (offset, gsiv) in GTDT_TIMER_GSIVS {
                gtdt[offset..offset + 4].copy_from_slice(&gsiv.to_le_bytes());
            }
            // The non-secure EL1 timer is always-on (bit 2 of its flags word).
            gtdt[60..64].copy_from_slice(&4u32.to_le_bytes());
            gtdt[80..88].copy_from_slice(&u64::MAX.to_le_bytes());
        })
    }

    /// The smallest definition block: a DSDT header with no AML terms.
    pub(crate) fn dsdt() -> Vec<u8> {
        table(*b"DSDT", DSDT_LEN, 2, b"ROXDSDT ", |_| {})
    }

    /// Build the probe handoff for `tables` placed at `base`.
    ///
    /// The XSDT is rebuilt in place with six entries: the three opt-in tables followed by
    /// the FADT, GTDT and DSDT on the next pages. The RSDP sits at `base + 0x7000` and is
    /// the value to pass as `acpi_rsdp=`.
    pub(crate) fn handoff(base: u64, tables: &PcieAcpiTables) -> AcpiHandoff {
        debug_assert_eq!(tables.addresses.xsdt, base);
        let fadt_address = base + 0x4000;
        let gtdt_address = base + 0x5000;
        let dsdt_address = base + 0x6000;
        let rsdp_address = base + 0x7000;
        let fadt = fadt(dsdt_address);
        let gtdt = gtdt();
        let dsdt = dsdt();

        let entries = [
            tables.addresses.madt,
            tables.addresses.iort,
            tables.addresses.mcfg,
            fadt_address,
            gtdt_address,
            dsdt_address,
        ];
        let length = TABLE_HEADER_LEN + entries.len() * 8;
        let mut xsdt = Vec::with_capacity(length);
        push_table_header(&mut xsdt, XSDT_SIGNATURE, length, 1, b"ROXPCIE ");
        for address in entries {
            xsdt.extend_from_slice(&address.to_le_bytes());
        }
        finish_table(&mut xsdt);

        AcpiHandoff {
            rsdp: rsdp_address,
            regions: alloc::vec![
                (base, xsdt),
                (tables.addresses.madt, tables.madt.clone()),
                (tables.addresses.iort, tables.iort.clone()),
                (tables.addresses.mcfg, tables.mcfg.clone()),
                (fadt_address, fadt),
                (gtdt_address, gtdt),
                (dsdt_address, dsdt),
                (rsdp_address, tables.rsdp.clone()),
            ],
        }
    }

    #[test]
    fn handoff_completes_the_platform_with_checksummed_tables() {
        let tables = PcieAcpiTables::with_platform(
            AcpiTableAddresses::contiguous(0x0d00_0000),
            AcpiPlatformConfig::default(),
        );
        let handoff = handoff(0x0d00_0000, &tables);
        assert_eq!(handoff.rsdp, 0x0d00_7000);
        assert_eq!(handoff.regions.len(), 8);

        // Addresses are page aligned and no two regions overlap.
        let mut regions = handoff.regions.clone();
        regions.sort_by_key(|(address, _)| *address);
        for pair in regions.windows(2) {
            assert!(
                pair[0].0.is_multiple_of(0x1000)
                    && pair[0].1.len() as u64 <= 0x1000
                    && pair[0].0 + 0x1000 <= pair[1].0,
                "regions overlap or cross a page: {pair:?}"
            );
        }
        // Every table header checksum is valid.
        for (address, bytes) in &handoff.regions {
            assert_eq!(
                bytes.iter().fold(0u8, |sum, byte| sum.wrapping_add(*byte)),
                0,
                "checksum at {address:#x}"
            );
        }

        let region = |address: u64| {
            handoff
                .regions
                .iter()
                .find(|(region_address, _)| *region_address == address)
                .map(|(_, bytes)| bytes)
                .unwrap()
        };

        // The XSDT lists all six tables in order.
        let xsdt = region(0x0d00_0000);
        assert_eq!(&xsdt[..4], &XSDT_SIGNATURE);
        let entries: Vec<u64> = xsdt[TABLE_HEADER_LEN..]
            .chunks_exact(8)
            .map(|entry| u64::from_le_bytes(entry.try_into().unwrap()))
            .collect();
        assert_eq!(
            entries,
            alloc::vec![
                0x0d00_1000,
                0x0d00_2000,
                0x0d00_3000,
                0x0d00_4000,
                0x0d00_5000,
                0x0d00_6000
            ]
        );

        // The fields Linux reads: hardware-reduced, PSCI over HVC and the DSDT pointers.
        let fadt = region(0x0d00_4000);
        assert_eq!(&fadt[..4], b"FACP");
        assert_eq!(fadt.len(), FADT_LEN);
        assert_eq!(
            u32::from_le_bytes(
                fadt[FADT_FLAGS_OFFSET..FADT_FLAGS_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            FADT_HW_REDUCED
        );
        assert_eq!(
            u16::from_le_bytes(
                fadt[FADT_ARM_BOOT_FLAGS_OFFSET..FADT_ARM_BOOT_FLAGS_OFFSET + 2]
                    .try_into()
                    .unwrap()
            ),
            FADT_PSCI_HVC
        );
        assert_eq!(
            u32::from_le_bytes(
                fadt[FADT_DSDT_OFFSET..FADT_DSDT_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ) as u64,
            0x0d00_6000
        );
        assert_eq!(
            u64::from_le_bytes(
                fadt[FADT_XDSDT_OFFSET..FADT_XDSDT_OFFSET + 8]
                    .try_into()
                    .unwrap()
            ),
            0x0d00_6000
        );

        // The GTDT names the four timer PPIs and no platform timers.
        let gtdt = region(0x0d00_5000);
        assert_eq!(&gtdt[..4], b"GTDT");
        for (offset, gsiv) in GTDT_TIMER_GSIVS {
            assert_eq!(
                u32::from_le_bytes(gtdt[offset..offset + 4].try_into().unwrap()),
                gsiv
            );
        }
        assert_eq!(
            u32::from_le_bytes(
                gtdt[GTDT_PLATFORM_TIMER_COUNT_OFFSET..GTDT_PLATFORM_TIMER_COUNT_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            0
        );

        // The DSDT is a bare definition block and the RSDP points at the XSDT.
        let dsdt = region(0x0d00_6000);
        assert_eq!(&dsdt[..4], b"DSDT");
        assert_eq!(dsdt.len(), DSDT_LEN);
        let rsdp = region(0x0d00_7000);
        assert_eq!(&rsdp[..8], &RSDP_SIGNATURE);
        assert_eq!(
            u64::from_le_bytes(rsdp[24..32].try_into().unwrap()),
            0x0d00_0000
        );
        assert_eq!(rsdp[15], 2);
    }
}
