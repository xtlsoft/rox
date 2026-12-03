//! The complete ACPI table set for a UEFI boot, delivered through fw_cfg.
//!
//! QEMU hands ACPI tables to firmware as three fw_cfg files, and EDK2's `AcpiPlatformDxe`
//! (`QemuFwCfgAcpi.c`) consumes them:
//!
//! - `etc/acpi/tables`: every table back to back, with pointer fields holding *offsets into
//!   this blob*;
//! - `etc/acpi/rsdp`: the RSDP, whose XSDT pointer is likewise an offset;
//! - `etc/table-loader`: a "linker/loader" script of 128-byte commands — `ALLOCATE` each blob
//!   in guest memory, `ADD_POINTER` (add a blob's final address to a pointer field) and
//!   `ADD_CHECKSUM` (recompute a checksum byte over a range).
//!
//! The firmware runs the script, then installs every table an `ADD_POINTER` points at (it
//! skips the RSDT/XSDT and rebuilds its own), so the OS sees exactly these tables.
//!
//! The set is the hardware-reduced ARM platform Linux expects on `virt`: FADT (PSCI over HVC),
//! DSDT, MADT (GICC per vCPU, GICD, GICR, ITS), GTDT, MCFG, SPCR (PL011), IORT (ITS + PCIe
//! root complex) and PPTT. The DSDT describes the CPUs, the PL011 (`ARMH0011`), fw_cfg
//! (`QEMU0002`), all 32 virtio-mmio slots (`LNRO0005`) and the PCIe host bridge
//! (`PNP0A08` with `_CRS` and `_PRT`), mirroring QEMU's `virt` DSDT.

use alloc::vec::Vec;

use crate::acpi::{
    AcpiPlatformConfig, build_iort, build_madt, build_mcfg, finish_table, push_table_header,
    set_rsdp_checksums,
};
use crate::memmap;

/// fw_cfg file holding the tables.
pub const TABLES_FILE: &str = "etc/acpi/tables";
/// fw_cfg file holding the RSDP.
pub const RSDP_FILE: &str = "etc/acpi/rsdp";
/// fw_cfg file holding the linker/loader script.
pub const LOADER_FILE: &str = "etc/table-loader";

/// Loader command: allocate a file's blob.
pub const LOADER_ALLOCATE: u32 = 1;
/// Loader command: add a blob address to a pointer.
pub const LOADER_ADD_POINTER: u32 = 2;
/// Loader command: recompute a checksum.
pub const LOADER_ADD_CHECKSUM: u32 = 3;
/// Length of one loader command.
pub const LOADER_ENTRY_LEN: usize = 128;
/// Allocation zone: anywhere (high memory).
pub const ZONE_HIGH: u8 = 1;
/// Allocation zone: the legacy F-segment (EDK2 ignores the zone on ARM).
pub const ZONE_FSEG: u8 = 2;

const LOADER_FILE_LEN: usize = 56;

/// Platform parameters for the tables.
#[derive(Clone, Debug)]
pub struct FirmwareAcpiConfig {
    /// MPIDR affinities of the vCPUs.
    pub cpu_ids: Vec<u64>,
    /// Describe the TPM 2.0 TIS window (TPM2 table and `MSFT0101` device).
    pub tpm: bool,
}

impl Default for FirmwareAcpiConfig {
    fn default() -> Self {
        FirmwareAcpiConfig {
            cpu_ids: alloc::vec![0],
            tpm: false,
        }
    }
}

/// The three fw_cfg files.
#[derive(Clone, Debug)]
pub struct FirmwareAcpi {
    /// `etc/acpi/tables`.
    pub tables: Vec<u8>,
    /// `etc/acpi/rsdp`.
    pub rsdp: Vec<u8>,
    /// `etc/table-loader`.
    pub loader: Vec<u8>,
    /// (signature, offset, length) of every table in `tables`, in blob order.
    pub layout: Vec<([u8; 4], usize, usize)>,
}

// ---------------------------------------------------------------------------------------
// AML encoding (just what the virt DSDT needs).

fn pkg_length(body_len: usize) -> Vec<u8> {
    // The encoded length counts its own bytes.
    for extra in 1..=4usize {
        let total = body_len + extra;
        let fits = match extra {
            1 => total < 0x40,
            2 => total < 0x1000,
            3 => total < 0x10_0000,
            _ => total < 0x1000_0000,
        };
        if fits {
            if extra == 1 {
                return alloc::vec![total as u8];
            }
            let mut out = alloc::vec![(((extra - 1) as u8) << 6) | (total & 0xf) as u8];
            let mut rest = total >> 4;
            for _ in 1..extra {
                out.push(rest as u8);
                rest >>= 8;
            }
            return out;
        }
    }
    panic!("AML package too large");
}

fn name_seg(name: &str) -> [u8; 4] {
    let mut seg = [b'_'; 4];
    seg[..name.len()].copy_from_slice(name.as_bytes());
    seg
}

fn aml_int(value: u64) -> Vec<u8> {
    match value {
        0 => alloc::vec![0x00],
        1 => alloc::vec![0x01],
        2..=0xff => alloc::vec![0x0a, value as u8],
        0x100..=0xffff => {
            let mut v = alloc::vec![0x0b];
            v.extend_from_slice(&(value as u16).to_le_bytes());
            v
        }
        0x1_0000..=0xffff_ffff => {
            let mut v = alloc::vec![0x0c];
            v.extend_from_slice(&(value as u32).to_le_bytes());
            v
        }
        _ => {
            let mut v = alloc::vec![0x0e];
            v.extend_from_slice(&value.to_le_bytes());
            v
        }
    }
}

fn aml_string(text: &str) -> Vec<u8> {
    let mut v = alloc::vec![0x0d];
    v.extend_from_slice(text.as_bytes());
    v.push(0);
    v
}

/// `EISAID("PNP0A08")` as a DWord integer.
fn aml_eisa_id(id: &str) -> Vec<u8> {
    let b = id.as_bytes();
    let c = |i: usize| u32::from(b[i] - 0x40) & 0x1f;
    let h = |i: usize| (b[i] as char).to_digit(16).unwrap();
    let value: u32 = (c(0) << 26)
        | (c(1) << 21)
        | (c(2) << 16)
        | (h(3) << 12)
        | (h(4) << 8)
        | (h(5) << 4)
        | h(6);
    let mut v = alloc::vec![0x0c];
    v.extend_from_slice(&value.swap_bytes().to_le_bytes());
    v
}

fn aml_name(name: &str, value: Vec<u8>) -> Vec<u8> {
    let mut v = alloc::vec![0x08];
    v.extend_from_slice(&name_seg(name));
    v.extend_from_slice(&value);
    v
}

fn aml_block(prefix: &[u8], name: &[u8], body: &[u8]) -> Vec<u8> {
    let mut inner = name.to_vec();
    inner.extend_from_slice(body);
    let mut v = prefix.to_vec();
    v.extend_from_slice(&pkg_length(inner.len()));
    v.extend_from_slice(&inner);
    v
}

fn aml_device(name: &str, body: &[u8]) -> Vec<u8> {
    aml_block(&[0x5b, 0x82], &name_seg(name), body)
}

fn aml_buffer(bytes: &[u8]) -> Vec<u8> {
    let mut inner = aml_int(bytes.len() as u64);
    inner.extend_from_slice(bytes);
    let mut v = alloc::vec![0x11];
    v.extend_from_slice(&pkg_length(inner.len()));
    v.extend_from_slice(&inner);
    v
}

fn aml_package(elements: &[Vec<u8>]) -> Vec<u8> {
    let mut inner = alloc::vec![elements.len() as u8];
    for element in elements {
        inner.extend_from_slice(element);
    }
    let mut v = alloc::vec![0x12];
    v.extend_from_slice(&pkg_length(inner.len()));
    v.extend_from_slice(&inner);
    v
}

/// A `ResourceTemplate` from raw descriptors (adds the end tag).
fn resource_template(descriptors: &[Vec<u8>]) -> Vec<u8> {
    let mut bytes: Vec<u8> = descriptors.concat();
    bytes.extend_from_slice(&[0x79, 0x00]);
    aml_buffer(&bytes)
}

fn res_memory32_fixed(base: u64, len: u64) -> Vec<u8> {
    let mut v = alloc::vec![0x86, 0x09, 0x00, 0x01];
    v.extend_from_slice(&(base as u32).to_le_bytes());
    v.extend_from_slice(&(len as u32).to_le_bytes());
    v
}

/// Extended interrupt, consumer, level-triggered, active-high, exclusive.
fn res_interrupt(gsi: u32) -> Vec<u8> {
    let mut v = alloc::vec![0x89, 0x06, 0x00, 0x01, 0x01];
    v.extend_from_slice(&gsi.to_le_bytes());
    v
}

fn res_word_bus(min: u16, max: u16) -> Vec<u8> {
    let mut v = alloc::vec![0x88, 0x0d, 0x00, 0x02, 0x0c, 0x00];
    for field in [0u16, min, max, 0, max - min + 1] {
        v.extend_from_slice(&field.to_le_bytes());
    }
    v
}

fn res_dword_memory(base: u64, len: u64) -> Vec<u8> {
    let mut v = alloc::vec![0x87, 0x17, 0x00, 0x00, 0x0c, 0x01];
    for field in [0u32, base as u32, (base + len - 1) as u32, 0, len as u32] {
        v.extend_from_slice(&field.to_le_bytes());
    }
    v
}

fn build_dsdt(cpus: usize, tpm: bool) -> Vec<u8> {
    let mut sb = Vec::new();
    for index in 0..cpus {
        let mut body = aml_name("_HID", aml_string("ACPI0007"));
        body.extend(aml_name("_UID", aml_int(index as u64)));
        sb.extend(aml_device(&format!("C{index:03X}"), &body));
    }

    let mut com = aml_name("_HID", aml_string("ARMH0011"));
    com.extend(aml_name("_UID", aml_int(0)));
    com.extend(aml_name(
        "_CRS",
        resource_template(&[
            res_memory32_fixed(memmap::PL011_BASE, memmap::PL011_SIZE),
            res_interrupt(memmap::PL011_INTID),
        ]),
    ));
    sb.extend(aml_device("COM0", &com));

    let mut fwcf = aml_name("_HID", aml_string("QEMU0002"));
    fwcf.extend(aml_name("_STA", aml_int(0xb)));
    fwcf.extend(aml_name("_CCA", aml_int(1)));
    fwcf.extend(aml_name(
        "_CRS",
        resource_template(&[res_memory32_fixed(memmap::FW_CFG_BASE, memmap::FW_CFG_SIZE)]),
    ));
    sb.extend(aml_device("FWCF", &fwcf));

    if tpm {
        let mut body = aml_name("_HID", aml_string("MSFT0101"));
        body.extend(aml_name("_STR", aml_string("TPM 2.0 Device")));
        body.extend(aml_name("_UID", aml_int(0)));
        body.extend(aml_name("_STA", aml_int(0xf)));
        body.extend(aml_name(
            "_CRS",
            resource_template(&[res_memory32_fixed(memmap::TPM_TIS_BASE, memmap::TPM_TIS_SIZE)]),
        ));
        sb.extend(aml_device("TPM0", &body));
    }

    for slot in 0..memmap::VIRTIO_MMIO_COUNT {
        let base = memmap::VIRTIO_MMIO_BASE + u64::from(slot) * memmap::VIRTIO_MMIO_STRIDE;
        let mut body = aml_name("_HID", aml_string("LNRO0005"));
        body.extend(aml_name("_UID", aml_int(u64::from(slot))));
        body.extend(aml_name("_CCA", aml_int(1)));
        body.extend(aml_name(
            "_CRS",
            resource_template(&[
                res_memory32_fixed(base, memmap::VIRTIO_MMIO_STRIDE),
                res_interrupt(memmap::VIRTIO_INTID_BASE + slot),
            ]),
        ));
        sb.extend(aml_device(&format!("VR{slot:02X}"), &body));
    }

    // PCIe host bridge. rox wires each function's INTx pin straight to SPI 3 + pin
    // (interrupt-map-mask 0,0,0,7 in the device tree), so every slot routes alike.
    let mut prt = Vec::new();
    for slot in 0..32u64 {
        for pin in 0..4u64 {
            prt.push(aml_package(&[
                aml_int((slot << 16) | 0xffff),
                aml_int(pin),
                aml_int(0),
                aml_int(u64::from(memmap::PCI_INTX_INTID_BASE) + pin),
            ]));
        }
    }
    let bus_end = ((memmap::PCI_ECAM_SIZE >> 20).max(1) - 1) as u16;
    let mut pci = aml_name("_HID", aml_eisa_id("PNP0A08"));
    pci.extend(aml_name("_CID", aml_eisa_id("PNP0A03")));
    pci.extend(aml_name("_SEG", aml_int(0)));
    pci.extend(aml_name("_BBN", aml_int(0)));
    pci.extend(aml_name("_UID", aml_int(0)));
    pci.extend(aml_name("_STR", aml_string("PCIe 0 Device")));
    pci.extend(aml_name("_CCA", aml_int(1)));
    pci.extend(aml_name("_PRT", aml_package(&prt)));
    pci.extend(aml_name(
        "_CRS",
        resource_template(&[
            res_word_bus(0, bus_end),
            res_dword_memory(memmap::PCI_MMIO_BASE, memmap::PCI_MMIO_SIZE),
        ]),
    ));
    // The ECAM window itself is a motherboard resource (Linux checks it is reserved).
    let mut res = aml_name("_HID", aml_eisa_id("PNP0C02"));
    res.extend(aml_name("_UID", aml_int(0)));
    res.extend(aml_name(
        "_CRS",
        resource_template(&[res_memory32_fixed(
            memmap::PCI_ECAM_BASE,
            memmap::PCI_ECAM_SIZE,
        )]),
    ));
    pci.extend(aml_device("RES0", &res));
    sb.extend(aml_device("PCI0", &pci));

    let scope = aml_block(&[0x10], b"\\_SB_", &sb);
    let length = 36 + scope.len();
    let mut dsdt = Vec::with_capacity(length);
    push_table_header(&mut dsdt, *b"DSDT", length, 2, b"ROXDSDT ");
    dsdt.extend_from_slice(&scope);
    finish_table(&mut dsdt);
    dsdt
}

// ---------------------------------------------------------------------------------------
// Fixed-layout tables.

fn table(signature: [u8; 4], length: usize, revision: u8, id: &[u8; 8]) -> Vec<u8> {
    let mut t = Vec::with_capacity(length);
    push_table_header(&mut t, signature, length, revision, id);
    t.resize(length, 0);
    t
}

/// FADT `X_DSDT` field offset.
pub const FADT_XDSDT_OFFSET: usize = 140;

/// TPM2 table (revision 4): client platform, start method 6 (TIS/FIFO over MMIO).
fn build_tpm2() -> Vec<u8> {
    let mut t = table(*b"TPM2", 76, 4, b"ROXTPM2 ");
    t[48..52].copy_from_slice(&6u32.to_le_bytes());
    t
}

fn build_fadt() -> Vec<u8> {
    let mut f = table(*b"FACP", 276, 6, b"ROXFADT ");
    f[112..116].copy_from_slice(&(1u32 << 20).to_le_bytes()); // HW_REDUCED_ACPI
    f[129..131].copy_from_slice(&3u16.to_le_bytes()); // PSCI compliant, use HVC
    f[131] = 3; // FADT minor revision (ACPI 6.3)
    // X_DSDT is patched by the loader; it holds the DSDT's blob offset until then.
    f
}

fn build_gtdt() -> Vec<u8> {
    let mut g = table(*b"GTDT", 96, 2, b"ROXGTDT ");
    g[36..44].copy_from_slice(&u64::MAX.to_le_bytes()); // no CntControlBase
    for (offset, gsiv) in [(48usize, 29u32), (56, 30), (64, 27), (72, 26)] {
        g[offset..offset + 4].copy_from_slice(&gsiv.to_le_bytes());
    }
    // Level-triggered, active-high; the non-secure EL1 timer is always on.
    g[60..64].copy_from_slice(&4u32.to_le_bytes());
    g[80..88].copy_from_slice(&u64::MAX.to_le_bytes()); // no CntReadBase
    g
}

fn build_spcr() -> Vec<u8> {
    let mut s = table(*b"SPCR", 80, 2, b"ROXSPCR ");
    s[36] = 3; // ARM PL011
    // Generic address: system memory, 32-bit, byte offset 0, dword access.
    s[40] = 0;
    s[41] = 32;
    s[42] = 0;
    s[43] = 3;
    s[44..52].copy_from_slice(&memmap::PL011_BASE.to_le_bytes());
    s[52] = 1 << 3; // ARMH GIC interrupt
    s[54..58].copy_from_slice(&memmap::PL011_INTID.to_le_bytes());
    s[58] = 7; // 115200 baud
    s[60] = 1; // one stop bit
    s[62] = 3; // ANSI terminal
    s[64..66].copy_from_slice(&0xffffu16.to_le_bytes()); // not a PCI device
    s[66..68].copy_from_slice(&0xffffu16.to_le_bytes());
    s
}

fn build_pptt(cpus: usize) -> Vec<u8> {
    const NODE_LEN: usize = 20;
    let length = 36 + NODE_LEN * (cpus + 1);
    let mut p = Vec::with_capacity(length);
    push_table_header(&mut p, *b"PPTT", length, 2, b"ROXPPTT ");
    let package_offset = 36u32;
    // Processor hierarchy node: type 0, length, reserved, flags, parent, ACPI id, 0 resources.
    let mut node = |flags: u32, parent: u32, id: u32| {
        p.push(0);
        p.push(NODE_LEN as u8);
        p.extend_from_slice(&0u16.to_le_bytes());
        p.extend_from_slice(&flags.to_le_bytes());
        p.extend_from_slice(&parent.to_le_bytes());
        p.extend_from_slice(&id.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
    };
    node(1, 0, 0); // physical package
    for index in 0..cpus {
        node(2 | 8, package_offset, index as u32); // ACPI id valid, leaf
    }
    p
}

// ---------------------------------------------------------------------------------------
// Loader script.

fn loader_name(out: &mut Vec<u8>, name: &str) {
    let mut field = [0u8; LOADER_FILE_LEN];
    field[..name.len()].copy_from_slice(name.as_bytes());
    out.extend_from_slice(&field);
}

fn loader_allocate(out: &mut Vec<u8>, file: &str, align: u32, zone: u8) {
    let start = out.len();
    out.extend_from_slice(&LOADER_ALLOCATE.to_le_bytes());
    loader_name(out, file);
    out.extend_from_slice(&align.to_le_bytes());
    out.push(zone);
    out.resize(start + LOADER_ENTRY_LEN, 0);
}

fn loader_add_pointer(out: &mut Vec<u8>, dest: &str, src: &str, offset: usize, size: u8) {
    let start = out.len();
    out.extend_from_slice(&LOADER_ADD_POINTER.to_le_bytes());
    loader_name(out, dest);
    loader_name(out, src);
    out.extend_from_slice(&(offset as u32).to_le_bytes());
    out.push(size);
    out.resize(start + LOADER_ENTRY_LEN, 0);
}

fn loader_add_checksum(out: &mut Vec<u8>, file: &str, offset: usize, start_at: usize, len: usize) {
    let start = out.len();
    out.extend_from_slice(&LOADER_ADD_CHECKSUM.to_le_bytes());
    loader_name(out, file);
    out.extend_from_slice(&(offset as u32).to_le_bytes());
    out.extend_from_slice(&(start_at as u32).to_le_bytes());
    out.extend_from_slice(&(len as u32).to_le_bytes());
    out.resize(start + LOADER_ENTRY_LEN, 0);
}

/// Build the tables, RSDP and loader script for `config`.
pub fn build(config: &FirmwareAcpiConfig) -> FirmwareAcpi {
    let platform = AcpiPlatformConfig {
        cpu_ids: config.cpu_ids.clone(),
        ..AcpiPlatformConfig::default()
    };
    let cpus = config.cpu_ids.len().max(1);
    let mut blob = Vec::new();
    let mut layout = Vec::new();
    let mut place = |blob: &mut Vec<u8>, table: Vec<u8>| -> usize {
        while !blob.len().is_multiple_of(8) {
            blob.push(0);
        }
        let offset = blob.len();
        layout.push((table[..4].try_into().unwrap(), offset, table.len()));
        blob.extend_from_slice(&table);
        offset
    };
    let dsdt = place(&mut blob, build_dsdt(cpus, config.tpm));
    let mut fadt_table = build_fadt();
    fadt_table[FADT_XDSDT_OFFSET..FADT_XDSDT_OFFSET + 8]
        .copy_from_slice(&(dsdt as u64).to_le_bytes());
    let fadt = place(&mut blob, fadt_table);
    let others = [
        place(&mut blob, build_madt(&platform)),
        place(&mut blob, build_gtdt()),
        place(&mut blob, build_mcfg(&platform)),
        place(&mut blob, build_spcr()),
        place(&mut blob, build_iort(&platform)),
        place(&mut blob, build_pptt(cpus)),
    ];
    let tpm2 = config.tpm.then(|| place(&mut blob, build_tpm2()));
    let entries: Vec<usize> = core::iter::once(fadt).chain(others).chain(tpm2).collect();
    let xsdt_len = 36 + 8 * entries.len();
    let mut xsdt_table = Vec::with_capacity(xsdt_len);
    push_table_header(&mut xsdt_table, *b"XSDT", xsdt_len, 1, b"ROXXSDT ");
    for entry in &entries {
        xsdt_table.extend_from_slice(&(*entry as u64).to_le_bytes());
    }
    let xsdt = place(&mut blob, xsdt_table);

    let mut rsdp = [0u8; 36];
    rsdp[..8].copy_from_slice(b"RSD PTR ");
    rsdp[9..15].copy_from_slice(b"ROX   ");
    rsdp[15] = 2;
    rsdp[20..24].copy_from_slice(&36u32.to_le_bytes());
    rsdp[24..32].copy_from_slice(&(xsdt as u64).to_le_bytes());
    set_rsdp_checksums(&mut rsdp);

    let mut loader = Vec::new();
    loader_allocate(&mut loader, RSDP_FILE, 16, ZONE_FSEG);
    loader_allocate(&mut loader, TABLES_FILE, 64, ZONE_HIGH);
    loader_add_pointer(
        &mut loader,
        TABLES_FILE,
        TABLES_FILE,
        fadt + FADT_XDSDT_OFFSET,
        8,
    );
    for (index, _) in entries.iter().enumerate() {
        loader_add_pointer(
            &mut loader,
            TABLES_FILE,
            TABLES_FILE,
            xsdt + 36 + 8 * index,
            8,
        );
    }
    loader_add_pointer(&mut loader, RSDP_FILE, TABLES_FILE, 24, 8);
    // Checksums after the pointers they cover were patched.
    for &(_, offset, len) in &layout {
        loader_add_checksum(&mut loader, TABLES_FILE, offset + 9, offset, len);
    }
    loader_add_checksum(&mut loader, RSDP_FILE, 8, 0, 20);
    loader_add_checksum(&mut loader, RSDP_FILE, 32, 0, 36);

    // The loader's ADD_CHECKSUM adds `-sum(range)` into the checksum byte without clearing it
    // first (QEMU's convention), so every checksum field must be zero in the delivered blobs.
    for &(_, offset, _) in &layout {
        blob[offset + 9] = 0;
    }
    rsdp[8] = 0;
    rsdp[32] = 0;
    FirmwareAcpi {
        tables: blob,
        rsdp: rsdp.to_vec(),
        loader,
        layout,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(bytes: &[u8]) -> u8 {
        bytes.iter().fold(0u8, |a, b| a.wrapping_add(*b))
    }

    /// Run the loader script the way EDK2 does, with the blobs at fixed addresses.
    fn link(acpi: &FirmwareAcpi, tables_at: u64, rsdp_at: u64) -> (Vec<u8>, Vec<u8>) {
        let mut tables = acpi.tables.clone();
        let mut rsdp = acpi.rsdp.clone();
        let name = |b: &[u8]| {
            let end = b.iter().position(|&c| c == 0).unwrap();
            String::from_utf8(b[..end].to_vec()).unwrap()
        };
        for cmd in acpi.loader.chunks_exact(LOADER_ENTRY_LEN) {
            let kind = u32::from_le_bytes(cmd[0..4].try_into().unwrap());
            match kind {
                LOADER_ALLOCATE => {}
                LOADER_ADD_POINTER => {
                    let dest = name(&cmd[4..60]);
                    let src = name(&cmd[60..116]);
                    let offset = u32::from_le_bytes(cmd[116..120].try_into().unwrap()) as usize;
                    assert_eq!(cmd[120], 8);
                    let base = if src == TABLES_FILE {
                        tables_at
                    } else {
                        rsdp_at
                    };
                    let buf = if dest == TABLES_FILE {
                        &mut tables
                    } else {
                        &mut rsdp
                    };
                    let old = u64::from_le_bytes(buf[offset..offset + 8].try_into().unwrap());
                    buf[offset..offset + 8].copy_from_slice(&(old + base).to_le_bytes());
                }
                LOADER_ADD_CHECKSUM => {
                    let file = name(&cmd[4..60]);
                    let word = |at: usize| {
                        u32::from_le_bytes(cmd[at..at + 4].try_into().unwrap()) as usize
                    };
                    let (offset, start, len) = (word(60), word(64), word(68));
                    let buf = if file == TABLES_FILE {
                        &mut tables
                    } else {
                        &mut rsdp
                    };
                    // EDK2: Base[ResultOffset] = CalculateCheckSum8(range), no clearing first.
                    buf[offset] = 0u8.wrapping_sub(sum(&buf[start..start + len]));
                }
                other => panic!("unknown loader command {other}"),
            }
        }
        (tables, rsdp)
    }

    #[test]
    fn linked_tables_are_checksummed_and_cross_referenced() {
        let acpi = build(&FirmwareAcpiConfig {
            cpu_ids: alloc::vec![0, 1],
            tpm: false,
        });
        let sigs: Vec<&[u8]> = acpi.layout.iter().map(|(s, _, _)| &s[..]).collect();
        assert_eq!(
            sigs,
            [
                b"DSDT", b"FACP", b"APIC", b"GTDT", b"MCFG", b"SPCR", b"IORT", b"PPTT", b"XSDT"
            ]
        );
        // ADD_CHECKSUM accumulates into the field, so the delivered fields must be zero.
        for &(_, offset, _) in &acpi.layout {
            assert_eq!(acpi.tables[offset + 9], 0);
        }
        assert_eq!((acpi.rsdp[8], acpi.rsdp[32]), (0, 0));
        let base = 0x7fe0_0000u64;
        let (tables, rsdp) = link(&acpi, base, 0x7ff0_0000);
        for &(sig, offset, len) in &acpi.layout {
            assert_eq!(sum(&tables[offset..offset + len]), 0, "{sig:?}");
            let declared = u32::from_le_bytes(tables[offset + 4..offset + 8].try_into().unwrap());
            assert_eq!(declared as usize, len);
        }
        assert_eq!(sum(&rsdp[..20]), 0);
        assert_eq!(sum(&rsdp), 0);
        let xsdt = u64::from_le_bytes(rsdp[24..32].try_into().unwrap());
        let xsdt_off = (xsdt - base) as usize;
        assert_eq!(&tables[xsdt_off..xsdt_off + 4], b"XSDT");
        let count = (u32::from_le_bytes(tables[xsdt_off + 4..xsdt_off + 8].try_into().unwrap())
            as usize
            - 36)
            / 8;
        assert_eq!(count, 7);
        let fadt = u64::from_le_bytes(tables[xsdt_off + 36..xsdt_off + 44].try_into().unwrap());
        let fadt_off = (fadt - base) as usize;
        assert_eq!(&tables[fadt_off..fadt_off + 4], b"FACP");
        let dsdt = u64::from_le_bytes(
            tables[fadt_off + FADT_XDSDT_OFFSET..fadt_off + FADT_XDSDT_OFFSET + 8]
                .try_into()
                .unwrap(),
        );
        assert_eq!(&tables[(dsdt - base) as usize..][..4], b"DSDT");
        // HW-reduced with PSCI over HVC.
        assert_eq!(tables[fadt_off + 114] & 0x10, 0x10);
        assert_eq!(tables[fadt_off + 129], 3);
    }

    #[test]
    fn aml_encodings() {
        assert_eq!(pkg_length(10), [11]);
        assert_eq!(pkg_length(0x3e), [0x3f]);
        assert_eq!(pkg_length(0x3f), [0x41, 0x04]);
        assert_eq!(aml_eisa_id("PNP0A08"), [0x0c, 0x41, 0xd0, 0x0a, 0x08]);
        assert_eq!(aml_int(0x1234), [0x0b, 0x34, 0x12]);
        let dsdt = build_dsdt(1, false);
        assert_eq!(sum(&dsdt), 0);
        for needle in [
            &b"ARMH0011"[..],
            b"LNRO0005",
            b"QEMU0002",
            b"ACPI0007",
            b"PCI0",
        ] {
            assert!(dsdt.windows(needle.len()).any(|w| w == needle));
        }
    }

    /// Disassemble the DSDT with iasl when it is installed (skipped otherwise).
    #[test]
    fn iasl_accepts_the_tables_if_available() {
        let Ok(out) = std::process::Command::new("iasl").arg("-v").output() else {
            return;
        };
        if !out.status.success() {
            return;
        }
        let acpi = build(&FirmwareAcpiConfig::default());
        let dir = std::env::temp_dir().join(format!("rox-iasl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for &(sig, offset, len) in &acpi.layout {
            let name = String::from_utf8_lossy(&sig).to_lowercase();
            let path = dir.join(format!("{name}.dat"));
            std::fs::write(&path, &acpi.tables[offset..offset + len]).unwrap();
            let status = std::process::Command::new("iasl")
                .arg("-d")
                .arg(&path)
                .current_dir(&dir)
                .output()
                .unwrap();
            assert!(status.status.success(), "iasl -d {name}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
