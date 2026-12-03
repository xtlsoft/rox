//! A minimal flattened device tree (FDT/DTB) writer and the `virt` machine description.
//!
//! The writer is deliberately hand-written and dependency-free: a header, an empty memory
//! reservation map, a structure block and a strings block, all big-endian as the Devicetree
//! Specification (v0.4) requires. Only the properties the rox machine needs are emitted, but
//! the resulting blob is a valid DTB that Linux can parse.
//!
//! [`virt_dtb`] describes the machine in [`crate::memmap`]: RAM, one CPU, PSCI, a GICv3
//! placeholder, PL011, PL031 and all 32 virtio-mmio slots. [`virt_dtb_smp`] emits one
//! `/cpus/cpu@N` node per vCPU for the SMP machine and records the boot CPU in the FDT
//! header; the node names and `reg` values are MPIDR Aff0 affinities.

use alloc::format;
use alloc::vec::Vec;

use crate::memmap;

const FDT_MAGIC: u32 = 0xd00d_feed;
const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
#[allow(dead_code)] // used by the test-side parser, kept with the other protocol tokens
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;
const FDT_VERSION: u32 = 17;
const FDT_LAST_COMP_VERSION: u32 = 16;
const FDT_HEADER_SIZE: usize = 40;
const FDT_RSVMAP_OFFSET: usize = FDT_HEADER_SIZE;

/// Phandle of the GIC in the generated tree.
pub const GIC_PHANDLE: u32 = 1;
/// Phandle of the GICv3 ITS in the generated tree.
pub const ITS_PHANDLE: u32 = 2;

/// Default serial command line for bare-metal and simple Linux boots.
pub const DEFAULT_CMDLINE: &str = "console=ttyAMA0";

fn push_be32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn push_be64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn align4(out: &mut Vec<u8>) {
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
}

/// Builder for an FDT structure and strings block.
#[derive(Debug, Default)]
pub struct FdtWriter {
    structure: Vec<u8>,
    strings: Vec<u8>,
}

impl FdtWriter {
    /// Create an empty writer.
    pub const fn new() -> Self {
        FdtWriter {
            structure: Vec::new(),
            strings: Vec::new(),
        }
    }

    /// Open a node. The root node's name is the empty string.
    pub fn begin_node(&mut self, name: &str) {
        push_be32(&mut self.structure, FDT_BEGIN_NODE);
        self.structure.extend_from_slice(name.as_bytes());
        self.structure.push(0);
        align4(&mut self.structure);
    }

    /// Close the current node.
    pub fn end_node(&mut self) {
        push_be32(&mut self.structure, FDT_END_NODE);
    }

    /// Add a property with arbitrary bytes.
    pub fn property(&mut self, name: &str, data: &[u8]) {
        let nameoff = self.string_offset(name);
        push_be32(&mut self.structure, FDT_PROP);
        push_be32(&mut self.structure, data.len() as u32);
        push_be32(&mut self.structure, nameoff);
        self.structure.extend_from_slice(data);
        align4(&mut self.structure);
    }

    /// Add a 32-bit-cell property (for `#address-cells`, `reg`, `interrupts`, `phandle`, ...).
    pub fn property_u32(&mut self, name: &str, values: &[u32]) {
        let mut data = Vec::with_capacity(values.len() * 4);
        for value in values {
            push_be32(&mut data, *value);
        }
        self.property(name, &data);
    }

    /// Add a 64-bit property as two 32-bit cells (the root uses `#address-cells = <2>`).
    pub fn property_u64(&mut self, name: &str, values: &[u64]) {
        let mut data = Vec::with_capacity(values.len() * 8);
        for value in values {
            push_be32(&mut data, (*value >> 32) as u32);
            push_be32(&mut data, *value as u32);
        }
        self.property(name, &data);
    }

    /// Add a string property.
    pub fn property_str(&mut self, name: &str, value: &str) {
        let mut data = Vec::with_capacity(value.len() + 1);
        data.extend_from_slice(value.as_bytes());
        data.push(0);
        self.property(name, &data);
    }

    /// Add a string-list property (`compatible = "a", "b"`).
    pub fn property_str_list(&mut self, name: &str, values: &[&str]) {
        let mut data = Vec::new();
        for value in values {
            data.extend_from_slice(value.as_bytes());
            data.push(0);
        }
        self.property(name, &data);
    }

    /// Add an empty (boolean) property.
    pub fn property_empty(&mut self, name: &str) {
        self.property(name, &[]);
    }

    /// Add a `reg` property with 2 address cells and 2 size cells.
    pub fn property_reg(&mut self, base: u64, size: u64) {
        self.property_u32(
            "reg",
            &[
                (base >> 32) as u32,
                base as u32,
                (size >> 32) as u32,
                size as u32,
            ],
        );
    }

    fn string_offset(&mut self, name: &str) -> u32 {
        let needle = name.as_bytes();
        let mut i = 0;
        while i < self.strings.len() {
            let end = self.strings[i..]
                .iter()
                .position(|&b| b == 0)
                .map(|p| i + p)
                .unwrap_or(self.strings.len());
            if &self.strings[i..end] == needle {
                return i as u32;
            }
            i = end + 1;
        }
        let offset = self.strings.len() as u32;
        self.strings.extend_from_slice(needle);
        self.strings.push(0);
        offset
    }

    /// Finish the tree and return the complete DTB.
    ///
    /// `rsv` is the memory reservation map (address, size pairs); an all-zero terminator is
    /// appended automatically. Nothing is reserved by default.
    pub fn finish(mut self, rsv: &[(u64, u64)], boot_cpuid: u32) -> Vec<u8> {
        push_be32(&mut self.structure, FDT_END);
        align4(&mut self.structure);

        let mut rsvmap = Vec::with_capacity((rsv.len() + 1) * 16);
        for (addr, size) in rsv {
            push_be64(&mut rsvmap, *addr);
            push_be64(&mut rsvmap, *size);
        }
        push_be64(&mut rsvmap, 0);
        push_be64(&mut rsvmap, 0);

        let off_dt_struct = FDT_RSVMAP_OFFSET + rsvmap.len();
        let off_dt_strings = off_dt_struct + self.structure.len();
        let totalsize = off_dt_strings + self.strings.len();

        let mut out = Vec::with_capacity(totalsize);
        push_be32(&mut out, FDT_MAGIC);
        push_be32(&mut out, totalsize as u32);
        push_be32(&mut out, off_dt_struct as u32);
        push_be32(&mut out, off_dt_strings as u32);
        push_be32(&mut out, FDT_RSVMAP_OFFSET as u32);
        push_be32(&mut out, FDT_VERSION);
        push_be32(&mut out, FDT_LAST_COMP_VERSION);
        push_be32(&mut out, boot_cpuid);
        push_be32(&mut out, self.strings.len() as u32);
        push_be32(&mut out, self.structure.len() as u32);
        debug_assert_eq!(out.len(), FDT_HEADER_SIZE);
        out.extend_from_slice(&rsvmap);
        out.extend_from_slice(&self.structure);
        out.extend_from_slice(&self.strings);
        debug_assert_eq!(out.len(), totalsize);
        out
    }
}

/// Build the device tree for the rox `virt` machine.
///
/// The memory node describes `[ram_base, ram_base + ram_size)` and the CPU node is CPU
/// `cpu_id`. Device addresses come from [`crate::memmap`], so the tree always matches the
/// machine the bus is configured for.
pub fn virt_dtb(ram_base: u64, ram_size: u64, cpu_id: u32) -> Vec<u8> {
    virt_dtb_with(ram_base, ram_size, cpu_id, DEFAULT_CMDLINE, None)
}

/// Build the device tree with an explicit command line and optional initrd range.
///
/// `cmdline` becomes `/chosen/bootargs`; `initrd` is a `(start, end)` physical range emitted as
/// `linux,initrd-start`/`linux,initrd-end`.
pub fn virt_dtb_with(
    ram_base: u64,
    ram_size: u64,
    cpu_id: u32,
    cmdline: &str,
    initrd: Option<(u64, u64)>,
) -> Vec<u8> {
    virt_dtb_smp(ram_base, ram_size, &[cpu_id], cpu_id, cmdline, initrd)
}

/// Build the device tree for a machine with several vCPUs.
///
/// `cpu_ids` are the MPIDR Aff0 values (also the `/cpus/cpu@N/reg` values) and `boot_cpuid`
/// is the FDT boot CPU, matching the machine's boot vCPU. An empty slice is treated as one
/// CPU 0.
pub fn virt_dtb_smp(
    ram_base: u64,
    ram_size: u64,
    cpu_ids: &[u32],
    boot_cpuid: u32,
    cmdline: &str,
    initrd: Option<(u64, u64)>,
) -> Vec<u8> {
    virt_dtb_smp_net(
        ram_base, ram_size, cpu_ids, boot_cpuid, cmdline, initrd, None,
    )
}

/// Build the device tree and describe the virtio-net slot's MAC address.
///
/// `net_mac` is emitted as `local-mac-address` on [`memmap::VIRTIO_NET_SLOT`]; pass
/// `None` for a machine whose network device is not attached. The virtio config space is
/// still authoritative (the guest reads the MAC there), but the property lets a bootloader
/// or an OS that prefers firmware-provided addresses use the same value.
#[allow(clippy::too_many_arguments)]
pub fn virt_dtb_smp_net(
    ram_base: u64,
    ram_size: u64,
    cpu_ids: &[u32],
    boot_cpuid: u32,
    cmdline: &str,
    initrd: Option<(u64, u64)>,
    net_mac: Option<[u8; 6]>,
) -> Vec<u8> {
    virt_dtb_smp_net_9p(
        ram_base, ram_size, cpu_ids, boot_cpuid, cmdline, initrd, net_mac, None,
    )
}

/// Build the device tree with the attached network and 9P devices.
///
/// net_mac is emitted as local-mac-address on [memmap::VIRTIO_NET_SLOT] and ninep_tag as
/// mount-tag on [memmap::VIRTIO_9P_SLOT]. Both config spaces remain authoritative (the
/// guests read the MAC and tag there); the properties let a bootloader or an OS that prefers
/// firmware-provided values use the same identifiers.
#[allow(clippy::too_many_arguments)]
pub fn virt_dtb_smp_net_9p(
    ram_base: u64,
    ram_size: u64,
    cpu_ids: &[u32],
    boot_cpuid: u32,
    cmdline: &str,
    initrd: Option<(u64, u64)>,
    net_mac: Option<[u8; 6]>,
    ninep_tag: Option<&str>,
) -> Vec<u8> {
    let cpu_ids: &[u32] = if cpu_ids.is_empty() { &[0] } else { cpu_ids };
    let mut w = FdtWriter::new();

    let root = "";
    w.begin_node(root);
    w.property_u32("#address-cells", &[2]);
    w.property_u32("#size-cells", &[2]);
    w.property_str("compatible", "rox,virt");
    w.property_str("model", "rox-virt");
    w.property_u32("interrupt-parent", &[GIC_PHANDLE]);

    // /memory
    w.begin_node(&format!("memory@{ram_base:x}"));
    w.property_str("device_type", "memory");
    w.property_reg(ram_base, ram_size);
    w.end_node();

    // /chosen
    w.begin_node("chosen");
    w.property_str("bootargs", cmdline);
    w.property_str(
        "stdout-path",
        &format!("/soc/pl011@{:x}", memmap::PL011_BASE),
    );
    if let Some((start, end)) = initrd {
        w.property_u64("linux,initrd-start", &[start]);
        w.property_u64("linux,initrd-end", &[end]);
    }
    w.end_node();

    // /psci
    w.begin_node("psci");
    // QEMU's list: firmware such as EDK2 matches "arm,psci-0.2".
    w.property_str_list("compatible", &["arm,psci-1.0", "arm,psci-0.2", "arm,psci"]);
    w.property_str("method", "hvc");
    w.end_node();

    // /timer: the four architectural timer PPIs (QEMU virt numbers).
    w.begin_node("timer");
    w.property_str("compatible", "arm,armv8-timer");
    w.property_u32("interrupts", &[1, 13, 4, 1, 14, 4, 1, 11, 4, 1, 10, 4]);
    w.property_empty("always-on");
    w.end_node();

    // /cpus: one node per vCPU, enabled through PSCI.
    w.begin_node("cpus");
    w.property_u32("#address-cells", &[1]);
    w.property_u32("#size-cells", &[0]);
    for cpu_id in cpu_ids {
        w.begin_node(&format!("cpu@{cpu_id}"));
        w.property_str("device_type", "cpu");
        w.property_str("compatible", "arm,armv8");
        w.property_u32("reg", &[*cpu_id]);
        w.property_str("enable-method", "psci");
        w.end_node();
    }
    w.end_node();

    // Fixed APB clock for the PL011/PL031 primecells. Keep it at the root: fixed-clock
    // has no reg and is a platform device, not a simple-bus child.
    w.begin_node("apb-pclk");
    w.property_str("compatible", "fixed-clock");
    w.property_u32("#clock-cells", &[0]);
    w.property_u32("clock-frequency", &[24_000_000]);
    w.property_str("clock-output-names", "clk24mhz");
    w.property_u32("phandle", &[4]);
    w.end_node();

    // /soc
    w.begin_node("soc");
    w.property_u32("#address-cells", &[2]);
    w.property_u32("#size-cells", &[2]);
    w.property_str("compatible", "simple-bus");
    w.property_empty("ranges");

    // GICv3 (placeholder in the bus, full binding in the tree).
    w.begin_node(&format!("interrupt-controller@{:x}", memmap::GICD_BASE));
    w.property_str("compatible", "arm,gic-v3");
    w.property_u32("#interrupt-cells", &[3]);
    w.property_empty("interrupt-controller");
    w.property_u32(
        "reg",
        &[
            (memmap::GICD_BASE >> 32) as u32,
            memmap::GICD_BASE as u32,
            (memmap::GICD_SIZE >> 32) as u32,
            memmap::GICD_SIZE as u32,
            (memmap::GICR_BASE >> 32) as u32,
            memmap::GICR_BASE as u32,
            (memmap::GICR_SIZE >> 32) as u32,
            memmap::GICR_SIZE as u32,
        ],
    );
    w.property_u32("phandle", &[GIC_PHANDLE]);
    w.end_node();

    // GICv3 ITS: the MSI controller for the PCIe host bridge. Linux binds an ITS node that
    // has "msi-controller" and "#msi-cells", then resolves each PCI function through the
    // host bridge's "msi-map".
    w.begin_node(&format!("its@{:x}", memmap::GICITS_BASE));
    w.property_str("compatible", "arm,gic-v3-its");
    w.property_empty("msi-controller");
    w.property_reg(memmap::GICITS_BASE, memmap::GICITS_SIZE);
    w.property_u32("#msi-cells", &[1]);
    w.property_u32("phandle", &[ITS_PHANDLE]);
    w.end_node();

    // PL011.
    w.begin_node(&format!("pl011@{:x}", memmap::PL011_BASE));
    w.property_str_list("compatible", &["arm,pl011", "arm,primecell"]);
    w.property_reg(memmap::PL011_BASE, memmap::PL011_SIZE);
    w.property_u32("interrupts", &[0, memmap::PL011_IRQ, 4]);
    w.property_u32("clocks", &[4, 4]);
    w.property_str_list("clock-names", &["uartclk", "apb_pclk"]);
    w.end_node();

    // PL031.
    w.begin_node(&format!("pl031@{:x}", memmap::PL031_BASE));
    w.property_str_list("compatible", &["arm,pl031", "arm,primecell"]);
    w.property_reg(memmap::PL031_BASE, memmap::PL031_SIZE);
    w.property_u32("interrupts", &[0, memmap::PL031_IRQ, 4]);
    w.property_u32("clocks", &[4]);
    w.property_str("clock-names", "apb_pclk");
    w.end_node();

    // All 32 virtio-mmio slots.
    for slot in 0..memmap::VIRTIO_MMIO_COUNT {
        let base = memmap::VIRTIO_MMIO_BASE + slot as u64 * memmap::VIRTIO_MMIO_STRIDE;
        w.begin_node(&format!("virtio_mmio@{base:x}"));
        w.property_str("compatible", "virtio,mmio");
        w.property_reg(base, memmap::VIRTIO_MMIO_STRIDE);
        w.property_u32("interrupts", &[0, memmap::VIRTIO_IRQ_BASE + slot, 4]);
        // QEMU's virt machine marks every virtio-mmio transport DMA-coherent. rox's guest
        // RAM is directly coherent with the device model, so advertising it is accurate and
        // avoids the kernel's non-coherent DMA path (cache maintenance and SWIOTLB bouncing)
        // for every virtqueue buffer.
        w.property_empty("dma-coherent");
        if slot == memmap::VIRTIO_NET_SLOT
            && let Some(mac) = net_mac
        {
            w.property("local-mac-address", &mac);
        }
        if slot == memmap::VIRTIO_9P_SLOT
            && let Some(tag) = ninep_tag
        {
            w.property_str("mount-tag", tag);
        }
        w.end_node();
    }

    // PCIe ECAM host bridge. The memory window is the 32-bit MMIO range the guest assigns
    // function BARs from; INTx INTA..INTD map to SPI 3..6, matching QEMU virt.
    w.begin_node(&format!("pcie@{:x}", memmap::PCI_ECAM_BASE));
    w.property_str("compatible", "pci-host-ecam-generic");
    w.property_str("device_type", "pci");
    w.property_u32("#address-cells", &[3]);
    w.property_u32("#size-cells", &[2]);
    w.property_u32("#interrupt-cells", &[1]);
    w.property_u32("bus-range", &[0, 0]);
    w.property_reg(memmap::PCI_ECAM_BASE, memmap::PCI_ECAM_SIZE);
    w.property_u32(
        "ranges",
        &[
            0x0200_0000,
            0,
            memmap::PCI_MMIO_BASE as u32,
            0,
            memmap::PCI_MMIO_BASE as u32,
            0,
            memmap::PCI_MMIO_SIZE as u32,
        ],
    );
    w.property_u32("interrupt-map-mask", &[0, 0, 0, 7]);
    w.property_u32(
        "interrupt-map",
        &[
            0,
            0,
            0,
            1,
            GIC_PHANDLE,
            0,
            3,
            4,
            0,
            0,
            0,
            2,
            GIC_PHANDLE,
            0,
            4,
            4,
            0,
            0,
            0,
            3,
            GIC_PHANDLE,
            0,
            5,
            4,
            0,
            0,
            0,
            4,
            GIC_PHANDLE,
            0,
            6,
            4,
        ],
    );
    w.property_u32("linux,pci-domain", &[0]);
    // PCIe MSIs are translated by the ITS. The 4-cell msi-map form is what Linux uses to
    // resolve a per-device MSI domain from the requester ID (QEMU's virt machine emits the
    // same property); RID 0..0xffff maps to DeviceID 0..0xffff, so a function at bus 0
    // device N uses DeviceID N << 3 without an IOMMU.
    w.property_u32("msi-map", &[0, ITS_PHANDLE, 0, 0x1_0000]);
    w.property_empty("dma-coherent");
    w.end_node();

    w.end_node(); // /soc
    w.end_node(); // /

    w.finish(&[], boot_cpuid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeMap;
    use alloc::string::String;
    use alloc::string::ToString;

    fn be32(data: &[u8], offset: usize) -> u32 {
        u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap())
    }

    fn cells(data: &[u8]) -> Vec<u32> {
        data.chunks_exact(4).map(|c| be32(c, 0)).collect()
    }

    #[derive(Debug, Default)]
    struct ParsedNode {
        path: String,
        props: BTreeMap<String, Vec<u8>>,
    }

    fn parse(blob: &[u8]) -> Vec<ParsedNode> {
        assert_eq!(be32(blob, 0), FDT_MAGIC);
        let totalsize = be32(blob, 4) as usize;
        assert_eq!(totalsize, blob.len());
        assert_eq!(be32(blob, 20), FDT_VERSION);
        let off_struct = be32(blob, 8) as usize;
        let off_strings = be32(blob, 12) as usize;
        let size_strings = be32(blob, 32) as usize;
        let size_struct = be32(blob, 36) as usize;
        assert!(off_struct + size_struct <= totalsize);
        assert!(off_strings + size_strings <= totalsize);
        let strings = &blob[off_strings..off_strings + size_strings];
        let structure = &blob[off_struct..off_struct + size_struct];

        let mut nodes: Vec<ParsedNode> = Vec::new();
        let mut stack: Vec<usize> = Vec::new();
        let mut pos = 0;
        loop {
            let token = be32(structure, pos);
            pos += 4;
            match token {
                FDT_BEGIN_NODE => {
                    let end = structure[pos..].iter().position(|&b| b == 0).unwrap() + pos;
                    let name = core::str::from_utf8(&structure[pos..end]).unwrap();
                    pos = (end + 4) & !3;
                    let parent = stack
                        .last()
                        .map(|&index| nodes[index].path.clone())
                        .unwrap_or_default();
                    let path = if name.is_empty() {
                        "/".to_string()
                    } else if parent == "/" {
                        format!("/{name}")
                    } else {
                        format!("{parent}/{name}")
                    };
                    nodes.push(ParsedNode {
                        path,
                        props: BTreeMap::new(),
                    });
                    stack.push(nodes.len() - 1);
                }
                FDT_END_NODE => {
                    stack.pop();
                }
                FDT_PROP => {
                    let len = be32(structure, pos) as usize;
                    let nameoff = be32(structure, pos + 4) as usize;
                    pos += 8;
                    let name_end =
                        strings[nameoff..].iter().position(|&b| b == 0).unwrap() + nameoff;
                    let name = core::str::from_utf8(&strings[nameoff..name_end]).unwrap();
                    let data = structure[pos..pos + len].to_vec();
                    pos = (pos + len + 3) & !3;
                    let index = *stack.last().unwrap();
                    nodes[index].props.insert(name.to_string(), data);
                }
                FDT_NOP => {}
                FDT_END => break,
                other => panic!("bad FDT token {other}"),
            }
        }
        nodes
    }

    fn find<'a>(nodes: &'a [ParsedNode], path: &str) -> &'a ParsedNode {
        nodes
            .iter()
            .find(|node| node.path == path)
            .unwrap_or_else(|| panic!("missing node {path}"))
    }

    #[test]
    fn header_reservation_map_and_end_token() {
        let blob = virt_dtb(memmap::RAM_BASE, 32 * 1024 * 1024, 0);
        assert_eq!(be32(&blob, 0), FDT_MAGIC);
        assert_eq!(be32(&blob, 4) as usize, blob.len());
        assert_eq!(be32(&blob, 16) as usize, FDT_RSVMAP_OFFSET);
        assert_eq!(be64(&blob, FDT_RSVMAP_OFFSET), 0);
        assert_eq!(be64(&blob, FDT_RSVMAP_OFFSET + 8), 0);
        // Structure block ends with FDT_END.
        let off_struct = be32(&blob, 8) as usize;
        let size_struct = be32(&blob, 36) as usize;
        assert_eq!(be32(&blob, off_struct + size_struct - 4), FDT_END);
        assert!(be32(&blob, 32) > 0, "strings block must not be empty");
    }

    fn be64(data: &[u8], offset: usize) -> u64 {
        u64::from_be_bytes(data[offset..offset + 8].try_into().unwrap())
    }

    #[test]
    fn memory_node_reg_matches_configured_ram() {
        let ram_size = 32 * 1024 * 1024;
        let blob = virt_dtb(memmap::RAM_BASE, ram_size, 0);
        let nodes = parse(&blob);
        let memory = find(&nodes, "/memory@40000000");
        assert_eq!(
            cells(&memory.props["reg"]),
            [0, memmap::RAM_BASE as u32, 0, ram_size as u32]
        );
        assert_eq!(memory.props["device_type"].as_slice(), b"memory\0");
    }

    #[test]
    fn tree_describes_cpu_uart_virtio_and_chosen() {
        let blob = virt_dtb(memmap::RAM_BASE, 16 * 1024 * 1024, 0);
        let nodes = parse(&blob);
        let cpu = find(&nodes, "/cpus/cpu@0");
        assert_eq!(cells(&cpu.props["reg"]), [0]);
        assert_eq!(cpu.props["enable-method"].as_slice(), b"psci\0");
        let uart = find(&nodes, "/soc/pl011@9000000");
        assert_eq!(cells(&uart.props["reg"]), [0, 0x0900_0000, 0, 0x1000]);
        assert_eq!(cells(&uart.props["interrupts"]), [0, 1, 4]);
        let chosen = find(&nodes, "/chosen");
        assert_eq!(
            chosen.props["stdout-path"].as_slice(),
            b"/soc/pl011@9000000\0"
        );
        let virtio = find(&nodes, "/soc/virtio_mmio@a000000");
        assert!(virtio.props.contains_key("reg"));
        assert!(
            virtio.props.contains_key("dma-coherent"),
            "virtio-mmio must be DMA-coherent like QEMU virt"
        );
        let timer = find(&nodes, "/timer");
        assert_eq!(
            cells(&timer.props["interrupts"]),
            [1, 13, 4, 1, 14, 4, 1, 11, 4, 1, 10, 4]
        );
        assert!(
            find(&nodes, "/soc/interrupt-controller@8000000")
                .props
                .contains_key("phandle")
        );
    }

    #[test]
    fn net_slot_carries_the_device_mac_address() {
        let blob = virt_dtb_smp_net(
            memmap::RAM_BASE,
            16 * 1024 * 1024,
            &[0],
            0,
            DEFAULT_CMDLINE,
            None,
            Some(memmap::VIRTIO_NET_MAC),
        );
        let nodes = parse(&blob);
        let net = find(&nodes, "/soc/virtio_mmio@a000200");
        assert_eq!(
            net.props["local-mac-address"].as_slice(),
            &memmap::VIRTIO_NET_MAC
        );
        assert!(
            !find(&nodes, "/soc/virtio_mmio@a000000")
                .props
                .contains_key("local-mac-address"),
            "the block slot must not advertise a MAC"
        );

        // An unattached network slot carries no firmware address.
        let blob = virt_dtb(memmap::RAM_BASE, 16 * 1024 * 1024, 0);
        let nodes = parse(&blob);
        assert!(
            !find(&nodes, "/soc/virtio_mmio@a000200")
                .props
                .contains_key("local-mac-address")
        );
    }

    #[test]
    fn smp_tree_lists_every_cpu() {
        let blob = virt_dtb_smp(
            memmap::RAM_BASE,
            32 * 1024 * 1024,
            &[0, 1],
            0,
            DEFAULT_CMDLINE,
            None,
        );
        let nodes = parse(&blob);
        assert_eq!(cells(&find(&nodes, "/cpus/cpu@0").props["reg"]), [0]);
        assert_eq!(cells(&find(&nodes, "/cpus/cpu@1").props["reg"]), [1]);
        for cpu in ["/cpus/cpu@0", "/cpus/cpu@1"] {
            assert_eq!(
                find(&nodes, cpu).props["enable-method"].as_slice(),
                b"psci\0"
            );
        }
        assert!(nodes.iter().all(|node| !node.path.starts_with("/cpus/cpu@")
            || node.path == "/cpus/cpu@0"
            || node.path == "/cpus/cpu@1"));
    }

    #[test]
    fn chosen_carries_cmdline_and_initrd() {
        let cmdline = "earlycon=pl011,0x09000000 console=ttyAMA0";
        let blob = virt_dtb_with(
            memmap::RAM_BASE,
            64 * 1024 * 1024,
            0,
            cmdline,
            Some((0x4200_0000, 0x4200_1000)),
        );
        let nodes = parse(&blob);
        let chosen = find(&nodes, "/chosen");
        let mut expected = cmdline.as_bytes().to_vec();
        expected.push(0);
        assert_eq!(chosen.props["bootargs"], expected);
        assert_eq!(cells(&chosen.props["linux,initrd-start"]), [0, 0x4200_0000]);
        assert_eq!(cells(&chosen.props["linux,initrd-end"]), [0, 0x4200_1000]);
    }

    #[test]
    fn pcie_node_describes_ecam_window_and_intx() {
        let blob = virt_dtb(memmap::RAM_BASE, 16 * 1024 * 1024, 0);
        let nodes = parse(&blob);
        let pcie = find(&nodes, "/soc/pcie@c000000");
        assert_eq!(
            pcie.props["compatible"].as_slice(),
            b"pci-host-ecam-generic\0"
        );
        assert_eq!(pcie.props["device_type"].as_slice(), b"pci\0");
        assert_eq!(cells(&pcie.props["#address-cells"]), [3]);
        assert_eq!(cells(&pcie.props["#size-cells"]), [2]);
        assert_eq!(cells(&pcie.props["#interrupt-cells"]), [1]);
        assert_eq!(cells(&pcie.props["bus-range"]), [0, 0]);
        assert_eq!(
            cells(&pcie.props["reg"]),
            [
                0,
                memmap::PCI_ECAM_BASE as u32,
                0,
                memmap::PCI_ECAM_SIZE as u32
            ]
        );
        assert_eq!(
            cells(&pcie.props["ranges"]),
            [
                0x0200_0000,
                0,
                memmap::PCI_MMIO_BASE as u32,
                0,
                memmap::PCI_MMIO_BASE as u32,
                0,
                memmap::PCI_MMIO_SIZE as u32
            ]
        );
        let map = cells(&pcie.props["interrupt-map"]);
        assert_eq!(map.len(), 32);
        assert_eq!(&map[0..4], &[0, 0, 0, 1]);
        assert_eq!(map[4], GIC_PHANDLE);
        assert_eq!(&map[5..8], &[0, 3, 4]);
        assert_eq!(&map[24..28], &[0, 0, 0, 4]);
        assert_eq!(&map[28..32], &[GIC_PHANDLE, 0, 6, 4]);
        assert!(pcie.props.contains_key("dma-coherent"));
        // PCIe MSIs resolve through the ITS: RID 0..0xffff -> DeviceID 0..0xffff.
        assert_eq!(cells(&pcie.props["msi-map"]), [0, ITS_PHANDLE, 0, 0x1_0000]);
        let its = find(&nodes, "/soc/its@8080000");
        assert_eq!(its.props["compatible"].as_slice(), b"arm,gic-v3-its ");
        assert!(its.props.contains_key("msi-controller"));
        assert_eq!(cells(&its.props["#msi-cells"]), [1]);
        assert_eq!(cells(&its.props["phandle"]), [ITS_PHANDLE]);
        assert_eq!(
            cells(&its.props["reg"]),
            [0, memmap::GICITS_BASE as u32, 0, memmap::GICITS_SIZE as u32]
        );
    }

    #[test]
    fn duplicate_property_names_share_one_string() {
        let mut w = FdtWriter::new();
        w.begin_node("");
        w.property_str("compatible", "test");
        w.begin_node("child");
        w.property_str("compatible", "test2");
        w.end_node();
        w.end_node();
        let blob = w.finish(&[], 0);
        let off_strings = be32(&blob, 12) as usize;
        let size_strings = be32(&blob, 32) as usize;
        let strings = &blob[off_strings..off_strings + size_strings];
        assert_eq!(
            strings
                .windows(11)
                .filter(|w| *w == &b"compatible\0"[..])
                .count(),
            1
        );
    }
}
