//! Machine wiring for the devices a Windows on Arm guest needs: NVMe and xHCI on the PCIe
//! host bridge (state lives in the bridge, see [`rox_devices::PciFunction`]).

use std::path::Path;

use rox_devices::{PciFunction, PciHost};

use super::Machine;
use crate::gic::SharedGic;
use crate::memmap;
use crate::memory::SystemMemory;
use crate::nvme::{Nvme, NvmeStats};
use crate::tpm::{MiniTpm, SwtpmSocket, TpmBackend, TpmTis};
use crate::usb::{UsbKeyboard, UsbStorage, UsbTablet};
use crate::xhci::{Xhci, XhciStats};

/// Poll every non-virtio PCI function: run queued work, deliver MSI-X, update INTx lines.
///
/// The bus lock is dropped before the MSI writes, which go back through the bus to the ITS.
pub(super) fn poll_pci_functions_now(memory: &SystemMemory, gic: &SharedGic) {
    let (messages, levels) = {
        let ram = memory.ram();
        let mut bus = memory.bus();
        let Some(host) = bus.device_mut::<PciHost>(memmap::PCI_MMIO_BASE) else {
            return;
        };
        if !host.has_functions() {
            return;
        }
        host.poll_functions(ram)
    };
    for (address, data, devid) in messages {
        let value = (u64::from(devid) << 32) | u64::from(data);
        let _ = memory.physical_write(address, &value.to_le_bytes());
    }
    if !levels.is_empty() {
        let mut gic = gic.lock().unwrap();
        for (index, level) in levels {
            gic.set_irq_level(memmap::PCI_INTX_INTID_BASE + (index % 4) as u32, level);
        }
    }
}

impl Machine {
    fn add_pci_function(&mut self, function: Box<dyn PciFunction>) -> std::io::Result<usize> {
        let index = self
            .bus_mut()
            .device_mut::<PciHost>(memmap::PCI_MMIO_BASE)
            .and_then(|host| host.add_function(function))
            .ok_or_else(|| std::io::Error::other("no free PCIe slot"))?;
        self.pci_functions = true;
        Ok(index)
    }

    /// Run `f` on the first attached PCI function of type `T`.
    pub(crate) fn with_pci_function<T: PciFunction, R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let mut bus = self.memory.bus();
        let host = bus.device_mut::<PciHost>(memmap::PCI_MMIO_BASE)?;
        host.find_function_mut::<T>().map(|(_, function)| f(function))
    }

    /// Attach a host file as an NVMe namespace on a new PCIe NVMe controller.
    ///
    /// Returns the namespace size in 512-byte sectors.
    pub fn attach_nvme(&mut self, path: impl AsRef<Path>, read_only: bool) -> std::io::Result<u64> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(!read_only)
            .open(path.as_ref())?;
        let nvme = Nvme::new(file, read_only)?;
        let sectors = nvme.sectors();
        self.add_pci_function(Box::new(nvme))?;
        Ok(sectors)
    }

    /// Counters of the attached NVMe controller.
    pub fn nvme_stats(&self) -> Option<NvmeStats> {
        self.with_pci_function::<Nvme, _>(|nvme| nvme.stats())
    }

    /// Attach an xHCI controller with a USB keyboard (port 1), a USB tablet (port 2) and,
    /// when `disk` is given, a USB mass-storage disk (port 3).
    ///
    /// Host input from [Machine::push_key] and the tablet calls is routed to the USB HID
    /// devices as well as to any virtio-input devices.
    pub fn attach_xhci(&mut self, disk: Option<(&Path, bool)>) -> std::io::Result<()> {
        let mut xhci = Xhci::new();
        xhci.attach(1, Box::new(UsbKeyboard::new()));
        xhci.attach(2, Box::new(UsbTablet::new()));
        if let Some((path, read_only)) = disk {
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(!read_only)
                .open(path)?;
            xhci.attach(3, Box::new(UsbStorage::new(file, read_only)?));
        }
        self.add_pci_function(Box::new(xhci))?;
        Ok(())
    }

    /// Counters of the attached xHCI controller.
    pub fn xhci_stats(&self) -> Option<XhciStats> {
        self.with_pci_function::<Xhci, _>(|xhci| xhci.stats())
    }

    /// Route a key to the USB keyboard; false without one.
    pub(super) fn usb_key(&self, code: u16, value: i32) -> bool {
        self.pci_functions
            && self
                .with_pci_function::<Xhci, _>(|x| x.device_mut::<UsbKeyboard, _>(|k| k.key(code, value)))
                .flatten()
                .unwrap_or(false)
    }

    /// Route a tablet event (kind 0 = button, 1 = rel, 2 = abs) to the USB tablet.
    pub(super) fn usb_tablet(&self, kind: u8, code: u16, value: i32) -> bool {
        self.pci_functions
            && self
                .with_pci_function::<Xhci, _>(|x| {
                    x.device_mut::<UsbTablet, _>(|t| match kind {
                        0 => t.button(code, value),
                        1 => t.wheel(code, value),
                        _ => t.abs(code, value),
                    })
                })
                .flatten()
                .unwrap_or(false)
    }
}

impl Machine {
    /// Map a TPM 2.0 TIS interface at [memmap::TPM_TIS_BASE].
    ///
    /// `swtpm` is the path of a `swtpm socket --tpm2 --server type=unixio,path=...` data
    /// socket; None uses the built-in [MiniTpm]. Attach before building the device tree or
    /// booting firmware: both describe the TPM only when it is present.
    pub fn attach_tpm(&mut self, swtpm: Option<&Path>) -> std::io::Result<()> {
        let backend: Box<dyn TpmBackend> = match swtpm {
            Some(path) => Box::new(SwtpmSocket::connect(path)?),
            None => Box::new(MiniTpm::new()),
        };
        self.bus_mut()
            .register(
                memmap::TPM_TIS_BASE,
                memmap::TPM_TIS_SIZE,
                Box::new(TpmTis::new(backend)),
            )
            .map_err(|e| std::io::Error::other(format!("TPM window: {e:?}")))?;
        Ok(())
    }

    /// Whether a TPM is mapped.
    pub fn tpm_attached(&self) -> bool {
        self.memory
            .bus()
            .device_mut::<TpmTis>(memmap::TPM_TIS_BASE)
            .is_some()
    }

    /// Add the device-tree nodes of attached platform devices (the TPM).
    pub(super) fn append_windev_nodes(&self, blob: Vec<u8>) -> Vec<u8> {
        if !self.tpm_attached() {
            return blob;
        }
        super::firmware::dtb_append_root_nodes(&blob, |w| {
            w.begin_node(&format!("tpm@{:x}", memmap::TPM_TIS_BASE));
            w.property_str("compatible", "tcg,tpm-tis-mmio");
            w.property_reg(memmap::TPM_TIS_BASE, memmap::TPM_TIS_SIZE);
            w.end_node();
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::{MachineConfig, SmpExecution};

    fn machine() -> Machine {
        Machine::new(MachineConfig {
            ram_size: 8 << 20,
            cpu_id: 0,
            cpu_count: 1,
            execution: SmpExecution::Cooperative,
        })
        .unwrap()
    }

    #[test]
    fn host_input_reaches_the_usb_hid_devices() {
        let mut m = machine();
        assert!(!m.push_key(30, 1), "no keyboard attached");
        m.attach_xhci(None).unwrap();
        assert!(m.push_key(30, 1));
        assert!(m.push_tablet_abs(0, 100));
        assert!(m.push_tablet_key(0x110, 1));
        let pending = m.with_pci_function::<Xhci, _>(|x| {
            (
                x.device_mut::<UsbKeyboard, _>(|k| k.pending()).unwrap(),
                x.device_mut::<UsbTablet, _>(|t| t.pending()).unwrap(),
            )
        });
        assert_eq!(pending, Some((1, 2)));
        assert_eq!(m.xhci_stats(), Some(XhciStats::default()));
    }

    #[test]
    fn tpm_is_mapped_and_described_in_the_device_tree() {
        let mut m = machine();
        m.attach_tpm(None).unwrap();
        assert!(m.tpm_attached());
        let mut id = [0u8; 4];
        m.memory()
            .physical_read(memmap::TPM_TIS_BASE + 0xf00, &mut id)
            .unwrap();
        assert_eq!(u32::from_le_bytes(id), 0x0001_1014);
        let dtb = m.build_dtb().unwrap();
        let mut header = [0u8; 8];
        m.memory().ram().read(dtb, &mut header).unwrap();
        let size = u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize;
        let blob = m.memory().ram().slice(dtb, size).unwrap();
        let needle = b"tcg,tpm-tis-mmio";
        assert!(blob.windows(needle.len()).any(|w| w == needle));
        let acpi = crate::acpi_fw::build(&crate::acpi_fw::FirmwareAcpiConfig {
            cpu_ids: vec![0],
            tpm: true,
        });
        assert!(acpi.tables.windows(4).any(|w| w == b"TPM2"));
        assert!(acpi.tables.windows(8).any(|w| w == b"MSFT0101"));
    }

    #[test]
    fn nvme_and_xhci_share_the_pcie_bridge_with_virtio() {
        let dir = std::env::temp_dir().join(format!("rox-windev-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let disk = dir.join("disk.img");
        std::fs::write(&disk, vec![0u8; 1 << 20]).unwrap();
        let mut m = machine();
        assert_eq!(m.attach_block_file_pci(&disk).unwrap(), 2048);
        assert_eq!(m.attach_nvme(&disk, true).unwrap(), 2048);
        m.attach_xhci(Some((&disk, true))).unwrap();
        // ECAM: device 1 virtio-blk, device 2 NVMe (class 010802), device 3 xHCI (0c0330).
        let class = |m: &Machine, dev: u64| {
            let mut b = [0u8; 4];
            m.memory()
                .physical_read(memmap::PCI_ECAM_BASE + (dev << 15) + 8, &mut b)
                .unwrap();
            u32::from_le_bytes(b) >> 8
        };
        assert_eq!(class(&m, 2), 0x01_08_02);
        assert_eq!(class(&m, 3), 0x0c_03_30);
        assert_eq!(m.nvme_stats(), Some(NvmeStats::default()));
        std::fs::remove_dir_all(dir).ok();
    }
}
