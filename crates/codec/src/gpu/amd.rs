//! AMD GPU detection — Windows via WMI, Linux via `/sys/bus/pci/devices`.

use super::types::GpuDevice;
#[cfg(any(windows, target_os = "linux", test))]
use super::types::GpuVendor;

pub(super) fn detect_amd() -> Vec<GpuDevice> {
    // Windows: enumerate AMD (PCI vendor 0x1002) via WMI.
    #[cfg(windows)]
    {
        super::detect_windows_vendor(GpuVendor::Amd, 0x1002)
    }
    #[cfg(target_os = "linux")]
    {
        scan(std::path::Path::new("/sys/bus/pci/devices"))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

/// The PCI classes AMD's GPUs have: a VGA controller, which is what a desktop
/// card is; a 3D controller; a display controller, which a card is when it is
/// not the boot display; and a processing accelerator (Instinct).
#[cfg(any(target_os = "linux", test))]
const CLASSES: [&str; 4] = ["0x0300", "0x0302", "0x0380", "0x1200"];

/// The AMD GPUs under a sysfs directory of PCI devices, in slot order.
#[cfg(any(target_os = "linux", test))]
fn scan(root: &std::path::Path) -> Vec<GpuDevice> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut slots: Vec<_> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    slots.sort();
    let read = |path: std::path::PathBuf| {
        std::fs::read_to_string(path)
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default()
    };
    let amd = slots.into_iter().filter(|slot| {
        let class = read(slot.join("class"));
        read(slot.join("vendor")) == "0x1002" && CLASSES.iter().any(|c| class.starts_with(c))
    });
    amd.enumerate()
        .map(|(idx, slot)| {
            let device = read(slot.join("device"));
            let generation = amd_generation_from_device_id(&device);
            GpuDevice {
                vendor: GpuVendor::Amd,
                name: match generation.as_str() {
                    "Unknown" => format!("AMD GPU {device}"),
                    known => format!("AMD {known} GPU {device}"),
                },
                index: idx as u32,
                vendor_index: idx as u32,
                generation,
                pci_id: format!("0x1002:0x{}", device.trim_start_matches("0x")),
                vram_mib: super::sysfs::read_drm_vram_mib(&slot),
                serial: super::sysfs::read_drm_serial(&slot),
                host_pci_address: super::sysfs::host_pci_address_from_sysfs(&slot),
                vendor_id_hex: "0x1002".into(),
            }
        })
        .collect()
}

/// The architecture of a card, for the inventory: nothing is decided by it.
/// What a card encodes and decodes is asked of its driver. The ids are those
/// of the amdgpu driver's `pciidlist` (`drivers/gpu/drm/amd/amdgpu/amdgpu_drv.c`).
#[cfg_attr(not(any(windows, target_os = "linux", test)), allow(dead_code))]
pub(super) fn amd_generation_from_device_id(device_id: &str) -> String {
    let id = device_id
        .strip_prefix("0x")
        .and_then(|s| u16::from_str_radix(s, 16).ok());
    match id {
        // Navi 44 / 48 — RX 9000.
        Some(0x7550..=0x755f | 0x7590..=0x759f) => "RDNA4",
        // Navi 31 / 32 / 33 — RX 7000 — and Phoenix, Hawk Point, Strix.
        Some(0x7440..=0x749f | 0x15bf | 0x15c8 | 0x1900 | 0x1901 | 0x150e) => "RDNA3",
        // MI300.
        Some(0x74a0..=0x74bf) => "CDNA3",
        // MI200.
        Some(0x7408..=0x7410) => "CDNA2",
        // MI100.
        Some(0x7388..=0x7390) => "CDNA",
        // Navi 21 / 22 / 23 / 24 — RX 6000 — and Van Gogh, Rembrandt, Raphael.
        Some(0x73a0..=0x73ff | 0x7420..=0x743f | 0x163f | 0x1681 | 0x164e) => "RDNA2",
        // Navi 10 / 12 / 14 — RX 5000.
        Some(0x7310..=0x7362) => "RDNA1",
        // Vega 10 / 12 / 20, and Raven, Picasso, Renoir, Lucienne, Cezanne.
        Some(
            0x6860..=0x687f
            | 0x69a0..=0x69af
            | 0x66a0..=0x66af
            | 0x15dd
            | 0x15d8
            | 0x1636
            | 0x1638
            | 0x164c,
        ) => "Vega",
        // Polaris 10 / 11 / 12 — RX 400 and RX 500; the RX 550 is a 12 or an 11.
        Some(0x67c0..=0x67ff | 0x6980..=0x699f) => "Polaris",
        // Carrizo, Bristol Ridge.
        Some(0x9874) => "GCN3",
        _ => "Unknown",
    }
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A desktop card is a VGA controller. Only 3D controllers used to be
    /// taken, so no Radeon was found on Linux.
    #[test]
    fn finds_every_kind_of_amd_gpu() {
        let root = std::env::temp_dir().join(format!("rivet-amd-sysfs-{}", std::process::id()));
        for (slot, vendor, class, device) in [
            ("0000:43:00.0", "0x1002", "0x120000", "0x74a1"),
            ("0000:04:00.0", "0x1002", "0x030000", "0x699f"),
            // Its sound, a bridge of AMD's, and someone else's card.
            ("0000:04:00.1", "0x1002", "0x040300", "0xaae0"),
            ("0000:00:01.1", "0x1022", "0x060400", "0x1483"),
            ("0000:05:00.0", "0x8086", "0x030000", "0x56a5"),
            ("0000:06:00.0", "0x1002", "0x038000", "0x7480"),
            ("0000:07:00.0", "0x1002", "0x030200", "0x9999"),
        ] {
            let dir = root.join(slot);
            std::fs::create_dir_all(&dir).unwrap();
            for (file, text) in [("vendor", vendor), ("class", class), ("device", device)] {
                std::fs::write(dir.join(file), format!("{text}\n")).unwrap();
            }
        }
        std::fs::write(
            root.join("0000:04:00.0/mem_info_vram_total"),
            "4294967296\n",
        )
        .unwrap();
        let found = scan(&root);
        std::fs::remove_dir_all(&root).unwrap();
        let seen: Vec<_> = found
            .iter()
            .map(|g| (g.host_pci_address.as_str(), g.generation.as_str()))
            .collect();
        assert_eq!(
            seen,
            [
                ("04:00.0", "Polaris"),
                ("06:00.0", "RDNA3"),
                ("07:00.0", "Unknown"),
                ("43:00.0", "CDNA3"),
            ]
        );
        assert_eq!(found[0].vram_mib, 4096);
        assert_eq!(found[0].pci_id, "0x1002:0x699f");
        assert_eq!(found[3].vendor_index, 3);
    }

    #[test]
    fn generations_by_device_id() {
        for (id, want) in [
            ("0x7550", "RDNA4"),
            ("0x744c", "RDNA3"),
            ("0x7422", "RDNA2"),
            ("0x73bf", "RDNA2"),
            ("0x731f", "RDNA1"),
            ("0x1636", "Vega"),
            ("0x69af", "Vega"),
            ("0x67ff", "Polaris"),
            ("0x699f", "Polaris"),
            ("0x9874", "GCN3"),
            ("junk", "Unknown"),
        ] {
            assert_eq!(amd_generation_from_device_id(id), want, "{id}");
        }
    }
}
