//! For tests without an AMD card: stand-ins for the AMF runtime and for the
//! Vulkan loader.
//!
//! `amf.rs` and `vulkan.rs` beside this file are not modules of the crate. A
//! test compiles each with `rustc --crate-type cdylib` to a library of the
//! name given here, and runs itself again where the loader finds them. The
//! stand-in for AMF does no coding: it calls back into the test for that.
//! `rivet-codec`'s `amf_standin_tests.rs` is that test.

/// The source of the stand-in for the AMF runtime, and the library's name.
pub const AMF: (&str, &str) = (
    concat!(env!("CARGO_MANIFEST_DIR"), "/src/stand_in/amf.rs"),
    "libamfrt64.so.1",
);
/// The same for the Vulkan loader.
pub const VULKAN: (&str, &str) = (
    concat!(env!("CARGO_MANIFEST_DIR"), "/src/stand_in/vulkan.rs"),
    "libvulkan.so.1",
);

/// Opens, and closes, a Vulkan device on the AMD card in a PCI slot.
///
/// # Errors
///
/// When Vulkan shows no AMD card there, or the device is not made.
#[cfg(not(windows))]
pub fn open_vulkan_card(slot: &str) -> anyhow::Result<()> {
    crate::vulkan::VulkanDevice::on(slot, &[]).map(drop)
}
