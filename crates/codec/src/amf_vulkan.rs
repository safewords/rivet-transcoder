//! A Vulkan device on one AMD card, for AMF to work on.
//!
//! Left to itself (`InitVulkan(null)`) AMF takes the first AMD card there is.
//! On a host with several, the card a job was given is opened here, by its PCI
//! slot, and handed over. How the device is made follows AMD's own sample
//! (`DeviceVulkan.cpp` in the AMF SDK), except that only the features a card
//! reports are asked for: a device is not made at all with one it lacks.
//!
//! Struct layouts are those of `vulkan_core.h`, on a 64-bit host.
#![cfg(all(feature = "amd", not(windows)))]

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::{null, null_mut};

use anyhow::{Context as _, Result, bail};

type Handle = *mut c_void;
type VkResult = i32;

const AMD: u32 = 0x1002;
const API_1_3: u32 = (1 << 22) | (3 << 12);

const APPLICATION_INFO: i32 = 0;
const INSTANCE_CREATE_INFO: i32 = 1;
const DEVICE_QUEUE_CREATE_INFO: i32 = 2;
const DEVICE_CREATE_INFO: i32 = 3;
const PROPERTIES_2: i32 = 1_000_059_001;
const FEATURES_2: i32 = 1_000_059_000;
const PCI_BUS_INFO: i32 = 1_000_212_000;
const SYNCHRONIZATION_2_FEATURES: i32 = 1_000_314_007;
const COHERENT_MEMORY_FEATURES: i32 = 1_000_229_000;
const DESCRIPTOR_INDEXING_FEATURES: i32 = 1_000_161_001;
const SHADER_ATOMIC_INT64_FEATURES: i32 = 1_000_180_000;

/// `VK_QUEUE_GRAPHICS_BIT | COMPUTE | VIDEO_DECODE | VIDEO_ENCODE`.
const QUEUES: u32 = 0x1 | 0x2 | 0x20 | 0x40;

#[repr(C)]
struct ApplicationInfo {
    kind: i32,
    next: *const c_void,
    application: *const c_char,
    application_version: u32,
    engine: *const c_char,
    engine_version: u32,
    api: u32,
}

#[repr(C)]
struct InstanceInfo {
    kind: i32,
    next: *const c_void,
    flags: u32,
    application: *const ApplicationInfo,
    layers: u32,
    layer_names: *const *const c_char,
    extensions: u32,
    extension_names: *const *const c_char,
}

#[repr(C)]
struct QueueInfo {
    kind: i32,
    next: *const c_void,
    flags: u32,
    family: u32,
    count: u32,
    priorities: *const f32,
}

#[repr(C)]
struct DeviceInfo {
    kind: i32,
    next: *const c_void,
    flags: u32,
    queues: u32,
    queue_infos: *const QueueInfo,
    layers: u32,
    layer_names: *const *const c_char,
    extensions: u32,
    extension_names: *const *const c_char,
    features: *const c_void,
}

/// `VkPhysicalDeviceProperties2`. The properties are 824 bytes, of which only
/// the vendor, the third word, is read.
#[repr(C)]
struct Properties2 {
    kind: i32,
    next: *mut c_void,
    properties: [u64; 103],
}

#[repr(C)]
struct PciBusInfo {
    kind: i32,
    next: *mut c_void,
    domain: u32,
    bus: u32,
    device: u32,
    function: u32,
}

/// `VkPhysicalDeviceFeatures2`, or one of the structs behind it: a header and
/// then `N` switches.
#[repr(C)]
struct Features<const N: usize> {
    kind: i32,
    next: *mut c_void,
    on: [u32; N],
}

impl<const N: usize> Features<N> {
    fn new(kind: i32) -> Self {
        Self {
            kind,
            next: null_mut(),
            on: [0; N],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QueueFamily {
    flags: u32,
    count: u32,
    timestamp_bits: u32,
    granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Extension {
    name: [c_char; 256],
    version: u32,
}

/// `AMFVulkanDevice` (`core/VulkanAMF.h`).
#[repr(C)]
pub(crate) struct AmfVulkanDevice {
    size: usize,
    next: *mut c_void,
    instance: Handle,
    physical: Handle,
    device: Handle,
}

type GetProc = unsafe extern "system" fn(Handle, *const c_char) -> *mut c_void;

/// An instance and a device on the card. Outlives the context made on it.
pub(crate) struct VulkanDevice {
    raw: Box<AmfVulkanDevice>,
    destroy_device: Option<unsafe extern "system" fn(Handle, *const c_void)>,
    destroy_instance: unsafe extern "system" fn(Handle, *const c_void),
    _lib: libloading::Library,
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        // SAFETY: made by this owner, and AMF's context is gone.
        unsafe {
            if let Some(destroy) = self.destroy_device
                && !self.raw.device.is_null()
            {
                destroy(self.raw.device, null());
            }
            (self.destroy_instance)(self.raw.instance, null());
        }
    }
}

impl VulkanDevice {
    /// What `InitVulkan` takes.
    pub(crate) fn as_ptr(&self) -> *mut c_void {
        (&raw const *self.raw).cast_mut().cast()
    }

    /// A device on the AMD card in `slot` (`0000:04:00.0`), with those of
    /// `wanted` (what AMF says it uses) that the card has.
    pub(crate) fn on(slot: &str, wanted: &[CString]) -> Result<Self> {
        // SAFETY: the signatures and structs are Vulkan's; every pointer handed
        // over is to something that outlives the call.
        unsafe {
            let lib = libloading::Library::new("libvulkan.so.1")
                .or_else(|_| libloading::Library::new("libvulkan.so"))
                .context("loading the Vulkan loader (libvulkan.so.1)")?;
            let get: GetProc = *lib.get(b"vkGetInstanceProcAddr")?;
            macro_rules! find {
                ($from:expr, $name:literal, fn($($arg:ty),*) $(-> $ret:ty)?) => {{
                    let f = get($from, $name.as_ptr());
                    if f.is_null() {
                        bail!("Vulkan has no {:?}", $name);
                    }
                    std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "system" fn($($arg),*) $(-> $ret)?,
                    >(f)
                }};
            }

            let create = find!(
                null_mut(),
                c"vkCreateInstance",
                fn(*const InstanceInfo, *const c_void, *mut Handle) -> VkResult
            );
            let application = ApplicationInfo {
                kind: APPLICATION_INFO,
                next: null(),
                application: c"rivet".as_ptr(),
                application_version: 1,
                engine: c"rivet".as_ptr(),
                engine_version: 1,
                api: API_1_3,
            };
            let info = InstanceInfo {
                kind: INSTANCE_CREATE_INFO,
                next: null(),
                flags: 0,
                application: &raw const application,
                layers: 0,
                layer_names: null(),
                extensions: 0,
                extension_names: null(),
            };
            let mut instance = null_mut();
            check(
                create(&raw const info, null(), &raw mut instance),
                "vkCreateInstance",
            )?;
            // From here on dropping `made` undoes what was done.
            let destroy_instance = get(instance, c"vkDestroyInstance".as_ptr());
            if destroy_instance.is_null() {
                bail!("Vulkan has no vkDestroyInstance");
            }
            let mut made = Self {
                raw: Box::new(AmfVulkanDevice {
                    size: size_of::<AmfVulkanDevice>(),
                    next: null_mut(),
                    instance,
                    physical: null_mut(),
                    device: null_mut(),
                }),
                destroy_device: None,
                destroy_instance: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "system" fn(Handle, *const c_void),
                >(destroy_instance),
                _lib: lib,
            };

            let cards = find!(
                instance,
                c"vkEnumeratePhysicalDevices",
                fn(Handle, *mut u32, *mut Handle) -> VkResult
            );
            let properties = find!(
                instance,
                c"vkGetPhysicalDeviceProperties2",
                fn(Handle, *mut Properties2)
            );
            let extensions = find!(
                instance,
                c"vkEnumerateDeviceExtensionProperties",
                fn(Handle, *const c_char, *mut u32, *mut Extension) -> VkResult
            );
            let mut n = 0;
            check(cards(instance, &raw mut n, null_mut()), "listing the cards")?;
            let mut all = vec![null_mut(); n as usize];
            check(
                cards(instance, &raw mut n, all.as_mut_ptr()),
                "listing the cards",
            )?;
            all.truncate(n as usize);

            let mut seen = Vec::new();
            let mut chosen = None;
            for card in all {
                let mut n = 0;
                check(
                    extensions(card, null(), &raw mut n, null_mut()),
                    "listing extensions",
                )?;
                let empty = Extension {
                    name: [0; 256],
                    version: 0,
                };
                let mut has = vec![empty; n as usize];
                check(
                    extensions(card, null(), &raw mut n, has.as_mut_ptr()),
                    "listing extensions",
                )?;
                let has: Vec<CString> = has[..n as usize]
                    .iter()
                    .map(|e| CStr::from_ptr(e.name.as_ptr()).to_owned())
                    .collect();
                if !has.iter().any(|e| **e == *c"VK_EXT_pci_bus_info") {
                    continue;
                }
                let mut at = PciBusInfo {
                    kind: PCI_BUS_INFO,
                    next: null_mut(),
                    domain: 0,
                    bus: 0,
                    device: 0,
                    function: 0,
                };
                let mut of = Properties2 {
                    kind: PROPERTIES_2,
                    next: (&raw mut at).cast(),
                    properties: [0; 103],
                };
                properties(card, &raw mut of);
                // `apiVersion`, `driverVersion`, `vendorID`.
                let vendor = (&raw const of.properties).cast::<u32>().add(2).read();
                let here = format!(
                    "{:04x}:{:02x}:{:02x}.{:x}",
                    at.domain, at.bus, at.device, at.function
                );
                if vendor == AMD && crate::compute::same_slot(&here, slot) {
                    chosen = Some((card, has));
                    break;
                }
                seen.push(here);
            }
            let Some((card, has)) = chosen else {
                bail!("Vulkan has no AMD card at {slot} (it has {seen:?})");
            };
            made.raw.physical = card;

            let families = find!(
                instance,
                c"vkGetPhysicalDeviceQueueFamilyProperties",
                fn(Handle, *mut u32, *mut QueueFamily)
            );
            let mut n = 0;
            families(card, &raw mut n, null_mut());
            let mut all = vec![QueueFamily::default(); n as usize];
            families(card, &raw mut n, all.as_mut_ptr());
            // One queue of each family that draws, computes or codes video.
            let priority = 1.0f32;
            let queues: Vec<QueueInfo> = (0u32..)
                .zip(&all)
                .filter(|(_, f)| f.count > 0 && f.flags & QUEUES != 0)
                .map(|(family, _)| QueueInfo {
                    kind: DEVICE_QUEUE_CREATE_INFO,
                    next: null(),
                    flags: 0,
                    family,
                    count: 1,
                    priorities: &raw const priority,
                })
                .collect();

            let mut names: Vec<&CStr> = Vec::new();
            let also = [c"VK_KHR_shader_atomic_int64"];
            for name in wanted.iter().map(|w| w.as_c_str()).chain(also) {
                if !has.iter().any(|h| **h == *name) {
                    tracing::debug!(extension = ?name, "AMF uses a Vulkan extension this card lacks");
                } else if !names.contains(&name) {
                    names.push(name);
                }
            }
            let names: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();

            // What AMD's sample turns on, as far as the card has it.
            let mut atomics = Features::<2>::new(SHADER_ATOMIC_INT64_FEATURES);
            let mut indexing = Features::<20>::new(DESCRIPTOR_INDEXING_FEATURES);
            let mut coherent = Features::<1>::new(COHERENT_MEMORY_FEATURES);
            let mut sync = Features::<1>::new(SYNCHRONIZATION_2_FEATURES);
            let mut features = Features::<55>::new(FEATURES_2);
            indexing.next = (&raw mut atomics).cast();
            sync.next = (&raw mut indexing).cast();
            // Only a card with AMD's extension knows this one.
            let coherent_name = c"VK_AMD_device_coherent_memory";
            if names.iter().any(|&n| CStr::from_ptr(n) == coherent_name) {
                coherent.next = sync.next;
                sync.next = (&raw mut coherent).cast();
            }
            features.next = (&raw mut sync).cast();
            find!(
                instance,
                c"vkGetPhysicalDeviceFeatures2",
                fn(Handle, *mut c_void)
            )(card, (&raw mut features).cast());

            let info = DeviceInfo {
                kind: DEVICE_CREATE_INFO,
                next: (&raw const features).cast(),
                flags: 0,
                queues: queues.len() as u32,
                queue_infos: queues.as_ptr(),
                layers: 0,
                layer_names: null(),
                extensions: names.len() as u32,
                extension_names: names.as_ptr(),
                features: null(),
            };
            let destroy = find!(instance, c"vkDestroyDevice", fn(Handle, *const c_void));
            let create = find!(
                instance,
                c"vkCreateDevice",
                fn(Handle, *const DeviceInfo, *const c_void, *mut Handle) -> VkResult
            );
            check(
                create(card, &raw const info, null(), &raw mut made.raw.device),
                "vkCreateDevice",
            )?;
            made.destroy_device = Some(destroy);
            Ok(made)
        }
    }
}

fn check(rc: VkResult, what: &str) -> Result<()> {
    // `VK_INCOMPLETE` (5) is a list that grew between two calls.
    if rc < 0 {
        bail!("{what} failed: VkResult {rc}");
    }
    Ok(())
}
