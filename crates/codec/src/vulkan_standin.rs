//! A stand-in for the Vulkan loader, which a test compiles to a shared library
//! named `libvulkan.so.1`. Not a module of the crate.
//!
//! Its cards are in `STANDIN_VULKAN`, in the order it lists them, as
//! `vendor@bus:device.function=number` with commas between: the number is what
//! the stand-in for AMF knows the card by. `!nopci` after one is a card whose
//! driver does not say where it sits.
//!
//! What a driver may take without a word and then misbehave on is written down
//! as misuse: structs of the wrong kind, features and extensions the card did
//! not report, queues it does not have, objects used or destroyed out of turn.
//! Handles begin with a mark, which is cleared when they are destroyed. Their
//! memory stays, so that a late use can be told by another library too.
//!
//! The layouts and numbers are written from `vulkan_core.h`, not taken from
//! `amf_vulkan.rs`, so that a mistake there shows.
#![allow(clippy::missing_safety_doc)]

use std::ffi::{CStr, c_char, c_void};
use std::ptr::null;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard};

type Handle = *mut c_void;

const SUCCESS: i32 = 0;
const INCOMPLETE: i32 = 5;
const INITIALIZATION_FAILED: i32 = -3;
const LAYER_NOT_PRESENT: i32 = -6;
const EXTENSION_NOT_PRESENT: i32 = -7;
const FEATURE_NOT_PRESENT: i32 = -8;

const APPLICATION_INFO: i32 = 0;
const INSTANCE_CREATE_INFO: i32 = 1;
const DEVICE_QUEUE_CREATE_INFO: i32 = 2;
const DEVICE_CREATE_INFO: i32 = 3;
// An extension's are 1000000000 + 1000 * (its number - 1) + its own count.
const FEATURES_2: i32 = 1_000_059_000;
const PROPERTIES_2: i32 = 1_000_059_001;
const DESCRIPTOR_INDEXING_FEATURES: i32 = 1_000_161_001;
const SHADER_ATOMIC_INT64_FEATURES: i32 = 1_000_180_000;
const PCI_BUS_INFO_PROPERTIES: i32 = 1_000_212_000;
const COHERENT_MEMORY_FEATURES_AMD: i32 = 1_000_229_000;
const SYNCHRONIZATION_2_FEATURES: i32 = 1_000_314_007;

const fn version(major: u32, minor: u32) -> u32 {
    (major << 22) | (minor << 12)
}
/// What every card here is.
const CARD_API: u32 = version(1, 3);

/// What each struct in a chain begins with.
#[repr(C)]
struct Head {
    sType: i32,
    pNext: *const Head,
}
#[repr(C)]
struct VkApplicationInfo {
    head: Head,
    pApplicationName: *const c_char,
    applicationVersion: u32,
    pEngineName: *const c_char,
    engineVersion: u32,
    apiVersion: u32,
}
#[repr(C)]
struct VkInstanceCreateInfo {
    head: Head,
    flags: u32,
    pApplicationInfo: *const VkApplicationInfo,
    enabledLayerCount: u32,
    ppEnabledLayerNames: *const *const c_char,
    enabledExtensionCount: u32,
    ppEnabledExtensionNames: *const *const c_char,
}
#[repr(C)]
struct VkDeviceQueueCreateInfo {
    head: Head,
    flags: u32,
    queueFamilyIndex: u32,
    queueCount: u32,
    pQueuePriorities: *const f32,
}
#[repr(C)]
struct VkDeviceCreateInfo {
    head: Head,
    flags: u32,
    queueCreateInfoCount: u32,
    pQueueCreateInfos: *const VkDeviceQueueCreateInfo,
    enabledLayerCount: u32,
    ppEnabledLayerNames: *const *const c_char,
    enabledExtensionCount: u32,
    ppEnabledExtensionNames: *const *const c_char,
    pEnabledFeatures: *const u32,
}
#[repr(C)]
struct VkPhysicalDeviceProperties {
    apiVersion: u32,
    driverVersion: u32,
    vendorID: u32,
    deviceID: u32,
    deviceType: i32,
    deviceName: [u8; 256],
    pipelineCacheUUID: [u8; 16],
    /// `VkPhysicalDeviceLimits`, which begins on 8 bytes.
    limits: [u64; 63],
    sparseProperties: [u32; 5],
}
#[repr(C)]
struct VkPhysicalDeviceProperties2 {
    head: Head,
    properties: VkPhysicalDeviceProperties,
}
#[repr(C)]
struct VkPhysicalDevicePCIBusInfoPropertiesEXT {
    head: Head,
    pciDomain: u32,
    pciBus: u32,
    pciDevice: u32,
    pciFunction: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkQueueFamilyProperties {
    queueFlags: u32,
    queueCount: u32,
    timestampValidBits: u32,
    minImageTransferGranularity: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtensionProperties {
    extensionName: [u8; 256],
    specVersion: u32,
}

// The sizes a C compiler gives them on a 64-bit host.
const _: () = {
    assert!(size_of::<VkApplicationInfo>() == 48);
    assert!(size_of::<VkInstanceCreateInfo>() == 64);
    assert!(size_of::<VkDeviceQueueCreateInfo>() == 40);
    assert!(size_of::<VkDeviceCreateInfo>() == 72);
    assert!(size_of::<VkPhysicalDeviceProperties>() == 824);
    assert!(size_of::<VkPhysicalDeviceProperties2>() == 840);
    assert!(size_of::<VkPhysicalDevicePCIBusInfoPropertiesEXT>() == 32);
    assert!(size_of::<VkQueueFamilyProperties>() == 24);
    assert!(size_of::<VkExtensionProperties>() == 260);
};

const INSTANCE: u32 = 0x494E_5354;
const PHYSICAL: u32 = 0x5048_5953;
const DEVICE: u32 = 0x4445_5653;

#[repr(C)]
struct Instance {
    magic: AtomicU32,
    api: u32,
    cards: Vec<usize>,
}
/// Another library reads the first two words of this and of `Device`.
#[repr(C)]
struct Physical {
    magic: AtomicU32,
    number: u32,
    api: u32,
    vendor: u32,
    slot: [u32; 3],
    extensions: Vec<&'static CStr>,
}
#[repr(C)]
struct Device {
    magic: AtomicU32,
    number: u32,
    instance: usize,
}

/// A struct of switches that may follow `VkPhysicalDeviceFeatures2`.
struct Switches {
    kind: i32,
    name: &'static str,
    /// The version it became part of Vulkan in; before, it is `extension`'s.
    core: u32,
    extension: &'static CStr,
    on: &'static [u32],
}

const fn all_but<const N: usize>(off: &[usize]) -> [u32; N] {
    let mut on = [1; N];
    let mut i = 0;
    while i < off.len() {
        on[off[i]] = 0;
        i += 1;
    }
    on
}

/// `VkPhysicalDeviceFeatures`. No ETC2 (20), no ASTC (21), no sparse images of
/// 16 samples (51), and no `variableMultisampleRate` (53).
static FEATURES: [u32; 55] = all_but(&[20, 21, 51, 53]);
static SWITCHES: [Switches; 4] = [
    Switches {
        kind: DESCRIPTOR_INDEXING_FEATURES,
        name: "VkPhysicalDeviceDescriptorIndexingFeatures",
        core: version(1, 2),
        extension: c"VK_EXT_descriptor_indexing",
        // Not `shaderInputAttachmentArrayNonUniformIndexing`, nor
        // `descriptorBindingUniformBufferUpdateAfterBind`.
        on: &all_but::<20>(&[7, 10]),
    },
    Switches {
        kind: SHADER_ATOMIC_INT64_FEATURES,
        name: "VkPhysicalDeviceShaderAtomicInt64Features",
        core: version(1, 2),
        extension: c"VK_KHR_shader_atomic_int64",
        on: &[1, 1],
    },
    Switches {
        kind: SYNCHRONIZATION_2_FEATURES,
        name: "VkPhysicalDeviceSynchronization2Features",
        core: version(1, 3),
        extension: c"VK_KHR_synchronization2",
        on: &[1],
    },
    Switches {
        kind: COHERENT_MEMORY_FEATURES_AMD,
        name: "VkPhysicalDeviceCoherentMemoryFeaturesAMD",
        core: u32::MAX,
        extension: COHERENT_MEMORY,
        on: &[1],
    },
];

const AMD: u32 = 0x1002;
const PCI_BUS_INFO: &CStr = c"VK_EXT_pci_bus_info";
const COHERENT_MEMORY: &CStr = c"VK_AMD_device_coherent_memory";
/// An AMD card's. Others have them without AMD's own.
static EXTENSIONS: [&CStr; 6] = [
    PCI_BUS_INFO,
    c"VK_KHR_shader_atomic_int64",
    c"VK_KHR_external_memory_fd",
    c"VK_KHR_external_semaphore_fd",
    COHERENT_MEMORY,
    c"VK_KHR_synchronization2",
];

const fn family(flags: u32, count: u32, timestamps: u32) -> VkQueueFamilyProperties {
    VkQueueFamilyProperties {
        queueFlags: flags,
        queueCount: count,
        timestampValidBits: timestamps,
        minImageTransferGranularity: [1; 3],
    }
}
const GRAPHICS: u32 = 0x1;
const COMPUTE: u32 = 0x2;
const TRANSFER: u32 = 0x4;
const SPARSE: u32 = 0x8;
/// A Radeon's. The one that only copies is in the middle, so that a family's
/// index is not its place among those worth having.
static FAMILIES: [VkQueueFamilyProperties; 5] = [
    family(GRAPHICS | COMPUTE | TRANSFER | SPARSE, 1, 64),
    family(COMPUTE | TRANSFER | SPARSE, 4, 64),
    family(TRANSFER | SPARSE, 1, 64),
    family(0x20, 1, 0), // video decode
    family(0x40, 1, 0), // video encode
];

static MISUSE: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// Every handle ever given out, and its mark.
static MADE: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
fn misuse(text: String) {
    lock(&MISUSE).push(text);
}
fn check(ok: bool, text: &str) {
    if !ok {
        misuse(text.into());
    }
}
fn make<T>(v: T, magic: u32) -> Handle {
    let p: Handle = Box::into_raw(Box::new(v)).cast();
    lock(&MADE).push((p as usize, magic));
    p
}
/// The mark a handle has now. It must be one of `MADE`.
unsafe fn mark(p: usize) -> &'static AtomicU32 {
    unsafe { &*(p as *const AtomicU32) }
}
/// Those of one kind that are not destroyed.
fn alive(magic: u32) -> Vec<usize> {
    let made = lock(&MADE);
    let of_kind = made.iter().filter(|&&(_, m)| m == magic);
    // SAFETY: what is in `MADE` is never freed.
    of_kind
        .map(|&(p, _)| p)
        .filter(|&p| unsafe { mark(p) }.load(Ordering::SeqCst) == magic)
        .collect()
}
/// What is behind a handle, if it is of this kind and not destroyed.
unsafe fn live<T>(p: Handle, magic: u32, what: &str) -> Option<&'static T> {
    if !lock(&MADE).contains(&(p as usize, magic)) {
        misuse(format!("{what}: {p:?} is not a handle of the right kind"));
        return None;
    }
    if unsafe { mark(p as usize) }.load(Ordering::SeqCst) != magic {
        misuse(format!("{what}: {p:?} was destroyed before"));
        return None;
    }
    Some(unsafe { &*p.cast::<T>() })
}

/// For the test: instances and devices not destroyed.
#[unsafe(no_mangle)]
pub extern "C" fn standin_vulkan_kept() -> usize {
    alive(INSTANCE).len() + alive(DEVICE).len()
}
/// For the test: how often a rule was broken, with each on stderr.
#[unsafe(no_mangle)]
pub extern "C" fn standin_vulkan_misuse() -> usize {
    let misuse = lock(&MISUSE);
    for m in misuse.iter() {
        eprintln!("vulkan misuse: {m}");
    }
    misuse.len()
}

/// The structs from `next` on.
unsafe fn chain(mut next: *const Head, what: &str) -> Vec<*const Head> {
    let mut all: Vec<*const Head> = Vec::new();
    while !next.is_null() {
        if all.contains(&next) {
            misuse(format!("{what}: the chain goes round"));
            break;
        }
        let kind = unsafe { (*next).sType };
        if all.iter().any(|&p| unsafe { (*p).sType } == kind) {
            misuse(format!("{what}: struct {kind} is in the chain twice"));
        }
        all.push(next);
        next = unsafe { (*next).pNext };
    }
    all
}
/// A struct of kind `kind` that nothing here may follow.
unsafe fn lone(head: &Head, kind: i32, what: &str) -> bool {
    for p in unsafe { chain(head.pNext, what) } {
        misuse(format!("{what}: unknown struct {} behind it", unsafe {
            (*p).sType
        }));
    }
    is(head, kind, what)
}
fn is(head: &Head, kind: i32, what: &str) -> bool {
    let ok = head.sType == kind;
    if !ok {
        misuse(format!("{what}: sType {} for {kind}", head.sType));
    }
    ok
}
unsafe fn list<'a, T>(p: *const T, n: u32, what: &str) -> &'a [T] {
    if n == 0 {
        return &[];
    }
    if p.is_null() {
        misuse(format!("{what}: {n} of them at null"));
        return &[];
    }
    unsafe { std::slice::from_raw_parts(p, n as usize) }
}
/// Vulkan's way with lists: how many without `out`, else as many as fit.
unsafe fn give<T: Copy>(v: &[T], n: *mut u32, out: *mut T, what: &str) -> i32 {
    if n.is_null() {
        misuse(format!("{what}: nowhere to put the count"));
        return INITIALIZATION_FAILED;
    }
    unsafe {
        if out.is_null() {
            *n = v.len() as u32;
            return SUCCESS;
        }
        let fit = v.len().min(*n as usize);
        std::ptr::copy_nonoverlapping(v.as_ptr(), out, fit);
        *n = fit as u32;
        if fit < v.len() { INCOMPLETE } else { SUCCESS }
    }
}

/// `1002@43:00.0=0`, or that and `!nopci`.
fn card(text: &str, api: u32) -> Option<Physical> {
    let (text, pci) = match text.strip_suffix("!nopci") {
        Some(rest) => (rest, false),
        None => (text, true),
    };
    let hex = |s| u32::from_str_radix(s, 16).ok();
    let (vendor, rest) = text.split_once('@')?;
    let (slot, number) = rest.split_once('=')?;
    let (bus, rest) = slot.split_once(':')?;
    let (device, function) = rest.split_once('.')?;
    let vendor = hex(vendor)?;
    let mut extensions = EXTENSIONS.to_vec();
    extensions.retain(|&e| (pci || e != PCI_BUS_INFO) && (vendor == AMD || e != COHERENT_MEMORY));
    Some(Physical {
        magic: AtomicU32::new(PHYSICAL),
        number: number.parse().ok()?,
        api,
        vendor,
        slot: [hex(bus)?, hex(device)?, hex(function)?],
        extensions,
    })
}

unsafe extern "system" fn vkCreateInstance(
    info: *const VkInstanceCreateInfo,
    _: *const c_void,
    out: *mut Handle,
) -> i32 {
    let what = "vkCreateInstance";
    let Some(info) = (unsafe { info.as_ref() }).filter(|_| !out.is_null()) else {
        misuse(format!("{what}: null"));
        return INITIALIZATION_FAILED;
    };
    if !unsafe { lone(&info.head, INSTANCE_CREATE_INFO, what) } {
        return INITIALIZATION_FAILED;
    }
    check(info.flags == 0, "vkCreateInstance: flags");
    // It has neither layers nor extensions of its own.
    if info.enabledLayerCount != 0 {
        return LAYER_NOT_PRESENT;
    }
    if info.enabledExtensionCount != 0 {
        return EXTENSION_NOT_PRESENT;
    }
    // Who does not say is taken to know Vulkan 1.0.
    let mut api = 0;
    if let Some(app) = unsafe { info.pApplicationInfo.as_ref() } {
        if !unsafe { lone(&app.head, APPLICATION_INFO, "VkApplicationInfo") } {
            return INITIALIZATION_FAILED;
        }
        api = app.apiVersion;
    }
    let api = api.max(version(1, 0));

    let said = std::env::var("STANDIN_VULKAN").unwrap_or_default();
    let mut cards = Vec::new();
    for text in said.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        match card(text, api) {
            Some(c) => cards.push(make(c, PHYSICAL) as usize),
            None => misuse(format!("STANDIN_VULKAN: cannot read {text:?}")),
        }
    }
    let instance = Instance {
        magic: AtomicU32::new(INSTANCE),
        api,
        cards,
    };
    unsafe { *out = make(instance, INSTANCE) };
    SUCCESS
}

unsafe extern "system" fn vkDestroyInstance(instance: Handle, _: *const c_void) {
    if instance.is_null() {
        return;
    }
    let what = "vkDestroyInstance";
    let Some(it) = (unsafe { live::<Instance>(instance, INSTANCE, what) }) else {
        return;
    };
    for d in alive(DEVICE) {
        // SAFETY: a device of `MADE`.
        if unsafe { &*(d as *const Device) }.instance == instance as usize {
            misuse(format!("{what}: its device {d:#x} is still there"));
        }
    }
    for &c in &it.cards {
        unsafe { mark(c) }.store(0, Ordering::SeqCst);
    }
    it.magic.store(0, Ordering::SeqCst);
}

unsafe extern "system" fn vkEnumeratePhysicalDevices(
    instance: Handle,
    n: *mut u32,
    out: *mut Handle,
) -> i32 {
    let what = "vkEnumeratePhysicalDevices";
    let Some(it) = (unsafe { live::<Instance>(instance, INSTANCE, what) }) else {
        return INITIALIZATION_FAILED;
    };
    unsafe { give(&it.cards, n, out.cast(), what) }
}

unsafe extern "system" fn vkEnumerateDeviceExtensionProperties(
    card: Handle,
    layer: *const c_char,
    n: *mut u32,
    out: *mut VkExtensionProperties,
) -> i32 {
    let what = "vkEnumerateDeviceExtensionProperties";
    let Some(card) = (unsafe { live::<Physical>(card, PHYSICAL, what) }) else {
        return INITIALIZATION_FAILED;
    };
    if !layer.is_null() {
        return LAYER_NOT_PRESENT;
    }
    let of = |name: &&CStr| {
        let mut e = VkExtensionProperties {
            extensionName: [0; 256],
            specVersion: 1,
        };
        let name = name.to_bytes();
        e.extensionName[..name.len()].copy_from_slice(name);
        e
    };
    let all: Vec<_> = card.extensions.iter().map(of).collect();
    unsafe { give(&all, n, out, what) }
}

/// The card, for a call that came with Vulkan 1.1.
unsafe fn card_1_1(card: Handle, what: &str) -> Option<&'static Physical> {
    let card = unsafe { live::<Physical>(card, PHYSICAL, what) }?;
    if card.api < version(1, 1) {
        misuse(format!("{what}: the instance is of Vulkan 1.0"));
    }
    Some(card)
}

unsafe extern "system" fn vkGetPhysicalDeviceProperties2(
    card: Handle,
    out: *mut VkPhysicalDeviceProperties2,
) {
    let what = "vkGetPhysicalDeviceProperties2";
    let Some(card) = (unsafe { card_1_1(card, what) }) else {
        return;
    };
    if out.is_null() {
        return misuse(format!("{what}: null"));
    }
    if !is(unsafe { &(*out).head }, PROPERTIES_2, what) {
        return;
    }
    let mut name = [0; 256];
    name[..8].copy_from_slice(b"stand-in");
    let properties = VkPhysicalDeviceProperties {
        apiVersion: CARD_API,
        driverVersion: 1,
        vendorID: card.vendor,
        deviceID: 0x744c,
        deviceType: 2, // discrete
        deviceName: name,
        pipelineCacheUUID: [0x5A; 16],
        // Not looked at, but written, as by a driver.
        limits: [0xA5A5_A5A5_A5A5_A5A5; 63],
        sparseProperties: [1; 5],
    };
    unsafe { (&raw mut (*out).properties).write(properties) };
    for p in unsafe { chain((*out).head.pNext, what) } {
        match unsafe { (*p).sType } {
            PCI_BUS_INFO_PROPERTIES if card.extensions.contains(&PCI_BUS_INFO) => unsafe {
                let p = p
                    .cast_mut()
                    .cast::<VkPhysicalDevicePCIBusInfoPropertiesEXT>();
                (*p).pciDomain = 0;
                [(*p).pciBus, (*p).pciDevice, (*p).pciFunction] = card.slot;
            },
            PCI_BUS_INFO_PROPERTIES => {
                misuse(format!("{what}: the card lacks {PCI_BUS_INFO:?}"));
            }
            kind => misuse(format!("{what}: unknown struct {kind} behind it")),
        }
    }
}

unsafe extern "system" fn vkGetPhysicalDeviceQueueFamilyProperties(
    card: Handle,
    n: *mut u32,
    out: *mut VkQueueFamilyProperties,
) {
    let what = "vkGetPhysicalDeviceQueueFamilyProperties";
    if unsafe { live::<Physical>(card, PHYSICAL, what) }.is_some() {
        unsafe { give(&FAMILIES, n, out, what) };
    }
}

impl Switches {
    /// Whether it may be used with this version, or else by its extension.
    fn known(&self, api: u32, extensions: &[&CStr]) -> bool {
        api.min(CARD_API) >= self.core || extensions.contains(&self.extension)
    }
}

/// The switches of a struct, which follow its header.
fn switches(p: *const Head) -> *mut u32 {
    p.wrapping_add(1).cast_mut().cast()
}

unsafe extern "system" fn vkGetPhysicalDeviceFeatures2(card: Handle, out: *mut Head) {
    let what = "vkGetPhysicalDeviceFeatures2";
    let Some(card) = (unsafe { card_1_1(card, what) }) else {
        return;
    };
    let Some(head) = (unsafe { out.cast_const().as_ref() }) else {
        return misuse(format!("{what}: null"));
    };
    if !is(head, FEATURES_2, what) {
        return;
    }
    let write = |p: *const Head, on: &[u32]| unsafe {
        std::ptr::copy_nonoverlapping(on.as_ptr(), switches(p), on.len());
    };
    write(out, &FEATURES);
    for p in unsafe { chain(head.pNext, what) } {
        let kind = unsafe { (*p).sType };
        match SWITCHES.iter().find(|s| s.kind == kind) {
            Some(s) if s.known(card.api, &card.extensions) => write(p, s.on),
            Some(s) => misuse(format!(
                "{what}: {}, but the card lacks {:?}",
                s.name, s.extension
            )),
            None => misuse(format!("{what}: unknown struct {kind} behind it")),
        }
    }
}

/// Whether the card reports every switch that is on.
unsafe fn reported(asked: *const u32, on: &[u32], name: &str) -> bool {
    let mut ok = true;
    for (i, &has) in on.iter().enumerate() {
        let asked = unsafe { *asked.add(i) };
        if asked > 1 {
            misuse(format!("{name}: switch {i} is {asked:#x}"));
        }
        if asked != 0 && has == 0 {
            misuse(format!("{name}: switch {i} is on, but not on the card"));
            ok = false;
        }
    }
    ok
}

unsafe fn check_queues(info: &VkDeviceCreateInfo) {
    let n = info.queueCreateInfoCount;
    let mut seen = Vec::new();
    let mut works = false;
    for q in unsafe { list(info.pQueueCreateInfos, n, "pQueueCreateInfos") } {
        let at = q.queueFamilyIndex;
        let what = format!("VkDeviceQueueCreateInfo of family {at}");
        if !unsafe { lone(&q.head, DEVICE_QUEUE_CREATE_INFO, &what) } {
            continue;
        }
        if q.flags != 0 {
            misuse(format!("{what}: flags {:#x}", q.flags));
        }
        if seen.contains(&at) {
            misuse(format!("{what}: given twice"));
        }
        seen.push(at);
        let Some(family) = FAMILIES.get(at as usize) else {
            misuse(format!("{what}: there is none"));
            continue;
        };
        works |= family.queueFlags & (GRAPHICS | COMPUTE) != 0;
        if !(1..=family.queueCount).contains(&q.queueCount) {
            let (asked, has) = (q.queueCount, family.queueCount);
            misuse(format!("{what}: {asked} queues of {has}"));
            // How many priorities there are to read is anyone's guess.
            continue;
        }
        for p in unsafe { list(q.pQueuePriorities, q.queueCount, &what) } {
            if !(0.0..=1.0).contains(p) {
                misuse(format!("{what}: priority {p}"));
            }
        }
    }
    check(works, "vkCreateDevice: no queue that draws or computes");
}

unsafe extern "system" fn vkCreateDevice(
    card: Handle,
    info: *const VkDeviceCreateInfo,
    _: *const c_void,
    out: *mut Handle,
) -> i32 {
    let what = "vkCreateDevice";
    let Some(physical) = (unsafe { live::<Physical>(card, PHYSICAL, what) }) else {
        return INITIALIZATION_FAILED;
    };
    let Some(info) = (unsafe { info.as_ref() }).filter(|_| !out.is_null()) else {
        misuse(format!("{what}: null"));
        return INITIALIZATION_FAILED;
    };
    if !is(&info.head, DEVICE_CREATE_INFO, what) {
        return INITIALIZATION_FAILED;
    }
    check(info.flags == 0, "vkCreateDevice: flags");
    unsafe { check_queues(info) };

    let (names, n) = (info.ppEnabledExtensionNames, info.enabledExtensionCount);
    let mut enabled: Vec<&CStr> = Vec::new();
    let mut rc = SUCCESS;
    for &name in unsafe { list(names, n, "ppEnabledExtensionNames") } {
        if name.is_null() {
            misuse(format!("{what}: an extension without a name"));
            continue;
        }
        let name = unsafe { CStr::from_ptr(name) };
        if enabled.contains(&name) {
            misuse(format!("{what}: {name:?} given twice"));
        }
        if !physical.extensions.contains(&name) {
            misuse(format!("{what}: the card lacks {name:?}"));
            rc = EXTENSION_NOT_PRESENT;
        }
        enabled.push(name);
    }

    let mut all_there = true;
    let core = "VkPhysicalDeviceFeatures";
    if !info.pEnabledFeatures.is_null() {
        all_there &= unsafe { reported(info.pEnabledFeatures, &FEATURES, core) };
    }
    for p in unsafe { chain(info.head.pNext, what) } {
        let kind = unsafe { (*p).sType };
        if kind == FEATURES_2 {
            if !info.pEnabledFeatures.is_null() {
                misuse(format!("{what}: features given both ways"));
            }
            all_there &= unsafe { reported(switches(p), &FEATURES, core) };
            continue;
        }
        let Some(s) = SWITCHES.iter().find(|s| s.kind == kind) else {
            misuse(format!("{what}: unknown struct {kind} behind it"));
            continue;
        };
        if !s.known(physical.api, &enabled) {
            misuse(format!(
                "{what}: {} without {:?} enabled",
                s.name, s.extension
            ));
        }
        // To a card that does not know the struct, nothing in it is there.
        let none = vec![0; s.on.len()];
        let on = if s.known(physical.api, &physical.extensions) {
            s.on
        } else {
            &none
        };
        all_there &= unsafe { reported(switches(p), on, s.name) };
    }
    if rc == SUCCESS && !all_there {
        rc = FEATURE_NOT_PRESENT;
    }
    if rc != SUCCESS {
        return rc;
    }

    let owner = |&i: &usize| {
        // SAFETY: an instance of `MADE`.
        let it = unsafe { &*(i as *const Instance) };
        it.cards.contains(&(card as usize))
    };
    let device = Device {
        magic: AtomicU32::new(DEVICE),
        number: physical.number,
        instance: alive(INSTANCE).into_iter().find(owner).unwrap_or(0),
    };
    unsafe { *out = make(device, DEVICE) };
    SUCCESS
}

unsafe extern "system" fn vkDestroyDevice(device: Handle, _: *const c_void) {
    if device.is_null() {
        return;
    }
    if let Some(it) = unsafe { live::<Device>(device, DEVICE, "vkDestroyDevice") } {
        it.magic.store(0, Ordering::SeqCst);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn vkGetInstanceProcAddr(
    instance: Handle,
    name: *const c_char,
) -> *const c_void {
    let what = "vkGetInstanceProcAddr";
    if name.is_null() {
        misuse(format!("{what}: no name"));
        return null();
    }
    let name = unsafe { CStr::from_ptr(name) }.to_bytes();
    if instance.is_null() {
        return match name {
            b"vkCreateInstance" => vkCreateInstance as *const c_void,
            _ => null(),
        };
    }
    if unsafe { live::<Instance>(instance, INSTANCE, what) }.is_none() {
        return null();
    }
    macro_rules! among {
        ($($f:ident),*) => {
            $(if name == stringify!($f).as_bytes() {
                return $f as *const c_void;
            })*
        };
    }
    among!(
        vkDestroyInstance,
        vkEnumeratePhysicalDevices,
        vkGetPhysicalDeviceProperties2,
        vkEnumerateDeviceExtensionProperties,
        vkGetPhysicalDeviceQueueFamilyProperties,
        vkGetPhysicalDeviceFeatures2,
        vkCreateDevice,
        vkDestroyDevice
    );
    null()
}
