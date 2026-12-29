//! Intel's cards and AMD's through `OpenCL`: a [`Driver`] for
//! [`gpu::driver::ComputeDevice`].
//!
//! `OpenCL` is further from CUDA than HIP is, but it has a counterpart for each
//! call the device makes. The kernels' parameter blocks are full of plain
//! addresses, as CUDA has them, and there are two ways to such memory: Intel's
//! unified shared memory extension, and the shared virtual memory of `OpenCL`
//! 2.0, which is what AMD's drivers have ([`Memory`]). What differs is wrapped
//! here:
//!
//! - a call names its context, so the current one is kept for each thread;
//! - an event belongs to one command, so ours holds the last marker's;
//! - a kernel holds its arguments, so setting them and launching is one step
//!   under a lock;
//! - work is handed to the card when something is about to wait for it.
//!
//! There are two drivers for AMD's cards. ROCm's takes no SPIR-V, only machine
//! code, so it gets the object for the card's chip from the bundle that HIP
//! loads. Mesa's (rusticl) takes the SPIR-V that Intel's does. A card that both
//! run is used through the first that can.
//!
//! Needs an `OpenCL` loader and a driver at run time (`intel-opencl-icd`,
//! `rocm-opencl-runtime` or `mesa-opencl-icd`), nothing at build time.

#![allow(
    clippy::wildcard_imports,
    reason = "the table of driver calls and its types"
)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::os::raw::{c_int, c_uchar, c_uint};
use std::ptr::{null, null_mut};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError, RwLock};

use anyhow::{Context, Result};

use gpu::cards::{GpuDevice, GpuVendor};
use gpu::driver::{Driver, Opened, api::*, env_is_on};

/// `OpenCL`.
pub static DRIVER: Driver = Driver {
    name: "opencl",
    fixed_block: false,
    open: api,
    ordinals,
    image,
};

/// The source of a stand-in for the loader and its drivers, for a test to
/// compile.
#[cfg(feature = "stand-in")]
#[doc(hidden)]
pub const STAND_IN: &str = include_str!("standin.rs");

/// SPIR-V, or for an AMD driver that takes none the bundle of machine code (in
/// a build with AMD's cards), after its length, which neither says.
fn image(ctx: CUcontext, name: &'static str) -> Result<Vec<u8>> {
    #[cfg(feature = "amd")]
    let words = if takes_spirv(ctx) {
        kernels::spirv(name)?
    } else {
        kernels::amd(name)?
    };
    #[cfg(not(feature = "amd"))]
    let words = {
        let _ = ctx;
        kernels::spirv(name)?
    };
    let mut image = (words.len() as u64).to_ne_bytes().to_vec();
    image.extend_from_slice(&words);
    Ok(image)
}

/// An opaque `OpenCL` object.
type Cl = *mut c_void;
type Event = *mut c_void;

const NOT_FOUND: c_int = -1;
const COMPILER_NOT_AVAILABLE: c_int = -3;
const OUT_OF_HOST_MEMORY: c_int = -6;
const MEM_OBJECT_ALLOCATION_FAILURE: c_int = -4;
const INVALID_VALUE: c_int = -30;
const INVALID_BINARY: c_int = -42;
const INVALID_WORK_GROUP_SIZE: c_int = -54;
const INVALID_OPERATION: c_int = -59;

const DEVICE_TYPE_GPU: u64 = 1 << 2;
const DEVICE_TYPE_ALL: u64 = 0xFFFF_FFFF;
const DEVICE_VENDOR_ID: c_uint = 0x1001;
const DEVICE_SINGLE_FP_CONFIG: c_uint = 0x101B;
const DEVICE_NAME: c_uint = 0x102B;
const DEVICE_EXTENSIONS: c_uint = 0x1030;
const DEVICE_SVM_CAPABILITIES: c_uint = 0x1053;
const DEVICE_IL_VERSION: c_uint = 0x105B;
/// `CL_DEVICE_PCI_BUS_INFO_KHR`: domain, bus, device, function.
const DEVICE_PCI_BUS_INFO: c_uint = 0x410F;
/// `CL_DEVICE_TOPOLOGY_AMD`: a type, 1 for PCI, and then 20 bytes of which the
/// last three are bus, device and function.
const DEVICE_TOPOLOGY_AMD: c_uint = 0x4037;
const FP_CORRECTLY_ROUNDED_DIVIDE_SQRT: u64 = 1 << 7;
const INTEL: c_uint = 0x8086;
const AMD: c_uint = 0x1002;
const SVM_COARSE_GRAIN_BUFFER: u64 = 1 << 0;
const SVM_FINE_GRAIN_BUFFER: u64 = 1 << 1;
const MEM_READ_WRITE: u64 = 1 << 0;
const MEM_SVM_FINE_GRAIN_BUFFER: u64 = 1 << 10;
const PROGRAM_BUILD_LOG: c_uint = 0x1183;
const KERNEL_WORK_GROUP_SIZE: c_uint = 0x11B0;
const EVENT_COMMAND_EXECUTION_STATUS: c_uint = 0x11D3;
/// `CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL`: the kernel follows
/// addresses it was not given as arguments.
const KERNEL_INDIRECT_DEVICE_ACCESS: c_uint = 0x4201;
/// `CL_KERNEL_EXEC_INFO_SVM_PTRS`: the shared memory a kernel reaches by
/// addresses it was not given as arguments, by name.
const KERNEL_SVM_PTRS: c_uint = 0x11B6;
/// Items in a group where the entry points have it built in, as AMD's machine
/// code does (`BLOCK` in `rivet-kernels`).
const BUILT_IN_GROUP: usize = 128;

macro_rules! cl {
    ($($field:ident = $symbol:literal : fn($($arg:ty),*) -> $ret:ty;)*) => {
        struct OpenCl {
            $($field: unsafe extern "C" fn($($arg),*) -> $ret,)*
            // Never unloaded: the table outlives every device.
            _lib: libloading::Library,
        }

        impl OpenCl {
            fn load() -> Result<Self> {
                let mut found = None;
                for name in ["libOpenCL.so.1", "libOpenCL.so", "OpenCL.dll"] {
                    // SAFETY: the loader's initialisers are its own.
                    if let Ok(lib) = unsafe { libloading::Library::new(name) } {
                        found = Some(lib);
                        break;
                    }
                }
                let lib = found.context("loading the OpenCL loader, libOpenCL.so.1")?;
                Ok(OpenCl {
                    $($field: *unsafe {
                        // SAFETY: the signature is that of CL/cl.h.
                        lib.get::<unsafe extern "C" fn($($arg),*) -> $ret>($symbol.as_bytes())
                    }
                    .with_context(|| format!("libOpenCL has no {}", $symbol))?,)*
                    _lib: lib,
                })
            }
        }
    };
}

cl! {
    platforms = "clGetPlatformIDs": fn(c_uint, *mut Cl, *mut c_uint) -> c_int;
    devices = "clGetDeviceIDs": fn(Cl, u64, c_uint, *mut Cl, *mut c_uint) -> c_int;
    device_info = "clGetDeviceInfo": fn(Cl, c_uint, usize, *mut c_void, *mut usize) -> c_int;
    extension = "clGetExtensionFunctionAddressForPlatform": fn(Cl, *const c_char) -> *mut c_void;
    create_context = "clCreateContext": fn(*const isize, c_uint, *const Cl, *const c_void, *mut c_void, *mut c_int) -> Cl;
    release_context = "clReleaseContext": fn(Cl) -> c_int;
    create_queue = "clCreateCommandQueueWithProperties": fn(Cl, Cl, *const u64, *mut c_int) -> Cl;
    release_queue = "clReleaseCommandQueue": fn(Cl) -> c_int;
    program_il = "clCreateProgramWithIL": fn(Cl, *const c_void, usize, *mut c_int) -> Cl;
    program_binary = "clCreateProgramWithBinary": fn(Cl, c_uint, *const Cl, *const usize, *const *const c_uchar, *mut c_int, *mut c_int) -> Cl;
    build = "clBuildProgram": fn(Cl, c_uint, *const Cl, *const c_char, *const c_void, *mut c_void) -> c_int;
    build_info = "clGetProgramBuildInfo": fn(Cl, Cl, c_uint, usize, *mut c_void, *mut usize) -> c_int;
    release_program = "clReleaseProgram": fn(Cl) -> c_int;
    create_kernel = "clCreateKernel": fn(Cl, *const c_char, *mut c_int) -> Cl;
    release_kernel = "clReleaseKernel": fn(Cl) -> c_int;
    kernel_info = "clGetKernelWorkGroupInfo": fn(Cl, Cl, c_uint, usize, *mut c_void, *mut usize) -> c_int;
    exec_info = "clSetKernelExecInfo": fn(Cl, c_uint, usize, *const c_void) -> c_int;
    set_arg = "clSetKernelArg": fn(Cl, c_uint, usize, *const c_void) -> c_int;
    range = "clEnqueueNDRangeKernel": fn(Cl, Cl, c_uint, *const usize, *const usize, *const usize, c_uint, *const Event, *mut Event) -> c_int;
    marker = "clEnqueueMarkerWithWaitList": fn(Cl, c_uint, *const Event, *mut Event) -> c_int;
    wait = "clWaitForEvents": fn(c_uint, *const Event) -> c_int;
    event_info = "clGetEventInfo": fn(Event, c_uint, usize, *mut c_void, *mut usize) -> c_int;
    release_event = "clReleaseEvent": fn(Event) -> c_int;
    flush = "clFlush": fn(Cl) -> c_int;
    finish = "clFinish": fn(Cl) -> c_int;
    svm_alloc = "clSVMAlloc": fn(Cl, u64, usize, c_uint) -> *mut c_void;
    svm_free = "clSVMFree": fn(Cl, *mut c_void) -> ();
    svm_set_arg = "clSetKernelArgSVMPointer": fn(Cl, c_uint, *const c_void) -> c_int;
    svm_copy = "clEnqueueSVMMemcpy": fn(Cl, c_uint, *mut c_void, *const c_void, usize, c_uint, *const Event, *mut Event) -> c_int;
    svm_fill = "clEnqueueSVMMemFill": fn(Cl, *mut c_void, *const c_void, usize, usize, c_uint, *const Event, *mut Event) -> c_int;
}

/// How a context's memory is had.
enum Memory {
    /// `cl_intel_unified_shared_memory`, whose kernels may follow any address.
    Unified(Unified),
    /// `OpenCL` 2.0's, whose kernels are told what they may reach.
    Virtual(Virtual),
}

/// `OpenCL` 2.0's shared virtual memory. Buffers are coarse-grained: they are the
/// card's, and are only copied to and from.
#[derive(Default)]
struct Virtual {
    /// Whether the host's side of a copy can be shared memory too, which the
    /// driver then need not stage. Else it is plain memory, which a copy may
    /// also name.
    fine: bool,
    /// The buffers there are. Launching reads it, so that none goes while a
    /// launch names it.
    live: RwLock<Live>,
    /// The host's blocks that are plain memory, with their sizes.
    plain: Mutex<HashMap<usize, usize>>,
    /// The queues there are: a buffer is freed when none has work left, since
    /// a queued kernel names every buffer there was.
    queues: Mutex<Vec<usize>>,
}

/// The buffers in use, and a number that changes with them.
#[derive(Default)]
struct Live {
    buffers: Vec<usize>,
    version: u64,
}

/// The calls of `cl_intel_unified_shared_memory`.
#[derive(Clone, Copy)]
struct Unified {
    device_alloc:
        unsafe extern "C" fn(Cl, Cl, *const u64, usize, c_uint, *mut c_int) -> *mut c_void,
    host_alloc: unsafe extern "C" fn(Cl, *const u64, usize, c_uint, *mut c_int) -> *mut c_void,
    free: unsafe extern "C" fn(Cl, *mut c_void) -> c_int,
    set_arg: unsafe extern "C" fn(Cl, c_uint, *const c_void) -> c_int,
    copy: unsafe extern "C" fn(
        Cl,
        c_uint,
        *mut c_void,
        *const c_void,
        usize,
        c_uint,
        *const Event,
        *mut Event,
    ) -> c_int,
    fill: unsafe extern "C" fn(
        Cl,
        *mut c_void,
        *const c_void,
        usize,
        usize,
        c_uint,
        *const Event,
        *mut Event,
    ) -> c_int,
}

#[derive(Clone, Copy)]
struct Card {
    platform: Cl,
    device: Cl,
}

/// What a `CUcontext` points to.
struct ClContext {
    card: Card,
    raw: Cl,
    memory: Memory,
}

/// What a `CUmodule` points to.
struct Module {
    device: Cl,
    program: Cl,
    /// Items in a group, if the kernels say.
    group: Option<usize>,
    /// By name, for every device object on the card: launching is locked.
    kernels: Mutex<HashMap<CString, Box<Kernel>>>,
}

/// What a `CUfunction` points to.
struct Kernel {
    raw: Cl,
    device: Cl,
    group: Option<usize>,
    /// Held for a launch; the version of [`Live`] the kernel was told of.
    launch: Mutex<Option<u64>>,
}

/// What a `CUevent` points to: the last marker, or null.
struct Mark(Mutex<Event>);

thread_local! {
    /// The contexts made current on this thread, the last one in force.
    static CURRENT: RefCell<Vec<*const ClContext>> = const { RefCell::new(Vec::new()) };
}

fn locked<T: ?Sized>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The loader, loaded once. A failure is not kept: it costs a file lookup.
fn cl() -> Result<&'static OpenCl> {
    static CL: OnceLock<OpenCl> = OnceLock::new();
    if let Some(c) = CL.get() {
        return Ok(c);
    }
    let loaded = OpenCl::load()?;
    Ok(CL.get_or_init(|| loaded))
}

/// Runs `f` with the loader and the thread's current context.
fn with(f: impl FnOnce(&OpenCl, &ClContext) -> c_int) -> CUresult {
    let current = CURRENT.with_borrow(|c| c.last().copied());
    match (cl(), current) {
        // SAFETY: the device keeps a context alive while it is current.
        (Ok(cl), Some(ctx)) => result(f(cl, unsafe { &*ctx })),
        _ => result(INVALID_VALUE),
    }
}

/// Runs `f` with the loader.
fn call(f: impl FnOnce(&OpenCl) -> c_int) -> CUresult {
    cl().map_or(result(INVALID_VALUE), |cl| result(f(cl)))
}

/// An `OpenCL` error, which is negative, as the table's: positive, apart from
/// CUDA's two that the device acts on.
fn result(rc: c_int) -> CUresult {
    match rc {
        0 => 0,
        // No memory for an object, or for resources.
        -6..=-4 => OUT_OF_MEMORY,
        rc if rc < 0 => 1000 - rc,
        rc => rc,
    }
}

unsafe fn device_info<T: Copy + Default>(cl: &OpenCl, d: Cl, what: c_uint) -> Option<T> {
    let mut v = T::default();
    let rc = unsafe { (cl.device_info)(d, what, size_of::<T>(), (&raw mut v).cast(), null_mut()) };
    (rc == 0).then_some(v)
}

/// The cards, Intel's and then AMD's, each in `OpenCL`'s order. With
/// `RIVET_OPENCL_ANY=1` any device of any vendor, for tests on a CPU.
fn cards(cl: &OpenCl) -> Vec<Card> {
    let any = env_is_on("RIVET_OPENCL_ANY");
    let kind = if any {
        DEVICE_TYPE_ALL
    } else {
        DEVICE_TYPE_GPU
    };
    let mut found = Vec::new();
    // SAFETY: each list is as long as its count says.
    unsafe {
        let mut n = 0;
        (cl.platforms)(0, null_mut(), &raw mut n);
        let mut platforms = vec![null_mut(); n as usize];
        if n == 0 || (cl.platforms)(n, platforms.as_mut_ptr(), null_mut()) != 0 {
            return found;
        }
        for platform in platforms {
            let mut n = 0;
            (cl.devices)(platform, kind, 0, null_mut(), &raw mut n);
            let mut devices = vec![null_mut(); n as usize];
            if n == 0 || (cl.devices)(platform, kind, n, devices.as_mut_ptr(), null_mut()) != 0 {
                continue;
            }
            found.extend(devices.into_iter().map(|device| Card { platform, device }));
        }
    }
    if !any {
        found.retain(|&c| matches!(vendor(cl, c), INTEL | AMD));
        found.sort_by_key(|&c| vendor(cl, c) != INTEL);
    }
    found
}

fn vendor(cl: &OpenCl, card: Card) -> c_uint {
    // SAFETY: one word.
    unsafe { device_info(cl, card.device, DEVICE_VENDOR_ID) }.unwrap_or(0)
}

/// The slot a card is in, as `0000:04:00.0`.
fn slot(cl: &OpenCl, card: Card) -> Option<String> {
    // SAFETY: four words, and 24 bytes, as the extensions have them.
    unsafe {
        let at = device_info::<[c_uint; 4]>(cl, card.device, DEVICE_PCI_BUS_INFO);
        if let Some([domain, bus, device, _]) = at {
            return Some(format!("{domain:04x}:{bus:02x}:{device:02x}.0"));
        }
        let at = device_info::<[u8; 24]>(cl, card.device, DEVICE_TOPOLOGY_AMD)?;
        let pci = at[..4] == 1u32.to_ne_bytes();
        pci.then(|| format!("0000:{:02x}:{:02x}.0", at[21], at[22]))
    }
}

/// Why an AMD card's driver cannot run the kernels, if it cannot.
fn refusal(cl: &OpenCl, card: Card) -> Option<String> {
    let name = text(cl, card, DEVICE_NAME);
    if text(cl, card, DEVICE_IL_VERSION).is_empty() && chip_object(&name).is_none() {
        return Some(format!(
            "{name}: its driver takes no SPIR-V, and there is no machine code for the chip"
        ));
    }
    let coarse = svm(cl, card) & SVM_COARSE_GRAIN_BUFFER != 0;
    (!coarse && !has_unified(cl, card))
        .then(|| format!("{name}: its driver has no shared virtual memory"))
}

fn svm(cl: &OpenCl, card: Card) -> u64 {
    // SAFETY: a bit field of 64 bits.
    unsafe { device_info(cl, card.device, DEVICE_SVM_CAPABILITIES) }.unwrap_or(0)
}

fn has_unified(cl: &OpenCl, card: Card) -> bool {
    text(cl, card, DEVICE_EXTENSIONS).contains("cl_intel_unified_shared_memory")
}

/// The object in the bundle that runs on a chip, by ROCm's name for the chip
/// (`gfx1100`, `gfx90a:sramecc+:xnack-`): its own, or its family's, which are
/// the processors LLVM lists for each generic target.
fn chip_object(name: &str) -> Option<&'static str> {
    let chip = name.split(':').next()?.trim();
    Some(match chip {
        "gfx803" => "gfx803",
        "gfx900" | "gfx902" | "gfx904" | "gfx906" | "gfx909" | "gfx90c" => "gfx9-generic",
        "gfx90a" => "gfx90a",
        "gfx942" | "gfx950" => "gfx9-4-generic",
        "gfx1010" | "gfx1011" | "gfx1012" | "gfx1013" => "gfx10-1-generic",
        _ if chip.len() == 7 && chip.starts_with("gfx103") => "gfx10-3-generic",
        _ if chip.len() == 7 && chip.starts_with("gfx11") => "gfx11-generic",
        "gfx1200" | "gfx1201" => "gfx12-generic",
        _ => return None,
    })
}

/// The object for `chip` in a clang offload bundle.
fn object_in<'a>(bundle: &'a [u8], chip: &str) -> Option<&'a [u8]> {
    const MAGIC: &[u8] = b"__CLANG_OFFLOAD_BUNDLE__";
    let word = |at: usize| {
        let bytes = bundle.get(at..at + 8)?.try_into().ok()?;
        usize::try_from(u64::from_le_bytes(bytes)).ok()
    };
    if !bundle.starts_with(MAGIC) {
        return None;
    }
    let wanted = format!("hipv4-amdgcn-amd-amdhsa--{chip}");
    let mut at = MAGIC.len() + 8;
    for _ in 0..word(MAGIC.len())? {
        let (offset, size, name) = (word(at)?, word(at + 8)?, word(at + 16)?);
        if bundle.get(at + 24..)?.get(..name)? == wanted.as_bytes() {
            return bundle.get(offset..)?.get(..size);
        }
        at += 24 + name;
    }
    None
}

/// `OpenCL`'s numbers for a card, one for each driver that can run it: by its
/// slot, or for want of one by its place among its vendor's in a driver's list.
fn ordinals(gpu: &GpuDevice) -> Result<Vec<u32>> {
    let cl = cl()?;
    let cards = cards(cl);
    let pci = &gpu.host_pci_address;
    let intel = gpu.vendor == GpuVendor::Intel;
    if intel && pci.is_empty() {
        return Ok(vec![gpu.vendor_index]);
    }
    let any = env_is_on("RIVET_OPENCL_ANY");
    let ours = |c: Card| any || vendor(cl, c) == if intel { INTEL } else { AMD };
    let mut refusals = Vec::new();
    let mut found = Vec::new();
    for (i, &card) in cards.iter().enumerate() {
        let here = if pci.is_empty() {
            let before = cards[..i].iter().filter(|c| c.platform == card.platform);
            before.filter(|&&c| ours(c)).count() == gpu.vendor_index as usize
        } else {
            slot(cl, card).is_some_and(|at| gpu::cards::same_slot(&at, pci))
        };
        if !ours(card) || !here {
            continue;
        }
        match (!intel).then(|| refusal(cl, card)).flatten() {
            Some(why) => refusals.push(why),
            None => found.push(i as u32),
        }
    }
    if !found.is_empty() {
        return Ok(found);
    }
    let (vendor, driver) = if intel {
        ("Intel", "intel-opencl-icd")
    } else {
        (
            "AMD",
            "rocm-opencl-runtime, or mesa-opencl-icd with RUSTICL_ENABLE=radeonsi,",
        )
    };
    if !refusals.is_empty() {
        anyhow::bail!(
            "OpenCL cannot use the {vendor} GPU at {pci}: {}",
            refusals.join("; ")
        );
    }
    anyhow::bail!(
        "OpenCL does not run the {vendor} GPU at {pci}: {} card(s) it does (is {driver} installed?)",
        cards.iter().filter(|&&c| ours(c)).count()
    )
}

/// Whether the card a context is on takes SPIR-V; if not, it is given the
/// bundle of machine code.
#[cfg(feature = "amd")]
fn takes_spirv(ctx: CUcontext) -> bool {
    // SAFETY: a live context of this file's.
    let card = unsafe { (*ctx.cast::<ClContext>()).card };
    cl().is_ok_and(|cl| !text(cl, card, DEVICE_IL_VERSION).is_empty() || vendor(cl, card) != AMD)
}

/// The table. The library is kept by this crate.
fn api() -> Result<Opened> {
    cl()?;
    let api = Api {
        runtime: "OpenCl",
        call: |what| match what.strip_prefix("cu") {
            Some(call) => format!("OpenCL, for {call},"),
            None => what.into(),
        },
        free_all: Some(free_all),
        init,
        device_get,
        ctx_create,
        ctx_destroy,
        ctx_push,
        ctx_pop,
        module_load,
        module_unload,
        module_function,
        func_attribute,
        stream_create,
        stream_destroy,
        stream_sync,
        event_create,
        event_destroy,
        event_record,
        event_query,
        event_sync,
        mem_alloc,
        mem_free,
        host_alloc,
        host_free,
        copy_htod,
        copy_dtoh,
        memset,
        launch,
        error_name,
    };
    Ok((api, None))
}

unsafe extern "C" fn init(_: c_uint) -> CUresult {
    0
}

unsafe extern "C" fn device_get(d: *mut CUdevice, i: c_int) -> CUresult {
    call(|cl| {
        if i < 0 || i as usize >= cards(cl).len() {
            return NOT_FOUND;
        }
        unsafe { *d = i };
        0
    })
}

/// The shared memory of a card: Intel's extension where there is one.
unsafe fn memory_of(cl: &OpenCl, card: Card) -> Option<Memory> {
    // AMD's drivers may know the names of calls they do not have.
    let unified = vendor(cl, card) != AMD || has_unified(cl, card);
    if unified && let Some(calls) = unsafe { unified_calls(cl, card) } {
        return Some(Memory::Unified(calls));
    }
    // Intel's drivers that are too old for it are too old for the kernels.
    if vendor(cl, card) == INTEL {
        return None;
    }
    let has = svm(cl, card);
    (has & SVM_COARSE_GRAIN_BUFFER != 0).then(|| {
        Memory::Virtual(Virtual {
            fine: has & SVM_FINE_GRAIN_BUFFER != 0,
            ..Virtual::default()
        })
    })
}

unsafe fn unified_calls(cl: &OpenCl, card: Card) -> Option<Unified> {
    macro_rules! find {
        ($name:literal) => {{
            // SAFETY: a name, and the platform the card is of.
            let f = unsafe { (cl.extension)(card.platform, $name.as_ptr()) };
            if f.is_null() {
                return None;
            }
            // SAFETY: the signature is the extension's.
            #[allow(clippy::missing_transmute_annotations)]
            unsafe {
                std::mem::transmute::<*mut c_void, _>(f)
            }
        }};
    }
    Some(Unified {
        device_alloc: find!(c"clDeviceMemAllocINTEL"),
        host_alloc: find!(c"clHostMemAllocINTEL"),
        free: find!(c"clMemFreeINTEL"),
        set_arg: find!(c"clSetKernelArgMemPointerINTEL"),
        copy: find!(c"clEnqueueMemcpyINTEL"),
        fill: find!(c"clEnqueueMemFillINTEL"),
    })
}

unsafe extern "C" fn ctx_create(ctx: *mut CUcontext, _: c_uint, d: CUdevice) -> CUresult {
    call(|cl| unsafe {
        let Some(&card) = cards(cl).get(d as usize) else {
            return NOT_FOUND;
        };
        let Some(memory) = memory_of(cl, card) else {
            tracing::warn!(card = %text(cl, card, DEVICE_NAME), "this OpenCL has no shared memory");
            return NOT_FOUND;
        };
        let mut rc = 0;
        let raw = (cl.create_context)(
            null(),
            1,
            &raw const card.device,
            null(),
            null_mut(),
            &raw mut rc,
        );
        if rc == 0 {
            let made = Box::into_raw(Box::new(ClContext { card, raw, memory }));
            CURRENT.with_borrow_mut(|c| c.push(made));
            *ctx = made.cast();
            tracing::debug!(
                card = %text(cl, card, DEVICE_NAME),
                takes = %text(cl, card, DEVICE_IL_VERSION),
                "OpenCL context"
            );
        }
        rc
    })
}

unsafe extern "C" fn ctx_destroy(ctx: CUcontext) -> CUresult {
    call(|cl| unsafe { (cl.release_context)(Box::from_raw(ctx.cast::<ClContext>()).raw) })
}

unsafe extern "C" fn ctx_push(ctx: CUcontext) -> CUresult {
    CURRENT.with_borrow_mut(|c| c.push(ctx.cast_const().cast()));
    0
}

unsafe extern "C" fn ctx_pop(_: *mut CUcontext) -> CUresult {
    CURRENT.with_borrow_mut(|c| c.pop());
    0
}

/// Runs `f` with a stack that is deep enough for a compiler. LLVM recurses over
/// the code it compiles, inside our call, and a worker thread's 2 MiB are little
/// for the encoders' kernels.
fn on_a_deep_stack(f: impl FnOnce() -> c_int) -> c_int {
    /// The handles in `f` are pointers, which `OpenCL` lets any thread use.
    struct Any<F>(F);
    // SAFETY: as above, and the caller waits for the thread.
    unsafe impl<F> Send for Any<F> {}
    let f = Any(f);
    std::thread::scope(|scope| {
        let run = std::thread::Builder::new()
            .name("opencl-build".into())
            .stack_size(256 << 20)
            .spawn_scoped(scope, move || {
                let f = f;
                (f.0)()
            });
        run.map_or(OUT_OF_HOST_MEMORY, |t| {
            t.join().unwrap_or(OUT_OF_HOST_MEMORY)
        })
    })
}

/// `image` is a length, eight bytes, and then as many of SPIR-V or, for a card
/// that takes none ([`takes_spirv`]), of the bundle of AMD's machine code. The
/// options are the two of CUDA's that `Context::module` gives: a buffer for
/// the log, and its size.
unsafe extern "C" fn module_load(
    module: *mut CUmodule,
    image: *const c_void,
    _: c_uint,
    _: *mut c_int,
    values: *mut *mut c_void,
) -> CUresult {
    with(|cl, ctx| unsafe {
        let device = ctx.card.device;
        let len = image.cast::<u64>().read_unaligned() as usize;
        let image = std::slice::from_raw_parts(image.cast::<u8>().add(8), len);
        let mut rc = 0;
        let native = image.starts_with(b"__CLANG");
        let program = if native {
            let name = text(cl, ctx.card, DEVICE_NAME);
            let Some(object) = chip_object(&name).and_then(|chip| object_in(image, chip)) else {
                tracing::warn!(chip = name, "no machine code for this chip");
                return INVALID_BINARY;
            };
            let (len, at) = (object.len(), object.as_ptr());
            (cl.program_binary)(
                ctx.raw,
                1,
                &raw const device,
                &raw const len,
                &raw const at,
                null_mut(),
                &raw mut rc,
            )
        } else if text(cl, ctx.card, DEVICE_IL_VERSION).is_empty() {
            tracing::warn!("this OpenCL takes no SPIR-V");
            return COMPILER_NOT_AVAILABLE;
        } else {
            (cl.program_il)(ctx.raw, image.as_ptr().cast(), len, &raw mut rc)
        };
        if rc != 0 {
            return rc;
        }
        // Division is to be IEEE's, as on the CPU and on the other vendors'
        // cards: an encoder's decisions rest on it.
        let floats = device_info::<u64>(cl, device, DEVICE_SINGLE_FP_CONFIG).unwrap_or(0);
        let options = if native {
            // Compiled already, and so.
            c""
        } else if floats & FP_CORRECTLY_ROUNDED_DIVIDE_SQRT != 0 {
            c"-cl-fp32-correctly-rounded-divide-sqrt"
        } else {
            tracing::warn!(
                "this card does not round division exactly: its packets may differ from another's"
            );
            c""
        };
        let rc = on_a_deep_stack(|| {
            (cl.build)(
                program,
                1,
                &raw const device,
                options.as_ptr(),
                null(),
                null_mut(),
            )
        });
        if rc != 0 {
            let (log, size) = (*values, *values.add(1) as usize);
            (cl.build_info)(program, device, PROGRAM_BUILD_LOG, size, log, null_mut());
            (cl.release_program)(program);
            return rc;
        }
        *module = Box::into_raw(Box::new(Module {
            device,
            program,
            group: native.then_some(BUILT_IN_GROUP),
            kernels: Mutex::default(),
        }))
        .cast();
        0
    })
}

unsafe extern "C" fn module_unload(m: CUmodule) -> CUresult {
    call(|cl| unsafe {
        let m = Box::from_raw(m.cast::<Module>());
        for k in locked(&m.kernels).values() {
            (cl.release_kernel)(k.raw);
        }
        (cl.release_program)(m.program)
    })
}

unsafe extern "C" fn module_function(
    f: *mut CUfunction,
    m: CUmodule,
    name: *const c_char,
) -> CUresult {
    with(|cl, ctx| unsafe {
        let m = &*m.cast::<Module>();
        let name = CStr::from_ptr(name);
        let mut kernels = locked(&m.kernels);
        if let Some(k) = kernels.get(name) {
            *f = (&raw const **k).cast_mut().cast();
            return 0;
        }
        let mut rc = 0;
        let raw = (cl.create_kernel)(m.program, name.as_ptr(), &raw mut rc);
        if rc != 0 {
            return rc;
        }
        let mut rc = 0;
        if let Memory::Unified(_) = ctx.memory {
            let yes: c_uint = 1;
            let what = KERNEL_INDIRECT_DEVICE_ACCESS;
            rc = (cl.exec_info)(raw, what, size_of::<c_uint>(), (&raw const yes).cast());
        }
        if rc == 0
            && let Some(group) = m.group
            && group_limit(cl, raw, m.device).is_none_or(|max| max < group)
        {
            rc = INVALID_WORK_GROUP_SIZE;
        }
        if rc != 0 {
            (cl.release_kernel)(raw);
            return rc;
        }
        let kernel = Box::new(Kernel {
            raw,
            device: m.device,
            group: m.group,
            launch: Mutex::new(None),
        });
        *f = (&raw const *kernel).cast_mut().cast();
        kernels.insert(name.to_owned(), kernel);
        0
    })
}

unsafe extern "C" fn func_attribute(v: *mut c_int, what: c_int, f: CUfunction) -> CUresult {
    call(|cl| unsafe {
        if what != FUNC_MAX_THREADS_PER_BLOCK {
            return INVALID_VALUE;
        }
        let k = &*f.cast::<Kernel>();
        let Some(size) = group_limit(cl, k.raw, k.device) else {
            return INVALID_OPERATION;
        };
        *v = size.min(c_int::MAX as usize) as c_int;
        0
    })
}

/// The most items a kernel takes in a group on a card.
unsafe fn group_limit(cl: &OpenCl, kernel: Cl, device: Cl) -> Option<usize> {
    let mut size = 0usize;
    let at = (&raw mut size).cast();
    let what = KERNEL_WORK_GROUP_SIZE;
    // SAFETY: the answer is one size.
    let rc = unsafe { (cl.kernel_info)(kernel, device, what, size_of::<usize>(), at, null_mut()) };
    (rc == 0).then_some(size)
}

unsafe extern "C" fn stream_create(s: *mut CUstream, _: c_uint) -> CUresult {
    with(|cl, ctx| unsafe {
        let mut rc = 0;
        // No properties: in order.
        *s = (cl.create_queue)(ctx.raw, ctx.card.device, null(), &raw mut rc);
        if rc == 0
            && let Memory::Virtual(v) = &ctx.memory
        {
            locked(&v.queues).push(*s as usize);
        }
        rc
    })
}

unsafe extern "C" fn stream_destroy(s: CUstream) -> CUresult {
    with(|cl, ctx| unsafe {
        if let Memory::Virtual(v) = &ctx.memory {
            locked(&v.queues).retain(|&q| q != s as usize);
        }
        (cl.release_queue)(s)
    })
}

unsafe extern "C" fn stream_sync(s: CUstream) -> CUresult {
    call(|cl| unsafe { (cl.finish)(s) })
}

unsafe extern "C" fn event_create(e: *mut CUevent, _: c_uint) -> CUresult {
    unsafe { *e = Box::into_raw(Box::new(Mark(Mutex::new(null_mut())))).cast() };
    0
}

unsafe extern "C" fn event_destroy(e: CUevent) -> CUresult {
    let mark = unsafe { Box::from_raw(e.cast::<Mark>()) };
    let last = *locked(&mark.0);
    if last.is_null() {
        return 0;
    }
    call(|cl| unsafe { (cl.release_event)(last) })
}

unsafe extern "C" fn event_record(e: CUevent, s: CUstream) -> CUresult {
    call(|cl| unsafe {
        let mut last = locked(&(*e.cast::<Mark>()).0);
        let mut marker = null_mut();
        let rc = (cl.marker)(s, 0, null(), &raw mut marker);
        if rc != 0 {
            return rc;
        }
        let before = std::mem::replace(&mut *last, marker);
        if !before.is_null() {
            (cl.release_event)(before);
        }
        // Someone will ask about it, and nothing need have started yet.
        (cl.flush)(s)
    })
}

unsafe extern "C" fn event_query(e: CUevent) -> CUresult {
    call(|cl| unsafe {
        let last = locked(&(*e.cast::<Mark>()).0);
        if last.is_null() {
            return 0;
        }
        let (what, mut status) = (EVENT_COMMAND_EXECUTION_STATUS, 0 as c_int);
        let at = (&raw mut status).cast();
        match (cl.event_info)(*last, what, size_of::<c_int>(), at, null_mut()) {
            // Complete is 0, a failure negative, and the rest not there yet.
            0 if status > 0 => NOT_READY,
            0 => status,
            rc => rc,
        }
    })
}

unsafe extern "C" fn event_sync(e: CUevent) -> CUresult {
    call(|cl| unsafe {
        // (Only its own device records or destroys it, on the thread that is
        // waiting here.)
        let last = *locked(&(*e.cast::<Mark>()).0);
        if last.is_null() {
            return 0;
        }
        (cl.wait)(1, &raw const last)
    })
}

unsafe extern "C" fn mem_alloc(p: *mut CUdeviceptr, len: usize) -> CUresult {
    with(|cl, ctx| unsafe {
        let mut rc = 0;
        // The alignment is the driver's own, a page or a good part of one; or
        // that of the largest type, 128 bytes, for virtual memory.
        let mem = match &ctx.memory {
            Memory::Unified(m) => {
                (m.device_alloc)(ctx.raw, ctx.card.device, null(), len, 0, &raw mut rc)
            }
            Memory::Virtual(v) => {
                // Under the lock: a launch names every buffer there is.
                let mut live = v.live.write().unwrap_or_else(PoisonError::into_inner);
                let mem = (cl.svm_alloc)(ctx.raw, MEM_READ_WRITE, len, 0);
                if mem.is_null() {
                    return MEM_OBJECT_ALLOCATION_FAILURE;
                }
                live.buffers.push(mem as usize);
                live.version += 1;
                mem
            }
        };
        *p = mem as CUdeviceptr;
        rc
    })
}

unsafe extern "C" fn mem_free(p: CUdeviceptr) -> CUresult {
    unsafe { free_all(&[p]) }
}

/// Frees buffers of the current context at once: for virtual memory each time
/// holds up every stream on the card.
unsafe fn free_all(all: &[CUdeviceptr]) -> CUresult {
    if all.is_empty() {
        return 0;
    }
    with(|cl, ctx| unsafe {
        let mut failed = 0;
        let mut keep = |rc| failed = if failed == 0 { rc } else { failed };
        let v = match &ctx.memory {
            Memory::Unified(m) => {
                for &p in all {
                    keep((m.free)(ctx.raw, p as *mut c_void));
                }
                return failed;
            }
            Memory::Virtual(v) => v,
        };
        // No launch until they are gone, and none left that names them.
        let mut live = v.live.write().unwrap_or_else(PoisonError::into_inner);
        for &q in locked(&v.queues).iter() {
            keep((cl.finish)(q as Cl));
        }
        live.buffers
            .retain(|&b| !all.iter().any(|&p| p as usize == b));
        live.version += 1;
        for &p in all {
            (cl.svm_free)(ctx.raw, p as *mut c_void);
        }
        failed
    })
}

/// Of the host's plain blocks: a page.
fn plain_layout(len: usize) -> Option<std::alloc::Layout> {
    std::alloc::Layout::from_size_align(len.max(1), 4096).ok()
}

unsafe extern "C" fn host_alloc(p: *mut *mut c_void, len: usize, _: c_uint) -> CUresult {
    with(|cl, ctx| unsafe {
        let mut rc = 0;
        *p = match &ctx.memory {
            Memory::Unified(m) => (m.host_alloc)(ctx.raw, null(), len, 0, &raw mut rc),
            Memory::Virtual(v) if v.fine => {
                let flags = MEM_READ_WRITE | MEM_SVM_FINE_GRAIN_BUFFER;
                (cl.svm_alloc)(ctx.raw, flags, len, 0)
            }
            Memory::Virtual(v) => {
                let Some(layout) = plain_layout(len) else {
                    return INVALID_VALUE;
                };
                let mem = std::alloc::alloc_zeroed(layout);
                if !mem.is_null() {
                    locked(&v.plain).insert(mem as usize, len);
                }
                mem.cast()
            }
        };
        if rc == 0 && (*p).is_null() {
            return MEM_OBJECT_ALLOCATION_FAILURE;
        }
        rc
    })
}

unsafe extern "C" fn host_free(p: *mut c_void) -> CUresult {
    with(|cl, ctx| unsafe {
        match &ctx.memory {
            Memory::Unified(m) => return (m.free)(ctx.raw, p),
            Memory::Virtual(v) if v.fine => (cl.svm_free)(ctx.raw, p),
            Memory::Virtual(v) => {
                let Some(len) = locked(&v.plain).remove(&(p as usize)) else {
                    return INVALID_VALUE;
                };
                if let Some(layout) = plain_layout(len) {
                    std::alloc::dealloc(p.cast(), layout);
                }
            }
        }
        0
    })
}

unsafe fn copy(s: CUstream, dst: *mut c_void, src: *const c_void, len: usize) -> CUresult {
    with(|cl, ctx| unsafe {
        let call = match &ctx.memory {
            Memory::Unified(m) => m.copy,
            Memory::Virtual(_) => cl.svm_copy,
        };
        call(s, 0, dst, src, len, 0, null(), null_mut())
    })
}

unsafe extern "C" fn copy_htod(
    dst: CUdeviceptr,
    src: *const c_void,
    len: usize,
    s: CUstream,
) -> CUresult {
    unsafe { copy(s, dst as *mut c_void, src, len) }
}

unsafe extern "C" fn copy_dtoh(
    dst: *mut c_void,
    src: CUdeviceptr,
    len: usize,
    s: CUstream,
) -> CUresult {
    unsafe { copy(s, dst, src as *const c_void, len) }
}

unsafe extern "C" fn memset(p: CUdeviceptr, v: c_uchar, len: usize, s: CUstream) -> CUresult {
    with(|cl, ctx| unsafe {
        let call = match &ctx.memory {
            Memory::Unified(m) => m.fill,
            Memory::Virtual(_) => cl.svm_fill,
        };
        let (p, v) = (p as *mut c_void, (&raw const v).cast());
        call(s, p, v, 1, len, 0, null(), null_mut())
    })
}

unsafe extern "C" fn launch(
    f: CUfunction,
    gx: c_uint,
    _: c_uint,
    _: c_uint,
    bx: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    s: CUstream,
    args: *mut *mut c_void,
    _: *mut *mut c_void,
) -> CUresult {
    with(|cl, ctx| unsafe {
        let k = &*f.cast::<Kernel>();
        let mut told = locked(&k.launch);
        let params = *(*args).cast::<CUdeviceptr>() as *const c_void;
        // The buffers stay until the kernel is queued.
        let live = match &ctx.memory {
            Memory::Unified(_) => None,
            Memory::Virtual(v) => Some(v.live.read().unwrap_or_else(PoisonError::into_inner)),
        };
        let mut rc = match &ctx.memory {
            Memory::Unified(m) => (m.set_arg)(k.raw, 0, params),
            Memory::Virtual(_) => (cl.svm_set_arg)(k.raw, 0, params),
        };
        if let Some(live) = &live
            && rc == 0
            && *told != Some(live.version)
        {
            let size = size_of_val(live.buffers.as_slice());
            rc = (cl.exec_info)(k.raw, KERNEL_SVM_PTRS, size, live.buffers.as_ptr().cast());
            *told = (rc == 0).then_some(live.version);
        }
        for i in 1..3 {
            if rc == 0 {
                rc = (cl.set_arg)(k.raw, i, size_of::<c_uint>(), *args.add(i as usize));
            }
        }
        if rc != 0 {
            return rc;
        }
        let items = gx as usize * bx as usize;
        let group = bx as usize;
        let group = match k.group {
            // Only a lone group may be smaller.
            Some(full) if group > full || (group < full && gx > 1) => {
                return INVALID_WORK_GROUP_SIZE;
            }
            Some(_) => &raw const group,
            // SPIR-V's kernels go by the item's index alone, so how the items
            // are grouped is the driver's to choose.
            None => null(),
        };
        (cl.range)(
            s,
            k.raw,
            1,
            null(),
            &raw const items,
            group,
            0,
            null(),
            null_mut(),
        )
    })
}

unsafe extern "C" fn error_name(rc: CUresult, name: *mut *const c_char) -> CUresult {
    let text = match 1000 - rc {
        -1 => c"CL_DEVICE_NOT_FOUND",
        -3 => c"CL_COMPILER_NOT_AVAILABLE",
        -11 => c"CL_BUILD_PROGRAM_FAILURE",
        -14 => c"CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST",
        -30 => c"CL_INVALID_VALUE",
        -33 => c"CL_INVALID_DEVICE",
        -34 => c"CL_INVALID_CONTEXT",
        -36 => c"CL_INVALID_COMMAND_QUEUE",
        -42 => c"CL_INVALID_BINARY",
        -43 => c"CL_INVALID_BUILD_OPTIONS",
        -45 => c"CL_INVALID_PROGRAM_EXECUTABLE",
        -46 => c"CL_INVALID_KERNEL_NAME",
        -48 => c"CL_INVALID_KERNEL",
        -50 => c"CL_INVALID_ARG_VALUE",
        -52 => c"CL_INVALID_KERNEL_ARGS",
        -54 => c"CL_INVALID_WORK_GROUP_SIZE",
        -59 => c"CL_INVALID_OPERATION",
        -61 => c"CL_INVALID_BUFFER_SIZE",
        _ if rc == OUT_OF_MEMORY => c"CL_OUT_OF_RESOURCES",
        _ => c"an OpenCL error, 1000 more than its number",
    };
    unsafe { *name = text.as_ptr() };
    0
}

fn text(cl: &OpenCl, card: Card, what: c_uint) -> String {
    let mut size = 0usize;
    // SAFETY: asks for the length alone.
    unsafe { (cl.device_info)(card.device, what, 0, null_mut(), &raw mut size) };
    let mut text = vec![0u8; size.min(1 << 16) + 1];
    let at = text.as_mut_ptr().cast();
    // SAFETY: one byte short of the buffer, so that it ends in a 0.
    unsafe { (cl.device_info)(card.device, what, text.len() - 1, at, null_mut()) };
    let text = CStr::from_bytes_until_nul(&text).unwrap_or_default();
    text.to_string_lossy().trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_chip_has_its_familys_object() {
        for (name, want) in [
            ("gfx803", Some("gfx803")),
            ("gfx900:xnack-", Some("gfx9-generic")),
            ("gfx90c:xnack-", Some("gfx9-generic")),
            ("gfx90a:sramecc+:xnack-", Some("gfx90a")),
            ("gfx942:sramecc+:xnack-", Some("gfx9-4-generic")),
            ("gfx1012:xnack-", Some("gfx10-1-generic")),
            ("gfx1036", Some("gfx10-3-generic")),
            ("gfx1102", Some("gfx11-generic")),
            ("gfx1201", Some("gfx12-generic")),
            ("gfx801", None),
            ("gfx908", None),
            ("AMD Radeon RX 550 (radeonsi, polaris12, ACO)", None),
            ("", None),
        ] {
            assert_eq!(chip_object(name), want, "{name}");
        }
    }

    #[cfg(feature = "amd")]
    #[test]
    fn every_bundle_has_every_object() {
        for name in kernels::NAMES {
            let bundle = kernels::amd(name).unwrap();
            for chip in ["gfx803", "gfx1030", "gfx1100", "gfx1200", "gfx942"] {
                let object = object_in(&bundle, chip_object(chip).unwrap()).unwrap();
                assert!(object.starts_with(b"\x7fELF"), "{chip}");
                // The argument kind OpenCL gives shared memory to.
                let has = |t: &[u8]| object.windows(t.len()).any(|w| w == t);
                assert!(has(b".address_space\xa6global"), "{chip}");
                assert!(!has(b".address_space\xa7generic"), "{chip}");
            }
            assert!(object_in(&bundle, "gfx801").is_none());
            assert!(object_in(&bundle[..40], "gfx803").is_none());
        }
        assert!(object_in(b"\x7fELF", "gfx803").is_none());
    }

    #[test]
    fn errors_keep_their_meaning() {
        assert_eq!(result(0), 0);
        assert_eq!(result(-4), OUT_OF_MEMORY);
        assert_eq!(result(NOT_READY), NOT_READY);
        let mut name = null();
        unsafe { error_name(result(-11), &raw mut name) };
        assert_eq!(unsafe { CStr::from_ptr(name) }, c"CL_BUILD_PROGRAM_FAILURE");
    }
}
