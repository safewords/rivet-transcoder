//! AMD's cards through HIP: a [`Driver`] for [`gpu::driver::ComputeDevice`].
//!
//! HIP is made to be CUDA's twin: the same calls, handles and error numbers.
//! What differs is wrapped here. It has no contexts, only a current card for
//! each thread; its kernels are machine code, chosen from the image by the
//! runtime; and the name of an error is returned rather than written.
//!
//! Needs `libamdhip64` at run time and nothing at build time. The kernels are
//! `rivet-kernels`'; what is done with the card is `rivet-gpu`'s.

#![allow(
    clippy::wildcard_imports,
    reason = "the table of driver calls and its types"
)]

use std::ffi::{CStr, c_char, c_void};
use std::os::raw::{c_int, c_uchar, c_uint};
use std::sync::OnceLock;

use anyhow::{Context, Result};

use gpu::driver::{Driver, Opened, api::*};

/// HIP.
pub static DRIVER: Driver = Driver {
    name: "hip",
    fixed_block: true,
    open: api,
    ordinals: |card| {
        Ok(vec![if card.host_pci_address.is_empty() {
            card.vendor_index
        } else {
            ordinal(&card.host_pci_address)?
        }])
    },
    image: |_, name| kernels::amd(name),
};

/// The source of a stand-in for ROCm's library, for a test to compile.
#[cfg(feature = "stand-in")]
#[doc(hidden)]
pub const STAND_IN: &str = include_str!("standin.rs");

/// `hipDeviceScheduleBlockingSync`: a wait sleeps.
const SCHEDULE_BLOCKING_SYNC: c_uint = 0x4;
const INVALID_VALUE: CUresult = 1;

macro_rules! hip {
    ($($field:ident = $symbol:literal : fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        struct Hip {
            $($field: unsafe extern "C" fn($($arg),*) -> hip!(@ $($ret)?),)*
            // Never unloaded: the table outlives every device.
            _lib: libloading::Library,
        }

        impl Hip {
            fn load() -> Result<Self> {
                let mut found = None;
                for name in LIBRARIES {
                    // SAFETY: the runtime's initialisers are AMD's own.
                    if let Ok(lib) = unsafe { libloading::Library::new(name) } {
                        found = Some(lib);
                        break;
                    }
                }
                let lib = found.context("loading AMD's HIP runtime, libamdhip64 (is ROCm installed?)")?;
                Ok(Hip {
                    $($field: *unsafe {
                        // SAFETY: the signature is that of hip_runtime_api.h.
                        lib.get::<unsafe extern "C" fn($($arg),*) -> hip!(@ $($ret)?)>($symbol.as_bytes())
                    }
                    .with_context(|| format!("libamdhip64 has no {}", $symbol))?,)*
                    _lib: lib,
                })
            }
        }
    };
    (@) => { CUresult };
    (@ $ret:ty) => { $ret };
}

/// ROCm 6 and 7, whose interfaces to these calls are the same; and Windows.
const LIBRARIES: [&str; 6] = [
    "libamdhip64.so.7",
    "libamdhip64.so.6",
    "libamdhip64.so",
    "/opt/rocm/lib/libamdhip64.so",
    "amdhip64_7.dll",
    "amdhip64_6.dll",
];

hip! {
    init = "hipInit": fn(c_uint);
    device_count = "hipGetDeviceCount": fn(*mut c_int);
    device_get = "hipDeviceGet": fn(*mut CUdevice, c_int);
    device_pci = "hipDeviceGetPCIBusId": fn(*mut c_char, c_int, c_int);
    set_device = "hipSetDevice": fn(c_int);
    set_flags = "hipDeviceSetFlags": fn(c_uint);
    module_load = "hipModuleLoadData": fn(*mut CUmodule, *const c_void);
    module_unload = "hipModuleUnload": fn(CUmodule);
    module_function = "hipModuleGetFunction": fn(*mut CUfunction, CUmodule, *const c_char);
    func_attribute = "hipFuncGetAttribute": fn(*mut c_int, c_int, CUfunction);
    stream_create = "hipStreamCreateWithFlags": fn(*mut CUstream, c_uint);
    stream_destroy = "hipStreamDestroy": fn(CUstream);
    stream_sync = "hipStreamSynchronize": fn(CUstream);
    event_create = "hipEventCreateWithFlags": fn(*mut CUevent, c_uint);
    event_destroy = "hipEventDestroy": fn(CUevent);
    event_record = "hipEventRecord": fn(CUevent, CUstream);
    event_query = "hipEventQuery": fn(CUevent);
    event_sync = "hipEventSynchronize": fn(CUevent);
    mem_alloc = "hipMalloc": fn(*mut CUdeviceptr, usize);
    mem_free = "hipFree": fn(CUdeviceptr);
    host_alloc = "hipHostMalloc": fn(*mut *mut c_void, usize, c_uint);
    host_free = "hipHostFree": fn(*mut c_void);
    copy_htod = "hipMemcpyHtoDAsync": fn(CUdeviceptr, *const c_void, usize, CUstream);
    copy_dtoh = "hipMemcpyDtoHAsync": fn(*mut c_void, CUdeviceptr, usize, CUstream);
    memset = "hipMemsetD8Async": fn(CUdeviceptr, c_uchar, usize, CUstream);
    launch = "hipModuleLaunchKernel": fn(CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, *mut *mut c_void, *mut *mut c_void);
    error_name = "hipGetErrorName": fn(CUresult) -> *const c_char;
}

/// The runtime, loaded once. A failure is not kept: it costs a file lookup.
fn hip() -> Result<&'static Hip> {
    static HIP: OnceLock<Hip> = OnceLock::new();
    if let Some(h) = HIP.get() {
        return Ok(h);
    }
    let loaded = Hip::load()?;
    Ok(HIP.get_or_init(|| loaded))
}

/// The table. The library is kept by this crate.
fn api() -> Result<Opened> {
    let h = hip()?;
    let api = Api {
        runtime: "Hip",
        call: |what| format!("hip{}", what.strip_prefix("cu").unwrap_or(what)),
        free_all: None,
        init: h.init,
        device_get: h.device_get,
        ctx_create,
        ctx_destroy,
        ctx_push,
        ctx_pop,
        module_load,
        module_unload: h.module_unload,
        module_function: h.module_function,
        func_attribute: h.func_attribute,
        stream_create: h.stream_create,
        stream_destroy: h.stream_destroy,
        stream_sync: h.stream_sync,
        event_create: h.event_create,
        event_destroy: h.event_destroy,
        event_record: h.event_record,
        event_query: h.event_query,
        event_sync: h.event_sync,
        mem_alloc: h.mem_alloc,
        mem_free: h.mem_free,
        host_alloc: h.host_alloc,
        host_free: h.host_free,
        copy_htod: h.copy_htod,
        copy_dtoh: h.copy_dtoh,
        memset: h.memset,
        launch: h.launch,
        error_name,
    };
    Ok((api, None))
}

/// HIP's number for the card at `pci` (`04:00.0`). HIP leaves out the cards
/// ROCm does not run, so its numbers need not be the order cards were found in.
fn ordinal(pci: &str) -> Result<u32> {
    let h = hip()?;
    let mut count = 0;
    // SAFETY: plain calls, their results written to locals.
    unsafe {
        anyhow::ensure!(
            (h.init)(0) == 0 && (h.device_count)(&raw mut count) == 0,
            "HIP finds no AMD GPU it can use"
        );
    }
    for card in 0..count {
        let mut at = [0 as c_char; 64];
        // SAFETY: the length given is the buffer's, and its last byte stays 0.
        let at = unsafe {
            if (h.device_pci)(at.as_mut_ptr(), at.len() as c_int - 1, card) != 0 {
                continue;
            }
            CStr::from_ptr(at.as_ptr()).to_string_lossy()
        };
        if gpu::cards::same_slot(&at, pci) {
            return Ok(card as u32);
        }
    }
    anyhow::bail!("HIP does not run the AMD GPU at {pci}: {count} card(s) it does")
}

// A "context" is the card's number plus one, so that none is null.

unsafe extern "C" fn ctx_create(ctx: *mut CUcontext, _: c_uint, card: CUdevice) -> CUresult {
    let Ok(h) = hip() else { return INVALID_VALUE };
    unsafe {
        let rc = (h.set_device)(card);
        // Refused once the card is in use, and then it is already set.
        (h.set_flags)(SCHEDULE_BLOCKING_SYNC);
        *ctx = (card as usize + 1) as CUcontext;
        rc
    }
}

unsafe extern "C" fn ctx_push(ctx: CUcontext) -> CUresult {
    match hip() {
        Ok(h) => unsafe { (h.set_device)(ctx as usize as c_int - 1) },
        Err(_) => INVALID_VALUE,
    }
}

unsafe extern "C" fn ctx_pop(_: *mut CUcontext) -> CUresult {
    0
}

unsafe extern "C" fn ctx_destroy(_: CUcontext) -> CUresult {
    0
}

/// There is nothing to compile, so no options and no log.
unsafe extern "C" fn module_load(
    module: *mut CUmodule,
    image: *const c_void,
    _: c_uint,
    _: *mut c_int,
    _: *mut *mut c_void,
) -> CUresult {
    match hip() {
        Ok(h) => unsafe { (h.module_load)(module, image) },
        Err(_) => INVALID_VALUE,
    }
}

unsafe extern "C" fn error_name(rc: CUresult, name: *mut *const c_char) -> CUresult {
    match hip() {
        Ok(h) => unsafe {
            *name = (h.error_name)(rc);
            0
        },
        Err(_) => INVALID_VALUE,
    }
}
