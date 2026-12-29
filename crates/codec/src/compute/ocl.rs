//! Intel's OpenCL as the table the device calls (`api.rs`).
//!
//! OpenCL is further from CUDA than HIP is, but it has a counterpart for each
//! call the device makes. Memory is Intel's unified shared memory extension,
//! which gives plain addresses as CUDA does: the kernels' parameter blocks are
//! full of them. What differs is wrapped here:
//!
//! - a call names its context, so the current one is kept for each thread;
//! - an event belongs to one command, so ours holds the last marker's;
//! - a kernel holds its arguments, so setting them and launching is one step
//!   under a lock;
//! - work is handed to the card when something is about to wait for it.
//!
//! Needs an OpenCL loader and `intel-opencl-icd` at run time, nothing at build
//! time.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::os::raw::{c_int, c_uchar, c_uint};
use std::ptr::{null, null_mut};
use std::sync::{Mutex, MutexGuard, OnceLock};

use anyhow::{Context, Result};

use super::api::*;

/// An opaque OpenCL object.
type Cl = *mut c_void;
type Event = *mut c_void;

const NOT_FOUND: c_int = -1;
const COMPILER_NOT_AVAILABLE: c_int = -3;
const OUT_OF_HOST_MEMORY: c_int = -6;
const INVALID_VALUE: c_int = -30;

const DEVICE_TYPE_GPU: u64 = 1 << 2;
const DEVICE_TYPE_ALL: u64 = 0xFFFF_FFFF;
const DEVICE_VENDOR_ID: c_uint = 0x1001;
const DEVICE_SINGLE_FP_CONFIG: c_uint = 0x101B;
const DEVICE_NAME: c_uint = 0x102B;
const DEVICE_IL_VERSION: c_uint = 0x105B;
/// `CL_DEVICE_PCI_BUS_INFO_KHR`: domain, bus, device, function.
const DEVICE_PCI_BUS_INFO: c_uint = 0x410F;
const FP_CORRECTLY_ROUNDED_DIVIDE_SQRT: u64 = 1 << 7;
const INTEL: c_uint = 0x8086;
const PROGRAM_BUILD_LOG: c_uint = 0x1183;
const KERNEL_WORK_GROUP_SIZE: c_uint = 0x11B0;
const EVENT_COMMAND_EXECUTION_STATUS: c_uint = 0x11D3;
/// `CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL`: the kernel follows
/// addresses it was not given as arguments.
const KERNEL_INDIRECT_DEVICE_ACCESS: c_uint = 0x4201;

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
}

/// The calls of `cl_intel_unified_shared_memory`.
#[derive(Clone, Copy)]
struct Shared {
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
    shared: Shared,
}

/// What a `CUmodule` points to.
struct Module {
    device: Cl,
    program: Cl,
    /// By name, for every device object on the card: launching is locked.
    kernels: Mutex<HashMap<CString, Box<Kernel>>>,
}

/// What a `CUfunction` points to.
struct Kernel {
    raw: Cl,
    device: Cl,
    shared: Shared,
    launch: Mutex<()>,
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

/// An OpenCL error, which is negative, as the table's: positive, apart from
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

/// The cards, in OpenCL's order: Intel's GPUs. With `RIVET_OPENCL_ANY=1` any
/// device of any vendor, for tests on a CPU.
fn cards(cl: &OpenCl) -> Vec<Card> {
    let any = super::env_is_on("RIVET_OPENCL_ANY");
    let kind = if any {
        DEVICE_TYPE_ALL
    } else {
        DEVICE_TYPE_GPU
    };
    let mut found = Vec::new();
    // SAFETY: each list is as long as its count says.
    unsafe {
        let mut n = 0;
        (cl.platforms)(0, null_mut(), &mut n);
        let mut platforms = vec![null_mut(); n as usize];
        if n == 0 || (cl.platforms)(n, platforms.as_mut_ptr(), null_mut()) != 0 {
            return found;
        }
        for platform in platforms {
            let mut n = 0;
            (cl.devices)(platform, kind, 0, null_mut(), &mut n);
            let mut devices = vec![null_mut(); n as usize];
            if n == 0 || (cl.devices)(platform, kind, n, devices.as_mut_ptr(), null_mut()) != 0 {
                continue;
            }
            for device in devices {
                if any || device_info::<c_uint>(cl, device, DEVICE_VENDOR_ID) == Some(INTEL) {
                    found.push(Card { platform, device });
                }
            }
        }
    }
    found
}

/// OpenCL's number for the card at `pci` (`04:00.0`).
pub(super) fn ordinal(pci: &str) -> Result<u32> {
    let cl = cl()?;
    let cards = cards(cl);
    for (i, card) in cards.iter().enumerate() {
        // SAFETY: four words, as the extension has it.
        let at = unsafe { device_info::<[c_uint; 4]>(cl, card.device, DEVICE_PCI_BUS_INFO) };
        if let Some([domain, bus, device, _]) = at
            && super::same_slot(&format!("{domain:04x}:{bus:02x}:{device:02x}.0"), pci)
        {
            return Ok(i as u32);
        }
    }
    anyhow::bail!(
        "OpenCL does not run the Intel GPU at {pci}: {} card(s) it does (is intel-opencl-icd installed?)",
        cards.len()
    )
}

/// The table for [`super::Context`].
pub(super) fn api() -> Result<Api> {
    cl()?;
    Ok(Api {
        runtime: Runtime::OpenCl,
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
    })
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

unsafe extern "C" fn ctx_create(ctx: *mut CUcontext, _: c_uint, d: CUdevice) -> CUresult {
    call(|cl| unsafe {
        let Some(&card) = cards(cl).get(d as usize) else {
            return NOT_FOUND;
        };
        macro_rules! shared {
            ($name:literal) => {{
                let f = (cl.extension)(card.platform, $name.as_ptr());
                if f.is_null() {
                    tracing::warn!(function = ?$name, "this OpenCL has no unified shared memory");
                    return NOT_FOUND;
                }
                // The signature is the extension's.
                #[allow(clippy::missing_transmute_annotations)]
                std::mem::transmute::<*mut c_void, _>(f)
            }};
        }
        let shared = Shared {
            device_alloc: shared!(c"clDeviceMemAllocINTEL"),
            host_alloc: shared!(c"clHostMemAllocINTEL"),
            free: shared!(c"clMemFreeINTEL"),
            set_arg: shared!(c"clSetKernelArgMemPointerINTEL"),
            copy: shared!(c"clEnqueueMemcpyINTEL"),
            fill: shared!(c"clEnqueueMemFillINTEL"),
        };
        let mut rc = 0;
        let raw = (cl.create_context)(null(), 1, &card.device, null(), null_mut(), &mut rc);
        if rc == 0 {
            let made = Box::into_raw(Box::new(ClContext { card, raw, shared }));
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
    /// The handles in `f` are pointers, which OpenCL lets any thread use.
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

/// `image` is the length of the SPIR-V, eight bytes, and then the SPIR-V. The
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
        if text(cl, ctx.card, DEVICE_IL_VERSION).is_empty() {
            tracing::warn!("this OpenCL takes no SPIR-V");
            return COMPILER_NOT_AVAILABLE;
        }
        let mut rc = 0;
        let program = (cl.program_il)(ctx.raw, image.cast::<u8>().add(8).cast(), len, &mut rc);
        if rc != 0 {
            return rc;
        }
        // Division is to be IEEE's, as on the CPU and on the other vendors'
        // cards: an encoder's decisions rest on it.
        let floats = device_info::<u64>(cl, device, DEVICE_SINGLE_FP_CONFIG).unwrap_or(0);
        let options = if floats & FP_CORRECTLY_ROUNDED_DIVIDE_SQRT != 0 {
            c"-cl-fp32-correctly-rounded-divide-sqrt"
        } else {
            tracing::debug!("this card does not round division exactly");
            c""
        };
        let rc = on_a_deep_stack(|| {
            (cl.build)(program, 1, &device, options.as_ptr(), null(), null_mut())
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
        let raw = (cl.create_kernel)(m.program, name.as_ptr(), &mut rc);
        if rc != 0 {
            return rc;
        }
        let yes: c_uint = 1;
        let what = KERNEL_INDIRECT_DEVICE_ACCESS;
        let rc = (cl.exec_info)(raw, what, size_of::<c_uint>(), (&raw const yes).cast());
        if rc != 0 {
            (cl.release_kernel)(raw);
            return rc;
        }
        let kernel = Box::new(Kernel {
            raw,
            device: m.device,
            shared: ctx.shared,
            launch: Mutex::new(()),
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
        let mut size = 0usize;
        let at = (&raw mut size).cast();
        let what = KERNEL_WORK_GROUP_SIZE;
        let rc = (cl.kernel_info)(k.raw, k.device, what, size_of::<usize>(), at, null_mut());
        *v = size.min(c_int::MAX as usize) as c_int;
        rc
    })
}

unsafe extern "C" fn stream_create(s: *mut CUstream, _: c_uint) -> CUresult {
    with(|cl, ctx| unsafe {
        let mut rc = 0;
        // No properties: in order.
        *s = (cl.create_queue)(ctx.raw, ctx.card.device, null(), &mut rc);
        rc
    })
}

unsafe extern "C" fn stream_destroy(s: CUstream) -> CUresult {
    call(|cl| unsafe { (cl.release_queue)(s) })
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
        let rc = (cl.marker)(s, 0, null(), &mut marker);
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
        (cl.wait)(1, &last)
    })
}

unsafe extern "C" fn mem_alloc(p: *mut CUdeviceptr, len: usize) -> CUresult {
    with(|cl, ctx| unsafe {
        let _ = cl;
        let mut rc = 0;
        // The alignment is the driver's own, a page or a good part of one.
        let mem = (ctx.shared.device_alloc)(ctx.raw, ctx.card.device, null(), len, 0, &mut rc);
        *p = mem as CUdeviceptr;
        rc
    })
}

unsafe extern "C" fn mem_free(p: CUdeviceptr) -> CUresult {
    with(|_, ctx| unsafe { (ctx.shared.free)(ctx.raw, p as *mut c_void) })
}

unsafe extern "C" fn host_alloc(p: *mut *mut c_void, len: usize, _: c_uint) -> CUresult {
    with(|_, ctx| unsafe {
        let mut rc = 0;
        *p = (ctx.shared.host_alloc)(ctx.raw, null(), len, 0, &mut rc);
        rc
    })
}

unsafe extern "C" fn host_free(p: *mut c_void) -> CUresult {
    with(|_, ctx| unsafe { (ctx.shared.free)(ctx.raw, p) })
}

unsafe extern "C" fn copy_htod(
    dst: CUdeviceptr,
    src: *const c_void,
    len: usize,
    s: CUstream,
) -> CUresult {
    with(|_, ctx| unsafe {
        (ctx.shared.copy)(s, 0, dst as *mut c_void, src, len, 0, null(), null_mut())
    })
}

unsafe extern "C" fn copy_dtoh(
    dst: *mut c_void,
    src: CUdeviceptr,
    len: usize,
    s: CUstream,
) -> CUresult {
    with(|_, ctx| unsafe {
        (ctx.shared.copy)(s, 0, dst, src as *const c_void, len, 0, null(), null_mut())
    })
}

unsafe extern "C" fn memset(p: CUdeviceptr, v: c_uchar, len: usize, s: CUstream) -> CUresult {
    with(|_, ctx| unsafe {
        let (p, v) = (p as *mut c_void, (&raw const v).cast());
        (ctx.shared.fill)(s, p, v, 1, len, 0, null(), null_mut())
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
    call(|cl| unsafe {
        let k = &*f.cast::<Kernel>();
        let _one = locked(&k.launch);
        let params = *(*args).cast::<CUdeviceptr>();
        let mut rc = (k.shared.set_arg)(k.raw, 0, params as *const c_void);
        for i in 1..3 {
            if rc == 0 {
                rc = (cl.set_arg)(k.raw, i, size_of::<c_uint>(), *args.add(i as usize));
            }
        }
        if rc != 0 {
            return rc;
        }
        // The kernels go by the item's index alone, so how the items are
        // grouped is the driver's to choose.
        let items = gx as usize * bx as usize;
        (cl.range)(s, k.raw, 1, null(), &items, null(), 0, null(), null_mut())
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

unsafe fn text(cl: &OpenCl, card: Card, what: c_uint) -> String {
    let mut text = [0u8; 256];
    let at = text.as_mut_ptr().cast();
    // One byte short of the buffer, so that it ends in a 0.
    unsafe { (cl.device_info)(card.device, what, text.len() - 1, at, null_mut()) };
    let text = CStr::from_bytes_until_nul(&text).unwrap_or_default();
    text.to_string_lossy().trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_keep_their_meaning() {
        assert_eq!(result(0), 0);
        assert_eq!(result(-4), OUT_OF_MEMORY);
        assert_eq!(result(NOT_READY), NOT_READY);
        let mut name = null();
        unsafe { error_name(result(-11), &mut name) };
        assert_eq!(unsafe { CStr::from_ptr(name) }, c"CL_BUILD_PROGRAM_FAILURE");
    }
}
