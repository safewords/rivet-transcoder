//! The part of the CUDA driver API the device uses, resolved from libcuda.
//!
//! Only the driver: no CUDA toolkit, no NVRTC. The entry points are a table
//! of function pointers rather than linked symbols, as for every GPU runtime
//! here, so that a test can stand in for the driver (`tests.rs`), and so that
//! AMD's HIP, which has the same calls, and Intel's `OpenCL`, which has like ones,
//! can fill the same table (`hip.rs`, `ocl.rs`).

use std::ffi::{CStr, c_char, c_void};
use std::os::raw::{c_int, c_uchar, c_uint};

use anyhow::{Context, Result, bail};

/// Whose driver: which cards it runs, and which kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Runtime {
    /// NVIDIA's.
    Cuda,
    /// AMD's.
    Hip,
    /// Intel's.
    OpenCl,
}

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUdeviceptr = u64;

/// `CUDA_ERROR_OUT_OF_MEMORY`.
pub const OUT_OF_MEMORY: CUresult = 2;
/// `CUDA_ERROR_NOT_READY`: what an event query answers while work remains.
pub const NOT_READY: CUresult = 600;
/// `CU_CTX_SCHED_BLOCKING_SYNC`: a wait sleeps, leaving the cores to the
/// entropy decoding.
pub const CTX_SCHED_BLOCKING_SYNC: c_uint = 0x04;
/// `CU_CTX_LMEM_RESIZE_TO_MAX`: keep the kernels' stack memory between
/// launches rather than resizing it (which waits for the card) each time.
pub const CTX_LMEM_RESIZE_TO_MAX: c_uint = 0x10;
/// `CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING`.
pub const EVENT_FLAGS: c_uint = 0x1 | 0x2;
/// `CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK`.
pub const FUNC_MAX_THREADS_PER_BLOCK: c_int = 0;
/// `CU_JIT_ERROR_LOG_BUFFER` and `CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES`.
pub const JIT_ERROR_LOG_BUFFER: c_int = 5;
/// See [`JIT_ERROR_LOG_BUFFER`].
pub const JIT_ERROR_LOG_BUFFER_SIZE: c_int = 6;

macro_rules! api {
    ($($field:ident = $symbol:literal : fn($($arg:ty),*);)*) => {
        /// The driver's entry points.
        #[derive(Clone, Copy)]
        pub struct Api {
            pub runtime: Runtime,
            $(pub $field: unsafe extern "C" fn($($arg),*) -> CUresult,)*
        }

        impl Api {
            /// Resolves every entry point, naming the first one missing.
            ///
            /// # Safety
            /// `lib` is libcuda and outlives the table.
            unsafe fn resolve(lib: &libloading::Library) -> Result<Self> {
                Ok(Api {
                    runtime: Runtime::Cuda,
                    $($field: *unsafe {
                        lib.get::<unsafe extern "C" fn($($arg),*) -> CUresult>($symbol.as_bytes())
                    }
                    .with_context(|| format!("libcuda has no {}", $symbol))?,)*
                })
            }
        }
    };
}

api! {
    init = "cuInit": fn(c_uint);
    device_get = "cuDeviceGet": fn(*mut CUdevice, c_int);
    ctx_create = "cuCtxCreate_v2": fn(*mut CUcontext, c_uint, CUdevice);
    ctx_destroy = "cuCtxDestroy_v2": fn(CUcontext);
    ctx_push = "cuCtxPushCurrent_v2": fn(CUcontext);
    ctx_pop = "cuCtxPopCurrent_v2": fn(*mut CUcontext);
    module_load = "cuModuleLoadDataEx": fn(*mut CUmodule, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    module_unload = "cuModuleUnload": fn(CUmodule);
    module_function = "cuModuleGetFunction": fn(*mut CUfunction, CUmodule, *const c_char);
    func_attribute = "cuFuncGetAttribute": fn(*mut c_int, c_int, CUfunction);
    stream_create = "cuStreamCreate": fn(*mut CUstream, c_uint);
    stream_destroy = "cuStreamDestroy_v2": fn(CUstream);
    stream_sync = "cuStreamSynchronize": fn(CUstream);
    event_create = "cuEventCreate": fn(*mut CUevent, c_uint);
    event_destroy = "cuEventDestroy_v2": fn(CUevent);
    event_record = "cuEventRecord": fn(CUevent, CUstream);
    event_query = "cuEventQuery": fn(CUevent);
    event_sync = "cuEventSynchronize": fn(CUevent);
    mem_alloc = "cuMemAlloc_v2": fn(*mut CUdeviceptr, usize);
    mem_free = "cuMemFree_v2": fn(CUdeviceptr);
    host_alloc = "cuMemHostAlloc": fn(*mut *mut c_void, usize, c_uint);
    host_free = "cuMemFreeHost": fn(*mut c_void);
    copy_htod = "cuMemcpyHtoDAsync_v2": fn(CUdeviceptr, *const c_void, usize, CUstream);
    copy_dtoh = "cuMemcpyDtoHAsync_v2": fn(*mut c_void, CUdeviceptr, usize, CUstream);
    memset = "cuMemsetD8Async": fn(CUdeviceptr, c_uchar, usize, CUstream);
    launch = "cuLaunchKernel": fn(CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, *mut *mut c_void, *mut *mut c_void);
    error_name = "cuGetErrorName": fn(CUresult, *mut *const c_char);
}

impl Api {
    /// Loads the CUDA driver. The library is returned with the table, which is
    /// only good while it is loaded.
    pub fn load() -> Result<(Self, libloading::Library)> {
        // SAFETY: libcuda's initialisers are the driver's own.
        let lib = unsafe { libloading::Library::new("libcuda.so.1") }
            .or_else(|_| unsafe { libloading::Library::new("libcuda.so") })
            .or_else(|_| unsafe { libloading::Library::new("nvcuda.dll") })
            .context("loading the CUDA driver (is the NVIDIA driver installed?)")?;
        // SAFETY: the library just loaded, handed back with the table.
        let api = unsafe { Self::resolve(&lib)? };
        Ok((api, lib))
    }

    /// Frees buffers of the current context.
    ///
    /// # Safety
    /// They are this driver's, and nothing uses them any more.
    pub unsafe fn free_all(&self, all: &[CUdeviceptr]) {
        if self.runtime == Runtime::OpenCl {
            // SAFETY: the caller's word.
            unsafe { super::ocl::free_all(all) };
            return;
        }
        for &p in all {
            // SAFETY: the caller's word.
            unsafe { (self.mem_free)(p) };
        }
    }

    /// `Ok` for a success, else an error naming the call and the reason.
    pub fn check(&self, what: &str, rc: CUresult) -> Result<()> {
        if rc == 0 {
            return Ok(());
        }
        let mut name: *const c_char = std::ptr::null();
        // SAFETY: the driver points `name` at a static string, or leaves it.
        let name = unsafe {
            if (self.error_name)(rc, &raw mut name) == 0 && !name.is_null() {
                CStr::from_ptr(name).to_string_lossy().into_owned()
            } else {
                "unknown error".into()
            }
        };
        match (self.runtime, what.strip_prefix("cu")) {
            (Runtime::Hip, Some(call)) => bail!("hip{call} failed: {name} ({rc})"),
            (Runtime::OpenCl, Some(call)) => {
                bail!("OpenCL, for {call}, failed: {name} ({rc})")
            }
            _ => bail!("{what} failed: {name} ({rc})"),
        }
    }
}
