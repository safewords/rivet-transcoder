//! NVIDIA's cards through CUDA: a [`Driver`] for [`gpu::driver::ComputeDevice`].
//!
//! Only the driver is needed, libcuda, which is loaded at run time: no CUDA
//! toolkit and no NVRTC, and nothing at build time. It is given PTX, which it
//! compiles for the card and keeps. The kernels are `rivet-kernels`'; what is
//! done with the card is `rivet-gpu`'s.
//!
//! This is the card's general cores. Its fixed-function encoder and decoder,
//! NVENC and NVDEC, are `rivet-nvenc`'s.

#![allow(
    clippy::wildcard_imports,
    reason = "the table of driver calls and its types"
)]

use std::ffi::{CString, c_char, c_void};
use std::os::raw::{c_int, c_uchar, c_uint};

use anyhow::{Context, Result};
use gpu::driver::{Driver, Opened, api::*};

/// CUDA.
pub static DRIVER: Driver = Driver {
    name: "cuda",
    fixed_block: false,
    open,
    ordinals: |card| Ok(vec![card.vendor_index]),
    image,
};

fn image(_: CUcontext, name: &'static str) -> Result<Vec<u8>> {
    let ptx = kernels::ptx(name).with_context(|| format!("there are no {name} kernels"))?;
    Ok(CString::new(ptx)
        .context("PTX with a NUL in it")?
        .into_bytes_with_nul())
}

macro_rules! table {
    ($($field:ident = $symbol:literal : fn($($arg:ty),*);)*) => {
        /// Resolves every entry point, naming the first one missing.
        ///
        /// # Safety
        /// `lib` is libcuda and outlives the table.
        unsafe fn resolve(lib: &libloading::Library) -> Result<Api> {
            Ok(Api {
                runtime: "Cuda",
                call: str::to_string,
                free_all: None,
                $($field: *unsafe {
                    lib.get::<unsafe extern "C" fn($($arg),*) -> CUresult>($symbol.as_bytes())
                }
                .with_context(|| format!("libcuda has no {}", $symbol))?,)*
            })
        }
    };
}

table! {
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

/// Loads the CUDA driver. The library goes with the table, which is only good
/// while it is loaded.
fn open() -> Result<Opened> {
    // SAFETY: libcuda's initialisers are the driver's own.
    let lib = unsafe { libloading::Library::new("libcuda.so.1") }
        .or_else(|_| unsafe { libloading::Library::new("libcuda.so") })
        .or_else(|_| unsafe { libloading::Library::new("nvcuda.dll") })
        .context("loading the CUDA driver (is the NVIDIA driver installed?)")?;
    // SAFETY: the library just loaded, handed back with the table.
    let api = unsafe { resolve(&lib)? };
    Ok((api, Some(lib)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_driver_is_given_text_that_ends() {
        for name in kernels::NAMES {
            let ptx = image(std::ptr::null_mut(), name).unwrap();
            assert_eq!(ptx.iter().position(|&b| b == 0), Some(ptx.len() - 1));
        }
        assert!(image(std::ptr::null_mut(), "vp9").is_err());
    }
}
