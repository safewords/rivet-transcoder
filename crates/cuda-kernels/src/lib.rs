//! CUDA entry points for the kernels of rivet-h26x and rivet-av1.
//!
//! The kernels are those crates' own source files, included by path, so the
//! card runs what the host tests ran. An entry point takes the address of
//! its parameter block and a range of items, and thread `t` of the launch
//! runs item `first + t`.
#![no_std]
#![feature(abi_ptx, stdarch_nvptx)]
#![allow(dead_code)]

use core::arch::nvptx::*;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    // SAFETY: ends the launch; the driver reports it at the next wait.
    unsafe { trap() }
}

/// This thread's index in a one-dimensional launch.
#[inline(always)]
fn thread() -> u32 {
    // SAFETY: special registers, always readable.
    unsafe { (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as u32 }
}

macro_rules! entry_points {
    ($module:ident; $($name:ident($params:ident)),* $(,)?) => {
        $(
            #[unsafe(no_mangle)]
            pub unsafe extern "ptx-kernel" fn $name(
                params: *const $module::$params,
                first: u32,
                count: u32,
            ) {
                let t = thread();
                if t < count {
                    // SAFETY: the launcher passes a parameter block whose
                    // addresses are valid for the items it asks for.
                    unsafe { $module::$name(&*params, first + t) }
                }
            }
        )*
    };
}

#[cfg(feature = "h264")]
#[path = "../../h26x/src/gpu/h264/kernels.rs"]
mod h264;
#[cfg(feature = "h264")]
h264::h264_kernels!(entry_points, h264);

#[cfg(feature = "hevc")]
#[path = "../../h26x/src/gpu/hevc/kernels.rs"]
mod hevc;
#[cfg(feature = "hevc")]
hevc::hevc_kernels!(entry_points, hevc);

#[cfg(feature = "av1")]
#[path = "../../av1/src/gpu/kernels.rs"]
mod av1;
#[cfg(feature = "av1")]
av1::av1_kernels!(entry_points, av1);
