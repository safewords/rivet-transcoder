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

#[cfg(any(feature = "h264", feature = "h264_enc"))]
#[path = "../../h26x/src/gpu/h264/kernels.rs"]
mod h264_dec;
#[cfg(feature = "h264")]
h264_dec::h264_kernels!(entry_points, h264_dec);

#[cfg(feature = "hevc")]
#[path = "../../h26x/src/gpu/hevc/kernels.rs"]
mod hevc_dec;
#[cfg(all(feature = "hevc", not(feature = "hevc_enc")))]
hevc_dec::hevc_kernels!(entry_points, hevc_dec);
// The encoder launches just this one of them, and a card's compiler can take
// most of a minute over the others.
#[cfg(feature = "hevc_enc")]
entry_points!(hevc_dec; hevc_pack(HevcPack));

#[cfg(feature = "av1")]
#[path = "../../av1/src/gpu/kernels.rs"]
mod av1_dec;
#[cfg(feature = "av1")]
av1_dec::av1_kernels!(entry_points, av1_dec);

// The encoders' modules have decode kernels as well, only those they launch:
// they reconstruct with them. (`super::h264_dec` and so on is what an encoder's kernels call
// the decoder's by, here and in its own crate.)
#[cfg(feature = "h264_enc")]
#[path = "../../h26x/src/gpu/h264/enc/kernels.rs"]
mod h264_enc;
#[cfg(feature = "h264_enc")]
use h264_enc::batch as h264_enc_batch;
#[cfg(feature = "h264_enc")]
h264_enc::h264_enc_kernels!(entry_points, h264_enc_batch);

#[cfg(feature = "hevc_enc")]
#[path = "../../h26x/src/gpu/hevc/enc/kernels.rs"]
mod hevc_enc;
#[cfg(feature = "hevc_enc")]
hevc_enc::hevc_enc_kernels!(entry_points, hevc_enc);

#[cfg(feature = "av1_enc")]
#[path = "../../av1/src/gpu/enc/kernels.rs"]
mod av1_enc;
#[cfg(feature = "av1_enc")]
av1_enc::av1_enc_kernels!(entry_points, av1_enc);
