//! GPU entry points for the kernels of rivet-h26x and rivet-av1: CUDA's
//! (`build.sh`), AMD's (`build-amd.sh`) and Intel's (`build-intel.sh`).
//!
//! The kernels are those crates' own source files, included by path, so the
//! card runs what the host tests ran. An entry point takes the address of
//! its parameter block and a range of items, and thread `t` of the launch
//! runs item `first + t`.
#![no_std]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, stdarch_nvptx))]
#![cfg_attr(
    target_arch = "amdgpu",
    feature(abi_gpu_kernel, stdarch_amdgpu, asm_experimental_arch)
)]
#![allow(dead_code)]

#[cfg(target_arch = "nvptx64")]
use core::arch::nvptx::*;

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    // SAFETY: ends the launch; the driver reports it at the next wait.
    unsafe { trap() }
}

/// AMD's runtime ends the whole process when a kernel traps, so a thread that
/// panics just ends: a wrong picture from a damaged stream, not a dead server.
#[cfg(target_arch = "amdgpu")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    // SAFETY: ends this wavefront.
    unsafe { core::arch::asm!("s_endpgm", options(noreturn)) }
}

/// Threads in a block on an AMD card, which `compute::hip` launches with: a
/// kernel has no cheap way to ask.
#[cfg(target_arch = "amdgpu")]
const BLOCK: u32 = 128;

/// This thread's index in a one-dimensional launch. A launch of less than a
/// block has just the first one.
#[cfg(target_arch = "amdgpu")]
#[inline(always)]
fn thread() -> u32 {
    use core::arch::amdgpu::{workgroup_id_x, workitem_id_x};
    workgroup_id_x() as u32 * BLOCK + workitem_id_x() as u32
}

/// `build-intel.sh` starts from the IR for NVIDIA, and `retarget.py` makes
/// this `get_global_id(0)`.
#[cfg(feature = "spirv")]
unsafe extern "C" {
    safe fn rivet_item() -> u32;
}

#[cfg(feature = "spirv")]
#[inline(always)]
fn thread() -> u32 {
    rivet_item()
}

/// This thread's index in a one-dimensional launch.
#[cfg(all(target_arch = "nvptx64", not(feature = "spirv")))]
#[inline(always)]
fn thread() -> u32 {
    // SAFETY: special registers, always readable.
    unsafe { (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as u32 }
}

macro_rules! entry_points {
    ($module:ident; $($name:ident($params:ident)),* $(,)?) => {
        $(
            #[cfg(target_arch = "nvptx64")]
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
            #[cfg(target_arch = "amdgpu")]
            #[unsafe(no_mangle)]
            pub unsafe extern "gpu-kernel" fn $name(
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
#[path = "../../../h26x/src/gpu/h264/kernels.rs"]
mod h264_dec;
#[cfg(feature = "h264")]
h264_dec::h264_kernels!(entry_points, h264_dec);

#[cfg(feature = "hevc")]
#[path = "../../../h26x/src/gpu/hevc/kernels.rs"]
mod hevc_dec;
#[cfg(all(feature = "hevc", not(feature = "hevc_enc")))]
hevc_dec::hevc_kernels!(entry_points, hevc_dec);
// The encoder launches just this one of them, and a card's compiler can take
// most of a minute over the others.
#[cfg(feature = "hevc_enc")]
entry_points!(hevc_dec; hevc_pack(HevcPack));

#[cfg(feature = "av1")]
#[path = "../../../av1/src/gpu/kernels.rs"]
mod av1_dec;
#[cfg(feature = "av1")]
av1_dec::av1_kernels!(entry_points, av1_dec);

// The encoders' modules have decode kernels as well, only those they launch:
// they reconstruct with them. (`super::h264_dec` and so on is what an encoder's kernels call
// the decoder's by, here and in its own crate.)
#[cfg(feature = "h264_enc")]
#[path = "../../../h26x/src/gpu/h264/enc/kernels.rs"]
mod h264_enc;
#[cfg(feature = "h264_enc")]
use h264_enc::batch as h264_enc_batch;
#[cfg(feature = "h264_enc")]
h264_enc::h264_enc_kernels!(entry_points, h264_enc_batch);

#[cfg(feature = "hevc_enc")]
#[path = "../../../h26x/src/gpu/hevc/enc/kernels.rs"]
mod hevc_enc;
#[cfg(feature = "hevc_enc")]
hevc_enc::hevc_enc_kernels!(entry_points, hevc_enc);

#[cfg(feature = "av1_enc")]
#[path = "../../../av1/src/gpu/enc/kernels.rs"]
mod av1_enc;
#[cfg(feature = "av1_enc")]
av1_enc::av1_enc_kernels!(entry_points, av1_enc);
