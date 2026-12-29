/// D3D11-device-on-a-specific-AMD-adapter helper for AMF (Windows-only): lets
/// AMF's `InitDX11` bind to the AMD GPU instead of DXGI adapter 0.
#[cfg(all(windows, feature = "amd"))]
pub mod amf_device;
/// AMF SDK vtable layout, shared by the AMF encoder and decoder.
#[cfg(feature = "amd")]
pub(crate) mod amf_ffi;
/// One machine-wide lock for on-hardware AMF tests (encode + decode share the
/// single iGPU). Test-support; see the module docs.
#[cfg(feature = "amd")]
pub mod amf_hwtest;
/// AMF runtime / context lifecycle and property helpers, shared likewise.
#[cfg(feature = "amd")]
pub(crate) mod amf_runtime;
#[cfg(test)]
mod amf_standin_tests;
/// A Vulkan device on a named AMD card, for hosts with several.
#[cfg(all(feature = "amd", not(windows)))]
pub(crate) mod amf_vulkan;
pub mod audio;
pub mod bench;
pub mod codec_strings;
pub mod colorspace;
/// The codecs on a card's general cores.
#[cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]
pub mod compute;
// CUDA init serialization — used by the hand-rolled NVENC/NVDEC FFI and `compute`.
#[cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]
pub(crate) mod cuda_lock;
pub mod decode;
pub mod encode;
pub mod filter;
pub mod frame;
pub mod gpu;
pub mod hevc_sei;
/// Bitstream introspection; lives in `rivet-frame`, re-exported unchanged.
pub use ::frame::pixel_format;
pub mod probe;
#[cfg(feature = "qsv")]
pub(crate) mod qsv_ffi;
pub mod quality;
pub mod simd;
pub mod threads;
pub mod tonemap;
pub mod vp9_header;

pub use frame::{ColorSpace, PixelFormat, VideoFrame};
pub use gpu::{GpuDevice, GpuVendor};
