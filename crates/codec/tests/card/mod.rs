//! The card the `cuda_*` tests run on: NVIDIA's through CUDA, or AMD's
//! through HIP with `RIVET_COMPUTE=hip`, or Intel's and AMD's through `OpenCL`
//! with `RIVET_COMPUTE=opencl`, or any through Vulkan with `RIVET_COMPUTE=vulkan`.
//! The names are from when CUDA was all there was.
#![allow(dead_code)]

use codec::compute::{self, ComputeDevice, Runtime};
use codec::decode::Decoder;
use codec::encode::{Encoder, EncoderConfig};
use codec::frame::{StreamInfo, VideoCodec};

pub fn runtime() -> Runtime {
    match std::env::var("RIVET_COMPUTE").as_deref() {
        Ok("hip") => Runtime::Hip,
        Ok("opencl") => Runtime::OpenCl,
        Ok("vulkan") => Runtime::Vulkan,
        Ok("cuda") => Runtime::Cuda,
        Ok(other) => panic!("RIVET_COMPUTE={other}: cuda, hip, opencl or vulkan"),
        Err(_) if cfg!(feature = "nvidia") => Runtime::Cuda,
        Err(_) if cfg!(feature = "amd") => Runtime::Hip,
        Err(_) => Runtime::OpenCl,
    }
}

/// Whether a run without a card is a failure.
pub fn required() -> bool {
    std::env::var_os("RIVET_REQUIRE_CUDA").is_some()
        || std::env::var_os("RIVET_REQUIRE_CARD").is_some()
        // CI's job on an Arc.
        || (runtime() == Runtime::OpenCl
            && std::env::var("RIVET_REQUIRE_QSV").is_ok_and(|v| v == "1"))
}

/// Whether this run covers `codec` (`av1`, `h264`, `h265`): all of them, or
/// those in the comma-separated `RIVET_TEST_CODECS`.
pub fn wanted(codec: &str) -> bool {
    std::env::var("RIVET_TEST_CODECS").map_or(true, |list| {
        list.split(',')
            .any(|c| c.trim().eq_ignore_ascii_case(codec))
    })
}

/// A device with the kernels that decode `codec`.
pub fn decode_device(card: u32, codec: &str) -> anyhow::Result<ComputeDevice> {
    let kernels = compute::decode_kernels(runtime(), codec).expect("kernels");
    runtime().device(card, kernels)
}

/// A device with the kernels that encode `codec`.
pub fn encode_device(card: u32, codec: VideoCodec) -> anyhow::Result<ComputeDevice> {
    let kernels = compute::encode_kernels(runtime(), codec).expect("kernels");
    runtime().device(card, kernels)
}

pub fn decoder(
    codec: &str,
    info: StreamInfo,
    share: usize,
    card: u32,
) -> anyhow::Result<Box<dyn Decoder>> {
    compute::decoder(runtime(), codec, info, share, card)
}

pub fn encoder(config: EncoderConfig, card: u32) -> anyhow::Result<Box<dyn Encoder>> {
    compute::encoder(runtime(), config, card)
}
