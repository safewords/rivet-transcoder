//! H.264, HEVC and AV1 decode and encode on a graphics card's general cores:
//! an NVIDIA card's through CUDA, an AMD card's through HIP or `OpenCL`, an Intel
//! card's through `OpenCL`, and any of them through Vulkan.
//!
//! A card's fixed-function decoder and encoder take what its generation takes:
//! no AV1 encode before Ada or RDNA 3, no 10-bit H.264 on most. This is for
//! what they refuse. The serial part, the entropy coding, stays on the CPU in
//! rivet-h26x and rivet-av1, with the headers and the rate control; the
//! prediction, searches, transforms and in-loop filters run on the card.
//!
//! # The parts
//!
//! - The kernels are the codec crates' own (`src/gpu` in each): plain Rust
//!   with nothing of a vendor's in it, which also runs on the CPU, in tests.
//!   `rivet-kernels` has them compiled: PTX for NVIDIA's cards, machine code
//!   for each family of AMD's, SPIR-V for Intel's and Mesa's, shaders for Vulkan.
//! - [`ComputeDevice`], of `rivet-gpu`, is the `Device` the codecs work on. It
//!   calls the card through a [`Driver`]: `rivet-cuda`'s, `rivet-hip`'s,
//!   `rivet-opencl`'s or `rivet-vulkan`'s. [`Runtime`] says which.
//! - [`decoder`] and [`encoder`] put a codec and a device together.
//!
//! # When it is used
//!
//! Only when asked for: `RIVET_CUDA_DECODE`, `RIVET_CUDA_ENCODE`,
//! the same with `HIP`, `OPENCL` and `VULKAN`, put it behind the vendor's fixed
//! function and ahead of the software codecs; `TRANSCODE_ENCODER_BACKEND`
//! `cuda`, `hip`, `opencl` or `vulkan` asks for the encoder by name. `docs/codec-decode.md` and
//! `docs/codec-encode.md` have what it is worth on real cards. HIP is the
//! only one that has not run on a real card yet. `tests/card_*.rs` are the checks to
//! run on a card after a kernel changes (`RIVET_COMPUTE=hip`, `opencl` or `vulkan`
//! for another driver than CUDA): the CPU cannot show what the vendor's compiler makes of it.

#[cfg(all(test, feature = "amd"))]
pub(crate) mod hip_tests;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use anyhow::{Context as _, Result, bail};

use ::gpu::driver::env_is_on;
pub use ::gpu::driver::{ComputeDevice, Context, Counts, Driver};

use crate::decode::{self, Decoder};
use crate::encode::{self, Encoder, EncoderConfig};
use crate::frame::{StreamInfo, VideoCodec};
use crate::gpu::{GpuDevice, GpuVendor};

/// Whose driver: which cards it runs, and which kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Runtime {
    /// NVIDIA's.
    Cuda,
    /// AMD's.
    Hip,
    /// Intel's, and AMD's.
    OpenCl,
    /// Anyone's.
    Vulkan,
}

impl Runtime {
    /// The runtimes of a vendor's cards that this build has, in the order they
    /// are tried. AMD's cards have two: HIP is AMD's own, but runs few of the
    /// cards that people have; `OpenCL` runs more, through ROCm or Mesa. Vulkan
    /// is last: every card has it, and the others know more of the card.
    #[must_use]
    pub fn of(vendor: GpuVendor) -> &'static [Self] {
        match vendor {
            GpuVendor::Nvidia if cfg!(feature = "nvidia") => &[Runtime::Cuda, Runtime::Vulkan],
            GpuVendor::Amd if cfg!(feature = "amd") => {
                &[Runtime::Hip, Runtime::OpenCl, Runtime::Vulkan]
            }
            GpuVendor::Intel if cfg!(feature = "qsv") => &[Runtime::OpenCl, Runtime::Vulkan],
            _ => &[],
        }
    }

    /// What runs it, if this build has it.
    #[must_use]
    pub fn driver(self) -> Option<&'static Driver> {
        match self {
            #[cfg(feature = "nvidia")]
            Runtime::Cuda => Some(&cuda::DRIVER),
            #[cfg(feature = "amd")]
            Runtime::Hip => Some(&hip::DRIVER),
            #[cfg(any(feature = "qsv", feature = "amd"))]
            Runtime::OpenCl => Some(&opencl::DRIVER),
            #[cfg(any(feature = "nvidia", feature = "qsv", feature = "amd"))]
            Runtime::Vulkan => Some(&vulkan::DRIVER),
            #[allow(unreachable_patterns, reason = "a build with every driver")]
            _ => None,
        }
    }

    fn need(self) -> Result<&'static Driver> {
        self.driver()
            .with_context(|| format!("this build has no {} driver", self.name()))
    }

    /// Its name as a backend.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Runtime::Cuda => "cuda",
            Runtime::Hip => "hip",
            Runtime::OpenCl => "opencl",
            Runtime::Vulkan => "vulkan",
        }
    }

    /// Whether the decoders are to try it, behind the vendor's own.
    #[must_use]
    pub fn decodes(self) -> bool {
        env_is_on(match self {
            Runtime::Cuda => "RIVET_CUDA_DECODE",
            Runtime::Hip => "RIVET_HIP_DECODE",
            Runtime::OpenCl => "RIVET_OPENCL_DECODE",
            Runtime::Vulkan => "RIVET_VULKAN_DECODE",
        })
    }

    /// Whether the encoders are to try it, behind the vendor's own; or it is
    /// asked for by name, since a card whose fixed function refuses the codec
    /// must then count as one that encodes it, or the job is turned away
    /// before the name is read.
    #[must_use]
    pub fn encodes(self) -> bool {
        env_is_on(match self {
            Runtime::Cuda => "RIVET_CUDA_ENCODE",
            Runtime::Hip => "RIVET_HIP_ENCODE",
            Runtime::OpenCl => "RIVET_OPENCL_ENCODE",
            Runtime::Vulkan => "RIVET_VULKAN_ENCODE",
        }) || std::env::var("TRANSCODE_ENCODER_BACKEND")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case(self.name()))
    }

    /// The driver's number for a card.
    ///
    /// # Errors
    ///
    /// When the driver does not know the card.
    pub fn ordinal(self, card: &GpuDevice) -> Result<u32> {
        (self.need()?.ordinals)(card).map(|all| all[0])
    }

    /// The context for card `ordinal` (the driver's number).
    ///
    /// # Errors
    ///
    /// When the driver cannot be used, or has no such card.
    pub fn context(self, ordinal: u32) -> Result<Arc<Context>> {
        Context::on(self.need()?, ordinal)
    }

    /// The device a codec works on: card `ordinal` with `kernels`.
    ///
    /// # Errors
    ///
    /// When the card or its driver cannot be used, or does not load the
    /// kernels.
    pub fn device(self, ordinal: u32, kernels: &'static str) -> Result<ComputeDevice> {
        ComputeDevice::new(self.need()?, ordinal, kernels)
    }

    /// Starts something on a card, with the first of its drivers that can.
    ///
    /// # Errors
    ///
    /// The last driver's, when none could start it; or that no driver knows the
    /// card.
    pub fn start<T>(self, card: &GpuDevice, make: impl Fn(u32) -> Result<T>) -> Result<T> {
        self.need()?.start(card, make)
    }
}

/// The kernels that decode a codec, by its label: their name in
/// `rivet-kernels`.
#[must_use]
pub fn decode_kernels(runtime: Runtime, codec_lower: &str) -> Option<&'static str> {
    runtime.driver()?;
    Some(match codec_lower {
        "h264" | "avc1" | "avc" => "h264",
        "h265" | "hevc" | "hvc1" | "hev1" | "hvc2" | "hev2" => "hevc",
        "av1" | "av01" => "av1",
        _ => return None,
    })
}

/// The kernels that encode a codec: their name in `rivet-kernels`.
#[must_use]
pub fn encode_kernels(runtime: Runtime, codec: VideoCodec) -> Option<&'static str> {
    runtime.driver()?;
    Some(match codec {
        VideoCodec::H264 => "h264_enc",
        VideoCodec::H265 => "hevc_enc",
        VideoCodec::Av1 => "av1_enc",
        _ => return None,
    })
}

/// A decoder of `codec_lower` on card `ordinal` (the driver's number): one of
/// `share` running at once, as for the software decoders, since the entropy
/// decoding is on the CPU.
///
/// # Errors
///
/// When the card or its driver cannot be used, or no kernels decode the codec.
/// A stream it does not take is refused by the decoder, before its first frame.
pub fn decoder(
    runtime: Runtime,
    codec_lower: &str,
    mut info: StreamInfo,
    share: usize,
    ordinal: u32,
) -> Result<Box<dyn Decoder>> {
    let kernels = decode_kernels(runtime, codec_lower)
        .with_context(|| format!("no {} kernels decode '{codec_lower}'", runtime.name()))?;
    info.codec = codec_lower.to_string();
    let device = Box::new(runtime.device(ordinal, kernels)?);
    Ok(if decode::av1_sw::supports(codec_lower) {
        Box::new(decode::av1_sw::Av1Decoder::on_device(info, share, device)?)
    } else {
        Box::new(decode::h26x_sw::H26xDecoder::on_device(
            info, share, device,
        )?)
    })
}

/// An encoder for `config` with its kernels run on `threads` of the CPU: slow,
/// and by construction what a card that runs them rightly puts out, byte for
/// byte. It is what a card is checked against.
///
/// # Errors
///
/// When no kernels encode the codec, or the encoder does not take `config`.
pub fn encoder_on_the_cpu(config: EncoderConfig, threads: usize) -> Result<Box<dyn Encoder>> {
    Ok(match config.codec {
        VideoCodec::Av1 => Box::new(encode::av1_sw::Av1Encoder::on_device(
            config,
            Arc::new(move || Ok(Box::new(av1::gpu::device::HostDevice::new(threads)) as _)),
        )?),
        VideoCodec::H264 | VideoCodec::H265 => Box::new(encode::h26x_sw::H26xEncoder::on_device(
            config,
            Arc::new(move || Ok(Box::new(h26x::gpu::device::HostDevice::new(threads)) as _)),
        )?),
        other => bail!("no kernels encode {}", other.label()),
    })
}

/// An encoder for `config` on card `ordinal` (the driver's number).
///
/// # Errors
///
/// When no kernels encode the codec, the card or its driver cannot be used, or
/// the encoder does not take `config`.
pub fn encoder(runtime: Runtime, config: EncoderConfig, ordinal: u32) -> Result<Box<dyn Encoder>> {
    let Some(kernels) = encode_kernels(runtime, config.codec) else {
        bail!(
            "no {} kernels encode {}",
            runtime.name(),
            config.codec.label()
        );
    };
    Ok(if config.codec == VideoCodec::Av1 {
        Box::new(encode::av1_sw::Av1Encoder::on_device(
            config,
            Arc::new(move || Ok(Box::new(runtime.device(ordinal, kernels)?) as _)),
        )?)
    } else {
        Box::new(encode::h26x_sw::H26xEncoder::on_device(
            config,
            Arc::new(move || Ok(Box::new(runtime.device(ordinal, kernels)?) as _)),
        )?)
    })
}
