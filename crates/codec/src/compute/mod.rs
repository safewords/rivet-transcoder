//! H.264, HEVC and AV1 decode and encode on a graphics card's general cores:
//! an NVIDIA card's through CUDA, an AMD card's through HIP or OpenCL, an Intel
//! card's through OpenCL.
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
//!   `crates/cuda-kernels` compiles them: `build.sh` to PTX (`ptx/`), which
//!   NVIDIA's driver compiles for the card, `build-amd.sh` to machine code
//!   for each family of AMD chips (`hip/`), `build-intel.sh` to SPIR-V
//!   (`spv/`), which Intel's driver compiles.
//! - [`ComputeDevice`] is the `Device` the codecs work on. It calls the
//!   driver through a table that each runtime fills ([`Runtime`]).
//! - [`decoder`] and [`encoder`] put a codec and a device together.
//!
//! # When it is used
//!
//! Only when asked for: `RIVET_CUDA_DECODE`, `RIVET_CUDA_ENCODE`,
//! the same with `HIP` and with `OPENCL`, put it behind the vendor's fixed
//! function and ahead of the software codecs; `TRANSCODE_ENCODER_BACKEND`
//! `cuda`, `hip` or `opencl` asks for the encoder by name. `docs/codec-decode.md` and
//! `docs/codec-encode.md` have what it is worth on real cards. **None of
//! it has run on an AMD card yet.** `tests/cuda_*.rs` are the checks to run on a
//! card after a kernel changes (`RIVET_COMPUTE=hip` or `opencl` for one that is
//! not NVIDIA's): the CPU cannot show what the vendor's compiler makes of it.

mod api;
mod device;
mod hip;
#[cfg(all(test, feature = "amd"))]
pub(crate) mod hip_tests;
mod ocl;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use anyhow::{Context as _, Result, bail};

pub use api::Runtime;
pub use device::{ComputeDevice, Context, Counts, Image, Kernels};

use crate::decode::{self, Decoder};
use crate::encode::{self, Encoder, EncoderConfig};
use crate::frame::{StreamInfo, VideoCodec};
use crate::gpu::{GpuDevice, GpuVendor};

macro_rules! kernels {
    ($runtime:expr, $name:literal) => {
        Kernels {
            name: $name,
            image: match $runtime {
                #[cfg(feature = "nvidia")]
                Runtime::Cuda => Image::Ptx(include_str!(concat!("ptx/", $name, ".ptx"))),
                #[cfg(feature = "amd")]
                Runtime::Hip => Image::Bundle(include_bytes!(concat!("hip/", $name, ".bundle.z"))),
                #[cfg(any(feature = "qsv", feature = "amd"))]
                Runtime::OpenCl => Image::OpenCl {
                    spirv: include_bytes!(concat!("spv/", $name, ".spv.z")),
                    #[cfg(feature = "amd")]
                    bundle: include_bytes!(concat!("hip/", $name, ".bundle.z")),
                    #[cfg(not(feature = "amd"))]
                    bundle: &[],
                },
                #[allow(unreachable_patterns)]
                _ => return None,
            },
        }
    };
}

fn env_is_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on" | "y" | "t"
        )
    })
}

impl Runtime {
    /// The runtimes of a vendor's cards that this build has, in the order they
    /// are tried. AMD's cards have two: HIP is AMD's own, but runs few of the
    /// cards that people have; `OpenCL` runs more, through ROCm or Mesa.
    #[must_use]
    pub fn of(vendor: GpuVendor) -> &'static [Self] {
        match vendor {
            GpuVendor::Nvidia if cfg!(feature = "nvidia") => &[Runtime::Cuda],
            GpuVendor::Amd if cfg!(feature = "amd") => &[Runtime::Hip, Runtime::OpenCl],
            GpuVendor::Intel if cfg!(feature = "qsv") => &[Runtime::OpenCl],
            _ => &[],
        }
    }

    /// Its name as a backend.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Runtime::Cuda => "cuda",
            Runtime::Hip => "hip",
            Runtime::OpenCl => "opencl",
        }
    }

    /// Whether the decoders are to try it, behind the vendor's own.
    #[must_use]
    pub fn decodes(self) -> bool {
        env_is_on(match self {
            Runtime::Cuda => "RIVET_CUDA_DECODE",
            Runtime::Hip => "RIVET_HIP_DECODE",
            Runtime::OpenCl => "RIVET_OPENCL_DECODE",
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
        }) || std::env::var("TRANSCODE_ENCODER_BACKEND")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case(self.name()))
    }

    /// The driver's number for a card.
    ///
    /// # Errors
    ///
    /// When the driver does not know the card.
    pub fn ordinal(self, card: &GpuDevice) -> Result<u32> {
        self.ordinals(card).map(|all| all[0])
    }

    /// Its numbers, best first and never none: `OpenCL` has one for each driver
    /// that runs the card.
    fn ordinals(self, card: &GpuDevice) -> Result<Vec<u32>> {
        match self {
            Runtime::Cuda => Ok(vec![card.vendor_index]),
            Runtime::Hip if card.host_pci_address.is_empty() => Ok(vec![card.vendor_index]),
            Runtime::Hip => Ok(vec![hip::ordinal(&card.host_pci_address)?]),
            Runtime::OpenCl => ocl::ordinals(card),
        }
    }

    /// Starts something on a card, with the first of its drivers that can.
    ///
    /// # Errors
    ///
    /// The last driver's, when none could start it; or that no driver knows the
    /// card.
    ///
    /// # Panics
    ///
    /// Never: a card has at least one number, or the error says why not.
    pub fn start<T>(self, card: &GpuDevice, make: impl Fn(u32) -> Result<T>) -> Result<T> {
        let mut last = None;
        for ordinal in self.ordinals(card)? {
            match make(ordinal) {
                Ok(made) => return Ok(made),
                Err(e) => {
                    tracing::debug!(
                        runtime = self.name(),
                        ordinal,
                        error = %format!("{e:#}"),
                        "a driver could not start on the card"
                    );
                    last = Some(e);
                }
            }
        }
        Err(last.expect("a card has a number, or an error"))
    }
}

/// The kernels that decode a codec, by its label.
#[must_use]
pub fn decode_kernels(runtime: Runtime, codec_lower: &str) -> Option<Kernels> {
    Some(match codec_lower {
        "h264" | "avc1" | "avc" => kernels!(runtime, "h264"),
        "h265" | "hevc" | "hvc1" | "hev1" | "hvc2" | "hev2" => kernels!(runtime, "hevc"),
        "av1" | "av01" => kernels!(runtime, "av1"),
        _ => return None,
    })
}

/// The kernels that encode a codec.
#[must_use]
pub fn encode_kernels(runtime: Runtime, codec: VideoCodec) -> Option<Kernels> {
    Some(match codec {
        VideoCodec::H264 => kernels!(runtime, "h264_enc"),
        VideoCodec::H265 => kernels!(runtime, "hevc_enc"),
        VideoCodec::Av1 => kernels!(runtime, "av1_enc"),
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
    let device = Box::new(ComputeDevice::new(runtime, ordinal, kernels)?);
    Ok(if decode::av1_sw::supports(codec_lower) {
        Box::new(decode::av1_sw::Av1Decoder::on_device(info, share, device)?)
    } else {
        Box::new(decode::h26x_sw::H26xDecoder::on_device(
            info, share, device,
        )?)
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
            Arc::new(move || Ok(Box::new(ComputeDevice::new(runtime, ordinal, kernels)?) as _)),
        )?)
    } else {
        Box::new(encode::h26x_sw::H26xEncoder::on_device(
            config,
            Arc::new(move || Ok(Box::new(ComputeDevice::new(runtime, ordinal, kernels)?) as _)),
        )?)
    })
}

/// Whether two PCI addresses are one slot. The drivers write the domain,
/// and HIP has been known to leave the function out.
pub(crate) fn same_slot(driver: &str, pci: &str) -> bool {
    let slot = |s: &str| {
        let s = s.trim().to_ascii_lowercase();
        let s = s.split_once('.').map_or(s.clone(), |(slot, _)| slot.into());
        match s.matches(':').count() {
            2 => s,
            _ => format!("0000:{s}"),
        }
    };
    !pci.is_empty() && slot(driver) == slot(pci)
}

#[cfg(test)]
mod slot_tests {
    use super::same_slot;

    #[test]
    fn cards_are_matched_by_slot() {
        assert!(same_slot("0000:04:00.0", "04:00.0"));
        assert!(same_slot("0000:0A:00", "0a:00.0"));
        assert!(!same_slot("0000:04:00.0", "05:00.0"));
        assert!(!same_slot("0001:04:00.0", "04:00.0"));
        assert!(!same_slot("0000:04:00.0", ""));
    }
}
