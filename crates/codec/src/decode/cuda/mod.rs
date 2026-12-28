//! H.264, HEVC and AV1 decode on an NVIDIA card's CUDA cores.
//!
//! NVDEC is the card's fixed-function decoder, and what it takes depends on
//! the card: no AV1 before Ampere, no 10-bit or 4:2:2 H.264 before Blackwell,
//! no 4:2:2 HEVC before Blackwell either. This tier is for what it refuses.
//! The entropy decoding, serial by nature, stays on the CPU in rivet-h26x and
//! rivet-av1; the prediction, inverse transforms and in-loop filters run on
//! the CUDA cores, which every one of those cards has.
//!
//! The kernels are those crates' own (`src/gpu` in each), compiled to the PTX
//! under `ptx/` by `crates/cuda-kernels/build.sh`. The driver compiles that
//! for the card; nothing but the driver is needed to build or run this.

//!
//! # When it is used
//!
//! Only with `RIVET_CUDA_DECODE=1`, and then behind NVDEC and ahead of the
//! software decoders: for a stream NVDEC refuses, or for a codec it has been
//! kept from (`DISABLE_NVDEC`). It is off by default because what it saves
//! depends on the codec and the host: `docs/codec-decode.md` has figures from
//! real cards. `tests/cuda_decode.rs`, `cuda_many.rs` and `cuda_cards.rs` are
//! the checks to run on one after a kernel changes, since the CPU cannot show
//! what NVIDIA's compiler makes of the PTX.

mod api;
mod device;
#[cfg(test)]
mod tests;

pub use device::{Context, Counts, CudaDevice, Ptx};

use anyhow::Result;

use super::{Decoder, av1_sw, h26x_sw};
use crate::frame::StreamInfo;

const H264: Ptx = Ptx {
    name: "h264",
    text: include_str!("ptx/h264.ptx"),
};
const HEVC: Ptx = Ptx {
    name: "hevc",
    text: include_str!("ptx/hevc.ptx"),
};
const AV1: Ptx = Ptx {
    name: "av1",
    text: include_str!("ptx/av1.ptx"),
};

/// Whether `RIVET_CUDA_DECODE` turns the tier on.
pub fn enabled() -> bool {
    super::env_flag_truthy("RIVET_CUDA_DECODE")
}

/// The kernels for a codec label, if the tier has any.
pub fn kernels(codec_lower: &str) -> Option<Ptx> {
    match codec_lower {
        "h264" | "avc1" | "avc" => Some(H264),
        "h265" | "hevc" | "hvc1" | "hev1" | "hvc2" | "hev2" => Some(HEVC),
        "av1" | "av01" => Some(AV1),
        _ => None,
    }
}

/// Whether the tier decodes `codec_lower`.
pub fn supports(codec_lower: &str) -> bool {
    kernels(codec_lower).is_some()
}

/// A decoder of `codec_lower` on NVIDIA card `ordinal` (`vendor_index`, as
/// NVDEC takes it): one of `share` running at once, as for the software
/// decoders, since the entropy decoding is on the CPU. Fails when the card
/// or its driver cannot be used; a stream it does not take is refused by the
/// decoder, before its first frame.
pub fn decoder(
    codec_lower: &str,
    mut info: StreamInfo,
    share: usize,
    ordinal: u32,
) -> Result<Box<dyn Decoder>> {
    let Some(ptx) = kernels(codec_lower) else {
        anyhow::bail!("no CUDA kernels for '{codec_lower}'");
    };
    info.codec = codec_lower.to_string();
    let device = Box::new(CudaDevice::new(ordinal, ptx)?);
    Ok(if av1_sw::supports(codec_lower) {
        Box::new(av1_sw::Av1Decoder::on_device(info, share, device)?)
    } else {
        Box::new(h26x_sw::H26xDecoder::on_device(info, share, device)?)
    })
}
