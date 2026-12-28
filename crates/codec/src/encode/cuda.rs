//! H.264, H.265 and AV1 encode on an NVIDIA card's CUDA cores.
//!
//! NVENC is the card's fixed-function encoder, and what it takes depends on
//! the card: no AV1 before Ada, no 10-bit H.264 before Blackwell (and not
//! from rivet's NVENC backend at all). This tier is for what it refuses. The
//! motion search, the decisions, transforms, reconstruction and in-loop
//! filters run on the CUDA cores; rate control and entropy coding stay on the
//! CPU, in rivet-h26x and rivet-av1, whose kernels these are (`src/gpu` in
//! each). It is the counterpart of [`decode::cuda`](crate::decode::cuda), and
//! uses its device.
//!
//! # When it is used
//!
//! Asked for by name (`TRANSCODE_ENCODER_BACKEND=cuda`), or with
//! `RIVET_CUDA_ENCODE=1` for what a card's NVENC refuses, ahead of the
//! software encoders. It is off by default. On a GeForce GTX 1080, an RTX 2060
//! SUPER and an RTX 5060 it has made the packets its kernels make on the CPU,
//! byte for byte; `tests/cuda_encode.rs` is the check to run on another card.

use std::sync::Arc;

use anyhow::{Result, bail};

use super::{Encoder, EncoderConfig, av1_sw, h26x_sw};
use crate::decode::cuda::{CudaDevice, Ptx};
use crate::frame::VideoCodec;

const H264: Ptx = Ptx {
    name: "h264_enc",
    text: include_str!("../decode/cuda/ptx/h264_enc.ptx"),
};
const HEVC: Ptx = Ptx {
    name: "hevc_enc",
    text: include_str!("../decode/cuda/ptx/hevc_enc.ptx"),
};
const AV1: Ptx = Ptx {
    name: "av1_enc",
    text: include_str!("../decode/cuda/ptx/av1_enc.ptx"),
};

/// Whether `RIVET_CUDA_ENCODE` puts the tier in the dispatch chain, or
/// `TRANSCODE_ENCODER_BACKEND=cuda` asks for it: a card whose NVENC refuses the
/// codec must then count as one that encodes it, or the job is turned away
/// before the name is read.
pub fn enabled() -> bool {
    crate::decode::env_flag_truthy("RIVET_CUDA_ENCODE")
        || std::env::var("TRANSCODE_ENCODER_BACKEND")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("cuda"))
}

/// The kernels for a codec, if the tier has any.
pub fn kernels(codec: VideoCodec) -> Option<Ptx> {
    match codec {
        VideoCodec::H264 => Some(H264),
        VideoCodec::H265 => Some(HEVC),
        VideoCodec::Av1 => Some(AV1),
        _ => None,
    }
}

/// An encoder for `config` on NVIDIA card `ordinal` (`vendor_index`, as the
/// decoder takes it). Fails when the card or its driver cannot be used, and
/// for what the encoder does not take.
pub fn encoder(config: EncoderConfig, ordinal: u32) -> Result<Box<dyn Encoder>> {
    let Some(ptx) = kernels(config.codec) else {
        bail!(
            "the CUDA encoder has no kernels for {}",
            config.codec.label()
        );
    };
    Ok(if config.codec == VideoCodec::Av1 {
        Box::new(av1_sw::Av1Encoder::on_device(
            config,
            Arc::new(move || Ok(Box::new(CudaDevice::new(ordinal, ptx)?) as _)),
        )?)
    } else {
        Box::new(h26x_sw::H26xEncoder::on_device(
            config,
            Arc::new(move || Ok(Box::new(CudaDevice::new(ordinal, ptx)?) as _)),
        )?)
    })
}
