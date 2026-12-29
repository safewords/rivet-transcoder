//! NVIDIA's own video circuits: NVENC and NVDEC.
//!
//! - [`encode`]: AV1, H.264 and H.265 on NVENC.
//! - [`decode`]: H.264, HEVC, AV1, VP8, VP9, MPEG-2 and MPEG-4 on NVDEC.
//!
//! The driver's libraries are loaded when they are first used, so this builds
//! anywhere, and needs no SDK. The structs are written from NVIDIA's headers,
//! their sizes and offsets checked at compile time.
//!
//! It is not for the codecs on the card's CUDA cores: those are rivet's own.
//! `rivet-codec` uses this crate, behind its feature `nvidia`, and decides
//! which jobs it gets.

pub mod decode;
pub mod encode;

pub use decode::{NvdecDecoder, NvdecError};
pub use encode::NvencEncoder;
