//! What an encoder or a decoder of rivet is, and how one is configured.
//!
//! - [`encode`]: the [`Encoder`] trait, [`EncoderConfig`], and the checks that
//!   a hardware encoder makes of a configuration before it touches a driver.
//! - [`decode`]: the [`Decoder`] trait, and the picture layouts that the
//!   hardware decoders share.
//! - [`tuning`]: one quality target and one speed tier, in the settings of
//!   each encoder; and what a caller may ask for on top, rung by rung.
//! - [`vp9_header`]: the start of a VP9 frame's header; [`vp9_superframe`]:
//!   several frames in one packet.
//!
//! `rivet-nvenc`, `rivet-amf` and `rivet-qsv` are built on it, and so are the
//! software encoders and decoders in `rivet-codec`. Which of them a job gets
//! is not decided here, but in `rivet-codec`.

pub mod decode;
pub mod encode;
pub mod tuning;
pub mod vp9_header;
pub mod vp9_superframe;

pub use decode::Decoder;
pub use encode::{Encoder, EncoderBackend, EncoderConfig, ResetUnsupported};
