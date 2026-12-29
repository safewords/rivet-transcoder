//! Colour and size of a picture: scaling, chroma layouts, matrices, bit depth,
//! and between HDR and SDR.
//!
//! - [`colorspace`]: the scalers, the conversions to 4:2:0 BT.709, bit depth,
//!   and [`colorspace::SdrToHdr`].
//! - [`tonemap`]: HDR to 8-bit SDR.
//!
//! Every kernel runs at the level `rivet-cpu` picks, and writes the same bytes
//! at each of them. Pictures are `rivet-frame`'s [`frame::VideoFrame`].
//! `rivet-codec` and `rivet-transcoder` use this crate; it calls neither.

pub mod colorspace;
pub mod tonemap;
