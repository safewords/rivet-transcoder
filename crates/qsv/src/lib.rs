//! Intel's own video circuits, through oneVPL (QSV).
//!
//! - [`encode`]: AV1, H.264, H.265 and VP9.
//! - [`decode`]: H.264, HEVC, AV1 and VP9.
//!
//! The library is loaded when it is first used, so this builds anywhere, and
//! needs no SDK. The structs are written from oneVPL's headers, their sizes
//! checked at compile time.
//!
//! It is not for the codecs on the card's general cores: those are rivet's
//! own. `rivet-codec` uses this crate, behind its feature `qsv`, and decides
//! which jobs it gets.

pub mod decode;
pub mod encode;
/// oneVPL's structs, which the encoder and the decoder share.
pub(crate) mod ffi;

pub use decode::QsvDecoder;
pub use encode::QsvEncoder;
