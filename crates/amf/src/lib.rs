//! AMD's own video circuits, through AMD's AMF runtime.
//!
//! - [`encode`]: H.264, H.265 and AV1.
//! - [`decode`]: H.264, HEVC, VP9 and AV1, as far as the card has them.
//!
//! The runtime is loaded when it is first used, so this builds anywhere, and
//! needs no SDK. The tables are written from the AMF SDK's C headers, their
//! offsets checked at compile time. On Windows the card is chosen by a D3D11
//! device (`device`), elsewhere by a Vulkan device (`vulkan`).
//!
//! It is not for the codecs on the card's compute units: those are rivet's
//! own. `rivet-codec` uses this crate, behind its feature `amd`, and decides
//! which jobs it gets.

pub mod decode;
/// A D3D11 device on a named AMD adapter, so that AMF's `InitDX11` takes the
/// AMD card and not DXGI's adapter 0.
#[cfg(windows)]
pub mod device;
pub mod encode;
/// The AMF SDK's tables, which the encoder and the decoder share.
pub(crate) mod ffi;
/// One machine-wide lock for tests on real cards.
pub mod hwtest;
/// The life of a runtime and its context, and the properties of its objects.
pub(crate) mod runtime;
#[cfg(feature = "stand-in")]
pub mod stand_in;
/// A Vulkan device on a named AMD card, for hosts with several.
#[cfg(not(windows))]
pub(crate) mod vulkan;

pub use decode::AmfDecoder;
pub use encode::AmfEncoder;
