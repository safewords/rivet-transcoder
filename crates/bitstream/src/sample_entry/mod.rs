//! Sample entries: what an MP4 sample description says of each codec
//! (ISO/IEC 14496-12 §8.5.2, and each codec's own binding).

mod audio;
mod lossless;
mod video;

#[cfg(test)]
mod tests;

pub use audio::*;
pub use video::*;
