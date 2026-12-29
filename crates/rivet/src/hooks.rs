//! Hooks: caller-supplied code run at specific points of every job.
//!
//! This is [`rivet-hooks`](::hooks), where the kinds of hook, their events,
//! policies, sessions and reports are described, with what this engine adds:
//! it recognises the source's format ([`MediaSniffer`]) and describes a source
//! from its header.
//!
//! ```
//! use rivet::hooks::{DigestAlgorithm, Hooks, SourceDigest};
//!
//! let hooks = Hooks::new()
//!     .source("source-digest", SourceDigest::new(&[DigestAlgorithm::Sha256]));
//! let spec = rivet::OutputSpec::default().with_hooks(hooks);
//! # let _ = spec;
//! ```

pub use ::hooks::*;

#[cfg(test)]
mod tests;

/// A set of hooks for rivet's jobs, and a job's session of them. See
/// [`hooks::Hooks`](::hooks::Hooks).
pub type Hooks = ::hooks::Hooks<MediaSniffer>;

/// Names the containers and still images rivet reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MediaSniffer;

impl Sniffer for MediaSniffer {
    /// What the first bytes look like: an image format, a container, or
    /// `unknown`.
    fn label(bytes: &[u8]) -> String {
        #[cfg(feature = "image")]
        if let Some(f) = crate::image::sniff(bytes) {
            return f.label().to_string();
        }
        let kind = container::sniff_container(bytes);
        if kind.is_known() {
            kind.label().to_string()
        } else {
            "unknown".to_string()
        }
    }
}

/// What [`crate::probe`] reports, for the probe hooks: a video, unless
/// [`MediaSummary::of_media_info`] says that it is a still.
impl From<&crate::probe::MediaInfo> for MediaSummary {
    fn from(info: &crate::probe::MediaInfo) -> Self {
        Self {
            container: info.container.clone(),
            video_codec: (info.video_codec != "none").then(|| info.video_codec.clone()),
            width: info.width,
            height: info.height,
            frame_rate: info.frame_rate,
            duration: info.duration,
            frames: None,
            audio_codec: info.audio.as_ref().map(|a| a.codec.clone()),
            still: false,
        }
    }
}

/// A source described from its demuxed header.
pub(crate) fn summary_of_header(
    container: &str,
    header: &container::streaming::DemuxHeader,
    audio_codec: Option<String>,
) -> MediaSummary {
    let (width, height) = header.upright_dims();
    MediaSummary {
        container: container.to_string(),
        video_codec: Some(header.codec.to_ascii_lowercase()),
        width,
        height,
        frame_rate: header.info.frame_rate,
        duration: header.info.duration,
        frames: (header.info.total_frames > 0).then_some(header.info.total_frames),
        audio_codec,
        still: false,
    }
}
