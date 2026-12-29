// Box and track writers take the box's fields one by one, as the spec lays them out.
#![allow(clippy::too_many_arguments)]
pub mod avi;
pub mod demux;
pub mod es;
pub mod mp3;
pub mod mp4_sanitize;
pub mod mux;
pub mod ogg;
pub mod ps;
pub mod raw_audio;
pub mod sniff;
pub mod streaming;
pub mod ts;
pub mod webm;

/// The coded audio and video a container carries; a crate of its own, at the
/// paths its parts have always had.
pub(crate) use ::bitstream::annexb;
pub use ::bitstream::{
    AudioInfo, aac_asc, ac3_sync, dts_sync, edit, language, mpeg_es, nal_mux, reorder, vpx,
};
/// Segments, playlists and segmented subtitles; a crate of its own, at the paths
/// its parts have always had.
pub use ::cmaf::{self, atomic, hls, output_fs, webvtt};
/// Identifying metadata; a crate of its own, at the path it has always had.
pub use ::metadata;
pub use sniff::{ContainerKind, sniff_container};

/// Extended MKV colour/mastering metadata parsed from `Segment → Tracks →
/// TrackEntry → Video → Colour` and its nested `MasteringMetadata`. The
/// core H.273-equivalent fields (matrix / primaries / transfer /
/// full-range) round-trip through `StreamInfo.color_metadata` on
/// `DemuxResult`; this struct exists to carry the rest (`bits_per_channel`,
/// chroma siting / subsampling offsets, MaxCLL/MaxFALL, SMPTE-2086
/// mastering chromaticities) without requiring a breaking extension of
/// the shared `StreamInfo` type in the `codec` crate.
///
/// Populated by `demux::probe_mkv_color_info` for callers that need it
/// (mux HDR signalling, future SEI passthrough). Returns `None` for
/// non-MKV containers and for MKVs with no `Colour` element.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MkvColorInfo {
    /// `MatroskaElement` 0x55B2 — decoded bits per channel (e.g. 10 for
    /// HDR10 sources).
    pub bits_per_channel: Option<u8>,
    /// `MatroskaElement` 0x55B3 — Cb/Cr horizontal subsampling ratio.
    pub chroma_subsampling_horz: Option<u8>,
    /// `MatroskaElement` 0x55B4 — Cb/Cr vertical subsampling ratio.
    pub chroma_subsampling_vert: Option<u8>,
    /// `MatroskaElement` 0x55B7 — horizontal chroma siting (0=unspecified,
    /// 1=left-collocated, 2=half).
    pub chroma_siting_horz: Option<u8>,
    /// `MatroskaElement` 0x55B8 — vertical chroma siting.
    pub chroma_siting_vert: Option<u8>,
    /// `MatroskaElement` 0x55BC — `MaxCLL` in cd/m².
    pub max_cll: Option<u32>,
    /// `MatroskaElement` 0x55BD — `MaxFALL` in cd/m².
    pub max_fall: Option<u32>,
    /// `MatroskaElement` 0x55D0 nested — SMPTE ST 2086 mastering display
    /// primaries + luminance. Emitted when any sub-element is present.
    pub mastering: Option<MkvMasteringMetadata>,
}

/// SMPTE ST 2086 mastering display metadata, carried verbatim from the
/// MKV `MasteringMetadata` sub-element. Used by HDR10 mux and by future
/// SEI-passthrough paths to preserve the creator-intended display gamut
/// and min/max luminance.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MkvMasteringMetadata {
    pub primary_r_chromaticity_x: Option<f64>,
    pub primary_r_chromaticity_y: Option<f64>,
    pub primary_g_chromaticity_x: Option<f64>,
    pub primary_g_chromaticity_y: Option<f64>,
    pub primary_b_chromaticity_x: Option<f64>,
    pub primary_b_chromaticity_y: Option<f64>,
    pub white_point_chromaticity_x: Option<f64>,
    pub white_point_chromaticity_y: Option<f64>,
    pub luminance_max: Option<f64>,
    pub luminance_min: Option<f64>,
}
