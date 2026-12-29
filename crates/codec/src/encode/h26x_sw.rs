//! Native H.264 / H.265 encode in software — rivet's own encoders.
//!
//! The `h26x` crate is this workspace's pure-Rust H.264 and H.265 codec pair.
//! Its decoders are bit-exact against the JVT and JCT-VC conformance suites;
//! its encoders are the mirror of them, built on the same reconstruction
//! kernels, and held to a four-property gate (`h26x/tools/verify_encode.sh`):
//! our decoder reproduces the encoder's own reconstruction byte for byte
//! (**SELF**), the ITU-T reference decoders (JM, HM) agree with ours
//! (**CROSS**), PSNR is reported,
//! and a rate objective, where one is set, is hit. No C, no system library,
//! nothing to install on a build host — so, like the decoders, this module is
//! always compiled.
//!
//! # Where it sits
//!
//! Below every hardware tier: a fixed-function block is faster and costs no
//! CPU. It is the last tier for the two codecs it serves, the way
//! [`av1_sw`](super::av1_sw) is for AV1, and it exists for the same
//! hosts — a laptop, a CI runner, a container with no GPU attached — where a
//! slow file beats a diagnostic.
//!
//! # Always built; the feature decides whether it is *reached*
//!
//! `h26x-fallback` gates whether [`select_encoder`](super::select_encoder)
//! **falls back** here on its own when every hardware backend has declined.
//! Off by default, for the reason `av1-sw-fallback` is: a throughput fleet
//! quietly degrading into a CPU encoder reads as a capacity problem rather
//! than the missing driver it is. A caller that wants software encoding can
//! always ask for it by name, feature or no feature.
//!
//! # What it takes
//!
//! 4:2:0 at 8 or 10 bits for both codecs — at 10, little-endian `u16`
//! planes, the pipeline's `yuv420p10le`. H.265 is written as Main / Main 10,
//! H.264 as High / High 10 (`profile_idc` 110, the depth in the SPS's
//! `bit_depth_luma_minus8`). This is the only tier here with 10-bit H.264:
//! no hardware backend has a High 10 encoder (NVENC has no High 10 profile
//! GUID, oneVPL no `AVC High 10`, AMF no 10-bit `Profile`), which is why
//! [`backend_output_caps_for`](super::backend_output_caps_for) reports H.264
//! at 10 bits for this backend alone. Any other format is refused by name
//! rather than narrowed; the pipeline converts its other chroma layouts
//! before the encoder anyway.
//!
//! # Colour
//!
//! The stream says what colour it is: `config.color_metadata` becomes the
//! SPS VUI's colour description (`video_signal_type_present_flag` — the
//! H.273 primaries / transfer / matrix codes and the range flag), the same
//! signalling the hardware backends write, so a BT.2020 PQ or HLG picture
//! is shown as HDR by players that read the bitstream before the
//! container's `colr` box (and by the ones that never read the box).
//! Written for every stream, SDR included — rivet always knows its output
//! colour, and a stream that says BT.709 is better than one that leaves
//! the player to assume it. `backend_output_caps` therefore reports this
//! tier as 10-bit **with** HDR, and an `Hdr10` / `Hlg` policy validates on
//! a build with no GPU. The HDR10 static metadata, when the source had it
//! (`mastering_display`, `content_light_level`), goes into the bitstream
//! too — the mastering display colour volume and content light level SEIs
//! (137 / 144) in every IDR access unit, for both codecs — beside the
//! container's `mdcv` / `clli`. The chroma siting (`chroma_sample_loc_type`,
//! which the encoders can also write) is not signalled: the pipeline does
//! not carry one, and a wrong siting costs more than none.
//!
//! # Threads
//!
//! Each encoder runs its own worker pool sized to `threads`, or to the
//! machine when that is zero (`H26X_THREADS` overrides). The pipeline runs a
//! ladder's rungs as separate encoders, so a caller running several at once
//! should hand each a share.
//!
//! # Rate
//!
//! Constant QP — the tuning table's quantiser for the rung's target, or its
//! CRF — unless the rung names a bitrate (`EncodeOverrides::bitrate`). Then
//! the encoder's own rate controller picks a quantiser per picture to spend
//! it (`RateControl::Bitrate`), with the rung's coded picture buffer
//! (`buffer_ms`, which writes the HRD and holds every picture inside it)
//! and, for H.265, its lookahead. Every encoder is a stream of its own and
//! its controller starts from nothing: the whole file on the serial path, a
//! chunk after its lead-in on the chunked one, and one segment on the HLS
//! ladder. A request this tier cannot code — a rate beside a CRF or under
//! `constant_qp`, a buffer without a rate — is refused by name
//! ([`rate_refusal`], which also judges an AV1 rung for the software AV1
//! encoder: an average rate without a buffer); the hardware backends refuse
//! an average rate. A
//! constant-rate rung (`RateMode::Constant`) is a bitrate rung with the
//! encoders' `cbr` set: `cbr_flag` in the HRD and filler data holding the
//! rate — see [`CODES_CONSTANT_RATE`].
//!
//! # Order
//!
//! Each speed tier is the encoder's own preset, with the structure that
//! preset was tuned with (see [`preset_structure`]): three B pictures in a
//! pyramid between anchors, and on a constant-QP rung the macroblock-tree
//! lookahead. `overrides.bframes` replaces that with a flat run of B
//! pictures (no pyramid), matching the NVENC/QSV plumbing; `bframes=0`
//! codes none. With B pictures coding order is not display order, so a coded picture's timestamp is
//! not the one that just arrived — it is the timestamp of the picture at the
//! access unit's stream-wide *display* index. The encoder reports that index
//! (`Access::display`); the muxer carries the composition offsets it implies.

use std::collections::VecDeque;

use anyhow::{Context, Result, bail};
use bytes::Bytes;

use super::{AUTO_FROM_TARGET, EncodedPacket, Encoder, EncoderConfig};
use crate::encode::tuning::h26x_sw_params_with;
use crate::frame::{
    ColorMetadata, ContentLightLevel, MasteringDisplay, PixelFormat, TransferFn, VideoCodec,
    VideoFrame,
};

/// The pipeline's mastering display as the encoder's: the same ten
/// integers in the same units (chromaticities in 0.00002, luminances in
/// 0.0001 cd/m² — both structs are the SEI's wire values), regrouped by
/// primary.
fn mastering_display(m: &MasteringDisplay) -> h26x::encode::MasteringDisplay {
    h26x::encode::MasteringDisplay {
        red: (m.primaries_r_x, m.primaries_r_y),
        green: (m.primaries_g_x, m.primaries_g_y),
        blue: (m.primaries_b_x, m.primaries_b_y),
        white_point: (m.white_point_x, m.white_point_y),
        max_luminance: m.max_luminance,
        min_luminance: m.min_luminance,
    }
}

/// The pipeline's content light level as the encoder's: two cd/m² values.
fn content_light(c: ContentLightLevel) -> h26x::encode::ContentLightLevel {
    h26x::encode::ContentLightLevel {
        max_cll: c.max_cll,
        max_fall: c.max_fall,
    }
}

/// The H.273 `transfer_characteristics` code the SPS VUI carries for a
/// pipeline transfer — the inverse of [`TransferFn::from_h273`], which
/// folds the whole BT.709 family (1, 6, 14, 15) onto `Bt709`; this writes
/// the family's canonical 1. `Unspecified` is written as 1 too, as the
/// three hardware backends write it (`nvenc::helpers::transfer_to_h273`
/// and its AMF / QSV twins): every player reads an unsignalled transfer
/// as BT.709 anyway, and the four tiers should describe the same picture
/// the same way.
fn transfer_to_h273(tf: TransferFn) -> u8 {
    match tf {
        TransferFn::Bt709 | TransferFn::Unspecified => 1,
        TransferFn::Bt470Bg => 4,
        TransferFn::Linear => 8,
        TransferFn::St2084 => 16,
        TransferFn::AribStdB67 => 18,
    }
}

/// The VUI colour description for the pipeline's colour metadata: the
/// primaries and matrix are already H.273 codes and are copied, the
/// transfer is mapped by [`transfer_to_h273`], the range flag is the
/// range flag. HDR10 metadata (BT.2020 + PQ) becomes `9 / 16 / 9`, HLG
/// `9 / 18 / 9`, the SDR default `1 / 1 / 1` limited range.
fn colour_description(cm: &ColorMetadata) -> h26x::encode::ColourDescription {
    h26x::encode::ColourDescription {
        primaries: cm.colour_primaries,
        transfer: transfer_to_h273(cm.transfer),
        matrix: cm.matrix_coefficients,
        full_range: cm.full_range,
    }
}

/// Why this tier cannot code a rung's rate request, or `None` when it can.
///
/// `crf` is the rung's CRF when it names one, and `constant_qp` whether its
/// encode must be constant-QP (the chunked path's `--seam-mode constqp`). The
/// encoder checks this before building anything, and rivet's spec
/// validation calls it for every rung, so a request that cannot be coded is
/// refused before a frame is decoded, in the same words either way.
#[must_use]
pub fn rate_refusal(
    codec: VideoCodec,
    overrides: &super::tuning::EncodeOverrides,
    crf: Option<u8>,
    constant_qp: bool,
) -> Option<String> {
    // A constant-rate rung is judged backend-agnostically here — which
    // backend codes it is decided where the pool is known — so an AV1 CBR
    // rung for a card is not refused as an average one would be.
    if overrides.rate_mode == Some(super::tuning::RateMode::Constant) {
        return super::tuning::constant_rate_refusal(overrides, crf, constant_qp);
    }
    let named_buffer = overrides.buffer_ms.unwrap_or(0);
    let Some(bps) = overrides.bitrate else {
        let buffer = named_buffer;
        return (buffer > 0).then(|| {
            format!(
                "buffer={buffer}ms names a coded picture buffer, which constrains a rate, and this rung has \
                 no bitrate: name one (`--video-bitrate`, `--rung WxH@RATE` or `bitrate=`) or drop the buffer"
            )
        });
    };
    if bps == 0 {
        return Some(
            "bitrate=0 is not a rate: name a positive bitrate, or none for a quality target".into(),
        );
    }
    // AV1's average rate is the software AV1 encoder's (`av1_sw`): its rate
    // controller spends a budget per frame and has no coded picture buffer
    // model, so a buffer beside the rate is what it cannot code.
    if codec == VideoCodec::Av1 && named_buffer > 0 {
        return Some(format!(
            "buffer={named_buffer}ms declares a coded picture buffer, and the software AV1 encoder that codes an \
             average AV1 rate (bitrate={bps}) has no buffer model: drop the buffer (`--video-buffer 0`), or ask \
             for a constant rate (`--rate-mode cbr`), which the GPU encoders code with one"
        ));
    }
    if let Some(q) = crf {
        return Some(format!(
            "crf={q} names a quantiser and bitrate={bps} a rate, and a rung is coded to one or the other: drop \
             one of them"
        ));
    }
    if constant_qp {
        return Some(format!(
            "`--seam-mode constqp` codes every chunk at a constant quantiser, and this rung is coded to a rate \
             (bitrate={bps}): drop one of them"
        ));
    }
    // No level check: the encoders label each stream with the lowest level
    // (and, for H.265, tier) that admits its declared rate and buffer.
    if codec == VideoCodec::H265 && overrides.lookahead_frames.is_some_and(|n| n > 250) {
        return Some(format!(
            "lookahead={} is above the 250 pictures the native H.265 encoder holds back at most",
            overrides.lookahead_frames.unwrap_or(0)
        ));
    }
    None
}

// ─── Constant rate (CBR) ───────────────────────────────────────────────────
//
// A constant-rate rung (`RateMode::Constant`) is coded as a bitrate rung
// with `h26x::encode::Config::cbr` set: the HRD is declared with
// `cbr_flag` 1 and the encoder walks the coded picture buffer exactly,
// appending filler data (H.264 NAL type 12, H.265 FD_NUT) after an access
// unit that would leave it short. Its buffer is the rung's (`buffer_ms`,
// one second by default), never none. The pool checks read this constant.

/// Whether this tier codes a constant rate (`RateMode::Constant`): it does,
/// through the encoders' `Config::cbr`.
pub const CODES_CONSTANT_RATE: bool = true;

/// The rate to hand the encoder so that each picture's budget is
/// `bps / frame_rate`.
///
/// **A workaround.** h26x's `Config::fps` is a whole number and its rate
/// controller budgets `bps / fps` per picture, so a 29.97 fps rung coded at
/// `fps` 30 would spend 0.1 % under its target and a 12.5 fps one 4 % under.
/// Scaling the rate by `fps / frame_rate` puts each picture's budget right;
/// a declared buffer then states the scaled rate, consistently with the
/// whole frame rate its VUI timing carries. Remove it once `Config` takes a
/// rational frame rate (on the h26x backlog), when both are exact.
fn encoder_bps(bps: u32, frame_rate: f64, fps: u32) -> u32 {
    if !(frame_rate.is_finite() && frame_rate > 0.0) {
        return bps;
    }
    (f64::from(bps) * f64::from(fps) / frame_rate)
        .round()
        .clamp(1.0, f64::from(u32::MAX)) as u32
}

/// The two encoders behind one face, both boxed. The H.264 encoder is about
/// 26 KB and the H.265 one about 1.2 KB, and clippy's `large_enum_variant`
/// fires on any difference past 200 bytes: boxing only the larger one leaves
/// the other as the large variant against an 8-byte box. An `Inner` is built
/// once per session, so the indirection costs nothing measurable.
enum Inner {
    H264(Box<h26x::encode::h264::H264Encoder>),
    Hevc(Box<h26x::encode::h265::H265Encoder>),
}

impl Inner {
    fn push(&mut self, picture: &[u8]) -> h26x::Result<Vec<h26x::encode::Access>> {
        match self {
            Inner::H264(e) => e.push(picture),
            Inner::Hevc(e) => e.push(picture),
        }
    }
    fn flush(&mut self) -> h26x::Result<Vec<h26x::encode::Access>> {
        match self {
            Inner::H264(e) => e.flush(),
            Inner::Hevc(e) => e.flush(),
        }
    }
    fn frame_bytes(&self) -> usize {
        match self {
            Inner::H264(e) => e.frame_bytes(),
            Inner::Hevc(e) => e.frame_bytes(),
        }
    }
    fn force_idr(&mut self) {
        match self {
            Inner::H264(e) => e.force_idr(),
            Inner::Hevc(e) => e.force_idr(),
        }
    }
}

/// Software H.264 / H.265 encoder on the native `h26x` crate.
pub struct H26xEncoder {
    inner: Inner,
    /// What makes the device `inner` runs on, if it runs on one.
    device: Option<MakeDevice>,
    /// The configuration `inner` was built from, kept so `reset` can build
    /// it again.
    cfg: h26x::encode::Config,
    codec: VideoCodec,
    width: u32,
    height: u32,
    /// The one pixel format this instance accepts, fixed at construction:
    /// the encoder's bit depth is in its SPS, so a frame of another depth
    /// cannot be taken mid-stream.
    format: PixelFormat,
    /// Timestamps in the order frames were pushed, indexed by stream-wide
    /// display index. A coded picture names the picture it codes by its
    /// display index (`Access::display`), which is where its timestamp sits
    /// here — the row is right whether or not the picture was reordered.
    /// A growing table rather than a queue so a forced IDR, which shifts the
    /// indices of nothing, cannot desynchronise it either.
    pts: Vec<u64>,
    /// Packets coded but not yet collected.
    ready: VecDeque<EncodedPacket>,
}

/// What a speed tier codes with beyond the tuning table's tools: the
/// encoder's preset and the GOP structure it was tuned with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PresetStructure {
    pub preset: h26x::encode::Preset,
    pub bframes: u32,
    pub pyramid: bool,
    pub max_refs: u32,
    pub tree_lookahead: u32,
    pub inter_parts: h26x::encode::InterParts,
}

/// The encoder preset for a speed tier — `Draft` veryfast, `Standard`
/// medium, `Archive` slow — with the structure the crate's `h26xenc
/// --preset` codes it with, which is what its parity against x264 and x265
/// was measured at (crates/h26x/README.md).
///
/// - Three B pictures in a pyramid between anchors, unless the rung names
///   `bframes`: then a flat run of that many, the grammar the hardware
///   tiers read from the same override, and `bframes=0` codes none.
/// - References: H.264 slow searches five in P pictures; elsewhere the
///   encoder raises the floor itself (two anchors for a B picture, four
///   under a pyramid), so 1 is the honest floor to declare — over-declaring
///   only enlarges the DPB the SPS asks a decoder to allocate. H.265 takes
///   its preset's own count, and slow its symmetric partitions — what
///   `h265_tune::apply_preset` sets, written out so the table here names
///   every field rather than following the crate's function silently.
/// - The macroblock-tree lookahead (H.264 15 / 40 / 50 pictures by tier,
///   H.265 16) on a constant-QP rung only (H.265 uses it for the intra
///   pictures' quantiser offset alone), or as deep as the rung's
///   `lookahead=` names, 0 for none — a constant-QP rung has no rate
///   controller for that knob to inform. The rate controllers were
///   calibrated without the tree, so a bitrate rung codes without it (its
///   `lookahead=` is the H.265 rate controller's). The tree adds that
///   many pictures of output delay, which live jobs turn off
///   (`job::live`).
pub(crate) fn preset_structure(
    codec: VideoCodec,
    tier: crate::encode::tuning::SpeedTier,
    bframes_override: Option<u8>,
    constant_qp: bool,
    lookahead_override: Option<u32>,
) -> PresetStructure {
    use crate::encode::tuning::SpeedTier;
    use h26x::encode::Preset;
    let preset = match tier {
        SpeedTier::Draft => Preset::Veryfast,
        SpeedTier::Standard => Preset::Medium,
        SpeedTier::Archive => Preset::Slow,
    };
    let (bframes, pyramid) = match bframes_override {
        Some(n) => (u32::from(n), false),
        None => (3, true),
    };
    let h265 = codec == VideoCodec::H265;
    let max_refs = match (h265, preset) {
        (true, Preset::Medium) => 2,
        (true, Preset::Slow) => 4,
        (false, Preset::Slow) => 5,
        (true, Preset::Veryfast) | (false, _) => 1,
    };
    let tree = match (h265, preset) {
        (true, _) => 16,
        (false, Preset::Veryfast) => 15,
        (false, Preset::Medium) => 40,
        (false, Preset::Slow) => 50,
    };
    PresetStructure {
        preset,
        bframes,
        pyramid,
        max_refs,
        tree_lookahead: if constant_qp {
            lookahead_override.unwrap_or(tree)
        } else {
            0
        },
        // H.265 slow's symmetric partitions; one prediction unit per coding
        // unit everywhere else, which H.264 does not read.
        inter_parts: if h265 && preset == Preset::Slow {
            h26x::encode::InterParts::Symmetric
        } else {
            h26x::encode::InterParts::None
        },
    }
}

/// Takes out of `cfg` what the encoders on a device do not have and nobody
/// asked for: the tuning table's weighted prediction and lookaheads. What the
/// rung did ask for is refused, so that the software tier serves it.
///
/// A coded picture buffer counts as asked for even where the table declared
/// it, as it does for every rung with a bitrate: it bounds the peak that a
/// playlist's BANDWIDTH states. Keeping it takes coding a picture again when
/// it came out too big, and by then the device is pictures ahead.
fn fit_to_device(
    codec: VideoCodec,
    cfg: &mut h26x::encode::Config,
    asked: &super::tuning::EncodeOverrides,
) -> Result<()> {
    if cfg.cbr {
        bail!("the CUDA encoders have no constant-rate mode (`rate=cbr`)");
    }
    if cfg.cpb_ms > 0 {
        bail!(
            "the CUDA encoders cannot hold a bitrate rung to its {} ms buffer; `buffer=0` asks for \
             an average bitrate with no bound on its peaks",
            cfg.cpb_ms
        );
    }
    if asked.weighted_pred == Some(true) {
        bail!("the CUDA encoders have no weighted prediction (`wp=on`)");
    }
    if codec == VideoCodec::H265 && cfg.aq_strength > 0.0 {
        bail!("the CUDA H.265 encoder has no adaptive quantisation (`aq=`)");
    }
    if asked.beside_silicon {
        cfg.h265_level_at_least = arc_h265_level(cfg.width, cfg.height, cfg.bit_depth > 8);
    }
    cfg.weighted_pred = false;
    cfg.tree_lookahead = 0;
    cfg.lookahead = 0;
    Ok(())
}

/// The H.265 level an Arc claims at least, whatever the frame rate needs.
/// Chunks of one rung may come from both encoders, and a rung takes no chunk of
/// a higher level than its first one's: with the same level here it does not
/// matter which comes first.
///
/// The rule is read off an A310 at 13 sizes, 8 and 10 bits: below level 4 the
/// level's coded picture buffer (Table A.8, 1100 bits a unit) holds one raw
/// picture, and from there on a quarter of one. `crates/rivet/tests/cbr_rates.rs`
/// compares the two encoders.
fn arc_h265_level(width: u32, height: u32, ten_bit: bool) -> u8 {
    let raw = u64::from(width) * u64::from(height) * if ten_bit { 15 } else { 12 };
    match raw {
        0..=1_650_000 => 0,
        1_650_001..=3_300_000 => 63,
        3_300_001..=6_600_000 => 90,
        6_600_001..=11_000_000 => 93,
        11_000_001..=110_000_000 => 120,
        _ => 153,
    }
}

/// Makes the device an encoder runs on: once, and again for every reset.
#[cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]
pub type MakeDevice =
    std::sync::Arc<dyn Fn() -> Result<Box<dyn h26x::gpu::device::Device>> + Send + Sync>;
/// No device, in a build without them.
#[cfg(not(any(feature = "nvidia", feature = "amd", feature = "qsv")))]
type MakeDevice = std::convert::Infallible;

impl H26xEncoder {
    /// Whether this tier serves `codec`.
    #[must_use]
    pub fn supports(codec: VideoCodec) -> bool {
        matches!(codec, VideoCodec::H264 | VideoCodec::H265)
    }

    /// Build an encoder for `config`.
    ///
    /// Fails rather than silently degrading when the codec or frame format is
    /// not one the native encoders take. The caller's chain has already
    /// exhausted the hardware tiers by this point, so a clear error is more
    /// useful than a picture with the planes misread — or a 10-bit request
    /// shipped at 8.
    ///
    /// # Errors
    ///
    /// When the codec is neither H.264 nor H.265, the format is neither
    /// `yuv420p` nor `yuv420p10le`, or the rate or a tuning override is one the
    /// encoder does not take.
    pub fn new(config: EncoderConfig) -> Result<Self> {
        Self::build(config, None)
    }

    /// The same encoder with its sample work on a device: what is left here is
    /// the rate control and the entropy coding.
    ///
    /// # Errors
    ///
    /// When the codec is neither H.264 nor H.265, the format is neither
    /// `yuv420p` nor `yuv420p10le`, or the rate or a tuning override is one the
    /// encoder does not take, or the device does not start.
    #[cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]
    pub fn on_device(config: EncoderConfig, device: MakeDevice) -> Result<Self> {
        Self::build(config, Some(device))
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "what the public constructors take, handed on"
    )]
    fn build(config: EncoderConfig, device: Option<MakeDevice>) -> Result<Self> {
        if !Self::supports(config.codec) {
            bail!(
                "the native h26x encoders produce H.264 and H.265, not {:?}",
                config.codec
            );
        }
        // 4:2:0 at 8 or 10 bits for both codecs: H.265 Main / Main 10, H.264
        // High / High 10. The encoders pick the profile from the depth; the
        // `u16` planes are the layout both take at 10 bits.
        let bit_depth = match config.pixel_format {
            PixelFormat::Yuv420p => 8,
            PixelFormat::Yuv420p10le => 10,
            other => bail!(
                "the native h26x software encoders take 4:2:0 at 8 bits (yuv420p) or 10 bits \
                 (yuv420p10le); got {other:?}. Convert with the colorspace filter before the \
                 encoder."
            ),
        };

        let p = h26x_sw_params_with(config.codec, config.target, config.tier, &config.overrides);
        // A quadtree depth on H.264 is refused by name, in the words of the
        // knob the caller wrote. The table's H.264 row is 0, so only a
        // `cu_depth=` override gets here.
        if config.codec == VideoCodec::H264 && p.max_cu_depth > 0 {
            bail!(
                "cu_depth={} names an H.265 coding quadtree depth; the native H.264 encoder codes \
                 16x16 macroblocks and has no quadtree. Leave cu_depth unset (or 0) for an H.264 rung.",
                p.max_cu_depth
            );
        }
        let o = &config.overrides;
        let crf = (config.quality != AUTO_FROM_TARGET).then_some(config.quality);
        if let Some(why) = rate_refusal(config.codec, o, crf, config.constant_qp) {
            bail!("{why}");
        }
        // The CRF escape hatch is already in this codec's currency (0..51),
        // and `resolve_overrides` has applied any per-rung delta to it, so it
        // replaces the derived quantiser outright.
        let qp = crf.map_or(p.qp, |q| q.min(51));
        let fps = (config.frame_rate.round() as u32).max(1);

        // Constant QP unless the rung names a rate. A request this tier
        // cannot honour is said, not dropped: the H.264 rate controller has
        // no calibrated lookahead (the encoder refuses one by name).
        let (rate, cpb_ms, lookahead) = match p.bitrate {
            // A constant-QP rung's `lookahead=` is its macroblock-tree depth
            // instead (`preset_structure`): there is no rate controller.
            None => (h26x::encode::RateControl::ConstantQp(qp), 0, 0),
            Some(bps) => {
                let lookahead = if config.codec == VideoCodec::H265 {
                    p.lookahead
                } else {
                    if p.lookahead > 0 {
                        tracing::warn!(
                            lookahead = p.lookahead,
                            "the native H.264 rate controller has no calibrated lookahead, so the \
                             request is ignored and the rung is rate-controlled from the past only"
                        );
                    }
                    0
                };
                if o.quality_delta != 0 || o.quality_target.is_some() {
                    tracing::info!(
                        bitrate = bps,
                        quality_delta = o.quality_delta,
                        quality_target = ?o.quality_target,
                        "this rung is coded to a bitrate: its quality target and delta are not consulted"
                    );
                }
                let rate = h26x::encode::RateControl::Bitrate {
                    bps: encoder_bps(bps, config.frame_rate, fps),
                };
                (rate, p.buffer_ms, lookahead)
            }
        };

        let structure = preset_structure(
            config.codec,
            p.tier,
            (config.overrides.bframes)
                .or((device.is_some() && config.overrides.beside_silicon).then_some(0)),
            matches!(rate, h26x::encode::RateControl::ConstantQp(_)),
            o.lookahead_frames,
        );

        // Zero means "decide for me", and the encoder's own zero means one
        // worker per core, which is the same answer — but the runtime's count
        // respects a container CPU quota where a core count does not, and a
        // job worker that ignores its quota starves everything sharing the
        // box. So resolve it here rather than passing the zero through.
        let threads = if config.threads > 0 {
            config.threads
        } else {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        };

        let mut cfg = h26x::encode::Config {
            width: config.width,
            height: config.height,
            bit_depth,
            chroma: h26x::ChromaFormat::Yuv420,
            // The encoder's zero means "every picture an IDR", which is not
            // what a caller leaving the interval unset wants.
            gop: if config.keyframe_interval == 0 {
                250
            } else {
                config.keyframe_interval
            },
            // The preset's B pictures, references and lookahead — or, when
            // the rung names `bframes`, a flat run of that many: see
            // `preset_structure`.
            bframes: structure.bframes,
            max_refs: structure.max_refs,
            // Constant QP, or the rung's rate with its buffer (`cpb_ms`, 0
            // declares none) and lookahead — see the `match` above.
            rate,
            // A constant-rate rung (`rate=cbr`): `cbr_flag` and filler data,
            // within the rung's buffer (`cpb_ms`, never 0 here).
            cbr: super::tuning::ConstantRate::from_overrides(o).is_some(),
            entropy: h26x::encode::Entropy::Cabac,
            transform_8x8: p.transform_8x8,
            subparts: p.subparts,
            sao: p.sao,
            threads,
            fps,
            // A whole number of frames per second, as the rate above is
            // compensated for (`encoder_bps`); the encoder's rational rate
            // is not used here yet.
            fps_den: 1,
            // The preset's H.265 prediction units (symmetric at slow, one
            // per coding unit below it), and default B weighting.
            inter_parts: structure.inter_parts,
            b_weighting: None,
            cpb_ms,
            // The encoders' opt-in tools, both codecs, from the tuning table
            // unless an override names them (`aq=`, `wp=`). Adaptive
            // quantisation is off at every target; weighted prediction is on
            // at every target, measured in docs/codec-encode.md ("Weighted
            // prediction by default"). A tool left off keeps the stream
            // byte-identical to one from an encoder that never had it.
            aq_strength: f32::from(p.aq_strength_tenths) / 10.0,
            lookahead,
            weighted_pred: p.weighted_pred,
            // Always: the pipeline resolved an output colour, and the stream
            // should say it rather than leave the player to assume BT.709
            // (right for SDR, wrong for everything this field exists for).
            colour: Some(colour_description(&config.color_metadata)),
            // Nothing: the pipeline does not carry the chroma siting
            // (`ColorMetadata` has no such field — the decoders here do not
            // report it and the 4:4:4 downsampler's siting is not
            // threaded through), and a wrong siting is worse than none.
            chroma_loc: None,
            // The HDR10 static metadata, when the source carried it: an SEI
            // each in every IDR access unit, beside the container's boxes.
            mastering_display: config
                .color_metadata
                .mastering_display
                .as_ref()
                .map(mastering_display),
            content_light: config.color_metadata.content_light_level.map(content_light),
            // Always a number from the tuning table, never `None`: `None` is
            // "whatever the h26x crate's default is this release", and a
            // submodule bump that moves that default would silently change
            // every software H.265 stream's bytes and encode time. H.264's
            // row is 0 — it has no quadtree and refuses a depth above 0.
            max_cu_depth: Some(p.max_cu_depth),
            // Progressive: the pipeline hands the encoder frames, not fields,
            // and carries no field order to code them by. `field_coding`
            // means nothing without `interlace`; `Paff` is the crate's
            // default, spelled out so the literal names every field.
            interlace: None,
            field_coding: h26x::encode::FieldCoding::Paff,
            // The speed tier as the encoder's preset, with its structure.
            preset: structure.preset,
            pyramid: structure.pyramid,
            tree_lookahead: structure.tree_lookahead,
            legacy_decisions: false,
            // `fit_to_device` may ask for one.
            h265_level_at_least: 0,
        };

        if device.is_some() {
            fit_to_device(config.codec, &mut cfg, o)?;
        }
        let inner = Self::build_inner(config.codec, &cfg, device.as_ref())?;

        macro_rules! say {
            ($level:ident, $($what:tt)*) => {
                tracing::$level!(
                codec = ?config.codec,
                width = config.width,
                height = config.height,
                bit_depth,
                rate = ?cfg.rate,
                cpb_ms = cfg.cpb_ms,
                lookahead = cfg.lookahead,
                preset = ?cfg.preset,
                bframes = cfg.bframes,
                pyramid = cfg.pyramid,
                max_refs = cfg.max_refs,
                tree_lookahead = cfg.tree_lookahead,
                transform_8x8 = p.transform_8x8,
                subparts = p.subparts,
                sao = p.sao,
                aq_strength = cfg.aq_strength,
                weighted_pred = cfg.weighted_pred,
                max_cu_depth = ?cfg.max_cu_depth,
                threads,
                colour = ?cfg.colour,
                hdr10_static_metadata = cfg.mastering_display.is_some() || cfg.content_light.is_some(),
                    $($what)*
                )
            };
        }
        if device.is_some() {
            say!(info, "encoding on the CUDA cores");
        } else {
            say!(
                warn,
                "no {:?} encode silicon available — falling back to the native software encoder, \
                 which is far slower than any hardware backend",
                config.codec
            );
        }

        Ok(Self {
            inner,
            device,
            cfg,
            codec: config.codec,
            width: config.width,
            height: config.height,
            format: config.pixel_format,
            pts: Vec::new(),
            ready: VecDeque::new(),
        })
    }

    fn build_inner(
        codec: VideoCodec,
        cfg: &h26x::encode::Config,
        device: Option<&MakeDevice>,
    ) -> Result<Inner> {
        #[cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]
        if let Some(make) = device {
            let device = make()?;
            return Ok(match codec {
                VideoCodec::H264 => Inner::H264(Box::new(
                    h26x::encode::h264::H264Encoder::with_device(cfg.clone(), device)
                        .context("the CUDA H.264 encoder refused the configuration")?,
                )),
                _ => Inner::Hevc(Box::new(
                    h26x::encode::h265::H265Encoder::with_device(cfg.clone(), device)
                        .context("the CUDA H.265 encoder refused the configuration")?,
                )),
            });
        }
        #[cfg(not(any(feature = "nvidia", feature = "amd", feature = "qsv")))]
        let _ = device;
        // Nothing here reads the reconstructions, and the encoder would hold
        // every picture of the file.
        Ok(match codec {
            VideoCodec::H264 => {
                let mut e = h26x::encode::h264::H264Encoder::new(cfg.clone())
                    .context("the native H.264 encoder rejected the configuration")?;
                e.keep_reconstructions(false)?;
                Inner::H264(Box::new(e))
            }
            VideoCodec::H265 => {
                let mut e = h26x::encode::h265::H265Encoder::new(cfg.clone())
                    .context("the native H.265 encoder rejected the configuration")?;
                e.keep_reconstructions(false);
                Inner::Hevc(Box::new(e))
            }
            _ => unreachable!("checked by supports()"),
        })
    }

    /// Queue every access unit the encoder handed back.
    fn collect(&mut self, units: Vec<h26x::encode::Access>) -> Result<()> {
        for a in units {
            // The packet carries the picture it codes by *display* index; its
            // timestamp is the one that picture arrived with. Using the coding
            // index instead would be right only without B pictures and silently
            // wrong with them — a drift that plays fine, so it is exactly the
            // thing to get from the encoder rather than infer.
            let idx = usize::try_from(a.display).context("display index overflow")?;
            let Some(&pts) = self.pts.get(idx) else {
                bail!(
                    "h26x coded picture claims display index {} but only {} frames were pushed",
                    a.display,
                    self.pts.len()
                );
            };
            self.ready.push_back(EncodedPacket {
                data: Bytes::from(a.data),
                pts,
                is_keyframe: a.keyframe,
            });
        }
        Ok(())
    }
}

impl Encoder for H26xEncoder {
    fn send_frame(&mut self, frame: &VideoFrame) -> Result<()> {
        if frame.format != self.format {
            bail!(
                "the native h26x encoder was configured for {:?} and got a {:?} frame. Convert \
                 with the colorspace filter before the encoder.",
                self.format,
                frame.format
            );
        }
        if frame.width != self.width || frame.height != self.height {
            bail!(
                "frame is {}x{} but the encoder was configured for {}x{}",
                frame.width,
                frame.height,
                self.width,
                self.height
            );
        }
        let want = self.inner.frame_bytes();
        // A frame buffer may carry padding after the planes; the encoder wants
        // exactly its three planes, so hand it that prefix and no more.
        if frame.data.len() < want {
            bail!(
                "frame buffer is {} bytes, too short for {}x{} {:?} ({} expected)",
                frame.data.len(),
                self.width,
                self.height,
                self.format,
                want
            );
        }
        self.pts.push(frame.pts);
        let units = self
            .inner
            .push(&frame.data[..want])
            .with_context(|| format!("the native {:?} encoder refused a frame", self.codec))?;
        self.collect(units)
    }

    fn flush(&mut self) -> Result<()> {
        let units = self
            .inner
            .flush()
            .with_context(|| format!("the native {:?} encoder failed to flush", self.codec))?;
        self.collect(units)
    }

    fn receive_packet(&mut self) -> Result<Option<EncodedPacket>> {
        Ok(self.ready.pop_front())
    }

    /// Supported, which matters: the chunked path discards a lead-in and
    /// needs the first kept frame promoted to an IDR, or the chunk will not
    /// stand alone.
    ///
    /// The encoder's `force_idr` names the next picture *pushed*, whatever
    /// lookahead (rate or macroblock tree) holds pictures back before its
    /// scheduler sees them, so this is the next `send_frame`'s picture.
    fn force_keyframe_next(&mut self) -> Result<()> {
        self.inner.force_idr();
        Ok(())
    }

    /// Rebuild the inner encoder from its own configuration.
    ///
    /// A rebuild *is* the reset here, and it is the cheaper of the two ways
    /// to get one. The native encoders own no threads, no device and no
    /// surface ring — the decoders have the worker pool, the encoders do not
    /// — so construction is a few derived tables (geometry, the intra
    /// kernels) and empty vectors: measured at 7 us (H.264) / 0.6 us (H.265) for a
    /// 640x360 session (`tests/h26x_sw_reset.rs`), against tens of
    /// milliseconds of encode for the shortest chunk the ladder makes. A reset that instead walked the encoder's
    /// state clearing references, the scheduler, `frame_num`, `idr_pic_id`
    /// and the rate ledger would save nothing measurable and add a second
    /// path to the "fresh stream" invariant that `new` already owns.
    ///
    /// What is *not* rebuilt is this wrapper's identity: the caller's
    /// session pool keeps the `Box<dyn Encoder>` and its counters see a
    /// reuse, which is what makes the software tier behave like the hardware
    /// ones under the same pool.
    fn reset(&mut self) -> Result<()> {
        self.inner = Self::build_inner(self.codec, &self.cfg, self.device.as_ref())?;
        self.pts.clear();
        self.ready.clear();
        tracing::debug!(
            event = "h26x_sw.reset",
            codec = ?self.codec,
            "native h26x session reset (inner encoder rebuilt; the face and its pool slot survive)"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tuning::{EncodeOverrides, QualityTarget, SpeedTier};

    /// The levels an Arc A310 wrote, where they are more than the size and rate
    /// need.
    #[test]
    fn the_arcs_h265_levels_are_known() {
        for (w, h, ten_bit, level) in [
            (1280, 720, false, 120),
            (1280, 720, true, 120),
            (1024, 576, false, 93),
            (1024, 576, true, 93),
            (960, 540, false, 90),
            (960, 540, true, 93),
            (640, 360, false, 63),
            (640, 360, true, 90),
            (426, 240, true, 0),
            (3840, 2160, false, 120),
            (3840, 2160, true, 153),
        ] {
            assert_eq!(arc_h265_level(w, h, ten_bit), level, "{w}x{h} {ten_bit}");
        }
    }

    /// On a device the table's defaults give way; what a rung asks for, and
    /// the bound on its peaks, does not.
    #[test]
    fn a_device_gets_what_it_has_and_refuses_the_rest() {
        let asked = super::super::tuning::EncodeOverrides::default();
        let table = h26x::encode::Config {
            weighted_pred: true,
            tree_lookahead: 16,
            lookahead: 8,
            ..Default::default()
        };
        for codec in [VideoCodec::H264, VideoCodec::H265] {
            let mut cfg = table.clone();
            fit_to_device(codec, &mut cfg, &asked).unwrap();
            assert!(!cfg.weighted_pred);
            assert_eq!((cfg.tree_lookahead, cfg.lookahead), (0, 0));

            let refused = |cfg: &h26x::encode::Config, asked: &_| {
                format!(
                    "{:#}",
                    fit_to_device(codec, &mut cfg.clone(), asked).unwrap_err()
                )
            };
            let mut buffered = table.clone();
            buffered.cpb_ms = 1000;
            assert!(refused(&buffered, &asked).contains("1000 ms buffer"));
            buffered.cbr = true;
            assert!(refused(&buffered, &asked).contains("constant-rate"));
            let mut wp = asked;
            wp.weighted_pred = Some(true);
            assert!(refused(&table, &wp).contains("weighted prediction"));
        }
        let mut aq = table;
        aq.aq_strength = 0.5;
        assert!(fit_to_device(VideoCodec::H265, &mut aq.clone(), &asked).is_err());
        fit_to_device(VideoCodec::H264, &mut aq, &asked).unwrap();
        assert_eq!(aq.aq_strength, 0.5);
    }

    /// Each tier is the encoder's preset with the structure it was tuned
    /// at; a named `bframes` is a flat run; a bitrate rung has no tree.
    #[test]
    fn tiers_map_onto_the_presets() {
        use h26x::encode::Preset;
        let s = preset_structure(VideoCodec::H264, SpeedTier::Draft, None, true, None);
        assert_eq!(
            (s.preset, s.bframes, s.pyramid, s.max_refs, s.tree_lookahead),
            (Preset::Veryfast, 3, true, 1, 15)
        );
        let s = preset_structure(VideoCodec::H264, SpeedTier::Standard, None, true, None);
        assert_eq!((s.preset, s.tree_lookahead), (Preset::Medium, 40));
        let s = preset_structure(VideoCodec::H264, SpeedTier::Archive, None, true, None);
        assert_eq!(
            (s.preset, s.max_refs, s.tree_lookahead),
            (Preset::Slow, 5, 50)
        );
        let s = preset_structure(VideoCodec::H265, SpeedTier::Archive, None, true, None);
        assert_eq!(
            (s.max_refs, s.tree_lookahead, s.inter_parts),
            (4, 16, h26x::encode::InterParts::Symmetric)
        );
        let s = preset_structure(VideoCodec::H264, SpeedTier::Standard, Some(0), false, None);
        assert_eq!((s.bframes, s.pyramid, s.tree_lookahead), (0, false, 0));
        let s = preset_structure(VideoCodec::H265, SpeedTier::Standard, Some(2), true, None);
        assert_eq!((s.bframes, s.pyramid, s.tree_lookahead), (2, false, 16));
        // A constant-QP rung's `lookahead=` is the tree's depth; a bitrate
        // rung's is the rate controller's, and it has no tree.
        let s = preset_structure(VideoCodec::H264, SpeedTier::Archive, Some(0), true, Some(0));
        assert_eq!(s.tree_lookahead, 0);
        let s = preset_structure(VideoCodec::H264, SpeedTier::Draft, None, true, Some(24));
        assert_eq!(s.tree_lookahead, 24);
        let s = preset_structure(VideoCodec::H265, SpeedTier::Draft, None, false, Some(24));
        assert_eq!(s.tree_lookahead, 0);
    }
    use crate::frame::ColorSpace;

    /// Every transfer the pipeline names comes back as itself through the
    /// decoder-side reader, so what the SPS says is what the source said.
    /// `Unspecified` is the one that cannot: it is written as BT.709 (as
    /// the hardware backends write it) and reads back as BT.709.
    #[test]
    fn transfer_codes_round_trip_through_from_h273() {
        for tf in [
            TransferFn::Bt709,
            TransferFn::Bt470Bg,
            TransferFn::Linear,
            TransferFn::St2084,
            TransferFn::AribStdB67,
        ] {
            assert_eq!(TransferFn::from_h273(transfer_to_h273(tf)), tf, "{tf:?}");
        }
        assert_eq!(
            TransferFn::from_h273(transfer_to_h273(TransferFn::Unspecified)),
            TransferFn::Bt709
        );
    }

    /// HDR10 metadata becomes the three H.273 codes BT.2020 / SMPTE ST 2084
    /// / BT.2020 non-constant; the SDR default becomes BT.709 limited.
    #[test]
    fn hdr10_metadata_becomes_the_bt2020_pq_codes() {
        let hdr10 = ColorMetadata {
            transfer: TransferFn::St2084,
            matrix_coefficients: 9,
            colour_primaries: 9,
            full_range: false,
            ..ColorMetadata::default()
        };
        let c = colour_description(&hdr10);
        assert_eq!(
            (c.primaries, c.transfer, c.matrix, c.full_range),
            (9, 16, 9, false)
        );
        let sdr = colour_description(&ColorMetadata::default());
        assert_eq!(
            (sdr.primaries, sdr.transfer, sdr.matrix, sdr.full_range),
            (1, 1, 1, false)
        );
    }

    /// One coded H.264 access unit for `cm`, 64x64 grey.
    fn first_access_unit(cm: ColorMetadata) -> bytes::Bytes {
        let cfg = EncoderConfig {
            width: 64,
            height: 64,
            frame_rate: 30.0,
            quality: u8::MAX,
            speed_preset: u8::MAX,
            keyframe_interval: 30,
            target: QualityTarget::Standard,
            tier: SpeedTier::Draft,
            threads: 1,
            pixel_format: PixelFormat::Yuv420p,
            color_metadata: cm,
            gpu_index: None,
            gpu_vendor: None,
            codec: VideoCodec::H264,
            constant_qp: false,
            overrides: EncodeOverrides::default(),
        };
        let mut enc = H26xEncoder::new(cfg).expect("encoder");
        let frame = VideoFrame::new(
            vec![128u8; 64 * 64 * 3 / 2].into(),
            64,
            64,
            PixelFormat::Yuv420p,
            ColorSpace::Bt709,
            0,
        );
        enc.send_frame(&frame).expect("frame");
        enc.flush().expect("flush");
        enc.receive_packet()
            .expect("packet")
            .expect("one coded picture")
            .data
    }

    /// An encoder for `codec` with `overrides`, handed four 64x64 frames of a
    /// picture that brightens each frame (an IDR, then P pictures), and what
    /// it coded. The left half is flat and the right half textured, so its
    /// blocks differ in luma variance — which is what adaptive quantisation
    /// reads: its offsets are zero-mean over the picture, and a picture whose
    /// blocks all share one variance gets no offset anywhere. Returns the
    /// configuration the adapter built — the one the h26x encoder was
    /// constructed from — and the packets.
    fn encode_with(
        codec: VideoCodec,
        overrides: crate::encode::tuning::EncodeOverrides,
    ) -> (h26x::encode::Config, Vec<bytes::Bytes>) {
        encode_at(codec, SpeedTier::Draft, overrides)
    }

    /// Picture `i` of the four [`encode_with`] codes: 64x64 4:2:0 planes.
    fn test_picture(i: u64) -> Vec<u8> {
        let mut data: Vec<u8> = (0..64 * 64)
            .map(|p| {
                let (x, y) = (p % 64, p / 64);
                ((if x < 24 {
                    20
                } else {
                    ((x ^ y) & 0x1f) * 3 + 90
                }) + i as usize * 12) as u8
            })
            .collect();
        data.extend(std::iter::repeat_n(128u8, 2 * 32 * 32));
        data
    }

    /// The 64x64 configuration [`encode_at`] builds its encoder from.
    fn config_at(
        codec: VideoCodec,
        tier: SpeedTier,
        overrides: crate::encode::tuning::EncodeOverrides,
    ) -> EncoderConfig {
        EncoderConfig {
            width: 64,
            height: 64,
            frame_rate: 30.0,
            quality: u8::MAX,
            speed_preset: u8::MAX,
            keyframe_interval: 30,
            target: QualityTarget::Standard,
            tier,
            threads: 1,
            pixel_format: PixelFormat::Yuv420p,
            color_metadata: ColorMetadata::default(),
            gpu_index: None,
            gpu_vendor: None,
            codec,
            constant_qp: false,
            overrides,
        }
    }

    /// [`encode_with`] at speed tier `tier`.
    fn encode_at(
        codec: VideoCodec,
        tier: SpeedTier,
        overrides: crate::encode::tuning::EncodeOverrides,
    ) -> (h26x::encode::Config, Vec<bytes::Bytes>) {
        let mut enc = H26xEncoder::new(config_at(codec, tier, overrides)).expect("encoder");
        let mut packets = Vec::new();
        for i in 0..4u64 {
            let frame = VideoFrame::new(
                test_picture(i).into(),
                64,
                64,
                PixelFormat::Yuv420p,
                ColorSpace::Bt709,
                i,
            );
            enc.send_frame(&frame).expect("frame");
            while let Some(p) = enc.receive_packet().expect("packet") {
                packets.push(p.data);
            }
        }
        enc.flush().expect("flush");
        while let Some(p) = enc.receive_packet().expect("packet") {
            packets.push(p.data);
        }
        (enc.cfg.clone(), packets)
    }

    /// Every H.265 PPS NAL unit in `packets`, header included.
    fn hevc_pps(packets: &[bytes::Bytes]) -> Vec<Vec<u8>> {
        packets
            .iter()
            .flat_map(|p| {
                h26x::nal::annexb_nals(p)
                    .filter(|n| n.len() > 1 && (n[0] >> 1) & 0x3f == 34)
                    .map(|n| n.to_vec())
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The `aq` / `wp` overrides reach the configuration the h26x encoder is
    /// built from, each on its own, for both codecs, and change the stream.
    /// In H.265 both tools are PPS syntax (`cu_qp_delta_enabled_flag`,
    /// `weighted_pred_flag`), so each one's PPS differs from the knob-off
    /// PPS and from the other's; the crate's H.265 PPS reader is not public,
    /// so that half compares bytes. In H.264 AQ has no switch — it is the
    /// `mb_qp_delta` every coded macroblock already carries — so the H.264
    /// half reads the PPS with the crate's parser for weighted prediction
    /// and compares the coded pictures for AQ. Without an override both
    /// codecs build 0.0 / weighted prediction on (their table rows), so each
    /// half turns weighted prediction off to see it move.
    #[test]
    fn the_opt_in_tools_reach_the_encoder_config_and_the_stream() {
        use crate::encode::tuning::EncodeOverrides;
        let aq = EncodeOverrides {
            aq_strength_tenths: Some(10),
            ..Default::default()
        };
        let wp_off = EncodeOverrides {
            weighted_pred: Some(false),
            ..Default::default()
        };

        let (on_cfg, on) = encode_with(VideoCodec::H265, EncodeOverrides::default());
        let (aq_cfg, aq_out) = encode_with(VideoCodec::H265, aq);
        let (off_cfg, off) = encode_with(VideoCodec::H265, wp_off);
        assert_eq!(
            (on_cfg.aq_strength, on_cfg.weighted_pred, on_cfg.lookahead),
            (0.0, true, 0),
            "H.265 table row"
        );
        assert_eq!(
            (aq_cfg.aq_strength, aq_cfg.weighted_pred),
            (1.0, true),
            "H.265 aq"
        );
        assert_eq!(
            (off_cfg.aq_strength, off_cfg.weighted_pred),
            (0.0, false),
            "H.265 wp=off"
        );

        let (on_pps, aq_pps, off_pps) = (hevc_pps(&on), hevc_pps(&aq_out), hevc_pps(&off));
        assert_eq!(on_pps.len(), 1, "one PPS per stream");
        assert_ne!(aq_pps, on_pps, "aq=1.0 left the PPS as it was");
        assert_ne!(off_pps, on_pps, "wp=off left the PPS as it was");
        assert_ne!(aq_pps, off_pps, "the two tools wrote the same PPS");

        let (on_cfg, on) = encode_with(VideoCodec::H264, EncodeOverrides::default());
        let (aq_cfg, aq_out) = encode_with(VideoCodec::H264, aq);
        let (off_cfg, off) = encode_with(VideoCodec::H264, wp_off);
        assert_eq!(
            (on_cfg.aq_strength, on_cfg.weighted_pred, on_cfg.lookahead),
            (0.0, true, 0),
            "H.264 table row"
        );
        assert_eq!(
            (aq_cfg.aq_strength, aq_cfg.weighted_pred),
            (1.0, true),
            "H.264 aq"
        );
        assert_eq!(
            (off_cfg.aq_strength, off_cfg.weighted_pred),
            (0.0, false),
            "H.264 wp=off"
        );
        let weighted = |packets: &[bytes::Bytes]| -> Vec<bool> {
            let sps: Vec<h26x::h264::Sps> = packets
                .iter()
                .flat_map(|p| nals_of_type(p, 7))
                .map(|s| h26x::h264::Sps::parse(&s).expect("the SPS parses"))
                .collect();
            packets
                .iter()
                .flat_map(|p| nals_of_type(p, 8))
                .map(|pps| {
                    h26x::h264::Pps::parse(&pps, &|_| sps.first().cloned())
                        .expect("the PPS parses")
                        .weighted_pred
                })
                .collect()
        };
        // The H.264 encoder repeats its PPS in every access unit here; every
        // copy has to say the same thing.
        let (on_w, off_w) = (weighted(&on), weighted(&off));
        assert!(
            !on_w.is_empty() && on_w.iter().all(|&w| w),
            "the table's wp did not reach the H.264 PPS: {on_w:?}"
        );
        assert!(
            !off_w.is_empty() && off_w.iter().all(|w| !w),
            "wp=off did not reach the H.264 PPS: {off_w:?}"
        );
        assert_ne!(aq_out, on, "aq=1.0 left the H.264 pictures as they were");
    }

    /// The table's weighted-prediction row reaches the encoder for both codecs
    /// at every tier, with no override. The configuration carries it, the
    /// stream is byte for byte the one an explicit `wp=` naming the same
    /// value writes, and it differs from the stream of the other value (the
    /// PPS's `weighted_pred_flag` alone moves it). So a row that stopped
    /// arriving shows in the bytes as well as in the configuration.
    #[test]
    fn the_tables_weighted_prediction_reaches_both_encoders() {
        use crate::encode::tuning::{EncodeOverrides, h26x_sw_params};
        let wp = |on: bool| EncodeOverrides {
            weighted_pred: Some(on),
            ..Default::default()
        };
        for tier in [SpeedTier::Draft, SpeedTier::Standard, SpeedTier::Archive] {
            for codec in [VideoCodec::H264, VideoCodec::H265] {
                let want = h26x_sw_params(codec, QualityTarget::Standard, tier).weighted_pred;
                let (cfg, packets) = encode_at(codec, tier, EncodeOverrides::default());
                assert_eq!(
                    cfg.weighted_pred, want,
                    "{codec:?} {tier:?}: the configuration does not carry the table's wp"
                );
                let (_, same) = encode_at(codec, tier, wp(want));
                let (_, other) = encode_at(codec, tier, wp(!want));
                assert_eq!(
                    packets, same,
                    "{codec:?} {tier:?}: the default stream is not wp={want}'s stream"
                );
                assert_ne!(
                    packets, other,
                    "{codec:?} {tier:?}: wp={} coded the same stream",
                    !want
                );
            }
        }
    }

    /// The coding quadtree depth reaches the H.265 encoder as the tuning
    /// table's number at every tier — never `None`, which would be whatever
    /// default the h26x crate has this release. The configuration says so,
    /// and the stream is byte for byte the one an encoder built directly at
    /// the table's depth writes. The content splits (the table's depth and
    /// another write different streams), so a depth that did not arrive
    /// shows in the bytes as well as in the configuration. H.264 carries 0.
    #[test]
    fn the_tables_cu_depth_reaches_the_h265_encoder() {
        use crate::encode::tuning::{EncodeOverrides, h26x_sw_params};
        let direct = |cfg: &h26x::encode::Config, depth: u32| -> Vec<bytes::Bytes> {
            let mut e = h26x::encode::h265::H265Encoder::new(h26x::encode::Config {
                max_cu_depth: Some(depth),
                ..cfg.clone()
            })
            .expect("encoder");
            let mut out = Vec::new();
            for i in 0..4 {
                out.extend(
                    e.push(&test_picture(i))
                        .expect("picture")
                        .into_iter()
                        .map(|a| bytes::Bytes::from(a.data)),
                );
            }
            out.extend(
                e.flush()
                    .expect("flush")
                    .into_iter()
                    .map(|a| bytes::Bytes::from(a.data)),
            );
            out
        };
        for tier in [SpeedTier::Draft, SpeedTier::Standard, SpeedTier::Archive] {
            let want = h26x_sw_params(VideoCodec::H265, QualityTarget::Standard, tier).max_cu_depth;
            let (cfg, packets) = encode_at(VideoCodec::H265, tier, EncodeOverrides::default());
            assert_eq!(
                cfg.max_cu_depth,
                Some(want),
                "{tier:?}: the configuration does not carry the table's depth"
            );
            assert_eq!(
                packets,
                direct(&cfg, want),
                "{tier:?}: the stream is not the table depth's stream"
            );
            let other = if want == 0 { 2 } else { 0 };
            assert_ne!(
                direct(&cfg, want),
                direct(&cfg, other),
                "{tier:?}: depth {want} and {other} coded the same stream"
            );
        }
        let (h264, _) = encode_at(
            VideoCodec::H264,
            SpeedTier::Archive,
            EncodeOverrides::default(),
        );
        assert_eq!(h264.max_cu_depth, Some(0), "H.264 has no quadtree");
    }

    /// A `cu_depth=` override replaces the table's depth for H.265 at a tier
    /// whose row it is not (0 at `Standard`, 2 at `Draft`): the configuration
    /// carries it and the stream moves with it. An H.264 rung that names a
    /// depth above 0 is refused by name; `cu_depth=0` on H.264 is the H.264
    /// row itself.
    #[test]
    fn a_cu_depth_override_reaches_the_h265_encoder_and_h264_refuses_it() {
        use crate::encode::tuning::EncodeOverrides;
        let depth = |d: u8| EncodeOverrides {
            cu_depth: Some(d),
            ..Default::default()
        };
        let (table, table_out) = encode_at(
            VideoCodec::H265,
            SpeedTier::Standard,
            EncodeOverrides::default(),
        );
        let (std0, std0_out) = encode_at(VideoCodec::H265, SpeedTier::Standard, depth(0));
        let (draft2, _) = encode_at(VideoCodec::H265, SpeedTier::Draft, depth(2));
        assert_eq!(table.max_cu_depth, Some(2), "the Standard row");
        assert_eq!(std0.max_cu_depth, Some(0), "cu_depth=0 at Standard");
        assert_eq!(draft2.max_cu_depth, Some(2), "cu_depth=2 at Draft");
        assert_ne!(
            std0_out, table_out,
            "cu_depth=0 coded the table depth's stream"
        );

        let err = H26xEncoder::new(config_at(VideoCodec::H264, SpeedTier::Standard, depth(1)))
            .err()
            .expect("an H.264 rung with cu_depth=1 must refuse");
        let msg = format!("{err:#}");
        assert!(msg.contains("cu_depth=1") && msg.contains("H.264"), "{msg}");
        let (h264, _) = encode_at(VideoCodec::H264, SpeedTier::Standard, depth(0));
        assert_eq!(h264.max_cu_depth, Some(0), "cu_depth=0 on H.264");
    }

    /// Width, height and frame rate of the clip [`encode_clip`] codes.
    const CLIP: (u32, u32, f64) = (96, 64, 30.0);

    /// Picture `i` of a clip with somewhere for bits to go: a pseudo-random
    /// texture panning two samples a picture, over a gradient, with chroma
    /// that moves too. Deterministic, so every run codes the same stream.
    fn clip_picture(i: u32) -> Vec<u8> {
        let (w, h, _) = CLIP;
        let hash = |x: u32, y: u32| -> u32 {
            let mut v = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77);
            v ^= v >> 15;
            v.wrapping_mul(0xC2B2_AE3D) >> 24
        };
        let mut data: Vec<u8> = (0..w * h)
            .map(|p| (((p % w) + 2 * i) / 4 * 3 + p / w + hash((p % w) + 2 * i, p / w) / 3) as u8)
            .collect();
        let (cw, ch) = (w / 2, h / 2);
        data.extend((0..cw * ch).map(|p| (96 + ((p % cw) + i) % 64) as u8));
        data.extend((0..cw * ch).map(|p| (160 - (p / cw + i) % 48) as u8));
        data
    }

    /// Code `frames` pictures of [`clip_picture`] at `frame_rate` with
    /// `overrides`; the configuration the h26x encoder was built from and
    /// the Annex B stream.
    fn encode_clip(
        codec: VideoCodec,
        overrides: crate::encode::tuning::EncodeOverrides,
        frames: u32,
        frame_rate: f64,
    ) -> (h26x::encode::Config, Vec<u8>) {
        let (w, h, _) = CLIP;
        let cfg = EncoderConfig {
            width: w,
            height: h,
            frame_rate,
            ..config_at(codec, SpeedTier::Draft, overrides)
        };
        let mut enc = H26xEncoder::new(cfg).expect("encoder");
        let mut out = Vec::new();
        for i in 0..frames {
            let frame = VideoFrame::new(
                clip_picture(i).into(),
                w,
                h,
                PixelFormat::Yuv420p,
                ColorSpace::Bt709,
                u64::from(i),
            );
            enc.send_frame(&frame).expect("frame");
            while let Some(p) = enc.receive_packet().expect("packet") {
                out.extend_from_slice(&p.data);
            }
        }
        enc.flush().expect("flush");
        while let Some(p) = enc.receive_packet().expect("packet") {
            out.extend_from_slice(&p.data);
        }
        (enc.cfg.clone(), out)
    }

    fn bitrate(bps: u32) -> crate::encode::tuning::EncodeOverrides {
        crate::encode::tuning::EncodeOverrides {
            bitrate: Some(bps),
            ..Default::default()
        }
    }

    /// A rate with `buffer=0`: no coded picture buffer declared.
    fn unbuffered(bps: u32) -> crate::encode::tuning::EncodeOverrides {
        crate::encode::tuning::EncodeOverrides {
            buffer_ms: Some(0),
            ..bitrate(bps)
        }
    }

    /// A rung with no rate is the constant-QP encode it always was — the
    /// table's quantiser, no buffer, no lookahead — for both codecs; a rung
    /// with one reaches the encoder as its rate controller's target.
    #[test]
    fn a_bitrate_reaches_the_encoder_and_none_stays_constant_qp() {
        use crate::encode::tuning::h26x_sw_params;
        for codec in [VideoCodec::H264, VideoCodec::H265] {
            let (cqp, _) = encode_at(codec, SpeedTier::Draft, EncodeOverrides::default());
            let qp = h26x_sw_params(codec, QualityTarget::Standard, SpeedTier::Draft).qp;
            assert_eq!(
                (cqp.rate, cqp.cpb_ms, cqp.lookahead),
                (h26x::encode::RateControl::ConstantQp(qp), 0, 0),
                "{codec:?}"
            );
            // A rate gets the table's one-second buffer unless it names its
            // own, and `buffer=0` declares none.
            let (abr, _) = encode_at(codec, SpeedTier::Draft, bitrate(250_000));
            assert_eq!(
                (abr.rate, abr.cpb_ms),
                (h26x::encode::RateControl::Bitrate { bps: 250_000 }, 1000),
                "{codec:?}"
            );
            let o = crate::encode::tuning::EncodeOverrides {
                buffer_ms: Some(500),
                ..bitrate(250_000)
            };
            let (buffered, _) = encode_at(codec, SpeedTier::Draft, o);
            assert_eq!(buffered.cpb_ms, 500, "{codec:?}");
            let (none, _) = encode_at(codec, SpeedTier::Draft, unbuffered(250_000));
            assert_eq!(none.cpb_ms, 0, "{codec:?}");
        }
    }

    /// The rate controller is steering: four times the target codes a
    /// clearly larger stream, and each lands within the gate's band of what
    /// it was asked for. A controller that ignored its target would code the
    /// two targets alike.
    #[test]
    fn two_targets_code_ordered_sizes_near_their_targets() {
        let frames = 60;
        let secs = f64::from(frames) / CLIP.2;
        for codec in [VideoCodec::H264, VideoCodec::H265] {
            let achieved = |bps: u32| -> f64 {
                let (_, stream) = encode_clip(codec, bitrate(bps), frames, CLIP.2);
                stream.len() as f64 * 8.0 / secs / f64::from(bps)
            };
            let (low, high) = (achieved(150_000), achieved(600_000));
            let (low_bits, high_bits) = (low * 150_000.0, high * 600_000.0);
            assert!(
                high_bits > 2.0 * low_bits,
                "{codec:?}: 600k coded {high_bits:.0} bit/s, 150k {low_bits:.0}"
            );
            for (ratio, target) in [(low, "150k"), (high, "600k")] {
                assert!(
                    (0.5..=2.0).contains(&ratio),
                    "{codec:?} at {target}: {ratio:.3} of target"
                );
            }
        }
    }

    /// A buffer is declared, and the stream keeps to it: the crate's HRD
    /// checker, reading only the stream, finds the declared rate and size
    /// (snapped down to what the syntax carries) and no underflow, for both
    /// codecs.
    #[test]
    fn a_buffered_rung_declares_its_buffer_and_conforms() {
        for codec in [VideoCodec::H264, VideoCodec::H265] {
            let o = crate::encode::tuning::EncodeOverrides {
                buffer_ms: Some(1000),
                ..bitrate(300_000)
            };
            let (_, stream) = encode_clip(codec, o, 60, CLIP.2);
            let report = h26x::encode::hrd::verify(&stream).expect("the stream declares an HRD");
            assert_eq!(
                report.bit_rate,
                300_000 / 64 * 64,
                "{codec:?}: declared rate"
            );
            assert_eq!(
                report.cpb_size,
                300_000 / 16 * 16,
                "{codec:?}: a one-second buffer"
            );
            assert!(report.conforms(), "{codec:?}: {report:?}");
            let (_, abr) = encode_clip(codec, unbuffered(300_000), 60, CLIP.2);
            assert!(
                h26x::encode::hrd::verify(&abr).is_err(),
                "{codec:?}: no buffer, no HRD"
            );
        }
    }

    /// The rate handed to the encoder puts each picture's budget at
    /// `bps / frame_rate`, whatever whole frame rate the encoder was given.
    #[test]
    fn the_encoder_rate_follows_the_real_frame_rate() {
        assert_eq!(encoder_bps(3_000_000, 30.0, 30), 3_000_000);
        assert_eq!(encoder_bps(3_000_000, 25.0, 25), 3_000_000);
        assert_eq!(encoder_bps(3_000_000, 30_000.0 / 1001.0, 30), 3_003_000);
        assert_eq!(encoder_bps(3_000_000, 24_000.0 / 1001.0, 24), 3_003_000);
        assert_eq!(encoder_bps(1_000_000, 12.5, 13), 1_040_000);
        assert_eq!(
            encoder_bps(1_000_000, 0.0, 1),
            1_000_000,
            "an unknown rate is left alone"
        );
        let (cfg, _) = encode_clip(VideoCodec::H264, bitrate(1_000_000), 2, 30_000.0 / 1001.0);
        assert_eq!(
            (cfg.fps, cfg.rate),
            (30, h26x::encode::RateControl::Bitrate { bps: 1_001_000 })
        );
    }

    /// A lookahead reaches an H.265 bitrate rung's encoder; H.264's rate
    /// controller has none, so it codes with none (and says so) rather than
    /// being refused. On a constant-QP rung, which has no controller, it is
    /// the macroblock tree's depth.
    #[test]
    fn a_lookahead_reaches_h265_bitrate_rungs_only() {
        use crate::encode::tuning::EncodeOverrides;
        let la = |o: EncodeOverrides| EncodeOverrides {
            lookahead_frames: Some(8),
            ..o
        };
        let (h265, _) = encode_at(VideoCodec::H265, SpeedTier::Draft, la(bitrate(250_000)));
        let (h264, _) = encode_at(VideoCodec::H264, SpeedTier::Draft, la(bitrate(250_000)));
        let (cqp, _) = encode_at(
            VideoCodec::H265,
            SpeedTier::Draft,
            la(EncodeOverrides::default()),
        );
        assert_eq!((h265.lookahead, h264.lookahead, cqp.lookahead), (8, 0, 0));
        assert_eq!(
            (h265.tree_lookahead, h264.tree_lookahead, cqp.tree_lookahead),
            (0, 0, 8)
        );
    }

    /// `force_keyframe_next` makes the next frame *sent* an IDR, with or
    /// without a lookahead holding pictures back — the chunked path calls it
    /// on the first kept frame after a lead-in and slices by that frame, so
    /// a keyframe landing on a lead-in picture instead leaves the chunk
    /// opening on a picture that predicts from discarded ones. Also within a
    /// lookahead of the end, where only the flush offers that picture: an
    /// H.265 rate lookahead, and each tier's macroblock tree (15 / 40 / 50
    /// pictures for H.264, 16 for H.265) on a constant-QP rung.
    #[test]
    fn a_forced_keyframe_lands_on_the_next_frame_sent_under_a_lookahead() {
        use crate::encode::tuning::EncodeOverrides;
        let rate = |lookahead| EncodeOverrides {
            lookahead_frames: Some(lookahead),
            ..bitrate(300_000)
        };
        let cqp = EncodeOverrides::default;
        let cases = [
            (VideoCodec::H265, SpeedTier::Draft, rate(0), 20u32),
            (VideoCodec::H265, SpeedTier::Draft, rate(4), 20),
            (VideoCodec::H265, SpeedTier::Draft, rate(4), 12),
            (VideoCodec::H265, SpeedTier::Standard, cqp(), 20),
            (VideoCodec::H264, SpeedTier::Draft, cqp(), 20),
            (VideoCodec::H264, SpeedTier::Standard, cqp(), 20),
            (VideoCodec::H264, SpeedTier::Archive, cqp(), 12),
        ];
        for (codec, tier, o, frames) in cases {
            let tag = format!(
                "{codec:?} {tier:?} lookahead {:?}, {frames} frames",
                o.lookahead_frames
            );
            let (w, h, fps) = CLIP;
            let cfg = EncoderConfig {
                width: w,
                height: h,
                frame_rate: fps,
                ..config_at(codec, tier, o)
            };
            let mut enc = H26xEncoder::new(cfg).expect("encoder");
            let mut keyframes = Vec::new();
            let mut count = 0;
            let mut drain = |enc: &mut H26xEncoder| {
                while let Some(p) = enc.receive_packet().expect("packet") {
                    count += 1;
                    if p.is_keyframe {
                        keyframes.push(p.pts);
                    }
                }
            };
            for i in 0..frames {
                if i == 10 {
                    enc.force_keyframe_next().expect("force");
                }
                let frame = VideoFrame::new(
                    clip_picture(i).into(),
                    w,
                    h,
                    PixelFormat::Yuv420p,
                    ColorSpace::Bt709,
                    u64::from(i),
                );
                enc.send_frame(&frame).expect("frame");
                drain(&mut enc);
            }
            enc.flush().expect("flush");
            drain(&mut enc);
            keyframes.sort_unstable();
            assert_eq!(count, frames, "{tag}: one packet per frame");
            assert_eq!(keyframes, vec![0, 10], "{tag}: keyframes at {keyframes:?}");
        }
    }

    /// Every rate request this tier cannot code is refused by name before
    /// the encoder is built, in the words of the knob the caller wrote.
    #[test]
    fn impossible_rate_requests_are_refused_by_name() {
        use crate::encode::tuning::EncodeOverrides;
        let refuse = |cfg: EncoderConfig, words: &[&str]| {
            let err = H26xEncoder::new(cfg).err().expect("must refuse");
            let msg = format!("{err:#}");
            assert!(
                words.iter().all(|w| msg.contains(w)),
                "{words:?} not all in: {msg}"
            );
        };
        let at = |codec, o| config_at(codec, SpeedTier::Draft, o);
        refuse(
            EncoderConfig {
                quality: 28,
                ..at(VideoCodec::H264, bitrate(500_000))
            },
            &["crf=28", "bitrate=500000"],
        );
        refuse(
            EncoderConfig {
                constant_qp: true,
                ..at(VideoCodec::H265, bitrate(500_000))
            },
            &["constqp", "bitrate=500000"],
        );
        refuse(
            at(
                VideoCodec::H264,
                EncodeOverrides {
                    buffer_ms: Some(500),
                    ..Default::default()
                },
            ),
            &["buffer=500ms", "no bitrate"],
        );
        refuse(
            at(
                VideoCodec::H265,
                EncodeOverrides {
                    lookahead_frames: Some(251),
                    ..bitrate(500_000)
                },
            ),
            &["lookahead=251"],
        );
        refuse(at(VideoCodec::H265, bitrate(0)), &["bitrate=0"]);
        // AV1: an average rate is the software AV1 encoder's to code; a
        // buffer beside it is not.
        assert_eq!(
            rate_refusal(VideoCodec::Av1, &bitrate(500_000), None, false),
            None
        );
        let buffered = EncodeOverrides {
            buffer_ms: Some(1000),
            ..bitrate(500_000)
        };
        let av1 = rate_refusal(VideoCodec::Av1, &buffered, None, false).expect("no buffer model");
        assert!(
            av1.contains("software AV1") && av1.contains("buffer=1000ms"),
            "{av1}"
        );
        let crf = rate_refusal(VideoCodec::Av1, &bitrate(500_000), Some(30), false)
            .expect("crf and bitrate");
        assert!(crf.contains("crf=30"), "{crf}");
        // A buffer of 0 is no buffer, whatever else the rung names.
        let zero = EncodeOverrides {
            buffer_ms: Some(0),
            ..Default::default()
        };
        assert_eq!(rate_refusal(VideoCodec::H264, &zero, Some(28), true), None);
    }

    /// A constant-rate rung is judged backend-agnostically by
    /// `rate_refusal`: an AV1 one passes (the cards code it), and one this
    /// tier cannot code as asked is refused in the knob's words.
    #[test]
    fn a_constant_rate_rung_is_judged_by_rate_refusal() {
        use crate::encode::tuning::{EncodeOverrides, RateMode};
        let cbr = |bps| EncodeOverrides {
            rate_mode: Some(RateMode::Constant),
            ..bitrate(bps)
        };
        assert_eq!(
            rate_refusal(VideoCodec::Av1, &cbr(2_000_000), None, false),
            None
        );
        assert_eq!(
            rate_refusal(VideoCodec::H264, &cbr(2_000_000), None, false),
            None
        );
        let crf =
            rate_refusal(VideoCodec::H264, &cbr(2_000_000), Some(23), false).expect("crf and cbr");
        assert!(crf.contains("crf=23") && crf.contains("rate=cbr"), "{crf}");
        let none = EncodeOverrides {
            rate_mode: Some(RateMode::Constant),
            ..Default::default()
        };
        assert!(
            rate_refusal(VideoCodec::H265, &none, None, false)
                .expect("no rate")
                .contains("no bitrate")
        );
        const { assert!(CODES_CONSTANT_RATE) };
    }

    /// A constant-rate rung reaches the encoder as a bitrate rung with
    /// `cbr` set and its buffer, and the stream keeps the promise: the
    /// crate's HRD checker, reading only the stream, finds the declared rate
    /// and buffer with neither an underflow nor (under `cbr_flag`) an
    /// overflow; and the stream spends its rate, filler data making up what
    /// the pictures do not: at least 98% of the rate over the clip, and at
    /// most the rate plus the buffer's initial fullness (the arrival of a
    /// constant-rate stream runs from the first bit to the last removal, a
    /// buffer's delay longer than the clip). An average rung leaves `cbr`
    /// off.
    #[test]
    fn a_constant_rate_rung_codes_cbr_and_keeps_its_buffer() {
        use crate::encode::tuning::{EncodeOverrides, RateMode};
        let frames = 90;
        let secs = f64::from(frames) / CLIP.2;
        for codec in [VideoCodec::H264, VideoCodec::H265] {
            let (avg_cfg, _) = encode_at(codec, SpeedTier::Draft, bitrate(250_000));
            assert!(!avg_cfg.cbr, "{codec:?}: an average rung is not cbr");
            for (bps, buffer_ms) in [(300_000u32, None), (800_000, Some(500u32))] {
                let o = EncodeOverrides {
                    rate_mode: Some(RateMode::Constant),
                    buffer_ms,
                    ..bitrate(bps)
                };
                let (cfg, stream) = encode_clip(codec, o, frames, CLIP.2);
                assert!(cfg.cbr, "{codec:?}");
                assert_eq!(
                    cfg.cpb_ms,
                    buffer_ms.unwrap_or(1000),
                    "{codec:?}: the rung's buffer"
                );
                let report = h26x::encode::hrd::verify(&stream)
                    .unwrap_or_else(|e| panic!("{codec:?} at {bps}: {e}"));
                assert_eq!(
                    report.bit_rate,
                    u64::from(bps) / 64 * 64,
                    "{codec:?}: declared rate"
                );
                assert!(
                    report.conforms(),
                    "{codec:?} at {bps}: {:?} / {:?}",
                    report.underflow,
                    report.overflow
                );
                let bits = stream.len() as f64 * 8.0;
                let (floor, ceiling) = (
                    0.98 * f64::from(bps) * secs,
                    f64::from(bps) * secs + report.cpb_size as f64,
                );
                assert!(
                    (floor..=ceiling).contains(&bits),
                    "{codec:?} at {bps}: {bits:.0} bits over {secs} s, outside {floor:.0}..={ceiling:.0}"
                );
            }
        }
    }

    /// A rate past what H.265 Level 4.0 carries, with the default one-second
    /// buffer, is coded rather than refused: the encoder labels the stream
    /// with a level that admits it, and the buffer it declares is the one
    /// asked for (at the syntax's 64 bit/s unit) and kept to.
    #[test]
    fn a_rate_past_level_4_is_coded_with_its_buffer() {
        assert_eq!(
            rate_refusal(VideoCodec::H265, &bitrate(20_000_000), None, false),
            None
        );
        let (cfg, stream) = encode_clip(VideoCodec::H265, bitrate(20_000_000), 10, CLIP.2);
        assert_eq!(cfg.cpb_ms, 1000);
        let report = h26x::encode::hrd::verify(&stream).expect("the stream declares an HRD");
        assert_eq!(report.bit_rate, 20_000_000 / 64 * 64);
        assert!(report.conforms(), "{report:?}");
    }

    /// The NAL units of one H.264 access unit with `unit_type`, without
    /// their one-byte headers, emulation prevention removed.
    fn nals_of_type(au: &[u8], unit_type: u8) -> Vec<Vec<u8>> {
        h26x::nal::annexb_nals(au)
            .filter(|n| h26x::nal::H264NalHeader::parse(n).map(|h| h.unit_type) == Some(unit_type))
            .map(|n| h26x::nal::unescape_rbsp(&n[1..]))
            .collect()
    }

    /// The colour reaches the stream: encode one frame with a full-range
    /// BT.709 description and read the SPS back with the crate's own
    /// (public) H.264 parser — the reader the decoders use, not a second
    /// bit-level reading here. Both native encoders take the same
    /// `Config`, so a `colour` left `None` fails this for H.265 too.
    #[test]
    fn the_colour_description_is_in_the_sps_the_encoder_writes() {
        let cm = ColorMetadata {
            transfer: TransferFn::Bt709,
            matrix_coefficients: 1,
            colour_primaries: 1,
            full_range: true,
            ..ColorMetadata::default()
        };
        let au = first_access_unit(cm);
        let sps = nals_of_type(&au, 7);
        let [sps] = sps.as_slice() else {
            panic!("one SPS in the first access unit, got {}", sps.len())
        };
        let sps = h26x::h264::Sps::parse(sps).expect("the SPS parses");
        let vui = sps.vui.as_ref().expect("the SPS carries a VUI");
        assert_eq!(vui.colour_description, Some((1, 1, 1)));
        assert!(vui.full_range, "video_full_range_flag");
    }

    /// The HDR10 static metadata reaches the stream as the two SEIs, and
    /// as the bytes x265 writes for the same values (the fixture h26x's
    /// own writer test holds; here it proves the plumbing regroups the ten
    /// integers into the right fields — red into red, max above min).
    /// The crate has no reader for these SEIs; the gate's readers (HM's SEI
    /// printout for H.265, the gate's own payload parser for H.264) read
    /// these bytes as `red_x=34000/50000 … max_luminance=10000000/10000`.
    #[test]
    fn the_hdr10_static_metadata_is_in_the_seis_the_encoder_writes() {
        let cm = ColorMetadata {
            transfer: TransferFn::St2084,
            matrix_coefficients: 9,
            colour_primaries: 9,
            full_range: false,
            mastering_display: Some(MasteringDisplay {
                primaries_r_x: 34000,
                primaries_r_y: 16000,
                primaries_g_x: 13250,
                primaries_g_y: 34500,
                primaries_b_x: 7500,
                primaries_b_y: 3000,
                white_point_x: 15635,
                white_point_y: 16450,
                max_luminance: 10_000_000,
                min_luminance: 1,
            }),
            content_light_level: Some(ContentLightLevel {
                max_cll: 1000,
                max_fall: 400,
            }),
        };
        let au = first_access_unit(cm);
        let seis: Vec<String> = nals_of_type(&au, 6)
            .iter()
            .map(|n| {
                let hex: Vec<String> = n.iter().map(|b| format!("{b:02x}")).collect();
                hex.concat()
            })
            .collect();
        // payloadType 137, 24 bytes (G B R WP, max, min), trailing bits;
        // emulation prevention already removed by `nals_of_type`.
        let mdcv = "891833c286c41d4c0bb884d03e803d134042009896800000000180".to_string();
        // payloadType 144, 4 bytes: 1000, 400.
        let cll = "900403e8019080".to_string();
        assert!(
            seis.contains(&mdcv),
            "mastering display SEI {mdcv} not among {seis:?}"
        );
        assert!(
            seis.contains(&cll),
            "content light level SEI {cll} not among {seis:?}"
        );
        // And none without the metadata.
        let au = first_access_unit(ColorMetadata::default());
        assert!(nals_of_type(&au, 6).is_empty(), "no SEI for SDR metadata");
    }
}
