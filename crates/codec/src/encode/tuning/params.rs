//! Per-encoder parameter structs, rate-control enums, quality presets,
//! and associated constants.
//!
//! These are the concrete knob-sets that the adapter functions in
//! `adapters.rs` produce. Each encoder backend (software AV1, NVENC, AMF, QSV)
//! consumes the matching struct directly.

// ─── software AV1 (rivet-av1) ───────────────────────────────────

/// Concrete parameters for rivet's own software AV1 encoder (`av1::Config`).
///
/// Consumed in `crates/codec/src/encode/av1_sw.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Av1SwParams {
    /// `base_q_idx`: 1–255, lower = higher quality (four times libaom's
    /// `cq-level`).
    pub quantizer: u32,
    /// Half-width of the full-pel motion search, in pixels: Draft 8,
    /// Standard 16, Archive 32.
    pub search_range: i32,
    /// The encoder's effort (`av1::Config::speed`, 0 slowest to 10
    /// fastest): how much of its rate-distortion search and which tools
    /// run. Draft 8, Standard 6, Archive 4.
    pub speed: u32,
    /// Tile columns asked for by an override (`tiles=CxR`); `None` lets the
    /// encoder take as many as its threads can code in parallel.
    pub tile_columns: Option<u32>,
}

// ─── h26x (software H.264 / H.265) ───────────────────────────────

/// Concrete parameters for the native software H.264 / H.265 encoders
/// (`h26x::encode::Config`).
///
/// Consumed in `crates/codec/src/encode/h26x_sw.rs`. The quantiser is the
/// ordinary H.26x 0..51 QP — the same currency as an x264 / x265 CRF and as
/// the QSV H.26x table, so the anchors are shared with it rather than
/// re-derived.
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent switches of the encoder, public by name"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H26xSwParams {
    /// Constant quantiser, 0..=51, lower = higher quality.
    pub qp: u8,
    /// The speed tier, resolved through any `speed_tier` override. `h26x_sw`
    /// maps it onto the encoder's preset — `Draft` veryfast, `Standard`
    /// medium, `Archive` slow — with that preset's B pyramid and references.
    pub tier: super::SpeedTier,
    /// H.264 only: offer the 8x8 transform (High profile). Ignored by H.265.
    pub transform_8x8: bool,
    /// H.264 only: offer inter partitions below 16x16. Every tier but
    /// `Draft`, as the encoder's medium and slow presets search them.
    /// Ignored by H.265.
    pub subparts: bool,
    /// H.265 only: sample adaptive offset. Refused by H.264.
    pub sao: bool,
    /// Adaptive quantisation strength in tenths, 0 = off (from
    /// `EncodeOverrides::aq_strength_tenths`). Both codecs: an offset per
    /// CTB in H.265, per macroblock (`mb_qp_delta`) in H.264.
    pub aq_strength_tenths: u8,
    /// Weighted prediction on P pictures (from
    /// `EncodeOverrides::weighted_pred`). Both codecs.
    pub weighted_pred: bool,
    /// H.265 only: how many times the coding quadtree may split a CTB
    /// (`h26x::encode::Config::max_cu_depth`), 0 = one coding unit per CTB.
    /// Always 0 for H.264, which codes 16x16 macroblocks and whose encoder
    /// refuses a depth above 0 by name.
    pub max_cu_depth: u32,
    /// The rate the rung is coded to, bits per second (from
    /// `EncodeOverrides::bitrate`), or `None` for constant QP at `qp` —
    /// the default. With a rate the encoder's controller picks a quantiser
    /// per picture and `qp` is not consulted.
    pub bitrate: Option<u32>,
    /// A bitrate rung's coded picture buffer, milliseconds of `bitrate`;
    /// 0 declares none. Meaningless without `bitrate` (from
    /// `EncodeOverrides::buffer_ms`, else the table's default).
    pub buffer_ms: u32,
    /// A bitrate rung's rate-control lookahead, pictures (from
    /// `EncodeOverrides::lookahead_frames`, else the table's default). H.265
    /// only: the H.264 rate controller has no calibrated lookahead, and a
    /// constant-QP rung no controller to inform, so `h26x_sw` codes both
    /// with none.
    pub lookahead: u32,
}

// ─── NVENC ───────────────────────────────────────────────────────

/// Concrete parameters for NVENC AV1 (`NV_ENC_CONFIG` + `NV_ENC_RC_PARAMS`).
///
/// Consumed in `crates/codec/src/encode/nvenc.rs` when populating
/// `NV_ENC_INITIALIZE_PARAMS.encode_config` (currently null — see
/// `reviews/codec-review-3.md` issues 1-3).
///
/// GUID is returned as its raw 16-byte form so the caller can splat
/// it into the SDK's `#[repr(C)] Guid { data1: u32, data2: u16,
/// data3: u16, data4: [u8;8] }` without this module depending on the
/// FFI struct definitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvencAv1Params {
    /// Rate control mode. Values are the SDK constants
    /// `NV_ENC_PARAMS_RC_CONSTQP = 0`, `NV_ENC_PARAMS_RC_VBR = 1`,
    /// `NV_ENC_PARAMS_RC_CBR = 2`. The table emits CONSTQP (archive) or
    /// VBR+targetQuality (all other tiers); CBR is laid over it by the
    /// backend for a constant-rate rung (`rate=cbr`), not chosen here.
    pub rc_mode: NvencRateControl,
    /// AV1 CQ target (for VBR mode) or constant QP (for CONSTQP mode).
    /// Range 0–63 for AV1 (NOT 0-51 — that range is H.264/HEVC).
    pub cq: u8,
    /// Preset GUID raw bytes, ready to splat into a `#[repr(C)] Guid`.
    /// Order: data1 (4 bytes, u32 LE), data2 (2 bytes u16 LE),
    /// data3 (2 bytes u16 LE), data4 (8 raw bytes).
    pub preset_guid: [u8; 16],
    /// `NV_ENC_TUNING_INFO` — always `HIGH_QUALITY (1)` for this
    /// service; never low-latency.
    pub tuning_info: u32,
    /// Adaptive quantization strength 0–15. 0 disables AQ. ~8 is
    /// a reasonable default under `HIGH_QUALITY` tuning.
    pub aq_strength: u8,
    /// Lookahead depth (frames). 0 disables. Higher = better quality
    /// bias at cost of latency.
    pub lookahead_depth: u32,
    /// `NV_ENC_CONFIG_AV1.numTileColumns`.
    pub num_tile_columns: u32,
    /// `NV_ENC_CONFIG_AV1.numTileRows`.
    pub num_tile_rows: u32,
    /// `NV_ENC_CONFIG_AV1.outputAnnexBFormat`. Always 0 (LOB) for
    /// MP4 muxing — AV1-ISOBMFF requires `obu_has_size_field = 1`.
    pub output_annex_b_format: u32,
    /// `NV_ENC_CONFIG_AV1.repeatSeqHdr`. Always 1 so every IDR
    /// carries a sequence header for seeking.
    pub repeat_seq_hdr: u32,
}

/// NVENC rate control modes actually used by this service. The numeric
/// value matches the SDK's `NV_ENC_PARAMS_RC_MODE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum NvencRateControl {
    /// `NV_ENC_PARAMS_RC_CONSTQP = 0`. Every frame gets the same QP.
    /// Strict archival mode — bitrate floats.
    ConstQp = 0,
    /// `NV_ENC_PARAMS_RC_VBR = 1` with `targetQuality` set. NVENC's
    /// CQ mode — quality-stable across content.
    VbrTargetQuality = 1,
}

// ─── AMF ─────────────────────────────────────────────────────────

/// Concrete parameters for AMD AMF AV1 (VCN on RDNA3+).
///
/// AMF is property-driven: every knob is set via
/// `AMFComponent::SetProperty(name, value)` using wide-string names
/// defined in `vendor/amd/VideoEncoderAV1.h`. The adapter emits integer
/// ranges that exactly match the property-value ranges the AMF runtime
/// accepts — out-of-range values return `AMF_INVALID_ARG`.
///
/// Consumed in `crates/codec/src/encode/amf.rs::AmfEncoder::new`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmfAv1Params {
    /// `AMF_VIDEO_ENCODER_AV1_RATE_CONTROL_METHOD`. CQP for archive,
    /// QVBR (quality-VBR) for the common quality-target tiers.
    pub rc_mode: AmfRateControl,
    /// `AMF_VIDEO_ENCODER_AV1_Q_INDEX_INTRA`. AV1 QP index 0..255 (the
    /// full AV1 quantizer range — NOT 0..63; that's NVENC's scale).
    pub q_index_intra: u8,
    /// `AMF_VIDEO_ENCODER_AV1_Q_INDEX_INTER`. Usually +8 on intra so
    /// P-frames spend fewer bits.
    pub q_index_inter: u8,
    /// `AMF_VIDEO_ENCODER_AV1_QVBR_QUALITY_LEVEL`. 1..100 when
    /// `rc_mode` == `QualityVbr`; ignored for CQP. Higher = better.
    pub qvbr_quality: u8,
    /// `AMF_VIDEO_ENCODER_AV1_QUALITY_PRESET`. Lower = better quality.
    pub quality_preset: AmfQualityPreset,
    /// `AMF_VIDEO_ENCODER_AV1_GOP_SIZE`. Frames between keyframes.
    pub gop_size: u32,
    /// `AMF_VIDEO_ENCODER_AV1_AQ_MODE`. 0=off, 1=CAQ (content-adaptive).
    pub aq_mode: u32,
    /// `AMF_VIDEO_ENCODER_AV1_TILES_PER_FRAME`. AMF picks the grid;
    /// we specify the total. 1 tile at ≤1080p, 4 at 1080p+, 4 at 4K
    /// (VCN is not very tile-parallel — more tiles hurts HQ).
    pub tiles_per_frame: u32,
}

/// AMF quality presets, backend-agnostic. Each AMF codec numbers its
/// `QUALITY_PRESET` enum differently (v1.4.36 headers: AV1 `0/30/70/100`
/// in `VideoEncoderAV1.h:128-131`, AVC `3/2/0/1` in
/// `VideoEncoderVCE.h:112-115`, HEVC `15/0/5/10` in
/// `VideoEncoderHEVC.h:107-110`), so the numeric value is assigned per codec
/// in `encode/amf/{av1,h26x}.rs`, not here. Lower is better quality / more
/// wall-clock. The transcode service never picks `Speed` (same rationale as
/// NVENC: no low-latency presets in this service — see research §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmfQualityPreset {
    HighQuality,
    Quality,
    Balanced,
    /// Not used by this service; kept in the enum so the mapping table
    /// stays complete for any future ultra-low-latency path.
    #[allow(dead_code)]
    Speed,
}

/// AMF rate control modes actually used by this service. The header value
/// is the same for all three codecs (`RATE_CONTROL_METHOD_CONSTANT_QP = 0`,
/// `QUALITY_VBR = 4`: `VideoEncoderAV1.h:91,95`, `VideoEncoderVCE.h:101,105`,
/// `VideoEncoderHEVC.h:80,84`) and is assigned in `encode/amf/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmfRateControl {
    /// Every frame gets the same quantiser. Archival, and the chunked
    /// path's `ParallelConstQp`.
    Cqp,
    /// Quality-target VBR — bitrate floats to hit a quality level, within
    /// explicit target / peak / VBV constraints.
    QualityVbr,
}

/// Concrete parameters for AMD AMF H.264 (`AMFVideoEncoderVCE_AVC`) and
/// H.265 (`AMFVideoEncoderHW_HEVC`).
///
/// The quantiser is the ordinary H.26x 0..51 QP, the same currency as the
/// QSV H.26x table and the native `h26x` software encoders, so the anchors
/// are shared with them rather than re-derived. Consumed in
/// `crates/codec/src/encode/amf/h26x.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmfH26xParams {
    /// `RateControlMethod` / `HevcRateControlMethod`. CQP for archive, QVBR
    /// for the common quality-target tiers.
    pub rc_mode: AmfRateControl,
    /// `QPI` / `HevcQP_I`, 0..=51.
    pub qp_i: u8,
    /// `QPP` / `HevcQP_P`, 0..=51; a small step coarser than intra.
    pub qp_p: u8,
    /// `QvbrQualityLevel` / `HevcQvbrQualityLevel`, 1..=51, **higher** =
    /// better (measured; the header only says "default = 23; range =
    /// 1-51"). `52 - qp_i`, see `adapters::qvbr_level_for_qp`.
    pub qvbr_quality: u8,
    /// `QualityPreset` / `HevcQualityPreset`, mapped per codec.
    pub quality_preset: AmfQualityPreset,
}

// ─── QSV ─────────────────────────────────────────────────────────

/// Concrete parameters for Intel QSV AV1 (oneVPL on Arc / Meteor Lake+).
///
/// oneVPL is struct-driven: `mfxVideoParam` carries every knob in fixed
/// fields (no property bag). The adapter produces the exact values we
/// splat into the struct in `crates/codec/src/encode/qsv.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsvAv1Params {
    /// `mfxVideoParam.mfx.RateControlMethod`. ICQ for the common
    /// quality targets; CQP for archive.
    pub rc_mode: QsvRateControl,
    /// `mfxVideoParam.mfx.ICQQuality` (ICQ mode) — 1..51 for AV1 per
    /// oneVPL 2.8+ dispatcher. 1=best, 51=worst. Mapped from libaom CQ.
    pub icq_quality: u16,
    /// `mfxVideoParam.mfx.QPI` (CQP mode) — AV1 q-index 0..255.
    pub qp_i: u16,
    /// `mfxVideoParam.mfx.QPP` (CQP mode) — inter-frame QP.
    pub qp_p: u16,
    /// `mfxVideoParam.mfx.TargetUsage`. 1=best quality, 7=best speed.
    pub target_usage: u16,
    /// `mfxVideoParam.mfx.GopPicSize`. Frames between keyframes.
    pub gop_pic_size: u16,
    /// Tile grid — `mfxExtAV1TileParam.NumTileColumns` / `NumTileRows`.
    pub num_tile_columns: u8,
    pub num_tile_rows: u8,
    /// `mfxVideoParam.mfx.LowPower`. The adapters set
    /// `MFX_CODINGOPTION_ON` (16) for every codec: AV1 encode on Arc /
    /// Meteor Lake+ is VDENC (low-power) only, the one AV1 encode entry
    /// point the iHD driver exposes, and VDENC covers H.264 and HEVC too.
    pub low_power: u16,
}

/// oneVPL tri-state option values (from `MFX_CODINGOPTION_*`).
/// Used for `LowPower` and a handful of other `mfxU16` toggles.
pub const MFX_CODINGOPTION_OFF: u16 = 32;
/// Not currently used but named so the value shows up next to `OFF`
/// whenever a future code path wants explicit on-switching.
#[allow(dead_code)]
pub const MFX_CODINGOPTION_ON: u16 = 16;

/// QSV AV1 rate control mode values match `MFX_RATECONTROL_*`
/// in `oneVPL/include/vpl/mfxstructs.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum QsvRateControl {
    /// `MFX_RATECONTROL_CQP = 3`.
    Cqp = 3,
    /// `MFX_RATECONTROL_ICQ = 8`. Intelligent constant quality — the
    /// QSV equivalent of CRF. Best match for a perceptual target.
    Icq = 8,
}
