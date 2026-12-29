//! What an encoder implements, [`Encoder`], and what it is built from,
//! [`EncoderConfig`], with the checks every hardware encoder begins with.

use anyhow::Result;
use frame::{ColorMetadata, PixelFormat, VideoCodec, VideoFrame};
use gpu::cards::GpuVendor;

use crate::tuning::{self, QualityTarget, SpeedTier};

pub use frame::EncodedPacket;

pub trait Encoder: Send {
    /// Gives the encoder the next frame.
    ///
    /// # Errors
    ///
    /// When the frame is not in the configured format, has too little data, or
    /// the encoder fails on it.
    fn send_frame(&mut self, frame: &VideoFrame) -> Result<()>;
    /// Tells the encoder no more frames come; the packets left are then
    /// received.
    ///
    /// # Errors
    ///
    /// When the encoder fails on the frames it still holds.
    fn flush(&mut self) -> Result<()>;
    /// The next coded packet, or `None` when there is none yet.
    ///
    /// # Errors
    ///
    /// When the encoder fails, or its output cannot be read.
    fn receive_packet(&mut self) -> Result<Option<EncodedPacket>>;

    /// Force the **next** frame to be an IDR — a self-contained random-access
    /// point — regardless of where the encoder's own GOP cadence would place
    /// one.
    ///
    /// The chunked multi-GPU path needs this. It feeds each worker a lead-in
    /// margin of frames that are encoded to warm up rate control and then
    /// discarded, so the first *kept* frame is not at the encoder's frame 0
    /// and must be promoted to an IDR explicitly or the chunk won't stitch.
    ///
    /// Defaults to unsupported so a backend that hasn't implemented it says so
    /// rather than silently producing a chunk that can't stand alone; callers
    /// fall back to encoding without a lead-in.
    ///
    /// # Errors
    ///
    /// When the backend cannot do it.
    fn force_keyframe_next(&mut self) -> Result<()> {
        anyhow::bail!("this encoder backend cannot force a keyframe")
    }

    /// Restart this session as if it had just been built, keeping the
    /// expensive part — the device context, the driver session, the surface
    /// and bitstream rings — and discarding everything a new stream must not
    /// inherit: reference pictures, rate-control and lookahead state, any
    /// packet not yet collected, and the GOP position, so the **next frame
    /// sent is an IDR** that opens a closed GOP.
    ///
    /// The chunked multi-GPU path is the caller. It encodes chunks out of
    /// order across cards and concatenates them, which is only correct when
    /// every chunk stands alone; a fresh encoder per chunk guaranteed that at
    /// the cost of ~1300 session constructions on a feature-length file.
    /// After `reset()` the session must give the same guarantee: the first
    /// packet out is a keyframe, and no packet of the previous chunk is
    /// still queued — `receive_packet` returns `None` until a frame is sent.
    ///
    /// Call it only after [`flush`](Self::flush) has been drained; a backend
    /// may refuse (or flush for itself) otherwise. The session may be used
    /// for an unlimited number of streams this way.
    ///
    /// Defaults to [`ResetUnsupported`] so a backend that hasn't implemented
    /// it says so by type, and the caller rebuilds instead — exactly the
    /// previous behaviour — rather than trusting a reset that did nothing.
    ///
    /// # Errors
    ///
    /// [`ResetUnsupported`] when the backend cannot do it, and otherwise when
    /// the session does not restart.
    fn reset(&mut self) -> Result<()> {
        Err(ResetUnsupported.into())
    }
}

/// The error [`Encoder::reset`] returns when the backend has no reset path.
///
/// A type rather than a message so a caller can tell "rebuild, this backend
/// can't" (silent, expected) from "the reset failed" (worth a warning) with a
/// `downcast_ref`, and never by matching text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResetUnsupported;

impl std::fmt::Display for ResetUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("this encoder backend cannot reset a session; rebuild it instead")
    }
}

impl std::error::Error for ResetUnsupported {}

/// Encoder configuration.
///
/// Prefer `target` + `tier` — `quality` and `speed_preset` are the
/// legacy per-encoder escape hatches and are kept so existing callers
/// compile. When `quality` is set to its sentinel (`u8::MAX`) the
/// adapter derives the quantizer from `target` instead. Same for
/// `speed_preset` (`u8::MAX` sentinel → derive from `tier`).
///
/// `PartialEq` is what lets a pooled session be matched to the next chunk:
/// two configs that compare equal describe the same stream, so a session
/// built for one can be reset and reused for the other.
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    pub width: u32,
    pub height: u32,
    pub frame_rate: f64,
    /// Legacy escape hatch. `u8::MAX` means "derive from `target`".
    /// Otherwise a CRF on the codec's own scale ([`crf_scale_max`]): the
    /// software AV1 encoder takes four times it as `base_q_idx`; NVENC
    /// scales it to its CQ range.
    pub quality: u8,
    /// Legacy escape hatch. `u8::MAX` means "derive from `tier`".
    pub speed_preset: u8,
    pub keyframe_interval: u32,
    /// Perceptual quality target. Defaults to `Standard` (VMAF ~90).
    pub target: QualityTarget,
    /// Speed tier (Draft / Standard / Archive). Defaults to `Standard`.
    pub tier: SpeedTier,
    /// What the caller asked for on top of `target`/`tier`, already resolved
    /// for this rung.
    ///
    /// Default is empty and empty is inert — see
    /// `tuning::EncodeOverrides`. The caller resolves an
    /// `EncodePolicy` against a `RungContext` and puts the answer here; the
    /// encoders read it rather than knowing anything about ladders.
    pub overrides: tuning::EncodeOverrides,
    /// Thread budget for this encoder instance. `0` means "use all cores".
    /// When the pipeline runs N variants in parallel it should set this to
    /// `num_cpus / N` to avoid oversubscribing the software encoders' worker
    /// pools (the h26x, AV1, VP8, VP9, MPEG-2, MPEG-4 Part 2 and `ProRes`
    /// software encoders all code on this many threads).
    pub threads: usize,
    /// Input pixel format. Drives the encoder's bit-depth dispatch
    /// (the software AV1 encoder + NVENC/AMF/QSV, roadmap #5).
    /// `Yuv420p` → 8-bit AV1 Profile 0; `Yuv420p10le` → 10-bit AV1
    /// Profile 0 (10-bit 4:2:0 is allowed in Profile 0 per AV1 §5.5.2
    /// — `seq_profile=0`, `seq_color_config` emits `high_bitdepth=1`,
    /// `twelve_bit=0`). HW backends pick the matching surface fourcc:
    /// NVENC `YUV420_10BIT`, AMF `P010`, QSV `P010` + `BitDepthLuma=10`.
    /// Set once at encoder construction; flipping mid-session requires
    /// reinitialising. The muxer's `pixi`-equivalent + AV1 sequence
    /// header in `av1C` carry the bit depth so HDR-capable browsers
    /// see 10-bit signaling.
    pub pixel_format: PixelFormat,
    /// Source color metadata. Encoders write
    /// `color_primaries` / `transfer_characteristics` /
    /// `matrix_coefficients` / `color_range` into the AV1 sequence
    /// header so HDR-capable players see the correct PQ/HLG transfer
    /// and BT.2020 primaries straight off the bitstream — not just the
    /// container `colr` atom (the hardware backends; complements
    /// Squad-18's container-side colr nclx writer). Without bitstream
    /// signalling, players that prefer the OBU header over the box
    /// (e.g. Chromium video framework) would silently fall back to
    /// BT.709. Defaults to SDR BT.709.
    pub color_metadata: ColorMetadata,
    /// Explicit GPU device index for HW encoders on multi-GPU hosts.
    /// When `Some(idx)`, `select_encoder` binds NVENC / AMF / QSV /
    /// Vulkan AV1 / `FFmpeg` hwaccel encoders to the device with
    /// `GpuDevice.index == idx`. When `None` (default), the first
    /// GPU of each vendor is used — matches the original pre-multi-GPU
    /// behaviour.
    ///
    /// Pipeline `transcode::run` assigns `variant_idx % devices.len()`
    /// per variant so a multi-variant job on a multi-GPU host spreads
    /// work across devices, matching the Python original's
    /// `ThreadPoolExecutor(max_workers=device_count)` per-variant fan-out.
    pub gpu_index: Option<u32>,
    /// Explicit vendor pin for HW encoder dispatch. When `Some(v)`,
    /// `select_encoder` skips the NVIDIA → AMD → Intel preference
    /// chain and goes DIRECTLY to the encoder backend matching `v`
    /// (NVENC for Nvidia, AMF for Amd, QSV for Intel). Used by the
    /// CMAF orchestrator to honor the `GpuPool`'s lease — when the
    /// pool hands out an Intel slot (because the NVIDIA card is
    /// already encoding), this field tells the factory to dispatch
    /// to QSV instead of falling back to NVENC and pinning every
    /// variant to the NVIDIA card.
    ///
    /// `None` (default) preserves the legacy NVIDIA-first chain so
    /// CPU-only paths + tests + non-pool callers behave unchanged.
    pub gpu_vendor: Option<GpuVendor>,
    /// Prefer **constant-QP** rate control over the bitrate/quality default.
    /// Set by the multi-GPU single-file path under `ChunkSeamMode::ParallelConstQp`
    /// so independently-encoded chunks have a flat quality across the stitched
    /// seams. On NVENC this selects `RateControlMode::ConstQp` (the wrapper then
    /// uses the preset's default QP — the `target` bitrate mapping is skipped).
    /// AMD/QSV already encode constant-quality, so this is a no-op for them.
    pub constant_qp: bool,
    /// Output video codec. `Av1` (default, royalty-clean) or `H264` / `H265`
    /// for legacy-player compatibility. The HW backends dispatch the codec
    /// id / profile on this; the muxer picks the matching sample entry.
    pub codec: VideoCodec,
}

/// Sentinel meaning "derive from `target` or `tier`".
pub const AUTO_FROM_TARGET: u8 = u8::MAX;

/// Refuse, by name, a rung that asks `backend` for a bitrate or a coded
/// picture buffer: an average rate is coded by the software encoders only —
/// the native H.264 / H.265 one (`h26x_sw`), the AV1 one (`av1_sw`), and
/// rivet's own VP9 / MPEG-2 / MPEG-4 encoders. Every other backend encodes to
/// its quality target, and one that took the rung anyway would hand back a stream at whatever rate
/// that target came to — the request dropped with nothing to say so. Each
/// backend calls this before it touches a driver.
///
/// A constant-rate rung (`RateMode::Constant`) is refused here too: a backend
/// that codes one calls [`constant_rate_request`] instead.
///
/// # Errors
///
/// When the rung asks for a bitrate or a buffer.
pub fn refuse_rate(backend: &str, config: &EncoderConfig) -> Result<()> {
    let o = &config.overrides;
    if o.rate_mode == Some(tuning::RateMode::Constant) {
        anyhow::bail!(
            "{backend} does not code a constant rate, and this rung asks for one (rate=cbr, bitrate={:?}): \
             run it on a GPU (QSV, NVENC or AMF code a constant rate), or drop rate=cbr",
            o.bitrate
        );
    }
    if o.bitrate.is_some() || o.buffer_ms.is_some_and(|ms| ms > 0) {
        anyhow::bail!(
            "{backend} encodes to a quality target, and this rung asks for a rate (bitrate={:?}, \
             buffer={:?}ms): an average rate is coded by the software encoders (`h26x` for H.264 / \
             H.265, `av1` for AV1). Run the rung on the software encoder, or drop the bitrate and \
             encode to a quality target",
            o.bitrate,
            o.buffer_ms
        );
    }
    Ok(())
}

/// The rate request of a rung for a backend that codes a constant rate (QSV,
/// NVENC, AMF): `Some` rate for a constant-rate rung it can code, `None` for
/// a rung coded to its quality target, and an error, by name, for anything
/// else — a constant-rate rung that cannot be coded as asked
/// ([`tuning::constant_rate_refusal`]), or an average rate, which only the
/// software tier codes ([`refuse_rate`]). Each such backend calls this before
/// it touches a driver.
///
/// # Errors
///
/// As above, for a rate that cannot be coded as asked.
pub fn constant_rate_request(
    backend: &str,
    config: &EncoderConfig,
) -> Result<Option<tuning::ConstantRate>> {
    let o = &config.overrides;
    if o.rate_mode != Some(tuning::RateMode::Constant) {
        refuse_rate(backend, config)?;
        return Ok(None);
    }
    let crf = (config.quality != AUTO_FROM_TARGET).then_some(config.quality);
    if let Some(why) = tuning::constant_rate_refusal(o, crf, config.constant_qp) {
        anyhow::bail!("{backend}: {why}");
    }
    Ok(tuning::ConstantRate::from_overrides(o))
}

/// Whether hardware backend `backend` encodes `codec` at all — the web set
/// (AV1, H.264, H.265) on all three, and VP9 on QSV: Intel's `VDEnc` VP9
/// encoder (profile 0 8-bit, profile 2 10-bit; Arc A-series / DG2 and Meteor
/// Lake — not Battlemage or Lunar Lake, whose media blocks decode VP9 only,
/// per Intel's media-driver feature tables; a card without it refuses at
/// `MFXVideoENCODE_Init` and the chain moves on). NVENC encodes no VP8 or
/// VP9 (NVIDIA's NVENC application note: H.264, HEVC, AV1), and AMF has no
/// VP8 / VP9 encoder component (AMF SDK: AVC, HEVC, AV1). No hardware
/// backend here encodes VP8, MPEG-2, MPEG-4 Part 2 or `ProRes`. The software
/// backends answer `false`: see `native_backend_for` in `rivet-codec` for
/// those.
#[must_use]
pub fn hardware_encodes(backend: EncoderBackend, codec: VideoCodec) -> bool {
    match backend {
        EncoderBackend::Nvenc | EncoderBackend::Amf => codec.is_web_set(),
        EncoderBackend::Qsv => codec.is_web_set() || codec == VideoCodec::Vp9,
        _ => false,
    }
}

/// Refuse, by name, a codec hardware backend `backend` does not encode
/// ([`hardware_encodes`]). Each hardware backend calls this first, so
/// nothing below it sees such a codec.
///
/// # Errors
///
/// When `backend` does not encode `codec`.
pub fn refuse_unencoded_codec(backend: EncoderBackend, codec: VideoCodec) -> Result<()> {
    if !hardware_encodes(backend, codec) {
        let name = match backend {
            EncoderBackend::Nvenc => "NVENC",
            EncoderBackend::Amf => "AMF",
            _ => "QSV",
        };
        anyhow::bail!(
            "{name} does not encode {}; {} is encoded by rivet's own encoder (`{}`){}",
            codec.label(),
            codec.label(),
            codec.label(),
            if codec == VideoCodec::Vp9 {
                " or by QSV on an Intel card that has VP9 encode"
            } else {
                ""
            }
        );
    }
    Ok(())
}

/// The top of a codec's CRF scale.
///
/// Shared so a shifted CRF can be clamped without a backend's private copy —
/// and so it can never land on [`AUTO_FROM_TARGET`], which would turn "the
/// worst quality this codec has" into "ignore the caller's CRF entirely".
#[must_use]
pub fn crf_scale_max(codec: VideoCodec) -> u8 {
    match codec {
        VideoCodec::H264 | VideoCodec::H265 => 51,
        // AV1 has 0..=63, and VP8 / VP9 take libvpx's `cq-level` scale, the
        // same; MPEG-2 / MPEG-4 their own quantiser codes
        // (`encode::native::quantizer`). ProRes takes none.
        VideoCodec::Av1 | VideoCodec::Vp8 | VideoCodec::Vp9 | VideoCodec::ProRes(_) => 63,
        VideoCodec::Mpeg2 | VideoCodec::Mpeg4 => 31,
    }
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            frame_rate: 30.0,
            quality: AUTO_FROM_TARGET,
            speed_preset: AUTO_FROM_TARGET,
            keyframe_interval: 240,
            target: QualityTarget::Standard,
            tier: SpeedTier::Standard,
            overrides: tuning::EncodeOverrides::default(),
            threads: 0,
            // 8-bit SDR baseline — keeps every existing
            // `EncoderConfig { ..default() }` literal compiling and
            // behaving unchanged. 10-bit callers (the software AV1 encoder
            // or the HW backends) explicitly opt in by setting
            // `pixel_format = Yuv420p10le` and populating
            // `color_metadata` from the source.
            pixel_format: PixelFormat::Yuv420p,
            color_metadata: ColorMetadata::default(),
            gpu_index: None,
            gpu_vendor: None,
            constant_qp: false,
            codec: VideoCodec::Av1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderBackend {
    Nvenc,
    Amf,
    Qsv,
    /// The encoders of `h26x` and `av1` with their sample work on an NVIDIA
    /// card's CUDA cores, in `nvidia` builds. By name, or behind
    /// NVENC with `RIVET_CUDA_ENCODE=1`.
    Cuda,
    /// The same on an AMD card's compute units, in `amd` builds. By name, or
    /// behind AMF with `RIVET_HIP_ENCODE=1`.
    Hip,
    /// The same through `OpenCL`: on an Intel card's general cores in `qsv` builds,
    /// and an AMD card's in `amd` builds. By name, or behind QSV, and behind AMF
    /// and HIP, with `RIVET_OPENCL_ENCODE=1`.
    OpenCl,
    /// The native software H.264 / H.265 encoders (`h26x_sw`). Asking for
    /// this by name works with or without the `h26x-fallback` feature — the
    /// feature gates only whether the chain reaches it unasked.
    H26x,
    /// rivet's own software AV1 encoder (`av1_sw`), by name; likewise
    /// independent of `av1-sw-fallback`.
    Av1,
    /// This workspace's own `ProRes` encoder (`prores_sw`): the only `ProRes`
    /// encoder, always reachable for `ProRes`.
    ProRes,
    /// This workspace's own VP8 encoder (`vp8_sw`).
    Vp8,
    /// This workspace's own VP9 encoder (`vp9_sw`), profiles 0-3.
    Vp9,
    /// This workspace's own MPEG-2 Video encoder (`mpeg2_sw`).
    Mpeg2,
    /// This workspace's own MPEG-4 Part 2 encoder (`mpeg4_sw`).
    Mpeg4,
}
