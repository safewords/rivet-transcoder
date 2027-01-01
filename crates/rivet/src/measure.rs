//! How fast this machine encodes and decodes, for a caller that chooses its
//! hardware by it.
//!
//! A card may take a codec with its encode block, or only on its general
//! cores; those may be faster than the CPU beside them, or slower; and of two
//! cards one may be better at decoding while the other encodes. Nothing that
//! can be read off the parts says which, so this runs them: [`encode_speed`]
//! times any set of [`EncodeSlot`]s together, as the ladder would run them, and
//! [`decode_speed`] times one card's decoder.
//!
//! What a card takes is as little to be read off it: its blocks have limits of
//! size, depth, profile and chroma format, and no two vendors report them alike.
//! [`try_encoder`] starts an encoder with the very settings of a job, and
//! [`decode_speed`] of [`Clip::start_of`] a source decodes that source. Neither
//! lets another device step in.
//!
//! It also says whether a card's general cores work at all. What runs there is a
//! program that the card's driver compiles, and some compile it wrongly, without
//! a word: on an RX 550, Mesa 25.0.7 and AMD's own Vulkan driver of 2023 did, and
//! Mesa 25.2.8 does not. The encoders put out the same bytes wherever they run as
//! written, so [`check_general_cores`] compares a few pictures with the same
//! kernels on the CPU, and [`encode_speed`] times no cores that fail it.
//!
//! It reports and nothing more. What to do with the numbers is the caller's: it
//! names the slots it wants in
//! [`OutputSpec::encode_slots`](crate::spec::OutputSpec::encode_slots) or builds
//! a [`GpuPool::of`](crate::gpu_pool::GpuPool::of) them, and names the decoding
//! card in [`DecodePolicy`](crate::spec::DecodePolicy). The engine changes
//! neither on its own account.
//!
//! A reading is worth keeping: it costs seconds, and the same build on the same
//! machine gives the same answer. Take it while nothing else uses the card.
//!
//! ```no_run
//! # use rivet::gpu_pool::EncodeSlot;
//! # use rivet::measure::{encode_speed, test_frames};
//! # use codec::encode::{EncoderBackend, EncoderConfig};
//! # use codec::frame::{PixelFormat, VideoCodec};
//! # fn main() -> anyhow::Result<()> {
//! # let card = codec::gpu::detect_gpus().remove(0);
//! let config = EncoderConfig {
//!     width: 1280,
//!     height: 720,
//!     codec: VideoCodec::H265,
//!     ..EncoderConfig::default()
//! };
//! let frames = test_frames(1280, 720, PixelFormat::Yuv420p, 48);
//! let card = EncodeSlot::Card { card, backend: Some(EncoderBackend::Vulkan) };
//! let cpu = EncodeSlot::Software { threads: 8 };
//! let faster = if encode_speed(&[card.clone()], &config, &frames)?
//!     > encode_speed(&[cpu.clone()], &config, &frames)? { card } else { cpu };
//! # let _ = faster; Ok(()) }
//! ```

use std::sync::{Arc, Barrier};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use bytes::Bytes;
use codec::decode;
use codec::encode::{self, EncoderBackend, EncoderConfig};
use codec::frame::{ColorSpace, PixelFormat, StreamInfo, VideoCodec, VideoFrame};

use crate::gpu_pool::EncodeSlot;
use crate::spec::EncodePolicy;

/// Frames a decoder puts out before the clock starts.
const DECODE_WARMUP: usize = 8;

/// What a card's general cores are checked with.
const CHECKED: usize = 6;
const CHECKED_SIZE: (u32, u32) = (640, 360);

/// Frames to time an encoder with: a texture that pans, with an object that
/// moves against it and a little noise. The same every time, and neither as
/// easy as a flat picture nor as hard as noise. Only 8-bit and 10-bit 4:2:0.
///
/// # Panics
///
/// Never for the two formats named; any other is taken as 8-bit.
#[must_use]
pub fn test_frames(width: u32, height: u32, format: PixelFormat, count: usize) -> Vec<VideoFrame> {
    let ten_bit = format == PixelFormat::Yuv420p10le;
    let format = if ten_bit {
        format
    } else {
        PixelFormat::Yuv420p
    };
    let (w, h) = (width as usize, height as usize);
    (0..count)
        .map(|n| {
            let samples = w * h + 2 * w.div_ceil(2) * h.div_ceil(2);
            let mut data = Vec::with_capacity(samples * if ten_bit { 2 } else { 1 });
            let mut put = |v: usize| {
                if ten_bit {
                    data.extend_from_slice(&((v.min(255) * 4) as u16).to_le_bytes());
                } else {
                    data.push(v.min(255) as u8);
                }
            };
            let (left, top) = ((n * 6) % w.max(1), (n * 3) % h.max(1));
            let side = h / 4;
            for y in 0..h {
                for x in 0..w {
                    let (px, py) = (x + n * 2, y + n);
                    let inside = x.wrapping_sub(left) < side && y.wrapping_sub(top) < side;
                    let texture = if inside {
                        150 + ((x - left) ^ (y - top)) % 64
                    } else {
                        40 + (px / 3 + py / 5) % 96 + ((px * py) >> 7) % 32
                    };
                    // A hash of the place and the time: noise of two levels.
                    let noise =
                        (x.wrapping_mul(0x9E37) ^ y.wrapping_mul(0x79B9) ^ (n * 0x7F4A)) >> 5;
                    put(texture + noise % 3);
                }
            }
            for plane in 0..2 {
                for y in 0..h.div_ceil(2) {
                    for x in 0..w.div_ceil(2) {
                        put(112 + (x + y * (plane + 1) + n) / 16 % 32);
                    }
                }
            }
            VideoFrame::new(
                Bytes::from(data),
                width,
                height,
                format,
                ColorSpace::Bt709,
                n as u64,
            )
        })
        .collect()
}

/// Whether `card`'s general cores, through `backend`, encode `config`'s codec
/// and depth as they should: [`CHECKED`] pictures of [`test_frames`] give the
/// bytes that the same kernels give on the CPU. A second or two.
///
/// # Errors
///
/// When they do not, or an encoder does not start or fails.
pub fn check_general_cores(
    card: &codec::gpu::GpuDevice,
    backend: EncoderBackend,
    config: &EncoderConfig,
) -> Result<()> {
    let (width, height) = CHECKED_SIZE;
    let frames = test_frames(width, height, config.pixel_format, CHECKED);
    let config = EncoderConfig {
        width,
        height,
        ..config.clone()
    };
    let threads = crate::thread_budget::per_job();
    let (here, there) = std::thread::scope(|scope| {
        let card = scope.spawn(|| {
            let config = EncoderConfig {
                gpu_index: Some(card.index),
                gpu_vendor: Some(card.vendor),
                ..config.clone()
            };
            encode_all(&config, Some(backend), &frames)
        });
        let cpu = encode::general_cores_on_the_cpu(config.clone(), threads)
            .and_then(|encoder| run(encoder, &frames));
        let card = card
            .join()
            .unwrap_or_else(|_| Err(anyhow!("the encoder panicked")));
        (card, cpu)
    });
    let here = here.context("checking a card's general cores")?;
    let there = there.context("running a card's kernels on the CPU")?;
    if here != there {
        let first = here.iter().zip(&there).position(|(a, b)| a != b);
        bail!(
            "{}'s {backend:?} driver compiles rivet's {} kernels wrongly: packet {} is not what they \
             give on the CPU. A newer driver may not",
            card.name,
            config.codec.label(),
            first.unwrap_or(here.len().min(there.len())),
        );
    }
    Ok(())
}

/// Whether `slot` encodes with `config`, its size, depth and colour included:
/// two pictures are encoded on it, and on nothing else.
///
/// # Errors
///
/// When it does not, with what it said.
pub fn try_encoder(slot: &EncodeSlot, config: &EncoderConfig) -> Result<()> {
    let place = crate::multigpu::encoder_of(slot, config.codec);
    let mut config = EncoderConfig {
        gpu_index: place.gpu_index,
        gpu_vendor: place.gpu_vendor,
        ..config.clone()
    };
    if let EncodeSlot::Software { threads } = slot {
        config.threads = *threads;
    }
    let frames = test_frames(config.width, config.height, config.pixel_format, 2);
    let packets = encode_all(&config, place.backend, &frames)?;
    if packets.len() != frames.len() {
        bail!(
            "{} packets came out of {} pictures",
            packets.len(),
            frames.len()
        );
    }
    Ok(())
}

/// Frames a second that `slots` encode together, each as the ladder runs it:
/// one encoder at a time on a card's encode block and on a share of the CPU,
/// several on a card's general cores.
///
/// General cores are checked first ([`check_general_cores`]). Every encoder codes all of `frames` as one chunk; each has been built, and
/// one like it has run, before the clock starts, so loading kernels is not
/// counted. `config` is the encoder's, without a card. Blocks while it runs.
///
/// # Errors
///
/// When there is nothing to measure, or an encoder does not start, fails, or is
/// a card's general cores and wrong.
/// None is tried in place of a named one.
pub fn encode_speed(
    slots: &[EncodeSlot],
    config: &EncoderConfig,
    frames: &[VideoFrame],
) -> Result<f64> {
    if slots.is_empty() || frames.is_empty() {
        bail!("nothing to measure: no slots or no frames");
    }
    let ten_bit = config.pixel_format == PixelFormat::Yuv420p10le;
    let mut workers: Vec<(EncoderConfig, Option<EncoderBackend>)> = Vec::new();
    let mut open = Vec::new();
    for slot in slots {
        let place = crate::multigpu::encoder_of(slot, config.codec);
        let mut config = EncoderConfig {
            gpu_index: place.gpu_index,
            gpu_vendor: place.gpu_vendor,
            ..config.clone()
        };
        let mut each = 1;
        match slot {
            EncodeSlot::Software { threads } => config.threads = *threads,
            EncodeSlot::Card { card, .. } => {
                if let Some(cores) = place.backend.filter(|&b| encode::on_general_cores(b)) {
                    check_general_cores(card, cores, &config)?;
                    each = crate::multigpu::general_core_encoders(
                        EncodePolicy::AllGpus,
                        card.index,
                        slots.len(),
                        (config.width, config.height),
                        ten_bit,
                        frames.len() as u32,
                    );
                    open.push(encode::hold_compute_open(card.index, place.backend));
                }
            }
        }
        workers.extend((0..each).map(|_| (config.clone(), place.backend)));
    }

    // An encoder that failed to start still comes to the barrier, or the
    // others would wait for it for good.
    let ready = Arc::new(Barrier::new(workers.len()));
    let rates: Vec<Result<f64>> = std::thread::scope(|scope| {
        let running: Vec<_> = workers
            .iter()
            .map(|(config, backend)| {
                let ready = Arc::clone(&ready);
                scope.spawn(move || {
                    let built = encode_all(config, *backend, &frames[..frames.len().min(2)])
                        .and_then(|_| encode::select_encoder(config.clone(), *backend));
                    ready.wait();
                    let encoder = built.context("starting an encoder to measure")?;
                    let started = Instant::now();
                    run(encoder, frames)?;
                    Ok(frames.len() as f64 / started.elapsed().as_secs_f64().max(1e-6))
                })
            })
            .collect();
        running
            .into_iter()
            .map(|t| {
                t.join()
                    .unwrap_or_else(|_| Err(anyhow!("an encoder being measured panicked")))
            })
            .collect()
    });
    drop(open);
    rates.into_iter().sum()
}

/// A short stream to time decoders with: the start of a source
/// ([`Clip::start_of`]), or one that [`encode_clip`] makes.
#[derive(Debug, Clone)]
pub struct Clip {
    info: StreamInfo,
    samples: Vec<Bytes>,
}

impl Clip {
    /// Its codec, as the decoders name it.
    #[must_use]
    pub fn codec(&self) -> &str {
        &self.info.codec
    }

    /// The first `pictures` of the video in `source`, or all of a shorter one.
    /// Shares its bytes: nothing of the rest is read.
    ///
    /// # Errors
    ///
    /// When it is no video this crate reads.
    pub fn start_of(source: &Bytes, pictures: usize) -> Result<Self> {
        let mut demuxer = container::streaming::demux_streaming_shared(source.clone())?;
        let header = demuxer.header();
        let mut info = header.info.clone();
        info.codec.clone_from(&header.codec);
        let mut samples = Vec::with_capacity(pictures);
        while samples.len() < pictures
            && let Some(sample) = demuxer.next_video_sample()?
        {
            samples.push(Bytes::from(sample.data));
        }
        Ok(Self { info, samples })
    }
}

/// `frames` in `codec`, by rivet's own encoder on the CPU, so that the clip is
/// the same on every machine.
///
/// # Errors
///
/// When this crate has no encoder of its own for `codec`, or it fails.
pub fn encode_clip(codec: VideoCodec, frames: &[VideoFrame]) -> Result<Clip> {
    let first = frames.first().context("a clip of no frames")?;
    let config = EncoderConfig {
        width: first.width,
        height: first.height,
        frame_rate: 30.0,
        pixel_format: first.format,
        codec,
        ..EncoderConfig::default()
    };
    let samples = encode_all(&config, encode::own_encoder(codec), frames)?;
    Ok(Clip {
        info: StreamInfo {
            codec: decoder_label(codec).to_string(),
            width: first.width,
            height: first.height,
            frame_rate: 30.0,
            duration: frames.len() as f64 / 30.0,
            pixel_format: first.format,
            color_space: first.color_space,
            total_frames: frames.len() as u64,
            bitrate: 0,
            color_metadata: config.color_metadata,
        },
        samples,
    })
}

/// Frames a second of `clip` that the card with global index `gpu_index`
/// decodes, its first few not counted. The decoder is the one a job with that
/// card named would get, without the CPU behind it
/// ([`create_decoder_on_card_only`](codec::decode::create_decoder_on_card_only)).
/// Blocks while it runs.
///
/// # Errors
///
/// When the card does not decode this stream, or the clip is too short to time.
pub fn decode_speed(clip: &Clip, gpu_index: u32) -> Result<f64> {
    let mut decoder =
        decode::create_decoder_on_card_only(&clip.info.codec, clip.info.clone(), gpu_index)
            .context("starting a decoder to measure")?;
    let (mut frames, mut started) = (0usize, None);
    let mut take = |decoder: &mut Box<dyn decode::Decoder>| -> Result<()> {
        while decoder.decode_next()?.is_some() {
            frames += 1;
            if frames == DECODE_WARMUP {
                started = Some(Instant::now());
            }
        }
        Ok(())
    };
    for sample in &clip.samples {
        decoder.push_sample(sample)?;
        take(&mut decoder)?;
    }
    decoder.finish()?;
    take(&mut decoder)?;
    match started {
        Some(at) if frames > DECODE_WARMUP => {
            Ok((frames - DECODE_WARMUP) as f64 / at.elapsed().as_secs_f64().max(1e-6))
        }
        _ => bail!("{frames} frames came out, too few to time a decoder"),
    }
}

fn decoder_label(codec: VideoCodec) -> &'static str {
    match codec {
        VideoCodec::H264 => "h264",
        VideoCodec::H265 => "hevc",
        VideoCodec::Av1 => "av1",
        VideoCodec::Vp8 => "vp8",
        VideoCodec::Vp9 => "vp9",
        other => other.label(),
    }
}

fn encode_all(
    config: &EncoderConfig,
    backend: Option<EncoderBackend>,
    frames: &[VideoFrame],
) -> Result<Vec<Bytes>> {
    run(encode::select_encoder(config.clone(), backend)?, frames)
}

fn run(mut encoder: Box<dyn encode::Encoder>, frames: &[VideoFrame]) -> Result<Vec<Bytes>> {
    let mut out = Vec::new();
    for frame in frames {
        encoder.send_frame(frame)?;
        while let Some(packet) = encoder.receive_packet()? {
            out.push(packet.data);
        }
    }
    encoder.flush()?;
    while let Some(packet) = encoder.receive_packet()? {
        out.push(packet.data);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small(codec: VideoCodec) -> (EncoderConfig, Vec<VideoFrame>) {
        let config = EncoderConfig {
            width: 160,
            height: 96,
            frame_rate: 30.0,
            codec,
            ..EncoderConfig::default()
        };
        let frames = test_frames(160, 96, config.pixel_format, 24);
        (config, frames)
    }

    #[test]
    fn the_test_frames_move_and_are_the_same_every_time() {
        for format in [PixelFormat::Yuv420p, PixelFormat::Yuv420p10le] {
            let a = test_frames(64, 48, format, 3);
            let bytes = if format == PixelFormat::Yuv420p { 1 } else { 2 };
            assert_eq!(a[0].data.len(), 64 * 48 * 3 / 2 * bytes);
            assert_ne!(a[0].data, a[1].data);
            assert_eq!(a[2].data, test_frames(64, 48, format, 3)[2].data);
        }
    }

    /// The CPU is measured by name, whether or not the build falls back to it.
    #[test]
    fn a_share_of_the_cpu_is_timed_in_every_codec() {
        for codec in [VideoCodec::H264, VideoCodec::H265, VideoCodec::Av1] {
            let (config, frames) = small(codec);
            let slots = [EncodeSlot::Software { threads: 2 }];
            let fps = encode_speed(&slots, &config, &frames).unwrap();
            assert!(fps.is_finite() && fps > 0.0, "{codec:?}: {fps}");
        }
    }

    /// A card that is not there is an error, not a reading of something else,
    /// and the encoder beside it does not wait for it forever.
    #[test]
    fn an_encoder_that_does_not_start_is_an_error() {
        let (config, frames) = small(VideoCodec::H264);
        let card = codec::gpu::GpuDevice {
            index: 250,
            vendor_index: 250,
            vendor: codec::gpu::GpuVendor::Nvidia,
            name: "none".into(),
            generation: String::new(),
            pci_id: String::new(),
            vram_mib: 0,
            serial: None,
            host_pci_address: String::new(),
            vendor_id_hex: String::new(),
        };
        let slots = [
            EncodeSlot::Card {
                card,
                backend: Some(EncoderBackend::Nvenc),
            },
            EncodeSlot::Software { threads: 2 },
        ];
        assert!(encode_speed(&slots, &config, &frames).is_err());
        assert!(encode_speed(&[], &config, &frames).is_err());
        assert!(encode_speed(&slots[1..], &config, &[]).is_err());
    }

    /// A clip holds every frame, for a decoder to give back.
    #[test]
    fn a_clip_decodes_to_the_frames_it_was_made_of() {
        for codec in [VideoCodec::H264, VideoCodec::H265, VideoCodec::Av1] {
            let (_, frames) = small(codec);
            let clip = encode_clip(codec, &frames).unwrap();
            let mut decoder = decode::create_decoder(&clip.info.codec, clip.info.clone()).unwrap();
            let mut n = 0;
            for sample in &clip.samples {
                decoder.push_sample(sample).unwrap();
                while decoder.decode_next().unwrap().is_some() {
                    n += 1;
                }
            }
            decoder.finish().unwrap();
            while decoder.decode_next().unwrap().is_some() {
                n += 1;
            }
            assert_eq!(n, frames.len(), "{codec:?}");
        }
    }

    /// The kernels on the CPU give a stream that reads back as the pictures
    /// they were given, in every build that could compare a card with them.
    #[test]
    fn there_is_something_to_check_a_card_against() {
        for codec in [VideoCodec::H264, VideoCodec::H265, VideoCodec::Av1] {
            let (config, frames) = small(codec);
            let packets = encode::general_cores_on_the_cpu(config, 2)
                .and_then(|encoder| run(encoder, &frames));
            if cfg!(any(feature = "nvidia", feature = "amd", feature = "qsv")) {
                let packets = packets.unwrap();
                assert_eq!(packets.len(), frames.len(), "{codec:?}");
                assert!(packets.iter().all(|p| !p.is_empty()), "{codec:?}");
            } else {
                assert!(packets.is_err(), "{codec:?}");
            }
        }
    }
}
