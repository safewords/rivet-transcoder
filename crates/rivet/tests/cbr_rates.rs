//! Constant-rate (`rate=cbr`) encodes on an Intel GPU (QSV), read back from
//! the files the job wrote: for AV1, H.264 and H.265, the average rate is
//! within ±10% of the target, and no one-second window of the stream spends
//! more than the rate plus the buffer it declares (with a small margin);
//! and an HLS rendition coded at a constant rate declares that rate, plus
//! the audio's, as its BANDWIDTH.
//!
//! The input is made here by this workspace's own encoders
//! (`common::synth`). The test skips with a message when this build or host
//! has no Intel encoder (build with `--features qsv`). The Intel GPU CI job sets
//! `RIVET_REQUIRE_QSV=1`, which turns every skip into a failure, and
//! `TRANSCODE_ENCODER_BACKEND=qsv`, which pins the serial single-file
//! encoder to QSV.

mod common;

use std::path::Path;
use std::sync::{Arc, Mutex};

use rivet::codec::encode::tuning::{EncodeOverrides, RateMode};
use rivet::{
    EncodePolicy, GpuFamily, OutputSpec, Quality, Rung, RungArtifact, RungStatus, VideoCodecPolicy,
    fn_sink, run_job_blocking,
};

const FPS: u32 = 30;
const TARGET: u32 = 2_000_000;
const BUFFER_MS: u32 = 1000;

fn required() -> bool {
    std::env::var("RIVET_REQUIRE_QSV").is_ok_and(|v| v == "1")
}

/// Whether this run covers `codec` (`av1`, `h264`, `h265`):
/// `RIVET_TEST_CODECS` is a comma-separated list, unset for all of them. The
/// Intel GPU CI runs one job per codec and names its codec here.
fn wanted(codec: &str) -> bool {
    std::env::var("RIVET_TEST_CODECS").map_or(true, |list| {
        list.split(',')
            .any(|c| c.trim().eq_ignore_ascii_case(codec))
    })
}

/// Skip, or fail when the Intel GPU job requires the test to run.
fn skip(why: &str) {
    assert!(!required(), "cbr_rates: RIVET_REQUIRE_QSV=1 but: {why}");
    eprintln!("cbr_rates: SKIP, {why}");
}

/// Six seconds of noisy 1280x720 at 30 fps — content that wants more than
/// the target, so the rate controller is the thing holding the rate — with
/// a stereo AAC track. The source itself is coded at a fine fixed quantiser.
fn make_input() -> Vec<u8> {
    common::synth::clip(1280, 720, FPS, 6.0, 10, 0, true)
}

fn cbr() -> Quality {
    Quality::default().with_overrides(EncodeOverrides {
        rate_mode: Some(RateMode::Constant),
        bitrate: Some(TARGET),
        buffer_ms: Some(BUFFER_MS),
        ..Default::default()
    })
}

/// Run `spec`; `None` (after a skip) when this host or build cannot encode
/// it on the card.
fn run(input: &[u8], spec: &OutputSpec, out: Option<&Path>) -> Option<rivet::JobOutput> {
    let failures: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = {
        let failures = Arc::clone(&failures);
        fn_sink(move |p| {
            if p.status == RungStatus::Failed {
                failures.lock().unwrap().push(p.message.unwrap_or_default());
            }
        })
    };
    match run_job_blocking(input, spec, out, Arc::new(sink)) {
        Ok(o) if !o.rungs.is_empty() => Some(o),
        Ok(_) => {
            skip(&format!(
                "no rung was produced: {}",
                failures.lock().unwrap().join(" | ")
            ));
            None
        }
        Err(e) => {
            skip(&format!(
                "no Intel encoder for this job: {e:#}; rungs: {}",
                failures.lock().unwrap().join(" | ")
            ));
            None
        }
    }
}

/// Every video sample's size, in bytes, in decode order.
fn sample_sizes(mp4: &[u8]) -> Vec<usize> {
    let mut demux =
        rivet::container::streaming::demux_streaming_shared(bytes::Bytes::copy_from_slice(mp4))
            .expect("demux the output");
    let mut sizes = Vec::new();
    while let Some(s) = demux.next_video_sample().expect("sample") {
        sizes.push(s.data.len());
    }
    sizes
}

#[test]
fn a_constant_rate_holds_its_rate_on_an_intel_gpu() {
    let input = make_input();
    let buffer_bits = f64::from(TARGET) * f64::from(BUFFER_MS) / 1000.0;
    for (policy, name, key) in [
        (VideoCodecPolicy::Av1, "AV1", "av1"),
        (VideoCodecPolicy::H264, "H.264", "h264"),
        (VideoCodecPolicy::H265, "H.265", "h265"),
    ] {
        if !wanted(key) {
            continue;
        }
        // One encoder for the whole file, so the rate is held across it.
        let spec = OutputSpec::single_file(vec![Rung::new(1280, 720).with_quality(cbr())])
            .with_video_codec(policy)
            .encode_policy(EncodePolicy::SingleGpu(None));
        let Some(out) = run(&input, &spec, None) else {
            return;
        };
        let RungArtifact::File(mp4) = &out.rungs[0].artifact else {
            panic!("{name}: a single file")
        };
        let sizes = sample_sizes(mp4);
        assert!(
            sizes.len() >= (FPS * 5) as usize,
            "{name}: {} frames",
            sizes.len()
        );

        let seconds = sizes.len() as f64 / f64::from(FPS);
        let average = sizes.iter().sum::<usize>() as f64 * 8.0 / seconds;
        let achieved = average / f64::from(TARGET);
        let windows: Vec<f64> = sizes
            .windows(FPS as usize)
            .map(|w| w.iter().sum::<usize>() as f64 * 8.0)
            .collect();
        let peak = windows.iter().copied().fold(0.0, f64::max);
        let bound = f64::from(TARGET) + buffer_bits;
        eprintln!(
            "cbr_rates: {name}: {} frames, average {average:.0} bit/s ({achieved:.3} of {TARGET}), peak one-second \
             window {peak:.0} bits (bound {bound:.0})",
            sizes.len()
        );
        assert!(
            (0.90..=1.10).contains(&achieved),
            "{name}: average {average:.0} bit/s against {TARGET} ({achieved:.3})"
        );
        assert!(
            peak <= bound * 1.05,
            "{name}: a one-second window spent {peak:.0} bits, over the rate plus the buffer ({bound:.0})"
        );
    }
}

/// The average bit rate of `segments`.
fn rates_avg(segments: &[(f64, u64)]) -> f64 {
    let (secs, bytes) = segments
        .iter()
        .fold((0.0, 0u64), |(s, b), &(ss, bb)| (s + ss, b + bb));
    bytes as f64 * 8.0 / secs
}

/// `(seconds, bytes)` of every segment the media playlist `playlist` lists.
fn segments(playlist: &Path) -> Vec<(f64, u64)> {
    let dir = playlist.parent().unwrap();
    let playlist = std::fs::read_to_string(playlist).expect("media playlist");
    let lines: Vec<&str> = playlist.lines().collect();
    lines
        .iter()
        .enumerate()
        .filter_map(|(i, l)| {
            let secs: f64 = l
                .strip_prefix("#EXTINF:")?
                .trim_end_matches(',')
                .parse()
                .ok()?;
            let bytes = std::fs::metadata(dir.join(lines[i + 1].trim()))
                .expect("segment file")
                .len();
            Some((secs, bytes))
        })
        .collect()
}

#[test]
fn an_hls_constant_rate_rendition_declares_its_rate_plus_the_audio() {
    if !wanted("h264") {
        return;
    }
    let work = tempfile::tempdir().expect("temp dir");
    let input = make_input();
    let spec = OutputSpec::hls(vec![Rung::new(1280, 720).with_quality(cbr())], 2.0)
        .with_video_codec(VideoCodecPolicy::H264)
        .encode_policy(EncodePolicy::Family(GpuFamily::Intel));
    let root = work.path().join("hls");
    if run(&input, &spec, Some(&root)).is_none() {
        return;
    }
    let master = std::fs::read_to_string(root.join("master.m3u8")).expect("master playlist");
    let audio = segments(&root.join("audio").join("audio.m3u8"));
    let audio_peak = audio
        .iter()
        .map(|&(s, b)| b as f64 * 8.0 / s)
        .fold(0.0, f64::max);
    let inf = master
        .lines()
        .take_while(|l| l.trim() != "video/720p/playlist.m3u8")
        .last()
        .expect("the rendition's STREAM-INF");
    let attr = |name: &str| -> f64 {
        inf.split([',', ':'])
            .find_map(|a| a.strip_prefix(&format!("{name}=")))
            .unwrap_or_else(|| panic!("{name} in {inf}"))
            .parse()
            .unwrap()
    };
    let (bandwidth, average) = (attr("BANDWIDTH"), attr("AVERAGE-BANDWIDTH"));
    let video_avg = rates_avg(&segments(
        &root.join("video").join("720p").join("playlist.m3u8"),
    ));
    let audio_avg = rates_avg(&audio);
    eprintln!(
        "cbr_rates: HLS BANDWIDTH {bandwidth} AVERAGE-BANDWIDTH {average}; target {TARGET}, video average {video_avg:.0}, audio peak {audio_peak:.0}"
    );
    assert!(
        average <= bandwidth,
        "AVERAGE-BANDWIDTH {average} over BANDWIDTH {bandwidth}"
    );
    assert!(
        ((average - (video_avg + audio_avg)) / average).abs() <= 0.01,
        "AVERAGE-BANDWIDTH {average} is not the measured {video_avg:.0} + {audio_avg:.0}"
    );
    // BANDWIDTH is the declared rate plus the audio's peak — or, when the
    // card ran over its rate on average, that average: never below it.
    let floor = f64::from(TARGET) + audio_peak;
    let ceiling = f64::from(TARGET).max(video_avg) * 1.01 + audio_peak;
    assert!(
        bandwidth >= floor - 3.0 && bandwidth <= ceiling,
        "BANDWIDTH {bandwidth} is not the declared {TARGET} (or the {video_avg:.0} average) plus the audio's {audio_peak:.0}: {inf}"
    );
}

/// What two encoders put into one rung. In a module, for the encoders on
/// general cores, which a build without a vendor's feature does not have.
#[cfg(feature = "qsv")]
mod shared_rung {
    use super::{Arc, skip, wanted};
    use rivet::codec::decode::{Decoder, av1_sw::Av1Decoder, create_decoder, h26x_sw::H26xDecoder};
    use rivet::codec::encode::{
        EncodedPacket, Encoder, EncoderBackend, EncoderConfig, select_encoder,
    };
    use rivet::codec::encode::{av1_sw::Av1Encoder, h26x_sw::H26xEncoder};
    use rivet::codec::frame::{ColorSpace, PixelFormat, StreamInfo, VideoCodec, VideoFrame};
    use rivet::codec::pixel_format::{parse_av1_sequence_header, parse_h264_sps, parse_hevc_sps};
    use rivet::encoder_worker::{InvariantCheck, check_rung_invariant};
    use std::sync::RwLock;
    const CHUNK: usize = 12;

    /// Who codes a chunk: the card's encode block, or the encoder that runs on
    /// general cores, its kernels here on the CPU.
    #[derive(Clone, Copy, Debug)]
    enum By {
        Qsv,
        Cores,
    }

    fn encoder(mut cfg: EncoderConfig, by: By) -> anyhow::Result<Box<dyn Encoder>> {
        if let By::Cores = by {
            cfg.overrides.beside_silicon = true;
        }
        Ok(match (by, cfg.codec) {
            (By::Qsv, _) => select_encoder(cfg, Some(EncoderBackend::Qsv))?,
            (_, VideoCodec::Av1) => Box::new(Av1Encoder::on_device(
                cfg,
                Arc::new(|| Ok(Box::new(av1::gpu::device::HostDevice::new(4)) as _)),
            )?),
            _ => Box::new(H26xEncoder::on_device(
                cfg,
                Arc::new(|| Ok(Box::new(h26x::gpu::device::HostDevice::new(4)) as _)),
            )?),
        })
    }

    /// A chunk of `frames` frames.
    fn chunk(
        codec: VideoCodec,
        by: By,
        (width, height, fps): (u32, u32, u32),
        pixel_format: PixelFormat,
        frames: usize,
    ) -> Option<Vec<EncodedPacket>> {
        let cfg = EncoderConfig {
            width,
            height,
            frame_rate: f64::from(fps),
            codec,
            keyframe_interval: 30,
            pixel_format,
            ..Default::default()
        };
        let mut enc = encoder(cfg, by)
            .map_err(|e| eprintln!("{codec:?} {by:?}: {e:#}"))
            .ok()?;
        let deep = pixel_format == PixelFormat::Yuv420p10le;
        let samples = (width * height * 3 / 2) as usize;
        let mut out = Vec::new();
        for t in 0..frames {
            let at = |i: usize| (40 + (i / 7 + i / width as usize * 3 + t * 5) % 160) as u16;
            let data: Vec<u8> = if deep {
                (0..samples)
                    .flat_map(|i| (at(i) << 2).to_le_bytes())
                    .collect()
            } else {
                (0..samples).map(|i| at(i) as u8).collect()
            };
            let frame = VideoFrame::new(
                data.into(),
                width,
                height,
                pixel_format,
                ColorSpace::Bt709,
                t as u64,
            );
            enc.send_frame(&frame).expect("send_frame");
            while let Some(p) = enc.receive_packet().expect("packet") {
                out.push(p);
            }
        }
        enc.flush().expect("flush");
        while let Some(p) = enc.receive_packet().expect("packet") {
            out.push(p);
        }
        assert_eq!(out.len(), frames, "{codec:?} {by:?}: packets");
        Some(out)
    }

    /// The level in a chunk's header, for the log.
    fn level(codec: VideoCodec, chunk: &[EncodedPacket]) -> u8 {
        let first = &chunk[0].data;
        match codec {
            VideoCodec::Av1 => parse_av1_sequence_header(first).unwrap().seq_level_idx_0,
            VideoCodec::H264 => parse_h264_sps(first).unwrap().level_idc,
            _ => parse_hevc_sps(first).unwrap().level_idc,
        }
    }

    /// Whether a rung that `first` opens takes `second`, and what differs if not.
    fn shares(
        codec: VideoCodec,
        first: &[EncodedPacket],
        second: &[EncodedPacket],
    ) -> Option<String> {
        let rung = RwLock::new(None);
        let check = |c: &[EncodedPacket]| {
            check_rung_invariant(0, None, &rung, &c[0].data, codec, true).expect("a header")
        };
        check(first);
        match check(second) {
            InvariantCheck::Mismatched { diff } => Some(diff),
            _ => None,
        }
    }

    /// The luma of every picture of `packets`, a mean for each.
    fn pictures(mut decoder: Box<dyn Decoder>, packets: &[&EncodedPacket]) -> Vec<f64> {
        let mut out = Vec::new();
        let mut take = |d: &mut dyn Decoder| {
            while let Some(f) = d.decode_next().expect("decode") {
                let n = (f.width * f.height) as usize;
                let sum: u64 = if f.format == PixelFormat::Yuv420p10le {
                    let samples = f.data[..2 * n].as_chunks().0.iter();
                    samples.map(|b| u64::from(u16::from_le_bytes(*b))).sum()
                } else {
                    f.data[..n].iter().map(|&b| u64::from(b)).sum()
                };
                out.push(sum as f64 / n as f64);
            }
        };
        for p in packets {
            decoder.push_sample(&p.data).expect("push");
            take(decoder.as_mut());
        }
        decoder.finish().expect("finish");
        take(decoder.as_mut());
        out
    }

    /// `first` and then `second` as one stream: every picture comes back, on the
    /// CPU and, with `card`, the same from the card.
    fn joined(
        codec: VideoCodec,
        (width, height): (u32, u32),
        pixel_format: PixelFormat,
        first: &[EncodedPacket],
        second: &[EncodedPacket],
        card: bool,
    ) {
        let name = format!("{codec:?} {pixel_format:?}");
        let key = match codec {
            VideoCodec::Av1 => "av1",
            VideoCodec::H264 => "h264",
            _ => "h265",
        };
        let info = StreamInfo {
            codec: key.into(),
            width,
            height,
            frame_rate: 30.0,
            duration: 0.0,
            pixel_format,
            color_space: ColorSpace::Bt709,
            total_frames: 0,
            bitrate: 0,
            color_metadata: codec::frame::ColorMetadata::default(),
        };
        let stream: Vec<_> = first.iter().chain(second).collect();
        let cpu: Box<dyn Decoder> = match codec {
            VideoCodec::Av1 => Box::new(Av1Decoder::new(info.clone()).unwrap()),
            _ => Box::new(H26xDecoder::new(info.clone()).unwrap()),
        };
        let cpu = pictures(cpu, &stream);
        assert_eq!(cpu.len(), 2 * CHUNK, "{name}: pictures");
        for (i, mean) in cpu.iter().enumerate() {
            let other = cpu[i % CHUNK];
            assert!((mean - other).abs() < 4.0, "{name} {i}: {mean}, {other}");
        }
        if card {
            let on_card = pictures(create_decoder(key, info).unwrap(), &stream);
            assert_eq!(on_card.len(), 2 * CHUNK, "{name}: pictures from the card");
            for (i, (a, b)) in cpu.iter().zip(&on_card).enumerate() {
                assert!(
                    (a - b).abs() < 0.01,
                    "{name}, picture {i} from the CPU and the card: {a} and {b}\n{cpu:.3?}\n{on_card:.3?}"
                );
            }
        }
    }

    /// An Intel card shares a rung with a card that encodes on its general cores:
    /// a rung takes the chunks of both, whichever is first, and the stream they
    /// make decodes. The kernels write the same stream wherever they run, so the
    /// CPU stands for any such card.
    #[test]
    fn a_card_and_our_own_encoder_share_a_rung() {
        let mut refused = Vec::new();
        for (codec, key) in [
            (VideoCodec::Av1, "av1"),
            (VideoCodec::H264, "h264"),
            (VideoCodec::H265, "h265"),
        ] {
            if !wanted(key) {
                continue;
            }
            for shape in [
                (1920, 1080, 30),
                (1920, 1080, 60),
                (1280, 720, 30),
                (1280, 720, 60),
                (720, 1280, 30),
                (1024, 576, 30),
                (960, 540, 30),
                (854, 480, 30),
                (854, 480, 60),
                (640, 360, 30),
                (426, 240, 30),
                (2560, 1440, 30),
                (3840, 2160, 30),
                (3840, 2160, 60),
                (2560, 1440, 60),
                (1920, 1080, 24),
                (1080, 1920, 30),
                (1600, 900, 30),
                (1280, 544, 30),
                (480, 270, 30),
                (320, 180, 30),
            ] {
                for format in [PixelFormat::Yuv420p, PixelFormat::Yuv420p10le] {
                    if codec == VideoCodec::H264 && format != PixelFormat::Yuv420p {
                        continue; // Not a format the card encodes.
                    }
                    let whole = shape == (1280, 720, 30);
                    let frames = if whole { CHUNK } else { 2 };
                    let Some(card) = chunk(codec, By::Qsv, shape, format, frames) else {
                        skip("no Intel encoder");
                        return;
                    };
                    let own =
                        chunk(codec, By::Cores, shape, format, frames).expect("our own encoder");
                    let name = format!("{codec:?} {shape:?} {format:?}");
                    eprintln!(
                        "{name}: level {} on the card, {} ours",
                        level(codec, &card),
                        level(codec, &own)
                    );
                    for (first, second, order) in
                        [(&card, &own, "card first"), (&own, &card, "ours first")]
                    {
                        if let Some(diff) = shares(codec, first, second) {
                            refused.push(format!("{name}, {order}: {diff}"));
                        }
                    }
                    if !whole {
                        continue;
                    }
                    joined(codec, (1280, 720), format, &card, &own, true);
                    joined(codec, (1280, 720), format, &own, &card, true);
                    eprintln!("{name}: joined in both orders, decodes on the CPU and the card");
                }
            }
        }
        assert!(refused.is_empty(), "refused:\n{}", refused.join("\n"));
    }

    /// The same of two chunks of our own, which needs no card: the join and the
    /// decoding, as the test above has them.
    #[test]
    fn two_chunks_of_our_own_make_one_stream() {
        for codec in [VideoCodec::Av1, VideoCodec::H264, VideoCodec::H265] {
            let one = chunk(
                codec,
                By::Cores,
                (640, 360, 30),
                PixelFormat::Yuv420p,
                CHUNK,
            )
            .unwrap();
            assert_eq!(shares(codec, &one, &one), None);
            joined(codec, (640, 360), PixelFormat::Yuv420p, &one, &one, false);
        }
    }
}

/// `rivet-codec`'s tests of the decoders and encoders on a card's general
/// cores, here on an Intel card through OpenCL: every picture and every packet
/// is compared with what the software makes. They are in this program because
/// it is the one the Intel GPU CI job runs for AV1, H.264 and H.265, and there
/// a card without OpenCL is a failure.
#[cfg(feature = "qsv")]
#[allow(clippy::duplicate_mod)] // `card`, which all three have
#[path = "../../codec/tests/card_decode.rs"]
mod general_cores_decode;
#[cfg(feature = "qsv")]
#[allow(clippy::duplicate_mod)] // `card`, which all three have
#[path = "../../codec/tests/card_encode.rs"]
mod general_cores_encode;
#[cfg(feature = "qsv")]
#[allow(clippy::duplicate_mod)] // `card`, which all three have
#[path = "../../codec/tests/card_many.rs"]
mod general_cores_many;
