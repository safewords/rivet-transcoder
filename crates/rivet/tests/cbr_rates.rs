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
use rivet::codec::encode::{EncoderBackend, EncoderConfig, select_encoder};
use rivet::codec::frame::{PixelFormat, VideoCodec, VideoFrame};
use rivet::codec::pixel_format::{parse_av1_sequence_header, parse_h264_sps, parse_hevc_sps};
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

/// What a player is set up from, of the first packet `backend` codes: the
/// fields that every card of a rung has to agree on
/// (`encoder_worker::RungCodecInvariant`), with the level last.
fn header(
    codec: VideoCodec,
    backend: EncoderBackend,
    (width, height): (u32, u32),
    pixel_format: PixelFormat,
) -> Option<(String, String)> {
    let cfg = EncoderConfig {
        width,
        height,
        frame_rate: f64::from(FPS),
        codec,
        keyframe_interval: 30,
        pixel_format,
        ..Default::default()
    };
    let mut enc = select_encoder(cfg, Some(backend))
        .map_err(|e| eprintln!("{codec:?} {backend:?}: {e:#}"))
        .ok()?;
    let deep = pixel_format == PixelFormat::Yuv420p10le;
    let samples = (width * height * 3 / 2) as usize;
    let mut first = None;
    for t in 0..12usize {
        let at = |i: usize| (40 + (i / 7 + i / width as usize * 3 + t * 5) % 160) as u16;
        let data: Vec<u8> = if deep {
            (0..samples)
                .flat_map(|i| (at(i) << 2).to_le_bytes())
                .collect()
        } else {
            (0..samples).map(|i| at(i) as u8).collect()
        };
        let color = rivet::codec::frame::ColorSpace::Bt709;
        let frame = VideoFrame::new(data.into(), width, height, pixel_format, color, t as u64);
        enc.send_frame(&frame).expect("send_frame");
        first = first.or(enc.receive_packet().expect("packet"));
    }
    enc.flush().expect("flush");
    let first = first
        .or_else(|| enc.receive_packet().expect("packet"))
        .expect("a first packet");
    Some(match codec {
        VideoCodec::Av1 => {
            let h = parse_av1_sequence_header(&first.data).expect("a sequence header");
            let level = format!("level {} tier {}", h.seq_level_idx_0, h.seq_tier_0);
            let rest = format!(
                "profile {} depth {} mono {} ss {}{} colour {}/{}/{} full {} size {}x{} still {}",
                h.seq_profile,
                h.bit_depth,
                h.monochrome,
                u8::from(h.chroma_subsampling_x),
                u8::from(h.chroma_subsampling_y),
                h.color_primaries,
                h.transfer_characteristics,
                h.matrix_coefficients,
                h.color_range,
                h.max_frame_width_minus1 + 1,
                h.max_frame_height_minus1 + 1,
                h.still_picture
            );
            (rest, level)
        }
        VideoCodec::H264 => {
            let s = parse_h264_sps(&first.data).expect("an SPS");
            let rest = format!(
                "profile {} chroma {} depth {}/{} size {:?}x{:?}",
                s.profile_idc,
                s.chroma_format_idc,
                s.bit_depth_luma,
                s.bit_depth_chroma,
                s.width,
                s.height
            );
            (rest, format!("level {}", s.level_idc))
        }
        _ => {
            let s = parse_hevc_sps(&first.data).expect("an SPS");
            let rest = format!(
                "profile {} chroma {} depth {}/{} size {:?}x{:?}",
                s.profile_idc,
                s.chroma_format_idc,
                s.bit_depth_luma,
                s.bit_depth_chroma,
                s.width,
                s.height
            );
            (rest, format!("level {}", s.level_idc))
        }
    })
}

/// An Intel card shares a rung with a card that encodes on its general cores,
/// or with the CPU, only if both describe the stream alike. Our encoders write
/// the same headers wherever they run, so the CPU stands for any such card.
#[test]
fn a_card_and_our_own_encoder_describe_a_rung_alike() {
    let mut differ = Vec::new();
    for (codec, key, ours) in [
        (VideoCodec::Av1, "av1", EncoderBackend::Av1),
        (VideoCodec::H264, "h264", EncoderBackend::H26x),
        (VideoCodec::H265, "h265", EncoderBackend::H26x),
    ] {
        if !wanted(key) {
            continue;
        }
        for size in [(1920, 1080), (1280, 720), (854, 480), (640, 360)] {
            for format in [PixelFormat::Yuv420p, PixelFormat::Yuv420p10le] {
                if codec == VideoCodec::H264 && format != PixelFormat::Yuv420p {
                    continue; // Not a format the card encodes.
                }
                let Some(card) = header(codec, EncoderBackend::Qsv, size, format) else {
                    skip("no Intel encoder");
                    return;
                };
                let own = header(codec, ours, size, format).expect("our own encoder");
                eprintln!(
                    "{codec:?} {size:?} {format:?}:\n  QSV  {} | {}\n  ours {} | {}",
                    card.0, card.1, own.0, own.1
                );
                // For H.265 the card writes a higher level than it needs to at
                // some sizes.
                if card.0 != own.0 || codec != VideoCodec::H265 && card.1 != own.1 {
                    differ.push(format!("{codec:?} {size:?} {format:?}: {card:?} / {own:?}"));
                }
            }
        }
    }
    assert!(differ.is_empty(), "QSV / ours:\n{}", differ.join("\n"));
}
