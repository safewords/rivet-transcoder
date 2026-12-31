//! AMD's encoders through AMF, checked by the software decoder: every frame
//! comes back, in order, close to its source. An encoder that drops the end of
//! a picture or shears it gives a valid stream all the same.
//!
//! On a machine without an AMD card, or whose runtime has no encoder for it,
//! the test prints `SKIPPED` and passes; `RIVET_REQUIRE_AMF=1` makes that a
//! failure (for H.264, which every card that AMF encodes on has).
//!
//! `cargo test --release -p rivet-codec --features amd --test
//! amf_encode_pixels -- --nocapture` also prints the quality and the speed.
#![cfg(feature = "amd")]

use std::time::Instant;

use bytes::Bytes;
use codec::decode::{Decoder, av1_sw::Av1Decoder, h26x_sw::H26xDecoder};
use codec::encode::amf::AmfEncoder;
use codec::encode::tuning::{EncodeOverrides, RateMode};
use codec::encode::{EncodedPacket, Encoder, EncoderConfig};
use codec::frame::{ColorMetadata, ColorSpace, PixelFormat, StreamInfo, VideoCodec, VideoFrame};

const FRAMES: usize = 40;

/// Texture that moves, over a gradient, with a block that moves the other way.
fn frame(t: usize, w: usize, h: usize) -> VideoFrame {
    let mut data = Vec::with_capacity(w * h * 3 / 2);
    for (p, w, h) in [(0, w, h), (1, w / 2, h / 2), (2, w / 2, h / 2)] {
        for y in 0..h {
            for x in 0..w {
                let (u, v) = (x + 3 * t, y + t);
                let texture = ((u * 7) ^ (v * 13)) & 7;
                let block = (x + 400 - 5 * t) % 160 < 40 && y % 90 < 40;
                let base = (u / 3 + v / 2 + 40 * p) % 180 + if block { 40 } else { 0 };
                data.push((base + texture + 16) as u8);
            }
        }
    }
    let (w, h) = (w as u32, h as u32);
    let format = PixelFormat::Yuv420p;
    VideoFrame::new(data.into(), w, h, format, ColorSpace::Bt709, t as u64)
}

fn encode(e: &mut dyn Encoder, frames: &[VideoFrame]) -> Vec<EncodedPacket> {
    let mut out = Vec::new();
    for f in frames {
        e.send_frame(f).expect("send_frame");
        while let Some(p) = e.receive_packet().expect("receive_packet") {
            out.push(p);
        }
    }
    e.flush().expect("flush");
    while let Some(p) = e.receive_packet().expect("receive_packet") {
        out.push(p);
    }
    out
}

fn decode(codec: VideoCodec, w: usize, h: usize, packets: &[EncodedPacket]) -> Vec<VideoFrame> {
    let info = StreamInfo {
        codec: codec.label().to_ascii_lowercase(),
        width: w as u32,
        height: h as u32,
        frame_rate: 30.0,
        duration: 0.0,
        pixel_format: PixelFormat::Yuv420p,
        color_space: ColorSpace::Bt709,
        total_frames: 0,
        bitrate: 0,
        color_metadata: ColorMetadata::default(),
    };
    let mut d: Box<dyn Decoder> = match codec {
        VideoCodec::Av1 => Box::new(Av1Decoder::new(info).unwrap()),
        _ => Box::new(H26xDecoder::new(info).unwrap()),
    };
    let mut out = Vec::new();
    for p in packets {
        d.push_sample(&p.data).expect("a packet the decoder reads");
        while let Some(f) = d.decode_next().unwrap() {
            out.push(f);
        }
    }
    d.finish().unwrap();
    while let Some(f) = d.decode_next().unwrap() {
        out.push(f);
    }
    out
}

fn psnr(a: &Bytes, b: &Bytes) -> f64 {
    assert_eq!(a.len(), b.len());
    let d = |(a, b): (&u8, &u8)| (f64::from(*a) - f64::from(*b)).powi(2);
    let sse: f64 = a.iter().zip(b.iter()).map(d).sum();
    10.0 * (255.0 * 255.0 * a.len() as f64 / sse.max(1e-9)).log10()
}

fn check(codec: VideoCodec) {
    let _hw = codec::amf_hwtest::hw_lock();
    let required =
        codec == VideoCodec::H264 && std::env::var("RIVET_REQUIRE_AMF").is_ok_and(|v| v == "1");
    let constant = EncodeOverrides {
        rate_mode: Some(RateMode::Constant),
        bitrate: Some(8_000_000),
        ..Default::default()
    };
    // 1080 and 180 rows are not whole macroblocks.
    for (w, h, overrides) in [
        (320, 180, EncodeOverrides::default()),
        (1280, 720, EncodeOverrides::default()),
        (1280, 720, constant),
        (1920, 1080, EncodeOverrides::default()),
    ] {
        let rate = overrides.rate_mode;
        let name = format!("{} {w}x{h} {rate:?}", codec.label());
        let config = EncoderConfig {
            width: w as u32,
            height: h as u32,
            frame_rate: 30.0,
            keyframe_interval: 15,
            codec,
            overrides,
            ..Default::default()
        };
        let mut e = match AmfEncoder::new(config, 0) {
            Ok(e) => e,
            Err(e) if required => panic!("{name}: {e:#}"),
            Err(e) => {
                eprintln!("SKIPPED ({name}): no such encoder through AMF here: {e:#}");
                continue;
            }
        };
        let frames: Vec<_> = (0..FRAMES).map(|t| frame(t, w, h)).collect();
        let start = Instant::now();
        let packets = encode(&mut e, &frames);
        let time = start.elapsed().as_secs_f64();
        let pts: Vec<_> = packets.iter().map(|p| p.pts).collect();
        assert_eq!(pts, (0..FRAMES as u64).collect::<Vec<_>>(), "{name}");
        for p in &packets {
            assert_eq!(p.is_keyframe, p.pts % 15 == 0, "{name}: packet {}", p.pts);
        }
        let shown = decode(codec, w, h, &packets);
        assert_eq!(shown.len(), FRAMES, "{name}");
        let mut worst = f64::MAX;
        for (i, (f, s)) in frames.iter().zip(&shown).enumerate() {
            assert_eq!((s.width, s.height), (w as u32, h as u32), "{name}");
            let db = psnr(&f.data, &s.data);
            assert!(db > 28.0, "{name}: frame {i} is at {db:.1} dB");
            worst = worst.min(db);
        }
        let bytes: usize = packets.iter().map(|p| p.data.len()).sum();
        eprintln!(
            "{name}: {FRAMES} frames, the worst at {worst:.1} dB, {:.2} Mbit/s, {:.0} fps",
            bytes as f64 * 8.0 * 30.0 / FRAMES as f64 / 1e6,
            FRAMES as f64 / time
        );
    }
}

/// As a server's jobs are: encoders of one process, all on the card together.
#[test]
fn several_at_once() {
    let _hw = codec::amf_hwtest::hw_lock();
    let config = |w, h| EncoderConfig {
        width: w,
        height: h,
        frame_rate: 30.0,
        keyframe_interval: 15,
        codec: VideoCodec::H264,
        ..Default::default()
    };
    if let Err(e) = AmfEncoder::new(config(320, 180), 0) {
        eprintln!("SKIPPED (several at once): no H.264 encoder through AMF here: {e:#}");
        return;
    }
    std::thread::scope(|s| {
        for i in 0..6 {
            s.spawn(move || {
                let (w, h) = [(320, 180), (640, 360), (1280, 720)][i % 3];
                let frames: Vec<_> = (0..FRAMES).map(|t| frame(t + i, w, h)).collect();
                let mut e = AmfEncoder::new(config(w as u32, h as u32), 0)
                    .unwrap_or_else(|e| panic!("encoder {i}: {e:#}"));
                let packets = encode(&mut e, &frames);
                let shown = decode(VideoCodec::H264, w, h, &packets);
                assert_eq!(shown.len(), FRAMES, "encoder {i}");
                for (t, (f, s)) in frames.iter().zip(&shown).enumerate() {
                    let db = psnr(&f.data, &s.data);
                    assert!(db > 28.0, "encoder {i}, frame {t}: {db:.1} dB");
                }
            });
        }
    });
}

#[test]
fn h264() {
    check(VideoCodec::H264);
}

#[test]
fn h265() {
    check(VideoCodec::H265);
}

#[test]
fn av1() {
    check(VideoCodec::Av1);
}
