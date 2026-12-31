//! `RIVET_VULKAN_VIDEO_DECODE=1`: a card's own decoder through Vulkan, as
//! `create_decoder` picks it, against the software one.
//!
//! What the card takes comes out the same, and what it refuses (4:4:4 here) is
//! decoded all the same by the tiers behind it. Without a card that has such a
//! decoder this says so and passes; `RIVET_REQUIRE_CARD=1` makes that a failure.
//! For AMD's cards before the RX 6000 Mesa wants `RADV_PERFTEST=video_decode`.
#![cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]

use codec::decode::{Decoder, create_decoder, decode_capabilities, h26x_sw::H26xDecoder};
use codec::frame::{ColorMetadata, ColorSpace, PixelFormat, StreamInfo, VideoFrame};
use h26x::ChromaFormat;
use h26x::encode::{Config, RateControl, h264::H264Encoder, h265::H265Encoder};

const SIZE: (u32, u32) = (322, 178);
const FRAMES: usize = 14;

fn info(codec: &str) -> StreamInfo {
    StreamInfo {
        codec: codec.into(),
        width: SIZE.0,
        height: SIZE.1,
        frame_rate: 30.0,
        duration: 0.0,
        pixel_format: PixelFormat::Yuv420p,
        color_space: ColorSpace::Bt709,
        total_frames: 0,
        bitrate: 0,
        color_metadata: ColorMetadata::default(),
    }
}

fn stream(codec: &str, chroma: ChromaFormat, depth: u32) -> Vec<Vec<u8>> {
    let config = Config {
        width: SIZE.0,
        height: SIZE.1,
        bit_depth: depth,
        chroma,
        gop: 8,
        bframes: 2,
        rate: RateControl::ConstantQp(28),
        ..Config::default()
    };
    let (sw, sh) = chroma.subsampling();
    let samples = SIZE.0 * SIZE.1 + 2 * SIZE.0.div_ceil(sw) * SIZE.1.div_ceil(sh);
    let frame = |t: u32| -> Vec<u8> {
        let value = |i: u32| ((i % SIZE.0 + 3 * t) ^ (i / SIZE.0 * 7)) & 127;
        if depth == 8 {
            (0..samples).map(|i| value(i) as u8).collect()
        } else {
            let wide = |i| (value(i) as u16 * 5).to_le_bytes();
            (0..samples).flat_map(wide).collect()
        }
    };
    let mut out = Vec::new();
    macro_rules! encode {
        ($encoder:ty) => {{
            let mut e = <$encoder>::new(config).expect("encoder");
            for t in 0..FRAMES as u32 {
                out.extend(e.push(&frame(t)).expect("encode"));
            }
            out.extend(e.flush().expect("flush"));
        }};
    }
    if codec == "h264" {
        encode!(H264Encoder);
    } else {
        encode!(H265Encoder);
    }
    out.into_iter().map(|a| a.data).collect()
}

fn decoded(mut d: Box<dyn Decoder>, samples: &[Vec<u8>]) -> Vec<VideoFrame> {
    let mut out = Vec::new();
    for s in samples {
        d.push_sample(s).expect("push");
        while let Some(f) = d.decode_next().expect("decode") {
            out.push(f);
        }
    }
    d.finish().expect("finish");
    while let Some(f) = d.decode_next().expect("decode") {
        out.push(f);
    }
    out
}

#[test]
fn a_cards_own_decoder_is_used_and_what_it_refuses_is_still_decoded() {
    // SAFETY: the only test of this process.
    unsafe {
        std::env::set_var("RIVET_VULKAN_VIDEO_DECODE", "1");
        std::env::set_var("DISABLE_NVDEC", "1");
    }
    let has = |codec: &str| {
        let all = decode_capabilities();
        let of = all
            .iter()
            .find(|c| c.codec == codec)
            .expect("a known codec");
        of.backends.contains(&"vulkan-video")
    };
    let required = std::env::var("RIVET_REQUIRE_CARD").is_ok_and(|v| v == "1");
    let streams = [
        ("h264", ChromaFormat::Yuv420, 8),
        ("hevc", ChromaFormat::Yuv420, 8),
        ("hevc", ChromaFormat::Yuv420, 10),
        ("h264", ChromaFormat::Yuv444, 8),
    ];
    for (codec, chroma, depth) in streams {
        if !has(codec) {
            assert!(!required, "no card decodes {codec} through Vulkan");
            eprintln!("SKIPPED: no card decodes {codec} through Vulkan");
        }
        let samples = stream(codec, chroma, depth);
        let ours = decoded(
            create_decoder(codec, info(codec)).expect("decoder"),
            &samples,
        );
        let software = Box::new(H26xDecoder::new(info(codec)).expect("software"));
        let theirs = decoded(software, &samples);
        assert_eq!(ours.len(), FRAMES, "{codec} {chroma:?} {depth}-bit");
        for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
            let what = |f: &VideoFrame| (f.width, f.height, f.format, f.pts);
            assert_eq!(
                what(a),
                what(b),
                "{codec} {chroma:?} {depth}-bit, frame {i}"
            );
            assert!(
                a.data == b.data,
                "{codec} {chroma:?} {depth}-bit, frame {i}"
            );
        }
        eprintln!("{codec} {chroma:?} {depth}-bit: {FRAMES} frames, the same");
    }
}
