//! The encoders on a card's general cores, checked by the software decoders.
//!
//! Every clip is encoded with the sample work on the codec crates'
//! `HostDevice` (the kernels run on the CPU, in this process, on any machine)
//! and on NVIDIA card 0. The two must give the same packets, byte for byte,
//! and the software decoder must read them back as something close to the
//! source. (That it reads exactly what the encoder reconstructed is tested in
//! the codec crates.) Without a card the second is skipped and says so;
//! `RIVET_REQUIRE_CUDA=1` makes that a failure.
//!
//! On a card, `cargo test --release -p rivet-codec --features nvidia --test
//! cuda_encode -- --nocapture` also prints how fast each path was, beside the
//! software encoder.
#![cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]

mod card;

use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use codec::decode::{Decoder, av1_sw::Av1Decoder, h26x_sw::H26xDecoder};
use codec::encode::{
    EncodedPacket, Encoder, EncoderConfig, av1_sw::Av1Encoder, h26x_sw::H26xEncoder,
};
use codec::frame::{ColorMetadata, ColorSpace, PixelFormat, StreamInfo, VideoCodec, VideoFrame};

/// Sample `(x, y)` of plane `p` of frame `t`: texture that moves, over a
/// gradient, with a block that moves the other way.
fn sample(t: usize, p: usize, x: usize, y: usize, max: u32) -> u32 {
    let (u, v) = (x + 3 * t, y + t);
    let texture = ((u * 7) ^ (v * 13)) & 15;
    let moving = (x + 400 - 5 * t) % 160 < 40 && y % 90 < 40;
    let base = (u / 3 + v / 2 + 40 * p) % 180 + if moving { 40 } else { 0 };
    (base + texture) as u32 * max / 255
}

fn clip(n: usize, w: usize, h: usize, format: PixelFormat) -> Vec<VideoFrame> {
    let deep = format == PixelFormat::Yuv420p10le;
    let max = if deep { 1023 } else { 255 };
    (0..n)
        .map(|t| {
            let mut out = Vec::new();
            for (p, (w, h)) in [
                (w, h),
                (w.div_ceil(2), h.div_ceil(2)),
                (w.div_ceil(2), h.div_ceil(2)),
            ]
            .into_iter()
            .enumerate()
            {
                for y in 0..h {
                    for x in 0..w {
                        let v = sample(t, p, x, y, max);
                        if deep {
                            out.extend_from_slice(&(v as u16).to_le_bytes());
                        } else {
                            out.push(v as u8);
                        }
                    }
                }
            }
            VideoFrame::new(
                Bytes::from(out),
                w as u32,
                h as u32,
                format,
                ColorSpace::Bt709,
                t as u64,
            )
        })
        .collect()
}

fn encode(e: &mut dyn Encoder, frames: &[VideoFrame]) -> anyhow::Result<Vec<EncodedPacket>> {
    let mut out = Vec::new();
    for f in frames {
        e.send_frame(f)?;
        while let Some(p) = e.receive_packet()? {
            out.push(p);
        }
    }
    e.flush()?;
    while let Some(p) = e.receive_packet()? {
        out.push(p);
    }
    Ok(out)
}

fn decode(codec: VideoCodec, format: PixelFormat, packets: &[EncodedPacket]) -> Vec<Bytes> {
    let info = StreamInfo {
        codec: match codec {
            VideoCodec::H264 => "h264",
            VideoCodec::H265 => "hevc",
            _ => "av1",
        }
        .into(),
        width: 0,
        height: 0,
        frame_rate: 30.0,
        duration: 0.0,
        pixel_format: format,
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
            out.push(f.data);
        }
    }
    d.finish().unwrap();
    while let Some(f) = d.decode_next().unwrap() {
        out.push(f.data);
    }
    out
}

/// PSNR over whole frames, dB.
fn psnr(format: PixelFormat, a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (sse, n, peak) = if format == PixelFormat::Yuv420p10le {
        let (a, b) = (a.as_chunks::<2>().0, b.as_chunks::<2>().0);
        let d = |(a, b): (&[u8; 2], &[u8; 2])| {
            (f64::from(u16::from_le_bytes(*a)) - f64::from(u16::from_le_bytes(*b))).powi(2)
        };
        (a.iter().zip(b).map(d).sum::<f64>(), a.len(), 1023.0f64)
    } else {
        let d = |(a, b): (&u8, &u8)| (f64::from(*a) - f64::from(*b)).powi(2);
        (a.iter().zip(b).map(d).sum::<f64>(), a.len(), 255.0f64)
    };
    10.0 * (peak * peak * n as f64 / sse.max(1e-9)).log10()
}

fn on_host(config: EncoderConfig) -> anyhow::Result<Box<dyn Encoder>> {
    Ok(match config.codec {
        VideoCodec::Av1 => Box::new(Av1Encoder::on_device(
            config,
            Arc::new(|| Ok(Box::new(av1::gpu::device::HostDevice::new(4)) as _)),
        )?),
        _ => Box::new(H26xEncoder::on_device(
            config,
            Arc::new(|| Ok(Box::new(h26x::gpu::device::HostDevice::new(4)) as _)),
        )?),
    })
}

fn check(codec: VideoCodec) {
    let required = card::required();
    for (format, w, h) in [
        (PixelFormat::Yuv420p, 322, 182),
        (PixelFormat::Yuv420p10le, 176, 144),
    ] {
        let name = format!("{codec:?} {format:?} {w}x{h}");
        let frames = clip(14, w, h, format);
        let config = EncoderConfig {
            width: w as u32,
            height: h as u32,
            keyframe_interval: 9,
            pixel_format: format,
            codec,
            threads: 3,
            ..Default::default()
        };
        let mut host = on_host(config.clone()).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let start = Instant::now();
        let want = encode(host.as_mut(), &frames).unwrap();
        let host_time = start.elapsed();
        assert_eq!(want.len(), frames.len(), "{name}: a packet for each frame");
        assert!(want[0].is_keyframe, "{name}");
        let mut pts: Vec<_> = want.iter().map(|p| p.pts).collect();
        pts.sort_unstable();
        assert_eq!(pts, (0..frames.len() as u64).collect::<Vec<_>>(), "{name}");
        let shown = decode(codec, format, &want);
        assert_eq!(shown.len(), frames.len(), "{name}");
        for (i, (f, s)) in frames.iter().zip(&shown).enumerate() {
            let db = psnr(format, &f.data, s);
            assert!(db > 28.0, "{name} frame {i}: {db:.1} dB");
        }
        // A reset encoder starts the same stream again.
        host.reset().unwrap();
        let again = encode(host.as_mut(), &frames[..3]).unwrap();
        assert!(again[0].is_keyframe, "{name}");
        assert_eq!(decode(codec, format, &again).len(), 3, "{name}");

        let on_card = match card::encoder(config.clone(), 0) {
            Ok(mut e) => {
                let start = Instant::now();
                let got = encode(e.as_mut(), &frames).unwrap_or_else(|e| panic!("{name}: {e:#}"));
                Some((got, start.elapsed()))
            }
            Err(e) if required => panic!("{name}: no encoder on the card: {e:#}"),
            Err(e) => {
                println!("{name}: no card, so nothing was run on one: {e:#}");
                None
            }
        };
        if let Some((got, time)) = on_card {
            assert_eq!(got.len(), want.len(), "{name}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(g.data == w.data, "{name}: packet {i} is not the host's");
            }
            println!("{name}: the card took {time:?}, its kernels on the CPU {host_time:?}");
        }
    }
}

/// Sharing rungs with a card's silicon: no B pictures unless the rung names
/// some, so packets come in the order they are shown. Only then.
#[test]
fn beside_silicon_pictures_are_coded_in_order() {
    let frames = clip(9, 176, 144, PixelFormat::Yuv420p);
    for codec in [VideoCodec::H264, VideoCodec::H265] {
        for (beside, bframes, in_order) in [
            (false, None, false),
            (true, None, true),
            (true, Some(2), false),
            (false, Some(0), true),
        ] {
            let mut config = EncoderConfig {
                width: 176,
                height: 144,
                codec,
                ..Default::default()
            };
            config.overrides.beside_silicon = beside;
            config.overrides.bframes = bframes;
            let packets = encode(on_host(config).unwrap().as_mut(), &frames).unwrap();
            assert_eq!(
                packets.is_sorted_by_key(|p| p.pts),
                in_order,
                "{codec:?} {beside} {bframes:?}"
            );
        }
    }
}

/// On a card: how fast 1080p is, beside the software encoder.
#[test]
fn speed_on_a_card() {
    for codec in [VideoCodec::H264, VideoCodec::H265, VideoCodec::Av1] {
        if !card::wanted(codec.label()) {
            continue;
        }
        let config = EncoderConfig {
            codec,
            ..Default::default()
        };
        let Ok(mut card) = card::encoder(config.clone(), 0) else {
            return;
        };
        let frames = clip(24, 1920, 1080, PixelFormat::Yuv420p);
        let start = Instant::now();
        let bytes = |p: &[EncodedPacket]| p.iter().map(|p| p.data.len()).sum::<usize>();
        let got = encode(card.as_mut(), &frames).unwrap();
        let card_time = start.elapsed();
        let mut software: Box<dyn Encoder> = match codec {
            VideoCodec::Av1 => Box::new(Av1Encoder::new(config).unwrap()),
            _ => Box::new(H26xEncoder::new(config).unwrap()),
        };
        let start = Instant::now();
        let sw = encode(software.as_mut(), &frames).unwrap();
        println!(
            "{codec:?} 1080p, 24 frames: card {card_time:?} ({} bytes), software {:?} ({} bytes)",
            bytes(&got),
            start.elapsed(),
            bytes(&sw)
        );
    }
}

#[test]
fn h264() {
    if !card::wanted("h264") {
        return;
    }
    check(VideoCodec::H264);
}

#[test]
fn h265() {
    if !card::wanted("h265") {
        return;
    }
    check(VideoCodec::H265);
}

#[test]
fn av1() {
    if !card::wanted("av1") {
        return;
    }
    check(VideoCodec::Av1);
}
