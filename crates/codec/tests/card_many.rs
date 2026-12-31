//! Many random streams and settings through the tiers on a card's general cores.
//!
//! Each case is drawn from its number, so a failure names what to run again:
//! `RIVET_TEST_FROM=<case>`, with `RIVET_TEST_CASES` (default 3) of them. A
//! decode case compares the card with the software decoder; an encode case
//! compares the card's packets with those of the same kernels run on the CPU,
//! and reads them back in software. Without a card the kernels run on the CPU
//! alone; `RIVET_REQUIRE_CARD=1` makes that a failure. `RIVET_TEST_CARD`
//! picks the card.
//!
//! `RIVET_TEST_NOISE=dir` adds streams of random bits, which reach what no
//! encoder writes: the files that rivet-h26x's tests leave with `H26X_KEEP`.
#![cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]

mod card;

use std::sync::Arc;

use bytes::Bytes;
use codec::decode::{Decoder, av1_sw::Av1Decoder, h26x_sw::H26xDecoder};
use codec::encode::tuning::{QualityTarget, SpeedTier};
use codec::encode::{Encoder, EncoderConfig, av1_sw::Av1Encoder, h26x_sw::H26xEncoder};
use codec::frame::{ColorMetadata, ColorSpace, PixelFormat, StreamInfo, VideoCodec, VideoFrame};

fn var(name: &str, or: u64) -> u64 {
    std::env::var(name).map_or(or, |v| v.parse().expect(name))
}

fn cases() -> std::ops::Range<u64> {
    let from = var("RIVET_TEST_FROM", 0);
    from..from + var("RIVET_TEST_CASES", 3)
}

struct Random(u64);

impl Random {
    fn new(case: u64) -> Self {
        Self((case + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }

    /// From 0 to `n - 1`.
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }

    fn of<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }

    fn yes(&mut self) -> bool {
        self.below(2) == 1
    }
}

/// `n` packed planar pictures: a gradient, a texture and a block that move
/// their own ways, noise, and now and then a cut.
fn pictures(
    r: &mut Random,
    n: usize,
    (w, h): (usize, usize),
    depth: u32,
    chroma: Option<(usize, usize)>,
) -> Vec<Vec<u8>> {
    let max = (1i64 << depth) - 1;
    let texture = r.of(&[0, 7, 31, 127]);
    let noise = r.of(&[1, 1, 4, 24]);
    let (dx, dy) = (r.below(9) as usize, r.below(5) as usize);
    let cut = if r.below(4) == 0 { n / 2 } else { n };
    let planes = [Some((1, 1)), chroma, chroma];
    (0..n)
        .map(|t| {
            let mut out = Vec::new();
            for (p, sub) in planes.iter().enumerate() {
                let Some((sx, sy)) = *sub else { continue };
                for y in 0..h.div_ceil(sy) {
                    for x in 0..w.div_ceil(sx) {
                        let (x, y) = (x * sx, y * sy);
                        let (u, v) = (x + dx * t, y + dy * t);
                        let block = (x + 4000 - 5 * t) % 160 < 40 && y % 90 < 40;
                        let mut s = ((u / 3 + v / 2 + 40 * p) % 180) as i64;
                        s += ((u * 7) ^ (v * 13)) as i64 & texture;
                        s += i64::from(block) * 40 + r.below(noise) as i64;
                        if t >= cut {
                            s = 255 - s;
                        }
                        let s = (s * max / 255).clamp(0, max) as u16;
                        if depth == 8 {
                            out.push(s as u8);
                        } else {
                            out.extend_from_slice(&s.to_le_bytes());
                        }
                    }
                }
            }
            out
        })
        .collect()
}

fn info(codec: &str) -> StreamInfo {
    StreamInfo {
        codec: codec.into(),
        width: 0,
        height: 0,
        frame_rate: 30.0,
        duration: 0.0,
        pixel_format: PixelFormat::Yuv420p,
        color_space: ColorSpace::Bt709,
        total_frames: 0,
        bitrate: 0,
        color_metadata: ColorMetadata::default(),
    }
}

/// What a decoder makes of `samples`; the pictures, or its error.
fn decoded<T: AsRef<[u8]>>(
    mut d: Box<dyn Decoder>,
    samples: &[T],
) -> anyhow::Result<Vec<(u32, u32, PixelFormat, Bytes)>> {
    let mut out = Vec::new();
    let mut take = |d: &mut dyn Decoder| -> anyhow::Result<()> {
        while let Some(f) = d.decode_next()? {
            out.push((f.width, f.height, f.format, f.data));
        }
        Ok(())
    };
    for s in samples {
        d.push_sample(s.as_ref())?;
        take(d.as_mut())?;
    }
    d.finish()?;
    take(d.as_mut())?;
    Ok(out)
}

fn software(codec: &str) -> Box<dyn Decoder> {
    match codec {
        "av1" => Box::new(Av1Decoder::new(info(codec)).unwrap()),
        _ => Box::new(H26xDecoder::new(info(codec)).unwrap()),
    }
}

/// The decoder on the card, or on the CPU where there is none.
fn device(codec: &str) -> Box<dyn Decoder> {
    let card = var("RIVET_TEST_CARD", 0) as u32;
    match card::decoder(codec, info(codec), 1, card) {
        Ok(d) => d,
        Err(e) if card::required() => panic!("no card: {e:#}"),
        Err(_) if codec == "av1" => {
            let dev = Box::new(av1::gpu::device::HostDevice::new(4));
            Box::new(Av1Decoder::on_device(info(codec), 1, dev).unwrap())
        }
        Err(_) => {
            let dev = Box::new(h26x::gpu::device::HostDevice::new(4));
            Box::new(H26xDecoder::on_device(info(codec), 1, dev).unwrap())
        }
    }
}

fn compare(name: &str, codec: &str, samples: &[Vec<u8>]) {
    let want = decoded(software(codec), samples).unwrap_or_else(|e| panic!("{name}: {e:#}"));
    let got = decoded(device(codec), samples).unwrap_or_else(|e| panic!("{name}, card: {e:#}"));
    assert_eq!(want.len(), got.len(), "{name}: pictures");
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert_eq!((w.0, w.1, w.2), (g.0, g.1, g.2), "{name}: picture {i}");
        let differs = w.3.iter().zip(&g.3[..]).position(|(a, b)| a != b);
        assert_eq!(
            differs, None,
            "{name}: picture {i}, first byte that differs"
        );
    }
    println!("{name}: {} pictures alike", want.len());
}

fn h26x_streams(hevc: bool) {
    use h26x::ChromaFormat::{Yuv420, Yuv422, Yuv444};
    use h26x::encode::{Config, Entropy, RateControl, h264::H264Encoder, h265::H265Encoder};
    for case in cases() {
        let mut r = Random::new(case);
        let size = (
            16 + 2 * r.below(if case % 8 == 7 { 900 } else { 200 }) as usize,
            16 + 2 * r.below(if case % 8 == 7 { 500 } else { 120 }) as usize,
        );
        let chroma = r.of(&[Yuv420, Yuv420, Yuv422, Yuv444]);
        let depth = r.of(&[8, 8, 10, 12]);
        let cfg = Config {
            width: size.0 as u32,
            height: size.1 as u32,
            bit_depth: depth,
            chroma,
            gop: r.of(&[0, 5, 30]),
            bframes: r.below(4) as u32,
            max_refs: 1 + r.below(4) as u32,
            rate: RateControl::ConstantQp(r.of(&[8, 18, 27, 34, 45])),
            entropy: r.of(&[Entropy::Cabac, Entropy::Cabac, Entropy::Cavlc]),
            transform_8x8: r.yes(),
            subparts: r.yes(),
            sao: hevc && r.yes(),
            aq_strength: r.of(&[0.0, 1.0]),
            weighted_pred: r.yes(),
            ..Config::default()
        };
        let sub = chroma.subsampling();
        let sub = Some((sub.0 as usize, sub.1 as usize));
        let pics = pictures(&mut r, 9, size, depth, sub);
        let codec = if hevc { "hevc" } else { "h264" };
        let name = format!(
            "{codec} case {case}: {size:?} {chroma:?} {depth}-bit gop {} b {} refs {} {:?} {:?} 8x8 {} \
             parts {} sao {} aq {} wp {}",
            cfg.gop,
            cfg.bframes,
            cfg.max_refs,
            cfg.rate,
            cfg.entropy,
            cfg.transform_8x8,
            cfg.subparts,
            cfg.sao,
            cfg.aq_strength,
            cfg.weighted_pred
        );
        macro_rules! encode {
            ($enc:ty) => {{
                // What the software encoder refuses is not this test's.
                let made = <$enc>::new(cfg).and_then(|mut e| {
                    let mut out = Vec::new();
                    for p in &pics {
                        out.extend(e.push(p)?);
                    }
                    out.extend(e.flush()?);
                    Ok(out)
                });
                match made {
                    Ok(out) => out.into_iter().map(|a| a.data).collect::<Vec<_>>(),
                    Err(e) => {
                        println!("{name}: not a stream: {e}");
                        continue;
                    }
                }
            }};
        }
        let samples = if hevc {
            encode!(H265Encoder)
        } else {
            encode!(H264Encoder)
        };
        compare(&name, codec, &samples);
    }
}

#[test]
fn h264_streams() {
    if !card::wanted("h264") {
        return;
    }
    h26x_streams(false);
}

#[test]
fn hevc_streams() {
    if !card::wanted("h265") {
        return;
    }
    h26x_streams(true);
}

#[test]
fn streams_of_noise() {
    let Some(dir) = std::env::var_os("RIVET_TEST_NOISE") else {
        return;
    };
    let card = var("RIVET_TEST_CARD", 0) as u32;
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .expect("RIVET_TEST_NOISE")
        .map(|e| e.expect("directory entry").path())
        .collect();
    paths.sort();
    let mut counts = [0; 2];
    for path in &paths {
        let data = std::fs::read(path).expect("stream file");
        let mut rest = &data[..];
        let mut nals = Vec::new();
        while let Some((n, after)) = rest.split_first_chunk::<4>() {
            let (nal, after) = after.split_at(u32::from_le_bytes(*n) as usize);
            nals.push(nal);
            rest = after;
        }
        // Noise ends in errors: both decoders must meet the same ones.
        macro_rules! run {
            ($d:expr) => {{
                let mut d = $d;
                let mut out = Vec::new();
                let mut errors = 0;
                for n in &nals {
                    errors += u32::from(d.push_nal(n).is_err());
                }
                d.flush().expect("flush");
                while let Some(p) = d.next_picture() {
                    out.push((p.width, p.height, p.poc, p.into_packed()));
                }
                (out, errors)
            }};
        }
        let hevc = path.extension().is_some_and(|e| e == "hevc");
        let codec = if hevc { "hevc" } else { "h264" };
        let dev = || Box::new(card::decode_device(card, codec).unwrap());
        let (want, got) = if hevc {
            use h26x::hevc::HevcDecoder;
            (
                run!(HevcDecoder::with_threads(1)),
                run!(HevcDecoder::with_device(1, dev())),
            )
        } else {
            use h26x::h264::H264Decoder;
            (
                run!(H264Decoder::with_threads(1)),
                run!(H264Decoder::with_device(1, dev())),
            )
        };
        let name = path.display();
        assert_eq!(want.1, got.1, "{name}: errors");
        assert_eq!(want.0.len(), got.0.len(), "{name}: pictures");
        for (i, (w, g)) in want.0.iter().zip(&got.0).enumerate() {
            assert!(w == g, "{name}: picture {i}");
        }
        counts[usize::from(hevc)] += 1;
    }
    println!(
        "noise alike: {} H.264 streams, {} H.265",
        counts[0], counts[1]
    );
}

#[test]
fn av1_streams() {
    use ::av1::ChromaFormat::{Mono, Yuv420, Yuv422, Yuv444};

    if !card::wanted("av1") {
        return;
    }
    for case in cases() {
        let mut r = Random::new(case);
        let size = (
            16 + r.below(if case % 8 == 7 { 1000 } else { 320 }) as usize,
            16 + r.below(if case % 8 == 7 { 600 } else { 200 }) as usize,
        );
        let chroma = r.of(&[Yuv420, Yuv420, Yuv422, Yuv444, Mono]);
        let depth = r.of(&[8, 8, 10, 12]);
        let mut cfg = ::av1::Config::new(size.0 as u32, size.1 as u32);
        cfg.bit_depth = depth;
        cfg.chroma = chroma;
        cfg.monochrome = chroma == Mono;
        cfg.quantizer = r.of(&[20, 90, 140, 220]);
        cfg.speed = r.of(&[4, 6, 8]);
        cfg.keyframe_interval = r.of(&[1, 5, 30]);
        cfg.film_grain = r.below(3) == 0;
        cfg.tile_cols_log2 = r.below(2) as u32;
        let name = format!(
            "av1 case {case}: {size:?} {chroma:?} {depth}-bit q {} speed {} key {} grain {} tiles {}",
            cfg.quantizer, cfg.speed, cfg.keyframe_interval, cfg.film_grain, cfg.tile_cols_log2
        );
        let (sx, sy) = chroma.shifts();
        let sub = (chroma != Mono).then_some((1 << sx, 1 << sy));
        let mut enc = ::av1::Encoder::new(cfg);
        let mut encode = || -> Result<Vec<Vec<u8>>, String> {
            let mut out = Vec::new();
            for p in pictures(&mut r, 9, size, depth, sub) {
                let mut f = ::av1::Frame::new(size.0 as u32, size.1 as u32, depth, chroma);
                assert_eq!(f.data.len(), p.len(), "the test's own layout");
                f.data = p;
                out.push(enc.encode(&f).map_err(|e| e.to_string())?);
            }
            while let Some(tu) = enc.flush().map_err(|e| e.to_string())? {
                out.push(tu);
            }
            out.retain(|s| !s.is_empty());
            Ok(out)
        };
        match encode() {
            Ok(samples) => compare(&name, "av1", &samples),
            Err(e) => println!("{name}: not a stream: {e}"),
        }
    }
}

fn encoded(mut e: Box<dyn Encoder>, frames: &[VideoFrame]) -> anyhow::Result<Vec<Bytes>> {
    let mut out = Vec::new();
    for f in frames {
        e.send_frame(f)?;
        while let Some(p) = e.receive_packet()? {
            out.push(p.data);
        }
    }
    e.flush()?;
    while let Some(p) = e.receive_packet()? {
        out.push(p.data);
    }
    Ok(out)
}

fn encodes(codec: VideoCodec) {
    for case in cases() {
        let mut r = Random::new(case);
        // Even sizes from what the smallest rung could be to over 720p.
        let size = (
            32 + 2 * r.below(if case % 8 == 7 { 700 } else { 200 }) as usize,
            32 + 2 * r.below(if case % 8 == 7 { 380 } else { 120 }) as usize,
        );
        let format = r.of(&[PixelFormat::Yuv420p, PixelFormat::Yuv420p10le]);
        let depth = if format == PixelFormat::Yuv420p {
            8
        } else {
            10
        };
        let config = EncoderConfig {
            codec,
            width: size.0 as u32,
            height: size.1 as u32,
            pixel_format: format,
            keyframe_interval: r.of(&[1, 4, 60]),
            quality: r.of(&[u8::MAX, 12, 24, 38, 50]),
            target: r.of(&[
                QualityTarget::High,
                QualityTarget::Standard,
                QualityTarget::Low,
            ]),
            tier: r.of(&[SpeedTier::Draft, SpeedTier::Standard, SpeedTier::Archive]),
            threads: 1 + r.below(4) as usize,
            ..Default::default()
        };
        let name = format!(
            "{codec:?} case {case}: {size:?} {format:?} key {} quality {} {:?} {:?} threads {}",
            config.keyframe_interval, config.quality, config.target, config.tier, config.threads
        );
        let count = 1 + r.below(12) as usize;
        let frames: Vec<_> = pictures(&mut r, count, size, depth, Some((2, 2)))
            .into_iter()
            .enumerate()
            .map(|(t, p)| {
                let (w, h) = (size.0 as u32, size.1 as u32);
                VideoFrame::new(p.into(), w, h, format, ColorSpace::Bt709, t as u64)
            })
            .collect();
        let host: anyhow::Result<Box<dyn Encoder>> = if codec == VideoCodec::Av1 {
            let host = || Ok(Box::new(av1::gpu::device::HostDevice::new(4)) as _);
            Av1Encoder::on_device(config.clone(), Arc::new(host)).map(|e| Box::new(e) as _)
        } else {
            let host = || Ok(Box::new(h26x::gpu::device::HostDevice::new(4)) as _);
            H26xEncoder::on_device(config.clone(), Arc::new(host)).map(|e| Box::new(e) as _)
        };
        let host = match host {
            Ok(e) => e,
            Err(e) => {
                println!("{name}: refused: {e:#}");
                continue;
            }
        };
        let want = encoded(host, &frames).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert_eq!(want.len(), count, "{name}: a packet for each frame");
        let label = match codec {
            VideoCodec::H264 => "h264",
            VideoCodec::H265 => "hevc",
            _ => "av1",
        };
        let shown = decoded(software(label), &want).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert_eq!(shown.len(), count, "{name}: pictures read back");
        match card::encoder(config, var("RIVET_TEST_CARD", 0) as u32) {
            Ok(e) => {
                let got = encoded(e, &frames).unwrap_or_else(|e| panic!("{name}, card: {e:#}"));
                let differs = want.iter().zip(&got).position(|(a, b)| a != b);
                assert_eq!((want.len(), None), (got.len(), differs), "{name}: packets");
                println!("{name}: {count} packets alike");
            }
            Err(e) if card::required() => panic!("{name}: {e:#}"),
            Err(_) => println!("{name}: {count} packets, on the CPU only"),
        }
    }
}

#[test]
fn h264_encodes() {
    if !card::wanted("h264") {
        return;
    }
    encodes(VideoCodec::H264);
}

#[test]
fn hevc_encodes() {
    if !card::wanted("h265") {
        return;
    }
    encodes(VideoCodec::H265);
}

#[test]
fn av1_encodes() {
    if !card::wanted("av1") {
        return;
    }
    encodes(VideoCodec::Av1);
}
