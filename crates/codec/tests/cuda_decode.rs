//! The decoders on a card's general cores against the software ones, frame by frame.
//!
//! Every stream is decoded three ways: in software; with the reconstruction
//! on the codec crates' `HostDevice` (the kernels run on the CPU, in this
//! process, on any machine); and on NVIDIA card 0. All three must give the
//! same bytes. Without a card the third is skipped and says so;
//! `RIVET_REQUIRE_CUDA=1` makes that a failure.
//!
//! The streams come from this workspace's own encoders, chosen for what
//! NVDEC refuses (10-bit, 4:2:2 and 4:4:4 H.264, 4:2:2 HEVC, AV1 on a card
//! before Ampere). `RIVET_CUDA_STREAMS=dir` adds every `.264`, `.265` and
//! `.ivf` file of a directory, such as the conformance suites.
//!
//! On a card, `cargo test --release -p rivet-codec --features nvidia --test
//! cuda_decode -- --nocapture` also prints how fast each path was.
#![cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]

mod card;

use std::time::Instant;

use codec::decode::{Decoder, av1_sw::Av1Decoder, h26x_sw::H26xDecoder};
use codec::frame::{ColorMetadata, ColorSpace, PixelFormat, StreamInfo, VideoFrame};

struct Stream {
    name: String,
    codec: &'static str,
    samples: Vec<Vec<u8>>,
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

/// Sample `(x, y)` of plane `p` of frame `t`: texture that moves, over a
/// gradient, with a block that moves the other way.
fn sample(t: usize, p: usize, x: usize, y: usize, max: u32) -> u32 {
    let (u, v) = (x + 3 * t, y + t);
    let texture = ((u * 7) ^ (v * 13)) & 31;
    let moving = (x + 400 - 5 * t) % 160 < 40 && y % 90 < 40;
    let base = (u / 3 + v / 2 + 40 * p) % 180 + if moving { 40 } else { 0 };
    (base + texture) as u32 * max / 255
}

/// Packed planar pictures of `w` x `h`, chroma divided by `sub`.
fn pictures(n: usize, w: usize, h: usize, depth: u32, sub: (usize, usize)) -> Vec<Vec<u8>> {
    let max = (1 << depth) - 1;
    (0..n)
        .map(|t| {
            let mut out = Vec::new();
            for p in 0..3 {
                let (sx, sy) = if p == 0 { (1, 1) } else { sub };
                for y in 0..h.div_ceil(sy) {
                    for x in 0..w.div_ceil(sx) {
                        let v = sample(t, p, x * sx, y * sy, max).min(max);
                        if depth == 8 {
                            out.push(v as u8);
                        } else {
                            out.extend_from_slice(&(v as u16).to_le_bytes());
                        }
                    }
                }
            }
            out
        })
        .collect()
}

const SIZE: (usize, usize) = (640, 368);
const FRAMES: usize = 12;

fn h26x_stream(codec: &'static str, chroma: h26x::ChromaFormat, depth: u32) -> Stream {
    use h26x::encode::{Config, RateControl, h264::H264Encoder, h265::H265Encoder};
    let (sw, sh) = chroma.subsampling();
    let cfg = Config {
        width: SIZE.0 as u32,
        height: SIZE.1 as u32,
        bit_depth: depth,
        chroma,
        gop: 8,
        bframes: 2,
        rate: RateControl::ConstantQp(28),
        ..Config::default()
    };
    let pics = pictures(FRAMES, SIZE.0, SIZE.1, depth, (sw as usize, sh as usize));
    let mut out = Vec::new();
    macro_rules! encode {
        ($enc:ty) => {{
            let mut e = <$enc>::new(cfg).expect("encoder");
            for p in &pics {
                out.extend(e.push(p).expect("encode"));
            }
            out.extend(e.flush().expect("flush"));
        }};
    }
    if codec == "h264" {
        encode!(H264Encoder);
    } else {
        encode!(H265Encoder);
    }
    Stream {
        name: format!("{codec} {chroma:?} {depth}-bit"),
        codec,
        samples: out.into_iter().map(|a| a.data).collect(),
    }
}

fn av1_stream(chroma: av1::ChromaFormat, depth: u32) -> Stream {
    let (sx, sy) = chroma.shifts();
    let mut cfg = av1::Config::new(SIZE.0 as u32, SIZE.1 as u32);
    cfg.bit_depth = depth;
    cfg.chroma = chroma;
    cfg.speed = 6;
    cfg.keyframe_interval = 8;
    let mut enc = av1::Encoder::new(cfg);
    let mut samples = Vec::new();
    for p in pictures(FRAMES, SIZE.0, SIZE.1, depth, (1 << sx, 1 << sy)) {
        let mut f = av1::Frame::new(SIZE.0 as u32, SIZE.1 as u32, depth, chroma);
        assert_eq!(f.data.len(), p.len());
        f.data = p;
        samples.push(enc.encode(&f).expect("encode"));
    }
    while let Some(tu) = enc.flush().expect("flush") {
        samples.push(tu);
    }
    samples.retain(|s| !s.is_empty());
    Stream {
        name: format!("av1 {chroma:?} {depth}-bit"),
        codec: "av1",
        samples,
    }
}

fn from_files() -> Vec<Stream> {
    let Some(dir) = std::env::var_os("RIVET_CUDA_STREAMS") else {
        return Vec::new();
    };
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .expect("RIVET_CUDA_STREAMS")
        .map(|e| e.expect("directory entry").path())
        .collect();
    paths.sort();
    let mut out = Vec::new();
    for path in paths {
        let codec = match path.extension().and_then(|e| e.to_str()) {
            Some("264" | "h264" | "jsv" | "avc" | "26l") => "h264",
            Some("265" | "h265" | "hevc" | "bit") => "hevc",
            Some("ivf") => "av1",
            _ => continue,
        };
        let data = std::fs::read(&path).expect("stream file");
        let samples = if codec == "av1" {
            av1::ivf::IvfReader::new(&data)
                .expect("IVF")
                .map(|f| f.expect("IVF frame").data.to_vec())
                .collect()
        } else {
            vec![data]
        };
        out.push(Stream {
            name: path.file_name().unwrap().to_string_lossy().into_owned(),
            codec,
            samples,
        });
    }
    out
}

fn decode(mut d: Box<dyn Decoder>, s: &Stream) -> anyhow::Result<(Vec<VideoFrame>, f64)> {
    let start = Instant::now();
    let mut out = Vec::new();
    for sample in &s.samples {
        d.push_sample(sample)?;
        while let Some(f) = d.decode_next()? {
            out.push(f);
        }
    }
    d.finish()?;
    while let Some(f) = d.decode_next()? {
        out.push(f);
    }
    Ok((out, start.elapsed().as_secs_f64()))
}

fn software(s: &Stream) -> Box<dyn Decoder> {
    match s.codec {
        "av1" => Box::new(Av1Decoder::new(info("av1")).unwrap()),
        c => Box::new(H26xDecoder::new(info(c)).unwrap()),
    }
}

fn on_host(s: &Stream) -> Box<dyn Decoder> {
    match s.codec {
        "av1" => {
            let dev = Box::new(av1::gpu::device::HostDevice::new(4));
            Box::new(Av1Decoder::on_device(info("av1"), 1, dev).unwrap())
        }
        c => {
            let dev = Box::new(h26x::gpu::device::HostDevice::new(4));
            Box::new(H26xDecoder::on_device(info(c), 1, dev).unwrap())
        }
    }
}

fn same(name: &str, on: &str, want: &[VideoFrame], got: &[VideoFrame]) {
    assert_eq!(want.len(), got.len(), "{name} on {on}: frames");
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        assert_eq!(
            (w.width, w.height, w.format),
            (g.width, g.height, g.format),
            "{name} on {on}: frame {i}"
        );
        if let Some(at) = w.data.iter().zip(g.data.iter()).position(|(a, b)| a != b) {
            panic!("{name} on {on}: frame {i} differs first at byte {at}");
        }
        assert_eq!(w.data.len(), g.data.len(), "{name} on {on}: frame {i}");
    }
}

fn check(streams: Vec<Stream>) {
    let card = match card::decode_device(0, "h264") {
        Ok(_) => true,
        Err(e) if card::required() => panic!("no card: {e:#}"),
        Err(e) => {
            eprintln!("no card, so nothing was run on one: {e:#}");
            false
        }
    };
    for s in streams.into_iter().chain(from_files()) {
        let (want, sw) = decode(software(&s), &s).unwrap_or_else(|e| panic!("{}: {e:#}", s.name));
        assert!(!want.is_empty(), "{}: no frames", s.name);
        let refused = |e: &anyhow::Error| format!("{e:#}").contains("unsupported");
        match decode(on_host(&s), &s) {
            Ok((got, _)) => same(&s.name, "the host device", &want, &got),
            Err(e) if refused(&e) => {
                eprintln!("{}: refused: {e:#}", s.name);
                continue;
            }
            Err(e) => panic!("{} on the host device: {e:#}", s.name),
        }
        if !card {
            continue;
        }
        let d = card::decoder(s.codec, info(s.codec), 1, 0).unwrap();
        let (got, gpu) = decode(d, &s).unwrap_or_else(|e| panic!("{} on the card: {e:#}", s.name));
        same(&s.name, "the card", &want, &got);
        let fps = |t: f64| want.len() as f64 / t;
        eprintln!(
            "{}: {} frames of {}x{}, software {:.1} fps, {:?} {:.1} fps",
            s.name,
            want.len(),
            want[0].width,
            want[0].height,
            fps(sw),
            card::runtime(),
            fps(gpu)
        );
    }
}

#[test]
fn h264() {
    use h26x::ChromaFormat::{Yuv420, Yuv422, Yuv444};

    if !card::wanted("h264") {
        return;
    }
    check(vec![
        h26x_stream("h264", Yuv420, 8),
        h26x_stream("h264", Yuv420, 10),
        h26x_stream("h264", Yuv422, 10),
        h26x_stream("h264", Yuv444, 8),
    ]);
}

#[test]
fn hevc() {
    use h26x::ChromaFormat::{Yuv420, Yuv422, Yuv444};

    if !card::wanted("h265") {
        return;
    }
    check(vec![
        h26x_stream("hevc", Yuv420, 8),
        h26x_stream("hevc", Yuv420, 10),
        h26x_stream("hevc", Yuv422, 10),
        h26x_stream("hevc", Yuv444, 8),
    ]);
}

#[test]
fn av1() {
    use ::av1::ChromaFormat::{Yuv420, Yuv444};

    if !card::wanted("av1") {
        return;
    }
    check(vec![
        av1_stream(Yuv420, 8),
        av1_stream(Yuv420, 10),
        av1_stream(Yuv444, 8),
    ]);
}
