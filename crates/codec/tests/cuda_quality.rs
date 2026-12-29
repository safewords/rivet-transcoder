//! What a card's encoders give for a real clip, beside the software ones:
//! bytes, PSNR, SSIM and speed at four quality levels. A tool, not a test:
//!
//! ```sh
//! QUALITY_CLIP=clip.mp4 cargo test --release -p rivet-codec --features nvidia --test cuda_quality -- --ignored --nocapture
//! ```
//!
//! `QUALITY_CODEC` is `h264`, `hevc` or `av1` (all three by default);
//! `QUALITY_ON` is `card`, `host` (the card's kernels on the CPU: the same
//! bytes), `draft` or `standard` (the software encoder at that tier), or
//! several of them; `QUALITY_FROM=120` and `QUALITY_FRAMES=48` pick frames, and
//! `QUALITY_LEVELS=22,27,32,37` the qualities. One line of comma-separated
//! values comes out for each encode. The time leaves out the driver compiling
//! the kernels, which it does once for a process.
#![cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]

mod card;

use std::sync::Arc;
use std::time::Instant;

use codec::decode::{Decoder, av1_sw::Av1Decoder, h26x_sw::H26xDecoder};
use codec::encode::{
    EncodedPacket, Encoder, EncoderConfig, SpeedTier, av1_sw::Av1Encoder, h26x_sw::H26xEncoder,
};
use codec::frame::{PixelFormat, StreamInfo, VideoCodec, VideoFrame};

fn var(name: &str, or: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| or.into())
}

/// Processor time this process has used, on every core (Linux; else 0).
fn cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let fields = stat.rsplit(')').next().unwrap_or_default();
    let ticks = |i: usize| -> f64 {
        let f = fields.split_whitespace().nth(i);
        f.and_then(|v| v.parse().ok()).unwrap_or(0.0)
    };
    (ticks(11) + ticks(12)) / 100.0
}

fn decoder(info: StreamInfo) -> Box<dyn Decoder> {
    match info.codec.as_str() {
        "av1" => Box::new(Av1Decoder::new(info).unwrap()),
        _ => Box::new(H26xDecoder::new(info).unwrap()),
    }
}

/// Up to `most` frames of `samples`.
fn decode<'a>(
    info: StreamInfo,
    samples: impl Iterator<Item = &'a [u8]>,
    most: usize,
) -> Vec<VideoFrame> {
    let mut d = decoder(info);
    let mut out = Vec::new();
    for s in samples {
        d.push_sample(s).unwrap();
        while let Some(f) = d.decode_next().unwrap() {
            out.push(f);
        }
        if out.len() >= most {
            out.truncate(most);
            return out;
        }
    }
    d.finish().unwrap();
    while let Some(f) = d.decode_next().unwrap() {
        out.push(f);
    }
    out.truncate(most);
    out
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

/// Luma's squared error, and its mean SSIM over 8x8 blocks 4 apart.
fn luma(a: &[u8], b: &[u8], w: usize, h: usize) -> (f64, f64) {
    let d = |(a, b): (&u8, &u8)| (f64::from(*a) - f64::from(*b)).powi(2);
    let sse = a[..w * h].iter().zip(b).map(d).sum::<f64>();
    let (mut sum, mut n) = (0.0, 0.0);
    for y in (0..=h - 8).step_by(4) {
        for x in (0..=w - 8).step_by(4) {
            let (mut sa, mut sb, mut aa, mut bb, mut ab) = (0u32, 0u32, 0u32, 0u32, 0u32);
            for j in y..y + 8 {
                for (p, q) in a[j * w + x..][..8].iter().zip(&b[j * w + x..][..8]) {
                    let (p, q) = (u32::from(*p), u32::from(*q));
                    (sa, sb) = (sa + p, sb + q);
                    (aa, bb, ab) = (aa + p * p, bb + q * q, ab + p * q);
                }
            }
            let [sa, sb, aa, bb, ab] = [sa, sb, aa, bb, ab].map(|v| f64::from(v) / 64.0);
            let (c1, c2) = (6.5025, 58.5225);
            let (va, vb, cov) = (aa - sa * sa, bb - sb * sb, ab - sa * sb);
            sum += (2.0 * sa * sb + c1) * (2.0 * cov + c2)
                / ((sa * sa + sb * sb + c1) * (va + vb + c2));
            n += 1.0;
        }
    }
    (sse, sum / n)
}

fn encoder(on: &str, config: EncoderConfig) -> Box<dyn Encoder> {
    let av1 = config.codec == VideoCodec::Av1;
    match (on, av1) {
        ("card", _) => card::encoder(config, 0).expect("an encoder on card 0"),
        ("host", true) => {
            let host = || Ok(Box::new(av1::gpu::device::HostDevice::new(8)) as _);
            Box::new(Av1Encoder::on_device(config, Arc::new(host)).unwrap())
        }
        ("host", false) => {
            let host = || Ok(Box::new(h26x::gpu::device::HostDevice::new(8)) as _);
            Box::new(H26xEncoder::on_device(config, Arc::new(host)).unwrap())
        }
        (_, true) => Box::new(Av1Encoder::new(config).unwrap()),
        (_, false) => Box::new(H26xEncoder::new(config).unwrap()),
    }
}

#[test]
#[ignore = "a tool, see the top of the file"]
fn beside_the_software_encoders() {
    let data = std::fs::read(std::env::var("QUALITY_CLIP").expect("QUALITY_CLIP")).unwrap();
    let source = container::demux::demux(&data).expect("a file rivet reads");
    let from: usize = var("QUALITY_FROM", "120").parse().unwrap();
    let count: usize = var("QUALITY_FRAMES", "48").parse().unwrap();
    let info = StreamInfo {
        codec: source.codec.clone(),
        ..source.info.clone()
    };
    let rate = info.frame_rate;
    let mut frames = decode(
        info.clone(),
        source.samples.iter().map(|s| &s[..]),
        from + count,
    );
    frames.drain(..from.min(frames.len()));
    assert!(!frames.is_empty(), "the clip is shorter than QUALITY_FROM");
    assert_eq!(frames[0].format, PixelFormat::Yuv420p);
    for (i, f) in frames.iter_mut().enumerate() {
        f.pts = i as u64;
    }
    let (w, h) = (frames[0].width, frames[0].height);
    println!("codec,on,level,frames,bytes,kbps,psnr_y,ssim_y,fps");
    for name in var("QUALITY_CODEC", "h264,hevc,av1").split(',') {
        let codec = match name {
            "h264" => VideoCodec::H264,
            "hevc" => VideoCodec::H265,
            _ => VideoCodec::Av1,
        };
        for on in var("QUALITY_ON", "card,draft,standard").split(',') {
            for level in var("QUALITY_LEVELS", "22,27,32,37").split(',') {
                let config = EncoderConfig {
                    width: w,
                    height: h,
                    frame_rate: rate,
                    codec,
                    quality: level.parse().unwrap(),
                    keyframe_interval: 250,
                    tier: match on {
                        "draft" => SpeedTier::Draft,
                        _ => SpeedTier::Standard,
                    },
                    ..Default::default()
                };
                // One that has run before it, and lives on: the driver has
                // compiled the kernels, and keeps them.
                let warm = (on == "card").then(|| {
                    let mut e = encoder(on, config.clone());
                    encode(e.as_mut(), &frames[..frames.len().min(9)]).unwrap();
                    e
                });
                let mut e = encoder(on, config);
                let start = Instant::now();
                let packets = encode(e.as_mut(), &frames).unwrap();
                let time = start.elapsed().as_secs_f64();
                drop((e, warm));
                let bytes: usize = packets.iter().map(|p| p.data.len()).sum();
                let info = StreamInfo {
                    codec: name.into(),
                    ..info.clone()
                };
                let shown = decode(info, packets.iter().map(|p| &p.data[..]), usize::MAX);
                assert_eq!(shown.len(), frames.len(), "{name} {on} {level}");
                let (mut sse, mut ssim) = (0.0, 0.0);
                for (f, s) in frames.iter().zip(&shown) {
                    let (e, s) = luma(&f.data, &s.data, w as usize, h as usize);
                    (sse, ssim) = (sse + e, ssim + s);
                }
                let n = frames.len() as f64;
                let mse = sse / (n * f64::from(w) * f64::from(h));
                println!(
                    "{name},{on},{level},{n},{bytes},{:.1},{:.3},{:.5},{:.2}",
                    bytes as f64 * 8.0 * rate / n / 1000.0,
                    10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10(),
                    ssim / n,
                    n / time
                );
            }
        }
    }
}

/// How fast the card decodes `QUALITY_CLIP`, beside the software decoder, and
/// that both give the same.
#[test]
#[ignore = "a tool, see the top of the file"]
fn beside_the_software_decoders() {
    let data = std::fs::read(std::env::var("QUALITY_CLIP").expect("QUALITY_CLIP")).unwrap();
    let source = container::demux::demux(&data).expect("a file rivet reads");
    let count: usize = var("QUALITY_FRAMES", "120").parse().unwrap();
    let info = StreamInfo {
        codec: source.codec.clone(),
        ..source.info.clone()
    };
    let samples = || source.samples.iter().map(|s| &s[..]).take(count);
    let run = |d: &mut dyn Decoder, n: usize| {
        let mut out = Vec::new();
        for s in samples().take(n) {
            d.push_sample(s).unwrap();
            while let Some(f) = d.decode_next().unwrap() {
                out.push(f.data);
            }
        }
        d.finish().unwrap();
        while let Some(f) = d.decode_next().unwrap() {
            out.push(f.data);
        }
        out
    };
    let mut warm = card::decoder(&info.codec, info.clone(), 1, 0).expect("card 0");
    run(warm.as_mut(), 9);
    let mut card = card::decoder(&info.codec, info.clone(), 1, 0).expect("card 0");
    let (start, cpu) = (Instant::now(), cpu_seconds());
    let got = run(card.as_mut(), count);
    let (time, cpu) = (start.elapsed().as_secs_f64(), cpu_seconds() - cpu);
    let mut software = decoder(info.clone());
    let (start, sw_cpu) = (Instant::now(), cpu_seconds());
    let want = run(software.as_mut(), count);
    let (sw, sw_cpu) = (start.elapsed().as_secs_f64(), cpu_seconds() - sw_cpu);
    assert!(
        got == want,
        "the card's frames are not the software decoder's"
    );
    let n = want.len() as f64;
    println!(
        "decode {} {}x{}, {n} frames: card {:.1} fps and {:.1} ms of CPU a frame, \
         software {:.1} fps and {:.1} ms",
        info.codec,
        info.width,
        info.height,
        n / time,
        1e3 * cpu / n,
        n / sw,
        1e3 * sw_cpu / n
    );
}
