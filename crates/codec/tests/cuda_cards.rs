//! Every NVIDIA card of the machine at once, each with a decoder and an
//! encoder of every codec, as a ladder spread over the cards has them.
//!
//! What each gives must be what the kernels give on the CPU. `--nocapture`
//! prints how much more the cards do together than the first alone. Without a
//! card it says so and passes; `RIVET_REQUIRE_CUDA=1` makes that a failure.
#![cfg(any(feature = "nvidia", feature = "amd", feature = "qsv"))]

mod card;

use std::sync::{Arc, Barrier};
use std::time::Instant;

use bytes::Bytes;
use codec::decode::{Decoder, av1_sw::Av1Decoder, h26x_sw::H26xDecoder};
use codec::encode::{EncodedPacket, h26x_sw::H26xEncoder};
use codec::encode::{Encoder, EncoderConfig, av1_sw::Av1Encoder};
use codec::frame::{ColorSpace, PixelFormat, StreamInfo, VideoCodec, VideoFrame};

const CODECS: [VideoCodec; 3] = [VideoCodec::H264, VideoCodec::H265, VideoCodec::Av1];
const SIZE: (usize, usize) = (640, 368);
/// Enough that the work outweighs opening the decoders and encoders.
const FRAMES: usize = 96;

fn label(codec: VideoCodec) -> &'static str {
    match codec {
        VideoCodec::H264 => "h264",
        VideoCodec::H265 => "hevc",
        _ => "av1",
    }
}

fn clip() -> Vec<VideoFrame> {
    let (w, h) = SIZE;
    let picture = |t: usize| {
        let plane = |p: usize, w: usize, h: usize| {
            (0..w * h).map(move |i| {
                let (x, y) = (i % w + 3 * t, i / w + t);
                let texture = ((x * 7) ^ (y * 13)) & 15;
                ((x / 3 + y / 2 + 40 * p) % 220 + texture) as u8
            })
        };
        let luma = plane(0, w, h);
        luma.chain(plane(1, w / 2, h / 2))
            .chain(plane(2, w / 2, h / 2))
            .collect::<Vec<u8>>()
    };
    (0..FRAMES)
        .map(|t| {
            VideoFrame::new(
                Bytes::from(picture(t)),
                w as u32,
                h as u32,
                PixelFormat::Yuv420p,
                ColorSpace::Bt709,
                t as u64,
            )
        })
        .collect()
}

fn config(codec: VideoCodec) -> EncoderConfig {
    EncoderConfig {
        codec,
        width: SIZE.0 as u32,
        height: SIZE.1 as u32,
        frame_rate: 30.0,
        pixel_format: PixelFormat::Yuv420p,
        ..Default::default()
    }
}

fn info(codec: VideoCodec) -> StreamInfo {
    StreamInfo {
        codec: label(codec).into(),
        width: 0,
        height: 0,
        frame_rate: 30.0,
        duration: 0.0,
        pixel_format: PixelFormat::Yuv420p,
        color_space: ColorSpace::Bt709,
        total_frames: 0,
        bitrate: 0,
        color_metadata: Default::default(),
    }
}

fn run_encoder(mut e: Box<dyn Encoder>, frames: &[VideoFrame]) -> Vec<Bytes> {
    let mut out = Vec::new();
    let mut drain = |e: &mut dyn Encoder| {
        while let Some(EncodedPacket { data, .. }) = e.receive_packet().unwrap() {
            out.push(data);
        }
    };
    for f in frames {
        e.send_frame(f).unwrap();
        drain(e.as_mut());
    }
    e.flush().unwrap();
    drain(e.as_mut());
    out
}

fn run_decoder(mut d: Box<dyn Decoder>, packets: &[Bytes]) -> Vec<Bytes> {
    let mut out = Vec::new();
    for p in packets {
        d.push_sample(p).unwrap();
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

/// What a codec's clip gives on the CPU.
struct Want {
    codec: VideoCodec,
    packets: Vec<Bytes>,
    pictures: Vec<Bytes>,
}

fn want(codec: VideoCodec, frames: &[VideoFrame]) -> Want {
    let encoder: Box<dyn Encoder> = match codec {
        VideoCodec::Av1 => {
            let host = || Ok(Box::new(av1::gpu::device::HostDevice::new(4)) as _);
            Box::new(Av1Encoder::on_device(config(codec), Arc::new(host)).unwrap())
        }
        _ => {
            let host = || Ok(Box::new(h26x::gpu::device::HostDevice::new(4)) as _);
            Box::new(H26xEncoder::on_device(config(codec), Arc::new(host)).unwrap())
        }
    };
    let packets = run_encoder(encoder, frames);
    let decoder: Box<dyn Decoder> = match codec {
        VideoCodec::Av1 => Box::new(Av1Decoder::new(info(codec)).unwrap()),
        _ => Box::new(H26xDecoder::new(info(codec)).unwrap()),
    };
    Want {
        codec,
        pictures: run_decoder(decoder, &packets),
        packets,
    }
}

/// Runs `rounds` of everything on `cards` at once; the seconds it took.
fn all_at_once(cards: &[u32], rounds: usize, frames: &[VideoFrame], wants: &[Want]) -> f64 {
    let jobs = cards.len() * wants.len() * 2;
    let ready = Barrier::new(jobs + 1);
    std::thread::scope(|s| {
        for &card in cards {
            for w in wants {
                let ready = &ready;
                let share = wants.len() * cards.len();
                s.spawn(move || {
                    ready.wait();
                    for _ in 0..rounds {
                        let d = card::decoder(label(w.codec), info(w.codec), share, card);
                        let got = run_decoder(d.unwrap(), &w.packets);
                        assert!(got == w.pictures, "card {card}: {:?} decoded", w.codec);
                    }
                });
                s.spawn(move || {
                    ready.wait();
                    for _ in 0..rounds {
                        let e = card::encoder(config(w.codec), card).unwrap();
                        let got = run_encoder(e, frames);
                        assert!(got == w.packets, "card {card}: {:?} encoded", w.codec);
                    }
                });
            }
        }
        ready.wait();
        Instant::now()
    })
    .elapsed()
    .as_secs_f64()
}

#[test]
fn every_card_works_at_once() {
    let cards: Vec<u32> = codec::gpu::detect_gpus()
        .iter()
        .filter(|g| codec::compute::Runtime::of(g.vendor).contains(&card::runtime()))
        .map(|g| card::runtime().ordinal(g).expect("a card the driver runs"))
        .collect();
    if cards.is_empty() {
        assert!(std::env::var_os("RIVET_REQUIRE_CUDA").is_none(), "no card");
        eprintln!("no card: nothing was checked");
        return;
    }
    let frames = clip();
    let wants = CODECS.map(|c| want(c, &frames));
    // The kernels are compiled for a card on their first use.
    all_at_once(&cards, 1, &frames, &wants);
    let one = all_at_once(&cards[..1], 3, &frames, &wants);
    let all = all_at_once(&cards, 3, &frames, &wants);
    println!(
        "{} cards at once: {:.2} times the work of one ({one:.1} s for one card's, {all:.1} s for all)",
        cards.len(),
        cards.len() as f64 * one / all
    );
}
